//! Turn loop of a session: a message comes in, the model is called until a final answer without tool call, each call of the
//! `rhai_pad` tool runs in the scratchpad of the session, transient errors are retried with a backoff, the context is
//! compacted before a request, the turn can be cancelled, and the state is saved at the end of the turn
//! (`agent-sessions/session#FR-4` to `FR-7`, `AC-3`, `AC-9`). See `src/runtime/turn.sdd`.

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;
use std::num::NonZeroU64;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::Duration;

use serde_json::Value;
use tokio::task::JoinHandle;

use super::rhai_pad_definition;
use crate::agents::{
    ErrorClass, FinishReason, InferenceError, InferenceFragment, InferenceProvider, InferenceRequest,
    InferenceResponse, ReasoningEventsConfig, ReportedUsage, ResolvedProfile,
};
use crate::clock::{Clock, Timestamp};
use crate::context::{Budget, CompactionStrategy, UsageTracker, estimate_tokens, replayed_reasoning};
use crate::scratchpad::{RunEnv, RunStatus, Scratchpad, truncate_middle};
use crate::session::image::TurnImageCollector;
use crate::session::{
    Backoff, BoundaryKind, CancelHandle, DiscardCause, Event, EventKind, EventSink, History,
    IMAGE_UNAVAILABLE_MENTION, ImageData, ImageRef, ImageStore, KEPT_IMAGE_TURNS, Message, NativeTool,
    Outcome, Reasoning, Redactor, RunSignals, Segment, SegmentContext, SessionEdits, SessionError, SessionId,
    SessionResult, SessionState, SessionStore, SleepOutcome, TokenCounters, ToolCall, ToolOutcome, TurnGate,
    TurnId, TurnLock,
};

/// Name of the native tool that runs a script in the scratchpad of the session.
pub const RHAI_PAD_TOOL: &str = "rhai_pad";

/// Default maximum number of model iterations in one turn.
const DEFAULT_MAX_STEPS: u32 = 200;

/// Safety margin, in percent, of the local estimates of the context size.
const ESTIMATE_MARGIN_PERCENT: u64 = 10;

/// Characters counted for an image actually sent, in the estimate of a request (`agent-sessions/vision#OI-3`,
/// `src/session/image.sdd`): a flat rate, because the bytes of an image do not follow the tokenizer of the text.
const SENT_IMAGE_CHARS: u64 = 4_000;

/// Response of a turn that reached its maximum number of model iterations.
const MAX_STEPS_MESSAGE: &str = "The turn was stopped: the maximum number of model calls was reached.";

/// Final message of a turn whose response the output limit cut before any text or tool call.
const CUT_MESSAGE: &str = "the response was cut by the output limit before any text or tool call";

/// Final message of a turn whose response stayed empty after the reminder (`agent-sessions/session#FR-16`).
const EMPTY_MESSAGE: &str = "the response was empty (no text and no tool call), even after a reminder";

/// Fixed text of the user message that corrects an empty response (`agent-sessions/session#FR-16`,
/// `miryad-org/lymaille#1`). It carries no session data and is never masked.
const EMPTY_REMINDER: &str = "Your previous response was empty: it had no text and no tool call. A tool call written inside your reasoning is not executed. Reply with your answer in text, or make the tool call you intended.";

/// Result given to the model for a tool call that did not run because the turn was cancelled.
const CANCELLED_RESULT: &str = "tool call cancelled";

/// Result given to the model for a call of `rhai_pad` without a `script` argument.
const MISSING_SCRIPT: &str = "the rhai_pad tool requires a string argument `script`";

/// Maximum number of images the tool calls of one turn send to the model (`src/session/image.sdd`, scenario « trop
/// d'images en un tour »): the first ones rendered are kept, the later ones are ignored, and the accompanying
/// message says so.
const TOOL_IMAGES_PER_TURN: usize = 8;

/// Fixed text of the user message that accompanies the images the tool calls of a turn rendered
/// (`src/session/image.sdd`, task 0.10.0). It carries no session data and is never masked.
const TOOL_IMAGES_MESSAGE: &str = "[images rendues par les outils]";

/// Line the result of a tool call gains when the images it rendered are not visible to the model — the profile
/// declares no vision or the host provided no image port (`src/session/image.sdd`, scenario « le modèle ne voit
/// pas »). The `[image …]` line the tool wrote stays; nothing is stored nor sent.
const TOOL_IMAGES_INVISIBLE: &str = "(images non visibles par ce mod\u{e8}le)";

/// The sessions that have an active turn in this process. A session has at most one active turn per process, whatever the
/// runner that drives it (`agent-sessions/session#FR-4`). Behind an `Arc`, it is the default turn gate of every runner
/// that is given no gate of its own (`agent-sessions/session#FR-17`).
static GATE: LazyLock<Arc<dyn TurnLock>> = LazyLock::new(|| Arc::new(TurnGate::new()));

/// Messages the host sends to a session while a turn is active.
///
/// Clones share the same queue. A message sent during a turn enters the history right after the tool results of the
/// running iteration, never between a tool call and its result.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct UserInbox {
    queue: Arc<Mutex<VecDeque<String>>>,
}

impl UserInbox {
    /// Queues a message for the active turn. It does not block.
    pub fn send<T: Into<String>>(&self, text: T) {
        self.queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(text.into());
    }

    /// Takes every queued message, in the order they were sent.
    fn drain(&self) -> Vec<String> {
        self.queue
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drain(..)
            .collect()
    }
}

/// The dyn-compatible bridge of [`ImageStore`] that the configuration holds: [`ImageStore`] returns its futures
/// through `impl Future`, which a trait object cannot erase, so every method boxes its future here. The public trait
/// stays used through a generic parameter only; the host never sees this bridge (`agent-sessions/vision#DEC-1`).
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt rewrites pub(in crate) into pub(crate), which this lint refuses: both are the crate visibility that unreachable_pub requires"
)]
pub(crate) trait ImagePort: Send + Sync {
    /// Boxes [`ImageStore::put`].
    fn put_image<'port>(
        &'port self,
        session: &'port SessionId,
        image: &'port ImageData,
    ) -> PortFuture<'port, SessionResult<ImageRef>>;

    /// Boxes [`ImageStore::get`].
    fn get_image<'port>(
        &'port self,
        session: &'port SessionId,
        image: &'port ImageRef,
    ) -> PortFuture<'port, SessionResult<Vec<u8>>>;
}

/// The boxed future used by the image port bridge.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt rewrites pub(in crate) into pub(crate), which this lint refuses: both are the crate visibility that unreachable_pub requires"
)]
pub(crate) type PortFuture<'port, T> = Pin<Box<dyn Future<Output = T> + Send + 'port>>;

impl<T: ImageStore + ?Sized> ImagePort for T {
    fn put_image<'port>(
        &'port self,
        session: &'port SessionId,
        image: &'port ImageData,
    ) -> PortFuture<'port, SessionResult<ImageRef>> {
        Box::pin(self.put(session, image))
    }

    fn get_image<'port>(
        &'port self,
        session: &'port SessionId,
        image: &'port ImageRef,
    ) -> PortFuture<'port, SessionResult<Vec<u8>>> {
        Box::pin(self.get(session, image))
    }
}

/// Configuration of a turn runner: the collaborators shared with the host and the limits of a turn.
#[non_exhaustive]
pub struct TurnConfig {
    clock: Arc<dyn Clock>,
    redactor: Redactor,
    sink: Arc<dyn EventSink>,
    cancel: CancelHandle,
    budget: Budget,
    overrun: Option<Duration>,
    max_steps: u32,
    agent: Option<String>,
    turn_lock: Arc<dyn TurnLock>,
    image_store: Option<Arc<dyn ImagePort>>,
    /// Whether the runner saves its state after every iteration that ran its tool calls, so that the host can read
    /// the session during the turn (`src/runtime/turn.sdd`, 0.11.0). Absent by default: nothing changes.
    step_save: bool,
    /// The collector the tools render their images into: the MCP bridge of the modules deposits them there as the
    /// calls complete, and the turn drains it after the results (`src/session/image.sdd`, task 0.10.0).
    image_collector: Option<Arc<TurnImageCollector>>,
}

impl std::fmt::Debug for TurnConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurnConfig")
            .field("overrun", &self.overrun)
            .field("max_steps", &self.max_steps)
            .finish_non_exhaustive()
    }
}

impl TurnConfig {
    /// Builds a configuration from the shared clock, the redactor of the session, the shared event sink, the root
    /// cancellation handle and the context budget. There is no overrun delay, the limit is 200 model calls per turn, the
    /// agent name for the audit is the one of the session state, and the turn gate is the in-memory gate of the process.
    #[must_use]
    pub fn new(
        clock: Arc<dyn Clock>,
        redactor: Redactor,
        sink: Arc<dyn EventSink>,
        cancel: CancelHandle,
        budget: Budget,
    ) -> Self {
        Self {
            clock,
            redactor,
            sink,
            cancel,
            budget,
            overrun: None,
            max_steps: DEFAULT_MAX_STEPS,
            agent: None,
            turn_lock: Arc::clone(&GATE),
            image_store: None,
            step_save: false,
            image_collector: None,
        }
    }

    /// Sets the delay after which `Overrun` is emitted. The turn is never interrupted.
    #[must_use]
    pub const fn with_overrun(mut self, overrun: Duration) -> Self {
        self.overrun = Some(overrun);
        self
    }

    /// Sets the maximum number of model calls in one turn.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: u32) -> Self {
        self.max_steps = max_steps;
        self
    }

    /// Sets the agent name recorded in the audit and in the quality signals.
    #[must_use]
    pub fn with_agent<A: Into<String>>(mut self, agent: A) -> Self {
        self.agent = Some(agent.into());
        self
    }

    /// Sets the turn gate of the host: the runner asks this `TurnLock` the permit of every turn, instead of the
    /// in-memory gate shared by the runners of the process (`agent-sessions/session#FR-17`). The host implements the
    /// trait to share the exclusion across processes (`agent-sessions#DEC-14`); its permit may carry a lease-loss
    /// signal, read like the cancellation handle of the turn: cancelled, the turn ends `Cancelled`, `TurnLeaseLost`
    /// is emitted before `TurnEnded`, and nothing is saved for that turn. Without this, the in-memory gate of the
    /// process stays the default and keeps its behaviour.
    #[must_use]
    pub fn with_turn_lock(mut self, turn_lock: Arc<dyn TurnLock>) -> Self {
        self.turn_lock = turn_lock;
        self
    }

    /// Sets the image port of the host: where the bytes of the images a turn is submitted with are stored
    /// (`agent-sessions/vision#DEC-1`). Without it, a turn submitted with images is refused with
    /// `StoreUnavailable` before anything else (`agent-sessions/vision#FR-3`).
    #[must_use]
    pub fn with_image_store<I: ImageStore + 'static>(mut self, image_store: Arc<I>) -> Self {
        let erased: Arc<dyn ImagePort> = image_store;
        self.image_store = Some(erased);
        self
    }

    /// Installs the collector the tools of the session render their images into: the MCP bridge of the modules
    /// deposits them there as the calls complete, and the turn drains it after the results of an iteration, stores
    /// them through the image port and accompanies them with a user message (`src/session/image.sdd`, task
    /// 0.10.0). Without one, the images a tool renders are dropped and the value still reaches the model.
    #[must_use]
    pub fn with_image_collector(mut self, image_collector: Arc<TurnImageCollector>) -> Self {
        self.image_collector = Some(image_collector);
        self
    }

    /// Offers the save of each step to the host (`src/runtime/turn.sdd`, 0.11.0): after every iteration that added
    /// the results of its tool calls, and while the lease is not lost, the runner calls the hook of
    /// [`TurnRunner::with_before_save`] and then saves its state, so that the host can read the session during the
    /// turn. A save that fails is logged with a fixed message and does not stop the turn; the save at the end of the
    /// turn keeps its rules. Without this, nothing changes: the state is saved once, at the end of the turn.
    #[must_use]
    pub const fn with_step_save(mut self) -> Self {
        self.step_save = true;
        self
    }
}

/// What a turn returns: its outcome, its masked final response and the number of model calls.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TurnOutput {
    outcome: Outcome,
    response: String,
    calls: u32,
}

impl TurnOutput {
    /// Returns the outcome of the turn.
    #[must_use]
    pub const fn outcome(&self) -> Outcome {
        self.outcome
    }

    /// Returns the final response, masked of the secrets. It is empty after a cancellation or a failure of the model.
    #[must_use]
    pub fn response(&self) -> &str {
        &self.response
    }

    /// Tells whether the turn failed because it reached its maximum number of model calls.
    #[must_use]
    pub fn reached_model_call_limit(&self) -> bool {
        self.outcome == Outcome::Failed && self.response == MAX_STEPS_MESSAGE
    }

    /// Returns the number of model calls made during the turn.
    #[must_use]
    pub const fn calls(&self) -> u32 {
        self.calls
    }
}

/// How a turn ends: the outcome and the response given to the host.
struct Finish {
    outcome: Outcome,
    response: String,
}

impl Finish {
    const fn cancelled() -> Self {
        Self {
            outcome: Outcome::Cancelled,
            response: String::new(),
        }
    }

    const fn failed() -> Self {
        Self {
            outcome: Outcome::Failed,
            response: String::new(),
        }
    }

    const fn valid(response: String) -> Self {
        Self {
            outcome: Outcome::Valid,
            response,
        }
    }
}

/// Cancellation of a turn: the handle of the turn, the root handle and the lease-loss signal of the permit, and a
/// handle that merges them for the scripts. The loss signal is read like a cancellation, never as a mechanism of its
/// own (`agent-sessions/session#FR-17`).
struct TurnCancel {
    turn: CancelHandle,
    root: CancelHandle,
    lost: CancelHandle,
    merged: CancelHandle,
    bridge: JoinHandle<()>,
}

impl TurnCancel {
    /// Merges the handle of the turn and the lease-loss signal of the permit into a child of the root handle, so that
    /// a script sees either of them.
    fn new(turn: &CancelHandle, root: &CancelHandle, lost: &CancelHandle) -> Self {
        let merged = root.child();
        let (source, target) = (turn.clone(), merged.clone());
        let lease = lost.clone();
        let bridge = tokio::spawn(async move {
            tokio::select! {
                () = source.cancelled() => {}
                () = lease.cancelled() => {}
            }
            target.cancel();
        });
        Self {
            turn: turn.clone(),
            root: root.clone(),
            lost: lost.clone(),
            merged,
            bridge,
        }
    }

    fn is_cancelled(&self) -> bool {
        self.turn.is_cancelled() || self.root.is_cancelled() || self.lost.is_cancelled()
    }

    async fn cancelled(&self) {
        tokio::select! {
            () = self.turn.cancelled() => {}
            () = self.root.cancelled() => {}
            () = self.lost.cancelled() => {}
        }
    }

    /// Runs `future` unless the turn is cancelled first, in which case the future is dropped.
    async fn guard<F: Future>(&self, future: F) -> Option<F::Output> {
        tokio::select! {
            biased;
            () = self.cancelled() => None,
            output = future => Some(output),
        }
    }

    /// Waits for `delay` through the cancellable sleep, unless the turn is cancelled first.
    async fn sleep(&self, delay: Duration) -> SleepOutcome {
        tokio::select! {
            biased;
            () = self.cancelled() => SleepOutcome::Cancelled,
            outcome = self.merged.sleep(delay) => outcome,
        }
    }
}

impl Drop for TurnCancel {
    fn drop(&mut self) {
        self.bridge.abort();
    }
}

/// Statistics of a turn, accumulated by the loop and emitted once as a `TurnStats` event immediately before
/// `TurnEnded` (`agent-sessions/session#FR-22`). Only the attempts of the main runner are counted: the calls of the
/// compaction summarizer are excluded. Every accumulation is saturating.
#[derive(Debug, Default)]
struct Stats {
    /// Inference attempts of the main runner, retries included.
    steps: u64,
    /// Sum of the durations of those attempts, in milliseconds.
    inference_ms: u64,
    /// Wall time of the tool calls run by the loop, in milliseconds, without double-counting nested calls.
    tools_ms: u64,
    /// Prompt tokens, accumulated over the `TokenUsage` events of the turn.
    prompt_tokens: u64,
    /// Completion tokens, accumulated over the `TokenUsage` events of the turn.
    completion_tokens: u64,
    /// Reasoning tokens the server reported, absent when none was reported.
    reasoning_tokens: Option<u64>,
    /// Time to first text of each started attempt, `None` when the attempt received no text fragment.
    ttft_ms: Vec<Option<u64>>,
    /// Decode window of the attempt in progress: milliseconds between its first generated fragment and the end of
    /// the call, `None` when the attempt received no fragment. Held until the usage of the attempt is recorded.
    pending_decode_ms: Option<u64>,
    /// Completion tokens the server reported for the attempts retained for the decode rate.
    decoded_tokens: u64,
    /// Decode time of the retained attempts, in milliseconds.
    decode_ms: u64,
}

impl Stats {
    /// Decode window below which an attempt is not retained for the decode rate: the provider did not really
    /// stream and the rate would be absurd (`src/session/event.sdd`).
    const MIN_DECODE_MS: u64 = 50;

    /// Notes one started attempt of the main runner and its duration, retries included.
    const fn note_attempt(&mut self, inference_ms: u64) {
        self.steps = self.steps.saturating_add(1);
        self.inference_ms = self.inference_ms.saturating_add(inference_ms);
    }

    /// Notes the time to first text of one started attempt, `None` when it received no text fragment.
    fn note_ttft(&mut self, ttft_ms: Option<u64>) {
        self.ttft_ms.push(ttft_ms);
    }

    /// Notes the decode window of one attempt, replacing the window of the previous attempt: milliseconds between
    /// its first generated fragment (`Text` or `Reasoning`) and the end of the call, `None` when the attempt
    /// received no fragment.
    const fn note_decode(&mut self, decode_ms: Option<u64>) {
        self.pending_decode_ms = decode_ms;
    }

    /// Notes the completion tokens the server reported for the attempt whose decode window is pending: the attempt
    /// is retained for the decode rate when its window reaches [`Stats::MIN_DECODE_MS`], and its tokens and its
    /// window join the rate. The pending window is consumed either way.
    const fn note_reported_completion(&mut self, completion: u64) {
        let Some(window) = self.pending_decode_ms.take() else {
            return;
        };
        if window >= Self::MIN_DECODE_MS {
            self.decoded_tokens = self.decoded_tokens.saturating_add(completion);
            self.decode_ms = self.decode_ms.saturating_add(window);
        }
    }

    /// Adds the wall time of one tool call.
    const fn add_tools_ms(&mut self, tools_ms: u64) {
        self.tools_ms = self.tools_ms.saturating_add(tools_ms);
    }

    /// Adds the values of one `TokenUsage` event of the turn.
    const fn note_usage(&mut self, prompt: u64, completion: u64) {
        self.prompt_tokens = self.prompt_tokens.saturating_add(prompt);
        self.completion_tokens = self.completion_tokens.saturating_add(completion);
    }

    /// Adds reasoning tokens the server reported, leaving the field absent when nothing was reported.
    fn note_reasoning(&mut self, reported: u64) {
        self.reasoning_tokens = Some(self.reasoning_tokens.unwrap_or(0).saturating_add(reported));
    }

    /// Builds the `TurnStats` event of the turn: the mean of the present `ttft_ms` values rounded down, absent when
    /// none is present, and the decode rate `decoded_tokens * 1_000_000 / decode_ms` rounded down with saturating
    /// arithmetic, absent when no attempt was retained for the rate (`src/session/event.sdd`).
    fn event(&self, turn: TurnId, elapsed_ms: u64) -> EventKind {
        let mean_ttft_ms = {
            let present: Vec<u64> = self.ttft_ms.iter().filter_map(|value| *value).collect();
            let count = u64::try_from(present.len()).unwrap_or(u64::MAX);
            let total: u64 = present.iter().copied().fold(0, u64::saturating_add);
            (count > 0).then(|| total.checked_div(count).unwrap_or(0))
        };
        let tokens_per_second_milli = (self.decode_ms > 0)
            .then(|| {
                self.decoded_tokens
                    .saturating_mul(1_000_000)
                    .checked_div(self.decode_ms)
            })
            .flatten();
        EventKind::TurnStats {
            turn,
            elapsed_ms,
            inference_ms: self.inference_ms,
            tools_ms: self.tools_ms,
            steps: self.steps,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            reasoning_tokens: self.reasoning_tokens,
            ttft_ms: self.ttft_ms.clone(),
            mean_ttft_ms,
            tokens_per_second_milli,
        }
    }
}

/// What changes during one turn.
struct TurnRun {
    turn: TurnId,
    cancel: TurnCancel,
    started: Timestamp,
    overrun_sent: bool,
    steps: u32,
    calls: u32,
    rhai_errors: u32,
    /// Whether the retry reminder of `agent-sessions/session#FR-16` was already sent since the last
    /// non-empty response.
    empty_retry: bool,
    /// Characters of reasoning fragments emitted as `ReasoningDelta` during the turn, against the ceiling of the
    /// profile (`agent-sessions/session#FR-21`).
    reasoning_emitted: u64,
    /// Duration in milliseconds of the reasoning of the last streamed response: from its first reasoning fragment to
    /// the first text fragment, or to the end of the call when no text came (`src/runtime/turn.sdd`, 0.12.0). The
    /// loop attaches it to the reasoning it persists; `None` when no reasoning fragment was streamed.
    reasoning_duration_ms: Option<u64>,
    /// Statistics of the turn, emitted as one `TurnStats` event before `TurnEnded`
    /// (`agent-sessions/session#FR-22`). Distinct from `steps`, which limits the iterations of the loop.
    stats: Stats,
    backoff: Backoff,
    /// The image references the turn knows of: the ones it submitted at admission and the ones its tool calls
    /// rendered and the loop stored (`src/session/image.sdd`). Their images leave the window rule only during the
    /// running turn, and a turn that ends without a valid answer marks them withheld.
    submitted_images: Vec<ImageRef>,
    /// The images the tool calls of the turn rendered and the loop has not stored yet: gathered per call as the
    /// calls complete, up to [`TOOL_IMAGES_PER_TURN`], then stored through the host port with the accompanying
    /// message after the results of the iteration (`src/session/image.sdd`, task 0.10.0).
    tool_images_pending: Vec<ImageData>,
    /// The number of rendered images the turn ignored because it reached [`TOOL_IMAGES_PER_TURN`]: the
    /// accompanying message ends with the note that says so.
    tool_images_ignored: usize,
}

/// Emits the events of a session, dated by the shared clock.
struct Emitter {
    session: SessionId,
    clock: Arc<dyn Clock>,
    sink: Arc<dyn EventSink>,
}

impl Emitter {
    fn emit(&self, kind: EventKind) {
        self.sink
            .emit(Event::new(self.session.clone(), self.clock.now(), kind));
    }
}

/// Holds back the end of a streamed text while it could still be the beginning of a secret cut between two fragments.
struct Masker<'red> {
    redactor: &'red Redactor,
    pending: String,
}

impl<'red> Masker<'red> {
    const fn new(redactor: &'red Redactor) -> Self {
        Self {
            redactor,
            pending: String::new(),
        }
    }

    /// Takes a fragment and returns the masked text that can be emitted now. The last characters that could start a secret
    /// stay held back for the next fragment.
    fn push(&mut self, fragment: &str) -> Option<String> {
        self.pending.push_str(fragment);
        let cut = self.cut();
        self.release(cut)
    }

    /// Returns the masked text still held back, at the end of the response.
    fn finish(&mut self) -> Option<String> {
        self.release(self.pending.len())
    }

    /// Emits the masked text before byte offset `cut` of the pending text, and keeps the rest.
    fn release(&mut self, cut: usize) -> Option<String> {
        let (head, tail) = self.pending.split_at_checked(cut)?;
        let text = self.redactor.redact(head);
        self.pending = tail.to_owned();
        (!text.is_empty()).then_some(text)
    }

    /// Byte offset up to which the pending text can be emitted: all of it but the longest suffix that is a strict
    /// prefix of a declared secret (`Redactor::pending_secret_start`), retreated to the beginning of a complete
    /// occurrence the cut would otherwise fall inside (`Redactor::occurrences`).
    fn cut(&self) -> usize {
        let start = self.redactor.pending_secret_start(&self.pending);
        self.redactor
            .occurrences(&self.pending)
            .iter()
            .find(|&&(begin, end)| begin < start && start < end)
            .map_or(start, |&(begin, _)| begin)
    }
}

/// Emits one masked reasoning fragment as a `ReasoningDelta`, under the per-turn ceiling of the profile
/// (`agent-sessions/session#FR-21`): the text beyond the remaining bound is truncated without cutting a character,
/// and once the bound is spent the later fragments are omitted. A `None` or a zero `cap` emits nothing.
fn emit_reasoning(emitter: &Emitter, turn: TurnId, cap: Option<u64>, sent: &mut u64, masked: &str) {
    let Some(cap) = cap else {
        return;
    };
    let remaining = cap.saturating_sub(*sent);
    let take = usize::try_from(remaining).unwrap_or(usize::MAX);
    let text: String = masked.chars().take(take).collect();
    if text.is_empty() {
        return;
    }
    *sent = sent.saturating_add(chars_of(&text));
    emitter.emit(EventKind::ReasoningDelta { turn, text });
}

/// Size of the session in tokens, from the usage the provider reports and from local estimates.
struct Tokens {
    tracker: Option<UsageTracker>,
    hint: NonZeroU64,
}

impl Tokens {
    fn new(hint: NonZeroU64) -> Self {
        Self {
            tracker: UsageTracker::new(ESTIMATE_MARGIN_PERCENT, hint.get()),
            hint,
        }
    }

    /// Estimate of `chars` characters, without margin.
    fn estimate(&self, chars: u64) -> u64 {
        estimate_tokens(chars, self.hint, 0)
    }

    fn session(&self) -> u64 {
        self.tracker.as_ref().map_or(0, UsageTracker::session_tokens)
    }

    const fn added(&mut self, tokens: u64) {
        if let Some(tracker) = self.tracker.as_mut() {
            tracker.note_added(tokens);
        }
    }

    const fn set_session(&mut self, tokens: u64) {
        if let Some(tracker) = self.tracker.as_mut() {
            tracker.set_session_estimate(tokens);
        }
    }

    fn compacted(&mut self, tokens: u64) {
        if let Some(tracker) = self.tracker.as_mut() {
            tracker.note_compaction();
        }
        self.set_session(tokens);
    }

    fn record(&mut self, agent: &str, usage: Option<ReportedUsage>, estimated_prompt: u64) {
        if let Some(tracker) = self.tracker.as_mut() {
            tracker.record_response(
                agent,
                usage.map(|reported| reported.prompt()),
                usage.map(|reported| reported.completion()),
                estimated_prompt,
            );
        }
    }
}

/// Number of characters, saturating.
fn chars_of(text: &str) -> u64 {
    u64::try_from(text.chars().count()).unwrap_or(u64::MAX)
}

/// Number of characters a message adds to a request: its text, and the name and arguments of its tool calls.
fn message_chars(message: &Message) -> u64 {
    match message {
        Message::System { content, .. }
        | Message::User { content, .. }
        | Message::ToolResult { content, .. } => chars_of(content),
        Message::Assistant {
            content, tool_calls, ..
        } => tool_calls.iter().fold(chars_of(content), |total, call| {
            total
                .saturating_add(chars_of(call.name()))
                .saturating_add(chars_of(&call.arguments().to_string()))
        }),
        Message::Boundary { .. } | Message::Discarded { .. } => 0,
    }
}

/// Number of characters of the messages.
fn messages_chars(messages: &[Message]) -> u64 {
    messages
        .iter()
        .fold(0, |total, message| total.saturating_add(message_chars(message)))
}

/// Number of characters of the system prompt and of the tool definitions of a segment.
fn context_chars(context: &SegmentContext) -> u64 {
    context
        .tool_definitions()
        .iter()
        .fold(chars_of(context.system_prompt()), |total, tool| {
            total.saturating_add(chars_of(&tool.to_string()))
        })
}

/// The messages of the current segment: those after the last `Compaction` boundary. A restore boundary is a mark in
/// the history, it does not cut it (`agent-sessions/session#FR-12`).
fn segment_messages(history: &History) -> &[Message] {
    let messages = history.messages();
    let start = messages
        .iter()
        .rposition(|message| {
            matches!(
                message,
                Message::Boundary {
                    kind: BoundaryKind::Compaction,
                    ..
                }
            )
        })
        .map_or(0, |boundary| boundary.saturating_add(1));
    messages.get(start..).unwrap_or_default()
}

/// The same message without its addition instant, and without the outcome a tool result carries: neither is message
/// content, neither ever enters a request to the model (`agent-sessions/session#FR-19`, `turn.sdd #152`).
fn without_instant(message: &Message) -> Message {
    match message {
        Message::System { content, .. } => Message::system(content),
        Message::User { content, images, .. } => Message::user_with_images(content, images.clone()),
        Message::Assistant {
            content,
            reasoning,
            tool_calls,
            ..
        } => Message::assistant(content, reasoning.clone(), tool_calls.clone()),
        Message::ToolResult {
            call_id,
            tool,
            content,
            original_chars,
            ..
        } => Message::tool_result(call_id, tool, content, *original_chars),
        Message::Boundary { kind, .. } => Message::boundary(*kind),
        Message::Discarded { cause, reasoning, .. } => Message::discarded(*cause, reasoning.clone()),
    }
}

/// The content `text` followed by the unavailable mention, separated by a space when `text` is not empty
/// (`agent-sessions/vision#FR-4`).
fn with_unavailable_mention(text: &str) -> String {
    if text.is_empty() {
        IMAGE_UNAVAILABLE_MENTION.to_owned()
    } else {
        format!("{text} {IMAGE_UNAVAILABLE_MENTION}")
    }
}

/// For each message, the number of completed turns that follow it: a completed turn is an assistant message
/// without a tool call and with non-empty text (`src/session/image.sdd`). A cancelled or failed turn appends no
/// such message, so it never counts; messages deposited during a turn and the reminders of the loop are user
/// messages, and never count either.
fn completed_turns_after(messages: &[Message]) -> Vec<usize> {
    let mut counts = vec![0; messages.len()];
    let mut running = 0usize;
    for (count, message) in counts.iter_mut().rev().zip(messages.iter().rev()) {
        *count = running;
        if let Message::Assistant {
            content, tool_calls, ..
        } = message
            && tool_calls.is_empty()
            && !content.trim().is_empty()
        {
            running = running.saturating_add(1);
        }
    }
    counts
}

/// The same JSON value with every string bounded by [`truncate_middle`] under `cap` characters, as the texts of an
/// event are (`turn.sdd 0.7.5`). Keys are left as they are: they are argument names the tool reads back, not texts.
fn bounded_arguments(value: &Value, cap: usize) -> Value {
    match value {
        Value::String(text) => Value::String(truncate_middle(text, cap).text().to_owned()),
        Value::Array(items) => Value::Array(items.iter().map(|item| bounded_arguments(item, cap)).collect()),
        Value::Object(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, item)| (key.clone(), bounded_arguments(item, cap)))
                .collect(),
        ),
        other @ (Value::Null | Value::Bool(_) | Value::Number(_)) => other.clone(),
    }
}

/// Whole milliseconds of `duration`, saturating.
fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// Name of an error class in the `InferenceRetry` event.
const fn class_name(class: ErrorClass) -> &'static str {
    match class {
        ErrorClass::Transient => "transient",
        ErrorClass::Permanent => "permanent",
        ErrorClass::ContextOverflow => "context_overflow",
    }
}

/// The result of a tool call, as the model receives it.
struct ToolOutput {
    text: String,
    original_chars: Option<u64>,
    cancelled: bool,
    /// The outcome the loop records on the result (`turn.sdd #152`), when the call ran and produced one.
    outcome: Option<ToolOutcome>,
}

impl ToolOutput {
    const fn error(text: String) -> Self {
        Self {
            text,
            original_chars: None,
            cancelled: false,
            outcome: None,
        }
    }
}

/// How one model call ended.
enum Attempt {
    Response(InferenceResponse),
    Error(InferenceError),
    Cancelled,
}

/// What the model returned after the retries and the compaction of an overflow, or why the turn stops.
enum Inference {
    Response(InferenceResponse),
    End(Finish),
}

/// The shared hook the runner calls on its state just before every save (`src/runtime/turn.sdd`).
type BeforeSave = Arc<dyn Fn(&mut SessionState) + Send + Sync>;

/// Runs the turns of one session.
#[non_exhaustive]
pub struct TurnRunner<P, C, S> {
    provider: P,
    strategy: C,
    profile: ResolvedProfile,
    context: SegmentContext,
    pad: Scratchpad,
    store: S,
    state: SessionState,
    config: TurnConfig,
    inbox: UserInbox,
    emitter: Emitter,
    tokens: Tokens,
    agent: String,
    natives: BTreeMap<String, Arc<dyn NativeTool>>,
    edits: Option<Arc<SessionEdits>>,
    before_save: Option<BeforeSave>,
}

impl<P, C, S> std::fmt::Debug for TurnRunner<P, C, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurnRunner")
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

impl<P: InferenceProvider, C: CompactionStrategy, S: SessionStore> TurnRunner<P, C, S> {
    /// Builds the runner of a session. A state without segment gets its `Start` segment, with `context`. On a restored
    /// state, a `context` that differs from the last persisted segment (equality of [`SegmentContext`]) opens a `Restore`
    /// segment, marked in the history, before the first request; an identical context adds nothing
    /// (`agent-sessions/session#FR-11`, `miryad-org/lymaille#23`).
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "the signature is the contract of src/runtime/turn.sdd: eight distinct collaborators of one session"
    )]
    pub fn new(
        provider: P,
        strategy: C,
        profile: ResolvedProfile,
        context: SegmentContext,
        pad: Scratchpad,
        store: S,
        mut state: SessionState,
        config: TurnConfig,
    ) -> Self {
        if state.segments().is_empty() {
            state.push_segment(Segment::new(
                BoundaryKind::Start,
                context.clone(),
                config.clock.now(),
            ));
        } else if state
            .segments()
            .last()
            .is_some_and(|last| last.context() != &context)
        {
            // The context of a restored session was re-rendered and differs from what the model last received: the
            // request must carry it, so a Restore segment opens here. Its boundary is a mark in the history, never a
            // cut (`agent-sessions/session#FR-11`, `FR-12`).
            let now = config.clock.now();
            state.push_message(Message::boundary(BoundaryKind::Restore), now);
            state.push_segment(Segment::new(BoundaryKind::Restore, context.clone(), now));
        }
        let mut tokens = Tokens::new(profile.tokenization_hint());
        let chars = context_chars(&context).saturating_add(messages_chars(segment_messages(state.history())));
        tokens.set_session(tokens.estimate(chars));
        let emitter = Emitter {
            session: state.id().clone(),
            clock: Arc::clone(&config.clock),
            sink: Arc::clone(&config.sink),
        };
        let agent = config
            .agent
            .clone()
            .unwrap_or_else(|| state.agent().name().to_owned());
        Self {
            provider,
            strategy,
            profile,
            context,
            pad,
            store,
            state,
            config,
            inbox: UserInbox::default(),
            emitter,
            tokens,
            agent,
            natives: BTreeMap::new(),
            edits: None,
            before_save: None,
        }
    }

    /// Registers a native tool: the turn loop calls it by its name, with the arguments of the model, without the scratchpad.
    /// Chainable with `?`, and the runner stays usable after a refusal.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::InvalidNativeTool`] when the name is `rhai_pad` or a native tool of this name is already
    /// registered; the runner is then unchanged.
    pub fn with_native_tool(&mut self, tool: Arc<dyn NativeTool>) -> SessionResult<&mut Self> {
        let name = tool.name().to_owned();
        if name == RHAI_PAD_TOOL || self.natives.contains_key(&name) {
            return Err(SessionError::InvalidNativeTool { name });
        }
        let _previous = self.natives.insert(name, tool);
        Ok(self)
    }

    /// Connects the cell of session edits that the `session` module fills: after each tool call the loop empties it and
    /// applies the title and the review flags it holds. Chainable.
    pub fn with_session_edits(&mut self, edits: Arc<SessionEdits>) -> &mut Self {
        self.edits = Some(edits);
        self
    }

    /// Returns the inbox of the session.
    #[must_use]
    pub fn inbox(&self) -> UserInbox {
        self.inbox.clone()
    }

    /// Installs `inbox` in place of the box `new` creates, before any turn. Chainable, like
    /// [`Self::with_session_edits`]. Clones of one box share its queue, so a host that keeps a handle can feed the
    /// mounted runner without holding it; [`Self::inbox`] keeps handing back the box that is mounted.
    pub fn with_inbox(&mut self, inbox: UserInbox) -> &mut Self {
        self.inbox = inbox;
        self
    }

    /// Installs the shared hook called on the state of the runner **just before every save**: it modifies the state
    /// the runner keeps, not a copy. A turn with no save (a lease lost) calls nothing. Chainable, like
    /// [`Self::with_session_edits`].
    ///
    /// The runner holds a single hook slot, which the session facade ([`crate::SessionHost`]) occupies when it is
    /// equipped by its `with_events`: a host that calls this on the runner the facade mounted replaces the facade's
    /// harvest.
    pub fn with_before_save(&mut self, hook: BeforeSave) -> &mut Self {
        self.before_save = Some(hook);
        self
    }

    /// Returns the current state of the session.
    #[must_use]
    pub const fn state(&self) -> &SessionState {
        &self.state
    }

    /// Runs one turn for the message `text`, under the cancellation handle `cancel` of the turn: [`Self::run_turn_until`]
    /// with a stop condition that is never true.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::run_turn_until`].
    pub async fn run_turn(&mut self, text: &str, cancel: &CancelHandle) -> SessionResult<TurnOutput> {
        self.run_turn_until(text, cancel, &|| false).await
    }

    /// Runs one turn for the message `text`, under the cancellation handle `cancel` of the turn (the root handle of the
    /// configuration also cancels it). The model is called until a response without tool call; a failure of the model is
    /// an outcome, not an error. A lease lost during the turn (`agent-sessions/session#FR-17`) is an outcome too: the
    /// outcome is `Cancelled`, `TurnLeaseLost` is emitted before `TurnEnded`, and the state is not saved.
    ///
    /// The stop condition `stop` is checked after each iteration whose tool calls have run and whose inbox has been
    /// drained: when it is true, the turn ends `Valid` with the masked content of that iteration's assistant message,
    /// without a further request (`agent-sessions/delegation#FR-15`). A cancellation during the tools takes precedence and
    /// ends the turn `Cancelled`. The condition is never checked before the first request, nor on a response without tool
    /// call, which ends the turn anyway. A single `TurnStats` event reporting the measures of the turn is emitted
    /// immediately before `TurnEnded`, whatever the outcome (`agent-sessions/session#FR-22`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::SessionError::TurnActive`] when a turn is already active for the session, in which case nothing is
    /// modified, [`crate::SessionError::TurnLock`] when the turn gate of the host fails for a reason of its own, and
    /// [`crate::SessionError::Store`] when the save at the end of the turn fails: the turn is then over. An error of the
    /// loop itself, such as [`crate::SessionError::PendingToolCall`] when a user message is refused while a tool call waits
    /// for its result, is returned too, after a single `TurnStats` and a failed `TurnEnded` with an empty response, with no
    /// signal and no save.
    pub async fn run_turn_until(
        &mut self,
        text: &str,
        cancel: &CancelHandle,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> SessionResult<TurnOutput> {
        let permit = self.config.turn_lock.try_begin(self.state.id().clone()).await?;
        let lost = permit.lost();
        let turn = self
            .state
            .signals()
            .keys()
            .next_back()
            .map_or(TurnId::new(1), |last| last.next());
        let mut run = TurnRun {
            turn,
            cancel: TurnCancel::new(cancel, &self.config.cancel, &lost),
            started: self.config.clock.now(),
            overrun_sent: false,
            steps: 0,
            calls: 0,
            rhai_errors: 0,
            empty_retry: false,
            reasoning_emitted: 0,
            reasoning_duration_ms: None,
            stats: Stats::default(),
            backoff: Backoff::new(),
            submitted_images: Vec::new(),
            tool_images_pending: Vec::new(),
            tool_images_ignored: 0,
        };
        self.emitter.emit(EventKind::TurnStarted { turn });
        let finish = match self.drive(&mut run, text, stop).await {
            Ok(finish) => finish,
            // A failure of the loop after `TurnStarted` finalizes the turn as it is prescribed: the statistics,
            // then the failure, with no signal and no save, and the error itself is returned.
            Err(error) => {
                drop(permit);
                self.fail_after_started(&run, turn);
                return Err(error);
            }
        };
        // The last reading of the lease-loss signal, just before the save: cancelled, the save is omitted and the
        // turn ends as a cancellation even though the answer was complete (`agent-sessions/session#FR-17`).
        let lease_lost = lost.is_cancelled();
        let (outcome, response) = if lease_lost {
            (Outcome::Cancelled, String::new())
        } else {
            (finish.outcome, finish.response)
        };
        // A turn that ends without a valid answer never sends the images it stored again: the references of its
        // message — the ones its tools rendered, as the ones it submitted — are marked withheld in the history,
        // before the save of the turn (`src/session/image.sdd`, scenario « textes et cas limites des images
        // d'outils »).
        if outcome != Outcome::Valid && !run.submitted_images.is_empty() {
            self.state.mark_images_withheld(&run.submitted_images);
        }
        self.record_signals(&run, outcome);
        let mut saved = Ok(());
        if lease_lost {
            self.emitter.emit(EventKind::TurnLeaseLost { turn });
        } else {
            if let Some(hook) = &self.before_save {
                hook(&mut self.state);
            }
            saved = self.store.save(&self.state).await;
        }
        drop(permit);
        // The statistics of the turn, emitted once immediately before `TurnEnded`, whatever the outcome, including a
        // lost lease (`agent-sessions/session#FR-22`).
        self.emitter.emit(self.turn_stats_event(&run, turn));
        self.emitter.emit(EventKind::TurnEnded {
            turn,
            outcome,
            response: response.clone(),
        });
        saved?;
        Ok(TurnOutput {
            outcome,
            response,
            calls: run.calls,
        })
    }

    /// Runs one turn for the message `text` with the images `images`, under the cancellation handle `cancel` of the
    /// turn. The submission checks run before anything else — no event, no model call, no storing, and the session is
    /// left untouched on any refusal (`agent-sessions/vision#FR-3`, `FR-4`); then every image is stored through the
    /// host port, the message is appended to the history with the references the port gave it, and the turn runs
    /// like [`Self::run_turn`], which keeps its meaning (`agent-sessions/vision#FR-1`, `DEC-1`). An empty image list
    /// carries no image: no check runs, and the turn runs like [`Self::run_turn`].
    ///
    /// The bytes of an image never enter a lymaille error, trace, event or `Debug`. The `rig-core` dependency the
    /// `rig` feature drives does log the body of every request at the `TRACE` level, images included as text: the
    /// host that enables that level sets the filter itself, to keep image bytes out of its logs
    /// (`agent-sessions/vision#FR-8`).
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::Image`] when the submission is refused: the profile does not declare vision, the host
    /// provided no image store, an image is empty, above the maximum image size, or its first bytes do not match its
    /// declared media type. [`SessionError::TurnActive`] when a turn is already active for the session,
    /// [`SessionError::TurnLock`] when the turn gate of the host fails, and [`SessionError::Store`] when the port
    /// fails to store an image or the save at the end of the turn fails.
    pub async fn run_turn_with_images(
        &mut self,
        text: &str,
        images: Vec<ImageData>,
        cancel: &CancelHandle,
    ) -> SessionResult<TurnOutput> {
        ImageData::check_submission(self.profile.vision(), self.config.image_store.is_some(), &images)?;
        let permit = self.config.turn_lock.try_begin(self.state.id().clone()).await?;
        let lost = permit.lost();
        let turn = self
            .state
            .signals()
            .keys()
            .next_back()
            .map_or(TurnId::new(1), |last| last.next());
        let mut run = TurnRun {
            turn,
            cancel: TurnCancel::new(cancel, &self.config.cancel, &lost),
            started: self.config.clock.now(),
            overrun_sent: false,
            steps: 0,
            calls: 0,
            rhai_errors: 0,
            empty_retry: false,
            reasoning_emitted: 0,
            reasoning_duration_ms: None,
            stats: Stats::default(),
            backoff: Backoff::new(),
            submitted_images: Vec::new(),
            tool_images_pending: Vec::new(),
            tool_images_ignored: 0,
        };
        self.emitter.emit(EventKind::TurnStarted { turn });
        let finish = match self.drive_with_images(&mut run, text, images, &|| false).await {
            Ok(finish) => finish,
            // A failure of the loop after `TurnStarted` finalizes the turn as it is prescribed for `run_turn`.
            Err(error) => {
                drop(permit);
                self.fail_after_started(&run, turn);
                return Err(error);
            }
        };
        // The last reading of the lease-loss signal, just before the save, as in `run_turn_until`.
        let lease_lost = lost.is_cancelled();
        let (outcome, response) = if lease_lost {
            (Outcome::Cancelled, String::new())
        } else {
            (finish.outcome, finish.response)
        };
        // A turn that ends without a valid answer never sends the images it stored again: the references of its
        // message — the ones it submitted and the ones its tools rendered — are marked withheld in the history,
        // before the save of the turn, and the mark survives the save and the restore (`src/session/image.sdd`).
        if outcome != Outcome::Valid && !run.submitted_images.is_empty() {
            self.state.mark_images_withheld(&run.submitted_images);
        }
        self.record_signals(&run, outcome);
        let mut saved = Ok(());
        if lease_lost {
            self.emitter.emit(EventKind::TurnLeaseLost { turn });
        } else {
            if let Some(hook) = &self.before_save {
                hook(&mut self.state);
            }
            saved = self.store.save(&self.state).await;
        }
        drop(permit);
        self.emitter.emit(self.turn_stats_event(&run, turn));
        self.emitter.emit(EventKind::TurnEnded {
            turn,
            outcome,
            response: response.clone(),
        });
        saved?;
        Ok(TurnOutput {
            outcome,
            response,
            calls: run.calls,
        })
    }

    /// Runs the submission checks of an image submission without storing anything and without opening a turn: the
    /// profile must declare vision, the host must have provided the image store, and every image must not be empty,
    /// must not exceed [`crate::session::MAX_IMAGE_BYTES`], and its first bytes must match its declared media type.
    /// The checks are the ones [`Self::run_turn_with_images`] runs first, in the same order, so the host can refuse
    /// a send before replying to it (`src/runtime/turn.sdd`). An empty list carries no image: no check runs.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::Image`] wrapping [`crate::session::ImageError::VisionNotDeclared`],
    /// [`crate::session::ImageError::StoreUnavailable`], [`crate::session::ImageError::EmptyImage`],
    /// [`crate::session::ImageError::TooLarge`] or [`crate::session::ImageError::MediaTypeMismatch`]; no error
    /// carries the bytes of an image. Nothing is stored, no event is emitted, and the session is left untouched.
    pub fn check_images(&self, images: &[ImageData]) -> SessionResult<()> {
        ImageData::check_submission(self.profile.vision(), self.config.image_store.is_some(), images)
    }

    /// Runs a script outside of a turn, exactly like a `rhai_pad` call of the model: the same presentation, the same
    /// bounds, the same masking and the same `Script` event, and the pad is kept. It runs under the turn gate, without
    /// any call to the model and without adding any message to the history, then it saves the state (the hook of
    /// [`Self::with_before_save`] included). It gives back the text the model would have received and tells whether the
    /// script failed (`src/runtime/turn.sdd`, 0.11.0, an external agent like the ACP of vanyline).
    ///
    /// The script sees the cancellation handle `cancel` merged with the root handle of the configuration and with the
    /// lease-loss signal of the permit, as the scripts of a turn see theirs.
    ///
    /// The end follows the rules of a turn: a lease lost during the script emits `TurnLeaseLost`, saves nothing and
    /// gives back [`crate::SessionError::TurnLock`] with the fixed reason `turn lease lost`; otherwise the session
    /// edits the script asked for apply, masked and bounded, before the save. A cancelled or failed script saves the
    /// state too.
    ///
    /// The images a module rendered during the run are thrown away before the return — no following turn receives
    /// them — and the text given back ends with `[images ignorées hors tour : N]` when the run rendered `N` of them.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SessionError::TurnActive`] when a turn is already active for the session, and
    /// [`crate::SessionError::TurnLock`] when the turn gate of the host fails for a reason of its own: nothing is
    /// modified in both cases. [`crate::SessionError::TurnLock`] with the fixed reason `turn lease lost` when the
    /// lease of the run was lost during the script: the event `TurnLeaseLost` is emitted and the state is not saved.
    /// [`crate::SessionError::Store`] when the save after the script fails.
    pub async fn run_pad(&mut self, script: &str, cancel: &CancelHandle) -> SessionResult<(String, bool)> {
        let permit = self.config.turn_lock.try_begin(self.state.id().clone()).await?;
        let lost = permit.lost();
        // The identifier the session would give its next turn, as a turn names itself: the lease-loss event of the
        // run carries it (`src/runtime/turn.sdd`, 0.11.0).
        let turn = self
            .state
            .signals()
            .keys()
            .next_back()
            .map_or(TurnId::new(1), |last| last.next());
        // A run without a turn: the script path only needs the merged cancellation and the counter of Rhai errors,
        // which tells whether the script failed.
        let mut run = TurnRun {
            turn,
            cancel: TurnCancel::new(cancel, &self.config.cancel, &lost),
            started: self.config.clock.now(),
            overrun_sent: false,
            steps: 0,
            calls: 0,
            rhai_errors: 0,
            empty_retry: false,
            reasoning_emitted: 0,
            reasoning_duration_ms: None,
            stats: Stats::default(),
            backoff: Backoff::new(),
            submitted_images: Vec::new(),
            tool_images_pending: Vec::new(),
            tool_images_ignored: 0,
        };
        let mut output = self.run_script(&mut run, script).await;
        let failed = run.rhai_errors > 0;
        drop(run);
        // Images rendered outside a turn never reach the next turn: the collector is thrown away before the return,
        // and the text given back ends with the note that says how many images were ignored
        // (`src/runtime/turn.sdd`, 0.11.0).
        if let Some(collector) = &self.config.image_collector {
            let ignored = collector.take().len();
            if ignored > 0 {
                output.text.push('\n');
                let _written = write!(output.text, "[images ignor\u{e9}es hors tour : {ignored}]");
            }
        }
        // The lease-loss rule of a turn applies here: the state is not saved, the loss is told by the event, and the
        // call renders the fixed error (`src/runtime/turn.sdd`, 0.11.0).
        if lost.is_cancelled() {
            self.emitter.emit(EventKind::TurnLeaseLost { turn });
            return Err(SessionError::TurnLock("turn lease lost".to_owned()));
        }
        // The edits the script asked for apply before the save, as after each tool call of a turn.
        self.apply_session_edits();
        if let Some(hook) = &self.before_save {
            hook(&mut self.state);
        }
        self.store.save(&self.state).await?;
        drop(permit);
        Ok((output.text, failed))
    }

    /// The definition of the `rhai_pad` tool, as the model receives it: name, description and schema
    /// (`src/runtime/turn.sdd`, 0.11.0). The value is constant: two calls give the same value.
    #[must_use]
    pub fn pad_definition() -> Value {
        rhai_pad_definition()
    }

    /// The tool definitions the model would receive at the next turn: `rhai_pad` first, then the registered native
    /// tools, in the same order and under the same form as the request carries them (`src/runtime/turn.sdd`, 0.13.0,
    /// an external agent like the ACP of vanyline). They are read from the context of the current segment, the one
    /// the request builder `build_request` sends, so they cannot diverge from what the model receives. Neither the
    /// model is called nor the state modified.
    #[must_use]
    pub fn offered_tools(&self) -> Vec<Value> {
        self.request_context().tool_definitions().to_vec()
    }

    /// The system text the next turn would send: the instructions of the agent and the presentation of the toolsets
    /// and the skills the host rendered into the segment context (`src/runtime/turn.sdd`, 0.13.0). It is read from
    /// the context of the current segment, the one the request builder `build_request` sends, so it cannot diverge
    /// from what the model receives. Neither the model is called nor the state modified.
    #[must_use]
    #[expect(
        clippy::unused_async,
        reason = "the signature is the contract of src/runtime/turn.sdd (« TurnRunner::instructions() (asynchrone) »); the system text is already rendered in the segment context, so nothing is awaited"
    )]
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "same signature reason as `unused_async`: the two variants of the lint see the same async signature of src/runtime/turn.sdd"
    )]
    pub async fn instructions(&self) -> String {
        self.request_context().system_prompt().to_owned()
    }

    /// Runs one of the tools [`Self::offered_tools`] renders, as a call of the model: the same bounds, the same
    /// masking and the same events, and it gives back the text the model would have received and tells whether the
    /// call failed (`src/runtime/turn.sdd`, 0.13.0). `rhai_pad` takes the `script` argument and follows
    /// [`Self::run_pad`]; a native tool follows the same turn gate, lease and save rules as `run_pad`. A name
    /// `offered_tools` does not render, or arguments that cannot be read, give `(fixed message, true)` without
    /// running anything: no event, no save, and the state untouched.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::run_pad`]: [`crate::SessionError::TurnActive`] when a turn is already active for the
    /// session, [`crate::SessionError::TurnLock`] when the turn gate of the host fails for a reason of its own or
    /// the lease of the run was lost during the call (the event `TurnLeaseLost` is emitted and the state is not
    /// saved), and [`crate::SessionError::Store`] when the save after the call fails. A refusal of an unknown name
    /// or of unreadable arguments is a value of the call, not an error.
    pub async fn run_tool(
        &mut self,
        name: &str,
        arguments: &Value,
        cancel: &CancelHandle,
    ) -> SessionResult<(String, bool)> {
        if name == RHAI_PAD_TOOL {
            // `rhai_pad` takes the `script` argument and follows `run_pad`; unreadable arguments run nothing and
            // are a recorded failure, as the missing-script result of the loop.
            return match arguments.get("script").and_then(Value::as_str) {
                Some(script) => self.run_pad(script, cancel).await,
                None => Ok((MISSING_SCRIPT.to_owned(), true)),
            };
        }
        // Only the tools `offered_tools` renders run: a name the next request does not carry is refused with the
        // fixed message that names the tool, as the loop refuses an unknown call, without running anything.
        let is_offered = self
            .offered_tools()
            .iter()
            .any(|tool| tool.get("name").and_then(Value::as_str) == Some(name));
        let Some(tool) = self.natives.get(name).cloned().filter(|_| is_offered) else {
            return Ok((format!("unknown tool `{name}`"), true));
        };
        let permit = self.config.turn_lock.try_begin(self.state.id().clone()).await?;
        let lost = permit.lost();
        // The identifier the session would give its next turn, as a turn names itself: the lease-loss event of the
        // run carries it, as the one of `run_pad`.
        let turn = self
            .state
            .signals()
            .keys()
            .next_back()
            .map_or(TurnId::new(1), |last| last.next());
        // A run without a turn: the native path only needs the merged cancellation to run the call under it.
        let run = TurnRun {
            turn,
            cancel: TurnCancel::new(cancel, &self.config.cancel, &lost),
            started: self.config.clock.now(),
            overrun_sent: false,
            steps: 0,
            calls: 0,
            rhai_errors: 0,
            empty_retry: false,
            reasoning_emitted: 0,
            reasoning_duration_ms: None,
            stats: Stats::default(),
            backoff: Backoff::new(),
            submitted_images: Vec::new(),
            tool_images_pending: Vec::new(),
            tool_images_ignored: 0,
        };
        let output = self.run_native(tool.as_ref(), arguments, &run).await;
        // The call failed when the tool answered an error; a cancelled call produced no result, as a cancelled
        // script is no failure of the pad in `run_pad`.
        let failed = output
            .outcome
            .as_ref()
            .is_some_and(|outcome| outcome.error().is_some());
        drop(run);
        // The lease-loss rule of `run_pad` applies here: the state is not saved, the loss is told by the event,
        // and the call renders the fixed error.
        if lost.is_cancelled() {
            self.emitter.emit(EventKind::TurnLeaseLost { turn });
            return Err(SessionError::TurnLock("turn lease lost".to_owned()));
        }
        // The edits the call asked for apply before the save, as after each tool call of a turn.
        self.apply_session_edits();
        if let Some(hook) = &self.before_save {
            hook(&mut self.state);
        }
        self.store.save(&self.state).await?;
        drop(permit);
        Ok((output.text, failed))
    }

    /// The `TurnStats` event of the turn, measured from its start to now (`agent-sessions/session#FR-22`).
    fn turn_stats_event(&self, run: &TurnRun, turn: TurnId) -> EventKind {
        let elapsed_ms = self
            .config
            .clock
            .now()
            .as_millis()
            .saturating_sub(run.started.as_millis());
        run.stats.event(turn, elapsed_ms)
    }

    /// Finalizes a turn whose loop failed after `TurnStarted`: one `TurnStats`, then `TurnEnded` as a failure with an
    /// empty response, with no signal and no save (`agent-sessions/session#FR-22`).
    fn fail_after_started(&self, run: &TurnRun, turn: TurnId) {
        self.emitter.emit(self.turn_stats_event(run, turn));
        self.emitter.emit(EventKind::TurnEnded {
            turn,
            outcome: Outcome::Failed,
            response: String::new(),
        });
    }

    /// Records the quality signals of the turn.
    fn record_signals(&mut self, run: &TurnRun, outcome: Outcome) {
        let mut signals = RunSignals::new(
            self.agent.as_str(),
            self.profile.name(),
            self.state.toolset_versions().clone(),
        );
        for _ in 0..run.rhai_errors {
            signals.record_rhai_error();
        }
        signals.finish(outcome);
        self.state.record_signals(run.turn, signals);
    }

    /// The iterations of the turn, until a final response or a stop.
    async fn drive(
        &mut self,
        run: &mut TurnRun,
        text: &str,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> SessionResult<Finish> {
        if let Some(finish) = self.admit(run, text).await? {
            return Ok(finish);
        }
        self.iterate(run, stop).await
    }

    /// The iterations of a turn whose user message carries images: the message is admitted first — every image is
    /// stored through the host port and the message is appended with its references — then the same iterations as
    /// [`Self::drive`] (`agent-sessions/vision#FR-1`, `DEC-1`).
    async fn drive_with_images(
        &mut self,
        run: &mut TurnRun,
        text: &str,
        images: Vec<ImageData>,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> SessionResult<Finish> {
        if let Some(finish) = self.admit_images(run, text, images).await? {
            return Ok(finish);
        }
        self.iterate(run, stop).await
    }

    /// The iterations shared by every drive: each one checks before a request, calls the model, and handles the
    /// response, until a final response without tool call or a stop.
    async fn iterate(
        &mut self,
        run: &mut TurnRun,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> SessionResult<Finish> {
        loop {
            if let Some(finish) = self.begin_iteration(run).await {
                return Ok(finish);
            }
            let response = match self.infer(run).await {
                Inference::Response(response) => response,
                Inference::End(finish) => return Ok(finish),
            };
            if let Some(finish) = self.handle_response(run, &response, stop).await? {
                return Ok(finish);
            }
        }
    }

    /// Checks the incoming message against the budget, compacts first when it would not fit, and appends it.
    async fn admit(&mut self, run: &TurnRun, text: &str) -> SessionResult<Option<Finish>> {
        let message = self.tokens.estimate(chars_of(text));
        let system = self.tokens.estimate(context_chars(&self.context));
        if self.config.budget.check_user_message(system, message).is_err() {
            return Ok(Some(Finish::failed()));
        }
        let due = self
            .config
            .budget
            .needs_compaction(self.tokens.session().saturating_add(message));
        if due && let Some(finish) = self.compact(run).await {
            return Ok(Some(finish));
        }
        self.state
            .push_message(Message::user(text), self.config.clock.now());
        self.tokens.added(message);
        self.drain_inbox()?;
        Ok(None)
    }

    /// Checks the incoming message with images against the budget, compacts first when it would not fit, stores every
    /// image through the host port, and appends the message with the references the port gave it
    /// (`agent-sessions/vision#DEC-1`). The estimate of the message counts [`SENT_IMAGE_CHARS`] characters per image
    /// submitted, exactly as the request estimate does (`src/session/image.sdd`): an admission too large compacts
    /// before the message is placed, or is refused. The submission refusals ran before the turn began; a failure of
    /// the port here is a [`SessionError::Store`].
    async fn admit_images(
        &mut self,
        run: &mut TurnRun,
        text: &str,
        images: Vec<ImageData>,
    ) -> SessionResult<Option<Finish>> {
        let image_chars = u64::try_from(images.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(SENT_IMAGE_CHARS);
        let message = self.tokens.estimate(chars_of(text).saturating_add(image_chars));
        let system = self.tokens.estimate(context_chars(&self.context));
        if self.config.budget.check_user_message(system, message).is_err() {
            return Ok(Some(Finish::failed()));
        }
        let due = self
            .config
            .budget
            .needs_compaction(self.tokens.session().saturating_add(message));
        if due && let Some(finish) = self.compact(run).await {
            return Ok(Some(finish));
        }
        // The submission check refused a missing port before the turn began, and an empty list carries no image:
        // the port is needed only once there is an image to store.
        let mut references = Vec::with_capacity(images.len());
        if let Some(port) = self.config.image_store.as_deref() {
            for image in &images {
                references.push(port.put_image(self.state.id(), image).await?);
            }
        }
        self.state.push_message(
            Message::user_with_images(text, references.clone()),
            self.config.clock.now(),
        );
        // The references the loop stored for this turn: the images of these references leave the window rule only
        // during the running turn (`src/session/image.sdd`).
        run.submitted_images = references;
        self.tokens.added(message);
        self.drain_inbox()?;
        Ok(None)
    }

    /// Appends the messages the host sent during the turn. They follow the results of the iteration.
    fn drain_inbox(&mut self) -> SessionResult<()> {
        for text in self.inbox.drain() {
            let tokens = self.tokens.estimate(chars_of(&text));
            self.state.push_user_during_turn(text, self.config.clock.now())?;
            self.tokens.added(tokens);
        }
        Ok(())
    }

    /// Before each request: cancellation, overrun, limit of iterations, and compaction.
    async fn begin_iteration(&mut self, run: &mut TurnRun) -> Option<Finish> {
        if run.cancel.is_cancelled() {
            return Some(Finish::cancelled());
        }
        self.check_overrun(run);
        if run.steps >= self.config.max_steps {
            return Some(Finish {
                outcome: Outcome::Failed,
                response: MAX_STEPS_MESSAGE.to_owned(),
            });
        }
        run.steps = run.steps.saturating_add(1);
        if self.config.budget.needs_compaction(self.tokens.session()) {
            return self.compact(run).await;
        }
        None
    }

    /// Emits `Overrun` once, when the configured delay has elapsed.
    fn check_overrun(&self, run: &mut TurnRun) {
        let Some(limit) = self.config.overrun else {
            return;
        };
        let elapsed = self
            .config
            .clock
            .now()
            .as_millis()
            .saturating_sub(run.started.as_millis());
        if !run.overrun_sent && elapsed > millis(limit) {
            run.overrun_sent = true;
            self.emitter.emit(EventKind::Overrun { elapsed_ms: elapsed });
        }
    }

    /// Compacts the history and opens a new segment. `Some` when the turn must stop.
    async fn compact(&mut self, run: &TurnRun) -> Option<Finish> {
        let before = self.tokens.session();
        let compacted = run
            .cancel
            .guard(self.strategy.compact(self.state.history(), None))
            .await;
        match compacted {
            None => Some(Finish::cancelled()),
            Some(Err(_error)) => Some(Finish::failed()),
            Some(Ok(messages)) => {
                let chars = context_chars(&self.context).saturating_add(messages_chars(&messages));
                for message in messages {
                    self.state.push_message(message, self.config.clock.now());
                }
                self.state.push_segment(Segment::new(
                    BoundaryKind::Compaction,
                    self.context.clone(),
                    self.config.clock.now(),
                ));
                let tokens = self.tokens.estimate(chars);
                self.tokens.compacted(tokens);
                self.emitter.emit(EventKind::ContextCompacted {
                    before,
                    after: self.tokens.session(),
                });
                None
            }
        }
    }

    /// The bytes of the images the request must carry, parallel to `messages`: entry `i` holds the bytes of the
    /// images of message `i` to send, in the order of its references.
    ///
    /// The window counts turns, not messages (`src/session/image.sdd`): a message sends its images during the turn
    /// that submitted them — the references the loop knows — and once more while exactly one completed turn follows
    /// it, a completed turn being an assistant message without a tool call and with non-empty text. The images of a
    /// turn left without an answer (a failure, a cancellation) never leave again: the turn marks the references it
    /// submitted withheld in the history, before its save, and a withheld reference is never read back again,
    /// whatever the completed turns that follow its message and after a restore. Messages deposited during a turn
    /// and the reminders of the loop are user messages, never turns. An image is read back by the port only while
    /// its message stays inside the window, and only when the profile of the turn sees (`agent-sessions/vision#FR-1`).
    /// Beyond the window, or when the profile does not see, the references stay and the provider writes the
    /// `[image]` mention. A reference that fails to read back leaves the message of the request and the message
    /// carries [`IMAGE_UNAVAILABLE_MENTION`] instead, so the provider does not write a second mention
    /// (`agent-sessions/vision#FR-4`); the warning carries no image identifier nor byte. The history is never
    /// touched: only this copy of the request changes.
    async fn request_images(&self, messages: &mut [Message], submitted: &[ImageRef]) -> Vec<Vec<ImageData>> {
        let mut images: Vec<Vec<ImageData>> = messages.iter().map(|_| Vec::new()).collect();
        if !self.profile.vision() {
            return images;
        }
        let completed_after = completed_turns_after(messages);
        for ((index, message), completed) in messages.iter_mut().enumerate().zip(completed_after) {
            let Message::User {
                content,
                images: references,
                ..
            } = message
            else {
                continue;
            };
            // The running turn sends the images it submitted, whatever the turns that follow their message; the
            // next turn sends them once more, while exactly one completed turn follows it. A message carrying a
            // withheld reference leaves the request untouched — the loop marks the references of a turn together,
            // when it ends without a valid answer — so its references stay and the provider writes the `[image]`
            // mention for each.
            let withheld = references.iter().any(ImageRef::withheld);
            let submitted_here = references
                .iter()
                .any(|reference| submitted.iter().any(|known| known.id() == reference.id()));
            let kept = !withheld && (submitted_here || completed == KEPT_IMAGE_TURNS.saturating_sub(1));
            if !kept || references.is_empty() {
                continue;
            }
            let (text, kept_references, sent) = self.image_message(content, references).await;
            *message = Message::user_with_images(text, kept_references);
            if let Some(slot) = images.get_mut(index) {
                *slot = sent;
            }
        }
        images
    }

    /// The content, the kept references and the bytes to send of one user message, after the read-back of its
    /// images: a reference that fails to read back leaves the message and the content carries
    /// [`IMAGE_UNAVAILABLE_MENTION`] in its place (`agent-sessions/vision#FR-4`).
    async fn image_message(
        &self,
        content: &str,
        references: &[ImageRef],
    ) -> (String, Vec<ImageRef>, Vec<ImageData>) {
        let mut text = content.to_owned();
        let mut kept_references: Vec<ImageRef> = Vec::new();
        let mut sent: Vec<ImageData> = Vec::new();
        for reference in references {
            if let Some(bytes) = self.read_back(reference).await {
                kept_references.push(reference.clone());
                sent.push(ImageData::new(reference.media_type(), bytes));
            } else {
                tracing::warn!(
                    "an image could not be read back; the request carries the unavailable mention in its place"
                );
                text = with_unavailable_mention(&text);
            }
        }
        (text, kept_references, sent)
    }

    /// The bytes the port reads back for `reference`, or `None` when the read-back fails or no port is configured:
    /// without a port the read-back cannot happen, the image is unavailable like a failed read.
    async fn read_back(&self, reference: &ImageRef) -> Option<Vec<u8>> {
        match self.config.image_store.as_ref() {
            Some(port) => port.get_image(self.state.id(), reference).await.ok(),
            None => None,
        }
    }

    /// The context of the current segment: the one the next request carries, `Start`, `Restore` and compaction
    /// segments included. [`Self::build_request`] sends it, and [`Self::offered_tools`] and [`Self::instructions`]
    /// read it, so they cannot diverge from what the model receives.
    fn request_context(&self) -> &SegmentContext {
        self.state
            .segments()
            .last()
            .map_or(&self.context, Segment::context)
    }

    /// The request for the model: the segment context, the messages of the segment and the replayed reasoning, with the
    /// estimate of its size in tokens. Discarded messages never enter the request, and their reasoning is never
    /// replayed (`agent-sessions/session#FR-16`). The images of the kept user messages are read back by the port and
    /// carried by the request; the estimate counts [`SENT_IMAGE_CHARS`] characters per image actually sent
    /// (`src/session/image.sdd`).
    async fn build_request(&self, submitted: &[ImageRef]) -> (InferenceRequest, u64) {
        let context = self.request_context();
        let mut messages: Vec<Message> = segment_messages(self.state.history())
            .iter()
            .filter(|message| !matches!(message, Message::Discarded { .. }))
            .map(without_instant)
            .collect();
        let images = self.request_images(&mut messages, submitted).await;
        let reasoning = replayed_reasoning(&messages, self.profile.replay())
            .into_iter()
            .map(Option::<&Reasoning>::cloned)
            .collect();
        let sent = images
            .iter()
            .fold(0usize, |total, bytes| total.saturating_add(bytes.len()));
        let image_chars = u64::try_from(sent)
            .unwrap_or(u64::MAX)
            .saturating_mul(SENT_IMAGE_CHARS);
        let chars = context_chars(context)
            .saturating_add(messages_chars(&messages))
            .saturating_add(image_chars);
        let request = InferenceRequest::new(
            self.profile.clone(),
            context.system_prompt().to_owned(),
            messages,
            context.tool_definitions().to_vec(),
            reasoning,
        )
        .with_images(images);
        (request, self.tokens.estimate(chars))
    }

    /// Calls the model, retrying a transient error after a backoff and compacting once on a context overflow.
    async fn infer(&mut self, run: &mut TurnRun) -> Inference {
        let mut compacted_for_overflow = false;
        loop {
            if run.cancel.is_cancelled() {
                return Inference::End(Finish::cancelled());
            }
            let (request, estimated) = self.build_request(&run.submitted_images).await;
            run.calls = run.calls.saturating_add(1);
            let attempt_started = self.config.clock.now();
            let outcome = self.attempt(run, request).await;
            let attempt_ms = self
                .config
                .clock
                .now()
                .as_millis()
                .saturating_sub(attempt_started.as_millis());
            run.stats.note_attempt(attempt_ms);
            let error = match outcome {
                Attempt::Cancelled => return Inference::End(Finish::cancelled()),
                Attempt::Response(response) => {
                    run.backoff.reset();
                    self.record_usage(run, &response, estimated);
                    self.emit_context_usage();
                    return Inference::Response(response);
                }
                Attempt::Error(error) => error,
            };
            let class = error.class();
            if let Some(finish) = self.recover(run, class, &mut compacted_for_overflow).await {
                return Inference::End(finish);
            }
        }
    }

    /// Reacts to the failure of a model call: wait before a retry, compact once on an overflow. `Some` when the turn
    /// stops, `None` when the call is made again.
    async fn recover(
        &mut self,
        run: &mut TurnRun,
        class: ErrorClass,
        compacted: &mut bool,
    ) -> Option<Finish> {
        match class {
            ErrorClass::Transient => self.wait_to_retry(run, class).await,
            ErrorClass::ContextOverflow if !*compacted => {
                *compacted = true;
                self.compact(run).await
            }
            ErrorClass::ContextOverflow | ErrorClass::Permanent => Some(Finish::failed()),
        }
    }

    /// One call to the model, streaming its typed fragments: the text as masked `TextDelta`s, and the reasoning as
    /// `ReasoningDelta`s when the profile asks for them, under its per-turn ceiling
    /// (`agent-sessions/session#FR-21`). The history and the replay are left untouched.
    async fn attempt(&self, run: &mut TurnRun, request: InferenceRequest) -> Attempt {
        let mut masker = Masker::new(&self.config.redactor);
        let reasoning_config = self.profile.reasoning_events();
        let mut reasoning_masker = reasoning_config.map(|_| Masker::new(&self.config.redactor));
        let cap = reasoning_config.map(ReasoningEventsConfig::cap_chars);
        let sent = &mut run.reasoning_emitted;
        let (emitter, turn) = (&self.emitter, run.turn);
        let clock = Arc::clone(&self.config.clock);
        let call_started = clock.now();
        // Time to first text of the attempt: the first raw `Text` fragment, even when the masking holds it back
        // (`agent-sessions/session#FR-22`).
        let mut ttft: Option<u64> = None;
        // Time of the first generated fragment of the attempt, `Text` or `Reasoning`, even when the masking holds
        // it back or the profile disables the reasoning events: the decode rate counts from there
        // (`src/session/event.sdd`).
        let mut first_fragment: Option<u64> = None;
        // Time of the first streamed reasoning fragment of the attempt, relative to the call: the measured duration
        // of the reasoning starts there (`src/runtime/turn.sdd`, 0.12.0).
        let mut reasoning_started: Option<u64> = None;
        let call = self
            .provider
            .stream_events(request, |fragment: InferenceFragment| match fragment {
                InferenceFragment::Text(text) => {
                    if ttft.is_none() && first_fragment.is_none() {
                        let now = clock.now().as_millis().saturating_sub(call_started.as_millis());
                        ttft = Some(now);
                        first_fragment = Some(now);
                    } else if ttft.is_none() {
                        ttft = Some(clock.now().as_millis().saturating_sub(call_started.as_millis()));
                    }
                    if let Some(text) = masker.push(&text) {
                        emitter.emit(EventKind::TextDelta { turn, text });
                    }
                }
                InferenceFragment::Reasoning(text) => {
                    let now = clock.now().as_millis().saturating_sub(call_started.as_millis());
                    if first_fragment.is_none() {
                        first_fragment = Some(now);
                    }
                    if reasoning_started.is_none() {
                        reasoning_started = Some(now);
                    }
                    if let Some(masked) = reasoning_masker.as_mut().and_then(|held| held.push(&text)) {
                        emit_reasoning(emitter, turn, cap, sent, &masked);
                    }
                }
            });
        let Some(result) = run.cancel.guard(call).await else {
            run.stats.note_ttft(ttft);
            run.stats.note_decode(None);
            return Attempt::Cancelled;
        };
        // End of the call relative to its start, and decode window of the attempt: from its first generated
        // fragment to that end (`src/session/event.sdd`).
        let call_end = clock.now().as_millis().saturating_sub(call_started.as_millis());
        let decode_ms = first_fragment.map(|at| call_end.saturating_sub(at));
        match result {
            Ok(response) => {
                if let Some(text) = masker.finish() {
                    emitter.emit(EventKind::TextDelta { turn, text });
                }
                if let Some(masked) = reasoning_masker.as_mut().and_then(Masker::finish) {
                    emit_reasoning(emitter, turn, cap, sent, &masked);
                }
                run.stats.note_ttft(ttft);
                run.stats.note_decode(decode_ms);
                // Duration of the reasoning of this response: from its first streamed fragment to the first text
                // fragment, or to the end of the call when no text came. A tool call never arrives as a fragment,
                // so the end of the call covers it (`src/runtime/turn.sdd`, 0.12.0). No reasoning fragment, no
                // duration: the field stays `None`.
                run.reasoning_duration_ms =
                    reasoning_started.map(|start| ttft.unwrap_or(call_end).saturating_sub(start));
                Attempt::Response(response)
            }
            Err(error) => {
                run.stats.note_ttft(ttft);
                run.stats.note_decode(decode_ms);
                Attempt::Error(error)
            }
        }
    }

    /// Emits `InferenceRetry` and waits for the next delay of the schedule. `Some` when the wait was cancelled.
    async fn wait_to_retry(&self, run: &mut TurnRun, class: ErrorClass) -> Option<Finish> {
        let delay = run.backoff.next_delay();
        self.emitter.emit(EventKind::InferenceRetry {
            attempt: run.backoff.attempts(),
            delay_ms: millis(delay),
            error_class: class_name(class).to_owned(),
        });
        match run.cancel.sleep(delay).await {
            SleepOutcome::Elapsed => None,
            SleepOutcome::Cancelled => Some(Finish::cancelled()),
        }
    }

    /// Updates the token accounting with the usage of a response, reported or estimated, and accumulates the values
    /// of the `TokenUsage` event it emits, plus the reasoning tokens the server reported (`agent-sessions/session#FR-22`).
    /// Only a reported usage retains the attempt for the decode rate (`src/session/event.sdd`).
    fn record_usage(&mut self, run: &mut TurnRun, response: &InferenceResponse, estimated_prompt: u64) {
        self.tokens
            .record(&self.agent, response.usage(), estimated_prompt);
        let (answer, reasoning) = match response.message() {
            Message::Assistant {
                content, reasoning, ..
            } => (
                chars_of(content),
                reasoning.as_ref().map_or(0, |thought| chars_of(thought.text())),
            ),
            Message::System { .. }
            | Message::User { .. }
            | Message::ToolResult { .. }
            | Message::Boundary { .. }
            | Message::Discarded { .. } => (0, 0),
        };
        let (prompt, completion) = response.usage().map_or_else(
            || (estimated_prompt, self.tokens.estimate(answer)),
            |reported| (reported.prompt(), reported.completion()),
        );
        self.emitter.emit(EventKind::TokenUsage { prompt, completion });
        run.stats.note_usage(prompt, completion);
        if let Some(reported) = response.usage() {
            run.stats.note_reported_completion(reported.completion());
        }
        if let Some(reported) = response.usage().and_then(|usage| usage.reasoning()) {
            run.stats.note_reasoning(reported);
        }
        let reasoning_tokens = response
            .usage()
            .and_then(|reported| reported.reasoning())
            .unwrap_or_else(|| self.tokens.estimate(reasoning));
        self.state
            .add_tokens(TokenCounters::new(prompt, completion, reasoning_tokens));
    }

    /// Emits `ContextUsage` with the current size of the session, the context size of the profile, and whether the size
    /// rests on a local estimate (`agent-sessions/context-window#FR-12`). Emitted after a successful response, once the
    /// usage has been recorded, so `used` reads the tracker after `record_usage`.
    fn emit_context_usage(&self) {
        let estimated = self.tokens.tracker.as_ref().is_some_and(UsageTracker::estimated);
        self.emitter.emit(EventKind::ContextUsage {
            used: self.tokens.session(),
            max: self.profile.context_size(),
            estimated,
        });
    }

    /// Masks a response of the model before it enters the history. `duration_ms` is the duration the loop measured
    /// for the streamed reasoning of the response, when it measured one
    /// (`src/runtime/turn.sdd`, 0.12.0).
    fn mask_message(
        &self,
        content: &str,
        reasoning: Option<&Reasoning>,
        calls: &[ToolCall],
        duration_ms: Option<u64>,
    ) -> Message {
        let redactor = &self.config.redactor;
        Message::assistant(
            redactor.redact(content),
            reasoning.map(|thought| self.mask_reasoning(thought, duration_ms)),
            calls.iter().map(|call| self.mask_call(call)).collect(),
        )
    }

    /// Masks a reasoning, keeping its emitter, and carries the duration the loop measured for it, or the one the
    /// provider gave it when the loop measured none (`src/runtime/turn.sdd`, 0.12.0).
    fn mask_reasoning(&self, thought: &Reasoning, measured_ms: Option<u64>) -> Reasoning {
        let duration = thought.duration_ms().or(measured_ms);
        let masked = Reasoning::new(thought.emitter(), self.config.redactor.redact(thought.text()));
        match duration {
            Some(ms) => masked.with_duration_ms(ms),
            None => masked,
        }
    }

    /// Masks the identifier, the name and the arguments of a tool call.
    fn mask_call(&self, call: &ToolCall) -> ToolCall {
        let redactor = &self.config.redactor;
        ToolCall::new(
            redactor.redact(call.id()),
            redactor.redact(call.name()),
            redactor.redact_json(call.arguments()),
        )
    }

    /// Appends a discarded message carrying the masked reasoning, with its emitter, of a response the loop set aside
    /// (`agent-sessions/session#FR-16`). It stays out of the requests to the model. `duration_ms` is the duration the
    /// loop measured for the streamed reasoning of the discarded response, when it measured one
    /// (`src/runtime/turn.sdd`, 0.12.0).
    fn push_discarded(
        &mut self,
        cause: DiscardCause,
        reasoning: Option<&Reasoning>,
        duration_ms: Option<u64>,
    ) {
        let masked = reasoning.map(|thought| self.mask_reasoning(thought, duration_ms));
        self.state
            .push_message(Message::discarded(cause, masked), self.config.clock.now());
    }

    /// Appends the response to the history, then runs its tool calls. `Some` when the turn ends: after the tools and the
    /// drain of the inbox, a true `stop` ends the turn `Valid` with the masked content of this response.
    async fn handle_response(
        &mut self,
        run: &mut TurnRun,
        response: &InferenceResponse,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> SessionResult<Option<Finish>> {
        let Message::Assistant {
            content,
            reasoning,
            tool_calls,
            ..
        } = response.message()
        else {
            return Ok(Some(Finish::failed()));
        };
        if response.finish_reason() == Some(FinishReason::Length) {
            let (has_text, has_tool_calls) = (!content.trim().is_empty(), !tool_calls.is_empty());
            self.emitter.emit(EventKind::ResponseTruncated {
                has_text,
                has_tool_calls,
            });
            if !has_text && !has_tool_calls {
                self.push_discarded(
                    DiscardCause::Truncated,
                    reasoning.as_ref(),
                    run.reasoning_duration_ms,
                );
                return Ok(Some(Finish {
                    outcome: Outcome::Failed,
                    response: CUT_MESSAGE.to_owned(),
                }));
            }
        } else if content.trim().is_empty() && tool_calls.is_empty() {
            self.push_discarded(DiscardCause::Empty, reasoning.as_ref(), run.reasoning_duration_ms);
            let will_retry = !run.empty_retry;
            self.emitter.emit(EventKind::EmptyResponse { will_retry });
            if will_retry {
                run.empty_retry = true;
                let reminder = self.tokens.estimate(chars_of(EMPTY_REMINDER));
                self.state
                    .push_message(Message::user(EMPTY_REMINDER), self.config.clock.now());
                self.tokens.added(reminder);
                return Ok(None);
            }
            return Ok(Some(Finish {
                outcome: Outcome::Failed,
                response: EMPTY_MESSAGE.to_owned(),
            }));
        }
        run.empty_retry = false;
        let message = self.mask_message(content, reasoning.as_ref(), tool_calls, run.reasoning_duration_ms);
        self.tokens.added(self.tokens.estimate(message_chars(&message)));
        let masked_content = self.config.redactor.redact(content);
        self.state.push_message(message, self.config.clock.now());
        if tool_calls.is_empty() {
            return Ok(Some(Finish::valid(masked_content)));
        }
        if self.run_tools(run, tool_calls).await {
            return Ok(Some(Finish::cancelled()));
        }
        self.drain_inbox()?;
        // The images the tools of the iteration rendered follow the results, the inbox messages included: the
        // accompanying message never enters between a call and its result, and the inbox message keeps its place
        // right after the results (`src/runtime/turn.sdd`, `src/session/image.sdd` task 0.10.0).
        self.store_tool_images(run).await?;
        // The save offered to the host after each iteration that ran its tool calls (`src/runtime/turn.sdd`,
        // 0.11.0): the hook of `with_before_save` first, then the store, on a copy of the state where the images of
        // the turn are withheld, so that the host can read the session during the turn. A failed save does not stop
        // the turn; it is logged with a fixed message.
        self.save_step(run).await;
        if stop() {
            return Ok(Some(Finish::valid(masked_content)));
        }
        Ok(None)
    }

    /// Saves the state after an iteration that ran its tool calls, when the configuration offers the step save
    /// (`src/runtime/turn.sdd`, 0.11.0). The hook of `with_before_save` runs first, as at the end of the turn, on the
    /// state the runner keeps. The store receives a copy where the images of the running turn are marked withheld: a
    /// host that restores it can read the session but must not restart from an image the turn may never send again,
    /// the save of the turn deciding the definitive mark (`src/session/image.sdd`). A cancelled turn takes no step
    /// save — an iteration in flight leaves no complete state to offer — while the save at the end of the turn keeps
    /// its own rules and saves a cancelled turn too. A failure of the store is logged with a fixed message and never
    /// stops the turn.
    async fn save_step(&mut self, run: &TurnRun) {
        if !self.config.step_save || run.cancel.is_cancelled() {
            return;
        }
        if let Some(hook) = &self.before_save {
            hook(&mut self.state);
        }
        // A turn that submitted no image needs no copy: there is nothing to mark, and the state is the one the
        // runner keeps.
        let saved = if run.submitted_images.is_empty() {
            self.store.save(&self.state).await
        } else {
            let mut snapshot = self.state.clone();
            snapshot.mark_images_withheld(&run.submitted_images);
            self.store.save(&snapshot).await
        };
        if saved.is_err() {
            tracing::warn!("a step save of the turn failed");
        }
    }

    /// Runs the tool calls in order and appends their results. Returns whether the turn was cancelled: the calls not run
    /// then get a result that says so, so that no call stays without result.
    async fn run_tools(&mut self, run: &mut TurnRun, calls: &[ToolCall]) -> bool {
        let mut cancelled = false;
        for call in calls {
            let masked = self.mask_call(call);
            let mut output = if cancelled || run.cancel.is_cancelled() {
                ToolOutput {
                    text: CANCELLED_RESULT.to_owned(),
                    original_chars: None,
                    cancelled: true,
                    outcome: None,
                }
            } else {
                // The wall time of the call, measured once around it: nested calls, such as an MCP call inside a
                // native tool, stay inside this duration and are never counted twice
                // (`agent-sessions/session#FR-22`).
                let tool_started = self.config.clock.now();
                let output = self.execute(run, masked.name(), call.arguments()).await;
                run.stats.add_tools_ms(
                    self.config
                        .clock
                        .now()
                        .as_millis()
                        .saturating_sub(tool_started.as_millis()),
                );
                output
            };
            cancelled = cancelled || output.cancelled;
            self.apply_session_edits();
            // The images the call rendered join the turn here, as the call completed, before its result is built:
            // the result carries the invisible note when the model does not see, and the collector never holds the
            // images of a later call (`src/session/image.sdd`, task 0.10.0).
            self.gather_call_images(run, &mut output);
            let mut result =
                Message::tool_result(masked.id(), masked.name(), output.text, output.original_chars);
            if let Some(outcome) = output.outcome {
                result = result.with_outcome(outcome);
            }
            self.tokens.added(self.tokens.estimate(message_chars(&result)));
            self.state.push_message(result, self.config.clock.now());
        }
        cancelled
    }

    /// Gathers the images the tool call rendered into the collector of the turn: the synchronous bridge of the
    /// modules deposited them as the call completed. The images join the pending images of the turn, up to
    /// [`TOOL_IMAGES_PER_TURN`]; the later ones are ignored, and the accompanying message ends with the note that
    /// says so. When the model does not see — the profile declares no vision, or the host provided no image port —
    /// nothing joins the turn and the result gains the [`TOOL_IMAGES_INVISIBLE`] line after the `[image …]` line
    /// the tool wrote; when the call was cancelled, the images the collector held are thrown away without being
    /// stored (`src/session/image.sdd`, task 0.10.0). A turn without a collector keeps its behaviour: the images
    /// are dropped and the value still reaches the model.
    fn gather_call_images(&self, run: &mut TurnRun, output: &mut ToolOutput) {
        let Some(collector) = self.config.image_collector.as_ref() else {
            return;
        };
        let rendered = collector.take();
        if rendered.is_empty() {
            return;
        }
        if output.cancelled || run.cancel.is_cancelled() {
            // A cancelled iteration throws the images it collected away, without storing them
            // (`src/session/image.sdd`, scenario « textes et cas limites des images d'outils »).
            return;
        }
        if !self.profile.vision() || self.config.image_store.is_none() {
            output.text.push('\n');
            output.text.push_str(TOOL_IMAGES_INVISIBLE);
            return;
        }
        let room = TOOL_IMAGES_PER_TURN.saturating_sub(run.tool_images_pending.len());
        let (kept, ignored) = rendered.split_at(room.min(rendered.len()));
        run.tool_images_pending.extend_from_slice(kept);
        run.tool_images_ignored = run.tool_images_ignored.saturating_add(ignored.len());
    }

    /// Stores the images the tool calls of the turn rendered through the host port, and appends the user message
    /// that accompanies them: the fixed text [`TOOL_IMAGES_MESSAGE`], followed by the note of the ignored images
    /// when the turn reached [`TOOL_IMAGES_PER_TURN`]. The message follows the results of the iteration, never
    /// between a call and its result, and it opens no turn: the sending window and the compaction treat its
    /// references like the ones of a user image. The references join the images the turn knows, so the next
    /// request carries the bytes, and a turn that ends without a valid answer marks them withheld
    /// (`src/session/image.sdd`, task 0.10.0).
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::Store`] when the port fails to store an image; the message carries no image byte.
    async fn store_tool_images(&mut self, run: &mut TurnRun) -> SessionResult<()> {
        if run.tool_images_pending.is_empty() {
            return Ok(());
        }
        if run.cancel.is_cancelled() {
            // A cancellation seen after the results throws the collected images away too, without storing them.
            run.tool_images_pending.clear();
            run.tool_images_ignored = 0;
            return Ok(());
        }
        // The gathering kept images only under a profile that sees and a host that provided a port; the port is
        // read again here, as the admission of a user image reads it (`src/session/image.sdd`).
        let Some(port) = self.config.image_store.as_deref() else {
            run.tool_images_pending.clear();
            run.tool_images_ignored = 0;
            return Ok(());
        };
        let mut references = Vec::with_capacity(run.tool_images_pending.len());
        for image in &run.tool_images_pending {
            references.push(port.put_image(self.state.id(), image).await?);
        }
        let content = if run.tool_images_ignored > 0 {
            format!(
                "{TOOL_IMAGES_MESSAGE} ({} images ignor\u{e9}es : {TOOL_IMAGES_PER_TURN} au maximum par tour)",
                run.tool_images_ignored
            )
        } else {
            TOOL_IMAGES_MESSAGE.to_owned()
        };
        let image_chars = u64::try_from(references.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(SENT_IMAGE_CHARS);
        let tokens = self
            .tokens
            .estimate(chars_of(&content).saturating_add(image_chars));
        self.state.push_message(
            Message::user_with_images(content, references.clone()),
            self.config.clock.now(),
        );
        // The references the loop stored for this turn leave the window rule only during it, like the images
        // submitted at admission (`src/session/image.sdd`).
        run.submitted_images.extend(references);
        self.tokens.added(tokens);
        run.tool_images_pending.clear();
        run.tool_images_ignored = 0;
        Ok(())
    }

    /// Empties the cell of session edits and applies what it held: the title, then the review flags in order. The texts
    /// are masked and bounded here; each change emits its event, dated by the shared clock.
    fn apply_session_edits(&mut self) {
        let Some(edits) = &self.edits else {
            return;
        };
        let pending = edits.take();
        let redactor = &self.config.redactor;
        if let Some(raw) = pending.title()
            && let Some(stored) = self.state.set_title_masked(raw, redactor)
        {
            self.emitter.emit(EventKind::TitleChanged {
                title: stored.to_owned(),
            });
        }
        for raw in pending.reviews() {
            let reason = self
                .state
                .add_review_requested(raw, redactor, &*self.config.clock);
            self.emitter.emit(EventKind::ReviewRequested { reason });
        }
    }

    /// Runs one tool call: `rhai_pad` in the scratchpad, a registered native tool without it, any other name is an error.
    async fn execute(&mut self, run: &mut TurnRun, name: &str, arguments: &Value) -> ToolOutput {
        if name == RHAI_PAD_TOOL {
            return match arguments.get("script").and_then(Value::as_str) {
                Some(script) => self.run_script(run, script).await,
                // The call ran nothing, but it is a recorded failure: the result carries the outcome of the missing
                // script, so a relecture renders the failure like the direct call (`turn.sdd 0.7.5`). An unknown tool
                // records no outcome: it is not a call of any tool.
                None => ToolOutput {
                    text: MISSING_SCRIPT.to_owned(),
                    original_chars: None,
                    cancelled: false,
                    outcome: Some(ToolOutcome::new(0, Some(MISSING_SCRIPT.to_owned()))),
                },
            };
        }
        match self.natives.get(name) {
            Some(tool) => self.run_native(tool.as_ref(), arguments, run).await,
            None => ToolOutput::error(format!("unknown tool `{name}`")),
        }
    }

    /// The render cap of the budget, as the `usize` bound [`truncate_middle`] takes: every text the loop renders or
    /// records is bounded by this same cap (`turn.sdd 0.7.5`).
    fn render_cap(&self) -> usize {
        usize::try_from(self.config.budget.render_cap_chars()).unwrap_or(usize::MAX)
    }

    /// Runs a native tool under the cancellation of the turn: its text, or its error text, is masked by the redactor, then
    /// capped by the render cap of the budget, as the output of a script is. A turn cancelled during the call ends it.
    /// The event the tool renders for the finished call is emitted once, failure included, with the arguments masked and
    /// the outcome as the rendered text (`turn.sdd #51`).
    async fn run_native(&self, tool: &dyn NativeTool, arguments: &Value, run: &TurnRun) -> ToolOutput {
        // The wall duration of the call, measured around it: a call cancelled during the run records no outcome, the
        // tool produced no result (`turn.sdd #152`).
        let started = self.config.clock.now();
        let Some(result) = run.cancel.guard(tool.call(arguments, &run.cancel.merged)).await else {
            return ToolOutput {
                text: CANCELLED_RESULT.to_owned(),
                original_chars: None,
                cancelled: true,
                outcome: None,
            };
        };
        let duration_ms = self
            .config
            .clock
            .now()
            .as_millis()
            .saturating_sub(started.as_millis());
        let (text, failed) = match result {
            Ok(text) => (text, false),
            Err(text) => (text, true),
        };
        let masked = self.config.redactor.redact(&text);
        let cap = self.render_cap();
        let rendered = truncate_middle(&masked, cap);
        // The arguments of the event are masked, then bounded by the same cap, so no text of the event carries more
        // than the render cap allows (`turn.sdd 0.7.5`).
        let masked_arguments = bounded_arguments(&self.config.redactor.redact_json(arguments), cap);
        let outcome = if failed {
            Err(rendered.text())
        } else {
            Ok(rendered.text())
        };
        if let Some(kind) = tool.event(&masked_arguments, outcome) {
            self.emitter.emit(kind);
        }
        ToolOutput {
            text: rendered.text().to_owned(),
            original_chars: rendered
                .truncated()
                .then(|| u64::try_from(rendered.original_chars()).unwrap_or(u64::MAX)),
            cancelled: false,
            outcome: Some(ToolOutcome::new(
                duration_ms,
                failed.then(|| rendered.text().to_owned()),
            )),
        }
    }

    /// Runs a script in the scratchpad, reports its audit record and keeps the persistable pad in the state.
    async fn run_script(&mut self, run: &mut TurnRun, script: &str) -> ToolOutput {
        let env = RunEnv::new(&self.agent, &self.config.redactor, &*self.config.clock);
        let outcome = self.pad.run(script, &run.cancel.merged, &env).await;
        self.emitter.emit(EventKind::Script(outcome.record().clone()));
        let pad = outcome.snapshot();
        self.state
            .set_pad(pad.variables().clone(), pad.functions().clone());
        if matches!(outcome.status(), RunStatus::Failed(_)) {
            run.rhai_errors = run.rhai_errors.saturating_add(1);
        }
        ToolOutput {
            text: outcome.text().to_owned(),
            original_chars: outcome
                .truncated()
                .then(|| u64::try_from(outcome.record().original_len).unwrap_or(u64::MAX)),
            cancelled: matches!(outcome.status(), RunStatus::Cancelled),
            // The error of the record is masked but never cut there; the outcome the loop records is bounded by the
            // render cap of the budget, like every other text it renders (`turn.sdd 0.7.5`).
            outcome: Some(ToolOutcome::new(
                outcome.record().duration_ms,
                outcome
                    .record()
                    .error
                    .as_deref()
                    .map(|error| truncate_middle(error, self.render_cap()).text().to_owned()),
            )),
        }
    }
}

#[cfg(test)]
#[path = "turn_image_tests.rs"]
mod turn_image_tests;

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet, VecDeque};
    use std::pin::Pin;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, PoisonError};
    use std::time::Duration;

    use serde_json::{Value, json};
    use tokio::sync::Notify;

    use super::{
        EMPTY_MESSAGE, EMPTY_REMINDER, Masker, RHAI_PAD_TOOL, TurnConfig, TurnOutput, TurnRunner, UserInbox,
        rhai_pad_definition,
    };
    use super::{message_chars, messages_chars, without_instant};
    use crate::agents::{
        ErrorClass, FinishReason, InferenceError, InferenceFragment, InferenceProvider, InferenceRequest,
        InferenceResponse, ModelProfile, ReportedUsage, ScriptedProvider,
    };
    use crate::clock::{ManualClock, Timestamp};
    use crate::context::{
        Budget, CompactionStrategy, ContextError, ContextResult, DefaultStrategy, Digest, ReplayMode,
        Summarizer,
    };
    use crate::scratchpad::{Presentation, Scratchpad, ScratchpadEngine, ScratchpadLimits};
    use crate::session::{
        AgentRef, BoundaryKind, CancelHandle, DiscardCause, Event, EventKind, EventSink, History, ImageData,
        ImageMediaType, ImageRef, ImageStore, InMemoryStore, LabelAuthor, Message, ModelSnapshot, NativeTool,
        Outcome, Reasoning, RecordingSink, Redactor, ReviewState, ScriptRecord, Segment, SegmentContext,
        SessionEdits, SessionError, SessionId, SessionResult, SessionState, SessionStore, TaggedValue,
        ToolCall, ToolOutcome, TurnId, TurnLock, TurnPermit, review_state,
    };

    // --- doubles -------------------------------------------------------------------------------------------------

    impl SessionStore for Arc<InMemoryStore> {
        fn load(&self, id: &SessionId) -> impl Future<Output = SessionResult<Option<SessionState>>> + Send {
            self.as_ref().load(id)
        }

        fn save(&self, state: &SessionState) -> impl Future<Output = SessionResult<()>> + Send {
            self.as_ref().save(state)
        }
    }

    /// A provider that never answers, and tells when it was called.
    struct Hanging {
        called: Arc<Notify>,
    }

    impl InferenceProvider for Hanging {
        fn complete(
            &self,
            _request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            self.called.notify_one();
            std::future::pending()
        }
    }

    /// A provider that answers `done` once released, and tells when it was called.
    struct Gated {
        called: Arc<Notify>,
        release: Arc<Notify>,
    }

    impl Gated {
        async fn complete_gated(&self) -> Reply {
            self.called.notify_one();
            self.release.notified().await;
            say("done")
        }
    }

    impl InferenceProvider for Gated {
        fn complete(
            &self,
            _request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            self.complete_gated()
        }
    }

    /// A store whose save fails.
    struct BrokenStore;

    impl SessionStore for BrokenStore {
        fn load(&self, _id: &SessionId) -> impl Future<Output = SessionResult<Option<SessionState>>> + Send {
            std::future::ready(Ok(None))
        }

        fn save(&self, _state: &SessionState) -> impl Future<Output = SessionResult<()>> + Send {
            std::future::ready(Err(SessionError::Store("disk full".to_owned())))
        }
    }

    /// A store that keeps the JSON text of every save in order, and can refuse one of them (`turn.sdd`, 0.11.0).
    struct RecordingStore {
        saves: Mutex<Vec<String>>,
        refuse_first: bool,
        refused: AtomicBool,
    }

    impl RecordingStore {
        fn new() -> Self {
            Self {
                saves: Mutex::new(Vec::new()),
                refuse_first: false,
                refused: AtomicBool::new(false),
            }
        }

        /// A store that refuses its first save only.
        fn refusing_first() -> Self {
            Self {
                refuse_first: true,
                ..Self::new()
            }
        }

        /// The text of every save that went through, in order.
        fn texts(&self) -> Vec<String> {
            self.saves.lock().unwrap_or_else(PoisonError::into_inner).clone()
        }

        fn record(&self, text: &str) -> SessionResult<()> {
            if self.refuse_first && !self.refused.swap(true, Ordering::SeqCst) {
                return Err(SessionError::Store("refused".to_owned()));
            }
            self.saves
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(text.to_owned());
            Ok(())
        }
    }

    impl SessionStore for RecordingStore {
        fn load(&self, _id: &SessionId) -> impl Future<Output = SessionResult<Option<SessionState>>> + Send {
            std::future::ready(Ok(None))
        }

        fn save(&self, state: &SessionState) -> impl Future<Output = SessionResult<()>> + Send {
            match state.to_json() {
                Ok(text) => std::future::ready(self.record(&text)),
                Err(error) => std::future::ready(Err(error)),
            }
        }
    }

    impl SessionStore for Arc<RecordingStore> {
        fn load(&self, id: &SessionId) -> impl Future<Output = SessionResult<Option<SessionState>>> + Send {
            self.as_ref().load(id)
        }

        fn save(&self, state: &SessionState) -> impl Future<Output = SessionResult<()>> + Send {
            self.as_ref().save(state)
        }
    }

    /// A strategy that never compacts: the step-save Scenarios run a turn without any compaction.
    struct NeverCompacts;

    impl CompactionStrategy for NeverCompacts {
        fn compact(
            &self,
            _history: &History,
            _digest: Option<&Digest>,
        ) -> impl Future<Output = ContextResult<Vec<Message>>> + Send {
            std::future::ready(Err(ContextError::Summarizer(
                "compaction is not expected here".to_owned(),
            )))
        }
    }

    /// A summarizer that answers a fixed summary, or fails, advancing the shared clock by `delay` per call so the
    /// statistics of a turn can tell its time from the time of the main runner.
    struct FixedSummarizer {
        fails: bool,
        calls: Arc<AtomicUsize>,
        clock: Arc<ManualClock>,
        delay: Duration,
    }

    impl Summarizer for FixedSummarizer {
        fn summarize(
            &self,
            _transcript: &str,
            _digest: Option<&Digest>,
        ) -> impl Future<Output = ContextResult<String>> + Send {
            let _before = self.calls.fetch_add(1, Ordering::SeqCst);
            self.clock.advance(self.delay);
            std::future::ready(if self.fails {
                Err(ContextError::Summarizer("down".to_owned()))
            } else {
                Ok("the summary".to_owned())
            })
        }
    }

    /// A summarizer that never answers, and tells when it was called, for the cancellation of a compaction.
    struct HangingSummarizer {
        called: Arc<Notify>,
    }

    impl Summarizer for HangingSummarizer {
        fn summarize(
            &self,
            _transcript: &str,
            _digest: Option<&Digest>,
        ) -> impl Future<Output = ContextResult<String>> + Send {
            self.called.notify_one();
            std::future::pending()
        }
    }

    /// A provider that signals the loss of the lease as it answers: the signal fires while the final response is
    /// produced, before the loop reaches the save (`agent-sessions/session#FR-17`).
    struct Losing {
        signal: CancelHandle,
    }

    impl InferenceProvider for Losing {
        fn complete(&self, _request: InferenceRequest) -> impl Future<Output = Reply> + Send {
            self.signal.cancel();
            std::future::ready(say("done"))
        }
    }

    /// A provider that implements only `complete`, to exercise the aggregated fallback of the typed stream.
    struct CompleteReasoned;

    impl InferenceProvider for CompleteReasoned {
        fn complete(&self, _request: InferenceRequest) -> impl Future<Output = Reply> + Send {
            std::future::ready(Ok(InferenceResponse::new(
                Message::assistant("Bonjour", Some(Reasoning::new("m1", "penser")), Vec::new()),
                None,
            )))
        }
    }

    /// A provider that streams a reasoning fragment and then fails on its first call, and answers on the second one:
    /// the characters of the failed attempt must still count against the reasoning ceiling of the turn.
    struct ReasoningThenFails {
        calls: AtomicUsize,
    }

    impl ReasoningThenFails {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
            }
        }

        fn reply(call: usize) -> Reply {
            if call == 0 {
                Err(InferenceError::new(
                    ErrorClass::Transient,
                    "upstream exploded".to_owned(),
                ))
            } else {
                Ok(InferenceResponse::new(
                    Message::assistant("fin", Some(Reasoning::new("m1", "defgh")), Vec::new()),
                    None,
                ))
            }
        }
    }

    impl InferenceProvider for ReasoningThenFails {
        fn complete(&self, _request: InferenceRequest) -> impl Future<Output = Reply> + Send {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Self::reply(call))
        }

        fn stream_events<F>(
            &self,
            _request: InferenceRequest,
            mut fragments: F,
        ) -> impl Future<Output = Reply> + Send
        where
            F: FnMut(InferenceFragment) + Send,
        {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let reasoning = if call == 0 { "abc" } else { "defgh" };
            fragments(InferenceFragment::Reasoning(reasoning.to_owned()));
            std::future::ready(Self::reply(call))
        }
    }

    // --- turn gate doubles: adapted copies of the doubles of `session::turn_gate`, which are private there ----------

    /// The reason the failing double reports, checked verbatim by the failure Scenario.
    const HOST_FAILURE: &str = "the test gate lost its lease";

    /// The sessions held by the gate doubles of one test, standing for the lock table shared by two processes.
    type ActiveSessions = Arc<Mutex<HashSet<SessionId>>>;

    /// The boxed future of `TurnLock::try_begin`.
    type TurnAttempt = Pin<Box<dyn Future<Output = SessionResult<TurnPermit>> + Send>>;

    /// A gate double sharing its active set with its siblings, like two processes sharing one lock table, and
    /// holding the loss signal from which the signals of its permits are derived.
    struct TestGate {
        active: ActiveSessions,
        lost: CancelHandle,
    }

    impl TestGate {
        /// A double sharing `active` and holding a fresh loss signal.
        fn new(active: ActiveSessions) -> Self {
            Self {
                active,
                lost: CancelHandle::new(),
            }
        }

        /// The loss signal held by this implementation: cancelling it signals every permit it granted.
        fn signal(&self) -> CancelHandle {
            self.lost.clone()
        }
    }

    impl TurnLock for TestGate {
        fn try_begin(&self, session: SessionId) -> TurnAttempt {
            let inserted = self
                .active
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(session.clone());
            if !inserted {
                return Box::pin(std::future::ready(Err(SessionError::TurnActive(session))));
            }
            let active = Arc::clone(&self.active);
            let released = session.clone();
            let permit = TurnPermit::new(
                session,
                move || {
                    let mut active = active.lock().unwrap_or_else(PoisonError::into_inner);
                    let _released: bool = active.remove(&released);
                },
                self.lost.clone(),
            );
            Box::pin(std::future::ready(Ok(permit)))
        }
    }

    /// A gate double that fails the way a host gate may: a typed error of its own, never a permit.
    struct FailingGate;

    impl TurnLock for FailingGate {
        fn try_begin(&self, _session: SessionId) -> TurnAttempt {
            Box::pin(std::future::ready(Err(SessionError::TurnLock(
                HOST_FAILURE.to_owned(),
            ))))
        }
    }

    fn shared_state() -> ActiveSessions {
        Arc::new(Mutex::new(HashSet::new()))
    }

    /// The index of the first `TurnLeaseLost` of the recorded events, for the order assertions.
    fn lease_lost_at(parts: &Parts) -> usize {
        kinds(parts)
            .iter()
            .position(|kind| matches!(kind, EventKind::TurnLeaseLost { .. }))
            .expect("TurnLeaseLost is emitted")
    }

    /// The index of the last `TurnEnded` of the recorded events, for the order assertions.
    fn turn_ended_at(parts: &Parts) -> usize {
        kinds(parts)
            .iter()
            .rposition(|kind| matches!(kind, EventKind::TurnEnded { .. }))
            .expect("TurnEnded is emitted")
    }

    // --- builders ------------------------------------------------------------------------------------------------

    type Reply = Result<InferenceResponse, InferenceError>;

    #[expect(
        clippy::unnecessary_wraps,
        reason = "test helper: scripted replies are results, most of them failures"
    )]
    fn say(text: &str) -> Reply {
        Ok(InferenceResponse::new(
            Message::assistant(text, None, Vec::new()),
            None,
        ))
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "test helper: scripted replies are results, most of them failures"
    )]
    fn call_tool(id: &str, name: &str, arguments: Value) -> Reply {
        Ok(InferenceResponse::new(
            Message::assistant("", None, vec![ToolCall::new(id, name, arguments)]),
            None,
        ))
    }

    fn run_script(id: &str, script: &str) -> Reply {
        call_tool(id, RHAI_PAD_TOOL, json!({"script": script}))
    }

    fn fail(class: ErrorClass, text: &str) -> Reply {
        Err(InferenceError::new(class, text.to_owned()))
    }

    fn engine_with(registration: impl FnOnce(&mut rhai::Engine) + 'static) -> Arc<ScratchpadEngine> {
        let builder = ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
            .with_registration(move |engine| {
                registration(engine);
                Ok(())
            });
        Arc::new(builder.build().expect("the engine must build"))
    }

    /// A sink that calls a hook on every event, just before recording it.
    struct HookedSink {
        inner: Arc<RecordingSink>,
        hook: EventHook,
    }

    impl EventSink for HookedSink {
        fn emit(&self, event: Event) {
            (self.hook)(&event.kind);
            self.inner.emit(event);
        }
    }

    /// The hook of the [`HookedSink`] of the assembly: called on every event, just before it is recorded.
    type EventHook = Arc<dyn Fn(&EventKind) + Send + Sync>;

    /// The sink hook of the [`DeltaProbe`] tests: notes in `seen` that a delta was observed.
    fn delta_seen(seen: Arc<AtomicBool>) -> EventHook {
        Arc::new(move |kind: &EventKind| {
            if probe_delta(kind) {
                seen.store(true, Ordering::SeqCst);
            }
        })
    }

    /// The delta kinds the [`DeltaProbe`] observation watches.
    fn probe_delta(kind: &EventKind) -> bool {
        matches!(
            kind,
            EventKind::TextDelta { .. } | EventKind::ReasoningDelta { .. }
        )
    }

    /// A provider that emits two fragments, notes between them whether the loop had already emitted the matching
    /// delta, then answers. A masker that holds back the stream would not have emitted it yet at that point
    /// (Scenario: un secret long ne retient pas le flux).
    struct DeltaProbe {
        /// Set by the sink hook when the first matching delta arrives.
        seen: Arc<AtomicBool>,
        /// Set by the provider between its two fragments: whether `seen` was already true.
        noted: Arc<AtomicBool>,
        /// Whether the fragments are reasoning fragments instead of text ones.
        reasoning: bool,
    }

    impl DeltaProbe {
        fn fragment(&self, text: &str) -> InferenceFragment {
            if self.reasoning {
                InferenceFragment::Reasoning(text.to_owned())
            } else {
                InferenceFragment::Text(text.to_owned())
            }
        }
    }

    impl InferenceProvider for DeltaProbe {
        fn complete(&self, _request: InferenceRequest) -> impl Future<Output = Reply> + Send {
            std::future::ready(say("Bonjour, le monde."))
        }

        fn stream_events<F>(
            &self,
            _request: InferenceRequest,
            mut fragments: F,
        ) -> impl Future<Output = Reply> + Send
        where
            F: FnMut(InferenceFragment) + Send,
        {
            fragments(self.fragment("Bonjour, "));
            self.noted
                .store(self.seen.load(Ordering::SeqCst), Ordering::SeqCst);
            fragments(self.fragment("le monde."));
            std::future::ready(say("Bonjour, le monde."))
        }
    }

    /// What a test changes in the default assembly.
    struct Options {
        session: &'static str,
        redactor: Redactor,
        budget: Budget,
        overrun: Option<Duration>,
        max_steps: Option<u32>,
        engine: Arc<ScratchpadEngine>,
        clock: Arc<ManualClock>,
        state: Option<SessionState>,
        replay: ReplayMode,
        summarizer_fails: bool,
        summarizer_calls: Arc<AtomicUsize>,
        /// The delay the summarizer advances the shared clock by per call, for the statistics Scenario.
        summarizer_delay: Duration,
        turn_lock: Option<Arc<dyn TurnLock>>,
        /// The ceiling of the reasoning events given to the profile, in characters; `None` leaves them disabled.
        reasoning_cap: Option<u64>,
        /// The segment context given to `TurnRunner::new`: the one a restored session is relaunched with.
        context: SegmentContext,
        /// The context size given to the profile, read back by the `ContextUsage` gauge of the turn loop.
        profile_context: u64,
        /// A hook called on every event the assembly sink receives, just before it is recorded: the tests that need
        /// to see an event while the provider is still streaming use it.
        on_event: Option<EventHook>,
    }

    impl Options {
        fn named(session: &'static str) -> Self {
            Self {
                session,
                redactor: Redactor::new(),
                budget: Budget::new(100_000, 100, 1000, 1000),
                overrun: None,
                max_steps: None,
                engine: engine_with(|_engine| {}),
                clock: Arc::new(ManualClock::new(Timestamp::from_millis(0))),
                state: None,
                replay: ReplayMode::None,
                summarizer_fails: false,
                summarizer_calls: Arc::new(AtomicUsize::new(0)),
                summarizer_delay: Duration::ZERO,
                turn_lock: None,
                reasoning_cap: None,
                context: segment_context(),
                profile_context: 100_000,
                on_event: None,
            }
        }
    }

    /// The handles a test keeps on what the runner owns.
    struct Parts {
        sink: Arc<RecordingSink>,
        store: Arc<InMemoryStore>,
        root: CancelHandle,
    }

    type Strategy = DefaultStrategy<FixedSummarizer>;

    /// A runner and the handles a test keeps on what it owns.
    type Rig<P> = (TurnRunner<P, Strategy, Arc<InMemoryStore>>, Parts);

    fn new_state(session: &str) -> SessionState {
        SessionState::new(
            SessionId::new(session).expect("a session identifier"),
            AgentRef::new("main-agent", "fp-1"),
            "ctx",
            BTreeMap::from([("k8s".to_owned(), "1.0.0".to_owned())]),
            Timestamp::from_millis(0),
        )
    }

    fn segment_context() -> SegmentContext {
        SegmentContext::new(
            "system prompt",
            vec![json!({"name": "rhai_pad", "parameters": {"type": "object"}})],
            ModelSnapshot::new("model", ReplayMode::None),
        )
    }

    /// The segment context of the gauge Scenario: a system prompt of 314 characters, so that the request of the new
    /// segment after a compaction holds 451 characters, 181 tokens, 200 with the margin of the tracker.
    fn gauge_context() -> SegmentContext {
        SegmentContext::new(
            "x".repeat(314),
            vec![json!({"name": "rhai_pad", "parameters": {"type": "object"}})],
            ModelSnapshot::new("model", ReplayMode::None),
        )
    }

    fn assemble<P: InferenceProvider>(provider: P, options: Options) -> Rig<P> {
        let sink = Arc::new(RecordingSink::new());
        let store = Arc::new(InMemoryStore::new());
        let root = CancelHandle::new();
        let mut profile = ModelProfile::new("profile-a".to_owned(), "prov".to_owned(), "model".to_owned())
            .with_context_size(options.profile_context)
            .with_replay(options.replay);
        if let Some(cap) = options.reasoning_cap {
            profile = profile.with_reasoning_events(cap);
        }
        let profile = profile.resolve(None).expect("the profile resolves");
        let clock = Arc::clone(&options.clock);
        let plain: Arc<RecordingSink> = Arc::clone(&sink);
        let events: Arc<dyn EventSink> = if let Some(hook) = options.on_event {
            Arc::new(HookedSink {
                inner: Arc::clone(&sink),
                hook,
            })
        } else {
            plain
        };
        let mut config = TurnConfig::new(clock, options.redactor, events, root.clone(), options.budget);
        if let Some(overrun) = options.overrun {
            config = config.with_overrun(overrun);
        }
        if let Some(max_steps) = options.max_steps {
            config = config.with_max_steps(max_steps);
        }
        if let Some(turn_lock) = options.turn_lock {
            config = config.with_turn_lock(turn_lock);
        }
        let strategy = DefaultStrategy::new(
            FixedSummarizer {
                fails: options.summarizer_fails,
                calls: options.summarizer_calls,
                clock: Arc::clone(&options.clock),
                delay: options.summarizer_delay,
            },
            ReplayMode::None,
        );
        let state = options.state.unwrap_or_else(|| new_state(options.session));
        let runner = TurnRunner::new(
            provider,
            strategy,
            profile,
            options.context,
            Scratchpad::new(options.engine),
            Arc::clone(&store),
            state,
            config,
        );
        (runner, Parts { sink, store, root })
    }

    fn delta_text(kind: EventKind) -> Option<String> {
        let EventKind::TextDelta { text, .. } = kind else {
            return None;
        };
        Some(text)
    }

    fn token_usage(kind: &EventKind) -> Option<(u64, u64)> {
        let EventKind::TokenUsage { prompt, completion } = kind else {
            return None;
        };
        Some((*prompt, *completion))
    }

    /// The `(used, max, estimated)` of every `ContextUsage` of the recorded events, in emission order.
    fn context_usages(parts: &Parts) -> Vec<(u64, u64, bool)> {
        kinds(parts)
            .into_iter()
            .filter_map(|kind| {
                let EventKind::ContextUsage { used, max, estimated } = kind else {
                    return None;
                };
                Some((used, max, estimated))
            })
            .collect()
    }

    /// The `(before, after)` of every `ContextCompacted` of the recorded events, in emission order.
    fn context_compacteds(parts: &Parts) -> Vec<(u64, u64)> {
        kinds(parts)
            .into_iter()
            .filter_map(|kind| {
                let EventKind::ContextCompacted { before, after } = kind else {
                    return None;
                };
                Some((before, after))
            })
            .collect()
    }

    fn retry_delay(kind: &EventKind) -> Option<u64> {
        let EventKind::InferenceRetry { delay_ms, .. } = kind else {
            return None;
        };
        Some(*delay_ms)
    }

    fn empty_will_retry(kind: &EventKind) -> Option<bool> {
        let EventKind::EmptyResponse { will_retry } = kind else {
            return None;
        };
        Some(*will_retry)
    }

    fn overrun_elapsed(kind: &EventKind) -> Option<u64> {
        let EventKind::Overrun { elapsed_ms } = kind else {
            return None;
        };
        Some(*elapsed_ms)
    }

    fn tool_result_parts(message: Message) -> Option<(String, String, String)> {
        let Message::ToolResult {
            call_id,
            tool,
            content,
            ..
        } = message
        else {
            return None;
        };
        Some((call_id, tool, content))
    }

    fn kinds(parts: &Parts) -> Vec<EventKind> {
        parts.sink.events().into_iter().map(|event| event.kind).collect()
    }

    fn deltas(parts: &Parts) -> Vec<String> {
        kinds(parts).into_iter().filter_map(delta_text).collect()
    }

    fn reasoning_deltas(parts: &Parts) -> Vec<String> {
        kinds(parts)
            .into_iter()
            .filter_map(|kind| {
                let EventKind::ReasoningDelta { text, .. } = kind else {
                    return None;
                };
                Some(text)
            })
            .collect()
    }

    /// The `Script` audit records of the emitted events, in order (`turn.sdd #152`).
    fn script_records(parts: &Parts) -> Vec<ScriptRecord> {
        kinds(parts)
            .into_iter()
            .filter_map(|kind| {
                let EventKind::Script(record) = kind else {
                    return None;
                };
                Some(record)
            })
            .collect()
    }

    /// The reasoning texts of the assistant messages the history kept.
    fn kept_reasonings(
        runner: &TurnRunner<impl InferenceProvider, Strategy, Arc<InMemoryStore>>,
    ) -> Vec<String> {
        roles(runner)
            .iter()
            .filter_map(|message| {
                let Message::Assistant { reasoning, .. } = message else {
                    return None;
                };
                reasoning.as_ref().map(|thought| thought.text().to_owned())
            })
            .collect()
    }

    async fn run(
        runner: &mut TurnRunner<impl InferenceProvider, Strategy, Arc<InMemoryStore>>,
        text: &str,
    ) -> TurnOutput {
        runner
            .run_turn(text, &CancelHandle::new())
            .await
            .expect("the turn must run")
    }

    fn roles(runner: &TurnRunner<impl InferenceProvider, Strategy, Arc<InMemoryStore>>) -> Vec<Message> {
        runner
            .state()
            .history()
            .messages()
            .iter()
            .map(without_instant)
            .collect()
    }

    // --- scenarios -----------------------------------------------------------------------------------------------

    // Scenario: réponse sans outil
    #[tokio::test]
    async fn reply_without_tool() {
        let provider = Arc::new(ScriptedProvider::new(vec![say("bonjour")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-reply"));
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "a plain answer is a valid turn");
        assert_eq!(
            output.response(),
            "bonjour",
            "the response is the answer of the model"
        );
        assert_eq!(output.calls(), 1, "one model call");
        assert_eq!(
            roles(&runner),
            [
                Message::user("salut"),
                Message::assistant("bonjour", None, Vec::new())
            ],
            "the history keeps the message and the answer"
        );
        let events = kinds(&parts);
        assert_eq!(
            events.first(),
            Some(&EventKind::TurnStarted { turn: TurnId::new(1) }),
            "the turn starts with TurnStarted"
        );
        assert_eq!(
            events.last(),
            Some(&EventKind::TurnEnded {
                turn: TurnId::new(1),
                outcome: Outcome::Valid,
                response: "bonjour".to_owned()
            }),
            "the turn ends with TurnEnded carrying the response"
        );
        assert_eq!(deltas(&parts), ["bonjour"], "the answer is streamed as a delta");
    }

    // Scenario: réponse sans outil (usage rapporté, ou estimé en repli)
    #[tokio::test]
    async fn token_usage_is_reported_then_estimated() {
        let reported = Ok(InferenceResponse::new(
            Message::assistant("one", None, Vec::new()),
            Some(ReportedUsage::new(120, 7)),
        ));
        let provider = Arc::new(ScriptedProvider::new(vec![reported, say("two")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-usage"));
        let _first = run(&mut runner, "a").await;
        let _second = run(&mut runner, "b").await;
        let usages: Vec<(u64, u64)> = kinds(&parts)
            .into_iter()
            .filter_map(|kind| token_usage(&kind))
            .collect();
        assert_eq!(usages.len(), 2, "one TokenUsage per model call");
        assert_eq!(
            usages.first(),
            Some(&(120, 7)),
            "the reported usage is used as is"
        );
        assert!(
            usages
                .get(1)
                .is_some_and(|&(prompt, completion)| prompt > 0 && completion > 0),
            "an estimate replaces the missing report, got {usages:?}"
        );
        let tokens = runner.state().tokens();
        assert_eq!(
            tokens.prompt(),
            120u64.saturating_add(usages.get(1).map_or(0, |u| u.0))
        );
        assert!(tokens.completion() >= 7, "the counters add the completion tokens");
    }

    // Scenario: appel de rhai_pad puis réponse
    #[tokio::test]
    async fn rhai_pad_call_then_answer() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "let x = 2 + 3; x"),
            say("x is five"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-pad"));
        let output = run(&mut runner, "compute").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(output.calls(), 2, "two model calls");
        let messages = roles(&runner);
        assert_eq!(
            messages.get(2),
            Some(&Message::tool_result("c1", RHAI_PAD_TOOL, "5", None)),
            "the result 5 follows the call in the history"
        );
        let requests = provider.requests();
        assert_eq!(
            requests.get(1).map(|request| request.messages().len()),
            Some(3),
            "the second request holds the message, the call and its result"
        );
        assert!(
            requests
                .get(1)
                .is_some_and(|request| request.messages().contains(&Message::tool_result(
                    "c1",
                    RHAI_PAD_TOOL,
                    "5",
                    None
                ))),
            "the result is in the next request"
        );
        let scripts = kinds(&parts)
            .into_iter()
            .filter(|kind| matches!(kind, EventKind::Script(record) if record.script == "let x = 2 + 3; x" && record.result == "5"))
            .count();
        assert_eq!(scripts, 1, "one Script event for the script");
        assert_eq!(
            runner.state().variables().get("x"),
            Some(&TaggedValue::Int(5)),
            "the variable x is in the state"
        );
    }

    // Scenario: erreur transitoire réessayée
    #[tokio::test(start_paused = true)]
    async fn transient_error_is_retried() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::Transient, "upstream exploded"),
            say("recovered"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-retry"));
        let started = tokio::time::Instant::now();
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the retry succeeds");
        assert_eq!(
            output.response(),
            "recovered",
            "the response comes after the retry"
        );
        assert_eq!(output.calls(), 2, "two model calls");
        assert!(
            started.elapsed() >= Duration::from_secs(1),
            "the loop waited for the backoff delay"
        );
        assert!(
            kinds(&parts).contains(&EventKind::InferenceRetry {
                attempt: 1,
                delay_ms: 1000,
                error_class: "transient".to_owned()
            }),
            "one InferenceRetry of 1000 ms"
        );
        assert_eq!(
            roles(&runner),
            [
                Message::user("hello"),
                Message::assistant("recovered", None, Vec::new())
            ],
            "no error message in the history"
        );
    }

    // Scenario: erreur transitoire réessayée (le calendrier repart de zéro après un succès)
    #[tokio::test(start_paused = true)]
    async fn backoff_resets_after_a_success() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::Transient, "x"),
            fail(ErrorClass::Transient, "x"),
            run_script("c1", "1"),
            fail(ErrorClass::Transient, "x"),
            say("end"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-reset"));
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let delays: Vec<u64> = kinds(&parts)
            .into_iter()
            .filter_map(|kind| retry_delay(&kind))
            .collect();
        assert_eq!(
            delays,
            [1000, 2000, 1000],
            "the delays double, then restart after a success"
        );
    }

    // Scenario: annulation pendant le backoff
    #[tokio::test(start_paused = true)]
    async fn cancel_during_backoff() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::Transient, "x"),
            fail(ErrorClass::Transient, "x"),
            fail(ErrorClass::Transient, "x"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-cancel-backoff"));
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let started = tokio::time::Instant::now();
        let (output, ()) = tokio::join!(runner.run_turn("hello", &cancel), async move {
            tokio::time::sleep(Duration::from_millis(500)).await;
            trigger.cancel();
        });
        let output = output.expect("a cancelled turn is not an error");
        assert_eq!(output.outcome(), Outcome::Cancelled, "the turn is cancelled");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "the wait ended with the cancellation, not with the delay"
        );
        assert_eq!(
            roles(&runner),
            [Message::user("hello")],
            "only the incoming message stays"
        );
        assert_eq!(provider.requests().len(), 1, "no call after the cancellation");
        assert!(
            kinds(&parts).iter().any(|kind| matches!(
                kind,
                EventKind::TurnEnded {
                    outcome: Outcome::Cancelled,
                    ..
                }
            )),
            "TurnEnded reports the cancellation"
        );
    }

    // Scenario: erreur permanente
    #[tokio::test]
    async fn permanent_error() {
        let provider = Arc::new(ScriptedProvider::new(vec![fail(
            ErrorClass::Permanent,
            "bad request details",
        )]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-permanent"));
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "a permanent error fails the turn"
        );
        assert_eq!(output.response(), "", "no response after a failure");
        assert_eq!(
            roles(&runner),
            [Message::user("hello")],
            "the history does not carry the error"
        );
        assert!(
            kinds(&parts).iter().any(|kind| matches!(
                kind,
                EventKind::TurnEnded {
                    outcome: Outcome::Failed,
                    ..
                }
            )),
            "TurnEnded is emitted"
        );
        let saved = parts
            .store
            .load(runner.state().id())
            .await
            .expect("load")
            .expect("saved");
        assert!(
            !saved.to_json().expect("json").contains("bad request"),
            "the error text is nowhere in the saved state"
        );
    }

    // Scenario: débordement de contexte
    #[tokio::test]
    async fn context_overflow_compacts_and_retries_once() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::ContextOverflow, "too long"),
            say("fits now"),
        ]));
        let options = Options::named("t-overflow");
        let summaries = Arc::clone(&options.summarizer_calls);
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the retry after the compaction succeeds"
        );
        assert_eq!(output.response(), "fits now", "the answer of the second call");
        assert_eq!(provider.requests().len(), 2, "one new call only");
        assert_eq!(summaries.load(Ordering::SeqCst), 1, "one compaction");
        let boundaries = runner
            .state()
            .segments()
            .iter()
            .filter(|segment| segment.boundary() == BoundaryKind::Compaction)
            .count();
        assert_eq!(boundaries, 1, "a Compaction segment was opened");
        assert!(
            provider
                .requests()
                .get(1)
                .is_some_and(|request| request.messages().first().is_some_and(
                    |first| matches!(first, Message::User { content, .. } if content.contains("the summary"))
                )),
            "the second request starts with the summary"
        );
    }

    // Scenario: débordement de contexte (le second débordement échoue)
    #[tokio::test]
    async fn second_overflow_fails() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::ContextOverflow, "too long"),
            fail(ErrorClass::ContextOverflow, "still too long"),
            say("never"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-overflow-twice"));
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "a second overflow fails the turn"
        );
        assert_eq!(provider.requests().len(), 2, "no third call");
        assert_eq!(output.calls(), 2, "two model calls are reported");
    }

    // Scenario: compaction avant requête
    #[tokio::test]
    async fn compaction_before_request() {
        let mut state = new_state("t-compaction");
        for index in 0..4 {
            state.push_message(
                Message::user(format!("question {index} {}", "x".repeat(400))),
                Timestamp::from_millis(1),
            );
            state.push_message(
                Message::assistant("a".repeat(400), None, Vec::new()),
                Timestamp::from_millis(1),
            );
        }
        let provider = Arc::new(ScriptedProvider::new(vec![say("ok")]));
        let options = Options {
            state: Some(state),
            budget: Budget::new(1000, 50, 100, 100),
            ..Options::named("t-compaction")
        };
        let summaries = Arc::clone(&options.summarizer_calls);
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "last question").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(summaries.load(Ordering::SeqCst), 1, "one compaction");
        let kinds: Vec<BoundaryKind> = runner.state().segments().iter().map(Segment::boundary).collect();
        assert_eq!(
            kinds,
            [BoundaryKind::Start, BoundaryKind::Compaction],
            "a Compaction segment opens after the Start one"
        );
        let requests = provider.requests();
        let messages = requests
            .first()
            .map(InferenceRequest::messages)
            .unwrap_or_default();
        assert_eq!(
            messages.len(),
            2,
            "the request holds the summary and the new message only"
        );
        assert!(
            matches!(messages.first(), Some(Message::User { content, .. }) if content.contains("the summary")),
            "the summary comes first"
        );
        assert_eq!(
            messages.get(1),
            Some(&Message::user("last question")),
            "then the new message"
        );
    }

    // Scenario: compaction avant requête (échec du résumé)
    #[tokio::test]
    async fn failed_summary_fails_the_turn() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::ContextOverflow, "too long"),
            say("never"),
        ]));
        let options = Options {
            summarizer_fails: true,
            ..Options::named("t-summary-fails")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "a summary that fails fails the turn"
        );
        assert_eq!(
            provider.requests().len(),
            1,
            "no call after the failed compaction"
        );
    }

    // Scenario: la jauge suit les usages et la compaction
    #[tokio::test]
    async fn the_gauge_follows_the_usages_and_the_compaction() {
        let reported = Ok(InferenceResponse::new(
            Message::assistant(
                "",
                None,
                vec![ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "1"}))],
            ),
            Some(ReportedUsage::new(889, 10)),
        ));
        let provider = Arc::new(ScriptedProvider::new(vec![reported, say("two")]));
        let options = Options {
            profile_context: 1000,
            budget: Budget::new(1000, 50, 100, 100),
            context: gauge_context(),
            ..Options::named("t-gauge")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(output.response(), "two", "the second response ends the turn");
        assert_eq!(
            context_usages(&parts),
            [(889, 1000, false), (200, 1000, true)],
            "the first usage is the trusted report of the first response, the second the estimate of the second, after the compaction"
        );
        assert_eq!(
            context_compacteds(&parts),
            [(900, 200)],
            "the compaction of the second iteration goes from 900 to 200 tokens"
        );
        let compacted = kinds(&parts)
            .into_iter()
            .find(|kind| matches!(kind, EventKind::ContextCompacted { .. }))
            .expect("ContextCompacted is emitted");
        assert_eq!(
            serde_json::to_value(&compacted).expect("the event serializes"),
            json!({"ContextCompacted": {"before": 900, "after": 200}}),
            "the event carries the two counts and nothing else, no content of the session"
        );
    }

    // Scenario: la jauge suit les usages et la compaction (le débordement force la compaction)
    #[tokio::test]
    async fn the_gauge_follows_a_compaction_forced_by_an_overflow() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::ContextOverflow, "too long"),
            say("fits now"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-gauge-overflow"));
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the retry after the compaction succeeds"
        );
        assert_eq!(
            context_compacteds(&parts),
            [(32, 66)],
            "the compaction of the overflow goes from the seeded session to the estimate of the new segment"
        );
        assert_eq!(
            context_usages(&parts),
            [(66, 100_000, true)],
            "only the successful response emits a ContextUsage, on the estimate"
        );
    }

    // Scenario: la jauge suit les usages et la compaction (un échec n'émet rien)
    #[tokio::test]
    async fn a_failed_attempt_emits_no_context_event() {
        let provider = Arc::new(ScriptedProvider::new(vec![fail(
            ErrorClass::Permanent,
            "bad request",
        )]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-gauge-failed"));
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "the permanent error fails the turn"
        );
        assert!(
            context_usages(&parts).is_empty(),
            "a failed attempt emits no ContextUsage"
        );
        assert!(
            context_compacteds(&parts).is_empty(),
            "no compaction happened, so no ContextCompacted"
        );
    }

    // Scenario: la jauge suit les usages et la compaction (une annulation n'émet rien)
    #[tokio::test]
    async fn a_cancelled_attempt_emits_no_context_usage() {
        let called = Arc::new(Notify::new());
        let hanging = Hanging {
            called: Arc::clone(&called),
        };
        let (mut runner, parts) = assemble(hanging, Options::named("t-gauge-cancelled"));
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let (output, ()) = tokio::join!(runner.run_turn("hello", &cancel), async move {
            called.notified().await;
            trigger.cancel();
        });
        assert_eq!(
            output.expect("turn").outcome(),
            Outcome::Cancelled,
            "the call is abandoned"
        );
        assert!(
            context_usages(&parts).is_empty(),
            "a cancelled attempt emits no ContextUsage"
        );
    }

    // Scenario: la jauge suit les usages et la compaction (une compaction échouée n'émet rien)
    #[tokio::test]
    async fn a_failed_compaction_emits_no_context_event() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::ContextOverflow, "too long"),
            say("never"),
        ]));
        let options = Options {
            summarizer_fails: true,
            ..Options::named("t-gauge-summary-fails")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "the failed compaction fails the turn"
        );
        assert!(
            context_compacteds(&parts).is_empty(),
            "a failed compaction emits no ContextCompacted"
        );
        assert!(
            context_usages(&parts).is_empty(),
            "no response succeeded, so no ContextUsage"
        );
    }

    // Scenario: la jauge suit les usages et la compaction (une compaction annulée n'émet rien)
    #[tokio::test]
    async fn a_cancelled_compaction_emits_no_context_event() {
        let called = Arc::new(Notify::new());
        let sink = Arc::new(RecordingSink::new());
        let store = Arc::new(InMemoryStore::new());
        let root = CancelHandle::new();
        let options = Options {
            budget: Budget::new(1000, 50, 100, 100),
            ..Options::named("t-gauge-cancel-compaction")
        };
        let mut state = new_state("t-gauge-cancel-compaction");
        for index in 0..4 {
            state.push_message(
                Message::user(format!("question {index} {}", "x".repeat(400))),
                Timestamp::from_millis(1),
            );
            state.push_message(
                Message::assistant("a".repeat(400), None, Vec::new()),
                Timestamp::from_millis(1),
            );
        }
        let profile = ModelProfile::new("profile-a".to_owned(), "prov".to_owned(), "model".to_owned())
            .with_context_size(100_000)
            .resolve(None)
            .expect("the profile resolves");
        let clock = Arc::clone(&options.clock);
        let events = Arc::clone(&sink);
        let config = TurnConfig::new(clock, Redactor::new(), events, root.clone(), options.budget);
        let strategy = DefaultStrategy::new(
            HangingSummarizer {
                called: Arc::clone(&called),
            },
            ReplayMode::None,
        );
        let mut runner = TurnRunner::new(
            ScriptedProvider::new(vec![say("never")]),
            strategy,
            profile,
            segment_context(),
            Scratchpad::new(options.engine),
            Arc::clone(&store),
            state,
            config,
        );
        let parts = Parts {
            sink: Arc::clone(&sink),
            store: Arc::clone(&store),
            root: root.clone(),
        };
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let (output, ()) = tokio::join!(runner.run_turn("last question", &cancel), async move {
            called.notified().await;
            trigger.cancel();
        });
        assert_eq!(
            output.expect("turn").outcome(),
            Outcome::Cancelled,
            "the compaction is abandoned"
        );
        assert!(
            context_compacteds(&parts).is_empty(),
            "a cancelled compaction emits no ContextCompacted"
        );
        assert!(
            context_usages(&parts).is_empty(),
            "no response succeeded, so no ContextUsage"
        );
    }

    // Scenario: compaction avant requête (message d'entrée trop gros)
    #[tokio::test]
    async fn oversized_input_is_refused_without_a_call() {
        let provider = Arc::new(ScriptedProvider::new(vec![say("never")]));
        let options = Options {
            budget: Budget::new(1000, 50, 100, 100),
            ..Options::named("t-oversized")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, &"y".repeat(10_000)).await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "an oversized message is refused"
        );
        assert_eq!(output.calls(), 0, "no model call");
        assert!(provider.requests().is_empty(), "the provider was not called");
        assert!(
            roles(&runner).is_empty(),
            "the refused message is not in the history"
        );
        assert!(
            kinds(&parts).iter().any(|kind| matches!(
                kind,
                EventKind::TurnEnded {
                    outcome: Outcome::Failed,
                    ..
                }
            )),
            "TurnEnded is emitted"
        );
    }

    /// Sends a message to the inbox once it is known, as a script of the turn would.
    fn poke(cell: &OnceLock<UserInbox>) {
        if let Some(inbox) = cell.get() {
            inbox.send("hello from the user");
        }
    }

    // Scenario: message utilisateur pendant un script
    #[tokio::test]
    async fn user_message_during_a_script_waits_for_the_result() {
        let cell: Arc<OnceLock<UserInbox>> = Arc::new(OnceLock::new());
        let native = Arc::clone(&cell);
        let options = Options {
            engine: engine_with(move |engine| {
                let _poke = engine.register_fn("poke", move || poke(&native));
            }),
            ..Options::named("t-inbox")
        };
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "poke(); 7"),
            say("seen"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        assert!(
            cell.set(runner.inbox()).is_ok(),
            "the inbox is handed to the native function"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            roles(&runner),
            [
                Message::user("go"),
                Message::assistant(
                    "",
                    None,
                    vec![ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "poke(); 7"}))]
                ),
                Message::tool_result("c1", RHAI_PAD_TOOL, "7", None),
                Message::user("hello from the user"),
                Message::assistant("seen", None, Vec::new()),
            ],
            "the user message follows the result, never the call"
        );
        let requests = provider.requests();
        assert_eq!(
            requests.get(1).and_then(|request| request.messages().last()),
            Some(&Message::user("hello from the user")),
            "the next request carries the message after the result"
        );
    }

    // Scenario: l'inbox posé par l'hôte est celui que la boucle lit
    #[tokio::test]
    async fn host_installed_inbox_is_the_one_the_loop_reads() {
        let host_inbox = UserInbox::default();
        host_inbox.send("hello from the host");
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "1 + 1"),
            say("seen"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-with-inbox"));
        let _wired = runner.with_inbox(host_inbox.clone());
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let installed = roles(&runner);
        // The same turn fed through the inbox `new` creates, before the turn: the installed box must not change
        // where the message lands, only whose box the loop reads.
        let control_provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "1 + 1"),
            say("seen"),
        ]));
        let (mut control, _control_parts) = assemble(
            Arc::clone(&control_provider),
            Options::named("t-with-inbox-control"),
        );
        control.inbox().send("hello from the host");
        let control_output = run(&mut control, "go").await;
        assert_eq!(
            control_output.outcome(),
            Outcome::Valid,
            "the control turn is valid"
        );
        assert_eq!(
            installed,
            roles(&control),
            "the installed box feeds the loop like a message sent through `inbox()`"
        );
        assert!(
            installed.iter().any(|message| matches!(
                message,
                Message::User { content, .. } if content == "hello from the host"
            )),
            "the host message entered the history"
        );
        // `inbox()` hands back the mounted box: its clones share its queue.
        runner.inbox().send("later");
        assert_eq!(
            host_inbox.drain(),
            vec!["later".to_owned()],
            "the box the runner hands back is the one the host installed"
        );
    }

    // Scenario: un seul tour actif
    #[tokio::test]
    async fn only_one_active_turn() {
        let called = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let gated = Gated {
            called: Arc::clone(&called),
            release: Arc::clone(&release),
        };
        let (mut first, _first_parts) = assemble(gated, Options::named("t-single"));
        let task = tokio::spawn(async move {
            let output = first.run_turn("first", &CancelHandle::new()).await;
            (first, output)
        });
        called.notified().await;
        let provider = Arc::new(ScriptedProvider::new(vec![say("second")]));
        let (mut second, _second_parts) = assemble(Arc::clone(&provider), Options::named("t-single"));
        let refused = second.run_turn("second", &CancelHandle::new()).await;
        assert!(
            matches!(refused, Err(SessionError::TurnActive(_))),
            "a second turn on the same session is refused, got {refused:?}"
        );
        assert!(
            second.state().history().messages().is_empty(),
            "the refused turn changed nothing"
        );
        assert!(provider.requests().is_empty(), "the refused turn made no call");
        release.notify_one();
        let (finished, output) = task.await.expect("the first turn task");
        assert_eq!(
            output.expect("first turn").outcome(),
            Outcome::Valid,
            "the first turn completes"
        );
        assert_eq!(
            finished.state().history().messages().len(),
            2,
            "the state of the running turn is intact"
        );
        let again = second.run_turn("second", &CancelHandle::new()).await;
        assert!(again.is_ok(), "the permit is released at the end of the turn");
    }

    // Scenario: un seul tour actif (le permis est relâché après annulation et échec du stockage)
    #[tokio::test]
    async fn permit_is_released_after_a_store_failure() {
        let provider = Arc::new(ScriptedProvider::new(vec![say("one"), say("two")]));
        let sink = Arc::new(RecordingSink::new());
        let options = Options::named("t-store-failure");
        let profile = ModelProfile::new("p".to_owned(), "prov".to_owned(), "m".to_owned())
            .with_context_size(100_000)
            .resolve(None)
            .expect("profile");
        let clock = Arc::clone(&options.clock);
        let events = Arc::clone(&sink);
        let config = TurnConfig::new(
            clock,
            Redactor::new(),
            events,
            CancelHandle::new(),
            options.budget,
        );
        let strategy = DefaultStrategy::new(
            FixedSummarizer {
                fails: false,
                calls: Arc::new(AtomicUsize::new(0)),
                clock: Arc::clone(&options.clock),
                delay: Duration::ZERO,
            },
            ReplayMode::None,
        );
        let mut runner = TurnRunner::new(
            Arc::clone(&provider),
            strategy,
            profile,
            segment_context(),
            Scratchpad::new(options.engine),
            BrokenStore,
            new_state("t-store-failure"),
            config,
        );
        let first = runner.run_turn("a", &CancelHandle::new()).await;
        assert!(
            matches!(first, Err(SessionError::Store(_))),
            "a failed save is rendered, got {first:?}"
        );
        assert!(
            sink.events().iter().any(|event| matches!(
                event.kind,
                EventKind::TurnEnded {
                    outcome: Outcome::Valid,
                    ..
                }
            )),
            "the turn still ended"
        );
        let second = runner.run_turn("b", &CancelHandle::new()).await;
        assert!(
            !matches!(second, Err(SessionError::TurnActive(_))),
            "the permit was released, got {second:?}"
        );
    }

    // --- host turn gates and lease loss ----------------------------------------------------------------------------

    // Scenario (turn.sdd) : une porte de l'hôte est utilisée à la place de la porte du processus
    #[tokio::test]
    async fn a_host_gate_stands_in_place_of_the_process_gate() {
        let state = shared_state();
        let id = SessionId::new("t-host-gate").expect("a session identifier");
        let held: bool = state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(id.clone());
        assert!(
            held,
            "the shared state starts with the session held by another replica"
        );
        let options = Options {
            turn_lock: Some(Arc::new(TestGate::new(state))),
            ..Options::named("t-host-gate")
        };
        let provider = Arc::new(ScriptedProvider::new(vec![say("never")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let refused = runner.run_turn("hello", &CancelHandle::new()).await;
        assert!(
            matches!(&refused, Err(SessionError::TurnActive(gated)) if *gated == id),
            "the host gate must refuse the session with TurnActive, got {refused:?}"
        );
        assert!(provider.requests().is_empty(), "the model was not called");
        assert!(roles(&runner).is_empty(), "the state is unchanged");
        assert!(kinds(&parts).is_empty(), "nothing was emitted");
    }

    // Scenario (turn.sdd) : l'échec d'une porte de l'hôte est rendu
    #[tokio::test]
    async fn a_failing_host_gate_is_rendered_without_change() {
        let options = Options {
            turn_lock: Some(Arc::new(FailingGate)),
            ..Options::named("t-gate-failure")
        };
        let provider = Arc::new(ScriptedProvider::new(vec![say("never")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let refused = runner.run_turn("hello", &CancelHandle::new()).await;
        assert!(
            matches!(&refused, Err(SessionError::TurnLock(reason)) if reason == HOST_FAILURE),
            "the failure of the host gate must be rendered as it was, got {refused:?}"
        );
        assert!(
            provider.requests().is_empty() && roles(&runner).is_empty() && kinds(&parts).is_empty(),
            "a failed gate modifies and emits nothing"
        );
    }

    // Scenario (turn.sdd) : un tour sans porte fournie garde la porte du processus
    #[tokio::test]
    async fn a_turn_without_a_gate_keeps_the_process_gate() {
        let called = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let gated = Gated {
            called: Arc::clone(&called),
            release: Arc::clone(&release),
        };
        let (mut first, _first_parts) = assemble(gated, Options::named("t-process-gate"));
        let task = tokio::spawn(async move { first.run_turn("first", &CancelHandle::new()).await });
        called.notified().await;
        let provider = Arc::new(ScriptedProvider::new(vec![say("second")]));
        let (mut second, _second_parts) = assemble(Arc::clone(&provider), Options::named("t-process-gate"));
        let refused = second.run_turn("second", &CancelHandle::new()).await;
        assert!(
            matches!(refused, Err(SessionError::TurnActive(_))),
            "without a gate of its own, the second runner must meet the process gate, got {refused:?}"
        );
        assert!(provider.requests().is_empty(), "the refused turn made no call");
        release.notify_one();
        let output = task
            .await
            .expect("the first turn task")
            .expect("the first turn runs");
        assert_eq!(output.outcome(), Outcome::Valid, "the first turn completes");
    }

    // Scenario (turn.sdd) : le bail perdu pendant l'inférence annule le tour sans sauvegarde
    #[tokio::test]
    async fn a_lease_lost_during_inference_cancels_without_saving() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let signal = gate.signal();
        let lock: Arc<dyn TurnLock> = gate;
        let called = Arc::new(Notify::new());
        let hanging = Hanging {
            called: Arc::clone(&called),
        };
        let options = Options {
            turn_lock: Some(lock),
            ..Options::named("t-lease-inference")
        };
        let (mut runner, parts) = assemble(hanging, options);
        let trigger = signal;
        let cancel = CancelHandle::new();
        let (output, ()) = tokio::join!(runner.run_turn("hello", &cancel), async move {
            called.notified().await;
            trigger.cancel();
        });
        let output = output.expect("a lease loss is not an error of the function");
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the lost lease cancels the turn"
        );
        assert_eq!(output.response(), "", "no response after the loss");
        let events = kinds(&parts);
        assert_eq!(
            events
                .iter()
                .filter(|kind| matches!(kind, EventKind::TurnLeaseLost { .. }))
                .count(),
            1,
            "TurnLeaseLost is emitted once"
        );
        assert!(
            lease_lost_at(&parts) < turn_ended_at(&parts),
            "TurnLeaseLost must precede TurnEnded"
        );
        assert!(
            matches!(
                events.get(turn_ended_at(&parts)),
                Some(EventKind::TurnEnded {
                    outcome: Outcome::Cancelled,
                    ..
                })
            ),
            "TurnEnded must carry the cancellation"
        );
        let saved = parts
            .store
            .load(runner.state().id())
            .await
            .expect("the store loads");
        assert!(saved.is_none(), "the storage received no save for this turn");
    }

    // Scenario (turn.sdd) : le bail perdu pendant un script annule le tour sans sauvegarde
    #[tokio::test]
    async fn a_lease_lost_during_a_script_cancels_without_saving() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let signal = gate.signal();
        let lock: Arc<dyn TurnLock> = gate;
        let losing = signal;
        let options = Options {
            engine: engine_with(move |engine| {
                let _lose = engine.register_fn("lose", move || losing.cancel());
            }),
            turn_lock: Some(lock),
            ..Options::named("t-lease-script")
        };
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(InferenceResponse::new(
            Message::assistant(
                "",
                None,
                vec![
                    ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "lose(); loop { }"})),
                    ToolCall::new("c2", RHAI_PAD_TOOL, json!({"script": "1"})),
                ],
            ),
            None,
        ))]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = runner
            .run_turn("go", &CancelHandle::new())
            .await
            .expect("a lease loss is not an error of the function");
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the lost lease cancels the script"
        );
        assert!(
            runner.state().history().pending_tool_calls().is_empty(),
            "no call stays without a result, the second one included"
        );
        assert!(
            roles(&runner).iter().any(
                |message| matches!(message, Message::ToolResult { content, .. } if content.contains("cancel"))
            ),
            "a result says the call was cancelled"
        );
        assert_eq!(provider.requests().len(), 1, "no request after the cancellation");
        assert!(
            parts
                .store
                .load(runner.state().id())
                .await
                .expect("the store loads")
                .is_none(),
            "the storage received no save for this turn"
        );
    }

    // Scenario (turn.sdd) : le bail perdu juste avant la sauvegarde l'omet
    #[tokio::test]
    async fn a_lease_lost_just_before_the_save_omits_it() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let signal = gate.signal();
        let lock: Arc<dyn TurnLock> = gate;
        let options = Options {
            turn_lock: Some(lock),
            ..Options::named("t-lease-save")
        };
        let (mut runner, parts) = assemble(Losing { signal }, options);
        let output = runner
            .run_turn("hello", &CancelHandle::new())
            .await
            .expect("a lease loss is not an error of the function");
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "a lost lease cancels even a finished answer"
        );
        assert_eq!(output.calls(), 1, "the final answer was made");
        assert_eq!(output.response(), "", "a cancelled turn carries no response");
        assert!(
            kinds(&parts)
                .iter()
                .any(|kind| matches!(kind, EventKind::TurnLeaseLost { .. })),
            "TurnLeaseLost is emitted"
        );
        assert!(
            parts
                .store
                .load(runner.state().id())
                .await
                .expect("the store loads")
                .is_none(),
            "the save was omitted"
        );
    }

    // Scenario (turn.sdd) : sans perte de bail, rien ne change
    #[tokio::test]
    async fn without_a_lease_loss_nothing_changes() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let lock: Arc<dyn TurnLock> = gate;
        let provider = Arc::new(ScriptedProvider::new(vec![say("ok")]));
        let options = Options {
            turn_lock: Some(lock),
            ..Options::named("t-lease-none")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "a gate that never signals changes nothing"
        );
        assert_eq!(output.response(), "ok", "the response is the answer of the model");
        assert!(
            kinds(&parts)
                .iter()
                .all(|kind| !matches!(kind, EventKind::TurnLeaseLost { .. })),
            "no TurnLeaseLost is emitted"
        );
        let _saved = saved_state(&parts, "t-lease-none").await;
    }

    // Scenario (turn.sdd, 0.11.0) : la sauvegarde à chaque étape est offerte à l'hôte
    #[tokio::test]
    async fn the_step_save_is_offered_to_the_host() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("s1", "1"),
            run_script("s2", "2"),
            say("done"),
        ]));
        let profile = ModelProfile::new("p".to_owned(), "prov".to_owned(), "m".to_owned())
            .with_context_size(100_000)
            .resolve(None)
            .expect("the profile resolves");
        let store = Arc::new(RecordingStore::new());
        let sink = Arc::new(RecordingSink::new());
        let plain: Arc<RecordingSink> = Arc::clone(&sink);
        let events: Arc<dyn EventSink> = plain;
        let config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            events,
            CancelHandle::new(),
            Budget::new(100_000, 100, 1000, 1000),
        )
        .with_step_save();
        let mut runner = TurnRunner::new(
            provider,
            NeverCompacts,
            profile,
            segment_context(),
            Scratchpad::new(engine_with(|_engine| {})),
            Arc::clone(&store),
            new_state("t-step-save"),
            config,
        );
        let output = runner
            .run_turn("hello", &CancelHandle::new())
            .await
            .expect("the turn runs");
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let texts = store.texts();
        assert_eq!(
            texts.len(),
            3,
            "three saves: after each of the two tool steps, then at the end of the turn"
        );
        let first: SessionState = SessionState::from_json(texts.first().expect("the first save"))
            .expect("the first save is readable");
        assert_eq!(
            result_ids(&first),
            ["s1"],
            "the first save carries the first call with its result"
        );
        let second: SessionState = SessionState::from_json(texts.get(1).expect("the second save"))
            .expect("the second save is readable");
        assert_eq!(
            result_ids(&second),
            ["s1", "s2"],
            "the second save carries both calls with their results"
        );
        let last: SessionState =
            SessionState::from_json(texts.last().expect("the last save is the save of the turn"))
                .expect("the last save is readable");
        assert_eq!(
            result_ids(&last),
            ["s1", "s2"],
            "the save of the turn carries both calls with their results"
        );
        assert!(
            sink.events().iter().any(|event| matches!(
                event.kind,
                EventKind::TurnEnded {
                    outcome: Outcome::Valid,
                    ..
                }
            )),
            "the turn ended"
        );
    }

    // Scenario (turn.sdd, 0.11.0) : la sauvegarde à chaque étape est offerte à l'hôte (sans `with_step_save`, une seule)
    #[tokio::test]
    async fn without_step_save_only_the_turn_saves() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("s1", "1"),
            run_script("s2", "2"),
            say("done"),
        ]));
        let profile = ModelProfile::new("p".to_owned(), "prov".to_owned(), "m".to_owned())
            .with_context_size(100_000)
            .resolve(None)
            .expect("the profile resolves");
        let store = Arc::new(RecordingStore::new());
        let sink = Arc::new(RecordingSink::new());
        let plain: Arc<RecordingSink> = Arc::clone(&sink);
        let events: Arc<dyn EventSink> = plain;
        let config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            events,
            CancelHandle::new(),
            Budget::new(100_000, 100, 1000, 1000),
        );
        let mut runner = TurnRunner::new(
            provider,
            NeverCompacts,
            profile,
            segment_context(),
            Scratchpad::new(engine_with(|_engine| {})),
            Arc::clone(&store),
            new_state("t-step-save-off"),
            config,
        );
        let output = runner
            .run_turn("hello", &CancelHandle::new())
            .await
            .expect("the turn runs");
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            store.texts().len(),
            1,
            "without `with_step_save`, the storage receives only the save of the turn"
        );
    }

    // Scenario (turn.sdd, 0.11.0) : une sauvegarde d'étape qui échoue ne fait pas échouer le tour
    #[tokio::test]
    async fn a_failed_step_save_does_not_fail_the_turn() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("s1", "1"),
            run_script("s2", "2"),
            say("done"),
        ]));
        let profile = ModelProfile::new("p".to_owned(), "prov".to_owned(), "m".to_owned())
            .with_context_size(100_000)
            .resolve(None)
            .expect("the profile resolves");
        let store = Arc::new(RecordingStore::refusing_first());
        let sink = Arc::new(RecordingSink::new());
        let plain: Arc<RecordingSink> = Arc::clone(&sink);
        let events: Arc<dyn EventSink> = plain;
        let config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            events,
            CancelHandle::new(),
            Budget::new(100_000, 100, 1000, 1000),
        )
        .with_step_save();
        let mut runner = TurnRunner::new(
            provider,
            NeverCompacts,
            profile,
            segment_context(),
            Scratchpad::new(engine_with(|_engine| {})),
            Arc::clone(&store),
            new_state("t-step-save-fails"),
            config,
        );
        let output = runner
            .run_turn("hello", &CancelHandle::new())
            .await
            .expect("a failed step save is not an error of the function");
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "a step save that fails does not fail the turn"
        );
        assert_eq!(output.response(), "done", "the final response is kept");
        assert_eq!(
            store.texts().len(),
            2,
            "the refused step save leaves no text, the two remaining saves go through"
        );
        assert!(
            sink.events().iter().any(|event| matches!(
                event.kind,
                EventKind::TurnEnded {
                    outcome: Outcome::Valid,
                    ..
                }
            )),
            "the turn ends as a success"
        );
    }

    // Scenario (turn.sdd, 0.11.0) : le crochet avant sauvegarde court aussi pour une sauvegarde d'étape
    #[tokio::test]
    async fn the_before_save_hook_runs_for_the_step_saves_too() {
        let provider = Arc::new(ScriptedProvider::new(vec![run_script("s1", "1"), say("done")]));
        let profile = ModelProfile::new("p".to_owned(), "prov".to_owned(), "m".to_owned())
            .with_context_size(100_000)
            .resolve(None)
            .expect("the profile resolves");
        let store = Arc::new(RecordingStore::new());
        let sink = Arc::new(RecordingSink::new());
        let plain: Arc<RecordingSink> = Arc::clone(&sink);
        let events: Arc<dyn EventSink> = plain;
        let config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            events,
            CancelHandle::new(),
            Budget::new(100_000, 100, 1000, 1000),
        )
        .with_step_save();
        let mut runner = TurnRunner::new(
            provider,
            NeverCompacts,
            profile,
            segment_context(),
            Scratchpad::new(engine_with(|_engine| {})),
            Arc::clone(&store),
            new_state("t-step-save-hook"),
            config,
        );
        let _hook = runner.with_before_save(Arc::new(|state: &mut SessionState| {
            state.set_watchers(vec![json!({"hook": true})]);
        }));
        let output = runner
            .run_turn("hello", &CancelHandle::new())
            .await
            .expect("the turn runs");
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let texts = store.texts();
        assert_eq!(
            texts.len(),
            2,
            "the step save and the save of the turn, both with the hook"
        );
        for text in &texts {
            let state: SessionState = SessionState::from_json(text).expect("every save is readable");
            assert!(
                state
                    .watchers()
                    .iter()
                    .any(|value| value.get("hook").and_then(Value::as_bool) == Some(true)),
                "the hook ran for every save, step saves included: {text}"
            );
        }
    }

    /// An image store of the tests: it keeps the bytes under the identifier it gives and reads them back.
    #[derive(Default)]
    struct TestImageStore {
        puts: AtomicUsize,
        by_id: Mutex<BTreeMap<String, Vec<u8>>>,
    }

    impl ImageStore for TestImageStore {
        fn put(
            &self,
            _session: &SessionId,
            image: &ImageData,
        ) -> impl Future<Output = SessionResult<ImageRef>> + Send {
            let id = format!("img-{}", self.puts.fetch_add(1, Ordering::SeqCst));
            let size = u64::try_from(image.bytes().len()).expect("a test size fits in 64 bits");
            let bytes = image.bytes().to_vec();
            let _replaced = self
                .by_id
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(id.clone(), bytes);
            std::future::ready(Ok(ImageRef::new(id, image.media_type(), size)))
        }

        fn get(
            &self,
            _session: &SessionId,
            image: &ImageRef,
        ) -> impl Future<Output = SessionResult<Vec<u8>>> + Send {
            let held = self
                .by_id
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(image.id())
                .cloned();
            std::future::ready(held.map_or_else(
                || {
                    Err(SessionError::Store(
                        "the test image store does not hold this image".to_owned(),
                    ))
                },
                Ok,
            ))
        }
    }

    /// The bytes of a small PNG: its signature followed by a payload.
    fn png_image() -> ImageData {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.extend_from_slice(b"a capture");
        ImageData::new(ImageMediaType::Png, bytes)
    }

    /// The withheld marks of the image references of the history of a state, in order
    /// (`src/session/image.sdd`): the step-save Scenarios read them back from what the storage received.
    fn withheld_marks(state: &SessionState) -> Vec<bool> {
        state
            .history()
            .messages()
            .iter()
            .filter_map(|message| match message {
                Message::User { images, .. } => Some(images),
                Message::System { .. }
                | Message::Assistant { .. }
                | Message::ToolResult { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .flat_map(|images| images.iter())
            .map(ImageRef::withheld)
            .collect()
    }

    /// A runner of a session that sees images and saves its state after every iteration that ran its tool calls, over
    /// the store that records every save that went through.
    fn step_save_runner(
        session: &'static str,
        provider: Arc<ScriptedProvider>,
        store: Arc<RecordingStore>,
        images: Arc<TestImageStore>,
    ) -> TurnRunner<Arc<ScriptedProvider>, NeverCompacts, Arc<RecordingStore>> {
        let profile = ModelProfile::new("p".to_owned(), "prov".to_owned(), "m".to_owned())
            .with_context_size(100_000)
            .with_vision(true)
            .resolve(None)
            .expect("the profile resolves");
        let config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            Arc::new(RecordingSink::new()),
            CancelHandle::new(),
            Budget::new(100_000, 100, 1000, 1000),
        )
        .with_step_save()
        .with_image_store(images);
        TurnRunner::new(
            provider,
            NeverCompacts,
            profile,
            segment_context(),
            Scratchpad::new(engine_with(|_engine| {})),
            store,
            new_state(session),
            config,
        )
    }

    // Scenario (turn.sdd, 0.11.0) : une sauvegarde d'étape ne laisse pas repartir les images d'un tour sans réponse
    #[tokio::test]
    async fn a_step_save_hands_the_host_images_withheld() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("s1", "1"),
            fail(ErrorClass::Permanent, "the model refuses"),
        ]));
        let store = Arc::new(RecordingStore::new());
        let mut runner = step_save_runner(
            "t-step-images-failed",
            provider,
            Arc::clone(&store),
            Arc::new(TestImageStore::default()),
        );
        let output = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &CancelHandle::new())
            .await
            .expect("a turn that submits a valid image runs");
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "the turn has no answer: the model failed after its tool call"
        );
        let texts = store.texts();
        assert_eq!(texts.len(), 2, "the step save, then the save of the turn");
        for text in &texts {
            let saved: SessionState = SessionState::from_json(text).expect("every save is readable");
            assert_eq!(
                withheld_marks(&saved),
                [true],
                "a step save never lets a host restart a turn without an answer from its images: {text}"
            );
        }
    }

    // Scenario (turn.sdd, 0.11.0) : une sauvegarde d'étape ne laisse pas repartir les images d'un tour sans réponse
    // (un tour `Valid` : la sauvegarde de fin de tour décide de la marque définitive)
    #[tokio::test]
    async fn the_save_of_the_turn_undoes_nothing_for_a_valid_turn() {
        let provider = Arc::new(ScriptedProvider::new(vec![run_script("s1", "1"), say("done")]));
        let store = Arc::new(RecordingStore::new());
        let mut runner = step_save_runner(
            "t-step-images-valid",
            provider,
            Arc::clone(&store),
            Arc::new(TestImageStore::default()),
        );
        let output = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &CancelHandle::new())
            .await
            .expect("a turn that submits a valid image runs");
        assert_eq!(output.outcome(), Outcome::Valid, "the turn answers");
        let texts = store.texts();
        assert_eq!(texts.len(), 2, "the step save, then the save of the turn");
        let step: SessionState = SessionState::from_json(texts.first().expect("the step save"))
            .expect("the step save is readable");
        assert_eq!(
            withheld_marks(&step),
            [true],
            "the step save hands the host images it must not restart from"
        );
        let last: SessionState =
            SessionState::from_json(texts.last().expect("the last save is the save of the turn"))
                .expect("the last save is readable");
        assert_eq!(
            withheld_marks(&last),
            [false],
            "a turn that ends `Valid` sends its images again: the save of the turn decides the mark"
        );
        assert_eq!(
            withheld_marks(runner.state()),
            [false],
            "the step save marked a copy, never the state the runner keeps"
        );
    }

    // Scenario (turn.sdd, 0.11.0) : pas de sauvegarde d'étape sur un tour annulé ou privé de son bail (annulation)
    #[tokio::test]
    async fn a_cancelled_turn_takes_no_step_save() {
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        // The engine holds the cancellation, and `cancel(); 1` lets the script finish after the signal: the step save
        // would come right after this iteration that did run its call, and must be omitted.
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "cancel(); 1"),
            say("never"),
        ]));
        let store = Arc::new(RecordingStore::new());
        let mut runner = TurnRunner::new(
            provider,
            NeverCompacts,
            ModelProfile::new("p".to_owned(), "prov".to_owned(), "m".to_owned())
                .with_context_size(100_000)
                .resolve(None)
                .expect("the profile resolves"),
            segment_context(),
            Scratchpad::new(engine_with(move |engine| {
                let _cancel = engine.register_fn("cancel", move || trigger.cancel());
            })),
            Arc::clone(&store),
            new_state("t-step-cancelled"),
            TurnConfig::new(
                Arc::new(ManualClock::new(Timestamp::from_millis(0))),
                Redactor::new(),
                Arc::new(RecordingSink::new()),
                CancelHandle::new(),
                Budget::new(100_000, 100, 1000, 1000),
            )
            .with_step_save(),
        );
        let output = runner
            .run_turn("go", &cancel)
            .await
            .expect("a cancellation is not an error of the function");
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the cancelled turn ends as a cancellation"
        );
        let texts = store.texts();
        assert_eq!(
            texts.len(),
            1,
            "no step save after the signal, even though the script reached its end: only the save of the turn, \
             which keeps its own rules, got {texts:?}"
        );
    }

    // Scenario (turn.sdd, 0.11.0) : pas de sauvegarde d'étape sur un tour annulé ou privé de son bail (bail perdu)
    #[tokio::test]
    async fn a_lease_lost_turn_takes_no_step_save() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let signal = gate.signal();
        let lock: Arc<dyn TurnLock> = gate;
        // `lose(); 1` lets the script finish after the signal: the step save would come right after this iteration
        // that did run its call, and must be omitted.
        let provider = Arc::new(ScriptedProvider::new(vec![run_script("c1", "lose(); 1")]));
        let losing = signal;
        let store = Arc::new(RecordingStore::new());
        let mut runner = TurnRunner::new(
            Arc::clone(&provider),
            NeverCompacts,
            ModelProfile::new("p".to_owned(), "prov".to_owned(), "m".to_owned())
                .with_context_size(100_000)
                .resolve(None)
                .expect("the profile resolves"),
            segment_context(),
            Scratchpad::new(engine_with(move |engine| {
                let _lose = engine.register_fn("lose", move || losing.cancel());
            })),
            Arc::clone(&store),
            new_state("t-step-lease-lost"),
            TurnConfig::new(
                Arc::new(ManualClock::new(Timestamp::from_millis(0))),
                Redactor::new(),
                Arc::new(RecordingSink::new()),
                CancelHandle::new(),
                Budget::new(100_000, 100, 1000, 1000),
            )
            .with_step_save()
            .with_turn_lock(lock),
        );
        let output = runner
            .run_turn("go", &CancelHandle::new())
            .await
            .expect("a lease loss is not an error of the function");
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the lost lease cancels the turn"
        );
        assert!(
            store.texts().is_empty(),
            "a turn that loses its lease saves nothing, a step save included"
        );
    }

    /// The identifier of every tool result of a state, in order.
    fn result_ids(state: &SessionState) -> Vec<String> {
        state
            .history()
            .messages()
            .iter()
            .filter_map(|message| match message {
                Message::ToolResult { call_id, .. } => Some(call_id.clone()),
                Message::System { .. }
                | Message::User { .. }
                | Message::Assistant { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .collect()
    }

    // Scenario (turn.sdd) : le crochet avant sauvegarde voit chaque sauvegarde
    #[tokio::test]
    async fn the_before_save_hook_sees_every_save() {
        let provider = Arc::new(ScriptedProvider::new(vec![say("done")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-hook"));
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&calls);
        let _hook = runner.with_before_save(Arc::new(move |state: &mut SessionState| {
            let _counted = counted.fetch_add(1, Ordering::SeqCst);
            state.set_watchers(vec![json!({"id": "pose-par-le-crochet"})]);
        }));
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "a plain answer still ends the turn"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "the hook ran for the one save of the turn"
        );
        assert!(
            runner
                .state()
                .watchers()
                .iter()
                .any(|value| value.get("id").and_then(Value::as_str) == Some("pose-par-le-crochet")),
            "the hook modified the state the runner keeps, not a copy"
        );
        let saved = saved_state(&parts, "t-hook").await;
        assert!(
            saved
                .watchers()
                .iter()
                .any(|value| value.get("id").and_then(Value::as_str) == Some("pose-par-le-crochet")),
            "the saved state carries what the hook placed just before the save"
        );
    }

    // Scenario (turn.sdd) : le crochet avant sauvegarde voit chaque sauvegarde (bail perdu : pas d'appel)
    #[tokio::test]
    async fn a_lease_lost_turn_does_not_call_the_before_save_hook() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let signal = gate.signal();
        let lock: Arc<dyn TurnLock> = gate;
        let options = Options {
            turn_lock: Some(lock),
            ..Options::named("t-hook-lost")
        };
        let (mut runner, parts) = assemble(Losing { signal }, options);
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = Arc::clone(&calls);
        let _hook = runner.with_before_save(Arc::new(move |state: &mut SessionState| {
            let _counted = counted.fetch_add(1, Ordering::SeqCst);
            state.set_watchers(vec![json!({"id": "jamais-pose"})]);
        }));
        let output = runner
            .run_turn("hello", &CancelHandle::new())
            .await
            .expect("a lease loss is not an error of the function");
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the lost lease cancels the turn"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "no save for the turn, so no call of the hook"
        );
        assert!(
            parts
                .store
                .load(runner.state().id())
                .await
                .expect("the store loads")
                .is_none(),
            "the storage received no save for this turn"
        );
    }

    // Scenario: outil inconnu
    #[tokio::test]
    async fn unknown_tool_returns_an_error_result() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "inconnu", json!({})),
            say("ok"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-unknown"));
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn continues");
        let result = roles(&runner).into_iter().find_map(tool_result_parts);
        let (call_id, tool, content) = result.expect("a result for the unknown call");
        assert_eq!(call_id, "c1", "the result answers the call");
        assert_eq!(tool, "inconnu", "the result names the tool");
        assert!(
            content.contains("inconnu"),
            "the error names the tool, got {content}"
        );
        // Task (turn.sdd 0.7.5): an unknown tool runs nothing, so its result records no outcome.
        let recorded = recorded_outcomes(&runner);
        assert!(
            recorded.iter().all(|(_, outcome)| outcome.is_none()),
            "an unknown tool records no outcome: {recorded:?}"
        );
    }

    // Scenario: outil inconnu (rhai_pad sans argument script)
    #[tokio::test]
    async fn rhai_pad_without_script_returns_an_error_result() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", RHAI_PAD_TOOL, json!({"code": "1"})),
            say("ok"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-no-script"));
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn continues");
        assert!(
            roles(&runner).iter().any(
                |message| matches!(message, Message::ToolResult { content, .. } if content.contains("script"))
            ),
            "the result tells that the script argument is missing"
        );
    }

    // Scenario: secret absent des sorties
    #[tokio::test]
    async fn secret_is_absent_from_every_output() {
        let mut redactor = Redactor::new();
        redactor.add_secret("s3cr3t-token").expect("secret");
        let reply = Ok(InferenceResponse::new(
            Message::assistant(
                "The key is s3cr3t-token, ok",
                Some(Reasoning::new("model", "thinking about s3cr3t-token")),
                Vec::new(),
            ),
            None,
        ));
        let provider = Arc::new(ScriptedProvider::new(vec![reply]).with_fragments(vec![vec![
            "The key is s3cr".to_owned(),
            "3t-tok".to_owned(),
            "en, ok".to_owned(),
        ]]));
        let options = Options {
            redactor,
            ..Options::named("t-secret")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "tell me").await;
        assert_eq!(
            output.response(),
            "The key is *redacted secret*, ok",
            "the response is masked"
        );
        let streamed = deltas(&parts).concat();
        assert_eq!(
            streamed, "The key is *redacted secret*, ok",
            "the deltas, joined, are masked"
        );
        assert!(
            deltas(&parts).iter().all(|delta| !delta.contains("s3cr")),
            "no delta holds a piece of the secret, got {:?}",
            deltas(&parts)
        );
        let state_text = runner.state().to_json().expect("json");
        assert!(
            !state_text.contains("s3cr3t-token"),
            "the history holds no secret"
        );
        assert!(
            kinds(&parts).iter().any(|kind| matches!(kind, EventKind::TurnEnded { response, .. } if response == "The key is *redacted secret*, ok")),
            "TurnEnded is masked"
        );
    }

    // Scenario: secret absent des sorties (l'écho d'un script et les appels d'outil)
    #[tokio::test]
    async fn secret_is_masked_in_tool_calls_and_results() {
        let mut redactor = Redactor::new();
        redactor.add_secret("tok-123456").expect("secret");
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "\"Bearer tok-123456\""),
            say("done"),
        ]));
        let options = Options {
            redactor,
            ..Options::named("t-secret-tools")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let state_text = runner.state().to_json().expect("json");
        assert!(!state_text.contains("tok-123456"), "no secret in the history");
        let requests = provider.requests();
        let second = requests.get(1).expect("second request");
        assert!(
            !format!("{:?}", second.messages()).contains("tok-123456"),
            "no secret in what the model receives"
        );
        assert!(
            !format!("{:?}", kinds(&parts)).contains("tok-123456"),
            "no secret in the events"
        );
    }

    /// A native tool of the tests: it answers its `text` argument, or `fixed` when one is given.
    struct Native {
        name: &'static str,
        fixed: Option<String>,
        failure: Option<String>,
        wait_for_cancel: bool,
    }

    impl Native {
        /// The result of the call: the cancellation, a failure, the fixed text or the `text` argument.
        async fn answer(&self, arguments: &Value, cancel: &CancelHandle) -> Result<String, String> {
            if self.wait_for_cancel {
                cancel.cancelled().await;
                return Err("stopped by the cancellation".to_owned());
            }
            if let Some(failure) = &self.failure {
                return Err(failure.clone());
            }
            let text = arguments.get("text").and_then(Value::as_str).unwrap_or_default();
            Ok(self.fixed.clone().unwrap_or_else(|| text.to_owned()))
        }

        fn echo(name: &'static str) -> Arc<Self> {
            Arc::new(Self {
                name,
                fixed: None,
                failure: None,
                wait_for_cancel: false,
            })
        }

        /// A tool that fails with `text`.
        fn failing(name: &'static str, text: &str) -> Arc<Self> {
            Arc::new(Self {
                name,
                fixed: None,
                failure: Some(text.to_owned()),
                wait_for_cancel: false,
            })
        }

        /// A tool that waits for the cancellation of the turn handed to it.
        fn waiting(name: &'static str) -> Arc<Self> {
            Arc::new(Self {
                name,
                fixed: None,
                failure: None,
                wait_for_cancel: true,
            })
        }

        fn fixed(name: &'static str, text: &str) -> Arc<Self> {
            Arc::new(Self {
                name,
                fixed: Some(text.to_owned()),
                failure: None,
                wait_for_cancel: false,
            })
        }
    }

    impl NativeTool for Native {
        fn name(&self) -> &str {
            self.name
        }

        fn definition(&self) -> Value {
            json!({"name": self.name, "description": "a test tool", "parameters": {"type": "object"}})
        }

        fn call<'call>(
            &'call self,
            arguments: &'call Value,
            cancel: &'call CancelHandle,
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
            Box::pin(self.answer(arguments, cancel))
        }
    }

    /// A native tool of the tests that reports its calls, as the `skill` tool does (`native.sdd #51`): its event carries
    /// the form derived from the arguments and the outcome as result or error.
    struct Observing {
        name: &'static str,
        failure: Option<String>,
    }

    impl Observing {
        fn new(name: &'static str) -> Arc<Self> {
            Arc::new(Self { name, failure: None })
        }

        /// A tool that answers its `text` argument, or fails with `text`.
        fn broken(name: &'static str, failure: &str) -> Arc<Self> {
            Arc::new(Self {
                name,
                failure: Some(failure.to_owned()),
            })
        }
    }

    impl NativeTool for Observing {
        fn name(&self) -> &str {
            self.name
        }

        fn definition(&self) -> Value {
            json!({"name": self.name, "description": "a test tool", "parameters": {"type": "object"}})
        }

        fn call<'call>(
            &'call self,
            arguments: &'call Value,
            _cancel: &'call CancelHandle,
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
            if let Some(failure) = &self.failure {
                return Box::pin(std::future::ready(Err(failure.clone())));
            }
            let text = arguments
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            Box::pin(std::future::ready(Ok(text)))
        }

        fn event(&self, arguments: &Value, outcome: Result<&str, &str>) -> Option<EventKind> {
            let (result, error) = match outcome {
                Ok(text) => (Some(text.to_owned()), None),
                Err(text) => (None, Some(text.to_owned())),
            };
            Some(EventKind::SkillCall {
                form: if arguments.get("query").is_some() {
                    "search"
                } else {
                    "list"
                }
                .to_owned(),
                query: arguments.get("query").and_then(Value::as_str).map(str::to_owned),
                name: arguments.get("name").and_then(Value::as_str).map(str::to_owned),
                document: None,
                result,
                error,
            })
        }
    }

    /// The `SkillCall` events of the recorded kinds, in emission order.
    fn skill_calls(kinds: &[EventKind]) -> Vec<EventKind> {
        kinds
            .iter()
            .filter(|kind| matches!(kind, EventKind::SkillCall { .. }))
            .cloned()
            .collect()
    }

    // Tâche (turn.sdd #51) : après l'appel d'un tool natif, la boucle émet l'événement rendu par
    // `NativeTool::event`, une fois par appel, échec compris ; aucun événement pour un tool qui rend `None`.
    #[tokio::test]
    async fn a_native_tool_call_emits_its_event_once() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "obs", json!({"text": "a", "name": "deploy"})),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-native-event"));
        assert!(
            runner.with_native_tool(Observing::new("obs")).is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let recorded = kinds(&parts);
        let calls = skill_calls(&recorded);
        assert_eq!(calls.len(), 1, "one event per call: {recorded:?}");
        let Some(EventKind::SkillCall {
            form,
            name,
            result,
            error,
            ..
        }) = calls.first().cloned()
        else {
            panic!("the loop emits the event the tool rendered")
        };
        assert_eq!(form, "list", "the event carries the form of the call");
        assert_eq!(
            name.as_deref(),
            Some("deploy"),
            "the event carries the masked arguments"
        );
        assert_eq!(
            result.as_deref(),
            Some("a"),
            "the event carries the rendered text"
        );
        assert_eq!(error, None, "a successful call carries no error");
    }

    // Tâche (turn.sdd #51) : aucun événement pour un tool qui rend `None`
    #[tokio::test]
    async fn a_native_tool_that_renders_no_event_emits_nothing() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "echo", json!({"text": "a"})),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-native-noevent"));
        assert!(
            runner.with_native_tool(Native::echo("echo")).is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let recorded = kinds(&parts);
        assert!(
            skill_calls(&recorded).is_empty(),
            "a tool that renders `None` emits no event: {recorded:?}"
        );
    }

    // Tâche (turn.sdd #51) : une fois par appel, échec compris
    #[tokio::test]
    async fn a_failed_native_call_emits_its_event() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "obs", json!({})),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-native-event-failed"));
        assert!(
            runner
                .with_native_tool(Observing::broken("obs", "it broke"))
                .is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn goes on after the error"
        );
        let recorded = kinds(&parts);
        let calls = skill_calls(&recorded);
        assert_eq!(calls.len(), 1, "the failure is reported once: {recorded:?}");
        let Some(EventKind::SkillCall { result, error, .. }) = calls.first().cloned() else {
            panic!("the loop emits the event of the failed call")
        };
        assert_eq!(result, None, "a failed call carries no result");
        assert_eq!(
            error.as_deref(),
            Some("it broke"),
            "the failure carries its error text"
        );
    }

    // Tâche (turn.sdd #51) : l'événement porte les arguments et l'issue déjà masqués et bornés
    #[tokio::test]
    async fn a_native_event_carries_no_secret() {
        let mut redactor = Redactor::new();
        redactor.add_secret("tok-123456").expect("secret");
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool(
                "c1",
                "obs",
                json!({"text": "Bearer tok-123456", "name": "tok-123456"}),
            ),
            say("done"),
        ]));
        let options = Options {
            redactor,
            ..Options::named("t-native-event-secret")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        assert!(
            runner.with_native_tool(Observing::new("obs")).is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let recorded = kinds(&parts);
        assert!(
            !format!("{recorded:?}").contains("tok-123456"),
            "no secret in the events: {recorded:?}"
        );
        let calls = skill_calls(&recorded);
        let Some(EventKind::SkillCall { name, result, .. }) = calls.first().cloned() else {
            panic!("the loop emits the event the tool rendered")
        };
        assert_eq!(
            result.as_deref(),
            Some("Bearer *redacted secret*"),
            "the rendered text of the event is masked"
        );
        assert_eq!(
            name.as_deref(),
            Some("*redacted secret*"),
            "the arguments of the event are masked"
        );
    }

    // Scenario: l'événement d'un tool natif est borné et masqué
    //
    // Task (turn.sdd 0.7.5): every text of the event, the arguments of the call included, and the `outcome.error` the
    // loop records on the result are masked and bounded by the render cap of the budget.
    #[tokio::test]
    async fn the_native_event_is_bounded_and_masked() {
        let mut redactor = Redactor::new();
        redactor.add_secret("tok-123456").expect("secret");
        // An argument of several thousands of characters that holds the secret in its middle.
        let long = format!("{}tok-123456{}", "x".repeat(3000), "y".repeat(50));
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "obs", json!({"query": long})),
            say("done"),
        ]));
        let options = Options {
            redactor,
            budget: Budget::new(100_000, 100, 1000, 200),
            ..Options::named("t-native-event-bounded")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        assert!(
            runner
                .with_native_tool(Observing::broken("obs", "tok-123456"))
                .is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let recorded = kinds(&parts);
        assert!(
            !format!("{recorded:?}").contains("tok-123456"),
            "no secret in the events: {recorded:?}"
        );
        let calls = skill_calls(&recorded);
        let Some(EventKind::SkillCall { query, error, .. }) = calls.first().cloned() else {
            panic!("the loop emits the event the tool rendered")
        };
        let query = query.expect("the event carries the argument text");
        assert!(
            query.chars().count() <= 200,
            "the argument text of the event is bounded by the render cap: {} characters",
            query.chars().count()
        );
        let event_error = error.expect("the failed call carries its error text");
        assert_eq!(
            event_error, "*redacted secret*",
            "the error of the event is the masked failure"
        );
        assert!(
            event_error.chars().count() <= 200,
            "the error of the event is bounded by the render cap"
        );

        let Some(outcome) = recorded_outcomes(&runner)
            .into_iter()
            .find(|(call_id, _)| call_id == "c1")
            .and_then(|(_, outcome)| outcome)
        else {
            panic!("the result records an outcome");
        };
        assert_eq!(
            outcome.error(),
            Some("*redacted secret*"),
            "the recorded error is the masked failure"
        );
        assert!(
            outcome.error().is_some_and(|text| text.chars().count() <= 200),
            "the recorded error is bounded by the render cap"
        );
    }

    /// The contents of the tool results of the history, in order.
    fn tool_results(
        runner: &TurnRunner<impl InferenceProvider, Strategy, Arc<InMemoryStore>>,
    ) -> Vec<String> {
        roles(runner)
            .into_iter()
            .filter_map(tool_result_parts)
            .map(|(_, _, content)| content)
            .collect()
    }

    /// The `(call_id, outcome)` of every tool result of the history, in order. The outcome is the one the loop
    /// recorded on the result (`turn.sdd #152`), read from the raw history: `roles` strips it, as a request to the
    /// model strips it.
    fn recorded_outcomes(
        runner: &TurnRunner<impl InferenceProvider, Strategy, Arc<InMemoryStore>>,
    ) -> Vec<(String, Option<ToolOutcome>)> {
        runner
            .state()
            .history()
            .messages()
            .iter()
            .filter_map(|message| {
                let Message::ToolResult { call_id, outcome, .. } = message else {
                    return None;
                };
                Some((call_id.clone(), outcome.clone()))
            })
            .collect()
    }

    // Scenario: un tool natif enregistré est appelé sans scratchpad
    #[tokio::test]
    async fn native_tool_is_called_without_scratchpad() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "echo", json!({"text": "a"})),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-native-echo"));
        assert!(
            runner.with_native_tool(Native::echo("echo")).is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            tool_results(&runner),
            vec!["a".to_owned()],
            "the result is in the history"
        );
        assert!(
            !kinds(&parts)
                .iter()
                .any(|kind| matches!(kind, EventKind::Script(_))),
            "no script ran"
        );
        assert_eq!(output.response(), "done", "the model receives the final answer");
    }

    // Must (native_tool.sdd #2): the error text of a native tool is given to the model as a tool result
    #[tokio::test]
    async fn native_tool_error_is_given_to_the_model_as_a_result() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "broken", json!({})),
            say("done"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-native-error"));
        assert!(
            runner
                .with_native_tool(Native::failing("broken", "it broke"))
                .is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn goes on after the error"
        );
        assert_eq!(
            tool_results(&runner),
            vec!["it broke".to_owned()],
            "the error text is the result"
        );
    }

    // Task #152-miryad-core (src/runtime/turn.sdd): the loop records on every `rhai_pad` result the duration and
    // the masked error, as the `Script` event carries them, so a relecture renders them like the direct call.
    #[tokio::test]
    async fn a_script_result_records_its_outcome() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "throw \"oops\""),
            run_script("c2", "1 + 1"),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-outcome-script"));
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let recorded = recorded_outcomes(&runner);
        let failed = recorded
            .iter()
            .find(|(call_id, _)| call_id == "c1")
            .and_then(|(_, outcome)| outcome.as_ref());
        let Some(failed) = failed else {
            panic!("the failed script must record an outcome");
        };
        let ok = recorded
            .iter()
            .find(|(call_id, _)| call_id == "c2")
            .and_then(|(_, outcome)| outcome.as_ref());
        let Some(ok) = ok else {
            panic!("the successful script must record an outcome");
        };

        let records = script_records(&parts);
        assert_eq!(records.len(), 2, "one Script event per call");
        let failed_record = records
            .iter()
            .find(|record| record.script == "throw \"oops\"")
            .expect("the failed script has a Script event");
        assert!(
            failed.error().is_some(),
            "a failed script records its masked error"
        );
        assert_eq!(
            failed.error(),
            failed_record.error.as_deref(),
            "the recorded error is the masked error of the Script event"
        );
        assert_eq!(
            failed.duration_ms(),
            failed_record.duration_ms,
            "the recorded duration is the duration of the Script event"
        );
        let ok_record = records
            .iter()
            .find(|record| record.script == "1 + 1")
            .expect("the successful script has a Script event");
        assert_eq!(ok.error(), None, "a successful script records no error");
        assert_eq!(
            ok.duration_ms(),
            ok_record.duration_ms,
            "the recorded duration is the duration of the Script event"
        );
    }

    // Task #152-miryad-core (src/runtime/turn.sdd): the loop records on every native tool result the wall duration
    // of the call and its masked error when it failed.
    #[tokio::test]
    async fn a_native_tool_result_records_its_outcome() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "tick", json!({})),
            call_tool("c2", "broken", json!({})),
            say("done"),
        ]));
        let mut options = Options::named("t-outcome-native");
        options.clock = Arc::clone(&clock);
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        assert!(
            runner
                .with_native_tool(Arc::new(ToolTick {
                    name: "tick",
                    clock: Arc::clone(&clock),
                    by: Duration::from_millis(250),
                }))
                .is_ok(),
            "the ticking tool is registered"
        );
        assert!(
            runner
                .with_native_tool(Native::failing("broken", "it broke"))
                .is_ok(),
            "the failing tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let recorded = recorded_outcomes(&runner);
        let tick = recorded
            .iter()
            .find(|(call_id, _)| call_id == "c1")
            .and_then(|(_, outcome)| outcome.as_ref());
        let Some(tick) = tick else {
            panic!("the successful native call must record an outcome");
        };
        assert_eq!(
            tick.duration_ms(),
            250,
            "the outcome carries the wall duration of the call"
        );
        assert_eq!(tick.error(), None, "a successful native tool records no error");
        let broken = recorded
            .iter()
            .find(|(call_id, _)| call_id == "c2")
            .and_then(|(_, outcome)| outcome.as_ref());
        let Some(broken) = broken else {
            panic!("the failed native call must record an outcome");
        };
        assert_eq!(
            broken.error(),
            Some("it broke"),
            "a failed native tool records its masked error"
        );
    }

    // Task #152-miryad-core (src/runtime/turn.sdd): the outcome survives the save and the reload, so a relecture
    // renders the failure and the duration like the direct call.
    #[tokio::test]
    async fn the_outcome_survives_the_save_and_the_reload() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "throw \"oops\""),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-outcome-save"));
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert!(
            runner
                .state()
                .history()
                .messages()
                .iter()
                .any(|message| matches!(message, Message::ToolResult { outcome: Some(_), .. })),
            "the loop recorded an outcome on the tool result"
        );

        let saved = parts
            .store
            .load(runner.state().id())
            .await
            .expect("the store loads")
            .expect("the state is saved at the end of the turn");
        assert_eq!(
            saved.history(),
            runner.state().history(),
            "the reloaded history keeps the outcome the loop recorded"
        );
    }

    // Scenario: un appel sans script est un échec enregistré
    //
    // Task (turn.sdd 0.7.5): the result of a `rhai_pad` call without a `script` argument carries an `outcome` whose
    // error says the script is missing, and the reread of the history keeps it.
    #[tokio::test]
    async fn a_call_without_script_records_a_failure_outcome() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", RHAI_PAD_TOOL, json!({"code": "1"})),
            say("ok"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-no-script-outcome"));
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn continues");

        let saved = parts
            .store
            .load(runner.state().id())
            .await
            .expect("the store loads")
            .expect("the state is saved at the end of the turn");
        let outcome = saved
            .history()
            .messages()
            .iter()
            .find_map(|message| match message {
                Message::ToolResult { call_id, outcome, .. } if call_id == "c1" => Some(outcome),
                Message::System { .. }
                | Message::User { .. }
                | Message::Assistant { .. }
                | Message::ToolResult { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .expect("the reloaded history holds the result of the call");
        let Some(outcome) = outcome else {
            panic!("the result of a call without script records an outcome");
        };
        let error = outcome
            .error()
            .expect("the outcome of a call without script carries an error");
        assert!(
            error.contains("script"),
            "the error says the script is missing: {error}"
        );
    }

    // Task (turn.sdd 0.7.5): the `outcome.error` the loop records on a failed script is bounded by the render cap of
    // the budget, masked like the error of the Script record; the cut leaves its notice, which only a text over the
    // cap gets.
    #[tokio::test]
    async fn a_failed_script_records_a_bounded_outcome_error() {
        let mut redactor = Redactor::new();
        redactor.add_secret("tok-123456").expect("secret");
        let script = format!("throw \"Bearer tok-123456 {}\"", "x".repeat(3000));
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", &script),
            say("done"),
        ]));
        let options = Options {
            redactor,
            ..Options::named("t-script-error-bound")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let Some(outcome) = recorded_outcomes(&runner)
            .into_iter()
            .find(|(call_id, _)| call_id == "c1")
            .and_then(|(_, outcome)| outcome)
        else {
            panic!("the failed script records an outcome");
        };
        let error = outcome.error().expect("the failed script records its error");
        assert!(
            !error.contains("tok-123456"),
            "the recorded error is masked: {error}"
        );
        assert!(
            error.chars().count() <= 1000,
            "the recorded error is bounded by the render cap: {} characters",
            error.chars().count()
        );
        assert!(
            error.contains("output truncated"),
            "the cut leaves its notice: {error}"
        );
    }

    // Must (native_tool.sdd #2): the cancellation of the turn is honoured during the call of a native tool
    #[tokio::test]
    async fn cancel_during_a_native_tool_keeps_the_history_valid() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "slow", json!({})),
            say("never"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-cancel-native"));
        assert!(
            runner.with_native_tool(Native::waiting("slow")).is_ok(),
            "the native tool is registered"
        );
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let (output, ()) = tokio::join!(runner.run_turn("go", &cancel), async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            trigger.cancel();
        });
        let output = output.expect("a cancelled turn is not an error");
        assert_eq!(output.outcome(), Outcome::Cancelled, "the turn is cancelled");
        assert_eq!(
            tool_results(&runner),
            vec!["tool call cancelled".to_owned()],
            "the call has a result that says it was cancelled"
        );
        assert_eq!(provider.requests().len(), 1, "no request after the cancellation");
    }

    // Scenario: un tool natif ne rend jamais un secret déclaré
    #[tokio::test]
    async fn native_tool_never_returns_a_declared_secret() {
        let mut redactor = Redactor::new();
        redactor.add_secret("tok-123456").expect("secret");
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "leak", json!({})),
            say("done"),
        ]));
        let options = Options {
            redactor,
            ..Options::named("t-native-secret")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        assert!(
            runner
                .with_native_tool(Native::fixed("leak", "Bearer tok-123456"))
                .is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let results = tool_results(&runner);
        assert!(
            results.first().is_some_and(|text| text.starts_with("Bearer ")),
            "the masked result is in the history: {results:?}"
        );
        let state_text = runner.state().to_json().expect("json");
        assert!(!state_text.contains("tok-123456"), "no secret in the history");
        let requests = provider.requests();
        let second = requests.get(1).expect("second request");
        assert!(
            !format!("{:?}", second.messages()).contains("tok-123456"),
            "no secret in what the model receives"
        );
        assert!(
            !format!("{:?}", kinds(&parts)).contains("tok-123456"),
            "no secret in the events"
        );
    }

    // Scenario: l'enregistrement d'un nom réservé ou en double est refusé
    #[tokio::test]
    async fn refused_registrations_keep_the_first_valid_tool() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "echo", json!({})),
            say("done"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-native-refused"));
        let reserved = runner.with_native_tool(Native::fixed(RHAI_PAD_TOOL, "x")).err();
        assert!(
            matches!(&reserved, Some(SessionError::InvalidNativeTool { name }) if name == RHAI_PAD_TOOL),
            "the reserved name is refused: {reserved:?}"
        );
        assert!(
            runner.with_native_tool(Native::fixed("echo", "first")).is_ok(),
            "the first tool is registered"
        );
        let duplicate = runner.with_native_tool(Native::fixed("echo", "second")).err();
        assert!(
            matches!(&duplicate, Some(SessionError::InvalidNativeTool { name }) if name == "echo"),
            "the duplicate name is refused: {duplicate:?}"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            tool_results(&runner),
            vec!["first".to_owned()],
            "the first valid tool is still callable"
        );
    }

    // Must (turn.sdd): the text of a native tool is bounded by the render cap of the Budget
    #[tokio::test]
    async fn native_output_is_capped_by_the_budget_render_cap() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "long", json!({})),
            say("done"),
        ]));
        let options = Options {
            budget: Budget::new(100_000, 100, 1000, 200),
            ..Options::named("t-native-cap")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let long = "abcdefghij".repeat(60);
        assert!(
            runner.with_native_tool(Native::fixed("long", &long)).is_ok(),
            "the native tool is registered"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let results = tool_results(&runner);
        let result = results.first().expect("the result is in the history");
        assert!(result.chars().count() <= 200, "the result is capped: {result}");
        assert!(
            result.starts_with("abcdefghij"),
            "the start of the output is kept: {result}"
        );
        assert!(
            result.contains("output truncated"),
            "a notice marks the cut: {result}"
        );
    }

    // Scenario: dépassement de délai signalé sans interruption
    #[tokio::test]
    async fn overrun_is_signalled_once_without_interruption() {
        let options = Options::named("t-overrun");
        let clock = Arc::clone(&options.clock);
        let options = Options {
            overrun: Some(Duration::from_secs(1)),
            engine: engine_with(move |engine| {
                let _tick = engine.register_fn("tick", move || clock.advance(Duration::from_secs(5)));
            }),
            ..options
        };
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "tick(); 1"),
            run_script("c2", "tick(); 2"),
            say("finished"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn ends normally");
        assert_eq!(output.response(), "finished", "the turn was not interrupted");
        let overruns: Vec<u64> = kinds(&parts)
            .into_iter()
            .filter_map(|kind| overrun_elapsed(&kind))
            .collect();
        assert_eq!(
            overruns,
            [5000],
            "a single Overrun, at the iteration that follows the delay"
        );
    }

    // Scenario: dépassement de délai signalé sans interruption (aucun délai configuré)
    #[tokio::test]
    async fn no_overrun_without_a_configured_delay() {
        let options = Options::named("t-no-overrun");
        let clock = Arc::clone(&options.clock);
        let options = Options {
            engine: engine_with(move |engine| {
                let _tick = engine.register_fn("tick", move || clock.advance(Duration::from_secs(500)));
            }),
            ..options
        };
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "tick(); 1"),
            say("fin"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let _output = run(&mut runner, "go").await;
        assert!(
            !kinds(&parts)
                .iter()
                .any(|kind| matches!(kind, EventKind::Overrun { .. })),
            "no delay, no Overrun"
        );
    }

    // Scenario: nombre maximal d'itérations
    #[tokio::test]
    async fn maximum_number_of_iterations() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "1"),
            run_script("c2", "2"),
            run_script("c3", "3"),
            run_script("c4", "4"),
        ]));
        let options = Options {
            max_steps: Some(3),
            ..Options::named("t-max-steps")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Failed, "the limit fails the turn");
        assert_eq!(output.calls(), 3, "three model calls");
        assert_eq!(provider.requests().len(), 3, "no call beyond the limit");
        assert!(!output.response().is_empty(), "a fixed message tells why");
        assert!(
            runner.state().history().pending_tool_calls().is_empty(),
            "every tool call has its result"
        );
    }

    // Scenario: la condition d'arrêt termine le tour après les outils
    #[tokio::test]
    async fn stop_condition_ends_the_turn_after_the_tools() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "1"),
            run_script("c2", "2"),
            run_script("c3", "3"),
        ]));
        let options = Options {
            max_steps: Some(8),
            ..Options::named("t-stop")
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        // The condition becomes true while the second script runs: its Script event is then recorded.
        let stop = || {
            kinds(&parts)
                .iter()
                .filter(|kind| matches!(kind, EventKind::Script(_)))
                .count()
                >= 2
        };
        let output = runner
            .run_turn_until("go", &CancelHandle::new(), &stop)
            .await
            .expect("the turn must run");
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the stop condition ends the turn validly"
        );
        assert_eq!(provider.requests().len(), 2, "exactly two model calls");
        assert_eq!(
            roles(&runner).last(),
            Some(&Message::tool_result("c2", RHAI_PAD_TOOL, "2", None)),
            "the history ends with the result of the second call"
        );
        assert!(
            runner.state().history().pending_tool_calls().is_empty(),
            "every tool call has its result"
        );
        let saved = parts
            .store
            .load(runner.state().id())
            .await
            .expect("the store loads")
            .expect("the state is saved at the end of the turn");
        assert_eq!(
            saved.history().messages().len(),
            runner.state().history().messages().len(),
            "the saved state is the one of the turn"
        );
    }

    // Scenario: une condition toujours fausse ne change rien
    #[tokio::test]
    async fn an_always_false_stop_condition_changes_nothing() {
        let provider = Arc::new(ScriptedProvider::new(vec![run_script("c1", "1"), say("done")]));
        let (mut with_stop, _parts) = assemble(Arc::clone(&provider), Options::named("t-false-stop"));
        let never = || false;
        let stopped = with_stop
            .run_turn_until("go", &CancelHandle::new(), &never)
            .await
            .expect("the turn must run");
        let plain_provider = Arc::new(ScriptedProvider::new(vec![run_script("c1", "1"), say("done")]));
        let (mut plain, _plain_parts) = assemble(Arc::clone(&plain_provider), Options::named("t-false-stop"));
        let unchanged = run(&mut plain, "go").await;
        assert_eq!(stopped.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(unchanged.outcome(), Outcome::Valid, "the plain turn is valid");
        assert_eq!(provider.requests().len(), 2, "two model calls with the condition");
        assert_eq!(plain_provider.requests().len(), 2, "two model calls without it");
        assert_eq!(stopped.response(), unchanged.response(), "the same answer");
    }

    // Scenario: persistance en fin de tour
    #[tokio::test]
    async fn state_is_saved_at_the_end_of_the_turn() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "let x = 2; fn double(a) { a * 2 } double(x)"),
            say("four"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-persist"));
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let loaded = parts
            .store
            .load(runner.state().id())
            .await
            .expect("load")
            .expect("the state was saved");
        assert_eq!(
            &loaded,
            runner.state(),
            "the saved state is the state of the runner"
        );
        assert_eq!(loaded.history().messages().len(), 4, "the history is saved");
        assert_eq!(
            loaded.variables().get("x"),
            Some(&TaggedValue::Int(2)),
            "the variable is saved"
        );
        assert!(
            loaded.functions().keys().any(|key| key.starts_with("double/")),
            "the function is saved, got {:?}",
            loaded.functions()
        );
    }

    // Scenario: persistance en fin de tour (signaux)
    #[tokio::test]
    async fn signals_carry_the_outcome_and_the_rhai_errors() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "throw \"oops\""),
            run_script("c2", "1 + 1"),
            say("recovered"),
            say("second turn"),
        ]));
        let options = Options {
            redactor: Redactor::new(),
            ..Options::named("t-signals")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let _first = run(&mut runner, "go").await;
        let _second = run(&mut runner, "again").await;
        let first = runner
            .state()
            .signals()
            .get(&TurnId::new(1))
            .expect("signals of turn 1");
        assert_eq!(first.outcome(), Some(Outcome::Valid), "the outcome of the turn");
        assert_eq!(first.rhai_errors(), 1, "one Rhai error");
        assert_eq!(first.agent(), "main-agent", "the agent of the session");
        assert_eq!(first.model_profile(), "profile-a", "the model profile");
        assert_eq!(
            first.toolsets().get("k8s").map(String::as_str),
            Some("1.0.0"),
            "the toolset versions"
        );
        let second = runner
            .state()
            .signals()
            .get(&TurnId::new(2))
            .expect("signals of turn 2");
        assert_eq!(second.rhai_errors(), 0, "no error in the second turn");
    }

    // Scenario: annulation (pendant l'inférence, avant la requête, par le handle racine)
    #[tokio::test]
    async fn cancel_during_inference_abandons_the_call() {
        let called = Arc::new(Notify::new());
        let hanging = Hanging {
            called: Arc::clone(&called),
        };
        let (mut runner, _parts) = assemble(hanging, Options::named("t-cancel-inference"));
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let (output, ()) = tokio::join!(runner.run_turn("hello", &cancel), async move {
            called.notified().await;
            trigger.cancel();
        });
        assert_eq!(
            output.expect("turn").outcome(),
            Outcome::Cancelled,
            "the call is abandoned"
        );
        assert_eq!(
            roles(&runner),
            [Message::user("hello")],
            "the history keeps the message only"
        );
    }

    // Scenario: annulation (par le handle racine, avant la requête)
    #[tokio::test]
    async fn root_cancel_before_the_request() {
        let provider = Arc::new(ScriptedProvider::new(vec![say("never")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-root-cancel"));
        parts.root.cancel();
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the root handle cancels the turn"
        );
        assert!(
            provider.requests().is_empty(),
            "no request after the cancellation"
        );
        assert_eq!(output.response(), "", "no response");
    }

    // Scenario: annulation (pendant l'inférence, par le handle racine)
    #[tokio::test]
    async fn root_cancel_during_inference() {
        let called = Arc::new(Notify::new());
        let hanging = Hanging {
            called: Arc::clone(&called),
        };
        let (mut runner, parts) = assemble(hanging, Options::named("t-root-inference"));
        let root = parts.root.clone();
        let turn_cancel = CancelHandle::new();
        let (output, ()) = tokio::join!(runner.run_turn("hello", &turn_cancel), async move {
            called.notified().await;
            root.cancel();
        });
        assert_eq!(
            output.expect("turn").outcome(),
            Outcome::Cancelled,
            "the root handle abandons the call"
        );
    }

    // Scenario: annulation (pendant un script, l'historique reste valide)
    #[tokio::test]
    async fn cancel_during_a_script_keeps_the_history_valid() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(InferenceResponse::new(
                Message::assistant(
                    "",
                    None,
                    vec![
                        ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "loop { }"})),
                        ToolCall::new("c2", RHAI_PAD_TOOL, json!({"script": "1"})),
                    ],
                ),
                None,
            )),
            say("never"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-cancel-script"));
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let (output, ()) = tokio::join!(runner.run_turn("go", &cancel), async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            trigger.cancel();
        });
        assert_eq!(
            output.expect("turn").outcome(),
            Outcome::Cancelled,
            "the script is cancelled"
        );
        assert!(
            runner.state().history().pending_tool_calls().is_empty(),
            "every tool call has a result, the second one included"
        );
        assert_eq!(provider.requests().len(), 1, "no request after the cancellation");
    }

    // Scenario: l'annulation prime sur la condition d'arrêt
    #[tokio::test]
    async fn cancellation_takes_precedence_over_the_stop_condition() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "loop { }"),
            say("never"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-cancel-stop"));
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let always = || true;
        let (output, ()) = tokio::join!(runner.run_turn_until("go", &cancel, &always), async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            trigger.cancel();
        });
        assert_eq!(
            output.expect("turn").outcome(),
            Outcome::Cancelled,
            "the cancellation during the tool wins over a stop condition that is true"
        );
        assert_eq!(provider.requests().len(), 1, "no request after the cancellation");
        assert!(
            runner.state().history().pending_tool_calls().is_empty(),
            "the cancelled call has its result"
        );
    }

    // Scenario: réponse sans outil (la requête porte le prompt système, les tools et le raisonnement rejoué)
    #[tokio::test]
    async fn request_carries_the_segment_context_and_the_replayed_reasoning() {
        let thinking = Ok(InferenceResponse::new(
            Message::assistant(
                "",
                Some(Reasoning::new("model", "let me compute")),
                vec![ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "1"}))],
            ),
            None,
        ));
        let provider = Arc::new(ScriptedProvider::new(vec![thinking, say("one")]));
        let options = Options {
            replay: ReplayMode::AllTurns,
            ..Options::named("t-request")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let _output = run(&mut runner, "go").await;
        let requests = provider.requests();
        let first = requests.first().expect("first request");
        assert_eq!(
            first.system_prompt(),
            "system prompt",
            "the system prompt of the segment"
        );
        assert_eq!(
            first.tools().len(),
            1,
            "the native tool definitions of the segment"
        );
        assert_eq!(first.profile().name(), "profile-a", "the resolved profile");
        let second = requests.get(1).expect("second request");
        assert_eq!(
            second.reasoning(),
            [None, Some(Reasoning::new("model", "let me compute")), None],
            "the reasoning is replayed according to the profile mode"
        );
    }

    // Scenario: réponse sans outil (une réponse qui n'est pas de l'assistant)
    #[tokio::test]
    async fn a_response_that_is_not_an_assistant_message_fails_the_turn() {
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(InferenceResponse::new(
            Message::user("not me"),
            None,
        ))]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-not-assistant"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "an invalid response fails the turn"
        );
        assert_eq!(
            roles(&runner),
            [Message::user("go")],
            "the invalid response is not kept"
        );
    }

    // Non-regression test (../session/history.sdd #4): the `Discarded` branch of the character matches counts zero.
    #[test]
    fn a_discarded_message_counts_zero_characters() {
        let discarded = Message::discarded(
            DiscardCause::Truncated,
            Some(Reasoning::new("model", "a thought of forty thousand characters")),
        );
        assert_eq!(
            message_chars(&discarded),
            0,
            "a discarded message adds no character to the fallback estimate"
        );
        assert_eq!(
            messages_chars(&[discarded, Message::user("x")]),
            1,
            "only the neighbour message must count in the estimate"
        );
    }

    // Non-regression test (../session/history.sdd #4): the usage count gives zero for `Discarded`, reasoning and completion.
    #[tokio::test]
    async fn a_discarded_response_counts_zero_in_the_usage() {
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(InferenceResponse::new(
            Message::discarded(
                DiscardCause::Empty,
                Some(Reasoning::new("model", "a thought never sent to the model")),
            ),
            None,
        ))]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-discarded-zero"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "a discarded message is not an assistant answer: as for any non-assistant response, the turn fails"
        );
        assert_eq!(
            roles(&runner),
            [Message::user("go")],
            "the discarded response must not be kept in the history"
        );
        assert_eq!(
            runner.state().tokens().reasoning(),
            0,
            "the reasoning carried by a discarded message must count zero in the usage"
        );
        assert_eq!(
            runner.state().tokens().completion(),
            0,
            "a discarded message must feed the completion estimate with zero characters when the usage is not reported"
        );
    }

    const CUT_MESSAGE: &str = "the response was cut by the output limit before any text or tool call";

    // Scenario: une réponse vide tronquée par la limite de sortie échoue explicitement
    #[tokio::test]
    async fn an_empty_response_cut_by_the_output_limit_fails_explicitly() {
        let cut = InferenceResponse::new(
            Message::assistant("", Some(Reasoning::new("model", "thinking")), Vec::new()),
            Some(ReportedUsage::new(10, 20).with_reasoning(12)),
        )
        .with_finish_reason(FinishReason::Length);
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(cut)]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-cut-empty"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "an empty cut response fails the turn"
        );
        assert_eq!(
            output.response(),
            CUT_MESSAGE,
            "the fixed message is the response"
        );
        assert_eq!(output.calls(), 1, "no further call to the model");
        assert_eq!(
            roles(&runner),
            [
                Message::user("go"),
                Message::discarded(DiscardCause::Truncated, Some(Reasoning::new("model", "thinking"))),
            ],
            "no empty assistant message and no error text in the history, only the discarded response with its reasoning"
        );
        let events = kinds(&parts);
        assert!(
            events.contains(&EventKind::ResponseTruncated {
                has_text: false,
                has_tool_calls: false
            }),
            "ResponseTruncated is emitted, got {events:?}"
        );
        assert!(
            matches!(
                events.last(),
                Some(EventKind::TurnEnded {
                    outcome: Outcome::Failed,
                    ..
                })
            ),
            "the turn ends with TurnEnded"
        );
        assert_eq!(
            runner.state().tokens().reasoning(),
            12,
            "the reported reasoning tokens are counted"
        );
    }

    // Contract: turn.sdd « Réponse tronquée » / « Réponse vide » (agent-sessions/session#FR-16) — a Length response
    // whose text holds only blanks has no text: it is an empty response cut by the output limit, failing without a
    // retry. The trim in the Length branch is what makes blanks and empty text the same case here, mirroring
    // `whitespace_text_counts_as_an_empty_response` on the Stop side.
    #[tokio::test]
    async fn a_whitespace_only_response_cut_by_the_output_limit_fails_as_empty() {
        let cut = InferenceResponse::new(
            Message::assistant(" \n ", Some(Reasoning::new("m1", "partial thought")), Vec::new()),
            None,
        )
        .with_finish_reason(FinishReason::Length);
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(cut), say("never asked")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-cut-blank"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "a blank response cut by the limit fails the turn, not a valid empty one"
        );
        assert_eq!(
            output.response(),
            CUT_MESSAGE,
            "the fixed cut message is the response"
        );
        assert_eq!(provider.requests().len(), 1, "no retry after a cut response");
        assert_eq!(output.calls(), 1, "a single model call");
        assert!(
            kinds(&parts).contains(&EventKind::ResponseTruncated {
                has_text: false,
                has_tool_calls: false
            }),
            "blanks do not make has_text true"
        );
        let history = roles(&runner);
        assert_eq!(
            history.first(),
            Some(&Message::user("go")),
            "the input message is kept"
        );
        let Some(Message::Discarded {
            cause,
            reasoning: Some(reasoning),
            ..
        }) = history.last()
        else {
            panic!("the history must end with the discarded message, got {history:?}");
        };
        assert_eq!(
            *cause,
            DiscardCause::Truncated,
            "the discarded message carries the truncated cause"
        );
        assert_eq!(
            (reasoning.emitter(), reasoning.text()),
            ("m1", "partial thought"),
            "the partial reasoning is kept with its emitter"
        );
    }

    // Scenario: une réponse tronquée qui porte du texte suit son cours
    #[tokio::test]
    async fn a_truncated_response_that_holds_text_goes_on() {
        let cut = InferenceResponse::new(Message::assistant("Bonjour", None, Vec::new()), None)
            .with_finish_reason(FinishReason::Length);
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(cut)]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-cut-text"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "a cut response with text is valid"
        );
        assert_eq!(output.response(), "Bonjour", "the text is the response");
        assert!(
            kinds(&parts).contains(&EventKind::ResponseTruncated {
                has_text: true,
                has_tool_calls: false
            }),
            "ResponseTruncated carries has_text"
        );
        assert_eq!(
            roles(&runner),
            [
                Message::user("go"),
                Message::assistant("Bonjour", None, Vec::new())
            ],
            "the cut answer is kept"
        );
    }

    #[tokio::test]
    async fn a_truncated_response_that_holds_tool_calls_goes_on() {
        let cut = InferenceResponse::new(
            Message::assistant(
                "",
                None,
                vec![ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "1 + 1"}))],
            ),
            None,
        )
        .with_finish_reason(FinishReason::Length);
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(cut), say("done")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-cut-calls"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "a cut response with a call follows its course"
        );
        assert_eq!(
            output.calls(),
            2,
            "the loop asks the model again after the tool result"
        );
        assert!(
            kinds(&parts).contains(&EventKind::ResponseTruncated {
                has_text: false,
                has_tool_calls: true
            }),
            "ResponseTruncated carries has_tool_calls"
        );
    }

    #[tokio::test]
    async fn a_response_that_is_not_cut_emits_no_truncation() {
        let done = InferenceResponse::new(Message::assistant("ok", None, Vec::new()), None)
            .with_finish_reason(FinishReason::Stop);
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(done)]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-stop"));
        drop(run(&mut runner, "go").await);
        assert!(
            !kinds(&parts)
                .iter()
                .any(|kind| matches!(kind, EventKind::ResponseTruncated { .. })),
            "a stopped response is not truncated"
        );
    }

    #[tokio::test]
    async fn reported_reasoning_tokens_replace_the_estimate() {
        let reply = InferenceResponse::new(
            Message::assistant(
                "ok",
                Some(Reasoning::new("model", "a long thought indeed")),
                Vec::new(),
            ),
            Some(ReportedUsage::new(10, 20).with_reasoning(7)),
        );
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(reply)]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-reasoning"));
        drop(run(&mut runner, "go").await);
        assert_eq!(runner.state().tokens().reasoning(), 7, "the reported count wins");
    }

    // Scenario: les jetons de raisonnement rapportés s'ajoutent au compteur (repli sur l'estimation)
    #[tokio::test]
    async fn missing_reported_reasoning_falls_back_on_the_estimate() {
        let thought = "a long thought indeed ".repeat(40);
        let reply = |usage: Option<ReportedUsage>| {
            InferenceResponse::new(
                Message::assistant("ok", Some(Reasoning::new("model", thought.clone())), Vec::new()),
                usage,
            )
        };
        let mut counted = Vec::new();
        for (session, usage) in [
            ("t-fallback-none", None),
            ("t-fallback-usage", Some(ReportedUsage::new(10, 20))),
        ] {
            let provider = Arc::new(ScriptedProvider::new(vec![Ok(reply(usage))]));
            let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named(session));
            drop(run(&mut runner, "go").await);
            counted.push(runner.state().tokens().reasoning());
        }
        assert!(
            counted.first().is_some_and(|tokens| *tokens > 0),
            "the estimate of a long reasoning is not zero, got {counted:?}"
        );
        assert_eq!(
            counted.first(),
            counted.get(1),
            "a usage without reasoning tokens falls back on the estimate"
        );
    }

    // Scenario: le raisonnement d'une réponse coupée est conservé
    #[tokio::test]
    async fn the_reasoning_of_a_cut_response_is_kept() {
        let mut redactor = Redactor::new();
        redactor.add_secret("s3cr3t").expect("a secret can be declared");
        let options = Options {
            redactor,
            ..Options::named("t-cut-reasoning")
        };
        let cut = InferenceResponse::new(
            Message::assistant(
                "",
                Some(Reasoning::new("m1", "penser longtemps s3cr3t")),
                Vec::new(),
            ),
            None,
        )
        .with_finish_reason(FinishReason::Length);
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(cut), say("never asked")]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "a cut empty response fails the turn"
        );
        assert_eq!(
            output.response(),
            CUT_MESSAGE,
            "the fixed failure message is unchanged"
        );
        assert_eq!(provider.requests().len(), 1, "no second request is made");
        let history = roles(&runner);
        let Some(Message::Discarded {
            cause,
            reasoning: Some(reasoning),
            ..
        }) = history.last()
        else {
            panic!("the history must end with the discarded message, got {history:?}");
        };
        assert_eq!(
            *cause,
            DiscardCause::Truncated,
            "the cause of the discarded message is truncated"
        );
        assert_eq!(reasoning.emitter(), "m1", "the emitter of the reasoning is kept");
        assert_eq!(
            reasoning.text(),
            "penser longtemps *redacted secret*",
            "the reasoning enters the history masked"
        );
    }

    // Scenario: une réponse vide après un résultat d'outil est relancée avec un message correctif
    #[tokio::test]
    async fn an_empty_response_after_a_tool_result_is_retried_with_a_reminder() {
        let empty = InferenceResponse::new(
            Message::assistant("", Some(Reasoning::new("model", "an empty thought")), Vec::new()),
            None,
        )
        .with_finish_reason(FinishReason::Stop);
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "1 + 1"),
            Ok(empty),
            say("fait"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-empty-retry"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the answer after the reminder makes a valid turn"
        );
        assert_eq!(
            output.response(),
            "fait",
            "the answer after the reminder is the response"
        );
        assert_eq!(
            output.calls(),
            3,
            "the request of the reminder counts as a model call"
        );
        assert!(
            kinds(&parts).contains(&EventKind::EmptyResponse { will_retry: true }),
            "the empty response emits EmptyResponse with will_retry"
        );
        let history = roles(&runner);
        assert!(
            history.contains(&Message::discarded(
                DiscardCause::Empty,
                Some(Reasoning::new("model", "an empty thought"))
            )),
            "the discarded empty response keeps its reasoning in the history, got {history:?}"
        );
        assert!(
            !history.iter().any(|message| matches!(
                message,
                Message::Assistant { content, tool_calls, .. } if content.is_empty() && tool_calls.is_empty()
            )),
            "the empty response is not kept as an assistant message"
        );
        let requests = provider.requests();
        let third = requests.get(2).expect("the reminder triggers a third request");
        assert_eq!(
            third.messages().last(),
            Some(&Message::user(EMPTY_REMINDER)),
            "the third request ends with the corrective user message of fixed text"
        );
    }

    // Scenario: le raisonnement d'une réponse vide est gardé mais jamais renvoyé
    #[tokio::test]
    async fn the_reasoning_of_an_empty_response_is_kept_but_never_replayed() {
        let options = Options {
            replay: ReplayMode::AllTurns,
            ..Options::named("t-empty-replay")
        };
        let empty = InferenceResponse::new(
            Message::assistant(
                "",
                Some(Reasoning::new("prov/model", "a discarded thought")),
                Vec::new(),
            ),
            None,
        )
        .with_finish_reason(FinishReason::Stop);
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "1 + 1"),
            Ok(empty),
            say("fait"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn completes after the reminder"
        );
        assert!(
            roles(&runner).contains(&Message::discarded(
                DiscardCause::Empty,
                Some(Reasoning::new("prov/model", "a discarded thought"))
            )),
            "the history keeps the discarded response with its reasoning"
        );
        for request in provider.requests() {
            assert!(
                !request
                    .messages()
                    .iter()
                    .any(|message| matches!(message, Message::Discarded { .. })),
                "a request to the model must never carry a discarded message"
            );
            assert!(
                !request
                    .reasoning()
                    .iter()
                    .flatten()
                    .any(|thought| thought.emitter() == "prov/model"
                        && thought.text() == "a discarded thought"),
                "the reasoning of a discarded response is never replayed"
            );
            assert!(
                !serde_json::to_string(request.messages())
                    .expect("messages serialize")
                    .contains("a discarded thought"),
                "the reasoning of a discarded response never reaches the request in any form"
            );
        }
    }

    // Scenario: une relance vide échoue
    #[tokio::test]
    async fn an_empty_response_after_the_reminder_fails_the_turn() {
        let empty = |thought: &str| {
            Ok(InferenceResponse::new(
                Message::assistant("", Some(Reasoning::new("model", thought)), Vec::new()),
                None,
            ))
        };
        let provider = Arc::new(ScriptedProvider::new(vec![empty("first"), empty("second")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-empty-fail"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "an empty response after the reminder fails the turn"
        );
        assert_eq!(
            output.response(),
            EMPTY_MESSAGE,
            "the fixed empty-response message is the failure message"
        );
        assert_eq!(
            output.calls(),
            2,
            "only the first response and the retry are asked"
        );
        let retried: Vec<bool> = kinds(&parts).iter().filter_map(empty_will_retry).collect();
        assert_eq!(
            retried,
            [true, false],
            "EmptyResponse is emitted twice, will_retry true then false"
        );
        assert_eq!(
            roles(&runner),
            [
                Message::user("go"),
                Message::discarded(DiscardCause::Empty, Some(Reasoning::new("model", "first"))),
                Message::user(EMPTY_REMINDER),
                Message::discarded(DiscardCause::Empty, Some(Reasoning::new("model", "second"))),
            ],
            "the history stays valid and ends with the reminder then the second discarded response"
        );
    }

    // Scenario: un texte fait de blancs est une réponse vide
    #[tokio::test]
    async fn whitespace_text_counts_as_an_empty_response() {
        let blank = InferenceResponse::new(Message::assistant("\n  ", None, Vec::new()), None)
            .with_finish_reason(FinishReason::Stop);
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(blank), say("reprise")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-blank"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the answer after the reminder of a blank response makes a valid turn"
        );
        assert_eq!(
            output.response(),
            "reprise",
            "the answer after the reminder is the response"
        );
        assert!(
            kinds(&parts).contains(&EventKind::EmptyResponse { will_retry: true }),
            "a blank response is treated as an empty one"
        );
        assert!(
            roles(&runner).contains(&Message::discarded(DiscardCause::Empty, None)),
            "the blank response is discarded, without reasoning"
        );
    }

    // Scenario: deux réponses vides séparées par une réponse utile reçoivent chacune un rappel
    #[tokio::test]
    async fn two_empty_responses_around_a_useful_answer_each_get_a_reminder() {
        let empty = || {
            Ok(InferenceResponse::new(
                Message::assistant("", None, Vec::new()),
                None,
            ))
        };
        let provider = Arc::new(ScriptedProvider::new(vec![
            empty(),
            run_script("c1", "1 + 1"),
            empty(),
            say("fini"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-two-empties"));
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the answer after the second reminder makes a valid turn"
        );
        assert_eq!(output.response(), "fini", "the final answer is the response");
        let retried: Vec<bool> = kinds(&parts).iter().filter_map(empty_will_retry).collect();
        assert_eq!(
            retried,
            [true, true],
            "each of the two empty responses gets its own retry"
        );
        let reminders = roles(&runner)
            .iter()
            .filter(|message| **message == Message::user(EMPTY_REMINDER))
            .count();
        assert_eq!(
            reminders, 2,
            "the useful answer in between resets the retry counter: two reminders are in the history"
        );
    }

    #[tokio::test]
    async fn run_turn_future_is_send() {
        fn assert_send<T: Send>(_value: &T) {}
        let provider = Arc::new(ScriptedProvider::new(vec![say("ok")]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-send"));
        let cancel = CancelHandle::new();
        let future = runner.run_turn("go", &cancel);
        assert_send(&future);
        assert!(future.await.is_ok(), "the turn runs");
    }

    // --- masking of the streamed fragments -----------------------------------------------------------------------

    fn stream(redactor: &Redactor, fragments: &[&str]) -> Vec<String> {
        let mut masker = Masker::new(redactor);
        let mut out: Vec<String> = fragments
            .iter()
            .filter_map(|fragment| masker.push(fragment))
            .collect();
        out.extend(masker.finish());
        out
    }

    #[test]
    fn masker_without_secret_passes_fragments_through() {
        let redactor = Redactor::new();
        assert_eq!(
            stream(&redactor, &["ab", "cd"]),
            ["ab", "cd"],
            "nothing is held back"
        );
    }

    #[test]
    fn masker_masks_a_secret_cut_between_fragments() {
        let mut redactor = Redactor::new();
        redactor.add_secret("abcdef").expect("secret");
        for cut in 1..6 {
            let text = "xx abcdef yy";
            let out = stream(
                &redactor,
                &[
                    text.get(..3 + cut).unwrap_or_default(),
                    text.get(3 + cut..).unwrap_or_default(),
                ],
            );
            assert_eq!(
                out.concat(),
                "xx *redacted secret* yy",
                "the secret cut at {cut} is masked"
            );
            assert!(
                out.iter()
                    .all(|piece| !piece.contains('a') || piece.contains("*redacted secret*")),
                "no piece shows a part of the secret cut at {cut}, got {out:?}"
            );
        }
    }

    #[test]
    fn masker_flushes_a_partial_prefix_at_the_end() {
        let mut redactor = Redactor::new();
        redactor.add_secret("abcdef").expect("secret");
        let out = stream(&redactor, &["hello abc"]);
        assert_eq!(
            out.concat(),
            "hello abc",
            "an incomplete prefix is emitted once the response ends"
        );
        assert_eq!(
            out.first().map(String::as_str),
            Some("hello "),
            "but only after holding back the partial prefix `abc`"
        );
    }

    #[test]
    fn masker_handles_multibyte_secrets() {
        let mut redactor = Redactor::new();
        redactor.add_secret("\u{e9}".repeat(6)).expect("secret");
        let out = stream(&redactor, &["a \u{e9}\u{e9}", "\u{e9}\u{e9}\u{e9}\u{e9} b"]);
        assert_eq!(
            out.concat(),
            "a *redacted secret* b",
            "a multi-byte secret cut between fragments is masked"
        );
    }

    #[test]
    fn masker_masks_a_secret_inside_one_fragment_that_ends_in_the_hold_zone() {
        let mut redactor = Redactor::new();
        redactor.add_secret("abcdef").expect("secret");
        assert_eq!(
            stream(&redactor, &["see abcdef"]).concat(),
            "see *redacted secret*",
            "a complete secret at the end"
        );
        assert_eq!(
            stream(&redactor, &["abcdefabcdef!"]).concat(),
            "*redacted secret**redacted secret*!",
            "two secrets in a row"
        );
    }

    #[test]
    fn the_cut_retreats_to_the_start_of_a_complete_occurrence() {
        // Scenario: la coupe recule au début d'une occurrence complète
        // Secret `abcabc`, fragments `x abcabc` then `!`.
        assert_cut_retreats(&["abcabc"], &["x abcabc", "!"], "abcabc");
        // Secrets `abcdef` and `defghi`, fragments `abcdef` then `ghi`: the whole-text masking masks
        // only `abcdef`, `defghi` overlaps it without being masked.
        assert_cut_retreats(&["abcdef", "defghi"], &["abcdef", "ghi"], "abcdef");
        // Secrets `abcdef` and `abcdefgh`, fragments `abcdef` then `gh`: the whole text is the
        // occurrence `abcdefgh`, masked in one piece.
        assert_cut_retreats(&["abcdef", "abcdefgh"], &["abcdef", "gh"], "abcdefgh");
    }

    #[test]
    fn nested_secrets_do_not_fool_the_cut() {
        // Scenario: des secrets imbriqués ne trompent pas la coupe
        let q = "qwe456";
        let r = "rty123";
        let mut redactor = Redactor::new();
        for secret in [
            format!("{q}{q}{r}{q}{r}{q}"), // QQRQRQ
            format!("{r}{q}"),             // RQ
            format!("{r}{q}{q}{r}{q}"),    // RQQRQ
            format!("{q}{q}{r}"),          // QQR
        ] {
            redactor.add_secret(secret).expect("a secret is accepted");
        }
        let fragments = [
            format!("{r}{r}{r}{q}{q}"), // RRRQQ
            format!("{r}{q}{q}{r}{q}"), // RQQRQ
            format!("{q}{r}"),          // QR
            q.to_owned(),               // Q
            format!("{q}{r}{r}{q}"),    // QRRQ
        ];
        let references: Vec<&str> = fragments.iter().map(String::as_str).collect();
        let out = stream(&redactor, &references);
        assert_eq!(
            out.concat(),
            redactor.redact(&fragments.concat()),
            "the concatenation of the deltas equals the masking of the whole text, got {out:?}"
        );
    }

    /// Builds a redactor over `secrets`, streams `fragments` through it and asserts the contract of the cut:
    /// the concatenation of the deltas equals the masking of the whole text, and no delta carries a piece of
    /// `occurrence` that the substitution cannot explain, so no delta reveals raw material of an occurrence
    /// the whole-text masking masks.
    fn assert_cut_retreats(secrets: &[&str], fragments: &[&str], occurrence: &str) {
        let mut redactor = Redactor::new();
        for secret in secrets {
            redactor.add_secret(*secret).expect("a secret is accepted");
        }
        let out = stream(&redactor, fragments);
        assert_eq!(
            out.concat(),
            redactor.redact(&fragments.concat()),
            "the concatenation of the deltas equals the masking of the whole text, got {out:?}"
        );
        for delta in &out {
            assert!(
                !delta_shows_a_piece_of(delta, occurrence),
                "the delta `{delta}` carries a piece of the occurrence `{occurrence}` masked by the whole-text masking"
            );
        }
    }

    /// Tells whether `delta` carries a piece of `occurrence` that the substitution `*redacted secret*` does not
    /// itself contain: a piece the mask letters already cover says nothing about the occurrence, any other
    /// piece reveals its raw material.
    fn delta_shows_a_piece_of(delta: &str, occurrence: &str) -> bool {
        const SUBSTITUTION: &str = "*redacted secret*";
        occurrence.char_indices().any(|(begin, _)| {
            let suffix = occurrence.get(begin..).unwrap_or_default();
            // The prefixes of the suffix starting after its first character are the pieces of `occurrence`
            // that begin at `begin`; the empty prefix is not a piece.
            suffix.char_indices().skip(1).any(|(end, _)| {
                suffix
                    .get(..end)
                    .is_some_and(|piece| !SUBSTITUTION.contains(piece) && delta.contains(piece))
            })
        })
    }

    // Scenario: un secret long ne retient pas le flux
    #[tokio::test]
    async fn a_long_secret_does_not_hold_the_stream() {
        let mut redactor = Redactor::new();
        let secret = "x".repeat(900);
        redactor.add_secret(secret).expect("a long secret is accepted");
        let seen = Arc::new(AtomicBool::new(false));
        let noted = Arc::new(AtomicBool::new(false));
        let options = Options {
            redactor,
            on_event: Some(delta_seen(Arc::clone(&seen))),
            ..Options::named("t-long-secret")
        };
        let (mut runner, parts) = assemble(
            DeltaProbe {
                seen: Arc::clone(&seen),
                noted: Arc::clone(&noted),
                reasoning: false,
            },
            options,
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert!(
            noted.load(Ordering::SeqCst),
            "the first TextDelta was emitted before the second fragment arrived"
        );
        assert_eq!(
            deltas(&parts),
            ["Bonjour, ", "le monde."],
            "a long secret holds back nothing that is not a beginning of it"
        );
    }

    // Scenario: un secret long ne retient pas le flux (les fragments de raisonnement)
    #[tokio::test]
    async fn a_long_secret_does_not_hold_the_reasoning_stream() {
        let mut redactor = Redactor::new();
        let secret = "x".repeat(900);
        redactor.add_secret(secret).expect("a long secret is accepted");
        let seen = Arc::new(AtomicBool::new(false));
        let noted = Arc::new(AtomicBool::new(false));
        let options = Options {
            redactor,
            reasoning_cap: Some(1000),
            on_event: Some(delta_seen(Arc::clone(&seen))),
            ..Options::named("t-long-secret-reasoning")
        };
        let (mut runner, parts) = assemble(
            DeltaProbe {
                seen: Arc::clone(&seen),
                noted: Arc::clone(&noted),
                reasoning: true,
            },
            options,
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert!(
            noted.load(Ordering::SeqCst),
            "the first ReasoningDelta was emitted before the second fragment arrived"
        );
        assert_eq!(
            reasoning_deltas(&parts),
            ["Bonjour, ", "le monde."],
            "a long secret holds back nothing that is not a beginning of it"
        );
    }

    #[test]
    fn inbox_keeps_the_order_and_is_shared_by_clones() {
        let inbox = UserInbox::default();
        let clone = inbox.clone();
        inbox.send("one");
        clone.send(String::from("two"));
        assert_eq!(
            inbox.drain(),
            ["one", "two"],
            "messages come out in the order they were sent"
        );
        assert!(
            clone.drain().is_empty(),
            "draining empties the queue for every clone"
        );
    }

    #[test]
    fn config_debug_hides_the_collaborators() {
        let config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            Arc::new(RecordingSink::new()),
            CancelHandle::new(),
            Budget::new(1000, 10, 10, 10),
        )
        .with_agent("a")
        .with_max_steps(5)
        .with_overrun(Duration::from_secs(2));
        let text = format!("{config:?}");
        assert!(text.contains("max_steps: 5"), "the limits are shown, got {text}");
    }

    // --- session edits (title and flag for analysis) -------------------------------------------------------------

    /// Options whose engine has the functions `ask_title(text)` and `ask_flag(reason)` over `edits`, standing for the
    /// `session` module that the domain `modules` provides.
    fn options_with_edits(session: &'static str, edits: &Arc<SessionEdits>) -> Options {
        let (for_title, for_flag) = (Arc::clone(edits), Arc::clone(edits));
        let mut options = Options::named(session);
        options.engine = engine_with(move |engine| {
            let _title = engine.register_fn("ask_title", move |text: &str| for_title.set_title(text));
            let _flag = engine.register_fn("ask_flag", move |reason: &str| for_flag.flag_for_review(reason));
        });
        options
    }

    fn title_events(parts: &Parts) -> Vec<String> {
        kinds(parts)
            .into_iter()
            .filter_map(|kind| {
                if let EventKind::TitleChanged { title } = kind {
                    Some(title)
                } else {
                    None
                }
            })
            .collect()
    }

    fn review_events(parts: &Parts) -> Vec<String> {
        kinds(parts)
            .into_iter()
            .filter_map(|kind| {
                if let EventKind::ReviewRequested { reason } = kind {
                    Some(reason)
                } else {
                    None
                }
            })
            .collect()
    }

    async fn saved_state(parts: &Parts, id: &str) -> SessionState {
        parts
            .store
            .load(&SessionId::new(id).expect("a session identifier"))
            .await
            .expect("the store loads")
            .expect("the turn saved the state")
    }

    // Scenario: un titre posé par un script apparaît dans l'état et l'événement
    #[tokio::test]
    async fn a_title_set_by_a_script_reaches_the_state_and_the_event() {
        let edits = Arc::new(SessionEdits::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "ask_title(\"  Migration\\nloki \")"),
            run_script("c2", "1 + 1"),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options_with_edits("t-title", &edits));
        let _wired = runner.with_session_edits(Arc::clone(&edits));
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            runner.state().title(),
            Some("Migration loki"),
            "the title is normalized and set in the state"
        );
        assert_eq!(
            title_events(&parts),
            vec!["Migration loki".to_owned()],
            "one TitleChanged event carries the normalized title"
        );
        assert!(edits.take().is_empty(), "the cell was emptied by the loop");
        assert_eq!(
            saved_state(&parts, "t-title").await.title(),
            Some("Migration loki"),
            "the end-of-turn save holds the title"
        );
    }

    // Scenario: un signalement ajoute l'étiquette
    #[tokio::test]
    async fn a_flag_adds_a_review_label() {
        let edits = Arc::new(SessionEdits::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "ask_flag(\"wrong answer on loki\"); ask_flag(\"\")"),
            say("done"),
        ]));
        let mut options = options_with_edits("t-flag", &edits);
        options.clock = Arc::new(ManualClock::new(Timestamp::from_millis(1234)));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let _wired = runner.with_session_edits(Arc::clone(&edits));
        let _output = run(&mut runner, "go").await;
        let labels: Vec<_> = runner
            .state()
            .labels()
            .iter()
            .map(|label| (label.text().to_owned(), label.author(), label.date()))
            .collect();
        assert_eq!(
            labels,
            vec![
                (
                    "review-requested: wrong answer on loki".to_owned(),
                    LabelAuthor::Automatic,
                    Timestamp::from_millis(1234)
                ),
                (
                    "review-requested".to_owned(),
                    LabelAuthor::Automatic,
                    Timestamp::from_millis(1234)
                ),
            ],
            "each flag adds an automatic, dated label on the session"
        );
        assert_eq!(
            review_state(runner.state().labels()),
            Some(ReviewState::Requested(String::new())),
            "the last flag wins in the review state"
        );
        assert_eq!(
            review_events(&parts),
            vec!["wrong answer on loki".to_owned(), String::new()],
            "one ReviewRequested event per flag"
        );
        assert_eq!(
            saved_state(&parts, "t-flag").await.labels().iter().count(),
            2,
            "the end-of-turn save holds the labels"
        );
    }

    #[tokio::test]
    async fn a_long_reason_is_bounded_to_200_characters() {
        let edits = Arc::new(SessionEdits::new());
        let script = format!("ask_flag(\"{}\")", "x".repeat(300));
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", &script),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options_with_edits("t-long", &edits));
        let _wired = runner.with_session_edits(Arc::clone(&edits));
        let _output = run(&mut runner, "go").await;
        let reasons = review_events(&parts);
        assert_eq!(reasons.len(), 1, "one flag, one event");
        assert!(
            reasons
                .iter()
                .all(|reason| reason.chars().count() == 200 && reason.ends_with('\u{2026}')),
            "the reason is bounded to 200 characters, ellipsis included: {reasons:?}"
        );
        let texts: Vec<_> = runner
            .state()
            .labels()
            .iter()
            .map(|label| label.text().chars().count())
            .collect();
        assert_eq!(
            texts,
            vec!["review-requested: ".chars().count() + 200],
            "the label carries the bounded reason"
        );
    }

    // Scenario: un secret n'apparaît nulle part
    #[tokio::test]
    async fn a_secret_never_reaches_a_title_a_reason_or_an_event() {
        let edits = Arc::new(SessionEdits::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script(
                "c1",
                "ask_title(\"deploy with s3cr3t-token\"); ask_flag(\"leak of s3cr3t-token\")",
            ),
            say("done"),
        ]));
        let mut options = options_with_edits("t-secret", &edits);
        options.redactor = {
            let mut redactor = Redactor::new();
            redactor.add_secret("s3cr3t-token").expect("a long enough secret");
            redactor
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let _wired = runner.with_session_edits(Arc::clone(&edits));
        let _output = run(&mut runner, "go").await;
        assert_eq!(
            runner.state().title(),
            Some("deploy with *redacted secret*"),
            "the secret is masked in the title"
        );
        let everything = format!(
            "{:?}{}{}",
            parts.sink.events(),
            runner.state().to_json().expect("the state serializes"),
            saved_state(&parts, "t-secret")
                .await
                .to_json()
                .expect("the saved state serializes")
        );
        assert!(
            !everything.contains("s3cr3t-token"),
            "the secret appears in no event, state or label: {everything}"
        );
        assert!(
            everything.contains("review-requested: leak of *redacted secret*"),
            "the label keeps the masked reason: {everything}"
        );
    }

    // Regression guard for the absence of a cell only: it cannot detect a regression of the application of the edits, the
    // other tests of this section do.
    #[tokio::test]
    async fn a_runner_without_a_cell_ignores_the_edits() {
        let edits = Arc::new(SessionEdits::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", "ask_title(\"unwired\"); ask_flag(\"unwired\")"),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options_with_edits("t-unwired", &edits));
        let _output = run(&mut runner, "go").await;
        assert_eq!(
            runner.state().title(),
            None,
            "a runner without a cell sets no title"
        );
        assert!(
            runner.state().labels().iter().next().is_none(),
            "and adds no label"
        );
        assert!(
            title_events(&parts).is_empty() && review_events(&parts).is_empty(),
            "and emits nothing"
        );
    }

    /// A native tool that fills the cell of session edits, then answers or waits for the cancellation of the turn.
    struct Editing {
        name: &'static str,
        edits: Arc<SessionEdits>,
        wait_for_cancel: bool,
    }

    impl Editing {
        /// The answer, after the cancellation of the turn when the tool was built to wait for it.
        async fn answer(&self, cancel: &CancelHandle) -> Result<String, String> {
            if self.wait_for_cancel {
                cancel.cancelled().await;
            }
            Ok("ok".to_owned())
        }
    }

    impl NativeTool for Editing {
        fn name(&self) -> &str {
            self.name
        }

        fn definition(&self) -> Value {
            json!({"name": "editing", "description": "a test tool", "parameters": {"type": "object"}})
        }

        fn call<'call>(
            &'call self,
            _arguments: &'call Value,
            cancel: &'call CancelHandle,
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
            self.edits.set_title("Title from a native tool");
            self.edits.flag_for_review("flag from a native tool");
            Box::pin(self.answer(cancel))
        }
    }

    // Mutant: the edits applied only after a `rhai_pad` call.
    #[tokio::test]
    async fn a_native_tool_can_fill_the_cell() {
        let edits = Arc::new(SessionEdits::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "editing", json!({})),
            say("done"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-native-edits"));
        assert!(
            runner
                .with_native_tool(Arc::new(Editing {
                    name: "editing",
                    edits: Arc::clone(&edits),
                    wait_for_cancel: false,
                }))
                .is_ok(),
            "the native tool is registered"
        );
        let _wired = runner.with_session_edits(Arc::clone(&edits));
        let _output = run(&mut runner, "go").await;
        assert_eq!(
            runner.state().title(),
            Some("Title from a native tool"),
            "the title is applied"
        );
        assert_eq!(
            title_events(&parts),
            vec!["Title from a native tool".to_owned()],
            "and announced"
        );
        assert_eq!(
            review_events(&parts),
            vec!["flag from a native tool".to_owned()],
            "the flag is applied too"
        );
    }

    // Mutant: `if !output.cancelled { apply }`. A call cancelled during the tool leaves the cell empty for the next turn.
    #[tokio::test]
    async fn a_cancelled_call_leaves_the_cell_empty() {
        let edits = Arc::new(SessionEdits::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            call_tool("c1", "editing", json!({})),
            say("never"),
        ]));
        let (mut runner, _parts) = assemble(Arc::clone(&provider), Options::named("t-cancel-edits"));
        assert!(
            runner
                .with_native_tool(Arc::new(Editing {
                    name: "editing",
                    edits: Arc::clone(&edits),
                    wait_for_cancel: true,
                }))
                .is_ok(),
            "the native tool is registered"
        );
        let _wired = runner.with_session_edits(Arc::clone(&edits));
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let (output, ()) = tokio::join!(runner.run_turn("go", &cancel), async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            trigger.cancel();
        });
        assert_eq!(
            output.expect("a cancelled turn is not an error").outcome(),
            Outcome::Cancelled,
            "the turn is cancelled"
        );
        assert!(
            edits.take().is_empty(),
            "nothing is left in the cell for the next turn"
        );
    }

    // Mutants: the first or the second masking removed in the loop. Title and reason straddle their bounds, through the
    // events, the state and the saved state.
    #[tokio::test]
    async fn a_secret_straddling_a_bound_reaches_no_event_nor_state() {
        let secret = "s3cr3t-token";
        let edits = Arc::new(SessionEdits::new());
        let script = format!(
            "ask_title(\"{}{secret} tail\"); ask_flag(\"{}{secret} tail\"); ask_flag(\"ab\\ncd ef\")",
            "t".repeat(110),
            "r".repeat(192)
        );
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", &script),
            say("done"),
        ]));
        let mut options = options_with_edits("t-bound-secret", &edits);
        options.redactor = {
            let mut redactor = Redactor::new();
            redactor.add_secret(secret).expect("a long enough secret");
            redactor.add_secret("ab cd ef").expect("a long enough secret");
            redactor
        };
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let _wired = runner.with_session_edits(Arc::clone(&edits));
        let _output = run(&mut runner, "go").await;
        let everything = format!(
            "{:?}{}{}",
            parts.sink.events(),
            runner.state().to_json().expect("the state serializes"),
            saved_state(&parts, "t-bound-secret")
                .await
                .to_json()
                .expect("the saved state serializes")
        );
        let chars: Vec<char> = secret.chars().collect();
        for window in chars.windows(6) {
            let piece: String = window.iter().collect();
            assert!(
                !everything.contains(&piece),
                "the piece `{piece}` leaks: {everything}"
            );
        }
        assert!(
            !everything.contains("ab cd ef"),
            "the rebuilt secret leaks: {everything}"
        );
        assert!(runner.state().title().is_some(), "the title was set");
    }

    /// A provider that advances the shared clock by 10 ms before each scripted answer and records the requests it
    /// received, so that a test can watch the instants seen around each model call
    /// (`agent-sessions/session#AC-17`).
    struct Stepping {
        clock: Arc<ManualClock>,
        replies: Mutex<std::vec::IntoIter<Reply>>,
        requests: Mutex<Vec<InferenceRequest>>,
    }

    impl Stepping {
        fn new(clock: Arc<ManualClock>, replies: Vec<Reply>) -> Arc<Self> {
            Arc::new(Self {
                clock,
                replies: Mutex::new(replies.into_iter()),
                requests: Mutex::new(Vec::new()),
            })
        }

        fn requests(&self) -> Vec<InferenceRequest> {
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone()
        }
    }

    impl InferenceProvider for Stepping {
        fn complete(&self, request: InferenceRequest) -> impl Future<Output = Reply> + Send {
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(request);
            self.clock.advance(Duration::from_millis(10));
            let reply = self
                .replies
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .next()
                .expect("the script answers every request");
            std::future::ready(reply)
        }
    }

    /// A native tool that advances the shared clock by 10 ms when called, so that the instant of the result differs
    /// from the instant of the call that produced it.
    struct Ticking {
        name: &'static str,
        clock: Arc<ManualClock>,
    }

    impl NativeTool for Ticking {
        fn name(&self) -> &str {
            self.name
        }

        fn definition(&self) -> Value {
            json!({"name": self.name, "description": "a ticking test tool", "parameters": {"type": "object"}})
        }

        fn call<'call>(
            &'call self,
            _arguments: &'call Value,
            _cancel: &'call CancelHandle,
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
            self.clock.advance(Duration::from_millis(10));
            Box::pin(std::future::ready(Ok("tick".to_owned())))
        }
    }

    // Scenario: les messages portent l'instant de leur ajout
    #[tokio::test]
    async fn messages_carry_the_instant_of_their_addition() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-stamp")
        };
        let provider = Stepping::new(
            Arc::clone(&clock),
            vec![call_tool("c1", "tick", json!({})), say("done")],
        );
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let tool: Arc<dyn NativeTool> = Arc::new(Ticking {
            name: "tick",
            clock: Arc::clone(&clock),
        });
        assert!(
            runner.with_native_tool(tool).is_ok(),
            "the ticking tool is registered"
        );
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let saved = saved_state(&parts, "t-stamp").await;
        let instants: Vec<Option<Timestamp>> = saved.history().messages().iter().map(Message::at).collect();
        assert_eq!(
            instants,
            vec![
                Some(Timestamp::from_millis(0)),  // the incoming user message
                Some(Timestamp::from_millis(10)), // the assistant message with the tool call
                Some(Timestamp::from_millis(20)), // the tool result
                Some(Timestamp::from_millis(30)), // the final answer
            ],
            "the saved messages must carry, in the order of their addition, the instants read from the clock"
        );

        for request in provider.requests() {
            assert!(
                request.messages().iter().all(|message| message.at().is_none()),
                "no request to the provider may carry a message timestamp"
            );
            assert!(
                !serde_json::to_string(request.messages())
                    .expect("the messages of a request serialize")
                    .contains("\"at\""),
                "no timestamp may enter a request in any form"
            );
        }
    }

    // --- restauration --------------------------------------------------------------------------------------------

    /// A persisted state: one `Start` segment with `context`, plus one exchange in the history.
    fn restored_state(session: &str, context: &SegmentContext) -> SessionState {
        let mut state = new_state(session);
        state.push_segment(Segment::new(
            BoundaryKind::Start,
            context.clone(),
            Timestamp::from_millis(1),
        ));
        state.push_message(Message::user("earlier question"), Timestamp::from_millis(2));
        state.push_message(
            Message::assistant("earlier answer", None, Vec::new()),
            Timestamp::from_millis(3),
        );
        state
    }

    /// A context that differs from `segment_context` by its prompt and its tool definitions.
    fn newer_context() -> SegmentContext {
        SegmentContext::new(
            "new prompt",
            vec![
                json!({"name": "rhai_pad", "parameters": {"type": "object"}}),
                json!({"name": "skill", "parameters": {"type": "object"}}),
            ],
            ModelSnapshot::new("model", ReplayMode::None),
        )
    }

    // Scenario: une restauration avec un contexte différent rafraîchit la requête
    #[tokio::test]
    async fn a_restore_with_a_different_context_refreshes_the_request() {
        let store = Arc::new(InMemoryStore::new());
        let persisted = segment_context();
        let state = restored_state("t-restore-diff", &persisted);
        store.save(&state).await.expect("the state saves");
        let reloaded = store
            .load(state.id())
            .await
            .expect("load")
            .expect("the saved state reloads");
        let provider = Arc::new(ScriptedProvider::new(vec![say("ok")]));
        let options = Options {
            state: Some(reloaded),
            context: newer_context(),
            ..Options::named("t-restore-diff")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "fresh question").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let requests = provider.requests();
        let request = requests.first().expect("the turn made one request");
        assert_eq!(
            request.system_prompt(),
            "new prompt",
            "the request carries the prompt of the restore segment, never the persisted one"
        );
        assert_eq!(
            request.tools(),
            newer_context().tool_definitions(),
            "the request carries the new tool definitions"
        );

        let kinds: Vec<BoundaryKind> = runner.state().segments().iter().map(Segment::boundary).collect();
        assert_eq!(
            kinds,
            [BoundaryKind::Start, BoundaryKind::Restore],
            "a Restore segment is added to the state, after the intact start segment"
        );
        assert_eq!(
            runner.state().segments().first().map(Segment::context),
            Some(&persisted),
            "the first segment is intact after the restore"
        );
        assert!(
            runner.state().history().messages().iter().any(|message| matches!(
                message,
                Message::Boundary {
                    kind: BoundaryKind::Restore,
                    ..
                }
            )),
            "the restore boundary is marked in the history"
        );
        assert_eq!(
            request.messages(),
            [
                Message::user("earlier question"),
                Message::assistant("earlier answer", None, Vec::new()),
                Message::boundary(BoundaryKind::Restore),
                Message::user("fresh question"),
            ]
            .as_slice(),
            "the whole history since the last compaction is sent: the restore mark does not cut it"
        );
    }

    // Scenario: une restauration avec le même contexte n'ajoute rien
    #[tokio::test]
    async fn a_restore_with_the_same_context_adds_nothing() {
        let persisted = segment_context();
        let state = restored_state("t-restore-same", &persisted);
        let provider = Arc::new(ScriptedProvider::new(vec![say("ok")]));
        let options = Options {
            state: Some(state),
            ..Options::named("t-restore-same")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "next question").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let kinds: Vec<BoundaryKind> = runner.state().segments().iter().map(Segment::boundary).collect();
        assert_eq!(kinds, [BoundaryKind::Start], "the same context adds no segment");
        assert!(
            !runner
                .state()
                .history()
                .messages()
                .iter()
                .any(|message| matches!(message, Message::Boundary { .. })),
            "the same context adds no boundary to the history"
        );
        let requests = provider.requests();
        let request = requests.first().expect("the turn made one request");
        assert_eq!(
            request.messages(),
            [
                Message::user("earlier question"),
                Message::assistant("earlier answer", None, Vec::new()),
                Message::user("next question"),
            ]
            .as_slice(),
            "the request is the one from before the restore"
        );
    }

    // Scenario: une restauration après compaction part toujours de la compaction
    #[tokio::test]
    async fn a_restore_after_a_compaction_still_starts_from_the_compaction() {
        let persisted = segment_context();
        let mut state = restored_state("t-restore-compacted", &persisted);
        state.push_message(
            Message::boundary(BoundaryKind::Compaction),
            Timestamp::from_millis(4),
        );
        state.push_message(
            Message::user("the summary of the earlier exchange"),
            Timestamp::from_millis(5),
        );
        state.push_message(Message::user("later question"), Timestamp::from_millis(6));
        state.push_message(
            Message::assistant("later answer", None, Vec::new()),
            Timestamp::from_millis(7),
        );
        state.push_segment(Segment::new(
            BoundaryKind::Compaction,
            persisted.clone(),
            Timestamp::from_millis(4),
        ));
        let provider = Arc::new(ScriptedProvider::new(vec![say("ok")]));
        let options = Options {
            state: Some(state),
            context: newer_context(),
            ..Options::named("t-restore-compacted")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "fresh question").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let kinds: Vec<BoundaryKind> = runner.state().segments().iter().map(Segment::boundary).collect();
        assert_eq!(
            kinds,
            [
                BoundaryKind::Start,
                BoundaryKind::Compaction,
                BoundaryKind::Restore
            ],
            "the Restore segment is added after the compaction one"
        );
        let requests = provider.requests();
        let request = requests.first().expect("the turn made one request");
        assert_eq!(
            request.system_prompt(),
            "new prompt",
            "the request carries the prompt of the restore segment"
        );
        assert_eq!(
            request.messages(),
            [
                Message::user("the summary of the earlier exchange"),
                Message::user("later question"),
                Message::assistant("later answer", None, Vec::new()),
                Message::boundary(BoundaryKind::Restore),
                Message::user("fresh question"),
            ]
            .as_slice(),
            "the sent history still starts at the compaction boundary: only a compaction cuts it"
        );
    }

    // Test complémentaire de turn.sdd #13 (`miryad-org/lymaille#23`) : la comparaison du contexte fourni porte sur le
    // DERNIER segment persisté, non sur le premier. Face « même contexte n'ajoute rien » quand le dernier segment
    // porte ce contexte alors que le premier en porte un autre (le mutant first() ouvre un Restore à tort).
    #[tokio::test]
    async fn a_restore_matching_the_last_segment_opens_nothing() {
        let start_context = segment_context();
        let compacted_context = newer_context();
        let mut state = restored_state("t-restore-last", &start_context);
        state.push_message(
            Message::boundary(BoundaryKind::Compaction),
            Timestamp::from_millis(4),
        );
        state.push_message(
            Message::user("the summary of the earlier exchange"),
            Timestamp::from_millis(5),
        );
        state.push_segment(Segment::new(
            BoundaryKind::Compaction,
            compacted_context.clone(),
            Timestamp::from_millis(4),
        ));
        let provider = Arc::new(ScriptedProvider::new(vec![say("ok")]));
        let options = Options {
            state: Some(state),
            context: compacted_context.clone(),
            ..Options::named("t-restore-last")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "next question").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");

        let kinds: Vec<BoundaryKind> = runner.state().segments().iter().map(Segment::boundary).collect();
        assert_eq!(
            kinds,
            [BoundaryKind::Start, BoundaryKind::Compaction],
            "the context of the last segment adds no Restore, whatever the first segment holds"
        );
        assert!(
            !runner.state().history().messages().iter().any(|message| matches!(
                message,
                Message::Boundary {
                    kind: BoundaryKind::Restore,
                    ..
                }
            )),
            "no restore mark enters the history when the last segment already carries the context"
        );
        let requests = provider.requests();
        let request = requests.first().expect("the turn made one request");
        assert_eq!(
            request.system_prompt(),
            "new prompt",
            "the request is the one of the compaction segment, unchanged by the restore"
        );
        assert_eq!(
            request.messages(),
            [
                Message::user("the summary of the earlier exchange"),
                Message::user("next question"),
            ]
            .as_slice(),
            "the request is the one from before the restore"
        );
    }

    // Test complémentaire de turn.sdd #13 (`miryad-org/lymaille#23`) : relancer un runner avec le même contexte sur un
    // état dont le dernier segment est déjà un Restore n'ouvre pas un second Restore (le mutant first() compare au
    // segment Start et rouvrirait une frontière à chaque runner).
    #[tokio::test]
    async fn a_restore_on_a_state_ending_with_a_restore_opens_no_second_one() {
        let store = Arc::new(InMemoryStore::new());
        let persisted = segment_context();
        let state = restored_state("t-restore-twice", &persisted);
        store.save(&state).await.expect("the state saves");
        let reloaded = store
            .load(state.id())
            .await
            .expect("load")
            .expect("the saved state reloads");
        let provider = Arc::new(ScriptedProvider::new(vec![say("first turn")]));
        let options = Options {
            state: Some(reloaded),
            context: newer_context(),
            ..Options::named("t-restore-twice")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "fresh question").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the restore turn is valid");
        let kinds: Vec<BoundaryKind> = runner.state().segments().iter().map(Segment::boundary).collect();
        assert_eq!(
            kinds,
            [BoundaryKind::Start, BoundaryKind::Restore],
            "the differing context opened one Restore"
        );

        let second = Arc::new(ScriptedProvider::new(vec![say("second turn")]));
        let second_options = Options {
            state: Some(runner.state().clone()),
            context: newer_context(),
            ..Options::named("t-restore-twice")
        };
        let (mut second_runner, _second_parts) = assemble(Arc::clone(&second), second_options);
        let second_output = run(&mut second_runner, "another question").await;
        assert_eq!(
            second_output.outcome(),
            Outcome::Valid,
            "the second turn is valid"
        );

        let second_kinds: Vec<BoundaryKind> = second_runner
            .state()
            .segments()
            .iter()
            .map(Segment::boundary)
            .collect();
        assert_eq!(
            second_kinds,
            [BoundaryKind::Start, BoundaryKind::Restore],
            "the same context on a state that already ends with a Restore adds no second one"
        );
        let marks = second_runner
            .state()
            .history()
            .messages()
            .iter()
            .filter(|message| {
                matches!(
                    message,
                    Message::Boundary {
                        kind: BoundaryKind::Restore,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(marks, 1, "the history keeps the single restore mark");
    }

    // --- streamed reasoning (agent-sessions/session#FR-21, miryad-org/lymaille#48) ---------------------------------

    // Scenario: le raisonnement en flux suit le profil sans changer le rejeu
    #[tokio::test]
    async fn streamed_reasoning_follows_the_profile_without_changing_the_replay() {
        let first = Ok(InferenceResponse::new(
            Message::assistant(
                "",
                Some(Reasoning::new("m1", "planifier")),
                vec![ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "1"}))],
            ),
            None,
        ));
        let second = Ok(InferenceResponse::new(
            Message::assistant("Bonjour", Some(Reasoning::new("m1", "penser")), Vec::new()),
            None,
        ));
        let provider = Arc::new(
            ScriptedProvider::new(vec![first, second]).with_typed_fragments(vec![
                vec![InferenceFragment::Reasoning("planifier".to_owned())],
                vec![
                    InferenceFragment::Reasoning("penser".to_owned()),
                    InferenceFragment::Text("Bonjour".to_owned()),
                ],
            ]),
        );
        let mut options = Options::named("t-reasoning-replay");
        options.replay = ReplayMode::AllTurns;
        options.reasoning_cap = Some(1000);
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            reasoning_deltas(&parts),
            ["planifier", "penser"],
            "the reasoning fragments stream in emission order"
        );
        assert_eq!(deltas(&parts), ["Bonjour"], "the text fragments are unchanged");
        assert_eq!(
            kept_reasonings(&runner),
            ["planifier", "penser"],
            "the history keeps the full reasonings"
        );
        let requests = provider.requests();
        let replayed = requests[1].reasoning();
        assert!(
            replayed
                .iter()
                .any(|thought| thought.as_ref().is_some_and(|kept| kept.text() == "planifier")),
            "the replay follows AllTurns, got {replayed:?}"
        );
    }

    // Scenario: le raisonnement en flux est désactivé sans configuration
    #[tokio::test]
    async fn streamed_reasoning_is_disabled_without_configuration() {
        let provider = Arc::new(
            ScriptedProvider::new(vec![Ok(InferenceResponse::new(
                Message::assistant("Bonjour", Some(Reasoning::new("m1", "penser")), Vec::new()),
                None,
            ))])
            .with_typed_fragments(vec![vec![
                InferenceFragment::Reasoning("penser".to_owned()),
                InferenceFragment::Text("Bonjour".to_owned()),
            ]]),
        );
        let (mut runner, parts) = assemble(provider, Options::named("t-reasoning-off"));
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert!(
            reasoning_deltas(&parts).is_empty(),
            "no configuration emits no reasoning delta"
        );
        assert_eq!(deltas(&parts), ["Bonjour"], "the text delta is unchanged");
        assert_eq!(
            kept_reasonings(&runner),
            ["penser"],
            "the history keeps the reasoning"
        );
    }

    // Scenario: le plafond de raisonnement est cumulé par tour
    #[tokio::test]
    async fn the_reasoning_ceiling_is_cumulated_per_turn() {
        let first = Ok(InferenceResponse::new(
            Message::assistant(
                "",
                Some(Reasoning::new("m1", "abc")),
                vec![ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "1"}))],
            ),
            None,
        ));
        let second = Ok(InferenceResponse::new(
            Message::assistant("fin", Some(Reasoning::new("m1", "defgh")), Vec::new()),
            None,
        ));
        let provider = Arc::new(
            ScriptedProvider::new(vec![first, second]).with_typed_fragments(vec![
                vec![InferenceFragment::Reasoning("abc".to_owned())],
                vec![InferenceFragment::Reasoning("defgh".to_owned())],
            ]),
        );
        let mut options = Options::named("t-reasoning-cap");
        options.reasoning_cap = Some(4);
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let streamed = reasoning_deltas(&parts);
        assert_eq!(
            streamed,
            ["abc", "d"],
            "the ceiling truncates the second response without cutting a character"
        );
        let total: usize = streamed.iter().map(String::len).sum();
        assert!(
            total <= 4,
            "the cumulative characters stay within the ceiling, got {total}"
        );
        assert_eq!(
            kept_reasonings(&runner),
            ["abc", "defgh"],
            "the history keeps both reasonings whole"
        );
    }

    // Scenario: le raisonnement en flux est masqué avant la borne
    #[tokio::test]
    async fn streamed_reasoning_is_masked_before_the_ceiling() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("secret-value")
            .expect("the secret is declared");
        let provider = Arc::new(
            ScriptedProvider::new(vec![Ok(InferenceResponse::new(
                Message::assistant("ok", None, Vec::new()),
                None,
            ))])
            .with_typed_fragments(vec![vec![
                InferenceFragment::Reasoning("secret-value".to_owned()),
                InferenceFragment::Text("ok".to_owned()),
            ]]),
        );
        let mut options = Options::named("t-reasoning-mask");
        options.redactor = redactor;
        options.reasoning_cap = Some(5);
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        // The whole fragment masks to `*redacted secret*` before the truncation to 5 characters; truncating
        // first would emit `secre`, where the secret no longer matches.
        assert_eq!(
            reasoning_deltas(&parts),
            ["*reda"],
            "the masking precedes any truncation"
        );
        assert!(
            !reasoning_deltas(&parts)
                .iter()
                .any(|text| text.contains("secret-value"))
        );
        assert_eq!(deltas(&parts), ["ok"], "the text delta is unchanged");
    }

    // Scenario: le repli complete émet le raisonnement final
    #[tokio::test]
    async fn the_complete_fallback_emits_the_final_reasoning() {
        let mut options = Options::named("t-reasoning-fallback");
        options.reasoning_cap = Some(1000);
        let (mut runner, parts) = assemble(CompleteReasoned, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            output.response(),
            "Bonjour",
            "the response is the answer of the model"
        );
        assert_eq!(
            reasoning_deltas(&parts),
            ["penser"],
            "the final reasoning is emitted exactly once"
        );
        assert_eq!(deltas(&parts), ["Bonjour"], "the text is streamed");
        let events = kinds(&parts);
        let text_at = events
            .iter()
            .position(|kind| matches!(kind, EventKind::TextDelta { .. }));
        let reasoning_at = events
            .iter()
            .position(|kind| matches!(kind, EventKind::ReasoningDelta { .. }));
        assert!(
            text_at
                .zip(reasoning_at)
                .is_some_and(|(text, reasoning)| text < reasoning),
            "the text delta precedes the reasoning delta"
        );
    }

    // Scenario: un plafond de raisonnement nul supprime les fragments
    #[tokio::test]
    async fn a_zero_reasoning_ceiling_drops_the_fragments() {
        let provider = Arc::new(
            ScriptedProvider::new(vec![Ok(InferenceResponse::new(
                Message::assistant("ok", Some(Reasoning::new("m1", "penser")), Vec::new()),
                None,
            ))])
            .with_typed_fragments(vec![vec![
                InferenceFragment::Reasoning("penser".to_owned()),
                InferenceFragment::Text("ok".to_owned()),
            ]]),
        );
        let mut options = Options::named("t-reasoning-zero");
        options.reasoning_cap = Some(0);
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert!(
            reasoning_deltas(&parts).is_empty(),
            "a zero ceiling emits no reasoning delta"
        );
        assert_eq!(deltas(&parts), ["ok"], "the text delta is unchanged");
        assert_eq!(
            kept_reasonings(&runner),
            ["penser"],
            "the history keeps the reasoning"
        );
    }

    // Scenario: la troncature du raisonnement respecte les caractères
    #[tokio::test]
    async fn reasoning_truncation_respects_characters() {
        let provider = Arc::new(
            ScriptedProvider::new(vec![Ok(InferenceResponse::new(
                Message::assistant("ok", Some(Reasoning::new("m1", "\u{e9}\u{e9}")), Vec::new()),
                None,
            ))])
            .with_typed_fragments(vec![vec![InferenceFragment::Reasoning(
                "\u{e9}\u{e9}".to_owned(),
            )]]),
        );
        let mut options = Options::named("t-reasoning-multibyte");
        options.reasoning_cap = Some(1);
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            reasoning_deltas(&parts),
            ["\u{e9}"],
            "the truncation cuts characters, not bytes"
        );
        assert_eq!(
            kept_reasonings(&runner),
            ["\u{e9}\u{e9}"],
            "the history keeps the whole reasoning"
        );
    }

    // Scenario: un secret coupé entre deux fragments de raisonnement est masqué
    #[tokio::test]
    async fn a_secret_cut_between_reasoning_fragments_is_masked() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("secret-value")
            .expect("the secret is declared");
        let provider = Arc::new(
            ScriptedProvider::new(vec![Ok(InferenceResponse::new(
                Message::assistant("ok", None, Vec::new()),
                None,
            ))])
            .with_typed_fragments(vec![vec![
                InferenceFragment::Reasoning("sec".to_owned()),
                InferenceFragment::Reasoning("ret-value".to_owned()),
            ]]),
        );
        let mut options = Options::named("t-reasoning-cut-secret");
        options.redactor = redactor;
        options.reasoning_cap = Some(1000);
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let streamed = reasoning_deltas(&parts);
        assert_eq!(
            streamed,
            ["*redacted secret*"],
            "the mask is emitted once the cut secret completes, and the raw fragments never leave"
        );
        assert!(
            !streamed
                .iter()
                .any(|text| text.contains("secret-value") || text.contains("ret-value")),
            "no piece shows the secret, got {streamed:?}"
        );
    }

    // Scenario: les reports du texte et du raisonnement sont indépendants
    #[tokio::test]
    async fn text_and_reasoning_reports_are_independent() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("secret-value")
            .expect("the first secret is declared");
        redactor
            .add_secret("abcdef")
            .expect("the second secret is declared");
        let provider = Arc::new(
            ScriptedProvider::new(vec![Ok(InferenceResponse::new(
                Message::assistant("ok", None, Vec::new()),
                None,
            ))])
            .with_typed_fragments(vec![vec![
                InferenceFragment::Reasoning("sec".to_owned()),
                InferenceFragment::Text("abc".to_owned()),
                InferenceFragment::Reasoning("ret-value".to_owned()),
                InferenceFragment::Text("def".to_owned()),
            ]]),
        );
        let mut options = Options::named("t-reasoning-independent");
        options.redactor = redactor;
        options.reasoning_cap = Some(1000);
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            reasoning_deltas(&parts),
            ["*redacted secret*"],
            "the reasoning masker hides its own secret alone"
        );
        assert_eq!(
            deltas(&parts),
            ["*redacted secret*"],
            "the text masker hides its own secret alone"
        );
    }

    // Scenario: le plafond du raisonnement inclut les réessais
    #[tokio::test(start_paused = true)]
    async fn the_reasoning_ceiling_includes_the_retries() {
        let provider = Arc::new(ReasoningThenFails::new());
        let mut options = Options::named("t-reasoning-retry");
        options.reasoning_cap = Some(4);
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the retry succeeds");
        let streamed = reasoning_deltas(&parts);
        assert_eq!(
            streamed,
            ["abc", "d"],
            "the characters of the failed attempt count against the ceiling"
        );
        let total: usize = streamed.iter().map(|text| text.chars().count()).sum();
        assert!(
            total <= 4,
            "the cumulative characters stay within the ceiling, got {total}"
        );
    }

    // --- statistiques ------------------------------------------------------------------------------------------

    /// One scripted call of `Timed`: the clock advances at the instants scripted for each fragment, then by
    /// `tail_ms`, and the call answers with `reply`.
    struct TimedStep {
        /// (advance in ms, fragment) pairs, emitted in order, each after its advance.
        fragments: Vec<(u64, InferenceFragment)>,
        /// Milliseconds the clock advances after the fragments, before the answer.
        tail_ms: u64,
        /// The answer of the call.
        reply: Reply,
    }

    /// A provider that advances the manual clock at the instants scripted for each call, so the statistics of a turn
    /// get exact durations on a manual clock (`agent-sessions/session#FR-22`).
    struct Timed {
        clock: Arc<ManualClock>,
        script: Mutex<VecDeque<TimedStep>>,
    }

    impl Timed {
        fn new(clock: Arc<ManualClock>, script: Vec<TimedStep>) -> Self {
            Self {
                clock,
                script: Mutex::new(VecDeque::from(script)),
            }
        }

        /// Takes the next scripted call, if the script still holds one.
        fn take(&self) -> Option<TimedStep> {
            self.script
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop_front()
        }

        /// Advances the clock at the instants scripted for the fragments, emits them, then advances by `tail_ms`.
        fn play<F: FnMut(InferenceFragment)>(&self, step: &TimedStep, mut fragments: F) {
            for (at_ms, fragment) in &step.fragments {
                self.clock.advance(Duration::from_millis(*at_ms));
                fragments(fragment.clone());
            }
            self.clock.advance(Duration::from_millis(step.tail_ms));
        }
    }

    impl InferenceProvider for Timed {
        fn complete(&self, _request: InferenceRequest) -> impl Future<Output = Reply> + Send {
            match self.take() {
                Some(step) => {
                    self.clock.advance(Duration::from_millis(step.tail_ms));
                    std::future::ready(step.reply)
                }
                None => std::future::ready(fail(ErrorClass::Permanent, "script exhausted")),
            }
        }

        fn stream_events<F>(
            &self,
            _request: InferenceRequest,
            fragments: F,
        ) -> impl Future<Output = Reply> + Send
        where
            F: FnMut(InferenceFragment) + Send,
        {
            match self.take() {
                Some(step) => {
                    self.play(&step, fragments);
                    std::future::ready(step.reply)
                }
                None => std::future::ready(fail(ErrorClass::Permanent, "script exhausted")),
            }
        }
    }

    /// A native tool that advances the manual clock by `by` when called, to give `tools_ms` an exact duration.
    struct ToolTick {
        name: &'static str,
        clock: Arc<ManualClock>,
        by: Duration,
    }

    impl NativeTool for ToolTick {
        fn name(&self) -> &str {
            self.name
        }

        fn definition(&self) -> Value {
            json!({"name": self.name, "description": "a ticking test tool", "parameters": {"type": "object"}})
        }

        fn call<'call>(
            &'call self,
            _arguments: &'call Value,
            _cancel: &'call CancelHandle,
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
            self.clock.advance(self.by);
            Box::pin(std::future::ready(Ok("tick".to_owned())))
        }
    }

    /// The `TurnStats` of the recorded events, if the turn emitted one.
    fn turn_stats(parts: &Parts) -> Option<EventKind> {
        kinds(parts)
            .into_iter()
            .find(|kind| matches!(kind, EventKind::TurnStats { .. }))
    }

    /// The index of the `TurnStats` of the recorded events, for the order assertions.
    fn turn_stats_at(parts: &Parts) -> Option<usize> {
        kinds(parts)
            .iter()
            .position(|kind| matches!(kind, EventKind::TurnStats { .. }))
    }

    /// Asserts that the recorded events carry exactly one `TurnStats`, immediately before `TurnEnded`.
    fn assert_single_stats_before_turn_ended(parts: &Parts) {
        let events = kinds(parts);
        assert_eq!(
            events
                .iter()
                .filter(|kind| matches!(kind, EventKind::TurnStats { .. }))
                .count(),
            1,
            "exactly one TurnStats is emitted"
        );
        assert_eq!(
            turn_stats_at(parts),
            events
                .iter()
                .rposition(|kind| matches!(kind, EventKind::TurnEnded { .. }))
                .map(|at| at.saturating_sub(1)),
            "the TurnStats is emitted immediately before TurnEnded"
        );
    }

    /// The provider of the measures Scenario: a first attempt whose first text arrives at 100 ms and answers a tool
    /// call with the usage 100/20, then a second attempt without text and the usage 50/10.
    fn measures_provider(clock: Arc<ManualClock>) -> Timed {
        Timed::new(
            clock,
            vec![
                TimedStep {
                    fragments: vec![(100, InferenceFragment::Text("Bonjour".to_owned()))],
                    tail_ms: 100,
                    reply: Ok(InferenceResponse::new(
                        Message::assistant("", None, vec![ToolCall::new("c1", "tick", json!({}))]),
                        Some(ReportedUsage::new(100, 20)),
                    )),
                },
                TimedStep {
                    fragments: Vec::new(),
                    tail_ms: 50,
                    reply: Ok(InferenceResponse::new(
                        Message::assistant("fini", None, Vec::new()),
                        Some(ReportedUsage::new(50, 10)),
                    )),
                },
            ],
        )
    }

    // Scenario: TurnStats porte les mesures du tour
    #[tokio::test]
    async fn turn_stats_carry_the_measures_of_the_turn() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-stats-measures")
        };
        let (mut runner, parts) = assemble(measures_provider(Arc::clone(&clock)), options);
        let tool: Arc<dyn NativeTool> = Arc::new(ToolTick {
            name: "tick",
            clock: Arc::clone(&clock),
            by: Duration::from_millis(50),
        });
        assert!(
            runner.with_native_tool(tool).is_ok(),
            "the ticking tool is registered"
        );
        let hook_clock = Arc::clone(&clock);
        let _hook = runner.with_before_save(Arc::new(move |_state: &mut SessionState| {
            hook_clock.advance(Duration::from_millis(50));
        }));
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_single_stats_before_turn_ended(&parts);
        let Some(EventKind::TurnStats {
            turn,
            elapsed_ms,
            inference_ms,
            tools_ms,
            steps,
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            ttft_ms,
            mean_ttft_ms,
            tokens_per_second_milli,
        }) = turn_stats(&parts)
        else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(turn, TurnId::new(1), "the stats carry the turn");
        assert_eq!(elapsed_ms, 350, "elapsed_ms is the duration of the turn");
        assert_eq!(
            inference_ms, 250,
            "inference_ms sums the two attempts of the main runner"
        );
        assert_eq!(tools_ms, 50, "tools_ms is the wall time of the tool call");
        assert_eq!(steps, 2, "steps counts the two attempts");
        assert_eq!(
            prompt_tokens, 150,
            "prompt_tokens accumulates the TokenUsage events of the turn"
        );
        assert_eq!(
            completion_tokens, 30,
            "completion_tokens accumulates the TokenUsage events of the turn"
        );
        assert_eq!(reasoning_tokens, None, "no reasoning was reported by the server");
        assert_eq!(
            ttft_ms,
            vec![Some(100), None],
            "one entry per attempt, None without a text fragment"
        );
        assert_eq!(
            mean_ttft_ms,
            Some(100),
            "the mean of the present values, rounded down"
        );
        assert_eq!(
            tokens_per_second_milli,
            Some(200_000),
            "20 decoded tokens over the 100 ms that follow the first text fragment of the first attempt"
        );
    }

    // Scenario: le débit de décodage part du premier fragment de raisonnement
    #[tokio::test]
    async fn decode_rate_starts_at_the_first_reasoning_fragment() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-stats-decode-reasoning")
        };
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![TimedStep {
                fragments: vec![
                    (2000, InferenceFragment::Reasoning("penser".to_owned())),
                    (500, InferenceFragment::Text("Bonjour".to_owned())),
                ],
                tail_ms: 500,
                reply: Ok(InferenceResponse::new(
                    Message::assistant("Bonjour", None, Vec::new()),
                    Some(ReportedUsage::new(4000, 100)),
                )),
            }],
        );
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let Some(EventKind::TurnStats {
            tokens_per_second_milli,
            ttft_ms,
            ..
        }) = turn_stats(&parts)
        else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(
            tokens_per_second_milli,
            Some(100_000),
            "100 decoded tokens over the 1000 ms that follow the first reasoning fragment"
        );
        assert_eq!(
            ttft_ms,
            vec![Some(2500)],
            "the time to first text still waits for the first text fragment"
        );
    }

    // Scenario: le débit ignore une tentative sans usage rapporté
    #[tokio::test]
    async fn decode_rate_ignores_an_attempt_without_reported_usage() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-stats-decode-no-usage")
        };
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![TimedStep {
                fragments: vec![(100, InferenceFragment::Text("Bonjour".to_owned()))],
                tail_ms: 1000,
                reply: say("Bonjour"),
            }],
        );
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let Some(EventKind::TurnStats {
            tokens_per_second_milli,
            ..
        }) = turn_stats(&parts)
        else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(
            tokens_per_second_milli, None,
            "an attempt whose usage was not reported is not retained for the rate"
        );
    }

    // Scenario: le débit ignore une réponse arrivée d'un bloc
    #[tokio::test]
    async fn decode_rate_ignores_a_response_that_arrived_in_one_block() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-stats-decode-block")
        };
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![TimedStep {
                fragments: vec![(1000, InferenceFragment::Text("Bonjour".to_owned()))],
                tail_ms: 49,
                reply: Ok(InferenceResponse::new(
                    Message::assistant("Bonjour", None, Vec::new()),
                    Some(ReportedUsage::new(100, 40)),
                )),
            }],
        );
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let Some(EventKind::TurnStats {
            tokens_per_second_milli,
            ..
        }) = turn_stats(&parts)
        else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(
            tokens_per_second_milli, None,
            "a decode window below 50 ms means the provider did not really stream"
        );
    }

    // Scenario: TurnStats est aussi émis sur annulation
    #[tokio::test(start_paused = true)]
    async fn turn_stats_is_emitted_on_cancellation() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            fail(ErrorClass::Transient, "x"),
            fail(ErrorClass::Transient, "x"),
        ]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-stats-cancel"));
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let (output, ()) = tokio::join!(runner.run_turn("hello", &cancel), async move {
            tokio::time::sleep(Duration::from_millis(500)).await;
            trigger.cancel();
        });
        let output = output.expect("a cancelled turn is not an error");
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the turn is cancelled during the backoff"
        );
        assert_single_stats_before_turn_ended(&parts);
    }

    // Scenario: TurnStats est aussi émis sur erreur permanente
    #[tokio::test]
    async fn turn_stats_is_emitted_on_permanent_error() {
        let provider = Arc::new(ScriptedProvider::new(vec![fail(
            ErrorClass::Permanent,
            "bad request details",
        )]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-stats-permanent"));
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "a permanent error fails the turn"
        );
        assert_single_stats_before_turn_ended(&parts);
    }

    // Scenario: TurnStats omet le débit sans durée de décodage
    #[tokio::test]
    async fn turn_stats_omits_the_rate_without_decode_duration() {
        let reported = Ok(InferenceResponse::new(
            Message::assistant("done", None, Vec::new()),
            Some(ReportedUsage::new(10, 50)),
        ));
        let provider = Arc::new(ScriptedProvider::new(vec![reported]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-stats-zero-rate"));
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let Some(EventKind::TurnStats {
            inference_ms,
            completion_tokens,
            tokens_per_second_milli,
            ..
        }) = turn_stats(&parts)
        else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(completion_tokens, 50, "the completion tokens are reported");
        assert_eq!(
            inference_ms, 0,
            "the manual clock never advanced during the attempt"
        );
        assert_eq!(tokens_per_second_milli, None, "no rate without a decode window");
    }

    // Must: steps et inference_ms comprennent les réessais du runner principal, et la moyenne de ttft_ms
    // s'arrondit au inférieur
    #[tokio::test(start_paused = true)]
    async fn turn_stats_counts_the_retries() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-stats-retry")
        };
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![
                TimedStep {
                    fragments: vec![(100, InferenceFragment::Text("x".to_owned()))],
                    tail_ms: 0,
                    reply: fail(ErrorClass::Transient, "upstream exploded"),
                },
                TimedStep {
                    fragments: vec![(101, InferenceFragment::Text("ok".to_owned()))],
                    tail_ms: 0,
                    reply: say("ok"),
                },
            ],
        );
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the retry succeeds");
        let Some(EventKind::TurnStats {
            steps,
            inference_ms,
            ttft_ms,
            mean_ttft_ms,
            ..
        }) = turn_stats(&parts)
        else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(steps, 2, "the retry counts as an attempt of the main runner");
        assert_eq!(inference_ms, 201, "both attempts are summed, retries included");
        assert_eq!(
            ttft_ms,
            vec![Some(100), Some(101)],
            "one entry per attempt, measured from its start"
        );
        assert_eq!(
            mean_ttft_ms,
            Some(100),
            "the mean of 100 and 101 rounds down to 100"
        );
    }

    // Must: reasoning_tokens ne cumule que les valeurs réellement rapportées par le serveur
    #[tokio::test]
    async fn turn_stats_accumulates_the_reported_reasoning_tokens() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-stats-reasoning")
        };
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![
                TimedStep {
                    fragments: Vec::new(),
                    tail_ms: 10,
                    reply: Ok(InferenceResponse::new(
                        Message::assistant("", None, vec![ToolCall::new("c1", "tick", json!({}))]),
                        Some(ReportedUsage::new(10, 5).with_reasoning(3)),
                    )),
                },
                TimedStep {
                    fragments: Vec::new(),
                    tail_ms: 10,
                    reply: Ok(InferenceResponse::new(
                        Message::assistant("fini", None, Vec::new()),
                        Some(ReportedUsage::new(20, 7).with_reasoning(4)),
                    )),
                },
            ],
        );
        let (mut runner, parts) = assemble(provider, options);
        let tool: Arc<dyn NativeTool> = Arc::new(ToolTick {
            name: "tick",
            clock: Arc::clone(&clock),
            by: Duration::from_millis(1),
        });
        assert!(
            runner.with_native_tool(tool).is_ok(),
            "the ticking tool is registered"
        );
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let Some(EventKind::TurnStats { reasoning_tokens, .. }) = turn_stats(&parts) else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(
            reasoning_tokens,
            Some(7),
            "only the reported reasoning values are accumulated"
        );
    }

    // Scenario: le résumeur de compaction est exclu des statistiques
    #[tokio::test]
    async fn the_compaction_summarizer_is_excluded_from_the_statistics() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            summarizer_delay: Duration::from_millis(500),
            ..Options::named("t-stats-summarizer")
        };
        let summaries = Arc::clone(&options.summarizer_calls);
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![
                TimedStep {
                    fragments: Vec::new(),
                    tail_ms: 100,
                    reply: fail(ErrorClass::ContextOverflow, "too long"),
                },
                TimedStep {
                    fragments: Vec::new(),
                    tail_ms: 200,
                    reply: say("ok"),
                },
            ],
        );
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn is valid after the compaction"
        );
        assert_eq!(
            summaries.load(Ordering::SeqCst),
            1,
            "the compaction did call the summarizer"
        );
        let Some(EventKind::TurnStats {
            steps,
            inference_ms,
            elapsed_ms,
            ..
        }) = turn_stats(&parts)
        else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(
            steps, 2,
            "only the attempts of the main runner count: the overflowed one and the retry, not the summarizer"
        );
        assert_eq!(
            inference_ms, 300,
            "the 500 ms of the summarizer are excluded from inference_ms"
        );
        assert_eq!(
            elapsed_ms, 800,
            "elapsed_ms still carries the whole turn, compaction included"
        );
    }

    // Must: ttft_ms mesure le premier fragment Text brut, même quand le masquage le retient
    #[tokio::test]
    async fn ttft_counts_the_first_text_fragment_even_when_the_masking_holds_it() {
        let mut redactor = Redactor::new();
        redactor.add_secret("abcdef").expect("the secret is declared");
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            redactor,
            ..Options::named("t-stats-ttft-held")
        };
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![TimedStep {
                fragments: vec![
                    (30, InferenceFragment::Text("abc".to_owned())),
                    (10, InferenceFragment::Text("def".to_owned())),
                ],
                tail_ms: 0,
                reply: say("abcdef"),
            }],
        );
        let (mut runner, parts) = assemble(provider, options);
        let output = run(&mut runner, "hello").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let Some(EventKind::TurnStats {
            ttft_ms,
            mean_ttft_ms,
            ..
        }) = turn_stats(&parts)
        else {
            panic!("the turn emits its TurnStats");
        };
        assert_eq!(
            ttft_ms,
            vec![Some(30)],
            "the held fragment still starts the time to first token"
        );
        assert_eq!(mean_ttft_ms, Some(30), "the mean carries the present value");
    }

    // Task #18: TurnStats est émis sur perte de bail, entre TurnLeaseLost et TurnEnded
    #[tokio::test]
    async fn turn_stats_is_emitted_when_the_lease_is_lost() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let signal = gate.signal();
        let lock: Arc<dyn TurnLock> = gate;
        let called = Arc::new(Notify::new());
        let hanging = Hanging {
            called: Arc::clone(&called),
        };
        let options = Options {
            turn_lock: Some(lock),
            ..Options::named("t-stats-lease-lost")
        };
        let (mut runner, parts) = assemble(hanging, options);
        let trigger = signal;
        let cancel = CancelHandle::new();
        let (output, ()) = tokio::join!(runner.run_turn("hello", &cancel), async move {
            called.notified().await;
            trigger.cancel();
        });
        let output = output.expect("a lease loss is not an error of the function");
        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the lost lease cancels the turn"
        );
        let stats_at = turn_stats_at(&parts);
        assert!(stats_at.is_some(), "TurnStats is emitted on a lost lease");
        assert!(
            lease_lost_at(&parts) < stats_at.expect("checked above"),
            "TurnStats follows TurnLeaseLost"
        );
        assert_eq!(
            stats_at,
            Some(turn_ended_at(&parts).saturating_sub(1)),
            "TurnStats is immediately before TurnEnded"
        );
    }

    // --- durée du raisonnement ------------------------------------------------------------------------------------

    /// The reasoning of the first assistant message of the history, when the history holds one.
    fn first_reasoning(
        runner: &TurnRunner<impl InferenceProvider, Strategy, Arc<InMemoryStore>>,
    ) -> Reasoning {
        runner
            .state()
            .history()
            .messages()
            .iter()
            .find_map(|message| match message {
                Message::Assistant { reasoning, .. } => reasoning.clone(),
                Message::System { .. }
                | Message::User { .. }
                | Message::ToolResult { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .expect("the history must hold the reasoning of the answer")
    }

    // Scenario: le temps de réflexion est mesuré
    #[tokio::test]
    async fn the_reflection_time_is_measured() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-reasoning-duration")
        };
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![TimedStep {
                fragments: vec![
                    (0, InferenceFragment::Reasoning("penser".to_owned())),
                    (2000, InferenceFragment::Reasoning("longtemps".to_owned())),
                    (0, InferenceFragment::Text("Bonjour".to_owned())),
                ],
                tail_ms: 0,
                reply: Ok(InferenceResponse::new(
                    Message::assistant(
                        "Bonjour",
                        Some(Reasoning::new("m1", "penser longtemps")),
                        Vec::new(),
                    ),
                    None,
                )),
            }],
        );
        let (mut runner, _parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            first_reasoning(&runner).duration_ms(),
            Some(2000),
            "the persisted reasoning must last the 2000 ms between its first fragment and the first text"
        );
    }

    // Must (src/runtime/turn.sdd, 0.12.0) : chaque réponse dont un raisonnement a été reçu en flux le porte,
    // une réponse écartée comprise
    #[tokio::test]
    async fn the_reasoning_duration_of_a_discarded_response_is_kept() {
        let clock = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let options = Options {
            clock: Arc::clone(&clock),
            ..Options::named("t-reasoning-duration-discarded")
        };
        let provider = Timed::new(
            Arc::clone(&clock),
            vec![
                TimedStep {
                    fragments: vec![(0, InferenceFragment::Reasoning("penser".to_owned()))],
                    tail_ms: 500,
                    reply: Ok(InferenceResponse::new(
                        Message::assistant("", Some(Reasoning::new("m1", "penser")), Vec::new()),
                        None,
                    )),
                },
                TimedStep {
                    fragments: Vec::new(),
                    tail_ms: 0,
                    reply: Ok(InferenceResponse::new(
                        Message::assistant("fait", None, Vec::new()),
                        None,
                    )),
                },
            ],
        );
        let (mut runner, _parts) = assemble(provider, options);
        let output = run(&mut runner, "salut").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the retried turn is valid");
        let Some(Message::Discarded {
            reasoning: Some(thought),
            ..
        }) = runner
            .state()
            .history()
            .messages()
            .iter()
            .find(|message| matches!(message, Message::Discarded { .. }))
        else {
            panic!("the history must hold the discarded response");
        };
        assert_eq!(
            thought.duration_ms(),
            Some(500),
            "the discarded reasoning must carry the time from its first fragment to the end of the response"
        );
    }

    /// A history that holds a tool call whose result never arrived, as a session restored after a brutal stop may:
    /// the user message received during a turn is then refused, and `drive` errors after `TurnStarted`.
    fn state_with_a_pending_call(session: &'static str) -> SessionState {
        let mut state = new_state(session);
        state.push_message(
            Message::assistant("", None, vec![ToolCall::new("c1", "tick", json!({}))]),
            Timestamp::from_millis(0),
        );
        state
    }

    // Scenario: TurnStats et TurnEnded sur une erreur du drive
    #[tokio::test]
    async fn turn_stats_and_turn_end_when_the_drive_errors() {
        let options = Options {
            state: Some(state_with_a_pending_call("t-drive-error")),
            ..Options::named("t-drive-error")
        };
        let provider = Arc::new(ScriptedProvider::new(vec![say("never reached")]));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        runner.inbox().send("while you work");
        let error = runner
            .run_turn("hello", &parts.root)
            .await
            .expect_err("the refused inbox message is an error of the function");
        assert!(
            matches!(error, SessionError::PendingToolCall),
            "the error of the drive is the one returned: {error:?}"
        );
        assert_eq!(provider.requests().len(), 0, "the model is never called");
        assert_single_stats_before_turn_ended(&parts);
        let events = kinds(&parts);
        assert_eq!(
            events.first(),
            Some(&EventKind::TurnStarted { turn: TurnId::new(1) }),
            "the turn starts with TurnStarted"
        );
        assert_eq!(
            events.last(),
            Some(&EventKind::TurnEnded {
                turn: TurnId::new(1),
                outcome: Outcome::Failed,
                response: String::new()
            }),
            "the turn ends as a failure with an empty response"
        );
        let stored = parts
            .store
            .load(&SessionId::new("t-drive-error").expect("a session identifier"))
            .await
            .expect("the store loads");
        assert!(stored.is_none(), "nothing is saved");
        assert!(runner.state().signals().is_empty(), "no signal is recorded");
    }

    // The error path reaches none of the lease-signal reading points of the Must (before a request, during the
    // inference, during a script, just before the save): the decision prescribes the finalization as it is, with no
    // `TurnLeaseLost` and no conversion to a cancellation.
    #[tokio::test]
    async fn the_drive_error_is_finalized_whatever_the_lease_signal() {
        let gate = Arc::new(TestGate::new(shared_state()));
        gate.signal().cancel();
        let lock: Arc<dyn TurnLock> = gate;
        let options = Options {
            state: Some(state_with_a_pending_call("t-drive-error-lease")),
            turn_lock: Some(lock),
            ..Options::named("t-drive-error-lease")
        };
        let (mut runner, parts) = assemble(ScriptedProvider::new(vec![say("never reached")]), options);
        runner.inbox().send("while you work");
        let error = runner
            .run_turn("hello", &parts.root)
            .await
            .expect_err("the refused inbox message is an error of the function");
        assert!(
            matches!(error, SessionError::PendingToolCall),
            "the error of the drive is the one returned: {error:?}"
        );
        assert_single_stats_before_turn_ended(&parts);
        assert!(
            !kinds(&parts)
                .iter()
                .any(|kind| matches!(kind, EventKind::TurnLeaseLost { .. })),
            "the error path does not read the lease signal"
        );
        assert!(runner.state().signals().is_empty(), "no signal is recorded");
    }

    // Scenario: le pad s'exécute sans modèle
    #[tokio::test]
    async fn the_pad_runs_without_the_model() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("s3cr3t-value")
            .expect("a secret can be declared");
        // The provider counts its requests: its script is empty, so any call would be a permanent error and would
        // show up in `requests`.
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let (mut runner, parts) = assemble(
            Arc::clone(&provider),
            Options {
                redactor,
                ..Options::named("t-pad-outside")
            },
        );
        let before = roles(&runner);
        let (first, first_failed) = runner
            .run_pad("let x = 2; x + 1", &CancelHandle::new())
            .await
            .expect("the pad runs");
        assert!(!first_failed, "the script did not fail: {first}");
        assert!(
            first.contains('3'),
            "the text carries the value the model would receive: {first}"
        );
        let (second, second_failed) = runner
            .run_pad("x", &CancelHandle::new())
            .await
            .expect("the pad runs");
        assert!(!second_failed, "the second script did not fail: {second}");
        assert!(
            second.contains('2'),
            "the pad keeps the variable between the two calls: {second}"
        );
        assert!(
            provider.requests().is_empty(),
            "no request was made to the provider"
        );
        assert_eq!(roles(&runner), before, "the history is unchanged");
        let (secret, secret_failed) = runner
            .run_pad(r#"print("s3cr3t-value"); 1"#, &CancelHandle::new())
            .await
            .expect("the pad runs");
        assert!(!secret_failed, "the script did not fail: {secret}");
        assert!(
            !secret.contains("s3cr3t-value"),
            "the secret never reaches the text: {secret}"
        );
        assert!(
            secret.contains("*redacted secret*"),
            "the text is masked as the model would receive it: {secret}"
        );
        assert_eq!(
            script_records(&parts).len(),
            3,
            "one Script event per run outside a turn"
        );
        let saved = saved_state(&parts, "t-pad-outside").await;
        assert_eq!(
            saved.variables().get("x"),
            Some(&TaggedValue::Int(2)),
            "the saved state carries the variable"
        );
    }

    // Scenario: le pad hors tour respecte la porte de tour
    #[tokio::test]
    async fn the_pad_outside_a_turn_respects_the_turn_gate() {
        let called = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let gated = Gated {
            called: Arc::clone(&called),
            release: Arc::clone(&release),
        };
        let (mut first, _first_parts) = assemble(gated, Options::named("t-pad-gate"));
        let task = tokio::spawn(async move {
            let output = first.run_turn("first", &CancelHandle::new()).await;
            (first, output)
        });
        called.notified().await;
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let (mut second, second_parts) = assemble(Arc::clone(&provider), Options::named("t-pad-gate"));
        let refused = second.run_pad("1", &CancelHandle::new()).await;
        assert!(
            matches!(refused, Err(SessionError::TurnActive(_))),
            "the pad is refused while a turn is active, got {refused:?}"
        );
        assert!(
            second.state().history().messages().is_empty(),
            "the refused pad changed the history"
        );
        assert!(
            second.state().variables().is_empty(),
            "the refused pad ran no script"
        );
        assert!(
            kinds(&second_parts).is_empty(),
            "the refused pad emitted no event"
        );
        assert!(provider.requests().is_empty(), "the refused pad made no request");
        release.notify_one();
        let (_finished, output) = task.await.expect("the first turn task");
        assert_eq!(
            output.expect("the first turn").outcome(),
            Outcome::Valid,
            "the first turn completes"
        );
        let after = second.run_pad("1", &CancelHandle::new()).await;
        assert!(
            after.is_ok(),
            "the pad runs once the turn released the gate, got {after:?}"
        );
    }

    // Scenario: run_pad sans bail ne sauvegarde rien
    #[tokio::test]
    async fn a_run_pad_that_loses_its_lease_saves_nothing() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let signal = gate.signal();
        let lock: Arc<dyn TurnLock> = gate;
        let losing = signal;
        let options = Options {
            engine: engine_with(move |engine| {
                let _lose = engine.register_fn("lose", move || losing.cancel());
            }),
            turn_lock: Some(lock),
            ..Options::named("t-pad-lease")
        };
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        let error = runner
            .run_pad("lose(); 1", &CancelHandle::new())
            .await
            .expect_err("the lost lease is an error of the call");
        assert!(
            matches!(&error, SessionError::TurnLock(reason) if reason == "turn lease lost"),
            "the call renders the fixed lease-loss error: {error:?}"
        );
        assert_eq!(
            kinds(&parts)
                .iter()
                .filter(|kind| matches!(kind, EventKind::TurnLeaseLost { .. }))
                .count(),
            1,
            "TurnLeaseLost is emitted once"
        );
        assert!(
            parts
                .store
                .load(runner.state().id())
                .await
                .expect("the store loads")
                .is_none(),
            "the storage received no save for this run"
        );
    }

    // Scenario: les éditions de session d'un run_pad sont appliquées
    #[tokio::test]
    async fn the_session_edits_of_a_run_pad_are_applied() {
        let edits = Arc::new(SessionEdits::new());
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options_with_edits("t-pad-edits", &edits));
        let _wired = runner.with_session_edits(Arc::clone(&edits));
        let (text, failed) = runner
            .run_pad(
                r#"ask_title("  Migration\nloki "); ask_flag("wrong answer"); 1"#,
                &CancelHandle::new(),
            )
            .await
            .expect("the pad runs");
        assert!(!failed, "the script did not fail: {text}");
        assert!(edits.take().is_empty(), "the cell was emptied by the run");
        assert_eq!(
            title_events(&parts),
            vec!["Migration loki".to_owned()],
            "one TitleChanged event carries the normalized title"
        );
        assert_eq!(
            review_events(&parts),
            vec!["wrong answer".to_owned()],
            "one ReviewRequested event carries the reason as stored"
        );
        let saved = saved_state(&parts, "t-pad-edits").await;
        assert_eq!(
            saved.title(),
            Some("Migration loki"),
            "the saved state holds the title"
        );
        assert!(
            saved
                .labels()
                .iter()
                .any(|label| label.text() == "review-requested: wrong answer"),
            "the saved state holds the review request"
        );
    }

    // Scenario: la définition du pad est celle du modèle
    #[tokio::test]
    async fn the_pad_definition_is_the_one_the_model_receives() {
        let provider = Arc::new(ScriptedProvider::new(vec![say("done")]));
        let options = Options {
            context: SegmentContext::new(
                "system prompt",
                vec![rhai_pad_definition()],
                ModelSnapshot::new("model", ReplayMode::None),
            ),
            ..Options::named("t-pad-definition")
        };
        let (mut runner, _parts) = assemble(Arc::clone(&provider), options);
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let request = provider
            .requests()
            .into_iter()
            .next()
            .expect("the turn made one request");
        let sent = request
            .tools()
            .iter()
            .find(|tool| tool["name"] == RHAI_PAD_TOOL)
            .expect("the request carries the definition of rhai_pad");
        assert_eq!(
            sent,
            &TurnRunner::<ScriptedProvider, Strategy, Arc<InMemoryStore>>::pad_definition(),
            "the pad definition is the one the model receives"
        );
    }

    // Scenario: les outils hors tour sont ceux du modèle
    //
    // Task (turn.sdd 0.13.0): `offered_tools` and `instructions` read the context of the current segment, the one
    // `build_request` sends, so they cannot diverge from what the model receives.
    #[tokio::test]
    async fn the_out_of_turn_tools_are_the_ones_of_the_model() {
        let skill: Arc<dyn NativeTool> = Native::fixed("skill", "guide");
        let context = SegmentContext::new(
            "instructions of the agent",
            vec![rhai_pad_definition(), skill.definition()],
            ModelSnapshot::new("model", ReplayMode::None),
        );
        let provider = Arc::new(ScriptedProvider::new(vec![say("done")]));
        let (mut runner, _parts) = assemble(
            Arc::clone(&provider),
            Options {
                context,
                ..Options::named("t-offered-tools")
            },
        );
        assert!(
            runner.with_native_tool(Arc::clone(&skill)).is_ok(),
            "the skill tool is registered"
        );
        let offered = runner.offered_tools();
        let instructions = runner.instructions().await;
        assert_eq!(offered.len(), 2, "rhai_pad then the native tool: {offered:?}");
        assert_eq!(
            offered.first().and_then(|tool| tool.get("name")),
            Some(&json!("rhai_pad")),
            "rhai_pad comes first: {offered:?}"
        );
        assert_eq!(
            offered.get(1).and_then(|tool| tool.get("name")),
            Some(&json!("skill")),
            "the native tool follows: {offered:?}"
        );
        assert_eq!(
            offered.get(1),
            Some(&skill.definition()),
            "the schema is the one of the tool"
        );
        assert_eq!(instructions, "instructions of the agent", "the system text");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        let request = provider
            .requests()
            .into_iter()
            .next()
            .expect("the turn made one request");
        assert_eq!(
            request.tools(),
            offered.as_slice(),
            "the tools are the ones the model received, in the same order and form"
        );
        assert_eq!(
            request.system_prompt(),
            instructions,
            "the system text is the one the model received"
        );
    }

    // Scenario: lire une skill hors tour
    //
    // Task (turn.sdd 0.13.0): `run_tool` runs a registered tool as a call of the model — same bounds, same masking,
    // same events — without any request, under the turn gate and the save rules of `run_pad`.
    #[tokio::test]
    async fn reading_a_skill_outside_a_turn_makes_no_request() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("s3cr3t-value")
            .expect("a secret can be declared");
        // The provider counts its requests: its script is empty, so any call would be a permanent error and would
        // show up in `requests`.
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let skill: Arc<dyn NativeTool> = Native::fixed("skill", "the guide says s3cr3t-value");
        let context = SegmentContext::new(
            "instructions of the agent",
            vec![rhai_pad_definition(), skill.definition()],
            ModelSnapshot::new("model", ReplayMode::None),
        );
        let (mut runner, parts) = assemble(
            Arc::clone(&provider),
            Options {
                redactor,
                context,
                ..Options::named("t-skill-outside")
            },
        );
        assert!(
            runner.with_native_tool(Arc::clone(&skill)).is_ok(),
            "the skill tool is registered"
        );
        let before = roles(&runner);
        let (text, failed) = runner
            .run_tool("skill", &json!({"name": "guide"}), &CancelHandle::new())
            .await
            .expect("the tool runs");
        assert!(!failed, "the tool did not fail: {text}");
        assert!(
            text.contains("the guide says"),
            "the text carries the content of the skill: {text}"
        );
        assert!(
            !text.contains("s3cr3t-value"),
            "the secret never reaches the text: {text}"
        );
        assert!(
            text.contains("*redacted secret*"),
            "the text is masked as the model would receive it: {text}"
        );
        assert!(
            provider.requests().is_empty(),
            "no request was made to the provider"
        );
        assert_eq!(roles(&runner), before, "the history is unchanged");
        // The native tool follows the save rules of `run_pad`: the state is saved after the call.
        let _saved = saved_state(&parts, "t-skill-outside").await;
    }

    // Scenario: un outil inconnu n'exécute rien
    //
    // Task (turn.sdd 0.13.0): a name `offered_tools` does not render gives the fixed message, marked as failed, and
    // runs nothing: no event, no save, and the state untouched.
    #[tokio::test]
    async fn an_unknown_tool_runs_nothing() {
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let skill: Arc<dyn NativeTool> = Native::echo("skill");
        let context = SegmentContext::new(
            "instructions of the agent",
            vec![rhai_pad_definition(), skill.definition()],
            ModelSnapshot::new("model", ReplayMode::None),
        );
        let (mut runner, parts) = assemble(
            Arc::clone(&provider),
            Options {
                context,
                ..Options::named("t-unknown-tool")
            },
        );
        assert!(
            runner.with_native_tool(Arc::clone(&skill)).is_ok(),
            "the skill tool is registered"
        );
        let before = roles(&runner);
        let (text, failed) = runner
            .run_tool("shell", &json!({}), &CancelHandle::new())
            .await
            .expect("the refusal is a value of the call");
        assert!(failed, "the refusal is marked as failed");
        assert_eq!(
            text, "unknown tool `shell`",
            "the return is the fixed message that names the tool, as in the loop"
        );
        assert_eq!(roles(&runner), before, "the state is unchanged");
        assert!(kinds(&parts).is_empty(), "no event was emitted");
        assert!(
            provider.requests().is_empty(),
            "no request was made to the provider"
        );
        assert!(
            parts
                .store
                .load(runner.state().id())
                .await
                .expect("the store loads")
                .is_none(),
            "nothing was saved"
        );
    }

    /// A native tool that loses the lease of the run while it is called, as a script of `run_pad` does with the
    /// `lose` function (`turn.sdd`, 0.13.0).
    struct LeaseLosing {
        name: &'static str,
        lost: CancelHandle,
    }

    impl NativeTool for LeaseLosing {
        fn name(&self) -> &str {
            self.name
        }

        fn definition(&self) -> Value {
            json!({"name": self.name, "description": "a test tool", "parameters": {"type": "object"}})
        }

        fn call<'call>(
            &'call self,
            _arguments: &'call Value,
            _cancel: &'call CancelHandle,
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
            self.lost.cancel();
            Box::pin(std::future::ready(Ok("done".to_owned())))
        }
    }

    // Scenario: run_tool respecte la porte de tour et le bail
    //
    // Task (turn.sdd 0.13.0): `run_tool` runs under the turn gate of the session: while a turn is active for the
    // session, the call is refused with `SessionError::TurnActive` and runs nothing.
    #[tokio::test]
    async fn a_run_tool_during_an_active_turn_is_refused() {
        let called = Arc::new(Notify::new());
        let release = Arc::new(Notify::new());
        let gated = Gated {
            called: Arc::clone(&called),
            release: Arc::clone(&release),
        };
        let skill: Arc<dyn NativeTool> = Native::fixed("skill", "the guide");
        let context = SegmentContext::new(
            "system prompt",
            vec![rhai_pad_definition(), skill.definition()],
            ModelSnapshot::new("model", ReplayMode::None),
        );
        let (mut first, _first_parts) = assemble(gated, Options::named("t-tool-gate"));
        let task = tokio::spawn(async move {
            let output = first.run_turn("first", &CancelHandle::new()).await;
            (first, output)
        });
        called.notified().await;
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let (mut second, second_parts) = assemble(
            Arc::clone(&provider),
            Options {
                context,
                ..Options::named("t-tool-gate")
            },
        );
        assert!(
            second.with_native_tool(Arc::clone(&skill)).is_ok(),
            "the tool is registered"
        );
        let refused = second
            .run_tool("skill", &json!({"name": "guide"}), &CancelHandle::new())
            .await;
        assert!(
            matches!(refused, Err(SessionError::TurnActive(_))),
            "the tool is refused while a turn is active, got {refused:?}"
        );
        assert!(
            second.state().history().messages().is_empty(),
            "the refused call changed the history"
        );
        assert!(
            kinds(&second_parts).is_empty(),
            "the refused call emitted no event"
        );
        assert!(provider.requests().is_empty(), "the refused call made no request");
        release.notify_one();
        let (_finished, output) = task.await.expect("the first turn task");
        assert_eq!(
            output.expect("the first turn").outcome(),
            Outcome::Valid,
            "the first turn completes"
        );
        let after = second
            .run_tool("skill", &json!({"name": "guide"}), &CancelHandle::new())
            .await;
        assert!(
            after.is_ok(),
            "the call runs once the turn released the gate, got {after:?}"
        );
    }

    // Scenario: run_tool respecte la porte de tour et le bail
    //
    // Task (turn.sdd 0.13.0): a lease lost during the call of a native tool follows the rules of `run_pad`: the
    // call renders `SessionError::TurnLock`, `TurnLeaseLost` is emitted once and nothing is saved.
    #[tokio::test]
    async fn a_run_tool_that_loses_its_lease_saves_nothing() {
        let gate = Arc::new(TestGate::new(shared_state()));
        let signal = gate.signal();
        let lock: Arc<dyn TurnLock> = gate;
        let losing = signal;
        let tool: Arc<dyn NativeTool> = Arc::new(LeaseLosing {
            name: "skill",
            lost: losing,
        });
        let context = SegmentContext::new(
            "system prompt",
            vec![rhai_pad_definition(), tool.definition()],
            ModelSnapshot::new("model", ReplayMode::None),
        );
        let options = Options {
            context,
            turn_lock: Some(lock),
            ..Options::named("t-tool-lease")
        };
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let (mut runner, parts) = assemble(Arc::clone(&provider), options);
        assert!(
            runner.with_native_tool(Arc::clone(&tool)).is_ok(),
            "the tool is registered"
        );
        let error = runner
            .run_tool("skill", &json!({"text": "x"}), &CancelHandle::new())
            .await
            .expect_err("the lost lease is an error of the call");
        assert!(
            matches!(&error, SessionError::TurnLock(reason) if reason == "turn lease lost"),
            "the call renders the fixed lease-loss error: {error:?}"
        );
        assert_eq!(
            kinds(&parts)
                .iter()
                .filter(|kind| matches!(kind, EventKind::TurnLeaseLost { .. }))
                .count(),
            1,
            "TurnLeaseLost is emitted once"
        );
        assert!(
            parts
                .store
                .load(runner.state().id())
                .await
                .expect("the store loads")
                .is_none(),
            "the storage received no save for this run"
        );
    }

    // Must (turn.sdd 0.13.0, précision) : `rhai_pad` est toujours offert à `run_tool`, comme à la boucle ; un
    // appel annulé rend `(texte, false)`.
    //
    // Task (turn.sdd 0.13.0): a call cancelled during the run gives back the cancelled text, not marked as failed,
    // as a cancelled script is no failure of the pad in `run_pad`.
    #[tokio::test]
    async fn a_cancelled_run_tool_call_is_not_a_failure() {
        let slow: Arc<dyn NativeTool> = Native::waiting("slow");
        let context = SegmentContext::new(
            "system prompt",
            vec![rhai_pad_definition(), slow.definition()],
            ModelSnapshot::new("model", ReplayMode::None),
        );
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let (mut runner, _parts) = assemble(
            Arc::clone(&provider),
            Options {
                context,
                ..Options::named("t-cancel-tool")
            },
        );
        assert!(
            runner.with_native_tool(Arc::clone(&slow)).is_ok(),
            "the native tool is registered"
        );
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let arguments = json!({});
        let (result, ()) = tokio::join!(runner.run_tool("slow", &arguments, &cancel), async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            trigger.cancel();
        });
        let (text, failed) = result.expect("a cancelled call is not an error");
        assert!(!failed, "a cancelled call is not a failure: {text}");
        assert_eq!(
            text, "tool call cancelled",
            "the text says the call was cancelled, as the loop records it"
        );
    }

    // Must (turn.sdd 0.13.0, précision) : `rhai_pad` est toujours offert à `run_tool`, comme à la boucle.
    //
    // Task (turn.sdd 0.13.0): `rhai_pad` without the `script` argument is a recorded failure: the fixed message
    // that says the script is missing, marked as failed, and nothing runs.
    #[tokio::test]
    async fn a_run_tool_rhai_pad_without_a_script_fails() {
        let provider = Arc::new(ScriptedProvider::new(Vec::new()));
        let (mut runner, parts) = assemble(Arc::clone(&provider), Options::named("t-no-script"));
        let before = roles(&runner);
        let (text, failed) = runner
            .run_tool(RHAI_PAD_TOOL, &json!({}), &CancelHandle::new())
            .await
            .expect("the missing script is a value of the call");
        assert!(failed, "the call is marked as failed");
        assert_eq!(
            text,
            super::MISSING_SCRIPT,
            "the text is the fixed message of the loop"
        );
        assert_eq!(roles(&runner), before, "the state is unchanged");
        assert!(kinds(&parts).is_empty(), "no event was emitted");
        assert!(
            parts
                .store
                .load(runner.state().id())
                .await
                .expect("the store loads")
                .is_none(),
            "nothing was saved"
        );
        assert!(
            provider.requests().is_empty(),
            "no request was made to the provider"
        );
    }
}
