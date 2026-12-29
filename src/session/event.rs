//! Observable events of the library and the channel through which the host receives them (`agent-sessions#FR-3`,
//! `agent-sessions/session#FR-6`).

use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

use super::{McpRecord, Outcome, RunId, ScriptRecord, SessionId, TurnId};
use crate::clock::Timestamp;

/// What happened, as reported to the host. Carries names, identifiers, counters and masked records only, never a
/// secret or the body of a Memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum EventKind {
    /// Tokens used by an inference call.
    TokenUsage {
        /// Tokens of the prompt.
        prompt: u64,
        /// Tokens of the completion.
        completion: u64,
    },
    /// The todo list changed.
    TodoChanged,
    /// A Memory changed. Only its level and identifier are reported, never its body.
    MemoryChanged {
        /// Level of the Memory: user, shared or session.
        level: String,
        /// Identifier of the Memory within its level.
        id: String,
    },
    /// A script ran.
    Script(ScriptRecord),
    /// An MCP call was made.
    McpCall(McpRecord),
    /// A call of the `skill` tool. Carries the form of the call, its arguments and its outcome: the rendered text of a
    /// `list` or a `search`, nothing for a `load`, or the text of an error. Every text is masked and bounded, as the
    /// texts of a [`ScriptRecord`].
    SkillCall {
        /// Form of the call: `list`, `search` or `load`.
        form: String,
        /// Text of the query of a `search` form.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        query: Option<String>,
        /// Name of the skill of a `load` form.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// Name of the annex document of a `load` form.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        document: Option<String>,
        /// Rendered text of a `list` or a `search` call. Absent for a `load` and for a failed call.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<String>,
        /// Text of the error of a failed call.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
    /// A reconnection to an MCP server is attempted after a loss of the connection. One event per attempt. Carries the role
    /// of the server, never an argument nor a secret.
    McpReconnect {
        /// Role of the MCP server in the agent definition.
        role: String,
        /// Number of the attempt, starting at 1.
        attempt: u32,
        /// Delay before the attempt, in milliseconds.
        delay_ms: u64,
    },
    /// A configuration agent opened an inspection target. Carries the nature of the target and its name, never a content
    /// of the session nor a value.
    TargetOpened {
        /// Nature of the target: `definition`, `session` or `mcp`.
        kind: String,
        /// Name of the target: the agent with its context for a definition, the identifier for a session.
        name: String,
    },
    /// A turn exceeded its configured delay. The turn is not interrupted.
    Overrun {
        /// Time elapsed since the start of the turn, in milliseconds.
        elapsed_ms: u64,
    },
    /// An inference call is retried after a transient error.
    InferenceRetry {
        /// Number of the retry, starting at 1.
        attempt: u32,
        /// Delay before the retry, in milliseconds.
        delay_ms: u64,
        /// Class of the error that caused the retry.
        error_class: String,
    },
    /// A turn started.
    TurnStarted {
        /// Rank of the turn in its session.
        turn: TurnId,
    },
    /// A fragment of the streamed text of a turn, in emission order. The complete response comes with `TurnEnded`.
    TextDelta {
        /// Rank of the turn the fragment belongs to.
        turn: TurnId,
        /// Text of the fragment.
        text: String,
    },
    /// A fragment of the reasoning text of a turn, `agent-sessions/session#FR-21`. It follows the text fragments in
    /// emission order; the text is masked before truncation and the cap of the profile bounds the characters emitted
    /// per turn. The persisted history and the reasoning replay are not changed.
    ReasoningDelta {
        /// Rank of the turn the fragment belongs to.
        turn: TurnId,
        /// Text of the reasoning fragment.
        text: String,
    },
    /// A turn ended with its outcome and its complete response.
    TurnEnded {
        /// Rank of the turn in its session.
        turn: TurnId,
        /// Outcome of the turn.
        outcome: Outcome,
        /// Complete response of the turn.
        response: String,
    },
    /// A run ended with its outcome.
    RunEnded {
        /// Identifier of the run.
        run: RunId,
        /// Outcome of the run.
        outcome: Outcome,
    },
    /// A run of a sub-agent was not finished when the main session was restored: it is interrupted, not resumed. Carries
    /// the run and the session of the sub-agent, so that the host can start a new run on that session.
    RunInterrupted {
        /// Identifier of the interrupted run.
        run: RunId,
        /// Identifier of the session of the sub-agent, saved with the main session.
        session: SessionId,
    },
    /// The title of the session was set, by the model or by the host. Carries the normalized and masked title, never a
    /// secret.
    TitleChanged {
        /// The new title: one line, bounded, masked.
        title: String,
    },
    /// The session was flagged for analysis by the configuration agent. Carries the reason, bounded and masked.
    ReviewRequested {
        /// Short reason given by the flagging party: bounded to 200 characters, masked.
        reason: String,
    },
    /// A response was cut by the output limit of the model. Carries what the cut response still held, no session value.
    ResponseTruncated {
        /// Whether the cut response holds text.
        has_text: bool,
        /// Whether the cut response holds tool calls.
        has_tool_calls: bool,
    },
    /// An empty response was set aside, `agent-sessions/session#FR-16`. Carries whether the model is relaunched, no session
    /// value.
    EmptyResponse {
        /// Whether the model is relaunched after the empty response.
        will_retry: bool,
    },
    /// The lease of the active turn was lost, `agent-sessions/session#FR-17`. Emitted once, before `TurnEnded`, when the loss
    /// signal of the turn gate cancels the turn. Carries the turn, no session value.
    TurnLeaseLost {
        /// Rank of the turn in its session.
        turn: TurnId,
    },
    /// A toolset was set aside at the mount by the façade, because its assembly failed. Carries the name of the toolset
    /// and the message of its error, which holds no parameter value nor secret.
    ToolsetOmitted {
        /// Name of the toolset set aside.
        toolset: String,
        /// Message of the error that set the toolset aside.
        reason: String,
    },
    /// Statistics of a completed turn, `agent-sessions/session#FR-22`. Emitted once per turn that emitted `TurnStarted`,
    /// before `TurnEnded`, whatever the outcome. The durations are in milliseconds; `tools_ms` measures the wall time
    /// of the tool calls without double-counting the nested calls; `steps` counts the inference attempts of the main
    /// runner, retries included, without the calls of the compaction summarizer; `prompt_tokens` and
    /// `completion_tokens` accumulate the values of the `TokenUsage` events of the turn; `reasoning_tokens`
    /// accumulates only the reported values. `ttft_ms` holds one entry per attempt, `null` when the attempt received
    /// no text fragment; `mean_ttft_ms` is the mean of the present values, rounded down. `tokens_per_second_milli`
    /// is the decode rate in milli-tokens per second (41.5 tokens/s = 41500): the completion tokens the server
    /// reported for the retained attempts, over the time from their first generated fragment to the end of the
    /// call, rounded down with saturating arithmetic. An attempt is retained when the server reported its usage and
    /// its decode time reaches 50 ms; the field is absent when no attempt is retained.
    TurnStats {
        /// Rank of the turn in its session.
        turn: TurnId,
        /// Total duration of the turn, in milliseconds.
        elapsed_ms: u64,
        /// Sum of the durations of the inference attempts of the turn, in milliseconds.
        inference_ms: u64,
        /// Wall time of the tool calls of the turn, in milliseconds, without double-counting the nested calls.
        tools_ms: u64,
        /// Number of inference attempts of the main runner, retries included, without the calls of the compaction
        /// summarizer.
        steps: u64,
        /// Tokens of the prompts, accumulated over the `TokenUsage` events of the turn.
        prompt_tokens: u64,
        /// Tokens of the completions, accumulated over the `TokenUsage` events of the turn.
        completion_tokens: u64,
        /// Reasoning tokens, accumulated over the reported values only. Absent when the server reported none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_tokens: Option<u64>,
        /// Time to first token of each inference attempt, in milliseconds; `null` for an attempt that received no
        /// text fragment.
        ttft_ms: Vec<Option<u64>>,
        /// Mean of the present values of `ttft_ms`, rounded down. Absent when no attempt received a text fragment.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mean_ttft_ms: Option<u64>,
        /// Decode rate in milli-tokens per second: the completion tokens the server reported for the retained
        /// attempts, over the time from their first generated fragment to the end of the call, rounded down with
        /// saturating arithmetic. An attempt is retained when the server reported its usage and its decode time
        /// reaches 50 ms. Absent when no attempt is retained.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tokens_per_second_milli: Option<u64>,
    },
    /// Tokens used in the context window of the session, `agent-sessions/context-window#FR-12`. Carries counts only,
    /// no content of the session.
    ContextUsage {
        /// Tokens used in the context window.
        used: u64,
        /// Maximum number of tokens of the context window.
        max: u64,
        /// Whether the usage is an estimate rather than an exact count.
        estimated: bool,
    },
    /// The context window of the session was compacted, `agent-sessions/context-window#FR-12`. Carries token counts
    /// only, no content of the session.
    ContextCompacted {
        /// Tokens before the compaction.
        before: u64,
        /// Tokens after the compaction.
        after: u64,
    },
}

/// Event observed by the host: the session it belongs to, the instant it happened and what it reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Event {
    /// Session in which the event happened.
    pub session: SessionId,
    /// Instant of the event, from the injected clock.
    pub at: Timestamp,
    /// What happened.
    pub kind: EventKind,
}

impl Event {
    /// Builds an event of `session` at instant `at`.
    #[must_use]
    pub const fn new(session: SessionId, at: Timestamp, kind: EventKind) -> Self {
        Self { session, at, kind }
    }
}

/// Channel through which the library hands its events to the host. Implementations are shared between threads.
pub trait EventSink: Send + Sync {
    /// Receives one event. It does not block, and it cannot fail towards the library.
    fn emit(&self, event: Event);
}

/// Sink that keeps every event in emission order, for the host to read back or for tests.
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct RecordingSink {
    events: Mutex<Vec<Event>>,
}

impl RecordingSink {
    /// Builds an empty recording sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a copy of the events received so far, in emission order.
    #[must_use]
    pub fn events(&self) -> Vec<Event> {
        self.lock().clone()
    }

    /// Locks the recorded events. A poisoned lock is recovered: a sink must keep accepting events.
    fn lock(&self) -> MutexGuard<'_, Vec<Event>> {
        self.events.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl EventSink for RecordingSink {
    fn emit(&self, event: Event) {
        self.lock().push(event);
    }
}

/// Sink that discards every event.
#[derive(Debug, Default, Clone, Copy)]
#[non_exhaustive]
pub struct NullSink;

impl NullSink {
    /// Builds a sink that discards every event.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl EventSink for NullSink {
    fn emit(&self, _event: Event) {}
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use super::{Event, EventKind, RecordingSink};
    use crate::clock::Timestamp;
    use crate::session::{EventSink as _, Outcome, RunId, SessionId, TurnId};

    /// Names of the twenty-five variants of [`EventKind`], in the order of [`one_of_each_kind`].
    const ALL_VARIANTS: [&str; 25] = [
        "TokenUsage",
        "TodoChanged",
        "MemoryChanged",
        "Script",
        "McpCall",
        "SkillCall",
        "McpReconnect",
        "TargetOpened",
        "Overrun",
        "InferenceRetry",
        "TurnStarted",
        "TextDelta",
        "ReasoningDelta",
        "TurnEnded",
        "RunEnded",
        "RunInterrupted",
        "TitleChanged",
        "ReviewRequested",
        "ResponseTruncated",
        "EmptyResponse",
        "TurnLeaseLost",
        "ToolsetOmitted",
        "TurnStats",
        "ContextUsage",
        "ContextCompacted",
    ];

    fn session() -> SessionId {
        SessionId::new("session-1").expect("a non-empty text makes a session identifier")
    }

    /// A reconnection attempt of the MCP server `monitoring`.
    fn reconnect_sample() -> EventKind {
        EventKind::McpReconnect {
            role: "monitoring".to_owned(),
            attempt: 1,
            delay_ms: 500,
        }
    }

    /// A configuration agent opens the definition of `agent` read with the context `ctx`.
    fn target_opened_sample() -> EventKind {
        EventKind::TargetOpened {
            kind: "definition".to_owned(),
            name: "agent/ctx".to_owned(),
        }
    }

    /// A script ran and returned `1`.
    fn script_sample() -> EventKind {
        EventKind::Script(crate::session::ScriptRecord::new(
            &crate::session::Redactor::new(),
            10,
            crate::session::ScriptInput::new("agent-a", "print(1)", "1", std::time::Duration::from_millis(4)),
        ))
    }

    /// An MCP call to the `monitoring` server, answered `ok`.
    fn mcp_call_sample() -> EventKind {
        EventKind::McpCall(crate::session::McpRecord::new(
            &crate::session::Redactor::new(),
            crate::session::McpInput::new(
                "monitoring",
                "query",
                &serde_json::json!({"expr": "up"}),
                "ok",
                std::time::Duration::from_millis(9),
            ),
        ))
    }

    /// A call of the `skill` tool: a search that answered.
    fn skill_call_sample() -> EventKind {
        EventKind::SkillCall {
            form: "search".to_owned(),
            query: Some("deploy".to_owned()),
            name: None,
            document: None,
            result: Some("- deploy (score 1.0000): Deploy to production".to_owned()),
            error: None,
        }
    }

    /// One event of each kind, with the name of its variant, so that a test can check that none is left out.
    fn one_of_each_kind() -> Vec<(&'static str, EventKind)> {
        vec![
            (
                "TokenUsage",
                EventKind::TokenUsage {
                    prompt: 120,
                    completion: 45,
                },
            ),
            ("TodoChanged", EventKind::TodoChanged),
            (
                "MemoryChanged",
                EventKind::MemoryChanged {
                    level: "shared".to_owned(),
                    id: "deploy-notes".to_owned(),
                },
            ),
            ("Script", script_sample()),
            ("McpCall", mcp_call_sample()),
            ("SkillCall", skill_call_sample()),
            ("McpReconnect", reconnect_sample()),
            ("TargetOpened", target_opened_sample()),
            ("Overrun", EventKind::Overrun { elapsed_ms: 90_000 }),
            (
                "InferenceRetry",
                EventKind::InferenceRetry {
                    attempt: 2,
                    delay_ms: 2000,
                    error_class: "timeout".to_owned(),
                },
            ),
            ("TurnStarted", EventKind::TurnStarted { turn: TurnId::new(3) }),
            (
                "TextDelta",
                EventKind::TextDelta {
                    turn: TurnId::new(3),
                    text: "Bon".to_owned(),
                },
            ),
            ("ReasoningDelta", reasoning_delta_sample()),
            (
                "TurnEnded",
                EventKind::TurnEnded {
                    turn: TurnId::new(3),
                    outcome: Outcome::Valid,
                    response: "done".to_owned(),
                },
            ),
            ("RunEnded", run_ended_sample()),
            ("RunInterrupted", run_interrupted_sample()),
            ("TitleChanged", title_changed_sample()),
            ("ReviewRequested", review_requested_sample()),
            ("ResponseTruncated", response_truncated_sample()),
            ("EmptyResponse", empty_response_sample()),
            ("TurnLeaseLost", turn_lease_lost_sample()),
            ("ToolsetOmitted", toolset_omitted_sample()),
            ("TurnStats", turn_stats_sample()),
            ("ContextUsage", context_usage_sample()),
            ("ContextCompacted", context_compacted_sample()),
        ]
    }

    /// A reasoning fragment of a turn, following the text fragments in emission order.
    fn reasoning_delta_sample() -> EventKind {
        EventKind::ReasoningDelta {
            turn: TurnId::new(3),
            text: "comparing the two pods".to_owned(),
        }
    }

    /// A toolset set aside at the mount, because its assembly failed.
    fn toolset_omitted_sample() -> EventKind {
        EventKind::ToolsetOmitted {
            toolset: "k8s".to_owned(),
            reason: "missing role `k8s`".to_owned(),
        }
    }

    /// The lease of the active turn was lost, its turn carried like in `TurnStarted`.
    fn turn_lease_lost_sample() -> EventKind {
        EventKind::TurnLeaseLost { turn: TurnId::new(3) }
    }

    /// An empty response set aside, with the model relaunched.
    fn empty_response_sample() -> EventKind {
        EventKind::EmptyResponse { will_retry: true }
    }

    /// The model set the title of the session.
    fn title_changed_sample() -> EventKind {
        EventKind::TitleChanged {
            title: "Loki migration".to_owned(),
        }
    }

    /// A run of a sub-agent cancelled.
    fn run_ended_sample() -> EventKind {
        EventKind::RunEnded {
            run: RunId::new("run-7").expect("a non-empty text makes a run identifier"),
            outcome: Outcome::Cancelled,
        }
    }

    /// A response cut by the output limit, with text but no tool call.
    fn response_truncated_sample() -> EventKind {
        EventKind::ResponseTruncated {
            has_text: true,
            has_tool_calls: false,
        }
    }

    /// The session was flagged for analysis.
    fn review_requested_sample() -> EventKind {
        EventKind::ReviewRequested {
            reason: "wrong answer on the loki pod".to_owned(),
        }
    }

    /// A run of a sub-agent interrupted by the restore of the main session, with the session of the sub-agent.
    fn run_interrupted_sample() -> EventKind {
        EventKind::RunInterrupted {
            run: RunId::new("run-7").expect("a non-empty text makes a run identifier"),
            session: SessionId::new("sub-7").expect("a non-empty text makes a session identifier"),
        }
    }

    /// Name of a variant, matched without a wildcard: adding a variant breaks the build until the test covers it.
    fn variant_name(kind: &EventKind) -> &'static str {
        match kind {
            EventKind::TokenUsage { .. } => "TokenUsage",
            EventKind::TodoChanged => "TodoChanged",
            EventKind::MemoryChanged { .. } => "MemoryChanged",
            EventKind::Script(_) => "Script",
            EventKind::McpCall(_) => "McpCall",
            EventKind::SkillCall { .. } => "SkillCall",
            EventKind::McpReconnect { .. } => "McpReconnect",
            EventKind::TargetOpened { .. } => "TargetOpened",
            EventKind::Overrun { .. } => "Overrun",
            EventKind::InferenceRetry { .. } => "InferenceRetry",
            EventKind::TurnStarted { .. } => "TurnStarted",
            EventKind::TextDelta { .. } => "TextDelta",
            EventKind::ReasoningDelta { .. } => "ReasoningDelta",
            EventKind::TurnEnded { .. } => "TurnEnded",
            EventKind::RunEnded { .. } => "RunEnded",
            EventKind::RunInterrupted { .. } => "RunInterrupted",
            EventKind::TitleChanged { .. } => "TitleChanged",
            EventKind::ReviewRequested { .. } => "ReviewRequested",
            EventKind::ResponseTruncated { .. } => "ResponseTruncated",
            EventKind::EmptyResponse { .. } => "EmptyResponse",
            EventKind::TurnLeaseLost { .. } => "TurnLeaseLost",
            EventKind::ToolsetOmitted { .. } => "ToolsetOmitted",
            EventKind::TurnStats { .. } => "TurnStats",
            EventKind::ContextUsage { .. } => "ContextUsage",
            EventKind::ContextCompacted { .. } => "ContextCompacted",
        }
    }

    #[test]
    fn events_keep_emission_order() {
        let sink = RecordingSink::new();
        let first = Event::new(session(), Timestamp::from_millis(1), EventKind::TodoChanged);
        let second = Event::new(session(), Timestamp::from_millis(2), EventKind::TodoChanged);
        let third = Event::new(session(), Timestamp::from_millis(3), EventKind::TodoChanged);
        sink.emit(first.clone());
        sink.emit(second.clone());
        sink.emit(third.clone());
        assert_eq!(
            sink.events(),
            vec![first, second, third],
            "the recording sink must return the three events in the order they were emitted"
        );
    }

    #[test]
    fn text_fragments_keep_their_order() {
        let sink = RecordingSink::new();
        let fragments = ["Bon", "jour", "!"];
        for text in fragments {
            sink.emit(Event::new(
                session(),
                Timestamp::from_millis(5),
                EventKind::TextDelta {
                    turn: TurnId::new(3),
                    text: text.to_owned(),
                },
            ));
        }
        let received: Vec<String> = sink
            .events()
            .into_iter()
            .map(|event| {
                let EventKind::TextDelta { turn, text } = event.kind else {
                    panic!("only text fragments were emitted")
                };
                assert_eq!(turn, TurnId::new(3), "each fragment must carry its turn");
                text
            })
            .collect();
        assert_eq!(
            received, fragments,
            "the three fragments must come back with their text, in the order they were emitted"
        );
    }

    #[test]
    fn event_round_trips_through_json() {
        let kinds = one_of_each_kind();
        assert!(
            kinds.iter().map(|(name, _)| *name).eq(ALL_VARIANTS),
            "the samples must cover each of the twenty-five variants of EventKind, in order"
        );
        for (name, kind) in &kinds {
            assert_eq!(
                variant_name(kind),
                *name,
                "the sample for {name} must be of that variant"
            );
        }
        for (name, kind) in kinds {
            let event = Event::new(session(), Timestamp::from_millis(42), kind);
            let json = serde_json::to_string(&event).expect("an event serializes");
            let back: Event = serde_json::from_str(&json).expect("a serialized event deserializes");
            assert_eq!(
                back, event,
                "the {name} event must deserialize to the same value, json was {json}"
            );
        }
    }

    /// Emits ten todo events from `worker`, with instants that tell the workers apart.
    fn emit_ten_events(sink: &RecordingSink, worker: u64) {
        for step in 0..10 {
            let at = Timestamp::from_millis(worker.saturating_mul(100).saturating_add(step));
            sink.emit(Event::new(session(), at, EventKind::TodoChanged));
        }
    }

    #[test]
    fn run_interrupted_names_the_run_and_the_session_of_the_sub_agent() {
        let event = Event::new(session(), Timestamp::from_millis(9), run_interrupted_sample());
        let json = serde_json::to_value(&event).expect("an event serializes");
        assert_eq!(
            json["kind"]["RunInterrupted"]["run"],
            serde_json::json!("run-7"),
            "the run is carried by its bare identifier, json was {json}"
        );
        assert_eq!(
            json["kind"]["RunInterrupted"]["session"],
            serde_json::json!("sub-7"),
            "the session of the sub-agent is carried by its bare identifier, json was {json}"
        );
        let back: Event = serde_json::from_value(json).expect("the serialized event deserializes");
        assert_eq!(
            back, event,
            "the event must come back with the same run and session"
        );
    }

    #[test]
    fn reasoning_delta_json_name_is_stable() {
        // Scenario: le nom JSON de ReasoningDelta est stable (#48)
        let json = serde_json::json!({
            "session": "session-1",
            "at": 17,
            "kind": {
                "ReasoningDelta": {
                    "turn": 3,
                    "text": "comparing the two pods",
                }
            }
        });
        let event: Event = serde_json::from_value(json.clone()).expect("a ReasoningDelta event deserializes");
        assert_eq!(
            variant_name(&event.kind),
            "ReasoningDelta",
            "the variant must be named ReasoningDelta, event was {event:?}"
        );
        let back = serde_json::to_value(&event).expect("an event serializes");
        assert_eq!(
            back, json,
            "the variant and its fields must keep their contract names, json was {back}"
        );
    }

    #[test]
    fn skill_call_json_name_is_stable() {
        // Tâche (event.sdd #51) : la variante `SkillCall` porte un nom JSON stable et fait l'aller-retour ; les
        // optionnels absents sont omis du JSON.
        let samples = serde_json::json!([
            {
                "session": "session-1",
                "at": 17,
                "kind": {
                    "SkillCall": {
                        "form": "search",
                        "query": "deploy",
                        "result": "- deploy (score 1.0000): Deploy to production"
                    }
                }
            },
            {
                "session": "session-1",
                "at": 18,
                "kind": {
                    "SkillCall": {
                        "form": "load",
                        "name": "deploy",
                        "document": "queries"
                    }
                }
            }
        ]);
        for sample in samples.as_array().expect("the samples are a list") {
            let event: Event =
                serde_json::from_value(sample.clone()).expect("a SkillCall event deserializes");
            let back = serde_json::to_value(&event).expect("the SkillCall event serializes");
            assert_eq!(
                back, *sample,
                "the variant and its fields must keep their contract names, and the absent optionals must be omitted, json was {back}"
            );
        }
    }

    /// Statistics of a completed turn, with the optional values present and one attempt without a text fragment.
    fn turn_stats_sample() -> EventKind {
        EventKind::TurnStats {
            turn: TurnId::new(3),
            elapsed_ms: 4_200,
            inference_ms: 3_600,
            tools_ms: 450,
            steps: 2,
            prompt_tokens: 1_200,
            completion_tokens: 340,
            reasoning_tokens: Some(80),
            ttft_ms: vec![Some(210), None],
            mean_ttft_ms: Some(210),
            tokens_per_second_milli: Some(41_500),
        }
    }

    /// Tokens used in the context window of the session, estimated.
    fn context_usage_sample() -> EventKind {
        EventKind::ContextUsage {
            used: 12_000,
            max: 32_000,
            estimated: true,
        }
    }

    /// The context window of the session was compacted.
    fn context_compacted_sample() -> EventKind {
        EventKind::ContextCompacted {
            before: 30_000,
            after: 12_000,
        }
    }

    #[test]
    fn turn_stats_json_name_is_stable() {
        // Scenario: les noms JSON des statistiques et du contexte sont stables (#49)
        let event = Event::new(session(), Timestamp::from_millis(11), turn_stats_sample());
        let json = serde_json::json!({
            "session": "session-1",
            "at": 11,
            "kind": {
                "TurnStats": {
                    "turn": 3,
                    "elapsed_ms": 4200,
                    "inference_ms": 3600,
                    "tools_ms": 450,
                    "steps": 2,
                    "prompt_tokens": 1200,
                    "completion_tokens": 340,
                    "reasoning_tokens": 80,
                    "ttft_ms": [210, null],
                    "mean_ttft_ms": 210,
                    "tokens_per_second_milli": 41500,
                }
            }
        });
        let serialized = serde_json::to_value(&event).expect("an event serializes");
        assert_eq!(
            serialized, json,
            "the variant and its fields must keep their contract names, json was {serialized}"
        );
        let back: Event = serde_json::from_value(json).expect("a TurnStats event deserializes");
        assert_eq!(
            variant_name(&back.kind),
            "TurnStats",
            "the variant must be named TurnStats, event was {back:?}"
        );
        assert_eq!(back, event, "the event must come back with the same value");
    }

    #[test]
    fn turn_stats_omits_absent_optionals_and_null_ttft() {
        // Scenario: les noms JSON des statistiques et du contexte sont stables (#49)
        // The optional values are omitted from the JSON when absent, and an attempt without a text fragment is a
        // null entry of ttft_ms.
        let kind = EventKind::TurnStats {
            turn: TurnId::new(3),
            elapsed_ms: 900,
            inference_ms: 0,
            tools_ms: 0,
            steps: 1,
            prompt_tokens: 10,
            completion_tokens: 5,
            reasoning_tokens: None,
            ttft_ms: vec![None],
            mean_ttft_ms: None,
            tokens_per_second_milli: None,
        };
        let event = Event::new(session(), Timestamp::from_millis(12), kind);
        let serialized = serde_json::to_value(&event).expect("an event serializes");
        let stats = &serialized["kind"]["TurnStats"];
        assert!(
            stats.get("reasoning_tokens").is_none(),
            "reasoning_tokens must be omitted from the JSON when absent, json was {serialized}"
        );
        assert!(
            stats.get("mean_ttft_ms").is_none(),
            "mean_ttft_ms must be omitted from the JSON when absent, json was {serialized}"
        );
        assert!(
            stats.get("tokens_per_second_milli").is_none(),
            "tokens_per_second_milli must be omitted from the JSON when absent, json was {serialized}"
        );
        assert_eq!(
            stats["ttft_ms"],
            serde_json::json!([null]),
            "an attempt without a text fragment is a null entry of ttft_ms, json was {serialized}"
        );
        let back: Event =
            serde_json::from_value(serialized.clone()).expect("the serialized event deserializes");
        assert_eq!(
            back, event,
            "the event must come back with its optional fields absent"
        );
    }

    #[test]
    fn context_usage_json_name_is_stable() {
        // Scenario: les noms JSON des statistiques et du contexte sont stables (#49)
        let event = Event::new(session(), Timestamp::from_millis(13), context_usage_sample());
        let json = serde_json::json!({
            "session": "session-1",
            "at": 13,
            "kind": {
                "ContextUsage": { "used": 12000, "max": 32000, "estimated": true }
            }
        });
        let serialized = serde_json::to_value(&event).expect("an event serializes");
        assert_eq!(
            serialized, json,
            "the variant and its fields must keep their contract names, json was {serialized}"
        );
        let back: Event = serde_json::from_value(json).expect("a ContextUsage event deserializes");
        assert_eq!(
            variant_name(&back.kind),
            "ContextUsage",
            "the variant must be named ContextUsage, event was {back:?}"
        );
        assert_eq!(back, event, "the event must come back with the same value");
    }

    #[test]
    fn context_compacted_json_name_is_stable() {
        // Scenario: les noms JSON des statistiques et du contexte sont stables (#49)
        let event = Event::new(session(), Timestamp::from_millis(14), context_compacted_sample());
        let json = serde_json::json!({
            "session": "session-1",
            "at": 14,
            "kind": {
                "ContextCompacted": { "before": 30000, "after": 12000 }
            }
        });
        let serialized = serde_json::to_value(&event).expect("an event serializes");
        assert_eq!(
            serialized, json,
            "the variant and its fields must keep their contract names, json was {serialized}"
        );
        let back: Event = serde_json::from_value(json).expect("a ContextCompacted event deserializes");
        assert_eq!(
            variant_name(&back.kind),
            "ContextCompacted",
            "the variant must be named ContextCompacted, event was {back:?}"
        );
        assert_eq!(back, event, "the event must come back with the same value");
    }

    #[test]
    fn recording_sink_is_shareable_across_threads() {
        let sink = Arc::new(RecordingSink::new());
        let workers: Vec<_> = (0..4)
            .map(|worker| {
                let sink = Arc::clone(&sink);
                thread::spawn(move || emit_ten_events(&sink, worker))
            })
            .collect();
        for worker in workers {
            worker.join().expect("an emitting thread does not panic");
        }
        assert_eq!(
            sink.events().len(),
            40,
            "four threads emitting ten events each must record forty events"
        );
    }
}
