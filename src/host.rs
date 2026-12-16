//! Session mounting facade: the complete session from the pieces only the host owns.
//!
//! The host gives the façade what it owns alone — the agent definition, the toolset context, the resolved toolsets,
//! the capabilities, the store, the provider, the profile, the clock, the sink and the redactor — and the equipment of
//! the native modules of the session nature through the chained setters. [`SessionHost::runner`] then mounts the whole
//! session at once: the native modules of the table beside the presented toolsets, `session_context()`, the rendered
//! system prompt, the segment tool definitions, the `skill` tool and the compaction strategy, so that forgetting one
//! brick is a visible mount failure and never a silent degradation (`agent-sessions/session#FR-20`,
//! `miryad-org/lymaille#28`). The bricks stay public for a host that composes by hand (`./toolsets/toolsets.sdd`,
//! `./runtime/runtime.sdd`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use rhai::{Engine as RhaiEngine, Module, Shared};
use serde_json::Value;

use crate::agents::{AgentDefinition, AgentStore, InferenceProvider, ProviderSummarizer, ResolvedProfile};
use crate::clock::{Clock, Timestamp};
use crate::context::{Budget, CompactionStrategy, DefaultStrategy};
use crate::delegation::{
    DelegationResult, EventHub, InferenceLimiter, LocalCounter, MainAgent, ResultCollector, RunRegistry,
    SubagentLauncher, TimerSource, WatchSettings, WatcherSet, delegate_module, result_module, watch_module,
};
#[cfg(feature = "embedder")]
use crate::modules::SemanticIndex;
use crate::modules::{
    McpConnector, McpNotification, MemoryAccess, MemoryLevel, MemoryScopes, MemoryStore, NativeModule,
    TodoList, memory_module, memory_module_name, memory_module_read_only, native_modules, session_module,
    todo_module,
};
use crate::runtime::{RestoredSession, TurnConfig, TurnRunner, UserInbox, rhai_pad_definition};
use crate::scratchpad::{
    Capabilities, EngineBuilder, Presentation, PresentedToolset, Scratchpad, ScratchpadEngine,
    ScratchpadLimits, ScratchpadResult,
};
use crate::secret::DefaultSecretDetector;
use crate::session::{
    CancelHandle, Event, EventKind, EventSink, ModelSnapshot, Redactor, SegmentContext, SessionEdits,
    SessionId, SessionState, SessionStore, TurnLock,
};
use crate::toolsets::ResolvedContext;
use crate::toolsets::{
    ConfigStores, ContextStore, ContextType, ContextTypeStore, DraftStore, InspectionSlot, SessionIndex,
    SessionMeta, Skill, SkillTool, Toolset, ToolsetContext, ToolsetsError, assemble, builder_registration,
    builtin_rhai_pad_skill, check_context, config_registration, render_prompt, select_toolsets,
    session_context_registration, skill_definition,
};

/// The registration of one equipment of the host: it runs at mount time, knowing the session identifier.
type Registration = Box<dyn FnOnce(SessionId, &mut RhaiEngine) -> ScratchpadResult<()>>;

/// The Rhai module of one Memory level, built at mount time from the scopes of the session and the access of its nature.
type MemoryMount = Box<dyn FnOnce(MemoryScopes, MemoryAccess) -> Module>;

/// The Rhai module of `delegate`, built at mount time over the registry and the limiter of the session.
type DelegateMount = Box<dyn FnOnce(CancelHandle) -> Module>;

/// The gate searching the context types of `check_context`: `None` keeps the incompatibility to the role gaps.
type ContextGate = Box<dyn Fn(&str) -> Option<ContextType> + Send + Sync>;

/// The host function building the [`MemoryScopes`] of a session at every mount, from the toolset context and the
/// session identifier (`miryad-org/lymaille#29`).
type MemoryScopeProvider = Box<dyn Fn(&ToolsetContext, &SessionId) -> MemoryScopes + Send + Sync>;

/// What the turn reserves for the rendered prompt when the host gives no budget.
const DEFAULT_PROMPT_TOKENS: u64 = 1_000;

/// The session mounting facade.
///
/// `P` is the inference provider, `C` the compaction strategy, given to [`SessionHost::with_compaction`] and
/// defaulting at construction to [`DefaultStrategy`] over [`ProviderSummarizer`] of the same provider, and `S` the
/// session store.
///
/// The façade is borrowed by [`SessionHost::runner`] and [`SessionHost::restore_runner`] (`miryad-org/lymaille#32`): it
/// survives the mount, keeps advancing with [`SessionHost::tick`] and answering [`SessionHost::restore_delegation`]
/// between the turns of the runner it mounted. It mounts one runner: the mount consumes the parts only a runner can
/// hold (the store, the provider, the strategy, the registrations); mount a new façade for another session.
pub struct SessionHost<P, C, S> {
    mountable: Mutex<MountSlot<P, C, S>>,
    common: Common,
}

/// The parts a mount consumes: everything [`SessionHost::mount`] moves into the runner it builds.
struct Mountable<P, C, S> {
    parts: Parts<P, S>,
    strategy: C,
}

/// The mountable slot of a façade: taken at mount, empty afterwards (`miryad-org/lymaille#32`).
type MountSlot<P, C, S> = Option<Mountable<P, C, S>>;

/// The parts the façade keeps across the mount: the delegation handles of `with_events` and `with_mcp_pump`, the
/// limiter held since `with_delegate`, and the inbox the façade installs in the runner (`miryad-org/lymaille#32`).
struct Common {
    events: Option<Events>,
    limiter: Option<Arc<InferenceLimiter>>,
    pump: Vec<McpPoller>,
    redactor: Arc<Redactor>,
    inbox: UserInbox,
    attached: AtomicBool,
}

/// The delegation trio given by [`SessionHost::with_events`], each handle shared with the host.
struct Events {
    hub: Arc<EventHub>,
    watchers: Arc<WatcherSet>,
    timers: Arc<TimerSource>,
}

/// The synchronous drain of one MCP connector, boxed because [`McpConnector`] is not dyn-compatible.
type McpPoller = Box<dyn Fn() -> Option<McpNotification>>;

/// What one accepted [`crate::WatcherAction::LaunchTurn`] requests, as reported by [`SessionHost::tick`].
///
/// Carries the identifier of the watcher and the fixed text of its demand, never the content of the event that
/// triggered it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TurnLaunch {
    watcher: String,
    text: String,
}

impl TurnLaunch {
    /// Builds the launch request of the watcher `watcher`, carrying the fixed message `text`.
    #[must_use]
    pub const fn new(watcher: String, text: String) -> Self {
        Self { watcher, text }
    }

    /// Identifier of the watcher that asked for the turn.
    #[must_use]
    pub fn watcher(&self) -> &str {
        &self.watcher
    }

    /// Fixed text of the demand: the message the host should give to the turn it launches.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// What one [`SessionHost::tick`] produced: the requests to launch a turn and the identifiers of the watchers whose
/// predicate failed. Without `with_events`, both lists are empty.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TickReport {
    launches: Vec<TurnLaunch>,
    failures: Vec<String>,
}

impl TickReport {
    /// Builds a report from the launch requests and the failing watcher identifiers.
    #[must_use]
    pub const fn new(launches: Vec<TurnLaunch>, failures: Vec<String>) -> Self {
        Self { launches, failures }
    }

    /// The requests to launch a turn received this tick, in the order the watchers accepted their events.
    #[must_use]
    pub fn launches(&self) -> &[TurnLaunch] {
        &self.launches
    }

    /// Identifiers of the watchers whose predicate failed this tick, in the order they were evaluated.
    #[must_use]
    pub fn failures(&self) -> &[String] {
        &self.failures
    }
}

/// Everything the façade holds before mounting, but the compaction strategy.
struct Parts<P, S> {
    definition: AgentDefinition,
    context: ToolsetContext,
    meta: SessionMeta,
    toolsets: Vec<Toolset>,
    capabilities: Capabilities,
    store: S,
    provider: P,
    profile: ResolvedProfile,
    clock: Arc<dyn Clock>,
    sink: Arc<dyn EventSink>,
    redactor: Arc<Redactor>,
    cancel: CancelHandle,
    budget: Option<Budget>,
    max_steps: Option<u32>,
    overrun: Option<Duration>,
    turn_lock: Option<Arc<dyn TurnLock>>,
    gate: Option<ContextGate>,
    memory: BTreeMap<MemoryLevel, MemoryMount>,
    memory_scopes: Option<MemoryScopeProvider>,
    delegate: Option<DelegateMount>,
    collector: Option<Arc<ResultCollector>>,
    builder: Option<Registration>,
    config: Option<Registration>,
    withdrawn: BTreeSet<String>,
    slot: Arc<InspectionSlot>,
    watch: WatchSettings,
    #[cfg(feature = "embedder")]
    skill_index: Option<SemanticIndex>,
}

impl<P, C, S> std::fmt::Debug for SessionHost<P, C, S> {
    /// Opaque: the mounted collaborators hold host data.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionHost").finish_non_exhaustive()
    }
}

impl<P: InferenceProvider + Clone, S: SessionStore>
    SessionHost<P, DefaultStrategy<ProviderSummarizer<P>>, S>
{
    /// Builds the façade of one session from its mandatory parts: the agent definition, the toolset context and the
    /// session metadata, the resolved toolsets the session runs (`assemble` mounts the ones the selection keeps), the
    /// capabilities, the session store, the inference provider, the resolved model profile, the shared clock, the
    /// event sink and the session redactor. The rendered context given to the modules derives from the toolset
    /// context by resolution at mount time: the host does not give it twice. The compaction strategy is the default
    /// one over a [`ProviderSummarizer`] of the same provider and profile, until
    /// [`SessionHost::with_compaction`] replaces it.
    #[must_use]
    #[expect(
        clippy::too_many_arguments,
        reason = "the signature is the contract of src/host.sdd: eleven distinct collaborators of one session"
    )]
    pub fn new(
        definition: AgentDefinition,
        context: ToolsetContext,
        meta: SessionMeta,
        toolsets: Vec<Toolset>,
        capabilities: Capabilities,
        store: S,
        provider: P,
        profile: ResolvedProfile,
        clock: Arc<dyn Clock>,
        sink: Arc<dyn EventSink>,
        redactor: Arc<Redactor>,
    ) -> Self {
        let strategy = DefaultStrategy::new(
            ProviderSummarizer::new(provider.clone(), profile.clone()),
            profile.replay(),
        );
        Self {
            mountable: Mutex::new(Some(Mountable {
                parts: Parts {
                    definition,
                    context,
                    meta,
                    toolsets,
                    capabilities,
                    store,
                    provider,
                    profile,
                    clock,
                    sink,
                    redactor: Arc::clone(&redactor),
                    cancel: CancelHandle::new(),
                    budget: None,
                    max_steps: None,
                    overrun: None,
                    turn_lock: None,
                    gate: None,
                    memory: BTreeMap::new(),
                    memory_scopes: None,
                    delegate: None,
                    collector: None,
                    builder: None,
                    config: None,
                    withdrawn: BTreeSet::new(),
                    slot: Arc::new(InspectionSlot::new()),
                    watch: WatchSettings::default(),
                    #[cfg(feature = "embedder")]
                    skill_index: None,
                },
                strategy,
            })),
            common: Common {
                events: None,
                limiter: None,
                pump: Vec::new(),
                redactor,
                inbox: UserInbox::default(),
                attached: AtomicBool::new(false),
            },
        }
    }
}

impl<P: InferenceProvider, C: CompactionStrategy, S: SessionStore> SessionHost<P, C, S> {
    /// Locks the mountable slot. A poisoned lock is stepped over with [`PoisonError::into_inner`]: the content is the
    /// sound equipment of one session, so a panic elsewhere must not hide it.
    fn lock_mount(&self) -> MutexGuard<'_, MountSlot<P, C, S>> {
        self.mountable.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `apply` on the mountable parts while no runner has been mounted; a no-op afterwards.
    fn with_parts(&self, apply: impl FnOnce(&mut Parts<P, S>)) {
        if let Some(mountable) = &mut *self.lock_mount() {
            apply(&mut mountable.parts);
        }
    }

    /// Takes the parts a mount consumes. Façades mount one runner: after the mount, the parts live in it.
    fn take_mountable(&self) -> Result<Mountable<P, C, S>, ToolsetsError> {
        self.lock_mount()
            .take()
            .ok_or_else(|| ToolsetsError::InvalidToolset {
                name: "session host".to_owned(),
                reason: "this facade already mounted its runner",
                detail: "a SessionHost mounts one runner: give another session to a new facade".to_owned(),
            })
    }

    /// Replaces the compaction strategy by the one the host gives, used as such at mount.
    #[must_use]
    pub fn with_compaction<C2: CompactionStrategy>(self, strategy: C2) -> SessionHost<P, C2, S> {
        let mountable = self.lock_mount().take();
        SessionHost {
            mountable: Mutex::new(mountable.map(|parts| Mountable {
                parts: parts.parts,
                strategy,
            })),
            common: self.common,
        }
    }

    /// Sets the context budget of the [`crate::TurnConfig`] of the mounted runner.
    #[must_use]
    pub fn with_budget(self, budget: Budget) -> Self {
        self.with_parts(|parts| parts.budget = Some(budget));
        self
    }

    /// Sets the maximum number of model calls per turn (see [`crate::TurnConfig::with_max_steps`]).
    #[must_use]
    pub fn with_max_steps(self, max_steps: u32) -> Self {
        self.with_parts(|parts| parts.max_steps = Some(max_steps));
        self
    }

    /// Sets the delay after which `Overrun` is emitted (see [`crate::TurnConfig::with_overrun`]).
    #[must_use]
    pub fn with_overrun(self, overrun: Duration) -> Self {
        self.with_parts(|parts| parts.overrun = Some(overrun));
        self
    }

    /// Sets the turn gate of the host (see [`crate::TurnConfig::with_turn_lock`]).
    #[must_use]
    pub fn with_turn_lock(self, turn_lock: Arc<dyn TurnLock>) -> Self {
        self.with_parts(|parts| parts.turn_lock = Some(turn_lock));
        self
    }

    /// Gives the semantic index of the skills (`agent-sessions/modules#FR-15`): the `skill` tool mounted then accepts
    /// the `query` argument.
    #[cfg(feature = "embedder")]
    #[must_use]
    pub fn with_skill_index(self, index: SemanticIndex) -> Self {
        self.with_parts(|parts| parts.skill_index = Some(index));
        self
    }

    /// Gives the gate searching the context types: with it, [`ToolsetsError::Incompatible`] covers the gaps of the
    /// context types beside the role gaps; without it, it covers the role gaps only
    /// (`agent-sessions/toolsets#FR-4`, `../toolsets/compat.sdd`).
    #[must_use]
    pub fn with_context_lookup<F>(self, lookup: F) -> Self
    where
        F: Fn(&str) -> Option<ContextType> + Send + Sync + 'static,
    {
        self.with_parts(|parts| parts.gate = Some(Box::new(lookup)));
        self
    }

    /// Mounts the `delegate` module over the registry of the host: the launcher lives in the registry
    /// (`./delegation/run.sdd`). Without it, the mount is refused unless the module is withdrawn.
    ///
    /// Since `miryad-org/lymaille#32` the [`InferenceLimiter`] is built here and held by the façade: the same limiter is
    /// mounted into the session and advanced by every [`SessionHost::tick`].
    #[must_use]
    pub fn with_delegate<L: SubagentLauncher>(mut self, registry: Arc<RunRegistry<L>>) -> Self {
        let limiter = {
            let mut mountable = self.lock_mount();
            mountable
                .as_mut()
                .and_then(|mountable| mount_delegate(&mut mountable.parts, registry))
        };
        self.common.limiter = limiter;
        self
    }

    /// Mounts the `result` module over the collector of the host (`./delegation/result.sdd`). Without it, the mount is
    /// refused unless the module is withdrawn.
    #[must_use]
    pub fn with_result(self, collector: Arc<ResultCollector>) -> Self {
        self.with_parts(|parts| parts.collector = Some(collector));
        self
    }

    /// Mounts the `toolset_builder` module of the configuration agent over the draft stores of the host, with the
    /// library secret detector (the same stores as [`builder_registration`]). Without it, the module of the table is
    /// refused unless the module is withdrawn.
    #[must_use]
    pub fn with_toolset_builder<T, D>(self, toolsets: T, drafts: D) -> Self
    where
        T: crate::toolsets::ToolsetStore + 'static,
        D: DraftStore + 'static,
    {
        self.with_parts(move |parts| {
            let redactor = Arc::clone(&parts.redactor);
            parts.builder = Some(Box::new(move |_id, engine| {
                let detector: Arc<dyn crate::SecretDetector> = Arc::new(DefaultSecretDetector);
                let registration = builder_registration(toolsets, drafts, (*redactor).clone(), detector);
                registration(engine)
            }));
        });
        self
    }

    /// Mounts the `contexts`, `sessions` and `inspect` modules of the configuration agent, over the same stores as
    /// [`config_registration`]. Without them, the mount is refused unless those modules are withdrawn.
    #[must_use]
    pub fn with_config_stores<A, T, Y, K, I, X>(
        self,
        stores: ConfigStores<A, T, Y, K>,
        index: I,
        sessions: X,
    ) -> Self
    where
        A: AgentStore + 'static,
        T: crate::toolsets::ToolsetStore + 'static,
        Y: ContextTypeStore + 'static,
        K: ContextStore + 'static,
        I: SessionIndex + 'static,
        X: SessionStore + 'static,
    {
        self.with_parts(move |parts| {
            let redactor = Arc::clone(&parts.redactor);
            let sink = Arc::clone(&parts.sink);
            let clock = Arc::clone(&parts.clock);
            let slot = Arc::clone(&parts.slot);
            parts.config = Some(Box::new(move |id, engine| {
                let env = crate::toolsets::ConfigEnv::new((*redactor).clone(), sink, clock, id);
                let registration = config_registration(stores, index, sessions, slot, env);
                registration(engine)
            }));
        });
        self
    }

    /// Gives the store of one Memory level: the module of that level of the table is then mounted, its
    /// [`MemoryScopes`] built on the user and shared role references of the context.
    ///
    /// Convention of the roles: the `user` level reads the role `user` of the [`ToolsetContext`] as its scope reference,
    /// the `shared` level the role `shared`. A level whose role is unbound, or bound to a blank reference, is unequipped:
    /// without a store, or without its role, the mount is refused when that module is in the table and not withdrawn
    /// ([`ToolsetsError::Unequipped`]). The `session` level needs no role: its scope is the session itself. Given
    /// [`SessionHost::with_memory_scopes`], the host function supplies the scopes and the roles are not read
    /// (`miryad-org/lymaille#29`).
    #[must_use]
    pub fn with_memory_store<M: MemoryStore + 'static>(self, level: MemoryLevel, store: Arc<M>) -> Self {
        self.with_parts(move |parts| {
            let sink = Arc::clone(&parts.sink);
            let clock = Arc::clone(&parts.clock);
            let mount = move |scopes, access| match access {
                MemoryAccess::Read => memory_module_read_only(level, store, scopes, sink, clock),
                MemoryAccess::ReadWrite => memory_module(level, store, scopes, sink, clock),
            };
            let _previous = parts.memory.insert(level, Box::new(mount));
        });
        self
    }

    /// Gives the memory scopes of the session (`miryad-org/lymaille#29`): the function is called at every session mount,
    /// with the [`ToolsetContext`] and the session identifier, and its [`MemoryScopes`] replaces the convention of
    /// the roles for the three levels. With it, the equipment check no longer looks at the `user` and `shared` roles
    /// of the context for `memory_user` and `memory_shared`: only the store is missing
    /// ([`SessionHost::with_memory_store`]). Without it, the convention of the roles stands: the `user` level reads
    /// the role `user` of the [`ToolsetContext`] as its scope reference, the `shared` level the role `shared`, and a
    /// level whose role is unbound, or bound to a blank reference, is unequipped ([`ToolsetsError::Unequipped`]).
    /// Under the `embedder` feature, the function can give a semantic index per level with
    /// [`MemoryScopes::with_index`]: there is no other entry point for the index. The façade never checks the
    /// references the host puts in its scopes: the memory module already refuses any call on a scope without a
    /// reference (`../modules/memory_module.sdd`).
    #[must_use]
    pub fn with_memory_scopes<F>(self, scopes: F) -> Self
    where
        F: Fn(&ToolsetContext, &SessionId) -> MemoryScopes + Send + Sync + 'static,
    {
        self.with_parts(move |parts| parts.memory_scopes = Some(Box::new(scopes)));
        self
    }

    /// Sets the settings of the `watch` module of the session (`agent-sessions/delegation#FR-17`): the bounds and
    /// the sources the mounted module applies. Without it, the defaults of [`WatchSettings`]. The equipment of the
    /// module remains [`SessionHost::with_events`]; this chained setter only tunes the module.
    #[must_use]
    pub fn with_watch(self, settings: WatchSettings) -> Self {
        self.with_parts(|parts| parts.watch = settings);
        self
    }

    /// Withdraws one native module of the table: the module is not mounted, even when its equipment was given, and a
    /// module the table mounts without equipment (`session`, `todo`) is withdrawn the same way. A name absent of the
    /// table of the mounted nature is a no-op. Chainable and cumulative (`agent-sessions/session#DEC-2`).
    #[must_use]
    pub fn without_module(self, name: &str) -> Self {
        let name = name.to_owned();
        self.with_parts(|parts| {
            let _added = parts.withdrawn.insert(name);
        });
        self
    }

    /// Equips the façade for delegation (`miryad-org/lymaille#32`): the event hub, the watcher set and the timer source,
    /// each shared — the host keeps its own handles to add and withdraw watchers and timers. Chainable, optional:
    /// without it the façade touches none of the three and behaves as before #32.
    ///
    /// The façade attaches the timer source to the hub itself, once, on the first mount or tick that uses them: the
    /// host that gives `with_events` does not call [`EventHub::attach_timers`] (`agent-sessions/delegation#FR-10`).
    ///
    /// Equipped, the façade harvests the live collections into every state it mounts: when a saved session resumes,
    /// [`SessionHost::restore_delegation`] is **mandatory**, or else the persisted state is replaced by empty
    /// collections.
    #[must_use]
    pub fn with_events(
        mut self,
        hub: Arc<EventHub>,
        watchers: Arc<WatcherSet>,
        timers: Arc<TimerSource>,
    ) -> Self {
        self.common.events = Some(Events {
            hub,
            watchers,
            timers,
        });
        self
    }

    /// Equips the MCP pump of `tick` (`miryad-org/lymaille#32`): the shared connectors of the MCP clients the host mounts.
    /// Every [`SessionHost::tick`] drains them without waiting by [`McpConnector::try_next_notification`] and notifies
    /// each of their events to the hub under the `mcp` source, at the instant of the tick. Generic because
    /// [`McpConnector`] is not dyn-compatible; chainable, and only useful with [`SessionHost::with_events`].
    #[must_use]
    pub fn with_mcp_pump<M: McpConnector + 'static>(mut self, connectors: Vec<Arc<M>>) -> Self {
        self.common.pump = connectors
            .into_iter()
            .map(|connector| -> McpPoller { Box::new(move || connector.try_next_notification()) })
            .collect();
        self
    }

    /// Mounts the session on the state the host built by [`SessionState::new`]: the runner is then ready for
    /// [`TurnRunner::run_turn`]. The façade is borrowed and survives the mount (`miryad-org/lymaille#32`): it goes on
    /// answering [`SessionHost::tick`] and [`SessionHost::restore_delegation`] between the turns of that runner.
    /// When the façade is equipped by [`SessionHost::with_events`], the mount harvests the watchers and the timers
    /// into the state it gives the runner, so the end-of-turn save carries them.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsetsError::Unequipped`] when a module of the table has neither equipment nor a withdrawal, naming
    /// every such module in the order of the table; this check comes first. A Memory level counts as unequipped when its
    /// store is missing, and also when its role in the context is unbound or bound to a blank reference: `user` for
    /// `memory_user`, `shared` for `memory_shared` (see [`SessionHost::with_memory_store`]) — unless
    /// [`SessionHost::with_memory_scopes`] supplies the scopes, then only the store counts. Returns
    /// [`ToolsetsError::Incompatible`]
    /// when the context does not satisfy the requirements of the selected toolsets — role gaps, and context type gaps
    /// when the lookup gate was given. In both cases nothing is mounted nor registered. The other mount failures come
    /// back in the [`ToolsetsError`] variant of the failing brick. A toolset that fails its assembly is set aside and
    /// does not fail the mount (a [`EventKind::ToolsetOmitted`] is emitted for it). A façade that already mounted
    /// answers [`ToolsetsError::InvalidToolset`]: it consumes its mountable parts in the runner it gives.
    pub fn runner(&self, state: SessionState) -> Result<TurnRunner<P, C, S>, ToolsetsError> {
        let mountable = self.take_mountable()?;
        mount(mountable, &self.common, state, Scratchpad::new)
    }

    /// Mounts the session on a state restored by [`crate::restore_session`]: the same runner as [`SessionHost::runner`],
    /// opened on the restored state, and the re-rendered [`SegmentContext`] — the runner opens the `Restore` segment
    /// when that context differs from the last saved one (`agent-sessions/session#FR-11`). The pad of the restored
    /// session is not reusable: its engine lacks the registrations of the façade, so the façade restores the state of
    /// the pad on its own engine. Like [`SessionHost::runner`], the façade is borrowed and harvests the delegation
    /// collections into the state when equipped by [`SessionHost::with_events`].
    ///
    /// # Errors
    ///
    /// Same failures as [`SessionHost::runner`].
    pub fn restore_runner(&self, restored: RestoredSession) -> Result<TurnRunner<P, C, S>, ToolsetsError> {
        let (state, _pad, _notices) = restored.into_parts();
        let variables = state.variables().clone();
        let functions = state.functions().clone();
        let mountable = self.take_mountable()?;
        mount(mountable, &self.common, state, move |engine| {
            Scratchpad::restore(engine, &variables, &functions).into_pad()
        })
    }

    /// Advances the delegation of the session, synchronously, at the instant `now`
    /// (`agent-sessions/delegation#FR-8`, `FR-10`, `FR-12`, `miryad-org/lymaille#32`). In order: the limiter given by
    /// [`SessionHost::with_delegate`], the timers ([`TimerSource::tick`]), the MCP pump; then every event of
    /// [`EventHub::poll`] is evaluated by the equipped [`WatcherSet`]: an
    /// [`crate::WatcherAction::Inject`] notification is sent to the inbox the façade installs in every runner it
    /// mounts, a [`crate::WatcherAction::LaunchTurn`] demand and a failed predicate are reported in the
    /// [`TickReport`]. The façade launches no turn itself. Without
    /// [`SessionHost::with_events`], no step runs and the report is empty.
    ///
    /// # Errors
    ///
    /// Returns [`DelegationError::Poisoned`](crate::delegation::DelegationError::Poisoned) when an internal lock is
    /// poisoned.
    pub fn tick(&self, now: Timestamp) -> DelegationResult<TickReport> {
        let Some(events) = &self.common.events else {
            return Ok(TickReport::default());
        };
        if let Some(limiter) = &self.common.limiter {
            limiter.tick();
        }
        attach_once(events, &self.common.attached)?;
        events.timers.tick(now)?;
        for poller in &self.common.pump {
            while let Some(notification) = poller() {
                let params = self.common.redactor.redact_json(notification.params());
                events.hub.notify("mcp", notification.method(), params, now)?;
            }
        }
        let mut launches = Vec::new();
        let mut failures = Vec::new();
        for event in events.hub.poll()? {
            let triggered = events.watchers.evaluate(&event);
            for notification in triggered.notifications() {
                self.common.inbox.send(notification.text());
            }
            launches.extend(
                triggered
                    .launches()
                    .iter()
                    .map(|(watcher, text)| TurnLaunch::new(watcher.clone(), text.clone())),
            );
            failures.extend(triggered.failures().iter().cloned());
        }
        Ok(TickReport::new(launches, failures))
    }

    /// Loads the delegation collections persisted with a restored session (`miryad-org/lymaille#32`): all or nothing on
    /// both collections. The `watchers` of the state are first validated without touching the live set
    /// ([`WatcherSet::from_values`]), then the timers are replaced by its `timers` ([`TimerSource::restore_values`],
    /// which fires the missed deadlines at `now`), and only then the watcher set is replaced
    /// ([`WatcherSet::restore_from`]). An absent content reads as an empty collection. Without
    /// [`SessionHost::with_events`], does nothing.
    ///
    /// When a saved session resumes, this call is **mandatory**: the mount harvests the live collections into the
    /// restored state, so without it the persisted state is replaced by empty collections.
    ///
    /// # Errors
    ///
    /// Returns [`DelegationError::InvalidWatcher`](crate::delegation::DelegationError::InvalidWatcher) for a
    /// malformed watcher or a predicate that does not compile, and
    /// [`DelegationError::InvalidTimer`](crate::delegation::DelegationError::InvalidTimer) for a malformed timer: the
    /// collections are then what they were.
    /// [`DelegationError::Poisoned`](crate::delegation::DelegationError::Poisoned) when an internal lock is poisoned.
    pub fn restore_delegation(&self, state: &SessionState, now: Timestamp) -> DelegationResult<()> {
        let Some(events) = &self.common.events else {
            return Ok(());
        };
        // Validate the watchers before touching either collection, so that a refusal leaves both as they were.
        let _validated = WatcherSet::from_values(state.watchers())?;
        events.timers.restore_values(state.timers(), now)?;
        events.watchers.restore_from(state.watchers())?;
        Ok(())
    }
}

/// Builds the limiter of the `delegate` module and mounts the module over the registry into `parts`, answering the
/// limiter the facade keeps for its ticks (`./delegation/run.sdd`, `miryad-org/lymaille#32`). `None` on a definition that
/// is not a main agent, which mounts no delegate module.
fn mount_delegate<P, S, L>(
    parts: &mut Parts<P, S>,
    registry: Arc<RunRegistry<L>>,
) -> Option<Arc<InferenceLimiter>>
where
    L: SubagentLauncher,
{
    let main = MainAgent::from_definition(&parts.definition)?;
    let limiter = Arc::new(InferenceLimiter::new(
        parts.profile.concurrency(),
        Arc::new(LocalCounter::new()),
    ));
    let redactor = Arc::clone(&parts.redactor);
    let held = Arc::clone(&limiter);
    parts.delegate = Some(Box::new(move |cancel| {
        delegate_module(main, registry, limiter, cancel, redactor)
    }));
    Some(held)
}

/// Builds the `watch` module of the work agent over the event trio of the host and the settings of
/// [`SessionHost::with_watch`] (`agent-sessions/delegation#FR-16`, `FR-17`). `None` when the façade is not equipped:
/// the equipment check refuses such a mount unless the module is withdrawn, so this arm never runs unequipped.
fn mount_watch<P, S>(parts: &Parts<P, S>, events: Option<&Events>) -> Option<Module> {
    let events = events?;
    let main = MainAgent::from_definition(&parts.definition)?;
    Some(watch_module(
        main,
        Arc::clone(&events.watchers),
        Arc::clone(&events.timers),
        Arc::clone(&parts.clock),
        parts.watch.clone(),
    ))
}

/// Attaches the timer source of the equipped hub once per façade, before its collections are used
/// (`agent-sessions/delegation#FR-10`).
fn attach_once(events: &Events, attached: &AtomicBool) -> DelegationResult<()> {
    if attached.load(Ordering::Relaxed) {
        return Ok(());
    }
    events.hub.attach_timers(Arc::clone(&events.timers))?;
    attached.store(true, Ordering::Relaxed);
    Ok(())
}

/// The whole mount: equipment, selection, resolution, compatibility, assembly, engine, prompt, tools and runner.
/// Nothing is mounted nor registered when any step fails; the omissions of the assembly are emitted, not failures.
/// When the façade is equipped for delegation, the state is harvested from the watcher set and the timer source, the
/// harvest repeats before every save through the pre-save hook of the runner, the timer source is attached to the hub
/// once, and the façade's inbox is installed in the runner (`miryad-org/lymaille#32`, `agent-sessions/delegation#AC-12`).
fn mount<P: InferenceProvider, C: CompactionStrategy, S: SessionStore>(
    mountable: Mountable<P, C, S>,
    common: &Common,
    mut state: SessionState,
    make_pad: impl FnOnce(Arc<ScratchpadEngine>) -> Scratchpad,
) -> Result<TurnRunner<P, C, S>, ToolsetsError> {
    let Mountable { mut parts, strategy } = mountable;
    let missing = unequipped(&parts, &state, common);
    if !missing.is_empty() {
        return Err(ToolsetsError::Unequipped { modules: missing });
    }
    harvest_into(common, &mut state);
    let limits = sandbox_limits(&parts.definition);
    let selected = select(&parts);
    let resolved = parts.context.resolve(defaults(&selected))?;
    check(&parts, &selected)?;
    let assembled = assemble(&selected, &parts.capabilities, &resolved, &limits);
    let omitted = omissions(assembled.failures());
    let presented = presented_toolsets(&selected, assembled.presentation());
    let session_meta = presented_meta(&parts.meta, &presented);
    let prompt = render_prompt(parts.definition.prompt(), &resolved, &session_meta)?;
    let (engine, edits) = build_engine(
        &mut parts,
        assembled.into_presentation(),
        &resolved,
        &state,
        &limits,
        common.events.as_ref(),
    )?;
    let context = SegmentContext::new(
        prompt,
        vec![rhai_pad_definition(), skill_definition()],
        ModelSnapshot::new(parts.profile.model().to_owned(), parts.profile.replay()),
    );
    let config = turn_config(&mut parts, &limits);
    let builtin = builtin_rhai_pad_skill(&limits)?;
    #[cfg(feature = "embedder")]
    let skill_index = parts.skill_index.take();
    let (sink, clock, id) = (
        Arc::clone(&parts.sink),
        Arc::clone(&parts.clock),
        state.id().clone(),
    );
    let Parts {
        store,
        provider,
        profile,
        redactor,
        ..
    } = parts;
    let pad = make_pad(Arc::clone(&engine));
    #[cfg_attr(
        not(feature = "embedder"),
        expect(
            unused_mut,
            reason = "the semantic index is only applied to the tool under the embedder feature"
        )
    )]
    let mut tool = SkillTool::new(
        presented_skills(&presented),
        builtin,
        resolved,
        session_meta,
        limits.render_cap_chars(),
        Arc::clone(&redactor),
    )?;
    #[cfg(feature = "embedder")]
    if let Some(index) = skill_index {
        tool = tool.with_semantic_index(index);
    }
    let mut runner = TurnRunner::new(provider, strategy, profile, context, pad, store, state, config);
    let _registered =
        runner
            .with_native_tool(Arc::new(tool))
            .map_err(|error| ToolsetsError::InvalidToolset {
                name: "skill".to_owned(),
                reason: "the runner refused the skill tool",
                detail: error.to_string(),
            })?;
    if let Some(cell) = edits {
        let _wired = runner.with_session_edits(cell);
    }
    seat_in_runner(&mut runner, common)?;
    emit_omissions(&sink, &clock, &id, &omitted);
    Ok(runner)
}

/// Installs the facade's inbox in the mounted runner, attaches its timer source once, and installs the harvest hook
/// called before every save (`miryad-org/lymaille#32`, `agent-sessions/delegation#AC-12`).
fn seat_in_runner<P, C, S>(runner: &mut TurnRunner<P, C, S>, common: &Common) -> Result<(), ToolsetsError>
where
    P: InferenceProvider,
    C: CompactionStrategy,
    S: SessionStore,
{
    let _installed = runner.with_inbox(common.inbox.clone());
    let Some(events) = &common.events else {
        return Ok(());
    };
    let watchers = Arc::clone(&events.watchers);
    let timers = Arc::clone(&events.timers);
    let _hook = runner.with_before_save(Arc::new(move |state: &mut SessionState| {
        state.set_watchers(watchers.to_values());
        state.set_timers(timers.to_values());
    }));
    attach_once(events, &common.attached).map_err(|error| ToolsetsError::InvalidToolset {
        name: "timer".to_owned(),
        reason: "the timer source could not be attached to the event hub",
        detail: error.to_string(),
    })
}

/// Seats the delegation state into `state`: the watcher set and the timer source harvest themselves into it
/// (`miryad-org/lymaille#32`).
fn harvest_into(common: &Common, state: &mut SessionState) {
    if let Some(events) = &common.events {
        state.set_watchers(events.watchers.to_values());
        state.set_timers(events.timers.to_values());
    }
}

/// The toolsets the session runs: the ones of the provided list whose name the selection of the context and of the
/// definition keeps.
fn select<P, S>(parts: &Parts<P, S>) -> Vec<Toolset> {
    let names = select_toolsets(&parts.context, &parts.definition);
    let chosen: BTreeSet<&str> = names.names().iter().map(String::as_str).collect();
    parts
        .toolsets
        .iter()
        .filter(|toolset| chosen.contains(toolset.name()))
        .cloned()
        .collect()
}

/// The generic defaults of the selected toolsets, as `(toolset, parameter, value)`, for the resolution.
fn defaults(selected: &[Toolset]) -> Vec<(String, String, Value)> {
    selected
        .iter()
        .flat_map(|toolset| {
            toolset
                .params()
                .iter()
                .filter_map(|(name, declaration)| {
                    declaration
                        .default()
                        .cloned()
                        .map(|value| (toolset.name().to_owned(), name.clone(), value))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Refuses the mount when the context leaves a gap: every gap with the lookup gate, the role gaps alone without it.
fn check<P, S>(parts: &Parts<P, S>, selected: &[Toolset]) -> Result<(), ToolsetsError> {
    let gaps = if let Some(gate) = &parts.gate {
        check_context(&parts.context, selected, gate)?
    } else {
        let no_type = |_name: &str| Option::<ContextType>::None;
        check_context(&parts.context, selected, &no_type)?
    };
    let with_gate = parts.gate.is_some();
    let issues: Vec<String> = gaps
        .iter()
        .filter(|gap| with_gate || gap.context_type().is_none())
        .map(ToString::to_string)
        .collect();
    if issues.is_empty() {
        return Ok(());
    }
    Err(ToolsetsError::Incompatible { issues })
}

/// The modules of the session table that need host equipment they do not get and that are not withdrawn, in the order
/// of the table. Nothing is mounted while the list is not empty.
fn unequipped<P, S>(parts: &Parts<P, S>, state: &SessionState, common: &Common) -> Vec<String> {
    let table = native_modules(
        parts.definition.kind(),
        state.parent().is_some(),
        parts.memory.contains_key(&MemoryLevel::Shared),
    );
    table
        .iter()
        .filter(|module| !parts.withdrawn.contains(module.name()))
        .filter(|module| !equipped(parts, module, common))
        .map(|module| module.name().to_owned())
        .collect()
}

/// Whether the host gave the equipment a module of the table needs; `todo` and `session` need none. The equipment of
/// `watch` is the event trio of the host: without `with_events`, the module is unequipped unless it is withdrawn
/// (`agent-sessions/delegation#FR-16`). A `user` or `shared` Memory level also needs its role bound to a non-blank
/// reference in the context (`agent-sessions/session#DEC-2`), unless the host gives its own scopes with
/// [`SessionHost::with_memory_scopes`]: then only the store counts (`miryad-org/lymaille#29`).
fn equipped<P, S>(parts: &Parts<P, S>, module: &NativeModule, common: &Common) -> bool {
    match module {
        NativeModule::Todo | NativeModule::Session => true,
        NativeModule::Watch => common.events.is_some(),
        NativeModule::MemorySession => parts.memory.contains_key(&MemoryLevel::Session),
        NativeModule::MemoryShared => {
            parts.memory.contains_key(&MemoryLevel::Shared)
                && (parts.memory_scopes.is_some() || role_bound(&parts.context, "shared"))
        }
        NativeModule::MemoryUser(_) => {
            parts.memory.contains_key(&MemoryLevel::User)
                && (parts.memory_scopes.is_some() || role_bound(&parts.context, "user"))
        }
        NativeModule::Delegate => parts.delegate.is_some(),
        NativeModule::Result => parts.collector.is_some(),
        NativeModule::ToolsetBuilder => parts.builder.is_some(),
        NativeModule::Contexts | NativeModule::Sessions | NativeModule::Inspect => parts.config.is_some(),
    }
}

/// Whether the context binds the role to a reference that is not blank. The scope of a `user` or `shared` level is built on
/// that reference: a blank one would merge the Memories of every user.
fn role_bound(context: &ToolsetContext, role: &str) -> bool {
    context
        .role_references()
        .iter()
        .any(|(name, reference)| name == role && !reference.trim().is_empty())
}

/// The presented toolsets: the ones the presentation of the assembly names, each taken at its first occurrence in the
/// selection. The set-aside toolsets are not named there, so they never reach the prompt nor the skill tool.
fn presented_toolsets(selected: &[Toolset], presentation: &Presentation) -> Vec<Toolset> {
    let named: BTreeSet<&str> = presentation
        .toolsets()
        .iter()
        .map(PresentedToolset::name)
        .collect();
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    selected
        .iter()
        .filter(|toolset| named.contains(toolset.name()) && seen.insert(toolset.name()))
        .cloned()
        .collect()
}

/// The toolsets the assembly sets aside, as `(name, reason)`, in the order of the failures. The name is read from
/// [`ToolsetsError::InvalidToolset`], which assembly always returns; any other failure keeps its text as the name.
fn omissions(failures: &[ToolsetsError]) -> Vec<(String, String)> {
    failures
        .iter()
        .map(|failure| {
            let name = if let ToolsetsError::InvalidToolset { name, .. } = failure {
                name.clone()
            } else {
                failure.to_string()
            };
            (name, failure.to_string())
        })
        .collect()
}

/// Emits one `ToolsetOmitted` per set-aside toolset on the sink of the session, at the instant of the clock given.
fn emit_omissions(
    sink: &Arc<dyn EventSink>,
    clock: &Arc<dyn Clock>,
    id: &SessionId,
    omitted: &[(String, String)],
) {
    for (toolset, reason) in omitted {
        let kind = EventKind::ToolsetOmitted {
            toolset: toolset.clone(),
            reason: reason.clone(),
        };
        sink.emit(Event::new(id.clone(), clock.now(), kind));
    }
}

/// The scratchpad limits of the session: the sandbox of the definition over the library defaults.
fn sandbox_limits(definition: &AgentDefinition) -> ScratchpadLimits {
    let base = ScratchpadLimits::new();
    let Some(sandbox) = definition.sandbox() else {
        return base;
    };
    let mut limits = base.with_render_cap_chars(sandbox.render_cap_chars());
    limits = sized(
        limits,
        sandbox.max_string_bytes(),
        ScratchpadLimits::with_max_string_bytes,
    );
    limits = sized(
        limits,
        sandbox.max_array_len(),
        ScratchpadLimits::with_max_array_len,
    );
    limits = sized(limits, sandbox.max_map_len(), ScratchpadLimits::with_max_map_len);
    limits
}

/// Applies one sized sandbox limit, keeping the default when the declaration is absent or unsized.
fn sized(
    limits: ScratchpadLimits,
    declared: Option<u64>,
    apply: fn(ScratchpadLimits, usize) -> Option<ScratchpadLimits>,
) -> ScratchpadLimits {
    declared
        .and_then(|bytes| usize::try_from(bytes).ok())
        .and_then(|size| apply(limits, size))
        .unwrap_or(limits)
}

/// The turn configuration of the mounted runner: the host elements given by the chained setters, the session clock,
/// redactor and sink, and a budget derived from the profile when the host gave none.
fn turn_config<P, S>(parts: &mut Parts<P, S>, limits: &ScratchpadLimits) -> TurnConfig {
    let budget = parts.budget.take().unwrap_or_else(|| {
        Budget::new(
            parts.profile.context_size(),
            DEFAULT_PROMPT_TOKENS,
            parts.profile.max_response(),
            u64::try_from(limits.render_cap_chars()).unwrap_or(u64::MAX),
        )
    });
    let mut config = TurnConfig::new(
        Arc::clone(&parts.clock),
        (*parts.redactor).clone(),
        Arc::clone(&parts.sink),
        parts.cancel.clone(),
        budget,
    );
    if let Some(overrun) = parts.overrun {
        config = config.with_overrun(overrun);
    }
    if let Some(max_steps) = parts.max_steps.take() {
        config = config.with_max_steps(max_steps);
    }
    if let Some(turn_lock) = parts.turn_lock.take() {
        config = config.with_turn_lock(turn_lock);
    }
    config
}

/// The scopes of the session Memory levels: built on the user and shared role references of the context, the default
/// convention; the function of [`SessionHost::with_memory_scopes`] replaces it when the host gives one
/// (`miryad-org/lymaille#29`).
fn scopes_for(context: &ToolsetContext, id: &SessionId) -> MemoryScopes {
    let references = context.role_references();
    let reference = |role: &str| {
        references
            .iter()
            .find(|(name, _)| name == role)
            .map_or("", |(_, found)| found.as_str())
    };
    MemoryScopes::new(reference("user"), reference("shared"), id)
}

/// Registers one Rhai module under its table name, in a mount registration.
fn register_module(builder: EngineBuilder, name: &'static str, module: Module) -> EngineBuilder {
    builder.with_registration(move |engine| {
        let _module = engine.register_static_module(name, Shared::new(module));
        Ok(())
    })
}

/// Registers the module of one Memory level when its store was given. A missing store is refused at mount, unless the
/// module is withdrawn; a withdrawn module is skipped by the caller.
fn mount_memory<P, S>(
    builder: EngineBuilder,
    parts: &mut Parts<P, S>,
    level: MemoryLevel,
    access: MemoryAccess,
    state: &SessionState,
) -> EngineBuilder {
    let Some(factory) = parts.memory.remove(&level) else {
        return builder;
    };
    let scopes = match &parts.memory_scopes {
        Some(provide) => provide(&parts.context, state.id()),
        None => scopes_for(&parts.context, state.id()),
    };
    register_module(builder, memory_module_name(level), factory(scopes, access))
}

/// Mounts one table module from its equipment, already checked at mount: registered when the equipment is there.
fn option_module(builder: EngineBuilder, name: &'static str, module: Option<Module>) -> EngineBuilder {
    match module {
        Some(module) => register_module(builder, name, module),
        None => builder,
    }
}

/// Runs one host registration (the builder or the configuration stores), when its equipment was given.
fn option_registration(builder: EngineBuilder, taken: Option<Registration>, id: &SessionId) -> EngineBuilder {
    let Some(registration) = taken else {
        return builder;
    };
    let id = id.clone();
    builder.with_registration(move |engine| registration(id.clone(), engine))
}

/// The session metadata of the presented toolsets only: their names and descriptions, and the names of their skills.
/// The omitted toolsets are never named to the model.
fn presented_meta(meta: &SessionMeta, presented: &[Toolset]) -> SessionMeta {
    meta.clone().with_presentation(
        presented
            .iter()
            .map(|toolset| (toolset.name().to_owned(), toolset.description().to_owned()))
            .collect(),
        presented
            .iter()
            .flat_map(|toolset| toolset.skills().keys().cloned())
            .collect(),
    )
}

/// The skills of the selected toolsets, each with its toolset, for the `skill` tool.
fn presented_skills(selected: &[Toolset]) -> Vec<(String, Skill)> {
    selected
        .iter()
        .flat_map(|toolset| {
            toolset
                .skills()
                .values()
                .cloned()
                .map(|skill| (toolset.name().to_owned(), skill))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The engine of a mount and the edits cell of its `session` module, when that module was mounted.
type Mounted = (Arc<ScratchpadEngine>, Option<Arc<SessionEdits>>);

/// Mounts the engine of the session: the exact native modules of the nature table, less the withdrawn ones, beside the
/// presentation of the toolsets, with `session_context()` registered. The equipment was checked before, so a module
/// that is not withdrawn finds its equipment here. Returns the shared engine and the edits
/// cell when the `session` module was mounted.
#[expect(
    clippy::too_many_arguments,
    reason = "the engine build of src/host.sdd hands six distinct collaborators of one session: the parts, the presentation, the resolved context, the state, the limits and the event trio"
)]
fn build_engine<P, S>(
    parts: &mut Parts<P, S>,
    presentation: Presentation,
    resolved: &ResolvedContext,
    state: &SessionState,
    limits: &ScratchpadLimits,
    events: Option<&Events>,
) -> Result<Mounted, ToolsetsError> {
    let table = native_modules(
        parts.definition.kind(),
        state.parent().is_some(),
        parts.memory.contains_key(&MemoryLevel::Shared),
    );
    let mut builder = ScratchpadEngine::builder(*limits, presentation).with_registration(
        session_context_registration(resolved.clone(), Arc::clone(&parts.redactor)),
    );
    let mut edits = None;
    for module in table {
        let name = module.name();
        if parts.withdrawn.contains(name) {
            continue;
        }
        builder = match module {
            NativeModule::Todo => register_module(
                builder,
                name,
                todo_module(
                    TodoList::new(),
                    state.id().clone(),
                    Arc::clone(&parts.sink),
                    Arc::clone(&parts.clock),
                ),
            ),
            NativeModule::MemorySession => mount_memory(
                builder,
                parts,
                MemoryLevel::Session,
                MemoryAccess::ReadWrite,
                state,
            ),
            NativeModule::MemoryShared => mount_memory(
                builder,
                parts,
                MemoryLevel::Shared,
                MemoryAccess::ReadWrite,
                state,
            ),
            NativeModule::MemoryUser(access) => {
                mount_memory(builder, parts, MemoryLevel::User, access, state)
            }
            NativeModule::Delegate => {
                let cancel = parts.cancel.clone();
                option_module(
                    builder,
                    name,
                    parts.delegate.take().map(|factory| factory(cancel)),
                )
            }
            NativeModule::Watch => option_module(builder, name, mount_watch(parts, events)),
            NativeModule::Result => option_module(builder, name, parts.collector.take().map(result_module)),
            NativeModule::Session => {
                let cell = Arc::new(SessionEdits::new());
                edits = Some(Arc::clone(&cell));
                let title = state.title().map(ToOwned::to_owned);
                register_module(builder, name, session_module(cell, move || title.clone()))
            }
            NativeModule::ToolsetBuilder => option_registration(builder, parts.builder.take(), state.id()),
            NativeModule::Contexts | NativeModule::Sessions | NativeModule::Inspect => {
                option_registration(builder, parts.config.take(), state.id())
            }
        };
    }
    let engine = builder.build().map_err(|error| ToolsetsError::InvalidToolset {
        name: "session engine".to_owned(),
        reason: "the session engine failed to build",
        detail: error.to_string(),
    })?;
    Ok((Arc::new(engine), edits))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::Duration;

    use serde_json::{Value, json};
    use vynil_core::Semver;

    use crate::agents::{
        AgentDefinition, AgentKind, InMemoryCatalog, InferenceError, InferenceResponse, ModelProfile,
        ProviderSummarizer, ScriptedProvider,
    };
    use crate::clock::{ManualClock, Timestamp};
    use crate::context::DefaultStrategy;
    use crate::delegation::{
        DelegationError, DelegationResult, EventHub, LaunchRequest, ResultCollector, RunRegistry,
        SubagentLauncher, SubagentOutcome, Timer, TimerSource, WatchSettings, Watcher, WatcherAction,
        WatcherSet,
    };
    use crate::host::SessionHost;
    use crate::modules::{
        InMemoryMemoryStore, McpNotification, Memory, MemoryLevel, MemoryScope, MemoryScopes,
        MemoryStore as _, ScriptedConnector,
    };
    use crate::runtime::{RHAI_PAD_TOOL, restore_session};
    use crate::scratchpad::{Capabilities, Presentation, ScratchpadEngine, ScratchpadLimits};
    use crate::session::{
        AgentRef, BoundaryKind, CancelHandle, Event, EventKind, Message, Provenance, RecordingSink, Redactor,
        SessionId, SessionKind, SessionResult, SessionState, SessionStore,
    };
    use crate::toolsets::{
        ConfigStores, ContextLevel, DraftEntry, DraftKind, DraftStore, InMemoryToolsets, ParamDecl, RoleDecl,
        ScriptError, SessionFilter, SessionIndex, SessionMeta, Skill, Toolset, ToolsetContext, ToolsetsError,
        ToolsetsResult,
    };

    type Strategy = DefaultStrategy<ProviderSummarizer<Arc<ScriptedProvider>>>;
    type Reply = Result<InferenceResponse, InferenceError>;

    /// The prompt names the presented toolsets and their skills, so that a leak of an omitted toolset shows in it.
    const LISTING_TEMPLATE: &str = "Toolsets: {{#each session.toolsets}}[{{name}}]{{/each}} Skills: {{#each session.skills}}[{{this}}]{{/each}}.";

    /// The rendered prompt names the skills and the context, and keeps no braces of the template.
    const TEMPLATE: &str =
        "Skills: {{#each session.skills}}[{{this}}]{{/each}} Cluster: {{context.params.cluster}}.";

    /// A script that renders the presented modules of kind `module`, sorted and comma-joined.
    const MODULES_SCRIPT: &str = "fmt_text(fmt_pluck(modules().filter(|m| m.kind == \"module\"), \"name\"))";

    /// The JSON array of names a mounted module script rendered, as sorted strings.
    fn names(text: &str) -> Vec<String> {
        let parsed: Vec<String> = serde_json::from_str(text.trim()).unwrap_or_else(|error| {
            panic!("the script must render a JSON array of names, got {text}: {error}")
        });
        let mut sorted = parsed;
        sorted.sort();
        sorted
    }

    const RENDER_CAP: u64 = 10_000;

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

    fn run_script(id: &str, script: &str) -> Reply {
        call_pad(id, json!({"script": script}))
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "test helper: scripted replies are results"
    )]
    fn call_pad(id: &str, arguments: Value) -> Reply {
        Ok(InferenceResponse::new(
            Message::assistant("", None, vec![crate::ToolCall::new(id, RHAI_PAD_TOOL, arguments)]),
            None,
        ))
    }

    #[expect(
        clippy::unnecessary_wraps,
        reason = "test helper: scripted replies are results"
    )]
    fn call_skill(id: &str, arguments: Value) -> Reply {
        Ok(InferenceResponse::new(
            Message::assistant("", None, vec![crate::ToolCall::new(id, "skill", arguments)]),
            None,
        ))
    }

    fn profile() -> crate::ResolvedProfile {
        ModelProfile::new("profile-a".to_owned(), "prov".to_owned(), "model".to_owned())
            .with_context_size(100_000)
            .resolve(None)
            .expect("the profile resolves")
    }

    fn version() -> Semver {
        Semver::parse("1.0.0").expect("a sample version must parse")
    }

    /// The `deploy` toolset: one parameter with a default, and the skill `ship`.
    fn deploy_toolset() -> Toolset {
        Toolset::new(
            "deploy".to_owned(),
            "the toolset deploy".to_owned(),
            version(),
            "fn one() { 1 }".to_owned(),
        )
        .expect("a valid toolset builds")
        .with_param(
            ParamDecl::new("namespace".to_owned(), json!({"type": "string"})).with_default(json!("k8s")),
        )
        .expect("a fresh parameter is accepted")
        .with_skill(
            Skill::new(
                "ship".to_owned(),
                "ships the deploy".to_owned(),
                "Ship it.\n".to_owned(),
            )
            .expect("a valid skill builds"),
        )
        .expect("a fresh skill is accepted")
    }

    /// The `ops` toolset: the skill `deploy` with the annex document `queries`.
    fn ops_toolset() -> Toolset {
        Toolset::new(
            "ops".to_owned(),
            "the toolset ops".to_owned(),
            version(),
            "fn ping() { `pong` }".to_owned(),
        )
        .expect("a valid toolset builds")
        .with_skill(
            Skill::new(
                "deploy".to_owned(),
                "deploys the pods".to_owned(),
                "Deploy the app.\n".to_owned(),
            )
            .expect("a valid skill builds")
            .with_annex("queries".to_owned(), "PromQL text".to_owned())
            .expect("a valid annex builds"),
        )
        .expect("a fresh skill is accepted")
    }

    fn context_with(cluster: &str, toolset_names: &[&str]) -> ToolsetContext {
        let mut context =
            ToolsetContext::new("ctx".to_owned(), ContextLevel::Session).expect("a context builds");
        for name in toolset_names {
            context = context
                .with_toolset((*name).to_owned())
                .expect("a toolset name is accepted");
        }
        context
            .with_parameter("cluster".to_owned(), json!(cluster))
            .expect("a plain parameter is accepted")
            .with_role("user".to_owned(), "sebastien".to_owned())
            .expect("a role is accepted")
            .with_role("shared".to_owned(), "company".to_owned())
            .expect("a role is accepted")
    }

    fn meta_for(definition: &AgentDefinition, toolsets: &[Toolset]) -> SessionMeta {
        SessionMeta::new(
            definition.id().to_owned(),
            "0".to_owned(),
            toolsets
                .iter()
                .map(|toolset| (toolset.name().to_owned(), toolset.description().to_owned()))
                .collect(),
            toolsets
                .iter()
                .flat_map(|toolset| toolset.skills().keys().cloned())
                .collect(),
            None,
        )
    }

    fn state_for(session: &str, kind: AgentKind, parent: Option<&str>) -> SessionState {
        let id = SessionId::new(session).expect("a session identifier");
        let state = SessionState::new(
            id,
            AgentRef::new("main-agent", "fp-1"),
            "ctx",
            BTreeMap::from([("deploy".to_owned(), "1.0.0".to_owned())]),
            Timestamp::from_millis(0),
        )
        .with_kind(match kind {
            AgentKind::Work => SessionKind::Work,
            AgentKind::Config => SessionKind::Config,
            AgentKind::Sub => SessionKind::Sub,
        });
        match parent {
            Some(name) => state
                .with_parent(SessionId::new(name).expect("a parent identifier"))
                .expect("the parent is accepted"),
            None => state,
        }
    }

    /// The launcher the tests give to a work registry: it is never launched in these tests.
    struct RefusingLauncher;

    impl SubagentLauncher for RefusingLauncher {
        fn launch(&self, _request: LaunchRequest) -> impl Future<Output = DelegationResult<SubagentOutcome>> {
            std::future::ready(Err(DelegationError::Launch))
        }
    }

    /// A store of states kept as JSON text, shareable between the hosts of one restore.
    #[derive(Clone, Default)]
    struct SharedStore(Arc<Mutex<BTreeMap<SessionId, String>>>);

    impl SessionStore for SharedStore {
        fn load(&self, id: &SessionId) -> impl Future<Output = SessionResult<Option<SessionState>>> + Send {
            let found = self
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(id)
                .cloned();
            async move { found.map(|text| SessionState::from_json(&text)).transpose() }
        }

        fn save(&self, state: &SessionState) -> impl Future<Output = SessionResult<()>> + Send {
            let written = state.to_json();
            let store = Arc::clone(&self.0);
            let id = state.id().clone();
            async move {
                let text = written?;
                let _previous = store
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(id, text);
                Ok(())
            }
        }
    }

    /// No draft is ever read or written by the tests.
    struct NoDrafts;

    impl DraftStore for NoDrafts {
        fn list_drafts(&self) -> impl Future<Output = ToolsetsResult<Vec<DraftEntry>>> + Send {
            std::future::ready(Ok(Vec::new()))
        }

        fn delete_draft(
            &self,
            _kind: DraftKind,
            _name: &str,
        ) -> impl Future<Output = ToolsetsResult<bool>> + Send {
            std::future::ready(Ok(false))
        }

        fn put_type_draft(
            &self,
            _context_type: &crate::ContextType,
        ) -> impl Future<Output = ToolsetsResult<()>> + Send {
            std::future::ready(Ok(()))
        }

        fn get_type_draft(
            &self,
            _name: &str,
        ) -> impl Future<Output = ToolsetsResult<Option<crate::ContextType>>> + Send {
            std::future::ready(Ok(None))
        }
    }

    struct NoIndex;

    impl SessionIndex for NoIndex {
        fn list(
            &self,
            _filter: &SessionFilter,
        ) -> impl Future<Output = SessionResult<Vec<SessionId>>> + Send {
            std::future::ready(Ok(Vec::new()))
        }

        fn script_errors(
            &self,
            _id: &SessionId,
        ) -> impl Future<Output = SessionResult<Vec<ScriptError>>> + Send {
            std::future::ready(Ok(Vec::new()))
        }
    }

    /// One mounted host and the handles the test keeps on what it owns.
    struct Rig {
        store: SharedStore,
        provider: Arc<ScriptedProvider>,
        sink: Arc<RecordingSink>,
        host: SessionHost<Arc<ScriptedProvider>, Strategy, SharedStore>,
    }

    /// A host for each nature, with the whole equipment its native module table demands.
    fn rig(
        kind: AgentKind,
        session: &str,
        toolsets: Vec<Toolset>,
        context: ToolsetContext,
        script: Vec<Reply>,
    ) -> Rig {
        rig_with_template(kind, session, toolsets, context, script, TEMPLATE)
    }

    /// The same host as [`rig`], over the given prompt template.
    #[expect(
        clippy::too_many_arguments,
        reason = "test helper: the rig of `rig` plus the prompt template"
    )]
    fn rig_with_template(
        kind: AgentKind,
        session: &str,
        toolsets: Vec<Toolset>,
        context: ToolsetContext,
        script: Vec<Reply>,
        template: &str,
    ) -> Rig {
        let mut definition = AgentDefinition::new("main-agent".to_owned(), kind, template.to_owned());
        if kind == AgentKind::Work {
            definition = definition.with_delegable(vec!["worker".to_owned()]);
        }
        let store = SharedStore::default();
        let provider = Arc::new(ScriptedProvider::new(script));
        let clock_dyn: Arc<dyn crate::Clock> = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let sink = Arc::new(RecordingSink::new());
        let sink_dyn: Arc<dyn crate::EventSink> = Arc::<RecordingSink>::clone(&sink);
        let meta = meta_for(&definition, &toolsets);
        let host = SessionHost::new(
            definition,
            context,
            meta,
            toolsets,
            Capabilities::compiled(),
            store.clone(),
            Arc::clone(&provider),
            profile(),
            Arc::clone(&clock_dyn),
            Arc::clone(&sink_dyn),
            Arc::new(Redactor::new()),
        )
        .with_memory_store(MemoryLevel::Session, Arc::new(InMemoryMemoryStore::new()))
        .with_memory_store(MemoryLevel::User, Arc::new(InMemoryMemoryStore::new()));
        let host = match kind {
            AgentKind::Work => {
                let registry = RunRegistry::new(
                    Arc::new(RefusingLauncher),
                    BTreeMap::from([("worker".to_owned(), (json!({"type": "object"}), 0))]),
                    Arc::clone(&sink_dyn),
                    Arc::clone(&clock_dyn),
                    Arc::new(EventHub::new()),
                    SessionId::new(session).expect("a session identifier"),
                )
                .expect("the registry accepts its declared sub-agents");
                host.with_delegate(Arc::new(registry))
                    // The equipment of `watch` is the event trio: the rig gives one, empty, so the work table
                    // mounts whole in every work session of these tests.
                    .with_events(
                        Arc::new(EventHub::new()),
                        Arc::new(WatcherSet::new()),
                        Arc::new(TimerSource::new()),
                    )
            }
            AgentKind::Config => host
                .with_toolset_builder(InMemoryToolsets::new(RENDER_CAP), NoDrafts)
                .with_config_stores(
                    ConfigStores::new(
                        InMemoryCatalog::new(),
                        InMemoryToolsets::new(RENDER_CAP),
                        InMemoryToolsets::new(RENDER_CAP),
                        InMemoryToolsets::new(RENDER_CAP),
                    ),
                    NoIndex,
                    store.clone(),
                ),
            AgentKind::Sub => {
                let collector = ResultCollector::new("worker", &json!({"type": "object"}), 0)
                    .expect("a collector builds");
                host.with_result(Arc::new(collector))
            }
        };
        Rig {
            store,
            provider,
            sink,
            host,
        }
    }

    fn tool_names(tools: &[Value]) -> Vec<String> {
        tools
            .iter()
            .filter_map(|tool| tool.get("name").and_then(Value::as_str))
            .map(str::to_owned)
            .collect()
    }

    fn tool_results(
        runner: &crate::TurnRunner<Arc<ScriptedProvider>, Strategy, SharedStore>,
    ) -> Vec<(String, String)> {
        runner
            .state()
            .history()
            .messages()
            .iter()
            .filter_map(|message| match message {
                Message::ToolResult { tool, content, .. } => Some((tool.clone(), content.clone())),
                Message::System { .. }
                | Message::User { .. }
                | Message::Assistant { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .collect()
    }

    async fn run(
        runner: &mut crate::TurnRunner<Arc<ScriptedProvider>, Strategy, SharedStore>,
        text: &str,
    ) -> crate::TurnOutput {
        runner
            .run_turn(text, &CancelHandle::new())
            .await
            .expect("the turn must run")
    }

    // --- Scenario: une session montée par la façade est complète pour chaque nature ------------------------------

    /// A work session announces both tools, renders its prompt and mounts exactly the work table.
    #[tokio::test(flavor = "multi_thread")]
    async fn work_session_is_complete() {
        let rig = rig(
            AgentKind::Work,
            "t-work",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![run_script("c1", MODULES_SCRIPT), say("done")],
        );
        let mut runner = rig
            .host
            .runner(state_for("t-work", AgentKind::Work, None))
            .expect("the mount succeeds");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done", "the scripted turn ends on its answer");
        let requests = rig.provider.requests();
        assert_eq!(
            tool_names(requests.first().expect("one request").tools()),
            vec![RHAI_PAD_TOOL.to_owned(), "skill".to_owned()],
            "the request announces the pad tool and the skill tool"
        );
        let prompt = requests.first().expect("one request").system_prompt();
        assert_eq!(
            prompt, "Skills: [ship] Cluster: prod.",
            "the prompt is the rendered template"
        );
        assert!(!prompt.contains("{{"), "no raw template brace reaches the model");
        let (_, modules) = tool_results(&runner).into_iter().next().expect("a script result");
        assert_eq!(
            names(&modules),
            [
                "delegate",
                "deploy",
                "memory_session",
                "memory_user",
                "session",
                "todo",
                "watch"
            ],
            "the mounted modules are exactly the work table beside the toolset, got {modules}"
        );
    }

    /// A configuration session mounts exactly the configuration table, builder stores provided.
    #[tokio::test(flavor = "multi_thread")]
    async fn config_session_is_complete() {
        let rig = rig(
            AgentKind::Config,
            "t-config",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![run_script("c1", MODULES_SCRIPT), say("done")],
        );
        let mut runner = rig
            .host
            .runner(state_for("t-config", AgentKind::Config, None))
            .expect("the mount succeeds");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done");
        let (_, modules) = tool_results(&runner).into_iter().next().expect("a script result");
        assert_eq!(
            names(&modules),
            [
                "contexts",
                "deploy",
                "inspect",
                "memory_session",
                "memory_user",
                "session",
                "sessions",
                "todo",
                "toolset_builder"
            ],
            "the mounted modules are exactly the configuration table beside the toolset, got {modules}"
        );
    }

    /// A sub-agent with a parent mounts exactly the sub-agent table, collector provided.
    #[tokio::test(flavor = "multi_thread")]
    async fn sub_session_is_complete() {
        let rig = rig(
            AgentKind::Sub,
            "t-sub",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![run_script("c1", MODULES_SCRIPT), say("done")],
        );
        let mut runner = rig
            .host
            .runner(state_for("t-sub", AgentKind::Sub, Some("t-parent")))
            .expect("the mount succeeds");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done");
        let (_, modules) = tool_results(&runner).into_iter().next().expect("a script result");
        assert_eq!(
            names(&modules),
            [
                "deploy",
                "memory_session",
                "memory_user",
                "result",
                "session",
                "todo"
            ],
            "the mounted modules are exactly the sub-agent table beside the toolset, got {modules}"
        );
    }

    // --- Scenario: session_context répond dans une session montée ------------------------------------------------

    #[tokio::test(flavor = "multi_thread")]
    async fn session_context_answers_in_a_mounted_session() {
        let rig = rig(
            AgentKind::Work,
            "t-context",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![run_script("c1", "session_context()"), say("done")],
        );
        let mut runner = rig
            .host
            .runner(state_for("t-context", AgentKind::Work, None))
            .expect("the mount succeeds");
        let output = run(&mut runner, "go").await;
        assert!(
            matches!(output.outcome(), crate::Outcome::Valid),
            "the turn must end valid, got {:?}",
            output.outcome()
        );
        let (_, content) = tool_results(&runner).into_iter().next().expect("a script result");
        assert!(
            content.contains("cluster") && content.contains("prod"),
            "the shared parameters answer: {content}"
        );
        assert!(
            content.contains("k8s"),
            "the resolved toolset parameters answer: {content}"
        );
    }

    // --- Scenario: chaque élément cité par le skill intégré répond ------------------------------------------------

    #[expect(
        clippy::too_many_lines,
        reason = "one scenario: every element the built-in skill cites is scripted and asserted in one turn"
    )]
    #[tokio::test(flavor = "multi_thread")]
    async fn every_element_cited_by_the_builtin_skill_answers() {
        let script = vec![
            call_skill("a1", json!({})),
            call_skill("a2", json!({"name": "deploy"})),
            call_skill("a3", json!({"name": "deploy", "document": "queries"})),
            call_skill("a4", json!({"name": "rhai-pad"})),
            run_script("p1", "vars()"),
            run_script("p2", "fmt_text(fmt_pluck(modules(), \"name\"))"),
            run_script("p3", "fmt_text(fmt_pluck(toolsets(), \"name\"))"),
            run_script("p4", "fmt_text(fmt_pluck(skills(), \"name\"))"),
            run_script("p5", "fmt_text(fmt_pluck(find(\"deploy\"), \"kind\"))"),
            run_script("p6", "rules()"),
            run_script("p7", "session_context().params.cluster"),
            run_script(
                "p8",
                "let names = [\"web\", \"api\"];\nfn label(name) { `pod-${name}` }\nnames.map(|n| label(n))",
            ),
            run_script(
                "p9",
                "names.push(\"db\");\nlet labels = names.map(|n| label(n));\nlabels",
            ),
            run_script("p10", "print(\"one\");\n2"),
            run_script("p11", "fmt_text(fmt_pluck(functions(\"global\"), \"path\"))"),
            run_script("p12", "fmt_text(fmt_pluck(functions(\"script\"), \"path\"))"),
            run_script("p13", "fmt_text(fmt_pluck(functions(\"ops\"), \"path\"))"),
            say("done"),
        ];
        let rig = rig(
            AgentKind::Work,
            "t-builtin",
            vec![ops_toolset()],
            context_with("prod", &["ops"]),
            script,
        );
        let mut runner = rig
            .host
            .runner(state_for("t-builtin", AgentKind::Work, None))
            .expect("the mount succeeds");
        let output = run(&mut runner, "go").await;
        assert!(
            matches!(output.outcome(), crate::Outcome::Valid),
            "the turn must end valid, got {:?}",
            output.outcome()
        );
        let results = tool_results(&runner);
        let texts: Vec<&str> = results.iter().map(|(_, text)| text.as_str()).collect();
        let (listing, deploy, annex, builtin) = (texts[0], texts[1], texts[2], texts[3]);
        assert!(
            listing.contains("deploy") && listing.contains("rhai-pad"),
            "the listing names both skills: {listing}"
        );
        assert!(
            deploy.contains("Deploy the app."),
            "the skill text answers: {deploy}"
        );
        assert_eq!(annex.trim(), "PromQL text", "the annex document answers");
        assert!(
            builtin.contains("rhai_pad"),
            "the built-in skill text answers: {builtin}"
        );
        assert_eq!(texts[4].trim(), "[]", "vars() answers on an empty scope");
        assert!(
            texts[5].contains("todo") && texts[5].contains("session"),
            "modules() names the mounted modules: {}",
            texts[5]
        );
        assert!(
            texts[6].contains("ops"),
            "toolsets() names the presented toolset: {}",
            texts[6]
        );
        assert!(
            texts[7].contains("deploy"),
            "skills() names the presented skill: {}",
            texts[7]
        );
        assert!(!texts[8].is_empty(), "find() answers: {}", texts[8]);
        assert!(
            texts[9].contains("Sandbox rules"),
            "rules() gives the sandbox rules: {}",
            texts[9]
        );
        assert_eq!(
            texts[10].trim().trim_matches('"'),
            "prod",
            "session_context() answers in a fn-visible way"
        );
        assert_eq!(
            texts[11].trim(),
            "[\"pod-web\",\"pod-api\"]",
            "the first example of the built-in skill answers as announced"
        );
        assert_eq!(
            texts[12].trim(),
            "[\"pod-web\",\"pod-api\",\"pod-db\"]",
            "the second example keeps the variable and the fn of the first"
        );
        assert_eq!(texts[13], "one\n2", "printed text comes back before the result");
        assert!(
            texts[14].contains("fmt_text"),
            "functions(\"global\") lists the built-in groups: {}",
            texts[14]
        );
        assert!(
            texts[15].contains("label"),
            "functions(\"script\") lists the fn the LLM defined in this session: {}",
            texts[15]
        );
        assert!(
            texts[16].contains("ping"),
            "functions(\"ops\") lists the functions of the named module: {}",
            texts[16]
        );
    }

    // --- Must: un module retiré n'est pas monté et n'est jamais cité au modèle ------------------------------------

    /// A work session mounted without `with_delegate`, the `delegate` module being withdrawn: it is absent of the
    /// engine, and nothing cites it to the model.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_withdrawn_delegate_is_absent_and_never_cited() {
        let definition = AgentDefinition::new("main-agent".to_owned(), AgentKind::Work, TEMPLATE.to_owned());
        let store = SharedStore::default();
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", MODULES_SCRIPT),
            say("done"),
        ]));
        let clock_dyn: Arc<dyn crate::Clock> = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let sink_dyn: Arc<dyn crate::EventSink> = Arc::new(RecordingSink::new());
        let toolsets = vec![deploy_toolset()];
        let meta = meta_for(&definition, &toolsets);
        let host = SessionHost::new(
            definition,
            context_with("prod", &["deploy"]),
            meta,
            toolsets,
            Capabilities::compiled(),
            store,
            Arc::clone(&provider),
            profile(),
            Arc::clone(&clock_dyn),
            Arc::clone(&sink_dyn),
            Arc::new(Redactor::new()),
        )
        .with_memory_store(MemoryLevel::Session, Arc::new(InMemoryMemoryStore::new()))
        .with_memory_store(MemoryLevel::User, Arc::new(InMemoryMemoryStore::new()));
        let mut runner = host
            .without_module("delegate")
            .without_module("watch")
            .runner(state_for("t-nodelegate", AgentKind::Work, None))
            .expect("the mount succeeds");
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.response(),
            "done",
            "the turn runs without the unequipped module"
        );
        let (_, modules) = tool_results(&runner).into_iter().next().expect("a script result");
        assert_eq!(
            names(&modules),
            ["deploy", "memory_session", "memory_user", "session", "todo"],
            "the delegate module of the work table is not mounted, got {modules}"
        );
        let requests = provider.requests();
        let request = requests.first().expect("one request");
        assert!(
            !request.system_prompt().contains("delegate"),
            "the rendered prompt cites no unmounted module: {}",
            request.system_prompt()
        );
        assert!(
            request
                .tools()
                .iter()
                .all(|tool| !tool.to_string().contains("delegate")),
            "no tool definition cites the unmounted module"
        );
    }

    // --- Scenario: un contexte qui ne satisfait pas les exigences refuse le montage --------------------------------

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unbound_required_role_refuses_the_mount() {
        let demanding = deploy_toolset()
            .with_role(RoleDecl::new("db".to_owned(), true))
            .expect("a fresh role is accepted");
        let rig = rig(
            AgentKind::Work,
            "t-gap",
            vec![demanding],
            context_with("prod", &["deploy"]),
            vec![say("never")],
        );
        let mounted = rig.host.runner(state_for("t-gap", AgentKind::Work, None));
        let error = mounted.expect_err("the mount must be refused");
        assert!(
            matches!(error, ToolsetsError::Incompatible { .. }),
            "the refusal is Incompatible, got {error}"
        );
    }

    // --- Scenario: la restauration par la façade apporte le contexte courant ---------------------------------------

    #[tokio::test(flavor = "multi_thread")]
    async fn restore_brings_the_current_context() {
        let first = rig(
            AgentKind::Work,
            "t-restore",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![say("one")],
        );
        let mut saved_runner = first
            .host
            .runner(state_for("t-restore", AgentKind::Work, None))
            .expect("the mount succeeds");
        let first_output = run(&mut saved_runner, "go").await;
        assert_eq!(first_output.response(), "one");
        let saved = saved_runner.state().clone();

        let plain = Arc::new(
            ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
                .build()
                .expect("a plain engine builds"),
        );
        let provenance = Provenance::new(
            saved.agent().fingerprint().to_owned(),
            saved.toolset_versions().clone(),
        );
        let restored = restore_session(&first.store, saved.id(), plain, &provenance)
            .await
            .expect("the session restores");

        let second = rig(
            AgentKind::Work,
            "t-restore",
            vec![deploy_toolset()],
            context_with("staging", &["deploy"]),
            vec![say("two")],
        );
        let mut restored_runner = second.host.restore_runner(restored).expect("the restore mounts");
        let restored_output = run(&mut restored_runner, "go").await;
        assert_eq!(restored_output.response(), "two");
        let requests = second.provider.requests();
        let prompt = requests.first().expect("one request").system_prompt();
        assert!(
            prompt.contains("staging"),
            "the request carries the re-rendered prompt: {prompt}"
        );
        let boundaries: Vec<BoundaryKind> = restored_runner
            .state()
            .segments()
            .iter()
            .map(crate::Segment::boundary)
            .collect();
        assert_eq!(
            boundaries.last().copied(),
            Some(BoundaryKind::Restore),
            "the changed context opens a Restore segment"
        );
    }

    // --- Scenario: ce que l'agent arme est persisté avec le tour -------------------------------------------------

    /// The parts a work test keeps on a host it equips itself: the store, the provider and the façade.
    type WorkRig = (
        SharedStore,
        Arc<ScriptedProvider>,
        SessionHost<Arc<ScriptedProvider>, Strategy, SharedStore>,
    );

    /// A work façade with the memory stores and the delegate module: everything the work table demands but the
    /// delegation equipment, which the caller adds with `with_events` or withdraws the module.
    fn work_host(session: &str, script: Vec<Reply>) -> WorkRig {
        let mut definition =
            AgentDefinition::new("main-agent".to_owned(), AgentKind::Work, TEMPLATE.to_owned());
        definition = definition.with_delegable(vec!["worker".to_owned()]);
        let store = SharedStore::default();
        let provider = Arc::new(ScriptedProvider::new(script));
        let clock_dyn: Arc<dyn crate::Clock> = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let sink_dyn: Arc<dyn crate::EventSink> = Arc::new(RecordingSink::new());
        let toolsets = vec![deploy_toolset()];
        let meta = meta_for(&definition, &toolsets);
        let host = SessionHost::new(
            definition,
            context_with("prod", &["deploy"]),
            meta,
            toolsets,
            Capabilities::compiled(),
            store.clone(),
            Arc::clone(&provider),
            profile(),
            Arc::clone(&clock_dyn),
            Arc::clone(&sink_dyn),
            Arc::new(Redactor::new()),
        )
        .with_memory_store(MemoryLevel::Session, Arc::new(InMemoryMemoryStore::new()))
        .with_memory_store(MemoryLevel::User, Arc::new(InMemoryMemoryStore::new()));
        let registry = RunRegistry::new(
            Arc::new(RefusingLauncher),
            BTreeMap::from([("worker".to_owned(), (json!({"type": "object"}), 0))]),
            Arc::clone(&sink_dyn),
            clock_dyn,
            Arc::new(EventHub::new()),
            SessionId::new(session).expect("a session identifier"),
        )
        .expect("the registry accepts its declared sub-agents");
        (store, provider, host.with_delegate(Arc::new(registry)))
    }

    /// A session equipped by `with_events`, whose scripted turn arms a watcher with `watch::on` and a timer with
    /// `watch::after`: the state saved at the end of the turn carries both, armed during the turn.
    #[tokio::test(flavor = "multi_thread")]
    async fn what_the_agent_armed_is_persisted_with_the_turn() {
        let (store, _provider, host) = work_host(
            "t-armed",
            vec![
                run_script(
                    "c1",
                    r#"watch::on("repondeur", "timer", "event.data.id == \"reveil\"", "Point")"#,
                ),
                run_script("c2", r#"watch::after("reveil", 120)"#),
                say("done"),
            ],
        );
        let watchers = Arc::new(WatcherSet::new());
        let timers = Arc::new(TimerSource::new());
        let host = host.with_events(
            Arc::new(EventHub::new()),
            Arc::clone(&watchers),
            Arc::clone(&timers),
        );
        let mut runner = host
            .runner(state_for("t-armed", AgentKind::Work, None))
            .expect("the mount succeeds");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done", "the scripted turn ends on its answer");
        let saved = store
            .load(&SessionId::new("t-armed").expect("a session identifier"))
            .await
            .expect("the store answers")
            .expect("the turn saved the state");
        assert!(
            !saved.watchers().is_empty(),
            "the watcher armed during the turn is persisted with it"
        );
        assert!(
            !saved.timers().is_empty(),
            "the timer armed during the turn is persisted with it"
        );
        assert_eq!(
            saved.watchers(),
            watchers.to_values(),
            "the saved state carries the watcher armed during the turn"
        );
        assert_eq!(
            saved.timers(),
            timers.to_values(),
            "the saved state carries the timer armed during the turn"
        );
    }

    // --- Scenario: sans événements, watch n'est pas équipé ----------------------------------------------------------

    /// A work session equipped with everything but `with_events` is refused: `watch` is unequipped. Withdrawn
    /// explicitly, the same session mounts.
    #[test]
    fn without_events_watch_is_unequipped() {
        let (_refused_store, _refused_provider, refused_facade) = work_host("t-nowatch", Vec::new());
        let error = refused_facade
            .runner(state_for("t-nowatch", AgentKind::Work, None))
            .expect_err("the mount must be refused: watch has no equipment");
        let ToolsetsError::Unequipped { modules } = &error else {
            panic!("the refusal must be Unequipped, got {error}");
        };
        assert_eq!(
            modules,
            &["watch".to_owned()],
            "watch is the only unequipped module of the work table"
        );
        let (_mounted_store, _mounted_provider, mounted_facade) = work_host("t-nowatch", Vec::new());
        assert!(
            mounted_facade
                .without_module("watch")
                .runner(state_for("t-nowatch", AgentKind::Work, None))
                .is_ok(),
            "the mount succeeds once watch is withdrawn"
        );
    }

    // --- Accepts: les réglages de with_watch sont ceux du module monté -----------------------------------------------

    /// The settings of `with_watch` are the ones the mounted module applies: `launch_on` exists only when the
    /// settings allow turn launches, and the defaults refuse it.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_watch_settings_reach_the_mounted_module() {
        const ARM: &str = r#"watch::launch_on("w1", "timer", "true", "Point")"#;
        let plain_watchers = Arc::new(WatcherSet::new());
        let (_plain_store, _plain_provider, plain_host) =
            work_host("t-settings", vec![run_script("c1", ARM), say("done")]);
        let plain_host = plain_host.with_events(
            Arc::new(EventHub::new()),
            Arc::clone(&plain_watchers),
            Arc::new(TimerSource::new()),
        );
        let mut plain_runner = plain_host
            .runner(state_for("t-settings", AgentKind::Work, None))
            .expect("the mount succeeds");
        let plain_output = run(&mut plain_runner, "go").await;
        assert_eq!(plain_output.response(), "done");
        assert!(
            plain_watchers.watchers().is_empty(),
            "without with_watch, the defaults refuse turn launches: launch_on placed nothing"
        );

        let tuned_watchers = Arc::new(WatcherSet::new());
        let (_tuned_store, _tuned_provider, tuned_host) =
            work_host("t-settings-tuned", vec![run_script("c1", ARM), say("done")]);
        let tuned_host = tuned_host
            .with_watch(WatchSettings::default().allow_turn_launch(true))
            .with_events(
                Arc::new(EventHub::new()),
                Arc::clone(&tuned_watchers),
                Arc::new(TimerSource::new()),
            );
        let mut tuned_runner = tuned_host
            .runner(state_for("t-settings-tuned", AgentKind::Work, None))
            .expect("the mount succeeds");
        let tuned_output = run(&mut tuned_runner, "go").await;
        assert_eq!(tuned_output.response(), "done");
        assert_eq!(
            tuned_watchers.watchers().len(),
            1,
            "with_watch granted the launch: the settings reached the mounted module"
        );
    }

    // --- Scenario: un module de la table sans équipement refuse le montage ----------------------------------------

    /// A host of the nature with the session store only: the rest of the equipment of the table is left to the test.
    fn bare_host(
        kind: AgentKind,
        toolsets: Vec<Toolset>,
        context: ToolsetContext,
        sink: Arc<RecordingSink>,
        provider: Arc<ScriptedProvider>,
    ) -> SessionHost<Arc<ScriptedProvider>, Strategy, SharedStore> {
        let definition = AgentDefinition::new("main-agent".to_owned(), kind, TEMPLATE.to_owned());
        let clock_dyn: Arc<dyn crate::Clock> = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let sink_dyn: Arc<dyn crate::EventSink> = sink;
        let meta = meta_for(&definition, &toolsets);
        SessionHost::new(
            definition,
            context,
            meta,
            toolsets,
            Capabilities::compiled(),
            SharedStore::default(),
            provider,
            profile(),
            clock_dyn,
            sink_dyn,
            Arc::new(Redactor::new()),
        )
        .with_memory_store(MemoryLevel::Session, Arc::new(InMemoryMemoryStore::new()))
    }

    /// A work session without the user memory store nor the delegate equipment is refused: both are named, in the
    /// order of the table, and nothing is emitted. The event trio equips `watch`, so the scenario's list is exactly
    /// the two modules the scenario names.
    #[test]
    fn a_table_module_without_equipment_refuses_the_mount() {
        let sink = Arc::new(RecordingSink::new());
        let host = bare_host(
            AgentKind::Work,
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            Arc::clone(&sink),
            Arc::new(ScriptedProvider::new(Vec::new())),
        )
        .with_events(
            Arc::new(EventHub::new()),
            Arc::new(WatcherSet::new()),
            Arc::new(TimerSource::new()),
        );
        let Err(error) = host.runner(state_for("t-unequipped", AgentKind::Work, None)) else {
            panic!("the mount must be refused: memory_user and delegate have no equipment");
        };
        let ToolsetsError::Unequipped { modules } = &error else {
            panic!("the refusal must be Unequipped, got {error}");
        };
        assert_eq!(
            modules,
            &["memory_user".to_owned(), "delegate".to_owned()],
            "every missing module is named, in the order of the table"
        );
        assert!(sink.events().is_empty(), "a refused mount emits nothing");
    }

    // --- Scenario: un niveau de mémoire sans rôle lié refuse le montage --------------------------------------------

    /// A context that binds the `user` and `shared` roles to the given references, each left unbound when `None`.
    fn context_for_roles(user: Option<&str>, shared: Option<&str>) -> ToolsetContext {
        let mut context = ToolsetContext::new("ctx".to_owned(), ContextLevel::Session)
            .expect("a context builds")
            .with_toolset("deploy".to_owned())
            .expect("a toolset name is accepted")
            .with_parameter("cluster".to_owned(), json!("prod"))
            .expect("a plain parameter is accepted");
        if let Some(reference) = user {
            context = context
                .with_role("user".to_owned(), reference.to_owned())
                .expect("a role is accepted");
        }
        if let Some(reference) = shared {
            context = context
                .with_role("shared".to_owned(), reference.to_owned())
                .expect("a role is accepted");
        }
        context
    }

    /// A context that binds the `shared` role, and the `user` role to the given reference when there is one.
    fn context_for_user(user: Option<&str>) -> ToolsetContext {
        context_for_roles(user, Some("company"))
    }

    /// A work host with the given context and user memory store, the session store and the delegate withdrawn.
    fn memory_host(
        context: ToolsetContext,
        users: Arc<InMemoryMemoryStore>,
        sink: Arc<RecordingSink>,
        provider: Arc<ScriptedProvider>,
    ) -> SessionHost<Arc<ScriptedProvider>, Strategy, SharedStore> {
        let definition = AgentDefinition::new("main-agent".to_owned(), AgentKind::Work, TEMPLATE.to_owned());
        let clock_dyn: Arc<dyn crate::Clock> = Arc::new(ManualClock::new(Timestamp::from_millis(0)));
        let sink_dyn: Arc<dyn crate::EventSink> = sink;
        let toolsets = vec![deploy_toolset()];
        let meta = meta_for(&definition, &toolsets);
        SessionHost::new(
            definition,
            context,
            meta,
            toolsets,
            Capabilities::compiled(),
            SharedStore::default(),
            provider,
            profile(),
            clock_dyn,
            sink_dyn,
            Arc::new(Redactor::new()),
        )
        .with_memory_store(MemoryLevel::Session, Arc::new(InMemoryMemoryStore::new()))
        .with_memory_store(MemoryLevel::User, users)
        .without_module("delegate")
        // `watch` is equipped by `with_events`, which these hosts do not give: withdrawn explicitly.
        .without_module("watch")
    }

    /// The names of the Memories the user level of a session lists, through the mounted module.
    const LIST_USER_MEMORY_SCRIPT: &str = "fmt_text(fmt_pluck(memory_user::list(), \"id\"))";

    /// A `shared` role left unbound, or bound to a blank reference, refuses the mount when a shared store is given:
    /// `memory_shared` is unequipped, whatever the `user` role. Bound to a reference, the mount succeeds.
    #[test]
    fn a_shared_level_without_its_role_refuses_the_mount() {
        let users = Arc::new(InMemoryMemoryStore::new());
        for shared in [None, Some("   ")] {
            let host = memory_host(
                context_for_roles(Some("alice"), shared),
                Arc::clone(&users),
                Arc::new(RecordingSink::new()),
                Arc::new(ScriptedProvider::new(Vec::new())),
            )
            .with_memory_store(MemoryLevel::Shared, Arc::new(InMemoryMemoryStore::new()));
            let Err(error) = host.runner(state_for("t-no-shared-role", AgentKind::Work, None)) else {
                panic!("the mount must be refused: the shared role is not bound to a reference");
            };
            let ToolsetsError::Unequipped { modules } = &error else {
                panic!("the refusal must be Unequipped, got {error}");
            };
            assert_eq!(
                modules,
                &["memory_shared"],
                "memory_shared is named as unequipped"
            );
        }
        let bound = memory_host(
            context_for_roles(Some("alice"), Some("company")),
            Arc::clone(&users),
            Arc::new(RecordingSink::new()),
            Arc::new(ScriptedProvider::new(Vec::new())),
        )
        .with_memory_store(MemoryLevel::Shared, Arc::new(InMemoryMemoryStore::new()));
        assert!(
            bound
                .runner(state_for("t-shared-role", AgentKind::Work, None))
                .is_ok(),
            "the mount succeeds once the shared role is bound"
        );
    }

    /// The modules a mount refused for the given context names as unequipped. The refusal emits nothing.
    fn unequipped_by(context: ToolsetContext, users: &Arc<InMemoryMemoryStore>) -> Vec<String> {
        let sink = Arc::new(RecordingSink::new());
        let host = memory_host(
            context,
            Arc::clone(users),
            Arc::clone(&sink),
            Arc::new(ScriptedProvider::new(Vec::new())),
        );
        let Err(error) = host.runner(state_for("t-no-role", AgentKind::Work, None)) else {
            panic!("the mount must be refused: the user role is not bound to a reference");
        };
        let ToolsetsError::Unequipped { modules } = &error else {
            panic!("the refusal must be Unequipped, got {error}");
        };
        assert!(sink.events().is_empty(), "a refused mount emits nothing");
        modules.clone()
    }

    /// A `user` role left unbound, or bound to a blank reference, refuses the mount: `memory_user` is unequipped. Once the
    /// role is bound, two sessions of different users never share their user Memories.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_memory_level_without_its_role_refuses_the_mount() {
        let users = Arc::new(InMemoryMemoryStore::new());
        for context in [context_for_user(None), context_for_user(Some("   "))] {
            assert_eq!(
                unequipped_by(context, &users),
                ["memory_user"],
                "memory_user is named as unequipped"
            );
        }

        let kept = Memory::new("k", "t", "c").expect("a valid memory");
        users
            .put(&MemoryScope::user("alice"), &kept)
            .await
            .expect("the store takes alice's memory");
        let alice = memory_host(
            context_for_user(Some("alice")),
            Arc::clone(&users),
            Arc::new(RecordingSink::new()),
            Arc::new(ScriptedProvider::new(vec![
                run_script("c1", LIST_USER_MEMORY_SCRIPT),
                say("done"),
            ])),
        );
        let mut alice_runner = alice
            .runner(state_for("t-alice", AgentKind::Work, None))
            .expect("the mount succeeds once the user role is bound");
        let alice_output = run(&mut alice_runner, "go").await;
        assert_eq!(alice_output.response(), "done", "alice's turn completes");
        let (_, alice_listed) = tool_results(&alice_runner)
            .into_iter()
            .next()
            .expect("a script result");
        assert_eq!(names(&alice_listed), ["k"], "alice's session sees her own Memory");

        let bob = memory_host(
            context_for_user(Some("bob")),
            Arc::clone(&users),
            Arc::new(RecordingSink::new()),
            Arc::new(ScriptedProvider::new(vec![
                run_script("c1", LIST_USER_MEMORY_SCRIPT),
                say("done"),
            ])),
        );
        let mut bob_runner = bob
            .runner(state_for("t-bob", AgentKind::Work, None))
            .expect("the mount succeeds with another user");
        let bob_output = run(&mut bob_runner, "go").await;
        assert_eq!(bob_output.response(), "done", "bob's turn completes");
        let (_, bob_listed) = tool_results(&bob_runner)
            .into_iter()
            .next()
            .expect("a script result");
        assert_eq!(
            names(&bob_listed),
            Vec::<String>::new(),
            "bob's session does not see alice's Memory"
        );
    }

    // --- Scenario: un hôte qui fournit ses portées cloisonne sans rôle `user` -----------------------------------------

    /// A host that gives its own scopes mounts without any `user` nor `shared` role bound, and the scopes it gives
    /// partition the store: the Memory of the reference the function gives is read by that reference's sessions only.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_host_that_gives_its_scopes_partitions_without_a_user_role() {
        let users = Arc::new(InMemoryMemoryStore::new());
        let kept = Memory::new("k", "t", "c").expect("a valid memory");
        users
            .put(&MemoryScope::user("alice"), &kept)
            .await
            .expect("the store takes alice's memory");

        let alice = memory_host(
            context_for_roles(None, None),
            Arc::clone(&users),
            Arc::new(RecordingSink::new()),
            Arc::new(ScriptedProvider::new(vec![
                run_script("c1", LIST_USER_MEMORY_SCRIPT),
                say("done"),
            ])),
        )
        .with_memory_store(MemoryLevel::Shared, Arc::new(InMemoryMemoryStore::new()))
        .with_memory_scopes(|_context, session| MemoryScopes::new("alice", "team", session));
        let mut alice_runner = alice
            .runner(state_for("t-scopes-alice", AgentKind::Work, None))
            .expect("the mount succeeds with the host scopes, without any role bound");
        let alice_output = run(&mut alice_runner, "go").await;
        assert_eq!(alice_output.response(), "done", "alice's turn completes");
        let (_, alice_listed) = tool_results(&alice_runner)
            .into_iter()
            .next()
            .expect("a script result");
        assert_eq!(
            names(&alice_listed),
            ["k"],
            "alice's session reads the Memory of the scope her host gives"
        );

        let bob = memory_host(
            context_for_roles(None, None),
            Arc::clone(&users),
            Arc::new(RecordingSink::new()),
            Arc::new(ScriptedProvider::new(vec![
                run_script("c1", LIST_USER_MEMORY_SCRIPT),
                say("done"),
            ])),
        )
        .with_memory_store(MemoryLevel::Shared, Arc::new(InMemoryMemoryStore::new()))
        .with_memory_scopes(|_context, session| MemoryScopes::new("bob", "team", session));
        let mut bob_runner = bob
            .runner(state_for("t-scopes-bob", AgentKind::Work, None))
            .expect("the mount succeeds with another scope provider");
        let bob_output = run(&mut bob_runner, "go").await;
        assert_eq!(bob_output.response(), "done", "bob's turn completes");
        let (_, bob_listed) = tool_results(&bob_runner)
            .into_iter()
            .next()
            .expect("a script result");
        assert_eq!(
            names(&bob_listed),
            Vec::<String>::new(),
            "bob's session does not read alice's Memory"
        );
    }

    // --- Scenario: un niveau monté avec un index répond à `search` ------------------------------------------------

    /// The script that searches the user level and renders the identifiers of the hits.
    #[cfg(feature = "embedder")]
    const SEARCH_USER_MEMORY_SCRIPT: &str =
        "fmt_text(fmt_pluck(memory_user::search(\"plage soleil\", 3), \"id\"))";

    /// The index of `rig` a host builds over the Memories of one scope: their embedding texts, embedded by the test
    /// embedder and held under the memory identifiers.
    #[cfg(feature = "embedder")]
    async fn memory_index(memories: &[Memory]) -> crate::modules::SemanticIndex {
        use std::num::NonZeroUsize;

        use rig_core::embeddings::Embedding;
        use rig_core::vector_store::in_memory_store::InMemoryVectorStore;

        use crate::agents::{Embedder as _, EmbedderModel, TestEmbedder};
        use crate::modules::{SemanticIndex, memory_embedding_text};

        let test_embedder = Arc::new(TestEmbedder::new(
            NonZeroUsize::new(64).expect("a test size is not zero"),
            NonZeroUsize::new(100).expect("a test size is not zero"),
        ));
        let texts: Vec<String> = memories.iter().map(memory_embedding_text).collect();
        let embedded = test_embedder
            .embed(&texts)
            .await
            .expect("the test embedder does not fail");
        let store =
            InMemoryVectorStore::from_documents_with_ids(memories.iter().zip(&texts).zip(embedded).map(
                |((memory, text), one)| {
                    let embedding = Embedding {
                        document: text.clone(),
                        vec: one.into_vector(),
                    };
                    ((memory.id().to_owned()), text.clone(), vec![embedding])
                },
            ));
        SemanticIndex::from_rig(store.index(EmbedderModel::new(test_embedder)))
    }

    /// A level mounted with an index answers its `search`: the scopes function poses the index of the test embedder on
    /// the user level, and the turn's search renders the hit of the store, without an index error. Without an index
    /// posed, the explicit error of 0.4.0 is kept: the search names the level and says no index is provided.
    #[cfg(feature = "embedder")]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_mounted_level_with_an_index_answers_search() {
        let kept = Memory::new("k", "Plage", "plage soleil").expect("a valid memory");
        let users = Arc::new(InMemoryMemoryStore::new());
        users
            .put(&MemoryScope::user("alice"), &kept)
            .await
            .expect("the store takes alice's memory");
        let index = memory_index(&[kept]).await;

        let indexed = memory_host(
            context_for_roles(None, None),
            Arc::clone(&users),
            Arc::new(RecordingSink::new()),
            Arc::new(ScriptedProvider::new(vec![
                run_script("c1", SEARCH_USER_MEMORY_SCRIPT),
                say("done"),
            ])),
        )
        .with_memory_store(MemoryLevel::Shared, Arc::new(InMemoryMemoryStore::new()))
        .with_memory_scopes(move |_context, session| {
            MemoryScopes::new("alice", "team", session).with_index(MemoryLevel::User, index.clone())
        });
        let mut indexed_runner = indexed
            .runner(state_for("t-search-indexed", AgentKind::Work, None))
            .expect("the mount succeeds with the index in the scopes");
        assert_eq!(
            run(&mut indexed_runner, "go").await.response(),
            "done",
            "the indexed turn completes"
        );
        let (_, searched) = tool_results(&indexed_runner)
            .into_iter()
            .next()
            .expect("a script result");
        assert_eq!(
            names(&searched),
            ["k"],
            "the search answers without an index error, got {searched}"
        );

        let plain = memory_host(
            context_for_roles(None, None),
            Arc::clone(&users),
            Arc::new(RecordingSink::new()),
            Arc::new(ScriptedProvider::new(vec![
                run_script("c1", SEARCH_USER_MEMORY_SCRIPT),
                say("done"),
            ])),
        )
        .with_memory_store(MemoryLevel::Shared, Arc::new(InMemoryMemoryStore::new()))
        .with_memory_scopes(|_context, session| MemoryScopes::new("alice", "team", session));
        let mut plain_runner = plain
            .runner(state_for("t-search-plain", AgentKind::Work, None))
            .expect("the mount succeeds without an index");
        assert_eq!(
            run(&mut plain_runner, "go").await.response(),
            "done",
            "the turn without an index completes"
        );
        let (_, refused) = tool_results(&plain_runner)
            .into_iter()
            .next()
            .expect("a script result");
        assert!(
            refused.contains("no semantic index is provided for memory level `user`"),
            "the explicit error of 0.4.0 is kept, got {refused}"
        );
    }

    // --- Scenario: un retrait explicite permet le montage sans le module ------------------------------------------

    /// A withdrawn module mounts without its equipment, and the rest of the work table is presented as is.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_withdrawn_module_mounts_without_equipment() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            run_script("c1", MODULES_SCRIPT),
            say("done"),
        ]));
        let host = bare_host(
            AgentKind::Work,
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            Arc::new(RecordingSink::new()),
            Arc::clone(&provider),
        )
        .without_module("memory_user")
        .without_module("delegate")
        // The event trio equips `watch`: the scenario withdraws only `memory_user` and `delegate`, so `watch`
        // mounts with its equipment and is presented beside the rest of the work table.
        .with_events(
            Arc::new(EventHub::new()),
            Arc::new(WatcherSet::new()),
            Arc::new(TimerSource::new()),
        );
        let mut runner = host
            .runner(state_for("t-withdrawn", AgentKind::Work, None))
            .expect("the mount succeeds once the missing modules are withdrawn");
        let output = run(&mut runner, "go").await;
        assert_eq!(
            output.response(),
            "done",
            "the turn runs without the withdrawn modules"
        );
        let (_, modules) = tool_results(&runner).into_iter().next().expect("a script result");
        assert_eq!(
            names(&modules),
            ["deploy", "memory_session", "session", "todo", "watch"],
            "the presented modules are the work table less the withdrawn ones, got {modules}"
        );
    }

    // --- Scenario: le retrait prime sur l'équipement et un nom hors table est sans effet --------------------------

    /// A withdrawal primes over the equipment given, and a name absent of the sub-agent table is inert.
    #[tokio::test(flavor = "multi_thread")]
    async fn withdrawal_primes_over_equipment_and_unknown_names_are_inert() {
        let rig = rig(
            AgentKind::Sub,
            "t-primes",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![run_script("c1", MODULES_SCRIPT), say("done")],
        );
        let mut runner = rig
            .host
            .without_module("memory_user")
            .without_module("delegate")
            .runner(state_for("t-primes", AgentKind::Sub, Some("t-parent")))
            .expect("the mount succeeds: delegate is not in the sub-agent table");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done");
        let (_, modules) = tool_results(&runner).into_iter().next().expect("a script result");
        assert_eq!(
            names(&modules),
            ["deploy", "memory_session", "result", "session", "todo"],
            "memory_user is withdrawn although its store was given, got {modules}"
        );
    }

    // --- Scenario: un toolset en échec d'assemblage est écarté seul -----------------------------------------------

    /// A toolset the assembly sets aside falls alone: it is not presented, its skills are not listed, and the sink
    /// receives its `ToolsetOmitted` before the turn starts.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_toolset_failing_assembly_falls_alone() {
        let rig = rig_with_template(
            AgentKind::Work,
            "t-omitted",
            vec![fine_toolset(), legacy_toolset(), broken_toolset()],
            context_with("prod", &["fine", "legacy", "broken"]),
            vec![
                call_skill("a1", json!({})),
                run_script("p1", MODULES_SCRIPT),
                say("done"),
            ],
            LISTING_TEMPLATE,
        );
        let sink = Arc::clone(&rig.sink);
        let provider = Arc::clone(&rig.provider);
        let mut runner = rig
            .host
            .runner(state_for("t-omitted", AgentKind::Work, None))
            .expect("the mount succeeds: the failing toolset falls alone");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done");
        let requests = provider.requests();
        let prompt = requests.first().expect("one request").system_prompt();
        assert!(
            prompt.contains("[fine]") && !prompt.contains("legacy") && !prompt.contains("broken"),
            "the prompt names the presented toolset and never the omitted ones: {prompt}"
        );
        let results = tool_results(&runner);
        let (listing, modules) = (&results[0].1, &results[1].1);
        assert!(
            listing.contains("deploy"),
            "the listing names the presented skill: {listing}"
        );
        assert!(
            !listing.contains("oops"),
            "the skill of the broken toolset is never listed: {listing}"
        );
        assert_eq!(
            listing.matches("rhai-pad").count(),
            1,
            "only the built-in skill is listed under that name: {listing}"
        );
        let presented = names(modules);
        assert!(
            presented.iter().any(|name| name == "fine"),
            "the presented toolset is mounted: {presented:?}"
        );
        assert!(
            presented.iter().all(|name| name != "legacy" && name != "broken"),
            "the omitted toolsets are not mounted: {presented:?}"
        );
        let events = sink.events();
        let omitted: Vec<(&str, &str)> = events.iter().filter_map(omission_of).collect();
        assert_eq!(
            omitted.len(),
            2,
            "exactly two toolsets are omitted, in order: {omitted:?}"
        );
        assert_eq!(
            omitted[0].0, "legacy",
            "the first omission is the reserved-name toolset"
        );
        assert!(
            omitted[0].1.contains("a skill name is reserved"),
            "the reason names the reserved-name rule: {}",
            omitted[0].1
        );
        assert_eq!(
            omitted[1].0, "broken",
            "the second omission is the toolset that does not compile"
        );
        let omitted_at = events
            .iter()
            .position(|event| matches!(event.kind, EventKind::ToolsetOmitted { .. }));
        let started_at = events
            .iter()
            .position(|event| matches!(event.kind, EventKind::TurnStarted { .. }));
        assert!(
            matches!((omitted_at, started_at), (Some(first), Some(second)) if first < second),
            "the omission is emitted before the turn starts: {omitted_at:?} {started_at:?}"
        );
    }

    /// The toolset and reason of a `ToolsetOmitted` event, when the event is one.
    fn omission_of(event: &Event) -> Option<(&str, &str)> {
        let EventKind::ToolsetOmitted { toolset, reason } = &event.kind else {
            return None;
        };
        Some((toolset.as_str(), reason.as_str()))
    }

    /// The `fine` toolset: the skill `deploy`.
    fn fine_toolset() -> Toolset {
        Toolset::new(
            "fine".to_owned(),
            "the toolset fine".to_owned(),
            version(),
            "fn ping() { `pong` }".to_owned(),
        )
        .expect("a valid toolset builds")
        .with_skill(
            Skill::new(
                "deploy".to_owned(),
                "deploys the pods".to_owned(),
                "Deploy the app.\n".to_owned(),
            )
            .expect("a valid skill builds"),
        )
        .expect("a fresh skill is accepted")
    }

    /// The `legacy` toolset, read from a document written before the rule: its skill `rhai-pad` is reserved, so the
    /// assembly sets it aside (`agent-sessions/toolsets#AC-21`).
    fn legacy_toolset() -> Toolset {
        serde_json::from_value(json!({
            "name": "legacy",
            "description": "a toolset written before the rule",
            "version": "1.0.0",
            "source": "fn f() { 1 }",
            "skills": {"rhai-pad": {
                "name": "rhai-pad",
                "description": "mine is mine",
                "body": "not the built-in one",
                "metadata": {},
                "annexes": {}
            }},
            "requirements": {},
            "params": {},
            "roles": {},
            "dependencies": []
        }))
        .expect("a document written before the rule deserializes")
    }

    /// The `broken` toolset: its module does not compile, so the assembly sets it aside; it carries the skill `oops`.
    fn broken_toolset() -> Toolset {
        Toolset::new(
            "broken".to_owned(),
            "the toolset broken".to_owned(),
            version(),
            "fn oops( {".to_owned(),
        )
        .expect("a valid toolset builds")
        .with_skill(
            Skill::new(
                "oops".to_owned(),
                "a skill of a broken module".to_owned(),
                "Never listed.\n".to_owned(),
            )
            .expect("a valid skill builds"),
        )
        .expect("a fresh skill is accepted")
    }

    /// A mount that fails after the assembly emits nothing: the omissions are reported once the mount succeeds.
    #[test]
    fn a_failed_mount_after_assembly_emits_nothing() {
        let rig = rig_with_template(
            AgentKind::Work,
            "t-failed",
            vec![fine_toolset(), legacy_toolset()],
            context_with("prod", &["fine", "legacy"]),
            Vec::new(),
            "{{context.params.absent}}",
        );
        let sink = Arc::clone(&rig.sink);
        let Err(error) = rig.host.runner(state_for("t-failed", AgentKind::Work, None)) else {
            panic!("the mount must fail: the prompt names an absent variable");
        };
        assert!(
            matches!(error, ToolsetsError::Template { .. }),
            "the refusal is the template one, got {error}"
        );
        let omitted = sink
            .events()
            .iter()
            .filter(|event| omission_of(event).is_some())
            .count();
        assert_eq!(omitted, 0, "a failed mount emits no ToolsetOmitted");
    }

    /// Two toolsets under one name: only the first is presented, with its skills; the second is set aside.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_repeated_name_presents_its_first_toolset_only() {
        let second = Toolset::new(
            "fine".to_owned(),
            "the second fine".to_owned(),
            version(),
            "fn pong() { `ping` }".to_owned(),
        )
        .expect("a valid toolset builds")
        .with_skill(
            Skill::new(
                "other".to_owned(),
                "the skill of the second toolset".to_owned(),
                "Other.\n".to_owned(),
            )
            .expect("a valid skill builds"),
        )
        .expect("a fresh skill is accepted");
        let rig = rig_with_template(
            AgentKind::Work,
            "t-repeated",
            vec![fine_toolset(), second],
            context_with("prod", &["fine"]),
            vec![call_skill("a1", json!({})), say("done")],
            LISTING_TEMPLATE,
        );
        let provider = Arc::clone(&rig.provider);
        let mut runner = rig
            .host
            .runner(state_for("t-repeated", AgentKind::Work, None))
            .expect("the mount succeeds: the second toolset falls alone");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done");
        let requests = provider.requests();
        let prompt = requests.first().expect("one request").system_prompt();
        assert!(
            prompt.contains("[fine]"),
            "the prompt names the first toolset: {prompt}"
        );
        let results = tool_results(&runner);
        let listing = &results[0].1;
        assert!(
            listing.contains("deploy") && !listing.contains("other"),
            "the listing names the skills of the first toolset only: {listing}"
        );
    }

    // --- Scenario: la façade récolte les watchers et les minuteurs au montage ---------------------------------------

    /// The text of every user message of the runner's history, in order.
    fn user_texts(runner: &crate::TurnRunner<Arc<ScriptedProvider>, Strategy, SharedStore>) -> Vec<String> {
        runner
            .state()
            .history()
            .messages()
            .iter()
            .filter_map(|message| match message {
                Message::User { content, .. } => Some(content.clone()),
                Message::System { .. }
                | Message::Assistant { .. }
                | Message::ToolResult { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .collect()
    }

    /// The plain engine the restore tests give to `restore_session`: the façade re-registers its own bricks on mount.
    fn plain_engine() -> Arc<ScratchpadEngine> {
        Arc::new(
            ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
                .build()
                .expect("a plain engine builds"),
        )
    }

    /// A façade equipped by `with_events` mounts a runner whose end-of-turn save carries the watcher `repondeur` under
    /// `watchers` and the periodic timer `battement` under `timers`, with no touch of the state by the host.
    #[tokio::test(flavor = "multi_thread")]
    async fn mount_harvests_the_watchers_and_the_timers_into_the_saved_state() {
        let rig = rig(
            AgentKind::Work,
            "t-harvest",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![say("done")],
        );
        let watchers = Arc::new(WatcherSet::new());
        watchers
            .add(
                Watcher::new(
                    "repondeur",
                    "workspace",
                    "true",
                    WatcherAction::Inject("une reponse est attendue".to_owned()),
                )
                .expect("the watcher is valid"),
            )
            .expect("the set is fresh");
        let timers = Arc::new(TimerSource::new());
        timers
            .add(
                Timer::periodic(
                    "battement",
                    Duration::from_millis(500),
                    Timestamp::from_millis(500),
                )
                .expect("the period is at least a millisecond"),
            )
            .expect("the source is fresh");
        let host = rig.host.with_events(
            Arc::new(EventHub::new()),
            Arc::clone(&watchers),
            Arc::clone(&timers),
        );
        let mut runner = host
            .runner(state_for("t-harvest", AgentKind::Work, None))
            .expect("the mount succeeds");
        assert!(
            !runner.state().watchers().is_empty() && !runner.state().timers().is_empty(),
            "the mount harvests the collections into the state it gives the runner, before any turn"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done", "the simulated turn reaches its end");
        let saved = rig
            .store
            .load(&SessionId::new("t-harvest").expect("a session identifier"))
            .await
            .expect("the store answers")
            .expect("the turn saved the state");
        assert_eq!(
            saved.watchers(),
            watchers.to_values(),
            "the saved state carries the watcher, given by the pre-save hook"
        );
        assert_eq!(
            saved.timers(),
            timers.to_values(),
            "the saved state carries the timer, given by the pre-save hook"
        );
    }

    // --- Scenario: la reprise remet les watchers et les minuteurs en selle -------------------------------------------

    /// A restored session whose persisted watcher observes the timer source and whose deadline fell at `t1`: the missed
    /// deadline fires once, the predicate is evaluated, and the Inject notification reaches the next turn through the
    /// inbox of the runner mounted by the façade.
    #[tokio::test(flavor = "multi_thread")]
    async fn restore_reseats_the_watcher_and_the_missed_deadline() {
        let t1 = Timestamp::from_millis(1000);
        let rig = rig(
            AgentKind::Work,
            "t-resume",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![say("second")],
        );
        let mut state = state_for("t-resume", AgentKind::Work, None);
        state.set_watchers(vec![json!({
            "id": "repondeur",
            "source": "timer",
            "predicate": "event.data.id == \"reveil\"",
            "action": {"kind": "inject", "text": "au tour suivant"}
        })]);
        state.set_timers(vec![
            serde_json::to_value(Timer::deadline("reveil", t1)).expect("a deadline timer serializes"),
        ]);
        rig.store.save(&state).await.expect("the session state saves");
        let provenance = Provenance::new(
            state.agent().fingerprint().to_owned(),
            state.toolset_versions().clone(),
        );
        let restored = restore_session(&rig.store, state.id(), plain_engine(), &provenance)
            .await
            .expect("the session restores");
        let host = rig.host.with_events(
            Arc::new(EventHub::new()),
            Arc::new(WatcherSet::new()),
            Arc::new(TimerSource::new()),
        );
        host.restore_delegation(restored.state(), t1)
            .expect("the persisted watcher and timer are valid");
        let report = host.tick(Timestamp::from_millis(1001)).expect("the tick runs");
        assert!(
            report.launches().is_empty() && report.failures().is_empty(),
            "an Inject watcher reports no launch and no failure"
        );
        let mut runner = host
            .restore_runner(restored)
            .expect("the restored session mounts");
        let output = run(&mut runner, "next").await;
        assert_eq!(output.response(), "second", "the turn after the restore runs");
        let users = user_texts(&runner);
        assert!(
            users
                .iter()
                .any(|text| text.contains("repondeur") && text.contains("au tour suivant")),
            "the missed deadline was fired, the predicate accepted, and the notification reaches the next turn: {users:?}"
        );
    }

    // --- Scenario: une demande de tour est remontée sans lancer de tour ----------------------------------------------

    /// A façade equipped with a deadline timer at `t1` and a watcher whose action is a turn launch with the text
    /// "Point": the tick after the deadline reports the launch of the watcher `repondeur`, and no turn is launched.
    #[test]
    fn a_launch_turn_request_is_reported_without_launching_a_turn() {
        let rig = rig(
            AgentKind::Work,
            "t-launch",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            Vec::new(),
        );
        let provider = Arc::clone(&rig.provider);
        let sink = Arc::clone(&rig.sink);
        let t1 = Timestamp::from_millis(1000);
        let watchers = Arc::new(WatcherSet::new());
        watchers
            .add(
                Watcher::new(
                    "repondeur",
                    "timer",
                    "event.data.id == \"echeance\"",
                    WatcherAction::LaunchTurn("Point".to_owned()),
                )
                .expect("the watcher is valid"),
            )
            .expect("the set is fresh");
        let timers = Arc::new(TimerSource::new());
        timers
            .add(Timer::deadline("echeance", t1))
            .expect("the source is fresh");
        let host = rig.host.with_events(
            Arc::new(EventHub::new()),
            Arc::clone(&watchers),
            Arc::clone(&timers),
        );
        let report = host.tick(Timestamp::from_millis(1001)).expect("the tick runs");
        assert_eq!(
            report.launches().len(),
            1,
            "the accepted LaunchTurn watcher is reported once"
        );
        let launch = report.launches().first().expect("the launch request");
        assert_eq!(launch.watcher(), "repondeur", "the report names the watcher");
        assert_eq!(launch.text(), "Point", "the report carries the fixed text");
        assert!(
            report.failures().is_empty(),
            "the predicate compiled and answered"
        );
        assert!(
            provider.requests().is_empty(),
            "the tick launched no turn: the provider saw no request"
        );
        assert!(
            sink.events()
                .iter()
                .all(|event| !matches!(event.kind, EventKind::TurnStarted { .. })),
            "no TurnStarted event: the facade launched no turn"
        );
    }

    // --- Scenario: une façade sans with_events reste la façade d'avant ------------------------------------------------

    /// An unequipped façade with `watch` withdrawn explicitly mounts as before #32 — the state it hands the runner
    /// carries no watchers nor timers — its `tick` reports nothing, and its `restore_delegation` does nothing.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_facade_without_events_is_the_facade_of_before() {
        let (first_store, _first_provider, first_facade) = work_host("t-plain", vec![say("one")]);
        let first_facade = first_facade.without_module("watch");
        let mut runner = first_facade
            .runner(state_for("t-plain", AgentKind::Work, None))
            .expect("the mount succeeds");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "one", "the mount is the one of before #32");
        assert!(
            runner.state().watchers().is_empty() && runner.state().timers().is_empty(),
            "nothing is harvested without with_events"
        );
        let report = first_facade
            .tick(Timestamp::from_millis(1001))
            .expect("a tick without equipment never fails");
        assert!(
            report.launches().is_empty() && report.failures().is_empty(),
            "the report of an unequipped facade is empty"
        );
        first_facade
            .restore_delegation(runner.state(), Timestamp::from_millis(1001))
            .expect("restore_delegation does nothing without equipment");

        let saved = runner.state().clone();
        let provenance = Provenance::new(
            saved.agent().fingerprint().to_owned(),
            saved.toolset_versions().clone(),
        );
        let restored = restore_session(&first_store, saved.id(), plain_engine(), &provenance)
            .await
            .expect("the session restores");
        let (_second_store, _second_provider, second_facade) = work_host("t-plain", vec![say("two")]);
        let mut restored_runner = second_facade
            .without_module("watch")
            .restore_runner(restored)
            .expect("the restore mounts");
        let restored_output = run(&mut restored_runner, "go").await;
        assert_eq!(
            restored_output.response(),
            "two",
            "restore_runner mounts as before #32"
        );
    }

    // --- Scenario: un contenu de reprise invalide est refusé ----------------------------------------------------------

    /// A state whose persisted watchers carry an uncompilable predicate: `restore_delegation` refuses it with
    /// `InvalidWatcher` and the façade's watcher set stays what it was.
    #[test]
    fn restore_delegation_refuses_an_uncompilable_watchers_content() {
        let rig = rig(
            AgentKind::Work,
            "t-badreplay",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            Vec::new(),
        );
        let watchers = Arc::new(WatcherSet::new());
        watchers
            .add(
                Watcher::new("vrai", "mcp", "true", WatcherAction::Inject("t".to_owned()))
                    .expect("the watcher is valid"),
            )
            .expect("the set is fresh");
        let before = watchers.to_values();
        let host = rig.host.with_events(
            Arc::new(EventHub::new()),
            Arc::clone(&watchers),
            Arc::new(TimerSource::new()),
        );
        let mut state = state_for("t-badreplay", AgentKind::Work, None);
        state.set_watchers(vec![json!({
            "id": "bad",
            "source": "mcp",
            "predicate": "let x = ;",
            "action": {"kind": "inject", "text": "t"}
        })]);
        let error = host
            .restore_delegation(&state, Timestamp::from_millis(1))
            .expect_err("an uncompilable predicate must be refused");
        assert!(
            matches!(error, DelegationError::InvalidWatcher { .. }),
            "the refusal is InvalidWatcher, got {error}"
        );
        assert_eq!(
            watchers.to_values(),
            before,
            "the watcher set of the facade is unchanged"
        );
    }

    // --- Scenario: la pompe MCP alimente le concentrateur pendant tick -------------------------------------------------

    /// A façade equipped with an `McpConnector` holding one scripted notification and a watcher subscribed to the
    /// `mcp` source: the tick, synchronous, hands the notification to the hub and the watcher fires.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_mcp_pump_feeds_the_hub_during_tick() {
        let rig = rig(
            AgentKind::Work,
            "t-pump",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![say("done")],
        );
        let connector = Arc::new(
            ScriptedConnector::new(Vec::new()).with_notification(McpNotification::new(
                "srv",
                "notifications/tools/list_changed",
                json!({"server": "srv"}),
            )),
        );
        let watchers = Arc::new(WatcherSet::new());
        watchers
            .add(
                Watcher::new(
                    "repondeur",
                    "mcp",
                    r#"event.name == "notifications/tools/list_changed""#,
                    WatcherAction::Inject("un outil a bouge".to_owned()),
                )
                .expect("the watcher is valid"),
            )
            .expect("the set is fresh");
        let host = rig
            .host
            .with_events(
                Arc::new(EventHub::new()),
                Arc::clone(&watchers),
                Arc::new(TimerSource::new()),
            )
            .with_mcp_pump(vec![connector]);
        let mut runner = host
            .runner(state_for("t-pump", AgentKind::Work, None))
            .expect("the mount succeeds");
        let report = host
            .tick(Timestamp::from_millis(10))
            .expect("the pump drains without any waiting");
        assert!(
            report.failures().is_empty(),
            "the watcher predicate answered, it is not a failure"
        );
        assert_eq!(report.launches().len(), 0, "an Inject watcher reports no launch");
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done");
        let users = user_texts(&runner);
        assert!(
            users
                .iter()
                .any(|text| text.contains("repondeur") && text.contains("un outil a bouge")),
            "the scripted notification reached the hub and fired the watcher during the tick: {users:?}"
        );
    }

    // --- Clause Returns amendee: un second montage sur la meme facade est refuse --------------------------------------

    /// The mount consumes the bricks that do not clone: a second `runner` on a façade that already mounted one is
    /// refused with an `InvalidToolset` naming the « session host ».
    #[test]
    fn a_second_mount_on_the_same_facade_is_refused() {
        let rig = rig(
            AgentKind::Work,
            "t-twomount",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            Vec::new(),
        );
        let host = rig.host.with_events(
            Arc::new(EventHub::new()),
            Arc::new(WatcherSet::new()),
            Arc::new(TimerSource::new()),
        );
        let _runner = host
            .runner(state_for("t-twomount", AgentKind::Work, None))
            .expect("the first mount succeeds");
        let error = host
            .runner(state_for("t-twomount-two", AgentKind::Work, None))
            .expect_err("one facade mounts one runner");
        let shown = error.to_string();
        assert!(
            matches!(error, ToolsetsError::InvalidToolset { name, .. } if name == "session host"),
            "the refusal names the session host, got {shown}"
        );
    }

    // --- Scenario: un contenu de reprise invalide est refuse, tout ou rien sur les deux collections ------------------

    /// A state whose persisted watchers are valid but whose timers hold a malformed value: `restore_delegation`
    /// refuses it with `InvalidTimer`, and the façade's watcher set stays what it was, as do its timers.
    #[test]
    fn restore_delegation_refuses_a_malformed_timer_without_touching_the_watchers() {
        let rig = rig(
            AgentKind::Work,
            "t-timerreplay",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            Vec::new(),
        );
        let watchers = Arc::new(WatcherSet::new());
        watchers
            .add(
                Watcher::new("vrai", "mcp", "true", WatcherAction::Inject("t".to_owned()))
                    .expect("the watcher is valid"),
            )
            .expect("the set is fresh");
        let timers = Arc::new(TimerSource::new());
        let before = watchers.to_values();
        let host = rig.host.with_events(
            Arc::new(EventHub::new()),
            Arc::clone(&watchers),
            Arc::clone(&timers),
        );
        let mut state = state_for("t-timerreplay", AgentKind::Work, None);
        state.set_watchers(vec![json!({
            "id": "repondeur",
            "source": "mcp",
            "predicate": "true",
            "action": {"kind": "inject", "text": "t"}
        })]);
        state.set_timers(vec![json!({"id": "casse"})]);
        let error = host
            .restore_delegation(&state, Timestamp::from_millis(1))
            .expect_err("a malformed timer must be refused");
        assert!(
            matches!(error, DelegationError::InvalidTimer { .. }),
            "the refusal is InvalidTimer, got {error}"
        );
        assert_eq!(
            watchers.to_values(),
            before,
            "the watcher set of the facade is unchanged"
        );
        assert!(timers.to_values().is_empty(), "the timers are unchanged too");
    }

    // --- Clause Accepts de with_mcp_pump: les parametres JSON passent au Redactor avant notify ------------------------

    /// The pump hands the notification params to the façade's `Redactor` before the hub sees them: a watcher that
    /// accepts everything on the `mcp` source only fires when the event data no longer carries the secret, so the
    /// Inject reaches the next turn. Under the mutant "notify without `redact_json`" the predicate sees the raw
    /// params, rejects the event, and nothing is injected.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_mcp_pump_masks_the_notification_params_before_the_hub() {
        const SECRET: &str = "jeton-tres-secret-42";
        let mut rig = rig(
            AgentKind::Work,
            "t-pumpredact",
            vec![deploy_toolset()],
            context_with("prod", &["deploy"]),
            vec![say("done")],
        );
        let mut redactor = Redactor::new();
        redactor
            .add_secret(SECRET)
            .expect("a long enough secret is accepted");
        rig.host.common.redactor = Arc::new(redactor);
        let connector = Arc::new(
            ScriptedConnector::new(Vec::new()).with_notification(McpNotification::new(
                "srv",
                "notifications/session/update",
                json!({"summary": "bilan de fin de run", "token": SECRET}),
            )),
        );
        let watchers = Arc::new(WatcherSet::new());
        let predicate =
            format!("event.data.summary == \"bilan de fin de run\" && event.data.token != \"{SECRET}\"");
        watchers
            .add(
                Watcher::new(
                    "guet",
                    "mcp",
                    &predicate,
                    WatcherAction::Inject("le jeton etait masque".to_owned()),
                )
                .expect("the watcher is valid"),
            )
            .expect("the set is fresh");
        let host = rig
            .host
            .with_events(
                Arc::new(EventHub::new()),
                Arc::clone(&watchers),
                Arc::new(TimerSource::new()),
            )
            .with_mcp_pump(vec![connector]);
        let mut runner = host
            .runner(state_for("t-pumpredact", AgentKind::Work, None))
            .expect("the mount succeeds");
        let report = host
            .tick(Timestamp::from_millis(10))
            .expect("the pump drains without any waiting");
        assert!(
            report.failures().is_empty(),
            "the watcher predicate answered on the event data, it is not a failure"
        );
        let output = run(&mut runner, "go").await;
        assert_eq!(output.response(), "done");
        let users = user_texts(&runner);
        assert!(
            users
                .iter()
                .any(|text| text.contains("guet") && text.contains("le jeton etait masque")),
            "the event that entered the hub carried params no longer holding the secret: {users:?}"
        );
    }
}
