//! lymaille is a library to run an LLM as a durable work agent.
//! It provides persistent session management, a Rhai scratchpad for
//! agent state, and lazily discovered MCP toolsets.
//! See `dsd/agent-sessions.md` for the full design.

// Keep the optional dependency named under its feature: the crate references the
// `ts-rs` derive macros only once the `TS` drifts land, while `unused_crate_dependencies`
// (denied by the harness) would otherwise reject it as soon as the feature is on.
#[cfg(feature = "ts-rs")]
use ts_rs as _;

// Keep the optional dependency named under its feature: `kube` only builds the diagnostic client
// that the host would provide, in the tests under the `diag` feature, while
// `unused_crate_dependencies` (denied by the harness) would otherwise reject it as soon as the
// feature is on.
#[cfg(feature = "diag")]
use kube as _;

mod agents;
mod clock;
mod context;
mod delegation;
mod host;
mod modules;
mod runtime;
mod scratchpad;
mod secret;
mod session;
mod tools;
mod toolsets;

#[cfg(all(test, feature = "ts-rs"))]
mod ts_contract;

pub use agents::{
    AgentDefinition, AgentKind, AgentStore, AgentsError, AgentsResult, DetectedModel, ErrorClass,
    FinishReason, InMemoryCatalog, InferenceError, InferenceFragment, InferenceProvider, InferenceRequest,
    InferenceResponse, Layered, ManifestGap, ManifestView, ModelProfile, ProfileStore, ProjectManifest,
    Provider, ProviderLevel, ProviderStore, ProviderSummarizer, ReasoningEventsConfig, ReportedUsage,
    ResolvedProfile, SamplingParams, SandboxLimits, ScriptedProvider, classify_status,
};
#[cfg(feature = "embedder")]
pub use agents::{
    Embedded, Embedder, EmbedderError, EmbedderErrorKind, EmbedderModel, EmbeddingProfile, RigEmbedder,
    RigEmbedderConfig, TestEmbedder,
};
#[cfg(feature = "rig")]
pub use agents::{RigConfig, RigProvider, detect_models};
pub use clock::{Clock, ManualClock, SystemClock, Timestamp};
pub use context::{
    Budget, CompactionStrategy, ContextError, ContextResult, DEFAULT_SUMMARY_PROMPT, DefaultStrategy, Digest,
    ReplayMode, Summarizer, UsageTracker, estimate_tokens, replayed_reasoning, summary_prompt,
};
pub use delegation::{
    BUILTIN_SOURCES, DEFAULT_BATCH_MAX_TURNS, DEFAULT_CORRECTIONS, DelegationError, DelegationResult,
    EventHub, EventSource, InferenceLimiter, LaunchRequest, LocalCounter, MainAgent, Notification, Permit,
    RequestCounter, ResultCollector, RunHandle, RunProgress, RunRecord, RunRegistry, SubagentLauncher,
    SubagentOutcome, SubagentStatus, Submission, Timer, TimerKind, TimerSource, Triggered, WatchEvent,
    WatchSettings, Watcher, WatcherAction, WatcherSet, announced_capacity, delegate_module, result_module,
    run_batch, watch_module, workspace_notification,
};
pub use host::{SessionHost, TickReport, TurnLaunch};
pub use modules::{
    InMemoryMemoryStore, McpAuth, McpConnector, McpEnv, McpError, McpHeaders, McpLister, McpNotification,
    McpRetryPolicy, McpTool, Memory, MemoryAccess, MemoryLevel, MemoryScope, MemoryScopes, MemoryStore,
    MemorySummary, ModulesError, ModulesResult, NativeModule, ScriptedConnector, TodoItem, TodoList,
    TodoStatus, function_name, mcp_module, mcp_shell_descriptor, memory_module, memory_module_name,
    memory_module_read_only, name_tools, native_modules, session_module, todo_module,
};
#[cfg(feature = "mcp-http")]
pub use modules::{McpClientConfig, RmcpConnector};
#[cfg(feature = "embedder")]
pub use modules::{
    SemanticHit, SemanticIndex, SemanticSearch, SemanticSearchError, memory_embedding_text,
    skill_embedding_text,
};
pub use runtime::{
    RHAI_PAD_TOOL, RestoredSession, TurnConfig, TurnOutput, TurnRunner, UserInbox, restore_session,
    rhai_pad_definition,
};
pub use scratchpad::{
    CandidateSet, Capabilities, Catalog, EngineBuilder, FunctionDescriptor, FunctionEntry, FunctionSource,
    InspectionPad, InspectionTarget, IntrospectionSource, LimitKind, ModuleDescriptor, NotFoundKind, Origin,
    PadSnapshot, PersistWarning, Presentation, PresentedModule, PresentedSkill, PresentedToolset, Recompiled,
    Rendered, RestoreWarning, Restored, RunEnv, RunOutcome, RunStatus, ScopeSnapshot, Scratchpad,
    ScratchpadEngine, ScratchpadError, ScratchpadLimits, ScratchpadResult, ScriptErrorClass, ScriptFunction,
    ScriptPosition, UnpersistableReason, VariableInfo, descriptors_from_capabilities,
    descriptors_from_catalog, extract_function_sources, full_text, limits_notice, nearest,
    recompile_functions, register_format_functions, render_value, restore_scope,
    rhai_prod_inspect_definition, shell_module, snapshot_scope, suggest_for, to_dynamic, to_tagged,
    truncate_middle,
};
pub use secret::{DefaultSecretDetector, SecretDetector};
pub use session::{
    AgentRef, Backoff, BoundaryKind, CancelHandle, DiscardCause, Event, EventKind, EventSink, FormatVersion,
    History, IMAGE_MENTION, IMAGE_UNAVAILABLE_MENTION, ImageData, ImageError, ImageMediaType, ImageRef,
    ImageStore, InMemoryStore, InspectionTargetRef, KEPT_IMAGE_TURNS, Label, LabelAuthor, LabelTarget,
    Labels, MAX_IMAGE_BYTES, McpInput, McpRecord, Message, ModelSnapshot, NativeTool, NullSink, Outcome,
    PendingEdits, Provenance, Reasoning, RecordingSink, Redactor, ReviewState, RunId, RunSignals,
    ScriptInput, ScriptRecord, Segment, SegmentContext, SessionEdits, SessionError, SessionId, SessionKind,
    SessionResult, SessionState, SessionStore, SleepOutcome, TaggedValue, TokenCounters, ToolCall,
    ToolOutcome, TurnGate, TurnId, TurnImageCollector, TurnLock, TurnPermit, normalize_title,
    restore_notices, review_state, unresolved_call_notices,
};
pub use tools::{InspectEnv, InspectTool, InspectionHost, session_tool_definitions};
pub use toolsets::{
    Assembled, Bump, ConfigEnv, ConfigStores, ContextLevel, ContextStore, ContextType, ContextTypeStore,
    Contract, Delegation, DraftEntry, DraftKind, DraftStore, FlatContextType, Gap, GapKind, InMemoryToolsets,
    InspectionSlot, ParamDecl, RemovalReason, RemovedSubagent, ResolvedContext, RoleDecl, RoleSpec,
    ScriptError, Selection, SessionFilter, SessionIndex, SessionMeta, SessionSummary, Skill, SkillTool,
    StartTarget, Toolset, ToolsetContext, ToolsetStore, ToolsetsError, ToolsetsResult, TypeRequirement,
    VersionWarning, assemble, builder_registration, builtin_rhai_pad_skill, check_context,
    check_declared_version, check_template, config_registration, delegable_subagents, extract_contract,
    render_prompt, render_skill, resolve_start, select_toolsets, session_context_registration,
    skill_definition,
};
