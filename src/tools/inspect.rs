//! The `rhai_prod_inspect` tool of the configuration agent: it resolves the current inspection target into an inspection
//! pad and runs one script in it, read-only (`agent-sessions/scratchpad#FR-13`, `AC-13`). It lives in `tools` because it
//! reads the stores of `toolsets`, the listers of `modules` and builds a pad of `scratchpad`. See `src/tools/inspect.sdd`.

use std::collections::BTreeSet;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use crate::agents::AgentStore;
use crate::clock::Clock;
use crate::scratchpad::{
    Capabilities, InspectionPad, InspectionTarget, ModuleDescriptor, Presentation, RunEnv, RunStatus,
    Scratchpad, ScratchpadEngine, descriptors_from_capabilities, descriptors_from_catalog,
    rhai_prod_inspect_definition,
};
use crate::session::{
    CancelHandle, EventKind, InspectionTargetRef, NativeTool, Redactor, ScriptInput, ScriptRecord, SessionId,
    SessionStore,
};
use crate::toolsets::{
    ConfigStores, ContextStore, InspectionSlot, Toolset, ToolsetStore, assemble, select_toolsets,
};

/// The agent name the inspection runs under: the pad runs its scripts as this agent, and the event names it.
const INSPECTION_AGENT: &str = "inspection";

/// The host side of the inspection: what only the host can tell about the target.
///
/// The host only describes, it never calls: the descriptors it gives come from a listing of the tools of a server, and no
/// tool of any server is called.
pub trait InspectionHost: Send + Sync {
    /// The descriptors of the shell modules of the MCP roles `roles`, the roles bound by the context of the target. A role
    /// the host does not know as an MCP role gives no descriptor.
    ///
    /// # Errors
    ///
    /// Returns the text of the failure when a role cannot be listed. The text carries no secret.
    fn role_descriptors(
        &self,
        roles: &[String],
    ) -> impl Future<Output = Result<Vec<ModuleDescriptor>, String>> + Send;

    /// The shell module of the MCP server `server`: the host obtains it with
    /// [`mcp_shell_descriptor`](crate::modules::mcp_shell_descriptor) `"mcp"` and a listing connector, so the functions
    /// carry the real names, parameters and documentation of the listing. It is projected as the module `mcp`, whatever
    /// the server is named. The host only describes, it never calls: no tool of the server is called.
    ///
    /// The default implementation refuses: a host that cannot describe an MCP server renders this text.
    ///
    /// # Errors
    ///
    /// Returns the text of the failure when the server cannot be described. The text carries no secret.
    fn server_descriptors(
        &self,
        _server: &str,
    ) -> impl Future<Output = Result<ModuleDescriptor, String>> + Send {
        std::future::ready(Err("this host cannot describe an MCP server".to_owned()))
    }
}

/// What the inspection tool shares with the configuration session: the base engine that gives the limits, the redactor
/// that masks the output and the clock that dates the runs.
///
/// It also carries the raw capabilities of the host, never executed: they feed the assembly of the toolsets and are
/// projected as shells. The shells are read once, when the environment is built, since the capabilities do not change
/// during a session.
#[non_exhaustive]
pub struct InspectEnv {
    base: ScratchpadEngine,
    redactor: Redactor,
    clock: Arc<dyn Clock>,
    capabilities: Capabilities,
    capability_descriptors: Vec<ModuleDescriptor>,
}

impl InspectEnv {
    /// Groups the base engine (limits), the redactor, the clock and the capabilities of the session. Reads the shells of
    /// the capabilities once, here.
    #[must_use]
    pub fn new(
        base: ScratchpadEngine,
        redactor: Redactor,
        clock: Arc<dyn Clock>,
        capabilities: Capabilities,
    ) -> Self {
        let capability_descriptors = descriptors_from_capabilities(&capabilities);
        Self {
            base,
            redactor,
            clock,
            capabilities,
            capability_descriptors,
        }
    }

    /// The shells of the raw capabilities, as read when the environment was built.
    pub(crate) fn capability_descriptors(&self) -> &[ModuleDescriptor] {
        &self.capability_descriptors
    }
}

impl fmt::Debug for InspectEnv {
    /// Opaque: the redactor holds the secrets to mask.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InspectEnv").finish_non_exhaustive()
    }
}

/// The native tool `rhai_prod_inspect`.
#[non_exhaustive]
pub struct InspectTool<A, T, Y, C, X, H> {
    stores: ConfigStores<A, T, Y, C>,
    sessions: X,
    slot: Arc<InspectionSlot>,
    host: H,
    env: InspectEnv,
}

impl<A, T, Y, C, X, H> fmt::Debug for InspectTool<A, T, Y, C, X, H> {
    /// Opaque: the stores and the environment may hold secrets.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InspectTool").finish_non_exhaustive()
    }
}

impl<A, T, Y, C, X, H> InspectTool<A, T, Y, C, X, H> {
    /// Builds the tool over the stores, the session store, the slot shared with the `inspect` module, the host and the
    /// environment of the session.
    #[must_use]
    pub const fn new(
        stores: ConfigStores<A, T, Y, C>,
        sessions: X,
        slot: Arc<InspectionSlot>,
        host: H,
        env: InspectEnv,
    ) -> Self {
        Self {
            stores,
            sessions,
            slot,
            host,
            env,
        }
    }
}

impl<A, T, Y, C, X, H> InspectTool<A, T, Y, C, X, H>
where
    A: AgentStore,
    Y: Send + Sync,
    T: ToolsetStore,
    C: ContextStore,
    X: SessionStore,
    H: InspectionHost,
{
    /// Resolves the current target into an inspection pad. A target that does not resolve is the text of the reason.
    async fn pad_of(&self, target: &InspectionTargetRef) -> Result<InspectionPad, String> {
        match target {
            InspectionTargetRef::Definition { agent, context } => self.definition_pad(agent, context).await,
            InspectionTargetRef::Session(id) => self.session_pad(id).await,
            InspectionTargetRef::McpServer { server } => self.server_pad(server).await,
        }
    }

    /// The pad of a past session: its variables as constants, its function sources listed.
    async fn session_pad(&self, id: &SessionId) -> Result<InspectionPad, String> {
        let state = self
            .sessions
            .load(id)
            .await
            .map_err(|_error| unresolved("the session store failed"))?
            .ok_or_else(|| unresolved(&format!("unknown session `{id}`")))?;
        let engine = ScratchpadEngine::builder(*self.env.base.limits(), Presentation::new())
            .build()
            .map_err(|_error| unresolved("the engine of the session does not build"))?;
        let restored = Scratchpad::restore(Arc::new(engine), state.variables(), state.functions());
        let snapshot = restored.into_pad().snapshot();
        InspectionPad::new(
            &self.env.base,
            &Presentation::new(),
            &[],
            InspectionTarget::Session(snapshot),
        )
        .map_err(|_error| unresolved("the inspection pad does not build"))
    }

    /// The pad of an agent definition read with a context: the presentation of its active toolsets, the shells of their modules
    /// (read in the catalog of a real engine), the shells of the MCP roles of the context (described by the host) and the
    /// shells of the raw capabilities (read in their Rhai metadata; a capability that would shadow a projected module yields).
    async fn definition_pad(&self, agent: &str, context: &str) -> Result<InspectionPad, String> {
        let definition = self
            .stores
            .agents()
            .get_agent(agent)
            .await
            .map_err(|_error| unresolved("the agent store failed"))?
            .ok_or_else(|| unresolved(&format!("unknown agent `{agent}`")))?;
        let stored = self
            .stores
            .contexts()
            .get_context(context)
            .await
            .map_err(|_error| unresolved("the context store failed"))?
            .ok_or_else(|| unresolved(&format!("unknown toolset context `{context}`")))?;
        let mut toolsets = Vec::new();
        let selection = select_toolsets(&stored, &definition);
        for name in selection.names() {
            let found = self
                .stores
                .toolsets()
                .get_active(name)
                .await
                .map_err(|_error| unresolved("the toolset store failed"))?;
            toolsets.extend(found);
        }
        let resolved = stored
            .resolve(defaults_of(&toolsets))
            .map_err(|error| unresolved(&error.to_string()))?;
        let limits = *self.env.base.limits();
        let presentation =
            assemble(&toolsets, &self.env.capabilities, &resolved, &limits).into_presentation();
        let real = ScratchpadEngine::builder(limits, presentation.clone())
            .build()
            .map_err(|_error| unresolved("the engine of the target does not build"))?;
        let names: Vec<&str> = toolsets.iter().map(Toolset::name).collect();
        let mut modules = descriptors_from_catalog(real.catalog(), &names);
        let roles = self.host.role_descriptors(resolved.roles()).await?;
        modules.extend(roles);
        let projected: BTreeSet<String> = modules
            .iter()
            .map(|descriptor| descriptor.name().to_owned())
            .collect();
        modules.extend(
            self.env
                .capability_descriptors()
                .iter()
                .filter(|descriptor| !projected.contains(descriptor.name()))
                .cloned(),
        );
        InspectionPad::new(
            &self.env.base,
            &presentation,
            &modules,
            InspectionTarget::Definition,
        )
        .map_err(|_error| unresolved("the inspection pad does not build"))
    }

    /// The pad of an MCP server: the shell module the host describes (named `mcp` whatever the server is named), and
    /// the shells of the raw capabilities (a capability named `mcp` yields to the module).
    async fn server_pad(&self, server: &str) -> Result<InspectionPad, String> {
        let module = self.host.server_descriptors(server).await?;
        let mut modules = vec![module];
        modules.extend(
            self.env
                .capability_descriptors()
                .iter()
                .filter(|descriptor| descriptor.name() != "mcp")
                .cloned(),
        );
        InspectionPad::new(
            &self.env.base,
            &Presentation::new(),
            &modules,
            InspectionTarget::Definition,
        )
        .map_err(|_error| unresolved("the inspection pad does not build"))
    }

    /// Runs the script in the pad of the current target.
    async fn execute(&self, arguments: &Value, cancel: &CancelHandle) -> Result<String, String> {
        let script = arguments
            .get("script")
            .and_then(Value::as_str)
            .ok_or_else(|| "the argument `script` (a string) is missing".to_owned())?;
        let target = self.slot.get().ok_or_else(|| {
            "No inspection target: open one with `inspect::open_context(agent, context)`, `inspect::open_session(id)` or `inspect::open_mcp(server)` first."
                .to_owned()
        })?;
        let pad = self.pad_of(&target).await?;
        let env = RunEnv::new(INSPECTION_AGENT, &self.env.redactor, &*self.env.clock);
        let outcome = pad.run(script, cancel, &env).await;
        let text = outcome.text().to_owned();
        match outcome.status() {
            RunStatus::Ok => Ok(text),
            RunStatus::Failed(_) | RunStatus::Cancelled => Err(text),
        }
    }
}

/// The default values declared by the toolsets, as `(toolset, parameter, value)`.
fn defaults_of(toolsets: &[Toolset]) -> Vec<(String, String, Value)> {
    toolsets
        .iter()
        .flat_map(|toolset| {
            toolset.params().values().filter_map(move |param| {
                param
                    .default()
                    .map(|value| (toolset.name().to_owned(), param.name().to_owned(), value.clone()))
            })
        })
        .collect()
}

/// The text of a target that does not resolve. The reason holds no value of a secret: names and fixed words only.
fn unresolved(reason: &str) -> String {
    format!("The inspection target cannot be resolved: {reason}.")
}

impl<A, T, Y, C, X, H> NativeTool for InspectTool<A, T, Y, C, X, H>
where
    A: AgentStore,
    T: ToolsetStore,
    Y: Send + Sync,
    C: ContextStore,
    X: SessionStore,
    H: InspectionHost,
{
    fn name(&self) -> &'static str {
        "rhai_prod_inspect"
    }

    fn definition(&self) -> Value {
        rhai_prod_inspect_definition()
    }

    fn call<'call>(
        &'call self,
        arguments: &'call Value,
        cancel: &'call CancelHandle,
    ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
        Box::pin(self.execute(arguments, cancel))
    }

    fn event(&self, arguments: &Value, outcome: Result<&str, &str>) -> Option<EventKind> {
        // A call without a `script` argument never ran a script: there is nothing to report. The turn loop hands the
        // arguments masked and bounded, and the outcome as the rendered text; the record masks again and bounds the
        // result to the cap of the base engine, as every audit record does. The duration is unknown here: the event
        // carries zero.
        let script = arguments.get("script").and_then(Value::as_str)?;
        let (text, error) = match outcome {
            Ok(text) => (text, None),
            Err(text) => (text, Some(text)),
        };
        let input = ScriptInput::new(INSPECTION_AGENT, script, text, Duration::ZERO);
        let input = error.into_iter().fold(input, ScriptInput::with_error);
        let record = ScriptRecord::new(
            &self.env.redactor,
            self.env.base.limits().render_cap_chars(),
            input.with_inspection(),
        );
        Some(EventKind::Script(record))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::Duration;

    use serde_json::{Value, json};
    use vynil_core::Semver;

    use super::{InspectEnv, InspectTool, InspectionHost};
    use crate::agents::{AgentDefinition, AgentKind, AgentStore as _, InMemoryCatalog};
    use crate::clock::{ManualClock, Timestamp};
    use crate::modules::{McpTool, ScriptedConnector, mcp_shell_descriptor};
    use crate::scratchpad::{
        Capabilities, FunctionDescriptor, ModuleDescriptor, Presentation, ScratchpadEngine, ScratchpadLimits,
        descriptors_from_capabilities,
    };
    use crate::session::{
        AgentRef, CancelHandle, EventKind, InMemoryStore, InspectionTargetRef, NativeTool, Redactor,
        SessionId, SessionState, SessionStore as _, TaggedValue,
    };
    use crate::toolsets::{
        ConfigStores, ContextLevel, ContextStore as _, InMemoryToolsets, InspectionSlot, Toolset,
        ToolsetContext, ToolsetStore as _,
    };

    /// A host that describes the MCP role `grafana` with one function `query`, and records every request it receives. It has
    /// no way to call a tool: it only describes.
    struct Host {
        requests: Mutex<Vec<Vec<String>>>,
    }

    impl Host {
        fn new() -> Self {
            Self {
                requests: Mutex::new(Vec::new()),
            }
        }
    }

    impl InspectionHost for Arc<Host> {
        fn role_descriptors(
            &self,
            roles: &[String],
        ) -> impl Future<Output = Result<Vec<ModuleDescriptor>, String>> + Send {
            self.requests
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(roles.to_vec());
            let described = roles
                .iter()
                .filter(|role| role.as_str() == "grafana")
                .filter_map(|role| ModuleDescriptor::new(role))
                .map(|module| {
                    module.with_function(FunctionDescriptor::new(
                        "query",
                        &["arguments"],
                        Some("Runs a query"),
                    ))
                })
                .collect();
            std::future::ready(Ok(described))
        }

        // Scenario: inspecter un serveur MCP sans contexte: the host describes the server `grafana` with the shell of
        // the listing, built by `mcp_shell_descriptor("mcp", lister)` as a real host builds it, and refuses any other
        // server with its text.
        fn server_descriptors(
            &self,
            server: &str,
        ) -> impl Future<Output = Result<ModuleDescriptor, String>> + Send {
            described(server)
        }
    }

    /// A host that knows no MCP server: it takes the default implementation of `server_descriptors`, which refuses.
    struct UnawareHost;

    impl InspectionHost for UnawareHost {
        fn role_descriptors(
            &self,
            _roles: &[String],
        ) -> impl Future<Output = Result<Vec<ModuleDescriptor>, String>> + Send {
            std::future::ready(Ok(Vec::new()))
        }
    }

    /// The shell of the server `grafana`, built the way a real host builds it: `mcp_shell_descriptor("mcp", lister)`,
    /// with the real names, parameters and documentation of the listing. Any other server is refused with its text.
    async fn described(server: &str) -> Result<ModuleDescriptor, String> {
        if server != "grafana" {
            return Err(format!("unknown server `{server}`"));
        }
        let lister = ScriptedConnector::new(vec![
            McpTool::new("query_logs", "Runs a log query", json!({"type": "object"})),
            McpTool::new(
                "list_dashboards",
                "Lists the dashboards",
                json!({"type": "object"}),
            ),
        ]);
        mcp_shell_descriptor("mcp", &lister)
            .await
            .map_err(|error| error.to_string())
    }

    type Tool = InspectTool<
        InMemoryCatalog,
        InMemoryToolsets,
        InMemoryToolsets,
        InMemoryToolsets,
        Arc<InMemoryStore>,
        Arc<Host>,
    >;

    /// Everything a test needs around a tool.
    struct Fixture {
        tool: Tool,
        slot: Arc<InspectionSlot>,
        host: Arc<Host>,
        sessions: Arc<InMemoryStore>,
    }

    const OPS: &str = "/// Restarts a pod\nfn restart_pod(pod) { pod }";

    fn fixture_with(redactor: Redactor) -> Fixture {
        fixture_backed_by(redactor, Capabilities::compiled())
    }

    // Review 0.4.0, point C2: the shells of the raw capabilities are read once, when the environment is built,
    // and the inspection uses them without reading them again.
    #[test]
    fn capability_shells_are_read_once_when_the_environment_is_built() {
        let capabilities = Capabilities::compiled();
        let expected: Vec<ModuleDescriptor> = descriptors_from_capabilities(&capabilities);
        let base = ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
            .build()
            .expect("the base engine builds");
        let env = InspectEnv::new(
            base,
            Redactor::new(),
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            capabilities,
        );
        assert_eq!(
            env.capability_descriptors(),
            expected.as_slice(),
            "the shells held by the environment are the ones the registry gives"
        );
    }

    /// The same fixture over the capabilities the host injected in the registry.
    fn fixture_backed_by(redactor: Redactor, capabilities: Capabilities) -> Fixture {
        let stores = ConfigStores::new(
            InMemoryCatalog::new(),
            InMemoryToolsets::new(10_000),
            InMemoryToolsets::new(10_000),
            InMemoryToolsets::new(10_000),
        );
        let slot = Arc::new(InspectionSlot::new());
        let host = Arc::new(Host::new());
        let sessions = Arc::new(InMemoryStore::new());
        let base = ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
            .build()
            .expect("the base engine builds");
        let env = InspectEnv::new(
            base,
            redactor,
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            capabilities,
        );
        let tool = InspectTool::new(
            stores,
            Arc::clone(&sessions),
            Arc::clone(&slot),
            Arc::clone(&host),
            env,
        );
        Fixture {
            tool,
            slot,
            host,
            sessions,
        }
    }

    fn fixture() -> Fixture {
        fixture_with(Redactor::new())
    }

    /// Stores the agent `cfg` (toolset `ops`) and the context `prod` (role `grafana`), and targets them.
    async fn target_definition(fixture: &Fixture) {
        let toolset = Toolset::new(
            "ops".to_owned(),
            "Operations".to_owned(),
            Semver::parse("1.0.0").expect("a version"),
            OPS.to_owned(),
        )
        .expect("the toolset builds");
        let stores = &fixture.tool.stores;
        stores
            .toolsets()
            .put_draft(&toolset)
            .await
            .expect("the draft is stored");
        stores
            .toolsets()
            .activate("ops")
            .expect("the toolset is activated");
        let agent = AgentDefinition::new("cfg".to_owned(), AgentKind::Work, "You configure.".to_owned());
        stores
            .agents()
            .put_agent(&agent)
            .await
            .expect("the agent is stored");
        let context = ToolsetContext::new("prod".to_owned(), ContextLevel::Shared)
            .expect("a context")
            .with_role("grafana".to_owned(), "ref".to_owned())
            .expect("the role is bound")
            .with_toolset("ops".to_owned())
            .expect("the toolset is listed");
        stores
            .contexts()
            .put_context(&context)
            .await
            .expect("the context is stored");
        fixture.slot.set(Some(InspectionTargetRef::Definition {
            agent: "cfg".to_owned(),
            context: "prod".to_owned(),
        }));
    }

    /// Stores a past session `past` whose pad holds `x = 5`, and targets it.
    async fn target_session(fixture: &Fixture, value: TaggedValue) {
        let id = SessionId::new("past").expect("a session id");
        let mut state = SessionState::new(
            id.clone(),
            AgentRef::new("cfg", "fingerprint"),
            "prod",
            BTreeMap::new(),
            Timestamp::from_millis(0),
        );
        state.set_pad(BTreeMap::from([("x".to_owned(), value)]), BTreeMap::new());
        fixture.sessions.save(&state).await.expect("the state is saved");
        fixture.slot.set(Some(InspectionTargetRef::Session(id)));
    }

    /// Calls the tool with `script`: the text of the result, `Ok` or `Err`.
    async fn call(fixture: &Fixture, script: &str) -> Result<String, String> {
        fixture
            .tool
            .call(&json!({"script": script}), &CancelHandle::new())
            .await
    }

    /// The text of a result, whichever way it came.
    fn text(result: Result<String, String>) -> String {
        match result {
            Ok(text) | Err(text) => text,
        }
    }

    // Scenario: un appel MCP rend l'erreur d'inspection seule
    #[tokio::test(flavor = "multi_thread")]
    async fn an_mcp_call_returns_the_inspection_only_error() {
        let fixture = fixture();
        target_definition(&fixture).await;
        let result = call(&fixture, r#"grafana::query("x")"#).await;
        let Err(failure) = result else {
            panic!("the call must fail: {result:?}");
        };
        assert!(
            failure.contains("grafana::query") && failure.contains("not executed"),
            "the error names the function and says it is not executed: {failure}"
        );
        let requests = fixture
            .host
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        assert_eq!(
            requests,
            vec![vec!["grafana".to_owned()]],
            "the host received one request for descriptors, of the bound roles"
        );
    }

    // Scenario: inspecter un serveur MCP sans contexte
    #[tokio::test(flavor = "multi_thread")]
    async fn an_mcp_server_target_projects_the_module_mcp() {
        let fixture = fixture();
        fixture.slot.set(Some(InspectionTargetRef::McpServer {
            server: "grafana".to_owned(),
        }));
        let modules = call(&fixture, "modules()").await.expect("modules runs");
        assert!(modules.contains("mcp"), "the module `mcp` is listed: {modules}");
        assert!(
            modules.contains("host"),
            "the shells of the raw capabilities stay present: {modules}"
        );
        let first = call(
            &fixture,
            r#"let f = functions("mcp")[0]; f.path + " | " + f.signature + " | " + f.doc"#,
        )
        .await
        .expect("the first listing runs");
        assert!(
            first.contains("mcp::list_dashboards | list_dashboards(arguments) | Lists the dashboards"),
            "a tool keeps its name, its parameters and its documentation: {first}"
        );
        assert!(
            first.contains("MCP tool: list_dashboards"),
            "the documentation is the real one of the listing: {first}"
        );
        let second = call(
            &fixture,
            r#"let f = functions("mcp")[1]; f.path + " | " + f.signature + " | " + f.doc"#,
        )
        .await
        .expect("the second listing runs");
        assert!(
            second.contains("mcp::query_logs | query_logs(arguments) | Runs a log query"),
            "the other tool keeps its name, its parameters and its documentation: {second}"
        );
        let called = call(&fixture, r#"mcp::query_logs("x")"#).await;
        let Err(failure) = called else {
            panic!("the call must fail: {called:?}");
        };
        assert!(
            failure.contains("mcp::query_logs") && failure.contains("not executed"),
            "the call is the inspection-only error: {failure}"
        );
    }

    // Scenario: inspecter un serveur MCP sans contexte (un hôte qui ne sait pas décrire le serveur rend son texte d'erreur)
    #[tokio::test(flavor = "multi_thread")]
    async fn a_host_that_cannot_describe_a_server_renders_its_text() {
        let stores = ConfigStores::new(
            InMemoryCatalog::new(),
            InMemoryToolsets::new(10_000),
            InMemoryToolsets::new(10_000),
            InMemoryToolsets::new(10_000),
        );
        let slot = Arc::new(InspectionSlot::new());
        let sessions = Arc::new(InMemoryStore::new());
        let base = ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
            .build()
            .expect("the base engine builds");
        let env = InspectEnv::new(
            base,
            Redactor::new(),
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Capabilities::compiled(),
        );
        let tool = InspectTool::new(stores, sessions, Arc::clone(&slot), UnawareHost, env);
        slot.set(Some(InspectionTargetRef::McpServer {
            server: "grafana".to_owned(),
        }));
        let result = tool.call(&json!({"script": "1 + 1"}), &CancelHandle::new()).await;
        let Err(failure) = result else {
            panic!("the call must fail: {result:?}");
        };
        assert!(
            failure.contains("this host cannot describe an MCP server"),
            "the refusal text of the default implementation is rendered: {failure}"
        );
    }

    // Scenario: inspecter un serveur MCP sans contexte (un échec de l'hôte rend son texte d'erreur, sans secret)
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failing_host_description_renders_its_text() {
        let fixture = fixture();
        fixture.slot.set(Some(InspectionTargetRef::McpServer {
            server: "prometheus".to_owned(),
        }));
        let result = call(&fixture, "1 + 1").await;
        let Err(failure) = result else {
            panic!("the call must fail: {result:?}");
        };
        assert!(
            failure.contains("unknown server `prometheus`"),
            "the text of the host is rendered: {failure}"
        );
    }

    // Scenario: les fonctions d'un toolset projeté se listent sans s'exécuter
    #[tokio::test(flavor = "multi_thread")]
    async fn toolset_functions_are_listed_without_running() {
        let fixture = fixture();
        target_definition(&fixture).await;
        let listed = call(
            &fixture,
            r#"let f = functions("ops")[0]; f.path + " | " + f.signature + " | " + f.doc"#,
        )
        .await;
        let listed = listed.expect("the listing runs");
        assert!(
            listed.contains("ops::restart_pod")
                && listed.contains("restart_pod(")
                && listed.contains("Restarts a pod"),
            "the real name, signature and documentation are listed: {listed}"
        );
        let refused = text(call(&fixture, r#"ops::restart_pod("x")"#).await);
        assert!(
            refused.contains("ops::restart_pod") && refused.contains("not executed"),
            "the call is the inspection-only error: {refused}"
        );
    }

    // Scenario (amendement proposé à `agent-sessions#AC-6bis`, tools/inspect.sdd tâche #3) : une fonction d'une
    // capacité brute appelée dans `rhai_prod_inspect` rend l'erreur d'inspection seule, sans lire l'environnement.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_raw_capability_call_returns_the_inspection_only_error() {
        let fixture = fixture();
        target_definition(&fixture).await;
        let listed = call(&fixture, r#""host" in modules().map(|m| m.name)"#).await;
        assert_eq!(
            listed,
            Ok("true".to_owned()),
            "`host` is projected as a compiled capability"
        );
        let result = call(&fixture, r#"host::get_env("LYMAILLE_ABSENT")"#).await;
        let Err(failure) = result else {
            panic!("the call must fail: {result:?}");
        };
        assert!(
            failure.contains("host::get_env") && failure.contains("not executed"),
            "the error names the function and says it is not executed: {failure}"
        );
    }

    // tools/inspect.sdd task #3: the `Definition` target assembles with `assemble(.., &Capabilities, ..)` and the
    // raw capabilities of the host, not with `Capabilities::compiled()`. A toolset whose declared dependency is only
    // in the module injected by the host assembles and is projected; with `compiled()` substituted, the dependency is missing,
    // the toolset is left out without any signal and the module disappears from `modules()`.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_toolset_depending_on_an_injected_capability_is_assembled_and_projected() {
        let mut module = rhai::Module::new();
        let _registered =
            rhai::FuncRegistration::new("ping").set_into_module(&mut module, || "pong".to_owned());
        let capabilities = Capabilities::compiled()
            .with_module("injected", rhai::Shared::new(module))
            .expect("a fresh name");
        let fixture = fixture_backed_by(Redactor::new(), capabilities);
        let toolset = Toolset::new(
            "solo".to_owned(),
            "Solo work".to_owned(),
            Semver::parse("1.0.0").expect("a version"),
            "import \"injected\" as i;\nfn greet() { i::ping() }".to_owned(),
        )
        .expect("the toolset builds")
        .with_dependency("injected".to_owned())
        .expect("the dependency is declared");
        let stores = &fixture.tool.stores;
        stores
            .toolsets()
            .put_draft(&toolset)
            .await
            .expect("the draft is stored");
        stores
            .toolsets()
            .activate("solo")
            .expect("the toolset is activated");
        let agent = AgentDefinition::new("cfg".to_owned(), AgentKind::Work, "You configure.".to_owned());
        stores
            .agents()
            .put_agent(&agent)
            .await
            .expect("the agent is stored");
        let context = ToolsetContext::new("prod".to_owned(), ContextLevel::Shared)
            .expect("a context")
            .with_toolset("solo".to_owned())
            .expect("the toolset is listed");
        stores
            .contexts()
            .put_context(&context)
            .await
            .expect("the context is stored");
        fixture.slot.set(Some(InspectionTargetRef::Definition {
            agent: "cfg".to_owned(),
            context: "prod".to_owned(),
        }));
        let listed = call(&fixture, r#""solo" in modules().map(|m| m.name)"#).await;
        assert_eq!(
            listed,
            Ok("true".to_owned()),
            "the toolset assembled against the injected capability is projected"
        );
        let functions = call(&fixture, r#"functions("solo")[0].path"#).await;
        assert_eq!(
            functions,
            Ok("solo::greet".to_owned()),
            "the function of the assembled toolset is listed"
        );
        let called = call(&fixture, "solo::greet()").await;
        let Err(failure) = called else {
            panic!("the call must fail: {called:?}");
        };
        assert!(
            failure.contains("solo::greet") && failure.contains("not executed"),
            "the projected function is a shell and refuses the call: {failure}"
        );
    }

    // Same amendment, the other face: an MCP role the host also registered as a raw capability keeps its
    // descriptor (the capability yields the name), and its calls stay the inspection-only error.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_role_described_by_the_host_wins_over_a_capability_of_the_same_name() {
        let mut module = rhai::Module::new();
        let _registered =
            rhai::FuncRegistration::new("direct").set_into_module(&mut module, || "ran".to_owned());
        let capabilities = Capabilities::compiled()
            .with_module("grafana", rhai::Shared::new(module))
            .expect("a fresh name");
        let fixture = fixture_backed_by(Redactor::new(), capabilities);
        target_definition(&fixture).await;
        let listed = call(&fixture, r#""host" in modules().map(|m| m.name)"#).await;
        assert_eq!(
            listed,
            Ok("true".to_owned()),
            "the other capabilities are still there"
        );
        let result = call(&fixture, r#"grafana::query("x")"#).await;
        let Err(failure) = result else {
            panic!("the call must fail: {result:?}");
        };
        assert!(
            failure.contains("grafana::query") && failure.contains("not executed"),
            "the role descriptor of the host keeps the name against the capability: {failure}"
        );
        let direct = call(&fixture, "grafana::direct()").await;
        let Err(direct) = direct else {
            panic!("a function of the module behind the role is not reachable: {direct:?}");
        };
        assert!(
            direct.contains("direct") && !direct.contains("ran"),
            "the raw capability module named `grafana` is not projected: {direct}"
        );
    }

    // Scenario: sans cible, un message dit comment en ouvrir une
    #[tokio::test]
    async fn without_a_target_a_message_says_how_to_open_one() {
        let fixture = fixture();
        let shown = text(call(&fixture, "1 + 1").await);
        assert!(
            shown.contains("inspect::open_context")
                && shown.contains("inspect::open_session")
                && shown.contains("inspect::open_mcp"),
            "the message names the three ways to open a target: {shown}"
        );
    }

    // Scenario: une session passée se lit sans s'écrire
    #[tokio::test(flavor = "multi_thread")]
    async fn a_past_session_is_read_and_not_written() {
        let fixture = fixture();
        target_session(&fixture, TaggedValue::Int(5)).await;
        assert_eq!(
            call(&fixture, "x").await,
            Ok("5".to_owned()),
            "the variable reads its value"
        );
        let write = call(&fixture, "x = 2").await;
        assert!(write.is_err(), "the write fails: {write:?}");
        assert_eq!(
            call(&fixture, "x").await,
            Ok("5".to_owned()),
            "the variable is unchanged"
        );
    }

    // Not a Scenario (`agent-sessions/toolsets#FR-25`, `AC-20`): the pad of a sub-agent's definition presents the
    // intersection of the context list and its restriction: no toolset outside the list, even active in the catalogue.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_sub_agent_target_sees_only_the_intersection() {
        let fixture = fixture();
        let stores = &fixture.tool.stores;
        for name in ["ops", "ghost"] {
            let toolset = Toolset::new(
                name.to_owned(),
                "Operations".to_owned(),
                Semver::parse("1.0.0").expect("a version"),
                OPS.to_owned(),
            )
            .expect("the toolset builds");
            stores
                .toolsets()
                .put_draft(&toolset)
                .await
                .expect("the draft is stored");
            stores
                .toolsets()
                .activate(name)
                .expect("the toolset is activated");
        }
        let agent = AgentDefinition::new("sub".to_owned(), AgentKind::Sub, "You delegate.".to_owned())
            .with_toolset_restriction(vec!["ops".to_owned(), "ghost".to_owned()]);
        stores
            .agents()
            .put_agent(&agent)
            .await
            .expect("the agent is stored");
        let context = ToolsetContext::new("prod".to_owned(), ContextLevel::Shared)
            .expect("a context")
            .with_toolset("ops".to_owned())
            .expect("the toolset is listed");
        stores
            .contexts()
            .put_context(&context)
            .await
            .expect("the context is stored");
        fixture.slot.set(Some(InspectionTargetRef::Definition {
            agent: "sub".to_owned(),
            context: "prod".to_owned(),
        }));
        let listed = call(&fixture, "toolsets()").await.expect("toolsets runs");
        assert!(
            listed.contains("ops") && !listed.contains("ghost"),
            "the restriction never extends the list of the context: {listed}"
        );
    }

    // Scenario: une cible inconnue est une erreur de texte
    #[tokio::test(flavor = "multi_thread")]
    async fn an_unknown_target_is_an_error_text() {
        let fixture = fixture();
        fixture.slot.set(Some(InspectionTargetRef::Definition {
            agent: "ghost".to_owned(),
            context: "prod".to_owned(),
        }));
        let shown = call(&fixture, "1").await;
        let Err(shown) = shown else {
            panic!("an unknown agent is an error: {shown:?}");
        };
        assert!(
            shown.contains("cannot be resolved") && shown.contains("ghost"),
            "the text says the target does not resolve: {shown}"
        );
        fixture.slot.set(Some(InspectionTargetRef::Session(
            SessionId::new("none").expect("an id"),
        )));
        let missing = text(call(&fixture, "1").await);
        assert!(
            missing.contains("cannot be resolved"),
            "an unknown session too: {missing}"
        );
    }

    // Scenario: chaque affirmation de la description est vraie
    #[tokio::test(flavor = "multi_thread")]
    async fn introspection_runs_for_real() {
        let fixture = fixture();
        target_definition(&fixture).await;
        for script in [
            "vars()",
            "modules()",
            "functions()",
            "toolsets()",
            "skills()",
            r#"find("restart")"#,
            "rules()",
        ] {
            let result = call(&fixture, script).await;
            assert!(result.is_ok(), "`{script}` runs: {result:?}");
        }
        let modules = call(&fixture, "modules()").await.expect("modules runs");
        assert!(
            modules.contains("ops") && modules.contains("grafana"),
            "the toolset and MCP modules are listed: {modules}"
        );
        let toolsets = call(&fixture, "toolsets()").await.expect("toolsets runs");
        assert!(toolsets.contains("ops"), "the toolset is listed: {toolsets}");
        let found = call(&fixture, r#"find("restart")"#).await.expect("find runs");
        assert!(
            found.contains("restart_pod"),
            "the search finds the function: {found}"
        );
        let mcp = call(
            &fixture,
            r#"let f = functions("grafana")[0]; f.path + " | " + f.signature + " | " + f.doc"#,
        )
        .await;
        let mcp = mcp.expect("the listing runs");
        assert!(
            mcp.contains("grafana::query") && mcp.contains("Runs a query"),
            "the MCP function has its name and documentation: {mcp}"
        );
    }

    // Scenario: chaque affirmation de la description est vraie (rien n'est sauvé, les erreurs sont du texte, rien n'est contacté)
    #[tokio::test(flavor = "multi_thread")]
    async fn nothing_is_saved_and_errors_come_back_as_text() {
        let fixture = fixture();
        target_session(&fixture, TaggedValue::Int(5)).await;
        let before = fixture
            .sessions
            .load(&SessionId::new("past").expect("an id"))
            .await;
        assert!(
            call(&fixture, "let z = 3; z").await.is_ok(),
            "a variable is defined in the run"
        );
        let gone = call(&fixture, "z").await;
        assert!(gone.is_err(), "nothing was kept for the next call: {gone:?}");
        let after = fixture
            .sessions
            .load(&SessionId::new("past").expect("an id"))
            .await;
        assert_eq!(
            before.expect("loads"),
            after.expect("loads"),
            "the stored session did not change"
        );
        let broken = call(&fixture, "1 +").await;
        assert!(
            broken.is_err_and(|shown| !shown.is_empty()),
            "a syntax error is a text, not a panic"
        );
        let missing = fixture.tool.call(&json!({}), &CancelHandle::new()).await;
        assert!(
            missing.is_err_and(|shown| shown.contains("script")),
            "a missing script is named"
        );
    }

    // Must (inspect.sdd): the output is masked
    #[tokio::test(flavor = "multi_thread")]
    async fn the_output_never_holds_a_declared_secret() {
        let mut redactor = Redactor::new();
        redactor.add_secret("tok-123456").expect("a secret");
        let fixture = fixture_with(redactor);
        target_session(&fixture, TaggedValue::String("Bearer tok-123456".to_owned())).await;
        let shown = text(call(&fixture, "x").await);
        assert!(!shown.contains("tok-123456"), "the secret is masked: {shown}");
    }

    // Must (inspect.sdd): the cancellation of the turn stops the script
    #[tokio::test(flavor = "multi_thread")]
    async fn cancellation_stops_the_script() {
        let fixture = fixture();
        target_session(&fixture, TaggedValue::Int(5)).await;
        let cancel = CancelHandle::new();
        let trigger = cancel.clone();
        let arguments = json!({"script": "loop { }"});
        let (result, ()) = tokio::join!(
            tokio::time::timeout(Duration::from_secs(5), fixture.tool.call(&arguments, &cancel)),
            async move {
                tokio::time::sleep(Duration::from_millis(100)).await;
                trigger.cancel();
            }
        );
        let result = result.expect("the cancellation must stop the script within 5 seconds");
        assert!(result.is_err(), "a cancelled script is an error text: {result:?}");
    }

    // Must (inspect.sdd): the name and the definition are those of the tool
    #[test]
    fn the_tool_answers_its_name_and_its_definition() {
        let fixture = fixture();
        let tool: &dyn NativeTool = &fixture.tool;
        assert_eq!(tool.name(), "rhai_prod_inspect", "the name is the canonical one");
        assert_eq!(
            tool.definition(),
            crate::scratchpad::rhai_prod_inspect_definition()
        );
        assert_eq!(
            tool.definition().get("name"),
            Some(&Value::from("rhai_prod_inspect"))
        );
    }

    // Scenario: l'inspection se voit: a successful call is reported as a `Script` event marked as an inspection,
    // carrying the script and the rendered result.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_successful_call_is_reported_as_an_inspection_script_event() {
        let fixture = fixture();
        target_definition(&fixture).await;
        let arguments = json!({"script": "1 + 1"});
        let rendered = fixture
            .tool
            .call(&arguments, &CancelHandle::new())
            .await
            .expect("the script runs");
        let event = fixture.tool.event(&arguments, Ok(rendered.as_str()));
        let Some(EventKind::Script(record)) = event else {
            panic!("the tool must report a Script event, got {event:?}");
        };
        assert!(
            record.inspection,
            "the event must be marked as an inspection: {record:?}"
        );
        assert_eq!(record.script, "1 + 1", "the event carries the script");
        assert_eq!(record.result, rendered, "the event carries the rendered result");
        assert_eq!(
            record.error, None,
            "a successful call carries no error, got {:?}",
            record.error
        );
    }

    // Scenario: l'inspection se voit: a failed call is reported as a `Script` event marked as an inspection,
    // carrying the script and the error.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_call_is_reported_as_an_inspection_script_event() {
        let fixture = fixture();
        target_definition(&fixture).await;
        let arguments = json!({"script": "1 +"});
        let failure = fixture
            .tool
            .call(&arguments, &CancelHandle::new())
            .await
            .expect_err("a broken script fails");
        let event = fixture.tool.event(&arguments, Err(failure.as_str()));
        let Some(EventKind::Script(record)) = event else {
            panic!("the tool must report a Script event, got {event:?}");
        };
        assert!(
            record.inspection,
            "the event must be marked as an inspection: {record:?}"
        );
        assert_eq!(record.script, "1 +", "the event carries the script");
        assert_eq!(
            record.error.as_deref(),
            Some(failure.as_str()),
            "the event carries the error text"
        );
        assert_eq!(
            record.result, failure,
            "the result holds the error text, as the failed record of a pad run does"
        );
    }

    // Scenario: l'inspection se voit: the event carries the script masked, and the result masked.
    #[test]
    fn the_inspection_event_carries_the_texts_masked() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123456")
            .expect("a seven-character secret is accepted");
        let fixture = fixture_with(redactor);
        let arguments = json!({"script": r#"call("tok-123456")"#});
        let event = fixture.tool.event(&arguments, Ok("answer tok-123456"));
        let Some(EventKind::Script(record)) = event else {
            panic!("the tool must report a Script event, got {event:?}");
        };
        assert!(
            record.inspection,
            "the event must be marked as an inspection: {record:?}"
        );
        assert!(
            !record.script.contains("tok-123456"),
            "the script must be masked, got {}",
            record.script
        );
        assert!(
            !record.result.contains("tok-123456"),
            "the result must be masked, got {}",
            record.result
        );
    }

    // Scenario: l'inspection se voit (choix posé à l'implémentation): a call without a `script` argument never ran
    // a script, it is not reported.
    #[test]
    fn a_call_without_a_script_is_not_reported() {
        let fixture = fixture();
        let event = fixture.tool.event(&json!({}), Ok("anything"));
        assert_eq!(
            event, None,
            "a call that ran no script is not reported, got {event:?}"
        );
    }
}
