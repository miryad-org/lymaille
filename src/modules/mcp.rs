//! Boundary with the remote MCP servers: a tool as a server describes it, the connection errors, the connector traits (listing
//! only, then listing and calling), and a scripted connector for tests. No real transport lives here: the host, or a later lot,
//! connects to a server (`agent-sessions/modules#FR-6`, `agent-sessions/modules#FR-11`, `agent-sessions#CON-5`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::Serialize;
use serde_json::Value;

use crate::session::ImageData;

/// Error of an MCP exchange. Its text never carries an argument of a call nor a secret.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum McpError {
    /// The server no longer answers. The caller may try to reconnect.
    #[error("the MCP server is unreachable: {0}")]
    Unreachable(String),
    /// The server answered with an error: unknown tool, error of the tool, or an unreadable answer. The caller does not
    /// retry.
    #[error("the MCP server failed: {0}")]
    Failed(String),
    /// The server answered beyond one of the limits of the connector (bytes, tools, pages). The text names the crossed
    /// limit, never the content of the answer nor the URL. The caller neither reconnects nor retries: the same server
    /// would answer the same (`miryad-org/lymaille#41`).
    #[error("the MCP server answered beyond a limit: {0}")]
    LimitExceeded(String),
}

/// A tool as an MCP server describes it: its name, its description and its input schema.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct McpTool {
    name: String,
    description: String,
    input_schema: Value,
}

impl McpTool {
    /// Builds a tool from its name, its description and its input schema.
    #[must_use]
    pub fn new(name: &str, description: &str, input_schema: Value) -> Self {
        Self {
            name: name.to_owned(),
            description: description.to_owned(),
            input_schema,
        }
    }

    /// Returns the name the server gives the tool.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the description the server gives the tool.
    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Returns the input schema the server gives the tool.
    #[must_use]
    pub const fn input_schema(&self) -> &Value {
        &self.input_schema
    }
}

/// A notification a server sent on its own.
///
/// It holds the name of the server, the JSON-RPC method and the parameters (`null` when there are none). It carries nothing of the requests of the client: no argument, no header, no URL, no secret.
/// The parameters are the server's data: the host masks them (with its redactor) before it shows or stores them.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[non_exhaustive]
pub struct McpNotification {
    server: String,
    method: String,
    params: Value,
}

impl McpNotification {
    /// Builds a notification from the `server` that sent it, its JSON-RPC `method` and its `params`.
    #[must_use]
    pub fn new(server: &str, method: &str, params: Value) -> Self {
        Self {
            server: server.to_owned(),
            method: method.to_owned(),
            params,
        }
    }

    /// Returns the name of the server that sent the notification.
    #[must_use]
    pub fn server(&self) -> &str {
        &self.server
    }

    /// Returns the JSON-RPC method of the notification, for instance `notifications/tools/list_changed`.
    #[must_use]
    pub fn method(&self) -> &str {
        &self.method
    }

    /// Returns the parameters of the notification, `null` when it has none.
    #[must_use]
    pub const fn params(&self) -> &Value {
        &self.params
    }
}

/// Connector that can only list the tools of a server. A function that receives only this trait cannot call a tool.
pub trait McpLister: Send + Sync {
    /// Lists the tools of the server.
    ///
    /// # Errors
    ///
    /// Returns [`McpError::Unreachable`] when the server does not answer, [`McpError::Failed`] when its answer is
    /// unreadable, and [`McpError::LimitExceeded`] when its answer goes beyond one of the limits of the connector.
    fn list_tools(&self) -> impl Future<Output = Result<Vec<McpTool>, McpError>> + Send;
}

/// Connector that can list the tools of a server and call them.
pub trait McpConnector: McpLister {
    /// Calls the tool of the server that carries the original MCP `name`, with `arguments`, and returns the value it gives.
    ///
    /// # Errors
    ///
    /// Returns [`McpError::Unreachable`] when the server does not answer, [`McpError::Failed`] when the server answers
    /// with an error (unknown tool, error of the tool, unreadable answer), and [`McpError::LimitExceeded`] when its
    /// answer goes beyond one of the limits of the connector.
    fn call_tool(
        &self,
        name: &str,
        arguments: &Value,
    ) -> impl Future<Output = Result<Value, McpError>> + Send;

    /// Calls the tool and gives back the value it renders together with the images it rendered, apart from the
    /// value. The default body calls [`Self::call_tool`] and renders no image: a connector that does not read
    /// the image blocks of the result compiles unchanged. The images carry the bounds of
    /// `src/session/image.sdd`; how many one call keeps is the bound of the connector.
    ///
    /// # Errors
    ///
    /// The same errors as [`Self::call_tool`]: [`McpError::Unreachable`] when the server does not answer,
    /// [`McpError::Failed`] when the server answers with an error, and [`McpError::LimitExceeded`] when its
    /// answer goes beyond one of the limits of the connector.
    fn call_tool_with_images(
        &self,
        name: &str,
        arguments: &Value,
    ) -> impl Future<Output = Result<(Value, Vec<ImageData>), McpError>> + Send {
        async move {
            let value = self.call_tool(name, arguments).await?;
            Ok((value, Vec::new()))
        }
    }

    /// Re-establishes the connection after a loss.
    fn reconnect(&self) -> impl Future<Output = ()> + Send;

    /// Waits for the next notification the server sends on its own, and returns it. `None` means that this connector has
    /// no notification to deliver: the default body returns it at once, so a connector that does not support notifications
    /// compiles unchanged, and a [`ScriptedConnector`] returns it when its script is exhausted. A connector to a real
    /// server waits until a notification arrives and does not return `None` while it lives.
    ///
    /// The host links a connector to the watchers' event hub of the `delegation` domain (this module does not depend on
    /// it). A host loop, with `redact` for its redactor and `hub` for its `EventHub`:
    ///
    /// ```ignore
    /// while let Some(notification) = connector.next_notification().await {
    ///     let params = redact(notification.params());
    ///     hub.notify("mcp", notification.method(), params, clock.now())?;
    /// }
    /// ```
    ///
    /// The source is the built-in `mcp` source; the name of the event is the method of the notification.
    fn next_notification(&self) -> impl Future<Output = Option<McpNotification>> + Send {
        std::future::ready(None)
    }

    /// Takes the next notification the server sent on its own, without waiting: `None` when none is pending, the oldest
    /// one otherwise. Never blocks and never fails. It drains the same source as [`Self::next_notification`]; the
    /// default body returns `None` at once, so a connector that does not support notifications compiles unchanged
    /// (`miryad-org/lymaille#32`).
    fn try_next_notification(&self) -> Option<McpNotification> {
        None
    }
}

/// The images the tool calls of a turn rendered, gathered as the calls complete: the synchronous bridge of the
/// modules deposits them here, and the turn reads them back to store them (`src/modules/mcp.sdd`, task 0.10.0).
/// The bytes follow `src/session/image.sdd`: the `Debug` of the collector shows the images, whose `Debug`
/// carries the media type and the size only, never the bytes.
///
/// The `dead_code` expectation is the one of a delivered-ahead-of-use type: the bridge and the turn feed and
/// read the collector in the rest of the 0.10.0 lot, and the specs of those files do not grant that wiring yet.
#[derive(Debug, Default)]
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt rewrites pub(in crate) into pub(crate), which this lint refuses: both are the crate visibility that unreachable_pub requires"
)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "the bridge (./mcp_module.rs) and the turn consume this collector in the rest of the 0.10.0 lot; nothing constructs it here yet"
    )
)]
pub(crate) struct TurnImageCollector {
    images: Mutex<Vec<ImageData>>,
}

impl TurnImageCollector {
    /// Builds an empty collector.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the bridge feeds the collector in the rest of the 0.10.0 lot; nothing calls it here yet"
        )
    )]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Deposits `image`, the image a tool call rendered; the collector keeps the order of the deposits.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the bridge feeds the collector in the rest of the 0.10.0 lot; nothing calls it here yet"
        )
    )]
    pub(crate) fn push(&self, image: ImageData) {
        self.images
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(image);
    }

    /// Gives back the images the collector holds, in the order they were deposited; the collector keeps them.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the turn reads the collector in the rest of the 0.10.0 lot; nothing calls it here yet"
        )
    )]
    pub(crate) fn images(&self) -> Vec<ImageData> {
        self.images.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Gives back the images the collector holds and empties it: what the collector gave back, it does not
    /// give back anymore.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the turn reads the collector in the rest of the 0.10.0 lot; nothing calls it here yet"
        )
    )]
    pub(crate) fn take(&self) -> Vec<ImageData> {
        let mut held = self.images.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::take(&mut held)
    }
}

/// Scripted connector for tests: a fake server with the tools it exposes, the results of its tools, and programmed
/// failures. It performs no I/O and can be shared between threads.
#[derive(Debug)]
#[non_exhaustive]
pub struct ScriptedConnector {
    state: Mutex<ConnectorState>,
}

/// State of a scripted connector.
#[derive(Debug, Default)]
struct ConnectorState {
    tools: Vec<McpTool>,
    results: BTreeMap<String, Value>,
    failing_tools: BTreeSet<String>,
    unreachable_calls: usize,
    listing_unreachable: bool,
    calls: usize,
    reconnects: usize,
    received: Vec<Value>,
    notifications: VecDeque<McpNotification>,
}

impl ScriptedConnector {
    /// Builds a connector exposing `tools`, with no programmed result and no programmed failure.
    #[must_use]
    pub fn new(tools: Vec<McpTool>) -> Self {
        Self {
            state: Mutex::new(ConnectorState {
                tools,
                ..ConnectorState::default()
            }),
        }
    }

    /// Programs the value that the tool `name` gives when it is called.
    #[must_use]
    pub fn with_result(mut self, name: &str, value: Value) -> Self {
        let _previous = self
            .state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .results
            .insert(name.to_owned(), value);
        self
    }

    /// Programs the next `count` calls to fail with [`McpError::Unreachable`], whatever the tool.
    #[must_use]
    pub fn fail_unreachable(mut self, count: usize) -> Self {
        self.state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .unreachable_calls = count;
        self
    }

    /// Programs the tool `name` to fail with [`McpError::Failed`] when it is called.
    #[must_use]
    pub fn fail_tool(mut self, name: &str) -> Self {
        let _added = self
            .state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .failing_tools
            .insert(name.to_owned());
        self
    }

    /// Programs the listing to fail with [`McpError::Unreachable`].
    #[must_use]
    pub fn listing_unreachable(mut self) -> Self {
        self.state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .listing_unreachable = true;
        self
    }

    /// Programs a notification that [`McpConnector::next_notification`] delivers; they come in the order they are added.
    #[must_use]
    pub fn with_notification(mut self, notification: McpNotification) -> Self {
        self.state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .notifications
            .push_back(notification);
        self
    }

    /// Returns the number of calls received, failed ones included.
    #[must_use]
    pub fn calls(&self) -> usize {
        self.lock().calls
    }

    /// Returns the number of reconnections.
    #[must_use]
    pub fn reconnects(&self) -> usize {
        self.lock().reconnects
    }

    /// Returns the arguments received by each call that reached the server, in order.
    #[must_use]
    pub fn received(&self) -> Vec<Value> {
        self.lock().received.clone()
    }

    /// Locks the state. A poisoned lock is recovered: the fake server keeps answering.
    fn lock(&self) -> MutexGuard<'_, ConnectorState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Answers the listing: the tools, or an unreachable server when the listing is programmed to fail.
    fn listing(&self) -> Result<Vec<McpTool>, McpError> {
        let state = self.lock();
        if state.listing_unreachable {
            return Err(McpError::Unreachable(
                "the listing was programmed to fail".to_owned(),
            ));
        }
        Ok(state.tools.clone())
    }

    /// Answers a call and counts it. A call that reaches the server is recorded with its arguments; a call that finds no
    /// programmed failure gives the programmed result of its tool, or null.
    fn call(&self, name: &str, arguments: &Value) -> Result<Value, McpError> {
        let mut state = self.lock();
        state.calls = state.calls.saturating_add(1);
        if let Some(remaining) = state.unreachable_calls.checked_sub(1) {
            state.unreachable_calls = remaining;
            return Err(McpError::Unreachable(format!(
                "the call to `{name}` was programmed to fail"
            )));
        }
        state.received.push(arguments.clone());
        if !state.tools.iter().any(|tool| tool.name() == name) {
            return Err(McpError::Failed(format!("unknown tool `{name}`")));
        }
        if state.failing_tools.contains(name) {
            return Err(McpError::Failed(format!("tool `{name}` returned an error")));
        }
        Ok(state.results.get(name).cloned().unwrap_or(Value::Null))
    }
}

impl McpLister for ScriptedConnector {
    fn list_tools(&self) -> impl Future<Output = Result<Vec<McpTool>, McpError>> + Send {
        std::future::ready(self.listing())
    }
}

impl McpConnector for ScriptedConnector {
    fn call_tool(
        &self,
        name: &str,
        arguments: &Value,
    ) -> impl Future<Output = Result<Value, McpError>> + Send {
        std::future::ready(self.call(name, arguments))
    }

    // A reconnection counts and never fails: the fake server comes back at once.
    fn reconnect(&self) -> impl Future<Output = ()> + Send {
        {
            let mut state = self.lock();
            state.reconnects = state.reconnects.saturating_add(1);
        }
        std::future::ready(())
    }

    // The scripted notifications come in the order they were programmed; none is left once the script is exhausted.
    fn next_notification(&self) -> impl Future<Output = Option<McpNotification>> + Send {
        std::future::ready(self.lock().notifications.pop_front())
    }

    // The synchronous drain pulls from the same FIFO queue as `next_notification`.
    fn try_next_notification(&self) -> Option<McpNotification> {
        self.lock().notifications.pop_front()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::thread;

    use serde_json::json;

    use super::{
        McpConnector, McpError, McpLister, McpNotification, McpTool, ScriptedConnector, TurnImageCollector,
    };
    use crate::session::{ImageData, ImageMediaType};

    fn assert_send_sync<T: Send + Sync>() {}

    fn echo_tool() -> McpTool {
        McpTool::new(
            "echo",
            "Echoes its input.",
            json!({"type": "object", "properties": {"msg": {"type": "string"}}}),
        )
    }

    fn boom_tool() -> McpTool {
        McpTool::new("boom", "Always fails.", json!({"type": "object"}))
    }

    /// A connector exposing `echo` and `boom`.
    fn two_tools() -> ScriptedConnector {
        ScriptedConnector::new(vec![echo_tool(), boom_tool()])
    }

    // Scenario: le connecteur scripté liste ses tools
    #[tokio::test]
    async fn scripted_connector_lists_its_tools() {
        let connector = two_tools();
        let tools = connector
            .list_tools()
            .await
            .expect("the listing of a reachable fake server succeeds");
        assert_eq!(tools.len(), 2, "both tools must be listed, got {tools:?}");
        let first = tools.first().expect("one tool is listed first");
        assert_eq!(first.name(), "echo", "the first listed tool keeps its name");
        assert_eq!(
            first.description(),
            "Echoes its input.",
            "the description is kept"
        );
        assert_eq!(
            first.input_schema(),
            &json!({"type": "object", "properties": {"msg": {"type": "string"}}}),
            "the input schema is kept as given"
        );
        assert_eq!(
            tools.get(1).map(McpTool::name),
            Some("boom"),
            "the second tool is listed too"
        );
    }

    // Scenario: résultat programmé
    #[tokio::test]
    async fn programmed_result_is_returned_and_arguments_are_recorded() {
        let connector = two_tools().with_result("echo", json!({"ok": true}));
        let arguments = json!({"msg": "hi"});
        let value = connector
            .call_tool("echo", &arguments)
            .await
            .expect("a call to a programmed tool succeeds");
        assert_eq!(
            value,
            json!({"ok": true}),
            "the value programmed for the tool is returned"
        );
        assert_eq!(
            connector.received(),
            vec![json!({"msg": "hi"})],
            "the arguments of the call must be recorded"
        );
        assert_eq!(connector.calls(), 1, "the call must be counted");
    }

    #[tokio::test]
    async fn tool_without_programmed_result_returns_null() {
        let connector = two_tools();
        let value = connector
            .call_tool("echo", &json!({}))
            .await
            .expect("a call to a known tool without programmed result succeeds");
        assert_eq!(value, json!(null), "a tool without programmed result gives null");
    }

    // Scenario: échecs programmés dans l'ordre
    #[tokio::test]
    async fn programmed_failures_are_consumed_in_order() {
        let connector = two_tools().with_result("echo", json!("fine")).fail_unreachable(2);
        let first = connector.call_tool("echo", &json!({})).await;
        let second = connector.call_tool("echo", &json!({})).await;
        let third = connector.call_tool("echo", &json!({})).await;
        assert!(
            matches!(first, Err(McpError::Unreachable(_))),
            "the first call must be Unreachable, got {first:?}"
        );
        assert!(
            matches!(second, Err(McpError::Unreachable(_))),
            "the second call must be Unreachable, got {second:?}"
        );
        assert_eq!(
            third.expect("the third call must succeed"),
            json!("fine"),
            "the third call must give the programmed result"
        );
        assert_eq!(connector.calls(), 3, "the three calls must be counted");
    }

    #[tokio::test]
    async fn unreachable_call_is_counted_but_not_received() {
        let connector = two_tools().fail_unreachable(1);
        let _lost = connector.call_tool("echo", &json!({"msg": "lost"})).await;
        assert_eq!(connector.calls(), 1, "a failed call is still counted");
        assert!(
            connector.received().is_empty(),
            "a call that never reached the server is not received"
        );
    }

    #[tokio::test]
    async fn unknown_tool_also_consumes_a_programmed_unreachable() {
        let connector = two_tools().fail_unreachable(1);
        let first = connector.call_tool("absent", &json!({})).await;
        assert!(
            matches!(first, Err(McpError::Unreachable(_))),
            "the programmed unreachable failure comes before the unknown tool check, got {first:?}"
        );
        let second = connector.call_tool("absent", &json!({})).await;
        assert!(
            matches!(second, Err(McpError::Failed(_))),
            "once the programmed failures are consumed, an unknown tool is Failed, got {second:?}"
        );
    }

    // Scenario: erreur de tool
    #[tokio::test]
    async fn tool_error_is_failed_and_not_unreachable() {
        let connector = two_tools().fail_tool("boom");
        let result = connector.call_tool("boom", &json!({})).await;
        assert!(
            matches!(result, Err(McpError::Failed(_))),
            "an error of the tool must be Failed, got {result:?}"
        );
    }

    // Scenario: tool inconnu
    #[tokio::test]
    async fn unknown_tool_is_failed() {
        let connector = two_tools();
        let result = connector.call_tool("absent", &json!({})).await;
        assert!(
            matches!(result, Err(McpError::Failed(_))),
            "a tool the server does not have must be Failed, got {result:?}"
        );
    }

    #[tokio::test]
    async fn listing_can_be_programmed_unreachable() {
        let connector = two_tools().listing_unreachable();
        let result = connector.list_tools().await;
        assert!(
            matches!(result, Err(McpError::Unreachable(_))),
            "a programmed listing failure must be Unreachable, got {result:?}"
        );
    }

    #[tokio::test]
    async fn reconnect_is_counted_and_never_fails() {
        let connector = two_tools().fail_unreachable(1);
        connector.reconnect().await;
        connector.reconnect().await;
        assert_eq!(connector.reconnects(), 2, "each reconnection must be counted");
        let result = connector.call_tool("echo", &json!({})).await;
        assert!(
            matches!(result, Err(McpError::Unreachable(_))),
            "reconnecting does not consume the programmed failures, got {result:?}"
        );
    }

    #[test]
    fn mcp_tool_serializes_its_fields() {
        let value = serde_json::to_value(echo_tool()).expect("a tool serializes");
        assert_eq!(
            value,
            json!({
                "name": "echo",
                "description": "Echoes its input.",
                "input_schema": {"type": "object", "properties": {"msg": {"type": "string"}}}
            }),
            "a tool serializes with its name, description and input schema"
        );
    }

    #[test]
    fn errors_and_connectors_are_send_and_sync() {
        assert_send_sync::<McpError>();
        assert_send_sync::<McpTool>();
        assert_send_sync::<ScriptedConnector>();
    }

    #[test]
    fn error_texts_are_stable() {
        assert_eq!(
            McpError::Unreachable("timeout".to_owned()).to_string(),
            "the MCP server is unreachable: timeout"
        );
        assert_eq!(
            McpError::Failed("unknown tool".to_owned()).to_string(),
            "the MCP server failed: unknown tool"
        );
        // Scenario (mcp.sdd #8, miryad-org/lymaille#41): display of the crossed limit
        assert_eq!(
            McpError::LimitExceeded("the 1 MiB answer limit".to_owned()).to_string(),
            "the MCP server answered beyond a limit: the 1 MiB answer limit"
        );
    }

    // Scenario (mcp.sdd #5): notifications du serveur
    #[tokio::test]
    async fn scripted_notifications_come_in_order_then_none() {
        let connector = two_tools()
            .with_notification(McpNotification::new(
                "grafana",
                "notifications/tools/list_changed",
                json!(null),
            ))
            .with_notification(McpNotification::new(
                "grafana",
                "notifications/message",
                json!({"level": "info"}),
            ));
        let first = connector
            .next_notification()
            .await
            .expect("the first scripted notification is delivered");
        assert_eq!(first.server(), "grafana", "the server name is kept");
        assert_eq!(
            first.method(),
            "notifications/tools/list_changed",
            "the method is kept"
        );
        assert_eq!(first.params(), &json!(null), "the params are kept");
        let second = connector
            .next_notification()
            .await
            .expect("the second scripted notification is delivered");
        assert_eq!(second.params(), &json!({"level": "info"}), "params are kept");
        assert!(
            connector.next_notification().await.is_none(),
            "an exhausted script delivers nothing more"
        );
    }

    // Scenario: les notifications scriptées se drainent sans attente
    #[test]
    fn scripted_notifications_drain_without_waiting() {
        let connector = two_tools()
            .with_notification(McpNotification::new(
                "grafana",
                "notifications/tools/list_changed",
                json!(null),
            ))
            .with_notification(McpNotification::new(
                "grafana",
                "notifications/message",
                json!({"level": "info"}),
            ));
        let first = connector
            .try_next_notification()
            .expect("the first scripted notification is taken without waiting");
        assert_eq!(
            first.method(),
            "notifications/tools/list_changed",
            "the oldest scripted notification comes first"
        );
        let second = connector
            .try_next_notification()
            .expect("the second scripted notification is taken without waiting");
        assert_eq!(
            second.method(),
            "notifications/message",
            "the order of the script is kept"
        );
        assert!(
            connector.try_next_notification().is_none(),
            "an exhausted script gives nothing more"
        );
        // next_notification draws from the same FIFO queue: nothing is left to deliver. The future is polled
        // without any async runtime, the queue being drained it resolves at once.
        let mut future = std::pin::pin!(connector.next_notification());
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(
            matches!(
                Future::poll(future.as_mut(), &mut context),
                std::task::Poll::Ready(None)
            ),
            "the async read finds the same drained queue"
        );
    }

    /// A connector that only implements the required methods.
    struct Silent;

    impl McpLister for Silent {
        fn list_tools(&self) -> impl Future<Output = Result<Vec<McpTool>, McpError>> + Send {
            std::future::ready(Ok(Vec::new()))
        }
    }

    impl McpConnector for Silent {
        fn call_tool(
            &self,
            _name: &str,
            _arguments: &serde_json::Value,
        ) -> impl Future<Output = Result<serde_json::Value, McpError>> + Send {
            std::future::ready(Ok(json!(null)))
        }

        fn reconnect(&self) -> impl Future<Output = ()> + Send {
            std::future::ready(())
        }
    }

    #[tokio::test]
    async fn connector_without_notifications_compiles_unchanged_and_delivers_none() {
        assert!(
            Silent.try_next_notification().is_none(),
            "the default synchronous body delivers no notification"
        );
        assert!(
            Silent.next_notification().await.is_none(),
            "the default body delivers no notification"
        );
    }

    #[test]
    fn notification_is_send_sync_and_serializes() {
        assert_send_sync::<McpNotification>();
        let value = serde_json::to_value(McpNotification::new("s", "m", json!({"a": 1})))
            .expect("a notification serializes");
        assert_eq!(value, json!({"server": "s", "method": "m", "params": {"a": 1}}));
    }

    // Scenario: un connecteur sans images
    #[tokio::test]
    async fn a_connector_that_only_implements_call_tool_renders_its_value_without_image() {
        let (value, images) = Silent
            .call_tool_with_images("echo", &json!({}))
            .await
            .expect("the default body answers through `call_tool`");
        assert_eq!(
            value,
            json!(null),
            "the default body renders the value of `call_tool`"
        );
        assert!(
            images.is_empty(),
            "the default body renders no image, got {images:?}"
        );
    }

    // Scenario: un connecteur sans images (le corps par défaut passe par `call_tool`, valeurs et arguments inclus)
    #[tokio::test]
    async fn the_default_body_renders_the_programmed_value_without_image() {
        let connector = two_tools().with_result("echo", json!({"ok": true}));
        let (value, images) = connector
            .call_tool_with_images("echo", &json!({"msg": "hi"}))
            .await
            .expect("a call to a programmed tool succeeds");
        assert_eq!(
            value,
            json!({"ok": true}),
            "the value programmed for the tool is rendered"
        );
        assert!(images.is_empty(), "no image is rendered, got {images:?}");
        assert_eq!(
            connector.received(),
            vec![json!({"msg": "hi"})],
            "the default body calls the tool with its arguments"
        );
    }

    // Scenario: les images d'un tool sont rendues à part (collecteur d'images du tour, côté dépôt)
    #[test]
    fn the_turn_image_collector_keeps_the_images_in_order_and_drains_on_take() {
        let collector = TurnImageCollector::new();
        assert!(collector.images().is_empty(), "a new collector holds no image");
        let png = ImageData::new(ImageMediaType::Png, vec![1, 2, 3]);
        let jpeg = ImageData::new(ImageMediaType::Jpeg, vec![4, 5]);
        collector.push(png.clone());
        collector.push(jpeg.clone());
        assert_eq!(
            collector.images(),
            vec![png.clone(), jpeg.clone()],
            "the images are kept in the order they were pushed"
        );
        let taken = collector.take();
        assert_eq!(
            taken,
            vec![png, jpeg],
            "take renders the images the collector holds"
        );
        assert!(
            collector.take().is_empty(),
            "take drains the collector: a second take finds nothing"
        );
    }

    #[test]
    fn the_turn_image_collector_is_send_and_sync() {
        assert_send_sync::<TurnImageCollector>();
    }

    /// Calls the tool `echo` ten times through the shared connector.
    async fn call_ten_times(connector: Arc<ScriptedConnector>) {
        for _ in 0..10 {
            let _value = connector.call_tool("echo", &json!({})).await;
        }
    }

    #[tokio::test]
    async fn connector_is_shared_between_threads() {
        let connector = Arc::new(two_tools().with_result("echo", json!(1)));
        let workers: Vec<_> = (0..4)
            .map(|_| tokio::spawn(call_ten_times(Arc::clone(&connector))))
            .collect();
        for worker in workers {
            worker.await.expect("a calling task must not panic");
        }
        assert_eq!(
            connector.calls(),
            40,
            "forty calls from four tasks must all be counted"
        );
    }

    #[tokio::test]
    async fn poisoned_lock_is_recovered() {
        let connector = Arc::new(two_tools().with_result("echo", json!("after")));
        let poisoner = Arc::clone(&connector);
        let joined = thread::spawn(move || {
            let _guard = poisoner.lock();
            panic!("poisoning the connector lock for the test");
        })
        .join();
        assert!(
            joined.is_err(),
            "the poisoning thread must panic while holding the lock"
        );
        let value = connector
            .call_tool("echo", &json!({}))
            .await
            .expect("a call on a poisoned connector is still answered");
        assert_eq!(
            value,
            json!("after"),
            "the programmed result is still given after the poisoning"
        );
        assert_eq!(
            connector.calls(),
            1,
            "the call after the poisoning must be counted"
        );
    }
}
