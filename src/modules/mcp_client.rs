//! Real MCP connector: reaches a remote server over streamable HTTP through `rmcp`, and implements [`McpConnector`] for a
//! URL and for authentication headers that the host resolves (`agent-sessions/modules#FR-6`, `agent-sessions/modules#FR-9`,
//! `agent-sessions#CON-5`). Everything here exists only with the `mcp-http` Cargo feature, and `rmcp` appears nowhere else.

use std::collections::HashMap;
use std::error::Error as StdError;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use http::{HeaderName, HeaderValue};
use rmcp::ServiceExt as _;
use rmcp::handler::client::ClientHandler;
#[expect(
    deprecated,
    reason = "logging messages are still a server notification that watchers can observe"
)]
use rmcp::model::LoggingMessageNotificationParam;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, CustomNotification, ImageContent, PaginatedRequestParams,
    ResourceUpdatedNotificationParam, TaskStatusNotificationParams, Tool,
};
use rmcp::service::ClientInitializeError;
use rmcp::service::NotificationContext;
use rmcp::service::{Peer, RoleClient, RunningService, ServiceError};
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::transport::streamable_http_client::{
    AuthRequiredError, InsufficientScopeError, StreamableHttpClientTransportConfig,
};
use serde_json::Value;
use tokio::sync::{Mutex, mpsc};
use tokio::time::timeout;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;

use super::mcp::{McpConnector, McpError, McpLister, McpNotification, McpTool};
use super::mcp_auth::{McpAuth, McpHeaders};
use crate::session::{ImageData, ImageMediaType, MAX_IMAGE_BYTES};

/// Configuration of a [`RmcpConnector`]: the URL of the server and the time limits.
#[derive(Clone)]
#[non_exhaustive]
pub struct McpClientConfig {
    url: String,
    request_timeout: Duration,
    connect_timeout: Duration,
    /// Maximum bytes of an answer of the server (`miryad-org/lymaille#41`).
    max_response_bytes: usize,
    /// Maximum tools of a listing (`miryad-org/lymaille#41`).
    max_tools: usize,
    /// Maximum pages of a listing (`miryad-org/lymaille#41`).
    max_pages: usize,
}

/// The default byte cap of an answer: 1 MiB (`miryad-org/lymaille#41`).
const DEFAULT_MAX_RESPONSE_BYTES: usize = 1_048_576;

/// The default cap of a listing: 500 tools (`miryad-org/lymaille#41`).
const DEFAULT_MAX_TOOLS: usize = 500;

/// The default cap of a listing: 20 pages (`miryad-org/lymaille#41`).
const DEFAULT_MAX_PAGES: usize = 20;

/// The images of one call at most (task 0.10.0 of ./`mcp_client.sdd`): the images a result renders beyond this
/// bound are not kept, and a line says so.
const MAX_IMAGES_PER_CALL: usize = 4;

impl McpClientConfig {
    /// Builds a configuration for the server at `url`, with 30 s per request, 10 s to connect, 1 MiB of answer,
    /// 500 tools and 20 pages per listing.
    #[must_use]
    pub fn new(url: &str) -> Self {
        Self {
            url: url.to_owned(),
            request_timeout: Duration::from_secs(30),
            connect_timeout: Duration::from_secs(10),
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            max_tools: DEFAULT_MAX_TOOLS,
            max_pages: DEFAULT_MAX_PAGES,
        }
    }

    /// Sets the time limit of each request.
    #[must_use]
    pub const fn with_request_timeout(mut self, timeout: Duration) -> Self {
        self.request_timeout = timeout;
        self
    }

    /// Sets the time limit of a connection.
    #[must_use]
    pub const fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Sets the maximum bytes of an answer of the server. A value of 0 is accepted as is: every answer then crosses
    /// the cap (`miryad-org/lymaille#41`).
    #[must_use]
    pub const fn with_max_response_bytes(mut self, bytes: usize) -> Self {
        self.max_response_bytes = bytes;
        self
    }

    /// Sets the maximum tools of a listing. A value of 0 is accepted as is: any tool then crosses the cap
    /// (`miryad-org/lymaille#41`).
    #[must_use]
    pub const fn with_max_tools(mut self, tools: usize) -> Self {
        self.max_tools = tools;
        self
    }

    /// Sets the maximum pages of a listing. A value of 0 is accepted as is: any page then crosses the cap
    /// (`miryad-org/lymaille#41`).
    #[must_use]
    pub const fn with_max_pages(mut self, pages: usize) -> Self {
        self.max_pages = pages;
        self
    }
}

impl fmt::Debug for McpClientConfig {
    // Not the URL: it may carry a token in its query. The caps are not secrets: they show.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("McpClientConfig")
            .field("request_timeout", &self.request_timeout)
            .field("connect_timeout", &self.connect_timeout)
            .field("max_response_bytes", &self.max_response_bytes)
            .field("max_tools", &self.max_tools)
            .field("max_pages", &self.max_pages)
            .finish_non_exhaustive()
    }
}

/// One opened session and the generation that identifies it across concurrent calls.
struct Session {
    generation: u64,
    service: RunningService<RoleClient, NotificationRelay>,
}

/// The current session and the last generation opened by the connector.
struct SessionState {
    current: Option<Arc<Session>>,
    generation: u64,
}

/// The result of one request on a particular session generation.
struct Attempt<T> {
    generation: u64,
    result: Result<T, McpError>,
}

/// Connector to a remote MCP server over streamable HTTP. The connection is lazy: it is made by the first listing or call,
/// and a single session serves the concurrent calls.
pub struct RmcpConnector<A> {
    config: McpClientConfig,
    auth: Arc<A>,
    session: Mutex<SessionState>,
    relay: mpsc::Sender<McpNotification>,
    notifications: Mutex<mpsc::Receiver<McpNotification>>,
}

/// Number of server notifications kept while the host does not read them; beyond it the newest ones are dropped.
const NOTIFICATION_CAPACITY: usize = 256;

/// Receives the notifications of the server inside `rmcp` and queues them for [`McpConnector::next_notification`].
/// Protocol bookkeeping of the client's own requests (cancellation, progress, subscription acknowledgement) is not an event
/// for the watchers and is not forwarded. Only what the server sent is queued: no request, no header, no URL.
struct NotificationRelay {
    sender: mpsc::Sender<McpNotification>,
}

impl NotificationRelay {
    /// Queues a notification of `method` with `params` (`null` when it has none or when they cannot be read). A full queue
    /// drops it: the handler of `rmcp` must not wait for the host.
    fn forward(&self, context: &NotificationContext<RoleClient>, method: &str, params: Value) {
        let server = context
            .peer
            .peer_info()
            .and_then(|info| info.server_info.as_ref().map(|server| server.name.clone()))
            .unwrap_or_else(|| "unknown".to_owned());
        let _queued = self
            .sender
            .try_send(McpNotification::new(&server, method, params));
    }
}

impl ClientHandler for NotificationRelay {
    #[expect(
        deprecated,
        reason = "logging messages are a server notification that watchers can still observe"
    )]
    async fn on_logging_message(
        &self,
        params: LoggingMessageNotificationParam,
        context: NotificationContext<RoleClient>,
    ) {
        self.forward(
            &context,
            "notifications/message",
            serde_json::to_value(&params).unwrap_or(Value::Null),
        );
    }

    async fn on_resource_updated(
        &self,
        params: ResourceUpdatedNotificationParam,
        context: NotificationContext<RoleClient>,
    ) {
        self.forward(
            &context,
            "notifications/resources/updated",
            serde_json::to_value(&params).unwrap_or(Value::Null),
        );
    }

    async fn on_resource_list_changed(&self, context: NotificationContext<RoleClient>) {
        self.forward(&context, "notifications/resources/list_changed", Value::Null);
    }

    async fn on_tool_list_changed(&self, context: NotificationContext<RoleClient>) {
        self.forward(&context, "notifications/tools/list_changed", Value::Null);
    }

    async fn on_prompt_list_changed(&self, context: NotificationContext<RoleClient>) {
        self.forward(&context, "notifications/prompts/list_changed", Value::Null);
    }

    async fn on_task_status(
        &self,
        params: TaskStatusNotificationParams,
        context: NotificationContext<RoleClient>,
    ) {
        self.forward(
            &context,
            "notifications/tasks",
            serde_json::to_value(&params).unwrap_or(Value::Null),
        );
    }

    async fn on_custom_notification(
        &self,
        notification: CustomNotification,
        context: NotificationContext<RoleClient>,
    ) {
        self.forward(
            &context,
            &notification.method,
            notification.params.unwrap_or(Value::Null),
        );
    }
}

impl<A: McpAuth> RmcpConnector<A> {
    /// Builds a connector for the server of `config`. It does not connect.
    ///
    /// The host MUST have installed a rustls crypto provider (for instance
    /// `rustls::crypto::ring::default_provider().install_default()`) before the first listing or call: the library does not
    /// choose one, and `rmcp` panics when it builds its HTTP client without one.
    #[must_use]
    pub fn new(config: McpClientConfig, auth: Arc<A>) -> Self {
        let (relay, receiver) = mpsc::channel(NOTIFICATION_CAPACITY);
        Self {
            config,
            auth,
            session: Mutex::new(SessionState {
                current: None,
                generation: 0,
            }),
            relay,
            notifications: Mutex::new(receiver),
        }
    }

    /// Opens one transport with `headers`, without retrying a refusal.
    async fn open_session_once(
        &self,
        headers: McpHeaders,
    ) -> Result<RunningService<RoleClient, NotificationRelay>, McpError> {
        let mut transport_config = StreamableHttpClientTransportConfig::with_uri(self.config.url.as_str())
            .custom_headers(custom_headers(&headers)?);
        if let Some(token) = headers.bearer() {
            transport_config = transport_config.auth_header(token);
        }
        // The byte cap of the connector is the byte cap of the transport: `rmcp` then refuses an answer beyond it
        // instead of reading it (`miryad-org/lymaille#41`).
        transport_config.max_sse_event_size = self.config.max_response_bytes;
        transport_config.max_json_response_size = self.config.max_response_bytes;
        let transport = StreamableHttpClientTransport::from_config(transport_config);
        timeout(
            self.config.connect_timeout,
            NotificationRelay {
                sender: self.relay.clone(),
            }
            .serve(transport),
        )
        .await
        .map_err(|_elapsed| McpError::Unreachable("the connection timed out".to_owned()))?
        .map_err(|error| initialize_error(&error))
    }

    /// Returns the current session, opening it first when there is none. A refusal during the handshake is renewed and
    /// retried once while the session lock is held, so concurrent callers cannot open competing sessions.
    async fn current_session(&self) -> Result<Arc<Session>, McpError> {
        let mut state = self.session.lock().await;
        if let Some(open) = state.current.as_ref()
            && !open.service.is_closed()
        {
            return Ok(Arc::clone(open));
        }
        let mut retried = false;
        loop {
            let headers = self.auth.headers().await?;
            let opened = match self.open_session_once(headers).await {
                Ok(opened) => opened,
                Err(error) if !retried && is_refused(&error) => {
                    self.auth.refused().await;
                    retried = true;
                    continue;
                }
                Err(error) => return Err(error),
            };
            let generation = state.generation.saturating_add(1);
            state.generation = generation;
            let session = Arc::new(Session {
                generation,
                service: opened,
            });
            state.current = Some(Arc::clone(&session));
            drop(state);
            return Ok(session);
        }
    }

    /// Bounds a request by the request time limit. The request had left: an elapsed limit is [`McpError::TimedOut`],
    /// not an unreachable server.
    async fn bounded<T>(
        &self,
        request: impl Future<Output = Result<T, ServiceError>>,
    ) -> Result<T, McpError> {
        timeout(self.config.request_timeout, request)
            .await
            .map_err(|_elapsed| McpError::TimedOut)?
            .map_err(|error| service_error(&error))
    }

    /// Follows the cursor of `tools/list` page by page, stopping at the caps of the configuration
    /// (`miryad-org/lymaille#41`): a listing beyond `max_pages` pages or beyond `max_tools` tools fails with
    /// `LimitExceeded`; nothing is silently truncated.
    async fn list_all_pages(&self, peer: &Peer<RoleClient>) -> Result<Vec<Tool>, McpError> {
        let mut tools: Vec<Tool> = Vec::new();
        let mut cursor: Option<String> = None;
        let mut pages = 0usize;
        loop {
            let params = cursor
                .as_ref()
                .map(|next| PaginatedRequestParams::default().with_cursor(Some(next.clone())));
            let page = self.bounded(peer.list_tools(params)).await?;
            tools.extend(page.tools);
            pages = pages.saturating_add(1);
            if pages > self.config.max_pages {
                return Err(McpError::LimitExceeded(format!(
                    "the listing went beyond max_pages ({} pages)",
                    self.config.max_pages
                )));
            }
            if tools.len() > self.config.max_tools {
                return Err(McpError::LimitExceeded(format!(
                    "the listing went beyond max_tools ({} tools)",
                    self.config.max_tools
                )));
            }
            let Some(next) = page.next_cursor else {
                break;
            };
            cursor = Some(next);
        }
        Ok(tools)
    }

    /// Reports a refusal of the authentication (HTTP 401) only when `generation` is still current. The first caller
    /// to observe that generation calls the host and removes the session; later callers reuse the replacement. Each
    /// caller keeps an `Arc` to its session while its request is in flight, so removing the current session cannot
    /// cancel another call on the old generation (task 0.13.0).
    async fn note_refused(&self, generation: u64) {
        let mut state = self.session.lock().await;
        let is_current = state
            .current
            .as_ref()
            .is_some_and(|session| session.generation == generation);
        if is_current {
            self.auth.refused().await;
            state.current = None;
        }
    }

    /// Lists all pages on one session generation. Opening errors are returned directly; request errors stay in the
    /// attempt so the caller can compare their generation with the current session.
    async fn list_once(&self) -> Result<Attempt<Vec<McpTool>>, McpError> {
        let session = self.current_session().await?;
        let result = self
            .list_all_pages(session.service.peer())
            .await
            .map(|tools| tools.iter().map(mcp_tool).collect());
        Ok(Attempt {
            generation: session.generation,
            result,
        })
    }

    /// Calls the tool once on one session generation, opening the session first when there is none.
    async fn call_once(&self, name: &str, arguments: &Value) -> Result<Attempt<CallToolResult>, McpError> {
        let params = call_params(name, arguments)?;
        let session = self.current_session().await?;
        let result = self.bounded(session.service.peer().call_tool(params)).await;
        Ok(Attempt {
            generation: session.generation,
            result,
        })
    }

    /// Calls the tool, retrying once after a refusal of the authentication (HTTP 401): the current generation is
    /// reported once, the session is replaced, and the call starts over with fresh headers (task 0.13.0). The second
    /// refusal is given back as is; a 403 is not retried.
    async fn call_once_with_retry(&self, name: &str, arguments: &Value) -> Result<CallToolResult, McpError> {
        match self.call_once(name, arguments).await? {
            Attempt {
                generation,
                result: Err(error),
            } if is_refused(&error) => {
                self.note_refused(generation).await;
                self.call_once(name, arguments).await?.result
            }
            Attempt { result, .. } => result,
        }
    }
}

impl<A> fmt::Debug for RmcpConnector<A> {
    // Neither the URL nor the headers: they may be secrets.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RmcpConnector")
            .field("request_timeout", &self.config.request_timeout)
            .field("connect_timeout", &self.config.connect_timeout)
            .finish_non_exhaustive()
    }
}

/// Converts the custom headers for the transport, read through [`McpHeaders::custom`]. An invalid header is refused
/// without showing its value.
fn custom_headers(headers: &McpHeaders) -> Result<HashMap<HeaderName, HeaderValue>, McpError> {
    let mut converted = HashMap::new();
    for (name, value) in headers.custom() {
        let header_name = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_error| McpError::Failed(format!("invalid header name `{name}`")))?;
        let mut header_value = HeaderValue::from_str(value)
            .map_err(|_error| McpError::Failed(format!("invalid value for the header `{name}`")))?;
        header_value.set_sensitive(true);
        let _previous = converted.insert(header_name, header_value);
    }
    Ok(converted)
}

/// Converts a tool of `rmcp`.
fn mcp_tool(tool: &Tool) -> McpTool {
    McpTool::new(
        &tool.name,
        tool.description.as_deref().unwrap_or(""),
        Value::Object((*tool.input_schema).clone()),
    )
}

/// The fixed text of a refusal of the authentication (HTTP 401) classified by type (`rmcp`'s `AuthRequiredError`, a
/// 401 with a challenge): the one retry of task 0.13.0 keys on it.
const AUTH_REFUSED: &str = "the server requires authentication (HTTP 401)";

/// The fixed text of a refusal of the authentication (HTTP 401) read in the text of the transport (a 401 without a
/// challenge): the one retry of task 0.13.0 keys on it too.
const REQUEST_REFUSED: &str = "the server refused the request (HTTP 401)";

/// Classifies an error of the transport: by type when `rmcp` lets us name it, else by its text.
fn classify(error: &(dyn StdError + 'static)) -> McpError {
    let mut current = Some(error);
    while let Some(cause) = current {
        if cause.downcast_ref::<AuthRequiredError>().is_some() {
            return McpError::Failed(AUTH_REFUSED.to_owned());
        }
        if cause.downcast_ref::<InsufficientScopeError>().is_some() {
            return McpError::Failed("the server refuses the scope of the token (HTTP 403)".to_owned());
        }
        current = cause.source();
    }
    classify_text(&error.to_string())
}

/// Tells whether an error is the refusal of the authentication (HTTP 401): the listing or the call is then retried
/// once, after [`McpAuth::refused`] and a new session (task 0.13.0). The two texts are the fixed ones of
/// [`classify`] and [`classify_text`]: a 401 with a challenge is classified by type, a 401 without one by text. A
/// 403 is not a refusal of the authentication: it is never retried.
fn is_refused(error: &McpError) -> bool {
    matches!(
        error,
        McpError::Failed(text) if text == AUTH_REFUSED || text == REQUEST_REFUSED
    )
}

/// The three digits that follow `marker` in `text`, if any.
fn status_after(text: &str, marker: &str) -> Option<String> {
    let (_, rest) = text.split_once(marker)?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).take(3).collect();
    (digits.len() == 3).then_some(digits)
}

/// The run of digits that follows `marker` in `text`, if any.
fn digits_after(text: &str, marker: &str) -> Option<String> {
    let (_, rest) = text.split_once(marker)?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    (!digits.is_empty()).then_some(digits)
}

/// Fallback of [`classify`]: `HttpStatusError` is not reachable through the `source` chain of the transport error (only its
/// text is), and the errors that carry a `reqwest::Error` cannot be named without depending on `reqwest`, so the text is
/// read. The texts are those of `rmcp` 3.11.0 (`unexpected server response: HTTP 403 Forbidden: ...` for a refusal,
/// `... error: HTTP 503` for a 429 or a 5xx); a test per case warns when `rmcp` changes them. Any other text is never
/// rendered: it carries the URL of the server, which may hold a token. The body of the answer is never repeated.
fn classify_text(text: &str) -> McpError {
    // `StreamableHttpError::ResponseBodyTooLarge` (rmcp 3.11) is `StreamableHttpError<reqwest::Error>`: not nameable
    // without depending on `reqwest`, so its text is read. It names the cap the transport received, which is
    // `max_response_bytes` of the configuration (`miryad-org/lymaille#41`).
    if let Some(size) = digits_after(text, "HTTP response body exceeded the maximum size of ") {
        return McpError::LimitExceeded(format!(
            "the answer of the server went beyond max_response_bytes ({size} bytes)"
        ));
    }
    if let Some(status) = status_after(text, "unexpected server response: HTTP ")
        && status.starts_with('4')
    {
        return McpError::Failed(format!("the server refused the request (HTTP {status})"));
    }
    McpError::Unreachable(status_after(text, "error: HTTP ").map_or_else(
        || "the transport to the server failed".to_owned(),
        |status| format!("the server answered HTTP {status}"),
    ))
}

/// Converts the error of the handshake.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "the error enums of `rmcp` are non-exhaustive: any other error is an unusable answer"
)]
fn initialize_error(error: &ClientInitializeError) -> McpError {
    match error {
        ClientInitializeError::TransportError { error: transport, .. } => classify(transport),
        ClientInitializeError::ConnectionClosed(_) => {
            McpError::Unreachable("the server closed the connection during the handshake".to_owned())
        }
        _ => McpError::Failed("the server answered the handshake with an unusable result".to_owned()),
    }
}

/// Converts the error of a request.
#[expect(
    clippy::wildcard_enum_match_arm,
    reason = "the error enums of `rmcp` are non-exhaustive: any other error is an unusable answer"
)]
fn service_error(error: &ServiceError) -> McpError {
    match error {
        ServiceError::McpError(data) => McpError::Failed(data.message.to_string()),
        ServiceError::TransportSend(transport) => classify(transport),
        ServiceError::Timeout { .. } => McpError::TimedOut,
        ServiceError::TransportClosed | ServiceError::Cancelled { .. } => {
            McpError::Unreachable("the request did not complete".to_owned())
        }
        _ => McpError::Failed("the server answered the request with an unusable result".to_owned()),
    }
}

/// The error of a tool result marked as an error: the server text, else the fixed one. `None` when the result
/// is not an error.
fn tool_error(result: &CallToolResult) -> Option<McpError> {
    (result.is_error == Some(true)).then(|| {
        let texts: String = result
            .content
            .iter()
            .filter_map(|block| block.as_text().map(|text| text.text.as_str()))
            .collect();
        let text = if texts.is_empty() {
            "the tool returned an error".to_owned()
        } else {
            texts
        };
        McpError::Failed(text)
    })
}

/// The texts a tool result renders, concatenated.
fn tool_texts(result: &CallToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(|block| block.as_text().map(|text| text.text.as_str()))
        .collect()
}

/// Tells whether a result renders image blocks: the conversion of task 0.12.0 does not apply to them
/// (`./mcp_client.sdd`, « sans image »).
fn renders_images(result: &CallToolResult) -> bool {
    result.content.iter().any(|block| block.as_image().is_some())
}

/// The conversion of task 0.12.0 (breaking, `./mcp_client.sdd`): a text that reads entirely as a JSON
/// object or array becomes that value — the leading and trailing blanks are omitted for the reading —;
/// any other text stays unchanged, blanks included.
fn json_text_or_value(text: String) -> Value {
    let trimmed = text.trim();
    if trimmed.starts_with(['{', '['])
        && let Ok(value) = serde_json::from_str::<Value>(trimmed)
    {
        return value;
    }
    Value::String(text)
}

/// Converts the result of a tool: the error text, else the structured content, else the concatenated
/// texts, converted when they read entirely as a JSON object or array and the result renders no image
/// (task 0.12.0 of `./mcp_client.sdd`).
fn tool_value(result: &CallToolResult) -> Result<Value, McpError> {
    if let Some(error) = tool_error(result) {
        return Err(error);
    }
    if let Some(structured) = &result.structured_content {
        return Ok(structured.clone());
    }
    if renders_images(result) {
        return Ok(Value::String(tool_texts(result)));
    }
    Ok(json_text_or_value(tool_texts(result)))
}

/// The media type of `src/session/image.sdd` that the MIME name of an image block names, if any.
fn media_type_of(mime_type: &str) -> Option<ImageMediaType> {
    match mime_type {
        "image/png" => Some(ImageMediaType::Png),
        "image/jpeg" => Some(ImageMediaType::Jpeg),
        "image/webp" => Some(ImageMediaType::Webp),
        _ => None,
    }
}

/// Tells whether the first bytes of an image match its declared media type: the PNG signature, the JPEG start of
/// sequence, or the RIFF and WEBP markers of a WebP container. The check the submission of a user image runs
/// (`src/session/image.sdd`), which keeps it private.
fn first_bytes_match(media_type: ImageMediaType, bytes: &[u8]) -> bool {
    match media_type {
        ImageMediaType::Png => bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
        ImageMediaType::Jpeg => bytes.starts_with(&[0xFF, 0xD8, 0xFF]),
        ImageMediaType::Webp => {
            bytes.get(..4).is_some_and(|head| head == b"RIFF")
                && bytes.get(8..12).is_some_and(|tail| tail == b"WEBP")
        }
    }
}

/// Processes one image block of a result: the bounds of `src/session/image.sdd` — a supported media type, a
/// base64 that reads, a size within [`MAX_IMAGE_BYTES`], and first bytes matching the declared type — then the
/// bound of four images per call. The kept image goes to `kept`, and the line the value carries for the block
/// goes to `lines`. A refusal has its line and carries nothing of the content of the image.
fn image_line(image: &ImageContent, kept: &mut Vec<ImageData>, lines: &mut Vec<String>) {
    let Some(media_type) = media_type_of(&image.mime_type) else {
        lines.push("[image refused: unsupported media type]".to_owned());
        return;
    };
    let Ok(bytes) = STANDARD.decode(image.data.as_str()) else {
        lines.push("[image refused: unreadable base64]".to_owned());
        return;
    };
    if bytes.len() > MAX_IMAGE_BYTES {
        lines.push("[image refused: image too large]".to_owned());
        return;
    }
    if !first_bytes_match(media_type, &bytes) {
        lines.push("[image refused: bytes do not match the declared type]".to_owned());
        return;
    }
    if kept.len() >= MAX_IMAGES_PER_CALL {
        lines.push(format!(
            "[image not kept: beyond {MAX_IMAGES_PER_CALL} images per call]"
        ));
        return;
    }
    let size = bytes.len();
    kept.push(ImageData::new(media_type, bytes));
    lines.push(format!("[image {}, {size} octets]", image.mime_type));
}

/// Converts a tool result that may carry image blocks (task 0.10.0 of ./`mcp_client.sdd`): the value follows the
/// rules of [`tool_value`] — the error text, else the structured content, else the texts followed by one line
/// per image block — and the kept images come back apart from the value. The texts convert when they read
/// entirely as a JSON object or array and the result renders no image (task 0.12.0).
fn tool_result_with_images(result: &CallToolResult) -> Result<(Value, Vec<ImageData>), McpError> {
    if let Some(error) = tool_error(result) {
        return Err(error);
    }
    let mut images: Vec<ImageData> = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    for block in &result.content {
        if let Some(image) = block.as_image() {
            image_line(image, &mut images, &mut lines);
        }
    }
    let texts = tool_texts(result);
    let value = match &result.structured_content {
        Some(structured) => structured.clone(),
        None if lines.is_empty() => json_text_or_value(texts),
        None => Value::String(format!("{texts}\n{}", lines.join("\n"))),
    };
    Ok((value, images))
}

impl<A: McpAuth> McpLister for RmcpConnector<A> {
    // Task 0.13.0: a listing refused by HTTP 401 calls `refused`, drops the session and starts over once; the
    // second refusal is given back as is. A 403 is not retried.
    async fn list_tools(&self) -> Result<Vec<McpTool>, McpError> {
        match self.list_once().await? {
            Attempt {
                generation,
                result: Err(error),
            } if is_refused(&error) => {
                self.note_refused(generation).await;
                self.list_once().await?.result
            }
            Attempt { result, .. } => result,
        }
    }
}

/// The parameters of a `tools/call` request: the arguments of a tool are a JSON object, or null.
fn call_params(name: &str, arguments: &Value) -> Result<CallToolRequestParams, McpError> {
    let mut params = CallToolRequestParams::new(name.to_owned());
    match arguments {
        Value::Null => {}
        Value::Object(map) => params = params.with_arguments(map.clone()),
        Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => {
            return Err(McpError::Failed(
                "the arguments of a tool must be a JSON object".to_owned(),
            ));
        }
    }
    Ok(params)
}

impl<A: McpAuth> McpConnector for RmcpConnector<A> {
    // Task 0.13.0: a call refused by HTTP 401 calls `refused`, drops the session and starts over once; the second
    // refusal is given back as is. A 403 is not retried.
    async fn call_tool(&self, name: &str, arguments: &Value) -> Result<Value, McpError> {
        let result = self.call_once_with_retry(name, arguments).await?;
        tool_value(&result)
    }

    // The images of the result come back apart from the value, which carries one line per image block
    // (task 0.10.0 of ./mcp_client.sdd): the bounds are those of `src/session/image.sdd`, four images at most
    // per call. The same one retry after a refusal of the authentication as above.
    async fn call_tool_with_images(
        &self,
        name: &str,
        arguments: &Value,
    ) -> Result<(Value, Vec<ImageData>), McpError> {
        let result = self.call_once_with_retry(name, arguments).await?;
        tool_result_with_images(&result)
    }

    // The session is dropped; the next listing or call asks the host for fresh headers and opens a new one.
    async fn reconnect(&self) {
        self.session.lock().await.current = None;
    }

    // Waits for the next notification of the server, whichever session delivered it: the queue outlives a reconnection. It
    // does not open the session (the first listing or call does), and it waits for ever when the server sends none.
    async fn next_notification(&self) -> Option<McpNotification> {
        self.notifications.lock().await.recv().await
    }

    // Takes what the bounded channel already holds, without waiting: the same rules of content and of the 256-deep
    // overflow as above. A channel that is empty, closed, or held by a concurrent reader gives `None` at once.
    fn try_next_notification(&self) -> Option<McpNotification> {
        self.notifications.try_lock().ok()?.try_recv().ok()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::Duration;

    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::time::timeout;

    use base64::{Engine as _, engine::general_purpose::STANDARD};

    use crate::session::{ImageMediaType, MAX_IMAGE_BYTES};

    use rmcp::model::ServerJsonRpcMessage;
    use rmcp::service::{RoleClient, serve_directly};
    use rmcp::transport::Transport;

    use super::{
        McpAuth, McpClientConfig, McpConnector as _, McpError, McpHeaders, McpLister as _, McpNotification,
        NotificationRelay, RmcpConnector,
    };

    /// Number of notifications the flooding fake server sends: more than the capacity of the queue (256).
    const FLOOD: u32 = 300;

    /// Body of the error answers: it must never show in an error.
    const BODY_SECRET: &str = "{\"error\":\"s3cr3t-body\"}";

    /// What the fake server does with the requests it receives.
    #[derive(Debug, Clone, Copy)]
    enum Mode {
        /// Answers like a healthy MCP server.
        Normal,
        /// Answers every request with this HTTP status, this `WWW-Authenticate` header and a body holding a secret.
        Status(u16, Option<&'static str>),
        /// Never answers the JSON-RPC method of this name.
        Hang(&'static str),
        /// Answers the JSON-RPC method of this name only after a delay longer than the request time limit of the
        /// connector: the answer arrives after the connector has given up.
        Late(&'static str),
        /// Closes the connection without answering.
        Drop,
        /// Answers `initialize` with a result that is not an initialize result.
        BadInitialize,
        /// Answers `initialize` with HTTP 200 and an empty body.
        EmptyAnswer,
        /// Answers `initialize` with HTTP 200 and a body that is not JSON.
        NotJson,
        /// Answers the first page of `tools/list` with an event stream: two notifications, then the result.
        Notify,
        /// Like `Notify`, but sends 300 numbered notifications before the result.
        Flood,
        /// Answers `tools/list` with a single tool whose description is far beyond 4 KiB (`miryad-org/lymaille#41`).
        BigList,
        /// Answers the tool `big` with a text far beyond 4 KiB (`miryad-org/lymaille#41`).
        BigCall,
        /// Answers `tools/list` with one tool per page and `count` pages in all (`miryad-org/lymaille#41`).
        Pages(usize),
        /// Answers `tools/list` with a single SSE event holding an answer far beyond 4 KiB (`miryad-org/lymaille#41`).
        SseBig,
        /// Answers 401 with a challenge while a request carries this bearer token, and answers like a healthy
        /// server otherwise (task 0.13.0 of ./`mcp_client.sdd`).
        RefuseBearer(&'static str),
        /// Answers `tools/call` with this HTTP status when the optional bearer token matches. Other methods and
        /// tokens are answered like a healthy server (task 0.13.0 of ./`mcp_client.sdd`).
        RefuseCall {
            status: u16,
            bearer: Option<&'static str>,
            challenge: Option<&'static str>,
        },
    }

    /// A request the fake server received: its JSON-RPC method (empty when it has none), its headers, in lower case,
    /// and its JSON-RPC message.
    #[derive(Debug, Clone)]
    struct Seen {
        method: String,
        headers: BTreeMap<String, String>,
        message: Value,
    }

    /// Minimal HTTP/1.1 MCP server on a local port: JSON answers only, one request per connection.
    struct FakeServer {
        addr: SocketAddr,
        seen: Arc<Mutex<Vec<Seen>>>,
        /// TCP connections accepted, whether or not a full HTTP request followed.
        connections: Arc<AtomicUsize>,
    }

    impl FakeServer {
        async fn start(mode: Mode) -> Self {
            Self::start_with_refusal_barrier(mode, None).await
        }

        /// Starts a server whose refused calls can be held until a chosen number of them has arrived. The barrier is
        /// shared by the connection tasks, so two simultaneous calls can both receive their refusal before either
        /// connector call retries.
        async fn start_with_refusal_barrier(mode: Mode, barrier: Option<Arc<tokio::sync::Barrier>>) -> Self {
            install_tls_provider();
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("a local port can be bound");
            let addr = listener.local_addr().expect("a bound listener has an address");
            let seen = Arc::new(Mutex::new(Vec::new()));
            let accepted = Arc::clone(&seen);
            let connections = Arc::new(AtomicUsize::new(0));
            let _acceptor = tokio::spawn(accept_loop(
                listener,
                mode,
                accepted,
                Arc::clone(&connections),
                barrier,
            ));
            Self {
                addr,
                seen,
                connections,
            }
        }

        fn url(&self) -> String {
            format!("http://{}/mcp", self.addr)
        }

        /// The URL of the server with a fake secret in its query.
        fn url_with_secret(&self) -> String {
            format!("http://{}/mcp?token=s3cr3t", self.addr)
        }

        fn connections(&self) -> usize {
            self.connections.load(Ordering::SeqCst)
        }

        fn seen(&self) -> Vec<Seen> {
            self.seen.lock().unwrap_or_else(PoisonError::into_inner).clone()
        }

        fn methods(&self) -> Vec<String> {
            self.seen().into_iter().map(|request| request.method).collect()
        }
    }

    /// Accepts the connections of the fake server, one task each.
    async fn accept_loop(
        listener: TcpListener,
        mode: Mode,
        seen: Arc<Mutex<Vec<Seen>>>,
        connections: Arc<AtomicUsize>,
        refusal_barrier: Option<Arc<tokio::sync::Barrier>>,
    ) {
        while let Ok((stream, _peer)) = listener.accept().await {
            let _previous = connections.fetch_add(1, Ordering::SeqCst);
            let _connection = tokio::spawn(serve_connection(
                stream,
                mode,
                Arc::clone(&seen),
                refusal_barrier.clone(),
            ));
        }
    }

    /// Installs the TLS provider that the host owns in production. An error means one is already installed.
    fn install_tls_provider() {
        let _installed = rustls::crypto::ring::default_provider().install_default();
    }

    type Request = (String, BTreeMap<String, String>, Vec<u8>);

    /// Reads one HTTP request: its method, its headers (names in lower case) and its body.
    async fn read_request(stream: &mut TcpStream) -> Option<Request> {
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 1024];
        let head_end = loop {
            if let Some(position) = buffer.windows(4).position(|window| window == b"\r\n\r\n") {
                break position;
            }
            let read = stream.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            buffer.extend_from_slice(chunk.get(..read)?);
        };
        let head = String::from_utf8_lossy(buffer.get(..head_end)?).into_owned();
        let mut lines = head.split("\r\n");
        let method = lines.next()?.split(' ').next()?.to_owned();
        let mut headers = BTreeMap::new();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                let _previous = headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
            }
        }
        let length: usize = headers
            .get("content-length")
            .and_then(|value| value.parse().ok())
            .unwrap_or(0);
        let mut body = buffer.get(head_end.checked_add(4)?..)?.to_vec();
        while body.len() < length {
            let read = stream.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            body.extend_from_slice(chunk.get(..read)?);
        }
        Some((method, headers, body))
    }

    /// Writes one HTTP answer and closes the connection.
    async fn respond(stream: &mut TcpStream, status: u16, extra: &[(&str, &str)], body: &str) {
        let mut answer = format!(
            "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n",
            body.len()
        );
        for (name, value) in extra {
            answer.extend(format!("{name}: {value}\r\n").chars());
        }
        answer.push_str("\r\n");
        answer.push_str(body);
        let _written = stream.write_all(answer.as_bytes()).await;
        let _closed = stream.shutdown().await;
    }

    /// Records the request as received and returns its `authorization` header, when any.
    fn record_request(
        seen: &Mutex<Vec<Seen>>,
        method: String,
        headers: BTreeMap<String, String>,
        message: &Value,
    ) -> Option<String> {
        let authorization = headers.get("authorization").cloned();
        seen.lock().unwrap_or_else(PoisonError::into_inner).push(Seen {
            method,
            headers,
            message: message.clone(),
        });
        authorization
    }

    /// Answers every request with the status `code` and its challenge, when any.
    async fn answer_status(stream: &mut TcpStream, code: u16, challenge: Option<&'static str>) {
        let extra: Vec<(&str, &str)> = challenge
            .map(|value| ("www-authenticate", value))
            .into_iter()
            .collect();
        respond(stream, code, &extra, BODY_SECRET).await;
    }

    /// Tells whether `authorization` carries exactly this bearer token.
    fn has_bearer(authorization: Option<&str>, token: &str) -> bool {
        authorization.and_then(|value| value.strip_prefix("Bearer ")) == Some(token)
    }

    /// Task 0.13.0: answers 401 with a challenge when `authorization` carries the refused bearer token, and tells
    /// so; otherwise answers nothing and the request is served like `Mode::Normal`.
    async fn answer_refused_token(stream: &mut TcpStream, authorization: Option<&str>, bad: &str) -> bool {
        let refused_token = format!("Bearer {bad}");
        if authorization == Some(refused_token.as_str()) {
            respond(
                stream,
                401,
                &[("www-authenticate", "Bearer realm=\"mcp\"")],
                BODY_SECRET,
            )
            .await;
            true
        } else {
            false
        }
    }

    /// Answers a request refused by one of the authentication modes, and tells whether it was handled. The optional
    /// barrier holds concurrent `RefuseCall` responses until all of them have arrived.
    async fn answer_refused_request(
        stream: &mut TcpStream,
        mode: Mode,
        method: &str,
        authorization: Option<&str>,
        refusal_barrier: Option<&Arc<tokio::sync::Barrier>>,
    ) -> bool {
        if let Mode::RefuseBearer(bad) = mode {
            return answer_refused_token(stream, authorization, bad).await;
        }
        let Mode::RefuseCall {
            status,
            bearer,
            challenge,
        } = mode
        else {
            return false;
        };
        if method != "tools/call" || !bearer.is_none_or(|bad| has_bearer(authorization, bad)) {
            return false;
        }
        if let Some(barrier) = refusal_barrier {
            let _wait = barrier.wait().await;
        }
        answer_status(stream, status, challenge).await;
        true
    }

    /// Writes an event stream answer holding server notifications (two, or `FLOOD` numbered ones), then the JSON-RPC
    /// answer, and closes.
    async fn respond_with_notifications(stream: &mut TcpStream, answer: &Value, flood: bool) {
        let mut events: Vec<Value> = Vec::new();
        if flood {
            for number in 0..FLOOD {
                events.push(json!({"jsonrpc": "2.0", "method": "notifications/message",
                    "params": {"level": "info", "data": number}}));
            }
        } else {
            events.push(json!({"jsonrpc": "2.0", "method": "notifications/message",
                "params": {"level": "info", "data": "disk almost full"}}));
            events.push(json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}));
        }
        events.push(answer.clone());
        let lines: Vec<String> = events.iter().map(|event| format!("data: {event}")).collect();
        let body = format!("{}\n\n", lines.join("\n\n"));
        let head = format!(
            "HTTP/1.1 200 X\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        let _written = stream.write_all(format!("{head}{body}").as_bytes()).await;
        let _closed = stream.shutdown().await;
    }

    /// Writes an event stream answer holding a single event: the JSON-RPC answer itself, however large it is, then
    /// closes. The event alone then crosses the byte cap of the transport (`miryad-org/lymaille#41`).
    async fn respond_with_one_event(stream: &mut TcpStream, answer: &Value) {
        let body = format!("data: {answer}\n\n");
        let head = format!(
            "HTTP/1.1 200 X\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
            body.len()
        );
        let _written = stream.write_all(format!("{head}{body}").as_bytes()).await;
        let _closed = stream.shutdown().await;
    }

    async fn serve_connection(
        mut stream: TcpStream,
        mode: Mode,
        seen: Arc<Mutex<Vec<Seen>>>,
        refusal_barrier: Option<Arc<tokio::sync::Barrier>>,
    ) {
        let Some((http_method, headers, body)) = read_request(&mut stream).await else {
            return;
        };
        let message: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let method = message
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let authorization = record_request(&seen, method.clone(), headers, &message);
        if http_method != "POST" {
            respond(&mut stream, 405, &[], "").await;
            return;
        }
        if answer_refused_request(
            &mut stream,
            mode,
            &method,
            authorization.as_deref(),
            refusal_barrier.as_ref(),
        )
        .await
        {
            return;
        }
        match mode {
            Mode::Drop => return,
            Mode::Status(code, challenge) => {
                answer_status(&mut stream, code, challenge).await;
                return;
            }
            Mode::Hang(hung) if hung == method => std::future::pending::<()>().await,
            // The answer of `Late` comes after the request time limit of the connector: it gives up first.
            Mode::Late(hung) if hung == method => tokio::time::sleep(Duration::from_secs(2)).await,
            Mode::EmptyAnswer => {
                respond(&mut stream, 200, &[], "").await;
                return;
            }
            Mode::NotJson => {
                respond(&mut stream, 200, &[], "this is not json").await;
                return;
            }
            Mode::BadInitialize if method == "initialize" => {
                let answer =
                    json!({"jsonrpc": "2.0", "id": message.get("id").cloned(), "result": {"nonsense": 1}});
                respond(&mut stream, 200, &[], &answer.to_string()).await;
                return;
            }
            Mode::Normal
            | Mode::Hang(_)
            | Mode::Late(_)
            | Mode::BadInitialize
            | Mode::Notify
            | Mode::Flood
            | Mode::BigList
            | Mode::BigCall
            | Mode::Pages(_)
            | Mode::SseBig
            | Mode::RefuseBearer(_)
            | Mode::RefuseCall { .. } => {}
        }
        respond_to_rpc(&mut stream, mode, &method, &message).await;
    }

    /// Answers one JSON-RPC request, including the notification and oversized-event variants of the fake server.
    async fn respond_to_rpc(stream: &mut TcpStream, mode: Mode, method: &str, message: &Value) {
        let Some(id) = message.get("id").cloned() else {
            respond(stream, 202, &[], "").await;
            return;
        };
        let mut answer = json!({"jsonrpc": "2.0", "id": id});
        match rpc_answer(mode, method, message) {
            Ok(result) => answer["result"] = result,
            Err(error) => answer["error"] = error,
        }
        if matches!(mode, Mode::Notify | Mode::Flood)
            && method == "tools/list"
            && message.pointer("/params/cursor").is_none()
        {
            respond_with_notifications(stream, &answer, matches!(mode, Mode::Flood)).await;
            return;
        }
        if matches!(mode, Mode::SseBig)
            && method == "tools/list"
            && message.pointer("/params/cursor").is_none()
        {
            respond_with_one_event(stream, &answer).await;
            return;
        }
        respond(stream, 200, &[], &answer.to_string()).await;
    }

    fn text(text: &str) -> Value {
        json!({"type": "text", "text": text})
    }

    /// A text far beyond 4 KiB, for the oversized answers of the fake server (`miryad-org/lymaille#41`).
    fn big_text() -> String {
        "PAD".repeat(3000)
    }

    /// One tool per page for `Mode::Pages`: the cursor `page-k` names the page it follows (`miryad-org/lymaille#41`).
    fn tools_page(count: usize, message: &Value) -> Value {
        let page: usize = message
            .pointer("/params/cursor")
            .and_then(Value::as_str)
            .and_then(|cursor| cursor.strip_prefix("page-"))
            .and_then(|digits| digits.parse().ok())
            .unwrap_or(1);
        let tool = json!({
            "name": format!("tool-{page}"),
            "description": "One tool of the page.",
            "inputSchema": {"type": "object"}
        });
        let next_cursor = (page < count).then(|| format!("page-{}", page.saturating_add(1)));
        json!({"tools": [tool], "nextCursor": next_cursor})
    }

    /// The JSON-RPC result (or error) of the fake server for a method.
    fn rpc_answer(mode: Mode, method: &str, message: &Value) -> Result<Value, Value> {
        match method {
            "initialize" => Ok(json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "0.0.0"}
            })),
            "tools/list" => match mode {
                // A single tool whose description alone goes beyond 4 KiB (`miryad-org/lymaille#41`); `Mode::SseBig`
                // delivers the same answer as one oversized SSE event.
                Mode::BigList | Mode::SseBig => Ok(json!({"tools": [{
                    "name": "huge",
                    "description": big_text(),
                    "inputSchema": {"type": "object"}
                }]})),
                // One tool per page (`miryad-org/lymaille#41`).
                Mode::Pages(count) => Ok(tools_page(count, message)),
                Mode::Normal
                | Mode::Status(..)
                | Mode::Hang(_)
                | Mode::Late(_)
                | Mode::Drop
                | Mode::BadInitialize
                | Mode::EmptyAnswer
                | Mode::NotJson
                | Mode::Notify
                | Mode::Flood
                | Mode::BigCall
                | Mode::RefuseBearer(_)
                | Mode::RefuseCall { .. } => {
                    if message.pointer("/params/cursor").is_none() {
                        Ok(json!({"tools": [{
                            "name": "echo",
                            "description": "Echoes its input.",
                            "inputSchema": {"type": "object", "properties": {"msg": {"type": "string"}}}
                        }], "nextCursor": "page-2"}))
                    } else {
                        Ok(json!({"tools": [{
                            "name": "boom",
                            "description": "Always fails.",
                            "inputSchema": {"type": "object"}
                        }]}))
                    }
                }
            },
            "tools/call" => call_answer(mode, message),
            _ => Err(json!({"code": -32601, "message": "method not found"})),
        }
    }

    /// The JSON-RPC result (or error) of the fake server for a `tools/call` request.
    fn call_answer(mode: Mode, message: &Value) -> Result<Value, Value> {
        let name = message
            .pointer("/params/name")
            .and_then(Value::as_str)
            .unwrap_or("");
        match name {
            // The text alone goes beyond 4 KiB (`miryad-org/lymaille#41`).
            "big" if matches!(mode, Mode::BigCall) => Ok(json!({"content": [text(&big_text())]})),
            "echo" => {
                let msg = message
                    .pointer("/params/arguments/msg")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                Ok(json!({"content": [text(msg)]}))
            }
            "boom" => Ok(json!({"content": [text("kaboom")], "isError": true})),
            "structured" => Ok(json!({"content": [text("ignored")], "structuredContent": {"answer": 42}})),
            "multi" => Ok(
                json!({"content": [text("a"), text("b"), {"type": "image", "data": "AA==", "mimeType": "image/png"}]}),
            ),
            // A text, a valid PNG, then every refusal case of the Scenario « un résultat avec image »
            // of ./mcp_client.sdd: an unsupported type, an image above the bound, unreadable base64,
            // and bytes that do not match the declared type.
            "shot" => Ok(json!({"content": [
                text("voici"),
                image_block(&png_bytes(), "image/png"),
                image_block(&png_bytes(), "image/gif"),
                image_block(&oversized_png(), "image/png"),
                {"type": "image", "data": "!!!not base64!!!", "mimeType": "image/png"},
                image_block(b"definitely not a png", "image/png"),
            ]})),
            // Six valid PNGs: beyond the bound of four images per call (task 0.10.0 of ./mcp_client.sdd).
            "shots" => Ok(json!({"content": [
                text("six"),
                image_block(&png_bytes(), "image/png"),
                image_block(&png_bytes(), "image/png"),
                image_block(&png_bytes(), "image/png"),
                image_block(&png_bytes(), "image/png"),
                image_block(&png_bytes(), "image/png"),
                image_block(&png_bytes(), "image/png"),
            ]})),
            // The 0.12.0 conversion of ./mcp_client.sdd: texts that read as JSON values, the cases that
            // stay strings, and the two cases the conversion must not touch (image, error).
            "jsonobj" => Ok(json!({"content": [text("{\"login\":\"ana\"}")]})),
            "jsonarr" => Ok(json!({"content": [text("[1,2]")]})),
            "jsonbad" => Ok(json!({"content": [text("{pas du json")]})),
            "jsonnum" => Ok(json!({"content": [text("12")]})),
            "jsonpad" => Ok(json!({"content": [text("  {\"a\":1}  ")]})),
            "jsonimg" => Ok(json!({"content": [
                text("{\"login\":\"ana\"}"),
                image_block(&png_bytes(), "image/png"),
            ]})),
            "jsonerr" => Ok(json!({"content": [text("{\"error\":\"x\"}")], "isError": true})),
            _ => Err(json!({"code": -32602, "message": "unknown tool"})),
        }
    }

    /// Host authentication that always gives the same headers.
    struct StaticAuth(McpHeaders);

    impl McpAuth for StaticAuth {
        fn headers(&self) -> impl Future<Output = Result<McpHeaders, McpError>> + Send {
            std::future::ready(Ok(self.0.clone()))
        }
    }

    /// Host authentication whose token changes at each call: the tokens in order, then the last one again.
    struct RotatingAuth {
        tokens: Vec<&'static str>,
        calls: Mutex<usize>,
    }

    impl McpAuth for RotatingAuth {
        fn headers(&self) -> impl Future<Output = Result<McpHeaders, McpError>> + Send {
            let mut calls = self.calls.lock().unwrap_or_else(PoisonError::into_inner);
            let token = self
                .tokens
                .get(*calls)
                .or_else(|| self.tokens.last())
                .copied()
                .unwrap_or("");
            *calls = calls.saturating_add(1);
            drop(calls);
            std::future::ready(Ok(McpHeaders::new().with_bearer(token)))
        }
    }

    /// Host authentication that cannot give headers.
    struct FailingAuth;

    impl McpAuth for FailingAuth {
        fn headers(&self) -> impl Future<Output = Result<McpHeaders, McpError>> + Send {
            std::future::ready(Err(McpError::Failed("no token available".to_owned())))
        }
    }

    /// Host authentication that renews its token when the server refuses it (task 0.13.0): it renders its tokens
    /// in order, the last one repeating, and counts the refusals the connector reports to it.
    struct RenewingAuth {
        tokens: Vec<&'static str>,
        current: AtomicUsize,
        refused: AtomicUsize,
    }

    impl RenewingAuth {
        fn new(tokens: &[&'static str]) -> Self {
            Self {
                tokens: tokens.to_vec(),
                current: AtomicUsize::new(0),
                refused: AtomicUsize::new(0),
            }
        }
    }

    impl McpAuth for RenewingAuth {
        fn headers(&self) -> impl Future<Output = Result<McpHeaders, McpError>> + Send {
            let index = self.current.load(Ordering::SeqCst);
            let token = self
                .tokens
                .get(index)
                .or_else(|| self.tokens.last())
                .copied()
                .unwrap_or("");
            std::future::ready(Ok(McpHeaders::new().with_bearer(token)))
        }

        fn refused(&self) -> impl Future<Output = ()> + Send {
            let _refused = self.refused.fetch_add(1, Ordering::SeqCst);
            let _renewed = self.current.fetch_add(1, Ordering::SeqCst);
            std::future::ready(())
        }
    }

    fn anonymous() -> Arc<StaticAuth> {
        Arc::new(StaticAuth(McpHeaders::new()))
    }

    fn connector_for(server: &FakeServer) -> RmcpConnector<StaticAuth> {
        RmcpConnector::new(McpClientConfig::new(&server.url()), anonymous())
    }

    /// The `tools/call` requests received with `token`, or all of them when `token` is `None`.
    fn tool_calls(server: &FakeServer, token: Option<&str>) -> Vec<Seen> {
        server
            .seen()
            .into_iter()
            .filter(|request| {
                request.method == "tools/call"
                    && token.is_none_or(|token| {
                        has_bearer(request.headers.get("authorization").map(String::as_str), token)
                    })
            })
            .collect()
    }

    fn assert_send_sync<T: Send + Sync>() {}

    // Scenario: listage des tools
    #[tokio::test]
    async fn lists_the_tools_with_name_description_and_schema() {
        let server = FakeServer::start(Mode::Normal).await;
        let tools = connector_for(&server)
            .list_tools()
            .await
            .expect("a healthy server lists its tools");
        assert_eq!(tools.len(), 2, "both pages must be followed, got {tools:?}");
        let echo = tools.first().expect("the first page holds a tool");
        assert_eq!(echo.name(), "echo", "the name is kept");
        assert_eq!(echo.description(), "Echoes its input.", "the description is kept");
        assert_eq!(
            echo.input_schema(),
            &json!({"type": "object", "properties": {"msg": {"type": "string"}}}),
            "the input schema is kept"
        );
        assert_eq!(
            tools.get(1).map(super::McpTool::name),
            Some("boom"),
            "the second page is followed"
        );
        assert_eq!(
            server.methods(),
            [
                "initialize",
                "notifications/initialized",
                "tools/list",
                "tools/list"
            ],
            "the handshake precedes the two pages of the listing"
        );
    }

    // Scenario: appel réussi
    #[tokio::test]
    async fn successful_call_carries_the_text() {
        let server = FakeServer::start(Mode::Normal).await;
        let value = connector_for(&server)
            .call_tool("echo", &json!({"msg": "hello"}))
            .await
            .expect("a call to a healthy tool succeeds");
        assert_eq!(value, json!("hello"), "the value carries the text of the tool");
    }

    // Scenario: appel réussi (contenu structuré, contenus textuels, contenus non textuels ignorés)
    #[tokio::test]
    async fn structured_content_wins_and_texts_are_concatenated() {
        let server = FakeServer::start(Mode::Normal).await;
        let connector = connector_for(&server);
        let structured = connector
            .call_tool("structured", &json!({}))
            .await
            .expect("the call succeeds");
        assert_eq!(
            structured,
            json!({"answer": 42}),
            "the structured content is returned when present"
        );
        let multi = connector
            .call_tool("multi", &json!(null))
            .await
            .expect("the call succeeds");
        assert_eq!(
            multi,
            json!("ab"),
            "the text contents are concatenated and the image is ignored"
        );
    }

    /// A small PNG: its signature followed by a few bytes. Enough for the magic check of the bounds of
    /// `../session/image.sdd`.
    fn png_bytes() -> Vec<u8> {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.extend_from_slice(b"\x00\x00\x00\rIHDR\x00");
        bytes
    }

    /// A PNG above [`MAX_IMAGE_BYTES`]: its signature, then bytes up to the bound plus one.
    fn oversized_png() -> Vec<u8> {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.resize(
            MAX_IMAGE_BYTES.checked_add(1).expect("the bound fits in a usize"),
            0,
        );
        bytes
    }

    /// An image content block: its bytes base64-encoded, with the declared MIME type.
    fn image_block(bytes: &[u8], mime_type: &str) -> Value {
        json!({"type": "image", "data": STANDARD.encode(bytes), "mimeType": mime_type})
    }

    // Scenario: un résultat avec image
    #[tokio::test]
    async fn a_result_with_images_renders_the_text_and_the_images_apart() {
        let server = FakeServer::start(Mode::Normal).await;
        // The oversized image alone goes beyond the default 1 MiB cap: the test lifts it.
        let config = McpClientConfig::new(&server.url()).with_max_response_bytes(8 * 1024 * 1024);
        let connector = RmcpConnector::new(config, anonymous());
        let (value, images) = connector
            .call_tool_with_images("shot", &json!({}))
            .await
            .expect("the call succeeds");
        let png = png_bytes();
        assert_eq!(images.len(), 1, "only the valid PNG is kept, got {images:?}");
        let kept = images.first().expect("one image is kept");
        assert_eq!(
            kept.media_type(),
            ImageMediaType::Png,
            "the kept image carries its declared media type"
        );
        assert_eq!(kept.bytes(), png.as_slice(), "the kept image carries its bytes");
        let text = value
            .as_str()
            .expect("without structured content the value is the text followed by the image lines");
        assert!(
            text.starts_with("voici"),
            "the value starts with the text of the tool, got {text}"
        );
        assert!(
            text.contains(&format!("[image image/png, {} octets]", png.len())),
            "one line per kept image, got {text}"
        );
        // Each refusal has a line, and no line carries the content of a refused image.
        for refusal in [
            "[image refused: unsupported media type]",
            "[image refused: image too large]",
            "[image refused: unreadable base64]",
            "[image refused: bytes do not match the declared type]",
        ] {
            assert!(
                text.contains(refusal),
                "the refusal `{refusal}` must be said, got {text}"
            );
        }
        let refused_content = STANDARD.encode(b"definitely not a png");
        assert!(
            !text.contains(&refused_content),
            "a refusal line must not carry the content of the image, got {text}"
        );
        assert!(
            !text.contains(&STANDARD.encode(&png)),
            "the image is rendered apart: its bytes never enter the value, got {text}"
        );
    }

    // Tâche 0.10.0 de ./mcp_client.sdd : 4 images au plus par appel.
    #[tokio::test]
    async fn a_result_with_more_than_four_images_keeps_only_four() {
        let server = FakeServer::start(Mode::Normal).await;
        let config = McpClientConfig::new(&server.url());
        let connector = RmcpConnector::new(config, anonymous());
        let (value, images) = connector
            .call_tool_with_images("shots", &json!({}))
            .await
            .expect("the call succeeds");
        assert_eq!(
            images.len(),
            4,
            "four images at most are kept per call, got {images:?}"
        );
        let text = value.as_str().expect("the value is the text");
        let kept_line = format!("[image image/png, {} octets]", png_bytes().len());
        assert_eq!(
            text.matches(&kept_line).count(),
            4,
            "one line per kept image, got {text}"
        );
        assert!(
            text.contains("[image not kept: beyond 4 images per call]"),
            "the images beyond the bound are not dropped in silence, got {text}"
        );
    }

    // Scenario: un serveur qui rend son JSON en texte (tâche 0.12.0 de ./mcp_client.sdd)
    #[tokio::test]
    async fn a_result_rendered_as_json_text_becomes_the_value() {
        let server = FakeServer::start(Mode::Normal).await;
        let connector = connector_for(&server);
        let object = connector
            .call_tool("jsonobj", &json!({}))
            .await
            .expect("the call succeeds");
        assert_eq!(
            object,
            json!({"login": "ana"}),
            "the text reads entirely as JSON: the result is the object"
        );
        let array = connector
            .call_tool("jsonarr", &json!({}))
            .await
            .expect("the call succeeds");
        assert_eq!(
            array,
            json!([1, 2]),
            "the text reads entirely as JSON: the result is the array"
        );
        let broken = connector
            .call_tool("jsonbad", &json!({}))
            .await
            .expect("the call succeeds");
        assert_eq!(
            broken,
            json!("{pas du json"),
            "a text that starts with `{{` but does not read stays the string"
        );
        let number = connector
            .call_tool("jsonnum", &json!({}))
            .await
            .expect("the call succeeds");
        assert_eq!(
            number,
            json!("12"),
            "a text that is a number alone stays the string: only `{{` and `[` convert"
        );
    }

    // Tâche 0.12.0 de ./mcp_client.sdd : les blancs de tête et de fin sont ôtés pour la lecture.
    #[tokio::test]
    async fn padded_blanks_around_json_are_omitted_for_the_reading() {
        let server = FakeServer::start(Mode::Normal).await;
        let value = connector_for(&server)
            .call_tool("jsonpad", &json!({}))
            .await
            .expect("the call succeeds");
        assert_eq!(
            value,
            json!({"a": 1}),
            "the blanks around the text are omitted for the reading"
        );
    }

    // Tâche 0.12.0 de ./mcp_client.sdd, garde-fou (vert d'emblée) : sans image le texte se convertit,
    // avec un bloc image la valeur reste la chaîne, avec sa ligne d'image.
    #[tokio::test]
    async fn a_result_with_an_image_keeps_its_text_unchanged() {
        let server = FakeServer::start(Mode::Normal).await;
        let (value, images) = connector_for(&server)
            .call_tool_with_images("jsonimg", &json!({}))
            .await
            .expect("the call succeeds");
        assert_eq!(images.len(), 1, "the valid PNG is kept");
        assert_eq!(
            value,
            Value::String(format!(
                "{{\"login\":\"ana\"}}\n[image image/png, {} octets]",
                png_bytes().len()
            )),
            "with an image the value stays the text followed by the image lines"
        );
    }

    // Tâche 0.12.0 de ./mcp_client.sdd, garde-fou (vert d'emblée) : une erreur d'outil reste une erreur
    // texte, même quand son texte se lirait comme du JSON.
    #[tokio::test]
    async fn a_tool_error_stays_a_text_error_when_its_text_reads_as_json() {
        let server = FakeServer::start(Mode::Normal).await;
        let error = connector_for(&server)
            .call_tool("jsonerr", &json!({}))
            .await
            .expect_err("a tool marked as an error fails");
        assert!(
            matches!(&error, McpError::Failed(text) if text == "{\"error\":\"x\"}"),
            "the error stays the server text, got {error:?}"
        );
    }

    // Scenario: erreur du tool
    #[tokio::test]
    async fn tool_error_is_failed_with_the_server_text() {
        let server = FakeServer::start(Mode::Normal).await;
        let error = connector_for(&server)
            .call_tool("boom", &json!({}))
            .await
            .expect_err("a tool marked as an error fails");
        assert!(
            matches!(&error, McpError::Failed(text) if text.contains("kaboom")),
            "the error must be Failed and carry the server text, got {error:?}"
        );
    }

    #[tokio::test]
    async fn unknown_tool_and_bad_arguments_are_failed() {
        let server = FakeServer::start(Mode::Normal).await;
        let connector = connector_for(&server);
        let unknown = connector.call_tool("absent", &json!({})).await;
        assert!(
            matches!(&unknown, Err(McpError::Failed(text)) if text.contains("unknown tool")),
            "an unknown tool must be Failed with the server text, got {unknown:?}"
        );
        let bad = connector.call_tool("echo", &json!([1])).await;
        assert!(
            matches!(bad, Err(McpError::Failed(_))),
            "arguments that are not an object must be Failed, got {bad:?}"
        );
    }

    // Scenario: serveur injoignable
    #[tokio::test]
    async fn nobody_listening_is_unreachable() {
        install_tls_provider();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a local port can be bound");
        let address = listener.local_addr().expect("a bound listener has an address");
        drop(listener);
        let connector = RmcpConnector::new(
            McpClientConfig::new(&format!("http://{address}/mcp")),
            anonymous(),
        );
        let result = connector.list_tools().await;
        assert!(
            matches!(result, Err(McpError::Unreachable(_))),
            "a closed port must be Unreachable, got {result:?}"
        );
    }

    // Scenario: délai de requête dépassé (rendu en TimedOut, non en Unreachable : la tâche « Délai de requête
    // rendu en @McpError::TimedOut » adapte ce test au Must de la spec)
    #[tokio::test]
    async fn request_timeout_is_timed_out() {
        let server = FakeServer::start(Mode::Hang("tools/call")).await;
        let config = McpClientConfig::new(&server.url()).with_request_timeout(Duration::from_millis(300));
        let connector = RmcpConnector::new(config, anonymous());
        let outcome = timeout(
            Duration::from_secs(10),
            connector.call_tool("echo", &json!({"msg": "x"})),
        )
        .await
        .expect("the connector must give up before the test deadline");
        assert!(
            matches!(outcome, Err(McpError::TimedOut)),
            "a request without answer must be TimedOut, got {outcome:?}"
        );
    }

    // Scenario: un délai de requête dépassé n'est pas un serveur injoignable
    #[tokio::test]
    async fn a_server_that_answers_after_the_request_timeout_is_timed_out() {
        let server = FakeServer::start(Mode::Late("tools/call")).await;
        let config = McpClientConfig::new(&server.url()).with_request_timeout(Duration::from_millis(300));
        let connector = RmcpConnector::new(config, anonymous());
        let outcome = timeout(
            Duration::from_secs(10),
            connector.call_tool("echo", &json!({"msg": "x"})),
        )
        .await
        .expect("the connector must give up before the test deadline");
        assert!(
            matches!(outcome, Err(McpError::TimedOut)),
            "an answer that comes after the limit must be TimedOut, not Unreachable, got {outcome:?}"
        );
    }

    #[tokio::test]
    async fn connect_timeout_is_unreachable() {
        let server = FakeServer::start(Mode::Hang("initialize")).await;
        let config = McpClientConfig::new(&server.url()).with_connect_timeout(Duration::from_millis(300));
        let connector = RmcpConnector::new(config, anonymous());
        let outcome = timeout(Duration::from_secs(10), connector.list_tools())
            .await
            .expect("the connector must give up before the test deadline");
        assert!(
            matches!(outcome, Err(McpError::Unreachable(_))),
            "a handshake without answer must be Unreachable, got {outcome:?}"
        );
    }

    /// Lists the tools of a server that answers `mode`, with the token `tok-secret`, and returns the error.
    async fn failure_with(mode: Mode) -> McpError {
        let server = FakeServer::start(mode).await;
        let auth = Arc::new(StaticAuth(McpHeaders::new().with_bearer("tok-secret")));
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url()), auth);
        connector
            .list_tools()
            .await
            .expect_err("the server refuses the listing")
    }

    fn assert_no_secret(error: &McpError) {
        assert!(
            !error.to_string().contains("tok-secret"),
            "the error must not carry the token: {error}"
        );
        assert!(
            !error.to_string().contains("s3cr3t"),
            "the error must not carry a secret of the URL or of the body: {error}"
        );
    }

    // Scenario: authentification refusée
    #[tokio::test]
    async fn unauthorized_with_challenge_is_failed_without_token() {
        let error = failure_with(Mode::Status(401, Some("Bearer realm=\"mcp\""))).await;
        assert!(
            matches!(error, McpError::Failed(_)),
            "a 401 with a challenge must be Failed, got {error:?}"
        );
        assert_no_secret(&error);
    }

    #[tokio::test]
    async fn unauthorized_without_challenge_is_failed_without_token() {
        let error = failure_with(Mode::Status(401, None)).await;
        assert!(
            matches!(error, McpError::Failed(_)),
            "a 401 without challenge must be Failed, got {error:?}"
        );
        assert_no_secret(&error);
    }

    // Scenario: un jeton refusé est renouvelé une fois (tâche 0.13.0)
    #[tokio::test]
    async fn a_refused_token_is_renewed_once() {
        let server = FakeServer::start(Mode::RefuseBearer("ancien")).await;
        let auth = Arc::new(RenewingAuth::new(&["ancien", "neuf"]));
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url()), Arc::clone(&auth));
        let value = connector
            .call_tool("echo", &json!({"msg": "ok"}))
            .await
            .expect("the call succeeds with the renewed token");
        assert_eq!(value, json!("ok"), "the renewed token lets the call through");
        assert_eq!(
            auth.refused.load(Ordering::SeqCst),
            1,
            "refused is called exactly once"
        );
        let seen = server.seen();
        assert!(
            seen.first()
                .is_some_and(|request| request.headers.get("authorization").map(String::as_str)
                    == Some("Bearer ancien")),
            "the first attempt carries the refused token, got {seen:?}"
        );
        assert!(
            seen.iter().any(|request| request.method == "tools/call"
                && request.headers.get("authorization").map(String::as_str) == Some("Bearer neuf")),
            "the renewed attempt reaches the tool with the new token, got {seen:?}"
        );
        assert!(
            !seen.iter().any(|request| request.method == "tools/call"
                && request.headers.get("authorization").map(String::as_str) == Some("Bearer ancien")),
            "the refused token never reaches a tool call, got {seen:?}"
        );
    }

    /// A call refused on an already opened session must be retried once with the renewed token. The fake server
    /// refuses only `tools/call`, so the first session has really been opened before the refusal.
    async fn assert_open_session_call_refusal(challenge: Option<&'static str>) {
        let server = FakeServer::start(Mode::RefuseCall {
            status: 401,
            bearer: Some("ancien"),
            challenge,
        })
        .await;
        let auth = Arc::new(RenewingAuth::new(&["ancien", "neuf"]));
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url()), Arc::clone(&auth));
        let _tools = connector
            .list_tools()
            .await
            .expect("the first session opens with the old token");
        let value = connector
            .call_tool("echo", &json!({"msg": "renewed"}))
            .await
            .expect("the refused call succeeds with the renewed token");
        assert_eq!(value, json!("renewed"), "the renewed call returns its result");
        assert_eq!(
            auth.refused.load(Ordering::SeqCst),
            1,
            "one refusal renews the authentication"
        );
        assert_eq!(
            tool_calls(&server, Some("ancien")).len(),
            1,
            "the old token is refused before tool execution"
        );
        assert_eq!(
            tool_calls(&server, Some("neuf")).len(),
            1,
            "the renewed token executes the call once"
        );
    }

    // Scenario: un jeton refusé est renouvelé une fois, sur une session déjà ouverte, avec challenge (0.13.0).
    #[tokio::test]
    async fn a_401_on_an_open_session_is_renewed_with_a_challenge() {
        assert_open_session_call_refusal(Some("Bearer realm=\"mcp\"")).await;
    }

    // Scenario: un jeton refusé est renouvelé une fois, sur une session déjà ouverte, sans challenge (0.13.0).
    #[tokio::test]
    async fn a_401_on_an_open_session_is_renewed_without_a_challenge() {
        assert_open_session_call_refusal(None).await;
    }

    // Scenario: un 403 sur une session déjà ouverte n'est ni signalé comme refus ni retenté (0.13.0).
    #[tokio::test]
    async fn a_403_on_an_open_session_is_not_retried() {
        let server = FakeServer::start(Mode::RefuseCall {
            status: 403,
            bearer: None,
            challenge: None,
        })
        .await;
        let auth = Arc::new(RenewingAuth::new(&["ancien", "neuf"]));
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url()), Arc::clone(&auth));
        let _tools = connector
            .list_tools()
            .await
            .expect("the first session opens with the old token");
        let error = connector
            .call_tool("echo", &json!({"msg": "forbidden"}))
            .await
            .expect_err("the server refuses the tool call");
        assert!(
            matches!(&error, McpError::Failed(text) if text == "the server refused the request (HTTP 403)"),
            "a 403 is Failed, got {error:?}"
        );
        assert_eq!(
            auth.refused.load(Ordering::SeqCst),
            0,
            "a 403 never calls refused"
        );
        assert_eq!(
            tool_calls(&server, None).len(),
            1,
            "a 403 makes exactly one tool attempt"
        );
        assert!(
            tool_calls(&server, Some("neuf")).is_empty(),
            "a 403 does not open a session with a renewed token"
        );
    }

    // Scenario: deux refus simultanés ne jettent pas le jeton neuf (0.13.0).
    #[tokio::test]
    async fn simultaneous_refusals_reuse_one_renewed_session() {
        let server = FakeServer::start_with_refusal_barrier(
            Mode::RefuseCall {
                status: 401,
                bearer: Some("ancien"),
                challenge: Some("Bearer realm=\"mcp\""),
            },
            Some(Arc::new(tokio::sync::Barrier::new(2))),
        )
        .await;
        let auth = Arc::new(RenewingAuth::new(&["ancien", "neuf", "autre"]));
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url()), Arc::clone(&auth));
        let _tools = connector
            .list_tools()
            .await
            .expect("the first session opens with the old token");
        let first_arguments = json!({"msg": "a"});
        let second_arguments = json!({"msg": "b"});
        let (first, second) = timeout(Duration::from_secs(10), async {
            tokio::join!(
                connector.call_tool("echo", &first_arguments),
                connector.call_tool("echo", &second_arguments)
            )
        })
        .await
        .expect("both simultaneous calls finish");
        let first = first.expect("the first call succeeds after the shared renewal");
        let second = second.expect("the second call succeeds after the shared renewal");
        assert_eq!(first, json!("a"), "the first call keeps its own result");
        assert_eq!(second, json!("b"), "the second call keeps its own result");
        assert_eq!(
            auth.refused.load(Ordering::SeqCst),
            1,
            "only the first refusal of the old generation renews the token"
        );
        assert_eq!(
            tool_calls(&server, Some("ancien")).len(),
            2,
            "both old-generation calls are refused before execution"
        );
        let renewed = tool_calls(&server, Some("neuf"));
        assert_eq!(
            renewed.len(),
            2,
            "each call executes exactly once with the renewed token"
        );
        let mut messages: Vec<String> = renewed
            .iter()
            .map(|request| {
                request
                    .message
                    .pointer("/params/arguments/msg")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned()
            })
            .collect();
        messages.sort();
        assert_eq!(
            messages,
            vec!["a".to_owned(), "b".to_owned()],
            "each call is executed once, with its own arguments"
        );
        assert!(
            tool_calls(&server, Some("autre")).is_empty(),
            "a stale refusal cannot discard the renewed token"
        );
    }

    // Scenario: un refus persistant n'est retenté qu'une fois (tâche 0.13.0)
    #[tokio::test]
    async fn a_persistent_refusal_is_retried_once() {
        let server = FakeServer::start(Mode::Status(401, Some("Bearer realm=\"mcp\""))).await;
        let auth = Arc::new(RenewingAuth::new(&["toujours"]));
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url()), Arc::clone(&auth));
        let error = connector
            .list_tools()
            .await
            .expect_err("the server keeps refusing the authentication");
        assert!(
            matches!(&error, McpError::Failed(text) if text == "the server requires authentication (HTTP 401)"),
            "the second refusal is given back as is, got {error:?}"
        );
        assert_eq!(
            auth.refused.load(Ordering::SeqCst),
            1,
            "refused is called once, not again after the second refusal"
        );
        let attempts = server
            .methods()
            .iter()
            .filter(|method| *method == "initialize")
            .count();
        assert_eq!(attempts, 2, "exactly two attempts were made");
    }

    #[tokio::test]
    async fn forbidden_is_failed_without_token() {
        let error = failure_with(Mode::Status(403, None)).await;
        assert!(
            matches!(error, McpError::Failed(_)),
            "a 403 must be Failed, got {error:?}"
        );
        assert_no_secret(&error);
    }

    #[tokio::test]
    async fn server_error_is_unreachable() {
        let error = failure_with(Mode::Status(500, None)).await;
        assert!(
            matches!(error, McpError::Unreachable(_)),
            "a 500 must be Unreachable, got {error:?}"
        );
        assert_no_secret(&error);
    }

    #[tokio::test]
    async fn too_many_requests_is_unreachable() {
        let error = failure_with(Mode::Status(429, None)).await;
        assert!(
            matches!(error, McpError::Unreachable(_)),
            "a 429 must be Unreachable, got {error:?}"
        );
    }

    #[tokio::test]
    async fn cut_connection_is_unreachable() {
        let error = failure_with(Mode::Drop).await;
        assert!(
            matches!(error, McpError::Unreachable(_)),
            "a cut connection must be Unreachable, got {error:?}"
        );
        assert_no_secret(&error);
    }

    // Scenario: le jeton part en en-tête
    #[tokio::test]
    async fn token_and_custom_header_are_sent() {
        let server = FakeServer::start(Mode::Normal).await;
        let headers = McpHeaders::new()
            .with_bearer("tok-123")
            .with_header("x-tenant", "acme");
        let connector =
            RmcpConnector::new(McpClientConfig::new(&server.url()), Arc::new(StaticAuth(headers)));
        let _tools = connector.list_tools().await.expect("the listing succeeds");
        let seen = server.seen();
        assert!(!seen.is_empty(), "the server must have received requests");
        for request in &seen {
            assert_eq!(
                request.headers.get("authorization").map(String::as_str),
                Some("Bearer tok-123"),
                "every request of `{}` carries the token",
                request.method
            );
            assert_eq!(
                request.headers.get("x-tenant").map(String::as_str),
                Some("acme"),
                "every request of `{}` carries the custom header",
                request.method
            );
        }
    }

    #[tokio::test]
    async fn invalid_header_name_is_failed_without_its_value() {
        let server = FakeServer::start(Mode::Normal).await;
        let headers = McpHeaders::new().with_header("bad name", "v-secret");
        let connector =
            RmcpConnector::new(McpClientConfig::new(&server.url()), Arc::new(StaticAuth(headers)));
        let error = connector
            .list_tools()
            .await
            .expect_err("an invalid header name is refused");
        assert!(
            matches!(&error, McpError::Failed(text) if !text.contains("v-secret")),
            "got {error:?}"
        );
        assert!(server.seen().is_empty(), "nothing is sent with an invalid header");
    }

    #[tokio::test]
    async fn auth_failure_is_returned_as_is() {
        let server = FakeServer::start(Mode::Normal).await;
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url()), Arc::new(FailingAuth));
        let error = connector
            .list_tools()
            .await
            .expect_err("no headers, no connection");
        assert!(
            matches!(&error, McpError::Failed(text) if text == "no token available"),
            "got {error:?}"
        );
        assert!(server.seen().is_empty(), "nothing is sent without headers");
    }

    // Scenario: reconnexion et nouveau jeton
    #[tokio::test]
    async fn reconnect_takes_the_renewed_token() {
        let server = FakeServer::start(Mode::Normal).await;
        let auth = Arc::new(RotatingAuth {
            tokens: vec!["old", "new"],
            calls: Mutex::new(0),
        });
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url()), auth);
        let _first = connector.list_tools().await.expect("the first listing succeeds");
        let before = server.seen().len();
        connector.reconnect().await;
        assert_eq!(
            server.seen().len(),
            before,
            "reconnecting does not connect by itself"
        );
        let _second = connector
            .list_tools()
            .await
            .expect("the listing after the reconnection succeeds");
        let seen = server.seen();
        let (old, new) = seen.split_at(before);
        assert!(
            old.iter()
                .all(|r| r.headers.get("authorization").map(String::as_str) == Some("Bearer old")),
            "the first session uses the first token, got {old:?}"
        );
        assert!(
            new.first().is_some_and(|r| r.method == "initialize")
                && new
                    .iter()
                    .all(|r| r.headers.get("authorization").map(String::as_str) == Some("Bearer new")),
            "the new session starts over with the new token, got {new:?}"
        );
    }

    #[tokio::test]
    async fn concurrent_calls_share_one_session() {
        let server = FakeServer::start(Mode::Normal).await;
        let connector = connector_for(&server);
        let (a, b, c) = tokio::join!(
            connector.list_tools(),
            connector.list_tools(),
            connector.list_tools()
        );
        assert!(
            a.is_ok() && b.is_ok() && c.is_ok(),
            "all concurrent listings succeed"
        );
        let initializations = server.methods().iter().filter(|m| *m == "initialize").count();
        assert_eq!(initializations, 1, "a single session serves the concurrent calls");
    }

    // Scenario: aucune connexion à la construction
    #[tokio::test]
    async fn construction_does_not_connect() {
        let server = FakeServer::start(Mode::Normal).await;
        let connector = connector_for(&server);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            server.seen().is_empty(),
            "constructing a connector must not reach the server"
        );
        drop(connector);
        let lost = RmcpConnector::new(McpClientConfig::new("http://127.0.0.1:1/mcp"), anonymous());
        assert!(
            format!("{lost:?}").contains("RmcpConnector"),
            "an unreachable URL is accepted at construction"
        );
    }

    #[tokio::test]
    async fn construction_opens_no_tcp_connection() {
        let server = FakeServer::start(Mode::Normal).await;
        let connector = connector_for(&server);
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(server.connections(), 0, "no TCP connection at construction");
        let _tools = connector.list_tools().await.expect("the listing succeeds");
        assert!(server.connections() > 0, "the listing connects");
    }

    /// Lists the tools through a URL that carries a secret, against a server in `mode`.
    async fn failure_with_secret_url(mode: Mode) -> McpError {
        let server = FakeServer::start(mode).await;
        let config = McpClientConfig::new(&server.url_with_secret())
            .with_request_timeout(Duration::from_millis(300))
            .with_connect_timeout(Duration::from_millis(300));
        RmcpConnector::new(config, anonymous())
            .list_tools()
            .await
            .expect_err("the server fails")
    }

    #[tokio::test]
    async fn url_secret_never_shows_in_transport_errors() {
        for (label, mode) in [
            ("cut connection", Mode::Drop),
            ("5xx", Mode::Status(503, None)),
            ("timeout", Mode::Hang("initialize")),
            ("401", Mode::Status(401, None)),
            ("403", Mode::Status(403, None)),
            ("invalid initialize result", Mode::BadInitialize),
            ("empty answer", Mode::EmptyAnswer),
            ("answer that is not JSON", Mode::NotJson),
        ] {
            let error = failure_with_secret_url(mode).await;
            assert_no_secret(&error);
            assert!(
                !error.to_string().contains("127.0.0.1"),
                "{label}: the URL shows: {error}"
            );
        }
        install_tls_provider();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a local port can be bound");
        let address = listener.local_addr().expect("a bound listener has an address");
        drop(listener);
        let refused = RmcpConnector::new(
            McpClientConfig::new(&format!("http://{address}/mcp?token=s3cr3t")),
            anonymous(),
        )
        .list_tools()
        .await
        .expect_err("nobody listens");
        assert!(matches!(refused, McpError::Unreachable(_)), "got {refused:?}");
        assert_no_secret(&refused);
        assert!(
            !refused.to_string().contains("127.0.0.1"),
            "the URL shows: {refused}"
        );
    }

    #[tokio::test]
    async fn invalid_initialize_result_is_failed_with_a_fixed_text() {
        let error = failure_with_secret_url(Mode::BadInitialize).await;
        assert!(
            matches!(&error, McpError::Failed(text) if text == "the server answered the handshake with an unusable result"),
            "got {error:?}"
        );
        assert_no_secret(&error);
    }

    #[test]
    fn config_debug_hides_the_url() {
        let text = format!("{:?}", McpClientConfig::new("http://host/mcp?token=s3cr3t"));
        assert!(!text.contains("s3cr3t"), "the URL secret shows: {text}");
        assert!(!text.contains("host"), "the URL shows: {text}");
        assert!(text.contains("McpClientConfig"), "the type is named: {text}");
    }

    // Scenario: une réponse plus grosse que le plafond d'octets est refusée (miryad-org/lymaille#41)
    #[tokio::test]
    async fn a_list_answer_beyond_the_byte_cap_is_limit_exceeded() {
        let server = FakeServer::start(Mode::BigList).await;
        let config = McpClientConfig::new(&server.url_with_secret()).with_max_response_bytes(4096);
        let connector = RmcpConnector::new(config, anonymous());
        let error = connector
            .list_tools()
            .await
            .expect_err("an answer beyond the byte cap must be refused");
        assert!(
            matches!(&error, McpError::LimitExceeded(text) if text.contains("max_response_bytes")),
            "the error must be LimitExceeded and name the cap, got {error:?}"
        );
        let shown = error.to_string();
        for secret in ["s3cr3t", "127.0.0.1", "PAD"] {
            assert!(
                !shown.contains(secret),
                "the error must not show `{secret}` nor the URL nor the answer: {shown}"
            );
        }
    }

    // Scenario: un appel de tool à réponse trop grosse est refusé de même (miryad-org/lymaille#41)
    #[tokio::test]
    async fn a_tool_answer_beyond_the_byte_cap_is_limit_exceeded() {
        let server = FakeServer::start(Mode::BigCall).await;
        let config = McpClientConfig::new(&server.url()).with_max_response_bytes(4096);
        let connector = RmcpConnector::new(config, anonymous());
        let error = connector
            .call_tool("big", &json!({}))
            .await
            .expect_err("a tool answer beyond the byte cap must be refused");
        assert!(
            matches!(&error, McpError::LimitExceeded(text) if text.contains("max_response_bytes")),
            "the error must be LimitExceeded and name the cap, got {error:?}"
        );
        let shown = error.to_string();
        for secret in ["127.0.0.1", "PAD"] {
            assert!(
                !shown.contains(secret),
                "the error must not show `{secret}` nor the URL nor the answer: {shown}"
            );
        }
    }

    // Scenario: trop d'outils (miryad-org/lymaille#41)
    #[tokio::test]
    async fn more_tools_than_the_cap_is_limit_exceeded() {
        let server = FakeServer::start(Mode::Pages(3)).await;
        let config = McpClientConfig::new(&server.url()).with_max_tools(2);
        let connector = RmcpConnector::new(config, anonymous());
        let error = connector
            .list_tools()
            .await
            .expect_err("three tools beyond a cap of two must be refused");
        assert!(
            matches!(&error, McpError::LimitExceeded(text) if text.contains("max_tools")),
            "the error must be LimitExceeded and name the cap, got {error:?}"
        );
        // With a cap of three tools, the same listing succeeds.
        let within = McpClientConfig::new(&server.url()).with_max_tools(3);
        let tools = RmcpConnector::new(within, anonymous())
            .list_tools()
            .await
            .expect("a listing within the cap of tools succeeds");
        assert_eq!(tools.len(), 3, "the three tools are rendered");
    }

    // Scenario: trop de pages (miryad-org/lymaille#41)
    #[tokio::test]
    async fn more_pages_than_the_cap_is_limit_exceeded() {
        let server = FakeServer::start(Mode::Pages(3)).await;
        let config = McpClientConfig::new(&server.url()).with_max_pages(2);
        let connector = RmcpConnector::new(config, anonymous());
        let error = connector
            .list_tools()
            .await
            .expect_err("three pages beyond a cap of two must be refused");
        assert!(
            matches!(&error, McpError::LimitExceeded(text) if text.contains("max_pages")),
            "the error must be LimitExceeded and name the cap, got {error:?}"
        );
        // With a cap of three pages, the same listing renders the three tools.
        let within = McpClientConfig::new(&server.url()).with_max_pages(3);
        let tools = RmcpConnector::new(within, anonymous())
            .list_tools()
            .await
            .expect("a listing within the cap of pages succeeds");
        assert_eq!(tools.len(), 3, "the three tools of the three pages are rendered");
    }

    // Scenario: les plafonds par défaut laissent passer un serveur ordinaire (miryad-org/lymaille#41)
    // Les scénarios « listage des tools » et « appel réussi » sont rejoués inchangés par leurs propres tests ;
    // celui-ci épingle les plafonds par défaut qui les laissent passer.
    #[test]
    fn the_default_caps_let_an_ordinary_server_through() {
        let shown = format!("{:?}", McpClientConfig::new("http://host/mcp"));
        assert!(
            shown.contains("max_response_bytes: 1048576"),
            "the 1 MiB cap must show: {shown}"
        );
        assert!(shown.contains("max_tools: 500"), "the 500 cap must show: {shown}");
        assert!(shown.contains("max_pages: 20"), "the 20 cap must show: {shown}");
    }

    // Scenario: un événement SSE plus gros que le plafond d'octets n'est pas lu (miryad-org/lymaille#41)
    // Known limit of `rmcp` (Raises): the transport refuses the oversized event, so the memory stays bounded, but
    // `rmcp` swallows the error in an internal task and the caller only sees a silent `TransportClosed`: the error
    // is `Unreachable`, with neither the URL nor the content of the event. With the default cap the same server
    // is read normally. This test must kill the mutant that removes the wiring of `max_sse_event_size`: without
    // it the event is read and the listing succeeds.
    #[tokio::test]
    async fn an_oversized_sse_event_is_not_read() {
        let server = FakeServer::start(Mode::SseBig).await;
        let config = McpClientConfig::new(&server.url_with_secret()).with_max_response_bytes(4096);
        let connector = RmcpConnector::new(config, anonymous());
        let outcome = timeout(Duration::from_secs(10), connector.list_tools())
            .await
            .expect("the connector gives up in time");
        let error = outcome.expect_err("the transport refuses the oversized event");
        assert!(
            matches!(&error, McpError::Unreachable(_)),
            "a known `rmcp` limit leaves only an Unreachable, got {error:?}"
        );
        assert_no_secret(&error);
        let shown = error.to_string();
        for forbidden in ["127.0.0.1", "PAD", "huge"] {
            assert!(
                !shown.contains(forbidden),
                "the error must not show `{forbidden}` nor the URL nor the event: {shown}"
            );
        }
        // With the default cap, the same server is read normally.
        let tools = connector_for(&server)
            .list_tools()
            .await
            .expect("with the default cap the same server lists its tools");
        assert_eq!(tools.len(), 1, "the single tool of the event is read");
    }

    #[tokio::test]
    async fn insufficient_scope_is_failed() {
        let error = failure_with(Mode::Status(
            403,
            Some("Bearer error=\"insufficient_scope\", scope=\"a b\""),
        ))
        .await;
        assert!(
            matches!(&error, McpError::Failed(text) if text.contains("scope")),
            "an insufficient scope must be Failed, got {error:?}"
        );
        assert_no_secret(&error);
    }

    #[tokio::test]
    async fn server_error_codes_are_unreachable_and_never_show_the_body() {
        for code in [500u16, 502, 503] {
            let error = failure_with(Mode::Status(code, None)).await;
            assert!(
                matches!(&error, McpError::Unreachable(text) if text.contains(&code.to_string())),
                "a {code} must be Unreachable and name the status, got {error:?}"
            );
            assert_no_secret(&error);
        }
    }

    #[tokio::test]
    async fn body_never_shows_in_errors() {
        for code in [401u16, 403, 429, 500] {
            let error = failure_with(Mode::Status(code, None)).await;
            assert_no_secret(&error);
        }
    }

    #[test]
    fn connector_and_config_are_send_and_sync() {
        assert_send_sync::<RmcpConnector<StaticAuth>>();
        assert_send_sync::<McpClientConfig>();
    }

    // Scenario (mcp_client.sdd #5): notifications du serveur
    #[tokio::test]
    async fn server_notifications_are_delivered_in_order() {
        let server = FakeServer::start(Mode::Notify).await;
        let connector = connector_for(&server);
        let _tools = connector.list_tools().await.expect("the server lists its tools");
        let first = timeout(Duration::from_secs(5), connector.next_notification())
            .await
            .expect("a notification arrives in time")
            .expect("the connector delivers the notification");
        assert_eq!(
            first.server(),
            "fake",
            "the server name is the one of the handshake"
        );
        assert_eq!(first.method(), "notifications/message", "the method is kept");
        assert_eq!(
            first.params(),
            &json!({"level": "info", "data": "disk almost full"}),
            "the params are the server's"
        );
        let second = timeout(Duration::from_secs(5), connector.next_notification())
            .await
            .expect("the second notification arrives in time")
            .expect("the connector delivers the second notification");
        assert_eq!(
            second.method(),
            "notifications/tools/list_changed",
            "the method is kept"
        );
        assert_eq!(
            second.params(),
            &Value::Null,
            "a notification without params gives null"
        );
    }

    impl RmcpConnector<StaticAuth> {
        /// Takes the next notification without waiting, retrying between cooperative schedulings until the stream of
        /// the fake server has delivered one to the channel.
        async fn try_next_until_some(&self) -> Option<McpNotification> {
            let mut notification = self.try_next_notification();
            while notification.is_none() {
                tokio::task::yield_now().await;
                notification = self.try_next_notification();
            }
            notification
        }
    }

    // Scenario (mcp_client.sdd #6): drain synchrone du canal de notifications
    #[tokio::test]
    async fn try_next_notification_drains_the_channel_without_waiting() {
        let server = FakeServer::start(Mode::Notify).await;
        let connector = connector_for(&server);
        let _tools = connector.list_tools().await.expect("the server lists its tools");
        let first = timeout(Duration::from_secs(5), connector.try_next_until_some())
            .await
            .expect("a notification arrives in time")
            .expect("the connector delivers the notification");
        assert_eq!(
            first.server(),
            "fake",
            "the server name is the one of the handshake"
        );
        assert_eq!(first.method(), "notifications/message", "the method is kept");
        assert_eq!(
            first.params(),
            &json!({"level": "info", "data": "disk almost full"}),
            "the params are the server's"
        );
        let second = timeout(Duration::from_secs(5), connector.try_next_until_some())
            .await
            .expect("the second notification arrives in time")
            .expect("the connector delivers the second notification");
        assert_eq!(
            second.method(),
            "notifications/tools/list_changed",
            "the second notification of the stream is kept"
        );
        assert!(
            connector.try_next_notification().is_none(),
            "an emptied channel gives none without waiting"
        );
    }

    #[tokio::test]
    async fn notification_holds_no_request_data_nor_secret() {
        let server = FakeServer::start(Mode::Notify).await;
        let auth = Arc::new(StaticAuth(McpHeaders::new().with_bearer("tok-secret")));
        let connector = RmcpConnector::new(McpClientConfig::new(&server.url_with_secret()), auth);
        let _tools = connector.list_tools().await.expect("the server lists its tools");
        let notification = timeout(Duration::from_secs(5), connector.next_notification())
            .await
            .expect("a notification arrives in time")
            .expect("the connector delivers the notification");
        let shown = format!("{notification:?}");
        for secret in ["tok-secret", "s3cr3t", "127.0.0.1", "Authorization"] {
            assert!(
                !shown.contains(secret),
                "the notification must not show `{secret}`: {shown}"
            );
        }
    }

    #[tokio::test]
    async fn notifications_wait_when_the_server_sent_none() {
        let server = FakeServer::start(Mode::Normal).await;
        let connector = connector_for(&server);
        let _tools = connector.list_tools().await.expect("the server lists its tools");
        let waited = timeout(Duration::from_millis(300), connector.next_notification()).await;
        assert!(
            waited.is_err(),
            "a live connector waits instead of returning, got {waited:?}"
        );
    }

    // Scenario (mcp_client.sdd #6): saturation du canal de notifications
    #[tokio::test]
    async fn a_saturated_notification_queue_drops_the_newest_without_blocking() {
        let server = FakeServer::start(Mode::Flood).await;
        let connector = connector_for(&server);
        let listed = timeout(Duration::from_secs(5), connector.list_tools())
            .await
            .expect("a flooded host does not block the connector");
        let _tools = listed.expect("the server lists its tools");
        let mut received = Vec::new();
        while let Ok(Some(notification)) =
            timeout(Duration::from_millis(500), connector.next_notification()).await
        {
            received.push(notification.params().get("data").and_then(Value::as_u64));
        }
        let kept: Vec<Option<u64>> = (0..256).map(Some).collect();
        assert_eq!(
            received.len(),
            256,
            "300 were sent, the queue keeps its capacity and drops the rest"
        );
        assert_eq!(
            received, kept,
            "the oldest 256 are kept, in order; the newest are lost"
        );
        let next = timeout(Duration::from_secs(5), connector.list_tools()).await;
        assert!(
            matches!(next, Ok(Ok(_))),
            "the connector still works after a flood, got {next:?}"
        );
    }

    /// A transport that has no network: it hands the client the messages the test queued, then waits.
    struct ScriptedTransport {
        incoming: tokio::sync::mpsc::UnboundedReceiver<ServerJsonRpcMessage>,
    }

    impl Transport<RoleClient> for ScriptedTransport {
        type Error = std::io::Error;

        fn send(
            &mut self,
            _item: rmcp::service::TxJsonRpcMessage<RoleClient>,
        ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
            std::future::ready(Ok(()))
        }

        async fn receive(&mut self) -> Option<ServerJsonRpcMessage> {
            self.incoming.recv().await
        }

        fn close(&mut self) -> impl Future<Output = Result<(), Self::Error>> + Send {
            std::future::ready(Ok(()))
        }
    }

    // Scenario (mcp_client.sdd #6): le serveur n'annonce pas de serverInfo. `rmcp` refuse un handshake sans `serverInfo` et
    // son transport HTTP exige le handshake : le repli ne s'atteint que par le vrai relais, servi sans handshake
    // (`serve_directly`) sur un transport sans réseau, donc avec un pair qui n'a aucune information.
    #[tokio::test]
    async fn a_peer_without_server_info_is_named_unknown() {
        let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
        let (feed, incoming) = tokio::sync::mpsc::unbounded_channel();
        let service = serve_directly::<RoleClient, _, _, _, _>(
            NotificationRelay { sender },
            ScriptedTransport { incoming },
            None,
        );
        assert!(
            service.peer().peer_info().is_none(),
            "the peer has no information, as before a handshake"
        );
        let notification: ServerJsonRpcMessage =
            serde_json::from_value(json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}))
                .expect("a notification is a valid server message");
        feed.send(notification).expect("the transport is listening");
        let queued = timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("the relay queues the notification in time")
            .expect("the relay queues the notification");
        assert_eq!(
            queued.server(),
            "unknown",
            "without serverInfo the name falls back to `unknown`"
        );
        assert_eq!(
            queued.method(),
            "notifications/tools/list_changed",
            "the method is kept"
        );
    }
}
