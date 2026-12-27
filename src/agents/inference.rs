//! Inference provider trait that the turn loop calls: request and response, classification of errors into transient,
//! permanent or context overflow, and a scripted provider to test without a real model
//! (`agent-sessions#FR-6`, `agent-sessions#NFR-1`, `agent-sessions/session#AC-8`, `AC-9`, `AC-11`). No wait and no retry
//! here: the backoff belongs to the turn loop (`agent-sessions/session` backoff).

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use serde_json::Value;

use crate::agents::ResolvedProfile;
use crate::session::{ImageData, Message, Reasoning};

/// Class of an inference error, which tells the turn loop what to do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorClass {
    /// The failure may go away: rate limit, server error, network failure, timeout. The turn loop may retry.
    Transient,
    /// The failure will not go away by itself: bad request, authentication, unknown resource, other client error.
    Permanent,
    /// The request is larger than the model context. The turn loop may compact and retry.
    ContextOverflow,
}

/// Why the server stopped generating a response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FinishReason {
    /// The model reached a natural end of its answer.
    Stop,
    /// The output limit cut the response.
    Length,
    /// The model stopped to call tools.
    ToolCalls,
    /// Any other reason the server reports.
    Other,
}

/// Usage reported by the provider for one response: prompt tokens, completion tokens and, when given, the reasoning
/// tokens (part of the completion tokens).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReportedUsage {
    prompt: u64,
    completion: u64,
    reasoning: Option<u64>,
}

impl ReportedUsage {
    /// Builds the usage: the prompt tokens and the completion tokens.
    #[must_use]
    pub const fn new(prompt: u64, completion: u64) -> Self {
        Self {
            prompt,
            completion,
            reasoning: None,
        }
    }

    /// Sets the reasoning tokens the provider reports (part of the completion tokens).
    #[must_use]
    pub const fn with_reasoning(mut self, reasoning: u64) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    /// Returns the reasoning tokens, if the provider reports them.
    #[must_use]
    pub const fn reasoning(&self) -> Option<u64> {
        self.reasoning
    }

    /// Returns the prompt tokens.
    #[must_use]
    pub const fn prompt(&self) -> u64 {
        self.prompt
    }

    /// Returns the completion tokens.
    #[must_use]
    pub const fn completion(&self) -> u64 {
        self.completion
    }
}

/// Error of an inference call. Its message names the cause and never carries the content of a request nor a secret.
#[derive(Debug, thiserror::Error)]
#[error("{message}")]
#[non_exhaustive]
pub struct InferenceError {
    class: ErrorClass,
    message: String,
}

impl InferenceError {
    /// Builds an error of class `class` with the text `message`.
    #[must_use]
    pub const fn new(class: ErrorClass, message: String) -> Self {
        Self { class, message }
    }

    /// Returns the class of the error.
    #[must_use]
    pub const fn class(&self) -> ErrorClass {
        self.class
    }

    /// Returns the message of the error.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Request of one inference call: resolved profile, system prompt, messages, tool definitions as JSON, the reasoning
/// to replay, and the image bytes to send.
///
/// The reasoning is a list parallel to `messages`: entry `i` is the reasoning to send back with message `i`, or nothing.
/// The image bytes are parallel to `messages` like the reasoning: entry `i` holds the bytes of the images of message
/// `i` to send, in the order of its references, and is empty by default (`agent-sessions/vision#FR-1`). A provider
/// writes a mention for any reference without bytes.
///
/// It is owned, so that the request can cross tasks and be recorded by a test provider.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct InferenceRequest {
    profile: ResolvedProfile,
    system_prompt: String,
    messages: Vec<Message>,
    tools: Vec<Value>,
    reasoning: Vec<Option<Reasoning>>,
    images: Vec<Vec<ImageData>>,
}

impl InferenceRequest {
    /// Builds a request from its parts. The image bytes are empty; [`InferenceRequest::with_images`] sets them.
    #[must_use]
    pub const fn new(
        profile: ResolvedProfile,
        system_prompt: String,
        messages: Vec<Message>,
        tools: Vec<Value>,
        reasoning: Vec<Option<Reasoning>>,
    ) -> Self {
        Self {
            profile,
            system_prompt,
            messages,
            tools,
            reasoning,
            images: Vec::new(),
        }
    }

    /// Sets the bytes of the images to send, parallel to the messages: entry `i` holds the bytes of the images of
    /// message `i`, in the order of its references (`agent-sessions/vision#FR-1`).
    #[must_use]
    pub fn with_images(mut self, images: Vec<Vec<ImageData>>) -> Self {
        self.images = images;
        self
    }

    /// Returns the resolved profile, which carries the sampling parameters.
    #[must_use]
    pub const fn profile(&self) -> &ResolvedProfile {
        &self.profile
    }

    /// Returns the system prompt.
    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// Returns the messages, in order.
    #[must_use]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Returns the tool definitions, as JSON.
    #[must_use]
    pub fn tools(&self) -> &[Value] {
        &self.tools
    }

    /// Returns the reasoning to replay, parallel to the messages.
    #[must_use]
    pub fn reasoning(&self) -> &[Option<Reasoning>] {
        &self.reasoning
    }

    /// Returns the bytes of the images to send, parallel to the messages: entry `i` holds the bytes of the images of
    /// message `i`, in the order of its references.
    #[must_use]
    pub fn images(&self) -> &[Vec<ImageData>] {
        &self.images
    }
}

/// Response of one inference call: the message of the assistant and the usage the provider reports, if it does.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct InferenceResponse {
    message: Message,
    usage: Option<ReportedUsage>,
    finish_reason: Option<FinishReason>,
}

impl InferenceResponse {
    /// Builds a response from the assistant message and the reported usage.
    #[must_use]
    pub const fn new(message: Message, usage: Option<ReportedUsage>) -> Self {
        Self {
            message,
            usage,
            finish_reason: None,
        }
    }

    /// Sets the finish reason the server reports.
    #[must_use]
    pub const fn with_finish_reason(mut self, reason: FinishReason) -> Self {
        self.finish_reason = Some(reason);
        self
    }

    /// Returns the finish reason, `None` when the server does not give one.
    #[must_use]
    pub const fn finish_reason(&self) -> Option<FinishReason> {
        self.finish_reason
    }

    /// Returns the message of the assistant.
    #[must_use]
    pub const fn message(&self) -> &Message {
        &self.message
    }

    /// Returns the usage the provider reports, if it does.
    #[must_use]
    pub const fn usage(&self) -> Option<ReportedUsage> {
        self.usage
    }
}

/// One fragment of a streamed answer: a piece of the text or a piece of the reasoning, kept in emission order. The
/// reasoning never enters text fragments.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum InferenceFragment {
    /// A fragment of the text of the answer.
    Text(String),
    /// A fragment of the reasoning of the answer.
    Reasoning(String),
}

/// Inference provider, implemented by an adapter or by a test provider. It is `Send + Sync` and used through a generic
/// parameter only, never as a trait object.
pub trait InferenceProvider: Send + Sync {
    /// Sends `request` and returns the response.
    ///
    /// # Errors
    ///
    /// Returns an [`InferenceError`] carrying its [`ErrorClass`] when the call fails.
    fn complete(
        &self,
        request: InferenceRequest,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send;

    /// Sends `request`, streams the text of the answer to `fragments` in emission order, and returns the complete response.
    ///
    /// # Errors
    ///
    /// Returns an [`InferenceError`] carrying its [`ErrorClass`] when the call fails.
    fn stream<F>(
        &self,
        request: InferenceRequest,
        mut fragments: F,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send
    where
        F: FnMut(&str) + Send,
    {
        async move {
            let response = self.complete(request).await?;
            emit_whole(&response, &mut fragments);
            Ok(response)
        }
    }

    /// Sends `request`, streams the typed fragments of the answer to `fragments` in reception order, and returns the
    /// complete response.
    ///
    /// The default implementation calls [`InferenceProvider::stream`], converts each text fragment into an
    /// [`InferenceFragment::Text`], then emits at most one [`InferenceFragment::Reasoning`]: the final reasoning of
    /// the response, when it carries one, at the end of the stream. Since [`InferenceProvider::stream`] is
    /// text-only, this fallback cannot duplicate a reasoning fragment already emitted. Providers that implement only
    /// [`InferenceProvider::complete`] therefore keep their text streaming and gain this aggregated fallback.
    ///
    /// # Errors
    ///
    /// Returns an [`InferenceError`] carrying its [`ErrorClass`] when the call fails.
    fn stream_events<F>(
        &self,
        request: InferenceRequest,
        mut fragments: F,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send
    where
        F: FnMut(InferenceFragment) + Send,
    {
        async move {
            let response = self
                .stream(request, |text: &str| {
                    fragments(InferenceFragment::Text(text.to_owned()));
                })
                .await?;
            // The text stream never carries reasoning: the final reasoning of the response is the only one the
            // fallback can add, and it is added exactly once.
            if let Some(text) = final_reasoning(&response) {
                fragments(InferenceFragment::Reasoning(text.to_owned()));
            }
            Ok(response)
        }
    }
}

/// Any `Arc<P>` implements the provider when `P` does (`agent-sessions/agents#FR-11`): `complete`, `stream` and
/// `stream_events` delegate to `P` and return the same response, the same error and the same fragments, so a host can
/// share one provider between the turn loop and a summarizer without a wrapper.
impl<P: InferenceProvider + ?Sized> InferenceProvider for std::sync::Arc<P> {
    fn complete(
        &self,
        request: InferenceRequest,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
        <P as InferenceProvider>::complete(&**self, request)
    }

    fn stream<F>(
        &self,
        request: InferenceRequest,
        fragments: F,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send
    where
        F: FnMut(&str) + Send,
    {
        <P as InferenceProvider>::stream(&**self, request, fragments)
    }

    fn stream_events<F>(
        &self,
        request: InferenceRequest,
        fragments: F,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send
    where
        F: FnMut(InferenceFragment) + Send,
    {
        <P as InferenceProvider>::stream_events(&**self, request, fragments)
    }
}

/// Emits the text of the assistant message of `response` as one fragment. An empty text emits nothing.
fn emit_whole<F: FnMut(&str)>(response: &InferenceResponse, fragments: &mut F) {
    let text = match response.message() {
        Message::Assistant { content, .. } => content.as_str(),
        Message::System { .. }
        | Message::User { .. }
        | Message::ToolResult { .. }
        | Message::Boundary { .. }
        | Message::Discarded { .. } => "",
    };
    if !text.is_empty() {
        fragments(text);
    }
}

/// Emits each scripted fragment, in order.
fn emit_scripted<F: FnMut(&str)>(scripted: &[String], fragments: &mut F) {
    for fragment in scripted {
        fragments(fragment.as_str());
    }
}

/// Returns the reasoning text of the assistant message of `response`, when the message carries a non-empty one.
fn final_reasoning(response: &InferenceResponse) -> Option<&str> {
    match response.message() {
        Message::Assistant {
            reasoning: Some(reasoning),
            ..
        } => {
            let text = reasoning.text();
            if text.is_empty() { None } else { Some(text) }
        }
        Message::System { .. }
        | Message::User { .. }
        | Message::Assistant { .. }
        | Message::ToolResult { .. }
        | Message::Boundary { .. }
        | Message::Discarded { .. } => None,
    }
}

/// Emits the fragments a streamed result gives: the typed fragments when they are scripted, otherwise the scripted
/// text fragments as [`InferenceFragment::Text`], otherwise the whole answer as one [`InferenceFragment::Text`].
fn emit_scripted_events<F: FnMut(InferenceFragment)>(
    response: &InferenceResponse,
    scripted: &[String],
    typed: &[InferenceFragment],
    fragments: &mut F,
) {
    if !typed.is_empty() {
        for fragment in typed {
            fragments(fragment.clone());
        }
        return;
    }
    if scripted.is_empty() {
        emit_whole(response, &mut |text: &str| {
            fragments(InferenceFragment::Text(text.to_owned()));
        });
        return;
    }
    for text in scripted {
        fragments(InferenceFragment::Text(text.clone()));
    }
}

/// Classifies an HTTP status: `Some` class for a failure, `None` for a success.
///
/// `context_overflow` tells whether the response body signals a context overflow. Statuses 429 and 5xx are transient;
/// status 400 with the overflow signal is a context overflow; the other 4xx are permanent. A status outside those ranges
/// is also permanent.
#[must_use]
pub const fn classify_status(status: u16, context_overflow: bool) -> Option<ErrorClass> {
    match status {
        200..=299 => None,
        429 | 500..=599 => Some(ErrorClass::Transient),
        400 if context_overflow => Some(ErrorClass::ContextOverflow),
        _ => Some(ErrorClass::Permanent),
    }
}

/// Scripted provider: each call consumes the next prepared result, and every request is recorded before answering.
/// It is shared between tasks through its internal lock.
#[derive(Debug)]
#[non_exhaustive]
pub struct ScriptedProvider {
    state: Mutex<ScriptState>,
}

/// State of a scripted provider: the results still to give, the fragments of each of them, and the requests received.
#[derive(Debug)]
struct ScriptState {
    script: VecDeque<Result<InferenceResponse, InferenceError>>,
    fragments: VecDeque<Vec<String>>,
    typed: VecDeque<Vec<InferenceFragment>>,
    requests: Vec<InferenceRequest>,
}

/// The next prepared result of a script, with its scripted text fragments and its scripted typed fragments.
type ScriptedEntry = (
    Result<InferenceResponse, InferenceError>,
    Vec<String>,
    Vec<InferenceFragment>,
);

impl ScriptedProvider {
    /// Builds a provider that gives `script` in order: each call takes the next result.
    #[must_use]
    pub fn new(script: Vec<Result<InferenceResponse, InferenceError>>) -> Self {
        Self {
            state: Mutex::new(ScriptState {
                script: VecDeque::from(script),
                fragments: VecDeque::new(),
                typed: VecDeque::new(),
                requests: Vec::new(),
            }),
        }
    }

    /// Scripts the fragments of each result, in the order of the script. A result without fragments is streamed as one
    /// fragment.
    #[must_use]
    pub fn with_fragments(mut self, fragments: Vec<Vec<String>>) -> Self {
        self.state
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .fragments = VecDeque::from(fragments);
        self
    }

    /// Scripts the typed fragments each result emits through [`InferenceProvider::stream_events`], in the order of the
    /// script. A result without typed fragments falls back to the text fragments, then to the whole answer.
    #[must_use]
    pub fn with_typed_fragments(mut self, fragments: Vec<Vec<InferenceFragment>>) -> Self {
        self.state.get_mut().unwrap_or_else(PoisonError::into_inner).typed = VecDeque::from(fragments);
        self
    }

    /// Returns the requests received so far, in order.
    #[must_use]
    pub fn requests(&self) -> Vec<InferenceRequest> {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .requests
            .clone()
    }

    /// Records `request`, then takes the next prepared result with its scripted fragments. An exhausted script is a
    /// permanent error, with no fragment.
    fn next(&self, request: InferenceRequest) -> ScriptedEntry {
        let (next, fragments, typed) = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            state.requests.push(request);
            (
                state.script.pop_front(),
                state.fragments.pop_front(),
                state.typed.pop_front(),
            )
        };
        let result = next.unwrap_or_else(|| {
            Err(InferenceError::new(
                ErrorClass::Permanent,
                "script exhausted".to_owned(),
            ))
        });
        (result, fragments.unwrap_or_default(), typed.unwrap_or_default())
    }
}

impl InferenceProvider for ScriptedProvider {
    fn complete(
        &self,
        request: InferenceRequest,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
        std::future::ready(self.next(request).0)
    }

    fn stream<F>(
        &self,
        request: InferenceRequest,
        mut fragments: F,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send
    where
        F: FnMut(&str) + Send,
    {
        let (result, scripted, _) = self.next(request);
        if let Ok(response) = &result {
            if scripted.is_empty() {
                emit_whole(response, &mut fragments);
            } else {
                emit_scripted(&scripted, &mut fragments);
            }
        }
        std::future::ready(result)
    }

    fn stream_events<F>(
        &self,
        request: InferenceRequest,
        mut fragments: F,
    ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send
    where
        F: FnMut(InferenceFragment) + Send,
    {
        let (result, scripted, typed) = self.next(request);
        if let Ok(response) = &result {
            emit_scripted_events(response, &scripted, &typed, &mut fragments);
        }
        std::future::ready(result)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{
        ErrorClass, FinishReason, InferenceError, InferenceFragment, InferenceProvider as _,
        InferenceRequest, InferenceResponse, ReportedUsage, ScriptedProvider, classify_status,
    };
    use crate::agents::{ModelProfile, ResolvedProfile};
    use crate::session::{DiscardCause, ImageData, ImageMediaType, ImageRef, Message, Reasoning};

    fn profile() -> ResolvedProfile {
        ModelProfile::new(
            "strix-qwen".to_owned(),
            "vllm-strix".to_owned(),
            "qwen3.8-flash-next".to_owned(),
        )
        .with_context_size(32_768)
        .resolve(None)
        .expect("a profile with a context size resolves")
    }

    /// Completes one request tagged with `tag` on a shared provider.
    async fn complete_tagged(
        provider: Arc<ScriptedProvider>,
        tag: usize,
    ) -> Result<InferenceResponse, InferenceError> {
        provider.complete(request(&tag.to_string())).await
    }

    /// A request whose system prompt names `tag`, so that requests can be told apart.
    fn request(tag: &str) -> InferenceRequest {
        InferenceRequest::new(
            profile(),
            format!("system {tag}"),
            vec![Message::user(format!("hello {tag}"))],
            Vec::new(),
            vec![None],
        )
    }

    fn answer(text: &str) -> InferenceResponse {
        InferenceResponse::new(
            Message::assistant(text.to_owned(), None, Vec::new()),
            Some(ReportedUsage::new(10, 3)),
        )
    }

    fn transient(text: &str) -> InferenceError {
        InferenceError::new(ErrorClass::Transient, text.to_owned())
    }

    #[test]
    fn status_classification() {
        for status in [429, 500, 503] {
            assert_eq!(
                classify_status(status, false),
                Some(ErrorClass::Transient),
                "status {status} must be transient"
            );
        }
        for status in [400, 401, 403, 404, 418] {
            assert_eq!(
                classify_status(status, false),
                Some(ErrorClass::Permanent),
                "status {status} must be permanent"
            );
        }
        assert_eq!(classify_status(200, false), None, "a success is not an error");
        for status in [201, 204, 299] {
            assert_eq!(
                classify_status(status, false),
                None,
                "every 2xx status is a success, status {status} included"
            );
        }
    }

    // Must: the bounds of the classes. 1xx and 3xx, 4xx other than 429, 5xx beyond 599 and codes beyond 599 are permanent;
    // the overflow signal changes only the answer for 400.
    #[test]
    fn status_classification_bounds() {
        for status in [199, 300, 428, 430, 499, 600] {
            assert_eq!(
                classify_status(status, false),
                Some(ErrorClass::Permanent),
                "status {status} is outside the transient ranges and must be permanent"
            );
        }
        assert_eq!(
            classify_status(599, false),
            Some(ErrorClass::Transient),
            "599 is the last server error and must be transient"
        );
        for status in [
            199, 200, 299, 300, 401, 403, 404, 418, 428, 429, 499, 500, 503, 599, 600,
        ] {
            assert_eq!(
                classify_status(status, true),
                classify_status(status, false),
                "the overflow signal must not change the class of status {status}"
            );
        }
    }

    #[test]
    fn context_overflow_is_its_own_class() {
        assert_eq!(
            classify_status(400, true),
            Some(ErrorClass::ContextOverflow),
            "a 400 whose body signals a context overflow must be ContextOverflow"
        );
    }

    #[tokio::test]
    async fn scripted_provider_replays_its_script() {
        let provider = ScriptedProvider::new(vec![
            Err(transient("first failure")),
            Err(transient("second failure")),
            Ok(answer("the answer")),
        ]);
        let first = provider.complete(request("a")).await;
        assert!(
            matches!(&first, Err(error) if error.class() == ErrorClass::Transient && error.message() == "first failure"),
            "the first call must return the first scripted error, got {first:?}"
        );
        let second = provider.complete(request("b")).await;
        assert!(
            matches!(&second, Err(error) if error.message() == "second failure"),
            "the second call must return the second scripted error, got {second:?}"
        );
        let third = provider.complete(request("c")).await;
        assert_eq!(
            third.map(|response| response.message().clone()).ok(),
            Some(Message::assistant("the answer", None, Vec::new())),
            "the third call must return the scripted response"
        );
    }

    #[tokio::test]
    async fn scripted_provider_records_requests() {
        let provider = ScriptedProvider::new(vec![Ok(answer("one")), Ok(answer("two"))]);
        let first = request("first");
        let second = request("second");
        let _first_answer = provider
            .complete(first.clone())
            .await
            .expect("the first scripted response must be given");
        let _second_answer = provider
            .complete(second.clone())
            .await
            .expect("the second scripted response must be given");
        assert_eq!(
            provider.requests(),
            vec![first, second],
            "requests must be recorded in the order they were received"
        );
    }

    #[tokio::test]
    async fn exhausted_script_is_a_permanent_error() {
        let provider = ScriptedProvider::new(Vec::new());
        let result = provider.complete(request("none")).await;
        assert!(
            matches!(&result, Err(error) if error.class() == ErrorClass::Permanent && error.message() == "script exhausted"),
            "an exhausted script must fail Permanent with the message `script exhausted`, got {result:?}"
        );
    }

    // Must: every request is recorded before answering, and that holds when the script is exhausted too.
    #[tokio::test]
    async fn exhausted_script_still_records_the_request() {
        let provider = ScriptedProvider::new(Vec::new());
        let sent = request("exhausted");
        let result = provider.complete(sent.clone()).await;
        assert!(
            matches!(&result, Err(error) if error.class() == ErrorClass::Permanent && error.message() == "script exhausted"),
            "an exhausted script must still fail Permanent, got {result:?}"
        );
        assert_eq!(
            provider.requests(),
            vec![sent],
            "the request received after the script is exhausted must be recorded"
        );
    }

    #[tokio::test]
    async fn shared_between_tasks() {
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(answer("r1")),
            Ok(answer("r2")),
            Ok(answer("r3")),
            Ok(answer("r4")),
        ]));
        let mut handles = Vec::new();
        for index in 0..4 {
            handles.push(tokio::spawn(complete_tagged(Arc::clone(&provider), index)));
        }
        let mut texts = Vec::new();
        for handle in handles {
            let result = handle.await.expect("a task must not panic");
            let response = result.expect("each task must get a scripted response");
            texts.push(response.message().clone());
        }
        assert_eq!(
            provider.requests().len(),
            4,
            "four requests must be recorded, one per task"
        );
        texts.sort_by_key(|message| format!("{message:?}"));
        texts.dedup();
        assert_eq!(
            texts.len(),
            4,
            "no scripted result may be used twice: four distinct responses expected"
        );
    }

    /// A provider that implements only `complete`, to test the default streaming method.
    #[derive(Debug)]
    struct CompleteOnly {
        answer: InferenceResponse,
    }

    impl super::InferenceProvider for CompleteOnly {
        fn complete(
            &self,
            _request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            std::future::ready(Ok(self.answer.clone()))
        }
    }

    #[tokio::test]
    async fn default_stream_emits_the_whole_answer_as_one_fragment() {
        let provider = CompleteOnly {
            answer: answer("Bonjour"),
        };
        let mut received: Vec<String> = Vec::new();
        let response = provider
            .stream(request("default"), |fragment: &str| {
                received.push(fragment.to_owned());
            })
            .await
            .expect("the default stream must answer like complete");
        assert_eq!(
            response,
            answer("Bonjour"),
            "the response of the stream must be the one complete returns"
        );
        assert_eq!(
            received,
            vec!["Bonjour"],
            "the default stream must emit the whole answer as one fragment"
        );
    }

    #[tokio::test]
    async fn scripted_fragments_arrive_in_order() {
        let provider = ScriptedProvider::new(vec![Ok(answer("Bonjour!"))]).with_fragments(vec![vec![
            "Bon".to_owned(),
            "jour".to_owned(),
            "!".to_owned(),
        ]]);
        let mut received: Vec<String> = Vec::new();
        let response = provider
            .stream(request("streamed"), |fragment: &str| {
                received.push(fragment.to_owned());
            })
            .await
            .expect("the scripted reply must be given");
        assert_eq!(
            received,
            vec!["Bon", "jour", "!"],
            "the scripted fragments must arrive in order"
        );
        assert_eq!(
            response.message(),
            &Message::assistant("Bonjour!", None, Vec::new()),
            "the response is the complete scripted answer, not the fragments"
        );
        assert_eq!(
            provider.requests().len(),
            1,
            "the streamed request must be recorded"
        );
    }

    #[tokio::test]
    async fn failed_stream_emits_no_fragment() {
        let provider = ScriptedProvider::new(vec![Err(transient("down"))]);
        let mut received: Vec<String> = Vec::new();
        let result = provider
            .stream(request("failing"), |fragment: &str| {
                received.push(fragment.to_owned());
            })
            .await;
        assert!(
            matches!(&result, Err(error) if error.class() == ErrorClass::Transient),
            "a failed stream must fail with the scripted class, got {result:?}"
        );
        assert!(
            received.is_empty(),
            "a failed stream must emit no fragment, got {received:?}"
        );
    }

    /// A provider whose `complete` fails, to test the default streaming method on a failure.
    #[derive(Debug)]
    struct CompleteFailing;

    impl super::InferenceProvider for CompleteFailing {
        fn complete(
            &self,
            _request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            std::future::ready(Err(transient("down")))
        }
    }

    /// A provider whose `complete` answers an empty text, to test the default streaming method on an empty answer.
    #[derive(Debug)]
    struct CompleteEmpty;

    impl super::InferenceProvider for CompleteEmpty {
        fn complete(
            &self,
            _request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            std::future::ready(Ok(answer("")))
        }
    }

    // Scenario: défaut de stream quand complete échoue : aucun fragment
    #[tokio::test]
    async fn default_stream_failure_emits_no_fragment() {
        let provider = CompleteFailing;
        let mut received: Vec<String> = Vec::new();
        let result = provider
            .stream(request("failing-default"), |fragment: &str| {
                received.push(fragment.to_owned());
            })
            .await;
        assert!(
            matches!(&result, Err(error) if error.class() == ErrorClass::Transient),
            "a failing complete must make the default stream fail with the same error, got {result:?}"
        );
        assert!(
            received.is_empty(),
            "a failing complete must make the default stream emit no fragment, got {received:?}"
        );
    }

    // Scenario: réponse vide en flux par défaut : aucun fragment
    #[tokio::test]
    async fn default_stream_empty_answer_emits_no_fragment() {
        let provider = CompleteEmpty;
        let mut received: Vec<String> = Vec::new();
        let response = provider
            .stream(request("empty-default"), |fragment: &str| {
                received.push(fragment.to_owned());
            })
            .await
            .expect("an empty answer is a successful answer");
        assert_eq!(
            response,
            answer(""),
            "the response of an empty answer must be the one complete returns"
        );
        assert!(
            received.is_empty(),
            "an empty answer must emit no fragment, got {received:?}"
        );
    }

    /// A provider whose `complete` answers a discarded message, to test the default streaming method on a message that
    /// is not an assistant message.
    #[derive(Debug)]
    struct CompleteDiscarded;

    impl super::InferenceProvider for CompleteDiscarded {
        fn complete(
            &self,
            _request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            std::future::ready(Ok(InferenceResponse::new(
                Message::discarded(
                    DiscardCause::Empty,
                    Some(Reasoning::new("vllm-strix", "a thought never sent as text")),
                ),
                None,
            )))
        }
    }

    // Test de non-régression (../session/history.sdd #4, ./inference.sdd #14) : `emit_whole` traite le message
    // écarté comme les autres variantes sans texte.
    #[tokio::test]
    async fn default_stream_discarded_message_emits_no_fragment() {
        let provider = CompleteDiscarded;
        let mut received: Vec<String> = Vec::new();
        let response = provider
            .stream(request("discarded-default"), |fragment: &str| {
                received.push(fragment.to_owned());
            })
            .await
            .expect("a discarded message is a successful answer");
        assert_eq!(
            response.message(),
            &Message::discarded(
                DiscardCause::Empty,
                Some(Reasoning::new("vllm-strix", "a thought never sent as text")),
            ),
            "the response of the stream must be the one complete returns"
        );
        assert!(
            received.is_empty(),
            "a message that is not an assistant message must emit no fragment, got {received:?}"
        );
    }

    #[tokio::test]
    async fn poisoned_lock_is_recovered() {
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(answer("after the poison"))]));
        let poisoner = Arc::clone(&provider);
        let joined = std::thread::spawn(move || {
            let _guard = poisoner
                .state
                .lock()
                .expect("the lock is not poisoned before the test poisons it");
            panic!("poisoning the script lock for the test");
        })
        .join();
        assert!(
            joined.is_err(),
            "the poisoning thread must panic while holding the lock"
        );
        let result = provider.complete(request("after")).await;
        assert!(
            matches!(&result, Ok(response) if response.message() == &Message::assistant("after the poison", None, Vec::new())),
            "a poisoned lock must be recovered and the script still answered, got {result:?}"
        );
        assert_eq!(
            provider.requests().len(),
            1,
            "the request received after the poisoning must be recorded"
        );
    }

    // Scenario: la raison de fin et les jetons de raisonnement se portent
    #[test]
    fn finish_reason_and_reasoning_tokens_are_carried() {
        let usage = ReportedUsage::new(10, 20).with_reasoning(15);
        let response = answer("x").with_finish_reason(FinishReason::Length);
        let response = InferenceResponse::new(response.message().clone(), Some(usage))
            .with_finish_reason(FinishReason::Length);
        assert_eq!(response.finish_reason(), Some(FinishReason::Length));
        assert_eq!(response.usage().and_then(|u| u.reasoning()), Some(15));
        assert_eq!(
            response.usage().map(|u| (u.prompt(), u.completion())),
            Some((10, 20))
        );
        let plain = answer("x");
        assert_eq!(
            plain.finish_reason(),
            None,
            "a response without a reason must give None"
        );
        assert_eq!(plain.usage().and_then(|u| u.reasoning()), None);
    }

    #[test]
    fn finish_reason_serializes_in_snake_case() {
        let json = serde_json::to_string(&FinishReason::ToolCalls).expect("serializes");
        assert_eq!(json, "\"tool_calls\"");
        let back: FinishReason = serde_json::from_str("\"length\"").expect("deserializes");
        assert_eq!(back, FinishReason::Length);
    }

    #[tokio::test]
    async fn scripted_provider_returns_the_scripted_finish_reason() {
        let provider = ScriptedProvider::new(vec![
            Ok(answer("cut").with_finish_reason(FinishReason::Length)),
            Ok(answer("plain")),
        ]);
        let first = provider.complete(request("a")).await.expect("scripted");
        assert_eq!(first.finish_reason(), Some(FinishReason::Length));
        let second = provider.stream(request("b"), |_| {}).await.expect("scripted");
        assert_eq!(second.finish_reason(), None);
    }

    #[test]
    fn requests_and_responses_clone_and_compare() {
        let built = request("same");
        let copy = built.clone();
        assert_eq!(copy, built, "a cloned request must equal the original");
        assert_ne!(built, request("other"), "requests with other content must differ");
        let reasoned = InferenceResponse::new(
            Message::assistant("text", Some(Reasoning::new("vllm-strix", "thought")), Vec::new()),
            None,
        );
        let reasoned_copy = reasoned.clone();
        assert_eq!(
            reasoned_copy, reasoned,
            "a cloned response must equal the original"
        );
        assert_ne!(
            reasoned,
            answer("text"),
            "a response without the reasoning must differ"
        );
    }

    // Must: `InferenceRequest` porte, par message et dans l'ordre comme `reasoning`, les octets des images à
    // envoyer (vide par défaut)
    #[test]
    fn the_request_carries_the_image_bytes_per_message() {
        let messages = vec![Message::user("un"), Message::user("deux")];
        let built = InferenceRequest::new(
            profile(),
            "system".to_owned(),
            messages,
            Vec::new(),
            vec![None, None],
        );
        assert!(
            built.images().is_empty(),
            "a request built without images carries none"
        );
        let png = ImageData::new(ImageMediaType::Png, b"\x89PNG\r\n\x1a\n-fake".to_vec());
        let sent = built.with_images(vec![vec![png.clone()], Vec::new()]);
        let expected = vec![vec![png], Vec::new()];
        assert_eq!(
            sent.images(),
            expected.as_slice(),
            "entry `i` holds the image bytes of message `i`, in order"
        );
        assert_eq!(
            sent.images().len(),
            sent.messages().len(),
            "the image bytes are parallel to the messages, like the reasoning"
        );
        assert_eq!(
            sent,
            sent.clone(),
            "a request carrying image bytes clones and compares like any other"
        );
    }

    // Must (agent-sessions/vision#FR-8): le Debug d'une requête ne porte jamais les octets d'une image
    #[test]
    fn the_debug_of_a_request_hides_the_image_bytes() {
        let bytes = vec![0xDEu8, 0xAD, 0xBE, 0xEF];
        let png = ImageData::new(ImageMediaType::Png, bytes.clone());
        let request = InferenceRequest::new(
            profile(),
            "system".to_owned(),
            vec![Message::user_with_images(
                "voici",
                vec![ImageRef::new(
                    "img-1",
                    ImageMediaType::Png,
                    u64::try_from(bytes.len()).expect("a test size fits in 64 bits"),
                )],
            )],
            Vec::new(),
            vec![None],
        )
        .with_images(vec![vec![png]]);
        let shown = format!("{request:?}");
        assert!(
            !shown.contains("[222, 173, 190, 239]") && !shown.contains("3q2+7w=="),
            "the debug must never show the bytes of an image, got {shown}"
        );
        assert!(
            shown.contains("Png"),
            "the debug shows the declared media type, got {shown}"
        );
    }

    /// Completes `request` through the trait, the way the turn loop uses a shared provider.
    async fn complete_through<P: super::InferenceProvider + ?Sized>(
        provider: &P,
        request: InferenceRequest,
    ) -> Result<InferenceResponse, InferenceError> {
        provider.complete(request).await
    }

    /// Streams `request` through the trait, collecting the fragments the caller receives.
    async fn stream_through<P: super::InferenceProvider + ?Sized>(
        provider: &P,
        request: InferenceRequest,
    ) -> (Vec<String>, Result<InferenceResponse, InferenceError>) {
        let mut received: Vec<String> = Vec::new();
        let result = provider
            .stream(request, |fragment: &str| received.push(fragment.to_owned()))
            .await;
        (received, result)
    }

    /// Streams `request` through the typed stream, collecting the fragments the caller receives.
    async fn typed_stream_through<P: super::InferenceProvider + ?Sized>(
        provider: &P,
        request: InferenceRequest,
    ) -> (Vec<InferenceFragment>, Result<InferenceResponse, InferenceError>) {
        let mut received: Vec<InferenceFragment> = Vec::new();
        let result = provider
            .stream_events(request, |fragment: InferenceFragment| received.push(fragment))
            .await;
        (received, result)
    }

    // Scenario : un fournisseur partagé par `Arc` se comporte comme le fournisseur nu
    #[tokio::test]
    async fn arc_provider_behaves_like_the_bare_provider() {
        let shared = Arc::new(
            ScriptedProvider::new(vec![Ok(answer("Bonjour")), Err(transient("later"))])
                .with_fragments(vec![vec!["Bon".to_owned(), "jour".to_owned()]]),
        );
        let alias = Arc::clone(&shared);
        let first = request("arc");
        let response = complete_through(&shared, first.clone())
            .await
            .expect("the Arc must give the scripted response like the bare provider");
        assert_eq!(
            response,
            answer("Bonjour"),
            "complete called through the Arc must return the scripted response"
        );
        let second = request("arc clone");
        let (received, result) = stream_through(&alias, second.clone()).await;
        assert!(
            matches!(&result, Err(error) if error.class() == ErrorClass::Transient),
            "stream called through the Arc clone must return the scripted error, got {result:?}"
        );
        assert!(
            received.is_empty(),
            "a failed stream through the Arc clone must emit no fragment, got {received:?}"
        );
        assert_eq!(
            shared.requests(),
            vec![first, second],
            "the shared provider must record both requests, in the order they were received"
        );
    }

    // Scenario : le flux d'un `Arc` garde les fragments du fournisseur
    #[tokio::test]
    async fn arc_stream_keeps_the_provider_fragments() {
        let shared = Arc::new(
            ScriptedProvider::new(vec![Ok(answer("Bonjour"))])
                .with_fragments(vec![vec!["Bon".to_owned(), "jour".to_owned()]]),
        );
        let (received, result) = stream_through(&shared, request("arc fragments")).await;
        let response = result.expect("the Arc must give the scripted response");
        assert_eq!(
            received,
            vec!["Bon", "jour"],
            "the stream of an Arc must keep the provider fragments, not the whole text as one fragment"
        );
        assert_eq!(
            response,
            answer("Bonjour"),
            "the response of the stream must be the one the provider returns"
        );
    }

    /// A provider that implements only `complete` and answers a reasoned text, to test the default typed stream.
    #[derive(Debug)]
    struct CompleteReasoned;

    impl super::InferenceProvider for CompleteReasoned {
        fn complete(
            &self,
            _request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            std::future::ready(Ok(InferenceResponse::new(
                Message::assistant(
                    "Bonjour",
                    Some(Reasoning::new("vllm-strix", "penser")),
                    Vec::new(),
                ),
                None,
            )))
        }
    }

    // Scenario: le flux typé conserve texte et raisonnement
    #[tokio::test]
    async fn typed_stream_keeps_text_and_reasoning() {
        let provider = ScriptedProvider::new(vec![Ok(answer("Bonjour")), Ok(answer("Bonjour"))])
            .with_typed_fragments(vec![vec![
                InferenceFragment::Reasoning("penser".to_owned()),
                InferenceFragment::Text("Bon".to_owned()),
                InferenceFragment::Reasoning("long".to_owned()),
                InferenceFragment::Text("jour".to_owned()),
            ]]);
        let (received, result) = typed_stream_through(&provider, request("typed")).await;
        let streamed = result.expect("the scripted reply must be given");
        assert_eq!(
            received,
            vec![
                InferenceFragment::Reasoning("penser".to_owned()),
                InferenceFragment::Text("Bon".to_owned()),
                InferenceFragment::Reasoning("long".to_owned()),
                InferenceFragment::Text("jour".to_owned()),
            ],
            "the typed fragments must arrive in the scripted order"
        );
        let completed = provider
            .complete(request("typed complete"))
            .await
            .expect("the second scripted response must be given");
        assert_eq!(
            streamed, completed,
            "the final response of the typed stream must be the one complete returns"
        );
    }

    // Scenario: le flux typé par défaut ajoute le raisonnement final
    #[tokio::test]
    async fn default_typed_stream_appends_the_final_reasoning() {
        let provider = CompleteReasoned;
        let (received, result) = typed_stream_through(&provider, request("typed-default")).await;
        let response = result.expect("the default typed stream must answer like complete");
        assert_eq!(
            received,
            vec![
                InferenceFragment::Text("Bonjour".to_owned()),
                InferenceFragment::Reasoning("penser".to_owned()),
            ],
            "the default typed stream must emit the text first, then the final reasoning as one fragment"
        );
        assert_eq!(
            response.message(),
            &Message::assistant(
                "Bonjour",
                Some(Reasoning::new("vllm-strix", "penser")),
                Vec::new(),
            ),
            "the response of the typed stream must be the one complete returns"
        );
    }

    // Scenario: le flux typé d'un Arc délègue au fournisseur
    #[tokio::test]
    async fn arc_typed_stream_delegates_to_the_provider() {
        let typed_provider = || {
            ScriptedProvider::new(vec![Ok(answer("Bonjour"))]).with_typed_fragments(vec![vec![
                InferenceFragment::Reasoning("penser".to_owned()),
                InferenceFragment::Text("Bon".to_owned()),
                InferenceFragment::Text("jour".to_owned()),
            ]])
        };
        let shared = Arc::new(typed_provider());
        let bare = typed_provider();
        let sent = request("arc typed");
        let (via_arc, arc_result) = typed_stream_through(&shared, sent.clone()).await;
        let (via_bare, bare_result) = typed_stream_through(&bare, request("bare typed")).await;
        let arc_response = arc_result.expect("the Arc must give the scripted response");
        let bare_response = bare_result.expect("the bare provider must give the scripted response");
        assert_eq!(
            via_arc, via_bare,
            "the typed fragments of an Arc must be those of the bare provider"
        );
        assert_eq!(
            arc_response, bare_response,
            "the response of the typed stream of an Arc must be the one the bare provider returns"
        );
        assert_eq!(
            via_arc,
            vec![
                InferenceFragment::Reasoning("penser".to_owned()),
                InferenceFragment::Text("Bon".to_owned()),
                InferenceFragment::Text("jour".to_owned()),
            ],
            "the typed stream of an Arc must keep the scripted fragments"
        );
        assert_eq!(
            shared.requests(),
            vec![sent],
            "the shared provider must record the request received through the Arc"
        );
    }

    // Scenario: le repli scripté convertit les fragments texte
    #[tokio::test]
    async fn scripted_fallback_converts_text_fragments() {
        let provider = ScriptedProvider::new(vec![Ok(answer("Bonjour!"))])
            .with_fragments(vec![vec!["Bon".to_owned(), "jour".to_owned()]]);
        let (received, result) = typed_stream_through(&provider, request("scripted fallback")).await;
        let response = result.expect("the scripted reply must be given");
        assert_eq!(
            received,
            vec![
                InferenceFragment::Text("Bon".to_owned()),
                InferenceFragment::Text("jour".to_owned()),
            ],
            "the scripted text fragments must arrive as Text fragments, in order, and no Reasoning"
        );
        assert_eq!(
            response,
            answer("Bonjour!"),
            "the response of the typed stream must be the one the provider returns"
        );
    }

    // Scenario: le repli scripté utilise la réponse entière quand les fragments sont absents
    #[tokio::test]
    async fn scripted_fallback_uses_the_whole_answer_when_fragments_are_absent() {
        let provider = ScriptedProvider::new(vec![Ok(InferenceResponse::new(
            Message::assistant(
                "Bonjour",
                Some(Reasoning::new("vllm-strix", "penser")),
                Vec::new(),
            ),
            None,
        ))]);
        let (received, result) = typed_stream_through(&provider, request("whole answer fallback")).await;
        let response = result.expect("the scripted reply must be given");
        assert_eq!(
            received,
            vec![InferenceFragment::Text("Bonjour".to_owned())],
            "without scripted fragments, the typed stream must emit the whole answer as one Text \
             fragment, and the scripted fallback must not add any Reasoning"
        );
        assert_eq!(
            response.message(),
            &Message::assistant(
                "Bonjour",
                Some(Reasoning::new("vllm-strix", "penser")),
                Vec::new(),
            ),
            "the response of the typed stream must be the one the provider returns"
        );
    }

    // Scenario: le repli ignore le raisonnement d'un message Discarded
    #[tokio::test]
    async fn typed_fallback_ignores_the_reasoning_of_a_discarded_message() {
        let provider = CompleteDiscarded;
        let (received, result) = typed_stream_through(&provider, request("discarded typed")).await;
        let response = result.expect("a discarded message is a successful answer");
        assert!(
            received.is_empty(),
            "a discarded message must produce neither Text nor Reasoning in the fallback, got {received:?}"
        );
        assert_eq!(
            response.message(),
            &Message::discarded(
                DiscardCause::Empty,
                Some(Reasoning::new("vllm-strix", "a thought never sent as text")),
            ),
            "the response of the typed stream must be the one complete returns"
        );
    }
}
