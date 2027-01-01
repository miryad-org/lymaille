//! Persisted history of a session: each message as the model received or produced it, with its reasoning and its
//! emitter, the tool calls, the outputs of `rhai_pad` and `skill` as capped, the segment boundaries, and the reasoning of
//! discarded responses (`agent-sessions/session#FR-12`, `agent-sessions/session#FR-14`,
//! `agent-sessions/session#FR-16`).

use serde::{Deserialize, Serialize};

use super::{BoundaryKind, ImageRef, SessionError, SessionResult};
use crate::clock::Timestamp;

/// Reasoning produced by the model, with the identifier of the provider or model that alone can replay it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Reasoning {
    emitter: String,
    text: String,
    /// The duration of the reasoning in milliseconds, when the turn loop measured it
    /// (`src/runtime/turn.sdd`, 0.12.0). Absent from the states persisted before this field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    duration_ms: Option<u64>,
}

impl Reasoning {
    /// Builds reasoning from the identifier of its emitter and its text.
    #[must_use]
    pub fn new<E: Into<String>, T: Into<String>>(emitter: E, text: T) -> Self {
        Self {
            emitter: emitter.into(),
            text: text.into(),
            duration_ms: None,
        }
    }

    /// Sets the duration of the reasoning in milliseconds, as the turn loop measured it.
    #[must_use]
    pub const fn with_duration_ms(mut self, duration_ms: u64) -> Self {
        self.duration_ms = Some(duration_ms);
        self
    }

    /// Returns the identifier of the provider or model that emitted the reasoning.
    #[must_use]
    pub fn emitter(&self) -> &str {
        &self.emitter
    }

    /// Returns the reasoning text, as produced.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the duration of the reasoning in milliseconds, when it was measured.
    #[must_use]
    pub const fn duration_ms(&self) -> Option<u64> {
        self.duration_ms
    }
}

/// A tool call of the assistant: its identifier, the tool name and its JSON arguments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolCall {
    id: String,
    name: String,
    arguments: serde_json::Value,
}

impl ToolCall {
    /// Builds a tool call.
    #[must_use]
    pub fn new<I: Into<String>, N: Into<String>>(id: I, name: N, arguments: serde_json::Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    /// Returns the identifier of the call.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Returns the name of the tool.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the JSON arguments of the call.
    #[must_use]
    pub const fn arguments(&self) -> &serde_json::Value {
        &self.arguments
    }
}

/// The outcome of a tool call: its wall duration and its masked failure text.
///
/// The turn loop records it on the result of every completed call. It is absent from the states persisted before
/// this field, which stay readable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolOutcome {
    duration_ms: u64,
    /// The masked failure text, when the call did not succeed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

impl ToolOutcome {
    /// Builds an outcome from the wall duration of the call in milliseconds and its masked failure text, when the
    /// call did not succeed.
    #[must_use]
    pub const fn new(duration_ms: u64, error: Option<String>) -> Self {
        Self { duration_ms, error }
    }

    /// Returns the wall duration of the call, in milliseconds.
    #[must_use]
    pub const fn duration_ms(&self) -> u64 {
        self.duration_ms
    }

    /// Returns the masked failure text of the call, when it did not succeed.
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

/// Why a response was discarded by the turn loop (`agent-sessions/session#FR-16`). Serializes as `empty` and
/// `truncated`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DiscardCause {
    /// The response had neither text nor tool call.
    Empty,
    /// The response was cut by the output limit before any text or tool call.
    Truncated,
}

/// One message of the history. Contents are kept as received or produced, never rewritten.
///
/// Each variant carries an optional instant, set by the adding APIs and read by [`Message::at`]
/// (`agent-sessions/session#FR-19`): an instant is not message content, and consumers that build a request, replay
/// reasoning or estimate tokens ignore it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
#[non_exhaustive]
pub enum Message {
    /// A system message.
    System {
        /// The text of the message.
        content: String,
        /// The instant of the message's addition, when an adding api set one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Timestamp>,
    },
    /// A message from the user.
    User {
        /// The text of the message.
        content: String,
        /// The images attached to the message: references of images stored with the session.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<ImageRef>,
        /// The instant of the message's addition, when an adding api set one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Timestamp>,
    },
    /// A message from the assistant: text, optional reasoning, and the tool calls it made.
    Assistant {
        /// The text of the message.
        content: String,
        /// The reasoning emitted with the message, when there is one.
        reasoning: Option<Reasoning>,
        /// The tool calls made by the message, in order.
        tool_calls: Vec<ToolCall>,
        /// The instant of the message's addition, when an adding api set one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Timestamp>,
    },
    /// The result of a tool call, as the model received it.
    ToolResult {
        /// Identifier of the tool call this result answers.
        call_id: String,
        /// Name of the tool.
        tool: String,
        /// Content as the model received it, truncated when it was too long.
        content: String,
        /// Length in characters of the output before truncation, when it was truncated.
        original_chars: Option<u64>,
        /// The outcome of the call: its duration and its masked failure text, recorded by the turn loop.
        /// Absent from the states persisted before this field.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        outcome: Option<ToolOutcome>,
        /// The instant of the message's addition, when an adding api set one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Timestamp>,
    },
    /// A segment boundary: start, compaction or restore.
    Boundary {
        /// Why the segment starts.
        kind: BoundaryKind,
        /// The instant of the message's addition, when an adding api set one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Timestamp>,
    },
    /// A response the turn loop discarded, kept for audit and diagnosis only
    /// (`agent-sessions/session#FR-16`). Never part of the conversation the model produced: it carries
    /// neither text nor tool call, and neither creates a pending call nor removes one.
    Discarded {
        /// Why the response was discarded.
        cause: DiscardCause,
        /// The reasoning produced until the response was discarded, when there is one.
        reasoning: Option<Reasoning>,
        /// The instant of the message's addition, when an adding api set one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<Timestamp>,
    },
}

impl Message {
    /// Builds a system message.
    #[must_use]
    pub fn system<C: Into<String>>(content: C) -> Self {
        Self::System {
            content: content.into(),
            at: None,
        }
    }

    /// Builds a user message.
    #[must_use]
    pub fn user<C: Into<String>>(content: C) -> Self {
        Self::User {
            content: content.into(),
            images: Vec::new(),
            at: None,
        }
    }

    /// Builds a user message with the images attached to it: references of images stored with the session
    /// (`agent-sessions/vision#FR-1`).
    #[must_use]
    pub fn user_with_images<C: Into<String>>(content: C, images: Vec<ImageRef>) -> Self {
        Self::User {
            content: content.into(),
            images,
            at: None,
        }
    }

    /// Builds an assistant message.
    #[must_use]
    pub fn assistant<C: Into<String>>(
        content: C,
        reasoning: Option<Reasoning>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self::Assistant {
            content: content.into(),
            reasoning,
            tool_calls,
            at: None,
        }
    }

    /// Builds the result of a tool call. `original_chars` is the length of the output before truncation, when it was
    /// truncated. The outcome is added by [`Message::with_outcome`].
    #[must_use]
    pub fn tool_result<I: Into<String>, T: Into<String>, C: Into<String>>(
        call_id: I,
        tool: T,
        content: C,
        original_chars: Option<u64>,
    ) -> Self {
        Self::ToolResult {
            call_id: call_id.into(),
            tool: tool.into(),
            content: content.into(),
            original_chars,
            outcome: None,
            at: None,
        }
    }

    /// Adds the outcome of the tool call to a tool result, as the turn loop records it. A message that is not a tool
    /// result is returned unchanged.
    #[must_use]
    pub fn with_outcome(mut self, outcome: ToolOutcome) -> Self {
        if let Self::ToolResult {
            outcome: recorded, ..
        } = &mut self
        {
            *recorded = Some(outcome);
        }
        self
    }

    /// Builds a segment boundary.
    #[must_use]
    pub const fn boundary(kind: BoundaryKind) -> Self {
        Self::Boundary { kind, at: None }
    }

    /// Builds a discarded message from its cause and the reasoning it produced, when there is one
    /// (`agent-sessions/session#FR-16`).
    #[must_use]
    pub const fn discarded(cause: DiscardCause, reasoning: Option<Reasoning>) -> Self {
        Self::Discarded {
            cause,
            reasoning,
            at: None,
        }
    }

    /// Returns the instant the adding api set for this message, when it set one
    /// (`agent-sessions/session#FR-19`). Reading only: the adding APIs of [`History`] are the only writers.
    #[must_use]
    pub const fn at(&self) -> Option<Timestamp> {
        match self {
            Self::System { at, .. }
            | Self::User { at, .. }
            | Self::Assistant { at, .. }
            | Self::ToolResult { at, .. }
            | Self::Boundary { at, .. }
            | Self::Discarded { at, .. } => *at,
        }
    }
}

/// Sets the instant of a message on its way into the history: the adding APIs are the only writers of the field
/// (`agent-sessions/session#FR-19`).
const fn stamp(message: &mut Message, at: Timestamp) {
    match message {
        Message::System { at: instant, .. }
        | Message::User { at: instant, .. }
        | Message::Assistant { at: instant, .. }
        | Message::ToolResult { at: instant, .. }
        | Message::Boundary { at: instant, .. }
        | Message::Discarded { at: instant, .. } => *instant = Some(at),
    }
}

/// Append-only history of one session. Pending tool calls are derived from the messages, never stored.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
#[non_exhaustive]
pub struct History {
    messages: Vec<Message>,
}

impl History {
    /// Builds an empty history.
    #[must_use]
    pub const fn new() -> Self {
        Self { messages: Vec::new() }
    }

    /// Appends a message, stamped with the `at` instant of its addition (`agent-sessions/session#FR-19`).
    /// Nothing already in the history is changed.
    pub fn push(&mut self, message: Message, at: Timestamp) {
        let mut message = message;
        stamp(&mut message, at);
        self.messages.push(message);
    }

    /// Appends a user message received during a turn, stamped with the `at` instant of its addition. It is refused, and
    /// nothing is appended, while a tool call waits
    /// for its result: the turn retries after the results (`agent-sessions/session#FR-14`).
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::PendingToolCall`] when some tool call has no result yet.
    pub fn push_user_during_turn<C: Into<String>>(&mut self, content: C, at: Timestamp) -> SessionResult<()> {
        if !self.pending_tool_calls().is_empty() {
            return Err(SessionError::PendingToolCall);
        }
        let mut message = Message::user(content);
        stamp(&mut message, at);
        self.messages.push(message);
        Ok(())
    }

    /// Marks the references of the history as withheld, by identifier (`src/session/image.sdd`): the turn loop calls
    /// it when a turn with images ends without a valid answer, before the save of the turn. The messages keep their
    /// place and their content; only the mark of the matching references changes, and it survives the save.
    pub(crate) fn mark_images_withheld(&mut self, references: &[ImageRef]) {
        let ids: Vec<&str> = references.iter().map(ImageRef::id).collect();
        for message in &mut self.messages {
            let Message::User { images, .. } = message else {
                continue;
            };
            images
                .iter_mut()
                .filter(|image| ids.contains(&image.id()))
                .for_each(ImageRef::mark_withheld);
        }
    }

    /// Returns the messages, in the order they were appended.
    #[must_use]
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Returns the identifiers of the tool calls of the assistant that have no result yet, in call order.
    #[must_use]
    pub fn pending_tool_calls(&self) -> Vec<&str> {
        let mut pending: Vec<&str> = Vec::new();
        for message in &self.messages {
            match message {
                Message::Assistant { tool_calls, .. } => pending.extend(tool_calls.iter().map(ToolCall::id)),
                Message::ToolResult { call_id, .. } => pending.retain(|id| *id != call_id.as_str()),
                Message::System { .. }
                | Message::User { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => {}
            }
        }
        pending
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{DiscardCause, History, Message, Reasoning, Timestamp, ToolCall, ToolOutcome};
    use crate::session::{ImageMediaType, ImageRef, SessionError, SessionResult};

    fn read_file_call(id: &str) -> ToolCall {
        ToolCall::new(id, "read_file", json!({"path": "notes.md"}))
    }

    #[test]
    fn messages_keep_their_order_and_content() {
        let mut history = History::new();
        history.push(Message::user("summarize the notes"), Timestamp::from_millis(1));
        history.push(
            Message::assistant(
                "I read the file first.",
                Some(Reasoning::new("model-x/replay", "the user wants a summary")),
                vec![read_file_call("call-1")],
            ),
            Timestamp::from_millis(2),
        );
        history.push(
            Message::tool_result("call-1", "read_file", "# Notes\nbuy milk", None),
            Timestamp::from_millis(3),
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");
        assert_eq!(back, history, "the history must be identical after a round trip");

        let [user, assistant, result] = back.messages() else {
            panic!("the history must hold its three messages in order");
        };
        assert!(
            matches!(user, Message::User { content, .. } if content == "summarize the notes"),
            "the user message must come first and be unchanged"
        );
        let Message::Assistant {
            reasoning: Some(reasoning),
            ..
        } = assistant
        else {
            panic!("the assistant message must keep its reasoning");
        };
        assert_eq!(
            reasoning.emitter(),
            "model-x/replay",
            "the reasoning emitter must be kept as given"
        );
        assert_eq!(
            reasoning.text(),
            "the user wants a summary",
            "the reasoning text must be kept as given"
        );
        let Message::ToolResult { content, .. } = result else {
            panic!("the tool result must come last");
        };
        assert_eq!(
            content, "# Notes\nbuy milk",
            "the tool output must be kept as the model received it"
        );
    }

    #[test]
    fn user_message_waits_for_tool_results() {
        let mut history = History::new();
        history.push(
            Message::assistant("", None, vec![read_file_call("call-1")]),
            Timestamp::from_millis(1),
        );
        let before = history.clone();

        let result: SessionResult<()> =
            history.push_user_during_turn("and also this", Timestamp::from_millis(2));

        assert!(
            matches!(result, Err(SessionError::PendingToolCall)),
            "a user message during a pending tool call must fail with PendingToolCall"
        );
        assert_eq!(
            history, before,
            "a refused user message must leave the history unchanged"
        );
    }

    #[test]
    fn user_message_accepted_after_the_result() {
        let mut history = History::new();
        history.push(
            Message::assistant("", None, vec![read_file_call("call-1")]),
            Timestamp::from_millis(1),
        );
        history.push(
            Message::tool_result("call-1", "read_file", "content", None),
            Timestamp::from_millis(2),
        );

        let result = history.push_user_during_turn("and also this", Timestamp::from_millis(3));

        assert!(
            result.is_ok(),
            "a user message once every tool call has its result must be accepted"
        );
        let last = history.messages().last();
        assert!(
            matches!(last, Some(Message::User { content, at, .. })
                if content == "and also this" && *at == Some(Timestamp::from_millis(3))),
            "the accepted user message must be appended after the result, with the instant of its addition"
        );
    }

    #[test]
    fn pending_calls_derive_from_messages() {
        let mut history = History::new();
        history.push(
            Message::assistant(
                "two reads",
                None,
                vec![read_file_call("call-1"), read_file_call("call-2")],
            ),
            Timestamp::from_millis(1),
        );
        history.push(
            Message::tool_result("call-1", "read_file", "content", None),
            Timestamp::from_millis(2),
        );

        assert_eq!(
            history.pending_tool_calls(),
            vec!["call-2"],
            "only the call without a result must be listed"
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");
        assert_eq!(
            back.pending_tool_calls(),
            vec!["call-2"],
            "after a round trip the pending calls must be the same"
        );
    }

    #[test]
    fn a_result_with_an_unknown_call_changes_nothing() {
        let mut history = History::new();
        history.push(
            Message::assistant("", None, vec![read_file_call("c1")]),
            Timestamp::from_millis(1),
        );
        let before = history.messages().len();

        history.push(
            Message::tool_result("c9", "read_file", "content", None),
            Timestamp::from_millis(2),
        );

        assert_eq!(
            history.messages().len(),
            before + 1,
            "a result for an unknown call must be appended like any other message"
        );
        assert_eq!(
            history.pending_tool_calls(),
            vec!["c1"],
            "the unknown result must not remove the pending call c1"
        );
    }

    // Scenario: un message écarté garde son raisonnement et reste neutre
    #[test]
    fn a_discarded_message_keeps_its_reasoning_and_stays_neutral() {
        let mut history = History::new();
        history.push(
            Message::assistant("", None, vec![read_file_call("call-1")]),
            Timestamp::from_millis(1),
        );
        history.push(
            Message::discarded(
                DiscardCause::Truncated,
                Some(Reasoning::new("model-x/replay", "a thought cut by the limit")),
            ),
            Timestamp::from_millis(2),
        );

        assert_eq!(
            history.pending_tool_calls(),
            vec!["call-1"],
            "a discarded message must neither create a pending call nor remove one"
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");
        assert_eq!(back, history, "the history must be identical after a round trip");
        assert_eq!(
            back.pending_tool_calls(),
            vec!["call-1"],
            "the call must still be pending after the round trip"
        );
        let last = back.messages().last();
        let Some(Message::Discarded {
            cause,
            reasoning: Some(reasoning),
            ..
        }) = last
        else {
            panic!("the discarded message must come back with its cause and its reasoning");
        };
        assert_eq!(
            cause,
            &DiscardCause::Truncated,
            "the round trip must keep the cause of the discarded message"
        );
        assert_eq!(
            reasoning.text(),
            "a thought cut by the limit",
            "the round trip must keep the reasoning of the discarded message"
        );
        assert_eq!(
            serde_json::to_string(&DiscardCause::Empty).expect("a cause serializes"),
            "\"empty\"",
            "the empty cause must serialize as empty"
        );
        assert_eq!(
            serde_json::to_string(&DiscardCause::Truncated).expect("a cause serializes"),
            "\"truncated\"",
            "the truncated cause must serialize as truncated"
        );
    }

    // Scenario: l'instant d'ajout est conservé
    #[test]
    fn the_addition_timestamp_is_kept() {
        let mut history = History::new();
        history.push(Message::user("question"), Timestamp::from_millis(10));
        history.push(
            Message::assistant("answer", None, Vec::new()),
            Timestamp::from_millis(20),
        );
        history.push(
            Message::tool_result("call-1", "read_file", "content", None),
            Timestamp::from_millis(30),
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");

        let instants: Vec<Option<Timestamp>> = back.messages().iter().map(Message::at).collect();
        assert_eq!(
            instants,
            vec![
                Some(Timestamp::from_millis(10)),
                Some(Timestamp::from_millis(20)),
                Some(Timestamp::from_millis(30)),
            ],
            "each message must carry the instant given to the adding api, in the order they were added"
        );
    }

    // Scenario: un historique sans horodatage se relit
    #[test]
    fn a_history_written_without_timestamps_reads_back() {
        let saved = r#"[{"role":"user","content":"question"},{"role":"assistant","content":"answer","reasoning":null,"tool_calls":[]}]"#;
        let history: History = serde_json::from_str(saved)
            .expect("a history written before timestamps must read under the current version");

        assert!(
            history.messages().iter().all(|message| message.at().is_none()),
            "no message of a history written before timestamps may carry an instant"
        );

        let json = serde_json::to_string(&history).expect("the reread history serializes");
        assert!(
            !json.contains("\"at\""),
            "no instant may be written where none was read, got {json}"
        );
    }

    #[test]
    fn truncated_output_keeps_the_original_size() {
        let mut history = History::new();
        history.push(
            Message::tool_result("call-1", "rhai_pad", "first 1000 characters...", Some(5000)),
            Timestamp::from_millis(1),
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");

        let [only] = back.messages() else {
            panic!("the history must hold the single tool result");
        };
        let Message::ToolResult {
            content,
            original_chars,
            ..
        } = only
        else {
            panic!("the message must be a tool result");
        };
        assert_eq!(
            content, "first 1000 characters...",
            "the content must be the truncated text"
        );
        assert_eq!(
            *original_chars,
            Some(5000),
            "the original size of 5000 characters must be kept"
        );
    }

    // Task #152-miryad-core (src/session/history.sdd): round trip with an outcome
    #[test]
    fn a_tool_result_round_trips_with_its_outcome() {
        let mut history = History::new();
        history.push(
            Message::tool_result("call-1", "rhai_pad", "the script failed", None)
                .with_outcome(ToolOutcome::new(120, Some("the script failed".to_owned()))),
            Timestamp::from_millis(1),
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");

        assert_eq!(back, history, "the history must be identical after a round trip");
        let [only] = back.messages() else {
            panic!("the history must hold the single tool result");
        };
        let Message::ToolResult {
            outcome: Some(outcome),
            ..
        } = only
        else {
            panic!("the tool result must come back with its outcome");
        };
        assert_eq!(
            outcome.duration_ms(),
            120,
            "the round trip must keep the duration of the call"
        );
        assert_eq!(
            outcome.error(),
            Some("the script failed"),
            "the round trip must keep the masked failure text"
        );
        assert!(
            json.contains("\"outcome\""),
            "an outcome must be written when it is present, got {json}"
        );
    }

    // Task #152-miryad-core (src/session/history.sdd): a successful call records no error, and none is written
    #[test]
    fn a_successful_outcome_writes_no_error() {
        let mut history = History::new();
        history.push(
            Message::tool_result("call-1", "rhai_pad", "5", None).with_outcome(ToolOutcome::new(30, None)),
            Timestamp::from_millis(1),
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");

        assert_eq!(back, history, "the history must be identical after a round trip");
        assert!(
            json.contains("\"duration_ms\":30"),
            "the duration must be written, got {json}"
        );
        assert!(
            !json.contains("\"error\""),
            "no error may be written for a successful call, got {json}"
        );
    }

    // Task #152-miryad-core (src/session/history.sdd): a history written before the outcome reads back, and writes
    // no outcome
    #[test]
    fn a_history_written_without_outcomes_reads_back() {
        let saved = r#"[{"role":"tool_result","call_id":"call-1","tool":"rhai_pad","content":"5","original_chars":null}]"#;
        let history: History = serde_json::from_str(saved)
            .expect("a history written before the outcome must read under the current version");

        let [only] = history.messages() else {
            panic!("the history must hold the single tool result");
        };
        let Message::ToolResult { outcome, .. } = only else {
            panic!("the message must be a tool result");
        };
        assert!(
            outcome.is_none(),
            "a tool result written before the outcome must read without one"
        );

        let json = serde_json::to_string(&history).expect("the reread history serializes");
        assert!(
            !json.contains("outcome"),
            "no outcome may be written where none was read, got {json}"
        );
    }

    // Scenario (src/session/image.sdd) : rien ne change sans image
    #[test]
    fn nothing_changes_without_images() {
        let saved = r#"[{"role":"user","content":"question"},{"role":"assistant","content":"answer","reasoning":null,"tool_calls":[]}]"#;
        let history: History = serde_json::from_str(saved)
            .expect("a history written before images must read under the current version");

        for message in history.messages() {
            if let Message::User { images, .. } = message {
                assert!(
                    images.is_empty(),
                    "a message read from a history written before images must carry no reference"
                );
            }
        }

        let rewritten = serde_json::to_string(&history).expect("the reread history serializes");
        assert_eq!(
            rewritten, saved,
            "a history written before images must be rewritten byte for byte identically"
        );
        assert!(
            !rewritten.contains("images"),
            "a message without image must carry no `images` field, got {rewritten}"
        );
    }

    // history.sdd (Must) : `user_with_images` construit la message et l'ajout à l'historique conserve les références
    #[test]
    fn a_user_message_keeps_the_images_it_carries() {
        let reference = ImageRef::new("img-1", ImageMediaType::Png, 2048);
        let mut history = History::new();
        history.push(
            Message::user_with_images("look at this capture", vec![reference.clone()]),
            Timestamp::from_millis(7),
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        assert!(
            json.contains("\"images\""),
            "the references must be written when present, got {json}"
        );
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");
        assert_eq!(back, history, "the history must be identical after a round trip");

        let [only] = back.messages() else {
            panic!("the history must hold its single message");
        };
        let Message::User { content, images, at } = only else {
            panic!("the message must be a user message");
        };
        assert_eq!(
            content, "look at this capture",
            "the text of the message must be kept as given"
        );
        assert_eq!(
            images,
            &vec![reference],
            "the references must come back unchanged from the round trip"
        );
        assert_eq!(
            *at,
            Some(Timestamp::from_millis(7)),
            "the addition must keep the instant it was given"
        );
    }

    // history.sdd (Must) : `images` vide par défaut, omis à l'écriture quand il est vide
    #[test]
    fn a_user_message_without_images_writes_no_images_field() {
        let mut history = History::new();
        history.push(Message::user("text only"), Timestamp::from_millis(1));

        let json = serde_json::to_string(&history).expect("a history serializes");
        assert!(
            !json.contains("images"),
            "a message without image must not write the `images` key, got {json}"
        );
        let Some(Message::User { images, .. }) = history.messages().first() else {
            panic!("the history must hold its single user message");
        };
        assert!(
            images.is_empty(),
            "a message built without images must carry none by default"
        );
    }

    // Scenario: la durée survit à la sauvegarde
    #[test]
    fn the_reasoning_duration_survives_the_save() {
        let mut history = History::new();
        history.push(
            Message::assistant(
                "answer",
                Some(Reasoning::new("m1", "penser longtemps").with_duration_ms(1200)),
                Vec::new(),
            ),
            Timestamp::from_millis(1),
        );
        history.push(
            Message::assistant("answer", Some(Reasoning::new("m1", "penser")), Vec::new()),
            Timestamp::from_millis(2),
        );

        let json = serde_json::to_string(&history).expect("a history serializes");
        let back: History = serde_json::from_str(&json).expect("a serialized history deserializes");
        assert_eq!(back, history, "the history must be identical after a round trip");

        let durations: Vec<Option<u64>> = back
            .messages()
            .iter()
            .map(|message| match message {
                Message::Assistant { reasoning, .. } => reasoning.as_ref().and_then(Reasoning::duration_ms),
                Message::System { .. }
                | Message::User { .. }
                | Message::ToolResult { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .collect();
        assert_eq!(
            durations,
            vec![Some(1200), None],
            "the first reasoning must keep its 1200 ms and the second must stay without duration"
        );
        assert!(
            json.contains("\"duration_ms\":1200"),
            "a measured duration must be written when it is present, got {json}"
        );
    }

    // Scenario: la durée survit à la sauvegarde — un état écrit avant ce champ se relit sans durée
    #[test]
    fn a_state_written_before_the_reasoning_duration_reads_back_without_one() {
        let saved = r#"[{"role":"assistant","content":"answer","reasoning":{"emitter":"m1","text":"penser"},"tool_calls":[]}]"#;
        let history: History = serde_json::from_str(saved)
            .expect("a history written before the duration must read under the current version");

        let [only] = history.messages() else {
            panic!("the history must hold the single assistant message");
        };
        let Message::Assistant {
            reasoning: Some(reasoning),
            ..
        } = only
        else {
            panic!("the assistant message must keep its reasoning");
        };
        assert_eq!(
            reasoning.duration_ms(),
            None,
            "a reasoning written before the duration must read without one"
        );

        let json = serde_json::to_string(&history).expect("the reread history serializes");
        assert!(
            !json.contains("duration_ms"),
            "no duration may be written where none was read, got {json}"
        );
    }
}
