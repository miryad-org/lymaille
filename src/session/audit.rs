//! Audit records of an executed script and of an MCP call: complete script text, result truncated to the rendering cap
//! with its original size, duration, error, then role, function, arguments, status and duration of the call. Every
//! field is masked of the secrets first (`agent-sessions/session#FR-8`, `agent-sessions#CON-3`,
//! `agent-sessions/session#AC-4`).

use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::Redactor;
use crate::scratchpad::{ScriptErrorClass, ScriptPosition};

/// Inputs of a script record, grouped so that [`ScriptRecord::new`] keeps a short signature.
///
/// Build it with [`ScriptInput::new`] and, when the script raised an error, [`ScriptInput::with_error`], optionally
/// with [`ScriptInput::with_error_class`] and [`ScriptInput::with_error_position`]. When the script ran inside an
/// inspection, mark it with [`ScriptInput::with_inspection`].
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ScriptInput<'input> {
    /// Name of the agent that ran the script.
    agent: &'input str,
    /// Complete script text.
    script: &'input str,
    /// Result of the script, before masking and truncation.
    result: &'input str,
    /// Duration of the script.
    duration: Duration,
    /// Error raised by the script, when there was one.
    error: Option<&'input str>,
    /// Class of the error, structural data that never goes through the redactor.
    error_class: Option<ScriptErrorClass>,
    /// Position of the error, structural data that never goes through the redactor.
    error_position: Option<ScriptPosition>,
    /// Whether the script ran inside an inspection, marked on the record.
    inspection: bool,
}

impl<'input> ScriptInput<'input> {
    /// Inputs of a script run that raised no error.
    #[must_use]
    pub const fn new(
        agent: &'input str,
        script: &'input str,
        result: &'input str,
        duration: Duration,
    ) -> Self {
        Self {
            agent,
            script,
            result,
            duration,
            error: None,
            error_class: None,
            error_position: None,
            inspection: false,
        }
    }

    /// Sets the error raised by the script.
    #[must_use]
    pub const fn with_error(mut self, error: &'input str) -> Self {
        self.error = Some(error);
        self
    }

    /// Sets the class of the error, independently of [`ScriptInput::with_error`].
    #[must_use]
    pub const fn with_error_class(mut self, class: ScriptErrorClass) -> Self {
        self.error_class = Some(class);
        self
    }

    /// Sets the position of the error, independently of [`ScriptInput::with_error`].
    #[must_use]
    pub const fn with_error_position(mut self, position: ScriptPosition) -> Self {
        self.error_position = Some(position);
        self
    }

    /// Marks the script as run inside an inspection, so the record carries the mark.
    #[must_use]
    pub const fn with_inspection(mut self) -> Self {
        self.inspection = true;
        self
    }
}

/// Audit record of one executed script. Every text is masked; the result is also truncated to the rendering cap. The
/// error's class and position ride along as structural data, never masked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ScriptRecord {
    /// Name of the agent that ran the script.
    pub agent: String,
    /// Complete script text, masked and never truncated.
    pub script: String,
    /// Result, masked then truncated to the rendering cap in characters.
    pub result: String,
    /// Number of characters of the masked result before truncation.
    pub original_len: usize,
    /// Whether the result lost characters to the cap.
    pub truncated: bool,
    /// Duration of the script in milliseconds.
    pub duration_ms: u64,
    /// Error raised by the script, masked, when there was one.
    pub error: Option<String>,
    /// Class of the error, structural data that never goes through the redactor. Absent for a successful script.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_class: Option<ScriptErrorClass>,
    /// Position of the error, structural data that never goes through the redactor. Absent when Rhai gives no position.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_position: Option<ScriptPosition>,
    /// Whether the script ran inside an inspection: false by default, omitted from the written form when it is false.
    #[serde(default, skip_serializing_if = "is_false")]
    pub inspection: bool,
}

impl ScriptRecord {
    /// Builds the record of a script run, masking every field and truncating the result to `render_cap` characters.
    #[must_use]
    pub fn new(redactor: &Redactor, render_cap: usize, input: ScriptInput<'_>) -> Self {
        // Masking comes first, so that a secret cut by the cap leaves no fragment behind.
        let masked_result = redactor.redact(input.result);
        let original_len = masked_result.chars().count();
        Self {
            agent: input.agent.to_owned(),
            script: redactor.redact(input.script),
            result: masked_result.chars().take(render_cap).collect(),
            original_len,
            truncated: original_len > render_cap,
            duration_ms: duration_millis(input.duration),
            error: input.error.map(|text| redactor.redact(text)),
            // The class and the position are structural data, taken straight from the input, never from the script
            // nor from the error text, so they never pass through the redactor.
            error_class: input.error_class,
            error_position: input.error_position,
            inspection: input.inspection,
        }
    }

    /// Class of the error, when the input carried one.
    #[must_use]
    pub const fn error_class(&self) -> Option<ScriptErrorClass> {
        self.error_class
    }

    /// Position of the error, when the input carried one.
    #[must_use]
    pub const fn error_position(&self) -> Option<ScriptPosition> {
        self.error_position
    }
}

/// The `skip_serializing_if` predicate of the inspection mark: false is not written, so a record written before the
/// mark keeps the same text and reads back as a plain record.
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if hands the field over by reference, and cannot take it by value"
)]
const fn is_false(flag: &bool) -> bool {
    !*flag
}

/// Inputs of an MCP call record, grouped so that [`McpRecord::new`] keeps a short signature.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct McpInput<'input> {
    /// Role of the MCP server in the session.
    role: &'input str,
    /// Name of the called MCP function.
    function: &'input str,
    /// Arguments of the call.
    arguments: &'input Value,
    /// Status of the call.
    status: &'input str,
    /// Duration of the call.
    duration: Duration,
}

impl<'input> McpInput<'input> {
    /// Inputs of an MCP call: role, function, arguments, status and duration.
    #[must_use]
    pub const fn new(
        role: &'input str,
        function: &'input str,
        arguments: &'input Value,
        status: &'input str,
        duration: Duration,
    ) -> Self {
        Self {
            role,
            function,
            arguments,
            status,
            duration,
        }
    }
}

/// Audit record of one MCP call. Role, function, arguments and status are masked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct McpRecord {
    /// Role of the MCP server in the session.
    pub role: String,
    /// Name of the called MCP function.
    pub function: String,
    /// Arguments of the call, masked in every string and key.
    pub arguments: Value,
    /// Status of the call, masked.
    pub status: String,
    /// Duration of the call in milliseconds.
    pub duration_ms: u64,
}

impl McpRecord {
    /// Builds the record of an MCP call, masking its texts and arguments.
    #[must_use]
    pub fn new(redactor: &Redactor, input: McpInput<'_>) -> Self {
        Self {
            role: redactor.redact(input.role),
            function: redactor.redact(input.function),
            arguments: redactor.redact_json(input.arguments),
            status: redactor.redact(input.status),
            duration_ms: duration_millis(input.duration),
        }
    }
}

/// Whole milliseconds of `duration`, saturating at the maximum of `u64`.
fn duration_millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::{McpInput, McpRecord, ScriptInput, ScriptRecord};
    use crate::scratchpad::{ScriptErrorClass, ScriptPosition};
    use crate::session::Redactor;

    fn script_record(
        redactor: &Redactor,
        cap: usize,
        script: &str,
        result: &str,
        error: Option<&str>,
    ) -> ScriptRecord {
        let input = ScriptInput::new("agent-a", script, result, Duration::from_millis(12));
        let input = error.map_or(input, |text| input.with_error(text));
        ScriptRecord::new(redactor, cap, input)
    }

    #[test]
    fn result_truncated_at_cap_with_original_size() {
        let redactor = Redactor::new();
        let result = "r".repeat(50);
        let record = script_record(&redactor, 20, "print(1)", &result, None);
        assert_eq!(
            record.result.chars().count(),
            20,
            "a result of 50 characters with a cap of 20 must be cut to 20 characters"
        );
        assert_eq!(
            record.original_len, 50,
            "original_len must keep the size of the result before truncation"
        );
        assert!(
            record.truncated,
            "a result that lost characters must be flagged as truncated"
        );
    }

    #[test]
    fn result_under_the_cap_is_untouched() {
        let redactor = Redactor::new();
        let record = script_record(&redactor, 20, "print(1)", "0123456789", None);
        assert!(
            !record.truncated,
            "a result under the cap must not be flagged as truncated"
        );
        assert_eq!(
            record.result, "0123456789",
            "a result under the cap must come back unchanged"
        );
        assert_eq!(
            record.original_len, 10,
            "original_len must be the size of the result even when nothing was cut"
        );
        assert_eq!(
            record.duration_ms, 12,
            "the duration must be recorded in whole milliseconds"
        );
    }

    #[test]
    fn script_and_result_never_leak_a_secret() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        let record = script_record(
            &redactor,
            100,
            "call(\"tok-123\")",
            "answer tok-123",
            Some("failed with tok-123"),
        );
        assert!(
            !record.script.contains("tok-123"),
            "the script text must be masked, got {}",
            record.script
        );
        assert!(
            !record.result.contains("tok-123"),
            "the result must be masked, got {}",
            record.result
        );
        assert!(
            !record.error.unwrap_or_default().contains("tok-123"),
            "the error must be masked"
        );
    }

    #[test]
    fn truncation_does_not_split_a_multi_byte_character() {
        let redactor = Redactor::new();
        let result = "\u{e9}".repeat(20);
        let record = script_record(&redactor, 7, "print(1)", &result, None);
        assert_eq!(
            record.result,
            "\u{e9}".repeat(7),
            "truncation must count characters, never cut inside a multi-byte character"
        );
    }

    #[test]
    fn mcp_arguments_are_masked() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        let arguments = json!({"auth": "tok-123"});
        let input = McpInput::new("monitoring", "query", &arguments, "ok", Duration::from_millis(3));
        let record = McpRecord::new(&redactor, input);
        assert_eq!(
            record.arguments,
            json!({"auth": "*redacted secret*"}),
            "the secret must be masked in the arguments of an MCP call"
        );
    }

    #[test]
    fn redaction_happens_before_truncation() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        let record = script_record(&redactor, 8, "print(1)", "ab tok-123", None);
        assert_eq!(
            record.result, "ab *reda",
            "the secret must be masked before the cap cuts the text, so no fragment of it survives"
        );
        assert_eq!(record.original_len, 20, "original_len counts the masked result");
        assert!(
            record.truncated,
            "the masked result of twenty characters is cut to eight"
        );
    }

    #[test]
    fn zero_cap_truncates_the_whole_result_and_script_is_never_cut() {
        let redactor = Redactor::new();
        let script = "a long script that stays whole";
        let record = script_record(&redactor, 0, script, "some result", None);
        assert_eq!(record.result, "", "a cap of zero must truncate the whole result");
        assert!(
            record.truncated,
            "a result cut to nothing must be flagged as truncated"
        );
        assert_eq!(record.script, script, "the script text must never be truncated");
    }

    #[test]
    fn records_serialize_without_secret_fields() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        let record = script_record(&redactor, 100, "s", "tok-123", None);
        let json = serde_json::to_string(&record).expect("a script record serializes");
        assert!(
            !json.contains("tok-123"),
            "the serialized record must not carry a secret, got {json}"
        );
        let back: ScriptRecord = serde_json::from_str(&json).expect("a script record deserializes");
        assert_eq!(back, record, "the record must deserialize to the same value");
    }

    // Scenario: la classe et la position de l'erreur sont portées
    #[test]
    fn error_class_and_position_are_carried() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        let position = ScriptPosition::new(3, 5).expect("a one-based position is built");
        let input = ScriptInput::new("agent-a", "print(1)", "", Duration::from_millis(12))
            .with_error("failed with tok-123")
            .with_error_class(ScriptErrorClass::NotFound)
            .with_error_position(position);
        let record = ScriptRecord::new(&redactor, 100, input);
        assert_eq!(
            record.error_class(),
            Some(ScriptErrorClass::NotFound),
            "the record must carry the class given to the input"
        );
        let carried = record
            .error_position()
            .expect("the record must carry the position given to the input");
        assert_eq!(carried.line(), 3, "the position must read back at line 3");
        assert_eq!(carried.column(), 5, "the position must read back at column 5");
        assert!(
            !record.error.unwrap_or_default().contains("tok-123"),
            "the error text must stay masked next to its class and position"
        );
    }

    // Scenario: un script réussi ne porte ni classe ni position
    #[test]
    fn successful_script_carries_no_class_and_no_position() {
        let redactor = Redactor::new();
        let record = script_record(&redactor, 20, "print(1)", "0123456789", None);
        assert_eq!(
            record.error_class(),
            None,
            "a successful script must not carry an error class"
        );
        assert_eq!(
            record.error_position(),
            None,
            "a successful script must not carry an error position"
        );
        let json = serde_json::to_string(&record).expect("a script record serializes");
        assert!(
            !json.contains("error_class") && !json.contains("error_position"),
            "absent class and position must not be written, got {json}"
        );
    }

    // Scenario: un enregistrement écrit avant ce changement se relit
    #[test]
    fn record_written_before_class_and_position_reads_back() {
        let legacy = r#"{"agent":"agent-a","script":"print(1)","result":"","original_len":0,"truncated":false,"duration_ms":12,"error":null}"#;
        let back: ScriptRecord =
            serde_json::from_str(legacy).expect("a record written before the change reads back");
        assert_eq!(
            back.error_class(),
            None,
            "a record without the field must read the class as None"
        );
        assert_eq!(
            back.error_position(),
            None,
            "a record without the field must read the position as None"
        );
    }

    // Scenario: l'inspection se voit (audit.sdd 0.10.0): a record built without the mark is not an inspection, the
    // mark is false by default and omitted from the written form when it is false.
    #[test]
    fn a_plain_record_is_not_marked_inspection_and_omits_the_mark() {
        let redactor = Redactor::new();
        let record = script_record(&redactor, 20, "print(1)", "0123456789", None);
        assert!(
            !record.inspection,
            "a record built without the mark must not be an inspection"
        );
        let json = serde_json::to_string(&record).expect("a script record serializes");
        assert!(
            !json.contains("inspection"),
            "the false mark must be omitted from the written form, got {json}"
        );
        let back: ScriptRecord = serde_json::from_str(&json).expect("the record reads back");
        assert_eq!(back, record, "the record must round-trip through JSON");
    }

    // Scenario: l'inspection se voit (audit.sdd 0.10.0): a record marked as an inspection carries the mark, and it
    // is written when it is true.
    #[test]
    fn a_marked_record_carries_the_inspection_mark() {
        let redactor = Redactor::new();
        let input = ScriptInput::new("agent-a", "print(1)", "2", Duration::from_millis(3)).with_inspection();
        let record = ScriptRecord::new(&redactor, 20, input);
        assert!(
            record.inspection,
            "a record built with the mark must be an inspection"
        );
        let json = serde_json::to_string(&record).expect("a script record serializes");
        assert!(
            json.contains("\"inspection\":true"),
            "the mark must be written when it is true, got {json}"
        );
        let back: ScriptRecord = serde_json::from_str(&json).expect("the record reads back");
        assert_eq!(back, record, "the record must round-trip through JSON");
    }

    // Scenario: l'inspection se voit (audit.sdd 0.10.0): a record written before the mark still reads: without the
    // field, the mark reads as false.
    #[test]
    fn a_record_written_without_the_mark_reads_back_as_plain() {
        let legacy = r#"{"agent":"agent-a","script":"print(1)","result":"","original_len":0,"truncated":false,"duration_ms":12,"error":null}"#;
        let back: ScriptRecord =
            serde_json::from_str(legacy).expect("a record written before the mark reads back");
        assert!(
            !back.inspection,
            "a record without the field must read the mark as false"
        );
    }
}
