//! Version of the session format and its compatibility rule at restore: minor revisions only add optional fields, and only
//! an incompatible major version refuses the restore (`agent-sessions/session#FR-10`).

use std::fmt;

use serde::{Deserialize, Serialize};

use super::{SessionError, SessionResult};

/// Version of the session format, as `major.minor`. Serializes as `{"major": n, "minor": n}`; unknown fields are ignored
/// when read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FormatVersion {
    major: u32,
    minor: u32,
}

impl FormatVersion {
    /// The format version this library reads and writes. The minor number moved from 1 to 2 in 0.5.0 because the
    /// messages of the history gained an optional timestamp (`agent-sessions/session#FR-19`): a state saved in 1.0 or
    /// 1.1 reads unchanged and its messages carry no instant; a 1.2 state marks the field in its version label without
    /// keeping an earlier version from reading it. Earlier minors: 1.1, the `Discarded` variant
    /// (`agent-sessions/session#FR-16`).
    pub const CURRENT: Self = Self { major: 1, minor: 2 };

    /// Builds a format version from its major and minor numbers.
    #[must_use]
    pub const fn new(major: u32, minor: u32) -> Self {
        Self { major, minor }
    }

    /// Returns the major number.
    #[must_use]
    pub const fn major(self) -> u32 {
        self.major
    }

    /// Returns the minor number.
    #[must_use]
    pub const fn minor(self) -> u32 {
        self.minor
    }

    /// Checks a saved version against [`FormatVersion::CURRENT`]. Any minor number is accepted when the major numbers
    /// are equal; a different major number is refused.
    ///
    /// # Errors
    ///
    /// Returns [`SessionError::IncompatibleFormat`], carrying both versions, when the major numbers differ.
    pub const fn check(self) -> SessionResult<()> {
        if self.major == Self::CURRENT.major {
            Ok(())
        } else {
            Err(SessionError::IncompatibleFormat {
                saved: self,
                current: Self::CURRENT,
            })
        }
    }
}

impl fmt::Display for FormatVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

#[cfg(test)]
mod tests {
    use super::FormatVersion;
    use crate::clock::Timestamp;
    use crate::session::{DiscardCause, History, Message, SessionError, SessionState};

    #[test]
    fn same_version_accepted() {
        assert_eq!(
            FormatVersion::CURRENT,
            FormatVersion::new(1, 2),
            "the current format version must be 1.2 since 0.5.0, the optional message timestamp being the minor's change"
        );
        assert!(
            FormatVersion::CURRENT.check().is_ok(),
            "a saved version equal to the current one must be accepted"
        );
    }

    // Tâche #3 : un état enregistré en 1.0 se relit sans changement sous la version courante.
    #[test]
    fn a_state_saved_in_1_0_reloads_under_the_current_version() {
        assert!(
            FormatVersion::new(1, 0).check().is_ok(),
            "an older minor with the same major must be accepted"
        );
        let saved = r#"[{"role":"user","content":"question"},{"role":"assistant","content":"answer","reasoning":null,"tool_calls":[]}]"#;
        let history: History =
            serde_json::from_str(saved).expect("a history saved in 1.0 must read under the current version");
        let messages = history.messages();
        assert_eq!(messages.len(), 2, "both messages of the 1.0 document must load");
        assert!(
            matches!(&messages[0], Message::User { content, at: None, .. } if content == "question"),
            "the user message must reload unchanged, carrying no instant"
        );
        assert!(
            matches!(&messages[1], Message::Assistant { content, reasoning: None, tool_calls, at: None }
                if content == "answer" && tool_calls.is_empty()),
            "the assistant message must reload unchanged, carrying no instant"
        );
    }

    // Tâche #3 : un état 1.1 portant un message écarté revient égal.
    #[test]
    fn a_state_in_1_1_with_a_discarded_message_round_trips() {
        let saved = r#"[{"role":"discarded","cause":"truncated","reasoning":{"emitter":"model-x","text":"a cut thought"}}]"#;
        let history: History = serde_json::from_str(saved)
            .expect("a 1.1 state holding a discarded message must read under the current version");
        assert!(
            matches!(history.messages(), [Message::Discarded { cause, reasoning: Some(reasoning), at: None }]
                if *cause == DiscardCause::Truncated
                    && reasoning.emitter() == "model-x"
                    && reasoning.text() == "a cut thought"),
            "the discarded message must come back equal with its cause and its reasoning, carrying no instant"
        );
        let json = serde_json::to_string(&history).expect("the state re-serializes");
        let back: History = serde_json::from_str(&json).expect("the re-serialized state reads back");
        assert_eq!(
            back, history,
            "the 1.1 state must be identical after a round trip"
        );
    }

    // Tâche #4 : un état 1.1 sans horodatage est accepté et ses messages restent sans instant.
    #[test]
    fn a_state_in_1_1_without_timestamps_is_accepted_and_keeps_no_instant() {
        let text = serde_json::json!({
            "id": "s-1",
            "agent": {"name": "main-agent", "fingerprint": "sha-1"},
            "format": {"major": 1, "minor": 1},
            "history": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer", "reasoning": null, "tool_calls": []},
            ],
        })
        .to_string();
        let state = SessionState::from_json(&text).expect("a format 1.1 state must be accepted under 1.2");
        assert!(
            state
                .history()
                .messages()
                .iter()
                .all(|message| message.at().is_none()),
            "the messages of a 1.1 state must carry no instant"
        );
    }

    // Tâche #4 : un état 1.2 horodaté fait l'aller-retour.
    #[test]
    fn a_state_in_1_2_with_timestamps_round_trips() {
        let text = serde_json::json!({
            "id": "s-1",
            "agent": {"name": "main-agent", "fingerprint": "sha-1"},
            "format": {"major": 1, "minor": 2},
            "history": [
                {"role": "user", "content": "question", "at": 10},
                {"role": "assistant", "content": "answer", "reasoning": null, "tool_calls": [], "at": 20},
            ],
        })
        .to_string();
        let state = SessionState::from_json(&text).expect("a format 1.2 state must load");
        let saved = state.to_json().expect("the state re-serializes");
        let back = SessionState::from_json(&saved).expect("the saved state reads back");
        assert_eq!(back, state, "the 1.2 state must be identical after a round trip");
        let instants: Vec<Option<Timestamp>> = back.history().messages().iter().map(Message::at).collect();
        assert_eq!(
            instants,
            vec![Some(Timestamp::from_millis(10)), Some(Timestamp::from_millis(20)),],
            "the round trip must keep the instant of each message"
        );
    }

    #[test]
    fn newer_minor_accepted() {
        let saved = FormatVersion::new(1, 7);
        assert!(
            saved.check().is_ok(),
            "a saved minor newer than the current one, with the same major, must be accepted"
        );
    }

    #[test]
    fn different_major_refused() {
        for saved in [FormatVersion::new(2, 0), FormatVersion::new(0, 9)] {
            let Err(SessionError::IncompatibleFormat {
                saved: reported,
                current,
            }) = saved.check()
            else {
                panic!(
                    "a saved major {} differing from the current one must be refused",
                    saved.major()
                );
            };
            assert_eq!(reported, saved, "the refusal must name the saved version {saved}");
            assert_eq!(
                current,
                FormatVersion::CURRENT,
                "the refusal must name the current version"
            );
        }
    }

    #[test]
    fn serializes_as_a_major_minor_object() {
        let json = serde_json::to_string(&FormatVersion::new(1, 7)).expect("a format version serializes");
        assert_eq!(
            json, r#"{"major":1,"minor":7}"#,
            "the format version must serialize as a major and minor object"
        );
    }

    #[test]
    fn unknown_field_ignored_when_read() {
        let version: FormatVersion = serde_json::from_str(r#"{"major":1,"minor":9,"extra":true}"#)
            .expect("an object with an unknown field must still be read");
        assert_eq!(
            version,
            FormatVersion::new(1, 9),
            "the unknown field must be ignored and the version read as 1.9"
        );
    }
}
