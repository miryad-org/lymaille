//! Masking of the secrets held by the library, in any text or JSON value destined for events
//! (`agent-sessions/session#FR-8`, `agent-sessions#CON-3`).

use std::cmp::Reverse;
use std::fmt;

use serde_json::Value;

use super::{SessionError, SessionResult};

/// Text that replaces every occurrence of a secret.
const MASK: &str = "*redacted secret*";

/// Shortest secret, in characters, that may be declared: a shorter one would mask too much of the text.
const MIN_SECRET_CHARS: usize = 6;

/// Set of secrets to mask. Only the secrets declared with [`Redactor::add_secret`] are masked: nothing is guessed.
///
/// It is `Clone` to share one masker between the consumers of a mount; what is forbidden is cloning into the
/// persisted state, never [`Clone`] itself (`../session/redact.sdd`, `agent-sessions#CON-3`).
#[derive(Default, Clone)]
#[non_exhaustive]
pub struct Redactor {
    /// Declared secrets, kept longest first so that a longer secret is masked before a shorter one it contains.
    secrets: Vec<String>,
}

impl Redactor {
    /// Builds a redactor that masks nothing yet.
    #[must_use]
    pub const fn new() -> Self {
        Self { secrets: Vec::new() }
    }

    /// Declares a secret to mask. An empty text is ignored; a non-empty text shorter than six characters is refused.
    ///
    /// # Errors
    ///
    /// [`SessionError::SecretTooShort`] when the secret is non-empty and has fewer than six characters, checked first.
    /// [`SessionError::SecretInPlaceholder`] when the secret is contained in the text that replaces a masked secret: it would
    /// be masked again inside the replacement. The secret is not retained in either case.
    pub fn add_secret<S: Into<String>>(&mut self, secret: S) -> SessionResult<()> {
        let secret = secret.into();
        if secret.is_empty() {
            return Ok(());
        }
        if secret.chars().count() < MIN_SECRET_CHARS {
            return Err(SessionError::SecretTooShort);
        }
        if MASK.contains(secret.as_str()) {
            return Err(SessionError::SecretInPlaceholder);
        }
        self.secrets.push(secret);
        self.secrets.sort_by_key(|known| Reverse(known.len()));
        Ok(())
    }

    /// Returns `text` where every occurrence of a declared secret is replaced by `*redacted secret*`.
    ///
    /// At each position the longest secret that starts there is masked, so a secret that contains a shorter one
    /// leaves no remainder of it.
    #[must_use]
    pub fn redact(&self, text: &str) -> String {
        let mut redacted = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(first) = rest.chars().next() {
            if let Some(secret) = self
                .secrets
                .iter()
                .find(|secret| rest.starts_with(secret.as_str()))
            {
                redacted.push_str(MASK);
                rest = rest.get(secret.len()..).unwrap_or_default();
            } else {
                redacted.push(first);
                rest = rest.get(first.len_utf8()..).unwrap_or_default();
            }
        }
        redacted
    }

    /// Returns the byte offset, on a character boundary, of the start of the longest suffix of `text` that is a
    /// strict prefix of a declared secret, or the length of `text` when there is none. The turn loop holds back the
    /// text from that offset, so that a secret cut between two fragments is masked.
    pub(crate) fn pending_secret_start(&self, text: &str) -> usize {
        text.char_indices()
            .map(|(offset, _)| offset)
            .find(|&offset| {
                text.get(offset..).is_some_and(|suffix| {
                    self.secrets
                        .iter()
                        .any(|secret| suffix.len() < secret.len() && secret.starts_with(suffix))
                })
            })
            .unwrap_or(text.len())
    }

    /// Returns the byte ranges `[begin, end)` of the occurrences of declared secrets that [`Redactor::redact`]
    /// masks in `text`, in masking order: the scan goes left to right, masks the longest secret that starts at
    /// each position, and never overlaps. The turn loop retreats its cut to the beginning of an occurrence it
    /// would otherwise fall inside (`../runtime/turn.sdd`).
    pub(crate) fn occurrences(&self, text: &str) -> Vec<(usize, usize)> {
        let mut ranges = Vec::new();
        let mut rest = text;
        let mut begin = 0usize;
        while let Some(first) = rest.chars().next() {
            if let Some(secret) = self
                .secrets
                .iter()
                .find(|secret| rest.starts_with(secret.as_str()))
            {
                let end = begin.saturating_add(secret.len());
                ranges.push((begin, end));
                rest = rest.get(secret.len()..).unwrap_or_default();
                begin = end;
            } else {
                let end = begin.saturating_add(first.len_utf8());
                rest = rest.get(first.len_utf8()..).unwrap_or_default();
                begin = end;
            }
        }
        ranges
    }

    /// Returns `value` where every string, object value and object key is masked as [`Redactor::redact`] does.
    /// Numbers, booleans and nulls are returned unchanged.
    #[must_use]
    pub fn redact_json(&self, value: &Value) -> Value {
        match value {
            Value::String(text) => Value::String(self.redact(text)),
            Value::Array(items) => Value::Array(items.iter().map(|item| self.redact_json(item)).collect()),
            Value::Object(fields) => Value::Object(
                fields
                    .iter()
                    .map(|(key, item)| (self.redact(key), self.redact_json(item)))
                    .collect(),
            ),
            Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
        }
    }
}

impl fmt::Debug for Redactor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Redactor")
            .field("secret_count", &self.secrets.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::Redactor;
    use crate::session::SessionError;

    #[test]
    fn a_secret_is_masked_everywhere() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        assert_eq!(
            redactor.redact("Bearer tok-123 and tok-123"),
            "Bearer *redacted secret* and *redacted secret*",
            "every occurrence of the secret must be masked"
        );
    }

    #[test]
    fn longest_secret_first() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("abcdef")
            .expect("a six-character secret is accepted");
        redactor
            .add_secret("abcdefgh")
            .expect("an eight-character secret is accepted");
        assert_eq!(
            redactor.redact("xabcdefghx"),
            "x*redacted secret*x",
            "the longer secret must be masked whole, leaving no remainder of it"
        );
    }

    #[test]
    fn a_clone_masks_like_the_original() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        let clone = redactor.clone();
        assert_eq!(
            clone.redact("Bearer tok-123 and tok-123"),
            "Bearer *redacted secret* and *redacted secret*",
            "a clone must mask exactly like the original it was taken from"
        );
    }

    #[test]
    fn secrets_added_after_a_clone_do_not_propagate() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("first-one")
            .expect("a nine-character secret is accepted");
        let earlier = redactor.clone();
        redactor
            .add_secret("second-one")
            .expect("a ten-character secret is accepted");
        assert_eq!(
            earlier.redact("second-one"),
            "second-one",
            "a secret added to the original after a clone was taken must not reach that clone"
        );
        let later = redactor.clone();
        assert_eq!(
            later.redact("first-one and second-one"),
            "*redacted secret* and *redacted secret*",
            "a clone taken after a later addition must mask both secrets"
        );
        let mut from_clone = redactor.clone();
        from_clone
            .add_secret("third-one")
            .expect("a nine-character secret is accepted");
        assert_eq!(
            redactor.redact("third-one"),
            "third-one",
            "a secret added to a clone must not reach the original"
        );
        assert_eq!(
            earlier.redact("third-one"),
            "third-one",
            "a secret added to a later clone must not reach an earlier clone"
        );
    }

    #[test]
    fn short_secret_refused() {
        let mut redactor = Redactor::new();
        let refused = redactor.add_secret("abc");
        assert!(
            matches!(refused, Err(SessionError::SecretTooShort)),
            "a secret of three characters must be refused with SecretTooShort, got {refused:?}"
        );
        assert_eq!(
            redactor.redact("abc"),
            "abc",
            "a refused secret must not be retained, so nothing is masked"
        );
    }

    #[test]
    fn secret_of_six_characters_accepted() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("s3cr3t")
            .expect("a secret of six characters is accepted");
        assert_eq!(
            redactor.redact("s3cr3t"),
            "*redacted secret*",
            "an accepted six-character secret must be masked"
        );
    }

    #[test]
    fn length_counted_in_characters() {
        let mut redactor = Redactor::new();
        let five = redactor.add_secret("\u{e9}".repeat(5));
        assert!(
            matches!(five, Err(SessionError::SecretTooShort)),
            "five `\u{e9}` are five characters, so they are refused, got {five:?}"
        );
        redactor
            .add_secret("\u{e9}".repeat(6))
            .expect("six `\u{e9}` are six characters, so they are accepted");
    }

    #[test]
    fn json_strings_and_keys() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("s3cr3t")
            .expect("a six-character secret is accepted");
        let value = json!({"s3cr3t": ["a s3cr3t b", 1]});
        assert_eq!(
            redactor.redact_json(&value),
            json!({"*redacted secret*": ["a *redacted secret* b", 1]}),
            "the secret must be masked in object keys and in string values, and numbers stay as they are"
        );
    }

    #[test]
    fn debug_hides_the_secrets() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("s3cr3t")
            .expect("a six-character secret is accepted");
        let text = format!("{redactor:?}");
        assert!(
            !text.contains("s3cr3t"),
            "the Debug text of a redactor must not show a secret, got {text}"
        );
    }

    #[test]
    fn empty_secret_ignored() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("")
            .expect("an empty secret is ignored, not refused");
        assert_eq!(
            redactor.redact("hello"),
            "hello",
            "an empty secret must not mask anything"
        );
    }

    #[test]
    fn masking_is_idempotent() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        let once = redactor.redact("a tok-123 b");
        assert_eq!(
            redactor.redact(&once),
            once,
            "masking a masked text must change nothing"
        );
    }

    #[test]
    fn substitution_is_readable_and_masking_idempotent() {
        // Scenario: la substitution est lisible et le masquage idempotent
        let mut redactor = Redactor::new();
        redactor
            .add_secret("s3cr3t-value")
            .expect("a twelve-character secret is accepted");
        let once = redactor.redact("key=s3cr3t-value;");
        assert_eq!(
            once, "key=*redacted secret*;",
            "the secret is replaced by the readable substitution"
        );
        assert_eq!(
            redactor.redact(&once),
            once,
            "the substitution is never masked again"
        );
        assert_eq!(
            redactor.redact(&redactor.redact(&once)),
            once,
            "masking any number of times gives the same result"
        );
        let value = json!({"s3cr3t-value": ["a s3cr3t-value b", 1]});
        let once_json = redactor.redact_json(&value);
        assert_eq!(
            once_json,
            json!({"*redacted secret*": ["a *redacted secret* b", 1]}),
            "the JSON is masked with the substitution"
        );
        assert_eq!(
            redactor.redact_json(&once_json),
            once_json,
            "masking a masked JSON value changes nothing"
        );
    }

    #[test]
    fn secret_contained_in_the_substitution_is_refused() {
        // Scenario: un secret contenu dans la substitution est refusé
        let mut redactor = Redactor::new();
        for candidate in ["secret", "redacted", "d secret", "*redacted secret*"] {
            let refused = redactor.add_secret(candidate);
            assert!(
                matches!(refused, Err(SessionError::SecretInPlaceholder)),
                "`{candidate}` is contained in the substitution, so it must be refused with SecretInPlaceholder, got {refused:?}"
            );
            let message = refused.map_or_else(|error| error.to_string(), |()| String::new());
            assert!(
                !message.contains(candidate),
                "the message must not contain the refused string, got {message}"
            );
        }
        assert_eq!(
            redactor.pending_secret_start("abcdef"),
            6,
            "nothing was retained, so no suffix is held"
        );
        assert_eq!(
            redactor.redact("a secret redacted"),
            "a secret redacted",
            "a refused string masks nothing"
        );
    }

    #[test]
    fn checks_run_in_order_empty_then_too_short_then_placeholder() {
        let mut redactor = Redactor::new();
        redactor.add_secret("").expect("an empty secret is ignored");
        let short = redactor.add_secret("d sec");
        assert!(
            matches!(short, Err(SessionError::SecretTooShort)),
            "`d sec` is both short and in the substitution: the length check comes first, got {short:?}"
        );
        let inside = redactor.add_secret("d secret");
        assert!(
            matches!(inside, Err(SessionError::SecretInPlaceholder)),
            "`d secret` has eight characters and is in the substitution, got {inside:?}"
        );
        redactor
            .add_secret("secrets")
            .expect("`secrets` is not contained in the substitution");
    }

    #[test]
    fn text_without_secret_is_unchanged() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("tok-123")
            .expect("a seven-character secret is accepted");
        assert_eq!(
            redactor.redact("nothing to hide here"),
            "nothing to hide here",
            "a text without a secret must come back unchanged"
        );
    }

    #[test]
    fn only_a_secret_start_is_reported() {
        // Scenario: seul un début de secret est signalé
        let mut redactor = Redactor::new();
        redactor
            .add_secret("abcdef")
            .expect("six characters are accepted");
        assert_eq!(
            redactor.pending_secret_start("xx abc"),
            3,
            "`abc` is a strict prefix of the secret: the pending start is byte 3"
        );
        assert_eq!(
            redactor.pending_secret_start("xx abd"),
            6,
            "`abd` is not a prefix of the secret: no suffix is held, the whole text is the length"
        );
        assert_eq!(
            redactor.pending_secret_start("abcdef"),
            6,
            "a complete occurrence is not a pending start: it is masked when emitted"
        );
        assert_eq!(
            redactor.pending_secret_start(""),
            0,
            "an empty text holds nothing, at byte 0"
        );
        assert_eq!(
            redactor.pending_secret_start("abc"),
            0,
            "a text that is itself a strict prefix holds from byte 0"
        );
    }

    #[test]
    fn pending_secret_start_without_secret_reports_the_whole_text() {
        let redactor = Redactor::new();
        assert_eq!(
            redactor.pending_secret_start("anything goes"),
            13,
            "no secret is declared, so no suffix is held"
        );
    }

    #[test]
    fn pending_secret_start_reports_bytes_on_character_boundaries() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("\u{e9}".repeat(6))
            .expect("six characters are accepted");
        assert_eq!(
            redactor.pending_secret_start("\u{e9}a\u{e9}"),
            3,
            "the `\u{e9}` at the end starts at byte 3 of `\u{e9}a\u{e9}`, not at the character index 2"
        );
        assert_eq!(
            redactor.pending_secret_start("a \u{e9}\u{e9}"),
            2,
            "the longest strict-prefix suffix of `a \u{e9}\u{e9}` is `\u{e9}\u{e9}`, from byte 2"
        );
    }

    #[test]
    fn pending_secret_start_keeps_the_longest_suffix() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("aXbcdef")
            .expect("seven characters are accepted");
        redactor
            .add_secret("Ybcdefg")
            .expect("seven characters are accepted");
        assert_eq!(
            redactor.pending_secret_start("aXYbcdef"),
            2,
            "the suffix `Ybcdef` (byte 2) is the longest strict prefix, longer than `bcdef` at byte 3"
        );
    }

    #[test]
    fn occurrences_follow_the_masking_scan() {
        // Scenario: les occurrences suivent le balayage du masquage
        let mut redactor = Redactor::new();
        redactor
            .add_secret("zabcdef")
            .expect("seven characters are accepted");
        redactor
            .add_secret("abcdef")
            .expect("six characters are accepted");
        assert_eq!(
            redactor.occurrences("zzabcdef abcdef"),
            [(1, 8), (9, 15)],
            "the longest secret is masked first and the shorter occurrence it overlaps is not returned, in masking order"
        );
    }
}
