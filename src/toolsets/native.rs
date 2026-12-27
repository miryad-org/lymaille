//! Native tools of the toolsets domain: the `skill` tool, which reads the skills without Rhai, and the `session_context()`
//! function, which the Rhai code of a session reads as a copy (`agent-sessions/toolsets#FR-17`, `FR-18`, `AC-10`, `AC-11`).
//! See `src/toolsets/native.sdd`.

use std::collections::BTreeMap;
#[cfg(feature = "embedder")]
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::sync::Arc;

use rhai::serde::to_dynamic;
use rhai::{Dynamic, Engine as RhaiEngine, EvalAltResult, FuncRegistration, Module, Shared};
use serde::Serialize;
use serde_json::{Value, json};

use super::{ResolvedContext, SessionMeta, Skill, ToolsetsError, ToolsetsResult, render_skill};
#[cfg(feature = "embedder")]
use crate::modules::{ModulesError, SemanticIndex};
use crate::scratchpad::{ScratchpadLimits, ScratchpadResult, limits_notice, truncate_middle};
use crate::session::{CancelHandle, EventKind, NativeTool, Redactor};

/// Name of the built-in skill that teaches the `rhai_pad` tool: the one reserved skill name, refused by toolsets and by
/// assembly (`agent-sessions/toolsets#FR-18`, `miryad-org/lymaille#24`). It is the name [`builtin_rhai_pad_skill`] gives, from this
/// single constant, so that the two cannot diverge.
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt rewrites pub(in crate) into pub(crate), which this lint refuses: both are the crate visibility that unreachable_pub requires"
)]
pub(crate) const RESERVED_SKILL_NAME: &str = "rhai-pad";

/// Description of the built-in skill, as the model sees it in the list of skills.
const BUILTIN_DESCRIPTION: &str = "Run a Rhai script in this session's scratchpad, and discover its functions, modules, toolsets, skills and limits.";

/// Text of the built-in skill before the examples, in English since it speaks to the model. Each claim is checked by a test
/// that runs it in the scratchpad (`built_in_claims_hold_in_the_scratchpad`, `built_in_rhai_digest_and_final_value_claims_hold`).
const BUILTIN_BODY: &str = "Use `rhai_pad` to run one Rhai script in this session's scratchpad.

How a call works:
- The result is the value of the last statement. Statements are separated by `;` (none needed after the `}` of an `if`, `for`, `while` or `fn` statement); the last expression needs none either, and its value is returned. A final `;` does not hide it (`1 + 1;` gives 2). A `let`, a loop, an `if` without `else` that is not taken, a `fn` definition and `print(...)` give `()`: end the script with the variable you want to read.
- `let` variables and `fn` definitions persist to the next call of this session.
- Text printed with `print` comes back before the result.
- Call the functions of a module as `module::function(arguments)`.
- An error comes back as text: fix the script and call again.

Discover what is available before you write a script:
- `vars()`: the variables of the scope at the start of this run, as maps `#{name, type, preview}`.
- `modules()`: the modules and the groups of built-in functions (for example `core`, `format` and `host`), as maps `#{name, kind, functions}`; `kind` is `module`, `core`, `format` or `host` and `functions` is the number of functions.
- `functions()`: every function you can call, as maps `#{path, signature, doc, origin}`. `functions(\"global\")` lists the built-in groups, `functions(\"script\")` the functions you defined in this session, and `functions(\"name\")` the functions of one module; any other name is an error.
- `toolsets()`: the presented toolsets, as maps `#{name, description}`.
- `skills()`: the presented skills, with their descriptions. Read the text of a skill with the `skill` tool, not with a script.
- `find(\"words\")`: the functions, modules, toolsets and skills that hold every word of the query, in any case, in their name, path, signature, documentation or description, as maps `#{kind, name, path, text}`. The exact names come first; at most 50 results are returned. When nothing holds every word, `find` falls back to partial matches: the elements holding at least one word of three characters or more, the ones holding the most such words first, and nothing when no element holds a word of three characters or more.
- `rules()`: the sandbox rules and the limits.

`session_context()` returns a copy of the toolset context of this session: `params` holds the shared parameters, `toolsets` holds the resolved parameters of each toolset, and `roles` holds the names of the bound roles. Changing the copy does not change the context. A `fn` can call it too.

Rhai in brief (`functions()` and `find(\"words\")` tell the rest):
- `let x = 1;` declares, `x = x + 1;` assigns; an unknown variable is an error.
- Strings: `\"text\"`, or backticks with interpolation: `pod-${name}`.
- Arrays: `[1, 2]`, `a[0]`, `a.len()`, `a.push(3)`, `a.map(|v| v * 2)`, `a.filter(|v| v > 1)`.
- Maps: `#{name: \"web\", n: 1}`, `m.name` or `m[\"n\"]`, `m.keys()`.
- Closures: `|v| expr` sees the variables of the scope and may call your `fn`; it is lost when the session is restored.
- Loops: `for v in list { }`, `for i in 0..3 { }`, `while cond { }`.
- Functions: `fn add(a, b) { a + b }` returns its last expression and cannot see scope variables.
- Errors: `try { } catch (e) { }` is a statement, not a value: assign inside it (`msg = e;`) and read the variable after.
- `()` is the empty value.

Pitfalls, where a model that knows Rust miswrites Rhai:
- A raw string holding `\"#` is written with double hashes: `##\"a\"#b\"##` gives `a\"#b`. The Rust form `r#\"...\"#` does not exist in Rhai.
- A string between backticks cannot hold a backtick; between `\"` quotes a backtick is an ordinary character.
- A `fn` cannot see the variables of the scope: pass what it needs as arguments (`session_context()` works inside it).
- Every function of an MCP module takes a single map: call `module::tool(#{ key: 1 })`, never a bare string. The `Usage:` line of its documentation gives the expected map.

";

/// First example call of the built-in skill: a variable and a `fn`.
const FIRST_EXAMPLE: &str = "let names = [\"web\", \"api\"];
fn label(name) { `pod-${name}` }
names.map(|n| label(n))";

/// Result of the first example call, as the skill states it.
const FIRST_RESULT: &str = "[\"pod-web\",\"pod-api\"]";

/// Second example call of the built-in skill: it uses the variable and the `fn` of the first.
const SECOND_EXAMPLE: &str = "names.push(\"db\");
let labels = names.map(|n| label(n));
labels";

/// Result of the second example call, as the skill states it.
const SECOND_RESULT: &str = "[\"pod-web\",\"pod-api\",\"pod-db\"]";

/// Name of the `skill` tool.
const SKILL_TOOL: &str = "skill";

/// Description of the `skill` tool, read by the model. It is in English because it speaks to the model.
const SKILL_TOOL_DESCRIPTION: &str = "Read the skills presented to this session. With no argument, lists them (name and description). With `name`, returns the text of that skill; with `name` and `document`, one of its annex documents. Read `rhai-pad` first.";

/// Sentence appended to the description of the `skill` tool when a semantic index is provided (feature `embedder`).
#[cfg(feature = "embedder")]
const SEARCH_SENTENCE: &str = "With `query` (and optional `limit`), searches the skills by meaning: name, description and score, never the body.";

/// A presented skill as the `skill` tool holds it: the toolset it belongs to, when it has one, and the skill.
#[derive(Debug)]
struct Entry {
    toolset: Option<String>,
    skill: Skill,
}

/// The `skill` tool, which reads the presented skills without Rhai.
///
/// It lists the skills, gives the rendered text of one, or one of its annex documents. Every text it gives is masked by the
/// redactor of the session, then capped by `truncate_middle` (`agent-sessions/toolsets#FR-18`, `AC-11`, decision of
/// 2026-10-31 D-c: a declared secret never comes out).
#[derive(Debug)]
#[non_exhaustive]
pub struct SkillTool {
    entries: BTreeMap<String, Entry>,
    context: ResolvedContext,
    session: SessionMeta,
    cap_chars: usize,
    redactor: Arc<Redactor>,
    #[cfg(feature = "embedder")]
    semantic: Option<SemanticIndex>,
}

impl SkillTool {
    /// Builds the tool over the presented skills, each with its toolset, and over the built-in skill. `redactor` is the redactor
    /// of the session: the secrets it declares are masked in every text the tool gives.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsetsError::InvalidSkill`] when two skills share a name, the built-in one included.
    #[expect(
        clippy::too_many_arguments,
        reason = "the tool takes its six inputs at once; grouping them in a struct would add a public type for one constructor"
    )]
    pub fn new(
        presented: Vec<(String, Skill)>,
        builtin: Skill,
        context: ResolvedContext,
        session: SessionMeta,
        cap_chars: usize,
        redactor: Arc<Redactor>,
    ) -> ToolsetsResult<Self> {
        let mut entries = BTreeMap::new();
        for (toolset, skill) in presented {
            insert_entry(&mut entries, Some(toolset), skill)?;
        }
        insert_entry(&mut entries, None, builtin)?;
        Ok(Self {
            entries,
            context,
            session,
            cap_chars,
            redactor,
            #[cfg(feature = "embedder")]
            semantic: None,
        })
    }

    /// Gives the tool the semantic index of the skills that the host provides (`agent-sessions/modules#FR-15`). With an index,
    /// the tool accepts the `query` and `limit` arguments; without one, a `query` is refused with an explicit error.
    #[cfg(feature = "embedder")]
    #[must_use]
    pub fn with_semantic_index(mut self, index: SemanticIndex) -> Self {
        self.semantic = Some(index);
        self
    }

    /// Searches the skills by meaning: the names, descriptions and scores of the closest ones, at most `limit`, never the
    /// bodies.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsetsError::InvalidArgument`] (naming `query`) when the query is blank, [`ToolsetsError::NoIndex`] when no
    /// index is provided, and [`ToolsetsError::Index`] when the index of the host fails, with the message of the index and
    /// never the query.
    #[cfg(feature = "embedder")]
    #[expect(
        clippy::unused_async,
        reason = "the signature of the typed search is fixed by ../toolsets/native.sdd (« les appels typés gardent leur signature »); the port of the index is synchronous since 0.5.0 (miryad-org/lymaille#25), so nothing is awaited anymore"
    )]
    #[expect(
        clippy::unused_async_trait_impl,
        reason = "same signature reason as `unused_async`: this function is seen both as an inherent and as an implementation face by the two variants of the lint"
    )]
    pub async fn search(&self, query: &str, limit: NonZeroUsize) -> ToolsetsResult<String> {
        if query.trim().is_empty() {
            return Err(invalid_argument("query", "the query is blank"));
        }
        let Some(index) = self.semantic.as_ref() else {
            return Err(ToolsetsError::NoIndex);
        };
        let hits = match index.search(query, limit) {
            Ok(hits) => hits,
            Err(error) => {
                if let ModulesError::Index(message) = &error {
                    return Err(ToolsetsError::Index(message.clone()));
                }
                return Err(ToolsetsError::Store(error.to_string()));
            }
        };
        let mut lines = Vec::with_capacity(hits.len());
        for hit in &hits {
            let Some(entry) = self.entries.get(hit.id()) else {
                continue;
            };
            let (description, _body) = self.render(entry)?;
            lines.push(format!(
                "- {} (score {:.4}): {description}",
                entry.skill.name(),
                hit.score()
            ));
        }
        Ok(self.capped(&lines.join("\n")))
    }

    /// Answers the `skill` tool. With no name, the list of the skills, name and description. With a name, the rendered body
    /// of that skill. With a name and a document name, that annex document.
    ///
    /// # Errors
    ///
    /// Returns [`ToolsetsError::InvalidSkill`] for an unknown skill or document, the message listing the existing names,
    /// and [`ToolsetsError::Template`] when a description or a body does not render.
    #[expect(
        clippy::same_name_method,
        reason = "the typed call of the spec and the `NativeTool::call` of the turn loop share a name; the second delegates to the first"
    )]
    pub fn call(&self, name: Option<&str>, document: Option<&str>) -> ToolsetsResult<String> {
        match (name, document) {
            (None, None) => self.list(),
            (Some(name), None) => self.body(name),
            (Some(name), Some(document)) => self.annex(name, document),
            (None, Some(document)) => Err(ToolsetsError::InvalidSkill {
                name: document.to_owned(),
                reason: "a document is read from a named skill",
                known: Vec::new(),
            }),
        }
    }

    /// The name and the rendered description of each skill, one per line.
    fn list(&self) -> ToolsetsResult<String> {
        let mut lines = Vec::with_capacity(self.entries.len());
        for entry in self.entries.values() {
            let (description, _body) = self.render(entry)?;
            lines.push(format!("- {}: {description}", entry.skill.name()));
        }
        Ok(self.capped(&lines.join("\n")))
    }

    /// The rendered body of a skill.
    fn body(&self, name: &str) -> ToolsetsResult<String> {
        let (_description, body) = self.render(self.entry(name)?)?;
        Ok(self.capped(&body))
    }

    /// The text of an annex document of a skill, as written.
    fn annex(&self, name: &str, document: &str) -> ToolsetsResult<String> {
        let entry = self.entry(name)?;
        let Some(text) = entry.skill.annex(document) else {
            let known: Vec<String> = entry.skill.annexes().keys().cloned().collect();
            return Err(ToolsetsError::InvalidSkill {
                name: document.to_owned(),
                reason: "unknown annex document",
                known,
            });
        };
        Ok(self.capped(text))
    }

    /// The presented skill of this name. The error lists the names of the presented skills.
    fn entry(&self, name: &str) -> ToolsetsResult<&Entry> {
        self.entries.get(name).ok_or_else(|| ToolsetsError::InvalidSkill {
            name: name.to_owned(),
            reason: "unknown skill name",
            known: self.entries.keys().cloned().collect(),
        })
    }

    /// The rendered description and body of a skill, with the parameters of its toolset.
    fn render(&self, entry: &Entry) -> ToolsetsResult<(String, String)> {
        render_skill(
            &entry.skill,
            entry.toolset.as_deref().unwrap_or(""),
            &self.context,
            &self.session,
        )
    }

    /// The text masked by the redactor of the session, then capped at the render cap, its middle replaced by the notice of
    /// `truncate_middle`. The mask comes first: a cut can then never leave a part of a declared secret.
    fn capped(&self, text: &str) -> String {
        truncate_middle(&self.redactor.redact(text), self.cap_chars)
            .text()
            .to_owned()
    }

    /// Answers the JSON arguments of the tool. With a `query` (feature `embedder`), it searches; otherwise it lists, or reads a
    /// skill or one of its documents as the typed call does.
    #[cfg(feature = "embedder")]
    async fn answer(&self, arguments: &Value) -> ToolsetsResult<String> {
        if let Some(query) = arguments.get("query") {
            return self.answer_query(query, arguments).await;
        }
        if self.semantic.is_some() && arguments.get("limit").is_some() {
            return Err(invalid_argument("limit", "a limit needs a query"));
        }
        let text = |key: &str| arguments.get(key).and_then(Value::as_str);
        self.call(text("name"), text("document"))
    }

    /// Answers the JSON arguments of the tool without a search: a list, or a skill or one of its documents.
    #[cfg(not(feature = "embedder"))]
    fn answer(&self, arguments: &Value) -> ToolsetsResult<String> {
        let text = |key: &str| arguments.get(key).and_then(Value::as_str);
        self.call(text("name"), text("document"))
    }

    /// Searches with the arguments of a call that gives a `query`: `query` is exclusive with `name` and `document`, and
    /// `limit` is read as an integer of at least 1.
    #[cfg(feature = "embedder")]
    async fn answer_query(&self, query: &Value, arguments: &Value) -> ToolsetsResult<String> {
        let Some(query) = query.as_str() else {
            return Err(invalid_argument("query", "the query must be text"));
        };
        let combined = ["name", "document"]
            .iter()
            .any(|key| arguments.get(*key).and_then(Value::as_str).is_some());
        if combined {
            return Err(invalid_argument(
                "query",
                "`query` cannot be combined with `name` or `document`",
            ));
        }
        let limit = search_limit(arguments.get("limit"))?;
        self.search(query, limit).await
    }
}

/// Adds a skill to the table of the tool. A name taken twice is refused, never replaced in silence.
fn insert_entry(
    entries: &mut BTreeMap<String, Entry>,
    toolset: Option<String>,
    skill: Skill,
) -> ToolsetsResult<()> {
    let name = skill.name().to_owned();
    if entries.contains_key(&name) {
        return Err(ToolsetsError::InvalidSkill {
            name,
            reason: "a skill of this name is presented twice",
            known: Vec::new(),
        });
    }
    let _previous = entries.insert(name, Entry { toolset, skill });
    Ok(())
}

/// The copy of the context that `session_context()` gives. The key of the shared parameters is `params`: `shared` is a
/// reserved word of Rhai, which a script cannot read with a dot.
#[derive(Serialize)]
struct ContextCopy<'context> {
    params: &'context BTreeMap<String, Value>,
    toolsets: &'context BTreeMap<String, BTreeMap<String, Value>>,
    roles: &'context [String],
}

/// Builds the Rhai registration step of `session_context()`.
///
/// It is passed to `ScratchpadEngine::builder`'s `with_registration`. The function gives a copy, built at each call, of the
/// given resolved context: the shared parameters, the parameters by toolset and the names of the bound roles. No reference
/// of a role is in it, and every secret declared to `redactor` is masked in it, keys and numbers included (decision of
/// 2026-10-31, D-c). It is registered with `FuncRegistration`, which declares it non-volatile, that is deterministic for
/// Rhai: `register_fn` would declare it volatile.
pub fn session_context_registration(
    context: ResolvedContext,
    redactor: Arc<Redactor>,
) -> impl FnOnce(&mut RhaiEngine) -> ScratchpadResult<()> + 'static {
    move |engine| {
        let mut module = Module::new();
        let _function = FuncRegistration::new("session_context")
            .in_global_namespace()
            .set_into_module(&mut module, move || -> Result<Dynamic, Box<EvalAltResult>> {
                let copy = serde_json::to_value(ContextCopy {
                    params: context.shared(),
                    toolsets: context.toolsets(),
                    roles: context.roles(),
                })
                .ok()
                .ok_or_else(|| {
                    Box::<EvalAltResult>::from("session_context: the context does not serialize")
                })?;
                to_dynamic(masked(&redactor, &copy))
            });
        let _registered = engine.register_global_module(Shared::new(module));
        Ok(())
    }
}

/// A copy of `value` in which every declared secret is masked: in a text, in a key, and in a number whose text holds it.
/// Booleans and nulls cannot hold a secret, which is at least six characters long.
fn masked(redactor: &Redactor, value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(redactor.redact(text)),
        Value::Number(number) => {
            let text = number.to_string();
            let redacted = redactor.redact(&text);
            if redacted == text {
                value.clone()
            } else {
                Value::String(redacted)
            }
        }
        Value::Array(items) => Value::Array(items.iter().map(|item| masked(redactor, item)).collect()),
        Value::Object(fields) => Value::Object(
            fields
                .iter()
                .map(|(key, item)| (redactor.redact(key), masked(redactor, item)))
                .collect(),
        ),
        Value::Null | Value::Bool(_) => value.clone(),
    }
}

/// Definition of the `skill` tool for the inference request.
///
/// It is a flat JSON object with `name`, `description` and `parameters`, the schema of an object whose properties `name`
/// and `document` are strings, none of them required.
///
/// The value is constant: two calls give the same value.
#[must_use]
pub fn skill_definition() -> Value {
    json!({
        "name": SKILL_TOOL,
        "description": SKILL_TOOL_DESCRIPTION,
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the skill to read."},
                "document": {"type": "string", "description": "Name of an annex document of that skill."}
            }
        }
    })
}

/// The refusal of one argument of the `skill` tool, naming it.
#[cfg(feature = "embedder")]
fn invalid_argument(name: &str, reason: &'static str) -> ToolsetsError {
    ToolsetsError::InvalidArgument {
        name: name.to_owned(),
        reason,
    }
}

/// Number of results of a query when the call gives no `limit`.
#[cfg(feature = "embedder")]
const DEFAULT_SEARCH_LIMIT: usize = 5;

/// Reads the `limit` argument of a query: an integer of at least 1, or the default of [`DEFAULT_SEARCH_LIMIT`].
#[cfg(feature = "embedder")]
fn search_limit(limit: Option<&Value>) -> ToolsetsResult<NonZeroUsize> {
    let Some(value) = limit else {
        return Ok(NonZeroUsize::new(DEFAULT_SEARCH_LIMIT).unwrap_or(NonZeroUsize::MIN));
    };
    value
        .as_u64()
        .and_then(|count| usize::try_from(count).ok())
        .and_then(NonZeroUsize::new)
        .ok_or_else(|| invalid_argument("limit", "the limit must be an integer of at least 1"))
}

impl NativeTool for SkillTool {
    fn name(&self) -> &str {
        SKILL_TOOL
    }

    fn definition(&self) -> Value {
        #[cfg(feature = "embedder")]
        {
            if self.semantic.is_some() {
                return search_definition();
            }
        }
        skill_definition()
    }

    fn call<'call>(
        &'call self,
        arguments: &'call Value,
        _cancel: &'call CancelHandle,
    ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
        #[cfg(feature = "embedder")]
        {
            Box::pin(async move { self.answer(arguments).await.map_err(|error| error.to_string()) })
        }
        #[cfg(not(feature = "embedder"))]
        {
            let outcome = self.answer(arguments).map_err(|error| error.to_string());
            Box::pin(std::future::ready(outcome))
        }
    }

    /// Reports the call: the form that was actually executed (`search` with a `query` when the tool searches, `load`
    /// with a `name`, `list` otherwise), the arguments as given — already masked by the turn loop — and the outcome
    /// as rendered text for a `list` or a `search`, or as an error text. A `load` carries no rendered text
    /// (`native.sdd #51`). Without the `embedder` feature a `query` is not read, the call is a `list`
    /// (Scenario « l'événement d'un skill dit ce qui a été exécuté »).
    fn event(&self, arguments: &Value, outcome: Result<&str, &str>) -> Option<EventKind> {
        let argument = |key: &str| arguments.get(key).and_then(Value::as_str);
        let query = argument("query").map(str::to_owned);
        let name = argument("name").map(str::to_owned);
        let document = argument("document").map(str::to_owned);
        #[cfg(feature = "embedder")]
        let form = if arguments.get("query").is_some() {
            "search"
        } else if name.is_some() {
            "load"
        } else {
            "list"
        };
        #[cfg(not(feature = "embedder"))]
        let form = if name.is_some() { "load" } else { "list" };
        let (result, error) = match outcome {
            Ok(rendered) if form != "load" => (Some(rendered.to_owned()), None),
            Ok(_) => (None, None),
            Err(message) => (None, Some(message.to_owned())),
        };
        Some(EventKind::SkillCall {
            form: form.to_owned(),
            query,
            name,
            document,
            result,
            error,
        })
    }
}

/// Definition of the `skill` tool when a semantic index is provided: the same description, with the `query` and `limit`
/// arguments (`agent-sessions/modules#FR-15`).
#[cfg(feature = "embedder")]
fn search_definition() -> Value {
    let mut definition = skill_definition();
    let description = format!("{SKILL_TOOL_DESCRIPTION} {SEARCH_SENTENCE}");
    if let Some(object) = definition.as_object_mut() {
        let _previous = object.insert("description".to_owned(), json!(description));
    }
    if let Some(properties) = definition
        .pointer_mut("/parameters/properties")
        .and_then(Value::as_object_mut)
    {
        let _query = properties.insert(
            "query".to_owned(),
            json!({"type": "string", "description": "Text to search among the skills by meaning: names, descriptions and scores, never bodies. Exclusive with `name` and `document`."}),
        );
        let _limit = properties.insert(
            "limit".to_owned(),
            json!({"type": "integer", "minimum": 1, "description": "Maximum number of results of a `query`. Defaults to 5."}),
        );
    }
    definition
}

/// Builds the built-in skill that teaches the `rhai_pad` tool.
///
/// It covers the introspection and the limits of the scratchpad; its text cites the sandbox notice of `limits`.
///
/// # Errors
///
/// Returns [`ToolsetsError::InvalidSkill`] or [`ToolsetsError::SkillTooLarge`] when the skill does not build, or when its
/// text does not fit the render cap of `limits`.
pub fn builtin_rhai_pad_skill(limits: &ScratchpadLimits) -> ToolsetsResult<Skill> {
    let body = format!(
        "{BUILTIN_BODY}Example, first call:\n```\n{FIRST_EXAMPLE}\n```\nResult: {FIRST_RESULT}\n\n\
         Example, second call (it uses the variable and the `fn` of the first):\n```\n{SECOND_EXAMPLE}\n```\n\
         Result: {SECOND_RESULT}\n\n{}",
        limits_notice(limits)
    );
    let skill = Skill::new(
        RESERVED_SKILL_NAME.to_owned(),
        BUILTIN_DESCRIPTION.to_owned(),
        body,
    )?;
    skill.check_size(u64::try_from(limits.render_cap_chars()).unwrap_or(u64::MAX))?;
    Ok(skill)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;
    use vynil_core::Semver;

    use super::{
        FIRST_EXAMPLE, FIRST_RESULT, RESERVED_SKILL_NAME, SECOND_EXAMPLE, SECOND_RESULT, SkillTool,
        builtin_rhai_pad_skill, session_context_registration, skill_definition,
    };
    use crate::clock::{ManualClock, Timestamp};
    use crate::scratchpad::{
        Capabilities, PresentedSkill, RunEnv, RunOutcome, RunStatus, Scratchpad, ScratchpadEngine,
        ScratchpadLimits,
    };
    use crate::session::{CancelHandle, EventKind, NativeTool, Redactor};
    use crate::toolsets::{
        ContextLevel, ResolvedContext, SessionMeta, Skill, Toolset, ToolsetContext, ToolsetsError, assemble,
    };

    /// The resolved context of the tests: `cluster` shared, `k8s` bound to a reference, and `region` overridden for `ops`
    /// (default `eu`, override `us`).
    fn context() -> ResolvedContext {
        ToolsetContext::new("site".to_owned(), ContextLevel::Shared)
            .expect("a context name")
            .with_parameter("cluster".to_owned(), json!("prod"))
            .expect("a plain parameter")
            .with_role("k8s".to_owned(), "prod-k8s".to_owned())
            .expect("a role binding")
            .with_override("ops".to_owned(), "region".to_owned(), json!("us"))
            .expect("a plain override")
            .resolve([("ops".to_owned(), "region".to_owned(), json!("eu"))])
            .expect("the defaults resolve")
    }

    fn session() -> SessionMeta {
        SessionMeta::new(
            "main".to_owned(),
            "2026-10-30T09:00:00Z".to_owned(),
            vec![("ops".to_owned(), "Operations".to_owned())],
            vec!["deploy".to_owned()],
            None,
        )
    }

    /// The skill `deploy` of `ops`, with an annex document `queries`.
    fn deploy() -> Skill {
        Skill::new(
            "deploy".to_owned(),
            "Deploy to {{context.params.cluster}}".to_owned(),
            "Target: {{context.params.cluster}} in {{context.params.region}}".to_owned(),
        )
        .expect("a valid skill")
        .with_annex("queries".to_owned(), "PromQL text".to_owned())
        .expect("a valid annex")
    }

    fn builtin() -> Skill {
        builtin_rhai_pad_skill(&ScratchpadLimits::new()).expect("the built-in skill builds")
    }

    fn tool_with_cap(cap_chars: usize) -> SkillTool {
        SkillTool::new(
            vec![("ops".to_owned(), deploy())],
            builtin(),
            context(),
            session(),
            cap_chars,
            Arc::new(Redactor::new()),
        )
        .expect("the tool builds")
    }

    fn tool() -> SkillTool {
        tool_with_cap(8_000)
    }

    fn toolset(name: &str, source: &str) -> Toolset {
        Toolset::new(
            name.to_owned(),
            format!("the toolset {name}"),
            Semver::parse("1.0.0").expect("a sample version must parse"),
            source.to_owned(),
        )
        .expect("a valid toolset builds")
    }

    /// Scratchpad over the presentation of `toolsets`, with `session_context()` registered from `context`, and no secret declared.
    fn pad(toolsets: &[Toolset], context: &ResolvedContext) -> Scratchpad {
        pad_with(toolsets, context, Arc::new(Redactor::new()))
    }

    /// Scratchpad over the presentation of `toolsets`, with `session_context()` registered from `context` and `redactor`.
    fn pad_with(toolsets: &[Toolset], context: &ResolvedContext, redactor: Arc<Redactor>) -> Scratchpad {
        let presentation = assemble(
            toolsets,
            &Capabilities::compiled(),
            context,
            &ScratchpadLimits::new(),
        )
        .into_presentation();
        let engine = ScratchpadEngine::builder(ScratchpadLimits::new(), presentation)
            .with_registration(session_context_registration(context.clone(), redactor))
            .build()
            .expect("the engine builds");
        Scratchpad::new(Arc::new(engine))
    }

    /// A secret that no heuristic of `ToolsetContext` flags, declared to the redactor of the session.
    const CANARY: &str = "p4ss-reelle-XYZ";

    /// A redactor that masks the canary, as the host declares a secret of the session.
    fn redactor_with_canary() -> Arc<Redactor> {
        let mut redactor = Redactor::new();
        redactor.add_secret(CANARY).expect("the canary is long enough");
        Arc::new(redactor)
    }

    /// A resolved context whose shared parameter `api_token` holds the canary.
    fn canary_context() -> ResolvedContext {
        ToolsetContext::new("site".to_owned(), ContextLevel::Shared)
            .expect("a context name")
            .with_parameter("api_token".to_owned(), json!(CANARY))
            .expect("a plain parameter")
            .resolve(Vec::<(String, String, serde_json::Value)>::new())
            .expect("the context resolves")
    }

    async fn run(pad: &Scratchpad, script: &str) -> RunOutcome {
        let redactor = Redactor::new();
        let clock = ManualClock::new(Timestamp::from_millis(0));
        let cancel = CancelHandle::new();
        let env = RunEnv::new("agent", &redactor, &clock);
        pad.run(script, &cancel, &env).await
    }

    // Scenario: le tool skill fonctionne sans rhai_pad
    #[test]
    fn skill_tool_works_without_rhai_pad() {
        let tool = tool();
        let list = tool.call(None, None).expect("the list is given");
        assert!(
            list.contains("- deploy: Deploy to prod"),
            "the list gives the rendered description: {list}"
        );
        assert!(list.contains("rhai-pad"), "the built-in skill is listed: {list}");
        let body = tool.call(Some("deploy"), None).expect("the body is given");
        assert_eq!(
            body, "Target: prod in us",
            "the body is rendered with the parameters of its toolset"
        );
        let annex = tool
            .call(Some("deploy"), Some("queries"))
            .expect("the annex is given");
        assert_eq!(annex, "PromQL text", "the annex document is given as written");
        let built_in = tool
            .call(Some("rhai-pad"), None)
            .expect("the built-in body is given");
        assert!(
            built_in.contains("vars()"),
            "the built-in body teaches the introspection: {built_in}"
        );
        assert!(
            built_in.contains("Sandbox rules"),
            "the built-in body cites the limits: {built_in}"
        );
    }

    // native.sdd #7 (agent-sessions/toolsets#FR-18, miryad-org/lymaille#24, no Scenario of its own: the single-name `Must`): the
    // reserved name is one constant, the name of the built-in skill, so that the two cannot diverge.
    #[test]
    fn reserved_skill_name_is_the_builtin_skill_name() {
        assert_eq!(
            RESERVED_SKILL_NAME, "rhai-pad",
            "the reserved name is the value of the rule"
        );
        assert_eq!(
            builtin().name(),
            RESERVED_SKILL_NAME,
            "the built-in skill carries the reserved name: one source for both"
        );
    }

    // Scenario: un skill inconnu liste les noms
    #[test]
    fn unknown_skill_lists_the_names() {
        let tool = tool();
        match tool.call(Some("nope"), None) {
            Err(ToolsetsError::InvalidSkill { name, known, .. }) => {
                assert_eq!(name, "nope", "the name carries only the requested name");
                assert_eq!(
                    known,
                    ["deploy", "rhai-pad"],
                    "the existing names are listed apart, in name order"
                );
            }
            other => panic!("an unknown skill must fail with InvalidSkill, got {other:?}"),
        }
        match tool.call(Some("deploy"), Some("nope")) {
            Err(ToolsetsError::InvalidSkill { name, known, .. }) => {
                assert_eq!(name, "nope", "the name carries only the requested document");
                assert_eq!(known, ["queries"], "the existing documents are listed apart");
            }
            other => panic!("an unknown document must fail with InvalidSkill, got {other:?}"),
        }
    }

    #[test]
    fn document_without_a_skill_is_refused() {
        let refused = tool().call(None, Some("queries"));
        assert!(
            matches!(refused, Err(ToolsetsError::InvalidSkill { .. })),
            "a document needs a skill name, got {refused:?}"
        );
    }

    #[test]
    fn texts_are_capped_by_truncate_middle() {
        let capped = tool_with_cap(40);
        let body = capped
            .call(Some("rhai-pad"), None)
            .expect("the built-in body is given");
        assert!(
            body.chars().count() <= 40,
            "the text is capped at 40 characters: {body}"
        );
        let full = tool()
            .call(Some("rhai-pad"), None)
            .expect("the built-in body is given");
        assert_ne!(body, full, "the capped text is not the full text");
    }

    #[test]
    fn a_skill_name_taken_twice_is_refused() {
        let refused = SkillTool::new(
            vec![("ops".to_owned(), builtin())],
            builtin(),
            context(),
            session(),
            8_000,
            Arc::new(Redactor::new()),
        );
        assert!(
            matches!(refused, Err(ToolsetsError::InvalidSkill { .. })),
            "a presented skill named like the built-in one is refused"
        );
    }

    #[test]
    fn builtin_teaches_the_tool_the_introspection_and_the_limits() {
        let limits = ScratchpadLimits::new();
        let text = builtin_rhai_pad_skill(&limits).expect("the built-in skill builds");
        let body = text.body();
        for expected in [
            "rhai_pad",
            "vars()",
            "modules()",
            "functions()",
            "toolsets()",
            "skills()",
            "find(",
            "rules()",
            "session_context()",
            "Sandbox rules",
        ] {
            assert!(
                body.contains(expected),
                "the built-in skill must name `{expected}`: {body}"
            );
        }
        assert!(
            body.contains(&limits.render_cap_chars().to_string()),
            "the built-in skill states the render cap: {body}"
        );
        assert!(
            !body.contains("{{"),
            "the built-in body must not hold template markers"
        );
    }

    #[test]
    fn builtin_larger_than_the_render_cap_is_refused() {
        let limits = ScratchpadLimits::new().with_render_cap_chars(100);
        let refused = builtin_rhai_pad_skill(&limits);
        assert!(
            matches!(refused, Err(ToolsetsError::SkillTooLarge { cap_chars: 100, .. })),
            "a built-in text over the render cap is refused, got {refused:?}"
        );
    }

    // Scenario: session_context est une copie
    #[tokio::test(flavor = "multi_thread")]
    async fn session_context_is_a_copy() {
        let context = context();
        let pad = pad(&[], &context);
        let outcome = run(
            &pad,
            "let first = session_context(); first.params.cluster = \"changed\"; session_context().params.cluster",
        )
        .await;
        assert_eq!(
            outcome.status(),
            RunStatus::Ok,
            "the script runs: {}",
            outcome.text()
        );
        assert!(
            outcome.text().contains("prod"),
            "the value is unchanged: {}",
            outcome.text()
        );
        assert!(
            !outcome.text().contains("changed"),
            "the copy did not reach the context: {}",
            outcome.text()
        );
    }

    // Scenario: même valeur depuis un module et depuis un script
    #[tokio::test(flavor = "multi_thread")]
    async fn module_function_and_script_read_the_same_value() {
        let context = context();
        let pad = pad(
            &[toolset(
                "ops",
                "fn cluster() { session_context().params.cluster }",
            )],
            &context,
        );
        let from_module = run(&pad, "ops::cluster()").await;
        let from_script = run(&pad, "session_context().params.cluster").await;
        assert_eq!(
            from_module.status(),
            RunStatus::Ok,
            "the module function runs: {}",
            from_module.text()
        );
        assert_eq!(
            from_script.status(),
            RunStatus::Ok,
            "the script runs: {}",
            from_script.text()
        );
        assert_eq!(from_module.text(), from_script.text(), "both read the same value");
        assert!(
            from_module.text().contains("prod"),
            "the value is the one of the context: {}",
            from_module.text()
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn session_context_gives_role_names_never_references() {
        let context = context();
        let pad = pad(&[], &context);
        let outcome = run(&pad, "session_context()").await;
        assert_eq!(
            outcome.status(),
            RunStatus::Ok,
            "the script runs: {}",
            outcome.text()
        );
        assert!(
            outcome.text().contains("k8s"),
            "the bound role name is given: {}",
            outcome.text()
        );
        assert!(
            !outcome.text().contains("prod-k8s"),
            "the reference of a role never comes out: {}",
            outcome.text()
        );
    }

    // Scenario: un secret déclaré sous forme de nombre est masqué, un nombre sans secret reste un nombre
    #[tokio::test(flavor = "multi_thread")]
    async fn session_context_masks_a_secret_held_as_a_number_and_keeps_the_others() {
        let mut redactor = Redactor::new();
        redactor.add_secret("7351904").expect("the number is long enough");
        let context = ToolsetContext::new("site".to_owned(), ContextLevel::Shared)
            .expect("a context name")
            .with_parameter("pin".to_owned(), json!(7_351_904))
            .expect("a plain parameter")
            .with_parameter("replicas".to_owned(), json!(3))
            .expect("a plain parameter")
            .resolve(Vec::<(String, String, serde_json::Value)>::new())
            .expect("the context resolves");
        let pad = pad_with(&[], &context, Arc::new(redactor));
        let outcome = run(&pad, "session_context()").await;
        assert!(
            !outcome.text().contains("7351904"),
            "the number that is a declared secret never comes out: {}",
            outcome.text()
        );
        assert!(
            holds(&pad, "session_context().params.replicas + 1 == 4").await,
            "a number that holds no secret stays a number"
        );
    }

    // Scenario: un secret déclaré sous forme de clé est masqué
    #[tokio::test(flavor = "multi_thread")]
    async fn session_context_masks_a_declared_secret_used_as_a_key() {
        let context = ToolsetContext::new("site".to_owned(), ContextLevel::Shared)
            .expect("a context name")
            .with_parameter(CANARY.to_owned(), json!("visible"))
            .expect("a plain parameter")
            .resolve(Vec::<(String, String, serde_json::Value)>::new())
            .expect("the context resolves");
        let pad = pad_with(&[], &context, redactor_with_canary());
        let outcome = run(&pad, "session_context()").await;
        assert!(
            !outcome.text().contains(CANARY),
            "the declared secret never comes out, as a key either: {}",
            outcome.text()
        );
    }

    /// Runs `script` and tells whether it answers `true`. A script that fails does not hold.
    async fn holds(pad: &Scratchpad, script: &str) -> bool {
        let outcome = run(pad, script).await;
        outcome.status() == RunStatus::Ok && outcome.text().trim() == "true"
    }

    /// One documented filler function of the toolset `ops`.
    fn filler(index: usize) -> String {
        format!("/// Filler {index}.\nfn filler_{index}() {{ {index} }}\n")
    }

    /// The toolset `ops`: the documented function `restart_pod`, and sixty filler functions, so that `find` reaches its cap.
    fn ops_toolset() -> Toolset {
        let fillers: String = (0..60).map(filler).collect();
        toolset(
            "ops",
            &format!("/// Restarts a pod by name.\nfn restart_pod(name) {{ name }}\n{fillers}"),
        )
    }

    // Scenario: un secret déclaré à la session n'apparaît jamais dans session_context()
    #[tokio::test(flavor = "multi_thread")]
    async fn session_context_masks_a_declared_secret() {
        let pad = pad_with(&[], &canary_context(), redactor_with_canary());
        let outcome = run(&pad, "session_context()").await;
        assert_eq!(
            outcome.status(),
            RunStatus::Ok,
            "the script runs: {}",
            outcome.text()
        );
        assert!(
            !outcome.text().contains(CANARY),
            "the declared secret never comes out: {}",
            outcome.text()
        );
        assert!(
            outcome.text().contains("*redacted secret*"),
            "the secret is masked where it was: {}",
            outcome.text()
        );
    }

    // Scenario: un secret déclaré n'apparaît jamais dans le texte d'un skill
    #[test]
    fn skill_tool_masks_a_declared_secret() {
        let skill = Skill::new(
            "leak".to_owned(),
            "Token {{context.params.api_token}}".to_owned(),
            "Body {{context.params.api_token}}".to_owned(),
        )
        .expect("a valid skill")
        .with_annex("notes".to_owned(), format!("key {CANARY}"))
        .expect("a valid annex");
        let tool = SkillTool::new(
            vec![("ops".to_owned(), skill)],
            builtin(),
            canary_context(),
            session(),
            8_000,
            redactor_with_canary(),
        )
        .expect("the tool builds");
        let list = tool.call(None, None).expect("the list is given");
        let body = tool.call(Some("leak"), None).expect("the body is given");
        let annex = tool
            .call(Some("leak"), Some("notes"))
            .expect("the annex is given");
        for (what, text) in [("list", &list), ("body", &body), ("annex", &annex)] {
            assert!(
                !text.contains(CANARY),
                "the {what} never carries the declared secret: {text}"
            );
        }
        assert!(
            body.contains("*redacted secret*"),
            "the secret is masked where it was: {body}"
        );
    }

    // Scenario: session_context donne les paramètres résolus par toolset, défauts compris
    #[tokio::test(flavor = "multi_thread")]
    async fn session_context_gives_the_resolved_parameters_of_each_toolset() {
        let context = ToolsetContext::new("site".to_owned(), ContextLevel::Shared)
            .expect("a context name")
            .with_override("ops".to_owned(), "region".to_owned(), json!("us"))
            .expect("a plain override")
            .resolve([("ops".to_owned(), "zone".to_owned(), json!("eu"))])
            .expect("the defaults resolve");
        let pad = pad(&[], &context);
        assert!(
            holds(&pad, r#"session_context().toolsets.ops.region == "us""#).await,
            "the override of the toolset is given"
        );
        assert!(
            holds(&pad, r#"session_context().toolsets.ops.zone == "eu""#).await,
            "the default of the toolset is given"
        );
    }

    // Scenario: chaque affirmation du skill intégré sur le scratchpad est vraie
    #[tokio::test(flavor = "multi_thread")]
    async fn built_in_claims_hold_in_the_scratchpad() {
        let pad = pad(&[ops_toolset()], &context());
        let first = run(&pad, "let kept = 7; kept * 2").await;
        assert_eq!(first.status(), RunStatus::Ok, "the script runs: {}", first.text());
        assert!(
            first.text().contains("14"),
            "the value of the last statement is the result: {}",
            first.text()
        );
        let second = run(&pad, "kept + 1").await;
        assert!(
            second.text().contains('8'),
            "`let` persists to the next run of the session: {}",
            second.text()
        );
        let printed = run(&pad, "print(\"first-line\"); 42").await;
        assert!(
            matches!(
                (printed.text().find("first-line"), printed.text().find("42")),
                (Some(text), Some(result)) if text < result
            ),
            "the text printed comes back before the result: {}",
            printed.text()
        );
        let claims = [
            r#""kept" in vars().map(|variable| variable.name)"#,
            r#""core" in modules().map(|entry| entry.kind)"#,
            r#""format" in modules().map(|entry| entry.kind)"#,
            r#""module" in modules().map(|entry| entry.kind)"#,
            r#""core" in modules().map(|entry| entry.name)"#,
            r#""host" in modules().map(|entry| entry.name)"#,
            r#""ops" in modules().map(|entry| entry.name)"#,
            r#"functions("global").len() > 0"#,
            r#"functions("script").len() == 0"#,
            r#"functions("ops").len() == 61"#,
            r#""restart_pod" in find("restart pod").map(|found| found.name)"#,
            r#""restart_pod" in find("restart nothing").map(|found| found.name)"#,
            r#"find("zzz nothing").len() == 0"#,
            // Without a full match, a word of less than three characters lifts nothing, even when elements hold it.
            r#"find("od zz").len() == 0"#,
            // Without a full match, the element holding the most words comes first.
            r#"find("filler restart pod")[0].name == "restart_pod""#,
            r#"find("ops").len() == 50"#,
            "toolsets().len() == 1",
            r#"rules().contains("Sandbox rules")"#,
        ];
        let mut failed = Vec::new();
        for script in claims {
            let held = holds(&pad, script).await;
            failed.extend((!held).then_some(script));
        }
        assert!(failed.is_empty(), "the claims that do not hold: {failed:#?}");
        for script in [r#"functions("nope")"#, r#"find("")"#] {
            let refused = run(&pad, script).await;
            assert_ne!(
                refused.status(),
                RunStatus::Ok,
                "the claim that this call fails holds: {script}"
            );
        }
    }

    /// The test module of the pitfalls Scenario: `read_value` takes a single map, and its `Usage:` line says so, as every
    /// function generated from an MCP module does (`agent-sessions/scratchpad#FR-14`).
    fn sandbox_toolset() -> Toolset {
        toolset(
            "sandbox",
            "/// Reads the value behind the key `k`.\n/// Usage: read_value(#{ k: ... }).\nfn read_value(args) { \
             args[\"k\"] }\n",
        )
    }

    // Scenario: les pièges de Rhai énoncés par le skill intégré sont vrais
    #[tokio::test(flavor = "multi_thread")]
    async fn built_in_rhai_pitfalls_hold_in_the_scratchpad() {
        let body = builtin().body().to_owned();
        for expected in [
            "`##\"a\"#b\"##`",
            "`r#\"...\"#`",
            "cannot hold a backtick",
            "`fn` cannot see the variables of the scope",
            "takes a single map",
            "Usage:",
        ] {
            assert!(
                body.contains(expected),
                "the skill states the pitfall `{expected}`: {body}"
            );
        }
        let pad = pad(&[sandbox_toolset()], &context());
        let raw = run(&pad, "##\"a\"#b\"##").await;
        assert_eq!(
            raw.status(),
            RunStatus::Ok,
            "the double-hash raw string runs: {}",
            raw.text()
        );
        assert_eq!(
            raw.text().trim(),
            "a\"#b",
            "the raw string gives the text the skill announces"
        );
        for refused in ["r#\"x\"#", "`a`b`", "sandbox::read_value(\"text\")"] {
            let outcome = run(&pad, refused).await;
            assert_ne!(
                outcome.status(),
                RunStatus::Ok,
                "this call is refused as the skill announces: {refused}: {}",
                outcome.text()
            );
        }
        assert!(
            holds(&pad, "sandbox::read_value(#{ k: 1 }) == 1").await,
            "the single map is the call form the skill announces"
        );
        assert!(
            holds(&pad, "\"a`b\".len() == 3").await,
            "between quotes a backtick is an ordinary character, as the skill announces"
        );
    }

    // Scenario: le texte du skill intégré décrit l'origine, le genre et la recherche
    #[test]
    fn built_in_body_describes_the_origins_the_kinds_and_the_search_rule() {
        let body = builtin().body().to_owned();
        for expected in [
            "functions(\"global\")",
            "functions(\"script\")",
            "core",
            "format",
            "host",
            "every word",
            "50",
        ] {
            assert!(
                body.contains(expected),
                "the built-in text names `{expected}`: {body}"
            );
        }
        assert!(
            !body.contains("contains the text"),
            "the search is not a plain substring: {body}"
        );
    }

    // Scenario: skill appelé comme tool natif
    #[tokio::test]
    async fn skill_is_called_as_a_native_tool() {
        let tool = tool();
        let native: &dyn NativeTool = &tool;
        let cancel = CancelHandle::new();
        assert_eq!(native.name(), "skill", "the tool is called `skill`");
        assert_eq!(
            native.definition(),
            skill_definition(),
            "its definition is the canonical one"
        );
        let body = native.call(&json!({"name": "rhai-pad"}), &cancel).await;
        assert_eq!(
            body.as_deref().ok(),
            tool.call(Some("rhai-pad"), None).ok().as_deref(),
            "a name gives the rendered body"
        );
        let list = native.call(&json!({}), &cancel).await.unwrap_or_default();
        assert!(
            list.contains("- deploy: Deploy to prod") && list.contains("- rhai-pad:"),
            "no argument gives the list: {list}"
        );
        let unknown = native.call(&json!({"name": "nope"}), &cancel).await;
        let Err(unknown) = unknown else {
            panic!("an unknown name is an error: {unknown:?}");
        };
        assert!(
            unknown.contains("nope") && unknown.contains("deploy") && unknown.contains("rhai-pad"),
            "an unknown name gives an error text that lists the existing skills: {unknown}"
        );
        let annex = native
            .call(&json!({"name": "deploy", "document": "queries"}), &cancel)
            .await;
        assert_eq!(
            annex.as_deref(),
            Ok("PromQL text"),
            "a name and a document give the annex"
        );
    }

    // Tâche (native.sdd #51) : `SkillTool` implémente `NativeTool::event` : forme `list` sans argument, `search` avec
    // `query`, `load` avec `name` (et `document`) ; `result` porte le texte rendu pour `list` et `search`, rien pour
    // `load` ; `error` porte le texte d'erreur.
    #[test]
    fn the_skill_tool_reports_the_list_and_search_forms() {
        let tool = tool();
        let native: &dyn NativeTool = &tool;
        assert_eq!(
            native.event(&json!({}), Ok("la liste")),
            Some(EventKind::SkillCall {
                form: "list".to_owned(),
                query: None,
                name: None,
                document: None,
                result: Some("la liste".to_owned()),
                error: None,
            }),
            "no argument gives the list form, with its rendered text"
        );
        // With the `embedder` feature a `query` is searched; without it the query is not read and the call is a
        // `list` (Scenario « l'événement d'un skill dit ce qui a été exécuté », tested in `without_feature_tests`).
        #[cfg(feature = "embedder")]
        assert_eq!(
            native.event(&json!({"query": "deploy"}), Ok("- deploy (score 1.0000)")),
            Some(EventKind::SkillCall {
                form: "search".to_owned(),
                query: Some("deploy".to_owned()),
                name: None,
                document: None,
                result: Some("- deploy (score 1.0000)".to_owned()),
                error: None,
            }),
            "a query gives the search form, with its query and its rendered text"
        );
    }

    // Tâche (native.sdd #51) : `load` avec `name` (et `document`), sans texte rendu ; `error` porte le texte d'erreur.
    #[test]
    fn the_skill_tool_reports_the_load_form_and_the_failures() {
        let tool = tool();
        let native: &dyn NativeTool = &tool;
        assert_eq!(
            native.event(
                &json!({"name": "deploy", "document": "queries"}),
                Ok("PromQL text")
            ),
            Some(EventKind::SkillCall {
                form: "load".to_owned(),
                query: None,
                name: Some("deploy".to_owned()),
                document: Some("queries".to_owned()),
                result: None,
                error: None,
            }),
            "a name and a document give the load form, without a rendered text"
        );
        assert_eq!(
            native.event(&json!({"name": "deploy"}), Ok("le corps")),
            Some(EventKind::SkillCall {
                form: "load".to_owned(),
                query: None,
                name: Some("deploy".to_owned()),
                document: None,
                result: None,
                error: None,
            }),
            "a name alone gives the load form, without a document"
        );
        assert_eq!(
            native.event(&json!({"name": "nope"}), Err("unknown skill name")),
            Some(EventKind::SkillCall {
                form: "load".to_owned(),
                query: None,
                name: Some("nope".to_owned()),
                document: None,
                result: None,
                error: Some("unknown skill name".to_owned()),
            }),
            "a failed call keeps the form of the call and carries its error text"
        );
    }

    #[test]
    fn skill_definition_is_a_flat_definition_with_the_canonical_description() {
        let definition = skill_definition();
        assert_eq!(definition["name"], json!("skill"));
        assert_eq!(
            definition["description"],
            json!(
                "Read the skills presented to this session. With no argument, lists them (name and description). With `name`, returns the text of that skill; with `name` and `document`, one of its annex documents. Read `rhai-pad` first."
            ),
            "the description is the one of the spec"
        );
        let parameters = &definition["parameters"];
        assert_eq!(parameters["type"], json!("object"));
        assert_eq!(parameters["properties"]["name"]["type"], json!("string"));
        assert_eq!(parameters["properties"]["document"]["type"], json!("string"));
        assert!(
            parameters
                .get("required")
                .is_none_or(|required| required == &json!([])),
            "no parameter is required: {parameters}"
        );
        assert_eq!(skill_definition(), definition, "the definition is constant");
    }

    // Scenario: les exemples du skill intégré s'exécutent
    #[tokio::test(flavor = "multi_thread")]
    async fn built_in_examples_run_one_after_the_other() {
        let pad = pad(&[], &context());
        let first = run(&pad, FIRST_EXAMPLE).await;
        assert_eq!(
            first.status(),
            RunStatus::Ok,
            "the first call runs: {}",
            first.text()
        );
        assert_eq!(first.text().trim(), FIRST_RESULT, "the result the text announces");
        let second = run(&pad, SECOND_EXAMPLE).await;
        assert_eq!(
            second.status(),
            RunStatus::Ok,
            "the second call runs: {}",
            second.text()
        );
        assert_eq!(
            second.text().trim(),
            SECOND_RESULT,
            "the result the text announces"
        );
        assert!(
            SECOND_EXAMPLE.contains("names") && SECOND_EXAMPLE.contains("label("),
            "the second call uses the variable and the `fn` of the first"
        );
        let body = builtin().body().to_owned();
        for shown in [FIRST_EXAMPLE, FIRST_RESULT, SECOND_EXAMPLE, SECOND_RESULT] {
            assert!(body.contains(shown), "the skill shows `{shown}`: {body}");
        }
        assert!(
            FIRST_EXAMPLE.lines().count() <= 4 && SECOND_EXAMPLE.lines().count() <= 4,
            "the examples are short"
        );
    }

    // Scenario: chaque affirmation du skill intégré sur le scratchpad est vraie (valeur finale, abrégé de Rhai)
    #[tokio::test(flavor = "multi_thread")]
    async fn built_in_rhai_digest_and_final_value_claims_hold() {
        let pad = pad(&[ops_toolset()], &context());
        let claims = [
            // variables
            "let q = 4; q = q + 1; q == 5",
            // strings and interpolation
            "let who = \"pod\"; `a ${who}` == \"a pod\"",
            // arrays
            "let arr = [1, 2]; arr.push(3); arr[0] == 1 && arr.len() == 3",
            "[1, 2, 3].map(|v| v * 2) == [2, 4, 6]",
            "[1, 2, 3].filter(|v| v > 1) == [2, 3]",
            // maps
            "let m = #{name: \"web\", n: 1}; m.name == \"web\" && m[\"n\"] == 1 && m.keys().len() == 2",
            // closures see the variables of the scope, and may call a fn
            "let k = 10; [1, 2].map(|v| v + k) == [11, 12]",
            "fn twice(n) { n * 2 } [1, 2].map(|v| twice(v)) == [2, 4]",
            // loops
            "let t = 0; for v in [1, 2, 3] { t += v; } for i in 0..3 { t += i; } t == 9",
            "let w = 0; while w < 3 { w += 1; } w == 3",
            // fn returns its last expression
            "fn add(a, b) { a + b } add(1, 2) == 3",
            // try / catch is a statement: keep the value in a variable
            "let msg = \"\"; try { functions(\"nope\"); } catch (e) { msg = `failed: ${e}`; } msg.contains(\"failed\")",
            "let kept = \"none\"; try { throw \"boom\"; } catch (e) { kept = e; } kept == \"boom\"",
            // result shapes of the discovery functions
            "modules().all(|e| \"name\" in e && \"kind\" in e && \"functions\" in e)",
            "functions(\"ops\").all(|e| \"path\" in e && \"signature\" in e && \"doc\" in e && \"origin\" in e)",
            "find(\"restart pod\").all(|e| \"kind\" in e && \"name\" in e && \"path\" in e && \"text\" in e)",
            "find(\"restart pod\")[0].path == \"ops::restart_pod\"",
            "toolsets().all(|e| \"name\" in e && \"description\" in e)",
            "let seen = vars(); true",
            // session_context() from a script and from a fn of the script
            "session_context().params.cluster == \"prod\"",
            "fn cluster() { session_context().params.cluster } cluster() == \"prod\"",
            "session_context().roles.contains(\"k8s\") && session_context().toolsets.ops.region == \"us\"",
        ];
        let semicolon = run(&pad, "1 + 1;").await;
        assert_eq!(
            semicolon.text().trim(),
            "2",
            "a final `;` does not hide the value of the last statement"
        );
        for script in [
            "let a = 1;",
            "for i in 0..2 { }",
            "if false { 1 }",
            "fn unit() { 1 }",
            "print(\"x\");",
        ] {
            let outcome = run(&pad, script).await;
            assert!(
                outcome.status() == RunStatus::Ok && outcome.text().trim_end().ends_with("()"),
                "this statement gives `()`: {script}: {}",
                outcome.text()
            );
        }
        let mut failed = Vec::new();
        for script in claims {
            let outcome = run(&pad, script).await;
            let held = outcome.status() == RunStatus::Ok && outcome.text().trim() == "true";
            failed.extend((!held).then_some((script, outcome.text().to_owned())));
        }
        assert!(failed.is_empty(), "the claims that do not hold: {failed:#?}");
        for script in ["unknown_variable = 3", "let i = 1; fn bad() { i + 1 } bad()"] {
            let refused = run(&pad, script).await;
            assert_ne!(refused.status(), RunStatus::Ok, "this call fails: {script}");
        }
    }

    // Scenario: chaque affirmation du skill intégré sur le scratchpad est vraie (la règle du `;`)
    //
    // native.sdd #50: the built-in skill states the semicolon rule, in the words of ../runtime/definition.sdd, and it
    // is checked by running scripts like the other claims.
    #[tokio::test(flavor = "multi_thread")]
    async fn built_in_semicolon_rule_holds_in_the_scratchpad() {
        let body = builtin().body().to_owned();
        assert!(
            body.contains(
                "Statements are separated by `;` (none needed after the `}` of an `if`, `for`, `while` or `fn` statement); the last expression needs none either, and its value is returned."
            ),
            "the skill states the `;` rule, in the words of ../runtime/definition.sdd: {body}"
        );
        let pad = pad(&[], &context());
        let separated = run(&pad, "1 + 1; 2 + 2").await;
        assert_eq!(
            separated.status(),
            RunStatus::Ok,
            "the script with `;` between its two statements runs: {}",
            separated.text()
        );
        assert_eq!(
            separated.text().trim(),
            "4",
            "the value of the last statement is returned: {}",
            separated.text()
        );
        let unseparated = run(&pad, "1 + 1 2 + 2").await;
        assert_ne!(
            unseparated.status(),
            RunStatus::Ok,
            "without `;` the two statements are refused: {}",
            unseparated.text()
        );
        let last_expression = run(&pad, "40 + 2").await;
        assert_eq!(
            last_expression.text().trim(),
            "42",
            "the last expression alone needs no `;` and gives its value: {}",
            last_expression.text()
        );
    }

    // Scenario: la règle du point-virgule est celle de Rhai
    //
    // The four scripts give the values the scenario announces, and the skill states the sentence of
    // ../runtime/definition.sdd, verbatim. The description side of « les deux textes disent exactement cela » is
    // tested in ../runtime/definition.rs: toolsets does not depend on runtime (native.sdd `Depends on`).
    #[tokio::test(flavor = "multi_thread")]
    async fn the_semicolon_rule_is_the_one_of_rhai() {
        let body = builtin().body().to_owned();
        assert!(
            body.contains(
                "Statements are separated by `;` (none needed after the `}` of an `if`, `for`, `while` or `fn` statement); the last expression needs none either, and its value is returned."
            ),
            "the skill states the sentence of ../runtime/definition.sdd, verbatim: {body}"
        );
        let pad = pad(&[], &context());
        let separated = run(&pad, "1 + 1; 2 + 2").await;
        assert_eq!(
            separated.status(),
            RunStatus::Ok,
            "`1 + 1; 2 + 2` runs: {}",
            separated.text()
        );
        assert_eq!(
            separated.text().trim(),
            "4",
            "`1 + 1; 2 + 2` gives 4: {}",
            separated.text()
        );
        let unseparated = run(&pad, "1 + 1 2 + 2").await;
        assert_ne!(
            unseparated.status(),
            RunStatus::Ok,
            "`1 + 1 2 + 2` is an error: {}",
            unseparated.text()
        );
        let after_if = run(&pad, "if true { 1 } 2 + 2").await;
        assert_eq!(
            after_if.status(),
            RunStatus::Ok,
            "`if true {{ 1 }} 2 + 2` runs, no `;` after the closing `}}` of `if`: {}",
            after_if.text()
        );
        assert_eq!(
            after_if.text().trim(),
            "4",
            "`if true {{ 1 }} 2 + 2` gives 4: {}",
            after_if.text()
        );
        let if_expression = run(&pad, "let a = if true { 1 } else { 2 } a").await;
        assert_ne!(
            if_expression.status(),
            RunStatus::Ok,
            "an `if` used as an expression still needs its `;`: {}",
            if_expression.text()
        );
        let after_fn = run(&pad, "fn f() { 3 } f()").await;
        assert_eq!(
            after_fn.status(),
            RunStatus::Ok,
            "`fn f() {{ 3 }} f()` runs, no `;` after the closing `}}` of `fn`: {}",
            after_fn.text()
        );
        assert_eq!(
            after_fn.text().trim(),
            "3",
            "`fn f() {{ 3 }} f()` gives 3: {}",
            after_fn.text()
        );
    }

    // Scenario: skill appelé comme tool natif (le skill rhai-pad est lisible par le tool, et ses affirmations sur le tool existent)
    #[test]
    fn rhai_pad_skill_is_readable_through_the_skill_tool_and_names_the_digest() {
        let body = tool().call(Some("rhai-pad"), None).expect("the skill is read");
        for expected in [
            "session_context()",
            "try {",
            "catch (e)",
            "`pod-${",
            "#{",
            "|v|",
            "while",
            "for ",
            "functions()",
            "find(",
        ] {
            assert!(body.contains(expected), "the skill names `{expected}`: {body}");
        }
    }

    // Scenario: chaque affirmation du skill intégré sur le scratchpad est vraie (colonnes de `vars()`, `skills()`, appel de module, coupure du milieu)
    #[tokio::test(flavor = "multi_thread")]
    async fn built_in_claims_on_vars_skills_module_calls_and_truncation_hold() {
        let limits = ScratchpadLimits::new().with_render_cap_chars(300);
        let presentation = assemble(&[ops_toolset()], &Capabilities::compiled(), &context(), &limits)
            .into_presentation()
            .with_skill(
                PresentedSkill::new("deploy", "Deploy to production", None).expect("a valid presented skill"),
            )
            .expect("the skill is presented");
        let engine = ScratchpadEngine::builder(limits, presentation)
            .with_registration(session_context_registration(context(), Arc::new(Redactor::new())))
            .build()
            .expect("the engine builds");
        let pad = Scratchpad::new(Arc::new(engine));
        // `vars()`: columns `name`, `type` and `preview`, in the next run
        let declared = run(&pad, "let n = 3; let s = \"hello\"; n").await;
        assert_eq!(declared.status(), RunStatus::Ok, "{}", declared.text());
        for claim in [
            r#"vars().filter(|v| v.name == "n").map(|v| v.type + ":" + v.preview) == ["i64:3"]"#,
            r#"vars().filter(|v| v.name == "s").map(|v| v.type + ":" + v.preview) == ["string:hello"]"#,
            // `skills()`: name, description and toolset
            r#"skills().map(|k| k.name + ":" + k.description) == ["deploy:Deploy to production"]"#,
            "skills()[0].toolset == ()",
            // `module::function(arguments)`
            r#"ops::restart_pod("x") == "x""#,
        ] {
            assert!(holds(&pad, claim).await, "this claim does not hold: {claim}");
        }
        // the middle of a result over the render cap is replaced by a notice
        let long = run(
            &pad,
            "let big = \"\"; for i in 0..200 { big += \"abcdefghij\"; } big",
        )
        .await;
        let text = long.text();
        assert!(text.starts_with("abcdefghij"), "the start is kept: {text}");
        assert!(
            text.contains("output truncated"),
            "the notice replaces the middle: {text}"
        );
        assert!(
            text.chars().count() <= 300,
            "the output stays under the cap: {}",
            text.chars().count()
        );
        assert!(
            builtin()
                .body()
                .contains("the middle of a longer result is replaced by a notice")
        );
    }
}

#[cfg(test)]
#[cfg(feature = "embedder")]
mod search_tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use serde_json::{Value, json};

    use super::{SEARCH_SENTENCE, SKILL_TOOL_DESCRIPTION, SkillTool, skill_definition};
    use rig_core::embeddings::Embedding;
    use rig_core::vector_store::in_memory_store::InMemoryVectorStore;
    use rig_core::vector_store::request::Filter;
    use rig_core::vector_store::{VectorSearchRequest, VectorStoreError, VectorStoreIndex};
    use serde::de::DeserializeOwned;

    use crate::agents::{Embedder as _, EmbedderModel, TestEmbedder};
    use crate::modules::{SemanticIndex, skill_embedding_text};
    use crate::scratchpad::ScratchpadLimits;
    use crate::session::{CancelHandle, NativeTool, Redactor};
    use crate::toolsets::{
        ContextLevel, ResolvedContext, SessionMeta, Skill, ToolsetContext, ToolsetsError,
        builtin_rhai_pad_skill,
    };

    fn context() -> ResolvedContext {
        ToolsetContext::new("site".to_owned(), ContextLevel::Shared)
            .expect("a context name")
            .resolve(Vec::<(String, String, Value)>::new())
            .expect("the context resolves")
    }

    fn session() -> SessionMeta {
        SessionMeta::new(
            "main".to_owned(),
            "2026-10-30T09:00:00Z".to_owned(),
            Vec::new(),
            Vec::new(),
            None,
        )
    }

    fn skill(name: &str, description: &str, body: &str) -> Skill {
        Skill::new(name.to_owned(), description.to_owned(), body.to_owned()).expect("a valid skill")
    }

    /// The index a host builds over the skills `(name, description, body)`: their embedding texts, embedded by the test
    /// embedder and held under the skill names.
    async fn index_of_skills(skills: &[(&str, &str, &str)]) -> SemanticIndex {
        let test_embedder = Arc::new(TestEmbedder::new(
            NonZeroUsize::new(64).unwrap_or(NonZeroUsize::MIN),
            NonZeroUsize::new(100).unwrap_or(NonZeroUsize::MIN),
        ));
        let texts: Vec<String> = skills
            .iter()
            .map(|(name, description, body)| skill_embedding_text(name, description, body))
            .collect();
        let embedded = test_embedder
            .embed(&texts)
            .await
            .expect("the test embedder does not fail");
        let store =
            InMemoryVectorStore::from_documents_with_ids(skills.iter().zip(&texts).zip(embedded).map(
                |(((name, _description, _body), text), one)| {
                    let embedding = Embedding {
                        document: text.clone(),
                        vec: one.into_vector(),
                    };
                    ((*name).to_owned(), text.clone(), vec![embedding])
                },
            ));
        SemanticIndex::from_rig(store.index(EmbedderModel::new(test_embedder)))
    }

    /// The index of the two skills of the tests: `deploy` (close to its description) and `backup`.
    async fn skill_index() -> SemanticIndex {
        index_of_skills(&[
            ("deploy", "Deploy to prod", "Run the rollout"),
            ("backup", "Save the database", "dump the tables"),
        ])
        .await
    }

    /// A tool over the two skills of the tests, with the given index and redactor.
    fn tool_with(index: Option<SemanticIndex>, redactor: Redactor) -> SkillTool {
        let presented = vec![
            (
                "ops".to_owned(),
                skill("deploy", "Deploy to prod", "Run the rollout"),
            ),
            (
                "ops".to_owned(),
                skill("backup", "Save the database", "dump the tables"),
            ),
        ];
        let builtin = builtin_rhai_pad_skill(&ScratchpadLimits::new()).expect("the built-in skill builds");
        let tool = SkillTool::new(
            presented,
            builtin,
            context(),
            session(),
            8_000,
            Arc::new(redactor),
        )
        .expect("the tool builds");
        match index {
            Some(index) => tool.with_semantic_index(index),
            None => tool,
        }
    }

    /// The answer of the `skill` tool to a JSON call.
    async fn answer(tool: &SkillTool, arguments: Value) -> Result<String, String> {
        let native: &dyn NativeTool = tool;
        native.call(&arguments, &CancelHandle::new()).await
    }

    // The `rig` adapter behind the port drives its index with `block_on`, which needs a multi-thread runtime.
    #[tokio::test(flavor = "multi_thread")]
    async fn search_gives_the_close_skill_by_name_description_and_score_never_its_body() {
        let tool = tool_with(Some(skill_index().await), Redactor::new());
        let text = answer(&tool, json!({"query": "Deploy to prod"}))
            .await
            .expect("the search answers");
        let first = text.lines().next().unwrap_or_default();
        assert!(
            first.starts_with("- deploy"),
            "the close skill comes first: {text}"
        );
        assert!(
            first.contains("Deploy to prod"),
            "the description is given: {text}"
        );
        assert!(first.contains("score"), "the score is given: {text}");
        assert!(
            !text.contains("Run the rollout"),
            "no body in a search result: {text}"
        );
        let body = answer(&tool, json!({"name": "deploy"})).await;
        assert_eq!(body.as_deref(), Ok("Run the rollout"), "the body is read by name");
    }

    // The `rig` adapter behind the port drives its index with `block_on`, which needs a multi-thread runtime.
    #[tokio::test(flavor = "multi_thread")]
    async fn limit_caps_the_number_of_results() {
        let tool = tool_with(Some(skill_index().await), Redactor::new());
        let one = answer(&tool, json!({"query": "Deploy to prod", "limit": 1}))
            .await
            .expect("the search answers");
        assert_eq!(one.lines().count(), 1, "one result for a limit of one: {one}");
        let default = answer(&tool, json!({"query": "Deploy to prod"}))
            .await
            .expect("the search answers");
        assert_eq!(
            default.lines().count(),
            2,
            "the default limit keeps both skills: {default}"
        );
    }

    #[tokio::test]
    async fn query_without_index_is_the_no_index_error() {
        let tool = tool_with(None, Redactor::new());
        let error = tool
            .answer(&json!({"query": "x"}))
            .await
            .expect_err("no index is provided");
        assert!(matches!(error, ToolsetsError::NoIndex), "{error:?}");
    }

    /// An index whose every query fails with a message of its own, as a host index that is down.
    struct DownIndex;

    impl VectorStoreIndex for DownIndex {
        type Filter = Filter<Value>;

        fn top_n<T: DeserializeOwned + Send>(
            &self,
            _request: VectorSearchRequest<Self::Filter>,
        ) -> impl Future<Output = Result<Vec<(f64, String, T)>, VectorStoreError>> + Send {
            std::future::ready(Err(VectorStoreError::DatastoreError(
                "the backend is down".into(),
            )))
        }

        fn top_n_ids(
            &self,
            _request: VectorSearchRequest<Self::Filter>,
        ) -> impl Future<Output = Result<Vec<(f64, String)>, VectorStoreError>> + Send {
            std::future::ready(Err(VectorStoreError::DatastoreError(
                "the backend is down".into(),
            )))
        }
    }

    // The `rig` adapter behind the port drives its index with `block_on`, which needs a multi-thread runtime.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_index_failure_is_the_index_error_without_the_query() {
        let tool = tool_with(Some(SemanticIndex::from_rig(DownIndex)), Redactor::new());
        let error = tool
            .search("secret query", NonZeroUsize::MIN)
            .await
            .expect_err("the index is down");
        assert!(
            matches!(&error, ToolsetsError::Index(message) if message.contains("the backend is down")),
            "{error:?}"
        );
        assert!(!error.to_string().contains("secret query"), "{error}");
    }

    #[tokio::test]
    async fn query_refusals_name_the_faulty_parameter() {
        let tool = tool_with(Some(skill_index().await), Redactor::new());
        let both = tool
            .answer(&json!({"query": "deploy", "name": "deploy"}))
            .await
            .expect_err("query and name are exclusive");
        assert!(
            matches!(&both, ToolsetsError::InvalidArgument { name, .. } if name == "query"),
            "{both:?}"
        );
        let zero = tool
            .answer(&json!({"query": "x", "limit": 0}))
            .await
            .expect_err("a limit of zero is refused");
        assert!(
            matches!(&zero, ToolsetsError::InvalidArgument { name, .. } if name == "limit"),
            "{zero:?}"
        );
        let blank = tool
            .answer(&json!({"query": "   "}))
            .await
            .expect_err("a blank query is refused");
        assert!(
            matches!(&blank, ToolsetsError::InvalidArgument { name, .. } if name == "query"),
            "{blank:?}"
        );
    }

    #[tokio::test]
    async fn limit_without_query_is_refused_naming_limit() {
        let tool = tool_with(Some(skill_index().await), Redactor::new());
        let refused = tool
            .answer(&json!({"limit": 3}))
            .await
            .expect_err("a limit alone is refused when an index is provided");
        assert!(
            matches!(&refused, ToolsetsError::InvalidArgument { name, .. } if name == "limit"),
            "{refused:?}"
        );
    }

    #[tokio::test]
    async fn definition_declares_query_and_limit_only_with_an_index() {
        let with_index = tool_with(Some(skill_index().await), Redactor::new()).definition();
        assert!(
            with_index["parameters"]["properties"]["query"].is_object(),
            "{with_index}"
        );
        assert!(
            with_index["parameters"]["properties"]["limit"].is_object(),
            "{with_index}"
        );
        let without = tool_with(None, Redactor::new()).definition();
        assert_eq!(
            without,
            skill_definition(),
            "without an index the definition is unchanged"
        );
    }

    #[tokio::test]
    async fn definition_description_gains_the_search_sentence_only_with_an_index() {
        let with_index = tool_with(Some(skill_index().await), Redactor::new()).definition();
        let expected = format!("{SKILL_TOOL_DESCRIPTION} {SEARCH_SENTENCE}");
        assert_eq!(
            with_index["description"].as_str(),
            Some(expected.as_str()),
            "the sentence is appended to the description with an index"
        );
        let without = tool_with(None, Redactor::new()).definition();
        assert_eq!(
            without["description"].as_str(),
            Some(SKILL_TOOL_DESCRIPTION),
            "without an index the description is the one of today"
        );
    }

    // The `rig` adapter behind the port drives its index with `block_on`, which needs a multi-thread runtime.
    #[tokio::test(flavor = "multi_thread")]
    async fn search_results_are_masked_by_the_redactor_of_the_session() {
        let mut redactor = Redactor::new();
        redactor
            .add_secret("canary-secret-7731")
            .expect("the canary is long enough");
        let index = index_of_skills(&[("deploy", "Deploy canary-secret-7731", "Run the rollout")]).await;
        let presented = vec![(
            "ops".to_owned(),
            skill("deploy", "Deploy canary-secret-7731", "Run the rollout"),
        )];
        let builtin = builtin_rhai_pad_skill(&ScratchpadLimits::new()).expect("the built-in skill builds");
        let tool = SkillTool::new(
            presented,
            builtin,
            context(),
            session(),
            8_000,
            Arc::new(redactor),
        )
        .expect("the tool builds")
        .with_semantic_index(index);
        let text = answer(&tool, json!({"query": "Deploy canary-secret-7731"}))
            .await
            .expect("the search answers");
        assert!(
            !text.contains("canary-secret-7731"),
            "the secret never comes out: {text}"
        );
        assert!(text.contains("*redacted secret*"), "the mask replaces it: {text}");
    }
}

/// Without the feature `embedder`, the `skill` tool has no search argument and keeps its behaviour
/// (`agent-sessions/toolsets#FR-18`, `agent-sessions/agents#AC-8`).
#[cfg(test)]
#[cfg(not(feature = "embedder"))]
mod without_feature_tests {
    use std::sync::Arc;

    use serde_json::{Value, json};

    use super::{SkillTool, skill_definition};
    use crate::scratchpad::ScratchpadLimits;
    use crate::session::{CancelHandle, EventKind, NativeTool, Redactor};
    use crate::toolsets::{ContextLevel, SessionMeta, Skill, ToolsetContext, builtin_rhai_pad_skill};

    fn tool() -> SkillTool {
        let presented = vec![(
            "ops".to_owned(),
            Skill::new(
                "deploy".to_owned(),
                "Deploy to prod".to_owned(),
                "Run the rollout".to_owned(),
            )
            .expect("a valid skill"),
        )];
        let builtin = builtin_rhai_pad_skill(&ScratchpadLimits::new()).expect("the built-in skill builds");
        let context = ToolsetContext::new("site".to_owned(), ContextLevel::Shared)
            .expect("a context name")
            .resolve(Vec::<(String, String, Value)>::new())
            .expect("the context resolves");
        let session = SessionMeta::new(
            "main".to_owned(),
            "2026-10-30T09:00:00Z".to_owned(),
            Vec::new(),
            Vec::new(),
            None,
        );
        SkillTool::new(
            presented,
            builtin,
            context,
            session,
            8_000,
            Arc::new(Redactor::new()),
        )
        .expect("the tool builds")
    }

    #[tokio::test]
    async fn the_definition_has_no_search_argument() {
        let tool = tool();
        let native: &dyn NativeTool = &tool;
        assert_eq!(native.definition(), skill_definition());
        assert!(
            native.definition()["parameters"]["properties"]
                .get("query")
                .is_none()
        );
    }

    #[tokio::test]
    async fn a_query_argument_is_ignored_and_the_tool_lists_as_before() {
        let tool = tool();
        let native: &dyn NativeTool = &tool;
        let cancel = CancelHandle::new();
        let listed = native.call(&json!({}), &cancel).await;
        let queried = native.call(&json!({"query": "deploy"}), &cancel).await;
        assert_eq!(queried, listed, "without the feature the query is not read");
    }

    // Scenario: l'événement d'un skill dit ce qui a été exécuté
    //
    // Without the `embedder` feature a `query` is not read: the tool lists, and the event carries the form that was
    // actually executed, `list`, as the rendered response.
    #[tokio::test]
    async fn the_skill_event_says_what_was_executed() {
        let tool = tool();
        let native: &dyn NativeTool = &tool;
        let cancel = CancelHandle::new();
        let listed = native.call(&json!({}), &cancel).await.expect("the list is given");
        let queried = native
            .call(&json!({"query": "deploy"}), &cancel)
            .await
            .expect("the query is not read, the call lists");
        assert_eq!(
            queried, listed,
            "the rendered response of a `query` call is the list"
        );
        let event = native.event(&json!({"query": "deploy"}), Ok(queried.as_str()));
        assert_eq!(
            event,
            Some(EventKind::SkillCall {
                form: "list".to_owned(),
                query: Some("deploy".to_owned()),
                name: None,
                document: None,
                result: Some(queried),
                error: None,
            }),
            "the event carries the form that was executed, as the rendered response"
        );
    }
}
