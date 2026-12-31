//! The `@SemanticSearch` port, exercised through the public surface only.
//!
//! The host type below never names a rig type nor calls `vynil_core::rt::block_on`: it implements the
//! synchronous port with plain fixed answers, and both the `MemoryModule` and the `SkillTool` search
//! through `SemanticIndex::new` alone. Passing therefore proves the port path is usable without any rig
//! dependency; the rig types stay confined to the library's `@SemanticIndex::from_rig` adapter.

// The harness denies `unused_crate_dependencies`, which also checks the externs of this test crate: every direct
// dependency is named here, the way `src/lib.rs` does for the library. Optional ones follow the same feature gates.
use base64 as _;
use handlebars as _;
use jsonschema as _;
use lymaille as _;
use rhai as _;
use rustls as _;
use serde as _;
use serde_json as _;
use thiserror as _;
use tokio as _;
use tokio_util as _;
use tracing as _;
use vynil_core as _;
use yaml_serde as _;

#[cfg(feature = "embedder")]
use futures_core as _;
#[cfg(feature = "mcp-http")]
use http as _;
#[cfg(feature = "diag")]
use kube as _;
#[cfg(any(feature = "feeds", feature = "prometheus", feature = "loki"))]
use miryad_connectors as _;
#[cfg(any(feature = "rig", feature = "embedder"))]
use rig_core as _;
#[cfg(feature = "mcp-http")]
use rmcp as _;
#[cfg(feature = "ts-rs")]
use ts_rs as _;

#[cfg(test)]
mod tests {
    #[cfg(feature = "embedder")]
    mod port {
        use std::num::NonZeroUsize;
        use std::sync::Arc;

        use rhai::{Array, Engine};

        use lymaille::{
            Clock, ContextLevel, EventSink, InMemoryMemoryStore, ManualClock, Memory, MemoryLevel,
            MemoryScope, MemoryScopes, MemoryStore, NullSink, RecordingSink, Redactor, ScratchpadLimits,
            SemanticHit, SemanticIndex, SemanticSearch, SemanticSearchError, SessionId, SessionMeta, Skill,
            SkillTool, Timestamp, ToolsetContext, builtin_rhai_pad_skill, memory_module, memory_module_name,
        };

        /// A rig-free host implementation of the port: it answers fixed pairs, the way a sequential scan of a
        /// store would, and never fails. No rig type and no runtime entry appear in its body.
        struct HostSearch {
            pairs: Vec<(f64, String)>,
        }

        impl HostSearch {
            fn new(pairs: &[(f64, &str)]) -> Self {
                Self {
                    pairs: pairs
                        .iter()
                        .map(|(score, id)| (*score, (*id).to_owned()))
                        .collect(),
                }
            }
        }

        impl SemanticSearch for HostSearch {
            fn search(
                &self,
                _query: &str,
                limit: NonZeroUsize,
            ) -> Result<Vec<(f64, String)>, SemanticSearchError> {
                Ok(self.pairs.iter().take(limit.get()).cloned().collect())
            }
        }

        /// A host implementation of the port whose every query fails with a fixed message.
        struct DownSearch {
            message: String,
        }

        impl SemanticSearch for DownSearch {
            fn search(
                &self,
                _query: &str,
                _limit: NonZeroUsize,
            ) -> Result<Vec<(f64, String)>, SemanticSearchError> {
                Err(SemanticSearchError::new(&self.message))
            }
        }

        /// The scopes of session `s-1` with one semantic index on the user level.
        fn scopes_with(index: SemanticIndex) -> MemoryScopes {
            let session = SessionId::new("s-1").expect("a non-empty identifier");
            MemoryScopes::new("alice", "alpha", &session).with_index(MemoryLevel::User, index)
        }

        /// Stores one memory in the user scope of the test.
        fn store_note(store: &Arc<InMemoryMemoryStore>) {
            let scope = MemoryScope::user("alice");
            let memory = Memory::new("note", "vieux projet", "corps").expect("a valid memory");
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .expect("a current-thread runtime builds for the setup");
            runtime
                .block_on(MemoryStore::put(&**store, &scope, &memory))
                .expect("the memory should be stored");
        }

        /// The user module over `store` and `scopes`, registered on a fresh engine.
        fn user_engine(
            store: &Arc<InMemoryMemoryStore>,
            scopes: &MemoryScopes,
            sink: Arc<dyn EventSink>,
        ) -> Engine {
            let clock: Arc<dyn Clock> = Arc::new(ManualClock::new(Timestamp::from_millis(1_000)));
            let mut engine = Engine::new();
            let module = memory_module(MemoryLevel::User, Arc::clone(store), scopes.clone(), sink, clock);
            let _registered =
                engine.register_static_module(memory_module_name(MemoryLevel::User), Arc::new(module));
            engine
        }

        /// Scenario « un index d'hôte sans aucun type de rig » (the level side, through the public surface only): the
        /// `search` of a Memory level answers with the identifier of the port implementation and the store's title.
        #[test]
        fn a_memory_level_answers_through_a_host_implementat_without_rig() {
            let store = Arc::new(InMemoryMemoryStore::new());
            store_note(&store);
            let scopes = scopes_with(SemanticIndex::new(Arc::new(HostSearch::new(&[(0.9, "note")]))));
            let engine = user_engine(&store, &scopes, Arc::new(NullSink::new()));
            let hits: Array = engine
                .eval("memory_user::search(\"projet\", 3)")
                .expect("the search through the host port should succeed");
            let first = hits.first().expect("the port should have returned a hit");
            let hit = first
                .clone()
                .try_cast::<rhai::Map>()
                .expect("each search hit is a map");
            let id: String = hit
                .get("id")
                .expect("the hit should carry an identifier")
                .clone()
                .into_string()
                .expect("the identifier is text");
            assert_eq!(id, "note");
            let title: String = hit
                .get("title")
                .expect("the hit should carry the stored title")
                .clone()
                .into_string()
                .expect("the title is text");
            assert_eq!(title, "vieux projet");
        }

        /// Scenario « une panne du port nomme son message, jamais la requête », seen from outside: the failure of a
        /// host port reaches the caller with the host message and without the query, and emits no event at all.
        #[test]
        fn a_port_failure_surfaces_its_message_and_never_the_query() {
            let store = Arc::new(InMemoryMemoryStore::new());
            store_note(&store);
            let sink = Arc::new(RecordingSink::new());
            let sink_typed: Arc<RecordingSink> = Arc::clone(&sink);
            let sink_dyn: Arc<dyn EventSink> = sink_typed;
            let scopes = scopes_with(SemanticIndex::new(Arc::new(DownSearch {
                message: "the backend is unavailable".to_owned(),
            })));
            let engine = user_engine(&store, &scopes, sink_dyn);
            let failure = engine
                .eval::<Array>("memory_user::search(\"secret-search-query\", 3)")
                .expect_err("a failing port must fail the search");
            let text = failure.to_string();
            assert!(
                text.contains("the backend is unavailable"),
                "the failure should carry the host message: {text}"
            );
            assert!(
                !text.contains("secret-search-query"),
                "the failure must not carry the query: {text}"
            );
            assert!(
                sink.events().is_empty(),
                "a search emits no event, so no event can carry the query"
            );
        }

        /// Scenario « un index d'hôte sans aucun type de rig » (the tool side): the typed `search` of the `SkillTool`
        /// answers through the same synchronous port, naming no rig type on the way.
        #[tokio::test(flavor = "multi_thread")]
        async fn the_skill_tool_answers_through_a_host_implementat_without_rig() {
            let presented = vec![(
                "ops".to_owned(),
                Skill::new(
                    "deploy".to_owned(),
                    "Deploy to prod".to_owned(),
                    "Run the rollout".to_owned(),
                )
                .expect("a valid skill"),
            )];
            let builtin =
                builtin_rhai_pad_skill(&ScratchpadLimits::new()).expect("the built-in skill builds");
            let context = ToolsetContext::new("site".to_owned(), ContextLevel::Shared)
                .expect("a context name")
                .resolve(Vec::<(String, String, serde_json::Value)>::new())
                .expect("the context resolves");
            let session = SessionMeta::new(
                "main".to_owned(),
                "2026-12-02T09:00:00Z".to_owned(),
                Vec::new(),
                Vec::new(),
                None,
            );
            let tool = SkillTool::new(
                presented,
                builtin,
                context,
                session,
                8_000,
                Arc::new(Redactor::new()),
            )
            .expect("the tool builds")
            .with_semantic_index(SemanticIndex::new(Arc::new(HostSearch::new(&[(0.9, "deploy")]))));
            let answer = tool
                .search("deployment", NonZeroUsize::new(3).expect("three is non-zero"))
                .await
                .expect("the search through the host port should succeed");
            assert!(
                answer.contains("deploy") && answer.contains("Deploy to prod"),
                "the port answer should name the closest skill: {answer}"
            );
            let index = SemanticIndex::new(Arc::new(HostSearch::new(&[(0.9, "note")])));
            let hits: Vec<SemanticHit> = index
                .search("projet", NonZeroUsize::new(3).expect("three is non-zero"))
                .expect("the index over the public port should answer");
            let hit = hits.first().expect("the known pair should come back as a hit");
            assert_eq!(
                hit.id(),
                "note",
                "the port's pair arrives as the library's `SemanticHit`, not as a port tuple: {hit:?}"
            );
            assert_eq!(
                hit.score().total_cmp(&0.9),
                std::cmp::Ordering::Equal,
                "the score of the known pair is carried by the library's hit type"
            );
        }
    }
}
