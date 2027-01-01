//! Scenario « un hôte branche les images d'outils » (`src/session/image.sdd`), exercised through the public
//! surface only: one `TurnImageCollector` given to `McpEnv` (the role mounted by `mcp_module`) and to
//! `TurnConfig`, a profile that sees and an image port. When the model calls, through the script, a tool
//! whose `call_tool_with_images` renders an image, the next request carries its bytes; without an image
//! port (a delegated sub-agent), the result carries `(images non visibles par ce modèle)`. A host that
//! gives the collector to `McpEnv` alone shows nothing.

// The harness denies `unused_crate_dependencies`, which also checks the externs of this test crate: every
// direct dependency is named here, the way `src/lib.rs` does for the library. Optional ones follow the same
// feature gates (the pattern of `tests/semantic_port.rs`).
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
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{Value, json};

    use lymaille::{
        AgentRef, Budget, CancelHandle, ContextError, ContextResult, DefaultStrategy, Digest, EventSink,
        History, ImageData, ImageMediaType, ImageRef, ImageStore, InMemoryStore, InferenceRequest,
        InferenceResponse, ManualClock, McpConnector, McpEnv, McpError, McpLister, McpRetryPolicy, McpTool,
        Message, ModelProfile, ModelSnapshot, Outcome, Presentation, RHAI_PAD_TOOL, RecordingSink, Redactor,
        ReplayMode, Scratchpad, ScratchpadEngine, ScratchpadLimits, ScriptedProvider, SegmentContext,
        SessionError, SessionId, SessionResult, SessionState, Summarizer, Timestamp, ToolCall, TurnConfig,
        TurnImageCollector, TurnRunner, mcp_module,
    };

    // --- doubles -------------------------------------------------------------------------------------------------

    /// A provider that never answers a compaction: no turn of this test compacts.
    struct UnusedSummarizer;

    impl Summarizer for UnusedSummarizer {
        fn summarize(
            &self,
            _transcript: &str,
            _digest: Option<&Digest>,
        ) -> impl Future<Output = ContextResult<String>> + Send {
            std::future::ready(Err(ContextError::Summarizer(
                "no turn of these tests compacts".to_owned(),
            )))
        }
    }

    /// One image as the store holds it: its media type and its bytes.
    type StoredImage = (ImageMediaType, Vec<u8>);

    /// An image store that records every put and reads back what it holds.
    #[derive(Default)]
    struct RecordingImageStore {
        puts: AtomicUsize,
        by_id: Mutex<BTreeMap<String, StoredImage>>,
    }

    impl RecordingImageStore {
        /// The number of images the port stored.
        fn put_count(&self) -> usize {
            self.puts.load(Ordering::SeqCst)
        }

        /// What the store holds under `id`, when it holds it.
        fn stored(&self, id: &str) -> Option<StoredImage> {
            self.by_id
                .lock()
                .expect("the test store lock is not poisoned")
                .get(id)
                .cloned()
        }
    }

    impl ImageStore for RecordingImageStore {
        fn put(
            &self,
            _session: &SessionId,
            image: &ImageData,
        ) -> impl Future<Output = SessionResult<ImageRef>> + Send {
            let id = format!("img-{}", self.puts.fetch_add(1, Ordering::SeqCst));
            let size = u64::try_from(image.bytes().len()).expect("a test size fits in 64 bits");
            let _replaced = self
                .by_id
                .lock()
                .expect("the test store lock is not poisoned")
                .insert(id.clone(), (image.media_type(), image.bytes().to_vec()));
            std::future::ready(Ok(ImageRef::new(id, image.media_type(), size)))
        }

        fn get(
            &self,
            _session: &SessionId,
            image: &ImageRef,
        ) -> impl Future<Output = SessionResult<Vec<u8>>> + Send {
            self.by_id
                .lock()
                .expect("the test store lock is not poisoned")
                .get(image.id())
                .map(|(_media_type, bytes)| bytes.clone())
                .map_or_else(
                    || {
                        std::future::ready(Err(SessionError::Store(
                            "the test store does not hold this image".to_owned(),
                        )))
                    },
                    |bytes| std::future::ready(Ok(bytes)),
                )
        }
    }

    /// A connector whose `shot` tool renders a value with its `[image …]` line and one PNG image apart from it,
    /// the way an MCP server rendering a capture answers. A call through `call_tool` gives a marker value the
    /// tests refuse: the bridge must read the images through `call_tool_with_images`.
    struct RenderingConnector {
        images: Vec<ImageData>,
    }

    impl RenderingConnector {
        /// A connector rendering `images` from its single tool.
        fn new(images: Vec<ImageData>) -> Self {
            Self { images }
        }
    }

    impl McpLister for RenderingConnector {
        fn list_tools(&self) -> impl Future<Output = Result<Vec<McpTool>, McpError>> + Send {
            std::future::ready(Ok(vec![McpTool::new(
                "shot",
                "Renders a picture.",
                json!({"type": "object"}),
            )]))
        }
    }

    impl McpConnector for RenderingConnector {
        fn call_tool(
            &self,
            _name: &str,
            _arguments: &Value,
        ) -> impl Future<Output = Result<Value, McpError>> + Send {
            std::future::ready(Ok(
                json!({"wrong": "the bridge must call `call_tool_with_images`"}),
            ))
        }

        fn call_tool_with_images(
            &self,
            _name: &str,
            _arguments: &Value,
        ) -> impl Future<Output = Result<(Value, Vec<ImageData>), McpError>> + Send {
            std::future::ready(Ok((rendered_value(), self.images.clone())))
        }

        fn reconnect(&self) -> impl Future<Output = ()> + Send {
            std::future::ready(())
        }
    }

    // --- fixtures --------------------------------------------------------------------------------------------------

    /// The bytes of a small PNG: its signature followed by a payload.
    fn png() -> Vec<u8> {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.extend_from_slice(b"a capture");
        bytes
    }

    fn png_image() -> ImageData {
        ImageData::new(ImageMediaType::Png, png())
    }

    /// The value the `shot` tool renders: a text followed by one `[image …]` line per rendered image.
    fn rendered_value() -> Value {
        json!(format!(
            "capture saved\n[image image/png, {} octets]",
            png().len()
        ))
    }

    /// The trio the tests share: the runner of one session, its image store and its provider.
    type Rig = (
        TurnRunner<Arc<ScriptedProvider>, DefaultStrategy<UnusedSummarizer>, InMemoryStore>,
        Arc<RecordingImageStore>,
        Arc<ScriptedProvider>,
    );

    /// The provider of the tests: the first response calls, through the script, the tool whose
    /// `call_tool_with_images` renders one PNG image; the second answers a fixed text.
    fn scripted_provider() -> Arc<ScriptedProvider> {
        Arc::new(ScriptedProvider::new(vec![
            Ok(InferenceResponse::new(
                Message::assistant(
                    "je regarde",
                    None,
                    vec![ToolCall::new(
                        "c1",
                        RHAI_PAD_TOOL,
                        json!({"script": "grafana::shot(#{})"}),
                    )],
                ),
                None,
            )),
            Ok(InferenceResponse::new(
                Message::assistant("bonjour", None, Vec::new()),
                None,
            )),
        ]))
    }

    /// Assembles the runner of one session over the public surface only: a profile that sees, an image port
    /// when `port` is given, and one `TurnImageCollector` always given to `McpEnv`, and given to `TurnConfig`
    /// when `turn_collector` is set.
    async fn assemble(session: &'static str, port: bool, turn_collector: bool) -> Rig {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = scripted_provider();
        let connector = Arc::new(RenderingConnector::new(vec![png_image()]));
        let sink = Arc::new(RecordingSink::new());
        let recording: Arc<RecordingSink> = Arc::clone(&sink);
        let mcp_sink: Arc<dyn EventSink> = recording;
        let env = McpEnv::new(
            Arc::new(Redactor::new()),
            mcp_sink,
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            SessionId::new(session).expect("a session identifier"),
            McpRetryPolicy::default(),
        )
        .with_image_collector(Arc::clone(&collector));
        let module = mcp_module("grafana", Arc::clone(&connector), env)
            .await
            .expect("the module of the scripted server builds");
        #[expect(
            clippy::result_large_err,
            reason = "`ScratchpadError` does not exceed the 128-byte threshold when measured exactly inside the \
                      crate, whose own registration closures pass this lint; this external test crate sees only \
                      clippy's overestimating approximation of the type (192 bytes), so the lint fires on the \
                      approximation alone"
        )]
        let engine = ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
            .with_registration(move |engine| {
                let _registered = engine.register_static_module("grafana", Arc::new(module));
                Ok(())
            })
            .build()
            .expect("the engine must build");
        let profile = ModelProfile::new("profile-a".to_owned(), "prov".to_owned(), "model".to_owned())
            .with_context_size(100_000)
            .with_vision(true)
            .resolve(None)
            .expect("the profile resolves");
        let context = SegmentContext::new(
            "system prompt",
            Vec::new(),
            ModelSnapshot::new("model", ReplayMode::None),
        );
        let plain: Arc<RecordingSink> = Arc::clone(&sink);
        let events: Arc<dyn EventSink> = plain;
        let mut config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            events,
            CancelHandle::new(),
            Budget::new(100_000, 100, 1_000, 1_000),
        );
        if port {
            config = config.with_image_store(Arc::clone(&images));
        }
        if turn_collector {
            config = config.with_image_collector(Arc::clone(&collector));
        }
        let runner = TurnRunner::new(
            Arc::clone(&provider),
            DefaultStrategy::new(UnusedSummarizer, ReplayMode::None),
            profile,
            context,
            Scratchpad::new(Arc::new(engine)),
            InMemoryStore::new(),
            SessionState::new(
                SessionId::new(session).expect("a session identifier"),
                AgentRef::new("main-agent", "fp-1"),
                "ctx",
                BTreeMap::new(),
                Timestamp::from_millis(0),
            ),
            config,
        );
        (runner, images, provider)
    }

    /// The content and the references of the last user message of a history that carries image references.
    fn last_image_user(history: &History) -> (String, Vec<ImageRef>) {
        history
            .messages()
            .iter()
            .rev()
            .find_map(|message| {
                let Message::User {
                    content,
                    images: references,
                    ..
                } = message
                else {
                    return None;
                };
                (!references.is_empty()).then(|| (content.clone(), references.clone()))
            })
            .expect("the history must hold the image message")
    }

    /// The content of the first tool result of a history.
    fn tool_result_content(history: &History) -> String {
        history
            .messages()
            .iter()
            .find_map(|message| {
                let Message::ToolResult { content, .. } = message else {
                    return None;
                };
                Some(content.clone())
            })
            .expect("the history must hold the tool result")
    }

    /// The image bytes carried by a request, flattened over its messages.
    fn request_bytes(request: &InferenceRequest) -> Vec<Vec<u8>> {
        request
            .images()
            .iter()
            .flatten()
            .map(|image| image.bytes().to_vec())
            .collect()
    }

    // --- scenarios -----------------------------------------------------------------------------------------------

    // Scenario (src/session/image.sdd): un hôte branche les images d'outils — la seule API publique de la
    // crate : un même TurnImageCollector donné à McpEnv et à TurnConfig, un profil qui voit, un port
    // d'images ; quand le modèle appelle, par le script, un tool dont call_tool_with_images rend une image,
    // la requête suivante porte les octets.
    #[tokio::test(flavor = "multi_thread")]
    async fn the_host_wires_the_tool_images_through_the_public_api() {
        let (mut runner, images, provider) = assemble("s-tool-public", true, true).await;

        let output = runner
            .run_turn("regarde", &CancelHandle::new())
            .await
            .expect("the turn must succeed");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn ends valid: the image reaches the model and the answer follows"
        );
        assert_eq!(
            images.put_count(),
            1,
            "the image is stored exactly once by the port"
        );
        let (_media_type, stored_bytes) = images
            .stored("img-0")
            .expect("the store must have received the image");
        assert_eq!(stored_bytes, png(), "the store receives the bytes of the image");

        // Le message d'accompagnement suit les résultats d'outils et porte sa référence.
        let history = runner.state().history();
        let (content, references) = last_image_user(history);
        assert_eq!(
            content, "[images rendues par les outils]",
            "the accompanying message carries the fixed text of the Scenario"
        );
        assert_eq!(references.len(), 1, "the message carries exactly one reference");
        assert_eq!(
            references[0].id(),
            "img-0",
            "the reference is the one the port gave"
        );
        let tool_result_at = history
            .messages()
            .iter()
            .rposition(|message| matches!(message, Message::ToolResult { .. }))
            .expect("the history must hold the tool result");
        let accompanying_at = history
            .messages()
            .iter()
            .rposition(|message| matches!(message, Message::User { .. }))
            .expect("the history must hold the accompanying message");
        assert_eq!(
            accompanying_at,
            tool_result_at.saturating_add(1),
            "the accompanying message follows the results of the tools, never between a call and its result"
        );

        // La requête suivante porte les octets.
        let requests = provider.requests();
        assert_eq!(requests.len(), 2, "the tool call is followed by the final answer");
        assert_eq!(
            request_bytes(&requests[1]),
            vec![png()],
            "the next request carries the bytes of the image"
        );
        assert!(
            request_bytes(&requests[0]).is_empty(),
            "the first request carries no byte: the image joined the turn after the call"
        );
    }

    // Scenario (src/session/image.sdd): un hôte branche les images d'outils — sans port d'images (sous-agent
    // délégué), le résultat porte `(images non visibles par ce modèle)`.
    #[tokio::test(flavor = "multi_thread")]
    async fn without_an_image_port_the_result_says_the_images_are_not_visible() {
        let (mut runner, images, provider) = assemble("s-tool-nopublic", false, true).await;

        let output = runner
            .run_turn("regarde", &CancelHandle::new())
            .await
            .expect("the turn continues: nothing is stored nor sent");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn continues and ends valid"
        );
        assert_eq!(images.put_count(), 0, "nothing is stored without an image port");

        // Le résultat porte la ligne `(images non visibles par ce modèle)` après la ligne `[image …]` du tool.
        let result = tool_result_content(runner.state().history());
        assert!(
            result.contains("[image image/png"),
            "the result keeps the image line the tool wrote: {result}"
        );
        assert!(
            result.contains("(images non visibles par ce mod\u{e8}le)"),
            "the result carries the invisible note: {result}"
        );

        // Rien n'est envoyé : aucun octet, aucun message d'accompagnement.
        for request in &provider.requests() {
            assert!(
                request_bytes(request).is_empty(),
                "no image byte enters any request without an image port"
            );
        }
        assert!(
            !runner.state().history().messages().iter().any(|message| {
                matches!(message, Message::User { images: carried, .. } if !carried.is_empty())
            }),
            "no accompanying message is added without an image port"
        );
    }

    // Scenario (src/session/image.sdd): un hôte branche les images d'outils — un hôte qui ne donne le
    // collecteur qu'à McpEnv ne montre rien.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_collector_given_only_to_mcp_env_shows_nothing() {
        let (mut runner, images, provider) = assemble("s-tool-mcp-only", true, false).await;

        let output = runner
            .run_turn("regarde", &CancelHandle::new())
            .await
            .expect("the turn must succeed");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn ends valid: the value still reaches the script and the model"
        );
        assert_eq!(
            images.put_count(),
            0,
            "nothing is stored: the turn never drains the collector"
        );
        for request in &provider.requests() {
            assert!(
                request_bytes(request).is_empty(),
                "no image byte enters any request when the turn holds no collector"
            );
        }
        assert!(
            !runner.state().history().messages().iter().any(|message| {
                matches!(message, Message::User { images: carried, .. } if !carried.is_empty())
            }),
            "no accompanying message is added when the turn holds no collector"
        );
    }
}
