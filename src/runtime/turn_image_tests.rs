//! Tests of the turn with images: the Scenarios « deux tours puis la mention », « une image refusée par le
//! fournisseur ne bloque pas » and « un appel d'outil ne chasse pas l'image », and the image Musts of the request
//! construction of `src/session/image.sdd` (the failed read-back, the estimation), through `TurnRunner`
//! (`src/runtime/turn.sdd`). The Scenarios of the images the tools render (« une image rendue par un outil
//! atteint le modèle », « le modèle ne voit pas », « trop d'images en un tour », « textes et cas limites des
//! images d'outils ») are tested at the end of this file.

mod tests {
    use std::collections::BTreeMap;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{Value, json};

    use super::super::{RHAI_PAD_TOOL, TurnConfig, TurnRunner, context_chars, messages_chars};
    use crate::agents::{
        ErrorClass, InferenceError, InferenceProvider, InferenceRequest, InferenceResponse, ModelProfile,
        ScriptedProvider,
    };
    use crate::clock::{ManualClock, Timestamp};
    use crate::context::{
        Budget, ContextError, ContextResult, DefaultStrategy, Digest, ReplayMode, Summarizer, estimate_tokens,
    };
    use crate::scratchpad::{Presentation, Scratchpad, ScratchpadEngine, ScratchpadLimits};
    use crate::session::image::TurnImageCollector;
    use crate::session::{
        AgentRef, BoundaryKind, CancelHandle, EventKind, EventSink, History, IMAGE_UNAVAILABLE_MENTION,
        ImageData, ImageError, ImageMediaType, ImageRef, ImageStore, InMemoryStore, MAX_IMAGE_BYTES, Message,
        ModelSnapshot, NativeTool, Outcome, RecordingSink, Redactor, SegmentContext, SessionError, SessionId,
        SessionResult, SessionState, ToolCall,
    };

    // --- doubles -------------------------------------------------------------------------------------------------

    /// What the recording store keeps of each put: the declared media type and the bytes.
    type StoredImage = (ImageMediaType, Vec<u8>);

    /// The trio the tests share: the runner of one session, the event sink it writes to, and the provider call counter.
    type Rig = (
        TurnRunner<CountingProvider, DefaultStrategy<UnusedSummarizer>, InMemoryStore>,
        Arc<RecordingSink>,
        Arc<AtomicUsize>,
    );

    /// The runner of one session with any provider, and the event sink it writes to.
    type Assembled<P> = (
        TurnRunner<P, DefaultStrategy<UnusedSummarizer>, InMemoryStore>,
        Arc<RecordingSink>,
    );

    /// The runner of the admission scenario, with a summarizer that counts its calls, and the event sink it writes to.
    type Admission<P> = (
        TurnRunner<P, DefaultStrategy<FixedSummarizer>, InMemoryStore>,
        Arc<RecordingSink>,
    );

    /// A provider that answers a fixed text and counts its calls.
    struct CountingProvider {
        calls: Arc<AtomicUsize>,
    }

    impl InferenceProvider for CountingProvider {
        fn complete(
            &self,
            _request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            let _call = self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Ok(InferenceResponse::new(
                Message::assistant("bonjour", None, Vec::new()),
                None,
            )))
        }
    }

    /// A summarizer that fails the turn if it is ever called: no turn of these tests compacts.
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

    /// A summarizer that answers a fixed summary and counts its calls: the compaction the admission runs must be the
    /// only one, and it must succeed.
    struct FixedSummarizer {
        calls: Arc<AtomicUsize>,
    }

    impl Summarizer for FixedSummarizer {
        fn summarize(
            &self,
            _transcript: &str,
            _digest: Option<&Digest>,
        ) -> impl Future<Output = ContextResult<String>> + Send {
            let _call = self.calls.fetch_add(1, Ordering::SeqCst);
            std::future::ready(Ok("session summary here".to_owned()))
        }
    }

    /// An image store that records every put and reads back what it holds, unless `fail_reads` is set.
    #[derive(Default)]
    struct RecordingImageStore {
        puts: AtomicUsize,
        by_id: Mutex<BTreeMap<String, StoredImage>>,
        fail_reads: bool,
    }

    impl RecordingImageStore {
        fn put_count(&self) -> usize {
            self.puts.load(Ordering::SeqCst)
        }

        /// A store whose reads always fail: the read-back of the turn must then carry the unavailable mention.
        fn failing_reads() -> Self {
            Self {
                fail_reads: true,
                ..Self::default()
            }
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
            if self.fail_reads {
                return std::future::ready(Err(SessionError::Store(
                    "the test store fails its reads".to_owned(),
                )));
            }
            match self.stored(image.id()) {
                Some((_media_type, bytes)) => std::future::ready(Ok(bytes)),
                None => std::future::ready(Err(SessionError::Store(
                    "the test store does not hold this image".to_owned(),
                ))),
            }
        }
    }

    /// A provider that records every request it receives and answers a fixed text without usage.
    struct RequestRecorder {
        requests: Arc<Mutex<Vec<InferenceRequest>>>,
    }

    impl InferenceProvider for RequestRecorder {
        fn complete(
            &self,
            request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            self.requests
                .lock()
                .expect("the test recorder lock is not poisoned")
                .push(request);
            std::future::ready(Ok(InferenceResponse::new(
                Message::assistant("bonjour", None, Vec::new()),
                None,
            )))
        }
    }

    /// A provider that records every request and fails every request that carries image bytes: the turn that submits
    /// an image fails, and the request of the next one must carry no byte anymore.
    struct ImageRefusingProvider {
        requests: Arc<Mutex<Vec<InferenceRequest>>>,
    }

    impl InferenceProvider for ImageRefusingProvider {
        fn complete(
            &self,
            request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            let carries_image = request.images().iter().any(|bytes| !bytes.is_empty());
            self.requests
                .lock()
                .expect("the test recorder lock is not poisoned")
                .push(request);
            if carries_image {
                return std::future::ready(Err(InferenceError::new(
                    ErrorClass::Permanent,
                    "the provider refuses every request that carries an image".to_owned(),
                )));
            }
            std::future::ready(Ok(InferenceResponse::new(
                Message::assistant("bonjour", None, Vec::new()),
                None,
            )))
        }
    }

    /// A provider that records every request: its first call answers a text with a `rhai_pad` tool call, every later
    /// call answers a fixed text.
    struct ToolThenTextProvider {
        requests: Arc<Mutex<Vec<InferenceRequest>>>,
        calls: AtomicUsize,
    }

    impl InferenceProvider for ToolThenTextProvider {
        fn complete(
            &self,
            request: InferenceRequest,
        ) -> impl Future<Output = Result<InferenceResponse, InferenceError>> + Send {
            self.requests
                .lock()
                .expect("the test recorder lock is not poisoned")
                .push(request);
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let message = if call == 0 {
                Message::assistant(
                    "je regarde",
                    None,
                    vec![ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "1"}))],
                )
            } else {
                Message::assistant("bonjour", None, Vec::new())
            };
            std::future::ready(Ok(InferenceResponse::new(message, None)))
        }
    }

    // --- assembly ------------------------------------------------------------------------------------------------

    /// The bytes of a small PNG: its signature followed by a payload.
    fn png() -> Vec<u8> {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.extend_from_slice(b"a capture");
        bytes
    }

    fn png_image() -> ImageData {
        ImageData::new(ImageMediaType::Png, png())
    }

    /// The state of one test session.
    fn test_state(session: &'static str) -> SessionState {
        SessionState::new(
            SessionId::new(session).expect("a session identifier"),
            AgentRef::new("main-agent", "fp-1"),
            "ctx",
            BTreeMap::new(),
            Timestamp::from_millis(0),
        )
    }

    /// The image wiring of one test session: whether the profile declares `vision`, the image port when one is
    /// given, and the collector the tools render into when the session's tools render images.
    struct ImageWiring {
        vision: bool,
        image_store: Option<Arc<RecordingImageStore>>,
        tool_collector: Option<Arc<TurnImageCollector>>,
    }

    impl ImageWiring {
        /// The wiring of a session whose tools render no image: a profile that declares `vision` or not, and the
        /// image port when one is given.
        fn plain(vision: bool, image_store: Option<Arc<RecordingImageStore>>) -> Self {
            Self {
                vision,
                image_store,
                tool_collector: None,
            }
        }
    }

    /// Assembles a runner of one session with a given provider: a profile that declares `vision`, and an image port
    /// when one is given. The test keeps the sink shared with the runner.
    fn assemble_with<P: InferenceProvider>(
        session: &'static str,
        vision: bool,
        image_store: Option<Arc<RecordingImageStore>>,
        provider: P,
    ) -> Assembled<P> {
        let sink = Arc::new(RecordingSink::new());
        assemble_on(
            sink,
            test_state(session),
            ImageWiring::plain(vision, image_store),
            provider,
        )
    }

    /// Assembles a runner of one session whose tools render images: the collector the bridge feeds and the turn
    /// drains, over a profile that declares `vision` or not, and an image port when one is given.
    fn assemble_tools<P: InferenceProvider>(
        session: &'static str,
        vision: bool,
        image_store: Option<Arc<RecordingImageStore>>,
        collector: Arc<TurnImageCollector>,
        provider: P,
    ) -> Assembled<P> {
        let sink = Arc::new(RecordingSink::new());
        assemble_on(
            sink,
            test_state(session),
            ImageWiring {
                vision,
                image_store,
                tool_collector: Some(collector),
            },
            provider,
        )
    }

    /// The `render()` function of a module: it deposits an image in the collector the way the synchronous bridge of
    /// the modules does, and gives back the value the script renders.
    fn deposit_capture(rendering: &TurnImageCollector) -> &'static str {
        rendering.push(png_image());
        "capture saved"
    }

    /// Assembles a runner whose engine holds the `render()` function of a module that renders images: a profile that
    /// sees, an image port, and the collector the function deposits into. The test keeps the sink shared with the
    /// runner (`src/runtime/turn.sdd`, scenario « une image rendue hors tour n'atteint pas le tour suivant »).
    fn assemble_module_renderer<P: InferenceProvider>(
        session: &'static str,
        image_store: Arc<RecordingImageStore>,
        collector: Arc<TurnImageCollector>,
        provider: P,
    ) -> Assembled<P> {
        let rendering = Arc::clone(&collector);
        let engine = ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
            .with_registration(move |engine| {
                let _render = engine.register_fn("render", move || deposit_capture(&rendering));
                Ok(())
            })
            .build()
            .expect("the engine must build");
        let sink = Arc::new(RecordingSink::new());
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
        let config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            events,
            CancelHandle::new(),
            Budget::new(100_000, 100, 1_000, 1_000),
        )
        .with_image_store(image_store)
        .with_image_collector(collector);
        let strategy = DefaultStrategy::new(UnusedSummarizer, ReplayMode::None);
        let runner = TurnRunner::new(
            provider,
            strategy,
            profile,
            context,
            Scratchpad::new(Arc::new(engine)),
            InMemoryStore::new(),
            test_state(session),
            config,
        );
        (runner, sink)
    }

    /// Assembles a runner that takes over `state` — a session resumed under another profile — with a profile that
    /// declares `vision`, and an image port when one is given. The runner writes to the sink it is given.
    fn assemble_on<P: InferenceProvider>(
        sink: Arc<RecordingSink>,
        state: SessionState,
        wiring: ImageWiring,
        provider: P,
    ) -> Assembled<P> {
        let profile = ModelProfile::new("profile-a".to_owned(), "prov".to_owned(), "model".to_owned())
            .with_context_size(100_000)
            .with_vision(wiring.vision)
            .resolve(None)
            .expect("the profile resolves");
        let context = SegmentContext::new(
            "system prompt",
            Vec::new(),
            ModelSnapshot::new("model", ReplayMode::None),
        );
        let engine = ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
            .build()
            .expect("the engine must build");
        let plain: Arc<RecordingSink> = Arc::clone(&sink);
        let events: Arc<dyn EventSink> = plain;
        let mut config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            events,
            CancelHandle::new(),
            Budget::new(100_000, 100, 1000, 1000),
        );
        if let Some(store) = wiring.image_store {
            config = config.with_image_store(store);
        }
        if let Some(collector) = wiring.tool_collector {
            config = config.with_image_collector(collector);
        }
        let strategy = DefaultStrategy::new(UnusedSummarizer, ReplayMode::None);
        let runner = TurnRunner::new(
            provider,
            strategy,
            profile,
            context,
            Scratchpad::new(Arc::new(engine)),
            InMemoryStore::new(),
            state,
            config,
        );
        (runner, sink)
    }

    /// Assembles a runner of one session with the counting provider: the test keeps the sink and the call counter.
    fn assemble(session: &'static str, vision: bool, image_store: Option<Arc<RecordingImageStore>>) -> Rig {
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = CountingProvider {
            calls: Arc::clone(&calls),
        };
        let (runner, sink) = assemble_with(session, vision, image_store, provider);
        (runner, sink, calls)
    }

    /// Assembles a runner for the admission scenario: a budget with a narrow room (compaction boundary at 2000
    /// tokens), a summarizer that succeeds and counts its calls, over a `state` whose history already fills part of
    /// the window. The profile sees and the port stores.
    fn assemble_admission<P: InferenceProvider>(
        state: SessionState,
        image_store: Arc<RecordingImageStore>,
        summarizer_calls: Arc<AtomicUsize>,
        provider: P,
    ) -> Admission<P> {
        let sink = Arc::new(RecordingSink::new());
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
        let engine = ScratchpadEngine::builder(ScratchpadLimits::new(), Presentation::new())
            .build()
            .expect("the engine must build");
        let plain: Arc<RecordingSink> = Arc::clone(&sink);
        let events: Arc<dyn EventSink> = plain;
        let config = TurnConfig::new(
            Arc::new(ManualClock::new(Timestamp::from_millis(0))),
            Redactor::new(),
            events,
            CancelHandle::new(),
            Budget::new(4_500, 100, 1_000, 1_000),
        )
        .with_image_store(image_store);
        let strategy = DefaultStrategy::new(
            FixedSummarizer {
                calls: summarizer_calls,
            },
            ReplayMode::None,
        );
        let runner = TurnRunner::new(
            provider,
            strategy,
            profile,
            context,
            Scratchpad::new(Arc::new(engine)),
            InMemoryStore::new(),
            state,
            config,
        );
        (runner, sink)
    }

    // --- scenarios -----------------------------------------------------------------------------------------------

    // Scenario (src/session/image.sdd): un tour avec image. L'image est rangée par le port et le message de
    // l'historique porte sa référence ; la requête au fournisseur portant les octets est couverte par
    // `two_turns_then_the_request_carries_no_more_the_bytes`.
    #[tokio::test]
    async fn a_turn_with_an_image_stores_it_and_references_it_in_the_history() {
        let images = Arc::new(RecordingImageStore::default());
        let (mut runner, _sink, calls) = assemble("s-turn-image", true, Some(Arc::clone(&images)));
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("the turn with a valid image must succeed");

        assert_eq!(output.outcome(), Outcome::Valid, "the turn must end valid");
        assert_eq!(calls.load(Ordering::SeqCst), 1, "the model must be called once");
        assert_eq!(images.put_count(), 1, "the image must be stored exactly once");
        let (media_type, bytes) = images
            .stored("img-0")
            .expect("the store must have received the image");
        assert_eq!(
            media_type,
            ImageMediaType::Png,
            "the store receives the declared media type"
        );
        assert_eq!(bytes, png(), "the store receives the bytes of the image");

        let user = runner
            .state()
            .history()
            .messages()
            .iter()
            .find_map(|message| match message {
                Message::User {
                    content,
                    images: references,
                    ..
                } => Some((content, references)),
                Message::System { .. }
                | Message::Assistant { .. }
                | Message::ToolResult { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .expect("the history must hold the user message");
        let (content, references) = user;
        assert_eq!(content, "regarde cette capture", "the message carries the text");
        assert_eq!(references.len(), 1, "the message carries exactly one reference");
        assert_eq!(
            references[0].id(),
            "img-0",
            "the reference is the one the port gave the image"
        );
        assert_eq!(
            references[0].media_type(),
            ImageMediaType::Png,
            "the reference keeps the media type"
        );
        assert_eq!(
            references[0].bytes(),
            u64::try_from(png().len()).expect("a test size fits in 64 bits"),
            "the reference keeps the size of the image"
        );
    }

    /// Runs a refused submission: the model is never called, the store never receives an image, no event is emitted
    /// and the session is left untouched (Scenario: refus avant tout appel).
    async fn assert_refused(
        session: &'static str,
        vision: bool,
        with_store: bool,
        image: ImageData,
        expected: ImageError,
    ) {
        let images = Arc::new(RecordingImageStore::default());
        let image_store = with_store.then(|| Arc::clone(&images));
        let (mut runner, sink, calls) = assemble(session, vision, image_store);
        let before = runner.state().history().clone();
        let cancel = CancelHandle::new();
        let result = runner
            .run_turn_with_images("regarde cette capture", vec![image], &cancel)
            .await;
        let refusal = match result {
            Err(SessionError::Image(refusal)) => refusal,
            Ok(_) => panic!("the submission must be refused, but the turn succeeded"),
            Err(other) => {
                panic!("the submission must be refused with an image error, got another error: {other}")
            }
        };
        assert_eq!(refusal, expected, "each refusal keeps its identifier");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "a refusal happens before any model call"
        );
        assert_eq!(images.put_count(), 0, "a refusal happens before any storing");
        assert!(sink.events().is_empty(), "a refusal happens before any event");
        assert_eq!(
            runner.state().history(),
            &before,
            "a refusal leaves the session untouched"
        );
    }

    // Scenario (src/session/image.sdd): refus avant tout appel — un profil sans vision.
    #[tokio::test]
    async fn a_profile_without_vision_refuses_before_any_call() {
        assert_refused(
            "s-no-vision",
            false,
            true,
            png_image(),
            ImageError::VisionNotDeclared,
        )
        .await;
    }

    // Scenario (src/session/image.sdd): refus avant tout appel — un hôte sans port.
    #[tokio::test]
    async fn a_host_without_a_store_refuses_before_any_call() {
        assert_refused(
            "s-no-store",
            true,
            false,
            png_image(),
            ImageError::StoreUnavailable,
        )
        .await;
    }

    // Scenario (src/session/image.sdd): refus avant tout appel — une image de 4 Mio et un octet.
    #[tokio::test]
    async fn an_image_of_four_mio_and_one_byte_is_refused() {
        let mut bytes = png();
        bytes.resize(MAX_IMAGE_BYTES + 1, 0);
        assert_refused(
            "s-too-large",
            true,
            true,
            ImageData::new(ImageMediaType::Png, bytes),
            ImageError::TooLarge,
        )
        .await;
    }

    // Scenario (src/session/image.sdd): refus avant tout appel — des octets JPEG déclarés PNG.
    #[tokio::test]
    async fn jpeg_bytes_declared_png_are_refused() {
        let bytes = b"\xff\xd8\xffjpeg bytes that are not png".to_vec();
        assert_refused(
            "s-mismatch",
            true,
            true,
            ImageData::new(ImageMediaType::Png, bytes),
            ImageError::MediaTypeMismatch,
        )
        .await;
    }

    // Must (src/runtime/turn.sdd) : `TurnRunner::check_images` passe les contrôles de soumission sans rien ranger
    // ni ouvrir de tour — un profil sans vision refuse avec la même erreur que `run_turn_with_images`.
    #[tokio::test]
    async fn check_images_refuses_without_vision_and_stores_nothing() {
        let images = Arc::new(RecordingImageStore::default());
        let (runner, sink, calls) = assemble("s-check-no-vision", false, Some(Arc::clone(&images)));
        let before = runner.state().history().clone();

        let result = runner.check_images(&[png_image()]);

        let refusal = match result {
            Err(SessionError::Image(refusal)) => refusal,
            Ok(()) => panic!("the check must refuse a profile without vision"),
            Err(other) => {
                panic!("the check must refuse with an image error, got another error: {other}")
            }
        };
        assert_eq!(
            refusal,
            ImageError::VisionNotDeclared,
            "the check keeps the same error as the submission"
        );
        assert_eq!(
            images.put_count(),
            0,
            "the check stores nothing, not even a valid image"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "the check opens no turn: the model is never called"
        );
        assert!(sink.events().is_empty(), "the check emits no event");
        assert_eq!(
            runner.state().history(),
            &before,
            "the check leaves the session untouched"
        );
    }

    // Must (src/runtime/turn.sdd) : `TurnRunner::check_images` accepte une liste valide sans rien ranger ni ouvrir
    // de tour.
    #[tokio::test]
    async fn check_images_accepts_a_valid_list_without_storing_nothing() {
        let images = Arc::new(RecordingImageStore::default());
        let (runner, sink, calls) = assemble("s-check-valid", true, Some(Arc::clone(&images)));
        let before = runner.state().history().clone();

        let result = runner.check_images(&[png_image()]);

        assert!(
            result.is_ok(),
            "a valid submission must pass the check, got {result:?}"
        );
        assert_eq!(
            images.put_count(),
            0,
            "the check stores nothing: the host may still refuse the send later"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "the check opens no turn: the model is never called"
        );
        assert!(sink.events().is_empty(), "the check emits no event");
        assert_eq!(
            runner.state().history(),
            &before,
            "the check leaves the session untouched"
        );
    }

    // --- helpers of the request inspection ---------------------------------------------------------------------------

    /// The first user message of a request: its text and its image references.
    fn user_of(request: &InferenceRequest) -> (String, Vec<ImageRef>) {
        for message in request.messages() {
            if let Message::User { content, images, .. } = message {
                return (content.clone(), images.clone());
            }
        }
        (String::new(), Vec::new())
    }

    /// The image references of the first user message of a request that carries some, and the bytes the request
    /// holds for that message, in the order of its references.
    fn images_of(request: &InferenceRequest) -> (Vec<ImageRef>, Vec<ImageData>) {
        for (index, message) in request.messages().iter().enumerate() {
            let Message::User { images, .. } = message else {
                continue;
            };
            if images.is_empty() {
                continue;
            }
            let bytes = request.images().get(index).cloned().unwrap_or_default();
            return (images.clone(), bytes);
        }
        (Vec::new(), Vec::new())
    }

    /// The number of image references the user messages of a request carry.
    fn image_references_of(request: &InferenceRequest) -> usize {
        request
            .messages()
            .iter()
            .filter_map(|message| match message {
                Message::User { images, .. } => Some(images.len()),
                Message::System { .. }
                | Message::Assistant { .. }
                | Message::ToolResult { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .sum()
    }

    /// The two turns that end without an answer of the Scenario « la session reste débloquée »: the turn the
    /// provider refuses (`Failed`) and the cancelled turn (`Cancelled`). Each submits an image; their references
    /// are the ones the withheld mark must hold.
    async fn the_two_turns_that_end_without_an_answer<P: InferenceProvider>(
        runner: &mut TurnRunner<P, DefaultStrategy<UnusedSummarizer>, InMemoryStore>,
    ) {
        let cancel = CancelHandle::new();
        let first = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("a provider refusal is an outcome of the turn, not an error");
        assert_eq!(
            first.outcome(),
            Outcome::Failed,
            "the provider refuses every request that carries an image: the submitting turn fails"
        );
        let cancelled_handle = CancelHandle::new();
        cancelled_handle.cancel();
        let second = runner
            .run_turn_with_images("et celle-ci", vec![png_image()], &cancelled_handle)
            .await
            .expect("a cancellation is an outcome of the turn, not an error");
        assert_eq!(
            second.outcome(),
            Outcome::Cancelled,
            "the cancelled turn with images ends cancelled"
        );
    }

    /// The prompt tokens of every `TokenUsage` event of a sink, in emission order.
    fn token_prompts(sink: &RecordingSink) -> Vec<u64> {
        let mut prompts = Vec::new();
        for event in sink.events() {
            if let EventKind::TokenUsage { prompt, .. } = event.kind {
                prompts.push(prompt);
            }
        }
        prompts
    }

    /// The user message of a history: its content and its image references.
    fn history_user(history: &History) -> (String, Vec<ImageRef>) {
        history
            .messages()
            .iter()
            .find_map(|message| match message {
                Message::User { content, images, .. } => Some((content.clone(), images.clone())),
                Message::System { .. }
                | Message::Assistant { .. }
                | Message::ToolResult { .. }
                | Message::Boundary { .. }
                | Message::Discarded { .. } => None,
            })
            .expect("the history must hold the user message")
    }

    /// The list of warn texts shared between a test and the subscriber that fills it.
    type WarnTexts = Arc<Mutex<Vec<String>>>;

    /// Collects the text of every `warn` event recorded while it is the default subscriber.
    #[derive(Default)]
    struct WarnCapture {
        texts: WarnTexts,
    }

    impl WarnCapture {
        /// The shared list of texts and the subscriber that fills it.
        fn handle() -> (WarnTexts, Self) {
            let capture = Self::default();
            (Arc::clone(&capture.texts), capture)
        }
    }

    impl tracing::Subscriber for WarnCapture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() <= tracing::Level::WARN
        }

        fn new_span(&self, _attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            if *event.metadata().level() != tracing::Level::WARN {
                return;
            }
            let mut visitor = EventText::default();
            event.record(&mut visitor);
            self.texts
                .lock()
                .expect("the test capture lock is not poisoned")
                .push(visitor.text);
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    /// Reads the `message` field of an event as its text: the message of `warn!` is a `fmt::Arguments` whose `Debug`
    /// is its `Display`.
    #[derive(Default)]
    struct EventText {
        text: String,
    }

    impl tracing::field::Visit for EventText {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.text = format!("{value:?}");
            }
        }
    }

    // --- scenarios of the request --------------------------------------------------------------------------------------

    // Scenario (src/session/image.sdd): deux tours puis la mention — un message avec image suivi de deux tours en
    // texte seul : les deux premières requêtes portent les octets, la troisième ne porte plus que la référence (le
    // fournisseur écrit alors la mention `[image]`).
    #[tokio::test]
    async fn two_turns_then_the_request_carries_no_more_the_bytes() {
        let images = Arc::new(RecordingImageStore::default());
        let recorder = Arc::new(Mutex::new(Vec::new()));
        let provider = RequestRecorder {
            requests: Arc::clone(&recorder),
        };
        let (mut runner, _sink) = assemble_with(
            "s-two-turns-then-mention",
            true,
            Some(Arc::clone(&images)),
            provider,
        );
        let cancel = CancelHandle::new();

        let _first = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("the first turn must succeed");
        let _second = runner
            .run_turn("suite", &cancel)
            .await
            .expect("the second turn must succeed");
        let _third = runner
            .run_turn("encore", &cancel)
            .await
            .expect("the third turn must succeed");

        let requests = recorder
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        assert_eq!(requests.len(), 3, "each turn calls the model once");

        for (index, request) in requests.iter().enumerate().take(2) {
            let (references, bytes) = images_of(request);
            assert_eq!(
                references.len(),
                1,
                "turn {index} keeps the image reference in the request"
            );
            assert_eq!(
                bytes.len(),
                1,
                "turn {index} sends the bytes of the image, it is among the kept turns"
            );
            assert_eq!(
                bytes[0].media_type(),
                ImageMediaType::Png,
                "turn {index} sends the declared media type"
            );
            assert_eq!(
                bytes[0].bytes(),
                png(),
                "turn {index} sends the bytes read back by the port"
            );
        }

        let (references, bytes) = images_of(&requests[2]);
        assert_eq!(
            references.len(),
            1,
            "the third turn keeps the reference: the history and the request still carry it"
        );
        assert!(
            bytes.is_empty(),
            "the third turn sends no image byte anymore: the message left the kept turns"
        );
    }

    // Must (src/session/image.sdd): une relecture par le port qui échoue donne la mention `[image indisponible]` à
    // la place de cette image, un avertissement `tracing` sans octet ni identifiant d'image, et le tour continue.
    #[test]
    fn a_failed_readback_carries_the_unavailable_mention_and_the_turn_continues() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("the test runtime builds");
        let images = Arc::new(RecordingImageStore::failing_reads());
        let recorder = Arc::new(Mutex::new(Vec::new()));
        let provider = RequestRecorder {
            requests: Arc::clone(&recorder),
        };
        let (mut runner, _sink) =
            assemble_with("s-failed-readback", true, Some(Arc::clone(&images)), provider);
        let (texts, capture) = WarnCapture::handle();
        let cancel = CancelHandle::new();

        let output = tracing::subscriber::with_default(capture, || {
            runtime.block_on(runner.run_turn_with_images("regarde cette capture", vec![png_image()], &cancel))
        });
        let output = output.expect("a failed read-back does not fail the turn");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn continues and ends valid after a failed read-back"
        );
        assert_eq!(
            images.put_count(),
            1,
            "the image was stored before the read-back failed"
        );

        let requests = recorder
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        assert_eq!(requests.len(), 1, "the model is called once");
        let (content, references) = user_of(&requests[0]);
        assert_eq!(
            content,
            format!("regarde cette capture {IMAGE_UNAVAILABLE_MENTION}"),
            "the request carries the text followed by the unavailable mention"
        );
        assert!(
            references.is_empty(),
            "the reference that failed to read back leaves the request, so the provider does not write a second mention"
        );
        assert!(
            requests[0].images().iter().all(Vec::is_empty),
            "no image byte enters the request"
        );

        let (history_content, history_references) = history_user(runner.state().history());
        assert_eq!(
            history_content, "regarde cette capture",
            "the history keeps the text untouched"
        );
        assert_eq!(
            history_references.len(),
            1,
            "the history keeps the reference: only the request copy changes"
        );

        let warns = texts
            .lock()
            .expect("the test capture lock is not poisoned")
            .clone();
        assert_eq!(warns.len(), 1, "the failed read-back warns exactly once");
        let warn = &warns[0];
        let size = png().len().to_string();
        assert!(
            !warn.contains("img-0") && !warn.contains(&size),
            "the warning carries neither the image identifier nor the size of the image, got: {warn}"
        );
    }

    // Must (src/session/image.sdd): l'estimation de jetons compte 4 000 caractères par image réellement envoyée.
    #[tokio::test]
    async fn the_estimate_counts_4000_characters_per_image_actually_sent() {
        let images = Arc::new(RecordingImageStore::default());
        let recorder = Arc::new(Mutex::new(Vec::new()));
        let provider = RequestRecorder {
            requests: Arc::clone(&recorder),
        };
        let (mut runner, sink) = assemble_with("s-image-estimate", true, Some(Arc::clone(&images)), provider);
        let cancel = CancelHandle::new();

        let _first = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("the first turn must succeed");
        let _second = runner
            .run_turn("suite", &cancel)
            .await
            .expect("the second turn must succeed");
        let _third = runner
            .run_turn("encore", &cancel)
            .await
            .expect("the third turn must succeed");

        let requests = recorder
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        let prompts = token_prompts(&sink);
        assert_eq!(prompts.len(), 3, "each turn reports one TokenUsage");
        let hint = runner.profile.tokenization_hint();
        for (index, request) in requests.iter().enumerate() {
            let base = context_chars(&runner.context).saturating_add(messages_chars(request.messages()));
            // The image is sent for the first two turns, then only the reference remains.
            let flat = u64::from(index < 2).saturating_mul(4_000);
            let expected = estimate_tokens(base.saturating_add(flat), hint, 0);
            assert_eq!(
                prompts[index], expected,
                "turn {index} counts 4 000 characters per image it actually sends"
            );
        }
    }

    // Scenario (src/session/image.sdd): l'admission compte les images — un contexte presque plein où le texte seul
    // tient mais pas le texte et ses images : le compactage a lieu avant que le message soit posé, et la requête du
    // message porte ses images.
    //
    // Budget MAX 4500, PROMPT 100, R 1000, plafond de rendu 1000 caractères (T 400) : la frontière de compaction est
    // `B = 4500 - 100 - 2000 - 400 = 2000` tokens. Un historique de 1237 caractères amène la base de session à 500
    // tokens (estimation de 12 caractères de contexte + 1237), et `session_tokens` à 550 avec la marge de 10 %. Le
    // texte de 21 caractères vaut 9 tokens : seul il tient (550 + 9 ≤ 2000). Avec son image (4 000 caractères, 1 600
    // tokens) il vaut 1 609 tokens : 550 + 1 609 = 2 159 > 2 000, la compaction est due. Le message reste accepté à
    // l'admission : 5 (système) + 1 609 = 1 614 ≤ 2 000. Après compaction, la session (base 13 + message 1 609,
    // marges comprises = 1 785) tient sous 2 000 : le compactage n'a lieu qu'une fois.
    #[tokio::test]
    async fn admission_counts_the_images_and_compacts_before_placing_the_message() {
        let images = Arc::new(RecordingImageStore::default());
        let summarizer_calls = Arc::new(AtomicUsize::new(0));
        let recorder = Arc::new(Mutex::new(Vec::new()));
        let provider = RequestRecorder {
            requests: Arc::clone(&recorder),
        };

        // Un historique de 1237 caractères (600 + 637) sans appel d'outil : la base de session démarre à 500 tokens.
        let mut state = SessionState::new(
            SessionId::new("s-admission").expect("a session identifier"),
            AgentRef::new("main-agent", "fp-1"),
            "ctx",
            BTreeMap::new(),
            Timestamp::from_millis(0),
        );
        state.push_message(Message::user("a".repeat(600)), Timestamp::from_millis(0));
        state.push_message(
            Message::assistant("b".repeat(637), None, Vec::new()),
            Timestamp::from_millis(0),
        );

        let (mut runner, sink) = assemble_admission(
            state,
            Arc::clone(&images),
            Arc::clone(&summarizer_calls),
            provider,
        );
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("the turn with a valid image must succeed");

        assert_eq!(output.outcome(), Outcome::Valid, "the turn ends valid");

        // L'admission a compté l'image : le compactage a lieu, et une seule fois.
        assert_eq!(
            summarizer_calls.load(Ordering::SeqCst),
            1,
            "the admission must compact: the text and its image do not fit the nearly full context"
        );

        // Le compactage précède le message : le message utilisateur à image suit la frontière `Compaction`.
        let messages = runner.state().history().messages();
        let boundary = messages
            .iter()
            .rposition(|message| {
                matches!(
                    message,
                    Message::Boundary {
                        kind: BoundaryKind::Compaction,
                        ..
                    }
                )
            })
            .expect("the history must hold a Compaction boundary");
        let image_message = messages
            .iter()
            .position(|message| matches!(message, Message::User { images: refs, .. } if !refs.is_empty()))
            .expect("the history must hold the image message");
        assert!(
            boundary < image_message,
            "the compaction must precede the message: the image user message follows the Compaction boundary"
        );

        // La requête du message porte ses images.
        let requests = recorder
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        assert_eq!(requests.len(), 1, "the model is called once");
        let (references, bytes) = images_of(&requests[0]);
        assert_eq!(references.len(), 1, "the request keeps the image reference");
        assert_eq!(bytes.len(), 1, "the request carries the bytes of the image");
        assert_eq!(
            bytes[0].bytes(),
            png(),
            "the request sends the bytes read back by the port"
        );

        // Le compactage émet `ContextCompacted`.
        let compacted = sink
            .events()
            .iter()
            .any(|event| matches!(event.kind, EventKind::ContextCompacted { .. }));
        assert!(compacted, "the compaction emits ContextCompacted");
    }

    // Scenario (src/session/image.sdd): zéro image — un profil sans vision et un hôte sans port : une liste vide
    // ne porte aucun contrôle, et le tour se déroule comme `run_turn`.
    #[tokio::test]
    async fn zero_images_runs_like_a_plain_turn() {
        let (mut runner, _sink, calls) = assemble("s-zero-images", false, None);
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn_with_images("juste du texte", Vec::new(), &cancel)
            .await
            .expect("an empty image list carries no check: the turn runs like `run_turn`");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn without any image ends valid"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1, "the model is called once");
        let (content, references) = history_user(runner.state().history());
        assert_eq!(content, "juste du texte", "the message carries the text");
        assert!(references.is_empty(), "the message carries no image reference");
    }

    // Scenario (src/session/image.sdd): les messages en cours de tour ne chassent pas l'image — deux messages déjà
    // en attente dans la boîte de l'utilisateur au début d'un tour avec image : la première requête porte les octets.
    #[tokio::test]
    async fn messages_during_the_turn_do_not_evict_the_image() {
        let images = Arc::new(RecordingImageStore::default());
        let recorder = Arc::new(Mutex::new(Vec::new()));
        let provider = RequestRecorder {
            requests: Arc::clone(&recorder),
        };
        let (mut runner, _sink) = assemble_with(
            "s-inbox-keeps-the-image",
            true,
            Some(Arc::clone(&images)),
            provider,
        );
        let inbox = runner.inbox();
        inbox.send("premier message en attente");
        inbox.send("second message en attente");
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("the turn with a valid image must succeed");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn with a valid image ends valid"
        );
        let requests = recorder
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        assert_eq!(requests.len(), 1, "the model is called once");
        let (references, bytes) = images_of(&requests[0]);
        assert_eq!(references.len(), 1, "the first request keeps the image reference");
        assert_eq!(
            bytes.len(),
            1,
            "the first request carries the bytes: messages deposited during the turn are not turns"
        );
        assert_eq!(
            bytes[0].bytes(),
            png(),
            "the first request sends the bytes read back by the port"
        );
    }

    // Scenario (src/session/image.sdd): refus au second fichier — une liste de deux images dont la seconde est
    // invalide : le tour est refusé et rien n'est rangé, pas même la première image.
    #[tokio::test]
    async fn a_refusal_on_the_second_file_stores_nothing() {
        let images = Arc::new(RecordingImageStore::default());
        let (mut runner, sink, calls) = assemble("s-second-file-refused", true, Some(Arc::clone(&images)));
        let before = runner.state().history().clone();
        let cancel = CancelHandle::new();
        let jpeg_declared_png = ImageData::new(
            ImageMediaType::Png,
            b"\xff\xd8\xffjpeg bytes that are not png".to_vec(),
        );

        let result = runner
            .run_turn_with_images("deux fichiers", vec![png_image(), jpeg_declared_png], &cancel)
            .await;

        let refusal = match result {
            Err(SessionError::Image(refusal)) => refusal,
            Ok(_) => panic!("the submission must be refused, but the turn succeeded"),
            Err(other) => {
                panic!("the submission must be refused with an image error, got another error: {other}")
            }
        };
        assert_eq!(
            refusal,
            ImageError::MediaTypeMismatch,
            "the refusal names the invalid image of the list"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "a refusal happens before any model call"
        );
        assert_eq!(
            images.put_count(),
            0,
            "a refusal happens before any storing, even of the valid first image"
        );
        assert!(sink.events().is_empty(), "a refusal happens before any event");
        assert_eq!(
            runner.state().history(),
            &before,
            "a refusal leaves the session untouched"
        );
    }

    // Scenario (src/session/image.sdd): changement de profil — une session à images, reprise sous un profil qui ne
    // voit pas, puis sans port sous un profil qui voit : un tour en texte porte la mention `[image]` dans le premier
    // cas, `[image indisponible]` dans le second, jamais d'octet.
    #[tokio::test]
    async fn a_text_turn_after_a_profile_change_carries_the_mention() {
        let images = Arc::new(RecordingImageStore::default());
        let (mut first, _sink, _calls) = assemble("s-profile-change", true, Some(Arc::clone(&images)));
        let cancel = CancelHandle::new();
        let _first = first
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("the first turn with an image must succeed");
        let state = first.state().clone();

        // Reprise sous un profil qui ne voit pas : la référence reste dans la requête, le fournisseur écrit la
        // mention `[image]`, aucun octet n'entre.
        let recorder_blind = Arc::new(Mutex::new(Vec::new()));
        let (mut blind, _blind_sink) = assemble_on(
            Arc::new(RecordingSink::new()),
            state.clone(),
            ImageWiring::plain(false, Some(Arc::clone(&images))),
            RequestRecorder {
                requests: Arc::clone(&recorder_blind),
            },
        );
        let _blind_output = blind
            .run_turn("suite", &cancel)
            .await
            .expect("the text turn must succeed");
        let blind_requests = recorder_blind
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        assert_eq!(blind_requests.len(), 1, "the resumed turn calls the model once");
        let (blind_content, blind_references) = user_of(&blind_requests[0]);
        assert_eq!(
            blind_content, "regarde cette capture",
            "the image message keeps its text: the provider writes the mention from the reference"
        );
        assert_eq!(
            blind_references.len(),
            1,
            "the reference stays in the request under a profile that does not see"
        );
        assert!(
            blind_requests[0].images().iter().all(Vec::is_empty),
            "no image byte enters the request under a profile that does not see"
        );

        // Reprise sans port sous un profil qui voit : la relecture ne peut pas avoir lieu, la requête porte la
        // mention `[image indisponible]` à la place de l'image.
        let recorder_portless = Arc::new(Mutex::new(Vec::new()));
        let (mut portless, _portless_sink) = assemble_on(
            Arc::new(RecordingSink::new()),
            state,
            ImageWiring::plain(true, None),
            RequestRecorder {
                requests: Arc::clone(&recorder_portless),
            },
        );
        let _portless_output = portless
            .run_turn("suite", &cancel)
            .await
            .expect("the text turn must succeed");
        let portless_requests = recorder_portless
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        assert_eq!(
            portless_requests.len(),
            1,
            "the resumed turn calls the model once"
        );
        let (portless_content, portless_references) = user_of(&portless_requests[0]);
        assert_eq!(
            portless_content,
            format!("regarde cette capture {IMAGE_UNAVAILABLE_MENTION}"),
            "the request carries the unavailable mention in place of the image"
        );
        assert!(
            portless_references.is_empty(),
            "the reference that cannot be read back leaves the request"
        );
        assert!(
            portless_requests[0].images().iter().all(Vec::is_empty),
            "no image byte enters the request without a port"
        );
    }

    // Scenario (src/session/image.sdd): une image refusée par le fournisseur ne bloque pas — un fournisseur qui
    // échoue sur toute requête portant une image : le tour qui soumet l'image échoue, puis un tour en texte porte la
    // référence sans octet (le fournisseur écrit alors la mention `[image]`) et s'achève. L'image d'un tour resté
    // sans réponse ne repart pas.
    #[tokio::test]
    async fn a_provider_refusal_of_an_image_does_not_block_the_session() {
        let images = Arc::new(RecordingImageStore::default());
        let recorder = Arc::new(Mutex::new(Vec::new()));
        let provider = ImageRefusingProvider {
            requests: Arc::clone(&recorder),
        };
        let (mut runner, _sink) =
            assemble_with("s-provider-refusal", true, Some(Arc::clone(&images)), provider);
        let cancel = CancelHandle::new();

        let first = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("a provider failure is an outcome of the turn, not an error");
        assert_eq!(
            first.outcome(),
            Outcome::Failed,
            "the provider refuses every request that carries image bytes: the submitting turn fails"
        );

        let second = runner
            .run_turn("suite", &cancel)
            .await
            .expect("the text turn must succeed");
        assert_eq!(
            second.outcome(),
            Outcome::Valid,
            "the turn after the refusal ends valid: a provider refusal does not block the session"
        );

        let requests = recorder
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        assert_eq!(requests.len(), 2, "each turn calls the model once");

        let (first_references, first_bytes) = images_of(&requests[0]);
        assert_eq!(
            first_references.len(),
            1,
            "the first request keeps the image reference"
        );
        assert_eq!(
            first_bytes.len(),
            1,
            "the submitting turn sends the bytes: the provider refuses them"
        );

        let (second_references, second_bytes) = images_of(&requests[1]);
        assert_eq!(
            second_references.len(),
            1,
            "the second request keeps the reference: the provider writes the mention `[image]`"
        );
        assert!(
            second_bytes.is_empty(),
            "the second request carries no image byte: the image of a turn left without an answer never leaves again"
        );
    }

    // Scenario (src/session/image.sdd): un appel d'outil ne chasse pas l'image — un tour avec image dont la première
    // réponse porte du texte et un appel d'outil, puis le tour suivant : toutes les requêtes des deux tours portent
    // les octets. Un appel d'outil n'ajoute pas un tour achevé, et le tour suivant suit exactement un tour achevé.
    #[tokio::test]
    async fn a_tool_call_does_not_evict_the_image() {
        let images = Arc::new(RecordingImageStore::default());
        let recorder = Arc::new(Mutex::new(Vec::new()));
        let provider = ToolThenTextProvider {
            requests: Arc::clone(&recorder),
            calls: AtomicUsize::new(0),
        };
        let (mut runner, _sink) = assemble_with(
            "s-tool-call-keeps-the-image",
            true,
            Some(Arc::clone(&images)),
            provider,
        );
        let cancel = CancelHandle::new();

        let first = runner
            .run_turn_with_images("regarde cette capture", vec![png_image()], &cancel)
            .await
            .expect("the turn with an image must succeed");
        assert_eq!(
            first.outcome(),
            Outcome::Valid,
            "the turn whose tool call is answered ends valid"
        );
        let second = runner
            .run_turn("suite", &cancel)
            .await
            .expect("the second turn must succeed");
        assert_eq!(second.outcome(), Outcome::Valid, "the second turn ends valid");

        let requests = recorder
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        assert_eq!(
            requests.len(),
            3,
            "the first turn makes two iterations, the second one request"
        );
        for (index, request) in requests.iter().enumerate() {
            let (references, bytes) = images_of(request);
            assert_eq!(references.len(), 1, "request {index} keeps the image reference");
            assert_eq!(
                bytes.len(),
                1,
                "request {index} carries the bytes: a tool call is not a completed turn, and the next turn follows exactly one"
            );
            assert_eq!(
                bytes[0].bytes(),
                png(),
                "request {index} sends the bytes read back by the port"
            );
        }
    }

    // Scenario (src/session/image.sdd): la session reste débloquée — un fournisseur qui échoue sur toute requête
    // portant une image, et de même un tour avec image annulé : quatre tours en texte suivent, avec une restauration
    // de l'état après le deuxième. Aucun ne porte d'octet, tous portent `[image]`, tous s'achèvent. Le compte de
    // tours seul rebloquait la session au 3e tour : c'est la marque `withheld` posée sur les références du tour
    // sans réponse, avant la sauvegarde de fin de tour, qui les retient — quels que soient les tours suivants et
    // après restauration.
    #[tokio::test]
    async fn the_session_stays_unblocked_over_four_text_turns_and_a_restore() {
        let images = Arc::new(RecordingImageStore::default());
        let recorder = Arc::new(Mutex::new(Vec::new()));
        let provider = ImageRefusingProvider {
            requests: Arc::clone(&recorder),
        };
        let (mut runner, _sink) =
            assemble_with("s-session-unblocked", true, Some(Arc::clone(&images)), provider);

        // Les deux tours qui se terminent sans réponse : le refus du fournisseur et l'annulation.
        the_two_turns_that_end_without_an_answer(&mut runner).await;

        // Quatre tours en texte suivent ; les deux premiers avant la restauration de l'état.
        let cancel = CancelHandle::new();
        for text in ["suite", "encore"] {
            let output = runner
                .run_turn(text, &cancel)
                .await
                .expect("the text turn must succeed");
            assert_eq!(
                output.outcome(),
                Outcome::Valid,
                "the text turn ends valid: the turn count alone would have sent the bytes of the refused turn again"
            );
        }

        // Restauration de l'état après le deuxième tour en texte : la marque survit à la persistance.
        let saved = runner.state().to_json().expect("the state serializes");
        let restored_state = SessionState::from_json(&saved).expect("the saved state deserializes");
        let (mut restored, _restored_sink) = assemble_on(
            Arc::new(RecordingSink::new()),
            restored_state,
            ImageWiring::plain(true, Some(Arc::clone(&images))),
            ImageRefusingProvider {
                requests: Arc::clone(&recorder),
            },
        );
        // Les deux derniers tours en texte, sur l'état restauré.
        for text in ["apres la restauration", "pour finir"] {
            let output = restored
                .run_turn(text, &cancel)
                .await
                .expect("the text turn must succeed");
            assert_eq!(
                output.outcome(),
                Outcome::Valid,
                "the restored session runs: the mark survives the save and the restore"
            );
        }

        let requests = recorder
            .lock()
            .expect("the test recorder lock is not poisoned")
            .clone();
        // Le tour qui soumet l'image appelle le modèle une fois ; le tour annulé n'atteint jamais une requête ;
        // chaque tour en texte en appelle une.
        assert_eq!(
            requests.len(),
            5,
            "the refused turn calls the model once, the cancelled turn never does, and each of the four text turns calls it once"
        );

        // Le tour qui soumet l'image porte ses octets : c'est le refus du fournisseur qui les bloque.
        let (first_references, first_bytes) = images_of(&requests[0]);
        assert_eq!(
            first_references.len(),
            1,
            "the submitting request keeps the image reference"
        );
        assert_eq!(
            first_bytes.len(),
            1,
            "the submitting request carries the bytes: the provider refuses them"
        );

        // Aucun des quatre tours en texte ne porte d'octet ; tous portent les deux références, et le fournisseur
        // écrit alors la mention `[image]` pour chacune.
        for (index, request) in requests.iter().enumerate().skip(1) {
            assert_eq!(
                image_references_of(request),
                2,
                "the text turn {index} keeps both image references: the provider writes `[image]` for each"
            );
            assert!(
                request.images().iter().all(Vec::is_empty),
                "the text turn {index} carries no image byte: the marked references never leave again"
            );
        }
    }

    // --- the images the tools render ---------------------------------------------------------------------------------

    /// The text of one rendered image line, as the connector writes it into the value of the call.
    fn image_line() -> String {
        format!("[image image/png, {} octets]", png().len())
    }

    /// The name of the tool that renders images, as the model calls it.
    const RENDER_TOOL: &str = "render";

    /// A native tool that renders images the way the MCP bridge does: it deposits them in the collector the turn
    /// drains, and gives the model the `[image …]` line the connector writes into the value. `per_call` images per
    /// call; when it holds a cancellation handle, it cancels the turn with it, as a cancellation during the
    /// iteration.
    struct RenderTool {
        collector: Arc<TurnImageCollector>,
        per_call: usize,
        cancel: Option<CancelHandle>,
    }

    impl RenderTool {
        /// A tool that renders `per_call` images per call.
        fn new(collector: Arc<TurnImageCollector>, per_call: usize) -> Arc<Self> {
            Arc::new(Self {
                collector,
                per_call,
                cancel: None,
            })
        }

        /// A tool that cancels the handle of the turn after depositing its images.
        fn cancelling(
            collector: Arc<TurnImageCollector>,
            per_call: usize,
            cancel: CancelHandle,
        ) -> Arc<Self> {
            Arc::new(Self {
                collector,
                per_call,
                cancel: Some(cancel),
            })
        }

        /// The text the model receives: a value followed by one `[image …]` line per rendered image.
        fn rendered_text(&self) -> String {
            let mut text = "capture saved".to_owned();
            for _ in 0..self.per_call {
                text.push('\n');
                text.push_str(&image_line());
            }
            text
        }
    }

    impl NativeTool for RenderTool {
        fn name(&self) -> &str {
            RENDER_TOOL
        }

        fn definition(&self) -> Value {
            json!({"name": RENDER_TOOL, "description": "renders an image", "parameters": {"type": "object"}})
        }

        fn call<'call>(
            &'call self,
            _arguments: &'call Value,
            _cancel: &'call CancelHandle,
        ) -> Pin<Box<dyn Future<Output = Result<String, String>> + Send + 'call>> {
            for _ in 0..self.per_call {
                self.collector.push(png_image());
            }
            if let Some(cancel) = &self.cancel {
                cancel.cancel();
            }
            Box::pin(std::future::ready(Ok(self.rendered_text())))
        }
    }

    /// A scripted reply: a tool call of the render tool.
    fn render_call(id: &str) -> InferenceResponse {
        InferenceResponse::new(
            Message::assistant("", None, vec![ToolCall::new(id, RENDER_TOOL, json!({}))]),
            None,
        )
    }

    /// A scripted reply: the text of a final answer.
    fn text_reply(text: &str) -> InferenceResponse {
        InferenceResponse::new(Message::assistant(text, None, Vec::new()), None)
    }

    /// A scripted reply: a permanent failure.
    fn permanent_failure(text: &str) -> InferenceError {
        InferenceError::new(ErrorClass::Permanent, text.to_owned())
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

    /// The index of the last tool result of a history.
    fn last_tool_result_at(history: &History) -> usize {
        history
            .messages()
            .iter()
            .rposition(|message| matches!(message, Message::ToolResult { .. }))
            .expect("the history must hold the tool result")
    }

    /// The content of the tool result of a history: the history of these tests holds a single tool result.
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

    // Scenario (src/session/image.sdd): une image rendue par un outil atteint le modèle — un profil qui voit, un
    // port d'images et un tool qui rend une image : l'image est rangée par le port, un message utilisateur
    // « [images rendues par les outils] » qui porte sa référence suit les résultats d'outils (jamais entre un appel
    // et son résultat), et la requête suivante porte les octets.
    #[tokio::test]
    async fn a_tool_rendered_image_reaches_the_model() {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(render_call("c1")),
            Ok(text_reply("bonjour")),
        ]));
        let (mut runner, _sink) = assemble_tools(
            "s-tool-reaches",
            true,
            Some(Arc::clone(&images)),
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        assert!(
            runner
                .with_native_tool(RenderTool::new(Arc::clone(&collector), 1))
                .is_ok(),
            "the native tool registers"
        );
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn("regarde", &cancel)
            .await
            .expect("the turn whose tool renders an image must succeed");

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

        // Le message d'accompagnement suit les résultats d'outils : jamais entre un appel et son résultat.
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
        let tool_result_at = last_tool_result_at(history);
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
        let (sent_references, sent_bytes) = images_of(&requests[1]);
        assert_eq!(
            sent_references.len(),
            1,
            "the next request keeps the reference of the image"
        );
        assert_eq!(
            sent_bytes.len(),
            1,
            "the next request carries the bytes of the image"
        );
        assert_eq!(
            sent_bytes[0].bytes(),
            png(),
            "the next request sends the bytes read back by the port"
        );
    }

    // Scenario (src/session/image.sdd): une image rendue par un outil atteint le modèle — la fenêtre de renvoi la
    // traite comme une image d'utilisateur, et ce message n'ouvre pas un nouveau tour : le tour suivant suit
    // exactement un tour achevé et porte les octets, le second n'en porte plus.
    #[tokio::test]
    async fn the_tool_image_window_counts_turns_like_a_user_image() {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(render_call("c1")),
            Ok(text_reply("bonjour")),
            Ok(text_reply("fait")),
            Ok(text_reply("fini")),
        ]));
        let (mut runner, _sink) = assemble_tools(
            "s-tool-window",
            true,
            Some(Arc::clone(&images)),
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        assert!(
            runner
                .with_native_tool(RenderTool::new(Arc::clone(&collector), 1))
                .is_ok(),
            "the native tool registers"
        );
        let cancel = CancelHandle::new();

        for text in ["regarde", "suite", "encore"] {
            let output = runner
                .run_turn(text, &cancel)
                .await
                .expect("every turn must succeed");
            assert_eq!(output.outcome(), Outcome::Valid, "the turn `{text}` ends valid");
        }

        let requests = provider.requests();
        assert_eq!(requests.len(), 4, "the first turn makes two iterations");
        let (same_turn_references, same_turn_bytes) = images_of(&requests[1]);
        assert_eq!(
            same_turn_references.len(),
            1,
            "the next request of the same turn keeps the reference"
        );
        assert_eq!(
            same_turn_bytes.len(),
            1,
            "the next request of the same turn carries the bytes"
        );
        let (next_turn_references, next_turn_bytes) = images_of(&requests[2]);
        assert_eq!(
            next_turn_references.len(),
            1,
            "the next turn keeps the reference: exactly one completed turn follows the message, which opens none"
        );
        assert_eq!(
            next_turn_bytes.len(),
            1,
            "the next turn still carries the bytes, like a user image"
        );
        let (later_references, later_bytes) = images_of(&requests[3]);
        assert_eq!(
            later_references.len(),
            1,
            "the second turn after the message keeps the reference: the provider writes `[image]`"
        );
        assert!(
            later_bytes.is_empty(),
            "the second turn after the message carries no byte: the message left the kept turns"
        );
    }

    // Scenario (src/session/image.sdd): le modèle ne voit pas — un profil sans vision : rien n'est rangé ni envoyé,
    // le résultat garde sa ligne `[image …]` suivie de la ligne `(images non visibles par ce modèle)`, et le tour
    // continue.
    #[tokio::test]
    async fn a_profile_without_vision_keeps_the_line_and_says_the_images_are_not_visible() {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(render_call("c1")),
            Ok(text_reply("bonjour")),
        ]));
        let (mut runner, _sink) = assemble_tools(
            "s-tool-no-vision",
            false,
            Some(Arc::clone(&images)),
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        assert!(
            runner
                .with_native_tool(RenderTool::new(Arc::clone(&collector), 1))
                .is_ok(),
            "the native tool registers"
        );
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn("regarde", &cancel)
            .await
            .expect("the turn continues: nothing is stored nor sent");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn continues and ends valid"
        );
        assert_eq!(
            images.put_count(),
            0,
            "nothing is stored under a profile that does not see"
        );
        assert!(
            collector.images().is_empty(),
            "the images the tool rendered are dropped, not kept for a later turn"
        );

        // Le résultat garde sa ligne `[image …]` suivie de la ligne `(images non visibles par ce modèle)`.
        let result = tool_result_content(runner.state().history());
        assert_eq!(
            result,
            format!(
                "capture saved\n{}\n(images non visibles par ce mod\u{e8}le)",
                image_line()
            ),
            "the result keeps its image line followed by the invisible note"
        );

        // Rien n'est envoyé : aucun message d'accompagnement, aucun octet.
        assert!(
            !runner.state().history().messages().iter().any(|message| {
                matches!(message, Message::User { images: carried, .. } if !carried.is_empty())
            }),
            "no accompanying message is added under a profile that does not see"
        );
        for request in &provider.requests() {
            assert!(
                request.images().iter().all(Vec::is_empty),
                "no image byte enters any request under a profile that does not see"
            );
        }
    }

    // Scenario (src/session/image.sdd): le modèle ne voit pas — un hôte sans port : rien n'est rangé ni envoyé, le
    // résultat garde sa ligne `[image …]` suivie de la ligne `(images non visibles par ce modèle)`, et le tour
    // continue.
    #[tokio::test]
    async fn a_host_without_a_port_keeps_the_line_and_says_the_images_are_not_visible() {
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(render_call("c1")),
            Ok(text_reply("bonjour")),
        ]));
        let (mut runner, _sink) = assemble_tools(
            "s-tool-no-port",
            true,
            None,
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        assert!(
            runner
                .with_native_tool(RenderTool::new(Arc::clone(&collector), 1))
                .is_ok(),
            "the native tool registers"
        );
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn("regarde", &cancel)
            .await
            .expect("the turn continues: nothing is stored nor sent");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn continues and ends valid"
        );
        assert!(
            collector.images().is_empty(),
            "without a port, the images the tool rendered are dropped, not stored"
        );
        let result = tool_result_content(runner.state().history());
        assert_eq!(
            result,
            format!(
                "capture saved\n{}\n(images non visibles par ce mod\u{e8}le)",
                image_line()
            ),
            "the result keeps its image line followed by the invisible note"
        );
        for request in &provider.requests() {
            assert!(
                request.images().iter().all(Vec::is_empty),
                "no image byte enters any request without a port"
            );
        }
    }

    // Scenario (src/session/image.sdd): trop d'images en un tour — plus de 8 images rendues par les outils d'un
    // même tour : les 8 premières sont gardées et le message d'accompagnement le dit, en finissant par
    // `(N images ignorées : 8 au maximum par tour)`.
    #[tokio::test]
    async fn more_than_eight_tool_images_keep_the_first_eight_and_the_message_says_so() {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(render_call("c1")),
            Ok(text_reply("bonjour")),
        ]));
        let (mut runner, _sink) = assemble_tools(
            "s-tool-too-many",
            true,
            Some(Arc::clone(&images)),
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        assert!(
            runner
                .with_native_tool(RenderTool::new(Arc::clone(&collector), 10))
                .is_ok(),
            "the native tool registers"
        );
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn("regarde", &cancel)
            .await
            .expect("the turn with ten rendered images must succeed");

        assert_eq!(
            output.outcome(),
            Outcome::Valid,
            "the turn ends valid: the first eight images reach the model"
        );
        assert_eq!(
            images.put_count(),
            8,
            "the first eight images are stored, the two later ones are ignored"
        );
        let (content, references) = last_image_user(runner.state().history());
        assert_eq!(
            content, "[images rendues par les outils] (2 images ignor\u{e9}es : 8 au maximum par tour)",
            "the accompanying message ends with the note of the ignored images"
        );
        assert_eq!(
            references.len(),
            8,
            "the accompanying message carries the eight kept references"
        );
        let (sent_references, sent_bytes) = images_of(&provider.requests()[1]);
        assert_eq!(
            sent_references.len(),
            8,
            "the next request keeps the eight references"
        );
        assert_eq!(
            sent_bytes.len(),
            8,
            "the next request carries the bytes of the eight kept images"
        );
    }

    // Scenario (src/session/image.sdd): textes et cas limites des images d'outils — une itération annulée jette
    // les images collectées sans les ranger.
    #[tokio::test]
    async fn a_cancelled_iteration_throws_its_tool_images_away() {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![Ok(render_call("c1"))]));
        let (mut runner, _sink) = assemble_tools(
            "s-tool-cancelled",
            true,
            Some(Arc::clone(&images)),
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        let cancel = CancelHandle::new();
        assert!(
            runner
                .with_native_tool(RenderTool::cancelling(Arc::clone(&collector), 1, cancel.clone(),))
                .is_ok(),
            "the native tool registers"
        );

        let output = runner
            .run_turn("regarde", &cancel)
            .await
            .expect("a cancellation is an outcome of the turn, not an error");

        assert_eq!(
            output.outcome(),
            Outcome::Cancelled,
            "the turn cancelled during its iteration ends cancelled"
        );
        assert_eq!(
            images.put_count(),
            0,
            "a cancelled iteration stores nothing, not even the image the tool rendered"
        );
        assert!(
            collector.images().is_empty(),
            "the cancelled iteration throws the collected images away: none is left for a later turn"
        );
        assert!(
            !runner.state().history().messages().iter().any(|message| {
                matches!(message, Message::User { images: carried, .. } if !carried.is_empty())
            }),
            "a cancelled iteration adds no accompanying message"
        );
    }

    // Scenario (src/session/image.sdd): textes et cas limites des images d'outils — `run_turn_until` marque
    // `withheld` : un tour qui se termine sans réponse valide ne renvoie plus les références des images rangées
    // pour ses outils, quels que soient les tours suivants.
    #[tokio::test]
    async fn a_turn_without_a_valid_answer_marks_the_tool_images_withheld() {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(render_call("c1")),
            Err(permanent_failure("boom")),
        ]));
        let (mut runner, _sink) = assemble_tools(
            "s-tool-withheld",
            true,
            Some(Arc::clone(&images)),
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        assert!(
            runner
                .with_native_tool(RenderTool::new(Arc::clone(&collector), 1))
                .is_ok(),
            "the native tool registers"
        );
        let cancel = CancelHandle::new();

        let first = runner
            .run_turn("regarde", &cancel)
            .await
            .expect("a provider failure is an outcome of the turn, not an error");
        assert_eq!(
            first.outcome(),
            Outcome::Failed,
            "the turn whose answer permanently fails ends failed"
        );

        let (_content, references) = last_image_user(runner.state().history());
        assert_eq!(
            references.len(),
            1,
            "the accompanying message keeps its reference in the history"
        );
        assert!(
            references[0].withheld(),
            "the reference is marked withheld before the save of the turn"
        );

        // Le tour en texte suivant ne porte plus d'octet : la référence marquée ne repart jamais.
        let second = runner
            .run_turn("suite", &cancel)
            .await
            .expect("the text turn is an outcome of the session, not an error");
        assert_eq!(
            second.outcome(),
            Outcome::Failed,
            "the scripted provider is exhausted: the text turn fails too, after its request"
        );
        let requests = provider.requests();
        let (sent_references, sent_bytes) = images_of(&requests[2]);
        assert_eq!(
            sent_references.len(),
            1,
            "the text turn keeps the reference: the provider writes `[image]`"
        );
        assert!(
            sent_bytes.is_empty(),
            "the text turn carries no byte: the marked reference never leaves again"
        );
    }

    // Scenario (src/session/image.sdd): textes et cas limites des images d'outils — `run_turn_with_images` marque
    // `withheld` comme `run_turn_until` : un tour lancé avec des images (ici aucune) dont un tool rend une image et
    // qui se termine sans réponse valide retient ses références.
    #[tokio::test]
    async fn run_turn_with_images_marks_the_tool_images_withheld_too() {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(render_call("c1")),
            Err(permanent_failure("boom")),
        ]));
        let (mut runner, _sink) = assemble_tools(
            "s-tool-withheld-submission",
            true,
            Some(Arc::clone(&images)),
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        assert!(
            runner
                .with_native_tool(RenderTool::new(Arc::clone(&collector), 1))
                .is_ok(),
            "the native tool registers"
        );
        let cancel = CancelHandle::new();

        let output = runner
            .run_turn_with_images("texte", Vec::new(), &cancel)
            .await
            .expect("a provider failure is an outcome of the turn, not an error");

        assert_eq!(
            output.outcome(),
            Outcome::Failed,
            "the turn whose answer permanently fails ends failed"
        );
        let (_content, references) = last_image_user(runner.state().history());
        assert_eq!(
            references.len(),
            1,
            "the accompanying message keeps its reference in the history"
        );
        assert!(
            references[0].withheld(),
            "a turn submitted with images marks the references its tools rendered withheld too"
        );
    }

    // Scenario (src/runtime/turn.sdd): une image rendue hors tour n'atteint pas le tour suivant — les images qu'un
    // module a rendues pendant `run_pad` sont jetées avant le retour et le texte rendu le dit ; le tour ordinaire qui
    // vient ensuite ne reçoit ni les octets ni une référence.
    #[tokio::test]
    async fn an_image_rendered_outside_a_turn_never_reaches_the_next_turn() {
        let images = Arc::new(RecordingImageStore::default());
        let collector = Arc::new(TurnImageCollector::new());
        let provider = Arc::new(ScriptedProvider::new(vec![
            Ok(InferenceResponse::new(
                Message::assistant(
                    "",
                    None,
                    vec![ToolCall::new("c1", RHAI_PAD_TOOL, json!({"script": "1"}))],
                ),
                None,
            )),
            Ok(text_reply("bonjour")),
        ]));
        let (mut runner, _sink) = assemble_module_renderer(
            "s-pad-image",
            Arc::clone(&images),
            Arc::clone(&collector),
            Arc::clone(&provider),
        );
        let cancel = CancelHandle::new();

        // Le run hors tour jette l'image avant le retour et son texte le dit.
        let (text, failed) = runner.run_pad("render()", &cancel).await.expect("the pad runs");
        assert!(!failed, "the script did not fail: {text}");
        assert!(
            text.ends_with("[images ignor\u{e9}es hors tour : 1]"),
            "the pad text says the image was ignored outside a turn: {text}"
        );
        assert!(
            collector.images().is_empty(),
            "the collector is thrown away before the return"
        );

        // Le tour ordinaire qui appelle un outil ne reçoit rien de ces images : ni octets dans une requête, ni
        // référence dans l'historique, ni rangée par le port.
        let output = runner.run_turn("go", &cancel).await.expect("the turn runs");
        assert_eq!(output.outcome(), Outcome::Valid, "the turn is valid");
        assert_eq!(
            images.put_count(),
            0,
            "the port never stored an image: a leaked image would have been stored"
        );
        for request in provider.requests() {
            assert!(
                request.images().iter().all(Vec::is_empty),
                "no request carries the bytes of the image"
            );
        }
        assert!(
            runner
                .state()
                .history()
                .messages()
                .iter()
                .all(|message| !matches!(
                    message,
                    Message::User { images: references, .. } if !references.is_empty()
                )),
            "the history holds no image reference"
        );
    }
}
