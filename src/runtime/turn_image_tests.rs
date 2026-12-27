//! Tests of the turn with images: the two Scenarios of `src/session/image.sdd` this lot covers, through
//! `TurnRunner::run_turn_with_images` (`src/runtime/turn.sdd`).

mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::super::{TurnConfig, TurnRunner};
    use crate::agents::{
        InferenceError, InferenceProvider, InferenceRequest, InferenceResponse, ModelProfile,
    };
    use crate::clock::{ManualClock, Timestamp};
    use crate::context::{
        Budget, ContextError, ContextResult, DefaultStrategy, Digest, ReplayMode, Summarizer,
    };
    use crate::scratchpad::{Presentation, Scratchpad, ScratchpadEngine, ScratchpadLimits};
    use crate::session::{
        AgentRef, CancelHandle, EventSink, ImageData, ImageError, ImageMediaType, ImageRef, ImageStore,
        InMemoryStore, MAX_IMAGE_BYTES, Message, ModelSnapshot, Outcome, RecordingSink, Redactor,
        SegmentContext, SessionError, SessionId, SessionResult, SessionState,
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

    /// An image store that records every put; it never reads back, which these turns do not need.
    #[derive(Default)]
    struct RecordingImageStore {
        puts: AtomicUsize,
        stored: Mutex<Vec<StoredImage>>,
    }

    impl RecordingImageStore {
        fn put_count(&self) -> usize {
            self.puts.load(Ordering::SeqCst)
        }

        fn last_stored(&self) -> Option<StoredImage> {
            self.stored
                .lock()
                .expect("the test store lock is not poisoned")
                .last()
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
            self.stored
                .lock()
                .expect("the test store lock is not poisoned")
                .push((image.media_type(), image.bytes().to_vec()));
            std::future::ready(Ok(ImageRef::new(id, image.media_type(), size)))
        }

        fn get(
            &self,
            _session: &SessionId,
            _image: &ImageRef,
        ) -> impl Future<Output = SessionResult<Vec<u8>>> + Send {
            std::future::ready(Err(SessionError::Store(
                "the test store never reads back".to_owned(),
            )))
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

    /// Assembles a runner of one session: a profile that declares `vision`, and an image port when one is given.
    /// The test keeps the sink and a counter shared with the provider.
    fn assemble(session: &'static str, vision: bool, image_store: Option<Arc<RecordingImageStore>>) -> Rig {
        let sink = Arc::new(RecordingSink::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let provider = CountingProvider {
            calls: Arc::clone(&calls),
        };
        let profile = ModelProfile::new("profile-a".to_owned(), "prov".to_owned(), "model".to_owned())
            .with_context_size(100_000)
            .with_vision(vision)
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
        if let Some(store) = image_store {
            config = config.with_image_store(store);
        }
        let strategy = DefaultStrategy::new(UnusedSummarizer, ReplayMode::None);
        let state = SessionState::new(
            SessionId::new(session).expect("a session identifier"),
            AgentRef::new("main-agent", "fp-1"),
            "ctx",
            BTreeMap::new(),
            Timestamp::from_millis(0),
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
        (runner, sink, calls)
    }

    // --- scenarios -----------------------------------------------------------------------------------------------

    // Scenario (src/session/image.sdd): un tour avec image. L'image est rangée par le port et le message de
    // l'historique porte sa référence ; la requête au fournisseur portant les octets relève de la partie rig
    // (tâche #2), hors de ce lot.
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
            .last_stored()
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
}
