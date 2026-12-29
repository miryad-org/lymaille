//! Images attached to a user message: types, bounds, textual mentions, the host port that stores their bytes and the
//! identifiers of the submission refusals (`dsd/agent-sessions/vision.md`, FR-1 to FR-8). The bytes live outside the
//! session state: a message carries a reference, and the host port reads the bytes back only when a request is built
//! (`agent-sessions/vision#DEC-1`).

use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};

use super::{SessionId, SessionResult};

/// The largest size of one image, in bytes: 4 MiB. An image above this bound is refused at submission
/// (`agent-sessions/vision#FR-4`).
pub const MAX_IMAGE_BYTES: usize = 4 * 1024 * 1024;

/// The number of turns during which the images of a message are sent to the model: the turn of the message itself
/// and the one that follows it.
///
/// The window counts turns, not messages: an image leaves the window once more than [`KEPT_IMAGE_TURNS`] - 1
/// completed turns follow its message, then the request carries its textual mention instead
/// (`agent-sessions/vision#OI-2`). The count is not the only rule: a turn with images that ends without a valid
/// answer marks the references it submitted withheld, and a withheld reference never leaves again, whatever the
/// completed turns that follow its message and after a restore (`src/session/image.sdd`).
pub const KEPT_IMAGE_TURNS: usize = 2;

/// The textual mention that replaces an image the request does not send to the model.
pub const IMAGE_MENTION: &str = "[image]";

/// The mention that replaces an image whose bytes the store could not read back; the turn continues with it.
pub const IMAGE_UNAVAILABLE_MENTION: &str = "[image indisponible]";

/// The media type of an image. It serializes as its MIME name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ImageMediaType {
    /// A PNG image.
    #[serde(rename = "image/png")]
    Png,
    /// A JPEG image.
    #[serde(rename = "image/jpeg")]
    Jpeg,
    /// A WebP image.
    #[serde(rename = "image/webp")]
    Webp,
}

/// An image to submit with a user message: its declared media type and its bytes.
///
/// The bytes live outside the session state: the message carries an [`ImageRef`] and the host port ([`ImageStore`])
/// holds the bytes. `Debug` shows the media type and the size, never the bytes (`agent-sessions/vision#FR-8`).
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ImageData {
    media_type: ImageMediaType,
    bytes: Vec<u8>,
}

impl ImageData {
    /// Builds image data from its declared media type and its bytes.
    #[must_use]
    pub const fn new(media_type: ImageMediaType, bytes: Vec<u8>) -> Self {
        Self { media_type, bytes }
    }

    /// Returns the declared media type.
    #[must_use]
    pub const fn media_type(&self) -> ImageMediaType {
        self.media_type
    }

    /// Returns the bytes of the image.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Checks a submission of images before anything else of the turn: the model profile must declare vision, the
    /// host must have provided the image store, and every image must not be empty, must not exceed
    /// [`MAX_IMAGE_BYTES`], and its first bytes must match its declared media type
    /// (`agent-sessions/vision#FR-3`, `FR-4`). The checks run in this order; on any refusal nothing is stored, no
    /// event is emitted, and the session is left untouched. An empty list carries no image: no check runs, and the
    /// turn proceeds like a text-only turn.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SessionError::Image`] wrapping [`ImageError::VisionNotDeclared`],
    /// [`ImageError::StoreUnavailable`], [`ImageError::EmptyImage`], [`ImageError::TooLarge`] or
    /// [`ImageError::MediaTypeMismatch`]; no error carries the bytes of an image.
    pub(crate) fn check_submission(vision: bool, store_provided: bool, images: &[Self]) -> SessionResult<()> {
        if images.is_empty() {
            return Ok(());
        }
        if !vision {
            return Err(ImageError::VisionNotDeclared.into());
        }
        if !store_provided {
            return Err(ImageError::StoreUnavailable.into());
        }
        for image in images {
            image.check()?;
        }
        Ok(())
    }

    /// Checks one image of the submission: not empty, within the size bound, first bytes matching the declared
    /// type.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SessionError::Image`] wrapping [`ImageError::EmptyImage`], [`ImageError::TooLarge`] or
    /// [`ImageError::MediaTypeMismatch`].
    fn check(&self) -> SessionResult<()> {
        if self.bytes.is_empty() {
            return Err(ImageError::EmptyImage.into());
        }
        if self.bytes.len() > MAX_IMAGE_BYTES {
            return Err(ImageError::TooLarge.into());
        }
        if !matches_declared_type(self.media_type, &self.bytes) {
            return Err(ImageError::MediaTypeMismatch.into());
        }
        Ok(())
    }
}

/// Tells whether the first bytes of an image match its declared media type: the PNG signature, the JPEG start of
/// sequence, or the RIFF and WEBP markers of a WebP container.
fn matches_declared_type(media_type: ImageMediaType, bytes: &[u8]) -> bool {
    match media_type {
        ImageMediaType::Png => bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]),
        ImageMediaType::Jpeg => bytes.starts_with(&[0xFF, 0xD8, 0xFF]),
        ImageMediaType::Webp => {
            bytes.get(..4).is_some_and(|head| head == b"RIFF")
                && bytes.get(8..12).is_some_and(|tail| tail == b"WEBP")
        }
    }
}

impl std::fmt::Debug for ImageData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageData")
            .field("media_type", &self.media_type)
            .field("len", &self.bytes.len())
            .finish()
    }
}

/// The reference of an image stored with the session: the identifier the port gave it, its media type and its size
/// in bytes. The bytes themselves are not in the session state; the host port holds them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ImageRef {
    id: String,
    media_type: ImageMediaType,
    bytes: u64,
    /// The withheld mark: false by default, omitted from the written form when it is false.
    #[serde(default, skip_serializing_if = "is_false")]
    withheld: bool,
}

/// The `skip_serializing_if` predicate of the withheld mark: false is not written, so a state written before the
/// mark keeps the same text (`agent-sessions/vision#FR-5`).
#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde's skip_serializing_if hands the field over by reference, and cannot take it by value"
)]
const fn is_false(flag: &bool) -> bool {
    !*flag
}

impl ImageRef {
    /// Builds a reference from the identifier the store gave the image, its media type and its size in bytes.
    #[must_use]
    pub fn new<I: Into<String>>(id: I, media_type: ImageMediaType, bytes: u64) -> Self {
        Self {
            id: id.into(),
            media_type,
            bytes,
            withheld: false,
        }
    }

    /// Returns the identifier the store gave the image.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Returns the media type of the image.
    #[must_use]
    pub const fn media_type(&self) -> ImageMediaType {
        self.media_type
    }

    /// Returns the size of the image, in bytes.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Returns whether the reference is marked withheld: a marked reference never leaves again, whatever the turns
    /// that follow its message and after a restore (`src/session/image.sdd`). The mark is false by default and is
    /// omitted from the written form when it is false.
    pub(crate) const fn withheld(&self) -> bool {
        self.withheld
    }

    /// Marks the reference withheld, when its turn ended without a valid answer
    /// (`src/session/image.sdd`).
    pub(crate) const fn mark_withheld(&mut self) {
        self.withheld = true;
    }
}

/// A refusal at the submission of an image. Each identifier is stable and distinct; none carries the bytes of an
/// image (`agent-sessions/vision#FR-3`, `FR-4`, `FR-8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ImageError {
    /// The model profile does not declare vision: its images cannot be sent to it
    /// (`agent-sessions/vision#FR-3`).
    #[error("the model profile does not declare vision")]
    VisionNotDeclared,
    /// The host provided no image store: the bytes have nowhere to be stored.
    #[error("the host provided no image store")]
    StoreUnavailable,
    /// An image has no byte at all.
    #[error("an image must not be empty")]
    EmptyImage,
    /// An image is above [`MAX_IMAGE_BYTES`] (`agent-sessions/vision#FR-4`).
    #[error("an image must not exceed the maximum image size")]
    TooLarge,
    /// The first bytes of an image do not match its declared media type.
    #[error("the bytes of an image do not match its declared media type")]
    MediaTypeMismatch,
}

/// Storage of the bytes of images, implemented by the host.
///
/// The session state keeps [`ImageRef`] only; the bytes live here, and the library reads them back only when it
/// builds a request (`agent-sessions/vision#DEC-1`). The returned futures are `Send`. The trait is used through a
/// generic parameter only, never as a trait object.
pub trait ImageStore: Send + Sync {
    /// Stores `image` for `session` and returns its reference.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SessionError::Store`] when the host storage fails. The message it carries must not hold the
    /// bytes of an image.
    fn put(
        &self,
        session: &SessionId,
        image: &ImageData,
    ) -> impl Future<Output = SessionResult<ImageRef>> + Send;

    /// Reads back the bytes of `image` of `session`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SessionError::Store`] when the host storage fails. The message it carries must not hold the
    /// bytes of an image.
    fn get(
        &self,
        session: &SessionId,
        image: &ImageRef,
    ) -> impl Future<Output = SessionResult<Vec<u8>>> + Send;
}

/// The images the tool calls of a turn rendered, gathered as the calls complete: the synchronous bridge of the
/// modules deposits them here (`src/modules/mcp_module.rs`), and the turn reads them back to store them
/// (`src/session/image.sdd`, task 0.10.0). The bytes follow [`ImageData`]: the `Debug` of the collector shows the
/// images, whose `Debug` carries the media type and the size only, never the bytes.
///
/// The `dead_code` expectations are the ones of a delivered-ahead-of-use type: the host installs a collector and
/// the turn reads it back in the rest of the 0.10.0 lot; within the crate, the bridge deposits and the tests read.
#[derive(Debug, Default)]
#[expect(
    clippy::pub_with_shorthand,
    reason = "rustfmt rewrites pub(in crate) into pub(crate), which this lint refuses: both are the crate visibility that unreachable_pub requires"
)]
pub(crate) struct TurnImageCollector {
    images: Mutex<Vec<ImageData>>,
}

impl TurnImageCollector {
    /// Builds an empty collector.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the host installs the collector in the rest of the 0.10.0 lot; within the crate, only the tests build it"
        )
    )]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Deposits `image`, the image a tool call rendered; the collector keeps the order of the deposits.
    pub(crate) fn push(&self, image: ImageData) {
        self.images
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(image);
    }

    /// Gives back the images the collector holds, in the order they were deposited; the collector keeps them.
    #[must_use]
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the turn reads the collector in the rest of the 0.10.0 lot; nothing calls it here yet"
        )
    )]
    pub(crate) fn images(&self) -> Vec<ImageData> {
        self.images.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Gives back the images the collector holds and empties it: what the collector gave back, it does not
    /// give back anymore.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "the turn reads the collector in the rest of the 0.10.0 lot; nothing calls it here yet"
        )
    )]
    pub(crate) fn take(&self) -> Vec<ImageData> {
        let mut held = self.images.lock().unwrap_or_else(PoisonError::into_inner);
        std::mem::take(&mut held)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        IMAGE_MENTION, IMAGE_UNAVAILABLE_MENTION, ImageData, ImageError, ImageMediaType, ImageRef,
        ImageStore, KEPT_IMAGE_TURNS, MAX_IMAGE_BYTES, SessionId, SessionResult, TurnImageCollector,
    };
    use crate::session::SessionError;

    /// A store kept in memory for the tests: it holds the bytes under the identifier the port gave them.
    #[derive(Default)]
    struct MemoryImageStore {
        next: AtomicU64,
        images: Mutex<BTreeMap<ImageKey, StoredImage>>,
    }

    /// The key of a stored image: its session and the identifier the port gave it.
    type ImageKey = (String, String);

    /// What the test store keeps: the declared media type and the bytes.
    type StoredImage = (ImageMediaType, Vec<u8>);

    impl MemoryImageStore {
        fn key(session: &SessionId, id: &str) -> ImageKey {
            (session.as_str().to_owned(), id.to_owned())
        }

        fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<ImageKey, StoredImage>> {
            self.images.lock().expect("the test store lock is not poisoned")
        }
    }

    impl ImageStore for MemoryImageStore {
        fn put(
            &self,
            session: &SessionId,
            image: &ImageData,
        ) -> impl Future<Output = SessionResult<ImageRef>> + Send {
            let id = format!("img-{}", self.next.fetch_add(1, Ordering::Relaxed));
            let bytes = image.bytes().to_vec();
            let size = u64::try_from(bytes.len()).expect("a test size fits in 64 bits");
            let _replaced = self
                .lock()
                .insert(Self::key(session, &id), (image.media_type(), bytes));
            std::future::ready(Ok(ImageRef::new(id, image.media_type(), size)))
        }

        fn get(
            &self,
            session: &SessionId,
            image: &ImageRef,
        ) -> impl Future<Output = SessionResult<Vec<u8>>> + Send {
            let images = self.lock();
            match images.get(&Self::key(session, image.id())) {
                Some((_, bytes)) => std::future::ready(Ok(bytes.clone())),
                None => std::future::ready(Err(SessionError::Store(format!(
                    "no stored image `{}`",
                    image.id()
                )))),
            }
        }
    }

    // Exposes: les types d'un média se sérialisent par leur nom MIME
    #[test]
    fn media_types_serialize_as_their_mime_names() {
        for (media_type, name) in [
            (ImageMediaType::Png, "image/png"),
            (ImageMediaType::Jpeg, "image/jpeg"),
            (ImageMediaType::Webp, "image/webp"),
        ] {
            let written = serde_json::to_string(&media_type).expect("a media type serializes");
            assert_eq!(
                written,
                format!("\"{name}\""),
                "the media type must serialize as its MIME name"
            );
            let back: ImageMediaType =
                serde_json::from_str(&written).expect("a written media type deserializes");
            assert_eq!(back, media_type, "the round trip must be identical");
        }
    }

    // Must: `Debug` ne montre que le type et la taille, jamais les octets
    #[test]
    fn the_debug_of_image_data_shows_the_type_and_the_size_only() {
        let data = ImageData::new(ImageMediaType::Png, b"secret capture pixels".to_vec());
        let shown = format!("{data:?}");
        assert!(
            shown.contains("Png"),
            "the debug must show the declared media type, got {shown}"
        );
        assert!(
            shown.contains("21"),
            "the debug must show the size of the image, got {shown}"
        );
        assert!(
            !shown.contains("115"),
            "the debug must never show the bytes of an image ('s' is byte 115), got {shown}"
        );
    }

    // Exposes: `ImageRef` sérialisable (id, media_type, bytes)
    #[test]
    fn image_ref_round_trips() {
        let reference = ImageRef::new("img-1", ImageMediaType::Jpeg, 1234);
        let written = serde_json::to_string(&reference).expect("a reference serializes");
        assert_eq!(
            written, r#"{"id":"img-1","media_type":"image/jpeg","bytes":1234}"#,
            "the reference must serialize its identifier, its media type and its size"
        );
        let back: ImageRef = serde_json::from_str(&written).expect("a written reference deserializes");
        assert_eq!(back, reference, "the round trip must be identical");
        assert_eq!(back.id(), "img-1", "the round trip must keep the identifier");
        assert_eq!(
            back.media_type(),
            ImageMediaType::Jpeg,
            "the round trip must keep the media type"
        );
        assert_eq!(back.bytes(), 1234, "the round trip must keep the size");
    }

    // Must (src/session/image.sdd) : la marque est un champ d'`ImageRef`, faux par défaut et omis à l'écriture
    // quand il est faux.
    #[test]
    fn the_withheld_mark_is_omitted_when_false_and_round_trips_when_true() {
        let plain = ImageRef::new("img-1", ImageMediaType::Png, 1234);
        assert!(!plain.withheld(), "the mark is false by default");
        let plain_written = serde_json::to_string(&plain).expect("a reference serializes");
        assert!(
            !plain_written.contains("withheld"),
            "the mark is omitted from the written form when it is false, got {plain_written}"
        );

        let mut marked = ImageRef::new("img-1", ImageMediaType::Png, 1234);
        marked.mark_withheld();
        let marked_written = serde_json::to_string(&marked).expect("a reference serializes");
        assert!(
            marked_written.contains("withheld"),
            "the mark is written when it is true, got {marked_written}"
        );
        let round: ImageRef =
            serde_json::from_str(&marked_written).expect("a written reference deserializes");
        assert!(round.withheld(), "the mark survives the round trip");
        assert_eq!(round, marked, "the round trip must be identical");

        // Un document écrit avant la marque se relit avec la marque fausse.
        let before_the_mark = r#"{"id":"img-1","media_type":"image/png","bytes":1234}"#;
        let old: ImageRef =
            serde_json::from_str(before_the_mark).expect("a reference written before the mark deserializes");
        assert!(
            !old.withheld(),
            "a reference written before the mark reads back unmarked"
        );
    }

    // Exposes: les bornes et les mentions nommées par la spec
    #[test]
    fn bounds_and_mentions_match_the_spec() {
        assert_eq!(
            MAX_IMAGE_BYTES,
            4 * 1024 * 1024,
            "the size bound of one image is 4 MiB"
        );
        assert_eq!(
            KEPT_IMAGE_TURNS, 2,
            "an image is kept for two turns: its own and the next one"
        );
        assert_eq!(IMAGE_MENTION, "[image]", "the textual mention is `[image]`");
        assert_eq!(
            IMAGE_UNAVAILABLE_MENTION, "[image indisponible]",
            "the unavailable mention is `[image indisponible]`"
        );
    }

    // Must: chaque refus a un identifiant d'erreur stable et distinct, aucun ne porte d'octet
    #[test]
    fn error_identifiers_are_stable_and_distinct() {
        let errors = [
            (
                ImageError::VisionNotDeclared,
                "the model profile does not declare vision",
            ),
            (ImageError::StoreUnavailable, "the host provided no image store"),
            (ImageError::EmptyImage, "an image must not be empty"),
            (
                ImageError::TooLarge,
                "an image must not exceed the maximum image size",
            ),
            (
                ImageError::MediaTypeMismatch,
                "the bytes of an image do not match its declared media type",
            ),
        ];
        for (error, expected) in &errors {
            assert_eq!(
                error.to_string(),
                *expected,
                "each refusal keeps its documented wording"
            );
        }
        let texts: Vec<String> = errors.iter().map(|(error, _)| error.to_string()).collect();
        let distinct: std::collections::BTreeSet<&String> = texts.iter().collect();
        assert_eq!(
            distinct.len(),
            texts.len(),
            "each refusal identifier must be distinct"
        );
    }

    // Exposes: le port rangé et relit les octets ; le futur rendu est Send (partageable entre tâches)
    #[tokio::test]
    async fn the_store_stores_and_reads_back_its_bytes() {
        let store = std::sync::Arc::new(MemoryImageStore::default());
        let session = SessionId::new("s-1").expect("a non-empty text makes a session identifier");
        let image = ImageData::new(ImageMediaType::Webp, b"webp bytes".to_vec());
        let store_for_task = std::sync::Arc::clone(&store);
        let session_for_task = session.clone();
        let handle = tokio::spawn(async move {
            store_for_task
                .put(&session_for_task, &image)
                .await
                .expect("the put must succeed")
        });
        let placed = handle.await.expect("the storing task must not panic");
        assert_eq!(
            placed.media_type(),
            ImageMediaType::Webp,
            "the reference carries the declared media type"
        );
        assert_eq!(placed.bytes(), 10, "the reference carries the size of the image");
        let bytes = store
            .get(&session, &placed)
            .await
            .expect("the stored image must be read back");
        assert_eq!(bytes, b"webp bytes", "the store reads back the bytes it stored");
    }

    // Exposes: la relecture d'une référence inconnue échoue par une erreur de stockage
    #[tokio::test]
    async fn reading_a_reference_the_store_never_received_fails() {
        let store = MemoryImageStore::default();
        let session = SessionId::new("s-1").expect("a non-empty text makes a session identifier");
        let unknown = ImageRef::new("img-unknown", ImageMediaType::Png, 4);
        let result = store.get(&session, &unknown).await;
        assert!(
            matches!(result, Err(SessionError::Store(_))),
            "a read of a reference the store never received must fail with a store error, got {result:?}"
        );
    }

    // Scenario: les images d'un tool sont rendues à part (collecteur d'images du tour, côté dépôt)
    #[test]
    fn the_turn_image_collector_keeps_the_images_in_order_and_drains_on_take() {
        let collector = TurnImageCollector::new();
        assert!(collector.images().is_empty(), "a new collector holds no image");
        let png = ImageData::new(ImageMediaType::Png, vec![1, 2, 3]);
        let jpeg = ImageData::new(ImageMediaType::Jpeg, vec![4, 5]);
        collector.push(png.clone());
        collector.push(jpeg.clone());
        assert_eq!(
            collector.images(),
            vec![png.clone(), jpeg.clone()],
            "the images are kept in the order they were pushed"
        );
        let taken = collector.take();
        assert_eq!(
            taken,
            vec![png, jpeg],
            "take renders the images the collector holds"
        );
        assert!(
            collector.take().is_empty(),
            "take drains the collector: a second take finds nothing"
        );
    }

    #[test]
    fn the_turn_image_collector_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TurnImageCollector>();
    }
}
