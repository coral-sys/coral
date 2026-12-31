//! **A picture in a chat request**: from the text of an `image_url` part to the bytes that the
//! model reads, three planes of 8-bit samples at the model's own [`PictureSize`] ([`of_url`]).
//! Plain Rust outside the claim, as the tokenizer is. Scaling the bytes, `(b / 255 - 0.5) / 0.5`,
//! is an operator of the model's graph and is not done here. What differs from model to model is
//! data ([`PictureForm`]).
//!
//! **The reference** is one of the two ways in which transformers 5.12.1 reads a picture.
//! `image_utils.load_image` opens the file with Pillow, turns it as its EXIF orientation says and
//! converts it to RGB (`image_utils.py:505-506`). Then `Gemma3ImageProcessor` in its default form
//! resizes it with torchvision, bilinear with antialiasing, on 8-bit pixels
//! (`image_processing_backends.py:230`). On a processor with AVX2 that resize uses integer
//! arithmetic, which is what this module reproduces; without AVX2 it uses floating point. vLLM
//! 0.34.0 opens a file in this way too, except that it lays a transparent picture on white. The
//! other way, a URL or a path given to the processor itself (`load_image_as_tensor`,
//! `image_utils.py:511`), does not turn the picture and is not followed. `tests/pictures.rs` of
//! coral-openai-goldens checks this module against the first way.
//!
//! **A picture is untrusted input**, so each limit is checked before the memory that it limits is
//! taken:
//! 1. The text is a `data:` URL in base64. The server fetches nothing.
//! 2. Its length bounds the file ([`MAX_FILE`]).
//! 3. The first bytes must say PNG or JPEG; every other format is refused.
//! 4. The width and height in the header are bounded ([`MAX_SIDE`], [`MAX_PIXELS`]), and a file too
//!    short to hold that many pixels is refused.
//! 5. Only a short list of JPEG forms is accepted (`header.rs`), so that one bound holds for what
//!    the decoder takes ([`decode_bound`]).
//!
//! [`look`] makes all these checks on the text of the URL, without decoding it, and [`of_url`]
//! makes them again before it allocates. The decoders are `png` and `zune-jpeg`, which forbid
//! `unsafe` code as they are built here. The crates below `png` do have some: `crc32fast` and
//! `simd-adler32` for their checksums, and `flate2`, of which reading a PNG uses only the
//! checksums.
//!
//! **Where it differs from the reference**, it refuses more, valid pictures too:
//! - formats other than PNG and JPEG;
//! - a JPEG that has 12-bit samples, arithmetic coding or lossless compression; one with sampling
//!   factors other than 1 x 1, 2 x 1, 1 x 2 and 2 x 2 for the first of three components and 1 x 1
//!   for all others (4:1:1 is one that is in use); a baseline one with a scan for each component;
//!   and a progressive one with four components;
//! - a JPEG with a byte between two segments that is not a fill byte (Pillow skips it);
//! - a JPEG with damaged data, which Pillow fills with grey (a progressive scan that only ends
//!   early is filled here too);
//! - a PNG with an unknown chunk that is marked as critical (Pillow skips it), or whose pixels end
//!   a row or more too early (Pillow leaves those rows black).
//!
//! A wrong checksum counts where it does in Pillow: in the chunks before the pixels, and for the
//! pixels' own when it is in the chunk of the last row. Nothing after the pixels makes a file
//! refused. The same tests check this against Pillow's own answers.
//!
//! One difference refuses nothing: an orientation that a PNG gives only in its text chunks (XMP, or
//! `Raw profile type exif`) is not read.

mod base64;
mod decode;
mod header;
#[cfg(test)]
mod memory_tests;
mod resize;
mod tokens;

pub use tokens::PictureForm;
pub(crate) use tokens::{expand, place_tokens};

/// **The size at which a model reads a picture**, whatever size it was sent in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PictureSize {
    /// The rows of a picture.
    pub rows: usize,
    /// The pixels of a row.
    pub columns: usize,
}

impl PictureSize {
    /// The bytes of a picture of this size: a red, a green and a blue plane, one byte a pixel in
    /// each.
    pub const fn bytes(self) -> usize {
        3 * self.rows * self.columns
    }
}

/// The longest file taken, in bytes.
pub const MAX_FILE: usize = 32 << 20;

/// The greatest width and height accepted: the most that a JPEG header can say.
pub const MAX_SIDE: u32 = 65_535;

/// The most pixels of a picture as it is sent. vLLM takes 178,956,970.
pub const MAX_PIXELS: u64 = 1 << 25;

/// What a decoder takes beside the pixels, whatever their number, for a JPEG and for a PNG. For a
/// JPEG: its tables and what it keeps of the header. For a PNG: its own buffers and its chunks,
/// which are limited to 4 MiB and are held twice while the last is read.
const BESIDE: (u64, u64) = (1 << 18, 9 << 20);

/// **The most memory that a decoder takes for a picture of this size**, in bytes, for a PNG or an
/// accepted form of JPEG. It is 10 bytes a pixel, with both sides rounded up to whole groups of 16,
/// and 10 more rows, since a decoder works on rows of groups in buffers of its own, which matter in
/// a wide and low picture; and the part that does not depend on the size (`BESIDE`). At
/// [`MAX_PIXELS`] and any side it is under 362 MB. `memory_tests.rs` checks the decoders against
/// it, over thousands of drawn files. A form for which it does not hold must not be accepted
/// (`header.rs`).
pub const fn decode_bound(png: bool, width: u32, height: u32) -> u64 {
    let beside = if png { BESIDE.1 } else { BESIDE.0 };
    10 * (width as u64 + 15) * (height as u64 + 15 + 10) + beside
}

/// **Why a picture is refused** (each a 400).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PictureError {
    /// Not a `data:image/...;base64,` URL.
    NotData,
    /// The base64 text has a wrong length or a wrong letter.
    Base64,
    /// The file is longer than [`MAX_FILE`].
    LongFile,
    /// The first bytes are not those of a PNG or a JPEG.
    Form,
    /// A JPEG of a form that is not read.
    JpegKind,
    /// The header is broken, or names no pixels.
    Header,
    /// The header's width or height is over [`MAX_SIDE`], or it has more than [`MAX_PIXELS`]
    /// pixels.
    TooLarge {
        /// The width.
        width: u32,
        /// The height.
        height: u32,
    },
    /// The header names more pixels than a file of this length can hold.
    HeaderLies,
    /// The file is damaged or cut off.
    Broken,
}

impl std::fmt::Display for PictureError {
    /// The refusal in words for a client.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PictureError::NotData => f.write_str(
                "image_url.url must be a data URL (data:image/png;base64,...): this server fetches no picture",
            ),
            PictureError::Base64 => f.write_str("the picture's base64 text has a wrong length or a wrong letter"),
            PictureError::LongFile => write!(f, "the picture's file is longer than {MAX_FILE} bytes"),
            PictureError::Form => f.write_str("the picture is neither a PNG nor a JPEG file"),
            PictureError::JpegKind => f.write_str(
                "the picture is a JPEG of a kind this server does not read: save it again as an ordinary JPEG or a PNG",
            ),
            PictureError::Header => f.write_str("the picture's header is broken"),
            PictureError::TooLarge { width, height } => write!(
                f,
                "the picture is {width} x {height} pixels; at most {MAX_PIXELS} pixels and {MAX_SIDE} a side are served"
            ),
            PictureError::HeaderLies => f.write_str("the picture's header names more pixels than its file can hold"),
            PictureError::Broken => f.write_str("the picture's file is damaged or cut off"),
        }
    }
}

impl std::error::Error for PictureError {}

/// **Checks whether the text of an `image_url` can be read as a picture**: every check that needs
/// only its letters and its header. It allocates nothing.
pub fn look(url: &[u8]) -> Result<(), PictureError> {
    header::read(&base64::Text::of(url)?).map(drop)
}

/// **The picture in the text of an `image_url`**, as a model of size `to` reads it:
/// [`PictureSize::bytes`] bytes. `now` says how many chats are having their pictures read, this one
/// included, since they share the host's cores. It is called once the picture is decoded.
pub fn of_url(
    url: &[u8],
    to: PictureSize,
    now: &dyn Fn() -> usize,
) -> Result<Vec<u8>, PictureError> {
    let text = base64::Text::of(url)?;
    let header = header::read(&text)?;
    let file = text.file();
    let drawn = decode::decode(&file, &header)?;
    drop(file);
    Ok(resized(&drawn, to, now()))
}

/// **The picture in the PNG or JPEG file `file`**, as a model of size `to` reads it:
/// [`PictureSize::bytes`] bytes. It is resized with the threads that a picture read alone gets.
pub fn of_file(file: &[u8], to: PictureSize) -> Result<Vec<u8>, PictureError> {
    Ok(resized(&decode::decode(file, &header::read(file)?)?, to, 1))
}

fn resized(drawn: &decode::Drawn, to: PictureSize, now: usize) -> Vec<u8> {
    resize::resize(now, (drawn.width(), drawn.height()), to, |y, row| {
        drawn.row(y, row)
    })
}
