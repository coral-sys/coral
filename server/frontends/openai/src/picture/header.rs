//! What a picture's file says in its header: its format, width and height, read and bounded before
//! a decoder sees the file.

use super::{PictureError, MAX_PIXELS, MAX_SIDE};

/// A file whose bytes can be read one at a time, without decoding all of it.
pub(super) trait File {
    /// Its length in bytes.
    fn long(&self) -> usize;
    /// Byte `i`, or `None` past the end.
    fn at(&self, i: usize) -> Option<u8>;
    /// Whether `bytes` are at offset `at`.
    fn has(&self, at: usize, bytes: &[u8]) -> bool {
        bytes
            .iter()
            .enumerate()
            .all(|(i, b)| self.at(at + i) == Some(*b))
    }
    /// The big-endian number in the `long` bytes at offset `at`.
    fn number(&self, at: usize, long: usize) -> Option<u32> {
        (at..at + long).try_fold(0, |n, i| self.at(i).map(|b| n << 8 | u32::from(b)))
    }
}

impl File for [u8] {
    fn long(&self) -> usize {
        self.len()
    }

    fn at(&self, i: usize) -> Option<u8> {
        self.get(i).copied()
    }
}

/// The formats that are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// PNG.
    Png,
    /// JPEG with this many color components: 1, 3 or 4.
    Jpeg {
        /// The number of color components.
        parts: u8,
    },
}

/// A picture's header, as [`read`] returns it: at least one pixel, and within the size limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Header {
    /// The file's format.
    pub kind: Kind,
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
}

/// The first bytes of every PNG file.
const PNG: &[u8] = b"\x89PNG\r\n\x1a\n";

/// The most bytes that deflate makes of one byte: a run of 258 bytes costs two bits.
const MOST_INFLATED: u64 = 1032;

/// The most pixels that one byte of a JPEG can hold. Each group of blocks takes at least one bit,
/// and in the accepted forms a group is at most 16 x 16 pixels.
const MOST_PIXELS_A_BYTE: u64 = 8 * 16 * 16;

/// The header of `file`. Refused: another format, a broken header, a picture past the size limits,
/// or more pixels than a file of this length can hold. A file that passes has one of the forms for
/// which [`super::decode_bound`] holds.
pub(super) fn read<F: File + ?Sized>(file: &F) -> Result<Header, PictureError> {
    let (header, holds) = if file.has(0, PNG) {
        png(file)?
    } else if file.has(0, b"\xFF\xD8\xFF") {
        jpeg(file)?
    } else {
        return Err(PictureError::Form);
    };
    let Header { width, height, .. } = header;
    if width == 0 || height == 0 {
        return Err(PictureError::Header);
    }
    let pixels = u64::from(width) * u64::from(height);
    if width > MAX_SIDE || height > MAX_SIDE || pixels > MAX_PIXELS {
        return Err(PictureError::TooLarge { width, height });
    }
    if pixels > holds {
        Err(PictureError::HeaderLies)
    } else {
        Ok(header)
    }
}

/// A PNG's header, and the most pixels that a file of its length can hold. `IHDR` must be the first
/// chunk and 13 bytes long.
fn png<F: File + ?Sized>(file: &F) -> Result<(Header, u64), PictureError> {
    let number = |at| file.number(at, 4).ok_or(PictureError::Header);
    if number(8)? != 13 || !file.has(12, b"IHDR") {
        return Err(PictureError::Header);
    }
    let (width, height) = (number(16)?, number(20)?);
    let bits: u64 = match (file.at(25), file.at(24)) {
        (Some(0), Some(depth @ (1 | 2 | 4 | 8 | 16)))
        | (Some(3), Some(depth @ (1 | 2 | 4 | 8))) => depth.into(),
        (Some(2), Some(depth @ (8 | 16))) => 3 * u64::from(depth),
        (Some(4), Some(depth @ (8 | 16))) => 2 * u64::from(depth),
        (Some(6), Some(depth @ (8 | 16))) => 4 * u64::from(depth),
        _ => return Err(PictureError::Header),
    };
    Ok((
        Header {
            kind: Kind::Png,
            width,
            height,
        },
        8 * MOST_INFLATED * file.long() as u64 / bits,
    ))
}

/// A JPEG's header, and the most pixels that a file of its length can hold. The segments are read
/// up to the first frame header and on to the first scan. **Only these forms are accepted.** Any
/// other is refused with [`PictureError::JpegKind`], even if it is valid:
/// - 8 bits a sample, Huffman coding, and 1, 3 or 4 color components;
/// - every component sampled 1 x 1, except that the first of three may also be 2 x 1, 1 x 2 or 2 x
///   2;
/// - a baseline or extended frame whose first scan has all components, or a progressive frame of 1
///   or 3 components.
///
/// **Only fill bytes (0xFF) may come between two segments.** The decoder skips some other bytes
/// there and takes the next marker after them. A file with such bytes could be read in two ways:
/// this function would judge the frame that is shown, and the decoder would read one that is
/// hidden.
fn jpeg<F: File + ?Sized>(file: &F) -> Result<(Header, u64), PictureError> {
    let byte = |at| file.at(at).ok_or(PictureError::Header);
    let two = |at| file.number(at, 2).ok_or(PictureError::Header);
    let (mut at, mut frame) = (2, None);
    loop {
        if byte(at)? != 0xFF {
            return Err(PictureError::Header);
        }
        while byte(at)? == 0xFF {
            at += 1;
        }
        let marker = byte(at)?;
        at += 1;
        // 0 is not a marker, and the others have no length field. The end of the image (0xD9) is
        // one of them, and no scan has come yet.
        if matches!(marker, 0 | 0x01 | 0xD0..=0xD9) {
            return Err(PictureError::Header);
        }
        let long = two(at)?;
        match marker {
            0xC0..=0xC2 => {
                let (bits, height, width, parts) =
                    (byte(at + 2)?, two(at + 3)?, two(at + 5)?, byte(at + 7)?);
                if frame.is_some() {
                    return Err(PictureError::Header);
                }
                if bits != 8 || !matches!(parts, 1 | 3 | 4) || (marker == 0xC2 && parts == 4) {
                    return Err(PictureError::JpegKind);
                }
                for part in 0..usize::from(parts) {
                    match (part, parts, byte(at + 9 + 3 * part)?) {
                        (_, _, 0x11) | (0, 3, 0x21 | 0x12 | 0x22) => {}
                        _ => return Err(PictureError::JpegKind),
                    }
                }
                frame = Some((
                    Header {
                        kind: Kind::Jpeg { parts },
                        width,
                        height,
                    },
                    parts,
                    marker == 0xC2,
                ));
            }
            // 0xC4 (Huffman tables), 0xC8 (reserved) and 0xCC (arithmetic coding tables) are not
            // frames.
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return Err(PictureError::JpegKind),
            0xDA => {
                let (header, parts, progressive) = frame.ok_or(PictureError::Header)?;
                if !progressive && byte(at + 2)? != parts {
                    return Err(PictureError::JpegKind);
                }
                return Ok((header, MOST_PIXELS_A_BYTE * file.long() as u64));
            }
            _ => {}
        }
        if long < 2 {
            return Err(PictureError::Header);
        }
        at += long as usize;
    }
}

/// How a picture is turned or mirrored before it is read (EXIF tag 0x0112), 1 to 8. 1 leaves it as
/// it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Orientation(u8);

impl Orientation {
    /// Leaves the picture as it is.
    pub(super) const NONE: Orientation = Orientation(1);

    /// The orientation in the EXIF block `exif`, with or without the leading `Exif\0\0`. `None`
    /// when the block names none or an invalid one, or is broken.
    pub(super) fn of_exif(exif: &[u8]) -> Option<Orientation> {
        let exif = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
        let little = match exif.get(..4)? {
            b"II*\0" => true,
            b"MM\0*" => false,
            _ => return None,
        };
        let number = |at: usize, long: usize| {
            let bytes = exif.get(at..at.checked_add(long)?)?;
            let join = |n: u32, b: &u8| n << 8 | u32::from(*b);
            Some(if little {
                bytes.iter().rev().fold(0, join)
            } else {
                bytes.iter().fold(0, join)
            })
        };
        let table = usize::try_from(number(4, 4)?).ok()?;
        let entries = usize::try_from(number(table, 2)?).ok()?;
        for i in 0..entries {
            let at = table + 2 + 12 * i;
            if number(at, 2)? == 0x0112 {
                let long = match number(at + 2, 2)? {
                    1 => 1,
                    3 => 2,
                    4 => 4,
                    _ => return None,
                };
                return Orientation::of(number(at + 8, long)?);
            }
        }
        None
    }

    /// The orientation in the XMP text `xmp`, found by the same pattern as in Pillow
    /// (`Image.getexif`: `tiff:Orientation(="|>)([0-9])`): one digit, whatever follows it, and no
    /// quotes but `"`.
    pub(super) fn of_xmp(xmp: &[u8]) -> Option<Orientation> {
        const TAG: &[u8] = b"tiff:Orientation";
        xmp.windows(TAG.len() + 3)
            .filter(|w| w.starts_with(TAG))
            .find_map(|w| match &w[TAG.len()..] {
                [b'=', b'"', d @ b'0'..=b'9'] | [b'>', d @ b'0'..=b'9', _] => {
                    Some(u32::from(d - b'0'))
                }
                _ => None,
            })
            .and_then(Orientation::of)
    }

    fn of(n: u32) -> Option<Orientation> {
        u8::try_from(n)
            .ok()
            .filter(|n| (1..=8).contains(n))
            .map(Orientation)
    }

    /// Whether turning exchanges the width and the height.
    pub(super) fn swaps_width_and_height(self) -> bool {
        self.0 >= 5
    }

    /// Where the pixel at column `x` and row `y` of the turned picture is in the file's picture,
    /// which is `width` by `height`: its column and row.
    pub(super) fn from(self, x: usize, y: usize, width: usize, height: usize) -> (usize, usize) {
        match self.0 {
            2 => (width - 1 - x, y),
            3 => (width - 1 - x, height - 1 - y),
            4 => (x, height - 1 - y),
            5 => (y, x),
            6 => (y, height - 1 - x),
            7 => (width - 1 - y, height - 1 - x),
            8 => (width - 1 - y, x),
            _ => (x, y),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PNG's first 26 bytes, and `more` bytes behind them.
    fn png_of(width: u32, height: u32, more: usize) -> Vec<u8> {
        let mut file = [
            PNG,
            &13u32.to_be_bytes(),
            b"IHDR",
            &width.to_be_bytes(),
            &height.to_be_bytes(),
            &[8, 2],
        ]
        .concat();
        file.resize(file.len() + more, 0);
        file
    }

    /// A JPEG up to its first scan: a comment, a frame with marker `marker` and three components,
    /// `width` by `height`, and a scan of `first` of them. `more` zero bytes follow.
    fn jpeg_with(marker: u8, width: u16, height: u16, first: u8, more: usize) -> Vec<u8> {
        let mut file = b"\xFF\xD8\xFF\xFE\x00\x04hi\xFF\xFF".to_vec();
        file.extend_from_slice(&[marker, 0, 17, 8]);
        file.extend_from_slice(&height.to_be_bytes());
        file.extend_from_slice(&width.to_be_bytes());
        file.push(3);
        file.extend_from_slice(&[1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0, 0xFF, 0xDA, 0, 12, first]);
        file.resize(file.len() + more, 0);
        file
    }

    fn jpeg_of(marker: u8, width: u16, height: u16, more: usize) -> Vec<u8> {
        jpeg_with(marker, width, height, 3, more)
    }

    fn read(file: &[u8]) -> Result<Header, PictureError> {
        super::read(file)
    }

    /// **The width and the height are read, not exchanged**, in both forms.
    #[test]
    fn a_header_is_read() {
        assert_eq!(
            read(&png_of(30, 20, 99)),
            Ok(Header {
                kind: Kind::Png,
                width: 30,
                height: 20
            })
        );
        let kind = Kind::Jpeg { parts: 3 };
        assert_eq!(
            read(&jpeg_of(0xC2, 30, 20, 99)),
            Ok(Header {
                kind,
                width: 30,
                height: 20
            })
        );
    }

    /// **Too many pixels, or a side too long, are refused with the header's own numbers**; the
    /// largest picture taken passes.
    #[test]
    fn too_many_pixels_are_refused() {
        for (width, height) in [
            (100_000, 100_000),
            (65_536, 1),
            (1, 65_536),
            (8192, 4097),
            (u32::MAX, u32::MAX),
        ] {
            assert_eq!(
                read(&png_of(width, height, 1 << 20)),
                Err(PictureError::TooLarge { width, height })
            );
        }
        assert!(read(&png_of(8192, 4096, 1 << 20)).is_ok());
    }

    /// **A header that names more pixels than its file can hold is refused**, in both forms.
    #[test]
    fn a_header_that_lies_is_refused() {
        assert_eq!(
            read(&png_of(5000, 5000, 100)),
            Err(PictureError::HeaderLies)
        );
        assert_eq!(
            read(&jpeg_of(0xC0, 5000, 5000, 100)),
            Err(PictureError::HeaderLies)
        );
    }

    /// **Only the listed forms of a JPEG pass.** Tried are each sampling of the first of three
    /// components and of the second, a first scan of one component in a baseline and in a
    /// progressive frame, and bytes between segments. How much memory the decoder takes for the
    /// forms that pass is measured in `memory_tests.rs`.
    #[test]
    fn only_the_listed_forms_of_a_jpeg_pass() {
        let kind = |file: &[u8]| read(file).map(drop);
        for first in 0..=0x55u8 {
            let mut file = jpeg_of(0xC0, 30, 20, 99);
            file[20] = first;
            let want = if matches!(first, 0x11 | 0x21 | 0x12 | 0x22) {
                Ok(())
            } else {
                Err(PictureError::JpegKind)
            };
            assert_eq!(kind(&file), want, "{first:x}");
            (file[20], file[23]) = (0x11, first);
            let want = if first == 0x11 {
                Ok(())
            } else {
                Err(PictureError::JpegKind)
            };
            assert_eq!(kind(&file), want, "{first:x} for the second part");
        }
        assert_eq!(
            kind(&jpeg_with(0xC0, 30, 20, 1, 99)),
            Err(PictureError::JpegKind),
            "scans of their own"
        );
        assert_eq!(
            kind(&jpeg_with(0xC2, 30, 20, 1, 99)),
            Ok(()),
            "progressive, scans of their own"
        );
        // Fill bytes between segments are skipped; any other byte is refused.
        let wrong = Err(PictureError::Header);
        for (junk, want) in [
            (&b"\xFF"[..], Ok(())),
            (b"\xFF\xFF\xFF", Ok(())),
            (b"\xFF\0", wrong),
            (b"\0", wrong),
            (b"a", wrong),
        ] {
            let whole = jpeg_of(0xC0, 30, 20, 99);
            assert_eq!(
                kind(&[&whole[..8], junk, &whole[8..]].concat()),
                want,
                "{junk:?}"
            );
        }
    }

    /// **Another format, a broken header and a JPEG of another kind are each refused by name.**
    #[test]
    fn other_files_are_refused() {
        for file in [
            &b""[..],
            b"GIF89a",
            b"RIFF\0\0\0\0WEBPVP8 ",
            b"<svg/>",
            b"\x89PNG",
        ] {
            assert_eq!(read(file), Err(PictureError::Form));
        }
        for file in [
            PNG,
            &png_of(9, 9, 0)[..20],
            &png_of(0, 9, 9),
            &[&png_of(9, 9, 0)[..24], &[0, 2]].concat(),
            &[&png_of(9, 9, 0)[..24], &[16, 3, 0]].concat(),
            b"\xFF\xD8\xFF",
            &jpeg_of(0xC0, 9, 9, 0)[..18],
            b"\xFF\xD8\xFF\xDA\x00\x08",
            &jpeg_of(0xC0, 9, 0, 9),
        ] {
            assert_eq!(read(file), Err(PictureError::Header), "{file:?}");
        }
        for marker in [0xC3, 0xC9] {
            assert_eq!(
                read(&jpeg_of(marker, 9, 9, 99)),
                Err(PictureError::JpegKind)
            );
        }
    }

    /// **The orientation is found in both byte orders**, and a broken or invalid one gives `None`.
    #[test]
    fn an_orientation_is_read() {
        let big = b"Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0";
        let little = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x08\0\0\0";
        assert_eq!(
            (Orientation::of_exif(big), Orientation::of_exif(little)),
            (Some(Orientation(6)), Some(Orientation(8)))
        );
        assert_eq!(
            (
                Orientation::of_exif(&big[..20]),
                Orientation::of_exif(b"II*\0\xFF\xFF\xFF\xFF")
            ),
            (None, None)
        );
        assert_eq!(
            Orientation::of_xmp(br#"<a tiff:Orientation="3"/>"#),
            Some(Orientation(3))
        );
        assert_eq!(
            Orientation::of_xmp(b"<tiff:Orientation>9</tiff:Orientation>"),
            None
        );
        // Pillow's pattern does the same.
        assert_eq!(
            Orientation::of_xmp(br#"<a tiff:Orientation="60"/>"#),
            Some(Orientation(6))
        );
        assert_eq!(Orientation::of_xmp(b"<a tiff:Orientation='6'/>"), None);
    }

    /// **Each of the eight orientations takes each pixel of the file exactly once.**
    /// `tests/pictures.rs` of coral-openai-goldens checks against Pillow where each pixel goes.
    #[test]
    fn a_turn_loses_no_pixel() {
        let (width, height) = (3usize, 2usize);
        for n in 1..=8 {
            let orientation = Orientation(n);
            let (w, h) = if orientation.swaps_width_and_height() {
                (height, width)
            } else {
                (width, height)
            };
            let mut seen: Vec<_> = (0..w * h)
                .map(|i| orientation.from(i % w, i / w, width, height))
                .collect();
            seen.sort_unstable();
            seen.dedup();
            assert!(
                seen.len() == 6 && seen.iter().all(|(x, y)| *x < width && *y < height),
                "{n}: {seen:?}"
            );
        }
    }
}
