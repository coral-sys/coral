//! The pixels of a file whose header was read and bounded. The decoder's output is kept as it came.
//! Each row is converted to red, green and blue when it is asked for, as Pillow's `convert("RGB")`
//! does it.

use super::header::{Header, Kind, Orientation};
use super::{PictureError, MAX_SIDE};
use png::{BitDepth, ColorType};
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

/// The decoder's limit, in bytes, for the PNG chunks that it keeps beside the pixels.
const PNG_CHUNKS: usize = 4 << 20;

/// The most scans (passes over the pixels) that a JPEG may have. Encoders write about ten.
const JPEG_SCANS: usize = 64;

/// How a decoded pixel becomes red, green and blue.
enum Form {
    /// `bits` bits a pixel, 8 at most, with the first pixel in a byte's high bits. The value is an
    /// index into `table`.
    Table {
        /// The bits of a pixel.
        bits: usize,
        /// The color of each value.
        table: Vec<[u8; 3]>,
    },
    /// A 16-bit grey. Pillow clips it at 255 and does not scale it.
    Grey16,
    /// `long` bytes a pixel; `rgb` says which of them are red, green and blue. Alpha is dropped,
    /// and a 16-bit sample gives its high byte.
    Samples {
        /// The bytes of a pixel.
        long: usize,
        /// The offsets of red, green and blue in a pixel.
        rgb: [usize; 3],
    },
    /// Cyan, magenta, yellow and black, each inverted, as Adobe writes them.
    Cmyk,
}

/// **A decoded picture.**
pub(super) struct Drawn {
    form: Form,
    samples: Vec<u8>,
    /// The bytes of a row of `samples`.
    row: usize,
    /// The file's own width and height.
    size: (usize, usize),
    orientation: Orientation,
}

impl Drawn {
    /// The width, once turned.
    pub(super) fn width(&self) -> usize {
        if self.orientation.swaps_width_and_height() {
            self.size.1
        } else {
            self.size.0
        }
    }

    /// The height, once turned.
    pub(super) fn height(&self) -> usize {
        if self.orientation.swaps_width_and_height() {
            self.size.0
        } else {
            self.size.1
        }
    }

    /// Writes row `y` of the turned picture into `out`: three bytes a pixel.
    pub(super) fn row(&self, y: usize, out: &mut [u8]) {
        let (width, height) = self.size;
        // The common case: nothing to turn, and the samples are red, green and blue already.
        if self.orientation == Orientation::NONE
            && matches!(
                self.form,
                Form::Samples {
                    long: 3,
                    rgb: [0, 1, 2]
                }
            )
        {
            out.copy_from_slice(&self.samples[y * self.row..][..3 * width]);
            return;
        }
        for (x, pixel) in out.chunks_exact_mut(3).enumerate() {
            let (x, y) = self.orientation.from(x, y, width, height);
            pixel.copy_from_slice(&self.pixel(x, &self.samples[y * self.row..]));
        }
    }

    /// Pixel `x` of the file's row at the start of `row`.
    fn pixel(&self, x: usize, row: &[u8]) -> [u8; 3] {
        match &self.form {
            Form::Table { bits, table } => {
                let shift = 8 - bits - x * bits % 8;
                table[usize::from(row[x * bits / 8] >> shift) & (table.len() - 1)]
            }
            Form::Grey16 => [if row[2 * x] == 0 { row[2 * x + 1] } else { 255 }; 3],
            Form::Samples { long, rgb } => rgb.map(|i| row[long * x + i]),
            Form::Cmyk => {
                let black = u32::from(row[4 * x + 3]);
                [0, 1, 2].map(|i| {
                    let ink = u32::from(255 - row[4 * x + i]) * black + 128;
                    black.saturating_sub((ink + (ink >> 8)) >> 8) as u8
                })
            }
        }
    }
}

/// The pixels of `file`, whose header is `header`.
pub(super) fn decode(file: &[u8], header: &Header) -> Result<Drawn, PictureError> {
    let size = (header.width as usize, header.height as usize);
    match header.kind {
        Kind::Png => png(file, size),
        Kind::Jpeg { parts } => jpeg(file, size, parts),
    }
}

/// Refuses a PNG with a wrong checksum in a chunk before its pixels, as Pillow does.
fn sums_before_pixels(file: &[u8]) -> Result<(), PictureError> {
    // After the eight-byte signature come the chunks. Each has a length, a type, its data, and a
    // checksum of the type and the data.
    let mut rest = file.get(8..).unwrap_or_default();
    loop {
        let (long, chunk) = rest.split_first_chunk().ok_or(PictureError::Broken)?;
        if chunk.starts_with(b"IDAT") {
            return Ok(());
        }
        let (summed, behind) = chunk
            .split_at_checked(4 + u32::from_be_bytes(*long) as usize)
            .ok_or(PictureError::Broken)?;
        let (said, next) = behind.split_first_chunk().ok_or(PictureError::Broken)?;
        let mut sum = flate2::Crc::new();
        sum.update(summed);
        if sum.sum() != u32::from_be_bytes(*said) {
            return Err(PictureError::Broken);
        }
        rest = next;
    }
}

/// How many rows an interlaced PNG has over its seven passes. `PASSES` gives each pass's first
/// column, its first row and the step between its rows. A pass without a column in the picture has
/// no rows.
fn interlaced_rows((width, height): (usize, usize)) -> usize {
    const PASSES: [(usize, usize, usize); 7] = [
        (0, 0, 8),
        (4, 0, 8),
        (0, 4, 8),
        (2, 0, 4),
        (0, 2, 4),
        (1, 0, 2),
        (0, 1, 2),
    ];
    let of_pass = |(column, row, step): (usize, usize, usize)| {
        if width > column {
            height.saturating_sub(row).div_ceil(step)
        } else {
            0
        }
    };
    PASSES.into_iter().map(of_pass).sum()
}

/// A PNG's pixels, row by row into a buffer of the size that the header names.
fn png(file: &[u8], size: (usize, usize)) -> Result<Drawn, PictureError> {
    sums_before_pixels(file)?;
    let broken = |_| PictureError::Broken;
    let mut options = png::DecodeOptions::default();
    options.set_ignore_text_chunk(true);
    options.set_ignore_iccp_chunk(true);
    // The checksums that count are those that Pillow checks: `sums_before_pixels` checks the chunks
    // before the pixels, and the decoder checks the pixel data's own (Adler-32).
    options.set_ignore_crc(true);
    options.set_ignore_adler32(false);
    let mut decoder = png::Decoder::new_with_options(std::io::Cursor::new(file), options);
    decoder.set_limits(png::Limits { bytes: PNG_CHUNKS });
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(broken)?;
    let (colour, depth) = (reader.info().color_type, reader.info().bit_depth);
    let palette = reader
        .info()
        .palette
        .as_deref()
        .unwrap_or_default()
        .to_vec();
    if (reader.info().width as usize, reader.info().height as usize) != size {
        return Err(PictureError::Broken);
    }
    let (bits, interlaced) = (depth as usize, reader.info().interlaced);
    let row = reader
        .output_line_size(reader.info().width)
        .ok_or(PictureError::Broken)?;
    let mut samples = vec![0; row * size.1];
    let rows = if interlaced {
        interlaced_rows(size)
    } else {
        size.1
    };
    let mut read = 0;
    loop {
        match reader.next_interlaced_row() {
            Ok(Some(line)) => match line.interlace() {
                png::InterlaceInfo::Adam7(pass) => {
                    let pixel = (colour.samples() * bits) as u8;
                    png::expand_interlaced_row(&mut samples, row, line.data(), pass, pixel);
                }
                png::InterlaceInfo::Null(_) => {
                    samples[read * row..][..row].copy_from_slice(line.data())
                }
            },
            Ok(None) => break,
            // After the last row the decoder looks for the next chunk. All pixels are there by
            // then, and Pillow accepts a file that ends here.
            Err(png::DecodingError::IoError(_)) if read == rows => break,
            Err(_) => return Err(PictureError::Broken),
        }
        read += 1;
    }
    // An orientation may come after the pixels. As in Pillow, an error there refuses nothing.
    let _end = reader.finish();
    let orientation = reader
        .info()
        .exif_metadata
        .as_deref()
        .and_then(Orientation::of_exif)
        .unwrap_or(Orientation::NONE);
    let sample = if depth == BitDepth::Sixteen { 2 } else { 1 };
    let form = match colour {
        ColorType::Grayscale if depth == BitDepth::Sixteen => Form::Grey16,
        ColorType::Grayscale => {
            let last = (1usize << bits) - 1;
            Form::Table {
                bits,
                table: (0..=last).map(|v| [(v * 255 / last) as u8; 3]).collect(),
            }
        }
        ColorType::Indexed => {
            let mut table: Vec<[u8; 3]> = palette
                .chunks_exact(3)
                .map(|c| [c[0], c[1], c[2]])
                .collect();
            // An index past the end of the palette is black.
            table.resize(1 << bits, [0; 3]);
            Form::Table { bits, table }
        }
        ColorType::GrayscaleAlpha => Form::Samples {
            long: 2 * sample,
            rgb: [0; 3],
        },
        ColorType::Rgb => Form::Samples {
            long: 3 * sample,
            rgb: [0, sample, 2 * sample],
        },
        ColorType::Rgba => Form::Samples {
            long: 4 * sample,
            rgb: [0, sample, 2 * sample],
        },
    };
    Ok(Drawn {
        form,
        samples,
        row,
        size,
        orientation,
    })
}

/// A JPEG's pixels. In strict mode the decoder refuses damaged data and a file that ends early,
/// except when it is a progressive scan that is cut short.
fn jpeg(file: &[u8], size: (usize, usize), parts: u8) -> Result<Drawn, PictureError> {
    let (form, long, space) = match parts {
        4 => (Form::Cmyk, 4, ColorSpace::CMYK),
        _ => (
            Form::Samples {
                long: 3,
                rgb: [0, 1, 2],
            },
            3,
            ColorSpace::RGB,
        ),
    };
    let options = DecoderOptions::new_safe()
        .set_strict_mode(true)
        .set_max_width(MAX_SIDE as usize)
        .set_max_height(MAX_SIDE as usize)
        .jpeg_set_max_scans(JPEG_SCANS)
        .jpeg_set_max_metadata_size(1 << 16)
        .jpeg_set_out_colorspace(space);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(file), options);
    decoder.decode_headers().map_err(|_| PictureError::Broken)?;
    // The decoder allocates by its own reading of the header, which must agree with the header that
    // was bounded.
    if decoder.dimensions() != Some(size)
        || decoder.output_buffer_size() != Some(size.0 * size.1 * long)
    {
        return Err(PictureError::Broken);
    }
    let samples = decoder.decode().map_err(|_| PictureError::Broken)?;
    let orientation = decoder
        .exif()
        .and_then(|e| Orientation::of_exif(e))
        .or_else(|| decoder.xmp().and_then(|x| Orientation::of_xmp(x)));
    Ok(Drawn {
        form,
        samples,
        row: size.0 * long,
        size,
        orientation: orientation.unwrap_or(Orientation::NONE),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The rows of an interlaced PNG are counted as the PNG standard draws them**: `pass` says
    /// which pass each pixel of an 8 x 8 square belongs to.
    #[test]
    fn an_interlaced_pngs_rows_are_counted() {
        let pass = [
            [1, 6, 4, 6, 2, 6, 4, 6],
            [7; 8],
            [5, 6, 5, 6, 5, 6, 5, 6],
            [7; 8],
            [3, 6, 4, 6, 3, 6, 4, 6],
            [7; 8],
            [5, 6, 5, 6, 5, 6, 5, 6],
            [7; 8],
        ];
        for width in 1..=17 {
            for height in 1..=17 {
                let row_of = |p: i32, y: usize| (0..width).any(|x| pass[y % 8][x % 8] == p);
                let rows = (1..=7)
                    .map(|p| (0..height).filter(|y| row_of(p, *y)).count())
                    .sum::<usize>();
                assert_eq!(interlaced_rows((width, height)), rows, "{width} x {height}");
            }
        }
    }
}
