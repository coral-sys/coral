//! **The authors' resize, bit for bit**: torchvision's bilinear resize with antialiasing on 8-bit
//! pixels. On a processor with AVX2 that is PyTorch's `upsample_avx_bilinear_bicubic_uint8`
//! (2.14.0, `aten/src/ATen/native/cpu/UpSampleKernelAVXAntialias.h`; its weights are
//! `_compute_index_ranges_int16_weights` in `UpSampleKernel.cpp`). It resizes each row first, then
//! each column, and each pass rounds to 8 bits. The weights are computed in 64-bit floating point
//! and rounded to 16-bit integers with as many binary places as the largest weight allows, so the
//! sums are integers and their order does not matter.
//!
//! Source rows are read one at a time, and each is added at once to the output rows that it
//! contributes to. An output row is rounded and written once its last source row has come. So only
//! the sums of the few output rows that share a source row are held at a time.
//!
//! **Several threads resize one picture** ([`threads`]): the model's rows are cut into bands, and
//! the thread that makes a band reads only the source rows that the band needs. The cut does not
//! change the bytes, since each row has sums of its own.

use super::PictureSize;
use std::sync::Mutex;

/// The most threads that resize one picture. The resize takes some milliseconds on one thread, and
/// starting a thread some tens of microseconds.
const MOST: usize = 8;

/// **How many threads resize one picture** on a host with `cores` cores while the pictures of `now`
/// chats are read, this one included. One core is left for the engine, and the chats share the
/// others equally. So a picture alone gets every other core, up to [`MOST`], and many that come
/// together do not fill the host with threads. Each gets at least one.
fn threads(cores: usize, now: usize) -> usize {
    (cores.saturating_sub(1) / now.max(1)).clamp(1, MOST)
}

/// For each output position in one direction, the source positions that it is made of and the
/// weight of each.
struct Windows {
    /// For each output position, its first source position and where its weights begin in
    /// `weights`; then one more entry, the end.
    starts: Vec<(usize, usize)>,
    /// Each fits 16 bits, by the choice of `places`, and so does a sample. Every x86-64 processor
    /// can multiply eight pairs of 16-bit numbers at a time, but not of wider ones.
    weights: Vec<i16>,
    /// The binary places of the weights.
    places: u32,
    /// The two sizes are equal, so each output position is its source position with weight one, and
    /// the pass changes nothing.
    same: bool,
}

impl Windows {
    /// The windows of `to` output positions over a source of `long` positions.
    fn new(long: usize, to: usize) -> Windows {
        let scale = long as f64 / to as f64;
        let support = scale.max(1.0);
        let most = support.ceil() as usize * 2 + 1;
        let (mut starts, mut exact) = (Vec::with_capacity(to + 1), Vec::new());
        for i in 0..to {
            let centre = scale * (i as f64 + 0.5);
            // `as usize` cuts towards zero and gives 0 for a negative number, as the reference's
            // cast and `max` do.
            let first = (centre - support + 0.5) as usize;
            let end = ((centre + support + 0.5) as usize)
                .min(long)
                .min(first + most);
            let from = exact.len();
            starts.push((first, from));
            // The reference multiplies by the inverse, which rounds differently from a division.
            let narrow = 1.0 / support;
            exact.extend(
                (first..end).map(|j| (1.0 - ((j as f64 - centre + 0.5) * narrow).abs()).max(0.0)),
            );
            let sum: f64 = exact[from..].iter().sum();
            if sum != 0.0 {
                exact[from..].iter_mut().for_each(|w| *w /= sum);
            }
        }
        starts.push((long, exact.len()));
        let largest = exact.iter().copied().fold(0.0, f64::max);
        let rounded = |w: f64, places: u32| (0.5 + w * f64::from(1u32 << places)) as i32;
        let places = (0..22)
            .find(|p| rounded(largest, p + 1) >= 1 << 15)
            .unwrap_or(22);
        Windows {
            starts,
            weights: exact.iter().map(|w| rounded(*w, places) as i16).collect(),
            places,
            same: long == to,
        }
    }

    /// The source positions of output position `i`: the first one, and the weights from it on.
    fn of(&self, i: usize) -> (usize, &[i16]) {
        let (first, from) = self.starts[i];
        (first, &self.weights[from..self.starts[i + 1].1])
    }

    /// One past the last source position of output position `i`.
    fn end(&self, i: usize) -> usize {
        let (first, weights) = self.of(i);
        first + weights.len()
    }

    /// Resizes the source row `wide` to the model's columns, in `narrow`: three samples a pixel.
    fn row(&self, wide: &[u8], narrow: &mut [i16]) {
        if self.same {
            narrow
                .iter_mut()
                .zip(wide)
                .for_each(|(n, w)| *n = i16::from(*w));
            return;
        }
        for (x, pixel) in narrow.chunks_exact_mut(3).enumerate() {
            let (first, weights) = self.of(x);
            let mut sum = [0i32; 3];
            for (sample, w) in wide[3 * first..].chunks_exact(3).zip(weights) {
                for (s, v) in sum.iter_mut().zip(sample) {
                    *s += i32::from(*v) * i32::from(*w);
                }
            }
            for (p, s) in pixel.iter_mut().zip(sum) {
                *p = i16::from(self.close(s));
            }
        }
    }

    /// Rounds a sum of 8-bit samples times weights to an 8-bit sample.
    fn close(&self, sum: i32) -> u8 {
        ((sum + (1 << (self.places - 1))) >> self.places).clamp(0, 255) as u8
    }
}

/// **The picture of `size` (width and height) as a model of size `to` reads it**:
/// [`PictureSize::bytes`] bytes, one plane for each color. `row(y, out)` writes the picture's row
/// `y`, three bytes a pixel. Several threads call it, and for each band the rows are asked for in
/// order. `now`: how many chats have their pictures read, this one included ([`threads`]).
pub(super) fn resize(
    now: usize,
    size: (usize, usize),
    to: PictureSize,
    row: impl Fn(usize, &mut [u8]) + Sync,
) -> Vec<u8> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    resize_by(threads(cores, now), size, to, row)
}

/// [`resize`] by `threads` threads, the calling one included.
fn resize_by(
    threads: usize,
    (width, height): (usize, usize),
    to: PictureSize,
    row: impl Fn(usize, &mut [u8]) + Sync,
) -> Vec<u8> {
    let PictureSize { rows, columns } = to;
    let passes = Passes {
        width,
        columns,
        across: Windows::new(width, columns),
        down: Windows::new(height, rows),
    };
    let mut out = vec![0u8; to.bytes()];
    let long = rows.div_ceil(threads.max(1)).max(1);
    let (red, others) = out.split_at_mut(rows * columns);
    let (green, blue) = others.split_at_mut(rows * columns);
    let of = |plane| <[u8]>::chunks_mut(plane, long * columns);
    let bands = of(red)
        .zip(of(green))
        .zip(of(blue))
        .map(|((red, green), blue)| [red, green, blue])
        .enumerate();
    let bands = Mutex::new(bands);
    // The lock is held only while the next band is taken, which cannot fail.
    let next = || bands.lock().ok()?.next();
    let work = || {
        while let Some((band, planes)) = next() {
            passes.band(band * long, planes, &row);
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            // If the host starts no more threads, those that are running do the work.
            if std::thread::Builder::new()
                .spawn_scoped(scope, work)
                .is_err()
            {
                break;
            }
        }
        work();
    });
    out
}

/// Both passes over one picture.
struct Passes {
    /// The pixels of a source row.
    width: usize,
    /// The pixels of an output row.
    columns: usize,
    across: Windows,
    down: Windows,
}

impl Passes {
    /// Writes the output rows from `first` on, as many as `planes` (red, green and blue) have room
    /// for.
    fn band(&self, first: usize, planes: [&mut [u8]; 3], row: &impl Fn(usize, &mut [u8])) {
        let Passes {
            width,
            columns,
            across,
            down,
        } = self;
        let long = 3 * columns;
        let rows = planes[0].len() / columns;
        let (mut wide, mut narrow) = (vec![0u8; 3 * width], vec![0i16; long]);
        // `open`: how many of the band's rows one source row contributes to at most. So many rows
        // are open at a time, and row `i` has its sums in slot `i % open`.
        let overlaps = |i: usize| {
            (i..rows)
                .take_while(|j| down.of(first + j).0 < down.end(first + i))
                .count()
        };
        let open = (0..rows).map(overlaps).max().unwrap_or(1);
        let mut sums = vec![0i32; if down.same { 0 } else { long * open }];
        let [red, green, blue] = planes;
        let mut each = red
            .chunks_exact_mut(*columns)
            .zip(green.chunks_exact_mut(*columns))
            .zip(blue.chunks_exact_mut(*columns));
        let mut first_open = 0;
        // The windows begin and end in order.
        for y in down.of(first).0..down.end(first + rows - 1) {
            row(y, &mut wide);
            across.row(&wide, &mut narrow);
            if down.same {
                // The last window may include one more source row, with weight zero.
                if let Some(planes) = each.next() {
                    apart(&narrow, planes, |v| v as u8);
                }
                continue;
            }
            // The rows before `first_open` are done. Windows begin in order, so the first row that
            // begins after `y` ends the loop.
            for i in first_open..rows {
                let (from, weights) = down.of(first + i);
                if y < from {
                    break;
                }
                let w = weights[y - from];
                sums[i % open * long..][..long]
                    .iter_mut()
                    .zip(&narrow)
                    .for_each(|(s, v)| *s += i32::from(*v) * i32::from(w));
            }
            while first_open < rows && down.end(first + first_open) == y + 1 {
                let full = &mut sums[first_open % open * long..][..long];
                if let Some(planes) = each.next() {
                    apart(full, planes, |sum| down.close(sum));
                }
                full.fill(0);
                first_open += 1;
            }
        }
    }
}

/// Splits a row of pixels, three numbers each, into a row of each plane.
fn apart<T: Copy>(
    row: &[T],
    ((red, green), blue): ((&mut [u8], &mut [u8]), &mut [u8]),
    as_sample: impl Fn(T) -> u8,
) {
    let planes = red.iter_mut().zip(green).zip(blue);
    for (pixel, ((red, green), blue)) in row.chunks_exact(3).zip(planes) {
        (*red, *green, *blue) = (
            as_sample(pixel[0]),
            as_sample(pixel[1]),
            as_sample(pixel[2]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A picture of the model's size passes unchanged**, plane by plane, whichever side of it is
    /// the longer.
    #[test]
    fn a_picture_of_the_right_size_is_unchanged() {
        let sample = |x: usize, y: usize, c: usize| (x * 7 + y * 13 + c * 101) as u8;
        for (rows, columns) in [(896, 896), (3, 5), (224, 56)] {
            let to = PictureSize { rows, columns };
            let out = resize(1, (columns, rows), to, |y, row| {
                assert_eq!(row.len(), 3 * columns);
                row.iter_mut()
                    .enumerate()
                    .for_each(|(i, v)| *v = sample(i / 3, y, i % 3));
            });
            assert_eq!(out.len(), to.bytes());
            for (i, v) in out.iter().enumerate() {
                let (c, y, x) = (i / (rows * columns), i / columns % rows, i % columns);
                assert_eq!(
                    *v,
                    sample(x, y, c),
                    "{to:?}: colour {c}, row {y}, column {x}"
                );
            }
        }
    }

    /// **Each window lies inside the source, has at least one position, and its weights add up to
    /// one within their rounding**, for sources of one position up to the largest side.
    #[test]
    fn the_windows_cover_the_source() {
        let sources = [1, 2, 3, 895, 896, 897, 3000, 65_535];
        for (long, to) in sources
            .into_iter()
            .flat_map(|long| [(long, 896), (long, 224)])
        {
            let w = Windows::new(long, to);
            for i in 0..to {
                let (first, weights) = w.of(i);
                let sum: i32 = weights.iter().map(|w| i32::from(*w)).sum();
                assert!(
                    !weights.is_empty() && first + weights.len() <= long,
                    "{long} to {to}: {i}"
                );
                assert!(
                    (sum - (1 << w.places)).unsigned_abs() as usize <= weights.len(),
                    "{long} to {to}: {i}: {sum}"
                );
            }
        }
    }

    /// Both passes as they are defined, one number at a time: each row, rounded to 8 bits, and then
    /// each column.
    fn by_the_definition(
        (width, height): (usize, usize),
        to: PictureSize,
        picture: &[u8],
    ) -> Vec<u8> {
        let (across, down) = (
            Windows::new(width, to.columns),
            Windows::new(height, to.rows),
        );
        let sum = |of: &Windows, i: usize, sample: &dyn Fn(usize) -> u8| {
            let (first, weights) = of.of(i);
            of.close(
                weights
                    .iter()
                    .enumerate()
                    .map(|(j, w)| i32::from(sample(first + j)) * i32::from(*w))
                    .sum(),
            )
        };
        let mut narrow = vec![0u8; 3 * to.columns * height];
        for (at, n) in narrow.iter_mut().enumerate() {
            let (y, x, c) = (at / (3 * to.columns), at / 3 % to.columns, at % 3);
            *n = sum(&across, x, &|j| picture[3 * (y * width + j) + c]);
        }
        let mut out = vec![0u8; to.bytes()];
        for (at, o) in out.iter_mut().enumerate() {
            let (c, y, x) = (
                at / (to.rows * to.columns),
                at / to.columns % to.rows,
                at % to.columns,
            );
            *o = sum(&down, y, &|j| narrow[3 * (j * to.columns + x) + c]);
        }
        out
    }

    /// **Every number of threads gives the bytes of the definition**: for sizes whose windows have
    /// one position and many, larger and smaller than the model's in either direction, or equal in
    /// one, and with more threads than rows.
    #[test]
    fn each_cut_into_bands_gives_the_same_bytes() {
        let to = PictureSize {
            rows: 56,
            columns: 40,
        };
        let sizes = [
            (1, 1),
            (300, 2),
            (2, 300),
            (40, 56),
            (40, 31),
            (40, 123),
            (17, 56),
            (91, 56),
            (39, 57),
            (160, 120),
            (61, 47),
        ];
        for (width, height) in sizes {
            let mix = |i: usize| (i as u32).wrapping_mul(2_654_435_761).to_be_bytes()[1];
            let picture: Vec<u8> = (0..3 * width * height).map(mix).collect();
            let row = |y: usize, out: &mut [u8]| {
                out.copy_from_slice(&picture[3 * width * y..][..3 * width])
            };
            let right = by_the_definition((width, height), to, &picture);
            for threads in [0, 1, 2, 3, 4, 7, 56, 90] {
                assert!(
                    resize_by(threads, (width, height), to, row) == right,
                    "{width} x {height} by {threads}"
                );
            }
        }
    }

    /// The pictures that are being read share all cores but the engine's, and each gets a thread on
    /// every host.
    #[test]
    fn the_cores_are_shared_by_the_pictures_of_now() {
        let of = |cores: usize| [1, 2, 3, 8].map(|now| threads(cores, now));
        assert_eq!(
            [1, 2, 4, 8, 33, 128].map(of),
            [
                [1; 4],
                [1; 4],
                [3, 1, 1, 1],
                [7, 3, 2, 1],
                [8, 8, 8, 4],
                [8; 4]
            ]
        );
    }
}
