//! **The decoders' memory against [`decode_bound`]**, counted by the allocator. The bound rests on
//! the short list of forms that `header.rs` accepts. These tests draw from all forms, not only from
//! that list, so a form that breaks the bound cannot be added to the list unnoticed.

use super::{decode, decode_bound, header, PictureError, BESIDE};

/// The most memory that `f` held at once, in bytes, and its result.
fn held<T>(f: impl FnOnce() -> T) -> (u64, T) {
    let mut out = None;
    let info = allocation_counter::measure(|| out = Some(f()));
    (info.bytes_max, out.expect("it ran"))
}

/// How a test JPEG is made: the sampling factors of each color component, the marker of its frame
/// (0xC0 baseline, 0xC1 extended, 0xC2 progressive), and whether each component has a scan of its
/// own.
#[derive(Clone, Debug)]
struct Made {
    factors: Vec<u8>,
    frame: u8,
    apart: bool,
}

/// A grey JPEG of the form `made`, with the same block everywhere. Each scan has at most `kept`
/// bytes: with fewer than it needs, the file is cut off.
fn flat_jpeg(width: u16, height: u16, made: &Made, kept: usize) -> Vec<u8> {
    let parts = u8::try_from(made.factors.len()).expect("it fits");
    let progressive = made.frame == 0xC2;
    let mut file = b"\xFF\xD8\xFF\xDB\0\x43\0".to_vec();
    file.extend_from_slice(&[1; 64]);
    file.extend_from_slice(&[0xFF, made.frame, 0, 8 + 3 * parts, 8]);
    file.extend_from_slice(&[height.to_be_bytes(), width.to_be_bytes()].concat());
    file.push(parts);
    made.factors
        .iter()
        .zip(1..)
        .for_each(|(f, part)| file.extend_from_slice(&[part, *f, 0]));
    // Two Huffman tables, each with a single one-bit code, 0. It means "no difference" for the
    // first number of a block and "no more" for the others.
    for table in [0x00, 0x10] {
        file.extend_from_slice(&[0xFF, 0xC4, 0, 20, table, 1]);
        file.extend_from_slice(&[0; 16]);
    }
    let factors: Vec<(usize, usize)> = made
        .factors
        .iter()
        .map(|f| (usize::from(f >> 4), usize::from(f & 15)))
        .collect();
    let most = factors
        .iter()
        .fold((1, 1), |m, f| (m.0.max(f.0), m.1.max(f.1)));
    let (width, height) = (usize::from(width), usize::from(height));
    let groups = width.div_ceil(8 * most.0) * height.div_ceil(8 * most.1);
    // A scan of one component has only the blocks that its samples need; a scan of several has
    // whole groups.
    let alone = |f: (usize, usize)| {
        (width * f.0).div_ceil(8 * most.0) * (height * f.1).div_ceil(8 * most.1)
    };
    let scans: Vec<(Vec<u8>, usize)> = match made.apart || parts == 1 {
        true => (1..=parts)
            .zip(&factors)
            .map(|(part, f)| (vec![part], alone(*f)))
            .collect(),
        false => vec![(
            (1..=parts).collect(),
            groups * factors.iter().map(|f| f.0 * f.1).sum::<usize>(),
        )],
    };
    let bits = if progressive { 1 } else { 2 };
    for (scan, blocks) in scans {
        let n = u8::try_from(scan.len()).expect("it fits");
        file.extend_from_slice(&[0xFF, 0xDA, 0, 6 + 2 * n, n]);
        scan.iter()
            .for_each(|part| file.extend_from_slice(&[*part, 0]));
        file.extend_from_slice(&[0, if progressive { 0 } else { 63 }, 0]);
        file.resize(file.len() + (blocks * bits).div_ceil(8).min(kept), 0);
    }
    file.extend_from_slice(b"\xFF\xD9");
    file
}

/// The offset of the second segment of a [`flat_jpeg`], after its quantization table.
const SECOND: usize = 2 + 2 + 0x43;

/// `shown` with the JPEG `hidden` inserted at offset `at`, where a segment begins, so that only a
/// reader which skips a 0 before a marker passes over it. To that reader `FF 00 E0` is the marker
/// 0xE0, and the first two bytes of `hidden`'s first segment, `FF DB`, are the length of the
/// segment to skip.
fn hiding(hidden: &[u8], shown: &[u8], at: usize) -> Vec<u8> {
    let mut inside = hidden[2..].to_vec();
    inside.resize(0xFFDB, 0);
    [&shown[..at], b"\xFF\0\xE0", &inside, &shown[at..]].concat()
}

/// Numbers from a seed (SplitMix64).
struct Dice(u64);

impl Dice {
    /// One of `0..n`.
    fn roll(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let a = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let b = (a ^ (a >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (b ^ (b >> 31)) % n
    }

    /// A form with `parts` components. A third have the usual sampling factors, so that enough are
    /// accepted; a third have one factor, any, for all components; the rest have any factor for
    /// each.
    fn made(&mut self, parts: usize) -> Made {
        let (which, same) = (self.roll(3), self.factor());
        let factors = (0..parts).map(|part| match (which, part) {
            (0, 0) => [0x11, 0x21, 0x12, 0x22][self.roll(4) as usize],
            (0, _) => 0x11,
            (1, _) => same,
            _ => self.factor(),
        });
        let factors = factors.collect();
        Made {
            factors,
            frame: [0xC0, 0xC1, 0xC2][self.roll(3) as usize],
            apart: self.roll(3) == 0,
        }
    }

    /// Any sampling factor.
    fn factor(&mut self) -> u8 {
        ((self.roll(4) + 1) * 16 + self.roll(4) + 1) as u8
    }

    /// The length of a side. Its number of bits is drawn first, so that short sides are as frequent
    /// as long ones.
    fn side(&mut self, bits: u64) -> u16 {
        let long = 1u64 << self.roll(bits + 1);
        u16::try_from((long + self.roll(long)).min(65_535)).expect("it fits")
    }
}

/// **For every JPEG that passes the header check, the decoder takes no more than
/// [`decode_bound`]**: thousands of drawn files with 1, 3 and 4 components, every sampling factor
/// of each, one scan or several, baseline, extended and progressive, thin, long and square. A third
/// have something between two segments: fill bytes, which pass; one other byte; or a whole file of
/// another drawn form ([`hiding`]). Each file is refused by its header without taking memory, or
/// decoded whole. Controls: more than 10 of each accepted form pass and give one color, more than
/// 20 files with fill bytes pass, and the largest use is more than eight tenths of the bound.
#[test]
fn every_jpeg_that_passes_keeps_the_bound() {
    let (mut dice, mut nearest, mut thin) = (Dice(20_261_227), 0.0f64, 0.0f64);
    let (mut passed, mut refused) = (std::collections::BTreeMap::new(), Vec::new());
    let (mut filled, mut hidden) = (0, 0);
    for i in 0..6000 {
        let made = dice.made([1, 3, 3, 4][i % 4]);
        // Up to half a million pixels, and any side.
        let long = dice.side(16);
        let other = dice.side(((1 << 18) / u64::from(long)).ilog2().into());
        let (width, height) = if dice.roll(2) == 0 {
            (long, other)
        } else {
            (other, long)
        };
        let honest = flat_jpeg(width, height, &made, usize::MAX);
        let (at, between) = ([2, SECOND][dice.roll(2) as usize], dice.roll(9));
        let file = match between {
            0 => [&honest[..at], &[0xFF; 3], &honest[at..]].concat(),
            1 => [&honest[..at], &[dice.roll(255) as u8], &honest[at..]].concat(),
            2 => hiding(
                &flat_jpeg(width, height, &dice.made(made.factors.len()), usize::MAX),
                &honest,
                at,
            ),
            _ => honest.clone(),
        };
        let name = format!("{width} x {height} {made:x?}, {between} between segments");
        let (most, read) = held(|| header::read(&file[..]));
        assert_eq!(most, 0, "{name}: the header alone took memory");
        if matches!(between, 1 | 2) {
            // If the header lets the file in, the failure says how much memory the decoder would
            // take.
            if let Ok(read) = read {
                let (most, bound) = (
                    held(|| decode::decode(&file, &read).map(drop)).0,
                    bound_of(width, height),
                );
                panic!("{name}: it passes, and its decoder takes {most} bytes, bound {bound}");
            }
            hidden += u32::from(header::read(&honest[..]).is_ok());
        }
        let Ok(read) = read else { continue };
        let (most, drawn) = held(|| decode::decode(&file, &read));
        let bound = bound_of(width, height);
        assert!(most <= bound, "{name}: {most} bytes, bound {bound}");
        // Reported after the loop, so that a form that breaks the bound is named before one that
        // the decoder refuses.
        let Ok(drawn) = drawn else {
            refused.push(name);
            continue;
        };
        let mut row = vec![0; 3 * drawn.width()];
        drawn.row(drawn.height() - 1, &mut row);
        assert!(
            row.iter().all(|v| *v == row[0]),
            "{name}: more than one colour"
        );
        *passed
            .entry((made.factors.len(), made.factors[0], made.frame))
            .or_insert(0) += 1;
        filled += u32::from(between == 0);
        let share = most as f64 / bound as f64;
        if height < 48 {
            thin = thin.max(share);
        } else {
            nearest = nearest.max(share);
        }
    }
    assert!(
        refused.is_empty(),
        "the header passes and the decoder refuses: {refused:?}"
    );
    println!("passed {passed:?}, filled {filled}, refused for a byte between {hidden}, nearest {nearest}, of the low ones {thin}");
    assert!(
        passed.len() == 17 && passed.values().all(|n| *n > 10),
        "{passed:?}"
    );
    assert!(filled > 20 && hidden > 20, "{filled}, {hidden}");
    assert!(nearest > 0.8, "{nearest}");
}

/// **Each accepted form keeps the bound at the sides where the decoder's row buffers weigh most**:
/// the widest picture, from one row to a little more than two groups high. The bound is tight
/// there: some form needs more than nine of the ten rows that it adds.
#[test]
fn wide_and_low_pictures_keep_the_bound() {
    let most_rows = most_rows_of(|low| (65_535, low));
    println!("rows beside the pixels: {most_rows}");
    assert!(most_rows > 9.0, "{most_rows}");
}

/// The same for the highest pictures, with as few columns.
#[test]
fn high_and_narrow_pictures_keep_the_bound() {
    most_rows_of(|narrow| (narrow, 65_535));
}

/// Checks each accepted form at these sizes against the bound, and returns the most rows that one
/// took beside its pixels.
fn most_rows_of(size: impl Fn(u16) -> (u16, u16)) -> f64 {
    let mut most_rows = 0.0f64;
    for factors in [
        &[0x11][..],
        &[0x11; 3],
        &[0x21, 0x11, 0x11],
        &[0x12, 0x11, 0x11],
        &[0x22, 0x11, 0x11],
        &[0x11; 4],
    ] {
        for (frame, apart) in [(0xC0, false), (0xC1, false), (0xC2, false), (0xC2, true)] {
            let made = Made {
                factors: factors.to_vec(),
                frame,
                apart,
            };
            for (width, height) in [1, 2, 7, 8, 9, 15, 16, 17, 32, 33].map(&size) {
                let file = flat_jpeg(width, height, &made, usize::MAX);
                let Ok(read) = header::read(&file[..]) else {
                    assert!(
                        frame == 0xC2 && factors.len() == 4,
                        "{width} x {height} {made:x?} is refused"
                    );
                    continue;
                };
                let (most, drawn) = held(|| decode::decode(&file, &read).map(drop));
                let bound = bound_of(width, height);
                assert!(
                    most <= bound,
                    "{width} x {height} {made:x?}: {most} bytes, bound {bound}"
                );
                assert_eq!(drawn, Ok(()), "{width} x {height} {made:x?}");
                let row = 10.0 * (f64::from(width) + 15.0);
                most_rows =
                    most_rows.max((most as f64 - BESIDE.0 as f64) / row - f64::from(height) - 15.0);
            }
        }
    }
    most_rows
}

/// **At the largest size the decoders keep the bound too**: the heaviest forms of a JPEG in several
/// shapes, and a PNG. The files are cut off so that the test need not decode them, since the memory
/// is taken first. For a JPEG the bound itself is under 360 MB there. One row more is refused.
#[test]
fn the_largest_pictures_keep_the_bound() {
    let made = |factors: &[u8], frame| Made {
        factors: factors.to_vec(),
        frame,
        apart: false,
    };
    let largest = |width: u16, height: u16, made: &Made| {
        let file = flat_jpeg(width, height, made, 20_000);
        header::read(&file[..]).map(|read| held(|| decode::decode(&file, &read).map(drop)))
    };
    for (width, height, made) in [
        (8192, 4096, made(&[0x22, 0x11, 0x11], 0xC2)),
        (8192, 4096, made(&[0x11; 3], 0xC2)),
        (65_535, 512, made(&[0x11; 3], 0xC2)),
        (512, 65_535, made(&[0x22, 0x11, 0x11], 0xC2)),
        (8192, 4096, made(&[0x11; 4], 0xC1)),
    ] {
        let (most, _) = largest(width, height, &made).expect("the header passes");
        let bound = bound_of(width, height);
        println!("{width} x {height} {made:x?}: {most} bytes, bound {bound}");
        assert!(
            most <= bound && bound < 360_000_000,
            "{width} x {height} {made:?}: {most}, {bound}"
        );
        assert!(most > 1 << 27, "{width} x {height} {made:?}: only {most}");
    }
    let over = largest(8192, 4097, &made(&[0x11; 3], 0xC2)).map(drop);
    assert_eq!(
        over,
        Err(PictureError::TooLarge {
            width: 8192,
            height: 4097
        })
    );
    // The largest PNG has 8 bytes a pixel, with its rows in one pass or in seven. Its file ends
    // after the first bytes of its pixels.
    for interlaced in [false, true] {
        let file = png_of(8192, 4096, interlaced, &[], &chunk(b"IDAT", &[0; 300_000]));
        let read = header::read(&file[..]).expect("the header passes");
        let (most, drawn) = held(|| decode::decode(&file, &read).map(drop));
        println!("PNG, interlaced {interlaced}: {most} bytes");
        assert_eq!(drawn, Err(PictureError::Broken));
        assert!(
            (8 << 25..=decode_bound(true, 8192, 4096)).contains(&most),
            "{most}"
        );
    }
}

/// The most that the decoder of a JPEG may take.
fn bound_of(width: u16, height: u16) -> u64 {
    decode_bound(false, width.into(), height.into())
}

/// **A file that shows one frame and hides another is refused.** The hidden one is 4:1:1,
/// progressive with four components, or has a scan for each component; the shown one is of an
/// accepted form. Control: when the hidden file comes right after the first two bytes, the decoder
/// does read it, because the shown one has no pixels here.
#[test]
fn a_hidden_frame_is_refused() {
    let made = |factors: &[u8], frame, apart| Made {
        factors: factors.to_vec(),
        frame,
        apart,
    };
    for hidden in [
        made(&[0x41, 0x11, 0x11], 0xC0, false),
        made(&[0x11; 4], 0xC2, false),
        made(&[0x23; 3], 0xC0, true),
        made(&[0x11; 3], 0xC0, true),
    ] {
        let shown = flat_jpeg(
            64,
            48,
            &made(&vec![0x11; hidden.factors.len()], 0xC0, false),
            0,
        );
        let read = header::read(&shown[..]).expect("what is shown is taken");
        for at in [2, SECOND] {
            let file = hiding(&flat_jpeg(64, 48, &hidden, usize::MAX), &shown, at);
            let of = |file: &[u8]| decode::decode(file, &read).map(drop);
            // When it comes later, the decoder refuses the three bytes before the hidden file as
            // too many.
            let own = if at == 2 {
                Ok(())
            } else {
                Err(PictureError::Broken)
            };
            assert_eq!(
                (of(&file), of(&shown)),
                (own, Err(PictureError::Broken)),
                "{hidden:x?} at {at}: the decoder"
            );
            assert_eq!(
                header::read(&file[..]).map(drop),
                Err(PictureError::Header),
                "{hidden:x?} at {at}"
            );
        }
    }
}

/// A PNG chunk with a correct checksum.
fn chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
    let mut sum = flate2::Crc::new();
    sum.update(kind);
    sum.update(data);
    [
        &(data.len() as u32).to_be_bytes()[..],
        kind,
        data,
        &sum.sum().to_be_bytes(),
    ]
    .concat()
}

/// A PNG with 16-bit red, green, blue and alpha: `before` holds the chunks between its header and
/// its pixels, and `pixels` those of its pixels.
fn png_of(width: u32, height: u32, interlaced: bool, before: &[u8], pixels: &[u8]) -> Vec<u8> {
    let head = [
        &width.to_be_bytes()[..],
        &height.to_be_bytes(),
        &[16, 6, 0, 0, interlaced.into()],
    ]
    .concat();
    [
        &b"\x89PNG\r\n\x1a\n"[..],
        &chunk(b"IHDR", &head),
        before,
        pixels,
        &chunk(b"IEND", &[]),
    ]
    .concat()
}

/// The pixel chunk of such a PNG, all zero, with its rows in one pass or in seven.
fn black(width: usize, height: usize, interlaced: bool) -> Vec<u8> {
    const SEVEN: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let passes = if interlaced {
        &SEVEN[..]
    } else {
        &[(0, 0, 1, 1)]
    };
    let long = passes.iter().map(|(x, y, across, down)| {
        let (columns, rows) = (
            width.saturating_sub(*x).div_ceil(*across),
            height.saturating_sub(*y).div_ceil(*down),
        );
        if columns == 0 {
            0
        } else {
            rows * (1 + 8 * columns)
        }
    });
    let mut out = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    std::io::Write::write_all(&mut out, &vec![0; long.sum()]).expect("it is written");
    chunk(b"IDAT", &out.finish().expect("it ends"))
}

/// **A file with few pixels and much other data keeps the bound too**: PNGs of all shapes,
/// interlaced or not, with chunks that are kept, dropped, unknown or grow when they are inflated;
/// and JPEGs with megabytes of metadata of each kind. Whether the file is refused or accepted, the
/// decoder's memory stays under [`decode_bound`]. Without such chunks each PNG is accepted.
#[test]
fn small_pictures_full_of_chunks_keep_the_bound() {
    let mut inflated =
        flate2::write::ZlibEncoder::new(b"name\0\0".to_vec(), flate2::Compression::fast());
    std::io::Write::write_all(&mut inflated, &vec![0; 64 << 20]).expect("it is written");
    let profile = inflated.finish().expect("it ends");
    let exif = |long: usize| chunk(b"eXIf", &[&b"II*\0"[..], &vec![0; long]].concat());
    let befores = [
        ("nothing", vec![]),
        ("an exif of 8 MiB", exif(8 << 20)),
        ("an exif just under 4 MiB", exif((4 << 20) - 99)),
        ("eight exifs", exif(1 << 20).repeat(8)),
        (
            "texts",
            chunk(b"tEXt", &[&b"a\0"[..], &[b'b'; 1 << 20]].concat()).repeat(8),
        ),
        ("a profile", chunk(b"iCCP", &profile)),
        ("a palette", chunk(b"PLTE", &[7; 768])),
        ("an unknown chunk", chunk(b"abCd", &vec![1; 16 << 20])),
    ];
    let (mut most_beside, mut wrong) = (0, Vec::new());
    for (width, height) in [(1, 1), (3, 70), (64, 64), (65_535, 1), (1, 65_535)] {
        for interlaced in [false, true] {
            let pixels = black(width as usize, height as usize, interlaced);
            for (name, before) in &befores {
                let file = png_of(width, height, interlaced, before, &pixels);
                let read = header::read(&file[..]).expect("the header passes");
                let (most, drawn) = held(|| decode::decode(&file, &read).map(drop));
                let (name, bound) = (
                    format!("{width} x {height}, {name}, {interlaced}"),
                    decode_bound(true, width, height),
                );
                if most > bound {
                    wrong.push(format!("{name}: {most} bytes, bound {bound}"));
                }
                assert!(!before.is_empty() || drawn == Ok(()), "{name}: {drawn:?}");
                most_beside = most_beside.max(most.saturating_sub(bound - BESIDE.1));
            }
        }
    }
    println!("a PNG beside its pixels: {most_beside}");
    assert!(
        most_beside > 1 << 21,
        "the chunks that are kept are counted: {most_beside}"
    );
    let full = |marker: u8, begins: &[u8]| {
        let mut body = begins.to_vec();
        body.resize(0xFFFF - 2, 7);
        [&[0xFF, marker, 0xFF, 0xFF], &body[..]].concat().repeat(64)
    };
    let honest = flat_jpeg(
        1,
        1,
        &Made {
            factors: vec![0x11; 3],
            frame: 0xC0,
            apart: false,
        },
        usize::MAX,
    );
    for (marker, begins) in [
        (0xE0, &b"JFIF\0"[..]),
        (0xE1, b"Exif\0\0II*\0"),
        (0xE1, b"http://ns.adobe.com/xap/1.0/\0"),
        (0xE1, b"http://ns.adobe.com/xmp/extension/\x000123456789abcdef0123456789abcdef\0\x40\0\0\0\0\0\0"),
        (0xE2, b"ICC_PROFILE\0\x01\x40"),
        (0xE2, b"MPF\0"),
        (0xED, b"Photoshop 3.0\0"),
        (0xFE, b"a comment"),
    ] {
        let file = [&honest[..2], &full(marker, begins), &honest[2..]].concat();
        let read = header::read(&file[..]).expect("the header passes");
        let (most, _) = held(|| decode::decode(&file, &read).map(drop));
        println!("{}: {most} bytes", begins.escape_ascii());
        if most > bound_of(1, 1) {
            wrong.push(format!("{marker:x} {}: {most} bytes, bound {}", begins.escape_ascii(), bound_of(1, 1)));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
