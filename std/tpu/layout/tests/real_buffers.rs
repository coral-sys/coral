//! Buffers with the shapes of Llama 3.1 8B, Gemma 3, DeepSeek-V2-Lite and DeepSeek-V4, each with
//! one cell worked out by hand and with a wrong layout of the same type; and small ones of the same
//! forms, whose parts are compared with plain loops.
use coral_tpu_layout::buffers::plain::is_plain;
use coral_tpu_layout::buffers::running::{
    begin_of, cell_of, is_as_long, is_block, check_stretch, check_buffer, is_right, part_in_of,
    part_of, shape_of,
};
use coral_tpu_layout::buffers::same::compared;
use coral_tpu_layout::buffers::{
    BlockLayout, BlockTableLayout, BlockWord, BufferKind, Lasting, Layout, StretchLayout,
    BufferLayout,
};
use coral_tpu_words::shapes::Element;

fn stretch(
    element: Element,
    digits: &[u64],
    chip: usize,
    array: &[Option<usize>],
) -> StretchLayout {
    let l = StretchLayout {
        element,
        digits: digits.to_vec(),
        chip,
        array: array.to_vec(),
    };
    assert!(check_stretch(&l));
    l
}

/// The digits of `n`, the slowest first, by plain division.
fn digits_of(digits: &[u64], n: u64) -> Vec<u64> {
    let mut rest = n;
    let mut out: Vec<u64> = digits
        .iter()
        .rev()
        .map(|d| {
            let x = rest % d;
            rest /= d;
            x
        })
        .collect();
    out.reverse();
    out
}

/// Chip and place of cell `n`, one chip of those that have it.
fn stands(l: &StretchLayout, n: u64) -> (usize, Vec<u64>) {
    let d = digits_of(&l.digits, n);
    let row = 8 / l.digits[l.chip];
    (
        (d[l.chip] * row) as usize,
        l.array.iter().map(|i| i.map_or(0, |i| d[i])).collect(),
    )
}

/// Cell, its chip and place under the right layout; and the wrong one, which has one and the same
/// type and another cell there.
fn a_cell(right: &StretchLayout, wrong: &StretchLayout, n: u64, chip: usize, place: &[u64]) {
    assert_eq!(stands(right, n), (chip, place.to_vec()));
    assert_eq!(cell_of(right, chip, place), n);
    assert!(
        shape_of(right) == shape_of(wrong),
        "the wrong one has the same type"
    );
    assert_ne!(cell_of(wrong, chip, place), n);
    assert!(!compared(&one(right), &one(wrong)));
    assert!(compared(&one(right), &one(right)));
}

fn one(l: &StretchLayout) -> Layout {
    Layout {
        lasting: vec![Lasting {
            name: 7,
            buffer_layout: BufferLayout {
                blocks: 1,
                stretches: vec![l.clone()],
            },
            kind: BufferKind::Weight,
        }],
    }
}

const ROWS: [Option<usize>; 2] = [Some(1), Some(2)];

#[test]
fn llama_matrix_by_rows() {
    let right = stretch(Element::Bf16, &[8, 1792, 4096], 0, &ROWS);
    let dealt = stretch(Element::Bf16, &[1792, 8, 4096], 1, &[Some(0), Some(2)]);
    a_cell(&right, &dealt, 5381 * 4096 + 7, 3, &[5, 7]);
}

#[test]
fn llama_matrix_by_columns() {
    let right = stretch(Element::Bf16, &[4096, 8, 1792], 1, &[Some(0), Some(2)]);
    let last = stretch(Element::Bf16, &[4096, 1792, 8], 2, &[Some(0), Some(1)]);
    a_cell(&right, &last, 5 * 14336 + 5381, 3, &[5, 5]);
}

#[test]
fn llama_norm_is_whole_on_each() {
    let l = stretch(Element::Bf16, &[1, 4096], 0, &[Some(1)]);
    for chip in 0..8 {
        assert_eq!(cell_of(&l, chip, &[1539]), 1539);
    }
    let cut = stretch(Element::Bf16, &[8, 512], 0, &[Some(1)]);
    assert!(shape_of(&l) != shape_of(&cut));
}

#[test]
fn llama_page_store() {
    // Pages; keys, then values; positions; heads; numbers.
    let right = stretch(
        Element::Bf16,
        &[6400, 2, 256, 8, 128],
        3,
        &[Some(0), Some(2), Some(1), None, Some(4)],
    );
    // The page read as positions first.
    let wrong = stretch(
        Element::Bf16,
        &[6400, 256, 2, 8, 128],
        3,
        &[Some(0), Some(1), Some(2), None, Some(4)],
    );
    let n = (((5 * 2 + 1) * 256 + 17) * 8 + 3) * 128 + 9;
    assert_eq!(2 * n, 5_802_770);
    a_cell(&right, &wrong, n, 3, &[5, 17, 1, 0, 9]);
}

#[test]
fn gemma_window_store() {
    let array = [Some(0), Some(2), Some(1), Some(4), Some(5)];
    let right = stretch(Element::Bf16, &[1408, 2, 128, 8, 2, 128], 3, &array);
    // The chip as the low digit of the head.
    let wrong = stretch(
        Element::Bf16,
        &[1408, 2, 128, 2, 8, 128],
        4,
        &[Some(0), Some(2), Some(1), Some(3), Some(5)],
    );
    let n = ((7 * 2 * 128 + 3) * 16 + 5) * 128 + 1;
    a_cell(&right, &wrong, n, 2, &[7, 3, 0, 1, 1]);
    // The store of the whole text has eight times the pages: the window's layout is too short for
    // it.
    let store = BufferLayout {
        blocks: 1408,
        stretches: vec![right],
    };
    assert_eq!(check_buffer(&store), Some(1_476_395_008));
    assert!(is_as_long(&store, 1_476_395_008));
    assert!(!is_as_long(&store, 8 * 1_476_395_008));
}

#[test]
fn v2_lite_dealt_pages() {
    let right = stretch(
        Element::Bf16,
        &[2560, 8, 256, 576],
        1,
        &[Some(0), Some(2), Some(3)],
    );
    let cut = stretch(
        Element::Bf16,
        &[8, 2560, 256, 576],
        0,
        &[Some(1), Some(2), Some(3)],
    );
    a_cell(&right, &cut, 13 * 256 * 576, 5, &[1, 0, 0]);
}

#[test]
fn fewer_parts_than_chips() {
    // Two parts on eight chips: each on four chips in a row.
    let l = stretch(Element::Bf16, &[16, 2, 4], 1, &[Some(0), Some(2)]);
    let bytes = numbered(16 * 2 * 4 * 2);
    let parts: Vec<Vec<u8>> = (0..8).map(|c| part_of(&l, c, &bytes)).collect();
    assert!(parts[..4].iter().all(|p| *p == parts[0]));
    assert!(parts[4..].iter().all(|p| *p == parts[4]));
    assert_ne!(parts[0], parts[4]);
}

/// Bytes of which no two near ones are alike.
fn numbered(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 31 % 251) as u8).collect()
}

fn width(l: &StretchLayout) -> usize {
    match l.element {
        Element::U8 => 1,
        Element::U16 | Element::Bf16 => 2,
        _ => 4,
    }
}

/// Each chip's part by a walk over all cells.
fn by_cells(l: &StretchLayout, bytes: &[u8]) -> Vec<Vec<u8>> {
    let w = width(l);
    let cells: u64 = l.digits.iter().product();
    let shape = shape_of(l);
    let size: u64 = shape.iter().product();
    let copies = 8 / l.digits[l.chip] as usize;
    let mut out = vec![vec![0u8; size as usize * w]; 8];
    for n in 0..cells {
        let (chip, place) = stands(l, n);
        let at = place.iter().zip(&shape).fold(0, |a, (y, s)| a * s + y) as usize;
        let from = n as usize * w;
        for part in &mut out[chip..chip + copies] {
            part[at * w..][..w].copy_from_slice(&bytes[from..from + w]);
        }
    }
    out
}

#[test]
fn parts_of_small_buffers_of_each_form() {
    let forms = [
        stretch(Element::Bf16, &[8, 3, 5], 0, &ROWS),
        stretch(Element::Bf16, &[5, 8, 3], 1, &[Some(0), Some(2)]),
        stretch(Element::F32, &[1, 13], 0, &[Some(1)]),
        stretch(
            Element::Bf16,
            &[3, 2, 4, 8, 2],
            3,
            &[Some(0), Some(2), Some(1), None, Some(4)],
        ),
        stretch(
            Element::Bf16,
            &[3, 2, 4, 8, 2, 3],
            3,
            &[Some(0), Some(2), Some(1), Some(4), Some(5)],
        ),
        stretch(
            Element::Bf16,
            &[3, 8, 4, 5],
            1,
            &[Some(0), Some(2), Some(3)],
        ),
        stretch(Element::U8, &[2, 4, 3], 1, &[Some(2), Some(0)]),
        stretch(Element::U32, &[1, 1], 0, &[None, Some(1)]),
    ];
    for l in &forms {
        let cells: u64 = l.digits.iter().product();
        let bytes = numbered(cells as usize * width(l));
        for (c, want) in by_cells(l, &bytes).iter().enumerate() {
            assert_eq!(&part_of(l, c, &bytes), want);
        }
    }
}

#[test]
fn a_matrix_in_8_bits_with_its_scales_behind_it() {
    let (rows, columns) = (16u64, 64);
    let codes = stretch(Element::U8, &[8, rows / 8, columns], 0, &ROWS);
    let scales = stretch(Element::U32, &[8, rows / 8, 1], 0, &ROWS);
    let all = BufferLayout {
        blocks: 1,
        stretches: vec![codes.clone(), scales.clone()],
    };
    let size = (rows * columns + rows * 4) as usize;
    assert_eq!(check_buffer(&all), Some(size));
    assert_eq!(begin_of(&all, 1), Some((rows * columns) as usize));
    let bytes = numbered(size);
    for c in 0..8 {
        let two = (rows / 8) as usize;
        let at = (rows * columns) as usize + c * two * 4;
        assert_eq!(part_in_of(&all, 1, c, &bytes), bytes[at..at + two * 4]);
        let from = c * two * columns as usize;
        assert_eq!(
            part_in_of(&all, 0, c, &bytes),
            bytes[from..from + two * columns as usize]
        );
    }
    // The scales one row of codes too early, and two stretches that share four bytes: a beginning
    // is never said, so either is a wrong length, and the whole is not as long as its buffer.
    let early = stretch(Element::U8, &[1, rows - 1, columns], 0, &ROWS);
    let b = BufferLayout {
        blocks: 1,
        stretches: vec![early, scales.clone()],
    };
    assert_eq!(check_buffer(&b), Some(size - columns as usize));
    let shared = stretch(Element::U8, &[1, rows * columns - 4], 0, &[Some(1)]);
    let b = BufferLayout {
        blocks: 1,
        stretches: vec![shared, scales],
    };
    assert_eq!(check_buffer(&b), Some(size - 4));
}

#[test]
fn a_page_of_codes_scales_and_numbers() {
    // DeepSeek-V4, small: a page has codes, their scales and then 16-bit numbers; whole on each
    // chip.
    let pages = 5u64;
    let codes = stretch(
        Element::U8,
        &[pages, 1, 4, 6],
        1,
        &[Some(0), Some(2), Some(3)],
    );
    let scales = stretch(Element::U32, &[pages, 1, 4], 1, &[Some(0), Some(2)]);
    let numbers = stretch(
        Element::U16,
        &[pages, 1, 4, 3],
        1,
        &[Some(0), Some(2), Some(3)],
    );
    let all = BufferLayout {
        blocks: pages,
        stretches: vec![codes, scales, numbers],
    };
    let page = 24 + 16 + 24;
    assert_eq!(check_buffer(&all), Some(pages as usize * page));
    let bytes = numbered(pages as usize * page);
    for (k, from, to) in [(0, 0, 24), (1, 24, 40), (2, 40, 64)] {
        let want: Vec<u8> = bytes
            .chunks(page)
            .flat_map(|p| p[from..to].to_vec())
            .collect();
        assert_eq!(part_in_of(&all, k, 6, &bytes), want);
    }
    // Seven blocks do not go into five pages.
    assert_eq!(check_buffer(&BufferLayout { blocks: 7, ..all }), None);
}

#[test]
fn layouts_that_are_refused() {
    let wrong = [
        // No dimension for a digit; one in two dimensions; the chips' digit in the array; a digit
        // that is not there; an empty digit; a range that does not divide eight.
        (vec![8, 4, 5], 0, vec![Some(1)]),
        (vec![8, 4, 5], 0, vec![Some(1), Some(2), Some(1)]),
        (vec![8, 4, 5], 0, vec![Some(0), Some(1), Some(2)]),
        (vec![8, 4, 5], 0, vec![Some(1), Some(2), Some(3)]),
        (vec![8, 0], 0, vec![Some(1)]),
        (vec![3, 4], 0, vec![Some(1)]),
        (vec![8, 4], 2, vec![Some(0), Some(1)]),
        (vec![], 0, vec![]),
    ];
    for (digits, chip, array) in wrong {
        assert!(!check_stretch(&StretchLayout {
            element: Element::U8,
            digits,
            chip,
            array
        }));
    }
}

#[test]
fn a_name_stands_once_and_a_kind_is_compared() {
    let l = one(&stretch(Element::U8, &[1, 4], 0, &[Some(1)]));
    assert!(is_right(&l));
    let twice = Layout {
        lasting: vec![l.lasting[0].clone(), l.lasting[0].clone()],
    };
    assert!(!is_right(&twice));
    let kinds = [
        BufferKind::Weight,
        BufferKind::MadeNew,
        BufferKind::InPlace { stays: false },
        BufferKind::InPlace { stays: true },
    ];
    for (i, a) in kinds.iter().enumerate() {
        for (j, b) in kinds.iter().enumerate() {
            let of = |kind| Layout {
                lasting: vec![Lasting {
                    kind,
                    ..l.lasting[0].clone()
                }],
            };
            assert_eq!(compared(&of(*a), &of(*b)), i == j);
        }
    }
}

#[test]
fn a_block_of_one_buffers_tables_and_a_parameter() {
    // All tables of a step are in one buffer, each at another byte.
    let table = |from, bytes, at| BlockTableLayout {
        buffer: 325,
        from,
        bytes,
        at,
        element: Element::U8,
        shape: vec![bytes],
        kept: false,
    };
    let good = BlockLayout {
        bytes: 392,
        tables: vec![table(0, 128, 128), table(640, 128, 0), table(128, 132, 256)],
        words: vec![BlockWord {
            parameter: 3,
            at: 388,
        }],
    };
    assert!(is_block(&good));
    let word = |at| BlockLayout {
        words: vec![BlockWord { parameter: 3, at }],
        ..good.clone()
    };
    assert!(!is_block(&word(384)), "over the last table");
    assert!(!is_block(&word(389)), "over the end");
    assert!(!is_block(&word(u64::MAX)));
    let over = |t| BlockLayout {
        tables: vec![table(0, 128, 128), t],
        ..good.clone()
    };
    assert!(is_block(&over(table(640, 128, 0))));
    assert!(!is_block(&over(table(640, 129, 0))));
    assert!(!is_block(&over(table(640, u64::MAX, 0))));
}

#[test]
fn a_store_that_lies_nowhere() {
    let none = BufferLayout {
        blocks: 1408,
        stretches: vec![],
    };
    assert_eq!(check_buffer(&none), None);
    assert!(!is_as_long(&none, 0));
    let t = Layout {
        lasting: vec![Lasting {
            name: 1,
            buffer_layout: none,
            kind: BufferKind::InPlace { stays: false },
        }],
    };
    assert!(!is_right(&t));
}

#[test]
fn what_the_host_reads_lies_as_on_the_one_device() {
    let of = |digits: &[u64], chip, array: &[Option<usize>]| BufferLayout {
        blocks: 1,
        stretches: vec![stretch(Element::I32, digits, chip, array)],
    };
    // The tokens of 1,024 rows; and the same with lengths of 1 and the chips' digit elsewhere.
    let plain = [
        of(&[1, 1024], 0, &[Some(1)]),
        of(&[4, 1, 3], 1, &[None, Some(0), Some(2), None]),
        of(&[4, 3, 1], 2, &[Some(0), Some(1)]),
        of(&[1], 0, &[]),
    ];
    for b in &plain {
        assert!(is_plain(b));
        let size = check_buffer(b).expect("a right layout");
        let bytes = numbered(size);
        for c in [0, 7] {
            assert_eq!(part_in_of(b, 0, c, &bytes), bytes);
        }
    }
    let codes = stretch(Element::U8, &[1, 8], 0, &[Some(1)]);
    let wrong = [
        // Cut; its dimensions exchanged; two stretches; two blocks; no stretch; a layout that is
        // not right.
        of(&[8, 128], 0, &[Some(1)]),
        of(&[1, 4, 3], 0, &[Some(2), Some(1)]),
        BufferLayout {
            blocks: 1,
            stretches: vec![codes.clone(), codes.clone()],
        },
        BufferLayout {
            blocks: 2,
            stretches: vec![codes],
        },
        BufferLayout {
            blocks: 1,
            stretches: vec![],
        },
        BufferLayout {
            blocks: 1,
            stretches: vec![StretchLayout {
                element: Element::I32,
                digits: vec![1, 4],
                chip: 2,
                array: vec![Some(1)],
            }],
        },
    ];
    for b in &wrong {
        assert!(!is_plain(b));
    }
}

#[test]
fn a_table_has_the_bytes_of_its_elements() {
    // 32 rows: their tokens, their positions in 64 bits, and a page table of two requests.
    let table = |element, shape: &[u64], bytes, at| BlockTableLayout {
        buffer: 325,
        from: 0,
        bytes,
        at,
        element,
        shape: shape.to_vec(),
        kept: false,
    };
    let block = |tables| BlockLayout {
        bytes: 4096,
        tables,
        words: vec![],
    };
    let tokens = table(Element::I32, &[32], 128, 0);
    let positions = table(Element::I64, &[32], 256, 128);
    let pages = table(Element::I32, &[2, 64], 512, 384);
    assert!(is_block(&block(vec![tokens.clone(), positions, pages])));
    for wrong in [
        // The positions in 32 bits; counted in words of 32 bits; a row less; more than a number
        // holds.
        table(Element::I32, &[32], 256, 128),
        table(Element::I64, &[32], 64, 128),
        table(Element::I64, &[31], 256, 128),
        table(Element::I64, &[1 << 62], 0, 128),
        table(Element::I32, &[1 << 40, 1 << 40], 0, 128),
    ] {
        assert!(!is_block(&block(vec![tokens.clone(), wrong])));
    }
}
