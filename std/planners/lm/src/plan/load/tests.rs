//! What a GPU reads of a weight, by the op spec that cuts it: the runs, the host's launch, and each
//! refusal by its reason.
use super::coded::{coded, ANOTHER, INSIDE, NO_BLOCKS};
use super::*;
use coral_plan_schema::copy::HOST_SCALED;
use coral_plan_schema::data::ArgWire;
use coral_plan_schema::ids::NodeIxWire;

/// Codes in tiles, two a byte, and scales less by a number, one a byte: made-up operators in the
/// form of DeepSeek-V4's.
const LAID: [LaidOperator; 2] = [
    LaidOperator {
        id: TILES,
        form: 0,
        block: [64, 64],
        in_a_byte: 2,
        more: 0,
    },
    LaidOperator {
        id: SCALES,
        form: 1,
        block: [64, 1],
        in_a_byte: 1,
        more: 1,
    },
];
const TILES: &str = "t/tiles";
const SCALES: &str = "t/scales";

/// How many numbers a hidden state of Qwen3.6 has.
const H: u64 = 2048;

fn row(id: &str, words: &[u64]) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.to_string(),
        attributes: words.to_vec(),
    }
}

/// The part that a fact of `n` numbers of two bytes names, cut by `row`.
fn part(spec: RegisteredSpecWire, n: u64) -> Result<Part, BuildError> {
    part_in(spec, &flat(BufferIxWire(0), 2, n, 0), n * 2)
}

/// The part that a fact with the view `view` of `bytes` bytes names, cut by `row`.
fn part_in(spec: RegisteredSpecWire, view: &ViewWire, bytes: u64) -> Result<Part, BuildError> {
    let node = NodeIdWire {
        base: NodeIxWire(7),
        sub: 1,
    };
    let target = TargetWire {
        node,
        group: constant_affine(0),
        index: constant_affine(0),
        element: constant_affine(0),
        pin: None,
    };
    Part::of((&[spec][..], &ByLoad::new(), &LAID), view, &target, bytes)
}

/// What a refusal says.
fn why(r: Result<Part, BuildError>) -> &'static str {
    match r {
        Err(BuildError::WeightPart {
            node: 7,
            sub: 1,
            why,
        }) => why,
        Err(e) => panic!("{e:?}"),
        Ok(_) => "taken",
    }
}

/// **The weight of `[q | k | v]` on two GPUs**: each reads half of the 2,048 rows of q, of the
/// 2,048 of k and of the 4,096 of v. A row has 2,048 numbers.
#[test]
fn each_gpu_reads_a_run_of_q_k_and_v() {
    for gpu in [0, 1] {
        let runs = [2048, 2048, 4096].map(|n| RowSectionRun {
            section: n * H,
            first: gpu * n / 2 * H,
            count: n / 2 * H,
        });
        let words: Vec<u64> = [1, 8192 * H]
            .into_iter()
            .chain(runs.iter().flat_map(|r| [r.section, r.first, r.count]))
            .collect();
        let p = part(row(SECTION_SLICE, &words), 4096 * H).expect("a part");
        assert_eq!(
            (&p.runs[..], p.part(), p.whole_bytes()),
            (&runs[..], 4096 * H, 8192 * H * 2),
            "GPU {gpu}"
        );
    }
}

/// A row that is one section has the one run that `coral/slice` names.
#[test]
fn a_slice_is_one_run_of_the_row() {
    let p = part(row(SLICE, &[4, 6, 3, 3]), 12).expect("a part");
    assert_eq!(
        (p.runs, p.rows, p.columns),
        (
            vec![RowSectionRun {
                section: 6,
                first: 3,
                count: 3
            }],
            4,
            6
        )
    );
}

#[test]
fn each_cut_that_is_none_is_refused_by_name() {
    let why = |id: &str, words: &[u64]| why(part(row(id, words), 2));
    assert_eq!(why(SECTION_SLICE, &[1, 6, 4, 2, 2, 2, 0, 1]), "taken");
    assert_eq!(
        why(SECTION_SLICE, &[1, 6, 4, 3, 2, 2, 0, 1]),
        "a run of it goes past its section"
    );
    assert_eq!(
        why(SECTION_SLICE, &[1, 6, 4, u64::MAX, 2, 2, 0, 1]),
        "a run of it goes past its section"
    );
    assert_eq!(
        why(SECTION_SLICE, &[1, 7, 4, 2, 2, 2, 0, 1]),
        "its sections do not add up to a row"
    );
    assert_eq!(
        why(SECTION_SLICE, &[1, 0]),
        "it has no row, or a row no section"
    );
    assert_eq!(
        why(SECTION_SLICE, &[1, 6]),
        "it has no row, or a row no section"
    );
    assert_eq!(
        why(SLICE, &[0, 6, 0, 1]),
        "it has no row, or a row no section"
    );
    assert_eq!(
        why(SECTION_SLICE, &[1, 6, 4, 2, 2, 2, 0, 0]),
        "a run of it is empty"
    );
    assert_eq!(
        why(SECTION_SLICE, &[1, 6, 4, 2, 2, 2]),
        "its operator cuts no row"
    );
    assert_eq!(
        why("coral/section-concat", &[1, 6, 0, 3]),
        "its operator cuts no row"
    );
    assert_eq!(
        why(SLICE, &[1, 6, 4, 3]),
        "a run of it goes past its section"
    );
    assert_eq!(
        why(SLICE, &[1, 6, 4, 1]),
        "the plans read more of it than the part has"
    );
    assert_eq!(
        why(SLICE, &[1 << 40, 1 << 40, 4, 1]),
        "its size does not fit"
    );
}

/// **A part of a weight with scales is whole blocks.** If a run or a section begins or ends inside
/// a block, some of its numbers share their scale with numbers outside it.
#[test]
fn a_part_of_a_block_is_refused_by_name() {
    // One GPU's part: 4,096 rows of 2,048 codes or of 1,024, in blocks of 128 by 128, with the
    // scales after the codes.
    let of_width = |columns: u64| {
        coded(
            [4096, columns as i64],
            [128, 128],
            (0, 0),
            (0, 4096 * columns as i64),
        )
    };
    let in_part = |columns, id: &str, words: &[u64]| {
        let view = of_width(columns);
        why(part_in(
            row(id, words),
            &view,
            4096 * columns / 128 / 128 * (128 * 128 + 4),
        ))
    };
    let said = |id: &str, words: &[u64]| in_part(H, id, words);
    // The words for the rows of [q | k | v], counted in numbers.
    let of = |k: [u64; 9]| [&[1, 8192 * H], &k.map(|n| n * H)[..]].concat();
    assert_eq!(
        said(
            SECTION_SLICE,
            &of([2048, 0, 1024, 2048, 1024, 1024, 4096, 2048, 2048])
        ),
        "taken"
    );
    // Half a key head is 64 rows. Each of the two cases changes one word.
    assert_eq!(
        said(
            SECTION_SLICE,
            &of([2048, 0, 1024, 2048, 1024, 960, 4096, 2048, 2048])
        ),
        INSIDE
    );
    assert_eq!(
        said(
            SECTION_SLICE,
            &of([2048, 0, 1024, 2048, 960, 1024, 4096, 2048, 2048])
        ),
        INSIDE
    );
    // The runs are whole blocks but the sections are not: the second section begins inside a block
    // of the row.
    assert_eq!(
        said(
            SECTION_SLICE,
            &of([2112, 0, 1024, 1984, 0, 1024, 4096, 2048, 2048])
        ),
        INSIDE
    );
    // The one run that `coral/slice` names, of the rows and of each row's columns.
    assert_eq!(said(SLICE, &[1, 8192 * H, 4096 * H, 4096 * H]), "taken");
    assert_eq!(said(SLICE, &[1, 8192 * H, 4096 * H, 4032 * H]), INSIDE);
    assert_eq!(said(SLICE, &[1, 8192 * H, 4032 * H, 4096 * H]), INSIDE);
    assert_eq!(in_part(H / 2, SLICE, &[4096, H, 1024, 1024]), "taken");
    assert_eq!(in_part(H / 2, SLICE, &[4096, H, 1024, 960]), INSIDE);
    assert_eq!(in_part(H / 2, SLICE, &[4096, H, 64, 1024]), INSIDE);
    // Whole blocks, but half of what the plans read; and an operator that cuts nothing.
    assert_eq!(said(SLICE, &[1, 4096 * H, 2048 * H, 2048 * H]), ANOTHER);
    assert_eq!(
        said("coral/section-concat", &[1, 6, 0, 3]),
        "its operator cuts no row"
    );
}

/// Views whose two cells are not codes in blocks with their scales: each case makes one change to a
/// view that is accepted.
#[test]
fn a_part_whose_scales_lie_elsewhere_is_refused_by_name() {
    let half = || row(SLICE, &[8, 8, 0, 4]);
    let taken = coded([8, 4], [4, 4], (0, 0), (0, 32));
    assert_eq!(why(part_in(half(), &taken, 40)), "taken");
    let with = |change: &dyn Fn(&mut ViewWire)| {
        let mut v = taken.clone();
        change(&mut v);
        why(part_in(half(), &v, 40))
    };
    assert_eq!(with(&|v| v.cells[1].offset.linear.constant += 4), NO_BLOCKS);
    assert_eq!(with(&|v| v.cells[1].buffer = BufferIxWire(1)), NO_BLOCKS);
    assert_eq!(
        with(&|v| v.cells[1].offset.linear.terms.swap(0, 1)),
        NO_BLOCKS
    );
    assert_eq!(with(&|v| v.cells[1].width = 2), NO_BLOCKS);
    assert_eq!(with(&|v| v.bounds[5].constant = 1), NO_BLOCKS);
    assert_eq!(with(&|v| v.bounds[6].constant = 3), NO_BLOCKS);
    assert_eq!(with(&|v| v.guards.truncate(4)), NO_BLOCKS);
}

/// The unit of GPU 3 of four, for a weight cut by columns and for one cut by rows, with the sizes
/// that the model has.
#[test]
fn the_host_cuts_the_scales_with_the_codes() {
    // For the whole and for the part: the rows and the numbers in a row. Then the words of the
    // operator.
    let cases = [
        (
            [4096i64, 8192],
            [4096i64, 2048],
            [4096u64, 8192, 3 * 2048, 2048],
        ),
        (
            [32768, 1024],
            [8192, 1024],
            [1, 32768 * 1024, 3 * 8192 * 1024, 8192 * 1024],
        ),
    ];
    for (whole, part, words) in cases {
        let codes = |[rows, line]: [i64; 2]| rows * line;
        let bytes = |of| codes(of) + codes(of) / 128 / 128 * 4;
        let on = |of, b: u64, first: i64| coded(of, [128, 128], (b, first), (b, first + codes(of)));
        let node = NodeIdWire {
            base: NodeIxWire(7),
            sub: 1,
        };
        let target = TargetWire {
            node,
            group: constant_affine(-1),
            index: constant_affine(0),
            element: constant_affine(0),
            pin: None,
        };
        // The plans read the part from byte 256 of a buffer that it shares with other weights.
        let (ops, view) = ([row(SLICE, &words)], on(part, 9, 256));
        let (host, slot) = (BufferIxWire(2), BufferIxWire(5));
        let digests = HostDigests {
            copy: &[1; 32],
            slice: &[2; 32],
        };
        let c = host_unit(
            (&ops, &LAID),
            (&view, &target, view.codec),
            (host, slot),
            CodeOfRank { kernel: 4, rank: 3 },
            digests,
        )
        .expect("a unit");
        // A number of the part owns the byte of its code. None owns the scale, which the block
        // shares.
        let mut stored = on(part, 5, 0);
        stored.write_units = stored.cells[..1].to_vec();
        assert_eq!(
            (&c.inputs[0].view, &c.outputs[0].view),
            (&on(whole, 2, 0), &stored)
        );
        let e = &c.events[0];
        assert_eq!(e.reads, [block_bytes(host, 0, bytes(whole) as u64, false)]);
        assert_eq!(e.writes, [block_bytes(slot, 0, bytes(part) as u64, true)]);
        let l = &e.launches[0];
        let said: Vec<_> = l.args[2..]
            .iter()
            .map(|a| match a {
                ArgWire::Scalar { value, width: 8 } => value.linear.constant as u64,
                _ => panic!("a word"),
            })
            .collect();
        assert_eq!(
            said,
            [&words[..], &[1, whole[1] as u64, 128, 128, 4]].concat()
        );
        assert_eq!((l.kernel, l.rank, &l.digest[..]), (4, 3, &HOST_SCALED[..]));
        assert_eq!(
            (c.body.len(), c.body[0].op, c.body[0].len.linear.constant),
            (1, 0, codes(part))
        );
        let p = Part::of(
            (&ops[..], &ByLoad::new(), &LAID),
            &view,
            &target,
            bytes(part) as u64,
        )
        .expect("a part");
        assert_eq!(
            p.kernel([1, 2, 3, 4]),
            4,
            "neither the copy, the slice nor the one that makes bytes"
        );
        assert_eq!(
            (p.whole_bytes(), p.part_bytes()),
            (bytes(whole) as u64, bytes(part) as u64)
        );
        assert_eq!(p.whole_target(&target).node.sub, 0);
    }
}

/// The second of four GPUs has matrices 64 to 127 of 256. The codes are those of the gate and up
/// matrices of DeepSeek-V4: 4,096 rows of 4,096 columns, two codes a byte. There is one scale for
/// 32 codes, and each is stored less by 117.
#[test]
fn a_part_of_the_experts_is_one_run_of_whole_matrices() {
    let of = |id, words: &[u64], n: u64| {
        part_in(row(id, words), &flat(BufferIxWire(0), 1, n, 0), n).expect("a part")
    };
    let codes = 4096 * 4096 / 2;
    let p = of(TILES, &[4096, 4096, 256, 64, 64], 64 * codes);
    let run = |one: u64| {
        vec![RowSectionRun {
            section: 256 * one,
            first: 64 * one,
            count: 64 * one,
        }]
    };
    assert_eq!(
        (p.runs.clone(), p.made.clone(), p.kernel([1, 2, 3, 4])),
        (run(codes), vec![0, 4096, 4096], 3)
    );
    assert_eq!(
        (p.rows, p.columns, p.width, p.whole_bytes()),
        (1, 256 * codes, 1, 256 * codes)
    );
    let p = of(SCALES, &[4096, 128, 256, 64, 64, 117], 64 * 4096 * 128);
    assert_eq!((p.runs, p.made), (run(4096 * 128), vec![1, 4096, 128, 117]));
    let cut = part(row(SLICE, &[4, 6, 3, 3]), 12).expect("a part");
    assert_eq!((cut.kernel([1, 2, 3, 4]), cut.made), (2, vec![]));
}

#[test]
fn bytes_that_the_host_cannot_make_are_refused_by_name() {
    let bytes = |id: &str, words: &[u64], n: u64| {
        why(part_in(row(id, words), &flat(BufferIxWire(0), 1, n, 0), n))
    };
    let (tiles, scales) = ([64, 128, 4, 2, 2], [64, 4, 4, 2, 2, 117]);
    assert_eq!(
        [bytes(TILES, &tiles, 8192), bytes(SCALES, &scales, 512)],
        ["taken"; 2]
    );
    assert_eq!(
        bytes(TILES, &tiles, 8193),
        "the plans read more of it than the part has"
    );
    let with = |words: &[u64], at: usize, w: u64| {
        let mut words = words.to_vec();
        words[at] = w;
        words
    };
    let no_blocks = "its matrices are no whole blocks, or have no size";
    for (at, w) in [(0, 32), (0, 0), (1, 96), (1, 0), (0, 1 << 62)] {
        assert_eq!(
            bytes(TILES, &with(&tiles, at, w), 1),
            no_blocks,
            "word {at}: {w}"
        );
    }
    for (at, w) in [(0, 96), (1, 0)] {
        assert_eq!(
            bytes(SCALES, &with(&scales, at, w), 1),
            no_blocks,
            "word {at}: {w}"
        );
    }
    let not_there = "the matrices of the part are none, or not among the weight's";
    for (at, w) in [(3, 3), (4, 0), (4, 3), (3, u64::MAX)] {
        assert_eq!(
            bytes(TILES, &with(&tiles, at, w), 1),
            not_there,
            "word {at}: {w}"
        );
        assert_eq!(
            bytes(SCALES, &with(&scales, at, w), 1),
            not_there,
            "word {at}: {w}"
        );
    }
    assert_eq!(
        bytes(TILES, &with(&tiles, 2, 1 << 62), 1),
        "its size does not fit"
    );
    assert_eq!(bytes(TILES, &scales, 1), "its operator has other words");
    assert_eq!(bytes(SCALES, &tiles, 1), "its operator has other words");
    assert_eq!(
        why(part(row(TILES, &tiles), 2)),
        "the host makes bytes, and its numbers are none"
    );
}

/// **Bytes that the host makes are read in the file's number format and written in the plans'
/// format.** The first says which bytes a file may have; what the slot holds is another number. The
/// ports and the events name the same two formats.
#[test]
fn the_host_reads_the_files_format_and_writes_the_plans() {
    const FILE: u64 = 5;
    let node = NodeIdWire {
        base: NodeIxWire(7),
        sub: 1,
    };
    let target = TargetWire {
        node,
        group: constant_affine(-1),
        index: constant_affine(0),
        element: constant_affine(0),
        pin: None,
    };
    let ops = [row(SCALES, &[64, 4, 8, 2, 2, 117])];
    let view = flat(BufferIxWire(9), 1, 2 * 64 * 4, 3);
    let digests = HostDigests {
        copy: &[1; 32],
        slice: &[2; 32],
    };
    let (host, slot) = (BufferIxWire(2), BufferIxWire(5));
    let made = host_unit(
        (&ops, &LAID),
        (&view, &target, FILE),
        (host, slot),
        CodeOfRank { kernel: 3, rank: 1 },
        digests,
    );
    let c = made.expect("a unit");
    assert_eq!([c.inputs[0].view.codec, c.outputs[0].view.codec], [FILE, 3]);
    assert_eq!(
        [c.events[0].reads[0].codec, c.events[0].writes[0].codec],
        [FILE, 3]
    );
}
