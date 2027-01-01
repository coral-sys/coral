//! The kernels of a model with entries for blocks of words, and their contracts: the operators of
//! `coral_operator_values` that such a model has beside a dense one's, and the writes of what it
//! keeps. [`super::blocks_catalog`] adds them to the dense models' kernels.
use super::build::paged::{block_read, keep_of_blocks, keep_part, keep_raw, KeptWidths, ReadInput};
use super::build::stored::Place;
use super::build::{self, consts, op, rows, shared, Format, Shape, Slot};
use super::*;

/// How an input lies: a row a row, one for all, or the place of the row.
#[derive(Clone, Copy)]
enum InputLayout {
    Row(u64),
    Shared(u64),
    Place,
}

/// The number of an operator in `block_rows.rs`, its inputs, and the length of its result.
fn row_op(id: &str, w: &[u64]) -> Option<(u64, Vec<InputLayout>, u64)> {
    use InputLayout::{Place, Row, Shared};
    Some(match (id, w) {
        ("coral/hyper-weights", [k, d, ..]) => {
            let mix = (2 + k) * k;
            (
                0,
                vec![Row(k * d), Shared(mix * k * d), Shared(3), Shared(mix)],
                mix,
            )
        }
        ("coral/hyper-last", [k, d, ..]) => (
            1,
            vec![Row(k * d), Shared(k * k * d), Shared(1), Shared(*k)],
            *k,
        ),
        ("coral/hyper-in", [k, d, _]) => (2, vec![Row(k * d), Row(*k)], *d),
        ("coral/hyper-out", [k, d, _]) => {
            (3, vec![Row(*d), Row(k * d), Row(*k), Row(k * k)], k * d)
        }
        ("coral/rms-scale", [n, d, ..]) => (4, vec![Row(n * d)], n * d),
        ("coral/quant-mx", [n, ..]) => (5, vec![Row(*n)], *n),
        ("coral/mx-codes", [n, ..]) => (6, vec![Row(*n)], *n),
        ("coral/mx-scales", [n, group, ..]) => (7, vec![Row(*n)], n.checked_div(*group)?),
        ("coral/hadamard", [n, d, _]) => (8, vec![Row(n * d)], n * d),
        ("coral/unrotate-pairs", [n, d, _]) => (9, vec![Row(n * d), Row(d / 2), Row(d / 2)], n * d),
        ("coral/grouped-matmul", [g, out, inn, _]) => {
            (10, vec![Row(g * inn), Shared(g * out * inn)], g * out)
        }
        ("coral/cut-gated-silu", [n, ..]) => (11, vec![Row(*n), Row(*n)], *n),
        (
            "coral/rounded-experts-and-product",
            [_, chosen, width, inner, _, _, _, _, block, _, count, .., shared],
        ) => {
            let codes = count * inner * width;
            let weights = [codes, 2 * codes / block, codes / 2, codes / block].map(Shared);
            let other = [Row(*shared), Shared(width * shared)];
            let inputs = [Row(*width), Row(*chosen), Row(*chosen)]
                .into_iter()
                .chain(weights)
                .chain(other);
            (12, inputs.collect(), *width)
        }
        ("coral/routed-weights", [n, chosen, ..]) => (13, vec![Row(*n), Row(*chosen)], *chosen),
        ("coral/routed-choice", [n, chosen]) => (16, vec![Row(*n), Shared(*n)], *chosen),
        ("coral/choice-of-parts", [parts @ 1..=9, chosen]) => {
            (18, (0..*parts).map(|_| Row(2 * chosen)).collect(), *chosen)
        }
        ("coral/choice-by-scores", [parts @ 1..=9, _, _, places]) => (
            20,
            (0..*parts).map(|_| Row(places + 1)).collect(),
            parts * places / 32,
        ),
        ("coral/lookup-back", [rows, width, _]) => (14, vec![Place, Shared(rows * width)], *width),
        ("coral/lookup-in-block", [block, width]) => {
            (15, vec![Place, Shared(block * width)], *width)
        }
        ("coral/add", [n, parts @ (1 | 3..=9), _]) => {
            (17, (0..*parts).map(|_| Row(*n)).collect(), *n)
        }
        ("coral/concat", [1, lens @ ..]) if (3..=9).contains(&lens.len()) => (
            19,
            lens.iter().copied().map(Row).collect(),
            lens.iter().sum(),
        ),
        _ => return None,
    })
}

const OTHER: &str = "an operator with words that this kernel does not have";

fn make_row(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (op, w) = op(need, 0)?;
    let id = need.op_spec(op).ok_or(OTHER)?.id.clone();
    let (which, ins, out) = row_op(&id, w).ok_or(OTHER)?;
    const ROLES: [&str; 9] = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8"];
    let (mut slots, mut sizes) = (vec![], vec![ins.len() as u64]);
    for (role, (at, input)) in ROLES.into_iter().zip(ins.iter().enumerate()) {
        let (kind, len) = match input {
            InputLayout::Row(n) => {
                slots.push(rows(role, *n));
                (0, *n)
            }
            InputLayout::Shared(n) => {
                slots.push(shared(role, *n));
                (1, *n)
            }
            InputLayout::Place => {
                let format = build::row_numbers(
                    need,
                    op.inputs.get(at).ok_or("the angles are of a place")?,
                )?;
                slots.push(Slot {
                    role,
                    len: 1,
                    shape: Shape::Rows,
                    format,
                });
                (if format == Format::I64 { 2 } else { 3 }, 1)
            }
        };
        sizes.extend([kind, len]);
    }
    sizes.extend([out, which]);
    sizes.extend(w);
    build::contract(
        need,
        &code::BLOCK_ROWS,
        &slots,
        &[rows("out", out)],
        consts(&sizes),
    )
}

/// The contract of an operator that reads pages. Where the parts of a row and of an entry lie is
/// [`KeptWidths`]'s to say; the gates lie after the values.
fn make_read(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    use ReadInput::{Ends, Given, Kept};
    let (op, w) = op(need, 0)?;
    let id = &need.op_spec(op).ok_or(OTHER)?.id;
    // The last number is the places that a row reads of a store that gives old pages back.
    let (which, ins, out, window) = match (&id[..], w) {
        ("coral/block-entry", [block, before, width, _]) => {
            let all = (1 + before) * width;
            let rows = need.state_layout.ok_or(OTHER)?.cells_per_unit;
            let dense = [Place::dense(0, all), Place::dense(4 * all * rows, all)];
            let at = build::stored::raw(all).unwrap_or(dense);
            (
                0,
                at.map(|at| Kept {
                    len: all,
                    place: at,
                })
                .into(),
                *width,
                (1 + before) * block,
            )
        }
        ("coral/block-choice", [heads, width, block, chosen, group]) => {
            let at = KeptWidths {
                codes: *width,
                scales: width.checked_div(*group).ok_or(OTHER)?,
                turned: 0,
            };
            let state = need.state_layout.ok_or(OTHER)?;
            let mut ins = vec![
                Given(rows("q", heads * width)),
                Given(rows("weights", *heads)),
            ];
            ins.extend((0..2).map(|part| Ends {
                len: at.len(part),
                place: at.place(part, &state, *block),
                block: *block,
            }));
            (2, ins, *chosen, 0)
        }
        ("coral/block-choice-part", [heads, width, block, chosen, group, _, _, _]) => {
            let at = KeptWidths {
                codes: *width,
                scales: width.checked_div(*group).ok_or(OTHER)?,
                turned: 0,
            };
            let state = need.state_layout.ok_or(OTHER)?;
            let mut ins = vec![
                Given(rows("q", heads * width)),
                Given(rows("weights", *heads)),
            ];
            ins.extend((0..2).map(|part| Ends {
                len: at.len(part),
                place: at.place(part, &state, *block),
                block: *block,
            }));
            (3, ins, 2 * chosen, 0)
        }
        ("coral/block-scores", [heads, width, block, group, _, _, _, places]) => {
            let at = KeptWidths {
                codes: *width,
                scales: width.checked_div(*group).ok_or(OTHER)?,
                turned: 0,
            };
            let state = need.state_layout.ok_or(OTHER)?;
            let mut ins = vec![
                Given(rows("q", heads * width)),
                Given(rows("weights", *heads)),
            ];
            ins.extend((0..2).map(|part| Ends {
                len: at.len(part),
                place: at.place(part, &state, *block),
                block: *block,
            }));
            (4, ins, *places, 0)
        }
        // Its words say nothing of an entry: the only one that is counted is the index's, with 128
        // codes and one scale for each block of 4. The scales lie in an array of their own.
        ("coral/entries-of-part", [_, _, _, _]) => {
            let at = KeptWidths {
                codes: 128,
                scales: 1,
                turned: 0,
            };
            let state = need.state_layout.ok_or(OTHER)?;
            let ins = vec![Ends {
                len: at.len(1),
                place: Place {
                    alone: false,
                    ..at.place(1, &state, 4)
                },
                block: 4,
            }];
            (6, ins, 1, 0)
        }
        (
            "coral/attend-blocks" | "coral/attend-taken-blocks",
            [heads, width, turned, group, window, block, chosen, _],
        ) => {
            let codes = width.checked_sub(*turned).ok_or(OTHER)?;
            let at = KeptWidths {
                codes,
                scales: codes.checked_div(*group).ok_or(OTHER)?,
                turned: *turned,
            };
            let state = need.state_layout.ok_or(OTHER)?;
            let mut ins = vec![
                Given(rows("q", heads * width)),
                Given(shared("sink", *heads)),
            ];
            ins.extend((0..3).map(|part| Kept {
                len: at.len(part),
                place: at.place(part, &state, 1),
            }));
            if *block > 0 {
                // Where the rows give their pages back the entries lie in a store of their own.
                let entries = if state.steps_read.is_some() {
                    need.second_state_layout.ok_or(OTHER)?
                } else {
                    state
                };
                ins.extend((0..3).map(|part| Ends {
                    len: at.len(part),
                    place: at.place(part, &entries, *block),
                    block: *block,
                }));
            }
            if *chosen > 0 {
                ins.push(Given(rows("chosen", *chosen)));
            }
            let which = if id == "coral/attend-blocks" { 1 } else { 5 };
            (which, ins, heads * width, *window)
        }
        _ => return Err(OTHER),
    };
    let words: Vec<u64> = [which].into_iter().chain(w.iter().copied()).collect();
    block_read(need, &code::BLOCK_READS, &ins, out, &words, window)
}

/// The write of one part of a row, at every place or at the ends of blocks. A write knows its own
/// sizes alone, and finds its place by them.
fn make_keep_part(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let (op, w) = op(need, 0)?;
    let (part, at) = match (&need.op_spec(op).ok_or(OTHER)?.id[..], w) {
        ("coral/mx-codes", [codes, group, ..]) => (
            0,
            KeptWidths {
                codes: *codes,
                scales: codes.checked_div(*group).ok_or(OTHER)?,
                turned: 0,
            },
        ),
        ("coral/mx-scales", [codes, group, ..]) => (
            1,
            KeptWidths {
                codes: *codes,
                scales: codes.checked_div(*group).ok_or(OTHER)?,
                turned: 0,
            },
        ),
        ("coral/rotate-pairs", [1, heads, dim, _]) => (
            2,
            KeptWidths {
                codes: 0,
                scales: 0,
                turned: heads * dim,
            },
        ),
        _ => return Err(OTHER),
    };
    keep_part(need, [&code::KEEP_ROW, &code::KEEP_END], part, &at)
}

fn make_keep_two(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    keep_of_blocks(need, &code::KEEP_ROWS, 2)
}

macro_rules! rows_of {
    ($($name:literal: [$($word:expr),*]),* $(,)?) => {
        &[$(Kernel {
            id: concat!("coral.cpu/", $name, "-f32"),
            code: &code::BLOCK_ROWS,
            run: block_rows::run,
            ops: || vec![compute(concat!("coral/", $name), vec![$($word),*])],
            buckets: ALL,
            build: make_row,
        }),*]
    };
}

/// The sum of one part: what a card has that computes all of an operator which others share.
pub(super) const ONE_PART: &[Kernel] = &[Kernel {
    id: "coral.cpu/one-part-sum-f32",
    code: &code::BLOCK_ROWS,
    run: block_rows::run,
    ops: || vec![compute("coral/add", vec![any(), is(1), is(F32)])],
    buckets: ALL,
    build: make_row,
}];

/// What eight chips ask beside the others' kernels: the joins of what they have made in parts, the
/// sum and the parts of a row side by side; and the writes of a raw row's values and of its gates,
/// each by itself. Only a catalog for eight chips has them ([`super::entries_of_eight`]).
pub(super) const OF_EIGHT: &[Kernel] = &[
    Kernel {
        id: "coral.cpu/sum-of-eight-f32",
        code: &code::BLOCK_ROWS,
        run: block_rows::run,
        ops: || vec![compute("coral/add", vec![any(), is(8), is(F32)])],
        buckets: ALL,
        build: make_row,
    },
    Kernel {
        id: "coral.cpu/concat-of-eight-f32",
        code: &code::BLOCK_ROWS,
        run: block_rows::run,
        ops: || {
            let parts = (0..8).map(|_| any());
            vec![compute(
                "coral/concat",
                [is(1)].into_iter().chain(parts).collect(),
            )]
        },
        buckets: ALL,
        build: make_row,
    },
    Kernel {
        id: "coral.cpu/choice-by-scores-f32",
        code: &code::BLOCK_ROWS,
        run: block_rows::run,
        ops: || {
            let words = vec![any(), any(), any(), any()];
            vec![compute("coral/choice-by-scores", words)]
        },
        buckets: ALL,
        build: make_row,
    },
    kernel!(
        "coral.cpu/block-scores-f32",
        BLOCK_READS,
        block_reads,
        SEVERAL,
        vec![compute(
            "coral/block-scores",
            vec![any(), any(), any(), any(), any(), any(), any(), any()]
        )],
        make_read
    ),
    kernel!(
        "coral.cpu/entries-of-part-f32",
        BLOCK_READS,
        block_reads,
        SEVERAL,
        vec![compute(
            "coral/entries-of-part",
            vec![any(), any(), any(), any()]
        )],
        make_read
    ),
    kernel!(
        "coral.cpu/attend-taken-blocks-f32",
        BLOCK_READS,
        block_reads,
        SEVERAL,
        vec![compute(
            "coral/attend-taken-blocks",
            vec![any(), any(), any(), any(), any(), any(), any(), is(F32)]
        )],
        make_read
    ),
    kernel!(
        "coral.cpu/keep-raw-values-f32",
        KEEP_ROW,
        keep_row,
        SEVERAL,
        vec![kept("coral/matmul", vec![is(1), any(), any(), is(F32)])],
        |need| keep_raw(need, &code::KEEP_ROW, 0)
    ),
    kernel!(
        "coral.cpu/keep-raw-gates-f32",
        KEEP_ROW,
        keep_row,
        SEVERAL,
        vec![kept("coral/add", vec![any(), is(2), is(F32)])],
        |need| keep_raw(need, &code::KEEP_ROW, 1)
    ),
];

/// The kernels that no operator asks for: launches that a contract has in front of its own.
pub(super) const IN_FRONT: &[(&Code, CpuKernel)] = &[(&code::CLOSED_BLOCKS, closed_blocks::run)];

/// The matrix of the first product and that of the second, out of one weight, and both products of
/// one row. The kernel has this order in it, so four ops that read anything else are refused.
fn make_two_products(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let words = |i| op(need, i).map(|(_, words)| words);
    let (first, second) = (words(2)?, words(3)?);
    let (outs, inner) = ([first[1], second[1]], first[2]);
    let [a, b] = outs.map(|out| out * inner);
    if second[2] != inner || words(0)? != [1, a + b, 0, a] || words(1)? != [1, a + b, a, b] {
        return Err(
            "the kernel takes one matrix and then the other in one weight, for rows of one length",
        );
    }
    let [cut, after, low, high] = &need.ops[..4] else {
        return Err("four ops");
    };
    let source = |of: &NeedOpWire, i: usize| of.inputs.get(i).map(|n| (n.base, n.sub));
    let node = |of: &NeedOpWire| Some((of.node.base, of.node.sub));
    if source(cut, 0) != source(after, 0) || source(low, 0) != source(high, 0) {
        return Err("the kernel has one weight and one row");
    }
    if source(low, 1) != node(cut) || source(high, 1) != node(after) {
        return Err(
            "the kernel multiplies by the first matrix first and by the one behind it second",
        );
    }
    let inputs = [shared("weight", a + b), rows("x", inner)];
    let out = [rows("first", outs[0]), rows("second", outs[1])];
    build::fused(
        need,
        &code::TWO_PRODUCTS,
        &inputs,
        &[a, b],
        &out,
        consts(&[outs[0], outs[1], inner]),
    )
}

/// The two products of one row whose matrices are one weight.
pub(super) const TWO: &[Kernel] = &[kernel!(
    "coral.cpu/two-products-f32",
    TWO_PRODUCTS,
    two_products,
    ALL,
    vec![
        compute("coral/slice", vec![is(1), any(), is(0), any()]),
        compute("coral/slice", vec![is(1), any(), any(), any()]),
        compute("coral/matmul", vec![is(1), any(), any(), is(F32)]),
        compute("coral/matmul", vec![is(1), any(), any(), is(F32)]),
    ],
    make_two_products
)];

pub(super) const ROW_OPS: &[Kernel] = rows_of! {
    "hyper-weights": [any(), any(), any(), any(), any(), any(), any(), is(F32)],
    "hyper-last": [any(), any(), any(), any(), any(), any(), is(F32)],
    "hyper-in": [any(), any(), is(F32)],
    "hyper-out": [any(), any(), is(F32)],
    "rms-scale": [any(), any(), any(), any(), is(F32)],
    "quant-mx": [any(), any(), any(), any()],
    "mx-codes": [any(), any(), any(), any()],
    "mx-scales": [any(), any(), any(), any()],
    "lookup-back": [any(), any(), any()],
    "lookup-in-block": [any(), any()],
    "hadamard": [any(), any(), is(F32)],
    "unrotate-pairs": [any(), any(), is(F32)],
    "grouped-matmul": [any(), any(), any(), is(F32)],
    "cut-gated-silu": [any(), any(), any(), is(F32)],
    // A part of the experts too, and in the form that a card reads them in.
    "rounded-experts-and-product": [any(), any(), any(), any(), any(), any(), any(), any(), any(), any(), any(), is(F32), any(), any(), any()],
    "routed-choice": [any(), any()],
    "choice-of-parts": [any(), any()],
    "routed-weights": [any(), any(), any(), any(), is(F32)],
};

macro_rules! keeps {
    ($($name:literal: $id:literal, [$($word:expr),*]),* $(,)?) => {
        &[$(
            kernel!(concat!("coral.cpu/keep-", $name, "-f32"), KEEP_ROW, keep_row, SEVERAL, vec![kept($id, vec![$($word),*])], make_keep_part),
            kernel!(concat!("coral.cpu/keep-", $name, "-end-of-4-f32"), KEEP_END, keep_end, SEVERAL, vec![kept_ends(4, $id, vec![$($word),*])], make_keep_part),
            kernel!(concat!("coral.cpu/keep-", $name, "-end-of-8-f32"), KEEP_END, keep_end, SEVERAL, vec![kept_ends(8, $id, vec![$($word),*])], make_keep_part),
            kernel!(concat!("coral.cpu/keep-", $name, "-end-of-128-f32"), KEEP_END, keep_end, SEVERAL, vec![kept_ends(128, $id, vec![$($word),*])], make_keep_part),
        )*]
    };
}

/// The writes of the three parts of a row, each by itself, at every place and once in a block,
/// whose size is the kernel's.
pub(super) const KEEPS: &[Kernel] = keeps! {
    "codes": "coral/mx-codes", [any(), any(), any(), any()],
    "scales": "coral/mx-scales", [any(), any(), any(), any()],
    "turned": "coral/rotate-pairs", [is(1), any(), any(), is(F32)],
};

/// The operators that read pages, and the write of the two rows from which entries are made.
pub(super) const PAGED_OPS: &[Kernel] = &[
    kernel!(
        "coral.cpu/block-entry-f32",
        BLOCK_READS,
        block_reads,
        SEVERAL,
        vec![compute(
            "coral/block-entry",
            vec![any(), any(), any(), is(F32)]
        )],
        make_read
    ),
    kernel!(
        "coral.cpu/block-choice-f32",
        BLOCK_READS,
        block_reads,
        SEVERAL,
        vec![compute(
            "coral/block-choice",
            vec![any(), any(), any(), any(), any()]
        )],
        make_read
    ),
    kernel!(
        "coral.cpu/block-choice-part-f32",
        BLOCK_READS,
        block_reads,
        SEVERAL,
        vec![compute(
            "coral/block-choice-part",
            vec![any(), any(), any(), any(), any(), any(), any(), any()]
        )],
        make_read
    ),
    kernel!(
        "coral.cpu/attend-blocks-f32",
        BLOCK_READS,
        block_reads,
        SEVERAL,
        vec![compute(
            "coral/attend-blocks",
            vec![any(), any(), any(), any(), any(), any(), any(), is(F32)]
        )],
        make_read
    ),
    kernel!(
        "coral.cpu/keep-values-and-gates-f32",
        KEEP_ROWS,
        keep_rows,
        SEVERAL,
        vec![
            kept("coral/matmul", vec![is(1), any(), any(), is(F32)]),
            kept("coral/add", vec![any(), is(2), is(F32)]),
        ],
        make_keep_two
    ),
];
