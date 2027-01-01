//! Ports and outputs in blocks (`out_exact`, `check_port`): codes of one byte with one scale for
//! each block of a token. A made-up unit that reads and stores such values passes; each planted
//! fault is refused at its own rule, by name.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::*;
use coral_plan_units::coordinates_serve::ONE_FOR_ALL;
use coral_plan_units::owned_cells::STORED_ELSEWHERE;
use coral_plan_units::one_output::*;
use coral_plan_units::port_points::*;
use coral_plan_units::unit::*;
use coral_plan_units::one_output::NOT_SHOWN;
use coral_spec::model::value::WordKindData;

/// The tokens a batch may have, and the elements of a token.
const TOKENS: i64 = 8;
const K: i64 = 256;
/// Parameters: the batch's tokens, 1 to `TOKENS`, and the bytes from one block's scales to the next
/// block's.
const N: u64 = 0;
const NEXT: u64 = 1;
/// Buffers: the codes and the scales that the unit reads, then those that it stores.
const CODES: u64 = 0;
const SCALES: u64 = 1;
const CODES_OUT: u64 = 2;
const SCALES_OUT: u64 = 3;
/// A buffer that the unit does not use.
const SPARE: u64 = 4;

fn dim(d: u64) -> VarData {
    VarData::Dim(d)
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn c(constant: i64) -> LinearData {
    lin(constant, vec![])
}

fn aff(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

fn tokens() -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(N)))])
}

/// `x == size * at + (at + 1)`, as the contract macro writes it.
fn split(x: u64, size: i64, at: u64) -> [AffineData; 2] {
    let one = |s: i64| {
        aff(lin(
            0,
            vec![(s, dim(x)), (-s * size, dim(at)), (-s, dim(at + 1))],
        ))
    };
    [one(1), one(-1)]
}

fn cell(buffer: u64, linear: LinearData, width: u64) -> CellData {
    CellData {
        buffer: BufferIx(buffer),
        offset: aff(linear),
        width,
    }
}

/// Codes of one byte, token after token, and the scales block after block: the scale of block `g`
/// of token `t` is at byte `4 * TOKENS * g + 4 * t`. `size` codes share one.
fn coded(codes: u64, scales: u64, size: i64) -> ViewData {
    let code = || cell(codes, lin(0, vec![(K, dim(0)), (1, dim(2))]), 1);
    let scale = cell(scales, lin(0, vec![(4, dim(0)), (4 * TOKENS, dim(3))]), 4);
    ViewData {
        rank: 5,
        bounds: vec![tokens(), c(1), c(K), c(K / size), c(size)],
        guards: split(2, size, 3).to_vec(),
        cells: vec![code(), scale],
        write_units: vec![code()],
        codec: 0,
        lane: c(0),
    }
}

fn target(base: u64) -> TargetData {
    TargetData {
        node: NodeIdData {
            base: NodeIx(base),
            sub: 0,
        },
        group: aff(c(-2)),
        index: aff(lin(0, vec![(1, dim(0))])),
        element: aff(lin(0, vec![(1, dim(2))])),
        pin: None,
    }
}

struct Case {
    nodes: NodesData,
    kinds: Vec<OpKindData>,
    lens: LensData,
    frame: FrameData,
    k: ContractData,
    b: BindingData,
}

/// Node 1 is computed from node 0, a client input: both are read and stored in blocks of `size`.
fn case(size: i64) -> Case {
    let input = InputData {
        source: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    };
    let node = |op, inputs| ExpansionNodes {
        subs: Places::of(vec![Some(NodeData { op, inputs })], None),
    };
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let tiles = vec![
        c(TOKENS * K),
        c(4 * TOKENS * (K / size)),
        c(TOKENS * K),
        c(4 * TOKENS * (K / size)),
        c(TOKENS * K),
    ];
    let one = || aff(c(1));
    Case {
        nodes: NodesData {
            expansions: vec![node(0, vec![]), node(1, vec![input])],
        },
        kinds: vec![OpKindData::ClientInput, OpKindData::Continuous],
        lens: LensData {
            expansion_lens: (0..2)
                .map(|_| ExpansionLens {
                    subs: Places::of(vec![K as u64], 0),
                })
                .collect(),
        },
        frame: FrameData {
            params: vec![(1, TOKENS), (4 * TOKENS, 4 * TOKENS)],
            allocs: vec![AllocData { device: 0, tiles }],
            buffers: (0..5)
                .map(|b| BufferData {
                    alloc: 0,
                    first: b,
                    count: 1,
                })
                .collect(),
        },
        k: ContractData {
            events: vec![event],
            items: aff(tokens()),
            inputs: vec![PortData {
                view: ViewData {
                    write_units: vec![],
                    ..coded(CODES, SCALES, size)
                },
                members: one(),
                zero: vec![],
                mirror: None,
                pin: None,
            }],
            body: vec![BodyNodeData {
                op: 1,
                args: vec![OperandData::Input(0)],
                len: aff(c(K)),
            }],
            outputs: vec![OutputData {
                view: coded(CODES_OUT, SCALES_OUT, size),
                source: OperandData::Body(0),
                live: vec![],
                pin: None,
            }],
        },
        b: BindingData {
            body_nodes: vec![NodeIdData {
                base: NodeIx(1),
                sub: 0,
            }],
            item_group: aff(c(-2)),
            item_index: aff(lin(0, vec![(1, dim(0))])),
            inputs: vec![target(0)],
            outputs: vec![target(1)],
        },
    }
}

fn run(size: i64, edit: impl FnOnce(&mut Case)) -> Result<(), Refusal> {
    let mut x = case(size);
    edit(&mut x);
    let t = UnitTables {
        nodes: &x.nodes,
        kinds: &x.kinds,
        lens: &x.lens,
        frame: &x.frame,
    };
    check_unit(
        &t,
        &x.k,
        &x.b,
        Site::none(),
        &mut StartAnswers::new(),
        &mut 0,
    )
}

/// A change of a view.
type Edit = fn(&mut ViewData);

/// The unit in blocks of 16 after `edit` of the port's view.
fn read(edit: impl FnOnce(&mut ViewData)) -> Result<(), Refusal> {
    run(16, |x| edit(&mut x.k.inputs[0].view))
}

/// The unit in blocks of 16 after `edit` of the output's view.
fn stored(edit: impl FnOnce(&mut ViewData)) -> Result<(), Refusal> {
    run(16, |x| edit(&mut x.k.outputs[0].view))
}

fn failed(cause: &'static str, port: Option<u64>, values: Vec<i64>) -> Result<(), Refusal> {
    Err(Refusal::Failed {
        rule: Rule::Bindings,
        cause,
        site: Site {
            port,
            ..Site::none()
        },
        values,
    })
}

fn port(cause: &'static str) -> Result<(), Refusal> {
    failed(cause, Some(0), vec![])
}

fn output(cause: &'static str) -> Result<(), Refusal> {
    failed(cause, None, vec![0])
}

#[test]
fn codes_with_a_scale_a_block_pass() {
    for size in [16, 32, 128] {
        assert_eq!(run(size, |_| {}), Ok(()), "blocks of {size}");
    }
    // A last block that is not full: 256 elements in 3 blocks of 100.
    let ragged = |x: &mut Case| {
        for v in [&mut x.k.inputs[0].view, &mut x.k.outputs[0].view] {
            v.bounds[3] = c(3);
            v.bounds[4] = c(100);
            v.guards = split(2, 100, 3).to_vec();
        }
    };
    assert_eq!(run(16, ragged), Ok(()));
    // A weight: every token reads the same codes and scales.
    let weight = |x: &mut Case| {
        let v = &mut x.k.inputs[0].view;
        v.cells[0].offset.linear = lin(0, vec![(1, dim(2))]);
        v.cells[1].offset.linear = lin(0, vec![(4, dim(3))]);
    };
    assert_eq!(run(16, weight), Ok(()));
    // Scales of one byte.
    let narrow = |x: &mut Case| {
        for v in [&mut x.k.inputs[0].view, &mut x.k.outputs[0].view] {
            v.cells[1].width = 1;
            v.cells[1].offset.linear = lin(0, vec![(1, dim(0)), (TOKENS, dim(3))]);
        }
    };
    assert_eq!(run(16, narrow), Ok(()));
}

/// A copy's leaf in blocks: a contract with no body whose output copies its port names bytes that
/// are there and has no write unit. A kernel's output has to give its write unit, and so has an
/// output that is computed. A leaf that does give one is held to it like any output.
#[test]
fn a_copy_leaf_in_blocks_needs_no_write_unit() {
    let bare = |x: &mut Case| {
        x.k.outputs[0].source = OperandData::Input(0);
        x.b.outputs[0] = target(0);
        x.k.outputs[0].view.write_units.clear();
    };
    let leaf = |x: &mut Case| {
        x.k.body.clear();
        x.b.body_nodes.clear();
        bare(x);
    };
    assert_eq!(run(16, leaf), Ok(()));
    assert_eq!(run(16, bare), output(STORES_NOTHING));
    assert_eq!(stored(|v| v.write_units.clear()), output(STORES_NOTHING));
    let with_unit = |x: &mut Case, cell: usize| {
        leaf(x);
        let v = &mut x.k.outputs[0].view;
        v.write_units = vec![v.cells[cell].clone()];
    };
    assert_eq!(run(16, |x| with_unit(x, 0)), Ok(()));
    assert_eq!(run(16, |x| with_unit(x, 1)), output(ELEMENTS_MEET));
    // What a leaf shares is asked of it too: two blocks with one scale.
    let shared = |x: &mut Case| {
        leaf(x);
        x.k.outputs[0].view.cells[1].offset.linear = lin(0, vec![(4, dim(0)), (4, dim(3))]);
    };
    assert_eq!(run(16, shared), output(BLOCKS_MEET));
    let one_scale = |x: &mut Case| {
        leaf(x);
        x.k.outputs[0].view.cells[1].offset.linear = lin(0, vec![(4, dim(0))]);
    };
    assert_eq!(run(16, one_scale), output(ONE_FOR_ALL));
}

/// A matrix of 8 rows of 32 kept as one value: the element is split in row and column, the column
/// in blocks of 16. The codes lie column after column, so the place of a code is told by its row
/// and column. This is how the contract macro numbers them.
#[test]
fn a_part_that_is_split_again_passes() {
    let nested = |v: &mut ViewData, codes: u64, scales: u64| {
        let code = || {
            cell(
                codes,
                lin(0, vec![(K, dim(0)), (1, dim(3)), (8, dim(4))]),
                1,
            )
        };
        v.rank = 7;
        v.bounds = vec![tokens(), c(1), c(K), c(8), c(32), c(2), c(16)];
        v.guards = [split(2, 32, 3), split(4, 16, 5)].concat();
        let scale = cell(
            scales,
            lin(0, vec![(64, dim(0)), (8, dim(3)), (4, dim(5))]),
            4,
        );
        v.cells = vec![code(), scale];
        if !v.write_units.is_empty() {
            v.write_units = vec![code()];
        }
    };
    let both = |x: &mut Case| {
        nested(&mut x.k.inputs[0].view, CODES, SCALES);
        nested(&mut x.k.outputs[0].view, CODES_OUT, SCALES_OUT);
    };
    assert_eq!(run(16, both), Ok(()));
    // The code's place without its column.
    let open = |x: &mut Case| {
        both(x);
        let v = &mut x.k.outputs[0].view;
        for c in [&mut v.cells[0], &mut v.write_units[0]] {
            c.offset.linear.terms.pop();
        }
    };
    assert_eq!(run(16, open), output(ELEMENTS_MEET));
}

/// The scale of the neighbouring block: the guards put the element one block on, or back; or the
/// block's number starts at 1.
#[test]
fn the_scale_of_the_block_beside_is_refused() {
    for by in [-16, 16] {
        let beside = |v: &mut ViewData| {
            v.guards[0].linear.constant = by;
            v.guards[1].linear.constant = -by;
        };
        assert_eq!(read(beside), port(PORT_POINTS));
        assert_eq!(stored(beside), output(NOT_SHOWN));
    }
    // The scale's place one block on: the last block's scale is past the buffer. (A port's place is
    // held against its buffer where its event declares the read.)
    let next = |v: &mut ViewData| v.cells[1].offset.linear.constant = 4 * TOKENS;
    assert_eq!(stored(next), output(OUT_OFFSET));
}

/// Tokens of scales with a stride below the most tokens: block 1 of token 0 has the scale of block
/// 0 of the last token.
#[test]
fn scales_with_a_short_stride_are_refused() {
    let short = |v: &mut ViewData| v.cells[1].offset.linear.terms[1].0 = 4 * (TOKENS - 1);
    assert_eq!(stored(short), output(BLOCKS_MEET));
    // Of a port the value rules say it: another view stored what its cells hold.
    assert_eq!(read(short), Ok(()));
}

/// Scales that lie a parameter's number of bytes apart, here always enough for the most tokens. The
/// overlap rule knows strides that are numbers, as those of all served plans are.
#[test]
fn scales_with_a_stride_that_is_a_parameter_are_refused() {
    let by_parameter = |v: &mut ViewData| {
        let l = &mut v.cells[1].offset.linear;
        l.terms.truncate(1);
        l.stride_terms.push((3, NEXT));
    };
    assert_eq!(stored(by_parameter), output(BLOCKS_MEET));
}

/// A port is asked for its scale here. How many cells an output's value has is its format's to say
/// (`check_formats`, coral-plan-verifier), which refuses this one.
#[test]
fn a_dropped_scale_is_refused() {
    assert_eq!(read(|v| v.cells.truncate(1)), port(ONE_FOR_ALL));
    assert_eq!(stored(|v| v.cells.truncate(1)), Ok(()));
    // It is there, and every block of a token has the first one's.
    let first = |v: &mut ViewData| v.cells[1].offset.linear.terms.truncate(1);
    assert_eq!(read(first), port(ONE_FOR_ALL));
    assert_eq!(stored(first), output(ONE_FOR_ALL));
    // One scale for all tokens and blocks.
    let one = |v: &mut ViewData| v.cells[1].offset.linear = c(0);
    assert_eq!(read(one), port(ONE_FOR_ALL));
    assert_eq!(stored(one), output(ONE_FOR_ALL));
}

#[test]
fn two_codes_in_one_byte_are_refused() {
    // Two codes a byte: the byte is the pair's block, the half its lane. Neither the view nor the
    // format list says that a byte of this format has two lanes, so the two would claim one byte.
    let halves = |v: &mut ViewData| {
        v.bounds[3] = c(K / 2);
        v.bounds[4] = c(2);
        v.guards = split(2, 2, 3).to_vec();
        v.cells[0].offset.linear = lin(0, vec![(K / 2, dim(0)), (1, dim(3))]);
        v.cells.truncate(1);
        v.lane = lin(0, vec![(1, dim(4))]);
        v.write_units = vec![v.cells[0].clone()];
    };
    // A port may read one byte for two elements: that it is what was stored, lane and all, is the
    // value rules' to say.
    assert_eq!(read(halves), Ok(()));
    assert_eq!(stored(halves), output(ELEMENTS_MEET));
    // Without a lane both elements are the byte's one code.
    let one_code = |v: &mut ViewData| {
        halves(v);
        v.lane = c(0);
    };
    assert_eq!(read(one_code), Ok(()));
    assert_eq!(stored(one_code), output(ELEMENTS_MEET));
    let one_unit = |v: &mut ViewData| {
        for c in [&mut v.cells[0], &mut v.write_units[0]] {
            c.offset.linear = lin(0, vec![(K, dim(0)), (1, dim(3))]);
        }
    };
    assert_eq!(stored(one_unit), output(ELEMENTS_MEET));
    // Tokens of codes one byte short, and a code of two bytes at every byte.
    let short = |v: &mut ViewData| {
        for c in [&mut v.cells[0], &mut v.write_units[0]] {
            c.offset.linear.terms[0].0 = K - 1;
        }
    };
    assert_eq!(stored(short), output(ELEMENTS_MEET));
    let wide = |v: &mut ViewData| {
        for c in [&mut v.cells[0], &mut v.write_units[0]] {
            c.width = 2;
        }
    };
    assert_eq!(stored(wide), output(OUT_OFFSET));
    // The last code of two bytes would end behind the buffer; with room for it two codes meet.
    let room = |x: &mut Case| {
        x.frame.allocs[0].tiles[CODES_OUT as usize].constant += 1;
        wide(&mut x.k.outputs[0].view);
    };
    assert_eq!(run(16, room), output(ELEMENTS_MEET));
    // The scale is no element's own: two write units.
    assert_eq!(
        stored(|v| v.write_units = vec![v.cells[0].clone(), v.cells[1].clone()]),
        output(ELEMENTS_MEET)
    );
}

#[test]
fn a_view_that_is_not_split_by_its_guards_is_refused() {
    let table: [(&str, Edit); 5] = [
        ("a guard missing", |v| drop(v.guards.pop())),
        ("a guard twice", |v| v.guards[1] = v.guards[0].clone()),
        ("another size in the guards", |v| {
            v.guards = split(2, 32, 3).to_vec()
        }),
        ("blocks that a parameter counts", |v| v.bounds[3] = tokens()),
        ("half a pair", |v| {
            v.rank = 4;
            v.bounds.truncate(4);
        }),
    ];
    for (what, edit) in table {
        assert_eq!(read(edit), port(PORT_POINTS), "{what}");
        let own = match what {
            // The scale reads a coordinate that the view has not.
            "half a pair" => output(OUT_OFFSET),
            _ => output(NOT_SHOWN),
        };
        assert_eq!(stored(edit), own, "{what}");
    }
    // A guard more that always holds takes no point away.
    let more = |v: &mut ViewData| v.guards.push(aff(c(0)));
    assert_eq!(read(more), Ok(()));
    assert_eq!(stored(more), Ok(()));
    // A pair that splits itself, or the token: each element is at one point, and all of a token are
    // in one block, with one scale.
    for x in [3, 0] {
        let other = |v: &mut ViewData| v.guards = split(x, 16, 3).to_vec();
        assert_eq!(read(other), port(ONE_FOR_ALL), "coordinate {x}");
        assert_eq!(stored(other), output(ONE_FOR_ALL), "coordinate {x}");
    }
    // One block too few: the last elements have no point.
    assert_eq!(read(|v| v.bounds[3] = c(K / 16 - 1)), port(PORT_POINTS));
    assert_eq!(stored(|v| v.bounds[3] = c(K / 16 - 1)), output(NOT_SHOWN));
    // One element short, in a view that is right for its own length.
    assert_eq!(read(|v| v.bounds[2] = c(K - 1)), port(PORT_SHAPE));
}

#[test]
fn a_view_that_loads_a_word_or_has_a_wrong_name_is_refused() {
    let word = || {
        (
            1,
            WordData {
                buffer: BufferIx(CODES),
                index: c(0),
                kind: WordKindData::I32,
            },
        )
    };
    assert_eq!(
        read(|v| v.cells[1].offset.words.push(word())),
        port(PORT_POINTS)
    );
    assert_eq!(
        stored(|v| v.write_units[0].offset.words.push(word())),
        output(STORED_ELSEWHERE)
    );
    assert_eq!(read(|v| v.cells[1].buffer = BufferIx(9)), port(PORT_CELLS));
    assert_eq!(
        stored(|v| v.cells[1].offset.words.push(word())),
        output(OUT_OFFSET)
    );
    assert_eq!(
        run(16, |x| x.b.inputs[0].index = aff(lin(0, vec![(1, dim(3))]))),
        port(PORT_NAME)
    );
}

/// **What this check does not catch**: blocks of 32 over codes that were stored in blocks of 16.
/// Both are right views of a token, and the scales of the wider blocks lie in the buffer. The value
/// sources hold the port against the view that stored the value, word for word
/// (`coral-plan-dataflow`, `CAUSE_NO_SOURCE`).
#[test]
fn another_size_of_blocks_is_a_right_view_too() {
    assert_eq!(
        run(16, |x| x.k.inputs[0].view = ViewData {
            write_units: vec![],
            ..coded(CODES, SCALES, 32)
        }),
        Ok(())
    );
}

/// A pair of outputs in blocks: apart in two tiles, refused in one.
#[test]
fn two_outputs_in_blocks_do_not_share_a_tile() {
    let two = |tile: u64| {
        run(16, |x| {
            let v = coded(tile, SCALES_OUT, 16);
            x.k.outputs.push(OutputData {
                view: v,
                source: OperandData::Body(0),
                live: vec![],
                pin: None,
            });
            x.b.outputs.push(target(1));
        })
    };
    assert_eq!(two(CODES_OUT), failed(OUTPUTS_TOUCH, None, vec![0, 1]));
    assert_eq!(two(SPARE), Ok(()));
}
