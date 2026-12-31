//! The copy check's tests: the builders' block forms pass, and every claim past them is refused by
//! its cause.
use super::*;
use coral_spec::model::value::WordKindData;

fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant: c,
        terms,
        stride_terms: vec![],
    }
}

fn aff(c: i64) -> AffineData {
    AffineData {
        linear: lin(c, vec![]),
        words: vec![],
    }
}

/// Item `i`, element `e` of a row of 8 two-byte numbers in buffer `b`, starting at byte `start`.
fn rows(b: u64, start: i64) -> ViewData {
    let off = AffineData {
        linear: lin(start, vec![(16, VarData::Dim(0)), (2, VarData::Dim(2))]),
        words: vec![],
    };
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: off.clone(),
        width: 2,
    };
    ViewData {
        rank: 3,
        bounds: vec![lin(4, vec![]), lin(1, vec![]), lin(8, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn dev(kind: DeviceKindData, ordinal: u64) -> DeviceData {
    DeviceData {
        node: 0,
        kind,
        ordinal,
    }
}

/// Device 0 is the host, devices 1 and 2 are GPUs. Buffer `b` of the frame lies on device `on[b]`.
fn deployment(k: ContractData, on: &[u64]) -> DeploymentData {
    let gpu = |o| {
        dev(
            DeviceKindData::Device {
                backend: "hip:gfx90a".to_string(),
            },
            o,
        )
    };
    let frame = FrameData {
        params: vec![],
        allocs: on
            .iter()
            .map(|&x| AllocData {
                device: x,
                tiles: vec![],
            })
            .collect(),
        buffers: (0..on.len() as u64)
            .map(|b| BufferData {
                alloc: b,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    let unit = UnitData {
        contract: ContractIx(0),
        binding: BindingData {
            body_nodes: vec![],
            item_group: aff(0),
            item_index: aff(0),
            inputs: vec![],
            outputs: vec![],
        },
        stream: coral_plan_ir::ids::StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![dev(DeviceKindData::Host, 0), gpu(0), gpu(1)],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![k],
        plans: vec![PlanData {
            units: vec![unit],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame,
            captured: None,
            hints: vec![],
        }],
    }
}

/// Buffers 0 to 3 on GPU 1, buffers 4 and 5 on the host, buffer 6 on GPU 2.
const ON: [u64; 7] = [1, 1, 1, 1, 0, 0, 2];

fn check(k: ContractData) -> Result<(), Refusal> {
    check_copies(&deployment(k, &ON), &mut 0)
}

fn refused(cause: &'static str) -> Result<(), Refusal> {
    Err(Refusal::Failed {
        rule: Rule::Contract,
        cause,
        site: Site {
            contract: Some(ContractIx(0)),
            ..Site::none()
        },
        values: vec![],
    })
}

fn refused_in_plan(cause: &'static str) -> Result<(), Refusal> {
    Err(Refusal::Failed {
        rule: Rule::Contract,
        cause,
        site: Site {
            plan: Some(0),
            unit: Some(UnitIx(0)),
            contract: Some(ContractIx(0)),
            ..Site::none()
        },
        values: vec![],
    })
}

/// A pointer into buffer `b` at byte `at`.
fn ptr(b: u64, at: AffineData) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(b),
        offset: at,
    }
}

/// A byte count.
fn count(n: AffineData) -> ArgData {
    ArgData::Scalar { value: n, width: 8 }
}

fn a_fact() -> Vec<AssertData> {
    vec![AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(0),
    }]
}

/// Every 32-bit word of `bytes` bytes of buffer `b` from byte `at`: one flat block. As a write, its
/// write units are its cells.
fn block(b: u64, at: i64, bytes: i64, write: bool) -> ViewData {
    let offset = || AffineData {
        linear: lin(at, vec![(4, VarData::Dim(0))]),
        words: vec![],
    };
    let cell = || CellData {
        buffer: BufferIx(b),
        offset: offset(),
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(bytes / 4, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: if write { vec![cell()] } else { vec![] },
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// A leaf: `rows(b, at)`, read only (no write units). It spans bytes `at` to `at + 64`.
fn leaf(b: u64, at: i64) -> ViewData {
    let mut v = rows(b, at);
    v.write_units = vec![];
    v
}

/// A builder's block copy: the event reads 2,048 bytes of buffer `from` from byte `at` and writes
/// them into buffer `to` from byte `to_at`; leaves at bytes 0, 64 and 512 of the block are the
/// ports and, moved, the outputs; the launch, on `device` with `peer`, names the two first bytes
/// and the length. It states `facts` after it.
fn block_copy_at(
    from: u64,
    at: i64,
    to: u64,
    to_at: i64,
    on: (u64, Option<u64>),
    facts: Vec<AssertData>,
) -> ContractData {
    let ats = [0, 64, 512];
    let launch = LaunchData {
        kernel: 9,
        rank: 0,
        device: on.0,
        digest: vec![1, 2, 3],
        grid: vec![],
        block: vec![],
        peer: on.1,
        args: vec![ptr(from, aff(at)), ptr(to, aff(to_at)), count(aff(2048))],
        comm: None,
    };
    ContractData {
        events: vec![EventData {
            launches: vec![launch],
            preds: vec![],
            reads: vec![block(from, at, 2048, false)],
            writes: vec![block(to, to_at, 2048, true)],
            int_pre: vec![],
            int_post: facts,
        }],
        items: aff(4),
        inputs: ats
            .iter()
            .map(|&a| PortData {
                view: leaf(from, at + a),
                members: aff(1),
                zero: vec![],
                mirror: None,
                pin: None,
            })
            .collect(),
        body: vec![],
        outputs: ats
            .iter()
            .enumerate()
            .map(|(i, &a)| OutputData {
                view: leaf(to, to_at + a),
                source: OperandData::Input(i as u64),
                live: vec![],
                pin: None,
            })
            .collect(),
    }
}

/// `block_copy_at` from byte 0 to byte 0.
fn block_copy(
    from: u64,
    to: u64,
    device: u64,
    peer: Option<u64>,
    facts: Vec<AssertData>,
) -> ContractData {
    block_copy_at(from, 0, to, 0, (device, peer), facts)
}

/// GPU 1 copies buffer 0 (on GPU 1) to buffer 6 (on its peer GPU 2), 64 bytes on.
fn a_copy() -> ContractData {
    block_copy_at(0, 0, 6, 64, (1, Some(2)), vec![])
}

/// The upload from the host's slot (buffer 5) to buffer 3 on GPU 1, with a fact.
fn an_upload() -> ContractData {
    block_copy(5, 3, 1, Some(0), a_fact())
}

#[test]
fn the_ends_lie_on_the_two_devices() {
    // The other way round: the launch on GPU 2 pulls from its peer GPU 1.
    assert_eq!(
        check(block_copy_at(0, 0, 6, 64, (2, Some(1)), vec![])),
        Ok(())
    );
    // Both ends on GPU 1 (buffers 0 and 2), though the peer is GPU 2: overlapping ranges of one
    // memory are not the vendor's copy.
    assert_eq!(
        check(block_copy_at(0, 0, 2, 64, (1, Some(2)), vec![])),
        refused_in_plan(copy_ends())
    );
    // A launch whose peer is its own device.
    assert_eq!(
        check(block_copy_at(0, 0, 2, 64, (1, Some(1)), vec![])),
        refused_in_plan(copy_ends())
    );
    // Both ends on the peer (GPU 2's buffer 6 to itself), none on the launch's device.
    assert_eq!(
        check(block_copy_at(6, 0, 6, 4096, (1, Some(2)), vec![])),
        refused_in_plan(copy_ends())
    );
}

#[test]
fn one_block_with_its_leaves_is_a_copy() {
    // A copy between GPUs 64 bytes on; the host's staging fill (inbox buffer 4 to slot buffer 5, no
    // peer); the upload after it; a readback.
    assert_eq!(check_copy_form(&a_copy()), Ok(()));
    assert_eq!(check(a_copy()), Ok(()));
    let fill = block_copy(4, 5, 0, None, vec![]);
    assert_eq!(check_copy_form(&fill), Ok(()));
    assert_eq!(check(fill), Ok(()));
    assert_eq!(check_copy_form(&an_upload()), Ok(()));
    assert_eq!(check(an_upload()), Ok(()));
    assert_eq!(check(block_copy(3, 5, 1, Some(0), vec![])), Ok(()));
    // A block from byte 1,024 of the slot, its leaves inside it.
    assert_eq!(
        check(block_copy_at(5, 1024, 3, 1024, (1, Some(0)), vec![])),
        Ok(())
    );
}

#[test]
fn copies_that_claim_more() {
    // The 2-byte shift: write unit 2 bytes further on than the cell.
    let mut k = an_upload();
    k.events[0].writes[0].write_units[0].offset.linear.constant += 2;
    assert_eq!(check(k), refused(copy_moves()));
    // The 2-byte shift between leaves: the second leaf lands 2 bytes further on than the block
    // moves it.
    let mut k = an_upload();
    k.outputs[1].view.cells[0].offset.linear.constant += 2;
    assert_eq!(check(k), refused(copy_moves()));
    // A row missing: the output's bound is narrower than the port's.
    let mut k = an_upload();
    k.outputs[0].view.bounds[0] = lin(3, vec![]);
    assert_eq!(check(k), refused(copy_moves()));
    // A body: a kernel that names a peer.
    let mut k = a_copy();
    k.body = vec![BodyNodeData {
        op: 0,
        args: vec![],
        len: aff(1),
    }];
    assert_eq!(check(k), refused(copy_shape()));
    // The event writes elsewhere than its outputs say (its launch with it).
    let mut k = an_upload();
    k.events[0].writes[0] = block(6, 0, 2048, true);
    k.events[0].launches[0].args[1] = ptr(6, aff(0));
    assert_eq!(check(k), refused(copy_moves()));
    // A leaf output that copies another leaf's port.
    let mut k = an_upload();
    k.outputs[1].source = OperandData::Input(0);
    assert_eq!(check(k), refused(copy_shape()));
    // A block whose offset loads a word, a read that is no block, two ranges in one launch.
    let mut k = an_upload();
    k.events[0].reads[0].cells[0].offset.words = vec![(
        1,
        WordData {
            buffer: BufferIx(0),
            index: lin(0, vec![]),
            kind: WordKindData::I32,
        },
    )];
    assert_eq!(check(k), refused(copy_shape()));
    let mut k = an_upload();
    k.events[0].reads[0] = leaf(5, 0);
    assert_eq!(check(k), refused(copy_shape()));
    let mut k = an_upload();
    k.events[0].reads.push(block(5, 2048, 64, false));
    k.events[0].writes.push(block(3, 2048, 64, true));
    assert_eq!(check(k), refused(copy_shape()));
    // A port with a fourth coordinate that nothing fixes: two points for each element.
    let mut k = an_upload();
    for v in [&mut k.inputs[0].view, &mut k.outputs[0].view] {
        v.rank = 4;
        v.bounds.push(lin(2, vec![]));
    }
    assert_eq!(check(k), refused(copy_counts()));
    // A port whose member count is not its bound 1, and one of rank 1.
    let mut k = an_upload();
    k.inputs[0].members = aff(2);
    assert_eq!(check(k), refused(copy_counts()));
    let mut k = an_upload();
    k.inputs[0].view = block(5, 0, 64, false);
    k.outputs[0].view = block(3, 0, 64, false);
    assert_eq!(check(k), refused(copy_counts()));
    // A contract with no peer and no leaf is not judged here.
    let mut k = a_copy();
    k.events[0].launches[0].peer = None;
    for x in &mut k.outputs {
        x.view.write_units = x.view.cells.clone();
    }
    k.body = vec![BodyNodeData {
        op: 0,
        args: vec![],
        len: aff(1),
    }];
    assert_eq!(check(k), Ok(()));
}

#[test]
fn the_launch_names_exactly_the_moved_range() {
    let with = |f: &dyn Fn(&mut LaunchData)| {
        let mut k = an_upload();
        f(&mut k.events[0].launches[0]);
        check(k)
    };
    // Four bytes too few, and none.
    assert_eq!(
        with(&|l| l.args[2] = count(aff(2044))),
        refused(copy_args())
    );
    assert_eq!(with(&|l| l.args[2] = count(aff(0))), refused(copy_args()));
    // The source 4 bytes on, the destination 4 bytes on, the two swapped.
    assert_eq!(with(&|l| l.args[0] = ptr(5, aff(4))), refused(copy_args()));
    assert_eq!(with(&|l| l.args[1] = ptr(3, aff(4))), refused(copy_args()));
    assert_eq!(with(&|l| l.args.swap(0, 1)), refused(copy_args()));
    // A grid, and a fourth argument.
    assert_eq!(with(&|l| l.grid = vec![aff(1)]), refused(copy_args()));
    assert_eq!(with(&|l| l.args.push(count(aff(0)))), refused(copy_args()));
    // A weight copy of 0 bytes: the block is empty, so no leaf lies inside it.
    let mut k = an_upload();
    k.events[0].reads[0] = block(5, 0, 0, false);
    k.events[0].writes[0] = block(3, 0, 0, true);
    k.events[0].launches[0].args[2] = count(aff(0));
    assert_eq!(check(k), refused_in_plan(copy_outside()));
}

#[test]
fn every_leaf_lies_inside_the_moved_bytes() {
    // A leaf at byte 2,000 reaches byte 2,064, past the 2,048 the block moves.
    let mut k = an_upload();
    k.inputs[2].view = leaf(5, 2000);
    k.outputs[2].view = leaf(3, 2000);
    assert_eq!(check(k), refused_in_plan(copy_outside()));
    // A leaf before a block that starts at byte 1,024.
    let mut k = block_copy_at(5, 1024, 3, 1024, (1, Some(0)), vec![]);
    k.inputs[0].view = leaf(5, 0);
    k.outputs[0].view = leaf(3, 0);
    assert_eq!(check(k), refused_in_plan(copy_outside()));
    // A leaf in another buffer than the block.
    let mut k = an_upload();
    k.inputs[1].view = leaf(4, 64);
    assert_eq!(check(k), refused(copy_moves()));
}

/// `x == size * at + (at + 1)` over coordinates, as the contract macro writes it.
fn split(x: u64, size: i64, at: u64) -> Vec<AffineData> {
    let terms = |s: i64| {
        vec![
            (s, VarData::Dim(x)),
            (-s * size, VarData::Dim(at)),
            (-s, VarData::Dim(at + 1)),
        ]
    };
    [1, -1]
        .map(|s| AffineData {
            linear: lin(0, terms(s)),
            words: vec![],
        })
        .to_vec()
}

/// 4 rows of 8 elements in blocks of 4 in buffer `b`: codes of one byte from byte 0, and a 4-byte
/// scale for each block of a row from byte 2,016. The last scale ends where the block that
/// `an_upload` moves does.
fn in_blocks(b: u64) -> ViewData {
    let cell = |at, terms, width| CellData {
        buffer: BufferIx(b),
        offset: AffineData {
            linear: lin(at, terms),
            words: vec![],
        },
        width,
    };
    ViewData {
        rank: 5,
        bounds: vec![
            lin(4, vec![]),
            lin(1, vec![]),
            lin(8, vec![]),
            lin(2, vec![]),
            lin(4, vec![]),
        ],
        guards: split(2, 4, 3),
        cells: vec![
            cell(0, vec![(8, VarData::Dim(0)), (1, VarData::Dim(2))], 1),
            cell(2016, vec![(8, VarData::Dim(0)), (4, VarData::Dim(3))], 4),
        ],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The upload whose first leaf is `in_blocks`, each side after `edit`.
fn an_upload_in_blocks(edit: impl Fn(&mut ViewData)) -> ContractData {
    let mut k = an_upload();
    let side = |b| {
        let mut v = in_blocks(b);
        edit(&mut v);
        v
    };
    k.inputs[0].view = side(5);
    k.outputs[0].view = side(3);
    k
}

/// Codes and the scales of their blocks move together: the elements of a block share a scale, and
/// each is still one point.
#[test]
fn a_leaf_may_lie_in_blocks() {
    assert_eq!(check_copy_form(&an_upload_in_blocks(|_| {})), Ok(()));
    assert_eq!(check(an_upload_in_blocks(|_| {})), Ok(()));
}

/// A change of a view.
type Edit = fn(&mut ViewData);

/// A leaf whose guards do not fix each element's block, or fix it by another rule than its bounds:
/// an element with two points, or none.
#[test]
fn a_leaf_whose_blocks_its_guards_do_not_fix_is_refused() {
    let table: [(&str, Edit); 8] = [
        ("no guards", |v| v.guards.clear()),
        ("one guard of the two", |v| v.guards.truncate(1)),
        ("a pair that splits a later coordinate", |v| {
            v.guards = split(4, 4, 3)
        }),
        ("a pair that splits the row", |v| v.guards = split(0, 4, 3)),
        ("blocks of 2 in the guards, of 4 in the bounds", |v| {
            v.guards = split(2, 2, 3)
        }),
        ("blocks of 8 in the guards, of 4 in the bounds", |v| {
            v.guards = split(2, 8, 3)
        }),
        ("a block too few", |v| v.bounds[3].constant = 1),
        ("half a pair", |v| {
            v.rank = 4;
            v.bounds.truncate(4);
        }),
    ];
    for (what, edit) in table {
        assert_eq!(
            check(an_upload_in_blocks(edit)),
            refused(copy_counts()),
            "{what}"
        );
    }
    let mut k = an_upload_in_blocks(|_| {});
    k.inputs[0].members = aff(2);
    assert_eq!(check(k), refused(copy_counts()));
}

/// The scales belong to the leaf: they lie inside the moved bytes, and they move by the codes'
/// shift.
#[test]
fn a_scale_that_is_not_moved_is_refused() {
    // The last scale reaches one byte past the moved bytes; the first starts before a block that
    // starts at byte 1,024.
    assert_eq!(
        check(an_upload_in_blocks(|v| v.cells[1]
            .offset
            .linear
            .constant += 1)),
        refused_in_plan(copy_outside())
    );
    let mut k = block_copy_at(5, 1024, 3, 1024, (1, Some(0)), vec![]);
    let up = |b| {
        let mut v = in_blocks(b);
        v.cells[0].offset.linear.constant = 1024;
        v.cells[1].offset.linear.constant = 1020;
        v
    };
    (k.inputs[0].view, k.outputs[0].view) = (up(5), up(3));
    assert_eq!(check(k), refused_in_plan(copy_outside()));
    // The output claims the scales one block on, and the scales of the rows' blocks exchanged.
    let mut k = an_upload_in_blocks(|_| {});
    k.outputs[0].view.cells[1].offset.linear.constant -= 4;
    assert_eq!(check(k), refused(copy_moves()));
    let mut k = an_upload_in_blocks(|_| {});
    k.outputs[0].view.cells[1].offset.linear.terms =
        vec![(4, VarData::Dim(0)), (16, VarData::Dim(3))];
    assert_eq!(check(k), refused(copy_moves()));
}

/// The 32-bit word at index `d0` of buffer `b`.
fn word(b: u64) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    }
}

/// For each of the first `n` words, word `d0` of buffer `x` less word `d0` of buffer `y` is at
/// least 0.
fn pair(x: u64, y: u64, n: i64) -> AssertData {
    let conclusion = AffineData {
        linear: lin(0, vec![]),
        words: vec![(1, word(x)), (-1, word(y))],
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(n, vec![])],
        guards: vec![],
        conclusion,
    }
}

/// The first `n` words of buffers `dst` and `src` are equal: the two pairs, as every builder makes
/// them.
fn pairs(dst: u64, src: u64, n: i64) -> Vec<AssertData> {
    words_equal(BufferIx(dst), BufferIx(src), n)
}

/// The host's fill: it stages the inbox block (buffer 4) into its slot (buffer 5), a host launch
/// with no peer and no body, stating `facts` after it.
fn a_fill(facts: Vec<AssertData>) -> ContractData {
    block_copy(4, 5, 0, None, facts)
}

#[test]
fn a_host_copy_is_judged_as_a_copy() {
    // The fill, and the fill stating that the block's 512 words of the slot equal the inbox's.
    assert_eq!(check(a_fill(vec![])), Ok(()));
    assert_eq!(check(a_fill(pairs(5, 4, 512))), Ok(()));
    // Within one buffer, to bytes that do not overlap.
    assert_eq!(
        check(block_copy_at(4, 0, 4, 2048, (0, None), vec![])),
        Ok(())
    );
    // No copy: its leaf moved 2 bytes further than the block.
    let mut k = a_fill(vec![]);
    k.outputs[0].view.cells[0].offset.linear.constant += 2;
    assert_eq!(check(k), refused(copy_moves()));
    // Its write names no written byte, or it has no write at all.
    let mut k = a_fill(vec![]);
    k.events[0].writes[0].write_units = vec![];
    assert_eq!(check(k), refused(copy_moves()));
    let mut k = a_fill(vec![]);
    k.events[0].writes = vec![];
    assert_eq!(check(k), refused(copy_shape()));
    // Its two ends overlap: buffer 4 to itself, 1,024 bytes on.
    assert_eq!(
        check(block_copy_at(4, 0, 4, 1024, (0, None), vec![])),
        refused_in_plan(copy_host_ends())
    );
    // One end off its host: the slot is buffer 3, on GPU 1.
    assert_eq!(
        check(block_copy(4, 3, 0, None, vec![])),
        refused_in_plan(copy_host_ends())
    );
}

#[test]
fn a_host_copy_states_only_its_own_word_pairs() {
    // A pair one word past the block (513 words of 2,048 bytes).
    assert_eq!(
        check(a_fill(pairs(5, 4, 513))),
        refused_in_plan(copy_pair())
    );
    // A pair with another buffer in place of the inbox.
    assert_eq!(
        check(a_fill(vec![pair(5, 3, 512)])),
        refused_in_plan(copy_pair())
    );
    // A pair at another place: the inbox's word one further on.
    let mut f = pair(5, 4, 512);
    if let AssertData::AllHold { conclusion, .. } = &mut f {
        conclusion.words[1].1.index.constant = 1;
    }
    assert_eq!(check(a_fill(vec![f])), refused_in_plan(copy_pair()));
    // A fact that is no pair, nor the count's lower bound: parameter 0 is not negative.
    let p0 = AffineData {
        linear: lin(0, vec![(1, VarData::Param(coral_plan_ir::ids::ParamIx(0)))]),
        words: vec![],
    };
    let other = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: p0,
    };
    assert_eq!(check(a_fill(vec![other])), refused_in_plan(copy_pair()));
    // The count's lower bound (512 words, at least 1) is the fill's own, its kernel checking the
    // length.
    let bound = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(1),
    };
    assert_eq!(check(a_fill(vec![bound])), Ok(()));
    // An upload states the pairs of its own two ends; one past its block, or its source paired with
    // a third buffer, is refused. A fact that loads no word of its source is the engine's to
    // evaluate.
    assert_eq!(
        check(block_copy(5, 3, 1, Some(0), pairs(3, 5, 512))),
        Ok(())
    );
    assert_eq!(
        check(block_copy(5, 3, 1, Some(0), pairs(3, 5, 513))),
        refused_in_plan(copy_pair())
    );
    assert_eq!(
        check(block_copy(5, 3, 1, Some(0), vec![pair(6, 5, 512)])),
        refused_in_plan(copy_pair())
    );
    assert_eq!(
        check(block_copy(5, 3, 1, Some(0), vec![pair(3, 6, 512)])),
        Ok(())
    );
    // An Apart fact on the device's words (the cache write's) passes; one whose left value loads a
    // slot word is refused.
    let family = |b: u64| FamilyData {
        rank: 1,
        bounds: vec![lin(4, vec![])],
        guards: vec![],
        value: AffineData {
            linear: lin(0, vec![]),
            words: vec![(1, word(b))],
        },
    };
    let apart = |l: u64| {
        vec![AssertData::Apart {
            left: family(l),
            right: family(3),
        }]
    };
    assert_eq!(check(block_copy(5, 3, 1, Some(0), apart(3))), Ok(()));
    assert_eq!(
        check(block_copy(5, 3, 1, Some(0), apart(5))),
        refused_in_plan(copy_pair())
    );
}

#[test]
fn other_host_units_are_not_judged() {
    // A host read: it reads the slot and writes nothing.
    let mut k = a_fill(a_fact());
    k.events[0].writes = vec![];
    k.outputs = vec![];
    k.inputs = vec![];
    assert_eq!(check(k), Ok(()));
    // A host unit with a body (a slice): its own kernel proof vouches for its whole contract.
    let mut k = a_fill(a_fact());
    for x in &mut k.outputs {
        x.view.cells[0].offset.linear.constant += 2;
        x.view.write_units = x.view.cells.clone();
    }
    k.body = vec![BodyNodeData {
        op: 0,
        args: vec![],
        len: aff(1),
    }];
    assert_eq!(check(k), Ok(()));
}

/// A launch on a GPU that names no peer is a kernel, with a body or without: the gather of all
/// ranks has none, and names what it writes. An output that does not is refused, for a second one
/// could store in the same bytes unseen.
#[test]
fn a_kernel_with_a_leaf_is_refused() {
    let kernel = |unit: bool| {
        let mut k = a_copy();
        k.events[0].launches[0].peer = None;
        if unit {
            for x in &mut k.outputs {
                x.view.write_units = x.view.cells.clone();
            }
        }
        check(k)
    };
    assert_eq!(kernel(false), refused(leaf_of_a_kernel()));
    assert_eq!(kernel(true), Ok(()));
}

/// A run of `end - start` words (parameters 2 and 1) from byte 0 of buffer `b`, at word `start`
/// when `at_start`.
fn run(b: u64, at_start: bool, write: bool) -> ViewData {
    let p = |i: u64| VarData::Param(coral_plan_ir::ids::ParamIx(i));
    let cell = || {
        let mut terms = vec![(4, VarData::Dim(0))];
        if at_start {
            terms.push((4, p(1)));
        }
        CellData {
            buffer: BufferIx(b),
            offset: AffineData {
                linear: lin(0, terms),
                words: vec![],
            },
            width: 4,
        }
    };
    ViewData {
        rank: 1,
        bounds: vec![lin(0, vec![(1, p(2)), (-1, p(1))])],
        guards: vec![],
        cells: vec![cell()],
        write_units: if write { vec![cell()] } else { vec![] },
        codec: 0,
        lane: lin(0, vec![]),
    }
}

#[test]
fn a_shift_may_name_parameters_but_no_coordinate() {
    // The table update's upload: the slot's run (buffer 5) written into the table (buffer 3) at
    // word `start`, a shift of 4 * start bytes; 4 * (end - start) bytes.
    let p = |i: u64| VarData::Param(coral_plan_ir::ids::ParamIx(i));
    let update = || {
        // start < end: end - start - 1 >= 0.
        let words = AffineData {
            linear: lin(-1, vec![(1, p(2)), (-1, p(1))]),
            words: vec![],
        };
        let states = AssertData::AllHold {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            conclusion: words,
        };
        let mut k = block_copy(5, 3, 1, Some(0), vec![states]);
        k.inputs = vec![];
        k.outputs = vec![];
        k.events[0].reads = vec![run(5, false, false)];
        k.events[0].writes = vec![run(3, true, true)];
        k.events[0].launches[0].args = vec![
            ptr(5, aff(0)),
            ptr(
                3,
                AffineData {
                    linear: lin(0, vec![(4, p(1))]),
                    words: vec![],
                },
            ),
            count(AffineData {
                linear: lin(0, vec![(4, p(2)), (-4, p(1))]),
                words: vec![],
            }),
        ];
        k
    };
    assert_eq!(check_copy_form(&update()), Ok(()));
    assert_eq!(check(update()), Ok(()));
    // The same copy stating no fact that its count, end - start, is not negative; or stating end -
    // start + 1 >= 0, which allows -1.
    let mut k = update();
    k.events[0].int_post = a_fact();
    assert_eq!(check(k), refused_in_plan(copy_length()));
    let mut k = update();
    if let AssertData::AllHold { conclusion, .. } = &mut k.events[0].int_post[0] {
        conclusion.linear.constant = 1;
    }
    assert_eq!(check(k), refused_in_plan(copy_length()));
    // The destination pointer at the table's start, not at the run's.
    let mut k = update();
    k.events[0].launches[0].args[1] = ptr(3, aff(0));
    assert_eq!(check(k), refused(copy_args()));
    // A shift that names a coordinate: each word moves by another distance.
    let mut k = update();
    let w = &mut k.events[0].writes[0];
    for c in w.cells.iter_mut().chain(w.write_units.iter_mut()) {
        c.offset.linear.terms[1] = (4, VarData::Dim(0));
    }
    assert_eq!(check(k), refused(copy_shift()));
    // The write's cells moved by the shift, its write units not.
    let mut k = update();
    k.events[0].writes[0].write_units[0]
        .offset
        .linear
        .terms
        .pop();
    assert_eq!(check(k), refused(copy_moves()));
}

#[test]
fn a_fact_only_on_an_upload() {
    // An int_post on a copy between two GPUs.
    let mut k = a_copy();
    k.events[0].int_post = a_fact();
    assert_eq!(check(k), refused_in_plan(copy_new_fact()));
    // An int_post on a readback: a host peer, but the copy writes host buffer 5 only.
    assert_eq!(
        check(block_copy(3, 5, 1, Some(0), a_fact())),
        refused_in_plan(copy_new_fact())
    );
    // The same readback with no fact passes.
    assert_eq!(check(block_copy(3, 5, 1, Some(0), vec![])), Ok(()));
}

/// Word `at` of buffer `b`.
fn fixed(b: u64, at: LinearData) -> WordData {
    WordData {
        buffer: BufferIx(b),
        index: at,
        kind: WordKindData::I32,
    }
}

/// Without a coordinate or a guard: the sum of `words` is at least 0.
fn flat(words: Vec<(i64, WordData)>) -> AssertData {
    AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineData {
            linear: lin(0, vec![]),
            words,
        },
    }
}

/// **A copy to the host says of a word that it arrives, and only where a fact before the copy says
/// that it is there.** GPU 1 brings buffer 3 to buffer 5 on the host; word 7 is a count.
#[test]
fn a_copy_to_the_host_says_of_a_known_word_that_it_arrives() {
    let at = |n| lin(n, vec![]);
    let there = |b, n| flat(vec![(1, fixed(b, at(n)))]);
    let arrive = |x: WordData, y: WordData| {
        vec![
            flat(vec![(1, x.clone()), (-1, y.clone())]),
            flat(vec![(1, y), (-1, x)]),
        ]
    };
    let same = |n| arrive(fixed(5, at(n)), fixed(3, at(n)));
    let back = |before: Vec<AssertData>, after| {
        let mut k = block_copy(3, 5, 1, Some(0), after);
        k.events[0].int_pre = before;
        check(k)
    };
    assert_eq!(back(vec![there(3, 7)], same(7)), Ok(()));
    assert_eq!(
        back(vec![there(3, 6), there(3, 7)], [same(7), same(6)].concat()),
        Ok(()),
        "two counts"
    );
    let no = || refused_in_plan(copy_new_fact());
    assert_eq!(
        back(vec![], same(7)),
        no(),
        "nobody says that the word is there"
    );
    assert_eq!(
        back(vec![there(3, 6)], same(7)),
        no(),
        "another word is there"
    );
    assert_eq!(
        back(vec![there(5, 7)], same(7)),
        no(),
        "the host's word is there"
    );
    assert_eq!(
        back(vec![there(3, 512)], same(512)),
        no(),
        "a word behind the 2,048 bytes that move"
    );
    assert_eq!(
        back(vec![there(3, 511)], same(511)),
        Ok(()),
        "the last of them"
    );
    assert_eq!(
        back(vec![there(3, 7)], arrive(fixed(5, at(8)), fixed(3, at(7)))),
        no(),
        "another place at the host"
    );
    assert_eq!(
        back(vec![there(3, 7)], arrive(fixed(4, at(7)), fixed(3, at(7)))),
        no(),
        "a buffer that it writes not"
    );
    let moved = || lin(7, vec![(1, VarData::Param(coral_plan_ir::ids::ParamIx(0)))]);
    let known = flat(vec![(1, fixed(3, moved()))]);
    assert_eq!(
        back(vec![known], arrive(fixed(5, moved()), fixed(3, moved()))),
        no(),
        "a place that a parameter moves"
    );
    // All the words of the block: of one that nobody wrote it would be false.
    assert_eq!(back(vec![there(3, 7)], pairs(5, 3, 16)), no());
    // At another distance one place is not the moved word.
    let mut far = block_copy_at(3, 0, 5, 64, (1, Some(0)), same(7));
    far.events[0].int_pre = vec![there(3, 7)];
    assert_eq!(check(far), no());
    let mut across = block_copy(0, 6, 1, Some(2), arrive(fixed(6, at(7)), fixed(0, at(7))));
    across.events[0].int_pre = vec![there(0, 7)];
    assert_eq!(check(across), no(), "a copy between two GPUs");
}
