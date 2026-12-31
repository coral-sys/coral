//! Tests of a session's checks on a checkpoint of two tensors with one-byte elements, `q` and `k`.
//! Correct files and a correct plan pass, with each tensor's bytes for its own buffer. Another
//! file, a missing weight, and an entry fact that is not its weight are each refused by name.
use coral_plan_ir::each_part::Sequential;
use super::weight_limits::{check_weight_limits, limited_weights};
use super::{check_startup, fills, LimitCause, LimitedInput, LoadIntsCause, OpenFault};
use coral_runtime_runner::loader::entry::EntryFactRefusal;
use coral_runtime_runner::loader::{WeightSourceFault, WeightTensorRefusal, CheckpointWeightsRefusal};
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_graph_ir::data::{
    GraphData, PaddingSpecData, InputData, NodeData, NodeIdData, OpKindData, PickData,
    RegisteredSpec,
};
use coral_plan_ir::data::{
    AffineData, AllocData, AssertData, BindingData, BufferData, CellData, ContractData,
    DeploymentData, DeviceData, DeviceKindData, EventData, FrameData, LaunchData, LinearData,
    PlanData, PolicyData, TargetData, UnitData, VarData, ViewData, WordData,
};
use coral_spec::model::value::WordKindData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx};
use coral_graph_ir::list;
use coral_plan_ir::model::{WeightScalesData, CheckpointTensorData};
use coral_plan_ir::plugin::codec::{CodecList, CodecSpec, Finite, NumberFormat, Within};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpList, OpSpec, PortBound};
use coral_spec::model::graph::OpKind;
use vstd::prelude::Ghost;
use toy_files::{file, model, Codecs, Letters};

#[path = "../../../../runner/src/loader/toy_files.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "the loader is to be a crate of its own, whose test modules no other crate can use"
)]
mod toy_files;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn term(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: linear(constant, terms),
        words: vec![],
    }
}

/// A fact that buffer `buffer` stores the two bytes of weight `node`.
fn fact(buffer: u64, node: u64) -> AssertData {
    let element = || term(0, vec![(1, VarData::Dim(2))]);
    let view = ViewData {
        rank: 3,
        bounds: vec![linear(1, vec![]), linear(1, vec![]), linear(2, vec![])],
        guards: vec![],
        cells: vec![CellData {
            buffer: BufferIx(buffer),
            offset: element(),
            width: 1,
        }],
        write_units: vec![],
        codec: 0,
        lane: linear(0, vec![]),
    };
    let node = NodeIdData {
        base: NodeIx(node),
        sub: 0,
    };
    AssertData::Stores {
        view,
        target: TargetData {
            node,
            group: term(-1, vec![]),
            index: term(0, vec![]),
            element: element(),
            pin: None,
        },
    }
}

/// Eleven buffers. Buffers 0 to 9 are one tile of two bytes each, except buffer 4, which has the
/// tiles of buffers 5 and 6. Buffer 10 has no tile.
fn frame() -> FrameData {
    let tiles = (0..10).map(|_| linear(2, vec![])).collect();
    let buffer = |i| {
        if i == 4 {
            BufferData {
                alloc: 0,
                first: 5,
                count: 2,
            }
        } else {
            BufferData {
                alloc: 0,
                first: i,
                count: 1,
            }
        }
    };
    FrameData {
        params: vec![],
        allocs: vec![AllocData { device: 0, tiles }],
        buffers: (0..10)
            .map(buffer)
            .chain([BufferData {
                alloc: 0,
                first: 5,
                count: 0,
            }])
            .collect(),
    }
}

/// A deployment whose plan 1 is the load plan, with these entry facts. Plan 0 has none.
fn deployment(entry: Vec<AssertData>) -> DeploymentData {
    let plan = |entry| PlanData {
        units: vec![],
        streams: 1,
        entry,
        exit: vec![],
        exit_srcs: vec![],
        frame: frame(),
        captured: None,
        hints: vec![],
    };
    let codecs = vec![RegisteredSpec {
        id: "toy/byte".to_string(),
        attributes: vec![],
    }];
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs,
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![DeviceData {
            node: 0,
            kind: DeviceKindData::Host,
            ordinal: 0,
        }],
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
        contracts: vec![],
        plans: vec![plan(vec![]), plan(entry)],
    }
}

/// The checkpoint: `q` is 1, 2 and `k` is 3, 4.
fn checkpoint() -> (CheckpointFile<Letters>, [u8; 32]) {
    file(&[(b'q', &[1, 2]), (b'k', &[3, 4])])
}

/// The buffers and their bytes. Node 0 of the model is `k` and node 1 is `q`, unless `rows` says
/// otherwise.
fn opened(
    rows: &[(&str, u64, &str)],
    entry: Vec<AssertData>,
    load: usize,
    pin: Option<[u8; 32]>,
) -> Result<Vec<(u64, Vec<u8>)>, OpenFault> {
    let (f, own) = checkpoint();
    let files = [f];
    let pins = [pin.unwrap_or(own)];
    let o = check_startup::<Letters, Codecs, _>(
        &model(rows),
        &deployment(entry),
        load,
        &files,
        &pins,
        &Sequential,
    )?;
    assert!(
        o.host_bytes(&files, &[[0; 32]]).is_none() || o.images() == 0,
        "a file that has not its digest"
    );
    let bytes = o
        .host_bytes(&files, &pins)
        .expect("the places are in the files");
    assert_eq!(o.buffers(), bytes.iter().map(|x| x.0).collect::<Vec<_>>());
    Ok(bytes
        .into_iter()
        .map(|(b, x)| (b, x.pinned().bytes().to_vec()))
        .collect())
}

const ROWS: [(&str, u64, &str); 2] = [("k", 2, "toy/byte"), ("q", 2, "toy/byte")];

#[test]
fn each_buffer_gets_the_bytes_of_the_weight_its_fact_names() {
    let both = || vec![fact(5, 1), fact(9, 0)];
    assert_eq!(
        opened(&ROWS, both(), 1, None),
        Ok(vec![(5, vec![1, 2]), (9, vec![3, 4])])
    );
    // With the model's rows exchanged, the same two facts name the other tensors.
    let swapped = [ROWS[1], ROWS[0]];
    assert_eq!(
        opened(&swapped, both(), 1, None),
        Ok(vec![(5, vec![3, 4]), (9, vec![1, 2])])
    );
}

#[test]
fn a_checkpoint_that_is_not_the_named_one_is_refused() {
    let (_, other) = file(&[(b'q', &[1, 2]), (b'k', &[3, 5])]);
    assert_eq!(
        opened(&ROWS, vec![fact(5, 1)], 1, Some(other)),
        Err(OpenFault::Weights(CheckpointWeightsRefusal::File(0)))
    );
    let missing = [ROWS[0], ("v", 2, "toy/byte")];
    let cause = CheckpointWeightsRefusal::Source(
        1,
        0,
        WeightSourceFault::Tensor(WeightTensorRefusal::Missing),
    );
    assert_eq!(
        opened(&missing, vec![fact(5, 0)], 1, None),
        Err(OpenFault::Weights(cause))
    );
}

#[test]
fn an_entry_fact_that_is_not_its_weight_is_refused_at_its_number() {
    let late = || {
        let mut x = fact(5, 1);
        if let AssertData::Stores { view, .. } = &mut x {
            view.cells[0].offset.linear.constant = 1;
        }
        x
    };
    assert_eq!(
        opened(&ROWS, vec![fact(9, 0), late()], 1, None),
        Err(OpenFault::Entry(1, EntryFactRefusal::View))
    );
    assert_eq!(
        opened(&ROWS, vec![fact(5, 7)], 1, None),
        Err(OpenFault::Entry(0, EntryFactRefusal::NoSource))
    );
}

/// `PinnedTensor` says nothing about the model: any tensor of a pinned file is one and gets a name
/// (`HostAddresses::weight` accepts nothing else). The startup check is what refuses a plan that
/// uses a wrong one.
#[test]
fn a_tensor_no_row_names_is_pinned_and_its_plan_is_refused() {
    let (f, pin) = checkpoint();
    assert_eq!(
        f.pinned(0, &pin).expect("a tensor").bytes().to_vec(),
        [3, 4]
    );
    // The model has only `q`, as its row 0 and the file's tensor 1. The plan states a second
    // weight, for buffer 9.
    let plan = vec![fact(5, 0), fact(9, 1)];
    assert_eq!(
        opened(&ROWS[1..], plan, 1, None),
        Err(OpenFault::Entry(1, EntryFactRefusal::NoSource))
    );
}

#[test]
fn two_weights_for_the_same_bytes_are_refused() {
    // One buffer twice; then two buffers, one of which contains the tile of the other.
    assert_eq!(
        opened(&ROWS, vec![fact(9, 1), fact(5, 0), fact(5, 1)], 1, None),
        Err(OpenFault::Shared(1, 2))
    );
    assert_eq!(
        opened(&ROWS, vec![fact(5, 0), fact(4, 1)], 1, None),
        Err(OpenFault::Shared(0, 1))
    );
    assert!(opened(&ROWS, vec![fact(7, 0), fact(4, 1)], 1, None).is_ok());
}

/// Two weights without elements share no byte in buffer 10, which has no tile. They are refused,
/// since a session gives each buffer its bytes only once.
#[test]
fn two_weights_without_an_element_for_one_buffer_are_refused() {
    let empty = |node| {
        let mut x = fact(10, node);
        if let AssertData::Stores { view, .. } = &mut x {
            view.bounds[2] = linear(0, vec![]);
        }
        x
    };
    let (f, pin) = file(&[(b'q', &[]), (b'k', &[])]);
    let (files, pins) = ([f], [pin]);
    let rows = [("k", 0, "toy/byte"), ("q", 0, "toy/byte")];
    let open = |entry| {
        check_startup::<Letters, Codecs, _>(
            &model(&rows),
            &deployment(entry),
            1,
            &files,
            &pins,
            &Sequential,
        )
        .map(|o| o.buffers())
    };
    assert_eq!(
        open(vec![empty(0)]),
        Ok(vec![10]),
        "one such weight is served"
    );
    assert_eq!(open(vec![empty(0), empty(1)]), Err(OpenFault::Shared(0, 1)));
}

#[test]
fn a_load_plan_the_deployment_lacks_is_refused() {
    assert_eq!(opened(&ROWS, vec![], 2, None), Err(OpenFault::NoLoadPlan));
    // Plan 0 exists and states nothing, so no buffer gets bytes.
    assert_eq!(opened(&ROWS, vec![], 0, None), Ok(vec![]));
}

/// The check of a deployment with a device that has buffer 9. The entry of plan 0 states that
/// buffer 9 stores weight 1, and `exit` is the exit of the load plan.
fn loaded(exit: Vec<AssertData>) -> Result<(), OpenFault> {
    read_from(fact(9, 1), exit)
}

/// The same, with `read` as the entry fact of plan 0.
fn read_from(read: AssertData, exit: Vec<AssertData>) -> Result<(), OpenFault> {
    let mut d = deployment(vec![fact(5, 1)]);
    d.devices.push(DeviceData {
        node: 0,
        kind: DeviceKindData::Device {
            backend: "toy".to_string(),
        },
        ordinal: 0,
    });
    for p in &mut d.plans {
        p.frame.allocs.push(AllocData {
            device: 1,
            tiles: vec![linear(2, vec![])],
        });
        p.frame.buffers[9] = BufferData {
            alloc: 1,
            first: 0,
            count: 1,
        };
    }
    d.plans[0].entry = vec![read];
    d.plans[1].exit = exit;
    let (f, own) = checkpoint();
    check_startup::<Letters, Codecs, _>(&model(&ROWS), &d, 1, &[f], &[own], &Sequential).map(|_| ())
}

#[test]
fn a_weight_that_the_load_plan_does_not_state_is_refused_at_the_fact_that_reads_it() {
    assert_eq!(loaded(vec![fact(9, 1)]), Ok(()));
    let refused = Err(OpenFault::NotLoaded { plan: 0, fact: 0 });
    assert_eq!(loaded(vec![]), refused);
    // Another weight in the same cells; and the same weight, one element short.
    assert_eq!(loaded(vec![fact(9, 0)]), refused);
    let mut short = fact(9, 1);
    if let AssertData::Stores { view, .. } = &mut short {
        view.bounds[2].constant = 1;
    }
    assert_eq!(loaded(vec![short]), refused);
}

#[test]
fn a_weight_read_from_host_memory_outside_the_load_plan_is_refused() {
    let refused = Err(OpenFault::LastsOnHost { plan: 0, fact: 0 });
    // All cells on the host, whether the load plan states the value or not; and one of two cells
    // there.
    assert_eq!(read_from(fact(5, 1), vec![fact(5, 1)]), refused);
    assert_eq!(read_from(fact(5, 1), vec![]), refused);
    let two = |a: u64, b: u64| {
        let mut f = fact(a, 1);
        if let (AssertData::Stores { view, .. }, AssertData::Stores { view: other, .. }) =
            (&mut f, fact(b, 1))
        {
            view.cells.extend(other.cells);
        }
        f
    };
    assert_eq!(read_from(two(9, 5), vec![two(9, 5)]), refused);
    assert_eq!(read_from(two(5, 9), vec![two(5, 9)]), refused);
    assert_eq!(read_from(two(9, 9), vec![two(9, 9)]), Ok(()));
    // The load plan itself reads its files there.
    assert_eq!(
        opened(&ROWS, vec![fact(5, 1)], 1, None),
        Ok(vec![(5, vec![1, 2])])
    );
}

/// Whether a value with dimensions `shape` fills leaf 1, which has `len` elements.
fn filled(len: u64, shape: &[u64]) -> bool {
    let mut d = deployment(vec![]);
    d.reference_graph.lens = vec![7, len];
    fills(&d, NodeIx(1), shape)
}

#[test]
fn a_value_fills_its_leaf_or_is_refused() {
    // One word per row, as for Llama's token ID; then a row of 2 by 3 words.
    assert!(filled(1, &[]));
    assert!(filled(6, &[2, 3]));
    // A value one word too long, one a word too short, and one with more elements than a machine
    // word counts.
    assert!(!filled(1, &[2]));
    assert!(!filled(6, &[5]));
    assert!(!filled(0, &[1 << 32, 1 << 32]));
    // A leaf that the graph does not have.
    assert!(!fills(&deployment(vec![]), NodeIx(1 << 40), &[]));
}

/// The first `words` words of buffer `buffer`, as one block.
fn block(buffer: u64, words: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(buffer),
        offset: term(0, vec![(4, VarData::Dim(0))]),
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![linear(words, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: linear(0, vec![]),
    }
}

/// A copy of two words from buffer `from` to buffer `to`, by a launch with this peer, which states
/// `facts` about the result.
fn copy(from: u64, to: u64, peer: Option<u64>, facts: Vec<AssertData>) -> ContractData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    };
    ContractData {
        events: vec![EventData {
            launches: vec![launch],
            preds: vec![],
            reads: vec![block(from, 2)],
            writes: vec![block(to, 2)],
            int_pre: vec![],
            int_post: facts,
        }],
        items: term(0, vec![]),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// For both words: the word of buffer `x` minus that of buffer `y` is at least 0.
fn least(x: u64, y: u64) -> AssertData {
    let word = |b| WordData {
        buffer: BufferIx(b),
        index: linear(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    let conclusion = AffineData {
        linear: linear(0, vec![]),
        words: vec![(1, word(x)), (-1, word(y))],
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(2, vec![])],
        guards: vec![],
        conclusion,
    }
}

/// A host unit that copies buffer `from` into the slot `to`, and states that their words are equal.
fn fill(from: u64, to: u64) -> ContractData {
    copy(from, to, None, vec![least(to, from), least(from, to)])
}

/// For both words `w` of buffer `buffer`: `constant + times * w` is at least 0.
fn words(buffer: u64, times: i64, constant: i64) -> AssertData {
    let word = WordData {
        buffer: BufferIx(buffer),
        index: linear(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::I32,
    };
    let conclusion = AffineData {
        linear: linear(constant, vec![]),
        words: vec![(times, word)],
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(2, vec![])],
        guards: vec![],
        conclusion,
    }
}

/// The check of a load plan whose entry has weight 1 in buffer 5, with one unit for each of these
/// contracts. Buffers 1 and 7 to 9 are two words long, as the copies are, and buffer 6 is 6 bytes
/// long. Buffer 2 has the same bytes as buffer 8, and buffer 3 the same as the weight's file and
/// buffer 6.
fn load_of(contracts: Vec<ContractData>) -> Result<(), OpenFault> {
    let mut d = deployment(vec![fact(5, 1)]);
    let unit = |c| UnitData {
        contract: ContractIx(c),
        binding: BindingData {
            body_nodes: vec![],
            item_group: term(0, vec![]),
            item_index: term(0, vec![]),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    d.plans[1].units = (0..contracts.len() as u64).map(unit).collect();
    let f = &mut d.plans[1].frame;
    for (tile, bytes) in [(1, 8), (6, 6), (7, 8), (8, 8), (9, 8)] {
        f.allocs[0].tiles[tile] = linear(bytes, vec![]);
    }
    f.buffers[2] = BufferData {
        alloc: 0,
        first: 8,
        count: 1,
    };
    f.buffers[3] = BufferData {
        alloc: 0,
        first: 5,
        count: 2,
    };
    d.contracts = contracts;
    let (f, own) = checkpoint();
    check_startup::<Letters, Codecs, _>(&model(&ROWS), &d, 1, &[f], &[own], &Sequential).map(|_| ())
}

/// The zeros of the table are copied from buffer 7 through the slot, buffer 8, to buffer 9. The
/// weight is in buffer 5.
#[test]
fn a_fact_of_a_copied_zero_block_opens_and_a_false_one_is_refused() {
    let refused = |cause| Err(OpenFault::LoadInts { unit: 1, cause });
    let load = |facts| load_of(vec![fill(7, 8), copy(8, 9, Some(0), facts)]);
    assert_eq!(load(vec![]), Ok(()));
    // Every word is at least 0 and at most 0, and so are the words of the slot.
    assert_eq!(
        load(vec![words(9, 1, 0), words(9, -1, 0), words(8, 1, 0)]),
        Ok(())
    );
    // The second fact is false for zeros: it says that every word is at least 1.
    assert_eq!(
        load(vec![words(9, 1, 0), words(9, 1, -1)]),
        refused(LoadIntsCause::Fact)
    );
    // A fact about a buffer that the copy does not write: zeros do not decide it.
    assert_eq!(load(vec![words(1, 1, 0)]), refused(LoadIntsCause::Fact));
    // A fact about a weight's elements, not integers: the search for the slot's writers cannot list
    // what it reads.
    assert_eq!(load(vec![fact(9, 1)]), refused(LoadIntsCause::Fill));
}

#[test]
fn a_fact_of_a_copied_weight_is_refused_and_a_copy_without_one_is_not() {
    // The weight's file has the first two bytes of buffer 3, whatever index the fill names.
    let load = |facts| load_of(vec![fill(3, 8), copy(8, 9, Some(0), facts)]);
    assert_eq!(load(vec![]), Ok(()));
    assert_eq!(
        load(vec![words(9, 1, 0)]),
        Err(OpenFault::LoadInts {
            unit: 1,
            cause: LoadIntsCause::Weight
        })
    );
}

#[test]
fn a_slot_that_two_units_write_is_refused_by_its_bytes() {
    let refused = Err(OpenFault::LoadInts {
        unit: 2,
        cause: LoadIntsCause::Fill,
    });
    let load = |second: ContractData| {
        load_of(vec![
            fill(7, 8),
            second,
            copy(8, 9, Some(0), vec![words(9, 1, 0)]),
        ])
    };
    assert_eq!(load(copy(5, 8, None, vec![])), refused);
    // Buffer 2 is another index for the same bytes.
    assert_eq!(load(fill(3, 2)), refused);
    // A write to another slot is allowed.
    assert_eq!(load(fill(7, 1)), Ok(()));
}

#[test]
fn a_copy_of_a_part_that_states_a_fact_is_refused() {
    let mut part = copy(8, 9, Some(0), vec![words(9, 1, 0)]);
    part.events[0].reads = vec![block(8, 1)];
    let refused = Err(OpenFault::LoadInts {
        unit: 1,
        cause: LoadIntsCause::Shape,
    });
    assert_eq!(load_of(vec![fill(7, 8), part]), refused);
    // A kernel's own fact belongs to its contract, which the kernel's test supports.
    assert_eq!(
        load_of(vec![copy(7, 9, None, vec![words(9, 1, -1)])]),
        Ok(())
    );
}

#[test]
fn a_fill_that_does_not_say_what_it_copies_is_refused() {
    let load = |by: ContractData| load_of(vec![by, copy(8, 9, Some(0), vec![words(9, 1, 0)])]);
    assert_eq!(load(fill(7, 8)), Ok(()));
    let refused = Err(OpenFault::LoadInts {
        unit: 1,
        cause: LoadIntsCause::Fill,
    });
    // It states nothing; half of the equality; and equality with a buffer other than the one it
    // reads.
    assert_eq!(load(copy(7, 8, None, vec![])), refused);
    assert_eq!(load(copy(7, 8, None, vec![least(8, 7)])), refused);
    assert_eq!(
        load(copy(7, 8, None, vec![least(8, 1), least(1, 8)])),
        refused
    );
    // The slot is its own source, under another index.
    assert_eq!(load(fill(2, 8)), refused);
    // It fills the slot from a block of 6 bytes, so the last two bytes of the slot are unknown.
    assert_eq!(load(fill(6, 8)), refused);
    // It fills only the first word.
    let mut part = fill(7, 8);
    part.events[0].writes = vec![block(8, 1)];
    assert_eq!(load(part), refused);
    // A copy that states no fact requires nothing of its fill.
    assert_eq!(
        load_of(vec![copy(7, 8, None, vec![]), copy(8, 9, Some(0), vec![])]),
        Ok(())
    );
}

/// An operator that accepts a weight of at most `2^EXP` at its input 0.
struct Small<const EXP: u32>;
impl<const EXP: u32> Named for Small<EXP> {
    fn id_exec() -> &'static str {
        ["toy/at-most-1", "toy/at-most-2", "toy/at-most-4"][EXP as usize]
    }
}
impl<const EXP: u32> OpSpec for Small<EXP> {
    fn ports_exec() -> (Vec<PortBound>, Option<PortBound>) {
        (
            vec![PortBound::AtMost {
                exp: EXP,
                case: "toy.edge",
            }],
            None,
        )
    }
    fn class_exec(_w: &[u64]) -> Option<OpClass> {
        Some(OpClass::Rounded)
    }

    fn meaning_exec() -> [u8; 32] {
        [0; 32]
    }
    fn out_len(_w: &[u64], lens: &[u64]) -> Option<u64> {
        lens.first().copied()
    }
    fn check(_w: &[u64]) -> Option<OpKind> {
        Some(OpKind::Continuous)
    }
}

/// An operator without an input.
struct Leaf;
impl Named for Leaf {
    fn id_exec() -> &'static str {
        "toy/weight"
    }
}
impl OpSpec for Leaf {
    fn ports_exec() -> (Vec<PortBound>, Option<PortBound>) {
        (vec![], None)
    }
    fn class_exec(_w: &[u64]) -> Option<OpClass> {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [0; 32]
    }
    fn out_len(_w: &[u64], _lens: &[u64]) -> Option<u64> {
        None
    }
    fn check(_w: &[u64]) -> Option<OpKind> {
        Some(OpKind::Weight)
    }
}

/// A test format with one byte per element, which can also tell how large an element is.
struct Byte;
impl Named for Byte {
    fn id_exec() -> &'static str {
        "toy/byte"
    }
}
impl CodecSpec for Byte {
    fn meaning_exec() -> [u8; 32] {
        [0; 32]
    }
    fn format_exec(_w: &[u64]) -> NumberFormat {
        unreachable!("startup does not ask")
    }
    fn cells_exec(_w: &[u64]) -> Vec<u64> {
        vec![1]
    }
    fn check(w: &[u64]) -> bool {
        w.is_empty()
    }
    fn loaded_exec(w: &[u64]) -> Vec<u64> {
        w.to_vec()
    }

    fn loaded_scales(_w: &[u64], _bytes: &[u8]) -> Option<Vec<u8>> {
        None
    }

    fn all_finite(_w: &[u64], _bytes: &[u8]) -> Finite {
        Finite::Yes
    }
    fn first_above(_w: &[u64], bytes: &[u8], exp: u32) -> Within {
        bytes
            .iter()
            .position(|b| u32::from(*b) > 1 << exp)
            .map_or(Within::Yes, Within::Above)
    }
}

/// The result of the limit check for a graph in which operators read weight 0, whose elements are 3
/// and 4. Node `2 + i` limits it to `2^exps[i]`.
fn limits(
    exps: &[u64],
    linked: fn(&DeploymentData) -> Result<(), LimitCause>,
) -> Result<(), LimitCause> {
    linked(&reading(exps))
}

/// The graph that `limits` checks.
fn reading(exps: &[u64]) -> DeploymentData {
    let mut d = deployment(vec![]);
    let row = |id: &str| RegisteredSpec {
        id: id.to_string(),
        attributes: vec![],
    };
    d.policy.ops = [
        "toy/weight",
        "toy/at-most-1",
        "toy/at-most-2",
        "toy/at-most-4",
    ]
    .into_iter()
    .map(row)
    .collect();
    d.reference_graph.kinds = vec![
        OpKindData::Weight,
        OpKindData::Continuous,
        OpKindData::Continuous,
        OpKindData::Continuous,
    ];
    let leaf = || NodeData {
        op: 0,
        inputs: vec![],
    };
    let source = || NodeIdData {
        base: NodeIx(0),
        sub: 0,
    };
    let reader = |exp: &u64| NodeData {
        op: 1 + exp,
        inputs: vec![InputData {
            source: source(),
            edge: 0,
            lo: 0,
            hi: Some(1),
            pick: PickData::Each,
        }],
    };
    d.reference_graph.nodes = [leaf(), leaf()]
        .into_iter()
        .chain(exps.iter().map(reader))
        .collect();
    d.reference_graph.lens = vec![2; d.reference_graph.nodes.len()];
    d
}

/// The operators of these graphs.
type Limited = list![Small<0>, Small<1>, Small<2>, Leaf];

/// The check with the operators `O` and the formats `C`.
fn limits_in<O: OpList, C: CodecList>(d: &DeploymentData) -> Result<(), LimitCause> {
    limits_of_row::<O, C>(d, None)
}

/// The same, if row 0 of the model names these scales when the limits are checked.
fn limits_of_row<O: OpList, C: CodecList>(
    d: &DeploymentData,
    scales: Option<WeightScalesData>,
) -> Result<(), LimitCause> {
    let (f, own) = checkpoint();
    let (mut m, files) = (model(&ROWS), [f]);
    let o = check_startup::<Letters, Codecs, _>(&m, d, 1, &files, &[own], &Sequential)
        .expect("the weights are the file's");
    m.weights[0].scales = scales;
    check_weight_limits::<Letters, O, C>(&m, d, &files, &o, Ghost::assume_new())
}

/// A limit on a weight stored as codes and scales is refused, since the codes alone do not decide
/// it.
#[test]
fn a_limit_on_a_weight_of_codes_and_scales_is_refused() {
    let scaled = |d: &DeploymentData| {
        let scales = WeightScalesData {
            tensors: vec![CheckpointTensorData {
                name: "q".to_string(),
                shape: vec![1, 1],
            }],
            dtype: "B".to_string(),
            block_rows: 128,
            block_cols: 128,
        };
        limits_of_row::<Limited, list![Byte]>(d, Some(scales))
    };
    assert_eq!(
        limits(&[2], scaled),
        Err(LimitCause::Scaled { weight_index: 0 })
    );
}

/// Two nodes that read one weight each have their own limit, in either order. A format that cannot
/// tell how large an element is causes a refusal.
#[test]
fn each_node_has_its_own_limit_on_a_weight_that_two_read() {
    let check = |exps: &[u64]| limits(exps, limits_in::<Limited, list![Byte]>);
    let above = |element, exp, base| {
        Err(LimitCause::Above {
            weight_index: 0,
            tensor: 0,
            element,
            exp,
            limited_input: LimitedInput {
                base,
                sub: 0,
                input: 0,
            },
        })
    };
    assert_eq!(check(&[2]), Ok(()));
    assert_eq!(check(&[2, 2]), Ok(()));
    assert_eq!(check(&[2, 1]), above(0, 1, 3));
    assert_eq!(check(&[1, 2]), above(0, 1, 2));
    assert_eq!(
        limits(&[2], limits_in::<Limited, Codecs>),
        Err(LimitCause::Unsupported {
            weight_index: 0,
            exp: 2
        })
    );
    // Node 2 also reads weight 1, about which its operator says nothing. An operator without that
    // input reads one fewer than it names.
    let unsaid = |d: &DeploymentData| {
        let mut d = d.clone();
        let other = NodeIdData {
            base: NodeIx(1),
            sub: 0,
        };
        d.reference_graph.nodes[2].inputs.push(InputData {
            source: other,
            edge: 0,
            lo: 0,
            hi: Some(1),
            pick: PickData::Each,
        });
        limited_weights::<Limited>(&model(&ROWS), &d).map(|_| ())
    };
    assert_eq!(
        unsaid(&reading(&[2])),
        Err(LimitCause::Unsaid {
            limited_input: LimitedInput {
                base: 2,
                sub: 0,
                input: 1
            }
        })
    );
    let none = |d: &DeploymentData| {
        let mut d = d.clone();
        d.reference_graph.nodes[2].inputs.clear();
        limited_weights::<Limited>(&model(&ROWS), &d).map(|_| ())
    };
    assert_eq!(
        none(&reading(&[2])),
        Err(LimitCause::NoInput {
            limited_input: LimitedInput {
                base: 2,
                sub: 0,
                input: 0
            }
        })
    );
    // An operator that is not linked has no known limit.
    assert_eq!(
        limits(&[2], limits_in::<list![Small<2>], list![Byte]>),
        Err(LimitCause::Tables)
    );
}
