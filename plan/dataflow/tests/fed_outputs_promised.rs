//! `check_fed_outputs_promised` on a made-up plan of one unit that computes the fed token, promises
//! it and stores it once: accepted, and each of its four refusals with the whole value. The same
//! check on a model's plans: tests/plans, `feed/told.rs`.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as the check returns them"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_graph_ir::list;
use coral_plan_ir::plugin::codec::{CodecSpec, Finite, NumberFormat};
use coral_graph_ir::plugin::list::Named;
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::fed_outputs_promised::{
    check_fed_outputs_promised, CAUSE_FED_COPIED, CAUSE_FED_NOBODY, CAUSE_FED_TWICE,
    CAUSE_FED_UNPROMISED,
};
use coral_spec::model::value::WordKindData;

/// A 32-bit unsigned word.
struct Word;

impl Named for Word {
    fn id_exec() -> &'static str {
        "t/u32"
    }
}

impl CodecSpec for Word {
    fn meaning_exec() -> [u8; 32] {
        [4; 32]
    }
    fn format_exec(_w: &[u64]) -> NumberFormat {
        NumberFormat::Word(WordKindData::U32)
    }
    fn cells_exec(_w: &[u64]) -> Vec<u64> {
        vec![4]
    }
    fn loaded_exec(w: &[u64]) -> Vec<u64> {
        w.to_vec()
    }
    fn loaded_scales(_w: &[u64], _bytes: &[u8]) -> Option<Vec<u8>> {
        None
    }
    fn check(w: &[u64]) -> bool {
        w.is_empty()
    }
    fn all_finite(_w: &[u64], _bytes: &[u8]) -> Finite {
        Finite::Yes
    }
}

/// The node of the fed token, and how many items the unit has.
const FED: u64 = 7;
const ITEMS: i64 = 3;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn plain(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

fn node(base: u64) -> NodeIdData {
    NodeIdData {
        base: NodeIx(base),
        sub: 0,
    }
}

/// One word an item, in buffer 0, of what the unit computes.
fn output() -> OutputData {
    let cell = || CellData {
        buffer: BufferIx(0),
        offset: plain(lin(0, vec![(4, VarData::Dim(0))])),
        width: 4,
    };
    let bounds = [ITEMS, 1, 1].map(|n| lin(n, vec![])).to_vec();
    let view = ViewData {
        rank: 3,
        bounds,
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    };
    OutputData {
        view,
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    }
}

/// The promise of that word, for every item: it is not negative.
fn promise() -> AssertData {
    let word = WordData {
        buffer: BufferIx(0),
        index: lin(0, vec![(1, VarData::Dim(0))]),
        kind: WordKindData::U32,
    };
    let conclusion = AffineData {
        linear: lin(0, vec![]),
        words: vec![(1, word)],
    };
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(ITEMS, vec![])],
        guards: vec![],
        conclusion,
    }
}

fn target(base: u64) -> TargetData {
    let zero = || plain(lin(0, vec![]));
    TargetData {
        node: node(base),
        group: zero(),
        index: zero(),
        element: zero(),
        pin: None,
    }
}

/// The plan, after `change` to its contract and to the outputs that its unit names.
fn checked(
    fed: u64,
    change: impl FnOnce(&mut ContractData, &mut Vec<TargetData>),
) -> Result<(), Refusal> {
    let zero = || plain(lin(0, vec![]));
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![promise()],
    };
    let mut contract = ContractData {
        events: vec![event],
        items: plain(lin(ITEMS, vec![])),
        inputs: vec![],
        body: vec![BodyNodeData {
            op: 0,
            args: vec![],
            len: plain(lin(1, vec![])),
        }],
        outputs: vec![output()],
    };
    let mut outputs = vec![target(FED)];
    change(&mut contract, &mut outputs);
    let binding = BindingData {
        body_nodes: vec![node(FED)],
        item_group: zero(),
        item_index: zero(),
        inputs: vec![],
        outputs,
    };
    let unit = UnitData {
        contract: ContractIx(0),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let plan = PlanData {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![],
            buffers: vec![],
        },
        captured: None,
        hints: vec![],
    };
    let codecs = vec![RegisteredSpec {
        id: "t/u32".into(),
        attributes: vec![],
    }];
    let d = DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs,
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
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
        contracts: vec![contract],
        plans: vec![plan],
    };
    check_fed_outputs_promised::<(), list![Word]>(&d, &[node(fed)], &mut 0)
}

/// The refusal of output 0 of the one unit.
fn refused(cause: &'static str) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: Some(UnitIx(0)),
        contract: None,
        buffer: None,
        port: Some(0),
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values: vec![],
    })
}

#[test]
fn a_fed_word_is_computed_promised_and_stored_once() {
    assert_eq!(checked(FED, |_, _| ()), Ok(()));
    assert_eq!(
        checked(FED, |k, _| k.outputs[0].source = OperandData::Input(0)),
        refused(CAUSE_FED_COPIED)
    );
    let carried = |k: &mut ContractData, _: &mut Vec<TargetData>| {
        k.outputs[0].source = OperandData::Carry {
            init: 0,
            body: 0,
            cont: plain(lin(0, vec![])),
        };
    };
    assert_eq!(
        checked(FED, carried),
        refused(CAUSE_FED_COPIED),
        "what the item before computed"
    );
    assert_eq!(
        checked(FED, |k, _| k.events[0].int_post.clear()),
        refused(CAUSE_FED_UNPROMISED)
    );
    let twice = |k: &mut ContractData, outputs: &mut Vec<TargetData>| {
        k.outputs.push(output());
        outputs.push(target(FED));
    };
    assert_eq!(checked(FED, twice), refused(CAUSE_FED_TWICE));
    assert_eq!(checked(FED + 1, |_, _| ()), refused(CAUSE_FED_NOBODY));
}

/// A promise of another word, of fewer items, or of another kind of word is no promise of this one.
#[test]
fn a_promise_of_another_word_is_none() {
    let with = |change: fn(&mut i64, &mut WordData)| {
        checked(FED, move |k, _| {
            if let AssertData::AllHold {
                bounds, conclusion, ..
            } = &mut k.events[0].int_post[0]
            {
                change(&mut bounds[0].constant, &mut conclusion.words[0].1);
            }
        })
    };
    assert_eq!(with(|_, _| ()), Ok(()));
    assert_eq!(with(|items, _| *items -= 1), refused(CAUSE_FED_UNPROMISED));
    assert_eq!(
        with(|_, w| w.buffer = BufferIx(1)),
        refused(CAUSE_FED_UNPROMISED)
    );
    assert_eq!(
        with(|_, w| w.index.constant = 1),
        refused(CAUSE_FED_UNPROMISED)
    );
    assert_eq!(
        with(|_, w| w.kind = WordKindData::I32),
        refused(CAUSE_FED_UNPROMISED)
    );
}

/// An output with as many items as parameter 0 says: its promise is for the number that the launch
/// keeps the parameter to, and for no other.
#[test]
fn a_live_count_is_kept_by_the_launch() {
    let with = |change: fn(&mut LinearData, &mut Vec<AssertData>)| {
        checked(FED, move |k, _| {
            let mut kept = lin(ITEMS, vec![(-1, VarData::Param(ParamIx(0)))]);
            k.outputs[0].view.bounds[0] = lin(0, vec![(1, VarData::Param(ParamIx(0)))]);
            let mut others = vec![];
            change(&mut kept, &mut others);
            let fact = AssertData::AllHold {
                rank: 0,
                bounds: vec![],
                guards: vec![],
                conclusion: plain(kept),
            };
            k.events[0].int_pre = others.into_iter().chain([fact]).collect();
        })
    };
    assert_eq!(with(|_, _| ()), Ok(()));
    assert_eq!(with(|_, others| others.push(promise())), Ok(()));
    assert_eq!(
        with(|kept, _| kept.constant += 1),
        refused(CAUSE_FED_UNPROMISED)
    );
    assert_eq!(
        with(|kept, _| kept.terms[0].1 = VarData::Param(ParamIx(1))),
        refused(CAUSE_FED_UNPROMISED)
    );
    assert_eq!(
        with(|kept, _| kept.terms[0].0 = 1),
        refused(CAUSE_FED_UNPROMISED)
    );
    let unasked = |k: &mut ContractData, _: &mut Vec<TargetData>| {
        k.outputs[0].view.bounds[0] = lin(0, vec![(1, VarData::Param(ParamIx(0)))]);
    };
    assert_eq!(checked(FED, unasked), refused(CAUSE_FED_UNPROMISED));
}
