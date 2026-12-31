//! A recurrent state, kept on the device from one step of a request to the next: it has to lie in
//! the request's buffer part.
//!
//! The smallest token model (`tiny::embed`) with one node more, a state that reads itself one step
//! back and the step's logits. Its operator has no meaning (`Stub`), so nothing is said of values,
//! only of what a plan may state. A plan whose record's entry says that the state before is stored,
//! in a place that names no request, is refused by `check_entry_kinds`, and by no other check, as
//! that one runs last: whether the plan writes the new state back or not.
use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_op_dense::copy::Lookup;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::sample::Sample;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_dataflow::entry_kinds::{CAUSE_NO_KIND, CAUSE_WEIGHT};
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_dataflow::kept_buffer_parts::CAUSE_BUFFER_PART_LOST;
use coral_graph_ir::{list, operators};
use coral_plan_ir::model::ModelData;
use coral_plan_verifier::model_wire::model_of;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
use coral_plan_dataflow::std_stores::StdPlugins;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::pieces::pieces;
use coral_test_plans::plain::Plain;
use coral_test_plans::read::checked;
use coral_test_plans::tiny::embed::model;
use coral_test_plans::tiny::plan::{build_rows, DEVICE, HOST};
use coral_spec::model::graph::OpKind;

/// Numbers in a state, and in a row of logits.
const LEN: i64 = 8;
const VOCAB: i64 = 4;
/// The bytes of one request's part of the state's buffer.
const PART: i64 = 256;
/// The frame's parameters: the rows, 1 when the request has a step before this one, else 0, and the
/// request's slot.
const ROWS: VarData = VarData::Param(ParamIx(0));
const BEFORE: VarData = VarData::Param(ParamIx(1));
const BUFFER_PART: VarData = VarData::Param(ParamIx(2));

/// An operator with a length and no meaning: the plan verifier reads its kind and its length only.
struct Stub;
impl Named for Stub {
    fn id_exec() -> &'static str {
        "test/stub"
    }
}
impl OpSpec for Stub {
    fn ports_exec() -> (Vec<PortBound>, Option<PortBound>) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    fn class_exec(_w: &[u64]) -> Option<OpClass> {
        Some(OpClass::Rounded)
    }

    fn meaning_exec() -> [u8; 32] {
        [7; 32]
    }
    fn out_len(w: &[u64], _lens: &[u64]) -> Option<u64> {
        w.first().copied()
    }
    fn check(w: &[u64]) -> Option<OpKind> {
        (w.len() == 1).then_some(OpKind::Continuous)
    }
}

operators! {
    type Ops = [Sample, ClientWord, Weight, Lookup, Stub, FeedToken];
    struct Held;
}
type Linked = StdPlugins<Ops, (), list![F32, I32, I64, U32], list![SampleOne<Ops, Held>]>;

/// Where a plan keeps the state.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Place {
    /// One request a record, the state at the start of the buffer.
    OneToken,
    /// One request a record, the state in the part of the buffer that the request's slot names, of
    /// this many parts.
    BufferPart(i64),
    /// Up to four requests a record, each with the state in the row of the buffer that is its row
    /// of the batch.
    ManyRequests,
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}
fn aff(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: lin(constant, terms),
        words: vec![],
    }
}
const fn dim(k: u64) -> VarData {
    VarData::Dim(k)
}
/// `len` numbers of 4 bytes at `at`, for each row and each of `members` steps.
fn numbers(
    rows: LinearData,
    members: LinearData,
    len: i64,
    buffer: BufferIx,
    at: AffineData,
) -> ViewData {
    let cell = || CellData {
        buffer,
        offset: at.clone(),
        width: 4,
    };
    let bounds = vec![rows, members, lin(len, vec![])];
    ViewData {
        rank: 3,
        bounds,
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}
fn reading(v: &ViewData) -> ViewData {
    let mut v = v.clone();
    v.write_units = vec![];
    v
}
/// Node `n` of the row's own step (`-2`) or of the step before (`-3`).
fn named(n: usize, step: i64) -> TargetData {
    let node = NodeIdData {
        base: NodeIx(n as u64),
        sub: 0,
    };
    TargetData {
        node,
        group: aff(step, vec![]),
        index: aff(0, vec![(1, dim(0))]),
        element: aff(0, vec![(1, dim(2))]),
        pin: None,
    }
}

/// Adds the state to `g` as its last node, and its operator's row to `ops`.
fn with_state(g: &mut GraphData, ops: &mut Vec<RegisteredSpec>) {
    let (logits, state) = (g.nodes.len() - 2, g.nodes.len());
    let input = |n: usize, back| {
        let source = NodeIdData {
            base: NodeIx(n as u64),
            sub: 0,
        };
        InputData {
            source,
            edge: 0,
            lo: back,
            hi: Some(back + 1),
            pick: PickData::Each,
        }
    };
    g.nodes.push(NodeData {
        op: ops.len() as u64,
        inputs: vec![input(state, 1), input(logits, 0)],
    });
    ops.push(RegisteredSpec {
        id: Stub::id_exec().to_string(),
        attributes: vec![LEN as u64],
    });
    g.kinds.push(OpKindData::Continuous);
    g.lens.push(LEN as u64);
    // A step computes its state whether it picks a token or not.
    let sample = logits as u64 + 1;
    g.stages[0].nodes.push(state as u64);
    let weight = |n: u64| matches!(g.kinds[g.nodes[n as usize].op as usize], OpKindData::Weight);
    g.stages[1].nodes = (0..=state as u64)
        .filter(|n| *n != sample && !weight(*n))
        .collect();
}

/// The verdict on the plan that keeps the state at `place`, and the index of its entry fact. With
/// `kept` it writes the new state where it read the old one; else into another buffer, and the next
/// record finds the old one.
fn verdict(place: Place, kept: bool) -> (CheckVerdict, i64) {
    let class = if place == Place::ManyRequests { 4 } else { 1 };
    let mut m = model_of(model(VOCAB as u64).expect("a model").data);
    let mut d = build_rows(model(VOCAB as u64).expect("a model"), class as u64)
        .expect("plans")
        .data;
    let state = m.graph.nodes.len();
    with_state(&mut m.graph, &mut m.ops);
    with_state(&mut d.reference_graph, &mut d.policy.ops);
    d.cert.push(RewriteData::Identity);
    // The state's buffer and another have the same numbers in both plans.
    let first = d
        .plans
        .iter()
        .map(|p| p.frame.buffers.len())
        .max()
        .expect("a plan");
    let bytes = if let Place::BufferPart(n) = place {
        n * PART
    } else {
        3 * PART
    };
    for f in d.plans.iter_mut().map(|p| &mut p.frame) {
        while f.buffers.len() < first + 2 {
            let size = if f.buffers.len() < first { PART } else { bytes };
            f.buffers.push(BufferData {
                alloc: f.allocs.len() as u64,
                first: 0,
                count: 1,
            });
            f.allocs.push(AllocData {
                device: DEVICE,
                tiles: vec![lin(size, vec![])],
            });
        }
    }
    let from = BufferIx(first as u64);
    let to = BufferIx(first as u64 + u64::from(!kept));
    let serving = &mut d.plans[0];
    serving.frame.params.extend([
        (0, 1),
        (
            0,
            if let Place::BufferPart(n) = place {
                n - 1
            } else {
                0
            },
        ),
    ]);

    let at = || match place {
        Place::OneToken | Place::ManyRequests => aff(0, vec![(4 * LEN, dim(0)), (4, dim(2))]),
        Place::BufferPart(_) => aff(0, vec![(PART, BUFFER_PART), (4, dim(2))]),
    };
    let (live, one) = (|| lin(0, vec![(1, ROWS)]), || lin(1, vec![]));
    let count = || lin(0, vec![(1, BEFORE)]);
    let before = reading(&numbers(live(), count(), LEN, from, at()));
    let after = numbers(live(), one(), LEN, to, at());
    let logits = |rows| {
        reading(&numbers(
            rows,
            one(),
            VOCAB,
            BufferIx(state as u64 - 2),
            aff(0, vec![(4 * VOCAB, dim(0)), (4, dim(2))]),
        ))
    };
    let whole = |b| numbers(lin(class, vec![]), one(), LEN, b, at());
    let mut used = vec![from, to, BufferIx(state as u64 - 2)];
    used.dedup();
    let kernel = d
        .contracts
        .iter()
        .flat_map(|k| &k.events)
        .flat_map(|e| &e.launches)
        .map(|l| l.kernel + 1)
        .max();
    let sizes = || vec![aff(1, vec![]), aff(1, vec![]), aff(1, vec![])];
    let launch = LaunchData {
        kernel: kernel.expect("a launch"),
        rank: 0,
        device: DEVICE,
        digest: vec![2; 32],
        grid: sizes(),
        block: sizes(),
        peer: None,
        comm: None,
        args: used
            .iter()
            .map(|b| ArgData::Ptr {
                buffer: *b,
                offset: aff(0, vec![]),
            })
            .collect(),
    };
    let port = |view, members| PortData {
        view,
        members,
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = OutputData {
        view: after.clone(),
        source: OperandData::Body(0),
        live: vec![],
        pin: None,
    };
    let node = BodyNodeData {
        op: d.reference_graph.nodes[state].op,
        args: vec![OperandData::Input(0), OperandData::Input(1)],
        len: aff(LEN, vec![]),
    };
    let contract = ContractData {
        events: vec![EventData {
            launches: vec![launch],
            preds: vec![],
            reads: vec![reading(&whole(from)), logits(lin(class, vec![]))],
            writes: vec![whole(to)],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: AffineData {
            linear: live(),
            words: vec![],
        },
        inputs: vec![
            port(
                before.clone(),
                AffineData {
                    linear: count(),
                    words: vec![],
                },
            ),
            port(logits(live()), aff(1, vec![])),
        ],
        body: vec![node],
        outputs: vec![output],
    };
    let binding = BindingData {
        body_nodes: vec![NodeIdData {
            base: NodeIx(state as u64),
            sub: 0,
        }],
        item_group: aff(-2, vec![]),
        item_index: aff(0, vec![(1, dim(0))]),
        inputs: vec![named(state, -3), named(state - 2, -2)],
        outputs: vec![named(state, -2)],
    };
    serving.units.push(UnitData {
        contract: ContractIx(d.contracts.len() as u64),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![EventFactSourcesData { srcs: vec![] }],
    });
    d.contracts.push(contract);
    let x = serving.entry.len() as i64;
    serving.entry.push(AssertData::Stores {
        view: before,
        target: named(state, -3),
    });
    serving.exit.push(AssertData::Stores {
        view: after,
        target: named(state, -2),
    });
    serving.exit_srcs.push(SrcData::Entry(0));
    (verify(&m, d), x)
}

/// A verdict: accepted, or what a refusal by a check of the kept values says, its cause, the plan
/// with the fact, and the values.
type CheckVerdict = Result<(), (&'static str, Option<u64>, Vec<i64>)>;

/// The verifier's verdict on `d`, whose first plan was changed, with that plan's hints found again.
fn verify(m: &ModelData, d: DeploymentData) -> CheckVerdict {
    let mut plain = d.plain();
    plain.plans[0].hints = pieces(&plain.plans[0], &plain.contracts);
    match verify_plan::<Linked>(m, &checked(&plain)) {
        Ok(_) => Ok(()),
        Err(Refusal::Failed {
            rule: Rule::ReachingDefs,
            cause,
            site,
            values,
        }) => Err((cause, site.plan, values)),
        Err(e) => panic!("another rule: {e:?}"),
    }
}

/// A state in its request's buffer part, written back, is accepted: three parts, and one, which is
/// one request at a time with the state in one place.
#[test]
fn a_state_in_a_buffer_part_is_accepted() {
    for buffer_parts in [3, 1] {
        assert_eq!(
            verdict(Place::BufferPart(buffer_parts), true).0,
            Ok(()),
            "{buffer_parts} buffer parts"
        );
    }
}

/// A state that no request owns and no plan writes back.
#[test]
fn a_state_that_nobody_writes_back_is_refused() {
    for place in [Place::OneToken, Place::ManyRequests] {
        let (r, x) = verdict(place, false);
        assert_eq!(r, Err((CAUSE_NO_KIND, Some(0), vec![x])), "{place:?}");
    }
}

/// A state that no request owns, written back in place: nothing in the plan says whose it is, so a
/// later record of another request would read it. Such a deployment needs a buffer part for each
/// request.
#[test]
fn a_state_kept_without_a_buffer_part_is_refused() {
    for place in [Place::OneToken, Place::ManyRequests] {
        let (r, x) = verdict(place, true);
        assert_eq!(r, Err((CAUSE_NO_KIND, Some(0), vec![x])), "{place:?}");
    }
}

/// A weight on the device, of as many rows as the record has: it says another thing in each record,
/// so the load plan's fact is no source for it. The plan states at its exit what it reads, so no
/// other check refuses it.
#[test]
fn a_weight_whose_box_moves_with_the_record_is_refused() {
    let m = model_of(model(VOCAB as u64).expect("a model").data);
    let mut d = build_rows(model(VOCAB as u64).expect("a model"), 1)
        .expect("plans")
        .data;
    assert!(verify_plan::<Linked>(&m, &d).is_ok());
    let table = m.weights[0].node;
    let p = &mut d.plans[0];
    let is_table = |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if target.node.base == table);
    let x = p
        .entry
        .iter()
        .position(is_table)
        .expect("the plan reads the weight") as i64;
    for a in p.entry.iter_mut().chain(&mut p.exit) {
        if let AssertData::Stores { view, target } = a {
            if target.node.base == table {
                view.bounds[0] = lin(0, vec![(1, ROWS)]);
            }
        }
    }
    assert_eq!(verify(&m, d), Err((CAUSE_WEIGHT, Some(0), vec![x])));
}

/// The verdict on the plans where plan `q` has one entry fact more, which no unit reads: the token
/// plan's fact about `node`, moved to a host buffer of its own and changed; and that fact's index.
fn with_host_fact(
    q: usize,
    node: NodeIx,
    change: impl FnOnce(&mut ViewData, &mut TargetData),
) -> (CheckVerdict, i64) {
    let m = model_of(model(VOCAB as u64).expect("a model").data);
    let mut d = build_rows(model(VOCAB as u64).expect("a model"), 1)
        .expect("plans")
        .data;
    let about = |a: &&AssertData| matches!(a, AssertData::Stores { target, .. } if target.node.base == node);
    let mut fact = d.plans[0]
        .entry
        .iter()
        .find(about)
        .expect("the plan reads the node")
        .clone();
    let p = &mut d.plans[q];
    let buffer = BufferIx(p.frame.buffers.len() as u64);
    p.frame.buffers.push(BufferData {
        alloc: p.frame.allocs.len() as u64,
        first: 0,
        count: 1,
    });
    p.frame.allocs.push(AllocData {
        device: HOST,
        tiles: vec![lin(PART, vec![])],
    });
    if let AssertData::Stores { view, target } = &mut fact {
        view.cells.iter_mut().for_each(|c| c.buffer = buffer);
        change(view, target);
    }
    let x = p.entry.len() as i64;
    p.entry.push(fact);
    (verify(&m, d), x)
}

/// A weight's file that a serving plan names, of as many rows as the record has: a file arrives
/// with the first record alone.
#[test]
fn a_weights_file_whose_box_moves_with_the_record_is_refused() {
    let table = model(VOCAB as u64).expect("a model").data.weights[0].node;
    let (r, x) = with_host_fact(0, NodeIx(table.0), |view, _| {
        view.bounds[0] = lin(0, vec![(1, ROWS)])
    });
    assert_eq!(r, Err((CAUSE_WEIGHT, Some(0), vec![x])));
}

/// A request's token in host memory under the record's own row is accepted; under a position of the
/// request, in a plan that computes, it may be an earlier step's, and no later record brings that
/// token again.
#[test]
fn a_request_token_of_another_step_is_refused() {
    let token = model(VOCAB as u64).expect("a model").data.leaves[0].node;
    assert_eq!(with_host_fact(0, NodeIx(token.0), |_, _| ()).0, Ok(()));
    let (r, x) = with_host_fact(0, NodeIx(token.0), |_, target| {
        target.group = aff(0, vec![])
    });
    assert_eq!(r, Err((CAUSE_NO_KIND, Some(0), vec![x])));
    // The load plan computes nothing, so its record has no row to name.
    let (r, x) = with_host_fact(1, NodeIx(token.0), |view, _| {
        view.bounds[0] = lin(1, vec![])
    });
    assert_eq!(r, Err((CAUSE_NO_KIND, Some(1), vec![x])));
}

/// A state in a buffer part that the plan does not write back is of a known kind, and refused by
/// the check of the buffer parts.
#[test]
fn a_state_in_a_buffer_part_that_is_not_written_back_is_refused_by_the_check_of_the_parts() {
    let (r, x) = verdict(Place::BufferPart(3), false);
    assert_eq!(r, Err((CAUSE_BUFFER_PART_LOST, Some(0), vec![x, 0])));
}
