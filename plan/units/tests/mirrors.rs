//! The mirror clause on a small unit that runs on two GPUs: what passes, each refusal with its
//! cause, and the cost.
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at start-up, and ends the check"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_rewrites::places::Places;
use coral_graph_rewrites::derived::{ExpansionNodes, NodesData};
use coral_plan_ir::ids::*;
use coral_plan_units::mirror::*;
use coral_plan_ir::refusal::*;

fn aff(constant: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn port(buffer: u64, mirror: Option<u64>) -> PortData {
    let cell = CellData {
        buffer: BufferIx(buffer),
        offset: aff(0),
        width: 4,
    };
    let one = || aff(1).linear;
    let view = ViewData {
        rank: 3,
        bounds: vec![one(), one(), one()],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: aff(0).linear,
    };
    PortData {
        view,
        members: aff(1),
        zero: vec![],
        mirror,
        pin: None,
    }
}

fn name(node: u64) -> TargetData {
    let node = NodeIdData {
        base: NodeIx(node),
        sub: 0,
    };
    TargetData {
        node,
        group: aff(-2),
        index: aff(0),
        element: aff(0),
        pin: None,
    }
}

fn body(args: Vec<OperandData>) -> BodyNodeData {
    BodyNodeData {
        op: 1,
        args,
        len: aff(1),
    }
}

/// One kernel on two GPUs: ports 0 to `n - 1` on GPU 0, ports `n` to `2 n - 1` their mirrors on GPU
/// 1, and `n` body nodes, the first reading every port of GPU 0 and each later one the node before
/// it.
fn replicated(n: u64) -> (ContractData, BindingData) {
    let ports = || {
        (0..n)
            .map(|p| port(p, None))
            .chain((0..n).map(|p| port(n + p, Some(p))))
    };
    let first = body((0..n).map(OperandData::Input).collect());
    let k = ContractData {
        events: vec![],
        items: aff(1),
        inputs: ports().collect(),
        body: std::iter::once(first)
            .chain((1..n).map(|bi| body(vec![OperandData::Body(bi - 1)])))
            .collect(),
        outputs: vec![],
    };
    let b = BindingData {
        body_nodes: (0..n)
            .map(|x| NodeIdData {
                base: NodeIx(100 + x),
                sub: 0,
            })
            .collect(),
        item_group: aff(-2),
        item_index: aff(0),
        inputs: (0..2 * n).map(|p| name(p % n)).collect(),
        outputs: vec![],
    };
    (k, b)
}

/// The kinds of operators 0 to 3.
const KINDS: [OpKindData; 4] = [
    OpKindData::ClientInput,
    OpKindData::Weight,
    OpKindData::Continuous,
    OpKindData::Discrete,
];
/// The place of each in [`KINDS`].
const INPUT: u64 = 0;
const WEIGHT: u64 = 1;
const VALUE: u64 = 2;
const CHOICE: u64 = 3;

/// A graph whose node `n` has operator `ops[n]`, one shard each.
fn graph(ops: &[u64]) -> NodesData {
    let expansion = |op: &u64| ExpansionNodes {
        subs: Places::of(
            vec![Some(NodeData {
                op: *op,
                inputs: vec![],
            })],
            None,
        ),
    };
    NodesData {
        expansions: ops.iter().map(expansion).collect(),
    }
}

/// What the check says where the nodes that the ports name have these operators.
fn named(
    ops: &[u64],
    k: &ContractData,
    b: &BindingData,
    at: Site,
    steps: &mut u64,
) -> Result<(), Refusal> {
    check_mirrors(&graph(ops), &KINDS.to_vec(), k, b, at, steps)
}

/// The two-input unit after `edit`: ports 2 and 3 mirror ports 0 and 1, and both names are computed
/// values.
fn with(edit: impl FnOnce(&mut ContractData, &mut BindingData)) -> Result<(), Refusal> {
    let (mut k, mut b) = replicated(2);
    edit(&mut k, &mut b);
    named(
        &[VALUE; 2],
        &k,
        &b,
        Site {
            plan: Some(1),
            ..Site::none()
        },
        &mut 0,
    )
}

fn failed(cause: &'static str, port: u64, values: Vec<i64>) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(1),
        port: Some(port),
        ..Site::none()
    };
    Err(Refusal::Failed {
        rule: Rule::Bindings,
        cause,
        site,
        values,
    })
}

#[test]
fn units_with_right_mirrors_pass() {
    assert_eq!(with(|_, _| {}), Ok(()));
    // No mirror at all: the partial sums of an all-reduce are two nodes, so two ordinary ports.
    assert_eq!(
        with(|k, _| k.inputs.iter_mut().for_each(|p| p.mirror = None)),
        Ok(())
    );
    // A copy on every GPU: an empty body.
    assert_eq!(with(|k, _| k.body.clear()), Ok(()));
}

#[test]
fn a_wrong_mirror_is_refused_with_its_cause() {
    assert_eq!(
        with(|k, _| k.inputs[2].mirror = Some(2)),
        failed(NOT_EARLIER, 2, vec![])
    );
    assert_eq!(
        with(|k, _| k.inputs[2].mirror = Some(u64::MAX)),
        failed(NOT_EARLIER, 2, vec![])
    );
    assert_eq!(
        with(|k, _| k.inputs[3].mirror = Some(2)),
        failed(OF_MIRROR, 3, vec![])
    );
    assert_eq!(
        with(|k, _| k.inputs[3].members = aff(2)),
        failed(MEMBERS, 3, vec![])
    );
    assert_eq!(
        with(|k, _| k.inputs[2].zero.push(aff(0))),
        failed(ZERO, 2, vec![])
    );
    assert_eq!(
        with(|k, _| k.inputs[1].zero.push(aff(0))),
        failed(ZERO, 3, vec![])
    );
    // The mirror reads another node, another shard of the node, or another step.
    assert_eq!(
        with(|_, b| b.inputs[3].node.base = NodeIx(0)),
        failed(NAMES, 3, vec![])
    );
    assert_eq!(
        with(|_, b| b.inputs[3].node.sub = 1),
        failed(NAMES, 3, vec![])
    );
    assert_eq!(
        with(|_, b| b.inputs[3].index = aff(-1)),
        failed(NAMES, 3, vec![])
    );
    assert_eq!(
        with(|_, b| b.inputs[3].group = aff(-1)),
        failed(NAMES, 3, vec![])
    );
    assert_eq!(
        with(|_, b| b.inputs[3].element = aff(1)),
        failed(NAMES, 3, vec![])
    );
}

#[test]
fn a_mirror_of_an_unread_port_is_refused() {
    // The second body node does not read port 1, directly or through the first; then neither node
    // does.
    assert_eq!(
        with(|k, _| k.body[1].args = vec![OperandData::Input(0)]),
        failed(NOT_READ, 3, vec![1])
    );
    assert_eq!(
        with(|k, _| k.body[0].args = vec![OperandData::Input(0)]),
        failed(NOT_READ, 3, vec![0])
    );
    // A node that reads the mirror itself does not rest on the port, nor does one that names a
    // later node.
    assert_eq!(
        with(|k, _| k.body[1].args = vec![OperandData::Input(2)]),
        failed(NOT_READ, 2, vec![1])
    );
    assert_eq!(
        with(|k, _| k.body[1].args = vec![OperandData::Body(1)]),
        failed(NOT_READ, 2, vec![1])
    );
}

/// **A leaf's copies agree whether a node reads them or not**: a weight is never a fault, nor is
/// what a client sent. So the mixing of DeepSeek-V4 with its norm in front passes, whose second
/// node does not read the norm's weight, and a row of which a part alone is turned by its position.
/// Of every other name the rule stays: a value, a choice, a node that the graph does not have, and
/// a port that names another weight than the one that it copies.
#[test]
fn a_mirror_of_a_leaf_need_not_be_read_by_every_node() {
    let site = || Site {
        plan: Some(1),
        ..Site::none()
    };
    // Port 1, and with it its mirror, port 3, is read by the first node alone, which the second
    // does not read.
    let unread = |ops: &[u64], edit: fn(&mut BindingData)| {
        let (mut k, mut b) = replicated(2);
        k.body[1].args = vec![OperandData::Input(0)];
        edit(&mut b);
        named(ops, &k, &b, site(), &mut 0)
    };
    for leaf in [WEIGHT, INPUT] {
        assert_eq!(unread(&[VALUE, leaf], |_| {}), Ok(()), "operator {leaf}");
    }
    for other in [VALUE, CHOICE, 9] {
        assert_eq!(
            unread(&[VALUE, other], |_| {}),
            failed(NOT_READ, 3, vec![1]),
            "operator {other}"
        );
    }
    // The other port's name is a weight, and this one's is not; or the graph has no such node.
    assert_eq!(
        unread(&[WEIGHT, VALUE], |_| {}),
        failed(NOT_READ, 3, vec![1])
    );
    assert_eq!(unread(&[WEIGHT], |_| {}), failed(NOT_READ, 3, vec![1]));
    // The body's own nodes, 100 and 101, are asked nowhere: with every node of the graph a weight
    // but these two names the answer is no.
    let mut all = vec![WEIGHT; 102];
    all[0] = VALUE;
    all[1] = VALUE;
    assert_eq!(unread(&all, |_| {}), failed(NOT_READ, 3, vec![1]));
    // Two weights, or two inputs, and the mirror names the wrong one.
    for leaf in [WEIGHT, INPUT] {
        assert_eq!(
            unread(&[leaf; 2], |b| b.inputs[3] = name(0)),
            failed(NAMES, 3, vec![])
        );
    }
}

/// **One weight that each of eight chips has whole, and a node of each chip that reads its own
/// copy**, as DeepSeek-V4 has it over a mesh. The contract's builder sees that a copy lies in
/// another buffer and no more; here a copy has to be the same weight, and all of it.
#[test]
fn a_mesh_copies_a_whole_weight_and_nothing_else() {
    // Nodes 0 and 1 of the graph are two weights of one shape; a piece of a cut one is a shard.
    let asked = |edit: fn(&mut BindingData)| {
        let k = ContractData {
            events: vec![],
            items: aff(1),
            inputs: (0..8).map(|p| port(p, (p > 0).then_some(0))).collect(),
            body: (0..8).map(|p| body(vec![OperandData::Input(p)])).collect(),
            outputs: vec![],
        };
        let mut b = BindingData {
            body_nodes: (0..8)
                .map(|x| NodeIdData {
                    base: NodeIx(100 + x),
                    sub: 0,
                })
                .collect(),
            item_group: aff(-2),
            item_index: aff(0),
            inputs: vec![name(0); 8],
            outputs: vec![],
        };
        edit(&mut b);
        let site = Site {
            plan: Some(1),
            ..Site::none()
        };
        named(&[WEIGHT; 2], &k, &b, site, &mut 0)
    };
    assert_eq!(asked(|_| {}), Ok(()));
    let other = asked(|b| b.inputs[5] = name(1));
    assert_eq!(other, failed(NAMES, 5, vec![]), "a copy of another weight");
    let piece = asked(|b| {
        for (sub, p) in b.inputs.iter_mut().enumerate() {
            p.node.sub = sub as u64;
        }
    });
    assert_eq!(
        piece,
        failed(NAMES, 1, vec![]),
        "the pieces of a cut weight"
    );
}

/// A mirror finds its members as the port that it copies does, by one pin in that port's own words.
#[test]
fn a_mirror_has_the_pin_of_its_port() {
    let pin = |of: i64| {
        Some(PinData {
            guards: vec![aff(of)],
            count: aff(1).linear,
        })
    };
    let pins = |of: Option<PinData>, copy: Option<PinData>| {
        with(move |_, b| {
            b.inputs[0].pin = of;
            b.inputs[2].pin = copy;
        })
    };
    assert_eq!(pins(pin(0), pin(0)), Ok(()));
    // On one of the two alone.
    assert_eq!(pins(pin(0), None), failed(NAMES, 2, vec![]));
    assert_eq!(pins(None, pin(0)), failed(NAMES, 2, vec![]));
    // By another guard, and over another number of values.
    assert_eq!(pins(pin(0), pin(1)), failed(NAMES, 2, vec![]));
    let mut wider = pin(0);
    wider.as_mut().expect("a pin").count = aff(2).linear;
    assert_eq!(pins(pin(0), wider), failed(NAMES, 2, vec![]));
}

/// One pass over the body a mirror: with one port, steps grow with the body; with one body node,
/// with the ports.
#[test]
fn the_cost_is_mirrors_times_body_operands() {
    let steps = |bodies: u64| {
        let (mut k, b) = replicated(1);
        k.body
            .extend((1..bodies).map(|bi| body(vec![OperandData::Body(bi - 1)])));
        let mut steps = 0;
        assert_eq!(named(&[VALUE], &k, &b, Site::none(), &mut steps), Ok(()));
        steps
    };
    let (one, two) = (steps(1000), steps(2000));
    assert!(
        two <= 2 * one,
        "{one} steps at 1000 body nodes, {two} at 2000"
    );
}
