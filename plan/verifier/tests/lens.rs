//! `check_exact_lens` and `check_pad_slices`: an accepted graph, one negative control per refusal
//! (each asserting its cause, site and values), and the linear-cost test.
#![allow(
    clippy::result_large_err,
    reason = "the tests compare whole refusals, as verify_plan returns them"
)]
use coral_graph_ir::list;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound};
use coral_spec::model::graph::OpKind;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_graph_verifier::lens::*;
use coral_plan_ir::plugin::library::FormatData;
use coral_plan_ir::plugin::Library;
use coral_plan_ir::plugin::kernels::{NamesKernels, NoKernels};
use coral_plan_ir::refusal::*;
use coral_plan_dataflow::stores::KeepsStores;
use coral_plan_verifier::verify::{verify_deployment, verify_plan};

mod common;
use common::model_of;

/// An operator of the tests that says a length alone: `$len` of its inputs' lengths. No proof reads
/// it.
macro_rules! length_rule {
    ($name:ident, $id:literal, $len:expr) => {
        struct $name;

        impl Named for $name {
            fn id_exec() -> &'static str {
                $id
            }
        }

        impl OpSpec for $name {
            fn ports_exec() -> (Vec<PortBound>, Option<PortBound>) {
                (vec![], Some(PortBound::Unlimited))
            }

            fn class_exec(_: &[u64]) -> Option<OpClass> {
                Some(OpClass::Rounded)
            }

            fn meaning_exec() -> [u8; 32] {
                [0; 32]
            }

            fn out_len(_: &[u64], lens: &[u64]) -> Option<u64> {
                let len: fn(&[u64]) -> Option<u64> = $len;
                len(lens)
            }

            fn check(_: &[u64]) -> Option<OpKind> {
                Some(OpKind::Continuous)
            }
        }
    };
}

length_rule!(SameLength, "test/same-length", |lens| match lens {
    [first, rest @ ..] if rest.iter().all(|l| l == first) => Some(*first),
    _ => None,
});
length_rule!(Half, "test/half", |lens| match lens {
    [l] if l % 2 == 0 => Some(l / 2),
    _ => None,
});

/// Op 0 is the leaf; op 1 is element-wise over inputs of one length; op 2 halves an even length.
struct TwoOps;

/// The length check of `d`'s graph under `TwoOps`, as the plan verifier hands its answer on.
fn lens_of(d: &DeploymentData, steps: &mut u64) -> Result<(), Refusal> {
    check_exact_lens::<<TwoOps as Library>::Ops>(&d.reference_graph, &d.policy.ops, steps)
        .map_err(Refusal::of_graph)
}

impl KeepsStores for TwoOps {
    type Stores = ();
}

impl NamesKernels for TwoOps {
    type Kernels = NoKernels;
}

impl Library for TwoOps {
    type Ops = list![SameLength, Half];
    type Laws = ();
    type Codecs = ();
    type Decodes = ();

    fn formats(_d: &DeploymentData) -> Option<Vec<FormatData>> {
        Some(vec![])
    }

    fn check(_d: &DeploymentData) -> Result<(), Refusal> {
        Ok(())
    }
}

fn cur(base: u64) -> InputData {
    InputData {
        source: NodeIdData {
            base: NodeIx(base),
            sub: 0,
        },
        edge: 0,
        lo: 0,
        hi: Some(1),
        pick: PickData::Each,
    }
}

fn graph(nodes: Vec<NodeData>, lens: Vec<u64>) -> GraphData {
    GraphData {
        nodes,
        kinds: vec![
            OpKindData::ClientInput,
            OpKindData::Continuous,
            OpKindData::Continuous,
        ],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens,
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    }
}

fn plan(g1: GraphData) -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: ["", "test/same-length", "test/half"]
                .map(|id| RegisteredSpec {
                    id: id.to_string(),
                    attributes: vec![],
                })
                .to_vec(),
            codecs: vec![],
            decode: vec![RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            }],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: g1,
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    }
}

/// `x` (input, 8), `s = ew(x, x)` (8), `h = halve(s)` (`h_len`).
fn three_graph(h_len: u64) -> GraphData {
    graph(
        vec![
            NodeData {
                op: 0,
                inputs: vec![],
            },
            NodeData {
                op: 1,
                inputs: vec![cur(0), cur(0)],
            },
            NodeData {
                op: 2,
                inputs: vec![cur(1)],
            },
        ],
        vec![8, 8, h_len],
    )
}

fn three(h_len: u64) -> DeploymentData {
    plan(three_graph(h_len))
}

fn expect_failed(r: Result<(), Refusal>, want: &'static str, node: u64, values: Vec<i64>) {
    let mut site = Site::none();
    site.node = Some(NodeIx(node));
    assert_eq!(
        r,
        Err(Refusal::Failed {
            rule: Rule::ExactLens,
            cause: want,
            site,
            values
        })
    );
}

#[test]
fn lengths_from_the_rules_are_accepted() {
    let mut steps = 0;
    assert_eq!(lens_of(&three(4), &mut steps), Ok(()));
    // One per node, one per input.
    assert_eq!(steps, 3 + 3);
}

/// A leaf's length is the client's or the weight's: no rule is asked.
#[test]
fn a_leaf_needs_no_rule() {
    let d = plan(graph(
        vec![NodeData {
            op: 0,
            inputs: vec![],
        }],
        vec![7],
    ));
    assert_eq!(lens_of(&d, &mut 0), Ok(()));
}

/// Control: the reference graph gives the halved value 3 where the rule gives 4. The planted
/// control `mut-lens-any-length` removes this refusal.
#[test]
fn a_length_the_rule_does_not_give_is_refused() {
    expect_failed(
        lens_of(&three(3), &mut 0),
        CAUSE_LEN_MISMATCH,
        2,
        vec![4, 3],
    );
}

/// Control: element-wise over inputs of two lengths has no rule.
#[test]
fn an_op_with_no_rule_at_its_lengths_is_refused() {
    let d = plan(graph(
        vec![
            NodeData {
                op: 0,
                inputs: vec![],
            },
            NodeData {
                op: 0,
                inputs: vec![],
            },
            NodeData {
                op: 1,
                inputs: vec![cur(0), cur(1)],
            },
        ],
        vec![8, 6, 8],
    ));
    expect_failed(lens_of(&d, &mut 0), CAUSE_NO_LEN_RULE, 2, vec![]);
}

/// Control: a node past the length table has length 0, which no rule gives here.
#[test]
fn a_node_past_the_length_table_is_refused() {
    let d = plan(graph(
        vec![
            NodeData {
                op: 0,
                inputs: vec![],
            },
            NodeData {
                op: 1,
                inputs: vec![cur(0)],
            },
        ],
        vec![8],
    ));
    expect_failed(lens_of(&d, &mut 0), CAUSE_LEN_MISMATCH, 1, vec![8, 0]);
}

#[test]
fn a_graph_without_padding_passes_pad_slices() {
    assert_eq!(check_pad_slices(&three(4).reference_graph), Ok(()));
}

/// Control: a padding stage is refused by name.
#[test]
fn a_padding_stage_is_refused_by_name() {
    let mut g = three(4).reference_graph;
    g.padding.pad = Some(0);
    assert_eq!(
        check_pad_slices(&g).map_err(Refusal::of_graph),
        Err(Refusal::Unsupported(FEATURE_PADDING))
    );
}

/// Linear cost: the step count per layer stays the same from 10 to 100,000 layers.
#[test]
fn cost_is_linear_in_layers() {
    let mut per_layer = vec![];
    for layers in [10u64, 1_000, 100_000] {
        let mut nodes = vec![NodeData {
            op: 0,
            inputs: vec![],
        }];
        for k in 0..layers {
            nodes.push(NodeData {
                op: 1,
                inputs: vec![cur(k), cur(0)],
            });
        }
        let n = nodes.len();
        let d = plan(graph(nodes, vec![8; n]));
        let mut steps = 0u64;
        assert_eq!(lens_of(&d, &mut steps), Ok(()));
        per_layer.push(steps / layers);
    }
    assert!(
        per_layer.iter().all(|&p| p <= per_layer[0]),
        "{per_layer:?}"
    );
}

/// `verify_plan` runs the length check: a bad length is refused with `ExactLens`.
#[test]
fn verify_plan_refuses_a_bad_length() {
    expect_failed(
        verify_plan::<TwoOps>(&model_of(three(3)), &three(3)).map(|_| ()),
        CAUSE_LEN_MISMATCH,
        2,
        vec![4, 3],
    );
}

/// `verify_plan` runs the padding check: a padding stage is refused by name.
#[test]
fn verify_plan_refuses_a_padding_stage() {
    let padded = || {
        let mut d = three(4);
        d.reference_graph.padding.pad = Some(0);
        d
    };
    assert_eq!(
        verify_plan::<TwoOps>(&model_of(padded()), &padded()).map(|_| ()),
        Err(Refusal::Unsupported(FEATURE_PADDING))
    );
}

/// A deployment that passes every static check. It has no plan, so nothing runs from it and the
/// empty list is enough.
#[test]
fn a_deployment_that_passes_every_check_is_accepted() {
    let (m, d) = (model_of(three(4)), three(4));
    assert_eq!(verify_plan::<TwoOps>(&m, &d).map(|_| ()), Ok(()));
    assert_eq!(verify_deployment::<TwoOps>(&m, &d, &[]).map(|_| ()), Ok(()));
}
