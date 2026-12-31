//! `check_windows_held` on one small graph in which a token reads an auxiliary input of its
//! request. The windows of a real model are in the plan tests of `coral-test-plans`.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::links::{AuxInputKindData, Links};
use coral_plan_units::window_stages::{check_windows_held, SourceNotHeld};
use coral_spec::model::value::{TensorCodec, WordKindData};

/// The edge on which a token reads the step that holds its request's value.
const VALUE: u64 = 8;
/// The edge to the load step.
const LOAD: u64 = 1;

fn input(source: u64, edge: u64, lo: u64, hi: Option<u64>) -> InputData {
    InputData {
        source: NodeIdData {
            base: NodeIx(source),
            sub: 0,
        },
        edge,
        lo,
        hi,
        pick: PickData::Each,
    }
}

/// Node 0 is a token's word, and 1 reads it and, one step back, node 3; 2 is a request's value, and
/// 3 is computed from it. Stage 0 is a token's, stage 1 that of the step that holds a value.
fn deployment() -> DeploymentData {
    let nodes = vec![
        NodeData {
            op: 0,
            inputs: vec![],
        },
        NodeData {
            op: 1,
            inputs: vec![input(0, 0, 0, Some(1)), input(3, VALUE, 1, Some(2))],
        },
        NodeData {
            op: 0,
            inputs: vec![],
        },
        NodeData {
            op: 1,
            inputs: vec![input(2, 0, 0, Some(1))],
        },
    ];
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes,
            kinds: vec![OpKindData::Continuous, OpKindData::Continuous],
            laws: vec![],
            parts: vec![],
            stages: vec![
                StageData {
                    nodes: vec![0, 1],
                    outputs: vec![1],
                },
                StageData {
                    nodes: vec![2, 3],
                    outputs: vec![],
                },
                StageData {
                    nodes: vec![],
                    outputs: vec![],
                },
            ],
            lens: vec![1; 4],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    }
}

/// A rule whose every step takes in a token, with one kind of value on edge `VALUE`.
fn links() -> Links {
    Links {
        across: 0,
        within: 0,
        kept: vec![VALUE],
        input_edge: 0,
        input_node: NodeIx(0),
        input_first: true,
        input_stage: 0,
        first_stage: 0,
        stage: 0,
        fed: true,
        feed: None,
        output: NodeIx(1),
        leaves: vec![],
        load_edge: LOAD,
        load_stage: 2,
        aux_input_kinds: vec![AuxInputKindData {
            name: String::from("a value"),
            codec: TensorCodec::Int(WordKindData::U32),
            shape: vec![1],
            edge: VALUE,
            stage: 1,
            leaf: NodeIx(2),
            places: None,
        }],
    }
}

#[test]
fn a_token_reads_a_value_at_the_step_that_holds_it() {
    assert_eq!(check_windows_held(&deployment(), &links(), &mut 0), Ok(()));
}

#[test]
fn what_no_step_of_the_kind_holds_is_refused() {
    let refused = Err(SourceNotHeld {
        stage: 0,
        node: 1,
        input: 1,
    });
    // The token's own word is of no step that holds a value.
    let mut d = deployment();
    d.reference_graph.nodes[1].inputs[1] = input(0, VALUE, 1, Some(2));
    assert_eq!(check_windows_held(&d, &links(), &mut 0), refused);
    // A kind of another stage.
    let mut l = links();
    l.aux_input_kinds[0].stage = 2;
    assert_eq!(check_windows_held(&deployment(), &l, &mut 0), refused);
    // Where the edge is of no kind, the step before is a token's, which has no such node.
    l.aux_input_kinds.clear();
    assert_eq!(check_windows_held(&deployment(), &l, &mut 0), refused);
}

/// **A read of a whole group is asked of every earlier step**, whatever its range says: a group
/// begins at an earlier step. Here a prompt's tokens are of stage 0, and those after it of stage 3,
/// which has two nodes more: node 4, and node 5, which reads a group.
#[test]
fn a_group_whose_node_an_earlier_stage_lacks_is_refused() {
    let reads = |source: u64, hi: Option<u64>, pick: PickData| {
        let mut d = deployment();
        let group = InputData {
            pick,
            ..input(source, 0, 0, hi)
        };
        d.reference_graph.nodes.push(NodeData {
            op: 1,
            inputs: vec![input(0, 0, 0, Some(1))],
        });
        d.reference_graph.nodes.push(NodeData {
            op: 1,
            inputs: vec![input(0, 0, 0, Some(1)), group],
        });
        d.reference_graph.stages.push(StageData {
            nodes: vec![0, 1, 4, 5],
            outputs: vec![5],
        });
        d.reference_graph.lens = vec![1; 6];
        let l = Links {
            first_stage: 3,
            stage: 3,
            output: NodeIx(5),
            ..links()
        };
        check_windows_held(&d, &l, &mut 0)
    };
    // The prompt's stage has node 1 and lacks node 4.
    for hi in [None, Some(1), Some(2)] {
        assert_eq!(reads(1, hi, PickData::Group), Ok(()), "{hi:?}");
        assert_eq!(
            reads(4, hi, PickData::Group),
            Err(SourceNotHeld {
                stage: 3,
                node: 5,
                input: 1
            }),
            "{hi:?}"
        );
    }
    // The same range of the reader's own step alone reads no other.
    assert_eq!(reads(4, Some(1), PickData::Each), Ok(()));
}
