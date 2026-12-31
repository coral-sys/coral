//! The plan verifier fails closed: a plan that fails a check is refused by it, and
//! `verify_deployment` refuses whatever `verify_plan` refuses.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::ids::ContractIx;
use coral_plan_ir::model::*;
use coral_graph_ir::plugin::specs::{LibraryRefusal, SpecKind};
use coral_plan_ir::plugin::library::{FormatData, Library};
use coral_plan_ir::plugin::kernels::{NamesKernels, NoKernels};
use coral_plan_ir::plugin::Plugins;
use coral_plan_dataflow::stores::KeepsStores;
use coral_plan_verifier::formats::NO_FORMAT;
use coral_plan_ir::refusal::*;
use coral_plan_verifier::verify::*;

/// A library that links nothing.
type NoOps = Plugins<(), (), (), ()>;

fn no_spec() -> RegisteredSpec {
    RegisteredSpec {
        id: String::new(),
        attributes: vec![],
    }
}

fn empty_plan() -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![no_spec()],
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
        contracts: vec![],
        plans: vec![],
    }
}

/// The model of the empty plan: an empty graph with no weights.
fn empty_model() -> ModelData {
    ModelData {
        graph: empty_plan().reference_graph,
        ops: vec![],
        decode: empty_plan().policy.decode,
        weights: vec![],
        leaves: vec![],
    }
}

/// `verify_plan` runs the library's check first: a library that links no decode rule refuses the
/// plan's decode row.
#[test]
fn an_empty_plan_is_refused_by_the_library_check() {
    let d = empty_plan();
    assert_eq!(
        verify_plan::<NoOps>(&empty_model(), &d).map(|_| ()),
        Err(Refusal::Library(LibraryRefusal::UnknownId(
            SpecKind::Decode,
            0,
            String::new()
        )))
    );
}

#[test]
fn verify_deployment_refuses_what_verify_plan_refuses() {
    let d = empty_plan();
    assert_eq!(
        verify_deployment::<NoOps>(&empty_model(), &d, &[]).map(|_| ()),
        Err(Refusal::Library(LibraryRefusal::UnknownId(
            SpecKind::Decode,
            0,
            String::new()
        )))
    );
}

#[test]
fn a_failed_check_is_named_before_a_missing_one() {
    let (mut m, mut d) = (empty_model(), empty_plan());
    d.reference_graph.nodes.push(NodeData {
        op: 0,
        inputs: vec![],
    });
    let cause_of = |r: Result<VerifiedPlan<NoOps>, Refusal>| match r {
        Err(Refusal::Failed { rule, cause, .. }) => (rule, cause),
        _ => panic!("a plan that fails a check must be refused by it"),
    };
    assert_eq!(
        cause_of(verify_plan::<NoOps>(&m, &d)),
        (
            Rule::Model,
            "graph has another number of nodes than the model's"
        )
    );
    // Now the plan is the model's, and the model has a client input that reads itself.
    m.graph.nodes.push(NodeData {
        op: 0,
        inputs: vec![],
    });
    for g in [&mut m.graph, &mut d.reference_graph] {
        let source = NodeIdData {
            base: NodeIx(0),
            sub: 0,
        };
        g.nodes[0].inputs.push(InputData {
            source,
            edge: 0,
            lo: 0,
            hi: Some(1),
            pick: PickData::Each,
        });
        g.kinds.push(OpKindData::ClientInput);
        g.lens.push(1);
    }
    m.ops.push(RegisteredSpec {
        id: "tokens".into(),
        attributes: vec![],
    });
    d.policy.ops.push(RegisteredSpec {
        id: "tokens".into(),
        attributes: vec![],
    });
    m.leaves.push(LeafCodecData {
        node: NodeIx(0),
        codec: RegisteredSpec {
            id: "i32".into(),
            attributes: vec![],
        },
    });
    assert_eq!(
        cause_of(verify_plan::<NoOps>(&m, &d)),
        (Rule::Admissible, "client input or weight with inputs")
    );
}

/// A library that accepts every table and links no codec: it lets a plan reach the checks after the
/// library's own.
struct AllLinked;

impl KeepsStores for AllLinked {
    type Stores = ();
}

impl NamesKernels for AllLinked {
    type Kernels = NoKernels;
}

impl Library for AllLinked {
    type Ops = ();
    type Laws = ();
    type Codecs = ();
    type Decodes = ();

    fn formats(_: &DeploymentData) -> Option<Vec<FormatData>> {
        Some(vec![])
    }

    fn check(_: &DeploymentData) -> Result<(), Refusal> {
        Ok(())
    }
}

/// A contract with a port of a codec that is not linked is refused by the formats check.
#[test]
fn verify_plan_runs_the_formats_check() {
    let mut d = empty_plan();
    let linear = || LinearData {
        constant: 0,
        terms: vec![],
        stride_terms: vec![],
    };
    let aff = || AffineData {
        linear: linear(),
        words: vec![],
    };
    let view = ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: linear(),
    };
    let inputs = vec![PortData {
        view,
        members: aff(),
        zero: vec![],
        mirror: None,
        pin: None,
    }];
    d.contracts.push(ContractData {
        events: vec![],
        items: aff(),
        inputs,
        body: vec![],
        outputs: vec![],
    });
    let site = Site {
        contract: Some(ContractIx(0)),
        port: Some(0),
        ..Site::none()
    };
    let refusal = Refusal::Failed {
        rule: Rule::Bindings,
        cause: NO_FORMAT,
        site,
        values: vec![],
    };
    match verify_plan::<AllLinked>(&empty_model(), &d) {
        Err(r) => assert_eq!(r, refusal),
        Ok(_) => panic!("a contract the formats check refuses must be refused"),
    }
}
