//! `check_static_bindings`: the unit check on every unit of every plan. Its own refusal has a
//! control asserting its cause (a unit naming a contract past the deployment's). A plan with no
//! units leaves this check nothing to bind; that such a plan is refused (the core's records need
//! one unit) is `InputBounds`' check, not this one. The unit check's refusals are
//! `unit::check_unit`'s, with their tests there.
use coral_graph_ir::data::*;
use coral_plan_ir::each_part::Sequential;
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_units::static_bindings::*;
use std::sync::Arc;

fn zero() -> AffineData {
    AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn frame() -> FrameData {
    FrameData {
        params: vec![],
        allocs: vec![],
        buffers: vec![],
    }
}

fn unit(contract: u64) -> UnitData {
    UnitData {
        contract: ContractIx(contract),
        binding: BindingData {
            body_nodes: vec![],
            item_group: zero(),
            item_index: zero(),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

fn plan(units: Vec<UnitData>) -> PlanData {
    PlanData {
        units,
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: frame(),
        captured: None,
        hints: vec![],
    }
}

fn deployment(plans: Vec<PlanData>) -> DeploymentData {
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            }],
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
        plans,
    }
}

#[test]
fn no_units_leave_nothing_to_bind() {
    let d = deployment(vec![plan(vec![]), plan(vec![])]);
    let (ns, t) = match derive_expansions(&d.reference_graph, &d.cert, &mut 0) {
        Ok((ns, t)) => (Arc::new(ns), Arc::new(t)),
        Err(e) => panic!("an empty graph derives, got {e:?}"),
    };
    assert!(check_static_bindings(&d, (&ns, &t), NoMore { d: &d }, &Sequential, &mut 0).is_ok());
}

/// Control: a unit whose contract index is past the deployment's contracts is refused, with the
/// index.
#[test]
fn unit_with_no_contract_is_refused() {
    let d = deployment(vec![plan(vec![]), plan(vec![unit(3)])]);
    let (ns, t) = match derive_expansions(&d.reference_graph, &d.cert, &mut 0) {
        Ok((ns, t)) => (Arc::new(ns), Arc::new(t)),
        Err(e) => panic!("an empty graph derives, got {e:?}"),
    };
    match check_static_bindings(&d, (&ns, &t), NoMore { d: &d }, &Sequential, &mut 0) {
        Err(Refusal::Failed {
            rule: Rule::InputBounds,
            cause,
            site,
            values,
        }) => {
            assert_eq!(cause, CAUSE_NO_CONTRACT);
            assert_eq!(
                (site.plan, site.unit, site.contract),
                (Some(1), Some(UnitIx(0)), Some(ContractIx(3)))
            );
            assert_eq!(values, vec![3]);
        }
        Err(other) => panic!("expected InputBounds, got {other:?}"),
        Ok(()) => panic!("expected InputBounds, got a pass"),
    }
}
