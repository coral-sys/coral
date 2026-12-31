//! The plans of the smallest token model, a table and the sampler: `verify_plan` accepts them,
//! refuses each changed one by the rule that the change breaks, and the simulated device answers
//! from the table.
use coral_decode_rules::token::sample_one::SampleOne;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_op_dense::copy::Lookup;
use coral_op_dense::feed_token::FeedToken;
use coral_op_dense::leaf::{ClientWord, Weight};
use coral_op_dense::sample::Sample;
use coral_plan_ir::data::{AffineData, ArgData, AssertData, DeploymentData, LinearData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::key_plans::check_key_forms;
use coral_graph_ir::{list, operators};
use coral_plan_ir::plugin::Plugins;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::tiny::embed::{deployment, model};

use crate::support::{floats, Machine};

operators! {
    type Operators = [Sample, ClientWord, Weight, Lookup, FeedToken];
    struct Held;
}
type Linked = Plugins<Operators, (), list![F32, I32, I64, U32], list![SampleOne<Operators, Held>]>;

fn data() -> DeploymentData {
    deployment().expect("plans").data
}

/// Why `verify_plan` refuses the plans, if it does.
fn refusal(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<Linked>(&model_of(model(4).expect("model").data), d).err()
}

/// One change of the plans.
type Change = fn(&mut DeploymentData);

/// The arguments of a unit's launch.
fn args(d: &mut DeploymentData, plan: usize, unit: usize) -> &mut Vec<ArgData> {
    let k = d.plans[plan].units[unit].contract.0 as usize;
    &mut d.contracts[k].events[0].launches[0].args
}

/// Moves the start of a pointer, or changes a number, by `by`.
fn shift(a: &mut ArgData, by: i64) {
    match a {
        ArgData::Ptr { offset: x, .. } | ArgData::Scalar { value: x, .. } => {
            x.linear.constant += by
        }
        _ => panic!("a copy has another kind of argument"),
    }
}

/// The number 0, as a launch gets it.
fn nothing() -> ArgData {
    let linear = LinearData {
        constant: 0,
        terms: vec![],
        stride_terms: vec![],
    };
    ArgData::Scalar {
        value: AffineData {
            linear,
            words: vec![],
        },
        width: 8,
    }
}

/// The first copy to the device, after the host's fill of its slot; two more such pairs, then the
/// kernels.
const UPLOAD: usize = 1;
const LOOKUP: usize = 6;
const SAMPLE: usize = 7;

/// Plans with one thing changed, each refused by the rule that the change breaks.
#[test]
fn a_changed_plan_is_refused() {
    assert_eq!(refusal(&data()), None);
    let changes: [(&str, Rule, Change); 14] = [
        ("another operator for a node", Rule::Model, |d| {
            d.reference_graph.nodes[4].op += 1
        }),
        ("two units in the other order", Rule::ReachingDefs, |d| {
            d.plans[0].units.swap(LOOKUP, SAMPLE)
        }),
        ("a unit left out", Rule::ReachingDefs, |d| {
            d.plans[0].units.remove(LOOKUP);
            // The reading host's unit, the last, still waits for the one before it.
            d.plans[0]
                .units
                .last_mut()
                .into_iter()
                .flat_map(|u| &mut u.waits)
                .for_each(|w| w.0 -= 1);
        }),
        ("no host unit that reads the token", Rule::Devices, |d| {
            d.plans[0].units.pop();
        }),
        ("a result under another node's name", Rule::Bindings, |d| {
            d.plans[0].units[LOOKUP].binding.outputs[0].node.base.0 -= 1;
        }),
        ("a read one number further on", Rule::ReachingDefs, |d| {
            let k = d.plans[0].units[LOOKUP].contract.0 as usize;
            d.contracts[k].inputs[0].view.cells[0]
                .offset
                .linear
                .constant += 4;
        }),
        ("an exit fact that nothing wrote", Rule::ReachingDefs, |d| {
            if let Some(AssertData::Stores { view, .. }) = d.plans[0].exit.first_mut() {
                view.cells[0].offset.linear.constant += 8;
            }
        }),
        ("no hints", Rule::ReachingDefs, |d| d.plans[0].hints.clear()),
        ("a copy of 4 bytes too few", Rule::Contract, |d| {
            shift(&mut args(d, 0, UPLOAD)[2], -4)
        }),
        ("a copy from 4 bytes further on", Rule::Contract, |d| {
            shift(&mut args(d, 0, UPLOAD)[0], 4)
        }),
        ("a copy to 4 bytes further on", Rule::Contract, |d| {
            shift(&mut args(d, 0, UPLOAD)[1], 4)
        }),
        ("a copy the other way", Rule::Contract, |d| {
            args(d, 0, UPLOAD).swap(0, 1)
        }),
        ("a copy of nothing", Rule::Contract, |d| {
            args(d, 0, UPLOAD)[2] = nothing()
        }),
        (
            "a weight that the load copies nothing of",
            Rule::Contract,
            |d| args(d, 1, 0)[2] = nothing(),
        ),
    ];
    for (what, rule, change) in changes {
        let mut d = data();
        change(&mut d);
        let refused = refusal(&d);
        assert!(
            matches!(&refused, Some(Refusal::Failed { rule: r, .. }) if *r == rule),
            "{what}: {refused:?}"
        );
    }
}

/// Every key names a step, as `KeyForms` asks of the plans that an engine runs; one with another
/// group does not.
#[test]
fn the_plans_have_known_keys() {
    let check = |d: &DeploymentData| {
        let (ns, t) =
            derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plan's own graph");
        check_key_forms(d, &ns, &t, &mut 0).err()
    };
    let mut d = data();
    assert_eq!(check(&d), None);
    d.plans[0].units[LOOKUP].binding.item_group.linear.constant = 5;
    assert!(matches!(
        check(&d),
        Some(Refusal::Failed {
            rule: Rule::KeyForms,
            ..
        })
    ));
}

/// The token after `t` is the column of the largest number in the table's row `t`.
#[test]
fn the_next_token_is_the_rows_largest() {
    let tiny = deployment().expect("plans");
    let after = [2, 0, 3, 1];
    let mut m = Machine::new(&tiny.data, vec![1], |plan, alloc| tiny.piece(plan, alloc));
    let table: Vec<f32> = after
        .iter()
        .flat_map(|best| (0..4).map(move |c| f32::from(u8::from(c == *best))))
        .collect();
    m.write(
        1,
        tiny.weight_on_host(tiny.weights[0]).expect("the table"),
        &floats(&table),
    );
    m.run(1);
    for (t, best) in after.iter().enumerate() {
        for h in tiny.inbox(0, t as i32) {
            m.write(0, h.buffer, &h.bytes);
        }
        m.run(0);
        assert_eq!(m.word(0, tiny.outbox, 0), *best);
    }
}
