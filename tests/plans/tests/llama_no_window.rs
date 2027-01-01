//! **No operand of Llama's plans on `tpu` and on `tpu-v6e` goes on from a window**
//! (`coral_lowering_stablehlo::checked::first_member::no_window`), asked of the contract of each
//! unit of the plans of a start. So the condition by which a unit's promise leaves out a row
//! through a window (`numbers_before_first`) leaves out nothing of these, in any run: that is what
//! a yes of `no_window` is proved to say.
#![allow(
    clippy::expect_used,
    clippy::print_stdout,
    reason = "a test: it fails loudly, and its counts are a part of its result"
)]
use coral_llama31_tpu::{tpu, tpu_v6e};
use coral_lowering_stablehlo::checked::first_member::no_window;
use coral_plan_schema::data::{AffineWire, ContractWire, DeploymentWire, OperandWire};
use coral_server_startup::{Application, Options};
use coral_test_plans::llama::EIGHT_B;
use std::collections::BTreeSet;

/// The plans of the target's start, of the published configuration, without an option.
fn deployment(target: &Application) -> DeploymentWire {
    let options = Options::default();
    let sizing = target.sizing(EIGHT_B.as_bytes(), &options, None);
    let (_, plans) = sizing.and_then(|s| s.sized(&[])).expect("a start's plans");
    plans.deployment
}

/// The ports that operands of the contract go on from.
fn goes_on_from(c: &ContractWire) -> BTreeSet<usize> {
    let of = |a: &OperandWire| match a {
        OperandWire::Extended { init, .. } => usize::try_from(*init).ok(),
        _ => None,
    };
    c.body.iter().flat_map(|b| &b.args).filter_map(of).collect()
}

/// The contract with `change` made to each guard of those ports.
fn with(c: &ContractWire, change: impl Fn(&mut Vec<AffineWire>)) -> ContractWire {
    let mut c = c.clone();
    for p in goes_on_from(&c) {
        change(&mut c.inputs[p].view.guards);
    }
    c
}

/// `on_ports`: how many of the units have an attention that goes on from a port with rows of its
/// own unit. Each unit is asked by its contract, and each contract that goes on from a port once
/// more with its guards gone, and with a word of a table in each guard, as a window has `low[t]`
/// there.
fn has_no_window(target: &Application, on_ports: usize) {
    let d = deployment(target);
    let units = d.plans.iter().flat_map(|p| &p.units);
    let units: Vec<_> = units.map(|u| &d.contracts[u.contract.0 as usize]).collect();
    let on: Vec<_> = units
        .iter()
        .filter(|c| !goes_on_from(c).is_empty())
        .collect();
    let ports: usize = on.iter().map(|c| goes_on_from(c).len()).sum();
    let without = units.iter().filter(|c| no_window(c)).count();
    println!(
        "{without} of {} units have no window; {} of them go on from {ports} ports",
        units.len(),
        on.len()
    );
    assert_eq!(on.len(), on_ports, "units that go on from a port");
    assert_eq!(without, units.len());

    let mut refused = [0, 0];
    for c in &on {
        let words = c.inputs.iter().flat_map(|p| &p.view.guards);
        let word = words.flat_map(|g| &g.words).next().expect("a table's word");
        let planted = [
            with(c, Vec::clear),
            with(c, |guards| {
                for g in guards {
                    g.words.push(word.clone());
                }
            }),
        ];
        for (n, lie) in refused.iter_mut().zip(&planted) {
            *n += usize::from(!no_window(lie));
        }
    }
    assert_eq!(refused, [on.len(); 2], "a window that is not told");
}

/// A unit has one layer here, and each attention reads the pages alone (`Merging::ONE_LAYER`): no
/// operand goes on from a port, so there is nothing to plant a window in.
#[test]
fn no_operand_of_tpu_goes_on_from_a_window() {
    has_no_window(&tpu(), 0);
}

/// Each step is one unit, whose attentions go on with its own rows: one for each step size, of the
/// drawn and of the greedy steps.
#[test]
fn no_operand_of_tpu_v6e_goes_on_from_a_window() {
    has_no_window(&tpu_v6e(), 20);
}
