//! **Whether the plan verifier's points rule takes the cut port of an attention with a window as it
//! stands** (`coral_plan_units::points_rule`): each member that the count promises has one point,
//! and the count is never below 0, wherever the facts hold. The rule asks a judge of inequalities
//! and knows no form of a port, so it can be asked today.
//!
//! The port is that of [`crate::window_cells::cut`] under the facts that the attention asks today,
//! and once more with [`rows_behind_low`], the fact that no port has fewer members than
//! none, said outright.
use crate::window_cells::{cut, size, small};
use coral_plan_ir::data::{AffineData, AssertData, ContractData, FrameData, PortData};
use coral_plan_schema::data::*;
use coral_plan_units::kept_points::PointsKept;
use coral_plan_units::wanted_points::PointsWantedData;
use coral_plan_verifier::from_wire::contract_of;
use coral_test_plans::read::ReadPlans;

fn found(f: &FrameData, k: &ContractData, q: &PortData, pre: &Vec<AssertData>) -> bool {
    let loads = coral_plan_units::port_points::loads_of(&q.view.cells);
    let none: Vec<AffineData> = vec![];
    let wanted = PointsWantedData {
        view: &q.view,
        items: &k.items,
        members: &q.members,
        live: &none,
        pin: &q.pin,
        loads: &loads,
        len: q.view.bounds[2].constant.try_into().expect("a length"),
    };
    let mut kept = PointsKept::new();
    let given = kept.given(&f.params, pre);
    kept.ask(&given, &wanted, &mut 0)
}

/// `len[r] - T[r + 1] + T[r] - low[t] >= 0` for each row `t` of each request `r`.
fn rows_behind_low(p: &PortWire) -> AssertWire {
    let to_two = |a: &AffineWire| {
        let mut a = a.clone();
        let all = a.words.iter_mut().flat_map(|(_, w)| &mut w.index.terms);
        all.filter(|(_, v)| *v == VarWire::Dim(3))
            .for_each(|(_, v)| *v = VarWire::Dim(1));
        a
    };
    let pin = p.pin.as_ref().expect("a pin");
    AssertWire::AllHold {
        rank: 2,
        bounds: vec![p.view.bounds[0].clone(), p.view.bounds[3].clone()],
        guards: pin.guards.iter().map(to_two).collect(),
        conclusion: to_two(&p.members),
    }
}

/// What the rule says of each cut port with a window in the plans: as the facts are, and with the
/// one more.
fn asked(plans: &ReadPlans, window: i64) -> Vec<(bool, bool)> {
    let mut all = vec![];
    let d = &plans.built.deployment;
    for (plan, read) in d.plans.iter().zip(&plans.deployment.plans) {
        for u in &plan.units {
            let k = &d.contracts[u.contract.0 as usize];
            for (p, port) in k.inputs.iter().enumerate() {
                if port.pin.is_none() || port.view.rank != 6 || port.members.words.len() != 3 {
                    continue;
                }
                let (old, _) = cut(port, window).expect("the form");
                let mut wire = k.clone();
                wire.events[0].int_pre.push(rows_behind_low(&old));
                wire.inputs[p] = old;
                let data = contract_of(wire);
                let more = &data.events[0].int_pre;
                let today = more[..more.len() - 1].to_vec();
                let q = &data.inputs[p];
                all.push((
                    found(&read.frame, &data, q, &today),
                    found(&read.frame, &data, q, more),
                ));
            }
        }
    }
    all
}

#[test]
fn window_cut_ports_and_the_points_rule() {
    for (window, rows) in [(8, 8), (16, 16), (8, 16)] {
        let plans = small(window, 4, &[size(8, rows)]);
        let said = asked(&plans, window);
        println!("POINTS window {window}, up to {rows} rows: {said:?}");
        assert!(!said.is_empty());
        // The rule takes no port that may have fewer members than none.
        if rows as i64 > window {
            assert!(said.iter().all(|x| !x.0), "{said:?}");
        }
    }
}
