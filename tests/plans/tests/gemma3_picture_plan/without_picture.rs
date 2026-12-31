//! **The plans of the image model for records without a picture**, by the kernels' own contracts.
//! Their attention reads up to the row's own position, while the graph reads whole groups there,
//! and no port names a row by its place. That the row's own step stands at its own position follows
//! from the values of the pages: this record computes the row's keys, and no entry fact names what
//! it computes. Each planted fault takes one part of that away.
//!
//! **The plans are for two GPUs, and each fault is asked twice.** At the units of one GPU it is
//! asked of the whole plan check, which refuses the unit that is wrong. That a row of the step
//! stands at its position is a sentence about names, which the other GPU's units still show in
//! their copy of the tables, so the rule on values has nothing against such a plan. At the units of
//! both GPUs nobody shows it, and the rule on values refuses the read. `values` asks that rule
//! alone, outside of what it requires: that every unit computes what its names say. So its yes is
//! no verdict on a plan.
use crate::places::{own_contract, plans_of, values, Fault, Query};
use coral_planner_lm::plan::PlanRole;
use coral_graph_ir::data::PickData;
use coral_plan_ir::data::{DeploymentData, TargetData, VarData};
use coral_plan_ir::ids::UnitIx;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::values_pieces::CAUSE_LINK_UNSHOWN;
use coral_plan_dataflow::values_in_window::CAUSE_WINDOW_READ_FORM;
use coral_plan_units::port_points::{PORT_NAME, PORT_SHAPE};
use coral_plan_units::unit::{LENGTHS, SHAPE};
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::picture_plan::{model, with_layers, LeafNamed, TextBeside};

/// The port reads the pages: its keys are named by the request that holds the row, coordinate 3.
fn pages(t: &TargetData) -> bool {
    t.pin.is_some()
        && t.group.words.is_empty()
        && matches!(t.group.linear.terms[..], [(1, VarData::Dim(3))])
}

/// The first read of the pages in plan `plan`, and the last unit that computes its value.
fn first_read(d: &DeploymentData, plan: usize) -> Result<Query, String> {
    let units = &d.plans[plan].units;
    let reads = |u: usize| {
        units[u]
            .binding
            .inputs
            .iter()
            .position(pages)
            .map(|port| (u, port))
    };
    let (unit, port) = (0..units.len())
        .find_map(reads)
        .ok_or(format!("plan {plan} reads no page"))?;
    let n = &units[unit].binding.inputs[port].node;
    let makes = |u: usize| {
        let nodes = &units[u].binding.body_nodes;
        nodes
            .iter()
            .position(|m| (m.base.0, m.sub) == (n.base.0, n.sub))
            .map(|bi| (u, bi))
    };
    let from = (0..units.len())
        .rev()
        .find_map(makes)
        .ok_or(format!("plan {plan}: nobody computes the keys"))?;
    Ok(Query {
        plan,
        unit,
        port,
        from,
    })
}

/// Every unit that computes something the reader of `q` takes from the pages: the keys come from
/// one, the values may come from another, and each alone says where the row's own step stands.
fn makers(d: &DeploymentData, q: Query) -> Vec<usize> {
    let units = &d.plans[q.plan].units;
    let read: Vec<_> = units[q.unit]
        .binding
        .inputs
        .iter()
        .filter(|t| pages(t))
        .map(|t| (t.node.base.0, t.node.sub))
        .collect();
    let makes = |u: &usize| {
        units[*u]
            .binding
            .body_nodes
            .iter()
            .any(|m| read.contains(&(m.base.0, m.sub)))
    };
    (0..units.len()).filter(makes).collect()
}

fn built() -> Result<DeploymentData, String> {
    let d = plans_of(|r| matches!(r, PlanRole::Serving(_)))?;
    assert!(!d.plans.is_empty());
    Ok(d)
}

/// The plans as they are built: every read of the pages has its values.
#[test]
fn each_read_of_a_record_without_a_picture_has_its_values() -> Result<(), String> {
    let d = built()?;
    let q = first_read(&d, 0)?;
    println!(
        "{} plans without a picture, the first read {q:?}, computed by {:?}",
        d.plans.len(),
        makers(&d, q)
    );
    let said = values(&d);
    assert!(said.is_ok(), "{said:?}");
    Ok(())
}

/// The planted faults, each at a read of the pages or at every unit of its GPU that computes what
/// it reads.
const FAULTS: [Fault; 6] = [
    (
        "the units that compute the keys and the values have their items one row on",
        |d, q| {
            for u in makers(d, q) {
                d.plans[q.plan].units[u].binding.item_index.linear.constant += 1;
            }
        },
    ),
    (
        "the units that compute the keys and the values have items that are no rows",
        |d, q| {
            for u in makers(d, q) {
                d.plans[q.plan].units[u].binding.item_group.linear.constant -= 1;
            }
        },
    ),
    (
        "the last row's keys and values are computed by nobody",
        |d, q| {
            for u in makers(d, q) {
                let k = own_contract(d, q, u);
                d.contracts[k].items.linear.constant -= 1;
            }
        },
    ),
    (NAMED_ON, |d, q| {
        d.plans[q.plan].units[q.unit].binding.inputs[q.port]
            .index
            .linear
            .constant += 1;
    }),
    ("the unit's items are the next rows", |d, q| {
        d.plans[q.plan].units[q.unit]
            .binding
            .item_index
            .linear
            .constant += 1;
    }),
    (NO_ELEMENT, |d, q| {
        let k = own_contract(d, q, q.unit);
        let inputs = &d.plans[q.plan].units[q.unit].binding.inputs;
        let paged: Vec<_> = (0..inputs.len()).filter(|i| pages(&inputs[*i])).collect();
        assert_eq!(paged.len(), 2, "the keys and the values");
        for i in paged {
            let of = &mut d.contracts[k].inputs[i].view.bounds[2];
            of.terms.clear();
            of.constant = 0;
        }
    }),
];

/// The one fault that the rule on values refuses for the read's own form.
const NAMED_ON: &str = "the keys are named one position on";
/// It has no point, so it needs no source. But an entry fact names nothing there, so nothing says
/// where the row's own step is not: what the plan leaves in the pages, which goes by the link of
/// that unit, is refused.
const NO_ELEMENT: &str = "the read has no element";

/// What the whole plan check says of each of [`FAULTS`] at one GPU: the cause, and whether it
/// stands at a unit that computes the keys, or else at the reader, and at which port.
const AT_ONE: [(&str, bool, bool); 6] = [
    (SHAPE, true, false),
    (SHAPE, true, false),
    (LENGTHS, true, false),
    (PORT_NAME, false, true),
    (SHAPE, false, false),
    (PORT_SHAPE, false, true),
];

/// The reads of the same keys, one on each GPU, the one of `q` first.
fn on_both(d: &DeploymentData, q: Query) -> Result<[Query; 2], String> {
    let units = &d.plans[q.plan].units;
    let of = |q: &Query| &units[q.unit].binding.inputs[q.port].node;
    let other = (0..units.len())
        .flat_map(|unit| {
            (0..units[unit].binding.inputs.len()).map(move |port| Query { unit, port, ..q })
        })
        .find(|o| {
            let t = &units[o.unit].binding.inputs[o.port];
            pages(t) && t.node.base.0 == of(&q).base.0 && t.node.sub != of(&q).sub
        });
    let other = other.ok_or("the other GPU does not read these keys")?;
    assert_ne!(units[q.unit].stream.0, units[other.unit].stream.0);
    Ok([q, other])
}

/// **Each fault at the units of one GPU is refused by the whole plan check**, at the unit that is
/// wrong and for what is wrong with it. The plans as they are built pass first.
#[test]
fn a_unit_with_another_rows_name_is_refused_by_the_whole_check() -> Result<(), String> {
    let honest = plans_of(|_| true)?;
    let model = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?
    .data();
    let whole = |d: &DeploymentData| verify_plan::<LmLibrary>(&model, d).err();
    assert!(whole(&honest).is_none(), "{:?}", whole(&honest));
    let q = first_read(&honest, 0)?;
    let first_maker = makers(&honest, q)[0];
    for ((what, plant), (wants, maker, port)) in FAULTS.iter().zip(AT_ONE) {
        let mut d = honest.clone();
        plant(&mut d, q);
        let said = whole(&d);
        println!("{what}: {said:?}");
        let unit = if maker { first_maker } else { q.unit };
        let here = matches!(&said, Some(Refusal::Failed { rule: Rule::Bindings, cause, site, .. })
            if *cause == wants
                && site.plan == Some(q.plan as u64)
                && site.unit == Some(UnitIx(unit as u64))
                && site.port == port.then_some(q.port as u64));
        assert!(
            here,
            "{what}, wanted at unit {unit}: {wants}; said: {said:?}"
        );
    }
    Ok(())
}

/// **Each fault at the units of both GPUs leaves nobody who shows where the row stands**, and the
/// rule on values refuses the read.
#[test]
fn a_row_that_may_stand_elsewhere_is_refused() -> Result<(), String> {
    let mut honest = built()?;
    honest.plans.truncate(1);
    let q = first_read(&honest, 0)?;
    // The graph reads whole groups there: else the link would be shown as a text model's is, and
    // the faults would say nothing of this one.
    let mut inputs = honest.reference_graph.nodes.iter().flat_map(|n| &n.inputs);
    assert!(
        inputs.any(|x| matches!(x.pick, PickData::Group) && x.lo == 0),
        "the graph reads no group"
    );
    let said = values(&honest);
    assert!(said.is_ok(), "{said:?}");
    let both = on_both(&honest, q)?;
    for (what, plant) in FAULTS {
        let mut d = honest.clone();
        both.iter().for_each(|q| plant(&mut d, *q));
        let said = values(&d);
        println!("{what}: {said:?}");
        // Keys that are named otherwise are no read through a window at all; the other faults leave
        // the read as it is and take its link. A read of no element is taken itself, and what the
        // plan leaves in the pages is refused.
        let wants = if what == NAMED_ON {
            CAUSE_WINDOW_READ_FORM
        } else {
            CAUSE_LINK_UNSHOWN
        };
        let (unit, port) = if what == NO_ELEMENT {
            (None, None)
        } else {
            (Some(UnitIx(q.unit as u64)), Some(q.port as u64))
        };
        let here = matches!(&said, Err(Refusal::Failed { rule: Rule::ReachingDefs, cause, site, .. })
            if *cause == wants
                && site.plan == Some(0)
                && site.unit == unit
                && (unit.is_none() || site.port == port));
        assert!(here, "{what}, wanted at {unit:?}: {wants}; said: {said:?}");
    }
    Ok(())
}
