//! Every attention unit of the real Llama 3.1 8B plans ties its rows' two names together:
//! `(-2, t)`, the row in the step's record, and `(s, position)`, the place in the request
//! (`own_name::link_at_unit_x`). A link with another position, another table or another row name is
//! refused, and so is a unit whose graph window does not start at the row's own step.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_ir::data::*;
use coral_graph_rewrites::derived::{derive_expansions, NodesData};
use coral_graph_rewrites::places::Places;
use coral_plan_dataflow::own_name::link_at_unit_x;
use coral_plan_dataflow::own_name_end::{link_at_end_x, link_own_x};
use coral_plan_units::paged_read::TableAt;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_dataflow::reach_values::NameLinkData;
use coral_plan_dataflow::values_index::build_index;
use coral_plan_units::read_check::find_read;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_spec::model::value::WordKindData;
use std::sync::Arc;

/// A copy of the plans on `gpus` GPUs, one or two, for a test to change.
fn deployment(gpus: u64) -> DeploymentData {
    crate::plans(gpus).expect("the plans").deployment.clone()
}

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(linear: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
    AffineData { linear, words }
}

/// Entry `s + more` of table `t`, at the point `(row, s)`.
fn entry(t: TableAt, more: i64) -> WordData {
    WordData {
        buffer: BufferIx(t.buf),
        index: lin(t.at + more, vec![(1, VarData::Dim(1))]),
        kind: WordKindData::I32,
    }
}

/// The link of a read with query starts `b`, lengths `lens`, live rows `rows` and live requests
/// `s`.
fn link(b: TableAt, lens: TableAt, rows: u64, s: u64) -> NameLinkData {
    let row = |c, k| lin(c, vec![(k, VarData::Dim(0))]);
    let live = |p| lin(0, vec![(1, VarData::Param(ParamIx(p)))]);
    NameLinkData {
        bounds: vec![live(rows), live(s)],
        guards: vec![
            aff(row(0, 1), vec![(-1, entry(b, 0))]),
            aff(row(-1, -1), vec![(1, entry(b, 1))]),
        ],
        from: (aff(lin(-2, vec![]), vec![]), aff(row(0, 1), vec![])),
        to: (
            aff(lin(0, vec![(1, VarData::Dim(1))]), vec![]),
            aff(row(0, 1), vec![(1, entry(lens, 0)), (-1, entry(b, 1))]),
        ),
    }
}

/// The attention units of `d` with their links: (plan, unit, link).
fn attention(d: &DeploymentData) -> Vec<(usize, usize, NameLinkData)> {
    let mut all = vec![];
    for (q, p) in d.plans.iter().enumerate() {
        for (u, unit) in p.units.iter().enumerate() {
            let k = &d.contracts[unit.contract.0 as usize];
            if let Some(port) = k.inputs.iter().find(|p| p.pin.is_some()) {
                let x = find_read(
                    port,
                    &k.items,
                    &k.events[0].int_pre,
                    &p.frame.params,
                    &mut 0,
                )
                .expect("a paged read");
                all.push((q, u, link(x.b, x.lens, x.token_count_param, x.s)));
            }
        }
    }
    all
}

fn nodes(d: &DeploymentData) -> NodesData {
    derive_expansions(&d.reference_graph, &d.cert, &mut 0)
        .expect("the derived graph")
        .0
}

fn accepts(d: &DeploymentData, ns: &NodesData, at: &(usize, usize, NameLinkData)) -> bool {
    link_at_unit_x(d, ns, at.0, at.1, &at.2, &mut 0)
}

#[test]
fn every_attention_unit_ties_the_two_names() {
    for (gpus, units) in [(1, 992), (2, 2112)] {
        let d = deployment(gpus);
        let ns = nodes(&d);
        let all = attention(&d);
        assert_eq!(all.len(), units, "attention units on {gpus} GPUs");
        for at in &all {
            assert!(
                accepts(&d, &ns, at),
                "plan {} unit {} on {gpus} GPUs",
                at.0,
                at.1
            );
        }
    }
}

#[test]
fn another_name_is_refused() {
    let d = deployment(1);
    let ns = nodes(&d);
    let first = || attention(&d).swap_remove(0);
    assert!(accepts(&d, &ns, &first()));
    let edits: [fn(&mut NameLinkData); 5] = [
        // The next position; the next request's length; the row's own name one further; group -1; a
        // guard that lets the row after the request pass.
        |l| l.to.1.linear.constant = 1,
        |l| l.to.1.words[0].1.index.constant += 1,
        |l| l.from.1.linear.constant = 1,
        |l| l.from.0.linear.constant = -1,
        |l| l.guards[1].linear.constant = 0,
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut at = first();
        edit(&mut at.2);
        assert!(!accepts(&d, &ns, &at), "edit {i}");
    }
}

#[test]
fn a_window_that_does_not_start_at_the_own_step_is_refused() {
    let d = deployment(1);
    let mut ns = nodes(&d);
    let at = attention(&d).swap_remove(0);
    let unit = &d.plans[at.0].units[at.1];
    for n in &unit.binding.body_nodes {
        let subs = &mut ns.expansions[n.base.0 as usize].subs;
        let mut all: Vec<_> = (0..subs.len())
            .map(|i| subs.get(i).expect("a place").clone())
            .collect();
        let row = all[n.sub as usize].as_mut().expect("a node");
        row.inputs.iter_mut().for_each(|i| i.lo += 1);
        *subs = Places::of(all, None);
    }
    assert!(!accepts(&d, &ns, &at));
}

/// The link of each rank's tables, as the first attention unit that uses them has it, holds at the
/// plan's end, in every plan with attention.
#[test]
fn every_plan_with_attention_ties_the_two_names_at_its_end() {
    for (gpus, plans_with) in [(1, 31), (2, 33)] {
        let d = deployment(gpus);
        let ns = nodes(&d);
        let mut seen = std::collections::BTreeSet::new();
        for (q, _, l) in attention(&d) {
            // One link a table of starts: two ranks have two.
            let table = l.guards[0].words[0].1.buffer.0;
            if seen.insert((q, table)) {
                assert!(
                    link_at_end_x(&d, &ns, q, &None, &l, &mut 0),
                    "plan {q}, tables in buffer {table}, on {gpus} GPUs"
                );
            }
        }
        assert_eq!(seen.len() as u64, plans_with * gpus);
    }
}

/// A plan's index keeps what was said of each link at the end: asked again, in any order, it says
/// what the units say, and a kept yes is for its own link only.
#[test]
fn a_link_asked_again_has_the_answer_that_the_units_give() {
    let d = deployment(1);
    let ns = nodes(&d);
    let (q, _, l) = attention(&d)
        .into_iter()
        .find(|a| a.0 == 0)
        .expect("an attention unit");
    type Edit = fn(&mut NameLinkData);
    let edits: [Edit; 6] = [
        |l| l.bounds[0].constant += 1,
        |l| l.guards[1].linear.constant -= 1,
        |l| l.from.0.linear.constant -= 1,
        |l| l.from.1.linear.constant += 1,
        |l| l.to.0.linear.constant += 1,
        |l| l.to.1.linear.constant += 1,
    ];
    let copy = |l: &NameLinkData| NameLinkData {
        bounds: l.bounds.clone(),
        guards: l.guards.clone(),
        from: l.from.clone(),
        to: l.to.clone(),
    };
    let mut links = vec![(copy(&l), true)];
    links.extend(edits.map(|edit| {
        let mut other = copy(&l);
        edit(&mut other);
        (other, false)
    }));
    for back in [false, true] {
        let index = build_index(&d, q, &Arc::new(SharedAnswers::new()), &mut 0);
        assert!(index.is_some());
        let mut order: Vec<_> = links.iter().chain(&links).collect();
        if back {
            order.reverse();
        }
        for (i, (link, holds)) in order.into_iter().enumerate() {
            let ask = |ix| link_at_end_x(&d, &ns, q, ix, link, &mut 0);
            assert_eq!((ask(&index), ask(&None)), (*holds, *holds), "question {i}");
        }
    }
}

#[test]
fn a_table_written_after_the_last_attention_unit_is_refused() {
    let mut d = deployment(1);
    let ns = nodes(&d);
    let (q, u, l) = attention(&d)
        .into_iter()
        .rfind(|a| a.0 == 0)
        .expect("an attention unit");
    assert!(link_at_end_x(&d, &ns, q, &None, &l, &mut 0));
    // The unit that filled the tables runs once more, after the last attention unit.
    let table = l.guards[0].words[0].1.buffer.0;
    let writes = |c: usize| {
        let events = &d.contracts[c].events;
        events
            .iter()
            .flat_map(|e| &e.writes)
            .flat_map(|v| &v.write_units)
            .any(|w| w.buffer.0 == table)
    };
    let fill = d.plans[q]
        .units
        .iter()
        .position(|x| writes(x.contract.0 as usize))
        .expect("the upload");
    let contract = d.plans[q].units[fill].contract;
    d.plans[q].units[u + 1].contract = contract;
    assert!(!link_at_end_x(&d, &ns, q, &None, &l, &mut 0));
}

/// A unit that reads no single row gives no link. It has the one of the plan's end, if nothing from
/// it on writes the tables.
#[test]
fn a_unit_without_a_link_of_its_own_has_the_one_of_the_end() {
    let mut d = deployment(1);
    let ns = nodes(&d);
    let (q, u, l) = attention(&d)
        .into_iter()
        .find(|a| a.0 == 0)
        .expect("an attention unit");
    assert!(
        !link_at_unit_x(&d, &ns, q, u + 1, &l, &mut 0),
        "the unit behind it reads no pool"
    );
    assert!(link_own_x(&d, &ns, q, &None, u + 1, &l, &mut 0));
    // Before the upload the tables have what the step before left there.
    let table = l.guards[0].words[0].1.buffer.0;
    let writes = |c: usize| {
        let events = &d.contracts[c].events;
        events
            .iter()
            .flat_map(|e| &e.writes)
            .flat_map(|v| &v.write_units)
            .any(|w| w.buffer.0 == table)
    };
    let fill = d.plans[q]
        .units
        .iter()
        .position(|x| writes(x.contract.0 as usize))
        .expect("the upload");
    assert!(fill < u && !link_own_x(&d, &ns, q, &None, fill, &l, &mut 0));
    // The last unit of the plan runs the upload once more.
    let contract = d.plans[q].units[fill].contract;
    let last = d.plans[q].units.len() - 1;
    let was = std::mem::replace(&mut d.plans[q].units[last].contract, contract);
    assert!(!link_own_x(&d, &ns, q, &None, u + 1, &l, &mut 0));
    d.plans[q].units[last].contract = was;
    // It runs once more after the unit: the end's tables are others than the unit's, though the
    // units after it give their link.
    d.plans[q].units[u + 2].contract = contract;
    assert!(link_at_end_x(&d, &ns, q, &None, &l, &mut 0));
    assert!(!link_own_x(&d, &ns, q, &None, u + 1, &l, &mut 0));
    assert!(link_own_x(&d, &ns, q, &None, u + 3, &l, &mut 0));
}
