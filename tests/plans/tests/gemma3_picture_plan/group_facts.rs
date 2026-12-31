//! **The checks of a whole group's read, asked with the facts of the contracts that serve it.** The
//! tests of `coral-plan-units` and `coral-plan-dataflow` write the port and its facts by hand, in
//! the order in which the check looks for them, so they pass whatever a contract says. Here both
//! come from the built plans of a text that reads pictures: `uattn_group` over the whole request
//! and `uattn_group_slid` over a window, as the contract language writes them and as the builder
//! binds them.
use std::sync::Arc;
use coral_plan_ir::each_part::Sequential;
use coral_test_plans::libraries::LmRule;
use coral_oracle::views::ends_by_a_table;
use coral_graph_ir::data::{InputData, NodeIdData};
use coral_plan_ir::data::{AssertData, ContractData, DeploymentData, LinearData};
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::refusal::{Refusal, Site};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_units::group_read::{find_group, GROUP_LEAST, GROUP_LENGTHS, GROUP_MOST, GROUP_OWN};
use coral_plan_units::read_check::{READ_FIRST, READ_LAST, READ_TOKENS};
use coral_plan_units::paged_read::READ_STARTS;
use coral_plan_units::window_read_check::{
    WINDOW_READ_COUNTED, WINDOW_READ_FIRST, WINDOW_READ_FITS, WINDOW_READ_LEFT,
    WINDOW_READ_LONGEST, WINDOW_READ_LOW,
};
use coral_plan_units::unit::{check_unit, StartAnswers, UnitTables};
use coral_plan_units::window_stages::{check_windows_held, SourceNotHeld};
use coral_plan_dataflow::values::check_values;
use coral_plan_dataflow::values_src::CAUSE_READ_OUTSIDE;
use coral_plan_dataflow::values_of_group::{ends_at_group, CAUSE_GROUP_READ_FORM};
use coral_plan_schema::data::{AssertWire, DeploymentWire, ProofHintWire};
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside, WITH_PICTURES};
use coral_planner_lm::plan::PlanRole;
use std::collections::BTreeSet;

/// The most positions that a row reads: of the attention over a window of 1,024 with groups of 256,
/// and of the one over the whole request.
const READS: [i64; 2] = [1279, 131_072];

/// What the value rules say of a unit when a fact is gone that they read a group's form by.
const STANDS_ON: [&str; 14] = [
    READ_STARTS,
    READ_FIRST,
    READ_LAST,
    READ_TOKENS,
    WINDOW_READ_LONGEST,
    WINDOW_READ_FIRST,
    WINDOW_READ_LOW,
    WINDOW_READ_FITS,
    WINDOW_READ_COUNTED,
    WINDOW_READ_LEFT,
    GROUP_OWN,
    GROUP_LENGTHS,
    GROUP_MOST,
    GROUP_LEAST,
];

/// The deployment of two layers of the text, one over the whole request and one over a window, and
/// its plans for a record with a picture.
fn built() -> Result<(DeploymentData, Vec<usize>), String> {
    let p = plans(
        &model(
            &with_layers(2, 2)?,
            TextBeside::ReadsPictures,
            LeafNamed::Named,
        )?,
        PAGES,
    )?;
    let using = (0..p.plans.len())
        .filter(|q| matches!(p.plans[*q].role, PlanRole::Using(_)))
        .collect();
    Ok((p.deployment, using))
}

/// The most positions that a row reads at the ports of `k` that read a group.
fn groups(k: &ContractData) -> Vec<i64> {
    k.inputs
        .iter()
        .filter(|p| ends_at_group(&p.view))
        .map(|p| p.view.bounds[1].constant)
        .collect()
}

/// The units of plan `q` that read a group.
fn units(d: &DeploymentData, q: usize) -> Vec<usize> {
    let of = &d.plans[q].units;
    (0..of.len())
        .filter(|u| !groups(&d.contracts[of[*u].contract.0 as usize]).is_empty())
        .collect()
}

/// One unit for each of [`READS`], in plan `q`.
fn one_of_each(d: &DeploymentData, q: usize) -> Vec<usize> {
    let reads = |u: &usize| groups(&d.contracts[d.plans[q].units[*u].contract.0 as usize])[0];
    READS
        .iter()
        .map(|n| {
            units(d, q)
                .into_iter()
                .find(|u| reads(u) == *n)
                .expect("a unit of each")
        })
        .collect()
}

/// **`coral-oracle` and the plan verifier agree on which ports read a group**, on every input of
/// every contract of the deployment: the oracle's own look at the member count (`ends_by_a_table`)
/// and the plan verifier's at the port (`ends_at_group`).
#[test]
fn the_tester_knows_the_reads_of_a_group() -> Result<(), String> {
    let (d, _) = built()?;
    let ports: Vec<_> = d.contracts.iter().flat_map(|k| &k.inputs).collect();
    let told: Vec<_> = ports
        .iter()
        .map(|p| (ends_by_a_table(p), ends_at_group(&p.view)))
        .collect();
    let [both, neither] = [true, false].map(|x| told.iter().filter(|t| **t == (x, x)).count());
    println!("{both} ports read a group, {neither} do not");
    assert_eq!(both + neither, ports.len());
    assert!(both > 0 && neither > 0);
    Ok(())
}

fn cause(r: Result<(), Refusal>) -> Option<&'static str> {
    match r.err()? {
        Refusal::Failed { cause, .. } => Some(cause),
        other => panic!("{other:?}"),
    }
}

/// Why the value rules read no group off a port of the unit that ends at one.
fn read_off(d: &DeploymentData, q: usize, u: usize) -> Option<&'static str> {
    let (plan, unit) = (&d.plans[q], &d.plans[q].units[u]);
    let k = &d.contracts[unit.contract.0 as usize];
    let (pre, ps) = (&k.events[0].int_pre, &plan.frame.params);
    k.inputs
        .iter()
        .zip(&unit.binding.inputs)
        .filter(|(p, _)| ends_at_group(&p.view))
        .find_map(|(p, t)| find_group(p, t, &k.items, pre, ps, &mut 0).err())
}

/// What the check of unit `u` of plan `q` says, by the graph that runs.
fn asked(d: &DeploymentData, q: usize, u: usize) -> Option<&'static str> {
    let (nodes, lens) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the derived graph");
    let (plan, unit) = (&d.plans[q], &d.plans[q].units[u]);
    let tables = UnitTables {
        nodes: &nodes,
        kinds: &d.reference_graph.kinds,
        lens: &lens,
        frame: &plan.frame,
    };
    cause(check_unit(
        &tables,
        &d.contracts[unit.contract.0 as usize],
        &unit.binding,
        Site::none(),
        &mut StartAnswers::new(),
        &mut 0,
    ))
}

/// `d` without fact `i` of contract `c`, nor the source that each unit of that contract gives it.
fn without(d: &DeploymentData, c: usize, i: usize) -> DeploymentData {
    let mut d = d.clone();
    d.contracts[c].events[0].int_pre.remove(i);
    for u in d
        .plans
        .iter_mut()
        .flat_map(|p| &mut p.units)
        .filter(|u| u.contract.0 as usize == c)
    {
        u.int_srcs[0].srcs.remove(i);
    }
    d
}

/// **Every unit that reads a group is taken**, in every plan for a record with a picture: two
/// layers on two cards, each by its keys and its values.
#[test]
fn the_units_that_read_a_group_are_taken() -> Result<(), String> {
    let (d, using) = built()?;
    assert_eq!(using.len(), WITH_PICTURES.len());
    for q in using {
        let of = units(&d, q);
        let reads: Vec<Vec<i64>> = of
            .iter()
            .map(|u| groups(&d.contracts[d.plans[q].units[*u].contract.0 as usize]))
            .collect();
        println!("plan {q}: units {of:?} read {reads:?} positions at most");
        assert_eq!(of.len(), 4);
        assert!(
            reads.iter().all(|r| r.len() == 2 && r[0] == r[1]),
            "{reads:?}"
        );
        assert_eq!(
            reads.iter().map(|r| r[0]).collect::<BTreeSet<_>>(),
            BTreeSet::from(READS)
        );
        for u in of {
            assert_eq!(asked(&d, q, u), None, "plan {q}, unit {u}");
        }
    }
    Ok(())
}

/// The check reads those facts and no made-up ones: without one that it stands on it refuses, by
/// that fact's name, and each name comes up. The other facts of a contract are the kernel's.
#[test]
fn a_unit_without_a_fact_of_its_group_is_refused() -> Result<(), String> {
    let (d, using) = built()?;
    for u in one_of_each(&d, using[0]) {
        let c = d.plans[using[0]].units[u].contract.0 as usize;
        let facts = d.contracts[c].events[0].int_pre.len();
        let causes: BTreeSet<_> = (0..facts)
            .filter_map(|i| read_off(&without(&d, c, i), using[0], u))
            .collect();
        assert_eq!(causes, BTreeSet::from(STANDS_ON), "unit {u}, {facts} facts");
    }
    Ok(())
}

/// The fault that the hand-made facts hid: the end of a group within the request's length, with its
/// two words the other way round. The check compares a fact word by word, in the contract's order.
#[test]
fn a_fact_with_its_words_exchanged_is_refused() -> Result<(), String> {
    let (d, using) = built()?;
    for u in one_of_each(&d, using[0]) {
        let c = d.plans[using[0]].units[u].contract.0 as usize;
        let gone = |i: &usize| read_off(&without(&d, c, *i), using[0], u) == Some(GROUP_LENGTHS);
        let at: Vec<usize> = (0..d.contracts[c].events[0].int_pre.len())
            .filter(gone)
            .collect();
        assert_eq!(at.len(), 1, "one fact ties the two");
        let mut d = d.clone();
        let AssertData::AllHold { conclusion, .. } = &mut d.contracts[c].events[0].int_pre[at[0]]
        else {
            panic!("a fact about each row")
        };
        assert_eq!(
            conclusion.words.iter().map(|w| w.0).collect::<Vec<_>>(),
            [1, -1]
        );
        conclusion.words.swap(0, 1);
        assert_eq!(read_off(&d, using[0], u), Some(GROUP_LENGTHS));
    }
    Ok(())
}

/// Prints the read that the values' check refuses, as the builder wrote it: the port and its name,
/// the plan's hint for it, and what plan `q` starts with of that value.
fn tell(all: &DeploymentWire, q: usize, why: &Refusal) {
    println!("REFUSED: {why:?}");
    let Refusal::Failed {
        site:
            Site {
                unit: Some(u),
                port: Some(port),
                ..
            },
        ..
    } = why
    else {
        return;
    };
    let (plan, port) = (&all.plans[q], *port);
    let unit = &plan.units[u.0 as usize];
    let name = &unit.binding.inputs[port as usize];
    println!(
        "the port: {:?}\nits name: {name:?}",
        all.contracts[unit.contract.0 as usize].inputs[port as usize]
    );
    let ours = |h: &&ProofHintWire| {
        let ProofHintWire::Pieces { unit, port: p, .. } = h;
        (unit.map(|x| x.0), *p) == (Some(u.0), port)
    };
    println!("its hint: {:?}", plan.hints.iter().find(ours));
    for (i, a) in plan.entry.iter().enumerate() {
        if matches!(a, AssertWire::Stores { target, .. } if target.node.base == name.node.base) {
            println!("entry fact {i}: {a:?}");
        }
    }
}

/// **The values that a group reads are found**, in a plan for a record with a picture, and not
/// without one of the seven facts by which the group's last row speaks for each of its rows.
#[test]
#[allow(
    clippy::result_large_err,
    reason = "a test: the check returns the crate's Refusal"
)]
fn the_values_of_a_group_are_found_by_its_seven_facts() -> Result<(), String> {
    let p = plans(
        &model(
            &with_layers(2, 2)?,
            TextBeside::ReadsPictures,
            LeafNamed::Named,
        )?,
        PAGES,
    )?;
    let q = p
        .plans
        .iter()
        .position(|o| matches!(o.role, PlanRole::Using(_)))
        .ok_or("no plan")?;
    let (all, mut d) = (p.built.deployment, p.deployment);
    d.plans = vec![d.plans.swap_remove(q)];
    let found = |d: &DeploymentData| {
        let (nodes, _) =
            derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the derived graph");
        check_values(d, &Arc::new(nodes), &Sequential, &mut 0)
    };
    let whole = found(&d);
    if let Err(why) = &whole {
        tell(&all, q, why);
    }
    assert_eq!(cause(whole), None);
    let found = |d: &DeploymentData| cause(found(d));
    for u in one_of_each(&d, 0) {
        let c = d.plans[0].units[u].contract.0 as usize;
        let facts = d.contracts[c].events[0].int_pre.len();
        // The unit's query comes first, and its source asks for most of the seven too: a query
        // without a point needs none, so the pages are asked alone.
        let mut pages = d.clone();
        for port in pages.contracts[c]
            .inputs
            .iter_mut()
            .filter(|p| !ends_at_group(&p.view))
        {
            port.view.bounds[0] = LinearData {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            };
        }
        assert_eq!(found(&pages), None, "unit {u}, the pages alone");
        let seven: Vec<usize> = (0..facts)
            .filter(|i| found(&without(&pages, c, *i)) == Some(CAUSE_GROUP_READ_FORM))
            .collect();
        assert_eq!(seven.len(), 7, "unit {u}, {facts} facts: {seven:?}");
        assert!(
            seven.iter().all(|i| found(&without(&d, c, *i)).is_some()),
            "unit {u}: {seven:?}"
        );
    }
    Ok(())
}

/// The last unit that a row may read a picture in, as the entry facts and the first operator's
/// ports say it, is that of the store: one more is refused, in the facts alone and in both, since
/// the unit after the store would lie outside its buffer; and one less in the facts alone, since
/// they would then leave out rows that a port reads.
#[test]
fn a_picture_after_the_store_has_no_source() -> Result<(), String> {
    let (mut honest, using) = built()?;
    honest.plans = vec![honest.plans.swap_remove(using[0])];
    let aux_inputs = |group: i64| group <= -5;
    let said = |by: i64, port_too: bool| {
        let mut d = honest.clone();
        let mut changed = [0, 0];
        for a in &mut d.plans[0].entry {
            if let AssertData::Stores { view, target } = a {
                if aux_inputs(target.group.linear.constant) {
                    view.guards[2].linear.constant += by;
                    changed[0] += 1;
                }
            }
        }
        for u in d.plans[0].units.iter().filter(|_| port_too) {
            let ports = &mut d.contracts[u.contract.0 as usize].inputs;
            for (port, name) in ports.iter_mut().zip(&u.binding.inputs) {
                if aux_inputs(name.group.linear.constant) {
                    port.view.guards[2].linear.constant += by;
                    changed[1] += 1;
                }
            }
        }
        assert_eq!(
            changed,
            [2, if port_too { 2 } else { 0 }],
            "one place a card"
        );
        let (nodes, _) =
            derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the derived graph");
        cause(check_values(&d, &Arc::new(nodes), &Sequential, &mut 0))
    };
    assert_eq!(said(0, true), None);
    assert_eq!(
        [said(1, false), said(1, true)],
        [Some(CAUSE_READ_OUTSIDE); 2]
    );
    let less = said(-1, false);
    assert!(
        less.is_some_and(|why| why != CAUSE_READ_OUTSIDE),
        "{less:?}"
    );
    Ok(())
}

/// **What a row reads of its picture is held by the step that it reads**, on the model's own graph
/// with the served rule's place in it: the rule names one kind of value, whose rows are computed
/// together.
#[test]
fn the_pictures_windows_are_held() -> Result<(), String> {
    let (mut d, _) = built()?;
    assert_eq!(d.policy.decode.len(), 1, "one rule");
    let links = LmRule::links_exec(&d.policy.decode[0].attributes);
    let [kind] = &links.aux_input_kinds[..] else {
        panic!("{} kinds of value", links.aux_input_kinds.len())
    };
    assert!(
        kind.places.is_some_and(|p| p.together && p.rows == 256),
        "{:?}",
        kind.places
    );
    assert!(check_windows_held(&d, &links, &mut 0).is_ok());
    // The rows that read it do so over the kind's edge, and nothing else reads there.
    let over = |i: &InputData| i.edge == kind.edge;
    let at: Vec<(usize, usize)> = (0..d.reference_graph.nodes.len())
        .flat_map(|n| {
            d.reference_graph.nodes[n]
                .inputs
                .iter()
                .enumerate()
                .filter(|(_, i)| over(i))
                .map(move |(i, _)| (n, i))
        })
        .collect();
    println!("read over the edge of the pictures: {at:?}");
    assert!(!at.is_empty());
    // The step that holds a picture has no word of a row.
    let (node, input) = at[0];
    d.reference_graph.nodes[node].inputs[input].source = NodeIdData {
        base: links.input_node,
        sub: 0,
    };
    let refused = check_windows_held(&d, &links, &mut 0);
    assert_eq!(
        refused,
        Err(SourceNotHeld {
            stage: links.input_stage,
            node: node as u64,
            input
        })
    );
    Ok(())
}
