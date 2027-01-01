//! **Where the plans of a prompt with pictures say what their rows read**: verified startup finds
//! one table for each word of a row, the names go by the graph's window, and a port that reads
//! another table, a fact about another table, or a graph with another window is refused by its own
//! name.
use coral_runtime_execution::session::names::words::{check_words, WordsFault, WordsRefused};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::record_aux_inputs::GroupTables;
use coral_runtime_table_checks::staged_facts::record_open::{open_places, PlanPlacesFault};
use coral_planner_lm::plan::PlanRole;
use coral_graph_ir::data::PickData;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, TargetData};
use coral_plan_ir::ids::ContractIx;
use coral_plan_units::key_forms::check_steps_alone;
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside, WITH_PICTURES};
use coral_test_plans::read::ReadPlans;

/// Two layers of the text and two of the encoder, for a text that reads the pictures' rows.
fn built() -> Result<ReadPlans, String> {
    plans(
        &model(
            &with_layers(2, 2)?,
            TextBeside::ReadsPictures,
            LeafNamed::Named,
        )?,
        PAGES,
    )
}

/// The plans of a prompt with pictures.
fn using(p: &ReadPlans) -> Vec<usize> {
    let q: Vec<_> = (0..p.plans.len())
        .filter(|q| matches!(p.plans[*q].role, PlanRole::Using(_)))
        .collect();
    assert_eq!(
        q.len(),
        WITH_PICTURES.len(),
        "a plan for each class of rows"
    );
    q
}

/// The tables of the groups of plan `q`.
fn tables(d: &DeploymentData, q: usize) -> Result<GroupTables, PlanPlacesFault> {
    Ok(open_places(d, q, &mut 0)?
        .aux_inputs
        .expect("the plan is told of its rows")
        .groups
        .expect("and of their groups"))
}

/// The ports of plan `q` that read a group: the unit and the port.
fn group_ports(d: &DeploymentData, q: usize) -> Vec<(usize, usize)> {
    let of = |(u, unit): (usize, &coral_plan_ir::data::UnitData)| {
        let k = &d.contracts[unit.contract.0 as usize];
        let reads = |p: &usize| k.inputs[*p].pin.is_some() && k.inputs[*p].members.words.len() == 2;
        (0..k.inputs.len())
            .filter(reads)
            .map(move |p| (u, p))
            .collect::<Vec<_>>()
    };
    d.plans[q].units.iter().enumerate().flat_map(of).collect()
}

/// Gives unit `at.0` of plan `q` a contract of its own, so that a change of it is of this unit
/// alone.
fn own_contract(d: &mut DeploymentData, q: usize, u: usize) -> usize {
    let k = d.contracts[d.plans[q].units[u].contract.0 as usize].clone();
    d.contracts.push(k);
    let own = d.contracts.len() - 1;
    d.plans[q].units[u].contract = ContractIx(own as u64);
    own
}

#[test]
fn a_plan_with_pictures_has_one_table_for_each_word_of_a_row() -> Result<(), String> {
    let p = built()?;
    let d = &p.deployment;
    for q in using(&p) {
        let g = tables(d, q).map_err(|e| format!("plan {q}: {e:?}"))?;
        let (near, whole) = (
            g.near.expect("a layer with a window"),
            g.whole.expect("a layer without"),
        );
        assert_eq!(near.1, 1024, "the window of the graph");
        let all = [g.high, g.req, g.pos, near.0, whole.0];
        for (i, a) in all.iter().enumerate() {
            assert!(
                all[i + 1..].iter().all(|b| a != b),
                "two words of a row in one table: {a:?}"
            );
        }
        let places = open_places(d, q, &mut 0).map_err(|e| format!("{e:?}"))?;
        assert_eq!(
            check_words(d, q, &places, &mut CopyChains::of_plan(d, q)),
            Ok(()),
            "plan {q}"
        );
    }
    Ok(())
}

/// One layer's kernel on one card ends its reads by another word of the row than the block's
/// `high`.
#[test]
fn a_port_that_counts_by_another_table_is_refused() -> Result<(), String> {
    let mut p = built()?;
    let q = using(&p)[0];
    let ports = group_ports(&p.deployment, q);
    assert!(
        ports.len() > 2,
        "more than one unit reads a group: {ports:?}"
    );
    let (u, port) = ports[ports.len() - 1];
    let d = &mut p.deployment;
    let own = own_contract(d, q, u);
    assert!(
        tables(d, q).is_ok(),
        "a contract of its own changes nothing"
    );
    // The next entry of the same words: a table that begins one row later.
    d.contracts[own].inputs[port].members.words[0]
        .1
        .index
        .constant += 1;
    assert_eq!(tables(d, q).err(), Some(PlanPlacesFault::GroupTables));
    Ok(())
}

/// **A unit that says of its rows that each is alone in its group stands in no plan with tables of
/// groups**, whose rows need not be. The unit says so by its names: a read by positions, and no
/// port by the row's place. Such a unit may read a whole group for the row alone, and a row of a
/// picture would then be given too little. Planted: one unit's port by the row's place is named by
/// the row's own step instead. The plan's tables are still found, by the units that have the name.
#[test]
fn a_unit_of_lone_rows_in_a_plan_with_groups_is_refused() -> Result<(), String> {
    let p = built()?;
    for q in using(&p) {
        let mut d = p.deployment.clone();
        let by_place = |t: &TargetData| {
            let alone = |a: &AffineData| a.linear.terms.is_empty() && a.words.len() == 1;
            t.pin.is_none() && alone(&t.group) && alone(&t.index)
        };
        let units = &d.plans[q].units;
        let named: Vec<(usize, usize)> = units
            .iter()
            .enumerate()
            .filter_map(|(u, x)| Some((u, x.binding.inputs.iter().position(by_place)?)))
            .collect();
        assert!(named.len() > 1, "plan {q}: one unit alone has the name");
        assert!(
            units.iter().all(|u| !check_steps_alone(&u.binding)),
            "plan {q} has such a unit already"
        );
        assert!(tables(&d, q).is_ok(), "plan {q} as it is");
        let (u, port) = named[0];
        let b = &mut d.plans[q].units[u].binding;
        let (group, index) = (b.item_group.clone(), b.item_index.clone());
        let t = &mut b.inputs[port];
        (t.group, t.index) = (group, index);
        assert!(
            check_steps_alone(&d.plans[q].units[u].binding),
            "plan {q}, unit {u}: the change does not say it"
        );
        assert_eq!(
            tables(&d, q).err(),
            Some(PlanPlacesFault::GroupTables),
            "plan {q}, unit {u}"
        );
    }
    Ok(())
}

/// What the plan's own fact says of a kept value stands in another table than the one that names
/// the row's unit; or it speaks of another kind of value.
#[test]
fn a_fact_about_a_value_by_another_table_is_refused() -> Result<(), String> {
    let p = built()?;
    let q = using(&p)[0];
    let guarded = |a: &AssertData| match a {
        AssertData::Stores { view, target } => {
            target.group.linear.constant <= -5 && view.guards.len() == 3
        }
        _ => false,
    };
    let x = p.deployment.plans[q]
        .entry
        .iter()
        .position(guarded)
        .ok_or("no entry fact about a value")?;
    let planted = |edit: fn(&mut AssertData)| {
        let mut d = p.deployment.clone();
        edit(&mut d.plans[q].entry[x]);
        open_places(&d, q, &mut 0).err()
    };
    assert_eq!(planted(|_| {}), None);
    let other_word = |a: &mut AssertData| {
        if let AssertData::Stores { view, .. } = a {
            view.guards[0].words[0].1.index.constant += 1;
        }
    };
    assert_eq!(planted(other_word), Some(PlanPlacesFault::ValueFact(x)));
    let other_kind = |a: &mut AssertData| {
        if let AssertData::Stores { target, .. } = a {
            target.group.linear.constant -= 1;
        }
    };
    assert_eq!(planted(other_kind), Some(PlanPlacesFault::ValueFact(x)));
    Ok(())
}

/// The graph reads half as many positions back as the kernels' contracts and the plan's tables say.
#[test]
fn a_graph_with_another_window_is_refused() -> Result<(), String> {
    let mut p = built()?;
    let q = using(&p)[0];
    let d = &mut p.deployment;
    let mut changed = 0;
    for input in d
        .reference_graph
        .nodes
        .iter_mut()
        .flat_map(|n| n.inputs.iter_mut())
    {
        if matches!(input.pick, PickData::Group) && input.hi == Some(1024) {
            input.hi = Some(512);
            changed += 1;
        }
    }
    assert!(
        changed > 0,
        "no input of the graph reads a group a window back"
    );
    let places = open_places(d, q, &mut 0).map_err(|e| format!("{e:?}"))?;
    let refused = check_words(d, q, &places, &mut CopyChains::of_plan(d, q));
    assert!(
        matches!(
            refused,
            Err(WordsRefused {
                why: WordsFault::Window,
                ..
            })
        ),
        "{refused:?}"
    );
    Ok(())
}
