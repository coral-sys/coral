//! **The checks of a session's startup take the plans**: each one that it makes of the plans alone,
//! and the writer of a record's block (`support/opens.rs`, which says what is left out).
use super::*;
use crate::opens::refusals;
use coral_test_plans::libraries::LmRule;
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_execution::session::names::pieces_read_by_tables::check_pieces;
use coral_runtime_table_checks::staged_facts::record_states::StoreCopies;
use coral_plan_ir::data::{AssertData, FamilyData};
use coral_plan_ir::terms::affine_eq;
use coral_plan_units::key_forms::check_is_constant;

/// **Verified startup's checks take every plan**: the word-by-word ones, and those in pieces.
#[test]
fn startup_takes_every_plan() -> Result<(), String> {
    for p in [plans(&WORDS)?, plans(&PIECES)?] {
        assert_eq!(
            refusals::<LmLibrary, LmRule, _>(p, &p.deployment)?,
            Vec::<String>::new()
        );
    }
    Ok(())
}

/// **The 60 ports of an old state are asked**: by the row in a decode step, by the request's piece
/// in the others. Planted: without the store's tables the check that asks for a piece refuses the
/// plan, so its yes is not one for want of a port.
#[test]
fn each_old_states_port_is_asked() -> Result<(), String> {
    let p = plans(&PIECES)?;
    let (d, mut seen) = (&p.deployment, vec![]);
    let links = token_links_exec(&d.policy.decode[0].attributes);
    for (q, plan) in d.plans.iter().enumerate() {
        let PlanRole::Serving(class) = p.plans[q].role else {
            continue;
        };
        let ports = |pinned: bool| {
            let names = plan.units.iter().flat_map(|u| &u.binding.inputs);
            names
                .filter(|t| check_is_constant(&t.group, -3) && t.pin.is_some() == pinned)
                .count()
        };
        let planted = check_pieces(d, q, &links, &[], &StoreCopies::new())
            .map_err(|e| format!("{:?}", e.why));
        seen.push((
            (class.requests, class.tokens),
            ports(false),
            ports(true),
            planted,
        ));
    }
    let want = CLASSES.map(|c| {
        if c.1 > c.0 {
            (c, 0, 60, Err("Table".to_string()))
        } else {
            (c, 60, 0, Ok(()))
        }
    });
    assert_eq!(seen, want);
    Ok(())
}

/// **What verified startup knows of facts that set two lists apart.** The states' own, that no
/// request reads a row which another one writes, name no row of a cache write: they are there, and
/// verified startup leaves them to the check of each record. Planted: the cache write's own fact
/// with its rows moved by one is one that nothing knows, and each step's plan is refused.
#[test]
fn an_unknown_fact_of_a_cache_write_is_refused() -> Result<(), String> {
    let p = plans(&PIECES)?;
    let names_rows =
        |left: &FamilyData| matches!(&left.guards[..], [g] if affine_eq(g, &left.value));
    let (mut d, mut others) = (p.deployment.clone(), 0);
    for fact in d
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.int_pre)
    {
        match fact {
            AssertData::Apart { left, .. } if names_rows(left) => {
                left.value.linear.constant += 1;
                left.guards[0].linear.constant += 1;
            }
            AssertData::Apart { .. } => others += 1,
            _ => {}
        }
    }
    assert!(others > 0, "the states' lists are said to be apart");
    let said = refusals::<LmLibrary, LmRule, _>(p, &d)?;
    let unknown = said.iter().filter(|x| x.contains("UnknownApart")).count();
    // Once more for them all: nobody knows either by which block table such a fact finds its rows.
    let table = said
        .iter()
        .filter(|x| x.contains("block table") && x.contains("why: Unknown"))
        .count();
    assert_eq!(
        (said.len(), unknown, table),
        (CLASSES.len() + 1, CLASSES.len(), 1),
        "{said:?}"
    );
    Ok(())
}
