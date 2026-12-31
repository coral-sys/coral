//! That a block is right as it is written (`written::block::open_written`), on every serving plan
//! of Llama 3.1 8B on one MI210 and on two and of the tiny model: each client leaf reads what the
//! writer writes, and each fact that an upload states of the block follows from a law of the plan's
//! tables. So no plan goes back to the check of the finished block.
//!
//! The numbers that a plan asks of its rows are read from its facts: the vocabulary, the longest
//! request, the settings.
//!
//! Controls: a length that has to be more than the row's steps, which a request's first record does
//! not have, and a cell below another count than the pool's, are facts that no law gives, and each
//! refuses its plan at that fact.
use crate::plans;
use crate::records::{PLACE, SETTINGS, TOKEN};
use crate::written::{all, opened, serving};
use coral_runtime_table_checks::staged_facts::written::block::{BlockProofFault, PlanBlockProof};
use coral_runtime_table_checks::staged_facts::written::plan_laws::ValueAsk;
use coral_runtime_table_checks::staged_facts::FactCause;
use coral_plan_ir::data::{AffineData, AssertData, VarData};
use coral_test_plans::llama::fed_plans;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::paged::build_paged;

/// Every serving plan of `p` opens for its writer's theorem.
fn every_plan(p: &ReadPlans, plans: usize) -> Result<Vec<PlanBlockProof>, String> {
    assert_eq!(serving(p).len(), plans);
    let (shown, why) = all(p)?;
    assert!(
        why.is_empty(),
        "{} of {plans} plans have no theorem:\n{}",
        why.len(),
        why.join("\n")
    );
    Ok(shown.into_iter().map(|(_, w)| w).collect())
}

#[test]
fn every_plan_on_one_gpu_is_right_as_it_is_written() -> Result<(), String> {
    for w in every_plan(plans(1)?, 31)? {
        let [store] = w.asks.cells.as_slice() else {
            return Err("one store of pages".into());
        };
        assert_eq!(
            (store.most_len, store.pool),
            (131_072, 0),
            "the longest request, and the parameter of the pool's pages"
        );
        assert!(
            w.asks
                .values
                .iter()
                .any(|v| (v.at.lo, v.at.hi) == (0, 128_255)),
            "a token of the vocabulary"
        );
        assert!(
            w.asks.values.iter().any(|v| v.at.elem == 2 && v.at.lo == 1),
            "top_p is more than 0"
        );
    }
    Ok(())
}

#[test]
fn every_plan_on_two_gpus_is_right_as_it_is_written() -> Result<(), String> {
    every_plan(plans(2)?, 33).map(|_| ())
}

/// The plans whose rows may take their token on the GPU: a fed row's token is a filler and asked
/// nothing, every other one is.
#[test]
fn every_plan_that_feeds_on_the_gpu_is_right_as_it_is_written() -> Result<(), String> {
    let p = fed_plans()?;
    for w in every_plan(p, serving(p).len())? {
        let feed = w.asks.feed.ok_or("a plan without a feed table")?;
        assert!(
            feed.kept < u32::MAX,
            "the plan says how many outputs the GPU keeps"
        );
        assert!(
            w.asks
                .values
                .iter()
                .any(|v| v.fed && (v.at.lo, v.at.hi) == (0, 128_255)),
            "the token of a row that is not fed"
        );
    }
    Ok(())
}

#[test]
fn every_plan_of_the_tiny_model_is_right_as_it_is_written() -> Result<(), String> {
    every_plan(&build_paged()?, 3).map(|_| ())
}

/// The plan refused with one fact changed by `edit`, which says whether the fact was its own; and
/// the fault's place is that fact.
fn refused(edit: impl Fn(&mut AssertData) -> bool) -> Result<(), String> {
    let p = plans(1)?;
    let q = serving(p)[0];
    let mut d = p.deployment.clone();
    let mut at = None;
    for (u, unit) in d.plans[q].units.iter().enumerate() {
        let Some(e) = d.contracts[unit.contract.0 as usize].events.first_mut() else {
            continue;
        };
        if at.is_none() {
            at = e.int_post.iter_mut().position(&edit).map(|i| (u, i));
        }
    }
    let at = at.ok_or("no such fact")?;
    let (_, r) = opened(&d, q)?;
    match r {
        Err(BlockProofFault::Upload(e)) => assert_eq!(
            (e.unit, e.fact, e.cause),
            (at.0, at.1, FactCause::NotProved)
        ),
        Err(e) => return Err(format!("{e:?}")),
        Ok(_) => return Err("a fact that the writer does not give was taken for a law".into()),
    }
    Ok(())
}

/// The conclusion of an `AllHold` fact, and the coefficient of each of its words in order.
fn signs(x: &AssertData) -> Option<(&AffineData, Vec<i64>)> {
    match x {
        AssertData::AllHold { conclusion, .. } => {
            Some((conclusion, conclusion.words.iter().map(|w| w.0).collect()))
        }
        _ => None,
    }
}

#[test]
fn a_request_longer_than_its_steps_in_the_record_is_no_law() -> Result<(), String> {
    refused(|x| {
        let holds = signs(x).is_some_and(|(a, s)| s == [1, -1, 1] && a.linear.constant == 0);
        if let (true, AssertData::AllHold { conclusion, .. }) = (holds, x) {
            conclusion.linear.constant = -1;
        }
        holds
    })
}

#[test]
fn a_cell_below_fewer_pages_than_the_pool_has_is_no_law() -> Result<(), String> {
    refused(|x| {
        let pool = |a: &AffineData| matches!(a.linear.terms.as_slice(), [(k, VarData::Param(p))] if *k > 1 && p.0 == 0);
        let own = signs(x).is_some_and(|(a, s)| s == [-1] && pool(a));
        if let (true, AssertData::AllHold { conclusion, .. }) = (own, x) {
            conclusion.linear.constant -= 1;
        }
        own
    })
}

/// What the plans ask of a row's values: the token is one of the vocabulary, the place one that a
/// request may have, and the settings are what an admitted request has.
#[test]
fn the_values_that_the_plans_ask_about() -> Result<(), String> {
    let p = plans(1)?;
    let (writer, r) = opened(&p.deployment, serving(p)[0])?;
    let w = r.map_err(|e| format!("{e:?}"))?;
    let of = |v: &ValueAsk| {
        (
            writer.leaves_plan[v.leaf].node.base.0,
            v.at.elem,
            v.at.lo,
            v.at.hi,
            v.fed,
        )
    };
    let mut asked: Vec<_> = w.asks.values.iter().map(of).collect();
    asked.sort_unstable();
    let one = 0x3F80_0000;
    let want = vec![
        (TOKEN, 0, 0, 128_255, false),
        (PLACE, 0, 0, 131_071, false),
        (SETTINGS, 2, 1, one, false),
        (SETTINGS, 3, i64::MIN, one, false),
    ];
    assert_eq!(asked, want);
    Ok(())
}
