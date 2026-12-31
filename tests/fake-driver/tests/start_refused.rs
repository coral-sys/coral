//! **Each wrong number of a session's config is refused by its own name, and the GPU that was open
//! is closed** (compiled only with `--cfg coral_fake_driver`), through coral-runtime-serving's
//! `ServingSession::running` over the small model on the fake GPU. A close is told from a drop by
//! the waits that it asks the vendor for; `start.rs` has the control of that count.
#![cfg(coral_fake_driver)]
use coral_fake_driver::all_without_loader_variables;
use coral_plan_schema::open::{OpenRefusedWire, SessionConfig, TableConfigWire};
use session_start::{dropped, right, turn, ASKED};
use std::sync::atomic::Ordering;

#[path = "support/session_start.rs"]
mod session_start;

/// A part of the refused text, the number that it names, and the edit that makes it.
type Case = (&'static str, i64, fn(&mut SessionConfig));

/// The block table of the config's one store.
fn table(c: &mut SessionConfig) -> &mut TableConfigWire {
    c.stores[0].table.as_mut().expect("a block table")
}

/// Each case is refused by its own name and number, over a GPU that is then closed: it asks for
/// more waits than a drop does.
fn refused_by_name(cases: &[Case]) -> Result<(), String> {
    let _turn = turn();
    let (right, dropped) = (right()?, dropped()?);
    for (name, number, edit) in cases {
        let mut c = right.session.clone();
        edit(&mut c);
        ASKED.store(0, Ordering::SeqCst);
        let got = right.refused(c)?;
        let asked = ASKED.load(Ordering::SeqCst);
        let named = matches!(&got.why, OpenRefusedWire::Startup { why, numbers } if why.contains(name) && numbers[..] == [*number]);
        assert!(named, "{name}, {number}: {:?}", got.why);
        assert!(got.closed.is_ok(), "{name}: the close ended well");
        assert!(
            asked > dropped,
            "{name}: {asked} waits of a refusal, {dropped} of a drop"
        );
    }
    Ok(())
}

/// One more than a table of this machine may have.
const PAST: u64 = (1 << 31) + 1;

#[test]
fn a_pool_that_no_session_has_is_refused_by_name() -> Result<(), String> {
    if !all_without_loader_variables("a_pool_that_no_session_has_is_refused_by_name")? {
        return Ok(());
    }
    refused_by_name(&[
        ("the pages of the pool", 0, |c| c.stores[0].units = 0),
        ("the pages of the pool", (1 << 31) + 1, |c| {
            c.stores[0].units = PAST
        }),
        ("the pages of the pool", i64::MAX, |c| {
            c.stores[0].units = u64::MAX
        }),
        ("the rows of a page", 0, |c| c.stores[0].cells_per_unit = 0),
        ("another number of rows than its store says", 17, |c| {
            c.stores[0].cells_per_unit = 17
        }),
        ("does not say the store of each cache", 2, |c| {
            c.stores.push(c.stores[0].clone())
        }),
        (
            "more of a request's last steps than a request may have",
            1 << 32,
            |c| c.stores[0].steps_read = Some(1 << 32),
        ),
    ])
}

/// The longest request has one row more than the store has room for, and then the config has no
/// store at all, for a model that keeps pages: each is refused by its own name before the engine is
/// asked, over a GPU that is then closed.
#[test]
fn a_longest_request_that_fits_no_store_is_refused_by_name() -> Result<(), String> {
    if !all_without_loader_variables("a_longest_request_that_fits_no_store_is_refused_by_name")? {
        return Ok(());
    }
    let _turn = turn();
    let right = right()?;
    let refused = |c: SessionConfig| {
        let got = right.refused(c)?;
        assert!(got.closed.is_ok(), "the close ended well");
        match got.why {
            OpenRefusedWire::Startup { why, numbers } => Ok((why, numbers)),
            other => Err(format!("{other:?}")),
        }
    };
    let (mut long, mut bare) = (right.session.clone(), right.session.clone());
    let room = long.max_request_tokens as i64;
    long.max_request_tokens += 1;
    let (why, numbers) = refused(long)?;
    assert!(
        why.contains("the longest request has more rows than a store")
            && numbers == [room + 1, 0, room],
        "{why}: {numbers:?}"
    );
    bare.stores.clear();
    let (why, numbers) = refused(bare)?;
    assert!(
        why.contains("the config has no store for them") && matches!(numbers[..], [n] if n > 0),
        "{why}: {numbers:?}"
    );
    Ok(())
}

/// The small model reads its store back to the first step. A config that says its old pages leave
/// after 3 steps, or after the most that a config can say, is refused by the store, what it is said
/// to keep and what is read: 0, for all of the steps.
#[test]
fn a_store_that_is_read_farther_back_than_it_keeps_is_refused_by_name() -> Result<(), String> {
    if !all_without_loader_variables(
        "a_store_that_is_read_farther_back_than_it_keeps_is_refused_by_name",
    )? {
        return Ok(());
    }
    let _turn = turn();
    let right = right()?;
    for back in [3, u32::MAX] {
        let mut c = right.session.clone();
        c.stores[0].steps_read = Some(back.into());
        let got = right.refused(c)?;
        let named = matches!(&got.why, OpenRefusedWire::Startup { why, numbers }
            if why.contains("farther back than it is said to keep") && numbers[..] == [0, i64::from(back), 0]);
        assert!(named, "{back}: {:?}", got.why);
        assert!(got.closed.is_ok(), "{back}: the close ended well");
    }
    Ok(())
}

/// The config names a store that it does not have, for one cache, for two and so on: refused as a
/// store that is not there where the list is as long as the plans' caches, and else as a list for
/// another number of caches. Each length opens the model once, so it ends when both were seen.
#[test]
fn a_store_that_is_not_there_and_a_list_of_another_length_are_refused_by_name() -> Result<(), String>
{
    if !all_without_loader_variables(
        "a_store_that_is_not_there_and_a_list_of_another_length_are_refused_by_name",
    )? {
        return Ok(());
    }
    let _turn = turn();
    let right = right()?;
    let (mut no_store, mut other_length) = (false, false);
    for n in 1..=4 {
        let mut c = right.session.clone();
        c.store_by_cache = vec![7; n];
        let OpenRefusedWire::Startup { why, numbers } = right.refused(c)?.why else {
            return Err(format!("{n} entries"));
        };
        if why.contains("a store for a cache that it does not have") {
            assert_eq!(numbers[..], [7], "{n} entries: {why}");
            no_store = true;
        } else {
            assert!(
                why.contains("a store for another number of caches") && numbers[..] == [n as i64],
                "{n} entries: {why}"
            );
            other_length = true;
        }
        if no_store && other_length {
            return Ok(());
        }
    }
    Err(format!("of four lengths: a store that is not there {no_store}, another number of caches {other_length}"))
}

#[test]
fn a_block_table_that_no_session_has_is_refused_by_name() -> Result<(), String> {
    if !all_without_loader_variables("a_block_table_that_no_session_has_is_refused_by_name")? {
        return Ok(());
    }
    refused_by_name(&[
        ("the rows of the block table", 0, |c| table(c).requests = 0),
        ("the entries in a row of the block table", 0, |c| {
            table(c).max_units_per_request = 0
        }),
        ("more bytes than a word counts", 1 << 31, |c| {
            (table(c).requests, table(c).max_units_per_request) = (1 << 31, 1 << 31)
        }),
        ("is not in the deployment", 1 << 20, |c| {
            table(c).update_plans.push(1 << 20)
        }),
        ("is not in the deployment", i64::MAX, |c| {
            table(c).update_plans[0] = u64::MAX
        }),
    ])
}

#[test]
fn a_count_that_no_session_has_is_refused_by_name() -> Result<(), String> {
    if !all_without_loader_variables("a_count_that_no_session_has_is_refused_by_name")? {
        return Ok(());
    }
    refused_by_name(&[
        ("the longest request has no row", 0, |c| {
            c.max_request_tokens = 0
        }),
        ("the most live requests", 0, |c| c.max_live_requests = 0),
        ("the most outputs that a client may leave unread", 0, |c| {
            c.max_unread_outputs = 0
        }),
        ("the most submissions on their way", 0, |c| {
            c.max_submissions_in_flight = 0
        }),
    ])
}
