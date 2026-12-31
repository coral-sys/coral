//! **Each read of closed blocks in the tiny models' plans is named by its own row**
//! (`ProofHint::Pieces`): the first piece is an entry fact, for the entries that records before
//! wrote, and the second the output of an earlier unit, for those that the record writes itself.
//! The plan verifier takes the plans so (`check_closed_blocks`), and refuses the same plan with one
//! such row gone or changed.
//!
//! What the plan does not say is by whose slots that output stores: a plan has a slot table for
//! each of its stores. The session's startup asks it (`check_words`), here of the plan's own places
//! and of places with a second store beside them.
use coral_runtime_execution::session::names::words::{check_words, WordsFault, WordsRefused};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::record_cells::CellTables;
use coral_runtime_table_checks::staged_facts::record_check::{InvocationPlaces, StoreCells};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_plan_ir::data::{DeploymentData, ProofHint, PieceData, ValSrcData};
use coral_plan_ir::ids::{BufferIx, UnitIx};
use coral_plan_ir::refusal::Refusal;
use coral_plan_units::key_forms::check_by_blocks;
use coral_plan_units::paged_read::TableAt;
use coral_plan_dataflow::closed_block_reads::*;
use coral_test_plans::deepseek4::Tiny;

/// A read: its plan, unit and port.
type Read = (usize, usize, usize);

/// Every read of closed blocks.
fn reads(d: &DeploymentData) -> Vec<Read> {
    let mut all = vec![];
    for (q, plan) in d.plans.iter().enumerate() {
        for (u, unit) in plan.units.iter().enumerate() {
            let ports = unit
                .binding
                .inputs
                .iter()
                .enumerate()
                .filter(|(_, t)| check_by_blocks(&t.index));
            all.extend(ports.map(|(p, _)| (q, u, p)));
        }
    }
    all
}

/// Whether the row is that of the read.
fn is_of(ProofHint::Pieces { unit, port, .. }: &ProofHint, (_, u, p): Read) -> bool {
    unit.is_some_and(|x| x.0 == u as u64) && *port == p as u64
}

/// The output that the read's one row names after an entry fact, if it is one of an earlier unit.
fn named(d: &DeploymentData, at: Read) -> Option<(u64, u64)> {
    let mut rows = d.plans[at.0].hints.iter().filter(|h| is_of(h, at));
    let (Some(ProofHint::Pieces { guards, pieces, .. }), None) = (rows.next(), rows.next()) else {
        return None;
    };
    if guards.len() != 1 {
        return None;
    }
    let [PieceData {
        src: ValSrcData::Entry(_),
        ..
    }, PieceData {
        src: ValSrcData::Out { unit, output },
        ..
    }] = &pieces[..]
    else {
        return None;
    };
    (unit.0 < at.1 as u64).then_some((unit.0, *output))
}

/// What the verifier says of the plans with the output that the read's row names changed to `by`,
/// or without the row.
fn with(d: &DeploymentData, at: Read, by: Option<(u64, u64)>) -> Option<&'static str> {
    let mut d = d.clone();
    match by {
        None => d.plans[at.0].hints.retain(|h| !is_of(h, at)),
        Some((unit, output)) => {
            for ProofHint::Pieces { pieces, .. } in
                d.plans[at.0].hints.iter_mut().filter(|h| is_of(h, at))
            {
                pieces[1].src = ValSrcData::Out {
                    unit: UnitIx(unit),
                    output,
                };
            }
        }
    }
    match check_closed_blocks(&d, &[], &mut 0) {
        Ok(()) => None,
        Err(Refusal::Failed { cause, site, .. }) => {
            assert_eq!(
                (site.plan, site.unit),
                (Some(at.0 as u64), Some(UnitIx(at.1 as u64))),
                "{cause}"
            );
            Some(cause)
        }
        Err(other) => panic!("{other:?}"),
    }
}

fn every_read_is_named(block: u64) {
    let d = Tiny::of(block).plans().expect("plans").deployment;
    let all = reads(&d);
    let by: Vec<_> = all.iter().filter_map(|at| named(&d, *at)).collect();
    println!(
        "closed rows, blocks of {block}: {} of {} reads named, {} plans",
        by.len(),
        all.len(),
        d.plans.len()
    );
    for at in all.iter().filter(|at| named(&d, **at).is_none()) {
        println!(
            "closed rows, blocks of {block}: NOT NAMED: plan {}, unit {}, port {}",
            at.0, at.1, at.2
        );
    }
    assert!(
        !all.is_empty() && by.len() == all.len(),
        "blocks of {block}"
    );
    let (first, own) = (all[0], by[0]);
    assert_eq!(with(&d, first, Some(own)), None, "nothing changed");
    assert_eq!(with(&d, first, None), Some(CAUSE_CLOSED_UNNAMED));
    assert_eq!(
        with(&d, first, Some((first.1 as u64, 0))),
        Some(CAUSE_CLOSED_LATE),
        "the reader itself"
    );
    // The output that stores another value kept so, which another read of the plan takes.
    let other = all
        .iter()
        .zip(&by)
        .find(|(at, x)| at.0 == first.0 && x.0 < first.1 as u64 && **x != own);
    let other = *other.expect("a second kept value").1;
    let why = with(&d, first, Some(other));
    assert!(
        matches!(why, Some(CAUSE_CLOSED_CELLS | CAUSE_CLOSED_NAME)),
        "{why:?}"
    );
}

#[test]
fn every_read_of_blocks_of_8_is_named() {
    every_read_is_named(8);
}

#[test]
fn every_read_of_blocks_of_128_is_named() {
    every_read_is_named(128);
}

/// The first read's output goes by the slots of the plan's one store. By the table that begins a
/// word further on, the same slots stand a row off, and each token's value would go to another
/// token's row.
#[test]
fn an_output_by_another_table_of_slots_is_refused_at_startup() {
    let mut d = Tiny::of(8).plans().expect("plans").deployment;
    let first = reads(&d)[0];
    let (q, by) = (first.0, named(&d, first).expect("a named output"));
    let places = open_places(&d, q, &mut 0).expect("places");
    assert_eq!(
        check_words(&d, q, &places, &mut CopyChains::of_plan(&d, q)),
        Ok(())
    );
    let contract = d.plans[q].units[by.0 as usize].contract.0 as usize;
    d.contracts[contract].outputs[by.1 as usize].view.guards[0].words[0]
        .1
        .index
        .constant += 1;
    assert_eq!(
        check_words(&d, q, &places, &mut CopyChains::of_plan(&d, q)),
        Err(WordsRefused {
            unit: first.1,
            why: WordsFault::Slots
        })
    );
}

/// Of two stores the port's is the one whose page table it reads, whichever comes first: the
/// lengths and starts are one batch's, so only the slots tell them apart.
#[test]
fn of_two_stores_startup_takes_the_slots_of_the_one_that_is_read() {
    let d = Tiny::of(8).plans().expect("plans").deployment;
    let (q, u, _) = reads(&d)[0];
    for at in [0, 1] {
        let mut places: InvocationPlaces = open_places(&d, q, &mut 0).expect("places");
        assert_eq!(places.cells.len(), 1, "the model has one store");
        let own = places.cells[0].at;
        let slots = TableAt {
            at: own.slots.at + 1,
            ..own.slots
        };
        places.cells.insert(
            at,
            StoreCells {
                at: CellTables { slots, ..own },
                blocks: vec![BufferIx(u64::MAX)],
            },
        );
        assert_eq!(
            check_words(&d, q, &places, &mut CopyChains::of_plan(&d, q)),
            Ok(()),
            "the other store at {at}"
        );
        let (a, b) = places.cells.split_at_mut(1);
        std::mem::swap(&mut a[0].blocks, &mut b[0].blocks);
        let refused = Err(WordsRefused {
            unit: u,
            why: WordsFault::Slots,
        });
        assert_eq!(
            check_words(&d, q, &places, &mut CopyChains::of_plan(&d, q)),
            refused,
            "the pages are said to be the other store's, at {at}"
        );
    }
}
