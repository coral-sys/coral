//! **A contract cut in two keeps every condition that its text states**
//! (`coral_plan_schema::once`), asked of every contract of the table whose first launches run once
//! a step: each fact of the whole stands in one of the halves at the least, and what the text asks
//! before one of the first launches stands in the half of these wherever one of them is given a
//! buffer of it. The rest asks it too, so without the second question a half that lost its
//! condition would not be seen.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_kernel_h100::declared::KERNELS;
use coral_plan_schema::binary::BinaryUse;
use coral_plan_schema::data::{AssertWire, EventWire};
use coral_plan_schema::declared::DeclaredWire;
use coral_plan_schema::once::cut_scratch;
use std::collections::BTreeSet;

/// The most rows of a step that a text is for. A size that may be larger is a number of pages.
const MOST_ROWS: i64 = 16_384;

/// The buffers that a part of a contract names. Read off its printed form, and not by the walk that
/// the cut itself goes by.
fn named(part: &impl std::fmt::Debug) -> BTreeSet<usize> {
    let text = format!("{part:?}");
    let numbers = text
        .split("BufferIxWire(")
        .skip(1)
        .filter_map(|t| t.split(')').next());
    numbers
        .map(|n| n.parse().expect("a buffer's number"))
        .collect()
}

fn facts(events: &[EventWire]) -> Vec<&AssertWire> {
    events
        .iter()
        .flat_map(|e| e.int_pre.iter().chain(&e.int_post))
        .collect()
}

/// What the halves of `of` lost of it, by the names of the buffers; the number of facts asked.
fn lost(name: &str, of: &DeclaredWire) -> (Vec<String>, usize) {
    let used = |b: usize| of.buffers.get(b).map(|r| r.usage);
    let scratch = |b: coral_plan_schema::ids::BufferIxWire| {
        usize::try_from(b.0).ok().and_then(used) == Some(BinaryUse::Scratch)
    };
    let (first, rest, _) = match cut_scratch(of.contract.clone(), of.once_launches, scratch) {
        Ok(halves) => halves,
        Err(why) => return (vec![format!("{name}: refused: {why}")], 0),
    };
    let (own, other) = (facts(&first.events), facts(&rest.events));
    let given: BTreeSet<usize> = of.contract.events[..of.once_launches]
        .iter()
        .flat_map(|e| named(&(&e.reads, &e.writes)))
        .collect();
    let says = |f: &AssertWire, what: &str| {
        let names: Vec<&str> = named(f).into_iter().map(|b| of.buffers[b].name).collect();
        format!("{name}: a fact about {names:?} {what}")
    };
    let whole = facts(&of.contract.events);
    let gone = whole
        .iter()
        .filter(|f| !own.contains(f) && !other.contains(f));
    let mut out: Vec<String> = gone.map(|f| says(f, "is in neither half")).collect();
    let asked = of.contract.events[..of.once_launches]
        .iter()
        .flat_map(|e| &e.int_pre);
    let theirs = asked
        .filter(|f| (named(f).is_empty() || !named(f).is_disjoint(&given)) && !own.contains(f));
    out.extend(theirs.map(|f| {
        says(
            f,
            "is gone from the half, whose launch is given one of them or which is of numbers alone",
        )
    }));
    (out, whole.len())
}

#[test]
fn every_contract_with_a_half_keeps_its_facts() {
    let sizes = [1, 2, 3, 4, 7, 8, 16, 24, 32, 64, 96, 128, 512, 2_048];
    let (mut wrong, mut seen) = (BTreeSet::new(), vec![]);
    for k in KERNELS {
        let (name, declared, most) = (k.text.name, k.text.declared, k.most);
        let mut asked = 0;
        for row in 0..99 {
            // One size of each row: the facts of a text are the same at all, but for the numbers in
            // them.
            let pools = [1_024, 35_840, 49_152];
            let mut at = sizes
                .iter()
                .flat_map(|r| sizes.iter().flat_map(move |q| pools.map(|p| [*r, *q, p])));
            let args = |[r, q, p]: [i64; 3]| -> Vec<i64> {
                (0..most.len())
                    .map(|i| {
                        if most[i] > MOST_ROWS {
                            p
                        } else {
                            [r, q][i.min(1)]
                        }
                    })
                    .collect()
            };
            let Some(of) = at
                .find_map(|sizes| declared(row, &args(sizes)))
                .filter(|of| of.once_launches > 0)
            else {
                continue;
            };
            let (lost, facts) = lost(&format!("{name}, row {row}"), &of);
            wrong.extend(lost);
            asked += facts;
        }
        if asked > 0 {
            seen.push(name);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    println!("{} contracts with a half: {seen:?}", seen.len());
    // By name, so that the test fails when one of these contracts drops out of the question.
    for known in [
        "chosen_attention",
        "entries_attention",
        "fa3_split",
        "latent_split",
        "router_weights",
    ] {
        assert!(seen.contains(&known), "{known} was not asked");
    }
}
