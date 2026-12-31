//! The block that checked code writes for a record of the paged plans, over every serving plan of
//! Llama 3.1 8B on one MI210 and on two, all 32 layers: it meets the facts that each plan's own
//! uploads state of the tables, checked by the engine's own check. And the words of rows without a
//! step.
use crate::plans;
use coral_runtime_table_checks::staged_facts::{facts_hold, FactScratch, StagedTable, Upload};
use coral_planner_lm::plan::frame::{Home, Side};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::{AffineData, AssertData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_test_plans::llama::pages;
use coral_test_plans::read::{ReadPlan, ReadPlans};
use crate::records::{TokenBlocks, TokenRows};
use coral_test_plans::tiny::paged::{build_paged, PAGES as TINY_PAGES};
use std::collections::BTreeSet;
use vstd::prelude::Ghost;

/// The cells of a page.
const CELLS: usize = 16;

/// One request's steps in a record, the last of which gives an output.
struct Held {
    old: usize,
    tokens: Vec<u32>,
    pages: Vec<u32>,
}

impl Held {
    /// `steps` new steps after `old`, on the pages from `page` on; the tokens are 100, 101 and so
    /// on.
    fn new(old: usize, steps: usize, page: usize, cells: usize) -> Held {
        let pages = (0..(old + steps).div_ceil(cells))
            .map(|i| (page + i) as u32)
            .collect();
        Held {
            old,
            tokens: (0..steps as u32).map(|i| 100 + i).collect(),
            pages,
        }
    }
}

/// The inboxes of a record: each buffer and its bytes.
type Inboxes = Vec<(BufferIx, Vec<u8>)>;

/// What checked code writes for the record `held` of plan `plan`.
fn written(r: &TokenBlocks<'_>, plan: usize, held: &[Held]) -> Result<Inboxes, String> {
    let rows: Vec<TokenRows<'_>> = held
        .iter()
        .map(|h| TokenRows {
            pages: &h.pages,
            old: h.old,
            tokens: &h.tokens,
        })
        .collect();
    r.inboxes(plan, &rows, &[7; 7])
}

/// The largest record of the class with rows of unequal length, as many as it can have, and one
/// that runs nothing if the class has a row and a step to spare.
fn full(class: BatchBucketWire) -> Vec<Held> {
    let (rows, steps) = (class.requests as usize, class.tokens as usize);
    let mut page = 0;
    let mut out = vec![];
    for r in 0..rows {
        let n = match r {
            0 => steps - (rows - 1) * (steps / rows),
            1 if rows > 2 && steps > rows => 0,
            _ => steps / rows,
        };
        let held = Held::new(3 * r, n, page, CELLS);
        page += held.pages.len();
        out.push(held);
    }
    out
}

/// The buffers that the words of a fact lie in.
fn buffers(a: &AssertData) -> BTreeSet<u64> {
    let of = |ts: Vec<&AffineData>| {
        ts.iter()
            .flat_map(|t| t.words.iter().map(|(_, w)| w.buffer.0))
            .collect()
    };
    match a {
        AssertData::AllHold {
            guards,
            conclusion: t,
            ..
        }
        | AssertData::Distinct {
            guards, value: t, ..
        } => of(guards.iter().chain([t]).collect()),
        _ => BTreeSet::new(),
    }
}

/// The facts that the uploads of `plan` state of the tables in the record's block, each with the
/// words read where `block` puts them. A fact that reads a table outside the block, and an `Apart`
/// or `Stores` fact, is not checked here.
fn check(p: &ReadPlans, plan: usize, held: &[Held], inboxes: &Inboxes) -> Result<usize, String> {
    let (d, out) = (&p.deployment, &p.plans[plan]);
    // An upload states its facts of the device's buffer, which gets the bytes of the host's.
    let on_device = |b: BufferIx| {
        let (rank, picks) = out.homes.iter().find_map(|(r, h, x)| match h {
            Home::Block(picks, Side::Inbox) if *x == b => Some((*r, *picks)),
            _ => None,
        })?;
        out.homes
            .iter()
            .find(|(r, h, _)| *r == rank && *h == Home::Block(picks, Side::Device))
            .map(|(_, _, x)| *x)
    };
    let mut tables = vec![];
    for (inbox, bytes) in inboxes {
        let device = on_device(*inbox).ok_or(format!("no device side of buffer {}", inbox.0))?;
        tables.push(StagedTable {
            buffer: device,
            offset: 0,
            bytes,
        });
    }
    let steps: usize = held.iter().map(|h| h.tokens.len()).sum();
    let emitting = held.iter().filter(|h| !h.tokens.is_empty()).count();
    let params = [
        d.plans[plan].frame.params[0].1,
        steps as i64,
        held.len() as i64,
        emitting as i64,
    ];
    let staged: BTreeSet<u64> = tables.iter().map(|t| t.buffer.0).collect();
    let stated = d.plans[plan]
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let facts: Vec<AssertData> = stated
        .flat_map(|e| &e.int_post)
        .filter(|a| !buffers(a).is_empty() && buffers(a).is_subset(&staged))
        .cloned()
        .collect();
    let up = Upload {
        params: &params,
        tables: &tables,
        before: &[],
        needs_proof: &[],
        start: Ghost::assume_new(),
        end: Ghost::assume_new(),
        args: Ghost::assume_new(),
    };
    facts_hold(&facts, &up, &mut FactScratch::new()).map_err(|e| format!("plan {plan}: {e:?}"))?;
    Ok(facts.len())
}

fn serving(p: &ReadPlans) -> Vec<(usize, BatchBucketWire)> {
    let class = |(i, o): (usize, &ReadPlan)| match o.role {
        PlanRole::Serving(b) => Some((i, b)),
        _ => None,
    };
    p.plans.iter().enumerate().filter_map(class).collect()
}

fn every_plan(gpus: u64, count: usize) -> Result<(), String> {
    let p = plans(gpus)?;
    let r = TokenBlocks::open(p, pages(gpus))?;
    assert_eq!(serving(p).len(), count);
    for (plan, class) in serving(p) {
        for held in [full(class), vec![Held::new(5, 1, 40, CELLS)]] {
            let n = check(p, plan, &held, &written(&r, plan, &held)?)?;
            assert!(n > 0, "plan {plan} states nothing of the block");
        }
    }
    Ok(())
}

#[test]
fn every_one_gpu_plan_gets_words_that_meet_its_facts() -> Result<(), String> {
    every_plan(1, 31)
}

#[test]
fn every_two_gpu_plan_gets_words_that_meet_its_facts() -> Result<(), String> {
    every_plan(2, 33)
}

/// The facts do judge the block: one changed word of a table is refused.
#[test]
fn a_changed_word_is_refused() -> Result<(), String> {
    let p = plans(1)?;
    let (plan, class) = serving(p)
        .into_iter()
        .find(|(_, c)| (c.requests, c.tokens) == (32, 64))
        .ok_or("no such class")?;
    let held = full(class);
    let good = written(&TokenBlocks::open(p, pages(1))?, plan, &held)?;
    for (role, word, bytes) in [
        // Two steps in one cell, rows that start after they end, an output of no step.
        ("slots", 1, 0i64.to_le_bytes().to_vec()),
        ("starts", 3, 1000i32.to_le_bytes().to_vec()),
        ("pick_rows", 0, 1000i32.to_le_bytes().to_vec()),
    ] {
        let mut bad = good.clone();
        let (_, _, b, at) = place(p, plan, &Home::Shared(role.into()))?;
        let inbox = bad.iter_mut().find(|x| x.0 == *b).ok_or(role)?;
        inbox.1[*at as usize + word * bytes.len()..][..bytes.len()].copy_from_slice(&bytes);
        assert!(check(p, plan, &held, &bad).is_err(), "{role} {word}");
    }
    check(p, plan, &held, &good).map(|_| ())
}

/// Where the plans' builder put a table or leaf: its inbox, and its first byte there.
fn place<'a>(
    p: &'a ReadPlans,
    plan: usize,
    home: &Home,
) -> Result<&'a (u64, Home, BufferIx, u64), String> {
    p.plans[plan]
        .staged
        .iter()
        .find(|(_, h, _, _)| h == home)
        .ok_or(format!("{home:?}"))
}

/// The first `n` words of `width` bytes of a table or leaf.
fn words(
    p: &ReadPlans,
    plan: usize,
    inboxes: &Inboxes,
    home: Home,
    width: usize,
    n: usize,
) -> Result<Vec<i64>, String> {
    let (_, _, b, at) = place(p, plan, &home)?;
    let (_, bytes) = inboxes
        .iter()
        .find(|x| x.0 == *b)
        .ok_or(format!("{home:?}"))?;
    let word = |c: &[u8]| {
        c.iter()
            .rev()
            .fold(if c[width - 1] > 127 { -1 } else { 0 }, |x, b| {
                x << 8 | i64::from(*b)
            })
    };
    Ok(bytes[*at as usize..][..n * width]
        .chunks(width)
        .map(word)
        .collect())
}

/// Rows without a step get what a kernel skips: cell -1, length 0, and a start where the last steps
/// end.
#[test]
fn rows_without_a_step_are_padded() -> Result<(), String> {
    let p = build_paged()?;
    let r = TokenBlocks::open(&p, TINY_PAGES as u32)?;
    // Pages of 4 cells: place 7 on page 9, places 2 and 3 on page 12.
    let x = written(&r, 0, &[Held::new(7, 1, 8, 4), Held::new(2, 2, 12, 4)])?;
    let words = |home: Home, width: usize, n: usize| words(&p, 0, &x, home, width, n);
    assert_eq!(words(Home::Shared("slots".into()), 8, 4)?, [39, 50, 51, -1]);
    assert_eq!(words(Home::Shared("lens".into()), 4, 4)?, [8, 4, 0, 0]);
    assert_eq!(words(Home::Shared("starts".into()), 4, 5)?, [0, 1, 3, 3, 3]);
    assert_eq!(words(Home::Value(0, 0), 4, 4)?, [100, 100, 101, 0]);
    assert_eq!(words(Home::Value(1, 0), 8, 4)?, [7, 2, 3, 0]);
    Ok(())
}

/// A request that runs no step keeps its place: its length stands, and it has no rows and no
/// output.
#[test]
fn a_request_without_a_step_keeps_its_length() -> Result<(), String> {
    let p = build_paged()?;
    let r = TokenBlocks::open(&p, TINY_PAGES as u32)?;
    let x = written(
        &r,
        0,
        &[
            Held::new(0, 3, 8, 4),
            Held::new(6, 0, 20, 4),
            Held::new(9, 1, 90, 4),
        ],
    )?;
    let words = |role: &str, n: usize| words(&p, 0, &x, Home::Shared(role.into()), 4, n);
    assert_eq!(words("lens", 4)?, [3, 6, 10, 0]);
    assert_eq!(words("starts", 5)?, [0, 3, 3, 4, 4]);
    assert_eq!(words("pick_rows", 3)?, [2, 3, 0]);
    Ok(())
}
