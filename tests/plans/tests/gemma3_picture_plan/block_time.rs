//! **What the block of a record with a picture costs the host**, beside that of the same record of
//! tokens alone: the real sizes, the plans of two layers. Every fact of the tables of values that
//! no law gives is worked out on each such block. Read the times of a release build.
use crate::records::{
    back, in_one, key_parts, most_of, OwnRuns, PlanRecords, KNOWN, PLACE, SETTINGS, TOKEN,
};
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::elems::Elems;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_aux_inputs::TokenAuxiliaryInput;
use coral_runtime_table_checks::staged_facts::record_check::{LentLists, BatchPages, StoreCells};
use coral_runtime_table_checks::staged_facts::record_feed::TokenFeed;
use coral_runtime_table_checks::staged_facts::record_group::CheckedStep;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_leaves::LeafInputs;
use coral_runtime_table_checks::staged_facts::record_states::UnitWordsByStore;
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUploads;
use coral_runtime_table_checks::staged_facts::written::rows_give::PageMarks;
use coral_runtime_table_checks::staged_facts::written::uploads::ask_facts;
use coral_planner_lm::plan::PlanRole;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::{AssertData, LinearData};
use coral_test_plans::gemma3_27b::PAGES;
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside};
use coral_test_plans::read::ReadPlans;
use std::time::{Duration, Instant};
use vstd::prelude::Ghost;

/// The words of the published model, and the rows of a picture.
const VOCAB: u32 = 262_208;
const PLACES: u32 = 256;
const RUNS: usize = 51;

/// One row of a record: the places before it, its words, the first of a picture's among them, and
/// the picture's unit.
struct Row {
    old: usize,
    words: Vec<u32>,
    picture: Option<(usize, u32)>,
}

fn row(old: usize, words: usize, picture: Option<(usize, u32)>) -> Row {
    let word = |i: usize| match picture {
        Some((at, _)) if (at..at + PLACES as usize).contains(&i) => VOCAB + (i - at) as u32,
        _ => 5 + (i % 1_000) as u32,
    };
    Row {
        old,
        words: (0..words).map(word).collect(),
        picture,
    }
}

/// The least and the middle time to open and close the block of `rows` by plan `q`, and how many
/// facts are worked out on it.
fn timed(
    p: &ReadPlans,
    q: usize,
    kind: InvocationKind,
    rows: &[Row],
    by_fact: bool,
) -> Result<(Duration, Duration, usize), String> {
    let keys = key_parts(&p.deployment)?;
    let o = PlanRecords::open(&p.deployment, &keys, q, kind)?;
    let mut side = o.side().map_err(|e| format!("{e:?}"))?;
    let (mut batch, mut values, mut told) = (
        Batch {
            requests: vec![],
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        },
        vec![],
        vec![],
    );
    let mut first = 1;
    let mut say = |step: usize, node: u64, elems: Vec<i64>| {
        let elems = if let [x] = elems[..] {
            Elems::one(x)
        } else {
            Elems::List(elems)
        };
        values.push(LeafValue {
            step,
            node: NodeIdData {
                base: NodeIx(node),
                sub: 0,
            },
            elems,
        });
    };
    for (req, r) in (0..).zip(rows) {
        let count = r.words.len();
        let gives = OutputSteps::last(count, true);
        batch.requests.push(BatchEntry {
            first,
            count,
            old: r.old,
            gives,
            way: None,
            chain: Ghost::assume_new(),
        });
        for (i, word) in r.words.iter().enumerate() {
            say(first + i, TOKEN, vec![i64::from(*word)]);
            say(first + i, PLACE, vec![(r.old + i) as i64]);
            let pos = (r.old + i) as u32;
            let of = r
                .picture
                .filter(|(at, _)| (*at..at + PLACES as usize).contains(&i));
            told.push(match of {
                None => TokenAuxiliaryInput {
                    unit: None,
                    at: *word,
                    first: pos,
                    last: pos,
                    req,
                    pos,
                },
                Some((at, unit)) => {
                    let begin = (r.old + at) as u32;
                    let last = begin + PLACES - 1;
                    TokenAuxiliaryInput {
                        unit: Some((0, unit)),
                        at: word + PLACES * unit,
                        first: begin,
                        last,
                        req,
                        pos,
                    }
                }
            });
        }
        say(
            first + count - 1,
            SETTINGS,
            vec![0, 0, i64::from(1f32.to_bits()), 0, 0, 0, 0],
        );
        first += count;
    }
    // Each row has pages of its own, the same numbers in both stores.
    let cells = o.places.cells[0].at.cells as usize;
    let mut next = 0;
    let lists: Vec<Vec<u32>> = rows
        .iter()
        .map(|r| {
            let n = (r.old + r.words.len()).div_ceil(cells) as u32;
            next += n;
            (next - n..next).collect()
        })
        .collect();
    let stores: Vec<BatchPages<'_>> = o
        .places
        .cells
        .iter()
        .map(|_| {
            let mut all = BatchPages::whole(LentLists::new());
            lists.iter().for_each(|l| all.units.push_list(l));
            (lists.len()..crate::records::TABLE_ROWS).for_each(|_| all.units.push_list(&[]));
            all
        })
        .collect();
    // The plan says how many pages each store has, and a step may speak of fewer. The store with a
    // sliding window comes first there, so the sizes of `PAGES` would stand the other way round.
    let size = |c: &StoreCells| OwnedPages {
        cells: c.at.cells,
        pages: PAGES[1] as u32,
        pages_may_leave: c.at.window.is_some(),
    };
    let sizes: Vec<OwnedPages> = o.places.cells.iter().map(size).collect();
    let runs = OwnRuns::of(&batch, &o.writer.leaves_plan, &values);
    let leaves = LeafInputs {
        facts: o.entry,
        opened: &o.leaves,
        at: &o.at,
        runs: &runs.lent(),
        late: &[],
        values: &values,
        env: Ghost::assume_new(),
        cx: Ghost::assume_new(),
    };
    let keys = InvocationKeys::Tokens(&batch);
    let words = UnitWordsByStore::new();
    // No row takes its token on the card, as the table of a plan that has one is told.
    let ups = vec![None; batch.requests.iter().map(|r| r.count).sum()];
    let g = CheckedStep {
        places: &o.places,
        params: &o.params,
        ranges: o.ranges,
        leaves: &leaves,
        uploads: BlockUploads {
            contracts: o.contracts,
            list: &o.uploads,
        },
        fed: KNOWN,
        feed: o.places.feed.map(|_| TokenFeed {
            ups: &ups,
            prev: &[],
        }),
        links: Ghost::assume_new(),
        keys: &keys,
        buffer_part: 0,
        pages: &stores,
        words: &words,
        aux_inputs: if kind == InvocationKind::Tokens && rows.iter().all(|r| r.picture.is_none()) {
            &[]
        } else {
            &told
        },
        owned: OwnedStores {
            pages: &sizes,
            units: 0,
        },
        most: most_of(&batch),
    };
    let mut marks = PageMarks::new();
    let mut all: Vec<Duration> = vec![];
    for _ in 0..RUNS {
        let from = Instant::now();
        let made = in_one(&mut side, &o.writer, &g, &mut marks, q)
            .map_err(|e| format!("plan {q}: {e:?}"))?;
        all.push(from.elapsed());
        back(&mut side, made.into_bytes());
    }
    all.sort_unstable();
    if by_fact {
        let made = in_one(&mut side, &o.writer, &g, &mut marks, q)
            .map_err(|e| format!("plan {q}: {e:?}"))?;
        let params = g
            .params
            .of(g.keys, &g.most, g.buffer_part, 0)
            .map_err(|e| format!("{e:?}"))?;
        let mut facts: Vec<(Duration, String)> = vec![];
        for one in side.asked() {
            let mut times = [Duration::ZERO; 11];
            for t in &mut times {
                let from = Instant::now();
                ask_facts(made.bytes(), &params, &g.uploads, std::slice::from_ref(one))
                    .map_err(|e| format!("{e:?}"))?;
                *t = from.elapsed();
            }
            times.sort_unstable();
            let unit = o.uploads[one.0].unit;
            let contract = p.deployment.plans[q].units[unit].contract.0 as usize;
            facts.push((
                times[5],
                format!(
                    "unit {unit} fact {}: {}",
                    one.1,
                    shape(&o.contracts[contract].events[0].int_post[one.1])
                ),
            ));
        }
        facts.sort_unstable();
        let sum: Duration = facts.iter().map(|f| f.0).sum();
        println!("BY FACT plan {q}: {} facts, {sum:?} together", facts.len());
        facts
            .iter()
            .rev()
            .take(16)
            .for_each(|(t, what)| println!("BY FACT plan {q}: {t:?}, {what}"));
        back(&mut side, made.into_bytes());
    }
    Ok((all[0], all[RUNS / 2], side.asked().len()))
}

/// How far a fact walks: the largest of each of its coordinates, how many guards it has, and how
/// many words of the block these and what it says read.
fn shape(a: &AssertData) -> String {
    let AssertData::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = a
    else {
        return "another kind of fact".into();
    };
    let below = |l: &LinearData| match &l.terms[..] {
        [] => l.constant.to_string(),
        _ => format!("{} params, {:+}", l.terms.len(), l.constant),
    };
    let read = guards.iter().map(|g| g.words.len()).sum::<usize>();
    let (over, says) = (
        bounds.iter().map(below).collect::<Vec<_>>(),
        conclusion.words.len(),
    );
    format!(
        "over {over:?}, {} guards that read {read} words, what it says reads {says}",
        guards.len()
    )
}

/// A record of `requests` requests: the first `pictures` with `words` tokens of a prompt, a picture
/// among them, or without one, and the others with a token of an answer each.
fn record(requests: usize, (pictures, words): (usize, usize), with: bool) -> Vec<Row> {
    let prompt = |i: usize| row(32 + 16 * i, words, with.then_some((20, i as u32)));
    let answer = |i: usize| row(100 + 9 * i, 1, None);
    (0..pictures)
        .map(prompt)
        .chain((pictures..requests).map(answer))
        .collect()
}

/// **What the block of a record with pictures costs**, beside that of the same steps without one,
/// by the text's own plan: of a small record, and of one that is full.
#[test]
fn the_block_of_a_record_with_a_picture() -> Result<(), String> {
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let p = plans(&m, PAGES)?;
    for (q, plan) in p.plans.iter().enumerate() {
        let (kind, with, b) = match &plan.role {
            PlanRole::Using(b) => ("with pictures", true, b),
            PlanRole::Serving(b) if b.tokens >= 300 && b.requests >= 32 => {
                ("of words alone", false, b)
            }
            _ => continue,
        };
        // A plan for one picture and little more takes a shorter prompt.
        let long = 300.min(b.tokens as usize - 32);
        let full = (b.tokens as usize - 32) / long;
        for (requests, pictures) in [(8, 1), (32, 1), (32, full)] {
            let rows = record(requests, (pictures, long), with);
            let words: usize = rows.iter().map(|r| r.words.len()).sum();
            let (least, middle, asked) = timed(
                &p,
                q,
                InvocationKind::Tokens,
                &rows,
                with && pictures == full && requests == 32,
            )?;
            println!(
                "BLOCK plan {q}, {} steps, {requests} requests, {pictures} prompts, {words} words, {kind}: {middle:?} (least {least:?}), {asked} facts worked out",
                b.tokens
            );
        }
    }
    Ok(())
}
