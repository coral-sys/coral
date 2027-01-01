//! **A picture's rows on the TPU, as a finished block is asked for them** (`attends_group` of the
//! kernel library: `GROUP` rows, whole in the step). No law of the engine gives these facts, so
//! each block of a step with a picture is worked through for them. Asked of every plan for such
//! steps, over two layers: a right block passes, one lie against each line is refused by that very
//! line, and a plan that says another `GROUP` than the rule has takes no picture.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "support/records.rs"]
mod records;

use crate::records::{in_one, key_parts, most_of, OwnRuns, PlanRecords, KNOWN, PLACE, SETTINGS, TOKEN};
use coral_gemma3_tpu::pictures::{kernels_without_picture, picture_plans, PICTURE_PAGES};
use coral_gemma3_tpu::{KIND, PAGE_ROWS, PARTS, REQUESTS};
use coral_kernel_tpu::catalog::TARGET_V6E;
use coral_model_gemma3::pictures::Gemma3Pictures;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenFamily;
use coral_test_plans::config;
use coral_test_plans::picture_plan::with_layers;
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
use coral_planner_lm::plan::PlanRole;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::data::NodeIdData;
use coral_plan_ir::data::AssertData;
use coral_test_plans::read::ReadPlans;
use vstd::prelude::Ghost;

/// The words of the published model, and the rows of a picture.
const VOCAB: u32 = 262_208;
const PLACES: u32 = 256;

/// A change of what the session says of a step's rows.
type Plant = fn(&mut [TokenAuxiliaryInput]);

/// One row of a record: the places before it, its words, the first of a picture's among them, and
/// the picture's unit.
struct Row {
    old: usize,
    words: Vec<u32>,
    picture: Option<(usize, u32)>,
    /// How many rows the picture has.
    places: u32,
}

fn row(old: usize, words: usize, picture: Option<(usize, u32)>) -> Row {
    row_of(old, words, picture, PLACES)
}

fn row_of(old: usize, words: usize, picture: Option<(usize, u32)>, places: u32) -> Row {
    let word = |i: usize| match picture {
        Some((at, _)) if (at..at + places as usize).contains(&i) => VOCAB + (i - at) as u32,
        _ => 5 + (i % 1_000) as u32,
    };
    Row {
        old,
        words: (0..words).map(word).collect(),
        picture,
        places,
    }
}

/// Opens and closes the block of `rows` by plan `q`: how many facts are worked out on it, or what
/// refused it.
fn asked(
    p: &ReadPlans,
    q: usize,
    kind: InvocationKind,
    rows: &[Row],
    plant: Plant,
) -> Result<usize, String> {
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
                .filter(|(at, _)| (*at..at + r.places as usize).contains(&i));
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
                    let last = begin + r.places - 1;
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
    plant(&mut told);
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
            (lists.len()..REQUESTS as usize).for_each(|_| all.units.push_list(&[]));
            all
        })
        .collect();
    // The plan says how many pages each store has, and a step may speak of fewer. The store with a
    // sliding window comes first there, so the sizes of `PAGES` would stand the other way round.
    let size = |c: &StoreCells| OwnedPages {
        cells: c.at.cells,
        pages: PICTURE_PAGES[1] as u32,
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
        aux_inputs: &told,
        owned: OwnedStores {
            pages: &sizes,
            units: 0,
        },
        most: most_of(&batch),
    };
    let mut marks = PageMarks::new();
    in_one(&mut side, &o.writer, &g, &mut marks, q).map_err(|e| format!("plan {q}: {e:?}"))?;
    Ok(side.asked().len())
}

/// Which line of the contract the fact is, by its box and its guards.
fn line(a: &AssertData) -> &'static str {
    let AssertData::AllHold { bounds, guards, .. } = a else {
        return "another kind of fact";
    };
    let [b] = &bounds[..] else {
        return "another fact";
    };
    let each = !b.terms.is_empty();
    match (each, b.constant, guards.len()) {
        (true, 0, 0) => "at most GROUP from the row",
        (true, -1, 1) => "the next row's end",
        (false, 1, 1) => "GROUP from the step's first row",
        (true, -1, 2) => "GROUP behind a row that ends its own",
        _ => "another fact",
    }
}

/// The line that refuses the block of `rows` by plan `q` with `plant` in it.
fn refused(p: &ReadPlans, q: usize, rows: &[Row], plant: Plant) -> &'static str {
    let why = asked(p, q, InvocationKind::Tokens, rows, plant).expect_err("a wrong block");
    let of = |name: &str| -> Option<usize> {
        why.split(name)
            .nth(1)?
            .split([',', ' '])
            .next()?
            .parse()
            .ok()
    };
    let (Some(unit), Some(fact)) = (of("unit: "), of("fact: ")) else {
        panic!("plan {q}: {why}")
    };
    let c = p.deployment.plans[q].units[unit].contract.0 as usize;
    line(&p.deployment.contracts[c].events[0].int_post[fact])
}

/// A record of `requests` requests: the first `pictures` with `words` tokens of a prompt, a picture
/// among them, or without one, and the others with a token of an answer each.
fn record(requests: usize, (pictures, words): (usize, usize), with: bool) -> Vec<Row> {
    let prompt = |i: usize| row(32 + 16 * i, words, with.then_some((20, 0)));
    let answer = |i: usize| row(100 + 9 * i, 1, None);
    (0..pictures)
        .map(prompt)
        .chain((pictures..requests).map(answer))
        .collect()
}

fn plans() -> ReadPlans {
    let source = config(&with_layers(2, 2).expect("a config")).expect("a config");
    let model = Gemma3Pictures
        .read(source.clone())
        .unwrap_or_else(|e| panic!("{e:?}"));
    let at = Placement {
        device_kind: TARGET_V6E.into(),
        backend: KIND.target().into(),
        devices: vec![1; PARTS],
        rows_per_page: PAGE_ROWS,
        pages: PICTURE_PAGES.to_vec(),
        slots: REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    };
    let p = picture_plans(source, &model, &kernels_without_picture(), &at);
    p.unwrap_or_else(|e| panic!("{e}")).into()
}

/// The plans of steps with a picture.
fn with_a_picture(p: &ReadPlans) -> Vec<usize> {
    let is = |r: &PlanRole| matches!(r, PlanRole::Using(_));
    let all: Vec<usize> = (0..p.plans.len())
        .filter(|q| is(&p.plans[*q].role))
        .collect();
    assert!(!all.is_empty(), "no plan with a picture");
    all
}

/// 300 rows with a picture of `places` from row `at` on, and a row of an answer behind them.
fn beside_text(at: usize, places: u32) -> Vec<Row> {
    vec![row_of(32, 300, Some((at, 0)), places), row(100, 1, None)]
}

#[test]
fn a_whole_picture_passes_and_each_lie_is_refused_by_its_own_line() {
    let p = plans();
    for q in with_a_picture(&p) {
        let right = [
            record(8, (1, 300), true),
            record(32, (1, 300), true),
            beside_text(0, PLACES),
        ];
        for rows in &right {
            let many = asked(&p, q, InvocationKind::Tokens, rows, |_| {})
                .unwrap_or_else(|e| panic!("a right block: {e}"));
            assert!(many > 0, "plan {q}: no fact worked out");
        }
        let long: Plant = |t| {
            let first = t[20].pos;
            for x in &mut t[20..290] {
                (x.first, x.last) = (first, first + 269);
            }
        };
        let halves: Plant = |t| t[20..120].iter_mut().for_each(|x| x.last = x.first + 99);
        let lies: [(&str, Vec<Row>, Plant, &str); 5] = [
            (
                "270 rows",
                beside_text(20, PLACES),
                long,
                "at most GROUP from the row",
            ),
            (
                "a row with another end",
                beside_text(20, PLACES),
                |t| t[70].last -= 1,
                "the next row's end",
            ),
            (
                "100 rows that begin the step",
                beside_text(0, 100),
                |_| {},
                "GROUP from the step's first row",
            ),
            (
                "100 rows behind text",
                beside_text(20, 100),
                |_| {},
                "GROUP behind a row that ends its own",
            ),
            (
                "two halves",
                beside_text(20, PLACES),
                halves,
                "GROUP behind a row that ends its own",
            ),
        ];
        for (what, rows, plant, by) in lies {
            assert_eq!(refused(&p, q, &rows, plant), by, "plan {q}, {what}");
        }
    }
}

/// **A plan that says another number of rows than the rule's 256 takes no picture**, and goes on
/// taking text.
#[test]
fn a_plan_with_another_group_takes_no_picture() {
    for (other, by) in [
        (PLACES as i64 - 1, "at most GROUP from the row"),
        (PLACES as i64 + 1, "GROUP behind a row that ends its own"),
    ] {
        let mut p = plans();
        let mut changed = 0;
        for c in &mut p.deployment.contracts {
            for a in c.events.iter_mut().flat_map(|e| &mut e.int_post) {
                let of = line(a);
                let AssertData::AllHold { conclusion, .. } = a else {
                    continue;
                };
                let group = PLACES as i64;
                match (of, conclusion.linear.constant) {
                    ("at most GROUP from the row", c) if c == group => {
                        conclusion.linear.constant = other
                    }
                    (x, c) if x.starts_with("GROUP") && c == -group => {
                        conclusion.linear.constant = -other
                    }
                    _ => continue,
                }
                changed += 1;
            }
        }
        assert!(changed > 0, "no line has the number");
        for q in with_a_picture(&p) {
            assert_eq!(
                refused(&p, q, &beside_text(20, PLACES), |_| {}),
                by,
                "GROUP {other}"
            );
            let text = vec![row(32, 300, None), row(100, 1, None)];
            asked(&p, q, InvocationKind::Tokens, &text, |_| {}).expect("a block of text");
        }
    }
}
