//! The block that a session writes for a step, against numbers written out here: every table and
//! leaf where the plans' builder put it, the filler past the last step and row, and zeros in every
//! other byte of the block. On every serving plan of Llama 3.1 8B on one MI210 and on two, of the
//! tiny model, and on the block diffusion plans. The same plans take full records, single steps,
//! records with a part of a prompt, and records with a request that is paused in them. A plan keeps
//! its block from one of them to the next, so what an earlier record left is seen too.
//!
//! Controls: a record of two requests on a plan for one prompt, a record without a block table, and
//! one with a table that lacks a page are refused. A constant word that the writer does not write
//! as the plan asks refuses the record, and facts about that word which no number meets refuse the
//! plan at verified startup.
use crate::plans;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::leaves::LeafValue;
use coral_runtime_table_checks::staged_facts::record_check::{LentLists, BatchPages};
use coral_runtime_table_checks::staged_facts::record_group::{StepInvocationsFault, TableState};
use coral_runtime_table_checks::staged_facts::record_keys::{OneRequestEntry, InvocationKeys};
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUpload;
use coral_runtime_table_checks::staged_facts::written::rows_give::StepFault;
use coral_runtime_table_checks::staged_facts::FactCause;
use coral_planner_block_diffusion::plan::{INPUT_PLAN, ROUND_PLAN};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_spec::model::value::WordKindData;
use coral_plan_units::key_forms::KeyParts;
use coral_test_plans::block;
use coral_test_plans::llama::pages;
use coral_test_plans::read::ReadPlans;
use crate::records::{
    key_parts, listed, table, value, Given, PlanRecords, KNOWN, PLACE, SETTINGS, TABLE_ROWS, TOKEN,
};
use coral_test_plans::tiny::paged::{build_paged, PAGES as TINY_PAGES};
use std::sync::LazyLock;
use vstd::prelude::Ghost;
use coral_plan_ir::data::{AffineData, AssertData, LinearData, WordData};

/// The numbers of a request's sampling settings.
pub(crate) const NUMBERS: usize = 7;

/// The step built as a session does it: why it is refused, with the bytes that are there then.
fn build(
    o: &PlanRecords<'_>,
    keys: &InvocationKeys<'_>,
    g: &Given<'_>,
    table_state: &TableState,
) -> Result<(), (StepInvocationsFault, Vec<u8>)> {
    // The memory of an earlier block, long enough: it comes back, and nothing of what it held stays
    // in a block.
    let old = vec![0xA5; o.writer.block_len + 9];
    let memory = old.as_ptr();
    let r = o.build(keys, g, old, table_state);
    if let Err((e, back)) = &r {
        assert_eq!(back.as_ptr(), memory, "plan {}: {e:?}", o.q);
    }
    r
}

/// The step is accepted. This gives its block.
fn accepted(
    o: &PlanRecords<'_>,
    keys: &InvocationKeys<'_>,
    g: &Given<'_>,
    table_state: &TableState,
    what: &str,
) -> Vec<u8> {
    assert_eq!(
        build(o, keys, g, table_state).map_err(|e| e.0),
        Ok(()),
        "plan {}, {what}",
        o.q
    );
    o.written(keys, g, table_state)
        .unwrap_or_else(|e| panic!("plan {}, {what}: {e:?}", o.q))
}

/// The blocks are one, or the first byte that differs.
fn same(o: &PlanRecords<'_>, own: &[u8], want: &[u8], what: &str) {
    let at = own.iter().zip(want).position(|(a, b)| a != b);
    assert!(
        own == want,
        "plan {}, {what}: byte {at:?} of {}, {}",
        o.q,
        own.len(),
        want.len()
    );
}

// ---------------------------------------------------------------- Records of tokens

/// The deployment of a model of tokens.
struct Tokens<'a> {
    p: &'a ReadPlans,
    keys: KeyParts,
    table_state: TableState,
}

impl<'a> Tokens<'a> {
    fn new(p: &'a ReadPlans, pool: u32) -> Result<Tokens<'a>, String> {
        Ok(Tokens {
            p,
            keys: key_parts(&p.deployment)?,
            table_state: table(pool),
        })
    }

    /// Each serving plan, with the requests and steps it has room for.
    fn served(&self) -> Vec<(usize, usize, usize)> {
        let class = |(i, r): (usize, &PlanRole)| match r {
            PlanRole::Serving(b) => Some((i, b.requests as usize, b.tokens as usize)),
            _ => None,
        };
        self.p
            .plans
            .iter()
            .map(|o| &o.role)
            .enumerate()
            .filter_map(class)
            .collect()
    }
}

/// A step of a deployment of tokens.
struct Step {
    what: &'static str,
    batch: Batch,
    pages: Vec<Vec<u32>>,
}

/// The step of the rows (`old`, `count`, `emits`), each on pages of its own.
fn step(o: &PlanRecords<'_>, what: &'static str, rows: &[(usize, usize, bool)]) -> Step {
    let cells = o.places.cells[0].at.cells as usize;
    let n = rows.len();
    // The requests' pages lie among each other's, as a pool gives them out, the later ones of a
    // request lower.
    let pages = rows
        .iter()
        .enumerate()
        .map(|(s, (old, count, _))| {
            (0..(old + count).div_ceil(cells))
                .rev()
                .map(|j| (1 + s + j * n) as u32)
                .collect()
        })
        .collect();
    let row = |(s, &(old, count, emits)): (usize, &(usize, usize, bool))| BatchEntry {
        first: 100_000 * (s + 1),
        count,
        old,
        gives: OutputSteps::last(count, emits),
        way: None,
        chain: Ghost::assume_new(),
    };
    Step {
        what,
        batch: Batch {
            requests: rows.iter().enumerate().map(row).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        },
        pages,
    }
}

/// The records of a plan with room for `rows` requests and `steps` steps.
fn steps_of(o: &PlanRecords<'_>, rows: usize, steps: usize) -> Vec<Step> {
    let share = |r: usize| {
        if r == 0 {
            steps - (rows - 1) * (steps / rows)
        } else {
            steps / rows
        }
    };
    let mut out = vec![
        step(
            o,
            "a full record",
            &(0..rows)
                .map(|r| (3 + r % 5, share(r), share(r) > 0))
                .collect::<Vec<_>>(),
        ),
        step(o, "one step", &[(16, 1, true)]),
    ];
    if rows == steps {
        return out;
    }
    if steps > 1 {
        out.push(step(o, "a whole prompt", &[(0, steps, true)]));
        out.push(step(o, "a part of a prompt", &[(1, steps - 1, false)]));
    }
    if rows >= 4 && steps >= 4 {
        let mixed = [
            (31, 1, true),
            (0, steps - 3, false),
            (7, 0, false),
            (15, 1, true),
        ];
        out.push(step(
            o,
            "a decode step, a part of a prompt, a request that sits it out, a decode step",
            &mixed,
        ));
    }
    out
}

/// The values of the step's leaves, as the token rule gives them: the token and the place of each
/// step, and the settings of a step that gives an output.
fn values(s: &Step) -> Vec<LeafValue> {
    let mut out = vec![];
    for (r, b) in s.batch.requests.iter().enumerate() {
        for i in 0..b.count {
            out.push(value(
                b.first + i,
                TOKEN,
                vec![(1000 * r + 7 * i) as i64 % 128_000],
            ));
            out.push(value(b.first + i, PLACE, vec![(b.old + i) as i64]));
            if (b.gives.first..b.gives.first + b.gives.count).contains(&i) {
                out.push(value(
                    b.first + i,
                    SETTINGS,
                    (0..NUMBERS).map(|k| (10 * r + k) as i64).collect(),
                ));
            }
        }
    }
    out
}

/// A record of tokens and the words of its block, written out.
#[derive(Default)]
pub(crate) struct Words {
    pub(crate) what: &'static str,
    /// Each request's earlier steps, its new steps, whether its last one gives an output, and its
    /// pages.
    pub(crate) rows: Vec<(usize, usize, bool, Vec<u32>)>,
    /// Where each request's new steps begin. The starts after them are the number of steps.
    pub(crate) starts: Vec<i64>,
    /// Each request's steps up to the record's end. The lengths after them are 0.
    pub(crate) lens: Vec<i64>,
    /// The cell that each step writes. The slots after them are -1.
    pub(crate) slots: Vec<i64>,
    /// The step of each output. The entries after them are 0.
    pub(crate) picks: Vec<i64>,
    /// The token and the place of each step, and the place and the settings of each output, all
    /// with zeros after them.
    pub(crate) tokens: Vec<i64>,
    pub(crate) places: Vec<i64>,
    pub(crate) out_places: Vec<i64>,
    pub(crate) settings: Vec<i64>,
}

/// The settings that [`values`] gives the requests `rows`, one after another: seven numbers from
/// `10 * r` for request `r`.
fn settings(rows: impl IntoIterator<Item = i64>) -> Vec<i64> {
    rows.into_iter().flat_map(|r| 10 * r..10 * r + 7).collect()
}

/// Records on pages of 16 cells, as Llama 3.1 8B has them, 21,055 the last page of its pool on one
/// GPU.
fn on_16_cells() -> [Words; 4] {
    [
        Words {
            what: "a decode step on the last cell of a page",
            rows: vec![(15, 1, true, vec![9])],
            starts: vec![0],
            lens: vec![16],
            slots: vec![159],
            picks: vec![0],
            tokens: vec![0],
            places: vec![15],
            out_places: vec![15],
            settings: vec![0, 1, 2, 3, 4, 5, 6],
        },
        Words {
            what: "three decode steps",
            rows: vec![(31, 1, true, vec![5, 12]), (16, 1, true, vec![3, 7]), (0, 1, true, vec![21_055])],
            starts: vec![0, 1, 2],
            lens: vec![32, 17, 1],
            slots: vec![207, 112, 336_880],
            picks: vec![0, 1, 2],
            tokens: vec![0, 1000, 2000],
            places: vec![31, 16, 0],
            out_places: vec![31, 16, 0],
            settings: settings([0, 1, 2]),
        },
        Words {
            what: "the end of a prompt, over a page's border",
            rows: vec![(14, 3, true, vec![9, 4])],
            starts: vec![0],
            lens: vec![17],
            slots: vec![158, 159, 64],
            picks: vec![2],
            tokens: vec![0, 7, 14],
            places: vec![14, 15, 16],
            out_places: vec![16],
            settings: vec![0, 1, 2, 3, 4, 5, 6],
        },
        Words {
            what: "a decode step, a part of a prompt, a request that sits it out, a row without a page, a whole prompt",
            rows: vec![
                (31, 1, true, vec![5, 12]),
                (14, 4, false, vec![20, 3]),
                (7, 0, false, vec![8]),
                (0, 0, false, vec![]),
                (0, 2, true, vec![21_055]),
            ],
            starts: vec![0, 1, 5, 5, 5],
            lens: vec![32, 18, 7, 0, 2],
            slots: vec![207, 334, 335, 48, 49, 336_880, 336_881],
            picks: vec![0, 6],
            tokens: vec![0, 1000, 1007, 1014, 1021, 4000, 4007],
            places: vec![31, 14, 15, 16, 17, 0, 1],
            out_places: vec![31, 1],
            settings: settings([0, 4]),
        },
    ]
}

/// The same on the tiny model's pages of 4 cells, 160 its pool's last page.
fn on_4_cells() -> [Words; 4] {
    let [one, three, end, mixed] = on_16_cells();
    [
        Words {
            rows: vec![(3, 1, true, vec![9])],
            lens: vec![4],
            slots: vec![39],
            places: vec![3],
            out_places: vec![3],
            ..one
        },
        Words {
            rows: vec![
                (7, 1, true, vec![5, 12]),
                (4, 1, true, vec![3, 7]),
                (0, 1, true, vec![160]),
            ],
            lens: vec![8, 5, 1],
            slots: vec![51, 28, 640],
            places: vec![7, 4, 0],
            out_places: vec![7, 4, 0],
            ..three
        },
        Words {
            rows: vec![(2, 3, true, vec![9, 4])],
            lens: vec![5],
            slots: vec![38, 39, 16],
            places: vec![2, 3, 4],
            out_places: vec![4],
            ..end
        },
        Words {
            rows: vec![
                (7, 1, true, vec![5, 12]),
                (2, 4, false, vec![20, 3]),
                (1, 0, false, vec![8]),
                (0, 0, false, vec![]),
                (0, 2, true, vec![160]),
            ],
            lens: vec![8, 6, 1, 0, 2],
            slots: vec![51, 82, 83, 12, 13, 640, 641],
            places: vec![7, 2, 3, 4, 5, 0, 1],
            out_places: vec![7, 1],
            ..mixed
        },
    ]
}

/// A record that leaves no row and no step of its class unused, on pages of `cells` cells: the
/// first request's prompt of all steps but one for each other request, on the pages 0, 1, 2 and so
/// on, so that step `i` writes cell `i`; and the decode step of each other request `r` on the last
/// cell of page `from + r`.
fn full(rows: usize, steps: usize, cells: usize, from: usize) -> Words {
    let prompt = steps + 1 - rows;
    let (p, n, end) = (prompt as i64, rows as i64, cells as i64 - 1);
    let others = || 1..n;
    let mut requests = vec![(
        0,
        prompt,
        true,
        (0..prompt.div_ceil(cells) as u32).collect(),
    )];
    requests.extend((1..rows).map(|r| (cells - 1, 1, true, vec![(from + r) as u32])));
    Words {
        what: "a full record",
        rows: requests,
        starts: [0].into_iter().chain(p..p + n - 1).collect(),
        lens: [p].into_iter().chain(others().map(|_| end + 1)).collect(),
        slots: (0..p)
            .chain(others().map(|r| (from as i64 + r) * (end + 1) + end))
            .collect(),
        picks: (p - 1..p + n - 1).collect(),
        tokens: (0..p)
            .map(|i| 7 * i)
            .chain(others().map(|r| 1000 * r))
            .collect(),
        places: (0..p).chain(others().map(|_| end)).collect(),
        out_places: [p - 1].into_iter().chain(others().map(|_| end)).collect(),
        settings: settings(0..n),
    }
}

impl Words {
    fn step(&self) -> Step {
        let entry =
            |(s, &(old, count, emits, _)): (usize, &(usize, usize, bool, Vec<u32>))| BatchEntry {
                first: 100_000 * (s + 1),
                count,
                old,
                gives: OutputSteps::last(count, emits),
                way: None,
                chain: Ghost::assume_new(),
            };
        let batch = Batch {
            requests: self.rows.iter().enumerate().map(entry).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        Step {
            what: self.what,
            batch,
            pages: self.rows.iter().map(|r| r.3.clone()).collect(),
        }
    }

    /// The whole block of the record on a plan with room for `rows` requests and `steps` steps:
    /// each table and leaf at the byte that the plans' builder gives it, and zeros in every byte
    /// that none of them has.
    pub(crate) fn block(
        &self,
        p: &ReadPlans,
        o: &PlanRecords<'_>,
        rows: usize,
        steps: usize,
    ) -> Vec<u8> {
        let mut out = vec![0; o.places.parts.last().expect("an inbox").end];
        let filled = |words: &[i64], n: usize, filler: i64| {
            assert!(words.len() <= n, "{}", self.what);
            words
                .iter()
                .copied()
                .chain(std::iter::repeat(filler))
                .take(n)
                .collect::<Vec<i64>>()
        };
        for (_, home, buffer, at) in &p.plans[o.q].staged {
            let (words, width) = match home {
                Home::Shared(role) if role == "starts" => {
                    (filled(&self.starts, rows + 1, self.slots.len() as i64), 4)
                }
                Home::Shared(role) if role == "lens" => (filled(&self.lens, rows, 0), 4),
                Home::Shared(role) if role == "slots" => (filled(&self.slots, steps, -1), 8),
                Home::Shared(role) if role == "pick_rows" => (filled(&self.picks, rows, 0), 4),
                Home::Value(TOKEN, 0) => (filled(&self.tokens, steps, 0), 4),
                Home::Value(PLACE, 0) => (filled(&self.places, steps, 0), 8),
                Home::Gathered(PLACE) => (filled(&self.out_places, rows, 0), 8),
                // A plan without a pick table has an output in every step's row.
                Home::Value(SETTINGS, 0) if rows == steps => {
                    (filled(&self.settings, NUMBERS * rows, 0), 4)
                }
                Home::Gathered(SETTINGS) => (filled(&self.settings, NUMBERS * rows, 0), 4),
                _ => panic!("plan {}: {home:?} is no table of a record of tokens", o.q),
            };
            let from = o
                .places
                .parts
                .iter()
                .find(|x| x.buffer == *buffer)
                .expect("an inbox")
                .start
                + *at as usize;
            for (to, w) in out[from..].chunks_exact_mut(width).zip(words) {
                assert!(
                    to.iter().all(|b| *b == 0),
                    "plan {}: two tables in one place",
                    o.q
                );
                to.copy_from_slice(&w.to_le_bytes()[..width]);
            }
        }
        out
    }
}

/// Every plan writes the words `cases` and a full record's, and accepts the records of `steps_of`.
fn every_plan(t: &Tokens<'_>, plans: usize, cases: [Words; 4], from: usize) -> Result<(), String> {
    let served = t.served();
    assert_eq!(served.len(), plans);
    let (mut each, mut mixed) = (0, 0);
    let mut seen = [0; 4];
    for (q, rows, steps) in served {
        let o = PlanRecords::open(&t.p.deployment, &t.keys, q, InvocationKind::Tokens)
            .map_err(|e| format!("plan {q}: {e}"))?;
        each += usize::from(rows == steps);
        let cells = o.places.cells[0].at.cells as usize;
        let full = full(rows, steps, cells, from);
        let fits = |c: &Words| {
            let long = c.rows.iter().any(|r| r.1 != 1);
            c.rows.len() <= rows && c.slots.len() <= steps && !(long && rows == steps)
        };
        for (c, n) in cases
            .iter()
            .zip(&mut seen)
            .filter(|(c, _)| fits(c))
            .chain([(&full, &mut 0)])
        {
            *n += 1;
            let s = c.step();
            let (pages, vs) = (listed(rows, &s.pages), values(&s));
            let g = Given {
                pages: &pages,
                values: &vs,
                fed: KNOWN,
                feed: None,
            };
            let own = accepted(
                &o,
                &InvocationKeys::Tokens(&s.batch),
                &g,
                &t.table_state,
                s.what,
            );
            same(&o, &own, &c.block(t.p, &o, rows, steps), s.what);
        }
        for s in steps_of(&o, rows, steps) {
            mixed += usize::from(s.batch.requests.iter().any(|r| r.count == 0));
            let (pages, vs) = (listed(rows, &s.pages), values(&s));
            let g = Given {
                pages: &pages,
                values: &vs,
                fed: KNOWN,
                feed: None,
            };
            accepted(
                &o,
                &InvocationKeys::Tokens(&s.batch),
                &g,
                &t.table_state,
                s.what,
            );
        }
    }
    assert!(
        0 < each && each < plans && mixed > 0,
        "both kinds of plan, and rows without a step"
    );
    assert!(
        seen[0] == plans && seen[1..].iter().all(|n| *n > 0),
        "every record has a plan: {seen:?}"
    );
    Ok(())
}

fn llama(gpus: u64) -> Result<Tokens<'static>, String> {
    Tokens::new(plans(gpus)?, pages(gpus))
}

/// The served 8B on one GPU, for every test that reads it.
fn one() -> Result<&'static Tokens<'static>, String> {
    static ONE: LazyLock<Result<Tokens<'static>, String>> = LazyLock::new(|| llama(1));
    ONE.as_ref().map_err(Clone::clone)
}

fn tiny(p: &ReadPlans) -> Result<Tokens<'_>, String> {
    Tokens::new(p, TINY_PAGES as u32)
}

#[test]
fn llamas_records_on_one_gpu_have_the_words_written_here() -> Result<(), String> {
    every_plan(one()?, 31, on_16_cells(), 7000)
}

#[test]
fn llamas_records_on_two_gpus_have_the_words_written_here() -> Result<(), String> {
    every_plan(&llama(2)?, 33, on_16_cells(), 7000)
}

#[test]
fn the_tiny_models_records_have_the_words_written_here() -> Result<(), String> {
    every_plan(&tiny(&build_paged()?)?, 3, on_4_cells(), 100)
}

// ---------------------------------------------------------------- Records of one request

/// The input record of a prompt, of the longest one and of one word: its words of 64 bits, then
/// zeros. And a round after it, whose block is empty.
#[test]
fn the_block_models_records_have_the_words_written_here() -> Result<(), String> {
    const ROOM: i64 = 6;
    let b = block::plans(block::config(ROOM))?;
    let keys = key_parts(&b.data)?;
    let none = BatchPages::whole(LentLists::new());
    let table_state = TableState::open(vec![]);
    let entry = |first, input_tokens, takes_input| OneRequestEntry {
        first,
        input_tokens,
        takes_input,
        back: None,
        den: Ghost::assume_new(),
        load: Ghost::assume_new(),
    };
    for (words, block) in [
        (&[4i64, 9, 2][..], [4i64, 9, 2, 0, 0, 0]),
        (&[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]),
        (&[8], [8, 0, 0, 0, 0, 0]),
    ] {
        let vs: Vec<LeafValue> = words
            .iter()
            .zip(1..)
            .map(|(w, step)| value(step, 0, vec![*w]))
            .collect();
        let g = Given {
            pages: &none,
            values: &vs,
            fed: &[],
            feed: None,
        };
        for (q, kind, last) in [
            (
                INPUT_PLAN,
                InvocationKind::TakesInput,
                entry(1, words.len(), true),
            ),
            (
                ROUND_PLAN,
                InvocationKind::RunsStep,
                entry(words.len() + 1, words.len(), false),
            ),
        ] {
            let o = PlanRecords::open(&b.data, &keys, q, kind)?;
            let own = accepted(
                &o,
                &InvocationKeys::Last(&last),
                &g,
                &table_state,
                "one request",
            );
            let want: Vec<u8> = if q == INPUT_PLAN {
                block.iter().flat_map(|w| w.to_le_bytes()).collect()
            } else {
                vec![]
            };
            same(&o, &own, &want, "one request");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- Refusals and controls

/// Two decode steps of requests of 40 and 43 earlier steps, on the 8B's plan for 32 requests that
/// has room for `steps` steps.
fn two(
    t: &Tokens<'_>,
    steps: usize,
    run: impl FnOnce(&PlanRecords<'_>, &Step, &BatchPages<'_>, &[LeafValue]),
) -> Result<(), String> {
    let of = |c: &(usize, usize, usize)| (c.1, c.2) == (32, steps);
    let (q, rows, _) = t.served().into_iter().find(of).ok_or("no such plan")?;
    let o = PlanRecords::open(&t.p.deployment, &t.keys, q, InvocationKind::Tokens)?;
    let s = step(&o, "two decode steps", &[(40, 1, true), (43, 1, true)]);
    let (pages, vs) = (listed(rows, &s.pages), values(&s));
    run(&o, &s, &pages, &vs);
    Ok(())
}

/// **A record of two requests is no record of a plan for one**, on every plan for one prompt alone,
/// whose attention kernel serves one request: it is refused by its rows. (The plan for one request
/// with a draft token is none of them.) The same rows, one of them a decode step, pass on the
/// smallest plan for 32 requests with room for them, and the prompt alone passes on both.
#[test]
fn a_mixed_record_on_a_plan_for_one_prompt_is_refused() -> Result<(), String> {
    for (gpus, t, prompts) in [(1, llama(1)?, 6), (2, llama(2)?, 7)] {
        let run = |class: (usize, usize),
                   rows: &[(usize, usize, bool)]|
         -> Result<Result<(), StepInvocationsFault>, String> {
            let (q, ..) = t
                .served()
                .into_iter()
                .find(|c| (c.1, c.2) == class)
                .ok_or("no such plan")?;
            let o = PlanRecords::open(&t.p.deployment, &t.keys, q, InvocationKind::Tokens)?;
            let s = step(&o, "a prompt, or a prompt beside a decode step", rows);
            let (pages, vs) = (listed(class.0, &s.pages), values(&s));
            let g = Given {
                pages: &pages,
                values: &vs,
                fed: KNOWN,
                feed: None,
            };
            Ok(build(&o, &InvocationKeys::Tokens(&s.batch), &g, &t.table_state).map_err(|e| e.0))
        };
        let mut seen = 0;
        for (_, _, steps) in t.served().into_iter().filter(|c| c.1 == 1 && c.2 >= 256) {
            // Of the plans for 32 requests the smallest with room for them, which has other steps
            // where the list lacks their number.
            let shared = t.served().into_iter().filter(|c| c.1 == 32 && c.2 >= steps);
            let shared = shared.map(|c| c.2).min().ok_or("no plan with room")?;
            let (alone, mixed) = ([(0, steps, true)], [(0, steps - 1, true), (40, 1, true)]);
            assert_eq!(
                run((1, steps), &alone)?,
                Ok(()),
                "{gpus} GPUs, {steps} steps"
            );
            assert_eq!(
                run((32, shared), &alone)?,
                Ok(()),
                "{gpus} GPUs, {steps} steps"
            );
            assert_eq!(
                run((32, shared), &mixed)?,
                Ok(()),
                "{gpus} GPUs, {steps} steps"
            );
            // Parameter 2 is the request count.
            assert_eq!(
                run((1, steps), &mixed)?,
                Err(StepInvocationsFault::Unmet(StepFault::Range(2))),
                "{gpus} GPUs, {steps} steps"
            );
            seen += 1;
        }
        assert_eq!(seen, prompts, "the plans for one prompt on {gpus} GPUs");
    }
    Ok(())
}

/// The block table is asked after the block was written. Without a table, or with one that lacks a
/// page, the step is refused and the plan keeps its block, and the block of the next step is right.
#[test]
fn a_refused_step_leaves_the_plan_its_block() -> Result<(), String> {
    let t = one()?;
    two(t, 32, |o, s, pages, vs| {
        let keys = InvocationKeys::Tokens(&s.batch);
        let g = Given {
            pages,
            values: vs,
            fed: KNOWN,
            feed: None,
        };
        let block = o.written(&keys, &g, &t.table_state).expect("a good step");
        let kept = |why: Result<(), (StepInvocationsFault, Vec<u8>)>,
                    fault: StepInvocationsFault| {
            assert_eq!(why.map_err(|e| e.0), Err(fault));
            assert!(
                o.has_block(),
                "{fault:?}: the block went with the refused step"
            );
        };
        kept(
            build(o, &keys, &g, &TableState::open(vec![])),
            StepInvocationsFault::NoTable,
        );
        assert_eq!(o.written(&keys, &g, &t.table_state).as_ref(), Ok(&block));
        let small = TableState::open(BlockTable::open(3, TABLE_ROWS, 8192).into_iter().collect());
        kept(build(o, &keys, &g, &small), StepInvocationsFault::Pages(0));
        // The step after them has nothing of either.
        assert_eq!(o.written(&keys, &g, &t.table_state), Ok(block));
    })
}

/// **A word that the uploads ask to be at least a number has that number in every record**, and
/// every other byte is as before: past the starts, where no table or leaf has a word. Controls.
/// With a writer of a smaller number, or one without the word, verified startup finds that the
/// writer does not give the fact, sets it down to be asked of each record, and the finished block
/// is refused by it. A plan that asks also that the word be at most a smaller number is refused at
/// verified startup.
#[test]
fn a_least_number_is_written_in_every_record() -> Result<(), String> {
    const LEAST: i64 = 192;
    for gpus in [1, 2] {
        let t = llama(gpus)?;
        let (q, rows, _) = t
            .served()
            .into_iter()
            .find(|c| (c.1, c.2) == (32, 32))
            .ok_or("no such plan")?;
        let plain = PlanRecords::open(&t.p.deployment, &t.keys, q, InvocationKind::Tokens)?;
        let word = plain
            .places
            .cells
            .first()
            .ok_or("cache tables")?
            .at
            .starts
            .at
            + rows as i64
            + 1;
        let at = plain
            .writer
            .cells_plans
            .first()
            .ok_or("cache tables")?
            .starts_at
            + (rows + 1) * 4;
        // The deployment whose uploads of the starts state `facts` of the word, `n + c * word >= 0`
        // each, after their own.
        let asked = |facts: &[(i64, i64)]| {
            let mut d = t.p.deployment.clone();
            let start = at - (rows + 1) * 4;
            for u in plain
                .uploads
                .iter()
                .filter(|u| (u.part.start..u.part.end).contains(&start))
            {
                let fact = |&(c, n): &(i64, i64)| {
                    let number = |n: i64| LinearData {
                        constant: n,
                        terms: vec![],
                        stride_terms: vec![],
                    };
                    let word = WordData {
                        buffer: u.dev,
                        index: number(word),
                        kind: WordKindData::I32,
                    };
                    let conclusion = AffineData {
                        linear: number(n),
                        words: vec![(c, word)],
                    };
                    AssertData::AllHold {
                        rank: 0,
                        bounds: vec![],
                        guards: vec![],
                        conclusion,
                    }
                };
                d.contracts[u.contract].events[0]
                    .int_post
                    .extend(facts.iter().map(fact));
            }
            d
        };
        let s = step(&plain, "two decode steps", &[(40, 1, true), (43, 1, true)]);
        let (pages, vs) = (listed(rows, &s.pages), values(&s));
        let (keys, g) = (
            InvocationKeys::Tokens(&s.batch),
            Given {
                pages: &pages,
                values: &vs,
                fed: KNOWN,
                feed: None,
            },
        );
        let mut want = plain
            .written(&keys, &g, &t.table_state)
            .map_err(|e| format!("{e:?}"))?;
        assert_eq!(
            want[at..at + 4],
            [0; 4],
            "{gpus} GPUs: no writer has the word"
        );

        let d = asked(&[(1, -LEAST)]);
        let opened = || PlanRecords::open(&d, &t.keys, q, InvocationKind::Tokens);
        let first = plain
            .uploads
            .iter()
            .find(|u| u.part.start <= at && at < u.part.end)
            .ok_or("an upload")?;
        let fact = plain.contracts[first.contract].events[0].int_post.len();
        let refused = |fact: usize, o: &PlanRecords<'_>, what: &str| {
            let side = o
                .side()
                .unwrap_or_else(|e| panic!("{gpus} GPUs, {what}: {e:?}"));
            let asked: Vec<_> = side
                .asked()
                .iter()
                .map(|(x, fact)| (o.uploads[*x].unit, *fact))
                .collect();
            // The same one of each GPU's upload, but for those whose facts are another one's.
            let own = |x: &BlockUpload| plain.contracts[x.contract].events[0].int_post.len();
            let of = |x: &&BlockUpload| x.like.is_none() && x.part.start <= at && at < x.part.end;
            let want: Vec<_> = o
                .uploads
                .iter()
                .filter(of)
                .map(|x| (x.unit, own(x) + fact - own(first)))
                .collect();
            assert_eq!(
                (asked[0], &asked),
                ((first.unit, fact), &want),
                "{gpus} GPUs, {what}"
            );
            match o.written(&keys, &g, &t.table_state) {
                Err(StepInvocationsFault::Unmet(StepFault::Fact(e))) => {
                    assert_eq!(
                        (e.unit, e.fact, e.cause),
                        (first.unit, fact, FactCause::False),
                        "{gpus} GPUs, {what}"
                    )
                }
                r => panic!("{gpus} GPUs, {what}: {:?}", r.map(|_| "taken")),
            }
        };
        want[at..at + 4].copy_from_slice(&(LEAST as i32).to_le_bytes());
        let o = opened()?;
        same(
            &o,
            &accepted(&o, &keys, &g, &t.table_state, s.what),
            &want,
            s.what,
        );

        let mut o = opened()?;
        o.writer.consts_plan[0].value -= 1;
        refused(fact, &o, "a smaller number");
        o.writer.consts_plan.clear();
        refused(fact, &o, "no number");
        // Two facts that no number keeps would refuse every record, so the plan is refused at its
        // startup.
        let d = asked(&[(1, -LEAST), (-1, LEAST - 1)]);
        let never = PlanRecords::open(&d, &t.keys, q, InvocationKind::Tokens)
            .err()
            .map(|e| format!("{e:?}"));
        assert!(
            never.as_ref().is_some_and(|e| e.contains("Unwritten")),
            "{gpus} GPUs, at most a smaller number: {never:?}"
        );
        let d = asked(&[(1, -LEAST), (-1, LEAST)]);
        let opened = || PlanRecords::open(&d, &t.keys, q, InvocationKind::Tokens);
        let o = opened()?;
        same(
            &o,
            &accepted(&o, &keys, &g, &t.table_state, s.what),
            &want,
            s.what,
        );
        let mut o = opened()?;
        o.writer.consts_plan[0].value += 1;
        refused(fact + 1, &o, "a larger number than the most");
    }
    Ok(())
}
