//! **A step that takes pieces of prompts beside requests with draft tokens: the six lists that part
//! its requests between two kernels**, on the real plans. The start finds each of the six in the
//! plan's facts, and the facts on them hold of a block whose lists say what the step's own tables
//! say. The lists of that block are made here, by another way than the writer's. One wrong word in
//! any of the six breaks one of these facts.
//!
//! The engine has laws for all of them, so no step is asked any of them.
use super::written::{opened_whole, serving, Whole};
use super::{built, find_plan, VERIFIED};
use coral_runtime_table_checks::staged_facts::record_uploads::{BlockUploads, FactFrom, UploadFault};
use coral_runtime_table_checks::staged_facts::record_write_beside::{SplitListTable, SplitListRole};
use coral_runtime_table_checks::staged_facts::written::block::BlockProofFault;
use coral_runtime_table_checks::staged_facts::written::uploads::ask_facts;
use coral_runtime_table_checks::staged_facts::FactCause;
use coral_test_plans::libraries::{Fp8Codecs, Fp8Library};
use coral_planner_lm::plan::PlanRole;
use coral_plan_ir::data::kind_width;
use coral_plan_schema::kernel::BatchBucketWire;

/// The facts of a step's block that speak of the six lists.
const OF_LISTS: usize = 57;
/// The token rows of the classes that take both.
const BESIDE: [u64; 11] = [
    96, 512, 768, 1024, 1280, 2048, 4096, 6144, 8192, 12_288, 16_384,
];
/// The requests of the class, the units that each has a place for, and the live requests of the
/// block: short ones, and behind them pieces.
const REQS: usize = 32;
const KEEPS: usize = VERIFIED as usize + 1;
const SHORT: usize = 9;
const PIECES: usize = 3;
const LIVE: usize = SHORT + PIECES;

/// A step of `steps` token rows: the first row of each request, whether it has a state, the unit
/// that it reads and those that it writes. Past the live requests there is none.
struct Step {
    starts: Vec<usize>,
    has: Vec<usize>,
    from: Vec<usize>,
    to: Vec<usize>,
}

impl Step {
    /// `SHORT` requests with 1 to 9 rows, then `PIECES` that share what is left; the second of them
    /// is a new prompt.
    fn of(steps: usize) -> Step {
        let mut s = Step {
            starts: vec![0],
            has: vec![],
            from: vec![],
            to: vec![0; REQS * KEEPS],
        };
        for r in 0..REQS {
            let first = s.starts[r];
            let rows = match r {
                _ if r < SHORT => r % KEEPS + 1,
                _ if r + 1 == LIVE => steps - first,
                _ if r < LIVE => KEEPS + 1 + r % 2,
                _ => 0,
            };
            s.starts.push(first + rows);
            s.has.push(usize::from(r < LIVE && r != SHORT + 1));
            s.from.push(if r < LIVE { 1 + r } else { 0 });
            let named = if r < SHORT {
                0..rows
            } else {
                KEEPS - 1..if r < LIVE { KEEPS } else { KEEPS - 1 }
            };
            named.for_each(|j| s.to[r * KEEPS + j] = 1 + LIVE + r * KEEPS + j);
        }
        s
    }

    /// The words of the list `w`.
    fn list(&self, w: SplitListRole) -> Vec<usize> {
        let split = self.starts[SHORT];
        let of = |r: usize| &self.to[r * KEEPS..(r + 1) * KEEPS];
        let (short, live) = (|r: usize| r < SHORT, |r: usize| r < LIVE);
        let rows = |r: usize| self.starts[r + 1] - self.starts[r];
        match w {
            SplitListRole::LastUnits => (0..REQS)
                .map(|r| match (short(r), live(r)) {
                    (true, _) => of(r)[rows(r) - 1],
                    (_, true) => of(r)[KEEPS - 1],
                    _ => 0,
                })
                .collect(),
            SplitListRole::RunUnits => (0..REQS)
                .map(|r| if short(r) { 0 } else { of(r)[KEEPS - 1] })
                .collect(),
            SplitListRole::WordTo => (0..REQS)
                .flat_map(|r| of(r).iter().map(move |u| if short(r) { *u } else { 0 }))
                .collect(),
            SplitListRole::WordPlaces => (0..REQS)
                .flat_map(|r| {
                    of(r)
                        .iter()
                        .chain([&self.from[r]])
                        .map(move |u| if short(r) { *u } else { 0 })
                })
                .collect(),
            SplitListRole::RunStarts => self.starts.iter().map(|s| *s.max(&split)).collect(),
            SplitListRole::WordStarts => self.starts.iter().map(|s| *s.min(&split)).collect(),
        }
    }
}

/// Writes `words` from byte `at` of the block on.
fn put(block: &mut [u8], at: usize, words: &[usize]) {
    for (i, w) in words.iter().enumerate() {
        block[at + 4 * i..at + 4 * i + 4]
            .copy_from_slice(&u32::try_from(*w).expect("a small number").to_le_bytes());
    }
}

/// The block and the parameters of the step `s`, of `steps` token rows, for plan `o`.
fn written(o: &Whole, s: &Step, steps: usize) -> (Vec<u8>, Vec<i64>) {
    let mut block = vec![0; o.writer.block_len];
    for c in &o.writer.cells_plans {
        put(&mut block, c.starts_at, &s.starts);
    }
    for t in &o.writer.states_plan {
        put(&mut block, t.from_at, &s.from);
        put(&mut block, t.to_at, &s.to);
        put(&mut block, t.has_at, &s.has);
        if let Some((at, _)) = t.starts_at {
            put(&mut block, at, &s.starts);
        }
    }
    for t in &o.writer.beside_plan {
        assert_eq!(kind_width(&t.kind), 4);
        put(&mut block, t.at, &s.list(t.word));
    }
    let mut params = o.params.base.clone();
    for (p, n) in [
        (o.params.names.steps, steps),
        (o.params.names.batched_requests, LIVE),
    ] {
        params[p as usize] = n as i64;
    }
    (block, params)
}

/// The place of the plan that takes so many token rows of 32 requests with draft tokens.
fn plan_of(steps: u64) -> Result<usize, String> {
    let class = BatchBucketWire {
        requests: REQS as u64,
        tokens: steps,
    };
    let q = find_plan(built()?.0, |r| *r == PlanRole::Serving(class));
    Ok(q)
}

#[test]
fn the_start_finds_the_six_lists_in_each_plan_that_takes_both() -> Result<(), String> {
    let d = &built()?.0.deployment;
    let both: Vec<usize> = BESIDE
        .iter()
        .map(|n| plan_of(*n))
        .collect::<Result<_, _>>()?;
    for q in serving(built()?.0) {
        let o = opened_whole::<Fp8Library, Fp8Codecs>(d, q)?;
        let mut found: Vec<(SplitListRole, u32)> =
            o.writer.beside_plan.iter().map(|t| (t.word, t.n)).collect();
        found.sort_by_key(|x| x.0 as u8);
        let want = [
            (SplitListRole::LastUnits, 32),
            (SplitListRole::WordTo, 288),
            (SplitListRole::RunUnits, 32),
            (SplitListRole::RunStarts, 33),
            (SplitListRole::WordStarts, 33),
            (SplitListRole::WordPlaces, 320),
        ];
        assert_eq!(
            found,
            if both.contains(&q) {
                want.to_vec()
            } else {
                vec![]
            },
            "plan {q}"
        );
        let plan = o.plan.as_ref().map_err(|e| super::written::told(d, q, e))?;
        let words = |&(x, fact): &(usize, usize)| {
            let e = UploadFault {
                unit: o.list[x].unit,
                fact,
                cause: FactCause::NotProved,
            };
            super::written::told(d, q, &BlockProofFault::Upload(e))
        };
        assert_eq!(
            plan.asked.iter().map(words).collect::<Vec<_>>(),
            Vec::<String>::new(),
            "plan {q}: no law gives"
        );
    }
    Ok(())
}

#[test]
fn the_facts_on_the_lists_hold_of_a_right_block_and_of_no_wrong_one() -> Result<(), String> {
    let d = &built()?.0.deployment;
    for steps in BESIDE {
        let q = plan_of(steps)?;
        let o = opened_whole::<Fp8Library, Fp8Codecs>(d, q)?;
        let steps = steps as usize;
        let (block, params) = written(&o, &Step::of(steps), steps);
        let uploads = BlockUploads {
            contracts: &d.contracts,
            list: &o.list,
        };
        let ask =
            |block: &[u8], facts: &[(usize, usize)]| ask_facts(block, &params, &uploads, facts);
        // Every fact of the block that this one meets: it has nothing but the units, the starts and
        // the lists, so some of the others do not hold.
        let all = o.list.iter().enumerate().filter(|(_, u)| u.like.is_none());
        let all = all.flat_map(|(x, u)| (0..u.from.len()).map(move |i| (x, i)));
        let of_block = all.filter(|&(x, i)| matches!(o.list[x].from[i], FactFrom::Block));
        let met: Vec<(usize, usize)> = of_block.filter(|f| ask(&block, &[*f]).is_ok()).collect();
        assert!(
            met.len() >= OF_LISTS,
            "{steps} rows: the block meets {} facts",
            met.len()
        );
        // The last word of each list that a live request has, and the first.
        for t in &o.writer.beside_plan {
            for word in [0, last_live(t)] {
                let mut wrong = block.clone();
                wrong[t.at + 4 * word] ^= 1;
                assert!(
                    ask(&wrong, &met).is_err(),
                    "{steps} rows: word {word} of {:?} is another",
                    t.word
                );
            }
        }
    }
    Ok(())
}

/// The last word of list `t` for the last live request.
fn last_live(t: &SplitListTable) -> usize {
    t.n as usize / REQS * LIVE - 1
}
