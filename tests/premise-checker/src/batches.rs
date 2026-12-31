//! The batches of a run, as its test lists them (`LaidBatch`), and the premises about a record's
//! rows, asked of them. A batch is a record's when the bytes that record uploaded are words of the
//! batch's block, so a batch written for a record that was then refused is no record's. Of two
//! batches of one plan with the same block, the first is taken. The steps' own numbers and the
//! names are ghost: what stands in for them here is a step's position in its request and the pool
//! cell it writes.
use crate::matching::Matched;
use crate::mirrors::Digest;
use crate::recording::{BackendCall, Recording, Work};
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::DeploymentData;
use coral_plan_units::key_forms::StageUses;
use coral_plan_units::key_plans::KeyForms;
use std::collections::HashMap;

/// One batched request, as its block was written from it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RowSeen {
    /// The steps of its chain before this record.
    pub before: u64,
    /// Its new steps.
    pub steps: usize,
    /// The pool cell each new step writes.
    pub cells: Vec<u64>,
    /// Which new steps give an output.
    pub emits: Vec<u32>,
    /// Each client leaf's values.
    pub leaves: Vec<LeafSeen>,
}

/// One client leaf's values at a batched request's new steps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafSeen {
    /// The leaf's node.
    pub node: u64,
    /// Its bytes at each new step; the steps after the last value have none.
    pub values: Ragged<u8>,
}

/// One batch whose block was written.
#[derive(Clone, Debug, Default)]
pub struct LaidBatch {
    /// Its plan.
    pub plan: usize,
    /// Its rows, in table order; one without a request runs no step.
    pub rows: Vec<RowSeen>,
    /// The block written for it.
    pub block: Vec<u8>,
}

/// What a deployment's token records count and keep.
#[derive(Clone, Copy, Debug)]
pub struct BatchCounts {
    /// The parameters that count a record's steps, batched requests and outputs.
    pub counts: [u64; 3],
    /// The rows a page holds, and the pages there are.
    pub pages: (u64, u64),
}

/// One record as these premises read it.
#[derive(Clone, Debug)]
pub struct RecordSeen {
    /// Its plan.
    pub plan: usize,
    /// Its batch, if it has one.
    pub batch: Option<LaidBatch>,
    /// The parameters its launches were packed with.
    pub params: Vec<(u64, i64)>,
    /// The bytes of each of its uploads.
    pub uploads: Ragged<u8>,
    /// The place of its batch among those laid out.
    pub laid: Option<usize>,
}

impl Default for RecordSeen {
    fn default() -> RecordSeen {
        RecordSeen {
            plan: 0,
            batch: None,
            params: vec![],
            uploads: Ragged::new(),
            laid: None,
        }
    }
}

/// What the mirrors of this module read.
pub struct BatchRun<'d> {
    /// The deployment.
    pub d: &'d DeploymentData,
    /// The key forms verified startup finds.
    pub forms: &'d KeyForms,
    /// The counts and pages.
    pub shape: BatchCounts,
    /// The records in order; the last one may have been cut short.
    pub records: Vec<RecordSeen>,
}

/// How often the records gave a mirror something to judge.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    /// Records with a batch.
    pub batches: usize,
    /// Empty batch entries.
    pub empty: usize,
    /// Batched requests that ran several steps.
    pub several: usize,
    /// Rows that go on from an earlier step whose cell shows it.
    pub follows: usize,
    /// Rows that go on from an earlier step that no cell shows (it ends a page).
    pub hidden: usize,
    /// Records whose packed launches show all three counts, so that each was compared with the
    /// batch.
    pub counted: usize,
}

fn holds(block: &[u8], part: &[u8]) -> bool {
    part.is_empty() || block.windows(part.len()).step_by(4).any(|w| w == part)
}

/// The records of a matched recording with the batch of each: the first batch of its plan, after
/// the last one taken, whose block holds all that the record uploaded. A record whose plan has
/// batches and that no batch fits is an error.
pub fn records_seen(
    rec: &Recording,
    m: &Matched,
    batches: &[LaidBatch],
) -> Result<Vec<RecordSeen>, String> {
    let mut spans = m.records.clone();
    if let Some(p) = &m.partial {
        spans.extend(p.plans.first().map(|q| (*q, p.first, rec.calls.len())));
    }
    let mut next = 0;
    let mut out = vec![];
    for (k, (plan, lo, hi)) in spans.into_iter().enumerate() {
        let calls = &rec.calls[lo..hi];
        let staged: Vec<&Vec<u8>> = (calls.iter())
            .filter_map(|c| match c {
                BackendCall::Submit(s) => match &s.work {
                    Work::Upload { bytes, .. } => Some(bytes),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        let packed = calls.iter().find_map(|c| match c {
            BackendCall::Submit(s) => match &s.work {
                Work::Launch { packed } => rec.calls.get(*packed),
                _ => None,
            },
            _ => None,
        });
        let params = match packed {
            Some(BackendCall::Pack { params, .. }) => params.clone(),
            _ => vec![],
        };
        let batch = if batches.iter().any(|b| b.plan == plan) {
            let fits = |b: &LaidBatch| b.plan == plan && staged.iter().all(|s| holds(&b.block, s));
            let i = batches[next..].iter().position(fits).ok_or(format!(
                "record {k} (plan {plan}): no batch laid out after the last record's has the bytes it uploaded"
            ))?;
            next += i + 1;
            Some(next - 1)
        } else {
            None
        };
        let uploads = staged.into_iter().collect();
        out.push(RecordSeen {
            plan,
            batch: batch.map(|i| batches[i].clone()),
            params,
            uploads,
            laid: batch,
        });
    }
    Ok(out)
}

/// `record_batched_requests`, the part a batch shows: position `x` of a row's request lies at place
/// `x` of its page, one page's positions lie in one unit of the store, and each unit is one of the
/// store's. A row without a request has nothing to show.
fn rows_paged(r: &BatchRun) -> Result<(), String> {
    let (c, units) = r.shape.pages;
    for (k, b) in r
        .records
        .iter()
        .enumerate()
        .filter_map(|(k, x)| Some((k, x.batch.as_ref()?)))
    {
        for (s, w) in b
            .rows
            .iter()
            .enumerate()
            .filter(|(_, w)| !w.cells.is_empty() || w.steps > 0)
        {
            if w.cells.len() != w.steps {
                return Err(format!(
                    "record {k} row {s}: {} cells for {} steps",
                    w.cells.len(),
                    w.steps
                ));
            }
            let mut unit_of = HashMap::new();
            for (x, cell) in (w.before..).zip(&w.cells) {
                let unit = *unit_of.entry(x / c).or_insert(cell / c);
                if cell % c != x % c || cell / c != unit || unit >= units {
                    return Err(format!(
                        "record {k} row {s}: position {x} of its request is at cell {cell} of {units} pages of {c}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// A row that goes on from an earlier step inside a page: its record and row, the steps before it,
/// and the position and record that last wrote the cell before its first one.
type Follow = (usize, usize, u64, Option<(u64, usize)>);

/// Every such row, and what there was to judge.
fn follows(r: &BatchRun) -> (Vec<Follow>, Seen) {
    let c = r.shape.pages.0;
    let mut wrote: HashMap<u64, (u64, usize)> = HashMap::new();
    let (mut out, mut seen) = (vec![], Seen::default());
    for (k, b) in r
        .records
        .iter()
        .enumerate()
        .filter_map(|(k, x)| Some((k, x.batch.as_ref()?)))
    {
        seen.batches += 1;
        for (s, w) in b.rows.iter().enumerate() {
            seen.empty += usize::from(w.steps == 0 && w.before == 0);
            seen.several += usize::from(w.steps > 1);
            match w.cells.first() {
                Some(cell) if w.before % c != 0 => {
                    seen.follows += 1;
                    out.push((
                        k,
                        s,
                        w.before,
                        cell.checked_sub(1).and_then(|p| wrote.get(&p).copied()),
                    ));
                }
                _ => seen.hidden += usize::from(w.before > 0 && w.steps > 0),
            }
        }
        for w in &b.rows {
            wrote.extend(
                w.cells
                    .iter()
                    .zip(w.before..)
                    .map(|(cell, x)| (*cell, (x, k))),
            );
        }
    }
    (out, seen)
}

/// What the records gave to judge.
pub fn seen(r: &BatchRun) -> Seen {
    let all = |x: &&RecordSeen| {
        r.shape
            .counts
            .iter()
            .all(|p| x.params.iter().any(|y| y.0 == *p))
    };
    let counted = r
        .records
        .iter()
        .filter(|x| x.batch.is_some())
        .filter(all)
        .count();
    Seen {
        counted,
        ..follows(r).1
    }
}

/// `steps_in_turn`, its last clause as far as cells show it: the step that a row goes on from was
/// run by an earlier record (its cell was last written at the position before).
fn in_turn(r: &BatchRun) -> Result<(), String> {
    for (k, s, before, wrote) in follows(r).0 {
        if !matches!(wrote, Some((x, k0)) if x + 1 == before && k0 < k) {
            return Err(format!("record {k} row {s}: it goes on after {before} steps, and the cell before its first was written by {wrote:?} (position, record)"));
        }
    }
    Ok(())
}

/// `records_named`, clause (a)'s kinds and clause (c): record 0 has no batch, a later record has
/// one exactly when its plan computes, and the parameters count the batch's steps, rows and
/// outputs.
fn counted(r: &BatchRun) -> Result<(), String> {
    for (k, x) in r.records.iter().enumerate() {
        let computes = r.d.plans[x.plan]
            .units
            .iter()
            .any(|u| !u.binding.body_nodes.is_empty());
        if x.batch.is_some() != (k > 0 && computes) {
            return Err(format!(
                "record {k} (plan {}): batch {}, computes {computes}",
                x.plan,
                x.batch.is_some()
            ));
        }
        let Some(b) = &x.batch else { continue };
        let steps: usize = b.rows.iter().map(|w| w.steps).sum();
        let picks = b.rows.iter().filter(|w| !w.emits.is_empty()).count();
        for (p, n) in r.shape.counts.into_iter().zip([steps, b.rows.len(), picks]) {
            if let Some((_, v)) = x.params.iter().find(|y| y.0 == p && y.1 != n as i64) {
                return Err(format!(
                    "record {k} (plan {}): parameter {p} is {v}, its batch counts {n}",
                    x.plan
                ));
            }
        }
    }
    Ok(())
}

/// `names_served` and `picks_served` (clause (d) of a record's names, which the join shows) for a
/// language model's plans, whose stages stand as output, input, load. A new step that gives an
/// output is of the output stage, another one of the input stage; an earlier step may be of either.
/// The plan must serve rows for the stage of each new step, picks for the output stage where a row
/// emits, and for every step on a row's chain the pinned reads (`kept`), in batched request 0 the
/// past ones too.
fn served(r: &BatchRun) -> Result<(), String> {
    for (k, x) in r.records.iter().enumerate() {
        let Some(b) = &x.batch else { continue };
        let [output, input, load] = &r.forms.plans[x.plan].stages[..] else {
            return Err(format!(
                "record {k} (plan {}): the plan's stages are not output, input and load",
                x.plan
            ));
        };
        if !load.load {
            return Err(format!(
                "record {k} (plan {}): the plan serves no load step",
                x.plan
            ));
        }
        for (s, w) in b.rows.iter().enumerate().filter(|(_, w)| w.steps > 0) {
            let (emits, plain) = (!w.emits.is_empty(), w.steps > w.emits.len());
            let read = |u: &StageUses| u.kept && (s > 0 || u.past);
            let new = (!emits || (output.batch_token && output.pick && read(output)))
                && (!plain || (input.batch_token && read(input)));
            if !new || (w.before > 0 && !(read(output) && read(input))) {
                return Err(format!(
                    "record {k} row {s} (plan {}): {w:?} has a step the plan serves no key for: {output:?}, {input:?}",
                    x.plan
                ));
            }
        }
    }
    Ok(())
}

/// A copy of one premise about the records' rows.
pub struct BatchMirror {
    /// The definition's name.
    pub name: &'static str,
    /// Its file, from the workspace root.
    pub file: &'static str,
    /// Its text when it was copied.
    pub digest: Digest,
    /// What of it the copy does not evaluate.
    pub not_evaluated: &'static str,
    /// The copy: `Err` names the first counterexample.
    pub check: fn(&BatchRun) -> Result<(), String>,
}

/// The mirrors of the records' rows.
pub const BATCH_MIRRORS: &[BatchMirror] = &[
    BatchMirror {
        name: "steps_in_turn",
        file: "runtime/execution/src/session/step_records.rs",
        digest: Digest::Main(0x6ee4_39d3_807c_5e78),
        not_evaluated: "its first clause, that the run has exactly its records' steps; the steps' own numbers and the names (ghost); a row that goes on at the start of a page; the last step of a group, which is each step itself in a recorded run",
        check: in_turn,
    },
    BatchMirror {
        name: "record_batched_requests",
        file: "runtime/execution/src/session/sources.rs",
        digest: Digest::Main(0xaa02_3608_508d_476b),
        not_evaluated: "that the record took as many rows as its batch has; the chain and the names (ghost); the pages of a row's earlier steps, and which of them have left",
        check: rows_paged,
    },
    BatchMirror {
        name: "records_named",
        file: "runtime/execution/src/session/names.rs",
        digest: Digest::Main(0x1a09_eb79_2c36_4d0b),
        not_evaluated: "the names themselves, those of the outputs that the GPU still holds too, batched_requests_in_step_graph, and kind_backs_named, that the step before a batch token is the one that the step graph gives (ghost); records of one request; a count that no packed launch shows (`Seen::counted` says how many records show all three)",
        check: counted,
    },
    BatchMirror {
        name: "names_served",
        file: "runtime/execution/src/session/names.rs",
        digest: Digest::Main(0x7a5a_ff7b_cc40_7c7f),
        not_evaluated: "each earlier step's own stage (ghost: both stages are asked)",
        check: served,
    },
];

/// Every mirror of the records' rows: each one's name and verdict.
pub fn evaluate_batches(r: &BatchRun) -> Vec<(&'static str, Result<(), String>)> {
    BATCH_MIRRORS
        .iter()
        .map(|m| (m.name, (m.check)(r)))
        .collect()
}
