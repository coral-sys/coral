//! The plans that update a persistent table. Each plan invocation writes one run of the table's
//! words, on every rank, and nothing else. A plan writes runs of one length, a number of whole
//! rows, so its staging slot is exactly as long as what a plan invocation uploads. A table has a
//! plan for each length in [`run_lengths`]. The frame parameters in use are the page counts and the
//! slots, as in every plan, and the run's first word, whose range ends where the run would pass the
//! table's end. So the run lies in the table for every argument in the ranges.
//!
//! On each rank a host unit copies the run from the inbox block of the plan invocation into the
//! staging slot, and an upload copies the slot into the table at the run's first word. The upload
//! takes the table's facts from the plan's entry (carried from the plan invocation before) and
//! states them again in its `int_post`, so the plan's exit carries them on. Only the staged words
//! are new. The fill states that the slot has the inbox's words, so they are the run's
//! (`state_copy`).
use super::frame::{Frame, Home, Homes, RankIx};
use super::load::{carried_tables, weight_homes, Serving};
use super::copies::{empty_binding, moved, state_copy, writing, HOST};
use super::{BuildError, PlanOut, PlanRole, Target};
use coral_plan_schema::copy::{copied_bytes, copy_launch, CodeOfRank, Copier};
use coral_plan_schema::data::{
    AffineWire, AssertWire, CellWire, ContractWire, EventWire, EventSrcsWire, LinearWire, PlanWire,
    SrcWire, UnitWire, VarWire, ViewWire,
};
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, ParamIxWire, StreamIxWire, UnitIxWire};
use std::collections::BTreeMap;

/// The run's first word: frame parameter 1. It counts words, and a run is whole rows. The plan
/// allows a run that starts inside a row; the session starts each run at a row, `width * row`.
const START: ParamIxWire = ParamIxWire(1);

/// The numbers of rows that a run can have, for a table of `rows` rows: every power of two below
/// `rows`, then `rows` itself, each once. The engine widens a run to one of these lengths
/// (`slot_rows`).
pub fn run_lengths(rows: u64) -> Vec<u64> {
    let mut lengths: Vec<u64> = (0..u64::BITS)
        .map(|k| 1 << k)
        .take_while(|l| *l < rows)
        .collect();
    if rows > 0 {
        lengths.push(rows);
    }
    lengths
}

/// A persistent table, as its update plans write it.
pub(crate) struct KeptTable<'a> {
    /// Its role.
    pub(crate) role: &'a str,
    /// Its rows.
    pub(crate) rows: u64,
    /// The words of a row.
    pub(crate) width: u64,
    /// The facts that every plan carries about it, each with the rank of the table buffer that its
    /// words read.
    pub(crate) facts: Vec<(u64, AssertWire)>,
}

impl<'a> KeptTable<'a> {
    /// Reads off the shape of the table `role`. `sizes` has its size in bytes on each rank, `facts`
    /// are its carried facts, and `buffers` are its buffer numbers in every plan. The width of a
    /// row is what the kernels of `contracts` find a row by: they load word `width * row + entry`.
    /// If no kernel does, it is what the values of their ports are found by. A table that is always
    /// loaded by one coordinate is one row. Refused: bytes that are no whole number of words, ranks
    /// whose tables differ in size, no words, two widths, or words that are no whole number of
    /// rows.
    pub(crate) fn read(
        (role, sizes): (&'a str, &[(u64, u64)]),
        facts: Vec<(u64, AssertWire)>,
        buffers: &[BufferIxWire],
        contracts: &[ContractWire],
    ) -> Result<KeptTable<'a>, BuildError> {
        if let Some((rank, bytes)) = sizes.iter().find(|(_, bytes)| bytes % 4 != 0) {
            return Err(BuildError::TableBytes {
                role: role.to_string(),
                rank: *rank,
                bytes: *bytes,
            });
        }
        let words = sizes.first().map_or(0, |(_, bytes)| bytes / 4);
        if sizes.iter().any(|(_, bytes)| bytes / 4 != words) {
            return Err(BuildError::TableSizes {
                role: role.to_string(),
                sizes: sizes.to_vec(),
            });
        }
        if words == 0 {
            return Err(BuildError::EmptyTable {
                role: role.to_string(),
            });
        }
        let widths_of = |views: Vec<&ViewWire>| {
            let words = views
                .into_iter()
                .flat_map(|v| &v.cells)
                .flat_map(|c| &c.offset.words)
                .map(|(_, w)| w);
            let mut widths: Vec<u64> = words
                .filter(|w| buffers.contains(&w.buffer) && w.index.terms.len() > 1)
                .map(|w| {
                    w.index
                        .terms
                        .iter()
                        .map(|(k, _)| k.unsigned_abs())
                        .max()
                        .unwrap_or(0)
                })
                .collect();
            widths.sort_unstable();
            widths.dedup();
            widths
        };
        let mut widths = widths_of(
            contracts
                .iter()
                .flat_map(|c| &c.events)
                .flat_map(|e| &e.reads)
                .collect(),
        );
        // A kernel that reads through a list made from the table loads no word of the table by a
        // row. Then the words that find its ports' values give the width.
        if widths.is_empty() {
            widths = widths_of(
                contracts
                    .iter()
                    .flat_map(|c| &c.inputs)
                    .map(|i| &i.view)
                    .collect(),
            );
        }
        let width = match widths[..] {
            [] => words,
            [w] if w > 0 && words % w == 0 => w,
            _ => {
                return Err(BuildError::TableRows {
                    role: role.to_string(),
                    words,
                    widths,
                })
            }
        };
        Ok(KeptTable {
            role,
            rows: words / width,
            width,
            facts,
        })
    }
}

/// `n` bytes or words of the table `role` as the signed number that plan data holds. Refused: more
/// than it can.
pub(crate) fn signed(role: &str, n: u64) -> Result<i64, BuildError> {
    i64::try_from(n).map_err(|_| BuildError::TableTooLong {
        role: role.to_string(),
        n,
    })
}

/// Checks the update plans among `plans`, whose units run `contracts` and whose roles and homes are
/// in `out`. Refused: two plans with one name; a plan that names no contract for a unit, copies
/// nothing, or has no slot and no inbox; a slot or an inbox that is not exactly as long as what
/// each copy of its plan moves; two plans that have the same home for a slot or an inbox but give
/// it two sizes, which a session that makes its homes by these names would take for one; and a list
/// of plans that is not as long as `out`.
pub fn check_runs(
    plans: &[PlanWire],
    contracts: &[ContractWire],
    out: &[PlanOut],
) -> Result<(), BuildError> {
    let mut seen: Vec<&PlanRole> = vec![];
    let mut sizes: BTreeMap<(u64, &Home), Option<i64>> = BTreeMap::new();
    if plans.len() != out.len() {
        return Err(BuildError::PlanCount {
            plans: plans.len(),
            out: out.len(),
        });
    }
    for (plan, o) in plans.iter().zip(out) {
        let PlanRole::Update { table, rows } = &o.role else {
            continue;
        };
        if seen.contains(&&o.role) {
            return Err(BuildError::DuplicateUpdatePlan {
                table: table.clone(),
                rows: *rows,
            });
        }
        seen.push(&o.role);
        let copies: Option<Vec<&ContractWire>> = plan
            .units
            .iter()
            .map(|u| contracts.get(u.contract.0 as usize))
            .collect();
        let events = copies.iter().flatten().flat_map(|c| &c.events);
        let moved: Vec<Option<i64>> = events
            .flat_map(|e| &e.launches)
            .map(|l| moved_bytes(copied_bytes(l)))
            .collect();
        let staged = || {
            o.homes
                .iter()
                .filter(|(_, h, _)| matches!(h, Home::Slot(_) | Home::Inbox(_)))
        };
        if copies.is_none() || moved.is_empty() || staged().next().is_none() {
            return Err(BuildError::RunCopies {
                table: table.clone(),
                tokens: *rows,
            });
        }
        for (rank, home, b) in staged() {
            let alloc = plan
                .frame
                .buffers
                .get(b.0 as usize)
                .and_then(|x| plan.frame.allocs.get(x.alloc as usize));
            let bytes = alloc.and_then(|a| {
                a.tiles
                    .iter()
                    .try_fold(0i64, |n, t| n.checked_add(one_number(t)?))
            });
            if *sizes.entry((*rank, home)).or_insert(bytes) != bytes {
                return Err(BuildError::RunHome {
                    rank: *rank,
                    home: format!("{home:?}"),
                });
            }
            if bytes.is_none() || moved.iter().any(|m| *m != bytes) {
                return Err(BuildError::RunBytes {
                    rank: *rank,
                    home: format!("{home:?}"),
                    bytes,
                });
            }
        }
    }
    Ok(())
}

/// The number of bytes that a copy's launch moves, if it is constant.
fn moved_bytes(bytes: Option<&AffineWire>) -> Option<i64> {
    bytes
        .filter(|b| b.words.is_empty())
        .and_then(|b| one_number(&b.linear))
}

/// The value of `l`, if nothing in it varies.
fn one_number(l: &LinearWire) -> Option<i64> {
    (l.terms.is_empty() && l.stride_terms.is_empty()).then_some(l.constant)
}

/// The plan that writes `run` whole rows of the persistent table `kept`, and the homes of its
/// frame. It passes on the weight facts of the serving plan `s`, and its facts about the other
/// persistent tables, unchanged, so the next plan invocation finds them. Its frame numbers the
/// deployment's persistent tables first, as every plan does. Its contracts are appended to
/// `contracts`. Refused: a table too long for the numbers of plan data.
pub(crate) fn update_plan(
    kept: &KeptTable<'_>,
    run: u64,
    s: &Serving<'_>,
    t: &Target,
    kernels: (u64, u64),
    contracts: &mut Vec<ContractWire>,
) -> Result<(PlanWire, Homes), BuildError> {
    let (copy, host_copy) = kernels;
    let weights = &weight_homes(s);
    let mut frame = Frame::with_tables(t.pool.clone(), s.tables, &[]);
    let lin = |c: i64, terms: Vec<(i64, VarWire)>| LinearWire {
        constant: c,
        terms,
        stride_terms: vec![],
    };
    let konst = |c: i64| AffineWire {
        linear: lin(c, vec![]),
        words: vec![],
    };
    let (words, length) = (kept.rows * kept.width, run * kept.width);
    let (run_words, run_bytes) = (signed(kept.role, length)?, signed(kept.role, length * 4)?);
    let last_start = signed(kept.role, words - length)?;
    let table_home = Home::Shared(kept.role.to_string());
    let run_home = || {
        Box::new(Home::Run {
            table: kept.role.to_string(),
            tokens: run,
        })
    };
    // The run's words; with `at_start`, from the run's first word on (a shift of `4 * START`
    // bytes). So the write to the table is the slot's run moved by one distance, which is the form
    // that a copy must have.
    let run_view = |b: BufferIxWire, at_start: bool, write: bool| -> ViewWire {
        let offset = if at_start {
            lin(0, vec![(4, VarWire::Dim(0)), (4, VarWire::Param(START))])
        } else {
            lin(0, vec![(4, VarWire::Dim(0))])
        };
        let view = ViewWire {
            rank: 1,
            bounds: vec![lin(run_words, vec![])],
            guards: vec![],
            cells: vec![CellWire {
                buffer: b,
                offset: AffineWire {
                    linear: offset,
                    words: vec![],
                },
                width: 4,
            }],
            write_units: vec![],
            codec: 0,
            lane: lin(0, vec![]),
        };
        if write {
            writing(view)
        } else {
            view
        }
    };
    let mut units: Vec<UnitWire> = vec![];
    let (mut entry, mut exit, mut exit_srcs) = (vec![], vec![], vec![]);
    for (rank, home, bytes, fact) in weights {
        let AssertWire::Stores { view, target } = fact else {
            continue;
        };
        let b = frame.buffer(RankIx(*rank), home.clone(), *bytes);
        let f = AssertWire::Stores {
            view: moved(view, b),
            target: target.clone(),
        };
        exit_srcs.push(SrcWire::Entry(entry.len() as u64));
        exit.push(f.clone());
        entry.push(f);
    }
    // Every plan's exit has the facts about every table. Those about the tables that this plan does
    // not write are passed on unchanged.
    for (role, rank, bytes, mut f) in carried_tables(s)
        .into_iter()
        .filter(|(role, ..)| role != kept.role)
    {
        let table = frame.buffer(RankIx(rank), Home::Shared(role), bytes);
        point_words_at(&mut f, table);
        exit_srcs.push(SrcWire::Entry(entry.len() as u64));
        exit.push(f.clone());
        entry.push(f);
    }
    let mut ranks: Vec<u64> = kept.facts.iter().map(|(r, _)| *r).collect();
    ranks.sort_unstable();
    ranks.dedup();
    for rank in ranks {
        let table = frame.buffer(RankIx(rank), table_home.clone(), words * 4);
        let slot = frame.buffer(RankIx(rank), Home::Slot(run_home()), length * 4);
        let inbox = frame.buffer(RankIx(rank), Home::Inbox(run_home()), length * 4);
        // The facts about this rank's table, their words pointed at this plan's table buffer. Each
        // is an entry fact of this plan.
        let mut mine = vec![];
        for (_, f) in kept.facts.iter().filter(|(r, _)| *r == rank) {
            let mut f = f.clone();
            point_words_at(&mut f, table);
            entry.push(f.clone());
            mine.push((entry.len() as u64 - 1, f));
        }
        // One copy of the run from the start of `from` to the buffer `to.0`: at the run's first
        // word if `to.1`, else at the buffer's start.
        let copy_unit = |kernel: u64,
                         by: Copier<'_>,
                         from: BufferIxWire,
                         to: (BufferIxWire, bool),
                         int: Vec<AssertWire>| {
            let first = |at: bool| AffineWire {
                linear: lin(
                    0,
                    if at {
                        vec![(4, VarWire::Param(START))]
                    } else {
                        vec![]
                    },
                ),
                words: vec![],
            };
            let ends = ((from, first(false)), (to.0, first(to.1)));
            let launch = copy_launch(
                CodeOfRank { kernel, rank },
                by,
                ends.0,
                ends.1,
                konst(run_bytes),
            );
            ContractWire {
                events: vec![EventWire {
                    launches: vec![launch],
                    preds: vec![],
                    reads: vec![run_view(from, false, false)],
                    writes: vec![run_view(to.0, to.1, true)],
                    int_pre: int.clone(),
                    int_post: int,
                }],
                items: konst(0),
                inputs: vec![],
                body: vec![],
                outputs: vec![],
            }
        };
        let own = Copier {
            device: HOST,
            peer: None,
            digest: &t.host_copy_digest,
        };
        let mut fill = copy_unit(host_copy, own, inbox, (slot, false), vec![]);
        // The fill states that the slot has the inbox's words, since only a contract can say what a
        // kernel leaves there.
        state_copy(&mut fill, slot, inbox, length * 4)?;
        let filled = units.len() as u64;
        units.push(UnitWire {
            contract: ContractIxWire(contracts.len() as u64),
            binding: empty_binding(),
            stream: StreamIxWire(t.ranks.len() as u64),
            waits: vec![],
            int_srcs: vec![EventSrcsWire { srcs: vec![] }],
        });
        contracts.push(fill);
        let facts_here: Vec<AssertWire> = mine.iter().map(|(_, f)| f.clone()).collect();
        let n = facts_here.len();
        let by = Copier {
            device: t.device(rank),
            peer: Some(HOST),
            digest: &t.copy_digest,
        };
        let upload = copy_unit(copy, by, slot, (table, true), facts_here);
        let at = units.len() as u64;
        units.push(UnitWire {
            contract: ContractIxWire(contracts.len() as u64),
            binding: empty_binding(),
            stream: StreamIxWire(rank),
            waits: vec![UnitIxWire(filled)],
            int_srcs: vec![EventSrcsWire {
                srcs: mine.iter().map(|(i, _)| SrcWire::Entry(*i)).collect(),
            }],
        });
        contracts.push(upload);
        for (k, (_, f)) in mine.into_iter().enumerate().take(n) {
            exit.push(f);
            exit_srcs.push(SrcWire::Post {
                unit: at,
                event: 0,
                index: k as u64,
            });
        }
    }
    let mut params = t.sizes_alone(s.params);
    params[START.0 as usize] = (0, last_start);
    let plan = PlanWire {
        units,
        // One stream for each device, and the host's own, where the fills run. Each upload waits
        // for its fill.
        streams: t.ranks.len() as u64 + 1,
        entry,
        exit,
        exit_srcs,
        frame: frame.data(&t.ranks, HOST, params),
        captured: None,
        hints: vec![],
    };
    Ok((plan, frame.homes()))
}

/// Makes every word in the fact read buffer `b`.
fn point_words_at(a: &mut AssertWire, b: BufferIxWire) {
    let terms: Vec<&mut AffineWire> = match a {
        AssertWire::AllHold {
            guards,
            conclusion: term,
            ..
        }
        | AssertWire::Distinct {
            guards,
            value: term,
            ..
        } => guards.iter_mut().chain(std::iter::once(term)).collect(),
        AssertWire::Apart { left, right } => left
            .guards
            .iter_mut()
            .chain(std::iter::once(&mut left.value))
            .chain(right.guards.iter_mut())
            .chain(std::iter::once(&mut right.value))
            .collect(),
        AssertWire::Stores { .. } => return,
    };
    for x in terms {
        for (_, w) in &mut x.words {
            w.buffer = b;
        }
    }
}
