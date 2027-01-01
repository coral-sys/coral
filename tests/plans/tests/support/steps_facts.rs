//! **The facts of a plan's launches, asked of the blocks that the host's own writer makes.** A
//! verified plan says that its launches' facts follow from what the host promises. Whether the host
//! writes words of which they are true is the writer's theorem; this asks it of real steps, each
//! fact by itself, also those that the theorem covers. A fact on a word that the block does not
//! hold is not asked, and is listed by name. Test code.
#![allow(dead_code, reason = "each test target uses part of the support")]
use crate::families::Words;
use crate::written;
use coral_collections::ragged::Ragged;
use coral_plan_dataflow::with_writers::NoWriter;
use coral_plan_ir::data::{
    kind_width, AffineData, AssertData, DeploymentData, FamilyData, FrameData, LinearData, VarData,
    WordData,
};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::plugin::codec::CodecList;
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::LaunchWire;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_verifier::only_upload::list_plan_events;
use coral_planner_lm::merge::{merge, Merging};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_runtime_requests::RowListsWire;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::session_library::SessionLibrary;

use coral_plan_input_tables::column::Column;
use coral_runtime_table_checks::staged_facts::kept_block::block::BlockColumn;
use coral_runtime_table_checks::staged_facts::kept_block::kept::{BlockColumns, ReusedBlock};
use coral_runtime_table_checks::staged_facts::kept_block::listed::ListedBatch;
use coral_runtime_table_checks::staged_facts::kept_block::room::has_room;
use coral_runtime_table_checks::staged_facts::kept_block::rows::RequestInputWords;
use coral_runtime_table_checks::staged_facts::kept_block::writer::PluginTableWriter;
use coral_runtime_table_checks::staged_facts::owned_rows::{OwnedPages, OwnedStores};
use coral_runtime_table_checks::staged_facts::record_check::{BatchPages, LentLists, StoreCells};
use coral_runtime_table_checks::staged_facts::record_feed::TokenFeed;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_numbers::NumberWord;
use coral_runtime_table_checks::staged_facts::record_states::{RequestStateRead, UnitWordsByStore};
use coral_runtime_table_checks::staged_facts::record_uploads::BlockUpload;
use coral_runtime_table_checks::staged_facts::row_lists::row_lists;
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_runtime_table_checks::staged_facts::{facts_decided, FactScratch, StagedTable};
use coral_server_scheduling_policy::active_requests::{keep_to_groups, RequestAsk};
use coral_server_scheduling_policy::Knobs;
use coral_test_plans::read::ReadPlans;
use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};
use vstd::prelude::Ghost;

const NO_WRITER: Option<PluginTableWriter<NoWriter>> = None;

/// What a request asks of a word that it takes as the likeliest: the third number is 1.0.
const GREEDY: [u32; 7] = [0, 0, 0x3f80_0000, 0, 0, 0, 0];

/// A step: of each request its rows before the step and in it.
#[derive(Clone, Debug)]
pub struct Step {
    pub name: String,
    pub requests: Vec<(usize, usize)>,
    /// The requests have the pages before the step in common, as with a kept prefix.
    pub shared: bool,
}

impl Step {
    pub fn of(name: &str, requests: &[(usize, usize)]) -> Step {
        Step {
            name: name.into(),
            requests: requests.to_vec(),
            shared: false,
        }
    }

    pub fn on_a_kept_prefix(name: &str, requests: &[(usize, usize)]) -> Step {
        Step {
            shared: true,
            ..Step::of(name, requests)
        }
    }
}

/// The pages that each request lists in a store, and behind how many of its own the first stands.
pub type ListedPages = Vec<(u32, Vec<u32>)>;

/// The table of pages of a store, which the host sends by itself and not in the block: a row for
/// each request that the plan has room for, of `width` words, and in it the pages that the request
/// lists. The other words are 0, the page that is nobody's.
struct PageTable {
    /// Its name in the plan.
    name: String,
    buffers: Vec<BufferIx>,
    rows: usize,
    width: usize,
}

/// What is changed of a step before its facts are asked.
pub enum Planted<'a> {
    Nothing,
    /// The block, as the host's writer leaves it.
    Block(&'a dyn Fn(&mut [u8])),
    /// The pages that the requests list in this store, before the host writes anything.
    Lists(usize, &'a dyn Fn(&mut ListedPages)),
    /// The words of this store's table of pages alone, a row of the given width for each request.
    Table(usize, &'a dyn Fn(&mut [i32], usize)),
}

/// A fact of a launch, in words.
pub struct Fact {
    pub text: String,
    data: AssertData,
    /// The host's tables that it reads.
    tables: BTreeSet<String>,
    /// The words of its conclusion, how many times each stands there and whose it is. A fact says
    /// that its conclusion is 0 or more.
    concludes: Vec<(i64, String)>,
    /// The buffers of its words that no upload fills.
    missing: BTreeSet<String>,
}

/// What the block of one step says.
pub struct Said {
    /// The facts that hold on it.
    pub holds: usize,
    /// Those that do not: their place in [`Opened::facts`], and where they fail.
    pub broken: Vec<(usize, String)>,
    /// Those that the block does not decide, by their place.
    pub not_asked: Vec<usize>,
    pub took: Duration,
}

/// A serving plan, its writer and the facts of its launches, each once.
pub struct Opened {
    plan: usize,
    whole: written::Whole,
    columns: BlockColumns,
    ranges: Vec<(i64, i64)>,
    /// The pages of each store.
    pools: Vec<u32>,
    page_tables: Vec<PageTable>,
    /// The units of the request slots for states, the empty one among them, or 0.
    units: usize,
    /// The name of each of the block's tables, as the plan has it, in the order of the columns.
    tables: Vec<String>,
    pub facts: Vec<Fact>,
    /// How many facts the launches state, the same one again in another among them.
    pub stated: usize,
}

/// The words of `a`.
fn affines(a: &mut AssertData) -> Vec<&mut AffineData> {
    fn of<'a>(guards: &'a mut [AffineData], x: &'a mut AffineData) -> Vec<&'a mut AffineData> {
        guards.iter_mut().chain([x]).collect()
    }
    match a {
        AssertData::AllHold {
            guards, conclusion, ..
        } => of(guards, conclusion),
        AssertData::Distinct { guards, value, .. } => of(guards, value),
        AssertData::Apart { left, right } => {
            let mut all = of(&mut left.guards, &mut left.value);
            all.extend(of(&mut right.guards, &mut right.value));
            all
        }
        AssertData::Stores { .. } => vec![],
    }
}

fn sum(l: &LinearData) -> String {
    let term = |(k, v): &(i64, VarData)| match v {
        VarData::Dim(d) => format!("{k} d{d} + "),
        VarData::Param(p) => format!("{k} p{} + ", p.0),
        _ => format!("{k} ? + "),
    };
    l.terms.iter().map(term).collect::<String>() + &l.constant.to_string()
}

/// A word's table by its name in the plan, and its place in it.
type Names<'a> = &'a dyn Fn(BufferIx, i64) -> (String, i64);

fn affine(a: &AffineData, names: Names<'_>) -> String {
    a.words.iter().fold(sum(&a.linear), |s, (k, w)| {
        let (table, from) = names(w.buffer, w.index.constant);
        let at = LinearData {
            constant: w.index.constant - from,
            terms: w.index.terms.clone(),
            stride_terms: vec![],
        };
        s + &format!(" + {k} {table}[{}]", sum(&at))
    })
}

fn said(a: &AssertData, names: Names<'_>) -> String {
    let one = |rank: u64, bounds: &[LinearData], guards: &[AffineData], x: &AffineData| {
        let bounds: Vec<_> = bounds.iter().map(sum).collect();
        let guards: Vec<_> = guards.iter().map(|g| affine(g, names)).collect();
        format!(
            "rank {rank} below {bounds:?} where {guards:?}: {}",
            affine(x, names)
        )
    };
    let side = |f: &FamilyData| one(f.rank, &f.bounds, &f.guards, &f.value);
    match a {
        AssertData::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } => format!("0 or more: {}", one(*rank, bounds, guards, conclusion)),
        AssertData::Distinct {
            rank,
            bounds,
            guards,
            value,
        } => format!("another each: {}", one(*rank, bounds, guards, value)),
        AssertData::Apart { left, right } => format!("apart: {} | {}", side(left), side(right)),
        AssertData::Stores { .. } => "what a buffer stores".into(),
    }
}

impl Opened {
    /// Plan `q` of `p`, for a server with library `L`, whose request slots have `units` units for
    /// states.
    ///
    /// # Errors
    /// What refuses the plan, or a table that the host's writer has no column for.
    pub fn of<L: SessionLibrary, C: CodecList>(
        p: &ReadPlans,
        q: usize,
        units: usize,
    ) -> Result<Opened, String> {
        let d = &p.deployment;
        // Why the events of a plan have no list, by name: the opening says only that it is so.
        if let Err(why) = list_plan_events(d, q, 0, &mut 0) {
            println!("EVENTS plan {q}: {why:?}");
        }
        let whole = written::opened_whole::<L, C>(d, q)?;
        if let Err(e) = &whole.plan {
            println!("THEOREM plan {q}: {}", written::told(d, q, e));
        }
        let columns = BlockColumns::open(&whole.writer).ok_or_else(|| {
            written::has_no_columns(&whole.writer).unwrap_or_else(|| "no columns".into())
        })?;
        for t in &columns.tables {
            println!("COLUMN plan {q}: {} words at {}", t.at.n, t.at.at);
        }
        println!(
            "NUMBERS plan {q}: {} tables",
            whole.writer.numbers_plan.len()
        );
        // The tables of the block by name: the host's buffer and the device's have the same places.
        let out = &p.plans[q];
        let mut staged: BTreeMap<u64, Vec<(i64, String)>> = BTreeMap::new();
        for (_, home, buffer, byte) in &out.staged {
            let at = i64::try_from(*byte).map_err(|e| e.to_string())?;
            for u in whole.list.iter().filter(|u| u.part.buffer == *buffer) {
                let name = format!("{home:?}");
                for b in [u.dev, u.slot] {
                    staged.entry(b.0).or_default().push((at, name.clone()));
                }
            }
        }
        staged.values_mut().for_each(|t| {
            t.sort();
            t.dedup();
        });
        let home = |b: BufferIx| {
            let of = out.homes.iter().find(|h| h.2 == b);
            of.map_or(format!("buffer {}", b.0), |h| format!("{:?}", h.1))
        };
        let names = |b: BufferIx, constant: i64| {
            let Some(tables) = staged.get(&b.0) else {
                return (home(b), 0);
            };
            // The words of the block have four bytes.
            let at = tables.iter().rfind(|(at, _)| *at <= 4 * constant);
            at.map_or((home(b), 0), |(at, name)| (name.clone(), at / 4))
        };
        let ranges = d.plans[q].frame.params.clone();
        let pools = pools(d, q, &whole, &ranges)?;
        println!("PAGES plan {q}: {pools:?}");
        let inside = |at: usize| {
            whole
                .list
                .iter()
                .find(|u| (u.part.start..u.part.end).contains(&at))
        };
        let named = |t: &BlockColumn| {
            let part = inside(t.at.at)?;
            let byte = i64::try_from(t.at.at - part.part.start).ok()?;
            let of = staged.get(&part.dev.0)?;
            let (at, name) = of.iter().rfind(|(at, _)| *at <= byte)?;
            // A table in rows of several words has a column for each.
            Some(format!("{name} word {}", (byte - at) / 4))
        };
        let tables = columns.tables.iter();
        let tables = tables
            .map(|t| named(t).unwrap_or_else(|| "?".into()))
            .collect();
        let mut seen = BTreeSet::new();
        let (mut facts, mut stated) = (vec![], 0);
        for u in &d.plans[q].units {
            let k = u.contract.0 as usize;
            let wires = &p.built.deployment.contracts[k].events;
            for (event, wire) in d.contracts[k].events.iter().zip(wires) {
                assert_eq!(event.int_pre.len(), wire.int_pre.len());
                for (fact, wire) in event.int_pre.iter().zip(&wire.int_pre) {
                    stated += 1;
                    if !seen.insert(wire) {
                        continue;
                    }
                    let mut data = fact.clone();
                    let words = affines(&mut data);
                    let words = words.iter().flat_map(|a| &a.words).map(|(_, w)| w.buffer);
                    let missing = words.filter(|b| !staged.contains_key(&b.0)).map(home);
                    let missing = missing.collect();
                    let mut all = vec![];
                    for a in affines(&mut data) {
                        all.extend(a.words.iter().map(|(_, w)| (w.buffer, w.index.constant)));
                    }
                    let all = all.into_iter().filter(|(b, _)| staged.contains_key(&b.0));
                    let tables = all.map(|(b, constant)| names(b, constant).0).collect();
                    let concludes = match fact {
                        AssertData::AllHold { conclusion, .. } => {
                            let words = conclusion.words.iter();
                            let words = words.filter(|(_, w)| staged.contains_key(&w.buffer.0));
                            let of = |w: &WordData| names(w.buffer, w.index.constant).0;
                            words.map(|(times, w)| (*times, of(w))).collect()
                        }
                        _ => vec![],
                    };
                    facts.push(Fact {
                        concludes,
                        text: said(fact, &names),
                        missing,
                        tables,
                        data,
                    });
                }
            }
        }
        let page_tables = page_tables(&whole, &d.plans[q].frame, &facts, &home)?;
        Ok(Opened {
            plan: q,
            whole,
            columns,
            ranges,
            page_tables,
            pools,
            units,
            tables,
            facts,
            stated,
        })
    }

    /// The pages of each store that the requests of `step` list, and the number of the first one.
    /// `None`: a store has too few.
    fn pages(&self, step: &Step) -> Result<Option<Vec<ListedPages>>, String> {
        let w = &self.whole.writer;
        let mut all = vec![];
        for (e, c) in w.cells_plans.iter().enumerate() {
            // A store whose old pages leave, and of which no kernel reads a window by itself, keeps
            // what the plan's widest window reads.
            let own = w.windows_plan.iter().find(|x| x.store == e);
            let widest = w.windows_plan.iter().max_by_key(|x| x.back);
            let back = own.or(widest.filter(|_| c.first_at.is_some()));
            let cells = c.cells as usize;
            let first =
                |old: usize| back.map_or(0, |x| (old + 1).saturating_sub(x.back as usize) / cells);
            // Page 0 is nobody's.
            let (mut next, mut lists) = (1, Vec::<(u32, Vec<u32>)>::new());
            for (old, count) in &step.requests {
                let from = first(*old);
                let whole = old / cells;
                let list = (from..(old + count).div_ceil(cells)).map(|k| {
                    let others = lists.first().filter(|_| step.shared && k < whole);
                    let page = others.and_then(|(f, l)| l.get(k.checked_sub(*f as usize)?));
                    page.copied().unwrap_or_else(|| {
                        next += 1;
                        next - 1
                    })
                });
                let list = list.collect();
                lists.push((u32::try_from(from).map_err(|e| e.to_string())?, list));
            }
            let pool = self
                .pools
                .get(e)
                .ok_or("a store without a number of pages")?;
            if next > *pool {
                return Ok(None);
            }
            all.push(lists);
        }
        Ok(Some(all))
    }

    /// What the requests of `step` read and write in the stores of states: each has a state where
    /// it had rows before. As many as there are units for read a kept state and write into a unit
    /// of their own; the others write over what they read, as a request does that goes on from its
    /// own state, and as all do where the plan has one table for both.
    fn states(&self, step: &Step) -> UnitWordsByStore {
        let plans = &self.whole.writer.states_plan;
        let many = step.requests.len();
        let stores = plans.iter().map(|x| x.store + 1).max().unwrap_or(0);
        let (mut reads, mut writes) = (vec![vec![]; stores], vec![vec![]; stores]);
        for x in plans {
            let keeps = x.keeps as usize;
            for (s, (old, _)) in step.requests.iter().enumerate() {
                let from = 1 + s;
                reads[x.store].push(RequestStateRead {
                    from,
                    cell: 0,
                    has: *old > 0,
                });
                let past = keeps == 1 && 1 + many + s >= self.units;
                if x.in_one_table() || past {
                    writes[x.store].push(from);
                } else {
                    writes[x.store].extend((0..keeps).map(|k| 1 + many + s * keeps + k));
                }
            }
        }
        let read: Vec<&[RequestStateRead]> = reads.iter().map(Vec::as_slice).collect();
        let written: Vec<&[usize]> = writes.iter().map(Vec::as_slice).collect();
        UnitWordsByStore {
            reads: Ragged::from_rows(&read),
            writes: Ragged::from_rows(&written),
            cuts: Ragged::new(),
        }
    }

    /// Writes the block of `step` over what the last one left in `kept`, and asks every fact of it.
    /// `None`: the writer has no room for the step, so that a server runs none of it.
    ///
    /// # Errors
    /// A parameter that is not in the plan's range.
    pub fn ask(&self, kept: &mut ReusedBlock, step: &Step) -> Result<Option<Said>, String> {
        self.ask_planted(kept, step, &Planted::Nothing)
    }

    /// The same with what `planted` changes.
    ///
    /// # Errors
    /// What [`Opened::ask`] refuses.
    pub fn ask_planted(
        &self,
        kept: &mut ReusedBlock,
        step: &Step,
        planted: &Planted<'_>,
    ) -> Result<Option<Said>, String> {
        let began = Instant::now();
        let w = &self.whole.writer;
        // A number for each step of a request, and no two requests have one in common.
        let first = |s: usize, old: usize| 1_000_000 * (s + 1) + old;
        let entry = |(s, (old, count)): (usize, &(usize, usize))| BatchEntry {
            first: first(s, *old),
            count: *count,
            old: *old,
            gives: OutputSteps::last(*count, true),
            way: None,
            chain: Ghost::assume_new(),
        };
        let batch = Batch {
            requests: step.requests.iter().enumerate().map(entry).collect(),
            load: Ghost::assume_new(),
            held: Ghost::assume_new(),
        };
        let mut most = BatchNumbers {
            requests: batch.requests.len(),
            ..BatchNumbers::none()
        };
        batch
            .requests
            .iter()
            .for_each(|r| most.add(r, Ghost::assume_new()));
        // A store has fewer pages than the step asks for: a server deals no such step.
        let Some(mut listed) = self.pages(step)? else {
            return Ok(None);
        };
        if let Planted::Lists(e, change) = planted {
            change(&mut listed[*e]);
        }
        let of_pages = self.page_words(&listed, planted)?;
        let pages: Vec<BatchPages<'_>> = listed
            .iter()
            .map(|lists| {
                let mut lent = LentLists::new();
                lists.iter().for_each(|(_, l)| lent.push_list(l));
                let mut p = BatchPages::whole(lent);
                p.first = lists.iter().map(|(first, _)| *first).collect();
                p
            })
            .collect();
        // A request with one row takes its word from the step before, where it had one.
        let fed = |s: usize, (old, count): (usize, usize)| {
            (count == 1 && old > 0).then(|| first(s, old) - 1)
        };
        let of = || step.requests.iter().copied().enumerate();
        let ups: Vec<Option<usize>> = of()
            .flat_map(|(s, r)| std::iter::repeat_n(fed(s, r), r.1))
            .collect();
        let prev: Vec<usize> = of().filter_map(|(s, r)| fed(s, r)).collect();
        let feed = w.feed_plan.is_some().then_some(TokenFeed {
            ups: &ups,
            prev: &prev,
        });
        // The numbers of the client's leaves: a row's place for each, and what a request asks of
        // its words.
        let rows = |below: usize| -> Vec<Vec<u32>> {
            let row =
                |(old, count): (usize, usize)| (old..old + count).map(|at| (at % below) as u32);
            of().map(|(_, r)| row(r).collect()).collect()
        };
        // The first leaf of a model's graph is the row's word, and every vocabulary has so many.
        let (places, ids) = (rows(usize::MAX), rows(1_000));
        let most_of_a_value = w.leaves_plan.iter().map(|x| x.elem_count).max();
        let nothing = vec![0u32; most_of_a_value.unwrap_or(0).max(1)];
        let none = vec![0u8; nothing.len()];
        let runs: Vec<RequestInputWords<'_>> = places
            .iter()
            .zip(&ids)
            .flat_map(|(places, ids)| {
                w.leaves_plan
                    .iter()
                    .map(|x| match (x.picked_only, x.elem_count) {
                        (false, 1) if x.node.base.0 == 0 => RequestInputWords::Words(ids),
                        (false, 1) => RequestInputWords::Words(places),
                        (true, 1) => RequestInputWords::Words(&nothing[..1]),
                        (_, 7) => RequestInputWords::Same(&GREEDY),
                        (_, n) if n > 7 => RequestInputWords::Value(&none[..n], x.kind),
                        (_, n) => RequestInputWords::Same(&nothing[..n]),
                    })
            })
            .collect();
        let words = self.states(step);
        let listed = ListedBatch::of(
            &batch,
            &pages,
            &words,
            (feed, &[]),
            &w.leaves_plan,
            (&runs, None),
            Ghost::assume_new(),
        );
        let owned: Vec<OwnedPages> = w
            .cells_plans
            .iter()
            .zip(&self.pools)
            .map(|(c, pages)| OwnedPages {
                cells: c.cells,
                pages: *pages,
                pages_may_leave: c.first_at.is_some(),
            })
            .collect();
        let stores = OwnedStores {
            pages: &owned,
            units: self.units,
        };
        let tables = &self.columns.tables;
        if !has_room(&listed, tables, tables.len(), &most, &stores) {
            return Ok(None);
        }
        kept.write_record(&self.columns, &NO_WRITER, &listed);
        let keys = InvocationKeys::Tokens(&batch);
        let params = self.whole.params.of(&keys, &most, 0, prev.len());
        let params = params.map_err(|e| format!("{}: {e:?}", step.name))?;
        for (p, (value, (lo, hi))) in params.iter().zip(&self.ranges).enumerate() {
            if value < lo || value > hi {
                return Err(format!("{}: parameter {p} is {value}", step.name));
            }
        }
        let mut block = kept.bytes().to_vec();
        if let Planted::Block(change) = planted {
            change(&mut block);
        }
        let staged: Vec<StagedTable<'_>> = self
            .whole
            .list
            .iter()
            .flat_map(|u| {
                let bytes = &block[u.part.start..u.part.end];
                [u.dev, u.slot].map(|buffer| StagedTable {
                    buffer,
                    offset: 0,
                    bytes,
                })
            })
            .chain(
                self.page_tables
                    .iter()
                    .zip(&of_pages)
                    .flat_map(|(t, bytes)| {
                        let of = |b: &BufferIx| StagedTable {
                            buffer: *b,
                            offset: 0,
                            bytes,
                        };
                        t.buffers.iter().map(of)
                    }),
            )
            .collect();
        let mut scratch = FactScratch::new();
        let (mut holds, mut broken, mut not_asked) = (0, vec![], vec![]);
        let words = Words::of(&params, &staged);
        for (at, fact) in self.facts.iter().enumerate() {
            // The engine's own check has no table of pages before it: it tries every point of a
            // fact, and a fact on a page has too many.
            if !fact.missing.is_empty() {
                match words.holds(&fact.data) {
                    Some(None) => holds += 1,
                    Some(Some(why)) => broken.push((at, why)),
                    None => not_asked.push(at),
                }
                continue;
            }
            let one = std::slice::from_ref(&fact.data);
            match facts_decided(one, &[], &params, &staged, &mut scratch) {
                Ok(r) if r.needs_proof.is_empty() && r.carried.is_empty() => holds += 1,
                Ok(_) => not_asked.push(at),
                Err(e) => broken.push((at, format!("{:?} at {:?}", e.cause, e.point))),
            }
        }
        Ok(Some(Said {
            holds,
            broken,
            not_asked,
            took: began.elapsed(),
        }))
    }

    /// The bytes of each store's table of pages, as the host sends it for the pages `listed`.
    fn page_words(
        &self,
        listed: &[ListedPages],
        planted: &Planted<'_>,
    ) -> Result<Vec<Vec<u8>>, String> {
        let table = |(e, (lists, t)): (usize, (&ListedPages, &PageTable))| {
            let mut words = vec![0_i32; t.rows * t.width];
            for (row, (_, pages)) in words.chunks_exact_mut(t.width).zip(lists) {
                let row = row.get_mut(..pages.len());
                let row = row.ok_or(format!("{}: {} pages", t.name, pages.len()))?;
                for (word, page) in row.iter_mut().zip(pages) {
                    *word = i32::try_from(*page).map_err(|e| e.to_string())?;
                }
            }
            match planted {
                Planted::Table(of, change) if *of == e => change(&mut words, t.width),
                _ => {}
            }
            Ok(words.iter().flat_map(|w| w.to_le_bytes()).collect())
        };
        let all = listed.iter().zip(&self.page_tables).enumerate();
        all.map(table).collect()
    }

    /// **The facts on the tables of pages, each told by its fault**, in each store: a page that is
    /// past the store or below 0, two pages of one request exchanged, a page that another request
    /// reads, a place for a new row that is one on or one short, and, where old pages leave, one
    /// more of them gone than are. Each fault is planted near the start of two texts, and far on in
    /// two, whose first pages have left. Gives the facts that were broken.
    ///
    /// # Errors
    /// A fault that no fact of its store tells, or what [`Opened::ask`] refuses.
    pub fn told_of_pages(&self, name: &str) -> Result<BTreeSet<usize>, String> {
        let mut seen = BTreeSet::new();
        for e in 0..self.page_tables.len() {
            let near = Step::of("near the start", &[(129, 1), (128, 1)]);
            let far = Step::of("far on", &[(24_065, 1), (4_096, 1)]);
            for step in [near, far] {
                seen.extend(self.told_of(name, e, &step)?);
            }
        }
        Ok(seen)
    }

    /// Where the word stands that the host writes first for store `e` in its column `of`, and how
    /// wide it is. `None`: the store has no such column.
    fn first_word(&self, e: usize, of: &str) -> Option<(usize, usize)> {
        let name = self.page_tables[e].name.replace("table", of);
        let column = self.tables.iter().position(|c| c.starts_with(&name))?;
        let c = &self.columns.tables[column].at;
        Some((c.at, kind_width(&c.kind) as usize))
    }

    /// The same for store `e` in `step`, whose two requests each write a row on the last of two
    /// pages or more: the first one behind a row of that page, and the second in its first place.
    fn told_of(&self, name: &str, e: usize, step: &Step) -> Result<BTreeSet<usize>, String> {
        let table = &self.page_tables[e].name;
        let past = i32::try_from(self.pools[e]).map_err(|e| e.to_string())?;
        let listed = self.pages(step)?.ok_or("a store with too few pages")?;
        let lists = &listed[e];
        let (gone, pages) = (lists[0].0, lists[0].1.len());
        if pages < 2 || lists[1].1.len() < 2 {
            return Err(format!("{name}, {table}: a request lists one page"));
        }
        // A word has its bytes in rising order.
        let moved = |(at, width): (usize, usize), by: i64| {
            move |block: &mut [u8]| {
                let word = &mut block[at..][..width];
                let mut whole = [0; 8];
                whole[..width].copy_from_slice(word);
                let whole = (i64::from_le_bytes(whole) + by).to_le_bytes();
                word.copy_from_slice(&whole[..width]);
            }
        };
        let place = self.first_word(e, "slots").ok_or("no places of new rows")?;
        let (one_on, one_short) = (moved(place, 1), moved(place, -1));
        let left = self.first_word(e, "first").map(|at| moved(at, 1));
        let last = pages - 1;
        let exchanged = |words: &mut [i32], _: usize| words.swap(last - 1, last);
        let too_high = |words: &mut [i32], _: usize| words[0] = past;
        let below = |words: &mut [i32], _: usize| words[0] = -1;
        let taken = |lists: &mut ListedPages| {
            let of_first = lists[0].1[last];
            *lists[1].1.last_mut().expect("two pages") = of_first;
        };
        let mut faults: Vec<(&str, Planted<'_>)> = vec![
            ("a page past the store", Planted::Table(e, &too_high)),
            ("a page below 0", Planted::Table(e, &below)),
            ("two pages exchanged", Planted::Table(e, &exchanged)),
            (
                "a page that another request reads",
                Planted::Lists(e, &taken),
            ),
            ("a place one on", Planted::Block(&one_on)),
            ("a place one short", Planted::Block(&one_short)),
        ];
        if let Some(left) = &left {
            faults.push(("one more page gone", Planted::Block(left)));
        }
        let mut seen = BTreeSet::new();
        for (fault, planted) in faults {
            let said = self.ask_planted(&mut self.empty(), step, &planted)?;
            let broken = said.ok_or("no room")?.broken;
            let of_table = |at: usize| self.facts[at].missing.contains(table);
            let own: Vec<_> = broken.iter().filter(|(at, _)| of_table(*at)).collect();
            println!(
                "PAGES {name}, {table}, {}, {gone} pages gone, {fault}: {} facts broken, {} of its \
                 table",
                step.name,
                broken.len(),
                own.len()
            );
            let Some((at, why)) = own.first() else {
                return Err(format!(
                    "{name}, {table}, {}: {fault} is not told",
                    step.name
                ));
            };
            println!("PAGES   fact {at}, {why}: {}", self.facts[*at].text);
            seen.extend(own.iter().map(|(at, _)| *at));
        }
        Ok(seen)
    }

    /// The facts on a table of pages, by their place.
    pub fn of_pages(&self) -> BTreeSet<usize> {
        let of = |f: &Fact| self.page_tables.iter().any(|t| f.missing.contains(&t.name));
        let all = self.facts.iter().enumerate();
        all.filter(|(_, f)| of(f)).map(|(at, _)| at).collect()
    }

    /// The words of each table of `kept`, in the order of the columns.
    fn words(&self, kept: &ReusedBlock) -> Vec<Vec<i64>> {
        let block = kept.bytes();
        let word = |c: &Column, k: usize| {
            let width = kind_width(&c.kind) as usize;
            let bytes = &block[c.at + k * c.step..][..width];
            match *bytes {
                [a, b, c, d] => i64::from(i32::from_le_bytes([a, b, c, d])),
                [a, b, c, d, e, f, g, h] => i64::from_le_bytes([a, b, c, d, e, f, g, h]),
                _ => bytes.iter().fold(0, |n, x| 256 * n + i64::from(*x)),
            }
        };
        let of = |t: &BlockColumn| (0..t.at.n).map(|k| word(&t.at, k)).collect();
        self.columns.tables.iter().map(of).collect()
    }

    /// Prints the tables that hold the same words at every one of `steps`, some of them not 0: one
    /// fact that the host writes in two places. It says nothing of steps that are not there.
    ///
    /// # Errors
    /// What [`Opened::ask`] refuses.
    pub fn alike(&self, name: &str, steps: &[Step]) -> Result<Vec<(String, String)>, String> {
        let many = self.tables.len();
        let pairs = (0..many).flat_map(|a| (a + 1..many).map(move |b| (a, b)));
        let (mut same, mut told): (Vec<_>, _) = (pairs.collect(), BTreeSet::new());
        let mut kept = self.empty();
        for step in steps {
            self.ask(&mut kept, step)?.ok_or("no room")?;
            let words = self.words(&kept);
            same.retain(|(a, b)| words[*a] == words[*b]);
            let some = |n: &usize| words[*n].iter().any(|w| *w != 0);
            told.extend((0..many).filter(some));
        }
        same.retain(|(a, _)| told.contains(a));
        let of = |(a, b): (usize, usize)| (self.tables[a].clone(), self.tables[b].clone());
        let same: Vec<_> = same.into_iter().map(of).collect();
        println!("TABLES {name}: {:?}", self.tables);
        for (a, b) in &same {
            println!("ALIKE {name}: {a} and {b}");
        }
        Ok(same)
    }

    /// **The tables of which one fact is asked twice**, out of `alike` ([`Opened::alike`]): two
    /// that hold the same words at every real step, and whose words the same facts tie to the
    /// starts and the lengths of the requests, from above and from below. So what the one says the
    /// other says too, by its facts and not by chance. Two that are tied from one side alone may
    /// say two things, as how many pages each of two stores has given back.
    pub fn told_twice(&self, alike: &[(String, String)]) -> Vec<(String, String)> {
        let by_request = |name: &String| ["starts", "lens"].iter().any(|t| name.contains(t));
        // The facts that tie the table `name` to those two alone, each with the side it bounds.
        let ties = |name: &str| -> BTreeSet<(String, bool)> {
            let mut all = BTreeSet::new();
            for fact in &self.facts {
                let (known, own): (Vec<_>, Vec<_>) =
                    fact.tables.iter().partition(|t| by_request(t));
                if own != [name] || known.is_empty() {
                    continue;
                }
                let said = fact.text.replace(name, "the table");
                let of = fact.concludes.iter().filter(|(_, table)| table == name);
                all.extend(of.map(|(times, _)| (said.clone(), *times > 0)));
            }
            all
        };
        let table = |word: &String| word.split(" word ").next().unwrap_or(word).to_string();
        let pairs = alike.iter().map(|(a, b)| (table(a), table(b)));
        let twice = pairs.filter(|(a, b)| {
            let both: Vec<_> = ties(a)
                .intersection(&ties(b))
                .map(|(_, side)| *side)
                .collect();
            a != b && both.contains(&true) && both.contains(&false)
        });
        twice.collect()
    }

    /// **Planted: word `row` of the one table whose name has `table` is one too high** in the block
    /// of `step`. Gives the facts that it breaks.
    ///
    /// # Errors
    /// No table of that name, or what [`Opened::ask`] refuses.
    pub fn one_too_high(
        &self,
        table: &str,
        row: usize,
        step: &Step,
    ) -> Result<Vec<(usize, String)>, String> {
        let at = self.tables.iter().position(|name| name.contains(table));
        let c = self.columns.tables[at.ok_or(format!("no table {table}"))?].at;
        let change = |block: &mut [u8]| {
            let word = &mut block[c.at + row * c.step..][..4];
            let was = i32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            word.copy_from_slice(&(was + 1).to_le_bytes());
        };
        let said = self.ask_planted(&mut self.empty(), step, &Planted::Block(&change))?;
        Ok(said.ok_or("no room")?.broken)
    }

    /// An empty block of the plan, as at a server's start.
    pub fn empty(&self) -> ReusedBlock {
        ReusedBlock::of(&self.columns, &NO_WRITER)
    }

    /// Asks every fact of each of `steps`, one behind the other in the same block, and prints what
    /// it found.
    ///
    /// # Errors
    /// A step that the writer has no room for, each broken fact by name, or a plan of which no fact
    /// was asked at some step.
    pub fn ask_all(&self, name: &str, steps: &[Step]) -> Result<(), String> {
        let mut kept = self.empty();
        let (mut wrong, mut ever) = (vec![], BTreeSet::new());
        let mut all = Duration::ZERO;
        for step in steps {
            let Some(s) = self.ask(&mut kept, step)? else {
                return Err(format!("{name}, {}: no room", step.name));
            };
            println!(
                "STEP {name}, {}: {} facts hold, {} broken, {} not asked, {:.1} s",
                step.name,
                s.holds,
                s.broken.len(),
                s.not_asked.len(),
                s.took.as_secs_f64()
            );
            if s.holds == 0 {
                return Err(format!("{name}, {}: no fact was asked", step.name));
            }
            wrong.extend(s.broken.iter().map(|(at, why)| {
                let fact = &self.facts[*at].text;
                format!("{name}, {}: fact {at}, {why}: {fact}", step.name)
            }));
            ever.extend(s.not_asked);
            all += s.took;
        }
        let mut by: BTreeMap<&BTreeSet<String>, Vec<usize>> = BTreeMap::new();
        ever.iter()
            .for_each(|at| by.entry(&self.facts[*at].missing).or_default().push(*at));
        println!(
            "FACTS {name}, plan {}: {} stated, {} different, {} not asked at some step, {} steps in \
             {:.1} s",
            self.plan,
            self.stated,
            self.facts.len(),
            ever.len(),
            steps.len(),
            all.as_secs_f64()
        );
        for (missing, facts) in &by {
            println!("NOT ASKED {name}: {} facts, for {missing:?}", facts.len());
            for at in facts {
                println!("NOT ASKED   {at}: {}", self.facts[*at].text);
            }
        }
        wrong.is_empty().then_some(()).ok_or(wrong.join("\n"))
    }

    /// What a server's batcher makes of a step that it dealt out: no more groups of rows than the
    /// plan's lists have places for.
    fn cut(&self, dealt: Vec<(usize, usize)>) -> Result<Vec<(usize, usize)>, String> {
        let Some(l) = row_lists(&self.whole.writer.numbers_plan)? else {
            return Ok(dealt);
        };
        let told = RowListsWire {
            groups: l.groups,
            rows: l.rows,
            small: l.small,
            small_requests: l.small_requests,
        };
        let knobs = Knobs {
            chunk: 1 << 12,
            page: 128,
            grain: 1,
            steps_per_batch: 1,
            pages_at_once: 1,
            token_from_host: true,
            token_from_gpu: false,
            depth: 1,
            places: 1 << 19,
            pages: 1 << 12,
            window: None,
        };
        // Each request is in the middle of a long prompt.
        let ask = |s: usize| RequestAsk {
            runs: true,
            at: dealt[s].0 as u32,
            len: 1 << 20,
            ..RequestAsk::default()
        };
        let mut rows: Vec<u32> = dealt.iter().map(|(_, count)| *count as u32).collect();
        keep_to_groups(&told, &mut rows, ask, knobs);
        let kept = dealt.iter().zip(&rows).filter(|(_, count)| **count > 0);
        Ok(kept
            .map(|((old, _), count)| (*old, *count as usize))
            .collect())
    }

    /// Steps by dice that a plan of `requests` requests and `tokens` rows may be dealt, those
    /// without room left out.
    ///
    /// # Errors
    /// What [`Opened::ask`] refuses, or a broken fact.
    pub fn by_dice(
        &self,
        name: &str,
        (requests, tokens): (usize, usize),
        longest: usize,
        many: usize,
    ) -> Result<(), String> {
        let mut dice = 7u64;
        let mut below = |n: usize| {
            dice = dice.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (dice >> 33) as usize % n
        };
        let (mut kept, mut asked, mut without, mut holds) = (self.empty(), 0, 0, usize::MAX);
        for n in 0..many {
            let mut left = tokens;
            let all = 1 + below(requests);
            let rows = (0..all).map(|s| {
                let room = left - (all - 1 - s);
                let most = [1, 2, 40, 300, room][below(5)].min(room);
                let count = 1 + below(most);
                left -= count;
                // One text is long. More would want more pages than a store has.
                let old = [4, 300, if s == 0 { longest - count } else { 2_000 }][below(3)];
                let old = below(old);
                (old, count)
            });
            let step = Step::of(&format!("dice {n}"), &self.cut(rows.collect())?);
            let Some(s) = self.ask(&mut kept, &step)? else {
                without += 1;
                continue;
            };
            if let Some((at, why)) = s.broken.first() {
                let fact = &self.facts[*at].text;
                return Err(format!("{name}, {step:?}: fact {at}, {why}: {fact}"));
            }
            asked += 1;
            holds = holds.min(s.holds);
        }
        println!("DICE {name}: {asked} steps, {without} without room, at least {holds} facts hold");
        (asked > many / 2)
            .then_some(())
            .ok_or(format!("{name}: {asked} of {many} steps by dice"))
    }

    /// Where the counts of closed blocks of `block` positions lie: their word in the device's
    /// buffer, and that buffer.
    fn closed_before(&self, block: u32) -> Option<(Vec<BufferIx>, i64)> {
        let mut plans = self.whole.writer.numbers_plan.iter();
        let x = plans.find(|x| matches!(x.what, NumberWord::ClosedBefore(k) if k == block))?;
        let inside = |u: &&BlockUpload| u.part.start <= x.at && x.at < u.part.end;
        let of: Vec<_> = self.whole.list.iter().filter(inside).collect();
        let at = (x.at - of.first()?.part.start) / kind_width(&x.kind) as usize;
        Some((of.iter().map(|u| u.dev).collect(), i64::try_from(at).ok()?))
    }

    /// **Planted: two counts in one table.** Each fact that reads how many blocks of `of` positions
    /// are closed reads the count of blocks of `other` in its place. Gives the facts that changed.
    ///
    /// # Errors
    /// A plan without one of the two tables.
    pub fn plant_one_table(&mut self, of: u32, other: u32) -> Result<BTreeSet<usize>, String> {
        let at = |k| {
            self.closed_before(k)
                .ok_or(format!("no table counts closed blocks of {k}"))
        };
        let ((buffers, from), (_, to)) = (at(of)?, at(other)?);
        let mut changed = BTreeSet::new();
        for (n, fact) in self.facts.iter_mut().enumerate() {
            for a in affines(&mut fact.data) {
                for (_, w) in &mut a.words {
                    if buffers.contains(&w.buffer) && w.index.constant == from {
                        w.index.constant = to;
                        changed.insert(n);
                    }
                }
            }
        }
        Ok(changed)
    }
}

/// The table of pages of each store, and how wide a row of it is: every word that `facts` read of
/// it stands at a place that is a number of whole rows and a place in one.
fn page_tables(
    whole: &written::Whole,
    frame: &FrameData,
    facts: &[Fact],
    home: &dyn Fn(BufferIx) -> String,
) -> Result<Vec<PageTable>, String> {
    let of = |c: &StoreCells| {
        let first = c.blocks.first().ok_or("a store without a table of pages")?;
        let name = home(*first);
        let mut widths = BTreeSet::new();
        for fact in facts {
            let mut data = fact.data.clone();
            for a in affines(&mut data) {
                let words = a.words.iter().filter(|(_, w)| c.blocks.contains(&w.buffer));
                let terms = words.flat_map(|(_, w)| &w.index.terms);
                widths.extend(terms.map(|(k, _)| *k).filter(|k| *k != 1));
            }
        }
        let [width] = widths.iter().copied().collect::<Vec<_>>()[..] else {
            return Err(format!("{name}: rows of {widths:?} words"));
        };
        let width = usize::try_from(width).map_err(|e| e.to_string())?;
        // The plan's buffer says how long the table is; a word of it has four bytes.
        let at = |n: u64| usize::try_from(n).map_err(|e| e.to_string());
        let b = frame.buffers.get(at(first.0)?);
        let b = b.ok_or("a table without a buffer")?;
        let tiles = frame.allocs.get(at(b.alloc)?);
        let tiles = tiles.and_then(|a| a.tiles.get(at(b.first).ok()?..at(b.first + b.count).ok()?));
        let most = |l: &LinearData| -> Option<i64> {
            let of = |(k, v): &(i64, VarData)| match v {
                VarData::Param(p) => Some(k * frame.params.get(usize::try_from(p.0).ok()?)?.1),
                _ => None,
            };
            Some(l.constant + l.terms.iter().map(of).sum::<Option<i64>>()?)
        };
        let bytes = tiles.and_then(|t| t.iter().map(most).sum::<Option<i64>>());
        let bytes = u64::try_from(bytes.ok_or("a table of unknown length")?);
        let rows = at(bytes.map_err(|e| e.to_string())? / 4)? / width;
        println!("PAGES {name}: {rows} rows of {width} words");
        Ok(PageTable {
            name,
            buffers: c.blocks.clone(),
            rows,
            width,
        })
    };
    whole.places.cells.iter().map(of).collect()
}

/// How many pages each store of plan `q` has: every launch that reads a table of pages says that
/// its words are below that number, which is a parameter of the plan with one value.
fn pools(
    d: &DeploymentData,
    q: usize,
    whole: &written::Whole,
    ranges: &[(i64, i64)],
) -> Result<Vec<u32>, String> {
    let units = d.plans[q].units.iter();
    let events = units.flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let facts: Vec<&AssertData> = events.flat_map(|e| &e.int_pre).collect();
    let below = |blocks: &[BufferIx], fact: &&AssertData| {
        let AssertData::AllHold { conclusion: a, .. } = fact else {
            return None;
        };
        let ([(-1, w)], [(1, VarData::Param(p))]) = (&a.words[..], &a.linear.terms[..]) else {
            return None;
        };
        let (least, most) = *ranges.get(p.0 as usize)?;
        let one = least == most && a.linear.constant == -1 && blocks.contains(&w.buffer);
        one.then(|| u32::try_from(most).ok()).flatten()
    };
    let store = |(e, c): (usize, &StoreCells)| {
        let of: BTreeSet<u32> = facts.iter().filter_map(|f| below(&c.blocks, f)).collect();
        let [pages] = of.into_iter().collect::<Vec<_>>()[..] else {
            return Err(format!("plan {q}: store {e} has no one number of pages"));
        };
        Ok(pages)
    };
    whole.places.cells.iter().enumerate().map(store).collect()
}

/// The plans of `p` that serve, with the size of their steps.
pub fn serving(p: &ReadPlans) -> Vec<(usize, usize, usize)> {
    let of = |(q, o): (usize, &coral_test_plans::read::ReadPlan)| match &o.role {
        PlanRole::Serving(c) => Some((q, c.requests as usize, c.tokens as usize)),
        _ => None,
    };
    p.plans.iter().enumerate().filter_map(of).collect()
}

/// `plans` with the units of each step merged as far as they join, as the whole step's one unit.
pub fn one_unit(plans: Plans) -> Plans {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    let made = merge(plans, &|_| Merging::WholeStep, &one);
    made.unwrap_or_else(|e| panic!("{e:?}")).plans
}

/// The steps that are asked of a plan with room for `requests` requests and `tokens` rows, for
/// texts of at most `longest` positions, each written over the one before it.
pub fn steps((requests, tokens): (usize, usize), longest: usize) -> Vec<Step> {
    let mut many: Vec<_> = (0..requests - 1)
        .map(|s| (37 * s % 1_000 + s % 3, 1))
        .collect();
    many.push((0, tokens - (requests - 1)));
    let long = tokens.min(257);
    let prefix = tokens.min(300);
    vec![
        Step::of("the first of an empty store", &[(0, 1)]),
        Step::of("most requests and rows", &many),
        Step::of("one row behind a full step", &[(9, 1)]),
        Step::of("the last places of a page", &[(127, 1), (255, 1), (31, 1)]),
        Step::of("the first places of a page", &[(128, 1), (256, 1), (32, 1)]),
        Step::of("near the start", &[(0, 3), (1, 2), (2, 1)]),
        Step::of("all rows of one request", &[(0, tokens)]),
        Step::on_a_kept_prefix(
            "a kept prefix",
            &[(1_024, prefix - prefix / 3), (1_024, prefix / 3)],
        ),
        Step::of("a prompt of 257 rows or of a whole step", &[(0, long)]),
        Step::of("the last row of the longest text", &[(longest - 1, 1)]),
        Step::of("an empty store again", &[(0, 1)]),
    ]
}
