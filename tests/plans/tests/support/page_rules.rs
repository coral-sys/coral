//! **Which rule of the engine settles each fact on a table of pages** ([`rules`]). The host sends
//! such a table by itself, so no step's block decides a fact that reads one, and to try its points
//! would be a billion and more. Each has to be true by a rule that a start applies once, to the
//! plans as they are. This asks a start's own functions which one it is, fact by fact, and a fact
//! without one is named. Test code.
use crate::written;
use coral_plan_analysis::int_pass::int_fact_eq;
use coral_plan_ir::data::{AffineData, AssertData, DeploymentData, FamilyData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::plugin::codec::CodecList;
use coral_planner_lm::plan::PlanRole;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_table_checks::staged_facts::apart_kv::slot_fact::slot_fact_matches;
use coral_runtime_table_checks::staged_facts::apart_kv::{kv_fact_data, KvIds};
use coral_runtime_table_checks::staged_facts::record_check::StoreCells;
use coral_runtime_table_checks::staged_facts::record_uploads::FactFrom;
use coral_test_plans::read::{ReadPlan, ReadPlans};

/// What settles a fact.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Rule {
    /// No row that the step writes is one that a request still reads. The opening of a plan knows
    /// the fact by its form, `kv_fact` (`fact_from`, `record_uploads.rs`), and
    /// `lemma_kv_fact_cells` proves it of each step from the cells that its record is checked with.
    /// That no new row stands on an older one is `lemma_rows_apart` of the session
    /// (`records_upload.rs`).
    WritesApart,
    /// The place of a new row is at least, or at most, that of its position on its request's page.
    /// The opening knows it as a `slot_fact`; `lemma_slot_fact_in` proves it from the places that
    /// the writer wrote.
    PlaceOfRow {
        /// At most.
        most: bool,
    },
    /// A page's number is one of the store's. `check_update` (`carried/table_facts.rs`), called by
    /// `open_table`, accepts it of each plan that writes the table, once for every page of the
    /// store; `check_load_ints` of the zeros that the load leaves; and every other plan leaves it
    /// as it found it (`check_entries_carried`, `int_carry.rs`).
    PageOfStore,
}

/// Why no rule takes a fact on a table of pages. An upload that states one of a form that the
/// opening does not know is refused there by name (`PlanPlacesFault::UploadFact`), so no step ever
/// tries it: [`rules`] gives that refusal.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Unsettled {
    /// An upload states it as one that its own bytes decide.
    OfTheBlock,
    /// A start has it from nobody.
    StatedByNone,
    /// The plan has it at its start, and this one, which writes the table, does not state it.
    NotKeptBy(usize),
}

/// The words of `a`, those of its guards too.
fn words(a: &AssertData) -> Vec<BufferIx> {
    fn of<'a>(guards: &'a [AffineData], x: &'a AffineData) -> impl Iterator<Item = BufferIx> + 'a {
        let all = guards.iter().chain([x]).flat_map(|a| &a.words);
        all.map(|(_, w)| w.buffer)
    }
    let side = |f: &FamilyData| of(&f.guards, &f.value).collect::<Vec<_>>();
    match a {
        AssertData::AllHold {
            guards, conclusion, ..
        } => of(guards, conclusion).collect(),
        AssertData::Distinct { guards, value, .. } => of(guards, value).collect(),
        AssertData::Apart { left, right } => [side(left), side(right)].concat(),
        AssertData::Stores { .. } => vec![],
    }
}

/// The form by which the engine knows `f`, a fact of the cache write with the ids `ids`.
fn form(f: &AssertData, ids: &KvIds) -> Option<Rule> {
    if int_fact_eq(f, &kv_fact_data(ids)) {
        return Some(Rule::WritesApart);
    }
    let most = [false, true]
        .into_iter()
        .find(|most| slot_fact_matches(f, ids, *most));
    most.map(|most| Rule::PlaceOfRow { most })
}

/// A fact that a launch asks of a table of pages: the store, and what settles it.
pub type Settled = (usize, AssertData, Result<Rule, Unsettled>);

/// Every fact that the launches of serving plan `q` ask of a table of pages, each once. `p` is the
/// deployment as a start builds it, with the plans that write its tables; `L` and `C` are the
/// library and the codecs that the server opens a session with.
///
/// # Errors
/// What refuses the plan before its facts are asked.
pub fn rules<L: SessionLibrary, C: CodecList>(
    p: &ReadPlans,
    q: usize,
) -> Result<Vec<Settled>, String> {
    let d = &p.deployment;
    let whole = written::opened_whole::<L, C>(d, q)?;
    let mut all: Vec<Settled> = vec![];
    for u in &d.plans[q].units {
        for event in &d.contracts[u.contract.0 as usize].events {
            for fact in &event.int_pre {
                let reads = words(fact);
                let store = |c: &StoreCells| reads.iter().any(|b| c.blocks.contains(b));
                let Some(e) = whole.places.cells.iter().position(store) else {
                    continue;
                };
                if !all.iter().any(|(_, known, _)| int_fact_eq(known, fact)) {
                    all.push((e, fact.clone(), settles(p, d, q, &whole, (e, fact))));
                }
            }
        }
    }
    Ok(all)
}

/// The name of the table of pages in plan `q` whose buffers `c` has. The places of a plan have its
/// stores in another order than the builder's list.
fn table_of(p: &ReadPlans, q: usize, c: &StoreCells) -> Option<String> {
    let of = |home: &str| {
        let name = |t: &String| format!("Shared({t:?})") == home;
        p.built.stores.iter().map(|s| s.table.clone()).find(name)
    };
    let homes = p.plans[q].homes.iter();
    let own = homes.filter(|h| c.blocks.contains(&h.2));
    own.map(|h| format!("{:?}", h.1)).find_map(|home| of(&home))
}

/// The plans that write the table of pages `table`.
pub fn writers_of(p: &ReadPlans, table: &str) -> Vec<usize> {
    let of = |(_, o): &(usize, &ReadPlan)| matches!(&o.role, PlanRole::Update { table: t, .. } if t == table);
    p.plans
        .iter()
        .enumerate()
        .filter(of)
        .map(|(q, _)| q)
        .collect()
}

/// The names of the tables of pages of plan `q`, by the places of its stores.
///
/// # Errors
/// What refuses the plan, or a store without a table that the builder names.
pub fn tables<L: SessionLibrary, C: CodecList>(
    p: &ReadPlans,
    q: usize,
) -> Result<Vec<String>, String> {
    let whole = written::opened_whole::<L, C>(&p.deployment, q)?;
    let of = |c: &StoreCells| table_of(p, q, c).ok_or("a table without a name".to_string());
    whole.places.cells.iter().map(of).collect()
}

/// What settles `fact`, which reads the table of store `e`.
fn settles(
    p: &ReadPlans,
    d: &DeploymentData,
    q: usize,
    whole: &written::Whole,
    (e, fact): (usize, &AssertData),
) -> Result<Rule, Unsettled> {
    // The uploads of a step state the facts of their part of the block, and what the cache writes
    // ask of the table with them.
    for u in &whole.list {
        let stated = &d.contracts[u.contract].events[0].int_post;
        if let Some(i) = stated.iter().position(|f| int_fact_eq(f, fact)) {
            return match &u.from[i] {
                FactFrom::Table(ids) => form(fact, ids).ok_or(Unsettled::OfTheBlock),
                FactFrom::Block | FactFrom::Copy => Err(Unsettled::OfTheBlock),
            };
        }
    }
    if !d.plans[q].entry.iter().any(|f| int_fact_eq(f, fact)) {
        return Err(Unsettled::StatedByNone);
    }
    let writers = table_of(p, q, &whole.places.cells[e]).map(|t| writers_of(p, &t));
    let writers = writers.unwrap_or_default();
    let mut keeps = Ok(Rule::PageOfStore);
    for w in writers.iter().copied() {
        let units = d.plans[w].units.iter();
        let events = units.flat_map(|u| &d.contracts[u.contract.0 as usize].events);
        let states = |f: &AssertData| int_fact_eq(f, fact);
        if !events.flat_map(|x| &x.int_post).any(states) {
            keeps = Err(Unsettled::NotKeptBy(w));
        }
    }
    if writers.is_empty() {
        return Err(Unsettled::StatedByNone);
    }
    keeps
}

/// Changes each fact that is `fact` by `change`: everywhere, or only where one of the plans
/// `writers` states it behind its events. Says how many there were.
pub fn change(
    d: &mut DeploymentData,
    fact: &AssertData,
    writers: Option<&[usize]>,
    change: &dyn Fn(&mut AssertData),
) -> usize {
    let of = |q: &usize| d.plans[*q].units.iter().map(|u| u.contract.0 as usize);
    let some: Option<Vec<usize>> = writers.map(|qs| qs.iter().flat_map(of).collect());
    let mut changed = 0;
    let mut one = |f: &mut AssertData| {
        if int_fact_eq(f, fact) {
            change(f);
            changed += 1;
        }
    };
    for (k, contract) in d.contracts.iter_mut().enumerate() {
        if some.as_ref().is_some_and(|some| !some.contains(&k)) {
            continue;
        }
        for e in &mut contract.events {
            e.int_pre
                .iter_mut()
                .chain(&mut e.int_post)
                .for_each(&mut one);
        }
    }
    if some.is_none() {
        let entries = d.plans.iter_mut().flat_map(|p| &mut p.entry);
        entries.for_each(&mut one);
    }
    changed
}
