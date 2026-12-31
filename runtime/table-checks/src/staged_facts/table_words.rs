//! **The plans read the block table as the engine writes it** ([`check_table_reads`]): the table is
//! rows of `width` words, and entry `j` of row `s` is word `width * s + j`. Each word of a plan
//! that loads the table has an index of its own, which the plan verifier compares with no table.
//! Here every such word is compared with the engine's width, once when the session opens.
//!
//! A word whose index is one coordinate names no row and has no width to compare: the plans use it
//! to state what holds of every word of the table. No fact finds a page by such a word
//! (`word_fits`). Two things are not compared. One is the ports of a contract: the value proofs tie
//! them to the events' reads and to the facts. The other is the target of a stored value's fact,
//! which says whose value lies there, not where: for a paged value it loads no word that a proof
//! here rests on (`found_by_page` asks that of its element, `named_by_cached_position` of its
//! step).
//!
//! A deployment has a table for each store of pages, and each is compared by itself. **Which**
//! table a cache's pages are found by is checked over all of them (`table_of`).
//!
//! **Only the plans that should write the table do** ([`check_table_writers`]): the updates, and
//! the plan that loads the weights, which may clear it. So between two updates the table does not
//! change, whatever else runs.
use super::apart_kv::{read_kv_ids, may_name_slots};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::names_slots;
#[cfg(verus_keep_ghost)]
use super::apart_kv::{kv_fact, lemma_kv_same, KvIds};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::{
    AffineData, AssertData, CellData, ContractData, DeploymentData, EventData, ViewData, WordData,
};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_plan_verifier::only_upload::check_never_written;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::{lemma_paged_word, paged};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::{found_by_page, lemma_cells_load, page_word, PageKey};
#[cfg(verus_keep_ghost)]
use {coral_plan_verifier::only_upload::never_written, coral_spec::execution::memory::BufferId};
use vstd::prelude::*;

verus! {

/// The block table that the plans are compared with.
pub ghost struct SpecTableShape {
    /// Its buffer on each GPU, by the number that it has in every plan. Empty: the deployment has
    /// no table.
    pub buffers: Seq<BufferIx>,
    /// The rows.
    pub rows: int,
    /// The words of a row.
    pub width: int,
}

/// The same table, as running code has it.
pub struct TableShape {
    /// Its buffer on each GPU.
    pub buffers: Vec<BufferIx>,
    /// The rows.
    pub rows: usize,
    /// The words of a row.
    pub width: usize,
}

impl TableShape {
    /// The table as a specification reads it.
    // verus-lint: allow(no-new-open-spec): the struct's three fields
    pub open spec fn den(self) -> SpecTableShape {
        SpecTableShape { buffers: self.buffers@, rows: self.rows as int, width: self.width as int }
    }
}

/// Why a plan reads the table in another way.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReadFault {
    /// A word of the table is no `i32`, or its index is neither one coordinate nor the table's
    /// width times one and another.
    Width,
    /// The plan's records may have more batched requests than the table has rows.
    Rows,
    /// An `Apart` fact names the cached positions of a write (`names_slots`) and does not have the
    /// cache write's form.
    Unknown,
}

/// The first plan that reads the table in another way.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReadRefused {
    /// The plan.
    pub plan: usize,
    /// How.
    pub why: ReadFault,
}

/// A plan that writes the table and is not one of those that may.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WriteRefused {
    /// The plan.
    pub plan: usize,
    /// The table's buffer that it writes.
    pub buffer: u64,
}

// ---------------------------------------------------------------- Statements
/// Buffer `b` is the table on one of the GPUs.
#[verifier::opaque]
pub open spec fn is_table(t: SpecTableShape, b: BufferIx) -> bool {
    exists|c: int| 0 <= c < t.buffers.len() && #[trigger] t.buffers[c] == b
}

/// Word `w`, if it loads the table, is an `i32` at the index of one coordinate, or at the table's
/// width times one coordinate and another. The first form is harmless at any width: a cache fact
/// and a paged fact find their pages by a word of two terms (`kv_fact`, `page_word`), so a word of
/// one term only bounds what the table's words are.
#[verifier::opaque]
pub open spec fn word_fits(w: WordData, t: SpecTableShape) -> bool {
    let ts = w.index.terms@;
    is_table(t, w.buffer) ==> {
        &&& w.kind is I32 && w.index.constant == 0 && w.index.stride_terms@.len() == 0
        &&& (ts.len() == 1 && ts[0].0 == 1) || (ts.len() == 2 && ts[0].0 == t.width && ts[1].0 == 1)
    }
}

/// Every word of the term fits the table (`word_fits`).
#[verifier::opaque]
pub open spec fn term_fits(a: AffineData, t: SpecTableShape) -> bool {
    forall|i: int| 0 <= i < a.words@.len() ==> word_fits((#[trigger] a.words@[i]).1, t)
}

/// Every word of the terms fits the table.
#[verifier::opaque]
pub open spec fn terms_fit(s: Seq<AffineData>, t: SpecTableShape) -> bool {
    forall|i: int| 0 <= i < s.len() ==> term_fits(#[trigger] s[i], t)
}

/// Every word that the cells' offsets load fits the table.
#[verifier::opaque]
pub open spec fn cells_fit(cs: Seq<CellData>, t: SpecTableShape) -> bool {
    forall|c: int| 0 <= c < cs.len() ==> term_fits((#[trigger] cs[c]).offset, t)
}

/// Every word that the view's guards, cells and write units load fits the table.
// verus-lint: allow(no-new-open-spec): three opaque sentences
pub open spec fn view_fits(v: ViewData, t: SpecTableShape) -> bool {
    terms_fit(v.guards@, t) && cells_fit(v.cells@, t) && cells_fit(v.write_units@, t)
}

/// Every word of the views fits the table.
#[verifier::opaque]
pub open spec fn views_fit(vs: Seq<ViewData>, t: SpecTableShape) -> bool {
    forall|i: int| 0 <= i < vs.len() ==> view_fits(#[trigger] vs[i], t)
}

/// Every word of the fact fits the table; for a stored value's fact, every word of its view, not of
/// its target.
#[verifier::opaque]
pub open spec fn fact_fits(a: AssertData, t: SpecTableShape) -> bool {
    match a {
        AssertData::AllHold { guards, conclusion, .. } => terms_fit(guards@, t) && term_fits(
            conclusion,
            t,
        ),
        AssertData::Distinct { guards, value, .. } => terms_fit(guards@, t) && term_fits(value, t),
        AssertData::Apart { left, right } => {
            &&& terms_fit(left.guards@, t) && term_fits(left.value, t)
            &&& terms_fit(right.guards@, t) && term_fits(right.value, t)
        },
        AssertData::Stores { view, .. } => view_fits(view, t),
    }
}

/// Every word of the facts fits the table.
#[verifier::opaque]
pub open spec fn facts_fit(s: Seq<AssertData>, t: SpecTableShape) -> bool {
    forall|i: int| 0 <= i < s.len() ==> fact_fits(#[trigger] s[i], t)
}

/// The cache facts among `s` that find their pages in the table do so with the table's width, and
/// their batched requests are rows of it, under the parameters' ranges `ps`.
#[verifier::opaque]
pub open spec fn caches_fit(s: Seq<AssertData>, ps: Seq<(i64, i64)>, t: SpecTableShape) -> bool {
    forall|i: int, ids: KvIds|
        #![trigger s[i], kv_fact(ids)]
        0 <= i < s.len() && s[i].den() == kv_fact(ids) ==> cache_fits(ids, ps, t)
}

/// The cache fact of `ids`, if it is over the table, has the table's width, and its batched
/// requests are rows of the table.
// verus-lint: allow(no-new-open-spec): four comparisons of the fact's numbers with the table's
pub open spec fn cache_fits(ids: KvIds, ps: Seq<(i64, i64)>, t: SpecTableShape) -> bool {
    is_table(t, ids.block) ==> ids.width == t.width && ids.kind is I32 && ids.reqs.0 < ps.len()
        && ps[ids.reqs.0 as int].1 <= t.rows
}

/// Every word that a cell of the view loads is one of the table.
#[verifier::opaque]
pub open spec fn cells_on_table(cs: Seq<CellData>, t: SpecTableShape) -> bool {
    forall|c: int, w: int|
        0 <= c < cs.len() && 0 <= w < cs[c].offset.words@.len() ==> is_table(
            t,
            (#[trigger] cs[c].offset.words@[w]).1.buffer,
        )
}

/// Every word by which event `e` reads or writes, or that its facts load, fits the table, and so do
/// its cache facts over the table.
#[verifier::opaque]
pub open spec fn event_fits(e: EventData, ps: Seq<(i64, i64)>, t: SpecTableShape) -> bool {
    &&& views_fit(e.reads@, t) && views_fit(e.writes@, t)
    &&& facts_fit(e.int_pre@, t) && facts_fit(e.int_post@, t)
    &&& caches_fit(e.int_pre@, ps, t)
}

/// Every event of the contract fits the table (`event_fits`).
#[verifier::opaque]
pub open spec fn contract_fits(k: ContractData, ps: Seq<(i64, i64)>, t: SpecTableShape) -> bool {
    forall|j: int| 0 <= j < k.events@.len() ==> event_fits(#[trigger] k.events@[j], ps, t)
}

/// **Plan `q` reads the block table as `t` says**: each word that loads the table, in its events'
/// reads, writes and facts and in its entry and exit facts, is an `i32` at the index of one
/// coordinate, or at the table's width times one coordinate and another; and the batched requests
/// of its cache facts over the table are rows of the table.
#[verifier::opaque]
pub open spec fn plan_reads(d: DeploymentData, q: int, t: SpecTableShape) -> bool {
    let p = d.plans@[q];
    &&& facts_fit(p.entry@, t) && facts_fit(p.exit@, t)
    &&& forall|u: int|
        0 <= u < p.units@.len() ==> contract_fits(
            d.contracts@[(#[trigger] p.units@[u]).contract.0 as int],
            p.frame.params@,
            t,
        )
}

/// **Every plan reads the block table as `t` says.**
#[verifier::opaque]
pub open spec fn table_read(d: DeploymentData, t: SpecTableShape) -> bool {
    forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] plan_reads(d, q, t)
}

/// Plan `q` writes the table on no GPU.
#[verifier::opaque]
pub open spec fn plan_never_writes_table(d: DeploymentData, q: int, t: SpecTableShape) -> bool {
    forall|c: int|
        0 <= c < t.buffers.len() ==> never_written(
            d.den(),
            q as nat,
            BufferId((#[trigger] t.buffers[c]).0 as nat),
        )
}

/// **No plan but those of `writers` writes the table.**
#[verifier::opaque]
pub open spec fn only_writers_write_table(
    d: DeploymentData,
    t: SpecTableShape,
    writers: Seq<usize>,
) -> bool {
    forall|q: int|
        0 <= q < d.plans@.len() && !writers.contains(q as usize)
            ==> #[trigger] plan_never_writes_table(d, q, t)
}

// ---------------------------------------------------------------- What it gives
/// The place `at` = unit, event, position is that of an integer fact before an event of plan `q`.
// verus-lint: allow(no-new-open-spec): three bounds
pub open spec fn fact_at(d: DeploymentData, q: int, at: (int, int, int)) -> bool {
    let p = d.plans@[q];
    let k = d.contracts@[p.units@[at.0].contract.0 as int];
    0 <= at.0 < p.units@.len() && 0 <= at.1 < k.events@.len() && 0 <= at.2
        < k.events@[at.1].int_pre@.len()
}

/// The fact there.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn fact_of(d: DeploymentData, q: int, at: (int, int, int)) -> AssertData {
    d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@[at.1].int_pre@[at.2]
}

/// **A cache fact over the table reads it with the engine's width**: its words are `i32`, a row has
/// the table's width, and its batched requests are rows of the table. So the `PageTables` made of
/// its numbers may take the engine's width and rows.
pub proof fn lemma_cache_reads(
    d: DeploymentData,
    q: int,
    t: SpecTableShape,
    at: (int, int, int),
    ids: KvIds,
)
    requires
        plan_reads(d, q, t),
        fact_at(d, q, at),
        fact_of(d, q, at).den() == kv_fact(ids),
        is_table(t, ids.block),
    ensures
        ids.width == t.width && ids.kind is I32,
        ids.reqs.0 < d.plans@[q].frame.params@.len()
            && d.plans@[q].frame.params@[ids.reqs.0 as int].1 <= t.rows,
{
    let k = d.contracts@[d.plans@[q].units@[at.0].contract.0 as int];
    reveal(plan_reads);
    assert(contract_fits(
        d.contracts@[d.plans@[q].units@[at.0].contract.0 as int],
        d.plans@[q].frame.params@,
        t,
    ));
    reveal(contract_fits);
    assert(event_fits(k.events@[at.1], d.plans@[q].frame.params@, t));
    reveal(event_fits);
    reveal(caches_fit);
}

/// The first page word of a paged fact is that of its key: the word that cell `c` loads first.
pub proof fn lemma_first_word(a: AssertData, k: PageKey) -> (c: int)
    requires
        paged(a),
        found_by_page(a.den(), k),
    ensures
        a is Stores && 0 <= c < a->Stores_view.cells@.len()
            && a->Stores_view.cells@[c].offset.words@.len() > 0,
        a->Stores_view.cells@[c].offset.words@[0].1.buffer == BufferIx(k.table),
        a->Stores_view.cells@[c].offset.words@[0].1.den() == page_word(k),
{
    let v = a->Stores_view;
    let c = lemma_paged_word(a);
    let w = v.cells@[c].offset.words@[0].1;
    assert(w.den() == page_word(k)) by {
        reveal(AssertData::den);
        reveal(ViewData::den);
        assert(a.den()->Stores_view.cells[c] == v.cells@[c].den());
        assert(a.den()->Stores_view.cells[c].offset.words[0].1 == w.den());
        lemma_cells_load(a.den(), k, c, 0);
    }
    assert(w.buffer == BufferIx(k.table));
    c
}

/// **A paged entry or exit fact over the table reads it with the engine's width**, whatever key it
/// finds its cached positions by.
pub proof fn lemma_page_reads(
    d: DeploymentData,
    q: int,
    t: SpecTableShape,
    a: AssertData,
    k: PageKey,
)
    requires
        plan_reads(d, q, t),
        d.plans@[q].entry@.contains(a) || d.plans@[q].exit@.contains(a),
        paged(a),
        found_by_page(a.den(), k),
        is_table(t, BufferIx(k.table)),
    ensures
        k.width == t.width && k.kind is I32,
{
    reveal(plan_reads);
    let s = if d.plans@[q].entry@.contains(a) {
        d.plans@[q].entry@
    } else {
        d.plans@[q].exit@
    };
    let i = choose|i: int| 0 <= i < s.len() && s[i] == a;
    assert(facts_fit(s, t));
    assert(fact_fits(s[i], t)) by {
        reveal(facts_fit);
    }
    let c = lemma_first_word(a, k);
    let v = a->Stores_view;
    let w = v.cells@[c].offset.words@[0].1;
    assert(word_fits(w, t)) by {
        reveal(fact_fits);
        reveal(cells_fit);
        reveal(term_fits);
        assert(term_fits(v.cells@[c].offset, t));
        assert(v.cells@[c].offset.words@[0].1 == w);
    }
    reveal(word_fits);
    let (x, y) = (w.den().index.terms, page_word(k).index.terms);
    assert(x.len() == w.index.terms@.len() && y.len() == 2 && x[0] == y[0]);
    assert(x[0].0 == w.index.terms@[0].0);
}

// ---------------------------------------------------------------- The check
/// `is_table`, decided.
pub(super) fn check_is_table(t: &TableShape, b: BufferIx) -> (r: bool)
    ensures
        r == is_table(t.den(), b),
{
    let mut c: usize = 0;
    while c < t.buffers.len()
        invariant
            c <= t.buffers@.len(),
            forall|x: int| 0 <= x < c ==> #[trigger] t.buffers@[x] != b,
        decreases t.buffers@.len() - c,
    {
        if t.buffers[c].0 == b.0 {
            proof {
                reveal(is_table);
                assert(t.den().buffers[c as int] == b);
            }
            return true;
        }
        c += 1;
    }
    proof {
        reveal(is_table);
    }
    false
}

/// `word_fits`, decided.
fn check_word_fits(w: &WordData, t: &TableShape) -> (r: bool)
    ensures
        r ==> word_fits(*w, t.den()),
{
    proof {
        reveal(word_fits);
    }
    if !check_is_table(t, w.buffer) {
        return true;
    }
    let l = &w.index;
    let wide = l.terms.len() == 2 && l.terms[0].0 as i128 == t.width as i128;
    matches!(w.kind, WordKindData::I32) && l.constant == 0 && l.stride_terms.is_empty() && ((
    l.terms.len() == 1 && l.terms[0].0 == 1) || (l.terms.len() == 2 && wide && l.terms[1].0 == 1))
}

/// `term_fits`, decided.
fn check_term_fits(a: &AffineData, t: &TableShape) -> (r: bool)
    ensures
        r ==> term_fits(*a, t.den()),
{
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            forall|x: int| 0 <= x < i ==> word_fits((#[trigger] a.words@[x]).1, t.den()),
        decreases a.words@.len() - i,
    {
        if !check_word_fits(&a.words[i].1, t) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(term_fits);
    }
    true
}

/// `terms_fit`, decided.
fn check_terms_fit(s: &[AffineData], t: &TableShape) -> (r: bool)
    ensures
        r ==> terms_fit(s@, t.den()),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            forall|x: int| 0 <= x < i ==> term_fits(#[trigger] s@[x], t.den()),
        decreases s@.len() - i,
    {
        if !check_term_fits(&s[i], t) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(terms_fit);
    }
    true
}

/// `cells_fit`, decided.
fn check_cells_fit(cs: &[CellData], t: &TableShape) -> (r: bool)
    ensures
        r ==> cells_fit(cs@, t.den()),
{
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            c <= cs@.len(),
            forall|x: int| 0 <= x < c ==> term_fits((#[trigger] cs@[x]).offset, t.den()),
        decreases cs@.len() - c,
    {
        if !check_term_fits(&cs[c].offset, t) {
            return false;
        }
        c += 1;
    }
    proof {
        reveal(cells_fit);
    }
    true
}

/// `view_fits`, decided.
fn check_view_fits(v: &ViewData, t: &TableShape) -> (r: bool)
    ensures
        r ==> view_fits(*v, t.den()),
{
    check_terms_fit(v.guards.as_slice(), t) && check_cells_fit(v.cells.as_slice(), t)
        && check_cells_fit(v.write_units.as_slice(), t)
}

/// `views_fit`, decided.
fn check_views_fit(vs: &[ViewData], t: &TableShape) -> (r: bool)
    ensures
        r ==> views_fit(vs@, t.den()),
{
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            forall|x: int| 0 <= x < i ==> view_fits(#[trigger] vs@[x], t.den()),
        decreases vs@.len() - i,
    {
        if !check_view_fits(&vs[i], t) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(views_fit);
    }
    true
}

/// `fact_fits`, decided.
fn check_fact_fits(a: &AssertData, t: &TableShape) -> (r: bool)
    ensures
        r ==> fact_fits(*a, t.den()),
{
    proof {
        reveal(fact_fits);
    }
    match a {
        AssertData::AllHold { guards, conclusion, .. } => check_terms_fit(guards.as_slice(), t)
            && check_term_fits(conclusion, t),
        AssertData::Distinct { guards, value, .. } => check_terms_fit(guards.as_slice(), t)
            && check_term_fits(value, t),
        AssertData::Apart { left, right } => check_terms_fit(left.guards.as_slice(), t)
            && check_term_fits(&left.value, t) && check_terms_fit(right.guards.as_slice(), t)
            && check_term_fits(&right.value, t),
        AssertData::Stores { view, .. } => check_view_fits(view, t),
    }
}

/// `facts_fit`, decided.
fn check_facts_fit(s: &[AssertData], t: &TableShape) -> (r: bool)
    ensures
        r ==> facts_fit(s@, t.den()),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            forall|x: int| 0 <= x < i ==> fact_fits(#[trigger] s@[x], t.den()),
        decreases s@.len() - i,
    {
        if !check_fact_fits(&s[i], t) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(facts_fit);
    }
    true
}

/// `cells_on_table`, decided.
pub(super) fn check_cells_on_table(cs: &[CellData], t: &TableShape) -> (r: bool)
    ensures
        r ==> cells_on_table(cs@, t.den()),
{
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            c <= cs@.len(),
            forall|x: int, w: int|
                0 <= x < c && 0 <= w < cs@[x].offset.words@.len() ==> is_table(
                    t.den(),
                    (#[trigger] cs@[x].offset.words@[w]).1.buffer,
                ),
        decreases cs@.len() - c,
    {
        let ws = &cs[c].offset.words;
        let mut w: usize = 0;
        while w < ws.len()
            invariant
                c < cs@.len(),
                *ws == cs@[c as int].offset.words,
                w <= ws@.len(),
                forall|y: int| 0 <= y < w ==> is_table(t.den(), (#[trigger] ws@[y]).1.buffer),
            decreases ws@.len() - w,
        {
            if !check_is_table(t, ws[w].1.buffer) {
                return false;
            }
            w += 1;
        }
        c += 1;
    }
    proof {
        reveal(cells_on_table);
    }
    true
}

/// A fact that names no cached positions of a write is no cache fact.
pub(super) proof fn lemma_no_cache(a: AssertData)
    requires
        !names_slots(a.den()),
    ensures
        forall|ids: KvIds| a.den() != #[trigger] kv_fact(ids),
{
    assert forall|ids: KvIds| a.den() != #[trigger] kv_fact(ids) by {
        lemma_kv_same(ids, ids);
    }
}

/// A cache fact that fits by one set of ids fits by every set that gives the same fact.
proof fn lemma_cache_fits(a: AssertData, x: KvIds, ps: Seq<(i64, i64)>, t: SpecTableShape)
    requires
        a.den() == kv_fact(x) && cache_fits(x, ps, t),
    ensures
        forall|ids: KvIds| a.den() == #[trigger] kv_fact(ids) ==> cache_fits(ids, ps, t),
{
    assert forall|ids: KvIds| a.den() == #[trigger] kv_fact(ids) implies cache_fits(ids, ps, t) by {
        lemma_kv_same(x, ids);
    }
}

/// Checks the fact `a` against the table, if it is a cache fact over it. A fact that names the
/// cached positions of a write in another form is refused, since nothing says by which table it
/// finds them.
fn check_cache_fits(a: &AssertData, ps: &[(i64, i64)], t: &TableShape) -> (r: Result<(), ReadFault>)
    ensures
        r is Ok ==> forall|ids: KvIds|
            a.den() == #[trigger] kv_fact(ids) ==> cache_fits(ids, ps@, t.den()),
{
    let Some(x) = read_kv_ids(a) else {
        if may_name_slots(a) {
            return Err(ReadFault::Unknown);
        }
        proof {
            lemma_no_cache(*a);
        }
        return Ok(());
    };
    if !check_is_table(t, x.block) {
        proof {
            lemma_cache_fits(*a, x, ps@, t.den());
        }
        return Ok(());
    }
    if x.width as i128 != t.width as i128 || !matches!(x.kind, WordKindData::I32) {
        return Err(ReadFault::Width);
    }
    if x.reqs.0 >= ps.len() as u64 || ps[x.reqs.0 as usize].1 as i128 > t.rows as i128 {
        return Err(ReadFault::Rows);
    }
    proof {
        lemma_cache_fits(*a, x, ps@, t.den());
    }
    Ok(())
}

/// `event_fits`, decided.
fn check_event_fits(e: &EventData, ps: &[(i64, i64)], t: &TableShape) -> (r: Result<(), ReadFault>)
    ensures
        r is Ok ==> event_fits(*e, ps@, t.den()),
{
    if !check_views_fit(e.reads.as_slice(), t) || !check_views_fit(e.writes.as_slice(), t) {
        return Err(ReadFault::Width);
    }
    let pre = e.int_pre.as_slice();
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
            forall|x: int, ids: KvIds|
                #![trigger pre@[x], kv_fact(ids)]
                0 <= x < i && pre@[x].den() == kv_fact(ids) ==> cache_fits(ids, ps@, t.den()),
        decreases pre@.len() - i,
    {
        check_cache_fits(&pre[i], ps, t)?;
        i += 1;
    }
    if !check_facts_fit(pre, t) || !check_facts_fit(e.int_post.as_slice(), t) {
        return Err(ReadFault::Width);
    }
    proof {
        reveal(caches_fit);
        reveal(event_fits);
    }
    Ok(())
}

/// `contract_fits`, decided.
fn check_contract_fits(k: &ContractData, ps: &[(i64, i64)], t: &TableShape) -> (r: Result<
    (),
    ReadFault,
>)
    ensures
        r is Ok ==> contract_fits(*k, ps@, t.den()),
{
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            j <= k.events@.len(),
            forall|x: int| 0 <= x < j ==> event_fits(#[trigger] k.events@[x], ps@, t.den()),
        decreases k.events@.len() - j,
    {
        check_event_fits(&k.events[j], ps, t)?;
        j += 1;
    }
    proof {
        reveal(contract_fits);
    }
    Ok(())
}

/// `plan_reads`, decided.
fn check_plan_reads_table(d: &DeploymentData, q: usize, t: &TableShape) -> (r: Result<
    (),
    ReadFault,
>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> plan_reads(*d, q as int, t.den()),
{
    let p = &d.plans[q];
    if !check_facts_fit(p.entry.as_slice(), t) || !check_facts_fit(p.exit.as_slice(), t) {
        return Err(ReadFault::Width);
    }
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            u <= p.units@.len(),
            forall|x: int|
                0 <= x < u ==> contract_fits(
                    d.contracts@[(#[trigger] p.units@[x]).contract.0 as int],
                    p.frame.params@,
                    t.den(),
                ),
        decreases p.units@.len() - u,
    {
        proof {
            coral_plan_ir::bounds::lemma_bounds_unit(*d, q as int, u as int);
        }
        let c = p.units[u].contract.0;
        let nk = d.contracts.len();
        assert(c < nk as u64);
        check_contract_fits(&d.contracts[c as usize], p.frame.params.as_slice(), t)?;
        u += 1;
    }
    proof {
        reveal(plan_reads);
    }
    Ok(())
}

/// **Compares every plan with the engine's block table `t`** (`table_read`), before any memory is
/// asked for. The first plan that loads it in another way is refused by name. That each cache finds
/// its pages in a table at all, and in its own store's, is checked over all tables by
/// `check_caches_on` and `check_stores_on`: a deployment without a table has no plan with a cache
/// fact or a paged fact.
pub fn check_table_reads(d: &DeploymentData, t: &TableShape) -> (r: Result<(), ReadRefused>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> table_read(*d, t.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d),
            q <= d.plans@.len(),
            forall|p: int| 0 <= p < q ==> #[trigger] plan_reads(*d, p, t.den()),
        decreases d.plans@.len() - q,
    {
        if let Err(why) = check_plan_reads_table(d, q, t) {
            return Err(ReadRefused { plan: q, why });
        }
        q += 1;
    }
    proof {
        reveal(table_read);
    }
    Ok(())
}

/// `plan_never_writes_table`, decided. A refusal gives the first of the table's buffers that an
/// event of the plan writes, or that has no place in the plan.
fn check_plan_never_writes(
    d: &DeploymentData,
    q: usize,
    t: &TableShape,
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<(), WriteRefused>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        plans_listed(*d, events@),
    ensures
        r is Ok ==> plan_never_writes_table(*d, q as int, t.den()),
{
    let mut c: usize = 0;
    while c < t.buffers.len()
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len(),
            c <= t.buffers@.len(),
            plans_listed(*d, events@),
            forall|x: int|
                0 <= x < c ==> never_written(
                    d.den(),
                    q as nat,
                    BufferId((#[trigger] t.buffers@[x]).0 as nat),
                ),
        decreases t.buffers@.len() - c,
    {
        let b = t.buffers[c].0;
        if b > usize::MAX as u64 {
            return Err(WriteRefused { plan: q, buffer: b });
        }
        assert(b as usize as nat == b as nat);
        if !check_never_written(d, events, q, b as usize, steps) {
            return Err(WriteRefused { plan: q, buffer: b });
        }
        c += 1;
    }
    proof {
        reveal(plan_never_writes_table);
    }
    Ok(())
}

/// `q` is one of `writers`.
fn may_write(writers: &[usize], q: usize) -> (r: bool)
    ensures
        r ==> writers@.contains(q),
{
    let mut i: usize = 0;
    while i < writers.len()
        invariant
            i <= writers@.len(),
        decreases writers@.len() - i,
    {
        if writers[i] == q {
            assert(writers@[i as int] == q);
            return true;
        }
        i += 1;
    }
    false
}

/// **Checks that no plan outside `writers` writes the table `t`** (`only_writers_write_table`). The
/// first that does is refused by name. `events`: what each event of each plan touches.
pub fn check_table_writers(
    d: &DeploymentData,
    t: &TableShape,
    writers: &[usize],
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<(), WriteRefused>)
    requires
        input_bounds_ok(*d),
        plans_listed(*d, events@),
    ensures
        r is Ok ==> only_writers_write_table(*d, t.den(), writers@),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d),
            q <= d.plans@.len(),
            plans_listed(*d, events@),
            forall|p: int|
                0 <= p < q && !writers@.contains(p as usize) ==> #[trigger] plan_never_writes_table(
                    *d,
                    p,
                    t.den(),
                ),
        decreases d.plans@.len() - q,
    {
        if !may_write(writers, q) {
            check_plan_never_writes(d, q, t, events, steps)?;
        }
        q += 1;
    }
    proof {
        reveal(only_writers_write_table);
    }
    Ok(())
}

} // verus!
