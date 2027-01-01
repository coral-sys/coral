//! **The kind of a value in a unit of its own** (`unit_kind`): what the plans say of a recurrent
//! state, by its facts and by where their kernels write. From the comparisons of `unit_kept`
//! follows the sentence that the session's proof reads (`lemma_unit_kept`:
//! `kept_cells::kept_in_cells`).
//!
//! A plan's events that store into the store do it at the units that the batched request's words
//! name (`UnitWrites`), in tables that one event of the plan uploads, and stand after that event:
//! before it the tables hold the words of the record before. A plan has one such word and one exit
//! fact for each state that a batched request leaves: one, or one after each of its steps.
//!
//! A plan that copies a state back has no such tables. It says the unit by its record's numbers,
//! and its part of the kind is `restored_unit`'s (`UnitFacts::restores`).
use crate::restored_unit::RestoreBy;
#[cfg(verus_keep_ghost)]
use crate::restored_unit::{restores_unit, by_number, lemma_kept_with_restores, with_restores};
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::*;
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::{lemma_unit_restored, unit_restored};
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, same_buffers};
use crate::kept_unit::UnitFact;
#[cfg(verus_keep_ghost)]
use crate::kept_unit::*;
use crate::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::cached_position_bytes;
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_one_cell_point;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Where a plan's events store
/// A word that names a unit of a batched request, and for which batched requests it does.
pub ghost struct RowUnit {
    /// The word.
    pub unit: Word,
    /// The word names a unit for each batched request at which these hold. For any other it assigns
    /// no unit, whatever the word is.
    pub guards: Seq<Affine>,
}

/// How a plan assigns its kernels the units that they write.
pub ghost struct UnitWrites {
    /// The words that each name a unit of a batched request.
    pub units: Seq<RowUnit>,
    /// The parameter that counts the batched requests.
    pub reqs: ParamId,
    /// The unit and the event of the plan that upload the word's table.
    pub by: (int, int),
}

/// Word `x.1` assigns unit `v` to batched request `x.0`, to write it.
// verus-lint: allow(no-new-open-spec): one word, which the session computes with
pub open spec fn writes_unit(w: UnitWrites, m: Mem, args: Args, x: (int, int), v: int) -> bool {
    args.ints.contains_key(w.reqs) && 0 <= x.0 < args.ints[w.reqs] && 0 <= x.1 < w.units.len()
        && guards_hold(m, args, row_at(x.0), w.units[x.1].guards) && word_value(
        m,
        args,
        row_at(x.0),
        w.units[x.1].unit,
    ) == Some(v)
}

/// The units assigned to the batched requests, to write them.
#[verifier::opaque]
pub open spec fn written_units(w: Option<UnitWrites>) -> CellList {
    |m: Mem, args: Args|
        ISet::new(
            |v: int|
                w matches Some(z) && exists|x: (int, int)| #[trigger] writes_unit(z, m, args, x, v),
        )
}

/// **The units that the words of fact `f` name**, one for each batched request, whether its row
/// counts or not: what a kernel may read by a live request's word.
#[verifier::opaque]
pub open spec fn named_units(f: UnitFact) -> CellList {
    |m: Mem, args: Args|
        ISet::new(
            |u: int|
                args.ints.contains_key(f.reqs) && exists|r: int|
                    0 <= r < args.ints[f.reqs] && #[trigger] word_value(m, args, row_at(r), f.unit)
                        == Some(u),
        )
}

/// A run of event `e` of plan `q` stores byte `y` into unit `v`, which lies in the buffer.
#[verifier::opaque]
pub open spec fn stores_in(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    c: PagedCacheLayout,
    at: (Mem, Args),
    v: int,
    y: Addr,
) -> bool {
    let (m, args) = at;
    &&& args_ok(d, q, args) && ints_hold(e.int_pre, m, args) && 0 <= v
    &&& cached_position_bytes(args, c, v).subset_of(
        buffer_bytes(args, d.plans[q as int].frame, c.layout.pool),
    ) && cached_position_bytes(args, c, v).contains(y)
    &&& views_write_bytes(m, args, e.writes).contains(y)
}

/// The event stores into no unit.
#[verifier::opaque]
pub open spec fn event_misses(d: Deployment, q: nat, e: AtomicEvent, c: PagedCacheLayout) -> bool {
    forall|at: (Mem, Args), v: int, y: Addr| !#[trigger] stores_in(d, q, e, c, at, v, y)
}

/// It stores into the units assigned to the batched requests, and no other.
#[verifier::opaque]
pub open spec fn event_by_unit(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    c: PagedCacheLayout,
    w: UnitWrites,
) -> bool {
    forall|at: (Mem, Args), v: int, y: Addr| #[trigger]
        stores_in(d, q, e, c, at, v, y) ==> exists|x: (int, int)| #[trigger]
            writes_unit(w, at.0, at.1, x, v)
}

/// Event `o` (its unit and its place there) comes after the upload.
// verus-lint: allow(no-new-open-spec): one order of two pairs
pub open spec fn after_upload(by: (int, int), o: (int, int)) -> bool {
    by.0 < o.0 || by.0 == o.0 && by.1 < o.1
}

/// **Each event of plan `p` stores into no unit, or comes after the upload and stores into the
/// units assigned to the batched requests.** `None`: the plan's events store into none at all.
#[verifier::opaque]
pub open spec fn plan_by_unit(
    d: Deployment,
    p: int,
    c: PagedCacheLayout,
    w: Option<UnitWrites>,
) -> bool {
    forall|u: int, j: int|
        0 <= u < d.plans[p].units.len() && 0 <= j < contract_of(d, p as nat, u).events.len() ==> {
            let e = #[trigger] contract_of(d, p as nat, u).events[j];
            event_misses(d, p as nat, e, c) || (w matches Some(x) && after_upload(x.by, (u, j))
                && event_by_unit(d, p as nat, e, c, x))
        }
}

// ---------------------------------------------------------------- One write view
/// The write view as a fact would say it, by the rows' word `j`, so that one form serves both.
// verus-lint: allow(no-new-open-spec): the view with its written cells in the place of the read ones
pub open spec fn as_fact(v: View, c: PagedCacheLayout, w: UnitWrites, j: int) -> UnitFact {
    UnitFact {
        a: MemAssert::Stores { view: View { cells: v.write_units, ..v }, target: arbitrary() },
        c,
        unit: w.units[j].unit,
        reqs: w.reqs,
    }
}

/// Each of `gs` is a guard of the view, and is read off the batched request.
#[verifier::opaque]
pub open spec fn has_guards(v: View, gs: Seq<Affine>) -> bool {
    forall|k: int| 0 <= k < gs.len() ==> row_affine(#[trigger] gs[k]) && v.guards.contains(gs[k])
}

/// The view writes elements of the units that word `j` of its batched requests names, for the rows
/// of which it names one.
// verus-lint: allow(no-new-open-spec): four predicates that stay opaque
pub open spec fn writes_by_word(v: View, c: PagedCacheLayout, w: UnitWrites, j: int) -> bool {
    0 <= j < w.units.len() && has_guards(v, w.units[j].guards) && unit_box(as_fact(v, c, w, j))
        && unit_cell(as_fact(v, c, w, j)) && unit_fits(as_fact(v, c, w, j))
}

/// The view writes elements of the units that one of its batched requests' words names.
#[verifier::opaque]
pub open spec fn writes_by_unit(v: View, c: PagedCacheLayout, w: UnitWrites) -> bool {
    exists|j: int| #[trigger] writes_by_word(v, c, w, j)
}

/// At a point where the view's guards hold, so do those of its batched request.
proof fn lemma_guards_of_row(m: Mem, args: Args, pt: Point, v: View, gs: Seq<Affine>)
    requires
        has_guards(v, gs) && guards_hold(m, args, pt, v.guards) && 0 < pt.len(),
    ensures
        guards_hold(m, args, row_at(pt[0]), gs),
{
    reveal(has_guards);
    assert forall|k: int|
        #![trigger eval_affine(m, args, row_at(pt[0]), gs[k])]
        0 <= k < gs.len() implies match eval_affine(m, args, row_at(pt[0]), gs[k]) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(row_affine(gs[k]) && v.guards.contains(gs[k]));
        let i = choose|i: int| 0 <= i < v.guards.len() && v.guards[i] == gs[k];
        lemma_row_affine(gs[k], m, args, pt);
        assert(eval_affine(m, args, pt, v.guards[i]) is Some);
    }
}

/// A byte that the view stores into unit `v` is stored for a batched request to which `v` is
/// assigned.
proof fn lemma_view_unit(
    at: (Mem, Args),
    vw: View,
    c: PagedCacheLayout,
    w: UnitWrites,
    v: int,
    y: Addr,
)
    requires
        writes_by_unit(vw, c, w),
        view_write_bytes(at.0, at.1, vw).contains(y) && cached_position_bytes(at.1, c, v).contains(
            y,
        ),
    ensures
        exists|x: (int, int)| #[trigger] writes_unit(w, at.0, at.1, x, v),
{
    reveal(writes_by_unit);
    let j = choose|j: int| #[trigger] writes_by_word(vw, c, w, j);
    let ((m, args), f, cell) = (at, as_fact(vw, c, w, j), vw.write_units[0]);
    assert(vw.write_units =~= seq![cell] && cell.buffer == c.layout.pool && cell.dtype
        == c.layout.cell_type && 0 < c.layout.elements_per_row && cells_apart(c)) by {
        reveal(unit_cell);
    }
    let pt = lemma_one_cell_point(m, args, vw, cell, y);
    lemma_box_row(f, args, pt);
    lemma_unit_offset(f, m, args, pt);
    let u = word_value(m, args, row_at(pt[0]), w.units[j].unit)->Some_0;
    let o = y.offset - args.base[c.layout.pool].offset;
    assert(cell_start(c, u) <= o < cell_start(c, u) + c.layout.elements_per_row
        * c.layout.cell_type.width) by {
        reveal(unit_fits);
    }
    lemma_one_cell(c, u, v, o);
    lemma_guards_of_row(m, args, pt, vw, w.units[j].guards);
    assert(writes_unit(w, m, args, (pt[0], j), v));
}

/// Write view `j` of the event stores into no unit.
#[verifier::opaque]
pub open spec fn view_misses(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    j: int,
    c: PagedCacheLayout,
) -> bool {
    forall|at: (Mem, Args), v: int, y: Addr| #[trigger]
        stores_in(d, q, e, c, at, v, y) ==> !view_write_bytes(at.0, at.1, e.writes[j]).contains(y)
}

/// **An event whose write views each have the form, or store into no unit, stores into the units
/// assigned to its batched requests.** A state's kernel writes its output in the same event.
pub proof fn lemma_event_by_unit(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    c: PagedCacheLayout,
    w: UnitWrites,
)
    requires
        forall|j: int|
            0 <= j < e.writes.len() ==> writes_by_unit(#[trigger] e.writes[j], c, w) || view_misses(
                d,
                q,
                e,
                j,
                c,
            ),
    ensures
        event_by_unit(d, q, e, c, w),
{
    assert forall|at: (Mem, Args), v: int, y: Addr| #[trigger]
        stores_in(d, q, e, c, at, v, y) implies exists|x: (int, int)| #[trigger]
        writes_unit(w, at.0, at.1, x, v) by {
        reveal(stores_in);
        let j = choose|j: int|
            0 <= j < e.writes.len() && #[trigger] view_write_bytes(
                at.0,
                at.1,
                e.writes[j],
            ).contains(y);
        assert(!view_misses(d, q, e, j, c)) by {
            reveal(view_misses);
        }
        lemma_view_unit(at, e.writes[j], c, w, v, y);
    }
    reveal(event_by_unit);
}

// ---------------------------------------------------------------- The kind
/// The facts about one kept value, and where the plans' kernels write it.
pub ghost struct UnitFacts {
    /// The entry fact that reads it.
    pub entry: UnitFact,
    /// Each plan's exit facts about it, by plan: none, one, or one for each step of a batched
    /// request.
    pub exits: spec_fn(int) -> Seq<UnitFact>,
    /// How each plan assigns its kernels the units that they write, by plan; `None`: it writes no
    /// unit.
    pub writes: Seq<Option<UnitWrites>>,
    /// By which numbers of its record each plan restores the value, by plan; `None`: it restores
    /// none, and `exits` and `writes` have what it leaves.
    pub restores: RestoreBy,
}

/// Where a record can end whose plan has the exit facts `es`: the words of each are there.
/// Anywhere, where it has none.
#[verifier::opaque]
pub open spec fn exit_words_are_there(es: Seq<UnitFact>, m: Mem, args: Args) -> bool {
    forall|j: int| 0 <= j < es.len() ==> #[trigger] fact_there(es[j], m, args)
}

/// The words of one of them are.
// verus-lint: allow(no-new-open-spec): the fact's place, by a name to find it with
pub open spec fn fact_there(f: UnitFact, m: Mem, args: Args) -> bool {
    unit_place(f)(m, args)
}

/// One of the exit facts speaks of pair `v`.
#[verifier::opaque]
pub open spec fn left_listed(es: Seq<UnitFact>, m: Mem, args: Args, v: (int, ItemKey)) -> bool {
    exists|j: int| 0 <= j < es.len() && #[trigger] unit_listed(es[j], m, args, v)
}

/// The place by its facts.
// verus-lint: allow(no-new-open-spec): one predicate that stays opaque
pub open spec fn unit_end(es: Seq<UnitFact>) -> RecordPlace {
    |m: Mem, args: Args| exit_words_are_there(es, m, args)
}

/// **What the exit facts speak of together**: nothing, where the plan has none.
// verus-lint: allow(no-new-open-spec): one predicate that stays opaque
pub open spec fn unit_left(es: Seq<UnitFact>) -> PairList {
    |m: Mem, args: Args| ISet::new(|v: (int, ItemKey)| left_listed(es, m, args, v))
}

/// **What the plans say of a value in a unit of its own**, by their tables or by their record's
/// numbers.
// verus-lint: allow(no-new-open-spec): the kind of the plans that serve, with the others' own parts
pub open spec fn unit_kind(f: UnitFacts) -> KeptKind {
    with_restores(served_unit(f), f.restores)
}

/// The kind by the plans that serve.
// verus-lint: allow(no-new-open-spec): the kind's parts, which the session shows one by one
pub open spec fn served_unit(f: UnitFacts) -> KeptKind {
    KeptKind {
        cells: f.entry.c,
        starts: unit_place(f.entry),
        reads: unit_list(f.entry),
        ends: |p: int| unit_end((f.exits)(p)),
        leaves: |p: int| unit_left((f.exits)(p)),
        stores: |p: int| written_units(f.writes[p]),
        named: |p: int| named_units(f.entry),
    }
}

/// `g` has the form of a fact about the value that `a` reads from the units `c`, and is among the
/// first `n` exit facts of plan `p`.
#[verifier::opaque]
pub open spec fn exit_among(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    g: UnitFact,
    n: int,
) -> bool {
    unit_form(g) && g.c == c && same_unit_value(a.den(), g.a) && exists|y: int|
        y < n && #[trigger] about(d, p, y, a, c) && d.plans@[p].exit@[y].den() == g.a
}

/// Exit fact `y` of plan `p` is one of `es`.
#[verifier::opaque]
pub open spec fn exit_listed(d: DeploymentData, p: int, es: Seq<UnitFact>, y: int) -> bool {
    exists|j: int| 0 <= j < es.len() && (#[trigger] es[j]).a == d.plans@[p].exit@[y].den()
}

/// **`es` are those of the first `n` exit facts of plan `p` that are about the value which `a`
/// reads from the units `c`**: each of `es` is one of them, and each of them is listed.
#[verifier::opaque]
pub open spec fn unit_exits_are(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    es: Seq<UnitFact>,
    n: int,
) -> bool {
    &&& forall|j: int| 0 <= j < es.len() ==> exit_among(d, p, a, c, #[trigger] es[j], n)
    &&& forall|y: int| y < n && #[trigger] about(d, p, y, a, c) ==> exit_listed(d, p, es, y)
}

/// Before the first of them there is none.
pub proof fn lemma_exits_start(d: DeploymentData, p: int, a: AssertData, c: PagedCacheLayout)
    ensures
        unit_exits_are(d, p, a, c, Seq::empty(), 0),
{
    reveal(unit_exits_are);
}

/// One exit fact further that is not about the value.
pub proof fn lemma_exits_skip(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    es: Seq<UnitFact>,
    n: int,
)
    requires
        unit_exits_are(d, p, a, c, es, n) && !about(d, p, n, a, c),
    ensures
        unit_exits_are(d, p, a, c, es, n + 1),
{
    reveal(unit_exits_are);
    reveal(exit_among);
    assert forall|j: int| 0 <= j < es.len() implies exit_among(
        d,
        p,
        a,
        c,
        #[trigger] es[j],
        n + 1,
    ) by {
        assert(exit_among(d, p, a, c, es[j], n));
    }
}

/// One further that is.
pub proof fn lemma_exits_push(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    es: Seq<UnitFact>,
    g: UnitFact,
    n: int,
)
    requires
        unit_exits_are(d, p, a, c, es, n) && about(d, p, n, a, c) && d.plans@[p].exit@[n].den()
            == g.a,
        unit_form(g) && g.c == c && same_unit_value(a.den(), g.a),
    ensures
        unit_exits_are(d, p, a, c, es.push(g), n + 1),
{
    let fs = es.push(g);
    reveal(unit_exits_are);
    reveal(exit_among);
    reveal(exit_listed);
    assert forall|j: int| 0 <= j < fs.len() implies exit_among(
        d,
        p,
        a,
        c,
        #[trigger] fs[j],
        n + 1,
    ) by {
        if j < es.len() {
            assert(fs[j] == es[j] && exit_among(d, p, a, c, es[j], n));
        }
    }
    assert forall|y: int| y < n + 1 && #[trigger] about(d, p, y, a, c) implies exit_listed(
        d,
        p,
        fs,
        y,
    ) by {
        if y < n {
            assert(exit_listed(d, p, es, y));
            let j = choose|j: int|
                0 <= j < es.len() && (#[trigger] es[j]).a == d.plans@[p].exit@[y].den();
            assert(fs[j] == es[j]);
        } else {
            assert(fs[es.len() as int] == g);
        }
    }
}

/// **Plan `p` keeps the value that entry fact `a` of plan `q` reads**: it has the buffer; it writes
/// nothing there, or its exit facts say what it leaves; and its events store at the units that the
/// batched requests' words name.
#[verifier::opaque]
pub open spec fn plan_keeps_unit(
    d: DeploymentData,
    q: int,
    a: AssertData,
    f: UnitFacts,
    p: int,
) -> bool {
    &&& same_buffers(d, q, p, a) && unit_exits_are(
        d,
        p,
        a,
        f.entry.c,
        (f.exits)(p),
        d.plans@[p].exit@.len() as int,
    )
    &&& (f.exits)(p).len() == 0 ==> leaves(d, p, a)
    &&& plan_by_unit(d.den(), p, f.entry.c, f.writes[p])
}

/// **Plan `p`'s part**: it keeps the value by its tables, or, exactly where it says a unit of the
/// buffer by a number, restores it by its record's numbers and says nothing of it by a table.
#[verifier::opaque]
pub open spec fn unit_part(d: DeploymentData, q: int, a: AssertData, f: UnitFacts, p: int) -> bool {
    match (f.restores)(p) {
        Some(k) => unit_restored(d, q, a, f.entry.c, p, k) && (f.exits)(p).len() == 0
            && f.writes[p] is None && by_number(d, p, f.entry.c.layout.pool.0),
        None => plan_keeps_unit(d, q, a, f, p) && !by_number(d, p, f.entry.c.layout.pool.0),
    }
}

/// **The value that entry fact `a` of plan `q` reads from a unit is kept by every plan**, by the
/// numbers `f` of its facts.
#[verifier::opaque]
pub open spec fn unit_kept(d: DeploymentData, q: int, a: AssertData, f: UnitFacts) -> bool {
    &&& f.entry.a == a.den() && unit_form(f.entry) && f.writes.len() == d.plans@.len()
    &&& forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] unit_part(d, q, a, f, p)
}

// ---------------------------------------------------------------- What it gives
/// One event of the plan.
pub proof fn lemma_event_of(
    d: Deployment,
    p: int,
    c: PagedCacheLayout,
    w: Option<UnitWrites>,
    u: int,
    j: int,
)
    requires
        plan_by_unit(d, p, c, w),
        0 <= p && 0 <= u < d.plans[p].units.len() && 0 <= j < contract_of(
            d,
            p as nat,
            u,
        ).events.len(),
    ensures
        ({
            let e = contract_of(d, p as nat, u).events[j];
            event_misses(d, p as nat, e, c) || (w is Some && after_upload((w->Some_0).by, (u, j))
                && event_by_unit(d, p as nat, e, c, w->Some_0))
        }),
{
    reveal(plan_by_unit);
}

/// The list `written_units` has every unit that an event stores into.
proof fn lemma_units_listed(d: Deployment, p: nat, c: PagedCacheLayout, w: Option<UnitWrites>)
    requires
        plan_by_unit(d, p as int, c, w),
    ensures
        stores_listed(d, p, c, written_units(w)),
{
    assert forall|u: int, j: int, args: Args, m: Mem, v: int, y: Addr|
        #![trigger contract_of(d, p, u).events[j], cached_position_bytes(args, c, v).contains(y), ints_hold(contract_of(d, p, u).events[j].int_pre, m, args)]
        0 <= u < d.plans[p as int].units.len() && 0 <= j < contract_of(d, p, u).events.len()
            && args_ok(d, p, args) && ints_hold(contract_of(d, p, u).events[j].int_pre, m, args)
            && 0 <= v && cached_position_bytes(args, c, v).subset_of(
            buffer_bytes(args, d.plans[p as int].frame, c.layout.pool),
        ) && cached_position_bytes(args, c, v).contains(y) && views_write_bytes(
            m,
            args,
            contract_of(d, p, u).events[j].writes,
        ).contains(y) implies written_units(w)(m, args).contains(v) by {
        let (e, at) = (contract_of(d, p, u).events[j], (m, args));
        assert(stores_in(d, p, e, c, at, v, y)) by {
            reveal(stores_in);
        }
        lemma_event_of(d, p as int, c, w, u, j);
        assert(!event_misses(d, p, e, c)) by {
            reveal(event_misses);
        }
        let x = w->Some_0;
        assert(exists|o: (int, int)| #[trigger] writes_unit(x, m, args, o, v)) by {
            reveal(event_by_unit);
            assert(stores_in(d, p, e, c, at, v, y));
        }
        reveal(written_units);
    }
    reveal(stores_listed);
}

/// One of the plan's exit facts speaks of nothing but the plan's list, where the words of all of
/// them are there.
proof fn lemma_exit_within(es: Seq<UnitFact>, j: int, c: PagedCacheLayout)
    requires
        0 <= j < es.len() && unit_form(es[j]) && es[j].c == c,
    ensures
        speaks_within(es[j].a, c, unit_end(es), unit_left(es)),
{
    let (g, w, l) = (es[j], unit_end(es), unit_left(es));
    let view = g.a->Stores_view;
    lemma_unit_speaks(g);
    assert(speaks_within(g.a, c, unit_place(g), unit_list(g)) && g.a is Stores) by {
        reveal(speaks_of);
        reveal(speaks_within);
    }
    assert forall|x: CellPoint|
        #![trigger in_box(x.args, x.pt, view.rank, view.bounds)]
        w(x.m, x.args) && in_box(x.args, x.pt, view.rank, view.bounds) implies {
        &&& guards_defined(x.m, x.args, x.pt, view.guards) && eval_affine(
            x.m,
            x.args,
            x.pt,
            g.a->Stores_target.element,
        ) is Some
        &&& guards_hold(x.m, x.args, x.pt, view.guards) ==> exists|v: int| #[trigger]
            finds(g.a, c, x, v) && key_at(g.a, x) is Some && l(x.m, x.args).contains(
                (v, key_at(g.a, x)->Some_0),
            )
    } by {
        assert(unit_place(g)(x.m, x.args)) by {
            reveal(exit_words_are_there);
            assert(fact_there(es[j], x.m, x.args));
        }
        reveal(speaks_within);
        if guards_hold(x.m, x.args, x.pt, view.guards) {
            let v = choose|v: int| #[trigger]
                finds(g.a, c, x, v) && key_at(g.a, x) is Some && unit_list(g)(x.m, x.args).contains(
                    (v, key_at(g.a, x)->Some_0),
                );
            let p = (v, key_at(g.a, x)->Some_0);
            assert(unit_listed(es[j], x.m, x.args, p));
            assert(left_listed(es, x.m, x.args, p)) by {
                reveal(left_listed);
            }
            assert(l(x.m, x.args).contains(p));
        }
    }
    reveal(speaks_within);
}

/// Each pair of the list is stated by one of the plan's exit facts.
proof fn lemma_exits_tell(d: DeploymentData, p: int, a: AssertData, f: UnitFacts)
    requires
        unit_exits_are(d, p, a, f.entry.c, (f.exits)(p), d.plans@[p].exit@.len() as int),
    ensures
        each_cell_has_fact(d, p, a, served_unit(f)),
{
    let (k, c, es) = (served_unit(f), f.entry.c, (f.exits)(p));
    assert(k.cells == c && (k.ends)(p) == unit_end(es) && (k.leaves)(p) == unit_left(es));
    assert forall|m: Mem, args: Args, v: (int, ItemKey)|
        (k.ends)(p)(m, args) && #[trigger] (k.leaves)(p)(m, args).contains(v) implies exists|
        z: (int, CellPoint),
    |
        z.1.m == m && z.1.args == args && #[trigger] tells(d, p, a, k.cells, z, v) by {
        assert(left_listed(es, m, args, v));
        let j = choose|j: int| 0 <= j < es.len() && #[trigger] unit_listed(es[j], m, args, v);
        assert(0 <= j < es.len() && unit_listed(es[j], m, args, v)) by {
            reveal(left_listed);
        }
        let g = es[j];
        assert(exit_among(d, p, a, c, g, d.plans@[p].exit@.len() as int)) by {
            reveal(unit_exits_are);
        }
        reveal(exit_among);
        let y = choose|y: int|
            y < d.plans@[p].exit@.len() && #[trigger] about(d, p, y, a, c)
                && d.plans@[p].exit@[y].den() == g.a;
        lemma_unit_speaks(g);
        assert(unit_place(g)(m, args)) by {
            reveal(exit_words_are_there);
            assert(fact_there(es[j], m, args));
        }
        assert(unit_list(g)(m, args).contains(v));
        let x = choose|x: CellPoint|
            x.m == m && x.args == args && #[trigger] finds(g.a, c, x, v.0) && key_at(g.a, x)
                == Some(v.1);
        assert(x.m == m && x.args == args && finds(g.a, c, x, v.0) && key_at(g.a, x) == Some(v.1))
            by {
            reveal(speaks_of);
        }
        assert(tells(d, p, a, k.cells, (y, x), v)) by {
            reveal(tells);
        }
    }
    reveal(each_cell_has_fact);
}

/// Plan `p` keeps the value, by the kind's parts.
proof fn lemma_plan_kept(d: DeploymentData, q: int, a: AssertData, f: UnitFacts, p: int)
    requires
        0 <= p < d.plans@.len(),
        unit_form(f.entry) && f.entry.a == a.den() && plan_keeps_unit(d, q, a, f, p),
    ensures
        kept_by(d, q, a, served_unit(f), p),
{
    let (k, c, es) = (served_unit(f), f.entry.c, (f.exits)(p));
    reveal(plan_keeps_unit);
    lemma_units_listed(d.den(), p as nat, c, f.writes[p]);
    lemma_exits_tell(d, p, a, f);
    let n = d.plans@[p].exit@.len() as int;
    assert(k.cells == c && (k.ends)(p) == unit_end(es) && (k.leaves)(p) == unit_left(es) && (
    k.stores)(p) == written_units(f.writes[p]));
    assert forall|y: int| #[trigger] about(d, p, y, a, k.cells) implies speaks_within(
        d.plans@[p].exit@[y].den(),
        k.cells,
        (k.ends)(p),
        (k.leaves)(p),
    ) && states_cells(a.den(), d.plans@[p].exit@[y].den(), k.cells) by {
        reveal(unit_exits_are);
        assert(exit_listed(d, p, es, y));
        reveal(exit_listed);
        let j = choose|j: int|
            0 <= j < es.len() && (#[trigger] es[j]).a == d.plans@[p].exit@[y].den();
        assert(exit_among(d, p, a, c, es[j], n));
        reveal(exit_among);
        lemma_exit_within(es, j, c);
        lemma_unit_states(f.entry, es[j]);
    }
    if es.len() == 0 {
        assert(says_none((k.leaves)(p))) by {
            reveal(says_none);
            reveal(left_listed);
            assert forall|m: Mem, args: Args| #[trigger]
                (k.leaves)(p)(m, args) == ISet::<(int, ItemKey)>::empty() by {
                assert((k.leaves)(p)(m, args) =~= ISet::<(int, ItemKey)>::empty());
            }
        }
    } else {
        reveal(unit_exits_are);
        assert(exit_among(d, p, a, c, es[0], n));
        reveal(exit_among);
        assert(exists|y: int| #[trigger] about(d, p, y, a, k.cells));
    }
    reveal(kept_by);
}

/// **So the sentence of kept values holds of it.**
pub proof fn lemma_unit_kept(d: DeploymentData, q: int, a: AssertData, f: UnitFacts)
    requires
        unit_kept(d, q, a, f),
    ensures
        kept_in_cells(d, q, a, unit_kind(f)),
{
    reveal(unit_kept);
    lemma_unit_speaks(f.entry);
    let k = served_unit(f);
    assert forall|p: int| 0 <= p < d.plans@.len() implies match #[trigger] (f.restores)(p) {
        Some(b) => restores_unit(d, q, a, k.cells, p, b),
        None => kept_by(d, q, a, k, p),
    } by {
        assert(unit_part(d, q, a, f, p));
        reveal(unit_part);
        match (f.restores)(p) {
            Some(b) => lemma_unit_restored(d, q, a, f.entry, p, b),
            None => lemma_plan_kept(d, q, a, f, p),
        }
    }
    lemma_kept_with_restores(d, q, a, k, f.restores);
}

} // verus!
