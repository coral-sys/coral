//! **Where each comparison's count is 0, the devices decided the same** (`lemma_counts_say_match`):
//! the core's `invocation_decisions_match`, for one record of a plan that `lists_compared` has
//! passed.
//!
//! For two outputs that store one decision on two devices, the numbers go one way:
//!
//! - what the deciding unit left of each list is what the comparing unit finds, since no event in
//!   between writes it (`lemma_left_to_start`);
//! - every number of it is there, for the comparing unit asks so before one of its events and
//!   writes no list itself (`lemma_all_there`), so what each copy has at the end is the list
//!   (`lemma_copied`);
//! - behind the event that counts nothing writes the copies, and there a 0 says that they are the
//!   same (`lemma_same_at_end`).
//!
//! A decision with one right answer is no such pair (`one_answer_core`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::kv_terms::lemma_params_only;
use crate::lists_compared::*;
use crate::zero_means_same::*;
use crate::one_answer::*;
use crate::one_answer_core::*;
use crate::reach_values::*;
#[cfg(verus_keep_ghost)]
use crate::reindex_words::lemma_sum_words_some;
#[cfg(verus_keep_ghost)]
use crate::values_kv::params_only;
#[cfg(verus_keep_ghost)]
use crate::values_disjoint::{event_misses, lemma_event_misses};
use crate::values_src::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read_proof::lemma_all_at;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::GraphData;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{Ivl, params_in};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::span::within;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::lemma_derive_fields;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::frame_proof::{lemma_affine_agree, lemma_read_agree};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::decisions::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Each pattern of one 4-byte cell is a number in format `c`, at lane 0: what the caller proves of
/// a format that it says is `whole`.
#[verifier::opaque]
pub open spec fn numbers_alone(cx: CodecEnv, c: CodecId) -> bool {
    forall|bs: Seq<Seq<u8>>|
        bs.len() == 1 && bs[0].len() == 4 ==> #[trigger] (cx.decode)(c, 0, bs) is Finite
}

/// Each count of `cs` is 0 where its event ends.
#[verifier::opaque]
pub open spec fn counts_are_zero(st: PlanInvocation, cs: Seq<ListCount>) -> bool {
    forall|i: int|
        0 <= i < cs.len() ==> word_value(
            st.units[(#[trigger] cs[i]).unit as int].events[cs[i].event as int].m1,
            st.args,
            seq![],
            cs[i].word.den(),
        ) == Some(0int)
}

// ---------------------------------------------------------------- One number, from event to event
/// One number of a list: its view, the name that the plan gives it, and its place.
pub(crate) type ListPlace = (View, TargetName, Point);

/// One number in one memory and another in another have the same bytes, or neither has any.
pub(crate) open spec fn same_bytes(args: Args, a: (Mem, ListPlace), b: (Mem, ListPlace)) -> bool {
    cell_value(a.0, args, a.1.2, a.1.0.cells[0]) == cell_value(b.0, args, b.1.2, b.1.0.cells[0])
}

/// The number `at` is there, as four bytes.
spec fn word_there(m: Mem, args: Args, at: ListPlace) -> bool {
    cell_value(m, args, at.2, at.0.cells[0]) matches Some(bs) && bs.len() == 4
}

/// The view has no guard and one cell a number, and `at` is one of its places.
pub(crate) open spec fn plain_at(args: Args, at: ListPlace) -> bool {
    at.0.guards.len() == 0 && at.0.cells.len() == 1 && in_box(args, at.2, at.0.rank, at.0.bounds)
}

/// The assertion whose bytes `writes_miss_at` speaks of.
pub(crate) open spec fn stores_of(at: ListPlace) -> MemAssert {
    MemAssert::Stores { view: at.0, target: at.1 }
}

/// The record ran as its contracts say.
#[verifier::opaque]
pub(crate) open spec fn ran(d: Deployment, st: PlanInvocation) -> bool {
    invocation_shape_ok(d, st) && invocation_args_ok(d, st) && events_physical_ok(d, st)
        && events_int_pre(d, st)
}

/// An event that writes nothing of the list leaves the number.
proof fn lemma_event_leaves(ce: AtomicEvent, args: Args, e: EventExecution, at: ListPlace)
    requires
        event_ok(ce, args, e),
        ints_hold(ce.int_pre, e.m0, args),
        writes_miss_at(ce, args, stores_of(at)),
        plain_at(args, at),
    ensures
        same_bytes(args, (e.m1, at), (e.m0, at)),
{
    reveal(writes_miss_at);
    let (v, p) = (at.0, at.2);
    let c = v.cells[0];
    let fp = footprint(e.m0, args, stores_of(at));
    assert(views_write_bytes(e.m0, args, ce.writes).disjoint(fp));
    assert(guards_hold(e.m0, args, p, v.guards));
    assert forall|x: Addr| #[trigger] affine_reads(args, p, c.offset).contains(x) implies (
    e.m0.bytes.contains_key(x) <==> e.m1.bytes.contains_key(x)) && (e.m0.bytes.contains_key(x)
        ==> e.m0.bytes[x] == e.m1.bytes[x]) by {
        assert(cells_reads(args, p, v.cells).contains(x));
        assert(fp.contains(x));
        assert(e.stores.complement().contains(x));
    }
    lemma_affine_agree(e.m0, e.m1, args, p, c.offset);
    if let Some(a) = cell_addr(e.m0, args, p, c) {
        assert forall|x: Addr| #[trigger] byte_range(a, c.dtype.width).contains(x) implies (
        e.m0.bytes.contains_key(x) <==> e.m1.bytes.contains_key(x)) && (e.m0.bytes.contains_key(x)
            ==> e.m0.bytes[x] == e.m1.bytes[x]) by {
            assert(cell_bytes(e.m0, args, p, v.cells[0]).contains(x));
            assert(cells_bytes(e.m0, args, p, v.cells).contains(x));
            assert(fp.contains(x));
            assert(e.stores.complement().contains(x));
        }
        lemma_read_agree(e.m0, e.m1, a, c.dtype.width);
    }
}

/// What a record that ran gives of event `j` of unit `u`.
pub(crate) proof fn lemma_event_ran(d: Deployment, st: PlanInvocation, u: int, j: int)
    requires
        ran(d, st),
        0 <= u < st.units.len(),
        0 <= j < st.units[u].events.len(),
    ensures
        event_ok(contract_of(d, st.plan, u).events[j], st.args, st.units[u].events[j]),
        ints_hold(contract_of(d, st.plan, u).events[j].int_pre, st.units[u].events[j].m0, st.args),
        st.units[u].events.len() == contract_of(d, st.plan, u).events.len(),
        j + 1 < st.units[u].events.len() ==> st.units[u].events[j].m1 == st.units[u].events[j
            + 1].m0,
{
    reveal(ran);
    assert(event_chain_ok(st.units[u]));
}

/// Events `a` to `b` of a unit leave the number.
pub(crate) proof fn lemma_events_leave(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    ab: (int, int),
    at: ListPlace,
)
    requires
        ran(d, st),
        0 <= u < st.units.len(),
        0 <= ab.0 <= ab.1 < st.units[u].events.len(),
        plain_at(st.args, at),
        forall|j: int|
            ab.0 <= j <= ab.1 ==> writes_miss_at(
                #[trigger] contract_of(d, st.plan, u).events[j],
                st.args,
                stores_of(at),
            ),
    ensures
        same_bytes(st.args, (st.units[u].events[ab.1].m1, at), (st.units[u].events[ab.0].m0, at)),
    decreases ab.1 - ab.0,
{
    let (a, b) = ab;
    lemma_event_ran(d, st, u, b);
    assert(writes_miss_at(contract_of(d, st.plan, u).events[b], st.args, stores_of(at)));
    lemma_event_leaves(contract_of(d, st.plan, u).events[b], st.args, st.units[u].events[b], at);
    if a < b {
        lemma_events_leave(d, st, u, (a, b - 1), at);
        lemma_event_ran(d, st, u, b - 1);
    }
}

/// Unit `u` has an event, and the next unit starts from what it left.
pub(crate) proof fn lemma_unit_joins(d: Deployment, st: PlanInvocation, u: int)
    requires
        ran(d, st),
        0 <= u < st.units.len(),
    ensures
        st.units[u].events.len() >= 1,
        st.units[u].args == st.args,
        u + 1 < st.units.len() ==> exit(st.units[u]) == entry(st.units[u + 1]),
{
    reveal(ran);
}

/// Units `lo` to `c - 1` leave the number.
proof fn lemma_units_leave(d: Deployment, st: PlanInvocation, lo: int, c: int, at: ListPlace)
    requires
        ran(d, st),
        0 <= lo < c <= st.units.len(),
        plain_at(st.args, at),
        vals_quiet(d, st.plan, st.args, lo, c, stores_of(at)),
    ensures
        same_bytes(st.args, (exit(st.units[c - 1]), at), (entry(st.units[lo]), at)),
    decreases c - lo,
{
    lemma_unit_joins(d, st, c - 1);
    let n = st.units[c - 1].events.len() - 1;
    lemma_event_ran(d, st, c - 1, n);
    lemma_units_disjoint_at(d, st, (lo, c), c - 1, at);
    lemma_events_leave(d, st, c - 1, (0, n), at);
    if lo < c - 1 {
        assert(vals_quiet(d, st.plan, st.args, lo, c - 1, stores_of(at))) by {
            reveal(vals_quiet);
        }
        lemma_units_leave(d, st, lo, c - 1, at);
        lemma_unit_joins(d, st, c - 2);
    }
}

/// A unit of a span that is disjoint from the list writes nothing of it.
proof fn lemma_units_disjoint_at(
    d: Deployment,
    st: PlanInvocation,
    span: (int, int),
    u: int,
    at: ListPlace,
)
    requires
        vals_quiet(d, st.plan, st.args, span.0, span.1, stores_of(at)),
        span.0 <= u < span.1,
    ensures
        forall|j: int|
            0 <= j < contract_of(d, st.plan, u).events.len() ==> writes_miss_at(
                #[trigger] contract_of(d, st.plan, u).events[j],
                st.args,
                stores_of(at),
            ),
{
    reveal(vals_quiet);
}

/// What unit `u` left of the list, unit `c` finds, if no unit in between writes it.
pub(crate) proof fn lemma_left_to_unit(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    c: int,
    at: ListPlace,
)
    requires
        ran(d, st),
        0 <= u < c < st.units.len(),
        plain_at(st.args, at),
        vals_quiet(d, st.plan, st.args, u + 1, c, stores_of(at)),
    ensures
        same_bytes(st.args, (entry(st.units[c]), at), (exit(st.units[u]), at)),
{
    lemma_unit_joins(d, st, u);
    if u + 1 < c {
        lemma_units_leave(d, st, u + 1, c, at);
        lemma_unit_joins(d, st, c - 1);
    }
}

/// What unit `c` finds of the list at its start, it finds at its event `j`, if it does not write
/// it.
proof fn lemma_start_to_event(d: Deployment, st: PlanInvocation, c: int, j: int, at: ListPlace)
    requires
        ran(d, st),
        0 <= c < st.units.len(),
        0 <= j < st.units[c].events.len(),
        plain_at(st.args, at),
        vals_quiet(d, st.plan, st.args, c, c + 1, stores_of(at)),
    ensures
        same_bytes(st.args, (st.units[c].events[j].m0, at), (entry(st.units[c]), at)),
{
    if j > 0 {
        lemma_units_disjoint_at(d, st, (c, c + 1), c, at);
        lemma_event_ran(d, st, c, j - 1);
        lemma_events_leave(d, st, c, (0, j - 1), at);
    }
}

/// What unit `u` left of the list, unit `c` finds, also at its event `j`, if neither the units in
/// between nor `c` write it.
proof fn lemma_left_to_start(
    d: Deployment,
    st: PlanInvocation,
    uc: (int, int),
    j: int,
    at: ListPlace,
)
    requires
        ran(d, st),
        0 <= uc.0 < uc.1 < st.units.len(),
        0 <= j < st.units[uc.1].events.len(),
        plain_at(st.args, at),
        vals_quiet(d, st.plan, st.args, uc.0 + 1, uc.1 + 1, stores_of(at)),
    ensures
        same_bytes(st.args, (entry(st.units[uc.1]), at), (exit(st.units[uc.0]), at)),
        same_bytes(st.args, (st.units[uc.1].events[j].m0, at), (entry(st.units[uc.1]), at)),
{
    let (u, c) = uc;
    assert(vals_quiet(d, st.plan, st.args, u + 1, c, stores_of(at)) && vals_quiet(
        d,
        st.plan,
        st.args,
        c,
        c + 1,
        stores_of(at),
    )) by {
        reveal(vals_quiet);
    }
    lemma_left_to_unit(d, st, u, c, at);
    lemma_start_to_event(d, st, c, j, at);
}

// ---------------------------------------------------------------- Every number is there
/// The index of word `r[0]` of a run.
pub(crate) proof fn lemma_run_index(args: Args, l: Linear, r: Point)
    requires
        l.terms == seq![(1int, Var::Dim(DimId(0)))],
        l.stride_terms.len() == 0,
        r.len() == 1,
    ensures
        eval_linear(args, r, l) == Some(l.constant + r[0]),
{
    assert(l.terms[0] == (1int, Var::Dim(DimId(0))));
    assert(sum_terms(args, r, l.terms, 0) == Some(0int));
    assert(sum_terms(args, r, l.terms, 1) == Some(r[0]));
    assert(sum_strides(args, r, l.stride_terms, 0) == Some(0int));
}

/// A fact over a flat run that holds has a value for each word that it reads, at each place of the
/// run.
proof fn lemma_run_there(m: Mem, args: Args, a: AssertData, i: int, n: int)
    requires
        a is AllHold && a->AllHold_rank == 1 && a->AllHold_bounds@.len() == 1
            && a->AllHold_guards@.len() == 0,
        a->AllHold_bounds@[0].terms@.len() == 0 && a->AllHold_bounds@[0].stride_terms@.len() == 0,
        0 <= i < a->AllHold_conclusion.words@.len(),
        int_fact_holds(m, args, a.den()),
        0 <= n < a->AllHold_bounds@[0].constant,
    ensures
        word_value(m, args, seq![n], a->AllHold_conclusion.words@[i].1.den()) is Some,
{
    reveal(AssertData::den);
    let (h, r) = (a.den(), seq![n]);
    let top = a->AllHold_bounds@[0].den();
    lemma_constant(args, r, top);
    assert(h->AllHold_bounds[0] == top);
    assert(in_box(args, r, h->AllHold_rank, h->AllHold_bounds));
    assert(guards_hold(m, args, r, h->AllHold_guards));
    lemma_all_at(m, args, h, r);
    let c = h->AllHold_conclusion;
    lemma_sum_words_some(m, args, r, c.words, c.words.len());
    assert(c.words[i].1 == a->AllHold_conclusion.words@[i].1.den());
}

/// A fact over a run of words that holds says that the number of each place of the list is there.
proof fn lemma_one_there(
    ps: Seq<Ivl>,
    a: AssertData,
    v: ViewData,
    x: WordData,
    h: (Mem, Args, Point),
)
    requires
        reads_each(ps, a, v, x),
        params_in(h.1, ps),
        int_fact_holds(h.0, h.1, a.den()),
        at_box(h.1, h.2, linears_den(v.bounds@)),
    ensures
        v.den().cells.len() == 1,
        cell_value(h.0, h.1, h.2, v.den().cells[0]) matches Some(bs) && bs.len() == 4,
{
    reveal(reads_each);
    let (m, args, p) = h;
    let (bounds, conclusion) = (a->AllHold_bounds, a->AllHold_conclusion);
    let i = choose|i: int|
        0 <= i < conclusion.words@.len() && (#[trigger] conclusion.words@[i]).1.buffer.0
            == x.buffer.0 && consecutive_word(
            conclusion.words@[i].1,
            conclusion.words@[i].1.index.constant as int,
        ) && within(
            ps,
            Linear {
                constant: conclusion.words@[i].1.index.constant as int,
                terms: seq![],
                stride_terms: seq![],
            },
            bounds@[0].den(),
            1,
            x.index.den(),
            linears_den(v.bounds@),
            1,
        );
    let w = conclusion.words@[i].1;
    let first = w.index.constant as int;
    let lo = Linear { constant: first, terms: seq![], stride_terms: seq![] };
    let top = bounds@[0].den();
    reveal(within);
    assert(eval_linear(args, p, x.index.den()) is Some);
    let there = eval_linear(args, p, x.index.den())->Some_0;
    lemma_constant(args, p, lo);
    lemma_constant(args, p, top);
    let r = seq![there - first];
    lemma_run_there(m, args, a, i, there - first);
    lemma_run_index(args, w.den().index, r);
    assert(word_addr(args, r, w.den()) == word_addr(args, p, x.den()));
    lemma_word_at_cell(m, args, p, x.den(), v.den().cells[0]);
}

/// A term without a variable is its constant.
pub(crate) proof fn lemma_constant(args: Args, p: Point, l: Linear)
    requires
        l.terms.len() == 0,
        l.stride_terms.len() == 0,
    ensures
        eval_linear(args, p, l) == Some(l.constant),
{
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
}

/// The number of view `v` at place `p`: the core's `view_scalar`, closed where it is only passed
/// on.
#[verifier::opaque]
pub(crate) open spec fn number_at(cx: CodecEnv, m: Mem, args: Args, v: View, p: Point) -> Option<
    Scalar,
> {
    view_scalar(cx, m, args, v, p)
}

/// One cell of 4 bytes that is there is a number, in a format that has numbers alone.
pub(crate) proof fn lemma_is_number(cx: CodecEnv, m: Mem, args: Args, v: View, p: Point)
    requires
        numbers_alone(cx, v.codec),
        v.cells.len() == 1,
        cell_value(m, args, p, v.cells[0]) matches Some(bs) && bs.len() == 4,
        v.lane == zero_linear(),
    ensures
        number_at(cx, m, args, v, p) matches Some(Scalar::Finite(_)),
{
    reveal(number_at);
    reveal(numbers_alone);
    lemma_constant(args, p, v.lane);
    let bs = Seq::new(v.cells.len(), |k: int| cell_value(m, args, p, v.cells[k]).unwrap());
    assert(bs.len() == 1 && bs[0].len() == 4);
    assert((cx.decode)(v.codec, 0, bs) is Finite);
}

/// The same bytes in one format are the same number.
proof fn lemma_same_number(cx: CodecEnv, args: Args, p: Point, a: (Mem, View), b: (Mem, View))
    requires
        a.1.cells.len() == 1,
        b.1.cells.len() == 1,
        a.1.codec == b.1.codec,
        a.1.lane == b.1.lane,
        cell_value(a.0, args, p, a.1.cells[0]) == cell_value(b.0, args, p, b.1.cells[0]),
    ensures
        number_at(cx, a.0, args, a.1, p) == number_at(cx, b.0, args, b.1, p),
{
    hide(cell_value);
    reveal(number_at);
    let x = Seq::new(a.1.cells.len(), |k: int| cell_value(a.0, args, p, a.1.cells[k]).unwrap());
    let y = Seq::new(b.1.cells.len(), |k: int| cell_value(b.0, args, p, b.1.cells[k]).unwrap());
    assert(x =~= y);
    if cell_value(a.0, args, p, a.1.cells[0]) is None {
        assert(number_at(cx, a.0, args, a.1, p) is None);
        assert(number_at(cx, b.0, args, b.1, p) is None);
    }
}

// ---------------------------------------------------------------- What a copy has
/// The box of view `v` is the same at every place, and it has three dimensions.
#[verifier::opaque]
pub(crate) open spec fn still_box(v: View) -> bool {
    v.bounds.len() == 3 && params_only(v.bounds[0]) && params_only(v.bounds[1]) && params_only(
        v.bounds[2],
    ) && v.guards.len() == 0
}

/// The bounds of a still box are three numbers, the same at every place.
proof fn lemma_still_bounds(args: Args, v: View, p: Point, q: Point)
    requires
        still_box(v),
        in_box(args, p, v.rank, v.bounds),
    ensures
        v.rank == 3 && p.len() == 3 && v.bounds.len() == 3 && v.guards.len() == 0,
        forall|k: int|
            0 <= k < 3 ==> eval_linear(args, q, #[trigger] v.bounds[k]) == eval_linear(
                args,
                p,
                v.bounds[k],
            ) && eval_linear(args, p, v.bounds[k]) is Some,
{
    hide(eval_linear);
    reveal(still_box);
    assert forall|k: int| 0 <= k < 3 implies eval_linear(args, q, #[trigger] v.bounds[k])
        == eval_linear(args, p, v.bounds[k]) && eval_linear(args, p, v.bounds[k]) is Some by {
        lemma_params_only(args, q, p, v.bounds[k]);
    }
}

/// Every place of the still box has the bounds of any other.
proof fn lemma_still_box(args: Args, v: View, p: Point, q: Point)
    requires
        still_box(v),
        in_box(args, p, v.rank, v.bounds),
    ensures
        v.rank == 3 && p.len() == 3 && v.bounds.len() == 3 && v.guards.len() == 0,
        forall|k: int|
            0 <= k < 3 ==> eval_linear(args, q, #[trigger] v.bounds[k]) == eval_linear(
                args,
                p,
                v.bounds[k],
            ) && eval_linear(args, p, v.bounds[k]) is Some,
        q.len() == 3 && q[0] == p[0] && q[1] == p[1] && 0 <= q[2] < eval_linear(
            args,
            p,
            v.bounds[2],
        )->Some_0 ==> in_box(args, q, v.rank, v.bounds),
{
    hide(eval_linear);
    lemma_still_bounds(args, v, p, q);
    assert(eval_linear(args, p, v.bounds[0]) is Some && eval_linear(args, p, v.bounds[1]) is Some
        && eval_linear(args, p, v.bounds[2]) is Some);
}

/// Port `v` of the unit is a plain list, and counts its members by its second bound.
pub(crate) open spec fn plain_port(port: Port) -> bool {
    &&& port.zero.len() == 0 && port.pin.get() is None && still_box(port.view)
    &&& port.members.words.len() == 0 && port.members.linear == port.view.bounds[1]
}

/// The members and the elements that the core counts are the box's own.
proof fn lemma_port_counts(m: Mem, args: Args, port: Port, p: Point)
    requires
        plain_port(port),
        in_box(args, p, port.view.rank, port.view.bounds),
    ensures
        p.len() == 3 && port.view.guards.len() == 0,
        0 <= p[1] < member_count(m, args, port, p[0]),
        0 <= p[2] < member_len(args, port.view, p[0], p[1]),
        Some(member_len(args, port.view, p[0], p[1])) == eval_linear(args, p, port.view.bounds[2]),
{
    lemma_still_box(args, port.view, p, seq![p[0]]);
    lemma_still_box(args, port.view, p, seq![p[0], p[1]]);
    assert(eval_linear(args, seq![p[0]], port.view.bounds[1]) == eval_linear(
        args,
        p,
        port.view.bounds[1],
    ));
    assert(eval_linear(args, seq![p[0], p[1]], port.view.bounds[2]) == eval_linear(
        args,
        p,
        port.view.bounds[2],
    ));
    assert(sum_words(m, args, seq![p[0]], port.members.words, 0) == Some(0int));
}

/// Element `e` of the member of place `p` has a place in the box.
proof fn lemma_element_place(args: Args, v: View, p: Point, e: int)
    requires
        still_box(v),
        in_box(args, p, v.rank, v.bounds),
        0 <= e < eval_linear(args, p, v.bounds[2])->Some_0,
    ensures
        v.rank == 3 && v.guards.len() == 0,
        in_box(args, seq![p[0], p[1], e], v.rank, v.bounds),
{
    lemma_still_box(args, v, p, seq![p[0], p[1], e]);
}

/// In a view of three dimensions without a guard, a place of the box is where the core reads its
/// element.
proof fn lemma_element_found(m: Mem, args: Args, v: View, q: Point)
    requires
        v.rank == 3 && v.guards.len() == 0 && q.len() == 3,
        in_box(args, q, v.rank, v.bounds),
    ensures
        elem_point(m, args, v, q[0], q[1], q[2]) == Some(q),
{
    hide(eval_linear);
    assert(at_ije(m, args, v, q[0], q[1], q[2], q));
    lemma_elem_point(m, args, v, q[0], q[1], q[2]);
    assert(bounds_in_order(v));
    assert(has_point(m, args, v, q[0], q[1], q[2]));
    assert(elem_point(m, args, v, q[0], q[1], q[2])->Some_0 =~= q);
}

/// What the core reads at a place of a port without zeros is the number there.
proof fn lemma_element_read(cx: CodecEnv, m: Mem, args: Args, port: Port, q: Point)
    requires
        port.zero.len() == 0,
        elem_point(m, args, port.view, q[0], q[1], q[2]) == Some(q),
    ensures
        elem_at(cx, m, args, port, q[0], q[1], q[2]) == number_at(cx, m, args, port.view, q),
{
    reveal(number_at);
}

/// Element `e` of the member of place `p` is the number at that place.
proof fn lemma_port_element(cx: CodecEnv, m: Mem, args: Args, port: Port, p: Point, e: int)
    requires
        plain_port(port),
        in_box(args, p, port.view.rank, port.view.bounds),
        0 <= e < member_len(args, port.view, p[0], p[1]),
    ensures
        in_box(args, seq![p[0], p[1], e], port.view.rank, port.view.bounds),
        elem_at(cx, m, args, port, p[0], p[1], e) == number_at(
            cx,
            m,
            args,
            port.view,
            seq![p[0], p[1], e],
        ),
{
    let q = seq![p[0], p[1], e];
    lemma_port_counts(m, args, port, p);
    lemma_element_place(args, port.view, p, e);
    lemma_element_found(m, args, port.view, q);
    lemma_element_read(cx, m, args, port, q);
}

/// A place of three numbers is the list of the three.
proof fn lemma_three_numbers(p: Point)
    requires
        p.len() == 3,
    ensures
        seq![p[0], p[1], p[2]] == p,
{
    assert(seq![p[0], p[1], p[2]] =~= p);
}

/// The element of the member at place `p` is the number there.
proof fn lemma_port_at(cx: CodecEnv, m: Mem, args: Args, port: Port, p: Point)
    requires
        plain_port(port),
        in_box(args, p, port.view.rank, port.view.bounds),
    ensures
        elem_at(cx, m, args, port, p[0], p[1], p[2]) == number_at(cx, m, args, port.view, p),
{
    assert(p.len() == 3 && 0 <= p[2] < member_len(args, port.view, p[0], p[1])) by {
        lemma_port_counts(m, args, port, p);
    }
    lemma_three_numbers(p);
    lemma_port_element(cx, m, args, port, p, p[2]);
}

/// What `copies_exact` says of the copy `pg.1` at place `p`, for the member's tensor `t`.
proof fn lemma_exact_at(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    pg: (int, int),
    p: Point,
    t: Tensor,
)
    requires
        copies_exact(cx, k, ev, p[0]),
        0 <= pg.0 < k.inputs.len(),
        0 <= pg.1 < k.outputs.len(),
        k.outputs[pg.1].source == Operand::Input(pg.0 as nat),
        point_ok(exit(ev), ev.args, k.outputs[pg.1].view, p) && p.len() == 3,
        0 <= p[1] < member_count(entry(ev), ev.args, k.inputs[pg.0], p[0]),
        member_tensor(cx, entry(ev), ev.args, k.inputs[pg.0], p[0], p[1]) == Some(t),
    ensures
        number_at(cx, exit(ev), ev.args, k.outputs[pg.1].view, p) == Some(Scalar::Finite(t[p[2]])),
{
    reveal(number_at);
    assert(copy_source(k, pg.1) == pg.0);
}

/// Each element of the member of place `p` is a number, if the list's numbers are all there.
proof fn lemma_elements_there(cx: CodecEnv, m: Mem, args: Args, port: Port, p: Point)
    requires
        plain_port(port),
        in_box(args, p, port.view.rank, port.view.bounds),
        forall|q: Point| #[trigger]
            in_box(args, q, port.view.rank, port.view.bounds) ==> number_at(
                cx,
                m,
                args,
                port.view,
                q,
            ) matches Some(Scalar::Finite(_)),
    ensures
        forall|e: int|
            0 <= e < member_len(args, port.view, p[0], p[1]) ==> (#[trigger] elem_at(
                cx,
                m,
                args,
                port,
                p[0],
                p[1],
                e,
            )) matches Some(Scalar::Finite(_)),
{
    assert forall|e: int| 0 <= e < member_len(args, port.view, p[0], p[1]) implies (
    #[trigger] elem_at(cx, m, args, port, p[0], p[1], e)) matches Some(Scalar::Finite(_)) by {
        lemma_port_element(cx, m, args, port, p, e);
    }
}

/// A member whose elements are all numbers is a tensor of them.
proof fn lemma_member_there(cx: CodecEnv, m: Mem, args: Args, port: Port, at: (int, int, int))
    requires
        0 <= at.2 < member_len(args, port.view, at.0, at.1),
        forall|e: int|
            0 <= e < member_len(args, port.view, at.0, at.1) ==> (#[trigger] elem_at(
                cx,
                m,
                args,
                port,
                at.0,
                at.1,
                e,
            )) matches Some(Scalar::Finite(_)),
    ensures
        member_tensor(cx, m, args, port, at.0, at.1) matches Some(t) && at.2 < t.len() && elem_at(
            cx,
            m,
            args,
            port,
            at.0,
            at.1,
            at.2,
        ) == Some(Scalar::Finite(t[at.2])),
{
    assert(elem_at(cx, m, args, port, at.0, at.1, at.2) matches Some(Scalar::Finite(_)));
}

/// **A copy of a list whose numbers are all there has its numbers.**
pub(crate) proof fn lemma_copied(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    pg: (int, int),
    p: Point,
)
    requires
        copies_exact(cx, k, ev, p[0]),
        0 <= pg.0 < k.inputs.len(),
        0 <= pg.1 < k.outputs.len(),
        k.outputs[pg.1].source == Operand::Input(pg.0 as nat),
        plain_port(k.inputs[pg.0]),
        k.outputs[pg.1].view.rank == k.inputs[pg.0].view.rank,
        k.outputs[pg.1].view.bounds == k.inputs[pg.0].view.bounds,
        k.outputs[pg.1].view.guards == k.inputs[pg.0].view.guards,
        in_box(ev.args, p, k.outputs[pg.1].view.rank, k.outputs[pg.1].view.bounds),
        forall|q: Point| #[trigger]
            in_box(ev.args, q, k.inputs[pg.0].view.rank, k.inputs[pg.0].view.bounds) ==> number_at(
                cx,
                entry(ev),
                ev.args,
                k.inputs[pg.0].view,
                q,
            ) matches Some(Scalar::Finite(_)),
    ensures
        number_at(cx, exit(ev), ev.args, k.outputs[pg.1].view, p) == number_at(
            cx,
            entry(ev),
            ev.args,
            k.inputs[pg.0].view,
            p,
        ),
{
    let (port, w) = (k.inputs[pg.0], k.outputs[pg.1].view);
    let m = entry(ev);
    lemma_port_counts(m, ev.args, port, p);
    lemma_elements_there(cx, m, ev.args, port, p);
    lemma_member_there(cx, m, ev.args, port, (p[0], p[1], p[2]));
    lemma_port_at(cx, m, ev.args, port, p);
    assert(point_ok(exit(ev), ev.args, w, p));
    lemma_exact_at(cx, k, ev, pg, p, member_tensor(cx, m, ev.args, port, p[0], p[1])->Some_0);
}

// ---------------------------------------------------------------- The two copies at the end
/// Where the count is 0 the two copies are the same as its event ends.
proof fn lemma_same_at_count(
    m: Mem,
    args: Args,
    fs: Seq<MemAssert>,
    z: Word,
    two: (ListPlace, ListPlace),
)
    requires
        ints_hold(fs, m, args),
        plain_at(args, two.0),
        plain_at(args, two.1),
        two.0.2 == two.1.2,
        zero_means_same(args, fs, z, two.0.0, two.1.0),
        word_value(m, args, seq![], z) == Some(0int),
    ensures
        same_bytes(args, (m, two.0), (m, two.1)),
{
    reveal(zero_means_same);
    assert(point_ok(m, args, two.0.0, two.0.2) && point_ok(m, args, two.1.0, two.0.2));
}

/// **Where the count is 0 the two copies are the same when the unit ends**, for each number.
proof fn lemma_same_at_end(
    d: Deployment,
    st: PlanInvocation,
    c: int,
    j: int,
    z: Word,
    two: (ListPlace, ListPlace),
)
    requires
        ran(d, st),
        0 <= c < st.units.len(),
        0 <= j < st.units[c].events.len(),
        plain_at(st.args, two.0),
        plain_at(st.args, two.1),
        two.0.2 == two.1.2,
        zero_means_same(
            st.args,
            contract_of(d, st.plan, c).events[j].int_post,
            z,
            two.0.0,
            two.1.0,
        ),
        word_value(st.units[c].events[j].m1, st.args, seq![], z) == Some(0int),
        forall|i: int|
            j < i < contract_of(d, st.plan, c).events.len() ==> writes_miss_at(
                #[trigger] contract_of(d, st.plan, c).events[i],
                st.args,
                stores_of(two.0),
            ),
        forall|i: int|
            j < i < contract_of(d, st.plan, c).events.len() ==> writes_miss_at(
                #[trigger] contract_of(d, st.plan, c).events[i],
                st.args,
                stores_of(two.1),
            ),
    ensures
        same_bytes(st.args, (exit(st.units[c]), two.0), (exit(st.units[c]), two.1)),
{
    let (a, b) = two;
    let m = st.units[c].events[j].m1;
    lemma_event_ran(d, st, c, j);
    lemma_same_at_count(m, st.args, contract_of(d, st.plan, c).events[j].int_post, z, two);
    let last = st.units[c].events.len() - 1;
    if j < last {
        lemma_events_leave(d, st, c, (j + 1, last), a);
        lemma_events_leave(d, st, c, (j + 1, last), b);
    }
}

// ---------------------------------------------------------------- One list, from the unit that
// decides to the copy that is compared
/// Output `o` of the contract is the data's.
pub(crate) proof fn lemma_output_den(k: ContractData, o: int)
    requires
        0 <= o < k.outputs@.len(),
    ensures
        k.den().outputs.len() == k.outputs@.len(),
        k.den().outputs[o] == k.outputs@[o].den(),
{
    reveal(ContractData::den);
}

/// Input port `p` of the contract is the data's, and so are its items.
pub(crate) proof fn lemma_input_den(k: ContractData, p: int)
    requires
        0 <= p < k.inputs@.len(),
    ensures
        k.den().inputs.len() == k.inputs@.len(),
        k.den().inputs[p] == k.inputs@[p].den(),
        k.den().items == k.items.den(),
{
    reveal(ContractData::den);
}

/// A plain box of three bounds is still.
pub(crate) proof fn lemma_box_still(f: FrameData, v: ViewData)
    requires
        plain_box(f, v),
        v.bounds@.len() == 3,
        v.den().guards.len() == 0,
    ensures
        still_box(v.den()),
{
    reveal(still_box);
    reveal(plain_box);
    reveal(ViewData::den);
    let (args, p) = (arbitrary::<Args>(), arbitrary::<Point>());
    assert(v.den().bounds[0] == v.bounds@[0].den() && v.den().bounds[1] == v.bounds@[1].den()
        && v.den().bounds[2] == v.bounds@[2].den());
    lemma_by_params(f, v.bounds@[0], args, p);
    lemma_by_params(f, v.bounds@[1], args, p);
    lemma_by_params(f, v.bounds@[2], args, p);
}

/// Every number of the list that the comparing unit asks for is there when the unit starts.
proof fn lemma_all_there(
    d: DeploymentData,
    st: PlanInvocation,
    uc: (int, int),
    port: int,
    at: ListPlace,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        0 <= uc.0 < uc.1 < st.units.len(),
        0 <= port < unit_contract(d, st.plan as int, uc.1).inputs@.len(),
        at.0 == unit_contract(d, st.plan as int, uc.1).inputs@[port].view.den(),
        at.0.rank == at.0.bounds.len(),
        plain_at(st.args, at),
        asked_whole(
            d.plans@[st.plan as int].frame.params@,
            unit_contract(d, st.plan as int, uc.1),
            port,
        ),
        vals_quiet(d.den(), st.plan, st.args, uc.0 + 1, uc.1 + 1, stores_of(at)),
    ensures
        word_there(entry(st.units[uc.1]), st.args, at),
{
    reveal(asked_whole);
    let (q, c, dd) = (st.plan as int, uc.1, d.den());
    let (k, f) = (unit_contract(d, q, c), d.plans@[q].frame);
    assert(q < d.plans@.len() && st.units.len() == d.plans@[q].units@.len() && args_ok(
        dd,
        st.plan,
        st.args,
    )) by {
        reveal(ran);
        lemma_plan_den(d, st.plan);
    }
    lemma_unit_den(d, st.plan, c);
    let (j, i, x) = choose|j: int, i: int, x: WordData|
        0 <= j < k.events@.len() && 0 <= i < k.events@[j].int_pre@.len() && #[trigger] reads_each(
            f.params@,
            #[trigger] k.events@[j].int_pre@[i],
            k.inputs@[port].view,
            x,
        );
    assert(k.den().events.len() == k.events@.len() && k.den().events[j].int_pre == asserts_den(
        k.events@[j].int_pre@,
    )) by {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    lemma_unit_joins(dd, st, c);
    lemma_event_ran(dd, st, c, 0);
    lemma_event_ran(dd, st, c, j);
    let m = st.units[c].events[j].m0;
    let a = k.events@[j].int_pre@[i];
    assert(asserts_den(k.events@[j].int_pre@)[i] == a.den());
    assert(int_fact_holds(m, st.args, a.den()));
    lemma_frame_params(dd, st.plan, st.args, f);
    assert(at.0.bounds == linears_den(k.inputs@[port].view.bounds@)) by {
        reveal(ViewData::den);
    }
    lemma_one_there(f.params@, a, k.inputs@[port].view, x, (m, st.args, at.2));
    lemma_left_to_start(dd, st, uc, j, at);
}

/// The list `o` of unit `u` and its copy `g` in unit `c`: the places in the data that a lemma
/// speaks of.
type ListCopy = (int, int, int, int);

/// The copies of a unit are exact for the item of place `p`, if the first bound of the place's box
/// is the number of items.
pub(crate) proof fn lemma_item_copied(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    c: int,
    rows: Linear,
    p: Point,
)
    requires
        ran(d, st),
        0 <= c < st.units.len(),
        meets_frame(contract_of(d, st.plan, c), cx, st.units[c]),
        contract_of(d, st.plan, c).items == (Affine { linear: rows, words: Seq::empty() }),
        params_only(rows),
        p.len() > 0 && (eval_linear(st.args, p, rows) matches Some(n) && 0 <= p[0] < n),
    ensures
        copies_exact(cx, contract_of(d, st.plan, c), st.units[c], p[0]),
{
    let (k, ev) = (contract_of(d, st.plan, c), st.units[c]);
    lemma_unit_joins(d, st, c);
    lemma_event_ran(d, st, c, 0);
    lemma_params_only(st.args, Seq::empty(), p, rows);
    assert(sum_words(entry(ev), st.args, Seq::empty(), k.items.words, 0) == Some(0int));
    assert(all_int_pre(k, ev)) by {
        assert forall|j: int| 0 <= j < k.events.len() implies ints_hold(
            #[trigger] k.events[j].int_pre,
            ev.events[j].m0,
            ev.args,
        ) by {
            lemma_event_ran(d, st, c, j);
        }
    }
    reveal(meets_frame);
}

/// **What the comparing unit's copy has when it ends is what the deciding unit left**, number by
/// number.
proof fn lemma_copied_list_matches(
    cx: CodecEnv,
    d: DeploymentData,
    st: PlanInvocation,
    whole: Seq<bool>,
    at: ListCopy,
    p: Point,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        0 <= at.0 && at.2 < st.units.len(),
        0 <= at.1 < unit_contract(d, st.plan as int, at.0).outputs@.len(),
        copy_of(d, st.plan as int, at.0, at.1, at.2, at.3),
        plain_list(unit_contract(d, st.plan as int, at.0).outputs@[at.1].view, whole),
        numbers_alone(cx, unit_contract(d, st.plan as int, at.0).outputs@[at.1].view.den().codec),
        unit_contract(d, st.plan as int, at.2).outputs@[at.3].view.cells@.len() == 1,
        meets_frame(contract_of(d.den(), st.plan, at.2), cx, st.units[at.2]),
        in_box(
            st.args,
            p,
            unit_contract(d, st.plan as int, at.0).outputs@[at.1].view.den().rank,
            unit_contract(d, st.plan as int, at.0).outputs@[at.1].view.den().bounds,
        ),
    ensures
        number_at(
            cx,
            exit(st.units[at.2]),
            st.args,
            unit_contract(d, st.plan as int, at.2).outputs@[at.3].view.den(),
            p,
        ) == number_at(
            cx,
            exit(st.units[at.0]),
            st.args,
            unit_contract(d, st.plan as int, at.0).outputs@[at.1].view.den(),
            p,
        ),
{
    let (u, o, c, g) = at;
    let (q, dd, args) = (st.plan as int, d.den(), st.args);
    let (from, to, f) = (unit_contract(d, q, u), unit_contract(d, q, c), d.plans@[q].frame);
    assert(q < d.plans@.len() && st.units.len() == d.plans@[q].units@.len() && args_ok(
        dd,
        st.plan,
        args,
    )) by {
        reveal(ran);
        lemma_plan_den(d, st.plan);
    }
    reveal(copy_of);
    let i = to.outputs@[g].source->Input_0 as int;
    let t = d.plans@[q].units@[c].binding.inputs@[i];
    let (l, v, w) = (
        from.outputs@[o].view.den(),
        to.inputs@[i].view.den(),
        to.outputs@[g].view.den(),
    );
    lemma_unit_den(d, st.plan, c);
    lemma_output_den(to, g);
    lemma_input_den(to, i);
    let (k, ev) = (to.den(), st.units[c]);
    assert(contract_of(dd, st.plan, c) == k);
    assert(l.guards.len() == 0 && l.cells.len() == 1 && w.cells.len() == 1 && l.lane
        == zero_linear()) by {
        reveal(ViewData::den);
    }
    assert(same_read(v, l) && same_places(l, w));
    lemma_box_still(f, to.outputs@[g].view);
    lemma_units_disjoint(d, st.plan, u + 1, c + 1, to.inputs@[i].view, t);
    lemma_unit_joins(dd, st, c);
    lemma_event_ran(dd, st, c, 0);
    let m = entry(ev);
    // The list is where the comparing unit finds it.
    let here = (v, t.den(), p);
    lemma_left_to_start(dd, st, (u, c), 0, here);
    lemma_same_number(cx, args, p, (m, v), (exit(st.units[u]), l));
    assert forall|z: Point| #[trigger] in_box(args, z, v.rank, v.bounds) implies number_at(
        cx,
        m,
        args,
        v,
        z,
    ) matches Some(Scalar::Finite(_)) by {
        lemma_all_there(d, st, (u, c), i, (v, t.den(), z));
        lemma_is_number(cx, m, args, v, z);
    }
    let port = k.inputs[i];
    lemma_no_pin();
    assert(w.bounds == linears_den(to.outputs@[g].view.bounds@)) by {
        reveal(ViewData::den);
    }
    assert(w.bounds[0] == to.outputs@[g].view.bounds@[0].den() && w.bounds[1]
        == to.outputs@[g].view.bounds@[1].den());
    assert(port.view == v && port.zero.len() == 0 && port.pin.get() is None && port.members
        == to.inputs@[i].members.den());
    assert(params_only(w.bounds[0]) && still_box(v)) by {
        reveal(still_box);
    }
    assert(plain_port(port));
    assert(k.items.words =~= Seq::empty());
    assert(eval_linear(args, p, w.bounds[0]) is Some);
    lemma_item_copied(cx, dd, st, c, w.bounds[0], p);
    assert(k.outputs[g].source == Operand::Input(i as nat));
    lemma_copied(cx, k, ev, (i, g), p);
}

/// Nothing behind the count writes the copy.
proof fn lemma_stays(d: DeploymentData, st: PlanInvocation, c: int, j: int, g: int)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        0 <= c < st.units.len(),
        0 <= j,
        stays_behind(
            d.plans@[st.plan as int].frame,
            unit_contract(d, st.plan as int, c),
            j,
            g,
            d.plans@[st.plan as int].units@[c].binding.outputs@[g],
        ),
    ensures
        forall|i: int|
            j < i < contract_of(d.den(), st.plan, c).events.len() ==> writes_miss_at(
                #[trigger] contract_of(d.den(), st.plan, c).events[i],
                st.args,
                MemAssert::Stores {
                    view: unit_contract(d, st.plan as int, c).outputs@[g].view.den(),
                    target: d.plans@[st.plan as int].units@[c].binding.outputs@[g].den(),
                },
            ),
{
    reveal(stays_behind);
    let (q, dd) = (st.plan as int, d.den());
    let (k, f) = (unit_contract(d, q, c), d.plans@[q].frame);
    let (v, t) = (k.outputs@[g].view, d.plans@[q].units@[c].binding.outputs@[g]);
    assert(q < d.plans@.len() && st.units.len() == d.plans@[q].units@.len() && args_ok(
        dd,
        st.plan,
        st.args,
    )) by {
        reveal(ran);
        lemma_plan_den(d, st.plan);
    }
    lemma_unit_den(d, st.plan, c);
    assert forall|i: int| j < i < contract_of(dd, st.plan, c).events.len() implies writes_miss_at(
        #[trigger] contract_of(dd, st.plan, c).events[i],
        st.args,
        MemAssert::Stores { view: v.den(), target: t.den() },
    ) by {
        assert(k.den().events.len() == k.events@.len() && k.den().events[i] == k.events@[i].den())
            by {
            reveal(ContractData::den);
        }
        assert(event_misses(f, k.events@[i], v, t));
        lemma_event_misses(dd, st.plan, st.args, f, k.events@[i], v, t);
        lemma_miss_at(
            k.events@[i].den(),
            st.args,
            MemAssert::Stores { view: v.den(), target: t.den() },
        );
    }
}

/// The copies `gg.0` and `gg.1` of comparison `x` are the same when its unit ends, if its count is
/// 0 and nothing behind it writes them.
proof fn lemma_counted_same(
    d: DeploymentData,
    st: PlanInvocation,
    x: ListCount,
    gg: (int, int),
    p: Point,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        x.unit < st.units.len(),
        x.event < unit_contract(d, st.plan as int, x.unit as int).events@.len(),
        stays_behind(
            d.plans@[st.plan as int].frame,
            unit_contract(d, st.plan as int, x.unit as int),
            x.event as int,
            gg.0,
            d.plans@[st.plan as int].units@[x.unit as int].binding.outputs@[gg.0],
        ),
        stays_behind(
            d.plans@[st.plan as int].frame,
            unit_contract(d, st.plan as int, x.unit as int),
            x.event as int,
            gg.1,
            d.plans@[st.plan as int].units@[x.unit as int].binding.outputs@[gg.1],
        ),
        plain_at(st.args, copy_at(d, st, x, gg.0, p)),
        plain_at(st.args, copy_at(d, st, x, gg.1, p)),
        zero_means_same(
            st.args,
            asserts_den(
                unit_contract(d, st.plan as int, x.unit as int).events@[x.event as int].int_post@,
            ),
            x.word.den(),
            copy_at(d, st, x, gg.0, p).0,
            copy_at(d, st, x, gg.1, p).0,
        ),
        word_value(st.units[x.unit as int].events[x.event as int].m1, st.args, seq![], x.word.den())
            == Some(0int),
    ensures
        same_bytes(
            st.args,
            (exit(st.units[x.unit as int]), copy_at(d, st, x, gg.0, p)),
            (exit(st.units[x.unit as int]), copy_at(d, st, x, gg.1, p)),
        ),
{
    let (q, c, j) = (st.plan as int, x.unit as int, x.event as int);
    let k = unit_contract(d, q, c);
    assert(q < d.plans@.len() && st.units.len() == d.plans@[q].units@.len()) by {
        reveal(ran);
        lemma_plan_den(d, st.plan);
    }
    lemma_stays(d, st, c, j, gg.0);
    lemma_stays(d, st, c, j, gg.1);
    lemma_unit_den(d, st.plan, c);
    assert(k.den().events.len() == k.events@.len() && k.den().events[j].int_post == asserts_den(
        k.events@[j].int_post@,
    )) by {
        reveal(ContractData::den);
        reveal(EventData::den);
    }
    lemma_unit_joins(d.den(), st, c);
    lemma_event_ran(d.den(), st, c, 0);
    lemma_same_at_end(
        d.den(),
        st,
        c,
        j,
        x.word.den(),
        (copy_at(d, st, x, gg.0, p), copy_at(d, st, x, gg.1, p)),
    );
}

/// Place `p` of output `g` of the unit of comparison `x`.
spec fn copy_at(
    d: DeploymentData,
    st: PlanInvocation,
    x: ListCount,
    g: int,
    p: Point,
) -> ListPlace {
    let c = x.unit as int;
    (
        unit_contract(d, st.plan as int, c).outputs@[g].view.den(),
        d.plans@[st.plan as int].units@[c].binding.outputs@[g].den(),
        p,
    )
}

/// **Two lists that one comparison compares, and whose count is 0, hold the same numbers** where
/// the deciding unit ends.
proof fn lemma_pair_same(
    cx: CodecEnv,
    d: DeploymentData,
    st: PlanInvocation,
    whole: Seq<bool>,
    uo: (int, int, int),
    x: ListCount,
    p: Point,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        0 <= uo.0 < st.units.len(),
        0 <= uo.1 < unit_contract(d, st.plan as int, uo.0).outputs@.len(),
        0 <= uo.2 < unit_contract(d, st.plan as int, uo.0).outputs@.len(),
        compares(d, st.plan as int, uo.0, uo.1, uo.2, x),
        plain_list(unit_contract(d, st.plan as int, uo.0).outputs@[uo.1].view, whole),
        plain_list(unit_contract(d, st.plan as int, uo.0).outputs@[uo.2].view, whole),
        same_places(
            unit_contract(d, st.plan as int, uo.0).outputs@[uo.1].view.den(),
            unit_contract(d, st.plan as int, uo.0).outputs@[uo.2].view.den(),
        ),
        numbers_alone(cx, unit_contract(d, st.plan as int, uo.0).outputs@[uo.1].view.den().codec),
        meets_frame(contract_of(d.den(), st.plan, x.unit as int), cx, st.units[x.unit as int]),
        word_value(st.units[x.unit as int].events[x.event as int].m1, st.args, seq![], x.word.den())
            == Some(0int),
        in_box(
            st.args,
            p,
            unit_contract(d, st.plan as int, uo.0).outputs@[uo.1].view.den().rank,
            unit_contract(d, st.plan as int, uo.0).outputs@[uo.1].view.den().bounds,
        ),
    ensures
        p.len() == 3,
        number_at(
            cx,
            exit(st.units[uo.0]),
            st.args,
            unit_contract(d, st.plan as int, uo.0).outputs@[uo.1].view.den(),
            p,
        ) == number_at(
            cx,
            exit(st.units[uo.0]),
            st.args,
            unit_contract(d, st.plan as int, uo.0).outputs@[uo.2].view.den(),
            p,
        ),
{
    reveal(compares);
    let (u, o, o2) = uo;
    let (q, dd, args) = (st.plan as int, d.den(), st.args);
    let (c, j) = (x.unit as int, x.event as int);
    let (from, k, f) = (unit_contract(d, q, u), unit_contract(d, q, c), d.plans@[q].frame);
    let ts = d.plans@[q].units@[c].binding.outputs@;
    let (g, g2) = choose|g: int, g2: int| #[trigger]
        copy_of(d, q, u, o, c, g) && #[trigger] copy_of(d, q, u, o2, c, g2) && g < ts.len() && g2
            < ts.len() && k.outputs@[g].view.cells@.len() == 1 && k.outputs@[g2].view.cells@.len()
            == 1 && stays_behind(f, k, j, g, ts[g]) && stays_behind(f, k, j, g2, ts[g2]) && forall|
            args: Args,
        | #[trigger]
            zero_means_same(
                args,
                asserts_den(k.events@[j].int_post@),
                x.word.den(),
                k.outputs@[g].view.den(),
                k.outputs@[g2].view.den(),
            );
    assert(q < d.plans@.len() && st.units.len() == d.plans@[q].units@.len()) by {
        reveal(ran);
        lemma_plan_den(d, st.plan);
    }
    lemma_copied_list_matches(cx, d, st, whole, (u, o, c, g), p);
    lemma_copied_list_matches(cx, d, st, whole, (u, o2, c, g2), p);
    let (v, w) = (k.outputs@[g].view.den(), k.outputs@[g2].view.den());
    let l = from.outputs@[o].view.den();
    reveal(copy_of);
    assert(l.guards.len() == 0 && v.cells.len() == 1 && w.cells.len() == 1 && v.bounds.len() == 3)
        by {
        reveal(ViewData::den);
    }
    assert(same_places(l, v) && same_places(from.outputs@[o2].view.den(), w));
    lemma_counted_same(d, st, x, (g, g2), p);
    lemma_same_number(cx, args, p, (exit(st.units[c]), v), (exit(st.units[c]), w));
}

// ---------------------------------------------------------------- What the core calls a decision
// on two devices
/// Where an output touches a buffer for the core, it has a cell there in the data, on that buffer's
/// device.
proof fn lemma_touch(f: FrameData, k: ContractData, o: int, x: BufferId) -> (i: int)
    requires
        outputs_listed(f, k),
        0 <= o < k.outputs@.len(),
        touches(k.den().outputs[o].view, x),
    ensures
        0 <= i < places_in(k.outputs@[o].view),
        buffer_device(f.den(), x) == DeviceId(
            cell_device(f, place_of(k.outputs@[o].view, i)) as nat,
        ),
{
    reveal(outputs_listed);
    lemma_output_den(k, o);
    let v = k.outputs@[o].view;
    let vd = v.den();
    assert(vd.cells == cells_den(v.cells@) && vd.write_units == cells_den(v.write_units@)) by {
        reveal(ViewData::den);
    }
    let i = if cells_in(vd.write_units, x) {
        let n = choose|n: int|
            0 <= n < vd.write_units.len() && (#[trigger] vd.write_units[n]).buffer == x;
        assert(vd.write_units[n] == v.write_units@[n].den());
        n
    } else {
        let n = choose|n: int| 0 <= n < vd.cells.len() && (#[trigger] vd.cells[n]).buffer == x;
        assert(vd.cells[n] == v.cells@[n].den());
        assert(place_of(v, v.write_units@.len() + n) == v.cells@[n]);
        v.write_units@.len() + n
    };
    let b = place_of(v, i).buffer;
    assert(x == BufferId(b.0 as nat));
    lemma_device(f, b);
    i
}

/// Two outputs on two devices are of a unit that works on two, so the plan compared each of its
/// decisions.
proof fn lemma_among(
    d: DeploymentData,
    q: int,
    u: int,
    b: int,
    two: ((int, BufferId), (int, BufferId)),
)
    requires
        outputs_listed(d.plans@[q].frame, unit_contract(d, q, u)),
        0 <= two.0.0 < unit_contract(d, q, u).outputs@.len(),
        0 <= two.1.0 < unit_contract(d, q, u).outputs@.len(),
        unit_contract(d, q, u).den().outputs[two.0.0].source is Body,
        unit_contract(d, q, u).den().outputs[two.1.0].source is Body,
        touches(unit_contract(d, q, u).den().outputs[two.0.0].view, two.0.1),
        touches(unit_contract(d, q, u).den().outputs[two.1.0].view, two.1.1),
        buffer_device(d.plans@[q].frame.den(), two.0.1) != buffer_device(
            d.plans@[q].frame.den(),
            two.1.1,
        ),
        0 <= b < unit_contract(d, q, u).body@.len(),
        kind_of(optimized_graph(d.den()), unit_contract(d, q, u).den().body[b].op) == Some(
            OpKind::Discrete,
        ),
    ensures
        decided_among(d, d.plans@[q].frame, unit_contract(d, q, u), b),
        exists|on: u64| #[trigger]
            works_on(d.plans@[q].frame, unit_contract(d, q, u), on) && buffer_device(
                d.plans@[q].frame.den(),
                two.0.1,
            ) == DeviceId(on as nat),
{
    let (f, k) = (d.plans@[q].frame, unit_contract(d, q, u));
    let ((o, x), (o2, y)) = two;
    let i = lemma_touch(f, k, o, x);
    let i2 = lemma_touch(f, k, o2, y);
    lemma_output_den(k, o);
    lemma_output_den(k, o2);
    let (a, a2) = (
        cell_device(f, place_of(k.outputs@[o].view, i)),
        cell_device(f, place_of(k.outputs@[o2].view, i2)),
    );
    assert(works_on(f, k, a) && works_on(f, k, a2)) by {
        reveal(works_on);
    }
    assert(is_decision(d, k, b)) by {
        lemma_derive_fields(d.den().reference_graph, d.den().cert);
        reveal(GraphData::den);
        assert(k.den().body[b] == k.body@[b].den()) by {
            reveal(ContractData::den);
        }
        let op = k.body@[b].op;
        assert(d.reference_graph.kinds@[op as int].den() == OpKind::Discrete);
    }
    reveal(decided_among);
}

/// What the caller proves of the two lists that a check of a plan is given.
#[verifier::opaque]
pub open spec fn said_rightly(sem: Sem, said: LibrarySaid) -> bool {
    &&& forall|c: int|
        0 <= c < said.whole@.len() && #[trigger] said.whole@[c] ==> numbers_alone(
            sem.codecs,
            CodecId(c as nat),
        )
    &&& forall|o: int|
        0 <= o < said.sure@.len() && #[trigger] said.sure@[o] ==> leaves_nothing_open(
            sem,
            OpId(o as nat),
        )
}

/// Every unit of the record left what its contract says of its bytes and its copies.
#[verifier::opaque]
pub open spec fn units_meet_frame(sem: Sem, d: Deployment, st: PlanInvocation) -> bool {
    forall|u: int|
        0 <= u < st.units.len() ==> meets_frame(
            #[trigger] contract_of(d, st.plan, u),
            sem.codecs,
            st.units[u],
        )
}

/// Outputs `o` and `o2` of unit `u` store a decision that may differ on two devices: then one
/// comparison has both.
proof fn lemma_pair_compared(
    sem: Sem,
    d: DeploymentData,
    q: int,
    u: int,
    said: LibrarySaid,
    cs: Seq<ListCount>,
    oo: (int, int),
) -> (r: (int, int))
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        plan_compared(d, q, said, cs),
        said_rightly(sem, said),
        0 <= oo.0 < unit_contract(d, q, u).den().outputs.len(),
        0 <= oo.1 < unit_contract(d, q, u).den().outputs.len(),
        one_decision_on_two(
            sem,
            d.plans@[q].frame.den(),
            optimized_graph(d.den()),
            unit_contract(d, q, u).den(),
            oo.0,
            oo.1,
        ),
    ensures
        0 <= r.1 < cs.len(),
        stores_body(unit_contract(d, q, u), oo.0, r.0),
        stores_body(unit_contract(d, q, u), oo.1, r.0),
        decision_compared(d, q, u, r.0, said.whole@, cs[r.1]),
{
    let (f, k, g) = (d.plans@[q].frame, unit_contract(d, q, u), optimized_graph(d.den()));
    let (kd, fd) = (k.den(), f.den());
    let (o, o2) = oo;
    reveal(one_decision_on_two);
    assert(kd.outputs.len() == k.outputs@.len() && kd.body.len() == k.body@.len()) by {
        reveal(ContractData::den);
    }
    lemma_output_den(k, o);
    lemma_output_den(k, o2);
    let b = kd.outputs[o].source->Body_0 as int;
    let (x, y) = choose|x: BufferId, y: BufferId| #[trigger]
        touches(kd.outputs[o].view, x) && #[trigger] touches(kd.outputs[o2].view, y)
            && buffer_device(fd, x) != buffer_device(fd, y);
    assert(outputs_listed(f, k)) by {
        reveal(plan_compared);
    }
    lemma_among(d, q, u, b, ((o, x), (o2, y)));
    assert(decision_done(d, q, u, b, said, cs)) by {
        reveal(plan_compared);
    }
    reveal(decision_done);
    if answer_is_one(f, k, b, said.sure@) {
        assert(leaves_nothing_open(sem, OpId(k.body@[b].op as nat))) by {
            reveal(answer_is_one);
            reveal(said_rightly);
            assert(said.sure@[k.body@[b].op as int]);
        }
        lemma_one_right_answer(sem, f, k, b, said.sure@);
    }
    (
        b,
        choose|i: int|
            0 <= i < cs.len() && #[trigger] decision_compared(d, q, u, b, said.whole@, cs[i]),
    )
}

/// The unit keeps each decision on each device that computes with it, in lists with the same
/// places.
proof fn lemma_unit_stores(
    sem: Sem,
    d: DeploymentData,
    q: int,
    u: int,
    said: LibrarySaid,
    cs: Seq<ListCount>,
)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        plan_compared(d, q, said, cs),
        said_rightly(sem, said),
    ensures
        decisions_stored(
            sem,
            d.plans@[q].frame.den(),
            optimized_graph(d.den()),
            unit_contract(d, q, u).den(),
        ),
{
    let (f, k, g) = (d.plans@[q].frame, unit_contract(d, q, u), optimized_graph(d.den()));
    let (kd, fd) = (k.den(), f.den());
    assert(kd.outputs.len() == k.outputs@.len() && kd.body.len() == k.body@.len()) by {
        reveal(ContractData::den);
    }
    assert(outputs_listed(f, k)) by {
        reveal(plan_compared);
    }
    assert forall|o: int, o2: int, b: int, x: BufferId, y: BufferId| #[trigger]
        stores_from(g, kd, o, b, x) && #[trigger] stores_from(g, kd, o2, b, y) && buffer_device(
            fd,
            x,
        ) != buffer_device(fd, y) implies stores_node_on(fd, kd, b, buffer_device(fd, x)) by {
        lemma_among(d, q, u, b, ((o, x), (o2, y)));
        assert(decision_done(d, q, u, b, said, cs)) by {
            reveal(plan_compared);
        }
        let on = choose|on: u64| #[trigger]
            works_on(f, k, on) && buffer_device(fd, x) == DeviceId(on as nat);
        assert(stored_on(f, k, b, on)) by {
            reveal(decision_done);
            reveal(stored_where_it_works);
        }
        lemma_stored_on(f, k, b, on);
    }
    assert forall|o: int, o2: int|
        0 <= o < kd.outputs.len() && 0 <= o2 < kd.outputs.len() && #[trigger] one_decision_on_two(
            sem,
            fd,
            g,
            kd,
            o,
            o2,
        ) implies kd.outputs[o].view.rank == kd.outputs[o2].view.rank && kd.outputs[o].view.bounds
        == kd.outputs[o2].view.bounds && (exists|x: BufferId| #[trigger]
        lies_in(kd.outputs[o].view, x)) && exists|y: BufferId| #[trigger]
        lies_in(kd.outputs[o2].view, y) by {
        let (b, i) = lemma_pair_compared(sem, d, q, u, said, cs, (o, o2));
        reveal(decision_compared);
        assert(stores_body(k, o, b) && stores_body(k, o2, b));
        assert(plain_list(k.outputs@[o].view, said.whole@) && plain_list(
            k.outputs@[o2].view,
            said.whole@,
        ));
        lemma_output_den(k, o);
        lemma_output_den(k, o2);
        lemma_list_lies(k.outputs@[o].view, said.whole@);
        lemma_list_lies(k.outputs@[o2].view, said.whole@);
        let (v, v2) = (kd.outputs[o].view, kd.outputs[o2].view);
        assert(v == k.outputs@[o].view.den() && v2 == k.outputs@[o2].view.den());
        assert(same_places(v, v2));
        assert(lies_in(v, BufferId(k.outputs@[o].view.cells@[0].buffer.0 as nat)));
        assert(lies_in(v2, BufferId(k.outputs@[o2].view.cells@[0].buffer.0 as nat)));
    }
    reveal(decisions_stored);
}

/// A plain list lies in one buffer.
proof fn lemma_list_lies(v: ViewData, whole: Seq<bool>)
    requires
        plain_list(v, whole),
    ensures
        lies_in(v.den(), BufferId(v.cells@[0].buffer.0 as nat)),
{
    reveal(lies_in);
    reveal(ViewData::den);
}

/// A value that the data stores on a device is stored there for the core.
proof fn lemma_stored_on(f: FrameData, k: ContractData, b: int, on: u64)
    requires
        outputs_listed(f, k),
        stored_on(f, k, b, on),
    ensures
        stores_node_on(f.den(), k.den(), b, DeviceId(on as nat)),
{
    reveal(stored_on);
    reveal(outputs_listed);
    let (o, i) = choose|o: int, i: int|
        #![trigger place_of(k.outputs@[o].view, i)]
        stores_body(k, o, b) && 0 <= i < places_in(k.outputs@[o].view) && cell_device(
            f,
            place_of(k.outputs@[o].view, i),
        ) == on;
    let v = k.outputs@[o].view;
    lemma_output_den(k, o);
    let z = place_of(v, i).buffer;
    let x = BufferId(z.0 as nat);
    lemma_device(f, z);
    assert(touches(v.den(), x)) by {
        reveal(ViewData::den);
        if i < v.write_units@.len() {
            assert(v.den().write_units[i] == v.write_units@[i].den());
        } else {
            assert(v.den().cells[i - v.write_units@.len()] == v.cells@[i
                - v.write_units@.len()].den());
        }
    }
    reveal(stores_node_on);
    assert(touches(k.den().outputs[o].view, x));
}

/// Outputs `uo.1` and `uo.2` of unit `uo.0`, which store one decision on two devices, hold the same
/// number at place `p`.
proof fn lemma_stored_same(
    sem: Sem,
    d: DeploymentData,
    st: PlanInvocation,
    uo: (int, int, int),
    said: LibrarySaid,
    cs: Seq<ListCount>,
    p: Point,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        0 <= uo.0 < st.units.len() == d.plans@[st.plan as int].units@.len(),
        st.plan < d.plans@.len(),
        plan_compared(d, st.plan as int, said, cs),
        said_rightly(sem, said),
        units_meet_frame(sem, d.den(), st),
        counts_are_zero(st, cs),
        0 <= uo.1 < unit_contract(d, st.plan as int, uo.0).den().outputs.len(),
        0 <= uo.2 < unit_contract(d, st.plan as int, uo.0).den().outputs.len(),
        one_decision_on_two(
            sem,
            d.plans@[st.plan as int].frame.den(),
            optimized_graph(d.den()),
            unit_contract(d, st.plan as int, uo.0).den(),
            uo.1,
            uo.2,
        ),
        in_box(
            st.args,
            p,
            unit_contract(d, st.plan as int, uo.0).den().outputs[uo.1].view.rank,
            unit_contract(d, st.plan as int, uo.0).den().outputs[uo.1].view.bounds,
        ),
    ensures
        p.len() == 3,
        unit_contract(d, st.plan as int, uo.0).den().outputs[uo.1].view.rank == unit_contract(
            d,
            st.plan as int,
            uo.0,
        ).den().outputs[uo.2].view.rank,
        view_scalar(
            sem.codecs,
            exit(st.units[uo.0]),
            st.args,
            unit_contract(d, st.plan as int, uo.0).den().outputs[uo.1].view,
            p,
        ) == view_scalar(
            sem.codecs,
            exit(st.units[uo.0]),
            st.args,
            unit_contract(d, st.plan as int, uo.0).den().outputs[uo.2].view,
            p,
        ),
{
    let (u, o, o2) = uo;
    let (q, dd) = (st.plan as int, d.den());
    let k = unit_contract(d, q, u);
    assert(k.den().outputs.len() == k.outputs@.len()) by {
        reveal(ContractData::den);
    }
    let (b, n) = lemma_pair_compared(sem, d, q, u, said, cs, (o, o2));
    lemma_output_den(k, o);
    lemma_output_den(k, o2);
    let x = cs[n];
    reveal(decision_compared);
    assert(stores_body(k, o, b) && stores_body(k, o2, b));
    let v = k.outputs@[o].view;
    assert(plain_list(v, said.whole@) && plain_list(k.outputs@[o2].view, said.whole@));
    assert(numbers_alone(sem.codecs, v.den().codec)) by {
        reveal(said_rightly);
        reveal(ViewData::den);
        assert(said.whole@[v.codec as int]);
    }
    assert(x.unit < st.units.len()) by {
        reveal(compares);
    }
    assert(meets_frame(
        contract_of(dd, st.plan, x.unit as int),
        sem.codecs,
        st.units[x.unit as int],
    )) by {
        reveal(units_meet_frame);
    }
    assert(word_value(
        st.units[x.unit as int].events[x.event as int].m1,
        st.args,
        seq![],
        x.word.den(),
    ) == Some(0int)) by {
        reveal(counts_are_zero);
    }
    lemma_pair_same(sem.codecs, d, st, said.whole@, (u, o, o2), x, p);
    reveal(number_at);
}

/// Two places of three numbers that agree in each are one.
proof fn lemma_one_place(p: Point, p2: Point)
    requires
        p.len() == 3 && p2.len() == 3 && p[0] == p2[0] && p[1] == p2[1] && p[2] == p2[2],
    ensures
        p2 == p,
{
    assert(p2 =~= p);
}

/// The same, as `decisions_match` asks it: of a place of each of the two outputs, for one row and
/// one element.
proof fn lemma_places_same(
    sem: Sem,
    d: DeploymentData,
    st: PlanInvocation,
    uo: (int, int, int),
    said: LibrarySaid,
    cs: Seq<ListCount>,
    ps: (Point, Point),
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        0 <= uo.0 < st.units.len() == d.plans@[st.plan as int].units@.len(),
        st.plan < d.plans@.len(),
        plan_compared(d, st.plan as int, said, cs),
        said_rightly(sem, said),
        units_meet_frame(sem, d.den(), st),
        counts_are_zero(st, cs),
        0 <= uo.1 < unit_contract(d, st.plan as int, uo.0).den().outputs.len(),
        0 <= uo.2 < unit_contract(d, st.plan as int, uo.0).den().outputs.len(),
        one_decision_on_two(
            sem,
            d.plans@[st.plan as int].frame.den(),
            optimized_graph(d.den()),
            unit_contract(d, st.plan as int, uo.0).den(),
            uo.1,
            uo.2,
        ),
        point_ok(
            exit(st.units[uo.0]),
            st.units[uo.0].args,
            unit_contract(d, st.plan as int, uo.0).den().outputs[uo.1].view,
            ps.0,
        ),
        point_ok(
            exit(st.units[uo.0]),
            st.units[uo.0].args,
            unit_contract(d, st.plan as int, uo.0).den().outputs[uo.2].view,
            ps.1,
        ),
        ps.0.len() >= 3 && ps.1.len() >= 3 && ps.0[0] == ps.1[0] && ps.0[1] == ps.1[1] && ps.0[2]
            == ps.1[2],
    ensures
        view_scalar(
            sem.codecs,
            exit(st.units[uo.0]),
            st.units[uo.0].args,
            unit_contract(d, st.plan as int, uo.0).den().outputs[uo.1].view,
            ps.0,
        ) == view_scalar(
            sem.codecs,
            exit(st.units[uo.0]),
            st.units[uo.0].args,
            unit_contract(d, st.plan as int, uo.0).den().outputs[uo.2].view,
            ps.1,
        ),
{
    lemma_unit_joins(d.den(), st, uo.0);
    lemma_stored_same(sem, d, st, uo, said, cs, ps.0);
    lemma_one_place(ps.0, ps.1);
}

/// The devices' copies of the unit's decisions hold the same numbers when it ends.
proof fn lemma_unit_matches(
    sem: Sem,
    d: DeploymentData,
    st: PlanInvocation,
    u: int,
    said: LibrarySaid,
    cs: Seq<ListCount>,
    i: int,
)
    requires
        ran(d.den(), st),
        contracts_named(d, st.plan as int),
        0 <= u < st.units.len(),
        plan_compared(d, st.plan as int, said, cs),
        said_rightly(sem, said),
        units_meet_frame(sem, d.den(), st),
        counts_are_zero(st, cs),
    ensures
        decisions_match(
            sem,
            d.plans@[st.plan as int].frame.den(),
            optimized_graph(d.den()),
            unit_contract(d, st.plan as int, u).den(),
            st.units[u],
            i,
        ),
{
    let (q, dd) = (st.plan as int, d.den());
    let (f, k, g, ev) = (
        d.plans@[q].frame,
        unit_contract(d, q, u),
        optimized_graph(d.den()),
        st.units[u],
    );
    let (kd, fd) = (k.den(), f.den());
    assert(q < d.plans@.len() && st.units.len() == d.plans@[q].units@.len()) by {
        reveal(ran);
        lemma_plan_den(d, st.plan);
    }
    assert forall|o: int, o2: int, p: Point, p2: Point|
        0 <= o < kd.outputs.len() && 0 <= o2 < kd.outputs.len() && one_decision_on_two(
            sem,
            fd,
            g,
            kd,
            o,
            o2,
        ) && #[trigger] point_ok(exit(ev), ev.args, kd.outputs[o].view, p) && #[trigger] point_ok(
            exit(ev),
            ev.args,
            kd.outputs[o2].view,
            p2,
        ) && p.len() >= 3 && p2.len() >= 3 && p[0] == i && p2[0] == i && p[1] == p2[1] && p[2]
            == p2[2] implies view_scalar(sem.codecs, exit(ev), ev.args, kd.outputs[o].view, p)
        == view_scalar(sem.codecs, exit(ev), ev.args, kd.outputs[o2].view, p2) by {
        lemma_places_same(sem, d, st, (u, o, o2), said, cs, (p, p2));
    }
    reveal(decisions_match);
}

/// **A record whose counts are 0 matches: no two devices decided differently in it** (the core's
/// `invocation_decisions_match`). The record is of a plan that `check_plan_compared` passed, it ran
/// as its contracts say, and the two lists that the check was given are right.
pub proof fn lemma_counts_say_match(
    sem: Sem,
    d: DeploymentData,
    st: PlanInvocation,
    said: LibrarySaid,
    cs: Seq<ListCount>,
)
    requires
        invocation_shape_ok(d.den(), st),
        invocation_args_ok(d.den(), st),
        events_physical_ok(d.den(), st),
        events_int_pre(d.den(), st),
        contracts_named(d, st.plan as int),
        plan_compared(d, st.plan as int, said, cs),
        said_rightly(sem, said),
        units_meet_frame(sem, d.den(), st),
        counts_are_zero(st, cs),
    ensures
        invocation_decisions_match(sem, d.den(), st),
{
    let (q, dd) = (st.plan as int, d.den());
    assert(ran(dd, st)) by {
        reveal(ran);
    }
    lemma_plan_den(d, st.plan);
    let (fd, g) = (dd.plans[q].frame, optimized_graph(dd));
    assert forall|u: int| 0 <= u < st.units.len() implies decisions_stored(
        sem,
        fd,
        g,
        #[trigger] contract_of(dd, st.plan, u),
    ) by {
        lemma_unit_den(d, st.plan, u);
        lemma_unit_stores(sem, d, q, u, said, cs);
    }
    assert forall|u: int, i: int| 0 <= u < st.units.len() implies #[trigger] decisions_match(
        sem,
        fd,
        g,
        contract_of(dd, st.plan, u),
        st.units[u],
        i,
    ) by {
        lemma_unit_den(d, st.plan, u);
        lemma_unit_matches(sem, d, st, u, said, cs, i);
    }
    reveal(invocation_decisions_match);
}

} // verus!
