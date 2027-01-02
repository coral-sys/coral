//! **Unified two-parameter S4 negative controls and multi-backend instantiations.** No theorem
//! outside this module reads it.
//!
//! Negative controls:
//! - [`control_gives_everything_by`]: an accept-everything giver vacates unified S4 and is refused
//!   by `giver_non_vacuous`.
//! - [`control_empty_on_neighbour_change`]: a giver that drops to `!gives_some` whenever a
//!   neighbour changes passes `stays` and is refused by `stays_without_drop`.
//! - [`control_placing_every_port`]: a `placing_of` naming every port lets a neighbour-leaking
//!   kernel pass `stays` and is refused by `placing_not_all_ports`.
//! - [`control_swapped_quantifier`]: the swapped-quantifier property (`each_alone_has_one`) accepts
//!   a neighbour-leaking kernel that unified `stays` refuses.
//! - [`control_unnamed_read_leak`]: any byte in `fixed_unnamed_reads` is held fixed by `needs`,
//!   allowing a kernel reading it to pass `stays`, and is flagged by `!no_fixed_unnamed_reads`; a
//!   clean contract with all read bytes accounted for satisfies `no_fixed_unnamed_reads`.
//!
//! Instantiations:
//! - [`witness_gpu_release_isolated`]: GPU specialization `(pinned_giver(), gpu_placing(t.opened))`
//!   recovers `theorem_release_items_isolated`.
//! - [`witness_sorted_experts_placing`]: sorted-experts specialization with non-empty `places`
//!   holding chosen experts fixed while leaving hidden inputs free (`placing_not_all_ports`).
//! - [`witness_compiled_device_release_isolated`]: compiled-device specialization with a set-valued
//!   program-text giver (supporting `{+0.0, -0.0}` / rounding sets, or exact `singleton_gives`)
//!   plus pinned kernels and `empty_placing()`, wired end-to-end into
//!   `theorem_release_items_isolated_by`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    Giver, Placing, contract_items_isolated_by, empty_placing, gave_at_by, gpu_placing,
    item_isolation_accepts_by, items_isolated_by, lemma_gpu_is_unified_s4,
    lemma_set_text_gives_stays, lemma_stays_without_drop_implies_stays, pinned_giver,
    results_allowed_by, set_gives, stays_without_drop, theorem_release_items_isolated_by,
};
#[cfg(verus_keep_ghost)]
use super::{
    fails_unless_five, holds_two, item_of_two, lemma_two_bounds, lemma_two_byte,
    lemma_two_cells_there, lemma_two_needs, lemma_two_same, lemma_two_taken, lemma_two_terms,
    nothing_places, number_at_item, one_value, takes_the_other, two_args, two_item_call,
};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::miss::{byte_codecs, item_byte_addr, item_byte_view};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    CallItem, Gives, all_ports, gives_some, in_item_chain, item_isolation_accepts,
    kernel_items_isolated, kernel_results_allowed, launch_digests_of, needs, others_cells,
    own_cells, pinned_gives, placing_cells, port_cells, run_can_call, same_for_item, stale_cells,
    stays, table_words, unnamed_reads,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ContractId, KernelContract, item_count};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    Addr, Args, Mem, Point, agree_on, cells_bytes, cells_reads, guards_hold, guards_reads, in_box,
    lemma_no_pin, point_ok, view_footprint,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::entry_int_pre_holds;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{SessionTrace, execution_assumptions, kernel_assumption, run_of};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{
    claimed_by_any, fits, judged_by, run_accepts, uses_served_relation,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Control predicates
/// Non-triviality of `places` for contract `c`: at least one input port of `c` is NOT held fixed as
/// a placing port (refuses a `placing_of` that names every port).
#[verifier::opaque]
spec fn placing_not_all_ports(c: KernelContract, places: ISet<int>) -> bool {
    exists|p: int| 0 <= p < c.inputs.len() && !places.contains(p)
}

/// Non-triviality of a giver: it does not accept every result for every memory and item (refuses
/// an accept-everything giver).
#[verifier::opaque]
spec fn giver_non_vacuous(g: Gives) -> bool {
    exists|c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        !(#[trigger] g(c, args, m, i, vals))
}

/// The unnamed-read bytes that `needs` holds fixed: neither any live item's input port nor any
/// declared stale cell of a non-placing port. On GPUs this surfaces workspace/scratch buffers not
/// surely written earlier and guarded-out or unported read regions.
#[verifier::opaque]
spec fn fixed_unnamed_reads(c: KernelContract, args: Args, m: Mem, places: ISet<int>) -> ISet<
    Addr,
> {
    unnamed_reads(c, args, m).difference(stale_cells(c, args, m, places))
}

/// Every byte a launch may read at entry is accounted for as a live item's input cell, a declared
/// stale cell (which may vary in `same_for_item`), or surely written by an earlier event of the
/// call.
spec fn no_fixed_unnamed_reads(c: KernelContract, args: Args, m: Mem, places: ISet<int>) -> bool {
    fixed_unnamed_reads(c, args, m, places) =~= ISet::empty()
}

// ---------------------------------------------------------------- Negative control 1: accept-all
/// The degenerate giver that accepts every result for every memory and item.
spec fn accept_all_gives() -> Gives {
    |_c: KernelContract, _args: Args, _m: Mem, _i: int, _vals: IMap<(int, int), Tensor>| true
}

spec fn accept_all_giver() -> Giver {
    |_at: (nat, ContractId), _c: KernelContract| accept_all_gives()
}

/// Control 1: **refuse an accept-everything giver.** Under `accept_all_giver()`, both halves of
/// unified S4 hold vacuously for every session and run, so the measure collapses to `run_accepts`
/// on non-`Discrete` device ops; `giver_non_vacuous` refuses `accept_all_gives()`.
proof fn control_gives_everything_by(
    t: SessionTrace,
    w: Served,
    places: Placing,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
)
    requires
        claimed_by_any(t) && release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r) && !uses_served_relation(t, op),
    ensures
        items_isolated_by(t, accept_all_giver(), places),
        results_allowed_by(t, w, accept_all_giver()),
        item_isolation_accepts_by(t, w, accept_all_giver(), places)(op, ins, x) == run_accepts(
            t,
            w,
        )(op, ins, x),
        !giver_non_vacuous(accept_all_gives()),
{
    let g = accept_all_giver();
    assert(items_isolated_by(t, g, places)) by {
        reveal(items_isolated_by);
        assert forall|at: (nat, ContractId)| #[trigger]
            t.opened.declared.contains(at) implies contract_items_isolated_by(t, g, places, at) by {
            reveal(contract_items_isolated_by);
            reveal(run_can_call);
            reveal(stays);
        }
    }
    assert(results_allowed_by(t, w, g)) by {
        reveal(results_allowed_by);
        assert forall|at: (int, int, int)| #[trigger] gave_at_by(t, w, g, at) by {
            reveal(gave_at_by);
        }
    }
    assert(!giver_non_vacuous(accept_all_gives())) by {
        reveal(giver_non_vacuous);
    }
    theorem_release_items_isolated_by(t, w, g, places);
}

// ---------------------------------------------------------------- Negative control 2: !gives_some
/// Control 2: **contrast `stays` with optional drop-free `stays_without_drop`.** Existing `stays`
/// deliberately allows a kernel to return nothing (`!gives_some`) when a neighbour changes (for
/// example, a neighbour-induced NaN/overflow drop), and unified S4 does not require the stronger
/// drop-free form. `fails_unless_five()` gives 5 beside 5 and nothing beside any other neighbour
/// value: it passes `stays`, fails `gives_some` on the neighbour change 5 -> 6, and is refused by
/// `stays_without_drop`.
proof fn control_empty_on_neighbour_change()
    ensures
        stays(
            byte_codecs(),
            fails_unless_five(),
            nothing_places(),
            item_of_two(2, 0),
            one_value(0, 5real),
        ),
        same_for_item(
            byte_codecs(),
            two_item_call(2, 0),
            two_args(),
            holds_two(3, 5),
            holds_two(3, 6),
            nothing_places(),
            0,
        ),
        !gives_some(fails_unless_five(), two_item_call(2, 0), two_args(), holds_two(3, 6), 0),
        !stays_without_drop(
            byte_codecs(),
            fails_unless_five(),
            nothing_places(),
            item_of_two(2, 0),
            one_value(0, 5real),
        ),
{
    let (cx, g, c, args, m, m2) = (
        byte_codecs(),
        fails_unless_five(),
        two_item_call(2, 0),
        two_args(),
        holds_two(3, 5),
        holds_two(3, 6),
    );
    lemma_two_needs(m, 2, 0, 0);
    lemma_two_same((3, 5), (3, 6), 2, 0, 0);
    assert(number_at_item(m, 1) == 5real && number_at_item(m2, 1) == 6real);
    assert(stays(cx, g, nothing_places(), item_of_two(2, 0), one_value(0, 5real))) by {
        reveal(gives_some);
        reveal(stays);
        reveal(entry_int_pre_holds);
    }
    assert(!gives_some(g, c, args, m2, 0)) by {
        reveal(gives_some);
    }
    assert(!stays_without_drop(cx, g, nothing_places(), item_of_two(2, 0), one_value(0, 5real)))
        by {
        let r = item_of_two(2, 0);
        assert(r.c == c && r.args == args && r.m == m && r.i == 0);
        assert(same_for_item(cx, r.c, r.args, r.m, m2, nothing_places(), r.i));
        assert(!g(r.c, r.args, m2, r.i, one_value(0, 5real)));
        reveal(stays_without_drop);
    }
}

// ---------------------------------------------------------------- Negative control 3: all ports
/// Control 3: **refuse `placing_of` naming every port.** Naming all ports of `two_item_call(2, 0)`
/// makes `stays` accept the neighbour-leaking kernel `takes_the_other()`, and is refused by
/// `placing_not_all_ports`. Restricting `places` to `nothing_places()` passes
/// `placing_not_all_ports` and causes `stays` to refuse `takes_the_other()`.
proof fn control_placing_every_port()
    ensures
        stays(
            byte_codecs(),
            takes_the_other(),
            all_ports(two_item_call(2, 0)),
            item_of_two(2, 0),
            one_value(0, 5real),
        ),
        !placing_not_all_ports(two_item_call(2, 0), all_ports(two_item_call(2, 0))),
        placing_not_all_ports(two_item_call(2, 0), nothing_places()),
        !stays(
            byte_codecs(),
            takes_the_other(),
            nothing_places(),
            item_of_two(2, 0),
            one_value(0, 5real),
        ),
{
    let (cx, g, c, args, m) = (
        byte_codecs(),
        takes_the_other(),
        two_item_call(2, 0),
        two_args(),
        holds_two(3, 5),
    );
    lemma_two_taken(2);
    assert(c.inputs.len() == 1);
    assert(0 <= 0int < c.inputs.len() && !nothing_places().contains(0int));
    assert(placing_not_all_ports(c, nothing_places())) by {
        reveal(placing_not_all_ports);
    }
    assert(!placing_not_all_ports(c, all_ports(c))) by {
        reveal(placing_not_all_ports);
    }
    assert(stays(cx, g, all_ports(c), item_of_two(2, 0), one_value(0, 5real))) by {
        reveal(stays);
        reveal(entry_int_pre_holds);
        assert forall|m2: Mem| #[trigger]
            same_for_item(cx, c, args, m, m2, all_ports(c), 0) implies g(
            c,
            args,
            m2,
            0,
            one_value(0, 5real),
        ) by {
            reveal(same_for_item);
            lemma_two_needs(m, 2, 0, 0);
            assert(m.bytes.contains_key(item_byte_addr(1)) && m2.bytes[item_byte_addr(1)]
                == m.bytes[item_byte_addr(1)]);
        }
    }
}

// ---------------------------------------------------------------- Negative control 4: quantifier
/// The swapped-quantifier trap (`each_alone_has_one`): for each memory `m2` separately, there
/// exists a function `f` of item `r.i`'s own number that produces `vals2`. Because `f` is chosen
/// inside `forall m2`, a constant function per `m2` makes this hold trivially even when the kernel
/// leaks a neighbour's input.
spec fn each_alone_has_one(cx: CodecEnv, g: Gives, places: ISet<int>, r: CallItem) -> bool {
    forall|m2: Mem, vals2: IMap<(int, int), Tensor>|
        same_for_item(cx, r.c, r.args, r.m, m2, places, r.i) && (#[trigger] g(
            r.c,
            r.args,
            m2,
            r.i,
            vals2,
        )) ==> exists|f: spec_fn(Tensor) -> IMap<(int, int), Tensor>| #[trigger]
            f(seq![number_at_item(m2, r.i)]) == vals2
}

/// Constant per-memory witness for [`control_swapped_quantifier`].
#[verifier::opaque]
spec fn const_vals(vals2: IMap<(int, int), Tensor>) -> spec_fn(Tensor) -> IMap<(int, int), Tensor> {
    |_own: Tensor| vals2
}

/// Control 4: **refuse a swapped-quantifier giver (`each_alone_has_one`).** The neighbour-leaking
/// kernel `takes_the_other()` satisfies `each_alone_has_one`, whereas unified `stays` (which fixes
/// the giver and result before quantifying over all `m2`) refuses it.
proof fn control_swapped_quantifier()
    ensures
        each_alone_has_one(byte_codecs(), takes_the_other(), nothing_places(), item_of_two(2, 0)),
        !stays(
            byte_codecs(),
            takes_the_other(),
            nothing_places(),
            item_of_two(2, 0),
            one_value(0, 5real),
        ),
{
    lemma_two_taken(2);
    let r = item_of_two(2, 0);
    assert forall|m2: Mem, vals2: IMap<(int, int), Tensor>|
        same_for_item(byte_codecs(), r.c, r.args, r.m, m2, nothing_places(), r.i) && (
        #[trigger] takes_the_other()(r.c, r.args, m2, r.i, vals2)) implies exists|
        f: spec_fn(Tensor) -> IMap<(int, int), Tensor>,
    | #[trigger]
        f(seq![number_at_item(m2, r.i)]) == vals2 by {
        let f = const_vals(vals2);
        assert(f(seq![number_at_item(m2, r.i)]) == vals2) by {
            reveal(const_vals);
        }
    }
}

// ---------------------------------------------------------------- Audit control 5: unnamed_reads
/// A kernel that outputs whatever byte stands at an unported address `x`.
spec fn leaks_unnamed_byte(x: Addr) -> Gives {
    |_c: KernelContract, _args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        vals == one_value(i, m.bytes[x] as int as real)
}

/// Audit control 5: **the exact boundary of GPU `unnamed_reads`.**
/// For any contract/call where some address `x` belongs to `fixed_unnamed_reads` (read by a
/// launch, not surely written earlier, not in any live item's input port, and not a declared
/// stale cell), `no_fixed_unnamed_reads` flags it (`!no_fixed_unnamed_reads`), while `needs`
/// holds `x` fixed so even a kernel leaking `m.bytes[x]` passes `stays_without_drop` and `stays`.
proof fn control_unnamed_read_leak(
    cx: CodecEnv,
    c: KernelContract,
    args: Args,
    m: Mem,
    places: ISet<int>,
    i: int,
    x: Addr,
)
    requires
        c.events.len() > 0 && entry_int_pre_holds(c, args, m),
        m.bytes.contains_key(x),
        fixed_unnamed_reads(c, args, m, places).contains(x),
    ensures
        !no_fixed_unnamed_reads(c, args, m, places),
        stays_without_drop(
            cx,
            leaks_unnamed_byte(x),
            places,
            CallItem { c, args, m, i },
            one_value(i, m.bytes[x] as int as real),
        ),
        stays(
            cx,
            leaks_unnamed_byte(x),
            places,
            CallItem { c, args, m, i },
            one_value(i, m.bytes[x] as int as real),
        ),
{
    assert(!no_fixed_unnamed_reads(c, args, m, places)) by {
        assert(fixed_unnamed_reads(c, args, m, places).contains(x));
        assert(!ISet::<Addr>::empty().contains(x));
    }
    assert(needs(c, args, m, places, i).contains(x)) by {
        reveal(fixed_unnamed_reads);
        reveal(unnamed_reads);
        reveal(table_words);
        reveal(others_cells);
        reveal(needs);
        assert(unnamed_reads(c, args, m).contains(x));
        assert(!stale_cells(c, args, m, places).contains(x));
        assert(!others_cells(c, args, m, places, i).contains(x)) by {
            if others_cells(c, args, m, places, i).contains(x) {
                let j = choose|j: int|
                    0 <= j < item_count(m, args, c) && !in_item_chain(c, args, m, i, j)
                        && #[trigger] port_cells(
                        c,
                        args,
                        m,
                        all_ports(c).difference(places),
                        j,
                    ).contains(x);
                assert(port_cells(c, args, m, all_ports(c), j).contains(x)) by {
                    reveal(port_cells);
                }
            }
        }
    }
    let vals = one_value(i, m.bytes[x] as int as real);
    let r = CallItem { c, args, m, i };
    assert(stays_without_drop(cx, leaks_unnamed_byte(x), places, r, vals)) by {
        reveal(stays_without_drop);
        assert forall|m2: Mem| #[trigger]
            same_for_item(cx, c, args, m, m2, places, i) implies leaks_unnamed_byte(x)(
            c,
            args,
            m2,
            i,
            vals,
        ) by {
            reveal(same_for_item);
            assert(m2.bytes[x] == m.bytes[x]);
        }
    }
    lemma_stays_without_drop_implies_stays(cx, leaks_unnamed_byte(x), places, r, vals);
}

/// Every byte in `item_byte_view()`'s footprint belongs to one of the two live items' input ports.
proof fn lemma_two_read_is_port_cell(m0: Mem, y: Addr)
    requires
        view_footprint(m0, two_args(), item_byte_view()).contains(y),
    ensures
        exists|j: int|
            0 <= j < 2 && #[trigger] port_cells(
                two_item_call(2, 0),
                two_args(),
                m0,
                all_ports(two_item_call(2, 0)),
                j,
            ).contains(y),
{
    let (c0, a0, v) = (two_item_call(2, 0), two_args(), item_byte_view());
    lemma_no_pin();
    let pt = choose|pt: Point| #[trigger]
        in_box(a0, pt, v.rank, v.bounds) && (guards_reads(a0, pt, v.guards).contains(y)
            || cells_reads(a0, pt, v.cells).contains(y) || cells_reads(
            a0,
            pt,
            v.write_units,
        ).contains(y) || (guards_hold(m0, a0, pt, v.guards) && cells_bytes(
            m0,
            a0,
            pt,
            v.cells,
        ).contains(y)));
    assert(!guards_reads(a0, pt, v.guards).contains(y));
    assert(!cells_reads(a0, pt, v.cells).contains(y));
    assert(!cells_reads(a0, pt, v.write_units).contains(y));
    assert(point_ok(m0, a0, v, pt));
    lemma_two_bounds(m0, 2, pt);
    let j = pt[0];
    assert(pt =~= seq![j, 0int, 0int]);
    lemma_two_byte(m0, j, y);
    assert(all_ports(c0).contains(0int));
    lemma_two_cells_there(m0, 2, all_ports(c0), j, 0);
}

/// Clean-contract companion to [`control_unnamed_read_leak`]: when every byte a launch reads
/// belongs to a live item's input port (such as `two_item_call(2, 0)`), `no_fixed_unnamed_reads`
/// holds.
proof fn witness_clean_contract_no_unnamed_reads()
    ensures
        no_fixed_unnamed_reads(two_item_call(2, 0), two_args(), holds_two(3, 5), nothing_places()),
{
    let (c0, a0, m0) = (two_item_call(2, 0), two_args(), holds_two(3, 5));
    lemma_two_terms(m0, 2, 0, 0);
    reveal(fixed_unnamed_reads);
    reveal(unnamed_reads);
    assert forall|y: Addr| !fixed_unnamed_reads(c0, a0, m0, nothing_places()).contains(y) by {
        if unnamed_reads(c0, a0, m0).contains(y) {
            assert(c0.events.len() == 1 && c0.events[0].reads.len() == 1 && c0.events[0].reads[0]
                == item_byte_view());
            lemma_two_read_is_port_cell(m0, y);
        }
    }
}

// ---------------------------------------------------------------- Instantiation 1: GPU
/// Instantiation 1 (GPU): `(pinned_giver(), gpu_placing(t.opened))` recovers the GPU release
/// theorem identically.
proof fn witness_gpu_release_isolated(t: SessionTrace, w: Served)
    requires
        claimed_by_any(t) && release_claim(t),
    ensures
        fits(t, item_isolation_accepts(t, w)) && release_claim(
            judged_by(t, item_isolation_accepts(t, w)),
        ),
        run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
            && kernel_items_isolated(t) && kernel_results_allowed(t, w) ==> forall|
            op: OpId,
            ins: Seq<Seq<Tensor>>,
            x: Tensor,
        |
            !uses_served_relation(t, op) ==> #[trigger] item_isolation_accepts(t, w)(op, ins, x)
                == run_accepts(t, w)(op, ins, x),
{
    theorem_release_items_isolated_by(t, w, pinned_giver(), gpu_placing(t.opened));
    assert forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor| #[trigger]
        item_isolation_accepts(t, w)(op, ins, x) == item_isolation_accepts_by(
            t,
            w,
            pinned_giver(),
            gpu_placing(t.opened),
        )(op, ins, x) by {
        lemma_gpu_is_unified_s4(t, w, op, ins, x);
    }
    assert(item_isolation_accepts(t, w) =~= item_isolation_accepts_by(
        t,
        w,
        pinned_giver(),
        gpu_placing(t.opened),
    ));
    if run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(t, w.r)
        && kernel_items_isolated(t) && kernel_results_allowed(t, w) {
        lemma_gpu_is_unified_s4(t, w, OpId(0), Seq::empty(), Seq::empty());
    }
}

// ---------------------------------------------------------------- Instantiation 2: Sorted experts
/// Instantiation 2 (Sorted experts): a two-port contract (port 0 = hidden activations, port 1 =
/// chosen experts) with `places = {1}` passes `placing_not_all_ports` (port 0 stays free) and
/// satisfies `stays_without_drop` / `stays` for any sorted-experts kernel whose rounding depends on
/// item `i`'s own cells plus all items' chosen-expert placing cells.
proof fn witness_sorted_experts_placing(
    cx: CodecEnv,
    c: KernelContract,
    args: Args,
    m: Mem,
    i: int,
    f: spec_fn(KernelContract, Args, Mem, int) -> ISet<IMap<(int, int), Tensor>>,
    vals: IMap<(int, int), Tensor>,
)
    requires
        c.inputs.len() == 2,
        c.events.len() > 0 && entry_int_pre_holds(c, args, m),
        set_gives(f)(c, args, m, i, vals),
        ({
            let places = ISet::<int>::empty().insert(1int);
            let allowed = own_cells(c, args, m, i).union(placing_cells(c, args, m, places));
            forall|m2: Mem|
                m2.bytes.dom() == m.bytes.dom() && agree_on(m, m2, allowed) ==> #[trigger] f(
                    c,
                    args,
                    m2,
                    i,
                ) == f(c, args, m, i)
        }),
    ensures
        ({
            let places = ISet::<int>::empty().insert(1int);
            &&& placing_not_all_ports(c, places)
            &&& stays_without_drop(cx, set_gives(f), places, CallItem { c, args, m, i }, vals)
            &&& stays(cx, set_gives(f), places, CallItem { c, args, m, i }, vals)
        }),
{
    let places = ISet::<int>::empty().insert(1int);
    assert(0 <= 0int < c.inputs.len() && !places.contains(0int));
    assert(placing_not_all_ports(c, places)) by {
        reveal(placing_not_all_ports);
    }
    let allowed = own_cells(c, args, m, i).union(placing_cells(c, args, m, places));
    assert(allowed.subset_of(needs(c, args, m, places, i))) by {
        reveal(needs);
    }
    assert forall|m2: Mem|
        m2.bytes.dom() == m.bytes.dom() && agree_on(
            m,
            m2,
            needs(c, args, m, places, i),
        ) implies #[trigger] f(c, args, m2, i) == f(c, args, m, i) by {
        assert(agree_on(m, m2, allowed));
    }
    lemma_set_text_gives_stays(cx, f, places, CallItem { c, args, m, i }, vals);
}

// ---------------------------------------------------------------- Instantiation 3: Compiled device
/// A compiled-device giver: uses a set-valued checked program-text function (`set_gives`, allowing
/// `{+0.0, -0.0}` and rounding sets) for compiled text contracts, and falls back to digest-keyed
/// `pinned_gives` for pinned kernel contracts inside the program.
spec fn compiled_device_giver(
    is_pinned: spec_fn((nat, ContractId)) -> bool,
    text_fn: spec_fn((nat, ContractId), KernelContract, Args, Mem, int) -> ISet<
        IMap<(int, int), Tensor>,
    >,
) -> Giver {
    |at: (nat, ContractId), c: KernelContract|
        if is_pinned(at) {
            pinned_gives(launch_digests_of(c))
        } else {
            set_gives(|c2: KernelContract, args: Args, m: Mem, i: int| text_fn(at, c2, args, m, i))
        }
}

/// Instantiation 3 (Compiled-device text + pinned kernels): when every non-pinned declared
/// contract's checked text depends only on `needs` (with `empty_placing()`) and every pinned kernel
/// declared contract satisfies `stays`, unified S4 (`items_isolated_by`) holds and
/// `theorem_release_items_isolated_by` carries per-launch `stays` to the client across overlap and
/// reuse.
proof fn witness_compiled_device_release_isolated(
    t: SessionTrace,
    w: Served,
    is_pinned: spec_fn((nat, ContractId)) -> bool,
    text_fn: spec_fn((nat, ContractId), KernelContract, Args, Mem, int) -> ISet<
        IMap<(int, int), Tensor>,
    >,
)
    requires
        claimed_by_any(t) && release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r),
        results_allowed_by(t, w, compiled_device_giver(is_pinned, text_fn)),
        forall|at: (nat, ContractId)|
            t.opened.declared.contains(at) && is_pinned(at)
                ==> #[trigger] contract_items_isolated_by(
                t,
                compiled_device_giver(is_pinned, text_fn),
                empty_placing(),
                at,
            ),
        forall|at: (nat, ContractId), args: Args, m: Mem, m2: Mem, i: int|
            t.opened.declared.contains(at) && !is_pinned(at) && m2.bytes.dom() == m.bytes.dom()
                && agree_on(m, m2, needs(t.opened.d.contracts[at.1], args, m, ISet::empty(), i))
                ==> #[trigger] text_fn(at, t.opened.d.contracts[at.1], args, m2, i)
                == #[trigger] text_fn(at, t.opened.d.contracts[at.1], args, m, i),
    ensures
        items_isolated_by(t, compiled_device_giver(is_pinned, text_fn), empty_placing()),
        fits(
            t,
            item_isolation_accepts_by(
                t,
                w,
                compiled_device_giver(is_pinned, text_fn),
                empty_placing(),
            ),
        ),
        release_claim(
            judged_by(
                t,
                item_isolation_accepts_by(
                    t,
                    w,
                    compiled_device_giver(is_pinned, text_fn),
                    empty_placing(),
                ),
            ),
        ),
        forall|op: OpId, ins: Seq<Seq<Tensor>>, x: Tensor|
            !uses_served_relation(t, op) ==> #[trigger] item_isolation_accepts_by(
                t,
                w,
                compiled_device_giver(is_pinned, text_fn),
                empty_placing(),
            )(op, ins, x) == run_accepts(t, w)(op, ins, x),
{
    let g = compiled_device_giver(is_pinned, text_fn);
    let p = empty_placing();
    assert(items_isolated_by(t, g, p)) by {
        reveal(items_isolated_by);
        reveal(empty_placing);
        assert forall|at: (nat, ContractId)| #[trigger]
            t.opened.declared.contains(at) implies contract_items_isolated_by(t, g, p, at) by {
            if !is_pinned(at) {
                reveal(contract_items_isolated_by);
                let c = t.opened.d.contracts[at.1];
                let f = |c2: KernelContract, args: Args, m: Mem, i: int|
                    text_fn(at, c2, args, m, i);
                assert(g(at, c) == set_gives(f));
                assert(p(at) == ISet::<int>::empty());
                assert forall|args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
                 #[trigger]
                    g(at, c)(c, args, m, i, vals) && run_can_call(
                        t.opened.d,
                        at,
                        args,
                        m,
                        i,
                    ) implies stays(
                    t.opened.sem.codecs,
                    g(at, c),
                    p(at),
                    CallItem { c, args, m, i },
                    vals,
                ) by {
                    reveal(run_can_call);
                    assert forall|m2: Mem|
                        m2.bytes.dom() == m.bytes.dom() && agree_on(
                            m,
                            m2,
                            needs(c, args, m, ISet::empty(), i),
                        ) implies #[trigger] f(c, args, m2, i) == f(c, args, m, i) by {
                        assert(text_fn(at, c, args, m2, i) == text_fn(at, c, args, m, i));
                    }
                    lemma_set_text_gives_stays(
                        t.opened.sem.codecs,
                        f,
                        ISet::empty(),
                        CallItem { c, args, m, i },
                        vals,
                    );
                }
            }
        }
    }
    theorem_release_items_isolated_by(t, w, g, p);
}

} // verus!
