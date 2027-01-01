//! What item isolation asks of an item that goes on from others (`Operand::Carry`,
//! `Operand::Extended`), and why it asks it only where each of them is whole (`item_chain_whole`,
//! coral-spec). No theorem reads this
//! file.
//!
//! - [`lemma_asked_the_same`]: of a call without such an item, and of one in which every live item
//!   is whole, it asks the same as if each item were read alone.
//! - [`lemma_lost_chain`], [`lemma_no_number_after_a_lost_item`]: after a lost item some value is
//!   computed from one that is not there; where each node of the kernel goes on, as in the served
//!   ones, every value is.
//! - [`control_lost_before`]: a right run in which an earlier item failed is refused by the premise
//!   read item by item, and taken by the premise. Such a run, with its numbers: `overflow_before`.
//! - [`control_neighbour_in_a_whole_chain`]: a number that hangs on a neighbour's is refused where
//!   the chain is whole.
//!   [`control_neighbour_beside_taken_items`] is the same for a chain of several items at once.
//! - [`witness_beside_a_lost_item`]: an item with a whole chain is spoken of, whatever failed
//!   beside it.
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::lemma_items_between;
#[cfg(verus_keep_ghost)]
use super::super::run_measure::{lemma_chain_whole_item, lemma_in_own_chain};
#[cfg(verus_keep_ghost)]
use super::{lemma_run_stays, run_meets_assumptions, theorem_one_contract_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    contract_at, gave_at, gives_some, in_item_chain, item_isolation_accepts, item_takes_from,
    item_vals, kernel_items_isolated, kernel_may_compute, kernel_results_allowed,
    launch_digests_of, pinned_gives, placing_of, result_independent_at, same_for_item, stays,
};
use coral_spec::execution::item_isolation::CallItem;
use coral_spec::execution::kernel_contract::{KernelContract, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    Operand, carry_eval, entry, extended_item, item_count, member_count,
};
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::contract_of;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, unit_engine_built};
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{execution_assumptions, kernel_assumption, run_of};
use coral_spec::model::eval::{CodecEnv, Tensor};
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{
    computation, item_chain_whole, item_whole, operand_there, uses_served_relation,
};
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Read item by item
/// The premise at one item, if it were asked of each whole item, whatever became of those that the
/// item goes on from. Nothing assumes it: a right run can break it ([`control_lost_before`]).
pub(super) open(super) spec fn gave_alone_at(
    t: SessionTrace,
    w: Served,
    at: (int, int, int),
) -> bool {
    let (k, u, i) = at;
    let r = read_run(t, w).r;
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && !unit_engine_built(
        t.opened.d,
        r,
        k,
        u,
    ) && 0 <= i < item_count(entry(ev), ev.args, c) && item_whole(t.opened.sem.codecs, c, ev, i)
        ==> kernel_may_compute(c, ev.args, entry(ev), i, item_vals(c, ev, i))
}

/// The same of the run.
pub(super) open(super) spec fn results_alone_allowed(t: SessionTrace, w: Served) -> bool {
    contracts_declared(t.opened.d, t.opened.declared) ==> forall|at: (int, int, int)| #[trigger]
        gave_alone_at(t, w, at)
}

/// No operand of the contract is one that goes on from an item before.
spec fn no_carry(c: KernelContract) -> bool {
    forall|b: int, a: int|
        0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() ==> !(
        #[trigger] c.body[b].args[a] is Carry || c.body[b].args[a] is Extended)
}

/// No item of the call failed.
spec fn every_item_whole(cx: CodecEnv, c: KernelContract, ev: UnitEvent) -> bool {
    forall|j: int|
        0 <= j < item_count(entry(ev), ev.args, c) ==> #[trigger] item_whole(cx, c, ev, j)
}

/// The items of a chain lie from the call's first item up to the reader.
proof fn lemma_chain_before(c: KernelContract, args: Args, m: Mem, i: int, j: int)
    requires
        i >= 0 && in_item_chain(c, args, m, i, j),
    ensures
        0 <= j <= i,
    decreases i,
{
    reveal(in_item_chain);
    if j != i {
        let h = choose|h: int|
            0 <= h < i && #[trigger] item_takes_from(c, args, m, i, h) && in_item_chain(
                c,
                args,
                m,
                h,
                j,
            );
        lemma_chain_before(c, args, m, h, j);
    }
}

/// The two ways to read an item are one where the contract has no operand that goes on, and where
/// no item of the call failed.
proof fn lemma_chain_as_alone(cx: CodecEnv, c: KernelContract, ev: UnitEvent, i: int)
    requires
        0 <= i < item_count(entry(ev), ev.args, c),
        no_carry(c) || every_item_whole(cx, c, ev),
    ensures
        item_chain_whole(cx, c, ev, i) == item_whole(cx, c, ev, i),
{
    reveal(in_item_chain);
    if item_chain_whole(cx, c, ev, i) {
        lemma_chain_whole_item(cx, c, ev, i);
    }
    assert forall|j: int| in_item_chain(c, ev.args, entry(ev), i, j) implies 0 <= j <= i && (
    no_carry(c) ==> j == i) by {
        lemma_chain_before(c, ev.args, entry(ev), i, j);
        reveal(item_takes_from);
    }
    reveal(item_chain_whole);
}

/// **Where nothing failed, and for a contract without `Carry`, the premise asks the same as item by
/// item**: the item's chain says nothing more. So of such a call nothing is asked less, and what
/// the theorems say of it, they say as before.
proof fn lemma_asked_the_same(t: SessionTrace, w: Served)
    requires
        forall|k: int, u: int|
            #![trigger read_run(t, w).r.invocations[k].units[u]]
            {
                let r = read_run(t, w).r;
                0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> {
                    let c = contract_of(t.opened.d, r.invocations[k].plan, u);
                    no_carry(c) || every_item_whole(
                        t.opened.sem.codecs,
                        c,
                        r.invocations[k].units[u],
                    )
                }
            },
    ensures
        forall|at: (int, int, int)| #[trigger] gave_at(t, w, at) == gave_alone_at(t, w, at),
        kernel_results_allowed(t, w) == results_alone_allowed(t, w),
{
    let r = read_run(t, w).r;
    assert forall|at: (int, int, int)| #[trigger] gave_at(t, w, at) == gave_alone_at(t, w, at) by {
        let (k, u, i) = at;
        reveal(gave_at);
        if 0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() {
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            if 0 <= i < item_count(entry(ev), ev.args, c) {
                lemma_chain_as_alone(t.opened.sem.codecs, c, ev, i);
            }
        }
    }
    reveal(kernel_results_allowed);
    if kernel_results_allowed(t, w) && contracts_declared(t.opened.d, t.opened.declared) {
        assert forall|at: (int, int, int)| #[trigger] gave_alone_at(t, w, at) by {
            assert(gave_at(t, w, at));
        }
    }
}

// ---------------------------------------------------------------- After a lost item
/// Operand `a` of body node `b` takes, at item `i`, a value of item `h` before it.
spec fn takes_previous(c: KernelContract, ev: UnitEvent, i: int, b: int, a: int, h: int) -> bool {
    0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() && 0 <= h < i
        && match c.body[b].args[a] {
        Operand::Carry { init, cont, .. } => h == i - 1 && (carry_eval(
            entry(ev),
            ev.args,
            c,
            init,
            cont,
            i,
        ) matches Some(v) && v >= 0),
        Operand::Extended { init, count, own, .. } => carry_eval(
            entry(ev),
            ev.args,
            c,
            init,
            count,
            i,
        ) matches Some(n) && carry_eval(entry(ev), ev.args, c, init, own.last, i) matches Some(last)
            && exists|j: int|
            member_count(entry(ev), ev.args, c.inputs[init as int], i) <= j < n && h
                == #[trigger] extended_item(last, own.every, n, j),
        _ => false,
    }
}

/// Extended operand `a` of body node `b` takes, at item `i`, a value of `i` itself.
spec fn takes_own(c: KernelContract, ev: UnitEvent, i: int, b: int, a: int) -> bool {
    c.body[b].args[a] matches Operand::Extended { init, count, own, .. } && carry_eval(
        entry(ev),
        ev.args,
        c,
        init,
        count,
        i,
    ) matches Some(n) && carry_eval(entry(ev), ev.args, c, init, own.last, i) matches Some(last)
        && exists|j: int|
        member_count(entry(ev), ev.args, c.inputs[init as int], i) <= j < n && i
            == #[trigger] extended_item(last, own.every, n, j)
}

/// **After a lost item a value is missing**: item `i` is whole and its chain is not. Then some
/// whole item `x.0` of the chain has a node `x.1` that takes its operand `x.2` from item `x.3`,
/// which is not whole, so it is not there (`operand_there`), and no call vouches for what the node
/// computed.
proof fn lemma_lost_chain(cx: CodecEnv, c: KernelContract, ev: UnitEvent, i: int) -> (x: (
    int,
    int,
    int,
    int,
))
    requires
        i >= 0 && item_whole(cx, c, ev, i) && !item_chain_whole(cx, c, ev, i),
    ensures
        in_item_chain(c, ev.args, entry(ev), i, x.0) && item_whole(cx, c, ev, x.0),
        takes_previous(c, ev, x.0, x.1, x.2, x.3) && !item_whole(cx, c, ev, x.3) && !operand_there(
            cx,
            c,
            ev,
            x.0,
            c.body[x.1].args[x.2],
        ),
    decreases i,
{
    reveal(in_item_chain);
    let (args, m) = (ev.args, entry(ev));
    let h = lemma_lost_behind(cx, c, ev, i);
    if item_whole(cx, c, ev, h) {
        let x = lemma_lost_chain(cx, c, ev, h);
        assert(in_item_chain(c, args, m, i, x.0));
        x
    } else {
        reveal(item_takes_from);
        let (b, a) = choose|b: int, a: int|
            0 <= b < c.body.len() && 0 <= a < c.body[b].args.len()
                && match #[trigger] c.body[b].args[a] {
                Operand::Carry { init, cont, .. } => (carry_eval(
                    m,
                    args,
                    c,
                    init,
                    cont,
                    i,
                ) matches Some(v) && v >= 0) && h == i - 1,
                Operand::Extended { init, count, own, .. } => carry_eval(
                    m,
                    args,
                    c,
                    init,
                    count,
                    i,
                ) matches Some(n) && carry_eval(m, args, c, init, own.last, i) matches Some(last)
                    && exists|j: int|
                    member_count(m, args, c.inputs[init as int], i) <= j < n && h
                        == #[trigger] extended_item(last, own.every, n, j),
                Operand::Input(_) | Operand::Body(_) => false,
            };
        assert(takes_previous(c, ev, i, b, a, h));
        lemma_not_there(cx, c, ev, i, b, a, h);
        (i, b, a, h)
    }
}

/// One of the items that whole item `i` takes a value from: it is not whole, or its own chain is
/// not.
proof fn lemma_lost_behind(cx: CodecEnv, c: KernelContract, ev: UnitEvent, i: int) -> (h: int)
    requires
        item_whole(cx, c, ev, i) && !item_chain_whole(cx, c, ev, i),
    ensures
        0 <= h < i && item_takes_from(c, ev.args, entry(ev), i, h) && !item_chain_whole(
            cx,
            c,
            ev,
            h,
        ),
{
    reveal(in_item_chain);
    let (args, m) = (ev.args, entry(ev));
    reveal(item_chain_whole);
    let j = choose|j: int| in_item_chain(c, args, m, i, j) && !#[trigger] item_whole(cx, c, ev, j);
    choose|h: int|
        0 <= h < i && #[trigger] item_takes_from(c, args, m, i, h) && in_item_chain(
            c,
            args,
            m,
            h,
            j,
        )
}

/// An operand that takes a value of an item that is not whole is not there.
proof fn lemma_not_there(
    cx: CodecEnv,
    c: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
    a: int,
    h: int,
)
    requires
        takes_previous(c, ev, i, b, a, h) && !item_whole(cx, c, ev, h),
    ensures
        !operand_there(cx, c, ev, i, c.body[b].args[a]),
{
    reveal(operand_there);
}

/// Node `b` of item `i` is computed from a value that is not there: one of its operands is not
/// (`operand_there`), or is a value that is itself so computed.
spec fn rests_on_a_lost_item(cx: CodecEnv, c: KernelContract, ev: UnitEvent, i: int, b: int) -> bool
    decreases i, b,
{
    exists|a: int|
        0 <= a < c.body[b].args.len() && {
            ||| !operand_there(cx, c, ev, i, #[trigger] c.body[b].args[a])
            ||| match c.body[b].args[a] {
                Operand::Input(_) => false,
                Operand::Body(b0) => b0 < b && 0 <= b && rests_on_a_lost_item(
                    cx,
                    c,
                    ev,
                    i,
                    b0 as int,
                ),
                Operand::Carry { body, .. } => 0 < i && takes_previous(c, ev, i, b, a, i - 1)
                    && rests_on_a_lost_item(cx, c, ev, i - 1, body as int),
                Operand::Extended { body, .. } => {
                    ||| exists|h: int|
                        0 <= h < i && #[trigger] takes_previous(c, ev, i, b, a, h)
                            && rests_on_a_lost_item(cx, c, ev, h, body as int)
                    ||| body < b && 0 <= b && takes_own(c, ev, i, b, a) && rests_on_a_lost_item(
                        cx,
                        c,
                        ev,
                        i,
                        body as int,
                    )
                },
            }
        }
}

/// Node `b` goes on from item `h` at item `i`: it takes a value of that item, or that of an earlier
/// node that does.
spec fn node_goes_on(c: KernelContract, ev: UnitEvent, i: int, b: int, h: int) -> bool
    decreases b,
{
    exists|a: int|
        0 <= a < c.body[b].args.len() && match #[trigger] c.body[b].args[a] {
            Operand::Input(_) => false,
            Operand::Body(b0) => b0 < b && 0 <= b && node_goes_on(c, ev, i, b0 as int, h),
            Operand::Carry { .. } => takes_previous(c, ev, i, b, a, h),
            Operand::Extended { body, .. } => takes_previous(c, ev, i, b, a, h) || (body < b && 0
                <= b && takes_own(c, ev, i, b, a) && node_goes_on(c, ev, i, body as int, h)),
        }
}

/// If the values that item `i` takes from item `h` are lost, each node of it that goes on from `h`
/// rests on one.
proof fn lemma_node_after(cx: CodecEnv, c: KernelContract, ev: UnitEvent, i: int, b: int, h: int)
    requires
        0 <= h < i && 0 <= b < c.body.len() && node_goes_on(c, ev, i, b, h),
        !item_whole(cx, c, ev, h) || forall|b0: int|
            0 <= b0 < c.body.len() ==> #[trigger] rests_on_a_lost_item(cx, c, ev, h, b0),
    ensures
        rests_on_a_lost_item(cx, c, ev, i, b),
    decreases b,
{
    let a = choose|a: int|
        0 <= a < c.body[b].args.len() && match #[trigger] c.body[b].args[a] {
            Operand::Input(_) => false,
            Operand::Body(b0) => b0 < b && 0 <= b && node_goes_on(c, ev, i, b0 as int, h),
            Operand::Carry { .. } => takes_previous(c, ev, i, b, a, h),
            Operand::Extended { body, .. } => takes_previous(c, ev, i, b, a, h) || (body < b && 0
                <= b && takes_own(c, ev, i, b, a) && node_goes_on(c, ev, i, body as int, h)),
        };
    if operand_there(cx, c, ev, i, c.body[b].args[a]) {
        if takes_previous(c, ev, i, b, a, h) && !item_whole(cx, c, ev, h) {
            lemma_not_there(cx, c, ev, i, b, a, h);
        }
        reveal(operand_there);
        match c.body[b].args[a] {
            Operand::Input(_) => {},
            Operand::Body(b0) => {
                lemma_node_after(cx, c, ev, i, b0 as int, h);
            },
            Operand::Carry { body, .. } => {
                assert(rests_on_a_lost_item(cx, c, ev, i - 1, body as int));
            },
            Operand::Extended { body, .. } => {
                if takes_previous(c, ev, i, b, a, h) {
                    assert(rests_on_a_lost_item(cx, c, ev, h, body as int));
                } else {
                    lemma_node_after(cx, c, ev, i, body as int, h);
                }
            },
        }
    }
}

/// **No number of an item after a lost one stood without it**, where each node of the contract goes
/// on from each item that its item takes from, as in every served contract with `Carry` (the state
/// of a convolution or of a delta rule, and what is read from it): each value of item `i` is
/// computed, node by node, from one that is not there. So the claim spoke of none of them, whether
/// the item is asked for alone or with its chain.
///
/// A step in one kernel is not of this form: the keys of its first layer are computed from the row
/// alone, and the row loses them with the others. Of such a kernel `lemma_lost_chain` says what is
/// missing.
proof fn lemma_no_number_after_a_lost_item(
    cx: CodecEnv,
    c: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
)
    requires
        i >= 0 && item_whole(cx, c, ev, i) && !item_chain_whole(cx, c, ev, i),
        0 <= b < c.body.len(),
        forall|g: int, h: int, n: int|
            0 <= h < g <= i && 0 <= n < c.body.len() && item_takes_from(c, ev.args, entry(ev), g, h)
                ==> #[trigger] node_goes_on(c, ev, g, n, h),
    ensures
        rests_on_a_lost_item(cx, c, ev, i, b),
    decreases i,
{
    let h = lemma_lost_behind(cx, c, ev, i);
    if item_whole(cx, c, ev, h) {
        assert forall|b0: int| 0 <= b0 < c.body.len() implies #[trigger] rests_on_a_lost_item(
            cx,
            c,
            ev,
            h,
            b0,
        ) by {
            lemma_no_number_after_a_lost_item(cx, c, ev, h, b0);
        }
    }
    assert(node_goes_on(c, ev, i, b, h));
    lemma_node_after(cx, c, ev, i, b, h);
}

// ---------------------------------------------------------------- Controls
/// Control: **a right run in which an earlier item of the chain failed.** Item `j` is not whole: it
/// failed after it had stored numbers that the next one takes. Item `i` goes on from it and is
/// whole. The code gives nothing for `i`, since it gives nothing where a result of an item that `i`
/// goes on from is no finite number (`pinned_gives`). Read item by item, the premise is false of
/// this run; the premise as it stands asks nothing of `i`.
pub(super) proof fn control_lost_before(t: SessionTrace, w: Served, at: (int, int, int), j: int)
    requires
        contracts_declared(t.opened.d, t.opened.declared),
        ({
            let (r, (k, u, i)) = (read_run(t, w).r, at);
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            &&& 0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
                && !unit_engine_built(t.opened.d, r, k, u)
            &&& 0 <= i < item_count(entry(ev), ev.args, c) && item_whole(
                t.opened.sem.codecs,
                c,
                ev,
                i,
            )
            &&& in_item_chain(c, ev.args, entry(ev), i, j) && !item_whole(
                t.opened.sem.codecs,
                c,
                ev,
                j,
            )
            &&& !kernel_may_compute(c, ev.args, entry(ev), i, item_vals(c, ev, i))
        }),
    ensures
        !results_alone_allowed(t, w),
        gave_at(t, w, at),
{
    reveal(in_item_chain);
    assert(!gave_alone_at(t, w, at));
    reveal(gave_at);
    reveal(item_chain_whole);
}

/// Control: **another request's number in an item whose chain is whole.** The call at `at` computed
/// a number for its item, and the item and those that it goes on from are whole (`computation`).
/// From `m2`, which is the same for the item, so that another request's items alone hold other
/// numbers there, the kernel gives something and not this. Then the premise is false of the session
/// or of its run.
proof fn control_neighbour_in_a_whole_chain(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
    m2: Mem,
)
    requires
        release_claim(t) && run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ),
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) matches Some(x)
            && !uses_served_relation(t, x.0),
        ({
            let st = read_run(t, w).r.invocations[at.0];
            let (c, ev) = (contract_of(t.opened.d, st.plan, at.1), st.units[at.1]);
            let g = pinned_gives(launch_digests_of(c));
            &&& same_for_item(
                t.opened.sem.codecs,
                c,
                ev.args,
                entry(ev),
                m2,
                placing_of(t.opened, contract_at(t, w, at)),
                at.2,
            )
            &&& gives_some(g, c, ev.args, m2, at.2) && !g(
                c,
                ev.args,
                m2,
                at.2,
                item_vals(c, ev, at.2),
            )
        }),
    ensures
        !(kernel_items_isolated(t) && kernel_results_allowed(t, w)),
{
    if kernel_items_isolated(t) && kernel_results_allowed(t, w) {
        assert(run_meets_assumptions(t, w)) by {
            reveal(run_meets_assumptions);
        }
        super::lemma_computed_declared(t, w, at);
        reveal(kernel_items_isolated);
        lemma_run_stays(t, w, at);
        let st = read_run(t, w).r.invocations[at.0];
        let (c, ev) = (contract_of(t.opened.d, st.plan, at.1), st.units[at.1]);
        let r = CallItem { c, args: ev.args, m: entry(ev), i: at.2 };
        assert(r.c == c && r.args == ev.args && r.m == entry(ev) && r.i == at.2);
        assert(same_for_item(
            t.opened.sem.codecs,
            r.c,
            r.args,
            r.m,
            m2,
            placing_of(t.opened, contract_at(t, w, at)),
            r.i,
        ));
        reveal(result_independent_at);
        reveal(stays);
        assert(false);
    }
}

/// Control: **the same where the item takes values of several items before it**
/// (`Operand::Extended`): operand `x.1` of body node `x.0` takes the value of item `h`, such as the
/// key of an earlier row of the request. That item is whole, and another request's number in item
/// `at.2` is refused.
proof fn control_neighbour_beside_taken_items(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
    m2: Mem,
    x: (int, int),
    h: int,
)
    requires
        release_claim(t) && run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ),
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) matches Some(x)
            && !uses_served_relation(t, x.0),
        ({
            let st = read_run(t, w).r.invocations[at.0];
            let (c, ev) = (contract_of(t.opened.d, st.plan, at.1), st.units[at.1]);
            let g = pinned_gives(launch_digests_of(c));
            &&& takes_previous(c, ev, at.2, x.0, x.1, h) && c.body[x.0].args[x.1] is Extended
            &&& same_for_item(
                t.opened.sem.codecs,
                c,
                ev.args,
                entry(ev),
                m2,
                placing_of(t.opened, contract_at(t, w, at)),
                at.2,
            )
            &&& gives_some(g, c, ev.args, m2, at.2) && !g(
                c,
                ev.args,
                m2,
                at.2,
                item_vals(c, ev, at.2),
            )
        }),
    ensures
        ({
            let st = read_run(t, w).r.invocations[at.0];
            item_whole(
                t.opened.sem.codecs,
                contract_of(t.opened.d, st.plan, at.1),
                st.units[at.1],
                h,
            )
        }),
        !(kernel_items_isolated(t) && kernel_results_allowed(t, w)),
{
    reveal(in_item_chain);
    let st = read_run(t, w).r.invocations[at.0];
    let (c, ev) = (contract_of(t.opened.d, st.plan, at.1), st.units[at.1]);
    assert(item_chain_whole(t.opened.sem.codecs, c, ev, at.2)) by {
        reveal(computation);
    }
    assert(item_takes_from(c, ev.args, entry(ev), at.2, h)) by {
        reveal(item_takes_from);
    }
    lemma_in_own_chain(c, ev.args, entry(ev), h);
    assert(in_item_chain(c, ev.args, entry(ev), at.2, h));
    reveal(item_chain_whole);
    control_neighbour_in_a_whole_chain(t, w, at, m2);
}

/// Operand `o` names a port or a body node that the contract has.
spec fn names_own(c: KernelContract, o: Operand) -> bool {
    match o {
        Operand::Input(p) => p < c.inputs.len(),
        Operand::Body(b) => b < c.body.len(),
        Operand::Carry { init, body, .. } => init < c.inputs.len() && body < c.body.len(),
        Operand::Extended { init, body, .. } => init < c.inputs.len() && body < c.body.len(),
    }
}

/// What operand `o` takes, at item `i`, of items before it is of items that the call has.
spec fn takes_of_the_call(c: KernelContract, ev: UnitEvent, i: int, o: Operand) -> bool {
    match o {
        Operand::Input(_) | Operand::Body(_) => true,
        Operand::Carry { init, cont, .. } => i == 0 ==> !(carry_eval(
            entry(ev),
            ev.args,
            c,
            init,
            cont,
            i,
        ) matches Some(v) && v >= 0),
        Operand::Extended { init, count, own, .. } => match (
            carry_eval(entry(ev), ev.args, c, init, count, i),
            carry_eval(entry(ev), ev.args, c, init, own.last, i),
        ) {
            (Some(n), Some(last)) => {
                let had = member_count(entry(ev), ev.args, c.inputs[init as int], i);
                had < n ==> 0 <= extended_item(last, own.every, n, had) && last <= i
            },
            _ => false,
        },
    }
}

/// An item that an operand takes a value from is whole where the chain of the reader is.
proof fn lemma_taken_is_whole(
    cx: CodecEnv,
    c: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
    a: int,
    h: int,
)
    requires
        item_chain_whole(cx, c, ev, i) && takes_previous(c, ev, i, b, a, h),
    ensures
        item_whole(cx, c, ev, h),
{
    reveal(in_item_chain);
    assert(item_takes_from(c, ev.args, entry(ev), i, h)) by {
        reveal(item_takes_from);
    }
    lemma_in_own_chain(c, ev.args, entry(ev), h);
    assert(in_item_chain(c, ev.args, entry(ev), i, h));
    reveal(item_chain_whole);
}

/// An operand that names what the contract has, and takes only from items of the call, is there
/// where the item's chain is whole.
proof fn lemma_there_in_a_whole_chain(
    cx: CodecEnv,
    c: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
    a: int,
)
    requires
        0 <= i && 0 <= b < c.body.len() && 0 <= a < c.body[b].args.len(),
        item_chain_whole(cx, c, ev, i) && names_own(c, c.body[b].args[a]),
        takes_of_the_call(c, ev, i, c.body[b].args[a]),
    ensures
        operand_there(cx, c, ev, i, c.body[b].args[a]),
{
    reveal(operand_there);
    match c.body[b].args[a] {
        Operand::Extended { init, count, own, .. } => {
            let n = carry_eval(entry(ev), ev.args, c, init, count, i)->Some_0;
            let last = carry_eval(entry(ev), ev.args, c, init, own.last, i)->Some_0;
            let had = member_count(entry(ev), ev.args, c.inputs[init as int], i);
            lemma_chain_whole_item(cx, c, ev, i);
            assert forall|j: int| had <= j < n implies {
                &&& 0 <= #[trigger] extended_item(last, own.every, n, j)
                &&& item_whole(cx, c, ev, extended_item(last, own.every, n, j))
            } by {
                let h = extended_item(last, own.every, n, j);
                lemma_items_between(last, own.every, n, had, j);
                if h < i {
                    lemma_taken_is_whole(cx, c, ev, i, b, a, h);
                }
            }
        },
        Operand::Carry { init, cont, .. } => {
            if carry_eval(entry(ev), ev.args, c, init, cont, i) matches Some(v) && v >= 0 {
                lemma_taken_is_whole(cx, c, ev, i, b, a, i - 1);
            }
        },
        _ => {},
    }
}

/// Witness: **what failed beside an item takes nothing from it.** Item `lost` of the call is not
/// whole, and item `at.2`, which does not go on from it, has a whole chain. The call vouches for
/// what it computed for that item, and the measure item by item takes it: the theorem speaks of it.
proof fn witness_beside_a_lost_item(t: SessionTrace, w: Served, at: (int, int, int, int), lost: int)
    requires
        release_claim(t) && run_of(t, w) && execution_assumptions(t, w.r) && kernel_assumption(
            t,
            w.r,
        ),
        kernel_items_isolated(t) && kernel_results_allowed(t, w),
        ({
            let (r, (k, u, i, b)) = (read_run(t, w).r, at);
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[k].plan, u),
                r.invocations[k].units[u],
            );
            &&& 0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
            &&& 0 <= i < item_count(entry(ev), ev.args, c) && item_chain_whole(
                t.opened.sem.codecs,
                c,
                ev,
                i,
            )
            &&& !item_whole(t.opened.sem.codecs, c, ev, lost)
            &&& 0 <= b < c.body.len() && !uses_served_relation(t, c.body[b].op)
            &&& forall|a: int|
                0 <= a < c.body[b].args.len() ==> names_own(c, #[trigger] c.body[b].args[a])
            &&& forall|a: int|
                0 <= a < c.body[b].args.len() ==> takes_of_the_call(
                    c,
                    ev,
                    i,
                    #[trigger] c.body[b].args[a],
                )
        }),
    ensures
        ({
            let r = read_run(t, w).r;
            let (c, ev) = (
                contract_of(t.opened.d, r.invocations[at.0].plan, at.1),
                r.invocations[at.0].units[at.1],
            );
            &&& !in_item_chain(c, ev.args, entry(ev), at.2, lost)
            &&& computation(t.opened.sem.codecs, t.opened.d, r, at) matches Some(x)
                && item_isolation_accepts(t, w)(x.0, x.1, x.2)
        }),
{
    reveal(in_item_chain);
    let (cx, r, (k, u, i, b)) = (t.opened.sem.codecs, read_run(t, w).r, at);
    let (c, ev) = (contract_of(t.opened.d, r.invocations[k].plan, u), r.invocations[k].units[u]);
    assert(!in_item_chain(c, ev.args, entry(ev), i, lost)) by {
        reveal(item_chain_whole);
    }
    assert forall|a: int| 0 <= a < c.body[b].args.len() implies operand_there(
        cx,
        c,
        ev,
        i,
        #[trigger] c.body[b].args[a],
    ) by {
        lemma_there_in_a_whole_chain(cx, c, ev, i, b, a);
    }
    assert(computation(cx, t.opened.d, r, at) is Some) by {
        reveal(computation);
    }
    let x: (OpId, Seq<Seq<Tensor>>, Tensor) = computation(cx, t.opened.d, r, at)->Some_0;
    assert(x.0 == c.body[b].op) by {
        reveal(computation);
    }
    assert(run_meets_assumptions(t, w)) by {
        reveal(run_meets_assumptions);
    }
    super::lemma_computed_declared(t, w, at);
    reveal(kernel_items_isolated);
    theorem_one_contract_apart(t, w, at);
}

} // verus!
