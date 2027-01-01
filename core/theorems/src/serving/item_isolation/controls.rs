//! Controls of item isolation and of the measure that it gives: kernels that mix the items of one
//! call, and what the premise and the measure say of them. No theorem reads this file.
//!
//! - [`control_takes_the_next_item`]: a number of the run that hangs on a neighbour's is refused by
//!   `item_isolation_accepts`, and accepted by the run's own measure.
//! - [`control_goes_on_from_another_request`]: an item that goes on from another request's is
//!   refused by the binding, and by what is claimed of a call that ran.
//! - [`control_counts_back_over_another_request`]: the same of an item whose extended operand
//!   counts back over an item of another request.
//! - [`control_looks_up_the_next_item`]: the premise is false of a kernel that takes the next
//!   item's whole number; if each item's needs held every input of the call, it would be true of
//!   it.
//! - [`control_takes_a_stale_item`]: the premise is false of a kernel that takes for its own what
//!   an earlier call left in an item past the last one.
//! - [`reads_before_stored`]: a kernel that reads a pool before it stores the step's rows there.
//! - [`control_gives_everything`]: if the pinned code were said to give everything, the premise
//!   would hold and say nothing.
//! - [`witness_a_plan_that_does_not_run_it`]: a right kernel in a plan that never runs it, where
//!   its two buffers lie on the same bytes, and why the premise does not speak of it.
//! - [`witness_a_dead_item_is_not_asked`]: a right kernel that goes over a dead item, too, and why
//!   the premise asks live items alone.
//! - [`witness_rounds_by_place`]: a kernel whose rounding hangs on the item's place and on the size
//!   of the call has it.
#[cfg(verus_keep_ghost)]
use super::{lemma_apart_used, lemma_goes_on_in_own_past, theorem_release_items_isolated};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::miss::{
    constant_affine, byte_codecs, lemma_item_point, lemma_two_item_terms, item_byte_addr,
    two_items_ran, item_byte_view,
};
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::piece::{
    comes_after, lemma_ancestor_is_before, lemma_window_is_past,
};
#[cfg(verus_keep_ghost)]
use crate::execution::run::emissions_explained::window::lemma_ancestor_depth;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::{
    claimed_by_any, computation, computed_in, uses_served_relation, run_accepts,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, bases_aligned, contract_of, plan_unit, writes_apart,
};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::exact_in_rel;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::word_place;
use coral_spec::execution::kernel_contract::{Binding, ContractId, KernelContract, Port, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::port_scalar;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    AtomicEvent, BodyNode, Operand, at_ije, view_index_words, views_index_words, binding_ok,
    carry_eval, carry_members_exact, elem_at, extended_follows, extended_item,
    extended_members_exact, operand_follows, operand_words, elem_point, entry, exit, has_point,
    item_count, item_inputs, item_reads, item_step, member_count, member_len, member_tensor,
    members_exact, out, port, port_tensors,
};
use coral_spec::model::eval::{CodecEnv, Tensor, EvaluationContext};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{ancestor, depth, window_steps, window_top};
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    BufferId, Cell, affine_reads, agree_on, byte_range, cell_bytes, cells_bytes, cells_reads,
    eval_linear, guards_reads, lemma_no_pin, no_pin, pin_reads, point_ok, view_scalar,
};
use coral_spec::execution::memory::{Addr, Args, Mem, Names, Point, View};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{kernel_assumption, run_of, execution_assumptions};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::read_run;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
use coral_spec::execution::session::SessionTrace;
use coral_spec::serving::request::Served;
use coral_spec::execution::item_isolation::{LaunchDigests, Gives, CallItem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    all_ports, launch_digests_of, computed_independently, gave_at, gives_some, in_item_chain,
    item_takes_from, item_vals, item_index_words_all, kernel_items_isolated,
    kernel_results_allowed, launch_reads, kernel_may_compute, needs, invocation_addresses_apart,
    others_cells, own_cells, own_index_words, contract_at, past_the_items, pinned_gives,
    placing_cells, placing_of, plan_runs, port_cells, item_isolation_accepts, item_index_words,
    contract_items_isolated, run_can_call, same_for_item, stale_cells, stale_place, stays,
    result_independent_at, table_words, under_a_value_gone_on_from, unnamed_reads,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::calls_ran::{call_ran, entry_int_pre_holds, inputs_named};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{contracts_declared, evaluation_context_of};
use vstd::prelude::*;

mod reads_before_stored;

verus! {

// ---------------------------------------------------------------- In a run
/// Control: **a kernel that takes the next item's number.** The call at `at` computed `x`, and from
/// `m2`, which is the same for its item, the kernel gives something and not that. No other call
/// computed it from these inputs, and it is not the exact result. So the measure item by item
/// refuses it, while the run's own accepts it; and a kernel like that has no item isolation. No
/// bound of accuracy is named.
proof fn control_takes_the_next_item(
    t: SessionTrace,
    w: Served,
    at: (int, int, int, int),
    m2: Mem,
    c: (OpId, Seq<Seq<Tensor>>, Tensor),
)
    requires
        !uses_served_relation(t, c.0) && (t.opened.sem.policy.exact)(c.0, c.1) != Some(c.2),
        computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, at) == Some(c),
        forall|a: (int, int, int, int)|
            a != at ==> #[trigger] computation(t.opened.sem.codecs, t.opened.d, read_run(t, w).r, a)
                != Some(c),
        ({
            let st = read_run(t, w).r.invocations[at.0];
            let (k, ev) = (contract_of(t.opened.d, st.plan, at.1), st.units[at.1]);
            &&& same_for_item(
                t.opened.sem.codecs,
                k,
                ev.args,
                entry(ev),
                m2,
                placing_of(t.opened, contract_at(t, w, at)),
                at.2,
            )
            &&& gives_some(pinned_gives(launch_digests_of(k)), k, ev.args, m2, at.2)
                && !pinned_gives(launch_digests_of(k))(k, ev.args, m2, at.2, item_vals(k, ev, at.2))
        }),
    ensures
        !item_isolation_accepts(t, w)(c.0, c.1, c.2),
        run_accepts(t, w)(c.0, c.1, c.2),
        ({
            let st = read_run(t, w).r.invocations[at.0];
            let (k, ev) = (contract_of(t.opened.d, st.plan, at.1), st.units[at.1]);
            contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(
                contract_at(t, w, at),
            ) && run_can_call(t.opened.d, contract_at(t, w, at), ev.args, entry(ev), at.2)
                && kernel_may_compute(k, ev.args, entry(ev), at.2, item_vals(k, ev, at.2))
                ==> !kernel_items_isolated(t)
        }),
{
    let st = read_run(t, w).r.invocations[at.0];
    let (k, ev, q) = (
        contract_of(t.opened.d, st.plan, at.1),
        st.units[at.1],
        plan_unit(t.opened.d, st.plan, at.1).contract,
    );
    assert(!stays(
        t.opened.sem.codecs,
        pinned_gives(launch_digests_of(k)),
        placing_of(t.opened, (st.plan, q)),
        CallItem { c: k, args: ev.args, m: entry(ev), i: at.2 },
        item_vals(k, ev, at.2),
    )) by {
        let r = CallItem { c: k, args: ev.args, m: entry(ev), i: at.2 };
        assert(r.c == k && r.args == ev.args && r.m == entry(ev) && r.i == at.2);
        assert(same_for_item(
            t.opened.sem.codecs,
            r.c,
            r.args,
            r.m,
            m2,
            placing_of(t.opened, (st.plan, q)),
            r.i,
        ));
        reveal(stays);
    }
    assert(!result_independent_at(t, w, at)) by {
        reveal(result_independent_at);
    }
    assert(!computed_independently(t, w, c.0, c.1, c.2)) by {
        reveal(computed_independently);
    }
    assert(computed_in(t, w, c.0, c.1, c.2)) by {
        reveal(computed_in);
    }
    reveal(item_isolation_accepts);
    reveal(run_accepts);
    assert(k == t.opened.d.contracts[q] && 0 <= at.2 < item_count(entry(ev), ev.args, k)) by {
        reveal(computation);
    }
    let ran = contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(
        (st.plan, q),
    ) && run_can_call(t.opened.d, (st.plan, q), ev.args, entry(ev), at.2);
    if ran && kernel_may_compute(k, ev.args, entry(ev), at.2, item_vals(k, ev, at.2))
        && kernel_items_isolated(t) {
        assert(contract_items_isolated(t, (st.plan, q))) by {
            reveal(kernel_items_isolated);
        }
        lemma_apart_used(
            t,
            (st.plan, q),
            CallItem { c: k, args: ev.args, m: entry(ev), i: at.2 },
            item_vals(k, ev, at.2),
        );
        assert(false);
    }
}

/// Control: **a kernel of which nothing is said.** If the pinned code were said to give everything,
/// the premise would hold, and the measure would be the run's own: so what the premise is worth is
/// what `pinned_gives` means.
proof fn control_gives_everything(
    t: SessionTrace,
    w: Served,
    op: OpId,
    ins: Seq<Seq<Tensor>>,
    x: Tensor,
)
    requires
        forall|
            code: LaunchDigests,
            c: KernelContract,
            args: Args,
            m: Mem,
            i: int,
            vals: IMap<(int, int), Tensor>,
        | #[trigger]
            pinned_gives(code)(c, args, m, i, vals),
        claimed_by_any(t) && release_claim(t) && run_of(t, w),
        execution_assumptions(t, w.r) && kernel_assumption(t, w.r) && !uses_served_relation(t, op),
        word_place(t.opened).feeds.len() > 0 ==> exact_in_rel(t.opened.sem.policy),
    ensures
        kernel_items_isolated(t) && kernel_results_allowed(t, w),
        item_isolation_accepts(t, w)(op, ins, x) == run_accepts(t, w)(op, ins, x),
{
    assert(kernel_items_isolated(t)) by {
        reveal(kernel_items_isolated);
        reveal(contract_items_isolated);
        reveal(run_can_call);
        reveal(stays);
    }
    assert(kernel_results_allowed(t, w)) by {
        reveal(kernel_results_allowed);
        assert forall|at: (int, int, int)| #[trigger] gave_at(t, w, at) by {
            reveal(gave_at);
            reveal(kernel_may_compute);
        }
    }
    theorem_release_items_isolated(t, w);
}

// ---------------------------------------------------------------- Going on from another request's
// item
/// Control: **a carry across two requests, refused by the binding.** Item `i` goes on from item
/// `j`, whose step is none that its own step comes after. No word on a kernel is asked.
proof fn control_goes_on_from_another_request(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    i: int,
    j: int,
)
    requires
        0 <= i < item_count(entry(ev), ev.args, k) && in_item_chain(k, ev.args, entry(ev), i, j),
        item_step(entry(ev), ev.args, names, b, i) is Some,
        !(item_step(entry(ev), ev.args, names, b, j) matches Some(s) && comes_after(
            w.step_graph,
            item_step(entry(ev), ev.args, names, b, i)->Some_0,
            s,
        )),
    ensures
        !binding_ok(w, k, b, ev.args, names, entry(ev)),
{
    reveal(in_item_chain);
    if binding_ok(w, k, b, ev.args, names, entry(ev)) {
        lemma_goes_on_in_own_past(w, k, b, ev, names, i, j);
    }
}

/// Control: **the same of a call of a run**: operand `x.1` of body node `x.0` of item `i` takes the
/// value of the item before, whose step is none that the step of `i` comes after. What is claimed
/// of a call that ran is false of it, so no trace with such a call has the claim.
proof fn control_ran_on_from_another_request(
    t: SessionTrace,
    w: Served,
    k: int,
    u: int,
    i: int,
    x: (int, int),
)
    requires
        ({
            let (d, r) = (t.opened.d, read_run(t, w).r);
            let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
            let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
            &&& 0 <= i < item_count(entry(ev), ev.args, c) && 0 <= x.0 < c.body.len() && 0 <= x.1
                < c.body[x.0].args.len()
            &&& c.body[x.0].args[x.1] matches Operand::Carry { init, cont, .. } && carry_eval(
                entry(ev),
                ev.args,
                c,
                init,
                cont,
                i,
            ) matches Some(v) && v >= 0
            &&& item_step(entry(ev), ev.args, st.names, b, i) matches Some(s) && !(item_step(
                entry(ev),
                ev.args,
                st.names,
                b,
                i - 1,
            ) matches Some(o) && comes_after(r.step_graph, s, o))
        }),
    ensures
        !call_ran(t.opened.sem, t.opened.d, read_run(t, w).r, k, u),
{
    let (sem, d, r) = (t.opened.sem, t.opened.d, read_run(t, w).r);
    if call_ran(sem, d, r, k, u) {
        let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
        let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
        let world = evaluation_context_of(sem, d, r);
        reveal(call_ran);
        reveal(inputs_named);
        assert(members_exact(world, c, b, ev.args, st.names, entry(ev), i, x.0, x.1));
        reveal(carry_members_exact);
        let s = item_step(entry(ev), ev.args, st.names, b, i)->Some_0;
        let win = world.operator_graph.nodes[b.body_nodes[x.0]].inputs[x.1].window;
        let ws = window_steps(world.step_graph, s, win);
        let reach: nat = depth(world.step_graph, s, win.edge) + 1;
        let n = if let Pick::Ends(size) = win.pick {
            crate::optimization::graph::lemma_end_at(world.step_graph, s, win, size, 0)
        } else {
            (match win.hi {
                Some(h) if h < reach => h,
                _ => reach,
            } - 1) as nat
        };
        assert(ws.len() == 1 && item_step(entry(ev), ev.args, st.names, b, i - 1) == Some(ws[0]));
        lemma_ancestor_depth(world.step_graph, s, win.edge, n);
        assert(ancestor(world.step_graph, s, win.edge, n) == Some(ws[0]));
        lemma_ancestor_is_before(world.step_graph, s, win.edge, n);
        assert(false);
    }
}

/// Control: **an extended operand that counts back over an item of another request, refused by the
/// binding.** Operand `x.1` of body node `x.0` of item `at.0` takes the value of item `at.1`, whose
/// step is none that the step of `at.0` comes after. No word on a kernel is asked.
proof fn control_counts_back_over_another_request(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    at: (int, int),
    x: (int, int),
)
    requires
        0 <= at.0 < item_count(entry(ev), ev.args, k),
        counts_back_over(k, ev, at.0, at.1, x),
        item_step(entry(ev), ev.args, names, b, at.0) is Some,
        !(item_step(entry(ev), ev.args, names, b, at.1) matches Some(s) && comes_after(
            w.step_graph,
            item_step(entry(ev), ev.args, names, b, at.0)->Some_0,
            s,
        )),
    ensures
        !binding_ok(w, k, b, ev.args, names, entry(ev)),
{
    reveal(in_item_chain);
    let (i, h) = at;
    assert(item_takes_from(k, ev.args, entry(ev), i, h)) by {
        reveal(item_takes_from);
        assert(k.body[x.0].args[x.1] is Extended);
    }
    assert(in_item_chain(k, ev.args, entry(ev), h, h));
    assert(in_item_chain(k, ev.args, entry(ev), i, h));
    control_goes_on_from_another_request(w, k, b, ev, names, i, h);
}

/// Operand `x.1` of body node `x.0` is an extended one, and among its members at item `i` is the
/// value of item `h` before it.
spec fn counts_back_over(k: KernelContract, ev: UnitEvent, i: int, h: int, x: (int, int)) -> bool {
    let (m, args) = (entry(ev), ev.args);
    &&& 0 <= x.0 < k.body.len() && 0 <= x.1 < k.body[x.0].args.len() && 0 <= h < i
    &&& k.body[x.0].args[x.1] matches Operand::Extended { init, count, own, .. } && carry_eval(
        m,
        args,
        k,
        init,
        count,
        i,
    ) matches Some(n) && carry_eval(m, args, k, init, own.last, i) matches Some(last) && exists|
        j: int,
    |
        member_count(m, args, k.inputs[init as int], i) <= j < n && h == #[trigger] extended_item(
            last,
            own.every,
            n,
            j,
        )
}

/// Control: **the same of a call of a run.** What is claimed of a call that ran is false of it, so
/// no trace with such a call has the claim. That the operand follows its edge of the graph
/// (`operand_follows`) is a part of the binding that hangs on no run: with it the edge leaves out
/// no step of its range.
proof fn control_ran_back_over_another_request(
    t: SessionTrace,
    w: Served,
    k: int,
    u: int,
    i: int,
    h: int,
    x: (int, int),
)
    requires
        ({
            let (d, r) = (t.opened.d, read_run(t, w).r);
            let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
            let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
            let world = evaluation_context_of(t.opened.sem, d, r);
            &&& 0 <= i < item_count(entry(ev), ev.args, c) && counts_back_over(c, ev, i, h, x)
            &&& operand_follows(world.operator_graph, c, b, x.0, x.1)
            &&& item_step(entry(ev), ev.args, st.names, b, i) matches Some(s) && !(item_step(
                entry(ev),
                ev.args,
                st.names,
                b,
                h,
            ) matches Some(o) && comes_after(r.step_graph, s, o))
        }),
    ensures
        !call_ran(t.opened.sem, t.opened.d, read_run(t, w).r, k, u),
{
    reveal(operand_follows);
    let (sem, d, r) = (t.opened.sem, t.opened.d, read_run(t, w).r);
    if call_ran(sem, d, r, k, u) {
        let (st, ev) = (r.invocations[k], r.invocations[k].units[u]);
        let (c, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
        let world = evaluation_context_of(sem, d, r);
        reveal(call_ran);
        reveal(inputs_named);
        assert(members_exact(world, c, b, ev.args, st.names, entry(ev), i, x.0, x.1));
        reveal(extended_members_exact);
        reveal(extended_follows);
        let (init, own) = (c.body[x.0].args[x.1]->Extended_init, c.body[x.0].args[x.1]->own);
        let s = item_step(entry(ev), ev.args, st.names, b, i)->Some_0;
        let win = world.operator_graph.nodes[b.body_nodes[x.0]].inputs[x.1].window;
        let ws = window_steps(world.step_graph, s, win);
        let n = ws.len() as int;
        let last = carry_eval(entry(ev), ev.args, c, init, own.last, i)->Some_0;
        let j = choose|j: int|
            member_count(entry(ev), ev.args, c.inputs[init as int], i) <= j < n && h
                == #[trigger] extended_item(last, own.every, n, j);
        assert(item_step(entry(ev), ev.args, st.names, b, h) == Some(ws[j]));
        lemma_window_is_past(world.step_graph, s, win, j);
        assert(false);
    }
}

// ---------------------------------------------------------------- One call over two items, of
// which `n` are live
/// The items' view, over `n` of them.
spec fn items_view(n: int) -> View {
    View {
        bounds: seq![
            constant_affine(n).linear,
            constant_affine(1).linear,
            constant_affine(1).linear,
        ],
        ..item_byte_view()
    }
}

/// The same places in buffer `o`.
spec fn into(v: View, o: nat) -> View {
    let cell = Cell { buffer: BufferId(o), ..v.cells[0] };
    View { cells: seq![cell], write_units: seq![cell], ..v }
}

/// A buffer of two items, each with one byte: the item's whole number, such as a word of its text.
/// The call has `n` items, and its one launch goes over both. The kernel computes one number of
/// each item and stores it in its place in buffer `o`: 0 is this very buffer.
spec fn two_item_call(n: int, o: nat) -> KernelContract {
    let e = AtomicEvent {
        launches: Seq::empty(),
        preds: Seq::empty(),
        reads: seq![item_byte_view()],
        writes: seq![into(item_byte_view(), o)],
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    };
    KernelContract {
        events: seq![e],
        items: constant_affine(n),
        inputs: seq![port(items_view(n), constant_affine(1))],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0)], len: constant_affine(1) },
        ],
        outputs: seq![out(into(items_view(n), o), Operand::Body(0))],
    }
}

/// Item `i` is one of the `n` live ones, of two at most.
spec fn live_item(n: int, i: int) -> bool {
    0 <= i < n <= 2
}

/// Its arguments.
spec fn two_args() -> Args {
    two_items_ran(0, 0).args
}

/// Item 0 has `a` and item 1 has `b`.
spec fn holds_two(a: u8, b: u8) -> Mem {
    exit(two_items_ran(a, b))
}

/// Item `i` of the call with `n` live items, over a memory with 3 at item 0 and 5 at item 1.
spec fn item_of_two(n: int, i: int) -> CallItem {
    CallItem { c: two_item_call(n, 0), args: two_args(), m: holds_two(3, 5), i }
}

/// The one value of item `i`.
spec fn one_value(i: int, x: real) -> IMap<(int, int), Tensor> {
    IMap::empty().insert((i, 0int), seq![x])
}

/// The number at item `i`.
spec fn number_at_item(m: Mem, i: int) -> real {
    m.bytes[item_byte_addr(i)] as int as real
}

/// A kernel that takes the other item's number for its own.
spec fn takes_the_other() -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        vals == one_value(i, number_at_item(m, 1 - i))
}

/// A kernel that takes its own number and adds what hangs on the item's place in the call and on
/// how many items it has, as a rounding does that goes by tiles.
spec fn rounds_by_place() -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        vals == one_value(i, number_at_item(m, i) + i as real + item_count(m, args, c) as real)
}

/// No port places an item.
spec fn nothing_places() -> ISet<int> {
    ISet::empty()
}

/// What the terms of the call are worth, and what they do not read: no term loads a word.
proof fn lemma_two_terms(m: Mem, n: int, j: int, o: nat)
    ensures
        item_count(m, two_args(), two_item_call(n, o)) == n,
        member_count(m, two_args(), two_item_call(n, o).inputs[0], j) == 1,
        forall|x: Addr|
            !#[trigger] item_index_words_all(two_item_call(n, o), two_args(), j).contains(x),
        forall|x: Addr|
            !#[trigger] affine_reads(two_args(), Seq::empty(), two_item_call(n, o).items).contains(
                x,
            ),
{
    let (c, args) = (two_item_call(n, o), two_args());
    reveal(item_index_words_all);
    reveal(item_index_words);
    reveal(operand_words);
    lemma_no_pin();
    lemma_two_item_terms(m, args, Seq::empty());
    lemma_two_item_terms(m, args, seq![j]);
    assert forall|x: Addr| !#[trigger] item_index_words_all(c, args, j).contains(x) by {
        assert forall|pt: Point|
            #![auto]
            !guards_reads(args, pt, items_view(n).guards).contains(x) && !cells_reads(
                args,
                pt,
                items_view(n).cells,
            ).contains(x) by {}
        assert forall|pt: Point|
            #![auto]
            !cells_reads(args, pt, into(items_view(n), o).cells).contains(x) && !cells_reads(
                args,
                pt,
                into(items_view(n), o).write_units,
            ).contains(x) by {}
        assert(!item_index_words(args, items_view(n), j).contains(x) && !item_index_words(
            args,
            into(items_view(n), o),
            j,
        ).contains(x));
        assert(c.inputs[0].zero.len() == 0 && c.outputs[0].live.len() == 0);
    }
}

/// The bounds of a point.
proof fn lemma_two_bounds(m: Mem, n: int, pt: Point)
    ensures
        point_ok(m, two_args(), items_view(n), pt) <==> pt.len() == 3 && 0 <= pt[0] < n && pt[1]
            == 0 && pt[2] == 0,
        point_ok(m, two_args(), item_byte_view(), pt) <==> pt.len() == 3 && 0 <= pt[0] < 2 && pt[1]
            == 0 && pt[2] == 0,
{
    lemma_two_item_terms(m, two_args(), pt);
    assert(items_view(n).bounds[0] == constant_affine(n).linear && items_view(n).bounds[1]
        == constant_affine(1).linear && items_view(n).bounds[2] == constant_affine(1).linear);
    assert(item_byte_view().bounds[0] == constant_affine(2).linear && item_byte_view().bounds[1]
        == constant_affine(1).linear && item_byte_view().bounds[2] == constant_affine(1).linear);
    let args = two_args();
    assert(eval_linear(args, pt, constant_affine(n).linear) == Some(n) && eval_linear(
        args,
        pt,
        constant_affine(2).linear,
    ) == Some(2int) && eval_linear(args, pt, constant_affine(1).linear) == Some(1int));
    if pt.len() == 3 && 0 <= pt[0] < n && pt[1] == 0 && pt[2] == 0 {
        assert forall|k: int| 0 <= k < 3 implies (#[trigger] eval_linear(
            args,
            pt,
            items_view(n).bounds[k],
        ) matches Some(b) && 0 <= pt[k] < b) by {
            assert(k == 0 || k == 1 || k == 2);
        }
    }
    if pt.len() == 3 && 0 <= pt[0] < 2 && pt[1] == 0 && pt[2] == 0 {
        assert forall|k: int| 0 <= k < 3 implies (#[trigger] eval_linear(
            args,
            pt,
            item_byte_view().bounds[k],
        ) matches Some(b) && 0 <= pt[k] < b) by {
            assert(k == 0 || k == 1 || k == 2);
        }
    }
}

/// The one byte of a point.
proof fn lemma_two_byte(m: Mem, j: int, x: Addr)
    requires
        j == 0 || j == 1,
    ensures
        cells_bytes(m, two_args(), seq![j, 0int, 0int], item_byte_view().cells).contains(x) <==> x
            == item_byte_addr(j),
        cell_bytes(m, two_args(), seq![j, 0int, 0int], item_byte_view().cells[0]).contains(x) <==> x
            == item_byte_addr(j),
{
    let (args, v, pt) = (two_args(), item_byte_view(), seq![j, 0int, 0int]);
    lemma_two_bounds(m, 2, pt);
    lemma_item_point(0, 0, m, pt);
    assert(v.cells.len() == 1 && cell_bytes(m, args, pt, v.cells[0]) == byte_range(
        item_byte_addr(j),
        1,
    ));
    assert(cells_bytes(m, args, pt, v.cells).contains(x) <==> cell_bytes(
        m,
        args,
        pt,
        v.cells[0],
    ).contains(x));
}

/// A point of the port in item `j` has that item's byte and no other.
proof fn lemma_two_point_only(m: Mem, n: int, j: int, pt: Point, x: Addr)
    requires
        n <= 2 && point_ok(m, two_args(), items_view(n), pt) && pt[0] == j,
        cells_bytes(m, two_args(), pt, items_view(n).cells).contains(x),
    ensures
        live_item(n, j) && x == item_byte_addr(j),
{
    lemma_two_bounds(m, n, pt);
    assert(pt =~= seq![j, 0int, 0int]);
    lemma_two_byte(m, j, x);
}

/// The call has the one port.
proof fn lemma_two_port(n: int, o: nat)
    ensures
        two_item_call(n, o).inputs.len() == 1 && two_item_call(n, o).inputs[0].view == items_view(n)
            && items_view(n).cells == item_byte_view().cells,
{
}

/// A byte that a call with one port has as an input of item `j` lies at a point of that port, for
/// any contract.
proof fn lemma_one_port_point(
    c: KernelContract,
    args: Args,
    m: Mem,
    ps: ISet<int>,
    j: int,
    x: Addr,
) -> (pt: Point)
    requires
        c.inputs.len() == 1 && port_cells(c, args, m, ps, j).contains(x),
    ensures
        ps.contains(0) && pt.len() >= 1 && pt[0] == j && point_ok(m, args, c.inputs[0].view, pt)
            && cells_bytes(m, args, pt, c.inputs[0].view.cells).contains(x),
{
    reveal(port_cells);
    let (p, pt) = choose|p: int, pt: Point|
        0 <= p < c.inputs.len() && ps.contains(p) && pt.len() >= 1 && pt[0] == j
            && #[trigger] point_ok(m, args, c.inputs[p].view, pt) && cells_bytes(
            m,
            args,
            pt,
            c.inputs[p].view.cells,
        ).contains(x);
    assert(p == 0);
    pt
}

/// An input byte of item `j` is the item's own.
proof fn lemma_two_cells_only(m: Mem, n: int, ps: ISet<int>, j: int, x: Addr, o: nat)
    requires
        n <= 2 && port_cells(two_item_call(n, o), two_args(), m, ps, j).contains(x),
    ensures
        ps.contains(0) && live_item(n, j) && x == item_byte_addr(j),
{
    lemma_two_port(n, o);
    let pt = lemma_one_port_point(two_item_call(n, o), two_args(), m, ps, j, x);
    lemma_two_point_only(m, n, j, pt, x);
}

/// Item `j`'s byte is an input of it.
proof fn lemma_two_cells_there(m: Mem, n: int, ps: ISet<int>, j: int, o: nat)
    requires
        ps.contains(0) && live_item(n, j),
    ensures
        port_cells(two_item_call(n, o), two_args(), m, ps, j).contains(item_byte_addr(j)),
{
    let (c, pt) = (two_item_call(n, o), seq![j, 0int, 0int]);
    lemma_two_bounds(m, n, pt);
    lemma_two_byte(m, j, item_byte_addr(j));
    reveal(port_cells);
    assert(c.inputs.len() == 1 && c.inputs[0].view == items_view(n));
    assert(point_ok(m, two_args(), c.inputs[0].view, pt));
}

/// Item `j` takes a value from no other, so its chain is itself.
proof fn lemma_two_alone(m: Mem, n: int, j: int, o: nat)
    ensures
        forall|h: int| #[trigger]
            in_item_chain(two_item_call(n, o), two_args(), m, j, h) == (h == j),
{
    reveal(in_item_chain);
    let c = two_item_call(n, o);
    assert forall|h: int| !#[trigger] item_takes_from(c, two_args(), m, j, h) by {
        reveal(item_takes_from);
    }
}

/// Item `i`'s own numbers and words: its byte is among them, the other item's is not.
proof fn lemma_two_own(m: Mem, n: int, i: int, o: nat)
    requires
        live_item(n, i),
    ensures
        own_cells(two_item_call(n, o), two_args(), m, i).contains(item_byte_addr(i)),
        !own_cells(two_item_call(n, o), two_args(), m, i).contains(item_byte_addr(1 - i)),
        !own_index_words(two_item_call(n, o), two_args(), m, i).contains(item_byte_addr(1 - i)),
{
    reveal(in_item_chain);
    let c = two_item_call(n, o);
    lemma_two_alone(m, n, i, o);
    lemma_two_terms(m, n, i, o);
    lemma_two_cells_there(m, n, all_ports(c), i, o);
    if port_cells(c, two_args(), m, all_ports(c), i).contains(item_byte_addr(1 - i)) {
        lemma_two_cells_only(m, n, all_ports(c), i, item_byte_addr(1 - i), o);
    }
    assert(in_item_chain(c, two_args(), m, i, i));
    reveal(own_cells);
    reveal(own_index_words);
}

/// No item's byte places another by `nothing_places`; if every port did, a live one's would.
proof fn lemma_two_placing(m: Mem, n: int, j: int, o: nat)
    requires
        n <= 2,
    ensures
        !placing_cells(two_item_call(n, o), two_args(), m, nothing_places()).contains(
            item_byte_addr(j),
        ),
        live_item(n, j) ==> placing_cells(
            two_item_call(n, o),
            two_args(),
            m,
            all_ports(two_item_call(n, o)),
        ).contains(item_byte_addr(j)),
{
    let (c, args) = (two_item_call(n, o), two_args());
    lemma_two_terms(m, n, j, o);
    reveal(placing_cells);
    assert forall|h: int|
        !#[trigger] port_cells(c, args, m, nothing_places(), h).contains(item_byte_addr(j)) by {
        if port_cells(c, args, m, nothing_places(), h).contains(item_byte_addr(j)) {
            lemma_two_cells_only(m, n, nothing_places(), h, item_byte_addr(j), o);
        }
    }
    if live_item(n, j) {
        lemma_two_cells_there(m, n, all_ports(c), j, o);
    }
}

/// With two live items the other one's byte is an input of another item.
proof fn lemma_two_other(m: Mem, i: int, o: nat)
    requires
        live_item(2, i),
    ensures
        others_cells(two_item_call(2, o), two_args(), m, nothing_places(), i).contains(
            item_byte_addr(1 - i),
        ),
{
    reveal(in_item_chain);
    let (c, args, none) = (two_item_call(2, o), two_args(), nothing_places());
    lemma_two_alone(m, 2, i, o);
    lemma_two_terms(m, 2, i, o);
    lemma_two_cells_there(m, 2, all_ports(c).difference(none), 1 - i, o);
    assert(!in_item_chain(c, args, m, i, 1 - i));
    reveal(others_cells);
}

/// The call has `n` items.
proof fn lemma_two_count(m: Mem, n: int, o: nat)
    ensures
        item_count(m, two_args(), two_item_call(n, o)) == n,
{
    lemma_two_item_terms(m, two_args(), Seq::empty());
}

/// The port's own form over one item: no guard, and one place on every side but the item's.
proof fn lemma_two_sides(m: Mem, pt: Point)
    ensures
        items_view(1).rank == 3 && items_view(1).bounds.len() == 3 && items_view(1).guards.len()
            == 0,
        forall|k: int|
            #![trigger items_view(1).bounds[k]]
            1 <= k < 3 ==> eval_linear(two_args(), pt, items_view(1).bounds[k]) == Some(1int),
{
    lemma_two_item_terms(m, two_args(), pt);
    let v = items_view(1);
    assert(v.bounds[1] == constant_affine(1).linear && v.bounds[2] == constant_affine(1).linear);
    assert(eval_linear(two_args(), pt, constant_affine(1).linear) == Some(1int));
}

/// The place of item 1 in the port's own form, where one item is live.
proof fn lemma_two_past(m: Mem, o: nat)
    ensures
        past_the_items(two_item_call(1, o), two_args(), m, items_view(1), seq![1int, 0int, 0int]),
{
    let pt = seq![1int, 0int, 0int];
    lemma_two_count(m, 1, o);
    lemma_two_sides(m, pt);
    reveal(past_the_items);
}

/// The launch goes over both items, so it reads the byte of item 1.
proof fn lemma_two_read(m: Mem, n: int, o: nat)
    ensures
        launch_reads(
            two_item_call(n, o),
            two_args(),
            m,
            item_byte_view().cells[0].buffer,
            item_byte_addr(1),
        ),
{
    let (c, args, pt) = (two_item_call(n, o), two_args(), seq![1int, 0int, 0int]);
    lemma_two_bounds(m, n, pt);
    lemma_two_byte(m, 1, item_byte_addr(1));
    assert(c.events[0].reads[0] == item_byte_view());
    assert(point_ok(m, args, c.events[0].reads[0], pt) && c.events[0].reads[0].cells[0].buffer
        == item_byte_view().cells[0].buffer);
    reveal(launch_reads);
}

/// The byte of a place past the last item, at a port with one cell a point and the only one of the
/// call, is a stale input if a launch reads it, for any contract.
proof fn lemma_one_port_stale(
    c: KernelContract,
    args: Args,
    m: Mem,
    places: ISet<int>,
    pt: Point,
    x: Addr,
)
    requires
        c.inputs.len() == 1 && c.inputs[0].view.cells.len() == 1 && !places.contains(0),
        past_the_items(c, args, m, c.inputs[0].view, pt),
        forall|y: Addr| #[trigger]
            cell_bytes(m, args, pt, c.inputs[0].view.cells[0]).contains(y) ==> launch_reads(
                c,
                args,
                m,
                c.inputs[0].view.cells[0].buffer,
                y,
            ),
        cells_bytes(m, args, pt, c.inputs[0].view.cells).contains(x),
    ensures
        stale_cells(c, args, m, places).contains(x),
{
    assert(stale_place(c, args, m, places, 0, pt)) by {
        reveal(stale_place);
    }
    reveal(stale_cells);
}

/// With one live item the launch still reads the byte of item 1, and it is a stale input.
proof fn lemma_two_stale(m: Mem, o: nat)
    ensures
        stale_cells(two_item_call(1, o), two_args(), m, nothing_places()).contains(
            item_byte_addr(1),
        ),
{
    let pt = seq![1int, 0int, 0int];
    lemma_two_port(1, o);
    lemma_two_past(m, o);
    lemma_two_read(m, 1, o);
    lemma_two_byte(m, 1, item_byte_addr(1));
    assert forall|y: Addr| #[trigger]
        cell_bytes(m, two_args(), pt, item_byte_view().cells[0]).contains(y) implies y
        == item_byte_addr(1) by {
        lemma_two_byte(m, 1, y);
    }
    lemma_one_port_stale(
        two_item_call(1, o),
        two_args(),
        m,
        nothing_places(),
        pt,
        item_byte_addr(1),
    );
}

/// What item `i` needs: its own byte, and not the other item's, whether that item is live or stale.
proof fn lemma_two_needs(m: Mem, n: int, i: int, o: nat)
    requires
        live_item(n, i),
    ensures
        needs(two_item_call(n, o), two_args(), m, nothing_places(), i).contains(item_byte_addr(i)),
        !needs(two_item_call(n, o), two_args(), m, nothing_places(), i).contains(
            item_byte_addr(1 - i),
        ),
        n == 2 ==> needs(
            two_item_call(n, o),
            two_args(),
            m,
            all_ports(two_item_call(n, o)),
            i,
        ).contains(item_byte_addr(1 - i)),
{
    lemma_two_own(m, n, i, o);
    lemma_two_placing(m, n, 1 - i, o);
    if n == 2 {
        lemma_two_other(m, i, o);
    } else {
        lemma_two_stale(m, o);
    }
    reveal(needs);
}

/// The number at a point of the port is there and finite.
proof fn lemma_two_shown(a: u8, b: u8, n: int, pt: Point, o: nat)
    requires
        n <= 2 && point_ok(holds_two(a, b), two_args(), items_view(n), pt),
    ensures
        port_scalar(
            byte_codecs(),
            holds_two(a, b),
            two_args(),
            two_item_call(n, o).inputs[0],
            pt,
        ) matches Some(x) && x is Finite,
{
    let (m, args, v, p) = (
        holds_two(a, b),
        two_args(),
        items_view(n),
        two_item_call(n, o).inputs[0],
    );
    assert(p.view == v && p.zero.len() == 0);
    lemma_two_bounds(m, n, pt);
    lemma_item_point(a, b, m, pt);
    assert(view_scalar(byte_codecs(), m, args, v, pt) == view_scalar(
        byte_codecs(),
        m,
        args,
        item_byte_view(),
        pt,
    ));
    assert(port_scalar(byte_codecs(), m, args, p, pt) == view_scalar(
        byte_codecs(),
        m,
        args,
        v,
        pt,
    ));
}

/// The number of item `j` is there and finite.
proof fn lemma_two_elem(a: u8, b: u8, n: int, j: int, o: nat)
    requires
        live_item(n, j),
    ensures
        elem_at(
            byte_codecs(),
            holds_two(a, b),
            two_args(),
            two_item_call(n, o).inputs[0],
            j,
            0,
            0,
        ) matches Some(x) && x is Finite,
{
    let (m, args, v) = (holds_two(a, b), two_args(), items_view(n));
    assert(two_item_call(n, o).inputs[0].view == v && two_item_call(n, o).inputs[0].zero.len()
        == 0);
    lemma_two_bounds(m, n, seq![j, 0int, 0int]);
    assert(at_ije(m, args, v, j, 0, 0, seq![j, 0int, 0int]));
    assert(has_point(m, args, v, j, 0, 0));
    lemma_elem_point(m, args, v, j, 0, 0);
    let pt = elem_point(m, args, v, j, 0, 0)->Some_0;
    lemma_two_shown(a, b, n, pt, o);
    let p = two_item_call(n, o).inputs[0];
    assert(elem_at(byte_codecs(), m, args, p, j, 0, 0) == port_scalar(
        byte_codecs(),
        m,
        args,
        p,
        pt,
    ));
}

/// The item's member has one element.
proof fn lemma_two_len(n: int, j: int)
    ensures
        member_len(two_args(), items_view(n), j, 0) == 1,
{
    lemma_two_item_terms(holds_two(0, 0), two_args(), seq![j, 0int]);
    assert(items_view(n).bounds[2] == constant_affine(1).linear);
}

/// So item `j` has its one member.
proof fn lemma_two_member(a: u8, b: u8, n: int, j: int, o: nat)
    requires
        live_item(n, j),
    ensures
        member_tensor(
            byte_codecs(),
            holds_two(a, b),
            two_args(),
            two_item_call(n, o).inputs[0],
            j,
            0,
        ) is Some,
{
    lemma_two_elem(a, b, n, j, o);
    lemma_two_len(n, j);
    let p = two_item_call(n, o).inputs[0];
    assert(p.view == items_view(n));
    assert forall|e: int| 0 <= e < 1 implies (#[trigger] elem_at(
        byte_codecs(),
        holds_two(a, b),
        two_args(),
        p,
        j,
        0,
        e,
    )) matches Some(Scalar::Finite(_)) by {
        assert(e == 0);
    }
}

/// A port whose one member is there is there.
proof fn lemma_one_member(cx: CodecEnv, m: Mem, args: Args, p: Port, i: int)
    requires
        member_count(m, args, p, i) == 1,
        member_tensor(cx, m, args, p, i, 0) is Some,
    ensures
        port_tensors(cx, m, args, p, i) is Some,
{
    assert forall|j: int| 0 <= j < 1 implies (#[trigger] member_tensor(
        cx,
        m,
        args,
        p,
        i,
        j,
    )) is Some by {
        assert(j == 0);
    }
}

/// An item whose one port is there has its inputs.
proof fn lemma_one_port(cx: CodecEnv, m: Mem, args: Args, k: KernelContract, i: int)
    requires
        k.inputs.len() == 1,
        port_tensors(cx, m, args, k.inputs[0], i) is Some,
    ensures
        item_inputs(cx, m, args, k, i) is Some,
{
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] port_tensors(
        cx,
        m,
        args,
        k.inputs[p],
        i,
    )) is Some by {
        assert(p == 0);
    }
}

/// Each live item's input is there, a finite number.
proof fn lemma_two_inputs(a: u8, b: u8, n: int, j: int, o: nat)
    requires
        live_item(n, j),
    ensures
        item_inputs(byte_codecs(), holds_two(a, b), two_args(), two_item_call(n, o), j) is Some,
{
    lemma_two_terms(holds_two(a, b), n, j, o);
    lemma_two_member(a, b, n, j, o);
    let (m, c) = (holds_two(a, b), two_item_call(n, o));
    lemma_one_member(byte_codecs(), m, two_args(), c.inputs[0], j);
    lemma_one_port(byte_codecs(), m, two_args(), c, j);
}

/// Two memories that differ only in bytes that the item does not need are the same for it.
proof fn lemma_two_same(x: (u8, u8), y: (u8, u8), n: int, i: int, o: nat)
    requires
        1 <= n <= 2,
        x.0 == y.0 || !needs(
            two_item_call(n, o),
            two_args(),
            holds_two(x.0, x.1),
            nothing_places(),
            i,
        ).contains(item_byte_addr(0)),
        x.1 == y.1 || !needs(
            two_item_call(n, o),
            two_args(),
            holds_two(x.0, x.1),
            nothing_places(),
            i,
        ).contains(item_byte_addr(1)),
    ensures
        same_for_item(
            byte_codecs(),
            two_item_call(n, o),
            two_args(),
            holds_two(x.0, x.1),
            holds_two(y.0, y.1),
            nothing_places(),
            i,
        ),
{
    let (c, args, m, m2) = (
        two_item_call(n, o),
        two_args(),
        holds_two(x.0, x.1),
        holds_two(y.0, y.1),
    );
    reveal(same_for_item);
    reveal(entry_int_pre_holds);
    lemma_two_terms(m, n, 0, o);
    lemma_two_terms(m2, n, 0, o);
    assert(m2.bytes.dom() =~= m.bytes.dom());
    assert(agree_on(m, m2, needs(c, args, m, nothing_places(), i))) by {
        assert forall|a: Addr|
            m.bytes.contains_key(a) && needs(c, args, m, nothing_places(), i).contains(
                a,
            ) implies m.bytes[a] == m2.bytes[a] by {
            assert(a == item_byte_addr(0) || a == item_byte_addr(1));
        }
    }
    assert forall|j: int| 0 <= j < n implies (#[trigger] item_inputs(
        byte_codecs(),
        m2,
        args,
        c,
        j,
    )) is Some by {
        lemma_two_inputs(y.0, y.1, n, j, o);
    }
}

/// The dead item does not need its own byte: the item has no input, and the byte is a stale one.
proof fn lemma_two_dead(m: Mem, o: nat)
    ensures
        !needs(two_item_call(1, o), two_args(), m, nothing_places(), 1).contains(item_byte_addr(1)),
{
    let (c, args) = (two_item_call(1, o), two_args());
    lemma_two_alone(m, 1, 1, o);
    lemma_two_terms(m, 1, 1, o);
    lemma_two_placing(m, 1, 1, o);
    lemma_two_stale(m, o);
    assert(!own_cells(c, args, m, 1).contains(item_byte_addr(1))) by {
        reveal(own_cells);
        if port_cells(c, args, m, all_ports(c), 1).contains(item_byte_addr(1)) {
            lemma_two_cells_only(m, 1, all_ports(c), 1, item_byte_addr(1), o);
        }
    }
    assert(!own_index_words(c, args, m, 1).contains(item_byte_addr(1))) by {
        reveal(own_index_words);
    }
    reveal(needs);
}

/// What the code gives is something.
proof fn lemma_gives(
    g: Gives,
    c: KernelContract,
    args: Args,
    m: Mem,
    i: int,
    vals: IMap<(int, int), Tensor>,
)
    requires
        g(c, args, m, i, vals),
    ensures
        gives_some(g, c, args, m, i),
{
    reveal(gives_some);
}

/// The kernel that takes the other item's number: with 5 there it gives 5 for item 0, and with 6
/// there it would not.
proof fn lemma_two_taken(n: int)
    requires
        live_item(n, 0),
    ensures
        takes_the_other()(two_item_call(n, 0), two_args(), holds_two(3, 5), 0, one_value(0, 5real)),
        !stays(
            byte_codecs(),
            takes_the_other(),
            nothing_places(),
            item_of_two(n, 0),
            one_value(0, 5real),
        ),
{
    lemma_two_needs(holds_two(3, 5), n, 0, 0);
    lemma_two_same((3, 5), (3, 6), n, 0, 0);
    let r = item_of_two(n, 0);
    assert(r.c == two_item_call(n, 0) && r.args == two_args() && r.m == holds_two(3, 5) && r.i
        == 0);
    assert(same_for_item(byte_codecs(), r.c, r.args, r.m, holds_two(3, 6), nothing_places(), r.i));
    lemma_gives(
        takes_the_other(),
        r.c,
        r.args,
        holds_two(3, 6),
        0,
        one_value(0, number_at_item(holds_two(3, 6), 1)),
    );
    reveal(stays);
    assert(!takes_the_other()(
        two_item_call(n, 0),
        two_args(),
        holds_two(3, 6),
        0,
        one_value(0, 5real),
    )) by {
        assert(one_value(0, 5real)[(0int, 0int)][0] == 5real);
        assert(one_value(0, 6real)[(0int, 0int)][0] == 6real);
        assert(number_at_item(holds_two(3, 6), 1) == 6real);
    }
}

/// Contract `at.1` of plan `at.0` is the call over two items with `n` live ones: it is declared, as
/// is every other of the session, a unit of the plan runs it, the plan can have these arguments,
/// its declaration names no port that places items, and its code takes the other item's number.
spec fn runs_two_item_call(t: SessionTrace, at: (nat, ContractId), n: int) -> bool {
    contracts_declared(t.opened.d, t.opened.declared) && t.opened.declared.contains(at)
        && placing_of(t.opened, at) == nothing_places() && t.opened.d.contracts[at.1]
        == two_item_call(n, 0) && run_can_call(t.opened.d, at, two_args(), holds_two(3, 5), 0)
        && t.opened.sem.codecs == byte_codecs() && pinned_gives(
        launch_digests_of(two_item_call(n, 0)),
    ) == takes_the_other()
}

/// So the premise is false of a session that runs it, whether the other item is live or stale.
proof fn lemma_two_refused(t: SessionTrace, at: (nat, ContractId), n: int)
    requires
        live_item(n, 0) && runs_two_item_call(t, at, n),
    ensures
        !kernel_items_isolated(t),
{
    lemma_two_taken(n);
    reveal(kernel_items_isolated);
    reveal(contract_items_isolated);
    lemma_two_terms(holds_two(3, 5), n, 0, 0);
    reveal(entry_int_pre_holds);
    assert(kernel_may_compute(
        t.opened.d.contracts[at.1],
        two_args(),
        holds_two(3, 5),
        0,
        one_value(0, 5real),
    )) by {
        reveal(kernel_may_compute);
    }
}

/// Control: **a kernel that looks up the next item's whole number**, as a word of its text. Both
/// items are live; item 0 has 3 and item 1 has 5, and the kernel gives 5 for item 0. The premise is
/// false of it: another item's word is another item's number. The last line says what a declaration
/// that named every port would be worth: beside it this kernel's number stays.
proof fn control_looks_up_the_next_item(t: SessionTrace, at: (nat, ContractId))
    requires
        runs_two_item_call(t, at, 2),
    ensures
        !kernel_items_isolated(t),
        stays(
            byte_codecs(),
            takes_the_other(),
            all_ports(two_item_call(2, 0)),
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
    lemma_two_refused(t, at, 2);
    reveal(stays);
    reveal(entry_int_pre_holds);
    assert forall|m2: Mem| #[trigger] same_for_item(cx, c, args, m, m2, all_ports(c), 0) implies g(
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

/// Control: **a kernel that takes a stale item for a live one.** One item is live, and its launch
/// goes over the two that the buffer can have: item 1 holds what an earlier call left there, which
/// may be another request's. The kernel gives that for item 0. The premise is false of it.
proof fn control_takes_a_stale_item(t: SessionTrace, at: (nat, ContractId))
    requires
        runs_two_item_call(t, at, 1),
    ensures
        !kernel_items_isolated(t),
{
    lemma_two_refused(t, at, 1);
}

/// Witness: **a kernel whose rounding goes by the item's place and by how many items the call has**
/// keeps the items apart, also beside a stale item that its launch goes over. The premise speaks of
/// a call of this shape, and not of another batch.
proof fn witness_rounds_by_place(n: int, i: int)
    requires
        live_item(n, i),
    ensures
        ({
            let vals = one_value(i, number_at_item(holds_two(3, 5), i) + i as real + n as real);
            &&& rounds_by_place()(two_item_call(n, 0), two_args(), holds_two(3, 5), i, vals)
            &&& stays(byte_codecs(), rounds_by_place(), nothing_places(), item_of_two(n, i), vals)
        }),
{
    let (cx, g, c, args, m) = (
        byte_codecs(),
        rounds_by_place(),
        two_item_call(n, 0),
        two_args(),
        holds_two(3, 5),
    );
    let vals = one_value(i, number_at_item(m, i) + i as real + n as real);
    reveal(stays);
    reveal(entry_int_pre_holds);
    lemma_two_terms(m, n, i, 0);
    assert forall|m2: Mem| #[trigger]
        same_for_item(cx, c, args, m, m2, nothing_places(), i) implies g(c, args, m2, i, vals) by {
        reveal(same_for_item);
        lemma_two_needs(m, n, i, 0);
        assert(m.bytes.contains_key(item_byte_addr(i)) && m2.bytes[item_byte_addr(i)]
            == m.bytes[item_byte_addr(i)]);
    }
}

/// Why a dead item is not asked. The kernel of [`witness_rounds_by_place`] goes over both items,
/// and one is live: it is right, and what it gives for the live item stays (the first line). What
/// it computes for the dead one hangs on what an earlier call left there, which no live item needs,
/// so that does not stay (the second line). A premise that spoke of every item would be false of
/// it.
proof fn witness_a_dead_item_is_not_asked()
    ensures
        stays(
            byte_codecs(),
            rounds_by_place(),
            nothing_places(),
            item_of_two(1, 0),
            one_value(0, 4real),
        ),
        !stays(
            byte_codecs(),
            rounds_by_place(),
            nothing_places(),
            item_of_two(1, 1),
            one_value(1, 7real),
        ),
{
    let (c, args, m) = (two_item_call(1, 0), two_args(), holds_two(3, 5));
    witness_rounds_by_place(1, 0);
    assert(number_at_item(m, 0) + 0int as real + 1int as real == 4real);
    lemma_two_dead(m, 0);
    lemma_two_same((3, 5), (3, 6), 1, 1, 0);
    lemma_two_terms(holds_two(3, 6), 1, 1, 0);
    let r = item_of_two(1, 1);
    assert(same_for_item(byte_codecs(), r.c, r.args, r.m, holds_two(3, 6), nothing_places(), r.i));
    lemma_gives(
        rounds_by_place(),
        c,
        args,
        holds_two(3, 6),
        1,
        one_value(
            1,
            number_at_item(holds_two(3, 6), 1) + 1int as real + item_count(
                holds_two(3, 6),
                args,
                c,
            ) as real,
        ),
    );
    assert(!rounds_by_place()(c, args, holds_two(3, 6), 1, one_value(1, 7real))) by {
        assert(one_value(1, 7real)[(1int, 0int)][0] == 7real);
        assert(one_value(1, 8real)[(1int, 0int)][0] == 8real);
        assert(number_at_item(holds_two(3, 6), 1) + 1int as real + 1int as real == 8real);
    }
    reveal(stays);
}

/// A right kernel that multiplies by 0 what it computed of the other item: where that item's number
/// is over 5 it overflows inside, and the kernel gives nothing for this item; else it gives the
/// item's own number.
spec fn fails_beside_a_large_one() -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        number_at_item(m, 1 - i) <= 5real && vals == one_value(i, number_at_item(m, i))
}

/// A kernel that takes the other item's number, and gives nothing where that is 7.
spec fn takes_or_fails() -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        number_at_item(m, 1 - i) != 7real && vals == one_value(i, number_at_item(m, 1 - i))
}

/// A kernel that gives 5 where the other item's number is 5, and else nothing.
spec fn fails_unless_five() -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        number_at_item(m, 1 - i) == 5real && vals == one_value(i, 5real)
}

/// Why the law lets an item fail. This right kernel keeps its items apart; from a memory that is
/// the same for item 0 and has 6 at item 1 it gives nothing at all for item 0. A law that asked for
/// the number there, too, would be false of it.
proof fn witness_fails_beside_a_large_one()
    ensures
        fails_beside_a_large_one()(
            two_item_call(2, 0),
            two_args(),
            holds_two(3, 5),
            0,
            one_value(0, 3real),
        ),
        stays(
            byte_codecs(),
            fails_beside_a_large_one(),
            nothing_places(),
            item_of_two(2, 0),
            one_value(0, 3real),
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
        !gives_some(
            fails_beside_a_large_one(),
            two_item_call(2, 0),
            two_args(),
            holds_two(3, 6),
            0,
        ),
{
    let (cx, g, c, args, m) = (
        byte_codecs(),
        fails_beside_a_large_one(),
        two_item_call(2, 0),
        two_args(),
        holds_two(3, 5),
    );
    lemma_two_needs(m, 2, 0, 0);
    lemma_two_same((3, 5), (3, 6), 2, 0, 0);
    assert(number_at_item(m, 0) == 3real && number_at_item(m, 1) == 5real && number_at_item(
        holds_two(3, 6),
        1,
    ) == 6real);
    reveal(gives_some);
    reveal(stays);
    reveal(entry_int_pre_holds);
    assert forall|m2: Mem| #[trigger]
        same_for_item(cx, c, args, m, m2, nothing_places(), 0) && gives_some(
            g,
            c,
            args,
            m2,
            0,
        ) implies g(c, args, m2, 0, one_value(0, 3real)) by {
        reveal(same_for_item);
        assert(m.bytes.contains_key(item_byte_addr(0)) && m2.bytes[item_byte_addr(0)]
            == m.bytes[item_byte_addr(0)]);
    }
}

/// Control: **to fail for some of a neighbour's numbers is no way out.** This kernel takes the
/// other item's number and gives nothing where that is 7. With 6 there it gives 6 and not 5, so it
/// is refused.
proof fn control_takes_or_fails()
    ensures
        takes_or_fails()(two_item_call(2, 0), two_args(), holds_two(3, 5), 0, one_value(0, 5real)),
        !gives_some(takes_or_fails(), two_item_call(2, 0), two_args(), holds_two(3, 7), 0),
        !stays(
            byte_codecs(),
            takes_or_fails(),
            nothing_places(),
            item_of_two(2, 0),
            one_value(0, 5real),
        ),
{
    let (g, r) = (takes_or_fails(), item_of_two(2, 0));
    lemma_two_needs(holds_two(3, 5), 2, 0, 0);
    lemma_two_same((3, 5), (3, 6), 2, 0, 0);
    assert(number_at_item(holds_two(3, 5), 1) == 5real && number_at_item(holds_two(3, 6), 1)
        == 6real && number_at_item(holds_two(3, 7), 1) == 7real);
    assert(!gives_some(g, r.c, r.args, holds_two(3, 7), 0)) by {
        reveal(gives_some);
    }
    lemma_gives(g, r.c, r.args, holds_two(3, 6), 0, one_value(0, 6real));
    assert(same_for_item(byte_codecs(), r.c, r.args, r.m, holds_two(3, 6), nothing_places(), r.i));
    assert(one_value(0, 5real)[(0int, 0int)][0] == 5real && one_value(0, 6real)[(0int, 0int)][0]
        == 6real);
    reveal(stays);
}

/// What the law leaves open: **whether an item fails may hang on another item.** This kernel gives
/// 5 for item 0 beside a 5 and nothing beside any other number, and the law holds. No number tells
/// what the other item has, since the kernel gives the same one wherever it gives one
/// (`lemma_given_is_the_items_own`); that it gave one at all does.
proof fn witness_whether_it_fails_is_left_open()
    ensures
        fails_unless_five()(
            two_item_call(2, 0),
            two_args(),
            holds_two(3, 5),
            0,
            one_value(0, 5real),
        ),
        stays(
            byte_codecs(),
            fails_unless_five(),
            nothing_places(),
            item_of_two(2, 0),
            one_value(0, 5real),
        ),
{
    assert(number_at_item(holds_two(3, 5), 1) == 5real);
    reveal(gives_some);
    reveal(stays);
    reveal(entry_int_pre_holds);
}

/// A right kernel over two items that hands each item's number on into another buffer, one item
/// after the other. Where that buffer begins at item 1's own byte, item 1 finds there what item 0
/// has just stored.
spec fn hands_on() -> Gives {
    |c: KernelContract, args: Args, m: Mem, i: int, vals: IMap<(int, int), Tensor>|
        vals == one_value(
            i,
            if i == 1 && args.base[BufferId(1)] == item_byte_addr(1) {
                number_at_item(m, 0)
            } else {
                number_at_item(m, i)
            },
        )
}

/// Why the law asks that a unit of the plan runs the contract. No unit of the plan runs the
/// contract at `at`: it is another plan's, read with this plan's arguments, by which its two
/// buffers lie on the same bytes. The plan can have these arguments, on a device that is a host,
/// where no alignment is asked: so the clause on the plan's units is the one that keeps the call
/// out. There this right kernel gives item 1 the number of item 0, and that does not stay (the last
/// two lines). No run makes such a call, and the law does not speak of it (the first): what is said
/// of this contract in this plan holds.
proof fn witness_a_plan_that_does_not_run_it(t: SessionTrace, at: (nat, ContractId))
    requires
        !plan_runs(t.opened.d, at) && t.opened.d.contracts[at.1] == two_item_call(2, 1),
        args_ok(t.opened.d, at.0, two_args()) && bases_aligned(
            two_args(),
            t.opened.d.plans[at.0 as int].frame,
            t.opened.d.devices,
        ),
        writes_apart(t.opened.d, at.0, two_args()) && invocation_addresses_apart(
            t.opened.d,
            at.0,
            two_args(),
        ),
        pinned_gives(launch_digests_of(two_item_call(2, 1))) == hands_on(),
    ensures
        contract_items_isolated(t, at),
        kernel_may_compute(
            two_item_call(2, 1),
            two_args(),
            holds_two(3, 5),
            1,
            one_value(1, 3real),
        ),
        !stays(
            byte_codecs(),
            hands_on(),
            nothing_places(),
            CallItem { c: two_item_call(2, 1), args: two_args(), m: holds_two(3, 5), i: 1 },
            one_value(1, 3real),
        ),
{
    let (c, args, m, m2) = (two_item_call(2, 1), two_args(), holds_two(3, 5), holds_two(4, 5));
    assert(contract_items_isolated(t, at)) by {
        reveal(contract_items_isolated);
        reveal(run_can_call);
    }
    assert(args.base[BufferId(1)] == item_byte_addr(1));
    assert(kernel_may_compute(c, args, m, 1, one_value(1, 3real))) by {
        reveal(kernel_may_compute);
        assert(number_at_item(m, 0) == 3real);
    }
    lemma_two_needs(m, 2, 1, 1);
    lemma_two_same((3, 5), (4, 5), 2, 1, 1);
    let r = CallItem { c, args, m, i: 1 };
    assert(same_for_item(byte_codecs(), r.c, r.args, r.m, m2, nothing_places(), r.i));
    lemma_gives(hands_on(), c, args, m2, 1, one_value(1, number_at_item(m2, 0)));
    assert(!hands_on()(c, args, m2, 1, one_value(1, 3real))) by {
        assert(number_at_item(m2, 0) == 4real);
        assert(one_value(1, 3real)[(1int, 0int)][0] == 3real);
        assert(one_value(1, 4real)[(1int, 0int)][0] == 4real);
    }
    reveal(stays);
}

} // verus!
