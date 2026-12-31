//! **What host work did is believed only under conditions, and each control breaks one.** Record 0
//! is a fill: host work that writes a staging slot. Record 1 is another call, on GPU 1 or on
//! another thread of the host. Each has a plan of one unit, and the two logs hold one entry each.
//! While the fill runs, before it has stored a byte, the other call's bytes land in its slot
//! (`control_*` of the first group): memory changes outside the fill's stores, so what
//! `host_memory_truthful` concludes is false of the run. In each run one condition of that row
//! fails and the others hold:
//!
//! | The other call | The condition that fails |
//! | --- | --- |
//! | a copy into the slot, that nothing orders | `contracts_apart` |
//! | the same copy, whose entry names a wait for the fill that no call made | `submission_prefix_rules` |
//! | a kernel whose own buffer was given the slot's address, on the same machine | `invocations_args_ok` |
//! | a kernel that was handed the slot's address, which its contract does not say | `seal_physical` |
//! | a copy into the slot by another thread of the host, begun and not yet in the trace | `host_buffers_have_one_use` |
//! | a copy into the slot, beside a fill whose event does not name it | `host_works_in_views` |
//!
//! Half of a collective of a GPU and a host row, which names the slot, breaks two:
//! `host_buffers_have_one_use` and the submission rules (`early_parts_apart`: the slot is in the
//! fill's contract, whether or not the fill has stored anything).
//!
//! No run breaks `host_entries_own` alone: a sealed event with a part on a host row and another
//! part names a host buffer, which then has not one use.
//!
//! The second group is about "one host entry ran one op" (`host_thread_logged`): each of the two
//! runs has an op twice in its trace and breaks one condition of that clause, and the clause
//! refuses a third run, which breaks none.
#[cfg(verus_keep_ghost)]
use {
    crate::host_half_run::lemma_half_refused,
    crate::host_race_run::*,
    crate::control_fixture::*,
    crate::run_prefix_controls::*,
    crate::submit_controls::*,
    crate::vendor_assumption_controls::{bare_call, lemma_no_views},
    coral_runtime_plugin::plugin::backend::DevRange,
    coral_runtime_plugin::plugin::host::*,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::{*, View},
    coral_spec::execution::run::host_static::*,
    coral_spec::execution::run::past_run::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use {
    coral_theorems::execution::plan_verifier::lemma_no_index_words,
    coral_theorems::execution::run::past_run::*,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    HostWorkEntry, host_entries_own, host_memory_truthful, host_thread_logged, host_works_in_views,
    source_byte, source_contract_unwritten, work_in_views,
};

verus! {

// ---------------------------------------------------------------- What the calls name
/// One write view alone writes its own bytes and reads its own index words.
proof fn lemma_one_view(m: Mem, args: Args, v: View)
    ensures
        views_write_bytes(m, args, seq![v]) == view_write_bytes(m, args, v),
        views_index_words(args, seq![v]) == view_index_words(args, v),
{
    let vs = seq![v];
    assert(vs[0] == v);
    assert(views_index_words(args, vs) =~= view_index_words(args, v));
    assert(views_write_bytes(m, args, vs) =~= view_write_bytes(m, args, v));
}

/// The view of buffer `b` writes the buffer's four bytes, at any memory.
proof fn lemma_view_bytes(m: Mem, args: Args, b: nat)
    requires
        b < 2,
        args_fit(args),
    ensures
        views_write_bytes(m, args, seq![ex_view(b, true)]) == byte_range(args.base[BufferId(b)], 4),
        views_index_words(args, seq![ex_view(b, true)]) == ISet::<Addr>::empty(),
{
    assert(args_ok(cut_deployment(), 0, args)) by {
        lemma_cut_units();
        lemma_args_fit(cut_deployment(), 0, args);
    }
    lemma_cut_buffer(args, b);
    lemma_cut_view(args, m, b, true);
    lemma_one_view(m, args, ex_view(b, true));
    assert(view_index_words(args, ex_view(b, true)) =~= ISet::<Addr>::empty());
}

/// What the fill names: the slot, or nothing.
proof fn lemma_fill_names(a: Call, b: Call, args: Args, waits: ISet<Wait>)
    requires
        fills(a),
    ensures
        ({
            let (d, r) = (pair_of(a, b), run_with(b, args, waits, true));
            let named = if a is Fill {
                slot()
            } else {
                ISet::empty()
            };
            contract_writes(d, past_run(d, r), 0) == named && contract_consults(
                d,
                past_run(d, r),
                0,
            ) == named
        }),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, true));
    let (p, m) = (past_run(d, r), past_mem(d, r, 0));
    lemma_pair(a, b);
    lemma_run(b, args, waits, true);
    let e = contract_for(a).events[0];
    assert(d.plans[0] == lone_plan(0) && contract_of(d, 0, 0).events[0] == e && r.trace.ops[0]
        == running_fill());
    assert(r.invocations[0].args == cut_args() && p.trace.ops[0] == past_op(d, r, 0));
    lemma_no_views(m, cut_args(), e.reads);
    lemma_index_words(cut_args(), a);
    if a is Fill {
        lemma_view_bytes(m, cut_args(), 1);
    } else {
        lemma_no_views(m, cut_args(), e.writes);
    }
    let named: ISet<Addr> = if a is Fill {
        slot()
    } else {
        ISet::empty()
    };
    assert(contract_writes(d, p, 0) =~= named);
    assert(contract_consults(d, p, 0) =~= named);
}

/// What the other call names: the slot, GPU 1's buffer, or nothing.
spec fn other_named(b: Call, args: Args) -> ISet<Addr> {
    if b is Stray {
        ISet::empty()
    } else {
        byte_range(
            args.base[BufferId(
                if b is Copy {
                    1nat
                } else {
                    0
                },
            )],
            4,
        )
    }
}

/// Its contract names just that.
proof fn lemma_other_names(a: Call, b: Call, args: Args, waits: ISet<Wait>)
    requires
        one_call(b),
        args == cut_args() || args == moved_args(),
    ensures
        ({
            let (d, r) = (pair_of(a, b), run_with(b, args, waits, true));
            let named = other_named(b, args);
            contract_writes(d, past_run(d, r), 1) == named && contract_consults(
                d,
                past_run(d, r),
                1,
            ) == named
        }),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, true));
    let (p, m) = (past_run(d, r), past_mem(d, r, 1));
    lemma_pair(a, b);
    lemma_run(b, args, waits, true);
    let e = contract_for(b).events[0];
    assert(d.plans[1] == lone_plan(1) && contract_of(d, 1, 0).events[0] == e && r.trace.ops[1]
        == other_op());
    assert(r.invocations[1].args == args && p.trace.ops[1] == past_op(d, r, 1));
    lemma_no_views(m, args, e.reads);
    if b is Stray {
        lemma_no_views(m, args, e.writes);
        lemma_no_index_words(e.writes);
    } else {
        lemma_view_bytes(
            m,
            args,
            if b is Copy {
                1nat
            } else {
                0
            },
        );
    }
    let named = other_named(b, args);
    assert(contract_writes(d, p, 1) =~= named);
    assert(contract_consults(d, p, 1) =~= named);
}

/// An op is not unordered with itself, nor with one that it is before or after.
proof fn lemma_not_unordered(d: Deployment, r: Run, i: int, i2: int)
    requires
        i == i2 || hb(d, run_fences(r), r.trace, i, i2) || hb(d, run_fences(r), r.trace, i2, i),
    ensures
        !ops_unordered(d, r, i, i2),
{
}

/// Two ordered ops are apart.
proof fn lemma_ordered_apart(d: Deployment, r: Run)
    requires
        r.trace.ops.len() == 2 && !ops_unordered(d, r, 0, 1) && !ops_unordered(d, r, 1, 0),
    ensures
        contracts_apart(d, r),
{
    reveal(contracts_apart);
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] ops_unordered(
            d,
            r,
            i,
            i2,
        ) implies contract_writes(d, r, i).disjoint(contract_consults(d, r, i2)) by {
        assert((i == 0 && i2 == 1) || (i == 1 && i2 == 0));
    }
}

/// Two ops whose contracts name sets that do not meet are apart.
proof fn lemma_sets_apart(d: Deployment, r: Run, s0: ISet<Addr>, s1: ISet<Addr>)
    requires
        r.trace.ops.len() == 2 && s0.disjoint(s1),
        contract_writes(d, r, 0) == s0 && contract_consults(d, r, 0) == s0 && contract_writes(
            d,
            r,
            1,
        ) == s1 && contract_consults(d, r, 1) == s1,
    ensures
        contracts_apart(d, r),
{
    reveal(contracts_apart);
    assert forall|i: int, i2: int|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] ops_unordered(
            d,
            r,
            i,
            i2,
        ) implies contract_writes(d, r, i).disjoint(contract_consults(d, r, i2)) by {
        assert((i == 0 && i2 == 1) || (i == 1 && i2 == 0));
    }
}

/// The two contracts of a whole run do not meet when one names nothing or they name bytes of two
/// rows.
proof fn lemma_apart(a: Call, b: Call, args: Args, waits: ISet<Wait>)
    requires
        (a is Blind && b is Copy && args == cut_args()) || (a is Fill && b is Kernel && args
            == moved_args()) || (a is Fill && b is Stray && args == cut_args()),
    ensures
        contracts_apart(pair_of(a, b), past_run(pair_of(a, b), run_with(b, args, waits, true))),
{
    lemma_fill_names(a, b, args, waits);
    lemma_other_names(a, b, args, waits);
    assert(run_with(b, args, waits, true).trace.ops.len() == 2) by {
        lemma_run(b, args, waits, true);
    }
    let s0: ISet<Addr> = if a is Fill {
        slot()
    } else {
        ISet::empty()
    };
    let s1 = other_named(b, args);
    lemma_sets_apart(
        pair_of(a, b),
        past_run(pair_of(a, b), run_with(b, args, waits, true)),
        s0,
        s1,
    );
}

// ---------------------------------------------------------------- What the fill did
/// `w` is the host's record of the fill: it read no byte, beside the slot, and is to leave four 2s
/// in the slot.
spec fn filled(w: IMap<(DeviceId, int), HostWorkEntry>) -> bool {
    &&& w.contains_key((dev(2), 0))
    &&& w[(dev(2), 0)] matches HostWorkEntry::Unit { src, from, dst, after } && src.device() == dev(
        2,
    ) && src.base() == 1024 && src.len == 0 && dst.device() == dev(2) && dst.base() == 512
        && dst.len == 4 && from.len() == 0 && after == seq![2u8, 2, 2, 2]
}

/// There is such a record, so the controls below speak of real runs.
proof fn example_filled() -> (w: IMap<(DeviceId, int), HostWorkEntry>)
    ensures
        filled(w),
{
    let (src, dst) = (DevRange::lemma_dev_range(2, 1024, 0), DevRange::lemma_dev_range(2, 512, 4));
    IMap::empty().insert(
        (dev(2), 0),
        HostWorkEntry::Unit { src: src@, from: Seq::empty(), dst: dst@, after: seq![2u8, 2, 2, 2] },
    )
}

/// The host thread's row holds of every run of this group: the log is in order, every host part is
/// logged at an entry that `w` names, and no op is twice.
proof fn lemma_thread_row(
    a: Call,
    b: Call,
    args: Args,
    waits: ISet<Wait>,
    whole: bool,
    w: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        fills(a) && beside(b) && (whole ==> one_call(b)),
        w.contains_key((dev(2), 0)),
    ensures
        host_thread_logged(pair_of(a, b), run_with(b, args, waits, whole), w),
{
    lemma_thread_facts(a, b, args, waits, whole);
    lemma_host_logged(a, b, args, waits, whole);
    reveal(host_thread_logged);
}

/// The fill keeps to a view of the slot, at any memory.
proof fn lemma_fill_in_view(w: IMap<(DeviceId, int), HostWorkEntry>, m: Mem)
    requires
        filled(w),
    ensures
        work_in_views(w[(dev(2), 0)], contract_for(Call::Fill).events[0], cut_args(), m),
{
    reveal(work_in_views);
    let (src, dst) = (w[(dev(2), 0)]->Unit_src, w[(dev(2), 0)]->Unit_dst);
    lemma_view_bytes(m, cut_args(), 1);
    assert(contract_for(Call::Fill).events[0].writes == seq![ex_view(1, true)]);
    assert(src.addrs() =~= ISet::<Addr>::empty());
    assert(dst.addr() == cut_base(1));
}

/// The one op at the host's entry is the fill.
proof fn lemma_host_op(
    a: Call,
    b: Call,
    args: Args,
    waits: ISet<Wait>,
    whole: bool,
    h: DeviceId,
    n: int,
    i: int,
)
    requires
        whole ==> one_call(b),
        is_host(pair_of(a, b).devices, h),
        0 <= i < run_with(b, args, waits, whole).trace.ops.len(),
        logged(
            run_with(b, args, waits, whole).logs,
            h,
            n,
            op_ref(run_with(b, args, waits, whole).trace.ops[i]),
        ),
    ensures
        h == dev(2) && n == 0 && i == 0,
{
    lemma_pair(a, b);
    lemma_run(b, args, waits, whole);
    lemma_logged(b, args, waits, whole);
    assert(op_ref(running_fill()) == at(0, 0) && op_ref(other_op()) == at(1, 0));
}

/// So the host's work of a run whose fill names the slot kept to its event's views.
proof fn lemma_in_views(
    b: Call,
    args: Args,
    waits: ISet<Wait>,
    whole: bool,
    w: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        filled(w),
        whole ==> one_call(b),
    ensures
        host_works_in_views(pair_of(Call::Fill, b), run_with(b, args, waits, whole), w),
{
    let (d, r) = (pair_of(Call::Fill, b), run_with(b, args, waits, whole));
    lemma_pair(Call::Fill, b);
    lemma_run(b, args, waits, whole);
    reveal(host_works_in_views);
    assert(d.plans[0] == lone_plan(0) && contract_of(d, 0, 0) == contract_for(Call::Fill));
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && w.contains_key((h, n)) implies forall|m: Mem| #[trigger]
        work_in_views(
            w[(h, n)],
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            m,
        ) by {
        lemma_host_op(Call::Fill, b, args, waits, whole, h, n, i);
        assert forall|m: Mem| #[trigger]
            work_in_views(w[(dev(2), 0int)], contract_for(Call::Fill).events[0], cut_args(), m) by {
            lemma_fill_in_view(w, m);
        }
    }
}

/// The slot is no byte that the blind fill's event writes.
proof fn lemma_not_in_views(w: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        filled(w),
    ensures
        !host_works_in_views(
            pair_of(Call::Blind, Call::Copy),
            run_with(Call::Copy, cut_args(), ISet::empty(), true),
            w,
        ),
{
    let (a, b) = (Call::Blind, Call::Copy);
    let (d, r) = (pair_of(a, b), run_with(b, cut_args(), ISet::empty(), true));
    lemma_pair(a, b);
    lemma_run(b, cut_args(), ISet::empty(), true);
    lemma_logged(b, cut_args(), ISet::empty(), true);
    let (e, dst) = (contract_for(a).events[0], w[(dev(2), 0)]->Unit_dst);
    let (h, n, i, m) = (dev(2), 0int, 0int, empty_memory());
    assert(d.plans[0] == lone_plan(0) && contract_of(d, 0, 0) == contract_for(a));
    assert(r.trace.ops[i] == running_fill() && op_ref(running_fill()) == at(0, 0));
    assert(!work_in_views(w[(h, n)], e, cut_args(), m)) by {
        reveal(work_in_views);
        lemma_no_views(m, cut_args(), e.writes);
        assert(dst.addr() == cut_base(1) && dst.addrs().contains(cut_base(1)));
        assert(ints_hold(e.int_pre, m, cut_args()));
    }
    if host_works_in_views(d, r, w) {
        reveal(host_works_in_views);
        assert(logged(r.logs, h, n, op_ref(r.trace.ops[i])) && w.contains_key((h, n)));
        assert(work_in_views(
            w[(h, n)],
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            m,
        ));
    }
}

/// While the fill runs, memory changes outside its stores.
proof fn lemma_disturbed(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    requires
        fills(a),
    ensures
        !host_back_to_back(pair_of(a, b), run_with(b, args, waits, whole)),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    lemma_pair(a, b);
    lemma_run(b, args, waits, whole);
    let o = r.trace.ops[0];
    assert(o == running_fill() && d.plans[0] == lone_plan(0));
    assert(op_on_host(d, o)) by {
        reveal(op_on_host);
        assert(contract_of(d, 0, 0).events[0].launches[0].device == dev(2));
    }
    let x = cut_base(1);
    assert(slot().contains(cut_base(1)));
    if same_outside(o.event.m0, o.event.m1, o.event.stores) {
        assert(o.event.stores.complement().contains(x));
        assert(o.event.m0.bytes.contains_key(x) == o.event.m1.bytes.contains_key(x));
    }
    reveal(host_back_to_back);
}

// ---------------------------------------------------------------- The conditions of the memory row
/// **What a run keeps when no event of its plans states an integer fact**: every call met its
/// facts, of which there are none, and what collectives ask of the arguments
/// (`collective_facts_hold`) holds. `d` and `r` are any: the lemmas below show for the runs of this
/// group what it requires.
proof fn lemma_no_facts_kept(d: Deployment, r: Run)
    requires
        forall|q: nat, u: int, j: int|
            q < d.plans.len() && #[trigger] plan_event(d, q, u, j) ==> contract_of(
                d,
                q,
                u,
            ).events[j].int_pre.len() == 0,
        forall|k: int|
            0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).plan < d.plans.len(),
        forall|i: int|
            0 <= i < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).plan < d.plans.len()
                && plan_event(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
                r.trace.ops[i].local as int,
            ),
    ensures
        collective_facts_hold(d, r),
        entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int),
{
    assert(collective_facts_hold(d, r)) by {
        reveal(collective_facts_hold);
    }
    reveal(entry_facts_hold_below);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies #[trigger] op_entry_facts_hold(
        d,
        past_run(d, r),
        i,
    ) by {
        assert(past_run(d, r).trace.ops[i] == past_op(d, r, i));
        let o = r.trace.ops[i];
        assert(plan_event(d, o.plan, o.unit as int, o.local as int));
    }
}

/// The two plans: one unit each, which runs the plan's own contract, and no event states an integer
/// fact.
proof fn lemma_plans_state_none(a: Call, b: Call)
    ensures
        ({
            let d = pair_of(a, b);
            &&& d.plans.len() == 2
            &&& forall|q: nat, u: int, j: int|
                q < 2 && #[trigger] plan_event(d, q, u, j) ==> contract_of(
                    d,
                    q,
                    u,
                ).events[j].int_pre.len() == 0
            &&& forall|q: nat, u: int|
                q < 2 && 0 <= u < d.plans[q as int].units.len() ==> (
                #[trigger] d.plans[q as int].units[u]).contract == ContractId(q)
            &&& plan_event(d, 0, 0, 0) && plan_event(d, 1, 0, 0)
        }),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    assert(d.plans[0] == lone_plan(0) && d.plans[1] == lone_plan(1));
    assert forall|q: nat, u: int, j: int|
        q < 2 && #[trigger] plan_event(d, q, u, j) implies contract_of(
        d,
        q,
        u,
    ).events[j].int_pre.len() == 0 by {
        assert(d.plans[q as int] == lone_plan(q) && contract_of(d, q, u) == contract_for(
            call_at(a, b, q as int),
        ));
    }
    assert forall|q: nat, u: int| q < 2 && 0 <= u < d.plans[q as int].units.len() implies (
    #[trigger] d.plans[q as int].units[u]).contract == ContractId(q) by {
        assert(d.plans[q as int] == lone_plan(q));
    }
}

/// The two records and the ops name those plans.
proof fn lemma_run_names(b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    ensures
        ({
            let r = run_with(b, args, waits, whole);
            &&& forall|k: int|
                0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).plan < 2
            &&& forall|i: int|
                0 <= i < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).plan < 2
                    && r.trace.ops[i].unit == 0 && r.trace.ops[i].local == 0
        }),
{
    lemma_run(b, args, waits, whole);
}

/// The conditions of `host_memory_truthful` that no run of this group breaks: what a collective's
/// launches need of the arguments holds, and every call met its integer facts, of which there are
/// none.
proof fn lemma_kept(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    ensures
        collective_facts_hold(pair_of(a, b), run_with(b, args, waits, whole)),
        ({
            let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
            entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
        }),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    lemma_plans_state_none(a, b);
    lemma_run_names(b, args, waits, whole);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies (#[trigger] r.trace.ops[i]).plan
        < d.plans.len() && plan_event(
        d,
        r.trace.ops[i].plan,
        r.trace.ops[i].unit as int,
        r.trace.ops[i].local as int,
    ) by {
        assert(r.trace.ops[i].plan == 0 || r.trace.ops[i].plan == 1);
    }
    lemma_no_facts_kept(d, r);
}

/// All conditions of `host_memory_truthful` but the one numbered `but` hold, that one does not, and
/// the row's first conclusion is false, so the row says nothing of the run and stays true: 0 the
/// submission rules, 1 the arguments, 2 the seal, 3 one use, 4 own entries, 5 no race on the ops'
/// own pasts, 6 inside the views. That no call has a false fact has a control of its own
/// (`cut_assumption_controls`).
spec fn breaks_alone(
    but: int,
    d: Deployment,
    r: Run,
    w: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    breaks_both(but, but, d, r, w)
}

/// The same with two conditions that do not hold, `x` and `y`.
spec fn breaks_both(
    x: int,
    y: int,
    d: Deployment,
    r: Run,
    w: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& submission_prefix_rules(d, r) == (x != 0 && y != 0)
    &&& invocations_args_ok(d, r) == (x != 1 && y != 1)
    &&& seal_physical(d) == (x != 2 && y != 2)
    &&& host_buffers_have_one_use(d) == (x != 3 && y != 3)
    &&& host_entries_own(d, r) == (x != 4 && y != 4)
    &&& contracts_apart(d, past_run(d, r)) == (x != 5 && y != 5)
    &&& collective_facts_hold(d, r) && at_most_two_streams(d, r) && entry_facts_hold_below(
        d,
        past_run(d, r),
        r.trace.ops.len() as int,
    )
    &&& host_works_in_views(d, r, w) == (x != 6 && y != 6)
    &&& !host_back_to_back(d, r)
    &&& host_thread_logged(d, r, w) && host_memory_truthful(d, r, w)
}

/// No GPU's log has a second stream.
proof fn lemma_steps_stream(a: Call, b: Call, args: Args, waits: ISet<Wait>, whole: bool)
    ensures
        at_most_two_streams(pair_of(a, b), run_with(b, args, waits, whole)),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
    lemma_pair(a, b);
    lemma_run(b, args, waits, whole);
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && !is_host(d.devices, x) && 0 <= n < r.logs[x].len() && !(
        r.logs[x][n] is Saw) implies entry_stream(#[trigger] r.logs[x][n]) == Some(0nat) by {
        assert(x == row_of(b) && n == 0 && r.logs[x] == seq![
            entry_for(1, 4, words_received_by_call(b, args), waits),
        ]);
    }
    lemma_one_stream(d, r, 0);
}

/// What every run of this group has: the host's entries are its own, its thread's row holds and
/// memory changed outside the fill's stores. The work it did kept to its event's views when the
/// event names the slot.
proof fn lemma_shared(
    a: Call,
    b: Call,
    args: Args,
    waits: ISet<Wait>,
    whole: bool,
    w: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        filled(w),
        fills(a) && beside(b) && (whole ==> one_call(b)),
    ensures
        host_entries_own(pair_of(a, b), run_with(b, args, waits, whole)) && host_order_ok(
            pair_of(a, b),
            run_with(b, args, waits, whole),
        ),
        host_thread_logged(pair_of(a, b), run_with(b, args, waits, whole), w),
        !host_back_to_back(pair_of(a, b), run_with(b, args, waits, whole)),
        a is Fill ==> host_works_in_views(pair_of(a, b), run_with(b, args, waits, whole), w),
        collective_facts_hold(pair_of(a, b), run_with(b, args, waits, whole)),
        at_most_two_streams(pair_of(a, b), run_with(b, args, waits, whole)),
        ({
            let (d, r) = (pair_of(a, b), run_with(b, args, waits, whole));
            entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
        }),
{
    lemma_kept(a, b, args, waits, whole);
    lemma_steps_stream(a, b, args, waits, whole);
    lemma_thread_facts(a, b, args, waits, whole);
    lemma_thread_row(a, b, args, waits, whole, w);
    lemma_disturbed(a, b, args, waits, whole);
    if a is Fill {
        lemma_in_views(b, args, waits, whole, w);
    }
}

/// Two unordered ops whose contracts name one byte race.
proof fn lemma_sets_race(d: Deployment, r: Run, x: Addr)
    requires
        r.trace.ops.len() == 2,
        !hb(d, run_fences(r), r.trace, 0, 1) && !hb(d, run_fences(r), r.trace, 1, 0),
        contract_writes(d, r, 0).contains(x) && contract_consults(d, r, 1).contains(x),
    ensures
        !contracts_apart(d, r),
{
    assert(ops_unordered(d, r, 0, 1));
    reveal(contracts_apart);
}

/// Both contracts of the fill and the copy name the slot and nothing orders the calls.
proof fn lemma_race()
    ensures
        !contracts_apart(
            pair_of(Call::Fill, Call::Copy),
            past_run(
                pair_of(Call::Fill, Call::Copy),
                run_with(Call::Copy, cut_args(), ISet::empty(), true),
            ),
        ),
{
    let (a, b) = (Call::Fill, Call::Copy);
    let (d, r) = (pair_of(a, b), run_with(b, cut_args(), ISet::empty(), true));
    assert(r.trace.ops.len() == 2) by {
        lemma_run(b, cut_args(), ISet::empty(), true);
    }
    lemma_unordered(a, b, cut_args(), true, 0, 1);
    lemma_unordered(a, b, cut_args(), true, 1, 0);
    lemma_fill_names(a, b, cut_args(), ISet::empty());
    lemma_other_names(a, b, cut_args(), ISet::empty());
    assert(slot().contains(cut_base(1)));
    lemma_past_hb(d, r, 0, 1);
    lemma_past_hb(d, r, 1, 0);
    lemma_sets_race(d, past_run(d, r), cut_base(1));
}

/// **A GPU write beside a host fill.** Nothing orders the two calls and both name the slot. The
/// host thread's row and `host_order_ok` hold, and `host_back_to_back`, which speaks of memory,
/// does not.
proof fn control_gpu_write_beside_a_fill(w: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        filled(w),
    ensures
        breaks_alone(
            5,
            pair_of(Call::Fill, Call::Copy),
            run_with(Call::Copy, cut_args(), ISet::empty(), true),
            w,
        ),
        host_order_ok(
            pair_of(Call::Fill, Call::Copy),
            run_with(Call::Copy, cut_args(), ISet::empty(), true),
        ),
{
    let (a, b, args, none) = (Call::Fill, Call::Copy, cut_args(), ISet::<Wait>::empty());
    lemma_shared(a, b, args, none, true, w);
    lemma_rules(a, b, args, true);
    lemma_args_right(a, b, none, true);
    lemma_sealed(a, b);
    lemma_one_use(a, b);
    lemma_race();
    let (d, r) = (pair_of(a, b), run_with(b, args, none, true));
    lemma_race_whole(d, past_run(d, r));
    assert(r.trace.ops.len() == 2) by {
        lemma_run(b, args, none, true);
    }
    assert forall|i: int, n: int| !#[trigger] hb(d, run_fences(r), r.trace, i, n) by {
        lemma_unordered(a, b, args, true, i, n);
    }
    reveal(host_memory_truthful);
}

/// **A write beside the unit that reads.** The unit of op 0 reads the slot, and nothing orders the
/// copy into the slot before or after it. `source_contract_unwritten` is false, so the memory row
/// says nothing of what the unit's source held. No op before the unit stored there, so the form
/// over the stores of earlier ops (`source_unwritten`) holds of the same run and would miss it.
proof fn control_unordered_write_into_a_source() -> (w: HostWorkEntry)
    ensures
        ({
            let (d, r) = (
                pair_of(Call::Fill, Call::Copy),
                run_with(Call::Copy, cut_args(), ISet::empty(), true),
            );
            &&& source_byte(w, cut_base(1)) is Some
            &&& !hb(d, run_fences(r), r.trace, 0, 1) && !hb(d, run_fences(r), r.trace, 1, 0)
            &&& !source_contract_unwritten(d, r, w, 0)
            &&& source_unwritten(r, w, 0)
        }),
{
    let (a, b, args, none) = (Call::Fill, Call::Copy, cut_args(), ISet::<Wait>::empty());
    let (d, r) = (pair_of(a, b), run_with(b, args, none, true));
    let src = DevRange::lemma_dev_range(2, 512, 4);
    let bytes = seq![2u8, 2, 2, 2];
    let w = HostWorkEntry::Unit { src: src@, from: bytes, dst: src@, after: bytes };
    lemma_run(b, args, none, true);
    lemma_unordered(a, b, args, true, 0, 1);
    lemma_unordered(a, b, args, true, 1, 0);
    lemma_other_names(a, b, args, none);
    assert(slot().contains(cut_base(1)));
    assert(src.addrs().contains(cut_base(1)));
    assert(source_byte(w, cut_base(1)) is Some);
    assert(contract_writes(d, past_run(d, r), 1).contains(cut_base(1)));
    reveal(source_contract_unwritten);
    reveal(source_unwritten);
    w
}

/// The copy's entry names a wait for the fill.
spec fn named_wait() -> ISet<Wait> {
    only(Wait::HostObserved(at(0, 0), dev(2)))
}

/// An entry that names a host-seen wait gives a fence.
proof fn lemma_named_fence(r: Run, a: (EventRef, DeviceId), b: (EventRef, DeviceId))
    requires
        logged(r.logs, b.1, 0, b.0),
        entry_waits(r.logs[b.1][0]).contains(Wait::HostObserved(a.0, a.1)),
    ensures
        run_fences(r).contains((a.0, b.0)),
{
    assert(host_seen_wait(r.logs, a, b)) by {
        reveal(host_seen_wait);
    }
    assert(waits_for(r.logs, a, b)) by {
        reveal(waits_for);
        reveal(wait_kind);
    }
    reveal(run_fences);
    reveal(submitted_waits);
    let p = (a.0, b.0);
    assert(waits_for(r.logs, (p.0, a.1), (p.1, b.1)));
}

/// One edge is a path.
proof fn lemma_edge_path(d: Deployment, f: Fences, t: DeviceTrace)
    requires
        t.ops.len() == 2,
        hb_edge(d, f, t.ops[0], t.ops[1]),
    ensures
        hb(d, f, t, 0, 1),
{
    hide(hb_edge);
    let path = seq![0int, 1];
    assert(path.len() == 2 && path[0] == 0 && path.last() == 1 && path[1] == 1);
}

/// Two ops with a fence between them are in order.
proof fn lemma_fenced(d: Deployment, r: Run)
    requires
        r.trace.ops.len() == 2,
        run_fences(r).contains((op_ref(r.trace.ops[0]), op_ref(r.trace.ops[1]))),
    ensures
        contracts_apart(d, past_run(d, r)),
{
    lemma_edge_path(d, run_fences(r), r.trace);
    lemma_past_hb(d, r, 0, 1);
    lemma_not_unordered(d, past_run(d, r), 0, 1);
    lemma_not_unordered(d, past_run(d, r), 1, 0);
    lemma_ordered_apart(d, past_run(d, r));
}

/// Happens-before believes a wait that an entry names, whether or not a call made it: the two calls
/// are ordered, so their contracts are apart.
proof fn lemma_wait_orders(a: Call, b: Call, args: Args)
    requires
        one_call(b),
    ensures
        contracts_apart(
            pair_of(a, b),
            past_run(pair_of(a, b), run_with(b, args, named_wait(), true)),
        ),
{
    let r = run_with(b, args, named_wait(), true);
    lemma_run(b, args, named_wait(), true);
    lemma_logged(b, args, named_wait(), true);
    let s = r.logs[dev(1)][0];
    assert(s == entry_for(1, 4, words_received_by_call(b, args), named_wait()));
    assert(entry_waits(s) == named_wait());
    lemma_named_fence(r, (at(0, 0), dev(2)), (at(1, 0), dev(1)));
    assert(op_ref(running_fill()) == at(0, 0) && op_ref(other_op()) == at(1, 0));
    assert(r.trace.ops[0] == running_fill() && r.trace.ops[1] == other_op());
    lemma_fenced(pair_of(a, b), r);
}

/// The call that made the entry held no token that the fill was done, so the wait is not known.
proof fn lemma_wait_unknown(a: Call, b: Call, args: Args)
    requires
        fills(a) && one_call(b),
    ensures
        !submission_prefix_rules(pair_of(a, b), run_with(b, args, named_wait(), true)),
{
    let (d, r) = (pair_of(a, b), run_with(b, args, named_wait(), true));
    lemma_run(b, args, named_wait(), true);
    lemma_logged(b, args, named_wait(), true);
    lemma_parts(a, b, args, named_wait(), true);
    assert(!complete(d, r, r.sid, done_at(r, dev(1), 0), at(0, 0))) by {
        reveal(complete);
        reveal(knew_done);
        assert(parts(d, r, at(0, 0)).contains(dev(2)));
        assert(!done_at(r, dev(1), 0).contains((r.sid, at(0, 0), dev(2))));
    }
    assert(!waits_backed_by_tokens(d, r)) by {
        reveal(waits_backed_by_tokens);
        assert(entry_waits(r.logs[dev(1)][0]).contains(Wait::HostObserved(at(0, 0), dev(2))));
    }
    reveal(submission_prefix_rules);
}

/// **A wait in the log that no call made.** The copy's entry says that the host saw the fill done,
/// and the call held no such evidence. `contracts_apart` takes the entry's word for it.
proof fn control_wait_never_made(w: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        filled(w),
    ensures
        breaks_alone(
            0,
            pair_of(Call::Fill, Call::Copy),
            run_with(Call::Copy, cut_args(), named_wait(), true),
            w,
        ),
{
    let (a, b, args) = (Call::Fill, Call::Copy, cut_args());
    lemma_shared(a, b, args, named_wait(), true, w);
    lemma_wait_unknown(a, b, args);
    lemma_args_right(a, b, named_wait(), true);
    lemma_sealed(a, b);
    lemma_one_use(a, b);
    lemma_wait_orders(a, b, args);
    reveal(host_memory_truthful);
}

/// Two rows of one machine with one address number are refused.
proof fn lemma_number_clash(d: Deployment, r: Run, k: int, x: Addr, y: Addr)
    requires
        0 <= k < r.invocations.len(),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            BufferId(0),
        ).contains(x),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            BufferId(1),
        ).contains(y),
        x.device != y.device && x.offset == y.offset,
        x.device.0 < d.devices.len() && y.device.0 < d.devices.len()
            && d.devices[x.device.0 as int].node == d.devices[y.device.0 as int].node,
    ensures
        !invocations_args_ok(d, r),
{
    reveal(addresses_apart);
}

/// GPU 1's buffer and the slot have one address number on one machine.
proof fn lemma_shared_number(a: Call, b: Call, whole: bool)
    ensures
        !invocations_args_ok(pair_of(a, b), run_with(b, moved_args(), ISet::empty(), whole)),
{
    let (d, r) = (pair_of(a, b), run_with(b, moved_args(), ISet::empty(), whole));
    lemma_pair(a, b);
    lemma_run(b, moved_args(), ISet::empty(), whole);
    assert(d.plans[1] == lone_plan(1));
    assert(d.devices[1].node == d.devices[2].node) by {
        reveal(pair_of);
    }
    lemma_args_fit(d, 1, moved_args());
    assert(slot().contains(cut_base(1)));
    lemma_number_clash(d, r, 1, Addr { device: dev(1), offset: 512 }, cut_base(1));
}

/// **A slot under a GPU's address.** The record gives GPU 1's own buffer the slot's address number,
/// on the same machine, so the kernel's bytes land in the slot. By row and number they are other
/// bytes, and `contracts_apart` tells bytes apart so.
proof fn control_slot_under_a_gpu_address(w: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        filled(w),
    ensures
        breaks_alone(
            1,
            pair_of(Call::Fill, Call::Kernel),
            run_with(Call::Kernel, moved_args(), ISet::empty(), true),
            w,
        ),
{
    let (a, b, args, none) = (Call::Fill, Call::Kernel, moved_args(), ISet::<Wait>::empty());
    lemma_shared(a, b, args, none, true, w);
    lemma_rules(a, b, args, true);
    lemma_shared_number(a, b, true);
    lemma_sealed(a, b);
    lemma_one_use(a, b);
    lemma_apart(a, b, args, none);
    reveal(host_memory_truthful);
}

/// A kernel that is handed the address of a buffer that its contract does not name is not sealed.
proof fn lemma_not_sealed(a: Call)
    ensures
        !seal_physical(pair_of(a, Call::Stray)),
{
    let d = pair_of(a, Call::Stray);
    lemma_pair(a, Call::Stray);
    lemma_touches(Call::Stray, BufferId(1));
    let e = contract_of(d, 1, 0).events[0];
    assert(d.plans[1] == lone_plan(1) && e == contract_for(Call::Stray).events[0]);
    assert(!event_launches_ok(d.devices, d.plans[1].frame, e)) by {
        reveal(event_launches_ok);
        assert(e.launches[0].slots[0] == ptr_to(1) && e.reads.len() == 0 && e.writes.len() == 0);
        assert(!event_accesses(e, BufferId(1))) by {
            reveal(event_accesses);
        }
    }
    if seal_physical(d) {
        let (q, u, j) = (1int, 0int, 0int);
        assert(events_touch_own_devices(d));
        assert(event_launches_ok(
            d.devices,
            d.plans[q].frame,
            contract_of(d, q as nat, u).events[j],
        ));
    }
}

/// **A kernel with an address that its contract does not name.** It was handed the slot's address
/// and writes there. Its contract names no buffer, so `contracts_apart` compares nothing with the
/// fill's, though nothing orders the two calls; and no rule about host buffers sees a call that
/// names none.
proof fn control_kernel_with_a_stray_address(w: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        filled(w),
    ensures
        breaks_alone(
            2,
            pair_of(Call::Fill, Call::Stray),
            run_with(Call::Stray, cut_args(), ISet::empty(), true),
            w,
        ),
{
    let (a, b, args, none) = (Call::Fill, Call::Stray, cut_args(), ISet::<Wait>::empty());
    lemma_shared(a, b, args, none, true, w);
    lemma_rules(a, b, args, true);
    lemma_args_right(a, b, none, true);
    lemma_not_sealed(a);
    lemma_one_use(a, b);
    lemma_apart(a, b, args, none);
    reveal(host_memory_truthful);
}

/// The collective, or the other thread's copy, names the slot and is neither host code on its own
/// row nor a driver's copy.
proof fn lemma_two_uses(a: Call, b: Call)
    requires
        b is Joint || b is Thread,
    ensures
        !host_buffers_have_one_use(pair_of(a, b)),
{
    let d = pair_of(a, b);
    lemma_pair(a, b);
    lemma_places();
    lemma_touches(b, BufferId(1));
    assert(d.plans[1] == lone_plan(1) && contract_of(d, 1, 0) == contract_for(b));
    assert(names_host_buffer(d, 1, 0, 0, BufferId(1))) by {
        reveal(names_host_buffer);
    }
    let e = contract_of(d, 1, 0).events[0];
    assert(e.launches == launches_of(b) && !host_run(d, e) && !driver_copy(d, e));
    assert(!host_buffer_users(d, 1, BufferId(1))) by {
        reveal(host_buffer_users);
    }
    reveal(host_buffers_have_one_use);
}

/// No two calls of a trace that holds only the fill race.
proof fn lemma_fill_alone(a: Call, b: Call, args: Args, waits: ISet<Wait>)
    ensures
        contracts_apart(pair_of(a, b), past_run(pair_of(a, b), run_with(b, args, waits, false))),
{
    lemma_run(b, args, waits, false);
    reveal(contracts_apart);
}

/// **Half of a collective on a slot.** The collective is of the next record, on GPU 1 and the
/// slot's own row, and only GPU 1's part has started. It breaks two conditions: the submission
/// rules refuse the half beside a fill whose contract names the slot, and the slot has a use that
/// is neither host code nor a driver's copy.
proof fn control_collective_on_a_slot(w: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        filled(w),
    ensures
        breaks_both(
            0,
            3,
            pair_of(Call::Fill, Call::Joint),
            run_with(Call::Joint, cut_args(), ISet::empty(), false),
            w,
        ),
{
    let (a, b, args, none) = (Call::Fill, Call::Joint, cut_args(), ISet::<Wait>::empty());
    lemma_shared(a, b, args, none, false, w);
    lemma_half_refused();
    lemma_args_right(a, b, none, false);
    lemma_sealed(a, b);
    lemma_two_uses(a, b);
    lemma_fill_alone(a, b, args, none);
    reveal(host_memory_truthful);
}

/// **Another thread's copy into a slot.** Host row 0 copies into the slot, a buffer of host row 2,
/// and has begun; its call is not done, so the trace does not name it. `runs_early` counts work of
/// a host row's own and halves of collectives, and this is one launch with a peer, so no submission
/// rule sees it. That a host buffer has one use refuses it.
proof fn control_copy_by_another_thread(w: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        filled(w),
    ensures
        breaks_alone(
            3,
            pair_of(Call::Fill, Call::Thread),
            run_with(Call::Thread, cut_args(), ISet::empty(), false),
            w,
        ),
{
    let (a, b, args, none) = (Call::Fill, Call::Thread, cut_args(), ISet::<Wait>::empty());
    lemma_shared(a, b, args, none, false, w);
    lemma_rules(a, b, args, false);
    lemma_args_right(a, b, none, false);
    lemma_sealed(a, b);
    lemma_two_uses(a, b);
    lemma_fill_alone(a, b, args, none);
    reveal(host_memory_truthful);
}

/// **A fill of a slot that its own event does not name.** The copy's write of the slot then meets
/// no contract, so `contracts_apart` holds, though the two calls write one place and nothing orders
/// them.
proof fn control_fill_outside_its_views(w: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        filled(w),
    ensures
        breaks_alone(
            6,
            pair_of(Call::Blind, Call::Copy),
            run_with(Call::Copy, cut_args(), ISet::empty(), true),
            w,
        ),
{
    let (a, b, args, none) = (Call::Blind, Call::Copy, cut_args(), ISet::<Wait>::empty());
    lemma_shared(a, b, args, none, true, w);
    lemma_rules(a, b, args, true);
    lemma_args_right(a, b, none, true);
    lemma_sealed(a, b);
    lemma_one_use(a, b);
    lemma_apart(a, b, args, none);
    lemma_not_in_views(w);
    reveal(host_memory_truthful);
}

// ---------------------------------------------------------------- One host entry ran one op
/// Record 0's event, done.
spec fn done_op() -> DeviceOp {
    ran(
        0,
        EventExecution {
            m0: empty_memory(),
            m1: empty_memory(),
            loads: ISet::empty(),
            stores: ISet::empty(),
        },
    )
}

/// One record, whose event is twice in the trace. Host row 2 logged it, and GPU 1 too if `both`.
spec fn twice(both: bool) -> Run {
    let entry = seq![entry_for(0, 3, bare_call(), ISet::empty())];
    let host = IMap::<DeviceId, SubmitLog>::empty().insert(dev(2), entry);
    Run {
        invocations: seq![invocation_for(0, cut_args())],
        trace: DeviceTrace { mem0: empty_memory(), ops: seq![done_op(), done_op()] },
        ..run_of(
            if both {
                host.insert(dev(1), entry)
            } else {
                host
            },
        )
    }
}

/// What the logs hold.
proof fn lemma_twice(both: bool)
    ensures
        ({
            let r = twice(both);
            &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
                logged(r.logs, x, n, e) <==> n == 0 && e == at(0, 0) && (x == dev(2) || (both && x
                    == dev(1)))
            &&& forall|x: DeviceId, n: int, k: Know| !#[trigger] knew(r, x, n, k)
            &&& submissions_at_most_once(r)
            &&& op_ref(r.trace.ops[0]) == at(0, 0) && op_ref(r.trace.ops[1]) == at(0, 0)
        }),
{
    reveal(entry_has);
    reveal(submissions_at_most_once);
}

/// Record 0's event under plan 0.
proof fn lemma_twice_event(c: Call, both: bool)
    requires
        c is Fill || c is Pair,
    ensures
        ({
            let (d, r) = (pair_of(c, Call::Copy), twice(both));
            &&& forall|e: EventRef| #[trigger] is_event(d, r, e) <==> e == at(0, 0)
            &&& event_of(d, r, at(0, 0)) == contract_for(c).events[0]
            &&& forall|x: DeviceId| #[trigger]
                parts(d, r, at(0, 0)).contains(x) <==> x == dev(2) || (c is Pair && x == dev(1))
        }),
{
    lemma_pair(c, Call::Copy);
    let (d, r) = (pair_of(c, Call::Copy), twice(both));
    assert(d.plans[0] == lone_plan(0) && r.invocations[0].plan == 0);
    let ls = launches_of(c);
    assert(event_of(d, r, at(0, 0)).launches == ls && ls[0].device == dev(2));
    if c is Pair {
        assert(ls[1].device == dev(1));
    }
}

/// The host's log is in order, and it names the op that ran twice.
proof fn lemma_twice_host(c: Call, both: bool)
    requires
        c is Fill || c is Pair,
    ensures
        host_order_ok(pair_of(c, Call::Copy), twice(both)) && host_waits_ran(
            pair_of(c, Call::Copy),
            twice(both),
        ),
        host_parts_logged(pair_of(c, Call::Copy), twice(both)) && host_named(
            pair_of(c, Call::Copy),
            twice(both),
            0,
        ),
{
    let (d, r) = (pair_of(c, Call::Copy), twice(both));
    lemma_pair(c, Call::Copy);
    lemma_twice(both);
    lemma_twice_event(c, both);
    reveal(knew_done);
    reveal(host_order_ok);
    reveal(host_waits_ran);
    assert(logged(r.logs, dev(2), 0, op_ref(r.trace.ops[0])) && logged(
        r.logs,
        dev(2),
        0,
        op_ref(r.trace.ops[1]),
    ));
    reveal(host_parts_logged);
    reveal(host_named);
}

/// A call without words is what each launch of these events expects.
proof fn lemma_twice_sents(c: Call, both: bool, l: int)
    requires
        c is Fill || c is Pair,
        0 <= l < launches_of(c).len(),
    ensures
        calls_match_launches(
            pair_of(c, Call::Copy),
            twice(both),
            at(0, 0),
            launches_of(c)[l].device,
            seq![bare_call()],
        ),
{
    let (d, r, ls) = (pair_of(c, Call::Copy), twice(both), launches_of(c));
    lemma_twice_event(c, both);
    if c is Fill {
        lemma_one_on(ls);
    } else {
        lemma_two_on(ls);
    }
    lemma_no_words(ls[l], cut_args());
    assert(sent_matches(d, r, at(0, 0), l, bare_call())) by {
        reveal(sent_matches);
        assert(r.invocations[0].units[0].events[0].m0 == empty_memory());
    }
    assert(launches_on(ls, ls[l].device) == seq![l]);
    reveal(calls_match_launches);
}

/// **One occurrence in the logs of two rows.** The host ran the fill, and the engine handed the
/// same occurrence to GPU 1, which is no part of it. No log has it twice and the host's entry is
/// its own row's, yet two ops have one name.
proof fn control_occurrence_on_two_rows()
    ensures
        ({
            let (d, r) = (pair_of(Call::Fill, Call::Copy), twice(true));
            &&& submissions_at_most_once(r) && host_entries_own(d, r)
            &&& !submitted_launches_ok(d, r)
            &&& host_named(d, r, 0) && op_ref(r.trace.ops[0]) == op_ref(r.trace.ops[1])
        }),
{
    let (d, r) = (pair_of(Call::Fill, Call::Copy), twice(true));
    lemma_pair(Call::Fill, Call::Copy);
    lemma_twice(true);
    lemma_twice_event(Call::Fill, true);
    lemma_twice_host(Call::Fill, true);
    reveal(host_entries_own);
    assert(r.logs[dev(1)][0] is Op && r.logs.contains_key(dev(1)));
    assert(!parts(d, r, at(0, 0)).contains(dev(1)));
}

/// **An event with parts on a host row and on a GPU.** Each row logged its own part, so every entry
/// is right, and each part ran on its own: two ops have one name.
proof fn control_event_of_two_rows()
    ensures
        ({
            let (d, r) = (pair_of(Call::Pair, Call::Copy), twice(true));
            &&& submissions_at_most_once(r) && submitted_launches_ok(d, r)
            &&& !host_entries_own(d, r)
            &&& host_named(d, r, 0) && op_ref(r.trace.ops[0]) == op_ref(r.trace.ops[1])
        }),
{
    let (d, r) = (pair_of(Call::Pair, Call::Copy), twice(true));
    lemma_pair(Call::Pair, Call::Copy);
    lemma_twice(true);
    lemma_twice_event(Call::Pair, true);
    lemma_twice_host(Call::Pair, true);
    lemma_twice_sents(Call::Pair, true, 0);
    lemma_twice_sents(Call::Pair, true, 1);
    assert(launches_of(Call::Pair)[0].device == dev(2) && launches_of(Call::Pair)[1].device == dev(
        1,
    ));
    assert(d.plans[0] == lone_plan(0));
    assert(submitted_launches_ok(d, r));
    assert(!host_entries_own(d, r)) by {
        reveal(host_entries_own);
        assert(logged(r.logs, dev(2), 0, at(0, 0)) && parts(d, r, at(0, 0)).contains(dev(1)));
    }
}

/// **One host entry ran one op**: a trace with the fill in it twice, which the host logged once and
/// no other row logged, is refused. Every condition of the clause holds, and so do the row's two
/// other clauses, so it is that clause alone that refuses.
proof fn control_host_entry_ran_twice(w: IMap<(DeviceId, int), HostWorkEntry>)
    ensures
        ({
            let (d, r) = (pair_of(Call::Fill, Call::Copy), twice(false));
            &&& submissions_at_most_once(r) && host_entries_own(d, r) && submitted_launches_ok(d, r)
            &&& host_order_ok(d, r) && host_waits_ran(d, r) && host_parts_logged(d, r)
            &&& !host_thread_logged(d, r, w)
        }),
{
    let (d, r) = (pair_of(Call::Fill, Call::Copy), twice(false));
    lemma_pair(Call::Fill, Call::Copy);
    lemma_twice(false);
    lemma_twice_event(Call::Fill, false);
    lemma_twice_host(Call::Fill, false);
    lemma_twice_sents(Call::Fill, false, 0);
    assert(launches_of(Call::Fill)[0].device == dev(2) && d.plans[0] == lone_plan(0));
    assert(host_entries_own(d, r)) by {
        reveal(host_entries_own);
    }
    assert(submitted_launches_ok(d, r));
    reveal(host_thread_logged);
}

} // verus!
