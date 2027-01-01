//! **Four calls, one of each kind**: the host's own work fills two staged bytes, an upload lays two
//! bytes on page 1 of the kept table, a program gives the four rows of a result, and a read brings
//! them to the host. Each of the four predicates in `keeps_events` can be true, and each is false
//! when a call of its kind covers one byte more than its event names, whatever the other three do.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::keeps_events::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What call `i` may write.
pub(crate) open spec fn target(i: int) -> View {
    if i == 0 {
        written(3, 0, 2)
    } else if i == 1 {
        written(0, 2, 2)
    } else if i == 2 {
        written(1, 0, 4)
    } else {
        written(3, 4, 4)
    }
}

/// The bytes of that view.
pub(crate) open spec fn target_range(i: int) -> MemRange {
    if i == 0 {
        MemRange { device: host(), base: 0, len: 2 }
    } else if i == 1 {
        range(2, 2)
    } else if i == 2 {
        range(256, 4)
    } else {
        MemRange { device: host(), base: 4, len: 4 }
    }
}

/// The array that call `i` gave: over its range, or one byte longer when it is call `longer`.
pub(crate) open spec fn result(i: int, longer: int) -> Laid {
    let r = target_range(i);
    let len = if i == longer {
        r.len + 1
    } else {
        r.len
    };
    Laid { at: MemRange { len, ..r }, bytes: Seq::new(len, |k: int| 7u8) }
}

/// What call `i` did.
pub(crate) open spec fn effect(i: int, longer: int) -> CallEffect {
    let a = result(i, longer);
    if i == 0 {
        CallEffect::Host(seq![fresh(a)], ISet::empty())
    } else if i == 1 {
        CallEffect::Upload(a)
    } else if i == 2 {
        CallEffect::Program(seq![fresh(a)], ISet::empty())
    } else {
        CallEffect::Read(a)
    }
}

/// The arrays that the backend held at call `i`: the kept table and what each call before gave.
pub(crate) open spec fn held_at(i: int, longer: int) -> Seq<Laid> {
    seq![kept()] + Seq::new(i as nat, |k: int| result(k, longer))
}

/// The four calls, all ended.
pub(crate) open spec fn four(longer: int) -> History {
    History {
        start: seq![kept()],
        acts: Seq::new(
            4,
            |i: int|
                BegunCall {
                    at: EventRef { step: 0, unit: i as nat, local: 0 },
                    plan: 0,
                    event: event(i as u8, 1, Seq::empty(), seq![target(i)]),
                    args: places(),
                    sent: IMap::empty(),
                    held: held_at(i, longer),
                    work: effect(i, longer),
                    running: ISet::empty(),
                },
        ),
    }
}

/// What call `i` may write, at any memory.
proof fn lemma_target(m: Mem, i: int)
    requires
        0 <= i < 4,
    ensures
        views_write_bytes(m, places(), seq![target(i)]) == target_range(i).addrs(),
{
    let (b, from, len) = if i == 0 {
        (3nat, 0int, 2nat)
    } else if i == 1 {
        (0nat, 2int, 2nat)
    } else if i == 2 {
        (1nat, 0int, 4nat)
    } else {
        (3nat, 4int, 4nat)
    };
    lemma_one_write(m, places(), target(i));
    lemma_piece_writes(m, places(), b, from, len);
}

/// The byte behind its range is in the array of the longer call, and in no other.
proof fn lemma_one_more(longer: int, i: int)
    requires
        0 <= i < 4,
    ensures
        result(i, longer).at.addrs().subset_of(target_range(i).addrs()) <==> i != longer,
{
    let r = target_range(i);
    let next = Addr { device: r.device, offset: (r.base + r.len) as int };
    assert(!r.addrs().contains(next));
    assert(i == longer ==> result(i, longer).at.addrs().contains(next));
}

/// Call `i` did what is asked of its kind just when it is not the longer one.
proof fn lemma_call(longer: int, i: int)
    requires
        0 <= i < 4,
    ensures
        ended(four(longer).acts[i]),
        i < 2 ==> (stays_in_writes(four(longer).acts[i]) <==> i != longer),
        i >= 2 ==> (act_keeps_event(four(longer), i) <==> i != longer),
{
    let h = four(longer);
    let (a, before) = (h.acts[i], h.acts[i].held);
    let g = fresh(result(i, longer));
    assert(results_of(a.work) =~= seq![g]);
    assert(run_of_act(a) == gave(before, g));
    lemma_one_more(longer, i);
    if i < 2 {
        lemma_after(before, g);
        assert(ranges(run_of_act(a).given()) =~= g.array.at.addrs()) by {
            assert forall|x: Addr| ranges(seq![g.array]).contains(x) <==> covers(g.array, x) by {
                lemma_one_array(g.array, x);
            }
        }
        assert forall|m: Mem| #[trigger]
            views_write_bytes(m, a.args, a.event.writes) == target_range(i).addrs() by {
            lemma_target(m, i);
        }
        reveal(stays_in_writes);
        let m = mem_of(before);
        assert(ints_hold(a.event.int_pre, m, a.args));
        assert(views_write_bytes(m, a.args, a.event.writes) == target_range(i).addrs());
    } else {
        lemma_target(mem_of(before), i);
        lemma_new(before, g.array);
        lemma_program(a.event, before, g);
        reveal(act_keeps_event);
        reveal(result_keeps);
    }
}

/// What lay there when call `i` began is what the backend held.
proof fn lemma_held(longer: int, i: int)
    requires
        0 <= i <= 4,
    ensures
        laid_before(four(longer), i) == held_at(i, longer),
    decreases i,
{
    let h = four(longer);
    reveal_with_fuel(laid_before, 2);
    if i == 0 {
        assert(held_at(0, longer) =~= seq![kept()]);
    } else {
        lemma_held(longer, i - 1);
        let a = h.acts[i - 1];
        assert(results_of(a.work) =~= seq![fresh(result(i - 1, longer))]);
        assert(run_of_act(a).given() =~= seq![result(i - 1, longer)]);
        assert(run_of_act(a).after() =~= held_at(i, longer));
    }
}

/// **Each hole can be true, and is false for its own reason**: of the four predicates only the one
/// of the longer call's kind is.
pub(crate) proof fn each_kind_is_judged(longer: int)
    ensures
        host_work_stays_in_writes(four(longer)) <==> longer != 0,
        uploads_stay_in_writes(four(longer)) <==> longer != 1,
        programs_keep_events(four(longer)) <==> longer != 2,
        reads_keep_events(four(longer)) <==> longer != 3,
        acts_keep_events(four(longer)) <==> !(0 <= longer < 4),
        held_is_memory(four(longer)),
{
    let h = four(longer);
    assert forall|i: int| 0 <= i < 4 implies ended(#[trigger] h.acts[i]) && (i < 2 ==> (
    stays_in_writes(h.acts[i]) <==> i != longer)) && (i >= 2 ==> (act_keeps_event(h, i) <==> i
        != longer)) by {
        lemma_call(longer, i);
    }
    assert(h.acts[0].work is Host && h.acts[1].work is Upload && h.acts[2].work is Program
        && h.acts[3].work is Read);
    reveal(host_work_stays_in_writes);
    reveal(uploads_stay_in_writes);
    reveal(programs_keep_events);
    reveal(reads_keep_events);
    reveal(acts_keep_events);
    assert forall|i: int| 0 <= i < 4 implies mem_of((#[trigger] h.acts[i]).held) == mem_of(
        laid_before(h, i),
    ) by {
        lemma_held(longer, i);
    }
    reveal(held_is_memory);
}

} // verus!
