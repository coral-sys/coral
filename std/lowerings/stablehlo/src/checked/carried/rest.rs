//! **The rest of a store of states** (`lemma_states_rest`): every unit that the event does not name
//! comes back to the bit. The event names the unit of each live request (`written`), and the
//! program leaves the others alone (`leaves_units`): our own store of the kept inputs by the
//! contract's fact that no two requests write one unit (`lemma_put_rests`), the pinned kernel's
//! store of memories by what is believed of the kernel (`lemma_memories_rest`).
#[cfg(verus_keep_ghost)]
use super::super::{
    attended::said::word,
    bytes::{kept::stays, result_rests},
};
#[cfg(verus_keep_ghost)]
use super::{facts::*, view::*, written::*};
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::decoded_by, bytes::*, recurrent_call::*, recurrent_left::*, recurrent_step::*,
    states_left::*,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// **What is found of a store of states**: the program has it there, the launch's pointers are to
/// it, the contract speaks of its table, and write view `n` has the units that are written.
#[verifier::opaque]
pub(crate) open spec fn store_found(
    p: Program,
    k: KernelContract,
    s: StoreOfStates,
    (t, seen, n): (StatesSeen, StoreSeen, int),
) -> bool {
    &&& states_lie(p, s) && states_point(p, k, s) && is_store_of(s.at, t, seen)
    &&& tables_stand(k, t) && seen.unit() <= i64::MAX
    &&& 0 <= n < k.events[0].writes.len() && writes_units(k.events[0].writes[n], t, seen)
}

/// The contract's facts say that no two requests leave their states in one unit, but in the first.
pub(crate) proof fn lemma_goals_said(
    k: KernelContract,
    at: StatesIn,
    t: StatesSeen,
    seen: StoreSeen,
)
    requires
        is_store_of(at, t, seen) && tables_stand(k, t),
    ensures
        goals_said(k, at),
{
    assert forall|m: Mem, args: Args| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) implies at.goals_apart(m, args) by {
        assert(stands(t, m, args)) by {
            reveal(tables_stand);
        }
        assert(units_named(t, t.to, m, args) && units_apart(t, m, args)) by {
            reveal(states_fit);
        }
        assert forall|r: int, q: int|
            0 <= r < at.requests && 0 <= q < at.requests && r != q && #[trigger] at.goal(m, args, r)
                == #[trigger] at.goal(m, args, q) implies at.goal(m, args, r) == HloNum::Int(0) by {
            reveal(units_named);
            assert(word(t.to.array(), m, args, r) is Some && word(
                t.to.array(),
                m,
                args,
                q,
            ) is Some);
            if r < t.on(args) && q < t.on(args) {
                reveal(units_apart);
                assert(t.target(m, args, r) != t.target(m, args, q));
            }
        }
        reveal(StatesIn::goals_apart);
    }
    reveal(goals_said);
}

/// **All of such a store comes back that the event does not name.**
pub(crate) proof fn lemma_states_rest(
    u: UnitBytes,
    s: StoreOfStates,
    of: (StatesSeen, StoreSeen, int),
)
    requires
        store_found(u.p, u.k, s, of) && leaves_units(u.p, u.rd, u.k, s),
    ensures
        result_rests(u, s.result),
{
    reveal(store_found);
    lemma_units_written(u.k, s.at, of.2, of.0, of.1);
    assert forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(s.result, x) && !#[trigger] u.is_named(
            args,
            m,
            s.result,
            x,
        ) implies stays(u, args, m, s.result, x) by {
        lemma_states_come_back(u, s, args, m, x);
        reveal(stays);
    }
    reveal(result_rests);
}

/// **Our own store of the kept inputs keeps the rest**, whatever is put there.
pub(crate) proof fn lemma_put_rests(
    u: UnitBytes,
    s: StoreOfStates,
    of: (StatesSeen, StoreSeen, int),
    new: HloMeaning,
)
    requires
        store_found(u.p, u.k, s, of) && outputs_put(u.p, s, new),
    ensures
        result_rests(u, s.result),
{
    assert(leaves_units(u.p, u.rd, u.k, s)) by {
        reveal(store_found);
        lemma_goals_said(u.k, s.at, of.0, of.1);
        lemma_put_leaves(u.p, u.rd, u.k, s, new);
    }
    lemma_states_rest(u, s, of);
}

/// **The kernel's store of memories keeps the rest**, if the kernel keeps to its statement and each
/// launch gives it tables as the contract asks.
pub(crate) proof fn lemma_memories_rest(
    u: UnitBytes,
    s: StoreOfStates,
    of: (StatesSeen, StoreSeen, int),
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
)
    requires
        store_found(u.p, u.k, s, of) && 0 <= s.chip < u.p.chips,
        steps_by(call, z, a, out) && s.before() == a.memories && s.goals() == a.to,
        s.at.t == call.inputs@[4].spec() && s.at.requests == z.requests,
        forall|v: int| #[trigger] s.is_output(u.p, v) ==> u.p.outputs[v] == out.memories,
        forall|w: RunStart|
            w.kernels == u.rd.kernels && w.decode == decoded_by(u.rd)
                ==> #[trigger] kernel_does_the_step(w, call),
        launches_say_tables((u.p, u.rd, u.k), z, a, s.chip),
    ensures
        result_rests(u, s.result),
{
    assert(leaves_units(u.p, u.rd, u.k, s)) by {
        assert(states_lie(u.p, s) && states_point(u.p, u.k, s)) by {
            reveal(store_found);
        }
        assert forall|w: RunStart|
            w.kernels == u.rd.kernels && w.decode == decoded_by(
                u.rd,
            ) implies #[trigger] kernel_keeps_the_other_memories(w, call) by {
            assert(kernel_does_the_step(w, call));
            reveal(kernel_does_the_step);
        }
        lemma_step_leaves_units((u.p, u.rd, u.k), s, call, z, a, out);
    }
    lemma_states_rest(u, s, of);
}

} // verus!
