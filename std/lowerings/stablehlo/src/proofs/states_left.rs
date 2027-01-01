//! **A store of states in a unit's memory**: that every unit which no request leaves its state in
//! comes back to the bit (`lemma_states_come_back`), as [`crate::proofs::stored`] has it for a pool
//! with pages.
//!
//! What it rests on is `leaves_units`, of launches alone and in either reading. So one lemma serves
//! both stores of a recurrent layer. Of our own [`crate::emit::recurrent::put`] it is proved here
//! (`lemma_put_leaves`), from the contract's fact that no two requests write one unit. A pinned
//! kernel that keeps its memories in place has it by what is believed of the kernel.
//!
//! What is not shown here is a condition, each by its name: `goals_said` and `units_written` of the
//! contract, `states_lie` and `states_point` of the program.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element};
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, HloMeaning, RunStart, RunsOwn};
use crate::proofs::array_places::ArrayIn;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_points_to, points_to},
    bytes::*,
    module::input,
    states::*,
    stored::{
        integer_in, is_argument, lemma_argument_at, lemma_argument_there, lemma_one, lies_alone,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The arrays
/// A store of states on one chip, and the table that says where each request's goes.
pub ghost struct StatesIn {
    /// Where the store begins; its elements are those of `t`.
    pub store: ArrayIn,
    /// Its type, `[units, unit..]` in integers.
    pub t: Ty,
    /// Where the table begins, one i32 a request.
    pub table: ArrayIn,
    /// How many words it has.
    pub requests: u64,
}

impl StatesIn {
    /// The unit that request `r` leaves its state in, as memory `m` has it.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn goal(self, m: Mem, args: Args, r: int) -> HloNum {
        integer_in(m, self.table.begins(args), self.table.element, r)
    }

    /// Byte `j` of element `i` of the store.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn byte(self, args: Args, i: HloIndex, j: int) -> Addr {
        addr_plus(
            addr_plus(self.store.begins(args), flat(self.t.shape, i) * width(self.t.element)),
            j,
        )
    }

    /// The types are those of a store of states.
    #[verifier::opaque]
    pub open spec fn typed(self) -> bool {
        &&& (self.t.element is U16 || self.t.element is U32) && self.t.shape.len() > 0
        &&& self.store.element == self.t.element && self.table.element is I32
    }

    /// Element `i` is of unit 0, or of a unit that no request leaves its state in.
    #[verifier::opaque]
    pub open spec fn is_nobodys(self, m: Mem, args: Args, i: HloIndex) -> bool {
        i[0] == 0 || forall|r: int|
            0 <= r < self.requests ==> #[trigger] self.goal(m, args, r) != HloNum::Int(i[0])
    }

    /// No two requests leave their states in one unit, but in unit 0.
    #[verifier::opaque]
    pub open spec fn goals_apart(self, m: Mem, args: Args) -> bool {
        forall|r: int, q: int|
            0 <= r < self.requests && 0 <= q < self.requests && r != q && #[trigger] self.goal(
                m,
                args,
                r,
            ) == #[trigger] self.goal(m, args, q) ==> self.goal(m, args, r) == HloNum::Int(0)
    }
}

// ---------------------------------------------------------------- What is asked of the contract
/// **Its integer facts say that the units are apart** (`written_rows`).
#[verifier::opaque]
pub open spec fn goals_said(k: KernelContract, at: StatesIn) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) ==> at.goals_apart(m, args)
}

/// **The write views name every unit that a request leaves its state in**, all bytes of it, in a
/// launch that gives the store a place.
#[verifier::opaque]
pub open spec fn units_written(k: KernelContract, at: StatesIn) -> bool {
    forall|m: Mem, args: Args, r: int, i: HloIndex, j: int|
        #![trigger at.goal(m, args, r), at.byte(args, i, j)]
        ints_hold(k.events[0].int_pre, m, args) && args.base.contains_key(at.store.buffer) && 0 <= r
            < at.requests && inside(at.t.shape, i) && i[0] != 0 && at.goal(m, args, r)
            == HloNum::Int(i[0]) && 0 <= j < width(at.t.element) ==> views_write_bytes(
            m,
            args,
            k.events[0].writes,
        ).contains(at.byte(args, i, j))
}

// ---------------------------------------------------------------- What the program has
/// Where a program has a store of states: on which chip, which of its results it is, which
/// arguments the store and the table are, and as which inputs of the text.
pub ghost struct StoreOfStates {
    /// The arrays.
    pub at: StatesIn,
    /// The chip.
    pub chip: int,
    /// The result.
    pub result: int,
    /// The argument that is the store, and its number among the chip's inputs.
    pub store: (int, int),
    /// The argument that is the table, and its number among them.
    pub to: (int, int),
}

impl StoreOfStates {
    /// The store as the text takes it.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn before(self) -> HloMeaning {
        input(self.store.1, self.at.t)
    }

    /// The table as the text takes it.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn goals(self) -> HloMeaning {
        input(self.to.1, a_word_each(self.at.requests))
    }

    /// Output `v` of the chip is the store that is left.
    // verus-lint: allow(no-new-open-spec): the statement of the join, which its users unfold
    pub open spec fn is_output(self, p: Program, v: int) -> bool {
        0 <= v < p.outputs.len() && v < those_on(given_arrays(p), self.chip).len() && those_on(
            given_arrays(p),
            self.chip,
        )[v] == self.result
    }
}

/// **The program has the store there**: it comes back in place, on its own chip alone, and the
/// table is whole on that chip.
#[verifier::opaque]
pub open spec fn states_lie(p: Program, s: StoreOfStates) -> bool {
    let at = s.at;
    &&& at.typed() && 0 <= s.result < p.gives.len()
    &&& p.gives[s.result].array.ty == at.t && lies_alone(p, s.result, s.chip)
    &&& p.gives[s.result].into == ResultPlace::InPlace(s.store.0)
    &&& is_argument(p, s.store, at.t, s.chip)
    &&& is_argument(p, s.to, a_word_each(at.requests), s.chip)
}

/// **The launch's pointers to the two are to their first bytes**, by their terms alone.
#[verifier::opaque]
pub open spec fn states_point(p: Program, k: KernelContract, s: StoreOfStates) -> bool {
    &&& points_to(launch_of(k), p.takes[s.store.0].slot, s.at.store)
    &&& points_to(launch_of(k), p.takes[s.to.0].slot, s.at.table)
}

/// What the chip gives for the store is our own [`crate::emit::recurrent::put`] of `new`.
#[verifier::opaque]
pub open spec fn outputs_put(p: Program, s: StoreOfStates, new: HloMeaning) -> bool {
    forall|v: int| #[trigger]
        s.is_output(p, v) ==> puts_states(
            s.at.t,
            s.at.requests,
            StateArrays { store: s.before(), to: s.goals(), new },
            p.outputs[v],
        )
}

/// Element `i` of output `v` is the one that the store had.
#[verifier::opaque]
pub open spec fn stays_at(p: Program, s: StoreOfStates, w: RunStart, v: int, i: HloIndex) -> bool {
    (p.outputs[v](w).at)(s.chip, i) == (s.before()(w).at)(s.chip, i)
}

/// **A launch leaves every unit alone that no request leaves its state in**, in either reading.
#[verifier::opaque]
pub open spec fn leaves_units(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: StoreOfStates,
) -> bool {
    forall|run: (Args, Mem, bool, RunsOwn), v: int, i: HloIndex|
        launched(p, k, run.0, run.1) && inside(s.at.t.shape, i) && s.is_output(p, v)
            && s.at.is_nobodys(run.1, run.0, i) ==> #[trigger] stays_at(
            p,
            s,
            world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
            v,
            i,
        )
}

// ---------------------------------------------------------------- From memory to the values
/// In a launch whose arrays have places the two are there.
pub(crate) proof fn lemma_states_stand(
    p: Program,
    k: KernelContract,
    s: StoreOfStates,
    args: Args,
    m: Mem,
)
    requires
        states_lie(p, s) && states_point(p, k, s),
        launched(p, k, args, m),
    ensures
        args.base.contains_key(s.at.store.buffer),
        taken_at(p, launch_of(k), args, m, s.store.0) == Some(s.at.store.begins(args)),
        taken_at(p, launch_of(k), args, m, s.to.0) == Some(s.at.table.begins(args)),
{
    reveal(states_point);
    assert(0 <= s.store.0 < p.takes.len() && 0 <= s.to.0 < p.takes.len()) by {
        reveal(states_lie);
        reveal(is_argument);
    }
    assert(taken_at(p, launch_of(k), args, m, s.store.0) is Some && taken_at(
        p,
        launch_of(k),
        args,
        m,
        s.to.0,
    ) is Some) by {
        reveal(placed);
    }
    lemma_points_to(launch_of(k), p.takes[s.store.0].slot, s.at.store, args, m);
    lemma_points_to(launch_of(k), p.takes[s.to.0].slot, s.at.table, args, m);
}

/// The program's table is the one in memory, each word of it known.
pub proof fn lemma_goal_is(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: StoreOfStates,
    run: (Args, Mem, bool, RunsOwn),
    r: int,
)
    requires
        states_lie(p, s) && states_point(p, k, s),
        launched(p, k, run.0, run.1),
        0 <= r < s.at.requests,
    ensures
        ({
            let to = s.goals()(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3));
            index_at(to, s.chip, r) == s.at.goal(run.1, run.0, r) && s.at.goal(
                run.1,
                run.0,
                r,
            ) is Int
        }),
{
    let (at, args, m) = (s.at, run.0, run.1);
    let words = a_word_each(at.requests);
    lemma_states_stand(p, k, s, args, m);
    assert(at.table.element is I32 && is_argument(p, s.to, words, s.chip)) by {
        reveal(states_lie);
        reveal(StatesIn::typed);
    }
    assert(p.takes[s.to.0].array.ty == words && 0 <= s.to.0 < p.takes.len()) by {
        reveal(is_argument);
    }
    assert(inside(words.shape, seq![r])) by {
        reveal(inside);
    }
    lemma_argument_at(p, rd, k, run, s.to, (words, s.chip), seq![r]);
    lemma_one(at.requests, r);
    lemma_argument_there(p, k, args, m, s.to.0, r);
    let b = element_bytes(m, at.table.begins(args), at.table.element, r)->0;
    lemma_same_bytes(rd, at.table.element, b, b);
}

/// **From the contract's fact to what `put` asks**: the program's table is one as `goals_asked` has
/// it.
pub proof fn lemma_goals_asked(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: StoreOfStates,
    run: (Args, Mem, bool, RunsOwn),
)
    requires
        states_lie(p, s) && states_point(p, k, s),
        goals_said(k, s.at),
        launched(p, k, run.0, run.1),
    ensures
        goals_asked(s.goals()(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3)), s.chip),
{
    let to = s.goals()(world(p, rd, launch_of(k), run.0, run.1, run.2, run.3));
    assert(s.at.goals_apart(run.1, run.0)) by {
        reveal(goals_said);
    }
    assert forall|r: int| 0 <= r < s.at.requests implies (#[trigger] index_at(to, s.chip, r)) is Int
        && index_at(to, s.chip, r) == s.at.goal(run.1, run.0, r) by {
        lemma_goal_is(p, rd, k, s, run, r);
    }
    reveal(StatesIn::goals_apart);
    reveal(goals_asked);
}

/// **Our own store leaves the other units alone** in each launch of the unit.
pub proof fn lemma_put_leaves(
    p: Program,
    rd: ByteReading,
    k: KernelContract,
    s: StoreOfStates,
    new: HloMeaning,
)
    requires
        states_lie(p, s) && states_point(p, k, s),
        outputs_put(p, s, new),
        goals_said(k, s.at),
    ensures
        leaves_units(p, rd, k, s),
{
    reveal(leaves_units);
    let a = StateArrays { store: s.before(), to: s.goals(), new };
    assert forall|run: (Args, Mem, bool, RunsOwn), v: int, i: HloIndex|
        launched(p, k, run.0, run.1) && inside(s.at.t.shape, i) && s.is_output(p, v)
            && s.at.is_nobodys(run.1, run.0, i) implies #[trigger] stays_at(
        p,
        s,
        world(p, rd, launch_of(k), run.0, run.1, run.2, run.3),
        v,
        i,
    ) by {
        let w = world(p, rd, launch_of(k), run.0, run.1, run.2, run.3);
        lemma_goals_asked(p, rd, k, s, run);
        assert(state_left_at(s.at.requests, a, p.outputs[v], w, s.chip, i)) by {
            reveal(outputs_put);
            reveal(puts_states);
            assert(goals_asked((a.to)(w), s.chip));
        }
        if i[0] != 0 {
            assert forall|r: int| 0 <= r < s.at.requests implies #[trigger] index_at(
                (a.to)(w),
                s.chip,
                r,
            ) != HloNum::Int(i[0]) by {
                lemma_goal_is(p, rd, k, s, run, r);
                reveal(StatesIn::is_nobodys);
            }
        }
        reveal(state_left_at);
        reveal(stays_at);
    }
}

// ---------------------------------------------------------------- The bytes
/// An element that no write view names is of a unit that no request leaves its state in.
proof fn lemma_is_nobodys(u: UnitBytes, s: StoreOfStates, args: Args, m0: Mem, i: HloIndex)
    requires
        states_lie(u.p, s) && states_point(u.p, u.k, s),
        units_written(u.k, s.at),
        u.starts(args, m0),
        inside(s.at.t.shape, i),
        !u.is_named(args, m0, s.result, flat(s.at.t.shape, i)),
    ensures
        s.at.is_nobodys(m0, args, i),
{
    let (at, g) = (s.at, s.result);
    reveal(UnitBytes::starts);
    lemma_states_stand(u.p, u.k, s, args, m0);
    assert(u.p.gives[g].array.ty == at.t && given_at(u.p, launch_of(u.k), args, m0, g) == Some(
        at.store.begins(args),
    )) by {
        reveal(states_lie);
    }
    reveal(StatesIn::is_nobodys);
    if i[0] != 0 {
        assert forall|r: int| 0 <= r < at.requests implies #[trigger] at.goal(m0, args, r)
            != HloNum::Int(i[0]) by {
            if at.goal(m0, args, r) == HloNum::Int(i[0]) {
                assert forall|j: int| 0 <= j < width(u.element(g)) implies views_write_bytes(
                    m0,
                    args,
                    u.k.events[0].writes,
                ).contains(#[trigger] addr_plus(u.at(args, m0, g, flat(at.t.shape, i)), j)) by {
                    reveal(units_written);
                    assert(addr_plus(u.at(args, m0, g, flat(at.t.shape, i)), j) == at.byte(
                        args,
                        i,
                        j,
                    ));
                }
                reveal(UnitBytes::is_named);
            }
        }
    }
}

/// One chip's copy of such an element.
proof fn lemma_unit_stays(
    u: UnitBytes,
    s: StoreOfStates,
    args: Args,
    m0: Mem,
    n: int,
    (by, own): ((int, int, HloIndex), RunsOwn),
)
    requires
        states_lie(u.p, s) && states_point(u.p, u.k, s),
        leaves_units(u.p, u.rd, u.k, s),
        units_written(u.k, s.at),
        u.starts(args, m0),
        !u.is_named(args, m0, s.result, n),
        u.stands_at(s.result, n, by),
        u.bytes_in(args, m0, m0, s.result, n) is Some,
    ensures
        (u.p.outputs[by.1](u.start(args, m0, own)).at)(by.0, by.2) == element_of(
            u.rd,
            s.at.t.element,
            u.bytes_in(args, m0, m0, s.result, n)->0,
        ),
{
    let (at, g, run) = (s.at, s.result, (args, m0, u.exact, own));
    let w = u.start(args, m0, own);
    assert(u.p.gives[g].array.ty == at.t && lies_alone(u.p, g, s.chip) && u.p.gives[g].into
        == ResultPlace::InPlace(s.store.0) && is_argument(u.p, s.store, at.t, s.chip)) by {
        reveal(states_lie);
    }
    assert(by.0 == s.chip && inside(at.t.shape, by.2) && flat(at.t.shape, by.2) == n && s.is_output(
        u.p,
        by.1,
    )) by {
        reveal(UnitBytes::stands_at);
    }
    lemma_is_nobodys(u, s, args, m0, by.2);
    assert(launched(u.p, u.k, args, m0)) by {
        reveal(UnitBytes::starts);
    }
    assert(stays_at(u.p, s, w, by.1, by.2)) by {
        reveal(leaves_units);
        assert(w == world(u.p, u.rd, launch_of(u.k), run.0, run.1, run.2, run.3));
    }
    reveal(stays_at);
    lemma_states_stand(u.p, u.k, s, args, m0);
    assert(!float_format(at.t.element)) by {
        reveal(states_lie);
        reveal(StatesIn::typed);
    }
    lemma_argument_at(u.p, u.rd, u.k, run, s.store, (at.t, s.chip), by.2);
}

/// **The bytes**: an element of the store that no write view names comes back as the integer that
/// was there. It is what [`UnitBytes::rest_comes_back`] asks of this result.
pub proof fn lemma_states_come_back(u: UnitBytes, s: StoreOfStates, args: Args, m0: Mem, n: int)
    requires
        states_lie(u.p, s) && states_point(u.p, u.k, s),
        leaves_units(u.p, u.rd, u.k, s),
        units_written(u.k, s.at),
        u.starts(args, m0),
        u.has_element(s.result, n),
        !u.is_named(args, m0, s.result, n),
    ensures
        u.p.gives[s.result].into is InPlace,
        u.bytes_in(args, m0, m0, s.result, n) matches Some(b) ==> u.makes_bits(
            args,
            m0,
            s.result,
            n,
            b,
        ),
{
    let g = s.result;
    assert(u.p.gives[g].array.ty == s.at.t && u.p.gives[g].into == ResultPlace::InPlace(s.store.0)
        && (s.at.t.element is U16 || s.at.t.element is U32)) by {
        reveal(states_lie);
        reveal(StatesIn::typed);
    }
    let there = u.bytes_in(args, m0, m0, g, n);
    if there is Some {
        let b = there->0;
        assert forall|by: (int, int, HloIndex), own: RunsOwn| #[trigger]
            u.stands_at(g, n, by) && #[trigger] is_own(own) implies (u.p.outputs[by.1](
            u.start(args, m0, own),
        ).at)(by.0, by.2) == element_of(u.rd, s.at.t.element, b) by {
            lemma_unit_stays(u, s, args, m0, n, (by, own));
        }
        reveal(UnitBytes::makes_bits);
    }
}

} // verus!
