//! **The two ends of a store of states** ([`crate::emit::recurrent::taken`] and
//! [`crate::emit::recurrent::put`]): what a request starts from is the unit of the store that its
//! table names, and what it leaves stands in the unit that the other table names. Every other unit
//! is the one that was there, to the bit.
//!
//! A state is integers, whatever numbers they are the bits of. So all this holds in both readings
//! of a program: over the exact reals, and in the one that says nothing of floats and is true of
//! what a chip does. It is said of each chip alone, with the arrays that this chip has.
//!
//! **What is asked of the table of the units that are written** (`goals_asked`): its words are
//! known, and no two requests name one unit, but for unit 0, which is nobody's. Without the second
//! the chips may leave either request's state (`ops::put_rows`). A contract has both of its table
//! (`written_rows`). Nothing is asked of a word that names no unit of the store: that request's
//! state is written nowhere.
#[cfg(verus_keep_ghost)]
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Number, Order, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops, ops::*, RunStart};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::store::{lemma_put, lemma_put_elsewhere};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// The type of a store of states: `[units, unit..]` in integers.
#[verifier::opaque]
pub open spec fn is_states(t: Ty) -> bool {
    !float_format(t.element) && t.shape.len() > 0
}

/// The states of `requests` requests, for a store of type `t`.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn states_for(t: Ty, requests: u64) -> Ty {
    Ty { element: t.element, shape: t.shape.update(0, requests) }
}

/// A table with one word a request.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn a_word_each(requests: u64) -> Ty {
    Ty { element: Element::I32, shape: seq![requests] }
}

/// Element `i` of the states `out` on chip `c`, one of request `i[0]`: that of the unit that
/// `from` names for the request, if it is one of the store.
#[verifier::opaque]
pub open spec fn state_taken_at(
    t: Ty,
    (store, from): (HloMeaning, HloMeaning),
    out: HloMeaning,
    w: RunStart,
    c: int,
    i: HloIndex,
) -> bool {
    match index_at(from(w), c, i[0]) {
        HloNum::Int(u) => 0 <= u < t.shape[0] ==> (out(w).at)(c, i) == (store(w).at)(
            c,
            i.update(0, u),
        ),
        _ => true,
    }
}

/// **`out` is what each request starts from**, in both readings.
#[verifier::opaque]
pub open spec fn takes_states(
    t: Ty,
    requests: u64,
    x: (HloMeaning, HloMeaning),
    out: HloMeaning,
) -> bool {
    forall|w: RunStart, c: int, i: HloIndex|
        inside(states_for(t, requests).shape, i) ==> #[trigger] state_taken_at(t, x, out, w, c, i)
}

/// **What is asked of the units that are written**, on chip `c`: known integers, and no two
/// requests have one, but for unit 0.
#[verifier::opaque]
pub open spec fn goals_asked(to: HloValue, c: int) -> bool {
    let requests = to.ty.shape[0];
    &&& forall|r: int| 0 <= r < requests ==> (#[trigger] index_at(to, c, r)) is Int
    &&& forall|r: int, q: int|
        0 <= r < requests && 0 <= q < requests && r != q && #[trigger] index_at(to, c, r)
            == #[trigger] index_at(to, c, q) ==> index_at(to, c, r) == HloNum::Int(0)
}

/// The numbers of `x` in another shape, in the same order; `x` itself where it has that type.
// verus-lint: allow(no-new-open-spec): the statement of the store, which its users unfold
pub open spec fn in_shape(x: HloMeaning, from: Ty, to: Ty) -> HloMeaning {
    if from.shape == to.shape {
        x
    } else {
        means::reshape(x, to)
    }
}

/// The arrays that a store of states reads.
pub ghost struct StateArrays {
    /// The store as it was.
    pub store: HloMeaning,
    /// The unit that each request leaves its state in.
    pub to: HloMeaning,
    /// The state of each request.
    pub new: HloMeaning,
}

/// Element `i` of the store that chip `c` is left with, one of unit `i[0]`: that of the request
/// that leaves its state there; and **in unit 0, and where no request does, the element that was
/// there**.
#[verifier::opaque]
pub open spec fn state_left_at(
    requests: u64,
    a: StateArrays,
    out: HloMeaning,
    w: RunStart,
    c: int,
    i: HloIndex,
) -> bool {
    let left = (out(w).at)(c, i);
    let here = HloNum::Int(i[0]);
    &&& i[0] != 0 ==> forall|r: int|
        0 <= r < requests && #[trigger] index_at((a.to)(w), c, r) == here ==> left == ((a.new)(
            w,
        ).at)(c, i.update(0, r))
    &&& i[0] == 0 || (forall|r: int|
        0 <= r < requests ==> #[trigger] index_at((a.to)(w), c, r) != here) ==> left == ((a.store)(
        w,
    ).at)(c, i)
}

/// **`out` is the store with the states of the requests in their units**, in both readings, on each
/// chip whose table is as asked.
#[verifier::opaque]
pub open spec fn puts_states(t: Ty, requests: u64, a: StateArrays, out: HloMeaning) -> bool {
    forall|w: RunStart, c: int, i: HloIndex| #[trigger]
        goals_asked((a.to)(w), c) && inside(t.shape, i) ==> #[trigger] state_left_at(
            requests,
            a,
            out,
            w,
            c,
            i,
        )
}

// ---------------------------------------------------------------- What the calls make
/// The units as the scatter takes them: -1, which is no unit, for each 0.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn goals_of(to: HloMeaning, requests: u64) -> HloMeaning {
    let ty = a_word_each(requests);
    let on = Ty { element: Element::Bool, shape: ty.shape };
    means::select(
        means::compare(Order::Eq, to, means::constant(Number::Int(0i64), ty), on),
        means::constant(Number::Int(-1i64), ty),
        to,
        ty,
    )
}

/// What the calls of `put` make.
// verus-lint: allow(no-new-open-spec): the calls of the store, which its proof unfolds
pub open spec fn put_by_calls(t: Ty, requests: u64, a: StateArrays) -> HloMeaning {
    means::put_rows(a.store, goals_of(a.to, requests), a.new, t)
}

// ---------------------------------------------------------------- The proofs
/// Taking the rows of the store by the table is what each request starts from.
pub proof fn lemma_takes_states(b: ModuleBuilder, store: Val, from: Val, requests: u64)
    requires
        b.wf(),
        b.has(store) && b.has(from),
        is_states(b.type_of(store)),
        b.type_of(from) == a_word_each(requests),
    ensures
        ({
            let t = b.type_of(store);
            takes_states(
                t,
                requests,
                (b.m(store), b.m(from)),
                means::take_rows(b.m(store), b.m(from), states_for(t, requests)),
            )
        }),
{
    reveal(is_states);
    reveal(takes_states);
    let t = b.type_of(store);
    let (x, to) = ((b.m(store), b.m(from)), states_for(t, requests));
    let out = means::take_rows(x.0, x.1, to);
    assert forall|w: RunStart, c: int, i: HloIndex|
        inside(to.shape, i) implies #[trigger] state_taken_at(t, x, out, w, c, i) by {
        reveal(state_taken_at);
        b.lemma_typed(store, w);
        b.lemma_typed(from, w);
        assert(i.len() == t.shape.len()) by {
            reveal(inside);
        }
        assert(i.take(1) =~= seq![i[0]]);
        let u = index_at((x.1)(w), c, i[0])->Int_0;
        assert(seq![u] + i.skip(1) =~= i.update(0, u));
    }
}

/// The word that the scatter takes for request `r`.
proof fn lemma_goal(to: HloMeaning, requests: u64, w: RunStart, c: int, r: int)
    requires
        index_at(to(w), c, r) is Int,
    ensures
        index_at(goals_of(to, requests)(w), c, r) == (if index_at(to(w), c, r) == HloNum::Int(0) {
            HloNum::Int(-1)
        } else {
            index_at(to(w), c, r)
        }),
{
    reveal(ops::select);
    reveal(compared);
    reveal(number);
}

/// One element of the store that is left.
proof fn lemma_state_left(t: Ty, requests: u64, a: StateArrays, w: RunStart, c: int, i: HloIndex)
    requires
        is_states(t),
        (a.store)(w).ty == t,
        (a.to)(w).ty == a_word_each(requests),
        goals_asked((a.to)(w), c),
        inside(t.shape, i),
    ensures
        state_left_at(requests, a, put_by_calls(t, requests, a), w, c, i),
{
    let (to, at) = ((a.to)(w), goals_of(a.to, requests)(w));
    let (store, new, unit) = ((a.store)(w), (a.new)(w), i[0]);
    assert(at.ty == a_word_each(requests)) by {
        reveal(ops::select);
    }
    assert(!float_format(t.element) && 0 <= unit) by {
        reveal(is_states);
        reveal(inside);
    }
    assert forall|r: int| 0 <= r < requests implies (#[trigger] index_at(at, c, r)) is Int && (
    goes_to(at, c, r, unit) <==> unit != 0 && index_at(to, c, r) == HloNum::Int(unit)) by {
        reveal(goals_asked);
        assert(index_at(to, c, r) is Int);
        lemma_goal(a.to, requests, w, c, r);
    }
    reveal(state_left_at);
    if unit != 0 && exists|r: int|
        0 <= r < requests && #[trigger] index_at(to, c, r) == HloNum::Int(unit) {
        assert forall|r: int|
            0 <= r < requests && #[trigger] index_at(to, c, r) == HloNum::Int(unit) implies (
        put_by_calls(t, requests, a)(w).at)(c, i) == (new.at)(c, i.update(0, r)) by {
            assert(index_at(at, c, r) is Int);
            assert forall|v: int| #[trigger] goes_to(at, c, v, unit) implies v == r by {
                assert(index_at(at, c, v) is Int);
                reveal(goals_asked);
                assert(index_at(to, c, v) == index_at(to, c, r));
            }
            lemma_put(w, store, at, new, c, i, r);
        }
    } else {
        assert forall|v: int| !#[trigger] goes_to(at, c, v, unit) by {
            if goes_to(at, c, v, unit) {
                assert(index_at(at, c, v) is Int);
                assert(index_at(to, c, v) == HloNum::Int(unit));
            }
        }
        lemma_put_elsewhere(w, store, at, new, c, i);
    }
}

/// The scatter leaves the store with the requests' states in their units.
pub proof fn lemma_puts_states(b: ModuleBuilder, store: Val, to: Val, new: Val, requests: u64)
    requires
        b.wf(),
        b.has(store) && b.has(to) && b.has(new),
        is_states(b.type_of(store)),
        b.type_of(to) == a_word_each(requests),
    ensures
        ({
            let t = b.type_of(store);
            let a = StateArrays { store: b.m(store), to: b.m(to), new: b.m(new) };
            puts_states(t, requests, a, put_by_calls(t, requests, a))
        }),
{
    reveal(puts_states);
    let t = b.type_of(store);
    let a = StateArrays { store: b.m(store), to: b.m(to), new: b.m(new) };
    assert forall|w: RunStart, c: int, i: HloIndex| #[trigger]
        goals_asked((a.to)(w), c) && inside(t.shape, i) implies #[trigger] state_left_at(
        requests,
        a,
        put_by_calls(t, requests, a),
        w,
        c,
        i,
    ) by {
        b.lemma_typed(store, w);
        b.lemma_typed(to, w);
        lemma_state_left(t, requests, a, w, c, i);
    }
}

} // verus!
