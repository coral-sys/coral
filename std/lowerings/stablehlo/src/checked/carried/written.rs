//! **What a launch says that it writes of a store of states** (`check_written`): a view with the
//! whole unit `to[r]` of each live request `r`. By the contract's facts a request that names a unit
//! other than the first is a live one, so each byte of a unit that some request leaves its state in
//! is among those that the launch may write (`lemma_units_written`). That is what the bytes of the
//! store ask ([`crate::proofs::states_left`]).
//!
//! The view's points are `[request, 0, number]`. Its cell stands at a word of the table, so it is
//! read here for itself, and not held against a cell that is read.
#[cfg(verus_keep_ghost)]
use super::super::attended::said::{word, Sum};
use super::super::attended::said::is_sum;
use super::super::attended::step::{of, so_often, sum};
#[cfg(verus_keep_ghost)]
use super::super::attended::{
    said::{says_sum, Times},
    step::{lemma_of, nothing},
};
use super::super::pool::flat::is_param;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{coordinate, lemma_param, param_sum, Flat};
use super::facts::StatesSeen;
#[cfg(verus_keep_ghost)]
use super::facts::{itself, states_fit, units_named};
#[cfg(verus_keep_ghost)]
use super::view::stands;
use super::view::StoreSeen;
use crate::compose::dense::rows::is_always;
use crate::compose::formats::bytes;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::lemma_place_of, recurrent_left::lemma_flat_front, states_left::*,
    stored::integer_in,
};
use coral_plan_schema::data::ViewWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- The view
/// The byte of number `e` of the unit that request `r` leaves its state in, at a point
/// `[r, 0, e]`.
pub(crate) open spec fn unit_place(t: StatesSeen, s: StoreSeen) -> Sum {
    Sum {
        flat: Flat { constant: s.at.first, d2: width(s.format) as i64, ..nothing() },
        a: Some(Times { times: s.unit() as i64, at: t.to, index: itself() }),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// **The view writes the whole unit `to[r]` for each live request `r`**, and has no other
/// condition.
#[verifier::opaque]
pub(crate) open spec fn writes_units(v: View, t: StatesSeen, s: StoreSeen) -> bool {
    &&& v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0 && v.write_units.len() == 1
    &&& v.write_units[0].buffer == s.at.array().buffer && v.write_units[0].dtype.width == width(
        s.format,
    )
    &&& v.bounds[0] == param_sum(t.served)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(1int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(s.numbers as int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 3 ==> #[trigger] eval_affine(m, args, pt, v.write_units[0].offset)
            == unit_place(t, s).at(m, args, pt)
}

/// Whether it does.
pub(crate) fn check_written(w: &ViewWire, t: &StatesSeen, s: &StoreSeen) -> (r: bool)
    ensures
        r ==> writes_units(read_view(*w), *t, *s) && s.unit() <= i64::MAX,
{
    if w.rank != 3 || w.bounds.len() != 3 || !w.guards.is_empty() || w.write_units.len() != 1 {
        return false;
    }
    let wide = bytes(s.format);
    let c = &w.write_units[0];
    if c.buffer.0 != s.at.buffer.0 || c.width != wide || s.numbers > i64::MAX as u64 {
        return false;
    }
    let Some(unit) = (s.numbers as i64).checked_mul(wide as i64) else {
        return false;
    };
    let Some(served) = is_param(&w.bounds[0]) else {
        return false;
    };
    if served != t.served || !is_always(&w.bounds[1], 1) || !is_always(
        &w.bounds[2],
        s.numbers as i64,
    ) {
        return false;
    }
    let place = sum(
        of(s.at.first, 0, 0, wide as i64, 0),
        so_often(unit, t.to, of(0, 1, 0, 0, 0)),
        None,
        None,
    );
    if !is_sum(&c.offset, 3, &place) {
        return false;
    }
    proof {
        crate::compose::dense::rows::lemma_view_parts(*w);
        let v = read_view(*w);
        assert(v.write_units == read_cells(w.write_units@) && v.guards == read_affines(w.guards@))
            by {
            reveal(read_view);
        }
        assert(v.write_units[0] == read_cell(*c));
        assert(place == unit_place(*t, *s));
        reveal(says_sum);
        reveal(writes_units);
    }
    true
}

// ---------------------------------------------------------------- What follows of it
/// The store of the bytes is the one that the views speak of.
pub(crate) open spec fn is_store_of(at: StatesIn, t: StatesSeen, s: StoreSeen) -> bool {
    &&& at.store == s.at.array() && at.table == t.to.array() && at.requests == t.requests
    &&& at.typed() && width(at.t.element) == width(s.format) && volume(at.t.shape.skip(1))
        == s.numbers
}

/// Every launch of the event has tables as the contract says.
#[verifier::opaque]
pub(crate) open spec fn tables_stand(k: KernelContract, t: StatesSeen) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) ==> stands(t, m, args)
}

/// Where the view has number `e` of unit `u`.
proof fn lemma_unit_place(t: StatesSeen, s: StoreSeen, m: Mem, args: Args, pt: Point)
    requires
        pt.len() == 3 && word(t.to.array(), m, args, pt[0]) is Some,
        0 <= s.unit() <= i64::MAX,
    ensures
        unit_place(t, s).at(m, args, pt) == Some(
            s.at.first + (word(t.to.array(), m, args, pt[0])->0 * s.numbers + pt[2]) * width(
                s.format,
            ),
        ),
{
    let (p, u, wide) = (
        unit_place(t, s),
        word(t.to.array(), m, args, pt[0])->0,
        width(s.format) as int,
    );
    lemma_of(p.flat, args, pt);
    lemma_of(itself(), args, pt);
    assert(coordinate(pt, 0) == pt[0] && coordinate(pt, 2) == pt[2]);
    lemma_mul_is_distributive_add_other_way(wide, u * s.numbers, pt[2]);
    lemma_mul_is_associative(u, s.numbers as int, wide);
    lemma_mul_is_commutative(u, s.unit());
    lemma_mul_is_commutative(pt[2], wide);
}

/// The place of an element of the store, by its unit.
proof fn lemma_place_in_store(at: StatesIn, i: HloIndex) -> (e: int)
    requires
        at.typed() && inside(at.t.shape, i),
    ensures
        0 <= e < volume(at.t.shape.skip(1)),
        flat(at.t.shape, i) == i[0] * volume(at.t.shape.skip(1)) + e,
{
    reveal(StatesIn::typed);
    let (unit, rest) = (at.t.shape.skip(1), i.skip(1));
    assert(inside(unit, rest)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < rest.len() implies 0 <= #[trigger] rest[d] < unit[d] by {
            assert(rest[d] == i[d + 1]);
        }
    }
    assert(i.len() == at.t.shape.len()) by {
        reveal(inside);
    }
    lemma_place_of(unit, rest);
    lemma_flat_front(at.t.shape[0], unit, i[0], rest);
    assert(seq![at.t.shape[0]] + unit =~= at.t.shape && seq![i[0]] + rest =~= i);
    flat(unit, rest)
}

/// The view writes the bytes of number `e` of the unit of a live request `r`.
proof fn lemma_number_written(
    v: View,
    (t, s): (StatesSeen, StoreSeen),
    (m, args): (Mem, Args),
    (r, e, j): (int, int, int),
)
    requires
        writes_units(v, t, s) && 0 <= s.unit() <= i64::MAX,
        t.has_numbers(args) && 0 <= r < t.on(args) && word(t.to.array(), m, args, r) is Some,
        args.base.contains_key(s.at.array().buffer),
        0 <= e < s.numbers && 0 <= j < width(s.format),
    ensures
        view_write_bytes(m, args, v).contains(
            addr_plus(
                addr_plus(
                    args.base[s.at.array().buffer],
                    s.at.first + (word(t.to.array(), m, args, r)->0 * s.numbers + e) * width(
                        s.format,
                    ),
                ),
                j,
            ),
        ),
{
    let (pt, c) = (seq![r, 0, e], v.write_units[0]);
    let first = s.at.first + (word(t.to.array(), m, args, r)->0 * s.numbers + e) * width(s.format);
    let y = addr_plus(addr_plus(args.base[s.at.array().buffer], first), j);
    assert(point_ok(m, args, v, pt)) by {
        reveal(writes_units);
        lemma_param(t.served, args, pt);
        assert forall|b: int| 0 <= b < 3 implies match #[trigger] eval_linear(
            args,
            pt,
            v.bounds[b],
        ) {
            Some(x) => 0 <= pt[b] < x,
            None => false,
        } by {
            assert(b == 0 || b == 1 || b == 2);
        }
    }
    assert(eval_affine(m, args, pt, c.offset) == Some(first) && c.buffer == s.at.array().buffer
        && c.dtype.width == width(s.format) && v.write_units.len() == 1) by {
        lemma_unit_place(t, s, m, args, pt);
        reveal(writes_units);
    }
    assert(cell_bytes(m, args, pt, c).contains(y));
    assert(cells_bytes(m, args, pt, v.write_units).contains(y));
}

/// **The launch names every byte of a unit that a request leaves its state in.**
pub(crate) proof fn lemma_units_written(
    k: KernelContract,
    at: StatesIn,
    n: int,
    t: StatesSeen,
    s: StoreSeen,
)
    requires
        0 <= n < k.events[0].writes.len() && writes_units(k.events[0].writes[n], t, s),
        is_store_of(at, t, s) && s.unit() <= i64::MAX,
        tables_stand(k, t),
    ensures
        units_written(k, at),
{
    let vs = k.events[0].writes;
    assert(0 <= s.unit()) by {
        lemma_mul_nonnegative(s.numbers as int, width(s.format) as int);
    }
    assert forall|m: Mem, args: Args, r: int, i: HloIndex, j: int|
        #![trigger at.goal(m, args, r), at.byte(args, i, j)]
        ints_hold(k.events[0].int_pre, m, args) && args.base.contains_key(at.store.buffer) && 0 <= r
            < at.requests && inside(at.t.shape, i) && i[0] != 0 && at.goal(m, args, r)
            == HloNum::Int(i[0]) && 0 <= j < width(at.t.element) implies views_write_bytes(
        m,
        args,
        vs,
    ).contains(at.byte(args, i, j)) by {
        assert(stands(t, m, args)) by {
            reveal(tables_stand);
        }
        assert(word(t.to.array(), m, args, r) == Some(i[0]) && r < t.on(args)) by {
            reveal(states_fit);
            reveal(units_named);
            assert(word(t.to.array(), m, args, r) is Some);
        }
        let e = lemma_place_in_store(at, i);
        lemma_number_written(vs[n], (t, s), (m, args), (r, e, j));
        assert(view_write_bytes(m, args, vs[n]).contains(at.byte(args, i, j)));
    }
    reveal(units_written);
}

} // verus!
