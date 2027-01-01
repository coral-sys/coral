//! **The inputs that a request had kept are its unit of their store** (`lemma_kept_starts_in`): the
//! kernel is handed them as `taken` has them ([`crate::proofs::states`]), request by request, in
//! the kernel's own shape. The store has a unit in any shape of as many numbers.
#[cfg(verus_keep_ghost)]
use super::port::{in_unit, lemma_is_in_unit, starts_in};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_index_of, lemma_place_of},
    recurrent_call::*,
    recurrent_left::lemma_flat_front,
    recurrent_nodes::InStep,
    recurrent_step::*,
    states::*,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The first coordinate
/// Of a shape with one coordinate in front, an index's place is that coordinate times the numbers
/// of what is behind, and its place there; and the shape has as many numbers as those, so often.
proof fn lemma_front(shape: Seq<u64>, i: HloIndex)
    requires
        0 < shape.len() && shape.len() == i.len(),
    ensures
        flat(shape, i) == i[0] * volume(shape.skip(1)) + flat(shape.skip(1), i.skip(1)),
        volume(shape) == shape[0] * volume(shape.skip(1)),
{
    lemma_flat_front(shape[0], shape.skip(1), i[0], i.skip(1));
    assert(seq![shape[0]] + shape.skip(1) =~= shape);
    assert(seq![i[0]] + i.skip(1) =~= i);
}

/// What is behind the first coordinate of an index lies in what is behind that of its shape.
proof fn lemma_inside_front(shape: Seq<u64>, i: HloIndex)
    requires
        0 < shape.len() && inside(shape, i),
    ensures
        inside(shape.skip(1), i.skip(1)) && 0 <= i[0] < shape[0] && i.len() == shape.len(),
{
    reveal(inside);
    assert forall|d: int| 0 <= d < i.skip(1).len() implies 0 <= #[trigger] i.skip(1)[d]
        < shape.skip(1)[d] by {
        assert(i.skip(1)[d] == i[d + 1]);
    }
}

/// The index of number `n` of request `r` among the states, and the same number of unit `u`.
proof fn lemma_other_unit(t: Ty, requests: u64, (r, u, n): (int, int, int), long: int) -> (j:
    HloIndex)
    requires
        0 < t.shape.len() && long == volume(t.shape.skip(1)) && 0 <= n < long,
        0 <= r < requests && 0 <= u < t.shape[0],
    ensures
        ({
            let taken = states_for(t, requests).shape;
            &&& j == unflat(taken, r * long + n) && inside(taken, j) && j[0] == r
            &&& inside(t.shape, j.update(0, u)) && flat(t.shape, j.update(0, u)) == u * long + n
        }),
{
    let taken = states_for(t, requests).shape;
    assert(taken.skip(1) =~= t.shape.skip(1) && taken[0] == requests);
    // As many numbers as requests times the numbers of one.
    lemma_front(taken, taken.map_values(|n: u64| n as int));
    assert(r * long + n < requests * long) by {
        lemma_mul_inequality(r + 1, requests as int, long);
        lemma_mul_is_distributive_add_other_way(long, r, 1);
        lemma_mul_basics(long);
    }
    assert(0 <= r * long + n) by {
        lemma_mul_nonnegative(r, long);
    }
    let j = unflat(taken, r * long + n);
    lemma_index_of(taken, r * long + n);
    lemma_inside_front(taken, j);
    lemma_front(taken, j);
    lemma_place_of(taken.skip(1), j.skip(1));
    let p = flat(taken.skip(1), j.skip(1));
    lemma_mul_is_commutative(r, long);
    lemma_mul_is_commutative(j[0], long);
    lemma_fundamental_div_mod_converse(r * long + n, long, r, n);
    lemma_fundamental_div_mod_converse(r * long + n, long, j[0], p);
    assert(j[0] == r && p == n);
    let k = j.update(0, u);
    assert(k.skip(1) =~= j.skip(1));
    lemma_front(t.shape, k);
    assert(inside(t.shape, k)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < k.len() implies 0 <= #[trigger] k[d] < t.shape[d] by {
            if d > 0 {
                assert(k[d] == j[d] && taken[d] == t.shape[d]);
            }
        }
    }
    j
}

// ---------------------------------------------------------------- The kernel's shape
/// Number `n` of request `r` in the kernel's shape `[requests, taps, channels]`.
proof fn lemma_kernel_place(z: StepKernelSizes, r: int, n: int)
    requires
        0 <= r < z.requests <= u64::MAX && 0 <= n < z.taps * z.channels(),
        0 < z.taps <= u64::MAX && 0 < z.channels() <= u64::MAX,
    ensures
        ({
            let shape = seq![z.requests as u64, z.taps as u64, z.channels() as u64];
            let i = seq![r, n / z.channels(), n % z.channels()];
            inside(shape, i) && flat(shape, i) == r * (z.taps * z.channels()) + n
        }),
{
    let (wide, taps) = (z.channels(), z.taps);
    let shape = seq![z.requests as u64, taps as u64, wide as u64];
    let i = seq![r, n / wide, n % wide];
    lemma_fundamental_div_mod(n, wide);
    lemma_mod_bound(n, wide);
    lemma_div_pos_is_pos(n, wide);
    lemma_mul_is_commutative(taps, wide);
    lemma_multiply_divide_lt(n, wide, taps);
    assert(inside(shape, i)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < 3 implies 0 <= #[trigger] i[d] < shape[d] by {
            assert(d == 0 || d == 1 || d == 2);
        }
    }
    assert(flat(shape, i) == (r * taps + n / wide) * wide + n % wide) by {
        reveal_with_fuel(flat, 4);
        assert(shape.drop_last() =~= seq![z.requests as u64, taps as u64]);
        assert(shape.drop_last().drop_last() =~= seq![z.requests as u64]);
        assert(i.drop_last() =~= seq![r, n / wide] && i.drop_last().drop_last() =~= seq![r]);
        assert(shape.drop_last().drop_last().drop_last() =~= Seq::<u64>::empty());
        assert(i.drop_last().drop_last().drop_last() =~= Seq::<int>::empty());
    }
    let (q, m) = (n / wide, n % wide);
    assert((r * taps + q) * wide + m == r * (taps * wide) + (wide * q + m)) by {
        lemma_mul_is_distributive_add_other_way(wide, r * taps, q);
        lemma_mul_is_associative(r, taps, wide);
        lemma_mul_is_commutative(q, wide);
    }
}

// ---------------------------------------------------------------- What a request starts from
/// The kept inputs are handed over as they were taken out, or in the kernel's shape.
pub(crate) open spec fn as_taken(
    z: StepKernelSizes,
    kept: HloMeaning,
    taken: HloMeaning,
    t: Ty,
) -> bool {
    let to = Ty {
        element: Element::U16,
        shape: seq![z.requests as u64, z.taps as u64, z.channels() as u64],
    };
    &&& t.element is U16 && t.shape.len() > 0 && t.shape[0] == z.units
    &&& forall|w: RunStart| (#[trigger] taken(w)).ty == states_for(t, z.requests as u64)
    &&& (kept == taken && states_for(t, z.requests as u64).shape == to.shape) || kept
        == means::reshape(taken, to)
}

/// **What the kernel is handed of a request's kept inputs is the request's unit of the store.**
pub(crate) proof fn lemma_kept_starts_in(
    (z, a): (StepKernelSizes, StepArrays),
    (t, store, taken): (Ty, HloMeaning, HloMeaning),
    chip: int,
)
    requires
        takes_states(t, z.requests as u64, (store, a.from), taken) && as_taken(z, a.kept, taken, t),
        volume(t.shape.skip(1)) == z.taps * z.channels(),
        0 < z.requests <= u64::MAX && 0 < z.taps <= u64::MAX && 0 < z.channels() <= u64::MAX,
    ensures
        starts_in(z, a, InStep::Kept, (store, t.shape, chip)),
{
    let (part, long, requests) = (InStep::Kept, z.taps * z.channels(), z.requests as u64);
    let from_shape = states_for(t, requests).shape;
    let to = seq![requests, z.taps as u64, z.channels() as u64];
    assert forall|w: RunStart, r: int, n: int|
        #![trigger part.bits(the_step(z, a, w, chip), r, n)]
        ({
            let x = the_step(z, a, w, chip);
            0 <= r < z.requests && x.at1(8, r) is Int && x.has(r) && 0 <= x.from(r) < z.units && 0
                <= n < part.long(z)
        }) implies in_unit(
        (store, t.shape, chip),
        w,
        the_step(z, a, w, chip).from(r) * part.long(z) + n,
        part.bits(the_step(z, a, w, chip), r, n),
    ) by {
        let x = the_step(z, a, w, chip);
        let (u, i) = (x.from(r), seq![r, n / z.channels(), n % z.channels()]);
        let j = lemma_other_unit(t, requests, (r, u, n), long);
        lemma_kernel_place(z, r, n);
        assert(part.bits(x, r, n) == ((a.kept)(w).at)(chip, i));
        assert(taken(w).ty == states_for(t, requests));
        if a.kept == taken && from_shape == to {
            lemma_place_of(to, i);
            assert(i == j);
        }
        assert(part.bits(x, r, n) == (taken(w).at)(chip, j));
        assert(x.at1(8, r) is Int && index_at((a.from)(w), chip, r) == HloNum::Int(u));
        assert(state_taken_at(t, (store, a.from), taken, w, chip, j)) by {
            reveal(takes_states);
        }
        reveal(state_taken_at);
        assert((taken(w).at)(chip, j) == (store(w).at)(chip, j.update(0, u)));
        lemma_is_in_unit(
            (store, t.shape, chip),
            w,
            j.update(0, u),
            u * long + n,
            part.bits(x, r, n),
        );
    }
    reveal(starts_in);
}

} // verus!
