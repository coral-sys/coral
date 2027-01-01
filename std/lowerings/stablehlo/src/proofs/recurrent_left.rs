//! **What a recurrent layer's step leaves in its two stores**, in terms of the contract's nodes: in
//! the unit that a request leaves its state in stand, as bits, the numbers that the request's last
//! row has of the kept inputs (`lemma_kept_output`) and of the memory (`lemma_memory_output`). Each
//! other unit comes back to the bit: the kept inputs by our own store of them
//! ([`crate::proofs::states_left`]), the memories by what is believed of the kernel
//! (`lemma_step_leaves_units`).
//!
//! The kernel's words name the kept inputs behind a step by where each comes from, a row or what
//! was kept before. The operator says them one row after another. That the two are one is
//! `lemma_inputs_at`.
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, HloMeaning, RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::lemma_place_of,
    attended::{decoded_by, lemma_decoded},
    indices::{lemma_split_row, lemma_two},
    recurrent_call::*,
    recurrent_nodes::*,
    recurrent_rows::{lemma_inputs_fit, sizes_right},
    recurrent_step::*,
    rows::*,
    states::*,
    states_left::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_digits;
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::{conv::conv_shift_exact, state_or_zeros};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_ordering, lemma_mul_strictly_positive,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The kept inputs, one by one
/// Channel `c` of input `p` of those that request `r` keeps behind its first `n` rows: of the old
/// ones and the rows put together it is number `p + n`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn input_at(x: RecurrentCall, w: RunStart, r: int, n: int, p: int, c: int) -> real {
    let at = p + n;
    if at >= x.z.taps {
        x.row(x.start(r) + at - x.z.taps)[c]
    } else if x.has(r) {
        real_of(x.kept(w, r, at * x.z.channels() + c))
    } else {
        0real
    }
}

/// The operator, row after row, comes to that.
pub(crate) proof fn lemma_inputs_at(
    x: RecurrentCall,
    w: RunStart,
    r: int,
    n: nat,
    (p, c): (int, int),
)
    requires
        sizes_right(x.z),
        0 <= p < x.z.taps && 0 <= c < x.z.channels(),
    ensures
        0 <= p * x.z.channels() + c < x.kept_numbers(),
        state_or_zeros(x.inputs_after(w, r, n), x.kept_numbers() as nat)[p * x.z.channels() + c]
            == input_at(x, w, r, n as int, p, c),
    decreases n,
{
    let (wide, len) = (x.z.channels(), x.kept_numbers() as nat);
    let j = p * wide + c;
    lemma_digits(p as nat, x.z.taps as nat, c as nat, wide as nat);
    lemma_mul_inequality(0, p, wide);
    lemma_inputs_fit(x, w, r, n);
    if n > 0 {
        let last = (n - 1) as nat;
        let (before, own) = (x.inputs_after(w, r, last), seq![x.row(x.start(r) + n - 1)]);
        let old = state_or_zeros(before, len);
        lemma_inputs_fit(x, w, r, last);
        assert(x.inputs_after(w, r, n)[0] == old.skip(wide) + own[0] && old.len() == len) by {
            reveal(conv_shift_exact);
            assert(x.z.shift_words()[0] == wide && x.z.shift_words()[1] == x.z.taps);
        }
        lemma_mul_is_distributive_add_other_way(wide, p, 1);
        lemma_mul_is_distributive_add_other_way(wide, x.z.taps - 1, 1);
        if p < x.z.taps - 1 {
            lemma_mul_inequality(p + 1, x.z.taps - 1, wide);
            lemma_inputs_at(x, w, r, last, (p + 1, c));
            assert((old.skip(wide) + own[0])[j] == old[j + wide]);
        } else {
            assert((old.skip(wide) + own[0])[j] == own[0][c]);
        }
    }
}

/// The sizes of a believed kernel are above 0.
proof fn lemma_sizes_right(call: PinnedCall, z: StepKernelSizes, a: StepArrays, out: StepResults)
    requires
        steps_by(call, z, a, out),
    ensures
        sizes_right(z),
        0 < z.channels(),
{
    reveal(steps_by);
    reveal(is_recurrent);
    reveal(sizes_right);
    lemma_mul_strictly_positive(z.key_heads, z.key);
    lemma_mul_strictly_positive(z.value_heads, z.value);
}

/// The kernel gives for one kept input the bits of the number that stands there of the old ones and
/// the rows put together, where the request's own numbers are known.
proof fn lemma_kept_bits(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
    tables: (int, int),
    (r, p, c): (int, int, int),
)
    requires
        w.exact && 0 <= chip < w.chips,
        steps_by(call, z, a, out) && kernel_moves_the_inputs(w, call),
        ({
            let x = the_step(z, a, w, chip);
            x.tables_right(tables.0, tables.1) && x.runs(r) && inputs_whole(x, w, r)
        }),
        0 <= p < z.taps && 0 <= c < z.channels(),
    ensures
        ({
            let x = the_step(z, a, w, chip);
            rebitten(w.decode, ((out.kept)(w).at)(chip, seq![r, p, c]), Element::U16, Element::Bf16)
                == HloNum::Real(input_at(x, w, r, x.own(r), p, c))
        }),
{
    let x = the_step(z, a, w, chip);
    let (own, wide) = (x.own(r), z.channels());
    let at = p + own;
    lemma_inputs_kept(call, z, a, out, (w, chip), tables, (r, p, c));
    reveal(inputs_whole);
    if at >= z.taps {
        let t = x.start(r) + at - z.taps;
        assert(x.is_row_of(t, r));
        assert(x.at2(0, t, c) is Real);
        assert(cell((a.rows)(w), chip, t, c) == x.at2(0, t, c));
        assert(x.row(t)[c] == real_of(x.at2(0, t, c)));
        reveal(rebitten);
    } else if x.has(r) {
        let n = at * wide + c;
        lemma_digits(at as nat, z.taps as nat, c as nat, wide as nat);
        lemma_mul_inequality(0, at, wide);
        lemma_fundamental_div_mod_converse(n, wide, at, c);
        assert(x.kept(w, r, n) is Real);
        assert(x.element(3, seq![r, at, c]) == ((a.kept)(w).at)(chip, seq![r, at, c]));
    } else {
        assert(x.is_row_of(x.start(r), r));
        assert(x.at2(0, x.start(r), c) is Real);
        assert(cell((a.rows)(w), chip, x.start(r), c) == x.at2(0, x.start(r), c));
        reveal(rebitten);
    }
}

/// **What the kernel gives for a request's kept inputs are the bits of the operator's numbers**
/// behind all its rows, where the request's own numbers are known.
pub(crate) proof fn lemma_kept_number(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
    tables: (int, int),
    (r, p, c): (int, int, int),
)
    requires
        w.exact && 0 <= chip < w.chips,
        steps_by(call, z, a, out) && kernel_moves_the_inputs(w, call),
        ({
            let x = the_step(z, a, w, chip);
            x.tables_right(tables.0, tables.1) && x.runs(r) && inputs_whole(x, w, r)
        }),
        0 <= p < z.taps && 0 <= c < z.channels(),
    ensures
        ({
            let x = the_step(z, a, w, chip);
            rebitten(w.decode, ((out.kept)(w).at)(chip, seq![r, p, c]), Element::U16, Element::Bf16)
                == HloNum::Real(x.inputs_after(w, r, x.own(r) as nat)[0][p * z.channels() + c])
        }),
{
    let x = the_step(z, a, w, chip);
    lemma_sizes_right(call, z, a, out);
    lemma_kept_bits(call, z, a, out, (w, chip), tables, (r, p, c));
    lemma_inputs_at(x, w, r, x.own(r) as nat, (p, c));
    lemma_inputs_fit(x, w, r, x.own(r) as nat);
}

// ---------------------------------------------------------------- The table of units
/// **The table of the units that are written is one as our own store asks it**, and a request with
/// rows names a unit of the store that is not the first.
pub(crate) proof fn lemma_step_goals(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
    (live, served): (int, int),
)
    requires
        steps_by(call, z, a, out),
        the_step(z, a, w, chip).tables_right(live, served),
    ensures
        goals_asked((a.to)(w), chip) && (a.to)(w).ty.shape == seq![z.requests as u64],
        z.requests <= u64::MAX,
        forall|r: int|
            0 <= r < z.requests ==> #[trigger] index_at((a.to)(w), chip, r) == HloNum::Int(
                the_step(z, a, w, chip).to(r),
            ),
        forall|r: int| #[trigger]
            the_step(z, a, w, chip).runs(r) ==> 1 <= the_step(z, a, w, chip).to(r) < z.units,
{
    let x = the_step(z, a, w, chip);
    let to = (a.to)(w);
    lemma_step_typed(call, z, a, out, w, chip);
    assert(x.xs[9] == to);
    assert(to.ty.shape == seq![z.requests as u64] && 0 <= z.requests <= u64::MAX) by {
        reveal(is_recurrent);
        reveal(RecurrentCall::typed);
        let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
        let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
        assert(shapes.len() == 12);
        assert(shapes[9] == seq![z.requests]);
        assert(shapes[9].len() == 1 && shapes[9][0] == z.requests);
        assert(x.xs[9].ty == call.inputs@[9].spec());
        assert(to.ty.shape =~= seq![z.requests as u64]);
    }
    reveal(RecurrentCall::tables_right);
    assert forall|r: int| 0 <= r < z.requests implies #[trigger] index_at(to, chip, r)
        == HloNum::Int(x.to(r)) by {
        reveal(RecurrentCall::tables_known);
        assert(inside(x.xs[9].ty.shape, seq![r])) by {
            reveal(inside);
        }
        assert(x.element(9, seq![r]) is Int);
    }
    assert forall|r: int| 0 <= r < z.requests implies 0 <= #[trigger] x.to(r) < z.units && (r
        < served ==> 1 <= x.to(r)) && (served <= r ==> x.to(r) == 0) by {
        reveal(RecurrentCall::units_right);
        assert(0 <= x.from(r));
    }
    assert(goals_asked(to, chip)) by {
        reveal(goals_asked);
        assert forall|r: int, q: int|
            0 <= r < z.requests && 0 <= q < z.requests && r != q && #[trigger] index_at(to, chip, r)
                == #[trigger] index_at(to, chip, q) implies index_at(to, chip, r) == HloNum::Int(
            0,
        ) by {
            assert(x.to(r) == x.to(q));
            if r < served && q < served {
                reveal(RecurrentCall::units_right);
                assert(x.to(r) != x.to(q));
            }
        }
    }
    assert forall|r: int| #[trigger] x.runs(r) implies 1 <= x.to(r) < z.units by {
        assert(r < served) by {
            lemma_runs_are_served(x, live, served, r);
        }
    }
}

/// A request with rows is one of those that are served.
proof fn lemma_runs_are_served(x: RecurrentCall, live: int, served: int, r: int)
    requires
        x.rows_by_request(live, served) && x.runs(r),
    ensures
        r < served,
{
    assert(x.start(served) == live && x.start(x.z.requests) == live && 0 < served <= x.z.requests)
        by {
        reveal(RecurrentCall::rows_by_request);
    }
    if served <= r {
        lemma_starts_go_up(x, live, served, served, r);
        lemma_starts_go_up(x, live, served, r + 1, x.z.requests);
    }
}

// ---------------------------------------------------------------- The two outputs
/// The type `t` is one of a store of kept inputs: units of as many numbers as a request keeps, in
/// whatever shape.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_kept_store(z: StepKernelSizes, t: Ty) -> bool {
    &&& t.element is U16 && t.shape.len() > 0 && t.shape[0] == z.units
    &&& volume(t.shape.skip(1)) == z.taps * z.channels()
}

/// Number `n` of unit `u` of a store of type `t`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn in_unit(t: Ty, u: int, n: int) -> HloIndex {
    seq![u] + unflat(t.shape.skip(1), n)
}

/// The index at a place is one of the value, and has that place.
proof fn lemma_unflat(shape: Seq<u64>, k: int)
    requires
        0 <= k < volume(shape),
    ensures
        inside(shape, unflat(shape, k)),
        flat(shape, unflat(shape, k)) == k,
    decreases shape.len(),
{
    reveal(inside);
    if shape.len() > 0 {
        let (rest, last) = (shape.drop_last(), shape.last());
        lemma_split_row_any(volume(rest), last as int, k);
        let (i, e) = (unflat(rest, k / last as int), k % last as int);
        lemma_unflat(rest, k / last as int);
        assert(i.push(e).drop_last() =~= i);
        assert forall|d: int| 0 <= d < shape.len() implies 0 <= #[trigger] i.push(e)[d]
            < shape[d] by {
            if d < rest.len() {
                assert(i[d] == i.push(e)[d] && rest[d] == shape[d]);
            }
        }
    }
}

/// **The place of number `n` of unit `u`**: the units before it, and then the number.
pub(crate) proof fn lemma_unit_and_number(t: Ty, u: int, n: int)
    requires
        t.shape.len() > 0 && 0 <= u < t.shape[0] && 0 <= n < volume(t.shape.skip(1)),
    ensures
        inside(t.shape, in_unit(t, u, n)),
        flat(t.shape, in_unit(t, u, n)) == u * volume(t.shape.skip(1)) + n,
{
    let (unit, i) = (t.shape.skip(1), in_unit(t, u, n));
    let e = unflat(unit, n);
    lemma_unflat(unit, n);
    assert(e.len() == unit.len()) by {
        reveal(inside);
    }
    assert(t.shape =~= seq![t.shape[0]] + unit);
    lemma_flat_front(t.shape[0], unit, u, e);
    assert(inside(t.shape, i)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < t.shape[d] by {
            if d > 0 {
                assert(i[d] == e[d - 1] && t.shape[d] == unit[d - 1]);
            }
        }
    }
}

/// A number below a product, in its two digits.
proof fn lemma_split_row_any(rows: int, long: int, k: int)
    requires
        0 <= k < rows * long && 0 <= long,
    ensures
        0 < long && 0 <= k / long < rows && 0 <= k % long < long,
        k == (k / long) * long + k % long,
{
    if long == 0 {
        lemma_mul_basics(rows);
    }
    lemma_fundamental_div_mod(k, long);
    lemma_mul_is_commutative(long, k / long);
    lemma_mul_is_commutative(rows, long);
    lemma_div_pos_is_pos(k, long);
    lemma_multiply_divide_lt(k, long, rows);
}

/// **The place of an index is that of its unit and then its place in the unit.**
pub(crate) proof fn lemma_flat_front(front: u64, unit: Seq<u64>, r: int, j: HloIndex)
    requires
        j.len() == unit.len(),
    ensures
        flat(seq![front] + unit, seq![r] + j) == r * volume(unit) + flat(unit, j),
        volume(seq![front] + unit) == front * volume(unit),
    decreases unit.len(),
{
    let (s, i) = (seq![front] + unit, seq![r] + j);
    if unit.len() == 0 {
        assert(s.drop_last() =~= Seq::<u64>::empty() && i.drop_last() =~= Seq::<int>::empty());
        assert(flat(s.drop_last(), i.drop_last()) == 0 && volume(s.drop_last()) == 1);
        assert(s.last() == front && i.last() == r);
        lemma_mul_basics(front as int);
        lemma_mul_basics(r);
    } else {
        let (rest, k, last) = (unit.drop_last(), j.drop_last(), unit.last() as int);
        lemma_flat_front(front, rest, r, k);
        assert(s.drop_last() =~= seq![front] + rest && i.drop_last() =~= seq![r] + k);
        assert(s.last() == unit.last() && i.last() == j.last());
        lemma_mul_is_distributive_add_other_way(last, r * volume(rest), flat(rest, k));
        lemma_mul_is_associative(r, volume(rest), last);
        lemma_mul_is_associative(front as int, volume(rest), last);
    }
}

/// **The same numbers in the shape of the store's units**: number `n` of what request `r` keeps is
/// number `n` of its unit there.
proof fn lemma_in_unit(
    z: StepKernelSizes,
    t: Ty,
    x: HloMeaning,
    w: RunStart,
    c: int,
    r: int,
    n: int,
)
    requires
        is_kept_store(z, t) && x(w).ty == step_result(z, 0),
        0 <= z.requests <= u64::MAX && 0 < z.taps <= u64::MAX && 0 < z.channels() <= u64::MAX,
        0 <= r < z.requests && 0 <= n < z.taps * z.channels(),
    ensures
        ({
            let to = states_for(t, z.requests as u64);
            let i = in_unit(t, r, n);
            &&& inside(to.shape, i)
            &&& (in_shape(x, step_result(z, 0), to)(w).at)(c, i) == (x(w).at)(
                c,
                seq![r, n / z.channels(), n % z.channels()],
            )
        }),
{
    let (q, unit) = (z.requests as u64, t.shape.skip(1));
    let (from, to) = (step_result(z, 0), states_for(t, q));
    let own = seq![z.taps as u64, z.channels() as u64];
    let (p, k) = (n / z.channels(), n % z.channels());
    let (i, j) = (in_unit(t, r, n), seq![r, p, k]);
    lemma_unflat(unit, n);
    assert(to.shape =~= seq![q] + unit);
    assert(from.shape =~= seq![q] + own);
    assert(j =~= seq![r] + seq![p, k]);
    lemma_split_row(own[0], own[1], n);
    lemma_two(own[0], own[1], p, k);
    assert(inside(to.shape, i) && inside(from.shape, j)) by {
        reveal(inside);
        let u = unflat(unit, n);
        assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < to.shape[d] by {
            if d > 0 {
                assert(i[d] == u[d - 1] && to.shape[d] == unit[d - 1]);
            }
        }
    }
    assert(unflat(unit, n).len() == unit.len()) by {
        reveal(inside);
    }
    lemma_flat_front(q, unit, r, unflat(unit, n));
    lemma_flat_front(q, own, r, seq![p, k]);
    assert(flat(to.shape, i) == flat(from.shape, j));
    lemma_place_of(from.shape, j);
    if from.shape == to.shape {
        lemma_place_of(to.shape, i);
        assert(i == j);
    }
}

/// **Our own store has the request's kept inputs in the request's unit**, as the kernel gave them.
proof fn lemma_kept_stored(
    (call, out): (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    (w, chip): (RunStart, int),
    tables: (int, int),
    (t, store, left): (Ty, HloMeaning, HloMeaning),
    (r, n): (int, int),
)
    requires
        steps_by(call, z, a, out) && (out.kept)(w).ty == step_result(z, 0),
        the_step(z, a, w, chip).tables_right(tables.0, tables.1),
        the_step(z, a, w, chip).runs(r),
        is_kept_store(z, t) && puts_kept(z, a, out, t, store, left),
        0 < z.taps <= u64::MAX && 0 < z.channels() <= u64::MAX,
        0 <= n < z.taps * z.channels(),
    ensures
        (left(w).at)(chip, in_unit(t, the_step(z, a, w, chip).to(r), n)) == ((out.kept)(w).at)(
            chip,
            seq![r, n / z.channels(), n % z.channels()],
        ),
{
    let x = the_step(z, a, w, chip);
    let i = in_unit(t, x.to(r), n);
    let arrays = kept_arrays(z, a, out, t, store);
    lemma_step_goals(call, z, a, out, (w, chip), tables);
    lemma_in_unit(z, t, out.kept, w, chip, r, n);
    assert(inside(t.shape, i)) by {
        lemma_unflat(t.shape.skip(1), n);
        reveal(inside);
        let u = unflat(t.shape.skip(1), n);
        assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < t.shape[d] by {
            if d > 0 {
                assert(i[d] == u[d - 1] && t.shape[d] == t.shape.skip(1)[d - 1]);
            }
        }
    }
    assert(state_left_at(z.requests as u64, arrays, left, w, chip, i)) by {
        reveal(puts_states);
        assert(goals_asked((arrays.to)(w), chip));
    }
    reveal(state_left_at);
    assert(index_at((arrays.to)(w), chip, r) == HloNum::Int(i[0]));
    assert(i.update(0, r) =~= in_unit(t, r, n));
}

/// What our own store of the kept inputs reads.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn kept_arrays(
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    t: Ty,
    store: HloMeaning,
) -> StateArrays {
    StateArrays {
        store,
        to: a.to,
        new: in_shape(out.kept, step_result(z, 0), states_for(t, z.requests as u64)),
    }
}

/// **`left` is the store of type `t` with what the call gave for the kept inputs**, by our own
/// [`crate::emit::recurrent::put`].
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn puts_kept(
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    t: Ty,
    store: HloMeaning,
    left: HloMeaning,
) -> bool {
    puts_states(t, z.requests as u64, kept_arrays(z, a, out, t, store), left)
}

/// Row `t` is the last of request `r`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_last_of(x: RecurrentCall, t: int, r: int) -> bool {
    x.is_row_of(t, r) && t + 1 == x.start(r + 1)
}

/// **The output of the kept inputs**: at a request's last row, the unit that the request leaves its
/// state in holds the bits of the node's row, number by number.
pub(crate) proof fn lemma_kept_output(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (row, r, n): (int, int, int),
    (t, store, left): (Ty, HloMeaning, HloMeaning),
)
    requires
        row_there(of, z, a, at, tables, (row, r)),
        is_last_of(the_step(z, a, at.0, at.1), row, r),
        inputs_whole(the_step(z, a, at.0, at.1), at.0, r),
        kernel_moves_the_inputs(at.0, of.0),
        is_kept_store(z, t) && puts_kept(z, a, of.1, t, store, left),
        0 <= n < z.taps * z.channels() <= u64::MAX,
    ensures
        ({
            let (x, v) = (the_step(z, a, at.0, at.1), in_step(z, a, InStep::Kept)(at.0));
            &&& is_row(v, at.1, row)
            &&& rebitten(
                at.0.decode,
                (left(at.0).at)(at.1, in_unit(t, x.to(r), n)),
                Element::U16,
                Element::Bf16,
            ) == HloNum::Real(row_of(v, at.1, row)[n])
        }),
{
    let x = the_step(z, a, at.0, at.1);
    let (p, c) = (n / z.channels(), n % z.channels());
    assert(x.runs(r));
    lemma_sizes_right(of.0, z, a, of.1);
    reveal(sizes_right);
    lemma_mul_ordering(z.taps, z.channels());
    lemma_split_row_any(z.taps, z.channels(), n);
    assert((of.1.kept)(at.0).ty == step_result(z, 0)) by {
        reveal(steps_by);
    }
    lemma_kept_stored(of, z, a, at, tables, (t, store, left), (r, n));
    lemma_kept_number(of.0, z, a, of.1, at, tables, (r, p, c));
    lemma_in_step_row(of, z, a, at, tables, (row, r), InStep::Kept);
    assert((row - x.start(r)) as nat + 1 == x.own(r) as nat);
}

/// **The output of the memory**: at a request's last row, the unit that the request leaves its
/// state in holds the bits of the node's row.
pub(crate) proof fn lemma_memory_output(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (t, r): (int, int),
    n: int,
)
    requires
        row_there(of, z, a, at, tables, (t, r)),
        is_last_of(the_step(z, a, at.0, at.1), t, r),
        the_step(z, a, at.0, at.1).request_whole(at.0, r),
        kernel_leaves_the_memories(at.0, of.0),
        InStep::Memory.long(z) <= u64::MAX,
        0 <= n < the_step(z, a, at.0, at.1).memory_numbers(),
    ensures
        ({
            let (x, v) = (the_step(z, a, at.0, at.1), in_step(z, a, InStep::Memory)(at.0));
            &&& is_row(v, at.1, t)
            &&& rebitten(
                at.0.decode,
                ((of.1.memories)(at.0).at)(at.1, x.place(x.to(r), n)),
                Element::U32,
                Element::F32,
            ) == HloNum::Real(row_of(v, at.1, t)[n])
        }),
{
    let x = the_step(z, a, at.0, at.1);
    assert(x.runs(r));
    let last = x.memory_after(at.0, r, x.own(r) as nat)[0];
    assert((t - x.start(r)) as nat + 1 == x.own(r) as nat);
    assert(rebitten(
        at.0.decode,
        ((of.1.memories)(at.0).at)(at.1, x.place(x.to(r), n)),
        Element::U32,
        Element::F32,
    ) == HloNum::Real(last[n])) by {
        lemma_memory_left(of.0, z, a, of.1, at, tables, (r, n));
        reveal(rebitten);
    }
    assert(is_row(in_step(z, a, InStep::Memory)(at.0), at.1, t) && row_of(
        in_step(z, a, InStep::Memory)(at.0),
        at.1,
        t,
    ) == last) by {
        lemma_in_step_row(of, z, a, at, tables, (t, r), InStep::Memory);
    }
}

// ---------------------------------------------------------------- The bytes
/// The tables of the call are as the contract asks, for some number of live rows and requests.
#[verifier::opaque]
pub open spec fn some_tables_right(x: RecurrentCall) -> bool {
    exists|live: int, served: int| #[trigger] x.tables_right(live, served)
}

/// **Each launch of the unit gives the kernel such tables**, on the chip.
#[verifier::opaque]
pub open spec fn launches_say_tables(
    (p, rd, k): (Program, ByteReading, KernelContract),
    z: StepKernelSizes,
    a: StepArrays,
    chip: int,
) -> bool {
    forall|run: (Args, Mem, bool, RunsOwn)| #[trigger]
        launched(p, k, run.0, run.1) ==> some_tables_right(
            the_step(z, a, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), chip),
        )
}

/// **The kernel leaves every other memory alone** in each launch of the unit, so the bytes of the
/// store come back by `lemma_states_come_back`.
pub(crate) proof fn lemma_step_leaves_units(
    (p, rd, k): (Program, ByteReading, KernelContract),
    s: StoreOfStates,
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
)
    requires
        states_lie(p, s) && states_point(p, k, s) && 0 <= s.chip < p.chips,
        steps_by(call, z, a, out),
        s.before() == a.memories && s.goals() == a.to,
        s.at.t == call.inputs@[4].spec() && s.at.requests == z.requests,
        forall|v: int| #[trigger] s.is_output(p, v) ==> p.outputs[v] == out.memories,
        forall|w: RunStart|
            w.kernels == rd.kernels && w.decode == decoded_by(rd)
                ==> #[trigger] kernel_keeps_the_other_memories(w, call),
        launches_say_tables((p, rd, k), z, a, s.chip),
    ensures
        leaves_units(p, rd, k, s),
{
    reveal(leaves_units);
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
        let x = the_step(z, a, w, s.chip);
        lemma_decoded(p, rd, launch_of(k), (run.0, run.1), run.2, run.3);
        assert(w.chips == p.chips) by {
            reveal(world);
        }
        assert(some_tables_right(x)) by {
            reveal(launches_say_tables);
        }
        reveal(some_tables_right);
        let (live, served) = choose|live: int, served: int| #[trigger] x.tables_right(live, served);
        lemma_step_goals(call, z, a, out, (w, s.chip), (live, served));
        assert forall|r: int| #[trigger] x.runs(r) implies x.to(r) != i[0] by {
            assert(index_at((a.to)(w), s.chip, r) == HloNum::Int(x.to(r)));
            lemma_goal_is(p, rd, k, s, run, r);
            reveal(StatesIn::is_nobodys);
        }
        lemma_other_memories_stay(call, z, a, out, (w, s.chip), (live, served), i);
        reveal(stays_at);
    }
}

} // verus!
