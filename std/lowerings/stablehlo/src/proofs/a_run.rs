//! **A run of a compiled file is there** (`lemma_a_run_is_there`): for a finished module whose
//! steps are of the types that they give, and for whatever each chip is given, there are bytes for
//! each result that hold what the meaning says. So `file_keeps_meaning`, which the theorems about a
//! program take as a premise, is never a sentence that only a file without a run could keep. Of
//! what is believed of a file, that it holds what its lines say, [`super::text::lines_run`] shows
//! the same.
//!
//! It is so for kernels that leave bits where they are given nothing but bits (`kernels_fit`), as
//! those of [`super::known_kernels`] do.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Module, Ty, Val};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    believed::*, border::*, num::*, ops::*, text::types_made, values, RunStart, RunsOwn,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{fitting::*, module::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Bytes for one element
// verus-lint: allow(bytes): what a chip has is bytes, and these are what a run gives
/// The bytes of what is known of an element, and zeros where nothing is.
pub(crate) open spec fn bytes_for(e: Element, n: HloNum) -> Seq<u8> {
    match n {
        HloNum::Int(q) => bytes_of(pattern(e, q), width(e)),
        _ => bytes_of(0, width(e)),
    }
}

/// `256^n`.
spec fn many_bytes(n: nat) -> int
    decreases n,
{
    if n == 0 {
        1
    } else {
        256 * many_bytes((n - 1) as nat)
    }
}

/// The bytes of a number, read again.
proof fn lemma_bytes_back(p: int, n: nat)
    requires
        0 <= p < many_bytes(n),
    ensures
        bytes_of(p, n).len() == n && little_endian(bytes_of(p, n)) == p,
    decreases n,
{
    if n > 0 {
        let rest = bytes_of(p / 256, (n - 1) as nat);
        lemma_bytes_back(p / 256, (n - 1) as nat);
        let all = bytes_of(p, n);
        assert(all == seq![(p % 256) as u8] + rest);
        assert(all.drop_first() =~= rest);
        assert(all[0] as int == p % 256);
        assert(little_endian(all) == p % 256 + 256 * (p / 256));
    }
}

/// An element that fits its type has bytes, and they hold it.
proof fn lemma_element_held(rd: ByteReading, e: Element, n: HloNum)
    requires
        fits_type(e, n),
    ensures
        bytes_for(e, n).len() == width(e) && holds_element(rd, e, n, bytes_for(e, n)),
{
    reveal_with_fuel(many_bytes, 9);
    assert(many_bytes(1) == 0x100 && many_bytes(2) == 0x1_0000 && many_bytes(4) == 0x1_0000_0000
        && many_bytes(8) == 0x1_0000_0000_0000_0000);
    assert(many_bytes(width(e)) == patterns(e));
    if let HloNum::Int(q) = n {
        let p = pattern(e, q);
        assert(p == if q >= 0 {
            q
        } else {
            q + patterns(e)
        }) by {
            let n = patterns(e);
            if q >= 0 {
                vstd::arithmetic::div_mod::lemma_small_mod(q as nat, n as nat);
            } else {
                vstd::arithmetic::div_mod::lemma_small_mod((q + n) as nat, n as nat);
                vstd::arithmetic::div_mod::lemma_mod_add_multiples_vanish(q, n);
            }
        }
        lemma_bytes_back(p, width(e));
        assert(of_pattern(e, p) == n);
    } else {
        lemma_bytes_back(0, width(e));
    }
}

// ---------------------------------------------------------------- One array
// verus-lint: allow(bytes): what a chip has is bytes, and these are what a run gives
/// The bytes of what chip `c` has of a value: element by element.
pub(crate) open spec fn array_for(kind: Ty, x: HloValue, c: int) -> Seq<u8> {
    let k = width(kind.element) as int;
    Seq::new(
        (volume(kind.shape) * k) as nat,
        |b: int| bytes_for(kind.element, (x.at)(c, unflat(kind.shape, b / k)))[b % k],
    )
}

/// A shape has no less than no element.
pub(crate) proof fn lemma_volume_is_none_below(shape: Seq<u64>)
    ensures
        volume(shape) >= 0,
    decreases shape.len(),
{
    if shape.len() > 0 {
        lemma_volume_is_none_below(shape.drop_last());
        vstd::arithmetic::mul::lemma_mul_nonnegative(
            volume(shape.drop_last()),
            shape.last() as int,
        );
    }
}

/// Byte `b` of element `x` among elements of `k` bytes.
proof fn lemma_byte_of(x: int, b: int, k: int, many: int)
    requires
        0 <= x < many && 0 <= b < k,
    ensures
        0 <= x * k + b < many * k && (x * k + b) / k == x && (x * k + b) % k == b,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(x * k + b, k, x, b);
    vstd::arithmetic::mul::lemma_mul_inequality(x + 1, many, k);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(k, x, 1);
    vstd::arithmetic::mul::lemma_mul_nonnegative(x, k);
}

/// They hold the value, element by element.
pub(crate) proof fn lemma_array_held(rd: ByteReading, kind: Ty, x: HloValue, c: int, i: HloIndex)
    requires
        fits(x) && x.ty == kind && inside(kind.shape, i),
    ensures
        array_for(kind, x, c).len() == volume(kind.shape) * width(kind.element),
        holds_element(
            rd,
            kind.element,
            (x.at)(c, i),
            bytes_at(array_for(kind, x, c), kind.element, flat(kind.shape, i)),
        ),
{
    let (e, k, all) = (kind.element, width(kind.element) as int, array_for(kind, x, c));
    let (at, many) = (flat(kind.shape, i), volume(kind.shape));
    lemma_volume_is_none_below(kind.shape);
    vstd::arithmetic::mul::lemma_mul_nonnegative(many, k);
    crate::proofs::array_places::lemma_place_of(kind.shape, i);
    let n = (x.at)(c, i);
    assert(fits_type(e, n)) by {
        reveal(fits);
    }
    lemma_element_held(rd, e, n);
    let own = bytes_at(all, e, at);
    lemma_byte_of(at, 0, k, many);
    lemma_byte_of(at, k - 1, k, many);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(k, at, 1);
    assert(own =~= bytes_for(e, n)) by {
        assert forall|b: int| 0 <= b < k implies own[b] == #[trigger] bytes_for(e, n)[b] by {
            lemma_byte_of(at, b, k, many);
            assert(own[b] == all[at * k + b]);
        }
    }
}

// ---------------------------------------------------------------- One run
/// What the module gives when chip `c` holds the bytes of its results.
pub(crate) open spec fn gives_for(p: Program, w: RunStart) -> Seq<ChipHolds> {
    Seq::new(
        p.chips,
        |c: int|
            ChipHolds {
                arrays: Seq::new(
                    those_on(given_arrays(p), c).len(),
                    |v: int|
                        ArrayBytes {
                            bytes: array_for(
                                own_type(p.gives[those_on(given_arrays(p), c)[v]].array),
                                p.outputs[v](w),
                                c,
                            ),
                        },
                ),
            },
    )
}

/// No result of the module is a chip's own number, and its steps are of the types that they give.
pub closed spec fn has_runs(m: Module) -> bool {
    let inputs = specs(m.inputs@);
    &&& all_alike(inputs, m.steps@)
    &&& forall|o: int|
        0 <= o < m.outputs@.len() ==> (#[trigger] m.outputs@[o]).0 < types_made(
            inputs,
            m.steps@,
        ).len() && !chips_own(inputs.len(), m.steps@)[m.outputs@[o].0 as int]
}

/// The two say it.
pub(crate) proof fn lemma_has_runs(m: Module)
    requires
        all_alike(specs(m.inputs@), m.steps@),
        forall|o: int|
            0 <= o < m.outputs@.len() ==> (#[trigger] m.outputs@[o]).0 < types_made(
                specs(m.inputs@),
                m.steps@,
            ).len() && !chips_own(specs(m.inputs@).len(), m.steps@)[m.outputs@[o].0 as int],
    ensures
        has_runs(m),
{
}

/// And it says the two.
pub(crate) proof fn lemma_runs_alike(m: Module)
    requires
        has_runs(m),
    ensures
        all_alike(specs(m.inputs@), m.steps@),
        forall|o: int|
            0 <= o < m.outputs@.len() ==> (#[trigger] m.outputs@[o]).0 < types_made(
                specs(m.inputs@),
                m.steps@,
            ).len() && !chips_own(specs(m.inputs@).len(), m.steps@)[m.outputs@[o].0 as int],
{
}

/// What a run starts from fits, whatever the chips were given.
pub(crate) proof fn lemma_given_fits(
    m: Module,
    rd: ByteReading,
    takes: Seq<ChipHolds>,
    own: RunsOwn,
)
    requires
        m.right(),
    ensures
        inputs_fit(given_world(m.program(), rd, takes, own), specs(m.inputs@)),
{
    let (p, inputs) = (m.program(), specs(m.inputs@));
    let w = given_world(p, rd, takes, own);
    reveal(given_world);
    reveal(Module::right);
    assert(m.right_in(w));
    reveal(Module::right_in);
    reveal(border_is);
    let arrays = arrays_taken(m.takes@);
    assert(taken_arrays(p) =~= arrays);
    assert(own_types_are(arrays, 0, inputs)) by {
        reveal(types_on_all);
    }
    reveal(own_types_are);
    let kinds = those_on(arrays, 0).map_values(|t: int| own_type(arrays[t]));
    assert(kinds =~= inputs);
    assert forall|v: int, c: int, i: HloIndex|
        0 <= v < inputs.len() && !float_format(inputs[v].element) implies fits_type(
        inputs[v].element,
        #[trigger] w.inputs[v](c, i),
    ) by {
        if has_place(p.chips, kinds[v].shape, c, i) {
            let b = bytes_at(takes[c].arrays[v].bytes, kinds[v].element, flat(kinds[v].shape, i));
            lemma_number_is_no_less(b);
        }
    }
    reveal(inputs_fit);
}

/// Bytes are a number from 0 on.
proof fn lemma_number_is_no_less(b: Seq<u8>)
    ensures
        little_endian(b) >= 0,
    decreases b.len(),
{
    if b.len() > 0 {
        lemma_number_is_no_less(b.drop_first());
    }
}

/// **There is a run**: whatever the chips are given, bytes for each result that hold what the
/// module means, for something that a run can have of its own.
pub proof fn lemma_a_run_is_there(m: Module, rd: ByteReading, takes: Seq<ChipHolds>) -> (r: (
    RunsOwn,
    Seq<ChipHolds>,
))
    requires
        m.right() && has_runs(m) && kernels_fit(rd.kernels),
    ensures
        is_own(r.0),
        forall|c: int, v: int|
            0 <= c < m.program().chips && 0 <= v < those_on(given_arrays(m.program()), c).len()
                ==> #[trigger] output_kept(
                m.program(),
                rd,
                given_world(m.program(), rd, takes, r.0),
                r.1,
                c,
                v,
            ),
{
    let own = lemma_some_own();
    let (p, inputs) = (m.program(), specs(m.inputs@));
    let w = given_world(p, rd, takes, own);
    let gives = gives_for(p, w);
    lemma_given_fits(m, rd, takes, own);
    assert(!w.exact && w.kernels == rd.kernels) by {
        reveal(given_world);
    }
    lemma_values_fit(w, inputs, m.calls@, m.steps@);
    reveal(Module::right);
    assert(m.right_in(w));
    reveal(Module::right_in);
    reveal(border_is);
    let arrays = arrays_given(m.gives@);
    assert(given_arrays(p) =~= arrays);
    assert forall|c: int, v: int|
        0 <= c < p.chips && 0 <= v < those_on(
            given_arrays(p),
            c,
        ).len() implies #[trigger] output_kept(p, rd, w, gives, c, v) by {
        let kinds = m.outputs@.map_values(|o: Val| m.m(o)(w).ty);
        assert(own_types_are(arrays, c, kinds)) by {
            reveal(types_on_all);
        }
        reveal(own_types_are);
        let g = those_on(arrays, c)[v];
        lemma_those_on(arrays, c);
        assert(arrays[g] == p.gives[g].array);
        let (kind, x) = (own_type(p.gives[g].array), p.outputs[v](w));
        let at = m.outputs@[v].0 as int;
        assert(x == values(w, inputs, m.calls@, m.steps@)[at]);
        assert(kinds[v] == x.ty && x.ty == kind && fits(x));
        assert(gives[c].arrays[v].bytes == array_for(kind, x, c));
        lemma_volume_is_none_below(kind.shape);
        vstd::arithmetic::mul::lemma_mul_nonnegative(
            volume(kind.shape),
            width(kind.element) as int,
        );
        assert forall|i: HloIndex| #[trigger] inside(kind.shape, i) implies holds_element(
            rd,
            kind.element,
            (x.at)(c, i),
            bytes_at(gives[c].arrays[v].bytes, kind.element, flat(kind.shape, i)),
        ) by {
            lemma_array_held(rd, kind, x, c, i);
        }
        reveal(output_kept);
    }
    (own, gives)
}

} // verus!
