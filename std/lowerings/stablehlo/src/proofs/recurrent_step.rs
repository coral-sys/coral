//! **What the call of a recurrent kernel gives in a text** (`steps_by`): the kernel's words
//! ([`crate::proofs::recurrent_call`]) in terms of the values that the text hands over and gets
//! back. Each lemma rests on one part of what is believed of the kernel, as a condition:
//! - a row that comes back is what the words say that the row reads (`lemma_row_read`);
//! - the memories that come back are the requests' own, and every other one is as it was
//!   (`lemma_memory_left`, `lemma_other_memories_stay`);
//! - of the inputs that a request keeps, the old ones are the same integers and the new ones hold
//!   its rows (`lemma_inputs_kept`).
//!
//! And what the words read of the operands are the rows and arrays that the text handed over
//! (`lemma_numbers_handed`), known where those are (`lemma_request_known`).
#[cfg(verus_keep_ghost)]
use crate::calls::{
    believed::{is_believed, BELIEVED_EPSILON},
    PinnedCall,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::ir::Ty;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    indices::{lemma_split_row, lemma_two},
    recurrent_call::*,
    rows::*,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The call in the text
/// The arrays that the call is made of, by what they are.
pub ghost struct StepArrays {
    /// Each row's queries, keys and values before the convolution.
    pub rows: HloMeaning,
    /// Each row's numbers for the write gate.
    pub write: HloMeaning,
    /// And for the forget gate.
    pub forget: HloMeaning,
    /// The inputs that each request had kept, as bits.
    pub kept: HloMeaning,
    /// The store of memories, as bits.
    pub memories: HloMeaning,
    /// The convolution's weight.
    pub weight: HloMeaning,
    /// Its type, which has the kernel's numbers and perhaps another shape.
    pub weight_ty: Ty,
    /// The logarithm of the rate of forgetting.
    pub rate: HloMeaning,
    /// Its bias.
    pub bias: HloMeaning,
    /// The unit that each request starts from.
    pub from: HloMeaning,
    /// The unit that it leaves its state in.
    pub to: HloMeaning,
    /// Whether it has a state.
    pub has: HloMeaning,
    /// Its first row.
    pub starts: HloMeaning,
}

/// What comes back.
pub ghost struct StepResults {
    /// The inputs that each request keeps now, as bits.
    pub kept: HloMeaning,
    /// The store of memories.
    pub memories: HloMeaning,
    /// What each row reads.
    pub read: HloMeaning,
}

/// The type that the kernel takes the weight in.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn weight_taken(z: StepKernelSizes) -> Ty {
    Ty { element: Element::Bf16, shape: seq![z.channels() as u64, (z.taps + 1) as u64] }
}

/// The weight as the kernel takes it.
// verus-lint: allow(no-new-open-spec): an operand by name, which each proof about the call unfolds
pub open spec fn weight_handed(z: StepKernelSizes, a: StepArrays) -> HloMeaning {
    let to = weight_taken(z);
    if a.weight_ty.shape == to.shape {
        a.weight
    } else {
        means::reshape(a.weight, to)
    }
}

/// What the kernel is given, in its order.
// verus-lint: allow(no-new-open-spec): the operands by name, which each proof about the call unfolds
pub open spec fn step_handed(z: StepKernelSizes, a: StepArrays) -> Seq<HloMeaning> {
    let (weight, rate, bias, from, to) = (weight_handed(z, a), a.rate, a.bias, a.from, a.to);
    let (kept, memories) = (a.kept, a.memories);
    seq![a.rows, a.write, a.forget, kept, memories, weight, rate, bias, from, to, a.has, a.starts]
}

/// The call on chip `chip`, in run `w`.
// verus-lint: allow(no-new-open-spec): the call by name, which each proof about it unfolds
pub open spec fn the_step(
    z: StepKernelSizes,
    a: StepArrays,
    w: RunStart,
    chip: int,
) -> RecurrentCall {
    RecurrentCall { z, xs: means::all_in(step_handed(z, a), w), chip }
}

/// **The text has the call there**: `call` is a believed kernel of these sizes, and `out` is what
/// it gives for the arrays `a`.
#[verifier::opaque]
pub open spec fn steps_by(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
) -> bool {
    let xs = step_handed(z, a);
    &&& is_recurrent(call, z)
    &&& forall|i: int| 0 <= i < 12 && i != 5 ==> typed_as(#[trigger] xs[i], call.inputs@[i].spec())
    &&& typed_as(a.weight, a.weight_ty) && a.weight_ty.element is Bf16 && volume(a.weight_ty.shape)
        == volume(call.inputs@[5].spec().shape)
    &&& out.kept == means::called(call.kernel(), xs, 0, step_result(z, 0))
    &&& out.memories == means::called(call.kernel(), xs, 1, step_result(z, 1))
    &&& out.read == means::called(call.kernel(), xs, 2, step_result(z, 2))
}

/// The type of result `n`: the kept inputs, the memories, what the rows read.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn step_result(z: StepKernelSizes, n: int) -> Ty {
    if n == 0 {
        kept_result(z)
    } else if n == 1 {
        memories_result(z)
    } else {
        Ty { element: Element::Bf16, shape: seq![z.rows as u64, (z.value_heads * z.value) as u64] }
    }
}

/// The type of the kept inputs.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn kept_result(z: StepKernelSizes) -> Ty {
    Ty { element: Element::U16, shape: seq![z.requests as u64, z.taps as u64, z.channels() as u64] }
}

/// The type of the memories.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn memories_result(z: StepKernelSizes) -> Ty {
    Ty {
        element: Element::U32,
        shape: seq![z.units as u64, z.value_heads as u64, z.value as u64, z.key as u64],
    }
}

// ---------------------------------------------------------------- Its types
/// The shapes that such a kernel takes, one by one.
pub(crate) proof fn lemma_step_shapes(call: PinnedCall, z: StepKernelSizes)
    requires
        is_recurrent(call, z),
    ensures
        call.inputs@.len() == 12,
        ({
            let s = |i: int| call.inputs@[i].spec();
            &&& s(0).element is Bf16 && s(0).shape.len() == 2 && s(0).shape[0] == z.rows && s(
                0,
            ).shape[1] == z.channels()
            &&& s(1).element is Bf16 && s(1).shape.len() == 2 && s(1).shape[0] == z.rows && s(
                1,
            ).shape[1] == z.value_heads
            &&& s(2).element is Bf16 && s(2).shape.len() == 2 && s(2).shape[0] == z.rows && s(
                2,
            ).shape[1] == z.value_heads
            &&& s(3).element is U16 && s(3).shape.len() == 3 && s(3).shape[0] == z.requests && s(
                3,
            ).shape[1] == z.taps && s(3).shape[2] == z.channels()
            &&& s(4).element is U32 && s(4).shape.len() == 4 && s(4).shape[0] == z.units && s(
                4,
            ).shape[1] == z.value_heads && s(4).shape[2] == z.value && s(4).shape[3] == z.key
            &&& s(5).element is Bf16 && s(5).shape.len() == 2 && s(5).shape[0] == z.channels() && s(
                5,
            ).shape[1] == z.taps + 1
            &&& s(5) == weight_taken(z)
            &&& s(6).element is Bf16 && s(6).shape.len() == 1 && s(6).shape[0] == z.value_heads
            &&& s(7).element is Bf16 && s(7).shape.len() == 1 && s(7).shape[0] == z.value_heads
        }),
{
    reveal(is_recurrent);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let elements = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().element);
    assert(shapes.len() == 12 && elements.len() == 12);
    assert forall|i: int, d: int|
        0 <= i < 12 && 0 <= d < call.inputs@[i].spec().shape.len() implies #[trigger] shapes[i][d]
        == call.inputs@[i].spec().shape[d] as int by {}
    assert forall|i: int| 0 <= i < 12 implies (#[trigger] shapes[i]).len()
        == call.inputs@[i].spec().shape.len() && elements[i] == call.inputs@[i].spec().element by {}
    assert(shapes[0][0] == z.rows && shapes[0][1] == z.channels());
    assert(shapes[1][0] == z.rows && shapes[1][1] == z.value_heads);
    assert(shapes[2][0] == z.rows && shapes[2][1] == z.value_heads);
    assert(shapes[3][0] == z.requests && shapes[3][1] == z.taps && shapes[3][2] == z.channels());
    assert(shapes[4][0] == z.units && shapes[4][1] == z.value_heads && shapes[4][2] == z.value
        && shapes[4][3] == z.key);
    assert(shapes[5][0] == z.channels() && shapes[5][1] == z.taps + 1);
    assert(call.inputs@[5].spec().shape =~= weight_taken(z).shape);
    assert(shapes[6][0] == z.value_heads && shapes[7][0] == z.value_heads);
}

/// A kernel with these types, this role, a listed digest and this constant is one of these sizes.
pub(crate) proof fn lemma_is_recurrent(call: PinnedCall, z: StepKernelSizes)
    requires
        call.role is RecurrentStep && is_believed(call.sha256@),
        0 < z.key_heads && 0 < z.value_heads && z.value_heads % z.key_heads == 0,
        0 < z.key && 0 < z.value && 0 < z.taps && 0 < z.epsilon.0 && 0 < z.epsilon.1,
        call.inputs@.len() == 12 && call.constants@.len() == 1,
        ({
            let s = |i: int| call.inputs@[i].spec();
            &&& s(0).element is Bf16 && s(0).shape.len() == 2 && s(0).shape[0] == z.rows && s(
                0,
            ).shape[1] == z.channels()
            &&& s(1).element is Bf16 && s(1).shape.len() == 2 && s(1).shape[0] == z.rows && s(
                1,
            ).shape[1] == z.value_heads
            &&& s(2) == s(1)
            &&& s(3).element is U16 && s(3).shape.len() == 3 && s(3).shape[0] == z.requests && s(
                3,
            ).shape[1] == z.taps && s(3).shape[2] == z.channels()
            &&& s(4).element is U32 && s(4).shape.len() == 4 && s(4).shape[0] == z.units && s(
                4,
            ).shape[1] == z.value_heads && s(4).shape[2] == z.value && s(4).shape[3] == z.key
            &&& s(5).element is Bf16 && s(5).shape.len() == 2 && s(5).shape[0] == z.channels() && s(
                5,
            ).shape[1] == z.taps + 1
            &&& s(6).element is Bf16 && s(6).shape.len() == 1 && s(6).shape[0] == z.value_heads
            &&& s(7) == s(6)
            &&& s(8).element is I32 && s(8).shape.len() == 1 && s(8).shape[0] == z.requests
            &&& s(9) == s(8) && s(10) == s(8)
            &&& s(11).element is I32 && s(11).shape.len() == 1 && s(11).shape[0] == z.requests + 1
        }),
        call.constants@[0].0@ == "epsilon"@ && call.constants@[0].1 == BELIEVED_EPSILON.0
            && call.constants@[0].2 == BELIEVED_EPSILON.1,
        z.epsilon == (BELIEVED_EPSILON.0 as int, BELIEVED_EPSILON.1 as int),
    ensures
        is_recurrent(call, z),
{
    reveal(is_recurrent);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let elements = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().element);
    assert(shapes[0] =~= seq![z.rows, z.channels()]);
    assert(shapes[1] =~= seq![z.rows, z.value_heads]);
    assert(shapes[2] =~= seq![z.rows, z.value_heads]);
    assert(shapes[3] =~= seq![z.requests, z.taps, z.channels()]);
    assert(shapes[4] =~= seq![z.units, z.value_heads, z.value, z.key]);
    assert(shapes[5] =~= seq![z.channels(), z.taps + 1]);
    assert(shapes[6] =~= seq![z.value_heads] && shapes[7] =~= seq![z.value_heads]);
    assert(shapes[8] =~= seq![z.requests] && shapes[9] =~= seq![z.requests]);
    assert(shapes[10] =~= seq![z.requests] && shapes[11] =~= seq![z.requests + 1]);
    assert(shapes =~= seq![
        seq![z.rows, z.channels()],
        seq![z.rows, z.value_heads],
        seq![z.rows, z.value_heads],
        seq![z.requests, z.taps, z.channels()],
        seq![z.units, z.value_heads, z.value, z.key],
        seq![z.channels(), z.taps + 1],
        seq![z.value_heads],
        seq![z.value_heads],
        seq![z.requests],
        seq![z.requests],
        seq![z.requests],
        seq![z.requests + 1],
    ]);
    assert(elements =~= seq![
        Element::Bf16,
        Element::Bf16,
        Element::Bf16,
        Element::U16,
        Element::U32,
        Element::Bf16,
        Element::Bf16,
        Element::Bf16,
        Element::I32,
        Element::I32,
        Element::I32,
        Element::I32,
    ]);
}

/// The operands are of the kernel's types, so the words speak of the call.
pub(crate) proof fn lemma_step_typed(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    w: RunStart,
    chip: int,
)
    requires
        steps_by(call, z, a, out),
    ensures
        is_recurrent(call, z) && the_step(z, a, w, chip).typed(call),
{
    reveal(steps_by);
    reveal(RecurrentCall::typed);
    lemma_step_shapes(call, z);
    let (x, xs) = (the_step(z, a, w, chip), step_handed(z, a));
    assert forall|i: int| 0 <= i < x.xs.len() implies (#[trigger] x.xs[i]).ty
        == call.inputs@[i].spec() by {
        assert(x.xs[i] == xs[i](w));
        reveal(typed_as);
        if i == 5 {
            assert(xs[5](w).ty == call.inputs@[5].spec());
        } else {
            assert(typed_as(xs[i], call.inputs@[i].spec()));
        }
    }
}

// ---------------------------------------------------------------- What the words read
/// **The numbers that the words read are those that the text handed over**: of row `t` its own row
/// of each array, and of the weights all.
pub(crate) proof fn lemma_numbers_handed(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip, t): (RunStart, int, int),
)
    requires
        steps_by(call, z, a, out),
    ensures
        ({
            let x = the_step(z, a, w, chip);
            &&& x.row(t) == row_of((a.rows)(w), chip, t)
            &&& x.gate(1, t) == row_of((a.write)(w), chip, t)
            &&& x.gate(2, t) == row_of((a.forget)(w), chip, t)
        }),
{
    lemma_step_typed(call, z, a, out, w, chip);
    lemma_step_shapes(call, z);
    reveal(RecurrentCall::typed);
    reveal(row_of);
    let (x, xs) = (the_step(z, a, w, chip), step_handed(z, a));
    assert(x.xs[0] == (a.rows)(w) && x.xs[1] == (a.write)(w) && x.xs[2] == (a.forget)(w));
    assert(x.row(t) =~= row_of((a.rows)(w), chip, t));
    assert(x.gate(1, t) =~= row_of((a.write)(w), chip, t));
    assert(x.gate(2, t) =~= row_of((a.forget)(w), chip, t));
}

/// The place of the one index of a list.
proof fn lemma_one(length: u64, h: int)
    requires
        0 <= h < length,
    ensures
        unflat(seq![length], h) == seq![h] && volume(seq![length]) == length,
{
    reveal_with_fuel(unflat, 2);
    reveal_with_fuel(volume, 2);
    assert(seq![length].drop_last() =~= Seq::<u64>::empty());
    vstd::arithmetic::div_mod::lemma_small_mod(h as nat, length as nat);
    assert(unflat(seq![length], h) =~= seq![h]);
}

/// The rate and the bias, one number a value head.
pub(crate) proof fn lemma_heads_handed(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
)
    requires
        steps_by(call, z, a, out),
    ensures
        ({
            let x = the_step(z, a, w, chip);
            &&& x.of_heads(6) == flat_of((a.rate)(w), chip)
            &&& x.of_heads(7) == flat_of((a.bias)(w), chip)
        }),
{
    lemma_step_typed(call, z, a, out, w, chip);
    lemma_step_shapes(call, z);
    reveal(RecurrentCall::typed);
    reveal(flat_of);
    let x = the_step(z, a, w, chip);
    let length = call.inputs@[6].spec().shape[0];
    assert(x.xs[6] == (a.rate)(w) && x.xs[7] == (a.bias)(w));
    assert(x.xs[6].ty.shape =~= seq![length] && x.xs[7].ty.shape =~= seq![length]);
    assert forall|h: int| 0 <= h < length implies #[trigger] unflat(seq![length], h) == seq![h] by {
        lemma_one(length, h);
    }
    assert(0 < z.value_heads) by {
        reveal(is_recurrent);
    }
    lemma_one(length, 0);
    assert(x.of_heads(6) =~= flat_of((a.rate)(w), chip));
    assert(x.of_heads(7) =~= flat_of((a.bias)(w), chip));
}

/// Number `n` of the weight is number `n` of the text's array, in whatever shape that has it.
proof fn lemma_weight_at(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip, n): (RunStart, int, int),
)
    requires
        w.exact,
        steps_by(call, z, a, out),
        0 <= n < z.channels() * (z.taps + 1),
    ensures
        ({
            let some = z.taps + 1;
            &&& the_step(z, a, w, chip).element(5, seq![n / some, n % some]) == ((a.weight)(w).at)(
                chip,
                unflat(a.weight_ty.shape, n),
            )
            &&& volume(a.weight_ty.shape) == z.channels() * some
            &&& 0 <= n / some < z.channels() && 0 <= n % some < some
        }),
{
    reveal(steps_by);
    lemma_step_shapes(call, z);
    let to = call.inputs@[5].spec();
    let (channels, some) = (to.shape[0], to.shape[1]);
    let i = seq![n / some as int, n % some as int];
    lemma_split_row(channels, some, n);
    lemma_two(channels, some, i[0], i[1]);
    assert(to.shape =~= seq![channels, some]);
    let x = the_step(z, a, w, chip);
    assert(x.xs[5] == weight_handed(z, a)(w));
    if a.weight_ty.shape != to.shape {
        assert((a.weight)(w).ty == a.weight_ty) by {
            reveal(typed_as);
        }
        assert(x.element(5, i) == ((a.weight)(w).at)(chip, unflat(a.weight_ty.shape, n)));
    }
}

/// The convolution's weight.
pub(crate) proof fn lemma_weight_handed(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
)
    requires
        w.exact,
        steps_by(call, z, a, out),
    ensures
        the_step(z, a, w, chip).weight() == flat_of((a.weight)(w), chip),
{
    let x = the_step(z, a, w, chip);
    assert((a.weight)(w).ty == a.weight_ty && volume(a.weight_ty.shape) == z.channels() * (z.taps
        + 1)) by {
        reveal(steps_by);
        reveal(typed_as);
        lemma_step_shapes(call, z);
        let to = call.inputs@[5].spec();
        assert(to.shape =~= seq![to.shape[0], to.shape[1]]);
        crate::proofs::norm::lemma_sizes(to.shape[0], to.shape[1]);
    }
    let (own, given) = (x.weight(), flat_of((a.weight)(w), chip));
    assert(0 <= z.channels() * (z.taps + 1)) by {
        reveal(steps_by);
        lemma_step_shapes(call, z);
        vstd::arithmetic::mul::lemma_mul_nonnegative(z.channels(), z.taps + 1);
    }
    assert(own.len() == z.channels() * (z.taps + 1) && given.len() == own.len()) by {
        reveal(flat_of);
    }
    assert forall|n: int| 0 <= n < own.len() implies own[n] == given[n] by {
        let some = z.taps + 1;
        lemma_weight_at(call, z, a, out, (w, chip, n));
        assert(own[n] == real_of(x.at2(5, n / some, n % some)));
        assert(given[n] == real_of(((a.weight)(w).at)(chip, unflat(a.weight_ty.shape, n)))) by {
            reveal(flat_of);
        }
    }
    assert(own =~= given);
}

/// **The weights are numbers where the text's arrays are**: of the convolution's weight each
/// number, and each head's rate and bias.
pub(crate) proof fn lemma_weight_numbers(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
)
    requires
        w.exact,
        steps_by(call, z, a, out) && is_flat((a.weight)(w), chip),
    ensures
        forall|c: int, k: int|
            0 <= c < z.channels() && 0 <= k <= z.taps ==> (#[trigger] the_step(z, a, w, chip).at2(
                5,
                c,
                k,
            )) is Real,
{
    let x = the_step(z, a, w, chip);
    assert(is_recurrent(call, z)) by {
        reveal(steps_by);
    }
    lemma_step_shapes(call, z);
    assert forall|c: int, k: int| 0 <= c < z.channels() && 0 <= k <= z.taps implies (
    #[trigger] x.at2(5, c, k)) is Real by {
        let to = call.inputs@[5].spec().shape;
        let n = c * (z.taps + 1) + k;
        lemma_two(to[0], to[1], c, k);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(n, z.taps + 1, c, k);
        lemma_weight_at(call, z, a, out, (w, chip, n));
        assert((a.weight)(w).ty == a.weight_ty && a.weight_ty.element is Bf16) by {
            reveal(steps_by);
            reveal(typed_as);
        }
        reveal(is_flat);
    }
}

/// The same of the rate and the bias.
pub(crate) proof fn lemma_head_numbers(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
)
    requires
        steps_by(call, z, a, out),
        is_flat((a.rate)(w), chip) && is_flat((a.bias)(w), chip),
    ensures
        forall|operand: int, h: int|
            6 <= operand < 8 && 0 <= h < z.value_heads ==> (#[trigger] the_step(z, a, w, chip).at1(
                operand,
                h,
            )) is Real,
{
    let x = the_step(z, a, w, chip);
    lemma_step_typed(call, z, a, out, w, chip);
    lemma_step_shapes(call, z);
    assert(x.xs[6] == (a.rate)(w) && x.xs[7] == (a.bias)(w));
    reveal(RecurrentCall::typed);
    assert(x.xs[6].ty == call.inputs@[6].spec() && x.xs[7].ty == call.inputs@[7].spec());
    assert forall|operand: int, h: int| 6 <= operand < 8 && 0 <= h < z.value_heads implies (
    #[trigger] x.at1(operand, h)) is Real by {
        let length = x.xs[operand].ty.shape[0];
        assert(x.xs[operand].ty.shape =~= seq![length]);
        lemma_one(length, h);
        reveal(is_flat);
    }
}

/// Together they are what the words ask of the weights.
proof fn lemma_weights_known(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
)
    requires
        w.exact,
        steps_by(call, z, a, out) && is_flat((a.weight)(w), chip),
        is_flat((a.rate)(w), chip) && is_flat((a.bias)(w), chip),
    ensures
        the_step(z, a, w, chip).weights_known(),
{
    lemma_weight_numbers(call, z, a, out, (w, chip));
    lemma_head_numbers(call, z, a, out, (w, chip));
    reveal(RecurrentCall::weights_known);
}

/// **A request is whole where the rows and arrays that the text handed over are known**: each of
/// its rows, the weights, and its state from before, if it has one.
pub(crate) proof fn lemma_request_known(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip, r): (RunStart, int, int),
)
    requires
        w.exact,
        steps_by(call, z, a, out),
        is_flat((a.weight)(w), chip) && is_flat((a.rate)(w), chip) && is_flat((a.bias)(w), chip),
        ({
            let x = the_step(z, a, w, chip);
            &&& forall|t: int| #[trigger]
                x.is_row_of(t, r) ==> is_row((a.rows)(w), chip, t) && is_row((a.write)(w), chip, t)
                    && is_row((a.forget)(w), chip, t)
            &&& x.has(r) ==> forall|n: int|
                0 <= n < x.kept_numbers() ==> (#[trigger] x.kept(w, r, n)) is Real
            &&& x.has(r) ==> forall|n: int|
                0 <= n < x.memory_numbers() ==> (#[trigger] x.memory(w, r, n)) is Real
        }),
    ensures
        the_step(z, a, w, chip).request_whole(w, r),
{
    let x = the_step(z, a, w, chip);
    lemma_step_typed(call, z, a, out, w, chip);
    lemma_step_shapes(call, z);
    assert(x.xs[0] == (a.rows)(w) && x.xs[1] == (a.write)(w) && x.xs[2] == (a.forget)(w));
    assert(x.xs[6] == (a.rate)(w) && x.xs[7] == (a.bias)(w));
    reveal(RecurrentCall::typed);
    assert(x.xs[0].ty == call.inputs@[0].spec() && x.xs[1].ty == call.inputs@[1].spec()
        && x.xs[2].ty == call.inputs@[2].spec());
    assert(x.xs[6].ty == call.inputs@[6].spec() && x.xs[7].ty == call.inputs@[7].spec());
    lemma_weights_known(call, z, a, out, (w, chip));
    reveal(is_row);
    assert forall|t: int, n: int| x.is_row_of(t, r) && 0 <= n < z.channels() implies (
    #[trigger] x.at2(0, t, n)) is Real by {
        assert(is_known(Element::Bf16, cell((a.rows)(w), chip, t, n)));
    }
    assert forall|operand: int, t: int, h: int|
        1 <= operand < 3 && x.is_row_of(t, r) && 0 <= h < z.value_heads implies (#[trigger] x.at2(
        operand,
        t,
        h,
    )) is Real by {
        if operand == 1 {
            assert(is_known(Element::Bf16, cell((a.write)(w), chip, t, h)));
        } else {
            assert(is_known(Element::Bf16, cell((a.forget)(w), chip, t, h)));
        }
    }
    reveal(RecurrentCall::request_whole);
}

// ---------------------------------------------------------------- What comes back
/// An element of what comes back is what the kernel gives there, as far as the run's reading speaks
/// of its type.
proof fn lemma_given(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
)
    requires
        steps_by(call, z, a, out),
    ensures
        ({
            let (x, k) = (the_step(z, a, w, chip), call.kernel());
            &&& forall|i: HloIndex| #[trigger] ((out.kept)(w).at)(chip, i) == x.given(w, k, 0, i)
            &&& forall|i: HloIndex| #[trigger]
                ((out.memories)(w).at)(chip, i) == x.given(w, k, 1, i)
            &&& w.exact ==> forall|i: HloIndex| #[trigger]
                ((out.read)(w).at)(chip, i) == x.given(w, k, 2, i)
        }),
{
    reveal(steps_by);
}

/// **A row that comes back is what the words say that it reads**: the read of the request's memory
/// as it is behind that row.
pub(crate) proof fn lemma_row_read(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
    (live, served): (int, int),
    (t, r): (int, int),
)
    requires
        w.exact && 0 <= chip < w.chips,
        steps_by(call, z, a, out) && kernel_reads_the_memories(w, call),
        ({
            let x = the_step(z, a, w, chip);
            x.tables_right(live, served) && x.is_row_of(t, r) && x.request_whole(w, r)
        }),
    ensures
        is_row((out.read)(w), chip, t),
        row_of((out.read)(w), chip, t) == the_step(z, a, w, chip).read(
            w,
            r,
            (t - the_step(z, a, w, chip).start(r)) as nat,
        ),
{
    let x = the_step(z, a, w, chip);
    let n = (t - x.start(r)) as nat;
    lemma_step_typed(call, z, a, out, w, chip);
    lemma_given(call, z, a, out, (w, chip));
    assert(may_step(x, w, call, live, served));
    assert(x.runs(r) && n < x.own(r));
    crate::proofs::recurrent_rows::lemma_every_value_is_defined(x, w, call, (live, served), (r, n));
    let want = x.read(w, r, n);
    assert forall|e: int| 0 <= e < want.len() implies #[trigger] cell((out.read)(w), chip, t, e)
        == HloNum::Real(want[e]) by {
        reveal(kernel_reads_the_memories);
        assert(x.read_now(w, call.kernel(), t, e) == HloNum::Real(want[e]));
    }
    assert((out.read)(w).ty == step_result(z, 2)) by {
        reveal(steps_by);
    }
    lemma_step_shapes(call, z);
    assert(0 < z.key_heads && 0 < z.key && 0 < z.value_heads && 0 < z.value) by {
        reveal(is_recurrent);
    }
    lemma_reads_counted(z);
    crate::proofs::elements::lemma_row_is((out.read)(w), chip, t, want);
}

/// What a row reads is shorter than the row, so its length is counted in 64 bits where that is.
proof fn lemma_reads_counted(z: StepKernelSizes)
    ensures
        0 < z.key_heads && 0 < z.key && 0 < z.value_heads && 0 < z.value && z.channels() <= u64::MAX
            ==> 0 <= z.value_heads * z.value <= u64::MAX,
{
    if 0 < z.key_heads && 0 < z.key && 0 < z.value_heads && 0 < z.value {
        vstd::arithmetic::mul::lemma_mul_strictly_positive(z.key_heads, z.key);
        vstd::arithmetic::mul::lemma_mul_strictly_positive(z.value_heads, z.value);
    }
}

/// **The memory that a request leaves**: over the exact reals, its unit of the store that comes
/// back holds its memory behind its last row.
pub(crate) proof fn lemma_memory_left(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
    (live, served): (int, int),
    (r, n): (int, int),
)
    requires
        w.exact && 0 <= chip < w.chips,
        steps_by(call, z, a, out) && kernel_leaves_the_memories(w, call),
        ({
            let x = the_step(z, a, w, chip);
            &&& x.tables_right(live, served) && x.runs(r) && x.request_whole(w, r)
            &&& 0 <= n < x.memory_numbers()
        }),
    ensures
        ({
            let x = the_step(z, a, w, chip);
            ((out.memories)(w).at)(chip, x.place(x.to(r), n)) == HloNum::Held(
                Element::F32,
                x.memory_after(w, r, x.own(r) as nat)[0][n],
            )
        }),
{
    let x = the_step(z, a, w, chip);
    lemma_step_typed(call, z, a, out, w, chip);
    lemma_given(call, z, a, out, (w, chip));
    assert(may_step(x, w, call, live, served));
    reveal(kernel_leaves_the_memories);
    assert(x.given(w, call.kernel(), 1, x.place(x.to(r), n)) == HloNum::Held(
        Element::F32,
        x.memory_after(w, r, x.own(r) as nat)[0][n],
    ));
}

/// **Every other memory is as it was**, to the bit and in both readings.
pub(crate) proof fn lemma_other_memories_stay(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
    (live, served): (int, int),
    i: HloIndex,
)
    requires
        0 <= chip < w.chips,
        steps_by(call, z, a, out) && kernel_keeps_the_other_memories(w, call),
        the_step(z, a, w, chip).tables_right(live, served),
        inside(call.inputs@[4].spec().shape, i),
        forall|r: int| #[trigger]
            the_step(z, a, w, chip).runs(r) ==> the_step(z, a, w, chip).to(r) != i[0],
    ensures
        ((out.memories)(w).at)(chip, i) == ((a.memories)(w).at)(chip, i),
{
    let x = the_step(z, a, w, chip);
    lemma_step_typed(call, z, a, out, w, chip);
    lemma_step_shapes(call, z);
    lemma_given(call, z, a, out, (w, chip));
    assert(may_step(x, w, call, live, served));
    assert(x.xs[4] == (a.memories)(w));
    assert(x.xs[4].ty == call.inputs@[4].spec()) by {
        reveal(RecurrentCall::typed);
    }
    reveal(kernel_keeps_the_other_memories);
    assert(x.given(w, call.kernel(), 1, i) == x.element(4, i));
}

/// **The inputs that a request keeps**: input `p`, the oldest first, is the one that stands `own`
/// places further among those that it had and its rows; an old one the same integer, where it had
/// no state 0, and one of a row the bits of that row's number.
pub(crate) proof fn lemma_inputs_kept(
    call: PinnedCall,
    z: StepKernelSizes,
    a: StepArrays,
    out: StepResults,
    (w, chip): (RunStart, int),
    (live, served): (int, int),
    (r, p, c): (int, int, int),
)
    requires
        0 <= chip < w.chips,
        steps_by(call, z, a, out) && kernel_moves_the_inputs(w, call),
        the_step(z, a, w, chip).tables_right(live, served),
        the_step(z, a, w, chip).runs(r),
        0 <= p < z.taps && 0 <= c < z.channels(),
    ensures
        ({
            let x = the_step(z, a, w, chip);
            let (new, at) = (((out.kept)(w).at)(chip, seq![r, p, c]), p + x.own(r));
            if at >= z.taps {
                cell((a.rows)(w), chip, x.start(r) + at - z.taps, c) matches HloNum::Real(n) ==> new
                    == HloNum::Held(Element::Bf16, n)
            } else if x.has(r) {
                new == ((a.kept)(w).at)(chip, seq![r, at, c])
            } else {
                w.exact && cell((a.rows)(w), chip, x.start(r), c) is Real ==> new == HloNum::Held(
                    Element::Bf16,
                    0real,
                )
            }
        }),
{
    let x = the_step(z, a, w, chip);
    lemma_step_typed(call, z, a, out, w, chip);
    lemma_given(call, z, a, out, (w, chip));
    assert(may_step(x, w, call, live, served));
    assert(x.xs[0] == (a.rows)(w) && x.xs[3] == (a.kept)(w));
    reveal(kernel_moves_the_inputs);
    let new = x.kept_now(w, call.kernel(), r, p, c);
    assert(((out.kept)(w).at)(chip, seq![r, p, c]) == new);
}

} // verus!
