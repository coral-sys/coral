//! **A kernel function that does a recurrent layer's step** (`known_step`). What is believed of
//! such a kernel ([`crate::proofs::recurrent_call`]) can therefore be kept: all four parts by one
//! function, in both readings, for every call that the words let in and any operands
//! (`lemma_a_kernel_does_the_step`). Without that, a condition on kernels might be one that nothing
//! meets, and a promise under it would say nothing.
//!
//! - **The store of memories** comes back to the bit, but for each unit that a request with rows
//!   leaves its state in: there stand the bits of its memory behind its last row.
//! - **The kept inputs** are the old ones moved on, then the bits of the rows' own numbers.
//! - **What a row reads** is the operator's value.
//! - **Where a number would hang on an operand that is not known, it says nothing**: a function
//!   that named one there would be false of the chips.
//! - **Given nothing but bits it leaves bits** (`lemma_known_step_fits`).
//!
//! **No call is left out.** Of a call that `is_recurrent` lets in, all four parts are asked. None
//! is let in today, since no kernel is listed: the check refuses each unit that calls one, so
//! nothing here is shown of any program. Of a call of another role nothing is asked. Nor is
//! anything asked of a step that serves nobody: `tables_right` wants a row and a request, so of
//! such a step not even the other memories are said to come back.
//!
//! It knows the kernel by its operands alone, as every kernel does: the sizes are those of their
//! types, and epsilon is the one that is listed for the believed texts.
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::BELIEVED_EPSILON, PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloElements, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::some_run,
    fitting::{fits, fits_type, left_as, types_of},
    recurrent_call::*,
    recurrent_nodes::*,
    rows::real_of,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_multiples_vanish, lemma_fundamental_div_mod},
    mul::{lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_strictly_positive},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What it computes
/// The sizes that the types of the operands give, with the epsilon that is listed.
#[verifier::opaque]
pub open spec fn step_sizes(xs: Seq<HloValue>) -> StepKernelSizes {
    let of = |operand: int, d: int| xs[operand].ty.shape[d] as int;
    StepKernelSizes {
        rows: of(0, 0),
        requests: of(3, 0),
        units: of(4, 0),
        key_heads: (of(0, 1) - of(4, 1) * of(4, 2)) / (2 * of(4, 3)),
        value_heads: of(4, 1),
        key: of(4, 3),
        value: of(4, 2),
        taps: of(3, 1),
        epsilon: (BELIEVED_EPSILON.0 as int, BELIEVED_EPSILON.1 as int),
    }
}

/// The call that these operands are on chip `chip`.
// verus-lint: allow(no-new-open-spec): the words of the example, which each proof about it unfolds
pub open spec fn step_given(xs: Seq<HloValue>, chip: int) -> RecurrentCall {
    RecurrentCall { z: step_sizes(xs), xs, chip }
}

/// The tables are as a contract asks them, for some numbers of rows and requests, and a row has
/// channels: with none of them every request would be known, for want of a number to ask.
#[verifier::opaque]
pub open spec fn has_tables(x: RecurrentCall) -> bool {
    0 < x.z.channels() && exists|live: int, served: int| #[trigger] x.tables_right(live, served)
}

/// Element `[r, p, c]` of the kept inputs that come back.
#[verifier::opaque]
pub open spec fn known_inputs(x: RecurrentCall, i: HloIndex) -> HloNum {
    let (r, c) = (i[0], i[2]);
    let at = i[1] + x.own(r);
    if !has_tables(x) || !x.runs(r) {
        HloNum::Unknown
    } else if at >= x.z.taps {
        match x.at2(0, x.start(r) + at - x.z.taps, c) {
            HloNum::Real(n) => HloNum::Held(Element::Bf16, n),
            _ => HloNum::Unknown,
        }
    } else if x.has(r) {
        x.element(3, seq![r, at, c])
    } else if x.at2(0, x.start(r), c) is Real {
        HloNum::Held(Element::Bf16, 0real)
    } else {
        HloNum::Unknown
    }
}

/// Which number of its memory a place of a unit is.
// verus-lint: allow(no-new-open-spec): the words of the example, which each proof about it unfolds
pub open spec fn number_at(z: StepKernelSizes, i: HloIndex) -> int {
    z.matrix() * i[1] + (z.key * i[2] + i[3])
}

/// The last of the first `n` requests that has rows and leaves its state in unit `u`; 0 if none
/// does. No two of them do (`lemma_one_request_a_unit`).
// verus-lint: allow(no-new-open-spec): the words of the example, which each proof about it unfolds
pub open spec fn request_to(x: RecurrentCall, u: int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else if x.runs(n - 1) && x.to(n - 1) == u {
        n - 1
    } else {
        request_to(x, u, n - 1)
    }
}

/// Element `i` of the store of memories that comes back.
#[verifier::opaque]
pub open spec fn known_memories(x: RecurrentCall, w: RunStart, i: HloIndex) -> HloNum {
    let r = request_to(x, i[0], x.z.requests);
    if !has_tables(x) {
        HloNum::Unknown
    } else if x.runs(r) && x.to(r) == i[0] {
        if x.request_whole(w, r) {
            HloNum::Held(Element::F32, x.memory_after(w, r, x.own(r) as nat)[0][number_at(x.z, i)])
        } else {
            HloNum::Unknown
        }
    } else {
        x.element(4, i)
    }
}

/// Element `[t, e]` of what the rows read.
#[verifier::opaque]
pub open spec fn known_reads(x: RecurrentCall, w: RunStart, i: HloIndex) -> HloNum {
    let r = request_of(x, i[0]);
    if has_tables(x) && x.is_row_of(i[0], r) && x.request_whole(w, r) {
        HloNum::Real(x.read(w, r, (i[0] - x.start(r)) as nat)[i[1]])
    } else {
        HloNum::Unknown
    }
}

/// **What the kernel computes**: its result `n` for these operands, by a reading of bits as
/// numbers.
#[verifier::opaque]
pub open spec fn known_step(
    decode: spec_fn(Element, int) -> HloNum,
    xs: Seq<HloValue>,
    n: int,
) -> HloElements {
    |chip: int, i: HloIndex|
        {
            let x = step_given(xs, chip);
            if n == 0 {
                known_inputs(x, i)
            } else if n == 1 {
                known_memories(x, some_run(decode), i)
            } else if n == 2 {
                known_reads(x, some_run(decode), i)
            } else {
                HloNum::Unknown
            }
        }
}

/// The run's kernel `k` computes that, wherever it is given the twelve operands of such a step.
#[verifier::opaque]
pub open spec fn computes_the_step(w: RunStart, k: PinnedKernel) -> bool {
    forall|xs: Seq<HloValue>, n: int|
        xs.len() == 12 ==> #[trigger] (w.kernels)(k, xs, n) == known_step(w.decode, xs, n)
}

// ---------------------------------------------------------------- The sizes
/// The number of query heads follows from the number of channels.
proof fn lemma_key_heads(z: StepKernelSizes)
    requires
        0 < z.key,
    ensures
        (z.channels() - z.value_heads * z.value) / (2 * z.key) == z.key_heads,
{
    lemma_mul_is_associative(2, z.key, z.key_heads);
    lemma_mul_is_commutative(z.key, z.key_heads);
    assert(z.channels() - z.value_heads * z.value == (2 * z.key) * z.key_heads);
    lemma_div_multiples_vanish(z.key_heads, 2 * z.key);
}

/// **What the function takes the operands for is the call.**
proof fn lemma_the_call(call: PinnedCall, x: RecurrentCall)
    requires
        is_recurrent(call, x.z) && x.typed(call),
    ensures
        x == step_given(x.xs, x.chip),
        x.xs.len() == 12 && 0 < x.z.key && 0 < x.z.matrix() && 0 < x.z.channels(),
{
    let z = x.z;
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    reveal(is_recurrent);
    reveal(RecurrentCall::typed);
    reveal(step_sizes);
    assert(shapes.len() == 12);
    let (rows, kept, memories) = (x.xs[0].ty.shape, x.xs[3].ty.shape, x.xs[4].ty.shape);
    assert(shapes[0] == of(rows) && shapes[3] == of(kept) && shapes[4] == of(memories));
    assert(of(rows).len() == 2 && of(kept).len() == 3 && of(memories).len() == 4);
    assert(of(rows)[0] == rows[0] as int && of(rows)[1] == rows[1] as int);
    assert(of(kept)[0] == kept[0] as int && of(kept)[1] == kept[1] as int);
    assert(of(memories)[0] == memories[0] as int && of(memories)[1] == memories[1] as int && of(
        memories,
    )[2] == memories[2] as int && of(memories)[3] == memories[3] as int);
    lemma_key_heads(z);
    lemma_mul_strictly_positive(z.value, z.key);
    lemma_mul_strictly_positive(z.key_heads, z.key);
    lemma_mul_strictly_positive(z.value_heads, z.value);
    assert(step_sizes(x.xs) == z);
}

/// The place of number `n` of a memory names that number.
proof fn lemma_number_at(x: RecurrentCall, u: int, n: int)
    requires
        0 < x.z.key && 0 < x.z.matrix(),
    ensures
        number_at(x.z, x.place(u, n)) == n,
        x.place(u, n)[0] == u,
{
    let m = x.z.matrix();
    let i = x.place(u, n);
    lemma_fundamental_div_mod(n, m);
    lemma_fundamental_div_mod(n % m, x.z.key);
    assert(i[1] == n / m && i[2] == n % m / x.z.key && i[3] == n % m % x.z.key);
}

// ---------------------------------------------------------------- What a run is asked for
/// A request that is known by one run is known by another that reads bits as it does.
pub(crate) proof fn lemma_whole_by_reading(x: RecurrentCall, w: RunStart, v: RunStart, r: int)
    requires
        w.decode == v.decode,
        x.request_whole(w, r),
    ensures
        x.request_whole(v, r),
{
    reveal(RecurrentCall::request_whole);
    assert forall|n: int| #[trigger] x.kept(v, r, n) == x.kept(w, r, n) by {}
    assert forall|n: int| #[trigger] x.memory(v, r, n) == x.memory(w, r, n) by {}
}

/// Its kept inputs are the same, and what the convolution makes of its rows.
pub(crate) proof fn lemma_inputs_by_reading(
    x: RecurrentCall,
    w: RunStart,
    v: RunStart,
    r: int,
    n: nat,
)
    requires
        w.decode == v.decode,
    ensures
        x.inputs_after(v, r, n) == x.inputs_after(w, r, n),
        x.mixed(v, r, n) == x.mixed(w, r, n),
    decreases n,
{
    if n > 0 {
        lemma_inputs_by_reading(x, w, v, r, (n - 1) as nat);
    } else {
        let len = x.kept_numbers() as nat;
        assert forall|i: int| #[trigger] x.kept(v, r, i) == x.kept(w, r, i) by {}
        assert(Seq::new(len, |i: int| real_of(x.kept(v, r, i))) =~= Seq::new(
            len,
            |i: int| real_of(x.kept(w, r, i)),
        ));
    }
}

/// And so are its memory and what its rows read of it.
pub(crate) proof fn lemma_memory_by_reading(
    x: RecurrentCall,
    w: RunStart,
    v: RunStart,
    r: int,
    n: nat,
)
    requires
        w.decode == v.decode,
    ensures
        x.memory_after(v, r, n) == x.memory_after(w, r, n),
    decreases n,
{
    reveal(RecurrentCall::memory_after);
    if n > 0 {
        lemma_memory_by_reading(x, w, v, r, (n - 1) as nat);
        lemma_inputs_by_reading(x, w, v, r, (n - 1) as nat);
    } else {
        let len = x.memory_numbers() as nat;
        assert forall|i: int| #[trigger] x.memory(v, r, i) == x.memory(w, r, i) by {}
        assert(Seq::new(len, |i: int| real_of(x.memory(v, r, i))) =~= Seq::new(
            len,
            |i: int| real_of(x.memory(w, r, i)),
        ));
    }
}

// ---------------------------------------------------------------- One unit, one request
/// A request with rows is one of the served ones.
proof fn lemma_who_runs_is_served(x: RecurrentCall, live: int, served: int, r: int)
    requires
        x.rows_by_request(live, served),
        x.runs(r),
    ensures
        r < served,
{
    if served <= r {
        assert(0 < served <= x.z.requests && x.start(served) == live && x.start(x.z.requests)
            == live) by {
            reveal(RecurrentCall::rows_by_request);
        }
        lemma_starts_go_up(x, live, served, served, r);
        lemma_starts_go_up(x, live, served, r + 1, x.z.requests);
    }
}

/// **No two requests with rows leave their states in one unit.**
proof fn lemma_one_request_a_unit(x: RecurrentCall, live: int, served: int, r: int, q: int)
    requires
        x.tables_right(live, served),
        x.runs(r) && x.runs(q) && x.to(r) == x.to(q),
    ensures
        r == q,
{
    reveal(RecurrentCall::tables_right);
    lemma_who_runs_is_served(x, live, served, r);
    lemma_who_runs_is_served(x, live, served, q);
    reveal(RecurrentCall::units_right);
}

/// Among the first `n` requests one is found that leaves its state where `r` does.
proof fn lemma_found(x: RecurrentCall, r: int, n: int)
    requires
        x.runs(r) && r < n,
    ensures
        ({
            let q = request_to(x, x.to(r), n);
            x.runs(q) && x.to(q) == x.to(r)
        }),
    decreases n,
{
    if !(x.runs(n - 1) && x.to(n - 1) == x.to(r)) {
        lemma_found(x, r, n - 1);
    }
}

// ---------------------------------------------------------------- The four parts
/// What the run's kernel gives for a call is the function's value.
proof fn lemma_what_is_given(x: RecurrentCall, w: RunStart, call: PinnedCall)
    requires
        computes_the_step(w, call.kernel()),
        is_recurrent(call, x.z) && x.typed(call),
    ensures
        x.xs.len() == 12 && 0 < x.z.key && 0 < x.z.matrix() && 0 < x.z.channels(),
        forall|i: HloIndex| #[trigger] x.given(w, call.kernel(), 0, i) == known_inputs(x, i),
        forall|i: HloIndex| #[trigger]
            x.given(w, call.kernel(), 1, i) == known_memories(x, some_run(w.decode), i),
        forall|i: HloIndex| #[trigger]
            x.given(w, call.kernel(), 2, i) == known_reads(x, some_run(w.decode), i),
{
    lemma_the_call(call, x);
    reveal(computes_the_step);
    reveal(known_step);
    let k = call.kernel();
    assert((w.kernels)(k, x.xs, 0) == known_step(w.decode, x.xs, 0));
    assert((w.kernels)(k, x.xs, 1) == known_step(w.decode, x.xs, 1));
    assert((w.kernels)(k, x.xs, 2) == known_step(w.decode, x.xs, 2));
}

/// The units that nobody leaves a state in come back to the bit.
proof fn lemma_it_keeps_the_others(w: RunStart, call: PinnedCall)
    requires
        computes_the_step(w, call.kernel()),
    ensures
        kernel_keeps_the_other_memories(w, call),
{
    reveal(kernel_keeps_the_other_memories);
    assert forall|x: RecurrentCall, live: int, served: int, i: HloIndex|
        #![trigger x.tables_right(live, served), x.given(w, call.kernel(), 1, i)]
        may_step(x, w, call, live, served) && inside(x.xs[4].ty.shape, i) && (forall|r: int|
         #[trigger]
            x.runs(r) ==> x.to(r) != i[0]) implies x.given(w, call.kernel(), 1, i) == x.element(
        4,
        i,
    ) by {
        lemma_what_is_given(x, w, call);
        assert(has_tables(x)) by {
            reveal(has_tables);
        }
        reveal(known_memories);
    }
}

/// The kept inputs move on by the request's rows.
proof fn lemma_it_moves_the_inputs(w: RunStart, call: PinnedCall)
    requires
        computes_the_step(w, call.kernel()),
    ensures
        kernel_moves_the_inputs(w, call),
{
    reveal(kernel_moves_the_inputs);
    assert forall|x: RecurrentCall, live: int, served: int, r: int, p: int, c: int|
        #![trigger x.tables_right(live, served), x.kept_now(w, call.kernel(), r, p, c)]
        may_step(x, w, call, live, served) && x.runs(r) && 0 <= p < x.z.taps && 0 <= c
            < x.z.channels() implies {
        let (new, at) = (x.kept_now(w, call.kernel(), r, p, c), p + x.own(r));
        if at >= x.z.taps {
            x.at2(0, x.start(r) + at - x.z.taps, c) matches HloNum::Real(n) ==> new == HloNum::Held(
                Element::Bf16,
                n,
            )
        } else if x.has(r) {
            new == x.element(3, seq![r, at, c])
        } else {
            w.exact && x.at2(0, x.start(r), c) is Real ==> new == HloNum::Held(Element::Bf16, 0real)
        }
    } by {
        lemma_what_is_given(x, w, call);
        assert(has_tables(x)) by {
            reveal(has_tables);
        }
        let i = seq![r, p, c];
        assert(i[0] == r && i[1] == p && i[2] == c);
        assert(x.kept_now(w, call.kernel(), r, p, c) == known_inputs(x, i));
        reveal(known_inputs);
    }
}

/// The unit of a request with rows holds the bits of its memory.
proof fn lemma_it_leaves_the_memories(w: RunStart, call: PinnedCall)
    requires
        computes_the_step(w, call.kernel()),
    ensures
        kernel_leaves_the_memories(w, call),
{
    reveal(kernel_leaves_the_memories);
    let v = some_run(w.decode);
    assert forall|x: RecurrentCall, live: int, served: int, r: int, n: int|
        #![trigger x.tables_right(live, served), x.given(w, call.kernel(), 1, x.place(x.to(r), n))]
        w.exact && may_step(x, w, call, live, served) && x.runs(r) && x.request_whole(w, r) && 0
            <= n < x.memory_numbers() implies x.given(w, call.kernel(), 1, x.place(x.to(r), n))
        == HloNum::Held(Element::F32, x.memory_after(w, r, x.own(r) as nat)[0][n]) by {
        lemma_what_is_given(x, w, call);
        assert(has_tables(x)) by {
            reveal(has_tables);
        }
        let i = x.place(x.to(r), n);
        lemma_number_at(x, x.to(r), n);
        lemma_found(x, r, x.z.requests);
        lemma_one_request_a_unit(x, live, served, r, request_to(x, x.to(r), x.z.requests));
        lemma_whole_by_reading(x, w, v, r);
        lemma_memory_by_reading(x, w, v, r, x.own(r) as nat);
        assert(x.given(w, call.kernel(), 1, i) == known_memories(x, v, i));
        reveal(known_memories);
    }
}

/// Each row reads its request's memory behind that row.
proof fn lemma_it_reads_the_memories(w: RunStart, call: PinnedCall)
    requires
        computes_the_step(w, call.kernel()),
    ensures
        kernel_reads_the_memories(w, call),
{
    reveal(kernel_reads_the_memories);
    let v = some_run(w.decode);
    assert forall|x: RecurrentCall, live: int, served: int, r: int, t: int, e: int|
        #![trigger x.tables_right(live, served), x.is_row_of(t, r), x.read_now(w, call.kernel(), t, e)]
        w.exact && may_step(x, w, call, live, served) && x.is_row_of(t, r) && x.request_whole(w, r)
            && 0 <= e < x.z.value_heads * x.z.value implies x.read_now(w, call.kernel(), t, e)
        == HloNum::Real(x.read(w, r, (t - x.start(r)) as nat)[e]) by {
        lemma_what_is_given(x, w, call);
        assert(has_tables(x)) by {
            reveal(has_tables);
        }
        let (i, n) = (seq![t, e], (t - x.start(r)) as nat);
        assert(i[0] == t && i[1] == e);
        lemma_one_request(x, (live, served), t, r);
        lemma_whole_by_reading(x, w, v, r);
        lemma_memory_by_reading(x, w, v, r, n + 1);
        lemma_inputs_by_reading(x, w, v, r, n);
        assert(x.read(v, r, n) == x.read(w, r, n));
        assert(x.read_now(w, call.kernel(), t, e) == known_reads(x, v, i));
        reveal(known_reads);
    }
}

// ---------------------------------------------------------------- Given bits it leaves bits
/// Bits are no numbers, so a request whose rows are bits is not known.
proof fn lemma_no_request_of_bits(x: RecurrentCall, w: RunStart, r: int, t: int)
    requires
        fits(x.xs[0]) && x.is_row_of(t, r) && 0 < x.z.channels(),
    ensures
        !x.request_whole(w, r),
{
    if x.request_whole(w, r) {
        assert(x.at2(0, t, 0) is Real) by {
            reveal(RecurrentCall::request_whole);
        }
        reveal(fits);
        assert(fits_type(x.xs[0].ty.element, (x.xs[0].at)(x.chip, seq![t, 0])));
    }
}

/// **Given nothing but bits it leaves bits**: each of its two stores comes back in
/// the type that it was given in.
pub(crate) proof fn lemma_known_step_fits(
    decode: spec_fn(Element, int) -> HloNum,
    xs: Seq<HloValue>,
    n: int,
    c: int,
    i: HloIndex,
)
    requires
        xs.len() == 12 && fits(xs[0]) && fits(xs[3]) && fits(xs[4]),
    ensures
        fits_type(left_as(types_of(xs), n), known_step(decode, xs, n)(c, i)),
{
    let (x, w) = (step_given(xs, c), some_run(decode));
    reveal(known_step);
    reveal(has_tables);
    assert(types_of(xs)[3] == xs[3].ty && types_of(xs)[4] == xs[4].ty);
    if n == 0 {
        let (r, at) = (i[0], i[1] + x.own(i[0]));
        reveal(known_inputs);
        reveal(fits);
        assert(fits_type(xs[3].ty.element, (xs[3].at)(c, seq![r, at, i[2]])));
        assert(fits_type(xs[0].ty.element, (xs[0].at)(c, seq![x.start(r) + at - x.z.taps, i[2]])));
        assert(fits_type(xs[0].ty.element, (xs[0].at)(c, seq![x.start(r), i[2]])));
    } else if n == 1 {
        let r = request_to(x, i[0], x.z.requests);
        reveal(known_memories);
        if has_tables(x) && x.runs(r) {
            lemma_no_request_of_bits(x, w, r, x.start(r));
        }
        assert(fits_type(xs[4].ty.element, (xs[4].at)(c, i))) by {
            reveal(fits);
        }
    } else if n == 2 {
        let r = request_of(x, i[0]);
        reveal(known_reads);
        if has_tables(x) && x.is_row_of(i[0], r) {
            lemma_no_request_of_bits(x, w, r, i[0]);
        }
    }
}

// ---------------------------------------------------------------- The whole
/// **A kernel that computes this keeps to all four parts of what is believed**, in both readings:
/// so the four can be true together. Of a call of another role they say nothing.
pub proof fn lemma_a_kernel_does_the_step(w: RunStart, call: PinnedCall)
    requires
        call.role is RecurrentStep ==> computes_the_step(w, call.kernel()),
    ensures
        kernel_does_the_step(w, call),
{
    // Here the example opens the statement that it proves: its four parts are shown one by one.
    reveal(kernel_does_the_step);
    if call.role is RecurrentStep {
        lemma_it_keeps_the_others(w, call);
        lemma_it_moves_the_inputs(w, call);
        lemma_it_leaves_the_memories(w, call);
        lemma_it_reads_the_memories(w, call);
    } else {
        assert forall|z: StepKernelSizes| !#[trigger] is_recurrent(call, z) by {
            reveal(is_recurrent);
        }
        reveal(kernel_keeps_the_other_memories);
        reveal(kernel_moves_the_inputs);
        reveal(kernel_leaves_the_memories);
        reveal(kernel_reads_the_memories);
    }
}

} // verus!
