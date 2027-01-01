//! **What is believed of a recurrent kernel says something of every request with rows**
//! ([`crate::proofs::recurrent_call`]):
//! - each operator that its words name has a value there (`lemma_every_value_is_defined`), so no
//!   `->0` in them stands for anything;
//! - what the kernel may rest on can hold, for every believed kernel with four rows and requests or
//!   more: two requests that start from one memory, one without a state, and one without a row
//!   (`lemma_the_premises_can_hold`).
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::recurrent_call::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    places::lemma_by_row_lens,
    recurrent::{
        conv::{conv_shift_exact, conv_step_exact},
        delta::{delta_heads_of, gated_delta_exact, gated_delta_read_exact},
        state_fits, state_or_zeros,
    },
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_increases, lemma_mul_strictly_positive};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Each value is defined
/// There is at least one of each.
#[verifier::opaque]
pub(crate) open spec fn sizes_right(z: StepKernelSizes) -> bool {
    0 < z.key_heads && 0 < z.value_heads && 0 < z.key && 0 < z.value && 0 < z.taps
}

/// So the products of sizes that the operators count with are above 0.
pub(crate) proof fn lemma_products(z: StepKernelSizes)
    requires
        sizes_right(z),
    ensures
        0 < z.key_heads && 0 < z.value_heads && 0 < z.key && 0 < z.value && 0 < z.taps,
        0 < z.key_heads * z.key && 0 < z.value_heads * z.value,
        0 < z.channels() <= z.taps * z.channels(),
        0 < z.matrix() && 0 < z.value_heads * z.matrix(),
        0 < z.channels() * (z.taps + 1),
{
    reveal(sizes_right);
    lemma_mul_strictly_positive(z.key_heads, z.key);
    lemma_mul_strictly_positive(z.value_heads, z.value);
    lemma_mul_strictly_positive(z.value, z.key);
    lemma_mul_strictly_positive(z.value_heads, z.matrix());
    lemma_mul_strictly_positive(z.channels(), z.taps + 1);
    lemma_mul_increases(z.taps, z.channels());
}

/// The inputs that a request keeps behind `n` rows.
pub(crate) proof fn lemma_inputs_fit(x: RecurrentCall, w: RunStart, r: int, n: nat)
    requires
        sizes_right(x.z),
    ensures
        state_fits(x.inputs_after(w, r, n), x.kept_numbers() as nat),
        n > 0 ==> x.inputs_after(w, r, n).len() == 1 && conv_shift_exact(
            x.z.shift_words(),
            seq![x.inputs_after(w, r, (n - 1) as nat), seq![x.row(x.start(r) + n - 1)]],
        ) is Some,
    decreases n,
{
    lemma_products(x.z);
    if n > 0 {
        let last = (n - 1) as nat;
        lemma_inputs_fit(x, w, r, last);
        reveal(conv_shift_exact);
        let (before, own) = (x.inputs_after(w, r, last), seq![x.row(x.start(r) + n - 1)]);
        let (words, ins) = (x.z.shift_words(), seq![before, own]);
        assert(words[0] == x.z.channels() && words[1] == x.z.taps);
        assert(words[1] * words[0] == x.kept_numbers());
        assert(own[0].len() == words[0]);
        assert(conv_shift_exact(words, ins) is Some);
        let old = state_or_zeros(before, words[1] * words[0]);
        assert(conv_shift_exact(words, ins)->0 == old.skip(words[0] as int) + own[0]);
    }
}

/// The queries, keys and values of its next row.
pub(crate) proof fn lemma_mixed_fits(x: RecurrentCall, w: RunStart, r: int, n: nat)
    requires
        sizes_right(x.z),
    ensures
        conv_step_exact(
            x.z.conv_words(),
            seq![x.inputs_after(w, r, n), seq![x.row(x.start(r) + n)], seq![x.weight()]],
        ) is Some,
        x.mixed(w, r, n).len() == x.z.channels(),
{
    lemma_products(x.z);
    lemma_inputs_fit(x, w, r, n);
    reveal(conv_step_exact);
    let words = x.z.conv_words();
    assert(words[0] == x.z.channels() && words[1] == x.z.taps);
    assert(words[1] * words[0] == x.kept_numbers());
    assert(words[0] * (words[1] + 1) == x.weight().len());
}

/// The sizes by the operator's own names.
proof fn lemma_heads(z: StepKernelSizes)
    requires
        sizes_right(z),
    ensures
        delta_heads_of(z.delta_words()) == delta_heads_of(z.read_words()),
        ({
            let h = delta_heads_of(z.delta_words());
            &&& h.v_heads == z.value_heads && h.value == z.value
            &&& h.matrix() == z.matrix() && h.row_len() == z.channels()
            &&& h.v_heads * h.matrix() == z.value_heads * z.matrix()
            &&& h.v_heads * h.value == z.value_heads * z.value
        }),
{
    lemma_products(z);
    let (a, b) = (z.delta_words(), z.read_words());
    assert(a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3] && a[4] == b[4] && a[5]
        == b[5]);
    assert(a[0] == z.key_heads && a[1] == z.value_heads && a[2] == z.key && a[3] == z.value);
}

/// Its memory behind `n` rows.
pub(crate) proof fn lemma_memory_fits(x: RecurrentCall, w: RunStart, r: int, n: nat)
    requires
        sizes_right(x.z),
    ensures
        state_fits(x.memory_after(w, r, n), x.memory_numbers() as nat),
        n > 0 ==> x.memory_after(w, r, n).len() == 1 && gated_delta_exact(
            x.z.delta_words(),
            seq![
                x.memory_after(w, r, (n - 1) as nat),
                seq![x.mixed(w, r, (n - 1) as nat)],
                seq![x.gate(1, x.start(r) + n - 1)],
                seq![x.gate(2, x.start(r) + n - 1)],
                seq![x.of_heads(6)],
                seq![x.of_heads(7)],
            ],
        ) is Some,
    decreases n,
{
    reveal(RecurrentCall::memory_after);
    lemma_products(x.z);
    if n > 0 {
        let (last, t) = ((n - 1) as nat, x.start(r) + n - 1);
        lemma_memory_fits(x, w, r, last);
        lemma_mixed_fits(x, w, r, last);
        lemma_heads(x.z);
        lemma_by_row_lens();
        reveal(gated_delta_exact);
        let ins = seq![
            x.memory_after(w, r, last),
            seq![x.mixed(w, r, last)],
            seq![x.gate(1, t)],
            seq![x.gate(2, t)],
            seq![x.of_heads(6)],
            seq![x.of_heads(7)],
        ];
        assert(gated_delta_exact(x.z.delta_words(), ins) is Some);
        assert(x.memory_after(w, r, n)[0] == gated_delta_exact(x.z.delta_words(), ins)->0);
    }
}

/// What its row number `n` reads.
pub(crate) proof fn lemma_read_fits(x: RecurrentCall, w: RunStart, r: int, n: nat)
    requires
        sizes_right(x.z),
    ensures
        gated_delta_read_exact(
            x.z.read_words(),
            seq![x.memory_after(w, r, n + 1), seq![x.mixed(w, r, n)]],
        ) is Some,
        x.read(w, r, n).len() == x.z.value_heads * x.z.value,
{
    lemma_products(x.z);
    lemma_memory_fits(x, w, r, n + 1);
    lemma_mixed_fits(x, w, r, n);
    lemma_heads(x.z);
    lemma_by_row_lens();
    reveal(gated_delta_read_exact);
}

/// **For each call that the words let in and each row of a request, all four operators have a
/// value**, of the length that the words index: so nothing that is believed speaks of a value that
/// no operator gives.
pub proof fn lemma_every_value_is_defined(
    x: RecurrentCall,
    w: RunStart,
    call: PinnedCall,
    (live, served): (int, int),
    (r, n): (int, nat),
)
    requires
        may_step(x, w, call, live, served),
        x.runs(r) && n < x.own(r),
    ensures
        conv_shift_exact(
            x.z.shift_words(),
            seq![x.inputs_after(w, r, n), seq![x.row(x.start(r) + n)]],
        ) is Some,
        conv_step_exact(
            x.z.conv_words(),
            seq![x.inputs_after(w, r, n), seq![x.row(x.start(r) + n)], seq![x.weight()]],
        ) is Some,
        gated_delta_exact(
            x.z.delta_words(),
            seq![
                x.memory_after(w, r, n),
                seq![x.mixed(w, r, n)],
                seq![x.gate(1, x.start(r) + n)],
                seq![x.gate(2, x.start(r) + n)],
                seq![x.of_heads(6)],
                seq![x.of_heads(7)],
            ],
        ) is Some,
        gated_delta_read_exact(
            x.z.read_words(),
            seq![x.memory_after(w, r, n + 1), seq![x.mixed(w, r, n)]],
        ) is Some,
        x.memory_after(w, r, n + 1).len() == 1 && x.memory_after(w, r, n + 1)[0].len()
            == x.memory_numbers(),
        x.read(w, r, n).len() == x.z.value_heads * x.z.value,
{
    assert(sizes_right(x.z)) by {
        reveal(is_recurrent);
        reveal(sizes_right);
    }
    lemma_products(x.z);
    lemma_inputs_fit(x, w, r, n + 1);
    lemma_mixed_fits(x, w, r, n);
    lemma_memory_fits(x, w, r, n + 1);
    lemma_read_fits(x, w, r, n);
    assert((n + 1 - 1) as nat == n);
}

// ---------------------------------------------------------------- The premises can hold
/// The tables of a step of three requests with four rows between them: one row, two rows, one row.
/// The first two start from memory 1 and leave theirs in 2 and 3; the third has no state and leaves
/// one in 4. The other places have no row and name memory 0.
spec fn table_of_three(operand: int, r: int) -> int {
    if operand == 8 {
        if r == 0 || r == 1 {
            1
        } else if r == 2 {
            4
        } else {
            0
        }
    } else if operand == 9 {
        if 0 <= r < 3 {
            r + 2
        } else {
            0
        }
    } else if operand == 10 {
        if r == 0 || r == 1 {
            1
        } else {
            0
        }
    } else if r <= 0 {
        0
    } else if r == 1 {
        1
    } else if r == 2 {
        3
    } else {
        4
    }
}

/// An element of an operand of that step: every number is 0, in a store the bits of 0.
spec fn element_of_three(operand: int, i: HloIndex) -> HloNum {
    if operand == 3 {
        HloNum::Held(Element::Bf16, 0real)
    } else if operand == 4 {
        HloNum::Held(Element::F32, 0real)
    } else if operand < 8 {
        HloNum::Real(0real)
    } else {
        HloNum::Int(table_of_three(operand, i[0]))
    }
}

/// **What the kernel may rest on can hold**, for every believed kernel that has room for the step:
/// two requests start from one memory, one has no state, one place has no row, and all numbers of
/// the three requests are known.
pub proof fn lemma_the_premises_can_hold(call: PinnedCall, z: StepKernelSizes, w: RunStart) -> (x:
    RecurrentCall)
    requires
        is_recurrent(call, z),
        4 <= z.rows && 4 <= z.requests && 5 <= z.units,
        0 < w.chips,
    ensures
        x.z == z && may_step(x, w, call, 4, 3),
        x.from(0) == x.from(1) && x.has(0) && x.has(1) && !x.has(2),
        x.own(1) == 2 && x.own(3) == 0,
        forall|r: int| 0 <= r < 3 ==> #[trigger] x.runs(r) && x.request_whole(w, r),
{
    let xs = Seq::new(
        call.inputs@.len(),
        |k: int|
            HloValue {
                ty: call.inputs@[k].spec(),
                at: |c: int, i: HloIndex| element_of_three(k, i),
            },
    );
    let x = RecurrentCall { z, xs, chip: 0 };
    assert(xs.len() == 12) by {
        reveal(is_recurrent);
        let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
        let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
        assert(shapes.len() == 12);
    }
    assert forall|operand: int, i: HloIndex| 0 <= operand < 12 implies #[trigger] x.element(
        operand,
        i,
    ) == element_of_three(operand, i) by {}
    assert forall|operand: int, r: int| 8 <= operand < 12 implies #[trigger] x.entry(operand, r)
        == table_of_three(operand, r) by {
        assert(x.at1(operand, r) == element_of_three(operand, seq![r]));
    }
    assert(x.typed(call)) by {
        reveal(RecurrentCall::typed);
    }
    assert(x.tables_right(4, 3)) by {
        reveal(RecurrentCall::tables_right);
        reveal(RecurrentCall::tables_known);
        reveal(RecurrentCall::rows_by_request);
        reveal(RecurrentCall::units_right);
    }
    assert forall|r: int| 0 <= r < 3 implies #[trigger] x.runs(r) && x.request_whole(w, r) by {
        reveal(RecurrentCall::request_whole);
        reveal(RecurrentCall::weights_known);
        reveal(rebitten);
    }
    x
}

} // verus!
