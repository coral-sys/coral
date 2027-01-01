//! **What is believed of the kernel of a recurrent layer's step holds too of what it gives whatever
//! is not known** ([`super::unknown_filled`]): `lemma_does_the_step_known`, and a lemma for each of
//! the statement's four parts ([`super::recurrent_call`]).
//!
//! Each part speaks of the kernel only where the operands that it uses are known: the tables are
//! integers, a request's rows, gates and old state are numbers. Operands that fill these are the
//! same there (`lemma_filled_tables`, `lemma_filled_request`), so the kernel gives one result for
//! all of them. An old memory, or an old input, that it hands on as it is stays what it is, known
//! or not (`lemma_handed_on`).
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    recurrent_call::*,
    recurrent_kernel::{lemma_inputs_by_reading, lemma_memory_by_reading, lemma_whole_by_reading},
    recurrent_rows::*,
    rows::real_of,
    unknown_filled::*,
};
use vstd::prelude::*;

verus! {

/// The same run, with what the kernels give whatever is not known in the place of the kernels.
// verus-lint: allow(no-new-open-spec): a name for the run of the statements below
pub open spec fn step_known(w: RunStart) -> RunStart {
    RunStart { kernels: known_of(w.kernels), ..w }
}

// ---------------------------------------------------------------- One call fills another
/// Call `b` is call `a` of the kernel `call` with its unknown elements filled in.
spec fn step_filled(call: PinnedCall, a: RecurrentCall, b: RecurrentCall) -> bool {
    &&& fills(b.xs, a.xs) && a.z == b.z && a.chip == b.chip
    &&& is_recurrent(call, a.z) && a.typed(call)
}

/// The call that has these operands in the place of its own.
spec fn with_operands(a: RecurrentCall, more: Seq<HloValue>) -> RecurrentCall {
    RecurrentCall { z: a.z, xs: more, chip: a.chip }
}

/// An element that is known is the same.
proof fn lemma_same_element(
    call: PinnedCall,
    a: RecurrentCall,
    b: RecurrentCall,
    j: int,
    i: HloIndex,
)
    requires
        step_filled(call, a, b) && 0 <= j < 12,
        !(a.element(j, i) is Unknown),
    ensures
        b.element(j, i) == a.element(j, i),
{
    lemma_twelve(call, a);
    reveal(fills);
    assert(!((a.xs[j].at)(a.chip, i) is Unknown));
    assert((b.xs[j].at)(a.chip, i) == (a.xs[j].at)(a.chip, i));
}

/// The words of table `table`: one a request, and of the first rows one more.
// verus-lint: allow(no-new-open-spec): a number by name
spec fn words_of(z: StepKernelSizes, table: int) -> int {
    if table == 11 {
        z.requests + 1
    } else {
        z.requests
    }
}

/// There are twelve operands, and the tables have their words.
proof fn lemma_twelve(call: PinnedCall, a: RecurrentCall)
    requires
        is_recurrent(call, a.z) && a.typed(call),
    ensures
        a.xs.len() == 12 && sizes_right(a.z),
        forall|table: int|
            8 <= table < 12 ==> (#[trigger] a.xs[table]).ty.shape.len() == 1
                && a.xs[table].ty.shape[0] == words_of(a.z, table),
{
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    reveal(is_recurrent);
    reveal(RecurrentCall::typed);
    reveal(sizes_right);
    assert(shapes.len() == 12);
    assert forall|table: int| 8 <= table < 12 implies #[trigger] shapes[table] == of(
        a.xs[table].ty.shape,
    ) by {
        assert(a.xs[table].ty == call.inputs@[table].spec());
    }
    let (from, to, has, starts) = (
        a.xs[8].ty.shape,
        a.xs[9].ty.shape,
        a.xs[10].ty.shape,
        a.xs[11].ty.shape,
    );
    assert(shapes[8] == of(from) && shapes[9] == of(to) && shapes[10] == of(has) && shapes[11]
        == of(starts));
    assert(of(from).len() == 1 && of(to).len() == 1 && of(has).len() == 1 && of(starts).len() == 1);
    assert(of(from)[0] == from[0] as int && of(to)[0] == to[0] as int && of(has)[0] == has[0] as int
        && of(starts)[0] == starts[0] as int);
}

/// The operands have the call's types.
proof fn lemma_filled_types(call: PinnedCall, a: RecurrentCall, b: RecurrentCall)
    requires
        step_filled(call, a, b),
    ensures
        b.typed(call) && b.xs.len() == 12,
        forall|j: int| 0 <= j < 12 ==> (#[trigger] b.xs[j]).ty == a.xs[j].ty,
{
    lemma_twelve(call, a);
    reveal(fills);
    reveal(RecurrentCall::typed);
}

/// One word of a table.
proof fn lemma_same_word(call: PinnedCall, a: RecurrentCall, b: RecurrentCall, table: int, r: int)
    requires
        step_filled(call, a, b) && a.tables_known(),
        8 <= table < 12 && 0 <= r < a.z.requests || table == 11 && r == a.z.requests && 0 <= r,
    ensures
        b.at1(table, r) == a.at1(table, r),
        a.at1(table, r) is Int,
{
    lemma_twelve(call, a);
    assert(inside(a.xs[table].ty.shape, seq![r])) by {
        reveal(inside);
        assert(a.xs[table].ty.shape.len() == 1);
    }
    assert(a.element(table, seq![r]) is Int) by {
        reveal(RecurrentCall::tables_known);
    }
    lemma_same_element(call, a, b, table, seq![r]);
}

/// **Its tables are the same**, for they are known.
proof fn lemma_filled_tables(
    call: PinnedCall,
    a: RecurrentCall,
    b: RecurrentCall,
    live: int,
    served: int,
)
    requires
        step_filled(call, a, b) && a.tables_right(live, served),
    ensures
        b.tables_right(live, served),
        forall|r: int| 0 <= r <= a.z.requests ==> #[trigger] b.start(r) == a.start(r),
        forall|r: int| 0 <= r < a.z.requests ==> #[trigger] b.from(r) == a.from(r),
        forall|r: int| 0 <= r < a.z.requests ==> #[trigger] b.to(r) == a.to(r),
        forall|r: int| 0 <= r < a.z.requests ==> #[trigger] b.has(r) == a.has(r),
{
    reveal(RecurrentCall::tables_right);
    lemma_filled_types(call, a, b);
    assert(0 < served <= a.z.requests) by {
        reveal(RecurrentCall::rows_by_request);
    }
    assert forall|r: int| 0 <= r <= a.z.requests implies #[trigger] b.start(r) == a.start(r) by {
        lemma_same_word(call, a, b, 11, r);
    }
    assert forall|r: int| 0 <= r < a.z.requests implies #[trigger] b.from(r) == a.from(r) by {
        lemma_same_word(call, a, b, 8, r);
    }
    assert forall|r: int| 0 <= r < a.z.requests implies #[trigger] b.to(r) == a.to(r) by {
        lemma_same_word(call, a, b, 9, r);
    }
    assert forall|r: int| 0 <= r < a.z.requests implies #[trigger] b.entry(10, r) == a.entry(
        10,
        r,
    ) by {
        lemma_same_word(call, a, b, 10, r);
    }
    assert forall|r: int| 0 <= r < a.z.requests implies #[trigger] b.has(r) == a.has(r) by {
        assert(b.entry(10, r) == a.entry(10, r));
    }
    assert(b.tables_known()) by {
        reveal(RecurrentCall::tables_known);
        assert forall|table: int, i: HloIndex|
            8 <= table < 12 && inside(b.xs[table].ty.shape, i) implies (#[trigger] b.element(
            table,
            i,
        )) is Int by {
            assert(b.xs[table].ty == a.xs[table].ty);
            assert(a.element(table, i) is Int);
            lemma_same_element(call, a, b, table, i);
        }
    }
    assert(b.rows_by_request(live, served)) by {
        reveal(RecurrentCall::rows_by_request);
        assert(b.start(0) == a.start(0) && b.start(served) == a.start(served) && b.start(
            b.z.requests,
        ) == a.start(a.z.requests));
        assert forall|r: int| 0 <= r < b.z.requests implies 0 <= #[trigger] b.start(r) <= b.start(
            r + 1,
        ) by {
            assert(0 <= a.start(r) <= a.start(r + 1));
        }
        assert forall|r: int| 0 <= r < served implies #[trigger] b.start(r) < b.start(r + 1) by {
            assert(a.start(r) < a.start(r + 1));
        }
    }
    assert(b.units_right(served)) by {
        reveal(RecurrentCall::units_right);
        assert forall|r: int| 0 <= r < b.z.requests implies 0 <= #[trigger] b.from(r) < b.z.units
            && 0 <= b.to(r) < b.z.units && 0 <= b.entry(10, r) <= 1 by {
            assert(0 <= a.from(r) < a.z.units);
        }
        assert forall|r: int| 0 <= r < served implies 1 <= #[trigger] b.from(r) && 1 <= b.to(r) by {
            assert(1 <= a.from(r));
        }
        assert forall|r: int| served <= r < b.z.requests implies #[trigger] b.from(r) == 0 && b.to(
            r,
        ) == 0 by {
            assert(a.from(r) == 0);
        }
        assert forall|r: int, q: int|
            0 <= r < served && 0 <= q < served && r != q implies #[trigger] b.to(r)
            != #[trigger] b.to(q) by {
            assert(a.to(r) != a.to(q));
        }
        assert forall|r: int, q: int|
            0 <= r < served && 0 <= q < served && r != q implies #[trigger] b.to(r)
            != #[trigger] b.from(q) by {
            assert(a.to(r) != a.from(q));
        }
    }
}

/// So it is a call that the statements speak of, and each request has the rows that it had.
proof fn lemma_filled_call(
    call: PinnedCall,
    a: RecurrentCall,
    b: RecurrentCall,
    w: RunStart,
    (live, served): (int, int),
)
    requires
        fills(b.xs, a.xs) && a.z == b.z && a.chip == b.chip,
        may_step(a, w, call, live, served),
    ensures
        step_filled(call, a, b) && may_step(b, w, call, live, served),
        forall|r: int| #[trigger] b.runs(r) == a.runs(r),
        forall|r: int| a.runs(r) ==> #[trigger] b.own(r) == a.own(r),
{
    lemma_filled_tables(call, a, b, live, served);
    lemma_filled_types(call, a, b);
    assert forall|r: int| 0 <= r < a.z.requests implies #[trigger] b.own(r) == a.own(r) by {
        assert(b.start(r) == a.start(r) && b.start(r + 1) == a.start(r + 1));
    }
    assert forall|r: int| #[trigger] b.runs(r) == a.runs(r) by {
        if 0 <= r < a.z.requests {
            assert(b.own(r) == a.own(r));
        }
    }
}

// ---------------------------------------------------------------- A request that is whole
/// The elements that request `r`'s rows are computed from are the same: its rows and gates, the
/// weights, and the state that it had.
spec fn same_request(a: RecurrentCall, b: RecurrentCall, w: RunStart, r: int) -> bool {
    &&& forall|t: int, x: int|
        a.is_row_of(t, r) && 0 <= x < a.z.channels() ==> #[trigger] b.at2(0, t, x) == a.at2(0, t, x)
    &&& forall|operand: int, t: int, h: int|
        1 <= operand < 3 && a.is_row_of(t, r) && 0 <= h < a.z.value_heads ==> #[trigger] b.at2(
            operand,
            t,
            h,
        ) == a.at2(operand, t, h)
    &&& forall|c: int, k: int|
        0 <= c < a.z.channels() && 0 <= k <= a.z.taps ==> #[trigger] b.at2(5, c, k) == a.at2(
            5,
            c,
            k,
        )
    &&& forall|operand: int, h: int|
        6 <= operand < 8 && 0 <= h < a.z.value_heads ==> #[trigger] b.at1(operand, h) == a.at1(
            operand,
            h,
        )
    &&& a.has(r) ==> forall|x: int|
        0 <= x < a.kept_numbers() ==> #[trigger] b.kept(w, r, x) == a.kept(w, r, x)
    &&& a.has(r) ==> forall|x: int|
        0 <= x < a.memory_numbers() ==> #[trigger] b.memory(w, r, x) == a.memory(w, r, x)
}

/// **A request whose numbers are known is as whole, with the same numbers.**
proof fn lemma_filled_request(
    call: PinnedCall,
    a: RecurrentCall,
    b: RecurrentCall,
    w: RunStart,
    (live, served): (int, int),
    r: int,
)
    requires
        step_filled(call, a, b) && a.tables_right(live, served),
        0 <= r < a.z.requests && a.request_whole(w, r),
    ensures
        b.request_whole(w, r) && same_request(a, b, w, r),
{
    lemma_filled_tables(call, a, b, live, served);
    reveal(RecurrentCall::request_whole);
    reveal(RecurrentCall::weights_known);
    assert(b.start(r) == a.start(r) && b.start(r + 1) == a.start(r + 1));
    assert(b.has(r) == a.has(r) && b.from(r) == a.from(r));
    assert forall|t: int, x: int|
        a.is_row_of(t, r) && 0 <= x < a.z.channels() implies #[trigger] b.at2(0, t, x) == a.at2(
        0,
        t,
        x,
    ) by {
        assert(a.at2(0, t, x) is Real);
        lemma_same_element(call, a, b, 0, seq![t, x]);
    }
    assert forall|operand: int, t: int, h: int|
        1 <= operand < 3 && a.is_row_of(t, r) && 0 <= h < a.z.value_heads implies #[trigger] b.at2(
        operand,
        t,
        h,
    ) == a.at2(operand, t, h) by {
        assert(a.at2(operand, t, h) is Real);
        lemma_same_element(call, a, b, operand, seq![t, h]);
    }
    assert forall|c: int, k: int|
        0 <= c < a.z.channels() && 0 <= k <= a.z.taps implies #[trigger] b.at2(5, c, k) == a.at2(
        5,
        c,
        k,
    ) by {
        assert(a.at2(5, c, k) is Real);
        lemma_same_element(call, a, b, 5, seq![c, k]);
    }
    assert forall|operand: int, h: int|
        6 <= operand < 8 && 0 <= h < a.z.value_heads implies #[trigger] b.at1(operand, h) == a.at1(
        operand,
        h,
    ) by {
        assert(a.at1(operand, h) is Real);
        lemma_same_element(call, a, b, operand, seq![h]);
    }
    if a.has(r) {
        assert forall|x: int| 0 <= x < a.kept_numbers() implies #[trigger] b.kept(w, r, x)
            == a.kept(w, r, x) by {
            assert(a.kept(w, r, x) is Real);
            let i = seq![r, x / a.z.channels(), x % a.z.channels()];
            assert(!(a.element(3, i) is Unknown)) by {
                reveal(rebitten);
            }
            lemma_same_element(call, a, b, 3, i);
        }
        assert forall|x: int| 0 <= x < a.memory_numbers() implies #[trigger] b.memory(w, r, x)
            == a.memory(w, r, x) by {
            assert(a.memory(w, r, x) is Real);
            let i = a.place(a.from(r), x);
            assert(b.place(b.from(r), x) == i);
            assert(!(a.element(4, i) is Unknown)) by {
                reveal(rebitten);
            }
            lemma_same_element(call, a, b, 4, i);
        }
    }
}

/// The weights, and what stands beside them, as the operators take them.
proof fn lemma_same_weights(a: RecurrentCall, b: RecurrentCall, w: RunStart, r: int)
    requires
        same_request(a, b, w, r) && a.z == b.z && sizes_right(a.z),
    ensures
        b.weight() == a.weight(),
        b.of_heads(6) == a.of_heads(6) && b.of_heads(7) == a.of_heads(7),
{
    lemma_products(a.z);
    let some = a.z.taps + 1;
    assert forall|x: int| 0 <= x < a.z.channels() * some implies #[trigger] b.at2(
        5,
        x / some,
        x % some,
    ) == a.at2(5, x / some, x % some) by {
        vstd::arithmetic::mul::lemma_mul_is_commutative(a.z.channels(), some);
        vstd::arithmetic::div_mod::lemma_multiply_divide_lt(x, some, a.z.channels());
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x, some);
        vstd::arithmetic::div_mod::lemma_mod_bound(x, some);
    }
    assert(b.weight() =~= a.weight());
    assert(b.of_heads(6) =~= a.of_heads(6));
    assert(b.of_heads(7) =~= a.of_heads(7));
}

/// One of its rows, and the row's gates.
proof fn lemma_same_row(a: RecurrentCall, b: RecurrentCall, w: RunStart, r: int, t: int)
    requires
        same_request(a, b, w, r) && a.z == b.z && sizes_right(a.z) && a.is_row_of(t, r),
    ensures
        b.row(t) == a.row(t) && b.gate(1, t) == a.gate(1, t) && b.gate(2, t) == a.gate(2, t),
{
    lemma_products(a.z);  // a length above 0: of a negative one `as nat` says nothing
    assert forall|x: int| 0 <= x < a.z.channels() implies #[trigger] b.at2(0, t, x) == a.at2(
        0,
        t,
        x,
    ) by {}
    assert(b.row(t) =~= a.row(t));
    assert forall|operand: int, h: int|
        1 <= operand < 3 && 0 <= h < a.z.value_heads implies #[trigger] b.at2(operand, t, h)
        == a.at2(operand, t, h) by {}
    assert(b.gate(1, t) =~= a.gate(1, t));
    assert(b.gate(2, t) =~= a.gate(2, t));
}

/// The inputs that it keeps behind its first rows are the same, and what the convolution makes of
/// the next one.
proof fn lemma_same_inputs(a: RecurrentCall, b: RecurrentCall, w: RunStart, r: int, n: nat)
    requires
        same_request(a, b, w, r) && a.z == b.z && sizes_right(a.z),
        0 <= r < a.z.requests && b.start(r) == a.start(r) && b.has(r) == a.has(r),
        n <= a.own(r),
    ensures
        b.inputs_after(w, r, n) == a.inputs_after(w, r, n),
        n < a.own(r) ==> b.mixed(w, r, n) == a.mixed(w, r, n),
    decreases n,
{
    if n > 0 {
        lemma_same_inputs(a, b, w, r, (n - 1) as nat);
        lemma_same_row(a, b, w, r, a.start(r) + n - 1);
    } else if a.has(r) {
        let len = a.kept_numbers() as nat;
        lemma_products(a.z);
        assert(Seq::new(len, |x: int| real_of(b.kept(w, r, x))) =~= Seq::new(
            len,
            |x: int| real_of(a.kept(w, r, x)),
        ));
    }
    if n < a.own(r) {
        lemma_same_row(a, b, w, r, a.start(r) + n);
        lemma_same_weights(a, b, w, r);
    }
}

/// And so is its memory, and what a row reads of it.
proof fn lemma_same_memory(a: RecurrentCall, b: RecurrentCall, w: RunStart, r: int, n: nat)
    requires
        same_request(a, b, w, r) && a.z == b.z && sizes_right(a.z),
        0 <= r < a.z.requests && b.start(r) == a.start(r) && b.has(r) == a.has(r),
        n <= a.own(r),
    ensures
        b.memory_after(w, r, n) == a.memory_after(w, r, n),
    decreases n,
{
    reveal(RecurrentCall::memory_after);
    if n > 0 {
        let last = (n - 1) as nat;
        lemma_same_memory(a, b, w, r, last);
        lemma_same_inputs(a, b, w, r, last);
        lemma_same_row(a, b, w, r, a.start(r) + n - 1);
        lemma_same_weights(a, b, w, r);
    } else if a.has(r) {
        let len = a.memory_numbers() as nat;
        lemma_products(a.z);
        assert(Seq::new(len, |x: int| real_of(b.memory(w, r, x))) =~= Seq::new(
            len,
            |x: int| real_of(a.memory(w, r, x)),
        ));
    }
}

/// An operand holds a number that is no integer, where a row of the call has one.
proof fn lemma_has_a_number(a: RecurrentCall, t: int, x: int)
    requires
        0 < a.xs.len() && a.at2(0, t, x) is Real,
    ensures
        !only_integers(a.xs),
{
    reveal(only_integers);
    assert((a.xs[0].at)(a.chip, seq![t, x]) is Real);
}

// ---------------------------------------------------------------- The four parts
/// The memories that no request leaves its state in.
proof fn lemma_keeps_known(w: RunStart, call: PinnedCall)
    requires
        kernel_keeps_the_other_memories(w, call),
    ensures
        kernel_keeps_the_other_memories(step_known(w), call),
{
    reveal(kernel_keeps_the_other_memories);
    let (v, k) = (step_known(w), call.kernel());
    assert forall|x: RecurrentCall, live: int, served: int, i: HloIndex|
        #![trigger x.tables_right(live, served), x.given(v, k, 1, i)]
        may_step(x, v, call, live, served) && inside(x.xs[4].ty.shape, i) && (forall|r: int|
         #[trigger]
            x.runs(r) ==> x.to(r) != i[0]) implies x.given(v, k, 1, i) == x.element(4, i) by {
        assert(may_step(x, w, call, live, served));
        lemma_twelve(call, x);
        assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            1,
        )(x.chip, i) == (more[4].at)(x.chip, i) by {
            let y = with_operands(x, more);
            lemma_filled_call(call, x, y, w, (live, served));
            lemma_filled_types(call, x, y);
            lemma_filled_tables(call, x, y, live, served);
            assert forall|r: int| #[trigger] y.runs(r) implies y.to(r) != i[0] by {
                assert(x.runs(r));
                assert(y.to(r) == x.to(r));
            }
            assert(inside(y.xs[4].ty.shape, i));
            assert(y.given(w, k, 1, i) == y.element(4, i));
        }
        lemma_handed_on(w.kernels, k, x.xs, 1, (x.chip, i), (4, x.chip, i));
    }
}

/// The inputs that a request with rows keeps.
proof fn lemma_moves_known(w: RunStart, call: PinnedCall)
    requires
        kernel_moves_the_inputs(w, call),
    ensures
        kernel_moves_the_inputs(step_known(w), call),
{
    let (v, k) = (step_known(w), call.kernel());
    assert forall|x: RecurrentCall, live: int, served: int, r: int, p: int, c: int|
        #![trigger x.tables_right(live, served), x.kept_now(v, k, r, p, c)]
        may_step(x, v, call, live, served) && x.runs(r) && 0 <= p < x.z.taps && 0 <= c
            < x.z.channels() implies {
        let (new, at) = (x.kept_now(v, k, r, p, c), p + x.own(r));
        if at >= x.z.taps {
            x.at2(0, x.start(r) + at - x.z.taps, c) matches HloNum::Real(n) ==> new == HloNum::Held(
                Element::Bf16,
                n,
            )
        } else if x.has(r) {
            new == x.element(3, seq![r, at, c])
        } else {
            v.exact && x.at2(0, x.start(r), c) is Real ==> new == HloNum::Held(Element::Bf16, 0real)
        }
    } by {
        lemma_one_input_known(w, call, x, (live, served), (r, p, c));
    }
    reveal(kernel_moves_the_inputs);
}

/// One of them.
proof fn lemma_one_input_known(
    w: RunStart,
    call: PinnedCall,
    x: RecurrentCall,
    (live, served): (int, int),
    (r, p, c): (int, int, int),
)
    requires
        kernel_moves_the_inputs(w, call) && may_step(x, w, call, live, served),
        x.runs(r) && 0 <= p < x.z.taps && 0 <= c < x.z.channels(),
    ensures
        ({
            let (new, at) = (x.kept_now(step_known(w), call.kernel(), r, p, c), p + x.own(r));
            if at >= x.z.taps {
                x.at2(0, x.start(r) + at - x.z.taps, c) matches HloNum::Real(n) ==> new
                    == HloNum::Held(Element::Bf16, n)
            } else if x.has(r) {
                new == x.element(3, seq![r, at, c])
            } else {
                w.exact && x.at2(0, x.start(r), c) is Real ==> new == HloNum::Held(
                    Element::Bf16,
                    0real,
                )
            }
        }),
{
    let (k, i, at) = (call.kernel(), seq![r, p, c], p + x.own(r));
    lemma_twelve(call, x);
    let t = if at >= x.z.taps {
        x.start(r) + at - x.z.taps
    } else {
        x.start(r)
    };
    // What the kernel gives there, for operands that fill these.
    assert forall|more: Seq<HloValue>|
        #![trigger (w.kernels)(k, more, 0)(x.chip, i)]
        fills(more, x.xs) implies ({
        let y = with_operands(x, more);
        let new = (w.kernels)(k, more, 0)(x.chip, i);
        if at >= x.z.taps {
            y.at2(0, t, c) matches HloNum::Real(n) ==> new == HloNum::Held(Element::Bf16, n)
        } else if x.has(r) {
            new == (more[3].at)(x.chip, seq![r, at, c])
        } else {
            w.exact && y.at2(0, t, c) is Real ==> new == HloNum::Held(Element::Bf16, 0real)
        }
    }) by {
        let y = with_operands(x, more);
        lemma_filled_call(call, x, y, w, (live, served));
        lemma_filled_tables(call, x, y, live, served);
        assert(y.runs(r) && y.own(r) == x.own(r) && y.start(r) == x.start(r) && y.has(r) == x.has(
            r,
        ));
        reveal(kernel_moves_the_inputs);
        assert(y.kept_now(w, k, r, p, c) == (w.kernels)(k, more, 0)(x.chip, i));
    }
    if at < x.z.taps && x.has(r) {
        lemma_handed_on(w.kernels, k, x.xs, 0, (x.chip, i), (3, x.chip, seq![r, at, c]));
    } else if x.at2(0, t, c) is Real && (at >= x.z.taps || w.exact) {
        let n = if at >= x.z.taps {
            x.at2(0, t, c)->Real_0
        } else {
            0real
        };
        lemma_has_a_number(x, t, c);
        assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            0,
        )(x.chip, i) == HloNum::Held(Element::Bf16, n) by {
            let y = with_operands(x, more);
            lemma_filled_call(call, x, y, w, (live, served));
            lemma_same_element(call, x, y, 0, seq![t, c]);
            assert(y.at2(0, t, c) == x.at2(0, t, c));
        }
        lemma_known_says(w.kernels, k, x.xs, 0, (x.chip, i), HloNum::Held(Element::Bf16, n));
    }
}

/// The memories that requests leave.
proof fn lemma_leaves_known(w: RunStart, call: PinnedCall)
    requires
        kernel_leaves_the_memories(w, call),
    ensures
        kernel_leaves_the_memories(step_known(w), call),
{
    let (v, k) = (step_known(w), call.kernel());
    assert forall|x: RecurrentCall, live: int, served: int, r: int, n: int|
        #![trigger x.tables_right(live, served), x.given(v, k, 1, x.place(x.to(r), n))]
        v.exact && may_step(x, v, call, live, served) && x.runs(r) && x.request_whole(v, r) && 0
            <= n < x.memory_numbers() implies x.given(v, k, 1, x.place(x.to(r), n)) == HloNum::Held(
        Element::F32,
        x.memory_after(v, r, x.own(r) as nat)[0][n],
    ) by {
        let (i, own) = (x.place(x.to(r), n), x.own(r) as nat);
        let want = HloNum::Held(Element::F32, x.memory_after(w, r, own)[0][n]);
        lemma_whole_by_reading(x, v, w, r);
        lemma_memory_by_reading(x, w, v, r, own);
        assert(may_step(x, w, call, live, served));
        lemma_twelve(call, x);
        assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            1,
        )(x.chip, i) == want by {
            let y = with_operands(x, more);
            lemma_filled_call(call, x, y, w, (live, served));
            lemma_filled_tables(call, x, y, live, served);
            lemma_filled_request(call, x, y, w, (live, served), r);
            assert(y.runs(r) && y.own(r) == x.own(r) && y.start(r) == x.start(r) && y.has(r)
                == x.has(r) && y.to(r) == x.to(r));
            lemma_same_memory(x, y, w, r, own);
            assert(y.place(y.to(r), n) == i);
            reveal(kernel_leaves_the_memories);
            assert(y.given(w, k, 1, y.place(y.to(r), n)) == want);
        }
        lemma_a_row_is_known(call, x, w, r);
        lemma_known_says(w.kernels, k, x.xs, 1, (x.chip, i), want);
    }
    reveal(kernel_leaves_the_memories);
}

/// What the rows read.
proof fn lemma_reads_known(w: RunStart, call: PinnedCall)
    requires
        kernel_reads_the_memories(w, call),
    ensures
        kernel_reads_the_memories(step_known(w), call),
{
    let (v, k) = (step_known(w), call.kernel());
    assert forall|x: RecurrentCall, live: int, served: int, r: int, t: int, e: int|
        #![trigger x.tables_right(live, served), x.is_row_of(t, r), x.read_now(v, k, t, e)]
        v.exact && may_step(x, v, call, live, served) && x.is_row_of(t, r) && x.request_whole(v, r)
            && 0 <= e < x.z.value_heads * x.z.value implies x.read_now(v, k, t, e) == HloNum::Real(
        x.read(v, r, (t - x.start(r)) as nat)[e],
    ) by {
        let (i, n) = (seq![t, e], (t - x.start(r)) as nat);
        let want = HloNum::Real(x.read(w, r, n)[e]);
        lemma_whole_by_reading(x, v, w, r);
        lemma_inputs_by_reading(x, w, v, r, n);
        lemma_memory_by_reading(x, w, v, r, n + 1);
        assert(x.read(v, r, n) == x.read(w, r, n));
        assert(may_step(x, w, call, live, served));
        lemma_twelve(call, x);
        assert(x.runs(r) && n + 1 <= x.own(r));
        assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            2,
        )(x.chip, i) == want by {
            let y = with_operands(x, more);
            lemma_filled_call(call, x, y, w, (live, served));
            lemma_filled_tables(call, x, y, live, served);
            lemma_filled_request(call, x, y, w, (live, served), r);
            assert(y.own(r) == x.own(r) && y.start(r) == x.start(r) && y.start(r + 1) == x.start(
                r + 1,
            ) && y.has(r) == x.has(r));
            assert(y.is_row_of(t, r));
            lemma_same_memory(x, y, w, r, n + 1);
            lemma_same_inputs(x, y, w, r, n);
            assert(y.read(w, r, n) == x.read(w, r, n));
            reveal(kernel_reads_the_memories);
            assert(y.read_now(w, k, t, e) == want);
        }
        lemma_a_row_is_known(call, x, w, r);
        lemma_known_says(w.kernels, k, x.xs, 2, (x.chip, i), want);
    }
    reveal(kernel_reads_the_memories);
}

/// A request with rows whose numbers are known has one, so the operands hold more than integers.
proof fn lemma_a_row_is_known(call: PinnedCall, x: RecurrentCall, w: RunStart, r: int)
    requires
        is_recurrent(call, x.z) && x.typed(call) && x.runs(r) && x.request_whole(w, r),
    ensures
        !only_integers(x.xs),
{
    lemma_twelve(call, x);
    lemma_products(x.z);
    let t = x.start(r);
    assert(x.is_row_of(t, r));
    assert(x.at2(0, t, 0) is Real) by {
        reveal(RecurrentCall::request_whole);
    }
    lemma_has_a_number(x, t, 0);
}

/// **If the kernels keep to what is believed of the call, so does what they give whatever is not
/// known.**
pub proof fn lemma_does_the_step_known(w: RunStart, call: PinnedCall)
    requires
        kernel_does_the_step(w, call),
    ensures
        kernel_does_the_step(step_known(w), call),
{
    reveal(kernel_does_the_step);
    lemma_keeps_known(w, call);
    lemma_moves_known(w, call);
    lemma_leaves_known(w, call);
    lemma_reads_known(w, call);
}

} // verus!
