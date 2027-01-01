//! **An abbreviation is worth what its lines give** (`lemma_clamp_lines`, `lemma_none_lines`),
//! whatever number of its type each element holds: one lemma for each row of the table in
//! [`crate::meaning::lines`].
#[cfg(verus_keep_ghost)]
use crate::builder::nonfinite::{all_ones, lemma_numbers_told, reads_bits};
#[cfg(verus_keep_ghost)]
use crate::ir::{
    float_format, BinaryOperation, Element, Instruction, Number, Operation, Order, Ty, Val,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::{lines::*, num::*, ops::*, result, values, RunStart};
use vstd::prelude::*;

verus! {

/// The values after one line more, which gives one value.
proof fn lemma_one_value(
    run: RunStart,
    ins: Seq<Ty>,
    steps: Seq<Instruction>,
    n: int,
    (op, reads, to): (Operation, Seq<Val>, Ty),
)
    requires
        0 <= n < steps.len(),
        one_of(steps[n], op, reads, to),
    ensures
        ({
            let before = values(run, ins, Seq::empty(), steps.take(n));
            let xs = Seq::new(reads.len(), |j: int| before[reads[j].0 as int]);
            values(run, ins, Seq::empty(), steps.take(n + 1)) == before.push(
                result(run, op, Seq::empty(), xs, (before.len() as int, 0), to),
            )
        }),
{
    let (now, s) = (steps.take(n + 1), steps[n]);
    let before = values(run, ins, Seq::empty(), steps.take(n));
    let all = values(run, ins, Seq::empty(), now);
    assert(now.drop_last() =~= steps.take(n));
    assert(now.last() == s);
    let types = crate::proofs::module::specs(s.results@);
    assert(types.len() == s.results@.len() && types[0] == to);
    assert(types[0] == s.results@[0].spec());
    reveal(values);
    let xs = Seq::new(reads.len(), |j: int| before[reads[j].0 as int]);
    assert(Seq::new(s.operands@.len(), |j: int| before[s.operands@[j].0 as int]) =~= xs);
    assert(all =~= before.push(result(run, op, Seq::empty(), xs, (before.len() as int, 0), to)));
}

/// **The values of four lines** that read as those of an abbreviation do: a number, an operation on
/// the input and it, another number, and an operation on these two.
proof fn lemma_four_lines(
    run: RunStart,
    of: Ty,
    steps: Seq<Instruction>,
    ops: (Operation, Operation, Operation, Operation),
    to: Ty,
)
    requires
        steps.len() == 4,
        one_of(steps[0], ops.0, Seq::empty(), of),
        one_of(steps[1], ops.1, seq![Val(0), Val(1)], of),
        one_of(steps[2], ops.2, Seq::empty(), of),
        one_of(steps[3], ops.3, seq![Val(2), Val(3)], to),
    ensures
        ({
            let vs = values(run, seq![of], Seq::empty(), steps);
            &&& vs.len() == 5 && vs[0] == made(run, of, run.inputs[0])
            &&& vs[1] == result(run, ops.0, Seq::empty(), Seq::empty(), (1, 0), of)
            &&& vs[2] == result(run, ops.1, Seq::empty(), seq![vs[0], vs[1]], (2, 0), of)
            &&& vs[3] == result(run, ops.2, Seq::empty(), Seq::empty(), (3, 0), of)
            &&& vs[4] == result(run, ops.3, Seq::empty(), seq![vs[2], vs[3]], (4, 0), to)
        }),
{
    let (ins, none) = (seq![of], Seq::<Val>::empty());
    let (p, q) = (seq![Val(0), Val(1)], seq![Val(2), Val(3)]);
    let vs = |n: int| values(run, ins, Seq::empty(), steps.take(n));
    assert(steps.take(0) =~= Seq::<Instruction>::empty());
    assert(steps.take(4) =~= steps);
    assert(vs(0).len() == 1 && vs(0)[0] == made(run, of, run.inputs[0])) by {
        reveal(values);
    }
    lemma_one_value(run, ins, steps, 0, (ops.0, none, of));
    lemma_one_value(run, ins, steps, 1, (ops.1, p, of));
    lemma_one_value(run, ins, steps, 2, (ops.2, none, of));
    lemma_one_value(run, ins, steps, 3, (ops.3, q, to));
    let (a, b, c, d) = (vs(0), vs(1), vs(2), vs(3));
    assert(Seq::new(none.len(), |j: int| a[none[j].0 as int]) =~= Seq::<HloValue>::empty());
    assert(Seq::new(p.len(), |j: int| b[p[j].0 as int]) =~= seq![b[0], b[1]]);
    assert(Seq::new(none.len(), |j: int| c[none[j].0 as int]) =~= Seq::<HloValue>::empty());
    assert(Seq::new(q.len(), |j: int| d[q[j].0 as int]) =~= seq![d[2], d[3]]);
}

/// The larger or the smaller of two integers that the type has.
proof fn lemma_of_two(
    run: RunStart,
    op: BinaryOperation,
    x: HloValue,
    y: HloValue,
    to: Ty,
    c: int,
    i: HloIndex,
)
    requires
        op is Minimum || op is Maximum,
        !float_format(to.element) && !(to.element is Bool),
        (x.at)(c, i) is Int && (y.at)(c, i) is Int,
        range(to.element).0 <= (x.at)(c, i)->Int_0 <= range(to.element).1,
        range(to.element).0 <= (y.at)(c, i)->Int_0 <= range(to.element).1,
    ensures
        ({
            let (n, m) = ((x.at)(c, i)->Int_0, (y.at)(c, i)->Int_0);
            (binary(run, op, x, y, to).at)(c, i) == HloNum::Int(
                if (op is Minimum) == (n <= m) {
                    n
                } else {
                    m
                },
            )
        }),
{
    reveal(two);
    reveal(two_integers);
}

/// **A clamp is worth what its lines give**, whatever number each element holds.
pub proof fn lemma_clamp_lines(
    (steps, v): (Seq<Instruction>, Val),
    of: Ty,
    bounds: (i64, i64),
    (x, held): (HloValue, spec_fn(int, HloIndex) -> int),
    (w, at): (RunStart, int),
    run: RunStart,
)
    ensures
        clamp_is_its_lines((steps, v), of, bounds, (x, held), (w, at), run),
{
    reveal(clamp_is_its_lines);
    reveal(are_clamp_lines);
    reveal(is_held);
    reveal(runs_on);
    let ends = (bounds.0 as int, bounds.1 as int);
    if are_clamp_lines(steps, v, of, bounds) && are_bounds(of.element, ends) && x.ty == of
        && is_held(x, held) && runs_on(run, held) && (forall|c: int, i: HloIndex| #[trigger]
        (w.own.integers)(at, c, i) == held(c, i)) {
        let ops = (
            Operation::Constant(Number::Int(bounds.1)),
            Operation::Binary(BinaryOperation::Minimum),
            Operation::Constant(Number::Int(bounds.0)),
            Operation::Binary(BinaryOperation::Maximum),
        );
        let vs = values(run, seq![of], Seq::empty(), steps);
        lemma_four_lines(run, of, steps, ops, of);
        assert(vs[1] == constant(run, Number::Int(bounds.1), of) && vs[2] == binary(
            run,
            BinaryOperation::Minimum,
            vs[0],
            vs[1],
            of,
        ) && vs[3] == constant(run, Number::Int(bounds.0), of) && vs[4] == binary(
            run,
            BinaryOperation::Maximum,
            vs[2],
            vs[3],
            of,
        )) by {
            reveal(result);
        }
        assert forall|c: int, i: HloIndex| #[trigger]
            (values(run, seq![of], Seq::empty(), steps)[v.0 as int].at)(c, i) == (clamp(
                w,
                at,
                ends,
                x,
                of,
            ).at)(c, i) by {
            let n = held(c, i);
            reveal(number);
            assert((run.inputs[0])(c, i) == HloNum::Int(n));
            assert((vs[0].at)(c, i) == HloNum::Int(n));
            assert((vs[1].at)(c, i) == HloNum::Int(ends.1));
            lemma_of_two(run, BinaryOperation::Minimum, vs[0], vs[1], of, c, i);
            assert((vs[3].at)(c, i) == HloNum::Int(ends.0));
            lemma_of_two(run, BinaryOperation::Maximum, vs[2], vs[3], of, c, i);
            assert((vs[4].at)(c, i) == HloNum::Int(between(n, ends)));
            assert((w.own.integers)(at, c, i) == n);
            reveal(pressed);
        }
    }
}

/// The exponent's bits of an integer, and whether they are all ones.
proof fn lemma_of_mask(
    run: RunStart,
    (x, ones, after): (HloValue, HloValue, HloValue),
    of: Ty,
    c: int,
    i: HloIndex,
)
    requires
        of.element is U16 || of.element is U32,
        (x.at)(c, i) is Int && 0 <= (x.at)(c, i)->Int_0 < patterns(of.element),
        (ones.at)(c, i) == HloNum::Int(infinite_bits(of.element) as int),
        after == binary(run, BinaryOperation::And, x, ones, of),
    ensures
        (compare(run, Order::Eq, after, ones, truths_of(of)).at)(c, i) == truth(
            all_ones(of.element, (x.at)(c, i)->Int_0),
        ),
{
    let e = of.element;
    let n = (x.at)(c, i)->Int_0;
    let bits = infinite_bits(e) as int;
    let (p, q) = (n as u64, bits as u64);
    assert(p & q <= p) by (bit_vector);
    vstd::arithmetic::div_mod::lemma_small_mod(n as nat, patterns(e) as nat);
    vstd::arithmetic::div_mod::lemma_small_mod(bits as nat, patterns(e) as nat);
    assert((after.at)(c, i) == HloNum::Int((p & q) as int)) by {
        reveal(two);
        reveal(two_integers);
    }
    reveal(compared);
}

/// **What "is no number" says is what its lines give**, whatever bits each element holds.
pub(crate) proof fn lemma_none_lines(
    steps: Seq<Instruction>,
    v: Val,
    of: Ty,
    x: HloValue,
    held: spec_fn(int, HloIndex) -> int,
    w: RunStart,
    run: RunStart,
)
    ensures
        none_is_its_lines(steps, v, of, x, held, w, run),
{
    reveal(none_is_its_lines);
    reveal(are_none_lines);
    reveal(is_held);
    reveal(runs_on);
    reveal(decodes);
    if are_none_lines(steps, v, of) && x.ty == of && is_held(x, held) && decodes(w, x, held)
        && reads_bits(w.decode, Element::Bf16, Element::U16) && reads_bits(
        w.decode,
        Element::F32,
        Element::U32,
    ) && runs_on(run, held) {
        let bits = Number::Int(infinite_bits(of.element));
        let (ones, to) = (Operation::Constant(bits), truths_of(of));
        let (masked, equal) = (
            Operation::Binary(BinaryOperation::And),
            Operation::Compare(Order::Eq),
        );
        let vs = values(run, seq![of], Seq::empty(), steps);
        lemma_four_lines(run, of, steps, (ones, masked, ones, equal), to);
        assert(vs[1] == constant(run, bits, of) && vs[3] == vs[1] && vs[2] == binary(
            run,
            BinaryOperation::And,
            vs[0],
            vs[1],
            of,
        ) && vs[4] == compare(run, Order::Eq, vs[2], vs[3], to)) by {
            reveal(result);
        }
        assert forall|c: int, i: HloIndex|
            {
                let said = (is_none(w, x, to).at)(c, i);
                said is Unknown || #[trigger] (values(
                    run,
                    seq![of],
                    Seq::empty(),
                    steps,
                )[v.0 as int].at)(c, i) == said
            } by {
            let n = held(c, i);
            assert((run.inputs[0])(c, i) == HloNum::Int(n));
            assert((vs[0].at)(c, i) == HloNum::Int(n));
            assert((vs[1].at)(c, i) == HloNum::Int(infinite_bits(of.element) as int)) by {
                reveal(number);
            }
            lemma_of_mask(run, (vs[0], vs[1], vs[2]), of, c, i);
            assert((is_none(w, x, to).at)(c, i) == none_in((x.at)(c, i), of.element));
            reveal(none_in);
            if none_in((x.at)(c, i), of.element) is Int {
                let f = (x.at)(c, i)->Held_0;
                assert((w.decode)(f, n) is Real);
                lemma_numbers_told(w.decode, f, of.element, n as nat);
            }
        }
    }
}

} // verus!
