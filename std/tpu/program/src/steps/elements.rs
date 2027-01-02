//! **Lines that make each element from the elements at the same place**, or from none.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::sums::*;
#[cfg(verus_keep_ghost)]
use crate::value::{OperandElements, *};
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{Element, volume, inside, flat, unflat};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Lines with no operand
/// What the program is given.
pub proof fn lemma_argument(t: ProgramText, s: RunInputs, v: int, n: usize, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Argument(n)),
    ensures
        !((s.arguments)(n as int)(c, i) is Unknown) ==> value(t.values@, t.kernels@, s, v, c, i)
            == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            false,
            (s.arguments)(n as int)(c, i),
            Seq::empty(),
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
}

/// One number at every place.
pub proof fn lemma_constant(t: ProgramText, s: RunInputs, v: int, n: Number, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Constant(n)),
    ensures
        !(constant(n, t.values@[v].element) is Unknown) ==> value(t.values@, t.kernels@, s, v, c, i)
            == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            !holds(t.values@[v].element, constant(n, t.values@[v].element)),
            constant(n, t.values@[v].element),
            Seq::empty(),
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(constant_by);
    reveal(constant);
    reveal(entering);
    reveal(kind_of);
}

/// One number at every place, by any constant: the one that it says by its characters, or names.
pub proof fn lemma_constant_by(t: ProgramText, s: RunInputs, v: int, n: Number, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Constant(n)),
    ensures
        !(constant_by(s.meaning.of, n, t.values@[v].element) is Unknown) ==> value(
            t.values@,
            t.kernels@,
            s,
            v,
            c,
            i,
        ) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            !holds(t.values@[v].element, constant_by(s.meaning.of, n, t.values@[v].element)),
            constant_by(s.meaning.of, n, t.values@[v].element),
            Seq::empty(),
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
}

/// A place's own number.
pub proof fn lemma_iota(t: ProgramText, s: RunInputs, v: int, dim: u64, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Iota { dim }),
    ensures
        !(converted(ElementValue::Int(i[dim as int]), t.values@[v].element) is Unknown) ==> value(
            t.values@,
            t.kernels@,
            s,
            v,
            c,
            i,
        ) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            !holds(
                t.values@[v].element,
                converted(ElementValue::Int(i[dim as int]), t.values@[v].element),
            ),
            converted(ElementValue::Int(i[dim as int]), t.values@[v].element),
            Seq::empty(),
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
}

/// The chip's own number.
pub proof fn lemma_chip_index(t: ProgramText, s: RunInputs, v: int, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::ChipIndex),
    ensures
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            false,
            ElementValue::Int(c),
            Seq::empty(),
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
}

// ---------------------------------------------------------------- Lines of one element
/// A cast.
pub proof fn lemma_convert(t: ProgramText, s: RunInputs, v: int, x: usize, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Convert(x)),
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            !widens(t.values@[x as int].element, t.values@[v].element) && !holds(
                t.values@[v].element,
                converted(value(t.values@, t.kernels@, s, x as int, c, i), t.values@[v].element),
            ),
            converted(value(t.values@, t.kernels@, s, x as int, c, i), t.values@[v].element),
            seq![value(t.values@, t.kernels@, s, x as int, c, i)],
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(names_all);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
    assert(operands(line)[0] == x);
}

/// The same bits, as another type.
pub proof fn lemma_bits(t: ProgramText, s: RunInputs, v: int, x: usize, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::BitcastConvert(x)),
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            false,
            same_bits(
                s.meaning,
                value(t.values@, t.kernels@, s, x as int, c, i),
                t.values@[x as int].element,
                t.values@[v].element,
            ),
            seq![value(t.values@, t.kernels@, s, x as int, c, i)],
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(names_all);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
    assert(operands(line)[0] == x);
}

/// Whether it is a number.
pub proof fn lemma_is_finite(t: ProgramText, s: RunInputs, v: int, x: usize, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::IsFinite(x)),
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            false,
            truth(value(t.values@, t.kernels@, s, x as int, c, i) is Real),
            Seq::empty(),
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(truth);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
    assert(operands(line)[0] == x);
}

/// An operation on one element.
pub proof fn lemma_unary(
    t: ProgramText,
    s: RunInputs,
    v: int,
    op: UnaryOp,
    x: usize,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Unary(op, x)),
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            !(op is Negate),
            one(
                s.meaning,
                op,
                t.values@[v].element,
                value(t.values@, t.kernels@, s, x as int, c, i),
            ),
            seq![value(t.values@, t.kernels@, s, x as int, c, i)],
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(names_all);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
    assert(operands(line)[0] == x);
}

/// An operation on two.
pub proof fn lemma_binary(
    t: ProgramText,
    s: RunInputs,
    v: int,
    op: BinaryOp,
    x: usize,
    y: usize,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Binary(op, x, y)),
    ensures
        x < v && y < v,
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            !(op is Maximum || op is Minimum),
            two(
                op,
                t.values@[v].element,
                value(t.values@, t.kernels@, s, x as int, c, i),
                value(t.values@, t.kernels@, s, y as int, c, i),
            ),
            seq![
                value(t.values@, t.kernels@, s, x as int, c, i),
                value(t.values@, t.kernels@, s, y as int, c, i),
            ],
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(names_all);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
    assert(operands(line)[0] == x);
    assert(operands(line)[1] == y);
}

/// A comparison.
pub proof fn lemma_compare(
    t: ProgramText,
    s: RunInputs,
    v: int,
    order: Comparison,
    x: usize,
    y: usize,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Compare(order, x, y)),
    ensures
        x < v && y < v,
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            false,
            compared(
                order,
                value(t.values@, t.kernels@, s, x as int, c, i),
                value(t.values@, t.kernels@, s, y as int, c, i),
            ),
            seq![
                value(t.values@, t.kernels@, s, x as int, c, i),
                value(t.values@, t.kernels@, s, y as int, c, i),
            ],
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(names_all);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
    assert(operands(line)[0] == x);
    assert(operands(line)[1] == y);
}

/// The one of two that a whole number names.
#[verifier::opaque]
pub open spec fn chosen(on: ElementValue, yes: ElementValue, no: ElementValue) -> ElementValue {
    match on {
        ElementValue::Int(b) => if b != 0 {
            yes
        } else {
            no
        },
        _ => ElementValue::Unknown,
    }
}

/// A choice, whatever stands in the first.
pub proof fn lemma_choice(
    t: ProgramText,
    s: RunInputs,
    v: int,
    on: usize,
    yes: usize,
    no: usize,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Select(on, yes, no)),
    ensures
        on < v && yes < v && no < v,
        !(chosen(
            value(t.values@, t.kernels@, s, on as int, c, i),
            value(t.values@, t.kernels@, s, yes as int, c, i),
            value(t.values@, t.kernels@, s, no as int, c, i),
        ) is Unknown) ==> value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            false,
            chosen(
                value(t.values@, t.kernels@, s, on as int, c, i),
                value(t.values@, t.kernels@, s, yes as int, c, i),
                value(t.values@, t.kernels@, s, no as int, c, i),
            ),
            Seq::empty(),
        ),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(chosen);
    assert(operands(line)[0] == on && operands(line)[1] == yes && operands(line)[2] == no);
}

/// The same where the number is known, and the two are of the line's type.
pub proof fn lemma_select(
    t: ProgramText,
    s: RunInputs,
    v: int,
    on: usize,
    yes: usize,
    no: usize,
    b: int,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Select(on, yes, no)),
        b != 0 ==> t.values@[yes as int].element == t.values@[v].element,
        b == 0 ==> t.values@[no as int].element == t.values@[v].element,
    ensures
        on < v && yes < v && no < v,
        value(t.values@, t.kernels@, s, on as int, c, i) == ElementValue::Int(b) ==> value(
            t.values@,
            t.kernels@,
            s,
            v,
            c,
            i,
        ) == if b != 0 {
            value(t.values@, t.kernels@, s, yes as int, c, i)
        } else {
            value(t.values@, t.kernels@, s, no as int, c, i)
        },
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    assert(operands(line)[0] == on && operands(line)[1] == yes && operands(line)[2] == no);
    let given = given_to(t.values@, t.kernels@, s, v);
    assert(given(0, c, i) == value(t.values@, t.kernels@, s, on as int, c, i));
    assert(given(1, c, i) == value(t.values@, t.kernels@, s, yes as int, c, i));
    assert(given(2, c, i) == value(t.values@, t.kernels@, s, no as int, c, i));
    if value(t.values@, t.kernels@, s, on as int, c, i) == ElementValue::Int(b) {
        let x = if b != 0 {
            yes as int
        } else {
            no as int
        };
        lemma_known(t, s, x, c, i);
        lemma_moved(t, s, v, (x, c, i), c, i, Seq::empty());
    }
}

} // verus!
