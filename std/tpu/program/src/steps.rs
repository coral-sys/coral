//! **What an element of a value is, by its operands' elements: one lemma for each kind of line.** A
//! proof about a program uses these and need not open `value` or `of_line`.
//!
//! Every lemma is of one text and ONE run, in which everything may be rounded.
//! - A line that only MOVES elements has the operand's element at another place.
//! - A line that WORKS has `run_gives` of what its operation says and of the elements that it
//!   reads: what this run makes of that number. It is the number itself where nothing is rounded,
//!   and in every run if the line gives whole numbers or does not round, each time if the number is
//!   known and one of the type (`lemma_run_gives`).
//! - So an element HANGS ON what its line's lemma names, and on nothing else: two runs that round
//!   alike make the same of the same (`lemma_run_alike`). Beside a factor 0 only that the other is
//!   a number counts (`lemma_terms_alike`).
//!
//! A constant, a place's own number and a cast are rounded only where the type does not hold the
//! number just so (`number::holds`).
//!
//! Each asks that the text is `ordered`, and gives back that the operands stand before the line.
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

mod elements;
mod moves;
mod sorts;
mod sums;
#[cfg(verus_keep_ghost)]
pub use {elements::*, moves::*, sorts::*, sums::*};

verus! {

// ---------------------------------------------------------------- A text, and a run of it
/// **Every value is made of earlier ones.**
#[verifier::opaque]
pub open spec fn ordered(t: ProgramText) -> bool {
    forall|v: int| 0 <= v < t.values@.len() ==> #[trigger] reads_back(t.values@, v)
}

/// The number is one that an element of this type can be. So it is known.
#[verifier::opaque]
pub open spec fn fits(e: Element, x: ElementValue) -> bool {
    is_of_type(e, x)
}

/// **What a run makes of `n`**, which is what the line of value `v` says at place `i`, for the type
/// `e`. `works`: the line works a float out, and so rounds. `enters`: the elements that it reads.
/// **Every line is this** (`lemma_binary` and the others say of what).
#[verifier::opaque]
pub open spec fn run_gives(
    s: RunInputs,
    v: int,
    i: Seq<int>,
    e: Element,
    works: bool,
    n: ElementValue,
    enters: Seq<ElementValue>,
) -> ElementValue {
    said(e, n, works, (s.meaning.round)(v, i, enters, n), (s.guess)(v, i, enters))
}

/// **Where that is `n` itself**: a known number of the type, and nothing is rounded: the line does
/// not work floats out, or gives no floats, or the run is exact.
pub proof fn lemma_run_gives(
    s: RunInputs,
    v: int,
    i: Seq<int>,
    e: Element,
    works: bool,
    n: ElementValue,
    enters: Seq<ElementValue>,
)
    requires
        fits(e, n),
        !works || !is_float(e) || is_exact(s.meaning),
    ensures
        run_gives(s, v, i, e, works, n, enters) == n,
{
    reveal(fits);
    reveal(is_of_type);
    reveal(run_gives);
    reveal(said);
    reveal(as_float);
    reveal(is_exact);
}

/// Two starts that differ in what the program is given alone. Both round alike.
#[verifier::opaque]
pub open spec fn rounds_alike(s: RunInputs, o: RunInputs) -> bool {
    &&& s.chips == o.chips && s.meaning == o.meaning && s.kernels == o.kernels
    &&& s.guess == o.guess && s.orders == o.orders && s.other == o.other
}

/// **So an element hangs on what its line reads, and on nothing else**: two runs that round alike
/// make the same of the same.
pub proof fn lemma_run_alike(
    s: RunInputs,
    o: RunInputs,
    v: int,
    i: Seq<int>,
    e: Element,
    works: bool,
    n: ElementValue,
    enters: Seq<ElementValue>,
)
    requires
        rounds_alike(s, o),
    ensures
        run_gives(s, v, i, e, works, n, enters) == run_gives(o, v, i, e, works, n, enters),
{
    reveal(rounds_alike);
    reveal(run_gives);
}

/// **An element is always one that its type can have**, whatever the run makes.
pub proof fn lemma_fits(t: ProgramText, s: RunInputs, v: int, c: int, i: Seq<int>)
    requires
        0 <= v < t.values@.len(),
    ensures
        fits(t.values@[v].element, value(t.values@, t.kernels@, s, v, c, i)),
{
    lemma_of_its_type(t.values@, t.kernels@, s, v, c, i);
    reveal(fits);
}

/// So something is known of it.
proof fn lemma_known(t: ProgramText, s: RunInputs, v: int, c: int, i: Seq<int>)
    requires
        0 <= v < t.values@.len(),
    ensures
        !(value(t.values@, t.kernels@, s, v, c, i) is Unknown),
{
    lemma_fits(t, s, v, c, i);
    reveal(fits);
    reveal(is_of_type);
}

/// A choice by a whole number is known.
pub proof fn lemma_chosen(
    t: ProgramText,
    s: RunInputs,
    b: int,
    (x, y): (int, int),
    c: int,
    i: Seq<int>,
)
    requires
        0 <= x < t.values@.len() && 0 <= y < t.values@.len(),
    ensures
        !(chosen(
            ElementValue::Int(b),
            value(t.values@, t.kernels@, s, x, c, i),
            value(t.values@, t.kernels@, s, y, c, i),
        ) is Unknown),
{
    reveal(chosen);
    lemma_known(t, s, x, c, i);
    lemma_known(t, s, y, c, i);
}

// ---------------------------------------------------------------- Any line
/// Value `v` is result `which` of `line`, which stands at value `of`.
#[verifier::opaque]
pub open spec fn is_result(t: ProgramText, v: int, of: int, line: Line, which: int) -> bool {
    0 <= v < t.values@.len() && line_of(t.values@, v) == (of, line, which)
}

/// A line that has one result is the value's own.
pub proof fn lemma_own_line(t: ProgramText, v: int)
    requires
        0 <= v < t.values@.len() && !(t.values@[v].line is Part),
    ensures
        is_result(t, v, v, t.values@[v].line, 0),
{
    reveal(is_result);
    reveal(line_of);
}

/// The element is what the run gives of what the line makes, and a line is given its operands.
/// Where nothing is known of that, only for a line that names all that it reads
/// (`value::names_all`): of another it may be made of anything.
proof fn lemma_made(t: ProgramText, s: RunInputs, v: int, at: (int, Line, int), c: int, i: Seq<int>)
    requires
        ordered(t) && is_result(t, v, at.0, at.1, at.2),
    ensures
        ({
            let (to, xs) = (kind_of(t.values@[v]), kinds_read(t.values@, v));
            let given = given_to(t.values@, t.kernels@, s, v);
            let says = made(s, t.kernels@, at, to, xs, given, c, i);
            (says is Unknown ==> names_all(at.1)) ==> value(t.values@, t.kernels@, s, v, c, i)
                == run_gives(
                s,
                v,
                i,
                t.values@[v].element,
                works_out(at.1, xs, to.element) && !is_just_so(
                    at.1,
                    to.element,
                    made(s, t.kernels@, at, to, xs, given, c, i),
                ),
                made(s, t.kernels@, at, to, xs, given, c, i),
                entering(s.chips, at.1, to, xs, given, c, i),
            )
        }),
        kinds_read(t.values@, v).len() == operands(at.1).len(),
        forall|k: int|
            0 <= k < operands(at.1).len() ==> #[trigger] operands(at.1)[k] < v && kinds_read(
                t.values@,
                v,
            )[k] == kind_of(t.values@[operands(at.1)[k] as int]),
        forall|k: int, d: int, j: Seq<int>|
            0 <= k < operands(at.1).len() ==> #[trigger] given_to(t.values@, t.kernels@, s, v)(
                k,
                d,
                j,
            ) == value(t.values@, t.kernels@, s, operands(at.1)[k] as int, d, j),
{
    reveal(ordered);
    reveal(is_result);
    assert(reads_back(t.values@, v));
    reveal(reads_back);
    reveal(kinds_read);
    lemma_value(t.values@, t.kernels@, s, v, c, i);
    reveal(of_line);
    reveal(run_gives);
    reveal(kind_of);
    assert forall|k: int, d: int, j: Seq<int>|
        0 <= k < operands(at.1).len() implies #[trigger] given_to(t.values@, t.kernels@, s, v)(
        k,
        d,
        j,
    ) == value(t.values@, t.kernels@, s, operands(at.1)[k] as int, d, j) by {
        lemma_given(t.values@, t.kernels@, s, v, k, d, j);
    }
}

/// A line that moves one element: of one type with its operand, it changes nothing.
proof fn lemma_moved(
    t: ProgramText,
    s: RunInputs,
    v: int,
    (x, d, j): (int, int, Seq<int>),
    c: int,
    i: Seq<int>,
    enters: Seq<ElementValue>,
)
    requires
        0 <= x < t.values@.len() && t.values@[x].element == t.values@[v].element,
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            false,
            value(t.values@, t.kernels@, s, x, d, j),
            enters,
        ),
    ensures
        value(t.values@, t.kernels@, s, v, c, i) == value(t.values@, t.kernels@, s, x, d, j),
{
    lemma_fits(t, s, x, d, j);
    lemma_run_gives(
        s,
        v,
        i,
        t.values@[v].element,
        false,
        value(t.values@, t.kernels@, s, x, d, j),
        enters,
    );
}

/// **The operands of a line stand before it**: so a walk back ends.
pub proof fn lemma_before(t: ProgramText, v: int)
    requires
        ordered(t) && 0 <= v < t.values@.len(),
    ensures
        match t.values@[v].line {
            Line::Convert(x)
            | Line::BitcastConvert(x)
            | Line::IsFinite(x)
            | Line::Unary(_, x)
            | Line::Reshape(x)
            | Line::Barrier(x)
            | Line::AllReduce(x) => x < v,
            Line::Transpose { x, .. }
            | Line::Broadcast { x, .. }
            | Line::Slice { x, .. }
            | Line::Reduce { x, .. }
            | Line::AllGather { x, .. }
            | Line::AllToAll { x, .. } => x < v,
            Line::Binary(_, x, y) | Line::Compare(_, x, y) => x < v && y < v,
            Line::Dot { x, y, .. } => x < v && y < v,
            Line::TakeRows { x, at } | Line::TakeAlong { x, at } => x < v && at < v,
            Line::Select(x, y, z) => x < v && y < v && z < v,
            Line::PutRows { x, at, new, .. } => x < v && at < v && new < v,
            Line::Concatenate { xs, .. } => forall|k: int|
                0 <= k < xs@.len() ==> #[trigger] xs@[k] < v,
            Line::Sort { xs } => forall|k: int| 0 <= k < xs@.len() ==> #[trigger] xs@[k] < v,
            Line::Call { xs, .. } => forall|k: int| 0 <= k < xs@.len() ==> #[trigger] xs@[k] < v,
            _ => true,
        },
{
    let line = t.values@[v].line;
    if !(line is Part) {
        reveal(ordered);
        assert(reads_back(t.values@, v));
        reveal(reads_back);
        reveal(line_of);
        reveal(operands);
        let all = operands(line);
        assert(line_of(t.values@, v).1 == line);
        assert(all.len() > 0 ==> all[0] < v);
        assert(all.len() > 1 ==> all[1] < v);
        assert(all.len() > 2 ==> all[2] < v);
        assert forall|k: int| 0 <= k < all.len() implies #[trigger] all[k] < v by {}
    }
}

} // verus!
