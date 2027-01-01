//! **What the lines of a text say** (`lines_say`), where each line reads its operands for itself.
//! Of some elements a program's meaning says nothing; a chip has some element there all the same,
//! and an element of an integer type has some integer. A line works on that integer (`read_as`).
//!
//! **Which integer it is, is the line's own** (`LinePicks`): another line that reads the same value
//! may find another there, for a compiler may compute one value twice, and round a float otherwise.
//!
//! It is `values` for a module of which every step is one line ([`crate::meaning::lines`]), and it
//! is for the reading that says nothing of floats.
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Instruction, Module, Ty, Val};
use crate::meaning::ops::HloIndex;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, result, RunStart};
use vstd::prelude::*;

verus! {

/// The integers that the lines find where nothing is said: by the number of the line's first
/// result, the operand's place among those that it reads, the chip and the index.
pub type LinePicks = spec_fn(int, int, int, HloIndex) -> int;

/// An integer that is known is read as it is; where none is known the line finds `n`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn read_at(x: HloNum, n: int) -> HloNum {
    if x is Int {
        x
    } else {
        HloNum::Int(n)
    }
}

/// The value `x` as a line reads it: in an integer type an element of which nothing is said is the
/// integer that the line picks.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn read_as(x: HloValue, pick: spec_fn(int, HloIndex) -> int) -> HloValue {
    if float_format(x.ty.element) {
        x
    } else {
        HloValue { ty: x.ty, at: |c: int, i: HloIndex| read_at((x.at)(c, i), pick(c, i)) }
    }
}

/// The integers that the line whose first result is value `at` finds in its operand `j`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn pick_of(picks: LinePicks, at: int, j: int) -> spec_fn(int, HloIndex) -> int {
    |c: int, i: HloIndex| picks(at, j, c, i)
}

/// What line `s`, whose first result is value `at`, reads of the values `vs`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn line_reads(s: Instruction, vs: Seq<HloValue>, picks: LinePicks, at: int) -> Seq<
    HloValue,
> {
    Seq::new(
        s.operands@.len(),
        |j: int| read_as(vs[s.operands@[j].0 as int], pick_of(picks, at, j)),
    )
}

/// **What the lines say**, one after another.
#[verifier::opaque]
pub open spec fn lines_say(
    w: RunStart,
    picks: LinePicks,
    inputs: Seq<Ty>,
    calls: Seq<PinnedCall>,
    lines: Seq<Instruction>,
) -> Seq<HloValue>
    decreases lines.len(),
{
    if lines.len() == 0 {
        Seq::new(inputs.len(), |v: int| made(w, inputs[v], w.inputs[v]))
    } else {
        let before = lines_say(w, picks, inputs, calls, lines.drop_last());
        let (s, at) = (lines.last(), before.len() as int);
        before + Seq::new(
            s.results@.len(),
            |k: int|
                result(
                    w,
                    s.op,
                    calls,
                    line_reads(s, before, picks, at),
                    (at, k),
                    s.results@[k].spec(),
                ),
        )
    }
}

/// An element `x` is what is said of it, `y`, or nothing is said. What is said is an integer.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn follows_at(x: HloNum, y: HloNum) -> bool {
    y is Unknown || (y is Int && x == y)
}

/// **All that `y` says, `x` says**, on every chip and at every index; and `y` says only integers.
#[verifier::opaque]
pub open spec fn follows(x: HloValue, y: HloValue) -> bool {
    x.ty == y.ty && forall|c: int, i: HloIndex| follows_at(#[trigger] (x.at)(c, i), (y.at)(c, i))
}

/// No input of integers is said by its bits alone, or by something that is no integer.
#[verifier::opaque]
pub open spec fn inputs_whole(w: RunStart, inputs: Seq<Ty>) -> bool {
    forall|v: int, c: int, i: HloIndex|
        0 <= v < inputs.len() && !float_format(inputs[v].element) ==> {
            let x = #[trigger] (w.inputs[v])(c, i);
            x is Int || x is Unknown
        }
}

/// How often value `v` stands in a list.
// verus-lint: allow(no-new-open-spec): the words of a condition, which a reader has to see
pub open spec fn times_in(vs: Seq<Val>, v: int) -> nat
    decreases vs.len(),
{
    if vs.len() == 0 {
        0
    } else {
        times_in(vs.drop_last(), v) + if vs.last().0 == v {
            1nat
        } else {
            0nat
        }
    }
}

/// How often the steps read value `v`: each place among their operands counts.
// verus-lint: allow(no-new-open-spec): the words of a condition, which a reader has to see
pub open spec fn times_read(steps: Seq<Instruction>, v: int) -> nat
    decreases steps.len(),
{
    if steps.len() == 0 {
        0
    } else {
        times_read(steps.drop_last(), v) + times_in(steps.last().operands@, v)
    }
}

/// Which values come of a clamp: its result, and all that a step makes of such a value. `inputs`:
/// how many inputs stand before the steps.
#[verifier::opaque]
pub open spec fn from_clamps(inputs: nat, steps: Seq<Instruction>) -> Seq<bool>
    decreases steps.len(),
{
    if steps.len() == 0 {
        Seq::new(inputs, |v: int| false)
    } else {
        let (before, s) = (from_clamps(inputs, steps.drop_last()), steps.last());
        let own = s.op is Clamp || exists|j: int|
            0 <= j < s.operands@.len() && #[trigger] before[s.operands@[j].0 as int];
        before + Seq::new(s.results@.len(), |k: int| own)
    }
}

/// **Each clamp's result, and each value on the way from it to the outputs, has one reader**,
/// outputs counted. A compiler may work a clamp out twice, and then two readers may see two
/// integers of what is one value here; with one reader there is nothing to see.
#[verifier::opaque]
pub open spec fn clamps_read_once(m: Module) -> bool {
    let on = from_clamps(m.inputs@.len(), m.steps@);
    forall|v: int|
        0 <= v < on.len() && #[trigger] on[v] ==> times_read(m.steps@, v) + times_in(m.outputs@, v)
            == 1
}

} // verus!
