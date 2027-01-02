//! **Sorts and external kernels**, and two cases of a put by numbers.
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

// ---------------------------------------------------------------- A sort, and an external kernel
/// **A sort**: the element stands where the run's order has it. `keys` are the numbers of the first
/// operand along the line.
pub proof fn lemma_sort(
    t: ProgramText,
    s: RunInputs,
    v: int,
    (of, which): (int, int),
    xs: Vec<usize>,
    keys: Seq<ElementValue>,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && is_result(t, v, of, Line::Sort { xs }, which),
        0 <= which < xs@.len() && t.values@[xs@[which] as int].element == t.values@[v].element,
        keys.len() == t.values@[xs@[0] as int].shape@.last(),
        forall|a: int|
            0 <= a < keys.len() ==> #[trigger] keys[a] == value(
                t.values@,
                t.kernels@,
                s,
                xs@[0] as int,
                c,
                i.drop_last().push(a),
            ),
    ensures
        forall|k: int| 0 <= k < xs@.len() ==> #[trigger] xs@[k] < v,
        value(t.values@, t.kernels@, s, v, c, i) == value(
            t.values@,
            t.kernels@,
            s,
            xs@[which] as int,
            c,
            i.drop_last().push((s.orders)(of, i.drop_last(), keys)[i.last()]),
        ),
{
    let line = Line::Sort { xs };
    lemma_made(t, s, v, (of, line, which), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    reveal(kind_of);
    assert(operands(line) == xs@);
    assert forall|k: int| 0 <= k < xs@.len() implies #[trigger] xs@[k] < v by {
        assert(operands(line)[k] < v);
    }
    let (at, given) = (i.drop_last(), given_to(t.values@, t.kernels@, s, v));
    let own = Seq::new(keys.len(), |a: int| given(0, c, at.push(a)));
    assert forall|a: int| 0 <= a < keys.len() implies own[a] == #[trigger] keys[a] by {
        assert(given(0, c, at.push(a)) == value(
            t.values@,
            t.kernels@,
            s,
            xs@[0] as int,
            c,
            at.push(a),
        ));
    }
    assert(own =~= keys);
    reveal(is_result);
    assert(xs@[which] < v);
    let j = at.push((s.orders)(of, at, keys)[i.last()]);
    assert(given(which, c, j) == value(t.values@, t.kernels@, s, xs@[which] as int, c, j));
    lemma_known(t, s, xs@[which] as int, c, j);
    lemma_moved(t, s, v, (xs@[which] as int, c, j), c, i, Seq::empty());
}

/// A call, and a sort, read the values that they list.
pub proof fn lemma_call_reads(kernel: usize, xs: Vec<usize>, results: usize)
    ensures
        operands(Line::Call { kernel, xs, results }) == xs@,
        operands(Line::Sort { xs }) == xs@,
{
    reveal(operands);
}

/// **An external kernel**: its own function of the arrays that the chip hands it.
pub proof fn lemma_call(
    t: ProgramText,
    s: RunInputs,
    v: int,
    (of, which): (int, int),
    (kernel, xs, results): (usize, Vec<usize>, usize),
    arrays: Seq<Array>,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && is_result(t, v, of, Line::Call { kernel, xs, results }, which),
        arrays.len() == xs@.len(),
        forall|k: int|
            0 <= k < xs@.len() ==> (#[trigger] arrays[k]).kind == kind_of(t.values@[xs@[k] as int]),
        forall|k: int, j: Seq<int>|
            0 <= k < xs@.len() ==> #[trigger] (arrays[k].at)(j) == value(
                t.values@,
                t.kernels@,
                s,
                xs@[k] as int,
                c,
                j,
            ),
    ensures
        forall|k: int| 0 <= k < xs@.len() ==> #[trigger] xs@[k] < v,
        !((s.kernels)(
            t.kernels@[kernel as int].name@,
            t.kernels@[kernel as int].text@,
            arrays,
            which,
        )(i) is Unknown) ==> value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            false,
            (s.kernels)(
                t.kernels@[kernel as int].name@,
                t.kernels@[kernel as int].text@,
                arrays,
                which,
            )(i),
            Seq::empty(),
        ),
{
    let line = Line::Call { kernel, xs, results };
    lemma_made(t, s, v, (of, line, which), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(is_just_so);
    reveal(made);
    reveal(entering);
    assert(operands(line) == xs@);
    assert forall|k: int| 0 <= k < xs@.len() implies #[trigger] xs@[k] < v by {
        assert(operands(line)[k] < v);
    }
    let (kinds, given) = (kinds_read(t.values@, v), given_to(t.values@, t.kernels@, s, v));
    let own = Seq::new(
        kinds.len(),
        |k: int| Array { kind: kinds[k], at: |i: Seq<int>| given(k, c, i) },
    );
    assert forall|k: int| 0 <= k < xs@.len() implies own[k] == #[trigger] arrays[k] by {
        assert(operands(line)[k] < v);
        let (f, g) = (own[k].at, arrays[k].at);
        assert forall|j: Seq<int>| #[trigger] f(j) == g(j) by {
            assert(given(k, c, j) == value(t.values@, t.kernels@, s, xs@[k] as int, c, j));
            assert((arrays[k].at)(j) == value(t.values@, t.kernels@, s, xs@[k] as int, c, j));
        }
        assert(f =~= g);
    }
    assert(own =~= arrays);
}

// ---------------------------------------------------------------- Cases
/// **Right: a put without the promise whose rows all have places of their own.** One row at most is
/// put at any place, and there the array has that row.
pub proof fn case_places_of_their_own<A>(
    target: spec_fn(int) -> int,
    rows: int,
    old: spec_fn(int) -> A,
    new: spec_fn(int) -> A,
    u: int,
)
    requires
        0 <= u < rows,
        forall|a: int, b: int|
            0 <= a < rows && 0 <= b < rows && a != b ==> #[trigger] target(a) != #[trigger] target(
                b,
            ),
    ensures
        forall|x: int| #[trigger] one_at_most(target, rows, x),
        stored(target, rows, old, new, target(u)) == new(u),
{
    reveal(one_at_most);
    reveal(stands_at);
    reveal(stored);
    assert(stands_at(target, rows, u, target(u)));
}

/// **Wrong: two rows at one place.** StableHLO does not say which of them stays, so
/// without the promise the model leaves the result open there.
pub proof fn case_two_rows_at_one_place(target: spec_fn(int) -> int, x: int)
    requires
        target(0) == x && target(1) == x,
    ensures
        !one_at_most(target, 2, x),
{
    reveal(one_at_most);
    reveal(stands_at);
    assert(stands_at(target, 2, 0, x) && stands_at(target, 2, 1, x));
}

} // verus!
