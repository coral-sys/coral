//! **Lines that move elements**: each has an operand's element at another place.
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

// ---------------------------------------------------------------- Moves
/// A barrier changes nothing.
pub proof fn lemma_barrier(t: ProgramText, s: RunInputs, v: int, x: usize, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Barrier(x)),
        t.values@[x as int].element == t.values@[v].element,
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == value(t.values@, t.kernels@, s, x as int, c, i),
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
    assert(operands(line)[0] == x);
    lemma_known(t, s, x as int, c, i);
    lemma_moved(t, s, v, (x as int, c, i), c, i, Seq::empty());
}

/// The same elements in flat order.
pub proof fn lemma_reshape(t: ProgramText, s: RunInputs, v: int, x: usize, c: int, i: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Reshape(x)),
        t.values@[x as int].element == t.values@[v].element,
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == value(
            t.values@,
            t.kernels@,
            s,
            x as int,
            c,
            reshaped(t.values@[x as int].shape@, t.values@[v].shape@, i),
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
    assert(operands(line)[0] == x);
    let (own, xs) = (kind_of(t.values@[v]), kinds_read(t.values@, v));
    let given = given_to(t.values@, t.kernels@, s, v);
    assert(xs[0] == kind_of(t.values@[x as int]));
    assert(made(s, t.kernels@, (v, line, 0), own, xs, given, c, i) == value(
        t.values@,
        t.kernels@,
        s,
        x as int,
        c,
        reshaped(t.values@[x as int].shape@, t.values@[v].shape@, i),
    ));
    lemma_known(t, s, x as int, c, reshaped(t.values@[x as int].shape@, t.values@[v].shape@, i));
    lemma_moved(
        t,
        s,
        v,
        (x as int, c, reshaped(t.values@[x as int].shape@, t.values@[v].shape@, i)),
        c,
        i,
        Seq::empty(),
    );
}

/// Dimension `p` of the result is dimension `from[p]` of the operand.
pub proof fn lemma_transpose(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    from: Vec<u64>,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Transpose {
            x,
            from,
        }),
        t.values@[x as int].element == t.values@[v].element,
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == value(
            t.values@,
            t.kernels@,
            s,
            x as int,
            c,
            transposed(from@, i),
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
    assert(operands(line)[0] == x);
    lemma_known(t, s, x as int, c, transposed(from@, i));
    lemma_moved(t, s, v, (x as int, c, transposed(from@, i)), c, i, Seq::empty());
}

/// Repeated along the dimensions that the operand has not.
pub proof fn lemma_broadcast(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    to: Vec<u64>,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Broadcast { x, to }),
        t.values@[x as int].element == t.values@[v].element,
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == value(
            t.values@,
            t.kernels@,
            s,
            x as int,
            c,
            stretched(t.values@[x as int].shape@, to@, i),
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
    assert(operands(line)[0] == x);
    let (own, xs) = (kind_of(t.values@[v]), kinds_read(t.values@, v));
    let given = given_to(t.values@, t.kernels@, s, v);
    assert(xs[0] == kind_of(t.values@[x as int]));
    assert(made(s, t.kernels@, (v, line, 0), own, xs, given, c, i) == value(
        t.values@,
        t.kernels@,
        s,
        x as int,
        c,
        stretched(t.values@[x as int].shape@, to@, i),
    ));
    lemma_known(t, s, x as int, c, stretched(t.values@[x as int].shape@, to@, i));
    lemma_moved(
        t,
        s,
        v,
        (x as int, c, stretched(t.values@[x as int].shape@, to@, i)),
        c,
        i,
        Seq::empty(),
    );
}

/// From `starts` on.
pub proof fn lemma_slice(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    starts: Vec<u64>,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Slice { x, starts }),
        t.values@[x as int].element == t.values@[v].element,
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == value(
            t.values@,
            t.kernels@,
            s,
            x as int,
            c,
            moved(starts@, i),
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
    assert(operands(line)[0] == x);
    lemma_known(t, s, x as int, c, moved(starts@, i));
    lemma_moved(t, s, v, (x as int, c, moved(starts@, i)), c, i, Seq::empty());
}

/// One chip's part of what all have.
pub proof fn lemma_all_gather(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    dim: u64,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::AllGather { x, dim }),
        t.values@[x as int].element == t.values@[v].element,
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == value(
            t.values@,
            t.kernels@,
            s,
            x as int,
            i[dim as int] / (t.values@[x as int].shape@[dim as int] as int),
            i.update(dim as int, i[dim as int] % (t.values@[x as int].shape@[dim as int] as int)),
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
    assert(operands(line)[0] == x);
    let (own, xs) = (kind_of(t.values@[v]), kinds_read(t.values@, v));
    let given = given_to(t.values@, t.kernels@, s, v);
    assert(xs[0] == kind_of(t.values@[x as int]));
    assert(made(s, t.kernels@, (v, line, 0), own, xs, given, c, i) == value(
        t.values@,
        t.kernels@,
        s,
        x as int,
        i[dim as int] / (t.values@[x as int].shape@[dim as int] as int),
        i.update(dim as int, i[dim as int] % (t.values@[x as int].shape@[dim as int] as int)),
    ));
    lemma_known(
        t,
        s,
        x as int,
        i[dim as int] / (t.values@[x as int].shape@[dim as int] as int),
        i.update(dim as int, i[dim as int] % (t.values@[x as int].shape@[dim as int] as int)),
    );
    lemma_moved(
        t,
        s,
        v,
        (
            x as int,
            i[dim as int] / (t.values@[x as int].shape@[dim as int] as int),
            i.update(dim as int, i[dim as int] % (t.values@[x as int].shape@[dim as int] as int)),
        ),
        c,
        i,
        Seq::empty(),
    );
}

/// What one chip sends another. `own`: how long one chip's part is along `concat`; `piece`: how
/// long what it gives each other one is along `split`.
pub proof fn lemma_all_to_all(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    concat: u64,
    split: u64,
    (own, piece): (int, int),
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::AllToAll {
            x,
            concat,
            split,
        }),
        t.values@[x as int].element == t.values@[v].element,
        own == t.values@[v].shape@[concat as int] as int / (s.chips as int),
        piece == t.values@[x as int].shape@[split as int] as int / (s.chips as int),
    ensures
        x < v,
        ({
            let j = i.update(concat as int, i[concat as int] % own);
            value(t.values@, t.kernels@, s, v, c, i) == value(
                t.values@,
                t.kernels@,
                s,
                x as int,
                i[concat as int] / own,
                j.update(split as int, j[split as int] + c * piece),
            )
        }),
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
    assert(operands(line)[0] == x);
    let j = i.update(concat as int, i[concat as int] % own);
    let k = j.update(split as int, j[split as int] + c * piece);
    lemma_known(t, s, x as int, i[concat as int] / own, k);
    lemma_moved(t, s, v, (x as int, i[concat as int] / own, k), c, i, Seq::empty());
}

/// It lies in part `k` of what stands one behind the other, at `at` there. `lengths` are the
/// parts'.
pub proof fn lemma_concatenate(
    t: ProgramText,
    s: RunInputs,
    v: int,
    xs: Vec<usize>,
    dim: u64,
    lengths: Seq<int>,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Concatenate {
            xs,
            dim,
        }),
        lengths.len() == xs@.len(),
        forall|k: int|
            0 <= k < xs@.len() ==> #[trigger] lengths[k]
                == t.values@[xs@[k] as int].shape@[dim as int],
    ensures
        forall|k: int| 0 <= k < xs@.len() ==> #[trigger] xs@[k] < v,
        ({
            let (k, at) = part_of(lengths, i[dim as int]);
            0 <= k < xs@.len() && t.values@[xs@[k] as int].element == t.values@[v].element
                ==> value(t.values@, t.kernels@, s, v, c, i) == value(
                t.values@,
                t.kernels@,
                s,
                xs@[k] as int,
                c,
                i.update(dim as int, at),
            )
        }),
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
    let kinds = kinds_read(t.values@, v);
    assert(operands(line) == xs@);
    assert forall|k: int| 0 <= k < xs@.len() implies #[trigger] xs@[k] < v by {
        assert(operands(line)[k] < v);
    }
    assert forall|k: int| 0 <= k < xs@.len() implies kinds[k].shape[dim as int] as int
        == #[trigger] lengths[k] by {
        assert(operands(line)[k] < v);
    }
    assert(Seq::new(kinds.len(), |k: int| kinds[k].shape[dim as int] as int) =~= lengths);
    let (k, at) = part_of(lengths, i[dim as int]);
    if 0 <= k < xs@.len() && t.values@[xs@[k] as int].element == t.values@[v].element {
        let j = i.update(dim as int, at);
        assert(given_to(t.values@, t.kernels@, s, v)(k, c, j) == value(
            t.values@,
            t.kernels@,
            s,
            xs@[k] as int,
            c,
            j,
        ));
        lemma_known(t, s, xs@[k] as int, c, j);
        lemma_moved(t, s, v, (xs@[k] as int, c, j), c, i, Seq::empty());
    }
}

/// **A take.** `n` are the numbers that stand in `at` for it, `p` the place that they name, each
/// held inside its range.
pub proof fn lemma_take_rows(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    at: usize,
    (n, p): (Seq<int>, Seq<int>),
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::TakeRows { x, at }),
        t.values@[x as int].element == t.values@[v].element,
        n.len() == t.values@[at as int].shape@.last() && p.len() == n.len(),
        forall|a: int|
            0 <= a < n.len() ==> #[trigger] p[a] == clamped(
                n[a],
                t.values@[x as int].shape@[a] as int,
            ),
    ensures
        x < v && at < v,
        (forall|a: int|
            0 <= a < n.len() ==> #[trigger] value(
                t.values@,
                t.kernels@,
                s,
                at as int,
                c,
                i.take(t.values@[at as int].shape@.len() - 1).push(a),
            ) == ElementValue::Int(n[a])) ==> value(t.values@, t.kernels@, s, v, c, i) == value(
            t.values@,
            t.kernels@,
            s,
            x as int,
            c,
            p + i.skip(t.values@[at as int].shape@.len() - 1),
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
    assert(operands(line)[0] == x && operands(line)[1] == at);
    let (r, k) = (t.values@[at as int].shape@.len() - 1, t.values@[at as int].shape@.last() as nat);
    let given = given_to(t.values@, t.kernels@, s, v);
    if forall|a: int|
        0 <= a < n.len() ==> #[trigger] value(
            t.values@,
            t.kernels@,
            s,
            at as int,
            c,
            i.take(r).push(a),
        ) == ElementValue::Int(n[a]) {
        assert forall|a: int| 0 <= a < k implies #[trigger] given(1, c, i.take(r).push(a))
            == ElementValue::Int(n[a]) by {
            assert(value(t.values@, t.kernels@, s, at as int, c, i.take(r).push(a))
                == ElementValue::Int(n[a]));
        }
        reveal(held_inside);
        reveal(whole_of);
        let held = held_inside(given, c, t.values@[x as int].shape@, i.take(r), k);
        assert forall|a: int| 0 <= a < k implies held[a] == #[trigger] p[a] by {
            assert(given(1, c, i.take(r).push(a)) == ElementValue::Int(n[a]));
        }
        assert(held =~= p);
        lemma_known(t, s, x as int, c, p + i.skip(r));
        lemma_moved(t, s, v, (x as int, c, p + i.skip(r)), c, i, Seq::empty());
    }
}

/// A take along the last dimension: `n` is the number that stands in `at`.
pub proof fn lemma_take_along(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    at: usize,
    n: int,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::TakeAlong { x, at }),
        t.values@[x as int].element == t.values@[v].element,
    ensures
        x < v && at < v,
        value(t.values@, t.kernels@, s, at as int, c, i) == ElementValue::Int(n) ==> value(
            t.values@,
            t.kernels@,
            s,
            v,
            c,
            i,
        ) == value(
            t.values@,
            t.kernels@,
            s,
            x as int,
            c,
            i.drop_last().push(clamped(n, t.values@[x as int].shape@.last() as int)),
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
    assert(operands(line)[0] == x && operands(line)[1] == at);
    assert(given_to(t.values@, t.kernels@, s, v)(1, c, i) == value(
        t.values@,
        t.kernels@,
        s,
        at as int,
        c,
        i,
    ));
    if value(t.values@, t.kernels@, s, at as int, c, i) == ElementValue::Int(n) {
        let j = i.drop_last().push(clamped(n, t.values@[x as int].shape@.last() as int));
        lemma_known(t, s, x as int, c, j);
        lemma_moved(t, s, v, (x as int, c, j), c, i, Seq::empty());
    }
}

/// **A put.** `g` is what the three operands have: the old array, the list of places, the new rows.
pub proof fn lemma_put_rows(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    at: usize,
    new: usize,
    differ: bool,
    g: OperandElements,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::PutRows {
            x,
            at,
            new,
            differ,
        }),
        t.values@[x as int].element == t.values@[v].element && t.values@[new as int].element
            == t.values@[v].element,
        forall|d: int, j: Seq<int>| #[trigger]
            g(0, d, j) == value(t.values@, t.kernels@, s, x as int, d, j),
        forall|d: int, j: Seq<int>| #[trigger]
            g(1, d, j) == value(t.values@, t.kernels@, s, at as int, d, j),
        forall|d: int, j: Seq<int>| #[trigger]
            g(2, d, j) == value(t.values@, t.kernels@, s, new as int, d, j),
    ensures
        x < v && at < v && new < v,
        ({
            let (rows, k) = (
                t.values@[at as int].shape@[0] as int,
                t.values@[at as int].shape@[1] as nat,
            );
            let first = t.values@[x as int].shape@.take(k as int);
            all_whole(listed(g), c, rows, k) && (differ ==> forall|d: int|
                0 <= d < s.chips ==> #[trigger] all_differ(listed(g), d, rows, k)) && (!differ
                ==> one_at_most(slots_given(g, c, first), rows, place_in(first, i.take(k as int))))
                ==> value(t.values@, t.kernels@, s, v, c, i) == stored(
                slots_given(g, c, first),
                rows,
                old_rows(g, c, i),
                new_rows(g, c, i, k),
                place_in(first, i.take(k as int)),
            )
        }),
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
    assert(operands(line)[0] == x && operands(line)[1] == at && operands(line)[2] == new);
    let given = given_to(t.values@, t.kernels@, s, v);
    let (rows, k) = (t.values@[at as int].shape@[0] as int, t.values@[at as int].shape@[1] as nat);
    let first = t.values@[x as int].shape@.take(k as int);
    lemma_put_given(given, g, c, i, first, k);
    let n = stored(
        slots_given(g, c, first),
        rows,
        old_rows(g, c, i),
        new_rows(g, c, i, k),
        place_in(first, i.take(k as int)),
    );
    assert(fits(t.values@[v].element, n)) by {
        reveal(stored);
        reveal(old_rows);
        reveal(new_rows);
        let (target, to) = (slots_given(g, c, first), place_in(first, i.take(k as int)));
        if exists|u: int| stands_at(target, rows, u, to) {
            let u = choose|u: int| stands_at(target, rows, u, to);
            lemma_fits(t, s, new as int, c, seq![u] + i.skip(k as int));
        } else {
            lemma_fits(t, s, x as int, c, i);
        }
    }
    assert(!(n is Unknown)) by {
        reveal(fits);
        reveal(is_of_type);
    }
    lemma_run_gives(s, v, i, t.values@[v].element, false, n, Seq::empty());
}

/// A put goes by what its three operands have.
proof fn lemma_put_given(
    f: OperandElements,
    g: OperandElements,
    c: int,
    i: Seq<int>,
    first: Seq<u64>,
    k: nat,
)
    requires
        forall|d: int, j: Seq<int>| #[trigger] g(0, d, j) == f(0, d, j),
        forall|d: int, j: Seq<int>| #[trigger] g(1, d, j) == f(1, d, j),
        forall|d: int, j: Seq<int>| #[trigger] g(2, d, j) == f(2, d, j),
    ensures
        listed(f) == listed(g) && slots_given(f, c, first) == slots_given(g, c, first),
        old_rows(f, c, i) == old_rows(g, c, i) && new_rows(f, c, i, k) == new_rows(g, c, i, k),
{
    reveal(listed);
    reveal(slots_given);
    reveal(old_rows);
    reveal(new_rows);
    assert(listed(f) =~= listed(g));
    assert(slots_given(f, c, first) =~= slots_given(g, c, first));
    assert(old_rows(f, c, i) =~= old_rows(g, c, i));
    assert(new_rows(f, c, i, k) =~= new_rows(g, c, i, k));
}

} // verus!
