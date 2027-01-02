//! **The element at a point, and when two lines make the same of the same.** A point is the chip,
//! then the place. Here the runs are [`plain`]: nothing is rounded. Where nothing is known of a
//! whole number a run may have any, and [`whole_at`] says that none
//! of a line's is such a one.
#[cfg(verus_keep_ghost)]
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::steps::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// Element `p` of value `v`: on chip `p[0]`, at the place behind it.
pub(crate) open(crate) spec fn val(
    t: ProgramText,
    s: RunInputs,
    v: int,
    p: Seq<int>,
) -> ElementValue {
    value(t.values@, t.kernels@, s, v, p[0], p.skip(1))
}

/// **Nothing is rounded.** What the run names where nothing is known is its own affair.
pub(crate) open(crate) spec fn plain(s: RunInputs) -> bool {
    is_exact(s.meaning)
}

/// The run of a definition has the functions of the chips' run.
pub(crate) open(crate) spec fn runs_as(s: RunInputs, d: RunInputs) -> bool {
    s.meaning.of == d.meaning.of
}

/// **What the line of a value says at a point**, before the run makes an element of it: of a whole
/// number that its type does not have, the run names another.
#[verifier::opaque]
pub open spec fn says(t: ProgramText, s: RunInputs, v: int, p: Seq<int>) -> ElementValue {
    made(
        s,
        t.kernels@,
        line_of(t.values@, v),
        kind_of(t.values@[v]),
        kinds_read(t.values@, v),
        given_to(t.values@, t.kernels@, s, v),
        p[0],
        p.skip(1),
    )
}

/// The run has nothing to name: the number is a float, or one of the type.
pub(crate) open(crate) spec fn sure(e: Element, n: ElementValue) -> bool {
    is_float(e) || is_of_type(e, n)
}

/// What an exact run makes of a number that is sure.
pub(crate) open(crate) spec fn makes(e: Element, n: ElementValue) -> ElementValue {
    if is_float(e) {
        as_float(n)
    } else {
        n
    }
}

/// The numbers that stand for a take at `p`, by their place in the row.
pub(crate) open(crate) spec fn numbers_read(
    t: ProgramText,
    s: RunInputs,
    at: usize,
    p: Seq<int>,
) -> spec_fn(int) -> ElementValue {
    |a: int| val(t, s, at as int, number_at(p, t.values@[at as int].shape@.len() - 1, a))
}

/// The numbers by which the line of value `v` chooses what it reads are whole ones.
pub(crate) open(crate) spec fn chooses_whole(
    t: ProgramText,
    s: RunInputs,
    v: int,
    p: Seq<int>,
) -> bool {
    match t.values@[v].line {
        Line::Select(on, _, _) => val(t, s, on as int, p) is Int,
        Line::TakeRows { x, at } => forall|a: int|
            0 <= a < t.values@[at as int].shape@.last() ==> #[trigger] numbers_read(t, s, at, p)(
                a,
            ) is Int,
        Line::TakeAlong { at, .. } => val(t, s, at as int, p) is Int,
        Line::PutRows { x, at, new, differ } => put_known(
            list_of(t, s, at),
            (t.chips as int, p[0]),
            put_sizes(t, (x, at)),
            differ,
            row_place(put_sizes(t, (x, at)).1, p),
        ),
        _ => true,
    }
}

/// The line hands on what it reads, or has it from who starts the program. So a whole number there
/// is one of its type already.
pub(crate) open(crate) spec fn hands_on(line: Line) -> bool {
    match line {
        Line::Argument(_)
        | Line::Barrier(_)
        | Line::Transpose { .. }
        | Line::Broadcast { .. }
        | Line::Slice { .. }
        | Line::Reshape(_)
        | Line::Concatenate { .. }
        | Line::AllGather { .. }
        | Line::AllToAll { .. } => true,
        _ => false,
    }
}

/// The line makes a whole number or a truth of a float.
pub(crate) open(crate) spec fn made_of_a_float(t: ProgramText, v: int) -> bool {
    !is_float(t.values@[v].element) && match t.values@[v].line {
        Line::Compare(_, x, _) => is_float(t.values@[x as int].element),
        Line::Convert(x) => is_float(t.values@[x as int].element),
        _ => false,
    }
}

/// **The whole numbers of value `v` at `p` are known**: what its line says is in the type's range,
/// and what it chooses by is a whole number. So the run names none itself.
pub(crate) open(crate) spec fn whole_at(t: ProgramText, s: RunInputs, v: int, p: Seq<int>) -> bool {
    &&& hands_on(t.values@[v].line) || sure(t.values@[v].element, says(t, s, v, p))
    &&& chooses_whole(t, s, v, p)
}

pub(crate) proof fn lemma_makes(
    s: RunInputs,
    v: int,
    i: Seq<int>,
    e: Element,
    works: bool,
    n: ElementValue,
    enters: Seq<ElementValue>,
)
    requires
        plain(s) && sure(e, n),
    ensures
        run_gives(s, v, i, e, works, n, enters) == makes(e, n),
{
    reveal(run_gives);
    reveal(is_exact);
    reveal(said);
}

/// The two lines do the same, element by element, each of its own operands.
pub(crate) open(crate) spec fn same_work(a: Line, b: Line) -> bool {
    match (a, b) {
        (Line::Constant(m), Line::Constant(n)) => m == n,
        (Line::Convert(_), Line::Convert(_)) => true,
        (Line::IsFinite(_), Line::IsFinite(_)) => true,
        (Line::Unary(f, _), Line::Unary(g, _)) => f == g,
        (Line::Binary(f, _, _), Line::Binary(g, _, _)) => f == g,
        (Line::Compare(f, _, _), Line::Compare(g, _, _)) => f == g,
        (Line::Select(_, _, _), Line::Select(_, _, _)) => true,
        _ => false,
    }
}

/// Value `v` of `t` and value `n` of `d` have one type, and so have their operands, one by one.
pub(crate) open(crate) spec fn same_types(t: ProgramText, v: int, d: ProgramText, n: int) -> bool {
    let (xs, ys) = (operands(t.values@[v].line), operands(d.values@[n].line));
    &&& t.values@[v].element == d.values@[n].element && xs.len() == ys.len()
    &&& forall|k: int|
        0 <= k < xs.len() ==> #[trigger] t.values@[xs[k] as int].element
            == d.values@[ys[k] as int].element
}

/// The operands of the two lines are the same, each at its own point.
pub(crate) open(crate) spec fn same_given(
    (t, s, v, p): (ProgramText, RunInputs, int, Seq<int>),
    (d, sd, n, q): (ProgramText, RunInputs, int, Seq<int>),
) -> bool {
    let (xs, ys) = (operands(t.values@[v].line), operands(d.values@[n].line));
    forall|k: int|
        0 <= k < xs.len() ==> #[trigger] val(t, s, xs[k] as int, p) == val(d, sd, ys[k] as int, q)
}

/// What a line that works element by element says of its operands' elements.
#[verifier::opaque]
pub(crate) open(crate) spec fn work_of(
    m: Meaning,
    line: Line,
    e: Element,
    (a, b, c): (ElementValue, ElementValue, ElementValue),
) -> ElementValue {
    match line {
        Line::Constant(n) => constant_by(m.of, n, e),
        Line::Convert(_) => converted(a, e),
        Line::IsFinite(_) => truth(a is Real),
        Line::Unary(op, _) => one(m, op, e, a),
        Line::Binary(op, _, _) => two(op, e, a, b),
        Line::Compare(order, _, _) => compared(order, a, b),
        Line::Select(_, _, _) => chosen(a, b, c),
        _ => ElementValue::Unknown,
    }
}

/// The functions alone count, and not how a run rounds.
pub(crate) proof fn lemma_by_functions(
    (m, o): (Meaning, Meaning),
    (line, other): (Line, Line),
    e: Element,
    abc: (ElementValue, ElementValue, ElementValue),
)
    requires
        m.of == o.of && same_work(line, other),
    ensures
        work_of(m, line, e, abc) == work_of(o, other, e, abc),
{
    reveal(work_of);
    reveal(one);
    reveal(logarithm);
}

/// Operand `k` of a line at the same point; of one that is not there nothing.
pub(crate) open(crate) spec fn nth(
    t: ProgramText,
    s: RunInputs,
    v: int,
    p: Seq<int>,
    k: int,
) -> ElementValue {
    let xs = operands(t.values@[v].line);
    if k < xs.len() {
        val(t, s, xs[k] as int, p)
    } else {
        ElementValue::Unknown
    }
}

/// **A line is its work on its operands.**
pub(crate) proof fn lemma_work(t: ProgramText, s: RunInputs, v: int, p: Seq<int>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && plain(s),
        same_work(t.values@[v].line, t.values@[v].line),
    ensures
        ({
            let abc = (nth(t, s, v, p, 0), nth(t, s, v, p, 1), nth(t, s, v, p, 2));
            let (e, n) = (
                t.values@[v].element,
                work_of(s.meaning, t.values@[v].line, t.values@[v].element, abc),
            );
            &&& says(t, s, v, p) == n
            &&& whole_at(t, s, v, p) ==> val(t, s, v, p) == makes(e, n)
        }),
{
    let (c, i) = (p[0], p.skip(1));
    let xs = operands(t.values@[v].line);
    reveal(operands);
    lemma_value(t.values@, t.kernels@, s, v, c, i);
    reveal(ordered);
    assert(reads_back(t.values@, v));
    reveal(reads_back);
    reveal(line_of);
    reveal(kind_of);
    reveal(of_line);
    reveal(made);
    reveal(says);
    reveal(names_all);
    reveal(is_exact);
    reveal(work_of);
    reveal(chosen);
    reveal(said);
    reveal(is_of_type);
    reveal(as_float);
    if xs.len() > 0 {
        lemma_given(t.values@, t.kernels@, s, v, 0, c, i);
    }
    if xs.len() > 1 {
        lemma_given(t.values@, t.kernels@, s, v, 1, c, i);
        lemma_known(t, s, xs[1] as int, p);
    }
    if xs.len() > 2 {
        lemma_given(t.values@, t.kernels@, s, v, 2, c, i);
        lemma_known(t, s, xs[2] as int, p);
    }
    if let Line::Constant(n) = t.values@[v].line {
        reveal(constant_by);
        reveal(constant);
        reveal(truth);
    }
    reveal(truth);
}

/// Something is known of every element.
pub(crate) proof fn lemma_known(t: ProgramText, s: RunInputs, v: int, p: Seq<int>)
    requires
        0 <= v < t.values@.len(),
    ensures
        !(val(t, s, v, p) is Unknown) && is_of_type(t.values@[v].element, val(t, s, v, p)),
{
    lemma_of_its_type(t.values@, t.kernels@, s, v, p[0], p.skip(1));
    reveal(is_of_type);
}

/// Each operand is the other's, so the other's is its.
pub(crate) proof fn lemma_turned(
    (t, s, v, p): (ProgramText, RunInputs, int, Seq<int>),
    (d, sd, n, q): (ProgramText, RunInputs, int, Seq<int>),
)
    requires
        same_given((t, s, v, p), (d, sd, n, q)),
        operands(t.values@[v].line).len() == operands(d.values@[n].line).len(),
    ensures
        same_given((d, sd, n, q), (t, s, v, p)),
{
    let (xs, ys) = (operands(t.values@[v].line), operands(d.values@[n].line));
    assert forall|k: int| 0 <= k < ys.len() implies #[trigger] val(d, sd, ys[k] as int, q) == val(
        t,
        s,
        xs[k] as int,
        p,
    ) by {
        assert(val(t, s, xs[k] as int, p) == val(d, sd, ys[k] as int, q));
    }
}

/// **Lines that do the same make the same of the same.**
pub(crate) proof fn lemma_same_work(
    (t, s, v, p): (ProgramText, RunInputs, int, Seq<int>),
    (d, sd, n, q): (ProgramText, RunInputs, int, Seq<int>),
)
    requires
        ordered(t) && ordered(d) && 0 <= v < t.values@.len() && 0 <= n < d.values@.len(),
        plain(s) && plain(sd) && runs_as(s, sd) && whole_at(t, s, v, p),
        same_work(t.values@[v].line, d.values@[n].line) && same_types(t, v, d, n),
        same_given((t, s, v, p), (d, sd, n, q)),
    ensures
        val(t, s, v, p) == val(d, sd, n, q),
{
    lemma_work(t, s, v, p);
    lemma_work(d, sd, n, q);
    reveal(operands);
    let (xs, ys) = (operands(t.values@[v].line), operands(d.values@[n].line));
    if xs.len() > 0 {
        assert(val(t, s, xs[0] as int, p) == val(d, sd, ys[0] as int, q));
    }
    if xs.len() > 1 {
        assert(val(t, s, xs[1] as int, p) == val(d, sd, ys[1] as int, q));
    }
    if xs.len() > 2 {
        assert(val(t, s, xs[2] as int, p) == val(d, sd, ys[2] as int, q));
    }
    lemma_by_functions(
        (s.meaning, sd.meaning),
        (t.values@[v].line, d.values@[n].line),
        t.values@[v].element,
        (nth(t, s, v, p, 0), nth(t, s, v, p, 1), nth(t, s, v, p, 2)),
    );
}

/// A list of places, by the chip, the row, and which number of it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs alone use it"))]
pub(crate) type List = spec_fn(int, int, int) -> coral_tpu_program::number::ElementValue;

/// The list as the run has it.
pub(crate) open(crate) spec fn list_of(t: ProgramText, s: RunInputs, at: usize) -> List {
    |d: int, u: int, a: int| val(t, s, at as int, seq![d, u, a])
}

/// **The put says something at place `to`**: the numbers are whole, and no two rows are put there.
/// If the text promises that no two rows are the same, that holds on every chip.
#[verifier::opaque]
pub(crate) open(crate) spec fn put_known(
    list: List,
    (chips, c): (int, int),
    (rows, first): (int, Seq<u64>),
    differ: bool,
    to: int,
) -> bool {
    &&& forall|u: int, a: int|
        0 <= u < rows && 0 <= a < first.len() ==> (#[trigger] list(c, u, a)) is Int
    &&& differ ==> forall|d: int|
        0 <= d < chips ==> #[trigger] rows_differ(list, d, rows, first.len())
    &&& !differ ==> one_at_most(slot_of(list, c, first), rows, to)
}

/// The rows, and the dimensions of a place.
pub(crate) open(crate) spec fn put_sizes(t: ProgramText, (x, at): (usize, usize)) -> (
    int,
    Seq<u64>,
) {
    let list = t.values@[at as int].shape@;
    (list[0] as int, t.values@[x as int].shape@.take(list[1] as int))
}

/// The numbers of row `u` on chip `c`.
pub(crate) open(crate) spec fn row_named(list: List, c: int, u: int, k: nat) -> Seq<int> {
    Seq::new(k, |a: int| whole_of(list(c, u, a)))
}

/// The place of the row that the point `p` is in.
pub(crate) open(crate) spec fn row_place(first: Seq<u64>, p: Seq<int>) -> int {
    place_in(first, p.skip(1).take(first.len() as int))
}

/// No two rows of the list on chip `c` are the same.
#[verifier::opaque]
pub(crate) open(crate) spec fn rows_differ(list: List, c: int, rows: int, k: nat) -> bool {
    forall|u: int, w: int|
        0 <= u < w < rows ==> #[trigger] row_named(list, c, u, k) != #[trigger] row_named(
            list,
            c,
            w,
            k,
        )
}

/// Where each row is put, of the dimensions `first`.
pub(crate) open(crate) spec fn slot_of(list: List, c: int, first: Seq<u64>) -> spec_fn(int) -> int {
    |u: int| place_in(first, row_named(list, c, u, first.len()))
}

/// No number stands twice.
pub(crate) open(crate) spec fn differ(s: Seq<u64>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i] != s[j]
}

/// The point where the take at `p` reads number `a` of its place. `r` dimensions of the result are
/// those of the list.
pub(crate) open(crate) spec fn number_at(p: Seq<int>, r: int, a: int) -> Seq<int> {
    p.take(1 + r).push(a)
}

} // verus!
