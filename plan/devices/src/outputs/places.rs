//! Two ways in which a cell of an output lies in a write view that has another form
//! (`check_cell_in_write_unit`): the same place under other coordinate names (`check_cell_placed`),
//! its terms in any order, and one run of bytes without a gap (`check_cell_in_run`): a block, or
//! rows of blocks of any depth, each of which begins where the one before it ends
//! (`find_byte_run`). Both read the write's units, never its cells: the units are what a write
//! stores. Neither takes a stride term. A write with guards is taken in the first way alone, where
//! each of them follows from the output's (`guards`).
//!
//! The same place may be one that index words pick, such as row `to[r]` of a store: the words of
//! the two cells are then the same ones, one for one, each read at the same index under the same
//! names. A run takes no index word.
//!
//! Here the write's point is another one than the output's. So a bound is compared by `never_less`,
//! which holds at any two points, and never by its text: two bounds that both read `d0` in the same
//! words read another number each.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::question_mark,
    reason = "Verus reads the explicit match; `?` has no specification for Option here"
)]
#[cfg(verus_keep_ghost)]
use {
    super::{lemma_words_at, lies_in, never_less, number},
    crate::copy::meets::lemma_sum_concat,
    crate::devices::lemma_view_den,
    coral_math::index::lemma_row_digits,
    coral_plan_analysis::ranges::params_in,
    coral_plan_analysis::room::at_box,
    coral_plan_analysis::span,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_strictly_positive},
};
use super::{check_never_less, check_is_number};
use coral_plan_analysis::span::check_cell_within_span;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::kind_eq;
use coral_plan_analysis::ranges::Ivl;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

mod guards;

verus! {

// ---------------------------------------------------------------- A cell without index words
/// The cell's offset is a sum of its constant and its terms: no index word, no stride term.
spec fn plain(c: CellData) -> bool {
    c.offset.words@.len() == 0 && c.offset.linear.stride_terms@.len() == 0
}

/// `plain`, decided.
fn check_plain_cell(c: &CellData) -> (r: bool)
    ensures
        r == plain(*c),
{
    c.offset.words.is_empty() && c.offset.linear.stride_terms.is_empty()
}

/// Such a cell has the same address in every memory: its buffer's, and its offset further on.
proof fn lemma_plain_addr(c: CellData, m: Mem, args: Args, pt: Point)
    requires
        plain(c),
    ensures
        c.den().buffer == BufferId(c.buffer.0 as nat) && c.den().dtype.width == c.width,
        cell_addr(m, args, pt, c.den()) == match eval_linear(args, pt, c.offset.linear.den()) {
            Some(o) => if args.base.contains_key(BufferId(c.buffer.0 as nat)) {
                Some(addr_plus(args.base[BufferId(c.buffer.0 as nat)], o))
            } else {
                None
            },
            None => None,
        },
{
    let a = c.den().offset;
    assert(a.words.len() == 0 && a.linear == c.offset.linear.den());
    assert(sum_words(m, args, pt, a.words, 0) == Some(0int));
}

/// A byte of write unit `n` at a point where the view's guards hold is one that a write through the
/// view may store.
proof fn lemma_unit_byte(w: ViewData, n: int, m: Mem, args: Args, q: Point, x: Addr)
    requires
        0 <= n < w.write_units@.len() && guards_hold(m, args, q, affines_den(w.guards@)),
        in_box(args, q, w.rank as nat, linears_den(w.bounds@)) && cell_bytes(
            m,
            args,
            q,
            w.write_units@[n].den(),
        ).contains(x),
    ensures
        view_write_bytes(m, args, w.den()).contains(x),
{
    lemma_view_den(w);
    let v = w.den();
    assert(v.rank == w.rank && v.bounds == linears_den(w.bounds@)) by {
        reveal(ViewData::den);
    }
    assert(v.write_units[n] == w.write_units@[n].den());
    assert(point_ok(m, args, v, q));
    assert(cells_bytes(m, args, q, v.write_units).contains(x));
}

/// A point of output view `o` is in its box.
proof fn lemma_in_box(o: ViewData, m: Mem, args: Args, pt: Point)
    requires
        point_ok(m, args, o.den(), pt),
    ensures
        o.rank == o.bounds@.len() && in_box(args, pt, o.rank as nat, linears_den(o.bounds@))
            && at_box(args, pt, linears_den(o.bounds@)),
{
    assert(o.den().rank == o.rank && o.den().bounds == linears_den(o.bounds@)) by {
        reveal(ViewData::den);
    }
}

// ---------------------------------------------------------------- The same place under other names
/// The number 1.
spec fn one() -> Linear {
    Linear { constant: 1, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// Term `a` of the write is term `b` of the output, when the write's coordinate `e` is the output's
/// `names[e]`.
spec fn term_named(names: Seq<Option<usize>>, a: (i64, VarData), b: (i64, VarData)) -> bool {
    a.0 == b.0 && match (a.1, b.1) {
        (VarData::Param(x), VarData::Param(y)) => x.0 == y.0,
        (VarData::Dim(e), VarData::Dim(g)) => e < names.len() && (names[e as int] matches Some(n)
            && n == g),
        _ => false,
    }
}

/// The write's coordinate with bound `b` holds the output's coordinate `name`, or 0 where it has no
/// name.
spec fn coordinate_fits(ns: Seq<Ivl>, o: ViewData, name: Option<usize>, b: LinearData) -> bool {
    match name {
        Some(g) => g < o.bounds@.len() && never_less(ns, o.bounds@[g as int].den(), b.den()),
        None => never_less(ns, one(), b.den()),
    }
}

/// `b` is the terms of `l` in some order: as many, with one sum, or none, at every point.
#[verifier::opaque]
spec fn reordered(l: Seq<(i64, VarData)>, b: Seq<(i64, VarData)>) -> bool {
    b.len() == l.len() && forall|args: Args, pt: Point| #[trigger]
        total(args, pt, l) == total(args, pt, b)
}

/// The write's sum `a` is the output's `c`: one constant, no stride term, and each term one of
/// `c`'s under the names.
#[verifier::opaque]
spec fn linear_named(names: Seq<Option<usize>>, a: LinearData, c: LinearData) -> bool {
    &&& a.constant == c.constant && a.stride_terms@.len() == 0 && c.stride_terms@.len() == 0
    &&& exists|b: Seq<(i64, VarData)>| #[trigger]
        reordered(c.terms@, b) && b.len() == a.terms@.len() && forall|t: int|
            0 <= t < b.len() ==> term_named(names, #[trigger] a.terms@[t], b[t])
}

/// The write's index word `a` is the output's `c`: one factor, one buffer and one kind, read at one
/// index under the names.
spec fn word_named(names: Seq<Option<usize>>, a: (i64, WordData), c: (i64, WordData)) -> bool {
    a.0 == c.0 && a.1.buffer.0 == c.1.buffer.0 && a.1.kind.den() == c.1.kind.den() && linear_named(
        names,
        a.1.index,
        c.1.index,
    )
}

/// The write's index words `a` are the output's `c` under the names, one for one.
spec fn words_named(
    names: Seq<Option<usize>>,
    a: Seq<(i64, WordData)>,
    c: Seq<(i64, WordData)>,
) -> bool {
    a.len() == c.len() && forall|k: int|
        0 <= k < a.len() ==> word_named(names, #[trigger] a[k], c[k])
}

/// The write's sum `a` with its index words is the output's `c` under the names.
spec fn affine_named(names: Seq<Option<usize>>, a: AffineData, c: AffineData) -> bool {
    linear_named(names, a.linear, c.linear) && words_named(names, a.words@, c.words@)
}

/// The write's cell `u` is the output's `c` under the names.
spec fn cell_named(names: Seq<Option<usize>>, u: CellData, c: CellData) -> bool {
    u.buffer.0 == c.buffer.0 && u.width == c.width && affine_named(names, u.offset, c.offset)
}

/// Write unit `u` of `w` is cell `c` of output view `o`, when the write's coordinate `e` is the
/// output's `names[e]`, or 0 where it has no name, and each guard of the write follows from the
/// output's.
spec fn placed(
    ns: Seq<Ivl>,
    o: ViewData,
    c: CellData,
    w: ViewData,
    u: CellData,
    names: Seq<Option<usize>>,
) -> bool {
    &&& w.rank == w.bounds@.len() && names.len() == w.bounds@.len() && guards::guards_given(
        names,
        o.guards@,
        w.guards@,
    )
    &&& cell_named(names, u, c)
    &&& forall|e: int|
        0 <= e < names.len() ==> coordinate_fits(ns, o, #[trigger] names[e], w.bounds@[e])
}

/// Every name is a coordinate of point `pt`.
spec fn names_below(names: Seq<Option<usize>>, pt: Point) -> bool {
    forall|e: int| 0 <= e < names.len() ==> (#[trigger] names[e] matches Some(g) ==> g < pt.len())
}

/// The write's point for the output's.
spec fn named_point(names: Seq<Option<usize>>, pt: Point) -> Point {
    Seq::new(
        names.len(),
        |e: int|
            match names[e] {
                Some(g) => pt[g as int],
                None => 0,
            },
    )
}

/// The first `n` terms have one sum at the two points.
proof fn lemma_sums_named(
    names: Seq<Option<usize>>,
    a: Seq<(i64, VarData)>,
    b: Seq<(i64, VarData)>,
    args: Args,
    pt: Point,
    n: nat,
)
    requires
        a.len() == b.len() && n <= a.len() && names_below(names, pt),
        forall|t: int| 0 <= t < a.len() ==> term_named(names, #[trigger] a[t], b[t]),
    ensures
        sum_terms(args, named_point(names, pt), terms_den(a), n) == sum_terms(
            args,
            pt,
            terms_den(b),
            n,
        ),
    decreases n,
{
    if n > 0 {
        lemma_sums_named(names, a, b, args, pt, (n - 1) as nat);
        let (x, y) = (a[n - 1], b[n - 1]);
        assert(term_named(names, x, y));
        assert(terms_den(a)[n - 1] == (x.0 as int, x.1.den()) && terms_den(b)[n - 1] == (
            y.0 as int,
            y.1.den(),
        ));
        assert(var_val(args, named_point(names, pt), x.1.den()) == var_val(args, pt, y.1.den()));
    }
}

/// So the write's sum at its point is the output's at the output's.
proof fn lemma_linear_named(
    names: Seq<Option<usize>>,
    a: LinearData,
    c: LinearData,
    args: Args,
    pt: Point,
)
    requires
        linear_named(names, a, c) && names_below(names, pt),
    ensures
        eval_linear(args, named_point(names, pt), a.den()) == eval_linear(args, pt, c.den()),
{
    reveal(linear_named);
    let b = choose|b: Seq<(i64, VarData)>| #[trigger]
        reordered(c.terms@, b) && b.len() == a.terms@.len() && forall|t: int|
            0 <= t < b.len() ==> term_named(names, #[trigger] a.terms@[t], b[t]);
    lemma_sums_named(names, a.terms@, b, args, pt, b.len());
    assert(total(args, pt, c.terms@) == total(args, pt, b)) by {
        reveal(reordered);
    }
    assert(a.den().terms == terms_den(a.terms@) && c.den().terms == terms_den(c.terms@));
    assert(a.den().stride_terms.len() == 0 && c.den().stride_terms.len() == 0);
}

/// The index words `ws`, denoted.
spec fn words_den(ws: Seq<(i64, WordData)>) -> Seq<(int, Word)> {
    ws.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den()))
}

/// The first `n` index words have one sum at the two points, in one memory.
proof fn lemma_words_named(
    names: Seq<Option<usize>>,
    a: Seq<(i64, WordData)>,
    c: Seq<(i64, WordData)>,
    at: (Mem, Args, Point),
    n: nat,
)
    requires
        words_named(names, a, c) && names_below(names, at.2) && n <= a.len(),
    ensures
        sum_words(at.0, at.1, named_point(names, at.2), words_den(a), n) == sum_words(
            at.0,
            at.1,
            at.2,
            words_den(c),
            n,
        ),
    decreases n,
{
    if n > 0 {
        lemma_words_named(names, a, c, at, (n - 1) as nat);
        let (x, y) = (a[n - 1], c[n - 1]);
        assert(word_named(names, x, y));
        assert(words_den(a)[n - 1] == (x.0 as int, x.1.den()) && words_den(c)[n - 1] == (
            y.0 as int,
            y.1.den(),
        ));
        lemma_linear_named(names, x.1.index, y.1.index, at.1, at.2);
    }
}

/// So the two sums with their words have one value, in one memory.
proof fn lemma_affine_named(
    names: Seq<Option<usize>>,
    a: AffineData,
    c: AffineData,
    at: (Mem, Args, Point),
)
    requires
        affine_named(names, a, c) && names_below(names, at.2),
    ensures
        eval_affine(at.0, at.1, named_point(names, at.2), a.den()) == eval_affine(
            at.0,
            at.1,
            at.2,
            c.den(),
        ),
{
    lemma_linear_named(names, a.linear, c.linear, at.1, at.2);
    lemma_words_named(names, a.words@, c.words@, at, a.words@.len());
    assert(a.den().words == words_den(a.words@) && c.den().words == words_den(c.words@));
}

/// **The two cells have the same bytes**, in one memory.
proof fn lemma_cell_named(
    names: Seq<Option<usize>>,
    u: CellData,
    c: CellData,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        cell_named(names, u, c) && names_below(names, pt),
    ensures
        cell_bytes(m, args, named_point(names, pt), u.den()) == cell_bytes(m, args, pt, c.den()),
{
    lemma_affine_named(names, u.offset, c.offset, (m, args, pt));
}

/// The write's point is in its box. `at`: the arguments and the output's point.
proof fn lemma_named_in_box(
    ns: Seq<Ivl>,
    o: ViewData,
    w: ViewData,
    names: Seq<Option<usize>>,
    at: (Args, Point),
)
    requires
        w.rank == w.bounds@.len() && names.len() == w.bounds@.len() && params_in(at.0, ns),
        forall|e: int|
            0 <= e < names.len() ==> coordinate_fits(ns, o, #[trigger] names[e], w.bounds@[e]),
        in_box(at.0, at.1, o.rank as nat, linears_den(o.bounds@)),
    ensures
        in_box(at.0, named_point(names, at.1), w.rank as nat, linears_den(w.bounds@)),
{
    let (args, pt) = at;
    let q = named_point(names, pt);
    let bs = linears_den(w.bounds@);
    assert forall|e: int| #![trigger eval_linear(args, q, bs[e])] 0 <= e < w.rank implies (
    eval_linear(args, q, bs[e]) matches Some(b) && 0 <= q[e] < b) by {
        assert(bs[e] == w.bounds@[e].den());
        assert(coordinate_fits(ns, o, names[e], w.bounds@[e]));
        reveal(never_less);
        match names[e] {
            Some(g) => {
                assert(linears_den(o.bounds@)[g as int] == o.bounds@[g as int].den());
                assert(eval_linear(args, pt, linears_den(o.bounds@)[g as int]) matches Some(b) && 0
                    <= pt[g as int] < b);
            },
            None => {
                assert(eval_linear(args, pt, one()) == Some(1int));
            },
        }
    }
}

/// **The output's cell is a write unit at another point of the write.** `c`: the cell's number in
/// the output, whose own index words are the ones that read the same in both memories.
proof fn lemma_placed(
    ns: Seq<Ivl>,
    o: ViewData,
    c: int,
    w: ViewData,
    n: int,
    names: Seq<Option<usize>>,
)
    requires
        0 <= c < o.cells@.len() && 0 <= n < w.write_units@.len() && placed(
            ns,
            o,
            o.cells@[c],
            w,
            w.write_units@[n],
            names,
        ),
    ensures
        lies_in(ns, o, o.cells@[c], w),
{
    reveal(lies_in);
    let u = w.write_units@[n];
    let s = o.cells@[c].den();
    lemma_view_den(o);
    assert(o.den().cells[c] == s);
    assert forall|args: Args, m: Mem, end: Mem, pt: Point, x: Addr|
        #![trigger params_in(args, ns), agree_on(m, end, view_index_words(args, o.den())), point_ok(end, args, o.den(), pt), cell_bytes(end, args, pt, s).contains(x)]
        params_in(args, ns) && agree_on(m, end, view_index_words(args, o.den())) && point_ok(
            end,
            args,
            o.den(),
            pt,
        ) && cell_bytes(end, args, pt, s).contains(x) implies view_write_bytes(
        m,
        args,
        w.den(),
    ).contains(x) by {
        lemma_in_box(o, end, args, pt);
        lemma_named_in_box(ns, o, w, names, (args, pt));
        assert(names_below(names, pt)) by {
            assert forall|e: int| 0 <= e < names.len() implies (#[trigger] names[e] matches Some(g)
                ==> g < pt.len()) by {
                assert(coordinate_fits(ns, o, names[e], w.bounds@[e]));
            }
        }
        lemma_words_at(o.den(), args, m, end, pt);
        assert(cell_bytes(m, args, pt, o.den().cells[c]).contains(x));
        lemma_cell_named(names, u, o.cells@[c], m, args, pt);
        assert(guards_hold(m, args, pt, affines_den(o.guards@)));
        guards::lemma_guards_given(names, o.guards@, w.guards@, (m, args, pt));
        lemma_unit_byte(w, n, m, args, named_point(names, pt), x);
    }
}

// ---------------------------------------------------------------- The terms of an offset in
// another order
/// The terms `ts`, denoted.
spec fn terms_den(ts: Seq<(i64, VarData)>) -> Seq<(int, Var)> {
    ts.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den()))
}

/// The sum of all of `ts`.
spec fn total(args: Args, pt: Point, ts: Seq<(i64, VarData)>) -> Option<int> {
    sum_terms(args, pt, terms_den(ts), ts.len())
}

/// The sum, if both have a value.
spec fn plus(a: Option<int>, b: Option<int>) -> Option<int> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x + y),
        _ => None,
    }
}

/// One term's value.
spec fn term_val(args: Args, pt: Point, t: (i64, VarData)) -> Option<int> {
    match var_val(args, pt, t.1.den()) {
        Some(x) => Some(t.0 * x),
        None => None,
    }
}

/// Lists that begin with the same `n` terms have one sum over them.
proof fn lemma_sum_same(
    args: Args,
    pt: Point,
    a: Seq<(i64, VarData)>,
    b: Seq<(i64, VarData)>,
    n: nat,
)
    requires
        n <= a.len() && n <= b.len(),
        forall|t: int| 0 <= t < n ==> a[t] == b[t],
    ensures
        sum_terms(args, pt, terms_den(a), n) == sum_terms(args, pt, terms_den(b), n),
    decreases n,
{
    if n > 0 {
        lemma_sum_same(args, pt, a, b, (n - 1) as nat);
        assert(terms_den(a)[n - 1] == terms_den(b)[n - 1]);
    }
}

/// A term more at the end adds its value.
proof fn lemma_total_push(args: Args, pt: Point, ts: Seq<(i64, VarData)>, x: (i64, VarData))
    ensures
        total(args, pt, ts.push(x)) == plus(total(args, pt, ts), term_val(args, pt, x)),
{
    let more = ts.push(x);
    lemma_sum_same(args, pt, more, ts, ts.len());
    assert(terms_den(more)[ts.len() as int] == (x.0 as int, x.1.den()));
}

/// A term taken out takes its value with it.
proof fn lemma_sum_remove(args: Args, pt: Point, ts: Seq<(i64, VarData)>, k: int, n: nat)
    requires
        0 <= k < n <= ts.len(),
    ensures
        sum_terms(args, pt, terms_den(ts), n) == plus(
            sum_terms(args, pt, terms_den(ts.remove(k)), (n - 1) as nat),
            term_val(args, pt, ts[k]),
        ),
    decreases n,
{
    let less = ts.remove(k);
    let last = ts[n - 1];
    assert(terms_den(ts)[n - 1] == (last.0 as int, last.1.den()));
    if n - 1 == k {
        lemma_sum_same(args, pt, less, ts, k as nat);
    } else {
        lemma_sum_remove(args, pt, ts, k, (n - 1) as nat);
        assert(less[n - 2] == last);
        assert(terms_den(less)[n - 2] == (last.0 as int, last.1.den()));
    }
}

/// `taken` and `left` together are the terms of `l`.
#[verifier::opaque]
spec fn split_terms(
    l: Seq<(i64, VarData)>,
    taken: Seq<(i64, VarData)>,
    left: Seq<(i64, VarData)>,
) -> bool {
    &&& taken.len() + left.len() == l.len()
    &&& forall|args: Args, pt: Point| #[trigger]
        total(args, pt, l) == plus(total(args, pt, taken), total(args, pt, left))
}

/// Term `k` goes from the ones left to the end of the ones taken.
proof fn lemma_take(
    l: Seq<(i64, VarData)>,
    taken: Seq<(i64, VarData)>,
    left: Seq<(i64, VarData)>,
    k: int,
)
    requires
        split_terms(l, taken, left) && 0 <= k < left.len(),
    ensures
        split_terms(l, taken.push(left[k]), left.remove(k)),
{
    reveal(split_terms);
    assert forall|args: Args, pt: Point| #[trigger]
        total(args, pt, l) == plus(
            total(args, pt, taken.push(left[k])),
            total(args, pt, left.remove(k)),
        ) by {
        lemma_total_push(args, pt, taken, left[k]);
        lemma_sum_remove(args, pt, left, k, left.len());
    }
}

/// Once none is left, the ones taken are all of them.
proof fn lemma_taken_all(
    l: Seq<(i64, VarData)>,
    taken: Seq<(i64, VarData)>,
    left: Seq<(i64, VarData)>,
)
    requires
        split_terms(l, taken, left) && left.len() == 0,
    ensures
        reordered(l, taken),
{
    reveal(split_terms);
    reveal(reordered);
    assert forall|args: Args, pt: Point| #[trigger]
        total(args, pt, l) == total(args, pt, taken) by {
        assert(total(args, pt, l) == plus(total(args, pt, taken), total(args, pt, left)));
        assert(total(args, pt, left) == Some(0int));
    }
}

/// `new` has every name that `old` has.
spec fn more_names(old: Seq<Option<usize>>, new: Seq<Option<usize>>) -> bool {
    old.len() == new.len() && forall|e: int|
        0 <= e < old.len() && old[e] is Some ==> #[trigger] new[e] == old[e]
}

/// A sum keeps its names when others get one.
proof fn lemma_linear_more(
    old: Seq<Option<usize>>,
    new: Seq<Option<usize>>,
    a: LinearData,
    c: LinearData,
)
    requires
        linear_named(old, a, c) && more_names(old, new),
    ensures
        linear_named(new, a, c),
{
    reveal(linear_named);
    let b = choose|b: Seq<(i64, VarData)>| #[trigger]
        reordered(c.terms@, b) && b.len() == a.terms@.len() && forall|t: int|
            0 <= t < b.len() ==> term_named(old, #[trigger] a.terms@[t], b[t]);
    assert forall|t: int| 0 <= t < b.len() implies term_named(
        new,
        #[trigger] a.terms@[t],
        b[t],
    ) by {
        assert(term_named(old, a.terms@[t], b[t]));
    }
}

/// A copy of a term.
fn copy_term(t: &(i64, VarData)) -> (r: (i64, VarData))
    ensures
        r == *t,
{
    (
        t.0,
        match &t.1 {
            VarData::Dim(x) => VarData::Dim(*x),
            VarData::Param(p) => VarData::Param(ParamIx(p.0)),
            VarData::ItemDiv(x) => VarData::ItemDiv(*x),
            VarData::ItemMod(x) => VarData::ItemMod(*x),
        },
    )
}

/// The write's variable `a` can be the output's `b`: the same parameter, or a coordinate that has
/// no name yet or this one.
fn check_variables_can_match(
    names: &Vec<Option<usize>>,
    a: &VarData,
    b: &VarData,
    rank: usize,
) -> (r: bool)
    ensures
        r ==> match (*a, *b) {
            (VarData::Param(x), VarData::Param(y)) => x.0 == y.0,
            (VarData::Dim(e), VarData::Dim(g)) => e < names@.len() && g < rank && (
            names@[e as int] matches Some(h) ==> h == g),
            _ => false,
        },
{
    match (a, b) {
        (VarData::Param(x), VarData::Param(y)) => x.0 == y.0,
        (VarData::Dim(e), VarData::Dim(g)) => {
            if *e >= names.len() as u64 || *g >= rank as u64 {
                return false;
            }
            match names[*e as usize] {
                Some(h) => h == *g as usize,
                None => true,
            }
        },
        _ => false,
    }
}

/// The output's coordinate `b` stays below the bound of the write's coordinate `a`. Asked before a
/// name is given, so that of two terms with one step the one that fits is taken; the proof rests on
/// the look at every name at the end.
fn check_coordinate_bound_fits(
    ns: &Vec<Ivl>,
    o: &ViewData,
    w: &ViewData,
    a: &VarData,
    b: &VarData,
) -> bool {
    match (a, b) {
        (VarData::Dim(e), VarData::Dim(g)) => {
            *e < w.bounds.len() as u64 && *g < o.bounds.len() as u64 && check_never_less(
                ns,
                &o.bounds[*g as usize],
                &w.bounds[*e as usize],
            )
        },
        _ => true,
    }
}

/// **The write's sum `a` is the output's `c` once each coordinate of the write is taken as one of
/// the output's.** The output's terms may stand in another order: each term of `a` takes the first
/// one left that it can be. A coordinate without a name gets one here; one that has a name keeps
/// it.
fn check_linear_named(
    ns: &Vec<Ivl>,
    o: &ViewData,
    w: &ViewData,
    names: &mut Vec<Option<usize>>,
    a: &LinearData,
    c: &LinearData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        more_names(old(names)@, final(names)@),
        ok ==> linear_named(final(names)@, *a, *c),
{
    if a.constant != c.constant || a.terms.len() != c.terms.len() || !a.stride_terms.is_empty()
        || !c.stride_terms.is_empty() {
        return false;
    }
    let mut left: Vec<(i64, VarData)> = Vec::new();
    while left.len() < c.terms.len()
        invariant
            left@.len() <= c.terms@.len(),
            forall|x: int| 0 <= x < left@.len() ==> #[trigger] left@[x] == c.terms@[x],
        decreases c.terms@.len() - left@.len(),
    {
        left.push(copy_term(&c.terms[left.len()]));
    }
    let ghost first = names@;
    let ghost mut taken: Seq<(i64, VarData)> = Seq::empty();
    proof {
        assert(left@ =~= c.terms@);
        reveal(split_terms);
        assert forall|args: Args, pt: Point| #[trigger]
            total(args, pt, c.terms@) == plus(total(args, pt, taken), total(args, pt, left@)) by {
            assert(total(args, pt, taken) == Some(0int));
        }
    }
    // The two lengths as machine words: a coordinate below one keeps its number when it becomes an
    // index.
    let (rank, size) = (o.bounds.len(), names.len());
    let mut t: usize = 0;
    while t < a.terms.len()
        invariant
            size == names@.len() && first == old(names)@ && more_names(first, names@),
            t <= a.terms@.len() && a.terms@.len() == c.terms@.len(),
            taken.len() == t && left@.len() == c.terms@.len() - t && split_terms(
                c.terms@,
                taken,
                left@,
            ),
            forall|x: int| 0 <= x < t ==> term_named(names@, #[trigger] a.terms@[x], taken[x]),
        decreases a.terms@.len() - t,
    {
        let x = &a.terms[t];
        let mut k: usize = 0;
        while k < left.len()
            invariant_except_break
                k <= left@.len() && names@.len() == size,
            ensures
                k < left@.len() ==> x.0 == left@[k as int].0 && match (x.1, left@[k as int].1) {
                    (VarData::Param(p), VarData::Param(q)) => p.0 == q.0,
                    (VarData::Dim(e), VarData::Dim(g)) => e < names@.len() && e < size && g < rank
                        && (names@[e as int] matches Some(h) ==> h == g),
                    _ => false,
                },
            decreases left@.len() - k,
        {
            count(steps, 1);
            let y = &left[k];
            if x.0 != y.0 || !check_variables_can_match(names, &x.1, &y.1, rank)
                || !check_coordinate_bound_fits(ns, o, w, &x.1, &y.1) {
                k += 1;
            } else {
                break;
            }
        }
        if k >= left.len() {
            return false;
        }
        proof {
            lemma_take(c.terms@, taken, left@, k as int);
        }
        let ghost (was, before) = (names@, taken);
        let y = left.remove(k);
        if let (VarData::Dim(e), VarData::Dim(g)) = (&x.1, &y.1) {
            let (e, g) = (*e as usize, *g as usize);
            names.set(e, Some(g));
        }
        proof {
            taken = taken.push(y);
            assert(more_names(was, names@));
            assert(term_named(names@, a.terms@[t as int], taken[t as int]));
            assert forall|i: int| 0 <= i < t implies term_named(
                names@,
                #[trigger] a.terms@[i],
                taken[i],
            ) by {
                assert(term_named(was, a.terms@[i], before[i]) && taken[i] == before[i]);
            }
        }
        t += 1;
    }
    proof {
        lemma_taken_all(c.terms@, taken, left@);
        reveal(linear_named);
        assert(reordered(c.terms@, taken));
    }
    true
}

/// The write's index words `us` from number `from` on are the output's `cs` under the names, as
/// many as there are of these. `views`: the output's and the write's.
fn check_words_named(
    ns: &Vec<Ivl>,
    views: (&ViewData, &ViewData),
    names: &mut Vec<Option<usize>>,
    us: &Vec<(i64, WordData)>,
    from: usize,
    cs: &Vec<(i64, WordData)>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        from + cs@.len() <= us@.len(),
    ensures
        more_names(old(names)@, final(names)@),
        ok ==> forall|x: int|
            from <= x < from + cs@.len() ==> word_named(
                final(names)@,
                #[trigger] us@[x],
                cs@[x - from],
            ),
{
    let (o, w) = views;
    let ghost first = names@;
    // As a machine word: no number of a word of `us` is past it.
    let all = us.len();
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            all == us@.len() && k <= cs@.len() && from + cs@.len() <= us@.len() && first == old(
                names,
            )@ && more_names(first, names@),
            forall|x: int|
                from <= x < from + k ==> word_named(names@, #[trigger] us@[x], cs@[x - from]),
        decreases cs@.len() - k,
    {
        let (a, b) = (&us[from + k], &cs[k]);
        if a.0 != b.0 || a.1.buffer.0 != b.1.buffer.0 || !kind_eq(&a.1.kind, &b.1.kind) {
            return false;
        }
        let ghost was = names@;
        if !check_linear_named(ns, o, w, names, &a.1.index, &b.1.index, steps) {
            return false;
        }
        proof {
            assert forall|x: int| from <= x < from + k implies word_named(
                names@,
                #[trigger] us@[x],
                cs@[x - from],
            ) by {
                assert(word_named(was, us@[x], cs@[x - from]));
                lemma_linear_more(was, names@, us@[x].1.index, cs@[x - from].1.index);
            }
        }
        k += 1;
    }
    true
}

/// `affine_named`, decided: the index words first, since a word's index has few terms and leaves
/// the least to choose. `views`: the output's and the write's.
fn check_affine_named(
    ns: &Vec<Ivl>,
    views: (&ViewData, &ViewData),
    names: &mut Vec<Option<usize>>,
    a: &AffineData,
    c: &AffineData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        more_names(old(names)@, final(names)@),
        ok ==> affine_named(final(names)@, *a, *c),
{
    if a.words.len() != c.words.len() || !check_words_named(
        ns,
        views,
        names,
        &a.words,
        0,
        &c.words,
        steps,
    ) {
        return false;
    }
    let ghost was = names@;
    let (o, w) = views;
    if !check_linear_named(ns, o, w, names, &a.linear, &c.linear, steps) {
        return false;
    }
    proof {
        lemma_words_more(was, names@, a.words@, c.words@);
    }
    true
}

/// Index words keep their names when others get one.
proof fn lemma_words_more(
    old: Seq<Option<usize>>,
    new: Seq<Option<usize>>,
    a: Seq<(i64, WordData)>,
    c: Seq<(i64, WordData)>,
)
    requires
        words_named(old, a, c) && more_names(old, new),
    ensures
        words_named(new, a, c),
{
    assert forall|x: int| 0 <= x < a.len() implies word_named(new, #[trigger] a[x], c[x]) by {
        assert(word_named(old, a[x], c[x]));
        lemma_linear_more(old, new, a[x].1.index, c[x].1.index);
    }
}

/// **The same place under other names**: write unit `n` of `w` is cell `i` of output view `o` when
/// each coordinate of the write is taken as one of the output's. A coordinate of the write that no
/// term reads is taken at 0, and one of the output that no term reads names nothing. The guards of
/// the write come last, under the names that the cell gave.
fn check_cell_placed(
    ns: &Vec<Ivl>,
    o: &ViewData,
    i: usize,
    w: &ViewData,
    n: usize,
    steps: &mut u64,
) -> (ok: bool)
    requires
        i < o.cells@.len() && n < w.write_units@.len(),
    ensures
        ok ==> lies_in(ns@, *o, o.cells@[i as int], *w),
{
    let (u, c) = (&w.write_units[n], &o.cells[i]);
    if w.rank != w.bounds.len() as u64 || u.buffer.0 != c.buffer.0 || u.width != c.width {
        return false;
    }
    let mut names: Vec<Option<usize>> = Vec::new();
    while names.len() < w.bounds.len()
        invariant
            names@.len() <= w.bounds@.len(),
        decreases w.bounds@.len() - names@.len(),
    {
        names.push(None);
    }
    if !check_affine_named(ns, (o, w), &mut names, &u.offset, &c.offset, steps) {
        return false;
    }
    let first = LinearData { constant: 1, terms: Vec::new(), stride_terms: Vec::new() };
    assert(first.den().terms =~= one().terms && first.den().stride_terms =~= one().stride_terms);
    let mut e: usize = 0;
    while e < names.len()
        invariant
            names@.len() == w.bounds@.len() && first.den() == one(),
            forall|x: int|
                0 <= x < e ==> coordinate_fits(ns@, *o, #[trigger] names@[x], w.bounds@[x]),
        decreases names@.len() - e,
    {
        let fits = match names[e] {
            Some(g) => g < o.bounds.len() && check_never_less(ns, &o.bounds[g], &w.bounds[e]),
            None => check_never_less(ns, &first, &w.bounds[e]),
        };
        if !fits {
            return false;
        }
        e += 1;
    }
    if !guards::check_guards_given(ns, (o, w), &names, steps) {
        return false;
    }
    proof {
        lemma_placed(ns@, *o, i as int, *w, n as int, names@);
    }
    true
}

// ---------------------------------------------------------------- One run of bytes
/// Where a run begins, which bound of the write counts its rows (none: it is one row), and how many
/// bytes a row has.
struct ByteRun {
    first: LinearData,
    row_count_coordinate: Option<usize>,
    row_bytes: i64,
}

/// The value of an offset that no coordinate changes.
spec fn value_of(args: Args, l: Linear) -> int {
    eval_linear(args, Seq::empty(), l)->Some_0
}

/// `l` has one value at every point, at every argument in `ns`.
proof fn lemma_one_value(ns: Seq<Ivl>, l: Linear, args: Args, q: Point)
    requires
        never_less(ns, l, l) && params_in(args, ns),
    ensures
        eval_linear(args, q, l) == Some(value_of(args, l)),
{
    reveal(never_less);
    let none: Point = Seq::empty();
    assert(eval_linear(args, none, l) is Some && eval_linear(args, q, l) is Some);
}

/// **Every byte of the run is one that `w` may write**: the `row * rows` bytes from `first` on, in
/// buffer `b`, from any memory.
#[verifier::opaque]
spec fn filled(
    ns: Seq<Ivl>,
    w: ViewData,
    b: BufferIx,
    first: Linear,
    rows: Linear,
    row: int,
) -> bool {
    forall|args: Args, m: Mem, i: int|
        #![trigger params_in(args, ns), view_write_bytes(m, args, w.den()), addr_plus(args.base[BufferId(b.0 as nat)], value_of(args, first) + i)]
        params_in(args, ns) && 0 <= i < row * value_of(args, rows) && args.base.contains_key(
            BufferId(b.0 as nat),
        ) ==> view_write_bytes(m, args, w.den()).contains(
            addr_plus(args.base[BufferId(b.0 as nat)], value_of(args, first) + i),
        )
}

// ---------------------------------------------------------------- How a write fills a run
/// Each term reads a parameter or one of `rank` coordinates, and no two read the same coordinate.
spec fn dims_once(ts: Seq<(i64, VarData)>, rank: nat) -> bool {
    &&& forall|t: int|
        0 <= t < ts.len() ==> ((#[trigger] ts[t]).1 is Param || (ts[t].1 matches VarData::Dim(e)
            && e < rank))
    &&& forall|s: int, t: int|
        0 <= s < t < ts.len() && (#[trigger] ts[s]).1 is Dim && (#[trigger] ts[t]).1 is Dim
            ==> ts[s].1->Dim_0 != ts[t].1->Dim_0
}

/// `dims_once`, decided.
fn check_dims_once(ts: &Vec<(i64, VarData)>, rank: usize) -> (r: bool)
    ensures
        r ==> dims_once(ts@, rank as nat),
{
    let mut t: usize = 0;
    while t < ts.len()
        invariant
            forall|x: int|
                0 <= x < t ==> ((#[trigger] ts@[x]).1 is Param || (ts@[x].1 matches VarData::Dim(e)
                    && e < rank)),
            forall|x: int, y: int|
                0 <= x < y < t && (#[trigger] ts@[x]).1 is Dim && (#[trigger] ts@[y]).1 is Dim
                    ==> ts@[x].1->Dim_0 != ts@[y].1->Dim_0,
        decreases ts@.len() - t,
    {
        match &ts[t].1 {
            VarData::Param(_) => {},
            VarData::Dim(e) => {
                if *e >= rank as u64 {
                    return false;
                }
                let mut s: usize = 0;
                while s < t
                    invariant
                        s <= t < ts@.len() && ts@[t as int].1 == VarData::Dim(*e),
                        forall|x: int|
                            0 <= x < s && (#[trigger] ts@[x]).1 is Dim ==> ts@[x].1->Dim_0 != *e,
                    decreases t - s,
                {
                    if let VarData::Dim(g) = &ts[s].1 {
                        if *g == *e {
                            return false;
                        }
                    }
                    s += 1;
                }
            },
            _ => return false,
        }
        t += 1;
    }
    true
}

/// The parameters' terms among the first `n`.
spec fn params_among(ts: Seq<(i64, VarData)>, n: nat) -> Seq<(i64, VarData)>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else if ts[n - 1].1 is Param {
        params_among(ts, (n - 1) as nat).push(ts[n - 1])
    } else {
        params_among(ts, (n - 1) as nat)
    }
}

/// The offset without its coordinates, as data: where the run begins.
fn drop_dimension_terms(l: &LinearData) -> (r: LinearData)
    ensures
        r.constant == l.constant && r.stride_terms@.len() == 0 && r.terms@ == params_among(
            l.terms@,
            l.terms@.len(),
        ),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len() && terms@ == params_among(l.terms@, t as nat),
        decreases l.terms@.len() - t,
    {
        if let VarData::Param(_) = &l.terms[t].1 {
            terms.push(copy_term(&l.terms[t]));
        }
        t += 1;
    }
    LinearData { constant: l.constant, terms, stride_terms: Vec::new() }
}

/// Where every coordinate is 0, the sum is that of the parameters' terms, which is the same at
/// every point.
proof fn lemma_sum_at_zero(args: Args, ts: Seq<(i64, VarData)>, zero: Point, pt: Point, n: nat)
    requires
        n <= ts.len() && dims_once(ts, zero.len()) && forall|d: int|
            0 <= d < zero.len() ==> #[trigger] zero[d] == 0,
    ensures
        sum_terms(args, zero, terms_den(ts), n) == total(args, pt, params_among(ts, n)),
    decreases n,
{
    if n > 0 {
        lemma_sum_at_zero(args, ts, zero, pt, (n - 1) as nat);
        let t = ts[n - 1];
        assert(terms_den(ts)[n - 1] == (t.0 as int, t.1.den()));
        if t.1 is Param {
            lemma_total_push(args, pt, params_among(ts, (n - 1) as nat), t);
        } else {
            assert(zero[t.1->Dim_0 as int] == 0);
            lemma_mul_basics(t.0 as int);
        }
    }
}

/// A coordinate that was 0 and is `y` adds its own term's step `y` times.
proof fn lemma_sum_moved(args: Args, ts: Seq<(i64, VarData)>, q: Point, t: int, y: int, n: nat)
    requires
        n <= ts.len() && dims_once(ts, q.len()) && 0 <= t < ts.len() && ts[t].1 is Dim
            && q[ts[t].1->Dim_0 as int] == 0,
    ensures
        sum_terms(args, q.update(ts[t].1->Dim_0 as int, y), terms_den(ts), n) == match sum_terms(
            args,
            q,
            terms_den(ts),
            n,
        ) {
            Some(s) => Some(
                s + if t < n {
                    ts[t].0 * y
                } else {
                    0
                },
            ),
            None => None,
        },
    decreases n,
{
    if n > 0 {
        lemma_sum_moved(args, ts, q, t, y, (n - 1) as nat);
        let x = ts[n - 1];
        let e = ts[t].1->Dim_0;
        assert(terms_den(ts)[n - 1] == (x.0 as int, x.1.den()));
        if n - 1 == t {
            lemma_mul_basics(x.0 as int);
        } else {
            assert(x.1 is Dim ==> x.1->Dim_0 != e);
            assert(var_val(args, q.update(e as int, y), x.1.den()) == var_val(args, q, x.1.den()));
        }
    }
}

/// At point `q` write unit `u` holds byte `at`. A coordinate in `used` is below its bound; every
/// other one is 0.
spec fn byte_at(args: Args, w: ViewData, u: CellData, used: Seq<bool>, at: int, q: Point) -> bool {
    &&& q.len() == w.bounds@.len()
    &&& (eval_linear(args, q, u.offset.linear.den()) matches Some(o) && o <= at < o + u.width)
    &&& forall|d: int|
        0 <= d < q.len() ==> 0 <= #[trigger] q[d] && if used[d] {
            q[d] < value_of(args, w.bounds@[d].den())
        } else {
            q[d] == 0
        }
}

/// Some such point holds byte `at`.
spec fn reached(args: Args, w: ViewData, u: CellData, used: Seq<bool>, at: int) -> bool {
    exists|q: Point| #[trigger] byte_at(args, w, u, used, at, q)
}

/// **The coordinates in `used` fill the `span` bytes from `first` on**, at every argument in `ns`.
#[verifier::opaque]
spec fn spans(
    ns: Seq<Ivl>,
    w: ViewData,
    u: CellData,
    used: Seq<bool>,
    first: Linear,
    span: int,
) -> bool {
    forall|args: Args, j: int|
        params_in(args, ns) && 0 <= j < span ==> #[trigger] reached(
            args,
            w,
            u,
            used,
            value_of(args, first) + j,
        )
}

/// With no coordinate, the unit's own bytes are filled.
proof fn lemma_spans_none(
    ns: Seq<Ivl>,
    w: ViewData,
    u: CellData,
    used: Seq<bool>,
    first: LinearData,
)
    requires
        plain(u) && dims_once(u.offset.linear.terms@, w.bounds@.len()) && used.len()
            == w.bounds@.len() && forall|d: int| 0 <= d < used.len() ==> !#[trigger] used[d],
        first.constant == u.offset.linear.constant && first.stride_terms@.len() == 0 && first.terms@
            == params_among(u.offset.linear.terms@, u.offset.linear.terms@.len()),
        never_less(ns, first.den(), first.den()),
    ensures
        spans(ns, w, u, used, first.den(), u.width as int),
{
    reveal(spans);
    let l = u.offset.linear;
    let q: Point = Seq::new(w.bounds@.len(), |d: int| 0int);
    assert forall|args: Args, j: int|
        params_in(args, ns) && 0 <= j < u.width implies #[trigger] reached(
        args,
        w,
        u,
        used,
        value_of(args, first.den()) + j,
    ) by {
        lemma_sum_at_zero(args, l.terms@, q, Seq::empty(), l.terms@.len());
        lemma_one_value(ns, first.den(), args, Seq::empty());
        assert(l.den().terms == terms_den(l.terms@) && first.den().terms == terms_den(
            first.terms@,
        ));
        assert(l.den().stride_terms.len() == 0 && first.den().stride_terms.len() == 0);
        assert(byte_at(args, w, u, used, value_of(args, first.den()) + j, q));
    }
}

/// **A coordinate whose step is as long as what is filled fills it again and again**: byte `j` lies
/// in the turn `j / span`, there at `j % span`. `run`: where the bytes begin and how many are
/// filled; `at`: the arguments and `j`.
proof fn lemma_turn(
    ns: Seq<Ivl>,
    w: ViewData,
    u: CellData,
    used: Seq<bool>,
    run: (Linear, int),
    t: int,
    at: (Args, int),
)
    requires
        spans(ns, w, u, used, run.0, run.1) && run.1 > 0 && plain(u) && dims_once(
            u.offset.linear.terms@,
            w.bounds@.len(),
        ) && used.len() == w.bounds@.len(),
        0 <= t < u.offset.linear.terms@.len() && u.offset.linear.terms@[t].1 is Dim
            && !used[u.offset.linear.terms@[t].1->Dim_0 as int] && u.offset.linear.terms@[t].0
            == run.1,
        params_in(at.0, ns) && 0 <= at.1 < run.1 * value_of(
            at.0,
            w.bounds@[u.offset.linear.terms@[t].1->Dim_0 as int].den(),
        ),
    ensures
        reached(
            at.0,
            w,
            u,
            used.update(u.offset.linear.terms@[t].1->Dim_0 as int, true),
            value_of(at.0, run.0) + at.1,
        ),
{
    let (first, span) = run;
    let (args, j) = at;
    let l = u.offset.linear;
    let e = l.terms@[t].1->Dim_0 as int;
    let n = value_of(args, w.bounds@[e].den());
    lemma_row_digits(j, n, span);
    let (y, rest) = (j / span, j % span);
    let v = value_of(args, first);
    assert(reached(args, w, u, used, v + rest)) by {
        reveal(spans);
    }
    let q = choose|q: Point| #[trigger] byte_at(args, w, u, used, v + rest, q);
    lemma_sum_moved(args, l.terms@, q, t, y, l.terms@.len());
    let more = q.update(e, y);
    assert(l.den().terms == terms_den(l.terms@) && l.den().stride_terms.len() == 0);
    assert(eval_linear(args, more, l.den()) == Some(
        eval_linear(args, q, l.den())->Some_0 + span * y,
    ));
    assert(byte_at(args, w, u, used.update(e, true), v + j, more));
}

/// So a coordinate with a number for a bound makes the span as many times longer.
proof fn lemma_spans_more(
    ns: Seq<Ivl>,
    w: ViewData,
    u: CellData,
    used: Seq<bool>,
    first: Linear,
    span: int,
    t: int,
)
    requires
        spans(ns, w, u, used, first, span) && span > 0 && plain(u) && dims_once(
            u.offset.linear.terms@,
            w.bounds@.len(),
        ) && used.len() == w.bounds@.len(),
        0 <= t < u.offset.linear.terms@.len() && u.offset.linear.terms@[t].1 is Dim
            && !used[u.offset.linear.terms@[t].1->Dim_0 as int] && u.offset.linear.terms@[t].0
            == span,
        number(w.bounds@[u.offset.linear.terms@[t].1->Dim_0 as int]),
    ensures
        spans(
            ns,
            w,
            u,
            used.update(u.offset.linear.terms@[t].1->Dim_0 as int, true),
            first,
            span * w.bounds@[u.offset.linear.terms@[t].1->Dim_0 as int].constant,
        ),
{
    let e = u.offset.linear.terms@[t].1->Dim_0 as int;
    let b = w.bounds@[e];
    assert forall|args: Args, j: int|
        params_in(args, ns) && 0 <= j < span * b.constant implies #[trigger] reached(
        args,
        w,
        u,
        used.update(e, true),
        value_of(args, first) + j,
    ) by {
        lemma_number(b, args, Seq::empty());
        lemma_turn(ns, w, u, used, (first, span), t, (args, j));
    }
    reveal(spans);
}

/// A number has that value at every point.
proof fn lemma_number(l: LinearData, args: Args, pt: Point)
    requires
        number(l),
    ensures
        eval_linear(args, pt, l.den()) == Some(l.constant as int),
{
    assert(l.den().terms.len() == 0 && l.den().stride_terms.len() == 0);
}

/// Coordinate `d` counts the rows.
spec fn counts(rows: Option<usize>, d: int) -> bool {
    rows matches Some(e) && e == d
}

/// What the write's coordinates have to be, once `used` fill a span: each is one of them and has a
/// number for a bound, or it counts the rows, or it has the value 0.
spec fn others_have_a_point(
    ns: Seq<Ivl>,
    w: ViewData,
    used: Seq<bool>,
    rows: Option<usize>,
    d: int,
) -> bool {
    let b = w.bounds@[d];
    if used[d] {
        number(b)
    } else if counts(rows, d) {
        never_less(ns, b.den(), b.den())
    } else {
        never_less(ns, one(), b.den())
    }
}

/// The bound that counts the rows; one row where none does.
spec fn rows_of(w: ViewData, rows: Option<usize>) -> Linear {
    match rows {
        Some(e) => w.bounds@[e as int].den(),
        None => one(),
    }
}

/// Such a point is in the write's box.
proof fn lemma_reached_in_box(
    ns: Seq<Ivl>,
    w: ViewData,
    u: CellData,
    used: Seq<bool>,
    rows: Option<usize>,
    at: (Args, int, Point),
)
    requires
        w.rank == w.bounds@.len() && used.len() == w.bounds@.len() && params_in(at.0, ns),
        forall|d: int|
            0 <= d < w.bounds@.len() ==> #[trigger] others_have_a_point(ns, w, used, rows, d),
        rows matches Some(e) ==> e < used.len() && !used[e as int],
        byte_at(at.0, w, u, with_rows(used, rows), at.1, at.2),
    ensures
        in_box(at.0, at.2, w.rank as nat, linears_den(w.bounds@)),
{
    let (args, _, q) = at;
    let bs = linears_den(w.bounds@);
    let now = with_rows(used, rows);
    assert forall|d: int| #![trigger eval_linear(args, q, bs[d])] 0 <= d < w.rank implies (
    eval_linear(args, q, bs[d]) matches Some(n) && 0 <= q[d] < n) by {
        let b = w.bounds@[d];
        assert(bs[d] == b.den());
        assert(others_have_a_point(ns, w, used, rows, d));
        assert(now[d] == (used[d] || counts(rows, d)));
        assert(0 <= q[d] && if now[d] {
            q[d] < value_of(args, b.den())
        } else {
            q[d] == 0
        });
        if used[d] {
            lemma_number(b, args, q);
            lemma_number(b, args, Seq::empty());
        } else if counts(rows, d) {
            lemma_one_value(ns, b.den(), args, q);
        } else {
            reveal(never_less);
            assert(eval_linear(args, q, one()) == Some(1int));
        }
    }
}

/// The coordinates in `used`, and the one that counts the rows.
spec fn with_rows(used: Seq<bool>, rows: Option<usize>) -> Seq<bool> {
    match rows {
        Some(e) => used.update(e as int, true),
        None => used,
    }
}

/// **The write fills a run**: rows of `run.1` bytes, one after the other, from `run.0` on. `t`: the
/// term of the coordinate that counts the rows, if one does.
proof fn lemma_fills(
    ns: Seq<Ivl>,
    w: ViewData,
    n: int,
    used: Seq<bool>,
    run: (Linear, int),
    rows: Option<usize>,
    t: int,
)
    requires
        0 <= n < w.write_units@.len() && w.rank == w.bounds@.len() && w.guards@.len() == 0
            && used.len() == w.bounds@.len(),
        plain(w.write_units@[n]) && dims_once(
            w.write_units@[n].offset.linear.terms@,
            w.bounds@.len(),
        ),
        spans(ns, w, w.write_units@[n], used, run.0, run.1) && run.1 > 0,
        rows matches Some(e) ==> {
            let ts = w.write_units@[n].offset.linear.terms@;
            e < used.len() && !used[e as int] && 0 <= t < ts.len() && ts[t].0 == run.1
                && ts[t].1 is Dim && ts[t].1->Dim_0 == e
        },
        forall|d: int|
            0 <= d < w.bounds@.len() ==> #[trigger] others_have_a_point(ns, w, used, rows, d),
    ensures
        filled(ns, w, w.write_units@[n].buffer, run.0, rows_of(w, rows), run.1),
{
    reveal(filled);
    let u = w.write_units@[n];
    let (first, span) = run;
    let now = with_rows(used, rows);
    let b = BufferId(u.buffer.0 as nat);
    let top = rows_of(w, rows);
    assert forall|args: Args, m: Mem, i: int|
        #![trigger params_in(args, ns), view_write_bytes(m, args, w.den()), addr_plus(args.base[b], value_of(args, first) + i)]
        params_in(args, ns) && 0 <= i < span * value_of(args, top) && args.base.contains_key(
            b,
        ) implies view_write_bytes(m, args, w.den()).contains(
        addr_plus(args.base[b], value_of(args, first) + i),
    ) by {
        let v = value_of(args, first);
        assert(reached(args, w, u, now, v + i)) by {
            if rows is Some {
                lemma_turn(ns, w, u, used, run, t, (args, i));
            } else {
                assert(value_of(args, top) == 1);
                reveal(spans);
            }
        }
        let q = choose|q: Point| #[trigger] byte_at(args, w, u, now, v + i, q);
        lemma_reached_in_box(ns, w, u, used, rows, (args, v + i, q));
        lemma_plain_addr(u, m, args, q);
        assert(cell_bytes(m, args, q, u.den()).contains(addr_plus(args.base[b], v + i)));
        assert(affines_den(w.guards@).len() == 0);
        lemma_unit_byte(w, n, m, args, q, addr_plus(args.base[b], v + i));
    }
}

/// The first term whose coordinate is not used yet, steps by `span` and has a bound that is a
/// number over 1 (`numbers`), or no number.
fn find_next_span_term(
    w: &ViewData,
    ts: &Vec<(i64, VarData)>,
    used: &Vec<bool>,
    span: i64,
    numbers: bool,
) -> (t: usize)
    requires
        dims_once(ts@, w.bounds@.len()) && used@.len() == w.bounds@.len(),
    ensures
        t < ts@.len() ==> ts@[t as int].1 is Dim && !used@[ts@[t as int].1->Dim_0 as int]
            && ts@[t as int].0 == span && number(w.bounds@[ts@[t as int].1->Dim_0 as int])
            == numbers && (numbers ==> w.bounds@[ts@[t as int].1->Dim_0 as int].constant > 1),
{
    let ranks = w.bounds.len();
    let mut t: usize = 0;
    while t < ts.len()
        invariant
            dims_once(ts@, w.bounds@.len()) && used@.len() == w.bounds@.len() && ranks
                == w.bounds@.len(),
        decreases ts@.len() - t,
    {
        if let VarData::Dim(e) = &ts[t].1 {
            assert(ts@[t as int].1 is Dim && *e < ranks);
            let e = *e as usize;
            let b = &w.bounds[e];
            if ts[t].0 == span && !used[e] && check_is_number(b) == numbers && (!numbers
                || b.constant > 1) {
                return t;
            }
        }
        t += 1;
    }
    t
}

/// **The run that write unit `n` of `w` fills.** It begins as the unit's own bytes and grows by one
/// coordinate after the other: each steps by exactly what is filled already, so there is no gap,
/// whatever the order of the terms and however many there are. At most one coordinate whose bound
/// is no number counts the rows of the result. Every other coordinate is taken at 0 and has to have
/// that value.
fn find_byte_run(ns: &Vec<Ivl>, w: &ViewData, n: usize) -> (r: Option<ByteRun>)
    requires
        n < w.write_units@.len(),
    ensures
        r matches Some(x) ==> (x.row_count_coordinate matches Some(e) ==> e < w.bounds@.len())
            && filled(
            ns@,
            *w,
            w.write_units@[n as int].buffer,
            x.first.den(),
            rows_of(*w, x.row_count_coordinate),
            x.row_bytes as int,
        ),
{
    let u = &w.write_units[n];
    let ts = &u.offset.linear.terms;
    if w.rank != w.bounds.len() as u64 || !w.guards.is_empty() || !check_plain_cell(u) || u.width
        == 0 || u.width > i64::MAX as u64 || !check_dims_once(ts, w.bounds.len()) {
        return None;
    }
    let first = drop_dimension_terms(&u.offset.linear);
    if !check_never_less(ns, &first, &first) {
        return None;
    }
    let mut used: Vec<bool> = Vec::new();
    while used.len() < w.bounds.len()
        invariant
            used@.len() <= w.bounds@.len() && forall|d: int|
                0 <= d < used@.len() ==> !#[trigger] used@[d],
        decreases w.bounds@.len() - used@.len(),
    {
        used.push(false);
    }
    // As a machine word: a coordinate below it keeps its number when it becomes an index.
    let ranks = w.bounds.len();
    let mut span = u.width as i64;
    proof {
        lemma_spans_none(ns@, *w, *u, used@, first);
    }
    let mut round: usize = 0;
    while round < ts.len()
        invariant
            *ts == u.offset.linear.terms && plain(*u) && dims_once(ts@, w.bounds@.len()),
            used@.len() == w.bounds@.len() && ranks == w.bounds@.len() && span > 0,
            spans(ns@, *w, *u, used@, first.den(), span as int),
            forall|d: int| 0 <= d < used@.len() && #[trigger] used@[d] ==> number(w.bounds@[d]),
        decreases ts@.len() - round,
    {
        let t = find_next_span_term(w, ts, &used, span, true);
        if t >= ts.len() {
            break;
        }
        if let VarData::Dim(e) = &ts[t].1 {
            assert(ts@[t as int].1->Dim_0 < ranks);
            let e = *e as usize;
            let times = w.bounds[e].constant;
            proof {
                lemma_spans_more(ns@, *w, *u, used@, first.den(), span as int, t as int);
                lemma_mul_strictly_positive(span as int, times as int);
            }
            span =
            match span.checked_mul(times) {
                Some(more) => more,
                None => return None,
            };
            used.set(e, true);
        }
        round += 1;
    }
    let t = find_next_span_term(w, ts, &used, span, false);
    let mut rows: Option<usize> = None;
    if t < ts.len() {
        if let VarData::Dim(e) = &ts[t].1 {
            assert(ts@[t as int].1->Dim_0 < ranks);
            rows = Some(*e as usize);
        }
    }
    if let Some(e) = rows {
        if !check_never_less(ns, &w.bounds[e], &w.bounds[e]) {
            return None;
        }
    }
    let least = LinearData { constant: 1, terms: Vec::new(), stride_terms: Vec::new() };
    assert(least.den().terms =~= one().terms && least.den().stride_terms =~= one().stride_terms);
    let mut d: usize = 0;
    while d < w.bounds.len()
        invariant
            d <= w.bounds@.len() && used@.len() == w.bounds@.len() && least.den() == one(),
            rows matches Some(e) ==> e < w.bounds@.len() && never_less(
                ns@,
                w.bounds@[e as int].den(),
                w.bounds@[e as int].den(),
            ),
            forall|x: int| 0 <= x < used@.len() && #[trigger] used@[x] ==> number(w.bounds@[x]),
            forall|x: int| 0 <= x < d ==> #[trigger] others_have_a_point(ns@, *w, used@, rows, x),
        decreases w.bounds@.len() - d,
    {
        let counting = match rows {
            Some(e) => e == d,
            None => false,
        };
        if !used[d] && !counting && !check_never_less(ns, &least, &w.bounds[d]) {
            return None;
        }
        d += 1;
    }
    proof {
        lemma_fills(ns@, *w, n as int, used@, (first.den(), span as int), rows, t as int);
    }
    Some(ByteRun { first, row_count_coordinate: rows, row_bytes: span })
}

/// **A byte of a cell that lies in a run is one of the run.**
proof fn lemma_in_run(
    ns: Seq<Ivl>,
    o: ViewData,
    c: CellData,
    w: ViewData,
    b: BufferIx,
    run: (Linear, Linear, int),
)
    requires
        plain(c) && b.0 == c.buffer.0 && filled(ns, w, b, run.0, run.1, run.2),
        never_less(ns, run.0, run.0) && never_less(ns, run.1, run.1),
        span::within(
            ns,
            run.0,
            run.1,
            run.2,
            c.offset.linear.den(),
            linears_den(o.bounds@),
            c.width as int,
        ),
    ensures
        lies_in(ns, o, c, w),
{
    reveal(lies_in);
    let (first, top, row) = run;
    let l = c.offset.linear.den();
    assert forall|args: Args, m: Mem, end: Mem, pt: Point, x: Addr|
        #![trigger params_in(args, ns), agree_on(m, end, view_index_words(args, o.den())), point_ok(end, args, o.den(), pt), cell_bytes(end, args, pt, c.den()).contains(x)]
        params_in(args, ns) && agree_on(m, end, view_index_words(args, o.den())) && point_ok(
            end,
            args,
            o.den(),
            pt,
        ) && cell_bytes(end, args, pt, c.den()).contains(x) implies view_write_bytes(
        m,
        args,
        w.den(),
    ).contains(x) by {
        lemma_in_box(o, end, args, pt);
        lemma_plain_addr(c, end, args, pt);
        lemma_one_value(ns, first, args, pt);
        lemma_one_value(ns, top, args, pt);
        let (at, v, n) = (
            eval_linear(args, pt, l)->Some_0,
            value_of(args, first),
            value_of(args, top),
        );
        assert(v <= at && at + c.width <= v + row * n) by {
            reveal(span::within);
        }
        let base = args.base[BufferId(b.0 as nat)];
        let i = x.offset - base.offset - v;
        assert(x == addr_plus(base, v + i));
        reveal(filled);
    }
}

/// **One run**: write unit `n` of `w` fills a run of bytes without a gap (`find_byte_run`), and
/// cell `c` lies in it at every point of output view `o`.
fn check_cell_in_run(ns: &Vec<Ivl>, o: &ViewData, c: &CellData, w: &ViewData, n: usize) -> (ok:
    bool)
    requires
        n < w.write_units@.len(),
    ensures
        ok ==> lies_in(ns@, *o, *c, *w),
{
    let u = &w.write_units[n];
    if u.buffer.0 != c.buffer.0 || !check_plain_cell(c) {
        return false;
    }
    let run = match find_byte_run(ns, w, n) {
        Some(run) => run,
        None => return false,
    };
    let least = LinearData { constant: 1, terms: Vec::new(), stride_terms: Vec::new() };
    assert(least.den().terms =~= one().terms && least.den().stride_terms =~= one().stride_terms);
    let top = match run.row_count_coordinate {
        Some(e) => &w.bounds[e],
        None => &least,
    };
    if !check_never_less(ns, &run.first, &run.first) || !check_never_less(ns, top, top)
        || !check_cell_within_span(
        ns,
        &run.first,
        top,
        run.row_bytes,
        &c.offset.linear,
        &o.bounds,
        c.width,
    ) {
        return false;
    }
    proof {
        lemma_in_run(ns@, *o, *c, *w, u.buffer, (run.first.den(), top.den(), run.row_bytes as int));
    }
    true
}

/// Cell `i` of output view `o` lies in a write unit of `w` under other names, or in the run that
/// one fills.
pub(super) fn check_cell_in_write_unit(
    ns: &Vec<Ivl>,
    o: &ViewData,
    i: usize,
    w: &ViewData,
    steps: &mut u64,
) -> (ok: bool)
    requires
        i < o.cells@.len(),
    ensures
        ok ==> lies_in(ns@, *o, o.cells@[i as int], *w),
{
    let mut n: usize = 0;
    while n < w.write_units.len()
        invariant
            i < o.cells@.len(),
        decreases w.write_units@.len() - n,
    {
        count(steps, 1);
        if check_cell_placed(ns, o, i, w, n, steps) || check_cell_in_run(ns, o, &o.cells[i], w, n) {
            return true;
        }
        n += 1;
    }
    false
}

} // verus!
