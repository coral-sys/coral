//! **Products, reductions and sums over the chips.**
#[cfg(verus_keep_ghost)]
use crate::laws::lemma_real_times_0;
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

// ---------------------------------------------------------------- Sums
/// The products of two factors, each by the place in the summed dimensions.
#[verifier::opaque]
pub open spec fn times(
    e: Element,
    a: spec_fn(Seq<int>) -> ElementValue,
    b: spec_fn(Seq<int>) -> ElementValue,
) -> spec_fn(Seq<int>) -> ElementValue {
    |k: Seq<int>| two(BinaryOp::Multiply, e, a(k), b(k))
}

pub proof fn lemma_times(
    e: Element,
    a: spec_fn(Seq<int>) -> ElementValue,
    b: spec_fn(Seq<int>) -> ElementValue,
    k: Seq<int>,
)
    ensures
        times(e, a, b)(k) == two(BinaryOp::Multiply, e, a(k), b(k)),
{
    reveal(times);
}

/// What a product reads, as it enters: all first factors, then all second ones, each term as
/// `as_term` has it. So of what stands beside a 0 only that it is a number is seen.
#[verifier::opaque]
pub open spec fn terms_read(
    sizes: Seq<u64>,
    a: spec_fn(Seq<int>) -> ElementValue,
    b: spec_fn(Seq<int>) -> ElementValue,
) -> Seq<ElementValue> {
    let n = volume(sizes) as nat;
    let term = |l: int| as_term(a(unflat(sizes, l)), b(unflat(sizes, l)));
    Seq::new(n, |l: int| term(l).0) + Seq::new(n, |l: int| term(l).1)
}

/// What a reduction reads.
#[verifier::opaque]
pub open spec fn all_read(sizes: Seq<u64>, a: spec_fn(Seq<int>) -> ElementValue) -> Seq<
    ElementValue,
> {
    Seq::new(volume(sizes) as nat, |l: int| a(unflat(sizes, l)))
}

/// **A product: the sum over the summed dimensions.** `a` and `b` have its two factors, by the
/// place in these: whoever asks gives the functions, and shows what they are inside the lengths.
pub proof fn lemma_dot(
    t: ProgramText,
    s: RunInputs,
    v: int,
    (x, y): (usize, usize),
    (batch_x, batch_y): (Vec<u64>, Vec<u64>),
    (sum_x, sum_y): (Vec<u64>, Vec<u64>),
    (a, b): (spec_fn(Seq<int>) -> ElementValue, spec_fn(Seq<int>) -> ElementValue),
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Dot {
            x,
            y,
            batch_x,
            batch_y,
            sum_x,
            sum_y,
        }),
        forall|k: Seq<int>| #[trigger]
            inside(lengths_of(t.values@[x as int].shape@, sum_x@), k) ==> a(k) == value(
                t.values@,
                t.kernels@,
                s,
                x as int,
                c,
                in_product(
                    t.values@[x as int].shape@.len(),
                    (batch_x@, sum_x@),
                    batch_x@.len() as int,
                    i,
                    k,
                ),
            ),
        forall|k: Seq<int>| #[trigger]
            inside(lengths_of(t.values@[x as int].shape@, sum_x@), k) ==> b(k) == value(
                t.values@,
                t.kernels@,
                s,
                y as int,
                c,
                in_product(
                    t.values@[y as int].shape@.len(),
                    (batch_y@, sum_y@),
                    t.values@[x as int].shape@.len() - sum_x@.len(),
                    i,
                    k,
                ),
            ),
    ensures
        x < v && y < v,
        ({
            let sizes = lengths_of(t.values@[x as int].shape@, sum_x@);
            value(t.values@, t.kernels@, s, v, c, i) == run_gives(
                s,
                v,
                i,
                t.values@[v].element,
                true,
                gathered_over(
                    Reduction::Add,
                    t.values@[v].element,
                    sizes,
                    times(t.values@[v].element, a, b),
                ),
                terms_read(sizes, a, b),
            )
        }),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(names_all);
    reveal(is_just_so);
    reveal(made);
    reveal(kind_of);
    reveal(product_at);
    assert(operands(line)[0] == x && operands(line)[1] == y);
    let (given, e) = (given_to(t.values@, t.kernels@, s, v), t.values@[v].element);
    let (rx, ry) = (t.values@[x as int].shape@.len(), t.values@[y as int].shape@.len());
    let sizes = lengths_of(t.values@[x as int].shape@, sum_x@);
    let (px, py) = (
        |k: Seq<int>| in_product(rx, (batch_x@, sum_x@), batch_x@.len() as int, i, k),
        |k: Seq<int>| in_product(ry, (batch_y@, sum_y@), rx - sum_x@.len(), i, k),
    );
    let g = product_at(
        given,
        c,
        i,
        (rx, batch_x@, sum_x@, batch_x@.len() as int),
        (ry, batch_y@, sum_y@, rx - sum_x@.len()),
        e,
    );
    assert forall|k: Seq<int>| #[trigger] inside(sizes, k) implies g(k) == times(e, a, b)(k) by {
        lemma_times(e, a, b, k);
        assert(given(0, c, px(k)) == a(k) && given(1, c, py(k)) == b(k));
    }
    lemma_gathered_over((Reduction::Add, e), sizes, g, times(e, a, b));
    lemma_terms_enter(
        given,
        (c, i),
        line,
        kinds_read(t.values@, v),
        sizes,
        (px, py),
        (a, b),
        kind_of(t.values@[v]),
        s.chips,
    );
}

/// What enters a product are its terms.
proof fn lemma_terms_enter(
    given: OperandElements,
    (c, i): (int, Seq<int>),
    line: Line,
    xs: Seq<ArrayType>,
    sizes: Seq<u64>,
    (px, py): (spec_fn(Seq<int>) -> Seq<int>, spec_fn(Seq<int>) -> Seq<int>),
    (a, b): (spec_fn(Seq<int>) -> ElementValue, spec_fn(Seq<int>) -> ElementValue),
    to: ArrayType,
    chips: nat,
)
    requires
        match line {
            Line::Dot { batch_x, batch_y, sum_x, sum_y, .. } => {
                let (rx, ry) = (xs[0].shape.len(), xs[1].shape.len());
                &&& sizes == lengths_of(xs[0].shape, sum_x@)
                &&& px == |k: Seq<int>|
                    in_product(rx, (batch_x@, sum_x@), batch_x@.len() as int, i, k)
                &&& py == |k: Seq<int>| in_product(ry, (batch_y@, sum_y@), rx - sum_x@.len(), i, k)
            },
            _ => false,
        },
        forall|k: Seq<int>| #[trigger]
            inside(sizes, k) ==> given(0, c, px(k)) == a(k) && given(1, c, py(k)) == b(k),
    ensures
        entering(chips, line, to, xs, given, c, i) == terms_read(sizes, a, b),
{
    reveal(entering);
    reveal(terms_read);
    let (p, q) = (entering(chips, line, to, xs, given, c, i), terms_read(sizes, a, b));
    let n = volume(sizes);
    lemma_volume(sizes);
    assert(p.len() == n + n && q.len() == n + n);
    assert forall|l: int| 0 <= l < p.len() implies p[l] == q[l] by {
        let m = if l < n {
            l
        } else {
            l - n
        };
        lemma_unflat_inside(sizes, m);
        let k = unflat(sizes, m);
        assert(inside(sizes, k));
        let u = as_term(given(0, c, px(k)), given(1, c, py(k)));
        assert(u == as_term(a(k), b(k)));
        if l < n {
            assert(p[l] == u.0 && q[l] == u.0);
        } else {
            assert(p[l] == u.1 && q[l] == u.1);
        }
    }
    assert(p =~= q);
}

/// Two pairs of factors that a product cannot tell apart: the same, or one of them is 0 on both
/// sides and the other a number each.
#[verifier::opaque]
pub open spec fn same_term(
    a: ElementValue,
    b: ElementValue,
    p: ElementValue,
    q: ElementValue,
) -> bool {
    ||| a == p && b == q
    ||| a == ElementValue::Real(0real) && p == a && b is Real && q is Real
    ||| b == ElementValue::Real(0real) && q == b && a is Real && p is Real
}

proof fn lemma_same_term(
    e: Element,
    a: ElementValue,
    b: ElementValue,
    p: ElementValue,
    q: ElementValue,
)
    requires
        same_term(a, b, p, q),
    ensures
        as_term(a, b) == as_term(p, q),
        two(BinaryOp::Multiply, e, a, b) == two(BinaryOp::Multiply, e, p, q),
{
    reveal(same_term);
    reveal(as_term);
    reveal(two);
    reveal(two_reals);
    if !(a == p && b == q) {
        let (x, y, z, w) = (a->Real_0, b->Real_0, p->Real_0, q->Real_0);
        if x == 0real && z == 0real {
            lemma_real_times_0(x, y);
            lemma_real_times_0(z, w);
        } else {
            lemma_real_times_0(y, x);
            lemma_real_times_0(w, z);
        }
    }
}

/// **Beside a factor 0 only that the other is a number counts**: two products of such terms are
/// one, in what they sum and in what enters.
pub proof fn lemma_terms_alike(
    e: Element,
    sizes: Seq<u64>,
    (a, b): (spec_fn(Seq<int>) -> ElementValue, spec_fn(Seq<int>) -> ElementValue),
    (p, q): (spec_fn(Seq<int>) -> ElementValue, spec_fn(Seq<int>) -> ElementValue),
)
    requires
        forall|k: Seq<int>| #[trigger] inside(sizes, k) ==> same_term(a(k), b(k), p(k), q(k)),
    ensures
        gathered_over(Reduction::Add, e, sizes, times(e, a, b)) == gathered_over(
            Reduction::Add,
            e,
            sizes,
            times(e, p, q),
        ),
        terms_read(sizes, a, b) == terms_read(sizes, p, q),
{
    assert forall|k: Seq<int>| #[trigger] inside(sizes, k) implies times(e, a, b)(k) == times(
        e,
        p,
        q,
    )(k) by {
        lemma_times(e, a, b, k);
        lemma_times(e, p, q, k);
        lemma_same_term(e, a(k), b(k), p(k), q(k));
    }
    lemma_gathered_over((Reduction::Add, e), sizes, times(e, a, b), times(e, p, q));
    reveal(terms_read);
    let (f, g) = (terms_read(sizes, a, b), terms_read(sizes, p, q));
    let n = volume(sizes);
    lemma_volume(sizes);
    assert forall|l: int| 0 <= l < f.len() implies f[l] == g[l] by {
        let m = if l < n {
            l
        } else {
            l - n
        };
        lemma_unflat_inside(sizes, m);
        let k = unflat(sizes, m);
        assert(inside(sizes, k));
        lemma_same_term(e, a(k), b(k), p(k), q(k));
        let u = as_term(a(k), b(k));
        assert(u == as_term(p(k), q(k)));
        if l < n {
            assert(f[l] == u.0 && g[l] == u.0);
        } else {
            assert(f[l] == u.1 && g[l] == u.1);
        }
    }
    assert(f =~= g);
}

/// A reduction folds its operand over `dims`; `a` has what it folds.
pub proof fn lemma_reduce(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    by: Reduction,
    dims: Vec<u64>,
    a: spec_fn(Seq<int>) -> ElementValue,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Reduce {
            x,
            by,
            dims,
        }),
        forall|k: Seq<int>| #[trigger]
            inside(lengths_of(t.values@[x as int].shape@, dims@), k) ==> a(k) == value(
                t.values@,
                t.kernels@,
                s,
                x as int,
                c,
                in_reduction(t.values@[x as int].shape@.len(), dims@, i, k),
            ),
    ensures
        x < v,
        ({
            let sizes = lengths_of(t.values@[x as int].shape@, dims@);
            value(t.values@, t.kernels@, s, v, c, i) == run_gives(
                s,
                v,
                i,
                t.values@[v].element,
                by is Add,
                gathered_over(by, t.values@[v].element, sizes, a),
                all_read(sizes, a),
            )
        }),
{
    let line = t.values@[v].line;
    lemma_own_line(t, v);
    lemma_made(t, s, v, (v, line, 0), c, i);
    reveal(operands);
    reveal(works_out);
    reveal(names_all);
    reveal(is_just_so);
    reveal(made);
    reveal(kind_of);
    reveal(reduced_at);
    reveal(entering);
    reveal(all_read);
    assert(operands(line)[0] == x);
    let (given, sizes) = (
        given_to(t.values@, t.kernels@, s, v),
        lengths_of(t.values@[x as int].shape@, dims@),
    );
    let g = reduced_at(given, c, i, t.values@[x as int].shape@.len(), dims@);
    lemma_gathered_over((by, t.values@[v].element), sizes, g, a);
    let enters = entering(
        s.chips,
        line,
        kind_of(t.values@[v]),
        kinds_read(t.values@, v),
        given,
        c,
        i,
    );
    lemma_volume(sizes);
    assert(enters.len() == volume(sizes) && all_read(sizes, a).len() == volume(sizes));
    assert forall|l: int| 0 <= l < enters.len() implies enters[l] == all_read(sizes, a)[l] by {
        lemma_unflat_inside(sizes, l);
        assert(inside(sizes, unflat(sizes, l)));
        assert(g(unflat(sizes, l)) == a(unflat(sizes, l)));
    }
    assert(enters =~= all_read(sizes, a));
}

/// The sum over the chips; `a` has what each of them gives.
pub proof fn lemma_all_reduce(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    a: spec_fn(int) -> ElementValue,
    c: int,
    i: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::AllReduce(x)),
        forall|p: int|
            0 <= p < s.chips ==> #[trigger] a(p) == value(t.values@, t.kernels@, s, x as int, p, i),
    ensures
        x < v,
        value(t.values@, t.kernels@, s, v, c, i) == run_gives(
            s,
            v,
            i,
            t.values@[v].element,
            true,
            gathered(Reduction::Add, t.values@[v].element, s.chips, a),
            Seq::new(s.chips, a),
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
    reveal(kind_of);
    reveal(on_each_chip);
    reveal(entering);
    assert(operands(line)[0] == x);
    let given = given_to(t.values@, t.kernels@, s, v);
    let g = on_each_chip(given, i);
    assert forall|p: int| 0 <= p < s.chips implies #[trigger] a(p) == g(p) by {}
    lemma_gathered((Reduction::Add, t.values@[v].element), s.chips, a, g);
    let enters = entering(
        s.chips,
        line,
        kind_of(t.values@[v]),
        kinds_read(t.values@, v),
        given,
        c,
        i,
    );
    assert forall|p: int| 0 <= p < enters.len() implies enters[p] == #[trigger] a(p) by {}
    assert(enters =~= Seq::new(s.chips, a));
}

} // verus!
