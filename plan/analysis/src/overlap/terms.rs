//! **The terms of a view or a fact as rows** over what is known: a linear term, and one that reads
//! index words. Each word that is read becomes an unknown of its own, one for each entry of a
//! table.
//!
//! A point is given by a row for each coordinate (`point_of`): the coordinates of an access are
//! unknowns themselves, and a fact is asked at a point whose coordinates are sums of them.
#![allow(
    clippy::match_like_matches_macro,
    clippy::vec_init_then_push,
    reason = "the forms the proofs read"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the callers hold a Vec, and its view is what the statements read"
)]
use crate::follows::*;
use crate::overlap::known::*;
use crate::overlap::search::show;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::kind_eq;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_distributive_add,
    lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The point whose coordinates have the rows `ps`.
// verus-lint: allow(no-new-open-spec): one row a coordinate
pub open spec fn point_of(ps: Seq<Inequality>, at: spec_fn(int) -> int) -> Point {
    Seq::new(ps.len(), |i: int| ps[i].value(at))
}

/// Every coordinate's row names known unknowns alone.
#[verifier::opaque]
pub open spec fn point_in(ps: Seq<Inequality>, n: int) -> bool {
    forall|i: int| 0 <= i < ps.len() ==> row_in(#[trigger] ps[i], n)
}

// ---------------------------------------------------------------- Rows added up
/// One term more at the end.
proof fn lemma_terms_push(ts: Seq<(i128, usize)>, t: (i128, usize), at: spec_fn(int) -> int)
    ensures
        terms_value(ts.push(t), at) == terms_value(ts, at) + t.0 * at(t.1 as int),
{
    assert(ts.push(t).drop_last() =~= ts);
}

/// `r` holds the first `i` terms of `a` and `c` times the first `j` of `b`.
spec fn merged(
    r: Seq<(i128, usize)>,
    a: Seq<(i128, usize)>,
    i: int,
    b: Seq<(i128, usize)>,
    j: int,
    c: int,
    at: spec_fn(int) -> int,
) -> bool {
    terms_value(r, at) == terms_value(a.take(i), at) + c * terms_value(b.take(j), at)
}

/// The next term of a list, or none of it: the factor `v` of `x` that comes with it.
proof fn lemma_next_term(
    ts: Seq<(i128, usize)>,
    i: int,
    n: int,
    v: int,
    x: usize,
    at: spec_fn(int) -> int,
)
    requires
        0 <= i <= n <= ts.len(),
        n == i && v == 0 || n == i + 1 && ts[i] == (v as i128, x) && v == ts[i].0,
    ensures
        terms_value(ts.take(n), at) == terms_value(ts.take(i), at) + v * at(x as int),
{
    if n == i {
        lemma_mul_basics(at(x as int));
    } else {
        assert(ts.take(n) =~= ts.take(i).push(ts[i]));
        lemma_terms_push(ts.take(i), ts[i], at);
    }
}

/// Unknown `x` of both lists taken at once: `v` of the one and `u` of the other.
proof fn lemma_merged_step(
    r: Seq<(i128, usize)>,
    n: Seq<(i128, usize)>,
    a: (Seq<(i128, usize)>, int, int, int),
    b: (Seq<(i128, usize)>, int, int, int),
    c: int,
    x: usize,
    at: spec_fn(int) -> int,
)
    requires
        merged(r, a.0, a.1, b.0, b.1, c, at),
        0 <= a.1 <= a.2 <= a.0.len() && 0 <= b.1 <= b.2 <= b.0.len(),
        a.2 == a.1 && a.3 == 0 || a.2 == a.1 + 1 && a.0[a.1] == (a.3 as i128, x) && a.3
            == a.0[a.1].0,
        b.2 == b.1 && b.3 == 0 || b.2 == b.1 + 1 && b.0[b.1] == (b.3 as i128, x) && b.3
            == b.0[b.1].0,
        n == r && a.3 + c * b.3 == 0 || n == r.push(((a.3 + c * b.3) as i128, x)) && i128::MIN
            <= a.3 + c * b.3 <= i128::MAX,
    ensures
        merged(n, a.0, a.2, b.0, b.2, c, at),
{
    let (v, u, f) = (a.3, b.3, at(x as int));
    lemma_next_term(a.0, a.1, a.2, v, x, at);
    lemma_next_term(b.0, b.1, b.2, u, x, at);
    let t = terms_value(b.0.take(b.1), at);
    lemma_mul_is_distributive_add(c, t, u * f);
    lemma_mul_is_distributive_add_other_way(f, v, c * u);
    lemma_mul_is_associative(c, u, f);
    if n == r {
        lemma_mul_basics(f);
    } else {
        lemma_terms_push(r, ((v + c * u) as i128, x), at);
    }
}

/// Every term's unknown is below `n`.
spec fn terms_in(ts: Seq<(i128, usize)>, n: int) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> (#[trigger] ts[i]).1 < n
}

/// `a + c * b`, if its numbers fit. Both are read in the order of their unknowns, so two rows in
/// that order, with no factor 0, give one that is too: equal sums of such rows are equal as data.
pub fn row_sum(a: &Inequality, b: &Inequality, c: i128) -> (r: Option<Inequality>)
    ensures
        r matches Some(s) ==> forall|at: spec_fn(int) -> int| #[trigger]
            s.value(at) == a.value(at) + c * b.value(at),
        r matches Some(s) ==> forall|n: int| #[trigger]
            row_in(*a, n) && row_in(*b, n) ==> row_in(s, n),
{
    let mut terms: Vec<(i128, usize)> = Vec::new();
    let (mut i, mut j): (usize, usize) = (0, 0);
    proof {
        assert forall|at: spec_fn(int) -> int| #[trigger]
            merged(terms@, a.terms@, 0, b.terms@, 0, c as int, at) by {
            lemma_mul_basics(c as int);
        }
    }
    while i < a.terms.len() || j < b.terms.len()
        invariant
            i <= a.terms@.len() && j <= b.terms@.len(),
            forall|at: spec_fn(int) -> int| #[trigger]
                merged(terms@, a.terms@, i as int, b.terms@, j as int, c as int, at),
            forall|n: int| #[trigger]
                terms_in(a.terms@, n) && terms_in(b.terms@, n) ==> terms_in(terms@, n),
        decreases a.terms@.len() - i + b.terms@.len() - j,
    {
        let ghost (i0, j0, before) = (i as int, j as int, terms@);
        let x = if i < a.terms.len() && (j == b.terms.len() || a.terms[i].1 <= b.terms[j].1) {
            a.terms[i].1
        } else {
            b.terms[j].1
        };
        let mut v: i128 = 0;
        if i < a.terms.len() && a.terms[i].1 == x {
            v = a.terms[i].0;
            i += 1;
        }
        let ghost (va, mut vb) = (v as int, 0int);
        proof {
            lemma_mul_basics(c as int);
        }
        if j < b.terms.len() && b.terms[j].1 == x {
            v = v.checked_add(c.checked_mul(b.terms[j].0)?)?;
            proof {
                vb = b.terms@[j as int].0 as int;
            }
            j += 1;
        }
        if v != 0 {
            terms.push((v, x));
        }
        proof {
            assert(v == va + c * vb);
            assert forall|at: spec_fn(int) -> int| #[trigger]
                merged(terms@, a.terms@, i as int, b.terms@, j as int, c as int, at) by {
                assert(merged(before, a.terms@, i0, b.terms@, j0, c as int, at));
                lemma_merged_step(
                    before,
                    terms@,
                    (a.terms@, i0, i as int, va),
                    (b.terms@, j0, j as int, vb),
                    c as int,
                    x,
                    at,
                );
            }
            assert forall|n: int| #[trigger]
                terms_in(a.terms@, n) && terms_in(b.terms@, n) implies terms_in(terms@, n) by {
                assert(terms_in(before, n));
                assert(x < n);
            }
        }
    }
    let constant = a.constant.checked_add(c.checked_mul(b.constant)?)?;
    let s = Inequality { terms, constant };
    proof {
        assert(a.terms@.take(a.terms@.len() as int) =~= a.terms@);
        assert(b.terms@.take(b.terms@.len() as int) =~= b.terms@);
        assert forall|at: spec_fn(int) -> int| #[trigger]
            s.value(at) == a.value(at) + c * b.value(at) by {
            assert(merged(s.terms@, a.terms@, i as int, b.terms@, j as int, c as int, at));
            let t = terms_value(b.terms@, at);
            lemma_mul_is_distributive_add(c as int, b.constant as int, t);
        }
        assert forall|n: int| #[trigger] row_in(*a, n) && row_in(*b, n) implies row_in(s, n) by {
            reveal(row_in);
            assert(terms_in(a.terms@, n) && terms_in(b.terms@, n));
            assert(terms_in(s.terms@, n));
        }
    }
    Some(s)
}

/// The row of one unknown.
pub(crate) fn unknown_row(x: usize) -> (r: Inequality)
    ensures
        r.constant == 0 && r.terms@ == seq![(1i128, x)],
        forall|at: spec_fn(int) -> int| #[trigger] r.value(at) == at(x as int),
        forall|n: int| x < n ==> #[trigger] row_in(r, n),
{
    let mut terms: Vec<(i128, usize)> = Vec::new();
    terms.push((1, x));
    let r = Inequality { terms, constant: 0 };
    proof {
        assert(r.terms@ =~= seq![(1i128, x)]);
        assert forall|at: spec_fn(int) -> int| #[trigger] r.value(at) == at(x as int) by {
            assert(r.terms@ =~= Seq::empty().push((1i128, x)));
            lemma_terms_push(Seq::empty(), (1i128, x), at);
        }
        assert forall|n: int| x < n implies #[trigger] row_in(r, n) by {
            reveal(row_in);
        }
    }
    r
}

// ---------------------------------------------------------------- What an unknown gives
/// Where the state fits, an unknown has a value of its meaning.
proof fn lemma_unknown_means(k: Known, w: World, at: spec_fn(int) -> int, x: int)
    requires
        fits(k, w, at) && 0 <= x < k.us@.len(),
    ensures
        stands_for(w, k.us@[x], at, at(x)),
{
    reveal(mean);
}

/// The unknown that stands for parameter `p`.
fn find_param(k: &Known, p: u64) -> (r: Option<usize>)
    ensures
        r matches Some(x) ==> x < k.us@.len() && k.us@[x as int] == Unknown::Param(p),
{
    let mut i: usize = 0;
    while i < k.us.len()
        invariant
            i <= k.us@.len(),
        decreases k.us@.len() - i,
    {
        if let Unknown::Param(q) = &k.us[i] {
            if *q == p {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- Linear terms
/// `acc + c * v` at a point.
fn add_var(k: &Known, acc: &Inequality, c: i64, v: &VarData, pt: &Vec<Inequality>) -> (r: Option<
    Inequality,
>)
    requires
        point_in(pt@, k.us@.len() as int) && row_in(*acc, k.us@.len() as int),
    ensures
        r matches Some(s) ==> row_in(s, k.us@.len() as int),
        r matches Some(s) ==> forall|w: World, at: spec_fn(int) -> int| #[trigger]
            fits(*k, w, at) ==> (var_val(w.args, point_of(pt@, at), v.den()) matches Some(y)
                && s.value(at) == acc.value(at) + c * y),
{
    proof {
        reveal(point_in);
    }
    match v {
        VarData::Dim(d) => {
            if *d >= pt.len() as u64 {
                return None;
            }
            let ghost of = pt@[*d as int];
            assert(row_in(of, k.us@.len() as int));
            row_sum(acc, &pt[*d as usize], c as i128)
        },
        VarData::Param(p) => {
            let x = find_param(k, p.0)?;
            proof {
                assert forall|w: World, at: spec_fn(int) -> int| #[trigger]
                    fits(*k, w, at) implies var_val(w.args, point_of(pt@, at), v.den()) == Some(
                    at(x as int),
                ) by {
                    lemma_unknown_means(*k, w, at, x as int);
                }
            }
            row_sum(acc, &unknown_row(x), c as i128)
        },
        VarData::ItemDiv(_) | VarData::ItemMod(_) => None,
    }
}

/// A linear term at a point: every parameter that it names has to be known, and it has no runtime
/// stride and no item digit.
pub fn linear_row(k: &Known, l: &LinearData, pt: &Vec<Inequality>) -> (r: Option<Inequality>)
    requires
        point_in(pt@, k.us@.len() as int),
    ensures
        r matches Some(s) ==> shows(
            *k,
            s,
            |w: World, at: spec_fn(int) -> int| eval_linear(w.args, point_of(pt@, at), l.den()),
        ),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    proof {
        reveal(point_in);
        reveal(shows);
    }
    let mut acc = Inequality { terms: Vec::new(), constant: l.constant as i128 };
    let ghost d = l.den();
    proof {
        reveal(row_in);
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() && d == l.den(),
            point_in(pt@, k.us@.len() as int) && row_in(acc, k.us@.len() as int),
            forall|w: World, at: spec_fn(int) -> int| #[trigger]
                fits(*k, w, at) ==> sum_terms(w.args, point_of(pt@, at), d.terms, i as nat) == Some(
                    acc.value(at) - d.constant,
                ),
        decreases l.terms@.len() - i,
    {
        let t = &l.terms[i];
        assert(d.terms[i as int] == (t.0 as int, t.1.den()));
        acc = add_var(k, &acc, t.0, &t.1, pt)?;
        i += 1;
    }
    assert(d.terms.len() == i && d.stride_terms.len() == 0);
    Some(acc)
}

// ---------------------------------------------------------------- Index words
/// Whether two rows are the same data.
pub fn same_row(a: &Inequality, b: &Inequality) -> (ok: bool)
    ensures
        ok ==> a.constant == b.constant && a.terms@ == b.terms@,
{
    if a.constant != b.constant || a.terms.len() != b.terms.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.terms.len()
        invariant
            i <= a.terms@.len() && a.terms@.len() == b.terms@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] a.terms@[j] == b.terms@[j],
        decreases a.terms@.len() - i,
    {
        if a.terms[i].0 != b.terms[i].0 || a.terms[i].1 != b.terms[i].1 {
            return false;
        }
        i += 1;
    }
    assert(a.terms@ =~= b.terms@);
    true
}

/// `r` again.
pub fn copy_row(r: &Inequality) -> (s: Inequality)
    ensures
        s.constant == r.constant && s.terms@ == r.terms@,
        forall|at: spec_fn(int) -> int| #[trigger] s.value(at) == r.value(at),
        forall|n: int| row_in(*r, n) ==> #[trigger] row_in(s, n),
{
    let mut terms: Vec<(i128, usize)> = Vec::new();
    while terms.len() < r.terms.len()
        invariant
            terms@.len() <= r.terms@.len(),
            terms@ =~= r.terms@.take(terms@.len() as int),
        decreases r.terms@.len() - terms@.len(),
    {
        let t = r.terms[terms.len()];
        terms.push(t);
    }
    proof {
        assert(terms@ =~= r.terms@);
        reveal(row_in);
    }
    Inequality { terms, constant: r.constant }
}

/// The rows again.
pub fn copy_rows(rs: &Vec<Inequality>) -> (r: Vec<Inequality>) {
    let mut all: Vec<Inequality> = Vec::new();
    let mut i: usize = 0;
    while i < rs.len()
        decreases rs@.len() - i,
    {
        all.push(copy_row(&rs[i]));
        i += 1;
    }
    all
}

/// Whether the lists have the same rows, one for one.
pub fn same_rows(a: &Vec<Inequality>, b: &Vec<Inequality>) -> (r: bool) {
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        decreases a@.len() - i,
    {
        if i >= b.len() || !same_row(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Every row names one of the first `n` unknowns.
pub fn check_point_in(rows: &Vec<Inequality>, n: usize) -> (ok: bool)
    ensures
        ok ==> point_in(rows@, n as int),
{
    proof {
        reveal(point_in);
    }
    let mut i: usize = 0;
    while i < rows.len()
        invariant
            i <= rows@.len(),
            forall|j: int| 0 <= j < i ==> row_in(#[trigger] rows@[j], n as int),
        decreases rows@.len() - i,
    {
        proof {
            reveal(point_in);
        }
        if !check_row_in(&rows[i], n) {
            return false;
        }
        i += 1;
    }
    true
}

/// Unknown `u` is the word `wd` at the entry `e`.
spec fn is_word(u: Unknown, wd: WordData, e: Inequality) -> bool {
    u matches Unknown::Word { buffer, kind, entry } && buffer == wd.buffer.0 && kind.den()
        == wd.kind.den() && entry.constant == e.constant && entry.terms@ == e.terms@
}

/// The unknown that stands for the word `wd` at `entry`.
fn find_word(k: &Known, wd: &WordData, entry: &Inequality) -> (r: Option<usize>)
    ensures
        r matches Some(x) ==> x < k.us@.len() && is_word(k.us@[x as int], *wd, *entry),
{
    let mut i: usize = 0;
    while i < k.us.len()
        invariant
            i <= k.us@.len(),
        decreases k.us@.len() - i,
    {
        if let Unknown::Word { buffer, kind, entry: e } = &k.us[i] {
            if *buffer == wd.buffer.0 && kind_eq(kind, &wd.kind) && same_row(e, entry) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// A word at a point is the word of its table at the entry of its index.
proof fn lemma_word_stands(
    w: World,
    at: spec_fn(int) -> int,
    u: Unknown,
    wd: WordData,
    pt: Point,
    e: Inequality,
    v: int,
)
    requires
        is_word(u, wd, e) && eval_linear(w.args, pt, wd.index.den()) == Some(e.value(at)),
    ensures
        stands_for(w, u, at, v) == (word_value(w.m, w.args, pt, wd.den()) == Some(v)),
{
}

/// A word of an unsigned kind is 0 or more, and one byte at most 255.
proof fn lemma_word_range(kind: WordKind, bs: Seq<u8>)
    ensures
        !(kind is I32 || kind is I64) ==> decode_word(kind, bs) >= 0,
        kind is U8 ==> decode_word(kind, bs) <= 255,
{
}

/// The word `wd` at the point `pt`, which has a value there: if it is new it becomes an unknown,
/// with the range of its kind.
fn meet_word(
    k: &mut Known,
    wd: &WordData,
    pt: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (ok: bool)
    requires
        known_in(*old(k), hyp) && point_in(pt@, old(k).us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*old(k), w, at) ==> word_value(
                w.m,
                w.args,
                point_of(pt@, at),
                wd.den(),
            ) is Some,
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    proof {
        reveal(shows);
        reveal(point_in);
    }
    let entry = match linear_row(k, &wd.index, pt) {
        Some(e) => e,
        None => return false,
    };
    if find_word(k, wd, &entry).is_some() {
        return true;
    }
    let x = k.us.len();
    let ghost e = entry;
    let u = Unknown::Word { buffer: wd.buffer.0, kind: wd.kind, entry };
    proof {
        assert(is_word(u, *wd, e));
        assert forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*k, w, at) implies exists|v: int| #[trigger]
            stands_for(w, u, at, v) by {
            let p = point_of(pt@, at);
            let v = word_value(w.m, w.args, p, wd.den())->0;
            lemma_word_stands(w, at, u, *wd, p, e, v);
            assert(stands_for(w, u, at, v));
        }
    }
    k.meet_unknown(u, Ghost(hyp));
    let signed = match wd.kind {
        WordKindData::I32 | WordKindData::I64 => true,
        _ => false,
    };
    if !signed {
        let r = unknown_row(x);
        proof {
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*k, w, at) implies r.value(at) >= 0 by {
                lemma_unknown_range(*k, w, at, x as int);
            }
        }
        k.learn(r, Ghost(hyp));
    }
    let byte = match wd.kind {
        WordKindData::U8 => true,
        _ => false,
    };
    if byte {
        let (most, one) = (Inequality { terms: Vec::new(), constant: 255 }, unknown_row(x));
        if let Some(r) = row_sum(&most, &one, -1) {
            proof {
                assert(row_in(most, k.us@.len() as int)) by {
                    reveal(row_in);
                }
                assert(row_in(one, k.us@.len() as int));
                assert forall|w: World, at: spec_fn(int) -> int|
                    hyp(w) && #[trigger] fits(*k, w, at) implies r.value(at) >= 0 by {
                    lemma_unknown_range(*k, w, at, x as int);
                }
            }
            k.learn(r, Ghost(hyp));
        }
    }
    true
}

/// The range of an unknown that is a word.
proof fn lemma_unknown_range(k: Known, w: World, at: spec_fn(int) -> int, x: int)
    requires
        fits(k, w, at) && 0 <= x < k.us@.len(),
    ensures
        k.us@[x] matches Unknown::Word { kind, .. } ==> (!(kind is I32 || kind is I64) ==> at(x)
            >= 0) && (kind is U8 ==> at(x) <= 255),
{
    lemma_unknown_means(k, w, at, x);
    if let Unknown::Word { buffer, kind, entry } = k.us@[x] {
        let kd = kind.den();
        let a = addr_plus(w.args.base[BufferId(buffer as nat)], word_width(kd) * entry.value(at));
        lemma_word_range(kd, read_bytes(w.m, a, word_width(kd))->0);
    }
}

/// A sum of words that has a value has one for each word.
proof fn lemma_each_word(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat, j: int)
    requires
        sum_words(m, args, pt, ws, n) is Some && 0 <= j < n <= ws.len(),
    ensures
        word_value(m, args, pt, ws[j].1) is Some,
    decreases n,
{
    if j < n - 1 {
        lemma_each_word(m, args, pt, ws, (n - 1) as nat, j);
    }
}

/// A larger state extends all that the smaller one did, and a point of the smaller is one of the
/// larger.
proof fn lemma_extends_more(n: Known, k: Known, o: Known, pt: Seq<Inequality>)
    requires
        extends(n, k) && extends(k, o) && point_in(pt, k.us@.len() as int),
    ensures
        extends(n, o) && point_in(pt, n.us@.len() as int),
{
    reveal(point_in);
    assert forall|i: int| 0 <= i < pt.len() implies row_in(
        #[trigger] pt[i],
        n.us@.len() as int,
    ) by {
        lemma_row_in_more(pt[i], k.us@.len() as int, n.us@.len() as int);
    }
}

// ---------------------------------------------------------------- Terms with index words
/// A term with its index words at a point, where the caller knows that it has a value: a word that
/// is new becomes an unknown.
pub fn affine_row(
    k: &mut Known,
    a: &AffineData,
    pt: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (r: Option<Inequality>)
    requires
        known_in(*old(k), hyp) && point_in(pt@, old(k).us@.len() as int),
        forall|w: World, at: spec_fn(int) -> int|
            hyp(w) && #[trigger] fits(*old(k), w, at) ==> eval_affine(
                w.m,
                w.args,
                point_of(pt@, at),
                a.den(),
            ) is Some,
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        r matches Some(s) ==> shows(
            *final(k),
            s,
            |w: World, at: spec_fn(int) -> int|
                eval_affine(w.m, w.args, point_of(pt@, at), a.den()),
        ),
{
    let ghost d = a.den();
    let ghost first = *k;
    let mut j: usize = 0;
    while j < a.words.len()
        invariant
            j <= a.words@.len() && d == a.den() && first == *old(k),
            known_in(*k, hyp) && extends(*k, first) && point_in(pt@, k.us@.len() as int),
            forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(first, w, at) ==> eval_affine(
                    w.m,
                    w.args,
                    point_of(pt@, at),
                    d,
                ) is Some,
        decreases a.words@.len() - j,
    {
        let wd = &a.words[j].1;
        let ghost before = *k;
        proof {
            assert(d.words[j as int].1 == wd.den());
            assert forall|w: World, at: spec_fn(int) -> int|
                hyp(w) && #[trigger] fits(*k, w, at) implies word_value(
                w.m,
                w.args,
                point_of(pt@, at),
                wd.den(),
            ) is Some by {
                lemma_extends_fits(*k, first, w, at);
                let p = point_of(pt@, at);
                lemma_each_word(w.m, w.args, p, d.words, d.words.len(), j as int);
            }
        }
        let ok = meet_word(k, wd, pt, Ghost(hyp));
        proof {
            lemma_extends_more(*k, before, first, pt@);
        }
        if !ok {
            return None;
        }
        j += 1;
    }
    known_affine_row(k, a, pt, false)
}

/// `r` is the term's linear part and its first `j` words, at the point.
#[verifier::opaque]
spec fn sums_to(k: Known, d: Affine, pt: Seq<Inequality>, j: nat, r: Inequality) -> bool {
    &&& row_in(r, k.us@.len() as int)
    &&& forall|w: World, at: spec_fn(int) -> int| #[trigger]
        fits(k, w, at) ==> match (
            eval_linear(w.args, point_of(pt, at), d.linear),
            sum_words(w.m, w.args, point_of(pt, at), d.words, j),
        ) {
            (Some(x), Some(y)) => x + y == r.value(at),
            _ => false,
        }
}

/// Unknown `x` is the word `wd` at the point.
#[verifier::opaque]
spec fn word_is(k: Known, wd: Word, pt: Seq<Inequality>, x: int) -> bool {
    &&& 0 <= x < k.us@.len()
    &&& forall|w: World, at: spec_fn(int) -> int| #[trigger]
        fits(k, w, at) ==> word_value(w.m, w.args, point_of(pt, at), wd) == Some(at(x))
}

/// One word more.
proof fn lemma_sums_step(
    k: Known,
    d: Affine,
    pt: Seq<Inequality>,
    j: int,
    r: Inequality,
    x: int,
    s: Inequality,
)
    requires
        0 <= j < d.words.len() && sums_to(k, d, pt, j as nat, r),
        word_is(k, d.words[j].1, pt, x) && row_in(s, k.us@.len() as int),
        forall|at: spec_fn(int) -> int| #[trigger]
            s.value(at) == r.value(at) + d.words[j].0 * at(x),
    ensures
        sums_to(k, d, pt, (j + 1) as nat, s),
{
    reveal(sums_to);
    reveal(word_is);
}

/// Whether two rows have one value in every world that fits.
pub fn show_same(k: &Known, x: &Inequality, y: &Inequality) -> (ok: bool)
    ensures
        ok ==> forall|w: World, at: spec_fn(int) -> int| #[trigger]
            fits(*k, w, at) ==> x.value(at) == y.value(at),
{
    let (up, down) = match (row_sum(x, y, -1), row_sum(y, x, -1)) {
        (Some(u), Some(d)) => (u, d),
        _ => return false,
    };
    if !show(k, &up) || !show(k, &down) {
        return false;
    }
    proof {
        assert forall|w: World, at: spec_fn(int) -> int| #[trigger] fits(*k, w, at) implies x.value(
            at,
        ) == y.value(at) by {
            assert(up.value(at) == x.value(at) + -1 * y.value(at));
            assert(down.value(at) == y.value(at) + -1 * x.value(at));
        }
    }
    true
}

/// A known word of the table of `wd` whose entry is shown to be `entry`, though it is written by
/// other unknowns.
fn find_tied_word(k: &Known, wd: &WordData, entry: &Inequality) -> (r: Option<usize>)
    ensures
        r matches Some(x) ==> x < k.us@.len() && (k.us@[x as int] matches Unknown::Word {
            buffer,
            kind,
            entry: e,
        } && buffer == wd.buffer.0 && kind.den() == wd.kind.den() && forall|
            w: World,
            at: spec_fn(int) -> int,
        | #[trigger]
            fits(*k, w, at) ==> e.value(at) == entry.value(at)),
{
    let mut i: usize = 0;
    while i < k.us.len()
        invariant
            i <= k.us@.len(),
        decreases k.us@.len() - i,
    {
        if let Unknown::Word { buffer, kind, entry: e } = &k.us[i] {
            if *buffer == wd.buffer.0 && kind_eq(kind, &wd.kind) && show_same(k, e, entry) {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// The unknown that is the word `wd` at the point, if it is known. `tied`: as a word at an entry
/// that is shown to be the same one, too.
fn word_unknown(k: &Known, wd: &WordData, pt: &Vec<Inequality>, tied: bool) -> (r: Option<usize>)
    requires
        point_in(pt@, k.us@.len() as int),
    ensures
        r matches Some(x) ==> word_is(*k, wd.den(), pt@, x as int),
{
    proof {
        reveal(shows);
        reveal(point_in);
    }
    let entry = linear_row(k, &wd.index, pt)?;
    let x = match find_word(k, wd, &entry) {
        Some(x) => x,
        None => {
            if !tied {
                return None;
            }
            let x = find_tied_word(k, wd, &entry)?;
            proof {
                reveal(word_is);
                assert forall|w: World, at: spec_fn(int) -> int| #[trigger]
                    fits(*k, w, at) implies word_value(w.m, w.args, point_of(pt@, at), wd.den())
                    == Some(at(x as int)) by {
                    lemma_unknown_means(*k, w, at, x as int);
                    if let Unknown::Word { entry: e, .. } = k.us@[x as int] {
                        assert(e.value(at) == entry.value(at));
                    }
                }
            }
            return Some(x);
        },
    };
    proof {
        reveal(word_is);
        assert forall|w: World, at: spec_fn(int) -> int| #[trigger]
            fits(*k, w, at) implies word_value(w.m, w.args, point_of(pt@, at), wd.den()) == Some(
            at(x as int),
        ) by {
            lemma_unknown_means(*k, w, at, x as int);
            let p = point_of(pt@, at);
            lemma_word_stands(w, at, k.us@[x as int], *wd, p, entry, at(x as int));
        }
    }
    Some(x)
}

/// The same for a term whose words are all known already: nobody has to know that it has a value.
/// `tied` as for `word_unknown`.
pub fn known_affine_row(k: &Known, a: &AffineData, pt: &Vec<Inequality>, tied: bool) -> (r: Option<
    Inequality,
>)
    requires
        point_in(pt@, k.us@.len() as int),
    ensures
        r matches Some(s) ==> shows(
            *k,
            s,
            |w: World, at: spec_fn(int) -> int|
                eval_affine(w.m, w.args, point_of(pt@, at), a.den()),
        ),
{
    proof {
        reveal(point_in);
        reveal(shows);
    }
    let ghost d = a.den();
    let mut acc = linear_row(k, &a.linear, pt)?;
    assert(sums_to(*k, d, pt@, 0, acc)) by {
        reveal(sums_to);
    }
    let mut j: usize = 0;
    while j < a.words.len()
        invariant
            j <= a.words@.len() && d == a.den(),
            point_in(pt@, k.us@.len() as int) && sums_to(*k, d, pt@, j as nat, acc),
        decreases a.words@.len() - j,
    {
        let (c, wd) = (a.words[j].0, &a.words[j].1);
        assert(d.words[j as int] == (c as int, wd.den()));
        let x = word_unknown(k, wd, pt, tied)?;
        let one = unknown_row(x);
        let next = row_sum(&acc, &one, c as i128)?;
        proof {
            assert(row_in(acc, k.us@.len() as int) && x < k.us@.len()) by {
                reveal(sums_to);
                reveal(word_is);
            }
            assert(row_in(one, k.us@.len() as int));
            assert forall|at: spec_fn(int) -> int| #[trigger]
                next.value(at) == acc.value(at) + d.words[j as int].0 * at(x as int) by {
                assert(one.value(at) == at(x as int));
            }
            lemma_sums_step(*k, d, pt@, j as int, acc, x as int, next);
        }
        acc = next;
        j += 1;
    }
    assert(d.words.len() == j);
    proof {
        reveal(sums_to);
    }
    Some(acc)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn row(terms: &[(i128, usize)], constant: i128) -> Inequality {
        Inequality {
            terms: terms.to_vec(),
            constant,
        }
    }

    fn data(r: Option<Inequality>) -> Option<(Vec<(i128, usize)>, i128)> {
        r.map(|r| (r.terms, r.constant))
    }

    fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
        LinearData {
            constant,
            terms,
            stride_terms: vec![],
        }
    }

    /// `2 + table[4 * pt[0] + 1]`.
    fn read(kind: WordKindData) -> AffineData {
        let word = WordData {
            buffer: BufferIx(7),
            index: linear(1, vec![(4, VarData::Dim(0))]),
            kind,
        };
        AffineData {
            linear: linear(2, vec![]),
            words: vec![(1, word)],
        }
    }

    /// Parameter 3 and the first point's coordinate 0.
    fn known() -> Known {
        Known {
            us: vec![Unknown::Param(3), Unknown::Dim(0, 0)],
            rows: vec![],
            hints: Hints {
                active: vec![],
                solved: vec![],
                taken: 0,
                never: None,
            },
        }
    }

    /// Terms stay in order, one factor an unknown, and none is 0. A number that does not fit is no
    /// answer.
    #[test]
    fn a_sum_is_in_order() {
        let (a, b) = (row(&[(2, 0), (3, 2)], 5), row(&[(1, 0), (1, 1), (4, 3)], 1));
        let sum = Some((vec![(-2, 1), (3, 2), (-8, 3)], 3));
        assert_eq!(data(row_sum(&a, &b, -2)), sum);
        assert!(row_sum(&a, &row(&[(i128::MAX, 0)], 0), 1).is_none());
        assert!(row_sum(&a, &row(&[], i128::MAX), 2).is_none());
    }

    /// A parameter and a coordinate have rows; an unknown parameter, a missing coordinate, an item
    /// digit and a runtime stride have none.
    #[test]
    fn a_linear_term_is_a_row() {
        let (k, pt) = (known(), vec![row(&[(1, 1)], 6)]);
        let of = |v: VarData| linear(9, vec![(5, v), (2, VarData::Param(ParamIx(3)))]);
        let got = linear_row(&k, &of(VarData::Dim(0)), &pt);
        assert_eq!(data(got), Some((vec![(2, 0), (5, 1)], 39)));
        for v in [
            VarData::Dim(1),
            VarData::Param(ParamIx(4)),
            VarData::ItemDiv(8),
            VarData::ItemMod(8),
        ] {
            assert!(linear_row(&k, &of(v), &pt).is_none());
        }
        let mut strided = of(VarData::Dim(0));
        strided.stride_terms = vec![(0, 3)];
        assert!(linear_row(&k, &strided, &pt).is_none());
    }

    /// A word becomes one unknown with the range of its kind; the same entry read again is the same
    /// unknown, and another entry or kind is not.
    #[test]
    fn a_word_is_met_once() {
        for (kind, rows) in [
            (WordKindData::U8, 2),
            (WordKindData::U32, 1),
            (WordKindData::U64, 1),
            (WordKindData::I32, 0),
            (WordKindData::I64, 0),
        ] {
            let (mut k, pt) = (known(), vec![row(&[(1, 1)], 0)]);
            assert!(known_affine_row(&k, &read(kind), &pt, false).is_none());
            for _ in 0..2 {
                let got = affine_row(&mut k, &read(kind), &pt, Ghost::assume_new());
                assert_eq!(data(got), Some((vec![(1, 2)], 2)));
                assert_eq!((k.us.len(), k.rows.len()), (3, rows));
            }
            assert!(known_affine_row(&k, &read(kind), &pt, false).is_some());
            assert!(known_affine_row(&k, &read(kind), &vec![row(&[(1, 1)], 1)], false).is_none());
        }
        let (mut k, pt) = (known(), vec![row(&[(1, 1)], 0)]);
        for kind in [WordKindData::U32, WordKindData::I32] {
            assert!(affine_row(&mut k, &read(kind), &pt, Ghost::assume_new()).is_some());
        }
        assert_eq!(k.us.len(), 4);
    }
}
