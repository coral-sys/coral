//! **A law that holds where its guards do, over two coordinates.** The laws of
//! [`laws`](super::laws) are about one row, and hold whatever a guard says. A list of blocks needs
//! more: place `k` holds run `r` where `begins[r] <= k < begins[r + 1]`, and after the last block a
//! place holds the empty word. So a [`GuardedLaw`] speaks of `x` in `0 .. n` and `y` in `0 .. m`,
//! and its guards, like its conclusion, are sums over the block's words.
//!
//! Verified startup finds by its numbers that a fact of the plan is such a law ([`is_guarded`]),
//! once for each plan. The law then gives the fact in every memory that has the block where the
//! upload leaves it (`lemma_guarded_by`).
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::record_uploads::BlockUpload;
#[cfg(verus_keep_ghost)]
use super::super::{
    eval::params_are,
    fact_in,
    page_words::lemma_buffer_word,
    record_check::{block_in, parts_inside},
    record_uploads::upload_ends,
    record_writer::{lies_in, placed},
};
#[cfg(verus_keep_ghost)]
use super::{
    laws::{by_value, names_param_of},
    lemma_placed_word,
};
use coral_plan_ir::data::{kind_width, AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::terms::kind_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    data::{affines_den, linears_den},
    ids::BufferIx,
};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::column_at;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, eval_linear, guards_defined, guards_hold, in_box, sum_strides, sum_terms,
    sum_words, var_val, word_value, word_width, Args, DimId, Linear, Mem, ParamId, Point, Var,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
pub use coral_plan_dataflow::guarded_words::{Flat, GuardedLaw, Spot, WordSum};
#[cfg(verus_keep_ghost)]
pub use coral_plan_dataflow::guarded_words::{
    flat_value, guarded_holds, guards_true, in_law, law_reads, reach_fits, reach_value, spot_fits,
    spot_word, spots_value,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The numbers of a term
/// Coordinate `i` of a point, 0 where it has none.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn coord(q: Point, i: int) -> int {
    if i < q.len() {
        q[i]
    } else {
        0
    }
}

/// `l` has the value of `s` at every point of `dims` coordinates.
#[verifier::opaque]
pub open spec fn flat_reads(l: Linear, dims: nat, s: Flat) -> bool {
    forall|params: Seq<i64>, args: Args, q: Point|
        #![trigger params_are(params, args), eval_linear(args, q, l)]
        params_are(params, args) && names_param_of(params, s.by) && q.len() == dims ==> eval_linear(
            args,
            q,
            l,
        ) == Some(flat_value(s, params, coord(q, 0), coord(q, 1)))
}

/// The first `n` terms of `l` add up to `s` without its constant.
#[verifier::opaque]
spec fn flat_terms(l: Linear, n: nat, rank: nat, s: Flat) -> bool {
    forall|params: Seq<i64>, args: Args, q: Point|
        #![trigger params_are(params, args), sum_terms(args, q, l.terms, n)]
        params_are(params, args) && names_param_of(params, s.by) && q.len() == rank ==> sum_terms(
            args,
            q,
            l.terms,
            n,
        ) == Some(flat_value(s, params, coord(q, 0), coord(q, 1)) - s.c)
}

/// `next` is `s` plus `k` times the variable `v`, which `s` does not have.
spec fn flat_next(s: Flat, next: Flat, k: int, v: Var, rank: nat) -> bool {
    ||| v == Var::Dim(DimId(0)) && rank > 0 && s.x == 0 && next.x == k && next == (Flat {
        x: next.x,
        ..s
    })
    ||| v == Var::Dim(DimId(1)) && rank > 1 && s.y == 0 && next.y == k && next == (Flat {
        y: next.y,
        ..s
    })
    ||| s.by is None && next == (Flat { by: next.by, ..s }) && (next.by matches Some(p) && p.0 == k
        && v == Var::Param(ParamId(p.1 as nat)))
}

/// The step from `n` terms to one more.
proof fn lemma_flat_term(l: Linear, n: nat, rank: nat, s: Flat, next: Flat)
    requires
        n < l.terms.len(),
        flat_terms(l, n, rank, s),
        flat_next(s, next, l.terms[n as int].0, l.terms[n as int].1, rank),
    ensures
        flat_terms(l, n + 1, rank, next),
{
    reveal(flat_terms);
    let (k, v) = l.terms[n as int];
    assert forall|params: Seq<i64>, args: Args, q: Point|
        #![trigger params_are(params, args), sum_terms(args, q, l.terms, n + 1)]
        params_are(params, args) && names_param_of(params, next.by) && q.len()
            == rank implies sum_terms(args, q, l.terms, n + 1) == Some(
        flat_value(next, params, coord(q, 0), coord(q, 1)) - next.c,
    ) by {
        reveal(params_are);
        assert(sum_terms(args, q, l.terms, n) == Some(
            flat_value(s, params, coord(q, 0), coord(q, 1)) - s.c,
        ));
        lemma_mul_basics(coord(q, 0));
        lemma_mul_basics(coord(q, 1));
        assert(var_val(args, q, v) is Some);
    }
}

/// `l` as a `Flat`. `None` if it has another form.
fn flat_of(l: &LinearData, rank: usize) -> (r: Option<Flat>)
    ensures
        r matches Some(s) ==> flat_reads(l.den(), rank as nat, s) && s.c == l.constant,
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut s = Flat { c: l.constant, x: 0, y: 0, by: None };
    let mut j: usize = 0;
    proof {
        reveal(flat_terms);
        assert forall|params: Seq<i64>, args: Args, q: Point|
            #![trigger params_are(params, args), sum_terms(args, q, l.den().terms, 0)]
            params_are(params, args) && names_param_of(params, s.by) && q.len()
                == rank implies sum_terms(args, q, l.den().terms, 0) == Some(
            flat_value(s, params, coord(q, 0), coord(q, 1)) - s.c,
        ) by {
            lemma_mul_basics(coord(q, 0));
            lemma_mul_basics(coord(q, 1));
        }
    }
    while j < l.terms.len()
        invariant
            j <= l.terms@.len() == l.den().terms.len(),
            s.c == l.constant,
            flat_terms(l.den(), j as nat, rank as nat, s),
        decreases l.terms@.len() - j,
    {
        let (k, v) = &l.terms[j];
        let next = match v {
            VarData::Dim(0) if rank > 0 && s.x == 0 => Flat { x: *k, ..s },
            VarData::Dim(1) if rank > 1 && s.y == 0 => Flat { y: *k, ..s },
            VarData::Param(p) if s.by.is_none() => Flat { by: Some((*k, p.0)), ..s },
            _ => return None,
        };
        proof {
            assert(l.den().terms[j as int] == (*k as int, v.den()));
            lemma_flat_term(l.den(), j as nat, rank as nat, s, next);
        }
        s = next;
        j += 1;
    }
    proof {
        lemma_flat_whole(l.den(), rank as nat, s);
    }
    Some(s)
}

/// All terms together with the constant are the whole of `l`.
proof fn lemma_flat_whole(l: Linear, rank: nat, s: Flat)
    requires
        flat_terms(l, l.terms.len(), rank, s) && l.constant == s.c && l.stride_terms.len() == 0,
    ensures
        flat_reads(l, rank, s),
{
    reveal(flat_terms);
    reveal(flat_reads);
    assert forall|params: Seq<i64>, args: Args, q: Point|
        #![trigger params_are(params, args), eval_linear(args, q, l)]
        params_are(params, args) && names_param_of(params, s.by) && q.len()
            == rank implies eval_linear(args, q, l) == Some(
        flat_value(s, params, coord(q, 0), coord(q, 1)),
    ) by {
        assert(sum_terms(args, q, l.terms, l.terms.len()) == Some(
            flat_value(s, params, coord(q, 0), coord(q, 1)) - s.c,
        ));
        assert(sum_strides(args, q, l.stride_terms, 0) == Some(0int));
    }
}

/// Whether `a` and `b` differ at most in their constants.
fn same_flat(a: &Flat, b: &Flat) -> (r: bool)
    ensures
        r ==> *a == (Flat { c: a.c, ..*b }),
{
    a.x == b.x && a.y == b.y && match (a.by, b.by) {
        (None, None) => true,
        (Some(x), Some(y)) => x.0 == y.0 && x.1 == y.1,
        _ => false,
    }
}

// ---------------------------------------------------------------- A fact is a guarded law
/// Word `w` of a fact is the block's word `p` at the same point, where upload `u` leaves the block.
#[verifier::opaque]
pub open spec fn spot_is(w: WordData, dims: nat, p: Spot, u: BlockUpload) -> bool {
    &&& w.kind.den() == p.kind.den()
    &&& i64::MIN <= w.index.constant - p.at.c <= i64::MAX
    &&& flat_reads(w.index.den(), dims, Flat { c: w.index.constant, ..p.at })
    &&& exists|i: int| 0 <= i < upload_ends(u).len() && #[trigger] spot_lies(w, p, u, i)
}

/// The table of `p` lies in place `i` where `u` leaves the block, and `w` counts from the table's
/// first word.
// verus-lint: allow(no-new-open-spec): five comparisons
pub open spec fn spot_lies(w: WordData, p: Spot, u: BlockUpload, i: int) -> bool {
    let (e, w0) = (upload_ends(u)[i], w.index.constant - p.at.c);
    &&& e.buffer == w.buffer && w0 >= 0 && p.from == e.start + w0 * word_width(p.kind.den())
    &&& p.from + p.room * word_width(p.kind.den()) <= e.end
}

/// Decides `spot_is`.
fn is_spot(w: &WordData, rank: usize, p: &Spot, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> spot_is(*w, rank as nat, *p, *u),
{
    let Some(s) = flat_of(&w.index, rank) else { return false };
    let Some(w0) = w.index.constant.checked_sub(p.at.c) else { return false };
    if !same_flat(&s, &p.at) || !kind_eq(&w.kind, &p.kind) || w0 < 0 {
        return false;
    }
    let width = kind_width(&p.kind);
    let (Some(off), Some(len)) = (
        (w0 as u64).checked_mul(width),
        (p.room as u64).checked_mul(width),
    ) else { return false };
    let own = if w.buffer.0 == u.dev.0 {
        0usize
    } else if w.buffer.0 == u.slot.0 {
        1usize
    } else {
        return false;
    };
    let (from, start, end) = (p.from as u64, u.part.start as u64, u.part.end as u64);
    if from < start || from - start != off || end < from || end - from < len {
        return false;
    }
    proof {
        reveal(spot_is);
        assert(upload_ends(*u)[own as int].buffer == w.buffer);
        assert(spot_lies(*w, *p, *u, own as int));
    }
    true
}

/// Term `a` of a fact is the sum `l` at the same point, up to a constant.
#[verifier::opaque]
pub open spec fn reach_is(a: AffineData, dims: nat, l: WordSum, u: BlockUpload) -> bool {
    &&& flat_reads(a.linear.den(), dims, Flat { c: a.linear.constant, ..l.sum })
    &&& a.words@.len() == l.words@.len()
    &&& forall|i: int|
        0 <= i < a.words@.len() ==> (#[trigger] a.words@[i]).0 == l.words@[i].0 && spot_is(
            a.words@[i].1,
            dims,
            l.words@[i].1,
            u,
        )
}

/// Decides `reach_is`.
fn is_reach(a: &AffineData, rank: usize, l: &WordSum, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> reach_is(*a, rank as nat, *l, *u),
{
    let Some(s) = flat_of(&a.linear, rank) else { return false };
    if !same_flat(&s, &l.sum) || a.words.len() != l.words.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() == l.words@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] a.words@[j]).0 == l.words@[j].0 && spot_is(
                    a.words@[j].1,
                    rank as nat,
                    l.words@[j].1,
                    *u,
                ),
        decreases a.words@.len() - i,
    {
        if a.words[i].0 != l.words[i].0 || !is_spot(&a.words[i].1, rank, &l.words[i].1, u) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(reach_is);
    }
    true
}

/// A bound of a fact's box is `n`, or less.
#[verifier::opaque]
pub open spec fn bound_is(l: LinearData, dims: nat, n: Flat) -> bool {
    n.x == 0 && n.y == 0 && l.constant <= n.c && flat_reads(
        l.den(),
        dims,
        Flat { c: l.constant, ..n },
    )
}

/// Decides `bound_is`.
fn is_bound(l: &LinearData, rank: usize, n: &Flat) -> (r: bool)
    ensures
        r ==> bound_is(*l, rank as nat, *n),
{
    let Some(s) = flat_of(l, rank) else { return false };
    proof {
        reveal(bound_is);
    }
    n.x == 0 && n.y == 0 && l.constant <= n.c && same_flat(&s, n)
}

/// How many coordinates the law has.
// verus-lint: allow(no-new-open-spec): one or two
pub open spec fn law_rank(l: GuardedLaw) -> nat {
    if l.m is Some {
        2
    } else {
        1
    }
}

/// The points, guards and term of a fact are covered by law `l`: the points are the law's or fewer,
/// the guards are the same or stricter, and the term is the law's line or more. `f` has the fact's
/// rank, its bounds, its guards and its term.
#[verifier::opaque]
pub open spec fn points_are(
    f: (u64, Seq<LinearData>, Seq<AffineData>, AffineData),
    l: GuardedLaw,
    u: BlockUpload,
) -> bool {
    let k = law_rank(l);
    &&& f.0 == k && f.1.len() == k && bound_is(f.1[0], k, l.n) && (l.m matches Some(m) ==> bound_is(
        f.1[1],
        k,
        m,
    ))
    &&& f.2.len() == l.guards@.len() && forall|i: int|
        0 <= i < f.2.len() ==> (#[trigger] f.2[i]).linear.constant <= l.guards@[i].sum.c
            && reach_is(f.2[i], k, l.guards@[i], u)
    &&& f.3.linear.constant >= l.line.sum.c && reach_is(f.3, k, l.line, u)
}

/// Decides `points_are`.
pub(super) fn are_points(
    rank: u64,
    f: (&Vec<LinearData>, &Vec<AffineData>, &AffineData),
    l: &GuardedLaw,
    u: &BlockUpload,
) -> (r: bool)
    ensures
        r ==> points_are((rank, f.0@, f.1@, *f.2), *l, *u),
{
    let (bounds, guards, line) = f;
    let k: usize = if l.m.is_some() {
        2
    } else {
        1
    };
    if rank != k as u64 || bounds.len() != k || guards.len() != l.guards.len()
        || line.linear.constant < l.line.sum.c {
        return false;
    }
    if !is_bound(&bounds[0], k, &l.n) || !is_reach(line, k, &l.line, u) {
        return false;
    }
    if let Some(m) = &l.m {
        if !is_bound(&bounds[1], k, m) {
            return false;
        }
    }
    let mut i: usize = 0;
    while i < guards.len()
        invariant
            i <= guards@.len() == l.guards@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] guards@[j]).linear.constant <= l.guards@[j].sum.c
                    && reach_is(guards@[j], k as nat, l.guards@[j], *u),
        decreases guards@.len() - i,
    {
        if guards[i].linear.constant > l.guards[i].sum.c || !is_reach(
            &guards[i],
            k,
            &l.guards[i],
            u,
        ) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(points_are);
    }
    true
}

/// **Fact `a` follows from law `l` by its form**: over the same points or fewer, under the same
/// guards or stricter ones, it asks no more than the law gives.
#[verifier::opaque]
pub open spec fn fact_guarded(a: AssertData, l: GuardedLaw, u: BlockUpload) -> bool {
    a matches AssertData::AllHold { rank, bounds, guards, conclusion } && points_are(
        (rank, bounds@, guards@, conclusion),
        l,
        u,
    )
}

/// Decides `fact_guarded`. `false` says nothing about the fact, since another law may give it.
pub fn is_guarded(a: &AssertData, l: &GuardedLaw, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> fact_guarded(*a, *l, *u),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = a else { return false };
    proof {
        reveal(fact_guarded);
    }
    are_points(*rank, (bounds, guards, conclusion), l, u)
}

// ---------------------------------------------------------------- From a law to the fact, in a
// memory
/// The block is where the upload leaves it, under the record's parameters.
// verus-lint: allow(bytes, no-new-open-spec): the three premises of every lemma below
pub open spec fn block_in_upload_memory(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
) -> bool {
    block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
        && params_are(params, ma.1)
}

/// A word of a fact has the value of the block's word.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_spot_read(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    q: Point,
    w: (WordData, Spot),
)
    requires
        block_in_upload_memory(ma, b, params, u),
        spot_is(w.0, q.len(), w.1, u) && spot_fits(params, w.1, coord(q, 0), coord(q, 1)),
    ensures
        word_value(ma.0, ma.1, q, w.0.den()) == Some(
            spot_word(b, params, w.1, coord(q, 0), coord(q, 1)),
        ),
{
    reveal(spot_is);
    let (w, p, at) = (w.0, w.1, flat_value(w.1.at, params, coord(q, 0), coord(q, 1)));
    let i = choose|i: int| 0 <= i < upload_ends(u).len() && #[trigger] spot_lies(w, p, u, i);
    let w0 = w.index.constant - p.at.c;
    let t = TableAt { buf: w.buffer.0, at: w0 as i64 };
    assert(placed(upload_ends(u), t, p.kind, p.room as int, p.from as int)) by {
        reveal(placed);
        assert(lies_in(upload_ends(u)[i], t, p.kind, p.room as int, p.from as int));
    }
    lemma_placed_word(
        ma.0,
        ma.1,
        upload_ends(u),
        b,
        t,
        column_at(p.from, p.kind, p.room as int),
        at,
    );
    assert(eval_linear(ma.1, q, w.index.den()) == Some(w0 + at)) by {
        reveal(flat_reads);
    }
    lemma_buffer_word(ma.0, ma.1, q, w.index.den(), BufferIx(w.buffer.0), p.kind, w0 + at);
}

/// The first `n` words of a term have the values of the block's words.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_spots_read(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    q: Point,
    al: (AffineData, WordSum),
    n: nat,
)
    requires
        block_in_upload_memory(ma, b, params, u),
        reach_is(al.0, q.len(), al.1, u) && reach_fits(params, al.1, coord(q, 0), coord(q, 1)),
        n <= al.1.words@.len(),
    ensures
        sum_words(ma.0, ma.1, q, al.0.den().words, n) == Some(
            spots_value(b, params, al.1.words@, coord(q, 0), coord(q, 1), n),
        ),
    decreases n,
{
    if n > 0 {
        lemma_spots_read(ma, b, params, u, q, al, (n - 1) as nat);
        reveal(reach_is);
        reveal(reach_fits);
        let (x, y) = (al.0.words@[n - 1], al.1.words@[n - 1]);
        lemma_spot_read(ma, b, params, u, q, (x.1, y.1));
        assert(al.0.den().words[n - 1] == (x.0 as int, x.1.den()));
    }
}

/// A term of a fact has the value of the law's sum, plus the difference of their constants.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_reach_read(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    q: Point,
    al: (AffineData, WordSum),
)
    requires
        block_in_upload_memory(ma, b, params, u),
        reach_is(al.0, q.len(), al.1, u) && reach_fits(params, al.1, coord(q, 0), coord(q, 1)),
    ensures
        eval_affine(ma.0, ma.1, q, al.0.den()) == Some(
            reach_value(b, params, al.1, coord(q, 0), coord(q, 1)) + (al.0.linear.constant
                - al.1.sum.c),
        ),
{
    lemma_spots_read(ma, b, params, u, q, al, al.1.words@.len());
    reveal(reach_is);
    reveal(reach_fits);
    assert(eval_linear(ma.1, q, al.0.linear.den()) == Some(
        flat_value(Flat { c: al.0.linear.constant, ..al.1.sum }, params, coord(q, 0), coord(q, 1)),
    )) by {
        reveal(flat_reads);
    }
}

/// A coordinate that is below a bound of the fact is below the law's.
proof fn lemma_bound_read(args: Args, params: Seq<i64>, q: Point, l: LinearData, n: Flat)
    requires
        params_are(params, args) && names_param_of(params, n.by) && bound_is(l, q.len(), n),
    ensures
        eval_linear(args, q, l.den()) matches Some(v) && v <= flat_value(n, params, 0, 0),
{
    reveal(bound_is);
    reveal(flat_reads);
    lemma_mul_basics(coord(q, 0));
    lemma_mul_basics(coord(q, 1));
}

/// A point of a fact's box is a point of the law.
pub(super) proof fn lemma_box_point(
    args: Args,
    params: Seq<i64>,
    q: Point,
    f: (u64, Seq<LinearData>, Seq<AffineData>, AffineData),
    l: GuardedLaw,
    u: BlockUpload,
)
    requires
        params_are(params, args) && law_reads(params, l) && points_are(f, l, u) && in_box(
            args,
            q,
            f.0 as nat,
            linears_den(f.1),
        ),
    ensures
        q.len() == law_rank(l) && in_law(params, l, coord(q, 0), coord(q, 1)),
{
    reveal(points_are);
    reveal(law_reads);
    let bs = linears_den(f.1);
    assert(bs[0] == f.1[0].den());
    lemma_bound_read(args, params, q, f.1[0], l.n);
    assert(eval_linear(args, q, bs[0]) is Some);
    if let Some(m) = l.m {
        assert(bs[1] == f.1[1].den());
        lemma_bound_read(args, params, q, f.1[1], m);
        assert(eval_linear(args, q, bs[1]) is Some);
    }
}

/// The guards of the fact can be read at a point of the law, and where they hold, the law's do.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_guards_read(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    q: Point,
    f: (u64, Seq<LinearData>, Seq<AffineData>, AffineData),
    l: GuardedLaw,
)
    requires
        block_in_upload_memory(ma, b, params, u),
        points_are(f, l, u) && law_reads(params, l) && q.len() == law_rank(l) && in_law(
            params,
            l,
            coord(q, 0),
            coord(q, 1),
        ),
    ensures
        guards_defined(ma.0, ma.1, q, affines_den(f.2)),
        guards_hold(ma.0, ma.1, q, affines_den(f.2)) ==> guards_true(
            b,
            params,
            l,
            coord(q, 0),
            coord(q, 1),
        ),
        reach_is(f.3, q.len(), l.line, u) && f.3.linear.constant >= l.line.sum.c,
{
    reveal(points_are);
    reveal(law_reads);
    reveal(guards_true);
    let (guards, gs) = (f.2, affines_den(f.2));
    assert forall|i: int| 0 <= i < gs.len() implies #[trigger] eval_affine(ma.0, ma.1, q, gs[i])
        == Some(
        reach_value(b, params, l.guards@[i], coord(q, 0), coord(q, 1)) + (guards[i].linear.constant
            - l.guards@[i].sum.c),
    ) by {
        assert(gs[i] == guards[i].den());
        lemma_reach_read(ma, b, params, u, q, (guards[i], l.guards@[i]));
    }
    if guards_hold(ma.0, ma.1, q, gs) {
        assert forall|i: int| 0 <= i < l.guards@.len() implies reach_value(
            b,
            params,
            #[trigger] l.guards@[i],
            coord(q, 0),
            coord(q, 1),
        ) >= 0 by {
            assert(eval_affine(ma.0, ma.1, q, gs[i]) is Some);
            assert(guards[i].linear.constant <= l.guards@[i].sum.c);
        }
    }
}

/// **If a guarded law holds of the block, its fact holds in every memory that has the block where
/// the upload leaves it.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_guarded_by(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    a: AssertData,
    l: GuardedLaw,
)
    requires
        block_in_upload_memory(ma, b, params, u),
        fact_guarded(a, l, u) && guarded_holds(b, params, l),
    ensures
        fact_in(ma.0, ma.1, a),
{
    reveal(fact_in);
    reveal(AssertData::den);
    reveal(fact_guarded);
    assert(law_reads(params, l)) by {
        reveal(guarded_holds);
    }
    if let AssertData::AllHold { rank, bounds, guards, conclusion } = a {
        let (gs, f) = (affines_den(guards@), (rank, bounds@, guards@, conclusion));
        assert forall|q: Point| #[trigger]
            in_box(ma.1, q, rank as nat, linears_den(bounds@)) implies guards_defined(
            ma.0,
            ma.1,
            q,
            gs,
        ) && (guards_hold(ma.0, ma.1, q, gs) ==> (eval_affine(
            ma.0,
            ma.1,
            q,
            conclusion.den(),
        ) matches Some(c) && c >= 0)) by {
            lemma_box_point(ma.1, params, q, f, l, u);
            lemma_guards_read(ma, b, params, u, q, f, l);
            assert(reach_fits(params, l.line, coord(q, 0), coord(q, 1))) by {
                reveal(law_reads);
            }
            lemma_reach_read(ma, b, params, u, q, (conclusion, l.line));
            if guards_hold(ma.0, ma.1, q, gs) {
                assert(reach_value(b, params, l.line, coord(q, 0), coord(q, 1)) >= 0) by {
                    reveal(guarded_holds);
                }
            }
        }
    }
}

} // verus!
