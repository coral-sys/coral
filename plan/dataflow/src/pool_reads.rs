//! **What an event declares to read of a page pool lies in pages that its rows list**
//! (`reads_listed`).
//!
//! A contract's reads are not its ports. A port says which values a row takes; the reads say which
//! bytes the call may load, and those are more: every row of the captured size, whole tiles, for
//! some kernels the whole last page of a request. A rule about two concurrent calls speaks of the
//! reads, so the ports' own check does not answer it.
//!
//! The view says enough by itself. Its cell lies in the page that one word names, entry
//! `width * s + q` of a page table, for a table row `s` and a place `q` in it; the rest of its
//! offset stays inside one page. And one guard loads the length of row `s`: with a second guard,
//! which splits a place into page and row, or without, it ends the read below that length, so
//! `places * q < lens[s]`. Which coordinates `s` and `q` are, and which guards, is found by the
//! check (`ReadDims`) and asked of nobody.
//!
//! **What follows is the session's**: the table's row `s` lists the pages of batched request `s`,
//! as many as its length needs, and a row without a request has the length 0. So the page is a
//! listed one (coral-runtime-execution, `session/step_pages.rs`).
//!
//! **What it refuses**: a read that goes on to the end of the table's row whatever the length is;
//! one that ends by the length of another row; one whose offset leaves the page. A read over a
//! store whose old pages leave ends by another word than the length, and one of closed blocks by a
//! count: both are refused here, and the second has a theorem of its own (coral-runtime-session,
//! `proved/live_reads.rs`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(clippy::question_mark, reason = "Verus reads the explicit match")]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
use crate::reach_lin::*;
use crate::kept_cache_writes::PagedCacheLayoutData;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{cached_position_bytes, PagedCacheLayout};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::terms::kind_eq;
use coral_plan_analysis::box_ranges::find_box_ranges;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::box_ranges::box_in;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{in_ranges, lemma_const_at, params_in, val_in, within};
use coral_plan_analysis::ranges::{linear_range, Ivl};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
use coral_plan_units::paged_read::TableAt;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
    lemma_mul_nonnegative, lemma_mul_unary_negation,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The statement
/// A pool, the page table by which it is read, and the lengths that end a read.
#[derive(Clone, Copy)]
pub struct PoolRead {
    /// The pool's buffer.
    pub pool: BufferIx,
    /// Bytes a page.
    pub page: i64,
    /// Where in a page the bytes start that the buffer has of it.
    pub lo: i64,
    /// Where they end.
    pub hi: i64,
    /// The page table's buffer; its first word is entry 0 of row 0.
    pub table: BufferIx,
    /// Entries of a row of the table.
    pub width: i64,
    /// The kind of its words.
    pub kind: WordKindData,
    /// The lengths, one a row.
    pub lens: TableAt,
    /// The kind of their words.
    pub lens_kind: WordKindData,
    /// How many there are.
    pub rows: i64,
    /// Places a page.
    pub places: i64,
}

/// Word `i` of kind `kind` of buffer `b`.
// verus-lint: allow(no-new-open-spec): the core's own word at a constant index
pub open spec fn word_at(m: Mem, args: Args, b: u64, kind: WordKindData, i: int) -> Option<int> {
    word_value(
        m,
        args,
        Seq::empty(),
        Word { buffer: BufferId(b as nat), index: lin_c(i), kind: kind.den() },
    )
}

/// The bytes that the pool's buffer has of page `u`.
// verus-lint: allow(no-new-open-spec): two comparisons, which name a page's bytes for the session too
pub open spec fn page_bytes(args: Args, w: PoolRead, u: int) -> ISet<Addr> {
    let base = args.base[BufferId(w.pool.0 as nat)];
    ISet::new(
        |x: Addr|
            x.device == base.device && base.offset + w.page * u + w.lo <= x.offset < base.offset
                + w.page * u + w.hi,
    )
}

/// Point `pt` of a read loads bytes of the page that entry `q` of table row `s` names, and that
/// page is reached below the row's length.
#[verifier::opaque]
pub open spec fn point_listed(
    m: Mem,
    args: Args,
    w: PoolRead,
    v: View,
    pt: Point,
    s: int,
    q: int,
) -> bool {
    &&& 0 <= s < w.rows && 0 <= q
    &&& word_at(m, args, w.lens.buf, w.lens_kind, w.lens.at + s) matches Some(n) && w.places * q < n
    &&& forall|x: Addr| #[trigger]
        cells_bytes(m, args, pt, v.cells).contains(x) ==> (word_at(
            m,
            args,
            w.table.0,
            w.kind,
            w.width * s + q,
        ) matches Some(u) && page_bytes(args, w, u).contains(x))
}

/// **Each point of the read `v` is of a page that its table row lists below its length**, in every
/// memory and for all arguments that the frame admits.
#[verifier::opaque]
pub open spec fn reads_listed(f: FrameData, v: View, w: PoolRead) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] point_ok(m, args, v, pt) ==> exists|s: int, q: int|
         #[trigger]
            point_listed(m, args, w, v, pt, s, q)
}

/// No cell of the view is of buffer `b`.
#[verifier::opaque]
pub open spec fn cells_elsewhere(v: View, b: BufferIx) -> bool {
    forall|k: int| 0 <= k < v.cells.len() ==> (#[trigger] v.cells[k]).buffer != BufferId(b.0 as nat)
}

/// **Each read of the event is of other buffers than the pool's, or stays on listed pages.**
#[verifier::opaque]
pub open spec fn event_reads_listed(f: FrameData, reads: Seq<View>, w: PoolRead) -> bool {
    forall|k: int|
        0 <= k < reads.len() ==> cells_elsewhere(#[trigger] reads[k], w.pool) || reads_listed(
            f,
            reads[k],
            w,
        )
}

/// **Two pages have no byte in common**, where a page's bytes in the buffer are no more than a
/// page.
pub proof fn lemma_pages_apart(args: Args, w: PoolRead, u: int, v: int, x: Addr)
    requires
        w.hi - w.lo <= w.page,
        page_bytes(args, w, u).contains(x) && page_bytes(args, w, v).contains(x),
    ensures
        u == v,
{
    let p = w.page as int;
    if u != v {
        let (a, b) = if u < v {
            (u, v)
        } else {
            (v, u)
        };
        // The unit before the other ends where the next one starts, or earlier.
        assert(p * a + p <= p * b) by {
            lemma_mul_is_distributive_add(p, a, 1);
            lemma_mul_inequality(a + 1, b, p);
            lemma_mul_is_commutative(p, a + 1);
            lemma_mul_is_commutative(p, b);
        }
    }
}

// ---------------------------------------------------------------- Terms
/// Where the index `l` has a value it is `at + k * pt[s] + j * pt[q]`.
#[verifier::opaque]
pub(crate) open spec fn index_is(l: Linear, at: int, sk: (int, int), qj: (int, int)) -> bool {
    forall|args: Args, pt: Point|
        0 <= sk.0 < pt.len() && 0 <= qj.0 < pt.len() ==> (#[trigger] eval_linear(
            args,
            pt,
            l,
        ) matches Some(i) ==> i == at + sk.1 * pt[sk.0] + qj.1 * pt[qj.0])
}

/// `g`, `h` and `places` times coordinate `q` are below 0 together, at every point whose
/// coordinates are not.
#[verifier::opaque]
spec fn ends_below(g: Linear, h: Linear, places: int, q: int) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, g), eval_linear(args, pt, h)]
        0 <= q < pt.len() && (forall|k: int| 0 <= k < pt.len() ==> 0 <= #[trigger] pt[k]) ==> (
        eval_linear(args, pt, g) matches Some(a) ==> (eval_linear(args, pt, h) matches Some(b) ==> a
            + b + places * pt[q] < 0))
}

/// A sum with a value has all its terms' values.
proof fn lemma_sum_total(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len() && sum_terms(args, pt, ts, n) is Some,
    ensures
        sum_terms(args, pt, ts, n) == Some(term_sum(args, pt, ts, n)),
    decreases n,
{
    if n > 0 {
        lemma_sum_total(args, pt, ts, (n - 1) as nat);
    }
}

/// So a term without strides that has a value has its total one.
pub(crate) proof fn lemma_eval_is_linear_value(args: Args, pt: Point, l: Linear)
    requires
        l.stride_terms.len() == 0 && eval_linear(args, pt, l) is Some,
    ensures
        eval_linear(args, pt, l) == Some(lv(args, pt, l)),
{
    lemma_sum_total(args, pt, l.terms, l.terms.len());
    reveal_with_fuel(sum_strides, 1);
}

/// `index_is`, decided: the difference of the two sides has no term left.
pub(crate) fn check_index_is(l: &LinearData, at: i64, sk: (usize, i64), qj: (usize, i64)) -> (ok:
    bool)
    ensures
        ok ==> index_is(l.den(), at as int, (sk.0 as int, sk.1 as int), (qj.0 as int, qj.1 as int)),
{
    if sk.1 == i64::MIN || qj.1 == i64::MIN {
        return false;
    }
    let mut r = form_zero();
    if !add_scaled_linear(&mut r, l, 1) {
        return false;
    }
    let ghost r1 = r;
    if !form_var(&mut r, (0, sk.0 as u64), -sk.1) {
        return false;
    }
    let ghost r2 = r;
    if !form_var(&mut r, (0, qj.0 as u64), -qj.1) || !form_flat(&r) || r.c != at {
        return false;
    }
    proof {
        reveal(index_is);
        let d = l.den();
        assert forall|args: Args, pt: Point| 0 <= sk.0 < pt.len() && 0 <= qj.0 < pt.len() implies (
        #[trigger] eval_linear(args, pt, d) matches Some(i) ==> i == at + sk.1 * pt[sk.0 as int]
            + qj.1 * pt[qj.0 as int]) by {
            if eval_linear(args, pt, d) is Some {
                lemma_eval_is_linear_value(args, pt, d);
                assert(var_value(args, pt, key_var((0, sk.0 as u64))) == pt[sk.0 as int]);
                assert(var_value(args, pt, key_var((0, qj.0 as u64))) == pt[qj.0 as int]);
                assert(r.val(args, pt) == at);
                assert(r1.val(args, pt) == 1 * lv(args, pt, d));
                assert(r2.val(args, pt) == r1.val(args, pt) + (-sk.1) * pt[sk.0 as int]);
                assert(r.val(args, pt) == r2.val(args, pt) + (-qj.1) * pt[qj.0 as int]);
                lemma_mul_unary_negation(sk.1 as int, pt[sk.0 as int]);
                lemma_mul_unary_negation(qj.1 as int, pt[qj.0 as int]);
            }
        }
    }
    true
}

/// A sum over coordinates that are not negative, each times a number that is not positive, is at
/// most 0.
proof fn lemma_sum_low(args: Args, pt: Point, t: Seq<((u64, u64), i64)>, n: nat)
    requires
        n <= t.len(),
        forall|i: int| 0 <= i < t.len() ==> (#[trigger] t[i]).1 == 0 || t[i].0.0 == 0 && t[i].1 < 0,
        forall|k: int| 0 <= k < pt.len() ==> 0 <= #[trigger] pt[k],
    ensures
        form_sum(args, pt, t, n) <= 0,
    decreases n,
{
    if n > 0 {
        lemma_sum_low(args, pt, t, (n - 1) as nat);
        let (e, y) = (t[n - 1], var_value(args, pt, key_var(t[n - 1].0)));
        if e.1 < 0 {
            assert(0 <= y);
            lemma_mul_inequality(e.1 as int, 0, y);
            assert(e.1 * y <= 0);
        }
    }
}

/// No term of the form can lift it above its constant, whatever the coordinates are.
pub(crate) fn form_low(r: &Form) -> (ok: bool)
    ensures
        ok ==> forall|args: Args, pt: Point|
            (forall|k: int| 0 <= k < pt.len() ==> 0 <= #[trigger] pt[k]) ==> #[trigger] r.val(
                args,
                pt,
            ) <= r.c,
{
    let mut i: usize = 0;
    while i < r.t.len()
        invariant
            i <= r.t@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] r.t@[j]).1 == 0 || r.t@[j].0.0 == 0 && r.t@[j].1 < 0,
        decreases r.t@.len() - i,
    {
        if r.t[i].1 != 0 && (r.t[i].0.0 != 0 || r.t[i].1 > 0) {
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|args: Args, pt: Point|
            (forall|k: int| 0 <= k < pt.len() ==> 0 <= #[trigger] pt[k]) implies #[trigger] r.val(
            args,
            pt,
        ) <= r.c by {
            lemma_sum_low(args, pt, r.t@, r.t@.len());
        }
    }
    true
}

/// `ends_below`, decided.
fn check_ends_below(g: &LinearData, h: &LinearData, places: i64, q: usize) -> (ok: bool)
    ensures
        ok ==> ends_below(g.den(), h.den(), places as int, q as int),
{
    let mut r = form_zero();
    if !add_scaled_linear(&mut r, g, 1) {
        return false;
    }
    let ghost r1 = r;
    if !add_scaled_linear(&mut r, h, 1) {
        return false;
    }
    let ghost r2 = r;
    if !form_var(&mut r, (0, q as u64), places) || !form_low(&r) || r.c >= 0 {
        return false;
    }
    proof {
        reveal(ends_below);
        let (c, d) = (g.den(), h.den());
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, c), eval_linear(args, pt, d)]
            0 <= q < pt.len() && (forall|k: int|
                0 <= k < pt.len() ==> 0 <= #[trigger] pt[k]) implies (eval_linear(
            args,
            pt,
            c,
        ) matches Some(a) ==> (eval_linear(args, pt, d) matches Some(b) ==> a + b + places
            * pt[q as int] < 0)) by {
            if eval_linear(args, pt, c) is Some && eval_linear(args, pt, d) is Some {
                lemma_eval_is_linear_value(args, pt, c);
                lemma_eval_is_linear_value(args, pt, d);
                assert(var_value(args, pt, key_var((0, q as u64))) == pt[q as int]);
                assert(r1.val(args, pt) == 1 * lv(args, pt, c));
                assert(r2.val(args, pt) == r1.val(args, pt) + 1 * lv(args, pt, d));
                assert(r.val(args, pt) == r2.val(args, pt) + places * pt[q as int]);
                assert(r.val(args, pt) <= r.c);
            }
        }
    }
    true
}

// ---------------------------------------------------------------- One view
/// Which coordinate is the table row and which the entry in it, which guard loads the length, and
/// which one splits a place into page and row: the length's own again where none is needed.
#[derive(Clone, Copy)]
struct ReadDims {
    row: usize,
    page: usize,
    ends: usize,
    splits: Option<usize>,
}

/// A view beside the pool, with what the check found of it.
ghost struct ViewFound {
    /// The plan's frame.
    f: FrameData,
    /// The view.
    v: View,
    /// The pool.
    w: PoolRead,
    /// Its coordinates and guards.
    d: ReadDims,
    /// The ranges of its coordinates.
    ds: Seq<Ivl>,
    /// The range of its offset in a page.
    r: Ivl,
}

/// The parts of the view that say it, each by itself.
#[verifier::opaque]
spec fn read_form(o: ViewFound) -> bool {
    let ViewFound { f, v, w, d, ds, r } = o;
    let (c, g) = (v.cells[0], v.guards[d.ends as int]);
    let h = match d.splits {
        Some(i) => v.guards[i as int].linear,
        None => lin_c(0),
    };
    // The box.
    &&& d.row < v.rank && d.page < v.rank && v.bounds.len() == v.rank == ds.len() && box_in(
        f,
        v.bounds,
        ds,
    ) && ds[d.row as int].1 < w.rows
    // The cell.
    &&& v.cells.len() == 1 && c.buffer == BufferId(w.pool.0 as nat) && c.offset.words.len() == 1
        && c.offset.words[0].0 == w.page
    &&& c.offset.words[0].1.buffer == BufferId(w.table.0 as nat) && c.offset.words[0].1.kind
        == w.kind.den()
    &&& index_is(c.offset.words[0].1.index, 0, (d.row as int, w.width as int), (d.page as int, 1))
    &&& w.lo <= r.0 && r.1 + c.dtype.width <= w.hi
    &&& forall|args: Args, pt: Point| #[trigger]
        in_ranges(args, pt, f.params@, ds) ==> val_in(
            eval_linear(args, pt, c.offset.linear),
            r,
        )
    // The guards.
    &&& d.ends < v.guards.len() && (d.splits matches Some(i) ==> i < v.guards.len()
        && v.guards[i as int].words.len() == 0)
    &&& g.words.len() == 1 && g.words[0].0 == 1 && g.words[0].1.buffer == BufferId(
        w.lens.buf as nat,
    ) && g.words[0].1.kind == w.lens_kind.den()
    &&& index_is(g.words[0].1.index, w.lens.at as int, (d.row as int, 1), (d.page as int, 0))
    &&& ends_below(g.linear, h, w.places as int, d.page as int)
}

/// A word whose index has the value `i` is word `i` of its buffer.
pub(crate) proof fn lemma_word_at(
    m: Mem,
    args: Args,
    pt: Point,
    x: Word,
    b: u64,
    kind: WordKindData,
    i: int,
)
    requires
        eval_linear(args, pt, x.index) == Some(i) && x.buffer == BufferId(b as nat) && x.kind
            == kind.den(),
    ensures
        word_value(m, args, pt, x) == word_at(m, args, b, kind, i),
{
    lemma_const_at(args, Seq::empty(), i);
}

/// An affine term with one word, taken apart.
pub(crate) proof fn lemma_one_word(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 1 && eval_affine(m, args, pt, a) is Some,
    ensures
        eval_linear(args, pt, a.linear) is Some && word_value(m, args, pt, a.words[0].1) is Some
            && eval_linear(args, pt, a.words[0].1.index) is Some,
        eval_affine(m, args, pt, a) == Some(
            eval_linear(args, pt, a.linear)->Some_0 + a.words[0].0 * word_value(
                m,
                args,
                pt,
                a.words[0].1,
            )->Some_0,
        ),
{
    reveal_with_fuel(sum_words, 2);
}

/// The guards of a point end the read below the length of its table row.
proof fn lemma_ends(o: ViewFound, m: Mem, args: Args, pt: Point)
    requires
        read_form(o) && params_in(args, o.f.params@) && point_ok(m, args, o.v, pt),
    ensures
        pt.len() == o.v.rank && in_ranges(args, pt, o.f.params@, o.ds) && 0 <= pt[o.d.row as int]
            < o.w.rows && 0 <= pt[o.d.page as int],
        word_at(
            m,
            args,
            o.w.lens.buf,
            o.w.lens_kind,
            o.w.lens.at + pt[o.d.row as int],
        ) matches Some(n) && o.w.places * pt[o.d.page as int] < n,
{
    let ViewFound { f, v, w, d, ds, r } = o;
    reveal(read_form);
    let g = v.guards[d.ends as int];
    let (s, q) = (pt[d.row as int], pt[d.page as int]);
    assert(at_box(args, pt, v.bounds));
    assert(in_ranges(args, pt, f.params@, ds)) by {
        reveal(box_in);
    }
    assert forall|k: int| 0 <= k < pt.len() implies 0 <= #[trigger] pt[k] by {
        assert(eval_linear(args, pt, v.bounds[k]) is Some);
    }
    assert(within(s, ds[d.row as int])) by {
        reveal(in_ranges);
    }
    assert(eval_affine(m, args, pt, g) is Some && eval_affine(m, args, pt, g)->Some_0 >= 0);
    lemma_one_word(m, args, pt, g);
    assert(eval_linear(args, pt, g.words[0].1.index) == Some(w.lens.at + s)) by {
        reveal(index_is);
        assert(1 * s == s && 0 * q == 0);
    }
    lemma_word_at(m, args, pt, g.words[0].1, w.lens.buf, w.lens_kind, w.lens.at + s);
    let n = word_value(m, args, pt, g.words[0].1)->Some_0;
    assert(1 * n == n);
    let h = match d.splits {
        Some(i) => v.guards[i as int].linear,
        None => lin_c(0),
    };
    assert(eval_linear(args, pt, h) is Some && eval_linear(args, pt, h)->Some_0 >= 0) by {
        match d.splits {
            Some(i) => {
                assert(eval_affine(m, args, pt, v.guards[i as int]) is Some && eval_affine(
                    m,
                    args,
                    pt,
                    v.guards[i as int],
                )->Some_0 >= 0);
                reveal_with_fuel(sum_words, 1);
            },
            None => {
                lemma_const_at(args, pt, 0);
            },
        }
    }
    reveal(ends_below);
    assert(eval_linear(args, pt, g.linear)->Some_0 + eval_linear(args, pt, h)->Some_0 + w.places * q
        < 0);
}

/// The cell of a point lies in the page that the point's entry of the table names.
proof fn lemma_in_page(o: ViewFound, m: Mem, args: Args, pt: Point, x: Addr)
    requires
        read_form(o) && in_ranges(args, pt, o.f.params@, o.ds) && pt.len() == o.v.rank,
        cells_bytes(m, args, pt, o.v.cells).contains(x),
    ensures
        word_at(
            m,
            args,
            o.w.table.0,
            o.w.kind,
            o.w.width * pt[o.d.row as int] + pt[o.d.page as int],
        ) matches Some(u) && page_bytes(args, o.w, u).contains(x),
{
    let ViewFound { f, v, w, d, ds, r } = o;
    reveal(read_form);
    let (c, s, q) = (v.cells[0], pt[d.row as int], pt[d.page as int]);
    assert(cell_bytes(m, args, pt, c).contains(x));
    assert(eval_affine(m, args, pt, c.offset) is Some);
    lemma_one_word(m, args, pt, c.offset);
    let y = c.offset.words[0].1;
    assert(eval_linear(args, pt, y.index) == Some(w.width * s + q)) by {
        reveal(index_is);
        assert(1 * q == q);
    }
    lemma_word_at(m, args, pt, y, w.table.0, w.kind, w.width * s + q);
    assert(val_in(eval_linear(args, pt, c.offset.linear), r));
}

/// So the form is enough.
proof fn lemma_form_listed(o: ViewFound)
    requires
        read_form(o),
    ensures
        reads_listed(o.f, o.v, o.w),
{
    let ViewFound { f, v, w, d, ds, r } = o;
    reveal(reads_listed);
    assert forall|m: Mem, args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] point_ok(m, args, v, pt) implies exists|
        s: int,
        q: int,
    | #[trigger]
        point_listed(m, args, w, v, pt, s, q) by {
        lemma_ends(o, m, args, pt);
        let (s, q) = (pt[d.row as int], pt[d.page as int]);
        assert forall|x: Addr| #[trigger] cells_bytes(m, args, pt, v.cells).contains(x) implies (
        word_at(m, args, w.table.0, w.kind, w.width * s + q) matches Some(u) && page_bytes(
            args,
            w,
            u,
        ).contains(x)) by {
            lemma_in_page(o, m, args, pt, x);
        }
        assert(point_listed(m, args, w, v, pt, s, q)) by {
            reveal(point_listed);
        }
    }
}

// ---------------------------------------------------------------- Finding it
/// The two coordinates of the page word's index, read off its two terms: the row is the one that
/// the table's width multiplies. A table of one entry a row says nothing by its width, so the first
/// term is the row.
fn dims_of(l: &LinearData, width: i64) -> (r: Option<(usize, usize)>) {
    if l.terms.len() != 2 {
        return None;
    }
    let (a, b) = match (&l.terms[0].1, &l.terms[1].1) {
        (VarData::Dim(a), VarData::Dim(b)) => (*a, *b),
        _ => return None,
    };
    if a > 64 || b > 64 {
        return None;
    }
    if l.terms[0].0 == width {
        Some((a as usize, b as usize))
    } else {
        Some((b as usize, a as usize))
    }
}

/// Guard `i` loads the length of table row `d.0`.
fn loads_length(g: &AffineData, w: &PoolRead, d: (usize, usize)) -> (ok: bool)
    ensures
        ok ==> ({
            let a = g.den();
            &&& a.words.len() == 1 && a.words[0].0 == 1 && a.words[0].1.buffer == BufferId(
                w.lens.buf as nat,
            ) && a.words[0].1.kind == w.lens_kind.den()
            &&& index_is(a.words[0].1.index, w.lens.at as int, (d.0 as int, 1), (d.1 as int, 0))
        }),
{
    if g.words.len() != 1 || g.words[0].0 != 1 || g.words[0].1.buffer.0 != w.lens.buf || !kind_eq(
        &g.words[0].1.kind,
        &w.lens_kind,
    ) {
        return false;
    }
    assert(g.den().words[0] == (g.words@[0].0 as int, g.words@[0].1.den()));
    check_index_is(&g.words[0].1.index, w.lens.at, (d.0, 1), (d.1, 0))
}

/// What the guards say, for the coordinates `d`: the first guard that loads the row's length, and
/// with it nothing or the first guard without a word that ends the read below it.
#[verifier::opaque]
spec fn guards_end(v: View, w: PoolRead, d: ReadDims) -> bool {
    let g = v.guards[d.ends as int];
    let h = match d.splits {
        Some(i) => v.guards[i as int].linear,
        None => lin_c(0),
    };
    &&& d.ends < v.guards.len() && (d.splits matches Some(i) ==> i < v.guards.len()
        && v.guards[i as int].words.len() == 0)
    &&& g.words.len() == 1 && g.words[0].0 == 1 && g.words[0].1.buffer == BufferId(
        w.lens.buf as nat,
    ) && g.words[0].1.kind == w.lens_kind.den()
    &&& index_is(g.words[0].1.index, w.lens.at as int, (d.row as int, 1), (d.page as int, 0))
    &&& ends_below(g.linear, h, w.places as int, d.page as int)
}

/// The guards, found.
fn find_ends(v: &ViewData, w: &PoolRead, at: (usize, usize)) -> (r: Option<ReadDims>)
    ensures
        r matches Some(d) ==> d.row == at.0 && d.page == at.1 && guards_end(v.den(), *w, d),
{
    let zero = LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() };
    proof {
        assert(zero.den().terms =~= Seq::empty() && zero.den().stride_terms =~= Seq::empty());
        assert(zero.den() == lin_c(0));
        reveal(ViewData::den);
        reveal(guards_end);
    }
    let mut i: usize = 0;
    while i < v.guards.len()
        invariant
            zero.den() == lin_c(0) && v.den().guards == affines_den(v.guards@),
        decreases v.guards@.len() - i,
    {
        if loads_length(&v.guards[i], w, at) {
            let g = &v.guards[i];
            if check_ends_below(&g.linear, &zero, w.places, at.1) {
                let d = ReadDims { row: at.0, page: at.1, ends: i, splits: None };
                assert(v.den().guards[i as int] == g.den());
                assert(guards_end(v.den(), *w, d)) by {
                    reveal(guards_end);
                }
                return Some(d);
            }
            let mut j: usize = 0;
            while j < v.guards.len()
                invariant
                    i < v.guards@.len() && *g == v.guards@[i as int] && v.den().guards
                        == affines_den(v.guards@),
                    ({
                        let a = g.den();
                        &&& a.words.len() == 1 && a.words[0].0 == 1 && a.words[0].1.buffer
                            == BufferId(w.lens.buf as nat) && a.words[0].1.kind == w.lens_kind.den()
                        &&& index_is(
                            a.words[0].1.index,
                            w.lens.at as int,
                            (at.0 as int, 1),
                            (at.1 as int, 0),
                        )
                    }),
                decreases v.guards@.len() - j,
            {
                if v.guards[j].words.len() == 0 && check_ends_below(
                    &g.linear,
                    &v.guards[j].linear,
                    w.places,
                    at.1,
                ) {
                    let d = ReadDims { row: at.0, page: at.1, ends: i, splits: Some(j) };
                    assert(v.den().guards[i as int] == g.den() && v.den().guards[j as int]
                        == v.guards@[j as int].den());
                    assert(guards_end(v.den(), *w, d)) by {
                        reveal(guards_end);
                    }
                    return Some(d);
                }
                j += 1;
            }
        }
        i += 1;
    }
    None
}

/// **`reads_listed`, decided** for one view with a cell in the pool.
pub fn reads_listed_x(f: &FrameData, v: &ViewData, w: &PoolRead) -> (ok: bool)
    ensures
        ok ==> reads_listed(*f, v.den(), *w),
{
    if v.cells.len() != 1 || v.bounds.len() as u64 != v.rank || v.bounds.len() > 64 {
        return false;
    }
    let c = &v.cells[0];
    if c.buffer.0 != w.pool.0 || c.offset.words.len() != 1 || c.offset.words[0].0 != w.page {
        return false;
    }
    let y = &c.offset.words[0].1;
    if y.buffer.0 != w.table.0 || !kind_eq(&y.kind, &w.kind) {
        return false;
    }
    let Some(at) = dims_of(&y.index, w.width) else {
        return false;
    };
    if at.0 >= v.bounds.len() || at.1 >= v.bounds.len() || !check_index_is(
        &y.index,
        0,
        (at.0, w.width),
        (at.1, 1),
    ) {
        return false;
    }
    let Some(ds) = find_box_ranges(f, &v.bounds) else {
        return false;
    };
    if ds.len() != v.bounds.len() || ds[at.0].1 >= w.rows {
        return false;
    }
    let Some(r) = linear_range(&c.offset.linear, &f.params, &ds) else {
        return false;
    };
    if r.0 < w.lo || r.1 as i128 + c.width as i128 > w.hi as i128 {
        return false;
    }
    let Some(d) = find_ends(v, w, at) else {
        return false;
    };
    proof {
        let u = v.den();
        assert(u.cells.len() == 1 && u.cells[0] == c.den() && u.bounds == linears_den(v.bounds@)
            && u.rank == v.rank && u.bounds.len() == u.rank) by {
            reveal(ViewData::den);
        }
        assert(c.den().offset.words[0] == (
            c.offset.words@[0].0 as int,
            c.offset.words@[0].1.den(),
        ));
        let o = ViewFound { f: *f, v: u, w: *w, d, ds: ds@, r };
        assert(read_form(o)) by {
            reveal(guards_end);
            reveal(read_form);
        }
        lemma_form_listed(o);
    }
    true
}

/// **`event_reads_listed`, decided**: `Err` is the first read that has a cell in the pool and is
/// not shown to stay on listed pages.
pub fn event_reads_listed_x(f: &FrameData, reads: &Vec<ViewData>, w: &PoolRead) -> (r: Result<
    (),
    usize,
>)
    ensures
        r is Ok ==> event_reads_listed(*f, views_den(reads@), *w),
{
    let mut i: usize = 0;
    while i < reads.len()
        invariant
            i <= reads@.len(),
            forall|k: int|
                0 <= k < i ==> cells_elsewhere(#[trigger] views_den(reads@)[k], w.pool)
                    || reads_listed(*f, views_den(reads@)[k], *w),
        decreases reads@.len() - i,
    {
        let v = &reads[i];
        let mut away = true;
        let mut k: usize = 0;
        while k < v.cells.len()
            invariant
                k <= v.cells@.len(),
                away ==> forall|j: int|
                    0 <= j < k ==> (#[trigger] v.cells@[j]).buffer.0 != w.pool.0,
            decreases v.cells@.len() - k,
        {
            if v.cells[k].buffer.0 == w.pool.0 {
                away = false;
            }
            k += 1;
        }
        if !away && !reads_listed_x(f, v, w) {
            return Err(i);
        }
        proof {
            assert(views_den(reads@)[i as int] == v.den());
            if away {
                assert(cells_elsewhere(v.den(), w.pool)) by {
                    reveal(cells_elsewhere);
                    reveal(ViewData::den);
                    assert forall|j: int| 0 <= j < v.den().cells.len() implies (
                    #[trigger] v.den().cells[j]).buffer != BufferId(w.pool.0 as nat) by {
                        assert(v.den().cells[j] == v.cells@[j].den() && v.cells@[j].buffer.0
                            != w.pool.0);
                    }
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(event_reads_listed);
    }
    Ok(())
}

// ---------------------------------------------------------------- What it gives
/// **A byte that a read loads of the pool lies in the page that some entry of the table names,
/// below its row's length.** Every other byte of the read's footprint is an index word's, or a
/// cell's of another buffer.
pub proof fn lemma_read_page(
    f: FrameData,
    reads: Seq<View>,
    w: PoolRead,
    m: Mem,
    args: Args,
    x: Addr,
) -> (r: (int, int, int))
    requires
        event_reads_listed(f, reads, w) && params_in(args, f.params@),
        views_cells(m, args, reads, w.pool).contains(x),
    ensures
        0 <= r.0 < w.rows && 0 <= r.1,
        word_at(m, args, w.lens.buf, w.lens_kind, w.lens.at + r.0) matches Some(n) && w.places * r.1
            < n,
        word_at(m, args, w.table.0, w.kind, w.width * r.0 + r.1) == Some(r.2) && page_bytes(
            args,
            w,
            r.2,
        ).contains(x),
{
    reveal(views_cells);
    let (k, c, pt) = choose|k: int, c: int, pt: Point| #[trigger]
        cell_loads(m, args, reads, w.pool, (k, c), pt, x);
    let v = reads[k];
    assert(cell_loads(m, args, reads, w.pool, (k, c), pt, x));
    assert(reads_listed(f, v, w)) by {
        reveal(event_reads_listed);
        if cells_elsewhere(v, w.pool) {
            reveal(cells_elsewhere);
            assert(v.cells[c].buffer != BufferId(w.pool.0 as nat));
        }
    }
    reveal(reads_listed);
    let (s, q) = choose|s: int, q: int| #[trigger] point_listed(m, args, w, v, pt, s, q);
    reveal(point_listed);
    assert(cells_bytes(m, args, pt, v.cells).contains(x)) by {
        assert(cell_bytes(m, args, pt, v.cells[c]).contains(x));
    }
    (s, q, word_at(m, args, w.table.0, w.kind, w.width * s + q)->Some_0)
}

/// Cell `at.1` of read `at.0`, of buffer `b`, loads byte `x` at the point `pt`.
// verus-lint: allow(no-new-open-spec): the core's words for one cell of a footprint
pub open spec fn cell_loads(
    m: Mem,
    args: Args,
    reads: Seq<View>,
    b: BufferIx,
    at: (int, int),
    pt: Point,
    x: Addr,
) -> bool {
    &&& 0 <= at.0 < reads.len() && 0 <= at.1 < reads[at.0].cells.len()
        && reads[at.0].cells[at.1].buffer == BufferId(b.0 as nat)
    &&& point_ok(m, args, reads[at.0], pt) && cell_bytes(
        m,
        args,
        pt,
        reads[at.0].cells[at.1],
    ).contains(x)
}

/// The bytes that the reads load by cells of buffer `b`.
#[verifier::opaque]
pub open spec fn views_cells(m: Mem, args: Args, reads: Seq<View>, b: BufferIx) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: int, c: int, pt: Point| #[trigger]
                cell_loads(m, args, reads, b, (k, c), pt, x),
    )
}

// ---------------------------------------------------------------- A store of states
/// A store in which each unit is a value whole, and the table whose word names a request's unit:
/// what a request reads of it is the unit of its own word.
#[derive(Clone, Copy)]
pub struct UnitRead {
    /// The store's buffer.
    pub pool: BufferIx,
    /// Bytes from one unit to the next.
    pub page: i64,
    /// Where in a unit the value starts.
    pub lo: i64,
    /// Where it ends.
    pub hi: i64,
    /// The units' words: that of the first request.
    pub words: TableAt,
    /// Words from one request's to the next one's: 1, or as many as a request has side by side.
    pub per: i64,
    /// Their kind.
    pub kind: WordKindData,
    /// The parameter that counts the live requests.
    pub live: u64,
}

/// The bytes of unit `u`.
// verus-lint: allow(no-new-open-spec): two comparisons, as `page_bytes`
pub open spec fn unit_bytes(args: Args, w: UnitRead, u: int) -> ISet<Addr> {
    let base = args.base[BufferId(w.pool.0 as nat)];
    ISet::new(
        |x: Addr|
            x.device == base.device && base.offset + w.page * u + w.lo <= x.offset < base.offset
                + w.page * u + w.hi,
    )
}

/// Point `pt` loads bytes of the unit that the word of the live request `s` names.
#[verifier::opaque]
pub open spec fn point_of_unit(
    m: Mem,
    args: Args,
    w: UnitRead,
    v: View,
    pt: Point,
    s: int,
) -> bool {
    &&& args.ints.contains_key(ParamId(w.live as nat)) && 0 <= s < args.ints[ParamId(w.live as nat)]
    &&& forall|x: Addr| #[trigger]
        cells_bytes(m, args, pt, v.cells).contains(x) ==> (word_at(
            m,
            args,
            w.words.buf,
            w.kind,
            w.words.at + w.per * s,
        ) matches Some(u) && unit_bytes(args, w, u).contains(x))
}

/// **Each point of the read `v` is of a unit that a live request's word names.** A request after
/// the live ones reads nothing: its word is unit 0, which is nobody's.
#[verifier::opaque]
pub open spec fn reads_units(f: FrameData, v: View, w: UnitRead) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] point_ok(m, args, v, pt) ==> exists|s: int|
         #[trigger]
            point_of_unit(m, args, w, v, pt, s)
}

/// The coordinate that the words' index follows, `per` words a step of it.
fn row_of(l: &LinearData, per: i64) -> (r: Option<usize>) {
    if l.terms.len() != 1 || l.terms[0].0 != per {
        return None;
    }
    match &l.terms[0].1 {
        VarData::Dim(a) if *a <= 64 => Some(*a as usize),
        _ => None,
    }
}

/// `l` is the parameter `p`.
fn is_live(l: &LinearData, p: u64) -> (ok: bool)
    ensures
        ok ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, l.den()) matches Some(n) ==> args.ints.contains_key(
                ParamId(p as nat),
            ) && n == args.ints[ParamId(p as nat)],
{
    if l.constant != 0 || l.terms.len() != 1 || l.stride_terms.len() != 0 || l.terms[0].0 != 1 {
        return false;
    }
    let ok = match &l.terms[0].1 {
        VarData::Param(x) => x.0 == p,
        _ => false,
    };
    proof {
        if ok {
            let d = l.den();
            assert(d.terms[0] == (1int, Var::Param(ParamId(p as nat))));
            assert forall|args: Args, pt: Point|
                (#[trigger] eval_linear(args, pt, d)) is Some implies args.ints.contains_key(
                ParamId(p as nat),
            ) && eval_linear(args, pt, d)->Some_0 == args.ints[ParamId(p as nat)] by {
                reveal_with_fuel(sum_terms, 2);
                reveal_with_fuel(sum_strides, 1);
            }
        }
    }
    ok
}

/// The parts of such a view, each by itself: `d` is the coordinate of the request, `ds` and `r` as
/// in `ViewFound`.
#[verifier::opaque]
spec fn unit_read_form(f: FrameData, v: View, w: UnitRead, d: int, ds: Seq<Ivl>, r: Ivl) -> bool {
    let c = v.cells[0];
    &&& 0 <= d < v.rank && v.bounds.len() == v.rank && box_in(f, v.bounds, ds)
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[d]) matches Some(n) ==> args.ints.contains_key(
            ParamId(w.live as nat),
        ) && n == args.ints[ParamId(w.live as nat)]
    &&& v.cells.len() == 1 && c.buffer == BufferId(w.pool.0 as nat) && c.offset.words.len() == 1
        && c.offset.words[0].0 == w.page
    &&& c.offset.words[0].1.buffer == BufferId(w.words.buf as nat) && c.offset.words[0].1.kind
        == w.kind.den()
    &&& index_is(c.offset.words[0].1.index, w.words.at as int, (d, w.per as int), (d, 0))
    &&& w.lo <= r.0 && r.1 + c.dtype.width <= w.hi
    &&& forall|args: Args, pt: Point| #[trigger]
        in_ranges(args, pt, f.params@, ds) ==> val_in(eval_linear(args, pt, c.offset.linear), r)
}

/// One point of it.
proof fn lemma_unit_point(
    f: FrameData,
    v: View,
    w: UnitRead,
    d: int,
    ds: Seq<Ivl>,
    r: Ivl,
    at: (Mem, Args, Point),
)
    requires
        unit_read_form(f, v, w, d, ds, r) && params_in(at.1, f.params@) && point_ok(
            at.0,
            at.1,
            v,
            at.2,
        ),
    ensures
        point_of_unit(at.0, at.1, w, v, at.2, at.2[d]),
{
    reveal(unit_read_form);
    let ((m, args, pt), c) = (at, v.cells[0]);
    let s = pt[d];
    assert(at_box(args, pt, v.bounds));
    assert(in_ranges(args, pt, f.params@, ds)) by {
        reveal(box_in);
    }
    assert(eval_linear(args, pt, v.bounds[d]) is Some);
    assert forall|x: Addr| #[trigger] cells_bytes(m, args, pt, v.cells).contains(x) implies (
    word_at(m, args, w.words.buf, w.kind, w.words.at + w.per * s) matches Some(u) && unit_bytes(
        args,
        w,
        u,
    ).contains(x)) by {
        assert(cell_bytes(m, args, pt, c).contains(x));
        lemma_one_word(m, args, pt, c.offset);
        let y = c.offset.words[0].1;
        assert(eval_linear(args, pt, y.index) == Some(w.words.at + w.per * s)) by {
            reveal(index_is);
            assert(0 * s == 0);
        }
        lemma_word_at(m, args, pt, y, w.words.buf, w.kind, w.words.at + w.per * s);
        assert(val_in(eval_linear(args, pt, c.offset.linear), r));
    }
    reveal(point_of_unit);
}

/// The view with the cells `cells` in the place of its own: its write units, where one asks of what
/// it stores.
// verus-lint: allow(no-new-open-spec): one field of a view
pub open spec fn view_by(v: ViewData, cells: Seq<CellData>) -> View {
    View { cells: cells_den(cells), ..v.den() }
}

/// **`reads_units`, decided** for one view with a cell in the store.
pub fn reads_units_x(f: &FrameData, v: &ViewData, w: &UnitRead) -> (ok: bool)
    ensures
        ok ==> reads_units(*f, v.den(), *w),
{
    assert(view_by(*v, v.cells@) == v.den()) by {
        reveal(ViewData::den);
    }
    cells_units_x(f, v, &v.cells, w)
}

/// **The same of the view with the cells `cells`**, one of which is in the store.
pub fn cells_units_x(f: &FrameData, v: &ViewData, cells: &Vec<CellData>, w: &UnitRead) -> (ok: bool)
    ensures
        ok ==> reads_units(*f, view_by(*v, cells@), *w),
{
    if cells.len() != 1 || v.bounds.len() as u64 != v.rank {
        return false;
    }
    let c = &cells[0];
    if c.buffer.0 != w.pool.0 || c.offset.words.len() != 1 || c.offset.words[0].0 != w.page {
        return false;
    }
    let y = &c.offset.words[0].1;
    if y.buffer.0 != w.words.buf || !kind_eq(&y.kind, &w.kind) {
        return false;
    }
    let Some(d) = row_of(&y.index, w.per) else {
        return false;
    };
    if d >= v.bounds.len() || !is_live(&v.bounds[d], w.live) || !check_index_is(
        &y.index,
        w.words.at,
        (d, w.per),
        (d, 0),
    ) {
        return false;
    }
    let Some(ds) = find_box_ranges(f, &v.bounds) else {
        return false;
    };
    let Some(r) = linear_range(&c.offset.linear, &f.params, &ds) else {
        return false;
    };
    if r.0 < w.lo || r.1 as i128 + c.width as i128 > w.hi as i128 {
        return false;
    }
    proof {
        let u = view_by(*v, cells@);
        assert(u.cells.len() == 1 && u.cells[0] == c.den() && u.bounds == linears_den(v.bounds@)
            && u.rank == v.rank && u.bounds.len() == u.rank) by {
            reveal(ViewData::den);
        }
        assert(u.bounds[d as int] == v.bounds@[d as int].den());
        assert(c.den().offset.words[0] == (
            c.offset.words@[0].0 as int,
            c.offset.words@[0].1.den(),
        ));
        assert(unit_read_form(*f, u, *w, d as int, ds@, r)) by {
            reveal(unit_read_form);
        }
        reveal(reads_units);
        assert forall|m: Mem, args: Args, pt: Point|
            params_in(args, f.params@) && #[trigger] point_ok(m, args, u, pt) implies exists|s: int|
         #[trigger]
            point_of_unit(m, args, *w, u, pt, s) by {
            lemma_unit_point(*f, u, *w, d as int, ds@, r, (m, args, pt));
        }
    }
    true
}

// ---------------------------------------------------------------- The rows of a page
/// **The rows of cache `c` lie in the bytes that the buffer has of a page**: `lo` to `hi` leaves
/// none of them out.
#[verifier::opaque]
pub open spec fn cached_positions_within(w: PoolRead, c: PagedCacheLayout) -> bool {
    &&& c.layout.pool == BufferId(w.pool.0 as nat) && c.layout.page_bytes == w.page && 0
        <= c.layout.elements_per_row && 0 < c.rows_per_page
    &&& forall|j: int|
        0 <= j < c.rows_per_page ==> w.lo <= c.base + #[trigger] (c.layout.row_bytes * j) && c.base
            + c.layout.row_bytes * j + c.layout.elements_per_row * c.layout.cell_type.width <= w.hi
}

/// So a row's bytes are bytes of its page.
pub proof fn lemma_cached_position_in_page(
    w: PoolRead,
    c: PagedCacheLayout,
    args: Args,
    v: int,
    x: Addr,
)
    requires
        cached_positions_within(w, c) && cached_position_bytes(args, c, v).contains(x),
    ensures
        page_bytes(args, w, v / c.rows_per_page).contains(x),
{
    reveal(cached_positions_within);
    vstd::arithmetic::div_mod::lemma_mod_bound(v, c.rows_per_page);
    assert(w.lo <= c.base + c.layout.row_bytes * (v % c.rows_per_page));
    lemma_mul_nonnegative(c.layout.elements_per_row, c.layout.cell_type.width as int);
}

/// `cached_positions_within`, decided: the first row and the last one say it of all between.
pub fn cached_positions_within_x(w: &PoolRead, c: &PagedCacheLayoutData) -> (ok: bool)
    ensures
        ok ==> cached_positions_within(*w, c.den()),
{
    if c.layout.pool.0 != w.pool.0 || c.layout.page_bytes != w.page || c.layout.elements_per_row < 0
        || c.rows_per_page <= 0 || c.layout.row_bytes < 0 || c.layout.cell_width_bytes
        > i64::MAX as u64 {
        return false;
    }
    let row = match c.layout.elements_per_row.checked_mul(c.layout.cell_width_bytes as i64) {
        Some(x) => x as i128,
        None => return false,
    };
    let last = match c.layout.row_bytes.checked_mul(c.rows_per_page - 1) {
        Some(x) => x as i128,
        None => return false,
    };
    if c.layout.first_row_offset < w.lo || c.layout.first_row_offset as i128 + last + row
        > w.hi as i128 {
        return false;
    }
    proof {
        let d = c.den();
        assert forall|j: int| 0 <= j < d.rows_per_page implies w.lo <= d.base + #[trigger] (
        d.layout.row_bytes * j) && d.base + d.layout.row_bytes * j + d.layout.elements_per_row
            * d.layout.cell_type.width <= w.hi by {
            assert(0 <= d.layout.row_bytes * j <= d.layout.row_bytes * (d.rows_per_page - 1)) by {
                lemma_mul_nonnegative(d.layout.row_bytes, j);
                lemma_mul_inequality(j, d.rows_per_page - 1, d.layout.row_bytes);
                lemma_mul_is_commutative(d.layout.row_bytes, j);
                lemma_mul_is_commutative(d.layout.row_bytes, d.rows_per_page - 1);
            }
        }
        reveal(cached_positions_within);
    }
    true
}

} // verus!
