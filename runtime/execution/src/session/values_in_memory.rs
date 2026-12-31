//! What the run has left in memory, as the engine's tables describe it: **which value each place
//! still holds**, record by record.
//!
//! A place is where a point of a view is (the addresses and widths of its cells, its codec and its
//! lane). It holds element `e` of value `id` at record `k` (`held`) if some record before `k` left
//! it there: a point of that record's exit fact was at that place and named that element, and no
//! record since has stored into its bytes. An integer fact is kept in the same way, as a whole
//! (`int_kept`). So the session's memory needs only one invariant, over places and not over the
//! facts of plans:
//!
//! - a record's own exit facts are held after it (`lemma_exit_held`, `lemma_exit_int_kept`);
//! - what was held stays held over a record that stores elsewhere (`lemma_held_past`,
//!   `lemma_int_kept_past`);
//! - an entry fact whose points lie at places that hold what they name has its source
//!   (`lemma_points_held`, `lemma_int_held`): the core's `entry_sourced`, for every plan, whatever
//!   plans ran before;
//! - an entry fact and an earlier exit fact in the same cells share a place (`lemma_same_place`).
//!
//! The last one holds even if the request has another batch index in the two records.
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::same_cells;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::{Addr, DType, Point};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::emissions_explained::points::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::points::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Places
/// Where one point of a stored value is.
pub ghost struct PointPlace {
    /// The codec its bytes are read by.
    pub codec: CodecId,
    /// Which lane of a cell it is.
    pub lane: Option<int>,
    /// Its cells: the data type and the address of each.
    pub cells: Seq<(DType, Option<Addr>)>,
}

impl PointPlace {
    /// The bytes of its cells.
    pub closed spec fn bytes(self) -> ISet<Addr> {
        ISet::new(
            |x: Addr|
                exists|c: int|
                    0 <= c < self.cells.len() && #[trigger] cell_at(self.cells[c]).contains(x),
        )
    }
}

/// The bytes of one cell; none when it has no address.
pub closed spec fn cell_at(c: (DType, Option<Addr>)) -> ISet<Addr> {
    match c.1 {
        Some(a) => byte_range(a, c.0.width),
        None => ISet::empty(),
    }
}

/// Where point `pt` of view `v` is.
pub closed spec fn place_of(m: Mem, args: Args, v: View, pt: Point) -> PointPlace {
    PointPlace {
        codec: v.codec,
        lane: eval_linear(args, pt, v.lane),
        cells: Seq::new(
            v.cells.len(),
            |c: int| (v.cells[c].dtype, cell_addr(m, args, pt, v.cells[c])),
        ),
    }
}

/// A point's place has the bytes of its cells.
proof fn lemma_place_bytes(m: Mem, args: Args, v: View, pt: Point)
    ensures
        place_of(m, args, v, pt).bytes() =~= cells_bytes(m, args, pt, v.cells),
{
    let p = place_of(m, args, v, pt);
    assert forall|x: Addr|
        p.bytes().contains(x) == cells_bytes(m, args, pt, v.cells).contains(x) by {
        assert forall|c: int| 0 <= c < v.cells.len() implies cell_at(#[trigger] p.cells[c])
            == cell_bytes(m, args, pt, v.cells[c]) by {}
        if p.bytes().contains(x) {
            let c = choose|c: int|
                0 <= c < p.cells.len() && #[trigger] cell_at(p.cells[c]).contains(x);
            assert(cell_bytes(m, args, pt, v.cells[c]).contains(x));
        }
        if cells_bytes(m, args, pt, v.cells).contains(x) {
            let c = choose|c: int|
                0 <= c < v.cells.len() && #[trigger] cell_bytes(m, args, pt, v.cells[c]).contains(
                    x,
                );
            assert(cell_at(p.cells[c]).contains(x));
        }
    }
}

// ---------------------------------------------------------------- What a place holds
/// Point `pt` of exit fact `y` of record `j` left element `v.1` of value `v.0` at place `p`, and no
/// record from there to record `k` stored into its bytes.
#[verifier::opaque]
pub closed spec fn left_by(
    d: Deployment,
    r: Run,
    k: int,
    p: PointPlace,
    v: (ValueId, int),
    at: (int, int, Point),
) -> bool {
    let (j, y, pt) = at;
    let s = r.invocations[j];
    match exit_of(d, r, j)[y] {
        MemAssert::Stores { view, target } => {
            &&& point_ok(invocation_exit(s), s.args, view, pt) && place_of(
                invocation_exit(s),
                s.args,
                view,
                pt,
            ) == p
            &&& target_id(invocation_exit(s), s.args, s.names, target, pt) == Some(v)
            &&& protected(r, j, k, p.bytes())
        },
        _ => false,
    }
}

/// **Place `p` holds element `v.1` of value `v.0` when record `k` starts**: a record before `k`
/// left it there.
#[verifier::opaque]
pub closed spec fn held(d: Deployment, r: Run, k: int, p: PointPlace, v: (ValueId, int)) -> bool {
    exists|at: (int, int, Point)|
        0 <= at.0 < k && 0 <= at.1 < exit_of(d, r, at.0).len() && #[trigger] left_by(
            d,
            r,
            k,
            p,
            v,
            at,
        )
}

/// The integer fact `a` holds for the arguments `args` when record `k` starts: a record before `k`
/// left it, with arguments that agree on what it mentions, and nothing it reads was stored into
/// since.
#[verifier::opaque]
pub closed spec fn int_kept(d: Deployment, r: Run, k: int, a: MemAssert, args: Args) -> bool {
    exists|j: int, y: int|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] exit_of(d, r, j)[y] == a
            && args_agree_for(a, r.invocations[j].args, args) && protected(
            r,
            j,
            k,
            footprint(invocation_exit(r.invocations[j]), r.invocations[j].args, a),
        )
}

/// No event of record `k` stores into `fp`.
#[verifier::opaque]
pub open spec fn record_misses(r: Run, k: int, fp: ISet<Addr>) -> bool {
    forall|u: int, e: int|
        #![trigger r.invocations[k].units[u].events[e]]
        0 <= u < r.invocations[k].units.len() && 0 <= e < r.invocations[k].units[u].events.len()
            ==> r.invocations[k].units[u].events[e].stores.disjoint(fp)
}

/// If nothing was stored into `fp` before record `k`, nor by record `k`, nothing was stored into it
/// before the next record.
proof fn lemma_protected_past(r: Run, j: int, k: int, fp: ISet<Addr>)
    requires
        protected(r, j, k, fp),
        record_misses(r, k, fp),
    ensures
        protected(r, j, k + 1, fp),
{
    reveal(record_misses);
    assert forall|k2: int, u: int, e: int|
        #![trigger r.invocations[k2].units[u].events[e]]
        j < k2 < k + 1 && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len() implies r.invocations[k2].units[u].events[e].stores.disjoint(
    fp) by {
        if k2 == k {
            assert(r.invocations[k].units[u].events[e].stores.disjoint(fp));
        }
    }
}

// ---------------------------------------------------------------- Record by record
/// **A record's exit facts are held after it.**
pub proof fn lemma_exit_held(d: Deployment, r: Run, k: int, y: int, pt: Point)
    requires
        0 <= k,
        0 <= y < exit_of(d, r, k).len(),
        exit_of(d, r, k)[y] matches MemAssert::Stores { view, target } && point_ok(
            invocation_exit(r.invocations[k]),
            r.invocations[k].args,
            view,
            pt,
        ) && target_id(
            invocation_exit(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            target,
            pt,
        ) is Some,
    ensures
        exit_of(d, r, k)[y] matches MemAssert::Stores { view, target } ==> held(
            d,
            r,
            k + 1,
            place_of(invocation_exit(r.invocations[k]), r.invocations[k].args, view, pt),
            target_id(
                invocation_exit(r.invocations[k]),
                r.invocations[k].args,
                r.invocations[k].names,
                target,
                pt,
            )->Some_0,
        ),
{
    reveal(held);
    reveal(left_by);
    if let MemAssert::Stores { view, target } = exit_of(d, r, k)[y] {
        let s = r.invocations[k];
        let p = place_of(invocation_exit(s), s.args, view, pt);
        let v = target_id(invocation_exit(s), s.args, s.names, target, pt)->Some_0;
        assert(left_by(d, r, k + 1, p, v, (k, y, pt)));
    }
}

/// **What a place held, it still holds after a record that stores elsewhere.**
pub proof fn lemma_held_past(d: Deployment, r: Run, k: int, p: PointPlace, v: (ValueId, int))
    requires
        held(d, r, k, p, v),
        record_misses(r, k, p.bytes()),
    ensures
        held(d, r, k + 1, p, v),
{
    reveal(held);
    reveal(left_by);
    let at = choose|at: (int, int, Point)|
        0 <= at.0 < k && 0 <= at.1 < exit_of(d, r, at.0).len() && #[trigger] left_by(
            d,
            r,
            k,
            p,
            v,
            at,
        );
    lemma_protected_past(r, at.0, k, p.bytes());
    assert(left_by(d, r, k + 1, p, v, at));
}

/// A record's integer exit facts are kept after it, for its own arguments and for any that agree
/// with them.
pub proof fn lemma_exit_int_kept(d: Deployment, r: Run, k: int, y: int, args: Args)
    requires
        0 <= k,
        0 <= y < exit_of(d, r, k).len(),
        args_agree_for(exit_of(d, r, k)[y], r.invocations[k].args, args),
    ensures
        int_kept(d, r, k + 1, exit_of(d, r, k)[y], args),
{
    reveal(int_kept);
    let a = exit_of(d, r, k)[y];
    assert(protected(
        r,
        k,
        k + 1,
        footprint(invocation_exit(r.invocations[k]), r.invocations[k].args, a),
    ));
}

/// A kept integer fact is kept over a record that stores into nothing the fact reads. `whole`
/// contains every byte that it may read, at any earlier arguments that agree with `args`.
pub proof fn lemma_int_kept_past(
    d: Deployment,
    r: Run,
    k: int,
    a: MemAssert,
    args: Args,
    whole: ISet<Addr>,
)
    requires
        int_kept(d, r, k, a, args),
        record_misses(r, k, whole),
        forall|j: int|
            0 <= j < k && #[trigger] args_agree_for(a, r.invocations[j].args, args) ==> footprint(
                invocation_exit(r.invocations[j]),
                r.invocations[j].args,
                a,
            ).subset_of(whole),
    ensures
        int_kept(d, r, k + 1, a, args),
{
    reveal(int_kept);
    let (j, y) = choose|j: int, y: int|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] exit_of(d, r, j)[y] == a
            && args_agree_for(a, r.invocations[j].args, args) && protected(
            r,
            j,
            k,
            footprint(invocation_exit(r.invocations[j]), r.invocations[j].args, a),
        );
    let fp = footprint(invocation_exit(r.invocations[j]), r.invocations[j].args, a);
    assert(record_misses(r, k, fp)) by {
        reveal(record_misses);
        assert forall|u: int, e: int|
            #![trigger r.invocations[k].units[u].events[e]]
            0 <= u < r.invocations[k].units.len() && 0 <= e
                < r.invocations[k].units[u].events.len() implies r.invocations[k].units[u].events[e].stores.disjoint(
        fp) by {
            assert(r.invocations[k].units[u].events[e].stores.disjoint(whole));
        }
    }
    lemma_protected_past(r, j, k, fp);
    assert(exit_of(d, r, j)[y] == a);
}

// ---------------------------------------------------------------- The next record's entry
/// Stored fact `a` finds what it names. When record `k` starts, its guards have a value over its
/// box, and each point where they hold names an element that the point's place holds.
#[verifier::opaque]
pub open spec fn points_held(d: Deployment, r: Run, k: int, a: MemAssert) -> bool {
    let s = r.invocations[k];
    let m = invocation_entry(s);
    match a {
        MemAssert::Stores { view, target } => forall|pt: Point| #[trigger]
            in_box(s.args, pt, view.rank, view.bounds) ==> guards_defined(
                m,
                s.args,
                pt,
                view.guards,
            ) && (guards_hold(m, s.args, pt, view.guards) ==> target_id(
                m,
                s.args,
                s.names,
                target,
                pt,
            ) is Some && held(
                d,
                r,
                k,
                place_of(m, s.args, view, pt),
                target_id(m, s.args, s.names, target, pt)->Some_0,
            )),
        _ => false,
    }
}

/// One point: the element that its place holds is its source.
proof fn lemma_point_held(d: Deployment, r: Run, k: int, x: int, pt: Point)
    requires
        entry_of(d, r, k)[x] matches MemAssert::Stores { view, target } && target_id(
            invocation_entry(r.invocations[k]),
            r.invocations[k].args,
            r.invocations[k].names,
            target,
            pt,
        ) is Some && held(
            d,
            r,
            k,
            place_of(invocation_entry(r.invocations[k]), r.invocations[k].args, view, pt),
            target_id(
                invocation_entry(r.invocations[k]),
                r.invocations[k].args,
                r.invocations[k].names,
                target,
                pt,
            )->Some_0,
        ),
    ensures
        exists|j: int, y: int, pt0: Point|
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                d,
                r,
                (k, x),
                pt,
                j,
                y,
                pt0,
            ),
{
    reveal(held);
    reveal(left_by);
    reveal(point_carried);
    if let MemAssert::Stores { view, target } = entry_of(d, r, k)[x] {
        let sk = r.invocations[k];
        let p = place_of(invocation_entry(sk), sk.args, view, pt);
        let v = target_id(invocation_entry(sk), sk.args, sk.names, target, pt)->Some_0;
        let at = choose|at: (int, int, Point)|
            0 <= at.0 < k && 0 <= at.1 < exit_of(d, r, at.0).len() && #[trigger] left_by(
                d,
                r,
                k,
                p,
                v,
                at,
            );
        let sj = r.invocations[at.0];
        if let MemAssert::Stores { view: v0, target: t0 } = exit_of(d, r, at.0)[at.1] {
            let p0 = place_of(invocation_exit(sj), sj.args, v0, at.2);
            lemma_place_bytes(invocation_exit(sj), sj.args, v0, at.2);
            assert(p0 == p);
            assert(view.cells.len() == v0.cells.len()) by {
                assert(p.cells.len() == view.cells.len() && p0.cells.len() == v0.cells.len());
            }
            assert(view.codec == v0.codec && eval_linear(sk.args, pt, view.lane) == eval_linear(
                sj.args,
                at.2,
                v0.lane,
            ));
            assert(p.bytes() == cells_bytes(invocation_exit(sj), sj.args, at.2, v0.cells));
            assert(target_id(invocation_exit(sj), sj.args, sj.names, t0, at.2) == Some(v));
            assert forall|c: int| 0 <= c < v0.cells.len() implies #[trigger] view.cells[c].dtype
                == v0.cells[c].dtype && cell_addr(invocation_entry(sk), sk.args, pt, view.cells[c])
                == cell_addr(invocation_exit(sj), sj.args, at.2, v0.cells[c]) by {
                assert(p.cells[c] == p0.cells[c]);
            }
            assert(point_carried(d, r, (k, x), pt, at.0, at.1, at.2));
        }
    }
}

/// **A stored entry fact whose points find what they name has its source.**
pub proof fn lemma_points_held(d: Deployment, r: Run, k: int, x: int)
    requires
        points_held(d, r, k, entry_of(d, r, k)[x]),
    ensures
        entry_sourced(d, r, k, x),
{
    reveal(points_held);
    reveal(points_sourced);
    reveal(entry_carried);
    if let MemAssert::Stores { view, target } = entry_of(d, r, k)[x] {
        let sk = r.invocations[k];
        assert forall|pt1: Point| #[trigger]
            in_box(sk.args, pt1, view.rank, view.bounds) implies guards_defined(
            invocation_entry(sk),
            sk.args,
            pt1,
            view.guards,
        ) && (guards_hold(invocation_entry(sk), sk.args, pt1, view.guards) ==> exists|
            j: int,
            y: int,
            pt0: Point,
        |
            0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] point_carried(
                d,
                r,
                (k, x),
                pt1,
                j,
                y,
                pt0,
            )) by {
            if guards_hold(invocation_entry(sk), sk.args, pt1, view.guards) {
                lemma_point_held(d, r, k, x, pt1);
            }
        }
    }
}

/// A kept integer entry fact has its source.
pub proof fn lemma_int_held(d: Deployment, r: Run, k: int, x: int)
    requires
        !(entry_of(d, r, k)[x] is Stores),
        int_kept(d, r, k, entry_of(d, r, k)[x], r.invocations[k].args),
    ensures
        entry_sourced(d, r, k, x),
{
    reveal(int_kept);
    let a = entry_of(d, r, k)[x];
    let (j, y) = choose|j: int, y: int|
        0 <= j < k && 0 <= y < exit_of(d, r, j).len() && #[trigger] exit_of(d, r, j)[y] == a
            && args_agree_for(a, r.invocations[j].args, r.invocations[k].args) && protected(
            r,
            j,
            k,
            footprint(invocation_exit(r.invocations[j]), r.invocations[j].args, a),
        );
    assert(carried(d, r, j, y, k, x));
    lemma_whole_carry(d, r, j, y, k, x);
}

// ---------------------------------------------------------------- One fact read by two records
/// Term `l` reads coordinates and parameters that have the same values for both readers.
#[verifier::opaque]
pub open spec fn alike(l: Linear, e1: (Args, Point), e0: (Args, Point)) -> bool {
    &&& forall|t: int|
        0 <= t < l.terms.len() ==> var_val(e1.0, e1.1, (#[trigger] l.terms[t]).1) == var_val(
            e0.0,
            e0.1,
            l.terms[t].1,
        )
    &&& forall|t: int|
        0 <= t < l.stride_terms.len() ==> var_val(
            e1.0,
            e1.1,
            Var::Dim((#[trigger] l.stride_terms[t]).0),
        ) == var_val(e0.0, e0.1, Var::Dim(l.stride_terms[t].0)) && var_val(
            e1.0,
            e1.1,
            Var::Param(l.stride_terms[t].1),
        ) == var_val(e0.0, e0.1, Var::Param(l.stride_terms[t].1))
}

proof fn lemma_alike_terms(ts: Seq<(int, Var)>, e1: (Args, Point), e0: (Args, Point), n: nat)
    requires
        n <= ts.len(),
        forall|t: int|
            0 <= t < ts.len() ==> var_val(e1.0, e1.1, (#[trigger] ts[t]).1) == var_val(
                e0.0,
                e0.1,
                ts[t].1,
            ),
    ensures
        sum_terms(e1.0, e1.1, ts, n) == sum_terms(e0.0, e0.1, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_alike_terms(ts, e1, e0, (n - 1) as nat);
        assert(var_val(e1.0, e1.1, ts[n - 1].1) == var_val(e0.0, e0.1, ts[n - 1].1));
    }
}

proof fn lemma_alike_strides(
    ss: Seq<(DimId, ParamId)>,
    e1: (Args, Point),
    e0: (Args, Point),
    n: nat,
)
    requires
        n <= ss.len(),
        forall|t: int|
            0 <= t < ss.len() ==> var_val(e1.0, e1.1, Var::Dim((#[trigger] ss[t]).0)) == var_val(
                e0.0,
                e0.1,
                Var::Dim(ss[t].0),
            ) && var_val(e1.0, e1.1, Var::Param(ss[t].1)) == var_val(
                e0.0,
                e0.1,
                Var::Param(ss[t].1),
            ),
    ensures
        sum_strides(e1.0, e1.1, ss, n) == sum_strides(e0.0, e0.1, ss, n),
    decreases n,
{
    if n > 0 {
        lemma_alike_strides(ss, e1, e0, (n - 1) as nat);
        assert(var_val(e1.0, e1.1, Var::Dim(ss[n - 1].0)) == var_val(
            e0.0,
            e0.1,
            Var::Dim(ss[n - 1].0),
        ));
    }
}

/// A term that is `alike` for both readers has the same value for both.
pub proof fn lemma_alike(l: Linear, e1: (Args, Point), e0: (Args, Point))
    requires
        alike(l, e1, e0),
    ensures
        eval_linear(e1.0, e1.1, l) == eval_linear(e0.0, e0.1, l),
{
    reveal(alike);
    lemma_alike_terms(l.terms, e1, e0, l.terms.len());
    lemma_alike_strides(l.stride_terms, e1, e0, l.stride_terms.len());
}

/// Cell `c` has the same address for both readers: they give its buffer the same base, the linear
/// part of its offset is alike, and each word that it loads (a page's index, for example) has the
/// same value for both, whichever entry of its table each one reads.
#[verifier::opaque]
pub open spec fn cell_alike(
    c: Cell,
    m1: Mem,
    e1: (Args, Point),
    m0: Mem,
    e0: (Args, Point),
) -> bool {
    &&& e1.0.base.contains_key(c.buffer) == e0.0.base.contains_key(c.buffer) && e1.0.base[c.buffer]
        == e0.0.base[c.buffer]
    &&& alike(c.offset.linear, e1, e0)
    &&& forall|w: int|
        0 <= w < c.offset.words.len() ==> word_value(
            m1,
            e1.0,
            e1.1,
            (#[trigger] c.offset.words[w]).1,
        ) == word_value(m0, e0.0, e0.1, c.offset.words[w].1)
}

proof fn lemma_words_alike(
    ws: Seq<(int, Word)>,
    m1: Mem,
    e1: (Args, Point),
    m0: Mem,
    e0: (Args, Point),
    n: nat,
)
    requires
        n <= ws.len(),
        forall|w: int|
            0 <= w < ws.len() ==> word_value(m1, e1.0, e1.1, (#[trigger] ws[w]).1) == word_value(
                m0,
                e0.0,
                e0.1,
                ws[w].1,
            ),
    ensures
        sum_words(m1, e1.0, e1.1, ws, n) == sum_words(m0, e0.0, e0.1, ws, n),
    decreases n,
{
    if n > 0 {
        lemma_words_alike(ws, m1, e1, m0, e0, (n - 1) as nat);
        assert(word_value(m1, e1.0, e1.1, ws[n - 1].1) == word_value(m0, e0.0, e0.1, ws[n - 1].1));
    }
}

proof fn lemma_cell_alike(c: Cell, m1: Mem, e1: (Args, Point), m0: Mem, e0: (Args, Point))
    requires
        cell_alike(c, m1, e1, m0, e0),
    ensures
        cell_addr(m1, e1.0, e1.1, c) == cell_addr(m0, e0.0, e0.1, c),
{
    reveal(cell_alike);
    lemma_alike(c.offset.linear, e1, e0);
    lemma_words_alike(c.offset.words, m1, e1, m0, e0, c.offset.words.len());
}

/// One point of a fact of a record: of an entry fact for a reader, of an exit fact for a writer.
pub ghost struct FactPoint {
    /// The record.
    pub record: int,
    /// The fact's index in the entry or the exit of its plan.
    pub fact: int,
    /// The point.
    pub at: Point,
}

/// The reader's point reads what the writer's point left, and nothing was stored there since: the
/// premises of `lemma_same_place`.
#[verifier::opaque]
pub open spec fn came_from(d: Deployment, r: Run, reader: FactPoint, writer: FactPoint) -> bool {
    &&& 0 <= writer.record < reader.record && 0 <= writer.fact < exit_of(d, r, writer.record).len()
    &&& same_cells(
        entry_of(d, r, reader.record)[reader.fact],
        exit_of(d, r, writer.record)[writer.fact],
    )
    &&& exit_of(d, r, writer.record)[writer.fact] matches MemAssert::Stores { view: v0, target: t0 }
        && entry_of(d, r, reader.record)[reader.fact] matches MemAssert::Stores { target: t1, .. }
        && {
        let (sk, sj) = (r.invocations[reader.record], r.invocations[writer.record]);
        let (m1, m0) = (invocation_entry(sk), invocation_exit(sj));
        &&& point_ok(m0, sj.args, v0, writer.at) && target_id(
            m0,
            sj.args,
            sj.names,
            t0,
            writer.at,
        ) is Some
        &&& target_id(m1, sk.args, sk.names, t1, reader.at) == target_id(
            m0,
            sj.args,
            sj.names,
            t0,
            writer.at,
        )
        &&& alike(v0.lane, (sk.args, reader.at), (sj.args, writer.at))
        &&& forall|c: int|
            0 <= c < v0.cells.len() ==> cell_alike(
                #[trigger] v0.cells[c],
                m1,
                (sk.args, reader.at),
                m0,
                (sj.args, writer.at),
            )
        &&& protected(
            r,
            writer.record,
            reader.record,
            cells_bytes(m0, sj.args, writer.at, v0.cells),
        )
    }
}

/// **One value, two records**: where the writer's exit fact has its point, the reader's entry fact
/// in the same cells (`same_cells`, which the plan verifier's `kept_stated` gives for every plan
/// that writes there) has its point at the same place, and names the same element, if both read
/// each cell alike and each names the step by its own terms. The request may have different batch
/// indices in the two records.
pub proof fn lemma_same_place(d: Deployment, r: Run, reader: FactPoint, writer: FactPoint)
    requires
        came_from(d, r, reader, writer),
    ensures
        entry_of(d, r, reader.record)[reader.fact] matches MemAssert::Stores { view, target }
            && target_id(
            invocation_entry(r.invocations[reader.record]),
            r.invocations[reader.record].args,
            r.invocations[reader.record].names,
            target,
            reader.at,
        ) is Some && held(
            d,
            r,
            reader.record,
            place_of(
                invocation_entry(r.invocations[reader.record]),
                r.invocations[reader.record].args,
                view,
                reader.at,
            ),
            target_id(
                invocation_entry(r.invocations[reader.record]),
                r.invocations[reader.record].args,
                r.invocations[reader.record].names,
                target,
                reader.at,
            )->Some_0,
        ),
{
    let (k, x, pt1) = (reader.record, reader.fact, reader.at);
    let (j, y, pt0) = (writer.record, writer.fact, writer.at);
    reveal(came_from);
    reveal(held);
    reveal(left_by);
    let (sk, sj) = (r.invocations[k], r.invocations[j]);
    let (m1, m0) = (invocation_entry(sk), invocation_exit(sj));
    if let (
        MemAssert::Stores { view: v1, target: t1 },
        MemAssert::Stores { view: v0, target: t0 },
    ) = (entry_of(d, r, k)[x], exit_of(d, r, j)[y]) {
        let (p1, p0) = (place_of(m1, sk.args, v1, pt1), place_of(m0, sj.args, v0, pt0));
        lemma_alike(v0.lane, (sk.args, pt1), (sj.args, pt0));
        assert forall|c: int| 0 <= c < v0.cells.len() implies #[trigger] p1.cells[c]
            == p0.cells[c] by {
            lemma_cell_alike(v0.cells[c], m1, (sk.args, pt1), m0, (sj.args, pt0));
        }
        assert(p1.cells =~= p0.cells);
        lemma_place_bytes(m0, sj.args, v0, pt0);
        let v = target_id(m0, sj.args, sj.names, t0, pt0)->Some_0;
        assert(left_by(d, r, k, p0, v, (j, y, pt0)));
    }
}

// ---------------------------------------------------------------- A value that every record hands
// on
/// After record `k`, place `p` still holds element `v.1` of value `v.0`, if it held it before: an
/// exit fact of the record has a point there that names it, or no event of it stores into the
/// place's bytes.
#[verifier::opaque]
pub closed spec fn hands_on(
    d: Deployment,
    r: Run,
    k: int,
    p: PointPlace,
    v: (ValueId, int),
) -> bool {
    ||| record_misses(r, k, p.bytes())
    ||| exists|y: int, pt: Point|
        0 <= y < exit_of(d, r, k).len() && #[trigger] left_by(d, r, k + 1, p, v, (k, y, pt))
}

/// A place that held a value before a record that hands it on holds it after.
pub proof fn lemma_handed_on(d: Deployment, r: Run, k: int, p: PointPlace, v: (ValueId, int))
    requires
        0 <= k,
        held(d, r, k, p, v),
        hands_on(d, r, k, p, v),
    ensures
        held(d, r, k + 1, p, v),
{
    reveal(hands_on);
    if record_misses(r, k, p.bytes()) {
        lemma_held_past(d, r, k, p, v);
    } else {
        reveal(held);
        let (y, pt) = choose|y: int, pt: Point|
            0 <= y < exit_of(d, r, k).len() && #[trigger] left_by(d, r, k + 1, p, v, (k, y, pt));
        assert(left_by(d, r, k + 1, p, v, (k, y, pt)));
    }
}

/// **A value that every record hands on is held at each later one**: a weight, from the record that
/// loaded it; or a request's own values in its part of a buffer, from the record that wrote them,
/// while the request keeps that part.
pub proof fn lemma_held_through(
    d: Deployment,
    r: Run,
    j: int,
    k: int,
    p: PointPlace,
    v: (ValueId, int),
)
    requires
        0 <= j <= k,
        held(d, r, j, p, v),
        forall|m: int| j <= m < k ==> #[trigger] hands_on(d, r, m, p, v),
    ensures
        held(d, r, k, p, v),
    decreases k - j,
{
    if j < k {
        lemma_held_through(d, r, j, k - 1, p, v);
        assert(hands_on(d, r, k - 1, p, v));
        lemma_handed_on(d, r, k - 1, p, v);
    }
}

} // verus!
