//! **The first pass of every proposing plan stores rows wherever such plans keep any**
//! (`first_pass_fills`).
//!
//! The session counts the rows of a record's first pass alone, one number a page, and by them it
//! says from which row on a later read may begin. That number stands for all buffers in which the
//! network keeps rows. So a pass that is counted has to store into each of them, and each piece of
//! the rows there, such as keys and values, or codes and their scales. Else its rows count in a
//! buffer that it left out, and a later pass, or the next record by another plan, reads there what
//! the page's last user left.
//!
//! **A plan on several GPUs** has the block on each, so its first pass has a table of lengths on
//! each: `ts` is their list, and a write on a GPU goes by its own.
//!
//! **What is not said.** That the pass stores every byte of each row: a kernel's contract says
//! which bytes it writes, and here a write counts by the row that a slot names, by where in the row
//! its piece starts, by the bytes from one row to the next, and by the steps that it takes inside
//! the row. That a kernel does write what its contract says is trusted.
use crate::first_positions::{
    alloc_of, buffer_of, event_x, piece_of, written_by_proposals, writes_of, CachedPositionShape,
    Written,
};
#[cfg(verus_keep_ghost)]
use crate::first_positions::{
    all_noted, all_writes, at_den, by_words, event_at, has_write, lemma_write_on_list, noted,
    proposal_writes, stores_named_positions,
};
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{is_write, written_buffer};
#[cfg(verus_keep_ghost)]
use crate::pool_reads::view_by;
#[cfg(verus_keep_ghost)]
use crate::proposals::proposes;
use crate::proposals::proposes_x;
#[cfg(verus_keep_ghost)]
use crate::token_tables::writes_by_one;
use crate::token_tables::check_writes_by_one;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// The written cell `w` of plan `p` stores rows of the shape `s`.
#[verifier::opaque]
pub open spec fn stores_shape(
    d: DeploymentData,
    p: int,
    w: (int, int, int, int),
    s: CachedPositionShape,
) -> bool {
    let v = event_at(d, p, (w.0, w.1)).writes@[w.2];
    stores_named_positions(
        d.plans@[p].frame,
        view_by(v, v.write_units@),
        BufferIx(written_buffer(d, p, w)),
        s,
    )
}

/// Rows stay in the allocation `al`: some proposing plan writes there and says by words where it
/// goes, so other bytes stay as they were.
#[verifier::opaque]
pub open spec fn rows_stay(d: DeploymentData, al: u64) -> bool {
    exists|p: int, w: (int, int, int, int)| #[trigger]
        proposal_writes(d, p, w, al) && by_words(event_at(d, p, (w.0, w.1)).writes@[w.2])
}

/// The view that the written cell `w` of plan `p` is of.
// verus-lint: allow(no-new-open-spec): names one view for the statement
pub open spec fn written_view(d: DeploymentData, p: int, w: (int, int, int, int)) -> ViewData {
    event_at(d, p, (w.0, w.1)).writes@[w.2]
}

/// The two bounds are one number.
// verus-lint: allow(no-new-open-spec): five comparisons
pub open spec fn one_bound(a: LinearData, b: LinearData) -> bool {
    a.constant == b.constant && a.terms@.len() == 0 && b.terms@.len() == 0 && a.stride_terms@.len()
        == 0 && b.stride_terms@.len() == 0
}

/// The coordinate that `x` multiplies in the place of a cell of `v` takes steps of as many bytes as
/// that of `y` in `by`, and as many of them.
// verus-lint: allow(no-new-open-spec): a step and its bound compared
pub open spec fn same_step(
    v: ViewData,
    x: (i64, VarData),
    by: ViewData,
    y: (i64, VarData),
) -> bool {
    x.0 == y.0 && match (x.1, y.1) {
        (VarData::Dim(i), VarData::Dim(j)) => i < v.bounds@.len() && j < by.bounds@.len()
            && one_bound(v.bounds@[i as int], by.bounds@[j as int]),
        _ => false,
    }
}

/// Coordinate `j` stands in the sum.
#[verifier::opaque]
pub open spec fn has_dim(l: LinearData, j: u64) -> bool {
    l.stride_terms@.len() > 0 || exists|k: int|
        0 <= k < l.terms@.len() && (#[trigger] l.terms@[k]).1 == VarData::Dim(j)
}

/// The guard says nothing of coordinate `j`.
#[verifier::opaque]
pub open spec fn free_of(g: AffineData, j: u64) -> bool {
    !has_dim(g.linear, j) && forall|w: int|
        0 <= w < g.words@.len() ==> !has_dim((#[trigger] g.words@[w]).1.index, j)
}

/// The coordinate of step `n` of the written cell runs through all its numbers whatever the others
/// are: no other step has it, so neither the page nor the row, and no guard.
#[verifier::opaque]
pub open spec fn runs_free(by: ViewData, n: int) -> bool {
    let y = by.write_units@[0].offset.linear.terms@;
    y[n].1 matches VarData::Dim(j) && (forall|m: int|
        0 <= m < y.len() && m != n ==> (#[trigger] y[m]).1 != VarData::Dim(j)) && forall|g: int|
        0 <= g < by.guards@.len() ==> free_of(#[trigger] by.guards@[g], j)
}

/// **In a row, whose bytes are `row`, the view `by` writes all that `v` does**: a cell as wide from
/// the same byte on, and every step inside the row that `v` takes, `by` takes too, at the same
/// place of its list and by a coordinate that runs free.
#[verifier::opaque]
pub open spec fn covers(v: ViewData, by: ViewData, row: i64) -> bool {
    let (a, b) = (v.write_units@[0], by.write_units@[0]);
    let (x, y) = (a.offset.linear, b.offset.linear);
    &&& v.write_units@.len() == 1 && by.write_units@.len() == 1 && a.width == b.width && x.constant
        == y.constant && x.stride_terms@.len() == 0 && y.stride_terms@.len() == 0
    &&& forall|n: int|
        0 <= n < x.terms@.len() && (#[trigger] x.terms@[n]).0 < row ==> n < y.terms@.len()
            && same_step(v, x.terms@[n], by, y.terms@[n]) && runs_free(by, n)
}

/// The pass of plan `q` whose lengths are the tables `ts` stores in the allocation `al` rows of the
/// shape `s`, and in each all that the write `of` of a proposing plan stores there.
#[verifier::opaque]
pub open spec fn pass_stores(
    d: DeploymentData,
    q: int,
    ts: Seq<TableAt>,
    of: (int, (int, int, int, int)),
    al: u64,
    s: CachedPositionShape,
) -> bool {
    exists|w: (int, int, int, int)| #[trigger]
        proposal_writes(d, q, w, al) && writes_by_one(d, q, w, ts) && stores_shape(d, q, w, s)
            && covers(written_view(d, of.0, of.1), written_view(d, q, w), s.row)
}

/// **The pass of plan `q` whose lengths are the tables `ts` stores rows wherever a proposing plan
/// keeps some**: for each write of such a plan into an allocation where rows stay, one of its own
/// into the same, of the same piece of each row.
#[verifier::opaque]
pub open spec fn first_pass_fills(d: DeploymentData, q: int, ts: Seq<TableAt>) -> bool {
    forall|p: int, w: (int, int, int, int), al: u64| #[trigger]
        proposal_writes(d, p, w, al) && rows_stay(d, al) ==> stored_alike(d, q, ts, (p, w), al)
}

/// The write `of` of a proposing plan is of rows of one shape, a piece's from its first byte on,
/// and the pass stores that piece there too.
#[verifier::opaque]
pub open spec fn stored_alike(
    d: DeploymentData,
    q: int,
    ts: Seq<TableAt>,
    of: (int, (int, int, int, int)),
    al: u64,
) -> bool {
    exists|s: CachedPositionShape| #[trigger]
        stores_shape(d, of.0, of.1, s) && pass_stores(d, q, ts, of, al, s)
}

/// A shape that both store says it.
proof fn lemma_alike(
    d: DeploymentData,
    q: int,
    ts: Seq<TableAt>,
    of: (int, (int, int, int, int)),
    al: u64,
    s: CachedPositionShape,
)
    requires
        stores_shape(d, of.0, of.1, s) && pass_stores(d, q, ts, of, al, s),
    ensures
        stored_alike(d, q, ts, of, al),
{
    reveal(stored_alike);
}

// ---------------------------------------------------------------- Deciding it
/// `one_bound`, decided.
fn check_one_bound(a: &LinearData, b: &LinearData) -> (r: bool)
    ensures
        r == one_bound(*a, *b),
{
    a.constant == b.constant && a.terms.is_empty() && b.terms.is_empty()
        && a.stride_terms.is_empty() && b.stride_terms.is_empty()
}

/// `has_dim`, decided.
fn may_have_dim(l: &LinearData, j: u64) -> (r: bool)
    ensures
        !r ==> !has_dim(*l, j),
{
    if !l.stride_terms.is_empty() {
        return true;
    }
    let mut k: usize = 0;
    while k < l.terms.len()
        invariant
            k <= l.terms@.len() && forall|i: int|
                0 <= i < k ==> (#[trigger] l.terms@[i]).1 != VarData::Dim(j),
        decreases l.terms@.len() - k,
    {
        if let VarData::Dim(i) = &l.terms[k].1 {
            if *i == j {
                return true;
            }
        }
        k += 1;
    }
    proof {
        reveal(has_dim);
    }
    false
}

/// `free_of`, decided.
fn check_free_of(g: &AffineData, j: u64) -> (r: bool)
    ensures
        r ==> free_of(*g, j),
{
    if may_have_dim(&g.linear, j) {
        return false;
    }
    let mut w: usize = 0;
    while w < g.words.len()
        invariant
            w <= g.words@.len() && forall|i: int|
                0 <= i < w ==> !has_dim((#[trigger] g.words@[i]).1.index, j),
        decreases g.words@.len() - w,
    {
        if may_have_dim(&g.words[w].1.index, j) {
            return false;
        }
        w += 1;
    }
    proof {
        reveal(free_of);
    }
    true
}

/// `runs_free`, decided.
fn check_runs_free(by: &ViewData, n: usize) -> (r: bool)
    requires
        by.write_units@.len() == 1 && n < by.write_units@[0].offset.linear.terms@.len(),
    ensures
        r ==> runs_free(*by, n as int),
{
    let y = &by.write_units[0].offset.linear.terms;
    let j = match &y[n].1 {
        VarData::Dim(j) => *j,
        _ => return false,
    };
    let mut m: usize = 0;
    while m < y.len()
        invariant
            m <= y@.len() && forall|i: int|
                0 <= i < m && i != n ==> (#[trigger] y@[i]).1 != VarData::Dim(j),
        decreases y@.len() - m,
    {
        if m != n {
            if let VarData::Dim(i) = &y[m].1 {
                if *i == j {
                    return false;
                }
            }
        }
        m += 1;
    }
    let mut g: usize = 0;
    while g < by.guards.len()
        invariant
            g <= by.guards@.len() && forall|i: int|
                0 <= i < g ==> free_of(#[trigger] by.guards@[i], j),
        decreases by.guards@.len() - g,
    {
        if !check_free_of(&by.guards[g], j) {
            return false;
        }
        g += 1;
    }
    proof {
        reveal(runs_free);
    }
    true
}

/// `covers`, decided.
fn check_covers(v: &ViewData, by: &ViewData, row: i64) -> (r: bool)
    ensures
        r ==> covers(*v, *by, row),
{
    if v.write_units.len() != 1 || by.write_units.len() != 1 {
        return false;
    }
    let (a, b) = (&v.write_units[0], &by.write_units[0]);
    let (x, y) = (&a.offset.linear, &b.offset.linear);
    if a.width != b.width || x.constant != y.constant || !x.stride_terms.is_empty()
        || !y.stride_terms.is_empty() {
        return false;
    }
    let mut n: usize = 0;
    while n < x.terms.len()
        invariant
            n <= x.terms@.len() && by.write_units@.len() == 1 && *y
                == by.write_units@[0].offset.linear,
            forall|i: int|
                0 <= i < n && (#[trigger] x.terms@[i]).0 < row ==> i < y.terms@.len() && same_step(
                    *v,
                    x.terms@[i],
                    *by,
                    y.terms@[i],
                ) && runs_free(*by, i),
        decreases x.terms@.len() - n,
    {
        if x.terms[n].0 < row {
            if n >= y.terms.len() || x.terms[n].0 != y.terms[n].0 {
                return false;
            }
            let same = match (&x.terms[n].1, &y.terms[n].1) {
                (VarData::Dim(i), VarData::Dim(j)) => {
                    let (i, j) = (*i, *j);
                    i < v.bounds.len() as u64 && j < by.bounds.len() as u64 && check_one_bound(
                        &v.bounds[i as usize],
                        &by.bounds[j as usize],
                    )
                },
                _ => false,
            };
            if !same || !check_runs_free(by, n) {
                return false;
            }
        }
        n += 1;
    }
    proof {
        reveal(covers);
    }
    true
}

/// `pass_stores`, decided. `l`: the plan's writes; `of`: the plan and its write that is held
/// against them.
fn check_pass_stores(
    d: &DeploymentData,
    q: usize,
    ts: &[TableAt],
    of: (usize, (usize, usize, usize, usize)),
    al: u64,
    s: &CachedPositionShape,
    l: &[(usize, usize, usize, usize)],
) -> (r: bool)
    requires
        q < d.plans@.len() && proposes(*d, q as int) && all_writes(*d, q as int, l@) && of.0
            < d.plans@.len() && is_write(*d, of.0 as int, at_den(of.1)),
    ensures
        r ==> pass_stores(*d, q as int, ts@, (of.0 as int, at_den(of.1)), al, *s),
{
    let f = &d.plans[q].frame;
    let v = &event_x(d, of.0, (of.1.0, of.1.1)).writes[of.1.2];
    let mut n: usize = 0;
    while n < l.len()
        invariant
            q < d.plans@.len() && *f == d.plans@[q as int].frame && proposes(*d, q as int)
                && all_writes(*d, q as int, l@),
            *v == written_view(*d, of.0 as int, at_den(of.1)),
        decreases l@.len() - n,
    {
        let w = l[n];
        assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
            *d,
            q as int,
            at_den(l@[n as int]),
        ) < f.buffers@.len()) by {
            reveal(all_writes);
        }
        if alloc_of(f, buffer_of(d, q, w)) == al && check_writes_by_one(d, q, w, ts) {
            let by = &event_x(d, q, (w.0, w.1)).writes[w.2];
            if check_covers(v, by, s.row) {
                if let Some(x) = piece_of(f, by) {
                    if x.page == s.page && x.places == s.places && x.lo == s.lo && x.row == s.row {
                        proof {
                            let k = at_den(w);
                            assert(x == *s && by.write_units@[0].buffer == BufferIx(
                                written_buffer(*d, q as int, k),
                            ));
                            assert(stores_shape(*d, q as int, k, *s)) by {
                                reveal(stores_shape);
                            }
                            assert(*by == written_view(*d, q as int, k));
                            assert(proposal_writes(*d, q as int, k, al));
                            reveal(pass_stores);
                        }
                        return true;
                    }
                }
            }
        }
        n += 1;
    }
    false
}

/// A write of a plan that only proposes into rows that stay, which the first pass that was asked
/// does not store alike.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Unstored {
    /// The plan of the write.
    pub plan: usize,
    /// Its unit, the event in the unit, and the write of the event. `None`: what the plan writes
    /// could not be listed, or what one beside it does.
    pub write: Option<(usize, usize, usize)>,
}

/// What `first_pass_fills` asks of the write `w` of plan `p`.
#[verifier::opaque]
spec fn filled_too(
    d: DeploymentData,
    q: int,
    ts: Seq<TableAt>,
    p: int,
    w: (int, int, int, int),
) -> bool {
    forall|al: u64| #[trigger]
        proposal_writes(d, p, w, al) && rows_stay(d, al) ==> stored_alike(d, q, ts, (p, w), al)
}

/// Where no entry of an allocation has a write by words, no rows stay in it.
proof fn lemma_none_stay(d: DeploymentData, ws: Seq<Written>, al: u64)
    requires
        all_noted(d, ws) && forall|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).home.alloc == al ==> !ws[i].words,
    ensures
        !rows_stay(d, al),
{
    if rows_stay(d, al) {
        reveal(rows_stay);
        let (p, w) = choose|p: int, w: (int, int, int, int)| #[trigger]
            proposal_writes(d, p, w, al) && by_words(event_at(d, p, (w.0, w.1)).writes@[w.2]);
        assert(noted(d, ws, p, w)) by {
            reveal(all_noted);
        }
        reveal(noted);
        reveal(has_write);
    }
}

/// `rows_stay`, decided: where it says no, none do. `ws`: what proposing plans write.
pub(crate) fn rows_may_stay(d: &DeploymentData, al: u64, ws: &[Written]) -> (r: bool)
    requires
        all_noted(*d, ws@),
    ensures
        !r ==> !rows_stay(*d, al),
{
    let mut k: usize = 0;
    while k < ws.len()
        invariant
            k <= ws@.len() && forall|i: int|
                0 <= i < k && (#[trigger] ws@[i]).home.alloc == al ==> !ws@[i].words,
        decreases ws@.len() - k,
    {
        if ws[k].home.alloc == al && ws[k].words {
            return true;
        }
        k += 1;
    }
    proof {
        lemma_none_stay(*d, ws@, al);
    }
    false
}

/// `filled_too`, decided. `of`: the plan and its write; `l`: the writes of plan `q`.
fn check_filled_too(
    d: &DeploymentData,
    q: usize,
    ts: &[TableAt],
    of: (usize, (usize, usize, usize, usize)),
    ws: &[Written],
    l: &[(usize, usize, usize, usize)],
) -> (r: bool)
    requires
        q < d.plans@.len() && proposes(*d, q as int) && all_writes(*d, q as int, l@) && all_noted(
            *d,
            ws@,
        ),
        of.0 < d.plans@.len() && is_write(*d, of.0 as int, at_den(of.1)) && written_buffer(
            *d,
            of.0 as int,
            at_den(of.1),
        ) < d.plans@[of.0 as int].frame.buffers@.len(),
    ensures
        r ==> filled_too(*d, q as int, ts@, of.0 as int, at_den(of.1)),
{
    let (p, w) = of;
    let f = &d.plans[p].frame;
    let al = alloc_of(f, buffer_of(d, p, w));
    if !rows_may_stay(d, al, ws) {
        proof {
            reveal(filled_too);
        }
        return true;
    }
    let Some(x) = piece_of(f, &event_x(d, p, (w.0, w.1)).writes[w.2]) else { return false };
    if !check_pass_stores(d, q, ts, of, al, &x, l) {
        return false;
    }
    proof {
        let k = at_den(w);
        assert(stores_shape(*d, p as int, k, x)) by {
            reveal(stores_shape);
            let v = event_at(*d, p as int, (k.0, k.1)).writes@[k.2];
            assert(v.write_units@[0].buffer == BufferIx(written_buffer(*d, p as int, k)));
        }
        lemma_alike(*d, q as int, ts@, (p as int, k), al, x);
        reveal(filled_too);
    }
    true
}

/// **`first_pass_fills`, decided.** `Err`: a write into cached positions that the pass has nothing
/// alike for, or that is a piece of no row; or a plan whose writes could not be listed.
pub fn first_pass_fills_x(d: &DeploymentData, q: usize, ts: &[TableAt], steps: &mut u64) -> (r:
    Result<(), Unstored>)
    requires
        q < d.plans@.len() && proposes(*d, q as int),
    ensures
        r is Ok ==> first_pass_fills(*d, q as int, ts@),
{
    let none = Unstored { plan: q, write: None };
    let Some(ws) = written_by_proposals(d, steps) else { return Err(none) };
    let Some(l) = writes_of(d, q, steps) else { return Err(none) };
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            q < d.plans@.len() && proposes(*d, q as int) && all_writes(*d, q as int, l@)
                && all_noted(*d, ws@) && p <= d.plans@.len(),
            forall|x: int, w: (int, int, int, int)|
                0 <= x < p && #[trigger] proposes(*d, x) && #[trigger] is_write(*d, x, w)
                    ==> filled_too(*d, q as int, ts@, x, w),
        decreases d.plans@.len() - p,
    {
        if proposes_x(d, p, steps) {
            let Some(m) = writes_of(d, p, steps) else {
                return Err(Unstored { plan: p, write: None })
            };
            let mut n: usize = 0;
            while n < m.len()
                invariant
                    q < d.plans@.len() && proposes(*d, q as int) && all_writes(*d, q as int, l@)
                        && all_noted(*d, ws@),
                    p < d.plans@.len() && all_writes(*d, p as int, m@) && n <= m@.len(),
                    forall|x: int|
                        0 <= x < n ==> filled_too(
                            *d,
                            q as int,
                            ts@,
                            p as int,
                            at_den(#[trigger] m@[x]),
                        ),
                decreases m@.len() - n,
            {
                assert(is_write(*d, p as int, at_den(m@[n as int])) && written_buffer(
                    *d,
                    p as int,
                    at_den(m@[n as int]),
                ) < d.plans@[p as int].frame.buffers@.len()) by {
                    reveal(all_writes);
                }
                if !check_filled_too(d, q, ts, (p, m[n]), ws.as_slice(), l.as_slice()) {
                    return Err(Unstored { plan: p, write: Some((m[n].0, m[n].1, m[n].2)) });
                }
                n += 1;
            }
            assert forall|w: (int, int, int, int)| #[trigger]
                is_write(*d, p as int, w) implies filled_too(*d, q as int, ts@, p as int, w) by {
                reveal(all_writes);
                let x = lemma_write_on_list(*d, p as int, m@, w);
                assert(filled_too(*d, q as int, ts@, p as int, at_den(m@[x])));
            }
        }
        p += 1;
    }
    proof {
        reveal(first_pass_fills);
        assert forall|p: int, w: (int, int, int, int), al: u64| #[trigger]
            proposal_writes(*d, p, w, al) && rows_stay(*d, al) implies stored_alike(
            *d,
            q as int,
            ts@,
            (p, w),
            al,
        ) by {
            assert(proposes(*d, p) && is_write(*d, p, w));
            assert(filled_too(*d, q as int, ts@, p, w));
            reveal(filled_too);
        }
    }
    Ok(())
}

} // verus!
