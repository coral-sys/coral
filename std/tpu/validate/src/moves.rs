//! **The lines that only move elements**, each as one linear map from a point of its value to a
//! point of its operand; and a walk through them, so that a tag names a node that works.
use crate::linear::*;
#[cfg(verus_keep_ghost)]
use crate::points::*;
#[cfg(verus_keep_ghost)]
use crate::tags::*;
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::steps::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
#[cfg(verus_keep_ghost)]
use crate::points::differ;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::sums::lemma_inside;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside};
use crate::flats::{flat_form, unflattened};
#[cfg(verus_keep_ghost)]
use crate::flats::{at_flat, lemma_flat};
use vstd::prelude::*;

verus! {

pub(crate) fn each_differs(s: &Vec<u64>) -> (r: bool)
    ensures
        r ==> differ(s@),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            forall|a: int, b: int| 0 <= a < b < i ==> s@[a] != s@[b],
        decreases s@.len() - i,
    {
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < s@.len(),
                forall|a: int| 0 <= a < j ==> s@[a] != s@[i as int],
            decreases i - j,
        {
            if s[j] == s[i] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// Where a number stands in a list.
pub(crate) fn found(s: &Vec<u64>, x: u64) -> (r: Option<usize>)
    ensures
        match r {
            Some(i) => i < s@.len() && s@[i as int] == x,
            None => !s@.contains(x),
        },
        differ(s@) && r is Some ==> s@.index_of(x) == r->0,
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            forall|a: int| 0 <= a < i ==> s@[a] != x,
        decreases s@.len() - i,
    {
        if s[i] == x {
            proof {
                let k = s@.index_of(x);
                assert(s@.contains(x));
                assert(0 <= k < s@.len() && s@[k] == x);
            }
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The kinds of line that only move elements. `moved_by` has a map for each.
pub(crate) open(crate) spec fn only_moves(line: Line) -> bool {
    match line {
        Line::Barrier(_)
        | Line::Transpose { .. }
        | Line::Broadcast { .. }
        | Line::Slice { .. } => true,
        _ => false,
    }
}

/// The map of a line that moves: value `v` at `p` is value `r.0` at `place(r.1, p)`.
pub(crate) open(crate) spec fn moves_by(t: ProgramText, v: int, x: int, m: Seq<PointMap>) -> bool {
    &&& 0 <= x < v && m.len() == width_of(t, x) && wide(m, width_of(t, v))
    &&& forall|s: RunInputs, p: Seq<int>|
        p.len() == width_of(t, v) ==> #[trigger] val(t, s, v, p) == val(t, s, x, place(m, p))
}

/// What the map's lengths and its first number say of the point.
proof fn lemma_split(m: Seq<PointMap>, p: Seq<int>, j: Seq<int>)
    requires
        m.len() == j.len() + 1 && lin(m[0], p) == p[0],
        forall|d: int| 0 <= d < j.len() ==> lin(#[trigger] m[d + 1], p) == j[d],
    ensures
        place(m, p)[0] == p[0] && place(m, p).skip(1) =~= j,
{
    assert forall|d: int| 0 <= d < j.len() implies place(m, p).skip(1)[d] == j[d] by {
        assert(lin(m[d + 1], p) == j[d]);
    }
}

proof fn lemma_as_before(t: ProgramText, v: int, x: usize, m: Seq<PointMap>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Barrier(x)),
        t.values@[x as int].element == t.values@[v].element,
        m.len() == width_of(t, x as int) && wide(m, width_of(t, v)),
        forall|p: Seq<int>| lin(m[0], p) == #[trigger] p[0],
        m.len() == width_of(t, v),
        forall|e: int, p: Seq<int>|
            0 <= e < m.len() - 1 ==> #[trigger] lin(m[e + 1], p) == p[e + 1],
    ensures
        moves_by(t, v, x as int, m),
{
    lemma_before(t, v);
    assert forall|s: RunInputs, p: Seq<int>| p.len() == width_of(t, v) implies #[trigger] val(
        t,
        s,
        v,
        p,
    ) == val(t, s, x as int, place(m, p)) by {
        lemma_barrier(t, s, v, x, p[0], p.skip(1));
        lemma_split(m, p, p.skip(1));
    }
}

/// Each number of the place as it is.
fn as_before(t: &ProgramText, v: usize, x: usize) -> (r: Option<Vec<PointMap>>)
    requires
        ordered(*t) && v < t.values@.len() && t.values@[v as int].line == (Line::Barrier(x)) && x
            < v,
    ensures
        r matches Some(m) ==> moves_by(*t, v as int, x as int, m@),
{
    let (value, of) = (&t.values[v], &t.values[x]);
    let (axes, inner) = (value.shape.len(), of.shape.len());
    if axes >= 64 || of.element != value.element || inner != axes {
        return None;
    }
    let w = axes + 1;
    let mut m: Vec<PointMap> = Vec::new();
    m.push(number(0, 0, w));
    let mut d: usize = 0;
    while d < inner
        invariant
            d <= inner && w == axes + 1 && axes < 64 && m@.len() == d + 1 && wide(m@, w as int),
            forall|p: Seq<int>| lin(m@[0], p) == #[trigger] p[0],
            inner == axes,
            forall|e: int, p: Seq<int>| 0 <= e < d ==> #[trigger] lin(m@[e + 1], p) == p[e + 1],
        decreases inner - d,
    {
        m.push(number(d + 1, 0, w));
        d += 1;
    }
    proof {
        lemma_as_before(*t, v as int, x, m@);
    }
    Some(m)
}

proof fn lemma_turned(t: ProgramText, v: int, x: usize, from: Vec<u64>, m: Seq<PointMap>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Transpose {
            x,
            from,
        }),
        t.values@[x as int].element == t.values@[v].element,
        m.len() == width_of(t, x as int) && wide(m, width_of(t, v)),
        forall|p: Seq<int>| lin(m[0], p) == #[trigger] p[0],
        m.len() == width_of(t, v) && from@.len() == m.len() - 1,
        forall|e: int, p: Seq<int>|
            0 <= e < m.len() - 1 ==> #[trigger] lin(m[e + 1], p) == p[from@.index_of(e as u64) + 1],
        forall|e: int|
            0 <= e < m.len() - 1 ==> 0 <= #[trigger] from@.index_of(e as u64) < m.len() - 1,
    ensures
        moves_by(t, v, x as int, m),
{
    lemma_before(t, v);
    assert forall|s: RunInputs, p: Seq<int>| p.len() == width_of(t, v) implies #[trigger] val(
        t,
        s,
        v,
        p,
    ) == val(t, s, x as int, place(m, p)) by {
        lemma_transpose(t, s, v, x, from, p[0], p.skip(1));
        reveal(transposed);
        lemma_split(m, p, transposed(from@, p.skip(1)));
    }
}

/// Dimension `p` of the result is dimension `from[p]` of the operand.
fn turned(t: &ProgramText, v: usize, x: usize, from: &Vec<u64>) -> (r: Option<Vec<PointMap>>)
    requires
        ordered(*t) && v < t.values@.len() && t.values@[v as int].line == (Line::Transpose {
            x,
            from: *from,
        }) && x < v,
    ensures
        r matches Some(m) ==> moves_by(*t, v as int, x as int, m@),
{
    let (value, of) = (&t.values[v], &t.values[x]);
    let (axes, inner) = (value.shape.len(), of.shape.len());
    if axes >= 64 || of.element != value.element || inner != axes || from.len() != axes
        || !each_differs(from) {
        return None;
    }
    let w = axes + 1;
    let mut m: Vec<PointMap> = Vec::new();
    m.push(number(0, 0, w));
    let mut d: usize = 0;
    while d < inner
        invariant
            d <= inner && w == axes + 1 && axes < 64 && m@.len() == d + 1 && wide(m@, w as int),
            forall|p: Seq<int>| lin(m@[0], p) == #[trigger] p[0],
            inner == axes && from@.len() == axes && differ(from@),
            forall|e: int, p: Seq<int>|
                0 <= e < d ==> #[trigger] lin(m@[e + 1], p) == p[from@.index_of(e as u64) + 1],
            forall|e: int| 0 <= e < d ==> 0 <= #[trigger] from@.index_of(e as u64) < axes,
        decreases inner - d,
    {
        let at = found(from, d as u64)?;
        m.push(number(at + 1, 0, w));
        d += 1;
    }
    proof {
        lemma_turned(*t, v as int, x, *from, m@);
    }
    Some(m)
}

proof fn lemma_spread(t: ProgramText, v: int, x: usize, to: Vec<u64>, m: Seq<PointMap>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Broadcast { x, to }),
        t.values@[x as int].element == t.values@[v].element,
        m.len() == width_of(t, x as int) && wide(m, width_of(t, v)),
        forall|p: Seq<int>| lin(m[0], p) == #[trigger] p[0],
        to@.len() == m.len() - 1,
        forall|e: int|
            0 <= e < to@.len() && t.values@[x as int].shape@[e] != 1 ==> #[trigger] to@[e]
                < width_of(t, v) - 1,
        forall|e: int, p: Seq<int>|
            0 <= e < to@.len() ==> #[trigger] lin(m[e + 1], p) == (if t.values@[x as int].shape@[e]
                == 1 {
                0
            } else {
                p[to@[e] + 1]
            }),
    ensures
        moves_by(t, v, x as int, m),
{
    lemma_before(t, v);
    assert forall|s: RunInputs, p: Seq<int>| p.len() == width_of(t, v) implies #[trigger] val(
        t,
        s,
        v,
        p,
    ) == val(t, s, x as int, place(m, p)) by {
        lemma_broadcast(t, s, v, x, to, p[0], p.skip(1));
        reveal(stretched);
        let j = stretched(t.values@[x as int].shape@, to@, p.skip(1));
        assert forall|e: int| 0 <= e < j.len() implies lin(#[trigger] m[e + 1], p) == j[e] by {
            if t.values@[x as int].shape@[e] != 1 {
                assert(to@[e] < width_of(t, v) - 1);
            }
        }
        lemma_split(m, p, j);
    }
}

/// Dimension `p` of the operand is dimension `to[p]` of the result; one of size 1 is repeated.
fn spread(t: &ProgramText, v: usize, x: usize, to: &Vec<u64>) -> (r: Option<Vec<PointMap>>)
    requires
        ordered(*t) && v < t.values@.len() && t.values@[v as int].line == (Line::Broadcast {
            x,
            to: *to,
        }) && x < v,
    ensures
        r matches Some(m) ==> moves_by(*t, v as int, x as int, m@),
{
    let (value, of) = (&t.values[v], &t.values[x]);
    let (axes, inner) = (value.shape.len(), of.shape.len());
    if axes >= 64 || of.element != value.element || to.len() != inner || inner >= 64 {
        return None;
    }
    let w = axes + 1;
    let mut m: Vec<PointMap> = Vec::new();
    m.push(number(0, 0, w));
    let mut d: usize = 0;
    while d < inner
        invariant
            d <= inner && w == axes + 1 && axes < 64 && m@.len() == d + 1 && wide(m@, w as int),
            forall|p: Seq<int>| lin(m@[0], p) == #[trigger] p[0],
            to@.len() == inner && of.shape@.len() == inner,
            forall|e: int| 0 <= e < d && of.shape@[e] != 1 ==> #[trigger] to@[e] < axes,
            forall|e: int, p: Seq<int>|
                0 <= e < d ==> #[trigger] lin(m@[e + 1], p) == (if of.shape@[e] == 1 {
                    0
                } else {
                    p[to@[e] + 1]
                }),
        decreases inner - d,
    {
        if of.shape[d] == 1 {
            m.push(constant(0, w));
        } else {
            if to[d] >= axes as u64 {
                return None;
            }
            m.push(number(to[d] as usize + 1, 0, w));
        }
        d += 1;
    }
    proof {
        lemma_spread(*t, v as int, x, *to, m@);
    }
    Some(m)
}

proof fn lemma_from_starts(t: ProgramText, v: int, x: usize, starts: Vec<u64>, m: Seq<PointMap>)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Slice { x, starts }),
        t.values@[x as int].element == t.values@[v].element,
        m.len() == width_of(t, x as int) && wide(m, width_of(t, v)),
        forall|p: Seq<int>| lin(m[0], p) == #[trigger] p[0],
        m.len() == width_of(t, v) && starts@.len() == m.len() - 1,
        forall|e: int, p: Seq<int>|
            0 <= e < m.len() - 1 ==> #[trigger] lin(m[e + 1], p) == p[e + 1] + starts@[e],
    ensures
        moves_by(t, v, x as int, m),
{
    lemma_before(t, v);
    assert forall|s: RunInputs, p: Seq<int>| p.len() == width_of(t, v) implies #[trigger] val(
        t,
        s,
        v,
        p,
    ) == val(t, s, x as int, place(m, p)) by {
        lemma_slice(t, s, v, x, starts, p[0], p.skip(1));
        reveal(moved);
        lemma_split(m, p, moved(starts@, p.skip(1)));
    }
}

/// From `starts` on.
fn from_starts(t: &ProgramText, v: usize, x: usize, starts: &Vec<u64>) -> (r: Option<Vec<PointMap>>)
    requires
        ordered(*t) && v < t.values@.len() && t.values@[v as int].line == (Line::Slice {
            x,
            starts: *starts,
        }) && x < v,
    ensures
        r matches Some(m) ==> moves_by(*t, v as int, x as int, m@),
{
    let (value, of) = (&t.values[v], &t.values[x]);
    let (axes, inner) = (value.shape.len(), of.shape.len());
    if axes >= 64 || of.element != value.element || inner != axes || starts.len() != axes {
        return None;
    }
    let w = axes + 1;
    let mut m: Vec<PointMap> = Vec::new();
    m.push(number(0, 0, w));
    let mut d: usize = 0;
    while d < inner
        invariant
            d <= inner && w == axes + 1 && axes < 64 && m@.len() == d + 1 && wide(m@, w as int),
            forall|p: Seq<int>| lin(m@[0], p) == #[trigger] p[0],
            inner == axes && starts@.len() == axes,
            forall|e: int, p: Seq<int>|
                0 <= e < d ==> #[trigger] lin(m@[e + 1], p) == p[e + 1] + starts@[e],
        decreases inner - d,
    {
        if starts[d] > 0x7fff_ffff {
            return None;
        }
        m.push(number(d + 1, starts[d] as i64, w));
        d += 1;
    }
    proof {
        lemma_from_starts(*t, v as int, x, *starts, m@);
    }
    Some(m)
}

/// The places that a transpose, a broadcast or a slice reads, as one map. `None` for a line that
/// is no such move.
pub(crate) fn moved_by(t: &ProgramText, v: usize) -> (r: Option<(usize, Vec<PointMap>)>)
    requires
        ordered(*t) && v < t.values@.len(),
    ensures
        r matches Some((x, m)) ==> moves_by(*t, v as int, x as int, m@) && operands(
            t.values@[v as int].line,
        ) == seq![x] && only_moves(t.values@[v as int].line),
{
    proof {
        lemma_before(*t, v as int);
        reveal(operands);
    }
    match &t.values[v].line {
        Line::Barrier(x) => Some((*x, as_before(t, v, *x)?)),
        Line::Transpose { x, from } => Some((*x, turned(t, v, *x, from)?)),
        Line::Broadcast { x, to } => Some((*x, spread(t, v, *x, to)?)),
        Line::Slice { x, starts } => Some((*x, from_starts(t, v, *x, starts)?)),
        _ => None,
    }
}

/// The same element of the definition, by two names.
#[verifier::opaque]
pub(crate) open(crate) spec fn one_element(
    d: ProgramText,
    (n, m): (int, Seq<PointMap>),
    (y, at): (int, Seq<PointMap>),
    sizes: Seq<u64>,
) -> bool {
    forall|s: RunInputs, p: Seq<int>|
        boxed(sizes, p) ==> #[trigger] val(d, s, n, place(m, p)) == val(d, s, y, place(at, p))
}

/// One move more.
proof fn lemma_one_more(
    d: ProgramText,
    (n, all): (int, Seq<PointMap>),
    (x, next): (int, Seq<PointMap>),
    (y, at): (int, Seq<PointMap>),
    sizes: Seq<u64>,
)
    requires
        one_element(d, (n, all), (x, next), sizes),
        forall|s: RunInputs, p: Seq<int>|
            boxed(sizes, p) ==> #[trigger] val(d, s, y, place(at, p)) == val(
                d,
                s,
                x,
                place(next, p),
            ),
    ensures
        one_element(d, (n, all), (y, at), sizes),
{
    reveal(one_element);
}

/// **The node behind all moves**: value `y` of the definition at `at` is value `r.0` at `r.1`,
/// everywhere in the box, and that one is no move that is looked through, or the first at which the
/// walk `ends`.
pub(crate) fn looked_to(
    d: &ProgramText,
    y: usize,
    at: Vec<PointMap>,
    sizes: &Vec<u64>,
    ends: Option<&Vec<bool>>,
) -> (r: Option<(usize, Vec<PointMap>)>)
    requires
        ordered(*d) && y < d.values@.len() && at@.len() == width_of(*d, y as int),
        wide(at@, sizes@.len() as int),
    ensures
        r matches Some((n, m)) ==> n <= y && m@.len() == width_of(*d, n as int) && wide(
            m@,
            sizes@.len() as int,
        ) && one_element(*d, (n as int, m@), (y as int, at@), sizes@),
    decreases y,
{
    if let Some(all) = ends {
        if y < all.len() && all[y] {
            proof {
                reveal(one_element);
            }
            return Some((y, at));
        }
    }
    let (x, next) = match moved_by(d, y) {
        Some((x, m)) => (x, all_behind(&m, &at, sizes.len())?),
        None => match unshaped(d, y, &at, sizes) {
            Some(found) => found,
            None => if let Some(found) = unjoined(d, y, &at, sizes) {
                found
            } else {
                proof {
                    reveal(one_element);
                }
                return Some((y, at));
            },
        },
    };
    proof {
        assert(forall|p: Seq<int>| #[trigger] place(at@, p).len() == width_of(*d, y as int));
    }
    let ghost its = next@;
    let (n, all) = looked_to(d, x, next, sizes, ends)?;
    proof {
        lemma_one_more(*d, (n as int, all@), (x as int, its), (y as int, at@), sizes@);
    }
    Some((n, all))
}

/// The same, as far as there is a move.
pub(crate) fn looked_through(d: &ProgramText, y: usize, at: Vec<PointMap>, sizes: &Vec<u64>) -> (r:
    Option<(usize, Vec<PointMap>)>)
    requires
        ordered(*d) && y < d.values@.len() && at@.len() == width_of(*d, y as int),
        wide(at@, sizes@.len() as int),
    ensures
        r matches Some((n, m)) ==> n <= y && m@.len() == width_of(*d, n as int) && wide(
            m@,
            sizes@.len() as int,
        ) && one_element(*d, (n as int, m@), (y as int, at@), sizes@),
{
    looked_to(d, y, at, sizes, None)
}

/// Where piece `k` begins.
#[verifier::opaque]
pub(crate) open(crate) spec fn begins(lengths: Seq<int>, k: int) -> int
    decreases k,
{
    if k <= 0 {
        0
    } else {
        begins(lengths, k - 1) + lengths[k - 1]
    }
}

pub(crate) proof fn lemma_begins_above(lengths: Seq<int>, k: int)
    requires
        0 <= k <= lengths.len() && forall|j: int|
            0 <= j < lengths.len() ==> #[trigger] lengths[j] >= 0,
    ensures
        0 <= begins(lengths, k),
    decreases k,
{
    reveal(begins);
    if k > 0 {
        lemma_begins_above(lengths, k - 1);
    }
}

pub(crate) proof fn lemma_begins_later(lengths: Seq<int>, k: int)
    requires
        0 < k <= lengths.len(),
    ensures
        begins(lengths, k) == lengths[0] + begins(lengths.drop_first(), k - 1),
    decreases k,
{
    reveal_with_fuel(begins, 2);
    if k > 1 {
        lemma_begins_later(lengths, k - 1);
    }
}

pub(crate) proof fn lemma_begins_next(lengths: Seq<int>, k: int)
    requires
        0 <= k,
    ensures
        begins(lengths, 0) == 0 && begins(lengths, k + 1) == begins(lengths, k) + lengths[k],
{
    reveal_with_fuel(begins, 2);
}

/// The place `at` of piece `k` is that in the whole.
pub(crate) proof fn lemma_in_piece(lengths: Seq<int>, k: int, at: int)
    requires
        0 <= k < lengths.len() && 0 <= at < lengths[k],
        forall|j: int| 0 <= j < lengths.len() ==> #[trigger] lengths[j] >= 0,
    ensures
        part_of(lengths, begins(lengths, k) + at) == (k, at),
    decreases lengths.len(),
{
    reveal(part_of);
    if k == 0 {
        reveal(begins);
    } else {
        let rest = lengths.drop_first();
        lemma_begins_later(lengths, k);
        lemma_begins_above(rest, k - 1);
        assert(rest[k - 1] == lengths[k]);
        assert forall|j: int| 0 <= j < rest.len() implies #[trigger] rest[j] >= 0 by {
            assert(rest[j] == lengths[j + 1]);
        }
        lemma_in_piece(rest, k - 1, at);
    }
}

/// One element of the whole, by its piece.
pub(crate) proof fn lemma_one_piece(
    t: ProgramText,
    s: RunInputs,
    v: int,
    (xs, dim): (Vec<usize>, u64),
    k: int,
    p: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && 0 <= k < xs@.len(),
        t.values@[v].line == (Line::Concatenate { xs, dim }) && dim + 1 < p.len(),
        t.values@[xs@[k] as int].element == t.values@[v].element,
        part_of(lengths_at(t, xs@, dim as int), p[dim + 1]).0 == k,
    ensures
        val(t, s, v, p) == val(
            t,
            s,
            xs@[k] as int,
            p.update(dim + 1, part_of(lengths_at(t, xs@, dim as int), p[dim + 1]).1),
        ),
{
    let (lengths, c, i) = (lengths_at(t, xs@, dim as int), p[0], p.skip(1));
    let at = part_of(lengths, p[dim + 1]).1;
    assert(i[dim as int] == p[dim + 1]);
    lemma_concatenate(t, s, v, xs, dim, lengths, c, i);
    assert(p.update(dim + 1, at).skip(1) =~= i.update(dim as int, at));
}

pub(crate) proof fn lemma_unjoined(
    (d, y): (ProgramText, int),
    (xs, dim): (Vec<usize>, u64),
    (k, from): (int, int),
    (at, m): (Seq<PointMap>, Seq<PointMap>),
    (l, sizes): (PointMap, Seq<u64>),
)
    requires
        ordered(d) && 0 <= y < d.values@.len() && 0 <= k < xs@.len() && xs@[k] < y,
        d.values@[y].line == (Line::Concatenate { xs, dim }) && dim + 1 < width_of(d, y),
        d.values@[xs@[k] as int].element == d.values@[y].element,
        at.len() == width_of(d, y) && m.len() == width_of(d, xs@[k] as int),
        m.len() == at.len() && wide(m, sizes.len() as int),
        from == begins(lengths_at(d, xs@, dim as int), k),
        forall|p: Seq<int>| #[trigger] lin(l, p) == lin(at[dim + 1], p) - from,
        forall|e: int, p: Seq<int>|
            0 <= e < m.len() ==> #[trigger] lin(m[e], p) == (if e == dim + 1 {
                lin(l, p)
            } else {
                lin(at[e], p)
            }),
        forall|p: Seq<int>| #[trigger]
            boxed(sizes, p) ==> boxed(box_of(d, xs@[k] as int), place(m, p)),
    ensures
        reads_back_to(d, (y, at), (xs@[k] as int, m), sizes),
{
    let (x, lengths) = (xs@[k] as int, lengths_at(d, xs@, dim as int));
    assert forall|s: RunInputs, p: Seq<int>| boxed(sizes, p) implies #[trigger] val(
        d,
        s,
        y,
        place(at, p),
    ) == val(d, s, x, place(m, p)) by {
        let (q, a) = (place(at, p), lin(l, p));
        assert(boxed(box_of(d, x), place(m, p)));
        assert(place(m, p)[dim + 1] == a && box_of(d, x)[dim + 1] == lengths[k]);
        lemma_in_piece(lengths, k, a);
        assert(q[dim + 1] == from + a);
        lemma_one_piece(d, s, y, (xs, dim), k, q);
        assert(q.update(dim + 1, a) =~= place(m, p));
    }
}

/// How long the pieces are.
pub(crate) open(crate) spec fn lengths_at(t: ProgramText, xs: Seq<usize>, dim: int) -> Seq<int> {
    Seq::new(xs.len(), |k: int| t.values@[xs[k] as int].shape@[dim] as int)
}

/// **A join looked through**: the piece that the whole box lies in, and where.
pub(crate) fn unjoined(d: &ProgramText, y: usize, at: &Vec<PointMap>, sizes: &Vec<u64>) -> (r:
    Option<(usize, Vec<PointMap>)>)
    requires
        ordered(*d) && y < d.values@.len() && at@.len() == width_of(*d, y as int),
        wide(at@, sizes@.len() as int),
    ensures
        r matches Some((x, m)) ==> reads_back_to(*d, (y as int, at@), (x as int, m@), sizes@),
{
    let Line::Concatenate { xs, dim } = &d.values[y].line else {
        return None;
    };
    if *dim >= d.values[y].shape.len() as u64 {
        return None;
    }
    let (e, w, none) = (*dim as usize, sizes.len(), Vec::new());
    let ghost lengths = lengths_at(*d, xs@, e as int);
    let mut k: usize = 0;
    let mut from: u64 = 0;
    proof {
        lemma_before(*d, y as int);
        lemma_begins_next(lengths, 0);
    }
    while k < xs.len()
        invariant
            k <= xs@.len() && ordered(*d) && y < d.values@.len() && e + 1 < width_of(*d, y as int),
            d.values@[y as int].line == (Line::Concatenate { xs: *xs, dim: *dim }) && e == *dim,
            at@.len() == width_of(*d, y as int) && wide(at@, w as int) && w == sizes@.len(),
            lengths == lengths_at(*d, xs@, e as int) && from == begins(lengths, k as int),
            forall|j: int|
                0 <= j < xs@.len() ==> #[trigger] xs@[j] < y && none@ == Seq::<u64>::empty(),
        decreases xs@.len() - k,
    {
        let x = xs[k];
        if from > 0x7fff_ffff || d.values[x].element != d.values[y].element
            || d.values[x].shape.len() != d.values[y].shape.len() {
            return None;
        }
        assert(at@[e + 1].ks@.len() == w);
        let back = constant(from as i64, w);
        let l = add_scaled(&at[e + 1], -1, &back)?;
        let long = d.values[x].shape[e];
        if stays(&l, sizes, long) {
            let of = box_with(d, x, &none);
            assert(of@ =~= box_of(*d, x as int));
            let ghost one = l;
            assert(forall|p: Seq<int>| #[trigger]
                lin(one, p) == lin(at@[e + 1], p) + -1 * lin(back, p));
            let m = with_one(at, e + 1, l, w);
            if !all_stay(&m, sizes, &of) {
                return None;
            }
            proof {
                let (b, f) = ((*xs, *dim), (k as int, from as int));
                lemma_unjoined((*d, y as int), b, f, (at@, m@), (one, sizes@));
            }
            return Some((x, m));
        }
        proof {
            lemma_begins_next(lengths, k as int);
        }
        from = from.checked_add(long)?;
        k += 1;
    }
    None
}

/// The same maps, but `l` at `e`.
pub(crate) fn with_one(at: &Vec<PointMap>, e: usize, l: PointMap, w: usize) -> (r: Vec<PointMap>)
    requires
        wide(at@, w as int) && e < at@.len() && l.ks@.len() == w,
    ensures
        r@.len() == at@.len() && wide(r@, w as int),
        forall|k: int, p: Seq<int>|
            0 <= k < r@.len() ==> #[trigger] lin(r@[k], p) == (if k == e {
                lin(l, p)
            } else {
                lin(at@[k], p)
            }),
{
    let mut all = copied(at, Ghost(w as int));
    let ghost own = all@;
    all.set(e, l);
    proof {
        assert forall|k: int, p: Seq<int>| 0 <= k < all@.len() implies #[trigger] lin(all@[k], p)
            == (if k == e {
            lin(l, p)
        } else {
            lin(at@[k], p)
        }) by {
            assert(place(own, p) == place(at@, p));
            assert(place(own, p)[k] == place(at@, p)[k]);
        }
    }
    all
}

/// The box of a value's points, and `more` behind it.
pub(crate) fn box_with(t: &ProgramText, v: usize, more: &Vec<u64>) -> (r: Vec<u64>)
    requires
        v < t.values@.len(),
    ensures
        r@ == box_of(*t, v as int) + more@,
{
    let mut all: Vec<u64> = Vec::new();
    all.push(t.chips);
    let shape = &t.values[v].shape;
    let mut d: usize = 0;
    while d < shape.len()
        invariant
            d <= shape@.len() && all@ == seq![t.chips] + shape@.take(d as int),
        decreases shape@.len() - d,
    {
        all.push(shape[d]);
        d += 1;
        assert(all@ =~= seq![t.chips] + shape@.take(d as int));
    }
    assert(shape@.take(d as int) =~= shape@);
    d = 0;
    while d < more.len()
        invariant
            d <= more@.len() && all@ == seq![t.chips] + shape@ + more@.take(d as int),
        decreases more@.len() - d,
    {
        all.push(more[d]);
        d += 1;
        assert(all@ =~= seq![t.chips] + shape@ + more@.take(d as int));
    }
    assert(more@.take(d as int) =~= more@);
    all
}

/// Maps that are the same number for number name one place.
proof fn lemma_one_place_each(all: Seq<PointMap>, m: Seq<PointMap>)
    requires
        all.len() == m.len(),
        forall|e: int, p: Seq<int>| 0 <= e < m.len() ==> #[trigger] lin(all[e], p) == lin(m[e], p),
    ensures
        forall|p: Seq<int>| #[trigger] place(all, p) == place(m, p),
{
    assert forall|p: Seq<int>| #[trigger] place(all, p) == place(m, p) by {
        assert(place(all, p) =~= place(m, p));
    }
}

/// The same map once more.
pub(crate) fn copied(m: &Vec<PointMap>, Ghost(w): Ghost<int>) -> (r: Vec<PointMap>)
    requires
        wide(m@, w),
    ensures
        r@.len() == m@.len() && wide(r@, w),
        forall|p: Seq<int>| #[trigger] place(r@, p) == place(m@, p),
{
    let mut all: Vec<PointMap> = Vec::new();
    let mut d: usize = 0;
    while d < m.len()
        invariant
            d <= m@.len() && all@.len() == d && wide(m@, w) && wide(all@, w),
            forall|e: int, p: Seq<int>| 0 <= e < d ==> #[trigger] lin(all@[e], p) == lin(m@[e], p),
        decreases m@.len() - d,
    {
        let mut ks: Vec<i64> = Vec::new();
        let from = &m[d];
        let mut k: usize = 0;
        while k < from.ks.len()
            invariant
                k <= from.ks@.len() && ks@ == from.ks@.take(k as int),
            decreases from.ks@.len() - k,
        {
            ks.push(from.ks[k]);
            k += 1;
            assert(ks@ =~= from.ks@.take(k as int));
        }
        assert(ks@ =~= from.ks@);
        assert(m@[d as int].ks@.len() == w);
        all.push(PointMap { base: from.base, ks });
        d += 1;
    }
    proof {
        lemma_one_place_each(all@, m@);
    }
    all
}

/// A reshape at one point: `i` and `j` have one number in their rows.
pub(crate) proof fn lemma_one_reshape(
    t: ProgramText,
    s: RunInputs,
    v: int,
    x: usize,
    p: Seq<int>,
    q: Seq<int>,
)
    requires
        ordered(t) && 0 <= v < t.values@.len() && t.values@[v].line == (Line::Reshape(x)),
        t.values@[x as int].element == t.values@[v].element && p[0] == q[0],
        inside(t.values@[x as int].shape@, q.skip(1)),
        flat(t.values@[x as int].shape@, q.skip(1)) == flat(t.values@[v].shape@, p.skip(1)),
    ensures
        val(t, s, v, p) == val(t, s, x as int, q),
{
    lemma_reshape(t, s, v, x, p[0], p.skip(1));
    lemma_flat(t.values@[x as int].shape@, q.skip(1));
    reveal(reshaped);
}

pub(crate) proof fn lemma_unshaped(
    (d, y, x): (ProgramText, int, usize),
    (at, m): (Seq<PointMap>, Seq<PointMap>),
    (l, f): (PointMap, PointMap),
    sizes: Seq<u64>,
)
    requires
        ordered(d) && 0 <= y < d.values@.len() && d.values@[y].line == (Line::Reshape(x)),
        d.values@[x as int].element == d.values@[y].element && x < y,
        at.len() == width_of(d, y) && m.len() == width_of(d, x as int),
        wide(m, sizes.len() as int),
        forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> boxed(box_of(d, y), place(at, p)),
        forall|p: Seq<int>| #[trigger] lin(m[0], p) == lin(at[0], p),
        at_flat(d.values@[x as int].shape@, sizes, f, m),
        forall|q: Seq<int>|
            q.len() == width_of(d, y) ==> #[trigger] lin(l, q) == flat(
                d.values@[y].shape@,
                q.skip(1),
            ),
        forall|p: Seq<int>| #[trigger] lin(f, p) == lin(l, place(at, p)),
    ensures
        reads_back_to(d, (y, at), (x as int, m), sizes),
{
    reveal(at_flat);
    let shape = d.values@[x as int].shape@;
    assert forall|p: Seq<int>| #[trigger] boxed(sizes, p) implies boxed(
        box_of(d, x as int),
        place(m, p),
    ) by {
        let (q, i, z) = (place(m, p), place(m, p).skip(1), box_of(d, x as int));
        lemma_inside(shape, i);
        assert(place(at, p)[0] == q[0] && 0 <= place(at, p)[0] < box_of(d, y)[0]);
        assert forall|e: int| 0 <= e < q.len() implies 0 <= #[trigger] q[e] < z[e] by {
            if e > 0 {
                assert(0 <= i[e - 1] < shape[e - 1]);
            }
        }
    }
    assert forall|s: RunInputs, p: Seq<int>| boxed(sizes, p) implies #[trigger] val(
        d,
        s,
        y,
        place(at, p),
    ) == val(d, s, x as int, place(m, p)) by {
        assert(place(m, p)[0] == place(at, p)[0]);
        assert(lin(f, p) == lin(l, place(at, p)));
        lemma_one_reshape(d, s, y, x, place(at, p), place(m, p));
    }
}

/// What a reshape reads at the places that a map gives, if that is linear in the box.
pub(crate) open(crate) spec fn reads_back_to(
    d: ProgramText,
    (y, at): (int, Seq<PointMap>),
    (x, m): (int, Seq<PointMap>),
    sizes: Seq<u64>,
) -> bool {
    &&& 0 <= x < y && m.len() == width_of(d, x) && wide(m, sizes.len() as int)
    &&& forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> boxed(box_of(d, x), place(m, p))
    &&& forall|s: RunInputs, p: Seq<int>|
        boxed(sizes, p) ==> #[trigger] val(d, s, y, place(at, p)) == val(d, s, x, place(m, p))
}

/// **A reshape looked through**: where its operand has what stands at `at`.
pub(crate) fn unshaped(d: &ProgramText, y: usize, at: &Vec<PointMap>, sizes: &Vec<u64>) -> (r:
    Option<(usize, Vec<PointMap>)>)
    requires
        ordered(*d) && y < d.values@.len() && at@.len() == width_of(*d, y as int),
        wide(at@, sizes@.len() as int),
    ensures
        r matches Some((x, m)) ==> reads_back_to(*d, (y as int, at@), (x as int, m@), sizes@),
{
    let Line::Reshape(x) = &d.values[y].line else {
        return None;
    };
    let x = *x;
    proof {
        lemma_before(*d, y as int);
    }
    let (own, w) = (&d.values[y].shape, sizes.len());
    if d.values[x].element != d.values[y].element || own.len() >= 1000 {
        return None;
    }
    if !all_stay(at, sizes, &with_chips(d.chips, own)) {
        return None;
    }
    let l = flat_form(own)?;
    let f = behind(&l, at, w)?;
    let chip = add_scaled(&constant(0, w), 1, &at[0])?;
    let m = unflattened(&d.values[x].shape, sizes, &f, chip)?;
    proof {
        lemma_unshaped((*d, y as int, x), (at@, m@), (l, f), sizes@);
    }
    Some((x, m))
}

/// The chips, then these lengths.
pub(crate) fn with_chips(chips: u64, all: &Vec<u64>) -> (r: Vec<u64>)
    ensures
        r@ == seq![chips] + all@,
{
    let mut r: Vec<u64> = Vec::new();
    r.push(chips);
    let mut d: usize = 0;
    while d < all.len()
        invariant
            d <= all@.len() && r@ == seq![chips] + all@.take(d as int),
        decreases all@.len() - d,
    {
        r.push(all[d]);
        d += 1;
        assert(r@ =~= seq![chips] + all@.take(d as int));
    }
    assert(all@.take(d as int) =~= all@);
    r
}

} // verus!
