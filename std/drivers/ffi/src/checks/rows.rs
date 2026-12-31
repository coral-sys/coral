//! **Which copies of a list are the slices of one copy in three dimensions** ([`rows_at_head`]).
//! The pieces of a stored page lie in one store a layer. Where the stores stand at one even
//! distance, and the pieces on the host too, the driver moves the whole page by one call, and each
//! slice of that call is one piece.
//!
//! The answer ([`SliceCopy`]) is what the call is given, number by number, so nothing is worked out
//! between the look and the call. `moves_these` says what it is worth: as many slices as copies,
//! each exactly its copy, on both sides. All of them lie inside one allocation that the driver
//! gave, on each side (`in_one_allocation`).
//!
//! A needless no costs calls and never a byte: a copy that is not taken here goes alone.
#![allow(
    clippy::manual_range_contains,
    reason = "Verus has no specification for `contains` of a range"
)]
#[cfg(verus_keep_ghost)]
use super::read::{any_order, lemma_rising_any_order};
use super::read::{RawAddr, TakenCopy};
use super::span::LiveSet;
#[cfg(verus_keep_ghost)]
use super::span::LiveSpan;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_equality_converse, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;

verus! {

/// The narrowest and the widest slice, in bytes: 32 KiB and 128 KiB, the pieces of a page that
/// `driver_probe` asks the call for on a card. A copy of another size goes alone. NVIDIA's H100
/// would take rows up to 2 GiB less one byte.
pub const LEAST: usize = 32 * 1024;

/// See [`LEAST`].
pub const WIDEST: usize = 128 * 1024;

/// **A copy in three dimensions, one row a slice.** On each side slice `z` begins `z` times `rows`
/// times `width` bytes behind `first`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SliceCopy {
    /// Where slice 0 goes.
    pub dst: RawAddr,
    /// Where slice 0 comes from.
    pub src: RawAddr,
    /// The bytes of a slice, and from row to row on both sides.
    pub width: usize,
    /// How many rows it is from slice to slice at the target.
    pub dst_rows: usize,
    /// The same at the source.
    pub src_rows: usize,
    /// How many slices.
    pub slices: usize,
}

/// **Where slice `z` begins, as the driver's maker says it**: `first + z * rows * pitch`.
// verus-lint: allow(no-new-open-spec): the vendor's sentence, which the trust assumption cites
pub open spec fn slice_at(first: int, rows: usize, pitch: usize, z: int) -> int {
    first + z * (rows * pitch)
}

/// Slice `z` of `c` is the copy `p`: from the same place to the same place, and no byte more or
/// less.
pub closed spec fn slice_is(c: SliceCopy, z: int, p: TakenCopy) -> bool {
    &&& p.bytes() == c.width
    &&& p.target().at() == slice_at(c.dst.at(), c.dst_rows, c.width, z)
    &&& p.source().at() == slice_at(c.src.at(), c.src_rows, c.width, z)
    &&& (p.target() is MappedHost) == (c.dst is MappedHost)
    &&& (p.source() is MappedHost) == (c.src is MappedHost)
}

/// **The one call `c` moves what the copies `s` move**: it has a slice for each of them and none
/// besides, each slice is its copy, and in whatever order the slices go the bytes are the same.
pub closed spec fn moves_these(c: SliceCopy, s: Seq<TakenCopy>) -> bool {
    &&& c.slices == s.len() && LEAST <= c.width <= WIDEST
    &&& forall|z: int| 0 <= z < s.len() ==> slice_is(c, z, #[trigger] s[z])
    &&& any_order(s)
}

/// Range `i` of what the driver gave holds all bytes from slice 0's first to the last slice's last.
// verus-lint: allow(no-new-open-spec): what a yes of rows_at_head says
pub open spec fn holds_all(x: LiveSpan, first: RawAddr, rows: usize, c: SliceCopy) -> bool {
    &&& !(x.kind is Chunk) && (x.kind is Host) == (first is MappedHost)
    &&& x.start <= first.at()
    &&& slice_at(first.at(), rows, c.width, c.slices - 1) + c.width <= x.end
}

/// **On each side all slices lie inside one allocation**, one of `given`.
pub closed spec fn in_one_allocation(given: Seq<LiveSpan>, c: SliceCopy) -> bool {
    &&& exists|i: int| 0 <= i < given.len() && holds_all(#[trigger] given[i], c.dst, c.dst_rows, c)
    &&& exists|i: int| 0 <= i < given.len() && holds_all(#[trigger] given[i], c.src, c.src_rows, c)
}

// ---------------------------------------------------------------- The look
/// How many bytes further `to` lies than `from`: `n` or more, in memory of the same kind.
fn further(from: RawAddr, to: RawAddr, n: u64) -> (r: Option<u64>)
    requires
        n > 0,
    ensures
        r matches Some(d) ==> to.at() == from.at() + d && d >= n && (to is MappedHost) == (
        from is MappedHost),
{
    let ((a, a_host), (b, b_host)) = (from.parts(), to.parts());
    if a_host != b_host || b < a {
        return None;
    }
    let d = b - a;
    if d >= n {
        Some(d)
    } else {
        None
    }
}

/// One slice further is one distance more.
proof fn lemma_next_slice(first: RawAddr, rows: usize, pitch: usize, z: int)
    ensures
        slice_at(first.at(), rows, pitch, z + 1) == slice_at(first.at(), rows, pitch, z) + rows
            * pitch,
        slice_at(first.at(), rows, pitch, 0) == first.at(),
{
    lemma_mul_is_distributive_add_other_way(rows * pitch, z, 1);
    lemma_mul_basics(rows * pitch);
}

/// A later slice begins behind the end of an earlier one.
proof fn lemma_slices_apart(first: RawAddr, rows: usize, pitch: usize, y: int, z: int)
    requires
        y < z && rows >= 1,
    ensures
        slice_at(first.at(), rows, pitch, y) + pitch <= slice_at(first.at(), rows, pitch, z),
{
    lemma_mul_inequality(1, rows as int, pitch as int);
    lemma_mul_basics(pitch as int);
    lemma_mul_inequality(1, z - y, rows * pitch);
    lemma_mul_basics(rows * pitch);
    lemma_mul_is_distributive_add_other_way(rows * pitch, z - y, y);
}

/// How many rows of `n` bytes the distance `d` is. `None`: not a whole number of them.
#[allow(clippy::cast_possible_truncation, reason = "a number over usize::MAX is refused first")]
fn rows_in(d: u64, n: usize) -> (r: Option<usize>)
    requires
        0 < n && n <= d,
    ensures
        r matches Some(rows) ==> rows >= 1 && rows * n == d,
{
    let rows = d / n as u64;
    let whole = match rows.checked_mul(n as u64) {
        Some(back) => back == d,
        None => false,
    };
    if whole && rows <= usize::MAX as u64 {
        proof {
            lemma_mul_basics(n as int);
        }
        Some(rows as usize)
    } else {
        None
    }
}

/// The slices of `c` are copies that give the same bytes in any order.
proof fn lemma_slices_any_order(c: SliceCopy, s: Seq<TakenCopy>, up: bool)
    requires
        c.width > 0 && c.dst_rows >= 1,
        (c.dst is Device) == up && (c.src is MappedHost) == up,
        forall|z: int| 0 <= z < s.len() ==> slice_is(c, z, #[trigger] s[z]),
    ensures
        any_order(s),
{
    assert forall|y: int, z: int| 0 <= y < z < s.len() implies (#[trigger] s[y]).target().at()
        + s[y].bytes() <= (#[trigger] s[z]).target().at() by {
        assert(slice_is(c, y, s[y]) && slice_is(c, z, s[z]));
        lemma_slices_apart(c.dst, c.dst_rows, c.width, y, z);
    }
    assert forall|z: int| 0 <= z < s.len() implies (#[trigger] s[z]).bytes() > 0 && (
    s[z].target() is Device) == up && (s[z].source() is MappedHost) == up by {
        assert(slice_is(c, z, s[z]));
    }
    lemma_rising_any_order(s, up);
}

/// Slices from `first` on that end before the end of the allocation around `first` lie in it.
proof fn lemma_side_held(given: Seq<LiveSpan>, first: RawAddr, rows: usize, c: SliceCopy, end: u64)
    requires
        slice_at(first.at(), rows, c.width, c.slices - 1) + c.width <= end,
        exists|i: int|
            0 <= i < given.len() && (#[trigger] given[i]).start <= first.at() && given[i].end == end
                && !(given[i].kind is Chunk) && (given[i].kind is Host) == (first is MappedHost),
    ensures
        exists|i: int| 0 <= i < given.len() && holds_all(#[trigger] given[i], first, rows, c),
{
    let i = choose|i: int|
        0 <= i < given.len() && (#[trigger] given[i]).start <= first.at() && given[i].end == end
            && !(given[i].kind is Chunk) && (given[i].kind is Host) == (first is MappedHost);
    assert(holds_all(given[i], first, rows, c));
}

/// **The one call for the copies at the head of `pieces`**, two or more: those that lie at the
/// first two's distance, up to the end of the allocation on either side. `None`: the first goes
/// alone. `given`: the allocations that the driver gave, whole.
pub fn rows_at_head(pieces: &[TakenCopy], given: &LiveSet) -> (r: Option<SliceCopy>)
    ensures
        r matches Some(c) ==> 2 <= c.slices <= pieces@.len() && moves_these(
            c,
            pieces@.take(c.slices as int),
        ) && in_one_allocation(given.view(), c),
{
    if pieces.len() < 2 {
        return None;
    }
    let ((dst, src, n), (dst_1, src_1, _)) = (pieces[0].said(), pieces[1].said());
    let ((dst_at, dst_host), (src_at, src_host)) = (dst.parts(), src.parts());
    if n < LEAST || n > WIDEST || dst_host == src_host {
        return None;
    }
    let width = n as u64;
    let (Some(to), Some(from)) = (further(dst, dst_1, width), further(src, src_1, width)) else {
        return None;
    };
    let (Some(dst_rows), Some(src_rows)) = (rows_in(to, n), rows_in(from, n)) else {
        return None;
    };
    let (Some(dst_end), Some(src_end)) = (
        given.end_around(dst_host, dst_at),
        given.end_around(src_host, src_at),
    ) else {
        return None;
    };
    if width > dst_end - dst_at || width > src_end - src_at {
        return None;
    }
    let mut slices: usize = 1;
    let ghost c = SliceCopy { dst, src, width: n, dst_rows, src_rows, slices: 1 };
    proof {
        lemma_next_slice(dst, dst_rows, n, 0);
        lemma_next_slice(src, src_rows, n, 0);
        assert(slice_is(c, 0, pieces@[0]));
    }
    while slices < pieces.len()
        invariant
            1 <= slices <= pieces@.len(),
            c == (SliceCopy { dst, src, width: n, dst_rows, src_rows, slices: 1 }) && width == n,
            0 < n && dst_rows * n == to && src_rows * n == from,
            forall|z: int| 0 <= z < slices ==> slice_is(c, z, #[trigger] pieces@[z]),
            slice_at(dst.at(), dst_rows, n, slices - 1) + n <= dst_end,
            slice_at(src.at(), src_rows, n, slices - 1) + n <= src_end,
        decreases pieces@.len() - slices,
    {
        let ((d0, s0, _), (d1, s1, m)) = (pieces[slices - 1].said(), pieces[slices].said());
        let (Some(a), Some(b)) = (further(d0, d1, width), further(s0, s1, width)) else {
            break;
        };
        let (d_at, s_at) = (d1.parts().0, s1.parts().0);
        if m != n || a != to || b != from || d_at > dst_end || width > dst_end - d_at || s_at
            > src_end || width > src_end - s_at {
            break;
        }
        proof {
            lemma_next_slice(dst, dst_rows, n, slices - 1);
            lemma_next_slice(src, src_rows, n, slices - 1);
            assert(slice_is(c, slices - 1, pieces@[slices - 1]));
            assert(slice_is(c, slices as int, pieces@[slices as int]));
        }
        slices += 1;
    }
    if slices < 2 {
        return None;
    }
    let r = SliceCopy { dst, src, width: n, dst_rows, src_rows, slices };
    proof {
        let s = pieces@.take(slices as int);
        assert forall|z: int| 0 <= z < s.len() implies slice_is(r, z, #[trigger] s[z]) by {
            assert(slice_is(c, z, pieces@[z]));
        }
        lemma_slices_any_order(r, s, !dst_host);
        lemma_side_held(given.view(), dst, dst_rows, r, dst_end);
        lemma_side_held(given.view(), src, src_rows, r, src_end);
    }
    Some(r)
}

// ---------------------------------------------------------------- What the statement refuses
/// Control: a slice too many.
proof fn lemma_a_slice_too_many(c: SliceCopy, s: Seq<TakenCopy>)
    requires
        c.slices == s.len() + 1,
    ensures
        !moves_these(c, s),
{
}

/// Control: the right call with another distance at the target.
proof fn lemma_a_wrong_distance(c: SliceCopy, rows: usize, s: Seq<TakenCopy>)
    requires
        moves_these(c, s) && s.len() >= 2 && rows != c.dst_rows,
    ensures
        !moves_these(SliceCopy { dst_rows: rows, ..c }, s),
{
    let d = SliceCopy { dst_rows: rows, ..c };
    if moves_these(d, s) {
        assert(slice_is(c, 1, s[1]) && slice_is(d, 1, s[1]));
        lemma_mul_basics(rows * c.width);
        lemma_mul_basics(c.dst_rows * c.width);
        lemma_mul_is_commutative(rows as int, c.width as int);
        lemma_mul_is_commutative(c.dst_rows as int, c.width as int);
        lemma_mul_equality_converse(c.width as int, rows as int, c.dst_rows as int);
    }
}

/// Control: the list with the stores of two pieces exchanged, `y` and `z`.
proof fn lemma_two_stores_swapped(
    c: SliceCopy,
    s: Seq<TakenCopy>,
    t: Seq<TakenCopy>,
    y: int,
    z: int,
)
    requires
        moves_these(c, s) && 0 <= y < z < s.len() && c.dst_rows >= 1 && t.len() == s.len(),
        t[y].target() == s[z].target() && t[z].target() == s[y].target(),
    ensures
        !moves_these(c, t),
{
    if moves_these(c, t) {
        assert(slice_is(c, z, s[z]) && slice_is(c, y, t[y]));
        lemma_slices_apart(c.dst, c.dst_rows, c.width, y, z);
    }
}

/// Control: slices over the border of two blocks of host memory that stand side by side.
proof fn lemma_over_a_border(given: Seq<LiveSpan>, c: SliceCopy, border: int)
    requires
        given.len() == 2 && given[0].end == border && given[1].start == border,
        c.src.at() < border < slice_at(c.src.at(), c.src_rows, c.width, c.slices - 1) + c.width,
    ensures
        !in_one_allocation(given, c),
{
}

} // verus!
