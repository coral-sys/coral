//! **The first calls of a new communicator**: how large each is ([`least`]), the memory that all of
//! them run on ([`WarmUp`]), and whether all of them were made and waited for ([`WarmUpWalk`]). A
//! library says which kinds of call it needs as data ([`FirstCalls`]), and [`FirstCalls::cover`]
//! says which calls a capture may name then. The calls themselves are made by
//! `device/comm/warm.rs`.
//!
//! A line of the library's table opens the calls that move `from` to `to` bytes. One plain call
//! inside those bounds opens it, and a capture may name a call of the line's kind only inside the
//! same bounds ([`covers`]): both ask one rule ([`within`]).
//!
//! No call here asks anything of its caller, which may be code that nobody checks. That every call
//! fits into the memory is the type invariant of [`WarmUp`], so it holds of every value that
//! exists.
use coral_driver_ffi::gpu::{CollOp, RankOf};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// The bytes that a library counts for one element in a group of `nranks`: where the call
/// `gathers`, that of every rank.
pub closed spec fn each(width: int, nranks: int, gathers: bool) -> int {
    if gathers {
        width * nranks
    } else {
        width
    }
}

/// The bytes that a library counts for a call of `count` elements.
#[verifier::opaque]
pub closed spec fn said(count: int, width: int, nranks: int, gathers: bool) -> int {
    count * each(width, nranks, gathers)
}

/// `bytes` is no less than `from` and no more than `to`, `None` for no bound.
pub closed spec fn within(from: u64, to: Option<u64>, bytes: int) -> bool {
    from <= bytes && (to matches Some(to) ==> bytes <= to)
}

/// The size of one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallSize {
    /// Its elements on one rank.
    pub count: usize,
    /// The bytes of one rank's part of a call that gathers, 0 for any other.
    pub part: usize,
    /// The bytes that the library counts for it, which are those of its result.
    pub bytes: usize,
}

/// [`each`], `None` past 2^64.
fn each_of(width: u64, nranks: u32, gathers: bool) -> (r: Option<u64>)
    ensures
        r matches Some(e) ==> e == each(width as int, nranks as int, gathers),
        r is None ==> each(width as int, nranks as int, gathers) > u64::MAX,
{
    if gathers {
        width.checked_mul(nranks as u64)
    } else {
        Some(width)
    }
}

/// The bytes that a library counts for a call of `count` elements of `width` bytes, `None` past
/// 2^64.
pub fn bytes(count: usize, width: u64, nranks: u32, gathers: bool) -> (r: Option<u64>)
    ensures
        r matches Some(b) ==> b == said(count as int, width as int, nranks as int, gathers) && each(
            width as int,
            nranks as int,
            gathers,
        ) <= u64::MAX,
        r is None ==> each(width as int, nranks as int, gathers) > u64::MAX || said(
            count as int,
            width as int,
            nranks as int,
            gathers,
        ) > u64::MAX,
{
    proof {
        reveal(said);
    }
    let e = each_of(width, nranks, gathers)?;
    (count as u64).checked_mul(e)
}

/// Whether a line of `from` to `to` bytes opens a call of `bytes`.
pub fn covers(from: u64, to: Option<u64>, bytes: u64) -> (r: bool)
    ensures
        r <==> within(from, to, bytes as int),
{
    from <= bytes && match to {
        Some(to) => bytes <= to,
        None => true,
    }
}

/// `count` is the least number of `e`s that reaches `f`.
proof fn lemma_least(f: int, e: int, count: int)
    requires
        0 < f && 0 < e && count == if f % e == 0 {
            f / e
        } else {
            f / e + 1
        },
    ensures
        0 < count <= f && f <= count * e && (count - 1) * e < f,
{
    let (q, m) = (f / e, f % e);
    lemma_fundamental_div_mod(f, e);
    lemma_mod_bound(f, e);
    lemma_div_pos_is_pos(f, e);
    lemma_div_nonincreasing(f, e);
    if m != 0 {
        lemma_div_decreases(f, e);
    }
    assert(f == e * q + m && e * 0 == 0);
    lemma_mul_is_commutative(q, e);
    lemma_mul_is_distributive_add_other_way(e, q, 1);
    lemma_mul_is_distributive_sub_other_way(e, q, 1);
}

/// The least number of `e`s that reaches `from`, and at least one.
fn first_count(from: u64, e: u64) -> (c: u64)
    requires
        0 < e,
    ensures
        0 < c && from <= c * e && (c == 1 || (c - 1) * e < from),
{
    if from == 0 {
        return 1;
    }
    proof {
        let c = if from as int % e as int == 0 {
            from as int / e as int
        } else {
            from as int / e as int + 1
        };
        lemma_least(from as int, e as int, c);
    }
    if from.is_multiple_of(e) {
        from / e
    } else {
        from / e + 1
    }
}

/// `c` elements are the first that reach `from` bytes: fewer do not, and any more have no fewer
/// bytes.
proof fn lemma_first_inside(from: int, c: int, width: int, nranks: int, gathers: bool)
    requires
        0 < c && 0 < width && 0 < nranks,
        from <= c * each(width, nranks, gathers),
        c == 1 || (c - 1) * each(width, nranks, gathers) < from,
    ensures
        said(c, width, nranks, gathers) == c * each(width, nranks, gathers),
        c <= said(c, width, nranks, gathers),
        forall|n: int|
            0 < n ==> each(width, nranks, gathers) <= #[trigger] said(n, width, nranks, gathers),
        forall|n: int| 0 < n < c ==> #[trigger] said(n, width, nranks, gathers) < from,
        forall|n: int|
            0 < n && from <= #[trigger] said(n, width, nranks, gathers) ==> said(
                c,
                width,
                nranks,
                gathers,
            ) <= said(n, width, nranks, gathers),
{
    reveal(said);
    let e = each(width, nranks, gathers);
    lemma_mul_strictly_positive(width, nranks);
    lemma_mul_increases(e, c);
    lemma_mul_is_commutative(e, c);
    assert forall|n: int| 0 < n implies e <= #[trigger] said(n, width, nranks, gathers) && (n < c
        ==> said(n, width, nranks, gathers) < from) && (from <= said(n, width, nranks, gathers)
        ==> said(c, width, nranks, gathers) <= said(n, width, nranks, gathers)) by {
        lemma_mul_increases(n, e);
        if n < c {
            lemma_mul_inequality(n, c - 1, e);
        } else {
            lemma_mul_inequality(c, n, e);
        }
    }
}

/// The parts of all ranks are the whole.
proof fn lemma_parts(c: int, width: int, nranks: int)
    requires
        0 < c && 0 < width && 0 < nranks,
    ensures
        (c * width) * nranks == said(c, width, nranks, true),
        c * width <= said(c, width, nranks, true),
{
    reveal(said);
    lemma_mul_strictly_positive(c, width);
    lemma_mul_increases(nranks, c * width);
    lemma_mul_is_commutative(nranks, c * width);
    lemma_mul_is_associative(c, width, nranks);
}

/// **The least whole call that a line of `from` to `to` bytes covers**, of elements of `width`
/// bytes in a group of `nranks`. `None` when there is none: no element, no rank, or no whole number
/// of elements inside the line.
pub fn least(from: u64, to: Option<u64>, width: u64, nranks: u32, gathers: bool) -> (r: Option<
    CallSize,
>)
    ensures
        r matches Some(s) ==> {
            &&& 0 < s.count && 0 < s.bytes && s.bytes == said(
                s.count as int,
                width as int,
                nranks as int,
                gathers,
            )
            &&& within(from, to, s.bytes as int)
            &&& s.part * nranks == if gathers {
                s.bytes as int
            } else {
                0
            }
            &&& forall|n: int|
                0 < n < s.count ==> #[trigger] said(n, width as int, nranks as int, gathers) < from
        },
        r is None && 0 < width && 0 < nranks ==> forall|n: int|
            0 < n && #[trigger] said(n, width as int, nranks as int, gathers) <= usize::MAX
                ==> !within(from, to, said(n, width as int, nranks as int, gathers)),
{
    if width == 0 || nranks == 0 {
        return None;
    }
    proof {
        lemma_mul_strictly_positive(width as int, nranks as int);
        // Where even one element has too many bytes, every call has.
        lemma_first_inside(0, 1, width as int, nranks as int, gathers);
    }
    let e = each_of(width, nranks, gathers)?;
    let count = first_count(from, e);
    proof {
        lemma_first_inside(from as int, count as int, width as int, nranks as int, gathers);
    }
    let bytes = count.checked_mul(e)?;
    if !covers(from, to, bytes) || bytes > usize::MAX as u64 {
        return None;
    }
    if !gathers {
        assert(0 * nranks == 0);
        return Some(CallSize { count: count as usize, part: 0, bytes: bytes as usize });
    }
    proof {
        lemma_parts(count as int, width as int, nranks as int);
    }
    Some(CallSize { count: count as usize, part: (count * width) as usize, bytes: bytes as usize })
}

/// **The first calls of one communicator of `nranks` ranks**, in the order that every rank makes
/// them. `K` says what a call is, which nothing here looks at.
pub struct WarmUp<K> {
    nranks: u32,
    calls: Vec<(K, CallSize)>,
    /// The bytes of the largest.
    most: usize,
}

/// One call of one rank, on a buffer of [`WarmUp::most`] bytes.
pub struct WarmCall<K> {
    /// What it is.
    pub what: K,
    /// Its elements.
    pub count: usize,
    /// Where in the buffer the rank's own part begins. The result begins where the buffer does.
    pub send_at: usize,
}

impl<K> WarmUp<K> {
    /// The size of the group.
    pub closed spec fn nranks(&self) -> u32 {
        self.nranks
    }

    /// The calls.
    pub closed spec fn calls(&self) -> Seq<(K, CallSize)> {
        self.calls@
    }

    /// The bytes of the largest call.
    pub closed spec fn room(&self) -> usize {
        self.most
    }

    /// **Every call fits into the buffer, and so do the parts of all ranks.**
    #[verifier::type_invariant]
    pub closed spec fn inv(&self) -> bool {
        &&& forall|i: int|
            0 <= i < self.calls@.len() ==> 0 < (#[trigger] self.calls@[i]).1.bytes <= self.most
                && self.calls@[i].1.part * self.nranks <= self.calls@[i].1.bytes
        &&& self.calls@.len() == 0 ==> self.most == 0
    }

    /// No call yet.
    pub fn new(nranks: u32) -> (r: WarmUp<K>)
        ensures
            r.nranks() == nranks && r.calls().len() == 0,
    {
        WarmUp { nranks, calls: Vec::new(), most: 0 }
    }

    /// **With the call that opens a line** of `from` to `to` bytes for calls of `what` as its last:
    /// the least that the line covers ([`least`]). `None` when it covers none.
    pub fn opens(self, what: K, from: u64, to: Option<u64>, width: u64, gathers: bool) -> (r:
        Option<WarmUp<K>>)
        ensures
            r matches Some(now) ==> {
                let s = now.calls().last().1;
                &&& now.nranks() == self.nranks()
                &&& now.calls() == self.calls().push((what, s))
                &&& s.bytes == said(s.count as int, width as int, self.nranks() as int, gathers)
                    && within(from, to, s.bytes as int)
            },
    {
        proof {
            use_type_invariant(&self);
        }
        let size = least(from, to, width, self.nranks, gathers)?;
        let WarmUp { nranks, mut calls, most } = self;
        let ghost was = calls@;
        calls.push((what, size));
        let most = if size.bytes > most {
            size.bytes
        } else {
            most
        };
        proof {
            assert forall|i: int| 0 <= i < calls@.len() implies 0 < (#[trigger] calls@[i]).1.bytes
                <= most && calls@[i].1.part * nranks <= calls@[i].1.bytes by {
                assert(calls@[i] == if i < was.len() {
                    was[i]
                } else {
                    (what, size)
                });
            }
        }
        Some(WarmUp { nranks, calls, most })
    }

    /// The bytes that all the calls run on: 0 without a call.
    pub fn most(&self) -> (r: usize)
        ensures
            r == self.room() && (r == 0 <==> self.calls().len() == 0),
    {
        proof {
            use_type_invariant(self);
            if self.calls@.len() > 0 {
                assert(0 < self.calls@[0].1.bytes);
            }
        }
        self.most
    }

    /// The way of the rank `at` through the calls, none of them made.
    pub fn walk(&self, at: RankOf) -> (r: WarmUpWalk<'_, K>)
        ensures
            r.round() == *self && r.rank() == at.rank && r.made() == 0 && !r.done(),
    {
        WarmUpWalk { round: self, rank: at.rank, made: 0, waited: false }
    }
}

/// **One rank's way through the first calls**: how many it was given to make, and whether it waited
/// for them.
pub struct WarmUpWalk<'a, K> {
    round: &'a WarmUp<K>,
    rank: u32,
    made: usize,
    waited: bool,
}

impl<'a, K> WarmUpWalk<'a, K> {
    /// The calls.
    pub closed spec fn round(&self) -> WarmUp<K> {
        *self.round
    }

    /// The rank.
    pub closed spec fn rank(&self) -> u32 {
        self.rank
    }

    /// How many calls were given to be made.
    pub closed spec fn made(&self) -> int {
        self.made as int
    }

    /// Every call was given, and what was given was waited for after the last.
    pub closed spec fn done(&self) -> bool {
        self.waited && self.made == self.round.calls@.len()
    }

    /// **The next call to make**, each once and in order; `None` after the last, and for a rank
    /// outside the group. It stays in a buffer of [`WarmUp::most`] bytes.
    pub fn next(&mut self) -> (r: Option<WarmCall<K>>) where K: Copy
        ensures
            final(self).round() == old(self).round() && final(self).rank() == old(self).rank(),
            r is None ==> *final(self) == *old(self) && (old(self).made() >= old(
                self,
            ).round().calls().len() || old(self).rank() >= old(self).round().nranks()),
            r matches Some(c) ==> {
                let (what, size) = old(self).round().calls()[old(self).made()];
                &&& old(self).made() < old(self).round().calls().len()
                &&& final(self).made() == old(self).made() + 1 && !final(self).done()
                &&& c.what == what && c.count == size.count
                &&& c.send_at == old(self).rank() * size.part && c.send_at + size.part <= size.bytes
                    <= old(self).round().room()
            },
    {
        if self.rank >= self.round.nranks || self.made >= self.round.calls.len() {
            return None;
        }
        let (what, size) = self.round.calls[self.made];
        proof {
            use_type_invariant(self.round);
            assert(self.round.calls@[self.made as int].1 == size);
            let (rank, n, part) = (self.rank as int, self.round.nranks as int, size.part as int);
            lemma_mul_nonnegative(rank, part);
            lemma_mul_is_distributive_add_other_way(part, rank, 1);
            lemma_mul_inequality(rank + 1, n, part);
            lemma_mul_is_commutative(n, part);
        }
        self.made += 1;
        self.waited = false;
        Some(WarmCall { what, count: size.count, send_at: self.rank as usize * size.part })
    }

    /// **All that was given was waited for.** Gives whether that was every call: only then are the
    /// first calls done.
    pub fn waited(&mut self) -> (r: bool)
        ensures
            r == final(self).done() && r == (old(self).made() == old(self).round().calls().len()),
            final(self).round() == old(self).round() && final(self).rank() == old(self).rank()
                && final(self).made() == old(self).made(),
    {
        self.waited = self.made == self.round.calls.len();
        self.waited
    }

    /// Whether the first calls are done.
    pub fn is_done(&self) -> (r: bool)
        ensures
            r == self.done(),
    {
        self.waited && self.made == self.round.calls.len()
    }
}

// ---------------------------------------------------------------- what a library needs, and what a
// capture may name
/// **The calls that one plain call of a communicator opens**: those of `op` on elements of `dtype`
/// that move `from` to `to` bytes. A call's bytes are counted as the library counts them: the
/// larger of its send and receive bytes on one rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FirstCallBand {
    /// The collective, a broadcast with its root.
    pub op: CollOp,
    /// The element type's code. Whether a call of one type opens those of another was not measured.
    pub dtype: i32,
    /// The least bytes.
    pub from: u64,
    /// The most bytes, `None` for no bound.
    pub to: Option<u64>,
}

/// **The plain calls of a new communicator**, in the order that every rank makes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FirstCalls {
    /// One call for each line. Empty: the library needs none.
    pub lines: Vec<FirstCallBand>,
    /// The bytes of an element, by the library's code of its type; of two for one type the first
    /// counts.
    pub widths: Vec<(i32, u64)>,
    /// The calls that the library's plug-in makes by kernels of its own: they open nothing in the
    /// library, so no first call of theirs is made, and a capture may name them.
    pub own: Vec<FirstCallBand>,
}

/// What one plain call is: the collective and the element type's code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmKind {
    /// The collective.
    pub op: CollOp,
    /// The element type's code.
    pub dtype: i32,
}

/// The bytes of an element of `dtype`, by the first of `widths` from `i` on that names it.
pub closed spec fn width_from(widths: Seq<(i32, u64)>, dtype: i32, i: int) -> Option<u64>
    decreases widths.len() - i,
{
    if i < 0 || i >= widths.len() {
        None
    } else if widths[i].0 == dtype {
        Some(widths[i].1)
    } else {
        width_from(widths, dtype, i + 1)
    }
}

/// The line is for this collective, with its root or its pair, on this type, and `bytes` lies
/// within its bounds.
pub closed spec fn line_holds(l: FirstCallBand, op: CollOp, dtype: i32, bytes: int) -> bool {
    l.op == op && l.dtype == dtype && within(l.from, l.to, bytes)
}

/// One of `lines` holds the call.
pub closed spec fn some_line_holds(
    lines: Seq<FirstCallBand>,
    op: CollOp,
    dtype: i32,
    bytes: int,
) -> bool {
    exists|i: int| 0 <= i < lines.len() && line_holds(#[trigger] lines[i], op, dtype, bytes)
}

/// Whether the two are one collective, with one root or one pair.
fn same_op(a: CollOp, b: CollOp) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (CollOp::AllReduceSum, CollOp::AllReduceSum) => true,
        (CollOp::AllGather, CollOp::AllGather) => true,
        (CollOp::ReduceScatterSum, CollOp::ReduceScatterSum) => true,
        (CollOp::Broadcast { root: x }, CollOp::Broadcast { root: y }) => x == y,
        (CollOp::SendRecv { src: x, dst: v }, CollOp::SendRecv { src: y, dst: w }) => x == y && v
            == w,
        _ => false,
    }
}

/// Whether the library counts the bytes of `op` over all ranks.
fn gathers(op: CollOp) -> (r: bool)
    ensures
        r == (op is AllGather),
{
    matches!(op, CollOp::AllGather)
}

fn any_line_holds(lines: &[FirstCallBand], op: CollOp, dtype: i32, bytes: u64) -> (r: bool)
    ensures
        r == some_line_holds(lines@, op, dtype, bytes as int),
{
    let mut i = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
            forall|j: int|
                0 <= j < i ==> !line_holds(#[trigger] lines@[j], op, dtype, bytes as int),
        decreases lines@.len() - i,
    {
        let l = lines[i];
        if same_op(l.op, op) && l.dtype == dtype && covers(l.from, l.to, bytes) {
            assert(line_holds(lines@[i as int], op, dtype, bytes as int));
            return true;
        }
        i += 1;
    }
    false
}

impl FirstCalls {
    /// The calls of a library that needs none.
    pub fn none() -> (r: FirstCalls)
        ensures
            r.lines@.len() == 0,
    {
        FirstCalls { lines: Vec::new(), widths: Vec::new(), own: Vec::new() }
    }

    /// **A capture may name the call** of `count` elements in a group of `nranks` that made these
    /// first calls: the library needs none, or a line of its own table or of its plug-in's is for
    /// that collective on that type and holds the bytes that the library counts for it, of a type
    /// whose width is known and no more than 2^64 less one.
    pub closed spec fn may_name(&self, op: CollOp, dtype: i32, count: int, nranks: int) -> bool {
        ||| self.lines@.len() == 0
        ||| width_from(self.widths@, dtype, 0) matches Some(w) && {
            let bytes = said(count, w as int, nranks, op is AllGather);
            &&& each(w as int, nranks, op is AllGather) <= u64::MAX && bytes <= u64::MAX
            &&& some_line_holds(self.lines@, op, dtype, bytes) || some_line_holds(
                self.own@,
                op,
                dtype,
                bytes,
            )
        }
    }

    fn width(&self, dtype: i32) -> (r: Option<u64>)
        ensures
            r == width_from(self.widths@, dtype, 0),
    {
        let mut i = 0;
        while i < self.widths.len()
            invariant
                i <= self.widths@.len(),
                width_from(self.widths@, dtype, 0) == width_from(self.widths@, dtype, i as int),
            decreases self.widths@.len() - i,
        {
            if self.widths[i].0 == dtype {
                return Some(self.widths[i].1);
            }
            i += 1;
        }
        None
    }

    /// **Whether a capture may name the call**, exactly.
    pub fn cover(&self, op: CollOp, dtype: i32, count: usize, nranks: u32) -> (r: bool)
        ensures
            r == self.may_name(op, dtype, count as int, nranks as int),
    {
        if self.lines.is_empty() {
            return true;
        }
        let Some(width) = self.width(dtype) else {
            return false;
        };
        match bytes(count, width, nranks, gathers(op)) {
            Some(n) => any_line_holds(self.lines.as_slice(), op, dtype, n) || any_line_holds(
                self.own.as_slice(),
                op,
                dtype,
                n,
            ),
            None => false,
        }
    }

    /// **`made` has one call for each of the first `n` lines, in their order**, of the line's
    /// collective and type, and inside its bounds.
    pub closed spec fn opened_by(
        &self,
        made: Seq<(WarmKind, CallSize)>,
        n: int,
        nranks: int,
    ) -> bool {
        &&& made.len() == n <= self.lines@.len()
        &&& forall|i: int|
            0 <= i < n ==> {
                let (what, size) = #[trigger] made[i];
                let l = self.lines@[i];
                &&& what.op == l.op && what.dtype == l.dtype
                &&& width_from(self.widths@, l.dtype, 0) matches Some(w) && size.bytes == said(
                    size.count as int,
                    w as int,
                    nranks,
                    l.op is AllGather,
                ) && within(l.from, l.to, size.bytes as int)
            }
    }

    /// The plain call of each line in a group of `nranks`: the fewest whole elements that the line
    /// covers. `None` when a line covers no whole number of elements, when its type has no width,
    /// and when there is no rank.
    pub fn calls(&self, nranks: u32) -> (r: Option<WarmUp<WarmKind>>)
        ensures
            r matches Some(made) ==> made.nranks() == nranks && self.opened_by(
                made.calls(),
                self.lines@.len() as int,
                nranks as int,
            ),
    {
        let mut made: WarmUp<WarmKind> = WarmUp::new(nranks);
        let mut i = 0;
        while i < self.lines.len()
            invariant
                i <= self.lines@.len(),
                made.nranks() == nranks,
                self.opened_by(made.calls(), i as int, nranks as int),
            decreases self.lines@.len() - i,
        {
            let l = self.lines[i];
            let width = self.width(l.dtype)?;
            let ghost before = made.calls();
            let what = WarmKind { op: l.op, dtype: l.dtype };
            made = made.opens(what, l.from, l.to, width, gathers(l.op))?;
            proof {
                let now = made.calls();
                assert forall|j: int| 0 <= j < now.len() implies {
                    let (what, size) = #[trigger] now[j];
                    let l = self.lines@[j];
                    &&& what.op == l.op && what.dtype == l.dtype
                    &&& width_from(self.widths@, l.dtype, 0) matches Some(w) && size.bytes == said(
                        size.count as int,
                        w as int,
                        nranks as int,
                        l.op is AllGather,
                    ) && within(l.from, l.to, size.bytes as int)
                } by {
                    if j < before.len() {
                        assert(now[j] == before[j]);
                    }
                }
            }
            i += 1;
        }
        Some(made)
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn at(rank: u32) -> RankOf {
        RankOf { rank, nranks: 2 }
    }

    /// The least call of a line, and lines that no whole call fits.
    #[test]
    fn the_least_call_of_a_line_is_inside_it() {
        let size = |count, part, bytes| Some(CallSize { count, part, bytes });
        assert_eq!(least(0, Some(100), 2, 2, false), size(1, 0, 2));
        assert_eq!(least(101, None, 2, 2, false), size(51, 0, 102));
        assert_eq!(least(101, None, 2, 2, true), size(26, 52, 104));
        assert_eq!(least(104, Some(104), 2, 2, true), size(26, 52, 104));
        assert_eq!(least(101, Some(103), 2, 2, true), None);
        assert_eq!(least(0, None, 0, 2, false), None);
        assert_eq!(least(0, None, 2, 0, false), None);
        assert_eq!(least(u64::MAX, None, 2, 2, false), None);
        assert_eq!(
            (bytes(13, 2, 4, true), bytes(13, 2, 4, false)),
            (Some(104), Some(26))
        );
        assert_eq!(bytes(usize::MAX, 2, 1, false), None);
        assert!(covers(5, Some(6), 6) && covers(5, None, 5));
        assert!(!covers(5, Some(6), 7) && !covers(5, None, 4));
    }

    /// Every call is given once and in order, inside the memory; they are done only once the last
    /// was waited for.
    #[test]
    fn the_first_calls_are_done_when_all_were_waited_for() {
        let r = WarmUp::new(2)
            .opens('a', 0, None, 4, false)
            .and_then(|r| r.opens('b', 101, None, 2, true))
            .expect("both lines have one");
        assert_eq!(r.most(), 104);
        let mut w = r.walk(at(1));
        assert!(!w.waited() && !w.is_done());
        let a = w.next().expect("the first");
        assert_eq!((a.what, a.count, a.send_at), ('a', 1, 0));
        assert!(!w.waited(), "one is left");
        let b = w.next().expect("the second");
        assert_eq!((b.what, b.count, b.send_at), ('b', 26, 52));
        assert!(!w.is_done() && w.next().is_none());
        assert!(w.waited() && w.is_done());
        let mut out = r.walk(at(2));
        assert!(
            out.next().is_none() && !out.waited(),
            "a rank outside the group makes none"
        );
        assert!(r.opens('c', 3, Some(3), 2, false).is_none());
        assert!(WarmUp::<char>::new(2).walk(at(0)).waited());
    }
}
