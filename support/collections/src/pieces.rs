//! **Bytes that lie in several places, read as one sequence** ([`BytePieces`]): the pieces of a
//! list, one after another, and a tail behind them. Whoever holds such a value speaks of the bytes
//! as a whole and copies none; a part of them is read where it lies if it lies in one piece
//! ([`BytePieces::stretch`]). It fills a buffer too, by the threads of whoever runs that
//! ([`FillWhole`]).
#[cfg(verus_keep_ghost)]
use crate::parts::{part_end, parts_filled, parts_taken};
use crate::parts::{items_per_part, FillPart, FillWhole, PartRunner};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound},
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// `count` pieces, one after another.
// verus-lint: allow(bytes, no-new-open-spec): a weight's bytes as they are read, part of the meaning of a joined weight
pub open spec fn joined(count: nat, piece: spec_fn(int) -> Seq<u8>) -> Seq<u8>
    decreases count,
{
    if count == 0 {
        Seq::empty()
    } else {
        joined((count - 1) as nat, piece) + piece(count - 1)
    }
}

/// Equal pieces give equal bytes.
pub proof fn lemma_joined_same(count: nat, a: spec_fn(int) -> Seq<u8>, b: spec_fn(int) -> Seq<u8>)
    requires
        forall|p: int| 0 <= p < count ==> #[trigger] a(p) == b(p),
    ensures
        joined(count, a) == joined(count, b),
    decreases count,
{
    if count > 0 {
        lemma_joined_same((count - 1) as nat, a, b);
        assert(a(count - 1) == b(count - 1));
    }
}

/// One piece is itself.
pub proof fn lemma_joined_one(piece: spec_fn(int) -> Seq<u8>)
    ensures
        joined(1, piece) == piece(0),
{
    reveal_with_fuel(joined, 2);
    assert(joined(1, piece) =~= piece(0));
}

/// Bytes `lo` to `hi` of piece `p` in the whole: they stand after the pieces before `p`.
proof fn lemma_joined_range(count: nat, piece: spec_fn(int) -> Seq<u8>, p: int, lo: int, hi: int)
    requires
        0 <= p < count,
        0 <= lo <= hi <= piece(p).len(),
    ensures
        ({
            let at = joined(p as nat, piece).len();
            &&& at + hi <= joined(count, piece).len()
            &&& joined(count, piece).subrange(at + lo, at + hi) == piece(p).subrange(lo, hi)
        }),
    decreases count,
{
    let at = joined(p as nat, piece).len();
    if p < count - 1 {
        lemma_joined_range((count - 1) as nat, piece, p, lo, hi);
    }
    assert(joined(count, piece).subrange(at + lo, at + hi) =~= piece(p).subrange(lo, hi));
}

/// **Cell `k` of piece `p` stands in the whole after the pieces before `p`**, where piece `p` is
/// `n` cells of `w` bytes.
pub proof fn lemma_joined_cell(
    count: nat,
    piece: spec_fn(int) -> Seq<u8>,
    n: nat,
    w: nat,
    p: int,
    k: int,
)
    requires
        0 <= p < count,
        0 <= k < n,
        piece(p).len() == n * w,
    ensures
        ({
            let at = joined(p as nat, piece).len();
            joined(count, piece).subrange(at + w * k, at + w * k + w) == piece(p).subrange(
                w * k,
                w * k + w,
            )
        }),
{
    lemma_mul_nonnegative(w as int, k);
    lemma_mul_inequality(k + 1, n as int, w as int);
    lemma_mul_is_commutative(k + 1, w as int);
    lemma_mul_is_distributive_add(w as int, k, 1);
    lemma_mul_basics(w as int);
    lemma_joined_range(count, piece, p, w * k, w * k + w);
}

/// The bytes of each of `pieces`.
// verus-lint: allow(bytes, no-new-open-spec): a weight's bytes, a tensor at a time
pub open spec fn bytes_of(pieces: Seq<&[u8]>) -> spec_fn(int) -> Seq<u8> {
    |p: int| pieces[p]@
}

/// `ends` says where each of `pieces` ends when they stand one after another, and with `more` bytes
/// behind them they can be counted.
#[verifier::opaque]
pub open spec fn ends_right(pieces: Seq<&[u8]>, ends: Seq<usize>, more: nat) -> bool {
    &&& ends.len() == pieces.len() && joined(pieces.len(), bytes_of(pieces)).len() + more
        <= usize::MAX
    &&& forall|p: int|
        0 <= p < ends.len() ==> #[trigger] ends[p] == joined((p + 1) as nat, bytes_of(pieces)).len()
}

/// Where each of `pieces` ends. `None`: with `more` bytes behind them they are more than can be
/// counted.
pub fn ends_of(pieces: &[&[u8]], more: usize) -> (r: Option<Vec<usize>>)
    ensures
        r matches Some(ends) ==> ends_right(pieces@, ends@, more as nat),
{
    let mut ends: Vec<usize> = Vec::with_capacity(pieces.len());
    let mut at: usize = 0;
    let mut p: usize = 0;
    while p < pieces.len()
        invariant
            p <= pieces@.len(),
            ends@.len() == p,
            at == joined(p as nat, bytes_of(pieces@)).len(),
            forall|q: int|
                0 <= q < p ==> #[trigger] ends@[q] == joined(
                    (q + 1) as nat,
                    bytes_of(pieces@),
                ).len(),
        decreases pieces@.len() - p,
    {
        at = at.checked_add(pieces[p].len())?;
        proof {
            assert(bytes_of(pieces@)(p as int) == pieces@[p as int]@);
        }
        ends.push(at);
        p += 1;
    }
    at.checked_add(more)?;
    proof {
        reveal(ends_right);
    }
    Some(ends)
}

/// **Bytes that lie in several places**, borrowed: of the pieces of `list` and then `tail`, one
/// after another, `len` from `from` on.
pub struct BytePieces<'a> {
    list: &'a [&'a [u8]],
    /// Where each piece ends in the whole.
    ends: &'a [usize],
    tail: &'a [u8],
    from: usize,
    len: usize,
}

impl Clone for BytePieces<'_> {
    fn clone(&self) -> (r: Self)
        ensures
            r == *self,
    {
        *self
    }
}

impl Copy for BytePieces<'_> {

}

impl View for BytePieces<'_> {
    type V = Seq<u8>;

    // verus-lint: allow(bytes): host bytes, wherever they lie
    closed spec fn view(&self) -> Seq<u8> {
        self.whole().subrange(self.from as int, self.from + self.len)
    }
}

impl<'a> BytePieces<'a> {
    // verus-lint: allow(bytes): host bytes, wherever they lie
    spec fn whole(self) -> Seq<u8> {
        joined(self.list@.len(), bytes_of(self.list@)) + self.tail@
    }

    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        ends_right(self.list@, self.ends@, self.tail@.len()) && self.from + self.len
            <= self.whole().len()
    }

    /// The bytes of one place.
    pub fn one(bytes: &'a [u8]) -> (r: Self)
        ensures
            r@ == bytes@,
    {
        let (list, ends): (&'a [&'a [u8]], &'a [usize]) = (&[], &[]);
        proof {
            reveal(ends_right);
            assert(list@.len() == 0 && ends@.len() == 0);
            assert(joined(0, bytes_of(list@)) + bytes@ =~= bytes@);
            assert(bytes@.subrange(0, bytes@.len() as int) =~= bytes@);
        }
        BytePieces { list, ends, tail: bytes, from: 0, len: bytes.len() }
    }

    /// The pieces of `list`, which end at `ends`, and then `tail`.
    pub fn of_list(list: &'a [&'a [u8]], ends: &'a [usize], tail: &'a [u8]) -> (r: Self)
        requires
            ends_right(list@, ends@, tail@.len()),
        ensures
            r@ == joined(list@.len(), bytes_of(list@)) + tail@,
    {
        proof {
            reveal(ends_right);
        }
        let all = if ends.is_empty() {
            0
        } else {
            ends[ends.len() - 1]
        };
        let r = BytePieces { list, ends, tail, from: 0, len: all + tail.len() };
        assert(r@ =~= joined(list@.len(), bytes_of(list@)) + tail@);
        r
    }

    /// How many bytes they are.
    #[allow(clippy::len_without_is_empty, reason = "nobody asks")]
    pub fn len(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        proof {
            use_type_invariant(self);
        }
        self.len
    }

    /// Their `len` bytes from `off`. `None`: they are not all there.
    pub fn part(&self, off: usize, len: usize) -> (r: Option<Self>)
        ensures
            r is Some <==> off + len <= self@.len(),
            r matches Some(p) ==> p@ == self@.subrange(off as int, off + len),
    {
        proof {
            use_type_invariant(self);
            reveal(ends_right);
        }
        if off > self.len || len > self.len - off {
            return None;
        }
        let r = BytePieces { from: self.from + off, len, ..*self };
        assert(r@ =~= self@.subrange(off as int, off + len));
        Some(r)
    }

    /// The piece that byte `x` of the whole lies in, and where it begins; behind all pieces, the
    /// tail.
    fn piece_at(&self, x: usize) -> (r: (usize, usize))
        requires
            x < self.whole().len(),
            self.inv(),
        ensures
            r.0 <= self.list@.len() && r.1 <= x && r.1 == joined(
                r.0 as nat,
                bytes_of(self.list@),
            ).len(),
            r.0 < self.list@.len() ==> x < r.1 + self.list@[r.0 as int]@.len(),
    {
        proof {
            reveal(ends_right);
        }
        let (mut p, mut hi) = (0, self.ends.len());
        while p < hi
            invariant
                p <= hi <= self.ends@.len(),
                p > 0 ==> self.ends@[p - 1] <= x,
                hi < self.ends@.len() ==> x < self.ends@[hi as int],
            decreases hi - p,
        {
            let mid = p + (hi - p) / 2;
            if self.ends[mid] <= x {
                p = mid + 1;
            } else {
                hi = mid;
            }
        }
        let start = if p == 0 {
            0
        } else {
            self.ends[p - 1]
        };
        proof {
            if p < self.list@.len() {
                assert(self.ends@[p as int] == joined((p + 1) as nat, bytes_of(self.list@)).len());
                assert(bytes_of(self.list@)(p as int) == self.list@[p as int]@);
            }
        }
        (p, start)
    }

    /// Bytes `lo` to `hi` of piece `p`, or of the tail, are those from `x` on when `lo` stands
    /// there.
    proof fn lemma_here(self, p: int, piece: Seq<u8>, x: int, lo: int, hi: int)
        requires
            self.inv(),
            0 <= p <= self.list@.len(),
            piece == if p < self.list@.len() {
                self.list@[p]@
            } else {
                self.tail@
            },
            0 <= x && 0 <= lo <= hi <= piece.len() && x + (hi - lo) <= self.len,
            self.from + x == joined(p as nat, bytes_of(self.list@)).len() + lo,
        ensures
            piece.subrange(lo, hi) == self@.subrange(x, x + (hi - lo)),
    {
        let (n, f, w) = (self.list@.len(), bytes_of(self.list@), self.whole());
        let start = joined(p as nat, f).len() as int;
        if p < n {
            assert(f(p) == piece);
            lemma_joined_range(n, f, p, lo, hi);
            assert(w.subrange(start + lo, start + hi) =~= joined(n, f).subrange(
                start + lo,
                start + hi,
            ));
        } else {
            assert(w.subrange(start + lo, start + hi) =~= self.tail@.subrange(lo, hi));
        }
        assert(self@.subrange(x, x + (hi - lo)) =~= w.subrange(start + lo, start + hi));
    }

    /// The bytes from `x` on that lie in one place: at least one.
    fn here(&self, x: usize) -> (b: &'a [u8])
        requires
            x < self@.len(),
        ensures
            1 <= b@.len() <= self@.len() - x,
            b@ == self@.subrange(x as int, x + b@.len()),
    {
        proof {
            use_type_invariant(self);
            reveal(ends_right);
        }
        let at = self.from + x;
        let (p, start) = self.piece_at(at);
        let piece: &'a [u8] = if p < self.list.len() {
            self.list[p]
        } else {
            self.tail
        };
        let lo = at - start;
        let left = self.len - x;
        let hi = if piece.len() - lo <= left {
            piece.len()
        } else {
            lo + left
        };
        proof {
            self.lemma_here(p as int, piece@, x as int, lo as int, hi as int);
        }
        slice_subrange(piece, lo, hi)
    }

    /// All of them where they lie, if that is one place.
    pub fn stretch(&self) -> (r: Option<&'a [u8]>)
        ensures
            r matches Some(b) ==> b@ == self@,
    {
        let n = self.len();
        if n == 0 {
            let none: &'a [u8] = &[];
            assert(none@ =~= self@);
            return Some(none);
        }
        let b = self.here(0);
        if b.len() < n {
            return None;
        }
        assert(self@.subrange(0, n as int) =~= self@);
        Some(b)
    }

    /// Copies all of them over `out`, which has their length.
    pub fn copy_to(&self, out: &mut [u8])
        requires
            old(out)@.len() == self@.len(),
        ensures
            final(out)@ == self@,
    {
        let n = self.len();
        let mut x: usize = 0;
        while x < n
            invariant
                x <= n == self@.len() == out@.len(),
                out@.subrange(0, x as int) == self@.subrange(0, x as int),
            decreases n - x,
        {
            let b = self.here(x);
            let ghost was = out@;
            put(out, x, b);
            proof {
                let y = x + b@.len();
                assert forall|j: int| 0 <= j < y implies out@[j] == self@[j] by {
                    if j < x {
                        assert(was.subrange(0, x as int)[j] == self@.subrange(0, x as int)[j]);
                    } else {
                        assert(self@.subrange(x as int, y)[j - x] == self@[j]);
                    }
                }
                assert(out@.subrange(0, y) =~= self@.subrange(0, y));
            }
            x += b.len();
        }
        assert(out@.subrange(0, n as int) =~= out@ && self@.subrange(0, n as int) =~= self@);
    }

    /// Puts a copy of all of them behind what `out` holds.
    pub fn append_to(&self, out: &mut Vec<u8>)
        ensures
            final(out)@ == old(out)@ + self@,
    {
        let n = self.len();
        let ghost before = out@;
        let mut x: usize = 0;
        assert(before + self@.subrange(0, 0) =~= before);
        while x < n
            invariant
                x <= n == self@.len(),
                out@ == before + self@.subrange(0, x as int),
            decreases n - x,
        {
            let b = self.here(x);
            let ghost was = out@;
            out.extend_from_slice(b);
            proof {
                let y = x + b@.len();
                assert forall|j: int| was.len() <= j < out@.len() implies out@[j] == b@[j
                    - was.len()] by {
                    assert(cloned::<u8>(b@[j - was.len()], out@[j]));
                }
                assert(out@ =~= was + b@);
                assert(self@.subrange(0, x as int) + self@.subrange(x as int, y) =~= self@.subrange(
                    0,
                    y,
                ));
                assert(out@ =~= before + self@.subrange(0, y));
            }
            x += b.len();
        }
        assert(self@.subrange(0, n as int) =~= self@);
    }

    /// A copy of all of them, in one place.
    pub fn to_vec(&self) -> (v: Vec<u8>)
        ensures
            v@ == self@,
    {
        let mut v: Vec<u8> = Vec::with_capacity(self.len());
        self.append_to(&mut v);
        assert(v@ =~= self@);
        v
    }

    /// All of them in one place: where they lie, if that is one, or else copied to `room`, which
    /// holds nothing else then.
    pub fn in_one<'b>(&self, room: &'b mut Vec<u8>) -> (r: &'b [u8]) where 'a: 'b
        ensures
            r@ == self@,
    {
        if let Some(b) = self.stretch() {
            return b;
        }
        *room = self.to_vec();
        room.as_slice()
    }
}

/// `more` at place `at` of `out`, which keeps its other bytes.
fn put(out: &mut [u8], at: usize, more: &[u8])
    requires
        at + more@.len() <= old(out)@.len(),
    ensures
        final(out)@.len() == old(out)@.len(),
        forall|j: int|
            0 <= j < old(out)@.len() ==> #[trigger] final(out)@[j] == if at <= j < at
                + more@.len() {
                more@[j - at]
            } else {
                old(out)@[j]
            },
{
    let (_, behind) = out.split_at_mut(at);
    let (here, _) = behind.split_at_mut(more.len());
    here.copy_from_slice(more);
}

/// The least that a thread copies: to start one costs more than to copy less.
const LEAST: usize = 1 << 20;

/// `of`, cut into parts of `each` bytes.
struct Cut<'a> {
    of: BytePieces<'a>,
    each: usize,
}

impl FillPart for Cut<'_> {
    closed spec fn takes(&self, part: int, len: int) -> bool {
        0 <= part && 0 <= part * self.each && 0 <= len && part * self.each + len <= self.of@.len()
    }

    // verus-lint: allow(bytes): host bytes, some of them
    closed spec fn filled(&self, part: int, bytes: Seq<u8>) -> bool {
        bytes == self.of@.subrange(part * self.each, part * self.each + bytes.len())
    }

    fn fill(&self, part: usize, out: &mut [u8]) {
        let n = self.of.len();
        assert(part * self.each + out@.len() <= n);
        let cut = self.of.part(part * self.each, out.len());
        assert(cut is Some);
        if let Some(cut) = cut {
            cut.copy_to(out);
        }
    }
}

/// A buffer of their length gets all of them.
impl FillWhole for BytePieces<'_> {
    open spec fn takes(&self, len: int) -> bool {
        len == self@.len()
    }

    // verus-lint: allow(bytes): a host buffer
    open spec fn made(&self, bytes: Seq<u8>) -> bool {
        bytes == self@
    }

    fn make<S: PartRunner>(&self, out: &mut [u8]) {
        let len = out.len();
        if len <= LEAST {
            self.copy_to(out);
            return;
        }
        let one = items_per_part::<S>(len as u64) as usize;
        let each = if one < LEAST {
            LEAST
        } else {
            one
        };
        let w = Cut { of: *self, each };
        proof {
            reveal(parts_taken);
            assert forall|p: int| 0 <= p && p * each < len implies #[trigger] w.takes(
                p,
                part_end(p, each as int, len as int) - p * each,
            ) by {
                lemma_mul_nonnegative(p, each as int);
                lemma_mul_is_distributive_add_other_way(each as int, p, 1);
            }
        }
        S::fill_parts(&w, each, out);
        proof {
            reveal(parts_filled);
            assert forall|y: int| 0 <= y < len implies #[trigger] out@[y] == self@[y] by {
                let (p, q) = (y / (each as int), y % (each as int));
                lemma_fundamental_div_mod(y, each as int);
                lemma_mod_bound(y, each as int);
                lemma_div_pos_is_pos(y, each as int);
                lemma_mul_is_commutative(each as int, p);
                lemma_mul_is_distributive_add_other_way(each as int, p, 1);
                let part = out@.subrange(p * each, part_end(p, each as int, len as int));
                assert(w.filled(p, part));
                assert(part[q] == out@[y]);
            }
            assert(out@ =~= self@);
        }
    }
}

} // verus!
#[cfg(test)]
mod tests;
