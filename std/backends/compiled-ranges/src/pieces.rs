//! The bytes that belong to an array, as a sorted list of pieces that share no byte. A byte outside
//! every piece belongs to no array. As a map ([`Pieces::view`]): from an address to its array.
use super::answers::{Inside, Owned, LaidId, PieceOver};
use vstd::prelude::*;

verus! {

/// The bytes from `from` up to `to`, which belong to `of` and lie inside it. At least one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    pub(super) from: u64,
    pub(super) to: u64,
    pub(super) of: Owned,
}

impl Piece {
    /// It has a byte and lies inside its array, whose end is a number.
    pub(super) open spec fn right(self) -> bool {
        self.from < self.to && self.of.at <= self.from && self.to <= self.of.at + self.of.len
            && self.of.at + self.of.len <= u64::MAX
    }
}

/// Whose the bytes of a range are.
#[derive(Clone, Copy, Debug)]
pub(super) enum Owner {
    /// Of no array.
    Nobody,
    /// Some of an array, some of none.
    Partly,
    /// Each of an array, and not all of one.
    Several,
    /// All of this array.
    One(Owned),
}

/// The map in which just the bytes from `from` up to `to` belong to an array, to `of`.
// verus-lint: allow(no-new-open-spec): the statement of RangeMap::lay is over it, and a caller reads which bytes it has
pub open spec fn span(from: int, to: int, of: Owned) -> IMap<int, Owned> {
    IMap::new(|a: int| from <= a < to, |a: int| of)
}

/// Whether a byte belongs to the array `id`.
#[verifier::opaque]
pub open spec fn lives(m: IMap<int, Owned>, id: LaidId) -> bool {
    exists|a: int| #[trigger] m.contains_key(a) && m[a].id == id
}

/// A byte of an array that has one.
pub(super) proof fn lemma_byte_of(m: IMap<int, Owned>, id: LaidId) -> (a: int)
    requires
        lives(m, id),
    ensures
        m.contains_key(a),
        m[a].id == id,
{
    reveal(lives);
    choose|a: int| #[trigger] m.contains_key(a) && m[a].id == id
}

/// The array of a byte has one.
pub(super) proof fn lemma_lives_at(m: IMap<int, Owned>, a: int)
    requires
        m.contains_key(a),
    ensures
        lives(m, m[a].id),
{
    reveal(lives);
}

/// What piece `i` has between `from` and `to` is a part.
proof fn lemma_part(l: Seq<Piece>, i: int, from: int, to: int, part: PieceOver)
    requires
        sorted(l),
        0 <= i < l.len(),
        from <= part.at < part.at + part.len <= to,
        l[i].from <= part.at && part.at + part.len <= l[i].to,
        part.over.id == l[i].of.id,
        l[i].of.at + part.over.offset == part.at,
    ensures
        part_of(owners(l), from, to, part),
{
    reveal(part_of);
    assert forall|a: int| part.at <= a < part.at + part.len implies #[trigger] owners(
        l,
    ).contains_key(a) && owners(l)[a] == l[i].of by {
        assert(covers(l, i, a));
        lemma_owner(l, i, a);
    }
}

/// A part that has a byte still has it when another part comes behind.
proof fn lemma_in_more(parts: Seq<PieceOver>, a: int, more: PieceOver)
    requires
        in_parts(parts, a),
    ensures
        in_parts(parts.push(more), a),
{
    reveal(in_parts);
    let q = choose|q: int| #[trigger] in_part(parts, q, a);
    assert(in_part(parts.push(more), q, a));
}

spec fn covers(l: Seq<Piece>, i: int, a: int) -> bool {
    0 <= i < l.len() && l[i].from <= a < l[i].to
}

/// Piece `p` ends before `q` begins, and pieces of one array say the same of it.
spec fn apart(p: Piece, q: Piece) -> bool {
    p.to <= q.from && (p.of.id == q.of.id ==> p.of == q.of)
}

/// A proof names the two pieces that it needs: `assert(apart(l[i], l[j]))`.
spec fn sorted(l: Seq<Piece>) -> bool {
    &&& forall|i: int| 0 <= i < l.len() ==> (#[trigger] l[i]).right()
    &&& forall|i: int, j: int| 0 <= i < j < l.len() ==> #[trigger] apart(l[i], l[j])
}

/// Two pieces of one array say the same of it, in either order.
proof fn lemma_one_array(l: Seq<Piece>, i: int, j: int)
    requires
        sorted(l),
        0 <= i < l.len(),
        0 <= j < l.len(),
        l[i].of.id == l[j].of.id,
    ensures
        l[i].of == l[j].of,
{
    if i < j {
        assert(apart(l[i], l[j]));
    } else if j < i {
        assert(apart(l[j], l[i]));
    }
}

/// The last piece that has the byte `a`. Of a sorted list, the only one.
spec fn piece_of(l: Seq<Piece>, a: int) -> Option<int>
    decreases l.len(),
{
    if l.len() == 0 {
        None
    } else if covers(l, l.len() - 1, a) {
        Some(l.len() - 1)
    } else {
        piece_of(l.drop_last(), a)
    }
}

spec fn owners(l: Seq<Piece>) -> IMap<int, Owned> {
    IMap::new(|a: int| piece_of(l, a) is Some, |a: int| l[piece_of(l, a)->0].of)
}

proof fn lemma_piece_of(l: Seq<Piece>, a: int)
    ensures
        piece_of(l, a) matches Some(i) ==> covers(l, i, a),
        piece_of(l, a) is None ==> forall|i: int| !#[trigger] covers(l, i, a),
    decreases l.len(),
{
    if l.len() > 0 && !covers(l, l.len() - 1, a) {
        let front = l.drop_last();
        lemma_piece_of(front, a);
        assert forall|i: int| #[trigger] covers(l, i, a) implies covers(front, i, a) by {
            assert(i != l.len() - 1);
            assert(front[i] == l[i]);
        }
        if let Some(i) = piece_of(front, a) {
            assert(front[i] == l[i]);
        }
    }
}

/// The byte `a` of piece `i` belongs to that piece's array.
proof fn lemma_owner(l: Seq<Piece>, i: int, a: int)
    requires
        sorted(l),
        covers(l, i, a),
    ensures
        owners(l).contains_key(a),
        owners(l)[a] == l[i].of,
{
    lemma_piece_of(l, a);
    let j = piece_of(l, a)->0;
    assert(covers(l, j, a));
    if i < j {
        assert(apart(l[i], l[j]));
    } else if j < i {
        assert(apart(l[j], l[i]));
    }
}

/// The piece of a byte that belongs to an array.
proof fn lemma_piece(l: Seq<Piece>, a: int) -> (i: int)
    requires
        sorted(l),
        owners(l).contains_key(a),
    ensures
        covers(l, i, a),
        owners(l)[a] == l[i].of,
{
    lemma_piece_of(l, a);
    let i = piece_of(l, a)->0;
    lemma_owner(l, i, a);
    i
}

/// An array has a byte exactly when it has a piece.
proof fn lemma_lives(l: Seq<Piece>, id: LaidId)
    requires
        sorted(l),
    ensures
        lives(owners(l), id) <==> exists|i: int| 0 <= i < l.len() && (#[trigger] l[i]).of.id == id,
{
    reveal(lives);
    let m = owners(l);
    if lives(m, id) {
        let a = choose|a: int| #[trigger] m.contains_key(a) && m[a].id == id;
        let i = lemma_piece(l, a);
        assert(l[i].of.id == id);
    }
    if exists|i: int| 0 <= i < l.len() && (#[trigger] l[i]).of.id == id {
        let i = choose|i: int| 0 <= i < l.len() && (#[trigger] l[i]).of.id == id;
        assert(l[i].right());
        lemma_owner(l, i, l[i].from as int);
        assert(m.contains_key(l[i].from as int));
    }
}

/// A byte between two neighbours belongs to no array, and so one before the first or after the
/// last.
proof fn lemma_gap(l: Seq<Piece>, i: int, a: int)
    requires
        sorted(l),
        0 <= i <= l.len(),
        i > 0 ==> l[i - 1].to <= a,
        i < l.len() ==> a < l[i].from,
    ensures
        !owners(l).contains_key(a),
{
    if owners(l).contains_key(a) {
        let j = lemma_piece(l, a);
        if j < i - 1 {
            assert(apart(l[j], l[i - 1]));
            assert(l[i - 1].right());
        } else if j > i {
            assert(apart(l[i], l[j]));
            assert(l[i].right());
        }
    }
}

/// Two maps that say the same of each byte.
proof fn lemma_same(m: IMap<int, Owned>, n: IMap<int, Owned>)
    requires
        forall|a: int|
            #![trigger m.contains_key(a)]
            #![trigger n.contains_key(a)]
            m.contains_key(a) == n.contains_key(a) && (m.contains_key(a) ==> m[a] == n[a]),
    ensures
        m == n,
{
    assert(m =~= n);
}

/// A new piece on bytes that belong to no array.
proof fn lemma_insert(l: Seq<Piece>, k: int, p: Piece)
    requires
        0 <= k <= l.len(),
        sorted(l),
        sorted(l.insert(k, p)),
    ensures
        owners(l.insert(k, p)) == owners(l).union_prefer_right(
            span(p.from as int, p.to as int, p.of),
        ),
{
    let n = l.insert(k, p);
    let m = owners(l).union_prefer_right(span(p.from as int, p.to as int, p.of));
    assert(n[k] == p);
    assert forall|a: int|
        #![trigger owners(n).contains_key(a)]
        #![trigger m.contains_key(a)]
        owners(n).contains_key(a) == m.contains_key(a) && (owners(n).contains_key(a) ==> owners(
            n,
        )[a] == m[a]) by {
        if p.from <= a < p.to {
            assert(covers(n, k, a));
            lemma_owner(n, k, a);
        } else {
            if owners(n).contains_key(a) {
                let i = lemma_piece(n, a);
                let j = if i < k {
                    i
                } else {
                    i - 1
                };
                assert(l[j] == n[i]);
                assert(covers(l, j, a));
                lemma_owner(l, j, a);
            }
            if owners(l).contains_key(a) {
                let j = lemma_piece(l, a);
                let i = if j < k {
                    j
                } else {
                    j + 1
                };
                assert(l[j] == n[i]);
                assert(covers(n, i, a));
                lemma_owner(n, i, a);
            }
        }
    }
    lemma_same(owners(n), m);
}

/// One piece less.
proof fn lemma_remove(l: Seq<Piece>, k: int)
    requires
        0 <= k < l.len(),
        sorted(l),
    ensures
        sorted(l.remove(k)),
        forall|a: int| #[trigger]
            owners(l.remove(k)).contains_key(a) <==> owners(l).contains_key(a) && !(l[k].from <= a
                < l[k].to),
        forall|a: int| #[trigger]
            owners(l.remove(k)).contains_key(a) ==> owners(l.remove(k))[a] == owners(l)[a],
{
    let n = l.remove(k);
    assert forall|i: int| 0 <= i < n.len() implies #[trigger] n[i] == l[if i < k {
        i
    } else {
        i + 1
    }] by {}
    assert forall|i: int, j: int| 0 <= i < j < n.len() implies #[trigger] apart(n[i], n[j]) by {
        let si = if i < k {
            i
        } else {
            i + 1
        };
        let sj = if j < k {
            j
        } else {
            j + 1
        };
        assert(apart(l[si], l[sj]));
    }
    assert(sorted(n));
    assert forall|a: int| #[trigger]
        owners(n).contains_key(a) <==> owners(l).contains_key(a) && !(l[k].from <= a < l[k].to) by {
        if owners(n).contains_key(a) {
            let i = lemma_piece(n, a);
            let j = if i < k {
                i
            } else {
                i + 1
            };
            assert(covers(l, j, a));
            lemma_owner(l, j, a);
            if j < k {
                assert(apart(l[j], l[k]));
            } else {
                assert(apart(l[k], l[j]));
            }
        }
        if owners(l).contains_key(a) && !(l[k].from <= a < l[k].to) {
            let j = lemma_piece(l, a);
            let i = if j < k {
                j
            } else {
                j - 1
            };
            assert(n[i] == l[j]);
            assert(covers(n, i, a));
            lemma_owner(n, i, a);
        }
    }
    assert forall|a: int| #[trigger] owners(n).contains_key(a) implies owners(n)[a] == owners(
        l,
    )[a] by {
        let i = lemma_piece(n, a);
        let j = if i < k {
            i
        } else {
            i + 1
        };
        assert(covers(l, j, a));
        lemma_owner(l, j, a);
    }
}

/// An array of another number has a byte still when a piece is gone.
proof fn lemma_remove_lives(l: Seq<Piece>, k: int)
    requires
        0 <= k < l.len(),
        sorted(l),
    ensures
        forall|id: LaidId|
            id != l[k].of.id ==> #[trigger] lives(owners(l.remove(k)), id) == lives(owners(l), id),
{
    let n = l.remove(k);
    lemma_remove(l, k);
    assert forall|id: LaidId| id != l[k].of.id implies #[trigger] lives(owners(n), id) == lives(
        owners(l),
        id,
    ) by {
        lemma_lives(l, id);
        lemma_lives(n, id);
        if lives(owners(l), id) {
            let j = choose|j: int| 0 <= j < l.len() && (#[trigger] l[j]).of.id == id;
            assert(n[if j < k {
                j
            } else {
                j - 1
            }] == l[j]);
        }
    }
}

/// A piece of a new array in the place of one with just its bytes: the others stay as they were,
/// and an array of another number keeps its bytes but for these.
proof fn lemma_in_place(l: Seq<Piece>, k: int, p: Piece)
    requires
        0 <= k < l.len(),
        sorted(l),
        p.right(),
        p.from == l[k].from && p.to == l[k].to,
        !lives(owners(l), p.of.id),
    ensures
        sorted(l.update(k, p)),
        owners(l.update(k, p)) == owners(l).union_prefer_right(
            span(p.from as int, p.to as int, p.of),
        ),
        forall|id: LaidId|
            id != l[k].of.id && id != p.of.id ==> #[trigger] lives(owners(l.update(k, p)), id)
                == lives(owners(l), id),
{
    let (n, less) = (l.update(k, p), l.remove(k));
    lemma_lives(l, p.of.id);
    assert forall|i: int, j: int| 0 <= i < j < n.len() implies #[trigger] apart(n[i], n[j]) by {
        assert(apart(l[i], l[j]));
        assert(l[i].of.id != p.of.id && l[j].of.id != p.of.id);
    }
    lemma_remove(l, k);
    assert(less.insert(k, p) =~= n);
    lemma_insert(less, k, p);
    assert(owners(n) =~= owners(l).union_prefer_right(span(p.from as int, p.to as int, p.of)));
    assert forall|id: LaidId| id != l[k].of.id && id != p.of.id implies #[trigger] lives(
        owners(n),
        id,
    ) == lives(owners(l), id) by {
        lemma_lives(l, id);
        lemma_lives(n, id);
        if lives(owners(l), id) {
            let j = choose|j: int| 0 <= j < l.len() && (#[trigger] l[j]).of.id == id;
            assert(n[j] == l[j]);
        }
        if lives(owners(n), id) {
            let j = choose|j: int| 0 <= j < n.len() && (#[trigger] n[j]).of.id == id;
            assert(n[j] == l[j]);
        }
    }
}

/// Where piece `i` comes from, when piece `k` was cut in two.
spec fn before_cut(k: int, i: int) -> int {
    if i <= k {
        i
    } else {
        i - 1
    }
}

/// `l` with piece `k` cut in two at `at`.
spec fn cut(l: Seq<Piece>, k: int, at: u64) -> Seq<Piece> {
    l.update(k, Piece { from: l[k].from, to: at, of: l[k].of }).insert(
        k + 1,
        Piece { from: at, to: l[k].to, of: l[k].of },
    )
}

/// Each piece after a cut lies in the one that it comes from.
proof fn lemma_cut_piece(l: Seq<Piece>, k: int, at: u64, i: int)
    requires
        0 <= k < l.len(),
        sorted(l),
        l[k].from < at < l[k].to,
        0 <= i <= l.len(),
    ensures
        cut(l, k, at).len() == l.len() + 1,
        cut(l, k, at)[i].right(),
        cut(l, k, at)[i].of == l[before_cut(k, i)].of,
        i == k ==> cut(l, k, at)[i].from == l[k].from && cut(l, k, at)[i].to == at,
        i == k + 1 ==> cut(l, k, at)[i].from == at && cut(l, k, at)[i].to == l[k].to,
        i != k && i != k + 1 ==> cut(l, k, at)[i] == l[before_cut(k, i)],
{
    assert(l[before_cut(k, i)].right());
}

/// They are in order.
proof fn lemma_cut_sorted(l: Seq<Piece>, k: int, at: u64)
    requires
        0 <= k < l.len(),
        sorted(l),
        l[k].from < at < l[k].to,
    ensures
        sorted(cut(l, k, at)),
{
    let n = cut(l, k, at);
    assert(n.len() == l.len() + 1);
    assert forall|i: int| 0 <= i < n.len() implies (#[trigger] n[i]).right() by {
        lemma_cut_piece(l, k, at, i);
    }
    assert forall|i: int, j: int| 0 <= i < j < n.len() implies #[trigger] apart(n[i], n[j]) by {
        lemma_cut_piece(l, k, at, i);
        lemma_cut_piece(l, k, at, j);
        if before_cut(k, i) < before_cut(k, j) {
            assert(apart(l[before_cut(k, i)], l[before_cut(k, j)]));
        }
    }
}

/// A piece cut in two: no byte changes its array.
proof fn lemma_cut(l: Seq<Piece>, k: int, at: u64)
    requires
        0 <= k < l.len(),
        sorted(l),
        l[k].from < at < l[k].to,
    ensures
        sorted(cut(l, k, at)),
        owners(cut(l, k, at)) == owners(l),
{
    let n = cut(l, k, at);
    lemma_cut_sorted(l, k, at);
    assert(n.len() == l.len() + 1);
    assert forall|a: int|
        #![trigger owners(n).contains_key(a)]
        #![trigger owners(l).contains_key(a)]
        owners(n).contains_key(a) == owners(l).contains_key(a) && (owners(n).contains_key(a)
            ==> owners(n)[a] == owners(l)[a]) by {
        if owners(n).contains_key(a) {
            let i = lemma_piece(n, a);
            lemma_cut_piece(l, k, at, i);
            assert(covers(l, before_cut(k, i), a));
            lemma_owner(l, before_cut(k, i), a);
        }
        if owners(l).contains_key(a) {
            let j = lemma_piece(l, a);
            let i = if j < k || (j == k && a < at) {
                j
            } else {
                j + 1
            };
            lemma_cut_piece(l, k, at, i);
            assert(covers(n, i, a));
            lemma_owner(n, i, a);
        }
    }
    lemma_same(owners(n), owners(l));
}

/// The pieces, by their addresses.
#[derive(Clone, Debug)]
pub(super) struct Pieces {
    list: Vec<Piece>,
}

impl Pieces {
    /// Each address that belongs to an array, with that array.
    pub(super) closed spec fn view(&self) -> IMap<int, Owned> {
        owners(self.list@)
    }

    pub(super) closed spec fn wf(&self) -> bool {
        sorted(self.list@)
    }

    /// A byte belongs to an array that was laid over it, and no array has the greatest number for
    /// an address.
    pub(super) proof fn lemma_in(&self, a: int)
        requires
            self.wf(),
            self@.contains_key(a),
        ensures
            0 <= self@[a].at <= a < self@[a].at + self@[a].len <= u64::MAX,
    {
        let i = lemma_piece(self.list@, a);
        assert(self.list@[i].right());
    }

    pub(super) fn new() -> (r: Self)
        ensures
            r.wf(),
            r@ == IMap::<int, Owned>::empty(),
    {
        let r = Pieces { list: Vec::new() };
        proof {
            assert forall|a: int| !owners(r.list@).contains_key(a) by {
                if owners(r.list@).contains_key(a) {
                    let i = lemma_piece(r.list@, a);
                }
            }
            assert(owners(r.list@) =~= IMap::<int, Owned>::empty());
        }
        r
    }

    /// The first piece that ends after `at`; the number of pieces when none does.
    fn first_past(&self, at: u64) -> (r: usize)
        requires
            sorted(self.list@),
        ensures
            r <= self.list@.len(),
            forall|i: int| 0 <= i < r ==> (#[trigger] self.list@[i]).to <= at,
            forall|i: int| r <= i < self.list@.len() ==> (#[trigger] self.list@[i]).to > at,
    {
        let mut low = 0;
        let mut high = self.list.len();
        while low < high
            invariant
                sorted(self.list@),
                low <= high <= self.list@.len(),
                forall|i: int| 0 <= i < low ==> (#[trigger] self.list@[i]).to <= at,
                forall|i: int| high <= i < self.list@.len() ==> (#[trigger] self.list@[i]).to > at,
            decreases high - low,
        {
            let middle = low + (high - low) / 2;
            proof {
                let m = middle as int;
                assert forall|i: int| 0 <= i < m implies (#[trigger] self.list@[i]).to
                    <= self.list@[m].to by {
                    assert(apart(self.list@[i], self.list@[m]));
                    assert(self.list@[m].right());
                }
                assert forall|i: int| m < i < self.list@.len() implies (#[trigger] self.list@[i]).to
                    > self.list@[m].to by {
                    assert(apart(self.list@[m], self.list@[i]));
                    assert(self.list@[i].right());
                }
            }
            if self.list[middle].to <= at {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        low
    }

    /// How many pieces there are.
    pub(super) closed spec fn many(&self) -> nat {
        self.list@.len()
    }

    /// How many pieces there are.
    pub(super) fn count(&self) -> (r: usize)
        ensures
            r == self.many(),
    {
        self.list.len()
    }

    /// Piece `p` has all bytes from `from` up to `to`, one at least.
    pub(super) closed spec fn holds(&self, p: int, from: int, to: int) -> bool {
        0 <= p < self.list@.len() && self.list@[p].from <= from < to <= self.list@[p].to
    }

    /// Ranges in two pieces share no byte.
    pub(super) proof fn lemma_apart(&self, p: int, a: int, b: int, q: int, c: int, d: int)
        requires
            self.wf(),
            p != q,
            self.holds(p, a, b),
            self.holds(q, c, d),
        ensures
            b <= c || d <= a,
    {
        let l = self.list@;
        if p < q {
            assert(apart(l[p], l[q]));
        } else {
            assert(apart(l[q], l[p]));
        }
    }

    /// The array of piece `p`, if the piece has all bytes from `from` up to `to`.
    fn whose_at(&self, p: usize, from: u64, to: u64) -> (r: Option<Owned>)
        requires
            self.wf(),
            from < to,
        ensures
            r matches Some(of) ==> {
                &&& p < self.many() && self.holds(p as int, from as int, to as int)
                &&& forall|a: int|
                    from <= a < to ==> #[trigger] self@.contains_key(a) && self@[a] == of
            },
    {
        if p < self.list.len() && self.list[p].from <= from && to <= self.list[p].to {
            let of = self.list[p].of;
            proof {
                assert forall|a: int| from <= a < to implies #[trigger] self@.contains_key(a)
                    && self@[a] == of by {
                    assert(covers(self.list@, p as int, a));
                    lemma_owner(self.list@, p as int, a);
                }
            }
            Some(of)
        } else {
            None
        }
    }

    /// The piece that has all bytes from `from` up to `to`, and its array. Piece `near` is looked
    /// at first: whoever asks for many ranges in the order of their addresses finds them so.
    pub(super) fn holding(&self, from: u64, to: u64, near: usize) -> (r: Option<(usize, Owned)>)
        requires
            self.wf(),
            from < to,
        ensures
            r matches Some((p, of)) ==> {
                &&& p < self.many() && self.holds(p as int, from as int, to as int)
                &&& forall|a: int|
                    from <= a < to ==> #[trigger] self@.contains_key(a) && self@[a] == of
            },
    {
        if let Some(of) = self.whose_at(near, from, to) {
            return Some((near, of));
        }
        let p = self.first_past(from);
        let of = self.whose_at(p, from, to)?;
        Some((p, of))
    }

    /// Cuts the piece that has bytes on both sides of `at` in two there. No byte changes its array.
    fn split(&mut self, at: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self)@ == old(self)@,
            forall|i: int|
                0 <= i < final(self).list@.len() ==> (#[trigger] final(self).list@[i]).to <= at
                    || final(self).list@[i].from >= at,
            // A cut elsewhere stays one.
            forall|b: u64|
                #![trigger old(self).cut_at(b)]
                old(self).cut_at(b) ==> final(self).cut_at(b),
    {
        let i = self.first_past(at);
        if i < self.list.len() && self.list[i].from < at {
            let ghost l = self.list@;
            let was = self.list[i];
            let left = Piece { from: was.from, to: at, of: was.of };
            let right = Piece { from: at, to: was.to, of: was.of };
            self.list.set(i, left);
            self.list.insert(i + 1, right);
            proof {
                let n = self.list@;
                let k = i as int;
                lemma_cut(l, k, at);
                assert(n == cut(l, k, at));
                assert(n.len() == l.len() + 1);
                assert forall|j: int| 0 <= j < n.len() implies (#[trigger] n[j]).to <= at
                    || n[j].from >= at by {
                    lemma_cut_piece(l, k, at, j);
                    if j > k + 1 {
                        assert(apart(l[k], l[j - 1]));
                    }
                }
                assert forall|b: u64|
                    #![trigger old(self).cut_at(b)]
                    old(self).cut_at(b) implies self.cut_at(b) by {
                    assert forall|j: int| 0 <= j < n.len() implies (#[trigger] n[j]).to <= b
                        || n[j].from >= b by {
                        assert(l[before_cut(k, j)].to <= b || l[before_cut(k, j)].from >= b);
                        lemma_cut_piece(l, k, at, j);
                    }
                }
            }
        } else {
            proof {
                let l = self.list@;
                assert forall|j: int| 0 <= j < l.len() implies (#[trigger] l[j]).to <= at
                    || l[j].from >= at by {
                    if j > i {
                        assert(l[i as int].right());
                        assert(apart(l[i as int], l[j]));
                    }
                }
            }
        }
    }

    /// No piece has bytes on both sides of `b`.
    spec fn cut_at(&self, b: u64) -> bool {
        forall|j: int|
            0 <= j < self.list@.len() ==> (#[trigger] self.list@[j]).to <= b || self.list@[j].from
                >= b
    }

    /// Whether `of` has a byte.
    fn has(&self, of: Owned) -> (r: bool)
        requires
            self.wf(),
            of.at + of.len <= u64::MAX,
            forall|i: int|
                0 <= i < self.list@.len() && (#[trigger] self.list@[i]).of.id == of.id
                    ==> self.list@[i].of == of,
        ensures
            r == lives(self@, of.id),
    {
        proof {
            lemma_lives(self.list@, of.id);
        }
        let to = of.at + of.len;
        let mut i = self.first_past(of.at);
        proof {
            assert forall|j: int| 0 <= j < i implies (#[trigger] self.list@[j]).of.id != of.id by {
                assert(self.list@[j].right());
            }
        }
        while i < self.list.len() && self.list[i].from < to
            invariant
                i <= self.list@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.list@[j]).of.id != of.id,
                lives(self@, of.id) <==> exists|j: int|
                    0 <= j < self.list@.len() && (#[trigger] self.list@[j]).of.id == of.id,
            decreases self.list@.len() - i,
        {
            if self.list[i].of.id.0 == of.id.0 {
                return true;
            }
            i += 1;
        }
        proof {
            let l = self.list@;
            assert forall|j: int| 0 <= j < l.len() implies (#[trigger] l[j]).of.id != of.id by {
                if j >= i {
                    assert(l[j].right() && l[i as int].right());
                    if j > i {
                        assert(apart(l[i as int], l[j]));
                    }
                    assert(l[j].from >= to);
                }
            }
        }
        false
    }

    /// Lays the bytes of a new array over what was there, and gives the arrays that have no byte
    /// left by this.
    ///
    /// A program's result mostly lies over just the piece that the step before left there. It is
    /// put in that piece's place, and no other piece moves.
    pub(super) fn lay(&mut self, piece: Piece) -> (gone: Vec<LaidId>)
        requires
            old(self).wf(),
            piece.right(),
            !lives(old(self)@, piece.of.id),
        ensures
            final(self).wf(),
            final(self)@ == old(self)@.union_prefer_right(
                span(piece.from as int, piece.to as int, piece.of),
            ),
            gone@.no_duplicates(),
            forall|id: LaidId| #[trigger]
                gone@.contains(id) <==> lives(old(self)@, id) && !lives(final(self)@, id),
    {
        let i = self.first_past(piece.from);
        if i < self.list.len() && self.list[i].from == piece.from && self.list[i].to == piece.to {
            let ghost l = self.list@;
            let was = self.list[i].of;
            self.list.set(i, piece);
            proof {
                lemma_in_place(l, i as int, piece);
                lemma_lives(l, piece.of.id);
                assert forall|j: int|
                    0 <= j < self.list@.len() && (#[trigger] self.list@[j]).of.id
                        == was.id implies self.list@[j].of == was by {
                    assert(l[i as int].of.id != piece.of.id);
                    if j != i {
                        lemma_one_array(l, j, i as int);
                    }
                }
                assert(l[i as int].right());
            }
            let mut gone: Vec<LaidId> = Vec::new();
            if !self.has(was) {
                gone.push(was.id);
            }
            proof {
                lemma_lives(l, was.id);
                assert(l[i as int].of.id == was.id);
                assert forall|id: LaidId| #[trigger] gone@.contains(id) implies id == was.id by {}
                if gone@.len() > 0 {
                    assert(gone@[0] == was.id);
                }
            }
            return gone;
        }
        let ghost m0 = self@;
        let gone = self.clear(piece.from, piece.to);
        let ghost m1 = self@;
        proof {
            assert(!lives(m1, piece.of.id)) by {
                if lives(m1, piece.of.id) {
                    let a = lemma_byte_of(m1, piece.of.id);
                    assert(m0.contains_key(a) && m1[a] == m0[a]);
                    lemma_lives_at(m0, a);
                }
            }
        }
        self.fill(piece);
        proof {
            let m2 = self@;
            assert(m2 =~= m0.union_prefer_right(
                span(piece.from as int, piece.to as int, piece.of),
            ));
            assert forall|id: LaidId| id != piece.of.id implies #[trigger] lives(m1, id) == lives(
                m2,
                id,
            ) by {
                if lives(m1, id) {
                    let a = lemma_byte_of(m1, id);
                    assert(m2.contains_key(a) && m2[a] == m1[a]);
                    lemma_lives_at(m2, a);
                }
                if lives(m2, id) {
                    let a = lemma_byte_of(m2, id);
                    assert(m1.contains_key(a) && m1[a] == m2[a]);
                    lemma_lives_at(m1, a);
                }
            }
        }
        gone
    }

    /// Takes the bytes from `from` up to `to` from their arrays, and gives the arrays that have no
    /// byte left by this. At least one byte.
    pub(super) fn clear(&mut self, from: u64, to: u64) -> (gone: Vec<LaidId>)
        requires
            old(self).wf(),
            from < to,
        ensures
            final(self).wf(),
            final(self)@ == old(self)@.remove_keys(ISet::new(|a: int| from <= a < to)),
            gone@.no_duplicates(),
            forall|id: LaidId| #[trigger]
                gone@.contains(id) <==> lives(old(self)@, id) && !lives(final(self)@, id),
    {
        let ghost m0 = self@;
        self.split(from);
        proof {
            assert(self.cut_at(from));
        }
        self.split(to);
        proof {
            assert(self.cut_at(from));
            assert(self.cut_at(to));
        }
        let mut gone: Vec<LaidId> = Vec::new();
        let i = self.first_past(from);
        while i < self.list.len() && self.list[i].from < to
            invariant
                self.wf(),
                i <= self.list@.len(),
                from < to,
                self.cut_at(from),
                self.cut_at(to),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.list@[j]).to <= from,
                forall|j: int| i <= j < self.list@.len() ==> (#[trigger] self.list@[j]).to > from,
                forall|a: int| #[trigger]
                    self@.contains_key(a) ==> m0.contains_key(a) && self@[a] == m0[a],
                forall|a: int| #[trigger]
                    m0.contains_key(a) && !(from <= a < to) ==> self@.contains_key(a),
                gone@.no_duplicates(),
                forall|id: LaidId| #[trigger]
                    gone@.contains(id) <==> lives(m0, id) && !lives(self@, id),
            decreases self.list@.len(),
        {
            let ghost l = self.list@;
            let ghost m = self@;
            let ghost g = gone@;
            let out = self.list.remove(i);
            proof {
                lemma_remove_lives(l, i as int);
                lemma_remove(l, i as int);
                let n = self.list@;
                assert(n == l.remove(i as int));
                assert(out == l[i as int] && out.right());
                assert(out.from >= from && out.to <= to);
                assert forall|j: int| 0 <= j < n.len() implies #[trigger] n[j] == l[if j < i {
                    j
                } else {
                    j + 1
                }] by {}
                lemma_owner(l, i as int, out.from as int);
                assert(lives(m, out.of.id)) by {
                    lemma_lives(l, out.of.id);
                }
                assert(m0.contains_key(out.from as int));
                lemma_lives_at(m0, out.from as int);
                assert forall|j: int|
                    0 <= j < n.len() && (#[trigger] n[j]).of.id == out.of.id implies n[j].of
                    == out.of by {
                    let src = if j < i {
                        j
                    } else {
                        j + 1
                    };
                    lemma_one_array(l, src, i as int);
                }
            }
            if !self.has(out.of) {
                gone.push(out.of.id);
                proof {
                    assert(!g.contains(out.of.id));
                    assert(gone@ == g.push(out.of.id));
                    assert forall|id: LaidId| #[trigger]
                        gone@.contains(id) <==> lives(m0, id) && !lives(self@, id) by {
                        assert(gone@.contains(id) <==> g.contains(id) || id == out.of.id) by {
                            if g.contains(id) {
                                let k = g.index_of(id);
                                assert(gone@[k] == id);
                            }
                            assert(gone@[g.len() as int] == out.of.id);
                        }
                        if id != out.of.id {
                            assert(lives(m, id) == lives(self@, id));
                        }
                    }
                }
            } else {
                proof {
                    assert forall|id: LaidId| #[trigger]
                        gone@.contains(id) <==> lives(m0, id) && !lives(self@, id) by {
                        if id != out.of.id {
                            assert(lives(m, id) == lives(self@, id));
                        }
                    }
                }
            }
        }
        proof {
            let l = self.list@;
            let n = m0.remove_keys(ISet::new(|a: int| from <= a < to));
            assert forall|a: int| from <= a < to implies !self@.contains_key(a) by {
                lemma_gap(l, i as int, a);
            }
            lemma_same(self@, n);
        }
        gone
    }

    /// Adds a piece whose bytes belong to no array, of an array that has none yet.
    fn fill(&mut self, piece: Piece)
        requires
            old(self).wf(),
            piece.right(),
            forall|a: int| piece.from <= a < piece.to ==> !#[trigger] old(self)@.contains_key(a),
            !lives(old(self)@, piece.of.id),
        ensures
            final(self).wf(),
            final(self)@ == old(self)@.union_prefer_right(
                span(piece.from as int, piece.to as int, piece.of),
            ),
    {
        let i = self.first_past(piece.from);
        let ghost l = self.list@;
        self.list.insert(i, piece);
        proof {
            let n = self.list@;
            let k = i as int;
            assert(n == l.insert(k, piece));
            lemma_lives(l, piece.of.id);
            assert forall|j: int| k <= j < l.len() implies piece.to <= (#[trigger] l[j]).from by {
                assert(l[j].right());
                if l[j].from < piece.to {
                    let a = if l[j].from < piece.from {
                        piece.from as int
                    } else {
                        l[j].from as int
                    };
                    assert(covers(l, j, a));
                    lemma_owner(l, j, a);
                    assert(old(self)@.contains_key(a));
                }
            }
            assert forall|j: int| 0 <= j < n.len() implies (#[trigger] n[j]).right() by {
                if j > k {
                    assert(n[j] == l[j - 1]);
                } else if j < k {
                    assert(n[j] == l[j]);
                }
            }
            assert forall|j: int, h: int| 0 <= j < h < n.len() implies #[trigger] apart(
                n[j],
                n[h],
            ) by {
                let sj = if j < k {
                    j
                } else {
                    j - 1
                };
                let sh = if h < k {
                    h
                } else {
                    h - 1
                };
                if j != k {
                    assert(n[j] == l[sj] && l[sj].of.id != piece.of.id);
                }
                if h != k {
                    assert(n[h] == l[sh] && l[sh].of.id != piece.of.id);
                }
                if j != k && h != k {
                    assert(apart(l[sj], l[sh]));
                }
            }
            assert(sorted(n));
            lemma_insert(l, k, piece);
        }
    }

    /// Whose the bytes from `from` up to `to` are. At least one byte.
    pub(super) fn owner(&self, from: u64, to: u64) -> (r: Owner)
        requires
            self.wf(),
            from < to,
        ensures
            match r {
                Owner::Nobody => forall|a: int|
                    from <= a < to ==> !#[trigger] self@.contains_key(a),
                Owner::Partly => (exists|a: int| from <= a < to && #[trigger] self@.contains_key(a))
                    && (exists|a: int| from <= a < to && !#[trigger] self@.contains_key(a)),
                Owner::Several => (forall|a: int|
                    from <= a < to ==> #[trigger] self@.contains_key(a)) && (exists|a: int|
                    from <= a < to && (#[trigger] self@[a]).id != self@[from as int].id),
                Owner::One(of) => forall|a: int|
                    from <= a < to ==> #[trigger] self@.contains_key(a) && self@[a] == of,
            },
    {
        let ghost l = self.list@;
        let ghost m = self@;
        let mut i = self.first_past(from);
        if i == self.list.len() || self.list[i].from >= to {
            proof {
                assert forall|a: int| from <= a < to implies !#[trigger] m.contains_key(a) by {
                    lemma_gap(l, i as int, a);
                }
            }
            return Owner::Nobody;
        }
        let first = self.list[i].of;
        let ghost start = i as int;
        // The first byte of the range that this piece has.
        let ghost seen = if l[start].from < from {
            from as int
        } else {
            l[start].from as int
        };
        proof {
            assert(l[start].right());
            assert(covers(l, start, seen));
            lemma_owner(l, start, seen);
        }
        let mut several = false;
        // Every byte before it has an array.
        let mut upto = from;
        while i < self.list.len() && self.list[i].from < to
            invariant
                l == self.list@,
                m == self@,
                sorted(l),
                m == owners(l),
                from < to,
                0 <= start <= i <= l.len(),
                start < l.len(),
                l[start].from < to,
                l[start].of == first,
                from <= upto,
                from <= seen < to,
                m.contains_key(seen),
                seen == from ==> m[seen] == first,
                l[start].from > from ==> i == start,
                l[start].from <= from ==> seen == from,
                i == start ==> upto == from,
                i > start ==> upto == l[i - 1].to,
                forall|j: int| 0 <= j < i ==> (#[trigger] l[j]).to <= upto,
                forall|j: int| i <= j < l.len() ==> (#[trigger] l[j]).to > upto,
                forall|a: int| from <= a < upto ==> #[trigger] m.contains_key(a),
                !several ==> forall|a: int| from <= a < upto ==> #[trigger] m[a] == first,
                several ==> exists|a: int|
                    from <= a < upto && a < to && (#[trigger] m[a]).id != first.id,
            decreases l.len() - i,
        {
            let piece = self.list[i];
            proof {
                assert(l[i as int].right());
            }
            if piece.from > upto {
                proof {
                    let a = upto as int;
                    lemma_gap(l, i as int, a);
                    assert(!m.contains_key(a));
                }
                return Owner::Partly;
            }
            proof {
                let k = i as int;
                assert forall|a: int| upto <= a < piece.to implies m.contains_key(a)
                    && #[trigger] m[a] == piece.of by {
                    assert(covers(l, k, a));
                    lemma_owner(l, k, a);
                }
                assert forall|a: int| upto <= a < piece.to implies #[trigger] m.contains_key(a) by {
                    assert(covers(l, k, a));
                    lemma_owner(l, k, a);
                }
                if k > start {
                    assert(apart(l[k - 1], l[k]));
                }
                assert(from <= upto < to && upto < piece.to);
                assert(m.contains_key(upto as int) && m[upto as int] == piece.of);
                if piece.of.id != first.id {
                    assert(m[upto as int].id != first.id);
                } else {
                    lemma_one_array(l, k, start);
                }
                assert forall|j: int| k < j < l.len() implies (#[trigger] l[j]).to > piece.to by {
                    assert(l[j].right());
                    assert(apart(l[k], l[j]));
                }
                assert forall|j: int| 0 <= j <= k implies (#[trigger] l[j]).to <= piece.to by {
                    if j < k {
                        assert(apart(l[j], l[k]));
                    }
                }
            }
            if piece.of.id.0 != first.id.0 {
                several = true;
            }
            upto = piece.to;
            i += 1;
        }
        if upto < to {
            proof {
                let a = upto as int;
                lemma_gap(l, i as int, a);
                assert(!m.contains_key(a));
            }
            Owner::Partly
        } else if several {
            proof {
                assert(m[from as int] == first);
            }
            Owner::Several
        } else {
            Owner::One(first)
        }
    }

    /// What of the bytes from `from` up to `to` belongs to an array.
    pub(super) fn within(&self, from: u64, to: u64) -> (parts: Vec<PieceOver>)
        requires
            self.wf(),
            from <= to,
        ensures
            forall|k: int|
                0 <= k < parts@.len() ==> part_of(
                    self@,
                    from as int,
                    to as int,
                    #[trigger] parts@[k],
                ),
            forall|j: int, k: int|
                0 <= j < k < parts@.len() ==> (#[trigger] parts@[j]).at + parts@[j].len <= (
                #[trigger] parts@[k]).at,
            forall|a: int| #[trigger]
                self@.contains_key(a) && from <= a < to ==> in_parts(parts@, a),
    {
        let ghost l = self.list@;
        let ghost m = self@;
        let mut parts: Vec<PieceOver> = Vec::new();
        let mut i = self.first_past(from);
        let ghost start = i as int;
        while i < self.list.len() && self.list[i].from < to
            invariant
                l == self.list@,
                m == owners(l),
                sorted(l),
                from <= to,
                0 <= start <= i <= l.len(),
                forall|j: int| 0 <= j < start ==> (#[trigger] l[j]).to <= from,
                forall|j: int| start <= j < l.len() ==> (#[trigger] l[j]).to > from,
                forall|k: int|
                    0 <= k < parts@.len() ==> part_of(
                        m,
                        from as int,
                        to as int,
                        #[trigger] parts@[k],
                    ),
                parts@.len() > 0 ==> i > start,
                forall|k: int|
                    0 <= k < parts@.len() ==> (#[trigger] parts@[k]).at + parts@[k].len <= l[i
                        - 1].to,
                forall|j: int, k: int|
                    0 <= j < k < parts@.len() ==> (#[trigger] parts@[j]).at + parts@[j].len <= (
                    #[trigger] parts@[k]).at,
                forall|j: int, a: int|
                    start <= j < i && #[trigger] covers(l, j, a) && from <= a < to ==> in_parts(
                        parts@,
                        a,
                    ),
            decreases l.len() - i,
        {
            let piece = self.list[i];
            let at = if piece.from < from {
                from
            } else {
                piece.from
            };
            let end = if piece.to < to {
                piece.to
            } else {
                to
            };
            let ghost p0 = parts@;
            proof {
                reveal(in_parts);
                assert(l[i as int].right());
            }
            // Of a range of no bytes inside a piece, nothing.
            if at < end {
                let part = PieceOver {
                    at,
                    len: end - at,
                    over: Inside { id: piece.of.id, offset: at - piece.of.at },
                };
                parts.push(part);
                proof {
                    lemma_part(l, i as int, from as int, to as int, part);
                    assert forall|j: int, k: int| 0 <= j < k < parts@.len() implies (
                    #[trigger] parts@[j]).at + parts@[j].len <= (#[trigger] parts@[k]).at by {
                        if k == p0.len() {
                            assert(parts@[j] == p0[j]);
                            assert(apart(l[i - 1], l[i as int]));
                        } else {
                            assert(parts@[j] == p0[j] && parts@[k] == p0[k]);
                        }
                    }
                }
            }
            proof {
                let k = i as int;
                assert forall|j: int, a: int|
                    start <= j < k + 1 && #[trigger] covers(l, j, a) && from <= a
                        < to implies in_parts(parts@, a) by {
                    if j < k {
                        assert(in_parts(p0, a));
                        if parts@.len() > p0.len() {
                            lemma_in_more(p0, a, parts@.last());
                        }
                    } else {
                        assert(in_part(parts@, p0.len() as int, a));
                    }
                }
                assert forall|q: int| 0 <= q < parts@.len() implies (#[trigger] parts@[q]).at
                    + parts@[q].len <= l[k].to by {
                    if q < p0.len() {
                        assert(parts@[q] == p0[q]);
                        assert(apart(l[k - 1], l[k]));
                    }
                }
            }
            i += 1;
        }
        proof {
            assert forall|a: int| #[trigger] m.contains_key(a) && from <= a < to implies in_parts(
                parts@,
                a,
            ) by {
                let j = lemma_piece(l, a);
                if j >= i {
                    assert(l[i as int].right());
                    if j > i {
                        assert(apart(l[i as int], l[j]));
                    }
                }
                assert(covers(l, j, a));
            }
        }
        parts
    }
}

/// `part` lies between `from` and `to`, and each of its bytes is the byte of its array that it
/// says.
// verus-lint: allow(no-new-open-spec): the statement of RangeMap::pieces is over it
#[verifier::opaque]
pub open spec fn part_of(m: IMap<int, Owned>, from: int, to: int, part: PieceOver) -> bool {
    &&& from <= part.at < part.at + part.len <= to
    &&& forall|a: int|
        part.at <= a < part.at + part.len ==> #[trigger] m.contains_key(a) && m[a].id
            == part.over.id && m[a].at + part.over.offset == part.at
}

/// Part `k` has the byte `a`.
// verus-lint: allow(no-new-open-spec): the statement of RangeMap::pieces is over it
pub open spec fn in_part(parts: Seq<PieceOver>, k: int, a: int) -> bool {
    0 <= k < parts.len() && parts[k].at <= a < parts[k].at + parts[k].len
}

/// One of the parts has the byte `a`.
// verus-lint: allow(no-new-open-spec): the statement of RangeMap::pieces is over it
#[verifier::opaque]
pub open spec fn in_parts(parts: Seq<PieceOver>, a: int) -> bool {
    exists|k: int| #[trigger] in_part(parts, k, a)
}

} // verus!
