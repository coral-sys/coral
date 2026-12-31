//! **Which places of one kind in the host's memory belong to which marks** ([`PlacesOf`]). It
//! covers what may or may not be there in addition to a mark's own page: the recurrent state after
//! it, and its page in a store that steps read through a window. A kind is a store's number, or for
//! states the number of stores, and each kind has its own places.
//!
//! **A place belongs to one mark.** If a mark is at place `p` of the kind, then `p` belongs to that
//! mark only. A mark is identified here by its number and its step together, so a place is never
//! passed on to a later mark that reuses the number.
use super::*;

verus! {

/// The table of the places of one kind; see the module.
pub(super) struct PlacesOf {
    both: Both,
}

/// The table, indexed from both sides.
struct Both {
    /// By a mark's number: its place.
    at: Vec<MarkPlace>,
    /// By place: the number of its mark, or [`NONE`].
    of: Vec<u32>,
}

/// The place of a mark.
#[derive(Clone, Copy)]
struct MarkPlace {
    /// The mark's step.
    step: u64,
    /// [`NONE`]: the mark has no place.
    place: u32,
}

impl Both {
    /// If mark number `n` has a place, that place names `n`.
    spec fn place_points_back(&self, n: int) -> bool {
        self.at@[n].place != NONE ==> self.at@[n].place < self.of@.len()
            && self.of@[self.at@[n].place as int] == n
    }

    /// If place `p` names a mark, that mark is at `p`.
    spec fn is_whose(&self, p: int) -> bool {
        self.of@[p] != NONE ==> self.of@[p] < self.at@.len() && self.at@[self.of@[p] as int].place
            == p
    }

    /// The two sides agree.
    spec fn right(&self) -> bool {
        &&& self.at@.len() <= NONE && self.of@.len() <= NONE
        &&& forall|n: int| 0 <= n < self.at@.len() ==> #[trigger] self.place_points_back(n)
        &&& forall|p: int| 0 <= p < self.of@.len() ==> #[trigger] self.is_whose(p)
    }

    /// The place of mark `of`.
    spec fn place(&self, of: MarkId) -> Option<int> {
        if of.mark < self.at@.len() && self.at@[of.mark as int].step == of.step
            && self.at@[of.mark as int].place != NONE {
            Some(self.at@[of.mark as int].place as int)
        } else {
            None
        }
    }

    /// The mark at place `p`.
    spec fn whose(&self, p: int) -> Option<MarkId> {
        if 0 <= p < self.of@.len() && self.of@[p] != NONE {
            Some(MarkId { mark: self.of@[p], step: self.at@[self.of@[p] as int].step })
        } else {
            None
        }
    }

    /// Mark `of` is at place `p` exactly if `p` belongs to `of`.
    proof fn lemma_one(&self, of: MarkId, p: int)
        requires
            self.right(),
        ensures
            self.place(of) == Some(p) <==> self.whose(p) == Some(of),
    {
        if self.place(of) == Some(p) {
            assert(self.place_points_back(of.mark as int));
        }
        if self.whose(p) == Some(of) {
            assert(self.is_whose(p));
        }
    }

    /// A table without marks and places.
    fn none() -> (b: Both)
        ensures
            b.right(),
    {
        Both { at: Vec::new(), of: Vec::new() }
    }
}

impl PlacesOf {
    /// The two sides agree, whoever holds the table.
    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        self.both.right()
    }

    /// The place of mark `of`.
    pub(super) closed spec fn place(&self, of: MarkId) -> Option<int> {
        self.both.place(of)
    }

    /// The mark at place `p`.
    pub(super) closed spec fn whose(&self, p: int) -> Option<MarkId> {
        self.both.whose(p)
    }

    /// A table for `marks` mark numbers and `places` places, in which no mark has a place.
    pub(super) fn new(marks: usize, places: usize) -> (r: Self)
        requires
            marks <= NONE && places <= NONE,
        ensures
            forall|of: MarkId| #[trigger] r.place(of) is None,
    {
        let mut at: Vec<MarkPlace> = Vec::with_capacity(marks);
        let mut of: Vec<u32> = Vec::with_capacity(places);
        while at.len() < marks
            invariant
                at@.len() <= marks && forall|n: int|
                    0 <= n < at@.len() ==> (#[trigger] at@[n]).place == NONE,
            decreases marks - at@.len(),
        {
            at.push(MarkPlace { step: 0, place: NONE });
        }
        while of.len() < places
            invariant
                of@.len() <= places && forall|p: int|
                    0 <= p < of@.len() ==> #[trigger] of@[p] == NONE,
            decreases places - of@.len(),
        {
            of.push(NONE);
        }
        PlacesOf { both: Both { at, of } }
    }

    /// **A place belongs to one mark**: no other mark is where mark `of` is.
    pub(super) fn one_each(&self, Ghost(of): Ghost<MarkId>, Ghost(p): Ghost<int>)
        ensures
            self.place(of) == Some(p) <==> self.whose(p) == Some(of),
    {
        proof {
            use_type_invariant(self);
            self.both.lemma_one(of, p);
        }
    }

    /// The place of mark `of`.
    pub(super) fn at(&self, of: MarkId) -> (p: Option<u32>)
        ensures
            p matches Some(p) ==> p != NONE && self.place(of) == Some(p as int),
            p is None ==> self.place(of) is None,
    {
        let n = of.mark as usize;
        if n < self.both.at.len() && self.both.at[n].step == of.step && self.both.at[n].place
            != NONE {
            Some(self.both.at[n].place)
        } else {
            None
        }
    }

    /// Mark `of` could get place `p`: the place is free, and no mark with this number has a place.
    pub(super) closed spec fn may_lie(&self, of: MarkId, p: int) -> bool {
        of.mark < self.both.at@.len() && self.both.at@[of.mark as int].place == NONE && 0 <= p
            < self.both.of@.len() && p != NONE && self.whose(p) is None
    }

    /// Decides `may_lie`.
    pub(super) fn is_free_for(&self, of: MarkId, p: u32) -> (b: bool)
        ensures
            b == self.may_lie(of, p as int),
    {
        let (n, q) = (of.mark as usize, p as usize);
        n < self.both.at.len() && self.both.at[n].place == NONE && q < self.both.of.len() && p
            != NONE && self.both.of[q] == NONE
    }

    /// **Puts mark `of` at place `p`.** `false`: a mark with its number has a place already, or `p`
    /// is not free. Then nothing changed.
    pub(super) fn lies_at(&mut self, of: MarkId, p: u32) -> (ok: bool)
        ensures
            ok == old(self).may_lie(of, p as int) && (!ok ==> *final(self) == *old(self)) && (ok
                ==> old(self).whose(p as int) is None),
            ok ==> forall|x: MarkId| #[trigger]
                final(self).place(x) == if x == of {
                    Some(p as int)
                } else {
                    old(self).place(x)
                },
    {
        if !self.is_free_for(of, p) {
            return false;
        }
        proof {
            use_type_invariant(&*self);
        }
        let mut b = Both::none();
        core::mem::swap(&mut self.both, &mut b);
        let ghost was = b;
        b.at[of.mark as usize] = MarkPlace { step: of.step, place: p };
        b.of[p as usize] = of.mark;
        proof {
            assert forall|n: int| 0 <= n < b.at@.len() implies #[trigger] b.place_points_back(
                n,
            ) by {
                assert(was.place_points_back(n));
            }
            assert forall|q: int| 0 <= q < b.of@.len() implies #[trigger] b.is_whose(q) by {
                assert(was.is_whose(q));
            }
            assert forall|x: MarkId| #[trigger]
                b.place(x) == if x == of {
                    Some(p as int)
                } else {
                    was.place(x)
                } by {}
        }
        core::mem::swap(&mut self.both, &mut b);
        true
    }

    /// Removes mark `of` from its place, and returns that place.
    pub(super) fn remove(&mut self, of: MarkId) -> (p: Option<u32>)
        ensures
            p matches Some(p) ==> p != NONE && old(self).place(of) == Some(p as int),
            p is None ==> old(self).place(of) is None && *final(self) == *old(self),
            forall|x: MarkId| #[trigger]
                final(self).place(x) == if x == of {
                    None
                } else {
                    old(self).place(x)
                },
    {
        let p = self.at(of)?;
        proof {
            use_type_invariant(&*self);
            assert(self.both.place_points_back(of.mark as int));
        }
        let mut b = Both::none();
        core::mem::swap(&mut self.both, &mut b);
        let ghost was = b;
        b.at[of.mark as usize] = MarkPlace { step: of.step, place: NONE };
        b.of[p as usize] = NONE;
        proof {
            assert forall|n: int| 0 <= n < b.at@.len() implies #[trigger] b.place_points_back(
                n,
            ) by {
                assert(was.place_points_back(n));
            }
            assert forall|q: int| 0 <= q < b.of@.len() implies #[trigger] b.is_whose(q) by {
                assert(was.is_whose(q));
            }
            assert forall|x: MarkId| #[trigger]
                b.place(x) == if x == of {
                    None
                } else {
                    was.place(x)
                } by {}
        }
        core::mem::swap(&mut self.both, &mut b);
        Some(p)
    }
}

/// Three marks of one token sequence, with steps 16, 32 and 48.
spec fn sample_mark(n: int) -> MarkId {
    MarkId { mark: n as u32, step: ((n + 1) * 16) as u64 }
}

/// **Accepted: a token sequence whose full pages are in the host's memory while its window is on
/// the GPU.** Nothing but the marks' own pages is in the host's memory: the table for the window is
/// empty, and valid. So is a table that has only the last page.
proof fn lemma_window_on_the_card(none: Both, last: Both)
    requires
        none.at@ == seq![
            MarkPlace { step: 0, place: NONE },
            MarkPlace { step: 0, place: NONE },
            MarkPlace { step: 0, place: NONE },
        ] && none.of@ == seq![NONE, NONE],
        last.at@ == none.at@.update(2, MarkPlace { step: 48, place: 1 }) && last.of@ == seq![
            NONE,
            2u32,
        ],
    ensures
        none.right() && (forall|n: int|
            0 <= n < 3 ==> none.place(#[trigger] sample_mark(n)) is None),
        last.right() && last.place(sample_mark(2)) == Some(1int) && last.place(
            sample_mark(1),
        ) is None,
{
    assert forall|p: int| 0 <= p < 2 implies #[trigger] last.is_whose(p) by {
        assert(p == 0 || p == 1);
    }
    assert forall|n: int| 0 <= n < 3 implies #[trigger] last.place_points_back(n) by {
        assert(n == 0 || n == 1 || n == 2);
    }
}

/// **Refused: two marks at one place.** No valid table says this, whoever wrote it.
proof fn lemma_two_marks_refused(b: Both, one: MarkId, other: MarkId, p: int)
    requires
        one != other && b.place(one) == Some(p) && b.place(other) == Some(p),
    ensures
        !b.right(),
{
    if b.right() {
        b.lemma_one(one, p);
        b.lemma_one(other, p);
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    const fn mark(mark: u32, step: u64) -> MarkId {
        MarkId { mark, step }
    }

    #[test]
    fn a_place_is_one_marks_until_it_leaves() {
        let mut window = PlacesOf::new(3, 2);
        assert_eq!(
            window.at(mark(2, 48)),
            None,
            "the text's window lies on the card alone"
        );
        assert!(window.lies_at(mark(2, 48), 1));
        assert!(
            !window.lies_at(mark(1, 32), 1),
            "another mark's place is refused"
        );
        assert!(!window.lies_at(mark(2, 48), 0), "it lies there already");
        assert_eq!(
            (window.at(mark(2, 48)), window.at(mark(1, 32))),
            (Some(1), None)
        );
        assert_eq!(
            window.remove(mark(2, 64)),
            None,
            "the number is the same, the mark is another"
        );
        assert_eq!(window.remove(mark(2, 48)), Some(1));
        assert!(
            window.lies_at(mark(1, 32), 1) && !window.lies_at(mark(0, 16), 2),
            "there is no such place"
        );
    }
}
