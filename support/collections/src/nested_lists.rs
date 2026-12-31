//! **[`NestedLists`]**: a list of lists that each grow and shrink on their own, every list its own
//! buffer.
//!
//! Use it when lists change length independently and often, such as the pages each live request
//! holds, which grow by one whenever that request crosses a page boundary, in whatever list it
//! sits. A push or pop on list `r` costs amortized O(1) and touches only list `r`; the price is one
//! buffer header per list (24 bytes on 64-bit targets) plus each list's spare capacity. Use
//! [`crate::ragged::Ragged`] instead for lists written once and then read, where one flat buffer is
//! cheaper and a list edit is rare.
//!
//! It views as `Seq<Seq<T>>`, one sequence per list, and `T` need not be `Copy` or `Clone` (a
//! move-only token per page works). The nesting stays private: a list comes out only as a `&[T]`
//! slice and every edit goes through a method on `(list, index)`, so no caller holds the list
//! buffers. The list count changes only through [`NestedLists::push_list`] and
//! [`NestedLists::pop_list`]. A list or item out of range is no broken precondition: reads give
//! `None` and edits change nothing. The one exception is [`NestedLists::put_list`], which requires
//! that the list exists.
use vstd::prelude::*;

pub mod built_of;

verus! {

/// **Lists that each grow and shrink on their own**, one buffer per list.
///
/// The field is private, so no caller reaches a list buffer:
///
/// ```compile_fail,E0616
/// use coral_collections::nested_lists::NestedLists;
/// let mut l = NestedLists::<u64>::with_lists(2);
/// l.lists.clear();
/// ```
pub struct NestedLists<T> {
    lists: Vec<Vec<T>>,
}

impl<T> View for NestedLists<T> {
    type V = Seq<Seq<T>>;

    closed spec fn view(&self) -> Seq<Seq<T>> {
        Seq::new(self.lists@.len(), |i: int| self.lists@[i]@)
    }
}

impl<T> NestedLists<T> {
    /// **No lists**; allocates nothing.
    #[allow(clippy::new_without_default, reason = "the empty value is named, as for the other containers")]
    pub fn new() -> (l: Self)
        ensures
            l@ == Seq::<Seq<T>>::empty(),
    {
        let l = NestedLists { lists: Vec::new() };
        assert(l@ =~= Seq::<Seq<T>>::empty());
        l
    }

    /// **`n` empty lists**; one allocation for the list headers, none for the lists until they
    /// grow.
    pub fn with_lists(n: usize) -> (l: Self)
        ensures
            l@ == Seq::new(n as nat, |_i: int| Seq::<T>::empty()),
    {
        let mut lists: Vec<Vec<T>> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                lists@.len() == i,
                forall|j: int| 0 <= j < i ==> (#[trigger] lists@[j])@ == Seq::<T>::empty(),
            decreases n - i,
        {
            lists.push(Vec::new());
            i += 1;
        }
        let l = NestedLists { lists };
        assert(l@ =~= Seq::new(n as nat, |_i: int| Seq::<T>::empty()));
        l
    }

    /// **Every list fits in memory**: the lists and each list are one buffer, so neither the list
    /// count nor any list's length exceeds `usize::MAX` (a counter of lists or of a list's items
    /// fits in a machine word).
    pub proof fn lemma_list_len_fits(&self)
        ensures
            self@.len() <= usize::MAX,
            forall|r: int| 0 <= r < self@.len() ==> #[trigger] self@[r].len() <= usize::MAX,
    {
        assert(self.lists@.len() == self.lists.len());
        assert forall|r: int| 0 <= r < self@.len() implies #[trigger] self@[r].len()
            <= usize::MAX by {
            assert(self@[r] == self.lists@[r]@);
            assert(self.lists@[r]@.len() == self.lists@[r].len());
        }
    }

    /// The number of lists.
    pub fn lists(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        self.lists.len()
    }

    /// The number of items in list `r`, or `None` when there is no list `r`.
    pub fn list_len(&self, r: usize) -> (n: Option<usize>)
        ensures
            r < self@.len() ==> n == Some(self@[r as int].len() as usize),
            r >= self@.len() ==> n is None,
    {
        if r < self.lists.len() {
            Some(self.lists[r].len())
        } else {
            None
        }
    }

    /// **List `r`** as one slice, or `None` when there is no list `r`.
    pub fn list(&self, r: usize) -> (s: Option<&[T]>)
        ensures
            r < self@.len() ==> (s matches Some(s) && s@ == self@[r as int]),
            r >= self@.len() ==> s is None,
    {
        if r < self.lists.len() {
            Some(self.lists[r].as_slice())
        } else {
            None
        }
    }

    /// **Item `i` of list `r`**, or `None` when there is no such item.
    pub fn get(&self, r: usize, i: usize) -> (x: Option<&T>)
        ensures
            r < self@.len() && i < self@[r as int].len() ==> (x matches Some(x) && *x
                == self@[r as int][i as int]),
            !(r < self@.len() && i < self@[r as int].len()) ==> x is None,
    {
        if r < self.lists.len() && i < self.lists[r].len() {
            Some(&self.lists[r][i])
        } else {
            None
        }
    }

    /// Move list `r`'s buffer out, leaving an empty one in its place; the caller edits it and
    /// [`Self::put_list`]s it back.
    fn take_list(&mut self, r: usize) -> (v: Vec<T>)
        requires
            r < old(self)@.len(),
        ensures
            v@ == old(self)@[r as int],
            final(self)@ == old(self)@.update(r as int, Seq::<T>::empty()),
    {
        let mut v: Vec<T> = Vec::new();
        core::mem::swap(&mut self.lists[r], &mut v);
        assert(self@ =~= old(self)@.update(r as int, Seq::<T>::empty()));
        v
    }

    /// **List `r` is `v`**, by moving its buffer in; what was there is dropped, and every other
    /// list is unchanged.
    pub fn put_list(&mut self, r: usize, v: Vec<T>)
        requires
            r < old(self)@.len(),
        ensures
            final(self)@ == old(self)@.update(r as int, v@),
    {
        let ghost new = v@;
        let mut v = v;
        core::mem::swap(&mut self.lists[r], &mut v);
        assert(self@ =~= old(self)@.update(r as int, new));
    }

    /// **Append `x` to list `r`**; every other list is unchanged. With no list `r`, `x` is handed
    /// back and nothing changes. Amortized O(1).
    pub fn push(&mut self, r: usize, x: T) -> (res: Result<(), T>)
        ensures
            res is Ok <==> r < old(self)@.len(),
            res is Ok ==> final(self)@ == old(self)@.update(r as int, old(self)@[r as int].push(x)),
            res matches Err(y) ==> y == x && final(self)@ == old(self)@,
    {
        if r >= self.lists.len() {
            return Err(x);
        }
        let mut v = self.take_list(r);
        v.push(x);
        self.put_list(r, v);
        assert(self@ =~= old(self)@.update(r as int, old(self)@[r as int].push(x)));
        Ok(())
    }

    /// **Remove and return the last item of list `r`**; every other list is unchanged. An empty
    /// list or no list `r` gives `None` and changes nothing.
    pub fn pop(&mut self, r: usize) -> (x: Option<T>)
        ensures
            r < old(self)@.len() && old(self)@[r as int].len() > 0 ==> x == Some(
                old(self)@[r as int].last(),
            ) && final(self)@ == old(self)@.update(r as int, old(self)@[r as int].drop_last()),
            !(r < old(self)@.len() && old(self)@[r as int].len() > 0) ==> x is None && final(self)@
                == old(self)@,
    {
        if r >= self.lists.len() || self.lists[r].is_empty() {
            return None;
        }
        let mut v = self.take_list(r);
        let x = v.pop();
        self.put_list(r, v);
        assert(self@ =~= old(self)@.update(r as int, old(self)@[r as int].drop_last()));
        x
    }

    /// **Remove and return item `i` of list `r`**, shifting the later items of that list down by
    /// one; every other list is unchanged. With no such item, gives `None` and changes nothing.
    /// O(list length).
    pub fn remove(&mut self, r: usize, i: usize) -> (x: Option<T>)
        ensures
            r < old(self)@.len() && i < old(self)@[r as int].len() ==> x == Some(
                old(self)@[r as int][i as int],
            ) && final(self)@ == old(self)@.update(r as int, old(self)@[r as int].remove(i as int)),
            !(r < old(self)@.len() && i < old(self)@[r as int].len()) ==> x is None && final(self)@
                == old(self)@,
    {
        if r >= self.lists.len() || i >= self.lists[r].len() {
            return None;
        }
        let mut v = self.take_list(r);
        let x = v.remove(i);
        self.put_list(r, v);
        assert(self@ =~= old(self)@.update(r as int, old(self)@[r as int].remove(i as int)));
        Some(x)
    }

    /// **Shorten list `r` to its first `n` items**, dropping the rest; every other list is
    /// unchanged. A list already at most `n` long, or no list `r`, changes nothing.
    pub fn truncate(&mut self, r: usize, n: usize)
        ensures
            r < old(self)@.len() && n < old(self)@[r as int].len() ==> final(self)@ == old(
                self,
            )@.update(r as int, old(self)@[r as int].take(n as int)),
            !(r < old(self)@.len() && n < old(self)@[r as int].len()) ==> final(self)@ == old(
                self,
            )@,
    {
        if r >= self.lists.len() || n >= self.lists[r].len() {
            return;
        }
        let mut v = self.take_list(r);
        v.truncate(n);
        self.put_list(r, v);
        assert(self@ =~= old(self)@.update(r as int, old(self)@[r as int].take(n as int)));
    }

    /// **Swap `x` into item `i` of list `r`** and return the item it replaces; every other item is
    /// unchanged. With no such item, `x` is handed back and nothing changes. (A list of `Option<U>`
    /// takes and puts tokens this way.)
    pub fn replace(&mut self, r: usize, i: usize, x: T) -> (res: Result<T, T>)
        ensures
            res is Ok <==> r < old(self)@.len() && i < old(self)@[r as int].len(),
            res matches Ok(y) ==> y == old(self)@[r as int][i as int] && final(self)@ == old(
                self,
            )@.update(r as int, old(self)@[r as int].update(i as int, x)),
            res matches Err(y) ==> y == x && final(self)@ == old(self)@,
    {
        if r >= self.lists.len() || i >= self.lists[r].len() {
            return Err(x);
        }
        let mut v = self.take_list(r);
        let mut y = x;
        core::mem::swap(&mut v[i], &mut y);
        self.put_list(r, v);
        assert(self@ =~= old(self)@.update(r as int, old(self)@[r as int].update(i as int, x)));
        Ok(y)
    }

    /// **Swap list `r`'s buffer for `v`** and hand the old one back whole (its items and its
    /// capacity): moving buffers allocates and copies nothing, so a caller can lend a list's buffer
    /// out (`v` empty) and later put it back. With no list `r`, nothing changes, `v` is dropped and
    /// the result is `None`.
    pub fn swap_list(&mut self, r: usize, v: Vec<T>) -> (old_row: Option<Vec<T>>)
        ensures
            r < old(self)@.len() ==> (old_row matches Some(o) && o@ == old(self)@[r as int]
                && final(self)@ == old(self)@.update(r as int, v@) && final(self)@.len() == old(
                self,
            )@.len()),
            r >= old(self)@.len() ==> old_row is None && final(self)@ == old(self)@,
    {
        if r < self.lists.len() {
            let ghost new = v@;
            let mut v = v;
            core::mem::swap(&mut self.lists[r], &mut v);
            assert(self@ =~= old(self)@.update(r as int, new));
            Some(v)
        } else {
            None
        }
    }

    /// **Add an empty list at the end** and return its index; every existing list is unchanged.
    pub fn push_list(&mut self) -> (r: usize)
        ensures
            r == old(self)@.len(),
            final(self)@ == old(self)@.push(Seq::<T>::empty()),
    {
        let r = self.lists.len();
        self.lists.push(Vec::new());
        assert(self@ =~= old(self)@.push(Seq::<T>::empty()));
        r
    }

    /// **Remove the last list** and return its items in order, or `None` when there are no lists;
    /// every other list is unchanged.
    pub fn pop_list(&mut self) -> (items: Option<Vec<T>>)
        ensures
            old(self)@.len() > 0 ==> (items matches Some(v) && v@ == old(self)@.last())
                && final(self)@ == old(self)@.drop_last(),
            old(self)@.len() == 0 ==> items is None && final(self)@ == old(self)@,
    {
        let ghost before = self@;
        let v = self.lists.pop();
        proof {
            if before.len() > 0 {
                assert(self@ =~= before.drop_last());
            } else {
                assert(self@ =~= before);
            }
        }
        v
    }
}

/// A copy, list by list (needs `T: Clone`, which no capability implements).
impl<T: Clone> Clone for NestedLists<T> {
    fn clone(&self) -> Self {
        NestedLists { lists: self.lists.clone() }
    }
}

} // verus!
impl<T> NestedLists<T> {
    /// **Every list in order**, each one slice.
    pub fn iter(&self) -> impl Iterator<Item = &[T]> {
        self.lists.iter().map(Vec::as_slice)
    }
}

/// Equal when the lists are equal, list by list.
impl<T: PartialEq> PartialEq for NestedLists<T> {
    fn eq(&self, other: &Self) -> bool {
        self.lists == other.lists
    }
}

impl<T: Eq> Eq for NestedLists<T> {}

impl<T: core::fmt::Debug> core::fmt::Debug for NestedLists<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::NestedLists;

    /// A token that is neither `Copy` nor `Clone`, like a memory capability.
    #[derive(Debug, PartialEq, Eq)]
    struct Tok(u32);

    #[test]
    fn middle_row_edits_touch_only_that_row() {
        let mut l = NestedLists::with_lists(3);
        assert_eq!(l.push(1, Tok(1)), Ok(()));
        assert_eq!(l.push(1, Tok(2)), Ok(()));
        assert_eq!(l.push(0, Tok(9)), Ok(()));
        assert_eq!(l.list(1), Some(&[Tok(1), Tok(2)][..]));
        assert_eq!(l.list(2), Some(&[][..]));
        assert_eq!(l.pop(1), Some(Tok(2)));
        assert_eq!(l.push(1, Tok(3)), Ok(()));
        assert_eq!(l.remove(1, 1), Some(Tok(3)));
        assert_eq!(l.replace(1, 0, Tok(5)), Ok(Tok(1)));
        assert_eq!(l.get(1, 0), Some(&Tok(5)));
        assert_eq!(l.list(0), Some(&[Tok(9)][..]));
        l.truncate(1, 0);
        assert_eq!(l.list_len(1), Some(0));
        assert_eq!(l.list_len(0), Some(1));
        let r = l.push_list();
        assert_eq!((r, l.lists()), (3, 4));
        assert_eq!(l.pop_list(), Some(vec![]));
        assert_eq!(format!("{:?}", l), "[[Tok(9)], [], []]");
    }

    /// Negative control: a list or item past the end is refused and the token handed back; nothing
    /// moves.
    #[test]
    fn negative_control_out_of_range_hands_the_token_back() {
        let mut l = NestedLists::with_lists(1);
        assert_eq!(l.push(1, Tok(3)), Err(Tok(3)));
        assert_eq!(l.replace(0, 0, Tok(4)), Err(Tok(4)));
        assert_eq!(l.pop(0), None);
        assert_eq!(l.pop(7), None);
        assert_eq!(l.remove(0, 0), None);
        assert_eq!(l.remove(3, 0), None);
        assert_eq!(l.list(1), None);
        assert_eq!(l.get(0, 0), None);
        l.truncate(5, 0);
        assert_eq!(l.lists(), 1);
    }

    /// In range: the old list comes back whole, buffer and capacity included, and the new buffer
    /// takes its place.
    #[test]
    fn swap_row_in_range_hands_the_old_buffer_back() {
        let mut l = NestedLists::with_lists(2);
        l.push(1, Tok(1)).unwrap();
        let v: Vec<Tok> = Vec::with_capacity(8);
        let old = l.swap_list(1, v).expect("list 1 exists");
        assert_eq!(old, vec![Tok(1)]);
        assert_eq!(l.list(1), Some(&[][..]));
        assert_eq!(l.lists(), 2);
        let mut back = old;
        back.push(Tok(2));
        let cap = back.capacity();
        let lent = l.swap_list(1, back).expect("list 1 exists");
        assert!(lent.capacity() >= 8);
        assert_eq!(l.list(1), Some(&[Tok(1), Tok(2)][..]));
        assert!(l
            .swap_list(1, Vec::new())
            .is_some_and(|v| v.capacity() == cap));
    }

    /// Negative control, out of range: nothing changes and the given buffer is dropped.
    #[test]
    fn negative_control_swap_row_out_of_range_changes_nothing() {
        let mut l = NestedLists::with_lists(1);
        l.push(0, Tok(4)).unwrap();
        assert_eq!(l.swap_list(1, vec![Tok(5)]), None);
        assert_eq!(l.lists(), 1);
        assert_eq!(l.list(0), Some(&[Tok(4)][..]));
    }

    #[test]
    fn clone_and_eq_compare_rows() {
        let mut l = NestedLists::with_lists(2);
        l.push(1, 7u8).unwrap();
        let c = l.clone();
        assert_eq!(c, l);
        // Negative control: the same item in another list is a different list.
        let mut m = NestedLists::with_lists(2);
        m.push(0, 7u8).unwrap();
        assert_ne!(m, l);
    }
}
