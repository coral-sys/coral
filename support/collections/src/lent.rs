//! **[`LentLists`]**: lists of different lengths that stay where they are; the list of them borrows
//! each one. Use it where every list already lies in a buffer of its owner and is only read: making
//! it costs one slice reference a list, whatever the lists' lengths. Lists that must outlive their
//! owner's next change belong in a [`crate::ragged::Ragged`], which copies them.
//!
//! It views as `Seq<Seq<T>>`, like the containers that own their lists. **No list changes while it
//! is lent**: the borrow keeps the owner from changing it, so what a proof says of the lists holds
//! for as long as the value lives.
//!
//! ```compile_fail,E0502
//! use coral_collections::lent::LentLists;
//! let mut owner = vec![3u32, 1];
//! let mut lists = LentLists::new();
//! lists.push_list(&owner);
//! owner.push(4);
//! assert_eq!(lists.list(0), [3, 1]);
//! ```
use vstd::prelude::*;

verus! {

/// **A list of lists of different lengths, each one borrowed** from its owner.
pub struct LentLists<'a, T> {
    lists: Vec<&'a [T]>,
}

impl<'a, T> View for LentLists<'a, T> {
    type V = Seq<Seq<T>>;

    closed spec fn view(&self) -> Seq<Seq<T>> {
        Seq::new(self.lists@.len(), |i: int| self.lists@[i]@)
    }
}

impl<'a, T> LentLists<'a, T> {
    /// **No lists**; allocates nothing.
    #[allow(clippy::new_without_default, reason = "as the other containers: one way to make an empty one")]
    pub fn new() -> (r: Self)
        ensures
            r@ == Seq::<Seq<T>>::empty(),
    {
        let r = LentLists { lists: Vec::new() };
        assert(r@ =~= Seq::<Seq<T>>::empty());
        r
    }

    /// **No lists**, with room for `lists` before the list grows.
    pub fn with_capacity(lists: usize) -> (r: Self)
        ensures
            r@ == Seq::<Seq<T>>::empty(),
    {
        let r = LentLists { lists: Vec::with_capacity(lists) };
        assert(r@ =~= Seq::<Seq<T>>::empty());
        r
    }

    /// The number of lists.
    pub fn lists(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        self.lists.len()
    }

    /// **List `i`**, borrowed from its owner and not from this list, so it can outlive the list.
    pub fn list(&self, i: usize) -> (s: &'a [T])
        requires
            i < self@.len(),
        ensures
            s@ == self@[i as int],
    {
        self.lists[i]
    }

    /// **Append `list` as a new last list.** No item is read or copied.
    pub fn push_list(&mut self, list: &'a [T])
        ensures
            final(self)@ == old(self)@.push(list@),
    {
        let ghost had = self@;
        self.lists.push(list);
        assert(self@ =~= had.push(list@));
    }
}

} // verus!
impl<T: core::fmt::Debug> core::fmt::Debug for LentLists<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(&self.lists).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::LentLists;

    #[test]
    fn rows_are_read_where_they_lie() {
        let owner = [vec![1u32, 2, 3], vec![], vec![7]];
        let mut r = LentLists::with_capacity(3);
        owner.iter().for_each(|x| r.push_list(x));
        assert_eq!(format!("{r:?}"), "[[1, 2, 3], [], [7]]");
        assert_eq!(r.lists(), 3);
        assert!(
            core::ptr::eq(r.list(0), owner[0].as_slice()),
            "the owner's own row, no copy"
        );
        assert_eq!((r.list(1), r.list(2)), (&[][..], &[7][..]));
    }

    /// Negative control: a list past the end is refused (verified callers prove it never happens).
    #[test]
    #[should_panic]
    fn negative_control_lent_row_past_the_end_panics() {
        let mut r = LentLists::new();
        r.push_list(&[1u8]);
        let _ = r.list(1);
    }
}
