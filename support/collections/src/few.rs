//! Lists that hold a single entry without a heap allocation: [`Few`], and [`FewOwned`] for entries
//! that are moved. They are for lists that mostly have one entry. A delivery, for one, usually has
//! a single output, so each list about its candidate tokens has one entry.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use vstd::array::array_as_slice;
use vstd::prelude::*;

verus! {

/// A list of any length. A single entry lies in the value itself; only a second one needs the heap.
pub enum Few<T> {
    /// One entry.
    One([T; 1]),
    /// None, or more than one.
    More(Vec<T>),
}

impl<T> View for Few<T> {
    type V = Seq<T>;

    closed spec fn view(&self) -> Seq<T> {
        match self {
            Few::One(a) => a@,
            Few::More(v) => v@,
        }
    }
}

impl<T: Copy> Few<T> {
    /// No entry.
    #[allow(clippy::new_without_default, reason = "the empty value is named, as for the other containers")]
    pub fn new() -> (r: Self)
        ensures
            r@ == Seq::<T>::empty(),
    {
        Few::More(Vec::new())
    }

    /// The entries of `v`, in its own buffer.
    pub fn of(v: Vec<T>) -> (r: Self)
        ensures
            r@ == v@,
    {
        Few::More(v)
    }

    /// The list of one entry.
    pub fn one(t: T) -> (r: Self)
        ensures
            r@ == seq![t],
    {
        let a = [t];
        assert(a@ =~= seq![t]);
        Few::One(a)
    }

    /// The list with `t` added at its end.
    pub fn and(self, t: T) -> (r: Self)
        ensures
            r@ == self@.push(t),
    {
        match self {
            Few::One(a) => {
                let v: Vec<T> = vec![a[0], t];
                assert(v@ =~= a@.push(t));
                Few::More(v)
            },
            Few::More(v) => {
                if v.is_empty() {
                    let a = [t];
                    assert(a@ =~= v@.push(t));
                    Few::One(a)
                } else {
                    let mut v = v;
                    v.push(t);
                    Few::More(v)
                }
            },
        }
    }

    /// Adds `t` at the end.
    pub fn push(&mut self, t: T)
        ensures
            final(self)@ == old(self)@.push(t),
    {
        let mut had = Few::More(Vec::new());
        core::mem::swap(self, &mut had);
        *self = had.and(t);
    }

    /// The empty list, with one allocation that has room for `room` entries. [`Few::push_listed`]
    /// fills that room.
    pub fn with_room(room: usize) -> (r: Self)
        ensures
            r@ == Seq::<T>::empty(),
    {
        Few::More(Vec::with_capacity(room))
    }

    /// Adds `t` at the end. Unlike [`Few::push`], it puts the first entry of an empty list into the
    /// list's own buffer too, so the room from [`Few::with_room`] is used.
    pub fn push_listed(&mut self, t: T)
        ensures
            final(self)@ == old(self)@.push(t),
    {
        let mut had = Few::More(Vec::new());
        core::mem::swap(self, &mut had);
        *self =
        match had {
            Few::One(a) => Few::One(a).and(t),
            Few::More(v) => {
                let mut v = v;
                v.push(t);
                Few::More(v)
            },
        };
    }

    /// Replaces entry `i` with `t`.
    pub fn set(&mut self, i: usize, t: T)
        requires
            i < old(self)@.len(),
        ensures
            final(self)@ == old(self)@.update(i as int, t),
    {
        let mut had = Few::More(Vec::new());
        core::mem::swap(self, &mut had);
        *self =
        match had {
            Few::One(a) => {
                let b = [t];
                assert(b@ =~= a@.update(i as int, t));
                Few::One(b)
            },
            Few::More(v) => {
                let mut v = v;
                v.set(i, t);
                Few::More(v)
            },
        };
    }

    /// The entries.
    pub fn as_slice(&self) -> (s: &[T])
        ensures
            s@ == self@,
    {
        match self {
            Few::One(a) => array_as_slice(a),
            Few::More(v) => v.as_slice(),
        }
    }
}

/// The entries as a slice, as from `as_slice`, so `few.len()`, `few[i]` and iteration read the
/// list, in proofs too.
impl<T> core::ops::Deref for Few<T> {
    type Target = [T];

    fn deref(&self) -> (s: &[T])
        ensures
            s@ == self@,
    {
        match self {
            Few::One(a) => array_as_slice(a),
            Few::More(v) => v.as_slice(),
        }
    }
}

/// **A list of any length whose entries are moved, not copied**: a single entry lies in the value
/// itself, and only a second one needs the heap. The outputs of a delivery are such a list: an
/// output owns its bytes.
pub struct FewOwned<T> {
    /// The entry, while it is the only one.
    one: Option<T>,
    /// All entries, if there is no `one`.
    more: Vec<T>,
}

impl<T> View for FewOwned<T> {
    type V = Seq<T>;

    closed spec fn view(&self) -> Seq<T> {
        match self.one {
            Some(t) => seq![t],
            None => self.more@,
        }
    }
}

impl<T> FewOwned<T> {
    /// No entry.
    #[allow(clippy::new_without_default, reason = "the empty value is named, as for the other containers")]
    pub fn new() -> (r: Self)
        ensures
            r@ == Seq::<T>::empty(),
    {
        FewOwned { one: None, more: Vec::new() }
    }

    /// Adds `t` at the end.
    pub fn put(&mut self, t: T)
        ensures
            final(self)@ == old(self)@.push(t),
    {
        match self.one.take() {
            Some(first) => {
                self.more = vec![first, t];
            },
            None => if self.more.is_empty() {
                self.one = Some(t);
            } else {
                self.more.push(t);
            },
        }
        assert(self@ =~= old(self)@.push(t));
    }

    /// Entry `i`, moved out; the others are dropped.
    pub fn take(self, i: usize) -> (t: T)
        requires
            i < self@.len(),
        ensures
            t == self@[i as int],
    {
        match self.one {
            Some(t) => t,
            None => {
                let mut v = self.more;
                v.swap_remove(i)
            },
        }
    }

    /// The entries as a list on the heap.
    pub fn into_list(self) -> (v: Vec<T>)
        ensures
            v@ == self@,
    {
        match self.one {
            Some(t) => {
                let v: Vec<T> = vec![t];
                assert(v@ =~= self@);
                v
            },
            None => self.more,
        }
    }

    /// The entries.
    pub fn as_slice(&self) -> (s: &[T])
        ensures
            s@ == self@,
    {
        if self.one.is_some() {
            let s = self.one.as_slice();
            assert(s@ =~= self@);
            s
        } else {
            self.more.as_slice()
        }
    }
}

/// The entries as a slice, as for [`Few`].
impl<T> core::ops::Deref for FewOwned<T> {
    type Target = [T];

    fn deref(&self) -> (s: &[T])
        ensures
            s@ == self@,
    {
        self.as_slice()
    }
}

/// An example for the verifier: a caller that reads the list as a slice can prove what it read.
#[allow(dead_code, reason = "a caller for the verifier alone")]
fn read_as_a_slice(few: &Few<u32>) -> (sum: u64)
    requires
        few@.len() > 1,
    ensures
        sum == few@[0] + few@.last(),
{
    few[0] as u64 + few[few.len() - 1] as u64
}

} // verus!
impl<T: core::fmt::Debug> core::fmt::Debug for Few<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self).finish()
    }
}

impl<'a, T> IntoIterator for &'a Few<T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::{Few, FewOwned};

    #[test]
    fn a_moved_entry_comes_out_as_it_went_in() {
        for n in 0..5usize {
            let made = || {
                let mut few = FewOwned::new();
                (0..n).for_each(|i| few.put(i.to_string()));
                few
            };
            let want: Vec<String> = (0..n).map(|i| i.to_string()).collect();
            assert_eq!(
                (made().as_slice(), made().into_list()),
                (&want[..], want.clone())
            );
            (0..n).for_each(|i| assert_eq!(made().take(i), want[i]));
        }
    }

    #[test]
    fn a_list_keeps_its_entries_in_order_at_every_length() {
        let mut few = Few::new();
        for n in 0..5u32 {
            assert_eq!(few.as_slice(), (0..n).collect::<Vec<_>>());
            assert_eq!(matches!(few, Few::One(_)), n == 1);
            few = few.and(n);
        }
    }

    #[test]
    fn a_list_is_made_of_one_entry_or_of_a_list() {
        assert!(matches!(Few::one(7u32), Few::One([7])));
        assert_eq!(Few::of(vec![1u32, 2]).as_slice(), [1, 2]);
        assert_eq!(
            Few::of(Vec::<u32>::new()).as_slice(),
            Few::<u32>::new().as_slice()
        );
    }

    #[test]
    fn a_list_with_room_stays_where_it_is() {
        let mut few = Few::with_room(4);
        for n in 0..4u32 {
            few.push_listed(n);
            let Few::More(v) = &few else {
                panic!("entry {n} lies in place")
            };
            assert!(v.capacity() == 4 && few.as_slice() == (0..=n).collect::<Vec<_>>());
        }
        let mut few = Few::one(7u32);
        few.push_listed(8);
        assert_eq!(few.as_slice(), [7, 8]);
    }

    #[test]
    fn an_entry_can_change_at_every_length() {
        let mut few = Few::new();
        for n in 0..4u32 {
            few.push(n);
            few.set(n as usize, n + 10);
            assert_eq!(few.as_slice(), (10..=n + 10).collect::<Vec<_>>());
        }
    }
}
