//! **[`Ragged`]**: rows of different lengths stored as one flat `Vec` of items plus a `Vec` of row
//! offsets, and its shared borrowed view [`RaggedRef`] (`Copy`). Use it for rows written once and
//! then read; for rows that grow and shrink independently, use
//! [`crate::nested_lists::NestedLists`], where an edit does not shift later rows.
//!
//! Both view as `Seq<Seq<T>>`: row `i` is the items between offsets `i` and `i + 1`. This replaces
//! `Vec<Vec<T>>`: two allocations in total instead of one per row, every row one contiguous slice,
//! and a buffer that is cleared and refilled each step without freeing anything. Producers write
//! into a caller-owned `&mut Ragged<T>` ([`Ragged::clear`], then [`Ragged::push_row`] or
//! [`Ragged::open_row`] plus [`Ragged::push_item`]); consumers take a [`RaggedRef`] parameter,
//! never `&Ragged`.
//!
//! A growing operation moves both buffers out of `self` (a swap with the empty, allocation-free
//! value), grows them as plain locals and moves them back. Verus checks the type invariant when the
//! value is rebuilt; it cannot check it across a `Vec::push` on a field, because a push may unwind.
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// The number of rows `offsets` frames: one fewer than the offsets, and none when there are no
/// offsets.
spec fn ragged_rows(offsets: Seq<usize>) -> nat {
    if offsets.len() == 0 {
        0
    } else {
        (offsets.len() - 1) as nat
    }
}

/// **The rows of an offsets-plus-items buffer**: row `i` is `data[offsets[i] .. offsets[i + 1]]`.
pub closed spec fn ragged_view<T>(offsets: Seq<usize>, data: Seq<T>) -> Seq<Seq<T>> {
    Seq::new(ragged_rows(offsets), |i: int| data.subrange(offsets[i] as int, offsets[i + 1] as int))
}

/// No offsets and no items (the empty value, which allocates nothing), or offsets that start at 0,
/// never decrease and end exactly at the item count.
spec fn ragged_fits<T>(offsets: Seq<usize>, data: Seq<T>) -> bool {
    &&& offsets.len() == 0 ==> data.len() == 0
    &&& offsets.len() > 0 ==> offsets[0] == 0 && offsets.last() == data.len()
    &&& forall|i: int, j: int|
        0 <= i <= j < offsets.len() ==> #[trigger] offsets[i] <= #[trigger] offsets[j]
}

/// Row `i` is the item range between its two offsets, inside the items.
proof fn lemma_ragged_row<T>(offsets: Seq<usize>, data: Seq<T>, i: int)
    requires
        ragged_fits(offsets, data),
        0 <= i < ragged_rows(offsets),
    ensures
        offsets[i] <= offsets[i + 1] <= data.len(),
        ragged_view(offsets, data)[i] == data.subrange(offsets[i] as int, offsets[i + 1] as int),
{
    assert(offsets[i + 1] <= offsets[offsets.len() - 1]);
}

/// Offsets that frame the items, with the empty value given its leading 0.
spec fn ragged_started(offsets: Seq<usize>) -> Seq<usize> {
    if offsets.len() == 0 {
        seq![0usize]
    } else {
        offsets
    }
}

/// Giving the empty value its leading 0 changes no row.
proof fn lemma_ragged_started<T>(offsets: Seq<usize>, data: Seq<T>)
    requires
        ragged_fits(offsets, data),
    ensures
        ragged_fits(ragged_started(offsets), data),
        ragged_started(offsets).len() > 0,
        ragged_view(ragged_started(offsets), data) == ragged_view(offsets, data),
{
    assert(ragged_view(ragged_started(offsets), data) =~= ragged_view(offsets, data));
}

/// Appending items and then one offset at the new end adds exactly those items as a new row.
proof fn lemma_ragged_push_row<T>(offsets: Seq<usize>, data: Seq<T>, row: Seq<T>)
    requires
        ragged_fits(offsets, data),
        offsets.len() > 0,
        data.len() + row.len() <= usize::MAX,
    ensures
        ragged_fits(offsets.push((data.len() + row.len()) as usize), data + row),
        ragged_view(offsets.push((data.len() + row.len()) as usize), data + row) == ragged_view(
            offsets,
            data,
        ).push(row),
{
    let o1 = offsets.push((data.len() + row.len()) as usize);
    let d1 = data + row;
    let v0 = ragged_view(offsets, data);
    let v1 = ragged_view(o1, d1);
    assert forall|i: int| 0 <= i < v0.len() implies #[trigger] v1[i] =~= v0[i] by {
        lemma_ragged_row(offsets, data, i);
    }
    assert(v1[v0.len() as int] =~= row);
    assert(v1 =~= v0.push(row));
}

/// Appending one item and moving the last offset onto the new end extends the last row by that
/// item.
proof fn lemma_ragged_push_item<T>(offsets: Seq<usize>, data: Seq<T>, x: T)
    requires
        ragged_fits(offsets, data),
        offsets.len() >= 2,
        data.len() + 1 <= usize::MAX,
    ensures
        ragged_fits(offsets.update(offsets.len() - 1, (data.len() + 1) as usize), data.push(x)),
        ragged_view(offsets.update(offsets.len() - 1, (data.len() + 1) as usize), data.push(x))
            == ragged_view(offsets, data).update(
            offsets.len() - 2,
            ragged_view(offsets, data)[offsets.len() - 2].push(x),
        ),
{
    let last = offsets.len() - 1;
    let o1 = offsets.update(last, (data.len() + 1) as usize);
    let d1 = data.push(x);
    let v0 = ragged_view(offsets, data);
    let v1 = ragged_view(o1, d1);
    let want = v0.update(last - 1, v0[last - 1].push(x));
    assert forall|i: int| 0 <= i < v0.len() implies #[trigger] v1[i] =~= want[i] by {
        lemma_ragged_row(offsets, data, i);
    }
    assert(v1 =~= want);
}

/// **The row count fits in a `usize`**, for an owned list.
pub broadcast proof fn lemma_ragged_rows_fit<T>(r: Ragged<T>)
    ensures
        #[trigger] r@.len() <= usize::MAX,
{
    assert(r.offsets@.len() == r.offsets.len());
}

/// **The row count fits in a `usize`**, for a shared view.
pub broadcast proof fn lemma_ragged_ref_rows_fit<'a, T>(r: RaggedRef<'a, T>)
    ensures
        #[trigger] r@.len() <= usize::MAX,
{
    assert(r.offsets@.len() == r.offsets.len());
}

/// **The ragged laws**: a row count is a `usize`. Opt in with `broadcast use group_ragged_laws;`.
#[allow(clippy::panic, reason = "plain cargo erases a broadcast group to a panicking stub")]
pub broadcast group group_ragged_laws {
    lemma_ragged_rows_fit,
    lemma_ragged_ref_rows_fit,
}

/// **An owned list of rows of different lengths**: one flat item buffer plus row offsets.
///
/// The fields are private, so an offset cannot be moved past the items or out of order:
///
/// ```compile_fail,E0616
/// use coral_collections::ragged::Ragged;
/// let mut r = Ragged::<u64>::new();
/// r.offsets.push(9);
/// ```
pub struct Ragged<T> {
    offsets: Vec<usize>,
    data: Vec<T>,
}

/// **A shared view of a list of rows of different lengths**; `Copy`, so it is passed by value.
pub struct RaggedRef<'a, T> {
    offsets: &'a [usize],
    data: &'a [T],
}

impl<T> View for Ragged<T> {
    type V = Seq<Seq<T>>;

    closed spec fn view(&self) -> Seq<Seq<T>> {
        ragged_view(self.offsets@, self.data@)
    }
}

impl<'a, T> View for RaggedRef<'a, T> {
    type V = Seq<Seq<T>>;

    closed spec fn view(&self) -> Seq<Seq<T>> {
        ragged_view(self.offsets@, self.data@)
    }
}

impl<'a, T> Clone for RaggedRef<'a, T> {
    fn clone(&self) -> (r: Self)
        ensures
            r@ == self@,
    {
        *self
    }
}

impl<'a, T> Copy for RaggedRef<'a, T> {

}

impl<T> Ragged<T> {
    /// The offsets frame the rows inside the items.
    #[verifier::type_invariant]
    spec fn inv(self) -> bool {
        ragged_fits(self.offsets@, self.data@)
    }

    /// **No rows**; allocates nothing.
    #[allow(clippy::new_without_default, reason = "capability-hygiene forbids Default on a type with an invariant")]
    pub fn new() -> (r: Self)
        ensures
            r@ == Seq::<Seq<T>>::empty(),
    {
        let r = Ragged { offsets: Vec::new(), data: Vec::new() };
        assert(r@ =~= Seq::<Seq<T>>::empty());
        r
    }

    /// **No rows**, with room for `rows` rows and `items` items in total before the buffers grow.
    pub fn with_capacity(rows: usize, items: usize) -> (r: Self)
        ensures
            r@ == Seq::<Seq<T>>::empty(),
    {
        let r = Ragged {
            offsets: Vec::with_capacity(
                if rows < usize::MAX {
                    rows + 1
                } else {
                    rows
                },
            ),
            data: Vec::with_capacity(items),
        };
        assert(r@ =~= Seq::<Seq<T>>::empty());
        r
    }

    /// The number of rows.
    pub fn rows(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        let n = self.offsets.len();
        if n == 0 {
            0
        } else {
            n - 1
        }
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> (b: bool)
        ensures
            b == (self@.len() == 0),
    {
        self.rows() == 0
    }

    /// **Row `i`**, one contiguous slice.
    pub fn row(&self, i: usize) -> (s: &[T])
        requires
            i < self@.len(),
        ensures
            s@ == self@[i as int],
    {
        proof {
            use_type_invariant(self);
            lemma_ragged_row(self.offsets@, self.data@, i as int);
            assert(self.offsets@.len() == self.offsets.len());
        }
        slice_subrange(self.data.as_slice(), self.offsets[i], self.offsets[i + 1])
    }

    /// The items of all rows, one row after the other.
    pub closed spec fn flat(&self) -> Seq<T> {
        self.data@
    }

    /// The index of row `i`'s first item among them.
    pub closed spec fn begin(&self, i: int) -> int {
        self.offsets@[i] as int
    }

    /// **The items of all rows**, one row after the other. A caller that keeps something for each
    /// item can store it in the same order, and [`Ragged::span`] finds a row there.
    pub fn items(&self) -> (s: &[T])
        ensures
            s@ == self.flat(),
    {
        self.data.as_slice()
    }

    /// The range of row `i` among all items: the index of its first item, and one past that of its
    /// last.
    pub fn span(&self, i: usize) -> (r: (usize, usize))
        requires
            i < self@.len(),
        ensures
            r.0 == self.begin(i as int) && r.0 <= r.1 <= self.flat().len(),
            self@[i as int] == self.flat().subrange(r.0 as int, r.1 as int),
    {
        proof {
            use_type_invariant(self);
            lemma_ragged_row(self.offsets@, self.data@, i as int);
            assert(self.offsets@.len() == self.offsets.len());
        }
        (self.offsets[i], self.offsets[i + 1])
    }

    /// **The shared view** of every row.
    pub fn as_ref(&self) -> (r: RaggedRef<'_, T>)
        ensures
            r@ == self@,
    {
        proof {
            use_type_invariant(self);
        }
        RaggedRef { offsets: self.offsets.as_slice(), data: self.data.as_slice() }
    }

    /// Move both buffers out, leaving the empty value, with the leading offset in place; a growing
    /// operation then works on them as plain locals.
    fn take_parts(&mut self) -> (r: (Vec<usize>, Vec<T>))
        ensures
            ragged_fits(r.0@, r.1@),
            r.0@.len() > 0,
            ragged_view(r.0@, r.1@) == old(self)@,
    {
        let mut parts = Ragged { offsets: Vec::new(), data: Vec::new() };
        core::mem::swap(self, &mut parts);
        proof {
            use_type_invariant(&parts);
            lemma_ragged_started(parts.offsets@, parts.data@);
        }
        let mut offsets = parts.offsets;
        let data = parts.data;
        let n = offsets.len();
        if n == 0 {
            offsets.push(0);
            assert(offsets@ =~= seq![0usize]);
        }
        (offsets, data)
    }

    /// **Drop every row**, keeping both buffers' capacity.
    pub fn clear(&mut self)
        ensures
            final(self)@ == Seq::<Seq<T>>::empty(),
    {
        let (mut offsets, mut data) = self.take_parts();
        offsets.clear();
        data.clear();
        *self = Ragged { offsets, data };
        assert(self@ =~= Seq::<Seq<T>>::empty());
    }

    /// **Start a new empty row**; [`Ragged::push_item`] then extends it.
    pub fn open_row(&mut self)
        ensures
            final(self)@ == old(self)@.push(Seq::<T>::empty()),
    {
        let (mut offsets, data) = self.take_parts();
        let end = data.len();
        proof {
            lemma_ragged_push_row(offsets@, data@, Seq::<T>::empty());
            assert(data@ + Seq::<T>::empty() =~= data@);
        }
        offsets.push(end);
        *self = Ragged { offsets, data };
    }

    /// **Append `x` to the last row**, which must exist ([`Ragged::open_row`] starts one).
    pub fn push_item(&mut self, x: T)
        requires
            old(self)@.len() > 0,
        ensures
            final(self)@ == old(self)@.update(
                old(self)@.len() - 1,
                old(self)@[old(self)@.len() - 1].push(x),
            ),
    {
        let (mut offsets, mut data) = self.take_parts();
        let ghost o0 = offsets@;
        let ghost d0 = data@;
        data.push(x);
        let end = data.len();
        proof {
            lemma_ragged_push_item(o0, d0, x);
        }
        let last = offsets.len() - 1;
        offsets[last] = end;
        *self = Ragged { offsets, data };
    }

    /// **Append `row` as a new last row**, moving its items in: for items that are not `Copy`.
    pub fn append_row(&mut self, mut row: Vec<T>)
        ensures
            final(self)@ == old(self)@.push(row@),
    {
        self.move_row(&mut row);
    }

    /// **Append the items of `row` as a new last row**, moving them in, and leave `row` empty with
    /// its capacity. Use it with one buffer that is filled with each row in turn.
    pub fn move_row(&mut self, row: &mut Vec<T>)
        ensures
            final(self)@ == old(self)@.push(old(row)@),
            final(row)@.len() == 0,
    {
        let (mut offsets, mut data) = self.take_parts();
        let ghost d0 = data@;
        let ghost items = row@;
        data.append(row);
        let end = data.len();
        proof {
            assert(data@ =~= d0 + items);
            lemma_ragged_push_row(offsets@, d0, items);
        }
        offsets.push(end);
        *self = Ragged { offsets, data };
    }
}

impl<T: Copy> Ragged<T> {
    /// **Append `row` as a new last row.**
    pub fn push_row(&mut self, row: &[T])
        ensures
            final(self)@ == old(self)@.push(row@),
    {
        let (mut offsets, mut data) = self.take_parts();
        let ghost d0 = data@;
        let start = data.len();
        // Two bulk copies (memcpy speed) instead of one verified push per item. vstd specifies
        // `extend_from_slice` only up to `cloned` for a generic `T`, so it fixes the length and
        // keeps the old items; `copy_from_slice` (exact for `T: Copy`) then writes the new tail.
        data.extend_from_slice(row);
        {
            let (_old, tail) = data.as_mut_slice().split_at_mut(start);
            tail.copy_from_slice(row);
        }
        let end = data.len();
        proof {
            assert(data@ =~= d0 + row@);
            lemma_ragged_push_row(offsets@, d0, row@);
        }
        offsets.push(end);
        *self = Ragged { offsets, data };
    }

    /// **The rows `rows`**, copied into one item buffer.
    pub fn from_rows(rows: &[&[T]]) -> (r: Self)
        ensures
            r@ == Seq::new(rows@.len(), |i: int| rows@[i]@),
    {
        let mut r = Self::with_capacity(rows.len(), 0);
        let mut i: usize = 0;
        while i < rows.len()
            invariant
                i <= rows@.len(),
                r@ == Seq::new(i as nat, |k: int| rows@[k]@),
            decreases rows@.len() - i,
        {
            r.push_row(rows[i]);
            i += 1;
            assert(r@ =~= Seq::new(i as nat, |k: int| rows@[k]@));
        }
        r
    }
}

impl<'a, T> RaggedRef<'a, T> {
    /// The offsets frame the rows inside the items.
    #[verifier::type_invariant]
    spec fn inv(self) -> bool {
        ragged_fits(self.offsets@, self.data@)
    }

    /// The number of rows.
    pub fn rows(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        let n = self.offsets.len();
        if n == 0 {
            0
        } else {
            n - 1
        }
    }

    /// Whether there are no rows.
    pub fn is_empty(&self) -> (b: bool)
        ensures
            b == (self@.len() == 0),
    {
        self.rows() == 0
    }

    /// **Row `i`**, one contiguous slice borrowed for the view's whole lifetime.
    pub fn row(&self, i: usize) -> (s: &'a [T])
        requires
            i < self@.len(),
        ensures
            s@ == self@[i as int],
    {
        proof {
            use_type_invariant(self);
            lemma_ragged_row(self.offsets@, self.data@, i as int);
            assert(self.offsets@.len() == self.offsets.len());
        }
        slice_subrange(self.data, self.offsets[i], self.offsets[i + 1])
    }

    /// **Row `i`**, or `None` past the end: for plain Rust, where nothing checks the precondition
    /// of [`RaggedRef::row`].
    fn get_row(&self, i: usize) -> (s: Option<&'a [T]>)
        ensures
            s matches Some(row) ==> i < self@.len() && row@ == self@[i as int],
            s is None <==> i >= self@.len(),
    {
        if i < self.rows() {
            Some(self.row(i))
        } else {
            None
        }
    }
}

/// **A copy with the same row lengths, each item a clone of the original's**: both buffers are
/// cloned.
impl<T: Clone> Clone for Ragged<T> {
    fn clone(&self) -> (r: Self)
        ensures
            r@.len() == self@.len(),
            forall|i: int| 0 <= i < self@.len() ==> (#[trigger] r@[i]).len() == self@[i].len(),
            forall|i: int, j: int|
                0 <= i < self@.len() && 0 <= j < self@[i].len() ==> cloned(
                    self@[i][j],
                    #[trigger] r@[i][j],
                ),
    {
        proof {
            use_type_invariant(self);
        }
        let offsets = self.offsets.clone();
        let data = self.data.clone();
        assert(offsets@ =~= self.offsets@);
        let r = Ragged { offsets, data };
        assert forall|i: int| 0 <= i < self@.len() implies {
            &&& (#[trigger] r@[i]).len() == self@[i].len()
            &&& forall|j: int| 0 <= j < self@[i].len() ==> cloned(self@[i][j], #[trigger] r@[i][j])
        } by {
            lemma_ragged_row(self.offsets@, self.data@, i);
            lemma_ragged_row(r.offsets@, r.data@, i);
        }
        r
    }
}

} // verus!
impl<T: core::fmt::Debug> core::fmt::Debug for RaggedRef<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<T: core::fmt::Debug> core::fmt::Debug for Ragged<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        self.as_ref().fmt(f)
    }
}

impl<'a, T> RaggedRef<'a, T> {
    /// **Every row in order**, each one contiguous slice.
    pub fn iter(self) -> impl Iterator<Item = &'a [T]> {
        (0..self.rows()).map_while(move |i| self.get_row(i))
    }
}

impl<T> Ragged<T> {
    /// **Every row in order**, each one contiguous slice.
    pub fn iter(&self) -> impl Iterator<Item = &[T]> {
        self.as_ref().iter()
    }
}

/// Rows collected in order, each copied through the verified producer [`Ragged::push_row`].
impl<T: Copy, R: AsRef<[T]>> FromIterator<R> for Ragged<T> {
    fn from_iter<I: IntoIterator<Item = R>>(rows: I) -> Self {
        let mut r = Ragged::new();
        for row in rows {
            r.push_row(row.as_ref());
        }
        r
    }
}

/// Equal when the rows are equal, row by row (the views are equal).
impl<T: PartialEq> PartialEq for RaggedRef<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.rows() == other.rows() && self.iter().zip(other.iter()).all(|(a, b)| a == b)
    }
}

impl<T: Eq> Eq for RaggedRef<'_, T> {}

/// Equal when the rows are equal, row by row (the views are equal).
impl<T: PartialEq> PartialEq for Ragged<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_ref() == other.as_ref()
    }
}

impl<T: Eq> Eq for Ragged<T> {}

#[cfg(test)]
mod tests {
    use super::Ragged;

    #[test]
    fn from_rows_copies_each_row() {
        let r = Ragged::from_rows(&[&[1u8, 2][..], &[], &[3]]);
        assert_eq!(format!("{r:?}"), "[[1, 2], [], [3]]");
    }

    #[test]
    fn rows_build_and_read_back() {
        let mut r = Ragged::new();
        r.push_row(&[1u64, 2, 3]);
        r.push_row(&[]);
        r.open_row();
        r.push_item(7);
        r.push_item(8);
        assert_eq!(r.rows(), 3);
        assert_eq!(
            (r.row(0), r.row(1), r.row(2)),
            (&[1u64, 2, 3][..], &[][..], &[7u64, 8][..])
        );
        let v = r.as_ref();
        let w = v;
        assert_eq!((v.rows(), w.row(2)), (3, &[7u64, 8][..]));
        assert_eq!(format!("{r:?}"), "[[1, 2, 3], [], [7, 8]]");
    }

    #[test]
    fn clone_and_eq_compare_rows() {
        let r = Ragged::from_rows(&[&[1u8, 2][..], &[], &[3]]);
        let c = r.clone();
        assert_eq!(c, r);
        assert_eq!(c.iter().collect::<Vec<_>>(), [&[1u8, 2][..], &[], &[3]]);
        assert_eq!(
            [vec![1u8, 2], vec![], vec![3]]
                .into_iter()
                .collect::<Ragged<u8>>(),
            r
        );
        // Negative control: the same items split into other rows are a different list.
        assert_ne!(Ragged::from_rows(&[&[1u8][..], &[2], &[3]]), r);
        assert_ne!(Ragged::from_rows(&[&[1u8, 2][..], &[3]]), r);
    }

    /// One buffer serves all rows: each row is moved out of it, and it keeps its capacity.
    #[test]
    fn a_buffer_is_taken_row_by_row() {
        let mut r = Ragged::with_capacity(3, 3);
        let mut ws = Vec::with_capacity(2);
        let at = ws.as_ptr();
        for row in [&[1i64, 2][..], &[], &[3]] {
            ws.extend_from_slice(row);
            r.move_row(&mut ws);
            assert!(ws.is_empty() && ws.capacity() == 2 && ws.as_ptr() == at);
        }
        assert_eq!(r, Ragged::from_rows(&[&[1, 2][..], &[], &[3]]));
    }

    /// Negative control: clearing drops every row, and rows pushed afterwards carry no stale items.
    #[test]
    fn negative_control_clear_leaves_no_stale_items() {
        let mut r = Ragged::with_capacity(2, 8);
        r.push_row(&[5u8, 6, 7]);
        r.clear();
        assert!(r.is_empty());
        r.open_row();
        r.push_item(1);
        assert_eq!(r.row(0), [1]);
        assert_eq!(r.rows(), 1);
    }

    /// Negative control: a row past the end is refused (verified callers prove it never happens).
    #[test]
    #[should_panic]
    fn negative_control_row_past_the_end_panics() {
        let mut r = Ragged::new();
        r.push_row(&[1u8]);
        let _ = r.row(1);
    }
}
