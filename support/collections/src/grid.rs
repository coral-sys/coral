//! **[`Grid`]**: a `rows x cols` table stored as one flat row-major `Vec`, and its borrowed views
//! [`GridRef`] (shared, `Copy`) and [`GridMut`] (exclusive).
//!
//! All three view as `Seq<Seq<T>>`: `rows` rows of exactly `cols` items, item `(r, c)` at flat
//! index `r * cols + c`. The shape is part of the type, so a table cannot hold rows of different
//! widths and a row is one contiguous slice. Functions read through a [`GridRef`] parameter, never
//! `&Grid`, so a caller can pass any flat buffer of the right size, not only an owned table. A
//! function that writes a whole caller-owned table takes `&mut Grid<T>`; one that writes a caller's
//! flat `&mut [T]` buffer as a table takes a [`GridMut`] over it. [`Grid::filled`] allocates once;
//! nothing else allocates.
//!
//! The view is a closed spec fn; [`group_grid_laws`] states its shape (row count and row width) for
//! each of the three types, so a client reads the shape off `g@` without opening the definition.
use vstd::prelude::*;
use vstd::slice::slice_subrange;

#[cfg(verus_keep_ghost)]
use crate::row_major::{lemma_cell_unique, lemma_row_inside};

verus! {

/// **The rows of a flat row-major buffer**: `rows` rows of `cols` items, item `(r, c)` at
/// `r * cols + c`.
pub closed spec fn grid_view<T>(data: Seq<T>, rows: nat, cols: nat) -> Seq<Seq<T>> {
    Seq::new(rows, |r: int| Seq::new(cols, |c: int| data[r * cols + c]))
}

/// The flat buffer backs every cell, and every flat index fits in a `usize`.
spec fn grid_fits<T>(data: Seq<T>, rows: usize, cols: usize) -> bool {
    &&& data.len() == rows as int * cols as int
    &&& rows as int * cols as int <= usize::MAX
}

/// Cell `(r, c)` of the view is flat item `r * cols + c`, and that index lies inside a buffer that
/// fits.
proof fn lemma_grid_cell<T>(data: Seq<T>, rows: usize, cols: usize, r: int, c: int)
    requires
        grid_fits(data, rows, cols),
        0 <= r < rows,
        0 <= c < cols,
    ensures
        0 <= r * cols + c < data.len(),
        grid_view(data, rows as nat, cols as nat)[r][c] == data[r * cols + c],
{
    lemma_row_inside(r, rows as int, cols as int);
}

/// Row `r` of the view is the flat subrange `[r * cols, r * cols + cols)`.
proof fn lemma_grid_row<T>(data: Seq<T>, rows: usize, cols: usize, r: int)
    requires
        grid_fits(data, rows, cols),
        0 <= r < rows,
    ensures
        0 <= r * cols,
        r * cols + cols <= data.len(),
        grid_view(data, rows as nat, cols as nat)[r] == data.subrange(r * cols, r * cols + cols),
{
    lemma_row_inside(r, rows as int, cols as int);
    assert(grid_view(data, rows as nat, cols as nat)[r] =~= data.subrange(
        r * cols,
        r * cols + cols,
    ));
}

/// Writing flat item `r * cols + c` updates exactly cell `(r, c)` of the view.
proof fn lemma_grid_set<T>(data: Seq<T>, rows: usize, cols: usize, r: int, c: int, x: T)
    requires
        grid_fits(data, rows, cols),
        0 <= r < rows,
        0 <= c < cols,
    ensures
        0 <= r * cols + c < data.len(),
        grid_view(data.update(r * cols + c, x), rows as nat, cols as nat) == grid_view(
            data,
            rows as nat,
            cols as nat,
        ).update(r, grid_view(data, rows as nat, cols as nat)[r].update(c, x)),
{
    lemma_row_inside(r, rows as int, cols as int);
    let v0 = grid_view(data, rows as nat, cols as nat);
    let v1 = grid_view(data.update(r * cols + c, x), rows as nat, cols as nat);
    let want = v0.update(r, v0[r].update(c, x));
    assert forall|i: int| 0 <= i < rows implies #[trigger] v1[i] =~= want[i] by {
        assert forall|j: int| 0 <= j < cols implies #[trigger] v1[i][j] == want[i][j] by {
            lemma_row_inside(i, rows as int, cols as int);
            if i * cols + j == r * cols + c {
                lemma_cell_unique(i, j, r, c, cols as int);
            }
        }
    }
    assert(v1 =~= want);
}

/// **An owned `rows x cols` table**, one flat row-major `Vec`.
///
/// The fields are private, so the buffer cannot be resized out from under the shape:
///
/// ```compile_fail,E0616
/// use coral_collections::grid::Grid;
/// let mut g = Grid::filled(2, 3, 0u64);
/// g.rows = 5;
/// ```
pub struct Grid<T> {
    data: Vec<T>,
    rows: usize,
    cols: usize,
}

/// **A shared view of a `rows x cols` row-major table**; `Copy`, so it is passed by value.
pub struct GridRef<'a, T> {
    data: &'a [T],
    rows: usize,
    cols: usize,
}

/// **An exclusive view of a `rows x cols` row-major table**: cells can be written, the shape cannot
/// change.
pub struct GridMut<'a, T> {
    data: &'a mut [T],
    rows: usize,
    cols: usize,
}

impl<T> View for Grid<T> {
    type V = Seq<Seq<T>>;

    closed spec fn view(&self) -> Seq<Seq<T>> {
        grid_view(self.data@, self.rows as nat, self.cols as nat)
    }
}

impl<'a, T> View for GridRef<'a, T> {
    type V = Seq<Seq<T>>;

    closed spec fn view(&self) -> Seq<Seq<T>> {
        grid_view(self.data@, self.rows as nat, self.cols as nat)
    }
}

impl<'a, T> View for GridMut<'a, T> {
    type V = Seq<Seq<T>>;

    closed spec fn view(&self) -> Seq<Seq<T>> {
        grid_view(self.data@, self.rows as nat, self.cols as nat)
    }
}

impl<'a, T> Clone for GridRef<'a, T> {
    fn clone(&self) -> (r: Self)
        ensures
            r@ == self@,
            r.cols_spec() == self.cols_spec(),
    {
        *self
    }
}

impl<'a, T> Copy for GridRef<'a, T> {

}

/// **The shape of an owned table**: `rows` rows, each `cols` wide, both machine words.
pub broadcast proof fn lemma_grid_shape<T>(g: Grid<T>)
    ensures
        #[trigger] g@.len() == g.rows_spec(),
        forall|r: int| 0 <= r < g.rows_spec() ==> #[trigger] g@[r].len() == g.cols_spec(),
        g.rows_spec() <= usize::MAX,
        g.cols_spec() <= usize::MAX,
{
}

/// **The shape of a shared view**: `rows` rows, each `cols` wide, both machine words.
pub broadcast proof fn lemma_grid_ref_shape<'a, T>(g: GridRef<'a, T>)
    ensures
        #[trigger] g@.len() == g.rows_spec(),
        forall|r: int| 0 <= r < g.rows_spec() ==> #[trigger] g@[r].len() == g.cols_spec(),
        g.rows_spec() <= usize::MAX,
        g.cols_spec() <= usize::MAX,
{
}

/// **The shape of an exclusive view**: `rows` rows, each `cols` wide, both machine words.
pub broadcast proof fn lemma_grid_mut_shape<'a, T>(g: GridMut<'a, T>)
    ensures
        #[trigger] g@.len() == g.rows_spec(),
        forall|r: int| 0 <= r < g.rows_spec() ==> #[trigger] g@[r].len() == g.cols_spec(),
        g.rows_spec() <= usize::MAX,
        g.cols_spec() <= usize::MAX,
{
}

/// **The shape laws of the three grid types.** Opt in with `broadcast use group_grid_laws;`.
#[allow(clippy::panic, reason = "plain cargo erases a broadcast group to a panicking stub")]
pub broadcast group group_grid_laws {
    lemma_grid_shape,
    lemma_grid_ref_shape,
    lemma_grid_mut_shape,
}

/// **A flat buffer read as a table** (what [`Grid::from_flat`] views): `rows` rows, row `r` the
/// flat items `[r * cols, r * cols + cols)`. A producer that appends whole rows to a flat `Vec`
/// proves its table with this.
pub proof fn lemma_grid_view_rows<T>(data: Seq<T>, rows: nat, cols: nat)
    requires
        data.len() == rows * cols,
    ensures
        grid_view(data, rows, cols).len() == rows,
        forall|r: int|
            0 <= r < rows ==> #[trigger] grid_view(data, rows, cols)[r] == data.subrange(
                r * cols,
                r * cols + cols,
            ),
{
    assert forall|r: int| 0 <= r < rows implies #[trigger] grid_view(data, rows, cols)[r]
        == data.subrange(r * cols, r * cols + cols) by {
        lemma_row_inside(r, rows as int, cols as int);
        assert(grid_view(data, rows, cols)[r] =~= data.subrange(r * cols, r * cols + cols));
    }
}

impl<T> Grid<T> {
    /// The flat buffer holds exactly `rows * cols` items.
    #[verifier::type_invariant]
    spec fn inv(self) -> bool {
        grid_fits(self.data@, self.rows, self.cols)
    }

    /// The number of rows.
    pub closed spec fn rows_spec(self) -> nat {
        self.rows as nat
    }

    /// The width of every row.
    pub closed spec fn cols_spec(self) -> nat {
        self.cols as nat
    }

    /// The number of rows.
    pub fn rows(&self) -> (n: usize)
        ensures
            n == self.rows_spec(),
    {
        self.rows
    }

    /// The width of every row.
    pub fn cols(&self) -> (n: usize)
        ensures
            n == self.cols_spec(),
    {
        self.cols
    }

    /// **Row `r`**, one contiguous slice of `cols` items.
    pub fn row(&self, r: usize) -> (s: &[T])
        requires
            r < self.rows_spec(),
        ensures
            s@ == self@[r as int],
    {
        proof {
            use_type_invariant(self);
            lemma_grid_row(self.data@, self.rows, self.cols, r as int);
        }
        slice_subrange(self.data.as_slice(), r * self.cols, r * self.cols + self.cols)
    }

    /// **The shared view** of the whole table.
    pub fn as_ref(&self) -> (g: GridRef<'_, T>)
        ensures
            g@ == self@,
            g.rows_spec() == self.rows_spec(),
            g.cols_spec() == self.cols_spec(),
    {
        proof {
            use_type_invariant(self);
        }
        GridRef { data: self.data.as_slice(), rows: self.rows, cols: self.cols }
    }
}

impl<T: Copy> Grid<T> {
    /// **A `rows x cols` table** with every cell set to `fill`; the one allocation.
    pub fn filled(rows: usize, cols: usize, fill: T) -> (g: Self)
        requires
            rows * cols <= usize::MAX,
        ensures
            g.rows_spec() == rows,
            g.cols_spec() == cols,
            g@ == Seq::new(rows as nat, |_r: int| Seq::new(cols as nat, |_c: int| fill)),
    {
        let n = rows * cols;
        let mut data: Vec<T> = Vec::with_capacity(n);
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == rows * cols,
                data@.len() == i,
                forall|j: int| 0 <= j < i ==> #[trigger] data@[j] == fill,
            decreases n - i,
        {
            data.push(fill);
            i += 1;
        }
        let g = Grid { data, rows, cols };
        proof {
            let want = Seq::new(rows as nat, |_r: int| Seq::new(cols as nat, |_c: int| fill));
            assert forall|r: int| 0 <= r < rows implies #[trigger] g@[r] =~= want[r] by {
                assert forall|c: int| 0 <= c < cols implies #[trigger] g@[r][c] == fill by {
                    lemma_grid_cell(g.data@, rows, cols, r, c);
                }
            }
            assert(g@ =~= want);
        }
        g
    }

    /// **A table read from a flat row-major buffer** of `rows * cols` items, or `None` when the
    /// length differs.
    pub fn from_flat(data: Vec<T>, rows: usize, cols: usize) -> (g: Option<Self>)
        ensures
            g is Some <==> data@.len() == rows * cols,
            g matches Some(g) ==> g.rows_spec() == rows && g.cols_spec() == cols && g@ == grid_view(
                data@,
                rows as nat,
                cols as nat,
            ),
    {
        let len = data.len();
        match rows.checked_mul(cols) {
            Some(n) if n == len => Some(Grid { data, rows, cols }),
            _ => None,
        }
    }

    /// **Cell `(r, c)`.**
    pub fn get(&self, r: usize, c: usize) -> (x: T)
        requires
            r < self.rows_spec(),
            c < self.cols_spec(),
        ensures
            x == self@[r as int][c as int],
    {
        proof {
            use_type_invariant(self);
            lemma_grid_cell(self.data@, self.rows, self.cols, r as int, c as int);
        }
        self.data[r * self.cols + c]
    }

    /// **Write cell `(r, c)`**; every other cell keeps its value.
    pub fn set(&mut self, r: usize, c: usize, x: T)
        requires
            r < old(self).rows_spec(),
            c < old(self).cols_spec(),
        ensures
            final(self)@ == old(self)@.update(r as int, old(self)@[r as int].update(c as int, x)),
            final(self).rows_spec() == old(self).rows_spec(),
            final(self).cols_spec() == old(self).cols_spec(),
        no_unwind
    {
        proof {
            use_type_invariant(&*self);
            lemma_grid_set(self.data@, self.rows, self.cols, r as int, c as int, x);
        }
        let i = r * self.cols + c;
        self.data[i] = x;
    }
}

impl<'a, T> GridRef<'a, T> {
    /// The slice holds exactly `rows * cols` items.
    #[verifier::type_invariant]
    spec fn inv(self) -> bool {
        grid_fits(self.data@, self.rows, self.cols)
    }

    /// The number of rows.
    pub closed spec fn rows_spec(self) -> nat {
        self.rows as nat
    }

    /// The width of every row.
    pub closed spec fn cols_spec(self) -> nat {
        self.cols as nat
    }

    /// **A view of a flat row-major slice** of `rows * cols` items, or `None` when the length
    /// differs.
    pub fn new(data: &'a [T], rows: usize, cols: usize) -> (g: Option<Self>)
        ensures
            g is Some <==> data@.len() == rows * cols,
            g matches Some(g) ==> g.rows_spec() == rows && g.cols_spec() == cols && g@ == grid_view(
                data@,
                rows as nat,
                cols as nat,
            ),
    {
        let len = data.len();
        match rows.checked_mul(cols) {
            Some(n) if n == len => Some(GridRef { data, rows, cols }),
            _ => None,
        }
    }

    /// The number of rows.
    pub fn rows(&self) -> (n: usize)
        ensures
            n == self.rows_spec(),
    {
        self.rows
    }

    /// The width of every row.
    pub fn cols(&self) -> (n: usize)
        ensures
            n == self.cols_spec(),
    {
        self.cols
    }

    /// **Row `r`**, one contiguous slice of `cols` items, borrowed for the view's whole lifetime.
    pub fn row(&self, r: usize) -> (s: &'a [T])
        requires
            r < self.rows_spec(),
        ensures
            s@ == self@[r as int],
    {
        proof {
            use_type_invariant(self);
            lemma_grid_row(self.data@, self.rows, self.cols, r as int);
        }
        slice_subrange(self.data, r * self.cols, r * self.cols + self.cols)
    }
}

impl<'a, T: Copy> GridRef<'a, T> {
    /// **Cell `(r, c)`.**
    pub fn get(&self, r: usize, c: usize) -> (x: T)
        requires
            r < self.rows_spec(),
            c < self.cols_spec(),
        ensures
            x == self@[r as int][c as int],
    {
        proof {
            use_type_invariant(self);
            lemma_grid_cell(self.data@, self.rows, self.cols, r as int, c as int);
        }
        self.data[r * self.cols + c]
    }
}

impl<'a, T> GridMut<'a, T> {
    /// The slice holds exactly `rows * cols` items.
    #[verifier::type_invariant]
    spec fn inv(self) -> bool {
        grid_fits(self.data@, self.rows, self.cols)
    }

    /// The number of rows.
    pub closed spec fn rows_spec(self) -> nat {
        self.rows as nat
    }

    /// The width of every row.
    pub closed spec fn cols_spec(self) -> nat {
        self.cols as nat
    }

    /// **An exclusive view of a flat row-major slice** of `rows * cols` items, or `None` when the
    /// length differs.
    pub fn new(data: &'a mut [T], rows: usize, cols: usize) -> (g: Option<Self>)
        ensures
            g is Some <==> old(data)@.len() == rows * cols,
            g matches Some(g) ==> g.rows_spec() == rows && g.cols_spec() == cols && g@ == grid_view(
                old(data)@,
                rows as nat,
                cols as nat,
            ),
    {
        let len = data.len();
        match rows.checked_mul(cols) {
            Some(n) if n == len => Some(GridMut { data, rows, cols }),
            _ => None,
        }
    }

    /// The number of rows.
    pub fn rows(&self) -> (n: usize)
        ensures
            n == self.rows_spec(),
    {
        self.rows
    }

    /// The width of every row.
    pub fn cols(&self) -> (n: usize)
        ensures
            n == self.cols_spec(),
    {
        self.cols
    }

    /// **Row `r`**, read-only.
    pub fn row(&self, r: usize) -> (s: &[T])
        requires
            r < self.rows_spec(),
        ensures
            s@ == self@[r as int],
    {
        proof {
            use_type_invariant(self);
            lemma_grid_row(self.data@, self.rows, self.cols, r as int);
        }
        slice_subrange(&*self.data, r * self.cols, r * self.cols + self.cols)
    }
}

impl<'a, T: Copy> GridMut<'a, T> {
    /// **Cell `(r, c)`.**
    pub fn get(&self, r: usize, c: usize) -> (x: T)
        requires
            r < self.rows_spec(),
            c < self.cols_spec(),
        ensures
            x == self@[r as int][c as int],
    {
        proof {
            use_type_invariant(self);
            lemma_grid_cell(self.data@, self.rows, self.cols, r as int, c as int);
        }
        self.data[r * self.cols + c]
    }

    /// **Write cell `(r, c)`**; every other cell keeps its value.
    pub fn set(&mut self, r: usize, c: usize, x: T)
        requires
            r < old(self).rows_spec(),
            c < old(self).cols_spec(),
        ensures
            final(self)@ == old(self)@.update(r as int, old(self)@[r as int].update(c as int, x)),
            final(self).rows_spec() == old(self).rows_spec(),
            final(self).cols_spec() == old(self).cols_spec(),
        no_unwind
    {
        proof {
            use_type_invariant(&*self);
            lemma_grid_set(self.data@, self.rows, self.cols, r as int, c as int, x);
        }
        let i = r * self.cols + c;
        self.data[i] = x;
    }
}

/// The shape laws fire from `g@` alone: a 2 x 3 table has two rows of width 3.
proof fn witness_grid_laws(g: Grid<u64>, v: GridRef<'_, u64>)
    requires
        g.rows_spec() == 2,
        g.cols_spec() == 3,
        v.rows_spec() == 4,
        v.cols_spec() == 1,
{
    broadcast use group_grid_laws;

    assert(g@.len() == 2);
    assert(g@[1].len() == 3);
    assert(v@.len() == 4);
    assert(v@[3].len() == 1);
}

} // verus!
impl<T: core::fmt::Debug> core::fmt::Debug for Grid<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Grid")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("data", &self.data)
            .finish()
    }
}

impl<T: core::fmt::Debug> core::fmt::Debug for GridRef<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GridRef")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("data", &self.data)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{Grid, GridMut, GridRef};

    #[test]
    fn cells_rows_and_views_agree() {
        let mut g = Grid::filled(2, 3, 0u32);
        g.set(1, 2, 7);
        g.set(0, 0, 1);
        assert_eq!(g.row(0), [1, 0, 0]);
        assert_eq!(g.row(1), [0, 0, 7]);
        let v = g.as_ref();
        let w = v;
        assert_eq!((v.rows(), w.cols(), w.get(1, 2)), (2, 3, 7));
        let mut flat = [0u32; 6];
        let mut m = GridMut::new(&mut flat, 3, 2).unwrap();
        m.set(2, 1, 9);
        assert_eq!(
            (m.row(2), m.get(2, 1), m.rows(), m.cols()),
            (&[0u32, 9][..], 9, 3, 2)
        );
        assert_eq!(flat, [0, 0, 0, 0, 0, 9]);
    }

    /// Negative control: a flat buffer of the wrong length is refused by every constructor.
    #[test]
    fn negative_control_wrong_length_is_refused() {
        assert!(Grid::from_flat(vec![0u8; 5], 2, 3).is_none());
        assert!(GridRef::new(&[0u8; 7], 2, 3).is_none());
        assert!(GridMut::new(&mut [0u8; 4], 2, 3).is_none());
        assert!(GridRef::new(&[0u8; 6], usize::MAX, 2).is_none());
        let g = Grid::from_flat(vec![1u8, 2, 3, 4, 5, 6], 3, 2);
        assert_eq!(g.map(|g| g.row(2).to_vec()), Some(vec![5, 6]));
    }

    /// Negative control: an index past the shape is refused (verified callers prove it never
    /// happens).
    #[test]
    #[should_panic]
    fn negative_control_row_past_the_end_panics() {
        let g = Grid::filled(2, 2, 0u8);
        let _ = g.row(2);
    }
}
