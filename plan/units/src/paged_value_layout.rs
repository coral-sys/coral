//! **Where the cached positions of a value lie in a page, and when two values share no byte.** Each
//! value that a page keeps has `pr` cached positions of its own there: `ne` elements of `w` bytes,
//! `rb` bytes from one cached position to the next. The width of an element is the value's own, and
//! so is how many cached positions it has: a value kept once for a block of positions has fewer
//! cached positions in a page than one that every position has.
//!
//! Two layouts are taken (`layouts_apart`): all cached positions of the one value before those of
//! the other, or the two side by side in each cached position, one after the other in one stride. A
//! write into a page is good beside a kept value if it stores that value's own cached positions,
//! whole, or lies apart from it (`write_place_ok`): with one start and another width it is neither.
//!
//! The rule stands here once. `page_out` takes from it that the cached positions of an output fit
//! their page; that two outputs of one unit lie apart is the overlap rule's to show (`unit_pairs`),
//! not this one's. In `coral-plan-dataflow`, `kept_cache_writes` (a write against every kept cache)
//! and `kept_cells_places` (every two kept values) ask it.
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_cell_in_rows, lemma_row_gap, lemma_scaled_least};
use vstd::prelude::*;

verus! {

/// The cached positions of one value in a page.
pub ghost struct PagedValueLayout {
    /// Bytes an element. Two values of a page may differ in it.
    pub w: int,
    /// Where cached position 0 starts.
    pub base: int,
    /// Bytes from one cached position to the next.
    pub rb: int,
    /// Elements a cached position.
    pub ne: int,
    /// Cached positions a page.
    pub pr: int,
}

/// Where the last cached position ends.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn value_end(v: PagedValueLayout) -> int {
    v.base + v.rb * (v.pr - 1) + v.ne * v.w
}

/// A cached position's elements fit its bytes, and all cached positions fit the page of `pb` bytes.
/// The last cached position counts, not its whole stride: after it another value may stand.
// verus-lint: allow(no-new-open-spec): the numbers of one value
pub open spec fn value_fits_page(pb: int, v: PagedValueLayout) -> bool {
    0 < v.w && 0 < v.pr && 0 <= v.ne && v.ne * v.w <= v.rb && 0 <= v.base && value_end(v) <= pb
}

/// `u` lies after `v` in each cached position, in one stride.
// verus-lint: allow(no-new-open-spec): three comparisons
pub open spec fn values_side_by_side(v: PagedValueLayout, u: PagedValueLayout) -> bool {
    v.rb == u.rb && v.base + v.ne * v.w <= u.base && u.base + u.ne * u.w <= v.base + v.rb
}

/// **The two values share no byte**: one after the other in the page, or side by side in each
/// cached position.
// verus-lint: allow(no-new-open-spec): the four orders of two values
pub open spec fn layouts_apart(v: PagedValueLayout, u: PagedValueLayout) -> bool {
    value_end(v) <= u.base || value_end(u) <= v.base || values_side_by_side(v, u)
        || values_side_by_side(u, v)
}

/// **A write of the cached positions `u` beside the kept value `v`**: both fit the page, and the
/// write is the value's own cached positions, whole, or lies apart from it. `same`: the write's
/// page number is the value's.
// verus-lint: allow(no-new-open-spec): the rule that three checks ask
pub open spec fn write_place_ok(
    pb: int,
    v: PagedValueLayout,
    u: PagedValueLayout,
    same: bool,
) -> bool {
    value_fits_page(pb, v) && value_fits_page(pb, u) && ((same && u == v) || layouts_apart(v, u))
}

/// The first byte of element `a.2` in cached position `a.1` of page `a.0`.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn element_at(pb: int, v: PagedValueLayout, a: (int, int, int)) -> int {
    pb * a.0 + (v.base + v.rb * a.1 + v.w * a.2)
}

/// Cached position `a.1` and element `a.2` are there.
// verus-lint: allow(no-new-open-spec): two ranges
pub open spec fn element_there(v: PagedValueLayout, a: (int, int, int)) -> bool {
    0 <= a.1 < v.pr && 0 <= a.2 < v.ne
}

/// An element lies in its cached position, and its cached position before the end of the last.
proof fn lemma_element_in(pb: int, v: PagedValueLayout, a: (int, int, int))
    requires
        value_fits_page(pb, v) && element_there(v, a),
    ensures
        0 <= v.w * a.2 && v.w * a.2 + v.w <= v.ne * v.w,
        0 <= v.rb * a.1 && v.rb * a.1 <= v.rb * (v.pr - 1),
{
    lemma_cell_in_rows(v.w, v.ne, v.ne * v.w, 1, a.2, 0);
    lemma_cell_in_rows(v.w, v.ne, v.rb, v.pr, a.2, a.1);
    lemma_scaled_least(v.rb, v.pr - 1, a.1, v.pr - 1);
}

/// **Pages and cached positions in their order**: the stride of an earlier cached position ends
/// where the next starts, or before a later one, and so does an earlier page.
proof fn lemma_strides_order(pb: int, v: PagedValueLayout, a: (int, int), b: (int, int))
    requires
        value_fits_page(pb, v) && 0 < v.ne,
    ensures
        a.0 < b.0 ==> pb * a.0 + pb <= pb * b.0,
        a.1 < b.1 ==> v.rb * a.1 + v.rb <= v.rb * b.1,
{
    lemma_element_in(pb, v, (a.0, 0, 0));
    if a.0 < b.0 {
        lemma_scaled_least(pb, b.0, a.0 + 1, b.0);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(pb, a.0, 1);
    }
    if a.1 < b.1 {
        lemma_scaled_least(v.rb, b.1, a.1 + 1, b.1);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(v.rb, a.1, 1);
    }
}

/// **An element of each of two values that lie apart: they share no byte**, whichever pages and
/// cached positions they are in.
pub proof fn lemma_page_elements_apart(
    pb: int,
    v: PagedValueLayout,
    u: PagedValueLayout,
    a: (int, int, int),
    b: (int, int, int),
)
    requires
        value_fits_page(pb, v) && value_fits_page(pb, u) && layouts_apart(v, u),
        element_there(v, a) && element_there(u, b),
    ensures
        element_at(pb, v, a) + v.w <= element_at(pb, u, b) || element_at(pb, u, b) + u.w
            <= element_at(pb, v, a),
{
    lemma_element_in(pb, v, a);
    lemma_element_in(pb, u, b);
    let (p, q) = (v.base + v.rb * a.1 + v.w * a.2, u.base + u.rb * b.1 + u.w * b.2);
    lemma_strides_order(pb, v, (a.0, a.1), (b.0, b.1));
    lemma_strides_order(pb, v, (b.0, b.1), (a.0, a.1));
    assert(p + v.w <= q || q + u.w <= p);
    lemma_row_gap(pb, (v.w, u.w), (a.0, p), (b.0, q));
}

/// **Two elements of one value in different cached positions, or in cached positions of different
/// pages, share no byte.**
pub proof fn lemma_cached_positions_apart(
    pb: int,
    v: PagedValueLayout,
    a: (int, int, int),
    b: (int, int, int),
)
    requires
        value_fits_page(pb, v) && element_there(v, a) && element_there(v, b),
        a.0 != b.0 || a.1 != b.1,
    ensures
        element_at(pb, v, a) + v.w <= element_at(pb, v, b) || element_at(pb, v, b) + v.w
            <= element_at(pb, v, a),
{
    lemma_element_in(pb, v, a);
    lemma_element_in(pb, v, b);
    if a.0 == b.0 {
        lemma_row_gap(v.rb, (v.w, v.w), (a.1, v.w * a.2), (b.1, v.w * b.2));
    } else {
        lemma_row_gap(
            pb,
            (v.w, v.w),
            (a.0, v.base + v.rb * a.1 + v.w * a.2),
            (b.0, v.base + v.rb * b.1 + v.w * b.2),
        );
    }
}

/// `a * b` for `0 <= a <= 2^31` and `0 <= b < 2^63`, in i128.
fn multiply_bounded(a: i128, b: i128) -> (r: i128)
    requires
        0 <= a <= 0x8000_0000,
        0 <= b <= 0x8000_0000_0000_0000,
    ensures
        r == a * b,
        0 <= r <= 0x8000_0000 * 0x8000_0000_0000_0000,
{
    proof {
        vstd::arithmetic::mul::lemma_mul_upper_bound(
            a as int,
            0x8000_0000,
            b as int,
            0x8000_0000_0000_0000,
        );
        vstd::arithmetic::mul::lemma_mul_nonnegative(a as int, b as int);
    }
    a * b
}

/// The cached positions of one value as plan numbers; `base` may be a sum of three.
pub struct PagedValueLayoutData {
    /// Bytes an element.
    pub w: i128,
    /// Where cached position 0 starts.
    pub base: i128,
    /// Bytes from one cached position to the next.
    pub rb: i64,
    /// Elements a cached position.
    pub ne: i64,
    /// Cached positions a page.
    pub pr: i64,
}

impl PagedValueLayoutData {
    /// The cached positions that the numbers are.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the data
    pub open spec fn den(self) -> PagedValueLayout {
        PagedValueLayout {
            w: self.w as int,
            base: self.base as int,
            rb: self.rb as int,
            ne: self.ne as int,
            pr: self.pr as int,
        }
    }

    /// `value_fits_page`: where the last cached position ends, if the cached positions fit the
    /// page.
    pub fn find_rows_end(&self, pb: i64) -> (r: Option<i128>)
        ensures
            r matches Some(e) ==> value_fits_page(pb as int, self.den()) && e == value_end(
                self.den(),
            ),
            r is Some ==> self.w <= 0x8000_0000 && self.ne <= 0x8000_0000 && self.base <= pb,
    {
        if self.w <= 0 || self.w > 0x8000_0000 || self.pr <= 0 || self.pr > 0x8000_0000 || self.ne
            < 0 || self.ne > 0x8000_0000 || self.rb < 0 || self.base < 0 || self.base > pb as i128 {
            return None;
        }
        let (size, before) = (
            multiply_bounded(self.ne as i128, self.w),
            multiply_bounded(self.pr as i128 - 1, self.rb as i128),
        );
        proof {
            vstd::arithmetic::mul::lemma_mul_is_commutative(self.pr as int - 1, self.rb as int);
        }
        let end = self.base + before + size;
        if size <= self.rb as i128 && end <= pb as i128 {
            Some(end)
        } else {
            None
        }
    }

    /// `values_side_by_side`: `u` after `self` in each cached position.
    fn check_rows_beside(&self, u: &PagedValueLayoutData) -> (r: bool)
        requires
            0 < self.w <= 0x8000_0000 && 0 < u.w <= 0x8000_0000 && 0 <= self.ne <= 0x8000_0000 && 0
                <= u.ne <= 0x8000_0000,
            0 <= self.base <= i64::MAX && 0 <= u.base <= i64::MAX,
        ensures
            r ==> values_side_by_side(self.den(), u.den()),
    {
        self.rb == u.rb && self.base + multiply_bounded(self.ne as i128, self.w) <= u.base && u.base
            + multiply_bounded(u.ne as i128, u.w) <= self.base + self.rb as i128
    }
}

/// `layouts_apart` with `value_fits_page` of both, soundly, in pages of `pb` bytes.
pub fn layouts_apart_x(pb: i64, v: &PagedValueLayoutData, u: &PagedValueLayoutData) -> (r: bool)
    ensures
        r ==> value_fits_page(pb as int, v.den()) && value_fits_page(pb as int, u.den())
            && layouts_apart(v.den(), u.den()),
{
    let (e, f) = match (v.find_rows_end(pb), u.find_rows_end(pb)) {
        (Some(e), Some(f)) => (e, f),
        _ => return false,
    };
    e <= u.base || f <= v.base || v.check_rows_beside(u) || u.check_rows_beside(v)
}

/// **The cached positions of one value in their order**: a cached position of an earlier page, or
/// an earlier cached position of the same page, ends before the other starts.
pub proof fn lemma_cached_positions_order(
    pb: int,
    v: PagedValueLayout,
    a: (int, int),
    b: (int, int),
)
    requires
        value_fits_page(pb, v) && 0 < v.ne,
        0 <= a.1 < v.pr && 0 <= b.1 < v.pr,
        a.0 < b.0 || (a.0 == b.0 && a.1 < b.1),
    ensures
        pb * a.0 + v.rb * a.1 + v.ne * v.w <= pb * b.0 + v.rb * b.1,
{
    lemma_element_in(pb, v, (a.0, a.1, 0));
    lemma_element_in(pb, v, (b.0, b.1, 0));
    lemma_strides_order(pb, v, a, b);
}

/// **Cached position `r` of `v` in page `p` and cached position `s` of `u` in page `q` share no
/// byte**, if the two values lie apart.
pub proof fn lemma_values_apart_in_pages(
    pb: int,
    v: PagedValueLayout,
    u: PagedValueLayout,
    a: (int, int),
    b: (int, int),
)
    requires
        value_fits_page(pb, v) && value_fits_page(pb, u) && layouts_apart(v, u),
        0 <= a.1 < v.pr && 0 <= b.1 < u.pr && 0 < v.ne && 0 < u.ne,
    ensures
        ({
            let (p, q) = (pb * a.0 + (v.base + v.rb * a.1), pb * b.0 + (u.base + u.rb * b.1));
            p + v.ne * v.w <= q || q + u.ne * u.w <= p
        }),
{
    lemma_element_in(pb, v, (a.0, a.1, 0));
    lemma_element_in(pb, u, (b.0, b.1, 0));
    lemma_strides_order(pb, v, a, b);
    lemma_strides_order(pb, v, b, a);
}

/// `write_place_ok`, soundly.
pub fn check_write_place(
    pb: i64,
    v: &PagedValueLayoutData,
    u: &PagedValueLayoutData,
    same: bool,
) -> (r: bool)
    ensures
        r ==> write_place_ok(pb as int, v.den(), u.den(), same),
{
    let one = same && u.w == v.w && u.base == v.base && u.rb == v.rb && u.ne == v.ne && u.pr
        == v.pr;
    (one && v.find_rows_end(pb).is_some()) || layouts_apart_x(pb, v, u)
}

} // verus!
