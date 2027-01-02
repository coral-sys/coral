//! **A stretch whose elements go in even steps** ([`evenly`]): the first byte in the buffer of the
//! element that a chip has at a place is a first byte, the chip's number times one step, and each
//! index times another. Who works with such places needs nothing else of the layout.
//!
//! Two layouts have no such steps and are refused. **Chips that share parts in groups**, as 8 chips
//! over 2 or 4 parts: there a chip's part is its number divided by the size of a group. And **a
//! buffer of several blocks**: a digit that counts blocks steps by a block's length, and this
//! module does not support that.
#[cfg(verus_keep_ghost)]
use super::buffer::{lemma_at, lemma_each};
#[cfg(verus_keep_ghost)]
use super::cell::{lemma_back, lemma_group, lemma_share};
#[cfg(verus_keep_ghost)]
use super::places::{lemma_inside, lemma_width};
use super::running::{begin_of, shape_of, width_of};
#[cfg(verus_keep_ghost)]
use super::steps::lemma_stepped;
#[cfg(verus_keep_ghost)]
use super::products::*;
use super::{CHIPS, StretchLayout, BufferLayout};
#[cfg(verus_keep_ghost)]
use super::*;
use vstd::prelude::*;

verus! {

/// How the elements of a stretch lie in the whole buffer, in bytes.
pub struct Even {
    /// The first byte of chip 0's first element.
    pub first: u64,
    /// From one index of each dimension to the next.
    pub steps: Vec<u64>,
    /// From one chip's element to the next chip's.
    pub chip_step: u64,
}

/// **The first byte in the buffer of the element that chip `c` has of stretch `k` at place `y`.**
#[verifier::opaque]
pub open(crate) spec fn byte_of(b: BufferLayout, k: int, c: int, y: Seq<int>) -> int {
    byte_in(b, k, wide(b.stretches@[k]) * cell_at(b.stretches@[k], c, y))
}

/// The lengths of a chip's array of stretch `k`.
pub closed spec fn shape_in(b: BufferLayout, k: int) -> Seq<u64> {
    shape(b.stretches@[k])
}

/// They are those of the stretch's layout, for the crate's other files.
pub(crate) proof fn lemma_shape_in(b: BufferLayout, k: int)
    ensures
        shape_in(b, k) == shape(b.stretches@[k]),
{
}

/// `y[0] s[0] + y[1] s[1] + ..`, of the first `n`.
pub closed spec fn sum_of(s: Seq<u64>, y: Seq<int>, n: int) -> int {
    stepped(ints(s), y, n)
}

/// **Each element of each chip lies there.**
#[verifier::opaque]
pub open spec fn goes_evenly(e: Even, b: BufferLayout, k: int) -> bool {
    &&& e.steps@.len() == shape_in(b, k).len()
    &&& forall|c: int, y: Seq<int>|
        0 <= c < CHIPS && inside(shape_in(b, k), y) ==> #[trigger] byte_of(b, k, c, y) == e.first
            + c * e.chip_step + sum_of(e.steps@, y, y.len() as int)
}

/// The sum, one term off.
pub proof fn lemma_sum_of(s: Seq<u64>, y: Seq<int>, n: int)
    requires
        0 <= n <= s.len(),
    ensures
        n == 0 ==> sum_of(s, y, n) == 0,
        0 < n ==> sum_of(s, y, n) == sum_of(s, y, n - 1) + y[n - 1] * s[n - 1],
{
}

/// The lengths of a chip's array of stretch `k`.
pub fn shape_at(b: &BufferLayout, k: usize) -> (r: Vec<u64>)
    requires
        all_fit(*b) && k < b.stretches@.len(),
    ensures
        r@ == shape_in(*b, k as int),
{
    proof {
        lemma_each(*b, k as int);
    }
    shape_of(&b.stretches[k])
}

/// How many indices the first dimension of a chip's array has; of a single number 1.
pub fn first_in(b: &BufferLayout, k: usize) -> (r: u64)
    requires
        all_fit(*b) && k < b.stretches@.len(),
    ensures
        r == if shape_in(*b, k as int).len() == 0 {
            1
        } else {
            shape_in(*b, k as int)[0] as int
        },
{
    proof {
        lemma_each(*b, k as int);
    }
    let all = shape_of(&b.stretches[k]);
    if all.is_empty() {
        1
    } else {
        all[0]
    }
}

/// By how much a number grows with one more in digit `k`, of the first `d` digits.
fn weight_in(s: &[u64], d: usize, k: usize) -> (r: Option<u64>)
    requires
        k < d <= s@.len(),
    ensures
        r matches Some(n) ==> n == weight(s@.take(d as int), k as int),
    decreases d,
{
    if k == d - 1 {
        return Some(1);
    }
    assert(s@.take(d as int).drop_last() =~= s@.take(d - 1));
    match weight_in(s, d - 1, k) {
        Some(before) => before.checked_mul(s[d - 1]),
        None => None,
    }
}

/// The bytes from one value of digit `i` to the next.
fn step_in(l: &StretchLayout, i: usize) -> (r: Option<u64>)
    requires
        i < l.digits@.len(),
    ensures
        r matches Some(n) ==> n == step_of(*l, i as int),
{
    let w = weight_in(l.digits.as_slice(), l.digits.len(), i)?;
    assert(l.digits@.take(l.digits@.len() as int) =~= l.digits@);
    let n = (width_of(l.element) as u64).checked_mul(w);
    assert(n matches Some(m) ==> m == step_of(*l, i as int));
    n
}

/// The bytes from one index of each dimension to the next.
fn steps_in(l: &StretchLayout) -> (r: Option<Vec<u64>>)
    requires
        fits(*l),
    ensures
        r matches Some(v) ==> ints(v@) == steps(*l),
{
    let mut all: Vec<u64> = Vec::with_capacity(l.array.len());
    while all.len() < l.array.len()
        invariant
            fits(*l) && all@.len() <= l.array@.len(),
            forall|g: int| 0 <= g < all@.len() ==> #[trigger] all@[g] == steps(*l)[g],
        decreases l.array@.len() - all@.len(),
    {
        let g = all.len();
        let step = match l.array[g] {
            Some(i) => {
                proof {
                    assert(stands(*l, g as int, i as int));
                    reveal(fits);
                }
                step_in(l, i)?
            },
            None => 0,
        };
        all.push(step);
    }
    assert(ints(all@) =~= steps(*l));
    Some(all)
}

/// One element, from the lemmas on a stretch and on a buffer.
proof fn lemma_element(e: Even, b: BufferLayout, k: int, c: int, y: Seq<int>)
    requires
        all_fit(b) && 0 <= k < b.stretches@.len() && b.blocks == 1,
        0 <= c < CHIPS && inside(shape_in(b, k), y),
        e.first == begins(b, k) && ints(e.steps@) == steps(b.stretches@[k]),
        ({
            let l = b.stretches@[k];
            let parts = l.digits@[l.chip as int];
            parts == CHIPS && e.chip_step == chip_step(l) || parts == 1 && e.chip_step == 0
        }),
    ensures
        byte_of(b, k, c, y) == e.first + c * e.chip_step + sum_of(e.steps@, y, y.len() as int),
{
    reveal(byte_of);
    let l = b.stretches@[k];
    lemma_each(b, k);
    lemma_back(l, c, y);
    lemma_width(l.element);
    lemma_inside(shape(l), y);
    let (w, n, m) = (wide(l), cell_at(l, c, y), wide(l) * cell_at(l, c, y));
    lemma_digit_below(n, cells(l), 0, w);
    assert(cells(l) / 1 == cells(l));
    lemma_at(b, k, 0, m);
    assert(0 * bytes_each(l, 1) + m == m && 0 * block_bytes(b) == 0);
    lemma_stepped(l, c, y);
    lemma_share(l, c);
    assert(0 * chip_step(l) == 0 && c * 0 == 0);
}

/// The same of every element.
proof fn lemma_evenly(e: Even, b: BufferLayout, k: int)
    requires
        all_fit(b) && 0 <= k < b.stretches@.len() && b.blocks == 1,
        e.first == begins(b, k) && ints(e.steps@) == steps(b.stretches@[k]),
        ({
            let l = b.stretches@[k];
            let parts = l.digits@[l.chip as int];
            parts == CHIPS && e.chip_step == chip_step(l) || parts == 1 && e.chip_step == 0
        }),
    ensures
        goes_evenly(e, b, k),
{
    reveal(goes_evenly);
    assert(e.steps@.len() == ints(e.steps@).len());
    assert forall|c: int, y: Seq<int>|
        0 <= c < CHIPS && inside(shape_in(b, k), y) implies #[trigger] byte_of(b, k, c, y)
        == e.first + c * e.chip_step + sum_of(e.steps@, y, y.len() as int) by {
        lemma_element(e, b, k, c, y);
    }
}

/// **How stretch `k` goes, in bytes of its buffer.** `None`: it does not go in even steps, or a
/// step is more than a number holds.
pub fn evenly(b: &BufferLayout, k: usize) -> (r: Option<Even>)
    requires
        all_fit(*b) && k < b.stretches@.len(),
    ensures
        r matches Some(e) ==> goes_evenly(e, *b, k as int),
{
    if b.blocks != 1 {
        return None;
    }
    let l = &b.stretches[k];
    proof {
        lemma_each(*b, k as int);
        lemma_group(*l);
    }
    let parts = l.digits[l.chip];
    let chip_step = if parts == CHIPS as u64 {
        step_in(l, l.chip)?
    } else if parts == 1 {
        0
    } else {
        return None;
    };
    let steps = steps_in(l)?;
    let first = begin_of(b, k)? as u64;
    let e = Even { first, steps, chip_step };
    proof {
        lemma_evenly(e, *b, k as int);
    }
    Some(e)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_tpu_words::shapes::Element;

    /// The page store of one layer of Llama 3.1 8B: pages of 256 places, the keys of all and then
    /// the values, 8 heads of 128 numbers, one on each chip.
    fn pool(parts: u64) -> BufferLayout {
        let stretch = StretchLayout {
            element: Element::U16,
            digits: vec![6400, 2, 256, parts, 1024 / parts],
            chip: 3,
            array: vec![Some(0), Some(2), None, Some(1), Some(4)],
        };
        BufferLayout {
            blocks: 1,
            stretches: vec![stretch],
        }
    }

    #[test]
    fn a_pool_goes_evenly() {
        let e = evenly(&pool(8), 0).expect("it does");
        assert_eq!(e.steps, [1_048_576, 2_048, 0, 524_288, 2]);
        assert_eq!((e.first, e.chip_step), (0, 256));
        // Whole on each chip: the chip's number moves nothing.
        assert_eq!(evenly(&pool(1), 0).expect("it does").chip_step, 0);
    }

    #[test]
    fn chips_that_share_parts_in_groups_do_not() {
        assert!(evenly(&pool(2), 0).is_none());
        assert!(evenly(&pool(4), 0).is_none());
    }

    #[test]
    fn a_second_stretch_begins_where_the_first_ends() {
        let mut two = pool(8);
        two.stretches.push(StretchLayout {
            element: Element::I64,
            digits: vec![1, 32],
            chip: 0,
            array: vec![Some(1)],
        });
        let e = evenly(&two, 1).expect("it does");
        assert_eq!((e.first, e.chip_step), (6_710_886_400, 0));
        assert_eq!(e.steps, [8]);
    }
}
