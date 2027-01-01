//! **Numbers of an array at even steps** ([`ArgumentNumbers`]), and what another shape and a part
//! of them are: again numbers at even steps, or a refusal. Here is the arithmetic of places alone;
//! what a value of the module has to do with it stands in [`super::traced`].
use super::origin::ArgumentNumbers;
#[cfg(verus_keep_ghost)]
use super::origin::strided;
use crate::builder::count;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::{lemma_index_of, lemma_place_of};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_fundamental_div_mod_converse_div, lemma_fundamental_div_mod_converse_mod,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// Why no place is found.
pub(crate) type NoPlace = &'static str;

// ---------------------------------------------------------------- One behind the other
/// How many numbers of the row-major order lie from one index of dimension `d` to the next: the
/// product of the lengths behind it.
pub(crate) open spec fn step_of(shape: Seq<u64>, d: int) -> int
    decreases shape.len() - d,
{
    if d + 1 >= shape.len() {
        1
    } else {
        step_of(shape, d + 1) * shape[d + 1]
    }
}

/// The strides of an array of this shape that lies in the row-major order; `None` where one is no
/// 64-bit number.
pub(crate) fn row_major(shape: &[u64]) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(s) ==> s@.len() == shape@.len() && forall|d: int|
            0 <= d < shape@.len() ==> #[trigger] s@[d] == step_of(shape@, d),
{
    let mut strides: Vec<u64> = Vec::new();
    while strides.len() < shape.len()
        invariant
            strides@.len() <= shape@.len(),
            forall|d: int| 0 <= d < strides@.len() ==> #[trigger] strides@[d] == 1,
        decreases shape@.len() - strides@.len(),
    {
        strides.push(1);
    }
    let mut d: usize = shape.len();
    while d > 1
        invariant
            d <= shape@.len(),
            strides@.len() == shape@.len(),
            forall|j: int|
                0 <= j && d - 1 <= j < shape@.len() ==> #[trigger] strides@[j] == step_of(
                    shape@,
                    j,
                ),
        decreases d,
    {
        match strides[d - 1].checked_mul(shape[d - 1]) {
            Some(m) => {
                assert(m == step_of(shape@, d - 2));
                strides.set(d - 2, m);
            },
            None => return None,
        }
        d -= 1;
    }
    Some(strides)
}

/// **Row-major strides give the place in the row-major order**, for the first `m` dimensions; of a
/// dimension of one index the stride is no matter.
proof fn lemma_steps(origin: int, shape: Seq<u64>, strides: Seq<u64>, i: HloIndex, m: int)
    requires
        0 <= m <= shape.len() && strides.len() == shape.len() && i.len() == shape.len(),
        forall|d: int|
            0 <= d < shape.len() ==> i[d] == 0 || #[trigger] strides[d] == step_of(shape, d),
    ensures
        strided(origin, strides.take(m), i.take(m)) == origin + flat(shape.take(m), i.take(m))
            * step_of(shape, m - 1),
    decreases m,
{
    if m > 0 {
        lemma_steps(origin, shape, strides, i, m - 1);
        assert(strides.take(m).drop_last() =~= strides.take(m - 1));
        assert(i.take(m).drop_last() =~= i.take(m - 1));
        assert(shape.take(m).drop_last() =~= shape.take(m - 1));
        let (before, step, n, x) = (
            flat(shape.take(m - 1), i.take(m - 1)),
            step_of(shape, m - 1),
            shape[m - 1] as int,
            i[m - 1],
        );
        assert(step_of(shape, m - 2) == step * n);
        assert(x * strides[m - 1] == x * step) by {
            lemma_mul_basics(strides[m - 1] as int);
            lemma_mul_basics(step);
        }
        assert(before * (step * n) + x * step == (before * n + x) * step) by {
            lemma_mul_is_commutative(step, n);
            lemma_mul_is_associative(before, n, step);
            lemma_mul_is_distributive_add_other_way(step, before * n, x);
        }
    } else {
        lemma_mul_basics(step_of(shape, -1));
    }
}

/// The strides are the row-major ones wherever a dimension has more than one index.
pub(crate) open spec fn in_order_of(shape: Seq<u64>, strides: Seq<u64>) -> bool {
    strides.len() == shape.len() && forall|d: int|
        0 <= d < shape.len() ==> shape[d] == 1 || #[trigger] strides[d] == step_of(shape, d)
}

/// Such numbers stand one behind the other.
pub(crate) proof fn lemma_in_order(origin: int, shape: Seq<u64>, strides: Seq<u64>, i: HloIndex)
    requires
        in_order_of(shape, strides) && inside(shape, i),
    ensures
        strided(origin, strides, i) == origin + flat(shape, i),
{
    reveal(inside);
    let m = shape.len() as int;
    assert forall|d: int| 0 <= d < m implies i[d] == 0 || #[trigger] strides[d] == step_of(
        shape,
        d,
    ) by {
        assert(0 <= i[d] < shape[d]);
    }
    lemma_steps(origin, shape, strides, i, m);
    assert(strides.take(m) =~= strides && i.take(m) =~= i && shape.take(m) =~= shape);
    lemma_mul_basics(flat(shape, i));
}

// ---------------------------------------------------------------- Apart
/// The dimensions that have more than one index, each with its stride.
pub(crate) open spec fn long_of(shape: Seq<u64>, strides: Seq<u64>) -> Seq<(u64, u64)>
    decreases shape.len(),
{
    if shape.len() == 0 {
        Seq::empty()
    } else {
        let before = long_of(shape.drop_last(), strides.drop_last());
        if shape.last() == 1 {
            before
        } else {
            before.push((shape.last(), strides.last()))
        }
    }
}

/// How far number `k` in the order of the indices lies from the first.
pub(crate) open spec fn spread(long: Seq<(u64, u64)>, k: int) -> int
    decreases long.len(),
{
    if long.len() == 0 {
        0
    } else {
        spread(long.drop_last(), k / long.last().0 as int) + (k % long.last().0 as int)
            * long.last().1
    }
}

/// **The place hangs on the long dimensions alone**, and on where the index stands in the order.
proof fn lemma_spread(origin: int, shape: Seq<u64>, strides: Seq<u64>, i: HloIndex)
    requires
        strides.len() == shape.len() && inside(shape, i),
    ensures
        strided(origin, strides, i) == origin + spread(long_of(shape, strides), flat(shape, i)),
    decreases shape.len(),
{
    reveal(inside);
    if shape.len() > 0 {
        let (s, t, j) = (shape.drop_last(), strides.drop_last(), i.drop_last());
        let (n, x) = (shape.last() as int, i.last());
        assert(0 <= i[i.len() - 1] < n);
        assert(inside(s, j)) by {
            assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < s[d] by {
                assert(j[d] == i[d]);
            }
        }
        lemma_spread(origin, s, t, j);
        let before = long_of(s, t);
        if n == 1 {
            lemma_mul_basics(strides.last() as int);
            lemma_mul_basics(flat(s, j));
        } else {
            let k = flat(shape, i);
            assert(k == flat(s, j) * n + x);
            lemma_fundamental_div_mod_converse_div(k, n, flat(s, j), x);
            lemma_fundamental_div_mod_converse_mod(k, n, flat(s, j), x);
            let all = long_of(shape, strides);
            assert(all.drop_last() =~= before && all.last() == (shape.last(), strides.last()));
        }
    }
}

/// [`long_of`], for running code.
fn long(shape: &[u64], strides: &[u64]) -> (r: Vec<(u64, u64)>)
    requires
        strides@.len() == shape@.len(),
    ensures
        r@ == long_of(shape@, strides@),
{
    let mut all: Vec<(u64, u64)> = Vec::new();
    let mut d: usize = 0;
    while d < shape.len()
        invariant
            d <= shape@.len() && strides@.len() == shape@.len(),
            all@ == long_of(shape@.take(d as int), strides@.take(d as int)),
        decreases shape@.len() - d,
    {
        proof {
            assert(shape@.take(d + 1).drop_last() =~= shape@.take(d as int));
            assert(strides@.take(d + 1).drop_last() =~= strides@.take(d as int));
        }
        if shape[d] != 1 {
            all.push((shape[d], strides[d]));
        }
        d += 1;
    }
    proof {
        assert(shape@.take(d as int) =~= shape@ && strides@.take(d as int) =~= strides@);
    }
    all
}

/// The strides of shape `to`, whose long dimensions are those of `long`, in their order.
fn strides_as(long: &[(u64, u64)], to: &[u64]) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(s) ==> s@.len() == to@.len() && long_of(to@, s@) == long@,
{
    let mut strides: Vec<u64> = Vec::new();
    let mut k: usize = 0;
    let mut d: usize = 0;
    while d < to.len()
        invariant
            d <= to@.len() && strides@.len() == d && k <= long@.len(),
            long_of(to@.take(d as int), strides@) == long@.take(k as int),
        decreases to@.len() - d,
    {
        let ghost was = strides@;
        proof {
            assert(to@.take(d + 1).drop_last() =~= to@.take(d as int));
        }
        if to[d] == 1 {
            strides.push(0);
            assert(strides@.drop_last() =~= was);
        } else {
            if k >= long.len() || long[k].0 != to[d] {
                return None;
            }
            strides.push(long[k].1);
            proof {
                assert(strides@.drop_last() =~= was);
                assert(long@.take(k as int).push(long@[k as int]) =~= long@.take(k + 1));
            }
            k += 1;
        }
        d += 1;
    }
    if k != long.len() {
        return None;
    }
    proof {
        assert(to@.take(d as int) =~= to@ && long@.take(k as int) =~= long@);
    }
    Some(strides)
}

// ---------------------------------------------------------------- A part
/// The index in a value of the index `i` in its part that begins at `from`, as a slice has it.
pub(crate) open spec fn moved_by(i: HloIndex, from: Seq<u64>) -> HloIndex {
    Seq::new(i.len(), |d: int| i[d] + from[d])
}

/// How far the index `from` lies from the first.
pub(crate) open spec fn far(from: Seq<u64>, strides: Seq<u64>) -> int
    decreases strides.len(),
{
    if strides.len() == 0 {
        0
    } else {
        far(from.drop_last(), strides.drop_last()) + from.last() * strides.last()
    }
}

/// The part begins that much later, and goes on at the same steps.
proof fn lemma_far(origin: int, strides: Seq<u64>, i: HloIndex, from: Seq<u64>)
    requires
        i.len() == strides.len() && from.len() == strides.len(),
    ensures
        strided(origin, strides, moved_by(i, from)) == strided(
            origin + far(from, strides),
            strides,
            i,
        ),
    decreases strides.len(),
{
    if strides.len() > 0 {
        let (t, j, f, s) = (
            strides.drop_last(),
            i.drop_last(),
            from.drop_last(),
            strides.last() as int,
        );
        lemma_far(origin, t, j, f);
        assert(moved_by(i, from).drop_last() =~= moved_by(j, f));
        lemma_later(origin + far(f, t), from.last() * s, t, j);
        lemma_mul_is_distributive_add_other_way(s, i.last(), from.last() as int);
    }
}

/// Another first place moves all by as much.
proof fn lemma_later(origin: int, more: int, strides: Seq<u64>, i: HloIndex)
    ensures
        strided(origin + more, strides, i) == strided(origin, strides, i) + more,
    decreases strides.len(),
{
    if strides.len() > 0 && i.len() == strides.len() {
        lemma_later(origin, more, strides.drop_last(), i.drop_last());
    }
}

// ---------------------------------------------------------------- What stands at even steps
/// `next` has at index `i` what `was` has at `by(i)`, an index that it has.
#[verifier::opaque]
pub(crate) open spec fn goes_on_as(
    was: ArgumentNumbers,
    next: ArgumentNumbers,
    by: spec_fn(HloIndex) -> HloIndex,
) -> bool {
    &&& next.take == was.take && next.element == was.element && next.kept == was.kept
    &&& next.strides@.len() == next.shape@.len()
    &&& forall|i: HloIndex| #[trigger]
        inside(next.shape@, i) ==> inside(was.shape@, by(i)) && was.place(by(i)) == next.place(i)
}

impl ArgumentNumbers {
    /// It has a stride for each dimension.
    pub(crate) open spec fn whole(self) -> bool {
        self.strides@.len() == self.shape@.len()
    }

    /// Its numbers stand one behind the other.
    pub(crate) fn in_a_row(&self) -> (r: bool)
        ensures
            r ==> in_order_of(self.shape@, self.strides@),
    {
        if self.strides.len() != self.shape.len() {
            return false;
        }
        let Some(steps) = row_major(self.shape.as_slice()) else {
            return false;
        };
        let mut d: usize = 0;
        while d < self.shape.len()
            invariant
                d <= self.shape@.len() && self.strides@.len() == self.shape@.len(),
                steps@.len() == self.shape@.len(),
                forall|j: int|
                    0 <= j < self.shape@.len() ==> #[trigger] steps@[j] == step_of(self.shape@, j),
                forall|j: int|
                    0 <= j < d ==> self.shape@[j] == 1 || #[trigger] self.strides@[j] == step_of(
                        self.shape@,
                        j,
                    ),
            decreases self.shape@.len() - d,
        {
            if self.shape[d] != 1 && self.strides[d] != steps[d] {
                return false;
            }
            assert(steps@[d as int] == step_of(self.shape@, d as int));
            d += 1;
        }
        true
    }

    /// How many there are; `None` where it is no 64-bit number.
    pub(crate) fn count(&self) -> (r: Option<u64>)
        ensures
            r matches Some(n) ==> n == volume(self.shape@),
    {
        count(self.shape.as_slice())
    }

    /// The same numbers in the same order under another shape.
    pub(crate) fn reshaped(&self, to: &[u64]) -> (r: Result<ArgumentNumbers, NoPlace>)
        ensures
            r matches Ok(next) ==> next.shape@ == to@ && goes_on_as(
                *self,
                next,
                |i: HloIndex| unflat(self.shape@, flat(to@, i)),
            ),
    {
        let other = "another shape of numbers that stand apart";
        if self.strides.len() != self.shape.len() {
            return Err(other);
        }
        let (Some(n), Some(m)) = (self.count(), count(to)) else {
            return Err("more numbers than there are");
        };
        if n != m {
            return Err("another shape with more or fewer numbers");
        }
        let in_a_row = self.in_a_row();
        let strides = if in_a_row {
            row_major(to)
        } else {
            strides_as(long(self.shape.as_slice(), self.strides.as_slice()).as_slice(), to)
        };
        let Some(strides) = strides else {
            return Err(other);
        };
        let next = ArgumentNumbers {
            take: self.take,
            element: self.element,
            kept: self.kept,
            shape: slice_to_vec(to),
            strides,
            origin: self.origin,
        };
        proof {
            reveal(goes_on_as);
            let by = |i: HloIndex| unflat(self.shape@, flat(to@, i));
            assert forall|i: HloIndex| #[trigger] inside(next.shape@, i) implies inside(
                self.shape@,
                by(i),
            ) && self.place(by(i)) == next.place(i) by {
                lemma_place_of(to@, i);
                lemma_index_of(self.shape@, flat(to@, i));
                let j = by(i);
                assert(flat(self.shape@, j) == flat(to@, i));
                if in_a_row {
                    lemma_in_order(self.origin as int, self.shape@, self.strides@, j);
                    lemma_in_order(self.origin as int, to@, next.strides@, i);
                } else {
                    lemma_spread(self.origin as int, self.shape@, self.strides@, j);
                    lemma_spread(self.origin as int, to@, next.strides@, i);
                }
            }
        }
        Ok(next)
    }

    /// The part of shape `to` that begins at index `from`.
    pub(crate) fn part(&self, from: &[u64], to: &[u64]) -> (r: Result<ArgumentNumbers, NoPlace>)
        ensures
            r matches Ok(next) ==> {
                &&& next.shape@ == to@ && next.strides@ == self.strides@
                &&& from@.len() == to@.len() && to@.len() == self.shape@.len()
                &&& goes_on_as(*self, next, |i: HloIndex| moved_by(i, from@))
            },
    {
        let outside = "a part that is not inside";
        let dims = self.shape.len();
        if self.strides.len() != dims || from.len() != dims || to.len() != dims {
            return Err(outside);
        }
        let mut origin: u64 = self.origin;
        let mut d: usize = 0;
        while d < dims
            invariant
                d <= dims && dims == self.shape@.len() && self.strides@.len() == dims,
                from@.len() == dims && to@.len() == dims,
                origin == self.origin + far(from@.take(d as int), self.strides@.take(d as int)),
                forall|j: int| 0 <= j < d ==> #[trigger] from@[j] + to@[j] <= self.shape@[j],
            decreases dims - d,
        {
            proof {
                assert(from@.take(d + 1).drop_last() =~= from@.take(d as int));
                assert(self.strides@.take(d + 1).drop_last() =~= self.strides@.take(d as int));
            }
            match from[d].checked_add(to[d]) {
                Some(end) if end <= self.shape[d] => {},
                _ => return Err(outside),
            }
            let Some(step) = from[d].checked_mul(self.strides[d]) else {
                return Err(outside);
            };
            let Some(next) = origin.checked_add(step) else {
                return Err(outside);
            };
            origin = next;
            d += 1;
        }
        let next = ArgumentNumbers {
            take: self.take,
            element: self.element,
            kept: self.kept,
            shape: slice_to_vec(to),
            strides: slice_to_vec(self.strides.as_slice()),
            origin,
        };
        proof {
            assert(from@.take(d as int) =~= from@);
            assert(self.strides@.take(d as int) =~= self.strides@);
            reveal(goes_on_as);
            let by = |i: HloIndex| moved_by(i, from@);
            assert forall|i: HloIndex| #[trigger] inside(next.shape@, i) implies inside(
                self.shape@,
                by(i),
            ) && self.place(by(i)) == next.place(i) by {
                reveal(inside);
                assert(i.len() == dims);
                lemma_far(self.origin as int, self.strides@, i, from@);
                let j = by(i);
                assert forall|e: int| 0 <= e < j.len() implies 0 <= #[trigger] j[e]
                    < self.shape@[e] by {
                    assert(0 <= i[e] < to@[e]);
                    assert(from@[e] + to@[e] <= self.shape@[e]);
                }
            }
        }
        Ok(next)
    }
}

} // verus!
