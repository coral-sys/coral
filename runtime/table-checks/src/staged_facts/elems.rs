//! **The elements of a value that a request gives** ([`Elems`]). Most values are one number, a
//! token id or a position, and a prompt of 2,000 tokens has 4,000 of them in a record. So one
//! number is kept in place and needs no allocation. Up to seven small numbers, such as a request's
//! sampling settings, are kept in place too, in half the room that they would take in a list, so
//! that a value is no larger than a prompt needs. Any other count is a list. In all three forms the
//! view is the numbers in order.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
use vstd::array::array_as_slice;
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

/// How many small numbers lie in place.
pub const FEW: usize = 7;

/// The elements of one value, in row-major order.
pub enum Elems {
    /// One number, in place.
    One([i64; 1]),
    /// Up to seven of them, in place: the first ones, as many as the count says.
    Words([u32; FEW], u8),
    /// A list of them, of any length.
    List(Vec<i64>),
}

impl View for Elems {
    type V = Seq<i64>;

    // verus-lint: allow(no-new-open-spec): a view
    open spec fn view(&self) -> Seq<i64> {
        match self {
            Elems::One(x) => x@,
            Elems::Words(w, n) => Seq::new(
                if *n as usize <= FEW {
                    *n as nat
                } else {
                    FEW as nat
                },
                |i: int| w@[i] as i64,
            ),
            Elems::List(xs) => xs@,
        }
    }
}

impl Elems {
    /// The number `x` alone.
    pub fn one(x: i64) -> (r: Elems)
        ensures
            r@ == seq![x],
    {
        let r = Elems::One([x]);
        assert(r@ =~= seq![x]);
        r
    }

    /// The numbers `a`, in place where they are few and small.
    pub fn of(a: &[i64]) -> (r: Elems)
        ensures
            r@ == a@,
    {
        let n = a.len();
        if n > FEW {
            return Elems::List(slice_to_vec(a));
        }
        let mut w = [0u32;FEW];
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n == a@.len() <= FEW,
                forall|j: int| 0 <= j < i ==> #[trigger] w@[j] as i64 == a@[j],
            decreases n - i,
        {
            let x = a[i];
            if x < 0 || x > u32::MAX as i64 {
                return Elems::List(slice_to_vec(a));
            }
            w[i] = x as u32;
            i += 1;
        }
        let r = Elems::Words(w, n as u8);
        assert(r@ =~= a@);
        r
    }

    /// How many numbers.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        match self {
            Elems::One(_) => 1,
            Elems::Words(_, n) => if *n as usize <= FEW {
                *n as usize
            } else {
                FEW
            },
            Elems::List(xs) => xs.len(),
        }
    }

    /// The numbers, one after the other. Small ones that lie in place are written into `room` for
    /// it.
    pub fn show<'a>(&'a self, room: &'a mut [i64; FEW]) -> (r: &'a [i64])
        ensures
            r@ == self@,
    {
        match self {
            Elems::One(x) => array_as_slice(x),
            Elems::Words(w, n) => {
                let k = if *n as usize <= FEW {
                    *n as usize
                } else {
                    FEW
                };
                let mut i: usize = 0;
                while i < k
                    invariant
                        i <= k <= FEW,
                        self matches Elems::Words(v, m) && v == w && m == n && k == (if *n as usize
                            <= FEW {
                            *n as usize
                        } else {
                            FEW
                        }),
                        forall|j: int| 0 <= j < i ==> #[trigger] room@[j] == w@[j] as i64,
                    decreases k - i,
                {
                    room[i] = w[i] as i64;
                    i += 1;
                }
                let r = slice_subrange(array_as_slice(room), 0, k);
                assert(r@ =~= self@);
                r
            },
            Elems::List(xs) => xs.as_slice(),
        }
    }

    /// The numbers as a list of their own.
    pub fn to_vec(&self) -> (r: Vec<i64>)
        ensures
            r@ == self@,
    {
        let mut room = [0i64;FEW];
        slice_to_vec(self.show(&mut room))
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{Elems, FEW};

    /// The numbers come back as they were at every count, small or not, and a prompt's value stays
    /// small.
    #[test]
    fn numbers_come_back_at_every_count() {
        let small: Vec<i64> = (0..10).map(|i| i64::from(u32::MAX) - i).collect();
        for n in 0..=small.len() {
            let e = Elems::of(&small[..n]);
            assert_eq!(e.to_vec(), &small[..n]);
            assert_eq!(matches!(e, Elems::Words(..)), n <= FEW, "{n} numbers");
        }
        for x in [-1, 1 << 32, i64::MIN, i64::MAX] {
            let e = Elems::of(&[3, x, 5]);
            assert_eq!(
                (e.to_vec(), matches!(e, Elems::List(_))),
                (vec![3, x, 5], true)
            );
        }
        assert_eq!(Elems::one(-7).to_vec(), [-7]);
        assert!(
            std::mem::size_of::<Elems>() <= 32,
            "a prompt has thousands of values a record"
        );
    }
}
