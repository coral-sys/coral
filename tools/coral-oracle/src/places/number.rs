//! **What a formula is worked out with.** A formula is written once over [`Number`]: with plain
//! `f64` it gives what a kernel stores, right or with a fault; with [`Held`] the exact value, how
//! far that may be from the real one, and the sizes of its terms; and with [`Moved`] how far the
//! result moves where an operand moves.
use crate::oracle::sum::{fsum, TINY, U};
use std::ops::Mul;

/// A number of a formula.
pub(crate) trait Number: Copy + Mul<Output = Self> {
    /// `x`, which may be `bound` away from the real number.
    fn read(x: f64, bound: f64) -> Self;
    /// `k` times it.
    fn by(self, k: f64) -> Self;
    /// It, as a kernel keeps it that rounds each step by `to`.
    fn kept(self, to: impl Fn(f64) -> f64) -> Self;
    /// `start`, if there is one, and `terms` added to it one after another; a kernel rounds each
    /// term and each sum by `to`.
    fn added(
        start: Option<Self>,
        terms: impl Iterator<Item = Self>,
        to: impl Fn(f64) -> f64,
    ) -> Self;
}

impl Number for f64 {
    fn read(x: f64, _: f64) -> f64 {
        x
    }

    #[inline]
    fn by(self, k: f64) -> f64 {
        k * self
    }

    #[inline]
    fn kept(self, to: impl Fn(f64) -> f64) -> f64 {
        to(self)
    }

    #[inline]
    fn added(start: Option<f64>, terms: impl Iterator<Item = f64>, to: impl Fn(f64) -> f64) -> f64 {
        terms.fold(start.map_or(0.0, &to), |sum, x| to(sum + to(x)))
    }
}

/// **A number with what is known of it.** A sum of them is exact and rounded once ([`fsum`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Held {
    /// The number.
    pub(crate) value: f64,
    /// How far the bounds of what it was made from move it.
    carried: f64,
    /// The size of what was rounded in f64 to make it: it is off by a [`U`]th of that too. Kept as
    /// a size, since that part of a small number may be none.
    own: f64,
    /// Its size, and of a sum the sizes of its terms together.
    pub(crate) size: f64,
}

impl Held {
    /// How far it may be from the real one.
    pub(crate) fn bound(self) -> f64 {
        self.carried + U * self.own
    }
}

impl Mul for Held {
    type Output = Held;

    #[inline]
    fn mul(self, by: Held) -> Held {
        let value = self.value * by.value;
        let carried = self.value.abs() * by.bound() + self.bound() * (by.value.abs() + by.bound());
        // A product in f64 is rounded once.
        Held {
            value,
            carried,
            own: value.abs(),
            size: value.abs(),
        }
    }
}

impl Number for Held {
    fn read(x: f64, bound: f64) -> Held {
        Held {
            value: x,
            carried: bound,
            own: 0.0,
            size: x.abs(),
        }
    }

    fn by(self, k: f64) -> Held {
        let k_size = k.abs();
        Held {
            value: k * self.value,
            carried: k_size * self.carried,
            own: k_size * self.own,
            size: k_size * self.size,
        }
    }

    /// No kernel has it.
    fn kept(self, _: impl Fn(f64) -> f64) -> Held {
        self
    }

    /// The two parts of the terms' bounds are added up each by itself, so that no digit of the one
    /// is lost in the other, and over all terms, also where the sum ends early at one that is no
    /// number.
    fn added(
        start: Option<Held>,
        terms: impl Iterator<Item = Held>,
        _: impl Fn(f64) -> f64,
    ) -> Held {
        let terms: Vec<Held> = start.into_iter().chain(terms).collect();
        let n = terms.len() as f64;
        let all = |of: fn(&Held) -> f64| terms.iter().map(of).sum::<f64>();
        let (carried, own, size) = (all(|t| t.carried), all(|t| t.own), all(|t| t.size));
        let (sum, exact) = fsum(terms.iter().map(|t| t.value));
        let once = if exact { 0.0 } else { U * sum.abs() };
        let bound = (carried + U * own) * (1.0 + (n + 16.0) * U) + once + n * TINY;
        Held {
            value: sum,
            carried: bound,
            own: 0.0,
            size,
        }
    }
}

/// **A number and how far it moves** where what it was made from moves: that alone, without what a
/// rounding adds, since a judge gives it to a kernel as room.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Moved {
    value: f64,
    /// How far it moves.
    pub(crate) by: f64,
}

impl Mul for Moved {
    type Output = Moved;

    #[inline]
    fn mul(self, by: Moved) -> Moved {
        let moved = self.by * by.value.abs() + by.by * self.value.abs() + self.by * by.by;
        Moved {
            value: self.value * by.value,
            by: moved,
        }
    }
}

impl Number for Moved {
    fn read(x: f64, bound: f64) -> Moved {
        Moved {
            value: x,
            by: bound,
        }
    }

    fn by(self, k: f64) -> Moved {
        Moved {
            value: k * self.value,
            by: k.abs() * self.by,
        }
    }

    /// No kernel has it.
    fn kept(self, _: impl Fn(f64) -> f64) -> Moved {
        self
    }

    fn added(
        start: Option<Moved>,
        terms: impl Iterator<Item = Moved>,
        _: impl Fn(f64) -> f64,
    ) -> Moved {
        let (value, by) = terms.fold((0.0, 0.0), |(value, by), term| {
            (value + term.value, by + term.by)
        });
        let first = start.unwrap_or(Moved {
            value: 0.0,
            by: 0.0,
        });
        Moved {
            value: first.value + value,
            by: first.by + by,
        }
    }
}
