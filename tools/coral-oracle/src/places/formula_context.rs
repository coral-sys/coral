//! **A formula whose places have numbers.** Each read, sum, factor and term of it goes through one
//! call of [`FormulaContext`], and the call's place in the text is its number. So one text gives
//! the right value and, with one [`Change`] at one place, each general fault.
use super::number::Number;
use crate::judge::stored::Elem;
use std::cell::RefCell;
use std::marker::PhantomData;
use std::panic::Location;

/// **What a kernel does otherwise at one place.** An index is named by its number among the indices
/// of the read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Change {
    /// The input is another request's.
    Neighbour,
    /// The index is one further on, after the last one the first.
    Next(usize),
    /// The index stays at its first value.
    First(usize),
    /// The index runs from the last to the first.
    Backwards(usize),
    /// Two indices of one length change places.
    Swapped(usize, usize),
    /// The numbers are taken as if this index and the one behind it, of another length, were stored
    /// in the other order.
    Laid(usize),
    /// The input is this other one, of the same length.
    OtherInput(usize),
    /// The sum lacks its first term.
    WithoutFirst,
    /// The sum lacks its last term.
    WithoutLast,
    /// The factor, the term, or every term that is added to a start, is left out.
    Out,
    /// It is twice as large.
    Twice,
    /// It is half as large.
    Half,
    /// The input is read without its sign.
    NoSign,
    /// A number of the input past 1 is read as 1.
    CutAtOne,
    /// The sum is kept in 16 bits, and each term of it; or an input of 32 bits is; or each step of
    /// the whole result.
    In16Bits,
    /// Of the whole result: a number that is small beside the largest one of its row is stored
    /// as 0.
    SmallLost,
}

impl Change {
    /// The change as the end of a name.
    #[must_use]
    pub(crate) fn name_suffix(self) -> String {
        match self {
            Change::Neighbour => "of-the-next-request".into(),
            Change::Next(d) => format!("index-{d}-one-on"),
            Change::First(d) => format!("index-{d}-always-the-first"),
            Change::Backwards(d) => format!("index-{d}-backwards"),
            Change::Swapped(a, b) => format!("indices-{a}-and-{b}-exchanged"),
            Change::OtherInput(j) => format!("read-from-input-{j}"),
            Change::WithoutFirst => "without-the-first-term".into(),
            Change::WithoutLast => "without-the-last-term".into(),
            Change::Out => "left-out".into(),
            Change::Twice => "twice-as-large".into(),
            Change::Half => "half-as-large".into(),
            Change::Laid(d) => format!("index-{d}-stored-behind-the-next"),
            Change::NoSign => "without-its-sign".into(),
            Change::CutAtOne => "cut-at-one".into(),
            Change::In16Bits => "in-16-bits".into(),
            Change::SmallLost => "small-numbers-lost".into(),
        }
    }

    /// Whether a contract is asked for it. A change of precision alone is asked of the rows and of
    /// no contract: behind a step that stores less it may be lost in what that step's own line
    /// allows.
    #[must_use]
    pub(crate) fn is_asked(self) -> bool {
        !matches!(self, Change::In16Bits | Change::SmallLost)
    }
}

/// **A fault**: a change at a place, which is a line and a column of the formula's text, and what
/// stands there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fault {
    /// The place.
    pub(crate) place: (u32, u32),
    /// What the formula calls it, in words with hyphens.
    pub(crate) what: &'static str,
    /// The port that is read there.
    pub(crate) port: Option<usize>,
    /// The change.
    pub(crate) change: Change,
}

/// The faults of the whole result, which stand at no place of the text: small numbers of it are
/// lost, and each step to it is kept in 16 bits.
const OF_THE_RESULT: [Fault; 2] = [
    of_the_result(Change::SmallLost),
    of_the_result(Change::In16Bits),
];

const fn of_the_result(change: Change) -> Fault {
    Fault {
        place: (0, 0),
        what: "result",
        port: None,
        change,
    }
}

/// The numbers of an item by port, and those of the item beside it: empty where nobody asks for
/// them.
#[derive(Clone, Debug)]
pub(crate) struct Numbers<'a> {
    /// The item's.
    pub(crate) own: Vec<&'a [f64]>,
    /// The other one's.
    pub(crate) next: Vec<&'a [f64]>,
}

/// **What a formula is worked out with**: the numbers, and the one fault, if any. `X` is what it
/// counts in; plain numbers alone have faults.
pub(crate) struct FormulaContext<'a, X = f64> {
    numbers: &'a Numbers<'a>,
    /// How far each number of a port may be from the real one, by port; none said: exact.
    bounds: &'a [&'a [f64]],
    fault: Option<Fault>,
    /// Whether each step is rounded to 32 bits, as a right kernel does.
    short: bool,
    /// The faults of the places that were passed, where they are asked for.
    seen: Option<RefCell<Vec<Fault>>>,
    of: PhantomData<X>,
}

/// An input by its indices.
pub(crate) struct View<'a, X, const N: usize> {
    data: &'a [f64],
    bounds: &'a [f64],
    dims: [usize; N],
    change: Option<Change>,
    of: PhantomData<X>,
}

impl<X: Number, const N: usize> View<'_, X, N> {
    /// The number at `i`.
    #[inline]
    #[must_use]
    pub(crate) fn at(&self, mut i: [usize; N]) -> X {
        match self.change {
            Some(Change::Next(d)) => i[d] = (i[d] + 1) % self.dims[d],
            Some(Change::First(d)) => i[d] = 0,
            Some(Change::Backwards(d)) => i[d] = self.dims[d] - 1 - i[d],
            Some(Change::Swapped(a, b)) => i.swap(a, b),
            _ => {}
        }
        let mut dims = self.dims;
        if let Some(Change::Laid(d)) = self.change {
            i.swap(d, d + 1);
            dims.swap(d, d + 1);
        }
        let at = i.iter().zip(&dims).fold(0, |at, (i, n)| at * n + i);
        let x = self.data[at];
        let x = match self.change {
            Some(Change::NoSign) => x.abs(),
            Some(Change::CutAtOne) => x.clamp(-1.0, 1.0),
            Some(Change::In16Bits) => Elem::Bf16.round(x),
            _ => x,
        };
        X::read(x, self.bounds.get(at).copied().unwrap_or(0.0))
    }
}

impl<'a, X: Number> FormulaContext<'a, X> {
    /// The formula as it stands.
    #[must_use]
    pub(crate) fn right(numbers: &'a Numbers<'a>) -> FormulaContext<'a, X> {
        FormulaContext {
            numbers,
            bounds: &[],
            fault: None,
            short: false,
            seen: None,
            of: PhantomData,
        }
    }

    /// The formula as it stands, where each number of a port may be off by its bound.
    #[must_use]
    pub(crate) fn within(
        numbers: &'a Numbers<'a>,
        bounds: &'a [&'a [f64]],
    ) -> FormulaContext<'a, X> {
        FormulaContext {
            bounds,
            ..FormulaContext::right(numbers)
        }
    }
}

impl<'a> FormulaContext<'a> {
    /// The formula as a right kernel works it out that keeps each step in 32 bits.
    #[must_use]
    pub(crate) fn in_32_bits(numbers: &'a Numbers<'a>) -> FormulaContext<'a> {
        FormulaContext {
            short: true,
            ..FormulaContext::right(numbers)
        }
    }

    /// **What `formula` gives with one fault**, where a row of the result has `row` numbers.
    pub(crate) fn wrong(
        numbers: &'a Numbers<'a>,
        fault: Fault,
        row: usize,
        formula: &dyn Fn(&FormulaContext<'_>) -> Vec<f64>,
    ) -> Vec<f64> {
        let mut result = formula(&FormulaContext {
            fault: Some(fault),
            ..FormulaContext::right(numbers)
        });
        if fault.change == Change::SmallLost {
            for row in result.chunks_mut(row.max(1)) {
                let least = row.iter().fold(0.0f64, |m, y| m.max(y.abs())) / 256.0;
                row.iter_mut()
                    .filter(|y| y.abs() < least)
                    .for_each(|y| *y = 0.0);
            }
        }
        result
    }

    /// The faults of all places that `formula` passes.
    #[must_use]
    pub(crate) fn faults(
        numbers: &'a Numbers<'a>,
        formula: &dyn Fn(&FormulaContext<'_>) -> Vec<f64>,
    ) -> Vec<Fault> {
        let cx = FormulaContext {
            seen: Some(RefCell::default()),
            ..FormulaContext::right(numbers)
        };
        formula(&cx);
        let of_places = cx.seen.map(RefCell::into_inner).unwrap_or_default();
        of_places.into_iter().chain(OF_THE_RESULT).collect()
    }
}

impl<'a, X: Number> FormulaContext<'a, X> {
    /// The change at this place, if it has one. The faults that it can have are written down where
    /// they are asked for.
    #[inline]
    fn here(
        &self,
        at: &Location<'_>,
        what: &'static str,
        all: &dyn Fn() -> Vec<Change>,
    ) -> Option<Change> {
        self.at_port(at, (what, None), all)
    }

    /// [`Cx::here`] of a read of port `port`, if it is one.
    #[inline]
    fn at_port(
        &self,
        at: &Location<'_>,
        (what, port): (&'static str, Option<usize>),
        all: &dyn Fn() -> Vec<Change>,
    ) -> Option<Change> {
        let place = (at.line(), at.column());
        if let Some(seen) = &self.seen {
            let mut seen = seen.borrow_mut();
            if !seen.iter().any(|f| f.place == place) {
                seen.extend(all().into_iter().map(|change| Fault {
                    place,
                    what,
                    port,
                    change,
                }));
            }
        }
        self.fault.filter(|f| f.place == place).map(|f| f.change)
    }

    /// `x` as this run keeps a step.
    #[inline]
    fn step(&self, x: f64) -> f64 {
        if self.fault == Some(OF_THE_RESULT[1]) {
            Elem::Bf16.round(x)
        } else if self.short {
            f64::from(x as f32)
        } else {
            x
        }
    }

    /// **Port `port`**, called `what`, by its indices.
    ///
    /// # Panics
    /// A port of another length than the indices give: the formula does not fit the operator.
    #[track_caller]
    #[must_use]
    pub(crate) fn port<const N: usize>(
        &self,
        what: &'static str,
        port: usize,
        dims: [usize; N],
    ) -> View<'a, X, N> {
        let numbers = self.numbers;
        let change = self.at_port(Location::caller(), (what, Some(port)), &|| {
            let mut all = vec![
                Change::Neighbour,
                Change::NoSign,
                Change::CutAtOne,
                Change::In16Bits,
            ];
            for (d, n) in dims.iter().enumerate().filter(|(_, n)| **n > 1) {
                all.extend([Change::Next(d), Change::First(d), Change::Backwards(d)]);
                all.extend(
                    (d + 1..N)
                        .filter(|e| dims[*e] == *n)
                        .map(|e| Change::Swapped(d, e)),
                );
                all.extend(
                    dims.get(d + 1)
                        .filter(|next| **next > 1 && *next != n)
                        .map(|_| Change::Laid(d)),
                );
            }
            let same = |j: &usize| *j != port && numbers.own[*j].len() == numbers.own[port].len();
            all.extend((0..numbers.own.len()).filter(same).map(Change::OtherInput));
            all
        });
        let data = match change {
            Some(Change::Neighbour) => numbers.next[port],
            Some(Change::OtherInput(j)) => numbers.own[j],
            _ => numbers.own[port],
        };
        assert_eq!(
            data.len(),
            dims.iter().product::<usize>(),
            "{what}: port {port}"
        );
        View {
            data,
            bounds: self.bounds.get(port).copied().unwrap_or_default(),
            dims,
            change,
            of: PhantomData,
        }
    }

    /// The sum of `n` terms.
    #[track_caller]
    #[inline]
    #[must_use]
    pub(crate) fn sum(&self, what: &'static str, n: usize, term: impl Fn(usize) -> X) -> X {
        self.added(Location::caller(), what, (None, n), term)
    }

    /// `start` and the `n` terms, added to it one after another.
    #[track_caller]
    #[inline]
    #[must_use]
    pub(crate) fn sum_on(
        &self,
        what: &'static str,
        start: X,
        n: usize,
        term: impl Fn(usize) -> X,
    ) -> X {
        self.added(Location::caller(), what, (Some(start), n), term)
    }

    #[inline]
    fn added(
        &self,
        at: &Location<'_>,
        what: &'static str,
        (start, n): (Option<X>, usize),
        term: impl Fn(usize) -> X,
    ) -> X {
        let all = || {
            if n > 1 {
                vec![Change::WithoutFirst, Change::WithoutLast, Change::In16Bits]
            } else {
                vec![Change::WithoutFirst]
            }
        };
        let all = || {
            if start.is_some() {
                [all(), vec![Change::Out]].concat()
            } else {
                all()
            }
        };
        let change = self.here(at, what, &all);
        let of = match change {
            Some(Change::Out) => 0..0,
            Some(Change::WithoutFirst) => 1..n,
            Some(Change::WithoutLast) => 0..n - 1,
            _ => 0..n,
        };
        let step = |x| {
            if change == Some(Change::In16Bits) {
                Elem::Bf16.round(x)
            } else {
                self.step(x)
            }
        };
        X::added(start, of.map(term), step)
    }

    #[inline]
    fn sized(&self, change: Option<Change>, x: X, none: f64) -> X {
        match change {
            Some(Change::Out) => X::read(none, 0.0),
            Some(Change::Twice) => x.by(2.0),
            Some(Change::Half) => x.by(0.5),
            _ => x.kept(|x| self.step(x)),
        }
    }

    /// A factor.
    #[track_caller]
    #[inline]
    #[must_use]
    pub(crate) fn factor(&self, what: &'static str, x: X) -> X {
        let all = || vec![Change::Out, Change::Twice, Change::Half];
        self.sized(self.here(Location::caller(), what, &all), x, 1.0)
    }

    /// A term.
    #[track_caller]
    #[inline]
    #[must_use]
    pub(crate) fn term(&self, what: &'static str, x: X) -> X {
        self.sized(
            self.here(Location::caller(), what, &|| {
                vec![Change::Out, Change::Twice]
            }),
            x,
            0.0,
        )
    }
}
