//! **A value on one chip**, and the marks on its elements.
//!
//! **A mark** on an element says that no result which somebody reads may depend on it. Three things
//! put it there: the first entry of a store that the test lists for it (unit 0 of recurrent states)
//! belongs to nobody, and rows of padding may write it at will; a pinned kernel promises nothing of
//! some rows; and StableHLO leaves a number open, such as the one that stays when two different
//! updates go to one place, or the order of a row that is sorted by a key that is not a number. An
//! operation hands the marks of its operands on, but for a place where the marked number cannot
//! change the result: the side that a `select` did not take, a product with an exact 0, a sum with
//! an infinity, an `and` with false, and anything with what is not a number. So a live row that
//! reads that entry and masks it out is clean, and one that forgets the mask is found.
use coral_backend_compiled_driver::arrays::{ArrayType, Element};

use crate::numbers::ChipNumbers;

/// One chip's array of numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct ChipValue {
    /// What it is.
    pub of: ArrayType,
    /// Its elements, the last dimension running fastest.
    pub numbers: ChipNumbers,
    /// The marks, one an element. `None`: no element has one.
    pub marks: Option<Vec<bool>>,
    /// How many of the first elements belong to nobody, as the first entry of a store does. 0 for
    /// what is no store.
    pub nobodys: usize,
}

impl ChipValue {
    /// A value without marks.
    pub fn new(of: ArrayType, numbers: ChipNumbers) -> Self {
        ChipValue {
            of,
            numbers,
            marks: None,
            nobodys: 0,
        }
    }

    /// The same with these marks, which are left out when there are none.
    pub fn marked(mut self, marks: Option<Vec<bool>>) -> Self {
        self.marks = marks.filter(|m| m.contains(&true));
        self
    }

    /// Whether element `at` has a mark.
    pub fn is_marked(&self, at: usize) -> bool {
        self.marks
            .as_ref()
            .is_some_and(|m| m.get(at) == Some(&true))
    }

    /// Element `at` as an integer; 0 where there is none.
    pub fn whole(&self, at: usize) -> i64 {
        match &self.numbers {
            ChipNumbers::Whole(x) => x.get(at).copied().unwrap_or(0),
            ChipNumbers::Real(_) => 0,
        }
    }

    /// Makes it a store whose first entry belongs to nobody, as every element of that entry is
    /// marked.
    pub fn store(self) -> Self {
        let entries = self.of.dims.first().copied().unwrap_or(1).max(1) as usize;
        let own = self.numbers.len() / entries;
        self.nobodys(own)
    }

    /// The same with the first `n` elements marked as nobody's.
    pub fn nobodys(mut self, n: usize) -> Self {
        self.nobodys = n;
        if n > 0 {
            let len = self.numbers.len();
            let marks = self.marks.get_or_insert_with(|| vec![false; len]);
            marks[..n].fill(true);
        }
        self
    }

    /// The first marked element that is not nobody's own.
    pub fn first_marked(&self) -> Option<usize> {
        let marks = self.marks.as_ref()?;
        let at = marks.iter().skip(self.nobodys).position(|m| *m)?;
        Some(at + self.nobodys)
    }

    /// As a chip leaves an array that a program gives: in `Bf16` a number below the least normal
    /// one becomes 0 and what is not a number becomes the quiet one, each with its sign, also where
    /// no operation wrote it. The other types keep every bit (measured on the chips).
    pub fn settled(mut self) -> Self {
        if let (Element::Bf16, ChipNumbers::Real(x)) = (self.of.element, &mut self.numbers) {
            for x in x {
                if x.is_nan() {
                    *x = f32::from_bits(x.to_bits() & 0x8000_0000 | 0x7FC0_0000);
                } else if x.is_subnormal() {
                    *x = 0f32.copysign(*x);
                }
            }
        }
        self
    }
}
