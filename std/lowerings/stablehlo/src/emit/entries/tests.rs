//! The entry of a block against its meaning, worked out here number by number in f64.
use super::block_entry;
use crate::cases::{builder, given, on_one_chip, Given};
use crate::emit::experts::tests::uneven;
use crate::ir::{
    Element::{Bf16, Bool, F32},
    Val,
};
use crate::tests::near::{FUNCTION, F32_};
use crate::why::EmitError;

/// The entries of rows that see as many raw rows as `seen` says.
struct Entries {
    /// The tokens of a block.
    block: usize,
    /// Whether an entry reads the block before too.
    before: usize,
    /// The numbers of an entry.
    width: usize,
    /// How many raw rows each row has up to its own.
    seen: Vec<usize>,
    /// The numbers of the raw rows at every place, and their gates.
    values: Vec<f64>,
    gates: Vec<f64>,
}

impl Entries {
    /// Numbers of their own at every place. One row's gates are far apart: the exponential of the
    /// largest is over every f32.
    fn new(block: usize, before: usize, seen: &[usize]) -> Entries {
        let width = 3;
        let n = seen.len() * (1 + before) * block * (1 + before) * width;
        let mut gates = uneven(n, 5);
        let row = n / seen.len();
        gates[..row].iter_mut().for_each(|g| *g *= 60.0);
        Entries {
            block,
            before,
            width,
            seen: seen.to_vec(),
            values: uneven(n, 2),
            gates,
        }
    }

    /// The places of a row, and the numbers of a place.
    fn places(&self) -> (usize, usize) {
        (
            (1 + self.before) * self.block,
            (1 + self.before) * self.width,
        )
    }

    /// The places of row `i` that have a raw row.
    fn there(&self, i: usize) -> std::ops::Range<usize> {
        self.places().0 - self.seen[i]..self.places().0
    }

    /// Number `e` of the entry of row `i`, where `column` says which number of a place counts.
    fn number(&self, i: usize, e: usize, column: fn(&Entries, usize, usize) -> usize) -> f64 {
        let (most, all) = self.places();
        let at = |p: usize| (i * most + p) * all + column(self, p, e);
        let top = self.there(i).map(|p| self.gates[at(p)]);
        let top = top.fold(f64::NEG_INFINITY, f64::max);
        let raised = |p: usize| (self.gates[at(p)] - top).exp();
        let whole: f64 = self.there(i).map(raised).sum();
        let terms = self
            .there(i)
            .map(|p| raised(p) / whole * self.values[at(p)]);
        terms.sum()
    }

    /// The operator's: the half of its own block.
    fn own(&self, p: usize, e: usize) -> usize {
        p / self.block * self.width + e
    }

    /// All entries by some choice of the numbers.
    fn all(&self, column: fn(&Entries, usize, usize) -> usize) -> Vec<f64> {
        let one = |i: usize| (0..self.width).map(move |e| (i, e));
        let numbers = (0..self.seen.len()).flat_map(one);
        numbers.map(|(i, e)| self.number(i, e, column)).collect()
    }

    /// The three arrays. **A place without a raw row has no number**: what is made of it would be
    /// none either.
    fn inputs(&self) -> [Given; 3] {
        let (most, all) = self.places();
        let rows = self.seen.len();
        let is_there = |x: usize| self.there(x / most).contains(&(x % most));
        let masked = |x: &[f64]| -> Vec<f64> {
            let at = |(k, v): (usize, &f64)| if is_there(k / all) { *v } else { f64::NAN };
            x.iter().enumerate().map(at).collect()
        };
        let marks: Vec<f64> = (0..rows * most)
            .map(|x| f64::from(u8::from(is_there(x))))
            .collect();
        let shape = [rows as u64, most as u64, all as u64];
        [
            given(F32, &shape, masked(&self.values)),
            given(F32, &shape, masked(&self.gates)),
            given(Bool, &shape[..2], marks),
        ]
    }

    /// How far a number may be off: a share is of two exponentials that are right to `FUNCTION`,
    /// of a sum over the places and a division; then a product and a sum. No value is over 2.
    fn tolerance(&self) -> f64 {
        2.0 * (2.0 * FUNCTION + (2 * self.places().0 + 4) as f64 * F32_)
    }
}

#[test]
fn an_entry_is_the_mean_of_its_blocks_rows_by_their_gates() {
    // A full window; a block that has none before it; a block that is not whole; one raw row.
    for (name, x) in [
        ("4-with-before", Entries::new(4, 1, &[8, 4, 6, 1])),
        ("7", Entries::new(7, 0, &[7, 5, 2, 1])),
    ] {
        let wanted = x.all(Entries::own);
        let words = [x.block as u64, x.before as u64, x.width as u64, 1];
        let name = format!("block-entry-{name}");
        on_one_chip(
            &name,
            &x.inputs(),
            std::slice::from_ref(&wanted),
            x.tolerance(),
            |b, v| Ok(vec![block_entry(b, &words, 4, (v[0], v[1], v[2]))?]),
        );
        if x.before == 1 {
            // The halves the other way round, and always the first, are seen by the case.
            let other: fn(&Entries, usize, usize) -> usize =
                |x, p, e| (1 - p / x.block) * x.width + e;
            for column in [other, |_, _, e| e] {
                let wrong = x.all(column);
                let far = wanted.iter().zip(&wrong).map(|(a, b)| (a - b).abs());
                assert!(far.fold(0.0, f64::max) > 100.0 * x.tolerance());
            }
        }
    }
}

#[test]
fn rows_that_do_not_fit_are_refused() {
    let made = |words: &[u64], shapes: [(_, &[u64]); 3]| {
        let zeros =
            |(e, s): &(_, &[u64])| given(*e, s, vec![0.0; s.iter().product::<u64>() as usize]);
        let inputs: Vec<Given> = shapes.iter().map(zeros).collect();
        let mut b = builder(1, &inputs);
        block_entry(&mut b, words, 2, (Val(0), Val(1), Val(2)))
    };
    let (row, mark): (&[u64], &[u64]) = (&[2, 8, 6], &[2, 8]);
    let right = [(F32, row), (F32, row), (Bool, mark)];
    assert!(made(&[4, 1, 3, 1], right).is_ok());
    for (what, words, shapes) in [
        ("no block", [0, 1, 3, 1], right),
        ("two blocks before", [4, 2, 3, 1], right),
        ("the places of one block for two", [8, 1, 3, 1], right),
        ("no half of the numbers", [8, 0, 3, 1], right),
        ("a format that is none", [4, 1, 3, 2], right),
        (
            "gates in bf16",
            [4, 1, 3, 1],
            [(F32, row), (Bf16, row), (Bool, mark)],
        ),
        (
            "a mark of numbers",
            [4, 1, 3, 1],
            [(F32, row), (F32, row), (F32, mark)],
        ),
        (
            "a mark of fewer places",
            [4, 1, 3, 1],
            [(F32, row), (F32, row), (Bool, &[2, 4])],
        ),
    ] {
        let made = made(&words, shapes);
        assert!(
            matches!(made, Err(EmitError::Shape { .. })),
            "{what}: {made:?}"
        );
    }
}
