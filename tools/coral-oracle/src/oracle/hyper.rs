//! **The copies of DeepSeek-V4's hidden row** (hyper-connections, `coral-op-hyper-connections`):
//! the copies mixed into the one row that a half of a layer works on, and its result mixed back
//! into all of them. Each follows the operator's meaning, never a kernel.
//!
//! Every operand may carry an error bound: a kernel makes the weights and the matrix itself, and
//! may mix copies that it did not store.
use super::family::{by_formula, rounded, FamilyOp, FamilyOperator, PlacedOperand, Words};
use super::{Members, Value};
use crate::inputs::hyper as inputs;
use crate::judge::ops::rate;
use crate::judge::stored::Elem;
use crate::places::hyper::{IN, OUT};
use crate::places::{self, Formula};
use crate::policy::{share, PolicyRule, Size};

/// **A sum of a few products**: one unit of what is stored, and `2^-20` of the sizes of the terms.
/// vLLM's kernels (`mhc_post`, `mhc_fused`, `mhc_pre_norm`, `hc_head`) read copies of 16 bits and
/// weights of 32, add the products one after another in 32 bits, and round once, to store the sum.
/// A sum of `n` products is off by a little over `n 2^-24` of the terms at most, so this is enough
/// for 15; V4 has four and five, and the inputs refuse a contract with more than 8 copies. No share
/// of the row's largest number: beside a large one the small ones have to be right too.
const FEW: PolicyRule = PolicyRule {
    units: 1,
    shares: &[share(Size::Terms, 20)],
    most: None,
};

/// **The operators of this family.** Their values, their mistakes and most of their rows of numbers
/// come from their formulas (`places`).
pub const OPERATORS: &[FamilyOperator] = &[
    // Four products.
    by_formula(
        rounded(
            "coral/hyper-in",
            FEW,
            [
                0xc0, 0xcd, 0xf1, 0x6d, 0x22, 0xed, 0x51, 0x88, 0xb6, 0x9e, 0xa7, 0x33, 0xf1, 0x02,
                0xef, 0x91, 0xf1, 0x1d, 0x87, 0x2c, 0x38, 0xae, 0xe7, 0xbf, 0x9a, 0xb6, 0xf5, 0x88,
                0x93, 0xf8, 0xe6, 0x4b,
            ],
        ),
        "HyperIn",
        &[4, 8, 0],
        &IN,
        inputs::mixed_in,
    ),
    // Five products.
    by_formula(
        rounded(
            "coral/hyper-out",
            FEW,
            [
                0x42, 0xfd, 0x70, 0x3d, 0xf3, 0x3f, 0xb4, 0x0e, 0xa2, 0xf3, 0xe4, 0x7e, 0x41, 0x32,
                0xe8, 0xaa, 0x45, 0xfa, 0xbb, 0x52, 0x60, 0xf2, 0xeb, 0xd5, 0x18, 0x8a, 0xf8, 0xe6,
                0x9f, 0xfe, 0x25, 0x16,
            ],
        ),
        "HyperOut",
        &[4, 8, 0],
        &OUT,
        inputs::mixed_out,
    ),
];

/// **An operator of this family with its words.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HyperOp {
    /// `coral/hyper-in` (copies, width, format): the copies; a weight each.
    In {
        /// Copies of the row.
        copies: usize,
        /// Numbers of a copy.
        width: usize,
    },
    /// `coral/hyper-out` (copies, width, format): a half's result; the old copies; a weight each;
    /// the matrix.
    Out {
        /// Copies of the row.
        copies: usize,
        /// Numbers of a copy.
        width: usize,
    },
}

fn read(id: &str, w: &[u64]) -> Result<(HyperOp, Option<Elem>), String> {
    let words = Words::of(w, 3, 2)?;
    let (copies, width) = (words.size(0)?, words.size(1)?);
    if copies.checked_mul(width).is_none() || copies.checked_mul(copies).is_none() {
        return Err(format!(
            "{copies} copies of {width} numbers are too many to count"
        ));
    }
    let op = match id {
        "coral/hyper-in" => HyperOp::In { copies, width },
        "coral/hyper-out" => HyperOp::Out { copies, width },
        _ => return Err("the family has a row for it and does not read its words".into()),
    };
    Ok((op, words.format(2)?))
}

impl HyperOp {
    /// Its formula, with its words as sizes.
    fn formula(&self) -> (&'static Formula, [usize; 2]) {
        match *self {
            HyperOp::In { copies, width } => (&IN, [copies, width]),
            HyperOp::Out { copies, width } => (&OUT, [copies, width]),
        }
    }

    /// The value `v`, whose [`Value::also`] has the sizes of its terms, with the share of them that
    /// the operator's line gives.
    fn by_its_terms(&self, v: Value) -> Value {
        let rate = rate(self.id(), Size::Terms);
        Value {
            also: v.also.iter().map(|size| rate * size).collect(),
            ..v
        }
    }
}

impl FamilyOp for HyperOp {
    fn of_words(id: &str, w: &[u64]) -> Option<Result<(HyperOp, Option<Elem>), String>> {
        OPERATORS
            .iter()
            .any(|row| row.entry.id == id)
            .then(|| read(id, w))
    }

    fn id(&self) -> &'static str {
        match self {
            HyperOp::In { .. } => "coral/hyper-in",
            HyperOp::Out { .. } => "coral/hyper-out",
        }
    }

    /// One row, or one copy.
    fn row_len(&self) -> usize {
        match self {
            HyperOp::In { width, .. } | HyperOp::Out { width, .. } => *width,
        }
    }

    fn arity(&self) -> usize {
        match self {
            HyperOp::In { .. } => 2,
            HyperOp::Out { .. } => 4,
        }
    }

    fn takes_a_bound(&self, _: usize) -> bool {
        true
    }

    fn value(&self, args: &[Members<'_>]) -> Result<Value, String> {
        let (formula, w) = self.formula();
        places::evaluate_formula(formula, &w, args).map(|v| self.by_its_terms(v))
    }

    fn carried(
        &self,
        args: &[Members<'_>],
        _: &Value,
        moved: &[Option<&[f64]>],
    ) -> Result<Vec<f64>, String> {
        let (formula, w) = self.formula();
        places::moved(formula, &w, args, moved)
    }

    fn in_front(&self, result: &[Option<f64>]) -> Option<Vec<PlacedOperand>> {
        match *self {
            // Equal copies give the row times the sum of the weights.
            HyperOp::In { copies, .. } => Some(vec![(0, result.repeat(copies))]),
            // Nothing from the half, and each old copy goes into the new one of its own number
            // alone.
            HyperOp::Out { copies, width } => {
                let own = |i: usize| Some(if i / copies == i % copies { 1.0 } else { 0.0 });
                let matrix = (0..copies * copies).map(own).collect();
                Some(vec![
                    (0, vec![Some(0.0); width]),
                    (1, result.to_vec()),
                    (3, matrix),
                ])
            }
        }
    }
}

#[cfg(test)]
#[path = "hyper_tests.rs"]
pub(crate) mod tests;
