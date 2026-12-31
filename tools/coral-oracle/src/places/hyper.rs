//! The two mixings of DeepSeek-V4's hidden row ([`crate::oracle::hyper`]) by their formulas.
use super::formula_context::FormulaContext;
use super::number::Number;
use super::{number, weight, Formula};
use crate::judge::stored::Elem::{Bf16, F32};

/// The copies mixed into one row. The words of both: copies, width, format.
pub(crate) const IN: Formula = Formula {
    id: "coral/hyper-in",
    value: mixed_in,
    exact: mixed_in,
    moves: mixed_in,
    ports: |w| vec![number(Bf16, w[0] * w[1], w[1]), weight(F32, w[0], w[0])],
    not_for: more_copies,
    unseen: &[],
};

/// The new copies.
pub(crate) const OUT: Formula = Formula {
    id: "coral/hyper-out",
    value: mixed_out,
    exact: mixed_out,
    moves: mixed_out,
    ports: |w| {
        let (k, n) = (w[0], w[1]);
        vec![
            number(Bf16, n, n),
            number(Bf16, k * n, n),
            weight(F32, k, k),
            weight(F32, k * k, k),
        ]
    },
    not_for: more_copies,
    unseen: &[],
};

/// The line of tolerance of both is for a sum of 15 products at most.
fn more_copies(w: &[usize]) -> Option<&'static str> {
    (w[0] > 14).then_some("the operator's line is for 14 copies at most")
}

/// Number `e` of the row: each copy's number `e` times the copy's weight, added.
fn mixed_in<X: Number>(cx: &FormulaContext<'_, X>, w: &[usize]) -> Vec<X> {
    let (k, n) = (w[0], w[1]);
    let (x, by) = (cx.port("copies", 0, [k, n]), cx.port("weights", 1, [k]));
    (0..n)
        .map(|e| cx.sum("sum", k, |c| cx.factor("weight", by.at([c])) * x.at([c, e])))
        .collect()
}

/// Number `e` of new copy `c`: the half's result times the copy's weight, and each old copy `i`
/// times number `(i, c)` of the matrix.
fn mixed_out<X: Number>(cx: &FormulaContext<'_, X>, w: &[usize]) -> Vec<X> {
    let (k, n) = (w[0], w[1]);
    let (x, old) = (cx.port("half", 0, [n]), cx.port("old-copies", 1, [k, n]));
    let (by, m) = (cx.port("weights", 2, [k]), cx.port("matrix", 3, [k, k]));
    let one = |c: usize, e: usize| {
        let half = cx.term(
            "part-of-the-half",
            cx.factor("weight", by.at([c])) * x.at([e]),
        );
        cx.sum_on("sum", half, k, |i| {
            cx.factor("share", m.at([i, c])) * old.at([i, e])
        })
    };
    (0..k * n).map(|at| one(at / n, at % n)).collect()
}
