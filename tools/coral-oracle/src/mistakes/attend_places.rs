//! **An attention over a step of many places, without an order**: every place of a picture reads
//! every place of it. A mistake of the list is one of a single query, so it is asked here place by
//! place, each place's own key the last one that it sees.
use super::{tensor, Items, Operands};
use crate::oracle::attention::Mask;
use crate::oracle::{Members, Op, Term};

/// The places of a step that are asked, from the first on and evenly apart, and the last one: with
/// every place a wrong result of 4,096 places would take minutes. The others stay right, which only
/// makes a mistake harder to see.
const ASKED: usize = 64;

/// The mistake `wrong` in an attention of one place, and in some places of a step that has many.
///
/// # Errors
/// `wrong`'s own, and a step of many places in which one does not see them all.
pub(super) fn each_place(
    words: &[u64],
    items: &Items<'_>,
    wrong: WrongFunction,
) -> Result<Vec<f64>, String> {
    if words.first() == Some(&1) {
        return wrong(words, items);
    }
    let id = if words.len() == 9 {
        "coral/attention-scaled"
    } else {
        "coral/attention"
    };
    let (Op::Attention(a), _) = Op::from_attributes(id, words)? else {
        return Err("no attention".into());
    };
    if a.mask != Mask::Full || a.skip {
        return Err("a step of many places in which one does not see them all".into());
    }
    let (row, member) = (a.heads * a.dim, a.kv_heads * a.dim);
    let places = |i: usize| -> Result<Vec<&[f64]>, String> {
        let of = items
            .own()
            .get(i)
            .ok_or_else(|| format!("no operand {i}"))?;
        Ok(of.0.iter().flat_map(|m| m.values.chunks(member)).collect())
    };
    let (q, k, v) = (tensor(items.own(), 0)?, places(1)?, places(2)?);
    let mut out = items.right().to_vec();
    if q.len() != a.places * row || out.len() != q.len() || k.len() < a.places || v.len() != k.len()
    {
        return Err(format!(
            "{} numbers of queries and {} keys for {words:?}",
            q.len(),
            k.len()
        ));
    }
    let one: Vec<u64> = [1].iter().chain(&words[1..]).copied().collect();
    // The step's own places are the last keys.
    let before = k.len() - a.places;
    for r in asked(a.places) {
        let own = before + r;
        let query = Members(vec![term(&q[r * row..][..row])]);
        let alone = [Operands(vec![query, turned(&k, own), turned(&v, own)])];
        let right = &items.right()[r * row..][..row];
        let asked = Items::new(&alone, &[0], 0, right).ok_or("no item")?;
        out[r * row..][..row].copy_from_slice(&wrong(&one, &asked)?);
    }
    Ok(out)
}

/// Which of `rows` rows are asked.
pub(super) fn asked(rows: usize) -> impl Iterator<Item = usize> {
    (0..rows)
        .step_by(rows.div_ceil(ASKED).max(1))
        .chain(rows.checked_sub(1))
}

/// The keys, or the values, of every place, that of place `own` last.
pub(super) fn turned<'a>(of: &[&'a [f64]], own: usize) -> Members<'a> {
    Members(
        of[own + 1..]
            .iter()
            .chain(&of[..=own])
            .map(|x| term(x))
            .collect(),
    )
}

/// A mistake's wrong function ([`super::Mistake::wrong`]).
pub(super) type WrongFunction = fn(&[u64], &Items<'_>) -> Result<Vec<f64>, String>;

pub(super) fn term(values: &[f64]) -> Term<'_> {
    Term {
        values,
        bounds: &[],
    }
}

#[cfg(test)]
#[path = "attend_places_tests.rs"]
mod tests;
