//! **Whether a word of memory names the page that a cell lies in, through the guards of its view**:
//! `pool[page * p + row * i + ..]` where `list[t] == rows * p + i`. A kernel with such a view finds
//! its pages by a list, so no page has to be reserved for it. Verified startup asks the same of the
//! plan's data and proves what it needs (`row_named` in the engine's
//! `session::homes::reserved_pages`). A wrong answer here can only make it refuse the deployment.
use coral_plan_schema::data::{AffineWire, CellWire, LinearWire, VarWire, ViewWire};

/// The factor of coordinate `p` in `l`, which is not 0, and the most by which all other terms move
/// `l`. `None` unless `p` occurs exactly once and every other term is a coordinate with a constant
/// bound of at least 1.
fn page_term(l: &LinearWire, bounds: &[LinearWire], p: u64) -> Option<(i128, i128)> {
    let mut step = None;
    let mut rest: i128 = 0;
    for (c, v) in &l.terms {
        let VarWire::Dim(k) = v else { return None };
        if *k == p && step.is_none() {
            step = Some(i128::from(*c)).filter(|c| *c != 0);
            step?;
            continue;
        }
        let bound = bounds
            .get(*k as usize)
            .filter(|b| *k != p && b.terms.is_empty() && b.stride_terms.is_empty())?;
        if bound.constant < 1 {
            return None;
        }
        rest = rest.checked_add(
            i128::from(*c)
                .abs()
                .checked_mul(i128::from(bound.constant) - 1)?,
        )?;
    }
    step.filter(|_| l.stride_terms.is_empty())
        .map(|step| (step, rest))
}

/// Guard `h` is guard `g` with every sign flipped, and each has one word.
fn turned(g: &AffineWire, h: &AffineWire) -> bool {
    let (a, b) = (&g.linear, &h.linear);
    let ([(c, w)], [(d, x)]) = (&g.words[..], &h.words[..]) else {
        return false;
    };
    let minus = |x: i64, y: i64| i128::from(x) == -i128::from(y);
    a.stride_terms.is_empty()
        && b.stride_terms.is_empty()
        && minus(*c, *d)
        && w == x
        && minus(a.constant, b.constant)
        && a.terms.len() == b.terms.len()
        && a.terms
            .iter()
            .zip(&b.terms)
            .all(|((c, v), (d, u))| minus(*c, *d) && v == u)
}

/// The guard has one word, with a factor other than 0, and the word's place does not depend on
/// coordinate `p`.
fn word_still(g: &AffineWire, p: u64) -> bool {
    let [(c, w)] = &g.words[..] else { return false };
    let still = |v: &VarWire| match v {
        VarWire::Dim(k) => *k != p,
        VarWire::Param(_) => true,
        _ => false,
    };
    *c != 0 && w.index.stride_terms.is_empty() && w.index.terms.iter().all(|(_, v)| still(v))
}

/// A coordinate with this bound may have more than one value: the bound is a constant over 1, or it
/// grows with a parameter that can be large enough. `params` has the ranges of the plan's
/// parameters.
fn over_one(b: &LinearWire, params: &[(i64, i64)]) -> bool {
    b.stride_terms.is_empty()
        && match &b.terms[..] {
            [] => b.constant > 1,
            [(c, VarWire::Param(k))] => params.get(k.0 as usize).is_some_and(|(_, most)| {
                *c > 0
                    && b.constant >= 0
                    && i128::from(*c) * i128::from(*most) > 1 - i128::from(b.constant)
            }),
            _ => false,
        }
}

/// Two guards of `v` fix coordinate `p` by a word.
fn fixed(v: &ViewWire, p: u64) -> bool {
    v.guards.iter().any(|g| {
        word_still(g, p)
            && page_term(&g.linear, &v.bounds, p).is_some_and(|(step, rest)| rest < step.abs())
            && v.guards.iter().any(|h| turned(g, h))
    })
}

/// Whether two guards of `v` say that a word names the page of `page` bytes in which cell `x` lies,
/// in a plan whose parameters have the ranges `params`.
pub(super) fn page_named(params: &[(i64, i64)], v: &ViewWire, x: &CellWire, page: u64) -> bool {
    let l = &x.offset.linear;
    let page = i128::from(page);
    l.constant >= 0
        && l.terms.iter().all(|(c, _)| *c >= 0)
        && l.terms.iter().any(|(_, var)| {
            let VarWire::Dim(p) = var else { return false };
            v.bounds
                .get(*p as usize)
                .is_some_and(|b| over_one(b, params))
                && page_term(l, &v.bounds, *p).is_some_and(|(step, rest)| {
                    step == page
                        && rest
                            .checked_add(i128::from(l.constant) + i128::from(x.width))
                            .is_some_and(|whole| whole <= page)
                })
                && fixed(v, *p)
        })
}

#[cfg(test)]
mod tests;
