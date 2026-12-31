//! What the plan verifier asks of a contract's words, which no launch shows.
#![allow(dead_code, reason = "each test file uses some of it")]
use super::given::Given;
use super::hand::*;
use coral_plan_schema::data::*;

/// The words by which a view of a launch finds its bytes and of which the launch asks nothing. The
/// plan verifier takes such a word for written where a fact at that launch, over one index and
/// without a condition, speaks of its table's words from the first on.
pub fn unasked(of: &Given, events: &[EventWire]) -> Vec<String> {
    let by = |v: &ViewWire| {
        let all = v
            .guards
            .iter()
            .chain(v.cells.iter().chain(&v.write_units).map(|c| &c.offset));
        all.flat_map(|a| &a.words)
            .map(|(_, w)| w.buffer.0)
            .collect::<Vec<_>>()
    };
    let mut out = vec![];
    for (n, e) in events.iter().enumerate() {
        for word in e.reads.iter().chain(&e.writes).flat_map(by) {
            let first =
                |w: &WordWire| w.buffer.0 == word && w.index == sum(0, &[(1, VarWire::Dim(0))]);
            let said = |f: &AssertWire| matches!(f, AssertWire::AllHold { rank: 1, guards, conclusion: c, .. } if guards.is_empty() && c.words.iter().any(|(_, w)| first(w)));
            if !e.int_pre.iter().any(said) {
                out.push(format!("launch {n} finds its bytes by `{}`", of.name(word)));
            }
        }
    }
    out
}

/// How many facts of `of` hold for nobody: a number below 0 that no word and no live count moves. A
/// contract that asks one at its sizes is taken into no plan.
pub fn never(of: &Given) -> usize {
    let no = |f: &&AssertWire| matches!(f, AssertWire::AllHold { rank: 0, guards, conclusion: c, .. } if guards.is_empty() && c.words.is_empty() && c.linear.terms.is_empty() && c.linear.stride_terms.is_empty() && c.linear.constant < 0);
    of.contract
        .events
        .iter()
        .flat_map(|e| &e.int_pre)
        .filter(no)
        .count()
}

/// Whether `fact`, a sum of words, holds: `words` gives a buffer's word by the buffer's name and a
/// place, `live` the live counts by their parameters.
pub fn holds(
    of: &Given,
    fact: &AssertWire,
    live: &[i64],
    words: &dyn Fn(&str, usize) -> i64,
) -> bool {
    let AssertWire::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = fact
    else {
        panic!("another kind of fact: {fact:?}")
    };
    let linear = |l: &LinearWire, at: &[i64]| {
        assert!(l.stride_terms.is_empty(), "{l:?}");
        let term = |(by, v): &(i64, VarWire)| match v {
            VarWire::Dim(d) => by * at[*d as usize],
            VarWire::Param(p) => by * live[p.0 as usize],
            other => panic!("{other:?}"),
        };
        l.constant + l.terms.iter().map(term).sum::<i64>()
    };
    let value = |a: &AffineWire, at: &[i64]| {
        let word = |(by, w): &(i64, WordWire)| {
            by * words(
                of.name(w.buffer.0),
                usize::try_from(linear(&w.index, at)).expect("an index from 0 on"),
            )
        };
        linear(&a.linear, at) + a.words.iter().map(word).sum::<i64>()
    };
    let mut points = vec![vec![]];
    for b in bounds {
        let most = linear(b, &[]);
        points = points
            .iter()
            .flat_map(|p: &Vec<i64>| (0..most).map(|i| [&p[..], &[i]].concat()))
            .collect();
    }
    points
        .iter()
        .all(|p| guards.iter().any(|g| value(g, p) < 0) || value(conclusion, p) >= 0)
}
