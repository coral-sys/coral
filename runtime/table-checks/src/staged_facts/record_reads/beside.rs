//! **The lists that part a step's requests between two kernels, found in a plan's facts**
//! (`InboxReadWalk::find_beside`): which list each table is, where it lies, and of which store of
//! states.
//!
//! A step that takes pieces of prompts beside requests with proposed tokens says of each list, for
//! the requests on its side, which word of the step's own tables it repeats. One such fact tells
//! the list: its guard says which side, with how many rows a request with a state before it changes
//! sides, and its conclusion which table it repeats, at how many words a request ([`list_of`]).
//! `to` is the store's table of the units that a request writes, `K` of them, and `starts` that of
//! the requests' first rows.
//!
//! | the guard | the conclusion | the list |
//! |---|---|---|
//! | at most `K has[r]` rows | `x[K r + j] == to[K r + j]` | the short requests' units |
//! | at most `K has[r]` rows | `x[(K + 1) r + j] == to[K r + j]` | the same with the old unit behind them |
//! | at most `K has[r]` rows | `x[r] == starts[r]` | the short requests' starts |
//! | more than `K has[r]` rows | `x[r] == to[K r + K - 1]` | the unit of a piece's state |
//! | more than `(K - 1) has[r]` rows | `x[r] == to[K r + K - 1]` | the unit of every request's last state |
//! | more than `K has[r]` rows | `x[r] == starts[r]` | the pieces' starts |
//!
//! **Nothing rests on this file being right.** A fact in another form finds no list; then nobody
//! fills its words, and verified startup refuses the plan. A list that is taken for another one has
//! words that the plan's facts refuse, when the block of a step is judged. Refused here: one table
//! that two facts make two lists.
use super::super::record_write_beside::{SplitListTable, SplitListRole};
use super::super::record_write_states::StateWritePlan;
use super::super::record_writer::{BlocksCause, WriterFault};
use super::{contract_of, Filled, InboxReadWalk};
use coral_plan_ir::data::{
    kind_width, AffineData, AssertData, DeploymentData, LinearData, VarData, WordData,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::{is_filled, lemma_filled_more, lemma_one_run, table_has},
    coral_plan_ir::bounds::input_bounds_ok,
};

verus! {

/// Which requests a fact speaks of: those with at most `most` rows behind a state (`short`), and
/// none without one; or all others.
#[derive(Clone, Copy)]
struct Side {
    short: bool,
    most: i64,
}

/// Which table of the store a list repeats.
#[derive(Clone, Copy)]
enum Repeats {
    /// Its units, from this one of a request on, by the coordinate of a request's words in the list
    /// if there is one.
    Units { from: i64, each: bool },
    /// The first rows of its requests.
    Starts,
}

/// The factors of the first two coordinates in `l`, if it has no other terms.
fn factors(l: &LinearData) -> (r: Option<(i64, i64)>) {
    if !l.stride_terms.is_empty() {
        return None;
    }
    let (mut by_request, mut word) = (0i64, 0i64);
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms@.len() - i,
    {
        let c = l.terms[i].0;
        match &l.terms[i].1 {
            VarData::Dim(0) if by_request == 0 => by_request = c,
            VarData::Dim(1) if word == 0 => word = c,
            _ => return None,
        }
        i += 1;
    }
    Some((by_request, word))
}

/// The two words that `a` says to be one, in either half of an equality.
fn equal_words(a: &AffineData) -> (r: Option<(&WordData, &WordData)>) {
    if a.words.len() != 2 || a.linear.constant != 0 || factors(&a.linear) != Some((0, 0)) {
        return None;
    }
    let (x, y) = (a.words[0].0, a.words[1].0);
    if (x == 1 && y == -1) || (x == -1 && y == 1) {
        Some((&a.words[0].1, &a.words[1].1))
    } else {
        None
    }
}

/// Which list of a store with `keeps` units a request has `step` words a request, says it for
/// `side`, and repeats `of` there; and how many words a request it has. `each`: the fact has a
/// coordinate for the words of a request.
fn list_of(keeps: i64, side: Side, step: i64, each: bool, of: Repeats) -> (r: Option<SplitListRole>)
    requires
        0 <= keeps <= u32::MAX,
{
    let all = keeps - 1;
    match of {
        Repeats::Starts if step == 1 && !each && side.most == keeps => Some(
            if side.short {
                SplitListRole::WordStarts
            } else {
                SplitListRole::RunStarts
            },
        ),
        Repeats::Units { from: 0, each: true } if each && side.short && side.most
            == keeps => if step == keeps {
            Some(SplitListRole::WordTo)
        } else if step == keeps + 1 {
            Some(SplitListRole::WordPlaces)
        } else {
            None
        },
        Repeats::Units { from, each: false } if from == all && step == 1 && !each
            && !side.short => if side.most == keeps {
            Some(SplitListRole::RunUnits)
        } else if side.most == all {
            Some(SplitListRole::LastUnits)
        } else {
            None
        },
        _ => None,
    }
}

/// How many words the list has for a class of `rows` requests.
fn words_in(w: SplitListRole, requests: u32, keeps: u32) -> (r: Option<u32>) {
    match w {
        SplitListRole::LastUnits | SplitListRole::RunUnits => Some(requests),
        SplitListRole::RunStarts | SplitListRole::WordStarts => requests.checked_add(1),
        SplitListRole::WordTo => requests.checked_mul(keeps),
        SplitListRole::WordPlaces => requests.checked_mul(keeps.checked_add(1)?),
    }
}

/// Some of the first `n` lists has byte `b` among its words.
#[verifier::opaque]
spec fn beside_have(ts: Seq<SplitListTable>, n: int, b: int) -> bool {
    exists|j: int|
        0 <= j < n && table_has((#[trigger] ts[j]).at as int, ts[j].n as int, ts[j].kind, b)
}

/// Whether two lists are one of the six.
fn is_same_list_kind(x: SplitListRole, y: SplitListRole) -> (r: bool) {
    matches!(
        (x, y),
        (SplitListRole::LastUnits, SplitListRole::LastUnits) | (SplitListRole::WordTo, SplitListRole::WordTo) | (SplitListRole::RunUnits, SplitListRole::RunUnits)
            | (SplitListRole::RunStarts, SplitListRole::RunStarts) | (SplitListRole::WordStarts, SplitListRole::WordStarts) | (SplitListRole::WordPlaces, SplitListRole::WordPlaces)
    )
}

/// Adds a list, or sees that it is there. Two facts on one table have to make one list of it.
fn add_list(ts: &mut Vec<SplitListTable>, x: SplitListTable) -> (r: Result<(), WriterFault>) {
    let mut i: usize = 0;
    while i < ts.len()
        decreases ts@.len() - i,
    {
        let t = &ts[i];
        if t.at == x.at {
            return if t.store == x.store && t.n == x.n && is_same_list_kind(t.word, x.word) {
                Ok(())
            } else {
                Err(WriterFault::Blocks { at: x.at, cause: BlocksCause::Twice })
            };
        }
        i += 1;
    }
    ts.push(x);
    Ok(())
}

impl InboxReadWalk<'_> {
    /// Which side of store `s` the guard `g` names: of a request's own start, the next one's and
    /// the word `has`, each once.
    fn side_of(&self, g: &AffineData, s: &StateWritePlan) -> (r: Option<Side>) {
        let (starts, kind) = s.starts_at?;
        let next = starts.checked_add(kind_width(&kind) as usize)?;
        if g.words.len() != 3 || factors(&g.linear) != Some((0, 0)) {
            return None;
        }
        let (mut own, mut behind, mut has) = (0i64, 0i64, 0i64);
        let mut i: usize = 0;
        while i < g.words.len()
            decreases g.words@.len() - i,
        {
            let (c, w) = (g.words[i].0, &g.words[i].1);
            let at = self.place_of(w)?;
            if factors(&w.index) != Some((1, 0)) {
                return None;
            }
            if at == starts {
                own = c;
            } else if at == next {
                behind = c;
            } else if at == s.has_at {
                has = c;
            } else {
                return None;
            }
            i += 1;
        }
        if own == 1 && behind == -1 && has > 0 && g.linear.constant == 0 {
            Some(Side { short: true, most: has })
        } else if own == -1 && behind == 1 && has < 0 && has > i64::MIN && g.linear.constant == -1 {
            Some(Side { short: false, most: 0 - has })
        } else {
            None
        }
    }

    /// Which table of store `s` the word `y` is of.
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn repeats(&self, y: &WordData, s: &StateWritePlan) -> (r: Option<Repeats>) {
        let (at, by) = (self.place_of(y)?, factors(&y.index)?);
        if let Some((starts, _)) = s.starts_at {
            if at == starts && by.0 == 1 && by.1 == 0 {
                return Some(Repeats::Starts);
            }
        }
        let width = kind_width(&s.kind) as usize;
        if at < s.to_at || by.0 != s.keeps as i64 || by.1 < 0 || by.1 > 1 {
            return None;
        }
        let from = (at - s.to_at) / width;
        if from >= s.keeps as usize || (at - s.to_at) % width != 0 {
            return None;
        }
        Some(Repeats::Units { from: from as i64, each: by.1 == 1 })
    }

    /// The list whose words the word `x` begins, if the fact says for `side` of store `s` that they
    /// repeat what `y` names.
    fn beside_at(&self, s: &StateWritePlan, side: Side, x: &WordData, y: &WordData) -> (r: Option<
        SplitListTable,
    >) {
        let (step, each) = factors(&x.index)?;
        if each != 0 && each != 1 {
            return None;
        }
        let word = list_of(s.keeps as i64, side, step, each == 1, self.repeats(y, s)?)?;
        let n = words_in(word, s.requests, s.keeps)?;
        let (at, _, end) = self.table_at(x, 1, n as u64)?;
        if end < at || self.taken(at, (end - at) as u64) {
            return None;
        }
        Some(SplitListTable { store: s.store, keeps: s.keeps, word, at, kind: x.kind, n })
    }

    /// Takes in what fact `a` says of such a list, of any of the stores.
    fn add_beside(
        &self,
        a: &AssertData,
        states: &[StateWritePlan],
        ts: &mut Vec<SplitListTable>,
    ) -> (r: Result<(), WriterFault>) {
        let (rank, bounds, guards, conclusion) = match a {
            AssertData::AllHold { rank, bounds, guards, conclusion } => (
                rank,
                bounds,
                guards,
                conclusion,
            ),
            _ => return Ok(()),
        };
        if *rank != bounds.len() as u64 || bounds.is_empty() || bounds.len() > 2 || guards.len()
            != 1 {
            return Ok(());
        }
        let Some((x, y)) = equal_words(conclusion) else {
            return Ok(());
        };
        let mut i: usize = 0;
        while i < states.len()
            invariant
                guards@.len() == 1,
            decreases states@.len() - i,
        {
            let s = &states[i];
            if let Some(side) = self.side_of(&guards[0], s) {
                let found = match self.beside_at(s, side, x, y) {
                    None => self.beside_at(s, side, y, x),
                    found => found,
                };
                if let Some(t) = found {
                    return add_list(ts, t);
                }
            }
            i += 1;
        }
        Ok(())
    }

    /// `add_beside` of each fact of a list.
    fn add_besides(
        &self,
        xs: &[AssertData],
        states: &[StateWritePlan],
        ts: &mut Vec<SplitListTable>,
    ) -> (r: Result<(), WriterFault>) {
        let mut i: usize = 0;
        while i < xs.len()
            decreases xs@.len() - i,
        {
            self.add_beside(&xs[i], states, ts)?;
            i += 1;
        }
        Ok(())
    }

    /// **The lists that part the requests of plan `q` between two kernels**, from the entry facts
    /// of all its events, and the bytes of their words, which count as filled from now on.
    pub(super) fn find_beside(
        &mut self,
        d: &DeploymentData,
        q: usize,
        states: &[StateWritePlan],
    ) -> (r: Result<Vec<SplitListTable>, WriterFault>)
        requires
            input_bounds_ok(*d),
            q < d.plans@.len(),
    {
        let units = &d.plans[q].units;
        let mut ts: Vec<SplitListTable> = Vec::new();
        let mut u: usize = 0;
        while u < units.len()
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                *units == d.plans@[q as int].units,
            decreases units@.len() - u,
        {
            let k = contract_of(d, q, u);
            let mut j: usize = 0;
            while j < k.events.len()
                decreases k.events@.len() - j,
            {
                self.add_besides(k.events[j].int_pre.as_slice(), states, &mut ts)?;
                j += 1;
            }
            u += 1;
        }
        if !push_lists(&mut self.spans, ts.as_slice()) {
            return Err(WriterFault::Blocks { at: 0, cause: BlocksCause::Twice });
        }
        Ok(ts)
    }
}

/// Adds the words of the lists: **the bytes that count as filled for them are those that their
/// writer writes**, these and no others. `false`: a list with no word, or one that does not end
/// before the last number of the machine.
fn push_lists(spans: &mut Vec<Filled>, ts: &[SplitListTable]) -> (r: bool)
    ensures
        r ==> forall|b: int| #[trigger]
            is_filled(final(spans)@, b) <==> is_filled(old(spans)@, b) || beside_have(
                ts@,
                ts@.len() as int,
                b,
            ),
{
    let mut j: usize = 0;
    assert(forall|b: int| !#[trigger] beside_have(ts@, 0, b)) by {
        reveal(beside_have);
    }
    while j < ts.len()
        invariant
            j <= ts@.len(),
            forall|b: int| #[trigger]
                is_filled(spans@, b) <==> is_filled(old(spans)@, b) || beside_have(
                    ts@,
                    j as int,
                    b,
                ),
        decreases ts@.len() - j,
    {
        let t = &ts[j];
        let len = match (t.n as u64).checked_mul(kind_width(&t.kind)) {
            Some(len) if 0 < len && len <= (usize::MAX - t.at) as u64 => len as usize,
            _ => return false,
        };
        let x = Filled { from: t.at, to: t.at + len, step: len, len };
        proof {
            lemma_filled_more(spans@, x);
            lemma_one_run(x);
            lemma_lists_more(ts@, j as int);
        }
        spans.push(x);
        j += 1;
    }
    true
}

/// One more list.
proof fn lemma_lists_more(ts: Seq<SplitListTable>, n: int)
    requires
        0 <= n < ts.len(),
    ensures
        forall|b: int| #[trigger]
            beside_have(ts, n + 1, b) <==> beside_have(ts, n, b) || table_has(
                ts[n].at as int,
                ts[n].n as int,
                ts[n].kind,
                b,
            ),
{
    reveal(beside_have);
    assert forall|b: int| #[trigger]
        beside_have(ts, n + 1, b) <==> beside_have(ts, n, b) || table_has(
            ts[n].at as int,
            ts[n].n as int,
            ts[n].kind,
            b,
        ) by {
        if table_has(ts[n].at as int, ts[n].n as int, ts[n].kind, b) {
            assert(table_has(ts[n].at as int, ts[n].n as int, ts[n].kind, b) && n < n + 1);
        }
        if beside_have(ts, n, b) {
            let j = choose|j: int|
                0 <= j < n && table_has(
                    (#[trigger] ts[j]).at as int,
                    ts[j].n as int,
                    ts[j].kind,
                    b,
                );
            assert(0 <= j < n + 1 && table_has(ts[j].at as int, ts[j].n as int, ts[j].kind, b));
        }
    }
}

} // verus!
#[cfg(test)]
mod tests;
