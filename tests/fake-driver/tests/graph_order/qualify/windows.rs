//! **A step with one request as long as the server lets one be**, for each step of
//! [`steps`](super::steps): a line of the attention says the longest window, and a step that only
//! fills its class reads a few thousand rows. No GPU is here.
use super::steps::{self, Step};
use coral_plan_ir::data::{AssertData, ContractData, LinearData};
use std::collections::BTreeMap;

/// **Whether a step may get the longest request, and where that one ends** ([`grown`]). A contract
/// may give the rows of whole pages to one kernel and those behind the last whole page to another,
/// as Llama's and Gemma's attention on the MI210 do. Beside a text that ends its page the second
/// one has no row of it, and beside one that ends inside a page the first one does not see the last
/// page: so a plan has a step of each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Longest {
    No,
    /// It has all rows that a request may have, and its last one is its page's last one.
    EndsItsPage,
    /// It has half a page less.
    EndsInside,
}

impl Longest {
    /// Whether the step may get it.
    #[must_use]
    pub fn may(self) -> bool {
        self != Longest::No
    }
}

/// A step, why a further one of its plan is not taken, and whether it may get the longest request
/// ([`grown`]).
pub type Taken = (Step, Option<&'static str>, Longest);

/// **The steps that a run takes for the plans of `served`** ([`steps::steps_of`]): each full one
/// with why a further one of its plan is not taken, and after it those that are
/// ([`steps::beside`]). `asked`: the command wants these. `pages` pages of `cells` rows are there,
/// and a request has `most` rows at the most.
///
/// The full step gets the longest request, which ends its page there. **The one that does not fill
/// its plan gets it half a page shorter**, a request alone too: its last rows stand behind its last
/// whole page, and after them are cells of its own page, where an earlier owner of the page may
/// have left something.
#[must_use]
#[allow(dead_code, reason = "not every test of the windows asks it")]
pub fn taken(
    served: &[((usize, usize), bool)],
    recurrent_states: bool,
    asked: bool,
    (pages, cells, most): (usize, usize, usize),
) -> Vec<Taken> {
    let mut out = vec![];
    for full in steps::steps_of(served, recurrent_states, cells) {
        let of = |p: Step| (steps::left_out(&p, asked, pages, cells, most), p);
        let (taken, left): (Vec<_>, Vec<_>) = steps::beside(&full, cells)
            .into_iter()
            .map(of)
            .partition(|x| x.0.is_none());
        let part = steps::part(&full, cells);
        out.push((full, left.first().and_then(|x| x.0), Longest::EndsItsPage));
        let grows = |p: &Step| {
            if Some(p) == part.as_ref() {
                Longest::EndsInside
            } else {
                Longest::No
            }
        };
        out.extend(taken.into_iter().map(|(_, p)| (p.clone(), None, grows(&p))));
    }
    out
}

/// A plan that a run asks: its number, and its size with whether it takes tokens of a prompt.
pub type ServedPlan = (usize, ((usize, usize), bool));

/// **[`taken`] with the number of the plan beside each step**, the small plans first. A target may
/// have two plans of one size, each with another kernel for the same records: both have their
/// steps, and a size does not say whose a step is.
#[must_use]
#[allow(dead_code, reason = "not every test of the windows asks it")]
pub fn taken_by_plan(
    served: &[ServedPlan],
    recurrent_states: bool,
    asked: bool,
    pool: (usize, usize, usize),
) -> Vec<(usize, Taken)> {
    let mut all = served.to_vec();
    all.sort_unstable_by_key(|(plan, ((requests, rows), prompts))| {
        (*rows, *requests, *prompts, *plan)
    });
    let of = |(plan, size)| {
        taken(&[size], recurrent_states, asked, pool)
            .into_iter()
            .map(move |step| (plan, step))
    };
    all.into_iter().flat_map(of).collect()
}

/// **`step` as it is asked for contracts that read or write kept rows**, if it may grow: with the
/// longest request ([`longest`]). `None` too where each of its requests begins: none has rows
/// before it then, and its length is its plan's. One that is to end inside a page gives up half a
/// page of the rows before the step, or stays the longest where it has not so many. `None` where
/// the step may not grow.
#[must_use]
#[allow(dead_code, reason = "not every test of the windows asks it")]
pub fn grown(
    step: &Step,
    ends: Longest,
    places: usize,
    pages: usize,
    cells: usize,
    past: usize,
) -> Option<Step> {
    let begins = step.requests.iter().all(|r| r.1 == 0);
    if begins || !ends.may() {
        return None;
    }
    let mut long = longest(step, places, pages, cells, past)?;
    let last = long.requests.last_mut()?;
    if ends == Longest::EndsInside && last.0 > step.requests.last()?.0 + cells / 2 {
        *last = (last.0 - cells / 2, last.1 - cells / 2);
    }
    Some(long)
}

/// `step` with its last request as long as it may be beside the others: `places` rows at the most,
/// and what the others leave of a pool of `pages` pages of `cells` rows. The rows that the step
/// takes in stay the same ones; the request has more before them. So its last row is its page's
/// last one, and with the pool's last page the pool's last row: of all steps this one has it.
/// `None` where the others leave no page more than it has. `past`: so many places behind its rows a
/// draft pass writes, on pages of the pool too, so where the pool is what bounds the request it
/// ends so many rows before its page's end.
#[must_use]
pub fn longest(
    step: &Step,
    places: usize,
    pages: usize,
    cells: usize,
    past: usize,
) -> Option<Step> {
    let (&(all, before), others) = step.requests.split_last()?;
    let beside: usize = others
        .iter()
        .map(|(all, _)| (all + past).div_ceil(cells))
        .sum();
    let most = places.min((pages.checked_sub(beside)? * cells).checked_sub(past)?);
    let mut requests = others.to_vec();
    requests.push((most, most.checked_sub(all - before)?));
    (most > all).then_some(Step { requests, ..*step })
}

/// **Whether a request of `had` rows is the longest that the session lets in**, where the store has
/// `places` rows for one, on pages of `cells`: none may use the last page, for the draft tokens
/// behind it could run past the last place.
#[must_use]
pub fn is_the_longest(had: u64, places: u64, cells: u64) -> bool {
    places > cells && had >= places - cells
}

/// **The step for the plan of `size` with the longest request that one can have there**, of `rows`
/// rows: beside the fewest others that the plan takes, `fewest` with the rows of such a step
/// ([`coral_oracle::longest::longest_in`]). Each other one begins with a word, or goes on by its
/// second where the plan takes `running` requests alone, on one page. `None` where the request
/// would have no row before the step.
#[must_use]
pub fn beside_fewest(
    size: (usize, usize),
    running: bool,
    fewest: (usize, usize),
    rows: usize,
) -> Option<Step> {
    let others = fewest.0.checked_sub(1)?;
    let live = fewest.1.checked_sub(others)?;
    let mut requests = vec![if running { (2, 1) } else { (1, 0) }; others];
    requests.push((rows, rows.checked_sub(live).filter(|before| *before > 0)?));
    Some(Step {
        size,
        running,
        requests,
    })
}

/// **Whether a fact at the entry of `c` bounds a word by the longest request**, of `rows` rows: a
/// length may be so many, and the position of a row one less. Such a word stands at its edge in a
/// step with that request alone, whether or not the contract reads kept rows. In a plan whose
/// requests stay shorter than the fact allows no step has it there, and nothing is asked for it.
#[must_use]
pub fn bounded_by_the_longest(c: &ContractData, rows: usize) -> bool {
    let Ok(rows) = i64::try_from(rows) else {
        return false;
    };
    let plain = |l: &LinearData| l.terms.is_empty() && l.stride_terms.is_empty();
    c.events.iter().flat_map(|e| &e.int_pre).any(|f| {
        let AssertData::AllHold { conclusion, .. } = f else {
            return false;
        };
        matches!(&conclusion.words[..], [(-1, _)])
            && plain(&conclusion.linear)
            && [rows - 1, rows].contains(&conclusion.linear.constant)
    })
}

/// The window that attention with the words `words` looks at, if it is a sliding one: mask 2, and
/// its rows.
#[must_use]
pub fn sliding(id: &str, words: &[u64]) -> Option<usize> {
    let slides =
        matches!(id, "coral/attention" | "coral/attention-scaled") && words.get(4) == Some(&2);
    words
        .get(5)
        .filter(|_| slides)
        .and_then(|w| usize::try_from(*w).ok())
}

/// An operator of a contract.
#[derive(Clone, Debug)]
pub struct Operator<'o> {
    pub id: &'o str,
    pub words: &'o [u64],
    /// Of each operand the input port, if it is one.
    pub inputs: Vec<Option<usize>>,
}

/// **The input ports whose second coordinate is a position under a sliding window**, each with the
/// window's rows: the keys and the values of such an attention, its second and third operand. Of
/// any other port, as the queries or a table, that coordinate is something else, and no window says
/// a thing of it.
#[must_use]
pub fn windowed(body: &[Operator<'_>]) -> BTreeMap<usize, usize> {
    let of = |o: &Operator<'_>| {
        let window = sliding(o.id, o.words);
        let ports: Vec<usize> = o.inputs.iter().skip(1).take(2).copied().flatten().collect();
        ports.into_iter().filter_map(move |p| Some((p, window?)))
    };
    body.iter().flat_map(of).collect()
}

/// The most steps of [`edges`].
pub const EDGES: usize = 2;

/// **The steps beside `step` in which the last request's window of `window` rows begins at a page's
/// edge, and in its middle.** The request gives up rows before the step for it. A step that is one
/// of them already is not repeated; none is needed where the request takes in a page of rows or
/// more, whose windows begin at each place of one.
#[must_use]
pub fn edges(step: &Step, window: usize, cells: usize) -> Vec<Step> {
    let Some((&(all, before), others)) = step.requests.split_last() else {
        return vec![];
    };
    let live = all - before;
    if live >= cells || all <= window + cells {
        return vec![];
    }
    let at = |place: usize| all - ((all - window) + cells - place) % cells;
    let shorter = [0, cells / 2].map(at).into_iter().filter(|n| *n != all);
    let of = |n: usize| Step {
        requests: [others, &[(n, n - live)]].concat(),
        ..*step
    };
    shorter.map(of).collect()
}
