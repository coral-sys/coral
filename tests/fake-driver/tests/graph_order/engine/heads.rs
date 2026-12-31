//! **What a step reads of its request**: the rows that earlier steps took in, as K and V in its
//! pages and, for a model with recurrent layers, as states that the step then changes in place or
//! brings into another unit. A step made again of its units has to find those states as the step
//! found them, and not as it left them.
use super::ranges::{both, bytes, joined, without, Span};
use super::handed;
use super::{said, Bytes, Engine, Request, Setting};
use crate::drive::{
    admit, admit_with, half, kept_of, leave, placed, placed_at, plan_for, prompt, Client, Fixed,
    Half, Places, Running, GREEDY,
};
use crate::{gpu, say};
use coral_planner_lm::plan::PlanRole;
use std::collections::btree_map::{BTreeMap, Entry};

type R<T> = Result<T, String>;

/// Requests that the session let in, with the rows before their step taken in.
pub struct Heads {
    pub(super) clients: Vec<Client>,
    /// The state of each request that has rows, by its number: every region of it, on every GPU.
    pub recurrent_states: Vec<(usize, Vec<Span>)>,
    /// The pages in which those rows lie, whole.
    pub pages: Vec<Span>,
}

impl Heads {
    /// All states.
    pub fn all_states(&self) -> Vec<Span> {
        joined(
            self.recurrent_states
                .iter()
                .flat_map(|s| s.1.clone())
                .collect(),
        )
    }
}

/// The seed of the longest text's tokens, whatever step it is in and whichever of its requests has
/// it.
const LONG_TEXT: usize = 2000;

/// The first `rows` tokens of the longest text.
///
/// # Errors
/// More than any server takes.
pub fn long_text(rows: usize) -> R<Vec<u32>> {
    Ok(prompt(
        LONG_TEXT,
        u32::try_from(rows).map_err(said("the longest text"))?,
    ))
}

/// The seed of the words of those who only hand units round.
const HANDED: usize = 5000;
/// How often each of them may take in a page. With as many of them as the server has request slots,
/// so many turns hand out more units than any store has.
const TURNS: usize = 8;

/// The open session, as those who hand its units round see it: each has a prompt of `long` tokens.
struct Handing<'e, 's> {
    s: &'e mut Running,
    f: &'e Fixed<'s>,
    long: u32,
}

impl handed::UnitsByRequestSlot for Handing<'_, '_> {
    type One = Client;

    fn admit(&mut self, n: usize) -> R<Client> {
        admit_with(
            self.s,
            (&prompt(HANDED + n, self.long), GREEDY, vec![]),
            self.f.cells,
            true,
        )
    }

    fn step(&mut self, all: &mut [Client]) -> R<Vec<u64>> {
        let cells = usize::try_from(self.f.cells).map_err(said("a page"))?;
        all.iter_mut().for_each(|c| c.part = Some(self.f.cells));
        // One row of a prompt that goes on gives no token, and here all go on.
        let (plan, places) = placed(self.f, "the units", all.len(), all.len() * cells)?;
        Ok(
            half(self.s, self.f, ("the units", 0), (plan, &places), all)?
                .units
                .iter()
                .map(|m| m.leaves)
                .collect(),
        )
    }

    fn stays(&mut self, one: &Client) -> bool {
        self.s.stays(one).is_ok()
    }

    fn leaves(&mut self, one: Client) -> R<()> {
        leave(self.s, one)
    }
}

impl Engine<'_, '_> {
    /// **Whoever gets a request slot next gets the units `want` of the store of states**, one after
    /// the other ([`handed::next_units`]), so that a fact that bounds a unit from below is met at
    /// its edge. Each of those who hand them round takes in a page a step. `false`: they did not
    /// come, and all have left.
    ///
    /// The pages of the pool lie in another order after it.
    ///
    /// # Errors
    /// The session's, or a plan's that is not there.
    pub fn next_units(&mut self, want: &[u64]) -> R<bool> {
        self.restore()?;
        let cells = usize::try_from(self.f.cells).map_err(said("a page"))?;
        let most = usize::try_from((gpu::card().card.root.constants)().max_requests)
            .map_err(said("the request slots"))?;
        // Those and one more, with a page for each of their steps and one for a row more.
        if self.s.spare() < (most + 1) * (TURNS + 1) {
            return Ok(false);
        }
        let long = u32::try_from(TURNS * cells + 1).map_err(said("a prompt"))?;
        handed::next_units(
            &mut Handing {
                s: self.s,
                f: self.f,
                long,
            },
            (most, TURNS),
            want,
        )
    }

    /// **The first `rows` rows of the longest text come in, once for all steps that have it**
    /// ([`long_text`]), and the request that brought them in stays ([`Running::keep_text`]). They
    /// are whole pages, and none is a store's last one: that is for the step's own rows.
    ///
    /// # Errors
    /// The session's, or a plan's that is not there.
    pub fn keep_text(&mut self, rows: usize) -> R<()> {
        self.restore()?;
        let last_pages: Vec<u64> = self.f.plans.stores.iter().map(|s| s.units - 1).collect();
        for (store, last) in last_pages.iter().enumerate() {
            self.s.last_page_next(store, *last, self.f.cells)?;
        }
        let still = admit(self.s, &prompt(0, 1), self.f.cells)?;
        let ask = Request {
            tokens: long_text(rows + 1)?,
            before: rows,
            beside: vec![],
            part: None,
            drafts: false,
            settings: GREEDY,
            stays: false,
        };
        let mut tokens = ask.tokens.clone();
        let one = self
            .heads(&[ask])?
            .clients
            .pop()
            .ok_or("the text without its request")?;
        leave(self.s, still)?;
        tokens.truncate(rows);
        self.s.keep_text(one, tokens, last_pages);
        Ok(())
    }

    /// The most rows that one request may take in at once: those of the largest class for pieces of
    /// prompts, else one.
    fn piece(&self) -> usize {
        let of = |r: &PlanRole| match r {
            PlanRole::Serving(c) if c.tokens > c.requests => usize::try_from(c.tokens).ok(),
            _ => None,
        };
        self.f
            .plans
            .plans
            .iter()
            .filter_map(|p| of(&p.role))
            .max()
            .unwrap_or(1)
    }

    /// Whether a class takes several rows of one request.
    pub fn takes_pieces(&self) -> bool {
        self.piece() > 1
    }

    /// **Lets `asks` in and takes in the rows before their step**, each request by itself, in
    /// pieces as large as a plan takes.
    ///
    /// # Errors
    /// The session's, or a plan's that is not there.
    pub fn heads(&mut self, asks: &[Request]) -> R<Heads> {
        self.restore()?;
        let piece = self.piece();
        let admit = |a: &Request| {
            admit_with(
                self.s,
                (a.prompt(), a.settings, a.beside.clone()),
                self.f.cells,
                true,
            )
        };
        let mut clients = asks.iter().map(admit).collect::<R<Vec<Client>>>()?;
        let (mut recurrent_states, mut pages) = (vec![], vec![]);
        // Where the buffers of a plan lie hangs on the plan alone, and takes longer to work out
        // than the step: a text of 131,056 rows goes in by some 60 steps of one plan.
        let mut places_of: BTreeMap<usize, Vec<Places>> = BTreeMap::new();
        for (r, (c, a)) in clients.iter_mut().zip(asks).enumerate() {
            let mut left =
                a.before - usize::try_from(c.place).map_err(said("rows of the kept text"))?;
            while left > 0 {
                let now = left.min(piece);
                left -= now;
                c.part = Some(u32::try_from(now).map_err(said("rows before"))?);
                // One row of a prompt that goes on gives no token: a plan of as many rows as
                // requests refuses it, one for pieces takes it.
                let plan = plan_for(self.f.plans, 1, now.max(piece.min(2)))?;
                if let Entry::Vacant(new) = places_of.entry(plan) {
                    new.insert(placed_at(self.f, "a head", plan)?.1);
                }
                let places = &places_of[&plan];
                let one = std::slice::from_mut(&mut *c);
                let done = half(self.s, self.f, ("a head", 0), (plan, places), one)?;
                if left > 0 {
                    continue;
                }
                let mut mine = vec![];
                for (gpu, p) in places.iter().enumerate() {
                    let kept = kept_of(p, self.f)?;
                    let of = |s: &crate::probe::States, u: u64| Span {
                        gpu,
                        at: s.at + u * s.bytes,
                        bytes: s.bytes,
                    };
                    mine.extend(
                        kept.recurrent_states
                            .iter()
                            .flat_map(|s| done.units.iter().map(move |m| of(s, m.leaves))),
                    );
                    let own = kept.pages.pieces(&done.pages).into_iter();
                    pages.extend(own.map(|(at, n)| Span {
                        gpu,
                        at,
                        bytes: n as u64,
                    }));
                }
                recurrent_states.push((r, joined(mine)));
                if a.stays {
                    self.s.stays(c)?;
                }
            }
        }
        // Where a prompt goes on after the step, it takes in so many rows and no more.
        for (c, a) in clients.iter_mut().zip(asks) {
            c.part = a
                .part
                .map(u32::try_from)
                .transpose()
                .map_err(said("rows of a step"))?;
            if a.drafts {
                // The first row takes in the token that the model gave behind the prompt.
                c.drafts = a
                    .tokens
                    .get(a.before + 1..)
                    .ok_or("a request with draft tokens and no row for its last token")?
                    .to_vec();
            }
        }
        Ok(Heads {
            clients,
            recurrent_states,
            pages: joined(pages),
        })
    }

    /// That the step `done` goes on from each request's state where `heads` found it.
    pub(super) fn same_states(
        &self,
        heads: &[(usize, Vec<Span>)],
        done: &Half,
        gpus: &[crate::drive::Places],
    ) -> R<()> {
        for (r, was) in heads.iter().filter(|h| !h.1.is_empty()) {
            let unit = done.units.get(*r).and_then(|m| m.reads);
            let unit = unit.ok_or_else(|| format!("request {r} has no state in the step"))?;
            let mut now = vec![];
            for (gpu, p) in gpus.iter().enumerate() {
                let kept = kept_of(p, self.f)?;
                now.extend(kept.recurrent_states.iter().map(|s| Span {
                    gpu,
                    at: s.at + unit * s.bytes,
                    bytes: s.bytes,
                }));
            }
            if joined(now) != *was {
                return Err(format!("request {r} has another state in the step than its rows before were taken into"));
            }
        }
        Ok(())
    }
}

/// A byte of a pattern, by its address: every two and every four bytes are finite numbers.
fn mark(high: u8) -> impl Fn(u64) -> u8 {
    move |x| {
        if x % 2 == 1 {
            high
        } else {
            ((x / 2).wrapping_mul(37) & 0x7f) as u8
        }
    }
}

/// **The control of a step made again** ([`Engine::again`]), which a GPU where no kernel runs can
/// show too: before the step a pattern goes into the states and the pages of the rows before, after
/// it another one into the states, and then what the plan's units read of both has to be the first.
/// A request's rows of the step itself are left out: the step writes them.
///
/// # Errors
/// A byte that is another, by its unit; and states or pages of which no unit reads a byte.
pub fn found_again(e: &mut Engine<'_, '_>, asks: &[Request], rows: usize) -> R<()> {
    let (first, second) = (mark(0x3c), mark(0x3b));
    let h = e.heads(asks)?;
    let (recurrent_states, pages) = (h.all_states(), h.pages.clone());
    e.fill(&[recurrent_states.clone(), pages.clone()].concat(), &first)?;
    let plan = e.smallest(&h, rows)?;
    let s = e.take(h, plan)?;
    e.fill(&recurrent_states, &second)?;
    e.again(&s)?;
    let read = units_read(e, &s, &recurrent_states, &pages)?;
    let seen = check(e, &read, &first);
    // The control's own control: with the states as the step may have left them it has to see it.
    e.fill(&recurrent_states, &second)?;
    let blind = !recurrent_states.is_empty() && check(e, &read, &first).is_ok();
    e.leave(s)?;
    let (of_states, of_pages) = *seen.as_ref().unwrap_or(&(0, 0));
    say(&format!(
        "AGAIN: {rows} rows of requests with rows before; states {} bytes, their pages {}; read by units and as before the step: {of_states} and {of_pages}",
        bytes(&recurrent_states),
        bytes(&pages)
    ));
    seen?;
    if blind {
        return Err("the control does not see states that are not put back".into());
    }
    if (!recurrent_states.is_empty() && of_states == 0) || of_pages == 0 {
        return Err("no unit reads what earlier steps left".into());
    }
    Ok(())
}

/// A unit with the bytes of states and of pages that it reads.
type Reads = (usize, Vec<Span>, Vec<Span>);

/// For each unit that reads some of `recurrent_states` or of `pages` those bytes, but what a unit
/// of the plan may write.
fn units_read(
    e: &Engine<'_, '_>,
    s: &Setting,
    recurrent_states: &[Span],
    pages: &[Span],
) -> R<Vec<Reads>> {
    let units = e
        .units(s)
        .into_iter()
        .map(|n| Ok((n, e.unit(s, n)?)))
        .collect::<R<Vec<_>>>()?;
    let writes = joined(
        units
            .iter()
            .flat_map(|u| u.1.classes.may_write.clone())
            .collect(),
    );
    let old = without(pages, &writes);
    let of = |(n, u): &(usize, super::unit::Unit)| {
        let ins = joined(
            (0..u.contract().inputs.len())
                .flat_map(|p| u.input(p))
                .copied()
                .collect(),
        );
        (*n, both(&ins, recurrent_states), both(&ins, &old))
    };
    Ok(units
        .iter()
        .map(of)
        .filter(|x| !x.1.is_empty() || !x.2.is_empty())
        .collect())
}

/// That all of `read` holds `want`: the bytes of states and of pages that were looked at.
fn check(e: &mut Engine<'_, '_>, read: &[Reads], want: &dyn Fn(u64) -> u8) -> R<(u64, u64)> {
    let mut seen = (0, 0);
    for (n, recurrent_states, pages) in read {
        for (xs, sum) in [(recurrent_states, &mut seen.0), (pages, &mut seen.1)] {
            for Bytes { at, bytes } in e.get(xs)? {
                if let Some((x, b)) = (at.at..).zip(&bytes).find(|(x, b)| **b != want(*x)) {
                    return Err(format!(
                        "unit {n} reads {b} at {x} of GPU {}, before the step it was {}",
                        at.gpu,
                        want(x)
                    ));
                }
                *sum += at.bytes;
            }
        }
    }
    Ok(seen)
}
