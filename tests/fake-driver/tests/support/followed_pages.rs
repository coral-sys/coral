//! **Whose tokens each page of the pool holds** ([`Follows`]), for runs on fake GPUs, whose kernels
//! compute nothing: a token there does not depend on what a page holds, so a request that reads
//! another one's page hears its own tokens all the same. Here each cell has the text that stands
//! before it and in it, as the records that went wrote it, and each record is asked whether every
//! cell that its rows read is their own text.
//!
//! What it does not see: whether a kernel reads the page that the session names, or writes it. It
//! asks the bookkeeping alone, by the session's own lists of pages.
use coral_runtime_requests::{EndWire, BatchedRequestResultWire, RequestSlot};
use std::collections::{BTreeMap, BTreeSet};

/// The cells of a page.
const CELLS: usize = 16;

/// What happened, so that a run in which something never did is not taken for an answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Events {
    /// Requests that went on after all the pages of their prompt that can be found, and after a
    /// part of them.
    pub hits: usize,
    pub half_hits: usize,
    /// Those that went on behind tokens that an earlier request was told.
    pub after_answers: usize,
    /// Rows that read a page which another request slot reads too.
    pub side_by_side: usize,
    /// Pages with a whole text, which another one was written over.
    pub taken_back: usize,
    /// Requests that ended in a fault, whose pages nobody may find any more.
    pub faults: usize,
}

/// A mistake that is made on purpose, once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    /// A page that a request reads gets another text, as by a write that comes too late.
    Foreign,
    /// A page that others may find is one of a fault.
    Broken,
    /// A row writes into a page that another request slot reads.
    Taken,
}

/// What a cell holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    /// The text that stands before it and in it, by its digest.
    Text(u64),
    /// The same of a token that only the GPU has: the request, and the token's place in its text.
    /// It becomes the text when the token is told.
    NotGiven(u64, usize),
}

/// The cell of request `q`'s token `at`, whose text is told as far as `text`.
fn cell_of(q: u64, text: &[u64], at: usize) -> Cell {
    text.get(at)
        .map_or(Cell::NotGiven(q, at), |t| Cell::Text(*t))
}

/// The texts of the requests, and what stands in each page.
#[derive(Default)]
pub struct Follows {
    /// The digest of each request's text up to each of its tokens, by the request's number, and how
    /// long its prompt is.
    texts: BTreeMap<u64, (Vec<u64>, usize)>,
    /// The digests that were the end of an answer's token, not a prompt's.
    told: BTreeSet<u64>,
    cells: BTreeMap<u32, [Option<Cell>; CELLS]>,
    broke: BTreeSet<u32>,
    request_slots: BTreeMap<RequestSlot, u64>,
    pub saw: Events,
    /// What was wrong, in words.
    pub wrong: Vec<String>,
    /// The mistake to make, and after how many records.
    pub plant: Option<(Plant, usize)>,
}

fn longer(before: Option<&u64>, token: u32) -> u64 {
    let start = before.copied().unwrap_or(0xcbf2_9ce4_8422_2325);
    (start ^ u64::from(token).wrapping_add(1))
        .wrapping_mul(0x0100_0000_01b3)
        .rotate_left(23)
}

impl Follows {
    /// Request `q` will come with `prompt`.
    pub fn expects(&mut self, q: u64, prompt: &[u32]) {
        let mut text = vec![];
        prompt
            .iter()
            .for_each(|w| text.push(longer(text.last(), *w)));
        self.texts.insert(q, (text, prompt.len()));
    }

    /// Who has a request slot now: each request slot with its request. Of one that no test expects
    /// nothing is asked.
    pub fn set_active_requests(&mut self, who: impl Iterator<Item = (RequestSlot, u64)>) {
        self.request_slots = who.filter(|(_, q)| self.texts.contains_key(q)).collect();
    }

    fn holds(&self, page: Option<&u32>, at: usize) -> Option<Cell> {
        page.and_then(|p| self.cells.get(p))
            .and_then(|cells| cells[at % CELLS])
    }

    /// The request in request slot `request_slot` begins after `tokens` of its words, on the pages
    /// `list`.
    pub fn begins(&mut self, request_slot: RequestSlot, tokens: usize, list: &[u32]) {
        let Some(q) = self.request_slots.get(&request_slot) else {
            return;
        };
        let (text, prompt) = &self.texts[q];
        if let Some(p) = list
            .iter()
            .take(tokens.div_ceil(CELLS))
            .find(|p| self.broke.contains(p))
        {
            self.wrong
                .push(format!("request {q} begins behind page {p}, which broke"));
        }
        if tokens > 0 {
            let whole = (prompt - 1) / CELLS * CELLS;
            let of = if tokens == whole {
                &mut self.saw.hits
            } else {
                &mut self.saw.half_hits
            };
            *of += 1;
            self.saw.after_answers += usize::from(self.told.contains(&text[tokens - 1]));
        }
    }

    /// **A record went** whose rows are `rows`: the request slot, its request, its steps before and
    /// how many it makes. `list`: the pages of a request slot.
    pub fn goes(
        &mut self,
        records: usize,
        rows: &[(RequestSlot, u64, usize, usize)],
        list: impl Fn(RequestSlot) -> Vec<u32>,
    ) {
        let lists: BTreeMap<RequestSlot, Vec<u32>> =
            self.request_slots.keys().map(|s| (*s, list(*s))).collect();
        for (request_slot, q, before, steps) in rows
            .iter()
            .filter(|(request_slot, ..)| self.request_slots.contains_key(request_slot))
        {
            let (text, own) = (self.texts[q].0.clone(), &lists[request_slot]);
            let others = |p: &u32| {
                lists
                    .iter()
                    .any(|(s, l)| s != request_slot && l.contains(p))
            };
            let plant = self
                .plant
                .take_if(|(_, after)| records >= *after && *before >= CELLS)
                .map(|(p, _)| p);
            match plant {
                Some(Plant::Foreign) => drop(
                    self.cells
                        .get_mut(&own[0])
                        .map(|c| c[3] = Some(Cell::Text(7))),
                ),
                Some(Plant::Broken) => {
                    let _new = own.iter().all(|p| self.broke.insert(*p));
                }
                _ => {}
            }
            self.saw.side_by_side +=
                usize::from(own.iter().take(before.div_ceil(CELLS)).any(others));
            if let Some(at) = (0..*before)
                .find(|at| self.holds(own.get(at / CELLS), *at) != Some(cell_of(*q, &text, *at)))
            {
                let page = own.get(at / CELLS);
                self.wrong.push(format!(
                    "record {records}: request {q} reads another text at token {at}, page {page:?}"
                ));
            }
            for at in *before..before + steps {
                let foreign = lists
                    .iter()
                    .find(|(s, l)| *s != request_slot && !l.is_empty())
                    .map(|(_, l)| l[0]);
                let page = foreign
                    .filter(|_| plant == Some(Plant::Taken))
                    .or(own.get(at / CELLS).copied());
                let Some(page) = page else {
                    self.wrong.push(format!(
                        "record {records}: request {q} writes token {at} into no page"
                    ));
                    break;
                };
                if others(&page) {
                    self.wrong.push(format!(
                        "record {records}: request {q} writes into page {page}, which was taken"
                    ));
                }
                let cells = self.cells.entry(page).or_default();
                if at % CELLS == 0 {
                    self.saw.taken_back += usize::from(
                        cells[CELLS - 1]
                            .is_some_and(|had| had != cell_of(*q, &text, at + CELLS - 1)),
                    );
                    *cells = Default::default();
                    self.broke.remove(&page);
                }
                cells[at % CELLS] = Some(cell_of(*q, &text, at));
            }
        }
    }

    /// **A record came back.** `list`: the pages that each request slot had before.
    pub fn back(
        &mut self,
        rows: &[BatchedRequestResultWire],
        list: &BTreeMap<RequestSlot, Vec<u32>>,
    ) {
        for result in rows {
            let Some(q) = self.request_slots.get(&result.request_slot).copied() else {
                continue;
            };
            let text = &mut self
                .texts
                .get_mut(&q)
                .expect("a request that was expected")
                .0;
            if let Some(w) = result.token_id {
                let (at, digest) = (text.len(), longer(text.last(), w));
                text.push(digest);
                self.told.insert(digest);
                // The steps that took this token in on the GPU have written it already.
                let not_given = Some(Cell::NotGiven(q, at));
                self.cells
                    .values_mut()
                    .flatten()
                    .filter(|c| **c == not_given)
                    .for_each(|c| *c = Some(Cell::Text(digest)));
            }
            if result.ended == Some(EndWire::Fault) || !result.good {
                self.saw.faults += 1;
                self.broke
                    .extend(list.get(&result.request_slot).into_iter().flatten());
            }
        }
    }

    /// The pages of each request slot, asked before a record comes back.
    pub fn lists(&self, list: impl Fn(RequestSlot) -> Vec<u32>) -> BTreeMap<RequestSlot, Vec<u32>> {
        self.request_slots.keys().map(|s| (*s, list(*s))).collect()
    }
}
