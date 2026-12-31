//! **Every move that a state allows**: of the host, of the GPU, and of who may end a request. Where
//! the host may choose, each choice is a move.
use crate::state::{of_length, Entry, Out, Owner, Page, Phase, Record, Row, RequestSlot, State, Takes};
use crate::{
    front, len, next, plus, token, HoldRule, ModelPlant, Setting, Text, BAD, CELLS, EMPTY,
    REQUEST_SLOTS,
};

/// What a request slot does in a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelPart {
    Nothing,
    /// So many tokens of its prompt.
    Prompt(u8),
    /// The token that it was told last.
    Token,
    /// The token that the record before it gives, taken on the GPU.
    FromGpu,
    /// Its token and a draft token, which is right or wrong.
    Draft(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelMove {
    /// The next request gets this request slot.
    Begins(u8),
    /// A record goes.
    Goes([ModelPart; REQUEST_SLOTS]),
    /// The GPU runs the oldest record that did not run. `fault`: this row gets no token.
    Runs { fault: Option<u8> },
    /// The oldest record is over: its tokens are judged and told. `stop`: this row's token is a
    /// stop token.
    Over { stop: Option<u8> },
    /// A request slot's full pages go to the cache.
    Offers(u8),
    /// A request slot gives one of its own pages back and reads the cache's equal one.
    Joins(u8),
    /// The state of a request slot stays for others.
    Holds(u8),
    /// It does not, since there is no place, or nobody asked.
    HoldsNot(u8),
    /// The cache lets the page with this text go.
    LetsGo(Text),
    /// The cache lets the state after this text go, and keeps the page.
    LetsStateGo(Text),
    /// A client leaves.
    Leaves(u8),
    /// The session stops, and nothing on its way comes back.
    Stops,
}

impl ModelMove {
    /// Nobody can count on it: a run has to come to its end without.
    pub fn is_from_outside(self) -> bool {
        matches!(self, ModelMove::Leaves(_) | ModelMove::Stops)
    }
}

/// What a walk has to have met, or it asks less than it says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelMet {
    ResumesAfterPages,
    ResumesAfterState,
    /// Two requests go on from one state at a time.
    TwoFromOneState,
    HoldWhileItsRecordRuns,
    HoldRefused,
    DraftMatches,
    DraftDiffers,
    FedOnTheGpu,
    /// A row whose request was over when its token came.
    ForNothing,
    LetGoWhileRead,
    FaultBesideAReader,
    /// Two records had rows of one request slot at a time.
    OneRequestSlotInTwoRecords,
    /// A request slot went over to the cache's equal page.
    Joins,
}

impl ModelMet {
    pub const ALL: [ModelMet; 13] = [
        ModelMet::ResumesAfterPages,
        ModelMet::ResumesAfterState,
        ModelMet::TwoFromOneState,
        ModelMet::HoldWhileItsRecordRuns,
        ModelMet::HoldRefused,
        ModelMet::DraftMatches,
        ModelMet::DraftDiffers,
        ModelMet::FedOnTheGpu,
        ModelMet::ForNothing,
        ModelMet::LetGoWhileRead,
        ModelMet::FaultBesideAReader,
        ModelMet::OneRequestSlotInTwoRecords,
        ModelMet::Joins,
    ];
}

/// A move, the state after it or what went wrong in it, and what it met.
pub(crate) struct Step {
    pub by: ModelMove,
    pub to: Result<State, String>,
    pub met: u32,
}

/// A state that a move changes.
struct StateUnderMove<'a> {
    s: &'a Setting,
    st: State,
    met: u32,
}

type Done = Result<(), String>;

impl StateUnderMove<'_> {
    fn meets(&mut self, m: ModelMet) {
        self.met |= 1 << m as u32;
    }

    fn is(&self, p: ModelPlant) -> bool {
        self.s.plant == p
    }

    fn take_page(&mut self, request_slot: usize) -> Option<u8> {
        let page = State::free(&self.st.pages, self.s.pages)?;
        // Whoever has it from now on writes each cell before he reads it.
        self.st.bad_pages &= !(1 << page);
        if !self.is(ModelPlant::PageTwice) {
            self.st.pages[usize::from(page)] = Owner::Own(request_slot as u8);
        }
        Some(page)
    }

    fn take_unit(&mut self, request_slot: usize, twice: bool) -> Option<u8> {
        let unit = State::free(&self.st.units, self.s.units)?;
        self.st.bad_units &= !(1 << unit);
        if !twice {
            self.st.units[usize::from(unit)] = Owner::Own(request_slot as u8);
        }
        Some(unit)
    }

    fn page_goes(&mut self, page: u8, until: u8) {
        let until = if self.is(ModelPlant::PageFreeEarly) {
            0
        } else {
            until
        };
        self.st.pages[usize::from(page)] = if until == 0 {
            Owner::Free
        } else {
            Owner::Going(until)
        };
    }

    fn unit_goes(&mut self, unit: u8, until: u8) {
        if unit != 0 {
            self.st
                .request_slots
                .iter_mut()
                .for_each(|x| x.states.retain(|u| *u != unit));
            let until = if self.is(ModelPlant::UnitFreeEarly) {
                0
            } else {
                until
            };
            self.st.units[usize::from(unit)] = if until == 0 {
                Owner::Free
            } else {
                Owner::Going(until)
            };
        }
    }

    /// The longest front of the prompt that the cache has, in pages. A model with a state goes on
    /// only where one stayed.
    fn matched(&self, prompt: Text) -> Vec<Entry> {
        let most = (len(prompt) - 1) / CELLS;
        let mut found = vec![];
        for i in 1..=most {
            match self
                .st
                .cache
                .iter()
                .find(|e| e.found && e.text == front(prompt, i * CELLS))
            {
                Some(e) => found.push(*e),
                None => break,
            }
        }
        while self.s.units > 0 && found.last().is_some_and(|e| e.unit == 0) {
            found.pop();
        }
        found
    }

    fn begins(&mut self, request_slot: usize) -> Done {
        let of = self.st.came;
        let asked = self.s.asked[usize::from(of)];
        let found = self.matched(asked.prompt);
        let unit = if self.s.units > 0 {
            self.take_unit(request_slot, false).ok_or("no unit")?
        } else {
            0
        };
        let rows = (found.len() * CELLS) as u8;
        let reads = found.last().map_or(0, |e| e.unit);
        if !found.is_empty() {
            self.meets(ModelMet::ResumesAfterPages);
        }
        if reads != 0 {
            self.meets(ModelMet::ResumesAfterState);
            if self.st.is_awaited(reads) || self.st.runs_on(0, reads) {
                self.meets(ModelMet::TwoFromOneState);
            }
        }
        self.st.came += 1;
        self.st.request_slots[request_slot] = RequestSlot {
            phase: Phase::Live,
            of,
            known: asked.prompt,
            sent: rows,
            over: rows,
            good: 0,
            pages: found
                .iter()
                .map(|e| Page {
                    page: e.page,
                    shared: true,
                })
                .collect(),
            missing_entries: (0..found.len() as u8).collect(),
            unit,
            reads,
            states: Some(reads).filter(|u| *u != 0).into_iter().collect(),
            decided: rows,
            offered: found.len() as u8,
            ..RequestSlot::default()
        };
        Ok(())
    }

    /// Whether everybody who runs, and one more request that needs `pages`, can have all pages that
    /// they may need: what the cache alone has can always go.
    fn fits(&self, pages: usize) -> bool {
        let need = |x: &RequestSlot| {
            if x.phase == Phase::Live {
                self.s.asked[usize::from(x.of)].pages()
            } else {
                0
            }
        };
        self.st.request_slots.iter().map(need).sum::<usize>() + pages <= self.s.pages
    }

    /// What the request slot may do in the next record.
    fn parts(&self, request_slot: usize) -> Vec<ModelPart> {
        let x = &self.st.request_slots[request_slot];
        let mut all = vec![ModelPart::Nothing];
        if x.phase != Phase::Live {
            return all;
        }
        let asked = &self.s.asked[usize::from(x.of)];
        let (at, prompt) = (usize::from(x.sent), len(asked.prompt));
        if at < prompt {
            if self.at_stop(request_slot) {
                return all;
            }
            // A piece ends where a state may stay.
            let stop = if self.s.units > 0 {
                ((at / CELLS + 1) * CELLS).min(prompt)
            } else {
                prompt
            };
            all.extend((1..=CELLS.min(stop - at)).map(|n| ModelPart::Prompt(n as u8)));
            return all;
        }
        if at >= asked.rows() {
            return all;
        }
        if len(x.known) > at {
            all.push(ModelPart::Token);
            let spare = self.s.units == 0 || State::free(&self.st.units, self.s.units).is_some();
            if self.s.drafts && at + 1 < asked.rows() && spare {
                all.extend([ModelPart::Draft(true), ModelPart::Draft(false)]);
            }
        } else if self.s.feeds && !self.st.way.is_empty() && x.fed.is_some() {
            all.push(ModelPart::FromGpu);
        }
        all
    }

    /// The request stands at the end of a page of its prompt, and nobody decided yet whether its
    /// state stays.
    fn at_stop(&self, request_slot: usize) -> bool {
        let x = &self.st.request_slots[request_slot];
        let at = usize::from(x.sent);
        let prompt = len(self.s.asked[usize::from(x.of)].prompt);
        self.s.units > 0
            && x.phase == Phase::Live
            && at > 0
            && at < prompt
            && at % CELLS == 0
            && x.sent > x.decided
    }

    /// The row of `request_slot` for `part`. `None`: a page is missing.
    fn row(&mut self, request_slot: usize, part: ModelPart) -> Option<Row> {
        let (x, s) = (self.st.request_slots[request_slot].clone(), self.s);
        let at = usize::from(x.sent);
        let asked = &s.asked[usize::from(x.of)];
        let takes: Vec<Takes> = match part {
            ModelPart::Nothing => return None,
            ModelPart::Prompt(n) => (at..at + usize::from(n))
                .map(|i| Takes::Token(token(asked.prompt, i)))
                .collect(),
            ModelPart::Token => vec![Takes::Token(token(x.known, at))],
            ModelPart::FromGpu => vec![Takes::FromGpu(x.fed?)],
            ModelPart::Draft(right) => {
                let w = token(x.known, at);
                let true_one = next(front(x.known, at + 1));
                vec![
                    Takes::Token(w),
                    Takes::Token(if right { true_one } else { 1 - true_one }),
                ]
            }
        };
        let end = at + takes.len();
        let mut tells: Vec<(u8, u8)> = x
            .missing_entries
            .iter()
            .map(|i| (*i, x.pages[usize::from(*i)].page))
            .collect();
        let mut pages = x.pages.clone();
        while pages.len() * CELLS < end && !self.is(ModelPlant::NoPage) {
            let page = self.take_page(request_slot)?;
            tells.push((pages.len() as u8, page));
            pages.push(Page {
                page,
                shared: false,
            });
        }
        if self.is(ModelPlant::TableEntryMissing) {
            tells.clear();
        }
        let draft = matches!(part, ModelPart::Draft(_));
        let mut writes = vec![];
        let mut reads = 0;
        if self.s.units > 0 {
            reads = if x.reads != 0 { x.reads } else { x.unit };
            writes.push(x.unit);
            let held = x.reads != 0 && x.holds.iter().any(|h| h.1 == x.reads);
            if held && self.is(ModelPlant::HoldAfterWrite) {
                writes[0] = x.reads;
            }
            if held && self.is(ModelPlant::ReadsTheFresh) {
                reads = x.unit;
            }
            if draft {
                writes.push(self.take_unit(request_slot, false)?);
            }
        }
        let gives = !matches!(part, ModelPart::Prompt(_)) || end == len(asked.prompt);
        let y = &mut self.st.request_slots[request_slot];
        (y.pages, y.missing_entries, y.reads) = (pages, vec![], 0);
        y.sent = end as u8;
        Some(Row {
            request_slot: request_slot as u8,
            of: x.of,
            start: x.sent,
            takes,
            draft,
            gives,
            reads,
            writes,
            tells,
        })
    }

    fn goes(&mut self, parts: [ModelPart; REQUEST_SLOTS]) -> Option<()> {
        for (request_slot, part) in parts.iter().enumerate() {
            if *part != ModelPart::Nothing && self.st.listed(request_slot) {
                self.meets(ModelMet::OneRequestSlotInTwoRecords);
            }
        }
        let mut rows = vec![];
        for (request_slot, part) in parts.into_iter().enumerate() {
            if part != ModelPart::Nothing {
                rows.push(self.row(request_slot, part)?);
            }
        }
        if self.is(ModelPlant::FedByNeighbour) && rows.len() == 2 {
            let other = |t: &mut Takes| {
                if let Takes::FromGpu(r) = t {
                    *t = Takes::FromGpu(1 - *r)
                }
            };
            rows.iter_mut().flat_map(|r| &mut r.takes).for_each(other);
        }
        if parts.contains(&ModelPart::FromGpu) {
            self.meets(ModelMet::FedOnTheGpu);
        }
        for (request_slot, x) in self.st.request_slots.iter_mut().enumerate() {
            let at = rows
                .iter()
                .position(|r| usize::from(r.request_slot) == request_slot && r.gives && !r.draft);
            let stays = self.s.plant == ModelPlant::FedAcrossAGap
                && !rows
                    .iter()
                    .any(|r| usize::from(r.request_slot) == request_slot);
            if !stays {
                x.fed = at.map(|i| i as u8);
            }
        }
        let busy = |slot: &usize| self.st.way.iter().any(|r| usize::from(r.slot) == *slot);
        let mut slot = (0..self.st.blocks.len()).find(|i| !busy(i))?;
        if let (true, Some(last)) = (self.is(ModelPlant::SlotEarly), self.st.way.last()) {
            slot = usize::from(last.slot);
        }
        let mut block = rows.clone();
        if self.is(ModelPlant::TailStays) {
            block.extend(self.st.blocks[slot].iter().skip(rows.len()).cloned());
        }
        self.st.blocks[slot] = block;
        self.st.way.push(Record {
            slot: slot as u8,
            rows,
            ran: false,
            outs: vec![],
        });
        Some(())
    }

    /// The GPU runs the block of record `n`.
    fn runs(&mut self, n: usize, fault: Option<u8>) -> Done {
        let block = self.st.blocks[usize::from(self.st.way[n].slot)].clone();
        for request in &block {
            for (at, page) in &request.tells {
                self.st.table[usize::from(request.request_slot)][usize::from(*at)] = *page;
            }
        }
        let before = std::mem::take(&mut self.st.picks);
        let mut outs = vec![];
        for (i, request) in block.iter().enumerate() {
            let table = self.st.table[usize::from(request.request_slot)];
            let start = usize::from(request.start);
            let cell = |st: &State, at: usize| st.cells[usize::from(table[at / CELLS])][at % CELLS];
            // The row's own text is what it reads in its last cell. Every cell before that, and the
            // state, have to go with it.
            let mut text = if start == 0 {
                EMPTY
            } else {
                of_length(cell(&self.st, start - 1), start)
            };
            if (0..start).any(|at| text == BAD || cell(&self.st, at) != front(text, at + 1)) {
                text = BAD;
            }
            if self.s.units > 0 && start > 0 && self.st.kept[usize::from(request.reads)] != text {
                text = BAD;
            }
            let mut gave = vec![];
            for (k, takes) in request.takes.iter().enumerate() {
                let w = match takes {
                    Takes::Token(w) => Some(*w),
                    Takes::FromGpu(r) => match before.get(usize::from(*r)) {
                        Some(Out::Token(w)) => Some(*w),
                        _ => None,
                    },
                };
                text = w.map_or(BAD, |w| plus(text, w));
                let page = usize::from(table.get((start + k) / CELLS).copied().unwrap_or(0));
                if page == 0 {
                    return Err("a row writes where it has no page".into());
                }
                self.st.cells[page][(start + k) % CELLS] = text;
                if self.s.units > 0 && (request.draft || k + 1 == request.takes.len()) {
                    self.st.kept[usize::from(request.writes[if request.draft { k } else { 0 }])] =
                        text;
                }
                if request.draft || request.gives && k + 1 == request.takes.len() {
                    gave.push(if text == BAD {
                        Out::Junk
                    } else {
                        Out::Token(next(text))
                    });
                }
            }
            if fault == Some(i as u8) {
                gave[0] = Out::Fault;
            }
            outs.push(gave);
        }
        self.st.picks = outs
            .iter()
            .map(|o| o.first().copied().unwrap_or(Out::Junk))
            .collect();
        (self.st.way[n].ran, self.st.way[n].outs) = (true, outs);
        if !self.is(ModelPlant::TailStays) {
            self.st.blocks[usize::from(self.st.way[n].slot)].clear();
        }
        Ok(())
    }

    /// The client of `request_slot` is told `out`, which stands after `rows` rows.
    fn tells(&mut self, request_slot: usize, out: Out, rows: u8) -> Done {
        let s = self.s;
        let x = &mut self.st.request_slots[request_slot];
        let of = &s.asked[usize::from(x.of)];
        let right = token(of.story(), len(x.known).min(len(of.story()) - 1));
        match out {
            Out::Token(w) if w == right && len(x.known) < len(of.story()) => {
                x.known = plus(x.known, w);
                x.good = rows;
                Ok(())
            }
            _ => Err(format!(
                "the client of request {} hears {out:?} behind {:b}, and not {right}",
                x.of, x.known
            )),
        }
    }

    /// The oldest record is over.
    fn over(&mut self, stop: Option<u8>) -> Done {
        let record = self.st.way[0].clone();
        for (i, request) in record.rows.iter().enumerate() {
            let request_slot = usize::from(request.request_slot);
            let (phase, of) = (
                self.st.request_slots[request_slot].phase,
                self.st.request_slots[request_slot].of,
            );
            let lives =
                phase == Phase::Live && (of == request.of || self.is(ModelPlant::StaleRequestSlot));
            if !lives {
                if request.gives {
                    self.meets(ModelMet::ForNothing);
                }
                if self.is(ModelPlant::DroppedTells) && phase == Phase::Dropping && request.gives {
                    self.tells(request_slot, record.outs[i][0], request.start)?;
                }
                continue;
            }
            let steps = request.takes.len() as u8;
            if !request.gives {
                self.st.request_slots[request_slot].over = request.start + steps;
                continue;
            }
            let (mut kept, mut ends) = (if request.draft { 0 } else { steps }, None);
            for (k, out) in record.outs[i].iter().enumerate() {
                // The second token counts only where the first is the draft token.
                if k == 1 {
                    let hit = matches!((record.outs[i][0], request.takes[1]), (Out::Token(a), Takes::Token(b)) if a == b);
                    self.meets(if hit {
                        ModelMet::DraftMatches
                    } else {
                        ModelMet::DraftDiffers
                    });
                    if !hit {
                        break;
                    }
                }
                if request.draft {
                    kept = k as u8 + 1;
                }
                if *out == Out::Fault {
                    ends = Some(true);
                    break;
                }
                self.tells(request_slot, *out, request.start + kept)?;
                let asked = &self.s.asked[usize::from(request.of)];
                if len(self.st.request_slots[request_slot].known) == len(asked.story())
                    || stop == Some(i as u8)
                {
                    ends = Some(false);
                    break;
                }
            }
            let x = &mut self.st.request_slots[request_slot];
            x.over = request.start + kept;
            if request.draft {
                if self.s.plant != ModelPlant::MovesByAll {
                    x.sent = request.start + kept;
                }
                if self.s.units > 0 {
                    let (mut stays, mut goes) = (
                        request.writes[usize::from(kept) - 1],
                        request.writes[2 - usize::from(kept)],
                    );
                    if self.s.plant == ModelPlant::SpareStays {
                        (stays, goes) = (request.writes[1], request.writes[0]);
                    }
                    x.unit = stays;
                    // The record that wrote it is this one, which is over.
                    self.unit_goes(goes, 1);
                }
            }
            if let Some(fault) = ends {
                self.ends(request_slot, fault);
            }
        }
        self.st.way.remove(0);
        for owner in self.st.pages.iter_mut().chain(&mut self.st.units) {
            if let Owner::Going(n) = owner {
                *owner = if *n <= 1 {
                    Owner::Free
                } else {
                    Owner::Going(*n - 1)
                };
            }
        }
        for request_slot in 0..REQUEST_SLOTS {
            if self.st.request_slots[request_slot].phase == Phase::Dropping
                && !self.st.listed(request_slot)
            {
                self.st.request_slots[request_slot].phase = Phase::Free;
            }
        }
        Ok(())
    }

    /// The full pages of a request slot, up to the last row after which a good word came, go to the
    /// cache: each one only after the very page that the request slot holds before it, and only
    /// while the cache has that one. So who read a page that a fault took out offers nothing after
    /// it, also when somebody else puts that text in anew. A state goes in with the page of its own
    /// request, and with no other.
    fn offers(&mut self, request_slot: usize) {
        let x = self.st.request_slots[request_slot].clone();
        let full = usize::from(x.good) / CELLS;
        for i in usize::from(x.offered)..full {
            let text = front(x.known, (i + 1) * CELLS);
            if x.pages[i].shared {
                // It has the cache's page already, unless a fault took that one out.
                if !self.st.is_found(x.pages[i].page) {
                    break;
                }
                self.st.request_slots[request_slot].offered = i as u8 + 1;
                continue;
            }
            let after = i == 0
                || if self.is(ModelPlant::FaultSpreads) {
                    self.st.entry(front(x.known, i * CELLS)).is_some()
                } else {
                    self.st.is_found(x.pages[i - 1].page)
                };
            if !after {
                break;
            }
            let held = x
                .holds
                .iter()
                .find(|h| usize::from(h.0) == (i + 1) * CELLS)
                .map(|h| h.1);
            match self.st.entry(text) {
                Some(at) => {
                    // Somebody was first. The page stays the request's own, and so does the state.
                    if let (true, Some(unit), 0) = (
                        self.is(ModelPlant::StateByWords),
                        held,
                        self.st.cache[at].unit,
                    ) {
                        self.st.cache[at].unit = unit;
                        self.st.request_slots[request_slot]
                            .holds
                            .retain(|h| h.1 != unit);
                    }
                }
                None => {
                    let page = x.pages[i].page;
                    self.st.bad_pages |= u16::from(x.touched) << page;
                    self.st.pages[usize::from(page)] = Owner::Kept;
                    self.st.request_slots[request_slot].pages[i].shared = true;
                    self.st.cache.push(Entry {
                        text,
                        page,
                        unit: held.unwrap_or(0),
                        found: true,
                    });
                    self.st.request_slots[request_slot]
                        .holds
                        .retain(|h| Some(h.1) != held);
                }
            }
            self.st.request_slots[request_slot].offered = i as u8 + 1;
        }
    }

    /// The first of a request slot's own full pages for which the cache has an equal one, if the
    /// request slot may read that one in its place: only behind a page that the cache still has.
    fn may_join(&self, request_slot: usize) -> Option<(usize, u8)> {
        let x = &self.st.request_slots[request_slot];
        (0..usize::from(x.good) / CELLS)
            .filter(|j| !x.pages[*j].shared)
            .find_map(|j| {
                let e = &self.st.cache[self.st.entry(front(x.known, (j + 1) * CELLS))?];
                let after = j == 0
                    || self.st.is_found(x.pages[j - 1].page)
                    || self.is(ModelPlant::JoinsAnywhere);
                after.then_some((j, e.page))
            })
    }

    fn joins(&mut self, request_slot: usize, at: usize, theirs: u8) {
        self.meets(ModelMet::Joins);
        let mine = std::mem::replace(
            &mut self.st.request_slots[request_slot].pages[at],
            Page {
                page: theirs,
                shared: true,
            },
        );
        if !self.st.request_slots[request_slot]
            .missing_entries
            .contains(&(at as u8))
        {
            self.st.request_slots[request_slot]
                .missing_entries
                .push(at as u8);
        }
        let way = self.st.way.len() as u8;
        self.page_goes(mine.page, way);
    }

    /// The request of `request_slot` is over. What it held goes back once no record that runs uses
    /// it.
    fn ends(&mut self, request_slot: usize, fault: bool) {
        let until = self.st.last_of(request_slot);
        if fault {
            self.fault(request_slot);
        } else {
            self.offers(request_slot);
        }
        let x = self.st.request_slots[request_slot].clone();
        self.st.request_slots[request_slot] = RequestSlot {
            phase: Phase::Dropping,
            of: x.of,
            known: x.known,
            ..RequestSlot::default()
        };
        for p in x.pages.iter().filter(|p| !p.shared) {
            self.page_goes(p.page, until);
        }
        self.unit_goes(x.unit, until);
        x.holds.iter().for_each(|h| self.unit_goes(h.1, until));
        // The second state of a draft token that nobody judges any more.
        let of = |r: &&Row| usize::from(r.request_slot) == request_slot && r.draft;
        let spares: Vec<u8> = self
            .st
            .way
            .iter()
            .flat_map(|r| &r.rows)
            .filter(of)
            .flat_map(|r| r.writes.clone())
            .collect();
        spares
            .into_iter()
            .filter(|u| *u != x.unit)
            .for_each(|u| self.unit_goes(u, until));
        // What was taken out of sharing goes once nobody reads it.
        let gone: Vec<Entry> = self
            .st
            .cache
            .iter()
            .filter(|e| !e.found && !self.st.is_read(e.page))
            .copied()
            .collect();
        for e in gone {
            self.st.cache.retain(|o| *o != e);
            let way = self.st.way.len() as u8;
            self.page_goes(e.page, way);
            self.unit_goes(e.unit, way);
        }
        if until == 0 {
            self.st.request_slots[request_slot].phase = Phase::Free;
        }
    }

    /// The request ended in a fault: a page that it read or put there may hold what made it fail,
    /// and so may what others made from such a page.
    fn fault(&mut self, request_slot: usize) {
        let mine: Vec<u8> = self.st.request_slots[request_slot]
            .pages
            .iter()
            .map(|p| p.page)
            .collect();
        let states = self.st.request_slots[request_slot].states.clone();
        let mut bad = mine.iter().fold(self.st.bad_pages, |b, p| b | 1 << p);
        for (_, x) in self
            .st
            .request_slots
            .iter_mut()
            .enumerate()
            .filter(|(o, x)| *o != request_slot && x.phase == Phase::Live)
        {
            if x.pages.iter().any(|p| mine.contains(&p.page))
                || x.states.iter().any(|u| states.contains(u))
            {
                self.met |= 1 << ModelMet::FaultBesideAReader as u32;
                x.touched = true;
            }
        }
        self.st.bad_units = states.iter().fold(self.st.bad_units, |b, u| b | 1 << u);
        for x in self.st.request_slots.iter().filter(|x| x.touched) {
            bad = x
                .pages
                .iter()
                .filter(|p| !p.shared)
                .fold(bad, |b, p| b | 1 << p.page);
            self.st.bad_units = x.states.iter().fold(self.st.bad_units, |b, u| b | 1 << u);
        }
        // What stands after such a page in the cache was made from it, also where who put it there
        // is over.
        let out: Vec<Text> = self
            .st
            .cache
            .iter()
            .filter(|e| e.found && mine.contains(&e.page))
            .map(|e| e.text)
            .collect();
        let from = |e: &Entry| {
            out.iter()
                .any(|t| len(e.text) >= len(*t) && front(e.text, len(*t)) == *t)
        };
        bad = self
            .st
            .cache
            .iter()
            .filter(|e| e.found && from(e))
            .fold(bad, |b, e| b | 1 << e.page);
        self.st.bad_pages = bad;
        if self.is(ModelPlant::FaultStays) {
            return;
        }
        let plant = self.is(ModelPlant::LaterPagesStay);
        for e in self.st.cache.iter_mut().filter(|e| e.found) {
            e.found = if plant {
                !mine.contains(&e.page)
            } else {
                !from(e)
            };
        }
    }

    fn holds(&mut self, request_slot: usize) -> Option<()> {
        let fresh = match self.s.plant {
            ModelPlant::WritesTheKept => self.st.request_slots[request_slot].unit,
            plant => self.take_unit(request_slot, plant == ModelPlant::UnitTwice)?,
        };
        let runs = self.st.way.iter().any(|r| {
            !r.ran
                && r.rows
                    .iter()
                    .any(|request| usize::from(request.request_slot) == request_slot)
        });
        if runs {
            self.meets(ModelMet::HoldWhileItsRecordRuns);
        }
        let x = &mut self.st.request_slots[request_slot];
        let kept = std::mem::replace(&mut x.unit, fresh);
        x.holds.push((x.sent, kept));
        x.states.push(kept);
        (x.reads, x.decided) = (kept, x.sent);
        self.st.units[usize::from(kept)] = Owner::Kept;
        if self.is(ModelPlant::HoldInBlockBefore) {
            if let Some(last) = self.st.way.iter().rfind(|r| !r.ran) {
                let block = &mut self.st.blocks[usize::from(last.slot)];
                for request in block
                    .iter_mut()
                    .filter(|request| usize::from(request.request_slot) == request_slot)
                {
                    request.writes[0] = fresh;
                }
            }
        }
        Some(())
    }

    /// The entries that may go, and only where no page or no unit is free: no request slot's list
    /// has their page, and no entry is after them. A request that is to begin after an entry's
    /// state has its page in its list.
    fn may_go(&self) -> Vec<Text> {
        let short = State::free(&self.st.pages, self.s.pages).is_none()
            || self.s.units > 0 && State::free(&self.st.units, self.s.units).is_none();
        if !short {
            return vec![];
        }
        let leaf = |e: &&Entry| {
            let after = |o: &Entry| {
                o.found && len(o.text) > len(e.text) && front(o.text, len(e.text)) == e.text
            };
            !self.st.is_read(e.page) && !self.st.cache.iter().any(after)
        };
        self.st
            .cache
            .iter()
            .filter(|e| e.found)
            .filter(leaf)
            .map(|e| e.text)
            .collect()
    }

    /// The entries whose state alone may go, and only where no unit is free: no request is to begin
    /// after it that has no record yet.
    fn states_may_go(&self) -> Vec<Text> {
        if self.s.units == 0 || State::free(&self.st.units, self.s.units).is_some() {
            return vec![];
        }
        let may = |e: &&Entry| {
            e.found
                && e.unit != 0
                && (!self.st.is_awaited(e.unit) || self.is(ModelPlant::NoteDropped))
        };
        self.st.cache.iter().filter(may).map(|e| e.text).collect()
    }

    fn lets_state_go(&mut self, text: Text) {
        let Some(at) = self.st.entry(text) else {
            return;
        };
        let unit = std::mem::replace(&mut self.st.cache[at].unit, 0);
        if self.st.runs_on(0, unit) {
            self.meets(ModelMet::LetGoWhileRead);
        }
        let way = self.st.way.len() as u8;
        self.unit_goes(unit, way);
    }

    fn lets_go(&mut self, text: Text) {
        let Some(at) = self.st.entry(text) else {
            return;
        };
        let e = self.st.cache.remove(at);
        if self.st.runs_on(e.page, e.unit) {
            self.meets(ModelMet::LetGoWhileRead);
        }
        let way = self.st.way.len() as u8;
        self.page_goes(e.page, way);
        self.unit_goes(e.unit, way);
    }
}

/// Every move of `st`, each with the state after it in its one form.
pub(crate) fn moves(st: &State, s: &Setting) -> Vec<Step> {
    let mut all = vec![];
    if st.stopped {
        return all;
    }
    let at = || StateUnderMove {
        s,
        st: st.clone(),
        met: 0,
    };
    let mut add = |by: ModelMove, a: StateUnderMove<'_>, r: Done| {
        let to = r.map(|()| a.st.named_anew(s));
        all.push(Step { by, to, met: a.met });
    };
    // The first free request slot: which one it is makes no difference.
    let request_slot = st.request_slots.iter().position(|x| {
        x.phase == Phase::Free
            || s.plant == ModelPlant::StaleRequestSlot && x.phase == Phase::Dropping
    });
    if let (Some(request_slot), Some(asked)) = (request_slot, s.asked.get(usize::from(st.came))) {
        let mut a = at();
        if a.fits(asked.pages()) && (s.units == 0 || State::free(&st.units, s.units).is_some()) {
            let r = a.begins(request_slot);
            add(ModelMove::Begins(request_slot as u8), a, r);
        }
    }
    if st.way.len() < s.depth {
        let a = at();
        for one in a.parts(0) {
            for two in a.parts(1) {
                let parts = [one, two];
                let mut a = at();
                if parts != [ModelPart::Nothing; 2] && a.goes(parts).is_some() {
                    add(ModelMove::Goes(parts), a, Ok(()));
                }
            }
        }
    }
    if let Some(n) = st.way.iter().position(|r| !r.ran) {
        let gives = st.way[n]
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.gives && st.faults > 0);
        for fault in std::iter::once(None).chain(gives.map(|(i, _)| Some(i as u8))) {
            let mut a = at();
            a.st.faults -= u8::from(fault.is_some());
            let r = a.runs(n, fault);
            add(ModelMove::Runs { fault }, a, r);
        }
    }
    if let Some(first) = st.way.first().filter(|r| r.ran) {
        let told = |(i, r): (usize, &Row)| {
            let x = &st.request_slots[usize::from(r.request_slot)];
            let good = matches!(
                first.outs.get(i).and_then(|o| o.first()),
                Some(Out::Token(_))
            );
            (r.gives && good && x.phase == Phase::Live && x.of == r.of && st.stops > 0)
                .then_some(i as u8)
        };
        for stop in
            std::iter::once(None).chain(first.rows.iter().enumerate().filter_map(told).map(Some))
        {
            let mut a = at();
            a.st.stops -= u8::from(stop.is_some());
            let r = a.over(stop);
            add(ModelMove::Over { stop }, a, r);
        }
    }
    for (request_slot, x) in st
        .request_slots
        .iter()
        .enumerate()
        .filter(|(_, x)| x.phase == Phase::Live)
    {
        let mut a = at();
        a.offers(request_slot);
        if a.st.request_slots[request_slot].offered != x.offered {
            add(ModelMove::Offers(request_slot as u8), a, Ok(()));
        }
        let mut a = at();
        if let Some((place, theirs)) = a.may_join(request_slot) {
            a.joins(request_slot, place, theirs);
            add(ModelMove::Joins(request_slot as u8), a, Ok(()));
        }
        let mut a = at();
        if a.at_stop(request_slot) {
            let may = match s.hold {
                HoldRule::NothingRuns => st.way.is_empty(),
                HoldRule::OwnIsOver => !st.listed(request_slot),
                HoldRule::NoWait => true,
            };
            if may && a.holds(request_slot).is_some() {
                add(ModelMove::Holds(request_slot as u8), a, Ok(()));
            }
            let mut a = at();
            a.st.request_slots[request_slot].decided = x.sent;
            a.meets(ModelMet::HoldRefused);
            add(ModelMove::HoldsNot(request_slot as u8), a, Ok(()));
        }
        if st.leaves > 0 {
            let mut a = at();
            a.st.leaves -= 1;
            a.ends(request_slot, false);
            add(ModelMove::Leaves(request_slot as u8), a, Ok(()));
        }
    }
    let a = at();
    for text in a.may_go() {
        let mut a = at();
        a.lets_go(text);
        add(ModelMove::LetsGo(text), a, Ok(()));
    }
    for text in at().states_may_go() {
        let mut a = at();
        a.lets_state_go(text);
        add(ModelMove::LetsStateGo(text), a, Ok(()));
    }
    if st.aborts > 0 {
        let mut a = at();
        a.st.aborts -= 1;
        let mut r = Ok(());
        if s.plant == ModelPlant::AbortTells {
            // The host reads what the GPU left before.
            if let Some(request) = st
                .way
                .iter()
                .find(|r| !r.ran)
                .and_then(|r| r.rows.iter().find(|r| r.gives))
            {
                let request_slot = usize::from(request.request_slot);
                if st.request_slots[request_slot].phase == Phase::Live
                    && st.request_slots[request_slot].of == request.of
                {
                    r = a.tells(
                        request_slot,
                        st.picks.first().copied().unwrap_or(Out::Junk),
                        request.start,
                    );
                }
            }
        }
        a.st = State {
            stopped: true,
            ..State::new(s)
        };
        add(ModelMove::Stops, a, r);
    }
    all
}
