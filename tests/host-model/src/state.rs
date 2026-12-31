//! **A state of the model**: what the host has put down, what is on its way, and what lies in the
//! GPU's memory. Pages and units have names from 1 on; 0 is none. Two states that differ only in
//! which page or unit has which name are one ([`State::named_anew`]).
use crate::{front, len, Setting, Text, BAD, CELLS, EMPTY, MOST, MOST_PAGES, REQUEST_SLOTS};

/// What the model calls a page or a unit by.
pub(crate) type Name = u8;

/// Whose a page or a unit is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub(crate) enum Owner {
    #[default]
    Free,
    /// Of this request slot alone, which writes it.
    Own(u8),
    /// Of the prefix cache: nobody writes it.
    Kept,
    /// Let go, and free once so many records are over.
    Going(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub(crate) enum Phase {
    #[default]
    Free,
    Live,
    /// Its request is over, and a record that runs has a row of it.
    Dropping,
}

/// A page of a request slot's list. `shared`: the cache's, which others may read too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Page {
    pub page: u8,
    pub shared: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub(crate) struct RequestSlot {
    pub phase: Phase,
    /// Its request, by its place among those that are asked.
    pub of: u8,
    /// The tokens that the host knows of it: its prompt and what it was told.
    pub known: Text,
    /// The rows that were sent, those that are over, and those after which a good token came.
    pub sent: u8,
    pub over: u8,
    pub good: u8,
    pub pages: Vec<Page>,
    /// The pages, by their places in the list, that the GPU's table was not told of.
    pub missing_entries: Vec<u8>,
    /// The unit that its next record writes.
    pub unit: u8,
    /// The unit that its next record reads, if that is another one.
    pub reads: u8,
    /// The states that stay and are not in the cache yet: how many tokens they are after, and their
    /// units.
    pub holds: Vec<(u8, u8)>,
    /// The states that it went on from or left for others, as long as they are there.
    pub states: Vec<u8>,
    /// The last page's end where it was decided whether a state stays.
    pub decided: u8,
    /// How many of its pages it offered to the cache.
    pub offered: u8,
    /// Its row in the last record, if that row gives the token that comes next.
    pub fed: Option<u8>,
    /// It read a page or a state that a fault took out of sharing.
    pub touched: bool,
}

/// A page in the cache, with the text up to its end, and the state after it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Entry {
    pub text: Text,
    pub page: u8,
    pub unit: u8,
    /// A later request can find it.
    pub found: bool,
}

/// The token that a step takes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Takes {
    Token(u8),
    /// What the row of this number put out in the record before.
    FromGpu(u8),
}

/// A row of a record, as the block says it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Row {
    pub request_slot: u8,
    pub of: u8,
    pub start: u8,
    pub takes: Vec<Takes>,
    /// Each of its steps gives an output, and the second one stands behind a draft token. Else its
    /// last one does, if `gives`.
    pub draft: bool,
    pub gives: bool,
    pub reads: u8,
    pub writes: Vec<u8>,
    /// What the page table is told with this record: a place of the list, and the page.
    pub tells: Vec<(u8, u8)>,
}

/// An output: a token, or what is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Out {
    Token(u8),
    /// Made from memory that did not hold the row's own text.
    Junk,
    /// The sampler left no token.
    Fault,
}

/// What a row put out, step after step.
pub(crate) type Outs = Vec<Out>;

/// The rows of a record, as its pinned block says them.
pub(crate) type Block = Vec<Row>;

/// A record on its way.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Record {
    /// The pinned slot that its block is in.
    pub slot: u8,
    /// What the host noted of its rows.
    pub rows: Vec<Row>,
    pub ran: bool,
    pub outs: Vec<Outs>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct State {
    pub request_slots: [RequestSlot; REQUEST_SLOTS],
    pub cache: Vec<Entry>,
    pub pages: [Owner; MOST + 1],
    pub units: [Owner; MOST + 1],
    /// The records on their way, the oldest first.
    pub way: Vec<Record>,
    /// How many requests came.
    pub came: u8,
    pub faults: u8,
    pub stops: u8,
    pub leaves: u8,
    pub aborts: u8,
    /// The session stopped.
    pub stopped: bool,
    /// Pages and units that a request touched which ended in a fault, or that were made from such a
    /// one.
    pub bad_pages: u16,
    pub bad_units: u16,
    // The GPU's memory, and the pinned blocks.
    pub cells: [[Text; CELLS]; MOST + 1],
    pub kept: [Text; MOST + 1],
    pub table: [[u8; MOST_PAGES]; REQUEST_SLOTS],
    pub picks: Vec<Out>,
    pub blocks: Vec<Block>,
}

impl State {
    pub fn new(s: &Setting) -> Self {
        State {
            request_slots: Default::default(),
            cache: vec![],
            pages: Default::default(),
            units: Default::default(),
            way: vec![],
            came: 0,
            faults: s.faults,
            stops: s.stops,
            leaves: s.leaves,
            aborts: s.aborts,
            stopped: false,
            bad_pages: 0,
            bad_units: 0,
            cells: [[EMPTY; CELLS]; MOST + 1],
            kept: [EMPTY; MOST + 1],
            table: [[0; MOST_PAGES]; REQUEST_SLOTS],
            picks: vec![],
            blocks: vec![vec![]; s.depth],
        }
    }

    /// A record on its way has a row of this request slot.
    pub fn listed(&self, request_slot: usize) -> bool {
        self.last_of(request_slot) > 0
    }

    /// How many records have to be over until none has a row of this request slot.
    pub fn last_of(&self, request_slot: usize) -> u8 {
        let has = |r: &Record| {
            r.rows
                .iter()
                .any(|row| usize::from(row.request_slot) == request_slot)
        };
        self.way.iter().rposition(has).map_or(0, |i| i as u8 + 1)
    }

    /// The first free page or unit.
    pub fn free(of: &[Owner; MOST + 1], n: usize) -> Option<u8> {
        (1..=n).find(|i| of[*i] == Owner::Free).map(|i| i as u8)
    }

    /// Whether some request slot's list has this page.
    pub fn is_read(&self, page: Name) -> bool {
        self.request_slots
            .iter()
            .any(|s| s.pages.iter().any(|p| p.page == page))
    }

    /// Whether some request is to go on from this unit and has no record for it yet.
    pub fn is_awaited(&self, unit: u8) -> bool {
        unit != 0 && self.request_slots.iter().any(|s| s.reads == unit)
    }

    /// The page is one that the cache has and gives to others.
    pub fn is_found(&self, page: Name) -> bool {
        self.cache.iter().any(|e| e.found && e.page == page)
    }

    /// The entry with this text, of those that can be found.
    pub fn entry(&self, text: Text) -> Option<usize> {
        self.cache.iter().position(|e| e.found && e.text == text)
    }

    /// Whether a record that did not run yet reads this page or this unit.
    pub fn runs_on(&self, page: Name, unit: Name) -> bool {
        let reads = |row: &Row| {
            let told = row.tells.iter().any(|(_, p)| *p == page);
            let table = self.table[usize::from(row.request_slot)].contains(&page);
            told || table || unit != 0 && row.reads == unit
        };
        self.way
            .iter()
            .filter(|r| !r.ran)
            .any(|r| r.rows.iter().any(reads))
    }

    /// What nobody can tell apart gets one form: names of pages and units by where they are met
    /// first, and nothing in memory that no rule may read.
    pub fn named_anew(mut self, s: &Setting) -> Self {
        self.cache.sort_unstable();
        for (i, request_slot) in self.request_slots.iter_mut().enumerate() {
            request_slot.missing_entries.sort_unstable();
            request_slot.states.sort_unstable();
            if request_slot.phase == Phase::Free {
                *request_slot = RequestSlot::default();
                self.table[i] = [0; MOST_PAGES];
            }
        }
        // What a free page or unit holds nobody may ask, but for a record that has not run: it
        // finds there what was there.
        let waits: Vec<Row> = self
            .way
            .iter()
            .filter(|r| !r.ran)
            .flat_map(|r| r.rows.clone())
            .collect();
        let asks = |page: u8, unit: u8| {
            let table = |r: &Row| {
                self.table[usize::from(r.request_slot)].contains(&page)
                    || r.tells.iter().any(|t| t.1 == page)
            };
            waits.iter().any(|r| {
                page != 0 && table(r) || unit != 0 && (r.reads == unit || r.writes.contains(&unit))
            })
        };
        let (pages, units): (Vec<bool>, Vec<bool>) =
            (0..=MOST as u8).map(|i| (asks(i, 0), asks(0, i))).unzip();
        for p in 1..=MOST {
            if self.pages[p] == Owner::Free && !pages[p] {
                self.cells[p] = [EMPTY; CELLS];
                self.bad_pages &= !(1 << p);
            }
            if self.units[p] == Owner::Free && !units[p] {
                self.kept[p] = EMPTY;
                self.bad_units &= !(1 << p);
            }
        }
        if !s.feeds {
            self.picks.clear();
        }
        let mut page = Names::default();
        let mut unit = Names::default();
        for (request_slot, table) in self.request_slots.iter().zip(&self.table) {
            request_slot.pages.iter().for_each(|p| page.meet(p.page));
            table.iter().for_each(|p| page.meet(*p));
            unit.meet(request_slot.unit);
            unit.meet(request_slot.reads);
            request_slot.holds.iter().for_each(|h| unit.meet(h.1));
            request_slot.states.iter().for_each(|u| unit.meet(*u));
        }
        for e in &self.cache {
            page.meet(e.page);
            unit.meet(e.unit);
        }
        for row in self
            .way
            .iter()
            .flat_map(|r| &r.rows)
            .chain(self.blocks.iter().flatten())
        {
            row.tells.iter().for_each(|t| page.meet(t.1));
            unit.meet(row.reads);
            row.writes.iter().for_each(|u| unit.meet(*u));
        }
        // Those that nobody names: the ones that are going first, by when.
        for (names, owners) in [(&mut page, &self.pages), (&mut unit, &self.units)] {
            let mut rest: Vec<u8> = (1..=MOST as u8)
                .filter(|i| names.to[usize::from(*i)] == 0)
                .collect();
            rest.sort_by_key(|i| match owners[usize::from(*i)] {
                Owner::Going(n) => (0, n),
                Owner::Own(n) => (1, n),
                Owner::Kept => (2, 0),
                Owner::Free => (3, 0),
            });
            rest.into_iter().for_each(|i| names.meet(i));
        }
        let (page, unit) = (page.to, unit.to);
        let p = |x: &mut u8| *x = page[usize::from(*x)];
        let u = |x: &mut u8| *x = unit[usize::from(*x)];
        for (request_slot, table) in self.request_slots.iter_mut().zip(&mut self.table) {
            request_slot.pages.iter_mut().for_each(|x| p(&mut x.page));
            table.iter_mut().for_each(p);
            u(&mut request_slot.unit);
            u(&mut request_slot.reads);
            request_slot.holds.iter_mut().for_each(|h| u(&mut h.1));
            request_slot.states.iter_mut().for_each(u);
            request_slot.states.sort_unstable();
        }
        for e in &mut self.cache {
            p(&mut e.page);
            u(&mut e.unit);
        }
        for row in self
            .way
            .iter_mut()
            .flat_map(|r| &mut r.rows)
            .chain(self.blocks.iter_mut().flatten())
        {
            row.tells.iter_mut().for_each(|t| p(&mut t.1));
            u(&mut row.reads);
            row.writes.iter_mut().for_each(u);
        }
        let (old_pages, old_units, old_cells, old_kept) =
            (self.pages, self.units, self.cells, self.kept);
        let (bad_pages, bad_units) = (self.bad_pages, self.bad_units);
        (self.bad_pages, self.bad_units) = (0, 0);
        for i in 1..=MOST {
            let (a, b) = (usize::from(page[i]), usize::from(unit[i]));
            (self.pages[a], self.cells[a]) = (old_pages[i], old_cells[i]);
            (self.units[b], self.kept[b]) = (old_units[i], old_kept[i]);
            self.bad_pages |= (bad_pages >> i & 1) << a;
            self.bad_units |= (bad_units >> i & 1) << b;
        }
        self
    }

    /// **What has to hold in every state.**
    ///
    /// # Errors
    /// The first thing that does not.
    pub fn is_right(&self, s: &Setting) -> Result<(), String> {
        if self.stopped {
            return Ok(());
        }
        // What can be found holds what it says: it was put there after the record that wrote it.
        for e in self.cache.iter().filter(|e| e.found) {
            let n = len(e.text);
            let right =
                |c: usize| self.cells[usize::from(e.page)][c] == front(e.text, n - CELLS + 1 + c);
            if !(0..CELLS).all(right) {
                return Err(format!(
                    "the cache gives a page for {:b} that holds another text",
                    e.text
                ));
            }
            if e.unit != 0 && self.kept[usize::from(e.unit)] != e.text {
                return Err(format!(
                    "the cache gives a state for {:b} that is another one",
                    e.text
                ));
            }
        }
        let bad = |e: &&Entry| {
            e.found
                && (self.bad_pages >> e.page & 1 == 1
                    || e.unit != 0 && self.bad_units >> e.unit & 1 == 1)
        };
        if let Some(e) = self.cache.iter().find(bad) {
            return Err(format!(
                "a later request finds {:b}, which a faulty one touched or which was made from that",
                e.text
            ));
        }
        if s.by_value_alone {
            return Ok(());
        }
        for i in 1..=s.pages {
            let own = self
                .request_slots
                .iter()
                .enumerate()
                .flat_map(|(n, x)| x.pages.iter().map(move |p| (n, p)));
            let of: Vec<Owner> = own
                .filter(|(_, p)| usize::from(p.page) == i && !p.shared)
                .map(|(n, _)| Owner::Own(n as u8))
                .chain(
                    self.cache
                        .iter()
                        .filter(|e| usize::from(e.page) == i)
                        .map(|_| Owner::Kept),
                )
                .collect();
            one_owner("page", i, self.pages[i], &of)?;
        }
        for i in 1..=s.units {
            let is = |u: &u8| usize::from(*u) == i;
            let mut of = vec![];
            for (n, x) in self.request_slots.iter().enumerate() {
                of.extend(Some(x.unit).filter(is).map(|_| Owner::Own(n as u8)));
                of.extend(x.holds.iter().filter(|h| is(&h.1)).map(|_| Owner::Kept));
            }
            of.extend(
                self.cache
                    .iter()
                    .filter(|e| is(&e.unit))
                    .map(|_| Owner::Kept),
            );
            // The state behind a step of a draft token is the row's until its token is judged.
            for row in self
                .way
                .iter()
                .flat_map(|r| &r.rows)
                .filter(|row| row.draft)
            {
                let live = &self.request_slots[usize::from(row.request_slot)];
                if live.phase == Phase::Live && live.of == row.of {
                    of.extend(
                        row.writes[1..]
                            .iter()
                            .filter(|u| is(u))
                            .map(|_| Owner::Own(row.request_slot)),
                    );
                }
            }
            one_owner("unit", i, self.units[i], &of)?;
        }
        Ok(())
    }

    /// Whether the run is over, with everything given back.
    pub fn is_over(&self, s: &Setting) -> bool {
        self.stopped
            || usize::from(self.came) == s.asked.len()
                && self.way.is_empty()
                && self.request_slots.iter().all(|x| x.phase == Phase::Free)
                && self
                    .pages
                    .iter()
                    .chain(&self.units)
                    .all(|o| matches!(o, Owner::Free | Owner::Kept))
    }
}

fn one_owner(what: &str, i: usize, says: Owner, of: &[Owner]) -> Result<(), String> {
    match (says, of) {
        (Owner::Free | Owner::Going(_), []) => Ok(()),
        (Owner::Own(_) | Owner::Kept, [one]) if *one == says => Ok(()),
        _ => Err(format!(
            "{what} {i} is put down as {says:?}, and it is held as {of:?}"
        )),
    }
}

/// New names, in the order in which the old ones are met.
#[derive(Default)]
struct Names {
    to: [u8; MOST + 1],
    met: u8,
}

impl Names {
    fn meet(&mut self, old: u8) {
        if old != 0 && self.to[usize::from(old)] == 0 {
            self.met += 1;
            self.to[usize::from(old)] = self.met;
        }
    }
}

/// The text of a page's cell or of a unit, for a row that reads it: none where it is another
/// length.
pub(crate) fn of_length(t: Text, n: usize) -> Text {
    if t != BAD && len(t) == n {
        t
    } else {
        BAD
    }
}
