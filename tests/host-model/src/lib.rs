//! **A model of the host's step, walked through in every order**: two request slots, pages of two
//! cells, a store of recurrent states, records that run in stream order behind the host, pinned
//! slots that are written again, and a page table on the GPU that changes when a record runs. It
//! has no line of the server in it. It asks whether the rules of the design are enough, before
//! anybody proves them, and whether each rule is needed: a rule that is taken away on purpose
//! ([`ModelPlant`]) has to be heard.
//!
//! **It is checked by value.** Each page cell and each unit of the state store holds the text that
//! it was made from, and a row that finds another text there gives a token that is none. So a wrong
//! read is heard by the client's token, and not only seen in a list of owners. The tokens of a
//! request follow from its prompt alone ([`next`]).
//!
//! **How far it goes** ([`settings`]): two or three requests, two at a time, with prompts of one to
//! five tokens and answers of up to five; pages of two cells; a piece of a prompt of two tokens at
//! the most; one draft token a row; one fault, one stop token, one client that leaves and one stop
//! of the session in a run; one to four records on their way. What needs more than that it does not
//! find.
//!
//! What it does not show: anything of time, of a plan's bytes, of several GPUs or streams, of a
//! store with a window, or of a request slot whose row of the page table changes.
#![allow(
    missing_docs,
    reason = "a model for a design: names that say what they are have no line of their own"
)]
pub mod moves;
pub mod settings;
mod state;
pub mod walk;

/// The tokens of a text, 0 or 1 each, after a leading 1: so 1 is the empty text, and [`BAD`] is
/// none.
pub type Text = u16;
/// What a row makes of memory that does not hold its own text.
pub const BAD: Text = 0;
/// The empty text.
pub const EMPTY: Text = 1;

/// The cells of a page.
pub const CELLS: usize = 2;
/// The requests that run at once.
pub const REQUEST_SLOTS: usize = 2;
/// The most pages of a request.
pub const MOST_PAGES: usize = 3;
/// The most pages of a pool, and units of the store of states.
pub const MOST: usize = 8;

/// `t` with the token `w` behind it.
pub fn plus(t: Text, w: u8) -> Text {
    if t == BAD {
        BAD
    } else {
        t << 1 | u16::from(w & 1)
    }
}

/// How many tokens `t` has.
pub fn len(t: Text) -> usize {
    15 - t.max(1).leading_zeros() as usize
}

/// The first `n` tokens of `t`.
pub fn front(t: Text, n: usize) -> Text {
    t >> (len(t) - n)
}

/// Token `i` of `t`.
pub fn token(t: Text, i: usize) -> u8 {
    (t >> (len(t) - 1 - i) & 1) as u8
}

/// The token behind a text.
pub fn next(t: Text) -> u8 {
    ((t.count_ones() as usize + len(t) / 2) % 2) as u8
}

/// A request: its prompt, and how many tokens it wants.
#[derive(Clone, Copy, Debug)]
pub struct ModelAsked {
    pub prompt: Text,
    pub most: usize,
}

impl ModelAsked {
    /// Its prompt and all words that belong after it.
    pub fn story(&self) -> Text {
        (0..self.most).fold(self.prompt, |t, _| plus(t, next(t)))
    }

    /// The rows that it runs: its last token is not run.
    pub fn rows(&self) -> usize {
        len(self.prompt) + self.most - 1
    }

    /// The pages that it fills.
    pub fn pages(&self) -> usize {
        self.rows().div_ceil(CELLS)
    }
}

/// What a Hold waits for. A Hold lets a request's state stay for others, where the request stands
/// at the end of a page of its prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldRule {
    /// Only with no record on its way.
    NothingRuns,
    /// Once the last record of that request is over.
    OwnIsOver,
    /// At once: the next record reads the unit that the one before writes, in stream order.
    NoWait,
}

/// A rule of the design that is broken on purpose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelPlant {
    None,
    /// A row goes over the end of its pages without a new one.
    NoPage,
    /// Of two proposed steps one is kept, and the request slot moves on by two.
    MovesByAll,
    /// The output of a request that is over goes to the one that has its request slot now.
    StaleRequestSlot,
    /// The block is written, then the state is held, then the record goes.
    HoldAfterWrite,
    /// A Hold gives no new unit: the kept one is written over.
    WritesTheKept,
    /// One page goes to two request slots.
    PageTwice,
    /// A page is free at once though a record that runs reads it.
    PageFreeEarly,
    /// The GPU's page table is not told of a new page.
    TableEntryMissing,
    /// The block of fewer rows leaves the last rows of the one before.
    TailStays,
    /// A pinned slot is written before the record that reads it ran.
    SlotEarly,
    /// The token of a record that is not over is handed out when the session stops.
    AbortTells,
    /// A row is fed the token of the row beside it.
    FedByNeighbour,
    /// The pages of a request that ended in a fault stay to be found.
    FaultStays,
    /// Before a page is offered, the cache is asked for the page before it by its tokens, and not
    /// for the very page that the request slot holds there. So a request that read a page which a
    /// fault took out offers what it made from it once somebody has put those tokens in anew.
    FaultSpreads,
    /// Only the pages that the faulty request held are taken out, and not those that others put in
    /// behind them.
    LaterPagesStay,
    /// A state is hung on a page by the tokens, also on another request's: a fault of its own
    /// request does not find it there.
    StateByWords,
    /// A request slot goes over to an equal page of the cache though the page before it is one that
    /// a fault took out.
    JoinsAnywhere,
    /// The output of a row for nothing is handed out.
    DroppedTells,
    /// A row is fed from the GPU though it was not in the last record.
    FedAcrossAGap,
    /// A unit is free at once though a record that runs reads it.
    UnitFreeEarly,
    /// A kept state goes though a request that is to begin after it has no record yet.
    NoteDropped,
    /// The unit that a Hold gives is written into the block of the record before.
    HoldInBlockBefore,
    /// The unit that a Hold gives goes into the block as the one that is read.
    ReadsTheFresh,
    /// Two rows get one unit at a Hold.
    UnitTwice,
    /// The state of a step that did not count stays the row's own.
    SpareStays,
}

impl ModelPlant {
    pub const ALL: [ModelPlant; 25] = [
        ModelPlant::NoPage,
        ModelPlant::MovesByAll,
        ModelPlant::StaleRequestSlot,
        ModelPlant::HoldAfterWrite,
        ModelPlant::WritesTheKept,
        ModelPlant::PageTwice,
        ModelPlant::PageFreeEarly,
        ModelPlant::TableEntryMissing,
        ModelPlant::TailStays,
        ModelPlant::SlotEarly,
        ModelPlant::AbortTells,
        ModelPlant::FedByNeighbour,
        ModelPlant::FaultStays,
        ModelPlant::FaultSpreads,
        ModelPlant::LaterPagesStay,
        ModelPlant::StateByWords,
        ModelPlant::JoinsAnywhere,
        ModelPlant::DroppedTells,
        ModelPlant::FedAcrossAGap,
        ModelPlant::UnitFreeEarly,
        ModelPlant::NoteDropped,
        ModelPlant::HoldInBlockBefore,
        ModelPlant::ReadsTheFresh,
        ModelPlant::UnitTwice,
        ModelPlant::SpareStays,
    ];
}

/// What a walk goes over.
#[derive(Clone, Debug)]
pub struct Setting {
    pub name: &'static str,
    pub asked: Vec<ModelAsked>,
    pub pages: usize,
    /// The units of the store of states. 0: the model keeps none.
    pub units: usize,
    /// The records on their way at once, and the pinned slots.
    pub depth: usize,
    /// A row may take its token on the GPU, from the record before it.
    pub feeds: bool,
    /// A row may have one draft token behind its own.
    pub drafts: bool,
    pub hold: HoldRule,
    /// How many of these there are in a run: faults, stop tokens, clients that leave, a session
    /// that stops.
    pub faults: u8,
    pub stops: u8,
    pub leaves: u8,
    pub aborts: u8,
    pub plant: ModelPlant,
    /// The owners of pages and units are not looked at: only what is heard and what is found
    /// counts.
    pub by_value_alone: bool,
}
