//! **Which page goes first** ([`LastStateOrder`]): the page order ([`PageOrder`]) of a prefix cache
//! that also has pages in the host's memory. A text is copied there from its end, the text that
//! grew longest ago first. In the host's memory, pages give up their places in the order in which
//! they left the GPU, the end of a text before the pages that it follows; a text that is still on
//! the GPU gives up all its copies at once. Of a text's states, the last one is copied, and the one
//! at a mark where texts diverge.
//!
//! **Intermediate checkpoints** are copied too, one in each checkpoint interval of a text, but only
//! if a place for a state is free, and they give up their places before all others. They are kept
//! because a client may cut off the end of a conversation, which then continues from a place before
//! its last state. An intermediate checkpoint becomes the last state itself once the later one is
//! lost.
//!
//! The marks are in queues, called lines here: each is in at most one of the four lines for pages
//! on the GPU, and in at most one of the two for the host's memory. The lines are tables with a
//! place for each mark's number, allocated at verified startup, so they never grow. A mark is added
//! at an end of a line, and removed from anywhere, in constant time. All of this is advice: the
//! engine checks each answer, and the tests compare the tables with plain lists.
use coral_runtime_execution::session::control::marks::order::{
    HostWindowOrder, LaterReader, MarkLocation, MarkLocations, PageOrder, StateOffload, NO_MARK,
};
use vstd::prelude::*;
use window::Windows;

mod window;

verus! {

/// No mark's number.
const NONE: u32 = NO_MARK;

/// Ends of texts that are on the GPU and in the host's memory. They leave the GPU first, because
/// nothing is lost with them.
const RESTS: usize = 0;

/// Ends of texts that are only on the GPU, the one that grew longest ago first. They are copied
/// next, and leave the GPU next if no copy helps.
const GREW: usize = 1;

/// Marks that are only on the GPU and before which a copy stopped: what comes after them was handed
/// out for copying, or is in the host cache. They are copied before all others. They leave the GPU
/// after the ends of texts in the other two lines, because what is in the host cache after them
/// goes too.
const BEGUN: usize = 2;

/// **The host's line**: marks that left the GPU, in that order, so a text's end is before the pages
/// that it follows. A mark whose page came back to the GPU keeps its place, but there it gives up
/// only its copy, not its page. The same holds for the copies of a text that rested on the GPU and
/// went on there ([`LastStateOrder::goes_on`]). Otherwise such copies would fill the host's memory
/// with no use, and the page that has just left the GPU would be the only one with a place to give
/// up.
const HOST_LINE: usize = 3;

/// **Marks on the GPU whose copy has the only state.** They have nothing to give up as long as the
/// GPU does not have that state. Each is checked again when a place is needed, and there are no
/// more of them than places for states.
const KEPT: usize = 4;

/// **Marks on the GPU from which a copy may begin while a request still uses the text**
/// ([`PageOrder::grows`]), and the marks before them where such a copy stopped. Once their text
/// rests, they are copied after the ends of texts: if a text rests only for a moment, its end is to
/// be copied first.
const EARLY: usize = 5;

/// No line.
const NOWHERE: usize = 6;

/// The only line of the table of intermediate checkpoints.
const INTERMEDIATE_CHECKPOINTS: usize = 0;

/// Where a number is: its line, and its neighbours there.
#[derive(Clone, Copy)]
struct Stand {
    line: usize,
    ahead: u32,
    behind: u32,
}

/// The two ends of a line, and how many numbers it has.
#[derive(Clone, Copy)]
struct Ends {
    first: u32,
    last: u32,
    count: usize,
}

/// The lines of one table. A number is in at most one of them.
struct Table {
    stands: Vec<Stand>,
    ends: Vec<Ends>,
}

impl Table {
    /// Empty lines for the numbers below `numbers`.
    fn new(numbers: usize) -> (l: Table) {
        Table {
            stands: vec![Stand { line: NOWHERE, ahead: NONE, behind: NONE }; numbers],
            ends: vec![Ends { first: NONE, last: NONE, count: 0 }; NOWHERE],
        }
    }

    /// Removes number `n` from its line, if it is in one.
    fn leaves(&mut self, n: u32) {
        if n as usize >= self.stands.len() {
            return;
        }
        let at = self.stands[n as usize];
        let (line, ahead, behind) = (at.line, at.ahead, at.behind);
        if line >= self.ends.len() {
            return;
        }
        if (ahead as usize) < self.stands.len() {
            self.stands[ahead as usize].behind = behind;
        } else {
            self.ends[line].first = behind;
        }
        if (behind as usize) < self.stands.len() {
            self.stands[behind as usize].ahead = ahead;
        } else {
            self.ends[line].last = ahead;
        }
        let count = self.ends[line].count.saturating_sub(1);
        self.ends[line].count = count;
        self.stands[n as usize] = Stand { line: NOWHERE, ahead: NONE, behind: NONE };
    }

    /// Makes number `n` the last one of `line`, and removes it from wherever it was.
    fn put_last(&mut self, line: usize, n: u32) {
        self.leaves(n);
        if n as usize >= self.stands.len() || line >= self.ends.len() {
            return;
        }
        let last = self.ends[line].last;
        self.stands[n as usize] = Stand { line, ahead: last, behind: NONE };
        if (last as usize) < self.stands.len() {
            self.stands[last as usize].behind = n;
        } else {
            self.ends[line].first = n;
        }
        let count = self.ends[line].count.saturating_add(1);
        self.ends[line].last = n;
        self.ends[line].count = count;
    }

    /// Makes number `n` the first one of `line`, and removes it from wherever it was.
    fn put_first(&mut self, line: usize, n: u32) {
        self.leaves(n);
        if n as usize >= self.stands.len() || line >= self.ends.len() {
            return;
        }
        let first = self.ends[line].first;
        self.stands[n as usize] = Stand { line, ahead: NONE, behind: first };
        if (first as usize) < self.stands.len() {
            self.stands[first as usize].ahead = n;
        } else {
            self.ends[line].last = n;
        }
        let count = self.ends[line].count.saturating_add(1);
        self.ends[line].first = n;
        self.ends[line].count = count;
    }

    /// The first number of `line`, or `u32::MAX` if it is empty.
    fn first(&self, line: usize) -> (n: u32) {
        if line < self.ends.len() {
            self.ends[line].first
        } else {
            NONE
        }
    }

    /// The number right after `n` in its line, or `u32::MAX`.
    fn next(&self, n: u32) -> (m: u32) {
        if (n as usize) < self.stands.len() {
            self.stands[n as usize].behind
        } else {
            NONE
        }
    }

    /// Whether `n` is in `line`.
    fn is_in(&self, line: usize, n: u32) -> (b: bool) {
        (n as usize) < self.stands.len() && self.stands[n as usize].line == line
    }

    /// How many numbers are in `line`.
    fn count(&self, line: usize) -> (n: usize) {
        if line < self.ends.len() {
            self.ends[line].count
        } else {
            0
        }
    }
}

/// What is remembered of a mark besides its place in the lines.
#[derive(Clone, Copy)]
struct Note {
    /// A request waits for its page to be copied back, so the mark is passed over once in the line
    /// of those in the host cache ([`HOST_LINE`]).
    asked: bool,
    /// The same for its state in the line of the intermediate checkpoints. Each of the two lines
    /// passes the mark over once.
    skip_checkpoint_once: bool,
    /// The place in its text of the nearest page after it whose state is being copied to the host's
    /// memory or is there. [`NONE`]: there is none.
    later_host_state: u32,
    /// How many marks come right after it, wherever their pages are.
    child_count: u32,
    /// A request stopped there and left its state for all requests that begin with the same tokens.
    parts: bool,
    /// Something right after it was handed out for copying, so it may be only in the host cache.
    cut: bool,
    /// A copy may begin there although its text goes on ([`PageOrder::grows`]).
    early: bool,
}

/// The note of a number that no mark has.
const fn no_note() -> (x: Note) {
    Note {
        asked: false,
        skip_checkpoint_once: false,
        later_host_state: NONE,
        child_count: 0,
        parts: false,
        cut: false,
        early: false,
    }
}

/// The order of pages that the module's documentation describes.
pub struct LastStateOrder {
    card: Table,
    host: Table,
    /// The intermediate checkpoints in the host's memory, in one line, the one that was copied
    /// there first in front. A mark here may have none any more, so each is checked when it is
    /// taken.
    intermediate_checkpoints: Table,
    notes: Vec<Note>,
    windows: Windows,
    /// How many pages a checkpoint interval has. 0: no intermediate checkpoint is copied.
    checkpoint_interval_pages: usize,
}

/// The place of a mark in its text, or [`NONE`] if it does not fit.
fn place_in_text(x: &MarkLocation) -> (p: u32) {
    if x.place < NONE as usize {
        x.place as u32
    } else {
        NONE
    }
}

impl LastStateOrder {
    /// What is remembered of mark `n`.
    fn note(&self, n: u32) -> (x: Note) {
        if (n as usize) < self.notes.len() {
            self.notes[n as usize]
        } else {
            no_note()
        }
    }

    fn set(&mut self, n: u32, x: Note) {
        if (n as usize) < self.notes.len() {
            self.notes[n as usize] = x;
        }
    }

    /// Records that the nearest state after `n` that is in the host's memory, or is being copied
    /// there, is that of the page at place `at` of its text. [`NONE`]: there is none.
    fn set_later_host_state(&mut self, n: u32, at: u32) {
        let x = self.note(n);
        self.set(n, Note { later_host_state: at, ..x });
    }

    /// **Whether the state of mark `n` is an intermediate checkpoint**: there is a later state
    /// after it, in another checkpoint interval of the text, and texts do not diverge here.
    fn is_intermediate_checkpoint<L: MarkLocations>(&self, at: &L, n: u32, x: &MarkLocation) -> (b:
        bool) {
        let later = self.note(n).later_host_state;
        later != NONE && !self.is_parting(at, n) && match (
            x.place.checked_div(self.checkpoint_interval_pages),
            (later as usize).checked_div(self.checkpoint_interval_pages),
        ) {
            (Some(a), Some(b)) => a != b,
            _ => false,
        }
    }

    /// How many marks come right after mark `n`, wherever their pages are. Marks with equal tokens
    /// each count. For the tests.
    pub fn child_count(&self, n: u32) -> (c: u32) {
        self.note(n).child_count
    }

    /// **Whether texts diverge at `n`**, so that its state is worth its place whatever comes after
    /// it: two texts go on from there, or a request stopped there for all that begin with the same
    /// tokens. That request may have evicted the pages of the others, so its own text may be the
    /// only one after the mark, yet each of the others goes on from there with its next question.
    /// Marks side by side with the same tokens are one text: a conversation that generates its
    /// answer again next to the old one does not diverge.
    fn is_parting<L: MarkLocations>(&self, at: &L, n: u32) -> (b: bool) {
        self.note(n).parts || (self.note(n).child_count > 1 && !at.one_way(n))
    }

    /// Whether mark `n` is set apart because its copy has the only state. For the tests.
    pub fn is_host_only(&self, n: u32) -> (b: bool) {
        self.host.is_in(KEPT, n)
    }

    /// How many marks are in the lines, without those that are set apart. For the tests.
    pub fn waiting(&self) -> (n: usize) {
        self.card.count(RESTS).saturating_add(self.card.count(GREW)).saturating_add(
            self.card.count(BEGUN),
        ).saturating_add(self.card.count(EARLY)).saturating_add(self.host.count(HOST_LINE))
    }

    /// **A text ends at mark `n` on the GPU**: it is to be copied to the host's memory, or it is
    /// there already and can leave the GPU. Whoever makes a mark such an end must call this, or the
    /// text is forgotten. `next`: what came after the mark has just left, so the mark is the next
    /// one to go.
    fn ends_at<L: MarkLocations>(&mut self, at: &L, n: u32, next: bool) {
        let Some(x) = at.mark_location(n) else {
            return;
        };
        let line = if !may_go(&x) {
            if !(x.on_device && x.in_host_cache && x.device_child_count == 0) {
                return;
            }
            RESTS
        } else {
            // No text goes on after this end, so whatever a copy might have begun with while a
            // request used the text is handled as for any other text. Otherwise the page before it
            // would be in the line that is asked last, and after each page of this text the end of
            // another one would be copied: one copy for each page.
            let own = self.note(n);
            self.set(n, Note { early: false, ..own });
            if own.cut {
                BEGUN
            } else {
                if own.early {
                    // What came after it left the GPU, so its last pages are copied with their
                    // pages of the sliding-window store.
                    self.windows.ends(n);
                }
                GREW
            }
        };
        if next || line == BEGUN {
            self.card.put_first(line, n);
        } else {
            self.card.put_last(line, n);
        }
    }

    /// **The text that rested at mark `n` goes on, on the GPU.** From here on, the copies of its
    /// pages up to `n` are in the host's line, after everything that left before, the text's end
    /// before the pages that it follows. Each mark is added once for each copy, so all these walks
    /// together are as long as what was copied.
    fn goes_on<L: MarkLocations>(&mut self, at: &L, n: u32) {
        let (mut n, mut most) = (n, at.marks());
        while most > 0
            decreases most,
        {
            most -= 1;
            let Some(x) = at.mark_location(n) else {
                break;
            };
            if !x.on_device || !x.in_host_cache || self.host.is_in(HOST_LINE, n) || self.host.is_in(
                KEPT,
                n,
            ) {
                break;
            }
            self.host.put_last(HOST_LINE, n);
            n = x.before;
        }
    }

    /// **The copies of the pages up to a prompt's end at mark `n` give up no place while its text
    /// goes on.** The text's next question reads the pages of the sliding-window store before that
    /// end. After a short turn, some of them were copied before the turn began, so
    /// [`Self::goes_on`] put them in the host's line. A copy that gives up its place there takes
    /// its page of the sliding-window store along, which the GPU no longer has once the answer is
    /// long. The copies are put in the line again when the text goes on after another question, or
    /// leaves the GPU.
    fn end_stands_on<L: MarkLocations>(&mut self, at: &L, n: u32) {
        let (mut n, mut most) = (n, at.marks());
        while most > 0
            decreases most,
        {
            most -= 1;
            let Some(x) = at.mark_location(n) else {
                break;
            };
            if x.in_host_cache {
                if !self.windows.has(n) {
                    break;
                }
                if x.on_device && self.host.is_in(HOST_LINE, n) {
                    self.host.leaves(n);
                }
            }
            n = x.before;
        }
    }

    /// A page is on the GPU after mark `n`, if there is a mark of that number, so no text ends
    /// there. If a copy stopped at the mark, it stays in its line, because the copy continues
    /// there.
    fn ends_no_more(&mut self, n: u32) {
        if !self.card.is_in(BEGUN, n) && !self.card.is_in(EARLY, n) {
            self.card.leaves(n);
        }
    }

    /// **The first mark of `line` whose page on the GPU may go**: `may` says that nobody reads it.
    /// `ends`: only a mark with none on the GPU after it. A mark that is read goes to the end of
    /// its line, because its text is in use; but one where a copy stopped or may begin keeps its
    /// place.
    fn first_of<L: MarkLocations, F: Fn(u32) -> bool>(
        &mut self,
        at: &L,
        line: usize,
        ends: bool,
        may: &F,
    ) -> (r: Option<u32>)
        requires
            forall|n: u32| #[trigger] may.requires((n,)),
    {
        let (mut n, mut left) = (self.card.first(line), self.card.count(line));
        while left > 0
            invariant
                forall|n: u32| #[trigger] may.requires((n,)),
            decreases left,
        {
            left -= 1;
            let next = self.card.next(n);
            if let Some(x) = at.mark_location(n) {
                if x.on_device && (line == RESTS) == x.in_host_cache && (!ends
                    || x.device_child_count == 0) {
                    if may(n) {
                        return Some(n);
                    }
                    if line != BEGUN && line != EARLY {
                        self.card.put_last(line, n);
                    }
                }
            }
            n = next;
        }
        None
    }

    /// **A mark is out of the host's line only as long as it has nothing to give up.** A mark that
    /// was set apart because its copy had the only state becomes the first in line once the GPU has
    /// that state again or the copy no longer has it.
    fn asks_kept<L: MarkLocations, F: Fn(u64) -> bool>(&mut self, at: &L, stays: &F)
        requires
            forall|s: u64| #[trigger] stays.requires((s,)),
    {
        let (mut n, mut left) = (self.host.first(KEPT), self.host.count(KEPT));
        while left > 0
            invariant
                forall|s: u64| #[trigger] stays.requires((s,)),
            decreases left,
        {
            left -= 1;
            let next = self.host.next(n);
            if let Some(x) = at.mark_location(n) {
                if !x.state_in_host_cache || stays(x.step) {
                    self.host.put_first(HOST_LINE, n);
                }
            }
            n = next;
        }
    }

    /// Records that no state is in the host's memory after mark `b`, nor after the marks before it,
    /// back to one that has its own state there or where another text goes on.
    fn clear_later_host_state<L: MarkLocations>(&mut self, at: &L, b: u32) {
        let (mut b, mut most) = (b, at.marks());
        while most > 0 && self.note(b).later_host_state != NONE && self.note(b).child_count <= 1
            decreases most,
        {
            most -= 1;
            self.set_later_host_state(b, NONE);
            let Some(x) = at.mark_location(b) else {
                break;
            };
            if x.state_in_host_cache {
                break;
            }
            b = x.before;
        }
    }

    /// **A text grew from mark `b`, and the state at its new end, at place `to`, is in the host's
    /// memory.** The last state before it there is of no more use, unless texts diverge at its
    /// mark: this returns that mark. In another checkpoint interval the state stays, as an
    /// intermediate checkpoint.
    fn former_state<L: MarkLocations>(&mut self, at: &L, b: u32, to: u32) -> (r: Option<u32>) {
        let (mut b, mut most) = (b, at.marks());
        while most > 0
            decreases most,
        {
            most -= 1;
            let Some(x) = at.mark_location(b) else {
                break;
            };
            if !x.in_host_cache || self.is_parting(at, b) {
                break;
            }
            self.set_later_host_state(b, to);
            if x.state_in_host_cache {
                if self.is_intermediate_checkpoint(at, b, &x) {
                    self.intermediate_checkpoints.put_last(INTERMEDIATE_CHECKPOINTS, b);
                    return None;
                }
                return Some(b);
            }
            b = x.before;
        }
        None
    }
}

/// Whether the mark is only on the GPU and is not handed out for copying.
fn may_go(x: &MarkLocation) -> (b: bool) {
    x.on_device && !x.in_host_cache && !x.sent
}

impl PageOrder for LastStateOrder {
    fn new(marks: usize, checkpoint_interval_pages: usize) -> (o: Self) {
        LastStateOrder {
            card: Table::new(marks),
            host: Table::new(marks),
            intermediate_checkpoints: Table::new(marks),
            notes: vec![no_note(); marks],
            windows: Windows::new(marks),
            checkpoint_interval_pages,
        }
    }

    fn insert_mark<L: MarkLocations>(&mut self, at: &L, n: u32, parts: bool) {
        let own = self.note(n);
        self.windows.forgets(n);
        self.set(n, Note { parts, ..own });
        if let Some(x) = at.mark_location(n) {
            let b = self.note(x.before);
            self.set(x.before, Note { child_count: b.child_count.saturating_add(1), ..b });
            self.ends_no_more(x.before);
            self.goes_on(at, x.before);
        }
        self.ends_at(at, n, false);
    }

    fn device_page_restored<L: MarkLocations>(&mut self, at: &L, n: u32) {
        if let Some(x) = at.mark_location(n) {
            self.ends_no_more(x.before);
        }
        self.ends_at(at, n, false);
        let own = self.note(n);
        self.set(n, Note { asked: false, skip_checkpoint_once: false, ..own });
    }

    fn left_card<L: MarkLocations>(&mut self, at: &L, n: u32) {
        self.card.leaves(n);
        let Some(x) = at.mark_location(n) else {
            return;
        };
        if x.in_host_cache {
            self.host.put_last(HOST_LINE, n);
            self.windows.left_card(n);
        }
        if let Some(b) = at.mark_location(x.before) {
            if b.device_child_count == 0 {
                // The text ends there from here on.
                self.ends_at(at, x.before, true);
            }
        }
    }

    fn gone<L: MarkLocations>(&mut self, at: &L, n: u32, before: u32) {
        self.card.leaves(n);
        self.host.leaves(n);
        self.windows.forgets(n);
        self.intermediate_checkpoints.leaves(n);
        self.set(n, no_note());
        let b = self.note(before);
        self.set(before, Note { child_count: b.child_count.saturating_sub(1), ..b });
        // What came after the mark `before` is gone, and the state with it. If another text goes on
        // from there, it may have its own state. If it has none, the mark's page is copied without
        // its state until that text goes too: some tokens are then computed again, and none is
        // wrong.
        if b.child_count <= 1 {
            self.clear_later_host_state(at, before);
        }
    }

    fn offload_started<L: MarkLocations>(&mut self, at: &L, n: u32, recurrent_state: bool) {
        self.card.leaves(n);
        let Some(x) = at.mark_location(n) else {
            return;
        };
        self.windows.goes_out(n, x.before);
        let b = self.note(x.before);
        let later = if recurrent_state {
            place_in_text(&x)
        } else {
            self.note(n).later_host_state
        };
        self.set(
            x.before,
            Note {
                cut: true,
                later_host_state: if later == NONE {
                    b.later_host_state
                } else {
                    later
                },
                ..b
            },
        );
        if let Some(y) = at.mark_location(x.before) {
            if may_go(&y) {
                // The copy continues there, in the line that it came from. A copy from a text's end
                // also takes over what might have been copied while a request used the text.
                let early = self.note(n).early;
                let b = self.note(x.before);
                self.set(x.before, Note { early, ..b });
                self.card.put_first(
                    if early {
                        EARLY
                    } else {
                        BEGUN
                    },
                    x.before,
                );
            }
        }
    }

    fn offload_cancelled<L: MarkLocations>(&mut self, at: &L, n: u32) {
        let Some(x) = at.mark_location(n) else {
            return;
        };
        let (cut, early) = (self.note(n).cut, self.note(n).early);
        if early && x.device_child_count > 0 {
            self.card.put_first(EARLY, n);
        } else if cut || x.device_child_count == 0 {
            self.card.put_first(
                if cut {
                    BEGUN
                } else {
                    GREW
                },
                n,
            );
        } else {
            // A mark after this one is to go first, and this one is added again after it.
            self.card.leaves(n);
        }
        // Its state was not copied either, and the copy did not reach the mark before it. Both are
        // recorded again when it is copied.
        let b = self.note(x.before);
        if x.before != NONE && b.child_count <= 1 {
            self.set(x.before, Note { cut: false, later_host_state: NONE, ..b });
            self.card.leaves(x.before);
        }
    }

    fn offload_finished<L: MarkLocations>(&mut self, at: &L, n: u32) -> (b: Option<u32>) {
        let x = at.mark_location(n)?;
        if x.state_in_host_cache && self.is_intermediate_checkpoint(at, n, &x) {
            self.intermediate_checkpoints.put_last(INTERMEDIATE_CHECKPOINTS, n);
        }
        let later = if x.state_in_host_cache {
            place_in_text(&x)
        } else {
            self.note(n).later_host_state
        };
        let former = if later == NONE {
            None
        } else {
            self.former_state(at, x.before, later)
        };
        self.ends_at(at, n, false);
        former
    }

    /// A request that still waits for a request slot uses the mark, as a lookup does on the GPU, so
    /// the mark goes to the end of its line. Only a copy that begins at once is waited for.
    fn wanted<L: MarkLocations>(&mut self, at: &L, n: u32, comes: bool) {
        if let Some(x) = at.mark_location(n) {
            if x.in_host_cache && comes {
                let own = self.note(n);
                self.set(n, Note { asked: true, skip_checkpoint_once: true, ..own });
            } else if !comes {
                if self.host.is_in(HOST_LINE, n) {
                    self.host.put_last(HOST_LINE, n);
                }
                if self.intermediate_checkpoints.is_in(INTERMEDIATE_CHECKPOINTS, n) {
                    self.intermediate_checkpoints.put_last(INTERMEDIATE_CHECKPOINTS, n);
                }
            }
        }
    }

    fn next_out<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, may: &F) -> (g: Option<
        (u32, StateOffload),
    >) {
        let begun = self.first_of(at, BEGUN, false, may);
        let n = match begun {
            Some(n) => n,
            None => match self.first_of(at, GREW, false, may) {
                Some(n) => n,
                None => self.first_of(at, EARLY, false, may)?,
            },
        };
        let x = at.mark_location(n)?;
        // Of the states in the middle of a text, one in each checkpoint interval is copied, if a
        // place is free: a conversation that comes back continues from its end.
        let goes = if !x.recurrent_state {
            StateOffload::NotOffloaded
        } else if self.is_parting(at, n) || self.note(n).later_host_state == NONE {
            StateOffload::MakesRoom
        } else if self.is_intermediate_checkpoint(at, n, &x) {
            StateOffload::IfFree
        } else {
            StateOffload::NotOffloaded
        };
        Some((n, goes))
    }

    fn grows<L: MarkLocations>(&mut self, at: &L, n: u32) {
        self.end_stands_on(at, n);
        let Some(x) = at.mark_location(n) else {
            return;
        };
        if !may_go(&x) {
            return;
        }
        let b = self.note(x.before);
        if x.before != NONE && b.early && !b.cut {
            // The copy that begins here will reach that mark. One mark for each text is enough, so
            // that a copy takes a run of pages.
            self.card.leaves(x.before);
            self.set(x.before, Note { early: false, ..b });
        }
        let own = self.note(n);
        self.set(n, Note { early: true, ..own });
        self.windows.passed_by(n);
        if !self.card.is_in(EARLY, n) && !self.card.is_in(BEGUN, n) {
            self.card.put_last(EARLY, n);
        }
    }

    fn next_begun<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, at: &L, may: &F) -> (n: Option<
        u32,
    >) {
        let begun = self.first_of(at, BEGUN, false, may);
        if begun.is_some() {
            begun
        } else {
            self.first_of(at, EARLY, false, may)
        }
    }

    fn next_off<L: MarkLocations, F: Fn(u32) -> bool>(
        &mut self,
        at: &L,
        may: &F,
        copied: bool,
    ) -> (n: Option<u32>) {
        if copied {
            return self.first_of(at, RESTS, true, may);
        }
        let grew = self.first_of(at, GREW, true, may);
        if grew.is_some() {
            return grew;
        }
        let begun = self.first_of(at, BEGUN, true, may);
        if begun.is_some() {
            begun
        } else {
            self.first_of(at, EARLY, true, may)
        }
    }

    /// The mark that left the GPU longest ago. A mark that a request waits for goes to the end of
    /// the line instead, once. So does a page that is only in the host's memory while another mark
    /// comes after it, because that one would go with it: a text goes from its end, whichever marks
    /// were passed over before.
    fn next_gives<L: MarkLocations, F: Fn(u64) -> bool>(&mut self, at: &L, stays: &F) -> (n: Option<
        u32,
    >) {
        self.asks_kept(at, stays);
        // One round for the marks that are waited for, and one more for those that they left in
        // front.
        let mut most = self.host.count(HOST_LINE).saturating_add(self.host.count(HOST_LINE));
        while most > 0
            decreases most,
        {
            most -= 1;
            let n = self.host.first(HOST_LINE);
            let x = at.mark_location(n)?;
            let note = self.note(n);
            if note.asked {
                self.set(n, Note { asked: false, ..note });
            } else if x.on_device || note.child_count == 0 {
                return Some(n);
            }
            self.host.put_last(HOST_LINE, n);
        }
        let n = self.host.first(HOST_LINE);
        if n == NONE {
            None
        } else {
            Some(n)
        }
    }

    fn max_evictable_marks(&self) -> (n: usize) {
        self.host.count(HOST_LINE).saturating_add(self.host.count(KEPT))
    }

    fn next_eviction_is_awaited(&self) -> (b: bool) {
        self.note(self.host.first(HOST_LINE)).asked
    }

    fn gave<L: MarkLocations>(&mut self, _at: &L, n: u32, kept: bool) {
        if kept {
            self.host.put_last(KEPT, n);
        } else {
            self.host.leaves(n);
            self.windows.leaves(n);
            self.intermediate_checkpoints.leaves(n);
        }
    }

    /// Up to where another text on the GPU joins. The copy of a text that has rested ever since it
    /// was made is in no line, so it never gives way. Otherwise two resting texts would take each
    /// other's places in the host's memory for ever.
    fn gives_too<L: MarkLocations>(&self, _at: &L, n: u32) -> (b: bool) {
        self.note(n).child_count <= 1 && self.host.is_in(HOST_LINE, n)
    }

    /// A page is copied there once more when its text ends at it on the GPU, and not before.
    /// Otherwise, with the host's memory full, the same pages would be copied over and over.
    fn gave_all<L: MarkLocations>(&mut self, at: &L, n: u32) {
        if self.host.is_in(HOST_LINE, n) {
            self.host.leaves(n);
        }
        let Some(x) = at.mark_location(n) else {
            return;
        };
        if x.device_child_count == 0 {
            self.ends_at(at, n, false);
        }
        if self.note(n).later_host_state == NONE && !x.state_in_host_cache {
            self.clear_later_host_state(at, x.before);
        }
    }

    /// With a text's last state go all the pages before it that are only in the host's memory and
    /// have no state of their own, because no request could go on from them. This stops where
    /// another text goes on. A text without states goes page by page.
    fn first_dependent_page<L: MarkLocations>(&self, at: &L, n: u32) -> (first: u32) {
        let (mut t, mut most) = (n, at.marks());
        let Some(own) = at.mark_location(n) else {
            return n;
        };
        let mut x = own;
        if !x.state_in_host_cache {
            return n;
        }
        while most > 0
            decreases most,
        {
            most -= 1;
            let b = x.before;
            let Some(y) = at.mark_location(b) else {
                break;
            };
            if self.note(b).child_count > 1 || y.on_device || !y.in_host_cache
                || y.state_in_host_cache {
                break;
            }
            t = b;
            x = y;
        }
        t
    }

    /// The intermediate checkpoint that was copied there first. One that a request waits for is
    /// passed over once, so there is no answer if each of them is waited for.
    fn next_state_gives<L: MarkLocations>(&mut self, at: &L) -> (n: Option<u32>) {
        let mut most = self.intermediate_checkpoints.count(INTERMEDIATE_CHECKPOINTS);
        while most > 0
            decreases most,
        {
            most -= 1;
            let n = self.intermediate_checkpoints.first(INTERMEDIATE_CHECKPOINTS);
            self.intermediate_checkpoints.leaves(n);
            let x = at.mark_location(n)?;
            if !x.in_host_cache || !x.state_in_host_cache || !self.is_intermediate_checkpoint(
                at,
                n,
                &x,
            ) {
                // It has become a text's last state, or is gone.
                continue;
            }
            let own = self.note(n);
            if !own.skip_checkpoint_once {
                return Some(n);
            }
            self.set(n, Note { skip_checkpoint_once: false, ..own });
            self.intermediate_checkpoints.put_last(INTERMEDIATE_CHECKPOINTS, n);
        }
        None
    }
}

impl HostWindowOrder for LastStateOrder {
    fn should_offload_window_page<L: MarkLocations>(&self, _at: &L, n: u32, back: usize) -> (b:
        bool) {
        self.windows.goes(n, back)
    }

    fn window_lies<L: MarkLocations>(&mut self, _at: &L, n: u32) {
        self.windows.lies(n);
    }

    fn next_window_gives<L: MarkLocations, F: Fn(u32) -> bool>(&mut self, _at: &L, held: &F) -> (n:
        Option<u32>) {
        self.windows.gives(held)
    }

    fn window_passed<L: MarkLocations, F: Fn(u32) -> LaterReader>(
        &mut self,
        at: &L,
        n: u32,
        back: usize,
        begins: &F,
    ) {
        self.windows.passed(at, n, back, begins);
    }

    /// Of the pages that the request asks for, those that are only in the host's memory leave it
    /// after all others, the text's end before the pages that it follows. Otherwise the request
    /// would lose them while it waits for a request slot.
    fn asked<L: MarkLocations>(
        &mut self,
        at: &L,
        way: &[u32],
        pages: usize,
        back: usize,
        now: u64,
    ) {
        if !self.windows.asked(way, pages, back, now) || pages > way.len() {
            return;
        }
        let mut i = pages;
        while i > 0
            invariant
                i <= pages <= way@.len(),
            decreases i,
        {
            i -= 1;
            let n = way[i];
            if let Some(x) = at.mark_location(n) {
                if !x.on_device && x.in_host_cache {
                    self.host.put_last(HOST_LINE, n);
                }
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{Table, NONE, NOWHERE};
    use std::collections::VecDeque;

    /// Random moves of 12 numbers between the lines of a table, compared with plain lists.
    #[test]
    fn the_lines_are_plain_lists() {
        let (mut l, mut plain) = (Table::new(12), vec![VecDeque::<u32>::new(); NOWHERE]);
        let mut dice = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..20_000 {
            dice ^= dice << 13;
            dice ^= dice >> 7;
            dice ^= dice << 17;
            let (n, line, what) = (
                (dice >> 11) as u32 % 13,
                (dice >> 23) as usize % NOWHERE,
                (dice >> 37) % 3,
            );
            // Number 12 is not in the table.
            plain.iter_mut().for_each(|p| p.retain(|&x| x != n));
            match what {
                0 => l.leaves(n),
                1 => {
                    l.put_last(line, n);
                    (n < 12).then(|| plain[line].push_back(n));
                }
                _ => {
                    l.put_first(line, n);
                    (n < 12).then(|| plain[line].push_front(n));
                }
            }
            for (line, want) in plain.iter().enumerate() {
                let mut has = vec![];
                let mut n = l.first(line);
                while n != NONE && has.len() < 13 {
                    assert!(l.is_in(line, n));
                    has.push(n);
                    n = l.next(n);
                }
                assert_eq!(
                    (&has, l.count(line)),
                    (&want.iter().copied().collect::<Vec<_>>(), want.len())
                );
            }
        }
    }
}
