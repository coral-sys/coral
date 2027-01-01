//! **Stores whose pages leave a request once the window has passed them.** Some layers read only
//! the last `W` steps of a request. In such a store a request keeps the pages of those steps, and
//! its older pages go back to the pool while it runs.
//!
//! What a request holds there stays below a number that does not grow with its length
//! ([`Window::costs`]). A request slot is given only while the pool has that many pages for every
//! slot in use, so no request with a slot waits for ever for a page there. The engine checks every
//! request: a wrong number here costs a refusal, or a request that finds no page, never a wrong
//! token.
use coral_runtime_requests::StoreSchema;
use std::collections::BTreeMap;

/// How far back the steps of such stores read, and what the smallest of the stores has room for. A
/// request names one number of pages that have left ([`Window::pages_left_behind`]) for all of
/// these stores, so they count as one store with the longest window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// The most steps that a step reads, itself included.
    pub steps: u32,
    /// The cells of a page.
    pub cells: u32,
    /// The pages of the pool.
    pub pages: u32,
    /// The most pages that a request's page list holds.
    pub max_listed_pages: u32,
}

/// What a server runs over such stores, to size their pool ([`Window::sized`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowPoolSizing {
    /// The requests that have a slot at once.
    pub request_slots: u32,
    /// The most positions of one request.
    pub places: u32,
    /// The decode steps that a request may have in flight, beside prompt tokens: the batches
    /// in flight at once, times the steps that one adds to it.
    pub ahead: u32,
    /// The most batches in flight at once.
    pub batches: u32,
    /// The most steps of a batch, over all its requests.
    pub steps: u32,
    /// Further pages, for the ends of earlier texts that a later request may continue from
    /// ([`Window::back`]). No request slot counts on them, and they are given up when a slot lacks
    /// a page.
    pub kept: u32,
}

/// `a` over `b`, rounded up, as a number of pages; at most `u32::MAX`.
const fn pages(a: u64, b: u32) -> u32 {
    let n = a.div_ceil(if b == 0 { 1 } else { b as u64 });
    if n > u32::MAX as u64 {
        u32::MAX
    } else {
        n as u32
    }
}

const fn least(a: u32, b: u32) -> u32 {
    if a < b {
        a
    } else {
        b
    }
}

impl Window {
    /// The window of a session with these stores, for a scheduler whose pages have `page_positions`
    /// positions. `None`: every store keeps all positions. Refused, naming the store: one whose
    /// pages have another number of cells. The scheduler gives a request a page in every store at
    /// once and counts them as one, and one number of pages that have left applies to all.
    pub fn of(stores: &[StoreSchema], page_positions: u32) -> Result<Option<Window>, String> {
        let mut all: Option<Window> = None;
        for s in stores {
            if s.cells != page_positions {
                return Err(format!(
                    "store {} has pages of {} cells, and the turn's pages have {page_positions} positions",
                    s.store.0, s.cells
                ));
            }
            let Some(steps) = s.window else { continue };
            let one = Window {
                steps,
                cells: s.cells,
                pages: s.max_request_units,
                max_listed_pages: s.width,
            };
            all = Some(match all {
                None => one,
                Some(w) => Window {
                    steps: w.steps.max(one.steps),
                    cells: w.cells,
                    pages: w.pages.min(one.pages),
                    max_listed_pages: w.max_listed_pages.min(one.max_listed_pages),
                },
            });
        }
        Ok(all)
    }

    /// **The pool and the page-list width that such a store needs** so that every request slot can
    /// be in use: the pages of each slot, those for the prompt tokens of the batches
    /// ([`Window::apart`]), and `load.kept`, which no slot counts on. With fewer pages fewer
    /// requests get a slot.
    pub const fn sized(steps: u32, cells: u32, load: WindowPoolSizing) -> Window {
        let w = Window {
            steps,
            cells,
            pages: 0,
            max_listed_pages: 0,
        };
        let request_slots = w
            .costs(load.places, load.ahead)
            .saturating_mul(load.request_slots);
        let width = least(w.listed(load.steps), w.filled(load.places));
        Window {
            pages: request_slots
                .saturating_add(w.apart(load.steps, load.batches))
                .saturating_add(load.kept),
            max_listed_pages: width,
            ..w
        }
    }

    /// How many of its oldest pages a request with `pos` steps no longer needs: no later step reads
    /// a cell of them.
    pub fn pages_left_behind(&self, pos: u32) -> u32 {
        pos.saturating_sub(self.steps) / self.cells.max(1)
    }

    /// The oldest page that a request still reads if it continues after `end` whole pages. For a
    /// text to be continued there, the pages from this one to `end` must be kept. The prefix cache
    /// uses the same rule.
    pub fn back(&self, end: u32) -> u32 {
        end.saturating_sub(self.steps.div_ceil(self.cells.max(1)))
    }

    /// The pages that `pos` steps fill, including those that have left.
    pub const fn filled(&self, pos: u32) -> u32 {
        pages(pos as u64, self.cells)
    }

    /// **The pages that a request slot costs**: the most that a request of `places` positions holds
    /// with `ahead` decode steps in flight, without what the prompt tokens in flight take
    /// ([`Window::apart`]).
    ///
    /// The steps in flight and the window before them span `steps + ahead` cells, which lie on at
    /// most `(steps + ahead - 2) / cells + 2` pages, wherever they begin. `n` prompt tokens more
    /// add at most `n / cells`.
    pub const fn costs(&self, places: u32, ahead: u32) -> u32 {
        let span = self.steps as u64 + ahead as u64;
        least(
            pages(span.saturating_sub(2), self.cells).saturating_add(2),
            self.filled(places),
        )
    }

    /// **The pages set apart for prompt tokens**, with at most `batches` batches in flight of at
    /// most `steps` steps each. All requests of a batch share its steps, so each batch counts once.
    /// With one in flight the next takes its pages as they come free. With more, the one that is
    /// composed while they run counts too, or it would wait for pages that only the end of the
    /// oldest brings, and the devices for it.
    ///
    /// A page that left a request's window is free only once the batches that may read it are over.
    /// A request that lacks a page waits for them, so no number here lets two wait for each other.
    pub const fn apart(&self, steps: u32, batches: u32) -> u32 {
        let composed = if batches > 1 { 1 } else { 0 };
        pages(steps as u64, self.cells).saturating_mul(batches.saturating_add(composed))
    }

    /// The most pages in the list of a request with `steps` new steps.
    pub const fn listed(&self, steps: u32) -> u32 {
        pages(
            (self.steps as u64 + steps as u64).saturating_sub(1),
            self.cells,
        )
        .saturating_add(1)
    }
}

/// The page budget of the stores with a sliding window, for the check at start
/// ([`crate::check_limits`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WindowRequests {
    window: Window,
    /// The decode steps that a request may have in flight, beside prompt tokens.
    ahead: u32,
    /// The pages set apart for prompt tokens ([`Window::apart`]).
    apart: u32,
    /// Pages that did not come back to the pool.
    lost: u32,
    of: BTreeMap<u64, u32>,
}

impl WindowRequests {
    pub(crate) fn new(window: Window, ahead: u32, (steps, batches): (u32, u32)) -> Self {
        WindowRequests {
            window,
            ahead,
            apart: window.apart(steps, batches),
            lost: 0,
            of: BTreeMap::new(),
        }
    }

    fn costs(&self, places: u32) -> u32 {
        self.window.costs(places, self.ahead)
    }

    /// The pages that all request slots together may cost.
    fn whole(&self) -> u32 {
        self.window
            .pages
            .saturating_sub(self.apart)
            .saturating_sub(self.lost)
    }

    /// Whether a request of `places` positions could have a request slot if no other request had
    /// one.
    pub(crate) fn fits_alone(&self, places: u32) -> bool {
        self.costs(places) <= self.whole()
    }
}

#[cfg(test)]
#[path = "window_tests.rs"]
mod tests;
