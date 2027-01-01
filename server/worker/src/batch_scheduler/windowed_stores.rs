//! **Sliding-window stores in the batch scheduler.** Some layers read only the last steps of a
//! request. In their stores the session takes a page back once no later step reads it, and it is
//! free once every batch in flight that may read it is over. So a request holds no more pages there
//! than its window and one batch need, however long it gets ([`Window::costs`]). A request slot is
//! assigned only while the pool has that many for every request with a slot, so none of them waits
//! forever for a page there.
//!
//! A page there is taken for the next batch only, never beyond it. **A prompt takes the pages of
//! its whole piece or none**, and none without those of the other stores. It keeps them if the
//! batch is composed anew and its piece does not go. They are then counted
//! ([`BatchScheduler::free_windowed_pages`]), and the request can always run with them
//! ([`BatchScheduler::share`]). The steps of draft tokens are included in the count, and the
//! session takes back only pages behind steps that were judged, so a request with wrong draft
//! tokens still has its whole window.
use super::{One, BatchScheduler};
use crate::BatchExecutor;
use coral_server_scheduling_policy::Window;
use coral_runtime_requests::{InvocationIdWire, RequestSlot, StoreIdWire, StoreSchema};

/// The sliding-window stores, treated as one store with the longest window.
pub(super) struct WindowedStores {
    stores: Vec<StoreSchema>,
    /// Their numbers.
    all: Vec<StoreIdWire>,
    /// The store with the longest window, whose pages are reported.
    longest: StoreIdWire,
    window: Window,
    /// The steps that a request may have in flight beside prompt tokens.
    ahead: u32,
    /// The pages that all request slots together may cost.
    whole: u32,
}

impl WindowedStores {
    fn costs(&self, o: &One) -> u32 {
        self.window.costs(o.places, self.ahead)
    }

    /// The pages of the smallest of these stores.
    pub(super) fn pages(&self) -> u32 {
        self.window.pages
    }

    /// The pages set apart for the prompt tokens of the batches in flight.
    pub(super) fn apart(&self) -> u32 {
        self.window.pages - self.whole
    }

    pub(super) fn stores(&self) -> &[StoreSchema] {
        &self.stores
    }

    /// How many pages are free now, in the store with the fewest.
    fn spare<S: BatchExecutor>(&self, h: &S) -> usize {
        self.stores
            .iter()
            .filter_map(|s| h.free_page_count(s.store))
            .min()
            .unwrap_or(0)
    }

    /// How many more pages the page list of `request_slot` has room for, in the store where it has
    /// the least.
    fn places<S: BatchExecutor>(&self, h: &S, request_slot: RequestSlot) -> usize {
        let free = |s: &StoreSchema| {
            (s.width as usize).saturating_sub(h.request_pages(s.store, request_slot).len())
        };
        self.stores.iter().map(free).min().unwrap_or(0)
    }
}

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Separates the sliding-window stores from those that keep every page, which all other page
    /// rules are about. `Err`: this scheduler cannot serve the session, or it was told of other
    /// stores.
    pub(super) fn open_windowed_stores(&mut self) -> Result<(), String> {
        let window = Window::of(&self.stores, self.knobs.page)?;
        if window != self.knobs.window {
            return Err(format!(
                "this loop was told of {:?}, and the session has {window:?}",
                self.knobs.window
            ));
        }
        let Some(window) = window else { return Ok(()) };
        let (windowed_stores, full): (Vec<_>, Vec<_>) = std::mem::take(&mut self.stores)
            .into_iter()
            .partition(|s| s.window.is_some());
        if full.is_empty() {
            return Err(
                "every store is behind a window, and none says how long a request is".into(),
            );
        }
        let steps = self
            .plans
            .iter()
            .flatten()
            .map(|p| p.max_steps)
            .max()
            .unwrap_or(0);
        let apart = window.apart(
            u32::try_from(steps).unwrap_or(u32::MAX),
            self.knobs.batches(),
        );
        let longest = windowed_stores
            .iter()
            .max_by_key(|s| s.window)
            .map_or(StoreIdWire(0), |s| s.store);
        let whole = window.pages.saturating_sub(apart);
        self.stores = full;
        let all = windowed_stores.iter().map(|s| s.store).collect();
        self.windowed_stores = Some(WindowedStores {
            stores: windowed_stores,
            all,
            longest,
            window,
            ahead: self.knobs.ahead(),
            whole,
        });
        Ok(())
    }

    /// Whether the sliding-window stores have room for one more request slot, that of `o`.
    pub(super) fn windowed_stores_fit(&self, o: &One) -> bool {
        let costs = |windowed_stores: &WindowedStores| {
            self.free_windowed_pages(windowed_stores) >= u64::from(windowed_stores.costs(o))
        };
        self.windowed_stores.as_ref().is_none_or(costs)
    }

    /// The pages of the sliding-window store that no request slot may come to need, without those
    /// set apart for the prompt tokens of a batch.
    pub(super) fn free_windowed_pages(&self, windowed_stores: &WindowedStores) -> u64 {
        // A request that ended after a batch with a part of it was submitted holds its pages until
        // that batch is over. One whose restore copies are still in flight is counted in
        // `written_by_copies` instead, by the pages in its list.
        let late = || {
            self.departed
                .iter()
                .map(|l| &l.one)
                .filter(|o| !o.is_restoring())
        };
        let [_, written] = self.written_by_copies();
        let active: u64 = self
            .ones
            .iter()
            .flatten()
            .chain(late())
            .map(|o| u64::from(windowed_stores.costs(o)))
            .sum();
        // Pages for tokens that did not go yet are the ones set apart for a batch, but prompts may
        // hold more of them ([`Self::share`]). A request that ended holds all that is in its list,
        // also pages for tokens that will not go and pages before its window.
        let ahead = |o: &One| {
            if o.is_decoding() {
                0
            } else {
                o.windowed_pages.saturating_sub(self.pages_for(o.pos))
            }
        };
        let over = |o: &One| {
            o.windowed_pages
                .saturating_sub(o.windowed_pages_released)
                .saturating_sub(windowed_stores.costs(o))
        };
        let ahead: u32 = self
            .ones
            .iter()
            .flatten()
            .map(ahead)
            .chain(late().map(over))
            .sum();
        u64::from(windowed_stores.whole)
            .saturating_sub(active)
            .saturating_sub(written.into())
            .saturating_sub(ahead.saturating_sub(windowed_stores.apart()).into())
    }

    /// Takes pages of the sliding-window stores for `o` in `request_slot`, until its first `need`
    /// pages are there or have left again: **all that it lacks, or none**, since a part of them
    /// would not let it run and would be kept from others. Returns whether it has them, and how
    /// many pages of the pool it still wants.
    pub(super) fn allocate_windowed_pages(
        h: &mut S,
        request_slots: Option<&mut S::ActiveRequests>,
        request_slot: RequestSlot,
        o: &mut One,
        windowed_stores: Option<&WindowedStores>,
        need: u32,
        late: &mut bool,
    ) -> (bool, u32) {
        let (Some(windowed_stores), Some(s)) = (windowed_stores, request_slots) else {
            return (true, 0);
        };
        let more = need.saturating_sub(o.windowed_pages);
        if more == 0 {
            return (true, 0);
        }
        // A page list in the block table has room for the window and the steps of one batch. While
        // the last batch is not judged, the list still has pages from before that batch's window,
        // and may be full until they leave. The session would hand out pages all the same, and then
        // refuse the batch.
        if windowed_stores.places(h, request_slot) < more as usize {
            return (false, 0);
        }
        if h.try_allocate_pages(s, request_slot, &windowed_stores.all, (more, more))
            .is_none()
        {
            return (false, more);
        }
        (o.windowed_pages, *late) = (need, true);
        (true, 0)
    }

    /// Takes the pages of these stores that the draft pass after the next batch writes to, up to
    /// position `far` of `o`, if they are free. Without them the pass is asked for no draft tokens
    /// of this request ([`One::pages_in_every_store`]).
    ///
    /// **They are not in what a request costs ([`Window::costs`]), and still nobody waits for
    /// ever.** Each is a page that its own request needs for one of its next steps, so whoever
    /// holds one can run. The caller takes none while a request waits for a page of these stores.
    pub(super) fn allocate_windowed_pages_for_pass(
        h: &mut S,
        request_slots: Option<&mut S::ActiveRequests>,
        request_slot: RequestSlot,
        o: &mut One,
        windowed_stores: Option<&WindowedStores>,
        (far, page): (u32, u32),
        late: &mut bool,
    ) {
        let need = far.div_ceil(page).min(o.has);
        Self::allocate_windowed_pages(
            h,
            request_slots,
            request_slot,
            o,
            windowed_stores,
            need,
            late,
        );
    }

    /// How many pages of the pool `o` lacks for its first `need` pages in the sliding-window
    /// stores. 0 if enough are free.
    pub(super) fn missing_windowed_pages(
        h: &S,
        o: &One,
        windowed_stores: Option<&WindowedStores>,
        need: u32,
    ) -> u32 {
        let more = need.saturating_sub(o.windowed_pages);
        if windowed_stores.is_some_and(|windowed_stores| windowed_stores.spare(h) < more as usize) {
            more
        } else {
            0
        }
    }

    /// How far the prompt of `o` in `request_slot` can go in with the pages that it has and those
    /// that are free now, in every store. It never ends inside a group of tokens that have to go
    /// together. `full`: the stores that keep every page.
    pub(super) fn reach(
        h: &S,
        request_slot: RequestSlot,
        o: &One,
        full: &[StoreSchema],
        windowed_stores: &WindowedStores,
        page: u32,
    ) -> u32 {
        let pages =
            |has: u32, free: usize| has.saturating_add(u32::try_from(free).unwrap_or(u32::MAX));
        let whole = full
            .iter()
            .filter_map(|s| h.free_page_count(s.store))
            .min()
            .unwrap_or(usize::MAX);
        let least = pages(o.has, whole).min(pages(
            o.windowed_pages,
            windowed_stores
                .spare(h)
                .min(windowed_stores.places(h, request_slot)),
        ));
        let upto = least.saturating_mul(page).min(o.prompt);
        let cut = o
            .groups
            .iter()
            .find(|(first, behind)| *first < upto && upto < *behind);
        cut.map_or(upto, |(first, _)| *first)
    }

    /// How many pages the request slot has in its list in the sliding-window store.
    pub(super) fn listed_windowed_pages(&self, h: &S, request_slot: RequestSlot) -> u32 {
        let of = |windowed_stores: &WindowedStores| {
            u32::try_from(h.request_pages(windowed_stores.longest, request_slot).len())
                .unwrap_or(u32::MAX)
        };
        self.windowed_stores.as_ref().map_or(0, of)
    }

    /// Writes into the record log, if there is one, which pages the requests of batch `invocation`,
    /// which was just submitted, have in each sliding-window store.
    pub(super) fn log_window_pages(&self, h: &S, invocation: InvocationIdWire) {
        let (Some(log), Some(all)) = (self.events.record_log(), &self.windowed_stores) else {
            return;
        };
        for s in &all.stores {
            let pages = |(request_slot, _): (&RequestSlot, &u32)| {
                let o = self.ones[request_slot.index()].as_ref()?;
                Some((o.req.number, h.request_pages(s.store, *request_slot)))
            };
            let batched = self.order.iter().zip(&self.takes);
            let batched = batched.filter(|(_, take)| **take > 0);
            let store = (all.stores.len() > 1).then_some(s.store);
            log.window_pages(invocation, store, batched.filter_map(pages));
        }
    }

    /// After a launch: reports the free pages.
    pub(super) fn count_room(&self, h: &S) {
        let empty = self
            .stores
            .first()
            .and_then(|s| h.free_page_count(s.store))
            .unwrap_or(0);
        let behind = self
            .windowed_stores
            .as_ref()
            .map_or(0, |w| self.free_windowed_pages(w));
        self.events.room([empty as u64, self.free().into(), behind]);
    }

    /// After a launch: counts how many pages of these stores are taken, and how many left requests
    /// that go on.
    pub(super) fn count_windowed_pages(&mut self, h: &S) {
        let Some(windowed_stores) = &self.windowed_stores else {
            return;
        };
        let store = windowed_stores.longest;
        let taken = windowed_stores.window.pages.saturating_sub(
            h.free_page_count(store)
                .map_or(0, |n| u32::try_from(n).unwrap_or(0)),
        );
        let mut left = 0;
        for request_slot in &self.slots_oldest_first {
            let Some(o) = &mut self.ones[request_slot.index()] else {
                continue;
            };
            let has =
                u32::try_from(h.request_pages(store, *request_slot).len()).unwrap_or(u32::MAX);
            let gone = o
                .windowed_pages
                .saturating_sub(has)
                .max(o.windowed_pages_released);
            left += gone - o.windowed_pages_released;
            o.windowed_pages_released = gone;
        }
        self.events.behind(taken, left);
    }
}
