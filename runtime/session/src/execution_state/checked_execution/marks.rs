//! **The prefix cache of a session that knows its requests by request slot.** A full page goes to
//! the cache with the step at its end, once its tokens are judged
//! ([`CheckedExecution::cache_full_pages`]). A request that arrives is looked up
//! ([`CheckedExecution::lookup_prefix`]) and resumes after the pages that the cache has of its
//! input ([`CheckedExecution::resume_from_prefix`]). In a session without a cache each of these
//! does nothing.
//!
//! The steps at the ends of pages stay with the request slots until the cache has them
//! (`ActiveRequestTable::keep_page_ends_for_cache`), and a request that goes on from such a step
//! does not release it.
use super::super::marks::{EvictedForRoom, SessionPrefixReuse, PrefixMade};
use super::super::request_slots::RequestSlotUpdate;
#[cfg(verus_keep_ghost)]
use super::go::steps_let_go;
#[cfg(verus_keep_ghost)]
use super::paged::{lemma_let_go_none, lemma_let_go_twice};
use super::go::PageEnd;
use super::active_requests::{place_of, ServedActiveRequests};
use super::*;
use coral_runtime_execution::session::control::marks::states::LookBack;
use coral_runtime_execution::session::control::prefix_cache::worth::StateEviction;

verus! {

/// What the cache has of a request's input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixFound {
    /// How many of its tokens the request need not run: whole pages, and never all of its tokens.
    pub token_count: u32,
    /// How many of its tokens the cache has pages of. This is more than `token_count` only in a
    /// model that keeps states, where a request can resume only after a kept state.
    pub found: u32,
    /// How many of its tokens the cache has pages of in all, its own answer among them. For a
    /// server's counters.
    pub reached: u32,
    /// After how many of its tokens it could resume if what is in the host cache were restored. 0:
    /// no further than with what is on the device.
    pub restorable_tokens: u32,
    /// How many of the `restorable_tokens` are on the device, on the path that goes that far. Never
    /// more than `restorable_tokens`. `found` may be of another path with equal tokens.
    pub device_tokens: u32,
}

/// A request to change only the engine's part, asked by the session's owner.
enum MarksAsk {
    /// Open the cache for that many request slots. The second number is the stretch of tokens in
    /// which a token sequence keeps one intermediate state. The third says how far a later state is
    /// looked for.
    Open(usize, usize, LookBack),
    /// Make that many pages free in the first store, and in each store with a window.
    Room(usize, usize),
    /// Release the states that serve nobody any more, or the oldest ones to make room.
    Tidy(StateEviction),
    /// Release the steps that left the cache, except those on which a request stands.
    Settle(Vec<StepName>),
    /// The request of this request slot had a fault.
    Invalidate(usize),
    /// Whether the request of this request slot leaves an intermediate state.
    Leaves(usize, bool),
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// Has the session do `ask`. Returns the answer to `Open`, and for `Room` how many pages went.
    fn marks_ask(self, ask: MarksAsk) -> (o: (Self, PrefixMade, EvictedForRoom))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let mut made = PrefixMade::There;
        let mut went = (0, (None, None));
        match ask {
            MarksAsk::Open(request_slots, each, bounds) => made = state.marks_open(
                request_slots,
                each,
                bounds,
            ),
            MarksAsk::Room(want, windowed_pages) => went = state.evict_prefix_pages(
                want,
                windowed_pages,
            ),
            MarksAsk::Tidy(which) => state.evict_unused_states(which),
            MarksAsk::Settle(on) => state.release_steps_evicted_from_cache(on.as_slice()),
            MarksAsk::Invalidate(q) => state.invalidate_cached_prefix(q),
            MarksAsk::Leaves(q, may) => state.set_leaves_intermediate_state(q, may),
        }
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), made, went)
    }

    /// Makes room for a request that takes a request slot: if no unit is free, the least recently
    /// used state goes, because the units of empty request slots hold states.
    pub(super) fn evict_state_for_new_request(self) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
    {
        self.marks_ask(MarksAsk::Tidy(StateEviction::ForRequestSlot)).0
    }

    /// The request of slot `q` had a fault: its pages are not found in the cache any more.
    pub(super) fn invalidate_request_slot_pages(self, q: usize) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
    {
        self.marks_ask(MarksAsk::Invalidate(q)).0
    }

    /// **Opens the session's prefix cache**, for `active_requests`, or says why there can be none.
    /// From then on the steps at the ends of full pages stay with the request slots for the cache.
    /// A server that was started to keep prefixes calls this before its first request, and does not
    /// start if it is refused. `each`: in a model with states a request keeps one intermediate
    /// state in each stretch of that many tokens; 0: only its last one. `bounds`: how far a later
    /// state is looked for, in pages. Both are advice.
    pub fn enable_prefix_reuse(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        each: u32,
        bounds: LookBack,
    ) -> (o: (Self, PrefixMade))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        let n = match active_requests.look() {
            Some(all) => all.request_slot_count(),
            None => 0,
        };
        let (owner, made, _went) = self.marks_ask(MarksAsk::Open(n, each as usize, bounds));
        if let PrefixMade::There = made {
            active_requests.keep_page_ends_for_cache();
        }
        (owner, made)
    }

    /// **What the cache has of the input of the request at `root`.** What is found counts as used
    /// at `now`; nothing else changes. `None`: this session keeps no prefixes, or has no such
    /// request.
    pub fn lookup_prefix(self, root: StepName, now: u64) -> (o: (Self, Option<PrefixFound>))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        proof {
            broadcast use coral_runtime_execution::session::control::pass_positions::group_names;

        }
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let n = state.lookup_prefix(root, now);
        let (restorable, on_device) = state.lookup_restorable_prefix(root, now);
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        let owner = CheckedExecution::again(state, gate, Ghost(before));
        let found = match n {
            Some((token_count, found, reached)) => if token_count <= u32::MAX as usize && found
                <= u32::MAX as usize && reached <= u32::MAX as usize {
                let (restorable, on_device) = if restorable <= u32::MAX as usize && on_device
                    <= restorable {
                    (restorable as u32, on_device as u32)
                } else {
                    (0, 0)
                };
                Some(
                    PrefixFound {
                        token_count: token_count as u32,
                        found: found as u32,
                        reached: reached as u32,
                        restorable_tokens: restorable,
                        device_tokens: on_device,
                    },
                )
            } else {
                None
            },
            None => None,
        };
        (owner, found)
    }

    /// The request at `root` is in slot `q` and resumes after the prefix that was found for it
    /// (`ExecutionState::resume_root_from_prefix`).
    fn resume_root_from_prefix(self, root: StepName, q: usize) -> (o: (Self, SessionPrefixReuse))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let b = state.resume_root_from_prefix(root, q);
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), b)
    }

    /// **The request in slot `request_slot`, which has run nothing yet, resumes after the prefix
    /// that was found of its input.**
    pub fn resume_from_prefix(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        request_slot: u16,
    ) -> (o: (Self, ExecutionPrefixReuse))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        let left = active_requests.take_left();
        let owner = self.release_request_slots(left.as_slice());
        let ghost b = owner.execution_state();
        // Asked before anything moves: a request that has run keeps its request slot, and what was
        // found is not used up for an empty one.
        let Some(root) = active_requests.unstarted_request_root(request_slot) else {
            return (owner, ExecutionPrefixReuse::NotReused);
        };
        let (owner, begins) = owner.resume_root_from_prefix(root, request_slot as usize);
        let ghost c = owner.execution_state();
        proof {
            lemma_let_go_twice(a, b, c);
        }
        match begins {
            SessionPrefixReuse::Hit(step, token_count) => {
                if token_count <= u32::MAX as usize && active_requests.resume_after_cached_prefix(
                    request_slot,
                    step,
                    token_count as u32,
                ) {
                    return (owner, ExecutionPrefixReuse::Hit(token_count as u32));
                }
                // The request slots have no such request there: its pages go back.

                let (owner, _over) = owner.update_request_slot(
                    request_slot as usize,
                    RequestSlotUpdate::Leave,
                );
                proof {
                    lemma_let_go_twice(a, c, owner.execution_state());
                }
                (owner, ExecutionPrefixReuse::NotReused)
            },
            SessionPrefixReuse::Stale => (owner, ExecutionPrefixReuse::Stale),
            SessionPrefixReuse::NotReused => (owner, ExecutionPrefixReuse::NotReused),
        }
    }

    /// **Places for the states of `n` rows that stop in the next record**: the kept states that
    /// were used the longest ago and that nobody is about to read go, until there are as many. How
    /// many there are: so many states can stay behind that record
    /// ([`CheckedExecution::keep_recurrent_state`]), for it takes none of these places. Asked while
    /// the record before it runs, or with nothing on its way. `way`: so many rows more leave a
    /// state on their way, for which no request's last state goes. `proposed`: so many places more
    /// for the steps of that record that may not count, for which none goes that the host's memory
    /// does not have.
    pub fn recurrent_state_places_for(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        n: u32,
        way: u32,
        proposed: u32,
    ) -> (o: (Self, u32))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        let left = active_requests.take_left();
        let owner = self.release_request_slots(left.as_slice());
        let ghost b = owner.execution_state();
        let (owner, _made, _went) = owner.marks_ask(
            MarksAsk::Tidy(StateEviction::ForStates(n as usize)),
        );
        proof {
            lemma_let_go_twice(a, b, owner.execution_state());
        }
        let before = n.saturating_add(way);
        let all = before.saturating_add(proposed);
        let ghost c = owner.execution_state();
        let owner = if way > 0 {
            owner.marks_ask(MarksAsk::Tidy(StateEviction::ForIntermediateStates(before as usize))).0
        } else {
            proof {
                use_type_invariant(&owner);
                lemma_let_go_none(c);
            }
            owner
        };
        proof {
            lemma_let_go_twice(a, c, owner.execution_state());
        }
        let ghost d = owner.execution_state();
        let owner = if proposed > 0 {
            owner.marks_ask(MarksAsk::Tidy(StateEviction::ForProposed(all as usize))).0
        } else {
            proof {
                use_type_invariant(&owner);
                lemma_let_go_none(d);
            }
            owner
        };
        proof {
            lemma_let_go_twice(a, d, owner.execution_state());
        }
        let there = owner.state.marks_places();
        (
            owner,
            if there < all as usize {
                there as u32
            } else {
                all
            },
        )
    }

    /// **The state that the request in slot `request_slot` stands on stays for others**, and its
    /// next record writes another one. Call it where the submitted tokens end with a page, after
    /// the launch of the record that runs them, which may still be in flight: later records read
    /// the state after it on the queue. Once its tokens are judged the call helps nobody, except
    /// with proposed tokens, because the page is then already in the cache without the state.
    /// `false`: there is no place for one more ([`CheckedExecution::recurrent_state_places_for`]
    /// said so before the launch), or the model keeps no states. Then nothing changed: no kept
    /// state is dropped to make room here.
    pub fn keep_recurrent_state(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        request_slot: u16,
    ) -> (o: (Self, bool))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        let left = active_requests.take_left();
        let owner = self.release_request_slots(left.as_slice());
        let ghost b = owner.execution_state();
        let (owner, ok) = owner.update_request_slot(request_slot as usize, RequestSlotUpdate::Hold);
        proof {
            lemma_let_go_twice(a, b, owner.execution_state());
        }
        (owner, ok)
    }

    /// Offers the page that waits first to the cache, with the step at its end
    /// (`ExecutionState::marks_offer`).
    fn marks_offer(self, step: Option<StepName>, now: u64) -> (o: (Self, bool))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
    {
        let ghost before = self.execution_state();
        let (mut state, gate) = self.apart();
        let kept = state.marks_offer(step, now);
        proof {
            state.lemma_clients_kept(&before);
            state.lemma_only_engine(&before);
            reveal(steps_let_go);
        }
        (CheckedExecution::again(state, gate, Ghost(before)), kept)
    }

    /// How many steps left the cache and are still held. Each is released by the next
    /// [`CheckedExecution::cache_full_pages`] at which no request stands on it.
    pub fn marks_late(&self) -> (n: usize) {
        self.state.marks_late()
    }

    /// The page that waits first: its request slot, and how many tokens its request has up to the
    /// end of the page.
    fn marks_first(&self) -> (f: Option<(usize, usize)>) {
        proof {
            use_type_invariant(self);
        }
        self.state.marks_first()
    }

    /// **Offers each full page whose tokens are judged to the cache**, once, with the step at its
    /// end, which waits in `waits`. Returns how many the cache took. A page whose step is not there
    /// does not wait any longer. But with `early`, before the tokens of a record are delivered,
    /// that page and those after it wait on, because the steps of batched requests with proposed
    /// tokens come only with the delivery. With states and proposed tokens together all pages wait
    /// on.
    pub(super) fn offer_waiting_pages(
        self,
        waits: &mut Option<Vec<PageEnd>>,
        now: u64,
        early: bool,
    ) -> (o: (Self, usize))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            *old(waits) is None ==> *final(waits) is None,
    {
        let ghost a = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_let_go_none(a);
        }
        // A state is held from the launch of the record that makes it, so a page can bring it at
        // this point, and a request that ends with these tokens leaves both. But with proposed
        // tokens the state is held only after the record's pass. A page that goes in earlier would
        // never bring it, and without a state no request can resume after the page.
        if early && self.state.handle.rule_ref().width_exec() > 1
            && self.state.marks_with_states() {
            return (self, 0);
        }
        let mut owner = self;
        let mut n: usize = 0;
        let mut turns: usize = 0;
        // Each turn takes one page out of the queue, so the bound is never reached.
        while turns < usize::MAX
            invariant
                n <= turns && steps_let_go(a, owner.execution_state()) && owner.gate()
                    == self.gate() && (*old(waits) is None ==> *waits is None),
            decreases usize::MAX - turns,
        {
            let ghost before = owner.execution_state();
            let Some((q, token_count)) = owner.marks_first() else {
                break;
            };
            let place = match waits {
                Some(l) => if q <= u16::MAX as usize && token_count <= u32::MAX as usize {
                    place_of(l.as_slice(), q as u16, token_count as u32)
                } else {
                    None
                },
                None => None,
            };
            let step = match (&*waits, place) {
                (Some(l), Some(i)) => if i < l.len() {
                    Some(l[i].step)
                } else {
                    None
                },
                _ => None,
            };
            if early && step.is_none() {
                break;
            }
            let (next, kept) = owner.marks_offer(step, now);
            owner = next;
            proof {
                lemma_let_go_twice(a, before, owner.execution_state());
            }
            if kept {
                n += 1;
                // The step belongs to the cache from here on. One that was not kept stays with the
                // request slot, which may go on from it.
                if let (Some(l), Some(i)) = (&mut *waits, place) {
                    if i < l.len() {
                        let _end = l.remove(i);
                    }
                }
            }
            turns += 1;
        }
        (owner, n)
    }

    /// **The cache gets each full page whose tokens are judged** (`offer_waiting_pages`), and the
    /// pages of requests that left are free again. Returns how many pages went in since the last
    /// call, also those that went in as a record came back. If it returns 0, a caller may assume
    /// that earlier lookups still hold.
    pub fn cache_full_pages(self, active_requests: &mut ServedActiveRequests<W>, now: u64) -> (o: (
        Self,
        usize,
    ))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        // A page that still waited when the last record came back kept all old pages from leaving
        // behind a window, also if its request has left since.
        let waited = self.marks_first().is_some();
        let left = active_requests.take_left();
        let owner = self.release_request_slots(left.as_slice());
        let ghost b = owner.execution_state();
        let mut waits = active_requests.take_unoffered_page_ends();
        let (owner, n) = owner.offer_waiting_pages(&mut waits, now, false);
        active_requests.put_unoffered_page_ends(waits);
        let n = active_requests.take_early().saturating_add(n);
        let ghost offered = owner.execution_state();
        proof {
            use_type_invariant(&owner);
            lemma_let_go_none(offered);
        }
        let owner = match active_requests.slots() {
            Some(slots) if waited => owner.release_window_pages(slots),
            _ => owner,
        };
        let ghost c = owner.execution_state();
        proof {
            lemma_let_go_twice(b, offered, c);
        }
        let (owner, _made, _went) = owner.marks_ask(MarksAsk::Tidy(StateEviction::Needless));
        let ghost d = owner.execution_state();
        proof {
            lemma_let_go_twice(a, b, c);
            lemma_let_go_twice(a, c, d);
        }
        if owner.marks_late() == 0 {
            return (owner, n);
        }
        let (owner, _made, _went) = owner.marks_ask(
            MarksAsk::Settle(active_requests.last_steps_not_owned_by_slots()),
        );
        proof {
            lemma_let_go_twice(a, d, owner.execution_state());
        }
        (owner, n)
    }

    /// **Evicts pages that nobody reads from the cache**, the least recently used first, until
    /// `want` pages of the first store are free, and `windowed_pages` of each store with a window,
    /// or are becoming free. Returns how many went, and how many of each kind there are then;
    /// `None`: there is no store of that kind, or no cache.
    pub fn evict_for_room(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        want: usize,
        windowed_pages: usize,
    ) -> (o: (Self, EvictedForRoom))
        ensures
            steps_let_go(self.execution_state(), o.0.execution_state()) && o.0.gate()
                == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        let ghost a = self.execution_state();
        let left = active_requests.take_left();
        let owner = self.release_request_slots(left.as_slice());
        let ghost b = owner.execution_state();
        let (owner, _made, went) = owner.marks_ask(MarksAsk::Room(want, windowed_pages));
        proof {
            lemma_let_go_twice(a, b, owner.execution_state());
        }
        (owner, went)
    }

    /// **The pages of the request in slot `request_slot` are not found in the cache any more**, nor
    /// what follows them, nor those that wait to go in: something that was written beside its
    /// tokens is broken. The request itself goes on.
    pub fn invalidate_cached_prefix(
        self,
        active_requests: &mut ServedActiveRequests<W>,
        request_slot: u16,
    ) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
            final(active_requests).there() == old(active_requests).there(),
    {
        active_requests.withdraw_slot_page_ends(request_slot);
        self.invalidate_request_slot_pages(request_slot as usize)
    }

    /// **Sets whether the request in slot `request_slot` leaves the state after its prompt's last
    /// whole page**, in the record that goes past it. Call it for every request when it takes its
    /// slot: without the call the engine leaves no such state.
    pub fn set_leaves_recurrent_state(self, request_slot: u16, may: bool) -> (o: Self)
        ensures
            steps_let_go(self.execution_state(), o.execution_state()) && o.gate() == self.gate(),
    {
        self.marks_ask(MarksAsk::Leaves(request_slot as usize, may)).0
    }

    /// How many tokens the inputs of the requests at `a` and `b` have in common at their start. 0:
    /// there is no such request, or no cache. It is advice for choosing which of them runs first.
    pub fn common_prefix_len(&self, a: StepName, b: StepName) -> (n: u32) {
        proof {
            use_type_invariant(self);
        }
        match self.state.marks_in_common(a, b) {
            Some(n) if n <= u32::MAX as usize => n as u32,
            _ => 0,
        }
    }

    /// The pages of request slot `request_slot` in store `store`, by their numbers there, including
    /// those that others read as well. Empty if the request slots have no pages.
    pub fn request_pages(&self, store: usize, request_slot: u16) -> (l: &[u32]) {
        proof {
            use_type_invariant(self);
        }
        self.state.request_pages(store, request_slot as usize)
    }
}

} // verus!
pub use answers::{ExecutionPrefixReuse};

/// The answers of the prefix cache calls.
mod answers {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// How a request began.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionPrefixReuse {
    /// This many of its first tokens are in, and it goes on after them.
    Hit(u32),
    /// Pages came or went since the prefix was found: look again.
    Stale,
    /// It runs its whole input. This is also the answer for a request slot without a request,
    /// or whose request has already run; then nothing changed.
    NotReused,
}

} // verus!
}
