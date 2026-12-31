//! **The prefix cache of a small model's session** ([`super`]), by the public calls of
//! `CheckedExecution`: a request goes on after pages that the cache has, and puts its own there.
//! One request a record. The test says when the cache is asked, as the server's scheduler would.
#![allow(dead_code, reason = "each test target uses part of the support")]
use super::{why, Client, Live};
use coral_runtime_execution::session::control::marks::states::LookBack;
use coral_runtime_session::execution_state::checked_execution::active_requests::ServedActiveRequests;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_session::execution_state::marks::PrefixMade;
use coral_runtime_session::execution_state::checked_execution::marks::ExecutionPrefixReuse;
use coral_runtime_plugin::plugin::StepRule;

/// A state goes for a later one within 256 pages, and one call looks through 768.
const BOUNDS: LookBack = LookBack {
    max_pages_back: 256,
    max_pages_per_call: 768,
    prompt_ends_offloaded: false,
};

/// A request that shares pages with others.
pub struct Sharer {
    pub client: Client,
    /// The rows that it found in the cache.
    pub found: u32,
}

impl<'a, L: SessionLibrary, R: StepRule<L::Ops>> Live<'a, L, R> {
    /// The request slots keep the pages of prompts for later requests from now on. Asked before the
    /// first request comes.
    pub fn with_a_cache(self) -> Self {
        self.with_states_each(0)
    }

    /// The same, and a text keeps a state on its way in each stretch of `tokens`; 0: its last one
    /// alone.
    pub fn with_states_each(mut self, tokens: u32) -> Self {
        assert_eq!(
            self.with_owner_and_slots(|o, s| o.enable_prefix_reuse(s, tokens, BOUNDS)),
            PrefixMade::There,
            "the session keeps prefixes"
        );
        self
    }

    /// `client`, which ran nothing yet, goes on after as many pages of its prompt as the cache has,
    /// but for its last token.
    pub fn after_the_cache(&mut self, mut client: Client) -> Result<Sharer, String> {
        let (root, request_slot) = (
            client.root,
            client.request_slot.ok_or("it has no request slot")?,
        );
        let looked = self
            .call(|o| o.lookup_prefix(root, 1))
            .ok_or("no answer to a look")?;
        let found = match self.with_owner_and_slots(|o, s| o.resume_from_prefix(s, request_slot)) {
            ExecutionPrefixReuse::Hit(n) => n,
            ExecutionPrefixReuse::NotReused => 0,
            ExecutionPrefixReuse::Stale => return Err("what was just found is old".into()),
        };
        if found != looked.token_count {
            return Err(format!(
                "it begins at {found}, and {} words were found",
                looked.token_count
            ));
        }
        (client.place, client.pages) = (found, found / self.cells);
        Ok(Sharer { client, found })
    }

    /// How many words the cache has of the prompt of `client`, which has a request slot and goes on
    /// after none of them.
    pub fn found(&mut self, client: &Client) -> u32 {
        self.call(|o| o.lookup_prefix(client.root, 1))
            .expect("an answer to a look")
            .token_count
    }

    /// Makes places for `n` states that are to stay. How many there are.
    pub fn places(&mut self, n: u32) -> u32 {
        self.with_owner_and_slots(|o, s| o.recurrent_state_places_for(s, n, 0, 0))
    }

    /// The same for `n` states on the way of their texts.
    pub fn places_on_the_way(&mut self, n: u32) -> u32 {
        self.with_owner_and_slots(|o, s| o.recurrent_state_places_for(s, 0, n, 0))
    }

    /// **One record of `s` alone**: its next `n` prompt tokens or its last token. The token that it
    /// brings.
    pub fn step(&mut self, s: &mut Sharer, n: u32) -> Result<Option<u32>, String> {
        Ok(self.record(std::slice::from_mut(&mut s.client), n)?[0])
    }

    /// Runs `s` to its end, its prompt by `n` tokens a record.
    pub fn run(&mut self, s: &mut Sharer, n: u32) -> Result<(), String> {
        while !s.client.over {
            self.step(s, n)?;
        }
        Ok(())
    }

    /// What `s` read and put in goes from the cache, as after an output of it that was a fault.
    /// Asked while it has a request slot.
    pub fn invalidate(&mut self, s: &Sharer) -> Result<(), String> {
        let request_slot = s.client.request_slot.ok_or("it has no request slot")?;
        self.with_owner_and_slots(|o, x| (o.invalidate_cached_prefix(x, request_slot), ()));
        Ok(())
    }

    /// **One record of `s` alone, and the state after it stays** for later requests: the place is
    /// made before it goes, and the state is held after its launch, before its tokens come, as the
    /// server's loop does. Then `s` goes on over a state of its own.
    pub fn step_and_hold(&mut self, s: &mut Sharer, n: u32) -> Result<Option<u32>, String> {
        self.stays = Some(s.client.request_slot.ok_or("it has no request slot")?);
        let token = self.step(s, n);
        self.stays = None;
        token
    }

    /// What the server's loop says of `s`: whether it may leave the state after its prompt's last
    /// whole page inside a record.
    pub fn leaves(&mut self, s: &Sharer, may: bool) {
        let request_slot = s.client.request_slot.expect("it has a request slot");
        self.with_owner_and_slots(|o, _| (o.set_leaves_recurrent_state(request_slot, may), ()));
    }

    /// How many rows were to leave such a state and found no unit.
    pub fn unplaced(&self) -> u64 {
        self.session().ways_unplaced()
    }

    /// **The next `n` prompt tokens of `next` go after the record that `first` makes one step in**,
    /// and while that one runs `first` loses what it began after: the state that this record reads
    /// goes from the cache, so its unit is free once the record is back. `next` was looked up
    /// before that.
    pub fn after_who_reads(
        &mut self,
        first: &mut Sharer,
        next: &mut Sharer,
        n: u32,
    ) -> Result<(), String> {
        let steps = self.row(&next.client, n).steps;
        self.grow(&mut next.client, steps)?;
        self.grow(&mut first.client, 1)?;
        let request_slot = |s: &Sharer| s.client.request_slot.ok_or("it has no request slot");
        let (reads, goes) = (request_slot(first)?, request_slot(next)?);
        let order = |s: &ServedActiveRequests<u64>| {
            s.look()
                .expect("the request slots")
                .request_slots_in_batch()
                .to_vec()
        };
        let takes = |s: &mut ServedActiveRequests<u64>, who: u16, steps: u32| {
            let at = order(s)
                .iter()
                .position(|x| *x == who)
                .expect("it has a row");
            s.swap_batched_requests(0, at);
            let mut takes = vec![0; order(s).len()];
            takes[0] = steps;
            takes
        };
        let (one, rows) = (self.plan(1, 1), takes(&mut self.request_slots, reads, 1));
        let _record = self
            .with_owner_and_slots(|o, s| o.submit_batch(s, one, &rows))
            .map_err(|_| "the first record")?;
        self.invalidate(first)?;
        let (plan, rows) = (
            self.plan(1, u64::from(steps)),
            takes(&mut self.request_slots, goes, steps),
        );
        why(self
            .with_owner_and_slots(|o, s| o.wait_and_maybe_submit(s, Some((plan, &rows)), false)))?;
        self.with_owner_and_slots(|o, s| (o.deliver_completed_tokens(s), ()));
        why(self.request_results_out())?;
        (first.client.place, next.client.place) =
            (first.client.place + 1, next.client.place + steps);
        Ok(())
    }

    /// Makes places for `n` last states and `way` on the way at once. How many there are.
    pub fn places_for_both(&mut self, n: u32, way: u32) -> u32 {
        self.with_owner_and_slots(|o, s| o.recurrent_state_places_for(s, n, way, 0))
    }

    /// The cache gets each full page whose tokens are judged. How many came in.
    pub fn offer(&mut self) -> usize {
        self.with_owner_and_slots(|o, s| o.cache_full_pages(s, 2))
    }

    /// The pages that `client` holds in store `store`.
    pub fn pages_of(&self, client: &Client, store: usize) -> usize {
        self.session()
            .request_pages(store, client.request_slot.expect("it has a request slot"))
            .len()
    }

    /// How many steps left the cache and wait for whoever stands on them.
    pub fn late(&self) -> usize {
        self.session().marks_late()
    }

    /// Lets every page of the cache go. Then each store has its `pages` again, or this says which
    /// has not.
    pub fn nothing_is_lost(&mut self) -> Result<(), String> {
        why(self.request_results_out())?;
        let _all = self.with_owner_and_slots(|o, s| o.evict_for_room(s, usize::MAX, usize::MAX));
        self.count();
        self.held
            .iter()
            .all(|h| h.0 == 0)
            .then_some(())
            .ok_or(format!("pages are out: {:?}", self.held))
    }
}
