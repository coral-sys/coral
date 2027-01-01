//! **What the loop asks of the request slots of a server** ([`ServedActiveRequests`]): each call
//! passes on to them, or says that a panic left none.
use super::*;

verus! {

impl<W> ServedActiveRequests<W> {
    /// Lends the request slots.
    pub fn look(&self) -> (s: Option<&ActiveRequestTable<W>>)
        ensures
            s is Some == self.there(),
            s matches Some(s) ==> *s == self.ghost_slot_table(),
    {
        match &self.of {
            Some(s) => Some(&**s),
            None => None,
        }
    }

    /// How many records in flight can still be waited for (`ActiveRequestTable::unread_records`). 0
    /// also if the request slots are gone.
    pub fn unread_record_count(&self) -> (n: usize)
        ensures
            self.there() ==> n == self.ghost_slot_table().unread_records(),
            !self.there() ==> n == 0,
    {
        proof {
            use_type_invariant(self);
        }
        match &self.of {
            Some(all) => all.unread_record_count(),
            None => 0,
        }
    }

    /// How often a request lost the text of its steps since the start (`ActiveRequest::text_lost`):
    /// it went on, and no later page of it went to the cache. 0 is what to expect.
    pub fn texts_lost(&self) -> (n: u64) {
        match &self.of {
            Some(all) => all.texts_lost,
            None => 0,
        }
    }

    /// The tokens of the request in slot `s` that are on its list
    /// (`ActiveRequestTable::token_ids_of`). `None` also if the request slots are gone.
    pub fn token_ids_of(&self, s: u16) -> (w: Option<&[u32]>) {
        proof {
            use_type_invariant(self);
        }
        match &self.of {
            Some(all) => all.token_ids_of(s),
            None => None,
        }
    }

    /// Admits a request (`ActiveRequestTable::admit`).
    pub fn admit(
        &mut self,
        r: ActiveRequest,
        prompt: &mut Vec<u32>,
        most: u32,
        cached_pages: u32,
    ) -> (s: Option<u16>)
        ensures
            final(self).there() == old(self).there(),
            s matches Some(s) ==> final(self).ghost_slot_table().left(s as int) == most
                && final(self).ghost_slot_table().prompt(s as int) == old(prompt)@.len(),
    {
        let mut all = self.out()?;
        let s = all.admit(r, prompt, most, cached_pages);
        self.put(all);
        s
    }

    /// Sets the proposed tokens of request slot `s` for its next record
    /// (`ActiveRequestTable::set_proposed_tokens`).
    pub fn set_proposed_tokens(&mut self, s: u16, token_ids: &[u32]) {
        if let Some(mut all) = self.out() {
            all.set_proposed_tokens(s, token_ids);
            self.put(all);
        }
    }

    /// Notes that the client of request slot `s` can take `n` more tokens
    /// (`ActiveRequestTable::set_client_token_room`).
    pub fn has_room(&mut self, s: u16, n: u32) {
        if let Some(mut all) = self.out() {
            all.set_client_token_room(s, n);
            self.put(all);
        }
    }

    /// From here on the steps at the ends of full pages stay here for the cache
    /// (`ActiveRequestTable::keep_page_ends_for_cache`).
    pub(in crate::execution_state::checked_execution) fn keep_page_ends_for_cache(&mut self)
        ensures
            final(self).there() == old(self).there(),
    {
        if let Some(mut all) = self.out() {
            all.keep_page_ends_for_cache();
            self.put(all);
        }
    }

    /// The request in slot `s` goes on after pages of the cache
    /// (`ActiveRequestTable::resume_after_cached_prefix`).
    pub(in crate::execution_state::checked_execution) fn resume_after_cached_prefix(
        &mut self,
        s: u16,
        step: StepName,
        token_count: u32,
    ) -> (ok: bool)
        ensures
            final(self).there() == old(self).there(),
    {
        let Some(mut all) = self.out() else {
            return false;
        };
        let ok = all.resume_after_cached_prefix(s, step, token_count);
        self.put(all);
        ok
    }

    /// Withdraws the pages of request slot `s` that wait for the cache
    /// (`ActiveRequestTable::withdraw_slot_page_ends`).
    pub(in crate::execution_state::checked_execution) fn withdraw_slot_page_ends(&mut self, s: u16)
        ensures
            final(self).there() == old(self).there(),
    {
        if let Some(mut all) = self.out() {
            all.withdraw_slot_page_ends(s);
            self.put(all);
        }
    }

    /// Takes out the steps at the ends of full pages; `put_unoffered_page_ends` puts them back.
    pub(in crate::execution_state::checked_execution) fn take_unoffered_page_ends(&mut self) -> (l:
        Option<Vec<PageEnd>>)
        ensures
            final(self).there() == old(self).there(),
    {
        let mut l: Option<Vec<PageEnd>> = None;
        if let Some(mut all) = self.out() {
            core::mem::swap(&mut l, &mut all.waits);
            self.put(all);
        }
        l
    }

    /// Puts back the steps that `take_unoffered_page_ends` took out.
    pub(in crate::execution_state::checked_execution) fn put_unoffered_page_ends(
        &mut self,
        l: Option<Vec<PageEnd>>,
    )
        ensures
            final(self).there() == old(self).there(),
    {
        if let Some(mut all) = self.out() {
            // With a rule whose rounds follow the prompt's last step none was out.
            if !all.shape.form.apart {
                all.waits = l;
            }
            self.put(all);
        }
    }

    /// How many pages went into the cache as records came back, since the last call.
    pub(in crate::execution_state::checked_execution) fn take_early(&mut self) -> (n: usize)
        ensures
            final(self).there() == old(self).there(),
    {
        let mut n: usize = 0;
        if let Some(mut all) = self.out() {
            core::mem::swap(&mut n, &mut all.early);
            self.put(all);
        }
        n
    }

    /// The request slots of all requests that run, in batch order.
    pub(in crate::execution_state::checked_execution) fn slots(&self) -> (l: Option<&[u16]>) {
        match &self.of {
            Some(s) => Some(s.request_slot_table.request_slots_in_order()),
            None => None,
        }
    }

    /// The steps on which requests stand and that the cache may have
    /// (`ActiveRequestTable::last_steps_not_owned_by_slots`).
    pub(in crate::execution_state::checked_execution) fn last_steps_not_owned_by_slots(
        &self,
    ) -> (on: Vec<StepName>) {
        proof {
            use_type_invariant(self);
        }
        match &self.of {
            Some(s) => s.last_steps_not_owned_by_slots(),
            None => Vec::new(),
        }
    }

    /// The root of the request in request slot `s`, if it has run nothing yet. `None`: the slot has
    /// no request, or a record of its request was already submitted.
    pub(in crate::execution_state::checked_execution) fn unstarted_request_root(
        &self,
        s: u16,
    ) -> (r: Option<StepName>) {
        proof {
            use_type_invariant(self);
        }
        match &self.of {
            Some(all) => all.unstarted_request_root(s),
            None => None,
        }
    }

    /// `slots_unchanged_since` is transitive over two calls.
    pub(in crate::execution_state::checked_execution) proof fn lemma_slots_unchanged_since(
        &self,
        mid: &Self,
        was: &Self,
    )
        requires
            self.slots_unchanged_since(mid) && mid.slots_unchanged_since(was),
        ensures
            self.slots_unchanged_since(was),
    {
    }

    /// The request slots that were left since the last call.
    pub(in crate::execution_state::checked_execution) fn take_left(&mut self) -> (l: Vec<u16>)
        ensures
            final(self).slots_unchanged_since(old(self)) && final(self).there() == old(
                self,
            ).there(),
    {
        let mut l: Vec<u16> = Vec::new();
        if let Some(mut all) = self.out() {
            core::mem::swap(&mut l, &mut all.left);
            self.put(all);
        }
        l
    }

    /// The request slots that a copy holds and whose requests are over. Each is reported once.
    pub(in crate::execution_state::checked_execution) fn take_abandoned_held_slots(&mut self) -> (l:
        Vec<u16>)
        ensures
            final(self).slots_unchanged_since(old(self)) && final(self).there() == old(
                self,
            ).there(),
    {
        let mut l: Vec<u16> = Vec::new();
        if let Some(mut all) = self.out() {
            core::mem::swap(&mut l, &mut all.given_up);
            self.put(all);
        }
        l
    }

    /// `ActiveRequestTable::hold_slot_for_copy`.
    pub(in crate::execution_state::checked_execution) fn held_by_a_copy(&mut self, s: u16)
        ensures
            final(self).there() == old(self).there(),
    {
        if let Some(mut all) = self.out() {
            all.hold_slot_for_copy(s);
            self.put(all);
        }
    }

    /// `ActiveRequestTable::copy_over`.
    pub(in crate::execution_state::checked_execution) fn copy_over(&mut self, s: u16)
        ensures
            final(self).there() == old(self).there(),
    {
        if let Some(mut all) = self.out() {
            all.copy_over(s);
            self.put(all);
        }
    }

    /// Batch indices `a` and `b` change places (`ActiveRequestTable::swap_batched_requests`).
    pub fn swap_batched_requests(&mut self, a: usize, b: usize) {
        if let Some(mut all) = self.out() {
            all.swap_batched_requests(a, b);
            self.put(all);
        }
    }

    /// The request of slot `s` is over (`ActiveRequestTable::remove_from_batch`). Its pages are
    /// given back by `CheckedExecution::remove_request` alone.
    pub(in crate::execution_state::checked_execution) fn leaves(&mut self, s: u16) -> (there: bool)
        ensures
            final(self).there() == old(self).there(),
    {
        let Some(mut all) = self.out() else {
            return false;
        };
        let there = all.remove_from_batch(s);
        self.put(all);
        there
    }

    /// **A session that refuses a record since it had stopped keeps the reason**
    /// (`submit_batch_ensures`).
    pub proof fn lemma_stopped_before<
        'a,
        P: PageReusePolicy,
        L: SessionLibrary,
        R: StepRule<L::Ops>,
        F: CheckpointFormat,
        B: Backend,
        K: HostKernel<B>,
    >(
        &self,
        a: ExecutionState<'a, P, L, R, F, B, K, W>,
        b: ExecutionState<'a, P, L, R, F, B, K, W>,
        plan: u32,
        takes: Seq<u32>,
        r: Result<InvocationId, BatchRefusal>,
    )
        requires
            submit_batch_ensures(a, b, *self, plan, takes, r),
            r == Err::<InvocationId, _>(
                BatchRefusal::Row(SubmitRefusal::Engine(CallErr::Refused(CallRefusal::Faulted))),
            ),
        ensures
            b.stopped_for() is Some,
    {
        reveal(submit_batch_ensures);
        reveal(ExecutionState::submit_plan_right);
    }
}

} // verus!
