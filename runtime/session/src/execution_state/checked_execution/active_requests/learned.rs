//! **A step learns the token that it took on the device**, once the host has read it
//! ([`CheckedExecution::learn_read_tokens`]). With a second record under way a step takes its token
//! from the step before it on the device, and the host does not know it yet. The request slot keeps
//! the step before until then (`ActiveRequest::unread`), for a step's text is that step's and one
//! token more.
//!
//! **The tokens are learned as they are delivered, not as they are read.** So a record that was
//! looked up before the read goes out in a session whose steps are the same. Nothing in between
//! needs the token: the launch takes the next one on the device, and a step that the host feeds
//! needs an output of a later record.
//!
//! **No page has to wait for it.** A page is offered to the cache once the record that filled it is
//! back. The token that its last step took came with the record before that one, and was learned
//! then.
//!
//! **A request that left before the delivery learns nothing.** Its request slot is not live, and
//! the steps that waited were let go with it (`owed_by`). One whose client only hung up is still in
//! its slot, and learns.
//!
//! Where no step takes its token on the device the list is empty, and nothing here runs.
#[cfg(verus_keep_ghost)]
use super::counts::own_steps;
use super::counts::release_kept_steps;
#[cfg(verus_keep_ghost)]
use super::super::go::names_once;
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::grown::lemma_grew_trans;

verus! {

/// `now[i + 1]` is the session after the token of batched request `i` was learned: `now[i]` itself,
/// if no step waited for it or the output was no token, and else that session with the token of
/// its one output learned by a step.
spec fn learned_in_turn<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(now: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>, js: Seq<BatchedRequestResult<W>>) -> bool {
    &&& now.len() == js.len() + 1
    &&& forall|i: int| 0 <= i < js.len() ==> learned_at(now, js, i)
}

/// What `learned_in_turn` says of batched request `i`.
spec fn learned_at<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    now: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>,
    js: Seq<BatchedRequestResult<W>>,
    i: int,
) -> bool {
    now[i + 1] == now[i] || js[i].ids@.len() == 1 && now[i + 1].learned_from(now[i], js[i].ids@[0])
}

/// **Session `b` is session `a`, with the tokens learned that the batched requests `js` gave**, and
/// no other token.
///
/// It does not say that a token went to the right step, only that one step learned that very
/// output. Whose step it is stands in the session's invariant, which has of every learned step that
/// its token is the one that it took in (`learned_was_read`). So nobody may rest on this word alone
/// for that.
#[verifier::opaque]
pub closed spec fn tokens_learned<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    js: Seq<BatchedRequestResult<W>>,
) -> bool {
    exists|now: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
        learned_in_turn(now, js) && now[0] == a && now.last() == b
}

/// The clients have had the same, and the same requests are served, after the first `n` tokens.
proof fn lemma_learned_keeps_clients<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(now: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>, js: Seq<BatchedRequestResult<W>>, n: int)
    requires
        learned_in_turn(now, js) && 0 <= n <= js.len(),
    ensures
        now[n].same_clients(&now[0]),
    decreases n,
{
    if n > 0 {
        lemma_learned_keeps_clients(now, js, n - 1);
        assert(learned_at(now, js, n - 1));
        if now[n] != now[n - 1] {
            now[n].lemma_learned_from(now[n - 1], js[n - 1].ids@[0]);
            now[n].lemma_only_read(now[n - 1]);
        }
    }
}

/// Learning gives no client anything, and admits and ends no request.
pub(super) proof fn lemma_tokens_learned<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    a: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: ExecutionState<'a, P, L, R, F, B, K, W>,
    js: Seq<BatchedRequestResult<W>>,
)
    requires
        tokens_learned(a, b, js),
    ensures
        b.same_clients(&a),
{
    reveal(tokens_learned);
    let now = choose|now: Seq<ExecutionState<'a, P, L, R, F, B, K, W>>| #[trigger]
        learned_in_turn(now, js) && now[0] == a && now.last() == b;
    lemma_learned_keeps_clients(now, js, js.len() as int);
}

impl<W> ActiveRequestTable<W> {
    /// The table is `was`, but for the steps that request slot `s` keeps, for what is to be let go
    /// or waits for the cache, and for the count of the texts that were lost.
    spec fn but_kept_steps(&self, was: Self, s: int) -> bool {
        &&& *self == (ActiveRequestTable {
            active_requests: self.active_requests,
            owed: self.owed,
            waits: self.waits,
            texts_lost: self.texts_lost,
            ..was
        })
        &&& self.active_requests@.len() == was.active_requests@.len()
        &&& forall|x: int|
            0 <= x < was.active_requests@.len() && x != s ==> #[trigger] self.active_requests@[x]
                == was.active_requests@[x]
    }

    /// The invariant asks nothing of a slot's kept steps where outputs are tokens, and where they
    /// are not no step is kept (`names_once`).
    proof fn lemma_but_kept_steps(&self, was: Self, s: int)
        requires
            was.inv() && 0 <= s < was.active_requests@.len()
                && was.active_requests@[s].unread@.len() > 0,
            self.but_kept_steps(was, s),
        ensures
            self.inv(),
    {
        if was.shape.form.apart {
            assert(names_once(was.active_requests@[s], was.request_slot_table.row(s)));
        }
    }

    /// Request slot `s` of batched request `i` of those that came back has a request, and a step of
    /// it waits for its token.
    spec fn has_unread(&self, i: int, s: int) -> bool {
        self.returned_requests()[i].request_slot == s && s < self.active_requests@.len()
            && self.active_requests@[s].unread@.len() > 0 && self.request_slot_table.row(s).live
    }

    /// The list of request slot `s` is longer than the steps under way can make it: each of them
    /// adds one, and the step before them is on it too. Some output never came back then, and the
    /// list would grow for as long as the request is served.
    fn waits_too_long(&self, s: u16) -> (b: bool)
        ensures
            b == (s < self.active_requests@.len() && self.active_requests@[s as int].unread@.len()
                > self.flights.records_in_flight() + 1),
    {
        if s as usize >= self.active_requests.len() {
            return false;
        }
        let waiting = self.active_requests[s as usize].unread.len();
        waiting > 0 && waiting - 1 > self.flights.count()
    }

    /// The two steps that batched request `i` of those that came back brings together: the one that
    /// took its token on the device, and the step before it, whose text is known. `None`: no step
    /// of its request waits for that token.
    ///
    /// The one after the first that waits is the next on the list. If the list has no other, it is
    /// the request's last step, also after a launch since the read: a step that took its token on
    /// the device put the one before it on the list, and one that the host fed went only where
    /// nothing waited.
    fn waits_for_token(&self, i: usize) -> (x: Option<(StepName, StepName)>)
        requires
            self.inv() && i < self.returned_requests().len(),
        ensures
            x is Some ==> self.has_unread(
                i as int,
                self.returned_requests()[i as int].request_slot as int,
            ),
    {
        let j = &self.back[i];
        let s = j.request_slot;
        if s as usize >= self.active_requests.len() {
            return None;
        }
        let x = &self.active_requests[s as usize];
        // A request that is over has let its steps go.
        if x.unread.is_empty() || !self.request_slot_table.request_slot_entry(s).live {
            return None;
        }
        let after = if x.unread.len() > 1 {
            x.unread[1].step
        } else {
            x.step
        };
        Some((after, x.unread[0].step))
    }

    /// The step after the first that waits in request slot `s` knows its token now: the first is
    /// let go.
    fn has_learned(&mut self, s: u16)
        requires
            old(self).inv() && s < old(self).active_requests@.len(),
            old(self).active_requests@[s as int].unread@.len() > 0,
        ensures
            final(self).inv() && final(self).but_kept_steps(*old(self), s as int),
            final(self).active_requests@[s as int].unread@ == old(
                self,
            ).active_requests@[s as int].unread@.skip(1),
            final(self).owed@ == old(self).owed@ + own_steps(
                old(self).active_requests@[s as int].unread@.take(1),
            ),
    {
        let ghost was = *self;
        let first = self.active_requests[s as usize].unread.remove(0);
        if first.own {
            self.owed.push(first.step);
        }
        proof {
            let l = was.active_requests@[s as int].unread@;
            assert(l.remove(0) =~= l.skip(1));
            assert(l.take(1).drop_last() =~= Seq::empty() && l.take(1).last() == l[0]);
            reveal_with_fuel(own_steps, 2);
            assert(self.owed@ =~= was.owed@ + own_steps(l.take(1)));
            self.lemma_but_kept_steps(was, s as int);
        }
    }

    /// The request of slot `s` has a step that will never know its token. It goes on, and no page
    /// of it goes to the cache any more.
    fn loses_text(&mut self, s: u16)
        requires
            old(self).inv() && s < old(self).active_requests@.len(),
            old(self).active_requests@[s as int].unread@.len() > 0,
        ensures
            final(self).inv() && final(self).but_kept_steps(*old(self), s as int),
            final(self).active_requests@[s as int].unread@.len() == 0,
            final(self).active_requests@[s as int].text_lost,
    {
        let ghost was = *self;
        withdraw_page_ends(
            &mut self.waits,
            s,
            &mut self.active_requests[s as usize],
            &mut self.owed,
        );
        let x = &mut self.active_requests[s as usize];
        release_kept_steps(x.unread.as_slice(), &mut self.owed);
        x.unread.clear();
        x.text_lost = true;
        self.texts_lost = self.texts_lost.saturating_add(1);
        proof {
            self.lemma_but_kept_steps(was, s as int);
        }
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W: Send + Sync,
> CheckedExecution<'a, P, L, R, F, B, K, W> {
    /// **Each token of the record that came back is learned by the step that took it on the
    /// device**, if one did. This is before the tokens are delivered: the delivery takes the
    /// outputs out, and a request that is over by its token has its last whole page offered to the
    /// cache before it leaves.
    pub(super) fn learn_read_tokens(self, s: &mut ActiveRequestTable<W>) -> (o: Self)
        requires
            old(s).inv(),
        ensures
            o.gate() == self.gate() && o.execution_state().grew(&self.execution_state()),
            tokens_learned(self.execution_state(), o.execution_state(), old(s).returned_requests()),
            final(s).inv() && final(s).returned_requests() == old(s).returned_requests()
                && final(s).has_read() == old(s).has_read(),
    {
        let ghost (first, js, read) = (self.execution_state(), s.returned_requests(), s.has_read());
        let ghost mut now = seq![first];
        proof {
            use_type_invariant(&self);
            lemma_grew_same(first);
        }
        let mut owner = self;
        let mut i: usize = 0;
        while i < s.back.len()
            invariant
                i <= js.len() && s.inv() && s.returned_requests() == js && s.has_read() == read,
                owner.gate() == self.gate() && owner.execution_state().grew(&first),
                now.len() == i + 1 && now[0] == first && now.last() == owner.execution_state(),
                forall|k: int| 0 <= k < i ==> learned_at(now, js, k),
            decreases js.len() - i,
        {
            let ghost (was, before) = (now, owner.execution_state());
            owner = owner.learns_read_token(s, i);
            proof {
                lemma_grew_trans(first, before, owner.execution_state());
                now = was.push(owner.execution_state());
                assert forall|k: int| 0 <= k < i + 1 implies learned_at(now, js, k) by {
                    assert(k < i ==> learned_at(was, js, k));
                }
            }
            i += 1;
        }
        proof {
            reveal(tokens_learned);
            assert(learned_in_turn(now, js));
        }
        owner
    }

    /// **The token that batched request `i` of the record that came back gave is learned by the
    /// step that took it on the device**, if one did.
    fn learns_read_token(self, s: &mut ActiveRequestTable<W>, i: usize) -> (o: Self)
        requires
            old(s).inv() && i < old(s).returned_requests().len(),
        ensures
            o.gate() == self.gate() && o.execution_state().grew(&self.execution_state()),
            o.execution_state() == self.execution_state() || {
                let ids = old(s).returned_requests()[i as int].ids@;
                ids.len() == 1 && o.execution_state().learned_from(self.execution_state(), ids[0])
            },
            final(s).inv() && final(s).returned_requests() == old(s).returned_requests()
                && final(s).has_read() == old(s).has_read(),
    {
        let ghost was = self.execution_state();
        proof {
            use_type_invariant(&self);
            lemma_grew_same(was);
        }
        let slot = s.back[i].request_slot;
        if s.waits_too_long(slot) {
            s.loses_text(slot);
            return self;
        }
        // A piece of a prompt gives no output. It teaches nothing and loses nothing: the token that
        // a step of this request waits for comes with a later record.

        if s.back[i].ids.as_slice().is_empty() {
            return self;
        }
        let Some((t, before)) = s.waits_for_token(i) else {
            return self;
        };
        // The output that its record brought back, if it is one and is a token.
        let output = match (s.back[i].ids.as_slice(), s.back[i].token_ids.as_slice()) {
            ([n], [_]) => Some(*n),
            _ => None,
        };
        let (mut state, gate) = self.apart();
        let learned = match output {
            Some(n) => state.learn_token(t, before, n),
            None => false,
        };
        if learned {
            s.has_learned(slot);
        } else {
            s.loses_text(slot);
        }
        CheckedExecution::again(state, gate, Ghost(was))
    }
}

} // verus!
#[cfg(test)]
mod learned_tests;
