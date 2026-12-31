//! **What came back is heard** ([`ActiveRequestTable::hears`]): each request slot takes in what its
//! batched request gave, or its request is over by it and leaves.
#[cfg(verus_keep_ghost)]
use super::super::go::names_once;
#[cfg(verus_keep_ghost)]
use super::counts::lemma_slot_counts;
use super::*;
use coral_runtime_plugin::plugin::End;

verus! {

/// **The request of `j` is over by what `j` was told**: the delivery failed, it ended the request,
/// or the rule kept nothing of the outputs to go on from. Without `words` it is also over if the
/// rule cannot use the block, whatever the delivery said.
pub(super) open spec fn over_by<W>(j: BatchedRequestResult<W>, words: bool) -> bool {
    ||| !words && !j.usable
    ||| j.delivered matches Some(d) && match d {
        Ok(x) => x.ended is Some || x.next@.len() == 0,
        Err(_) => true,
    }
}

impl<W> ActiveRequestTable<W> {
    /// **Batched request `i` of those that came back is heard**: the delivery let its tokens stay,
    /// and its request goes on or not (`verdict`). Its request slot goes on from the last of them,
    /// or the request is over by it. `false`: it is over.
    ///
    /// The request slot's own entry ends a request that may be given no more tokens, and one whose
    /// output is no token. The delivery is asked first and ends it no later
    /// (`CheckedExecution::try_admit_request`), so the two agree.
    fn hears_tokens(&mut self, i: usize, verdict: RuleVerdict) -> (goes: bool)
        requires
            old(self).inv() && i < old(self).returned_requests().len(),
        ensures
            final(self).but_over(old(self).returned_requests()[i as int].request_slot as int) && (
            goes ==> final(self).inv()),
            final(self).records_in_flight() == old(self).records_in_flight()
                && final(self).returned_requests() == old(self).returned_requests()
                && final(self).order() == old(self).order() && final(self).read == old(self).read,
            final(self).shape == old(self).shape && (goes ==> verdict is Goes),
    {
        let s = self.back[i].request_slot;
        if s as usize >= self.active_requests.len() || !self.request_slot_table.request_slot_entry(
            s,
        ).live {
            return false;
        }
        if !self.shape.form.words {
            self.hears_round(i, s, verdict)
        } else if !self.active_requests[s as usize].open.is_empty() {
            self.hears_proposed(i, s, verdict)
        } else {
            self.hears_one(i, s, verdict)
        }
    }

    /// Request slot `s` heard what `verdict` says: `self`, from `was`. What `hears_tokens` promises
    /// for each of the three kinds of batched requests.
    spec fn after_rule_verdict(&self, was: Self, s: int, verdict: RuleVerdict, goes: bool) -> bool {
        &&& self.but_over(s) && (goes ==> self.inv() && verdict is Goes)
        &&& self.records_in_flight() == was.records_in_flight() && self.returned_requests()
            == was.returned_requests() && self.order() == was.order() && self.read == was.read
            && self.shape == was.shape
    }

    /// Batched request `i` is there, it ran for request slot `s`, and that slot has a request.
    spec fn may_hear(&self, i: usize, s: u16) -> bool {
        self.inv() && i < self.returned_requests().len() && s < self.active_requests@.len()
            && self.request_slot_table.row(s as int).live
    }

    /// `hears_tokens` of a round: the oldest output for which the request slot waits. It is no
    /// token, so nothing of it is taken in.
    fn hears_round(&mut self, i: usize, s: u16, verdict: RuleVerdict) -> (goes: bool)
        requires
            old(self).may_hear(i, s) && !old(self).shape.form.words,
        ensures
            final(self).after_rule_verdict(*old(self), s as int, verdict, goes),
    {
        let ghost was = *self;
        if self.back[i].ids.as_slice().is_empty() || self.request_slot_table.request_slot_entry(
            s,
        ).got >= self.request_slot_table.made(s) {
            return false;
        }
        let judged = self.request_slot_table.judge(s, 0, verdict);
        proof {
            self.lemma_ledger_right_after_verdict(was, s as int);
            self.lemma_only_slot_changed(was, s as int);
        }
        matches!(judged, RuleVerdict::Goes)
    }

    /// `hears_tokens` of a batched request with proposed tokens: only so many tokens stay as the
    /// request may go on from.
    fn hears_proposed(&mut self, i: usize, s: u16, verdict: RuleVerdict) -> (goes: bool)
        requires
            old(self).may_hear(i, s) && old(self).shape.form.words,
        ensures
            final(self).after_rule_verdict(*old(self), s as int, verdict, goes),
    {
        let ghost was = *self;
        let r = self.request_slot_table.request_slot_entry(s);
        let (steps, prompt, has) = (r.old, r.prompt, self.request_slot_table.token_count(s));
        let open = self.active_requests[s as usize].open.len();
        let goes = matches!(verdict, RuleVerdict::Goes);
        let outs = self.back[i].token_ids.as_slice();
        let ids = self.back[i].ids.as_slice();
        let stay = match &self.back[i].delivered {
            Some(Ok(x)) => stays(x.next.as_slice()),
            _ => 0,
        };
        let n = least(least(stay, open), least(ids.len(), outs.len()));
        if !goes || n == 0 || steps < prompt || has as u64 != steps as u64 + 1 {
            return false;
        }
        let last_token = Some(ids[n - 1]);
        proof {
            lemma_slot_counts(self.request_slot_table, s as int);
        }
        let got = self.request_slot_table.judge_proposed(
            s,
            vstd::slice::slice_subrange(outs, 0, n),
            verdict,
        );
        settles(
            &mut self.active_requests[s as usize],
            (s, steps),
            n,
            last_token,
            self.shape.page,
            &mut self.owed,
            &mut self.ends,
        );
        proof {
            self.lemma_ledger_right_after_verdict(was, s as int);
            self.lemma_only_slot_changed(was, s as int);
        }
        matches!(got.verdict, RuleVerdict::Goes)
    }

    /// `hears_tokens` of any other batched request: one token, the oldest for which the request
    /// slot waits.
    fn hears_one(&mut self, i: usize, s: u16, verdict: RuleVerdict) -> (goes: bool)
        requires
            old(self).may_hear(i, s) && old(self).shape.form.words,
        ensures
            final(self).after_rule_verdict(*old(self), s as int, verdict, goes),
    {
        let ghost was = *self;
        let r = self.request_slot_table.request_slot_entry(s);
        let (steps, prompt, has) = (r.old, r.prompt, self.request_slot_table.token_count(s));
        let outs = self.back[i].token_ids.as_slice();
        let ids = self.back[i].ids.as_slice();
        if ids.is_empty() || steps < prompt || has > steps {
            return false;
        }
        // With a later step in flight the next one goes on from that one's token.

        let last_token = if has == steps {
            Some(ids[0])
        } else {
            None
        };
        // An output that is no token ends its request, and nothing of it is kept.
        let (x, verdict) = if outs.is_empty() {
            (0, RuleVerdict::Fault)
        } else {
            (outs[0], verdict)
        };
        proof {
            lemma_slot_counts(self.request_slot_table, s as int);
        }
        let got = self.request_slot_table.judge(s, x, verdict);
        self.active_requests[s as usize].last_token = last_token;
        proof {
            self.lemma_ledger_right_after_verdict(was, s as int);
            self.lemma_only_slot_changed(was, s as int);
        }
        matches!(got, RuleVerdict::Goes)
    }

    /// What request slot `s` heard leaves the names of the request slots as they were
    /// (`ledger_right`): a round changes none of them, and where outputs are tokens `ledger_right`
    /// asks nothing of them.
    proof fn lemma_ledger_right_after_verdict(&self, was: Self, s: int)
        requires
            was.inv() && 0 <= s < was.request_slot_table.request_slots() && self.shape == was.shape
                && self.request_slot_table.but(was.request_slot_table, s),
            was.shape.form.apart ==> {
                &&& self.active_requests@ == was.active_requests@ && self.waits == was.waits
                    && self.ends == was.ends && self.room == was.room
                &&& self.request_slot_table.row(s).live == was.request_slot_table.row(s).live
                    && self.request_slot_table.row(s).old == was.request_slot_table.row(s).old
                    && self.request_slot_table.row(s).prompt == was.request_slot_table.row(s).prompt
            },
        ensures
            self.ledger_right(),
    {
        reveal(RequestSlotTable::but);
        if was.shape.form.apart {
            assert forall|x: int| 0 <= x < self.active_requests@.len() implies names_once(
                #[trigger] self.active_requests@[x],
                self.request_slot_table.row(x),
            ) by {
                assert(names_once(was.active_requests@[x], was.request_slot_table.row(x)));
                if x != s {
                    assert(self.request_slot_table.row(x) == was.request_slot_table.row(x));
                }
            }
        }
    }

    /// Applies what the tokens did: a request that goes on may take in its last one, and one that
    /// is over leaves its request slot, also if it was over before.
    pub(super) fn hears(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).records_in_flight() == old(self).records_in_flight()
                && final(self).returned_requests() == old(self).returned_requests()
                && final(self).read == old(self).read,
            forall|x: int| #[trigger] among(final(self).order(), x) ==> among(old(self).order(), x),
            forall|k: int|
                0 <= k < old(self).returned_requests().len() && (#[trigger] old(
                    self,
                ).returned_requests()[k]).gone ==> !among(
                    final(self).order(),
                    old(self).returned_requests()[k].request_slot as int,
                ),
            // A request that is over by its batched request has no slot any more, so no step of it
            // goes.
            forall|k: int|
                0 <= k < old(self).returned_requests().len() && over_by(
                    #[trigger] old(self).returned_requests()[k],
                    old(self).shape.form.words,
                ) ==> !among(
                    final(self).order(),
                    old(self).returned_requests()[k].request_slot as int,
                ),
    {
        let mut i: usize = 0;
        while i < self.back.len()
            invariant
                i <= self.returned_requests().len(),
                forall|k: int|
                    0 <= k < i && (#[trigger] self.returned_requests()[k]).gone ==> !among(
                        self.order(),
                        self.returned_requests()[k].request_slot as int,
                    ),
                forall|k: int|
                    0 <= k < i && over_by(
                        #[trigger] self.returned_requests()[k],
                        self.shape.form.words,
                    ) ==> !among(self.order(), self.returned_requests()[k].request_slot as int),
                self.shape == old(self).shape,
                self.inv() && self.records_in_flight() == old(self).records_in_flight()
                    && self.returned_requests() == old(self).returned_requests() && self.read
                    == old(self).read,
                forall|x: int| #[trigger] among(self.order(), x) ==> among(old(self).order(), x),
            decreases self.back@.len() - i,
        {
            let ghost (o0, told) = (
                self.order(),
                over_by(self.returned_requests()[i as int], self.shape.form.words),
            );
            let j = &self.back[i];
            let (s, gone, taken) = (j.request_slot, j.gone, j.taken);
            // The delivery alone says whether the request goes on. A block that the rule cannot use
            // is no output, whatever the delivery says: no round goes on from it.
            let heard = if !self.shape.form.words && !j.usable {
                Some(RuleVerdict::Fault)
            } else {
                match &j.delivered {
                    None => None,
                    Some(Ok(x)) => Some(
                        match &x.ended {
                            // A rule that keeps nothing of an output leaves nothing to go on from.
                            None => if x.next.as_slice().is_empty() {
                                RuleVerdict::Ends
                            } else {
                                RuleVerdict::Goes
                            },
                            Some(End::Fault) => RuleVerdict::Fault,
                            Some(_) => RuleVerdict::Ends,
                        },
                    ),
                    Some(Err(_)) => Some(RuleVerdict::Fault),
                }
            };
            assert(told ==> heard is Some && !(heard->0 is Goes));
            let goes = match heard {
                // A token that the request slot has already is not taken in again.
                Some(v) if !gone => if taken {
                    matches!(v, RuleVerdict::Goes) && self.goes_on(s)
                } else {
                    self.hears_tokens(i, v)
                },
                _ => !gone,
            };
            i += 1;
            if !goes {
                let _there = self.goes_out(s);
                proof {
                    assert(!among(self.order(), s as int));
                }
            }
            proof {
                assert forall|x: int| #[trigger] among(self.order(), x) implies among(
                    old(self).order(),
                    x,
                ) && among(o0, x) by {
                    if goes {
                        assert(self.order() == o0);
                    }
                    assert(among(o0, x));
                }
                assert forall|k: int|
                    0 <= k < i && (#[trigger] self.returned_requests()[k]).gone implies !among(
                    self.order(),
                    self.returned_requests()[k].request_slot as int,
                ) by {
                    if k == i - 1 {
                        assert(!goes && !among(self.order(), s as int));
                    } else {
                        assert(!among(o0, self.returned_requests()[k].request_slot as int));
                    }
                }
                assert forall|k: int|
                    0 <= k < i && over_by(
                        #[trigger] self.returned_requests()[k],
                        self.shape.form.words,
                    ) implies !among(
                    self.order(),
                    self.returned_requests()[k].request_slot as int,
                ) by {
                    if k == i - 1 {
                        assert(!goes && !among(self.order(), s as int));
                    } else {
                        assert(!among(o0, self.returned_requests()[k].request_slot as int));
                    }
                }
            }
        }
    }
}

} // verus!
