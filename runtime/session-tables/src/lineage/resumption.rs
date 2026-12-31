//! **A later run of a request's text** ([`Lineage::register_resumed_run`]): it is registered from
//! the root of the run before it, so it has the same input, input tokens and seed by construction.
//! The caller passes no text.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::record::*;
#[cfg(verus_keep_ghost)]
use super::requests::values::*;
#[cfg(verus_keep_ghost)]
use super::valued::*;
use super::*;
use vstd::prelude::*;

verus! {

impl Lineage {
    /// What a live root says of its request: the request is registered, with the root's input as
    /// its input tokens. Each of them is the key of a token of what the request asked, and the
    /// numbers in them name its auxiliary inputs.
    proof fn lemma_root_asked(&self, root: StepHandle)
        requires
            self.inv(),
            self.fact(root) matches Some(f) && f.step is None,
        ensures
            ({
                let (f, t) = (self.fact_of(root), self.requests());
                let x = t.reqs[f.req];
                &&& t.reqs.contains_key(f.req) && x.tokens == input_tokens_of(
                    self.schema(),
                    f.input,
                )
                &&& input_tokens_keyed(self.schema().links(), x.input, x.tokens, x.aux_inputs)
                    && names_say(self.names(), x.aux_inputs)
            }),
    {
        let f = self.fact_of(root);
        let r = self.slots@[root.slot as int].step->0;
        assert(self.live_step_ok(r));
        lemma_record_at(
            self.slots@,
            self.known_requests@,
            self.step_graph@,
            self.schema,
            root.slot as int,
        );
        assert(self.known_requests@.reqs.contains_key(f.req)
            && self.known_requests@.reqs[f.req].tokens == input_tokens_of(self.schema, f.input));
        assert(reqs_keyed(self.schema().links(), self.known_requests@)) by {
            reveal(values_right);
            reveal(schema_links);
        }
        assert(input_tokens_keyed(
            self.schema().links(),
            self.known_requests@.reqs[f.req].input,
            self.known_requests@.reqs[f.req].tokens,
            self.known_requests@.reqs[f.req].aux_inputs,
        )) by {
            reveal(reqs_keyed);
        }
        assert(names_say(self.names(), self.known_requests@.reqs[f.req].aux_inputs)) by {
            reveal(names_right);
        }
    }

    /// **Registers a later run of the request whose live root is `root`**, under the number `req`,
    /// which is above every one so far. The run asks what that request asked, with the same input
    /// tokens and the same seed. Its root has the tokens `delivered` that the client already has: a
    /// whole number of the graph's input tokens. `None`: `root` is no live root, or a number or the
    /// input tokens do not fit; then nothing changed.
    pub fn register_resumed_run(&mut self, req: ReqId, root: &StepHandle, delivered: Vec<u8>) -> (r:
        Option<StepHandle>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).known_requests().steps == old(self).known_requests().steps
                && final(self).step_in_unit() == old(self).step_in_unit() && final(self).names()
                == old(self).names() && final(self).ledger() == old(self).ledger(),
            final(self).name() == old(self).name() && final(self).number() == old(self).number(),
            final(self).schema() == old(self).schema() && final(self).step_graph() == old(
                self,
            ).step_graph() && final(self).learned() == old(self).learned(),
            final(self).all_steps_unchanged(*old(self)) && final(self).no_old_step_unclaimed(
                *old(self),
            ),
            match r {
                Some(t) => old(self).fact(*root) matches Some(f) && f.step is None && {
                    let x = old(self).requests().reqs[f.req];
                    &&& old(self).requests().reqs.contains_key(f.req) && old(self).next_req()
                        <= req.0 < u64::MAX
                    &&& final(self).requests() == register_req(
                        old(self).requests(),
                        req,
                        x.tokens,
                        x.input,
                        x.resolved_seed,
                        x.aux_inputs,
                        input_tokens_of(old(self).schema(), delivered@),
                    )
                    &&& is_root_of(*final(self), t, req, f.input) && final(self).fact_of(
                        t,
                    ).delivered == delivered@ && final(self).next_req() == req.0 + 1
                },
                None => *final(self) == *old(self),
            },
    {
        if req.0 < self.next_req || req.0 == u64::MAX {
            proof {
                self.lemma_keeps_self();
                self.lemma_freed_itself();
            }
            return None;
        }
        let rows = match self.input_token_ids(root) {
            Some(w) => vstd::slice::slice_to_vec(w),
            None => {
                proof {
                    self.lemma_keeps_self();
                    self.lemma_freed_itself();
                }
                return None;
            },
        };
        let ghost x = self.requests().reqs[self.fact_of(*root).req];
        proof {
            self.lemma_root_asked(*root);
        }
        match self.register_resumption(
            req,
            (rows, delivered),
            Ghost(x.input),
            Ghost(x.resolved_seed),
            Ghost(x.aux_inputs),
        ) {
            Ok(t) => {
                assert(x.tokens == input_tokens_of(old(self).schema(), rows@));
                Some(t)
            },
            Err(_) => None,
        }
    }
}

} // verus!
