//! How many steps and places a request may have at most: what admission compares with the
//! deployment's places, and what each step is checked against.
use super::Emitter;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::StepRule;
use coral_runtime_plugin::plugin::Request;
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

/// The places admissible request `r` may hold: the rule's `max_steps` plus the `width - 1`
/// candidates a record may run past them. Admission refuses a request whose count passes the
/// deployment's places, and keeps the steps ([`super::Emitter::max_steps_of`]). `None`: the count
/// does not fit 64 bits.
pub fn places_asked<O: OpList, R: StepRule<O>>(rule: &R, r: &Request) -> (n: Option<u64>)
    requires
        rule.admits_ok(r.den()),
    ensures
        match n {
            Some(n) => n == rule.max_steps(r.den()) + rule.width() - 1,
            None => rule.max_steps(r.den()) + rule.width() - 1 > u64::MAX,
        },
{
    let past = rule.width_exec() - 1;
    match rule.max_steps_exec(r) {
        None => None,
        Some(k) => k.checked_add(past as u64),
    }
}

impl<S, W> Emitter<S, W> {
    /// **The most steps that request `q`'s chain may have**, while it is served: the rule's
    /// `max_steps`, kept from its admission.
    pub fn max_steps_of<O: OpList, R: StepRule<O, ReqState = S>>(
        &self,
        rule: Ghost<R>,
        q: &ReqId,
    ) -> (n: Option<u64>)
        requires
            self.inv(&rule@),
        ensures
            n matches Some(n) ==> self.request_is_served(*q) && n == rule@.max_steps(
                self.admitted()[*q].input,
            ),
            n is None ==> !self.request_is_served(*q),
    {
        reveal(Emitter::inv);
        let delivery_state = self.live_requests.get(&q.0)?;
        proof {
            assert(self.live_requests@.contains_key(q.0));
            assert(self.delivery_state_ok(&rule@, ReqId(q.0), self.live_requests@[q.0]));
        }
        Some(delivery_state.most)
    }

    /// **A request that is served has room for its steps**: admission refused each request that
    /// could need more places than there are.
    pub proof fn lemma_live_fits<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R, q: ReqId)
        requires
            self.inv(rule),
            self.request_is_served(q),
        ensures
            rule.max_steps(self.admitted()[q].input) + rule.width() - 1 <= self.limit(),
    {
        reveal(Emitter::inv);
        assert(self.delivery_state_ok(rule, ReqId(q.0), self.live_requests@[q.0]));
    }
}

} // verus!
