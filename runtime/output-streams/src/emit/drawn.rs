//! **A number for a later run of a request's text.** It is drawn from the numbers of the requests,
//! so no two things of a session have the same one.
#[cfg(verus_keep_ghost)]
use crate::handoff::output_queues::active;
use super::Emitter;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::StepRule;
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;

verus! {

impl<S, W> Emitter<S, W> {
    /// **Draws a number for a later run of a request's text**: the next one, which no request has
    /// and none will get. Drawing it admits nobody, so it has no table entry, no queue and no
    /// stream. `None`: there is no number left, and nothing changed.
    pub fn draw_number<O: OpList, R: StepRule<O, ReqState = S>>(&mut self, rule: &R) -> (q: Option<
        ReqId,
    >)
        requires
            old(self).inv(rule),
        ensures
            final(self).inv(rule) && final(self).extends(old(self)),
            final(self).history() == old(self).history() && final(self).admitted() == old(
                self,
            ).admitted(),
            final(self).limit() == old(self).limit() && final(self).numbers() == old(self).numbers()
                && final(self).gate() == old(self).gate() && final(self).emitter_id() == old(
                self,
            ).emitter_id(),
            forall|p: ReqId| #[trigger]
                final(self).request_is_served(p) == old(self).request_is_served(p),
            forall|p: ReqId| #[trigger]
                final(self).reserved_places(p) == old(self).reserved_places(p),
            forall|p: ReqId| #[trigger] final(self).end_of(p) == old(self).end_of(p),
            forall|p: ReqId| #[trigger] final(self).sent_to(p) == old(self).sent_to(p),
            forall|p: ReqId| #[trigger]
                final(self).released_items_id(p) == old(self).released_items_id(p),
            match q {
                Some(q) => q.0 == old(self).next_id() && q.0 < u64::MAX && final(self).next_id()
                    == q.0 + 1 && !final(self).admitted().contains_key(q),
                None => *final(self) == *old(self),
            },
    {
        if self.next == u64::MAX {
            proof {
                Emitter::lemma_extends_refl(&*self);
            }
            return None;
        }
        let q = self.next;
        self.next = q + 1;
        proof {
            let was = *old(self);
            was.lemma_next_new(rule);
            reveal(Emitter::inv);
            reveal(Emitter::extends);
            assert(self.out_ok()) by {
                reveal(Emitter::out_ok);
                assert forall|i: int|
                    0 <= i < self.out@.len() && active(
                        #[trigger] self.out@[i],
                    ) implies self.place_ok(self.out@[i]) by {
                    assert(was.place_ok(was.out@[i]));
                }
            }
            assert forall|k: u64| #[trigger]
                self.live_requests@.contains_key(k) implies self.delivery_state_ok(
                rule,
                ReqId(k),
                self.live_requests@[k],
            ) by {
                assert(was.delivery_state_ok(rule, ReqId(k), was.live_requests@[k]));
            }
            assert forall|p: ReqId| #[trigger] self.admitted@.contains_key(p) implies self.book_ok(
                p,
            ) by {
                assert(was.book_ok(p));
                reveal(Emitter::book_ok);
            }
        }
        Some(ReqId(q))
    }
}

} // verus!
