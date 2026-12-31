//! **What the batch scheduler tells the clients and asks about them**: which requests cannot be
//! served and why, whose client left, and whose client has room for the next token. The reasons why
//! a batch was put off are counted here too.
use super::{BatchScheduler, Quiet};
use crate::clients::Clients;
use crate::BatchExecutor;
use coral_runtime_requests::{ReqIdWire, RequestSlot, ServerEndReason};

impl<S: BatchExecutor> BatchScheduler<S> {
    /// Counts a request that cannot be served, and says why on stderr. A server that ended requests
    /// silently would look healthy.
    pub(super) fn tell_unserved(&mut self, q: ReqIdWire, why: &str) {
        self.events.unserved();
        // Without a part in the next batch, and still in its request slot: one that is preempted
        // has none.
        let paused = self.ones.iter().flatten().filter(|o| !o.runs).count();
        let state = format!(
            "queue {}, admitted {}, paused {}, over {}, pages {}, of these free {}",
            self.waiting.len() + self.slots_oldest_first.len(),
            self.slots_oldest_first.len(),
            paused,
            self.over.len(),
            self.knobs.pages,
            self.free()
        );
        self.reports.say(format_args!(
            "coral: request {} was ended, it cannot be served: {why}; {state}",
            q.number
        ));
    }

    /// Counts a batch that went without some request, or did not go: a client had no room, the
    /// session had no page, or a page is held until another request ends. `busy`:
    /// [`coral_runtime_executor::Executor::lists_busy`].
    pub(super) fn tell_put_off(&self, quiet: &Quiet, busy: u64) {
        if matches!(quiet, Quiet::Clients) {
            self.events.put_off("ClientsFull");
        }
        self.events.lists_busy(busy);
        if self.marks.lack() {
            self.events.put_off("NoPage");
        }
        if self.missing_pages {
            self.events.short();
        }
    }

    /// Ends the request in slot `request_slot`, which cannot go on, and says why.
    pub(super) fn unserved(
        &mut self,
        h: &mut S,
        clients: &Clients,
        request_slot: usize,
        why: &str,
    ) {
        let Some(q) = self.ones[request_slot].as_ref().map(|o| o.req) else {
            return;
        };
        self.tell_unserved(q, why);
        clients.wake_all(h.end_request(q, ServerEndReason::Unserved));
        self.left(h, q);
    }

    /// Ends the requests whose client left since the loop last looked: the session would refuse a
    /// whole batch because of one of them.
    pub(super) fn let_go(&mut self, h: &mut S, clients: &Clients) {
        while let Some(q) = self
            .ones
            .iter()
            .flatten()
            .map(|o| o.req)
            .find(|q| !h.is_live(*q))
        {
            clients.wake_all(h.end_request(q, ServerEndReason::Cancelled));
            self.left(h, q);
        }
    }

    /// Whether every request whose next step gives a token has a client with room for it. One whose
    /// client has none is paused. `asked`: the clients of decoding requests were already asked
    /// before those took pages.
    pub(super) fn clients_read(&mut self, h: &S, asked: bool) -> bool {
        let mut all = true;
        for (request_slot, o) in (0u16..).map(RequestSlot).zip(&mut self.ones) {
            let Some(o) = o
                .as_mut()
                .filter(|o| o.take > 0 && o.pos + o.take >= o.prompt)
            else {
                continue;
            };
            let room = asked && o.is_decoding() || h.can_reserve(o.req);
            if let Some(s) = &mut self.request_slots {
                S::set_output_capacity(
                    s,
                    request_slot,
                    if room {
                        if o.is_decoding() {
                            o.take
                        } else {
                            1
                        }
                    } else {
                        0
                    },
                );
            }
            o.runs = room;
            all &= room;
        }
        all
    }
}
