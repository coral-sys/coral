//! **The checked execution driven by request slots** ([`DrivenSession`]): requests get a slot, a
//! record names each one's steps, and the session says whose the words are. The pages are the
//! request slots' own. The test says who runs and when to wait, as the server's scheduler does.
//!
//! The tokens are the fake sampler's ([`super::pick`]). Nothing here is proved.
use super::held::{Execution, Served};
use super::run::class;
use super::Small;
use coral_runtime_execution::session::control::{CallErr, Stream};
use coral_runtime_session::execution_state::names::{InvocationId, ReqName, StepName};
use coral_runtime_session::execution_state::checked_execution::go::BatchRefusal;
use coral_runtime_session::execution_state::checked_execution::active_requests::{
    follows, ServedActiveRequests,
};
use coral_runtime_plugin::plugin::Request;

/// The cells of a page.
const CELLS: u32 = 16;
/// The request slots of a session.
const REQUEST_SLOTS: u16 = 8;

/// A session whose requests have slots.
pub struct DrivenSession<'a> {
    pub served: Served<'a>,
    small: &'a Small,
    pub request_slots: ServedActiveRequests<u64>,
}

/// Who has a request slot.
pub struct Guest {
    pub name: ReqName,
    pub root: StepName,
    pub request_slot: u16,
    /// Its steps in records that went.
    pub place: u32,
    /// Its pages.
    pub pages: u32,
    /// Its stream. None once its client left.
    pub stream: Option<Stream<u64>>,
}

/// What one row brought: its request slot, its tokens, and whether its request is over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Brought {
    pub request_slot: u16,
    pub tokens: Vec<u32>,
    pub over: bool,
}

impl<'a> DrivenSession<'a> {
    /// Opens a session on `small`'s GPUs, whose requests may have `places` places.
    ///
    /// # Errors
    /// What refused it.
    pub fn open(small: &'a Small, places: u64) -> Result<Self, String> {
        let served = Served::open(small, places, REQUEST_SLOTS.into())?;
        let shape = served.look().shape().ok_or("a new session has stopped")?;
        let edges = follows(&shape.edges, served.look().links());
        let most = usize::try_from(places).map_err(|e| e.to_string())?;
        let request_slots = ServedActiveRequests::new(
            1,
            REQUEST_SLOTS.into(),
            REQUEST_SLOTS,
            edges,
            served.look().links(),
            CELLS,
            (u32::MAX, most),
        )
        .ok_or("no request slots")?;
        Ok(DrivenSession {
            served,
            small,
            request_slots,
        })
    }

    /// One call that has the owner and the request slots.
    pub fn call<T>(
        &mut self,
        f: impl FnOnce(Execution<'a>, &mut ServedActiveRequests<u64>) -> (Execution<'a>, T),
    ) -> T {
        let request_slots = &mut self.request_slots;
        self.served.call_kept(|o| f(o, request_slots))
    }

    /// Lets a request in and gives it a slot, without a page.
    ///
    /// # Errors
    /// It was not let in, or no request slot is free.
    pub fn admit(&mut self, r: Request) -> Result<Guest, String> {
        let c = self.served.admit(r)?;
        let (name, root) = (c.name, c.root);
        let request_slot = self
            .served
            .look()
            .try_admit_request(&mut self.request_slots, root, u32::MAX)
            .ok_or("no request slot")?;
        Ok(Guest {
            name,
            root,
            request_slot,
            place: 0,
            pages: 0,
            stream: c.stream,
        })
    }

    /// Pages for `g` until it has room for `places` places. `false`: none is free.
    pub fn grow(&mut self, g: &mut Guest, places: u32) -> bool {
        while g.pages * CELLS < places {
            if self
                .call(|o, s| o.try_allocate_pages(s, g.request_slot, &[0], (1, 1)))
                .is_none()
            {
                return false;
            }
            g.pages += 1;
        }
        true
    }

    /// The smallest plan for rows that make these numbers of steps, one number a row.
    pub fn plan(&self, takes: &[u32]) -> u32 {
        let steps = takes.iter().map(|n| *n as usize).sum();
        class(self.small, takes.len(), steps)
            .and_then(|p| u32::try_from(p).ok())
            .unwrap_or(u32::MAX)
    }

    /// **A record goes** in which each of `requests` makes so many steps, on pages of its own: who
    /// has a request slot and is not named is paused.
    ///
    /// # Errors
    /// The session's answer.
    pub fn send(
        &mut self,
        gs: &mut [Guest],
        requests: &[(usize, u32)],
    ) -> Result<InvocationId, BatchRefusal> {
        let plan = self.plan(&requests.iter().map(|(_, n)| *n).collect::<Vec<_>>());
        self.send_on(plan, gs, requests)
    }

    /// The same on plan `plan`, whether or not a smaller one takes the rows.
    ///
    /// # Errors
    /// The session's answer.
    #[allow(clippy::expect_used, reason = "a test's harness: it fails loudly")]
    pub fn send_on(
        &mut self,
        plan: u32,
        gs: &mut [Guest],
        requests: &[(usize, u32)],
    ) -> Result<InvocationId, BatchRefusal> {
        for (i, n) in requests {
            let g = &mut gs[*i];
            assert!(self.grow(g, g.place + n), "no page is free");
        }
        let order = |s: &ServedActiveRequests<u64>| {
            s.look()
                .expect("the request slots")
                .request_slots_in_batch()
                .to_vec()
        };
        // Those that run stand first.
        for (p, (i, _)) in requests.iter().enumerate() {
            let at = order(&self.request_slots)
                .iter()
                .position(|s| *s == gs[*i].request_slot)
                .expect("it has a request slot");
            self.request_slots.swap_batched_requests(p, at);
        }
        let mut takes = vec![0; order(&self.request_slots).len()];
        takes
            .iter_mut()
            .zip(requests)
            .for_each(|(t, (_, n))| *t = *n);
        let sent = self.call(|o, s| o.submit_batch(s, plan, &takes))?;
        requests.iter().for_each(|(i, n)| gs[*i].place += n);
        Ok(sent)
    }

    /// Waits for the oldest record. Its words are with the request slots, and with their clients
    /// once [`DrivenSession::hand_out`] was called.
    ///
    /// # Errors
    /// The session's answer.
    #[allow(clippy::expect_used, reason = "a test's harness: it fails loudly")]
    pub fn back(&mut self) -> Result<Vec<Brought>, CallErr> {
        let _none_goes = self.call(|o, s| o.wait_and_maybe_submit(s, None, false))?;
        self.call(|o, s| (o.deliver_completed_tokens(s), ()));
        let of =
            |b: &coral_runtime_session::execution_state::checked_execution::BatchedRequestResult<
                u64,
            >| Brought {
                request_slot: b.request_slot,
                tokens: b.token_ids.as_slice().to_vec(),
                over: b.gone
                    || matches!(&b.delivered, Some(Err(_)))
                    || matches!(&b.delivered, Some(Ok(h)) if h.ended.is_some()),
            };
        Ok(self
            .request_slots
            .look()
            .expect("the request slots")
            .completed_results()
            .iter()
            .map(of)
            .collect())
    }

    /// The tokens that came back go to their clients.
    pub fn hand_out(&mut self) {
        let all = self.call(|o, _| o.deliver_tokens(&mut vec![]));
        assert!(all, "no client has its list just now");
    }
}
