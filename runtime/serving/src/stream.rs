//! One request's output, as a client holds it.
#[cfg(verus_keep_ghost)]
use crate::convert::reads_as;
use crate::convert::item_out;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::stream::chunk_views;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StreamItem;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::response_item;
#[cfg(verus_keep_ghost)]
use coral_runtime_output_streams::release::as_client_items;
#[cfg(verus_keep_ghost)]
use crate::convert::item_of_wire;
use coral_runtime_plugin::plugin::serving::gate::ReleasedToClient;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::stream::{let_out, TokenReader};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ItemV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqInput};
use coral_runtime_requests::{StreamItemWire, WaitingClient};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// **One request's stream**: the engine's own stream behind a private field. It gives the tokens
/// that the session's gate let out for this request. It has no `Clone` and no public constructor,
/// so a client reads only the stream it was given. Dropping it ends its request as one whose client
/// left.
pub struct RequestStream {
    /// The engine's stream.
    inner: coral_runtime_output_streams::stream::Stream<WaitingClient>,
}

impl RequestStream {
    /// The engine's own stream.
    pub closed spec fn stream(&self) -> coral_runtime_output_streams::stream::Stream<
        WaitingClient,
    > {
        self.inner
    }

    /// The names of the gate whose tokens it gives.
    pub closed spec fn gate(&self) -> (Loc, Loc) {
        (self.inner.gate(), self.inner.asks())
    }

    /// What its client read so far, as the release claim says it.
    pub closed spec fn read(&self) -> Seq<ItemV> {
        self.inner.read()
    }

    /// The engine's own stream, for the session that made it.
    pub(crate) fn engine(&self) -> (s: &coral_runtime_output_streams::stream::Stream<WaitingClient>)
        ensures
            *s == self.stream() && s.ident().session == self.session(),
    {
        &self.inner
    }

    /// **Evidence that what this client read was let out by the gate that the stream names, for the
    /// question that this client asked there**, in order and from the first item on. It stays true
    /// and can go to any thread. The call asks nothing, so it holds of every stream at every
    /// moment, and it does nothing at run time. The session of that gate says what the evidence is
    /// worth ([`crate::RunningSession::answers_read`]).
    pub fn let_out(&self) -> (l: Tracked<ReleasedToClient>)
        ensures
            (l@.gate(), l@.asks()) == self.gate() && l@.req() == self.req() && l@.asked()
                == self.request() && l@.items() == self.read(),
    {
        Tracked(let_out(&self.inner))
    }

    /// What a client sees of its stream is the engine's own.
    pub proof fn lemma_stream(&self)
        ensures
            self.session() == self.stream().ident().session && self.req() == self.stream().req_of()
                && self.request() == self.stream().request_of(),
            self.items() == self.stream().items() && self.ended() == self.stream().ended_of(),
            self.stream().req() == self.req() && self.stream().request() == self.request()
                && self.stream().end_was_read() == self.ended(),
            self.stream().chunks_read() == chunk_views(self.items()),
            self.gate() == (self.stream().gate(), self.stream().asks()) && self.read()
                == as_client_items(self.items()),
    {
        self.inner.lemma_output();
    }

    /// The emitter that made the stream: one for each session.
    pub closed spec fn session(&self) -> Loc {
        self.inner.ident().session
    }

    /// The stream's request.
    pub closed spec fn req(&self) -> ReqId {
        self.inner.req_of()
    }

    /// What the request asked for.
    pub closed spec fn request(&self) -> ReqInput {
        self.inner.request_of()
    }

    /// Every item read, in the engine's form: the first ones that the engine sent for `req()`, the
    /// end included.
    pub closed spec fn items(&self) -> Seq<StreamItem> {
        self.inner.items()
    }

    /// The end was read.
    pub closed spec fn ended(&self) -> bool {
        self.inner.ended_of()
    }

    /// The engine's stream as a client may hold it.
    pub fn of(inner: coral_runtime_output_streams::stream::Stream<WaitingClient>) -> (s: Self)
        ensures
            s.session() == inner.ident().session && s.req() == inner.req_of() && s.request()
                == inner.request_of(),
            s.items() == inner.items() && s.ended() == inner.ended_of(),
            s.gate() == (inner.gate(), inner.asks()) && s.read() == as_client_items(inner.items()),
    {
        RequestStream { inner }
    }

    /// **The next item**, as the engine sent it. Never waits. `None`: nothing to read yet, or the
    /// end was read. That an item which is there is given is tested, not proved.
    pub fn try_next(&mut self) -> (i: Option<StreamItemWire>)
        ensures
            final(self).session() == old(self).session() && final(self).req() == old(self).req(),
            final(self).request() == old(self).request() && final(self).gate() == old(self).gate(),
            match i {
                Some(w) => {
                    &&& !old(self).ended() && final(self).ended() == (
                    w is End)
                    // One item more, and the caller gets what it says.
                    &&& final(self).items().len() == old(self).items().len() + 1
                        && final(self).items().drop_last() == old(self).items()
                    &&& reads_as(
                        w,
                        final(self).items().last(),
                    )
                    // What the claim speaks of grows by just what the caller gets.
                    &&& final(self).read() == old(self).read().push(item_of_wire(w))
                },
                None => final(self).ended() == old(self).ended() && final(self).items() == old(
                    self,
                ).items() && final(self).read() == old(self).read(),
            },
    {
        proof {
            self.inner.lemma_req();
        }
        let w = self.inner.try_read_token();
        proof {
            self.inner.lemma_req();
        }
        let (_, i) = w?.open();
        let w = item_out(i);
        proof {
            assert(as_client_items(old(self).items().push(i)) =~= as_client_items(
                old(self).items(),
            ).push(response_item(i)));
            assert(old(self).items().push(i).drop_last() =~= old(self).items());
        }
        Some(w)
    }

    /// **Two streams of one gate are of two requests**, so no two clients read one answer. For
    /// proofs alone: it does nothing at run time.
    pub fn apart(&mut self, other: &RequestStream)
        ensures
            final(self).session() == old(self).session() && final(self).gate() == old(self).gate(),
            final(self).req() == old(self).req() && final(self).request() == old(self).request(),
            final(self).items() == old(self).items() && final(self).ended() == old(self).ended()
                && final(self).read() == old(self).read(),
            old(self).gate() == other.gate() ==> final(self).req() != other.req(),
    {
        proof {
            self.inner.lemma_req();
        }
        self.inner.prove_streams_distinct(&other.inner);
        proof {
            self.inner.lemma_req();
        }
    }

    /// Keeps the number `waiter` until an item arrives; the session then returns it, so that this
    /// client is woken. It may keep the number though an item is there already, so the reader reads
    /// once more after this call and before it sleeps.
    pub fn wake_on(&mut self, waiter: WaitingClient)
        ensures
            *final(self) == *old(self),
    {
        let _ready = self.inner.park(waiter);
    }

    /// **The client stops**: the text completed its stop string `k`. This only says that the reader
    /// left; the engine's next chunk for the request then ends it as `End::Cancelled`. The call
    /// never gives `End::Done`: only the step rule does.
    pub fn stop(self, k: u32) {
        self.inner.stop(k)
    }
}

} // verus!
