//! **An arena that refuses closes the devices it holds** ([`ArenaRefusedAndClosed`]). Otherwise the
//! handles would be dropped where the refusal is made, without an abort, a wait or an end of their
//! communicators.
use super::ArenaRefused;
use crate::plugin::backend::{Backend, FaultAt};
#[cfg(verus_keep_ghost)]
use crate::plugin::{
    backend::HandleView,
    close::at_rest,
    open::{token_right, tokens_right, SealedCommunicatorsView},
};
use crate::plugin::close::{close_devices, Closed};
use crate::plugin::joined::SealedCommunicators;
use vstd::prelude::*;

verus! {

/// Why the arena refused, and how the close of its devices went: every one closed, or the first
/// fault of the close, after which all were given up. They were asked to abort first.
///
/// **What becomes of the slots given before**: each is its holder's own value (`Backend::Slot`)
/// with its own memory, and stays so. No copy runs on it, since nothing was ever submitted
/// (`all_ended`), so its holder may drop it at any time. After a clean close its bytes are freed
/// once both the device and the slot are gone; after a fault of the close they are never freed.
pub type ArenaRefusedAndClosed = (ArenaRefused, Result<Closed, FaultAt>);

/// `v1` is the handle `v0`, closed. It may have given more memory first; no work was ever submitted
/// to it, and it is at rest.
// verus-lint: allow(no-new-open-spec): what a refusal says of one device; the opener reads the row and the session from it
pub open spec fn ended(v0: HandleView, v1: HandleView) -> bool {
    &&& v1.log.len() == 0 && v1.maybe_in_flight.len() == 0
    &&& at_rest(HandleView { given: v1.given, host_given: v1.host_given, live: v1.live, ..v0 }, v1)
}

/// **`c` is the close of the handles `devs`**, each once, in their order.
#[verifier::opaque]
pub open spec fn all_ended<B: Backend>(devs: Seq<B>, c: Closed) -> bool {
    c.views().len() == devs.len() && forall|i: int|
        0 <= i < devs.len() ==> ended(devs[i].view(), #[trigger] c.views()[i])
}

/// The refusal `x` closed the handles `devs`, or a fault came back for them.
// verus-lint: allow(no-new-open-spec): one implication over all_ended
pub open spec fn closed_with<B: Backend>(devs: Seq<B>, x: ArenaRefusedAndClosed) -> bool {
    x.1 matches Ok(c) ==> all_ended(devs, c)
}

/// Nothing was submitted to handle `v`, and no graph captured on it.
// verus-lint: allow(no-new-open-spec): three conjuncts of `unused`, which is opaque
pub open spec fn idle(v: HandleView) -> bool {
    v.log.len() == 0 && v.maybe_in_flight.len() == 0 && v.graph_comms.dom().is_empty()
}

/// Handle `v1` is `v0` but for the memory it gave and whether it is usable.
pub(super) open spec fn gave_since(v0: HandleView, v1: HandleView) -> bool {
    v1 == (HandleView {
        given: v1.given,
        host_given: v1.host_given,
        live: v1.live,
        usable: v1.usable,
        ..v0
    })
}

/// Handles that gave memory keep their communicators' tokens.
pub(super) proof fn lemma_tokens_kept<B: Backend>(
    comms: SealedCommunicatorsView<B>,
    a: Seq<B>,
    b: Seq<B>,
)
    requires
        tokens_right::<B>(comms, a),
        a.len() == b.len(),
        forall|i: int| 0 <= i < a.len() ==> gave_since((#[trigger] a[i]).view(), b[i].view()),
    ensures
        tokens_right::<B>(comms, b),
{
    reveal(tokens_right);
    reveal(token_right);
    assert forall|i: int| 0 <= i < b.len() implies token_right::<B>(
        #[trigger] comms[i],
        b[i].view(),
    ) by {
        assert(gave_since(a[i].view(), b[i].view()) && token_right::<B>(comms[i], a[i].view()));
    }
}

/// **Refuses for `why`**: closes `devs`, which are `before` after the call that is refused.
pub(super) fn refuse<B: Backend>(
    devs: Vec<B>,
    comms: SealedCommunicators<B>,
    why: ArenaRefused,
    before: Ghost<Seq<B>>,
) -> (r: ArenaRefusedAndClosed)
    requires
        devs@.len() == before@.len() && tokens_right::<B>(comms@, before@),
        forall|i: int|
            0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf() && idle(before@[i].view())
                && gave_since(before@[i].view(), devs@[i].view()),
    ensures
        r.0 == why && closed_with(before@, r),
{
    let ghost now = devs@;
    proof {
        assert forall|i: int| 0 <= i < before@.len() implies gave_since(
            (#[trigger] before@[i]).view(),
            devs@[i].view(),
        ) by {
            assert(devs@[i].wf());
        }
        lemma_tokens_kept(comms@, before@, devs@);
    }
    let end = close_devices(devs, comms);
    proof {
        if end is Ok {
            lemma_all_ended(before@, now, end->Ok_0);
        }
    }
    (why, end)
}

/// The close of `now` is the close of `before`, which gave memory since.
pub(super) proof fn lemma_all_ended<B: Backend>(before: Seq<B>, now: Seq<B>, c: Closed)
    requires
        before.len() == now.len() && c.views().len() == now.len(),
        forall|i: int|
            0 <= i < now.len() ==> idle(before[i].view()) && gave_since(
                before[i].view(),
                (#[trigger] now[i]).view(),
            ),
        forall|i: int| 0 <= i < now.len() ==> at_rest(now[i].view(), #[trigger] c.views()[i]),
    ensures
        all_ended(before, c),
{
    reveal(all_ended);
    reveal(at_rest);
    assert forall|i: int| 0 <= i < before.len() implies ended(
        before[i].view(),
        #[trigger] c.views()[i],
    ) by {
        assert(gave_since(before[i].view(), now[i].view()));
        assert(at_rest(now[i].view(), c.views()[i]));
    }
}

} // verus!
