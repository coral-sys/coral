//! **The end of devices that no session holds**, after a refusal once they are open or by a close.
//! The order is the same after a clean run and after a fault: every abort begins, every device
//! waits, every communicator ends, every handle is closed. A fault before the first handle is
//! closed gives up every handle; a fault of one handle's own close leaves no other unclosed. The
//! first fault is returned.
#[cfg(verus_keep_ghost)]
use super::backend::{kept, same, same_handle};
use super::backend::{Backend, FaultAt, HandleView};
#[cfg(verus_keep_ghost)]
use super::joined::{handle_ids, GpuCommunicators};
use super::joined::{begin_all, AllAbortsBegun};
#[cfg(verus_keep_ghost)]
use super::open::{devices_opened, each_new, opened_new, token_right, tokens_right};
use super::joined::SealedCommunicators;
use super::open::{OpenedParts};
use coral_spec::execution::plan_verifier::Deployment;
use vstd::prelude::*;

verus! {

/// `v1` is the handle `v0` at rest: everything ever handed to the device is retired, and no graph
/// of it is live. Otherwise the two may differ only in whether the handle is usable.
#[verifier::opaque]
pub open spec fn at_rest(v0: HandleView, v1: HandleView) -> bool {
    v1 == (HandleView {
        retired: v0.log.len(),
        settled: true,
        usable: v1.usable,
        graph_comms: IMap::empty(),
        ..v0
    })
}

/// Asks every handle to abort, then gives every one up: none is dropped, so no memory that work may
/// touch is freed.
pub fn give_up<B: Backend>(devs: Vec<B>)
    requires
        forall|i: int| 0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf(),
{
    let mut devs = devs;
    let mut asked: Vec<B> = Vec::new();
    while !devs.is_empty()
        invariant
            forall|i: int| 0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf(),
            forall|i: int|
                0 <= i < asked@.len() ==> (#[trigger] asked@[i]).wf() && !asked@[i].view().usable,
        decreases devs@.len(),
    {
        let mut dev = devs.remove(0);
        let _asked = dev.abort_comm();
        asked.push(dev);
    }
    while !asked.is_empty()
        invariant
            forall|i: int|
                0 <= i < asked@.len() ==> (#[trigger] asked@[i]).wf() && !asked@[i].view().usable,
        decreases asked@.len(),
    {
        asked.remove(0).abandon();
    }
}

/// **[`end_devices`] closed every handle of a list**, each at rest with no live graph. Only that
/// function makes one, so a caller without one has a fault. `views` says whose handles they were:
/// the list may be somebody else's, or empty, so whoever passes a `Closed` on ensures that the
/// views are those of its own devices. That each communicator's end and each handle's last wait
/// worked is tested, not proved: `Backend::end_comms` says the same of a handle whether it worked
/// or not, and `close` says nothing.
pub struct Closed {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read by specifications only"))]
    views: Ghost<Seq<HandleView>>,
}

impl Closed {
    /// The handles' views at rest, before their communicators ended.
    pub closed spec fn views(&self) -> Seq<HandleView> {
        self.views@
    }
}

/// Tokens that are right for `devs` name the handles of `devs`, in order.
proof fn lemma_seal_opens<B: Backend>(comms: Seq<GpuCommunicators<B>>, devs: Seq<B>)
    requires
        tokens_right::<B>(comms, devs),
    ensures
        comms.map_values(|g: GpuCommunicators<B>| g.of()) == handle_ids(devs),
{
    reveal(tokens_right);
    reveal(token_right);
    assert forall|i: int| 0 <= i < devs.len() implies comms[i].of() == #[trigger] handle_ids(
        devs,
    )[i] by {
        assert(token_right::<B>(comms[i], devs[i].view()));
    }
    assert(comms.map_values(|g: GpuCommunicators<B>| g.of()) =~= handle_ids(devs));
}

/// `v` is at rest and no graph of it is left: what the end of its communicators asks.
#[verifier::opaque]
pub open spec fn may_end(v: HandleView) -> bool {
    v.retired == v.log.len() && v.settled && v.graph_comms.dom().is_empty()
}

/// **Ends the communicators of `devs`, all at rest, then closes each handle.** `begun`: every one
/// of them was asked to abort. Only that value opens the tokens' seal, so no end waits for an abort
/// that has not begun. `Err`: the first fault. If an end failed, every handle was given up. If a
/// handle's close failed, those that closed are at rest, and that one gave itself up.
///
/// No caller can write an end without the aborts, whether after a refused start of a group, in an
/// arena that refuses, or in any other close:
///
/// ```compile_fail,E0061
/// use coral_runtime_plugin::plugin::backend::Backend;
/// use coral_runtime_plugin::plugin::close::end_devices;
/// use coral_runtime_plugin::plugin::joined::SealedCommunicators;
/// fn no_abort_before<B: Backend>(devs: Vec<B>, comms: SealedCommunicators<B>) -> bool {
///     end_devices(devs, comms).is_ok()
/// }
/// ```
pub fn end_devices<B: Backend>(
    devs: Vec<B>,
    comms: SealedCommunicators<B>,
    begun: AllAbortsBegun<B>,
) -> (r: Result<Closed, FaultAt>)
    requires
        forall|i: int|
            0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf() && may_end(devs@[i].view()),
        tokens_right::<B>(comms@, devs@),
        begun.of() == handle_ids(devs@),
    ensures
        r matches Ok(c) ==> c.views() == devs@.map_values(|b: B| b.view()),
{
    let ghost given = devs@;
    let n = devs.len();
    proof {
        lemma_seal_opens(comms@, devs@);
    }
    let (mut devs, mut comms) = (devs, comms.open(begun));
    let mut ended: Vec<B> = Vec::new();
    proof {
        reveal(tokens_right);
    }
    while !devs.is_empty()
        invariant
            given.len() == ended@.len() + devs@.len() && comms@.len() == devs@.len(),
            forall|i: int|
                0 <= i < ended@.len() ==> (#[trigger] ended@[i]).wf() && may_end(ended@[i].view())
                    && !ended@[i].view().usable,
            forall|i: int| 0 <= i < devs@.len() ==> #[trigger] devs@[i] == given[ended@.len() + i],
            forall|i: int|
                0 <= i < given.len() ==> (#[trigger] given[i]).wf() && may_end(given[i].view()),
            forall|i: int|
                0 <= i < devs@.len() ==> token_right::<B>(#[trigger] comms@[i], devs@[i].view()),
        decreases devs@.len(),
    {
        assert(token_right::<B>(comms@[0], devs@[0].view()) && devs@[0]
            == given[ended@.len() as int]);
        let ghost (devs0, comms0) = (devs@, comms@);
        let mut dev = devs.remove(0);
        let tokens = comms.remove(0);
        assert forall|i: int| 0 <= i < devs@.len() implies token_right::<B>(
            #[trigger] comms@[i],
            devs@[i].view(),
        ) by {
            assert(comms@[i] == comms0[i + 1] && devs@[i] == devs0[i + 1]);
        }
        proof {
            reveal(token_right);
            reveal(may_end);
        }
        let e = dev.end_comms(tokens.into_all());
        proof {
            reveal(kept);
            reveal(same);
            reveal(same_handle);
        }
        ended.push(dev);
        if let Err(f) = e {
            let first = FaultAt { device: ended.len() - 1, fault: f };
            ended.append(&mut devs);
            give_up(ended);
            return Err(first);
        }
    }
    let mut first: Result<(), FaultAt> = Ok(());
    // Each view goes in as its handle is closed, so a loop that stops before the last handle has no
    // `Closed` to give.
    let ghost mut seen = Seq::<HandleView>::empty();
    while !ended.is_empty()
        invariant
            n == given.len() == seen.len() + ended@.len(),
            forall|i: int| 0 <= i < seen.len() ==> #[trigger] seen[i] == given[i].view(),
            forall|i: int|
                0 <= i < ended@.len() ==> (#[trigger] ended@[i]).wf() && may_end(ended@[i].view()),
        decreases ended@.len(),
    {
        assert(ended@[0].wf());
        let device = n - ended.len();
        let dev = ended.remove(0);
        proof {
            reveal(may_end);
            seen = seen.push(given[seen.len() as int].view());
        }
        if let Err(fault) = dev.close() {
            if first.is_ok() {
                first = Err(FaultAt { device, fault });
            }
        }
    }
    assert(seen =~= given.map_values(|b: B| b.view()));
    match first {
        Ok(()) => Ok(Closed { views: Ghost(seen) }),
        Err(f) => Err(f),
    }
}

/// **Closes `devs`**, after a clean run and after a fault alike: asks every handle to abort all its
/// communicators, waits for each, then ends them ([`end_devices`]). Every abort begins before the
/// first wait, so a wait for one half of a collective ends too when its other half never came.
/// `Ok`: none is usable, since each was asked to abort. `Err`: the first fault of the close, not
/// one before it; every handle was given up, or closed itself.
///
/// The caller has already taken, or given up, what every record on these devices was to give: after
/// an abort no event is evidence.
pub fn close_devices<B: Backend>(devs: Vec<B>, comms: SealedCommunicators<B>) -> (r: Result<
    Closed,
    FaultAt,
>)
    requires
        forall|i: int|
            0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf()
                && devs@[i].view().graph_comms.dom().is_empty(),
        tokens_right::<B>(comms@, devs@),
    ensures
        r matches Ok(c) ==> c.views().len() == devs@.len() && forall|i: int|
            0 <= i < devs@.len() ==> at_rest(devs@[i].view(), #[trigger] c.views()[i])
                && !c.views()[i].usable,
{
    let ghost given = devs@;
    let (asked, begun) = begin_all(devs);
    let begun = match begun {
        Ok(x) => x,
        Err(f) => {
            give_up(asked);
            return Err(f);
        },
    };
    let mut devs = asked;
    let mut rested: Vec<B> = Vec::new();
    while !devs.is_empty()
        invariant
            given.len() == rested@.len() + devs@.len(),
            forall|i: int|
                0 <= i < given.len() ==> (#[trigger] given[i]).wf()
                    && given[i].view().graph_comms.dom().is_empty(),
            forall|i: int|
                0 <= i < devs@.len() ==> (#[trigger] devs@[i]).wf() && devs@[i].view() == (
                HandleView { usable: false, ..given[rested@.len() + i].view() }),
            forall|i: int|
                0 <= i < rested@.len() ==> (#[trigger] rested@[i]).wf() && rested@[i].view() == (
                HandleView {
                    retired: given[i].view().log.len(),
                    settled: true,
                    usable: false,
                    ..given[i].view()
                }),
        decreases devs@.len(),
    {
        let ghost n = rested@.len() as int;
        assert(devs@[0].view() == (HandleView { usable: false, ..given[n].view() }));
        let mut dev = devs.remove(0);
        let d = dev.drain();
        if let Err(f) = d {
            let first = FaultAt { device: rested.len(), fault: f };
            rested.push(dev);
            rested.append(&mut devs);
            give_up(rested);
            return Err(first);
        }
        rested.push(dev);
    }
    proof {
        reveal(may_end);
        reveal(at_rest);
        reveal(tokens_right);
        reveal(token_right);
        assert forall|i: int| 0 <= i < given.len() implies at_rest(
            given[i].view(),
            (#[trigger] rested@[i]).view(),
        ) by {
            assert(given[i].wf());
            assert(given[i].view().graph_comms =~= IMap::empty());
        }
        assert forall|i: int| 0 <= i < rested@.len() implies token_right::<B>(
            #[trigger] comms@[i],
            rested@[i].view(),
        ) by {
            assert(token_right::<B>(comms@[i], given[i].view()));
        }
        assert(handle_ids(rested@) =~= handle_ids(given));
    }
    end_devices(rested, comms, begun)
}

/// The tokens of one startup's devices may be opened with the aborts of handles that have the same
/// sessions, devices and numbers.
proof fn lemma_own_aborts_open<B: Backend>(
    x: OpenedParts<B>,
    d: Deployment,
    y: Seq<B>,
    begun: AllAbortsBegun<B>,
)
    requires
        x.right(d) && x.devs@.len() == 1 && y.len() == 1,
        begun.of() == handle_ids(y),
        y[0].view().device == x.devs@[0].view().device && y[0].view().number
            == x.devs@[0].view().number,
        y[0].view().sid == x.devs@[0].view().sid,
    ensures
        call_requires(end_devices::<B>, (x.devs, x.comms, begun)),
{
    lemma_new_may_end(x, d);
    assert(handle_ids(y) =~= handle_ids(x.devs@));
}

/// Devices that were just opened are at rest and have no live graph, and their tokens are theirs.
proof fn lemma_new_may_end<B: Backend>(x: OpenedParts<B>, d: Deployment)
    requires
        x.right(d),
    ensures
        forall|i: int|
            0 <= i < x.devs@.len() ==> (#[trigger] x.devs@[i]).wf() && may_end(x.devs@[i].view()),
        tokens_right::<B>(x.comms@, x.devs@),
{
    reveal(OpenedParts::right);
    reveal(devices_opened);
    reveal(each_new);
    assert forall|i: int| 0 <= i < x.devs@.len() implies (#[trigger] x.devs@[i]).wf() && may_end(
        x.devs@[i].view(),
    ) by {
        reveal(opened_new);
        reveal(may_end);
        assert(x.devs@[i].view().graph_comms.dom() =~= ISet::empty());
    }
}

impl<B: Backend> OpenedParts<B> {
    /// **Closes the devices of `d`**, to which nothing was submitted, as [`close_devices`] does.
    pub fn close(self, d: Ghost<Deployment>) -> (r: Result<Closed, FaultAt>)
        requires
            self.right(d@),
        ensures
            r matches Ok(c) ==> c.views().len() == self.devs@.len() && forall|i: int|
                0 <= i < self.devs@.len() ==> at_rest(
                    self.devs@[i].view(),
                    #[trigger] c.views()[i],
                ),
    {
        proof {
            reveal(OpenedParts::right);
            reveal(devices_opened);
            reveal(each_new);
            assert forall|i: int| 0 <= i < self.devs@.len() implies (#[trigger] self.devs@[i]).wf()
                && self.devs@[i].view().usable
                && self.devs@[i].view().graph_comms.dom().is_empty() by {
                reveal(opened_new);
                assert(self.devs@[i].view().graph_comms.dom() =~= ISet::empty());
            }
        }
        let (devs, comms) = (self.devs, self.comms);
        close_devices(devs, comms)
    }
}

} // verus!
/// Shows no field: the value exists only in proofs, and a refusal that holds one is printed whole.
impl core::fmt::Debug for Closed {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Closed")
    }
}
