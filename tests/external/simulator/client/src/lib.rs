//! **All that is proved of the simulated device and of its client.**
//!
//! What a client of any device can prove from the public contracts of Coral's backend traits alone:
//! two launches, handed over by [`one_after_other`], stand in the device's log one after the other,
//! and the second waits for the first. It names no device. The tests of `external-simulator` run it
//! on a device from outside.
//!
//! What that device is built on: its [`memory`], the [`order`] in which its queues may run what was
//! handed to them, and the holders of its [`tokens`]. The first two know nothing of Coral.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod memory;
pub mod order;
pub mod tokens;

use coral_runtime_plugin::plugin::backend::{DeviceStream, Fault, Waits};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{
    copies_carry_on, kept, pushed, same_handle, DeviceMemory, HandleView,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::held::{lemma_ticket_waits, waits_in};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::device_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::records::DeviceRecords;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::EventRef;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, entry_waits, SessionId, Submission, Wait};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::eager::{EagerBackend, MarkUnusable};
use vstd::pervasive::unreached;
use vstd::prelude::*;

verus! {

/// One launch: the queue it goes to, its place in the run, and what the handle packed.
pub struct Work<'a, B: DeviceStream> {
    /// The queue.
    pub queue: u32,
    /// Its place in the run, which names its part in every later wait.
    pub at: Ghost<EventRef>,
    /// The packed launch.
    pub op: &'a B::Packed,
}

/// `on` names the handle `v`: its session, its device and its number.
pub open spec fn owns(v: HandleView, on: (SessionId, DeviceId, nat)) -> bool {
    on == (v.sid, v.device, v.number)
}

/// Entry `s` of a log is the launch `w`, as it was packed.
pub open spec fn is_launch<B: DeviceStream>(s: Submission, w: Work<B>) -> bool {
    &&& s is Op && s->Op_at == w.at@ && s->Op_stream == w.queue as nat
    &&& s->Op_sent == B::packed(w.op) && s->Op_staged is None
}

/// Entry `s` starts after the part of `at` that device `dev` runs has ended.
pub open spec fn waits_on(s: Submission, at: EventRef, dev: DeviceId) -> bool {
    entry_waits(s).contains(Wait::Device(at, dev))
}

/// **Hands over `first`, and then `second`, which waits for it.** The queues may differ. `Ok`: the
/// two tickets. `Err`: the device's own refusal, with the ticket of `first` when that one was
/// taken.
#[allow(clippy::type_complexity, reason = "the two tickets, or the refusal with what was handed over before it")]
#[allow(clippy::vec_init_then_push, reason = "Verus has a specification for push")]
pub fn one_after_other<B: DeviceStream>(b: &mut B, first: Work<'_, B>, second: Work<'_, B>) -> (r:
    Result<(B::Ticket, B::Ticket), (Fault, Option<B::Ticket>)>)
    requires
        old(b).wf(),
        old(b).view().usable,
        owns(old(b).view(), B::packed_on(first.op)),
        owns(old(b).view(), B::packed_on(second.op)),
    ensures
        final(b).wf(),
        r is Ok ==> final(b).view().log.len() == old(b).view().log.len() + 2
            && final(b).view().log.drop_last().drop_last() =~= old(b).view().log,
        r is Ok ==> is_launch(final(b).view().log[old(b).view().log.len() as int], first),
        r is Ok ==> is_launch(final(b).view().log.last(), second),
        r is Ok ==> waits_on(final(b).view().log.last(), first.at@, old(b).view().device),
        r matches Ok((x, y)) ==> owns(final(b).view(), B::ticket_on(&x)) && owns(
            final(b).view(),
            B::ticket_on(&y),
        ),
{
    let ghost v0 = b.view();
    let none: Vec<&B::Ticket> = Vec::new();
    let at_once: Waits<B> = Waits {
        device: none.as_slice(),
        host: Tracked(Seq::tracked_empty()),
        sid: Ghost(v0.sid),
    };
    proof {
        reveal(waits_in);
        reveal(pushed);
        reveal(kept);
        reveal(same_handle);
        reveal(entry_has);
    }
    let x = match b.launch(first.queue, first.at, first.op, &at_once, true) {
        Ok(Some(x)) => x,
        Ok(None) => unreached(),
        Err(f) => return Err((f, None)),
    };
    let ghost v1 = b.view();
    let mut before: Vec<&B::Ticket> = Vec::new();
    before.push(&x);
    let after_first: Waits<B> = Waits {
        device: before.as_slice(),
        host: Tracked(Seq::tracked_empty()),
        sid: Ghost(v0.sid),
    };
    proof {
        if before@.len() > 0 {
            lemma_ticket_waits(
                after_first.device@,
                0,
                after_first.host@,
                v0.sid,
                v0.device,
                v1.log.last(),
                first.at@,
            );
        }
    }
    match b.launch(second.queue, second.at, second.op, &after_first, true) {
        Ok(Some(y)) => {
            proof {
                let v2 = b.view();
                assert(v2.log.drop_last() =~= v1.log);
                assert(v1.log.drop_last() =~= v0.log);
            }
            Ok((x, y))
        },
        Ok(None) => unreached(),
        Err(f) => Err((f, Some(x))),
    }
}

/// **Waits for a ticket's work and hands the ticket back to the device**, which returns the slot
/// that it held. The device takes a ticket back only with the evidence that its work is done, and
/// evidence comes from the wait alone here. The ticket is used up, so no later call can wait on it.
pub fn settle<B: DeviceStream>(b: &mut B, t: B::Ticket) -> (r: Result<
    Option<B::Slot>,
    (Fault, B::Ticket),
>)
    requires
        old(b).wf(),
        owns(old(b).view(), B::ticket_on(&t)),
    ensures
        final(b).wf(),
        final(b).view().log == old(b).view().log,
        r is Ok ==> final(b).view().usable == old(b).view().usable,
        r matches Ok(s) ==> (s is Some <==> B::ticket_slot(&t) is Some),
        r matches Ok(Some(s)) ==> Some(B::slot(&s)) == B::ticket_slot(&t),
{
    proof {
        reveal(kept);
        reveal(same_handle);
    }
    let done = match b.host_wait(&t) {
        Ok(done) => done,
        Err(f) => return Err((f, t)),
    };
    Ok(b.recycle_event(t, Tracked(done.borrow())))
}

/// **What the author of a device needs who opens it for an `EagerBackend`**, from another crate: a
/// row that was checked for the backend says that its copies carry the device's own copy code. (The
/// author's own `wf` keeps that, for `Device::opened`.)
pub proof fn lemma_row_is_the_devices<D: DeviceMemory + DeviceRecords + MarkUnusable>(
    d: Deployment,
    row: u64,
    home: u64,
    target: Seq<char>,
)
    requires
        device_checked::<EagerBackend<D>>(d, row, home, target),
    ensures
        copies_carry_on(d, DeviceId(row as nat), D::copy_code()),
{
    reveal(device_checked);
}

} // verus!
