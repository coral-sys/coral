//! **A join that returns whatever the other ranks do** ([`Gpu::join_group`]). RCCL's start of a
//! communicator waits inside the library until every rank has called it, without a limit, and a
//! rank that fails before it reached the others tells them nothing. So:
//!
//! - **A gate before the call**: each rank first checks what it can (its device, its place in the
//!   group), then says it is ready, and none makes the library's call unless every rank is ready. A
//!   rank refused by then leaves nobody inside.
//! - **A limit on the call** ([`JOIN_LIMIT`]): a thread of its own makes it, and the rank waits for
//!   that thread until the limit, or for [`JOIN_SETTLE`] more once another rank was refused.
//! - **A second gate where the library needs first calls** ([`FirstCalls`](super::FirstCalls)):
//!   each such call waits for the other ranks, so none is made unless every rank has its
//!   communicator. A rank refused by then leaves nobody inside. The list of these calls and their
//!   memory are made before the library is called at all, so a device without that memory refuses
//!   its group first. After this gate the join's limit no longer counts: the calls and the wait for
//!   them run under the limits of the session's watch, those of a step and of a drain. A rank that
//!   leaves them by an error or a panic begins every abort of the session, so its peers come back.
//!   A call that no abort brings back ends the process, as any call of a session does.
//!
//! A rank that stops waiting gives its device up: nothing is waited for and nothing freed, as after
//! a failed abort ([`Gpu::abandon`]). The call's thread owns all else the call uses (the library,
//! the id, the device's libraries and its claim on the GPU). It cannot be ended from outside:
//! RCCL's abort does not wait for a thread that is still in the start, and may free the
//! communicator under it. A communicator that it gives after its rank stopped waiting is leaked:
//! neither ended nor aborted, since the other ranks' devices may be gone.
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use coral_driver_ffi::{DeviceBind, VendorError};

use super::{own_refusal, Collectives, Comm, Gpu, RankOf, VendorDriver};
use crate::backend::{REFUSED_JOIN_UNFINISHED, REFUSED_OTHER_RANKS_JOIN, UNFIT};
use crate::device::life::join_gate::{has_place, GroupStart};

/// **How long a rank's join may take**, the wait for the other ranks included: 120 s. The start of
/// two ranks on two MI210s of one node took 1.2 s at most over ten processes; more ranks, and a
/// node that is cold or busy, were not measured.
pub const JOIN_LIMIT: Duration = Duration::from_secs(120);

/// How much longer a rank's own call may take once another rank was refused: 5 s, four times a
/// whole start of two ranks ([`JOIN_LIMIT`]). A call that ends in this time gives its communicator
/// to its rank, whose handle then goes back to device initialization, which closes it (`join_all`
/// in coral-runtime-plugin). After it the rank has given its device up, and a communicator that
/// still comes is leaked. It delays only a device initialization that was refused.
pub const JOIN_SETTLE: Duration = Duration::from_secs(5);

/// One group's start: what a rank's call gave is a communicator or the library's error.
type Start<G> = GroupStart<Result<G, VendorError>>;

/// **The starts of the process's groups**, by unique id. None is removed: a session has one group,
/// and a rank that comes late must still find that its group was refused. A communicator that
/// nobody takes is leaked (the driver's `Gave`).
pub(super) struct Starts<G> {
    by_id: Mutex<BTreeMap<Vec<u8>, Start<G>>>,
    changed: Condvar,
    /// [`JOIN_LIMIT`] and [`JOIN_SETTLE`], unless a test sets others.
    limit: Duration,
    settle: Duration,
}

impl<G> Default for Starts<G> {
    fn default() -> Starts<G> {
        Starts {
            by_id: Mutex::default(),
            changed: Condvar::new(),
            limit: JOIN_LIMIT,
            settle: JOIN_SETTLE,
        }
    }
}

impl<G> Starts<G> {
    /// Changes group `id`'s start and wakes every rank that waits on it.
    fn note(&self, id: &[u8], change: impl FnOnce(&mut Start<G>)) {
        change(
            self.by_id
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(id.to_vec())
                .or_insert_with(Start::new),
        );
        self.changed.notify_all();
    }

    /// **Waits until `take` finds what it asks for in group `id`'s start**; at most until `until`,
    /// and at most `settle` more once a rank was refused. A wait that ends without it refuses the
    /// group, and says whether another rank was refused before.
    fn wait<T>(
        &self,
        id: &[u8],
        until: Instant,
        settle: Duration,
        mut take: impl FnMut(&mut Start<G>) -> Option<T>,
    ) -> Result<T, VendorError> {
        let mut starts = self.by_id.lock().unwrap_or_else(PoisonError::into_inner);
        let mut settled: Option<Instant> = None;
        loop {
            let s = starts.entry(id.to_vec()).or_insert_with(Start::new);
            if let Some(x) = take(s) {
                return Ok(x);
            }
            let now = Instant::now();
            if s.is_refused() {
                settled.get_or_insert(now + settle);
            }
            let left = settled
                .map_or(until, |t| t.min(until))
                .saturating_duration_since(now);
            if left.is_zero() {
                let why = if s.ends_unmet() {
                    REFUSED_OTHER_RANKS_JOIN
                } else {
                    REFUSED_JOIN_UNFINISHED
                };
                self.changed.notify_all();
                return Err(own_refusal(why));
            }
            starts = self
                .changed
                .wait_timeout(starts, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

/// A rank that is joining. If it is dropped before it has joined, by an error or by a panic, it
/// refuses its group.
struct Joining<'a, G> {
    starts: &'a Starts<G>,
    id: &'a [u8],
    joined: bool,
}

impl<G> Drop for Joining<'_, G> {
    fn drop(&mut self) {
        if !self.joined {
            self.starts.note(self.id, Start::refuse);
        }
    }
}

impl<V: VendorDriver> Collectives<V> {
    /// **Sets the limits of a join, for a test** that reaches them: only in a build with
    /// `--cfg coral_fake_driver`.
    #[cfg(coral_fake_driver)]
    pub fn set_join_limits(&mut self, limit: Duration, settle: Duration) {
        (self.starts.limit, self.starts.settle) = (limit, settle);
    }

    /// **Sets the first calls of a new communicator, for a test** whose library needs none: only in
    /// a build with `--cfg coral_fake_driver`.
    #[cfg(coral_fake_driver)]
    pub fn set_first_calls(&mut self, first: super::FirstCalls) {
        self.first = first;
    }

    /// **Has the rank `at` do `what` as it enters its first calls, for a test**: it may wait, fail
    /// or panic there. Only in a build with `--cfg coral_fake_driver`.
    #[cfg(coral_fake_driver)]
    pub fn set_stumble(&mut self, at: RankOf, what: fn() -> Result<(), VendorError>) {
        self.stumbles = Some((at.rank, what));
    }

    /// Does what [`Collectives::set_stumble`] asked of `rank`, if anything.
    #[cfg(coral_fake_driver)]
    pub(super) fn stumble(&self, rank: u32) -> Result<(), VendorError> {
        self.stumbles
            .filter(|(r, _)| *r == rank)
            .map_or(Ok(()), |(_, what)| what())
    }

    /// **Sets what the tuner plugin counts, for a test** whose library does not run it: only in a
    /// build with `--cfg coral_fake_driver`.
    #[cfg(coral_fake_driver)]
    pub fn set_tuner_counts(&mut self, n: u64) {
        self.tuner_counts = Some(n);
    }
}

impl<V: VendorDriver> Gpu<V> {
    /// **Join the group of unique id `id` as rank `at`, with the group's other ranks joining at the
    /// same time**, each from a thread of its own ([`Gpu::join_comm`] on a gate and a limit: module
    /// doc). It returns whatever they do. An error refuses the group: every other rank that is
    /// still joining is refused too.
    ///
    /// # Errors
    /// What [`Gpu::join_comm`] refuses, and `UNFIT` for an id of another length;
    /// `REFUSED_OTHER_RANKS_JOIN` when another rank was refused; `REFUSED_JOIN_UNFINISHED` when
    /// [`JOIN_LIMIT`] passed or the call's thread did not start. After an error the device is only
    /// to be dropped.
    pub fn join_group(
        &mut self,
        c: &Arc<Collectives<V>>,
        id: &[u8],
        at: RankOf,
    ) -> Result<Comm<V>, VendorError> {
        let until = Instant::now() + c.starts.limit;
        let mut rank = Joining {
            starts: &c.starts,
            id,
            joined: false,
        };
        let key = id.try_into().map_err(|_| own_refusal(UNFIT))?;
        let device = self.may_join(c, at)?;
        let first = self.first_work(c, at.nranks)?;
        c.starts.note(id, |s| s.is_ready(at));
        let pass = c
            .starts
            .wait(id, until, Duration::ZERO, |s| s.lets_call(at))?;
        let library = Arc::clone(c);
        let call = move || {
            let gave = library.lib.library().join(device, &key, at);
            library.starts.note(&key, |s| s.gives(pass, gave));
        };
        let named = std::thread::Builder::new().name("comm-join".into());
        named
            .spawn(call)
            .map_err(|_| own_refusal(REFUSED_JOIN_UNFINISHED))?;
        let gave = c
            .starts
            .wait(id, until, c.starts.settle, |s| s.take_gave(at))
            .inspect_err(|_| self.give_up())?;
        let mut comm = self.joined(c, gave.0?)?;
        if first.is_some() {
            c.starts.note(id, |s| s.has_its_own(at));
            if let Err(why) = c.starts.wait(id, until, Duration::ZERO, |s| {
                s.all_have(at.nranks).then_some(())
            }) {
                self.end_refused(comm);
                return Err(why);
            }
            comm = self.warmed(c, comm, first.as_ref())?;
        }
        rank.joined = true;
        Ok(comm)
    }

    /// The device to join on, once it is current. Refused: a group of another size than the library
    /// was opened for, and a rank outside it.
    pub(super) fn may_join(
        &self,
        c: &Collectives<V>,
        at: RankOf,
    ) -> Result<DeviceBind, VendorError> {
        if !has_place(c.world(), at) {
            return Err(VendorError::INVALID_VALUE);
        }
        self.owned.rt.rt().bind_device()?;
        Ok(self.owned.rt.rt().device_bind())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The limit of a wait that a refusal should end long before.
    const SOON: Duration = Duration::from_secs(1);

    /// A rank that panics while it joins refuses its group: the rank that waits for it is told at
    /// once, not at the limit.
    #[test]
    #[allow(clippy::panic, reason = "the fault this test plants")]
    fn a_rank_that_panics_while_it_joins_refuses_its_group() {
        let starts = Arc::new(Starts::<()>::default());
        let theirs = Arc::clone(&starts);
        let rank = std::thread::spawn(move || {
            let _rank = Joining {
                starts: &theirs,
                id: b"group",
                joined: false,
            };
            panic!("planted");
        });
        assert!(rank.join().is_err());
        let told = starts.wait(
            b"group",
            Instant::now() + JOIN_LIMIT,
            Duration::ZERO,
            |_| None::<()>,
        );
        assert_eq!(told, Err(own_refusal(REFUSED_OTHER_RANKS_JOIN)));
    }

    /// A wait that ends at its limit refuses the group by itself: the rank that comes next is told
    /// at once that another was refused, and not at its own limit.
    #[test]
    fn a_wait_that_ends_at_its_limit_refuses_its_group() {
        let starts = Starts::<()>::default();
        let waits = |until| starts.wait(b"group", until, Duration::ZERO, |_| None::<()>);
        assert_eq!(
            waits(Instant::now()),
            Err(own_refusal(REFUSED_JOIN_UNFINISHED)),
            "nobody was refused before"
        );
        assert_eq!(
            waits(Instant::now() + SOON),
            Err(own_refusal(REFUSED_OTHER_RANKS_JOIN))
        );
    }

    /// A rank that wakes at the gate after another was refused inside the call makes no call,
    /// though every rank was ready.
    #[test]
    fn a_rank_that_wakes_at_the_gate_after_a_refusal_is_refused_there() {
        let starts = Starts::<()>::default();
        let at = |rank| RankOf { rank, nranks: 2 };
        let gate = || {
            starts.wait(b"group", Instant::now() + JOIN_LIMIT, Duration::ZERO, |s| {
                s.lets_call(at(0)).map(|_| ())
            })
        };
        starts.note(b"group", |s| {
            s.is_ready(at(0));
            s.is_ready(at(1));
        });
        assert_eq!(
            gate(),
            Ok(()),
            "control: with no refusal it goes on to the call"
        );
        starts.note(b"group", Start::refuse);
        assert_eq!(gate(), Err(own_refusal(REFUSED_OTHER_RANKS_JOIN)));
    }
}
