//! **The calls that a new communicator makes before a captured graph may hold one.** NCCL connects
//! a communicator's ranks at the first call that needs the connection, and a capture cannot hold
//! that work: with two H100s and NCCL 2.30.7, a communicator whose first call of a kind stood
//! inside a capture voided the capture, for 6 of 6 kinds; one plain call of the kind before it
//! cured it. So the vendor's crate gives these calls as data ([`FirstCalls`], a line for each line
//! of the library's band table), a join makes each once and waits for all, and a capture may name a
//! collective only when a line covers it.
//!
//! A library that needs none (RCCL) has no line: a join makes no call, and a capture may name any
//! collective.
use std::sync::Arc;

use coral_driver_ffi::{DeviceBuffer, VendorError};

use super::{own_refusal, CollCall, Collectives, Comm, Gpu, VendorDriver};
use crate::backend::{REFUSED_COLD_COMM, REFUSED_COMM};
use crate::device::life::join_gate::first_calls::{WarmKind, WarmUp, WarmUpWalk};
pub use crate::device::life::join_gate::first_calls::{FirstCallBand, FirstCalls};
use crate::device::watch::SessionAbort;

/// **The first calls of one join and the memory that they run on**: everything about them that can
/// be refused before the library is called.
pub(super) struct FirstWork {
    calls: WarmUp<WarmKind>,
    buffer: DeviceBuffer,
}

/// **Begins every abort of the session if it is dropped before all first calls were made**, by an
/// error or by a panic: the other ranks wait for this rank's half.
struct EndsUnlessMade<'a> {
    session: Arc<SessionAbort>,
    walk: WarmUpWalk<'a, WarmKind>,
}

impl Drop for EndsUnlessMade<'_> {
    fn drop(&mut self) {
        if !self.walk.is_done() {
            self.session.abort_all();
        }
    }
}

impl<V: VendorDriver> Gpu<V> {
    /// **Prepares this device's part of the library's first calls** ([`FirstCalls`]) in a group of
    /// `nranks`: `None` for a library without such calls. It does not call the library, so a join
    /// runs it before its rank says that it is ready. The memory, as large as the largest call,
    /// stays the device's until the device closes, as that of every dropped buffer does.
    ///
    /// # Errors
    /// `REFUSED_COLD_COMM` for a line that no call fits; what the vendor's allocation refuses.
    pub(super) fn first_work(
        &mut self,
        c: &Collectives<V>,
        nranks: u32,
    ) -> Result<Option<FirstWork>, VendorError> {
        let calls = c
            .first
            .calls(nranks)
            .ok_or(own_refusal(REFUSED_COLD_COMM))?;
        if calls.most() == 0 {
            return Ok(None);
        }
        let buffer = self.rt().malloc(calls.most())?;
        Ok(Some(FirstWork { calls, buffer }))
    }

    /// **Makes the library's first calls on the new communicator `comm`**, each on stream 0 and in
    /// place on one buffer, and waits for all of them: after an `Ok` the device has nothing in
    /// flight. Every rank of the group has to take part, since a call waits for its other ranks.
    /// One that hangs is the watch's to end, by the limits of a step and of a drain. The contents
    /// of the buffer mean nothing.
    ///
    /// # Errors
    /// What a collective or the wait refuses, and `REFUSED_ABORTED` when an abort began meanwhile.
    /// Work may then still run, every abort of the session has begun, and the caller ends the
    /// communicator.
    pub(super) fn warm(
        &mut self,
        c: &Collectives<V>,
        comm: &Comm<V>,
        work: &FirstWork,
    ) -> Result<(), VendorError> {
        let place = comm.rank().ok_or(own_refusal(REFUSED_COMM))?;
        let session = Arc::clone(self.watch.session());
        let walk = work.calls.walk(place);
        let mut ends = EndsUnlessMade { session, walk };
        #[cfg(coral_fake_driver)]
        c.stumble(place.rank)?;
        let at = work.buffer.addr();
        while let Some(p) = ends.walk.next() {
            let WarmKind { op, dtype } = p.what;
            let call = CollCall {
                op,
                send: at + p.send_at as u64,
                recv: at,
                count: p.count,
                dtype,
            };
            self.collective(0, c, comm, call, false)
                .map_err(|f| f.err)?;
        }
        self.drain()?;
        self.none_began()?;
        if ends.walk.waited() {
            Ok(())
        } else {
            Err(own_refusal(REFUSED_COMM))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::comm::RankOf;
    use coral_driver_ffi::gpu::CollOp;
    use crate::device::watch::WaitLimits;

    const BF16: i32 = 9;
    const I32: i32 = 2;
    const ROOT: CollOp = CollOp::Broadcast { root: 0 };

    fn table() -> FirstCalls {
        let line = |op, dtype, from, to| FirstCallBand {
            op,
            dtype,
            from,
            to,
        };
        FirstCalls {
            lines: vec![
                line(CollOp::AllReduceSum, BF16, 0, Some(100)),
                line(CollOp::AllReduceSum, BF16, 101, None),
                line(CollOp::AllGather, BF16, 101, None),
                line(ROOT, I32, 0, None),
            ],
            widths: vec![(BF16, 2), (I32, 4)],
            own: vec![],
        }
    }

    /// Whether a capture may name `c` in a group of `n`.
    fn may(t: &FirstCalls, c: &CollCall, n: u32) -> bool {
        t.cover(c.op, c.dtype, c.count, n)
    }

    /// A call that the plug-in makes itself may be named, within its bytes, and no first call is
    /// made of it.
    #[test]
    fn a_call_of_the_plug_ins_own_is_covered_and_not_made() {
        let mut t = table();
        let of = named(CollOp::ReduceScatterSum, BF16, 8);
        assert!(!may(&t, &of, 4));
        t.own.push(FirstCallBand {
            op: CollOp::ReduceScatterSum,
            dtype: BF16,
            from: 16,
            to: Some(32),
        });
        assert!(may(&t, &of, 4) && !may(&t, &named(CollOp::ReduceScatterSum, BF16, 7), 4));
        assert!(!may(&t, &named(CollOp::ReduceScatterSum, BF16, 17), 4));
        assert!(!may(&t, &named(CollOp::ReduceScatterSum, I32, 4), 4));
        assert_eq!(made(&t), made(&table()));
    }

    /// What rank 1 of 2 calls for `t`, each with its elements and where its own part begins.
    fn made(t: &FirstCalls) -> Vec<(WarmKind, usize, usize)> {
        let round = t.calls(2).expect("every line has one");
        let mut walk = round.walk(RankOf { rank: 1, nranks: 2 });
        std::iter::from_fn(|| walk.next().map(|p| (p.what, p.count, p.send_at))).collect()
    }

    fn named(op: CollOp, dtype: i32, count: usize) -> CollCall {
        CollCall {
            op,
            send: 0,
            recv: 0,
            count,
            dtype,
        }
    }

    /// Each line's plain call is the least that the line covers, and what it opens is what the
    /// table covers.
    #[test]
    fn each_line_has_the_least_whole_call_that_it_covers() {
        let got = made(&table());
        let sizes: Vec<_> = got.iter().map(|&(_, n, at)| (n, at)).collect();
        assert_eq!(sizes, [(1, 0), (51, 0), (26, 52), (1, 0)]);
        assert_eq!(table().calls(2).map(|r| r.most()), Some(104));
        for (WarmKind { op, dtype }, n, _) in got {
            assert!(may(&table(), &named(op, dtype, n), 2), "{op:?} {dtype}");
        }
    }

    /// The edges of a line, an all-gather counted by its whole result, another root, and a kind or
    /// type without a line.
    #[test]
    fn a_capture_may_name_only_what_a_line_covers() {
        let mut t = table();
        assert!(
            may(&t, &named(CollOp::AllReduceSum, BF16, 50), 2)
                && may(&t, &named(CollOp::AllReduceSum, BF16, 51), 2)
        );
        assert!(
            !may(&t, &named(CollOp::AllGather, BF16, 25), 2),
            "100 bytes of result, one below the line"
        );
        assert!(
            may(&t, &named(CollOp::AllGather, BF16, 26), 2)
                && may(&t, &named(CollOp::AllGather, BF16, 13), 4)
        );
        assert!(
            may(&t, &named(ROOT, I32, 7), 2)
                && !may(&t, &named(CollOp::Broadcast { root: 1 }, I32, 7), 2)
        );
        assert!(!may(
            &t,
            &named(CollOp::SendRecv { src: 0, dst: 1 }, BF16, 7),
            2
        ));
        assert!(
            !may(&t, &named(CollOp::AllReduceSum, 7, 7), 2),
            "a type without a width"
        );
        assert!(
            !may(&t, &named(CollOp::AllReduceSum, I32, 7), 2) && !may(&t, &named(ROOT, BF16, 7), 2),
            "another type"
        );
        // Control: the second line of the all-reduce taken out.
        t.lines.remove(1);
        assert!(!may(&t, &named(CollOp::AllReduceSum, BF16, 51), 2));
        // A library that needs no first call covers all.
        assert!(may(
            &FirstCalls::none(),
            &named(CollOp::SendRecv { src: 0, dst: 1 }, 7, 7),
            2
        ));
        assert_eq!(FirstCalls::none().calls(2).map(|r| r.most()), Some(0));
    }

    /// A line that no whole call fits and a type without a width give no calls at all: the join is
    /// refused, and the line is not left out.
    #[test]
    fn a_line_without_a_call_gives_none() {
        let mut t = table();
        t.lines[2].to = Some(103);
        assert!(t.calls(2).is_none());
        let mut t = table();
        t.widths.pop();
        assert!(t.calls(2).is_none());
        assert!(table().calls(0).is_none());
    }

    /// Leaving the first calls by an error or a panic begins every abort; leaving them once they
    /// were made begins none.
    #[test]
    fn who_leaves_the_first_calls_ends_the_session() {
        let work = table().calls(2).expect("every line has one");
        let new = || {
            let session = SessionAbort::new(WaitLimits::DEFAULT, 2);
            let walk = work.walk(RankOf { rank: 0, nranks: 2 });
            (Arc::clone(&session), EndsUnlessMade { session, walk })
        };
        let (session, ends) = new();
        assert!(!session.over());
        drop(ends);
        assert!(session.over());
        let (session, ends) = new();
        let left = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _ends = ends;
            std::panic::resume_unwind(Box::new("planted"));
        }));
        assert!(left.is_err() && session.over());
        let (session, mut ends) = new();
        while ends.walk.next().is_some() {}
        drop(ends);
        assert!(session.over(), "made, and nobody waited for them");
        let (session, mut ends) = new();
        while ends.walk.next().is_some() {}
        assert!(ends.walk.waited());
        drop(ends);
        assert!(!session.over(), "control: made and waited for");
    }
}
