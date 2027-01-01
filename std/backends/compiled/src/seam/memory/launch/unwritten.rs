//! What a program takes for good and nobody has written goes to its chip before the first launch
//! (`lay_unwritten`): the pages of a store, many gigabytes, of which the first launch would else
//! make zeros on the host and send them inside the first request.
//!
//! **No byte of the memory changes.** Where nothing was laid the memory has zeros
//! (`lemma_from_nothing`). The same zeros that a launch would make (`zeros`) are laid over the
//! range, as a launch lays them, and the array is sent. So the launch finds an array of its own
//! type.
//!
//! **Only what a program takes for good**, and only where every packed launch that names a byte of
//! the range takes just that array. A step's tables and its values between two launches are not
//! written either when the load is over, and for them zeros would be of no use.
//!
//! It waits for the oldest when much is on its way, and at the end for all. An error is the end of
//! the device, as with the weights.
use super::super::super::lies;
use super::super::super::stopped::{told_after, CallStopped};
use super::super::super::words;
use super::super::early::{Early, PackedTake};
#[cfg(verus_keep_ghost)]
use super::super::cut_moves::lemma_had_already;
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::settle::layings::lemma_array_may_lie;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::{Laid, RangeContents};
use super::early::lies_whole;
#[cfg(verus_keep_ghost)]
use super::early::{goes_on, lemma_none_sent, lemma_owner_only, lemma_sent_more, sent_only};
#[cfg(verus_keep_ghost)]
use super::fresh::lemma_quiet_grew;
#[cfg(verus_keep_ghost)]
use super::kept::{made_apart, made_right};
#[cfg(verus_keep_ghost)]
use super::source::{lemma_step_zeros, step_kept};
#[cfg(verus_keep_ghost)]
use super::spans::on_device;
#[cfg(verus_keep_ghost)]
use super::taking::{nothing_there, prepared, wanted};
use super::taking::zeros;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::kind_of;
#[cfg(verus_keep_ghost)]
use crate::own::did;
#[cfg(verus_keep_ghost)]
use crate::own::line::lemma_quiet_none;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
use crate::own::{DeviceOwner, DeviceValue};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_backend_compiled_ranges::LaidOver;
use vstd::prelude::*;

verus! {

impl RangeContents {
    /// Lays zeros over the range of `one` and sends them, if nothing lies there.
    fn lay_zeros_early<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        one: &PackedTake,
        early: &mut Early,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            goes_on(*old(owner), *old(self), *final(owner), *final(self)),
            r is Ok ==> sent_only(*old(owner), *old(self), *final(owner), *final(self)),
    {
        let ghost (o, c) = (*owner, *self);
        let ghost dev = c.told().dev;
        proof {
            lemma_none_sent(o, c);
        }
        let (takes, span) = (&one.takes, one.span);
        let len = match lies::bytes(&takes.array) {
            Some(len) => len,
            None => return Ok(()),
        };
        if len != span.len || len == 0 || span.at > u64::MAX - len || !lies_whole(
            takes.array.place,
        ) {
            return Ok(());
        }
        match self.map.whole(span.at, span.len) {
            LaidOver::Nothing => {},
            _ => return Ok(()),
        }
        self.wait_for_unwritten(owner, early, Some(len))?;
        let ghost (o1, c1) = (*owner, *self);
        let mut made = Vec::new();
        proof {
            assert(c1.map@ == c.map@);
            assert(prepared(o1.view(), c1, c1.mem(), dev, made@)) by {
                reveal(prepared);
                reveal(made_apart);
            }
            assert(nothing_there(c1.map@, span)) by {
                reveal(nothing_there);
            }
        }
        let gave = zeros(owner, takes, span, &mut made);
        let ghost (o2, said) = (*owner, gave);
        proof {
            assert(goes_on(o1, c1, o2, c1));
            lemma_sent_more((o, c), (o1, c1), (o2, c1));
            if said is Ok {
                let it = made@.last();
                assert(made@ =~= Seq::empty().push(it));
                lemma_step_zeros(o1, c1, Seq::empty(), o2, *takes, it);
                assert(step_kept(o1, c1, Seq::empty(), o2, c1, made@));
                reveal(prepared);
                assert(sent_only(o1, c1, o2, c1));
                lemma_sent_more((o, c), (o1, c1), (o2, c1));
            }
        }
        gave?;
        let it = match made.pop() {
            Some(it) => it,
            None => return Ok(()),
        };
        if it.array.values.len() == 0 {
            return Ok(());
        }
        let mut values: Vec<DeviceValue> = Vec::new();
        let mut k: usize = 0;
        while k < it.array.values.len()
            decreases it.array.values.len() - k,
        {
            values.push(it.array.values[k].1);
            k += 1;
        }
        let ghost bytes = wanted(c1.mem(), dev, span).bytes();
        let ghost laying = Laid::Array(it.array);
        proof {
            assert(made_right(o2.view(), wanted(c1.mem(), dev, span), it) && listed(
                it.array.values@,
            ).disjoint(named(c1.laid@))) by {
                reveal(prepared);
                reveal(made_apart);
            }
            reveal(made_right);
            c1.lemma_mem_there(o1.view(), dev, on_device(dev, span));
            lemma_array_may_lie(o2.view(), dev, c1.laid@, span, it.array, bytes);
            lemma_had_already(c1.told().laid, over_span(o2.view(), dev, span, laying));
        }
        let laid = self.lay(owner, span, Laid::Array(it.array));
        let ghost (o3, c3) = (*owner, *self);
        proof {
            if laid is Ok {
                assert(sent_only(o2, c1, o3, c3)) by {
                    reveal(gave_up);
                    lemma_quiet_none(o2.view().calls, did::<D>());
                }
            }
            assert(goes_on(o2, c1, o3, c3));
            lemma_sent_more((o, c), (o2, c1), (o3, c3));
        }
        laid?;
        while let Some(value) = values.pop()
            invariant
                *self == c3,
                sent_only(o, c, *owner, *self),
                goes_on(o, c, *owner, *self),
                o == *old(owner) && c == *old(self),
            decreases values@.len(),
        {
            let ghost o4 = *owner;
            let gave = owner.send_now(value);
            proof {
                if gave is Ok {
                    lemma_owner_only(o4, *self, *owner);
                } else {
                    reveal(quiet);
                    assert(goes_on(o4, *self, *owner, *self));
                }
                lemma_sent_more((o, c), (o4, *self), (*owner, *self));
            }
            told_after(gave)?;
            early.zeros_went(value, len);
        }
        Ok(())
    }

    /// Waits for zeros on their way: for all of them, or with `room` until so many bytes more are
    /// not too much.
    fn wait_for_unwritten<D: ProgramDriver>(
        &self,
        owner: &mut DeviceOwner<D>,
        early: &mut Early,
        room: Option<u64>,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            self.wf(old(owner).view(), self.told().dev),
        ensures
            goes_on(*old(owner), *self, *final(owner), *self),
            r is Ok ==> sent_only(*old(owner), *self, *final(owner), *self),
    {
        let ghost o = *owner;
        proof {
            lemma_none_sent(o, *self);
        }
        loop
            invariant
                sent_only(o, *self, *owner, *self),
                goes_on(o, *self, *owner, *self),
                o == *old(owner),
            decreases early.zeros_going@.len(),
        {
            if let Some(len) = room {
                if !early.is_too_much_zeros(len) {
                    return Ok(());
                }
            }
            let value = match early.oldest_zeros() {
                Some(value) => value,
                None => return Ok(()),
            };
            let ghost o1 = *owner;
            let gave = owner.copied(value, true);
            proof {
                if gave is Ok {
                    lemma_owner_only(o1, *self, *owner);
                } else {
                    reveal(quiet);
                    assert(goes_on(o1, *self, *owner, *self));
                }
                lemma_sent_more((o, *self), (o1, *self), (*owner, *self));
            }
            // A no means that nothing was sent for it: no launch and no read-back came between,
            // which alone could have shown it otherwise.
            if !told_after(gave)? {
                return Err(CallStopped::lost(words::LOST_ARRAY));
            }
        }
    }

    /// Lays and sends zeros for all that a program takes for good and nobody has written, and waits
    /// until they have come.
    ///
    /// What it promises is the memory: its bytes stay. **That every such range was looked at and
    /// sent, and that all have come, no proof says**: the tests hold it (`seam/tests/early.rs`),
    /// and the planted faults `M-bk-early-zeros-*` and `M-bk-early-ready-before-the-zeros`.
    pub(super) fn lay_unwritten<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        early: &mut Early,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
        ensures
            goes_on(*old(owner), *old(self), *final(owner), *final(self)),
            r is Ok ==> sent_only(*old(owner), *old(self), *final(owner), *final(self)),
    {
        let ghost (o, c) = (*owner, *self);
        proof {
            lemma_none_sent(o, c);
        }
        let n = early.names.len();
        let mut i: usize = 0;
        while i < n
            invariant
                sent_only(o, c, *owner, *self),
                goes_on(o, c, *owner, *self),
                o == *old(owner) && c == *old(self),
            decreases n - i,
        {
            if let Some(one) = early.taken_for_good(i) {
                let ghost (o1, c1) = (*owner, *self);
                let gave = self.lay_zeros_early(owner, &one, early);
                proof {
                    lemma_sent_more((o, c), (o1, c1), (*owner, *self));
                }
                gave?;
            }
            i += 1;
        }
        let ghost (o1, c1) = (*owner, *self);
        let all = self.wait_for_unwritten(owner, early, None);
        proof {
            lemma_sent_more((o, c), (o1, c1), (*owner, *self));
        }
        all
    }
}

} // verus!
