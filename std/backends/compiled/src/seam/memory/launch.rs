//! **From the addresses of a launch to its arrays**: where each argument comes from, where each
//! result goes, and what is asked of the arrays' owner.
#[cfg(verus_keep_ghost)]
use super::super::programs::{all_fit, program_fits};
use super::super::programs::{Call, Loaded};
use super::super::stopped::CallStopped;
use super::{LaidArray, RangeContents, Span};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::{chips_of, is_whole};
#[cfg(verus_keep_ghost)]
use crate::own::did;
#[cfg(verus_keep_ghost)]
use crate::own::view::{went_on_but_values, OwnerView};
use crate::own::{DeviceOwner, StepTicket};
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_ranges::{LaidId, LaunchRanges};
use coral_plan_schema::program::{
    ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
};
#[cfg(verus_keep_ghost)]
use super::given_up::gave_up;
#[cfg(verus_keep_ghost)]
use crate::own::line::lemma_quiet_none;
#[cfg(verus_keep_ghost)]
use fresh::{lemma_calls_grew, lemma_quiet_grew};
#[cfg(verus_keep_ghost)]
use super::settle::sent::StepWas;
#[cfg(verus_keep_ghost)]
use noted::*;
#[cfg(verus_keep_ghost)]
use ranges::all_end;
#[cfg(verus_keep_ghost)]
use spans::arguments_right;
#[cfg(verus_keep_ghost)]
use whole::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;

pub(super) mod deals;
mod early;
pub(super) mod fresh;
pub(super) mod grown;
pub(super) mod kept;
pub(in crate::seam) mod noted;
pub(super) mod ranges;
pub(super) mod request;
pub(super) mod send;
pub(super) mod source;
pub(super) mod sources;
pub(super) mod spans;
pub(super) mod taking;
mod unwritten;
pub(super) mod whole;

verus! {

/// Where an argument comes from.
#[derive(Clone, Copy)]
pub(super) enum Source {
    /// An array that lies over just its range.
    Laid(LaidId),
    /// The array of this place among those that were cut out of the host's copy.
    Cut(LaidId, usize),
    /// Nothing was laid there, so it is zeros: the array of this place among those that the launch
    /// makes.
    Zeros(usize),
}

/// Zeros that a launch made. If the program takes them for good, they lie over their range once the
/// device took the launch. Else nothing is laid there, since the bytes are zeros still, and they go
/// again.
pub(super) struct Made {
    pub(super) span: Span,
    pub(super) donated: bool,
    pub(super) array: LaidArray,
}

/// A launch that the device took.
pub(super) struct Launched {
    /// The range of each argument.
    pub(super) arguments: Vec<Span>,
    /// Where each argument came from.
    pub(super) sources: Vec<Source>,
    /// The range of each result.
    pub(super) results: Vec<Span>,
}

impl RangeContents {
    /// Notes what a launch took and only read, for the next one of the same program. What lies on
    /// the ranges stays as it is.
    fn note(&mut self, program: &Loaded, sources: &[Source])
        ensures
            final(self).told() == old(self).told() && final(self).mem() == old(self).mem(),
            forall|o: OwnerView, dev: DeviceId| #[trigger]
                old(self).wf(o, dev) ==> final(self).wf(o, dev),
    {
        self.laid.note(program.id, program.flats.as_slice(), sources);
        proof {
            assert forall|o: OwnerView, dev: DeviceId| #[trigger] old(self).wf(o, dev) implies {
                self.wf(o, dev)
            } by {
                reveal(RangeContents::wf);
            }
        }
    }

    /// **Sends one execution.** `Refused` is only for a call that changed no byte.
    ///
    /// What the device did is said of each launch that the call is (`launch_of`): it lies right,
    /// and the memory after it is the one before with the results over it.
    pub(in crate::seam) fn launch<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        program: &Loaded,
        call: &Call,
    ) -> (r: Result<StepTicket, CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            program_fits(*program, program.data(), old(owner).view()),
        ensures
            final(owner).wf(),
            final(self).told().map.allocations == old(self).told().map.allocations,
            final(self).told().dev == old(self).told().dev,
            r is Ok ==> final(owner).wf() && final(self).wf(
                final(owner).view(),
                old(self).told().dev,
            ),
            r matches Ok(ticket) ==> forall|of: LaunchOf| #[trigger]
                launch_of(of, *program, *call, old(self).told()) ==> launched(
                    of,
                    MemoryAt { told: old(self).told(), owner: old(owner).view() },
                    MemoryAt { told: final(self).told(), owner: final(owner).view() },
                    ticket.at(),
                    did::<D>(),
                ),
            r matches Err(why) ==> !why.lost_it() ==> {
                &&& final(owner).wf() && final(self).wf(final(owner).view(), old(self).told().dev)
                &&& final(self).told().dev == old(self).told().dev && final(self).mem() == old(
                    self,
                ).mem()
                &&& went_on_but_values(old(owner).view(), final(owner).view(), did::<D>())
            },
            old(owner).view().calls.is_prefix_of(final(owner).view().calls),
    {
        let ghost (o, c) = (*owner, *self);
        proof {
            lemma_quiet_none(o.view().calls, did::<D>());
            lemma_quiet_grew(o, o);
            lemma_launchable(*program, o.view(), o.view());
        }
        proof {
            reveal(program_fits);
        }
        let mut held = LaunchRanges::new(&self.map);
        let (arguments, found) = self.arguments(program, call, &mut held)?;
        let results = self.results(program, call, arguments.as_slice(), &mut held)?;
        proof {
            reveal(launchable);
            reveal(all_fit);
            reveal(arguments_right);
            reveal(all_end);
        }
        let mut made = Vec::new();
        match self.send(owner, program, arguments.as_slice(), found, &mut made) {
            Ok((sent, sources)) => {
                let launch = Launched { arguments, sources, results };
                let ghost (o2, c2, zeros) = (*owner, *self, made@);
                let ghost mut step = LaunchSent {
                    c: c2,
                    launch,
                    made: zeros,
                    was: StepWas { at: call.at@, sent, ..arbitrary() },
                    owner: o2.view(),
                };
                proof {
                    let was = lemma_was_sent(*program, o.view(), c, step, did::<D>());
                    step = LaunchSent { was, ..step };
                }
                let settled = self.settle(owner, program, &launch, made, sent.made.as_slice());
                proof {
                    lemma_calls_grew(o, o2, *owner);
                    if settled is Ok {
                        let before = MemoryAt { told: c.told(), owner: o.view() };
                        let after = MemoryAt { told: self.told(), owner: owner.view() };
                        assert forall|of: LaunchOf| #[trigger]
                            launch_of(of, *program, *call, c.told()) implies launched(
                            of,
                            before,
                            after,
                            sent.ticket.at(),
                            did::<D>(),
                        ) by {
                            lemma_launched(of, *program, *call, before, after, step, did::<D>());
                        }
                    }
                }
                settled?;
                self.note(program, launch.sources.as_slice());
                Ok(sent.ticket)
            },
            Err(why) => {
                if !why.is_lost() {
                    let ghost o1 = *owner;
                    let undone = Self::undo(owner, made.as_slice());
                    proof {
                        lemma_calls_grew(o, o1, *owner);
                        if undone is Ok {
                            self.lemma_undone(
                                o1.view(),
                                owner.view(),
                                c.mem(),
                                c.told().dev,
                                made@,
                            );
                            self.lemma_dev(owner.view(), c.told().dev);
                            reveal(gave_up);
                        }
                    }
                    undone?;
                }
                Err(why)
            },
        }
    }
}

/// Whether chip `chip` has some of the array.
pub(super) fn has_some(array: &ProgramArrayWire, chip: usize) -> (r: bool)
    ensures
        is_whole(array.place) ==> forall|mesh: int|
            chip < mesh ==> r == #[trigger] chips_of(array.place, mesh).contains(chip as int),
{
    match array.place {
        ProgramPlaceWire::OnChip(own) => own as usize == chip,
        ProgramPlaceWire::Whole | ProgramPlaceWire::Cut { .. } => true,
    }
}

/// Whether the result is a new array.
pub(super) fn is_fresh(gives: &ProgramGivesWire) -> (r: bool)
    ensures
        r == (gives.into is Fresh),
{
    matches!(gives.into, ProgramResultWire::Fresh(_))
}

} // verus!
