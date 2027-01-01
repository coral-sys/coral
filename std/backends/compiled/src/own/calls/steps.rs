//! **What a step sends** ([`Calls::submit`]), and a program, a copy or a read-back alone: the calls
//! that give the device something to do. That they end is seen in the file above, and nowhere here.
//!
//! **What the device is given is what the request names.** The arrays that a step takes for good
//! leave their values in the order of the request, and are dealt out in the same order; what it
//! only reads is lent from its value (`arguments`). So the driver's one call more is the program of
//! the request on what the values held (`step_ran`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        non_shorthand_field_patterns,
        reason = "verus! writes each short pattern of a let out in full"
    )
)]
use std::collections::VecDeque;

#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::{donated_of, given, of_kinds};
use coral_backend_compiled_driver::arrays::{ChipArguments, CompiledProgram, ProgramArgument};
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, ExecuteError};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;

#[cfg(verus_keep_ghost)]
use super::super::bytes::all_zero;
use super::super::bytes::{ValueBytes, SharedBytes};
use super::super::decide;
#[cfg(verus_keep_ghost)]
use super::super::decide::may::*;
#[cfg(verus_keep_ghost)]
use super::super::did;
#[cfg(verus_keep_ghost)]
use super::super::held::steps::emptied::{emptied, lemma_lent_stays};
#[cfg(verus_keep_ghost)]
use super::super::held::steps::{hold_theirs, leaving};
use super::super::held::{Contents, OwnerHeld, HeldProgram};
use super::super::ids::{DeviceValue, LoadedProgram, ReadTicket, StepTicket};
#[cfg(verus_keep_ghost)]
use super::super::line::*;
#[cfg(verus_keep_ghost)]
use super::super::read_began;
use super::super::view::*;
use super::super::watch::{Watch, WatchedCall};
use super::super::words::{
    or_end, or_refused, ArrayAsked, OwnerEnd, OwnerError, OwnerRefusal, ReadTaken, SentStep,
    StepRequest,
};
use super::alone::*;
#[cfg(verus_keep_ghost)]
use super::given::*;
#[cfg(verus_keep_ghost)]
use super::{asked, grew, lemma_reads_numbered, lemma_reads_stay, reads_right, stands, undone, view_of};
use super::{Calls, Until};
use vstd::prelude::*;

verus! {

/// The driver refused `call`, which was about this array.
fn refused(call: WatchedCall, array: Option<ArrayAsked>, why: DriverError) -> (r: OwnerError)
    ensures
        r is Refused,
{
    let call = call.name();
    OwnerError::Refused(OwnerRefusal::Driver { call, array, why })
}

/// `call`, which was about this array, came back with an error of the library: the device may have
/// begun, and nobody can speak for it.
fn uncertain(call: WatchedCall, array: Option<ArrayAsked>, why: DriverError) -> (r: OwnerError)
    ensures
        r is Ended,
{
    let call = call.name();
    OwnerError::Ended(OwnerEnd::Uncertain { call, array, why })
}

/// A copy of `array` that did not come about. **Only the driver's own refusal leaves everything as
/// it was**: it stands before any call of the library. An error of the library says nothing of what
/// began.
fn not_copied(call: WatchedCall, array: ArrayAsked, why: CopyNotDone) -> (r: OwnerError)
    ensures
        r is Refused <==> why is Refused,
{
    match why {
        CopyNotDone::Refused(why) => refused(call, Some(array), why),
        CopyNotDone::Uncertain(why) => uncertain(call, Some(array), why),
    }
}

/// A block of zeros of `n` bytes: `none` when it is as long, else a new one that is `none` from now
/// on.
fn zeros_of(none: &mut Option<SharedBytes>, n: u64) -> (r: Result<SharedBytes, OwnerEnd>)
    requires
        only_zeros(*old(none)),
    ensures
        only_zeros(*final(none)),
        r matches Ok(zeros) ==> zeros@ == all_zero(n as nat),
{
    if let Some(zeros) = none {
        if zeros.len() as u64 == n {
            return Ok(zeros.again());
        }
    }
    let zeros = SharedBytes::zeros(n)?;
    *none = Some(zeros.again());
    Ok(zeros)
}

/// The arguments of a step on each chip. `donated` are the arrays that it takes for good, in the
/// order of the request. `v` is the owner before they were taken out.
fn arguments<'a, D: ProgramDriver>(
    held: &'a OwnerHeld<D>,
    request: &StepRequest,
    mut donated: VecDeque<D::Array>,
    v: Ghost<OwnerView>,
) -> (r: Result<Vec<ChipArguments<'a, D::Array>>, OwnerError>)
    requires
        may_send(v@, *request),
        hold_theirs(v@, leaving(v@, *request), donated@),
        held.wf() && held@.programs == v@.programs,
        emptied(v@.values, held@.values, leaving(v@, *request)),
    ensures
        r matches Ok(all) ==> given(all@) == taken_by(v@, *request) && handed(all@) == donated@
            && all@.len() == request.chips@.len(),
        r matches Err(why) ==> why is Ended,
{
    let ghost (w, r, gone) = (v@, *request, donated@);
    let ghost flags = asked_of(w, r).donated;
    proof {
        lemma_as_many(w, r);
        lemma_none_dealt(r, flags, gone);
    }
    let inputs = &or_refused(held.program(request.program))?.signature.inputs;
    let mut all: Vec<ChipArguments<'a, D::Array>> = Vec::with_capacity(request.chips.len());
    let mut chip = 0;
    proof {
        lemma_none_all_right::<D::Array>(w, r);
        assert(all@ =~= Seq::empty());
    }
    while chip < request.chips.len()
        invariant
            chip <= request.chips@.len() && all@.len() == chip,
            r == *request && flags == asked_of(w, r).donated,
            may_send(w, r) && hold_theirs(w, leaving(w, r), gone),
            held.wf() && emptied(w.values, held@.values, leaving(w, r)),
            inputs@.len() == flags.len(),
            forall|i: int| 0 <= i < flags.len() ==> (#[trigger] inputs@[i]).donated == flags[i],
            forall|c: int|
                0 <= c < r.chips@.len() ==> (#[trigger] r.chips@[c]).takes@.len() == flags.len(),
            all_right(w, r, all@),
            dealt_to(r, flags, (chip as int, 0), gone, handed(all@), donated@),
        decreases request.chips@.len() - chip,
    {
        let takes = &request.chips[chip].takes;
        let mut arguments: Vec<ProgramArgument<'a, D::Array>> = Vec::with_capacity(takes.len());
        let mut at = 0;
        let ghost before = handed(all@);
        proof {
            lemma_none_right::<D::Array>(w, r.chips@[chip as int]);
            assert(arguments@ =~= Seq::empty());
            assert(before + donated_of(arguments@) =~= before);
        }
        while at < takes.len() && at < inputs.len()
            invariant
                chip < request.chips@.len() && all@.len() == chip,
                r == *request && flags == asked_of(w, r).donated,
                *takes == r.chips@[chip as int].takes && takes@.len() == flags.len(),
                may_send(w, r) && hold_theirs(w, leaving(w, r), gone),
                held.wf() && emptied(w.values, held@.values, leaving(w, r)),
                inputs@.len() == flags.len(),
                forall|i: int| 0 <= i < flags.len() ==> (#[trigger] inputs@[i]).donated == flags[i],
                at <= takes@.len() && arguments@.len() == at,
                before == handed(all@),
                chip_right(w, r.chips@[chip as int], arguments@),
                dealt_to(
                    r,
                    flags,
                    (chip as int, at as int),
                    gone,
                    before + donated_of(arguments@),
                    donated@,
                ),
            decreases takes@.len() - at,
        {
            let ghost place = (chip as int, at as int);
            let ghost (some, left) = (arguments@, donated@);
            let ghost dealt = before + donated_of(some);
            assert(inputs@[at as int].donated == flags[at as int]);
            let argument = if inputs[at].donated {
                proof {
                    lemma_one_dealt(w, r, flags, place, gone, dealt, left);
                }
                match donated.pop_front() {
                    Some(array) => ProgramArgument::Donated(array),
                    None => return Err(no_array()),
                }
            } else {
                proof {
                    lemma_one_lent(r, flags, place, gone, dealt, left);
                    lemma_lent_stays(w, held@.values, r, chip as int, at as int);
                    lemma_argument(w, r, chip as int, at as int);
                }
                match &or_refused(held.value(takes[at]))?.contents {
                    Contents::Device { array, .. } => ProgramArgument::Borrowed(array),
                    Contents::Nothing | Contents::Host(_) => return Err(no_array()),
                }
            };
            proof {
                lemma_chip_goes_on(w, r.chips@[chip as int], some, argument);
                lemma_one_more_argument(some, argument);
                assert(argument is Donated ==> dealt.push(argument->Donated_0) =~= before
                    + donated_of(some).push(argument->Donated_0));
            }
            arguments.push(argument);
            at += 1;
        }
        proof {
            lemma_chip_dealt(
                r,
                flags,
                chip as int,
                gone,
                before + donated_of(arguments@),
                donated@,
            );
        }
        let own = ChipArguments { arguments };
        proof {
            lemma_all_goes_on(w, r, all@, own);
            lemma_one_more_chip(all@, own);
        }
        all.push(own);
        chip += 1;
    }
    proof {
        lemma_all_dealt(w, r, flags, gone, handed(all@), donated@);
        lemma_given(w, r, all@);
    }
    Ok(all)
}

fn no_array() -> (r: OwnerError)
    ensures
        r is Ended,
{
    OwnerError::Ended(OwnerEnd::StateWrong("an argument has no array"))
}

/// What was not done behind calls that ran nothing was not done as a whole.
proof fn lemma_undone_later<D: ProgramDriver, W: Watch>(
    a: (Calls<D, W>, OwnerHeld<D>),
    b: (Calls<D, W>, OwnerHeld<D>),
    c: (Calls<D, W>, OwnerHeld<D>),
    why: OwnerError,
)
    requires
        went_on(view_of(a.0, a.1), view_of(b.0, b.1), did::<D>()),
        undone(b.0, b.1, c.0, c.1, why),
    ensures
        undone(a.0, a.1, c.0, c.1, why),
{
    let (first, mid, last) = (a.0.driver.calls(), b.0.driver.calls(), c.0.driver.calls());
    match why {
        OwnerError::Refused(_) => {
            lemma_quiet_joins(first, mid, last, did::<D>());
        },
        OwnerError::Ended(_) => {
            lemma_quiet_grew(first, mid, did::<D>());
            assert(first.is_prefix_of(last));
        },
    }
}

/// Calls that ran nothing only made the list longer.
proof fn lemma_quiet_grew(
    calls: Seq<CallMade>,
    more: Seq<CallMade>,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        quiet(calls, more, file_did),
    ensures
        calls.is_prefix_of(more),
{
    reveal(quiet);
}

/// `none` is a block of zeros, if it is there.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
spec fn only_zeros(none: Option<SharedBytes>) -> bool {
    none matches Some(zeros) ==> zeros@ == all_zero(zeros@.len())
}

impl<D: ProgramDriver, W: Watch> Calls<D, W> {
    /// Brings a value to its chip, unless it is there.
    pub(in crate::own) fn bring(&mut self, held: &mut OwnerHeld<D>, value: DeviceValue) -> (r:
        Result<(), OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> {
                let v = view_of(*old(self), *old(held));
                &&& stands(*final(self), *final(held))
                &&& went_on(v, view_of(*final(self), *final(held)), did::<D>())
                &&& v.values.contains_key(value) && v.values[value].bytes is Some
            },
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        let ghost (c, h) = (*self, *held);
        proof {
            lemma_quiet_none(c.driver.calls(), did::<D>());
        }
        if or_refused(decide::on_chip(held, value))? {
            let mut none: Option<SharedBytes> = None;
            self.send(held, value, &mut none)?;
        }
        let ghost (c1, h1) = (*self, *held);
        match self.copies_over(held, &Until::Now) {
            Ok(_) => {
                proof {
                    lemma_quiet_joins(
                        c.driver.calls(),
                        c1.driver.calls(),
                        self.driver.calls(),
                        did::<D>(),
                    );
                }
                Ok(())
            },
            Err(why) => {
                let why = OwnerError::Ended(why);
                proof {
                    lemma_undone_later((c, h), (c1, h1), (*self, *held), why);
                }
                Err(why)
            },
        }
    }

    /// Sends the host bytes of a value. A refusal leaves it with the contents that it had. `none`
    /// is a block of zeros that was made for another value of the same request.
    fn send(
        &mut self,
        held: &mut OwnerHeld<D>,
        value: DeviceValue,
        none: &mut Option<SharedBytes>,
    ) -> (r: Result<(), OwnerError>)
        requires
            stands(*old(self), *old(held)),
            only_zeros(*old(none)),
        ensures
            only_zeros(*final(none)),
            r is Ok ==> {
                let v = view_of(*old(self), *old(held));
                &&& stands(*final(self), *final(held))
                &&& went_on(v, view_of(*final(self), *final(held)), did::<D>())
                &&& v.values.contains_key(value) && v.values[value].bytes is Some
            },
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        let ghost (c, h) = (*self, *held);
        let ghost calls = c.driver.calls();
        proof {
            lemma_quiet_none(calls, did::<D>());
            assert(calls.is_prefix_of(calls));
        }
        let of = or_refused(held.value(value))?;
        let Contents::Host(host) = &of.contents else {
            return Err(OwnerError::Ended(OwnerEnd::StateWrong("no host bytes to send")));
        };
        let bytes = match host {
            ValueBytes::These(bytes) => bytes.again(),
            ValueBytes::Zeros => or_end(zeros_of(none, of.bytes))?,
        };
        let inside = self.watch.enter(WatchedCall::ToDevice);
        let gave = self.driver.to_device(of.chip, bytes.handed(), &of.of);
        assert(calls.is_prefix_of(self.driver.calls()));
        or_end(self.came_back(WatchedCall::ToDevice, inside))?;
        match gave {
            Ok((array, comes)) => {
                let host = host.again();
                let ghost sent = CallMade::Sent { array: array.holds() };
                or_end(held.arrived(value, array, host, comes))?;
                proof {
                    lemma_copy_began(calls, h@.line, array.holds());
                    lemma_reads_stay(calls, calls.push(sent), h@, held@);
                    lemma_quiet_push(calls, sent, did::<D>());
                }
                Ok(())
            },
            Err(why) => {
                let array = ArrayAsked { chip: of.chip, bytes: of.bytes };
                Err(not_copied(WatchedCall::ToDevice, array, why))
            },
        }
    }

    /// Decides one step, brings its host bytes to their chips, takes note of the copies that have
    /// come, and sends it.
    pub(in crate::own) fn submit(&mut self, held: &mut OwnerHeld<D>, request: &StepRequest) -> (r:
        Result<SentStep, OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r matches Ok(sent) ==> {
                let v = view_of(*old(self), *old(held));
                &&& stands(*final(self), *final(held))
                &&& 0 <= request.program.place() < v.programs.len()
                &&& request.chips@.len() == v.chips
                &&& step_ran(v, view_of(*final(self), *final(held)), *request, sent, did::<D>())
            },
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        let ghost (c, h) = (*self, *held);
        let ghost v = view_of(c, h);
        proof {
            lemma_quiet_none(c.driver.calls(), did::<D>());
        }
        let first = or_refused(decide::step(held, request))?;
        assert(may_send(h@.owner(true, c.driver.calls()), *request));
        // One block of zeros serves every value of its length.
        let mut none: Option<SharedBytes> = None;
        let mut i = 0;
        while i < first.len()
            invariant
                i <= first@.len(),
                only_zeros(none),
                stands(*self, *held),
                c == *old(self) && h == *old(held),
                v == view_of(c, h),
                went_on(v, view_of(*self, *held), did::<D>()),
                may_send(v, *request),
            decreases first@.len() - i,
        {
            let ghost (c1, h1) = (*self, *held);
            match self.send(held, first[i], &mut none) {
                Ok(()) => {
                    proof {
                        lemma_quiet_joins(
                            c.driver.calls(),
                            c1.driver.calls(),
                            self.driver.calls(),
                            did::<D>(),
                        );
                    }
                },
                Err(why) => {
                    proof {
                        lemma_undone_later((c, h), (c1, h1), (*self, *held), why);
                    }
                    return Err(why);
                },
            }
            i += 1;
        }
        let ghost (c0, h0) = (*self, *held);
        match self.copies_over(held, &Until::Now) {
            Ok(_) => {},
            Err(why) => {
                let why = OwnerError::Ended(why);
                proof {
                    lemma_undone_later((c, h), (c0, h0), (*self, *held), why);
                }
                return Err(why);
            },
        }
        let ghost (c1, h1) = (*self, *held);
        let ghost v1 = view_of(c1, h1);
        proof {
            lemma_quiet_joins(c.driver.calls(), c0.driver.calls(), c1.driver.calls(), did::<D>());
        }
        proof {
            lemma_may_send_stays(v, v1, *request);
            lemma_as_many(v, *request);
        }
        let gave = self.execute(held, request);
        let ghost said = gave;
        proof {
            match said {
                Ok(sent) => {
                    lemma_step_ran_later(v, v1, view_of(*self, *held), *request, sent, did::<D>());
                },
                Err(why) => {
                    lemma_undone_later((c, h), (c1, h1), (*self, *held), why);
                },
            }
        }
        gave
    }

    /// Sends a step that was decided, once its host bytes are on their chips.
    fn execute(&mut self, held: &mut OwnerHeld<D>, request: &StepRequest) -> (r: Result<
        SentStep,
        OwnerError,
    >)
        requires
            stands(*old(self), *old(held)),
            may_send(view_of(*old(self), *old(held)), *request),
        ensures
            r matches Ok(sent) ==> stands(*final(self), *final(held)) && step_ran(
                view_of(*old(self), *old(held)),
                view_of(*final(self), *final(held)),
                *request,
                sent,
                did::<D>(),
            ),
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        let ghost (c, h) = (*self, *held);
        let ghost (v, calls) = (view_of(c, h), c.driver.calls());
        proof {
            lemma_quiet_none(calls, did::<D>());
            lemma_as_many(v, *request);
        }
        let ghost had = held.own_copy();
        let taken = or_end(held.take_donated(request, Ghost(v)))?;
        let inputs = arguments(held, request, taken.arrays, Ghost(v))?;
        let ghost all = inputs@;
        let program = or_refused(held.program(request.program))?;
        let inside = self.watch.enter(WatchedCall::Execute);
        let gave = self.driver.execute(&program.loaded, inputs);
        assert(calls.is_prefix_of(self.driver.calls()));
        or_end(self.came_back(WatchedCall::Execute, inside))?;
        match gave {
            Ok(execution) => {
                let ghost ran = RanLists {
                    takes: given(all),
                    gives: arrays::gave(execution.outputs@),
                };
                let ghost now = self.driver.calls();
                let (number, made) = or_end(
                    held.sent(
                        request,
                        execution.outputs,
                        execution.done,
                        Ghost(v),
                        Ghost(now.len() as int),
                    ),
                )?;
                let ticket = StepTicket { number };
                let sent = SentStep { ticket, made };
                proof {
                    let call = CallMade::RanFile { file: asked_of(v, *request).file, ran };
                    lemma_began(calls, h@.line, call);
                    lemma_reads_stay(calls, now, h@, h@);
                    lemma_reads_numbered(now, h@, held@);
                    sent.ticket.lemma_at();
                    assert(ran.gives.len() == request.chips@.len()) by {
                        reveal(of_kinds);
                    }
                    let v2 = view_of(*self, *held);
                    assert(v2.values == held@.values);
                    assert(step_done(v, v2, *request, made@, ran.gives));
                    lemma_step_ran(v, v2, *request, sent, ran, did::<D>());
                }
                Ok(sent)
            },
            Err(ExecuteError::Refused { why, donated }) => {
                proof {
                    lemma_came_back(all, donated@);
                }
                or_end(
                    held.give_back(
                        taken.was,
                        donated,
                        Ghost(v),
                        Ghost(leaving(v, *request)),
                        Ghost(had),
                    ),
                )?;
                proof {
                    lemma_reads_stay(calls, calls, h@, held@);
                }
                Err(refused(WatchedCall::Execute, None, why))
            },
            Err(ExecuteError::Uncertain(why)) => Err(uncertain(WatchedCall::Execute, None, why)),
        }
    }

    /// Loads a program. The owner keeps the signature that it was loaded by.
    pub(in crate::own) fn load(
        &mut self,
        held: &mut OwnerHeld<D>,
        compiled: &CompiledProgram,
    ) -> (r: Result<LoadedProgram, OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r matches Ok(p) ==> {
                let v = view_of(*old(self), *old(held));
                &&& stands(*final(self), *final(held))
                &&& p.place() == v.programs.len()
                &&& loaded_one(
                    v,
                    view_of(*final(self), *final(held)),
                    spec_sha256(compiled.bytes@),
                    compiled.signature,
                )
            },
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
        }
        let program = or_refused(held.next_program())?;
        let inside = self.watch.enter(WatchedCall::Load);
        let gave = self.driver.load(compiled);
        or_end(self.came_back(WatchedCall::Load, inside))?;
        match gave {
            Ok(loaded) => {
                let signature = signature_again(&compiled.signature);
                held.add_program(HeldProgram { loaded, signature });
                proof {
                    let calls = self.driver.calls();
                    lemma_reads_stay(calls, calls, old(held)@, held@);
                }
                Ok(program)
            },
            Err(why) => Err(refused(WatchedCall::Load, None, why)),
        }
    }

    /// Begins a read-back of a value, which is brought to its chip before.
    pub(in crate::own) fn read(&mut self, held: &mut OwnerHeld<D>, value: DeviceValue) -> (r:
        Result<ReadTicket, OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r matches Ok(t) ==> stands(*final(self), *final(held)) && read_began(
                view_of(*old(self), *old(held)),
                view_of(*final(self), *final(held)),
                value,
                t.at(),
                did::<D>(),
            ),
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        let ghost (c, h) = (*self, *held);
        self.bring(held, value)?;
        let ghost (c1, h1) = (*self, *held);
        let ghost calls = c1.driver.calls();
        let of = or_refused(held.value(value))?;
        let Contents::Device { array, .. } = &of.contents else {
            proof {
                lemma_quiet_grew(c.driver.calls(), calls, did::<D>());
            }
            return Err(OwnerError::Ended(OwnerEnd::StateWrong("nothing to read")));
        };
        let bytes = of.bytes;
        let ghost was = array.holds();
        let inside = self.watch.enter(WatchedCall::Read);
        let gave = self.driver.read(array);
        assert(calls.is_prefix_of(self.driver.calls()));
        proof {
            lemma_quiet_grew(c.driver.calls(), calls, did::<D>());
        }
        or_end(self.came_back(WatchedCall::Read, inside))?;
        match gave {
            Ok((reading, event)) => {
                let ghost now = self.driver.calls();
                let number = or_end(held.reading(bytes, reading, event, Ghost(now.len() as int)))?;
                let ticket = ReadTicket { number };
                proof {
                    let call = CallMade::Read { array: was };
                    lemma_began(calls, h1@.line, call);
                    lemma_no_such_read(calls, h1@, number as nat);
                    lemma_one_more_read(calls, call, h1@, held@, held@.reads.last());
                    ticket.lemma_at();
                    assert(now.drop_last() =~= calls);
                    reveal(read_began);
                }
                Ok(ticket)
            },
            Err(why) => {
                let array = ArrayAsked { chip: of.chip, bytes };
                Err(not_copied(WatchedCall::Read, array, why))
            },
        }
    }

    /// The bytes of a read-back, once its end and all before it were seen.
    pub(in crate::own) fn take(&mut self, held: &mut OwnerHeld<D>, read: ReadTicket) -> (r: Result<
        ReadTaken,
        OwnerError,
    >)
        requires
            stands(*old(self), *old(held)),
        ensures
            r matches Ok(ReadTaken::Running(t)) ==> t.at() == read.at() && stands(
                *final(self),
                *final(held),
            ) && went_on(
                view_of(*old(self), *old(held)),
                view_of(*final(self), *final(held)),
                did::<D>(),
            ),
            r matches Ok(ReadTaken::Bytes(b)) ==> stands(*final(self), *final(held)) && bytes_taken(
                view_of(*old(self), *old(held)),
                view_of(*final(self), *final(held)),
                read.at(),
                b@,
                did::<D>(),
            ),
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        let ghost (c, h) = (*self, *held);
        proof {
            lemma_quiet_none(c.driver.calls(), did::<D>());
            read.lemma_at();
        }
        let at = or_refused(held.read_at(read.number))?;
        let ghost n = read.number as nat;
        proof {
            assert(h@.line.line.contains_key(n)) by {
                reveal(reads_right);
                assert(h@.reads[at as int].number == n);
            }
        }
        if !or_end(self.ready(held, read.number))? {
            return Ok(ReadTaken::Running(read));
        }
        let ghost (calls, h1) = (self.driver.calls(), held@);
        let Some(over) = held.take_read(at) else {
            return Err(OwnerError::Refused(OwnerRefusal::NoSuchRead));
        };
        proof {
            lemma_read_over(calls, h1, at as int);
            lemma_reads_fewer(calls, h1, held@, at as int);
        }
        let inside = self.watch.enter(WatchedCall::Bytes);
        let gave = self.driver.bytes(over.reading);
        or_end(self.came_back(WatchedCall::Bytes, inside))?;
        match gave {
            Ok(bytes) => {
                if bytes.len() as u64 != over.bytes {
                    let other = "another number of bytes than a value has";
                    return Err(OwnerError::Ended(OwnerEnd::WrongAnswer(other)));
                }
                proof {
                    lemma_quiet_grew(c.driver.calls(), calls, did::<D>());
                    let k = h1.reads[at as int].call;
                    assert(0 <= k < c.driver.calls().len()) by {
                        reveal(reads_right);
                        assert(h@.reads[at as int] == h1.reads[at as int]);
                    }
                    assert(c.driver.calls()[k] == calls[k]);
                    reveal(bytes_taken);
                }
                Ok(ReadTaken::Bytes(bytes))
            },
            Err(why) => Err(OwnerError::Ended(OwnerEnd::ReadFailed(why))),
        }
    }
}

} // verus!
