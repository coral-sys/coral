//! **The calls of the driver** ([`Calls`]), each under the watch, and what is done of several.
//! An error here is a refusal, after which all is as it was, or an end.
//!
//! **One invariant ties what is held to the driver's list** (`stands`): each call that gave the
//! device something to do has ended by the driver's word, or stands in the line, or is a copy that
//! is waited for (`line::line_right`). An end is seen at the front of the line alone (`over_to`),
//! so a yes for number `n` is one for all that the driver got before `n` was given.
use std::time::Duration;

use coral_backend_compiled_driver::arrays::Waited;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::driver::saw_end;
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_driver::refusal::DriverError;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::at_rest;

#[cfg(verus_keep_ghost)]
use super::bytes::all_zero;
use super::bytes::{ValueBytes, SharedBytes};
use super::decide;
#[cfg(verus_keep_ghost)]
use super::{did, with_value};
#[cfg(verus_keep_ghost)]
use super::held::state::HeldView;
use super::held::{RunBegun, Contents, OwnerHeld, What};
use super::ids::{DeviceValue, ReadTicket};
#[cfg(verus_keep_ghost)]
use super::line::*;
#[cfg(verus_keep_ghost)]
use super::view::*;
use super::watch::{Watch, WatchedCall};
use super::words::{or_end, or_refused, OwnerEnd, OwnerError, Unended};
use vstd::prelude::*;

pub(super) mod alone;
mod arrive;
pub(super) mod given;
mod steps;

verus! {

/// How long to ask for an end.
pub(super) enum Until<M> {
    /// Not at all: what is not over now is not over.
    Now,
    /// Until this time.
    Then(M),
}

/// The driver, beside its watch.
pub(super) struct Calls<D, W> {
    pub driver: D,
    pub watch: W,
    /// How long one request waits at most.
    pub wait: Duration,
}

/// The answer to a wait.
pub(super) fn waited(over: bool) -> (r: Waited)
    ensures
        r is Done <==> over,
{
    if over {
        Waited::Done
    } else {
        Waited::Late
    }
}

/// A live owner, from its two parts.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn view_of<D: ProgramDriver, W: Watch>(
    c: Calls<D, W>,
    h: OwnerHeld<D>,
) -> OwnerView {
    h@.owner(true, c.driver.calls())
}

/// Each read-back whose bytes nobody took is a read of the driver's list, and its number stands
/// right behind that call.
#[verifier::opaque]
pub(super) open spec fn reads_right(calls: Seq<CallMade>, h: HeldView) -> bool {
    forall|j: int|
        0 <= j < h.reads.len() ==> {
            let r = #[trigger] h.reads[j];
            &&& 0 <= r.call < calls.len() && calls[r.call] is Read
            &&& h.line.line.contains_key(r.number) && h.line.line[r.number] == r.call + 1
        }
}

/// **What is held is right by the calls of the driver.**
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn stands<D: ProgramDriver, W: Watch>(
    c: Calls<D, W>,
    h: OwnerHeld<D>,
) -> bool {
    &&& h.wf() && h@.device == c.driver.device() && h@.chips == c.driver.chip_count()
    &&& line_right(c.driver.calls(), h@.line)
    &&& reads_right(c.driver.calls(), h@)
}

/// What is held is the same but for what was seen to end.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn but_for_ends(h: HeldView, h2: HeldView) -> bool {
    h2 == (HeldView {
        line: LineView {
            begun: h2.line.begun,
            copies: h2.line.copies,
            brought: h2.line.brought,
            ..h.line
        },
        ..h
    })
}

/// **Only ends were asked for.**
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn asked<D: ProgramDriver, W: Watch>(
    c: Calls<D, W>,
    h: OwnerHeld<D>,
    c2: Calls<D, W>,
    h2: OwnerHeld<D>,
) -> bool {
    &&& stands(c2, h2)
    &&& quiet(c.driver.calls(), c2.driver.calls(), did::<D>())
    &&& but_for_ends(h@, h2@)
}

/// The list grew, and nobody says more: what is left of an end.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn grew<D: ProgramDriver, W: Watch>(c: Calls<D, W>, c2: Calls<D, W>) -> bool {
    c.driver.calls().is_prefix_of(c2.driver.calls())
}

/// **A call that was not done.** Refused: only host bytes may have gone to their chips, and ends
/// may have been seen. Ended: the list only grew.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn undone<D: ProgramDriver, W: Watch>(
    c: Calls<D, W>,
    h: OwnerHeld<D>,
    c2: Calls<D, W>,
    h2: OwnerHeld<D>,
    why: OwnerError,
) -> bool {
    match why {
        OwnerError::Refused(_) => stands(c2, h2) && went_on(
            view_of(c, h),
            view_of(c2, h2),
            did::<D>(),
        ),
        OwnerError::Ended(_) => grew(c, c2),
    }
}

/// Value `x` has the bytes `bytes`, and nothing else is another.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): what a value holds
pub(super) open spec fn filled(
    v: OwnerView,
    v2: OwnerView,
    x: DeviceValue,
    bytes: Seq<u8>,
) -> bool {
    &&& v.values.contains_key(x) && bytes.len() == size_of(v.values[x].kind)
    &&& v2 == with_value(v, x, ValueView { bytes: Some(bytes), ..v.values[x] })
}

/// The driver is the same one, and got no call that it writes down.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(super) open spec fn same_driver<D: ProgramDriver, W: Watch>(
    c: Calls<D, W>,
    c2: Calls<D, W>,
) -> bool {
    &&& c2.driver.calls() == c.driver.calls()
    &&& c2.driver.device() == c.driver.device() && c2.driver.chip_count() == c.driver.chip_count()
}

/// The reads stay right when the list grows.
pub(super) proof fn lemma_reads_stay(
    calls: Seq<CallMade>,
    more: Seq<CallMade>,
    h: HeldView,
    h2: HeldView,
)
    requires
        reads_right(calls, h),
        calls.is_prefix_of(more),
        h2.reads == h.reads && h2.line.line == h.line.line,
    ensures
        reads_right(more, h2),
{
    reveal(reads_right);
    assert forall|j: int| 0 <= j < h2.reads.len() implies {
        let r = #[trigger] h2.reads[j];
        &&& 0 <= r.call < more.len() && more[r.call] is Read
        &&& h2.line.line.contains_key(r.number) && h2.line.line[r.number] == r.call + 1
    } by {
        let r = h.reads[j];
        assert(more[r.call] == calls[r.call]);
    }
}

/// A number that was given to a call with nothing to run leaves the reads right.
pub(super) proof fn lemma_reads_numbered(calls: Seq<CallMade>, h: HeldView, h2: HeldView)
    requires
        reads_right(calls, h),
        !h.line.line.contains_key(h.line.last + 1),
        h2.reads == h.reads,
        h2.line.line == h.line.line.insert(h.line.last + 1, calls.len() as int),
    ensures
        reads_right(calls, h2),
{
    reveal(reads_right);
    assert forall|j: int| 0 <= j < h2.reads.len() implies {
        let r = #[trigger] h2.reads[j];
        &&& 0 <= r.call < calls.len() && calls[r.call] is Read
        &&& h2.line.line.contains_key(r.number) && h2.line.line[r.number] == r.call + 1
    } by {
        let r = h.reads[j];
        assert(h.line.line.contains_key(r.number));
    }
}

/// A list that grew twice grew.
proof fn lemma_prefix_joins(a: Seq<CallMade>, b: Seq<CallMade>, c: Seq<CallMade>)
    ensures
        a.is_prefix_of(b) && b.is_prefix_of(c) ==> a.is_prefix_of(c),
{
    if a.is_prefix_of(b) && b.is_prefix_of(c) {
        assert forall|i: int| 0 <= i < a.len() implies a[i] == #[trigger] c[i] by {
            assert(a[i] == b[i]);
        }
    }
}

/// An end that the driver saw ran nothing, in the owner's own words of what the file did.
proof fn lemma_end_quiet<D: ProgramDriver>(
    first: Seq<CallMade>,
    calls: Seq<CallMade>,
    more: Seq<CallMade>,
    call: int,
)
    requires
        quiet(first, calls, did::<D>()),
        saw_end(calls, more, call, did::<D>()),
    ensures
        quiet(first, more, did::<D>()),
        calls.is_prefix_of(more) && first.is_prefix_of(more),
        more == calls.push(CallMade::Ended { call }),
{
    reveal(quiet);
    lemma_quiet_push(calls, CallMade::Ended { call }, did::<D>());
    lemma_quiet_joins(first, calls, more, did::<D>());
}

/// Each call of the driver stands between [`Watch::enter`] and [`came_back`](Self::came_back). One
/// that comes back late is no answer any more.
impl<D: ProgramDriver, W: Watch> Calls<D, W> {
    /// `call`, which `inside` stands for, came back. An end when it was late.
    fn came_back(&self, call: WatchedCall, inside: W::Inside) -> Result<(), OwnerEnd> {
        if self.watch.leave(inside) {
            Err(OwnerEnd::CallLate(call.name()))
        } else {
            Ok(())
        }
    }

    /// The owner's limit for one request, from now on.
    fn limit(&self) -> Until<W::Moment> {
        Until::Then(self.watch.after(self.wait))
    }

    /// Whether `event` is over. The inner error is its failure.
    fn event_over(&mut self, event: &D::Event, until: &Until<W::Moment>) -> (r: Result<
        Result<bool, DriverError>,
        OwnerEnd,
    >)
        requires
            D::made_by(event) == old(self).driver.device(),
        ensures
            final(self).driver.device() == old(self).driver.device(),
            final(self).driver.chip_count() == old(self).driver.chip_count(),
            r matches Ok(Ok(true)) ==> saw_end(
                old(self).driver.calls(),
                final(self).driver.calls(),
                D::call_of(event),
                did::<D>(),
            ),
            r is Ok && !(r matches Ok(Ok(true))) ==> final(self).driver.calls() == old(
                self,
            ).driver.calls(),
            grew(*old(self), *final(self)),
    {
        match until {
            Until::Now => {
                let inside = self.watch.enter(WatchedCall::Ready);
                let gave = self.driver.ready(event);
                self.came_back(WatchedCall::Ready, inside)?;
                Ok(gave)
            },
            Until::Then(then) => {
                let left = self.watch.left(then);
                let inside = self.watch.enter(WatchedCall::Wait);
                let gave = self.driver.wait(event, left);
                self.came_back(WatchedCall::Wait, inside)?;
                match gave {
                    Ok(Waited::Done) => Ok(Ok(true)),
                    Ok(Waited::Late) => Ok(Ok(false)),
                    Err(why) => Ok(Err(why)),
                }
            },
        }
    }

    /// Whether what was begun is over. An end when it failed.
    fn over(&mut self, begun: &RunBegun<D>, until: &Until<W::Moment>) -> (r: Result<bool, OwnerEnd>)
        requires
            D::made_by(&begun.event) == old(self).driver.device(),
        ensures
            final(self).driver.device() == old(self).driver.device(),
            final(self).driver.chip_count() == old(self).driver.chip_count(),
            r matches Ok(true) ==> saw_end(
                old(self).driver.calls(),
                final(self).driver.calls(),
                D::call_of(&begun.event),
                did::<D>(),
            ),
            r matches Ok(false) ==> final(self).driver.calls() == old(self).driver.calls(),
            grew(*old(self), *final(self)),
    {
        match self.event_over(&begun.event, until)? {
            Ok(over) => Ok(over),
            Err(why) => match begun.what {
                What::Step { .. } => Err(OwnerEnd::StepFailed(why)),
                What::Read => Err(OwnerEnd::ReadFailed(why)),
            },
        }
    }

    /// Whether every copy to a chip is over, and well. The ones that are seen over are forgotten.
    fn copies_over(&mut self, held: &mut OwnerHeld<D>, until: &Until<W::Moment>) -> (r: Result<
        bool,
        OwnerEnd,
    >)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held))
                && final(held)@.line.begun == old(held)@.line.begun,
            r matches Ok(true) ==> final(held)@.line.copies.len() == 0,
            grew(*old(self), *final(self)),
    {
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
        }
        while let Some(first) = held.first_copy()
            invariant
                asked(*old(self), *old(held), *self, *held),
                held@.line.begun == old(held)@.line.begun,
                grew(*old(self), *self),
            ensures
                held@.line.copies.len() == 0,
            decreases held@.line.copies.len(),
        {
            let ghost (calls, h) = (self.driver.calls(), held@);
            match self.event_over(first, until)? {
                Ok(true) => {},
                Ok(false) => return Ok(false),
                Err(why) => return Err(OwnerEnd::CopyFailed { array: held.first_asked(), why }),
            }
            held.copy_over();
            let arrays = held.free_after_copies();
            proof {
                lemma_end_quiet::<D>(
                    old(self).driver.calls(),
                    calls,
                    self.driver.calls(),
                    h.line.copies[0],
                );
                lemma_copy_over(calls, h.line);
                lemma_reads_stay(calls, self.driver.calls(), h, held@);
            }
            self.free_all(arrays)?;
        }
        Ok(true)
    }

    /// Frees one array. Gives the driver's own word.
    fn free_one(&mut self, array: D::Array) -> (r: Result<Result<(), DriverError>, OwnerEnd>)
        ensures
            same_driver(*old(self), *final(self)),
    {
        let inside = self.watch.enter(WatchedCall::Free);
        let gave = self.driver.free(array);
        self.came_back(WatchedCall::Free, inside)?;
        Ok(gave)
    }

    fn free(&mut self, array: D::Array) -> (r: Result<(), OwnerEnd>)
        ensures
            same_driver(*old(self), *final(self)),
    {
        match self.free_one(array)? {
            Ok(()) => Ok(()),
            Err(why) => Err(OwnerEnd::FreeFailed(why)),
        }
    }

    /// Frees these, in their order.
    fn free_all(&mut self, arrays: Vec<D::Array>) -> (r: Result<(), OwnerEnd>)
        ensures
            same_driver(*old(self), *final(self)),
    {
        for array in arrays
            invariant
                same_driver(*old(self), *self),
        {
            self.free(array)?;
        }
        Ok(())
    }

    /// **Whether number `upto` and all before it are over, and well**: the one place where an end
    /// is seen. The device may end them in another order, and it is said in theirs all the same. A
    /// failure of an earlier one is an answer about a later one too. What only a step used is freed
    /// after it.
    fn over_to(&mut self, held: &mut OwnerHeld<D>, upto: u64, until: &Until<W::Moment>) -> (r:
        Result<bool, OwnerEnd>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held))
                && final(held)@.line.copies == old(held)@.line.copies,
            r matches Ok(true) ==> {
                let l = final(held)@.line;
                l.begun.len() == 0 || l.begun[0].number > upto
            },
            r matches Ok(true) && old(held)@.line.line.contains_key(upto as nat) ==> ended_below(
                final(self).driver.calls(),
                old(held)@.line.line[upto as nat],
            ),
            grew(*old(self), *final(self)),
    {
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
        }
        while let Some(first) = held.first_to(upto)
            invariant
                asked(*old(self), *old(held), *self, *held),
                held@.line.copies == old(held)@.line.copies,
                grew(*old(self), *self),
            ensures
                held@.line.begun.len() == 0 || held@.line.begun[0].number > upto,
            decreases held@.line.begun.len(),
        {
            let ghost (calls, h) = (self.driver.calls(), held@);
            if !self.over(first, until)? {
                return Ok(false);
            }
            let arrays = held.first_over();
            proof {
                let call = h.line.begun[0].call;
                lemma_end_quiet::<D>(old(self).driver.calls(), calls, self.driver.calls(), call);
                lemma_front_over(calls, h.line);
                lemma_reads_stay(calls, self.driver.calls(), h, held@);
            }
            self.free_all(arrays)?;
        }
        proof {
            if held@.line.line.contains_key(upto as nat) {
                lemma_front_tells(self.driver.calls(), held@.line, upto as nat);
            }
        }
        Ok(true)
    }

    /// [`over_to`](Self::over_to). If so, it looks at the copies to the chips too: the bytes of
    /// those that are over need not stay on the host until the next step is sent. A copy that
    /// failed ends the owner, as wherever it is seen.
    fn over_with_copies(
        &mut self,
        held: &mut OwnerHeld<D>,
        number: u64,
        until: &Until<W::Moment>,
    ) -> (r: Result<bool, OwnerEnd>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held)),
            r matches Ok(true) && old(held)@.line.line.contains_key(number as nat) ==> ended_below(
                final(self).driver.calls(),
                old(held)@.line.line[number as nat],
            ),
            grew(*old(self), *final(self)),
    {
        if !self.over_to(held, number, until)? {
            return Ok(false);
        }
        let ghost between = *self;
        let copies = self.copies_over(held, &Until::Now);
        proof {
            lemma_prefix_joins(
                old(self).driver.calls(),
                between.driver.calls(),
                self.driver.calls(),
            );
        }
        let _whether_all_came = copies?;
        proof {
            let (first, mid, last) = (
                old(self).driver.calls(),
                between.driver.calls(),
                self.driver.calls(),
            );
            lemma_quiet_joins(first, mid, last, did::<D>());
            if old(held)@.line.line.contains_key(number as nat) {
                let n = old(held)@.line.line[number as nat];
                assert(n <= first.len()) by {
                    reveal(line_right);
                    reveal(numbers_right);
                }
                lemma_ended_below_stays(mid, last, n);
            }
        }
        Ok(true)
    }

    /// Whether number `number` and all before it are over now.
    pub(in crate::own) fn ready(&mut self, held: &mut OwnerHeld<D>, number: u64) -> (r: Result<
        bool,
        OwnerEnd,
    >)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held)),
            r matches Ok(true) && old(held)@.line.line.contains_key(number as nat) ==> ended_below(
                final(self).driver.calls(),
                old(held)@.line.line[number as nat],
            ),
            grew(*old(self), *final(self)),
    {
        self.over_with_copies(held, number, &Until::Now)
    }

    /// Waits until number `number` and all before it are over, for the limit at most.
    pub(in crate::own) fn wait(&mut self, held: &mut OwnerHeld<D>, number: u64) -> (r: Result<
        Waited,
        OwnerEnd,
    >)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held)),
            r matches Ok(Waited::Done) && old(held)@.line.line.contains_key(number as nat)
                ==> ended_below(final(self).driver.calls(), old(held)@.line.line[number as nat]),
            grew(*old(self), *final(self)),
    {
        let until = self.limit();
        Ok(waited(self.over_with_copies(held, number, &until)?))
    }

    /// Waits until all that was begun and every copy to a chip is over, for the limit at most.
    pub(in crate::own) fn drain(&mut self, held: &mut OwnerHeld<D>) -> (r: Result<Waited, OwnerEnd>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held)),
            r matches Ok(Waited::Done) ==> at_rest(final(self).driver.calls()),
            grew(*old(self), *final(self)),
    {
        let until = self.limit();
        let last = held.last();
        let runs = self.over_to(held, last, &until)?;
        let ghost between = *self;
        proof {
            if runs && held@.line.begun.len() > 0 {
                reveal(line_right);
                reveal(begun_right);
                assert(held@.line.begun[0].number <= held@.line.last);
            }
        }
        if !runs {
            return Ok(Waited::Late);
        }
        let copies = self.copies_over(held, &until);
        proof {
            lemma_prefix_joins(
                old(self).driver.calls(),
                between.driver.calls(),
                self.driver.calls(),
            );
        }
        let copies = copies?;
        proof {
            lemma_quiet_joins(
                old(self).driver.calls(),
                between.driver.calls(),
                self.driver.calls(),
                did::<D>(),
            );
            if copies {
                lemma_empty_rests(self.driver.calls(), held@.line);
            }
        }
        Ok(waited(copies))
    }

    /// Waits for the oldest step when no more may be in flight.
    pub(in crate::own) fn make_room(&mut self, held: &mut OwnerHeld<D>) -> (r: Result<
        Waited,
        OwnerEnd,
    >)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held)),
            grew(*old(self), *final(self)),
    {
        match held.in_the_way() {
            Some(oldest) => self.wait(held, oldest),
            None => {
                proof {
                    lemma_quiet_none(self.driver.calls(), did::<D>());
                }
                Ok(Waited::Done)
            },
        }
    }

    /// Gives a value all its bytes.
    pub(in crate::own) fn put(
        &mut self,
        held: &mut OwnerHeld<D>,
        value: DeviceValue,
        bytes: SharedBytes,
    ) -> (r: Result<(), OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> filled(
                view_of(*old(self), *old(held)),
                view_of(*final(self), *final(held)),
                value,
                bytes@,
            ) && stands(*final(self), *final(held)),
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
        }
        or_refused(decide::put(held, value, bytes.len() as u64))?;
        self.fill(held, value, ValueBytes::These(bytes))
    }

    /// Makes every byte of a value zero.
    pub(in crate::own) fn zeros(&mut self, held: &mut OwnerHeld<D>, value: DeviceValue) -> (r:
        Result<(), OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> filled(
                view_of(*old(self), *old(held)),
                view_of(*final(self), *final(held)),
                value,
                all_zero(size_of(old(held)@.values[value].kind)),
            ) && stands(*final(self), *final(held)),
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
        }
        or_refused(held.value(value))?;
        self.fill(held, value, ValueBytes::Zeros)
    }

    /// The value holds `bytes` from now on. What it held is freed once no step can use it.
    fn fill(&mut self, held: &mut OwnerHeld<D>, value: DeviceValue, bytes: ValueBytes) -> (r:
        Result<(), OwnerError>)
        requires
            stands(*old(self), *old(held)),
            old(held)@.values.contains_key(value),
            ({
                let size = size_of(old(held)@.values[value].kind);
                bytes.bytes_of(size).len() == size
            }),
        ensures
            r is Ok ==> filled(
                view_of(*old(self), *old(held)),
                view_of(*final(self), *final(held)),
                value,
                bytes.bytes_of(size_of(old(held)@.values[value].kind)),
            ) && stands(*final(self), *final(held)),
            r matches Err(why) ==> why is Ended && grew(*old(self), *final(self)),
    {
        proof {
            lemma_reads_stay(self.driver.calls(), self.driver.calls(), held@, held@);
        }
        let free = or_end(held.put_contents(value, Contents::Host(bytes)))?;
        proof {
            lemma_reads_stay(self.driver.calls(), self.driver.calls(), old(held)@, held@);
        }
        match free {
            Some(array) => or_end(self.free(array)),
            None => Ok(()),
        }
    }

    /// Takes a value out for ever, and frees its array once no step can use it.
    pub(in crate::own) fn remove(&mut self, held: &mut OwnerHeld<D>, value: DeviceValue) -> (r:
        Result<(), OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> {
                let v = view_of(*old(self), *old(held));
                &&& stands(*final(self), *final(held)) && v.values.contains_key(value)
                &&& view_of(*final(self), *final(held)) == (OwnerView {
                    values: v.values.remove(value),
                    ..v
                })
            },
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
        }
        or_refused(held.value(value))?;
        let free = or_end(held.take_value_out(value))?;
        proof {
            lemma_reads_stay(self.driver.calls(), self.driver.calls(), old(held)@, held@);
        }
        match free {
            Some(array) => or_end(self.free(array)),
            None => Ok(()),
        }
    }

    /// Whether the read-back of a ticket is over.
    pub(in crate::own) fn read_ready(&mut self, held: &mut OwnerHeld<D>, read: &ReadTicket) -> (r:
        Result<bool, OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held)),
            r matches Ok(true) && old(held)@.line.line.contains_key(read.at()) ==> ended_below(
                final(self).driver.calls(),
                old(held)@.line.line[read.at()],
            ),
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
            read.lemma_at();
        }
        or_refused(held.read_at(read.number))?;
        or_end(self.ready(held, read.number))
    }

    /// Waits for the read-back of a ticket.
    pub(in crate::own) fn read_wait(&mut self, held: &mut OwnerHeld<D>, read: &ReadTicket) -> (r:
        Result<Waited, OwnerError>)
        requires
            stands(*old(self), *old(held)),
        ensures
            r is Ok ==> asked(*old(self), *old(held), *final(self), *final(held)),
            r matches Ok(Waited::Done) && old(held)@.line.line.contains_key(read.at())
                ==> ended_below(final(self).driver.calls(), old(held)@.line.line[read.at()]),
            r matches Err(why) ==> undone(*old(self), *old(held), *final(self), *final(held), why),
    {
        proof {
            lemma_quiet_none(self.driver.calls(), did::<D>());
            read.lemma_at();
        }
        let until = self.limit();
        or_refused(held.read_at(read.number))?;
        Ok(waited(or_end(self.over_to(held, read.number, &until))?))
    }

    /// Ends in order all that is held, but the driver. Gives what did not end so.
    pub(in crate::own) fn end_all(&mut self, held: &mut OwnerHeld<D>) -> Result<
        Vec<Unended>,
        OwnerEnd,
    >
        requires
            stands(*old(self), *old(held)),
    {
        match self.drain(held)? {
            Waited::Done => {},
            Waited::Late => return Ok(held.left()),
        }
        let mut arrays: usize = 0;
        for array in held.all_arrays() {
            if self.free_one(array)?.is_err() {
                arrays = arrays.saturating_add(1);
            }
        }
        let mut programs: usize = 0;
        for program in held.all_programs() {
            let inside = self.watch.enter(WatchedCall::Unload);
            let gave = self.driver.unload(program.loaded);
            self.came_back(WatchedCall::Unload, inside)?;
            if gave.is_err() {
                programs = programs.saturating_add(1);
            }
        }
        let mut left = Vec::new();
        if arrays > 0 {
            left.push(Unended::Arrays(arrays));
        }
        if programs > 0 {
            left.push(Unended::Programs(programs));
        }
        Ok(left)
    }

    /// Closes the driver.
    pub(in crate::own) fn close(self) -> Result<(), DriverError> {
        let Calls { driver, watch, .. } = self;
        let inside = watch.enter(WatchedCall::Close);
        let gave = driver.close();
        // Late or not, the driver's word is what counts: it came back.
        let _late: bool = watch.leave(inside);
        gave
    }
}

} // verus!
