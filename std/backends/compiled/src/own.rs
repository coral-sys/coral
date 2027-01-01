//! **The owner of a device's arrays and programs** ([`DeviceOwner`]): the one place that holds
//! them, and that decides what may be sent.
//!
//! **A value** is one chip's array that a session keeps, by an id of this owner. It holds nothing,
//! bytes of the host that no chip has yet, or an array of the device.
//!
//! **A refusal changes nothing** ([`OwnerRefusal`]). It is decided before the driver is asked, or
//! the driver says itself that it began nothing.
//!
//! **An end** ([`OwnerEnd`]). When nobody can say what the device did, the owner gives up all that
//! it holds: what is left has no array in it, so none can be named by mistake. Only
//! [`DeviceOwner::close`] is of use then.
//!
//! **Steps in flight.** A step may take what an earlier one has not made yet, and nothing that runs
//! holds a later step or read-back back from being sent. An array that a running step may use is
//! freed when that step is over.
//!
//! **An end is reported in order.** Every call of a session has its number in one line: steps,
//! read-backs, and those with nothing to run on the device ([`DeviceOwner::note`]). One is
//! said to be over only when every one before it ended well, whatever order the device took; when
//! one before it failed, that failure is the answer, and the owner ends.
//!
//! **Bytes that were put have ended their way to the device when the owner holds them.** Sending
//! them belongs to the first step or read-back that takes the array, and when the copy to the chip
//! fails, that one fails. The host's bytes go only when their own copy was seen over, whatever took
//! the array meanwhile: before that nobody knows that they came ([`DeviceOwner::came`]). No array
//! is freed while its copy runs.
//!
//! `decide` says what may be done and what has to be sent before it, from what is held and the
//! request alone; `held` is the state and how it changes; `calls` alone calls the driver; `watch`
//! ends the process when a call hangs, and nothing rests on what it says; `bytes` shares host
//! bytes.
use std::sync::Arc;

use coral_backend_compiled_driver::arrays::{ArrayType, CompiledProgram, ProgramSignature, Waited};
use coral_backend_compiled_driver::driver::ProgramDriver;

pub mod arrived;
mod bytes;
mod calls;
mod decide;
mod held;
mod ids;
pub mod line;
pub mod view;
#[cfg(test)]
mod tests;
mod watch;
mod words;

#[cfg(verus_keep_ghost)]
use arrived::{arrived, lemma_arrived_stays};
pub use ids::{DeviceValue, LoadedProgram, ReadTicket, StepTicket};
pub use watch::{OwnerHealth, Watch, WatchThread, WatchedCall};
pub use words::{
    ArrayAsked, ChipValues, ClosedDevice, OwnerEnd, OwnerError, OwnerLimits, OwnerRefusal,
    ReadTaken, RequestPlace, ResultGoes, SentStep, StepRequest, Unended, ValueHolds,
};

use bytes::SharedBytes;
use words::{or_end, or_refused};
use calls::Calls;
#[cfg(verus_keep_ghost)]
use calls::alone::bytes_taken;
#[cfg(verus_keep_ghost)]
use calls::{stands, view_of};
use held::{Contents, OwnerHeld, OwnedValue};
#[cfg(verus_keep_ghost)]
use held::state::{lemma_no_read, HeldView};

use coral_backend_compiled_model::calls::KeepsCalls;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::at_rest;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::ProgramParameter;
#[cfg(verus_keep_ghost)]
use line::{lemma_line_new, lemma_noted, lemma_quiet_none};
#[cfg(verus_keep_ghost)]
use view::*;
use vstd::prelude::*;

verus! {

/// What an owner is. Only the live one has a place for an array.
#[verifier::reject_recursive_types(D)]
enum State<D: ProgramDriver> {
    Live(OwnerHeld<D>),
    Ended { why: OwnerEnd, left: Vec<Unended> },
}

/// **The owner of all arrays and programs of one device.** One thread uses it. `W` watches its
/// calls: everywhere but in tests it is a [`WatchThread`].
#[verifier::reject_recursive_types(D)]
#[verifier::reject_recursive_types(W)]
pub struct DeviceOwner<D: ProgramDriver, W: Watch = WatchThread> {
    calls: Calls<D, W>,
    state: State<D>,
}

/// Why no owner can begin over this driver by these limits.
pub(crate) fn refusal<D: ProgramDriver>(driver: &D, limits: &OwnerLimits) -> Option<OwnerRefusal> {
    if driver.chips() == 0 {
        Some(OwnerRefusal::NoChip)
    } else if limits.steps_in_flight == 0 {
        Some(OwnerRefusal::NoStepAllowed)
    } else {
        None
    }
}

} // verus!
/// What only the tests ask of a watch that is a thread.
#[cfg(test)]
impl<D: ProgramDriver> DeviceOwner<D> {
    /// The device's health, for other threads.
    pub fn health(&self) -> OwnerHealth {
        self.calls.watch.health()
    }
}

verus! {

/// Every method that changes something takes what is held out of the owner
/// ([`begin`](Self::begin)), does its work on it, and hands it with its answer to
/// [`settle`](Self::settle).
impl<D: ProgramDriver, W: Watch> DeviceOwner<D, W> {
    /// **Takes what is held out of a live owner.** It comes back by [`settle`](Self::settle) alone.
    /// Until then the owner is one whose call panicked, so a panic leaves no array that can be
    /// named.
    fn begin(&mut self) -> (r: Result<OwnerHeld<D>, OwnerError>)
        ensures
            final(self).calls == old(self).calls,
            final(self).state is Ended,
            r matches Ok(held) ==> old(self).state == State::Live(held),
            r matches Err(why) ==> why is Ended && old(self).state is Ended,
    {
        let mut state = State::Ended { why: OwnerEnd::CallPanicked, left: Vec::new() };
        std::mem::swap(&mut self.state, &mut state);
        match state {
            State::Live(held) => Ok(held),
            State::Ended { why, left } => {
                let said = why.clone();
                self.state = State::Ended { why, left };
                Err(OwnerError::Ended(said))
            },
        }
    }

    /// **The one place where an owner ends.** What is held comes back when the work gave a result
    /// or a refusal, and after an end it is given up.
    fn settle<T>(&mut self, held: OwnerHeld<D>, gave: Result<T, OwnerError>) -> (r: Result<
        T,
        OwnerError,
    >)
        ensures
            final(self).calls == old(self).calls,
            gave matches Ok(x) ==> r == Ok::<T, OwnerError>(x) && final(self).state == State::Live(
                held,
            ),
            gave matches Err(OwnerError::Refused(_)) ==> r == gave && final(self).state
                == State::Live(held),
            gave matches Err(OwnerError::Ended(_)) ==> (r matches Err(OwnerError::Ended(_)))
                && final(self).state is Ended,
    {
        match gave {
            Err(OwnerError::Ended(why)) => {
                self.calls.watch.not_usable();
                self.state = State::Ended { why: why.clone(), left: held.left() };
                Err(OwnerError::Ended(why))
            },
            Err(OwnerError::Refused(why)) => {
                self.state = State::Live(held);
                Err(OwnerError::Refused(why))
            },
            Ok(gave) => {
                self.state = State::Live(held);
                Ok(gave)
            },
        }
    }

    /// What is held, to look at.
    fn held(&self) -> (r: Result<&OwnerHeld<D>, OwnerError>)
        ensures
            r matches Ok(held) ==> self.state == State::Live(*held),
    {
        match &self.state {
            State::Live(held) => Ok(held),
            State::Ended { why, .. } => Err(OwnerError::Ended(why.clone())),
        }
    }
}

/// A new value of `of` on `chip`, which holds nothing.
fn declare<D: ProgramDriver>(held: &mut OwnerHeld<D>, chip: usize, of: ArrayType) -> (r: Result<
    DeviceValue,
    OwnerError,
>)
    requires
        old(held).wf(),
    ensures
        r matches Ok(x) ==> {
            let v = old(held)@;
            let new = ValueView { chip: chip as int, kind: of.kind(), bytes: None };
            &&& chip < v.chips && !v.values.contains_key(x) && final(held).wf()
            &&& final(held)@ == (HeldView {
                values: v.values.insert(x, new),
                on_chip: final(held)@.on_chip,
                ..v
            })
        },
        r is Err ==> r->Err_0 is Refused && final(held).wf() && final(held)@ == old(held)@,
{
    let bytes = or_refused(decide::declare(held, chip, &of))?;
    let contents = Contents::Nothing;
    or_refused(held.add(OwnedValue { chip, of, bytes, contents }))
}

/// **What an end of a program lets anyone say**: the program did what its file does, if it was
/// given arrays of the kinds that the file takes. It is the driver's own word
/// (`ProgramDriver::wait`).
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn did<D: ProgramDriver>() -> spec_fn(Seq<u8>, RanLists) -> bool {
    |file: Seq<u8>, ran: RanLists| are_of(ran.takes, D::file_takes(file)) ==> D::file_ran(file, ran)
}

/// The owner with `x` for value `value`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn with_value(v: OwnerView, value: DeviceValue, x: ValueView) -> OwnerView {
    OwnerView { values: v.values.insert(value, x), ..v }
}

/// **A call that was not done.** Refused: all is as it was, but that host bytes may have gone to
/// their chips and ends may have been seen. Ended: the owner is not live, and of it only its calls
/// are still told.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn not_done<D: ProgramDriver, W: Watch>(
    old: DeviceOwner<D, W>,
    new: DeviceOwner<D, W>,
    why: OwnerError,
) -> bool {
    match why {
        OwnerError::Refused(_) => went_on(old.view(), new.view(), did::<D>()),
        OwnerError::Ended(_) => !new.view().live && old.view().calls.is_prefix_of(new.view().calls),
    }
}

/// Only ends were asked for.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn only_asked<D: ProgramDriver, W: Watch>(
    old: DeviceOwner<D, W>,
    new: DeviceOwner<D, W>,
) -> bool {
    went_on(old.view(), new.view(), did::<D>())
}

/// **A read-back began**: behind calls that ran nothing, the last call reads what the value held.
/// Number `n` is new, stands behind that call in the line, and names it until its bytes are taken.
#[verifier::opaque]
pub open spec fn read_began(
    v: OwnerView,
    v2: OwnerView,
    value: DeviceValue,
    n: nat,
    file_did: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    let of = v.values[value];
    &&& v.values.contains_key(value) && of.bytes is Some
    &&& v2.calls.len() > 0 && quiet(v.calls, v2.calls.drop_last(), file_did)
    &&& v2.calls.last() == CallMade::Read {
        array: ChipBytes { chip: of.chip, kind: of.kind, bytes: of.bytes->0 },
    }
    &&& !v.line.contains_key(n) && !v.reads.contains_key(n)
    &&& v2 == (OwnerView {
        calls: v2.calls,
        line: v.line.insert(n, v2.calls.len() as int),
        reads: v.reads.insert(n, v2.calls.len() - 1),
        ..v
    })
}

impl<D: ProgramDriver, W: Watch> KeepsCalls for DeviceOwner<D, W> {
    closed spec fn calls(&self) -> Seq<CallMade> {
        self.view().calls
    }

    closed spec fn file_ran(file: Seq<u8>, ran: RanLists) -> bool {
        did::<D>()(file, ran)
    }
}

/// **What an owner is and does, call by call.** Each method that changes something says what of the
/// owner is another afterwards, and that all else is as it was.
impl<D: ProgramDriver, W: Watch> DeviceOwner<D, W> {
    /// What it is, for proofs.
    pub closed spec fn view(&self) -> OwnerView {
        match self.state {
            State::Live(held) => view_of(self.calls, held),
            State::Ended { .. } => OwnerView {
                live: false,
                chips: self.calls.driver.chip_count(),
                values: IMap::empty(),
                programs: Seq::empty(),
                calls: self.calls.driver.calls(),
                line: IMap::empty(),
                reads: IMap::empty(),
            },
        }
    }

    /// Its own invariant.
    pub closed spec fn wf(&self) -> bool {
        self.state matches State::Live(held) ==> stands(self.calls, held)
    }

    /// A live owner over a driver that got no call yet. It holds nothing.
    pub(crate) fn over(driver: D, limits: OwnerLimits, watch: W) -> (r: Self)
        requires
            driver.calls().len() == 0,
        ensures
            r.wf(),
            r.view() == (OwnerView {
                live: true,
                chips: driver.chip_count(),
                values: IMap::empty(),
                programs: Seq::empty(),
                calls: Seq::empty(),
                line: IMap::empty(),
                reads: IMap::empty(),
            }),
    {
        let chips = driver.chips();
        let held = OwnerHeld::empty(chips, limits.steps_in_flight, Ghost(driver.device()));
        proof {
            lemma_line_new(held@.line);
            reveal(calls::reads_right);
            assert(held@.read_calls() =~= IMap::<nat, int>::empty()) by {
                assert forall|n: nat| !(#[trigger] held@.read_calls().contains_key(n)) by {
                    lemma_no_read(held@.reads, n);
                }
            }
            assert(driver.calls() =~= Seq::empty());
        }
        DeviceOwner { calls: Calls { driver, watch, wait: limits.wait }, state: State::Live(held) }
    }

    /// The calls that its story is held against are its driver's.
    pub proof fn lemma_calls(&self)
        ensures
            self.calls() == self.view().calls,
            forall|file: Seq<u8>, ran: RanLists| #[trigger]
                Self::file_ran(file, ran) == did::<D>()(file, ran),
    {
    }

    /// How many chips the device has.
    pub fn chips(&self) -> (r: usize)
        requires
            self.wf(),
        ensures
            r == self.view().chips,
    {
        self.calls.driver.chips()
    }

    /// A new value of chip `chip`, which holds nothing.
    pub fn declare(&mut self, chip: usize, of: ArrayType) -> (r: Result<DeviceValue, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r matches Ok(x) ==> {
                &&& chip < old(self).view().chips && !old(self).view().values.contains_key(x)
                &&& final(self).view() == with_value(
                    old(self).view(),
                    x,
                    ValueView { chip: chip as int, kind: of.kind(), bytes: None },
                )
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let ghost was = held@;
        let gave = declare(&mut held, chip, of);
        proof {
            lemma_quiet_none(self.calls.driver.calls(), did::<D>());
            calls::lemma_reads_stay(
                self.calls.driver.calls(),
                self.calls.driver.calls(),
                was,
                held@,
            );
        }
        self.settle(held, gave)
    }

    /// What a value is, and the chip that it lies on.
    pub fn value(&self, value: DeviceValue) -> (r: Result<
        (usize, &ArrayType, ValueHolds),
        OwnerError,
    >)
        requires
            self.wf(),
        ensures
            r matches Ok(x) ==> {
                &&& self.view().live && self.view().values.contains_key(value)
                &&& x.0 == self.view().values[value].chip && x.1.kind()
                    == self.view().values[value].kind
                &&& x.2 is Nothing <==> self.view().values[value].bytes is None
            },
    {
        let of = or_refused(self.held()?.value(value))?;
        let holds = match of.contents {
            Contents::Nothing => ValueHolds::Nothing,
            Contents::Host(_) => ValueHolds::HostBytes,
            Contents::Device { .. } => ValueHolds::DeviceArray,
        };
        Ok((of.chip, &of.of, holds))
    }

    /// **Whether a value's bytes are known to be on its chip**: the copy that brought just this
    /// array was seen over. `false` while the value holds nothing, host bytes or an array that a
    /// step made, and while nobody saw that end. It asks the driver nothing.
    pub fn came(&self, value: DeviceValue) -> (r: Result<bool, OwnerError>)
        requires
            self.wf(),
        ensures
            r is Ok ==> self.view().live && self.view().values.contains_key(value),
            r matches Ok(true) ==> self.own_arrived(value),
    {
        let held = self.held()?;
        let _there = or_refused(held.value(value))?;
        let came = held.has_come(value);
        proof {
            if came {
                held.lemma_own_has_come(self.calls.driver.calls(), value);
            }
        }
        Ok(came)
    }

    /// **The array that value `x` holds is on its chip by the end of its own copy**, and not by
    /// another that brought the same bytes. What the driver said of it is [`arrived`].
    pub closed spec fn own_arrived(&self, x: DeviceValue) -> bool {
        match self.state {
            State::Live(held) => held.own_has_come(x) && arrived(self.view(), x),
            _ => false,
        }
    }

    /// [`came`](Self::came), and it looks at the copies to the chips for it: the value's bytes are
    /// known to be there once their own copy was seen over. With `wait` it waits for that, for the
    /// owner's limit at most, and an array that is late ends the owner. It says nothing of any
    /// step, and no yes for bytes that a step alone has shown. A yes is the driver's own word
    /// (`arrived`).
    pub fn copied(&mut self, value: DeviceValue, wait: bool) -> (r: Result<bool, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> only_asked(*old(self), *final(self)),
            r matches Ok(true) ==> final(self).own_arrived(value) && arrived(
                final(self).view(),
                value,
            ),
            r is Ok ==> forall|x: DeviceValue| #[trigger]
                old(self).own_arrived(x) ==> final(self).own_arrived(x),
            r matches Err(why) ==> why is Ended && not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = or_end(self.calls.copied(&mut held, value, wait));
        let r = self.settle(held, gave);
        proof {
            if r is Ok {
                lemma_arrived_stays(old(self).view(), self.view(), did::<D>());
            }
        }
        r
    }

    /// Gives a value all its bytes. They go to the chip with the first step that takes the value,
    /// or by [`send_now`](Self::send_now).
    pub fn put(&mut self, value: DeviceValue, bytes: Arc<Vec<u8>>) -> (r: Result<(), OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> {
                &&& old(self).view().values.contains_key(value)
                &&& (*bytes)@.len() == size_of(old(self).view().values[value].kind)
                &&& final(self).view() == with_value(
                    old(self).view(),
                    value,
                    ValueView { bytes: Some((*bytes)@), ..old(self).view().values[value] },
                )
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.put(&mut held, value, SharedBytes::of(bytes));
        self.settle(held, gave)
    }

    /// Makes every byte of a value zero.
    pub fn zeros(&mut self, value: DeviceValue) -> (r: Result<(), OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> {
                let had = old(self).view().values[value];
                &&& old(self).view().values.contains_key(value)
                &&& final(self).view() == with_value(
                    old(self).view(),
                    value,
                    ValueView { bytes: Some(Seq::new(size_of(had.kind), |i: int| 0u8)), ..had },
                )
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.zeros(&mut held, value);
        self.settle(held, gave)
    }

    /// Brings a value's host bytes to its chip now. A value that is there already stays as it is.
    /// The host's bytes stay until the end of this very copy was seen.
    pub fn send_now(&mut self, value: DeviceValue) -> (r: Result<(), OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> {
                &&& old(self).view().values.contains_key(value)
                &&& went_on(old(self).view(), final(self).view(), did::<D>())
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.bring(&mut held, value);
        self.settle(held, gave)
    }

    /// Gives a value up. Its array is freed once no step can use it. A read-back of it that runs
    /// still gives its bytes.
    pub fn free(&mut self, value: DeviceValue) -> (r: Result<(), OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> {
                &&& old(self).view().values.contains_key(value)
                &&& final(self).view() == (OwnerView {
                    values: old(self).view().values.remove(value),
                    ..old(self).view()
                })
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.remove(&mut held, value);
        self.settle(held, gave)
    }

    /// Loads a program. One that is refused changes nothing.
    pub fn load(&mut self, compiled: &CompiledProgram) -> (r: Result<LoadedProgram, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r matches Ok(p) ==> {
                let (was, now) = (old(self).view(), final(self).view());
                &&& p.place() == was.programs.len()
                &&& now == (OwnerView { programs: was.programs.push(now.programs.last()), ..was })
                &&& now.programs.last().file == spec_sha256(compiled.bytes@)
                &&& now.programs.last().takes == compiled.signature.kinds().inputs
                &&& now.programs.last().gives == compiled.signature.kinds().outputs
                &&& now.programs.last().donated == compiled.signature.inputs@.map_values(
                    |x: ProgramParameter| x.donated,
                )
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.load(&mut held, compiled);
        self.settle(held, gave)
    }

    /// What a program takes and gives.
    pub fn signature(&self, program: LoadedProgram) -> (r: Result<&ProgramSignature, OwnerError>)
        requires
            self.wf(),
        ensures
            r matches Ok(s) ==> {
                let p = self.view().programs[program.place()];
                &&& self.view().live && 0 <= program.place() < self.view().programs.len()
                &&& s.kinds().inputs == p.takes && s.kinds().outputs == p.gives
                &&& s.inputs@.map_values(|x: ProgramParameter| x.donated) == p.donated
            },
    {
        Ok(&or_refused(self.held()?.program(program))?.signature)
    }

    /// **Sends one step.** It takes what the values hold now, and the values that get its results
    /// hold them at once, for the next step or a read-back. A value that the program took for good
    /// and that gets no result holds nothing afterwards. A read-back that runs still gives what the
    /// value held before: the device waits for it, and nobody here does.
    pub fn submit(&mut self, request: &StepRequest) -> (r: Result<SentStep, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r matches Ok(sent) ==> {
                let v = old(self).view();
                &&& 0 <= request.program.place() < v.programs.len() && request.chips@.len()
                    == v.chips
                &&& step_ran(v, final(self).view(), *request, sent, did::<D>())
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.submit(&mut held, request);
        self.settle(held, gave)
    }

    /// **Gives the next number to a call with nothing to run on the device**, such as bytes that
    /// were put or a read of host bytes. Its own part is over at once, and that is reported, by
    /// [`ready`](Self::ready) and [`wait`](Self::wait), only behind all calls before it: when one
    /// of them failed, that failure is the answer.
    pub fn note(&mut self) -> (r: Result<StepTicket, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r matches Ok(t) ==> {
                let v = old(self).view();
                &&& !v.line.contains_key(t.at())
                &&& final(self).view() == (OwnerView {
                    line: v.line.insert(t.at(), v.calls.len() as int),
                    ..v
                })
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let ghost was = held@;
        let gave = match held.note(Ghost(self.calls.driver.calls().len() as int)) {
            Ok(number) => Ok(StepTicket { number }),
            Err(why) => Err(OwnerError::Ended(why)),
        };
        proof {
            if gave is Ok {
                gave->Ok_0.lemma_at();
            }
            lemma_noted(self.calls.driver.calls(), was.line);
            if gave is Ok {
                calls::lemma_reads_numbered(self.calls.driver.calls(), was, held@);
            }
        }
        self.settle(held, gave)
    }

    /// How many steps are in flight, as far as anybody asked. After an end there is none to wait
    /// for.
    pub fn steps_in_flight(&self) -> usize {
        match self.held() {
            Ok(held) => held.steps(),
            Err(_) => 0,
        }
    }

    /// Whether a step or a noted call, and all calls before it, are over. It does not wait.
    pub fn ready(&mut self, step: &StepTicket) -> (r: Result<bool, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> only_asked(*old(self), *final(self)),
            r matches Ok(true) && old(self).view().line.contains_key(step.at()) ==> ended_below(
                final(self).view().calls,
                old(self).view().line[step.at()],
            ),
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        proof {
            step.lemma_at();
        }
        let gave = or_end(self.calls.ready(&mut held, step.number));
        self.settle(held, gave)
    }

    /// Waits until a step or a noted call, and all calls before it, are over, for the owner's limit
    /// at most.
    pub fn wait(&mut self, step: &StepTicket) -> (r: Result<Waited, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> only_asked(*old(self), *final(self)),
            r matches Ok(Waited::Done) && old(self).view().line.contains_key(step.at())
                ==> ended_below(final(self).view().calls, old(self).view().line[step.at()]),
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        proof {
            step.lemma_at();
        }
        let gave = or_end(self.calls.wait(&mut held, step.number));
        self.settle(held, gave)
    }

    /// **Makes room for one more step**: when as many are in flight as the limit allows, waits for
    /// the oldest and all calls before it, for the owner's limit at most. With room it is `Done` at
    /// once.
    pub fn make_room(&mut self) -> (r: Result<Waited, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> only_asked(*old(self), *final(self)),
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = or_end(self.calls.make_room(&mut held));
        self.settle(held, gave)
    }

    /// Waits until every step, read-back and copy to a chip is over, for the owner's limit at most.
    pub fn drain(&mut self) -> (r: Result<Waited, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> only_asked(*old(self), *final(self)),
            r matches Ok(Waited::Done) ==> at_rest(final(self).view().calls),
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = or_end(self.calls.drain(&mut held));
        self.settle(held, gave)
    }

    /// Begins to copy to the host what a value holds now. Its end is reported after those of all
    /// steps that were sent before, so begin it before the next step is sent.
    pub fn read(&mut self, value: DeviceValue) -> (r: Result<ReadTicket, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r matches Ok(t) ==> {
                &&& read_began(old(self).view(), final(self).view(), value, t.at(), did::<D>())
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.read(&mut held, value);
        self.settle(held, gave)
    }

    /// Whether a read-back and all that was begun before it are over. It does not wait.
    pub fn read_ready(&mut self, read: &ReadTicket) -> (r: Result<bool, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> only_asked(*old(self), *final(self)),
            r matches Ok(true) && old(self).view().line.contains_key(read.at()) ==> ended_below(
                final(self).view().calls,
                old(self).view().line[read.at()],
            ),
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.read_ready(&mut held, read);
        self.settle(held, gave)
    }

    /// Waits until a read-back and all that was begun before it are over, for the owner's limit at
    /// most.
    pub fn read_wait(&mut self, read: &ReadTicket) -> (r: Result<Waited, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is Ok ==> only_asked(*old(self), *final(self)),
            r matches Ok(Waited::Done) && old(self).view().line.contains_key(read.at())
                ==> ended_below(final(self).view().calls, old(self).view().line[read.at()]),
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.read_wait(&mut held, read);
        self.settle(held, gave)
    }

    /// The bytes that a read-back brought, if it is over.
    pub fn take(&mut self, read: ReadTicket) -> (r: Result<ReadTaken, OwnerError>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r matches Ok(ReadTaken::Running(t)) ==> t.at() == read.at() && only_asked(
                *old(self),
                *final(self),
            ),
            r matches Ok(ReadTaken::Bytes(b)) ==> {
                let (was, now) = (old(self).view(), final(self).view());
                &&& was.reads.contains_key(read.at()) && 0 <= was.reads[read.at()] < was.calls.len()
                &&& was.calls[was.reads[read.at()]] matches CallMade::Read { array } && b@
                    == array.bytes
                &&& quiet(was.calls, now.calls, did::<D>())
                &&& now == (OwnerView {
                    calls: now.calls,
                    reads: was.reads.remove(read.at()),
                    ..was
                })
            },
            r matches Err(why) ==> not_done(*old(self), *final(self), why),
    {
        let mut held = self.begin()?;
        let gave = self.calls.take(&mut held, read);
        proof {
            reveal(bytes_taken);
        }
        self.settle(held, gave)
    }

    /// **Closes the device.** It waits for all that runs, for the owner's limit at most, frees the
    /// arrays, unloads the programs, closes the driver, and says whether the device came to rest.
    /// What still runs after the limit is neither freed nor unloaded. After an end only the driver
    /// is closed.
    pub fn close(mut self) -> ClosedDevice
        requires
            self.wf(),
    {
        let ended = match self.begin() {
            Ok(mut held) => {
                let gave = or_end(self.calls.end_all(&mut held));
                self.settle(held, gave)
            },
            Err(why) => Err(why),
        };
        let left = match (ended, self.state) {
            (Ok(left), _) => left,
            (Err(_), State::Ended { why, mut left }) => {
                let mut all = vec![Unended::Ended(why)];
                all.append(&mut left);
                all
            },
            (Err(_), State::Live(_)) => {
                // `end_all` refuses nothing, and an end leaves the state ended.
                Vec::new()
            },
        };
        ClosedDevice { at_rest: self.calls.close(), left }
    }
}

} // verus!
