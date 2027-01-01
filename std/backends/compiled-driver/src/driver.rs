//! **What the driver of a device promises, call by call** ([`ProgramDriver`]).
//!
//! The driver keeps the list of the calls that it got ([`KeepsCalls`]). Each method says how the
//! list grows, so a caller can say nothing of the device that is not in it.
//!
//! **A result speaks once its call has ended well.** An execution gives its arrays before they are
//! made. What they hold is named at once, as what they will hold. That a program did what its file
//! does (`file_ran`) is promised only by the call that saw the end.
//!
//! **One chip, one array.** A program runs on all chips of the device at once, and each chip has
//! its own arguments and results.
//!
//! **Order.** The driver runs executions in the order of the calls. An execution starts after the
//! ones that make its inputs. Neither an execution nor a call that frees waits on the host for a
//! read-back that runs.
//!
//! **An array that is dropped is not freed.** Only [`ProgramDriver::free`] gives its memory back,
//! so memory that a device may still write is never given to anybody by an early return or a panic.
//! The same holds of a program.
//!
//! **After [`ExecuteError::Uncertain`](crate::refusal::ExecuteError::Uncertain)** nobody knows
//! which arrays the device took or wrote. Nothing of this driver is used again but
//! [`ProgramDriver::close`].
//!
//! **What a sentence rests on** stands in brackets: the library's header, a measurement on v5e with
//! libtpu 0.0.55, or nothing yet ("not shown").
use std::sync::Arc;
use std::time::Duration;

use crate::arrays::*;
#[cfg(verus_keep_ghost)]
use crate::refusal::ExecuteError;
use crate::refusal::{CopyNotDone, DriverError, Executed};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
pub use coral_backend_compiled_model::calls::KeepsCalls;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

verus! {

/// The last call that `after` tells of is the end of call `call`, and if that ran a program, the
/// program did what its file does.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
// verus-lint: allow(bytes): a file is named by the bytes of its digest
pub open spec fn saw_end(
    before: Seq<CallMade>,
    after: Seq<CallMade>,
    call: int,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    &&& after == before.push(CallMade::Ended { call })
    &&& 0 <= call < before.len()
    &&& before[call] matches CallMade::RanFile { file, ran } ==> file_ran(file, ran)
}

/// **The driver of one device: all chips that a program runs on.** One thread uses it at a time.
///
/// An error of [`wait`](Self::wait) or [`ready`](Self::ready) is the failure of what was waited
/// for: its results are not to be read.
pub trait ProgramDriver: KeepsCalls + Sized + Send + 'static {
    /// A loaded program.
    type Program: Send + 'static;

    /// An array on one chip. It has no `Clone`: one owner.
    type Array: HoldsBytes + Send + 'static;

    /// Something that ends: an execution, or a copy to a chip or from it.
    type Event: Send + 'static;

    /// Host memory that a read-back fills.
    type Reading: Send + 'static;

    /// How many chips a program runs on.
    spec fn chip_count(&self) -> int;

    /// What the open device is, in the words by which a plan names its target.
    spec fn device_target(&self) -> Seq<char>;

    /// **Which open device this is.** Two that are open have two names, and no call changes a
    /// device's. An event tells of the calls of its own device alone.
    spec fn device(&self) -> Loc;

    /// What the program of a compiled file takes on each chip. **The library never says it**, so no
    /// driver can promise that a signature has it. It is a condition of what is promised of an
    /// execution.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    spec fn file_takes(file: Seq<u8>) -> Seq<ArrayKind>;

    /// The digest of a program's compiled file.
    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    spec fn file(p: &Self::Program) -> Seq<u8>;

    /// What a program takes and gives, by its signature.
    spec fn takes_and_gives(p: &Self::Program) -> SignatureView;

    /// The device whose call an event is the end of.
    spec fn made_by(e: &Self::Event) -> Loc;

    /// The call whose end an event is.
    spec fn call_of(e: &Self::Event) -> int;

    /// The device that fills a reading.
    spec fn read_on(r: &Self::Reading) -> Loc;

    /// The call that fills a reading.
    spec fn read_by(r: &Self::Reading) -> int;

    /// How many chips a program runs on. Chips are numbered from 0, in the program's own order.
    fn chips(&self) -> (r: usize)
        ensures
            r == self.chip_count(),
    ;

    /// **What the open device is**: the target that a plan has to be made for. A driver has it from
    /// the chips that it opened, never from a constant that says what they should be.
    fn target(&self) -> (r: String)
        ensures
            r@ == self.device_target(),
    ;

    /// Loads a program. It refuses a signature that differs from what the library tells of the
    /// program. Of the outputs the library tells it \[header\]. Of the inputs only the compiler's
    /// own form of the program does, and a driver may refuse by it, but promises nothing from it.
    fn load(&mut self, compiled: &CompiledProgram) -> (r: Result<Self::Program, DriverError>)
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            final(self).calls() == old(self).calls(),
            r matches Ok(p) ==> Self::file(&p) == spec_sha256(compiled.bytes@)
                && Self::takes_and_gives(&p) == compiled.signature.kinds(),
    ;

    /// What a loaded program takes and gives.
    fn signature<'a>(&self, program: &'a Self::Program) -> (r: &'a ProgramSignature)
        ensures
            r.kinds() == Self::takes_and_gives(program),
    ;

    /// Brings `bytes` to chip `chip` as an array of type `of`. The driver keeps `bytes` for as long
    /// as the library may read them. The array may be used at once. If the copy fails, no call that
    /// takes the array ends well [not shown; no copy was made to fail].
    ///
    /// **The event is the array's own arrival**: over when the array holds its bytes on the chip,
    /// and failed when it never will \[header\]. That the library reads the host's memory no more
    /// is another event, and nothing here tells of it. An event that is dropped ends nothing: the
    /// copy goes on.
    ///
    /// An error of the library does not say that nothing began \[header\], so it is `Uncertain`, as
    /// one of an execution is.
    fn to_device(&mut self, chip: usize, bytes: Arc<Vec<u8>>, of: &ArrayType) -> (r: Result<
        (Self::Array, Self::Event),
        CopyNotDone,
    >)
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            r matches Ok(x) ==> {
                &&& x.0.holds() == (ChipBytes { chip: chip as int, kind: of.kind(), bytes: bytes@ })
                &&& Self::made_by(&x.1) == old(self).device()
                &&& Self::call_of(&x.1) == old(self).calls().len()
                &&& final(self).calls() == old(self).calls().push(
                    CallMade::Sent { array: x.0.holds() },
                )
            },
            r matches Err(CopyNotDone::Refused(_)) ==> final(self).calls() == old(self).calls(),
            r matches Err(CopyNotDone::Uncertain(_)) ==> final(self).calls() == old(
                self,
            ).calls().push(CallMade::MayHaveRun),
    ;

    /// Executes `program` once on every chip. `inputs` has one list for each chip. The library
    /// takes an array of another kind with as many bytes without a word \[measured\], so the driver
    /// compares the arguments with the signature, and refuses before anything is handed over.
    ///
    /// Nothing is promised here of what the results hold: only the end says that (`wait`). If the
    /// library took an array that was lent, or left one that was donated, the driver may call the
    /// execution uncertain; it does not promise to see it. An array that is gone makes the call
    /// that is given it an error [measured of a donated one, code 3], and that is `Uncertain`.
    fn execute(
        &mut self,
        program: &Self::Program,
        inputs: Vec<ChipArguments<'_, Self::Array>>,
    ) -> (r: Executed<Self::Array, Self::Event>)
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            r matches Ok(x) ==> {
                &&& of_kinds(
                    given(inputs@),
                    old(self).chip_count(),
                    Self::takes_and_gives(program).inputs,
                )
                &&& of_kinds(
                    gave(x.outputs@),
                    old(self).chip_count(),
                    Self::takes_and_gives(program).outputs,
                )
                &&& Self::made_by(&x.done) == old(self).device()
                &&& Self::call_of(&x.done) == old(self).calls().len()
                &&& final(self).calls() == old(self).calls().push(
                    CallMade::RanFile {
                        file: Self::file(program),
                        ran: RanLists { takes: given(inputs@), gives: gave(x.outputs@) },
                    },
                )
            },
            r matches Err(ExecuteError::Refused { why, donated }) ==> final(self).calls() == old(
                self,
            ).calls() && came_back(inputs@, donated@),
            r matches Err(ExecuteError::Uncertain(_)) ==> final(self).calls() == old(
                self,
            ).calls().push(CallMade::MayHaveRun),
    ;

    /// Whether `event` is over. It does not wait. `true` promises what `Done` does.
    fn ready(&mut self, event: &Self::Event) -> (r: Result<bool, DriverError>)
        requires
            Self::made_by(event) == old(self).device(),
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            r matches Ok(true) ==> saw_end(
                old(self).calls(),
                final(self).calls(),
                Self::call_of(event),
                |file: Seq<u8>, ran: RanLists|
                    are_of(ran.takes, Self::file_takes(file)) ==> Self::file_ran(file, ran),
            ),
            !(r matches Ok(true)) ==> final(self).calls() == old(self).calls(),
    ;

    /// Waits until `event` is over, for `limit` at most. `Done`: the work of its call has ended on
    /// every chip, without an error, and the arrays that it made are there [header; the probe read
    /// right values after each event, which does not show it, since a read waits for its array by
    /// itself]. If it ran a program on arrays of the kinds that its file takes, the program did
    /// what the file does.
    ///
    /// The limit is no promise: a clock is asked, and nothing is believed of it.
    fn wait(&mut self, event: &Self::Event, limit: Duration) -> (r: Result<Waited, DriverError>)
        requires
            Self::made_by(event) == old(self).device(),
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            r matches Ok(Waited::Done) ==> saw_end(
                old(self).calls(),
                final(self).calls(),
                Self::call_of(event),
                |file: Seq<u8>, ran: RanLists|
                    are_of(ran.takes, Self::file_takes(file)) ==> Self::file_ran(file, ran),
            ),
            !(r matches Ok(Waited::Done)) ==> final(self).calls() == old(self).calls(),
    ;

    /// Begins to copy `array` to the host. The array may be donated or freed at once: the host gets
    /// what it held at this call [measured, 10 of 10 each; the header says it of a freed one
    /// alone]. The host memory is the reading's until the event is over. An error of the library is
    /// `Uncertain`, as in [`to_device`](Self::to_device).
    fn read(&mut self, array: &Self::Array) -> (r: Result<
        (Self::Reading, Self::Event),
        CopyNotDone,
    >)
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            r matches Ok(x) ==> {
                &&& Self::read_on(&x.0) == old(self).device() && Self::made_by(&x.1) == old(
                    self,
                ).device()
                &&& Self::read_by(&x.0) == old(self).calls().len() && Self::call_of(&x.1) == old(
                    self,
                ).calls().len()
                &&& final(self).calls() == old(self).calls().push(
                    CallMade::Read { array: array.holds() },
                )
            },
            r matches Err(CopyNotDone::Refused(_)) ==> final(self).calls() == old(self).calls(),
            r matches Err(CopyNotDone::Uncertain(_)) ==> final(self).calls() == old(
                self,
            ).calls().push(CallMade::MayHaveRun),
    ;

    /// The bytes that a read-back brought: those of the array. The caller has seen the end of its
    /// event.
    fn bytes(&mut self, reading: Self::Reading) -> (r: Result<Vec<u8>, DriverError>)
        requires
            Self::read_on(&reading) == old(self).device(),
            call_ended(old(self).calls(), Self::read_by(&reading)),
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            final(self).calls() == old(self).calls(),
            r matches Ok(v) ==> (old(self).calls()[Self::read_by(&reading)] matches CallMade::Read {
                array,
            } && v@ == array.bytes),
    ;

    /// Gives an array's memory back, once all that was begun with it is over \[header\]. It does
    /// not wait for that.
    fn free(&mut self, array: Self::Array) -> (r: Result<(), DriverError>)
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            final(self).calls() == old(self).calls(),
    ;

    /// Unloads a program \[header\]. No execution of it is running: the caller sees to it, and
    /// nothing says what comes of one that is [not shown].
    fn unload(&mut self, program: Self::Program) -> (r: Result<(), DriverError>)
        ensures
            final(self).device() == old(self).device(),
            final(self).chip_count() == old(self).chip_count(),
            final(self).calls() == old(self).calls(),
    ;

    /// Closes the device. **It promises nothing**: the header says that the client is shut down,
    /// and not that no work of this process runs on the chips any more. Whoever has to know that
    /// waits for every end first. A driver refuses while a copy to a chip still runs, also one
    /// whose event was dropped, but does not promise to see it.
    fn close(self) -> Result<(), DriverError>;
}

} // verus!
