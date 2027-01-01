//! `ProgramDriver` over the PJRT binding ([`TpuDriver`]), with its promises checked over those of
//! one library call each.
//!
//! **A call takes the open device out of the driver and puts it back.** A call of the library that
//! panics leaves the driver without one, and every later call is refused then: a device of which
//! nobody knows what it does is not used again.
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use coral_driver_pjrt::client::Plugin;
#[cfg(verus_keep_ghost)]
use coral_driver_pjrt::library::LibraryCall;
use coral_driver_pjrt::library::{Pjrt, PluginCalls};
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, CompiledProgram, ProgramSignature, Waited,
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::driver::saw_end;
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use coral_backend_compiled_driver::refusal::{
    CopyNotDone, DriverError, DriverWhy, ExecuteError, Executed,
};
use coral_backend_compiled_model::calls::CallMade;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;
use vstd::resource::map::GhostMapAuth;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

use crate::objects::checks::given_back;
use crate::objects::device::{after, refusal, said, OpenDevice, Questions};
use crate::objects::kinds::chips_taken;
#[cfg(verus_keep_ghost)]
use crate::objects::kinds::target_of;
use crate::objects::{TpuArray, TpuEvent, TpuProgram, TpuReading};
use crate::plain::{PlainHelp, PlainRust};
#[cfg(verus_keep_ghost)]
use crate::told::*;

impl<L: PluginCalls, H: PlainHelp> TpuDriver<L, H> {
    /// The library, for the tests that ask what it was told.
    #[cfg(test)]
    pub(crate) fn library(&self) -> &L {
        &self.open.as_ref().expect("an open device").library
    }

    /// What asking which of a program's arrays the library took has cost so far.
    pub fn questions(&self, program: &TpuProgram<L>) -> Option<Questions> {
        self.open.as_ref()?.questions.get(program.number).copied()
    }
}

verus! {

/// The open device.
pub struct TpuDriver<L: PluginCalls = Pjrt, H: PlainHelp = PlainRust> {
    open: Option<OpenDevice<L>>,
    help: PhantomData<H>,
}

/// Why `chips` name no device, whatever the plugin has.
fn chips_wrong(chips: &[i32]) -> (r: Option<DriverWhy>)
    ensures
        r is None ==> chips@.len() > 0,
{
    if chips.is_empty() {
        return Some(DriverWhy::Words("no chip is named".to_owned()));
    }
    let mut at = 0;
    while at < chips.len()
        decreases chips@.len() - at,
    {
        let mut before = 0;
        while before < at
            invariant
                before <= at < chips@.len(),
            decreases at - before,
        {
            if chips[before] == chips[at] {
                return Some(DriverWhy::ChipTwice { id: chips[at] });
            }
            before += 1;
        }
        at += 1;
    }
    None
}

/// An earlier call of the library panicked, so nobody knows what the device does.
fn gone() -> DriverError {
    let words =
        "an earlier call of the library did not come back, and the device is not used again";
    refusal(DriverWhy::Words(words.to_owned()))
}

impl TpuDriver {
    /// Makes the client of an open plugin and takes the chips, by their ids in the plugin, in the
    /// programs' order. The driver has got no call yet.
    pub fn open_on(plugin: Plugin, chips: &[i32]) -> (r: Result<TpuDriver, DriverError>)
        ensures
            r matches Ok(d) ==> d.calls().len() == 0 && d.chip_count() == chips@.len(),
    {
        // Before the client takes the chips for this process.
        if let Some(why) = chips_wrong(chips) {
            return Err(refusal(why));
        }
        match Pjrt::open(plugin) {
            Ok(library) => TpuDriver::over(library, chips),
            Err(e) => Err(said("making the client", e)),
        }
    }
}

impl<L: PluginCalls, H: PlainHelp> TpuDriver<L, H> {
    /// **Its list of calls is told from the library's**, as long as it has the library.
    #[verifier::type_invariant]
    closed spec fn as_told(&self) -> bool {
        self.open matches Some(open) ==> open.ok()
    }

    /// The library's list of calls, and the place in it from which on the calls are this driver's.
    pub closed spec fn library_calls(&self) -> (Seq<LibraryCall>, int) {
        match self.open {
            Some(open) => (open.library.calls(), open.from@),
            None => (Seq::empty(), 0),
        }
    }

    /// Which call of the library each entry of its list is.
    closed spec fn at(&self) -> Seq<CallAt> {
        match self.open {
            Some(open) => open.at@,
            None => Seq::empty(),
        }
    }

    /// **What the driver says that it did is what the library was asked to do**: each entry is one
    /// call of the library, an end is told only once every chip's part is over, and nothing was
    /// begun that is not written down.
    pub proof fn theorem_told_from_the_library(tracked &self)
        ensures
            exists|at: Seq<CallAt>| #[trigger]
                told_from(self.library_calls().0, self.library_calls().1, self.calls(), at),
    {
        use_type_invariant(self);
        if self.open is None {
            reveal(told_from);
        }
        assert(told_from(self.library_calls().0, self.library_calls().1, self.calls(), self.at()));
    }

    /// The chips `chips` of an open library, by their ids in it and in the programs' order, as one
    /// device. It has got no call yet. **Its target is that of the kind which the library tells of
    /// every one of them.**
    pub fn over(library: L, chips: &[i32]) -> (r: Result<Self, DriverError>)
        ensures
            r matches Ok(d) ==> d.calls().len() == 0 && d.chip_count() == chips@.len(),
            r matches Ok(d) ==> forall|i: int|
                0 <= i < chips@.len() ==> target_of(library.kind_of(#[trigger] chips@[i])) == Some(
                    d.device_target(),
                ),
    {
        let found = match chips_wrong(chips) {
            Some(why) => Err(refusal(why)),
            None => chips_taken(&library, chips),
        };
        match found {
            Ok((places, target)) => {
                let ghost from = library.calls().len() as int;
                let tracked marks;
                proof {
                    marks = GhostMapAuth::new(Map::empty()).0;
                    reveal(told_from);
                    reveal(marks_are);
                }
                let client = library.number();
                let open = OpenDevice {
                    library,
                    client,
                    chips: places,
                    target,
                    questions: Vec::new(),
                    copies: Vec::new(),
                    from: Ghost(from),
                    told: Ghost(Seq::empty()),
                    at: Ghost(Seq::empty()),
                    marks: Tracked(marks),
                };
                Ok(TpuDriver { open: Some(open), help: PhantomData })
            },
            Err(why) => Err(after(why, "closing the client", library.close())),
        }
    }
}

impl<L: PluginCalls, H: PlainHelp> KeepsCalls for TpuDriver<L, H> {
    closed spec fn calls(&self) -> Seq<CallMade> {
        match self.open {
            Some(open) => open.told@,
            None => Seq::empty(),
        }
    }

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    open spec fn file_ran(file: Seq<u8>, ran: RanLists) -> bool {
        L::file_ran(file, ran)
    }
}

impl<L: PluginCalls, H: PlainHelp> ProgramDriver for TpuDriver<L, H> {
    type Program = TpuProgram<L>;

    type Array = TpuArray<L>;

    type Event = TpuEvent<L>;

    type Reading = TpuReading<L>;

    closed spec fn chip_count(&self) -> int {
        match self.open {
            Some(open) => open.chips@.len() as int,
            None => 0,
        }
    }

    closed spec fn device_target(&self) -> Seq<char> {
        match self.open {
            Some(open) => open.target@,
            None => ""@,
        }
    }

    closed spec fn device(&self) -> Loc {
        match self.open {
            Some(open) => open.marks@.id(),
            None => arbitrary(),
        }
    }

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    open spec fn file_takes(file: Seq<u8>) -> Seq<ArrayKind> {
        L::file_takes(file)
    }

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    closed spec fn file(p: &TpuProgram<L>) -> Seq<u8> {
        L::file(&p.executable)
    }

    closed spec fn takes_and_gives(p: &TpuProgram<L>) -> SignatureView {
        p.signature.kinds()
    }

    closed spec fn made_by(e: &TpuEvent<L>) -> Loc {
        e.mark@.id()
    }

    closed spec fn call_of(e: &TpuEvent<L>) -> int {
        e.mark@@.0
    }

    closed spec fn read_on(r: &TpuReading<L>) -> Loc {
        r.mark@.id()
    }

    closed spec fn read_by(r: &TpuReading<L>) -> int {
        r.mark@@.0
    }

    fn chips(&self) -> usize {
        match &self.open {
            Some(open) => open.chips.len(),
            None => 0,
        }
    }

    fn target(&self) -> String {
        match &self.open {
            Some(open) => open.target.to_owned(),
            None => "".to_owned(),
        }
    }

    fn load(&mut self, compiled: &CompiledProgram) -> Result<TpuProgram<L>, DriverError> {
        proof {
            use_type_invariant(&*self);
        }
        let Some(mut open) = self.open.take() else {
            return Err(gone());
        };
        let r = open.load::<H>(compiled);
        self.open = Some(open);
        r
    }

    fn signature<'a>(&self, program: &'a TpuProgram<L>) -> &'a ProgramSignature {
        &program.signature
    }

    fn to_device(&mut self, chip: usize, bytes: Arc<Vec<u8>>, of: &ArrayType) -> Result<
        (TpuArray<L>, TpuEvent<L>),
        CopyNotDone,
    > {
        proof {
            use_type_invariant(&*self);
        }
        let Some(mut open) = self.open.take() else {
            return Err(CopyNotDone::Refused(gone()));
        };
        let r = open.send(chip, bytes, of);
        self.open = Some(open);
        r
    }

    fn execute(
        &mut self,
        program: &TpuProgram<L>,
        inputs: Vec<ChipArguments<'_, TpuArray<L>>>,
    ) -> Executed<TpuArray<L>, TpuEvent<L>> {
        proof {
            use_type_invariant(&*self);
        }
        let Some(mut open) = self.open.take() else {
            return Err(ExecuteError::Refused { why: gone(), donated: given_back(inputs) });
        };
        let r = open.execute::<H>(program, inputs);
        self.open = Some(open);
        r
    }

    fn ready(&mut self, event: &TpuEvent<L>) -> Result<bool, DriverError> {
        proof {
            use_type_invariant(&*self);
        }
        let Some(mut open) = self.open.take() else {
            return Err(gone());
        };
        let r = open.ready(event);
        self.open = Some(open);
        r
    }

    fn wait(&mut self, event: &TpuEvent<L>, limit: Duration) -> Result<Waited, DriverError> {
        proof {
            use_type_invariant(&*self);
        }
        let Some(mut open) = self.open.take() else {
            return Err(gone());
        };
        let r = open.wait::<H>(event, limit);
        self.open = Some(open);
        r
    }

    fn read(&mut self, array: &TpuArray<L>) -> Result<(TpuReading<L>, TpuEvent<L>), CopyNotDone> {
        proof {
            use_type_invariant(&*self);
        }
        let Some(mut open) = self.open.take() else {
            return Err(CopyNotDone::Refused(gone()));
        };
        let r = open.read(array);
        self.open = Some(open);
        r
    }

    fn bytes(&mut self, reading: TpuReading<L>) -> Result<Vec<u8>, DriverError> {
        proof {
            use_type_invariant(&*self);
        }
        match &self.open {
            Some(open) => open.bytes(reading),
            None => Err(gone()),
        }
    }

    fn free(&mut self, array: TpuArray<L>) -> Result<(), DriverError> {
        proof {
            use_type_invariant(&*self);
        }
        match &self.open {
            Some(open) => open.free(array),
            None => Err(gone()),
        }
    }

    fn unload(&mut self, program: TpuProgram<L>) -> Result<(), DriverError> {
        proof {
            use_type_invariant(&*self);
        }
        match &self.open {
            Some(open) => open.unload(program),
            None => Err(gone()),
        }
    }

    fn close(self) -> Result<(), DriverError> {
        proof {
            use_type_invariant(&self);
        }
        match self.open {
            Some(open) => open.close(),
            None => Err(gone()),
        }
    }
}

} // verus!
