//! **The open device** ([`OpenDevice`]): the library, the chips, and the one place that calls it
//! for an execution, a copy or an end. With each call the driver's own list of calls grows by what
//! it was, and [`told_from`](crate::told::told_from) holds after each.
use std::sync::Arc;
use std::time::Duration;

#[cfg(verus_keep_ghost)]
use coral_driver_pjrt::library::{number_of, *};
use coral_driver_pjrt::library::{LibraryCall, OnDevice, PluginCalls};
use coral_driver_pjrt::PjrtError;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::*;
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ChipArrays, CompiledProgram, Element, Execution, ProgramSignature,
    Waited,
};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::driver::saw_end;
use coral_backend_compiled_driver::refusal::{
    ArgumentWrong, CopyNotDone, DriverError, DriverWhy, ExecuteError, Executed, NotPutBack,
};
use coral_backend_compiled_model::calls::CallMade;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
use coral_backend_compiled_model::calls::ArrayKind;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;
use vstd::resource::map::{GhostMapAuth, GhostPersistentPointsTo};

use crate::objects::checks::*;
use crate::objects::{LibraryEvents, TpuArray, TpuEvent, TpuProgram, TpuReading};
use crate::plain::PlainHelp;
#[cfg(verus_keep_ghost)]
use crate::told::*;
use crate::told::CallAt;

verus! {

/// After how many executions of a program the library was asked which arrays it took, one call for
/// each argument of each chip, and how long that took. `None`: it was not asked yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Questions {
    /// The executions.
    pub executions: u32,
    /// The time.
    pub took: Option<Duration>,
}

/// The arrays are asked after this many executions of each program, and no more. One question takes
/// about 0.2 microseconds, and a step has thousands: half a millisecond in each step.
///
/// So the question finds a fault early, and nothing rests on it. A donated array that a later
/// execution leaves is destroyed here, and nobody can name it. A lent one that a later execution
/// takes fails the next execution that is given it, which is uncertain then. That the library
/// refuses such an array was seen of a donated one ("Donation requested for invalid buffer", libtpu
/// 0.0.55). The lent case rests on the same sentence, and was not seen: no program here ever took a
/// lent array.
pub(super) const ASKED_EXECUTIONS: u32 = 2;

/// The library, open, and what the driver knows of its calls.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost fields, read by Verus only"))]
pub(super) struct OpenDevice<L: PluginCalls> {
    pub(super) library: L,
    /// The library's number for itself, which its programs and arrays carry.
    pub(super) client: u64,
    /// The chips' places in the library's list.
    pub(super) chips: Vec<usize>,
    /// The target that they are, by the library's word for their kind.
    pub(super) target: &'static str,
    /// What was asked of each program, by its number.
    pub(super) questions: Vec<Questions>,
    /// The arrivals of the copies to the chips that were not seen to end, in the order of the
    /// sending: events of the driver's own, beside those that its callers have, so that a close
    /// knows of a copy whose event was dropped.
    pub(super) copies: Vec<L::Event>,
    /// The library's calls before this one are not the driver's.
    pub(super) from: Ghost<int>,
    /// The driver's list of calls.
    pub(super) told: Ghost<Seq<CallMade>>,
    /// Which call of the library each entry of it is.
    pub(super) at: Ghost<Seq<CallAt>>,
    /// The same as a map that no call takes anything out of, so that an event keeps what it says
    /// for good. Its name is the device's.
    pub(super) marks: Tracked<GhostMapAuth<int, CallAt>>,
}

/// Destroys an event. Nothing is lost but its own few bytes, and nobody is left to tell.
fn forget<L: PluginCalls>(event: L::Event) {
    if L::forget(event).is_err() {
        // The work that it told of goes on as before.
    }
}

/// The library's error, with what was asked of it.
pub(super) fn said(what: &'static str, e: PjrtError) -> DriverError {
    DriverError { code: e.code, why: DriverWhy::Asked { what, said: e.message }, then: None }
}

/// The failure of the work of event `at`.
fn failed(at: usize, e: PjrtError) -> DriverError {
    DriverError { code: e.code, why: DriverWhy::EventFailed { at, said: e.message }, then: None }
}

/// A refusal of the driver's own.
pub(super) fn refusal(why: DriverWhy) -> DriverError {
    DriverError { code: 0, why, then: None }
}

/// `first`, and with it the error of putting back what was open, if that failed too.
pub(super) fn after(
    first: DriverError,
    what: &'static str,
    put_back: Result<(), PjrtError>,
) -> DriverError {
    match put_back {
        Ok(()) => first,
        Err(e) => {
            let said = e.message.concat(" (PJRT code ").concat(e.code.to_string().as_str()).concat(
                ")",
            );
            DriverError {
                code: first.code,
                why: first.why,
                then: Some(Box::new(NotPutBack { what, said })),
            }
        },
    }
}

/// The library's answer has a list for each chip, a result for each output, and an event for each
/// chip.
fn answer_wrong<B>(outputs: &[OnDevice<B>], events: usize, chips: usize, gives: usize) -> (r:
    Option<DriverWhy>)
    ensures
        r is None ==> outputs@.len() == chips && events == chips && forall|c: int|
            0 <= c < outputs@.len() ==> (#[trigger] outputs@[c]).buffers@.len() == gives,
{
    let mut results: Vec<usize> = Vec::with_capacity(outputs.len());
    let mut right = outputs.len() == chips && events == chips;
    let mut c = 0;
    while c < outputs.len()
        invariant
            c <= outputs@.len(),
            right ==> outputs@.len() == chips && events == chips && forall|d: int|
                0 <= d < c ==> (#[trigger] outputs@[d]).buffers@.len() == gives,
        decreases outputs@.len() - c,
    {
        right = right && outputs[c].buffers.len() == gives;
        results.push(outputs[c].buffers.len());
        c += 1;
    }
    if right {
        None
    } else {
        Some(DriverWhy::Answer { results, events, chips, gives })
    }
}

/// Destroys what is left of the donated arrays. Their memory is the program's now, and what is left
/// is the library's object, one for each donated array of each execution.
fn destroy_donated<L: PluginCalls>(
    library: &L,
    client: u64,
    inputs: Vec<ChipArguments<'_, TpuArray<L>>>,
) -> Option<DriverError>
    requires
        client == library.client(),
{
    for own in inputs
        invariant
            client == library.client(),
    {
        for array in donated_in(own.arguments)
            invariant
                client == library.client(),
        {
            proof {
                use_type_invariant(&array);
            }
            // None is of another client: the arguments were compared before.
            if array.client == client {
                if let Err(e) = library.destroy_buffer(array.buffer) {
                    return Some(said("destroying what is left of a donated array", e));
                }
            }
        }
    }
    None
}

impl<L: PluginCalls> OpenDevice<L> {
    /// Its list is told from the library's, and its map is the same list.
    pub(super) open(super) spec fn ok(&self) -> bool {
        &&& self.chips@.len() > 0 && self.client == self.library.client()
        &&& told_from(self.library.calls(), self.from@, self.told@, self.at@)
        &&& marks_are(self.marks@@, self.at@)
        &&& forall|k: int|
            0 <= k < self.at@.len() ==> (#[trigger] self.at@[k]).client == self.library.client()
        &&& self.copies_ok()
    }

    /// The events that it keeps are of its own library.
    pub(super) open(super) spec fn copies_ok(&self) -> bool {
        forall|i: int|
            0 <= i < self.copies@.len() ==> L::made_by(#[trigger] &self.copies@[i])
                == self.library.client()
    }

    /// The same device, with the same chips.
    pub(super) open(super) spec fn same_device(&self, was: &Self) -> bool {
        &&& self.marks@.id() == was.marks@.id()
        &&& self.chips@ == was.chips@ && self.client == was.client
        &&& self.library.client() == was.library.client()
    }

    /// Writes down the library's last call as `made`, and gives its mark.
    fn note(
        &mut self,
        made: Ghost<CallMade>,
        parts: Ghost<int>,
        before: Ghost<Seq<LibraryCall>>,
    ) -> (r: Tracked<GhostPersistentPointsTo<int, CallAt>>)
        requires
            old(self).chips@.len() > 0 && old(self).client == old(self).library.client(),
            old(self).copies_ok(),
            told_from(before@, old(self).from@, old(self).told@, old(self).at@),
            marks_are(old(self).marks@@, old(self).at@),
            forall|k: int|
                0 <= k < old(self).at@.len() ==> (#[trigger] old(self).at@[k]).client == old(
                    self,
                ).library.client(),
            old(self).library.calls() == before@.push(old(self).library.calls().last()),
            parts@ >= 1,
            one_told(
                old(self).library.calls(),
                made@,
                CallAt {
                    client: old(self).library.client(),
                    call: before@.len() as int,
                    parts: parts@,
                },
            ),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            final(self).library == old(self).library,
            final(self).copies == old(self).copies,
            final(self).told@ == old(self).told@.push(made@),
            r@.id() == final(self).marks@.id(),
            r@@ == (
                old(self).told@.len() as int,
                CallAt {
                    client: old(self).library.client(),
                    call: before@.len() as int,
                    parts: parts@,
                },
            ),
    {
        let ghost a = CallAt {
            client: self.library.client(),
            call: before@.len() as int,
            parts: parts@,
        };
        proof {
            reveal(told_from);
            assert(self.at@.len() == self.told@.len());
            lemma_told_next(
                before@,
                self.library.calls().last(),
                self.from@,
                self.told@,
                self.at@,
                made@,
                a,
            );
        }
        let tracked m;
        proof {
            m = mark_next(self.marks.borrow_mut(), self.at@, a);
            self.at@ = self.at@.push(a);
            self.told@ = self.told@.push(made@);
        }
        Tracked(m)
    }

    /// Which of the arrays the library took: every donated one, and no lent one. Asked after the
    /// first executions of a program alone.
    fn taken_wrong<H: PlainHelp>(
        &mut self,
        number: usize,
        inputs: &[ChipArguments<'_, TpuArray<L>>],
        kinds: Ghost<Seq<ArrayKind>>,
    ) -> (r: Option<DriverError>)
        requires
            all_right(inputs@, old(self).library.client(), old(self).chips@, kinds@),
        ensures
            *final(self) == (OpenDevice { questions: final(self).questions, ..*old(self) }),
    {
        if number >= self.questions.len() || self.questions[number].executions >= ASKED_EXECUTIONS {
            return None;
        }
        let before = self.questions[number];
        let start = H::now();
        let mut chip = 0;
        while chip < inputs.len()
            invariant
                *self == *old(self),
                all_right(inputs@, self.library.client(), self.chips@, kinds@),
                number < self.questions@.len(),
                before.executions < ASKED_EXECUTIONS,
            decreases inputs@.len() - chip,
        {
            let own = &inputs[chip].arguments;
            let mut at = 0;
            while at < own.len()
                invariant
                    *self == *old(self),
                    all_right(inputs@, self.library.client(), self.chips@, kinds@),
                    chip < inputs@.len() && own@ == inputs@[chip as int].arguments@,
                decreases own@.len() - at,
            {
                let (array, donated) = array_of_argument(&own[at]);
                proof {
                    reveal(all_right);
                    reveal(own_right);
                    use_type_invariant(array);
                    assert(inputs@[chip as int].arguments@[at as int] == own@[at as int]);
                }
                match self.library.is_deleted(&array.buffer) {
                    Err(e) => return Some(said("asking whether an array was taken", e)),
                    Ok(taken) => if taken != donated {
                        let wrong = ArgumentWrong::Taken { chip, at, donated };
                        return Some(refusal(DriverWhy::Argument(Box::new(wrong))));
                    },
                }
                at += 1;
            }
            chip += 1;
        }
        self.questions[number] = Questions {
            executions: before.executions + 1,
            took: Some(H::passed(before.took, &start)),
        };
        None
    }

    /// Why a loaded program is not the one of `signature`, if it is not.
    fn compare<H: PlainHelp>(&self, executable: &L::Program, signature: &ProgramSignature) -> (r:
        Result<(), DriverError>)
        requires
            self.ok(),
            L::client_of_program(executable) == self.library.client(),
        ensures
            r is Ok ==> L::places(executable) == self.chips@.map_values(|n: usize| n as int)
                && L::output_kinds(executable) == signature.kinds().outputs && rows_are_replicas(
                L::replicas(executable),
                self.chips@.len() as int,
            ),
    {
        let runs_on = match self.library.runs_on(executable) {
            Ok(runs_on) => runs_on,
            Err(e) => return Err(said("the program's devices", e)),
        };
        if self.chips.len() > i32::MAX as usize {
            return Err(
                refusal(DriverWhy::Words("the device has more chips than can be named".to_owned())),
            );
        }
        let ids = match self.library.logical_ids(executable) {
            Ok(ids) => ids,
            Err(e) => return Err(said("the program's replicas", e)),
        };
        let gives = match self.library.outputs(executable) {
            Ok(gives) => gives,
            Err(e) => return Err(said("the program's outputs", e)),
        };
        let (format, bytes) = match self.library.optimized(executable) {
            Ok(form) => form,
            Err(e) => return Err(said("the program's own form", e)),
        };
        let takes = match H::inputs_of(format.as_str(), bytes.as_slice()) {
            Ok(takes) => takes,
            Err(why) => {
                let what = "the program does not tell its inputs";
                return Err(refusal(DriverWhy::Asked { what, said: why }));
            },
        };
        match program_wrong(signature, &self.chips, &runs_on, &takes, &gives) {
            Some(wrong) => Err(refusal(DriverWhy::Program(Box::new(wrong)))),
            None => match replica_wrong(ids.as_slice(), self.chips.len()) {
                Some(wrong) => Err(refusal(DriverWhy::Program(Box::new(wrong)))),
                None => self.compare_layouts::<H>(executable, signature),
            },
        }
    }

    /// **Compares how the library lays out on a chip what the program takes and gives with how it
    /// lays out an array that the host sends.** An array that lies otherwise has the right size and
    /// is read as other numbers. What a program gives, the next one takes without the host, so it
    /// is compared too.
    fn compare_layouts<H: PlainHelp>(
        &self,
        executable: &L::Program,
        signature: &ProgramSignature,
    ) -> Result<(), DriverError>
        requires
            self.ok(),
            L::client_of_program(executable) == self.library.client(),
    {
        let (takes, gives) = match self.library.layouts(executable) {
            Ok(laid) => laid,
            Err(e) => return Err(said("how the program's arrays lie on a chip", e)),
        };
        let mut sent: Vec<String> = Vec::new();
        let mut at = 0;
        while at < signature.inputs.len()
            decreases signature.inputs@.len() - at,
        {
            match self.host_layout(&signature.inputs[at].of) {
                Ok(laid) => sent.push(laid),
                Err(why) => return Err(why),
            }
            at += 1;
        }
        if let Some(why) = H::laid_otherwise("input", takes.as_slice(), sent.as_slice()) {
            return Err(refusal(DriverWhy::Words(why)));
        }
        let mut sent: Vec<String> = Vec::new();
        let mut at = 0;
        while at < signature.outputs.len()
            decreases signature.outputs@.len() - at,
        {
            match self.host_layout(&signature.outputs[at]) {
                Ok(laid) => sent.push(laid),
                Err(why) => return Err(why),
            }
            at += 1;
        }
        match H::laid_otherwise("output", gives.as_slice(), sent.as_slice()) {
            Some(why) => Err(refusal(DriverWhy::Words(why))),
            None => Ok(()),
        }
    }

    /// The library's word for how an array lies on a chip that the host sends.
    fn host_layout(&self, of: &ArrayType) -> Result<String, DriverError> {
        let dims = match signed_lengths(of) {
            Some(dims) => dims,
            None => return Err(refusal(DriverWhy::LengthTooLarge { of: copied(of) })),
        };
        match self.library.host_layout(buffer_type(of.element), dims.as_slice()) {
            Ok(laid) => Ok(laid),
            Err(e) => Err(said("how an array from the host lies on a chip", e)),
        }
    }

    /// Loads a program.
    pub(super) fn load<H: PlainHelp>(&mut self, compiled: &CompiledProgram) -> (r: Result<
        TpuProgram<L>,
        DriverError,
    >)
        requires
            old(self).ok(),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            final(self).told@ == old(self).told@,
            r matches Ok(p) ==> L::file(&p.executable) == spec_sha256(compiled.bytes@)
                && p.signature.kinds() == compiled.signature.kinds(),
    {
        let signature = signature_copied(&compiled.signature);
        let mut lent: Vec<i64> = Vec::new();
        let mut at = 0;
        while at < signature.inputs.len()
            invariant
                old(self).ok(),
                *self == *old(self),
            decreases signature.inputs@.len() - at,
        {
            if !signature.inputs[at].donated {
                if at > i64::MAX as usize {
                    let words = "the program takes more inputs than can be named".to_owned();
                    return Err(refusal(DriverWhy::Words(words)));
                }
                lent.push(at as i64);
            }
            at += 1;
        }
        let executable = match self.library.load(compiled.bytes.as_slice()) {
            Ok(executable) => executable,
            Err(e) => return Err(said("loading the program", e)),
        };
        match self.compare::<H>(&executable, &signature) {
            Ok(()) => {
                let places = self.chips.clone();
                assert(places@ =~= self.chips@);
                let number = self.questions.len();
                self.questions.push(Questions { executions: 0, took: None });
                Ok(TpuProgram { executable, signature, lent, client: self.client, places, number })
            },
            Err(why) => {
                let put_back = self.library.unload(executable);
                Err(after(why, "unloading the program", put_back))
            },
        }
    }

    /// Forgets the copies that are over, from the first one on, so that the list stays as long as
    /// what is on its way.
    fn forget_arrived(&mut self)
        requires
            old(self).ok(),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            final(self).told@ == old(self).told@,
    {
        while !self.copies.is_empty()
            invariant
                self.ok(),
                self.same_device(&*old(self)),
                self.told@ == old(self).told@,
            decreases self.copies@.len(),
        {
            let ghost was = *self;
            assert(L::made_by(&self.copies@[0]) == self.library.client());
            let runs = match self.library.ready(&self.copies[0]) {
                Ok(over) => !over,
                // A copy that failed does not run.
                Err(_) => false,
            };
            proof {
                reveal(nothing_begun);
                self.lemma_nothing_begun(&was);
            }
            if runs {
                return;
            }
            forget::<L>(self.copies.remove(0));
        }
    }

    /// Brings bytes to a chip.
    pub(super) fn send(&mut self, chip: usize, bytes: Arc<Vec<u8>>, of: &ArrayType) -> (r: Result<
        (TpuArray<L>, TpuEvent<L>),
        CopyNotDone,
    >)
        requires
            old(self).ok(),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            r matches Ok(x) ==> {
                &&& x.0.holds() == (ChipBytes { chip: chip as int, kind: of.kind(), bytes: bytes@ })
                &&& x.1.mark@.id() == old(self).marks@.id()
                &&& x.1.mark@@.0 == old(self).told@.len()
                &&& final(self).told@ == old(self).told@.push(CallMade::Sent { array: x.0.holds() })
            },
            r matches Err(CopyNotDone::Refused(_)) ==> final(self).told@ == old(self).told@,
            r matches Err(CopyNotDone::Uncertain(_)) ==> final(self).told@ == old(self).told@.push(
                CallMade::MayHaveRun,
            ),
    {
        if chip >= self.chips.len() {
            return Err(
                CopyNotDone::Refused(
                    refusal(DriverWhy::NoSuchChip { chip, chips: self.chips.len() }),
                ),
            );
        }
        let given = bytes.len();
        let right = match of.bytes() {
            Some(n) => n == given as u64,
            None => false,
        };
        if !right {
            return Err(
                CopyNotDone::Refused(refusal(DriverWhy::OtherLength { given, of: copied(of) })),
            );
        }
        if let Element::Bool = of.element {
            if let Some(at) = untruth(bytes.as_slice()) {
                return Err(CopyNotDone::Refused(refusal(DriverWhy::NotTruth { at })));
            }
        }
        let dims = match signed_lengths(of) {
            Some(dims) => dims,
            None => {
                return Err(
                    CopyNotDone::Refused(refusal(DriverWhy::LengthTooLarge { of: copied(of) })),
                );
            },
        };
        let element = buffer_type(of.element);
        self.forget_arrived();
        let ghost before = self.library.calls();
        let ghost held = bytes@;
        proof {
            reveal(one_told);
            reveal(number_of);
        }
        assert(array_of(element, dims@).dims =~= of.kind().dims);
        assert(array_of(element, dims@) == of.kind());
        let place = self.chips[chip];
        let buffer = match self.library.bring(place, bytes, element, dims.as_slice()) {
            Ok(buffer) => buffer,
            Err(e) => {
                let _mark = self.note(Ghost(CallMade::MayHaveRun), Ghost(1), Ghost(before));
                return Err(CopyNotDone::Uncertain(said("bringing bytes to a chip", e)));
            },
        };
        // One for the caller, and one that the driver keeps.
        let (event, kept) = match self.library.arrival(&buffer) {
            Ok(event) => match self.library.arrival(&buffer) {
                Ok(kept) => (event, kept),
                Err(e) => {
                    forget::<L>(event);
                    let why = self.not_sent(buffer, e);
                    let _mark = self.note(Ghost(CallMade::MayHaveRun), Ghost(1), Ghost(before));
                    return Err(CopyNotDone::Uncertain(why));
                },
            },
            Err(e) => {
                let why = self.not_sent(buffer, e);
                let _mark = self.note(Ghost(CallMade::MayHaveRun), Ghost(1), Ghost(before));
                return Err(CopyNotDone::Uncertain(why));
            },
        };
        let array = TpuArray { buffer, client: self.client, chip, place, of: copied(of) };
        let mark = self.note(
            Ghost(CallMade::Sent { array: array.holds() }),
            Ghost(1),
            Ghost(before),
        );
        self.copies.push(kept);
        let all = LibraryEvents { list: vec![event] };
        Ok((array, TpuEvent { all, mark }))
    }

    /// The error of a copy whose arrival cannot be asked for. Its buffer is destroyed.
    fn not_sent(&self, buffer: L::Buffer, e: PjrtError) -> DriverError
        requires
            L::client_of(&buffer) == self.library.client(),
    {
        let why = said("asking for the arrival of an array", e);
        after(why, "destroying the array", self.library.destroy_buffer(buffer))
    }

    /// Closes the device. With a copy still on its way the client stays open, for the plugin may
    /// read the host's bytes and write the chip's.
    pub(super) fn close(self) -> Result<(), DriverError>
        requires
            self.ok(),
    {
        let mut library = self.library;
        let mut copies = self.copies;
        let ghost client = library.client();
        let count = copies.len();
        let mut running: usize = 0;
        while let Some(copy) = copies.pop()
            invariant
                library.client() == client,
                running + copies@.len() <= count,
                forall|i: int|
                    0 <= i < copies@.len() ==> L::made_by(#[trigger] &copies@[i]) == client,
            decreases copies@.len(),
        {
            if let Ok(false) = library.ready(&copy) {
                running += 1;
            }
            forget::<L>(copy);
        }
        if running > 0 {
            return Err(refusal(DriverWhy::CopiesRun { running }));
        }
        match library.close() {
            Ok(()) => Ok(()),
            Err(e) => Err(said("closing the client", e)),
        }
    }

    /// Executes a program once on every chip.
    pub(super) fn execute<H: PlainHelp>(
        &mut self,
        program: &TpuProgram<L>,
        inputs: Vec<ChipArguments<'_, TpuArray<L>>>,
    ) -> (r: Executed<TpuArray<L>, TpuEvent<L>>)
        requires
            old(self).ok(),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            r matches Ok(x) ==> {
                let kinds = program.signature.kinds();
                &&& of_kinds(given(inputs@), old(self).chips@.len() as int, kinds.inputs)
                &&& of_kinds(gave(x.outputs@), old(self).chips@.len() as int, kinds.outputs)
                &&& x.done.mark@.id() == old(self).marks@.id()
                &&& x.done.mark@@.0 == old(self).told@.len()
                &&& final(self).told@ == old(self).told@.push(
                    CallMade::RanFile {
                        file: L::file(&program.executable),
                        ran: RanLists { takes: given(inputs@), gives: gave(x.outputs@) },
                    },
                )
            },
            r matches Err(ExecuteError::Refused { why, donated }) ==> final(self).told@ == old(
                self,
            ).told@ && came_back(inputs@, donated@),
            r matches Err(ExecuteError::Uncertain(_)) ==> final(self).told@ == old(self).told@.push(
                CallMade::MayHaveRun,
            ),
    {
        proof {
            use_type_invariant(program);
        }
        if program.client != self.client || !same_places(&program.places, &self.chips) {
            let why = refusal(DriverWhy::OtherDevice);
            return Err(ExecuteError::Refused { why, donated: given_back(inputs) });
        }
        if let Some(wrong) = arguments_wrong(
            &program.signature,
            self.client,
            &self.chips,
            &inputs,
        ) {
            let why = refusal(DriverWhy::Argument(Box::new(wrong)));
            return Err(ExecuteError::Refused { why, donated: given_back(inputs) });
        }
        let ghost kinds = program.signature.kinds();
        let ghost asked = given(inputs@);
        let ghost before = self.library.calls();
        proof {
            reveal(one_told);
        }
        let buffers = buffers_of(
            &inputs,
            Ghost(self.library.client()),
            &self.chips,
            Ghost(kinds.inputs),
        );
        let begun = match self.library.execute(
            &program.executable,
            buffers,
            program.lent.as_slice(),
        ) {
            Ok(begun) => begun,
            Err(e) => {
                let _ = self.note(Ghost(CallMade::MayHaveRun), Ghost(1), Ghost(before));
                return Err(ExecuteError::Uncertain(said("executing the program", e)));
            },
        };
        let (chips, gives) = (self.chips.len(), program.signature.outputs.len());
        let mut why = None;
        if let Some(wrong) = answer_wrong(&begun.outputs, begun.done.len(), chips, gives) {
            why = Some(refusal(wrong));
        }
        let shaped = why.is_none();
        if shaped {
            why = self.taken_wrong::<H>(program.number, &inputs, Ghost(kinds.inputs));
        }
        if why.is_none() {
            why = destroy_donated(&self.library, self.client, inputs);
        }
        if let Some(why) = why {
            let _ = self.note(Ghost(CallMade::MayHaveRun), Ghost(1), Ghost(before));
            return Err(ExecuteError::Uncertain(why));
        }
        let ghost brought = chips_hold(begun.outputs@);
        let outputs = results_of(
            begun.outputs,
            self.client,
            &self.chips,
            &program.signature.outputs,
            Ghost(kinds.outputs),
        );
        let ran = Ghost(
            CallMade::RanFile {
                file: L::file(&program.executable),
                ran: RanLists { takes: asked, gives: brought },
            },
        );
        proof {
            reveal(of_kinds);
        }
        let mark = self.note(ran, Ghost(self.chips@.len() as int), Ghost(before));
        Ok(Execution { outputs, done: TpuEvent { all: LibraryEvents { list: begun.done }, mark } })
    }

    /// Whether every part of `event` is over: it asks all, so that a chip that failed is heard
    /// while another still runs. It tells no end.
    fn all_ready(&mut self, event: &TpuEvent<L>) -> (r: Result<bool, DriverError>)
        requires
            old(self).ok(),
            event.mark@.id() == old(self).marks@.id(),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            final(self).told@ == old(self).told@,
            final(self).at@ == old(self).at@,
            final(self).from@ == old(self).from@,
            r matches Ok(true) ==> nothing_begun(
                old(self).library.calls(),
                final(self).library.calls(),
            ) && old(self).library.calls().len() < final(self).library.calls().len()
                && final(self).library.calls().last() is Over && all_over(
                final(self).library.calls(),
                event.mark@@.1.call,
                event.mark@@.1.parts,
            ),
    {
        let ghost before = self.library.calls();
        let ghost a = event.mark@@.1;
        proof {
            self.lemma_mark(event);
            reveal(nothing_begun);
        }
        let mut over = true;
        let mut at = 0;
        while at < event.all.list.len()
            invariant
                at <= event.all.list@.len(),
                old(self).ok(),
                self.library.client() == old(self).library.client(),
                self.told@ == old(self).told@,
                self.at@ == old(self).at@,
                self.from@ == old(self).from@,
                self.chips@ == old(self).chips@ && self.client == old(self).client,
                self.marks == old(self).marks,
                self.copies == old(self).copies,
                before == old(self).library.calls(),
                a == event.mark@@.1,
                a.client == self.library.client(),
                event.whole(),
                nothing_begun(before, self.library.calls()),
                over && at > 0 ==> before.len() < self.library.calls().len()
                    && self.library.calls().last() is Over,
                over ==> parts_seen(self.library.calls(), a.call, at as int),
            decreases event.all.list@.len() - at,
        {
            let ghost now = self.library.calls();
            match self.library.ready(&event.all.list[at]) {
                Ok(true) => {
                    proof {
                        assert(L::part(&event.all.list@[at as int]) == (a.call, at as int));
                        assert(self.library.calls() == now.push(
                            LibraryCall::Over(a.call, at as int),
                        ));
                        lemma_one_end(before, now, a.call, at as int);
                    }
                },
                Ok(false) => over = false,
                Err(e) => {
                    proof {
                        self.lemma_nothing_begun(&*old(self));
                    }
                    return Err(failed(at, e));
                },
            }
            at += 1;
        }
        proof {
            self.lemma_nothing_begun(&*old(self));
            reveal(all_over);
        }
        Ok(over)
    }

    /// Writes down the end of the call of `event`, whose every part is over.
    fn tell_end(&mut self, event: &TpuEvent<L>, before: Ghost<Seq<LibraryCall>>)
        requires
            old(self).ok(),
            told_from(before@, old(self).from@, old(self).told@, old(self).at@),
            nothing_begun(before@, old(self).library.calls()),
            before@.len() < old(self).library.calls().len(),
            old(self).library.calls().last() is Over,
            event.mark@.id() == old(self).marks@.id(),
            all_over(old(self).library.calls(), event.mark@@.1.call, event.mark@@.1.parts),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            saw_end(
                old(self).told@,
                final(self).told@,
                event.mark@@.0,
                |file: Seq<u8>, ran: RanLists|
                    are_of(ran.takes, L::file_takes(file)) ==> L::file_ran(file, ran),
            ),
    {
        proof {
            reveal(one_told);
            self.lemma_mark(event);
            let call = event.mark@@.0;
            let calls = self.library.calls();
            let a = CallAt { client: self.library.client(), call: calls.len() - 1, parts: 1 };
            reveal(told_from);
            assert(entry_told(calls, self.told@, self.at@, call));
            if self.told@[call] is RanFile {
                self.library.an_execution_did_what_its_file_does(self.at@[call].call);
            }
            lemma_told_end(before@, calls, self.from@, self.told@, self.at@, call, a);
            let tracked _m = mark_next(self.marks.borrow_mut(), self.at@, a);
            self.at@ = self.at@.push(a);
            self.told@ = self.told@.push(CallMade::Ended { call });
        }
    }

    /// Whether an event is over.
    pub(super) fn ready(&mut self, event: &TpuEvent<L>) -> (r: Result<bool, DriverError>)
        requires
            old(self).ok(),
            event.mark@.id() == old(self).marks@.id(),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            r matches Ok(true) ==> saw_end(
                old(self).told@,
                final(self).told@,
                event.mark@@.0,
                |file: Seq<u8>, ran: RanLists|
                    are_of(ran.takes, L::file_takes(file)) ==> L::file_ran(file, ran),
            ),
            !(r matches Ok(true)) ==> final(self).told@ == old(self).told@,
    {
        let ghost before = self.library.calls();
        let over = self.all_ready(event)?;
        if over {
            self.tell_end(event, Ghost(before));
        }
        Ok(over)
    }

    /// Waits for an event.
    pub(super) fn wait<H: PlainHelp>(&mut self, event: &TpuEvent<L>, limit: Duration) -> (r: Result<
        Waited,
        DriverError,
    >)
        requires
            old(self).ok(),
            event.mark@.id() == old(self).marks@.id(),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            r matches Ok(Waited::Done) ==> saw_end(
                old(self).told@,
                final(self).told@,
                event.mark@@.0,
                |file: Seq<u8>, ran: RanLists|
                    are_of(ran.takes, L::file_takes(file)) ==> L::file_ran(file, ran),
            ),
            !(r matches Ok(Waited::Done)) ==> final(self).told@ == old(self).told@,
    {
        let start = H::now();
        let ghost before = self.library.calls();
        let ghost a = event.mark@@.1;
        proof {
            self.lemma_mark(event);
            reveal(nothing_begun);
        }
        let mut at = 0;
        while at < event.all.list.len()
            invariant
                at <= event.all.list@.len(),
                old(self).ok(),
                event.mark@.id() == old(self).marks@.id(),
                self.library.client() == old(self).library.client(),
                self.told@ == old(self).told@,
                self.at@ == old(self).at@,
                self.from@ == old(self).from@,
                self.chips@ == old(self).chips@ && self.client == old(self).client,
                self.marks == old(self).marks,
                self.copies == old(self).copies,
                before == old(self).library.calls(),
                a == event.mark@@.1,
                a.client == self.library.client(),
                event.whole(),
                nothing_begun(before, self.library.calls()),
                at > 0 ==> before.len() < self.library.calls().len()
                    && self.library.calls().last() is Over,
                parts_seen(self.library.calls(), a.call, at as int),
            decreases event.all.list@.len() - at,
        {
            let ghost now = self.library.calls();
            let left = H::left(limit, &start);
            match self.library.wait(&event.all.list[at], left) {
                Ok(true) => {
                    proof {
                        assert(L::part(&event.all.list@[at as int]) == (a.call, at as int));
                        assert(self.library.calls() == now.push(
                            LibraryCall::Over(a.call, at as int),
                        ));
                        lemma_one_end(before, now, a.call, at as int);
                    }
                },
                Ok(false) => {
                    proof {
                        self.lemma_nothing_begun(&*old(self));
                    }
                    // A chip that waits for one that failed never ends: say the failure, not the
                    // wait.
                    let _ = self.all_ready(event)?;
                    return Ok(Waited::Late);
                },
                Err(e) => {
                    proof {
                        self.lemma_nothing_begun(&*old(self));
                    }
                    return Err(failed(at, e));
                },
            }
            at += 1;
        }
        proof {
            self.lemma_nothing_begun(&*old(self));
            reveal(all_over);
        }
        self.tell_end(event, Ghost(before));
        Ok(Waited::Done)
    }

    /// Begins to copy an array to the host.
    pub(super) fn read(&mut self, array: &TpuArray<L>) -> (r: Result<
        (TpuReading<L>, TpuEvent<L>),
        CopyNotDone,
    >)
        requires
            old(self).ok(),
        ensures
            final(self).ok(),
            final(self).same_device(&*old(self)),
            r matches Ok(x) ==> {
                &&& x.0.mark@.id() == old(self).marks@.id() && x.1.mark@.id() == old(
                    self,
                ).marks@.id()
                &&& x.0.mark@@.0 == old(self).told@.len() && x.1.mark@@.0 == old(self).told@.len()
                &&& final(self).told@ == old(self).told@.push(
                    CallMade::Read { array: array.holds() },
                )
            },
            r matches Err(CopyNotDone::Refused(_)) ==> final(self).told@ == old(self).told@,
            r matches Err(CopyNotDone::Uncertain(_)) ==> final(self).told@ == old(self).told@.push(
                CallMade::MayHaveRun,
            ),
    {
        proof {
            use_type_invariant(array);
            reveal(one_told);
        }
        let ghost before = self.library.calls();
        if array.client != self.client {
            return Err(CopyNotDone::Refused(refusal(DriverWhy::OtherDevice)));
        }
        let (read, event) = match self.library.read(&array.buffer) {
            Ok(x) => x,
            Err(e) => {
                let _mark = self.note(Ghost(CallMade::MayHaveRun), Ghost(1), Ghost(before));
                return Err(CopyNotDone::Uncertain(said("reading an array back", e)));
            },
        };
        let Tracked(mark) = self.note(
            Ghost(CallMade::Read { array: array.holds() }),
            Ghost(1),
            Ghost(before),
        );
        let tracked other = mark.duplicate();
        let all = LibraryEvents { list: vec![event] };
        Ok((TpuReading { read, mark: Tracked(mark) }, TpuEvent { all, mark: Tracked(other) }))
    }

    /// Gives an array's memory back.
    pub(super) fn free(&self, array: TpuArray<L>) -> Result<(), DriverError>
        requires
            self.ok(),
    {
        proof {
            use_type_invariant(&array);
        }
        if array.client != self.client {
            return Err(refusal(DriverWhy::OtherDevice));
        }
        match self.library.destroy_buffer(array.buffer) {
            Ok(()) => Ok(()),
            Err(e) => Err(said("freeing an array", e)),
        }
    }

    /// Unloads a program.
    pub(super) fn unload(&self, program: TpuProgram<L>) -> Result<(), DriverError>
        requires
            self.ok(),
    {
        proof {
            use_type_invariant(&program);
        }
        if program.client != self.client {
            return Err(refusal(DriverWhy::OtherDevice));
        }
        match self.library.unload(program.executable) {
            Ok(()) => Ok(()),
            Err(e) => Err(said("unloading a program", e)),
        }
    }

    /// The bytes of a read-back whose end was told.
    pub(super) fn bytes(&self, reading: TpuReading<L>) -> (r: Result<Vec<u8>, DriverError>)
        requires
            self.ok(),
            reading.mark@.id() == self.marks@.id(),
            call_ended(self.told@, reading.mark@@.0),
        ensures
            r matches Ok(v) ==> (self.told@[reading.mark@@.0] matches CallMade::Read { array } && v@
                == array.bytes),
    {
        proof {
            reveal(one_told);
            use_type_invariant(&reading);
            reading.mark.borrow().agree(self.marks.borrow());
            reveal(marks_are);
            reveal(told_from);
            reveal(call_ended);
            reveal(all_over);
            let call = reading.mark@@.0;
            let k = end_of(self.told@, call);
            assert(entry_told(self.library.calls(), self.told@, self.at@, k));
            assert(entry_told(self.library.calls(), self.told@, self.at@, call));
        }
        match self.library.bytes(reading.read) {
            Ok(bytes) => Ok(bytes),
            Err(e) => Err(said("the bytes of a read-back", e)),
        }
    }

    /// What an event's mark says of the lists.
    proof fn lemma_mark(tracked &self, tracked event: &TpuEvent<L>)
        requires
            self.ok(),
            event.mark@.id() == self.marks@.id(),
        ensures
            event.whole(),
            0 <= event.mark@@.0 < self.at@.len() == self.told@.len(),
            self.at@[event.mark@@.0] == event.mark@@.1,
            event.mark@@.1.client == self.library.client(),
            event.mark@@.1.parts >= 1,
    {
        use_type_invariant(event);
        event.mark.borrow().agree(self.marks.borrow());
        reveal(marks_are);
        reveal(told_from);
        assert(entry_told(self.library.calls(), self.told@, self.at@, event.mark@@.0));
    }

    /// Calls that begin nothing keep the device's lists.
    proof fn lemma_nothing_begun(&self, was: &Self)
        requires
            was.ok(),
            nothing_begun(was.library.calls(), self.library.calls()),
            self.library.client() == was.library.client(),
            self.told@ == was.told@,
            self.at@ == was.at@,
            self.from@ == was.from@,
            self.chips@ == was.chips@ && self.client == was.client,
            self.marks == was.marks,
            self.copies == was.copies,
        ensures
            self.ok(),
    {
        lemma_told_stays(
            was.library.calls(),
            self.library.calls(),
            self.from@,
            self.told@,
            self.at@,
        );
    }
}

/// Where the list says that call `call` has ended.
proof fn end_of(told: Seq<CallMade>, call: int) -> (k: int)
    requires
        call_ended(told, call),
    ensures
        0 <= k < told.len(),
        told[k] == (CallMade::Ended { call }),
{
    reveal(call_ended);
    choose|k: int| 0 <= k < told.len() && #[trigger] told[k] == CallMade::Ended { call }
}

/// One more part is over.
proof fn lemma_one_end(before: Seq<LibraryCall>, now: Seq<LibraryCall>, call: int, at: int)
    requires
        nothing_begun(before, now),
        at >= 0,
    ensures
        nothing_begun(before, now.push(LibraryCall::Over(call, at))),
        before.len() <= now.len(),
        parts_seen(now, call, at) ==> parts_seen(
            now.push(LibraryCall::Over(call, at)),
            call,
            at + 1,
        ),
{
    reveal(nothing_begun);
    let more = now.push(LibraryCall::Over(call, at));
    assert(more[now.len() as int] == LibraryCall::Over(call, at));
    if parts_seen(now, call, at) {
        assert forall|c: int| 0 <= c < at + 1 implies #[trigger] more.contains(
            LibraryCall::Over(call, c),
        ) by {
            if c < at {
                assert(now.contains(LibraryCall::Over(call, c)));
                let j = choose|j: int| 0 <= j < now.len() && now[j] == LibraryCall::Over(call, c);
                assert(more[j] == now[j]);
            }
        }
    }
}

/// The first `at` parts of call `call` are over.
spec fn parts_seen(calls: Seq<LibraryCall>, call: int, at: int) -> bool {
    forall|c: int| 0 <= c < at ==> #[trigger] calls.contains(LibraryCall::Over(call, c))
}

} // verus!
