//! **The pretend device** ([`Simulated`]): a [`ProgramDriver`] whose chips are lists of numbers.
//!
//! An execution is computed when it is asked for, and nobody sees its results before its event is
//! over; a later execution may take them at once, as on the chips. So several steps are in flight
//! as far as the caller can tell. A read-back takes the bytes at its call: a later donation or free
//! of the array changes nothing of it, as measured on the chips. A fault of the program (see
//! [`crate::evaluate`]) comes out as the failure of its event.
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use coral_backend_compiled_driver::arrays::{
    HoldsBytes, ArrayType, ChipArguments, ChipArrays, CompiledProgram, Element, Execution,
    ProgramArgument, ProgramSignature, Waited,
};
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, ExecuteError, Executed};
use coral_driver_arguments::arguments_refusal;

use crate::calls::KernelStandIns;
use crate::control::{DeviceFault, DriverCall, EventAt, EventLine, NoRoom, Pace, TestHand};
use crate::evaluate::{run, ProgramValues};
use crate::numbers::{decode, encode, wrap, ChipNumbers};
use crate::program::{TextOp, TextProgram};
use crate::value::ChipValue;

/// What the host gets for an integer that nothing determines: no token and no index is so large.
pub const OPEN: i64 = 0x5A5A_5A5A;

/// What this device is, in the words by which a plan names a target. No chip has this name.
pub const SIMULATED: &str = "simulated:mesh";

/// How the device is made.
#[derive(Clone, Debug)]
pub struct Opening {
    /// How many chips it has.
    pub chips: usize,
    /// The target that it says it is. A test that plays another device says so here.
    pub target: String,
    /// When an execution ends.
    pub pace: Pace,
    /// When a copy to a chip ends. An execution that takes the array does not end before, and fails
    /// with it.
    pub copies: Pace,
    /// The pinned kernels that its programs may call.
    pub kernels: KernelStandIns,
    /// The kept stores whose first entry belongs to nobody, by their type on one chip: unit 0 of
    /// recurrent states, and page 0 of a pool whose plans keep it back. A program that takes one
    /// for good is held to that. A pool that is not here may give out page 0.
    pub stores: Vec<ArrayType>,
    /// Which results are copies of one value, for each program that has some. A step that leaves
    /// other bytes on one of the chips ends as a failed one.
    pub same_on_all: Vec<SameOnAll>,
}

/// **The results of a program that are copies of one value**, one on each chip. The device cannot
/// see which they are; whoever has the plan knows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SameOnAll {
    /// The SHA-256 of the program's file.
    pub program: [u8; 32],
    /// Their places among the results that a chip has.
    pub results: Vec<usize>,
}

impl Opening {
    /// `chips` chips on which an execution is over when it was asked for twice and a copy at once,
    /// with this crate's kernels and no store.
    pub fn chips(chips: usize) -> Self {
        Opening {
            chips,
            target: SIMULATED.into(),
            pace: Pace::Polls(2),
            copies: Pace::Polls(0),
            kernels: KernelStandIns::known(),
            stores: vec![],
            same_on_all: vec![],
        }
    }
}

/// A loaded program.
#[derive(Debug)]
pub struct LoadedText {
    device: u64,
    id: u64,
    program: Arc<TextProgram>,
    /// The SHA-256 of its file.
    file: [u8; 32],
    /// The results that are copies of one value.
    same_on_all: Vec<usize>,
}

impl LoadedText {
    /// The first bytes of its file's digest, by which a message names it.
    fn name(&self) -> String {
        let first = self.file.iter().take(6);
        first.map(|b| format!("{b:02x}")).collect()
    }
}

/// An array on one chip. Dropping it leaves it in the device's list.
#[derive(Debug)]
pub struct ChipArray {
    device: u64,
    id: u64,
    chip: usize,
    of: ArrayType,
}

impl ChipArray {
    /// Its number, which no other array of its device ever has.
    #[must_use]
    pub fn number(&self) -> u64 {
        self.id
    }
}

/// An execution, a read-back or a copy to a chip.
#[derive(Debug)]
pub struct RunningEvent {
    device: u64,
    at: EventAt,
}

/// The bytes of a read-back, which nobody sees before its event is over.
#[derive(Debug)]
pub struct ReadBack {
    device: u64,
    at: EventAt,
    bytes: Vec<u8>,
}

/// What the device knows of one array.
struct Held {
    /// `None` when the execution or the copy that should have made it failed.
    value: Option<Arc<ChipValue>>,
    /// The copy that brings it, unless an execution makes it.
    copy: Option<usize>,
    /// The executions that make or read it.
    used_by: Vec<EventAt>,
}

/// The device.
pub struct Simulated {
    id: u64,
    opening: Opening,
    control: TestHand,
    arrays: HashMap<u64, Held>,
    /// How each array that is no more went away.
    gone: HashMap<u64, &'static str>,
    programs: HashSet<u64>,
    made: u64,
    /// Why nothing but the close may be called any more.
    broken: bool,
}

/// Devices are numbered, so that nothing of one is given to another.
static DEVICES: AtomicU64 = AtomicU64::new(0);

type Inputs<'a> = Vec<ChipArguments<'a, ChipArray>>;

/// The arrays that were given for good, chip by chip.
fn donated(inputs: Inputs<'_>) -> Vec<ChipArrays<ChipArray>> {
    let own = |a| match a {
        ProgramArgument::Donated(a) => Some(a),
        ProgramArgument::Borrowed(_) => None,
    };
    inputs
        .into_iter()
        .map(|c| ChipArrays {
            arrays: c.arguments.into_iter().filter_map(own).collect(),
        })
        .collect()
}

fn array_of<'a>(argument: &'a ProgramArgument<'_, ChipArray>) -> &'a ChipArray {
    match argument {
        ProgramArgument::Donated(a) => a,
        ProgramArgument::Borrowed(a) => a,
    }
}

/// The signature of `text` against what its maker says of it.
fn signature_refusal(of_text: &ProgramSignature, said: &ProgramSignature) -> Option<String> {
    if of_text.inputs.len() != said.inputs.len() || of_text.outputs.len() != said.outputs.len() {
        return Some(
            "the program takes or gives another number of arrays than its maker says".into(),
        );
    }
    let input = of_text
        .inputs
        .iter()
        .zip(&said.inputs)
        .position(|(a, b)| a != b);
    if let Some(at) = input {
        return Some(format!(
            "argument {at} of the program is {:?}, and its maker says {:?}",
            of_text.inputs[at], said.inputs[at]
        ));
    }
    let output = of_text
        .outputs
        .iter()
        .zip(&said.outputs)
        .position(|(a, b)| a != b)?;
    Some(format!(
        "result {output} of the program is {:?}, and its maker says {:?}",
        of_text.outputs[output], said.outputs[output]
    ))
}

impl Simulated {
    /// A new device, and the test's hand on it.
    pub fn open(opening: Opening) -> Result<(Self, TestHand), DriverError> {
        if opening.chips == 0 {
            return Err(DriverError::refused("a device has at least one chip"));
        }
        let control = TestHand::new(opening.pace, opening.copies);
        let device = Simulated {
            id: DEVICES.fetch_add(1, Ordering::Relaxed),
            opening,
            control: control.clone(),
            arrays: HashMap::new(),
            gone: HashMap::new(),
            programs: HashSet::new(),
            made: 0,
            broken: false,
        };
        Ok((device, control))
    }

    /// Refuses the call when the device is lost, or when a refusal is planted there. Any other
    /// planted fault comes back.
    fn enter(&self, call: DriverCall) -> Result<Option<DeviceFault>, DriverError> {
        self.whole()?;
        match self.control.strikes(call) {
            Some(DeviceFault::Refuse) => Err(DriverError::refused(format!(
                "a planted refusal of {call:?}"
            ))),
            other => Ok(other),
        }
    }

    fn whole(&self) -> Result<(), DriverError> {
        if self.broken {
            let why = "an execution is uncertain, so the device can only be closed";
            return Err(DriverError::refused(why));
        }
        Ok(())
    }

    fn number(&mut self) -> u64 {
        self.made += 1;
        self.made
    }

    fn keep(
        &mut self,
        chip: usize,
        of: ArrayType,
        value: Option<Arc<ChipValue>>,
        copy: Option<usize>,
        used_by: Vec<EventAt>,
    ) -> ChipArray {
        let id = self.number();
        let held = Held {
            value,
            copy,
            used_by,
        };
        self.arrays.insert(id, held);
        ChipArray {
            device: self.id,
            id,
            chip,
            of,
        }
    }

    /// Why `array` cannot be used, if it cannot.
    fn use_refusal(&self, array: &ChipArray) -> Option<String> {
        if array.device != self.id {
            return Some(format!("array {} is of another device", array.id));
        }
        if self.arrays.contains_key(&array.id) {
            return None;
        }
        let how = self.gone.get(&array.id).copied().unwrap_or("never made");
        Some(format!("array {} was {how}", array.id))
    }

    fn event(&self, event: &RunningEvent) -> Result<EventAt, DriverError> {
        if event.device != self.id {
            return Err(DriverError::refused("the event is of another device"));
        }
        Ok(event.at)
    }

    fn runs(&self, all: &[EventAt]) -> bool {
        all.iter().any(|at| !self.control.is_over(*at))
    }

    /// Why the device does not take these arguments, before anything is done.
    fn execute_refusal(&self, program: &LoadedText, inputs: &Inputs<'_>) -> Option<String> {
        if program.device != self.id || !self.programs.contains(&program.id) {
            return Some("the program is not loaded on this device".into());
        }
        let signature = &program.program.signature;
        let chips = self.opening.chips;
        if let Some(why) = arguments_refusal(signature, chips, inputs, |a| (a.chip, a.of.clone())) {
            return Some(why);
        }
        for argument in inputs.iter().flat_map(|c| &c.arguments) {
            let array = array_of(argument);
            if let Some(why) = self.use_refusal(array) {
                return Some(why);
            }
        }
        None
    }

    /// Computes one execution, and holds the stores and the copies to their rules.
    fn compute(
        &self,
        loaded: &LoadedText,
        mut inputs: Vec<ProgramValues>,
    ) -> Result<Vec<ProgramValues>, String> {
        let program = &loaded.program;
        for own in &mut inputs {
            for (value, into) in own.values.iter_mut().zip(&program.into) {
                if into.is_some() && self.opening.stores.contains(&value.of) {
                    let store = std::mem::replace(
                        value,
                        Arc::new(ChipValue::new(value.of.clone(), ChipNumbers::Whole(vec![]))),
                    );
                    *value = Arc::new(Arc::unwrap_or_clone(store).store());
                }
            }
        }
        let made = run(program, inputs, &self.opening.kernels)?;
        let mut out = vec![];
        for (chip, own) in made.into_iter().enumerate() {
            let mut settled = vec![];
            for (at, value) in own.values.into_iter().enumerate() {
                let mut value = Arc::unwrap_or_clone(value).settled();
                if program.into.contains(&Some(at)) && self.opening.stores.contains(&value.of) {
                    value = value.store();
                    if let Some(e) = value.first_marked() {
                        return Err(format!(
                            "a live row depends on the first entry of a store, which belongs to nobody (or on a number that nothing determines): element {e} of result {at} on chip {chip}, in entry {}",
                            e / value.nobodys.max(1)
                        ));
                    }
                }
                value.nobodys = 0;
                settled.push(Arc::new(value));
            }
            out.push(ProgramValues { values: settled });
        }
        for at in &loaded.same_on_all {
            if let Some((chip, byte)) = other_copy(&out, *at) {
                return Err(format!(
                    "result {at} of program {} has to be the same on all chips, and it is another one on chip {chip}, from byte {byte} on",
                    loaded.name()
                ));
            }
        }
        let compared = loaded.same_on_all.len() as u64;
        self.control.note(|r| r.same_compared += compared);
        Ok(out)
    }
}

/// The first chip on which result `at` has other bytes than on the most, and the first byte that
/// differs, if there is one.
fn other_copy(made: &[ProgramValues], at: usize) -> Option<(usize, usize)> {
    let bytes: Vec<Vec<u8>> = made
        .iter()
        .map(|own| encode(&own.values[at].numbers, own.values[at].of.element))
        .collect();
    let alike = |one: &Vec<u8>| bytes.iter().filter(|b| *b == one).count();
    let usual = bytes.iter().rev().max_by_key(|b| alike(b))?;
    let chip = bytes.iter().position(|b| b != usual)?;
    let byte = bytes[chip].iter().zip(usual).position(|(a, b)| a != b)?;
    Some((chip, byte))
}

/// The bytes that the host sees of `value`, and how many of its numbers are open. The first entry
/// of a store counts as open too, though nobody asks for it.
fn seen(value: &ChipValue) -> (Vec<u8>, u64) {
    let e = value.of.element;
    let Some(marks) = &value.marks else {
        return (encode(&value.numbers, e), 0);
    };
    let mut numbers = value.numbers.clone();
    let open = |at: usize| marks[at];
    match &mut numbers {
        ChipNumbers::Real(x) => {
            let x = x.iter_mut().enumerate();
            x.filter(|(at, _)| open(*at))
                .for_each(|(_, x)| *x = f32::NAN);
        }
        ChipNumbers::Whole(x) => {
            let own = if e == Element::Bool { 0 } else { wrap(OPEN, e) };
            let x = x.iter_mut().enumerate();
            x.filter(|(at, _)| open(*at)).for_each(|(_, x)| *x = own);
        }
    }
    let n = marks.iter().filter(|m| **m).count();
    (encode(&numbers, e), n as u64)
}

impl HoldsBytes for ChipArray {}

impl KeepsCalls for Simulated {}

impl ProgramDriver for Simulated {
    type Program = LoadedText;
    type Array = ChipArray;
    type Event = RunningEvent;
    type Reading = ReadBack;

    fn chips(&self) -> usize {
        self.opening.chips
    }

    fn target(&self) -> String {
        self.opening.target.clone()
    }

    fn load(&mut self, compiled: &CompiledProgram) -> Result<LoadedText, DriverError> {
        self.enter(DriverCall::Load)?;
        let no = |why: String| Err(DriverError::refused(why));
        if coral_tcb::digest::sha256(&compiled.bytes) != compiled.sha256 {
            return no("the program's bytes have another SHA-256 than its maker wrote down".into());
        }
        let Ok(text) = std::str::from_utf8(&compiled.bytes) else {
            return no("the program is no text".into());
        };
        let program = crate::text::program(text).map_err(DriverError::refused)?;
        if program.chips != self.opening.chips {
            return no(format!(
                "the program runs on {} chips, and the device has {}",
                program.chips, self.opening.chips
            ));
        }
        if let Some(why) = signature_refusal(&program.signature, &compiled.signature) {
            return no(why);
        }
        for step in &program.steps {
            if let TextOp::Call(name) = &step.op {
                let known = self.opening.kernels.find(name).is_some();
                if !known && !program.functions.contains_key(name) {
                    return no(format!("no kernel stands for the function `{name}`"));
                }
            }
        }
        let named = self.opening.same_on_all.iter();
        let named = named.filter(|c| c.program == compiled.sha256);
        let same_on_all: Vec<usize> = named.flat_map(|c| c.results.clone()).collect();
        let gives = program.signature.outputs.len();
        if let Some(at) = same_on_all.iter().find(|at| **at >= gives) {
            return no(format!(
                "`same_on_all` names result {at}, and the program gives {gives}"
            ));
        }
        let id = self.number();
        self.programs.insert(id);
        Ok(LoadedText {
            device: self.id,
            id,
            program: Arc::new(program),
            file: compiled.sha256,
            same_on_all,
        })
    }

    fn signature<'a>(&self, program: &'a LoadedText) -> &'a ProgramSignature {
        &program.program.signature
    }

    fn to_device(
        &mut self,
        chip: usize,
        bytes: Arc<Vec<u8>>,
        of: &ArrayType,
    ) -> Result<(ChipArray, RunningEvent), CopyNotDone> {
        let fault = self.enter(DriverCall::ToDevice)?;
        let no = |why: String| Err(CopyNotDone::Refused(DriverError::refused(why)));
        if chip >= self.opening.chips {
            return no(format!("there is no chip {chip}"));
        }
        if of.bytes() != Some(bytes.len() as u64) {
            return no(format!("{} bytes are no {of:?}", bytes.len()));
        }
        let Some(numbers) = decode(&bytes, of.element) else {
            return no("a truth value is neither 0 nor 1".into());
        };
        let fails = match self.control.full(chip, bytes.len() as u64) {
            Some((NoRoom::AtTheCall, why)) => return Err(CopyNotDone::Uncertain(why)),
            Some((NoRoom::ByTheArrival, why)) => Some(why),
            None => None,
        };
        let lost = fails.is_some() || fault == Some(DeviceFault::Failed);
        let value = (!lost).then(|| Arc::new(ChipValue::new(of.clone(), numbers)));
        let at = self.control.begin(EventLine::Copies, fault, fails, vec![]);
        let array = self.keep(chip, of.clone(), value, Some(at.1), vec![]);
        let device = self.id;
        Ok((array, RunningEvent { device, at }))
    }

    fn execute(
        &mut self,
        program: &LoadedText,
        inputs: Inputs<'_>,
    ) -> Executed<ChipArray, RunningEvent> {
        let fault = match self.enter(DriverCall::Execute) {
            Ok(fault) => fault,
            Err(why) => {
                let donated = donated(inputs);
                return Err(ExecuteError::Refused { why, donated });
            }
        };
        if let Some(why) = self.execute_refusal(program, &inputs) {
            return Err(ExecuteError::Refused {
                why: DriverError::refused(why),
                donated: donated(inputs),
            });
        }
        let mut values = vec![];
        let mut lent = vec![];
        let mut lacks = false;
        let mut needs = vec![];
        for own in inputs {
            let mut of_chip = vec![];
            for argument in own.arguments {
                let value = match argument {
                    ProgramArgument::Donated(a) => {
                        self.gone.insert(a.id, "donated");
                        let held = self.arrays.remove(&a.id);
                        needs.extend(held.as_ref().and_then(|h| h.copy));
                        held.and_then(|h| h.value)
                    }
                    ProgramArgument::Borrowed(a) => {
                        lent.push(a.id);
                        let held = self.arrays.get(&a.id);
                        needs.extend(held.and_then(|h| h.copy));
                        held.and_then(|h| h.value.clone())
                    }
                };
                lacks |= value.is_none();
                of_chip.extend(value);
            }
            values.push(ProgramValues { values: of_chip });
        }
        if fault == Some(DeviceFault::Uncertain) {
            self.broken = true;
            let why = "a planted end that nobody can speak for";
            return Err(ExecuteError::Uncertain(DriverError::refused(why)));
        }
        let made = if fault == Some(DeviceFault::Failed) {
            Err("a planted failure".to_string())
        } else if lacks {
            Err("an argument was to come from an execution or a copy that failed".to_string())
        } else {
            self.compute(program, values)
        };
        let (made, fails) = match made {
            Ok(made) => (Some(made), None),
            Err(why) => (None, Some(DriverError::refused(why))),
        };
        let at = self.control.begin(EventLine::Work, fault, fails, needs);
        self.control.note(|r| r.executions += 1);
        for id in lent {
            if let Some(held) = self.arrays.get_mut(&id) {
                held.used_by.push(at);
            }
        }
        let types = &program.program.signature.outputs;
        let mut outputs = vec![];
        for chip in 0..self.opening.chips {
            let own = made.as_ref().and_then(|m| m.get(chip));
            let mut arrays = vec![];
            for (k, of) in types.iter().enumerate() {
                let value = own.and_then(|o| o.values.get(k)).cloned();
                arrays.push(self.keep(chip, of.clone(), value, None, vec![at]));
            }
            outputs.push(ChipArrays { arrays });
        }
        let done = RunningEvent {
            device: self.id,
            at,
        };
        Ok(Execution { outputs, done })
    }

    fn ready(&mut self, event: &RunningEvent) -> Result<bool, DriverError> {
        self.whole()?;
        self.control.ready(self.event(event)?)
    }

    fn wait(&mut self, event: &RunningEvent, limit: Duration) -> Result<Waited, DriverError> {
        self.whole()?;
        self.control.wait(self.event(event)?, limit)
    }

    fn read(&mut self, array: &ChipArray) -> Result<(ReadBack, RunningEvent), CopyNotDone> {
        let fault = self.enter(DriverCall::Read)?;
        if let Some(why) = self.use_refusal(array) {
            return Err(CopyNotDone::Refused(DriverError::refused(why)));
        }
        let held = self.arrays.get(&array.id);
        let needs = held.and_then(|h| h.copy).into_iter().collect();
        let value = held.and_then(|h| h.value.clone());
        let fails = value.is_none().then(|| {
            DriverError::refused("the array was to come from an execution or a copy that failed")
        });
        let (bytes, open) = value.map_or((vec![], 0), |v| seen(&v));
        let at = self.control.begin(EventLine::Work, fault, fails, needs);
        self.control.note(|r| r.open_numbers_read += open);
        let device = self.id;
        Ok((ReadBack { device, at, bytes }, RunningEvent { device, at }))
    }

    fn bytes(&mut self, reading: ReadBack) -> Result<Vec<u8>, DriverError> {
        self.whole()?;
        if reading.device != self.id {
            return Err(DriverError::refused("the read-back is of another device"));
        }
        if !self.control.is_over(reading.at) {
            let why = "the bytes were asked for before their read-back was over";
            return Err(DriverError::refused(why));
        }
        self.control.ready(reading.at)?;
        Ok(reading.bytes)
    }

    fn free(&mut self, array: ChipArray) -> Result<(), DriverError> {
        self.enter(DriverCall::Free)?;
        if let Some(why) = self.use_refusal(&array) {
            return Err(DriverError::refused(why));
        }
        let held = self.arrays.get(&array.id);
        if held.is_some_and(|h| self.runs(&h.used_by)) {
            return Err(DriverError::refused(format!(
                "array {} is freed while an execution that was begun uses it",
                array.id
            )));
        }
        if held
            .and_then(|h| h.copy)
            .is_some_and(|copy| self.control.copy_runs(copy))
        {
            return Err(DriverError::refused(format!(
                "array {} is freed while its copy to the chip runs",
                array.id
            )));
        }
        self.arrays.remove(&array.id);
        self.gone.insert(array.id, "freed");
        Ok(())
    }

    fn unload(&mut self, program: LoadedText) -> Result<(), DriverError> {
        self.enter(DriverCall::Unload)?;
        if program.device == self.id && self.programs.remove(&program.id) {
            Ok(())
        } else {
            Err(DriverError::refused(
                "the program is not loaded on this device",
            ))
        }
    }

    fn close(self) -> Result<(), DriverError> {
        if self.control.strikes(DriverCall::Close) == Some(DeviceFault::Refuse) {
            return Err(DriverError::refused("a planted refusal of Close"));
        }
        let (running, copies) = self.control.drain();
        if running > 0 {
            return Err(DriverError::refused(format!(
                "{running} executions or read-backs do not end"
            )));
        }
        if copies > 0 {
            return Err(DriverError::refused(format!(
                "{copies} copies to the chips do not end"
            )));
        }
        let (arrays, programs) = (self.arrays.len(), self.programs.len());
        self.control.note(|r| {
            r.closed = true;
            r.arrays_left = arrays;
            r.programs_left = programs;
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The types let nobody hold an array after it went, so the test makes a second handle.
    #[test]
    fn an_array_that_went_away_is_refused_by_how_it_went() {
        let text = "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\nfunc.func public @main(%arg0: tensor<i32> {tf.aliasing_output = 0 : i32}) -> (tensor<i32>) {\n  \"func.return\"(%arg0) : (tensor<i32>) -> ()\n}\n}\n";
        let (mut device, _) = Simulated::open(Opening::chips(1)).expect("opens");
        let program = CompiledProgram {
            bytes: text.into(),
            sha256: coral_tcb::digest::sha256(text.as_bytes()),
            signature: crate::text::program(text).expect("reads").signature,
        };
        let program = device.load(&program).expect("loads");
        let of = ArrayType {
            element: Element::I32,
            dims: vec![],
        };
        let second = |a: &ChipArray| ChipArray {
            of: a.of.clone(),
            ..*a
        };
        let sent = |device: &mut Simulated| {
            let a = device.to_device(0, vec![1, 0, 0, 0].into(), &of);
            a.expect("sent").0
        };
        let give = |a| {
            vec![ChipArguments {
                arguments: vec![ProgramArgument::Donated(a)],
            }]
        };
        let (given, freed) = (sent(&mut device), sent(&mut device));
        let (again, after) = (second(&given), second(&freed));
        device.execute(&program, give(given)).expect("begins");
        device.free(freed).expect("freed");
        assert!(device
            .read(&again)
            .is_err_and(|e| e.why().message().contains("was donated")));
        assert!(device
            .read(&after)
            .is_err_and(|e| e.why().message().contains("was freed")));
        assert!(device
            .free(second(&after))
            .is_err_and(|e| e.message().contains("was freed")));
        let twice = device.execute(&program, give(again));
        assert!(
            matches!(twice, Err(ExecuteError::Refused { why, .. }) if why.message().contains("was donated"))
        );
    }
}
