//! A driver whose programs are Rust functions of a chip's own arrays. A program's file is one byte:
//! which function it is. What is begun has its result at once, and is over when the test says so.
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ChipArrays, CompiledProgram, Execution, HoldsBytes, ProgramArgument,
    ProgramSignature, Waited,
};
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, ExecuteError, Executed};
use coral_driver_arguments::arguments_refusal;
use crate::seam::{EarlyWeights, EarlyZeros};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// A program: the chip and its arguments, to its results.
pub(super) type Function = fn(usize, &[Vec<u8>]) -> Vec<Vec<u8>>;

/// What the library says of an execution that it may have begun.
pub(super) const NO_MEMORY: &str = "RESOURCE_EXHAUSTED: planted, 3 bytes are missing";
/// What it says of one that failed as it ran.
pub(super) const HALTED: &str = "INTERNAL: planted, the program halted";

/// How the next execution fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fails {
    /// The driver refuses, and gives the donated arrays back.
    Refused,
    /// Nobody knows what the device did.
    Uncertain,
}

/// How what runs ends.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Ends {
    /// It is over when somebody asks.
    #[default]
    Well,
    /// It goes on.
    Never,
    /// It failed.
    Failed,
}

/// How the bytes of a read come, once it is over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Fetch {
    /// All of them.
    #[default]
    Well,
    /// The driver has an error in their place.
    Fails,
    /// The last one is missing.
    Short,
}

/// What the test and the driver share.
#[derive(Default)]
pub(super) struct Shared {
    pub(super) calls: Vec<String>,
    pub(super) fails: Option<Fails>,
    pub(super) close_fails: bool,
    /// The chip for which this driver itself refuses every array, before it began anything. **The
    /// TPU's driver never does so**: there a full chip is the library's error, which is
    /// `full_at_the_library`.
    pub(super) full: Option<usize>,
    /// The chip that has no memory left, by an error of the library: the copy may have begun.
    pub(super) full_at_the_library: Option<usize>,
    pub(super) ends: Ends,
    /// How many executions and reads were begun: the number of the next one.
    pub(super) begun: usize,
    /// The executions and reads before this number are over, whatever `ends` says.
    pub(super) over: usize,
    /// The execution or read that fails, whatever `ends` says.
    pub(super) failed: Option<usize>,
    /// How many copies to the chips were begun. Each has arrived when somebody asks.
    copies: usize,
    /// Whether no copy arrives.
    pub(super) copies_run: bool,
    /// The copy that never arrives.
    pub(super) copy_late: Option<usize>,
    /// The copy that fails.
    pub(super) copy_failed: Option<usize>,
    /// The bytes of each copy that was not seen over. The library holds them until then.
    copying: BTreeMap<usize, Arc<Vec<u8>>>,
    /// How long a wait for a copy lasts. A copy that takes long is not over when nobody waits.
    pub(super) copy_takes: Duration,
    /// What the device said that it sent early.
    pub(super) told: Vec<EarlyWeights>,
    /// The same of the zeros.
    pub(super) told_zeros: Vec<EarlyZeros>,
    /// The most bytes that the library held for the copies at one time.
    pub(super) most_on_the_way: u64,
    /// What is wrong with the bytes of the next read that is fetched.
    pub(super) fetch: Fetch,
    /// The arrays that are neither freed nor donated.
    pub(super) alive: usize,
}

impl Shared {
    /// The bytes that the library holds for the copies, each once however many chips get them.
    pub(super) fn on_the_way(&self) -> u64 {
        let held = self
            .copying
            .values()
            .map(|b| (Arc::as_ptr(b), b.len() as u64));
        held.collect::<BTreeMap<_, _>>().values().sum()
    }

    fn copy_state(&mut self, copy: usize) -> Result<bool, DriverError> {
        if self.copy_failed == Some(copy) {
            return Err(failed(HALTED));
        }
        let over = !self.copies_run && self.copy_late != Some(copy);
        if over {
            self.copying.remove(&copy);
        }
        Ok(over)
    }

    fn begin(&mut self) -> usize {
        self.begun += 1;
        self.begun - 1
    }
}

#[derive(Clone, Default)]
pub(super) struct Control(Arc<Mutex<Shared>>);

impl Control {
    pub(super) fn shared(&self) -> MutexGuard<'_, Shared> {
        self.0.lock().expect("no test panics while it holds this")
    }

    /// The calls since the last time.
    pub(super) fn calls(&self) -> Vec<String> {
        std::mem::take(&mut self.shared().calls)
    }

    fn say(&self, call: impl Into<String>) {
        self.shared().calls.push(call.into());
    }
}

pub(super) struct Functions {
    pub(super) chips: usize,
    pub(super) list: Vec<Function>,
    pub(super) control: Control,
}

/// The number of the first copy's event.
const COPIES: usize = 1 << 32;

pub(super) struct Array {
    chip: usize,
    of: ArrayType,
    bytes: Vec<u8>,
}

fn failed(message: &str) -> DriverError {
    DriverError::worded(13, message)
}

impl HoldsBytes for Array {}

impl KeepsCalls for Functions {}

impl ProgramDriver for Functions {
    type Program = (Function, ProgramSignature);
    type Array = Array;
    type Event = usize;
    type Reading = Vec<u8>;

    fn chips(&self) -> usize {
        self.chips
    }

    fn target(&self) -> String {
        "functions".into()
    }

    fn load(&mut self, compiled: &CompiledProgram) -> Result<Self::Program, DriverError> {
        self.control.say("load");
        let function = compiled
            .bytes
            .first()
            .and_then(|at| self.list.get(*at as usize));
        let function = function.ok_or_else(|| DriverError::refused("a damaged file"))?;
        Ok((*function, compiled.signature.clone()))
    }

    fn signature<'a>(&self, program: &'a Self::Program) -> &'a ProgramSignature {
        &program.1
    }

    fn to_device(
        &mut self,
        chip: usize,
        bytes: Arc<Vec<u8>>,
        of: &ArrayType,
    ) -> Result<(Array, usize), CopyNotDone> {
        self.control.say(format!("send {}", bytes.len()));
        assert_eq!(of.bytes(), Some(bytes.len() as u64));
        if self.control.shared().full == Some(chip) {
            return Err(CopyNotDone::Refused(failed(NO_MEMORY)));
        }
        if self.control.shared().full_at_the_library == Some(chip) {
            return Err(CopyNotDone::Uncertain(failed(NO_MEMORY)));
        }
        let arrival = {
            let mut shared = self.control.shared();
            shared.alive += 1;
            shared.copies += 1;
            let copy = shared.copies - 1;
            shared.copying.insert(copy, Arc::clone(&bytes));
            shared.most_on_the_way = shared.most_on_the_way.max(shared.on_the_way());
            COPIES + copy
        };
        let array = Array {
            chip,
            of: of.clone(),
            bytes: bytes.to_vec(),
        };
        Ok((array, arrival))
    }

    fn execute(
        &mut self,
        program: &Self::Program,
        inputs: Vec<ChipArguments<'_, Array>>,
    ) -> Executed<Array, usize> {
        let why = arguments_refusal(&program.1, self.chips, &inputs, |a| (a.chip, a.of.clone()));
        assert_eq!(why, None, "what no driver takes");
        self.control.say("execute");
        let fails = self.control.shared().fails.take();
        if fails == Some(Fails::Uncertain) {
            return Err(ExecuteError::Uncertain(failed(NO_MEMORY)));
        }
        let mut outputs = Vec::new();
        let mut donated = Vec::new();
        for (chip, own) in inputs.into_iter().enumerate() {
            let bytes = |a: &ProgramArgument<'_, Array>| match a {
                ProgramArgument::Donated(a) => a.bytes.clone(),
                ProgramArgument::Borrowed(a) => a.bytes.clone(),
            };
            let given: Vec<_> = own.arguments.iter().map(bytes).collect();
            let arrays: Vec<_> = (program.0)(chip, &given)
                .into_iter()
                .zip(&program.1.outputs)
                .map(|(bytes, of)| {
                    assert_eq!(of.bytes(), Some(bytes.len() as u64));
                    let of = of.clone();
                    Array { chip, of, bytes }
                })
                .collect();
            assert_eq!(arrays.len(), program.1.outputs.len());
            let taken = own.arguments.into_iter().filter_map(|a| match a {
                ProgramArgument::Donated(array) => Some(array),
                ProgramArgument::Borrowed(_) => None,
            });
            donated.push(ChipArrays {
                arrays: taken.collect(),
            });
            outputs.push(ChipArrays { arrays });
        }
        if fails == Some(Fails::Refused) {
            let why = DriverError::refused("planted");
            return Err(ExecuteError::Refused { why, donated });
        }
        let count = |all: &[ChipArrays<Array>]| all.iter().map(|c| c.arrays.len()).sum::<usize>();
        let mut shared = self.control.shared();
        shared.alive += count(&outputs);
        shared.alive -= count(&donated);
        let done = shared.begin();
        Ok(Execution { outputs, done })
    }

    fn ready(&mut self, event: &usize) -> Result<bool, DriverError> {
        let mut shared = self.control.shared();
        if let Some(copy) = event.checked_sub(COPIES) {
            if shared.copy_takes > Duration::ZERO && shared.copy_failed != Some(copy) {
                return Ok(false);
            }
            return shared.copy_state(copy);
        }
        if shared.failed == Some(*event) {
            return Err(failed(HALTED));
        }
        if *event < shared.over {
            return Ok(true);
        }
        match shared.ends {
            Ends::Well => Ok(true),
            Ends::Never => Ok(false),
            Ends::Failed => Err(failed(HALTED)),
        }
    }

    fn wait(&mut self, event: &usize, _limit: Duration) -> Result<Waited, DriverError> {
        let over = if let Some(copy) = event.checked_sub(COPIES) {
            let long = self.control.shared().copy_takes;
            std::thread::sleep(long);
            self.control.shared().copy_state(copy)?
        } else {
            self.control.say("wait");
            self.ready(event)?
        };
        Ok(if over { Waited::Done } else { Waited::Late })
    }

    fn read(&mut self, array: &Array) -> Result<(Vec<u8>, usize), CopyNotDone> {
        self.control.say(format!("read {}", array.bytes.len()));
        Ok((array.bytes.clone(), self.control.shared().begin()))
    }

    fn bytes(&mut self, mut reading: Vec<u8>) -> Result<Vec<u8>, DriverError> {
        match std::mem::take(&mut self.control.shared().fetch) {
            Fetch::Well => {}
            Fetch::Fails => return Err(failed("planted")),
            Fetch::Short => {
                reading.pop();
            }
        }
        Ok(reading)
    }

    fn free(&mut self, _array: Array) -> Result<(), DriverError> {
        self.control.shared().alive -= 1;
        Ok(())
    }

    fn unload(&mut self, _program: Self::Program) -> Result<(), DriverError> {
        self.control.say("unload");
        Ok(())
    }

    fn close(self) -> Result<(), DriverError> {
        self.control.say("close");
        if self.control.shared().close_fails {
            return Err(failed(HALTED));
        }
        Ok(())
    }
}
