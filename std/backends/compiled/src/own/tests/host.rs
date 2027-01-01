//! A driver of the tests: arrays are vectors on the host, and a test plants its answers. Every
//! result of a program is the input at the same place with one added to each byte.
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ChipArrays, CompiledProgram, Execution, HoldsBytes, ProgramArgument,
    ProgramSignature, Waited,
};
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, ExecuteError, Executed};
use coral_driver_arguments::arguments_refusal;

/// How the next execution ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    Refused,
    RefusedWithoutArrays,
    Uncertain,
    OneResultTooFew,
    Panic,
    Stands(Duration),
}

/// What a thing that ends has come to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Runs,
    Over,
    Failed,
}

/// What the test and the driver share.
#[derive(Default)]
pub struct Plan {
    pub execute: Option<Plant>,
    /// The function whose next call fails. Of a copy that is the library's error: it may have
    /// begun.
    pub fails: Option<&'static str>,
    /// The copy (`to_device` or `read`) whose next call the driver itself refuses.
    pub refuses: Option<&'static str>,
    /// Whether what is begun is over at once.
    pub at_once: bool,
    /// The bytes of the next read-back miss their last one.
    pub short: bool,
    /// By the number of the event.
    pub ends: Vec<End>,
    /// The copies to the chips, by the number of the copy. Their events are counted from [`COPIES`]
    /// on.
    pub copies: Vec<End>,
    /// How the next copies begin. Without a word they are over at once.
    pub copies_run: bool,
    /// The calls, in order.
    pub log: Vec<String>,
    /// The arrays that were made and neither freed nor donated.
    pub alive: BTreeSet<usize>,
    pub made: usize,
}

impl Plan {
    fn begin(&mut self) -> usize {
        self.ends
            .push(if self.at_once { End::Over } else { End::Runs });
        self.ends.len() - 1
    }

    fn end_of(&self, event: usize) -> End {
        match event.checked_sub(COPIES) {
            Some(copy) => self.copies[copy],
            None => self.ends[event],
        }
    }

    fn array(&mut self, chip: usize, of: &ArrayType, bytes: Vec<u8>) -> HostArray {
        self.made += 1;
        self.alive.insert(self.made);
        HostArray {
            id: self.made,
            chip,
            of: of.clone(),
            bytes,
        }
    }

    fn fails(&mut self, call: &str) -> Result<(), DriverError> {
        if self.fails == Some(call) {
            self.fails = None;
            return Err(planted(call));
        }
        Ok(())
    }

    /// How a copy that goes wrong does.
    fn copy_fails(&mut self, call: &str) -> Result<(), CopyNotDone> {
        if self.refuses == Some(call) {
            self.refuses = None;
            return Err(CopyNotDone::Refused(planted(call)));
        }
        self.fails(call).map_err(CopyNotDone::Uncertain)
    }
}

/// The number of the first copy's event.
pub const COPIES: usize = 1 << 32;

pub fn planted(call: &str) -> DriverError {
    DriverError::worded(9, format!("planted in {call}"))
}

/// The test's hold on the driver.
#[derive(Clone, Default)]
pub struct Control(Arc<Mutex<Plan>>);

impl Control {
    pub fn plan(&self) -> MutexGuard<'_, Plan> {
        self.0
            .lock()
            .expect("no test panics while it holds the plan")
    }

    /// The calls since the last time.
    pub fn log(&self) -> Vec<String> {
        std::mem::take(&mut self.plan().log)
    }

    pub fn end(&self, event: usize, end: End) {
        self.plan().ends[event] = end;
    }
}

pub struct HostArray {
    id: usize,
    chip: usize,
    of: ArrayType,
    bytes: Vec<u8>,
}

pub struct HostDriver {
    pub chips: usize,
    pub control: Control,
}

impl HoldsBytes for HostArray {}

impl KeepsCalls for HostDriver {}

impl ProgramDriver for HostDriver {
    type Program = ProgramSignature;
    type Array = HostArray;
    type Event = usize;
    type Reading = Vec<u8>;

    fn chips(&self) -> usize {
        self.chips
    }

    fn target(&self) -> String {
        "host".into()
    }

    fn load(&mut self, compiled: &CompiledProgram) -> Result<ProgramSignature, DriverError> {
        let mut plan = self.control.plan();
        plan.log.push("load".into());
        plan.fails("load")?;
        Ok(compiled.signature.clone())
    }

    fn signature<'a>(&self, program: &'a ProgramSignature) -> &'a ProgramSignature {
        program
    }

    fn to_device(
        &mut self,
        chip: usize,
        bytes: Arc<Vec<u8>>,
        of: &ArrayType,
    ) -> Result<(HostArray, usize), CopyNotDone> {
        let mut plan = self.control.plan();
        plan.log.push(format!("to_device {chip}"));
        plan.copy_fails("to_device")?;
        let end = if plan.copies_run {
            End::Runs
        } else {
            End::Over
        };
        plan.copies.push(end);
        let arrival = COPIES + plan.copies.len() - 1;
        Ok((plan.array(chip, of, bytes.to_vec()), arrival))
    }

    fn execute(
        &mut self,
        program: &ProgramSignature,
        inputs: Vec<ChipArguments<'_, HostArray>>,
    ) -> Executed<HostArray, usize> {
        let why = arguments_refusal(program, self.chips, &inputs, |a| (a.chip, a.of.clone()));
        assert_eq!(why, None, "the owner sent what no driver takes");
        let mut plan = self.control.plan();
        plan.log.push("execute".into());
        let plant = plan.execute.take();
        match plant {
            Some(Plant::Panic) => {
                drop(plan);
                panic!("planted");
            }
            Some(Plant::Stands(long)) => {
                drop(plan);
                std::thread::sleep(long);
                plan = self.control.plan();
            }
            Some(Plant::Uncertain) => return Err(ExecuteError::Uncertain(planted("execute"))),
            _ => {}
        }
        let mut outputs = Vec::new();
        let mut donated = Vec::new();
        for (chip, own) in inputs.into_iter().enumerate() {
            let mut arrays = Vec::new();
            for (at, of) in program.outputs.iter().enumerate() {
                let bytes = own.arguments.get(at).map_or_else(Vec::new, |a| {
                    let (ProgramArgument::Donated(HostArray { bytes, .. })
                    | ProgramArgument::Borrowed(HostArray { bytes, .. })) = a;
                    bytes.iter().map(|b| b.wrapping_add(1)).collect()
                });
                arrays.push((of, bytes));
            }
            let taken = own.arguments.into_iter().filter_map(|a| match a {
                ProgramArgument::Donated(array) => Some(array),
                ProgramArgument::Borrowed(_) => None,
            });
            donated.push(ChipArrays {
                arrays: taken.collect::<Vec<_>>(),
            });
            outputs.push((chip, arrays));
        }
        if let Some(Plant::Refused | Plant::RefusedWithoutArrays) = plant {
            if plant == Some(Plant::RefusedWithoutArrays) {
                donated.clear();
            }
            let why = planted("execute");
            return Err(ExecuteError::Refused { why, donated });
        }
        for array in donated.iter().flat_map(|chip| &chip.arrays) {
            plan.alive.remove(&array.id);
        }
        let mut outputs: Vec<_> = outputs
            .into_iter()
            .map(|(chip, arrays)| ChipArrays {
                arrays: arrays
                    .into_iter()
                    .map(|(of, bytes)| plan.array(chip, of, bytes))
                    .collect(),
            })
            .collect();
        if plant == Some(Plant::OneResultTooFew) {
            outputs[0].arrays.pop();
        }
        Ok(Execution {
            outputs,
            done: plan.begin(),
        })
    }

    fn ready(&mut self, event: &usize) -> Result<bool, DriverError> {
        match self.control.plan().end_of(*event) {
            End::Runs => Ok(false),
            End::Over => Ok(true),
            End::Failed => Err(planted("event")),
        }
    }

    /// It does not wait: what runs is late at once.
    fn wait(&mut self, event: &usize, limit: Duration) -> Result<Waited, DriverError> {
        assert!(limit <= super::WAIT, "a wait longer than the owner's limit");
        self.control.plan().log.push(format!("wait {event}"));
        self.ready(event).map(|over| match over {
            true => Waited::Done,
            false => Waited::Late,
        })
    }

    fn read(&mut self, array: &HostArray) -> Result<(Vec<u8>, usize), CopyNotDone> {
        let mut plan = self.control.plan();
        plan.log.push("read".into());
        plan.copy_fails("read")?;
        let mut bytes = array.bytes.clone();
        if std::mem::take(&mut plan.short) {
            bytes.pop();
        }
        Ok((bytes, plan.begin()))
    }

    fn bytes(&mut self, reading: Vec<u8>) -> Result<Vec<u8>, DriverError> {
        self.control.plan().fails("bytes")?;
        Ok(reading)
    }

    fn free(&mut self, array: HostArray) -> Result<(), DriverError> {
        let mut plan = self.control.plan();
        plan.log.push("free".into());
        plan.fails("free")?;
        assert!(plan.alive.remove(&array.id), "freed what is not alive");
        Ok(())
    }

    fn unload(&mut self, _: ProgramSignature) -> Result<(), DriverError> {
        let mut plan = self.control.plan();
        plan.log.push("unload".into());
        plan.fails("unload")
    }

    fn close(self) -> Result<(), DriverError> {
        let mut plan = self.control.plan();
        plan.log.push("close".into());
        plan.fails("close")
    }
}
