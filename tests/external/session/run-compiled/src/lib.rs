//! **The same session on a device that runs compiled programs**: Coral's `CompiledDevice` over a
//! driver whose programs are Rust functions ([`Functions`]). The model, the plans and the scheduler
//! are those of the small device. Only the launches differ, in the plans and in the declarations
//! alike: a program knows its own sizes, so a launch has pointers alone, a grid and a block of 1.
//!
//! **Plain Rust: nothing here is proved.**
#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::panic, reason = "an example fails loudly")]
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ChipArrays, CompiledProgram, Element, Execution, HoldsBytes,
    ProgramArgument, ProgramSignature, Waited,
};
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, Executed};
use coral_driver_arguments::arguments_refusal;
use coral_backend_compiled::own::OwnerLimits;
use coral_backend_compiled::seam::{
    CompiledDevice, CompiledOpener, EarlyWeights, EarlyZeros, HearsSent, ProgramFile, COPY_DIGEST,
    HOST_KEEPS,
};
use coral_plan_ir::data::{AffineData, ArgData, DeploymentData, LaunchData, LinearData};
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations, PartAsked};
use coral_plan_schema::data::{AffineWire, ArgWire, LinearWire};
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};
use coral_plan_schema::token_step::SETTINGS_WORDS;
use coral_runtime_plugin::plugin::eager::{EagerBackend, EagerOpener, NoComm};
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use external_session_run::device::COPY;
use external_session_run::kernels::{Declared, Kernel, KERNELS, ROWS, TARGET};
use external_session_run::model::VOCAB;
use external_session_run::Opens;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

/// A program: its arguments, to its one result.
pub type Function = fn(&[Vec<u8>]) -> Vec<u8>;

const ROW_BYTES: usize = 4 * VOCAB as usize;

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    bytes.chunks_exact(4).map(word)
}

/// The rows of `from` that `named` names. Behind the last request a row's name may be any number.
fn rows_named(named: impl Iterator<Item = u32>, from: &[u8]) -> Vec<u8> {
    let row = |at: u32| from.get(at as usize * ROW_BYTES..)?.get(..ROW_BYTES);
    named
        .flat_map(|at| row(at).map_or_else(|| vec![0; ROW_BYTES], <[u8]>::to_vec))
        .collect()
}

/// The tokens, and the table: each token's row.
pub fn lookup(given: &[Vec<u8>]) -> Vec<u8> {
    rows_named(words(&given[0]), &given[1])
}

/// **A planted fault**: each row has the row of the table that its neighbour asks for.
pub fn neighbours_lookup(given: &[Vec<u8>]) -> Vec<u8> {
    let mut tokens: Vec<u32> = words(&given[0]).collect();
    tokens.rotate_left(1);
    rows_named(tokens.into_iter(), &given[1])
}

/// The rows of a record, and the table that names those that give a token.
fn gather(given: &[Vec<u8>]) -> Vec<u8> {
    rows_named(words(&given[1]), &given[0])
}

/// The place of the first of the largest numbers of each row.
fn sample(given: &[Vec<u8>]) -> Vec<u8> {
    let best = |row: &[u8]| {
        let numbers = words(row).map(f32::from_bits).enumerate();
        let best = numbers.reduce(|a, b| if b.1 > a.1 { b } else { a });
        best.map_or(0, |(at, _)| at as i64).to_le_bytes()
    };
    given[0].chunks_exact(ROW_BYTES).flat_map(best).collect()
}

/// What the program of `k` takes and gives, on the one chip. Its text is the kernel's name.
fn wire(k: Kernel) -> ProgramWire {
    use ElementWire::{F32, I32, I64, U32};
    let array = |element, shape: &[u64]| ProgramArrayWire {
        element,
        shape: shape.to_vec(),
        place: ProgramPlaceWire::Whole,
    };
    let logits = || array(F32, &[ROWS, VOCAB]);
    let (takes, result) = match k {
        Kernel::Lookup => (
            vec![(0, array(I32, &[ROWS])), (1, array(F32, &[VOCAB, VOCAB]))],
            (2, logits()),
        ),
        Kernel::Gather => (vec![(0, logits()), (2, array(U32, &[ROWS]))], (1, logits())),
        Kernel::Sample => (
            vec![
                (0, logits()),
                (1, array(U32, &[ROWS, SETTINGS_WORDS])),
                (2, array(I64, &[ROWS])),
            ],
            (3, array(I64, &[ROWS])),
        ),
    };
    let takes = takes.into_iter().map(|(slot, array)| ProgramTakesWire {
        slot,
        array,
        donated: false,
    });
    ProgramWire {
        text_sha256: k.digest(),
        mesh: 1,
        takes: takes.collect(),
        gives: vec![ProgramGivesWire {
            into: ProgramResultWire::Fresh(result.0),
            array: result.1,
        }],
    }
}

/// What the chip was asked, and what its device told.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Said {
    /// An array was sent.
    Sent(ArrayType),
    /// A program ran.
    Ran,
    /// The device told what it had sent before the first launch.
    Told(EarlyWeights),
}

/// All of it, in order, for whoever holds a copy.
#[derive(Clone, Default)]
pub struct ChipLog(Arc<Mutex<Vec<Said>>>);

impl ChipLog {
    fn say(&self, said: Said) {
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        all.push(said);
    }

    /// What was said until now.
    #[must_use]
    pub fn all(&self) -> Vec<Said> {
        let all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        all.clone()
    }
}

impl HearsSent for ChipLog {
    fn hears(&self, sent: &EarlyWeights) {
        self.say(Said::Told(sent.clone()));
    }

    fn hears_zeros(&self, _: &EarlyZeros) {}
}

/// The table of the look-up, as its program takes it: the model's one weight.
#[must_use]
pub fn weight() -> ArrayType {
    ArrayType {
        element: Element::F32,
        dims: vec![VOCAB, VOCAB],
    }
}

/// The driver: one chip, whose arrays are vectors, and each execution is over when it returns.
pub struct Functions {
    target: &'static str,
    lookup: Function,
    log: ChipLog,
}

/// An array of the chip.
pub struct Array {
    of: ArrayType,
    bytes: Vec<u8>,
}

impl HoldsBytes for Array {}

impl KeepsCalls for Functions {}

impl ProgramDriver for Functions {
    type Program = (Function, ProgramSignature);
    type Array = Array;
    type Event = ();
    type Reading = Vec<u8>;

    fn chips(&self) -> usize {
        1
    }

    fn target(&self) -> String {
        self.target.into()
    }

    /// A program's file is one byte: the place of its kernel.
    fn load(&mut self, compiled: &CompiledProgram) -> Result<Self::Program, DriverError> {
        let kernel = compiled.bytes.first().map(|at| KERNELS.get(*at as usize));
        let function = match kernel.flatten() {
            Some(Kernel::Lookup) => self.lookup,
            Some(Kernel::Gather) => gather,
            Some(Kernel::Sample) => sample,
            None => return Err(DriverError::refused("a file of no kernel")),
        };
        Ok((function, compiled.signature.clone()))
    }

    fn signature<'a>(&self, program: &'a Self::Program) -> &'a ProgramSignature {
        &program.1
    }

    fn to_device(
        &mut self,
        _chip: usize,
        bytes: Arc<Vec<u8>>,
        of: &ArrayType,
    ) -> Result<(Array, ()), CopyNotDone> {
        self.log.say(Said::Sent(of.clone()));
        let array = Array {
            of: of.clone(),
            bytes: bytes.to_vec(),
        };
        Ok((array, ()))
    }

    fn execute(
        &mut self,
        program: &Self::Program,
        inputs: Vec<ChipArguments<'_, Array>>,
    ) -> Executed<Array, ()> {
        let why = arguments_refusal(&program.1, 1, &inputs, |a| (0, a.of.clone()));
        assert_eq!(why, None, "what no program takes");
        self.log.say(Said::Ran);
        let given: Vec<Vec<u8>> = inputs
            .iter()
            .flat_map(|chip| &chip.arguments)
            .map(|a| match a {
                ProgramArgument::Donated(a) => a.bytes.clone(),
                ProgramArgument::Borrowed(a) => a.bytes.clone(),
            })
            .collect();
        let bytes = (program.0)(&given);
        let of = program.1.outputs[0].clone();
        assert_eq!(of.bytes(), Some(bytes.len() as u64));
        Ok(Execution {
            outputs: vec![ChipArrays {
                arrays: vec![Array { of, bytes }],
            }],
            done: (),
        })
    }

    fn ready(&mut self, (): &()) -> Result<bool, DriverError> {
        Ok(true)
    }

    fn wait(&mut self, (): &(), _limit: Duration) -> Result<Waited, DriverError> {
        Ok(Waited::Done)
    }

    fn read(&mut self, array: &Array) -> Result<(Vec<u8>, ()), CopyNotDone> {
        Ok((array.bytes.clone(), ()))
    }

    fn bytes(&mut self, reading: Vec<u8>) -> Result<Vec<u8>, DriverError> {
        Ok(reading)
    }

    fn free(&mut self, _array: Array) -> Result<(), DriverError> {
        Ok(())
    }

    fn unload(&mut self, _program: Self::Program) -> Result<(), DriverError> {
        Ok(())
    }

    fn close(self) -> Result<(), DriverError> {
        Ok(())
    }
}

/// **The device as a session's start takes it.**
pub struct OneCompiled {
    /// What its look-up does. A test plants a fault here.
    pub lookup: Function,
    /// What the open device says that it is.
    pub says: &'static str,
    /// Where its chip and its device say what they do.
    pub log: ChipLog,
}

impl ServedTarget for OneCompiled {
    type B = EagerBackend<CompiledDevice<Functions>>;
    type Comm = NoComm;
    type Opener = EagerOpener<CompiledOpener<Functions>>;
    type Join = ();
    type Files = ();

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<((), Vec<NamedDigest>), TargetRefused> {
        if given.is_empty() && at == [0] {
            Ok(((), vec![]))
        } else {
            Err(TargetRefused::Device {
                why: "there is one device, and it needs no file".into(),
                held: None,
            })
        }
    }

    fn openers(
        &self,
        (): (),
        _: &DeploymentData,
        _: &[u32],
        _: u32,
    ) -> Result<Vec<Self::Opener>, TargetRefused> {
        let limit = Duration::from_secs(60);
        let programs = (0..).zip(KERNELS).map(|(at, k)| ProgramFile {
            wire: wire(k),
            bytes: vec![at],
            sha256: [0; 32],
        });
        Ok(vec![EagerOpener {
            opener: CompiledOpener::new(
                Functions {
                    target: self.says,
                    lookup: self.lookup,
                    log: self.log.clone(),
                },
                programs.collect(),
                OwnerLimits {
                    steps_in_flight: 2,
                    wait: limit,
                    call: limit,
                    end: limit,
                },
            )
            .telling(Box::new(self.log.clone()), HOST_KEEPS),
        }])
    }

    fn has_code(b: &Self::B, l: &LaunchData) -> bool {
        b.device().has_program(&l.digest)
    }
}

/// What the programs are declared to do: what the kernels are, with the launches of a program.
pub struct DeclaredPrograms;

impl KernelDeclarations for DeclaredPrograms {
    fn target() -> &'static str {
        TARGET
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        if args != [VOCAB as i64, ROWS as i64] {
            return None;
        }
        let one = || AffineData {
            linear: LinearData {
                constant: 1,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        };
        let mut kernel = Declared::declared(name, row, args)?;
        for event in &mut kernel.contract.events {
            for launch in &mut event.launches {
                launch.grid = vec![one()];
                launch.block = vec![one()];
                launch.args.retain(|a| matches!(a, ArgData::Ptr { .. }));
            }
        }
        Some(kernel)
    }

    /// No unit of these plans is a join.
    fn program(_: &[PartAsked], _: &[bool]) -> Option<Vec<u8>> {
        None
    }
}

/// The plans of [`external_session_run::opens`], for this device.
pub fn opens() -> Opens {
    let one = || AffineWire {
        linear: LinearWire {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let mut opens = external_session_run::opens();
    let contracts = opens.open.plan.contracts.iter_mut();
    for launch in contracts
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.launches)
    {
        if launch.digest == COPY {
            launch.digest = COPY_DIGEST.to_vec();
        } else if KERNELS.iter().any(|k| k.digest()[..] == launch.digest[..]) {
            launch.grid = vec![one()];
            launch.block = vec![one()];
            launch.args.retain(|a| matches!(a, ArgWire::Ptr { .. }));
        }
    }
    opens
}
