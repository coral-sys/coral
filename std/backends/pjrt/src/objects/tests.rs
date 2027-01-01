//! The driver's decisions, over a made-up library that does what a test tells it.
use crate::objects::checks::buffer_type;
use crate::objects::device::ASKED_EXECUTIONS;
use crate::objects::driver::TpuDriver;
use crate::hlo::inputs_of;
use crate::objects::{TpuArray, TpuEvent, TpuProgram};
use coral_driver_pjrt::client::{LogicalId, OutputType, PjrtDevice};
use coral_driver_pjrt::library::{CallTaken, OnDevice, PluginCalls};
use coral_driver_pjrt::{BufferType, PjrtError};
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ChipArrays, CompiledProgram, Element, Execution, HoldsBytes,
    ProgramArgument, ProgramParameter, ProgramSignature, Waited,
};
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, ExecuteError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// How the work of an event ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum End {
    Over,
    /// After some milliseconds.
    Slow,
    Never,
    Fails,
    /// As [`Said::copies`] says of the copy of this number.
    Arrival(usize),
}

/// What libtpu says of a v5e chip, and of a v6e chip.
const V5E: &str = "TPU v5 lite";
const V6E: &str = "TPU v6 lite";

/// What the library does, and what it was asked.
struct Said {
    /// The library's word for the kind of each device, by its place.
    kinds: [&'static str; 3],
    /// The calls that change something, in their order.
    calls: Vec<String>,
    /// The call that fails.
    fails: Option<&'static str>,
    /// The client's number.
    number: u64,
    /// Which replica each device of a program is.
    replicas: Vec<LogicalId>,
    runs_on: Vec<usize>,
    gives: Vec<OutputType>,
    optimized: (String, Vec<u8>),
    /// How the program takes its inputs and gives its outputs on a chip. An error: the library does
    /// not tell it.
    laid: Result<(Vec<String>, Vec<String>), &'static str>,
    /// How an array from the host lies there.
    host: fn(BufferType, &[i64]) -> Result<String, &'static str>,
    /// The places of the inputs that an execution takes.
    takes: Vec<usize>,
    /// The end of each chip's work.
    ends: Vec<End>,
    /// The buffers that were taken.
    taken: Vec<usize>,
    /// The number of buffers made.
    made: usize,
    /// How many chips an execution answers for.
    answers: usize,
    questions: usize,
    keep: Vec<i64>,
    /// The limits of the waits.
    limits: Vec<Duration>,
    /// Whether each copy to a chip has arrived, or why it never will. A new one is `next`.
    copies: Vec<Result<bool, &'static str>>,
    next: Result<bool, &'static str>,
    /// How many events of copies were destroyed.
    arrivals_forgotten: usize,
    /// The buffer whose arrival was asked for last.
    arrival_of: Option<usize>,
}

thread_local! {
    /// The next wait of this thread panics.
    static PANICS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[derive(Clone)]
struct Fake(Arc<Mutex<Said>>);

impl Fake {
    fn said(&self) -> MutexGuard<'_, Said> {
        self.0.lock().unwrap()
    }

    fn call(&self, name: &str, what: String) -> Result<MutexGuard<'_, Said>, PjrtError> {
        let mut said = self.said();
        said.calls.push(format!("{name}{what}"));
        if said.fails == Some(name) {
            return Err(PjrtError {
                code: 13,
                message: format!("{name} went wrong"),
            });
        }
        Ok(said)
    }
}

/// A buffer of the made-up library: its number.
struct Numbered(usize);

impl HoldsBytes for Numbered {}

impl PluginCalls for Fake {
    type Program = ();
    type Buffer = Numbered;
    type Event = (Fake, End);
    type Reading = ();

    fn number(&self) -> u64 {
        self.said().number
    }

    fn logical_ids(&self, _program: &()) -> Result<Vec<LogicalId>, PjrtError> {
        Ok(self.said().replicas.clone())
    }

    fn devices(&self) -> Result<Vec<PjrtDevice>, PjrtError> {
        // The ids are not the places.
        let kinds = self.said().kinds;
        let device = |(at, id)| PjrtDevice {
            at,
            id,
            kind: kinds[at].to_owned(),
            description: String::new(),
        };
        Ok([7, 5, 6].into_iter().enumerate().map(device).collect())
    }

    fn load(&self, _bytes: &[u8]) -> Result<(), PjrtError> {
        self.call("load", String::new()).map(|_| ())
    }

    fn runs_on(&self, _program: &()) -> Result<Vec<usize>, PjrtError> {
        Ok(self.said().runs_on.clone())
    }

    fn outputs(&self, _program: &()) -> Result<Vec<OutputType>, PjrtError> {
        Ok(self.said().gives.clone())
    }

    fn optimized(&self, _program: &()) -> Result<(String, Vec<u8>), PjrtError> {
        Ok(self.said().optimized.clone())
    }

    fn layouts(&self, _program: &()) -> Result<(Vec<String>, Vec<String>), PjrtError> {
        self.said().laid.clone().map_err(PjrtError::refused)
    }

    fn host_layout(&self, element: BufferType, dims: &[i64]) -> Result<String, PjrtError> {
        (self.said().host)(element, dims).map_err(PjrtError::refused)
    }

    fn unload(&self, _program: ()) -> Result<(), PjrtError> {
        self.call("unload", String::new()).map(|_| ())
    }

    fn bring(
        &mut self,
        device: usize,
        bytes: Arc<Vec<u8>>,
        element: BufferType,
        dims: &[i64],
    ) -> Result<Numbered, PjrtError> {
        let what = format!(" {} bytes to {device} as {element:?} {dims:?}", bytes.len());
        let mut said = self.call("bring", what)?;
        said.made += 1;
        Ok(Numbered(said.made - 1))
    }

    /// The copies are the only buffers here whose arrival anybody asks for, so the last of them is
    /// the one. It is asked twice, and gives two events.
    fn arrival(&self, buffer: &Numbered) -> Result<Self::Event, PjrtError> {
        let mut said = self.said();
        if said.fails == Some("arrival") {
            return Err(PjrtError {
                code: 13,
                message: "arrival went wrong".into(),
            });
        }
        if said.arrival_of != Some(buffer.0) {
            said.arrival_of = Some(buffer.0);
            let next = said.next;
            said.copies.push(next);
        }
        Ok((self.clone(), End::Arrival(said.copies.len() - 1)))
    }

    fn is_deleted(&self, buffer: &Numbered) -> Result<bool, PjrtError> {
        let mut said = self.said();
        said.questions += 1;
        Ok(said.taken.contains(&buffer.0))
    }

    fn destroy_buffer(&self, buffer: Numbered) -> Result<(), PjrtError> {
        self.call("destroy", format!(" {}", buffer.0)).map(|_| ())
    }

    fn read(&mut self, buffer: &Numbered) -> Result<((), Self::Event), PjrtError> {
        drop(self.call("read", format!(" {}", buffer.0))?);
        Ok(((), (self.clone(), End::Over)))
    }

    fn bytes(&self, _reading: ()) -> Result<Vec<u8>, PjrtError> {
        self.call("bytes", String::new()).map(|_| vec![9; 16])
    }

    fn execute(
        &mut self,
        _program: &(),
        inputs: Vec<OnDevice<&Numbered>>,
        keep: &[i64],
    ) -> Result<CallTaken<Numbered, Self::Event>, PjrtError> {
        let numbers = |own: &OnDevice<&Numbered>| own.buffers.iter().map(|b| b.0).collect();
        let ids: Vec<Vec<usize>> = inputs.iter().map(numbers).collect();
        let mut said = self.call("execute", format!(" {ids:?}"))?;
        said.keep = keep.to_vec();
        // An array that was taken is no argument any more, as the library says it.
        let mut given = ids.iter().flatten();
        if given.any(|id| said.taken.contains(id)) {
            return Err(PjrtError {
                code: 3,
                message: "Donation requested for invalid buffer".into(),
            });
        }
        for own in &ids {
            for at in said.takes.clone() {
                said.taken.push(own[at]);
            }
        }
        let each = said.gives.len();
        let outputs = (0..said.answers)
            .map(|_| {
                let first = said.made;
                said.made += each;
                OnDevice {
                    buffers: (first..first + each).map(Numbered).collect(),
                }
            })
            .collect();
        let done = said.ends.iter().map(|end| (self.clone(), *end)).collect();
        Ok(CallTaken { outputs, done })
    }

    fn ready(&mut self, event: &Self::Event) -> Result<bool, PjrtError> {
        self.wait(event, Duration::ZERO)
    }

    fn wait(&mut self, event: &Self::Event, limit: Duration) -> Result<bool, PjrtError> {
        assert!(!PANICS.with(std::cell::Cell::get), "a planted panic");
        if let End::Arrival(copy) = event.1 {
            return self.said().copies[copy].map_err(|why| PjrtError {
                code: 8,
                message: why.into(),
            });
        }
        self.said().limits.push(limit);
        match event.1 {
            End::Over => Ok(true),
            End::Slow => {
                std::thread::sleep(Duration::from_millis(5));
                Ok(true)
            }
            End::Never | End::Arrival(_) => Ok(false),
            End::Fails => Err(PjrtError {
                code: 13,
                message: "the chip failed".into(),
            }),
        }
    }

    fn forget(event: Self::Event) -> Result<(), PjrtError> {
        if let End::Arrival(_) = event.1 {
            event.0.said().arrivals_forgotten += 1;
            return Ok(());
        }
        event.0.call("forget", String::new()).map(|_| ())
    }

    fn close(self) -> Result<(), PjrtError> {
        self.call("close", String::new()).map(|_| ())
    }
}

// The compiler's own form of a program, as bytes.

fn varint(mut n: u64) -> Vec<u8> {
    let mut out = vec![];
    while n > 0x7f {
        out.push((n & 0x7f) as u8 | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
    out
}

fn number(field: u64, n: u64) -> Vec<u8> {
    [varint(field << 3), varint(n)].concat()
}

fn message(field: u64, parts: &[Vec<u8>]) -> Vec<u8> {
    let body = parts.concat();
    [varint(field << 3 | 2), varint(body.len() as u64), body].concat()
}

/// The shape of a parameter, its lengths packed.
fn parameter(element: u64, dims: &[u64]) -> Vec<u8> {
    let dims: Vec<_> = dims.iter().map(|d| varint(*d)).collect();
    message(1, &[number(2, element), message(3, &dims)])
}

const S32: u64 = 4;
const BF16: u64 = 16;

/// A module that takes `S32[4]`, `BF16[2, 300]` and one `S32`, and takes the first for good.
fn module() -> Vec<u8> {
    let takes = [
        parameter(S32, &[4]),
        parameter(BF16, &[2, 300]),
        parameter(S32, &[]),
    ];
    // Output 0 takes over input 0, whose number is left out.
    let alias = message(1, &[message(1, &[varint(0)]), number(4, 1)]);
    [
        message(1, &[b"a name".to_vec()]),
        message(3, &[message(2, &[b"an instruction".to_vec()])]),
        message(4, &takes),
        number(5, 1 << 40),
        message(8, &[alias]),
    ]
    .concat()
}

fn of(element: Element, dims: &[u64]) -> ArrayType {
    ArrayType {
        element,
        dims: dims.to_vec(),
    }
}

fn signature() -> ProgramSignature {
    let take = |of, donated| ProgramParameter { of, donated };
    ProgramSignature {
        inputs: vec![
            take(of(Element::I32, &[4]), true),
            take(of(Element::Bf16, &[2, 300]), false),
            take(of(Element::I32, &[]), false),
        ],
        outputs: vec![of(Element::I32, &[4]), of(Element::F32, &[3])],
    }
}

fn replica(replica: i32, partition: i32) -> LogicalId {
    LogicalId { replica, partition }
}

/// Chips 6 and 7, which are at places 2 and 0.
const CHIPS: [i32; 2] = [6, 7];

fn words(list: &[&str]) -> Vec<String> {
    list.iter().map(|word| (*word).to_owned()).collect()
}

fn fake() -> Fake {
    let gives = |element, n| OutputType {
        element,
        dims: vec![n],
    };
    Fake(Arc::new(Mutex::new(Said {
        kinds: [V5E; 3],
        calls: vec![],
        fails: None,
        number: 0,
        replicas: vec![replica(0, 0), replica(1, 0)],
        runs_on: vec![2, 0],
        gives: vec![gives(BufferType::S32, 4), gives(BufferType::F32, 3)],
        optimized: ("hlo".into(), module()),
        laid: Ok((
            words(&["{0:T(128)}", "{1,0:T(8,128)(2,1)}", "{:T(128)}"]),
            words(&["{0:T(128)}", "{0:T(128)}"]),
        )),
        host: |element, dims| {
            let order: Vec<String> = (0..dims.len()).rev().map(|d| d.to_string()).collect();
            let tiles = match (element, dims.len()) {
                (BufferType::Bf16, _) => "(8,128)(2,1)",
                (_, 2) => "(8,128)",
                _ => "(128)",
            };
            Ok(format!("{{{}:T{tiles}}}", order.join(",")))
        },
        takes: vec![0],
        ends: vec![End::Over; 2],
        taken: vec![],
        made: 0,
        answers: 2,
        questions: 0,
        keep: vec![],
        limits: vec![],
        copies: vec![],
        next: Ok(true),
        arrivals_forgotten: 0,
        arrival_of: None,
    })))
}

fn compiled() -> CompiledProgram {
    CompiledProgram {
        sha256: [0; 32],
        bytes: b"a program".to_vec(),
        signature: signature(),
    }
}

type Driver = TpuDriver<Fake>;
type Array = TpuArray<Fake>;

fn refused<T, E: Into<DriverError>>(r: Result<T, E>, why: &str) {
    let said = r.err().expect("an error").into().to_string();
    assert!(said.contains(why), "{said}");
}

/// The library gave the error, so the copy may have begun.
fn may_have_begun<T>(r: Result<T, CopyNotDone>, why: &str) {
    match r {
        Err(CopyNotDone::Uncertain(e)) => assert!(e.to_string().contains(why), "{e}"),
        Err(CopyNotDone::Refused(e)) => panic!("refused: {e}"),
        Ok(_) => panic!("it went well"),
    }
}

fn opened() -> (Fake, Driver, TpuProgram<Fake>) {
    let fake = fake();
    let mut driver = Driver::over(fake.clone(), &CHIPS).unwrap();
    let program = driver.load(&compiled()).unwrap();
    fake.said().calls.clear();
    (fake, driver, program)
}

/// The arrays of an execution, by chip.
fn arrays(driver: &mut Driver) -> Vec<[Array; 3]> {
    (0..2)
        .map(|chip| {
            let mut bring = |at: usize| {
                let of = &signature().inputs[at].of;
                let bytes = vec![0; of.bytes().unwrap() as usize];
                driver.to_device(chip, bytes.into(), of).unwrap().0
            };
            [bring(0), bring(1), bring(2)]
        })
        .collect()
}

fn run(
    driver: &mut Driver,
    program: &TpuProgram<Fake>,
) -> Result<Execution<Array, TpuEvent<Fake>>, ExecuteError<Array>> {
    let made = arrays(driver);
    let mut lent = vec![];
    let mut first = vec![];
    for [a, b, c] in made {
        first.push(a);
        lent.push([b, c]);
    }
    driver.fake().calls.clear();
    let inputs = first
        .into_iter()
        .zip(&lent)
        .map(|(a, [b, c])| ChipArguments {
            arguments: vec![
                ProgramArgument::Donated(a),
                ProgramArgument::Borrowed(b),
                ProgramArgument::Borrowed(c),
            ],
        })
        .collect();
    driver.execute(program, inputs)
}

impl Driver {
    fn fake(&self) -> MutexGuard<'_, Said> {
        self.library().said()
    }
}

fn uncertain(r: Result<Execution<Array, TpuEvent<Fake>>, ExecuteError<Array>>, why: &str) {
    match r {
        Err(ExecuteError::Uncertain(e)) => {
            assert!(e.to_string().contains(why), "{e}");
        }
        Err(ExecuteError::Refused { why, .. }) => panic!("refused: {why}"),
        Ok(_) => panic!("it went well"),
    }
}

// Opening.

#[test]
fn the_chips_are_found_by_their_ids_in_the_order_given() {
    let fake = fake();
    let mut driver = Driver::over(fake.clone(), &CHIPS).unwrap();
    assert_eq!(driver.chips(), 2);
    let one = of(Element::U8, &[1]);
    driver.to_device(0, vec![0].into(), &one).unwrap();
    driver.to_device(1, vec![0].into(), &one).unwrap();
    assert_eq!(
        fake.said().calls,
        [
            "bring 1 bytes to 2 as U8 [1]",
            "bring 1 bytes to 0 as U8 [1]"
        ]
    );
    driver.close().unwrap();
    assert_eq!(fake.said().calls.last().unwrap(), "close");
}

#[test]
fn chips_that_make_no_device_are_refused_and_the_client_is_closed() {
    let cases: [(&[i32], &str); 3] = [
        (&[], "no chip is named"),
        (&[5, 6, 5], "chip 5 is named twice"),
        (
            &[5, 4],
            "chip 4 is not there: this process may use [7, 5, 6]",
        ),
    ];
    for (chips, why) in cases {
        let fake = fake();
        refused(Driver::over(fake.clone(), chips), why);
        assert_eq!(fake.said().calls, ["close"]);
    }
}

/// The target comes from the library's word for the chips that make the device. A chip that is not
/// of it may be anything.
#[test]
fn the_device_is_what_its_chips_are() {
    let fake = fake();
    fake.said().kinds = [V5E, "a card of another make", V5E];
    let driver = Driver::over(fake, &[6, 7]).unwrap();
    assert_eq!(driver.target(), "tpu:v5e");
    let fake = self::fake();
    fake.said().kinds = [V6E; 3];
    let driver = Driver::over(fake, &[6, 7]).unwrap();
    assert_eq!(driver.target(), "tpu:v6e");
}

/// A library that says another kind, one that says it of one chip alone, and a word that is only
/// nearly the known one. Each by its own words, and the client is closed.
#[test]
fn chips_of_an_unknown_kind_or_of_two_are_no_device() {
    let v6 = "TPU v6 of nobody's log";
    let unknown =
        |id, kind: &str| format!("chip {id} is a \"{kind}\", and no target is known for that kind");
    let two = |id, kind: &str, first, other: &str| {
        format!(
            "chip {id} is a \"{kind}\" and chip {first} a \"{other}\", and one device has chips of one kind"
        )
    };
    let cases = [
        ([v6; 3], unknown(5, v6)),
        ([""; 3], unknown(5, "")),
        (["tpu:v5e"; 3], unknown(5, "tpu:v5e")),
        (["TPU v5 lite "; 3], unknown(5, "TPU v5 lite ")),
        (["TPU v6e"; 3], unknown(5, "TPU v6e")),
        ([V5E, V5E, v6], two(6, v6, 5, V5E)),
        ([V5E, V5E, V6E], two(6, V6E, 5, V5E)),
        ([V6E, V6E, V5E], two(6, V5E, 5, V6E)),
        ([V5E, v6, V5E], unknown(5, v6)),
    ];
    for (kinds, why) in cases {
        let fake = fake();
        fake.said().kinds = kinds;
        refused(Driver::over(fake.clone(), &[5, 6]), &why);
        assert_eq!(fake.said().calls, ["close"], "{why}");
    }
}

#[test]
fn a_client_that_does_not_close_after_a_refusal_is_told_of() {
    let fake = fake();
    fake.said().fails = Some("close");
    let r = Driver::over(fake.clone(), &[4]).err().unwrap().to_string();
    assert!(r.contains("chip 4 is not there"), "{r}");
    assert!(
        r.contains("and closing the client failed: close went wrong"),
        "{r}"
    );
}

// Loading.

#[test]
fn a_program_that_is_not_of_its_signature_is_unloaded() {
    type Plant = fn(&mut Said, &mut ProgramSignature);
    let cases: [(Plant, &str); 16] = [
        (
            |l, _| l.replicas = vec![replica(1, 0), replica(0, 0)],
            "device 0 is replica 1 of partition 0",
        ),
        (
            |l, _| l.replicas = vec![replica(0, 0), replica(0, 1)],
            "device 1 is replica 0 of partition 1",
        ),
        (|l, _| l.replicas.truncate(1), "device 1 is replica -1"),
        (
            |l, _| l.runs_on = vec![0, 2],
            "runs on the devices at places [0, 2]",
        ),
        (
            |l, _| l.runs_on = vec![2],
            "runs on the devices at places [2]",
        ),
        (
            |_, s| {
                s.inputs.pop();
            },
            "takes 3 inputs, and its signature says 2",
        ),
        (
            |_, s| s.inputs[1].of.dims[1] = 3,
            "input 1 of the program is",
        ),
        (
            |_, s| s.inputs[1].of.element = Element::F16,
            "input 1 of the program is",
        ),
        // Two inputs exchanged. Were they of one kind, and both only read or both taken for good,
        // the signature would be the same one, and nothing here could tell.
        (|_, s| s.inputs.swap(1, 2), "input 1 of the program is"),
        (
            |_, s| s.inputs[0].donated = false,
            "takes input 0 for good, and its signature says that it only reads it",
        ),
        (
            |_, s| s.inputs[1].donated = true,
            "only reads input 1, and its signature says that it takes it for good",
        ),
        (
            |_, s| {
                s.outputs.pop();
            },
            "gives 2 outputs, and its signature says 1",
        ),
        (
            |l, _| l.gives[1].element = BufferType::S32,
            "output 1 of the program is",
        ),
        (
            |l, _| l.gives[1].dims = vec![-3],
            "output 1 of the program is",
        ),
        (
            |l, _| l.gives[0].dims = vec![4, 1],
            "output 0 of the program is",
        ),
        (
            |l, _| l.optimized.0 = "mlir".into(),
            "does not tell its inputs: its format is \"mlir\"",
        ),
    ];
    for (plant, why) in cases {
        let fake = fake();
        let mut driver = Driver::over(fake.clone(), &CHIPS).unwrap();
        let mut program = compiled();
        plant(&mut fake.said(), &mut program.signature);
        refused(driver.load(&program), why);
        assert_eq!(fake.said().calls, ["load", "unload"], "{why}");
    }
}

/// An array that lies otherwise has the right size, so the library would take it without a word.
#[test]
fn a_program_whose_arrays_lie_otherwise_than_the_hosts_is_unloaded() {
    type Plant = fn(&mut Said, &mut ProgramSignature);
    fn laid(said: &mut Said) -> &mut (Vec<String>, Vec<String>) {
        said.laid.as_mut().unwrap()
    }
    let cases: [(Plant, &str); 9] = [
        (
            |l, _| laid(l).0[1] = "{0,1:T(8,128)(2,1)}".into(),
            "input 1 of the program lies on a chip as {0,1:T(8,128)(2,1)}, and an array from the host as {1,0:T(8,128)(2,1)}",
        ),
        (
            |l, _| laid(l).0[1] = "{1,0:T(4,128)(2,1)}".into(),
            "input 1 of the program lies on a chip as {1,0:T(4,128)(2,1)}, and an array from the host as {1,0:T(8,128)(2,1)}",
        ),
        (
            |l, _| {
                laid(l).0.pop();
            },
            "tells how 2 inputs of the program lie on a chip, and it has 3",
        ),
        (
            |l, s| {
                l.gives[0].dims = vec![4, 1];
                s.outputs[0].dims = vec![4, 1];
                laid(l).1[0] = "{0,1:T(8,128)}".into();
            },
            "output 0 of the program lies on a chip as {0,1:T(8,128)}, and an array from the host as {1,0:T(8,128)}",
        ),
        (
            |l, _| laid(l).1[1] = "{0:T(512)}".into(),
            "output 1 of the program lies on a chip as {0:T(512)}, and an array from the host as {0:T(128)}",
        ),
        (
            |l, _| {
                laid(l).1.pop();
            },
            "tells how 1 outputs of the program lie on a chip, and it has 2",
        ),
        (
            |l, _| l.laid = Err("the plugin has no layouts extension"),
            "how the program's arrays lie on a chip: the plugin has no layouts extension",
        ),
        (
            |l, _| l.host = |_, _| Err("the plugin gave no layout"),
            "how an array from the host lies on a chip: the plugin gave no layout",
        ),
        (
            |l, _| l.host = |_, dims| Ok(format!("{{{}}}", dims.len())),
            "input 0 of the program lies on a chip as {0:T(128)}, and an array from the host as {1}",
        ),
    ];
    for (plant, why) in cases {
        let fake = fake();
        let mut driver = Driver::over(fake.clone(), &CHIPS).unwrap();
        let mut program = compiled();
        plant(&mut fake.said(), &mut program.signature);
        refused(driver.load(&program), why);
        assert_eq!(fake.said().calls, ["load", "unload"], "{why}");
    }
}

#[test]
fn a_loaded_program_has_its_signature() {
    let (fake, mut driver, program) = opened();
    assert_eq!(driver.signature(&program), &signature());
    driver.unload(program).unwrap();
    assert_eq!(fake.said().calls, ["unload"]);
}

// What the compiler's own form says.

#[test]
fn the_inputs_are_read_from_the_compilers_own_form() {
    assert_eq!(inputs_of("hlo", &module()), Ok(signature().inputs));
    let with_config = [message(1, &[module()]), message(2, &[number(9, 9)])].concat();
    assert_eq!(
        inputs_of("hlo_with_config", &with_config),
        Ok(signature().inputs)
    );
    // A donor is an input that is taken for good, as one with an alias is.
    let donor = message(18, &[message(1, &[number(1, 2)])]);
    let mut inputs = signature().inputs;
    inputs[2].donated = true;
    assert_eq!(inputs_of("hlo", &[module(), donor].concat()), Ok(inputs));
    // Lengths that are not packed.
    let loose = message(
        4,
        &[message(1, &[number(2, S32), number(3, 5), number(3, 6)])],
    );
    let read = inputs_of("hlo", &loose).unwrap();
    assert_eq!(read[0].of, of(Element::I32, &[5, 6]));
}

#[test]
fn each_element_type_of_the_compilers_form_is_read() {
    let numbers = [
        (1, Element::Bool),
        (2, Element::I8),
        (4, Element::I32),
        (5, Element::I64),
        (6, Element::U8),
        (7, Element::U16),
        (8, Element::U32),
        (10, Element::F16),
        (11, Element::F32),
        (16, Element::Bf16),
        (20, Element::F8E4M3Fn),
    ];
    for (number, element) in numbers {
        let read = inputs_of("hlo", &message(4, &[parameter(number, &[1])])).unwrap();
        assert_eq!(read[0].of.element, element);
    }
}

#[test]
fn a_form_that_cannot_be_read_is_refused_by_its_reason() {
    let taken = |entry: &[Vec<u8>]| [module(), message(18, &[message(1, entry)])].concat();
    let cases = [
        (vec![], "it does not say what it takes"),
        (
            module()[..module().len() - 1].to_vec(),
            "end in the middle of a field",
        ),
        (
            [module(), message(4, &[])].concat(),
            "field 4 is in it 2 times",
        ),
        (number(4, 1), "field 4 in it is no message"),
        (vec![4 << 3 | 3], "of the unknown kind 3"),
        ([vec![0x20], vec![0xff; 10]].concat(), "longer than 64 bits"),
        (
            message(4, &[parameter(13, &[])]),
            "input 0: its element type is number 13",
        ),
        (
            message(
                4,
                &[message(1, &[number(2, S32), number(3, 5), number(6, 1)])],
            ),
            "input 0: one of its lengths is not fixed",
        ),
        (
            taken(&[number(1, 3)]),
            "takes input 3 for good, and has 3 inputs",
        ),
        (
            taken(&[number(1, 1), number(2, 0)]),
            "takes a part of input 1 for good",
        ),
    ];
    for (bytes, why) in cases {
        let said = inputs_of("hlo", &bytes).expect_err(why);
        assert!(said.contains(why), "{said}, not {why}");
    }
    let said = inputs_of("hlo_with_config", &number(2, 1)).unwrap_err();
    assert!(said.contains("there is no module in it"), "{said}");
}

// Arrays.

/// Each format by its number in the C interface's `PJRT_Buffer_Type`.
#[test]
fn each_element_has_its_buffer_type() {
    let numbers = [
        (Element::Bool, 1),
        (Element::I8, 2),
        (Element::I32, 4),
        (Element::I64, 5),
        (Element::U8, 6),
        (Element::U16, 7),
        (Element::U32, 8),
        (Element::F16, 10),
        (Element::F32, 11),
        (Element::Bf16, 13),
        (Element::F8E4M3Fn, 17),
    ];
    for (element, number) in numbers {
        assert_eq!(buffer_type(element) as i32, number, "{element:?}");
    }
}

#[test]
fn bytes_that_are_not_the_arrays_are_refused_before_the_library() {
    let (fake, mut driver, _program) = opened();
    let bring = |driver: &mut Driver, chip, n, dims: &[u64]| {
        driver.to_device(chip, vec![0; n].into(), &of(Element::I32, dims))
    };
    refused(bring(&mut driver, 2, 4, &[1]), "there is no chip 2");
    refused(bring(&mut driver, 0, 7, &[2]), "7 bytes were given");
    refused(bring(&mut driver, 0, 4, &[u64::MAX]), "4 bytes were given");
    refused(bring(&mut driver, 0, 0, &[0, u64::MAX]), "is too large");
    assert!(fake.said().calls.is_empty());
    bring(&mut driver, 0, 8, &[2]).unwrap();
}

#[test]
fn a_read_back_brings_the_arrays_bytes_or_an_error() {
    let (fake, mut driver, _program) = opened();
    let (array, _arrival) = driver
        .to_device(0, vec![0; 16].into(), &of(Element::I32, &[4]))
        .unwrap();
    let (reading, event) = driver.read(&array).unwrap();
    assert_eq!(driver.wait(&event, Duration::ZERO), Ok(Waited::Done));
    assert_eq!(driver.bytes(reading).unwrap(), [9; 16]);
    let (reading, _event) = driver.read(&array).unwrap();
    fake.said().fails = Some("bytes");
    refused(
        driver.bytes(reading),
        "the bytes of a read-back: bytes went wrong",
    );
    driver.free(array).unwrap();
    assert_eq!(fake.said().calls.last().unwrap(), "destroy 0");
}

/// One array on chip 0, with its arrival.
fn sent(driver: &mut Driver) -> (Array, TpuEvent<Fake>) {
    let of = of(Element::I32, &[4]);
    driver.to_device(0, vec![0; 16].into(), &of).unwrap()
}

#[test]
fn a_copy_has_arrived_when_the_arrays_own_event_says_so() {
    let (fake, mut driver, _program) = opened();
    fake.said().next = Ok(false);
    let (_first, one) = sent(&mut driver);
    let (_second, two) = sent(&mut driver);
    assert_eq!(driver.ready(&one), Ok(false));
    assert_eq!(driver.wait(&one, Duration::ZERO), Ok(Waited::Late));
    // Another copy's end says nothing of this one.
    fake.said().copies[1] = Ok(true);
    assert_eq!(driver.ready(&two), Ok(true));
    assert_eq!(driver.ready(&one), Ok(false));
    fake.said().copies[0] = Err("no memory on the chip");
    refused(driver.ready(&one), "no memory on the chip (driver code 8)");
    refused(driver.wait(&one, Duration::ZERO), "no memory on the chip");
    assert_eq!(driver.ready(&two), Ok(true));
    driver.close().unwrap();
}

#[test]
fn a_close_says_that_a_copy_still_runs_also_when_its_event_was_dropped() {
    let (fake, mut driver, _program) = opened();
    fake.said().next = Ok(false);
    let (_first, one) = sent(&mut driver);
    let (_second, two) = sent(&mut driver);
    drop(one);
    assert_eq!(fake.said().arrivals_forgotten, 1, "the driver has its own");
    fake.said().copies[1] = Ok(true);
    refused(driver.close(), "1 copies to the chips still run");
    assert!(!fake.said().calls.contains(&"close".to_string()));
    drop(two);
    assert_eq!(fake.said().arrivals_forgotten, 4, "each of both once");

    // It closes when the dropped one is over, and a copy that failed does not run.
    let (fake, mut driver, _program) = opened();
    fake.said().next = Ok(false);
    drop([sent(&mut driver), sent(&mut driver)]);
    fake.said().copies = vec![Ok(true), Err("no memory on the chip")];
    driver.close().unwrap();
}

#[test]
fn the_driver_forgets_a_copy_that_is_over() {
    let (fake, mut driver, _program) = opened();
    for sent_before in 0..5 {
        drop(sent(&mut driver));
        // The caller's own of each, and the driver's of all but the last one, which is asked for at
        // the next sending.
        assert_eq!(fake.said().arrivals_forgotten, 2 * sent_before + 1);
    }
}

#[test]
fn an_array_without_the_event_of_its_arrival_is_destroyed() {
    let (fake, mut driver, _program) = opened();
    fake.said().fails = Some("arrival");
    let of = of(Element::I32, &[4]);
    let none = driver.to_device(0, vec![0; 16].into(), &of).map(|_| ());
    may_have_begun(
        none,
        "asking for the arrival of an array: arrival went wrong",
    );
    assert_eq!(fake.said().calls.last().unwrap(), "destroy 0");
}

// Executions.

#[test]
fn an_execution_gives_each_chip_its_arrays() {
    let (fake, mut driver, program) = opened();
    let done = run(&mut driver, &program).ok().unwrap();
    // Inputs 0 to 2 are chip 0's. The donated ones, 0 and 3, are destroyed; the lent ones are not.
    assert_eq!(
        fake.said().calls,
        ["execute [[0, 1, 2], [3, 4, 5]]", "destroy 0", "destroy 3"]
    );
    assert_eq!(fake.said().keep, [1, 2]);
    assert_eq!(driver.wait(&done.done, Duration::ZERO), Ok(Waited::Done));
    assert_eq!(done.outputs.len(), 2);
    // An output goes in again as the input of its own chip.
    let again = arrays(&mut driver);
    let inputs = done
        .outputs
        .into_iter()
        .zip(&again)
        .map(|(own, [_, b, c])| ChipArguments {
            arguments: vec![
                ProgramArgument::Donated(own.arrays.into_iter().next().unwrap()),
                ProgramArgument::Borrowed(b),
                ProgramArgument::Borrowed(c),
            ],
        })
        .collect();
    assert!(driver.execute(&program, inputs).is_ok());
}

#[test]
fn a_refusal_gives_the_donated_arrays_back_in_their_order() {
    let (fake, mut driver, program) = opened();
    let bring = |driver: &mut Driver, chip| {
        driver
            .to_device(chip, vec![0; 16].into(), &of(Element::I32, &[4]))
            .unwrap()
            .0
    };
    let made: Vec<_> = [0, 0, 1, 1].map(|chip| bring(&mut driver, chip)).into();
    let kept = bring(&mut driver, 0);
    fake.said().calls.clear();
    let mut made = made.into_iter();
    let inputs = (0..2)
        .map(|_| ChipArguments {
            arguments: vec![
                ProgramArgument::Donated(made.next().unwrap()),
                ProgramArgument::Borrowed(&kept),
                ProgramArgument::Donated(made.next().unwrap()),
            ],
        })
        .collect();
    let Err(ExecuteError::Refused { why, donated }) = driver.execute(&program, inputs) else {
        panic!("no refusal")
    };
    assert!(why.message().contains("argument 1 of chip 0 is"), "{why}");
    assert!(fake.said().calls.is_empty());
    for (chip, own) in donated.into_iter().enumerate() {
        assert_eq!(own.arrays.len(), 2);
        for (at, array) in own.arrays.into_iter().enumerate() {
            driver.free(array).unwrap();
            let freed = format!("destroy {}", 2 * chip + at);
            assert_eq!(fake.said().calls.last().unwrap(), &freed);
        }
    }
}

#[test]
fn whatever_goes_wrong_after_the_call_is_uncertain() {
    type Plant = fn(&mut Said);
    let cases: [(Plant, &str); 6] = [
        (
            |l| l.fails = Some("execute"),
            "execute went wrong (driver code 13)",
        ),
        (|l| l.fails = Some("destroy"), "destroy went wrong"),
        (
            |l| l.takes = vec![],
            "argument 0 of chip 0 was donated, and the library left it",
        ),
        (
            |l| l.takes = vec![0, 2],
            "argument 2 of chip 0 was lent, and the library took it",
        ),
        (|l| l.answers = 1, "gave [2] results by chip and 2 events"),
        (
            |l| {
                l.ends.pop();
            },
            "gave [2, 2] results by chip and 1 events",
        ),
    ];
    for (plant, why) in cases {
        let (fake, mut driver, program) = opened();
        plant(&mut fake.said());
        uncertain(run(&mut driver, &program), why);
    }
}

#[test]
fn every_array_is_asked_after_the_first_executions_alone() {
    let (fake, mut driver, program) = opened();
    for _ in 0..ASKED_EXECUTIONS + 3 {
        assert!(run(&mut driver, &program).is_ok());
    }
    assert_eq!(
        driver.questions(&program).unwrap().executions,
        ASKED_EXECUTIONS
    );
    assert_eq!(fake.said().questions, 6 * ASKED_EXECUTIONS as usize);
    // Another program is asked again, and its second execution too.
    let other = driver.load(&compiled()).unwrap();
    assert!(run(&mut driver, &other).is_ok());
    fake.said().takes.clear();
    uncertain(run(&mut driver, &other), "the library left it");
}

/// From the third execution on nobody asks. The program takes a lent array then, and the next
/// execution that is given it fails, with no result that anybody could read.
#[test]
fn a_lent_array_that_a_later_execution_takes_fails_its_next_use() {
    let (fake, mut driver, program) = opened();
    let mut kept = vec![];
    let mut lent = vec![];
    for [a, b, c] in arrays(&mut driver) {
        kept.push(a);
        lent.push([b, c]);
    }
    for execution in 1..=ASKED_EXECUTIONS + 2 {
        if execution == ASKED_EXECUTIONS + 1 {
            fake.said().takes = vec![0, 1];
        }
        let inputs = kept
            .drain(..)
            .zip(&lent)
            .map(|(a, [b, c])| ChipArguments {
                arguments: vec![
                    ProgramArgument::Donated(a),
                    ProgramArgument::Borrowed(b),
                    ProgramArgument::Borrowed(c),
                ],
            })
            .collect();
        let made = fake.said().made;
        let done = driver.execute(&program, inputs);
        if execution == ASKED_EXECUTIONS + 2 {
            uncertain(
                done,
                "Donation requested for invalid buffer (driver code 3)",
            );
            assert_eq!(fake.said().made, made);
            return;
        }
        let first = |own: ChipArrays<Array>| own.arrays.into_iter().next();
        kept = done
            .ok()
            .unwrap()
            .outputs
            .into_iter()
            .filter_map(first)
            .collect();
    }
}

// Waiting.

fn ended(ends: [End; 2]) -> (Driver, TpuEvent<Fake>) {
    let (fake, mut driver, program) = opened();
    fake.said().ends = ends.to_vec();
    let done = run(&mut driver, &program).ok().unwrap().done;
    (driver, done)
}

#[test]
fn a_limit_passes_while_one_chip_still_runs() {
    for ends in [[End::Over, End::Never], [End::Never, End::Over]] {
        let (mut driver, done) = ended(ends);
        assert_eq!(driver.ready(&done), Ok(false));
        assert_eq!(driver.wait(&done, Duration::ZERO), Ok(Waited::Late));
    }
    let (mut driver, done) = ended([End::Over; 2]);
    assert_eq!(driver.ready(&done), Ok(true));
}

#[test]
fn all_chips_share_one_limit() {
    let (mut driver, done) = ended([End::Slow, End::Over]);
    let limit = Duration::from_secs(60);
    assert_eq!(driver.wait(&done, limit), Ok(Waited::Done));
    let limits = driver.fake().limits.clone();
    assert_eq!(limits.len(), 2);
    assert!(limits[1] <= limit - Duration::from_millis(5), "{limits:?}");
}

#[test]
fn a_chip_that_failed_is_heard_while_another_still_runs() {
    let (mut driver, done) = ended([End::Never, End::Fails]);
    refused(driver.ready(&done), "event 1: the chip failed");
    refused(
        driver.wait(&done, Duration::ZERO),
        "event 1: the chip failed",
    );
}

#[test]
fn an_event_that_is_dropped_is_destroyed_on_every_chip() {
    let (driver, done) = ended([End::Over, End::Never]);
    driver.fake().calls.clear();
    drop(done);
    assert_eq!(driver.fake().calls, ["forget", "forget"]);
}

// What the checked form asks beside.

/// Each fault alone, by its own words, and none reaches the library.
#[test]
fn the_driver_refuses_each_other_argument_by_its_reason() {
    type Plant = fn(&mut Vec<Vec<(Array, bool)>>);
    let cases: [(Plant, &str); 7] = [
        (
            |given| drop(given.pop()),
            "arguments for 1 chips, and the program runs on 2",
        ),
        (
            |given| drop(given[1].pop()),
            "chip 1 was given 2 arguments, and the program takes 3",
        ),
        (
            |given| given[0][0].1 = false,
            "argument 0 of chip 0 was lent, and the program takes it for good",
        ),
        (
            // The donated ones stand first here, so it is the second.
            |given| given[1][2].1 = true,
            "argument 1 of chip 1 was donated, and the program only reads it",
        ),
        (
            |given| given.swap(0, 1),
            "argument 0 of chip 0 lies on chip 1",
        ),
        (
            // As many bytes, of another format.
            |given| given[0][0].0.of.element = Element::F32,
            "argument 0 of chip 0 is ArrayType { element: F32, dims: [4] }, and the program takes ArrayType { element: I32, dims: [4] }",
        ),
        (
            |given| given[1][1].0.of.dims[1] = 299,
            "argument 1 of chip 1 is ArrayType { element: Bf16, dims: [2, 299] }",
        ),
    ];
    for (plant, why) in cases {
        let (fake, mut driver, program) = opened();
        let mut given: Vec<Vec<(Array, bool)>> = arrays(&mut driver)
            .into_iter()
            .map(|[a, b, c]| vec![(a, true), (b, false), (c, false)])
            .collect();
        plant(&mut given);
        fake.said().calls.clear();
        let mut donated = vec![];
        let mut lent = vec![];
        for (array, gives) in given
            .iter_mut()
            .map(std::mem::take)
            .map(|own| own.into_iter().partition::<Vec<_>, _>(|a| a.1))
        {
            donated.push(array);
            lent.push(gives);
        }
        let inputs = donated
            .into_iter()
            .zip(&lent)
            .map(|(donated, lent)| ChipArguments {
                arguments: donated
                    .into_iter()
                    .map(|a| ProgramArgument::Donated(a.0))
                    .chain(lent.iter().map(|a| ProgramArgument::Borrowed(&a.0)))
                    .collect(),
            })
            .collect();
        match driver.execute(&program, inputs) {
            Err(ExecuteError::Refused { why: said, .. }) => {
                assert!(said.to_string().contains(why), "{said}, not {why}");
            }
            _ => panic!("no refusal: {why}"),
        }
        assert!(fake.said().calls.is_empty(), "{why}");
    }
}

/// Two clients, of which one may be closed: what one made is not the other's, though the chips are
/// the same.
#[test]
fn another_clients_array_or_program_is_refused_before_the_library() {
    let (fake, mut driver, program) = opened();
    let theirs = self::fake();
    theirs.said().number = 1;
    let mut other = Driver::over(theirs, &CHIPS).unwrap();
    let their_program = other.load(&compiled()).unwrap();
    let refusal = |r: Result<Execution<Array, TpuEvent<Fake>>, ExecuteError<Array>>| match r {
        Err(ExecuteError::Refused { why, donated }) => {
            assert_eq!(donated.len(), 2);
            why.to_string()
        }
        _ => panic!("no refusal"),
    };
    let said = refusal(run(&mut driver, &their_program));
    assert_eq!(said, "it is of another device");
    let mut their_arrays = arrays(&mut other);
    let ours = arrays(&mut driver);
    let [last, ..] = their_arrays.pop().unwrap();
    let [first, ..] = their_arrays.pop().unwrap();
    let inputs = [first, last]
        .into_iter()
        .zip(&ours)
        .map(|(a, [_, b, c])| ChipArguments {
            arguments: vec![
                ProgramArgument::Donated(a),
                ProgramArgument::Borrowed(b),
                ProgramArgument::Borrowed(c),
            ],
        })
        .collect();
    fake.said().calls.clear();
    let said = refusal(driver.execute(&program, inputs));
    assert_eq!(said, "argument 0 of chip 0 is of another device");
    let mut more = arrays(&mut other).into_iter().flatten();
    let read = driver.read(&more.next().unwrap()).map(|_| ());
    refused(read, "it is of another device");
    refused(driver.free(more.next().unwrap()), "it is of another device");
    refused(driver.unload(their_program), "it is of another device");
    assert!(fake.said().calls.is_empty());
}

#[test]
fn a_byte_that_is_no_truth_value_is_refused_before_the_library() {
    let (fake, mut driver, _program) = opened();
    let of = of(Element::Bool, &[3]);
    let bring = driver.to_device(0, vec![1, 0, 2].into(), &of).map(|_| ());
    refused(bring, "byte 2 is no truth value");
    assert!(fake.said().calls.is_empty());
    driver.to_device(0, vec![1, 0, 1].into(), &of).unwrap();
}

/// What the driver refuses itself, it says so. An error of the library is another thing: the copy
/// may run.
#[test]
fn an_error_of_the_library_may_have_begun_a_copy() {
    let (fake, mut driver, _program) = opened();
    let of = of(Element::I32, &[4]);
    let array = driver.to_device(0, vec![0; 16].into(), &of).unwrap().0;
    let short = driver.to_device(0, vec![0; 8].into(), &of);
    assert!(matches!(short, Err(CopyNotDone::Refused(_))));
    fake.said().fails = Some("bring");
    may_have_begun(
        driver.to_device(0, vec![0; 16].into(), &of),
        "bring went wrong",
    );
    fake.said().fails = Some("read");
    may_have_begun(driver.read(&array), "read went wrong");
}

/// A call of the library that panics takes the device with it.
#[test]
fn after_a_call_that_panicked_every_call_is_refused() {
    let (_fake, mut driver, _program) = opened();
    let array = arrays(&mut driver).remove(0).into_iter().next().unwrap();
    let (reading, event) = driver.read(&array).unwrap();
    let broken = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let panics = PANICS.with(|p| p.replace(true));
        assert!(!panics);
        driver.wait(&event, Duration::ZERO)
    }));
    PANICS.with(|p| p.set(false));
    assert!(broken.is_err());
    refused(driver.wait(&event, Duration::ZERO), "is not used again");
    refused(driver.bytes(reading), "is not used again");
    refused(driver.close(), "is not used again");
}
