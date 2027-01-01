//! **What Coral's vendor of compiled programs does of the two sentences that nobody has proved of
//! it** (`ProgramVendor`, `std/devices/tpu`): its opener has exactly the programs it was given, and
//! an open device says yes for those alone. The vendor's code is the TPU's own; the driver under it
//! is this file's, and runs nothing.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled::own::OwnerLimits;
use coral_backend_compiled::seam::{CompiledOpener, ProgramFile, UNCOVERED};
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, CompiledProgram, HoldsBytes, ProgramSignature, Waited,
};
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, Executed};
use coral_driver_ffi::process_end::NOT_AT_REST;
use coral_graph_ir::data::RegisteredSpec;
use coral_kernel_tpu::declared::all_codes;
use coral_device_tpu::{MeshPins, MeshTarget, ProgramVendor, V5e};
use coral_device_tpu_vendor::{CompiledVendor, OpensDriver, TpuVendor};
use coral_plan_ir::data::{
    AffineData, AllocData, BindingData, BodyNodeData, BufferData, CellData, ContractData,
    DeploymentData, EventData, FrameData, LinearData, OperandData, OutputData, PlanData, PortData,
    UnitData, VarData, ViewData,
};
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx};
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire, ProgramWire,
};
use coral_runtime_plugin::plugin::backend::DeviceStream;
use coral_runtime_plugin::plugin::eager::OpensEager;
use coral_runtime_plugin::plugin::pinned::{set_digest, NamedBytes, PinnedFile};
use coral_runtime_plugin::plugin::target::{NamedGroup, ServedTarget, TargetRefused};
use coral_tcb::digest::sha256;
use external_simulator::session::{launch, open_or_say, open_with, row_of, table, Arg};
use std::cell::RefCell;
use std::sync::{Arc, Mutex};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const CHIPS: usize = 2;
const TARGET: &str = "tpu:v5e";

/// What a process of [`a_call_that_never_comes_back_ends_the_process`] says as it goes into the
/// call.
const IN: &str = "in the driver's ";

/// The environment word that names the call in which such a process hangs.
const HANGS: &str = "CORAL_TEST_HANGS_IN";

/// The programs that a driver was given, in order.
type Given = Arc<Mutex<Vec<CompiledProgram>>>;

/// Loads any program, says which kind of chip it opened, and is asked for nothing else.
struct Loads {
    kind: &'static str,
    chips: usize,
    given: Given,
    /// The call that never comes back.
    hangs: Option<&'static str>,
    /// Why it does not load the second program, if it does not.
    refuses: Option<&'static str>,
}

impl Loads {
    /// Call `call` begins: the process says so, and stays in it if it is the one that hangs.
    fn begins(&self, call: &str) {
        if self.hangs == Some(call) {
            eprintln!("{IN}{call}");
            loop {
                std::thread::park();
            }
        }
    }
}

thread_local! {
    /// What the driver that this thread opened last was given.
    static GIVEN: RefCell<Given> = RefCell::default();
}

fn never() -> ! {
    unreachable!("nothing runs on this driver")
}

/// An array that nobody makes.
struct NoArray;

impl HoldsBytes for NoArray {}

impl KeepsCalls for Loads {}

impl ProgramDriver for Loads {
    type Program = ProgramSignature;
    type Array = NoArray;
    type Event = ();
    type Reading = ();

    fn chips(&self) -> usize {
        self.chips
    }

    fn target(&self) -> String {
        self.kind.to_owned()
    }

    fn load(&mut self, compiled: &CompiledProgram) -> Result<ProgramSignature, DriverError> {
        self.begins("load");
        if let (Some(why), true) = (self.refuses, compiled.bytes == COMPILED[1]) {
            return Err(DriverError::refused(why));
        }
        self.given
            .lock()
            .expect("one thread")
            .push(compiled.clone());
        Ok(compiled.signature.clone())
    }

    fn signature<'a>(&self, program: &'a ProgramSignature) -> &'a ProgramSignature {
        program
    }

    fn to_device(
        &mut self,
        _: usize,
        _: Arc<Vec<u8>>,
        _: &ArrayType,
    ) -> Result<(NoArray, ()), CopyNotDone> {
        never()
    }

    fn execute(
        &mut self,
        _: &ProgramSignature,
        _: Vec<ChipArguments<'_, NoArray>>,
    ) -> Executed<NoArray, ()> {
        never()
    }

    fn ready(&mut self, (): &()) -> Result<bool, DriverError> {
        never()
    }

    fn wait(&mut self, (): &(), _: Duration) -> Result<Waited, DriverError> {
        never()
    }

    fn read(&mut self, _: &NoArray) -> Result<((), ()), CopyNotDone> {
        never()
    }

    fn bytes(&mut self, (): ()) -> Result<Vec<u8>, DriverError> {
        never()
    }

    fn free(&mut self, _: NoArray) -> Result<(), DriverError> {
        Ok(())
    }

    fn unload(&mut self, _: ProgramSignature) -> Result<(), DriverError> {
        Ok(())
    }

    fn close(self) -> Result<(), DriverError> {
        self.begins("close");
        Ok(())
    }
}

/// What a program with no arrays takes and gives.
fn wire(text: &[u8; 32]) -> ProgramWire {
    ProgramWire {
        text_sha256: *text,
        mesh: CHIPS as u32,
        takes: vec![],
        gives: vec![],
    }
}

/// The driver of this file, in the place of the TPU's, on chips of the kind `kind`.
fn opened((name, bytes, _): PinnedFile, kind: &'static str) -> Loads {
    assert_eq!(
        (name.as_str(), &bytes[..]),
        ("libtpu.so", &b"the plugin"[..])
    );
    let given = Given::default();
    GIVEN.replace(Arc::clone(&given));
    Loads {
        kind,
        chips: CHIPS,
        given,
        hangs: None,
        refuses: None,
    }
}

struct Plugin;

impl OpensDriver for Plugin {
    type Driver = Loads;

    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
        Some(wire(text))
    }

    fn open(runtime: PinnedFile) -> Result<Loads, String> {
        Ok(opened(runtime, TARGET))
    }
}

/// The same with programs that take a value cut over the chips.
struct CutInside;

impl OpensDriver for CutInside {
    type Driver = Loads;

    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
        let array = ProgramArrayWire {
            element: ElementWire::Bf16,
            shape: vec![4, 8],
            place: ProgramPlaceWire::Cut {
                axis: 0,
                parts: CHIPS as u32,
            },
        };
        let takes = vec![ProgramTakesWire {
            slot: 0,
            array,
            donated: false,
        }];
        Some(ProgramWire {
            takes,
            ..wire(text)
        })
    }

    fn open(runtime: PinnedFile) -> Result<Loads, String> {
        Plugin::open(runtime)
    }
}

/// The same on chips of another kind than the plan is made for.
struct OtherChips;

impl OpensDriver for OtherChips {
    type Driver = Loads;

    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
        Plugin::wire_of(text)
    }

    fn open(runtime: PinnedFile) -> Result<Loads, String> {
        Ok(opened(runtime, "tpu:v6e"))
    }
}

/// What the TPU's driver says of a program whose argument lies otherwise than the host's array. Its
/// own tests hold these words (`std/backends/pjrt`).
const LAID_OTHERWISE: &str = "input 1 of the program lies on a chip as {0,1:T(8,128)}, and an \
                              array from the host as {1,0:T(8,128)}";

/// The same with a driver that refuses the second program.
struct RefusesOne;

impl OpensDriver for RefusesOne {
    type Driver = Loads;

    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
        Plugin::wire_of(text)
    }

    fn open(runtime: PinnedFile) -> Result<Loads, String> {
        Ok(Loads {
            refuses: Some(LAID_OTHERWISE),
            ..opened(runtime, TARGET)
        })
    }
}

type Mesh = MeshTarget<CompiledVendor<Plugin>, V5e>;

/// The programs of [`in_a_row`]: each takes one array of [`MANY`] elements and gives it on, on one
/// chip. They are 16-bit floats, or words of the same width. Its driver has that chip alone.
struct HandsOn<const FLOATS: bool>;

impl<const FLOATS: bool> OpensDriver for HandsOn<FLOATS> {
    type Driver = Loads;

    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
        let array = ProgramArrayWire {
            element: if FLOATS {
                ElementWire::Bf16
            } else {
                ElementWire::U16
            },
            shape: vec![MANY as u64],
            place: ProgramPlaceWire::OnChip(0),
        };
        Some(ProgramWire {
            takes: vec![ProgramTakesWire {
                slot: 0,
                array: array.clone(),
                donated: false,
            }],
            gives: vec![ProgramGivesWire {
                into: ProgramResultWire::Fresh(1),
                array,
            }],
            mesh: 1,
            ..wire(text)
        })
    }

    fn open(runtime: PinnedFile) -> Result<Loads, String> {
        Ok(Loads {
            chips: 1,
            ..Plugin::open(runtime)?
        })
    }
}

/// The elements of an array of [`in_a_row`].
const MANY: i64 = 4;

fn number(constant: i64) -> LinearData {
    LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    }
}

fn plain(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// All [`MANY`] elements of `buffer`, of 2 bytes each.
fn elements(buffer: u64, stores: bool) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(buffer),
        offset: plain(LinearData {
            terms: vec![(2, VarData::Dim(0))],
            ..number(0)
        }),
        width: 2,
    };
    ViewData {
        rank: 1,
        bounds: vec![number(MANY)],
        guards: vec![],
        write_units: if stores { vec![cell.clone()] } else { vec![] },
        cells: vec![cell],
        codec: 0,
        lane: number(0),
    }
}

/// One step on one device, which runs program 0: its operator puts arrays in a row, here a single
/// one, and so makes no numbers.
fn in_a_row(texts: &[Vec<u8>; 2]) -> DeploymentData {
    let named = |id: &str| RegisteredSpec {
        id: id.to_owned(),
        attributes: vec![],
    };
    let mut d = table(TARGET, 1);
    d.policy.ops = vec![named("coral/concat")];
    d.policy.codecs = vec![named("coral/bf16")];
    let (reads, writes) = (elements(0, false), elements(1, true));
    let pointers = [Arg::At(0, 0), Arg::At(1, 0)];
    d.contracts = vec![ContractData {
        events: vec![EventData {
            launches: vec![launch(row_of(0), &sha256(&texts[0]), &pointers)],
            preds: vec![],
            reads: vec![reads.clone()],
            writes: vec![writes.clone()],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: plain(number(1)),
        inputs: vec![PortData {
            view: reads,
            members: plain(number(1)),
            zero: vec![],
            mirror: None,
            pin: None,
        }],
        body: vec![BodyNodeData {
            op: 0,
            args: vec![OperandData::Input(0)],
            len: plain(number(MANY)),
        }],
        outputs: vec![OutputData {
            view: writes,
            source: OperandData::Body(0),
            live: vec![],
            pin: None,
        }],
    }];
    let own = |at| {
        let alloc = AllocData {
            device: 1,
            tiles: vec![number(2 * MANY)],
        };
        let buffer = BufferData {
            alloc: at,
            first: 0,
            count: 1,
        };
        (alloc, buffer)
    };
    let (allocs, buffers) = (0..2).map(own).unzip();
    d.plans = vec![PlanData {
        units: vec![UnitData {
            contract: ContractIx(0),
            binding: BindingData {
                body_nodes: vec![],
                item_group: plain(number(0)),
                item_index: plain(number(0)),
                inputs: vec![],
                outputs: vec![],
            },
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        }],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs,
            buffers,
        },
        captured: None,
        hints: vec![],
    }];
    d
}

/// The openers that the target of these programs gives for [`in_a_row`], or why it gives none.
fn started<T: ServedTarget>(
    pinned: impl FnOnce(MeshPins) -> T,
    texts: &[Vec<u8>; 2],
) -> Result<Vec<T::Opener>, String> {
    let (pins, groups) = given(texts);
    let target = pinned(pins);
    let (files, _) = target.check(groups, &[0]).expect("the files");
    match target.openers(files, &in_a_row(texts), &[0], 30) {
        Ok(openers) => Ok(openers),
        Err(TargetRefused::Files { why, .. }) => Err(why),
        Err(other) => panic!("another refusal: {other:?}"),
    }
}

/// The texts of two programs with no arrays ([`wire`]).
const TEXTS: [&[u8]; 2] = [
    b"// coral program 1\n// mesh 2\n// end of head\nmodule @one",
    b"// coral program 1\n// mesh 2\n// end of head\nmodule @two",
];

/// The same with the line `takes`, which says what each program takes.
fn that_take(takes: &str) -> [Vec<u8>; 2] {
    TEXTS.map(|text| {
        let text = String::from_utf8_lossy(text);
        let end = "// end of head\n";
        text.replace(end, &format!("{takes}{end}")).into_bytes()
    })
}

/// The two texts of the programs of [`HandsOn`]: each begins with the lines that say what its
/// program takes and gives.
fn hands_on(floats: bool) -> [Vec<u8>; 2] {
    let array = format!("{} [{MANY}] on 0", if floats { "bf16" } else { "ui16" });
    ["one", "two"].map(|name| {
        let takes_gives = format!("// takes slot 0 {array}\n// gives slot 1 {array}\n");
        let head = format!("// coral program 1\n// mesh 1\n{takes_gives}// end of head\n");
        format!("{head}module @{name}").into_bytes()
    })
}

const COMPILED: [&[u8]; 2] = [b"compiled one", b"compiled two"];

fn hex(d: &[u8]) -> String {
    d.iter().map(|x| format!("{x:02x}")).collect()
}

fn pinned(files: &[NamedBytes]) -> [u8; 32] {
    let with: Vec<PinnedFile> = files
        .iter()
        .map(|(n, b)| (n.clone(), b.clone(), sha256(b)))
        .collect();
    set_digest(&with)
}

/// The digests of program `i`: of its text, and of its compiled file.
fn digests(i: usize) -> ([u8; 32], [u8; 32]) {
    (sha256(TEXTS[i]), sha256(COMPILED[i]))
}

/// The files of two programs with these texts, and what they are pinned by.
fn given(texts: &[Vec<u8>; 2]) -> (MeshPins, Vec<NamedGroup>) {
    let named = |ending: &str, bytes: [Vec<u8>; 2]| -> Vec<NamedBytes> {
        let names = ["one", "two"].map(|n| format!("{n}.{ending}"));
        names.into_iter().zip(bytes).collect()
    };
    let line = |i: usize| {
        let (text, file) = (hex(&sha256(&texts[i])), hex(&digests(i).1));
        format!("{text} {file}\n{{\n \"mesh\": \"v5e-8\",\n}}\n").into_bytes()
    };
    let manifests = named("manifest", [line(0), line(1)]);
    let runtime = vec![("libtpu.so".to_owned(), b"the plugin".to_vec())];
    let pins = MeshPins {
        runtime: pinned(&runtime),
        kernel_manifests: pinned(&manifests),
    };
    let groups = vec![
        ("kernel manifests".to_owned(), manifests),
        ("TPU runtime".to_owned(), runtime),
        ("code objects".to_owned(), named("mlir", texts.clone())),
        (
            "compiled programs".to_owned(),
            named("pjrt", COMPILED.map(<[u8]>::to_vec)),
        ),
    ];
    (pins, groups)
}

/// The mesh of the programs with these texts, ready to open over the driver of `P`, as the served
/// target gives it once the files are checked. The plans beside them are none.
fn ready<P: OpensDriver + 'static>(texts: &[Vec<u8>; 2]) -> CompiledOpener<P::Driver> {
    let (pins, groups) = given(texts);
    let target = MeshTarget::<CompiledVendor<P>, V5e>::pinned(pins);
    let (files, _) = target.check(groups, &[0]).expect("the files");
    let openers = target.openers(files, &table(TARGET, 1), &[0], 30);
    openers.expect("programs that fit").remove(0).opener
}

/// The backend's opener of the first program over `driver`, with what `wire` says of it: no start
/// has looked at it.
fn unasked(driver: Loads, wire: ProgramWire, limits: OwnerLimits) -> CompiledOpener<Loads> {
    let program = ProgramFile {
        wire,
        bytes: COMPILED[0].to_vec(),
        sha256: digests(0).1,
    };
    CompiledOpener::new(driver, vec![program], limits)
}

/// The files that the driver of this thread was given, each with its digest.
fn files_given() -> Vec<(Vec<u8>, [u8; 32])> {
    let given = GIVEN.with_borrow(Arc::clone);
    let given = given.lock().expect("one thread");
    given.iter().map(|p| (p.bytes.clone(), p.sha256)).collect()
}

fn both_files() -> Vec<(Vec<u8>, [u8; 32])> {
    (0..2)
        .map(|i| (COMPILED[i].to_vec(), digests(i).1))
        .collect()
}

/// **A program that cuts a value inside itself is refused twice**: by the start, in those words,
/// and by the backend itself where no start has asked, before a program is loaded. The clean twin
/// of both is [`the_vendor_opens_the_programs_it_was_given_and_no_other`].
#[test]
fn a_value_cut_inside_a_program_is_refused_by_the_start_and_by_the_backend() {
    let cut = that_take("// takes slot 0 bf16 [4, 8] cut 0 into 2\n");
    let served = MeshTarget::<CompiledVendor<CutInside>, V5e>::pinned;
    let why = started(served, &cut).map(|_| ()).expect_err("a refusal");
    let says = "cuts a value over the chips inside itself, and this server takes no such program";
    assert!(
        why.contains(says) && why.contains(&hex(&sha256(&cut[0]))),
        "{why}"
    );

    let wire = CutInside::wire_of(&digests(0).0).expect("what it takes");
    let limit = Duration::from_secs(1);
    let limits = OwnerLimits {
        steps_in_flight: 1,
        wait: limit,
        call: limit,
        end: limit,
    };
    let library = ("libtpu.so".to_owned(), b"the plugin".to_vec(), [0; 32]);
    let opener = unasked(opened(library, TARGET), wire, limits);
    let refused = open_or_say(TARGET, 1, vec![(0, opener)]).map(|_| ());
    assert!(files_given().is_empty(), "a program was loaded");
    let refused = refused.expect_err("a refusal");
    assert_eq!(refused.file.as_deref(), Some(UNCOVERED), "{refused:?}");
    assert!(refused.held.is_empty(), "the driver was closed");
}

/// **A plan with a program that copies 16-bit floats is refused by the start in those words.** The
/// same plan over words of that width is taken.
#[test]
fn a_copy_of_floats_is_refused_by_the_start() {
    let served = MeshTarget::<CompiledVendor<HandsOn<true>>, V5e>::pinned;
    let floats = hands_on(true);
    let why = started(served, &floats).map(|_| ()).expect_err("a refusal");
    assert!(why.contains("it copies floats"), "{why}");
    assert!(why.contains(&hex(&sha256(&floats[0]))), "{why}");
    let served = MeshTarget::<CompiledVendor<HandsOn<false>>, V5e>::pinned;
    let words = started(served, &hands_on(false)).map(|openers| openers.len());
    assert_eq!(words, Ok(1), "a copy of whole numbers");
}

/// **Chips of another kind than the plan is made for are refused.** What the device is says the
/// driver, not a constant of the vendor. The clean twin is the next test.
#[test]
fn chips_of_another_kind_are_refused() {
    let opener = ready::<OtherChips>(&TEXTS.map(<[u8]>::to_vec));
    assert_eq!(OpensEager::target(&opener), "tpu:v6e");
    let refused = open_with(TARGET, 1, vec![(0, opener)]).map(|_| ());
    assert!(files_given().is_empty(), "a program was loaded");
    let why = format!("{:?}", refused.expect_err("a refusal"));
    assert!(why.contains("Target"), "{why}");
}

/// **A start that the driver stops at one program names it**, and has the driver's words whole:
/// which argument or result it is, and both layouts.
#[test]
fn a_program_that_the_driver_refuses_is_named_with_the_drivers_words() {
    let opener = ready::<RefusesOne>(&TEXTS.map(<[u8]>::to_vec));
    let refused = open_or_say(TARGET, 1, vec![(0, opener)]).map(|_| ());
    assert_eq!(files_given(), both_files()[..1], "the first is loaded");
    let refused = refused.expect_err("a refusal");
    let why = refused.file.expect("the words of the refusal");
    let named = format!("program {}: ", hex(&digests(1).0));
    assert!(why.contains(&named), "{why}");
    assert!(why.contains(LAID_OTHERWISE), "{why}");
}

#[test]
fn the_vendor_opens_the_programs_it_was_given_and_no_other() {
    let of = digests;
    let opener = ready::<Plugin>(&TEXTS.map(<[u8]>::to_vec));
    assert_eq!(OpensEager::target(&opener), TARGET);
    let opened = open_with(TARGET, 1, vec![(0, opener)]).expect("the device opens");
    // The first sentence: the driver got the file of each program, once and in order, with its
    // digest.
    assert_eq!(files_given(), both_files());
    // The second: yes for their texts, and no for any text that differs in one byte of its digest.
    let device = opened.into_parts().devs.remove(0);
    let asked = |digest: &[u8; 32]| Mesh::has_code(&device, &launch(row_of(0), digest, &[]));
    for i in 0..2 {
        assert!(asked(&of(i).0));
        assert!(!asked(&of(i).1), "a compiled file's digest names no text");
        for byte in 0..32 {
            let mut off = of(i).0;
            off[byte] ^= 1;
            assert!(!asked(&off), "byte {byte}");
        }
    }
    assert!(!asked(&sha256(b"module @other")));
    assert!(device.close().is_ok());
}

/// Opens a device whose driver never comes back from the call `call`, and closes it.
fn hang(call: &'static str) {
    let limit = Duration::from_millis(50);
    let limits = OwnerLimits {
        steps_in_flight: 1,
        wait: limit,
        call: limit,
        end: limit,
    };
    let driver = Loads {
        kind: TARGET,
        chips: CHIPS,
        given: Given::default(),
        hangs: Some(call),
        refuses: None,
    };
    let opener = unasked(driver, wire(&digests(0).0), limits);
    let opened = open_with(TARGET, 1, vec![(0, opener)]).expect("the device opens");
    let closed = opened.into_parts().devs.remove(0).close();
    println!("the call came back: {closed:?}");
}

/// **A call of the driver that never comes back ends the process**, by itself, with the code of a
/// device that did not come to rest and a line before it. Each call hangs in a process of its own:
/// this test, run once more by name.
#[test]
fn a_call_that_never_comes_back_ends_the_process() {
    const CALLS: [&str; 2] = ["load", "close"];
    if let Ok(named) = std::env::var(HANGS) {
        let call = CALLS.into_iter().find(|c| *c == named);
        hang(call.expect("a call of the list"));
        std::process::exit(0);
    }
    let program = std::env::current_exe().expect("this program");
    let test = "a_call_that_never_comes_back_ends_the_process";
    let run = |call: &'static str| {
        let mut child = Command::new(&program);
        child.args(["--exact", test, "--nocapture"]);
        child.env(HANGS, call).stdout(Stdio::null());
        (
            call,
            child.stderr(Stdio::piped()).spawn().expect("a process"),
        )
    };
    let start = Instant::now();
    for (call, mut child) in CALLS.map(run) {
        while child.try_wait().expect("its state").is_none() {
            if start.elapsed() > Duration::from_secs(20) {
                child.kill().expect("ended by this test");
                panic!("{call}: the process did not end by itself");
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let out = child.wait_with_output().expect("its output");
        let said = String::from_utf8_lossy(&out.stderr);
        let line = said.split_once(&format!("{IN}{call}")).map(|(_, l)| l);
        assert_eq!(out.status.code(), Some(NOT_AT_REST), "{call}: {said}");
        assert!(line.is_some_and(|l| l.contains(call)), "{call}: {said}");
    }
}

/// **Every program of the kernel library whose text there is has its row in the TPU's own table**,
/// and none that waits for its text: such a one has the digest of `no text yet: ` and its name.
#[test]
fn every_real_text_has_a_row() {
    let (mut real, mut waits) = (0, 0);
    for (name, digest) in all_codes() {
        let waiting = *digest == sha256(format!("no text yet: {name}").as_bytes());
        *(if waiting { &mut waits } else { &mut real }) += 1;
        assert_eq!(
            TpuVendor::<V5e>::wire_of(b"", digest).is_none(),
            waiting,
            "{name}"
        );
    }
    println!("{real} programs with a text, {waits} without");
    assert!(real > 0);
}
