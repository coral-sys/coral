//! **What the TPU's startup refuses, each by its words**, beside the same start without the fault.
//! No device opens here: the vendor of these tests makes an opener that says what it was given.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_backend_compiled_fit::ProgramMisfit;
use coral_device_tpu::pins::{LIBTPU, PLACEHOLDER};
use coral_device_tpu::{
    look_first, constants_of, SENDS_BACK, ChipKind, LaunchProgram, MeshTarget, MeshPins,
    ProgramVendor, TpuKernels, V5e, V6e,
};
use coral_plan_ir::data::{
    AffineData, AllocData, ArgData, BindingData, BufferData, CellData, ContractData,
    DeploymentData, DeviceData, DeviceKindData, EventData, FrameData, LaunchData, LinearData,
    PlanData, PolicyData, UnitData, ViewData,
};
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::ids::{BufferIx, ContractIx, StreamIx};
use coral_plan_ir::plugin::kernels::KernelDeclarations;
use coral_plan_schema::program::ProgramWire;
use coral_runtime_plugin::plugin::arena::AllocPermit;
use coral_runtime_plugin::plugin::backend::{
    DevRange, Device, DeviceMemory, DeviceStream, Drained, Fault, PackIn, Waits,
};
use coral_runtime_plugin::plugin::eager::{EagerBackend, MarkPermit, MarkUnusable, OpensEager};
use coral_runtime_plugin::plugin::fill::{HostExecPermit, HostReadPermit};
use coral_runtime_plugin::plugin::held::{HoldsDone, HoldsSubmitted, SharesCompletion};
use coral_runtime_plugin::plugin::open::{DeviceOpenRefused, RegisteredDevice};
use coral_runtime_plugin::plugin::pinned::{set_digest, NamedBytes, PinnedFile};
use coral_runtime_plugin::plugin::records::{BorrowedRecords, DeviceRecords};
use coral_runtime_plugin::plugin::target::{NamedGroup, ServedTarget, TargetRefused};
use coral_runtime_submission::tokens::Submitted;
use coral_tcb::digest::sha256;
use coral_spec::execution::run::EventRef;
use std::convert::Infallible;
use vstd::prelude::{Ghost, Seq, Tracked};

/// A device that nobody can have.
struct NoDevice(Infallible);

/// Its ticket, slot and packed launches.
struct Nothing(Infallible);

struct Done;

impl HoldsSubmitted for Nothing {
    fn held(&self) -> Tracked<&Submitted> {
        match self.0 {}
    }
}
impl HoldsDone for Done {}
impl SharesCompletion for Done {}

impl Device for NoDevice {
    type Ticket = Nothing;
    type Completed = Done;
    type Packed = Nothing;
    type Slot = Nothing;

    fn opened(&self) {}
    fn device_id(&self) -> u64 {
        match self.0 {}
    }
    fn copy_digest() -> Vec<u8> {
        vec![7; 32]
    }
}

impl DeviceRecords for NoDevice {
    fn records(&self) -> BorrowedRecords<'_> {
        match self.0 {}
    }
}

impl DeviceMemory for NoDevice {
    fn alloc(&mut self, _: AllocPermit<'_>, _: u64) -> Result<DevRange, Fault> {
        match self.0 {}
    }
    fn alloc_slot(
        &mut self,
        _: AllocPermit<'_>,
        _: u64,
        _: u64,
        _: bool,
    ) -> Result<Nothing, Fault> {
        match self.0 {}
    }
    fn free_slot(&mut self, s: Nothing) {
        match s.0 {}
    }
    fn fill_slot<'a>(_: HostExecPermit<'a>, s: &'a mut Nothing, _: &[u8]) {
        match s.0 {}
    }
    fn slot_read<'a>(_: HostReadPermit<'a>, s: &'a Nothing) -> Vec<u8> {
        match s.0 {}
    }
    fn slot_range(s: &Nothing) -> DevRange {
        match s.0 {}
    }
}

impl DeviceStream for NoDevice {
    fn pack(&mut self, _: &PackIn<'_>) -> Result<Nothing, Fault> {
        match self.0 {}
    }
    fn launch(
        &mut self,
        _: u32,
        _: Ghost<EventRef>,
        _: &Nothing,
        _: &Waits<'_, Self>,
        _: bool,
    ) -> Result<Option<Nothing>, Fault> {
        match self.0 {}
    }
    fn upload(
        &mut self,
        _: u32,
        _: Ghost<EventRef>,
        _: Nothing,
        _: &DevRange,
        _: &Waits<'_, Self>,
    ) -> Result<Nothing, (Fault, Option<Nothing>)> {
        match self.0 {}
    }
    fn read_into(
        &mut self,
        _: u32,
        _: Ghost<EventRef>,
        _: &DevRange,
        _: Nothing,
        _: &Waits<'_, Self>,
    ) -> Result<Nothing, (Fault, Option<Nothing>)> {
        match self.0 {}
    }
    fn saw(&mut self, _: Tracked<Seq<&Done>>) {
        match self.0 {}
    }
    fn host_wait(&mut self, _: &Nothing) -> Result<Tracked<Done>, Fault> {
        match self.0 {}
    }
    fn host_query(&mut self, _: &Nothing) -> Result<Option<Tracked<Done>>, Fault> {
        match self.0 {}
    }
    fn no_abort_yet(&self) -> Result<(), Fault> {
        match self.0 {}
    }
    fn recycle_event(&mut self, _: Nothing, _: Tracked<&Done>) -> Option<Nothing> {
        match self.0 {}
    }
    fn drain(&mut self) -> Result<Drained, Fault> {
        match self.0 {}
    }
    fn close(self) -> Result<(), Fault> {
        match self.0 {}
    }
    fn abandon(self) {
        match self.0 {}
    }
}

impl MarkUnusable for NoDevice {
    fn mark_unusable(&mut self, _: MarkPermit<'_, Self>) {
        match self.0 {}
    }
}

/// What the vendor was given.
struct Given {
    runtime: PinnedFile,
    programs: Vec<LaunchProgram>,
    limit: u32,
}

impl OpensEager for Given {
    type D = NoDevice;

    fn target(&self) -> String {
        "tpu:v5e".to_owned()
    }
    fn close(self) -> Result<(), Fault> {
        Ok(())
    }
    fn open(
        self,
        _: RegisteredDevice<EagerBackend<NoDevice>>,
    ) -> Result<NoDevice, DeviceOpenRefused> {
        Err(DeviceOpenRefused {
            code: -1,
            file: None,
            held: None,
        })
    }
}

struct Tests;

/// The text of a program that the vendor of these tests does not know.
const UNKNOWN: &[u8] = b"module @unknown";

/// The text of a program of which the vendor of these tests says what is said of the first of
/// [`TEXTS`].
const MISTAKEN: &[u8] = b"module @mistaken";

/// The text of a program that does not say what it takes and gives.
const HEADLESS: &[u8] = b"module @headless";

/// The step limit at which the vendor of these tests refuses.
const REFUSED_AT: u32 = 599;

impl ProgramVendor for Tests {
    type D = NoDevice;
    type Opener = Given;

    /// Of [`MISTAKEN`] it gives the data of another text.
    fn wire_of(text: &[u8], digest: &[u8; 32]) -> Option<ProgramWire> {
        let of = if text == MISTAKEN {
            sha256(TEXTS[0])
        } else {
            *digest
        };
        (text != UNKNOWN).then(|| ProgramWire {
            text_sha256: of,
            mesh: 1,
            takes: vec![],
            gives: vec![],
        })
    }

    fn opener(
        runtime: PinnedFile,
        programs: Vec<LaunchProgram>,
        limit: u32,
    ) -> Result<Given, String> {
        if limit == REFUSED_AT {
            return Err("the vendor's own words".to_owned());
        }
        Ok(Given {
            runtime,
            programs,
            limit,
        })
    }
    fn has_program(d: &NoDevice, _: &[u8]) -> bool {
        match d.0 {}
    }
}

/// Each begins with the lines that say what the vendor of these tests says of it.
const TEXTS: [&[u8]; 2] = [
    b"// coral program 1\n// mesh 1\n// end of head\nmodule @one",
    b"// coral program 1\n// mesh 1\n// end of head\nmodule @two",
];
const COMPILED: [&[u8]; 2] = [b"compiled one", b"compiled two"];

fn hex(d: &[u8]) -> String {
    d.iter().map(|x| format!("{x:02x}")).collect()
}

/// The manifest of a program for the chips `meshes`, as the builder writes it: a line of its JSON
/// for each entry.
fn manifest_for(text: &[u8], compiled: &[u8], meshes: &[&str]) -> Vec<u8> {
    let (t, c) = (hex(&sha256(text)), hex(&sha256(compiled)));
    let said: String = meshes
        .iter()
        .map(|m| format!(" \"mesh\": \"{m}\",\n"))
        .collect();
    format!("{t} {c}\n{{\n \"format\": \"coral-programs/1\",\n{said} \"more\": 1\n}}\n")
        .into_bytes()
}

fn manifest(text: &[u8], compiled: &[u8]) -> Vec<u8> {
    manifest_for(text, compiled, &["v5e-8"])
}

fn file(name: &str, bytes: &[u8]) -> NamedBytes {
    (name.to_owned(), bytes.to_vec())
}

const GROUPS: [&str; 4] = [
    "kernel manifests",
    "TPU runtime",
    "code objects",
    "compiled programs",
];

/// The files of two programs, in the order of [`GROUPS`].
fn files() -> Vec<NamedGroup> {
    let lists = [
        vec![
            ("one.manifest".to_owned(), manifest(TEXTS[0], COMPILED[0])),
            ("two.manifest".to_owned(), manifest(TEXTS[1], COMPILED[1])),
        ],
        vec![file("libtpu.so", b"the plugin")],
        vec![file("one.mlir", TEXTS[0]), file("two.mlir", TEXTS[1])],
        vec![file("one.pjrt", COMPILED[0]), file("two.pjrt", COMPILED[1])],
    ];
    GROUPS.iter().map(|g| (*g).to_owned()).zip(lists).collect()
}

fn digest_of(group: &NamedGroup) -> [u8; 32] {
    let files: Vec<PinnedFile> = group
        .1
        .iter()
        .map(|(n, b)| (n.clone(), b.clone(), sha256(b)))
        .collect();
    set_digest(&files)
}

/// The pins of [`files`].
fn pins() -> MeshPins {
    let given = files();
    MeshPins {
        runtime: digest_of(&given[1]),
        kernel_manifests: digest_of(&given[0]),
    }
}

type Mesh = MeshTarget<Tests, V5e>;

/// The group and the words of a refused start on ordinal 0.
fn refusal(target: &Mesh, given: Vec<NamedGroup>) -> (String, String) {
    match target.check(given, &[0]) {
        Err(TargetRefused::Files { group, why, held }) => {
            assert!(held.is_none(), "no device was open");
            (group, why)
        }
        Err(TargetRefused::Device { why, .. }) => panic!("a refusal of the device: {why}"),
        Ok(_) => panic!("the files were taken"),
    }
}

/// [`refusal`] of the right pins with one change of the files. The group and a part of the words
/// have to match.
fn refused(change: impl FnOnce(&mut Vec<NamedGroup>), group: &str, says: &str) {
    let mut given = files();
    change(&mut given);
    let (g, why) = refusal(&Mesh::pinned(pins()), given);
    assert!(g == group && why.contains(says), "{g}: {why}");
}

fn launch(device: u64, digest: &[u8], peer: Option<u64>) -> LaunchData {
    LaunchData {
        kernel: 0,
        rank: 0,
        device,
        digest: digest.to_vec(),
        grid: vec![],
        block: vec![],
        peer,
        args: vec![],
        comm: None,
    }
}

/// A deployment of a host and the mesh whose one contract has an event for each of `launches`. No
/// plan runs it.
fn deployment(launches: Vec<LaunchData>) -> DeploymentData {
    let device = |kind| DeviceData {
        node: 0,
        kind,
        ordinal: 0,
    };
    let event = |l| EventData {
        launches: vec![l],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            device(DeviceKindData::Host),
            device(DeviceKindData::Device {
                backend: "tpu:v5e".to_owned(),
            }),
        ],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![ContractData {
            events: launches.into_iter().map(event).collect(),
            items: AffineData {
                linear: LinearData {
                    constant: 1,
                    terms: vec![],
                    stride_terms: vec![],
                },
                words: vec![],
            },
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }],
        plans: vec![],
    }
}

/// A plan of these units, without memory.
fn plan(units: Vec<UnitData>) -> PlanData {
    PlanData {
        units,
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![],
            allocs: vec![],
            buffers: vec![],
        },
        captured: None,
        hints: vec![],
    }
}

/// A unit of the one contract.
fn unit() -> UnitData {
    let none = || AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    UnitData {
        contract: ContractIx(0),
        binding: BindingData {
            body_nodes: vec![],
            item_group: none(),
            item_index: none(),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// The two programs, a copy and a launch of the host.
fn right() -> DeploymentData {
    deployment(vec![
        launch(1, &sha256(TEXTS[0]), None),
        launch(1, &sha256(TEXTS[1]), None),
        launch(1, &[7; 32], Some(0)),
        launch(0, &[8; 32], None),
    ])
}

/// The words of refused openers for `d`.
fn no_openers(d: &DeploymentData, at: &[u32], limit: u32) -> String {
    let target = Mesh::pinned(pins());
    let (f, _) = target.check(files(), &[0]).expect("the right files");
    match target.openers(f, d, at, limit) {
        Err(TargetRefused::Files { why, .. } | TargetRefused::Device { why, .. }) => why,
        Ok(_) => panic!("the mesh was made ready"),
    }
}

#[test]
fn the_right_files_and_plan_give_one_mesh_with_its_programs() {
    let target = Mesh::pinned(pins());
    let (f, digests) = target.check(files(), &[0]).expect("the right files");
    let want = [
        (GROUPS[0].to_owned(), pins().kernel_manifests),
        (GROUPS[1].to_owned(), pins().runtime),
    ];
    assert_eq!(digests, want);
    let mut made = target.openers(f, &right(), &[0], 30).expect("the mesh");
    assert_eq!(made.len(), 1);
    let o = made.remove(0).opener;
    assert_eq!((o.limit, &o.runtime.1[..]), (30, &b"the plugin"[..]));
    assert_eq!(o.programs.len(), 2);
    for (i, p) in o.programs.into_iter().enumerate() {
        let digest = sha256(TEXTS[i]);
        assert_eq!(
            (p.text(), p.text_sha256(), &p.wire().text_sha256),
            (TEXTS[i], &digest, &digest)
        );
        let (_, compiled, compiled_sha256) = p.into_compiled();
        assert_eq!(
            (&compiled[..], compiled_sha256),
            (COMPILED[i], sha256(COMPILED[i]))
        );
    }
}

/// A launch with one argument more than its program takes.
#[test]
fn programs_that_do_not_fit_the_plan_are_refused() {
    let start = |more: Vec<ArgData>| {
        let mut one = launch(1, &sha256(TEXTS[0]), None);
        one.args.extend(more);
        let target = Mesh::pinned(pins());
        let (f, _) = target.check(files(), &[0]).expect("the files");
        let mut d = deployment(vec![one]);
        d.plans.push(plan(vec![unit()]));
        let made = target.openers(f, &d, &[0], 30);
        made.map(|made| made.len())
    };
    assert!(matches!(start(vec![]), Ok(1)));
    match start(vec![ArgData::Null]) {
        Err(TargetRefused::Files { group, why, .. }) => {
            assert_eq!(group, "code objects");
            assert!(why.contains("which does not fit its contract: "), "{why}");
            assert!(why.contains(ProgramMisfit::Slots.words()), "{why}");
        }
        _ => panic!("a launch with an argument that its program does not take was taken"),
    }
}

/// The texts are cut to the plan and the compiled files are not.
#[test]
fn a_compiled_file_whose_text_was_not_given_is_left_out() {
    let mut given = files();
    given[2].1.pop();
    let target = Mesh::pinned(pins());
    let (f, _) = target.check(given, &[0]).expect("the files");
    let plan = deployment(vec![launch(1, &sha256(TEXTS[0]), None)]);
    let made = target.openers(f, &plan, &[0], 30).expect("the mesh");
    assert_eq!(made[0].opener.programs.len(), 1);
}

#[test]
fn a_pin_that_nobody_filled_in_is_refused_and_says_the_digest() {
    let empty = MeshPins {
        runtime: PLACEHOLDER,
        kernel_manifests: PLACEHOLDER,
    };
    let (group, why) = refusal(&Mesh::pinned(empty), files());
    assert_eq!(group, "kernel manifests");
    let says = format!(
        "placeholder that nobody has filled in; the files given have the digest {}",
        hex(&pins().kernel_manifests)
    );
    assert!(why.contains(&says), "{why}");
    let half = MeshPins {
        runtime: PLACEHOLDER,
        ..pins()
    };
    let (group, why) = refusal(&Mesh::pinned(half), files());
    assert!(
        group == "TPU runtime" && why.contains("placeholder"),
        "{why}"
    );
}

/// The SHA-256 of `libtpu.so` 0.0.55, as the binding read it on the machine with the chips.
const LIBTPU_FILE: &str = "b9450617b45e9e0939d82199cb2e660d49d9ea4bd57ff357502ee8eb09cd1f1d";

/// The runtime's pin is that of the list of this one file. Another file is refused, and the start
/// says its digest.
#[test]
fn the_runtimes_pin_is_that_of_libtpu() {
    assert_eq!(
        LIBTPU,
        sha256(format!("libtpu.so {LIBTPU_FILE}\n").as_bytes())
    );
    let real = MeshPins {
        runtime: LIBTPU,
        ..pins()
    };
    let (group, why) = refusal(&Mesh::pinned(real), files());
    let given = hex(&pins().runtime);
    assert!(
        group == "TPU runtime" && why.contains("not the pinned one") && why.contains(&given),
        "{why}"
    );
}

/// **A set that is not the pinned one is refused by both digests**, so a reader sees whether
/// another model's pin or an older one stood there. Control: with the pin of the set given, that
/// group passes.
#[test]
fn a_refusal_names_the_pin_and_the_files_that_were_given() {
    let older = MeshPins {
        kernel_manifests: sha256(b"an older set"),
        ..pins()
    };
    let (group, why) = refusal(&Mesh::pinned(older), files());
    assert_eq!(group, "kernel manifests");
    let says = format!(
        "it is not the pinned one, but another model's or another build: the pin is {}; the files given have the digest {}",
        hex(&older.kernel_manifests),
        hex(&pins().kernel_manifests)
    );
    assert_eq!(why, says);
    assert!(Mesh::pinned(pins()).check(files(), &[0]).is_ok());
}

#[test]
fn another_plugin_or_manifest_is_not_the_pinned_one() {
    refused(|g| g[1].1[0].1.push(0), "TPU runtime", "not the pinned one");
    refused(
        |g| g[0].1[0].1.push(0),
        "kernel manifests",
        "not the pinned one",
    );
    refused(
        |g| g[0].1.truncate(1),
        "kernel manifests",
        "not the pinned one",
    );
}

#[test]
fn a_text_that_no_manifest_names_is_refused_by_name() {
    let says = format!(
        "two.mlir has the digest {}, which no kernel manifest names",
        hex(&sha256(b"module @other"))
    );
    refused(
        |g| g[2].1[1].1 = b"module @other".to_vec(),
        "code objects",
        &says,
    );
}

#[test]
fn a_text_without_its_compiled_file_is_refused_by_name() {
    refused(
        |g| {
            g[3].1.pop();
        },
        "code objects",
        "the compiled file that its manifest names was not given",
    );
}

#[test]
fn a_compiled_file_of_another_digest_is_refused_by_name() {
    let says = format!(
        "two.pjrt has the digest {}, which no kernel manifest names",
        hex(&sha256(b"damaged"))
    );
    refused(
        |g| g[3].1[1].1 = b"damaged".to_vec(),
        "compiled programs",
        &says,
    );
}

/// Each manifest names a pair. A pair that is made of two of them is none: the text of one finds
/// the file of one.
#[test]
fn a_manifest_without_its_line_joins_nothing() {
    let mut given = files();
    given[0].1[1].1.insert(0, b' ');
    let own = MeshPins {
        kernel_manifests: digest_of(&given[0]),
        ..pins()
    };
    let (group, why) = refusal(&Mesh::pinned(own), given);
    assert!(
        group == "compiled programs" && why.starts_with("two.pjrt"),
        "{why}"
    );
}

#[test]
fn a_group_missing_twice_or_unknown_is_refused() {
    for i in 0..GROUPS.len() {
        refused(
            |g| {
                g.remove(i);
            },
            GROUPS[i],
            "it was not given",
        );
        refused(
            |g| {
                let again = g[i].clone();
                g.push(again);
            },
            GROUPS[i],
            "it was given twice",
        );
    }
    refused(
        |g| g.push(("pick manifests".to_owned(), vec![])),
        "pick manifests",
        "the TPU opens no such group",
    );
}

#[test]
fn only_the_one_mesh_is_opened() {
    let target = Mesh::pinned(pins());
    for at in [&[][..], &[1], &[0, 1]] {
        let Err(TargetRefused::Device { why, held: None }) = target.check(files(), at) else {
            panic!("{at:?} was taken")
        };
        assert!(why.contains("are one device"), "{why}");
        assert!(no_openers(&right(), at, 30).contains("are one device"));
    }
}

#[test]
fn a_launch_without_its_text_is_refused_by_its_place_and_digest() {
    let digest = [9; 32];
    let first = launch(1, &sha256(TEXTS[0]), None);
    let says = format!(
        "launch 0 of event 1 of contract 0 names the program {}, whose text was not given",
        hex(&digest)
    );
    // On the mesh, and on a device that the table does not have.
    for device in [1, 2] {
        let plan = deployment(vec![first.clone(), launch(device, &digest, None)]);
        assert_eq!(no_openers(&plan, &[0], 30), says);
    }
}

#[test]
fn a_program_that_the_vendor_does_not_know_is_refused_by_digest() {
    let mut given = files();
    given[0].1[1].1 = manifest(UNKNOWN, COMPILED[1]);
    given[2].1[1].1 = UNKNOWN.to_vec();
    let own = MeshPins {
        kernel_manifests: digest_of(&given[0]),
        ..pins()
    };
    let target = Mesh::pinned(own);
    let (group, why) = refusal(&target, given);
    assert_eq!(group, "code objects");
    let digest = hex(&sha256(UNKNOWN));
    assert_eq!(
        why,
        format!("nobody says what the program {digest} takes and gives")
    );
}

/// **The planted fault**: the vendor says of one text what is said of another. A launch of the
/// first program would run the second one's file, and every number and size would be right. The
/// clean twin is `the_right_files_and_plan_give_one_mesh_with_its_programs`.
#[test]
fn a_program_with_the_data_of_another_text_is_refused_by_both_digests() {
    let mut given = files();
    given[0].1[1].1 = manifest(MISTAKEN, COMPILED[1]);
    given[2].1[1].1 = MISTAKEN.to_vec();
    let own = MeshPins {
        kernel_manifests: digest_of(&given[0]),
        ..pins()
    };
    let target = Mesh::pinned(own);
    let (group, why) = refusal(&target, given);
    let (asked, said) = (hex(&sha256(MISTAKEN)), hex(&sha256(TEXTS[0])));
    assert_eq!(group, "code objects");
    assert_eq!(
        why,
        format!("what is said of the program {asked} is said of another, {said}")
    );
}

/// **A plan of which no launch runs a program is refused**, else the check of the programs would
/// pass with nothing asked. Without a plan there is nothing to ask, and the same start goes on.
#[test]
fn plans_that_run_no_program_are_refused() {
    let start = |d: &DeploymentData| {
        let target = Mesh::pinned(pins());
        let (f, _) = target.check(files(), &[0]).expect("the files");
        match target.openers(f, d, &[0], 30) {
            Ok(made) => Ok(made.len()),
            Err(TargetRefused::Files { why, .. } | TargetRefused::Device { why, .. }) => Err(why),
        }
    };
    let mut d = right();
    assert_eq!(start(&d), Ok(1));
    d.plans.push(plan(vec![]));
    let why = start(&d).expect_err("a refusal");
    assert_eq!(why, "no launch of the plans runs a program");
}

/// The data that the vendor gives name this text, and the text itself says nothing of them. The
/// clean twin is `the_right_files_and_plan_give_one_mesh_with_its_programs`.
#[test]
fn a_text_that_does_not_say_its_data_is_refused_by_digest() {
    let mut given = files();
    given[0].1[1].1 = manifest(HEADLESS, COMPILED[1]);
    given[2].1[1].1 = HEADLESS.to_vec();
    let own = MeshPins {
        kernel_manifests: digest_of(&given[0]),
        ..pins()
    };
    let target = Mesh::pinned(own);
    let (f, _) = target.check(given, &[0]).expect("the files");
    let plan = deployment(vec![launch(1, &sha256(TEXTS[0]), None)]);
    let Err(TargetRefused::Files { group, why, .. }) = target.openers(f, &plan, &[0], 30) else {
        panic!("the mesh was made ready")
    };
    assert_eq!(group, "code objects");
    let digest = hex(&sha256(HEADLESS));
    let says = "does not begin with the lines that say what it takes and gives";
    assert_eq!(why, format!("the text of the program {digest} {says}"));
}

#[test]
fn a_runtime_of_two_files_is_refused() {
    let mut given = files();
    given[1].1.push(file("other.so", b"another"));
    let own = MeshPins {
        runtime: digest_of(&given[1]),
        ..pins()
    };
    let (group, why) = refusal(&Mesh::pinned(own), given);
    assert!(
        group == "TPU runtime" && why.contains("it is one file"),
        "{why}"
    );
}

#[test]
fn only_one_device_is_looked_for() {
    assert!(look_first(1).is_ok());
    assert!(look_first(0).is_err() && look_first(8).is_err());
}

#[test]
fn a_step_limit_outside_1_to_600_seconds_is_refused() {
    for limit in [0, 601] {
        assert!(
            no_openers(&right(), &[0], limit).contains(&format!("1 to 600 seconds, not {limit}"))
        );
    }
}

#[test]
fn a_refusal_of_the_vendor_keeps_its_words() {
    assert_eq!(
        no_openers(&right(), &[0], REFUSED_AT),
        "the vendor's own words"
    );
}

/// The declarations are of this device: their target is the one that a plan for it names.
#[test]
fn the_kernels_are_of_this_device() {
    assert_eq!(
        TpuKernels::<V5e>::target(),
        constants_of::<Tests, V5e>().backend
    );
    assert_eq!(
        TpuKernels::<V6e>::target(),
        constants_of::<Tests, V6e>().backend
    );
}

#[test]
fn the_constants_leave_room_beside_the_plans() {
    for (c, kind, chip) in [
        (constants_of::<Tests, V5e>(), "tpu:v5e", 16_909_332_480),
        (constants_of::<Tests, V6e>(), "tpu:v6e", 33_546_039_296),
    ] {
        assert_eq!(
            (c.device_kind, c.backend.as_str()),
            (format!("{kind}:8"), kind)
        );
        assert_eq!(c.copy_digest, [7; 32]);
        assert_eq!(c.device_memory_bytes, 8 * chip);
        assert_eq!(c.device_memory_bytes - c.max_plan_device_bytes, 8 << 30);
    }
}

/// The files of one program, with the one text of this test, whose manifest says that `compiled`
/// was made for `meshes`; and the pins of just these files, as a reviewer would write them.
fn made_for(meshes: &[&str], compiled: &[u8]) -> (MeshPins, Vec<NamedGroup>) {
    let mut given = files();
    given[0].1 = vec![(
        "one.manifest".to_owned(),
        manifest_for(TEXTS[0], compiled, meshes),
    )];
    given[2].1.truncate(1);
    given[3].1 = vec![file("one.pjrt", compiled)];
    let own = MeshPins {
        runtime: digest_of(&given[1]),
        kernel_manifests: digest_of(&given[0]),
    };
    (own, given)
}

/// Why a target for chips of the kind `K` refuses the manifest of such files. `None`: it takes
/// them.
fn kind_refused<K: ChipKind>(meshes: &[&str], compiled: &[u8]) -> Option<String> {
    let (own, given) = made_for(meshes, compiled);
    match MeshTarget::<Tests, K>::pinned(own).check(given, &[0]) {
        Ok(_) => None,
        Err(TargetRefused::Files { group, why, held }) => {
            assert!(held.is_none(), "no device was open");
            assert_eq!(group, "kernel manifests");
            Some(why)
        }
        Err(TargetRefused::Device { why, .. }) => panic!("a refusal of the device: {why}"),
    }
}

fn says(found: &str, wants: &str) -> Option<String> {
    Some(format!(
        "one.manifest says that its program was compiled for {found}, and this server runs programs for {wants} alone"
    ))
}

/// **One text that was compiled for both kinds of chip has one digest**, so a launch names both
/// files alike, and only the file's own manifest tells them apart. A server of one kind takes its
/// file and refuses the other's, though that one is pinned, has its digest and joins the text.
#[test]
fn a_file_of_the_other_kind_of_chip_is_refused_though_its_text_is_the_same() {
    let (first, second) = (COMPILED[0], COMPILED[1]);
    assert_eq!(kind_refused::<V5e>(&["v5e-8"], first), None);
    assert_eq!(kind_refused::<V6e>(&["v6e-8"], second), None);
    assert_eq!(
        kind_refused::<V6e>(&["v5e-8"], first),
        says("v5e-8", "v6e-8")
    );
    assert_eq!(
        kind_refused::<V5e>(&["v6e-8"], second),
        says("v6e-8", "v5e-8")
    );
}

/// The number of chips is held to eight, and a manifest that names two kinds or chips that nobody
/// builds for is for no server. The words name the first chips that are not the server's.
#[test]
fn a_manifest_of_two_kinds_of_chip_or_of_another_number_is_refused() {
    let of = |meshes: &[&str]| {
        (
            kind_refused::<V5e>(meshes, COMPILED[0]),
            kind_refused::<V6e>(meshes, COMPILED[0]),
        )
    };
    let both = |found| (says(found, "v5e-8"), says(found, "v6e-8"));
    let other = (says("v6e-8", "v5e-8"), says("v5e-8", "v6e-8"));
    assert_eq!(of(&["v5e-8", "v6e-8"]), other);
    assert_eq!(of(&["v6e-8", "v5e-8"]), other);
    assert_eq!(of(&["v5e-4"]), both("v5e-4"));
    assert_eq!(of(&["v6e-1"]), both("v6e-1"));
    assert_eq!(of(&["v5e-80"]), both("other chips"));
    assert_eq!(of(&["v7-8"]), both("other chips"));
}

/// A manifest without the line of its chips is for no server: nothing is taken for granted of it.
#[test]
fn a_manifest_that_names_no_chips_is_refused() {
    let none = "no chips that it names";
    assert_eq!(kind_refused::<V5e>(&[], COMPILED[0]), says(none, "v5e-8"));
    assert_eq!(kind_refused::<V6e>(&[], COMPILED[0]), says(none, "v6e-8"));
}

/// Every manifest of the set is asked, not only those of the texts that were given.
#[test]
fn one_manifest_of_another_kind_among_them_is_refused_by_its_name() {
    let mut given = files();
    given[0].1[1].1 = manifest_for(TEXTS[1], COMPILED[1], &["v6e-8"]);
    given[2].1.truncate(1);
    let own = MeshPins {
        kernel_manifests: digest_of(&given[0]),
        ..pins()
    };
    let (group, why) = refusal(&Mesh::pinned(own), given);
    assert_eq!(group, "kernel manifests");
    assert!(
        why.starts_with("two.manifest says that its program was compiled for v6e-8"),
        "{why}"
    );
}

/// All cells of buffer 0, eight bytes.
fn whole_buffer() -> ViewData {
    let linear = |constant| LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    let cell = || CellData {
        buffer: BufferIx(0),
        offset: AffineData {
            linear: linear(0),
            words: vec![],
        },
        width: 8,
    };
    ViewData {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: linear(1),
    }
}

/// A plan of `units` with one buffer, on the host.
fn plan_on_the_host(units: Vec<UnitData>) -> PlanData {
    let eight = LinearData {
        constant: 8,
        terms: vec![],
        stride_terms: vec![],
    };
    let mut p = plan(units);
    p.frame.allocs = vec![AllocData {
        device: 0,
        tiles: vec![eight],
    }];
    p.frame.buffers = vec![BufferData {
        alloc: 0,
        first: 0,
        count: 1,
    }];
    p
}

/// **A page that comes back from the host**: one plan copies it out, another sends it up again. The
/// same two copies in one plan whose host code reads what was copied out are taken.
#[test]
fn a_plan_that_sends_a_page_back_is_refused_by_name() {
    let mut d = right();
    let copy = |write: bool| {
        let mut one = deployment(vec![launch(1, &[7; 32], Some(0))])
            .contracts
            .remove(0);
        let e = &mut one.events[0];
        if write {
            e.writes.push(whole_buffer());
        } else {
            e.reads.push(whole_buffer());
        }
        one
    };
    let mut host = deployment(vec![launch(0, &[8; 32], None)])
        .contracts
        .remove(0);
    host.events[0].reads.push(whole_buffer());
    d.contracts.extend([copy(true), copy(false), host]);
    let of = |contract| UnitData {
        contract: ContractIx(contract),
        ..unit()
    };
    d.plans = vec![plan_on_the_host(vec![of(1)]), plan_on_the_host(vec![of(2)])];
    assert_eq!(no_openers(&d, &[0], 30), SENDS_BACK);
    // Host code of the first plan reads the page: it is no slot that is kept for another plan. What
    // is wrong then is another thing.
    d.plans[0].units.push(of(3));
    assert_ne!(no_openers(&d, &[0], 30), SENDS_BACK);
}
