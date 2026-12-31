//! **A plan with a kernel that takes a struct opens on a fake H100** (compiled only with
//! `--cfg coral_fake_driver`): the H100's own checks of its files, with the committed manifests and
//! struct tables of FlashAttention-3's three kernels, a stand-in for each object, and a plan of one
//! unit that runs that attention's own contract. Then what startup refuses: a table with a line
//! less, an argument that is no multiple of what its field's line says, and the same plan where no
//! table is pinned.
//!
//! No server for the H100 has a plan yet, so this one is made here. The plan verifier is not asked,
//! and nothing is launched.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_backend_cuda::{CudaBackend, CudaCollectives, CudaGpu, CudaOpener};
use coral_backend_gpu::files::{kernel_files, KernelFile, ObjectKind};
use coral_backend_gpu::table::{kernel_digest, pick_parts};
use coral_fake_driver::{fake_cuda_device, register_kernels};
use coral_ffi_fakes::cuda::{accept, Main, Product};
use coral_kernel_h100::catalog::TARGET;
use coral_kernel_h100::declared::table_digest_of;
use coral_device_h100::{H100Target, H100Vendor};
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_backend_gpu_init::Pins;
use coral_plan_ir::data::{ArgData, DeploymentData};
use coral_plan_ir::refusal::{Refusal, Site};
use coral_plan_devices::launch_args::{check_args, OFFSET_OUTSIDE};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{ContractIxWire, NodeIxWire, ParamIxWire, StreamIxWire};
use coral_plan_schema::kernel::*;
use coral_runtime_plugin::plugin::open::AtDevice;
use coral_runtime_plugin::plugin::pinned::{NamedBytes, PinnedFile};
use coral_runtime_plugin::plugin::target::{NamedGroup, ServedTarget, TargetRefused};
use coral_tcb::digest::sha256;
use coral_test_plans::read::nothing;
use std::cell::Cell;
use std::sync::{Mutex, PoisonError};
use support::device_table::{devices_at, open_table};

mod support;

/// One device claims the fake GPU at a time.
static GPU: Mutex<()> = Mutex::new(());

/// The kernels that the contract launches, in its order: the one that plans the step, Llama's
/// attention, which leaves a request's result in parts, and the one that joins them.
const PREPARE: &str = "fa3_prepare_varlen_w1";
const FORWARD: &str = "fa3_fwd_hd128_bf16_paged_split_causal_m64";
const JOIN: &str = "fa3_combine_bf16_k128_s32";

const TREE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../std/kernels/h100/kernels"
);

fn read(path: &str) -> String {
    std::fs::read_to_string(format!("{TREE}/{path}")).unwrap_or_else(|e| panic!("{path}: {e}"))
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// `text` with `new` in the place of the digest on its line `code-sha256`.
fn with_code(text: &str, new: &[u8; 32]) -> String {
    let old = text
        .lines()
        .find_map(|l| l.strip_prefix("code-sha256 "))
        .expect("a pin");
    text.replace(
        &format!("code-sha256 {old}"),
        &format!("code-sha256 {}", hex(new)),
    )
}

/// cuBLASLt's one file: any bytes, checked against their pin.
const LIBRARY: &[u8] = b"a stand-in for libcublasLt.so.13";

/// The files of startup, by group.
struct Files {
    manifests: Vec<NamedBytes>,
    tables: Vec<NamedBytes>,
    objects: Vec<NamedBytes>,
    pick: NamedBytes,
}

/// The committed files of the three kernels, the attention's first, each object a stand-in under
/// its manifest's pin; and one pick, since no startup takes an empty group.
fn files() -> Files {
    let mut all = Files {
        manifests: vec![],
        tables: vec![],
        objects: vec![],
        pick: (String::new(), vec![]),
    };
    for entry in [FORWARD, JOIN, PREPARE] {
        // No ELF file, so the driver's binding takes it for text, which ends in a NUL.
        let object = format!("a stand-in for {entry}\0").into_bytes();
        let manifest = with_code(
            &read(&format!("sm90-fa3/manifests/{entry}.manifest")),
            &sha256(&object),
        );
        all.manifests
            .push((format!("{entry}.manifest"), manifest.into_bytes()));
        all.tables.push((
            format!("{entry}.fields"),
            read(&format!("sm90-fa3/structs/{entry}.fields")).into_bytes(),
        ));
        all.objects.push((format!("{entry}.cubin"), object));
    }
    let pick = "lt_dsv2_down_m1_5cd9d979.manifest";
    let text = with_code(
        &read(&format!("cublaslt/manifests/{pick}")),
        &sha256(LIBRARY),
    );
    all.pick = (pick.to_string(), text.into_bytes());
    all
}

/// The pin of a group: the digest of its list, a line of name and digest for each file.
fn pin(files: &[NamedBytes]) -> [u8; 32] {
    sha256(
        files
            .iter()
            .map(|(name, b)| format!("{name} {}\n", hex(&sha256(b))))
            .collect::<String>()
            .as_bytes(),
    )
}

/// What startup says of plan `d` over `files`: the GPU ready to open, or the refusal; and how many
/// GPUs opened. `pinned`: whether the target pins the tables, which are then given too.
fn openers(
    files: &Files,
    d: &DeploymentData,
    pinned: bool,
) -> (Result<CudaOpener, TargetRefused>, usize) {
    let group =
        |name: &str, files: &[NamedBytes]| -> NamedGroup { (name.to_string(), files.to_vec()) };
    let runtime = [("libcudart.so.13".to_string(), b"a runtime".to_vec())];
    let library = [("libcublasLt.so.13".to_string(), LIBRARY.to_vec())];
    let picks = std::slice::from_ref(&files.pick);
    let mut given = vec![
        group("kernel manifests", &files.manifests),
        group("pick manifests", picks),
        group("CUDA runtime", &runtime),
        group("cuBLASLt", &library),
        group("code objects", &files.objects),
    ];
    if pinned {
        given.push(group("struct tables", &files.tables));
    }
    let pins = Pins {
        kernel_manifests: pin(&files.manifests),
        pick_manifests: pin(picks),
        runtime: pin(&runtime),
        matrix_library: pin(&library),
        struct_tables: pinned.then(|| pin(&files.tables)),
        ..coral_device_h100::pins::H100
    };
    let opened = Cell::new(0);
    let device =
        |ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]| -> Result<CudaGpu, String> {
            opened.set(opened.get() + 1);
            register_kernels(kernels);
            let [(_, bytes, pin)] = matrix else {
                return Err("cuBLASLt is one file".to_string());
            };
            fake_cuda_device(ordinal, Some((bytes.as_slice(), *pin)))
        };
    let collectives = |_: u32, _: Option<&'static str>| -> Result<CudaCollectives, String> {
        Err("one GPU".to_string())
    };
    let t: FakeTarget<H100Vendor, _, _> = FakeTarget {
        target: H100Target::pinned(pins),
        device,
        collectives,
    };
    let got = t.check(given, &[0]).and_then(|(f, told)| {
        assert_eq!(
            told.iter().any(|x| x.0 == "struct tables"),
            pinned,
            "the tables' pin is told where there is one"
        );
        t.openers(f, d, &[0], 60)
    });
    (got.map(|mut all| all.remove(0)), opened.get())
}

// ---------------------------------------------------------------- the plan

/// The host is row 1, so that the GPU is row 0.
const DEVICE: u64 = 0;
const PAGES: i64 = 64;
const PAGE_BYTES: u64 = 65_536;

fn number(n: i64) -> LinearWire {
    LinearWire {
        constant: n,
        terms: vec![],
        stride_terms: vec![],
    }
}

/// The contract of FlashAttention-3 for one token of one request, as a plan gets it from the H100's
/// catalog.
fn attention(policy: &PolicyWire) -> BuiltWire {
    let node = |base| NodeIdWire {
        base: NodeIxWire(base),
        sub: 0,
    };
    let op = NeedOpWire {
        node: node(3),
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        inputs: (0..3).map(node).collect(),
        op: 0,
        len: 4096,
    };
    let need = NeedWire {
        policy,
        leaves: &[],
        target: TARGET.to_string(),
        ops: vec![op],
        bucket: BatchBucketWire {
            requests: 1,
            tokens: 1,
        },
        max_picked_tokens: 1,
        item: ItemFormWire::Row,
        part: PartNeedWire::Whole,
        second_state_layout: None,
        state_layout: Some(StateShapeWire {
            unit_stride_bytes: PAGE_BYTES,
            cells_per_unit: 16,
            layer: 0,
            max_requests: 32,
            store: 0,
            units: None,
            steps_read: None,
        }),
        params: (0..)
            .zip(ROLES)
            .map(|(n, role)| (role.0.to_string(), ParamIxWire(n)))
            .collect(),
        rank: 0,
        device: DEVICE,
        ranks: vec![DEVICE],
    };
    let catalog = (coral_llama31_h100::H100.catalog)();
    let mut entries = catalog.entries.iter().filter(|e| e.covers.matches(&need));
    let (Some(entry), None) = (entries.next(), entries.next()) else {
        panic!("not one entry covers the attention")
    };
    entry
        .build
        .of(&need)
        .unwrap_or_else(|e| panic!("{}: {e}", entry.id))
}

/// The plan's parameters, each with its range.
const ROLES: [(&str, (i64, i64)); 4] = [
    ("requests", (0, 1)),
    ("rows", (0, 1)),
    ("pages", (PAGES, PAGES)),
    ("slots", (32, 32)),
];

/// A plan of that one unit, each buffer in an allocation of its own on the GPU, whose launches name
/// the kernels of `f` over their stand-ins.
fn plan(f: &Files) -> DeploymentData {
    let row = |id: &str, words: &[u64]| RegisteredSpecWire {
        id: id.to_string(),
        attributes: words.to_vec(),
    };
    let policy = PolicyWire {
        ops: vec![row("coral/attention", &[1, 32, 8, 128, 1, 0, 0, 0])],
        codecs: [
            "coral/f32",
            "coral/bf16",
            "coral/u32",
            "coral/i32",
            "coral/i64",
        ]
        .map(|c| row(c, &[]))
        .to_vec(),
        ..nothing().policy
    };
    let BuiltWire {
        mut contract,
        run_first: before,
        binding,
        buffers,
        origin: _,
    } = attention(&policy);
    assert!(before.is_none(), "its unit makes the schedule too");

    let read = kernel_files(
        ObjectKind::Cubin,
        &f.manifests,
        &f.tables,
        f.objects.clone(),
    );
    let kernels = read
        .unwrap_or_else(|e| panic!("{}: {:?}", e.manifest, e.why))
        .kernels;
    let mut named = vec![];
    for l in contract.events.iter_mut().flat_map(|e| &mut e.launches) {
        let is =
            |k: &&KernelFile| table_digest_of(entry_of(k)).is_some_and(|d| d[..] == l.digest[..]);
        let k = kernels.iter().find(is).expect("one of the three kernels");
        l.digest = kernel_digest(k).expect("a digest").to_vec();
        named.push(entry_of(k));
    }
    assert_eq!(
        named,
        [PREPARE, FORWARD, JOIN],
        "the contract launches all, in this order"
    );

    let pool = PAGES * i64::try_from(PAGE_BYTES).expect("small");
    let bytes = |b: &BufferRoleWire| b.bytes.map_or(pool, |n| i64::try_from(n).expect("small"));
    let frame = FrameWire {
        params: ROLES.map(|r| r.1).to_vec(),
        allocs: buffers
            .iter()
            .map(|b| AllocWire {
                device: DEVICE,
                tiles: vec![number(bytes(b))],
            })
            .collect(),
        buffers: (0..)
            .zip(&buffers)
            .map(|(alloc, _)| BufferWire {
                alloc,
                first: 0,
                count: 1,
            })
            .collect(),
    };
    let unit = UnitWire {
        contract: ContractIxWire(0),
        binding,
        stream: StreamIxWire(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let plan = PlanWire {
        units: vec![unit],
        streams: 1,
        entry: vec![],
        exit: vec![],
        exit_srcs: vec![],
        frame,
        captured: None,
        hints: vec![],
    };
    let device = |kind| DeviceWire {
        node: 0,
        kind,
        ordinal: 0,
    };
    let devices = vec![
        device(DeviceKindWire::Device {
            backend: TARGET.to_string(),
        }),
        device(DeviceKindWire::Host),
    ];
    deployment_of(DeploymentWire {
        policy,
        devices,
        contracts: vec![contract],
        plans: vec![plan],
        ..nothing()
    })
}

/// The entry of kernel `k`, by its manifest's name.
fn entry_of(k: &KernelFile) -> &str {
    k.manifest
        .strip_suffix(".manifest")
        .expect("a manifest's name")
}

/// The refusal's group and words.
fn why(got: Result<CudaOpener, TargetRefused>) -> (String, String) {
    match got {
        Err(TargetRefused::Files { group, why, .. }) => {
            println!("{group}: {why}");
            (group, why)
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("a GPU is ready to open"),
    }
}

// ---------------------------------------------------------------- the tests

/// The GPU open with the files of `f` for plan `d`.
fn opened(f: &Files, d: &DeploymentData) -> CudaBackend {
    let pick = pick_parts(&f.pick.1).expect("a product");
    let workspace = usize::try_from(pick.max_workspace).expect("small");
    accept(
        pick.algo,
        Product::One(Main {
            grid: [1, 1, 1],
            shared: 0,
        }),
        workspace,
    );
    let (got, count) = openers(f, d, true);
    let opener = got.unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(count, 1);
    let parts = open_table::<CudaBackend, _>(
        &devices_at("cuda:sm_90", &[DEVICE], 2),
        vec![AtDevice {
            device_id: DEVICE,
            home: 1,
            opener,
        }],
    );
    parts.unwrap_or_else(|e| panic!("{e:?}")).devs.remove(0)
}

/// **The plan opens**: the GPU loads the three kernels, and has the code of each launch, by the
/// digest that covers its struct's runs.
#[test]
fn a_plan_with_a_kernel_that_takes_a_struct_opens() {
    let _one = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    let f = files();
    let d = plan(&f);
    let gpu = opened(&f, &d);
    let launches: Vec<_> = d.contracts[0]
        .events
        .iter()
        .flat_map(|e| &e.launches)
        .collect();
    assert_eq!(launches.len(), 3);
    for l in launches {
        assert!(H100Target::has_code(&gpu, l), "a launch without its code");
    }
}

/// **A table with one field's line less is refused by its kernel's manifest and the struct's
/// place**, whichever line it is, with no GPU opened. The pin is that of the shorter table, so the
/// pin does not refuse it.
#[test]
fn a_table_without_one_fields_line_is_refused_by_name() {
    let _one = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    let f = files();
    let d = plan(&f);
    let text = String::from_utf8(f.tables[0].1.clone()).expect("text");
    let fields: Vec<&str> = text.lines().filter(|l| l.starts_with("field ")).collect();
    let key = fields
        .iter()
        .position(|l| l.contains(" mainloop.ptr_K "))
        .expect("the keys' pointer");
    for line in [fields[0], fields[key], fields[fields.len() - 1]] {
        let short = text.replacen(&format!("{line}\n"), "", 1);
        assert_eq!(short.len() + line.len() + 1, text.len());
        let mut f = files();
        f.tables[0].1 = short.into_bytes();
        let (got, opened) = openers(&f, &d, true);
        let (group, why) = why(got);
        assert_eq!((group.as_str(), opened), ("kernel manifests", 0), "{line}");
        let said = why.starts_with(&format!("{FORWARD}.manifest: the table of a struct "));
        assert!(said && why.ends_with(", parameter 0"), "{line}: {why}");
    }
}

/// **A field is asked by its own line**: the query's pointer, 16 bytes further, passes; 8 bytes
/// further it is no multiple of the 16 of its line, and the plan is refused by the manifest and the
/// argument, with no GPU opened.
#[test]
fn a_field_off_its_lines_multiple_is_refused() {
    let _one = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    let f = files();
    let first = String::from_utf8(f.tables[0].1.clone()).expect("text");
    assert!(first.contains("\nfield params 0 ptr mainloop.ptr_Q 16 range32\n"));
    let with = |more: i64| {
        let mut d = plan(&f);
        match &mut d.contracts[0].events[1].launches[0].args[0] {
            ArgData::Ptr { offset, .. } => offset.linear.constant += more,
            _ => panic!("the query is no pointer"),
        }
        openers(&f, &d, true)
    };
    let (got, opened) = with(16);
    assert!(got.is_ok() && opened == 1);
    drop(got);
    let (got, opened) = with(8);
    let (group, why) = why(got);
    assert_eq!((group.as_str(), opened), ("kernel manifests", 0));
    assert!(
        why.starts_with(&format!("{FORWARD}.manifest, parameter 0: ")),
        "{why}"
    );
    assert!(why.contains("took for granted, 16 (plan 0"), "{why}");
}

/// **A struct's pointer stays inside its buffer**: the plan verifier's check of launch arguments
/// (`launch_args::check_args`) takes the plan, and refuses it by the place of the argument when any
/// one pointer field of the attention or of the join points past its buffer. How many fields there
/// are is counted.
#[test]
fn a_structs_pointer_past_its_buffer_is_refused_by_its_place() {
    let d = plan(&files());
    let refused = |d: &DeploymentData| match check_args(
        &d.devices,
        &d.plans[0].frame,
        &d.contracts[0],
        Site::none(),
        &mut 0,
    ) {
        Ok(()) => None,
        Err(Refusal::Failed { cause, values, .. }) => Some((cause, values)),
        Err(other) => panic!("{other:?}"),
    };
    assert_eq!(refused(&d), None);
    let mut fields = 0;
    for event in [1, 2] {
        for slot in 0..d.contracts[0].events[event].launches[0].args.len() {
            let mut d = d.clone();
            let ArgData::Ptr { buffer, offset } =
                &mut d.contracts[0].events[event].launches[0].args[slot]
            else {
                continue;
            };
            let alloc = d.plans[0].frame.buffers[usize::try_from(buffer.0).expect("small")].alloc;
            let bytes = &d.plans[0].frame.allocs[usize::try_from(alloc).expect("small")].tiles[0];
            assert!(bytes.terms.is_empty(), "a buffer of a fixed size");
            let at = i64::try_from(buffer.0).expect("small");
            offset.linear.constant += bytes.constant + 16;
            assert_eq!(
                refused(&d),
                Some((OFFSET_OUTSIDE, vec![event as i64, 0, slot as i64, at])),
                "event {event}, argument {slot}"
            );
            fields += 1;
        }
    }
    println!("{fields} pointers in the two structs");
    assert!(fields > 4);
}

/// Where the target pins no table, no struct is read, so no file has the digest that a launch
/// names, and the plan is refused.
#[test]
fn without_a_pinned_table_the_plan_is_refused() {
    let _one = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    let f = files();
    let (got, opened) = openers(&f, &plan(&f), false);
    let (group, why) = why(got);
    assert_eq!((group.as_str(), opened), ("kernel manifests", 0));
    assert!(
        why.starts_with("a launch: no file that was opened"),
        "{why}"
    );
}

/// **A graph probe makes a launch with tensor maps again** (`--cfg coral_graph_probe`): the maps
/// are the driver's own of the pointers as the kept launch has them. DeepGEMM's product for 8-bit
/// codes takes four. A moved pointer gives the map at the new address, and one off the 16 bytes of
/// a map is refused before the driver is asked. Another build of the kernel can stand in its place,
/// which is how a kernel that is broken on purpose is run.
#[cfg(coral_graph_probe)]
#[test]
fn a_kept_launch_with_tensor_maps_is_made_again() {
    use coral_backend_gpu::capture::order::NodeWork;
    use coral_backend_gpu::device::probe::ProbeCall;
    use coral_backend_gpu::layout::MapAt;
    use coral_backend_gpu::pack::Slot;
    use coral_fake_driver::maps::encoded;
    use coral_driver_ffi::LibRun;

    let _one = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    let f = files();
    let mut gpu = opened(&f, &plan(&f));
    let entry = "dgswab_n1024_k2048_b128x16_s8_c1";
    let table = read(&format!("sm90-fp8-linear/structs/{entry}.fields"));
    // The kernel whose object is `words`, loaded as a startup loads one.
    let loaded = |gpu: &mut CudaBackend, words: &str| {
        let object = format!("{words}\0").into_bytes();
        let manifest = with_code(
            &read(&format!("sm90-fp8-linear/manifests/{entry}.manifest")),
            &sha256(&object),
        );
        let all = kernel_files(
            ObjectKind::Cubin,
            &[(format!("{entry}.manifest"), manifest.into_bytes())],
            &[(format!("{entry}.fields"), table.clone().into_bytes())],
            vec![(format!("{entry}.cubin"), object)],
        );
        let all = all.unwrap_or_else(|e| panic!("{e:?}"));
        let [k] = &all.kernels[..] else {
            panic!("one kernel")
        };
        register_kernels(&all.kernels);
        gpu.load_kernel(k).expect("the kernel loads");
        let name = std::ffi::CString::new(k.symbol.clone()).expect("a symbol");
        gpu.probe_dev()
            .load(&k.code, &k.code_sha256, &name, k.block, k.smem)
            .expect("the kernel that is loaded")
    };
    let id = loaded(&mut gpu, "a stand-in for the product");

    // The result, the rows' scales, the rows and the layout of the struct, then what the maps of
    // the codes, of the weights, of the scales and of the result stand on.
    let at = |n: u64| 0x7000_0000_0000 + n * 0x10_0000;
    let rows = 32;
    let kept = |d: u64| {
        let maps = [
            Slot::Ptr(at(3)),
            Slot::Ptr(at(4)),
            Slot::Ptr(at(5)),
            Slot::Ptr(d),
        ];
        let first = [
            Slot::Ptr(at(0)),
            Slot::Ptr(at(1)),
            Slot::Scalar {
                value: rows,
                width: 4,
            },
            Slot::Ptr(at(2)),
        ];
        ProbeCall::Kernel(id, [first, maps].concat(), [132, 1, 1])
    };
    // What the captured node holds.
    let node = |gpu: &mut CudaBackend, d: u64| -> Result<Vec<u8>, String> {
        gpu.probe_call(&kept(d))?;
        gpu.probe_capture(&[kept(d)])?;
        let read = gpu
            .probe_dev()
            .last_read_back()
            .ok_or("nothing read back")?;
        match &read.nodes[..] {
            [one] => match &one.work {
                NodeWork::Kernel {
                    params: Some(p), ..
                } => Ok(p.clone()),
                _ => Err("no launch".to_string()),
            },
            _ => Err(format!("{} nodes", read.nodes.len())),
        }
    };
    let result = |d: u64| MapAt {
        addr: d,
        elem: 9,
        dims: vec![1024, rows],
        strides: vec![2048],
        tile: vec![128, 16],
        swizzle: 0,
        l2: 3,
        fill: 0,
    };
    let has = |bytes: &[u8], m: &MapAt| bytes.windows(128).any(|w| w == encoded(m));
    for d in [at(6), at(6) + 2048] {
        let bytes = node(&mut gpu, d).expect("the launch is made again");
        assert!(
            has(&bytes, &result(d)) && !has(&bytes, &result(d + 2048)),
            "the map of the result at {d:#x}"
        );
    }
    let why = node(&mut gpu, at(6) + 8).expect_err("a map off its 16 bytes");
    assert_eq!(
        why, "Map { slot: 7 }",
        "our own check of the argument, and not the driver"
    );

    // Another build in its place takes the same arguments; what is not loaded, and a call of no
    // kernel, are refused by name.
    let other = loaded(&mut gpu, "a stand-in for a broken one");
    let code =
        |gpu: &CudaBackend, c: &ProbeCall| gpu.probe_code(c).expect("a kernel that is loaded");
    let ProbeCall::Kernel(_, slots, grid) = kept(at(6)) else {
        panic!("a kernel")
    };
    let broken = ProbeCall::Kernel(other, slots, grid);
    let digest = code(&gpu, &broken);
    assert_ne!(digest, code(&gpu, &kept(at(6))));
    assert_eq!(gpu.probe_instead(&kept(at(6)), &digest), Ok(broken.clone()));
    gpu.probe_call(&broken)
        .expect("it takes what the right one takes");
    let not_loaded = gpu.probe_instead(&kept(at(6)), &[0; 32]);
    assert_eq!(
        not_loaded,
        Err("no kernel of this digest is loaded".to_string())
    );
    let pick = ProbeCall::Pick(LibRun {
        pick: 0,
        m: 1,
        addrs: [at(0); 4],
        workspace: 0,
        workspace_len: 0,
    });
    assert_eq!(
        gpu.probe_instead(&pick, &digest),
        Err("a call of no kernel".to_string())
    );
}
