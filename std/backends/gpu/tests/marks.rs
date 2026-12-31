//! Tests of what a target asks of a plan, given the files that load
//! (`coral_backend_gpu::backend::marks::asked_of`). No GPU opens. They cover the six words of a
//! matrix library's product, flags, tensor maps, shared memory, clusters and the early start. The
//! multiples that a vendor's library asks of its operands and workspace stand beside its pin
//! (`std/devices/<device>/src/pins.rs`). The rules themselves are tested in
//! `plan/devices/tests/marked_pointers.rs`, and the MI210's startup in
//! `tests/fake-driver/tests/marked_pointers.rs`.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "test helpers fail the test loudly"
)]
use coral_backend_gpu::backend::marks::asked_of;
use coral_backend_gpu::files::{
    by_value_of, kernel_files, pick_files, KernelFile, ObjectKind, EarlyStart, PickFile,
};
use coral_backend_gpu::key::{kernel_code_key, KernelCode, EARLY_START};
use coral_backend_gpu::layout::args::boxes::boxes_of;
use coral_backend_gpu::layout::{sizes_of, ByValue, ByteRun, Holds, OwnedRole, SizeExpr, StructBytes};
use coral_backend_gpu::table::{kernel_digest, pick_parts};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_devices::boxes::{TensorBoxSpec, CAUSE_BOX_END, CAUSE_BOX_POINTER};
use coral_plan_devices::marked_pointers::{check_marked_pointers, CodeRequirements};
use coral_plan_devices::shared_need::SharedMemoryNeed;
use coral_plan_devices::slot_asks::{ArgumentRequirement, ArgumentKind};

/// The folder of the committed manifests of hipBLASLt's products.
const PICKS: &str = "../../kernels/mi210/kernels/hipblaslt/manifests";

/// The most shared memory of the target in these tests.
const MOST: u32 = 65_536;
/// The most blocks of a cluster on an H100.
const TOGETHER: u32 = 8;

fn plain(constant: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn ptr(bytes: i64) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(0),
        offset: plain(bytes),
    }
}

/// One plan with one launch of the code `digest`, which passes `args`. Device 0 is the GPU and
/// holds the one buffer, of 1 MiB.
fn deployment(digest: &[u8], args: Vec<ArgData>) -> DeploymentData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: digest.to_vec(),
        grid: vec![plain(1); 3],
        block: vec![plain(1); 3],
        peer: None,
        args,
        comm: None,
    };
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: vec![],
        writes: vec![],
        int_pre: vec![],
        int_post: vec![],
    };
    let binding = BindingData {
        body_nodes: vec![],
        item_group: plain(0),
        item_index: plain(0),
        inputs: vec![],
        outputs: vec![],
    };
    let unit = UnitData {
        contract: ContractIx(0),
        binding,
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    };
    let tile = LinearData {
        constant: 1 << 20,
        terms: vec![],
        stride_terms: vec![],
    };
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![DeviceData {
            node: 0,
            kind: DeviceKindData::Device {
                backend: "a GPU".into(),
            },
            ordinal: 0,
        }],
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
            events: vec![event],
            items: plain(0),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }],
        plans: vec![PlanData {
            units: vec![unit],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![AllocData {
                    device: 0,
                    tiles: vec![tile],
                }],
                buffers: vec![BufferData {
                    alloc: 0,
                    first: 0,
                    count: 1,
                }],
            },
            captured: None,
            hints: vec![],
        }],
    }
}

/// The first committed manifest of a matrix library's product, with `takes` as the multiples that
/// its library asks of the six words of a launch, and its launch digest.
fn pick(takes: [u64; 6]) -> (PickFile, Vec<u8>) {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(PICKS);
    let path = std::fs::read_dir(dir)
        .expect("the manifests")
        .map(|e| e.expect("an entry").path())
        .min();
    let path = path.expect("a manifest");
    let bytes = std::fs::read(&path).expect("a committed manifest");
    let digest = pick_parts(&bytes).expect("a pick").digest.to_vec();
    let name = path
        .file_name()
        .expect("a name")
        .to_string_lossy()
        .into_owned();
    let mut picks =
        pick_files(vec![(name, bytes)], takes).unwrap_or_else(|e| panic!("{:?}", e.why));
    (picks.remove(0), digest)
}

/// What `asked_of` says of a plan that launches `p`: the weight, x and d lie `operands` bytes into
/// the buffer, and `workspace` is the workspace's address.
fn product(
    (p, digest): &(PickFile, Vec<u8>),
    operands: [i64; 3],
    workspace: ArgData,
) -> Result<(), String> {
    let number = |v, width| ArgData::Scalar {
        value: plain(v),
        width,
    };
    let [w, x, d] = operands.map(ptr);
    let d = deployment(
        digest,
        vec![w, x, d, number(33, 4), workspace, number(4_128_784, 8)],
    );
    asked_of(&[], std::slice::from_ref(p), &d, MOST, TOGETHER)
}

/// With a library that asks for operands at multiples of 16 bytes and a workspace at a multiple of
/// 256, a word that is not such a multiple is refused by the manifest's name, the word's index and
/// the multiple.
#[test]
fn a_product_off_its_librarys_multiples_is_refused_by_name() {
    let p = pick([16, 16, 16, 1, 256, 1]);
    assert_eq!(product(&p, [0, 4_096, 16], ptr(256)), Ok(()));
    assert_eq!(
        product(&p, [0, 0, 0], ArgData::Null),
        Ok(()),
        "no workspace"
    );
    for (at, operands) in [(0, [8, 0, 0]), (1, [0, 24, 0]), (2, [0, 0, 8])] {
        let why = product(&p, operands, ptr(0)).expect_err("an operand 8 bytes off");
        println!("{why}");
        assert!(
            why.starts_with(&format!("{}, parameter {at}: ", p.0.name))
                && why.contains(", 16 (plan 0"),
            "{why}"
        );
    }
    let why = product(&p, [0; 3], ptr(128)).expect_err("a workspace 128 bytes off");
    println!("{why}");
    assert!(
        why.starts_with(&format!("{}, parameter 4: ", p.0.name)) && why.contains(", 256 (plan 0"),
        "{why}"
    );
}

/// Where the library asks for no multiple, the same offsets pass; the number of words is checked
/// all the same. A multiple that does not divide 256 is refused, 0 too.
#[test]
fn a_product_without_numbers_has_six_words_all_the_same() {
    let p = pick([1; 6]);
    assert_eq!(product(&p, [8, 24, 8], ptr(128)), Ok(()));
    let five = deployment(
        &p.1,
        vec![ptr(0), ptr(0), ptr(0), ArgData::Null, ArgData::Null],
    );
    let why =
        asked_of(&[], std::slice::from_ref(&p.0), &five, MOST, TOGETHER).expect_err("five words");
    assert!(
        why.starts_with(&format!(
            "{}: a launch passes another number of arguments",
            p.0.name
        )),
        "{why}"
    );
    for wrong in [0, 24, 512] {
        let p = pick([1, wrong, 1, 1, 1, 1]);
        let why = product(&p, [0; 3], ptr(0)).expect_err("no divisor of 256");
        assert!(
            why.starts_with(&format!("{}, parameter 1: ", p.0.name)),
            "{why}"
        );
    }
}

/// **Each word of a product is of its own kind.** Refused, by the word's index: a number, even 0,
/// for the workspace's address, or one for the address of the weight or of d; a pointer for the
/// rows; the rows in 8 bytes; and a null for the workspace's size.
#[test]
fn a_word_of_another_kind_is_refused_by_its_place() {
    for takes in [[16, 16, 16, 1, 256, 1], [1; 6]] {
        let (p, digest) = pick(takes);
        let number = |v, width| ArgData::Scalar {
            value: plain(v),
            width,
        };
        let right = || {
            vec![
                ptr(0),
                ptr(0),
                ptr(0),
                number(33, 4),
                ArgData::Null,
                number(0, 8),
            ]
        };
        let asked = |args| {
            asked_of(
                &[],
                std::slice::from_ref(&p),
                &deployment(&digest, args),
                MOST,
                TOGETHER,
            )
        };
        assert_eq!(asked(right()), Ok(()));
        // One of the six left out.
        let why = asked(right()[..5].to_vec()).expect_err("five words");
        assert!(
            why.starts_with(&format!(
                "{}: a launch passes another number of arguments",
                p.name
            )),
            "{why}"
        );
        for (at, wrong) in [
            (4, number(0, 8)),
            (4, number(4_128_784, 8)),
            (0, number(4_096, 8)),
            (2, number(4_096, 8)),
            (3, ptr(0)),
            (3, number(33, 8)),
            (5, ArgData::Null),
        ] {
            let mut args = right();
            args[at] = wrong;
            let why = asked(args).expect_err("another kind");
            assert!(
                why.starts_with(&format!("{}, parameter {at}: ", p.name)),
                "{why}"
            );
        }
    }
}

/// **A flag of 2 or 256 is refused**, as a field of a struct (as `is_causal` is in
/// FlashAttention-3) and as a parameter, by the manifest's name and the argument's index. 0 and 1
/// pass.
#[test]
fn a_flag_of_two_is_refused() {
    let code = b"no code object".to_vec();
    let sha: String = coral_tcb::digest::sha256(&code)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let text = format!(
        "coral-code-object 1\nentry k_flag\nsymbol coral_k\ntarget cuda:sm_90a:32\ncode-sha256 {sha}\nblock 1\nshared 0\n\
         param s b16 1\nparam on bool 1\nabi 0 16\nabi 16 1\n"
    );
    let table = b"field s 0 ptr s.x 16 index64\nfield s 8 bool s.is_causal\npad s 9 7\n".to_vec();
    let read = kernel_files(
        ObjectKind::Cubin,
        &[("k_flag.manifest".into(), text.into_bytes())],
        &[("k_flag.fields".into(), table)],
        vec![("k_flag.cubin".into(), code)],
    );
    let kernels = read
        .unwrap_or_else(|e| panic!("{}: {:?}", e.manifest, e.why))
        .kernels;
    let digest = kernel_digest(&kernels[0]).expect("a digest");
    let number = |v| ArgData::Scalar {
        value: plain(v),
        width: 4,
    };
    let asked = |field, param| {
        let d = deployment(&digest, vec![ptr(0), number(field), number(param)]);
        asked_of(&kernels, &[], &d, MOST, TOGETHER)
    };
    for (field, param) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        assert_eq!(asked(field, param), Ok(()), "{field} {param}");
    }
    for (at, why) in [
        (1, asked(2, 0)),
        (2, asked(0, 2)),
        (1, asked(256, 0)),
        (2, asked(0, 256)),
    ] {
        let why = why.expect_err("a flag of 2 or 256");
        assert!(
            why.starts_with(&format!(
                "k_flag.manifest, parameter {at}: a number is not shown"
            )),
            "{why}"
        );
    }
}

/// **A kernel that takes an address of the backend's own is refused by name**, whether or not a
/// plan launches it, and so is one built for a cluster with a side that does not divide 256, or
/// with more blocks than the GPU runs together. One that could start early is taken: its launch
/// starts after the work ahead of it.
#[test]
fn a_kernel_that_no_launch_is_like_is_refused_by_name() {
    let plain = || KernelFile {
        manifest: "k_odd.manifest".into(),
        ..kernel(0)
    };
    let struct_of = |run| {
        let fields = StructBytes {
            bytes: 8,
            spans: vec![ByteRun {
                at: 0,
                bytes: 8,
                run,
            }],
        };
        vec![ByValue {
            param: 0,
            fields,
            steps: vec![],
            maps: vec![],
        }]
    };
    let mut none = deployment(&[], vec![]);
    none.plans.clear();
    let ask = |k: KernelFile| asked_of(&[plain(), k], &[], &none, MOST, TOGETHER);
    assert_eq!(ask(plain()), Ok(()));
    assert_eq!(
        ask(KernelFile {
            by_value: struct_of(Holds::Number),
            ..plain()
        }),
        Ok(())
    );
    for triggers_after_wait in [false, true] {
        assert_eq!(
            ask(KernelFile {
                pdl: Some(EarlyStart {
                    triggers_after_wait
                }),
                ..plain()
            }),
            Ok(()),
            "launched plainly"
        );
    }
    for (k, why) in [
        (
            KernelFile {
                cluster: [3, 1, 1],
                ..plain()
            },
            "a number that does not divide 256",
        ),
        (
            KernelFile {
                cluster: [1, 1, 0],
                ..plain()
            },
            "a number that does not divide 256",
        ),
        (
            KernelFile {
                cluster: [4, 4, 1],
                ..plain()
            },
            "a larger cluster of blocks than this GPU runs together, 8",
        ),
        (
            KernelFile {
                cluster: [256, 256, 256],
                ..plain()
            },
            "a larger cluster",
        ),
        (
            KernelFile {
                by_value: struct_of(Holds::Owned {
                    role: OwnedRole::Table,
                }),
                ..plain()
            },
            "only a fused collective gives",
        ),
    ] {
        let said = ask(k).expect_err(why);
        assert!(
            said.starts_with("k_odd.manifest: ") && said.contains(why),
            "{said}"
        );
    }
}

/// **A kernel's tensor map must lie in its buffer**: 4 experts of 32 rows of 64 bytes fill 8,192
/// bytes, and the launch says how many experts there are. Refused, by the manifest's name and the
/// map's index among the arguments: one expert more, a buffer one byte shorter, a start 16 bytes
/// further on, an address that is not a multiple of 16, no expert, and a buffer that the event does
/// not read.
#[test]
fn a_tensor_map_past_its_buffer_is_refused_by_name() {
    let code = b"no code object".to_vec();
    let sha: String = coral_tcb::digest::sha256(&code)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let text = format!(
        "coral-code-object 1\nentry k_map\nsymbol coral_k\ntarget cuda:sm_90:32\ncode-sha256 {sha}\nblock 1\nshared 0\n\
         param on bool 1\nparam w tmap 16\nparam n i32 1\nfamily carry E in n 0\n\
         family tmap w u8 dims 64 32 E strides packed box 64 32 1 swizzle 64b l2 none read\nfamily end\nabi 0 1\nabi 64 128\nabi 192 4\n"
    );
    let read = kernel_files(
        ObjectKind::Cubin,
        &[("k_map.manifest".into(), text.into_bytes())],
        &[],
        vec![("k_map.cubin".into(), code)],
    );
    let kernels = read
        .unwrap_or_else(|e| panic!("{}: {:?}", e.manifest, e.why))
        .kernels;
    let digest = kernel_digest(&kernels[0]).expect("a digest");
    let number = |v| ArgData::Scalar {
        value: plain(v),
        width: 4,
    };
    let asked = |at, experts, bytes, reads: bool| {
        let mut d = deployment(&digest, vec![number(1), ptr(at), number(experts)]);
        d.plans[0].frame.allocs[0].tiles[0].constant = bytes;
        let cells = vec![CellData {
            buffer: BufferIx(0),
            offset: plain(0),
            width: 1,
        }];
        let lane = plain(0).linear;
        let view = ViewData {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            cells,
            write_units: vec![],
            codec: 0,
            lane,
        };
        d.contracts[0].events[0].reads.extend(reads.then_some(view));
        asked_of(&kernels, &[], &d, MOST, TOGETHER)
    };
    assert_eq!(asked(0, 4, 8_192, true), Ok(()));
    assert_eq!(asked(2_048, 3, 8_192, true), Ok(()));
    let past = "a buffer is not shown to hold the whole box that starts in it, which reaches";
    for (got, why) in [
        (asked(0, 5, 8_192, true), format!("{past}, 10240 bytes")),
        (asked(0, 4, 8_191, true), format!("{past}, 8192 bytes")),
        (asked(16, 4, 8_192, true), format!("{past}, 8192 bytes")),
        (
            asked(8, 3, 8_192, true),
            "an argument is no multiple of the number that".into(),
        ),
        (asked(0, 0, 8_192, true), "a size of a box may be 0".into()),
        (
            asked(0, 4, 8_192, false),
            "a kernel reads a box in a buffer that its event does not read".into(),
        ),
    ] {
        let said = got.expect_err(&why);
        assert!(
            said.starts_with(&format!("k_map.manifest, parameter 1: {why}")),
            "{said}"
        );
    }
}

/// **Each of a kernel's two maps is held to its own argument**: the first, of 2 rows, is read, and
/// the second, of 8, is written after it. Refused: a written map that the contract's writes do not
/// cover, whether the two addresses or the two uses are exchanged, and a written map that ends past
/// the buffer.
#[test]
fn two_tensor_maps_are_each_held_to_their_own_buffer_and_writes() {
    let code = b"no code object".to_vec();
    let sha: String = coral_tcb::digest::sha256(&code)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let line = |name: &str, rows: u32, way: &str| {
        format!("family tmap {name} u8 dims 64 {rows} strides packed box 64 1 swizzle 64b l2 none {way}\n")
    };
    let kernel = |ways: [&str; 2]| {
        let text = format!(
            "coral-code-object 1\nentry k_two\nsymbol coral_k\ntarget cuda:sm_90:32\ncode-sha256 {sha}\nblock 1\nshared 0\n\
             param a tmap 16\nparam d tmap 16\n{}{}family end\nabi 0 128\nabi 128 128\n",
            line("a", 2, ways[0]),
            line("d", 8, ways[1]),
        );
        let files = [("k_two.manifest".into(), text.into_bytes())];
        let read = kernel_files(
            ObjectKind::Cubin,
            &files,
            &[],
            vec![("k_two.cubin".into(), code.clone())],
        );
        read.unwrap_or_else(|e| panic!("{}: {:?}", e.manifest, e.why))
            .kernels
    };
    let form = |constant, terms| LinearData {
        constant,
        terms,
        stride_terms: vec![],
    };
    let asked = |ways, a, d| {
        let kernels = kernel(ways);
        let digest = kernel_digest(&kernels[0]).expect("a digest");
        let mut plan = deployment(&digest, vec![ptr(a), ptr(d)]);
        plan.plans[0].frame.allocs[0].tiles[0].constant = 640;
        let bounds = vec![form(8, vec![]), form(64, vec![])];
        let offset = form(128, vec![(64, VarData::Dim(0)), (1, VarData::Dim(1))]);
        let cell = CellData {
            buffer: BufferIx(0),
            offset: AffineData {
                linear: offset,
                words: vec![],
            },
            width: 1,
        };
        let (cells, write_units) = (vec![cell.clone()], vec![cell]);
        let rows = ViewData {
            rank: 2,
            bounds,
            guards: vec![],
            cells,
            write_units,
            codec: 0,
            lane: form(0, vec![]),
        };
        let e = &mut plan.contracts[0].events[0];
        (e.reads, e.writes) = (vec![rows.clone()], vec![rows]);
        asked_of(&kernels, &[], &plan, MOST, TOGETHER)
    };
    assert_eq!(asked(["read", "write"], 0, 128), Ok(()));
    for (got, at, why) in [
        (
            asked(["read", "write"], 128, 0),
            1,
            "a kernel writes a box that its contract's writes are not shown to cover",
        ),
        (
            asked(["write", "read"], 0, 128),
            0,
            "a kernel writes a box that its contract's writes are not shown to cover",
        ),
        (
            asked(["read", "write"], 0, 144),
            1,
            "a buffer is not shown to hold the whole box",
        ),
    ] {
        let said = got.expect_err(why);
        assert!(
            said.starts_with(&format!("k_two.manifest, parameter {at}: {why}")),
            "{said}"
        );
    }
}

/// The largest value of every size that a launch gives, in the test below. It is not a multiple of
/// 4, to which some maps round a size up.
const LARGEST: u64 = 13;

/// What the check says of a plan with a buffer of `bytes` bytes whose launch passes box `b`, with
/// every size that the launch gives from 1 to [`LARGEST`]. The event reads, or for a written box
/// writes, just the elements of the box, with one coordinate for each of its dimensions.
fn boxed(b: &TensorBoxSpec, bytes: u64) -> Result<(), (&'static str, Option<i64>)> {
    let form = |constant, terms| LinearData {
        constant,
        terms,
        stride_terms: vec![],
    };
    let any = || form(0, vec![(1, VarData::Param(ParamIx(0)))]);
    let digest = [5; 32];
    let last = b
        .size_expressions
        .iter()
        .filter_map(|s| {
            if let SizeExpr::Arg(i) = s {
                Some(*i as usize + 1)
            } else {
                None
            }
        })
        .max();
    let others = last.unwrap_or(0);
    let number = || ArgData::Scalar {
        value: AffineData {
            linear: any(),
            words: vec![],
        },
        width: 4,
    };
    let mut args: Vec<ArgData> = (0..others).map(|_| number()).collect();
    args.push(ptr(0));
    let mut slots = vec![
        ArgumentRequirement {
            kind: ArgumentKind::Number { width: 4 },
            multiple_of: 1
        };
        others
    ];
    slots.push(ArgumentRequirement {
        kind: ArgumentKind::Box,
        multiple_of: 16,
    });
    let mut d = deployment(&digest, args);
    d.plans[0].frame.params = vec![(1, LARGEST as i64)];
    d.plans[0].frame.allocs[0].tiles[0].constant = bytes as i64;
    let most = sizes_of(&b.size_expressions, &vec![Some(LARGEST); others]).expect("numbers");
    // A map whose third dimension is a fixed number is in that many parts, one after the other. The
    // contract of a written one declares them as one run of rows: the launch's rows times the
    // number of parts. A map whose third dimension is the launch's has no parts.
    let parts = b
        .dims
        .get(2)
        .is_some_and(|&p| !matches!(b.size_expressions[p as usize], SizeExpr::Arg(_)));
    let sizes = if b.written && parts { 2 } else { b.dims.len() };
    let steps = std::iter::once(b.element_bytes)
        .chain(b.strides.iter().map(|&s| most[s as usize]))
        .take(sizes);
    let terms = steps
        .enumerate()
        .map(|(i, s)| (s as i64, VarData::Dim(i as u64)))
        .collect();
    let mut bounds: Vec<LinearData> = b
        .dims
        .iter()
        .map(|&p| match b.size_expressions[p as usize] {
            SizeExpr::Arg(_) => any(),
            _ => form(most[p as usize] as i64, vec![]),
        })
        .collect();
    if sizes < bounds.len() {
        let (parts, rows) = (bounds.remove(2), &mut bounds[1]);
        assert!(parts.terms.is_empty(), "the parts are a fixed number");
        rows.constant *= parts.constant;
        rows.terms.iter_mut().for_each(|t| t.0 *= parts.constant);
    }
    let offset = AffineData {
        linear: form(0, terms),
        words: vec![],
    };
    let cells = vec![CellData {
        buffer: BufferIx(0),
        offset,
        width: b.element_bytes,
    }];
    let (rank, write_units) = (bounds.len() as u64, cells.clone());
    let all = ViewData {
        rank,
        bounds,
        guards: vec![],
        cells,
        write_units,
        codec: 0,
        lane: form(0, vec![]),
    };
    let e = &mut d.contracts[0].events[0];
    if b.written {
        e.writes.push(all);
    } else {
        e.reads.push(all);
    }
    let code = CodeRequirements {
        digest,
        name: "a map".into(),
        slots,
        boxes: vec![b.clone()],
        first_unknown_param: None,
        shared_memory_need: None,
        cluster: [1; 3],
        block: [1; 3],
    };
    check_marked_pointers(&d, &[code], &mut 0).map_err(|e| (e.cause, e.bytes))
}

/// **Every packed tensor map of a committed H100 manifest passes in a buffer of just its largest
/// size, and in one a byte shorter it is refused.** Maps whose lines give strides of their own
/// instead of `packed` are counted and not checked here. Which ones those are, and how many maps a
/// kernel has and writes, comes from the manifest's own lines, so a new kernel changes no number
/// here.
#[test]
fn the_maps_of_the_committed_h100_manifests_fill_their_buffers() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/h100/kernels");
    let (mut asked, mut written, mut other) = (0, 0, 0);
    for family in std::fs::read_dir(root)
        .expect("the directory")
        .map(|e| e.expect("an entry").path())
    {
        let files = std::fs::read_dir(family.join("manifests"))
            .into_iter()
            .flatten();
        for file in files.map(|e| e.expect("an entry").path()) {
            let bytes = std::fs::read(&file).expect("a manifest");
            let stem = file.file_stem().expect("a name").to_str().expect("text");
            let text = std::str::from_utf8(&bytes).expect("text");
            let lines: Vec<&str> = text
                .lines()
                .filter(|l| l.starts_with("family tmap "))
                .collect();
            if lines.is_empty() {
                continue;
            }
            let packed = lines
                .iter()
                .filter(|l| l.contains(" strides packed "))
                .count();
            let stored = lines.iter().filter(|l| l.ends_with(" write")).count();
            let table = std::fs::read(family.join("structs").join(format!("{stem}.fields"))).ok();
            let by_value =
                by_value_of(&bytes, table.as_deref()).unwrap_or_else(|e| panic!("{stem}: {e:?}"));
            let boxes = boxes_of(&by_value);
            assert_eq!(
                (boxes.len(), boxes.iter().filter(|b| b.written).count()),
                (lines.len(), stored),
                "{stem}"
            );
            let before = asked;
            for b in boxes {
                let said = |&s: &u32| match b.size_expressions[s as usize] {
                    SizeExpr::Times(p, _) => {
                        p != b.dims[b.strides.iter().position(|x| *x == s).expect("a stride")]
                    }
                    _ => true,
                };
                if b.strides.iter().any(said) {
                    other += 1;
                    continue;
                }
                let args = vec![Some(LARGEST); 64];
                let most = sizes_of(&b.size_expressions, &args).expect("numbers");
                let far = |(d, s): (&u32, u64)| (most[*d as usize] - 1) * s;
                let steps = std::iter::once(b.element_bytes)
                    .chain(b.strides.iter().map(|&s| most[s as usize]));
                let reach = b.element_bytes + b.dims.iter().zip(steps).map(far).sum::<u64>();
                assert_eq!(boxed(&b, reach), Ok(()), "{stem}: {b:?}");
                assert_eq!(
                    boxed(&b, reach - 1),
                    Err((CAUSE_BOX_END, Some(reach as i64))),
                    "{stem}: {b:?}"
                );
                asked += 1;
                written += usize::from(b.written);
            }
            assert_eq!(asked - before, packed, "{stem}: a packed map was not asked");
        }
    }
    println!("{asked} maps asked, {written} of them written; {other} have strides of the launch");
    assert!(asked > written && written > 0 && other > 0);
}

/// **A NULL in the field of a tensor map is refused by the kernel's manifest and the argument**,
/// for every map that lies in a struct of a committed H100 kernel. Control: with a pointer there,
/// that argument is not refused for being none.
#[test]
fn a_null_for_a_structs_tensor_map_is_refused_by_name() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../kernels/h100/kernels");
    let (mut kernels, mut maps) = (0, 0);
    for family in std::fs::read_dir(root)
        .expect("the directory")
        .map(|e| e.expect("an entry").path())
    {
        for file in std::fs::read_dir(family.join("structs"))
            .into_iter()
            .flatten()
            .map(|e| e.expect("an entry").path())
        {
            if file.extension().is_none_or(|e| e != "fields") {
                continue;
            }
            let table = std::fs::read(&file).expect("a table");
            let text = std::str::from_utf8(&table).expect("text");
            let fields = text
                .lines()
                .filter(|l| l.starts_with("field ") && l.split(' ').nth(3) == Some("tmap"))
                .count();
            if fields == 0 {
                continue;
            }
            let stem = file.file_stem().expect("a name").to_str().expect("text");
            let manifest =
                std::fs::read_to_string(family.join(format!("manifests/{stem}.manifest")))
                    .expect("a manifest");
            let code = b"no object\0".to_vec();
            let sha: String = coral_tcb::digest::sha256(&code)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let pin = manifest
                .lines()
                .find(|l| l.starts_with("code-sha256 "))
                .expect("a pin");
            let manifest = manifest
                .replace(pin, &format!("code-sha256 {sha}"))
                .into_bytes();
            let read = kernel_files(
                ObjectKind::Cubin,
                &[(format!("{stem}.manifest"), manifest)],
                &[(format!("{stem}.fields"), table.clone())],
                vec![(format!("{stem}.cubin"), code)],
            );
            let read = read
                .unwrap_or_else(|e| panic!("{}: {:?}", e.manifest, e.why))
                .kernels;
            let digest = kernel_digest(&read[0]).expect("a digest");
            let number = |n: i64, width| ArgData::Scalar {
                value: plain(n),
                width,
            };
            let all: Vec<ArgData> = read[0]
                .slots
                .iter()
                .map(|s| match s.kind {
                    ArgumentKind::Pointer { .. } | ArgumentKind::Unused => ArgData::Null,
                    ArgumentKind::Number { width } => number(256, width),
                    ArgumentKind::Bounded { width, lo, .. } => number(lo, width),
                    ArgumentKind::Box => ptr(0),
                })
                .collect();
            let first = read[0]
                .slots
                .iter()
                .position(|s| s.kind == ArgumentKind::Box)
                .expect("a map's argument");
            let said = |args| {
                asked_of(&read, &[], &deployment(&digest, args), 232_448, TOGETHER)
                    .expect_err("no plan of the kernel")
            };
            let at = format!("{stem}.manifest, parameter {first}: {CAUSE_BOX_POINTER}");
            let mut null = all.clone();
            null[first] = ArgData::Null;
            let why = said(null);
            assert!(why.starts_with(&at), "{why}");
            assert!(!said(all).starts_with(&at), "{stem}: a pointer is one");
            kernels += 1;
            maps += fields;
        }
    }
    println!("{kernels} kernels with {maps} maps in a struct");
    assert!(kernels > 0);
}

/// **A plan that launches a kernel without the early start is taken, though the kernel could start
/// early, and one whose launch asks for the early start is refused**: no opened kernel has the
/// digest of such a launch.
#[test]
fn a_launch_that_asks_for_an_early_start_is_refused_and_a_plain_one_is_not() {
    let k = KernelFile {
        pdl: Some(EarlyStart {
            triggers_after_wait: true,
        }),
        ..kernel(0)
    };
    let ask = |attrs| {
        let code = KernelCode {
            symbol: "k".into(),
            smem: 0,
            cluster: [1; 3],
            attrs,
            tma: vec![],
        };
        let digest = coral_backend_gpu::launch_digest::launch_digest(
            &k.code_sha256,
            &kernel_code_key(&code),
        );
        (
            digest,
            asked_of(
                std::slice::from_ref(&k),
                &[],
                &deployment(&digest, vec![]),
                MOST,
                TOGETHER,
            ),
        )
    };
    let (plain, taken) = ask(vec![]);
    assert_eq!((kernel_digest(&k), taken), (Some(plain), Ok(())));
    let why = ask(vec![EARLY_START]).1.expect_err("an early start");
    assert!(
        why.contains("no file that was opened has the code of a launch"),
        "{why}"
    );
}

/// A kernel without parameters, registered with `smem` bytes of shared memory.
fn kernel(smem: u32) -> KernelFile {
    KernelFile {
        code: vec![],
        code_sha256: [7; 32],
        symbol: b"k".to_vec(),
        smem,
        block: [1; 3],
        abi_sizes: vec![],
        slots: vec![],
        unread: None,
        need: None,
        by_value: vec![],
        cluster: [1; 3],
        pdl: None,
        manifest: "k_wide.manifest".into(),
    }
}

/// A kernel may ask for all the shared memory that a block of the GPU has, and for no byte more.
#[test]
fn a_kernel_with_more_shared_memory_than_a_block_has_is_refused_by_name() {
    let mut none = deployment(&[], vec![]);
    none.plans.clear();
    assert_eq!(
        asked_of(&[kernel(MOST)], &[], &none, MOST, TOGETHER),
        Ok(())
    );
    let why = asked_of(&[kernel(0), kernel(MOST + 1)], &[], &none, MOST, TOGETHER)
        .expect_err("one byte more");
    assert_eq!(why, "k_wide.manifest: it asks for 65537 bytes of shared memory, and a block of this GPU has 65536");
}

/// A launch that needs more shared memory than its kernel is registered with is refused by the
/// manifest's name, the index of the argument that the need grows with, and the bytes; one where
/// that argument may be below 0 is refused too.
#[test]
fn a_launch_with_more_need_than_its_kernel_is_given_is_refused_by_name() {
    let norm = KernelFile {
        slots: vec![ArgumentRequirement {
            kind: ArgumentKind::Number { width: 4 },
            multiple_of: 1,
        }],
        need: Some(SharedMemoryNeed {
            registered_bytes: 8_224,
            fixed_bytes: 32,
            bytes_per_argument_unit: 4,
            argument: Some(0),
        }),
        manifest: "k_norm.manifest".into(),
        ..kernel(8_224)
    };
    let digest = kernel_digest(&norm).expect("a digest");
    let with = |d| {
        let d = deployment(
            &digest,
            vec![ArgData::Scalar {
                value: plain(d),
                width: 4,
            }],
        );
        asked_of(std::slice::from_ref(&norm), &[], &d, MOST, TOGETHER)
    };
    assert_eq!(with(2_048), Ok(()));
    let at = "(plan 0, unit 0, event 0, launch 0)";
    let more = "a launch needs more shared memory than its kernel is given, 8228 bytes";
    assert_eq!(
        with(2_049),
        Err(format!("k_norm.manifest, parameter 0: {more} {at}"))
    );
    let below = "the shared memory that a launch needs grows with an argument that may be below 0";
    assert_eq!(
        with(-1),
        Err(format!("k_norm.manifest, parameter 0: {below} {at}"))
    );
}

/// **A kernel built for clusters of two blocks is taken only with a grid of whole clusters**: 132
/// blocks, and not 131. The refusal names the manifest and the cluster's side. The launch digest
/// covers the cluster, so no kernel here has the digest of a launch of the same code without one.
#[test]
fn a_cluster_kernel_is_taken_with_whole_clusters_alone() {
    let of = |cluster| KernelFile {
        slots: vec![ArgumentRequirement {
            kind: ArgumentKind::Number { width: 4 },
            multiple_of: 1,
        }],
        manifest: "k_pair.manifest".into(),
        cluster,
        ..kernel(0)
    };
    let pair = of([2, 1, 1]);
    let with = |k: &KernelFile, blocks: i64| {
        let digest = kernel_digest(k).expect("a digest");
        let mut d = deployment(
            &digest,
            vec![ArgData::Scalar {
                value: plain(1),
                width: 4,
            }],
        );
        d.contracts[0].events[0].launches[0].grid = vec![plain(blocks), plain(1), plain(1)];
        asked_of(std::slice::from_ref(&pair), &[], &d, MOST, TOGETHER)
    };
    assert_eq!(with(&pair, 132), Ok(()));
    // On a GPU without clusters, such as an MI210, the kernel is refused even without a plan.
    let mut none = deployment(&[], vec![]);
    none.plans.clear();
    let alone = "k_pair.manifest: it is built for a larger cluster of blocks than this GPU runs together, 1";
    assert_eq!(
        asked_of(std::slice::from_ref(&pair), &[], &none, MOST, 1),
        Err(alone.into())
    );
    let why = "a launch's grid is not whole clusters of the blocks that its kernel is built for, 2 (plan 0, unit 0, event 0, launch 0)";
    assert_eq!(with(&pair, 131), Err(format!("k_pair.manifest: {why}")));
    let turned = {
        let mut d = deployment(
            &kernel_digest(&pair).expect("a digest"),
            vec![ArgData::Scalar {
                value: plain(1),
                width: 4,
            }],
        );
        d.contracts[0].events[0].launches[0].grid = vec![plain(1), plain(132), plain(1)];
        asked_of(std::slice::from_ref(&pair), &[], &d, MOST, TOGETHER)
    };
    assert_eq!(
        turned,
        Err(format!("k_pair.manifest: {why}")),
        "as many blocks on the wrong axis"
    );
    let said = with(&of([1; 3]), 132).expect_err("the digest of a launch in no cluster");
    assert!(
        said.starts_with("a launch: no file that was opened has the code of a launch"),
        "{said}"
    );
}
