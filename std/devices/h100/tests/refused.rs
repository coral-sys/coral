//! **What the H100's device initialization refuses, by name, with no GPU**: the checks of the
//! shared device initialization with the H100's vendor, over two committed manifests and stand-ins
//! for the libraries. The pins are the test's own; the real ones are in `src/pins.rs`.
use coral_device_h100::H100Target;
use coral_backend_gpu_init::Pins;
use coral_graph_ir::data::{GraphData, PaddingSpecData};
use coral_plan_ir::data::{DeploymentData, PolicyData};
use coral_runtime_plugin::plugin::target::{NamedGroup, ServedTarget, TargetRefused};
use coral_tcb::digest::sha256;

const KERNEL: &[u8] = include_bytes!(
    "../../../kernels/h100/kernels/sm90-fi-norm/manifests/fi_rmsnorm_bf16_v8.manifest"
);
const PICK: &[u8] = include_bytes!(
    "../../../kernels/h100/kernels/cublaslt/manifests/lt_dsv2_down_m1_5cd9d979.manifest"
);

/// The pin of a group with the one file `name`.
fn pin(name: &str, bytes: &[u8]) -> [u8; 32] {
    let sha: String = sha256(bytes).iter().map(|b| format!("{b:02x}")).collect();
    sha256(format!("{name} {sha}\n").as_bytes())
}

/// The five groups of one H100, and their pins.
fn right() -> (Vec<NamedGroup>, Pins) {
    let one = |group: &str, name: &str, bytes: &[u8]| {
        (group.to_string(), vec![(name.to_string(), bytes.to_vec())])
    };
    let given = vec![
        one("kernel manifests", "fi_rmsnorm_bf16_v8.manifest", KERNEL),
        one("pick manifests", "lt_dsv2_down_m1_5cd9d979.manifest", PICK),
        one("CUDA runtime", "libcudart.so.13", b"a runtime"),
        one("cuBLASLt", "libcublasLt.so.13", b"a library"),
        ("code objects".to_string(), vec![]),
    ];
    let of = |i: usize| pin(&given[i].1[0].0, &given[i].1[0].1);
    let pins = Pins {
        kernel_manifests: of(0),
        pick_manifests: of(1),
        runtime: of(2),
        matrix_library: of(3),
        matrix_operand: 1,
        matrix_workspace: 1,
        collective_library: None,
        bands: None,
        struct_tables: None,
    };
    (given, pins)
}

/// Why the files are refused after `edit`: the group and the reason. A refusal of the device has an
/// empty group.
fn refused(at: &[u32], edit: impl FnOnce(&mut Vec<NamedGroup>)) -> Option<(String, String)> {
    refused_with(at, |given, _| edit(given))
}

/// The same with the pins edited too.
fn refused_with(
    at: &[u32],
    edit: impl FnOnce(&mut Vec<NamedGroup>, &mut Pins),
) -> Option<(String, String)> {
    let (mut given, mut pins) = right();
    edit(&mut given, &mut pins);
    match H100Target::pinned(pins).check(given, at) {
        Ok(_) => None,
        Err(TargetRefused::Files { group, why, .. }) => Some((group, why)),
        Err(TargetRefused::Device { why, .. }) => Some((String::new(), why)),
    }
}

#[test]
fn the_right_files_pass_for_one_gpu_and_are_told_with_their_pins() {
    let (given, pins) = right();
    let want = [
        pins.kernel_manifests,
        pins.pick_manifests,
        pins.runtime,
        pins.matrix_library,
    ];
    let (_, told) = H100Target::pinned(pins)
        .check(given, &[0])
        .unwrap_or_else(|e| panic!("{e:?}"));
    let names: Vec<&str> = told.iter().map(|d| d.0.as_str()).collect();
    assert_eq!(
        names,
        [
            "kernel manifests",
            "pick manifests",
            "CUDA runtime",
            "cuBLASLt"
        ]
    );
    assert_eq!(told.iter().map(|d| d.1).collect::<Vec<_>>(), want);
}

#[test]
fn a_wrong_group_is_refused_by_its_name() {
    let off = "it is not the pinned one";
    for (i, name) in [
        "kernel manifests",
        "pick manifests",
        "CUDA runtime",
        "cuBLASLt",
    ]
    .into_iter()
    .enumerate()
    {
        let want = |why: &str| Some((name.to_string(), why.to_string()));
        assert_eq!(refused(&[0], |g| g[i].1[0].1.push(b' ')), want(off));
        assert_eq!(
            refused(&[0], |g| g[i].1.clear()),
            want(off),
            "no device initialization takes an empty group"
        );
        assert_eq!(
            refused(&[0], |g| drop(g.remove(i))),
            want("it was not given")
        );
        assert_eq!(
            refused(&[0], |g| g.push(g[i].clone())),
            want("it was given twice")
        );
    }
    for name in ["ROCm closure", "hipBLASLt"] {
        let why = refused(&[0], |g| g.push((name.to_string(), vec![])));
        assert_eq!(
            why,
            Some((name.to_string(), "the H100 opens no such group".to_string()))
        );
    }
}

/// A code object is recognized by its ending: a `.cubin` is checked against its manifest's pin, and
/// a `.hsaco`, which is another vendor's, is ignored.
#[test]
fn a_code_object_is_a_cubin() {
    let object = |ending: &str| {
        let file = (format!("fi_rmsnorm_bf16_v8.{ending}"), b"no code".to_vec());
        refused(&[0], |g| g[4].1.push(file))
    };
    let (group, why) = object("cubin").expect("bytes off the pin");
    assert_eq!(group, "kernel manifests");
    assert!(
        why.ends_with("the object it names has other bytes than its code-sha256"),
        "{why}"
    );
    assert_eq!(object("hsaco"), None);
}

/// When the pins name the tables of struct fields, they are a group like the others. When the pins
/// do not, a group of that name is refused.
#[test]
fn the_struct_tables_are_held_to_their_pin() {
    let name = "struct tables";
    let table = |bytes: &[u8]| {
        (
            name.to_string(),
            vec![("k_one.fields".to_string(), bytes.to_vec())],
        )
    };
    let pinned = Some(pin("k_one.fields", b"a table"));
    let why = |words: &str| Some((name.to_string(), words.to_string()));
    let unpinned = refused(&[0], |g| g.push(table(b"a table")));
    assert_eq!(
        unpinned,
        why("no table of a struct's fields is pinned for the H100")
    );
    assert_eq!(
        refused_with(&[0], |_, p| p.struct_tables = pinned),
        why("it was not given")
    );
    let with = |tables: &[&[u8]]| {
        refused_with(&[0], |g, p| {
            g.extend(tables.iter().map(|t| table(t)));
            p.struct_tables = pinned;
        })
    };
    assert_eq!(with(&[b"another table"]), why("it is not the pinned one"));
    assert_eq!(with(&[b"a table", b"a table"]), why("it was given twice"));
    // The pinned table passes that check and reaches the reader of the kernels, which refuses a
    // table that no kernel asks for.
    let idle = "k_one.fields: no kernel asks for this table of a struct".to_string();
    assert_eq!(
        with(&[b"a table"]),
        Some(("kernel manifests".to_string(), idle))
    );
}

#[test]
fn several_gpus_are_refused_without_a_pinned_collective_library() {
    let why = "no collective library is pinned for the H100, so it opens one GPU".to_string();
    assert_eq!(refused(&[0, 1], |_| ()), Some((String::new(), why.clone())));
    // Giving one does not help, since no pin names it.
    assert_eq!(
        refused(&[0, 1], |g| g.push(("collective library".into(), vec![]))),
        Some((String::new(), why))
    );
    let idle = Some((
        "collective library".to_string(),
        "one GPU runs no collective".to_string(),
    ));
    assert_eq!(
        refused(&[0], |g| g.push(("collective library".into(), vec![]))),
        idle
    );
}

/// The checked files reach the vendor's own open, which refuses a runtime that is not one or,
/// before that, a machine without a listed driver build.
#[test]
fn a_runtime_that_is_none_opens_no_gpu() {
    let (given, pins) = right();
    let target = H100Target::pinned(pins);
    let (files, _) = target
        .check(given, &[0])
        .unwrap_or_else(|e| panic!("{e:?}"));
    let hist = PaddingSpecData {
        pad: None,
        padded: vec![],
    };
    let plan = DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![],
        reference_graph: GraphData {
            nodes: vec![],
            kinds: vec![],
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: hist,
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    };
    let why = match target.openers(files, &plan, &[0], 60) {
        Err(TargetRefused::Device { why, .. }) => why,
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("a GPU is ready to open"),
    };
    assert!(why.starts_with("GPU 0 did not open: "), "{why}");
}
