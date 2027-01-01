//! **What the served roots of the TPU mesh refuse before they open anything**: another device than
//! 0 alone, files that are not the pinned ones, and programs for the other kind of chip.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::data::{DeploymentWire, GraphWire, HistoryWire, PolicyWire};
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::open::{FileGroup, NamedFile, OpenConfig, OpenRefusedWire};
use coral_shared_tpu::{look_first, open_v5e, sha256, LmNotOpened};
use coral_shared_tpu_v6e::open_v6e;

fn hex(d: [u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// The four groups of a mesh with one program for `chips`, in the order of the shared boot.
fn files_for(chips: &str) -> Vec<FileGroup> {
    let group = |name: &str, file: &str, bytes: &[u8]| FileGroup {
        name: name.to_string(),
        files: vec![NamedFile {
            name: file.to_string(),
            bytes: bytes.to_vec(),
        }],
    };
    let (text, program) = (hex(sha256(b"a text")), hex(sha256(b"a program")));
    let line = format!("{text} {program}\n{{\n \"mesh\": \"{chips}-8\",\n}}\n");
    vec![
        group("kernel manifests", "a.manifest", line.as_bytes()),
        group("code objects", "a.mlir", b"a text"),
        group("compiled programs", "programs/a.pjrt", b"a program"),
        group("TPU runtime", "libtpu.so", b"a library"),
    ]
}

/// The same for v5e chips.
fn files() -> Vec<FileGroup> {
    files_for("v5e")
}

/// The pin of the programs of `files`.
fn pin_of(files: &[FileGroup]) -> [u8; 32] {
    let manifest = &files[0].files[0];
    let list = format!("{} {}\n", manifest.name, hex(sha256(&manifest.bytes)));
    sha256(list.as_bytes())
}

/// An empty model and an empty plan on the devices `devices`, with `files`.
fn config(devices: Vec<u32>, files: Vec<FileGroup>) -> OpenConfig {
    let graph = || GraphWire {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        hist: HistoryWire {
            pad: None,
            padded: vec![],
        },
    };
    OpenConfig {
        model: ModelWire {
            graph: graph(),
            ops: vec![],
            decode: vec![],
            weights: vec![],
            leaves: vec![],
        },
        plan: DeploymentWire {
            policy: PolicyWire {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: graph(),
            cert: vec![],
            contracts: vec![],
            plans: vec![],
        },
        declaration_origins: vec![],
        weights: vec![],
        files,
        load_plan: 0,
        input_token_shape: vec![],
        argument_places: vec![],
        devices,
        host_memory_bytes: u64::MAX,
        step_limit_secs: 60,
        checkpoint_check_threads: 2,
    }
}

/// Why a root did not open, and that nothing was open.
fn unopened(refused: LmNotOpened) -> OpenRefusedWire {
    let (why, closed) = refused.into_parts();
    assert_eq!(closed, Ok(()), "nothing was opened here");
    why
}

/// Why the root of v5e chips refuses `c` with the programs of `pin`, before anything is open.
fn why(pin: [u8; 32], c: OpenConfig) -> OpenRefusedWire {
    unopened(open_v5e(pin, c, None).err().expect("a refusal"))
}

/// The same of the root of v6e chips.
fn why_v6e(pin: [u8; 32], c: OpenConfig) -> OpenRefusedWire {
    unopened(open_v6e(pin, c, None).err().expect("a refusal"))
}

/// **The mesh is one device, of ordinal 0.** Refused before a file is looked at: none, another
/// ordinal, and more than one. Control: 0 alone goes on, and the first group that is not there is
/// named.
#[test]
fn the_mesh_is_the_one_device_0() {
    let of = |devices| why([1; 32], config(devices, vec![]));
    assert_eq!(of(vec![]), OpenRefusedWire::NoDevice);
    for other in [vec![1], vec![0, 1]] {
        let got = of(other.clone());
        assert!(
            matches!(got, OpenRefusedWire::Device { .. }),
            "{other:?}: {got:?}"
        );
    }
    let next = of(vec![0]);
    assert!(
        matches!(&next, OpenRefusedWire::Files { group, why, .. } if group == "kernel manifests" && why == "it was not given"),
        "{next:?}"
    );
    assert!(look_first(1).is_ok() && look_first(8).is_err());
}

/// **Programs of another digest than the one that the root was given are refused**, by both
/// digests. Control: with their own they pass, and the next group is refused, whose pin is the
/// card's and no caller's.
#[test]
fn the_pin_given_refuses_other_programs() {
    let own = pin_of(&files());
    let got = why([1; 32], config(vec![0], files()));
    assert!(
        matches!(&got, OpenRefusedWire::Files { group, why, .. } if group == "kernel manifests" && why.contains(&hex([1; 32])) && why.contains(&hex(own))),
        "{got:?}"
    );
    let next = why(own, config(vec![0], files()));
    assert!(
        matches!(&next, OpenRefusedWire::Files { group, why, .. } if group == "TPU runtime" && why.contains(&hex(coral_shared_tpu::runtime()))),
        "{next:?}"
    );
}

/// **The root of one kind of chip takes no programs that were compiled for the other**, though
/// their pin is the one that it was given and every file fits: whichever root the plain code
/// chooses, it opens a mesh with programs of its own kind alone. Control: each takes those of its
/// own, and the next group is refused, whose pin is the card's.
#[test]
fn the_root_of_one_kind_refuses_the_programs_of_the_other() {
    let group = |x: &OpenRefusedWire| match x {
        OpenRefusedWire::Files { group, why, .. } => (group.clone(), why.clone()),
        other => panic!("{other:?}"),
    };
    for (chips, others) in [("v5e", "v6e"), ("v6e", "v5e")] {
        let opened = |made_for: &str| {
            let files = files_for(made_for);
            let (pin, c) = (pin_of(&files), config(vec![0], files));
            group(&if chips == "v5e" {
                why(pin, c)
            } else {
                why_v6e(pin, c)
            })
        };
        let (at, why) = opened(others);
        assert!(
            at == "kernel manifests" && why.contains(chips),
            "{chips}: {at}: {why}"
        );
        assert_eq!(opened(chips).0, "TPU runtime", "{chips}");
    }
}
