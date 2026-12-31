//! What startup refuses before any GPU opens, tested on bytes alone. A config without a GPU is
//! refused. With one, the same config passes that check and is refused for the files that it lacks.
//! The cases for every GPU ordinal are in the H100's own tests
//! (`../../shared/h100/tests/refusals.rs`).
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_qwen36_h100_fp8_session::open;
use coral_device_h100::pins;
use coral_plan_schema::data::{DeploymentWire, GraphWire, HistoryWire, PolicyWire};
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::open::{FileGroup, NamedFile, OpenConfig, OpenRefusedWire};

fn graph() -> GraphWire {
    let hist = HistoryWire {
        pad: None,
        padded: vec![],
    };
    GraphWire {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        hist,
    }
}

/// A config for these GPUs, with an empty model and plan, and no file.
fn config(devices: Vec<u32>) -> OpenConfig {
    let policy = PolicyWire {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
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
            policy,
            devices: vec![],
            reference_graph: graph(),
            cert: vec![],
            contracts: vec![],
            plans: vec![],
        },
        declaration_origins: vec![],
        weights: vec![],
        files: vec![],
        load_plan: 0,
        input_token_shape: vec![],
        argument_places: vec![],
        devices,
        host_memory_bytes: u64::MAX,
        checkpoint_check_threads: 2,
        step_limit_secs: 60,
    }
}

fn why(c: OpenConfig) -> Option<OpenRefusedWire> {
    let (why, closed) = open(c).err()?.into_parts();
    assert_eq!(closed, Ok(()), "no GPU is asked for here");
    Some(why)
}

#[test]
fn a_config_without_a_gpu_or_without_files_is_refused() {
    assert_eq!(why(config(vec![])), Some(OpenRefusedWire::NoDevice));
    let next = why(config(vec![0]));
    let files =
        matches!(&next, Some(OpenRefusedWire::Files { group, .. }) if group == "kernel manifests");
    assert!(files, "{next:?}");
}

/// **The manifests that `coral-shared-h100` opens with are refused here**, and so is an empty
/// group: this root has its own pins. With its own manifests the config passes that check and is
/// refused for the next group, which it lacks. More on the lists of the two servers:
/// `each_server_opens_its_own_lists_alone` in `tests/plans/tests/h100_pins.rs`.
#[test]
fn the_manifests_of_a_dense_model_are_refused() {
    let tree = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../std/kernels/h100/");
    let file = |line: &str| {
        let [entry, path, _] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("{line}")
        };
        NamedFile {
            name: format!("{entry}.manifest"),
            bytes: std::fs::read(format!("{tree}{path}")).expect("a manifest"),
        }
    };
    let listed = |list: &str| -> Vec<_> {
        list.lines()
            .filter(|l| !l.starts_with('#'))
            .map(file)
            .collect()
    };
    let said = |files: Vec<NamedFile>| {
        let mut c = config(vec![0]);
        c.files = vec![FileGroup {
            name: "kernel manifests".into(),
            files,
        }];
        why(c)
    };
    let refused = |group: &str, why: &str| {
        Some(OpenRefusedWire::Files {
            group: group.into(),
            why: why.into(),
        })
    };
    let (dense, own) = (
        listed(pins::KERNELS),
        listed(coral_qwen36_h100_fp8_session::kernels()),
    );
    assert!(!dense.is_empty() && !own.is_empty());
    for files in [dense, vec![]] {
        assert_eq!(
            said(files),
            refused("kernel manifests", "it is not the pinned one")
        );
    }
    assert_eq!(said(own), refused("pick manifests", "it was not given"));
}
