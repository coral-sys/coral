//! What startup refuses before any GPU opens, tested on bytes alone. Beside each refusal stands a
//! right input, which passes that check and is refused by a later one.
use coral_shared_h100::open;
use coral_plan_schema::data::{DeploymentWire, GraphWire, HistoryWire, PolicyWire};
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire};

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

/// Whether the device check passed: the refusal is of the first group of files, which the config
/// does not have.
fn past_the_devices(got: &Option<OpenRefusedWire>) -> bool {
    matches!(got, Some(OpenRefusedWire::Files { group, .. }) if group == "kernel manifests")
}

/// Refused before any file is looked at: no GPU, a GPU named twice, and an ordinal that the
/// vendor's call cannot take. Two GPUs pass, in either order, and so does the largest ordinal that
/// the call takes. How many GPUs a target serves on is for the application to say (such as
/// `engines/llama31/h100`).
#[test]
fn the_gpus_are_ordinals_and_each_is_named_once() {
    assert_eq!(why(config(vec![])), Some(OpenRefusedWire::NoDevice));
    let twice = why(config(vec![1, 0, 1]));
    assert!(
        matches!(&twice, Some(OpenRefusedWire::Device { why }) if why == "GPU 1 is named twice"),
        "{twice:?}"
    );
    let large = why(config(vec![1 << 31]));
    assert!(
        matches!(&large, Some(OpenRefusedWire::Device { why }) if why.contains("2147483648")),
        "{large:?}"
    );
    for right in [vec![0], vec![(1 << 31) - 1], vec![0, 1], vec![1, 0]] {
        let next = why(config(right.clone()));
        assert!(past_the_devices(&next), "{right:?}: {next:?}");
    }
}
