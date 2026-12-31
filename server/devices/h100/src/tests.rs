//! What the card gives to startup, tested on a host without a GPU.
use super::*;
use coral_shared_h100::open;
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

/// Why startup refuses the file groups `files` for GPU 0, with an empty model and plan.
fn startup(files: Vec<FileGroup>) -> Option<OpenRefusedWire> {
    let policy = PolicyWire {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let config = OpenConfig {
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
        files,
        load_plan: 0,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: vec![0],
        host_memory_bytes: u64::MAX,
        checkpoint_check_threads: 2,
        step_limit_secs: 60,
    };
    let (why, closed) = open(config).err()?.into_parts();
    assert_eq!(closed, Ok(()), "no GPU is asked for here");
    Some(why)
}

/// The files of `from`, read from the source tree as a start reads them. The files of an installed
/// library are not in the tree: for those, one made-up file.
fn in_the_tree(from: &Files) -> std::io::Result<Vec<NamedFile>> {
    let Files::CommittedList(list) = from else {
        return Ok(vec![NamedFile {
            name: "made-up".into(),
            bytes: vec![1],
        }]);
    };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../std/kernels/h100");
    let paths = list
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split(' ').nth(1));
    paths
        .map(|p| {
            Ok(NamedFile {
                name: p.rsplit('/').next().unwrap_or(p).into(),
                bytes: std::fs::read(root.join(p))?,
            })
        })
        .collect()
}

/// **The card gives startup every group of files that the H100 pins and the tree has**, each
/// matching its pin. Startup accepts them all and stops at the CUDA runtime, for which this test
/// has a made-up file. If startup came to pin a group that is missing here, it would stop earlier
/// and name that group. Control: that is what happens when any one of these groups is left out.
#[test]
fn every_group_that_startup_asks_for_is_given() -> std::io::Result<()> {
    let mut all = vec![FileGroup {
        name: "kernel manifests".into(),
        files: in_the_tree(&CARD.kernels.manifests)?,
    }];
    for g in CARD.groups {
        all.push(FileGroup {
            name: g.name.into(),
            files: in_the_tree(&g.files)?,
        });
    }
    let stops_at = |files: Vec<FileGroup>| match startup(files) {
        Some(OpenRefusedWire::Files { group, why }) => (group, why),
        other => (format!("{other:?}"), String::new()),
    };
    let (group, why) = stops_at(all.clone());
    assert!(
        group == "CUDA runtime" && !why.contains("not given"),
        "{group}: {why}"
    );
    let in_tree = CARD
        .groups
        .iter()
        .filter(|g| matches!(g.files, Files::CommittedList(_)));
    let names: Vec<&str> = in_tree.map(|g| g.name).collect();
    assert_eq!(names, ["pick manifests", "struct tables"]);
    for name in names {
        let without = all.iter().filter(|g| g.name != name).cloned().collect();
        let (group, why) = stops_at(without);
        assert!(
            group == name && why.contains("not given"),
            "without {name}: {group}: {why}"
        );
    }
    Ok(())
}
