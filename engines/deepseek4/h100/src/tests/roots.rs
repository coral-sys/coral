//! **What V4's root refuses before any GPU opens**, tested on bytes alone: it takes the files that
//! each application over it gives, and no others. The cases for every GPU ordinal are in the H100's
//! own tests (`engines/shared/h100/tests/refusals.rs`).
use super::*;
use coral_plan_schema::data::{DeploymentWire, GraphWire, HistoryWire, PolicyWire};
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::open::{FileGroup, NamedFile, OpenConfig, OpenRefusedWire};

/// The applications over this root.
const EACH: [&Application; 2] = [&H100_DEEPSEEK4, &H100_DEEPSEEK4_DRAFTS];

/// Why the root refuses a config; `None` where it opens.
fn why(c: OpenConfig) -> Option<OpenRefusedWire> {
    let (why, closed) = coral_deepseek4_h100_session::open(c).err()?.into_parts();
    assert_eq!(closed, Ok(()), "no GPU is asked for here");
    Some(why)
}

/// An empty model and plan for these GPUs, with these files.
fn config(devices: &[u32], files: &[FileGroup]) -> OpenConfig {
    let hist = HistoryWire {
        pad: None,
        padded: vec![],
    };
    let none = GraphWire {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        hist,
    };
    let policy = PolicyWire {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let plan = DeploymentWire {
        policy,
        devices: vec![],
        reference_graph: none.clone(),
        cert: vec![],
        contracts: vec![],
        plans: vec![],
    };
    OpenConfig {
        model: ModelWire {
            graph: none,
            ops: vec![],
            decode: vec![],
            weights: vec![],
            leaves: vec![],
        },
        plan,
        declaration_origins: vec![],
        weights: vec![],
        files: files.to_vec(),
        load_plan: 0,
        input_token_shape: vec![],
        argument_places: vec![],
        devices: devices.to_vec(),
        host_memory_bytes: u64::MAX,
        checkpoint_check_threads: 2,
        step_limit_secs: 60,
    }
}

/// The files that `from` names, read from the tree as a start reads them. For a list of the
/// vendor's library, which is not in the tree, one made-up file.
fn read(from: &Files) -> std::io::Result<Vec<NamedFile>> {
    let Files::CommittedList(list) = from else {
        return Ok(vec![NamedFile {
            name: "made-up".into(),
            bytes: vec![1],
        }]);
    };
    let tree = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../std/kernels/h100");
    let paths = list
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split(' ').nth(1));
    let file = |p: &str| {
        let name = p.rsplit('/').next().unwrap_or(p).into();
        Ok(NamedFile {
            name,
            bytes: std::fs::read(tree.join(p))?,
        })
    };
    paths.map(file).collect()
}

/// **The root accepts, at its pins, every group of files that an application over it gives and the
/// tree has.** It stops at the first vendor group, which is made up here. Refused by the group's
/// name: a group that is not given, an empty list in place of its own kernels, and the kernels of
/// the card's other models.
#[test]
fn the_root_takes_the_files_of_its_applications_alone() -> std::io::Result<()> {
    const KERNELS: &str = "kernel manifests";
    let refused = |group: &str, why: &str| {
        Some(OpenRefusedWire::Files {
            group: group.into(),
            why: why.into(),
        })
    };
    let others = read(&CARD.kernels.manifests)?;
    assert!(!others.is_empty());
    for app in EACH {
        let mut own = vec![FileGroup {
            name: KERNELS.into(),
            files: read(&app.card.kernels.manifests)?,
        }];
        for g in app.card.groups {
            own.push(FileGroup {
                name: g.name.into(),
                files: read(&g.files)?,
            });
        }
        let stopped = why(config(&[0], &own));
        let at = matches!(&stopped, Some(OpenRefusedWire::Files { group, why }) if group == "CUDA runtime" && why != "it was not given");
        assert!(at, "{}: {stopped:?}", app.name);
        for name in [KERNELS, "pick manifests", "struct tables"] {
            let without: Vec<_> = own.iter().filter(|g| g.name != name).cloned().collect();
            assert_eq!(without.len() + 1, own.len(), "{}: {name}", app.name);
            assert_eq!(
                why(config(&[0], &without)),
                refused(name, "it was not given"),
                "{}",
                app.name
            );
        }
        for files in [others.clone(), vec![]] {
            own[0].files = files;
            assert_eq!(
                why(config(&[0], &own)),
                refused(KERNELS, "it is not the pinned one"),
                "{}",
                app.name
            );
        }
    }
    Ok(())
}

#[test]
fn it_does_not_open_without_a_gpu() {
    assert_eq!(why(config(&[], &[])), Some(OpenRefusedWire::NoDevice));
}
