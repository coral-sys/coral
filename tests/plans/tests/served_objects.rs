//! **The code objects that the MI210's served plans launch**, for every target of that card and
//! every number of its GPUs: `SERVED <code-sha256> <object> <target>`, a line each on the test's
//! output. A build that is staged for a card takes its list from here
//! (`tools/hardware/main-on-card/on-pool.sh`, `tools/hardware/lease-kit/README.md`), so a target
//! that is served is in the list without anybody naming it there. The server asks for the same
//! objects when it opens, by the same function; one that is missing on the card is a start that is
//! refused. The H100's served plans have the same lines under the word `SERVED_H100`, so that a
//! list for one card never takes the other's.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::open::NamedFile;
use coral_server_startup::files::named_files;
use coral_server_startup::{Application, Files};
use coral_llama31_mi210::MI210;
use std::path::Path;

#[path = "../support/served_plans.rs"]
#[allow(dead_code, reason = "the deployment as the checked crates read it")]
mod served_plans;
use served_plans::served;

/// The lines of one target's plan. Refused by the target's name: a plan that launches no object of
/// the table, a manifest that does not say one digest.
fn lines_of(
    target: &Application,
    name: &str,
    plan: &DeploymentWire,
    table: &[NamedFile],
) -> Result<Vec<String>, String> {
    let kernels = &target.card.kernels;
    let objects = kernels.objects_of(plan, table);
    if objects.is_empty() {
        return Err(format!(
            "{name}: its plans launch no object of the kernel table"
        ));
    }
    let line = |object: &String| {
        let entry = object.strip_suffix(kernels.object_suffix).unwrap_or(object);
        let manifest = table
            .iter()
            .find(|m| m.name.strip_suffix(".manifest") == Some(entry));
        let text = manifest
            .and_then(|m| std::str::from_utf8(&m.bytes).ok())
            .unwrap_or_default();
        let said: Vec<&str> = text
            .lines()
            .filter_map(|l| l.strip_prefix("code-sha256 "))
            .collect();
        match said[..] {
            [digest] => Ok(format!("SERVED {digest} {object} {name}")),
            _ => Err(format!(
                "{name}: the manifest of {object} says {} code digests, not one",
                said.len()
            )),
        }
    };
    objects.iter().map(line).collect()
}

/// The manifests that `list` names, a path under `std/kernels/h100` as the second word of a line:
/// what an H100's application opens.
fn listed_manifests(list: &str) -> Vec<NamedFile> {
    let kernels = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../std/kernels/h100"
    ));
    list.lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let path = l.split(' ').nth(1).expect("a path");
            NamedFile {
                name: path.rsplit('/').next().unwrap_or(path).to_string(),
                bytes: std::fs::read(kernels.join(path)).expect("a manifest"),
            }
        })
        .collect()
}

/// The same for the H100, whose applications each bring a list of manifests.
#[test]
fn each_served_h100_target_names_its_objects() {
    let of_card = |t: &Application| matches!(t.card.kernels.manifests, Files::CommittedList(_));
    let all = served(of_card).expect("the plans");
    assert!(!all.is_empty(), "no target on an H100");
    println!();
    for s in &all {
        let Files::CommittedList(list) = s.target.card.kernels.manifests else {
            panic!("{}: its manifests are no list", s.name());
        };
        let table = listed_manifests(list);
        for line in lines_of(s.target, &s.name(), &s.built.deployment, &table).expect("its objects")
        {
            println!("{}", line.replacen("SERVED", "SERVED_H100", 1));
        }
    }
}

/// Every served target of the card has its lines. Controls: a target whose plans launch nothing,
/// and a manifest without its digest, are refused by name.
#[test]
fn each_served_target_names_its_objects() {
    let folder = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../std/kernels/mi210/kernels/gfx90a/manifests"
    ));
    let mut table = named_files(folder, ".manifest").expect("the table");
    let of_card =
        |t: &Application| t.card.kernels.object_suffix == MI210.card.kernels.object_suffix;
    let all = served(of_card).expect("the plans");
    let listed: Vec<&str> = coral_cli::SERVED
        .iter()
        .map(|t| t.name())
        .filter(|n| n.starts_with(MI210.name))
        .collect();
    assert!(
        !listed.is_empty()
            && listed
                .iter()
                .all(|n| all.iter().any(|s| s.target.name == *n)),
        "a target without plans"
    );
    println!();
    for s in &all {
        for line in lines_of(s.target, &s.name(), &s.built.deployment, &table).expect("its objects")
        {
            println!("{line}");
        }
    }

    let last = all.last().expect("a target");
    let mut empty = last.built.deployment.clone();
    empty
        .contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .for_each(|e| e.launches.clear());
    let why = lines_of(last.target, &last.name(), &empty, &table).expect_err("no launch");
    assert_eq!(
        why,
        format!(
            "{}: its plans launch no object of the kernel table",
            last.name()
        )
    );
    let object = last
        .target
        .card
        .kernels
        .objects_of(&last.built.deployment, &table)
        .pop_last()
        .expect("an object");
    let entry = object
        .strip_suffix(last.target.card.kernels.object_suffix)
        .expect("its name");
    table
        .iter_mut()
        .filter(|m| m.name == format!("{entry}.manifest"))
        .for_each(|m| m.bytes.clear());
    let why =
        lines_of(last.target, &last.name(), &last.built.deployment, &table).expect_err("no digest");
    assert_eq!(
        why,
        format!(
            "{}: the manifest of {object} says 0 code digests, not one",
            last.name()
        )
    );
}
