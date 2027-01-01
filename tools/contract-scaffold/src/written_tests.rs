//! Each contract of a source is found, with its own rows, and one that no plan picks is told from a
//! served one.

use super::*;

/// A contract is unserved when no plan picks a row of it, built or not; one served row makes it a
/// served one.
#[test]
fn a_contract_that_no_plan_picks_is_told_apart() {
    let source = "// #[kernel_contract({ binary: OLD, on: UNSERVED })] in a comment is none.\n\
        #[kernel_contract({ binary: EMBED, on: UNSERVED }, { binary: EMBED_B, on: UNSERVED })]\npub fn embed() {}\n\
        #[kernel_contract({ binary: KV_A, on: UNSERVED }, { binary: KV_B, on: [ONE_GPU] })]\npub fn kv_write() {}\n";
    let all = written_in("rows/two.rs", source).unwrap();
    assert_eq!(
        all.iter().map(|c| c.is_unserved()).collect::<Vec<_>>(),
        [true, false]
    );
}

/// The attribute may be written with its path: such a contract is found too, with its own rows.
#[test]
fn an_attribute_with_its_path_is_a_contract() {
    let source = "#[coral_kernel_contract_forms::kernel_contract({ binary: EMBED, on: UNSERVED })]\npub fn embed() {}\n\
        #[inline]\n#[kernel_contract({ binary: KV_A, on: [ONE_GPU] })]\npub fn kv_write() {}\n";
    let all = written_in("rows/two.rs", source).unwrap();
    assert_eq!(
        all.iter().map(|c| c.is_unserved()).collect::<Vec<_>>(),
        [true, false]
    );
    assert!(
        all[0].rows.contains("EMBED")
            && all[1].rows.contains("KV_A")
            && !all[0].rows.contains("KV_A")
    );
}

/// The mesh's contracts stand in no folder of a group, and are found: as many as its crate lists.
#[test]
fn contracts_beside_the_groups_are_found() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/kernels/tpu/src/contracts");
    let all = contracts(&dir).unwrap();
    assert!(all.iter().any(|c| c.name == "ranks.rs::all_embeds"));
    let list = std::fs::read_to_string(dir.join("mod.rs")).unwrap();
    assert_eq!(all.len(), list.matches("::LAUNCHES").count());
}

/// The contracts of this checkout are found, the served norm among them, and a plan picks it.
#[test]
fn the_served_norm_is_found() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/kernels/mi210/src/contracts");
    let all = contracts(&dir).unwrap();
    let norm = all
        .iter()
        .find(|c| c.name == "rows/norm.rs::norm")
        .expect("the served norm");
    assert!(!norm.is_unserved() && norm.rows.contains("IND_86034D73"));
}
