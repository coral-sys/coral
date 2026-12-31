//! **What a group of MI210s refuses before a GPU opens**: a list of files that is not RCCL and its
//! tuner, by the name of the wrong file, and a number of GPUs that the tuner was not measured for.
//! No library loads and no variable is set here.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_hip::rccl::LIBRARY_SET;
use coral_device_mi210::pins::{MI210, TABLES, TUNED_WORLDS};
use coral_device_mi210::vendor::Mi210Vendor;
use coral_backend_gpu_init::VendorOpener;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use std::collections::BTreeSet;

/// Why a group of `world` GPUs is refused with files of these names, none of which is a real
/// library.
fn refused(world: u32, names: &[&str]) -> String {
    let files: Vec<PinnedFile> = names
        .iter()
        .map(|n| ((*n).to_string(), b"no library".to_vec(), [0; 32]))
        .collect();
    Mi210Vendor::prepare(world, MI210.bands, &files)
        .err()
        .expect("no such group is prepared")
}

#[test]
fn a_group_needs_rccl_and_its_tuner_and_no_other_file() {
    let [rccl, tuner] = LIBRARY_SET;
    assert_eq!(
        refused(2, &[rccl]),
        "the collective library lacks its file coral_tuner.so"
    );
    assert_eq!(
        refused(2, &[tuner]),
        "the collective library lacks its file librccl.so.1"
    );
    assert_eq!(
        refused(2, &[rccl, tuner, "libother.so"]),
        "the collective library has no use for the file libother.so"
    );
    // Control: with the two files, in either order, the refusal is the tuner's own: its bytes are
    // not the pin.
    for names in [[rccl, tuner], [tuner, rccl]] {
        assert!(
            refused(2, &names).starts_with("library bytes hash to "),
            "{names:?}: {}",
            refused(2, &names)
        );
    }
}

/// The files that this process has mapped, and the names of its variables that RCCL and its tuner
/// read.
fn opened_and_set() -> (BTreeSet<String>, Vec<String>) {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("this process's maps");
    let files = maps
        .lines()
        .filter_map(|l| l.split_whitespace().nth(5))
        .filter(|f| f.starts_with('/'))
        .map(String::from)
        .collect();
    let ours = ["NCCL_", "RCCL_", "CORAL_COLL_"];
    let set = std::env::vars()
        .map(|(name, _)| name)
        .filter(|n| ours.iter().any(|o| n.starts_with(o)))
        .collect();
    (files, set)
}

/// **A list with one file too many opens nothing.** Its tuner's bytes are wrong as well, yet the
/// refusal names the extra file: all names are checked before any bytes, so before the one place
/// that loads the tuner, which checks the tuner's bytes first (the control's refusal).
#[test]
fn a_list_with_a_stranger_is_refused_before_a_library_opens() {
    let [rccl, tuner] = LIBRARY_SET;
    let before = opened_and_set();
    for names in [["libother.so", rccl, tuner], [rccl, tuner, "libother.so"]] {
        assert_eq!(
            refused(2, &names),
            "the collective library has no use for the file libother.so"
        );
    }
    assert!(
        refused(2, &LIBRARY_SET).starts_with("library bytes hash to "),
        "control: without it the tuner's bytes are looked at"
    );
    assert_eq!(
        opened_and_set(),
        before,
        "a library was opened or a variable set"
    );
}

/// **The band table is the one that the pins name.** Pins that name none are refused. So are pins
/// with a table that is not among the reviewed ones: the refusal gives the table, before the
/// tuner's bytes are checked.
#[test]
fn a_group_opens_under_the_table_of_its_pins() {
    let files: Vec<PinnedFile> = LIBRARY_SET
        .iter()
        .map(|n| ((*n).to_string(), b"no library".to_vec(), [0; 32]))
        .collect();
    let refused = |bands| {
        Mi210Vendor::prepare(2, bands, &files)
            .err()
            .expect("no such group is prepared")
    };
    assert_eq!(refused(None), "the pins name no band table for RCCL");
    let planted = "world=2;ar:0:max:tree:ll;ag:0:max:ring:simple;bc:0:max:ring:ll";
    assert_eq!(
        refused(Some(planted)),
        format!("NoTable {{ bands: {planted:?} }}")
    );
    assert!(
        refused(MI210.bands).starts_with("library bytes hash to "),
        "{:?}: {}",
        MI210.bands,
        refused(MI210.bands)
    );
}

/// The tuner was measured for two GPUs. The refusal of another number names it, before the tuner's
/// bytes are checked.
#[test]
fn a_group_of_a_size_that_was_not_measured_is_refused() {
    assert_eq!(TUNED_WORLDS, [2]);
    for world in (0..9).filter(|w| *w != 2) {
        assert_eq!(
            refused(world, &LIBRARY_SET),
            format!("NoTuning {{ world: {world} }}")
        );
    }
    for world in 0..9 {
        assert_eq!(
            TABLES
                .iter()
                .any(|table| coral_backend_hip::rccl::settings(world, table).is_some()),
            TUNED_WORLDS.contains(&world),
            "{world} GPUs: a list to run under, or none"
        );
    }
}

/// No list of kernel drivers is kept for this card, so a start that would allow one beside the list
/// is refused, before a GPU opens.
#[test]
fn an_untested_driver_is_never_allowed() {
    let r = Mi210Vendor::gpu_with_untested_driver(0, &[]);
    let r = r.err().expect("refused");
    assert!(r
        .why
        .starts_with("no list of driver builds is kept for this device"));
    assert!(r.held.is_none());
}
