//! **What a group of H100s refuses before a GPU opens**: a list of files that is not NCCL and its
//! tuner, by the name of the wrong file, a number of GPUs that the tuner was not measured for, and
//! pins with the band table of another number or with none. No library loads and no variable is set
//! here.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_cuda::nccl::LIBRARY_SET;
use coral_device_h100::pins::{BANDS, BANDS_FOUR, TABLES, TUNED_WORLDS};
use coral_device_h100::H100Vendor;
use coral_backend_gpu_init::VendorOpener;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use std::collections::BTreeSet;

/// Why a group of `world` GPUs is refused with files of these names, none of which is a real
/// library, under the band table for so many (that of two for a number that has none).
fn refused(world: u32, names: &[&str]) -> String {
    refused_under(
        Some(if world == 4 { BANDS_FOUR } else { BANDS }),
        world,
        names,
    )
}

/// The same under the band table `bands` of the pins.
fn refused_under(bands: Option<&'static str>, world: u32, names: &[&str]) -> String {
    let files: Vec<PinnedFile> = names
        .iter()
        .map(|n| ((*n).to_string(), b"no library".to_vec(), [0; 32]))
        .collect();
    H100Vendor::prepare(world, bands, &files)
        .err()
        .expect("no such group is prepared")
}

#[test]
fn a_group_needs_nccl_and_its_tuner_and_no_other_file() {
    let [nccl, tuner] = LIBRARY_SET;
    assert_eq!(
        refused(2, &[nccl]),
        "the collective library lacks its file coral_tuner.so"
    );
    assert_eq!(
        refused(2, &[tuner]),
        "the collective library lacks its file libnccl.so.2"
    );
    assert_eq!(
        refused(2, &[nccl, tuner, "libother.so"]),
        "the collective library has no use for the file libother.so"
    );
    // Control: with the two files, in either order, the refusal is the tuner's own: its bytes are
    // not the pin.
    for names in [[nccl, tuner], [tuner, nccl]] {
        assert!(
            refused(2, &names).starts_with("library bytes hash to "),
            "{names:?}: {}",
            refused(2, &names)
        );
    }
}

/// The files that this process has mapped, and the names of its variables that NCCL and its tuner
/// read.
fn opened_and_set() -> (BTreeSet<String>, Vec<String>) {
    let maps = std::fs::read_to_string("/proc/self/maps").expect("this process's maps");
    let files = maps
        .lines()
        .filter_map(|l| l.split_whitespace().nth(5))
        .filter(|f| f.starts_with('/'))
        .map(String::from)
        .collect();
    let ours = ["NCCL_", "CORAL_COLL_"];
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
    let [nccl, tuner] = LIBRARY_SET;
    let before = opened_and_set();
    for names in [["libother.so", nccl, tuner], [nccl, tuner, "libother.so"]] {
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

/// The tuner was measured for two GPUs and for four. The refusal of another number names it, before
/// the tuner's bytes are checked.
#[test]
fn a_group_of_a_size_that_was_not_measured_is_refused() {
    assert_eq!(TUNED_WORLDS, [2, 4]);
    for world in (0..9).filter(|w| !TUNED_WORLDS.contains(w)) {
        assert_eq!(
            refused(world, &LIBRARY_SET),
            format!("NoTuning {{ world: {world} }}")
        );
    }
    for world in TUNED_WORLDS {
        assert!(
            refused(world, &LIBRARY_SET).starts_with("library bytes hash to "),
            "control: {world} GPUs come to the tuner"
        );
    }
    for world in 0..9 {
        assert_eq!(
            TABLES
                .iter()
                .any(|table| coral_backend_cuda::nccl::settings(world, table).is_some()),
            TUNED_WORLDS.contains(&world),
            "{world} GPUs: a list to run under, or none"
        );
    }
}

/// **The pins say under which table a group opens.** The table of two GPUs is refused on four, and
/// that of four on two, before the tuner's bytes are checked; and so are pins without a table.
/// Planted: a table with one word changed is refused by its text, since it is not on the pins'
/// list.
#[test]
fn a_group_under_the_table_of_another_number_or_under_none_is_refused() {
    for (world, own, other) in [(2, BANDS, BANDS_FOUR), (4, BANDS_FOUR, BANDS)] {
        assert_eq!(
            refused_under(Some(other), world, &LIBRARY_SET),
            format!("NoTuning {{ world: {world} }}")
        );
        let planted: &'static str = own.replace(":ll;", ":simple;").leak();
        assert_eq!(
            refused_under(Some(planted), world, &LIBRARY_SET),
            format!("NoTable {{ bands: {planted:?} }}")
        );
        assert_eq!(
            refused_under(None, world, &LIBRARY_SET),
            "the pins name no band table for NCCL"
        );
        assert!(
            refused_under(Some(own), world, &LIBRARY_SET).starts_with("library bytes hash to "),
            "control: {world}"
        );
    }
}
