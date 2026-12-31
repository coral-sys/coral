//! What one GPU may launch by itself, and what it may not.
use super::*;
use crate::table::BuildTable;

/// A build with a block or without, a collective or not.
fn build(block: bool, together: bool) -> LaunchBuild {
    LaunchBuild {
        entry: "one",
        block: block.then_some((256, 1, 1)),
        params: Vec::new(),
        unread: Vec::new(),
        masks: false,
        together,
        waits: together,
        table: BuildTable {
            consts: &[],
            tune: &[],
            texts: &[],
            picks: &[],
        },
        chosen: false,
    }
}

#[test]
fn a_kernel_has_a_grid_and_a_library_none() {
    let (kernel, library) = (build(true, false), build(false, false));
    assert_eq!(refuses_launch(1, &kernel, false), None);
    assert_eq!(refuses_launch(3, &kernel, false), None);
    assert_eq!(refuses_launch(0, &library, false), None);
    assert!(
        refuses_launch(0, &kernel, false).is_some_and(|w| w.starts_with("a kernel is launched"))
    );
    assert!(
        refuses_launch(1, &library, false).is_some_and(|w| w.starts_with("a library has no grid"))
    );
}

#[test]
fn no_gpu_calls_a_collective_alone() {
    let why = refuses_launch(0, &build(false, true), false);
    assert!(why.is_some_and(|w| w.starts_with("a collective is called by all GPUs")));
    assert_eq!(refuses_launch(0, &build(false, true), true), None);
}

#[test]
fn all_gpus_call_together_what_each_waits_in() {
    let one_way = LaunchBuild {
        waits: false,
        ..build(false, true)
    };
    let why = refuses_launch(0, &one_way, true);
    assert!(why.is_some_and(|w| w.starts_with("one GPU can end before another began")));
}
