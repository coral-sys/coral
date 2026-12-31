//! What verified startup does not ask of the deployment (`accepted.rs` has that): the session's
//! memory at open, enough slots and outboxes, and the work list of each of the run's three records,
//! at the addresses that the run has. No device is opened and nothing runs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_plan_ir::each_part::Sequential;
use coral_runtime_execution::session::homes::opened::AllocationSourceBytes;
use coral_runtime_execution::session::homes::AllocationRangeKind;
use coral_runtime_execution::session::opened::check_startup;
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::plugin::Library;
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;
use coral_witness_one_gpu::data::{deployment, model, LOAD_PLAN, SOURCE};
use coral_witness_one_gpu::linked::{OneLinked, OneOps};
use record_lists::{listed, Memory, Record};

#[path = "../../../plans/tests/support/record_lists.rs"]
mod record_lists;

/// A checkpoint file that is the table and nothing else, as in `accepted.rs`.
struct TableFile;

impl CheckpointFormat for TableFile {
    fn prefix_len() -> usize {
        0
    }

    fn header_len(_prefix: &[u8]) -> Option<u64> {
        Some(0)
    }

    fn open(_header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        let (name, dtype) = (b"table".to_vec(), b"U32".to_vec());
        Ok(vec![TensorEntry {
            name,
            dtype,
            shape: vec![2, 2],
            elem_bytes: 4,
            lo: 0,
            hi: file_len,
        }])
    }
}

/// The run's memory: the table, the block, the sample and the logits on the GPU, a slot for the
/// load and one for a block, two outboxes, the two sources.
fn memory() -> Memory {
    use AllocationRangeKind::{Inbox, Memory as Plain, Outbox, Slot, Weight};
    let homes = vec![
        (1, 4096, 16, Plain),
        (1, 4352, 40, Plain),
        (1, 4608, 8, Plain),
        (1, 4864, 8, Plain),
        (0, 8192, 16, Slot),
        (0, 8448, 40, Slot),
        (2, 8704, 8, Outbox),
        (2, 8960, 8, Outbox),
        (0, 9216, 16, Weight),
        (0, 9472, 40, Inbox),
    ];
    Memory {
        homes,
        of: vec![vec![0, 4, 8], vec![0, 5, 9, 1, 2, 6, 3]],
        end: 9512,
        depth: 1,
    }
}

/// The inbox of a record: the position, the token, and settings that are all zero.
fn inbox(position: i64, token: u32) -> Vec<u8> {
    [&position.to_le_bytes()[..], &token.to_le_bytes(), &[0; 28]].concat()
}

/// The lists of the run's records: the load, the step of the prompt's word 1, and the step that
/// takes in token 0.
fn lists(m: &Memory) -> Result<Vec<Vec<String>>, String> {
    let d = deployment();
    let data: Vec<u8> = [0u32, 1, 1, 0]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let pin = file_digest(&data);
    let Ok(file) = CheckpointFile::<TableFile>::check(vec![], data, &pin) else {
        panic!("the file does not read")
    };
    let (files, pins) = ([file], [pin]);
    let opened = check_startup::<TableFile, <OneLinked as Library>::Codecs, _>(
        &model(),
        &d,
        LOAD_PLAN,
        &files,
        &pins,
        &Sequential,
    );
    let opened = opened.map_err(|e| format!("{e:?}"))?;
    let weights = opened.host_bytes(&files, &pins).ok_or("no tensors")?;
    let weights = weights
        .iter()
        .map(|(b, t)| (*b, AllocationSourceBytes::Weight(t.pinned())))
        .collect();
    let blocks = [inbox(0, 1), inbox(1, 0)];
    let step = |x| Record {
        plan: 1,
        ints: vec![1],
        given: vec![(SOURCE, AllocationSourceBytes::Inbox(x))],
    };
    let records = [
        Record {
            plan: LOAD_PLAN,
            ints: vec![],
            given: weights,
        },
        step(&blocks[0]),
        step(&blocks[1]),
    ];
    listed::<OneOps, <OneLinked as Library>::Codecs, (), _>(
        &FillKernel,
        &d,
        (LOAD_PLAN, &opened.buffers()),
        m,
        &records,
    )
}

/// Every entry that a record submits. The host's read of the outbox is on no list.
#[test]
fn each_record_has_its_work_list() {
    let step = |inbox: u64| {
        vec![
            format!(
                "unit 0, host row 0: fill row 0 at {inbox}, 40 bytes to row 0 at 8448, 40 bytes"
            ),
            "unit 1, device 0: upload of what event 0 filled to row 1 at 4352, 40 bytes".into(),
            "unit 2, device 0: launch of kernel 2".into(),
            "unit 3, device 0: launch of kernel 4".into(),
            "unit 4, device 0: copy row 1 at 4608, 8 bytes to row 2 at 8704, 8 bytes".into(),
        ]
    };
    let load = vec![
        "unit 0, host row 0: fill row 0 at 9728, 16 bytes to row 0 at 8192, 16 bytes".into(),
        "unit 1, device 0: upload of what event 0 filled to row 1 at 4096, 16 bytes".into(),
    ];
    let found = lists(&memory());
    println!("LISTS {found:#?}");
    assert_eq!(found, Ok(vec![load, step(9984), step(10240)]));
}

/// Controls: memory that the run does not have, each refused by what it breaks.
#[test]
fn other_memory_is_refused() {
    let with = |change: fn(&mut Memory)| {
        let mut m = memory();
        change(&mut m);
        lists(&m).expect_err("refused")
    };
    let cases = [
        (
            "slots_enough: plan 1, Outbox of 8 bytes for row 1: has 1, needs 2",
            with(|m| m.homes[7].3 = AllocationRangeKind::Memory),
        ),
        (
            "slots_enough: plan 1, Slot of 40 bytes for row 1: has 0, needs 1",
            with(|m| m.homes[5].3 = AllocationRangeKind::Memory),
        ),
        ("the homes: Homes(", with(|m| m.homes[2].1 = 4376)),
        ("the homes: Plan { plan: 1", with(|m| m.homes[6].0 = 0)),
        ("the homes: Plan { plan: 0", with(|m| m.homes[4].2 = 8)),
    ];
    cases
        .iter()
        .for_each(|(want, says)| println!("CONTROL {want}: {says}"));
    cases
        .iter()
        .for_each(|(want, says)| assert!(says.starts_with(want), "{want}: {says}"));
}
