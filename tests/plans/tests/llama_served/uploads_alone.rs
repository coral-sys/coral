//! `check_uploads` on a small block of two GPUs' uploads: a true one passes, and each fact refuses
//! the block that breaks it, by its number. The record of a pass that only proposes is checked this
//! way (`build_plain`).
use crate::plans;
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
use coral_runtime_table_checks::staged_facts::record_uploads::{
    check_uploads, BlockUpload, FactFrom, UploadFault,
};
use coral_runtime_table_checks::staged_facts::{FactCause, FactScratch};
use coral_plan_ir::data::{AffineData, AssertData, ContractData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::{BufferIx, ParamIx};

const INBOX: BufferIx = BufferIx(9);

fn lin(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

/// Word `at + d0` of `buffer`, times `k`.
fn word(k: i64, buffer: u64, at: i64) -> (i64, WordData) {
    (
        k,
        WordData {
            buffer: BufferIx(buffer),
            index: lin(at, &[(1, VarData::Dim(0))]),
            kind: WordKindData::I32,
        },
    )
}

fn rows() -> Vec<LinearData> {
    vec![lin(0, &[(1, VarData::Param(ParamIx(0)))])]
}

/// What an upload to `buffer` states of `n` tokens, `n + 1` starts and `n` slots, in this order: a
/// token is at least 0 and below 50; the starts are in order; slots that are not negative are
/// distinct.
fn facts(buffer: u64) -> Vec<AssertData> {
    let all = |linear: LinearData, words: Vec<(i64, WordData)>| AssertData::AllHold {
        rank: 1,
        bounds: rows(),
        guards: vec![],
        conclusion: AffineData { linear, words },
    };
    let slot = || AffineData {
        linear: lin(0, &[]),
        words: vec![word(1, buffer, 7)],
    };
    vec![
        all(lin(0, &[]), vec![word(1, buffer, 0)]),
        all(lin(49, &[]), vec![word(-1, buffer, 0)]),
        all(lin(0, &[]), vec![word(1, buffer, 4), word(-1, buffer, 3)]),
        AssertData::Distinct {
            rank: 1,
            bounds: rows(),
            guards: vec![slot()],
            value: slot(),
        },
    ]
}

/// A contract whose one event states `int_post`; nothing else of it is read.
fn contract(int_post: Vec<AssertData>) -> ContractData {
    let mut k = plans(1).expect("the plans").deployment.contracts[0].clone();
    k.events.truncate(1);
    k.events[0].int_post = int_post;
    k
}

fn upload(unit: usize, dev: u64, like: Option<usize>) -> BlockUpload {
    let part = InboxPart {
        buffer: INBOX,
        start: 0,
        end: 40,
    };
    BlockUpload {
        unit,
        contract: unit,
        part,
        slot: BufferIx(dev + 1),
        dev: BufferIx(dev),
        from: vec![FactFrom::Block; 4],
        like,
    }
}

/// The block of these words, checked for the uploads to the buffers 0 and 2, each evaluated by
/// itself unless `like` says so.
fn check(
    words: [i32; 10],
    like: Option<usize>,
    second: Vec<AssertData>,
) -> Result<(), UploadFault> {
    let block: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let ks = [contract(facts(0)), contract(second)];
    check_uploads(
        &block,
        &[3],
        &ks,
        &[upload(0, 0, None), upload(1, 2, like)],
        &mut FactScratch::new(),
    )
}

/// Three tokens, four starts, three slots.
const GOOD: [i32; 10] = [5, 49, 0, 0, 1, 1, 3, 12, -1, 30];

fn wrong(at: usize, w: i32) -> Result<(), UploadFault> {
    let mut words = GOOD;
    words[at] = w;
    check(words, Some(0), facts(2))
}

fn refused(unit: usize, fact: usize, cause: FactCause) -> Result<(), UploadFault> {
    Err(UploadFault { unit, fact, cause })
}

#[test]
fn a_true_block_passes() {
    assert_eq!(check(GOOD, Some(0), facts(2)), Ok(()));
    assert_eq!(check(GOOD, None, facts(2)), Ok(()));
    // Two rows that write no cell are no pair of one slot.
    assert_eq!(wrong(9, -1), Ok(()));
}

#[test]
fn a_token_id_out_of_range_is_refused() {
    assert_eq!(wrong(1, 50), refused(0, 1, FactCause::False));
    assert_eq!(wrong(1, -1), refused(0, 0, FactCause::False));
}

#[test]
fn starts_out_of_order_are_refused() {
    assert_eq!(wrong(4, 2), refused(0, 2, FactCause::False));
}

#[test]
fn two_rows_with_one_slot_are_refused() {
    assert_eq!(wrong(9, 12), refused(0, 3, FactCause::Repeated));
}

/// A GPU that states another fact is evaluated by itself: a token that the first one takes and the
/// second one does not is refused there.
#[test]
fn a_gpu_with_a_fact_of_its_own_is_evaluated() {
    let mut own = facts(2);
    if let AssertData::AllHold { conclusion, .. } = &mut own[1] {
        conclusion.linear.constant = 48;
    }
    assert_eq!(check(GOOD, None, own), refused(1, 1, FactCause::False));
}

/// A row that takes its token on the GPU has 1 at `has` and -1 for its token: a token is asked to
/// be one only where `has` is at most 0.
#[test]
fn a_fed_row_without_a_token_passes_and_another_does_not() {
    let fed = |constant: i64, k: i64| AssertData::AllHold {
        rank: 1,
        bounds: rows(),
        guards: vec![AffineData {
            linear: lin(0, &[]),
            words: vec![word(-1, 0, 3)],
        }],
        conclusion: AffineData {
            linear: lin(constant, &[]),
            words: vec![word(k, 0, 0)],
        },
    };
    // Three tokens, then `has` of each.
    let of = |words: [i32; 6]| {
        let block: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let part = InboxPart {
            buffer: INBOX,
            start: 0,
            end: block.len(),
        };
        let u = BlockUpload {
            part,
            from: vec![FactFrom::Block; 2],
            ..upload(0, 0, None)
        };
        check_uploads(
            &block,
            &[3],
            &[contract(vec![fed(0, 1), fed(49, -1)])],
            &[u],
            &mut FactScratch::new(),
        )
    };
    assert_eq!(of([5, -1, 49, 0, 1, 0]), Ok(()));
    assert_eq!(of([5, -1, 49, 0, 0, 0]), refused(0, 0, FactCause::False));
    assert_eq!(of([5, -1, 50, 0, 1, 0]), refused(0, 1, FactCause::False));
}

/// A fact that reads a buffer that the upload does not write is not decided by the block.
#[test]
fn a_word_of_another_buffer_is_refused() {
    let mut own = facts(2);
    own[0] = facts(5).remove(0);
    assert_eq!(check(GOOD, None, own), refused(1, 0, FactCause::NotProved));
}
