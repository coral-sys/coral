//! **The lengths of a record's first pass, on every GPU that has the block**, are the same words of
//! the same part, and no others.
use super::super::super::apart_kv::KvIds;
use super::super::super::record_check::InboxPart;
use super::super::super::record_uploads::{BlockUpload, FactFrom};
use super::first_lengths;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;

/// The part of the block with the batched requests' tables, and after it the part with the picks.
const REQUESTS: InboxPart = InboxPart {
    buffer: BufferIx(8),
    start: 0,
    end: 256,
};
const PICKS: InboxPart = InboxPart {
    buffer: BufferIx(9),
    start: 256,
    end: 320,
};

fn at(buf: u64, at: i64) -> TableAt {
    TableAt { buf, at }
}

/// A copy of `part` into the buffer `dev`, whose facts are those of cache writes with these
/// lengths.
fn copy(part: InboxPart, dev: u64, lens: &[i64]) -> BlockUpload {
    let ids = |lens: &i64| KvIds {
        slots: at(dev, 40),
        slot_kind: WordKindData::I64,
        token_count_param: ParamIx(0),
        reqs: ParamIx(1),
        lens: at(dev, *lens),
        starts: at(dev, 30),
        block: BufferIx(0),
        kind: WordKindData::I32,
        width: 3,
        cells: 4,
        first: None,
    };
    let from = std::iter::once(FactFrom::Copy)
        .chain(lens.iter().map(|n| FactFrom::Table(ids(n))))
        .collect();
    BlockUpload {
        unit: 0,
        contract: 0,
        part,
        slot: BufferIx(7),
        dev: BufferIx(dev),
        from,
        like: None,
    }
}

/// The tables, each once and in the order of their buffers.
fn found(us: &[BlockUpload]) -> Result<Option<Vec<(u64, i64)>>, ()> {
    let sorted = |ts: Vec<TableAt>| {
        let mut ts: Vec<_> = ts.iter().map(|t| (t.buf, t.at)).collect();
        ts.sort_unstable();
        ts.dedup();
        ts
    };
    Ok(first_lengths(us)?.map(sorted))
}

/// Two passes, with lengths at words 12 and 20: the test asks for those of the first. **Planted**:
/// the part with the picks is copied to both GPUs too, and its word 12 is another word of the
/// block.
#[test]
fn the_first_passs_lengths_are_the_same_words_on_every_gpu() {
    let two = [12, 20];
    assert_eq!(found(&[copy(REQUESTS, 5, &two)]), Ok(Some(vec![(5, 12)])));
    let four = [
        copy(PICKS, 1, &[]),
        copy(REQUESTS, 5, &two),
        copy(PICKS, 2, &[]),
        copy(REQUESTS, 6, &two),
    ];
    assert_eq!(found(&four), Ok(Some(vec![(5, 12), (6, 12)])));
    // A GPU whose own cache writes begin with a later pass still has the first pass's words.
    assert_eq!(
        found(&[copy(REQUESTS, 5, &two), copy(REQUESTS, 6, &[20])]),
        Ok(Some(vec![(5, 12), (6, 12)]))
    );
    // No copy states a cache write.
    assert_eq!(
        found(&[copy(REQUESTS, 5, &[]), copy(PICKS, 1, &[])]),
        Ok(None)
    );
    // Planted: the first cache write names lengths in a buffer that another copy fills.
    let elsewhere = BlockUpload {
        dev: BufferIx(6),
        ..copy(REQUESTS, 5, &two)
    };
    assert_eq!(found(&[elsewhere]), Err(()));
}
