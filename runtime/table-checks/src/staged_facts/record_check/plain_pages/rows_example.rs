//! **A block for which `passes_hold` says something**: one copy, one cache write, two batched
//! requests. The statement is true for the positions that the block has, and false once one batched
//! request is said to be shorter by one ([`example`]). So it does not hold for want of a cache
//! write, nor whatever the positions are.
//!
//! The block is seven i32 words: the starts 0, 1, 2, the lengths 2 and 3, the slots 13 and 22.
//! Batched request 0 has one older position and adds one, batched request 1 has two and adds one. A
//! page has four cells. The block table gives page 3 to request 0 and page 5 to request 1, so the
//! new positions are in the cells 3 * 4 + 1 and 5 * 4 + 2.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "a proved example: no code that runs calls it"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::frame_names::first_token_index;
#[cfg(verus_keep_ghost)]
use super::super::super::{
    block_table::{page_at, pages_there, pages_in_table_below},
    page_words::{buffer_word, lemma_word_of_bytes, table_word},
    record_cells::{
        cached_position_of_step, cells_match, first_matches, request_fits, slots_match,
        tokens_before,
    },
    record_uploads::upload_ends,
};
use super::*;
use coral_collections::lent::LentLists;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, Addr, BufferId, DeviceId};

verus! {

/// The seven words, each below 256.
// verus-lint: allow(bytes): seven words of an example
spec fn words() -> Seq<u8> {
    seq![0, 1, 2, 2, 3, 13, 22]
}

/// The block: four bytes a word, the lowest first.
// verus-lint: allow(bytes): seven words of an example
spec fn block() -> Seq<u8> {
    Seq::new(
        28,
        |k: int|
            if k % 4 == 0 {
                words()[k / 4]
            } else {
                0u8
            },
    )
}

/// The two batched requests of the block.
spec fn example_passes() -> Seq<PassPositions> {
    seq![PassPositions { old: 1, count: 1 }, PassPositions { old: 2, count: 1 }]
}

/// The same two, with batched request 1 shorter by one position.
spec fn shorter() -> Seq<PassPositions> {
    seq![PassPositions { old: 1, count: 1 }, PassPositions { old: 1, count: 1 }]
}

/// The record's parameters: two batch tokens, two batched requests.
spec fn params() -> Seq<i64> {
    seq![2, 2]
}

/// The words of the block table: one page in each row.
spec fn table_words() -> Seq<u32> {
    seq![3, 5]
}

/// The cache write.
spec fn ids() -> KvIds {
    KvIds {
        slots: TableAt { buf: 1, at: 5 },
        slot_kind: WordKindData::I32,
        token_count_param: ParamIx(0),
        reqs: ParamIx(1),
        lens: TableAt { buf: 1, at: 3 },
        starts: TableAt { buf: 1, at: 0 },
        block: BufferIx(3),
        kind: WordKindData::I32,
        width: 1,
        cells: 4,
        first: None,
    }
}

/// `u` takes the whole block to buffer 1, and leaves one fact to the page table.
spec fn copies(u: BlockUpload) -> bool {
    u.part.start == 0 && u.part.end == 28 && u.dev == BufferIx(1) && u.slot == BufferIx(2)
        && u.from@ == seq![FactFrom::Table(ids())]
}

/// Word `k` of buffer 1, wherever the block is.
proof fn lemma_word(m: Mem, args: Args, u: BlockUpload, k: int)
    requires
        copies(u) && block_in(m, args, upload_ends(u), block()),
        0 <= k < 7,
    ensures
        buffer_word(m, args, BufferIx(1), WordKindData::I32, k) == Some(words()[k] as int),
{
    let b = BufferId(1);
    let a = addr_plus(args.base[b], 4 * k);
    reveal(block_in);
    assert(part_in_memory(m, args, upload_ends(u)[0], block()));
    reveal(part_in_memory);
    assert forall|j: int| 0 <= j < 4 implies m.bytes.contains_key(#[trigger] addr_plus(a, j))
        && m.bytes[addr_plus(a, j)] == if j == 0 {
        words()[k]
    } else {
        0u8
    } by {
        let x = 4 * k + j;
        assert(x % 4 == j && x / 4 == k);
        assert(byte_in(m, addr_plus(args.base[b], x - 0), block()[x]));
        assert(addr_plus(args.base[b], x - 0) == addr_plus(a, j));
    }
    lemma_word_of_bytes(m, args, BufferIx(1), WordKindData::I32, k);
}

/// Word `k` of buffer 1 is `v`.
#[verifier::opaque]
spec fn word_is(m: Mem, args: Args, k: int, v: int) -> bool {
    buffer_word(m, args, BufferIx(1), WordKindData::I32, k) == Some(v)
}

/// The cell of the new position of batched request `s`: 3 * 4 + 1 for request 0, 5 * 4 + 2 for
/// request 1.
spec fn slot(s: int) -> int {
    if s == 0 {
        13
    } else {
        22
    }
}

/// The three words of batched request `s`: its start, its length and its slot.
proof fn lemma_request_words(m: Mem, args: Args, u: BlockUpload, s: int)
    requires
        copies(u) && block_in(m, args, upload_ends(u), block()),
        s == 0 || s == 1,
    ensures
        word_is(m, args, s, s) && word_is(m, args, 3 + s, 2 + s) && word_is(
            m,
            args,
            5 + s,
            slot(s),
        ),
{
    reveal(word_is);
    lemma_word(m, args, u, s);
    lemma_word(m, args, u, 3 + s);
    lemma_word(m, args, u, 5 + s);
}

/// The three tables of the cache write.
spec fn tables() -> CellTables {
    let i = ids();
    CellTables {
        starts: i.starts,
        lens: i.lens,
        slots: i.slots,
        kind: i.kind,
        slot_kind: i.slot_kind,
        requests: 2,
        tokens: 2,
        cells: 4,
        window: None,
    }
}

/// `b` has the batched requests `example_passes`, and `p` gives page 3 to the first and page 5 to
/// the second, number by number.
#[verifier::opaque]
spec fn placed(p: BatchPages, b: Batch) -> bool {
    &&& b.requests@.len() == 2 && b.requests@[0].old == 1 && b.requests@[0].count == 1
        && b.requests@[1].old == 2 && b.requests@[1].count == 1
    &&& tokens_before(b, 0) == 0 && tokens_before(b, 1) == 1 && tokens_before(b, 2) == 2
    &&& p.units@.len() == 2 && p.units@[0] == seq![3u32] && p.units@[1] == seq![5u32] && p.first_of(
        0,
    ) == 0 && p.first_of(1) == 0
}

/// A batch of these batched requests on these pages is `placed`.
proof fn lemma_placed(p: BatchPages, b: Batch)
    requires
        batch_is(b, example_passes()),
        p.units@ == seq![seq![3u32], seq![5u32]] && forall|s: int| #[trigger] p.first_of(s) == 0,
    ensures
        placed(p, b),
{
    reveal(batch_is);
    reveal(placed);
    b.lemma_batch();
    assert(b.requests@[0].old == 1 && b.requests@[0].count == 1 && b.requests@[1].old == 2
        && b.requests@[1].count == 1);
    assert(b.den()[0].count == 1 && b.den()[1].count == 1);
    reveal_with_fuel(first_token_index, 3);
}

/// Each page is the one that the block table has for its batched request.
proof fn lemma_pages(p: BatchPages, b: Batch)
    requires
        placed(p, b),
    ensures
        pages_there(table_words(), 1, p.units),
{
    reveal(placed);
    reveal(pages_in_table_below);
    assert forall|s: int, j: int|
        0 <= s < 2 && 0 <= j < p.units@[s].len() implies #[trigger] page_at(
        table_words(),
        1,
        p.units,
        s,
        j,
    ) by {
        assert(s == 0 || s == 1);
    }
}

/// The tables say of batched request `s` what `b` and `p` say.
#[verifier::opaque]
spec fn tables_say(m: Mem, args: Args, p: BatchPages, b: Batch, s: int) -> bool {
    let t = tables();
    &&& table_word(m, args, t.starts, t.kind, s) == Some(tokens_before(b, s))
    &&& table_word(m, args, t.lens, t.kind, s) == Some(b.requests@[s].old + b.requests@[s].count)
    &&& request_fits(p, s, b.requests@[s], t) && first_matches(m, args, p, t, s)
    &&& slots_match(m, args, p, b, t, s, b.requests@[s].count as int)
}

/// The three words of batched request `s`, as words of the tables.
proof fn lemma_request_words_in_tables(m: Mem, args: Args, u: BlockUpload, s: int)
    requires
        copies(u) && block_in(m, args, upload_ends(u), block()),
        s == 0 || s == 1,
    ensures
        table_word(m, args, tables().starts, tables().kind, s) == Some(s),
        table_word(m, args, tables().lens, tables().kind, s) == Some(2 + s),
        table_word(m, args, tables().slots, tables().slot_kind, s) == Some(slot(s)),
{
    lemma_request_words(m, args, u, s);
    reveal(word_is);
}

/// The tables say what the batch says, for each of the two batched requests (`tables_say`).
proof fn lemma_request(m: Mem, args: Args, u: BlockUpload, p: BatchPages, b: Batch, s: int)
    requires
        copies(u) && block_in(m, args, upload_ends(u), block()),
        placed(p, b),
        s == 0 || s == 1,
    ensures
        tables_say(m, args, p, b, s),
{
    hide(table_word);
    lemma_request_words_in_tables(m, args, u, s);
    reveal(placed);
    reveal(request_fits);
    reveal(first_matches);
    reveal(slots_match);
    reveal(tables_say);
    assert(tokens_before(b, s) == s);
    assert(cached_position_of_step(p, s, b.requests@[s], 4, 0) == slot(s));
}

/// The start after the last batched request is the total.
proof fn lemma_last_start(m: Mem, args: Args, u: BlockUpload, p: BatchPages, b: Batch)
    requires
        copies(u) && block_in(m, args, upload_ends(u), block()),
        placed(p, b),
    ensures
        table_word(m, args, tables().starts, tables().kind, 2) == Some(tokens_before(b, 2)),
{
    lemma_word(m, args, u, 2);
    reveal(placed);
}

/// The batch has two batched requests and two tokens, and there are two lists of pages.
proof fn lemma_sizes(p: BatchPages, b: Batch)
    requires
        placed(p, b),
    ensures
        b.requests@.len() == 2 && p.units@.len() == 2 && tokens_before(b, 2) == 2,
{
    reveal(placed);
}

/// The three tables are the batch's in every memory that has the block.
proof fn lemma_cells(m: Mem, args: Args, u: BlockUpload, p: BatchPages, b: Batch)
    requires
        copies(u) && block_in(m, args, upload_ends(u), block()),
        placed(p, b),
    ensures
        cells_match(m, args, p, b, tables()),
{
    hide(table_word);
    lemma_request(m, args, u, p, b, 0);
    lemma_request(m, args, u, p, b, 1);
    lemma_last_start(m, args, u, p, b);
    lemma_sizes(p, b);
    reveal(tables_say);
    reveal(cells_match);
    assert forall|s: int| 0 <= s <= 2 implies #[trigger] table_word(
        m,
        args,
        tables().starts,
        tables().kind,
        s,
    ) == Some(tokens_before(b, s)) by {
        assert(s == 0 || s == 1 || s == 2);
    }
    assert forall|s: int| 0 <= s < 2 implies tables_say(m, args, p, b, s) by {
        assert(s == 0 || s == 1);
    }
}

/// The tables have the batched requests `example_passes`, on the pages of the block table.
proof fn lemma_right(u: BlockUpload, p: BatchPages, b: Batch)
    requires
        copies(u) && batch_is(b, example_passes()),
        p.units@ == seq![seq![3u32], seq![5u32]] && forall|s: int| #[trigger] p.first_of(s) == 0,
    ensures
        ids_of_pass(block(), params(), table_words(), u, ids(), example_passes()),
{
    lemma_placed(p, b);
    lemma_pages(p, b);
    assert forall|m: Mem, args: Args| #[trigger]
        block_in(m, args, upload_ends(u), block()) implies cells_match(m, args, p, b, tables()) by {
        lemma_cells(m, args, u, p, b);
    }
    reveal(tables_of_pass);
    assert(tables_of_pass(
        block(),
        params(),
        table_words(),
        u,
        ids(),
        example_passes(),
        (p, b, tables()),
    ));
    reveal(ids_of_pass);
}

/// A memory that has the block, with the slot that the copy reads and its GPU buffer at the same
/// place.
spec fn there() -> (Mem, Args) {
    let at = Addr { device: DeviceId(1), offset: 0 };
    (
        Mem {
            bytes: IMap::new(
                |x: Addr| x.device == DeviceId(1) && 0 <= x.offset < 28,
                |x: Addr| block()[x.offset],
            ),
        },
        Args { ints: IMap::empty(), base: IMap::new(|b: BufferId| true, |b: BufferId| at) },
    )
}

/// The block is in the memory `there`, so `passes_hold` speaks of a memory that exists.
proof fn lemma_there(u: BlockUpload)
    requires
        copies(u),
    ensures
        block_in(there().0, there().1, upload_ends(u), block()),
{
    reveal(block_in);
    reveal(part_in_memory);
    let (m, args) = there();
    assert forall|i: int| 0 <= i < 2 implies part_in_memory(
        m,
        args,
        #[trigger] upload_ends(u)[i],
        block(),
    ) by {
        let p = upload_ends(u)[i];
        assert(p.start == 0 && p.end == 28);
        assert forall|k: int| p.start <= k < p.end implies byte_in(
            m,
            addr_plus(args.base[BufferId(p.buffer.0 as nat)], k - p.start),
            #[trigger] block()[k],
        ) by {}
    }
}

/// The length that the tables of a batch have for its batched request `s`.
proof fn lemma_length(m: Mem, args: Args, of: (BatchPages, Batch, CellTables), s: int)
    requires
        cells_match(m, args, of.0, of.1, of.2),
        0 <= s < of.1.requests@.len(),
    ensures
        table_word(m, args, of.2.lens, of.2.kind, s) == Some(
            of.1.requests@[s].old + of.1.requests@[s].count,
        ),
{
    reveal(cells_match);
}

/// If the tables had the batched requests `shorter`, word 4 would be 2.
proof fn lemma_would_say(m: Mem, args: Args, u: BlockUpload, of: (BatchPages, Batch, CellTables))
    requires
        block_in(m, args, upload_ends(u), block()),
        tables_of_pass(block(), params(), table_words(), u, ids(), shorter(), of),
    ensures
        word_is(m, args, 4, 2),
{
    reveal(tables_of_pass);
    reveal(batch_is);
    assert(of.1.requests@[1].old + of.1.requests@[1].count == 2);
    lemma_length(m, args, of, 1);
    reveal(word_is);
}

/// The tables do not have the batched requests `shorter`: the length of request 1 is 3 and not 2.
proof fn lemma_shorter(u: BlockUpload)
    requires
        copies(u),
    ensures
        !ids_of_pass(block(), params(), table_words(), u, ids(), shorter()),
{
    let (m, args) = there();
    lemma_there(u);
    if ids_of_pass(block(), params(), table_words(), u, ids(), shorter()) {
        reveal(ids_of_pass);
        let of = choose|of: (BatchPages, Batch, CellTables)| #[trigger]
            tables_of_pass(block(), params(), table_words(), u, ids(), shorter(), of);
        lemma_would_say(m, args, u, of);
        lemma_request_words(m, args, u, 1);
        reveal(word_is);
    }
}

/// **`passes_hold` says something**: it holds of this block and its own two batched requests, and
/// not of the same block with one length changed.
fn example() -> (us: Vec<BlockUpload>)
    ensures
        us@.len() == 1 && writes_of(us@[0].from@, 1) == seq![ids()],
        passes_hold(
            block(),
            params(),
            table_words(),
            seq![RequestsOfPass { requests: example_passes() }],
            us@,
        ),
        !passes_hold(
            block(),
            params(),
            table_words(),
            seq![RequestsOfPass { requests: shorter() }],
            us@,
        ),
{
    let write = KvIds {
        slots: TableAt { buf: 1, at: 5 },
        slot_kind: WordKindData::I32,
        token_count_param: ParamIx(0),
        reqs: ParamIx(1),
        lens: TableAt { buf: 1, at: 3 },
        starts: TableAt { buf: 1, at: 0 },
        block: BufferIx(3),
        kind: WordKindData::I32,
        width: 1,
        cells: 4,
        first: None,
    };
    let part = InboxPart { buffer: BufferIx(0), start: 0, end: 28 };
    let u = BlockUpload {
        unit: 0,
        contract: 0,
        part,
        slot: BufferIx(2),
        dev: BufferIx(1),
        from: vec![FactFrom::Table(write)],
        like: None,
    };
    let mut pages: LentLists<'_, u32> = LentLists::new();
    pages.push_list(&[3u32]);
    pages.push_list(&[5u32]);
    let pages = BatchPages::whole(pages);
    let batch = batch_of(&[PassPositions { old: 1, count: 1 }, PassPositions { old: 2, count: 1 }]);
    let us = vec![u];
    proof {
        let u = us@[0];
        assert(u.from@ =~= seq![FactFrom::Table(ids())]);
        assert(batch_is(batch, example_passes())) by {
            reveal(batch_is);
        }
        assert(pages.units@.len() == 2 && pages.units@[0] =~= seq![3u32] && pages.units@[1]
            =~= seq![5u32]);
        assert(pages.units@ =~= seq![seq![3u32], seq![5u32]]);
        lemma_right(u, pages, batch);
        lemma_shorter(u);
        reveal_with_fuel(writes_of, 2);
        assert(writes_of(u.from@, 1) =~= seq![ids()]);
        reveal(passes_hold);
        reveal(upload_of_pass);
        reveal(write_of_pass);
        assert(passes_hold(
            block(),
            params(),
            table_words(),
            seq![RequestsOfPass { requests: example_passes() }],
            us@,
        ));
        if passes_hold(
            block(),
            params(),
            table_words(),
            seq![RequestsOfPass { requests: shorter() }],
            us@,
        ) {
            assert(upload_of_pass(
                block(),
                params(),
                table_words(),
                seq![RequestsOfPass { requests: shorter() }],
                us@[0],
            ));
            assert(write_of_pass(
                block(),
                params(),
                table_words(),
                seq![RequestsOfPass { requests: shorter() }],
                u,
                0,
            ));
            assert(false);
        }
    }
    us
}

} // verus!
