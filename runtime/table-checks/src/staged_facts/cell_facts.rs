//! **What the right tables give**: the named conditions of the cache write's `Apart` fact, from
//! `cells_match` (which a serving record's block has as it is written, and a pass's block by
//! `check_cells`) and the engine's own block table (`block_table`).
//!
//! - `lemma_cells_copied`: what holds of the record's block in host memory holds of a device's copy
//!   of it.
//! - `lemma_slot_is_new`: a cache row that a slot names is a new step's.
//!
//! That the cell of a new step held nothing before the record is shown for the request slots
//! (`request_cells`). That no two batch tokens write one cell is not shown here either: the plan
//! states it as a `Distinct` fact of the slot mapping, whose words all go out with the record, so
//! it follows from the batch's own numbers (`written::cell_laws`).
#[cfg(verus_keep_ghost)]
use {
    super::equal::{bytes_equal, same_byte},
    super::page_words::{lemma_word_of_bytes, table_word},
    super::record_cells::{
        cached_position_of_step, cells_match, first_matches, request_fits, slots_match,
        lemma_next_tokens, tokens_before, CellTables, BatchPages,
    },
    crate::batch::Batch,
    coral_plan_ir::ids::BufferIx,
    coral_plan_units::paged_read::TableAt,
    coral_spec::execution::memory::{addr_plus, read_bytes, word_width, Args, BufferId, Mem},
    vstd::arithmetic::{
        mul::{
            lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
            lemma_mul_nonnegative,
        },
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// Table `x`, of `n` words of kind `kind`, lies in the first `len` bytes of its buffer, and `y`
/// lies at the same place of its own.
#[verifier::opaque]
pub open spec fn same_place(x: TableAt, y: TableAt, kind: WordKindData, n: int, len: int) -> bool {
    x.at == y.at && 0 <= x.at && word_width(kind.den()) * (x.at + n) <= len
}

/// **A copied block has the table's words**: where two buffers hold the same bytes, a table at one
/// place of both reads the same.
pub proof fn lemma_word_copied(
    m: Mem,
    args: Args,
    x: TableAt,
    y: TableAt,
    of: (WordKindData, int, int),
    i: int,
)
    requires
        same_place(x, y, of.0, of.1, of.2),
        bytes_equal(m, args, x.buf, y.buf, of.2),
        0 <= i < of.1,
    ensures
        table_word(m, args, y, of.0, i) == table_word(m, args, x, of.0, i),
{
    let (n, k) = (word_width(of.0.den()) as int, x.at + i);
    lemma_word_of_bytes(m, args, BufferIx(x.buf), of.0, k);
    lemma_word_of_bytes(m, args, BufferIx(y.buf), of.0, k);
    assert(x.at == y.at && 0 <= n * k && n * k + n <= of.2) by {
        reveal(same_place);
        lemma_mul_is_distributive_add(n, k, 1);
        lemma_mul_is_commutative(n, k + 1);
        lemma_mul_is_commutative(n, x.at + of.1);
        lemma_mul_inequality(k + 1, x.at + of.1, n);
        lemma_mul_nonnegative(n, k);
    }
    lemma_same_read(m, args, x.buf, y.buf, of.2, (n * k, n as nat));
}

/// Equal blocks read the same: `n` bytes at offset `o`, for `at` = `(o, n)`.
proof fn lemma_same_read(m: Mem, args: Args, a: u64, b: u64, len: int, at: (int, nat))
    requires
        bytes_equal(m, args, a, b, len),
        0 <= at.0,
        at.0 + at.1 <= len,
    ensures
        args.base.contains_key(BufferId(a as nat)),
        args.base.contains_key(BufferId(b as nat)),
        read_bytes(m, addr_plus(args.base[BufferId(a as nat)], at.0), at.1) == read_bytes(
            m,
            addr_plus(args.base[BufferId(b as nat)], at.0),
            at.1,
        ),
{
    reveal(bytes_equal);
    let (ba, bb) = (args.base[BufferId(a as nat)], args.base[BufferId(b as nat)]);
    let (o, n) = at;
    assert forall|j: int| 0 <= j < n implies m.bytes.contains_key(
        #[trigger] addr_plus(addr_plus(ba, o), j),
    ) by {
        assert(addr_plus(addr_plus(ba, o), j) == addr_plus(ba, o + j));
        assert(same_byte(m, args, a, b, o + j));
    }
    assert forall|j: int| 0 <= j < n implies m.bytes.contains_key(
        #[trigger] addr_plus(addr_plus(bb, o), j),
    ) && m.bytes[addr_plus(addr_plus(bb, o), j)] == m.bytes[addr_plus(addr_plus(ba, o), j)] by {
        assert(addr_plus(addr_plus(ba, o), j) == addr_plus(ba, o + j));
        assert(addr_plus(addr_plus(bb, o), j) == addr_plus(bb, o + j));
        assert(same_byte(m, args, a, b, o + j));
    }
    assert(read_bytes(m, addr_plus(ba, o), n)->Some_0 =~= read_bytes(
        m,
        addr_plus(bb, o),
        n,
    )->Some_0);
}

/// `there` is `here` in other buffers: the same sizes, and each table at its own place, in the
/// first `len` bytes.
#[verifier::opaque]
pub open spec fn same_tables_at(here: CellTables, there: CellTables, len: int) -> bool {
    &&& there == CellTables {
        starts: there.starts,
        lens: there.lens,
        slots: there.slots,
        window: there.window,
        ..here
    }
    &&& match (here.window, there.window) {
        (None, None) => true,
        (Some(a), Some(b)) => a.most == b.most && same_place(
            a.first,
            b.first,
            here.kind,
            here.requests as int,
            len,
        ),
        _ => false,
    }
    &&& same_place(here.starts, there.starts, here.kind, here.requests + 1, len)
    &&& same_place(here.lens, there.lens, here.kind, here.requests as int, len)
    &&& same_place(here.slots, there.slots, here.slot_kind, here.tokens as int, len)
}

/// The buffers of `there` hold the bytes of those of `here`, `len` of each. All of them are usually
/// one block.
#[verifier::opaque]
pub open spec fn blocks_equal(
    m: Mem,
    args: Args,
    here: CellTables,
    there: CellTables,
    len: int,
) -> bool {
    &&& bytes_equal(m, args, here.starts.buf, there.starts.buf, len)
    &&& bytes_equal(m, args, here.lens.buf, there.lens.buf, len)
    &&& bytes_equal(m, args, here.slots.buf, there.slots.buf, len)
    &&& match (here.window, there.window) {
        (Some(a), Some(b)) => bytes_equal(m, args, a.first.buf, b.first.buf, len),
        _ => true,
    }
}

/// **What was checked in one place holds of a copy**: a record's one block is checked in host
/// memory, and each device reads its own copy of it.
pub proof fn lemma_cells_copied(
    m: Mem,
    args: Args,
    u: BatchPages,
    batch: Batch,
    here: CellTables,
    at: (CellTables, int),
)
    requires
        cells_match(m, args, u, batch, here),
        same_tables_at(here, at.0, at.1),
        blocks_equal(m, args, here, at.0, at.1),
    ensures
        cells_match(m, args, u, batch, at.0),
{
    let (there, len) = at;
    reveal(cells_match);
    reveal(same_tables_at);
    reveal(blocks_equal);
    let n = batch.requests@.len() as int;
    assert(0 <= tokens_before(batch, n)) by {
        if n > 0 {
            lemma_token_in_range(batch, n - 1, n);
        } else {
            batch.lemma_batch();
        }
    }
    assert forall|s: int| 0 <= s <= there.requests implies #[trigger] table_word(
        m,
        args,
        there.starts,
        there.kind,
        s,
    ) == table_word(m, args, here.starts, here.kind, s) by {
        lemma_word_copied(
            m,
            args,
            here.starts,
            there.starts,
            (here.kind, here.requests + 1, len),
            s,
        );
    }
    assert forall|s: int| 0 <= s < there.requests implies #[trigger] table_word(
        m,
        args,
        there.lens,
        there.kind,
        s,
    ) == table_word(m, args, here.lens, here.kind, s) by {
        lemma_word_copied(
            m,
            args,
            here.lens,
            there.lens,
            (here.kind, here.requests as int, len),
            s,
        );
    }
    assert forall|k: int| 0 <= k < there.tokens implies #[trigger] table_word(
        m,
        args,
        there.slots,
        there.slot_kind,
        k,
    ) == table_word(m, args, here.slots, here.slot_kind, k) by {
        lemma_word_copied(
            m,
            args,
            here.slots,
            there.slots,
            (here.slot_kind, here.tokens as int, len),
            k,
        );
    }
    assert forall|s: int| 0 <= s < there.requests implies #[trigger] first_matches(
        m,
        args,
        u,
        there,
        s,
    ) by {
        reveal(first_matches);
        assert(first_matches(m, args, u, here, s));
        if let (Some(a), Some(b)) = (here.window, there.window) {
            lemma_word_copied(m, args, a.first, b.first, (here.kind, here.requests as int, len), s);
        }
    }
    assert forall|s: int| 0 <= s < n implies slots_match(
        m,
        args,
        u,
        batch,
        there,
        s,
        (#[trigger] batch.requests@[s]).count as int,
    ) && request_fits(u, s, batch.requests@[s], there) by {
        assert(slots_match(m, args, u, batch, here, s, batch.requests@[s].count as int)
            && request_fits(u, s, batch.requests@[s], here));
        reveal(slots_match);
        reveal(request_fits);
        lemma_token_in_range(batch, s, n);
    }
}

/// The batch tokens of batched request `s` lie between 0 and those of the first `n` batched
/// requests.
proof fn lemma_token_in_range(batch: Batch, s: int, n: int)
    requires
        0 <= s < n <= batch.requests@.len(),
    ensures
        0 <= tokens_before(batch, s),
        tokens_before(batch, s) + batch.requests@[s].count <= tokens_before(batch, n),
    decreases n,
{
    lemma_next_tokens(batch, n - 1);
    lemma_next_tokens(batch, s);
    if s < n - 1 {
        lemma_token_in_range(batch, s, n - 1);
    } else if s > 0 {
        lemma_token_in_range(batch, s - 1, s);
    }
}

/// Cache row `v` is the cell of no step that the record runs.
#[verifier::opaque]
pub open spec fn no_new_step(u: BatchPages, batch: Batch, cells: int, v: int) -> bool {
    forall|s: int, i: int|
        0 <= s < batch.requests@.len() && 0 <= i < batch.requests@[s].count
            ==> #[trigger] cached_position_of_step(u, s, batch.requests@[s], cells, i) != v
}

/// **A cache row that a checked slot names is a new step's**: so no batch token names one that is
/// no new step's cell.
pub proof fn lemma_slot_is_new(
    m: Mem,
    args: Args,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
    k: int,
    v: int,
)
    requires
        cells_match(m, args, u, batch, t),
        0 <= k < t.tokens,
        table_word(m, args, t.slots, t.slot_kind, k) == Some(v),
        0 <= v,
    ensures
        !no_new_step(u, batch, t.cells as int, v),
{
    reveal(cells_match);
    reveal(no_new_step);
    if k < tokens_before(batch, batch.requests@.len() as int) {
        let s = lemma_request_of_token(batch, batch.requests@.len() as int, k);
        let i = k - tokens_before(batch, s);
        assert(slots_match(m, args, u, batch, t, s, batch.requests@[s].count as int));
        reveal(slots_match);
        assert(table_word(m, args, t.slots, t.slot_kind, tokens_before(batch, s) + i) == Some(
            cached_position_of_step(u, s, batch.requests@[s], t.cells as int, i),
        ));
    }
}

/// Batch token `k` belongs to a batched request.
pub(super) proof fn lemma_request_of_token(batch: Batch, n: int, k: int) -> (s: int)
    requires
        0 <= n <= batch.requests@.len(),
        0 <= k < tokens_before(batch, n),
    ensures
        0 <= s < n,
        tokens_before(batch, s) <= k < tokens_before(batch, s) + batch.requests@[s].count,
    decreases n,
{
    if n > 0 {
        lemma_next_tokens(batch, n - 1);
    } else {
        batch.lemma_batch();
    }
    if k >= tokens_before(batch, n - 1) {
        n - 1
    } else {
        lemma_request_of_token(batch, n - 1, k)
    }
}

} // verus!
