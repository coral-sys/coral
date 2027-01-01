//! **The cache write's `Apart` fact from the record's cells** (`lemma_kv_fact_cells`): no cache row
//! that a batch token writes is one that a batched request reads. It rests on what the two slot
//! facts rest on (`slot_given`: the cells that the record was checked with, and the words that the
//! page table holds), and on one thing more: no new step is in a cell of an older step
//! (`new_steps_apart_from_older`). The allocator's memory is not named.
#[cfg(verus_keep_ghost)]
use {
    super::super::block_table::{page_at, pages_in_table_below},
    super::super::cell_facts::{lemma_request_of_token, lemma_slot_is_new, no_new_step},
    super::super::device_table::buffer_holds_words,
    super::super::{Upload, fact_in},
    super::super::page_words::{PageTables, buffer_word, old_length, table_word},
    super::super::record_states::starts_say,
    super::super::record_cells::{
        CellTables, BatchPages, cells_at, cells_say, lens_say, slot_words_say, words_say,
        lemma_cells_at, lemma_next_tokens, lemma_step_slot, request_fits, tokens_before,
    },
    super::{
        KvApartAt, KvIds, family_defined, first_page, kv_fact, kv_left_family, kv_right_family,
        kv_slots_there, kv_words_there, lemma_kv_left_defined, lemma_kv_right_point,
        lemma_kv_token,
    },
    super::slot_fact::{lemma_request_words, slot_given},
    crate::batch::Batch,
    coral_plan_ir::data::AssertData,
    coral_spec::model::eval::{CodecEnv, Env},
    coral_spec::execution::memory::{
        Args, Mem, Names, ParamId, Point, eval_affine, guards_defined, guards_hold, holds, in_box,
    },
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse,
    vstd::arithmetic::mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
        lemma_mul_nonnegative,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_apart_by_property;
use vstd::prelude::*;

verus! {

/// **No new step of the batch is in the cell of an older step of one of its batched requests**, by
/// the pages that they list. It speaks only of positions in listed pages: a page that has left the
/// front of a list may belong to another request, and a new step may be there.
#[verifier::opaque]
pub open spec fn new_steps_apart_from_older(u: BatchPages, batch: Batch, cells: int) -> bool {
    forall|r: int, y: int|
        0 <= r < batch.requests@.len() && cells * u.first_of(r) <= y < batch.requests@[r].old
            ==> no_new_step(u, batch, cells, #[trigger] old_cell(u, cells, r, y))
}

/// The cache row of position `y` of batched request `r`, in a page that it lists.
// verus-lint: allow(no-new-open-spec): the row a position's cell has in the cache
pub open spec fn old_cell(u: BatchPages, cells: int, r: int, y: int) -> int {
    u.page_at(r, y / cells) * cells + y % cells
}

/// The page tables as the fact's right family reads them, for `rows` batched requests.
spec fn tables_of(ids: KvIds, requests: int) -> PageTables {
    PageTables {
        store: 0,
        block: ids.block,
        lens: ids.lens,
        starts: ids.starts,
        kind: ids.kind,
        rows: requests,
        width: ids.width as int,
    }
}

/// Memory `m` as the end of an upload that sends nothing.
spec fn upload_without_staging(m: Mem, args: Args) -> Upload<'static> {
    Upload {
        params: arbitrary(),
        tables: arbitrary(),
        before: arbitrary(),
        needs_proof: arbitrary(),
        start: Ghost(m),
        end: Ghost(m),
        args: Ghost(args),
    }
}

/// The words that the right family reads are there.
proof fn lemma_right_words(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
)
    requires
        slot_given(m, args, ids, of, words),
        ids.width * of.1.requests@.len() <= words.len(),
    ensures
        kv_words_there(
            upload_without_staging(m, args),
            tables_of(ids, of.1.requests@.len() as int),
            ids.first,
        ),
{
    let (up, t) = (upload_without_staging(m, args), tables_of(ids, of.1.requests@.len() as int));
    reveal(slot_given);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    lemma_cells_at(m, args, of.2);
    assert forall|i: int| 0 <= i < t.rows implies #[trigger] table_word(
        up.end@,
        up.args@,
        t.lens,
        t.kind,
        i,
    ) is Some by {
        assert(table_word(m, args, of.2.lens, of.2.kind, i) is Some);
    }
    assert forall|i: int| 0 <= i <= t.rows implies #[trigger] table_word(
        up.end@,
        up.args@,
        t.starts,
        t.kind,
        i,
    ) is Some by {
        assert(table_word(m, args, of.2.starts, of.2.kind, i) is Some);
    }
    assert forall|i: int| 0 <= i < t.rows implies #[trigger] first_page(
        up.end@,
        up.args@,
        ids.first,
        t.kind,
        i,
    ) is Some by {
        lemma_request_words(m, args, ids, of, words, i);
    }
    assert forall|i: int| 0 <= i < t.width * t.rows implies #[trigger] buffer_word(
        up.end@,
        up.args@,
        t.block,
        t.kind,
        i,
    ) is Some by {
        reveal(buffer_holds_words);
        assert(buffer_word(m, args, ids.block, WordKindData::I32, i) == Some(words[i] as int));
    }
}

/// The old length that the staged words give batched request `r` is the batch's.
proof fn lemma_old_is(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    r: int,
)
    requires
        slot_given(m, args, ids, of, words),
        0 <= r < of.1.requests@.len(),
    ensures
        old_length(upload_without_staging(m, args), tables_of(ids, of.1.requests@.len() as int), r)
            == of.1.requests@[r].old,
{
    reveal(slot_given);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    reveal(starts_say);
    of.1.lemma_batch();
    lemma_cells_at(m, args, of.2);
    reveal(old_length);
    lemma_next_tokens(of.1, r);
    assert(table_word(m, args, of.2.starts, of.2.kind, r) == Some(tokens_before(of.1, r)));
    assert(table_word(m, args, of.2.starts, of.2.kind, r + 1) == Some(tokens_before(of.1, r + 1)));
    assert(table_word(m, args, of.2.lens, of.2.kind, r) == Some(
        of.1.requests@[r].old + of.1.requests@[r].count,
    ));
}

/// Cell `e` of the page that the table has at entry `j` of batched request `r`, which is its page
/// `first + j`, is no new step's cell if its position is before the old length.
proof fn lemma_read_entry(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    at: (int, int, int),
)
    requires
        slot_given(m, args, ids, of, words),
        new_steps_apart_from_older(of.0, of.1, ids.cells as int),
        0 <= at.0 < of.1.requests@.len() && 0 <= at.1 && 0 <= at.2 < ids.cells,
        ids.cells * of.0.first_of(at.0) + ids.cells * at.1 + at.2 < of.1.requests@[at.0].old,
    ensures
        buffer_word(m, args, ids.block, ids.kind, ids.width * at.0 + at.1) matches Some(p)
            && no_new_step(of.0, of.1, ids.cells as int, at.2 + ids.cells * p),
{
    let ((u, batch, t), (r, j, e), c) = (of, at, ids.cells as int);
    // The page's number in the request, which also counts the pages that have left.
    let q = u.first_of(r) + j;
    let y = c * q + e;
    let n = u.units@[r].len() as int;
    reveal(slot_given);
    lemma_mul_nonnegative(c, j);
    lemma_mul_is_distributive_add(c, u.first_of(r), j);
    lemma_mul_is_commutative(c, q);
    lemma_fundamental_div_mod_converse(y, c, q, e);
    assert(j < n) by {
        reveal(cells_say);
        reveal(words_say);
        reveal(lens_say);
        reveal(slot_words_say);
        reveal(request_fits);
        assert(request_fits(u, r, batch.requests@[r], t));
        if n <= j {
            lemma_mul_inequality(u.first_of(r) + n, q, c);
            lemma_mul_is_commutative(c, u.first_of(r) + n);
        }
    }
    assert(page_at(words, ids.width as int, u.units, r, j)) by {
        reveal(cells_say);
        reveal(words_say);
        reveal(lens_say);
        reveal(slot_words_say);
        reveal(pages_in_table_below);
    }
    let w = ids.width * r + j;
    assert(buffer_word(m, args, ids.block, WordKindData::I32, w) == Some(words[w] as int)) by {
        reveal(buffer_holds_words);
    }
    reveal(new_steps_apart_from_older);
    assert(no_new_step(u, batch, c, old_cell(u, c, r, y)));
    assert(u.page_at(r, q) == u.units@[r][j]);
    lemma_mul_is_commutative(c, u.units@[r][j] as int);
}

/// **At a point of the right family where its guard holds, the cache row that is read is no new
/// step's.**
proof fn lemma_right_apart(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    pt: Point,
)
    requires
        slot_given(m, args, ids, of, words),
        new_steps_apart_from_older(of.0, of.1, ids.cells as int),
        ids.cells > 0,
        ids.width * of.1.requests@.len() <= words.len(),
        in_box(args, pt, kv_fact(ids)->Apart_right.rank, kv_fact(ids)->Apart_right.bounds),
    ensures
        guards_defined(m, args, pt, kv_fact(ids)->Apart_right.guards),
        guards_hold(m, args, pt, kv_fact(ids)->Apart_right.guards) ==> (eval_affine(
            m,
            args,
            pt,
            kv_fact(ids)->Apart_right.value,
        ) matches Some(v) && no_new_step(of.0, of.1, ids.cells as int, v)),
{
    let (up, t, c) = (
        upload_without_staging(m, args),
        tables_of(ids, of.1.requests@.len() as int),
        ids.cells as int,
    );
    let reqs = ParamId(ids.reqs.0 as nat);
    let f = kv_fact(ids)->Apart_right;
    assert(kv_right_family(t, reqs, c, ids.first) == f);
    lemma_right_words(m, args, ids, of, words);
    assert(args.ints.contains_key(reqs) && args.ints[reqs] == t.rows) by {
        reveal(slot_given);
    }
    lemma_kv_right_point(c, up, t, reqs, ids.first, pt);
    let (r, j, e) = (pt[0], pt[1], pt[2]);
    lemma_old_is(m, args, ids, of, words, r);
    lemma_request_words(m, args, ids, of, words, r);
    assert(f.guards.len() == 1);
    if guards_hold(m, args, pt, f.guards) {
        assert(eval_affine(m, args, pt, f.guards[0]) is Some);
        lemma_read_entry(m, args, ids, of, words, (r, j, e));
    }
}

/// The slot word of each live batch token is there.
proof fn lemma_slots(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    k: int,
)
    requires
        slot_given(m, args, ids, of, words),
        0 <= k < of.2.tokens,
    ensures
        table_word(m, args, ids.slots, ids.slot_kind, k) is Some,
        table_word(m, args, of.2.slots, of.2.slot_kind, k) == table_word(
            m,
            args,
            ids.slots,
            ids.slot_kind,
            k,
        ),
{
    let (u, batch, t) = of;
    reveal(slot_given);
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    lemma_cells_at(m, args, t);
    if k < tokens_before(batch, batch.requests@.len() as int) {
        let s = lemma_request_of_token(batch, batch.requests@.len() as int, k);
        lemma_step_slot(m, args, u, batch, t, (s, k - tokens_before(batch, s)));
    } else {
        assert(table_word(m, args, t.slots, t.slot_kind, k) == Some(-1int));
    }
}

/// **At a point of the left family where its guard holds, the cache row that is written is a new
/// step's.**
proof fn lemma_left_new(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    pt: Point,
)
    requires
        slot_given(m, args, ids, of, words),
        args.ints[ParamId(ids.token_count_param.0 as nat)] <= of.2.tokens,
        in_box(args, pt, kv_fact(ids)->Apart_left.rank, kv_fact(ids)->Apart_left.bounds),
        guards_hold(m, args, pt, kv_fact(ids)->Apart_left.guards),
        eval_affine(m, args, pt, kv_fact(ids)->Apart_left.value) is Some,
    ensures
        !no_new_step(
            of.0,
            of.1,
            ids.cells as int,
            eval_affine(m, args, pt, kv_fact(ids)->Apart_left.value)->Some_0,
        ),
{
    let f = kv_fact(ids)->Apart_left;
    let v = eval_affine(m, args, pt, f.value)->Some_0;
    assert(pt =~= seq![pt[0]]);
    assert(args.ints.contains_key(ParamId(ids.token_count_param.0 as nat))) by {
        reveal(slot_given);
    }
    lemma_kv_token(m, args, ids, pt[0], v);
    lemma_slots(m, args, ids, of, words, pt[0]);
    assert(v >= 0) by {
        assert(f.guards.len() == 1 && f.guards[0] == f.value);
    }
    reveal(slot_given);
    lemma_slot_is_new(m, args, of.0, of.1, of.2, pt[0], v);
}

/// **The cache write's `Apart` fact holds if the record's cells were checked and the GPU holds the
/// page table's words**, and no new step is in a cell of an older one. The number of live batch
/// tokens is within the slots that were checked, and the table has a row for each batched request.
pub proof fn lemma_kv_fact_cells(
    m: Mem,
    args: Args,
    ids: KvIds,
    of: (BatchPages, Batch, CellTables),
    words: Seq<u32>,
    fact: AssertData,
)
    requires
        fact.den() == kv_fact(ids),
        slot_given(m, args, ids, of, words),
        new_steps_apart_from_older(of.0, of.1, ids.cells as int),
        args.ints[ParamId(ids.token_count_param.0 as nat)] <= of.2.tokens,
        ids.width * of.1.requests@.len() <= words.len(),
    ensures
        fact_in(m, args, fact),
{
    let a = kv_fact(ids);
    let (l, r) = (a->Apart_left, a->Apart_right);
    let p = |v: int| !no_new_step(of.0, of.1, ids.cells as int, v);
    assert(ids.cells > 0) by {
        reveal(slot_given);
        reveal(cells_say);
        reveal(words_say);
        reveal(lens_say);
        reveal(slot_words_say);
    }
    let up = upload_without_staging(m, args);
    let at = KvApartAt {
        t: tables_of(ids, 0),
        slots: ids.slots,
        slot_kind: ids.slot_kind,
        token_count_param: ParamId(ids.token_count_param.0 as nat),
        reqs: ParamId(ids.reqs.0 as nat),
    };
    assert(kv_left_family(at) == l);
    assert(kv_slots_there(up, at)) by {
        reveal(slot_given);
        assert forall|i: int|
            0 <= i < args.ints[at.token_count_param] implies #[trigger] table_word(
            up.end@,
            up.args@,
            at.slots,
            at.slot_kind,
            i,
        ) is Some by {
            lemma_slots(m, args, ids, of, words, i);
        }
    }
    lemma_kv_left_defined(up, at);
    reveal(family_defined);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, l.rank, l.bounds) && guards_hold(m, args, pt, l.guards) implies p(
        eval_affine(m, args, pt, l.value)->Some_0,
    ) by {
        lemma_left_new(m, args, ids, of, words, pt);
    }
    assert forall|pt: Point| #[trigger] in_box(args, pt, r.rank, r.bounds) implies guards_defined(
        m,
        args,
        pt,
        r.guards,
    ) && (guards_hold(m, args, pt, r.guards) ==> eval_affine(m, args, pt, r.value) is Some && !p(
        eval_affine(m, args, pt, r.value)->Some_0,
    )) by {
        lemma_right_apart(m, args, ids, of, words, pt);
    }
    reveal(fact_in);
    assert forall|cx: CodecEnv, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, fact.den(), env) by {
        lemma_apart_by_property(cx, m, args, names, a, env, p);
    }
}

} // verus!
