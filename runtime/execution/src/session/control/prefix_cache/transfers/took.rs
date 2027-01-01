//! **What a restore adds to the list of what records took** (`copy_was_restored`): one entry, which
//! is the row of the request with the restored steps, after entries that have no row. The earlier
//! list is unchanged. If a page was restored, the row says all of it (`lemma_row_of_page`): whose
//! steps, which of them are the page's own, and in which place on the GPU they are.
//!
//! These wrong servers are refused: one that files a record one index off, so that a later reader
//! finds the page under another record's number; one that restores a page with the steps of the
//! page after it; one whose page is not in the place that the move named; and one whose row lists
//! the request slot's pages in a store of which the copy brought nothing, so that a later reader
//! takes that store's page for this record's.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::super::{page_restore::page_came, sources::has_new};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::unit_restore::{
    number_at, unit_key, unit_named, InvocationHeader, UnitStore,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::CopyAt;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cell_log::{page_listed, takes},
    origins::{padded, StoreCell, InvocationCellUse},
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_fundamental_div_mod, mul::lemma_mul_is_commutative};

verus! {

/// How many steps of its token sequence the request slot had in store `g` before the copy.
// verus-lint: allow(no-new-open-spec): one number of the pools
pub open spec fn had_in(x: RequestSlotPages, q: int, g: int) -> int {
    x.filled(g, q)
}

/// **What the copy `c` took**, given the pages `x` before it: the one row whose steps were
/// restored. It lists the request slot's pages in the store that got one, and none in any other. If
/// only the state is restored, it lists no page and has no new step.
// verus-lint: allow(no-new-open-spec): one entry by its row
pub open spec fn restore_record_accesses(
    x: RequestSlotPages,
    c: RestoreContents,
) -> InvocationCellUse {
    takes(seq![x.request_of_copy(c.request_slot, c.pages, c.text, c.steps)], x.sizes()).copied()
}

/// **Entry `record - 1` of the list is that row**, the earlier entries are unchanged, and those
/// between have no row. `record`: the pools' number, which is one more than the path's own.
pub proof fn lemma_list_longer<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
)
    requires
        copy_was_restored(old, now, c, record),
    ensures
        now.taken().len() == record && old.taken().len() < record && old.taken().is_prefix_of(
            now.taken(),
        ),
        forall|i: int|
            old.taken().len() <= i < record - 1 ==> (#[trigger] now.taken()[i]).requests.len() == 0,
        now.taken()[record - 1] == restore_record_accesses(old.pages(), c),
{
    reveal(copy_was_restored);
    reveal(RequestSlotPages::restore_logged);
    let (a, b, t) = (old.taken(), now.taken(), restore_record_accesses(old.pages(), c));
    assert(b == padded(a, record - 1, t.cells).push(t));
    assert(a =~= b.take(a.len() as int));
}

/// The copy restores one whole page of store `g` for a request slot. The request slot then has its
/// steps in that store up to the end of the page, and their number fits a `usize`.
// verus-lint: allow(no-new-open-spec): a few numbers
pub open spec fn restore_fills_page(x: RequestSlotPages, c: RestoreContents, g: int) -> bool {
    &&& 0 <= c.request_slot < x.stores().request_slot_holders().len() && 0 <= g < c.pages@.len()
        && g < x.sizes().len() && c.pages@[g].len() == 1
    &&& 0 < x.sizes()[g] && c.steps == had_in(x, c.request_slot, g) + x.sizes()[g] <= usize::MAX
}

/// **What was restored is one page of the store `c.of` and nothing of any other, or the state
/// alone**, after the last step that the request slot has.
#[verifier::opaque]
pub open spec fn restore_fills_only_item(x: RequestSlotPages, c: RestoreContents) -> bool {
    &&& c.pages@.len() == x.stores().count() == x.sizes().len() && forall|g: int|
        0 <= g < c.pages@.len() ==> (#[trigger] c.pages@[g]).len() == if c.page_store == Some(g) {
            1int
        } else {
            0
        }
    &&& match c.page_store {
        Some(g) => restore_fills_page(x, c, g) && c.recurrent_state is None,
        None => c.recurrent_state is Some && c.steps == x.chain(c.request_slot).len(),
    }
}

/// The pools say that something was restored in a store exactly if that store is `c.of`.
pub(super) proof fn lemma_comes_in(x: RequestSlotPages, c: RestoreContents)
    requires
        restore_fills_only_item(x, c),
    ensures
        forall|e: int| #[trigger]
            RequestSlotPages::store_gets_page(c.pages, e) <==> c.page_store == Some(e),
        x.filled_before_copy(c.request_slot, c.pages) == match c.page_store {
            Some(g) => had_in(x, c.request_slot, g),
            None => x.chain(c.request_slot).len() as int,
        },
{
    x.lemma_had(c.request_slot, c.pages);
    reveal(restore_fills_only_item);
    assert forall|e: int| #[trigger]
        RequestSlotPages::store_gets_page(c.pages, e) <==> c.page_store == Some(e) by {
        if 0 <= e < c.pages@.len() {
            assert(c.pages@[e].len() == if c.page_store == Some(e) {
                1int
            } else {
                0
            });
        }
    }
    if let Some(g) = c.page_store {
        assert(RequestSlotPages::store_gets_page(c.pages, g));
    }
}

/// **The row of a restore of one page of store `g`**: the request's steps up to the end of page
/// `p`, of which those before the page are older ones. The row has the page in the place that the
/// move names (`page_restore`). It lists no page in any other store, so no reader finds there
/// something that this record did not write.
pub proof fn lemma_row_of_page<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
    g: int,
)
    requires
        copy_was_restored(old, now, c, record) && c.page_store == Some(g),
    ensures
        restore_fills_page(old.pages(), c, g),
        ({
            let (x, t) = (old.pages(), restore_record_accesses(old.pages(), c));
            let (size, p) = (
                x.sizes()[g] as int,
                had_in(x, c.request_slot, g) / (x.sizes()[g] as int),
            );
            &&& 0 <= p && had_in(x, c.request_slot, g) == p * size && t.requests.len() == 1 && (
            t.cells)(g) == size
            &&& t.requests[0].old == p * size && t.requests[0].chain.len() == p * size + size
                && t.requests[0].chain == c.text.take(c.steps)
            &&& (t.unit)(g, 0, p) == x.page_restore(
                c.request_slot,
                c.pages,
                g,
                0,
            ).device_place as int
            &&& forall|e: int, k: int| e != g ==> #[trigger] (t.unit)(e, 0, k) == -1
        }),
{
    let (x, t) = (old.pages(), restore_record_accesses(old.pages(), c));
    let (had, size) = (had_in(x, c.request_slot, g), x.sizes()[g] as int);
    let p = had / size;
    let request = x.request_of_copy(c.request_slot, c.pages, c.text, c.steps);
    let requests = seq![request];
    reveal(copy_was_restored);
    reveal(EngineHandle::goes_on_to);
    lemma_comes_in(x, c);
    reveal(restore_fills_only_item);
    reveal(RequestSlotPages::places_for);
    reveal(RequestSlotPages::lists_all);
    assert(x.lists_all(c.request_slot, c.pages, c.steps, g));
    // The page comes after those that the request slot's list no longer has, so its index is not
    // below 0.
    assert(had == p * size && 0 <= p) by {
        lemma_fundamental_div_mod(had, size);
        lemma_mul_is_commutative(size, p);
    }
    assert(requests.len() == 1 && requests[0] == request);
    assert(RequestSlotPages::store_gets_page(c.pages, g));
    assert(request.stores[g].list == x.stores().store(g).list(c.request_slot)
        && request.stores[g].first == x.first(g, c.request_slot));
    assert(page_listed(requests, x.sizes(), g, 0, p) == x.stores().store(g).list(c.request_slot)[p
        - x.first(g, c.request_slot)] as int);
    assert forall|e: int, k: int| e != g implies #[trigger] (t.unit)(e, 0, k) == -1 by {
        assert(!RequestSlotPages::store_gets_page(c.pages, e));
        assert(0 <= e < x.sizes().len() ==> request.stores[e].list.len() == 0);
    }
}

/// **That page is the only move**, into its own store.
pub proof fn lemma_move_of_page<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
    g: int,
)
    requires
        copy_was_restored(old, now, c, record) && c.page_store == Some(g),
    ensures
        c.moves.len() > 0 && forall|j: int|
            0 <= j < c.moves.len() ==> #[trigger] c.moves[j] == old.pages().page_restore(
                c.request_slot,
                c.pages,
                g,
                0,
            ),
{
    let x = old.pages();
    reveal(copy_was_restored);
    reveal(restore_fills_only_item);
    reveal(RequestSlotPages::restores_pages);
    reveal(RequestSlotPages::one_back);
    assert(c.pages@[g].len() == 1);
    assert(c.moves.contains(x.page_restore(c.request_slot, c.pages, g, 0)));
    assert forall|j: int| 0 <= j < c.moves.len() implies #[trigger] c.moves[j] == x.page_restore(
        c.request_slot,
        c.pages,
        g,
        0,
    ) by {
        assert(x.one_back(c.host_pools, c.request_slot, c.pages, c.moves[j]));
        let (e, i) = choose|e: int, i: int|
            0 <= e < c.pages@.len() && 0 <= i < c.pages@[e].len() && c.moves[j]
                == #[trigger] x.page_restore(c.request_slot, c.pages, e, i);
        assert(c.pages@[e].len() == if c.page_store == Some(e) {
            1int
        } else {
            0
        });
    }
}

/// **A state that is restored alone is the only move.**
pub proof fn lemma_move_of_state<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
)
    requires
        copy_was_restored(old, now, c, record) && c.page_store is None,
    ensures
        c.recurrent_state is Some && c.moves.len() == 1 && c.moves[0].host_place
            == c.recurrent_state->0 && c.steps == old.pages().chain(c.request_slot).len(),
{
    let x = old.pages();
    reveal(copy_was_restored);
    reveal(restore_fills_only_item);
    reveal(RequestSlotPages::restores_pages);
    reveal(RequestSlotPages::one_back);
    let rest = c.moves.drop_last();
    if c.moves.len() > 1 {
        assert(x.one_back(c.host_pools, c.request_slot, c.pages, rest[0]));
        let (e, i) = choose|e: int, i: int|
            0 <= e < c.pages@.len() && 0 <= i < c.pages@[e].len() && rest[0]
                == #[trigger] x.page_restore(c.request_slot, c.pages, e, i);
        assert(c.pages@[e].len() == 0);
        assert(false);
    }
}

/// **The record itself says what the copy brings**: its numbers `k` name the place of the one
/// restored page, in the store `u`, and it names there the steps after those that the request had
/// in that store.
#[verifier::opaque]
pub open spec fn record_names_page(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    x: RequestSlotPages,
    c: RestoreContents,
) -> bool {
    &&& c.page_store == Some(u.store) && restore_fills_page(x, c, u.store) && u.cells
        == x.sizes()[u.store] && unit_named(st, u, k)
    &&& number_at(st, k.device_unit) == x.page_restore(
        c.request_slot,
        c.pages,
        u.store,
        0,
    ).device_place as int
    &&& forall|i: int|
        0 <= i < u.cells ==> st.names[#[trigger] unit_key(st, k, i)] == c.text[had_in(
            x,
            c.request_slot,
            u.store,
        ) + i]
}

/// **So the page was restored** (`page_restore::page_came`): the entry of the list that the record
/// took is the row of that page.
pub proof fn lemma_page_came<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
)
    requires
        copy_was_restored(old, now, c, record) && record_names_page(st, u, k, old.pages(), c),
    ensures
        page_came(
            st,
            u,
            k,
            now.taken()[record - 1],
            had_in(old.pages(), c.request_slot, u.store) / u.cells,
        ),
{
    let had = had_in(old.pages(), c.request_slot, u.store);
    reveal(record_names_page);
    reveal(page_came);
    lemma_list_longer(old, now, c, record);
    lemma_row_of_page(old, now, c, record, u.store);
    let (p, t) = (had / u.cells, now.taken()[record - 1]);
    assert(had == p * u.cells);
    // The record's names are the steps of the token sequence after what the request slot had, and
    // so are the row's.
    assert(c.steps <= c.text.len()) by {
        reveal(copy_was_restored);
        reveal(EngineHandle::goes_on_to);
    }
    assert forall|i: int| 0 <= i < u.cells implies st.names[#[trigger] unit_key(st, k, i)]
        == t.requests[0].chain[p * u.cells + i] by {
        assert(c.text.take(c.steps)[had + i] == c.text[had + i]);
    }
}

/// The row has a new step in store `g` only if the copy brings a page of that store.
pub proof fn lemma_new_of_row<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
    g: int,
)
    requires
        copy_was_restored(old, now, c, record),
    ensures
        has_new(now.taken()[record - 1], g) ==> c.page_store == Some(g),
{
    lemma_list_longer(old, now, c, record);
    let (x, t) = (old.pages(), now.taken()[record - 1]);
    if has_new(t, g) {
        reveal(has_new);
        let (s, i, at) = choose|s: int, i: int, at: StoreCell|
            t.is_new_step(s, i) && at.store == g && #[trigger] t.lies(s, i, at);
        let request = x.request_of_copy(c.request_slot, c.pages, c.text, c.steps);
        reveal(copy_was_restored);
        reveal(EngineHandle::goes_on_to);
        lemma_comes_in(x, c);
        reveal(restore_fills_only_item);
        assert(seq![request][0] == request);
        if c.page_store != Some(g) {
            // The row lists no page there.
            assert(!RequestSlotPages::store_gets_page(c.pages, g));
            assert(0 <= g < x.sizes().len() ==> request.stores[g].list.len() == 0);
            assert(false);
        }
    }
}

/// A restore whose row is one index off is refused.
proof fn lemma_filed_off_refused<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
)
    requires
        now.taken().len() == record + 1,
    ensures
        !copy_was_restored(old, now, c, record),
{
    if copy_was_restored(old, now, c, record) {
        lemma_list_longer(old, now, c, record);
    }
}

} // verus!
