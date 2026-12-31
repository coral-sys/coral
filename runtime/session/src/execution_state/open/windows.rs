//! **What a store whose old pages leave a request is asked at the start**, as lemmas for its check.
use super::*;

verus! {

/// A store that has no window in the engine, wherever it is listed, is read back to the first step
/// if any step reads it.
pub(super) proof fn lemma_all_kept<O: OpList, R: StepRule<O>>(h: EngineHandle<O, R>, store: usize)
    requires
        h.inv(),
        forall|x: int|
            0 <= x < h.chain_stores().len() && (#[trigger] h.chain_stores()[x]).store.0 == store
                ==> h.chain_stores()[x].window is None,
    ensures
        reads_store(h.steps().schema(), store as int) ==> reads_from_request_start(
            h.steps().schema(),
            StoreId(store as u32),
        ),
{
    let g = h.steps().schema();
    h.lemma_stores_read();
    if reads_store(g, store as int) {
        let i = choose|i: int|
            0 <= i < g.windows@.len() && (#[trigger] g.windows@[i]).store.0 == store;
        let x = choose|x: int|
            0 <= x < h.chain_stores().len() && (#[trigger] h.chain_stores()[x]).store
                == g.windows@[i].store;
        assert(h.chain_stores()[x].window is None);
        assert(h.chain_stores()[x].store == StoreId(store as u32));
    }
}

/// A store is kept as `retention_windows_valid` asks, if its window in the engine is at most `back`
/// steps and it has room for one request that keeps so many. `at`: its index in the engine's list.
pub(super) proof fn lemma_retention_window_valid<O: OpList, R: StepRule<O>, U>(
    h: EngineHandle<O, R>,
    shapes: Seq<StoreShape>,
    plans: Seq<PlanOpened<U>>,
    t: int,
    at: usize,
    back: u32,
)
    requires
        h.inv() && at < h.chain_stores().len() && h.chain_stores()[at as int].store.0 == t
            && shapes[t].table == Some(at),
        h.chain_stores()[at as int].window matches Some(w) && w <= back,
        one_fits(shapes[t], back as int),
        forall|q: int|
            0 <= q < plans.len() ==> plan_cells_match_kind(
                h.chain_stores(),
                shapes,
                #[trigger] plans[q],
            ),
    ensures
        retention_window_valid(h.steps().schema(), shapes, t, back, plans),
{
    let g = h.steps().schema();
    assert(reads_back(g, t, back)) by {
        h.lemma_windows();
        assert forall|i: int|
            0 <= i < g.windows@.len() && (#[trigger] g.windows@[i]).store.0 == t implies (
        g.windows@[i].hi matches Some(hi) && hi <= back) by {
            assert(g.windows@[i].store == h.chain_stores()[at as int].store);
        }
    }
    assert forall|q: int| 0 <= q < plans.len() implies states_first_listed_page(
        #[trigger] plans[q],
        at as int,
    ) by {
        reveal(plan_cells_match_stores);
        reveal(pass_cells_match_store);
        assert(plan_cells_match_kind(h.chain_stores(), shapes, plans[q]));
        let cells = plans[q].spec_table_places().cells@;
        if cells.len() > 0 {
            assert(cells[0].at.window is None || !(
            plans[q].spec_plan_invocation_kind() is Proposes));
        }
    }
}

/// One store further: store `t` is said to keep all, and does.
pub(super) proof fn lemma_windows_whole<U>(
    g: StepSchema,
    of: (Seq<StoreShape>, Seq<Option<u32>>, Seq<PlanOpened<U>>),
    wide: u32,
    first: Option<usize>,
    t: int,
)
    requires
        windows_seen(g, of, wide, first, t) && 0 <= t < of.1.len() && of.1[t] is None,
        reads_store(g, t) ==> reads_from_request_start(g, StoreId(t as u32)),
    ensures
        windows_seen(g, of, wide, first, t + 1),
{
    reveal(windows_seen);
    assert(declared_retention(of.1, t) is None);
}

/// One store further: store `t` is said to keep its last `back` steps, keeps enough by it, and is
/// said to keep as many as the ones before it.
pub(super) proof fn lemma_windows_last<U>(
    g: StepSchema,
    of: (Seq<StoreShape>, Seq<Option<u32>>, Seq<PlanOpened<U>>),
    wide: u32,
    first: (Option<usize>, Option<usize>),
    t: int,
    back: u32,
)
    requires
        windows_seen(g, of, wide, first.0, t) && 0 <= t < of.1.len() && of.1[t] == Some(back),
        retention_window_valid(g, of.0, t, back, of.2) && row_fits(
            of.0[t],
            back as int,
            wide as int,
        ),
        first.0 matches Some(f) ==> first.1 == first.0 && of.1[f as int] == Some(back)
            && of.0[f as int].cells == of.0[t].cells,
        first.0 is None ==> (first.1 matches Some(f) && f == t),
    ensures
        windows_seen(g, of, wide, first.1, t + 1),
{
    reveal(windows_seen);
    assert(declared_retention(of.1, t) == Some(back));
}

/// What `windows_seen` says once all stores were seen.
pub(super) proof fn lemma_windows_all<U>(
    g: StepSchema,
    of: (Seq<StoreShape>, Seq<Option<u32>>, Seq<PlanOpened<U>>),
    wide: u32,
    first: Option<usize>,
)
    requires
        windows_seen(g, of, wide, first, of.1.len() as int) && of.1.len() <= of.0.len(),
    ensures
        retention_windows_valid(g, of.0, of.1, of.2),
        forall|t: int|
            0 <= t < of.0.len() ==> (#[trigger] declared_retention(of.1, t) matches Some(back)
                ==> row_fits(of.0[t], back as int, wide as int)),
{
    reveal(windows_seen);
    reveal(retention_windows_valid);
}

} // verus!
