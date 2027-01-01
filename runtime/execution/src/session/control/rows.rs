//! What a record is asked to run: the link of each batched request, and the numbers that its steps
//! get (`numbers_next`). Computing them changes nothing, so a refused record leaves no trace.
#[cfg(verus_keep_ghost)]
use super::StepHandle;
use super::{
    EngineHandle, StepsToLink, OpList, StepSchema, StepRule, StepWindow, StoreId, StoreShape,
    LinkInputs, CallRefusal,
};
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::ids::asked_shapes;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_input_edge, new_steps, same_place, shape_ok};
#[cfg(verus_keep_ghost)]
use super::Lineage;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, StepId};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::{LeafDependence, LinksV};
use coral_graph_ir::ids::NodeIx;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Depth;
use coral_runtime_plugin::plugin::step_rule::Depths;
use coral_runtime_plugin::plugin::tensor::TensorData;
use coral_runtime_plugin::plugin::Request;
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::number_told;
use vstd::prelude::*;
#[cfg(test)]
mod tests;
pub mod leaf_row;

/// Which step a request's new steps go on from, in a module of its own for the lint that it needs.
mod which_step {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::*;

    verus! {

/// **Which step a request's new steps go on from.** The decode rule has an edge from a step to the
/// one before it, and an edge along the request's chain. Mostly they are one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepBefore {
    /// The two edges are one: the last step of the request's chain so far.
    Shared,
    /// They are two. This is the number of the parent of the new steps on the edge to the step
    /// before; `None`: they have none, as the first round of a request.
    Separate(Option<usize>),
}

} // verus!
}
pub use which_step::StepBefore;

verus! {

/// One request's part of an invocation.
pub struct InvocationPart<'t> {
    /// Its index in the batch and in the block tables. The policy chooses it, below the plan's
    /// number of requests, and no other request of the record has it.
    pub batch_index: u32,
    /// The steps that it adds and runs. They are linked when the record is accepted, not before, so
    /// every step of the run is in a record.
    pub link: StepsToLink<'t>,
}

/// The steps of a batched request, by number.
pub struct BatchedRequestSteps {
    /// The request.
    pub req: ReqId,
    /// The first step's number; the others follow it.
    pub first: usize,
    /// How many.
    pub count: u32,
    /// How many steps the chain has before the first one.
    pub previous_step_count: u32,
    /// The number of the last step before the first one, if there is one.
    pub before: Option<u64>,
    /// Which step they go on from on the edge between records: `before` again, or, where the rule
    /// has an edge of its own for it, the request's last round.
    pub step_before: StepBefore,
}

/// A store whose cells hold a whole chain, one cell per step.
pub struct ChainStore {
    /// The store.
    pub store: StoreId,
    /// The number of cells per unit.
    pub size: u32,
    /// The number of units.
    pub units: u32,
    /// How many of the first units are reserved and never given to a request.
    pub reserved_pages: u32,
    /// The maximum number of units that a row of its block table lists.
    pub width: usize,
    /// How many steps back the graph's steps read it, including the reading step. `None`: one of
    /// them reads back to the first step.
    pub window: Option<u32>,
    /// Whether the passes of plans that only propose keep their positions here.
    pub pass_rows: bool,
}

/// The larger of two windows. `None`: one of them has no end.
// verus-lint: allow(no-new-open-spec): the larger of two windows
pub open spec fn farther_window(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(
            if x < y {
                y
            } else {
                x
            },
        ),
        _ => None,
    }
}

/// `farther_window`.
fn farther(a: Option<u32>, b: Option<u32>) -> (r: Option<u32>)
    ensures
        r == farther_window(a, b),
{
    match (a, b) {
        (Some(x), Some(y)) => Some(
            if x < y {
                y
            } else {
                x
            },
        ),
        _ => None,
    }
}

/// How far back the first `n` windows of `g` read `store`: 0 if none reads it, `None` if one reads
/// back to the first step.
pub closed spec fn window_upto(g: StepSchema, n: int, store: StoreId) -> Option<u32>
    decreases n,
{
    if n <= 0 {
        Some(0)
    } else if g.windows@[n - 1].store == store {
        farther_window(window_upto(g, n - 1, store), g.windows@[n - 1].hi)
    } else {
        window_upto(g, n - 1, store)
    }
}

/// Each of the first `n` windows that reads the store reads at most that far back.
proof fn lemma_window_covers(g: StepSchema, n: int, store: StoreId, i: int)
    requires
        0 <= i < n,
        g.windows@[i].store == store,
    ensures
        window_upto(g, n, store) matches Some(w) ==> (g.windows@[i].hi matches Some(hi) && hi <= w),
    decreases n,
{
    if i < n - 1 {
        lemma_window_covers(g, n - 1, store, i);
    }
}

/// Some step of `g` reads `store` back to the first step of a request. So no page of it ever falls
/// out of what is still read.
// verus-lint: allow(no-new-open-spec): what a session promises of a store that keeps every page, read as stated
#[verifier::opaque]
pub open spec fn reads_from_request_start(g: StepSchema, store: StoreId) -> bool {
    exists|i: int|
        0 <= i < g.windows@.len() && (#[trigger] g.windows@[i]).store == store
            && g.windows@[i].hi is None
}

/// If the first `n` windows read a store without an end, one of them reads it back to the first
/// step.
proof fn lemma_window_open(g: StepSchema, n: int, store: StoreId)
    requires
        0 <= n <= g.windows@.len() && window_upto(g, n, store) is None,
    ensures
        reads_from_request_start(g, store),
    decreases n,
{
    reveal(reads_from_request_start);
    if n > 0 && !(g.windows@[n - 1].store == store && g.windows@[n - 1].hi is None) {
        lemma_window_open(g, n - 1, store);
    }
}

/// **Every store that the schema reads is listed, and one without a window is read back to the
/// first step.**
pub(crate) proof fn lemma_stores_read(
    stores: Seq<ChainStore>,
    g: StepSchema,
    shapes: Seq<(nat, nat)>,
)
    requires
        has_stores(stores, g) && only_stores(stores, g, shapes, g.windows@.len() as int),
    ensures
        forall|i: int|
            0 <= i < g.windows@.len() ==> exists|k: int|
                0 <= k < stores.len() && (#[trigger] stores[k]).store == (
                #[trigger] g.windows@[i]).store,
        forall|k: int|
            0 <= k < stores.len() && (#[trigger] stores[k]).window is None
                ==> reads_from_request_start(g, stores[k].store),
{
    reveal(has_stores);
    reveal(only_stores);
    assert forall|i: int| 0 <= i < g.windows@.len() implies exists|k: int|
        0 <= k < stores.len() && (#[trigger] stores[k]).store == (
        #[trigger] g.windows@[i]).store by {
        assert(store_in(stores, g.windows@[i].store));
    }
    assert forall|k: int|
        0 <= k < stores.len() && (
        #[trigger] stores[k]).window is None implies reads_from_request_start(
        g,
        stores[k].store,
    ) by {
        lemma_window_open(g, g.windows@.len() as int, stores[k].store);
    }
}

/// **What a listed store's window says about the schema**: no read of the store goes farther back.
/// A store without a window is read back to the first step.
pub(crate) proof fn lemma_store_windows(
    stores: Seq<ChainStore>,
    g: StepSchema,
    shapes: Seq<(nat, nat)>,
)
    requires
        only_stores(stores, g, shapes, g.windows@.len() as int),
    ensures
        forall|j: int, i: int|
            0 <= j < stores.len() && 0 <= i < g.windows@.len() && (#[trigger] g.windows@[i]).store
                == stores[j].store ==> ((#[trigger] stores[j]).window matches Some(w) ==> (
            g.windows@[i].hi matches Some(hi) && hi <= w)),
{
    reveal(only_stores);
    assert forall|j: int, i: int|
        0 <= j < stores.len() && 0 <= i < g.windows@.len() && (#[trigger] g.windows@[i]).store
            == stores[j].store implies ((#[trigger] stores[j]).window matches Some(w) ==> (
    g.windows@[i].hi matches Some(hi) && hi <= w)) by {
        lemma_window_covers(g, g.windows@.len() as int, stores[j].store, i);
    }
}

/// If none of the first `n` windows reads the store, its window is 0.
proof fn lemma_no_window(g: StepSchema, n: int, store: StoreId)
    requires
        forall|x: int| 0 <= x < n ==> (#[trigger] g.windows@[x]).store != store,
    ensures
        window_upto(g, n, store) == Some(0u32),
    decreases n,
{
    if n > 0 {
        lemma_no_window(g, n - 1, store);
    }
}

/// A store that is not listed is read by none of the first `n` windows, if all their stores are
/// listed.
proof fn lemma_unlisted(stores: Seq<ChainStore>, g: StepSchema, n: int, store: StoreId)
    requires
        forall|x: int| 0 <= x < n ==> store_in(stores, (#[trigger] g.windows@[x]).store),
        forall|k: int| 0 <= k < stores.len() ==> (#[trigger] stores[k]).store.0 != store.0,
    ensures
        window_upto(g, n, store) == Some(0u32),
{
    assert forall|x: int| 0 <= x < n implies (#[trigger] g.windows@[x]).store != store by {
        assert(store_in(stores, g.windows@[x].store));
        let k = choose|k: int|
            0 <= k < stores.len() && (#[trigger] stores[k]).store == g.windows@[x].store;
        assert(stores[k].store.0 != store.0);
    }
    lemma_no_window(g, n, store);
}

/// Every cross-step input of the schema reads along the input edge. The cells of a batched request
/// are checked for its whole chain along that edge, so they hold what such an input reads, however
/// far back it goes. A store that is read along another edge is not checked for what its readers
/// need.
// verus-lint: allow(no-new-open-spec): what a record's submission rests on; the session reads it
#[verifier::opaque]
pub open spec fn reads_input_chains(g: StepSchema) -> bool {
    forall|i: int| 0 <= i < g.windows@.len() ==> (#[trigger] g.windows@[i]).edge == g.input
}

/// `stores` has every store that a cross-step input reads.
#[verifier::opaque]
pub closed spec fn has_stores(stores: Seq<ChainStore>, g: StepSchema) -> bool {
    forall|i: int| 0 <= i < g.windows@.len() ==> store_in(stores, (#[trigger] g.windows@[i]).store)
}

/// Every store in `stores` is read by one of the first `n` windows of `g`. Each has the number of
/// cells per unit that `shapes` gives, and records how far back those windows read it.
#[verifier::opaque]
pub closed spec fn only_stores(
    stores: Seq<ChainStore>,
    g: StepSchema,
    shapes: Seq<(nat, nat)>,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < stores.len() ==> {
            &&& window_reads(g, n, (#[trigger] stores[i]).store)
            &&& stores[i].store.0 < shapes.len() && stores[i].size
                == shapes[stores[i].store.0 as int].1 && stores[i].units
                == shapes[stores[i].store.0 as int].0
            &&& stores[i].window == window_upto(g, n, stores[i].store)
        }
}

/// One of the first `n` windows of `g` reads `store`.
spec fn window_reads(g: StepSchema, n: int, store: StoreId) -> bool {
    exists|x: int| 0 <= x < n && x < g.windows@.len() && (#[trigger] g.windows@[x]).store == store
}

/// The store of the next window is listed, at index `j`: either it was there, and is read as far
/// back as before or farther, or it was added at the end.
proof fn lemma_only_next(
    a: Seq<ChainStore>,
    b: Seq<ChainStore>,
    g: StepSchema,
    shapes: Seq<(nat, nat)>,
    n: int,
    j: int,
)
    requires
        only_stores(a, g, shapes, n),
        stores_once(b),
        0 <= n < g.windows@.len(),
        0 <= j < b.len() && a.len() <= b.len() <= a.len() + 1 && (b.len() > a.len() ==> j
            == a.len()),
        forall|i: int| 0 <= i < a.len() && i != j ==> #[trigger] b[i] == a[i],
        b[j].store == g.windows@[n].store && b[j].store.0 < shapes.len() && b[j].size
            == shapes[b[j].store.0 as int].1 && b[j].units == shapes[b[j].store.0 as int].0,
        b[j].window == farther_window(window_upto(g, n, b[j].store), g.windows@[n].hi),
    ensures
        only_stores(b, g, shapes, n + 1),
{
    reveal(only_stores);
    assert forall|i: int| 0 <= i < b.len() implies window_reads(g, n + 1, (#[trigger] b[i]).store)
        && b[i].store.0 < shapes.len() && b[i].size == shapes[b[i].store.0 as int].1 && b[i].units
        == shapes[b[i].store.0 as int].0 && b[i].window == window_upto(g, n + 1, b[i].store) by {
        if i != j {
            assert(b[i] == a[i]);
            assert(window_reads(g, n, a[i].store));
            let x = choose|x: int|
                0 <= x < n && x < g.windows@.len() && (#[trigger] g.windows@[x]).store
                    == a[i].store;
            assert(g.windows@[x].store == b[i].store);
            assert(b[i].store != b[j].store) by {
                if b[i].store.0 == b[j].store.0 {
                    lemma_stores_once(b, i, j);
                }
            }
        } else {
            assert(g.windows@[n].store == b[i].store);
        }
    }
}

/// Each chain store is one of the stores in `shapes`, with the same number of units and cells.
pub(crate) proof fn lemma_store_shapes(
    stores: Seq<ChainStore>,
    g: StepSchema,
    shapes: Seq<(nat, nat)>,
)
    requires
        only_stores(stores, g, shapes, g.windows@.len() as int),
    ensures
        forall|e: int|
            0 <= e < stores.len() ==> (#[trigger] stores[e]).store.0 < shapes.len()
                && shapes[stores[e].store.0 as int] == (
                stores[e].units as nat,
                stores[e].size as nat,
            ),
{
    reveal(only_stores);
}

/// `store` is one of `stores`.
pub(crate) closed spec fn store_in(stores: Seq<ChainStore>, store: StoreId) -> bool {
    exists|k: int| 0 <= k < stores.len() && (#[trigger] stores[k]).store == store
}

/// `stores` lists each store once.
#[verifier::opaque]
pub closed spec fn stores_once(stores: Seq<ChainStore>) -> bool {
    forall|i: int, j: int|
        0 <= i < stores.len() && 0 <= j < stores.len() && i != j ==> (#[trigger] stores[i]).store.0
            != (#[trigger] stores[j]).store.0
}

/// Two indices with the same store are equal.
pub(crate) proof fn lemma_stores_once(stores: Seq<ChainStore>, i: int, j: int)
    requires
        stores_once(stores),
        0 <= i < stores.len() && 0 <= j < stores.len(),
        stores[i].store.0 == stores[j].store.0,
    ensures
        i == j,
{
    reveal(stores_once);
}

/// Whether window `w` reads along the input edge.
fn is_on_input(g: &StepSchema, w: &StepWindow) -> (r: bool)
    ensures
        r == (w.edge == g.input),
{
    w.edge == g.input
}

/// **The list `b` after window `n`**, whose store is at `j`: at an index of the earlier list `a`,
/// or after all of them. Each store is listed once, and so is that of each window up to `n`.
proof fn lemma_store_put(
    a: Seq<ChainStore>,
    b: Seq<ChainStore>,
    g: StepSchema,
    shapes: Seq<(nat, nat)>,
    n: int,
    j: int,
)
    requires
        only_stores(a, g, shapes, n) && stores_once(a),
        0 <= n < g.windows@.len(),
        0 <= j < b.len() && a.len() <= b.len() <= a.len() + 1 && (b.len() > a.len() ==> j
            == a.len()),
        forall|i: int| 0 <= i < a.len() && i != j ==> #[trigger] b[i] == a[i],
        // The store at that index is the window's own, or no store of the list has its number.
        if j < a.len() {
            a[j].store == b[j].store
        } else {
            forall|i: int| 0 <= i < a.len() ==> (#[trigger] a[i]).store.0 != b[j].store.0
        },
        b[j].store == g.windows@[n].store && b[j].store.0 < shapes.len() && b[j].size
            == shapes[b[j].store.0 as int].1 && b[j].units == shapes[b[j].store.0 as int].0,
        b[j].window == farther_window(window_upto(g, n, b[j].store), g.windows@[n].hi),
        forall|x: int| 0 <= x < n ==> store_in(a, (#[trigger] g.windows@[x]).store),
    ensures
        stores_once(b) && only_stores(b, g, shapes, n + 1),
        forall|x: int| 0 <= x < n + 1 ==> store_in(b, (#[trigger] g.windows@[x]).store),
{
    assert(stores_once(b)) by {
        reveal(stores_once);
        assert forall|x: int, y: int| 0 <= x < b.len() && 0 <= y < b.len() && x != y implies (
        #[trigger] b[x]).store.0 != (#[trigger] b[y]).store.0 by {
            assert(x < a.len() ==> b[x].store == a[x].store);
            assert(y < a.len() ==> b[y].store == a[y].store);
        }
    }
    lemma_only_next(a, b, g, shapes, n, j);
    assert forall|x: int| 0 <= x < n + 1 implies store_in(b, (#[trigger] g.windows@[x]).store) by {
        if x < n {
            assert forall|k: int| 0 <= k < a.len() implies (#[trigger] b[k]).store
                == a[k].store by {}
            lemma_store_in_kept(a, b, g.windows@[x].store);
        }
    }
}

/// The stores that steps read across steps, and whether the schema `reads_input_chains`. `None`:
/// the memory does not have one of the stores, or its units have no cells or too many.
pub(crate) fn chain_stores(g: &StepSchema, shapes: &[StoreShape]) -> (r: Option<
    (Vec<ChainStore>, bool),
>)
    ensures
        r matches Some(x) ==> (forall|i: int| 0 <= i < x.0@.len() ==> (#[trigger] x.0@[i]).size > 0)
            && has_stores(x.0@, *g) && stores_once(x.0@) && (x.1 <==> reads_input_chains(*g))
            && only_stores(
            x.0@,
            *g,
            asked_shapes(shapes@),
            g.windows@.len() as int,
        )
        // Each reserves as many pages as its store in `shapes`.
         && (forall|e: int|
            0 <= e < x.0@.len() ==> (#[trigger] x.0@[e]).store.0 < shapes@.len()
                && x.0@[e].reserved_pages == shapes@[x.0@[e].store.0 as int].reserved_pages),
{
    let mut out: Vec<ChainStore> = Vec::new();
    let mut whole = true;
    let mut i: usize = 0;
    proof {
        assert(stores_once(out@) && only_stores(out@, *g, asked_shapes(shapes@), 0)) by {
            reveal(stores_once);
            reveal(only_stores);
        }
    }
    while i < g.windows.len()
        invariant
            i <= g.windows@.len(),
            only_stores(out@, *g, asked_shapes(shapes@), i as int),
            forall|e: int|
                0 <= e < out@.len() ==> (#[trigger] out@[e]).store.0 < shapes@.len()
                    && out@[e].reserved_pages == shapes@[out@[e].store.0 as int].reserved_pages,
            forall|i: int| 0 <= i < out@.len() ==> (#[trigger] out@[i]).size > 0,
            forall|x: int| 0 <= x < i ==> store_in(out@, (#[trigger] g.windows@[x]).store),
            stores_once(out@),
            whole <==> forall|x: int| 0 <= x < i ==> (#[trigger] g.windows@[x]).edge == g.input,
        decreases g.windows@.len() - i,
    {
        let w = &g.windows[i];
        let n = w.store.0 as usize;
        if n >= shapes.len() {
            return None;
        }
        let size = shapes[n].cells;
        if size == 0 || size > u32::MAX as usize {
            return None;
        }
        let on_input = is_on_input(g, w);
        whole = whole && on_input;
        let mut j: usize = 0;
        while j < out.len() && out[j].store.0 != w.store.0
            invariant
                j <= out@.len(),
                forall|x: int| 0 <= x < j ==> (#[trigger] out@[x]).store.0 != w.store.0,
            decreases out@.len() - j,
        {
            j += 1;
        }
        let ghost before = out@;
        if j == out.len() {
            out.push(
                ChainStore {
                    store: w.store,
                    size: size as u32,
                    units: shapes[n].units,
                    reserved_pages: shapes[n].reserved_pages,
                    width: shapes[n].width,
                    window: farther(Some(0), w.hi),
                    pass_rows: shapes[n].pass_rows,
                },
            );
            proof {
                lemma_unlisted(before, *g, i as int, w.store);
            }
        } else {
            proof {
                assert(before[j as int].store == w.store);
                assert(before[j as int].window == window_upto(*g, i as int, w.store)) by {
                    reveal(only_stores);
                }
            }
            let window = farther(out[j].window, w.hi);
            out.set(
                j,
                ChainStore {
                    store: w.store,
                    size: size as u32,
                    units: shapes[n].units,
                    reserved_pages: shapes[n].reserved_pages,
                    width: shapes[n].width,
                    window,
                    pass_rows: shapes[n].pass_rows,
                },
            );
        }
        proof {
            assert(out@[j as int].store == w.store);
            lemma_store_put(before, out@, *g, asked_shapes(shapes@), i as int, j as int);
        }
        i += 1;
    }
    proof {
        reveal(reads_input_chains);
        reveal(has_stores);
    }
    Some((out, whole))
}

/// A list with the same stores, or with more after them, still has the store.
proof fn lemma_store_in_kept(a: Seq<ChainStore>, b: Seq<ChainStore>, store: StoreId)
    requires
        store_in(a, store),
        a.len() <= b.len(),
        forall|k: int| 0 <= k < a.len() ==> (#[trigger] b[k]).store == a[k].store,
    ensures
        store_in(b, store),
{
    let k = choose|k: int| 0 <= k < a.len() && (#[trigger] a[k]).store == store;
    assert(b[k].store == store);
}

/// A batched request as numbers: its steps, its index in the block tables, and its intermediate
/// state.
pub struct BatchedRequestNumbers {
    /// Its steps.
    pub steps: BatchedRequestSteps,
    /// Its index in the block tables.
    pub batch_index: u32,
    /// How many of its steps precede the intermediate state that it leaves: 0 if it leaves none,
    /// `None` for a plan without such states (`BatchedRequest::way`).
    pub steps_before_state: Option<usize>,
}

impl BatchedRequestNumbers {
    /// The same batched request, except for its intermediate state.
    // verus-lint: allow(no-new-open-spec): two fields
    pub open spec fn same_but_way(self, x: BatchedRequestNumbers) -> bool {
        self.steps == x.steps && self.batch_index == x.batch_index
    }
}

/// `r` has the numbers of the steps that end at `last`.
pub closed spec fn steps_are(d: Lineage, last: StepHandle, r: BatchedRequestSteps) -> bool {
    d.fact(last) matches Some(f) && f.step is Some && f.req == r.req && numbers_are(f.chain, r)
}

/// `r` has the numbers that the steps of `l` get when they are linked from number `n0` on, after
/// the parent's chain.
pub closed spec fn next_are(d: Lineage, l: StepsToLink, n0: int, r: BatchedRequestSteps) -> bool {
    let f = d.fact_of(l.parent(d.input_parent_index(l)));
    &&& r.first == n0 && r.count == new_steps(d.schema(), l) && r.count >= 1
    &&& r.count > 1 ==> d.schema().edges@[d.schema().input as int].chains
    &&& r.req == d.taker(l)
    &&& r.previous_step_count == f.chain.len()
    &&& r.before == match f.step {
        Some(s) => Some(s.0 as u64),
        None => None,
    }
    &&& f.step matches Some(s) ==> s.0 <= u64::MAX
    &&& goes_back_as_said(d, l, r)
}

/// The numbers say which step the new ones go on from on the edge between records. Steps that do
/// not follow one another on an edge of its own all go back to one step.
#[verifier::opaque]
spec fn goes_back_as_said(d: Lineage, l: StepsToLink, r: BatchedRequestSteps) -> bool {
    says_step_before(d, l, r.step_before) && (r.count > 1 && rounds_apart(d.schema())
        ==> !d.schema().edges@[d.schema().rule.across as int].chains)
}

/// The rule's steps go back to the step before on another edge than the one that its pages follow.
// verus-lint: allow(no-new-open-spec): one comparison of the rule's two edges
pub open spec fn rounds_apart(g: StepSchema) -> bool {
    g.edges@[g.rule.across as int].id != g.edges@[g.input as int].id
}

/// **`b` says which step the link's new steps go on from**: with an edge of its own for it, that is
/// the link's parent there, by its number.
// verus-lint: allow(no-new-open-spec): one fact of the lineage, read where a request slot's last round is compared
pub open spec fn says_step_before(d: Lineage, l: StepsToLink, b: StepBefore) -> bool {
    match b {
        StepBefore::Shared => !rounds_apart(d.schema()),
        StepBefore::Separate(n) => rounds_apart(d.schema()) && match n {
            Some(n) => Some(StepId(n as nat)),
            None => None,
        } == d.fact_of(l.parent(d.schema().rule.across as int)).step,
    }
}

/// The number of the round that a batched request names, for its request slot. `None`: it names
/// none, or its rule has no such edge.
pub fn round_named(b: StepBefore) -> (r: Option<u64>)
    ensures
        number_told(r) == round_said(b),
{
    match b {
        StepBefore::Separate(Some(n)) => Some(n as u64),
        _ => None,
    }
}

/// `round_named` for the proofs.
// verus-lint: allow(no-new-open-spec): one number of a row
pub open spec fn round_said(b: StepBefore) -> Option<nat> {
    match b {
        StepBefore::Separate(Some(n)) => Some(n as nat),
        _ => None,
    }
}

/// `r` has the numbers of the last steps of `chain`, and of the one before them.
pub closed spec fn numbers_are(chain: Seq<StepId>, r: BatchedRequestSteps) -> bool {
    &&& r.count >= 1
    &&& chain.len() == r.previous_step_count + r.count
    &&& forall|i: int|
        0 <= i < r.count ==> #[trigger] chain[r.previous_step_count + i] == StepId(
            (r.first + i) as nat,
        )
    &&& match r.before {
        Some(b) => r.previous_step_count > 0 && chain[r.previous_step_count - 1] == StepId(
            b as nat,
        ),
        None => r.previous_step_count == 0,
    }
}

/// The `i`-th step of the batched request, and the step before it.
pub proof fn lemma_numbers_at(chain: Seq<StepId>, r: BatchedRequestSteps, i: int)
    requires
        numbers_are(chain, r),
        0 <= i < r.count,
    ensures
        chain.len() == r.previous_step_count + r.count,
        chain[r.previous_step_count + i] == StepId((r.first + i) as nat),
        match r.before {
            Some(b) => r.previous_step_count > 0 && chain[r.previous_step_count - 1] == StepId(
                b as nat,
            ),
            None => r.previous_step_count == 0,
        },
{
}

/// **Linking gives the steps the numbers that were computed.**
pub(crate) proof fn lemma_linked_numbers(
    old: Lineage,
    new: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    r: BatchedRequestSteps,
)
    requires
        old.inv(),
        new.linked(old, l, o),
        shape_ok(old.schema(), l),
        old.live_ok(l),
        next_are(old, l, old.step_graph().steps.len() as int, r),
    ensures
        o.len() >= 1,
        steps_are(new, o.last(), r),
{
    Lineage::lemma_linked_last(old, new, l, o);
    let p = l.parent(old.input_parent_index(l));
    let f = old.fact_of(p);
    let chain = new.fact(o.last())->0.chain;
    old.lemma_fits(l);
    old.lemma_parent_live(l, old.input_parent_index(l));
    if f.step is Some {
        old.lemma_chain_parents(p);
    } else {
        old.lemma_root_chain(p);
    }
    assert forall|i: int| 0 <= i < r.count implies #[trigger] chain[r.previous_step_count + i]
        == StepId((r.first + i) as nat) by {}
    if r.previous_step_count > 0 {
        assert(chain[r.previous_step_count - 1] == f.chain[r.previous_step_count - 1]);
    }
}

/// The chain that ends with the steps `r` of link `l` once it is made: the parent's, then the new
/// steps.
pub closed spec fn next_chain(d: Lineage, l: StepsToLink, r: BatchedRequestSteps) -> Seq<StepId> {
    d.fact_of(l.parent(d.input_parent_index(l))).chain + Seq::new(
        r.count as nat,
        |i: int| StepId((r.first + i) as nat),
    )
}

/// **What `next_are` and `next_chain` say of `r`**, for a proof outside this module.
pub proof fn lemma_next_lines(d: Lineage, l: StepsToLink, n0: int, r: BatchedRequestSteps)
    ensures
        next_are(d, l, n0, r) ==> r.first == n0 && r.count == new_steps(d.schema(), l) && r.count
            >= 1 && (r.count > 1 ==> d.schema().edges@[d.schema().input as int].chains),
        next_chain(d, l, r) == d.fact_of(l.parent(d.input_parent_index(l))).chain + Seq::new(
            r.count as nat,
            |i: int| StepId((r.first + i) as nat),
        ),
{
}

/// What `next_are` says about the step that the batched request continues from.
pub proof fn lemma_next_parent(d: Lineage, l: StepsToLink, r: BatchedRequestSteps)
    requires
        next_are(d, l, r.first as int, r),
    ensures
        r.previous_step_count == d.fact_of(l.parent(d.input_parent_index(l))).chain.len(),
        r.before == match d.fact_of(l.parent(d.input_parent_index(l))).step {
            Some(s) => Some(s.0 as u64),
            None => None::<u64>,
        },
        says_step_before(d, l, r.step_before),
        r.count > 1 && rounds_apart(d.schema())
            ==> !d.schema().edges@[d.schema().rule.across as int].chains,
{
    reveal(goes_back_as_said);
}

/// The length of `next_chain`, and the new steps in it.
pub proof fn lemma_next_chain_at(d: Lineage, l: StepsToLink, r: BatchedRequestSteps, k: int)
    requires
        next_are(d, l, r.first as int, r),
    ensures
        next_chain(d, l, r).len() == r.previous_step_count + r.count,
        r.previous_step_count <= k < r.previous_step_count + r.count ==> next_chain(d, l, r)[k]
            == StepId((r.first + (k - r.previous_step_count)) as nat),
{
}

/// **The number before a batched request's first new step is that of the last step of its chain so
/// far.** There is none if the chain is empty.
pub proof fn lemma_next_before<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: StepsToLink,
    r: BatchedRequestSteps,
)
    requires
        h.inv(),
        link_ready(h.steps(), l) && next_are(h.steps(), l, r.first as int, r),
    ensures
        match r.before {
            Some(b) => r.previous_step_count > 0 && next_chain(
                h.steps(),
                l,
                r,
            )[r.previous_step_count - 1] == StepId(b as nat),
            None => r.previous_step_count == 0,
        },
{
    let d = h.steps();
    h.lemma_steps();
    d.lemma_fits(l);
    d.lemma_parent_live(l, d.input_parent_index(l));
    let p = l.parent(d.input_parent_index(l));
    if d.fact_of(p).step is Some {
        d.lemma_chain_parents(p);
    } else {
        d.lemma_root_chain(p);
    }
}

/// The lineage accepts the link.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn link_ready(d: Lineage, l: StepsToLink) -> bool {
    shape_ok(d.schema(), l) && d.live_ok(l) && d.inputs_continue_request(l) && d.parents_ok(l)
}

/// A link stays ready, and the place of its steps on their chain stays the same, when another
/// batched request is linked that did not take in the last input row which this link takes in (the
/// lineage links a request's last input row once).
pub proof fn lemma_ready_kept(
    old: Lineage,
    new: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    l2: StepsToLink,
    r: BatchedRequestSteps,
)
    requires
        old.inv(),
        new.linked(old, l, o),
        link_ready(old, l2),
        next_are(old, l2, r.first as int, r),
        old.completed_input_request(l2) matches Some(q) ==> new.requests().reqs[q].last is None,
    ensures
        link_ready(new, l2),
        next_are(new, l2, r.first as int, r),
{
    Lineage::lemma_link_kept(old, new, l, o, l2);
    reveal(goes_back_as_said);
}

/// Steps keep their numbers when another batched request is linked.
pub(crate) proof fn lemma_steps_kept(
    old: Lineage,
    new: Lineage,
    l: StepsToLink,
    o: Seq<StepHandle>,
    last: StepHandle,
    r: BatchedRequestSteps,
)
    requires
        new.linked(old, l, o),
        steps_are(old, last, r),
    ensures
        steps_are(new, last, r),
{
    Lineage::lemma_fact_kept(old, new, l, o, last);
}

/// The first number is the one that was given, and the request is the link's.
pub proof fn lemma_next_first(d: Lineage, l: StepsToLink, n0: int, r: BatchedRequestSteps)
    requires
        next_are(d, l, n0, r),
    ensures
        r.first == n0 && r.count >= 1 && r.count == new_steps(d.schema(), l) && r.req == d.taker(l),
{
}

/// The numbers in `r` are those of the last steps of the chain.
pub proof fn lemma_steps_chain(d: Lineage, last: StepHandle, r: BatchedRequestSteps)
    requires
        steps_are(d, last, r),
    ensures
        d.fact(last) matches Some(f) && f.step is Some && numbers_are(f.chain, r),
{
}

/// **A batched request keeps its place and its numbers when its tokens arrive**: the lineage reads
/// no token to compute them.
pub proof fn lemma_link_with_tokens(
    d: Lineage,
    a: StepsToLink,
    b: StepsToLink,
    r: BatchedRequestSteps,
)
    requires
        d.inv() && link_ready(d, a) && next_are(d, a, r.first as int, r) && same_place(
            d.schema(),
            a,
            b,
        ),
    ensures
        link_ready(d, b) && next_are(d, b, r.first as int, r) && b.parent(d.input_parent_index(b))
            == a.parent(d.input_parent_index(a)),
        next_chain(d, b, r) == next_chain(d, a, r),
        d.completed_input_request(b) == d.completed_input_request(a),
{
    d.lemma_late_token(a, b);
    reveal(goes_back_as_said);
}

/// The numbers that the steps of a link would get from number `n0` on. Refused: a chain too long to
/// number.
pub(crate) fn numbers_next<O: OpList, R: StepRule<O>>(
    h: &EngineHandle<O, R>,
    l: &StepsToLink,
    n0: usize,
) -> (r: Result<BatchedRequestSteps, CallRefusal>)
    requires
        h.inv(),
        h.available(*l),
    ensures
        r matches Ok(r) ==> next_are(h.steps(), *l, n0 as int, r),
        r matches Err(why) ==> !(why is Faulted),
{
    proof {
        h.lemma_steps();
        Lineage::lemma_shape(h.steps().schema(), *l);
        h.steps().lemma_fits(*l);
        h.steps().lemma_parent_live(*l, h.steps().input_parent_index(*l));
        lemma_input_edge(h.steps().schema());
    }
    let g = h.schema();
    let count = match &l.take {
        LinkInputs::Input { root, lo, hi } => hi - lo,
        LinkInputs::Fed { token_count: tokens, .. } => *tokens,
        LinkInputs::Delivered { lo, hi, .. } => hi - lo,
        LinkInputs::Parent => 1,
    };
    if count > 1 && !g.edges[g.input].chains {
        return Err(CallRefusal::Unsupported);
    }
    let of = match &l.take {
        LinkInputs::Input { root, .. } => *root,
        _ => l.parents[g.input].1[0],
    };
    let Some(req) = h.request_of(of) else {
        return Err(CallRefusal::NotLive);
    };
    let p = l.parents[g.input].1[0];
    let (context, before) = match (h.position(p), h.step_number(p)) {
        (Some(x), Some(n)) => {
            if x >= u32::MAX as usize {
                return Err(CallRefusal::OutOfRange);
            }
            (x as u32 + 1, Some(n as u64))
        },
        _ => {
            if h.input_token_ids(p).is_none() {
                return Err(CallRefusal::OutOfRange);
            }
            proof {
                h.steps().lemma_root_chain(*p);
            }
            (0, None)
        },
    };
    proof {
        h.steps().lemma_parent_live(*l, h.steps().schema().rule.across as int);
        reveal(goes_back_as_said);
    }
    let step_before = if g.edges[g.rule.across].id == g.edges[g.input].id {
        StepBefore::Shared
    } else {
        if count > 1 && g.edges[g.rule.across].chains {
            return Err(CallRefusal::Unsupported);
        }
        let q = l.parents[g.rule.across].1[0];
        let n = h.step_number(q);
        // No number: the request has no round yet, or one that is too large to say.
        if n.is_none() && h.input_token_ids(q).is_none() {
            return Err(CallRefusal::OutOfRange);
        }
        StepBefore::Separate(n)
    };
    Ok(
        BatchedRequestSteps {
            req,
            first: n0,
            count,
            previous_step_count: context,
            before,
            step_before,
        },
    )
}

// ---------------------------------------------------------------- The values the rule gives a
// step's leaves
/// The value of leaf `n` for a step at the depths `on`: from its place alone (`by_place`), or from
/// its request too.
#[allow(dead_code, reason = "the record builder is plain Rust, which Verus does not see")]
pub(crate) fn leaf_value<O: OpList, R: StepRule<O>>(
    rule: &R,
    q: &Request,
    seed: u64,
    on: &Depths,
    by_place: bool,
    n: NodeIx,
) -> (t: TensorData)
    requires
        exists|d: Depth| on.agree(d, R::links(rule.words())),
        by_place ==> R::links(rule.words()).marks(reference_node_id(n.0), LeafDependence::ByPlace),
        !by_place ==> rule.admits_ok(q.den()) && R::links(rule.words()).marks(
            reference_node_id(n.0),
            LeafDependence::ByRequestLocal,
        ),
    ensures
        by_place ==> exists|d: Depth|
            on.agree(d, R::links(rule.words())) && t@ == #[trigger] rule.place_leaf(
                d,
                reference_node_id(n.0),
            ),
        !by_place ==> exists|d: Depth|
            on.agree(d, R::links(rule.words())) && t@ == #[trigger] rule.request_leaf(
                q.den(),
                seed,
                d,
                reference_node_id(n.0),
            ),
{
    let ghost mut d: Depth = arbitrary();
    proof {
        d = lemma_some_depth(*on, R::links(rule.words()));
    }
    if by_place {
        rule.place_leaf_exec(on, Ghost(d), n)
    } else {
        rule.request_leaf_exec(q, seed, on, Ghost(d), n)
    }
}

/// A depth that agrees with `on`, if there is one.
proof fn lemma_some_depth(on: Depths, l: LinksV) -> (d: Depth)
    requires
        exists|d: Depth| on.agree(d, l),
    ensures
        on.agree(d, l),
{
    choose|d: Depth| on.agree(d, l)
}

/// The request of `r` is that of the last step.
pub proof fn lemma_steps_req(d: Lineage, last: StepHandle, r: BatchedRequestSteps)
    requires
        steps_are(d, last, r),
    ensures
        d.fact(last) matches Some(f) && f.req == r.req,
{
}

} // verus!
