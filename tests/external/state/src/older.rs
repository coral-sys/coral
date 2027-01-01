//! **An older step of a request, from what a session of Coral's shows of a store**
//! ([`lemma_older_is_own`]). Nothing here is used by the runner; it is the proof that a store in a
//! session could give.
//!
//! `RequestStore::actions` tells a store the last step alone ([`crate::limit`]). A store can write
//! down more by itself: beside its values, the record of step `s` leaves a **link**, the pair of
//! the cell [`link_at`] that stands for `s`, with the step before it. The link says "`s` follows
//! that step". It is found by `s`, so two steps that follow one step, as two branches have, have
//! two links. A later row that starts from its last step reads one link for each step that it goes
//! back.
//!
//! **A link stays true whoever reads it.** It speaks of two steps of the run and of no request, no
//! unit and no branch: a step has one parent on an edge of the step graph (`model::graph::parent`).
//! So a link that an ended request left in a unit is no danger, nor is one of another branch: who
//! names its own last step and finds a link with it has found the step before. Nothing has to clear
//! links but the want of space. A request that was preempted begins a new chain, whose steps have
//! new numbers and find no old link.
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::cell_join::{cell_of, places_of};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::PlanStore;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::BatchedRequest;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{is_step_before_run, own_cell};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_served::batch_ran;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cells::{
        all_found, reads_found, unit_overwrite_rule, wrote_last, CellHistory, InvocationCellAccess,
        CellStep, OverwriteRule,
    },
    lineage::{is_chain_to, lemma_chain_parent_at},
    origins::StoreCell,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::PlanInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Args;
use vstd::prelude::*;

verus! {

/// The store number of the links. A real store has its place in a list for its number, 0 or more,
/// so none can have this one.
pub open spec fn link_store() -> int {
    -1
}

/// The cell of unit `unit` that stands for step `step`: what is left there is the step before it.
pub open spec fn link_at(unit: int, step: StepId) -> StoreCell {
    StoreCell { store: link_store(), unit, cell: step.0 as int }
}

/// **A link is no cell of a store that a plan speaks of.** A plan's store has a number from 0 on,
/// and none of its cells is a link; nor has a link bytes there. So no entry fact, no exit fact and
/// no kernel's store can be about one, and what a record lists of links changes nothing of what it
/// owes for its values.
pub proof fn lemma_link_in_no_store(w: PlanStore, args: Args, unit: int, step: StepId)
    requires
        0 <= w.store,
    ensures
        !(places_of(w, args).has)(link_at(unit, step)),
        forall|v: int| #[trigger] cell_of(w, v) != link_at(unit, step),
{
}

/// **A write of a value destroys no link, and a write of a link no value and no other link.**
#[verifier::opaque]
pub open spec fn links_apart(spoils: OverwriteRule) -> bool {
    forall|c: StoreCell, d: StoreCell| #[trigger]
        spoils(c, d) && (c.store == link_store() || d.store == link_store()) ==> c == d
}

/// It is so in a store whose writes destroy their own cell alone, and in one where a write destroys
/// its whole unit, for the stores that are real.
pub proof fn lemma_links_apart(whole: spec_fn(int) -> bool, cells: spec_fn(int) -> int)
    requires
        !whole(link_store()),
    ensures
        links_apart(own_cell()) && links_apart(unit_overwrite_rule(whole, cells)),
{
    reveal(links_apart);
}

/// Some row of the batch has the step of pair `p` in its chain, right before the step that the cell
/// stands for.
#[verifier::opaque]
pub open spec fn follows_in(batch: Seq<BatchedRequest>, p: CellStep) -> bool {
    exists|b: int, m: int|
        0 <= b < batch.len() && 1 <= m < batch[b].chain.len() && #[trigger] batch[b].chain[m].0
            == p.0.cell && batch[b].chain[m - 1] == p.1
}

/// **All that the record leaves under the links' number are links of its own batch**, in units that
/// are somebody's: unit 0 is nobody's. That is what the store's `names` has to say of its rows, a
/// fact of one record alone ([`lemma_link_of_row`]).
#[verifier::opaque]
pub open spec fn links_true(rec: InvocationCellAccess, batch: Seq<BatchedRequest>) -> bool {
    forall|p: CellStep| #[trigger]
        rec.leaves(p) && p.0.store == link_store() ==> 0 < p.0.unit && follows_in(batch, p)
}

/// The record leaves a link.
#[verifier::opaque]
pub open spec fn leaves_link(rec: InvocationCellAccess) -> bool {
    exists|p: CellStep| #[trigger] rec.leaves(p) && p.0.store == link_store()
}

/// **What is asked of the records before record `k`**: of each that left a link and was not given
/// up, that its links are true and that its batch's rows are chains of the run. Nothing is asked of
/// any other, such as the load, a record of a plan without the store, or one that was given up.
/// `step_graph` is the run's graph at its end, one for all records.
#[verifier::opaque]
pub open spec fn links_shown(
    step_graph: StepGraph,
    e: EdgeId,
    h: CellHistory,
    batches: Seq<Seq<BatchedRequest>>,
    k: int,
) -> bool {
    forall|i: int|
        0 <= i < k && !h.gone.contains(i) && leaves_link(#[trigger] h.records[i]) ==> links_true(
            h.records[i],
            batches[i],
        ) && chains_of(step_graph, e, batches[i])
}

/// The batch's rows are chains of the run.
#[verifier::opaque]
pub open spec fn chains_of(step_graph: StepGraph, e: EdgeId, batch: Seq<BatchedRequest>) -> bool {
    forall|b: int|
        0 <= b < batch.len() && (#[trigger] batch[b]).chain.len() > 0 ==> is_chain_to(
            step_graph,
            batch[b].chain.last(),
            e,
            batch[b].chain,
        )
}

/// A session shows that of every record that has rows in the store (`store_facts_shown`), with one
/// graph for all.
pub proof fn lemma_chains_ran(
    step_graph: StepGraph,
    st: PlanInvocation,
    e: EdgeId,
    load: StepId,
    batch: Seq<BatchedRequest>,
)
    requires
        batch_ran(step_graph, st, e, load, batch),
    ensures
        chains_of(step_graph, e, batch),
{
    reveal(batch_ran);
    reveal(chains_of);
}

/// **A store can say it from what `rows` is told**, of every step that the row runs: the link of
/// its first step names the request's last step, and that of each other one the step before it in
/// the record.
pub proof fn lemma_link_of_row(batch: Seq<BatchedRequest>, b: int, unit: int, last: u64, i: int)
    requires
        0 <= b < batch.len() && batch[b].wf() && is_step_before_run(batch[b], Some(last)),
        0 <= i < batch[b].count,
    ensures
        follows_in(
            batch,
            (
                link_at(unit, StepId((batch[b].first + i) as nat)),
                if i == 0 {
                    StepId(last as nat)
                } else {
                    StepId((batch[b].first + i - 1) as nat)
                },
            ),
        ),
{
    lemma_step_at(batch[b], i);
    if i == 0 {
        assert(batch[b].chain[batch[b].chain.len() - batch[b].count - 1] == StepId(last as nat));
    } else {
        lemma_step_at(batch[b], i - 1);
    }
    lemma_follows(batch, b, batch[b].chain.len() - batch[b].count + i, unit);
}

/// **The first row of a request leaves links too**, of every step but its first, which follows
/// none.
pub proof fn lemma_link_of_new(batch: Seq<BatchedRequest>, b: int, unit: int, i: int)
    requires
        0 <= b < batch.len() && batch[b].wf() && is_step_before_run(batch[b], None),
        1 <= i < batch[b].count,
    ensures
        follows_in(
            batch,
            (
                link_at(unit, StepId((batch[b].first + i) as nat)),
                StepId((batch[b].first + i - 1) as nat),
            ),
        ),
{
    lemma_step_at(batch[b], i);
    lemma_step_at(batch[b], i - 1);
    lemma_follows(batch, b, batch[b].chain.len() - batch[b].count + i, unit);
}

/// Step `i` of those that the row runs, in its chain.
proof fn lemma_step_at(request: BatchedRequest, i: int)
    requires
        request.wf() && 0 <= i < request.count,
    ensures
        request.count <= request.chain.len() && request.chain[request.chain.len() - request.count
            + i] == StepId((request.first + i) as nat),
{
    reveal(BatchedRequest::wf);
}

/// Two steps that stand one behind the other in a chain of the batch.
proof fn lemma_follows(batch: Seq<BatchedRequest>, b: int, m: int, unit: int)
    requires
        0 <= b < batch.len() && 1 <= m < batch[b].chain.len(),
    ensures
        follows_in(batch, (link_at(unit, batch[b].chain[m]), batch[b].chain[m - 1])),
{
    reveal(follows_in);
    assert(batch[b].chain[m].0 == link_at(unit, batch[b].chain[m]).cell);
}

/// **One link**: a record that found the link of step `j` of a chain has found the step before it
/// in that chain.
pub proof fn lemma_one_back(
    step_graph: StepGraph,
    e: EdgeId,
    h: CellHistory,
    batches: Seq<Seq<BatchedRequest>>,
    k: int,
    c: Seq<StepId>,
    j: int,
    unit: int,
    older: StepId,
)
    requires
        all_found(h) && 0 <= k < h.records.len() == batches.len() && !h.gone.contains(k),
        links_shown(step_graph, e, h, batches, k),
        0 <= j < c.len() && is_chain_to(step_graph, c.last(), e, c),
        h.records[k].reads((link_at(unit, c[j]), older)),
    ensures
        j >= 1 && c[j - 1] == older,
{
    let p = (link_at(unit, c[j]), older);
    assert(reads_found(h, k)) by {
        reveal(all_found);
    }
    let i = choose|i: int| #[trigger] wrote_last(h, k, p, i);
    assert(wrote_last(h, k, p, i)) by {
        reveal(reads_found);
    }
    assert(0 <= i < k && !h.gone.contains(i) && h.records[i].leaves(p)) by {
        reveal(wrote_last);
    }
    let batch = batches[i];
    assert(links_true(h.records[i], batch) && chains_of(step_graph, e, batch)) by {
        assert(leaves_link(h.records[i])) by {
            reveal(leaves_link);
        }
        reveal(links_shown);
    }
    assert(follows_in(batch, p)) by {
        reveal(links_true);
    }
    reveal(follows_in);
    let (b, m) = choose|b: int, m: int|
        0 <= b < batch.len() && 1 <= m < batch[b].chain.len() && #[trigger] batch[b].chain[m].0
            == p.0.cell && batch[b].chain[m - 1] == p.1;
    let d = batch[b].chain;
    assert(is_chain_to(step_graph, d.last(), e, d)) by {
        reveal(chains_of);
        assert(batch[b].chain.len() > 0);
    }
    // Both chains have the step, and it has one parent.
    assert(d[m] == c[j]);
    lemma_chain_parent_at(step_graph, d.last(), e, d, m);
    lemma_chain_parent_at(step_graph, c.last(), e, c, j);
}

/// Record `rec` read the links from each step of `named` to the one before it in the list: the
/// newest stands first.
#[verifier::opaque]
pub open spec fn links_read(rec: InvocationCellAccess, unit: int, named: Seq<StepId>) -> bool {
    forall|a: int|
        0 <= a < named.len() - 1 ==> rec.reads((link_at(unit, named[a]), #[trigger] named[a + 1]))
}

/// **The older steps that a row names are its request's own.** `c` is the row's chain, and `named`
/// begins with step `j` of it. If the record read the links of the list, entry `a` is the step `a`
/// places further back in the chain, however far the list goes.
pub proof fn lemma_older_is_own(
    step_graph: StepGraph,
    e: EdgeId,
    h: CellHistory,
    batches: Seq<Seq<BatchedRequest>>,
    k: int,
    c: Seq<StepId>,
    j: int,
    unit: int,
    named: Seq<StepId>,
    a: int,
)
    requires
        all_found(h) && 0 <= k < h.records.len() == batches.len() && !h.gone.contains(k),
        links_shown(step_graph, e, h, batches, k),
        0 <= j < c.len() && is_chain_to(step_graph, c.last(), e, c),
        named.len() > 0 && named[0] == c[j] && links_read(h.records[k], unit, named),
        0 <= a < named.len(),
    ensures
        a <= j && named[a] == c[j - a],
    decreases a,
{
    if a > 0 {
        lemma_older_is_own(step_graph, e, h, batches, k, c, j, unit, named, a - 1);
        assert(h.records[k].reads((link_at(unit, named[a - 1]), named[a - 1 + 1]))) by {
            reveal(links_read);
        }
        lemma_one_back(step_graph, e, h, batches, k, c, j - (a - 1), unit, named[a]);
    }
}

/// **The ring's case**: of a batched request whose request had `last` as its last step, `named`
/// begins with that step. Then `named[2]` stands three places before the first step that the row
/// runs.
pub proof fn lemma_three_back(
    step_graph: StepGraph,
    e: EdgeId,
    h: CellHistory,
    batches: Seq<Seq<BatchedRequest>>,
    k: int,
    b: int,
    last: u64,
    unit: int,
    named: Seq<StepId>,
)
    requires
        all_found(h) && 0 <= k < h.records.len() == batches.len() && !h.gone.contains(k),
        links_shown(step_graph, e, h, batches, k),
        chains_of(step_graph, e, batches[k]) && 0 <= b < batches[k].len(),
        batches[k][b].count > 0 && batches[k][b].count <= batches[k][b].chain.len()
            && is_step_before_run(batches[k][b], Some(last)),
        named.len() == 3 && named[0] == StepId(last as nat) && links_read(
            h.records[k],
            unit,
            named,
        ),
    ensures
        batches[k][b].chain.len() - batches[k][b].count >= 3,
        named[2] == batches[k][b].chain[batches[k][b].chain.len() - batches[k][b].count - 3],
{
    let (c, old) = (batches[k][b].chain, batches[k][b].chain.len() - batches[k][b].count);
    assert(is_chain_to(step_graph, c.last(), e, c)) by {
        reveal(chains_of);
        assert(batches[k][b].chain.len() > 0);
    }
    lemma_older_is_own(step_graph, e, h, batches, k, c, old - 1, unit, named, 2);
}

} // verus!
