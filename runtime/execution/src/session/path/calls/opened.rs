//! **What opening a path, loading it and waiting for the load guarantee outside the path**, in open
//! terms, as `given` does for the other calls.
use super::*;
#[cfg(verus_keep_ghost)]
use {
    super::waited::lemma_later_trans, crate::session::opened::CheckedLoadPlan,
    crate::session::pinned_ingress::lemma_load_fix,
    coral_runtime_runner::loader::entry::weight_buffer_bytes,
    coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile,
};

verus! {

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// **The path's invariant includes all that a path keeps between its calls.**
    pub proof fn lemma_inv_state(&self)
        requires
            self.inv(),
        ensures
            path_state(self.view(), self.startup().served().d()),
    {
    }
}

/// **A path that was just opened is live and has nothing in flight.**
pub proof fn lemma_opened_idle<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    table: PathTables,
    shapes: Seq<(int, int)>,
    pools: Seq<int>,
    depth: nat,
)
    requires
        open_gives(p, table, shapes, pools, depth),
    ensures
        p.sides.live() && p.next == 0 && p.finished_records == 0 && p.in_flight.len() == 0
            && p.landed.len() == 0,
        p.tables == initial_table_notes(shapes, pools) && p.depth == depth,
{
    reveal(open_gives);
}

/// **The weights of the opened files are what `load_weights` asks for**: `weights` has each fact's
/// buffer with the bytes of its weight, in the order of the facts, and no buffer twice.
pub proof fn lemma_files_asked<B: Backend, K: HostKernel<B>, F: CheckpointFormat>(
    p: PathView<B, K>,
    o: CheckedLoadPlan,
    files: Seq<CheckpointFile<F>>,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
)
    requires
        p.load == loaded_weights(o, files),
        weights.len() == o.facts().len(),
        forall|n: int|
            0 <= n < weights.len() ==> {
                let x = o.facts()[n];
                (#[trigger] weights[n]).0 == x.1.buffer && weights[n].1@ == weight_buffer_bytes(
                    files,
                    o.places().of(x.0 as int),
                    x.1,
                )
            },
        forall|i: int, j: int|
            0 <= i < j < weights.len() ==> (#[trigger] weights[i]).0 != (#[trigger] weights[j]).0,
    ensures
        load_asks(p, weights),
{
    lemma_load_fix(o, files);
    let load = p.load;
    assert forall|x: int| #![trigger load.facts[x]] 0 <= x < load.facts.len() implies weights[x].0
        == load.facts[x].0.0 && weights[x].1@ == load.facts[x].1 by {
        let y = o.facts()[x];
        assert(weights[x].0 == y.1.buffer);
    }
    lemma_each_asked(p, weights);
}

/// `load_asks`, if weight `n` is for fact `n`.
proof fn lemma_each_asked<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    weights: Seq<(u64, AllocationSourceBytes<'static>)>,
)
    requires
        weights.len() == p.load.facts.len(),
        forall|x: int|
            #![trigger p.load.facts[x]]
            0 <= x < p.load.facts.len() ==> weights[x].0 == p.load.facts[x].0.0 && weights[x].1@
                == p.load.facts[x].1,
        forall|i: int, j: int|
            0 <= i < j < weights.len() ==> (#[trigger] weights[i]).0 != (#[trigger] weights[j]).0,
    ensures
        load_asks(p, weights),
{
    let load = p.load;
    assert forall|x: int| #![trigger load.facts[x]] 0 <= x < load.facts.len() implies exists|n: int|

        0 <= n < weights.len() && (#[trigger] weights[n]).0 == load.facts[x].0.0 && weights[n].1@
            == load.facts[x].1 by {
        let w = weights[x];
        assert(w.0 == load.facts[x].0.0 && w.1@ == load.facts[x].1);
    }
    // The goal's index stands only inside its inner quantifier. Mentioning one weight lets the
    // solver instantiate it.
    if weights.len() > 0 {
        assert(weights[0].0 == load.facts[0].0.0);
    }
    assert(all_weights_given(load, weights)) by {
        reveal(all_weights_given);
    }
    assert forall|n: int| 0 <= n < weights.len() implies exists|x: int|
        0 <= x < load.facts.len() && (#[trigger] load.facts[x]).0.0 == (
        #[trigger] weights[n]).0 by {
        assert(load.facts[n].0.0 == weights[n].0);
    }
    assert(load_asks(p, weights)) by {
        reveal(load_asks);
    }
}

/// **After the second look, nothing of the load is left**: nothing in flight and no outbox. `p`:
/// the path before the load, after it, after its record was seen, and after the second look.
pub proof fn lemma_load_rests<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>, PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables, PathTables, PathTables),
    steps: InvocationSteps,
    k: u64,
)
    requires
        load_gives((p.0, p.1), (tables.0, tables.1), steps, Ok(())),
        wait_gives((p.1, p.2), (tables.1, tables.2), true, Ok(Some(k))),
        wait_gives((p.2, p.3), (tables.2, tables.3), false, Ok(None)),
    ensures
        p.3.next == 1 && p.3.in_flight.len() == 0 && p.3.landed.len() == 0 && p.3.sides.live(),
{
    reveal(load_gives);
    reveal(wait_gives);
    assert(lasts_of(p.1.in_flight).len() == p.1.in_flight.len());
}

/// **A load that was waited for has finished.** `p`: the path before the load, after it, after its
/// record was seen, after a second look, which answers only if no outbox waits, and after its slots
/// were released (`PathParts::release_load_staging`). So the load read nothing back, and the first
/// record was seen finished.
pub proof fn lemma_load_finished<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>, PathView<B, K>, PathView<B, K>, PathView<B, K>),
    tables: (PathTables, PathTables, PathTables, PathTables, PathTables),
    steps: InvocationSteps,
    k: u64,
)
    requires
        load_gives((p.0, p.1), (tables.0, tables.1), steps, Ok(())),
        wait_gives((p.1, p.2), (tables.1, tables.2), true, Ok(Some(k))),
        wait_gives((p.2, p.3), (tables.2, tables.3), false, Ok(None)),
        wait_gives((p.3, p.4), (tables.3, tables.4), false, Ok(None)),
    ensures
        path_later(p.0, p.1) && path_later(p.1, p.4) && p.4.lists == p.1.lists && p.4.tables
            == p.1.tables,
        p.4.next == 1 && p.4.finished_records == 1 && p.4.in_flight.len() == 0 && p.4.landed.len()
            == 0 && p.4.sides.live(),
{
    let (p0, p1, p2, p3, p4) = p;
    reveal(load_gives);
    reveal(wait_gives);
    lemma_later_trans(p1, p2, p3);
    lemma_later_trans(p1, p3, p4);
    assert(lasts_of(p1.in_flight).len() == p1.in_flight.len());
    assert(lasts_of(p1.in_flight)[0] == 0);
}

} // verus!
