//! **An opened path is in order**: its staging slots and its homes.
use super::*;

verus! {

// ---------------------------------------------------------------- A path that has just opened
/// **`slots_right` holds for a new path**, on any number of GPUs, if the slots are the arena's,
/// have no evidence yet, and are enough.
pub(in crate::session::path) proof fn lemma_slots_open<B: Backend>(
    of: SlotCountInputs,
    sides: Sides<B>,
    free: Seq<TransferSlots<B>>,
    depth: nat,
    made: Seq<AllocationRange>,
)
    requires
        sides.inv() && sides.live() && depth >= 1,
        forall|d: int|
            0 <= d < sides.devices().len() ==> run_log((#[trigger] sides.devices()[d]).view()).len()
                == 0,
        forall|j: int|
            0 <= j < sides.hosts().len() ==> (#[trigger] sides.hosts()[j]).log().len() == 0,
        forall|d: int, j: int|
            0 <= d < free.len() && 0 <= j < free[d].stage@.len() ==> (
            #[trigger] free[d].stage@[j]).last@ is None,
        forall|d: int, j: int|
            0 <= d < free.len() && 0 <= j < free[d].reads@.len() ==> (
            #[trigger] free[d].reads@[j]).last@ is None,
        slots_ready_for_record(sides, free, 0) && slots_last(
            sides,
            (Seq::empty(), Seq::empty()),
            free,
        ) && slots_apart(free),
        slots_owned(of.0, free, Seq::empty(), sides.arena().given(), made),
        slots_on_rows(of.0, sides.devices(), free, Seq::empty(), Seq::empty()),
        slots_enough(of, sides.devices(), free, (Seq::empty(), Seq::empty()), (depth, 0)),
        host_cache_slots_valid(sides, (Seq::empty(), Seq::empty()), free, Seq::empty(), 0),
    ensures
        slots_right(
            of,
            sides,
            (Seq::empty(), Seq::empty(), Seq::empty()),
            free,
            (Seq::empty(), Seq::empty(), Seq::empty()),
            (depth, 0),
            made,
        ),
{
    lemma_rests_open(sides);
    lemma_last_open(sides, Seq::<TransferSlots<B>>::empty());
    reveal(slots_right);
    assert(slots_at_ranges(of.0, Seq::empty(), made)) by {
        reveal(slots_at_ranges);
    }
    assert(evidence_listed(sides, free, Seq::empty(), Seq::empty())) by {
        reveal(evidence_listed);
    }
    reveal(out_in_order);
    reveal(submission_tickets_current);
    reveal(landed_right);
    reveal(reads_last);
    lemma_readers_open(sides, record_start(0));
    lemma_steps_none::<B>();
}

/// **`record_ranges_right` holds for a new path**: it has no record, so this is only what startup
/// checked.
pub proof fn lemma_homes_open(
    d: Deployment,
    raw: DeploymentData,
    load: int,
    homes: SessionAllocations,
    placed: SessionPlaces,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
)
    requires
        homes.fits(raw) && memory_of(raw, placed, homes.allocation_ranges_of_plans())
            && placed.start == homes.first_name(),
        homes.log().len() == 0,
        unwritten_placed(
            raw,
            homes.allocation_ranges_of_plans(),
            homes.at_open(),
            Some(load as usize),
        ),
        sources_unwritten(raw, homes.allocation_ranges_of_plans(), homes.at_open()),
        pools_fit(raw, pools.0) && pools_sized(pools.0, pools.1) && pools_whole(raw, pools.0),
    ensures
        record_ranges_right(d, raw, load, homes, placed, Seq::empty(), pools),
{
    let r = run_with_records(d, Seq::empty());
    assert(r.invocations.len() == 0) by {
        reveal(plans_run);
        lemma_written_shape(d, Seq::empty(), r.trace, arbitrary::<BodyValues>());
    }
    reveal(record_ranges_right);
    reveal(ranges_from_open);
    reveal(records_placed);
    assert(names_unique_to_records(r, placed, homes.log())) by {
        assert(homes.log() == Seq::<AllocationRange>::empty());
        lemma_no_names(r, placed);
        reveal(names_unique_to_records);
    }
    reveal(marked_ranges);
}

} // verus!
