//! Builds a [`SessionAllocations`] as a ghost value from its parts. Only the check that a session's
//! open premises do not contradict each other uses it. No code can run with such a value.
use super::*;

verus! {

/// `plan_fits` of every plan is the same as both of its clauses for every plan.
proof fn lemma_plans_fit(
    d: DeploymentData,
    hs: Seq<AllocationRange>,
    of: Ragged<usize>,
    os: Ragged<u64>,
)
    ensures
        (forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] plan_fits(d, hs, of@[p], os@[p], p))
            == (forall|p: int|
            0 <= p < d.plans@.len() ==> allocation_ranges_ok(
                d.plans@[p].frame,
                hs,
                #[trigger] of@[p],
            ) && offsets_fixed(d.plans@[p].frame, hs, of@[p], os@[p])),
{
    reveal(plan_fits);
    if forall|p: int| 0 <= p < d.plans@.len() ==> #[trigger] plan_fits(d, hs, of@[p], os@[p], p) {
        assert forall|p: int| 0 <= p < d.plans@.len() implies allocation_ranges_ok(
            d.plans@[p].frame,
            hs,
            #[trigger] of@[p],
        ) && offsets_fixed(d.plans@[p].frame, hs, of@[p], os@[p]) by {
            assert(plan_fits(d, hs, of@[p], os@[p], p));
        }
    }
}

/// The homes with these fields. `list`: the homes now. `bases`: for each plan its bases at startup,
/// the frame for its next record, and the allocations whose home gets a name. `made`: the homes at
/// startup. `log`: the homes in the order in which they got their names. `at`: the session, the
/// first address of the names, and the first address of the next one.
pub proof fn lemma_session_homes_of(
    list: Vec<AllocationRange>,
    of: Ragged<usize>,
    offsets: Ragged<u64>,
    bases: (Vec<StartupBases>, Vec<Option<InvocationFrame>>, Ragged<usize>),
    made: Seq<AllocationRange>,
    log: Seq<AllocationRange>,
    at: (SessionId, int, int),
) -> (x: SessionAllocations)
    ensures
        x.homes() == list@,
        x.at_open() == made,
        x.log() == log,
        x.allocation_ranges_of_plans() == of,
        forall|p: int| #[trigger] x.of_plan(p) == of@[p],
        x.first_name() == at.1,
        x.next_name() == at.2,
        forall|names: HostAddresses| #[trigger]
            x.follows(names) == (at.0 == names.sid() && at.1 == names.start() && at.2
                <= names.next()),
        forall|d: DeploymentData| #[trigger]
            x.fits(d) == {
                &&& ranges_apart(list@) && at.1 <= at.2
                &&& allocation_ranges_below(list@, at.2)
                &&& one_memory_apart(made) && allocation_ranges_below(made, at.1 - 1)
                &&& names_log_ok(list@, log, at.1, at.2)
                &&& allocation_ranges_since_open(d, made, list@, at.1)
                &&& kept_allocation_ranges_ok(d, of) && copied_allocation_ranges_ok(d, of)
                &&& of@.len() == d.plans@.len() && offsets@.len() == d.plans@.len()
                &&& forall|p: int|
                    0 <= p < d.plans@.len() ==> allocation_ranges_ok(
                        d.plans@[p].frame,
                        list@,
                        #[trigger] of@[p],
                    ) && offsets_fixed(d.plans@[p].frame, list@, of@[p], offsets@[p])
                &&& bases.0@.len() == d.plans@.len()
                &&& forall|p: int|
                    0 <= p < d.plans@.len() ==> bases_kept(
                        d.plans@[p].frame,
                        made,
                        of@[p],
                        offsets@[p],
                        #[trigger] bases.0@[p],
                    )
                &&& bases.2@.len() == d.plans@.len()
                &&& forall|p: int|
                    0 <= p < d.plans@.len() ==> sources_kept(made, of@[p], #[trigger] bases.2@[p])
                &&& bases.1@.len() == d.plans@.len()
                &&& forall|p: int|
                    0 <= p < d.plans@.len() ==> (#[trigger] bases.1@[p] matches Some(y) ==> x.lent(
                        d,
                        p,
                        y,
                        ISet::empty(),
                    ))
            },
{
    let x = SessionAllocations {
        list,
        allocation_homes: of,
        offsets,
        bases: bases.0,
        sources: bases.2,
        spare: bases.1,
        copied: 0,
        sid: Ghost(at.0),
        start: Ghost(at.1),
        next: Ghost(at.2),
        made: Ghost(made),
        log: Ghost(log),
    };
    assert forall|d: DeploymentData|
        #![trigger d.plans@]
        (forall|p: int|
            0 <= p < d.plans@.len() ==> #[trigger] plan_fits(d, list@, of@[p], offsets@[p], p)) == (
        forall|p: int|
            0 <= p < d.plans@.len() ==> allocation_ranges_ok(
                d.plans@[p].frame,
                list@,
                #[trigger] of@[p],
            ) && offsets_fixed(d.plans@[p].frame, list@, of@[p], offsets@[p])) by {
        lemma_plans_fit(d, list@, of, offsets);
    }
    x
}

} // verus!
