//! **The client leaves and who fills them**, checked at the start.
use super::*;

verus! {

/// Each plan has one kind of leaf noted for each entry fact.
proof fn lemma_leaves_counted<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: VerifiedStartup<'a, L, R, F, B, K>)
    requires
        plans_opened::<F, L, B, K>(
            o.spec_opened_plans(),
            o.served(),
            o.host_kernel(),
            o.opened_from().load_plan as int,
            (o.opened_from().files, o.opened_from().pins),
            (
                R::links(o.step_rule().words()),
                leaf_shapes::<L::Ops, R>(o.step_rule(), o.opened_from().row_shape),
            ),
        ),
    ensures
        o.spec_opened_plans().spec_plans().len() == o.served().raw().plans@.len(),
        forall|q: int|
            0 <= q < o.spec_opened_plans().spec_plans().len() ==> (
            #[trigger] o.spec_opened_plans().spec_plans()[q]).spec_plan_entry_facts().kinds().len()
                == o.served().raw().plans@[q].entry@.len(),
{
    let (ps, l, d) = (o.spec_opened_plans(), R::links(o.step_rule().words()), o.served().raw());
    assert(ps.spec_plans().len() == d.plans@.len()) by {
        reveal(plans_opened);
    }
    assert forall|q: int| 0 <= q < d.plans@.len() implies (
    #[trigger] ps.spec_plans()[q]).spec_plan_entry_facts().kinds().len()
        == d.plans@[q].entry@.len() by {
        assert(plan_opened::<L, B, K>(
            ps.spec_plans()[q],
            o.served(),
            o.host_kernel(),
            l,
            ps.spec_hosts(),
            q,
        )) by {
            reveal(plans_opened);
        }
        reveal(plan_opened);
        ps.spec_plans()[q].spec_plan_entry_facts().lemma_len();
    }
}

/// **Checks the filler**: what the input leaf of a step holds where only the GPU has the step's
/// token. It must not be a token of the rule, and it must be the same number to the step schema and
/// to each plan that states the leaf (`check_filler`). A rule without a feed edge has no such leaf.
/// No proof rests on this check: where a step has a parent on the feed edge, its input is that
/// parent's output, whatever the leaf holds.
pub(super) fn check_fillers<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'a, L, R, F, B, K>, rule: &R, links: &Links, g: &StepSchema) -> (r: Result<
    (),
    FillerRefusal,
>) {
    if g.rule.feed.is_none() {
        return Ok(());
    }
    o.facts();
    let d = o.deployment().data();
    proof {
        lemma_leaves_counted(*o);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && *d == o.served().raw(),
            o.spec_opened_plans().spec_plans().len() == d.plans@.len(),
            forall|q: int|
                0 <= q < o.spec_opened_plans().spec_plans().len() ==> (
                #[trigger] o.spec_opened_plans().spec_plans()[q]).spec_plan_entry_facts().kinds().len()
                    == d.plans@[q].entry@.len(),
        decreases d.plans@.len() - q,
    {
        let (entry, leaves) = (&d.plans[q].entry, o.plans().plan(q).plan_entry_facts());
        let mut x: usize = 0;
        while x < entry.len()
            invariant
                x <= entry@.len() && leaves.kinds().len() == entry@.len(),
            decreases entry@.len() - x,
        {
            if let (AssertData::Stores { target, .. }, EntryKind::ClientLeaf { word }) = (
                &entry[x],
                leaves.kind(x),
            ) {
                if target.node.base.0 == links.input_node.0 {
                    check_filler::<L::Ops, R>(
                        rule,
                        g.filler_bytes(),
                        &g.input_form,
                        TensorCodec::Int(word),
                    )?;
                }
            }
            x += 1;
        }
        q += 1;
    }
    Ok(())
}

/// **The leaves that the rule gives for a request and that a plan of batch tokens reads**, each
/// once: they are kept for a request from its admission on. One that cannot be kept is refused by
/// name, with its plan.
pub(super) fn leaves_kept<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
>(o: &VerifiedStartup<'a, L, R, F, B, K>, rule: &R, links: &Links) -> (r: Result<
    Vec<NodeIx>,
    SessionRefused,
>)
    requires
        links@ == R::links(rule.words()),
    ensures
        r matches Ok(v) ==> leaves_asked::<L::Ops, R>(*rule, v@),
        r matches Err(e) ==> e is RequestLeaf,
{
    o.facts();
    let d = o.deployment().data();
    let mut v: Vec<NodeIx> = Vec::new();
    proof {
        lemma_leaves_counted(*o);
        reveal(leaves_asked);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && *d == o.served().raw() && links@ == R::links(rule.words())
                && leaves_asked::<L::Ops, R>(*rule, v@),
            o.spec_opened_plans().spec_plans().len() == d.plans@.len(),
            forall|q: int|
                0 <= q < o.spec_opened_plans().spec_plans().len() ==> (
                #[trigger] o.spec_opened_plans().spec_plans()[q]).spec_plan_entry_facts().kinds().len()
                    == d.plans@[q].entry@.len(),
        decreases d.plans@.len() - q,
    {
        let (entry, leaves) = (&d.plans[q].entry, o.plans().plan(q).plan_entry_facts());
        let tokens = matches!(o.plans().plan(q).plan_invocation_kind(), InvocationKind::Tokens);
        let mut x: usize = 0;
        while tokens && x < entry.len()
            invariant
                x <= entry@.len() && leaves.kinds().len() == entry@.len() && links@ == R::links(
                    rule.words(),
                ) && leaves_asked::<L::Ops, R>(*rule, v@),
            decreases entry@.len() - x,
        {
            if let (AssertData::Stores { target, .. }, EntryKind::ClientLeaf { word }) = (
                &entry[x],
                leaves.kind(x),
            ) {
                let leaf = target.node.base;
                if let Err(why) = take_leaf::<L::Ops, R>(rule, links, (leaf, word), &mut v) {
                    return Err(SessionRefused::RequestLeaf { plan: q, leaf: leaf.0, why });
                }
            }
            x += 1;
        }
        q += 1;
    }
    Ok(v)
}

} // verus!
