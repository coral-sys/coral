//! **What an opened startup says of all its plans**, and that it says it still when their units
//! moved into a list.
use super::*;

verus! {

/// **No op reads a weight that is larger than it takes**, from `plans_opened`.
pub proof fn lemma_limits_opened<
    'a,
    F: CheckpointFormat,
    L: SessionLibrary,
    B: Backend,
    K: HostKernel<B>,
>(
    o: OpenedPlans<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    load: int,
    ck: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    leaves: (LinksV, LeafShapes),
)
    requires
        plans_opened::<F, L, B, K>(o, v, k, load, ck, leaves),
    ensures
        weights_within::<L::Ops>(v.raw(), o.spec_checked_checkpoint().weights()),
{
    reveal(plans_opened);
}

/// **If copies use the copy stream, each buffer that keeps pages or states has a location of its
/// own, and a step names states only by its record's words**, from `plans_opened`. It depends on
/// the library's own stores, so it is here and not in `opened_ok`.
pub proof fn lemma_kept_apart<
    'a,
    F: CheckpointFormat,
    L: SessionLibrary,
    B: Backend,
    K: HostKernel<B>,
>(
    o: OpenedPlans<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    load: int,
    ck: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    leaves: (LinksV, LeafShapes),
)
    requires
        plans_opened::<F, L, B, K>(o, v, k, load, ck, leaves) && o.spec_uses_copy_stream(),
    ensures
        one_place_each::<L::Kinds>(v.raw()) && states_named_by_record::<L::Kinds, K::Unit>(
            v.raw(),
            o.spec_plans(),
        ),
{
    reveal(plans_opened);
}

/// **A plan whose units moved is still opened**: a list of units says the same about its plan
/// wherever the units are.
proof fn lemma_plan_moved<'a, L: SessionLibrary, B: Backend, K: HostKernel<B>>(
    xy: (PlanOpened<K::Unit>, PlanOpened<K::Unit>),
    list: Seq<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    l: LinksV,
    hosts: Seq<u64>,
    p: int,
)
    requires
        plan_opened::<L, B, K>(xy.0, v, k, l, hosts, p),
        units_listed(xy.0, xy.1, list),
    ensures
        plan_opened::<L, B, K>(xy.1, v, k, l, hosts, p),
{
    let (x, y) = xy;
    reveal(units_listed);
    reveal(plan_opened);
    assert forall|i: int| #![trigger y.spec_host_units()[i]] 0 <= i < hosts.len() implies {
        let hu = y.spec_host_units()[i];
        &&& hu.deployment() == v.d()
        &&& hu.plan() == p as nat
        &&& hu.host() == DeviceId(hosts[i] as nat)
        &&& host_units_ok::<B, K>(hu, k)
        &&& host_units_match_policy::<B, K>(hu, k, v.pe().policy, v.pe().codecs)
    } by {
        assert(y.spec_host_units()[i].same(&x.spec_host_units()[i]));
        lemma_moved_units::<B, K>(
            x.spec_host_units()[i],
            y.spec_host_units()[i],
            k,
            v.pe().policy,
            v.pe().codecs,
        );
        reveal(HostUnits::same);
    }
    assert forall|n: int|
        0 <= n
            < y.spec_plan_host_reads().len() implies y.spec_host_units()[y.spec_read_hosts()[n] as int].has(
    y.spec_plan_host_reads()[n].0 as int, HostWork::Read(y.spec_plan_host_reads()[n].1)) by {
        let i = y.spec_read_hosts()[n] as int;
        assert(x.spec_host_units()[i].has(
            x.spec_plan_host_reads()[n].0 as int,
            HostWork::Read(x.spec_plan_host_reads()[n].1),
        ));
        assert(y.spec_host_units()[i].same(&x.spec_host_units()[i]));
        reveal(HostUnits::same);
    }
    // The writer depends only on the plan's places and uploads, and the tables only on its places
    // and kind.
    assert(y.spec_plan_invocation_kind() is Proposes ==> plain_opened(v.raw(), y, p)) by {
        reveal(plain_opened);
    }
    assert(tables_opened::<L::Kinds, K::Unit>(v.raw(), v.keys().parts, y, p)) by {
        reveal(tables_opened);
    }
    assert(readbacks_read_or_copied(y)) by {
        reveal(readbacks_read_or_copied);
        reveal(readbacks_match_reads);
        reveal(hosts_idle);
        reveal(HostUnits::same);
        assert forall|i: int, u: int, w: HostWork<K::Unit>|
            y.spec_plan_invocation_kind() is Copies && 0 <= i < y.spec_host_units().len() implies !(
        #[trigger] y.spec_host_units()[i].has(u, w)) by {
            assert(y.spec_host_units()[i].same(&x.spec_host_units()[i]));
            assert(!x.spec_host_units()[i].has(u, w));
        }
    }
}

/// The same for all plans of a startup, after `give_units`.
pub(in crate::session) proof fn lemma_plans_moved<
    'a,
    F: CheckpointFormat,
    L: SessionLibrary,
    B: Backend,
    K: HostKernel<B>,
>(
    o: (OpenedPlans<K::Unit>, OpenedPlans<K::Unit>),
    list: Seq<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    load: int,
    ck: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    leaves: (LinksV, LeafShapes),
)
    requires
        plans_opened::<F, L, B, K>(o.0, v, k, load, ck, leaves),
        o.1.spec_checked_checkpoint() == o.0.spec_checked_checkpoint() && o.1.spec_hosts()
            == o.0.spec_hosts() && o.1.spec_uses_copy_stream() == o.0.spec_uses_copy_stream()
            && o.1.spec_plans().len() == o.0.spec_plans().len(),
        forall|p: int|
            0 <= p < o.0.spec_plans().len() ==> units_listed(
                o.0.spec_plans()[p],
                #[trigger] o.1.spec_plans()[p],
                list,
            ),
    ensures
        plans_opened::<F, L, B, K>(o.1, v, k, load, ck, leaves),
{
    reveal(plans_opened);
    assert forall|p: int| 0 <= p < o.1.spec_plans().len() implies #[trigger] plan_opened::<L, B, K>(
        o.1.spec_plans()[p],
        v,
        k,
        leaves.0,
        o.1.spec_hosts(),
        p,
    ) by {
        assert(plan_opened::<L, B, K>(o.0.spec_plans()[p], v, k, leaves.0, o.0.spec_hosts(), p));
        lemma_plan_moved::<L, B, K>(
            (o.0.spec_plans()[p], o.1.spec_plans()[p]),
            list,
            v,
            k,
            leaves.0,
            o.0.spec_hosts(),
            p,
        );
    }
    assert(kinds_opened(o.1.spec_plans(), v.raw(), load)) by {
        reveal(kinds_opened);
        assert forall|p: int| 0 <= p < o.1.spec_plans().len() implies (
        #[trigger] o.1.spec_plans()[p]).spec_plan_invocation_kind() == opened_kind(
            v.raw(),
            p,
            p == load,
            o.1.spec_plans()[p].spec_one_request(),
        ) by {
            assert(units_listed(o.0.spec_plans()[p], o.1.spec_plans()[p], list));
            reveal(units_listed);
            assert(o.0.spec_plans()[p].spec_plan_invocation_kind() == opened_kind(
                v.raw(),
                p,
                p == load,
                o.0.spec_plans()[p].spec_one_request(),
            ));
        }
    }
    if o.1.spec_uses_copy_stream() {
        assert forall|p: int| 0 <= p < o.0.spec_plans().len() implies (
        #[trigger] o.1.spec_plans()[p]).spec_plan_invocation_kind()
            == o.0.spec_plans()[p].spec_plan_invocation_kind()
            && o.1.spec_plans()[p].spec_table_places()
            == o.0.spec_plans()[p].spec_table_places() by {
            assert(units_listed(o.0.spec_plans()[p], o.1.spec_plans()[p], list));
            reveal(units_listed);
        }
        lemma_copy_stream_eligible_moved(v.raw(), o.0.spec_plans(), o.1.spec_plans());
        lemma_states_named_by_record_moved::<L::Kinds, K::Unit>(
            v.raw(),
            o.0.spec_plans(),
            o.1.spec_plans(),
        );
    }
}

/// **What a startup says of every plan's pages and buffer part** (`pages_opened`,
/// `buffer_part_opened`, `buffer_parts_opened`), and that a plan's parameters are for the plan's
/// own kind.
pub proof fn lemma_opened_pages_and_buffer_part<
    'a,
    F: CheckpointFormat,
    L: SessionLibrary,
    B: Backend,
    K: HostKernel<B>,
>(
    o: OpenedPlans<K::Unit>,
    v: VerifiedDeployment<'a, L>,
    k: K,
    load: int,
    ck: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    leaves: (LinksV, LeafShapes),
)
    requires
        plans_opened::<F, L, B, K>(o, v, k, load, ck, leaves),
    ensures
        o.spec_plans().len() == v.raw().plans@.len(),
        forall|p: int|
            0 <= p < o.spec_plans().len() ==> pages_opened(
                v.raw(),
                p,
                (#[trigger] o.spec_plans()[p]).spec_params(),
            ),
        forall|p: int|
            0 <= p < o.spec_plans().len() ==> buffer_part_opened(
                v.raw(),
                (#[trigger] o.spec_plans()[p]).spec_params(),
            ),
        forall|p: int|
            0 <= p < o.spec_plans().len() ==> ((
            #[trigger] o.spec_plans()[p]).spec_params() matches Some(x) ==> x.kind
                == o.spec_plans()[p].spec_plan_invocation_kind()),
        forall|p: int|
            0 <= p < o.spec_plans().len() ==> ((
            #[trigger] o.spec_plans()[p]).spec_plan_invocation_kind() is Copies || names_no_number(
                v.raw(),
                p,
            )) && o.spec_plans()[p].spec_table_places().gives == !(
            o.spec_plans()[p].spec_plan_invocation_kind() is TakesValue),
        buffer_parts_opened(v.raw(), load),
{
    reveal(plans_opened);
    assert forall|p: int| 0 <= p < o.spec_plans().len() implies pages_opened(
        v.raw(),
        p,
        (#[trigger] o.spec_plans()[p]).spec_params(),
    ) && buffer_part_opened(v.raw(), o.spec_plans()[p].spec_params()) && (
    o.spec_plans()[p].spec_params() matches Some(x) ==> x.kind
        == o.spec_plans()[p].spec_plan_invocation_kind()) && (
    o.spec_plans()[p].spec_plan_invocation_kind() is Copies || names_no_number(v.raw(), p))
        && o.spec_plans()[p].spec_table_places().gives == !(
    o.spec_plans()[p].spec_plan_invocation_kind() is TakesValue) by {
        assert(plan_opened::<L, B, K>(o.spec_plans()[p], v, k, leaves.0, o.spec_hosts(), p));
        reveal(plan_opened);
        reveal(params_opened);
    }
}

} // verus!
