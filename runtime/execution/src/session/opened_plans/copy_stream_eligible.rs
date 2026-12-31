//! **Whether the copies to and from the host's memory use the copy stream**
//! (`check_copy_stream_eligible`), decided once at verified startup from the plans.
//!
//! With a queue for copies, no step waits for a copy that it does not need. But one queue no longer
//! orders steps and copies, so `copy_stream_eligible` requires what makes them safe side by side:
//!
//! One GPU. A record waits for the other queue by a completion that the host saw, and a completion
//! is of one GPU.
//!
//! One launch for each event of every plan. An event with a launch on each of several GPUs could
//! run its part on one GPU, beside a copy, before the rest is submitted.
//!
//! No kept page in a plan that only proposes. Its records do not state which pages they use, so it
//! must read no byte of the kept pages (`names_no_page`); that it stores none, every startup
//! checks. No copy moves what it keeps for itself.
//!
//! Pages named by the record. A step reads its table, and a copy its numbers. So a plan that does
//! not copy names only the pages of its record's own batched requests and no other byte of a pool,
//! and the load and the table updates name none (`names::concurrent_page_copies`). A plan that
//! copies names whole units by its record's numbers (`blocks`). For the whole deployment, verified
//! startup also checks that each kept buffer has a location of its own (`kept_apart`).
//!
//! At most one store of pages for each plan. A window frees a page while a step that writes it may
//! still run, and on a queue of its own a copy of that page would not wait for the step. This is
//! checked for each plan and not for the server's stores together. That is enough, since every step
//! of a model with a window reads both stores, so its plan has two.
//!
//! If one of these fails, nothing is refused: the copies stay on the steps' queue, which orders
//! them. The first condition that failed is kept by name (`CopyStreamRefusal`).
use super::blocks::check_blocks;
#[cfg(verus_keep_ghost)]
use super::blocks::blocks_said;
use super::stays::CopyStreamRefusal;
use super::PlanOpened;
use crate::session::names::concurrent_page_copies::{check_concurrent_page_copies, check_names_no_page};
#[cfg(verus_keep_ghost)]
use crate::session::names::concurrent_page_copies::{allows_concurrent_page_copies, names_no_page};
use coral_runtime_table_checks::frame_names::kind::{has_no_batched_request, InvocationKind};
use coral_plan_ir::data::{DeploymentData, DeviceKindData};
use coral_plan_dataflow::kept_cache_writes::{caches_of, PagedCacheLayoutData};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::frame_names::kind::kind_has_no_batched_request,
    coral_runtime_table_checks::staged_facts::table_open::contract_at,
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_dataflow::kept_cache_writes::caches_listed,
    coral_plan_verifier::verify::readout_facts,
    coral_runtime_runner::runner::order::two_queues::lone_launches,
    coral_plan_ir::facts::lemma_event_den,
    coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
    coral_runtime_plugin::plugin::backend::is_device,
    coral_spec::execution::plan_verifier::{contract_of, plan_event, Deployment},
    coral_spec::execution::memory::DeviceId,
};

verus! {

/// The deployment has at most one GPU.
#[verifier::opaque]
pub open spec fn one_gpu(d: Deployment) -> bool {
    forall|a: DeviceId, b: DeviceId| #[trigger]
        is_device(d, a) && #[trigger] is_device(d, b) ==> a == b
}

/// What is required of the opened plan `po`, plan `p` of the deployment. If it only proposes, it
/// names no page of the kept caches; it may keep rows of its own by its own tables. If it copies,
/// it names whole units by its record's numbers. Any other plan reads the pools only by its
/// record's own tables, and if its records have no batched request, it has no such table. A plan
/// that does not only propose has tables of at most one store of pages.
// verus-lint: allow(no-new-open-spec): three implications by the plan's kind, which a proof about one plan reads
pub open spec fn plan_keeps<U>(d: DeploymentData, po: PlanOpened<U>, p: int) -> bool {
    &&& po.spec_plan_invocation_kind() is Proposes ==> names_no_page(d, p)
    &&& po.spec_plan_invocation_kind() is Copies ==> blocks_said(d, p)
    &&& !(po.spec_plan_invocation_kind() is Proposes) ==> po.spec_table_places().cells@.len() <= 1
        && (!(po.spec_plan_invocation_kind() is Copies) ==> allows_concurrent_page_copies(
        d,
        p,
        po.spec_table_places(),
    ) && (kind_has_no_batched_request(po.spec_plan_invocation_kind())
        ==> po.spec_table_places().cells@.len() == 0))
}

/// **What holds of a deployment whose copies use the copy stream**: it has one GPU, each event of
/// every plan is one launch, and every plan satisfies `plan_keeps`.
#[verifier::opaque]
pub open spec fn copy_stream_eligible<U>(d: DeploymentData, plans: Seq<PlanOpened<U>>) -> bool {
    &&& one_gpu(d.den()) && lone_launches(d.den())
    &&& forall|p: int| 0 <= p < plans.len() ==> plan_keeps(d, #[trigger] plans[p], p)
}

/// `copy_stream_eligible` depends only on the plans' kinds and places, so it still holds after the
/// host units moved to the session's list.
pub(super) proof fn lemma_copy_stream_eligible_moved<U>(
    d: DeploymentData,
    a: Seq<PlanOpened<U>>,
    b: Seq<PlanOpened<U>>,
)
    requires
        copy_stream_eligible(d, a) && a.len() == b.len(),
        forall|p: int|
            0 <= p < a.len() ==> (#[trigger] b[p]).spec_plan_invocation_kind()
                == a[p].spec_plan_invocation_kind() && b[p].spec_table_places()
                == a[p].spec_table_places(),
    ensures
        copy_stream_eligible(d, b),
{
    reveal(copy_stream_eligible);
    assert forall|p: int| 0 <= p < b.len() implies plan_keeps(d, #[trigger] b[p], p) by {
        assert(plan_keeps(d, a[p], p));
    }
}

/// Decides `one_gpu`.
fn has_one_gpu(d: &DeploymentData) -> (r: bool)
    ensures
        r ==> one_gpu(d.den()),
{
    let mut one: Option<usize> = None;
    let mut x: usize = 0;
    while x < d.devices.len()
        invariant
            x <= d.devices@.len(),
            forall|y: int|
                0 <= y < x && !((#[trigger] d.devices@[y]).kind is Host) ==> one == Some(
                    y as usize,
                ),
        decreases d.devices@.len() - x,
    {
        if !matches!(d.devices[x].kind, DeviceKindData::Host) {
            if one.is_some() {
                return false;
            }
            one = Some(x);
        }
        x += 1;
    }
    proof {
        reveal(DeploymentData::den);
        reveal(one_gpu);
        let c = d.den();
        assert forall|a: DeviceId, b: DeviceId| #[trigger]
            is_device(c, a) && #[trigger] is_device(c, b) implies a == b by {
            assert(c.devices[a.0 as int] == d.devices@[a.0 as int].den() && c.devices[b.0 as int]
                == d.devices@[b.0 as int].den());
            assert(!(d.devices@[a.0 as int].kind is Host) && !(
            d.devices@[b.0 as int].kind is Host));
        }
    }
    true
}

/// Every event of unit `u` of plan `p`, as data, is one launch.
#[verifier::opaque]
spec fn unit_lone(d: DeploymentData, p: int, u: int) -> bool {
    &&& d.plans@[p].units@[u].contract.0 < d.contracts@.len()
    &&& forall|j: int|
        0 <= j < contract_at(d, p, u).events@.len() ==> (#[trigger] contract_at(
            d,
            p,
            u,
        ).events@[j]).launches@.len() == 1
}

/// Decides `lone_launches`.
fn has_lone_launches(d: &DeploymentData) -> (r: bool)
    ensures
        r ==> lone_launches(d.den()),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
            forall|q: int, u: int|
                0 <= q < p && 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_lone(*d, q, u),
        decreases d.plans@.len() - p,
    {
        let units = &d.plans[p].units;
        let mut u: usize = 0;
        while u < units.len()
            invariant
                p < d.plans@.len() && u <= units@.len() && units@ == d.plans@[p as int].units@,
                forall|v: int| 0 <= v < u ==> #[trigger] unit_lone(*d, p as int, v),
            decreases units@.len() - u,
        {
            let k = units[u].contract.0 as usize;
            if k as u64 != units[u].contract.0 || k >= d.contracts.len() {
                return false;
            }
            let c = &d.contracts[k];
            assert(*c == contract_at(*d, p as int, u as int));
            let mut j: usize = 0;
            while j < c.events.len()
                invariant
                    j <= c.events@.len(),
                    forall|i: int| 0 <= i < j ==> (#[trigger] c.events@[i]).launches@.len() == 1,
                decreases c.events@.len() - j,
            {
                if c.events[j].launches.len() != 1 {
                    return false;
                }
                j += 1;
            }
            assert(unit_lone(*d, p as int, u as int)) by {
                reveal(unit_lone);
            }
            u += 1;
        }
        p += 1;
    }
    proof {
        lemma_lone_den(*d);
    }
    true
}

/// `lone_launches` of the deployment, from `unit_lone` of every unit of its data.
proof fn lemma_lone_den(d: DeploymentData)
    requires
        forall|q: int, u: int|
            0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_lone(
                d,
                q,
                u,
            ),
    ensures
        lone_launches(d.den()),
{
    let c = d.den();
    reveal(lone_launches);
    assert forall|q: nat, u: int, j: int| #[trigger]
        plan_event(c, q, u, j) && q < c.plans.len() implies contract_of(
        c,
        q,
        u,
    ).events[j].launches.len() == 1 by {
        assert(c.plans.len() == d.plans@.len() && c.plans[q as int] == d.plans@[q as int].den())
            by {
            reveal(DeploymentData::den);
        }
        lemma_plan_den(d.plans@[q as int]);
        assert(unit_lone(d, q as int, u));
        reveal(unit_lone);
        lemma_unit_contract(d, q as int, u);
        let k = contract_at(d, q as int, u);
        lemma_contract_den(k);
        lemma_event_den(k.events@[j]);
    }
}

/// Whether some plan copies. `kinds`: what each plan's records do.
fn some_copy(kinds: &[InvocationKind]) -> (r: bool) {
    let mut p: usize = 0;
    while p < kinds.len()
        invariant
            p <= kinds@.len(),
        decreases kinds@.len() - p,
    {
        if matches!(kinds[p], InvocationKind::Copies) {
            return true;
        }
        p += 1;
    }
    false
}

/// **The checks for the copy stream that concern the whole deployment `d`**: some plan copies,
/// there is one GPU, and each event is one launch. `kinds`: what each plan's records do. The
/// conditions on each plan are checked by `check_copy_stream_eligible`.
pub fn check_copy_stream(d: &DeploymentData, kinds: &[InvocationKind]) -> (r: Result<
    (),
    CopyStreamRefusal,
>)
    ensures
        r is Ok ==> one_gpu(d.den()) && lone_launches(d.den()),
{
    if !some_copy(kinds) {
        return Err(CopyStreamRefusal::NoCopy);
    }
    if !has_one_gpu(d) {
        return Err(CopyStreamRefusal::Gpus);
    }
    if !has_lone_launches(d) {
        return Err(CopyStreamRefusal::Joint);
    }
    Ok(())
}

/// Checks `plan_keeps` for plan `p`. `cs`: the kept caches of the plans.
fn keeps<U>(d: &DeploymentData, po: &PlanOpened<U>, p: usize, cs: &Vec<PagedCacheLayoutData>) -> (r:
    Result<(), CopyStreamRefusal>)
    requires
        input_bounds_ok(*d) && p < d.plans@.len() && caches_listed(*d, cs@),
    ensures
        r is Ok ==> plan_keeps(*d, *po, p as int),
{
    if matches!(po.plan_invocation_kind(), InvocationKind::Proposes) {
        return if check_names_no_page(d, p, cs) {
            Ok(())
        } else {
            Err(CopyStreamRefusal::Proposes { plan: p })
        };
    }
    if po.table_places().cells.len() > 1 {
        return Err(CopyStreamRefusal::Stores { plan: p });
    }
    match po.plan_invocation_kind() {
        InvocationKind::Copies => if check_blocks(d, p).is_ok() {
            Ok(())
        } else {
            Err(CopyStreamRefusal::Block { plan: p })
        },
        k => if (!has_no_batched_request(k) || po.table_places().cells.is_empty())
            && check_concurrent_page_copies(d, p, po.table_places(), cs) {
            Ok(())
        } else {
            Err(CopyStreamRefusal::Read { plan: p })
        },
    }
}

/// Checks `copy_stream_eligible` for the opened plans. `kinds`: what the records of each plan do.
pub(super) fn check_copy_stream_eligible<U>(
    d: &DeploymentData,
    plans: &[PlanOpened<U>],
    kinds: &[InvocationKind],
) -> (r: Result<(), CopyStreamRefusal>)
    requires
        readout_facts(*d) && plans@.len() == d.plans@.len(),
    ensures
        r is Ok ==> copy_stream_eligible(*d, plans@),
{
    check_copy_stream(d, kinds)?;
    let Ok(cs) = caches_of(d, &mut 0) else {
        return Err(CopyStreamRefusal::Caches);
    };
    proof {
        reveal(readout_facts);
    }
    let mut p: usize = 0;
    while p < plans.len()
        invariant
            input_bounds_ok(*d) && plans@.len() == d.plans@.len() && caches_listed(*d, cs@),
            p <= plans@.len() && forall|q: int|
                0 <= q < p ==> plan_keeps(*d, #[trigger] plans@[q], q),
        decreases plans@.len() - p,
    {
        keeps(d, &plans[p], p, &cs)?;
        p += 1;
    }
    proof {
        reveal(copy_stream_eligible);
    }
    Ok(())
}

/// Control: a deployment with two GPUs is not eligible.
proof fn lemma_two_gpus_refused<U>(
    d: DeploymentData,
    plans: Seq<PlanOpened<U>>,
    a: DeviceId,
    b: DeviceId,
)
    requires
        is_device(d.den(), a) && is_device(d.den(), b) && a != b,
    ensures
        !copy_stream_eligible(d, plans),
{
    reveal(copy_stream_eligible);
    reveal(one_gpu);
}

/// Control: a deployment with an event of two launches is not eligible.
proof fn lemma_joint_refused<U>(d: DeploymentData, plans: Seq<PlanOpened<U>>, at: (nat, int, int))
    requires
        at.0 < d.den().plans.len() && plan_event(d.den(), at.0, at.1, at.2),
        contract_of(d.den(), at.0, at.1).events[at.2].launches.len() == 2,
    ensures
        !copy_stream_eligible(d, plans),
{
    reveal(copy_stream_eligible);
    reveal(lone_launches);
}

/// Control: a deployment with a plan that keeps pages in two stores is not eligible. A plan that
/// only proposes may have tables of its own as well, since none of them is for a kept page.
proof fn lemma_two_stores_refused<U>(d: DeploymentData, plans: Seq<PlanOpened<U>>, p: int)
    requires
        0 <= p < plans.len() && !(plans[p].spec_plan_invocation_kind() is Proposes)
            && plans[p].spec_table_places().cells@.len() == 2,
    ensures
        !copy_stream_eligible(d, plans),
{
    reveal(copy_stream_eligible);
    assert(!plan_keeps(d, plans[p], p));
}

/// Control: a deployment is not eligible if a plan that only proposes names a page of the model,
/// for example by reading a cell of a kept cache's pool.
proof fn lemma_proposing_reader_refused<U>(d: DeploymentData, plans: Seq<PlanOpened<U>>, p: int)
    requires
        0 <= p < plans.len() && plans[p].spec_plan_invocation_kind() is Proposes && !names_no_page(
            d,
            p,
        ),
    ensures
        !copy_stream_eligible(d, plans),
{
    reveal(copy_stream_eligible);
    assert(!plan_keeps(d, plans[p], p));
}

} // verus!
