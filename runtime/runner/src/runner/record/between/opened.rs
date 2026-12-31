//! **What verified startup checked** of the handles (`handles_match_deployment`), and that they all
//! run one deployment (`runs_on`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports))]
use super::*;

verus! {

/// **Every handle was opened for its deployment**: each copy launch on its device carries the
/// backend's copy digest, the device runs kernels, and the hosts it serves are hosts.
#[verifier::opaque]
pub closed spec fn handles_match_deployment<B: Backend>(devs: Seq<B>) -> bool {
    forall|d: int| 0 <= d < devs.len() ==> device_open(#[trigger] devs[d])
}

/// Handle `h` was opened for its deployment.
spec fn device_open<B: Backend>(h: B) -> bool {
    let v = h.view();
    &&& copies_carry_on(v.deployment, v.device, B::copy_code())
    &&& is_device(v.deployment, v.device) && coral_spec::execution::plan_verifier::is_host(
        v.deployment.devices,
        v.host,
    )
    &&& forall|x: DeviceId| #[trigger]
        v.hosts.contains(x) ==> coral_spec::execution::plan_verifier::is_host(
            v.deployment.devices,
            x,
        )
}

/// **The sides run deployment `d`**: there is a device, and every handle is of `d`.
#[verifier::opaque]
pub closed spec fn runs_on<B: Backend>(s: Sides<B>, d: Deployment) -> bool {
    &&& s.devices().len() >= 1
    &&& forall|i: int|
        0 <= i < s.devices().len() ==> (#[trigger] s.devices()[i]).view().deployment == d
}

/// Every host that handle `i` serves is a host of the deployment.
pub(super) proof fn lemma_serves_hosts<B: Backend>(s: Sides<B>, d: Deployment, i: int, h: DeviceId)
    requires
        runs_on(s, d),
        handles_match_deployment(s.devices()),
        0 <= i < s.devices().len(),
        s.devices()[i].view().hosts.contains(h),
    ensures
        coral_spec::execution::plan_verifier::is_host(d.devices, h),
{
    reveal(runs_on);
    reveal(handles_match_deployment);
    assert(device_open(s.devices()[i]));
}

/// The host that fills each handle's slots is a host of the deployment, for a reader outside this
/// module.
pub proof fn lemma_home_is_host<B: Backend>(s: Sides<B>, d: Deployment, i: int)
    requires
        runs_on(s, d) && handles_match_deployment(s.devices()),
        0 <= i < s.devices().len(),
    ensures
        coral_spec::execution::plan_verifier::is_host(d.devices, s.devices()[i].view().host),
{
    reveal(runs_on);
    reveal(handles_match_deployment);
    assert(device_open(s.devices()[i]));
}

/// The sides still run deployment `d` as the logs grow.
pub proof fn lemma_runs_on_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, d: Deployment)
    requires
        runs_on(s0, d),
        grew(s0, s1),
    ensures
        runs_on(s1, d),
{
    reveal(runs_on);
    reveal(grew);
    reveal(same_handle);
    assert forall|i: int| 0 <= i < s1.devices().len() implies (
    #[trigger] s1.devices()[i]).view().deployment == d by {
        assert(same_handle(s0.devices()[i].view(), s1.devices()[i].view()));
    }
}

/// The sides run deployment `d` at the start, when every handle names it.
pub proof fn lemma_runs_on_new<B: Backend>(s: Sides<B>, d: Deployment)
    requires
        s.devices().len() >= 1,
        forall|i: int|
            0 <= i < s.devices().len() ==> (#[trigger] s.devices()[i]).view().deployment == d,
    ensures
        runs_on(s, d),
{
    reveal(runs_on);
}

/// What `runs_on` says of each handle, once each was opened.
pub proof fn lemma_runs_on<B: Backend>(s: Sides<B>, d: Deployment)
    requires
        runs_on(s, d),
        handles_match_deployment(s.devices()),
    ensures
        s.devices().len() >= 1,
        forall|i: int|
            0 <= i < s.devices().len() ==> (#[trigger] s.devices()[i]).view().deployment == d
                && is_device(d, s.devices()[i].view().device) && copies_carry_on(
                d,
                s.devices()[i].view().device,
                B::copy_code(),
            ),
{
    reveal(runs_on);
    reveal(handles_match_deployment);
}

/// Asks every handle what verified startup checked of it (`handles_match_deployment`).
pub fn ask_handles_match_deployment<B: Backend>(devs: &[B])
    requires
        forall|d: int| 0 <= d < devs@.len() ==> (#[trigger] devs@[d]).wf(),
    ensures
        handles_match_deployment(devs@),
{
    proof {
        reveal(handles_match_deployment);
    }
    let mut d: usize = 0;
    while d < devs.len()
        invariant
            d <= devs@.len(),
            forall|x: int| 0 <= x < devs@.len() ==> (#[trigger] devs@[x]).wf(),
            forall|x: int| 0 <= x < d ==> device_open(#[trigger] devs@[x]),
        decreases devs@.len() - d,
    {
        devs[d].opened();
        d += 1;
    }
}

/// Each handle is of a device that runs kernels, so of no host.
pub proof fn lemma_devices_are<B: Backend>(devs: Seq<B>)
    requires
        handles_match_deployment(devs),
    ensures
        forall|d: int|
            0 <= d < devs.len() ==> is_device(
                (#[trigger] devs[d]).view().deployment,
                devs[d].view().device,
            ),
{
    reveal(handles_match_deployment);
    assert forall|d: int| 0 <= d < devs.len() implies is_device(
        (#[trigger] devs[d]).view().deployment,
        devs[d].view().device,
    ) by {
        assert(device_open(devs[d]));
    }
}

/// `handles_match_deployment` stays while graphs are captured: it reads a handle's deployment,
/// device and hosts, and no graph.
pub proof fn lemma_open_captured<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        handles_match_deployment(s0.devices()),
        s1.devices().len() == s0.devices().len(),
        forall|d: int|
            #![trigger s1.devices()[d]]
            0 <= d < s0.devices().len() ==> {
                let (v, w) = (s0.devices()[d].view(), s1.devices()[d].view());
                w.deployment == v.deployment && w.device == v.device && w.host == v.host && w.hosts
                    == v.hosts
            },
    ensures
        handles_match_deployment(s1.devices()),
{
    reveal(handles_match_deployment);
    assert forall|d: int| 0 <= d < s1.devices().len() implies device_open(
        #[trigger] s1.devices()[d],
    ) by {
        assert(device_open(s0.devices()[d]));
    }
}

/// `handles_match_deployment` stays as the logs grow, since a handle keeps its deployment, its
/// device and its hosts.
pub proof fn lemma_open_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        handles_match_deployment(s0.devices()),
        grew(s0, s1),
    ensures
        handles_match_deployment(s1.devices()),
{
    lemma_grew_facts(s0, s1);
    reveal(handles_match_deployment);
    reveal(same_handle);
    assert forall|d: int| 0 <= d < s1.devices().len() implies device_open(
        #[trigger] s1.devices()[d],
    ) by {
        assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
    }
}

} // verus!
