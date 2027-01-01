//! **The root of the small servers picks what the served root picks**, but for the kernels, which a
//! test puts in: a pick that is changed in one of them alone does not compile here.
use coral_device_tpu::{MeshTarget, TpuKernels, V6e};
use coral_runtime_serving::{MultiGpuLimits, RootPicks};
use coral_shared_tpu_v6e::MeshV6e;
use coral_tpu_sim_root::PutInRoot;
use coral_device_tpu_vendor::TpuVendor;

type Small = PutInRoot<MeshTarget<TpuVendor<V6e>, V6e>, TpuKernels<V6e>>;

trait Is<T> {}
impl<T> Is<T> for T {}

fn is<A: Is<B>, B>() {}

#[test]
fn each_pick_is_the_served_roots() {
    is::<<Small as RootPicks>::Target, <MeshV6e as RootPicks>::Target>();
    is::<<Small as RootPicks>::Operators, <MeshV6e as RootPicks>::Operators>();
    is::<<Small as RootPicks>::Laws, <MeshV6e as RootPicks>::Laws>();
    is::<<Small as RootPicks>::Codecs, <MeshV6e as RootPicks>::Codecs>();
    is::<<Small as RootPicks>::Rule, <MeshV6e as RootPicks>::Rule>();
    is::<<Small as RootPicks>::Stores, <MeshV6e as RootPicks>::Stores>();
    is::<<Small as RootPicks>::DeviceKernels, <MeshV6e as RootPicks>::DeviceKernels>();
    is::<<Small as RootPicks>::Format, <MeshV6e as RootPicks>::Format>();
    is::<<Small as RootPicks>::Kernel, <MeshV6e as RootPicks>::Kernel>();
    is::<<Small as RootPicks>::Cache, <MeshV6e as RootPicks>::Cache>();
    let several = |x: MultiGpuLimits| (x.depth, x.feed);
    assert_eq!(
        several(Small::several_rule()),
        several(MeshV6e::several_rule())
    );
}
