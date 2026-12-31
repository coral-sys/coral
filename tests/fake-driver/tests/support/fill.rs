//! **The host's kernel that copies, which panics when it is next asked where a copy goes**, once a
//! test has said so ([`PANICS`]). A test names the real kernels' crate `real_host` at its root.
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{ContractData, FrameData};
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::backend::{
    Backend, DevRange, HostKernel, HostKernelIn, InvocationFrame,
};
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use coral_spec::execution::memory::Args;
use crate::real_host::fill::{FillKernel as Real, FillUnit};
use std::sync::atomic::{AtomicBool, Ordering};
use vstd::prelude::Ghost;

/// The next copy panics.
pub static PANICS: AtomicBool = AtomicBool::new(false);

pub struct FillKernel;

impl<B: Backend> HostKernel<B> for FillKernel {
    type Unit = FillUnit;

    fn unit_of(&self, c: &ContractData, f: &FrameData) -> Option<FillUnit> {
        HostKernel::<B>::unit_of(&Real, c, f)
    }

    fn is_contract(&self, u: &FillUnit, c: &ContractData) -> bool {
        HostKernel::<B>::is_contract(&Real, u, c)
    }

    fn bind(&self, u: &FillUnit, frame: &InvocationFrame) -> Option<(DevRange, DevRange)> {
        assert!(!PANICS.swap(false, Ordering::SeqCst), "planted");
        HostKernel::<B>::bind(&Real, u, frame)
    }

    fn run(
        &self,
        b: &B,
        u: &FillUnit,
        from: &LiveHostSlice<'_>,
        args: Ghost<Args>,
        dst: FillSlot<'_, B>,
    ) {
        HostKernel::<B>::run(&Real, b, u, from, args, dst);
    }
}

impl<B: Backend, O: OpList, C: CodecList, I> HostKernelIn<B, O, C, I> for FillKernel {
    fn means_by(&self, u: &FillUnit, ops: &[RegisteredSpec], codecs: &[RegisteredSpec]) -> bool {
        HostKernelIn::<B, O, C, I>::means_by(&Real, u, ops, codecs)
    }
}
