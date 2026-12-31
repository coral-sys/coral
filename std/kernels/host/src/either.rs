//! **Two host kernels as one** (`HostKernels`): the check at open
//! (`coral_runtime_runner::host_units`) takes one kernel, so a deployment that needs several joins
//! them here, two at a time (`weights.rs`). A unit is one kernel's unit; every method passes on to
//! the kernel whose unit it is. `unit_of` asks the first kernel, then the second, so a contract
//! that neither claims is refused at open by name (`NoHostKernel`), and one that a kernel claims is
//! compared by that kernel alone.
use coral_plan_ir::data::{ContractData, FrameData};
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::backend::{
    Backend, DevRange, HostKernel, HostKernelIn, InvocationFrame,
};
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use coral_spec::execution::memory::Args;
use vstd::prelude::*;

pub use unit::EitherUnit;

/// [`EitherUnit`], in a module of its own: Verus generates undocumented accessors for variants that
/// carry data, so the module allows that and holds nothing else.
mod unit {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// A unit of one of the two kernels.
pub enum EitherUnit<U1, U2> {
    /// The first kernel's unit.
    First(U1),
    /// The second kernel's unit.
    Second(U2),
}

} // verus!
}

#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::backend::SlotView,
    coral_spec::execution::kernel_contract::{KernelContract, UnitEvent},
    coral_spec::model::eval::{Sem, Tensor},
    coral_spec::execution::memory::Mem,
    coral_spec::execution::run::Sent,
};

verus! {

/// Two host kernels that run as one.
pub struct HostKernels<K1, K2> {
    /// Asked first.
    pub first: K1,
    /// Asked second. A host unit is the slice kernel's or the fill's, never both, so those two may
    /// stand in either order.
    pub second: K2,
}

impl<B: Backend, K1: HostKernel<B>, K2: HostKernel<B>> HostKernel<B> for HostKernels<K1, K2> {
    type Unit = EitherUnit<K1::Unit, K2::Unit>;

    open spec fn contract(&self, u: Self::Unit) -> KernelContract {
        match u {
            EitherUnit::First(x) => self.first.contract(x),
            EitherUnit::Second(y) => self.second.contract(y),
        }
    }

    open spec fn from(&self, u: Self::Unit, k: KernelContract) -> bool {
        match u {
            EitherUnit::First(x) => self.first.from(x, k),
            EitherUnit::Second(y) => self.second.from(y, k),
        }
    }

    fn unit_of(&self, c: &ContractData, f: &FrameData) -> (r: Option<Self::Unit>) {
        if let Some(x) = self.first.unit_of(c, f) {
            return Some(EitherUnit::First(x));
        }
        let y = self.second.unit_of(c, f)?;
        Some(EitherUnit::Second(y))
    }

    fn is_contract(&self, u: &Self::Unit, c: &ContractData) -> (r: bool) {
        match u {
            EitherUnit::First(x) => self.first.is_contract(x, c),
            EitherUnit::Second(y) => self.second.is_contract(y, c),
        }
    }

    open spec fn binds(&self, u: Self::Unit, args: Args, src: DevRange, dst: DevRange) -> bool {
        match u {
            EitherUnit::First(x) => self.first.binds(x, args, src, dst),
            EitherUnit::Second(y) => self.second.binds(y, args, src, dst),
        }
    }

    fn bind(&self, u: &Self::Unit, frame: &InvocationFrame) -> (r: Option<(DevRange, DevRange)>) {
        match u {
            EitherUnit::First(x) => self.first.bind(x, frame),
            EitherUnit::Second(y) => self.second.bind(y, frame),
        }
    }

    open spec fn body(&self, u: Self::Unit, sem: Sem, m0: Mem, args: Args) -> IMap<
        (int, int),
        Tensor,
    > {
        match u {
            EitherUnit::First(x) => self.first.body(x, sem, m0, args),
            EitherUnit::Second(y) => self.second.body(y, sem, m0, args),
        }
    }

    open spec fn sent(&self, u: Self::Unit, src: DevRange, dst: DevRange) -> Seq<Sent> {
        match u {
            EitherUnit::First(x) => self.first.sent(x, src, dst),
            EitherUnit::Second(y) => self.second.sent(y, src, dst),
        }
    }

    proof fn lemma_sent(&self, u: Self::Unit, args: Args, src: DevRange, dst: DevRange, m: Mem) {
        match u {
            EitherUnit::First(x) => self.first.lemma_sent(x, args, src, dst, m),
            EitherUnit::Second(y) => self.second.lemma_sent(y, args, src, dst, m),
        }
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
    open spec fn runs(&self, u: Self::Unit, from: Seq<u8>, src: DevRange, after: SlotView) -> bool {
        match u {
            EitherUnit::First(x) => self.first.runs(x, from, src, after),
            EitherUnit::Second(y) => self.second.runs(y, from, src, after),
        }
    }

    open spec fn means(&self, u: Self::Unit, sem: Sem) -> bool {
        match u {
            EitherUnit::First(x) => self.first.means(x, sem),
            EitherUnit::Second(y) => self.second.means(y, sem),
        }
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `lemma_meets` takes them
    proof fn lemma_meets(
        &self,
        u: Self::Unit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
    ) {
        match u {
            EitherUnit::First(x) => self.first.lemma_meets(x, from, src, after, sem, ev),
            EitherUnit::Second(y) => self.second.lemma_meets(y, from, src, after, sem, ev),
        }
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `lemma_numbers` takes them
    proof fn lemma_numbers(
        &self,
        u: Self::Unit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
        i: int,
    ) {
        match u {
            EitherUnit::First(x) => self.first.lemma_numbers(x, from, src, after, sem, ev, i),
            EitherUnit::Second(y) => self.second.lemma_numbers(y, from, src, after, sem, ev, i),
        }
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `lemma_fits` takes them
    proof fn lemma_fits(
        &self,
        u: Self::Unit,
        args: Args,
        src: DevRange,
        from: Seq<u8>,
        after: SlotView,
        m0: Mem,
    ) {
        match u {
            EitherUnit::First(x) => self.first.lemma_fits(x, args, src, from, after, m0),
            EitherUnit::Second(y) => self.second.lemma_fits(y, args, src, from, after, m0),
        }
    }

    fn run(
        &self,
        b: &B,
        u: &Self::Unit,
        from: &LiveHostSlice<'_>,
        args: Ghost<Args>,
        dst: FillSlot<'_, B>,
    ) {
        match u {
            EitherUnit::First(x) => self.first.run(b, x, from, args, dst),
            EitherUnit::Second(y) => self.second.run(b, y, from, args, dst),
        }
    }
}

impl<
    B: Backend,
    O: OpList,
    C: CodecList,
    I,
    K1: HostKernelIn<B, O, C, I>,
    K2: HostKernelIn<B, O, C, I>,
> HostKernelIn<B, O, C, I> for HostKernels<K1, K2> {
    fn means_by(&self, u: &Self::Unit, ops: &[RegisteredSpec], codecs: &[RegisteredSpec]) -> (r:
        bool) {
        match u {
            EitherUnit::First(x) => self.first.means_by(x, ops, codecs),
            EitherUnit::Second(y) => self.second.means_by(y, ops, codecs),
        }
    }
}

} // verus!
