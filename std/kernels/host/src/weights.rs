//! **The host's work for a deployment's weights** ([`WeightKernels`]): it cuts a weight for each
//! GPU, and copies what goes whole.
use crate::either::HostKernels;
use crate::fill::FillKernel;
use crate::kernel::HostSliceKernel;
use crate::made::HostFp4Kernel;
use crate::scaled_unit::HostScaledKernel;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// The two kernels that cut a weight for each GPU: of plain numbers, and of codes with their
/// blocks' scales after them.
pub type WeightSlices = HostKernels<HostSliceKernel, HostScaledKernel>;

/// The type of [`weight_kernels`].
pub type WeightKernels = HostKernels<WeightSlices, FillKernel>;

/// **The host's work**: it cuts a weight for each GPU, as the operators `Slice` and `SectionSlice`
/// say, and copies what goes whole.
pub fn weight_kernels() -> WeightKernels {
    HostKernels {
        first: HostKernels { first: HostSliceKernel, second: HostScaledKernel },
        second: FillKernel,
    }
}

/// The same for a model whose experts are FP4: the bytes that a GPU has of them are made here. `P`
/// gives the positions of the operators, and `N` those of the number formats.
pub type Fp4WeightKernels<P, N> = HostKernels<HostFp4Kernel<P, N>, WeightKernels>;

/// **The host's work for such a model**: it makes the bytes of the FP4 weights, and cuts and copies
/// every other.
pub fn fp4_weight_kernels<P, N>() -> Fp4WeightKernels<P, N> {
    HostKernels { first: HostFp4Kernel(PhantomData), second: weight_kernels() }
}

} // verus!
