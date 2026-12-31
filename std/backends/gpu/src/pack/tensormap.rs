//! **The driver's encoding of a tensor map**: the one caller of [`VendorMaps::encode_map`], which
//! for NVIDIA's driver is `TensorMapEncoder::encode_tensor_map_tiled` (trust assumption
//! `cuda-tensormap-encode`). A kernel that loads or stores through a tensor map takes 128 bytes
//! that only that driver can write. [`asked`] is the request to the driver for one map. It is
//! proved that there is one exactly when the driver may be asked (`encodable`), and that each of
//! its fields is what the map says. [`encode`] passes it on and gives the driver's bytes, or its
//! refusal.
//!
//! The bytes go into the launch's arguments alone ([`crate::pack::launch_args`] takes the call as
//! its `encode`), and [`crate::pack::PackedArgs`] gives no way to change them. A captured launch is
//! refused unless its graph node gives back the same bytes, so a map is encoded when its launch is
//! packed, never for a replay.
//!
//! What the 128 bytes mean is for the trust assumption to say: nothing here reads them.
#[cfg(verus_keep_ghost)]
use crate::layout::{encodable, lemma_encodable};
use crate::layout::{check_map, MapAt};
use coral_driver_ffi::gpu::{TensorMapArgs, VendorMaps};
use coral_driver_ffi::VendorError;
use vstd::prelude::*;

verus! {

/// The fields of `TensorMapArgs`, for Verus.
#[verifier::external_type_specification]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a type specification, read by Verus only"))]
pub struct ExTensorMapArgs(TensorMapArgs);

/// **`a` asks for map `m`**: its element type, address, dimensions, strides, box and modes are the
/// map's, every element stride is 1, and nothing is interleaved. The entries past the rank are not
/// read.
pub closed spec fn asks(a: TensorMapArgs, m: MapAt) -> bool {
    &&& a.dtype == m.elem && a.addr == m.addr && a.rank == m.dims@.len()
    &&& a.dims@.len() == 5 && a.strides@.len() == 4 && a.box_dims@.len() == 5
    &&& forall|i: int| 0 <= i < m.dims@.len() ==> #[trigger] a.dims@[i] == m.dims@[i]
    &&& forall|i: int| 0 <= i < m.strides@.len() ==> #[trigger] a.strides@[i] == m.strides@[i]
    &&& forall|i: int| 0 <= i < m.tile@.len() ==> #[trigger] a.box_dims@[i] == m.tile@[i]
    &&& a.elem_strides@ == seq![1u32, 1, 1, 1, 1]
    &&& a.modes@ == seq![0u32, m.swizzle, m.l2, m.fill]
}

/// **The request to the driver for map `m`**: `None` exactly when the driver may not be asked.
pub fn asked(m: &MapAt) -> (r: Option<TensorMapArgs>)
    ensures
        r is Some <==> encodable(*m),
        r matches Some(a) ==> asks(a, *m),
{
    let ok = check_map(m);
    if !ok {
        return None;
    }
    proof {
        if encodable(*m) {
            lemma_encodable(*m);
        }
    }
    let rank = m.dims.len();
    let mut dims = [1u64;5];
    let mut strides = [0u64;4];
    let mut box_dims = [1u32;5];
    let mut i: usize = 0;
    while i < rank
        invariant
            i <= rank == m.dims@.len() == m.tile@.len() && rank <= 5 && m.strides@.len() == rank
                - 1,
            forall|k: int| 0 <= k < rank ==> #[trigger] m.tile@[k] <= 256,
            forall|k: int| 0 <= k < i ==> #[trigger] dims@[k] == m.dims@[k],
            forall|k: int| 0 <= k < i && k < rank - 1 ==> #[trigger] strides@[k] == m.strides@[k],
            forall|k: int| 0 <= k < i ==> #[trigger] box_dims@[k] == m.tile@[k],
        decreases rank - i,
    {
        dims[i] = m.dims[i];
        #[allow(clippy::cast_possible_truncation, reason = "at most 256")]
        let elements = m.tile[i] as u32;
        box_dims[i] = elements;
        if i + 1 < rank {
            strides[i] = m.strides[i];
        }
        i += 1;
    }
    let modes = [0, m.swizzle, m.l2, m.fill];
    let elem_strides = [1u32, 1, 1, 1, 1];
    #[allow(clippy::cast_possible_truncation, reason = "at most 5")]
    let a = TensorMapArgs {
        dtype: m.elem,
        rank: rank as u32,
        addr: m.addr,
        dims,
        strides,
        box_dims,
        elem_strides,
        modes,
    };
    proof {
        assert(a.elem_strides@ =~= seq![1u32, 1, 1, 1, 1]);
        assert(a.modes@ =~= seq![0u32, m.swizzle, m.l2, m.fill]);
    }
    Some(a)
}

} // verus!
/// **The driver's 128 bytes of map `m`**, from the open encoder `maps`.
///
/// # Errors
/// `INVALID_VALUE`, without a call, for a map that the driver may not be asked for ([`asked`]);
/// else the driver's refusal.
pub fn encode<V: VendorMaps>(maps: &V::Maps, m: &MapAt) -> Result<[u8; 128], VendorError> {
    V::encode_map(maps, &asked(m).ok_or(VendorError::INVALID_VALUE)?)
}
