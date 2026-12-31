//! **A launch's words in the bindings' own form**, with the sizes that they were checked against.
//! What the words are is proved ([`super::launch_words`]), and that they are pushed so
//! ([`super::bind`]).
use super::bind::pushed;
use super::{launch_words, ArgumentPackingRefusal, PassedWords, Slot};
use crate::layout::{ByValue, MapAt};
use coral_driver_ffi::{KernelArgs, VendorError};

/// **One launch's packed arguments**, made only by [`kernel_args`] and [`launch_args`]: the
/// bindings' slots and the parameter sizes they were checked against.
/// [`crate::device::Gpu::launch`] takes only this, and refuses it for a kernel whose registered
/// parameter sizes are not these, so no unchecked `KernelArgs` reaches a launch.
pub struct PackedArgs {
    args: KernelArgs,
    sizes: Vec<usize>,
    /// The slots they were made from, for a graph probe.
    #[cfg(coral_graph_probe)]
    slots: Vec<Slot>,
}

impl PackedArgs {
    /// The bindings' slots.
    pub fn args(&self) -> &KernelArgs {
        &self.args
    }

    /// The parameter sizes the slots were checked against.
    pub fn sizes(&self) -> &[usize] {
        &self.sizes
    }

    /// The slots that were packed, in the plan's order.
    #[cfg(coral_graph_probe)]
    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }
}

/// **The argument slots of one launch**: one slot per parameter, in order, each checked against the
/// manifest's size of that parameter (`sizes`): [`launch_args`] of a kernel that takes nothing by
/// value.
///
/// # Errors
/// As [`launch_args`].
pub fn kernel_args(slots: &[Slot], sizes: &[usize]) -> Result<PackedArgs, ArgumentPackingRefusal> {
    launch_args(slots, sizes, &[], &encodes_none)
}

/// What encodes a tensor map: it gives the driver's 128 bytes, or its refusal.
pub type Encode<'a> = &'a dyn Fn(&MapAt) -> Result<[u8; 128], VendorError>;

/// The encoder of a device that encodes no tensor map.
///
/// # Errors
/// Always.
pub fn encodes_none(_: &MapAt) -> Result<[u8; 128], VendorError> {
    Err(VendorError::INVALID_VALUE)
}

/// **The argument slots of one launch of a kernel that takes the parameters `by_value` by value**:
/// the words of [`launch_words`], pushed in their order.
///
/// # Errors
/// What [`launch_words`] refuses, and a slot that the bindings refuse.
pub fn launch_args(
    slots: &[Slot],
    sizes: &[usize],
    by_value: &[ByValue],
    encode: Encode<'_>,
) -> Result<PackedArgs, ArgumentPackingRefusal> {
    let words = launch_words(slots, sizes, by_value, &|m: &MapAt| encode(m))?;
    bind(&words, sizes.to_vec(), slots)
}

/// **The words of a launch in the bindings' form**, in their order: `words` are what
/// [`launch_words`] gave for the arguments `slots` and a kernel of parameter sizes `sizes`.
///
/// # Errors
/// A slot that the bindings refuse (too many slots).
pub(crate) fn bind(
    words: &PassedWords,
    sizes: Vec<usize>,
    slots: &[Slot],
) -> Result<PackedArgs, ArgumentPackingRefusal> {
    let err = VendorError::INVALID_VALUE;
    let args =
        pushed(words, slots).map_err(|slot| ArgumentPackingRefusal::Bindings { slot, err })?;
    Ok(PackedArgs {
        args,
        sizes,
        #[cfg(coral_graph_probe)]
        slots: slots.to_vec(),
    })
}
