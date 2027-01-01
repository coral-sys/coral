//! **Pinned kernels.** A program holds each as a private function, whose body only the chips can
//! run. Here a Rust function of the same meaning stands for it, found by the function's name. A
//! function of plain operations needs none: its own text is run
//! ([`crate::program::TextProgram::functions`]), unless one is listed for its name.
use std::sync::Arc;

use coral_backend_compiled_driver::arrays::ArrayType;

use crate::value::ChipValue;

pub mod attend;
pub mod recurrent;

/// What a kernel does on one chip: from its operands and the types of its results, the results. An
/// error is a fault of the program that called it.
pub type KernelStandIn = fn(&[Arc<ChipValue>], &[ArrayType]) -> Result<Vec<ChipValue>, String>;

/// The order that a chip gives a row that is sorted by keys of which some are not numbers. No
/// comparison holds of such a key, so StableHLO lets a chip give any.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NanOrder {
    /// It is not said, so nothing that hangs on it is of use: it gets a mark.
    #[default]
    Open,
    /// They come before all numbers.
    First,
    /// They come behind all numbers.
    Last,
    /// The whole row comes in an order that hangs on this number, on the chip and on the row alone.
    Any(u64),
}

/// What a device does that no text says: the kernels that it knows, and its order of keys that are
/// not numbers.
#[derive(Clone, Debug, Default)]
pub struct KernelStandIns {
    by_name: Vec<(String, KernelStandIn)>,
    /// How it sorts by keys that are not numbers.
    pub(crate) nans: NanOrder,
    /// Whether a store that breaks its promise ([`TextOp::PutRows`]) stops the run. Else nothing is
    /// known of what it gives, which a server would not see.
    ///
    /// [`TextOp::PutRows`]: crate::program::TextOp::PutRows
    pub(crate) holds_promises: bool,
}

impl KernelStandIns {
    /// Those of this crate.
    pub fn known() -> Self {
        KernelStandIns::default()
            .with("attend_paged_read", attend::attend_paged_read)
            .with("attend_paged", attend::attend_paged)
            .with("recurrent_step", recurrent::recurrent_step)
    }

    /// The same with `kernel` for the functions called `name`, or `name` with its sizes and its
    /// chip behind an underscore. It goes before the ones that were there.
    pub fn with(mut self, name: &str, kernel: KernelStandIn) -> Self {
        self.by_name.insert(0, (name.to_string(), kernel));
        self
    }

    /// The same on a device that gives keys that are not numbers in the order `nans`.
    pub fn sorting(self, nans: NanOrder) -> Self {
        KernelStandIns { nans, ..self }
    }

    /// The same on a device that refuses a store with two equal indices whose text promises that
    /// all differ. No compiler looks.
    pub fn holding_promises(self) -> Self {
        KernelStandIns {
            holds_promises: true,
            ..self
        }
    }

    /// The kernel for the function `name`: the one with the longest name that fits.
    pub fn find(&self, name: &str) -> Option<KernelStandIn> {
        let fits = |own: &str| {
            name.strip_prefix(own)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('_'))
        };
        let mut best: Option<&(String, KernelStandIn)> = None;
        for k in self.by_name.iter().filter(|k| fits(&k.0)) {
            if best.is_none_or(|b| k.0.len() > b.0.len()) {
                best = Some(k);
            }
        }
        best.map(|k| k.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kernel_is_found_by_its_longest_name() {
        fn one(_: &[Arc<ChipValue>], _: &[ArrayType]) -> Result<Vec<ChipValue>, String> {
            Err("one".into())
        }
        fn two(_: &[Arc<ChipValue>], _: &[ArrayType]) -> Result<Vec<ChipValue>, String> {
            Err("two".into())
        }
        let all = KernelStandIns::default()
            .with("product_between", two)
            .with("product", one);
        let says = |name: &str| all.find(name).map(|k| k(&[], &[]));
        assert_eq!(says("product_r32"), Some(Err("one".into())));
        assert_eq!(says("product_between_r32"), Some(Err("two".into())));
        assert_eq!(says("product"), Some(Err("one".into())));
        assert_eq!(says("products"), None);
        assert_eq!(says("prod"), None);
    }
}
