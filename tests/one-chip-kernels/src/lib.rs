//! **The operators of the TPU's kernels as contracts over whole arrays** (see `README.md`): a
//! second text, against which the contracts over eight ranks are held. No server has one of them.
#![forbid(unsafe_code)]

pub use coral_kernel_tpu::binaries::program;
pub use coral_plan_schema::binary::Binary;

/// The programs of one operator, one for each number of rows:
/// `programs!(LIST, takes, "stem", [("SIZE", 1)], [32, 512])`.
#[macro_export]
macro_rules! programs {
    ($list:ident, $params:expr, $stem:literal, [$(($name:literal, $value:expr)),*], [$($rows:literal),+]) => {
        $crate::programs!(@list $list, $params, $stem, [("ROWS", 0) $(, ($name, $value))*], [$($rows),+]);
    };
    (@list $list:ident, $params:expr, $stem:literal, $consts:tt, [$($rows:literal),+]) => {
        const $list: &[&$crate::Binary] = &[$($crate::programs!(@one $params, $stem, $consts, $rows)),+];
    };
    (@one $params:expr, $stem:literal, [("ROWS", 0) $(, ($name:literal, $value:expr))*], $rows:literal) => {
        &$crate::program(
            concat!($stem, "_r", $rows, "_bf16"),
            &[("ROWS", $rows) $(, ($name, $value))*],
            $params,
        )
    };
}

pub mod contracts;
pub mod parts;
pub mod takes;
