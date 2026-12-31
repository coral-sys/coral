//! **The kernel that stores the weights of a product by input**, once when the server starts, for
//! the products that read them so: the variant of its contract by the sizes of the product.
use super::served::{laid, Given};
use crate::contracts::products::by_input::{store1_by_input, store2_by_input, store3_by_input};
use coral_plan_schema::kernel::{BuiltWire, NeedWire, WeightRelayoutKernelWire};

/// The variant of `$contract` for which `$is` holds, and what it gives.
macro_rules! variant {
    ($contract:ident, |$variant:ident| $is:expr) => {{
        let mut rows = (0..$contract::LAUNCHES.len()).filter_map(|n| $contract::variant(n).ok());
        let variant = rows
            .find(|$variant| $is)
            .ok_or("no row of the contract that stores weights by input has these sizes")?;
        given!(variant)
    }};
}

fn build(need: &NeedWire<'_>, inputs: u64, outputs: &[u64]) -> Result<BuiltWire, &'static str> {
    let size = |n: &u64| usize::try_from(*n).map_err(|_| "a size does not fit");
    let k = size(&inputs)?;
    let of: Given = match outputs.iter().map(size).collect::<Result<Vec<_>, _>>()?[..] {
        [n] => variant!(store1_by_input, |r| (r.K, r.N0) == (k, n)),
        [n, m] => variant!(store2_by_input, |r| (r.K, r.N0, r.N1) == (k, n, m)),
        [n, m, l] => variant!(store3_by_input, |r| (r.K, r.N0, r.N1, r.N2) == (k, n, m, l)),
        _ => {
            return Err(
                "the kernel that stores weights by input takes one, two or three of a product",
            )
        }
    };
    laid(of, need)
}

/// The kernel, for a catalog whose products read their weights by input.
pub(super) fn layouts() -> Vec<WeightRelayoutKernelWire> {
    vec![WeightRelayoutKernelWire {
        id: "coral.mi210/store_by_input_bf16".into(),
        build,
    }]
}
