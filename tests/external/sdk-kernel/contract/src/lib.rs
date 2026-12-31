//! A kernel's contract, with the SDK as the only Coral dependency. Plain Rust: the contract is its
//! author's word about the kernel.
#![forbid(unsafe_code)]

use coral::author::kernel::{formats, Binary, BinaryCall, BinaryParam, BinaryParamKind};
use coral::author::kernel::{kernel_contract, part};
use external_sdk_kernel::at_least;

const fn param(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

/// The compiled entry that the contract describes.
pub const SQUARE_RELU: Binary = Binary {
    entry: "square_relu",
    call: BinaryCall::Code,
    block: [1, 1, 1],
    consts: &[],
    tune: &[],
    texts: &[],
    picks: &[],
    masks: &[],
    params: &[
        param("x", BinaryParamKind::PtrTo(formats::f32)),
        param("out", BinaryParamKind::PtrTo(formats::f32)),
        param("width", BinaryParamKind::I64),
    ],
    structs: &[],
};

/// The square of each number above 0, and 0 for the others.
#[part(builders = ::coral::author::kernel::builders)]
pub fn squares<const N: usize, rows: Live<ROWS>>(x: In![f32; rows, N], out: Out![f32; rows, N]) {
    items![rows];
    let [x] = ports![x];
    out = op("external.sdk/square-relu", [N], [x]);
}

/// [`SQUARE_RELU`] over rows of 32 numbers.
#[kernel_contract(
    builders = ::coral::author::kernel::builders,
    { binary: SQUARE_RELU, N: 32, on: "an example, which no device runs" },
)]
pub fn square_relu<const N: usize, rows: Live<ROWS>>(io: squares::Buffers<N, rows>) {
    launch(
        [ROWS],
        binary {
            x: &io.x,
            out: &mut io.out,
            width: N,
        },
    );
    in_ranges![];
    requires![at_least::<1>(rows)];
    squares(io);
}

#[cfg(test)]
mod tests {
    use super::square_relu;
    use coral::plan::catalog::{AssertWire, VarWire};

    /// The numbers `(a, by)` of the facts `a + by * rows >= 0` that the launch asks.
    fn asked_of_rows(size: i64) -> Result<Vec<(i64, i64)>, String> {
        let said = square_relu::said(0, &[size])?;
        assert_eq!(said.ops, [("external.sdk/square-relu", vec![Some(32)])]);
        assert_eq!(said.contract.events.len(), 1);
        let facts = said.contract.events[0].int_pre.iter();
        facts
            .map(|fact| match fact {
                AssertWire::AllHold { conclusion, .. } => match conclusion.linear.terms[..] {
                    [(by, VarWire::Param(rows))] if rows.0 == 0 => {
                        Ok((conclusion.linear.constant, by))
                    }
                    _ => Err(format!("not about the rows alone: {fact:?}")),
                },
                _ => Err(format!("another kind of fact: {fact:?}")),
            })
            .collect()
    }

    #[test]
    fn the_declaration_asks_for_a_row_and_at_most_the_captured_ones() -> Result<(), String> {
        for size in [1, 7, 64] {
            assert_eq!(asked_of_rows(size)?, [(0, 1), (size, -1), (-1, 1)]);
        }
        assert!(
            square_relu::said(1, &[8]).is_err(),
            "there is one row of sizes"
        );
        Ok(())
    }
}
