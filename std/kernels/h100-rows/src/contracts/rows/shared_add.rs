//! The sum of one part.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::row::sum_of_one_part;

/// The sum of one part, a copy of the row, by the kernel that copies DeepSeek-V4-Flash's embedded
/// row. Only that model's cut form has it: it runs one GPU's quarter of the experts on one card,
/// and its plan asks for them the contract that the plans of the four cards ask.
#[kernel_contract({ binary: V4_COPIES_BF16, WIDTH: 4096, TERMS: 1, FOUR: 4, on: UNSERVED })]
pub fn sum_of_one<const WIDTH: usize, const TERMS: usize, const FOUR: usize, rows: Live<ROWS>>(
    io: sum_of_one_part::Buffers<bf16, WIDTH, TERMS, rows>,
) {
    checks![WIDTH % FOUR == 0];
    launch(
        [ROWS],
        binary {
            x: &io.a,
            copies: &mut io.y,
            width: WIDTH,
            count: TERMS,
        },
    );
    sum_of_one_part(io);
    in_ranges![];
}
