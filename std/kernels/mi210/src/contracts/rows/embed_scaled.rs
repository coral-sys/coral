//! The token embedding of a model that scales it.
use crate::binaries::code::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::table::scaled as scaled_in_place;

/// The scale alone, in place, one block a row: for an embedding whose rows are the sum of what two
/// cards gather. vLLM's kernel for it reads the scale from the card and has the first norm in it.
#[kernel_contract(
    { binary: SCALE_ROWS_BF16_G3, WIDTH: 5376, NUM: 147, DEN: 2, ONE: 65_536, on: UNSERVED },
)]
pub fn scale_rows<
    const WIDTH: usize,
    const NUM: usize,
    const DEN: usize,
    const ONE: usize,
    rows: Live<ROWS>,
    ROWS_MOST: Of<binary>,
>(
    io: scaled_in_place::Buffers<bf16, WIDTH, NUM, DEN, rows>,
) {
    built(binary {
        SCALE_Q16: ONE * NUM / DEN,
    });
    launch(
        [ROWS],
        binary {
            x: both(io.x),
            rows: ROWS,
            n: WIDTH,
        },
    );
    scaled_in_place(io);
    in_ranges![];
    requires![ROWS <= ROWS_MOST];
}
