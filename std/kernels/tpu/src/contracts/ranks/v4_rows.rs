//! Written by `make_eight.py` from `v4_rows.toml`: change that.
//! **DeepSeek-V4-Flash's contracts row by row, over all eight ranks** ([`super`]): the four copies
//! of the hidden row and their mixing, the rounding of rows to FP8, the products in 32 bits, the
//! queries, the way back of an attention's result, the last two products of an attention, and the
//! experts. Its other products, norms and heads are sizes of the contracts beside this module.
//!
//! **The weights lie as the checkpoint has them**: a matrix in FP8 as its codes and a power of two
//! as the scale of each block of 128 by 128, which the load makes an f32, the experts' in FP4. A
//! row that such a matrix is multiplied with was rounded to FP8 by a unit in front, and is kept as
//! numbers.
use super::parts::v4_rows::*;
use crate::binaries::ranks::v4_rows::*;
use crate::binaries::ranks::v4_fed::EMBEDS_FED_4096;
use crate::pools::v4::ANGLES;
use coral_kernel_contract_forms::kernel_contract;
use coral_plan_contract_builders::{formats, NumFormat};
use coral_plan_schema::binary::{BinaryFormat, BinaryTensorElem};

/// An expert of 256 as the checkpoint has it, a 64-bit whole number: 0 to 255, and nothing else is
/// one.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const expert_to_255: BinaryFormat = BinaryFormat::new(
    "expert_to_255",
    64,
    Some(BinaryTensorElem::I64),
    Some("coral/i64-within"),
    None,
)
.with_words(&[0, 255]);

/// [`expert_to_255`] as the format of a contract's buffer.
const NAMED: NumFormat = formats::format(expert_to_255, formats::i64.word);

/// The scale of an expert's codes as the checkpoint has it: a byte from 118 to 129, `2^-9` to
/// `2^2`, and nothing else is one. A file with another byte is refused where it is read.
#[allow(
    non_upper_case_globals,
    reason = "a contract names a format in small letters"
)]
pub const scale_118_to_129: BinaryFormat = BinaryFormat::new(
    "scale_118_to_129",
    8,
    Some(BinaryTensorElem::U8),
    Some("coral/u8-within"),
    None,
)
.with_words(&[118, 129]);

/// [`scale_118_to_129`] as the format of a contract's buffer.
const SCALE: NumFormat = formats::format(scale_118_to_129, formats::u8.word);

/// The embedding of the word that each rank has, by one table for all ranks.
#[kernel_contract(
    { build: each EMBEDS_FED_4096, VOCAB: 129_280, WIDTH: 4096, RANKS: 8, on: MESH },
)]
pub fn all_embeds_of_one_table<
    const VOCAB: usize,
    const WIDTH: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: embeds_of_one_table::Buffers<bf16, VOCAB, WIDTH, RANKS, rows>,
) {
    built(build { VOCAB, WIDTH });
    let l = launch(
        [1],
        build {
            tok0: &io.tok0,
            tok1: &io.tok1,
            tok2: &io.tok2,
            tok3: &io.tok3,
            tok4: &io.tok4,
            tok5: &io.tok5,
            tok6: &io.tok6,
            tok7: &io.tok7,
            table0: &flat(io.table0, ROWS),
            table1: &flat(io.table1, ROWS),
            table2: &flat(io.table2, ROWS),
            table3: &flat(io.table3, ROWS),
            table4: &flat(io.table4, ROWS),
            table5: &flat(io.table5, ROWS),
            table6: &flat(io.table6, ROWS),
            table7: &flat(io.table7, ROWS),
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    embeds_of_one_table(l, io);
    in_ranges![];
}

/// The norms of the last row, of a query's numbers, and of a kept row.
#[kernel_contract(
    { build: each NORMS_4096, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 1_000_000, RANKS: 8, on: MESH },
    { build: each NORMS_1024, WIDTH: 1024, EPS_NUM: 1, EPS_DEN: 1_000_000, RANKS: 8, on: MESH },
    { build: each NORMS_512, WIDTH: 512, EPS_NUM: 1, EPS_DEN: 1_000_000, RANKS: 8, on: MESH },
)]
pub fn all_norms_of_one_weight<
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: norms_of_one_weight::Buffers<bf16, WIDTH, EPS_NUM, EPS_DEN, RANKS, rows>,
) {
    built(build {
        WIDTH,
        EPS_NUM,
        EPS_DEN,
    });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    norms_of_one_weight(io);
    in_ranges![];
}

/// Four equal copies of the embedded row: what the first layer starts from.
#[kernel_contract(
    { build: each COPIES_4096, COPIES: 4, WIDTH: 4096, RANKS: 8, on: MESH },
)]
pub fn all_copies<
    const COPIES: usize,
    const WIDTH: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: copies_of_rows::Buffers<bf16, COPIES, WIDTH, RANKS, rows>,
) {
    built(build { COPIES, WIDTH });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            copies0: &mut io.copies0,
            copies1: &mut io.copies1,
            copies2: &mut io.copies2,
            copies3: &mut io.copies3,
            copies4: &mut io.copies4,
            copies5: &mut io.copies5,
            copies6: &mut io.copies6,
            copies7: &mut io.copies7,
        },
    );
    copies_of_rows(io);
    in_ranges![];
}

/// The copies mixed into the row that the first half of a layer reads, normed, and the weights of
/// the way out.
#[kernel_contract(
    { build: each MIX_IN_4096, COPIES: 4, WIDTH: 4096, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, RANKS: 8, on: MESH },
)]
pub fn all_mix_in<
    const COPIES: usize,
    const WIDTH: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: mixes_in::Buffers<
        bf16,
        COPIES,
        WIDTH,
        ROUNDS,
        EPS_NUM,
        EPS_DEN,
        MIX_NUM,
        MIX_DEN,
        SCALES,
        RANKS,
        rows,
    >,
) {
    built(build {
        COPIES,
        WIDTH,
        ROUNDS,
        SCALES,
    });
    launch(
        [1],
        build {
            copies0: &io.copies0,
            copies1: &io.copies1,
            copies2: &io.copies2,
            copies3: &io.copies3,
            copies4: &io.copies4,
            copies5: &io.copies5,
            copies6: &io.copies6,
            copies7: &io.copies7,
            matrix0: &flat(io.matrix0, ROWS),
            matrix1: &flat(io.matrix1, ROWS),
            matrix2: &flat(io.matrix2, ROWS),
            matrix3: &flat(io.matrix3, ROWS),
            matrix4: &flat(io.matrix4, ROWS),
            matrix5: &flat(io.matrix5, ROWS),
            matrix6: &flat(io.matrix6, ROWS),
            matrix7: &flat(io.matrix7, ROWS),
            scale0: &flat(io.scale0, ROWS),
            scale1: &flat(io.scale1, ROWS),
            scale2: &flat(io.scale2, ROWS),
            scale3: &flat(io.scale3, ROWS),
            scale4: &flat(io.scale4, ROWS),
            scale5: &flat(io.scale5, ROWS),
            scale6: &flat(io.scale6, ROWS),
            scale7: &flat(io.scale7, ROWS),
            base0: &flat(io.base0, ROWS),
            base1: &flat(io.base1, ROWS),
            base2: &flat(io.base2, ROWS),
            base3: &flat(io.base3, ROWS),
            base4: &flat(io.base4, ROWS),
            base5: &flat(io.base5, ROWS),
            base6: &flat(io.base6, ROWS),
            base7: &flat(io.base7, ROWS),
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            post0: &mut io.post0,
            post1: &mut io.post1,
            post2: &mut io.post2,
            post3: &mut io.post3,
            post4: &mut io.post4,
            post5: &mut io.post5,
            post6: &mut io.post6,
            post7: &mut io.post7,
            comb0: &mut io.comb0,
            comb1: &mut io.comb1,
            comb2: &mut io.comb2,
            comb3: &mut io.comb3,
            comb4: &mut io.comb4,
            comb5: &mut io.comb5,
            comb6: &mut io.comb6,
            comb7: &mut io.comb7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    mixes_in(io);
    in_ranges![];
}

/// A half's result mixed back into the copies, and `all_mix_in` of the new ones.
#[kernel_contract(
    { build: each MIX_OUT_IN_4096, COPIES: 4, WIDTH: 4096, ROUNDS: 20, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, SCALES: 3, RANKS: 8, on: MESH },
)]
pub fn all_mix_out_in<
    const COPIES: usize,
    const WIDTH: usize,
    const ROUNDS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const SCALES: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: mixes_out_in::Buffers<
        bf16,
        COPIES,
        WIDTH,
        ROUNDS,
        EPS_NUM,
        EPS_DEN,
        MIX_NUM,
        MIX_DEN,
        SCALES,
        RANKS,
        rows,
    >,
) {
    built(build {
        COPIES,
        WIDTH,
        ROUNDS,
        SCALES,
    });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            old0: &io.old0,
            old1: &io.old1,
            old2: &io.old2,
            old3: &io.old3,
            old4: &io.old4,
            old5: &io.old5,
            old6: &io.old6,
            old7: &io.old7,
            old_post0: &io.old_post0,
            old_post1: &io.old_post1,
            old_post2: &io.old_post2,
            old_post3: &io.old_post3,
            old_post4: &io.old_post4,
            old_post5: &io.old_post5,
            old_post6: &io.old_post6,
            old_post7: &io.old_post7,
            old_comb0: &io.old_comb0,
            old_comb1: &io.old_comb1,
            old_comb2: &io.old_comb2,
            old_comb3: &io.old_comb3,
            old_comb4: &io.old_comb4,
            old_comb5: &io.old_comb5,
            old_comb6: &io.old_comb6,
            old_comb7: &io.old_comb7,
            matrix0: &flat(io.matrix0, ROWS),
            matrix1: &flat(io.matrix1, ROWS),
            matrix2: &flat(io.matrix2, ROWS),
            matrix3: &flat(io.matrix3, ROWS),
            matrix4: &flat(io.matrix4, ROWS),
            matrix5: &flat(io.matrix5, ROWS),
            matrix6: &flat(io.matrix6, ROWS),
            matrix7: &flat(io.matrix7, ROWS),
            scale0: &flat(io.scale0, ROWS),
            scale1: &flat(io.scale1, ROWS),
            scale2: &flat(io.scale2, ROWS),
            scale3: &flat(io.scale3, ROWS),
            scale4: &flat(io.scale4, ROWS),
            scale5: &flat(io.scale5, ROWS),
            scale6: &flat(io.scale6, ROWS),
            scale7: &flat(io.scale7, ROWS),
            base0: &flat(io.base0, ROWS),
            base1: &flat(io.base1, ROWS),
            base2: &flat(io.base2, ROWS),
            base3: &flat(io.base3, ROWS),
            base4: &flat(io.base4, ROWS),
            base5: &flat(io.base5, ROWS),
            base6: &flat(io.base6, ROWS),
            base7: &flat(io.base7, ROWS),
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            new0: &mut io.new0,
            new1: &mut io.new1,
            new2: &mut io.new2,
            new3: &mut io.new3,
            new4: &mut io.new4,
            new5: &mut io.new5,
            new6: &mut io.new6,
            new7: &mut io.new7,
            post0: &mut io.post0,
            post1: &mut io.post1,
            post2: &mut io.post2,
            post3: &mut io.post3,
            post4: &mut io.post4,
            post5: &mut io.post5,
            post6: &mut io.post6,
            post7: &mut io.post7,
            comb0: &mut io.comb0,
            comb1: &mut io.comb1,
            comb2: &mut io.comb2,
            comb3: &mut io.comb3,
            comb4: &mut io.comb4,
            comb5: &mut io.comb5,
            comb6: &mut io.comb6,
            comb7: &mut io.comb7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    mixes_out_in(io);
    in_ranges![];
}

/// The last half's result mixed back into the copies.
#[kernel_contract(
    { build: each MIX_OUT_4096, COPIES: 4, WIDTH: 4096, RANKS: 8, on: MESH },
)]
pub fn all_mix_out<
    const COPIES: usize,
    const WIDTH: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: mixes_out::Buffers<bf16, COPIES, WIDTH, RANKS, rows>,
) {
    built(build { COPIES, WIDTH });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            old0: &io.old0,
            old1: &io.old1,
            old2: &io.old2,
            old3: &io.old3,
            old4: &io.old4,
            old5: &io.old5,
            old6: &io.old6,
            old7: &io.old7,
            post0: &io.post0,
            post1: &io.post1,
            post2: &io.post2,
            post3: &io.post3,
            post4: &io.post4,
            post5: &io.post5,
            post6: &io.post6,
            post7: &io.post7,
            comb0: &io.comb0,
            comb1: &io.comb1,
            comb2: &io.comb2,
            comb3: &io.comb3,
            comb4: &io.comb4,
            comb5: &io.comb5,
            comb6: &io.comb6,
            comb7: &io.comb7,
            new0: &mut io.new0,
            new1: &mut io.new1,
            new2: &mut io.new2,
            new3: &mut io.new3,
            new4: &mut io.new4,
            new5: &mut io.new5,
            new6: &mut io.new6,
            new7: &mut io.new7,
        },
    );
    mixes_out(io);
    in_ranges![];
}

/// The copies behind the last layer mixed into one row, which is not normed.
#[kernel_contract(
    { build: each MIX_LAST_4096, COPIES: 4, WIDTH: 4096, EPS_NUM: 1, EPS_DEN: 1_000_000, MIX_NUM: 1, MIX_DEN: 1_000_000, RANKS: 8, on: MESH },
)]
pub fn all_mix_last<
    const COPIES: usize,
    const WIDTH: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const MIX_NUM: usize,
    const MIX_DEN: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: mixes_last::Buffers<bf16, COPIES, WIDTH, EPS_NUM, EPS_DEN, MIX_NUM, MIX_DEN, RANKS, rows>,
) {
    built(build { COPIES, WIDTH });
    launch(
        [1],
        build {
            copies0: &io.copies0,
            copies1: &io.copies1,
            copies2: &io.copies2,
            copies3: &io.copies3,
            copies4: &io.copies4,
            copies5: &io.copies5,
            copies6: &io.copies6,
            copies7: &io.copies7,
            matrix0: &flat(io.matrix0, ROWS),
            matrix1: &flat(io.matrix1, ROWS),
            matrix2: &flat(io.matrix2, ROWS),
            matrix3: &flat(io.matrix3, ROWS),
            matrix4: &flat(io.matrix4, ROWS),
            matrix5: &flat(io.matrix5, ROWS),
            matrix6: &flat(io.matrix6, ROWS),
            matrix7: &flat(io.matrix7, ROWS),
            scale0: &flat(io.scale0, ROWS),
            scale1: &flat(io.scale1, ROWS),
            scale2: &flat(io.scale2, ROWS),
            scale3: &flat(io.scale3, ROWS),
            scale4: &flat(io.scale4, ROWS),
            scale5: &flat(io.scale5, ROWS),
            scale6: &flat(io.scale6, ROWS),
            scale7: &flat(io.scale7, ROWS),
            base0: &flat(io.base0, ROWS),
            base1: &flat(io.base1, ROWS),
            base2: &flat(io.base2, ROWS),
            base3: &flat(io.base3, ROWS),
            base4: &flat(io.base4, ROWS),
            base5: &flat(io.base5, ROWS),
            base6: &flat(io.base6, ROWS),
            base7: &flat(io.base7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    mixes_last(io);
    in_ranges![];
}

/// The row in front of a product by an FP8 matrix, rounded to FP8 and kept as 16-bit numbers.
#[kernel_contract(
    { build: each ROUNDED_256, K: 256, GROUP: 128, BITS: 8, LEAST: 33, RANKS: 8, on: MESH },
    { build: each ROUNDED_1024, K: 1024, GROUP: 128, BITS: 8, LEAST: 33, RANKS: 8, on: MESH },
    { build: each ROUNDED_4096, K: 4096, GROUP: 128, BITS: 8, LEAST: 33, RANKS: 8, on: MESH },
)]
pub fn all_rounded_rows<
    const K: usize,
    const GROUP: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: rounded_rows::Buffers<bf16, K, GROUP, BITS, LEAST, RANKS, rows>,
) {
    built(build {
        K,
        GROUP,
        BITS,
        LEAST,
    });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    rounded_rows(io);
    in_ranges![];
}

/// The router's logits: a product whose result is kept in 32 bits.
#[kernel_contract(
    { build: each RAW_PRODUCTS_4096_256, K: 4096, N0: 256, RANKS: 8, on: MESH },
)]
pub fn all_raw_products<
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: raw_products::Buffers<bf16, f32, K, N0, RANKS, rows>,
) {
    built(build { K, N: N0 });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    raw_products(io);
    in_ranges![];
}

/// A compressor's values or gates, each chip's eighth of the numbers, in 32 bits: for blocks of
/// 128, for blocks of 4, whose entry is made of two blocks, and for the index of these.
#[kernel_contract(
    { build: each RAW_PRODUCTS_OWN_64, K: 4096, N0: 64, RANKS: 8, on: MESH },
    { build: each RAW_PRODUCTS_OWN_2X64, K: 4096, N0: 128, RANKS: 8, on: MESH },
    { build: each RAW_PRODUCTS_OWN_2X16, K: 4096, N0: 32, RANKS: 8, on: MESH },
)]
pub fn all_raw_products_of_own<
    const K: usize,
    const N0: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: raw_products_of_own::Buffers<bf16, f32, K, N0, RANKS, rows>,
) {
    built(build { K, N: N0 });
    launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    raw_products_of_own(io);
    in_ranges![];
}

/// The last product of an attention, cut by its inputs, with the sum of its parts.
#[kernel_contract(
    { build: each CODED_SUMMED_1024_4096, K: 1024, N0: 4096, BLOCK: 128, RANKS: 8, on: MESH },
)]
pub fn all_products_in_codes_summed<
    const K: usize,
    const N0: usize,
    const BLOCK: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: products_in_codes_summed::Buffers<bf16, fp8_e4m3, f32, K, N0, BLOCK, RANKS, rows>,
) {
    built(build { K, N: N0, BLOCK });
    let l = launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: io.w0,
            w1: io.w1,
            w2: io.w2,
            w3: io.w3,
            w4: io.w4,
            w5: io.w5,
            w6: io.w6,
            w7: io.w7,
            scale0: io.scale0,
            scale1: io.scale1,
            scale2: io.scale2,
            scale3: io.scale3,
            scale4: io.scale4,
            scale5: io.scale5,
            scale6: io.scale6,
            scale7: io.scale7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    products_in_codes_summed(l, io);
    in_ranges![];
}

/// The first product behind an attention: a rank's 8 heads times the matrix of their group.
#[kernel_contract(
    { build: each CODED_GROUPED_4096_1024, GROUPS: 1, N0: 1024, K: 4096, BLOCK: 128, RANKS: 8, on: MESH },
)]
pub fn all_grouped_products<
    const GROUPS: usize,
    const N0: usize,
    const K: usize,
    const BLOCK: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: grouped_products::Buffers<bf16, fp8_e4m3, f32, GROUPS, N0, K, BLOCK, RANKS, rows>,
) {
    built(build {
        GROUPS,
        N: N0,
        K,
        BLOCK,
    });
    let l = launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            w0: io.w0,
            w1: io.w1,
            w2: io.w2,
            w3: io.w3,
            w4: io.w4,
            w5: io.w5,
            w6: io.w6,
            w7: io.w7,
            scale0: io.scale0,
            scale1: io.scale1,
            scale2: io.scale2,
            scale3: io.scale3,
            scale4: io.scale4,
            scale5: io.scale5,
            scale6: io.scale6,
            scale7: io.scale7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    grouped_products(l, io);
    in_ranges![];
}

/// The queries of an attention, 8 heads a rank.
#[kernel_contract(
    { build: each QUERIES_8_512, HEADS: 8, STAYS: 448, PAIRS: 32, TABLE_ROWS: ANGLES, EPS_NUM: 1, EPS_DEN: 1_000_000, RANKS: 8, on: MESH },
)]
pub fn all_queries<
    const HEADS: usize,
    const STAYS: usize,
    const PAIRS: usize,
    const TABLE_ROWS: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: queries::Buffers<bf16, HEADS, STAYS, PAIRS, TABLE_ROWS, EPS_NUM, EPS_DEN, RANKS, rows>,
) {
    built(build {
        HEADS,
        STAYS,
        PAIRS,
        TABLE_ROWS,
    });
    let l = launch(
        [1],
        build {
            q0: &io.q0,
            q1: &io.q1,
            q2: &io.q2,
            q3: &io.q3,
            q4: &io.q4,
            q5: &io.q5,
            q6: &io.q6,
            q7: &io.q7,
            pos: &io.pos,
            turns0: &flat(io.turns0, ROWS),
            turns1: &flat(io.turns1, ROWS),
            turns2: &flat(io.turns2, ROWS),
            turns3: &flat(io.turns3, ROWS),
            turns4: &flat(io.turns4, ROWS),
            turns5: &flat(io.turns5, ROWS),
            turns6: &flat(io.turns6, ROWS),
            turns7: &flat(io.turns7, ROWS),
            query0: &mut io.query0,
            query1: &mut io.query1,
            query2: &mut io.query2,
            query3: &mut io.query3,
            query4: &mut io.query4,
            query5: &mut io.query5,
            query6: &mut io.query6,
            query7: &mut io.query7,
        },
    );
    queries(l, io);
    in_ranges![];
}

/// The result of an attention, 8 heads a rank, turned back and rounded for the next product.
#[kernel_contract(
    { build: each TURNED_BACK_8_512, HEADS: 8, STAYS: 448, PAIRS: 32, TABLE_ROWS: ANGLES, GROUP: 128, BITS: 8, LEAST: 42, RANKS: 8, on: MESH },
)]
pub fn all_turned_back<
    const HEADS: usize,
    const STAYS: usize,
    const PAIRS: usize,
    const TABLE_ROWS: usize,
    const GROUP: usize,
    const BITS: usize,
    const LEAST: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: turned_back::Buffers<
        bf16,
        HEADS,
        STAYS,
        PAIRS,
        TABLE_ROWS,
        GROUP,
        BITS,
        LEAST,
        RANKS,
        rows,
    >,
) {
    built(build {
        HEADS,
        STAYS,
        PAIRS,
        TABLE_ROWS,
        GROUP,
        BITS,
        LEAST,
    });
    let l = launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            pos: &io.pos,
            turns0: &flat(io.turns0, ROWS),
            turns1: &flat(io.turns1, ROWS),
            turns2: &flat(io.turns2, ROWS),
            turns3: &flat(io.turns3, ROWS),
            turns4: &flat(io.turns4, ROWS),
            turns5: &flat(io.turns5, ROWS),
            turns6: &flat(io.turns6, ROWS),
            turns7: &flat(io.turns7, ROWS),
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    turned_back(l, io);
    in_ranges![];
}

/// The six experts of each row by their scores, and their shares.
#[kernel_contract(
    { build: each ROUTES_BIASED_256_6, EXPERTS: 256, TOP_K: 6, UP: 15, UNDER: 10, RANKS: 8, on: MESH },
)]
pub fn all_routes_biased<
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: routes_biased::Buffers<f32, EXPERTS, TOP_K, UP, UNDER, RANKS, rows>,
) {
    built(build {
        EXPERTS,
        TOP_K,
        UP,
        UNDER,
    });
    launch(
        [1],
        build {
            logits0: &io.logits0,
            logits1: &io.logits1,
            logits2: &io.logits2,
            logits3: &io.logits3,
            logits4: &io.logits4,
            logits5: &io.logits5,
            logits6: &io.logits6,
            logits7: &io.logits7,
            bias0: &flat(io.bias0, ROWS),
            bias1: &flat(io.bias1, ROWS),
            bias2: &flat(io.bias2, ROWS),
            bias3: &flat(io.bias3, ROWS),
            bias4: &flat(io.bias4, ROWS),
            bias5: &flat(io.bias5, ROWS),
            bias6: &flat(io.bias6, ROWS),
            bias7: &flat(io.bias7, ROWS),
            weights0: &mut io.weights0,
            weights1: &mut io.weights1,
            weights2: &mut io.weights2,
            weights3: &mut io.weights3,
            weights4: &mut io.weights4,
            weights5: &mut io.weights5,
            weights6: &mut io.weights6,
            weights7: &mut io.weights7,
            ids0: &mut io.ids0,
            ids1: &mut io.ids1,
            ids2: &mut io.ids2,
            ids3: &mut io.ids3,
            ids4: &mut io.ids4,
            ids5: &mut io.ids5,
            ids6: &mut io.ids6,
            ids7: &mut io.ids7,
        },
    );
    routes_biased(io);
    in_ranges![];
}

/// The six experts of each row as the table of the first layers names them for its token, and their
/// shares.
#[kernel_contract(
    { build: each ROUTES_NAMED_256_6, VOCAB: 129_280, EXPERTS: 256, TOP_K: 6, UP: 15, UNDER: 10, RANKS: 8, on: MESH },
)]
pub fn all_routes_named<
    const VOCAB: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const UP: usize,
    const UNDER: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: routes_named::Buffers<f32, NAMED, VOCAB, EXPERTS, TOP_K, UP, UNDER, RANKS, rows>,
) {
    built(build {
        VOCAB,
        EXPERTS,
        TOP_K,
        UP,
        UNDER,
    });
    let l = launch(
        [1],
        build {
            logits0: &io.logits0,
            logits1: &io.logits1,
            logits2: &io.logits2,
            logits3: &io.logits3,
            logits4: &io.logits4,
            logits5: &io.logits5,
            logits6: &io.logits6,
            logits7: &io.logits7,
            tok0: &io.tok0,
            tok1: &io.tok1,
            tok2: &io.tok2,
            tok3: &io.tok3,
            tok4: &io.tok4,
            tok5: &io.tok5,
            tok6: &io.tok6,
            tok7: &io.tok7,
            table0: &flat(io.table0, ROWS) as i64,
            table1: &flat(io.table1, ROWS) as i64,
            table2: &flat(io.table2, ROWS) as i64,
            table3: &flat(io.table3, ROWS) as i64,
            table4: &flat(io.table4, ROWS) as i64,
            table5: &flat(io.table5, ROWS) as i64,
            table6: &flat(io.table6, ROWS) as i64,
            table7: &flat(io.table7, ROWS) as i64,
            weights0: &mut io.weights0,
            weights1: &mut io.weights1,
            weights2: &mut io.weights2,
            weights3: &mut io.weights3,
            weights4: &mut io.weights4,
            weights5: &mut io.weights5,
            weights6: &mut io.weights6,
            weights7: &mut io.weights7,
            ids0: &mut io.ids0,
            ids1: &mut io.ids1,
            ids2: &mut io.ids2,
            ids3: &mut io.ids3,
            ids4: &mut io.ids4,
            ids5: &mut io.ids5,
            ids6: &mut io.ids6,
            ids7: &mut io.ids7,
        },
    );
    routes_named(l, io);
    in_ranges![];
}

/// The gate of the expert that every row takes, a rank's 256 of its inner numbers.
#[kernel_contract(
    { build: each CUT_GATES_256, WIDTH: 256, LIMIT: 10, OVER: 1, RANKS: 8, on: MESH },
)]
pub fn all_cut_gates_mul<
    const WIDTH: usize,
    const LIMIT: usize,
    const OVER: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: cut_gates_mul::Buffers<bf16, WIDTH, LIMIT, OVER, RANKS, rows>,
) {
    built(build { WIDTH, LIMIT, OVER });
    launch(
        [1],
        build {
            gate0: &io.gate0,
            gate1: &io.gate1,
            gate2: &io.gate2,
            gate3: &io.gate3,
            gate4: &io.gate4,
            gate5: &io.gate5,
            gate6: &io.gate6,
            gate7: &io.gate7,
            up0: &io.up0,
            up1: &io.up1,
            up2: &io.up2,
            up3: &io.up3,
            up4: &io.up4,
            up5: &io.up5,
            up6: &io.up6,
            up7: &io.up7,
            y0: &mut io.y0,
            y1: &mut io.y1,
            y2: &mut io.y2,
            y3: &mut io.y3,
            y4: &mut io.y4,
            y5: &mut io.y5,
            y6: &mut io.y6,
            y7: &mut io.y7,
        },
    );
    cut_gates_mul(io);
    in_ranges![];
}

/// The experts of each row, 32 of the 256 a rank, with the expert that every row takes, and the sum
/// over the ranks.
#[kernel_contract(
    { build: each EXPERTS_32_OF_256, EXPERTS: 256, TOP_K: 6, HIDDEN: 4096, INNER: 2048, LIMIT: 10, OVER: 1, GROUP: 128, LEAST: 33, CODES: 32, COUNT: 32, FORM: 0, SHIFT: 117, HALVES: 2, SHARED: 256, RANKS: 8, on: MESH },
)]
pub fn all_experts_and_product<
    const EXPERTS: usize,
    const TOP_K: usize,
    const HIDDEN: usize,
    const INNER: usize,
    const LIMIT: usize,
    const OVER: usize,
    const GROUP: usize,
    const LEAST: usize,
    const CODES: usize,
    const COUNT: usize,
    const FORM: usize,
    const SHIFT: usize,
    const HALVES: usize,
    const SHARED: usize,
    const RANKS: usize,
    rows: Live<ROWS>,
    build: Each<ROWS>,
>(
    io: experts_and_product::Buffers<
        bf16,
        fp8_e4m3,
        f32,
        SCALE,
        EXPERTS,
        TOP_K,
        HIDDEN,
        INNER,
        LIMIT,
        OVER,
        GROUP,
        LEAST,
        CODES,
        COUNT,
        FORM,
        SHIFT,
        HALVES,
        SHARED,
        RANKS,
        rows,
    >,
) {
    built(build {
        EXPERTS,
        TOP_K,
        HIDDEN,
        INNER,
        COUNT,
        CODES,
        SHARED,
    });
    let l = launch(
        [1],
        build {
            x0: &io.x0,
            x1: &io.x1,
            x2: &io.x2,
            x3: &io.x3,
            x4: &io.x4,
            x5: &io.x5,
            x6: &io.x6,
            x7: &io.x7,
            ids0: &io.ids0,
            ids1: &io.ids1,
            ids2: &io.ids2,
            ids3: &io.ids3,
            ids4: &io.ids4,
            ids5: &io.ids5,
            ids6: &io.ids6,
            ids7: &io.ids7,
            shares0: &io.shares0,
            shares1: &io.shares1,
            shares2: &io.shares2,
            shares3: &io.shares3,
            shares4: &io.shares4,
            shares5: &io.shares5,
            shares6: &io.shares6,
            shares7: &io.shares7,
            gate_up0: &flat(io.gate_up0, ROWS),
            gate_up1: &flat(io.gate_up1, ROWS),
            gate_up2: &flat(io.gate_up2, ROWS),
            gate_up3: &flat(io.gate_up3, ROWS),
            gate_up4: &flat(io.gate_up4, ROWS),
            gate_up5: &flat(io.gate_up5, ROWS),
            gate_up6: &flat(io.gate_up6, ROWS),
            gate_up7: &flat(io.gate_up7, ROWS),
            gate_up_scales0: &flat(io.gate_up_scales0, ROWS) as u8,
            gate_up_scales1: &flat(io.gate_up_scales1, ROWS) as u8,
            gate_up_scales2: &flat(io.gate_up_scales2, ROWS) as u8,
            gate_up_scales3: &flat(io.gate_up_scales3, ROWS) as u8,
            gate_up_scales4: &flat(io.gate_up_scales4, ROWS) as u8,
            gate_up_scales5: &flat(io.gate_up_scales5, ROWS) as u8,
            gate_up_scales6: &flat(io.gate_up_scales6, ROWS) as u8,
            gate_up_scales7: &flat(io.gate_up_scales7, ROWS) as u8,
            down0: &flat(io.down0, ROWS),
            down1: &flat(io.down1, ROWS),
            down2: &flat(io.down2, ROWS),
            down3: &flat(io.down3, ROWS),
            down4: &flat(io.down4, ROWS),
            down5: &flat(io.down5, ROWS),
            down6: &flat(io.down6, ROWS),
            down7: &flat(io.down7, ROWS),
            down_scales0: &flat(io.down_scales0, ROWS) as u8,
            down_scales1: &flat(io.down_scales1, ROWS) as u8,
            down_scales2: &flat(io.down_scales2, ROWS) as u8,
            down_scales3: &flat(io.down_scales3, ROWS) as u8,
            down_scales4: &flat(io.down_scales4, ROWS) as u8,
            down_scales5: &flat(io.down_scales5, ROWS) as u8,
            down_scales6: &flat(io.down_scales6, ROWS) as u8,
            down_scales7: &flat(io.down_scales7, ROWS) as u8,
            shared_row0: &io.shared_row0,
            shared_row1: &io.shared_row1,
            shared_row2: &io.shared_row2,
            shared_row3: &io.shared_row3,
            shared_row4: &io.shared_row4,
            shared_row5: &io.shared_row5,
            shared_row6: &io.shared_row6,
            shared_row7: &io.shared_row7,
            shared_down0: io.shared_down0,
            shared_down1: io.shared_down1,
            shared_down2: io.shared_down2,
            shared_down3: io.shared_down3,
            shared_down4: io.shared_down4,
            shared_down5: io.shared_down5,
            shared_down6: io.shared_down6,
            shared_down7: io.shared_down7,
            shared_scale0: io.shared_scale0,
            shared_scale1: io.shared_scale1,
            shared_scale2: io.shared_scale2,
            shared_scale3: io.shared_scale3,
            shared_scale4: io.shared_scale4,
            shared_scale5: io.shared_scale5,
            shared_scale6: io.shared_scale6,
            shared_scale7: io.shared_scale7,
            out0: &mut io.out0,
            out1: &mut io.out1,
            out2: &mut io.out2,
            out3: &mut io.out3,
            out4: &mut io.out4,
            out5: &mut io.out5,
            out6: &mut io.out6,
            out7: &mut io.out7,
        },
    );
    experts_and_product(l, io);
    in_ranges![];
}

#[cfg(test)]
#[path = "v4_rows_tests.rs"]
mod tests;
