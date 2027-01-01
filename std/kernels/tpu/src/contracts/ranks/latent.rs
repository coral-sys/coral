//! **The contracts over all ranks of attention over latents** ([`super`]): what comes before it,
//! with the store, and the attention. A rank has its own query heads and its own pool.
use crate::binaries::ranks::latent::{ATTENDS_LATENT_2, LATENTS_IN_2};
use crate::pools::LATENTS_2;
use super::parts::latent::{attends_latents, latents_in};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::latent::{cell_byte, PagedLatent};

/// The norm of the latent, the turns by position of the queries and of the key, and the store of
/// the latent and the turned key.
#[kernel_contract(
    { build: each LATENTS_IN_2, S: LATENTS_2, PAIR: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, on: MESH },
)]
pub fn all_latent_in<
    const S: PagedLatent,
    const PAIR: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: latents_in::Buffers<bf16, S, PAIR, EPS_NUM, EPS_DEN, tokens, requests, pages, slots>,
) {
    built(build {
        HEADS: S.HEADS,
        NOPE: S.NOPE,
        ROPE: S.ROPE,
        LATENT: S.LATENT,
        CELL: S.CELL,
        PAGE: S.PAGE,
        PAGES,
        EPS_NUM,
        EPS_DEN,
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
            kv0: &io.kv0,
            kv1: &io.kv1,
            kv2: &io.kv2,
            kv3: &io.kv3,
            kv4: &io.kv4,
            kv5: &io.kv5,
            kv6: &io.kv6,
            kv7: &io.kv7,
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            freq0: &flat(io.freq0, ROWS),
            freq1: &flat(io.freq1, ROWS),
            freq2: &flat(io.freq2, ROWS),
            freq3: &flat(io.freq3, ROWS),
            freq4: &flat(io.freq4, ROWS),
            freq5: &flat(io.freq5, ROWS),
            freq6: &flat(io.freq6, ROWS),
            freq7: &flat(io.freq7, ROWS),
            pos: &io.pos,
            pool0: io.pool0,
            pool1: io.pool1,
            pool2: io.pool2,
            pool3: io.pool3,
            pool4: io.pool4,
            pool5: io.pool5,
            pool6: io.pool6,
            pool7: io.pool7,
            slots: &io.slots,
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
    latents_in(l, io);
    in_ranges![];
}

/// The attention over latents. Of what it loads two things count for nothing: the free room behind
/// the latent and the key of each position, and the positions behind a row's own.
#[kernel_contract(
    { build: each ATTENDS_LATENT_2, S: LATENTS_2, on: MESH },
)]
pub fn all_attend_latent<
    const S: PagedLatent,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
    build: Each<ROWS>,
>(
    io: attends_latents::Buffers<bf16, S, tokens, requests, pages, slots>,
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.pool0[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool0[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    masked![
        io.pool1[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool1[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    masked![
        io.pool2[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool2[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    masked![
        io.pool3[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool3[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    masked![
        io.pool4[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool4[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    masked![
        io.pool5[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool5[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    masked![
        io.pool6[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool6[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    masked![
        io.pool7[cell_byte(bf16, S, io.table, r, p, i, el)][r < requests, j < S.MAX_LEN, el < S.CELL, (p, i) = split(j, S.PAGE)]
            where S.LATENT + S.ROPE <= el && S.PAGE * p < io.lens[r],
        io.pool7[cell_byte(bf16, S, io.table, r, p, i, el)][t < tokens, j < S.MAX_LEN, el < S.CELL, r < requests, (p, i) = split(j, S.PAGE)]
            where io.starts[r] <= t && t < io.starts[r + 1] && last(t, r) < j && S.PAGE * p < io.lens[r],
    ];
    built(build {
        HEADS: S.HEADS,
        NOPE: S.NOPE,
        ROPE: S.ROPE,
        LATENT: S.LATENT,
        VALUE: S.VALUE,
        CELL: S.CELL,
        PAGE: S.PAGE,
        PAGES,
        TABLE_ROW: S.TABLE_ROW,
        REQUESTS: REQS,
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
            w0: &flat(io.w0, ROWS),
            w1: &flat(io.w1, ROWS),
            w2: &flat(io.w2, ROWS),
            w3: &flat(io.w3, ROWS),
            w4: &flat(io.w4, ROWS),
            w5: &flat(io.w5, ROWS),
            w6: &flat(io.w6, ROWS),
            w7: &flat(io.w7, ROWS),
            pool0: io.pool0,
            pool1: io.pool1,
            pool2: io.pool2,
            pool3: io.pool3,
            pool4: io.pool4,
            pool5: io.pool5,
            pool6: io.pool6,
            pool7: io.pool7,
            table: &io.table,
            lens: &io.lens,
            starts: &io.starts,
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
    in_ranges![];
    attends_latents(l, io);
}
