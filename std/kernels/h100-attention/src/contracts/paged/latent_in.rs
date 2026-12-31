//! What a step of latent attention does before it attends, in one launch: the norm of the latent,
//! the turn by position and the store into the cache.
use crate::binaries::code::*;
use crate::pools::LATENT_16;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::latent::{
    latent_in as latent_goes_in, latent_in_apart as latent_goes_apart, PagedLatent,
};

/// One launch of this project, a block a token, in place of Inductor's norm of the latent, a turn
/// by position and vLLM's store (`concat_and_cache_mla_kernel`).
///
/// The turn makes each angle in f32 from the position and one of `ROPE / 2` frequencies, with the
/// cosine and the sine as the library's `cosf` and `sinf` give them, COUNTED for the positions up
/// to 163,839 at the frequencies of this model and for no others. `GAIN_BITS` are the bits of 1.0:
/// the kernel would multiply the cosines and sines by them, and this model's two gains there
/// cancel. The norm adds its squares in another order than PyTorch's, 8 chains of 64, so a number
/// of the latent may have another last bit; no contract says its bits.
///
/// The low 32 bits of a position's word count. A row past the live ones is worked on too: its
/// queries are turned by whatever number stands there and nobody reads them, and its slot is
/// below 0.
#[kernel_contract({ binary: DS_LATENT_IN, S: LATENT_16, HEAD: 192, PAIR: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, GAIN_BITS: 0x3F80_0000, APART: 0, on: UNSERVED })]
pub fn latent_in<
    const S: PagedLatent,
    const HEAD: usize,
    const PAIR: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const GAIN_BITS: u32,
    const APART: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: latent_goes_in::Buffers<bf16, S, PAIR, EPS_NUM, EPS_DEN, tokens, requests, pages, slots>,
) {
    built(binary {
        CORAL_APART: APART,
        CORAL_HEAD: HEAD,
        CORAL_NOPE: S.NOPE,
        CORAL_RANK: S.LATENT,
        CORAL_EPS_DEN: EPS_DEN,
    });
    let l = launch(
        [ROWS],
        binary {
            q: both(io.q),
            kv: &io.kv,
            w: &flat(io.w, ROWS),
            inv_freq: &flat(io.freq, ROWS),
            pos: &io.pos,
            cache: io.pool,
            slot: &io.slots,
            rope_gain: bits(GAIN_BITS),
            heads: S.HEADS,
            q_stride: S.HEADS * HEAD,
            kv_stride: S.LATENT + S.ROPE,
            cells: S.PAGE,
            page_stride: S.PAGE_BYTES / size(bf16),
            cell_stride: S.CELL,
        },
    );
    requires![at l:
        PAGES <= S.MAX_PAGES,
    ];
    checks![
        EPS_NUM == 1,
        S.NOPE + S.ROPE == HEAD,
        S.PAGE * S.CELL * size(bf16) <= S.PAGE_BYTES
    ];
    in_ranges![];
    latent_goes_in(l, io);
}

/// [`latent_in`] for steps in which one product of the library gives the queries, the latent and
/// its key as one row of `ROW` numbers. The queries go to rows of their own, where the attention
/// reads them as before: the numbers that a position does not turn are copied, bit for bit, and the
/// joined row is only read.
#[kernel_contract({ binary: DS_LATENT_IN_APART, S: LATENT_16, HEAD: 192, PAIR: 2, EPS_NUM: 1, EPS_DEN: 1_000_000, GAIN_BITS: 0x3F80_0000, ROW: 3648, APART: 1, on: UNSERVED })]
pub fn latent_in_apart<
    const S: PagedLatent,
    const HEAD: usize,
    const PAIR: usize,
    const EPS_NUM: usize,
    const EPS_DEN: usize,
    const GAIN_BITS: u32,
    const ROW: usize,
    const APART: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: latent_goes_apart::Buffers<
        bf16,
        S,
        PAIR,
        EPS_NUM,
        EPS_DEN,
        ROW,
        tokens,
        requests,
        pages,
        slots,
    >,
) {
    built(binary {
        CORAL_APART: APART,
        CORAL_HEAD: HEAD,
        CORAL_NOPE: S.NOPE,
        CORAL_RANK: S.LATENT,
        CORAL_EPS_DEN: EPS_DEN,
    });
    let l = launch(
        [ROWS],
        binary {
            q_in: &io.came,
            q: &mut io.q,
            kv: &io.kv,
            w: &flat(io.w, ROWS),
            inv_freq: &flat(io.freq, ROWS),
            pos: &io.pos,
            cache: io.pool,
            slot: &io.slots,
            rope_gain: bits(GAIN_BITS),
            heads: S.HEADS,
            q_in_stride: ROW,
            q_stride: S.HEADS * HEAD,
            kv_stride: ROW,
            cells: S.PAGE,
            page_stride: S.PAGE_BYTES / size(bf16),
            cell_stride: S.CELL,
        },
    );
    requires![at l:
        PAGES <= S.MAX_PAGES,
    ];
    checks![
        EPS_NUM == 1,
        S.NOPE + S.ROPE == HEAD,
        ROW == S.HEADS * HEAD + S.LATENT + S.ROPE,
        S.PAGE * S.CELL * size(bf16) <= S.PAGE_BYTES
    ];
    in_ranges![];
    latent_goes_apart(l, io);
}
