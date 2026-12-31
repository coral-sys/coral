//! Attention for steps with several tokens a request, on FlashAttention-3's builds for heads
//! of 256.
use super::attention::{forward_slots, no_split, prepare_slots, tiles, FlashTiles};
use crate::binaries::code::*;
use crate::pools::HEADS_16_2;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::paged::{attend, paged, PagedKv};

/// The tiles of the builds for heads of 256: 128 rows by 80 keys. `CACHED` is vLLM's 32 MiB over
/// the query heads of a key head, in tiles of 80 keys and values of 256 bf16.
pub const M128: FlashTiles = tiles(128, 80, &HEADS_16_2);

/// The largest scaled score up to which the builds for heads of 256 are taken to be right, for the
/// reason at [`super::attention::MOST_SCORE`]: the size for which their error is derived
/// (`kernels/sm90-fa3/README.md`, "What the declaration asks of its inputs").
pub const MOST_SCORE: u32 = 16_256;

/// FlashAttention-3 on a build that can split a request's keys among blocks, told that each request
/// has one split. The first launch writes the schedule and sets the counter of tiles to 0; in the
/// second the blocks take their tiles from that counter.
///
/// **One split.** vLLM runs this build where the longest request of a step has up to 832 tokens,
/// with several splits and a third launch that joins them; for longer ones it runs
/// `*_paged_causal_g8`, which cannot split. With one split this build writes the result itself
/// (`epilogue_fwd.hpp:233-239`), no part of a result exists and nothing joins. It is right for a
/// request of any length. A split changes the speed alone, and the parts of 32 splits would take
/// 512 KiB a token.
///
/// `splits` is each request's number of splits. The attention takes it from there and not from its
/// argument `num_splits`, so `prepare` has to write it: 1 for each captured request.
///
/// A block takes its first tile by its own number and the later ones from the counter, which the
/// attention uses up. So each layer has a schedule of its own: over one that another layer used, a
/// step with more tiles than blocks would lose the rest. (vLLM makes one a step, and its host code
/// sets the counter back after each layer.) A step of 2,048 tokens has 256 to 316 tiles for the 132
/// blocks. One of 512 tokens has at most 124, so no case of that class shows a counter that nobody
/// set.
///
/// A tile loads whole tiles of keys and values, those past a token's own position too, and masks
/// them; none past the request's length. A page of 64 positions is no whole number of tiles of 80
/// keys, so each position finds its page by itself. A request without tokens in the step has no
/// tile, wherever it stands. `lse` is each token's logarithm of the sum of its weights, which
/// nothing reads. `SCALE_LOG2` are the bits of the f32 `log2(e) / sqrt(HEAD)`.
///
/// Its operator is `coral/attention`, not the wider one that Llama's contract names. In a model of
/// the kernel's arithmetic in numpy the worst right result took 0.61 of its bound on the model's
/// own queries, keys and values, one prompt of 2,048 tokens in all ten layers, and 0.85 on ordinary
/// made-up ones. Where large terms cancel in an entry, the weights' rounding to bf16 can put a
/// right result outside it: a few in a million over made-up tokens. These are figures of that model
/// and not of a card; what an H100 gave stands in `kernels/sm90-fa3/README.md`.
///
/// Of each `LANES` threads of `prepare` the last serves no request: its build of 64 threads takes
/// up to 62.
///
/// The build reads the numbers of heads at launch. The bytes from the queries, the starts and the
/// result count in 32 bits and those from the pool in 64 (`index64` in the build's spec): the pool
/// may pass 2 GB, a step's queries of 8 KiB a token do not.
#[kernel_contract(
    { prepare: FA3_PREPARE_VARLEN_W2, forward: FA3_FWD_HD256_BF16_PAGED_SPLIT_CAUSAL, S: HEADS_16_2, T: M128, SCALE_LOG2: 0x3DB8_AA3B, on: UNSERVED },
)]
pub fn flash_rows<
    const S: PagedKv,
    const T: FlashTiles,
    const SCALE_LOG2: u32,
    PREPARE_THREADS: Of<prepare, block>,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    slots: Param,
>(
    io: attend::Buffers<bf16, S, tokens, requests, pages, slots>,
    lengths: Scratch![i32; REQS],
    splits: Scratch![i32; REQS],
    near: Scratch![i32; REQS],
    counter: Scratch![i32; 1],
    lse: Unread![f32; S.HEADS, ROWS],
) {
    let last = |t, r| io.lens[r] - io.starts[r + 1] + t;
    masked![
        io.kv[paged(bf16, S, io.table, S.V_AT, r, p, S.KV * i + el)][t < tokens, j < S.MAX_LEN, el < S.KV, r < requests, (p, i) = split(j, S.PAGE)]
        where io.starts[r] <= t && t < io.starts[r + 1]
            && last(t, r) < j && j < last(t, r) + T.BEHIND && j < io.lens[r]
    ];
    let planned = launch(
        [1],
        prepare {
            leftpad_k_ptr: NULL,
            num_splits_static: 1,
            num_splits_dynamic_ptr: &mut splits,
            ..prepare_slots::<S, T, requests, tokens>(io.lens, io.starts, lengths, near, counter)
        },
    );
    let attended = launch(
        [T.CORES],
        forward {
            params: fields {
                mainloop: fields {
                    ptr_K: io.kv + S.K_AT,
                    ptr_V: io.kv + S.V_AT,
                    leftpad_k: NULL,
                },
                scheduler: fields {
                    num_splits_dynamic_ptr: &splits,
                },
                ..no_split::<1>()
            },
            ..forward_slots::<S, T, SCALE_LOG2, tokens, requests, pages, slots>(
                io.out, io.q, io.table, io.lens, io.starts, lengths, near, counter, lse,
            )
        },
    )
    .after(planned);
    // The keys and values find their page by the table, so its range holds from the start, though
    // the first launch is not given it.
    requires![at planned:
        REQS <= slots,
        slots <= S.MAX_SLOTS,
        forall |x < slots * S.TABLE_ROW| 0 <= io.table[x] && io.table[x] < pages,
    ];
    requires![at [planned, attended]:
        REQS + PREPARE_THREADS / T.LANES <= PREPARE_THREADS,
        PAGES <= S.MAX_PAGES,
    ];
    in_ranges![];
    attend([planned, attended], [planned, attended], attended, io);
}
