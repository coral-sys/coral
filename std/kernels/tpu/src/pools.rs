//! **The pool of keys and values of a layer.** One array `bf16[pages, PAGE, 2, KV_HEADS, HEAD]`:
//! page, position in the page, the keys and then the values, head. The plan verifier takes this
//! order, in which the keys of a position are one run of numbers, and none with a key beside the
//! value of each head. A chip that has one head holds the same bytes either way,
//! `[pages, PAGE, 1, 2, HEAD]`, which is what the attention of `tools/tpubuild` reads; for more
//! heads a chip the two differ.

use coral_kernel_contract_parts::latent::PagedLatent;

/// The heads and the pages of a pool, or of the part of one that a launch is given.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(non_snake_case, reason = "a contract reads these as constants")]
pub struct PairedKv {
    /// Query heads.
    pub HEADS: usize,
    /// Key and value heads.
    pub KV_HEADS: usize,
    /// Numbers of a head.
    pub HEAD: usize,
    /// Positions of a page.
    pub PAGE: usize,
    /// Numbers of a query row, `HEADS * HEAD`.
    pub Q: usize,
    /// Numbers of a key row or a value row, `KV_HEADS * HEAD`.
    pub KV: usize,
    /// Bytes of a position: the keys and the values of all its heads.
    pub ROW_BYTES: usize,
    /// Bytes of a page.
    pub PAGE_BYTES: usize,
    /// Bytes of the keys, or of the values, of a position.
    pub KV_BYTES: usize,
    /// The longest request, in positions.
    pub MAX_LEN: usize,
    /// Entries of the page table a request: `MAX_LEN / PAGE`, or fewer where old pages leave.
    pub TABLE_ROW: usize,
    /// The most requests that a table holds.
    pub MAX_SLOTS: usize,
}

/// Positions of a page.
pub const PAGE: usize = 128;

/// The most requests that a deployment holds at once.
pub const MAX_SLOTS: usize = 32;

/// The most pages of a pool: those that the programs are made for ([`crate::binaries`]). So many
/// hold [`MAX_SLOTS`] requests of [`MAX_LEN`] positions that share none.
pub const MOST_PAGES: usize = 2_048;

/// The longest request, in positions.
pub const MAX_LEN: usize = 8_192;

/// The pool in bf16 for so many query heads, and key and value heads, of `head` numbers, with pages
/// of `positions` positions, requests of `max_len` positions at the most and a table for
/// `max_slots` of them.
#[must_use]
pub const fn paired(
    heads: usize,
    kv_heads: usize,
    head: usize,
    positions: usize,
    max_len: usize,
    max_slots: usize,
) -> PairedKv {
    let bf16 = 2;
    let row = 2 * kv_heads * head * bf16;
    PairedKv {
        HEADS: heads,
        KV_HEADS: kv_heads,
        HEAD: head,
        PAGE: positions,
        Q: heads * head,
        KV: kv_heads * head,
        ROW_BYTES: row,
        PAGE_BYTES: positions * row,
        KV_BYTES: kv_heads * head * bf16,
        MAX_LEN: max_len,
        TABLE_ROW: max_len / positions,
        MAX_SLOTS: max_slots,
    }
}

/// The pool of a layer of DeepSeek-V2-Lite for `heads` query heads: `bf16[pages, PAGE, 640]`, a
/// position's normed latent, 512 numbers, the turned part of its key, 64, and 64 that are left
/// free, so that the key's part fills a whole tile of 128. Requests have `max_len` positions at the
/// most, a table holds `max_slots` of them, and the pool has `max_pages` pages at the most.
///
/// The gain is the f64 that the authors' code gets for `0.1 * mscale_all_dim * ln(factor) + 1`,
/// whole over `2^50`.
#[must_use]
pub const fn latents(
    heads: usize,
    positions: usize,
    max_len: usize,
    max_slots: usize,
    max_pages: usize,
) -> PagedLatent {
    let (latent, rope, free, bf16) = (512, 64, 64, 2);
    let row = latent + rope + free;
    PagedLatent {
        HEADS: heads,
        NOPE: 128,
        ROPE: rope,
        LATENT: latent,
        VALUE: 128,
        CELL: row,
        GAIN_NUM: 1_419_538_855_528_081,
        GAIN_DEN: 1 << 50,
        PAGE: positions,
        PAGE_BYTES: positions * row * bf16,
        MAX_LEN: max_len,
        TABLE_ROW: max_len / positions,
        MAX_SLOTS: max_slots,
        MAX_PAGES: max_pages,
    }
}

/// The pool of one of eight ranks, 2 of the 16 heads, with the limits of the programs that there
/// are.
pub const LATENTS_2: PagedLatent = latents(2, PAGE, 131_072, MAX_SLOTS, 5_120);

/// **How many pages a request may list in the store of Gemma 3 27B's layers that see the whole
/// text**, and with it that model's longest request, `PAGE` positions a page. This line alone says
/// it: the pools, the contracts and the programs' sizes follow.
pub const WHOLE_TABLE_ROW: usize = 1_024;

/// How many pages a request may list in the store of its layers with a window: those that the
/// window and a step's own rows reach, however long the request is. This line alone says it.
pub const WINDOW_TABLE_ROW: usize = 32;

/// A rank's pool of a layer of Gemma 3 27B that sees the whole text: 4 query heads over 2 key and
/// value heads.
pub const HEADS_4_2: PairedKv = paired(4, 2, 128, PAGE, PAGE * WHOLE_TABLE_ROW, SLOTS_4_2);

/// The most requests that hold pages of Gemma's pools at once.
pub const SLOTS_4_2: usize = 64;

/// How many pictures of Gemma 3 27B each chip keeps for the steps that read them: one. So a step
/// reads one picture, and the pictures of a request go in one after the other. The store has one
/// place, so no launch is handed the number of a place: it points at the store's first byte
/// (`coral_planner_lm::plan::one_place`), the contract's views name the place
/// ([`crate::contracts::ranks::pictures`]), and the start holds the contract whole against its
/// declaration.
pub const PLACES_5376: usize = 1;

/// The same of a layer with a window: the table lists a request's last pages alone.
pub const HEADS_4_2_SLID: PairedKv = PairedKv {
    TABLE_ROW: WINDOW_TABLE_ROW,
    ..HEADS_4_2
};

const _: () = assert!(MOST_PAGES * PAGE == MAX_SLOTS * MAX_LEN);

/// **The numbers of DeepSeek-V2-Lite's form in which the pages are dealt to the eight chips.** They
/// stand here alone: the programs, the contracts and the catalog take them from here.
pub mod dealt {
    use super::{latents, PagedLatent};
    use coral_plan_schema::kernel::BatchBucketWire;

    /// The parts of a pool, one a chip: a run of pages each, end to end.
    pub const PARTS: usize = 8;

    /// Positions of a page.
    pub const PAGE: usize = 256;

    /// The most requests that a deployment holds at once.
    pub const REQUESTS: usize = 256;

    /// The longest request, in positions. A page list has 512 entries.
    pub const MAX_LEN: usize = 131_072;

    /// The pages of a pool, for which the programs are made, 2,560 of them on each chip.
    pub const PAGES: usize = 20_480;

    /// The most rows of a step.
    pub const ROWS: usize = 2_048;

    /// The one pool of a layer, for all 16 query heads.
    pub const POOL: PagedLatent = latents(16, PAGE, MAX_LEN, REQUESTS, PAGES);

    /// The bytes of a chip's part of it.
    pub const PART_BYTES: usize = PAGES / PARTS * POOL.PAGE_BYTES;
    const _: () = assert!(PART_BYTES * PARTS == PAGES * POOL.PAGE_BYTES);

    const fn step(requests: usize, tokens: usize) -> BatchBucketWire {
        BatchBucketWire {
            requests: requests as u64,
            tokens: tokens as u64,
        }
    }

    /// The most requests of a step with a prompt whose program is made for few.
    pub const FEW: usize = 32;

    /// The step sizes: a token of each of so many requests, then longer ones with prompts. The last
    /// three are those with prompts again, for at most [`FEW`] requests: their programs go through
    /// page lists of so many and choose as many tokens at the most.
    pub const STEPS: &[BatchBucketWire] = &[
        step(32, 32),
        step(64, 64),
        step(128, 128),
        step(REQUESTS, 256),
        step(REQUESTS, 512),
        step(REQUESTS, 1_024),
        step(REQUESTS, ROWS),
        step(FEW, 512),
        step(FEW, 1_024),
        step(FEW, ROWS),
    ];

    /// The part of [`STEPS`] in front of those for few requests, and those.
    pub const STEPS_OF_MANY: &[BatchBucketWire] = STEPS.split_at(7).0;
    /// See [`STEPS_OF_MANY`].
    pub const STEPS_OF_FEW: &[BatchBucketWire] = STEPS.split_at(7).1;
}

/// **The numbers of the form for eight chips with 32 GB each**, for Llama 3.1 8B. They stand here
/// alone: the programs, the contracts, the catalog and the target take them from here.
pub mod v6e {
    use super::{paired, PairedKv};
    use coral_plan_schema::kernel::BatchBucketWire;

    /// Positions of a page.
    pub const PAGE: usize = 256;

    /// The most requests that a deployment holds at once.
    pub const REQUESTS: usize = 256;

    /// The longest request, in positions: the model's own context. A page list has 512 entries.
    pub const MAX_LEN: usize = 131_072;

    /// The pages of a pool, for which the programs are made: as many as a chip has room for beside
    /// the weights and two steps' own arrays. They do not hold [`REQUESTS`] of [`MAX_LEN`].
    pub const PAGES: usize = 6_400;

    /// The most rows of a step.
    pub const ROWS: usize = 2_048;

    pub(super) const fn step(requests: usize, tokens: usize) -> BatchBucketWire {
        BatchBucketWire {
            requests: requests as u64,
            tokens: tokens as u64,
        }
    }

    /// The most requests of the steps with prompts that are there again for few of them.
    pub const FEW: usize = 32;

    /// The step sizes: a token of each of so many requests, and longer ones with prompts. The last
    /// three are those with prompts again, for at most [`FEW`] requests: their programs go through
    /// page lists of so many and choose as many tokens at the most.
    pub const STEPS: &[BatchBucketWire] = &[
        step(32, 32),
        step(64, 64),
        step(128, 128),
        step(REQUESTS, 256),
        step(REQUESTS, 512),
        step(REQUESTS, 1_024),
        step(REQUESTS, ROWS),
        step(FEW, 512),
        step(FEW, 1_024),
        step(FEW, ROWS),
    ];

    /// The part of [`STEPS`] in front of those for few requests, and those.
    pub const STEPS_OF_MANY: &[BatchBucketWire] = STEPS.split_at(7).0;
    /// See [`STEPS_OF_MANY`].
    pub const STEPS_OF_FEW: &[BatchBucketWire] = STEPS.split_at(7).1;

    /// A rank's pool of a layer: 4 query heads, 1 key and value head.
    pub const HEADS_4_1: PairedKv = paired(4, 1, 128, PAGE, MAX_LEN, REQUESTS);
}

/// **The numbers of the same form for Qwen3.6 35B-A3B**, which has recurrent layers too. They stand
/// here alone, as [`v6e`]'s do; the two models share the step sizes. No target of this tree
/// launches the rows that it has alone.
pub mod width_2048 {
    use super::{paired, v6e, PairedKv};
    use coral_plan_schema::kernel::BatchBucketWire;

    /// Positions of a page.
    pub const PAGE: usize = 256;

    /// The most requests that a deployment holds at once.
    pub const REQUESTS: usize = 256;

    /// The longest request, in positions. A page list has 512 entries.
    pub const MAX_LEN: usize = 131_072;

    /// The pages of a pool, for which the programs are made.
    pub const PAGES: usize = 6_400;

    /// The most rows of a step.
    pub const ROWS: usize = v6e::ROWS;

    /// The most requests of the steps with prompts that are there again for few of them.
    pub const FEW: usize = 32;

    /// The step sizes: a token of each of so many requests, and longer ones with prompts. The last
    /// four are those with prompts again, for at most [`FEW`] requests: a program that has places
    /// for so many touches as many of the states and page lists.
    pub const STEPS: &[BatchBucketWire] = &[
        v6e::step(32, 32),
        v6e::step(64, 64),
        v6e::step(128, 128),
        v6e::step(REQUESTS, 256),
        v6e::step(REQUESTS, 512),
        v6e::step(REQUESTS, 1_024),
        v6e::step(REQUESTS, ROWS),
        v6e::step(FEW, 256),
        v6e::step(FEW, 512),
        v6e::step(FEW, 1_024),
        v6e::step(FEW, ROWS),
    ];

    /// The part of [`STEPS`] in front of those for few requests, and those.
    pub const STEPS_OF_MANY: &[BatchBucketWire] = STEPS.split_at(7).0;
    /// See [`STEPS_OF_MANY`].
    pub const STEPS_OF_FEW: &[BatchBucketWire] = STEPS.split_at(7).1;

    /// One of the two key and value heads of an attention layer, 256 numbers a head, with the two
    /// query heads that one rank computes of the 8 that attend to it.
    pub const HEADS_2_1: PairedKv = paired(2, 1, 256, PAGE, MAX_LEN, REQUESTS);

    const _: () = assert!(REQUESTS == v6e::REQUESTS);
}

/// **What DeepSeek-V4-Flash keeps on the mesh**: rows of codes with their scales in one array, and
/// their turned numbers in another, at one place in both.
pub mod v4 {
    use coral_kernel_contract_parts::index::IndexRows;

    /// The numbers of such a row and of its pages.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    #[allow(non_snake_case, reason = "a contract reads these as constants")]
    pub struct ScaledRows {
        /// Numbers of a row that are rounded, a byte each.
        pub STAYS: usize,
        /// Rounded numbers that share a scale. The scales, a byte each, stand behind the codes. A
        /// row that is no number has 255 in all of them, which is none.
        pub SCALE: usize,
        /// Numbers behind them, which turn by position.
        pub TURNED: usize,
        /// Bytes from a row of codes to the next. Those behind the scales are written as zeros,
        /// and nobody reads them.
        pub ROW: usize,
        /// Where a row's turned numbers begin in their array, in bytes from the row's start.
        pub TURNED_AT: usize,
        /// Bytes from a row of turned numbers to the next.
        pub TURNED_ROW: usize,
        /// Rows a page: one for each position, or one for a block of them.
        pub PAGE: usize,
        /// The longest request, in positions.
        pub MAX_LEN: usize,
        /// Table entries a request.
        pub TABLE_ROW: usize,
        /// The most requests a table holds.
        pub MAX_SLOTS: usize,
    }

    /// Rows of a compressor's values and gates, kept in 32 bits, and their pages.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    #[allow(non_snake_case, reason = "a contract reads these as constants")]
    pub struct CompressorRows {
        /// Values of a compressor's row that a chip keeps, an eighth of them, and as many gates
        /// behind them. Where an entry is made of two blocks, a row has numbers for the earlier one
        /// and for its own, and a chip keeps an eighth of each, one behind the other.
        pub WIDTH: usize,
        /// Where they begin in a position's row, in numbers.
        pub AT: usize,
        /// Numbers from a position's row to the next: of all compressors that keep theirs there.
        pub ROW: usize,
        /// Positions a page.
        pub PAGE: usize,
        /// The longest request, in positions.
        pub MAX_LEN: usize,
        /// Table entries a request.
        pub TABLE_ROW: usize,
        /// The most requests a table holds.
        pub MAX_SLOTS: usize,
    }

    /// Rows of a step at the most.
    pub const ROWS: usize = 1_024;
    /// Requests of a step at the most.
    pub const REQUESTS: usize = 32;
    /// The longest text that the eight chips take, in positions: the model's own is 524,288.
    pub const LONGEST: usize = 40_960;
    /// Rows of the table of angles, one a position.
    pub const ANGLES: usize = LONGEST;
    /// Pages of the window's store.
    pub const WINDOW_PAGES: usize = 384;

    /// The window's rows. A request lists the pages of its last 128 positions and of a step's rows
    /// behind them: ten, where neither end is a page's.
    pub const WINDOW: ScaledRows = ScaledRows {
        STAYS: 448,
        SCALE: 64,
        TURNED: 64,
        ROW: 512,
        TURNED_AT: 0,
        TURNED_ROW: 128,
        PAGE: 128,
        MAX_LEN: LONGEST,
        TABLE_ROW: 10,
        MAX_SLOTS: REQUESTS,
    };

    /// Raw rows of `width` values from number `at` of a row of `row`, in the pages of a store that
    /// gives back what lies more than 128 positions behind, as [`WINDOW`]'s.
    const fn raw(width: usize, at: usize, row: usize) -> CompressorRows {
        CompressorRows {
            WIDTH: width,
            AT: at,
            ROW: row,
            PAGE: WINDOW.PAGE,
            MAX_LEN: WINDOW.MAX_LEN,
            TABLE_ROW: WINDOW.TABLE_ROW,
            MAX_SLOTS: REQUESTS,
        }
    }

    /// The chips that share out a raw row's numbers.
    const CHIPS: usize = 8;

    /// Numbers of a raw row for blocks of 4: 320 that are kept, and 64 that fill it up to three of
    /// the 128 that lie side by side in a chip's memory. They are written as zeros and nobody reads
    /// them.
    const ROW_4: usize = 384;

    /// Those of the entries of blocks of 4.
    pub const RAW_4: CompressorRows = raw(1_024 / CHIPS, 0, ROW_4);
    /// Those of the index's entries, behind them in the same rows.
    pub const RAW_INDEX: CompressorRows = raw(256 / CHIPS, 2_048 / CHIPS, ROW_4);
    /// Those of the entries of blocks of 128.
    pub const RAW_128: CompressorRows = raw(512 / CHIPS, 0, 1_024 / CHIPS);

    /// Pages of the store of entries, each for 128 positions. It keeps every page of a request.
    pub const ENTRY_PAGES: usize = 6_400;

    /// Entries of blocks of `block` positions, in the form of [`WINDOW`]'s rows.
    const fn entry(block: usize) -> ScaledRows {
        ScaledRows {
            PAGE: WINDOW.PAGE / block,
            TABLE_ROW: LONGEST / WINDOW.PAGE,
            ..WINDOW
        }
    }

    /// The entries of blocks of 4: 32 a page.
    pub const ENTRY_4: ScaledRows = entry(4);
    /// Those of blocks of 128: one a page.
    pub const ENTRY_128: ScaledRows = entry(128);

    /// The index's entries: one for a block of 4, 32 a page, whole on each chip. A page of codes
    /// has `PAGE_BYTES`; the scales stand in an array of their own, one in 32 bits for each entry.
    pub const INDEX: IndexRows = IndexRows {
        HEADS: 64,
        WIDTH: 128,
        STAYS: 64,
        PAIRS: 32,
        BLOCK: 4,
        EACH: 32,
        PAGE_BYTES: 32 * 128,
        MAX_LEN: LONGEST,
        TABLE_ROW: LONGEST / WINDOW.PAGE,
        MAX_SLOTS: REQUESTS,
    };
    /// Entries of the index that a row's search takes at the most.
    pub const CHOSEN: usize = 512;
    /// Entries that lie one behind the other in one chip's part of the search.
    pub const RUN: usize = 32;
    /// Entries that a chip's part has in the longest text.
    pub const PLACES: usize = LONGEST / 4 / 8;
    /// Whole numbers of a row's choice, each with the truths of 32 entries.
    pub const TRUTHS: usize = 8 * PLACES / 32;
}
