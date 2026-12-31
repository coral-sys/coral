//! DeepSeek-V4-Flash's attention for steps of prompts, over unpacked rows: which pages the step's
//! tokens read and each token's places among them, once a step; then in each layer those pages as
//! numbers of 16 bits, and FlashMLA's kernel for 64 heads over them, four tokens of 16 heads a
//! block. No plan of parts, no join. The two layers without entries stay
//! with [`super::window_attention`]: this form would save them only 0.2 ms of a step of 2,048
//! tokens, calculated from times on an H100.
//!
//! **Four tokens of one request share a block**, since tokens of a text that stand next to each
//! other read nearly the same kept rows: each is loaded once for the four. A block's list has each
//! place once, with four bits that say which of its tokens read it, and behind the places a word
//! with the block's first token and how many it has: the last block of a request has what is left,
//! and blocks behind all requests have none. So a step has `ROWS / 4 + REQS` blocks. Which tokens a
//! list names is stated, by the tables that it was made from (`blocks_of_rows` and those behind
//! it); one thing is not: that a token chose an entry that it reads, where all of its request's are
//! unpacked.
use crate::binaries::code::*;
use crate::pools::{kept_scale, kept_scale_log2, V4_ENTRIES_128, V4_ENTRIES_4, V4_ROWS};
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::index::counted_blocks;
use coral_kernel_contract_parts::kept::{
    attend_unpacked_and_chosen, attend_unpacked_and_entries, blocks_of_rows, chosen_readers,
    entries_by_from, entry_pages_by_from, entry_places, entry_readers, pages_by_from,
    unpacked_places, window_places, window_readers, PagedRows,
};

/// The attention of a layer over the window's last `WINDOW` rows and over every entry of a closed
/// block of `BLOCK` positions. The window's pages are `TAKEN` at the most: `x` tokens of a request
/// read `x + WINDOW - 1` positions one behind the other, and those lie on at most `x / 128 + 3`
/// pages, so 4,096 tokens of 32 requests lie on 128. The scheduler counts them so too
/// (`Window::costs`, `server/scheduling-policy`). **A page without a place would cost its tokens
/// their nearest positions**: the contract asks that a step's tokens and requests need no more, and
/// `pages` stops the program should one need more all the same. `pages` has room for
/// `REQUEST_SLOTS` requests.
/// `COLUMNS` are the window of `TOGETHER` rows and as many entries as the longest text has, in
/// whole turns of a block's 128 threads, and `TAKEN_2` pages all of those that `REQS` such texts
/// have. So no text is too long for it.
///
/// A block of `unpack` makes `LINES` rows.
///
/// Each page lies inside its store: that is what the facts say.
#[kernel_contract(
    { pages: V4_UNPACK_PAGES_I32, pages_2: V4_UNPACK_PAGES_I32, rows: V4_INDEX_ROWS_I32, places: V4_FOUR_PLACES_I32, unpack: V4_UNPACK_ROWS_BF16, unpack_2: V4_UNPACK_ROWS_BF16, attend: FLASHMLA_V4_PROMPT_FOUR, S: V4_ROWS, E: V4_ENTRIES_128, BLOCK: 128, BLOCKS: 4096, TAKEN_2: 131_072, COLUMNS: 4352, HEADS: 16, TOGETHER: 4, APART: 8, PLACES: 268_435_456, BEFORE: 3, FILLED: 64, LEN: 512, WINDOW: 128, SMS: 132, SCALE: kept_scale(&V4_ROWS).to_bits(), SCALE_LOG2: kept_scale_log2(&V4_ROWS).to_bits(), TAKEN: 128, LINES: 16, REQUEST_SLOTS: 64, on: UNSERVED },
)]
pub fn prompt_entries<
    const S: PagedRows,
    const E: PagedRows,
    const BLOCK: usize,
    const BLOCKS: usize,
    const TAKEN_2: usize,
    const COLUMNS: usize,
    const HEADS: usize,
    const TOGETHER: usize,
    const APART: usize,
    const PLACES: usize,
    const BEFORE: usize,
    const FILLED: usize,
    const LEN: usize,
    const WINDOW: usize,
    const SMS: usize,
    const SCALE: u32,
    const SCALE_LOG2: u32,
    const TAKEN: usize,
    const LINES: usize,
    const REQUEST_SLOTS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    store: Live<PAGES, 1>,
    entry_store: Live<ENTRY_PAGES, 1>,
    slots: Param,
>(
    io: attend_unpacked_and_entries::Buffers<
        bf16,
        S,
        E,
        HEADS,
        { FILLED - HEADS },
        WINDOW,
        TAKEN,
        TAKEN_2,
        BLOCK,
        BLOCKS,
        tokens,
        requests,
        store,
        entry_store,
        slots,
    >,
    from: Scratch![i32; REQS],
    many: Scratch![i32; 1],
    from_2: Scratch![i32; REQS],
    many_2: Scratch![i32; 1],
    list: Scratch![i32; div_ceil(ROWS, TOGETHER) + REQS, COLUMNS + 1],
    counts: Scratch![i32; div_ceil(ROWS, TOGETHER) + REQS],
    kept: Scratch![bf16; TAKEN * S.PAGE + TAKEN_2 * E.PAGE, LEN],
    most: Unread![f32; div_ceil(ROWS, TOGETHER) + REQS, TOGETHER * HEADS],
    lse: Unread![f32; div_ceil(ROWS, TOGETHER) + REQS, TOGETHER * HEADS],
    seen: Unread![i32; 1],
    seen_2: Unread![i32; 1],
) {
    built(pages {
        REQUESTS: REQUEST_SLOTS,
    });
    built(pages_2 {
        REQUESTS: REQUEST_SLOTS,
    });
    built(unpack {
        ROWS_A_BLOCK: LINES,
        CODES: S.STAYS,
        ROW: S.ROW,
        SCALES: S.SCALES,
    });
    built(unpack_2 {
        ROWS_A_BLOCK: LINES,
        CODES: E.STAYS,
        ROW: E.ROW,
        SCALES: E.SCALES,
    });
    built(attend {
        WIDTH: LEN,
        HEADS,
        ROWS_A_BLOCK: TOGETHER,
    });
    let named = launch(
        [1],
        pages {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            first: &io.first,
            low: &io.low,
            listed: &io.listed,
            pages: &mut io.taken,
            from: &mut from,
            count: &mut many,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: 1,
            each: S.PAGE,
            columns: WINDOW,
            most: TAKEN,
        },
    );
    let named_2 = launch(
        [1],
        pages_2 {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table_2,
            first: NULL,
            low: NULL,
            listed: NULL,
            pages: &mut io.taken_2,
            from: &mut from_2,
            count: &mut many_2,
            requests: REQS,
            table_row: E.TABLE_ROW,
            every: BLOCK,
            each: E.PAGE,
            columns: 0,
            most: TAKEN_2,
        },
    )
    .after(named);
    let counted = launch(
        [ROWS],
        rows {
            starts: &io.starts,
            lens: &io.lens,
            table: NULL,
            closed: &mut io.closed,
            counts: NULL,
            pages: NULL,
            requests: REQS,
            table_row: E.TABLE_ROW,
            every: BLOCK,
            columns: BLOCKS,
            each: E.PAGE,
            parts: 1,
            part: 0,
            least: 0,
        },
    )
    .after(named_2);
    let placed = launch(
        [div_ceil(ROWS, TOGETHER) + REQS],
        places {
            starts: &io.starts,
            lens: &io.lens,
            from: &from,
            from_2: &from_2,
            list: &mut list,
            lengths: &mut counts,
            requests: REQS,
            window: WINDOW,
            page: S.PAGE,
            behind: TAKEN * S.PAGE,
            every: BLOCK,
            page_2: E.PAGE,
            rows_2: TAKEN_2 * E.PAGE,
            columns: COLUMNS,
        },
    )
    .after(counted);
    // The first launch of each layer is given `closed`: the plan verifier reads what the entries'
    // ports count by off that one.
    let unpacked_2 = launch(
        [div_ceil(TAKEN_2 * E.PAGE, LINES)],
        unpack_2 {
            pool: io.pool_2 as u8,
            pages: &io.taken_2,
            count: &many_2,
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            requests: REQS,
            out: &mut kept,
            rows: TAKEN_2 * E.PAGE,
            each: E.PAGE,
            behind: TAKEN * S.PAGE,
            page_bytes: E.PAGE_BYTES,
        },
    )
    .after(placed);
    let unpacked = launch(
        [div_ceil(TAKEN * S.PAGE, LINES)],
        unpack {
            pool: io.pool as u8,
            pages: &io.taken,
            count: &many,
            starts: NULL,
            closed: NULL,
            requests: REQS,
            out: &mut kept,
            rows: TAKEN * S.PAGE,
            each: S.PAGE,
            behind: 0,
            page_bytes: S.PAGE_BYTES,
        },
    )
    .after(unpacked_2);
    let attended = launch(
        [div_ceil(ROWS, TOGETHER) + REQS],
        attend {
            params: fields {
                s_q: div_ceil(ROWS, TOGETHER) + REQS,
                s_kv: TAKEN * S.PAGE + TAKEN_2 * E.PAGE,
                h_q: TOGETHER * HEADS,
                h_kv: 1,
                d_qk: LEN,
                d_v: LEN,
                topk: COLUMNS,
                sm_scale: bits(SCALE),
                sm_scale_div_log2: bits(SCALE_LOG2),
                q: io.q,
                kv: &kept,
                indices: &list,
                attn_sink: io.sink,
                topk_length: &counts,
                stride_q_s_q: ROWS,
                stride_q_h_q: LEN,
                stride_kv_s_kv: LEN,
                stride_kv_h_kv: LEN,
                stride_indices_s_q: COLUMNS + 1,
                stride_indices_h_kv: COLUMNS + 1,
                out: io.out,
                max_logits: &mut most,
                lse: &mut lse,
                stride_out_s_q: FILLED * LEN,
                stride_out_h_q: LEN,
                mode: 0,
                num_sm: SMS,
            },
            tensor_map_q: tmap(io.q, [LEN, FILLED, 0]),
            tensor_map_o: tmap(io.out, [LEN, FILLED, 0]),
        },
    )
    .after(unpacked);
    // The entries' ports count by `closed`, which has to stand when the contract begins, so the
    // pages and the places are named once a step. The plan verifier asks that a launch of the rest
    // is given each table that a port names: these two are, one for each store. They count the
    // pages again, a word that nobody reads.
    let seen_at = launch(
        [1],
        pages {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            first: &io.first,
            low: &io.low,
            listed: &io.listed,
            pages: NULL,
            from: NULL,
            count: &mut seen,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: 1,
            each: S.PAGE,
            columns: WINDOW,
            most: TAKEN,
        },
    )
    .after(unpacked);
    let seen_2_at = launch(
        [1],
        pages_2 {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table_2,
            first: NULL,
            low: NULL,
            listed: NULL,
            pages: NULL,
            from: NULL,
            count: &mut seen_2,
            requests: REQS,
            table_row: E.TABLE_ROW,
            every: BLOCK,
            each: E.PAGE,
            columns: 0,
            most: TAKEN_2,
        },
    )
    .after(unpacked);
    let own = |t, r| io.starts[r] <= t && t < io.starts[r + 1];
    in_ranges![];
    // A step has a row: without one its lists are no buffers.
    checks![1 <= ROWS];
    // Three pages a request are enough for a window of a page at the most.
    // A place has 28 bits of its word.
    // The lists' launch is given `from` and `from_2` and no table: whose pages they count is what
    // it asks, and how `closed` goes with the lengths, by which it counts the entries itself. The
    // entries find their page by the second store's table, so its range holds from the start. What
    // to add to a page of the text to have its place: the pages of the requests before, less the
    // first that this one reads. The plan verifier compares the live tokens' own. In the order in
    // which the plan verifier compares it: the length, the start, the count. Which tokens the
    // step's lists name is stated whole: they were made from these very tables, and nothing wrote
    // over either since.
    checks![
        LEN == S.STAYS + S.PAIRS + S.PAIRS,
        TOGETHER == BEFORE + 1,
        WINDOW + BEFORE + BLOCKS <= COLUMNS,
        COLUMNS == WINDOW * div_ceil(COLUMNS, WINDOW),
        WINDOW <= S.PAGE,
        TAKEN * S.PAGE + TAKEN_2 * E.PAGE <= PLACES
    ];
    requires![at [named, named_2, counted, placed, unpacked_2, unpacked, attended, seen_at, seen_2_at]:
        REQS <= REQUEST_SLOTS,
        div_ceil(ROWS, S.PAGE) + REQS + REQS + REQS <= TAKEN,
        REQS * E.TABLE_ROW <= TAKEN_2,
    ];
    requires![at named:
        slots <= S.MAX_SLOTS,
        forall |x < slots * E.TABLE_ROW| 0 <= io.table_2[x] && io.table_2[x] < entry_store,
    ];
    once![at named:
        forall |k < TAKEN| 0 <= io.taken[k] && io.taken[k] < store,
        0 <= many[0] && many[0] <= TAKEN,
        forall |r < REQS| -S.TABLE_ROW <= from[r] && from[r] <= TAKEN,
        pages_by_from::<S, TAKEN, tokens, requests>(io.taken, from, io.table, io.lens, io.starts, io.first, io.low),
    ];
    once![at named_2:
        forall |k < TAKEN_2| 0 <= io.taken_2[k] && io.taken_2[k] < entry_store,
        0 <= many_2[0] && many_2[0] <= TAKEN_2,
        entry_pages_by_from::<E, TAKEN_2, BLOCK, tokens, requests>(io.taken_2, from_2, io.table_2, io.lens, io.starts),
    ];
    once![at counted:
        forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS,
        forall |t < tokens| 0 <= io.closed[t],
        forall |t < tokens, r < requests| own(t, r) ==> BLOCK * io.closed[t] <= io.lens[r] - io.starts[r + 1] + t + 1,
        forall |t < tokens, r < requests| own(t, r) ==> 1 < -io.lens[r] + io.starts[r + 1] - t + BLOCK * io.closed[t] + BLOCK,
        forall |t < ROWS - tokens| io.closed[t + tokens] <= 0,
    ];
    requires![at placed:
        forall |r < REQS| -S.TABLE_ROW <= from[r] && from[r] <= TAKEN,
        pages_by_from::<S, TAKEN, tokens, requests>(io.taken, from, io.table, io.lens, io.starts, io.first, io.low),
        entry_pages_by_from::<E, TAKEN_2, BLOCK, tokens, requests>(io.taken_2, from_2, io.table_2, io.lens, io.starts),
        forall |t < tokens, r < requests| own(t, r) ==> BLOCK * io.closed[t] <= io.lens[r] - io.starts[r + 1] + t + 1,
        forall |t < tokens, r < requests| own(t, r) ==> 1 < -io.lens[r] + io.starts[r + 1] - t + BLOCK * io.closed[t] + BLOCK,
    ];
    once![at placed:
        blocks_of_rows::<1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, COLUMNS, tokens, requests>(list, io.starts),
        window_places::<S, TAKEN, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.taken, io.table, io.lens, io.starts, io.first, io.low),
        window_readers::<0, 1, { APART }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<1, { 1 + 1 }, { TOGETHER }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ BEFORE }, { APART }, 1, 0, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        entry_places::<S, E, TAKEN, TAKEN_2, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.taken_2, io.closed, io.table_2, io.lens, io.starts, io.low),
        entry_readers::<0, 1, { APART }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.closed, io.lens, io.starts, io.low),
        entry_readers::<1, { 1 + 1 }, { TOGETHER }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.closed, io.lens, io.starts, io.low),
        entry_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.closed, io.lens, io.starts, io.low),
        entry_readers::<{ BEFORE }, { APART }, 1, 0, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, PLACES, COLUMNS, tokens, requests>(list, counts, io.closed, io.lens, io.starts, io.low),
    ];
    requires![at unpacked_2: forall |k < TAKEN_2| 0 <= io.taken_2[k] && io.taken_2[k] < entry_store];
    requires![at unpacked: forall |k < TAKEN| 0 <= io.taken[k] && io.taken[k] < store];
    attend_unpacked_and_entries(
        [
            named, named_2, counted, placed, unpacked_2, seen_at, seen_2_at,
        ],
        [named, named_2, counted, placed, seen_at, seen_2_at],
        [named, seen_at],
        [named_2, seen_2_at],
        unpacked_2,
        unpacked,
        attended,
        io,
    );
}

/// The window as [`prompt_entries`] has it, and of the closed blocks' entries the `CHOSEN` that an
/// index chose for each token. `begun` says once a step where each request's entries go: all of
/// them where they are fewer than `CHOSEN` for each of its tokens, else the chosen ones of each
/// token. Attention goes over the step in `PIECES` pieces, one behind the other over the same
/// `PLACES`, so that these are enough for a quarter of the step's tokens with `CHOSEN` each,
/// whatever its texts are: a token of an answer after a long text takes `CHOSEN`, and a long prompt
/// its text's entries once. `begun` says for each piece where its requests' entries go. Most steps
/// have room at once: then the first piece unpacks all of them, and what four pieces cost is three
/// more launches of attention. The sinks are a number a head, so each piece is given all of them.
/// Queries and results are the whole step's: a block finds its tokens by the word behind its list.
/// The numbers of the last two pieces stand in the header, since a contract has no bare numbers.
#[kernel_contract(
    { pages: V4_UNPACK_PAGES_I32, rows: V4_INDEX_ROWS_I32, begin: V4_UNPACKED_FROM_I32, gather: V4_UNPACK_CHOSEN_BF16, unpack: V4_UNPACK_ROWS_BF16, places: V4_FOUR_CHOSEN_I32, attend: FLASHMLA_V4_PROMPT_FOUR, S: V4_ROWS, E: V4_ENTRIES_4, BLOCK: 4, BLOCKS: 131_072, CHOSEN: 512, PLACES: 524_288, COLUMNS: 2304, PIECES: 4, THIRD: 2, FOURTH: 3, HEADS: 16, TOGETHER: 4, APART: 8, SPAN: 268_435_456, BEFORE: 3, FILLED: 64, LEN: 512, WINDOW: 128, SMS: 132, SCALE: kept_scale(&V4_ROWS).to_bits(), SCALE_LOG2: kept_scale_log2(&V4_ROWS).to_bits(), TAKEN: 128, LINES: 16, GATHERED: 32, REQUEST_SLOTS: 64, on: UNSERVED },
)]
pub fn prompt_chosen<
    const S: PagedRows,
    const E: PagedRows,
    const BLOCK: usize,
    const BLOCKS: usize,
    const CHOSEN: usize,
    const PLACES: usize,
    const COLUMNS: usize,
    const PIECES: usize,
    const THIRD: usize,
    const FOURTH: usize,
    const HEADS: usize,
    const TOGETHER: usize,
    const APART: usize,
    const SPAN: usize,
    const BEFORE: usize,
    const FILLED: usize,
    const LEN: usize,
    const WINDOW: usize,
    const SMS: usize,
    const SCALE: u32,
    const SCALE_LOG2: u32,
    const TAKEN: usize,
    const LINES: usize,
    const GATHERED: usize,
    const REQUEST_SLOTS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    store: Live<PAGES, 1>,
    entry_store: Live<ENTRY_PAGES, 1>,
    slots: Param,
>(
    io: attend_unpacked_and_chosen::Buffers<
        bf16,
        S,
        E,
        HEADS,
        { FILLED - HEADS },
        WINDOW,
        TAKEN,
        BLOCK,
        BLOCKS,
        CHOSEN,
        tokens,
        requests,
        store,
        entry_store,
        slots,
    >,
    from: Scratch![i32; REQS],
    many: Scratch![i32; 1],
    from_2: Scratch![i32; PIECES, REQS + 1],
    list: Scratch![i32; PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS), COLUMNS + 1],
    counts: Scratch![i32; PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)],
    kept: Scratch![bf16; TAKEN * S.PAGE + PLACES, LEN],
    most: Unread![f32; PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS), TOGETHER * HEADS],
    lse: Unread![f32; PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS), TOGETHER * HEADS],
    seen: Unread![i32; 1],
) {
    built(pages {
        REQUESTS: REQUEST_SLOTS,
    });
    built(unpack {
        ROWS_A_BLOCK: LINES,
        CODES: S.STAYS,
        ROW: S.ROW,
        SCALES: S.SCALES,
    });
    built(gather {
        ROWS_A_BLOCK: GATHERED,
        CODES: E.STAYS,
        ROW: E.ROW,
        SCALES: E.SCALES,
    });
    built(attend {
        WIDTH: LEN,
        HEADS,
        ROWS_A_BLOCK: TOGETHER,
    });
    let named = launch(
        [1],
        pages {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            first: &io.first,
            low: &io.low,
            listed: &io.listed,
            pages: &mut io.taken,
            from: &mut from,
            count: &mut many,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: 1,
            each: S.PAGE,
            columns: WINDOW,
            most: TAKEN,
        },
    );
    let counted = launch(
        [ROWS],
        rows {
            starts: &io.starts,
            lens: &io.lens,
            table: NULL,
            closed: &mut io.closed,
            counts: &mut io.counts_2,
            pages: NULL,
            requests: REQS,
            table_row: E.TABLE_ROW,
            every: BLOCK,
            columns: CHOSEN,
            each: E.PAGE,
            parts: 1,
            part: 0,
            least: 0,
        },
    )
    .after(named);
    let begun = launch(
        [1],
        begin {
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            from: &mut from_2,
            requests: REQS,
            columns: CHOSEN,
            piece: div_ceil(ROWS, PIECES),
            pieces: PIECES,
            places: PLACES,
        },
    )
    .after(counted);
    // The first launch of each layer is given `closed`: the plan verifier reads what the entries'
    // ports count by off that one.
    let gathered = launch(
        [div_ceil(PLACES, GATHERED)],
        gather {
            pool: io.pool_2 as u8,
            table: &io.table_2,
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            choice: &io.choice,
            from: &from_2,
            out: &mut kept,
            requests: REQS,
            rows: PLACES,
            table_row: E.TABLE_ROW,
            each: E.PAGE,
            columns: CHOSEN,
            behind: TAKEN * S.PAGE,
            page_bytes: E.PAGE_BYTES,
            piece: 0,
            piece_rows: div_ceil(ROWS, PIECES),
        },
    )
    .after(begun);
    let unpacked = launch(
        [div_ceil(TAKEN * S.PAGE, LINES)],
        unpack {
            pool: io.pool as u8,
            pages: &io.taken,
            count: &many,
            starts: NULL,
            closed: NULL,
            requests: REQS,
            out: &mut kept,
            rows: TAKEN * S.PAGE,
            each: S.PAGE,
            behind: 0,
            page_bytes: S.PAGE_BYTES,
        },
    )
    .after(gathered);
    let listed = launch(
        [PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)],
        places {
            choice: &io.choice,
            starts: &io.starts,
            lens: &io.lens,
            closed: &rows(io.closed, ROWS),
            counts: &rows(io.counts_2, ROWS),
            from: &from,
            from_2: &from_2,
            list: &mut list,
            lengths: &mut counts,
            requests: REQS,
            window: WINDOW,
            page: S.PAGE,
            behind: TAKEN * S.PAGE,
            rows_2: PLACES,
            chosen: CHOSEN,
            piece_rows: div_ceil(ROWS, PIECES),
            columns: COLUMNS,
        },
    )
    .after(unpacked);
    let attended = launch(
        [div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS],
        attend {
            params: fields {
                s_q: div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS,
                s_kv: TAKEN * S.PAGE + PLACES,
                h_q: TOGETHER * HEADS,
                h_kv: 1,
                d_qk: LEN,
                d_v: LEN,
                topk: COLUMNS,
                sm_scale: bits(SCALE),
                sm_scale_div_log2: bits(SCALE_LOG2),
                q: io.q,
                kv: &kept,
                indices: &list,
                attn_sink: io.sink,
                topk_length: &counts,
                stride_q_s_q: ROWS,
                stride_q_h_q: LEN,
                stride_kv_s_kv: LEN,
                stride_kv_h_kv: LEN,
                stride_indices_s_q: COLUMNS + 1,
                stride_indices_h_kv: COLUMNS + 1,
                out: io.out,
                max_logits: &mut most,
                lse: &mut lse,
                stride_out_s_q: FILLED * LEN,
                stride_out_h_q: LEN,
                mode: 0,
                num_sm: SMS,
            },
            tensor_map_q: tmap(io.q, [LEN, FILLED, 0]),
            tensor_map_o: tmap(io.out, [LEN, FILLED, 0]),
        },
    )
    .after(listed);
    // Each piece unpacks its entries over those of the piece before, which has read them. A step
    // that had room at once was unpacked by the first, and these find nothing to do.
    let gathered_2 = launch(
        [div_ceil(PLACES, GATHERED)],
        gather {
            pool: io.pool_2 as u8,
            table: &io.table_2,
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            choice: &io.choice,
            from: &from_2,
            out: &mut kept,
            requests: REQS,
            rows: PLACES,
            table_row: E.TABLE_ROW,
            each: E.PAGE,
            columns: CHOSEN,
            behind: TAKEN * S.PAGE,
            page_bytes: E.PAGE_BYTES,
            piece: 1,
            piece_rows: div_ceil(ROWS, PIECES),
        },
    )
    .after(attended);
    let attended_2 = launch(
        [div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS],
        attend {
            params: fields {
                s_q: div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS,
                s_kv: TAKEN * S.PAGE + PLACES,
                h_q: TOGETHER * HEADS,
                h_kv: 1,
                d_qk: LEN,
                d_v: LEN,
                topk: COLUMNS,
                sm_scale: bits(SCALE),
                sm_scale_div_log2: bits(SCALE_LOG2),
                q: io.q,
                kv: &kept,
                indices: &list
                    + (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * (COLUMNS + 1)
                        * size(i32),
                attn_sink: io.sink,
                topk_length: &counts
                    + (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) * size(i32),
                stride_q_s_q: ROWS,
                stride_q_h_q: LEN,
                stride_kv_s_kv: LEN,
                stride_kv_h_kv: LEN,
                stride_indices_s_q: COLUMNS + 1,
                stride_indices_h_kv: COLUMNS + 1,
                out: io.out,
                max_logits: &mut most
                    + (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * TOGETHER
                        * HEADS
                        * size(f32),
                lse: &mut lse
                    + (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * TOGETHER
                        * HEADS
                        * size(f32),
                stride_out_s_q: FILLED * LEN,
                stride_out_h_q: LEN,
                mode: 0,
                num_sm: SMS,
            },
            tensor_map_q: tmap(io.q, [LEN, FILLED, 0]),
            tensor_map_o: tmap(io.out, [LEN, FILLED, 0]),
        },
    )
    .after(gathered_2);
    let gathered_3 = launch(
        [div_ceil(PLACES, GATHERED)],
        gather {
            pool: io.pool_2 as u8,
            table: &io.table_2,
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            choice: &io.choice,
            from: &from_2,
            out: &mut kept,
            requests: REQS,
            rows: PLACES,
            table_row: E.TABLE_ROW,
            each: E.PAGE,
            columns: CHOSEN,
            behind: TAKEN * S.PAGE,
            page_bytes: E.PAGE_BYTES,
            piece: THIRD,
            piece_rows: div_ceil(ROWS, PIECES),
        },
    )
    .after(attended_2);
    let attended_3 = launch(
        [div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS],
        attend {
            params: fields {
                s_q: div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS,
                s_kv: TAKEN * S.PAGE + PLACES,
                h_q: TOGETHER * HEADS,
                h_kv: 1,
                d_qk: LEN,
                d_v: LEN,
                topk: COLUMNS,
                sm_scale: bits(SCALE),
                sm_scale_div_log2: bits(SCALE_LOG2),
                q: io.q,
                kv: &kept,
                indices: &list
                    + THIRD
                        * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * (COLUMNS + 1)
                        * size(i32),
                attn_sink: io.sink,
                topk_length: &counts
                    + THIRD * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) * size(i32),
                stride_q_s_q: ROWS,
                stride_q_h_q: LEN,
                stride_kv_s_kv: LEN,
                stride_kv_h_kv: LEN,
                stride_indices_s_q: COLUMNS + 1,
                stride_indices_h_kv: COLUMNS + 1,
                out: io.out,
                max_logits: &mut most
                    + THIRD
                        * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * TOGETHER
                        * HEADS
                        * size(f32),
                lse: &mut lse
                    + THIRD
                        * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * TOGETHER
                        * HEADS
                        * size(f32),
                stride_out_s_q: FILLED * LEN,
                stride_out_h_q: LEN,
                mode: 0,
                num_sm: SMS,
            },
            tensor_map_q: tmap(io.q, [LEN, FILLED, 0]),
            tensor_map_o: tmap(io.out, [LEN, FILLED, 0]),
        },
    )
    .after(gathered_3);
    let gathered_4 = launch(
        [div_ceil(PLACES, GATHERED)],
        gather {
            pool: io.pool_2 as u8,
            table: &io.table_2,
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            choice: &io.choice,
            from: &from_2,
            out: &mut kept,
            requests: REQS,
            rows: PLACES,
            table_row: E.TABLE_ROW,
            each: E.PAGE,
            columns: CHOSEN,
            behind: TAKEN * S.PAGE,
            page_bytes: E.PAGE_BYTES,
            piece: FOURTH,
            piece_rows: div_ceil(ROWS, PIECES),
        },
    )
    .after(attended_3);
    let attended_4 = launch(
        [div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS],
        attend {
            params: fields {
                s_q: div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS,
                s_kv: TAKEN * S.PAGE + PLACES,
                h_q: TOGETHER * HEADS,
                h_kv: 1,
                d_qk: LEN,
                d_v: LEN,
                topk: COLUMNS,
                sm_scale: bits(SCALE),
                sm_scale_div_log2: bits(SCALE_LOG2),
                q: io.q,
                kv: &kept,
                indices: &list
                    + FOURTH
                        * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * (COLUMNS + 1)
                        * size(i32),
                attn_sink: io.sink,
                topk_length: &counts
                    + FOURTH * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) * size(i32),
                stride_q_s_q: ROWS,
                stride_q_h_q: LEN,
                stride_kv_s_kv: LEN,
                stride_kv_h_kv: LEN,
                stride_indices_s_q: COLUMNS + 1,
                stride_indices_h_kv: COLUMNS + 1,
                out: io.out,
                max_logits: &mut most
                    + FOURTH
                        * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * TOGETHER
                        * HEADS
                        * size(f32),
                lse: &mut lse
                    + FOURTH
                        * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS)
                        * TOGETHER
                        * HEADS
                        * size(f32),
                stride_out_s_q: FILLED * LEN,
                stride_out_h_q: LEN,
                mode: 0,
                num_sm: SMS,
            },
            tensor_map_q: tmap(io.q, [LEN, FILLED, 0]),
            tensor_map_o: tmap(io.out, [LEN, FILLED, 0]),
        },
    )
    .after(gathered_4);
    // The plan verifier asks that a launch of each layer is given each table that a port names:
    // `gathered` has the second store's, this one the first's. It counts the window's pages again,
    // a word that nobody reads.
    let seen_at = launch(
        [1],
        pages {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            first: &io.first,
            low: &io.low,
            listed: &io.listed,
            pages: NULL,
            from: NULL,
            count: &mut seen,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: 1,
            each: S.PAGE,
            columns: WINDOW,
            most: TAKEN,
        },
    )
    .after(listed);
    in_ranges![];
    // A step has a row: without one its lists are no buffers.
    checks![1 <= ROWS];
    // Each piece of the step stores its own rows of the results and loads none; this read keeps
    // those of the pieces before as they stand.
    reads![at [attended_2, attended_3, attended_4]: io.out[size(bf16) * (FILLED * LEN * t + e)][t < ROWS, _ < 1, e < HEADS * LEN]];
    // A place has 28 bits of its word.
    // Three pages a request are enough for a window of a page at the most.
    // Which rows of the window a list names is stated whole, and by which token each is read; of
    // the entries' places all but one thing (`chosen_readers`). The lists' launch is given `from`
    // and no table: whose pages it counts is what it asks. The attention asks for what the list's
    // launch leaves. So does each piece behind the first, of the range of the places that it reads.
    // The entries find their page by the second store's table, so its range holds from the start. A
    // number of the choice goes into the table's row only below this count. The plan verifier reads
    // what a layer's ports count by off its first launch, so the facts of `counted` are asked here
    // too, though a launch behind is given all three tables. What to add to a page of the text to
    // have its place: the pages of the requests before, less the first that this one reads. Each
    // layer's list goes by it. The bounds stand here by themselves, since a launch asks for what
    // one before it leaves by the same words alone.
    checks![
        LEN == S.STAYS + S.PAIRS + S.PAIRS,
        TOGETHER == BEFORE + 1,
        TAKEN * S.PAGE + PLACES <= SPAN,
        WINDOW + BEFORE + TOGETHER * CHOSEN <= COLUMNS,
        COLUMNS == WINDOW * div_ceil(COLUMNS, WINDOW),
        WINDOW <= S.PAGE,
        PIECES == FOURTH + 1,
        FOURTH == THIRD + 1,
        THIRD == 1 + 1
    ];
    requires![at [named, counted, begun, gathered, unpacked, listed, attended, gathered_2, attended_2, gathered_3, attended_3, gathered_4, attended_4, seen_at]:
        REQS <= REQUEST_SLOTS,
        div_ceil(ROWS, S.PAGE) + REQS + REQS + REQS <= TAKEN,
        ROWS == PIECES * TOGETHER * div_ceil(ROWS, PIECES * TOGETHER),
        div_ceil(ROWS, PIECES) * CHOSEN <= PLACES,
    ];
    requires![at [named, counted]: REQS <= slots];
    requires![at named:
        slots <= S.MAX_SLOTS,
        forall |x < slots * E.TABLE_ROW| 0 <= io.table_2[x] && io.table_2[x] < entry_store,
    ];
    once![at named:
        forall |k < TAKEN| 0 <= io.taken[k] && io.taken[k] < store,
        0 <= many[0] && many[0] <= TAKEN,
        forall |r < REQS| -S.TABLE_ROW <= from[r] && from[r] <= TAKEN,
        pages_by_from::<S, TAKEN, tokens, requests>(io.taken, from, io.table, io.lens, io.starts, io.first, io.low),
    ];
    requires![at counted: slots <= E.MAX_SLOTS];
    once![at counted:
        forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS,
        forall |t < ROWS| 0 <= io.counts_2[t] && io.counts_2[t] <= CHOSEN,
        counted_blocks::<BLOCK, CHOSEN, tokens, requests>(io.closed, io.counts_2, io.lens, io.starts),
    ];
    once![at begun:
        forall |r < PIECES * (REQS + 1)| -1 - PLACES <= from_2[r] && from_2[r] <= PLACES,
        entries_by_from::<PIECES, { div_ceil(ROWS, PIECES) }, CHOSEN, PLACES, PIECES, { REQS + 1 }, tokens, requests>(from_2, io.closed, io.starts),
    ];
    requires![at gathered:
        forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS,
        counted_blocks::<BLOCK, CHOSEN, tokens, requests>(io.closed, io.counts_2, io.lens, io.starts),
    ];
    requires![at unpacked: forall |k < TAKEN| 0 <= io.taken[k] && io.taken[k] < store];
    requires![at listed: pages_by_from::<S, TAKEN, tokens, requests>(io.taken, from, io.table, io.lens, io.starts, io.first, io.low)];
    ensures![at listed:
        unpacked_places::<{ PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE + PLACES }, APART, SPAN, COLUMNS, tokens>(list, counts),
        blocks_of_rows::<PIECES, { div_ceil(ROWS, PIECES) }, { div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS }, TOGETHER, APART, COLUMNS, tokens, requests>(list, io.starts),
        window_places::<S, TAKEN, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.taken, io.table, io.lens, io.starts, io.first, io.low),
        window_readers::<0, 1, { APART }, 1, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<1, { 1 + 1 }, { TOGETHER }, 1, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ BEFORE }, { APART }, 1, 0, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        chosen_readers::<0, 1, { APART }, 1, PIECES, { div_ceil(ROWS, PIECES) }, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, PIECES, { REQS + 1 }, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<1, { 1 + 1 }, { TOGETHER }, 1, PIECES, { div_ceil(ROWS, PIECES) }, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, PIECES, { REQS + 1 }, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, PIECES, { div_ceil(ROWS, PIECES) }, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, PIECES, { REQS + 1 }, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<{ BEFORE }, { APART }, 1, 0, PIECES, { div_ceil(ROWS, PIECES) }, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, PIECES, { REQS + 1 }, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
    ];
    requires![at [attended, attended_2, attended_3, attended_4]: unpacked_places::<{ PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE + PLACES }, APART, SPAN, COLUMNS, tokens>(list, counts)];
    requires![at attended:
        blocks_of_rows::<PIECES, { div_ceil(ROWS, PIECES) }, { div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS }, TOGETHER, APART, COLUMNS, tokens, requests>(list, io.starts),
        window_places::<S, TAKEN, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.taken, io.table, io.lens, io.starts, io.first, io.low),
        window_readers::<0, 1, { APART }, 1, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<1, { 1 + 1 }, { TOGETHER }, 1, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ BEFORE }, { APART }, 1, 0, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        chosen_readers::<0, 1, { APART }, 1, PIECES, { div_ceil(ROWS, PIECES) }, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, PIECES, { REQS + 1 }, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<1, { 1 + 1 }, { TOGETHER }, 1, PIECES, { div_ceil(ROWS, PIECES) }, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, PIECES, { REQS + 1 }, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, PIECES, { div_ceil(ROWS, PIECES) }, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, PIECES, { REQS + 1 }, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<{ BEFORE }, { APART }, 1, 0, PIECES, { div_ceil(ROWS, PIECES) }, { PIECES * (div_ceil(div_ceil(ROWS, PIECES), TOGETHER) + REQS) }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, PIECES, { REQS + 1 }, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
    ];
    attend_unpacked_and_chosen(
        [
            named, counted, begun, listed, gathered, gathered_2, gathered_3, gathered_4, seen_at,
        ],
        [named, counted, listed, seen_at],
        [named, seen_at],
        [gathered, gathered_2, gathered_3, gathered_4],
        unpacked,
        [attended, attended_2, attended_3, attended_4],
        io,
    );
}

/// [`prompt_chosen`] for a step whose tokens with `CHOSEN` entries each have room at once: one
/// launch of attention, which four pieces would do four times.
#[kernel_contract(
    { pages: V4_UNPACK_PAGES_I32, rows: V4_INDEX_ROWS_I32, begin: V4_UNPACKED_FROM_I32, gather: V4_UNPACK_CHOSEN_BF16, unpack: V4_UNPACK_ROWS_BF16, places: V4_FOUR_CHOSEN_I32, attend: FLASHMLA_V4_PROMPT_FOUR, S: V4_ROWS, E: V4_ENTRIES_4, BLOCK: 4, BLOCKS: 131_072, CHOSEN: 512, PLACES: 524_288, COLUMNS: 2304, HEADS: 16, TOGETHER: 4, APART: 8, SPAN: 268_435_456, BEFORE: 3, FILLED: 64, LEN: 512, WINDOW: 128, SMS: 132, SCALE: kept_scale(&V4_ROWS).to_bits(), SCALE_LOG2: kept_scale_log2(&V4_ROWS).to_bits(), TAKEN: 128, LINES: 16, GATHERED: 32, REQUEST_SLOTS: 64, on: UNSERVED },
)]
pub fn prompt_chosen_at_once<
    const S: PagedRows,
    const E: PagedRows,
    const BLOCK: usize,
    const BLOCKS: usize,
    const CHOSEN: usize,
    const PLACES: usize,
    const COLUMNS: usize,
    const HEADS: usize,
    const TOGETHER: usize,
    const APART: usize,
    const SPAN: usize,
    const BEFORE: usize,
    const FILLED: usize,
    const LEN: usize,
    const WINDOW: usize,
    const SMS: usize,
    const SCALE: u32,
    const SCALE_LOG2: u32,
    const TAKEN: usize,
    const LINES: usize,
    const GATHERED: usize,
    const REQUEST_SLOTS: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    store: Live<PAGES, 1>,
    entry_store: Live<ENTRY_PAGES, 1>,
    slots: Param,
>(
    io: attend_unpacked_and_chosen::Buffers<
        bf16,
        S,
        E,
        HEADS,
        { FILLED - HEADS },
        WINDOW,
        TAKEN,
        BLOCK,
        BLOCKS,
        CHOSEN,
        tokens,
        requests,
        store,
        entry_store,
        slots,
    >,
    from: Scratch![i32; REQS],
    many: Scratch![i32; 1],
    from_2: Scratch![i32; REQS + 1],
    list: Scratch![i32; div_ceil(ROWS, TOGETHER) + REQS, COLUMNS + 1],
    counts: Scratch![i32; div_ceil(ROWS, TOGETHER) + REQS],
    kept: Scratch![bf16; TAKEN * S.PAGE + PLACES, LEN],
    most: Unread![f32; div_ceil(ROWS, TOGETHER) + REQS, TOGETHER * HEADS],
    lse: Unread![f32; div_ceil(ROWS, TOGETHER) + REQS, TOGETHER * HEADS],
    seen: Unread![i32; 1],
) {
    built(pages {
        REQUESTS: REQUEST_SLOTS,
    });
    built(unpack {
        ROWS_A_BLOCK: LINES,
        CODES: S.STAYS,
        ROW: S.ROW,
        SCALES: S.SCALES,
    });
    built(gather {
        ROWS_A_BLOCK: GATHERED,
        CODES: E.STAYS,
        ROW: E.ROW,
        SCALES: E.SCALES,
    });
    built(attend {
        WIDTH: LEN,
        HEADS,
        ROWS_A_BLOCK: TOGETHER,
    });
    let named = launch(
        [1],
        pages {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            first: &io.first,
            low: &io.low,
            listed: &io.listed,
            pages: &mut io.taken,
            from: &mut from,
            count: &mut many,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: 1,
            each: S.PAGE,
            columns: WINDOW,
            most: TAKEN,
        },
    );
    let counted = launch(
        [ROWS],
        rows {
            starts: &io.starts,
            lens: &io.lens,
            table: NULL,
            closed: &mut io.closed,
            counts: &mut io.counts_2,
            pages: NULL,
            requests: REQS,
            table_row: E.TABLE_ROW,
            every: BLOCK,
            columns: CHOSEN,
            each: E.PAGE,
            parts: 1,
            part: 0,
            least: 0,
        },
    )
    .after(named);
    let begun = launch(
        [1],
        begin {
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            from: &mut from_2,
            requests: REQS,
            columns: CHOSEN,
            piece: ROWS,
            pieces: 1,
            places: PLACES,
        },
    )
    .after(counted);
    // The first launch of each layer is given `closed`: the plan verifier reads what the entries'
    // ports count by off that one.
    let gathered = launch(
        [div_ceil(PLACES, GATHERED)],
        gather {
            pool: io.pool_2 as u8,
            table: &io.table_2,
            starts: &io.starts,
            closed: &rows(io.closed, ROWS),
            choice: &io.choice,
            from: &from_2,
            out: &mut kept,
            requests: REQS,
            rows: PLACES,
            table_row: E.TABLE_ROW,
            each: E.PAGE,
            columns: CHOSEN,
            behind: TAKEN * S.PAGE,
            page_bytes: E.PAGE_BYTES,
            piece: 0,
            piece_rows: ROWS,
        },
    )
    .after(begun);
    let unpacked = launch(
        [div_ceil(TAKEN * S.PAGE, LINES)],
        unpack {
            pool: io.pool as u8,
            pages: &io.taken,
            count: &many,
            starts: NULL,
            closed: NULL,
            requests: REQS,
            out: &mut kept,
            rows: TAKEN * S.PAGE,
            each: S.PAGE,
            behind: 0,
            page_bytes: S.PAGE_BYTES,
        },
    )
    .after(gathered);
    let listed = launch(
        [div_ceil(ROWS, TOGETHER) + REQS],
        places {
            choice: &io.choice,
            starts: &io.starts,
            lens: &io.lens,
            closed: &rows(io.closed, ROWS),
            counts: &rows(io.counts_2, ROWS),
            from: &from,
            from_2: &from_2,
            list: &mut list,
            lengths: &mut counts,
            requests: REQS,
            window: WINDOW,
            page: S.PAGE,
            behind: TAKEN * S.PAGE,
            rows_2: PLACES,
            chosen: CHOSEN,
            piece_rows: ROWS,
            columns: COLUMNS,
        },
    )
    .after(unpacked);
    let attended = launch(
        [div_ceil(ROWS, TOGETHER) + REQS],
        attend {
            params: fields {
                s_q: div_ceil(ROWS, TOGETHER) + REQS,
                s_kv: TAKEN * S.PAGE + PLACES,
                h_q: TOGETHER * HEADS,
                h_kv: 1,
                d_qk: LEN,
                d_v: LEN,
                topk: COLUMNS,
                sm_scale: bits(SCALE),
                sm_scale_div_log2: bits(SCALE_LOG2),
                q: io.q,
                kv: &kept,
                indices: &list,
                attn_sink: io.sink,
                topk_length: &counts,
                stride_q_s_q: ROWS,
                stride_q_h_q: LEN,
                stride_kv_s_kv: LEN,
                stride_kv_h_kv: LEN,
                stride_indices_s_q: COLUMNS + 1,
                stride_indices_h_kv: COLUMNS + 1,
                out: io.out,
                max_logits: &mut most,
                lse: &mut lse,
                stride_out_s_q: FILLED * LEN,
                stride_out_h_q: LEN,
                mode: 0,
                num_sm: SMS,
            },
            tensor_map_q: tmap(io.q, [LEN, FILLED, 0]),
            tensor_map_o: tmap(io.out, [LEN, FILLED, 0]),
        },
    )
    .after(listed);
    // The plan verifier asks that a launch of each layer is given each table that a port names:
    // `gathered` has the second store's, this one the first's. It counts the window's pages again,
    // a word that nobody reads.
    let seen_at = launch(
        [1],
        pages {
            starts: &io.starts,
            lens: &io.lens,
            table: &io.table,
            first: &io.first,
            low: &io.low,
            listed: &io.listed,
            pages: NULL,
            from: NULL,
            count: &mut seen,
            requests: REQS,
            table_row: S.TABLE_ROW,
            every: 1,
            each: S.PAGE,
            columns: WINDOW,
            most: TAKEN,
        },
    )
    .after(listed);
    in_ranges![];
    // A step has a row: without one its lists are no buffers.
    checks![1 <= ROWS];
    // A place has 28 bits of its word.
    // Three pages a request are enough for a window of a page at the most.
    // Which rows of the window a list names is stated whole, and by which token each is read; of
    // the entries' places all but one thing (`chosen_readers`). The lists' launch is given `from`
    // and no table: whose pages it counts is what it asks. The attention asks for what the list's
    // launch leaves. The entries find their page by the second store's table, so its range holds
    // from the start. A number of the choice goes into the table's row only below this count. The
    // plan verifier reads what a layer's ports count by off its first launch, so the facts of
    // `counted` are asked here too, though a launch behind is given all three tables. What to add
    // to a page of the text to have its place: the pages of the requests before, less the first
    // that this one reads. Each layer's list goes by it. The bounds stand here by themselves, since
    // a launch asks for what one before it leaves by the same words alone.
    checks![
        LEN == S.STAYS + S.PAIRS + S.PAIRS,
        TOGETHER == BEFORE + 1,
        TAKEN * S.PAGE + PLACES <= SPAN,
        WINDOW + BEFORE + TOGETHER * CHOSEN <= COLUMNS,
        COLUMNS == WINDOW * div_ceil(COLUMNS, WINDOW),
        WINDOW <= S.PAGE
    ];
    requires![at [named, counted, begun, gathered, unpacked, listed, attended, seen_at]:
        REQS <= REQUEST_SLOTS,
        div_ceil(ROWS, S.PAGE) + REQS + REQS + REQS <= TAKEN,
        ROWS == TOGETHER * div_ceil(ROWS, TOGETHER),
        ROWS * CHOSEN <= PLACES,
    ];
    requires![at [named, counted]: REQS <= slots];
    requires![at named:
        slots <= S.MAX_SLOTS,
        forall |x < slots * E.TABLE_ROW| 0 <= io.table_2[x] && io.table_2[x] < entry_store,
    ];
    once![at named:
        forall |k < TAKEN| 0 <= io.taken[k] && io.taken[k] < store,
        0 <= many[0] && many[0] <= TAKEN,
        forall |r < REQS| -S.TABLE_ROW <= from[r] && from[r] <= TAKEN,
        pages_by_from::<S, TAKEN, tokens, requests>(io.taken, from, io.table, io.lens, io.starts, io.first, io.low),
    ];
    requires![at counted: slots <= E.MAX_SLOTS];
    once![at counted:
        forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS,
        forall |t < ROWS| 0 <= io.counts_2[t] && io.counts_2[t] <= CHOSEN,
        counted_blocks::<BLOCK, CHOSEN, tokens, requests>(io.closed, io.counts_2, io.lens, io.starts),
    ];
    once![at begun:
        forall |r < REQS + 1| -1 - PLACES <= from_2[r] && from_2[r] <= PLACES,
        entries_by_from::<1, ROWS, CHOSEN, PLACES, { REQS + 1 }, 1, tokens, requests>(from_2, io.closed, io.starts),
    ];
    requires![at gathered:
        forall |t < ROWS| 0 <= io.closed[t] && io.closed[t] <= BLOCKS,
        counted_blocks::<BLOCK, CHOSEN, tokens, requests>(io.closed, io.counts_2, io.lens, io.starts),
    ];
    requires![at unpacked: forall |k < TAKEN| 0 <= io.taken[k] && io.taken[k] < store];
    requires![at listed: pages_by_from::<S, TAKEN, tokens, requests>(io.taken, from, io.table, io.lens, io.starts, io.first, io.low)];
    ensures![at listed:
        blocks_of_rows::<1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, COLUMNS, tokens, requests>(list, io.starts),
        window_places::<S, TAKEN, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.taken, io.table, io.lens, io.starts, io.first, io.low),
        window_readers::<0, 1, { APART }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<1, { 1 + 1 }, { TOGETHER }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ BEFORE }, { APART }, 1, 0, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        chosen_readers::<0, 1, { APART }, 1, 1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, { REQS + 1 }, 1, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<1, { 1 + 1 }, { TOGETHER }, 1, 1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, { REQS + 1 }, 1, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, 1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, { REQS + 1 }, 1, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<{ BEFORE }, { APART }, 1, 0, 1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, { REQS + 1 }, 1, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
    ];
    requires![at attended:
        blocks_of_rows::<1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, COLUMNS, tokens, requests>(list, io.starts),
        window_places::<S, TAKEN, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.taken, io.table, io.lens, io.starts, io.first, io.low),
        window_readers::<0, 1, { APART }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<1, { 1 + 1 }, { TOGETHER }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        window_readers::<{ BEFORE }, { APART }, 1, 0, { div_ceil(ROWS, TOGETHER) + REQS }, TOGETHER, APART, SPAN, COLUMNS, tokens, requests>(list, counts, io.lens, io.starts, io.low),
        chosen_readers::<0, 1, { APART }, 1, 1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, { REQS + 1 }, 1, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<1, { 1 + 1 }, { TOGETHER }, 1, 1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, { REQS + 1 }, 1, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<{ 1 + 1 }, { TOGETHER }, { 1 + 1 }, 1, 1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, { REQS + 1 }, 1, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
        chosen_readers::<{ BEFORE }, { APART }, 1, 0, 1, ROWS, { div_ceil(ROWS, TOGETHER) + REQS }, { TAKEN * S.PAGE }, CHOSEN, PLACES, TOGETHER, APART, SPAN, COLUMNS, { REQS + 1 }, 1, tokens, requests>(list, counts, io.choice, io.closed, io.counts_2, from_2, io.lens, io.starts, io.low),
    ];
    attend_unpacked_and_chosen(
        [named, counted, begun, listed, gathered, seen_at],
        [named, counted, listed, seen_at],
        [named, seen_at],
        [gathered],
        unpacked,
        [attended],
        io,
    );
}
