//! **What a step of Gemma 3 27B with pictures has besides the text's, for one of eight ranks,
//! written from the definitions of the operators** (`std/ops/dense`) and from the engine's tables
//! of a step: the second source for `coral_kernel_tpu::contracts::ranks::pictures`. The numbers of
//! the model stand here as numbers. No plan runs these texts.
use super::gemma_share_texts::{byte, entry, LONGEST};
use coral_kernel_contract_forms::{kernel_contract, part};
use coral_kernel_contract_parts::paged::{lengths, rows_by_request};
use coral_kernel_tpu::binaries::ranks::pictures_5376::BUILT_FOR_PICTURES;
use coral_kernel_tpu::pools::{WHOLE_TABLE_ROW, WINDOW_TABLE_ROW};
use coral_one_chip_kernels::{programs, takes};

programs!(
    WORDS,
    takes::EMBED,
    "embed_scaled_words",
    [],
    [32, 64, 128, 256, 512, 1024]
);
programs!(
    PLACES,
    takes::EMBED_PLACES,
    "embed_scaled_places",
    [],
    [512, 1024]
);
programs!(
    GROUP,
    takes::ATTEND_GROUP,
    "attend_group",
    [
        ("TABLE_ROW", WHOLE_TABLE_ROW),
        ("REQUESTS", 64),
        ("PAGES", BUILT_FOR_PICTURES[0])
    ],
    [512, 1024]
);
programs!(
    GROUP_SLID,
    takes::ATTEND_GROUP,
    "attend_group_slid",
    [
        ("TABLE_ROW", WINDOW_TABLE_ROW),
        ("REQUESTS", 64),
        ("PAGES", BUILT_FOR_PICTURES[1])
    ],
    [512, 1024]
);
programs!(KEPT, takes::PRODUCT, "picture_projection_kept", [], [1]);

/// `coral/lookup-or-auxiliary` of a step in which every word is one of the 262,208: the third
/// operand has no member in any row.
#[kernel_contract({ build: each WORDS, on: MESH })]
pub fn embed_words<tokens: Live<ROWS>, build: Each<ROWS>>(
    tok: In![i32; tokens],
    table: In![bf16; 262_208, 5376],
    out: Out![bf16; tokens, 5376],
) {
    let l = launch(
        [1],
        build {
            tok: &tok,
            table: &flat(table, ROWS),
            out: &mut out,
        },
    );
    items![tokens];
    requires![at l: forall |t < tokens| 0 <= tok[t] && tok[t] < 262_208];
    let [word, words] = ports![tok, flat(table, tokens)];
    let of_no_picture =
        port![table[2 * el][t < tokens, _ < 0, el < 1_376_256] members 0 key(auxiliary, 0)];
    out = op(
        "coral/lookup-or-auxiliary",
        [262_208, 5376, 147, 2, 256, code(bf16)],
        [word, words, of_no_picture],
    );
    in_ranges![];
}

/// The same of a step with a picture. The graph's word of row `k` of a picture is 262,208 + k; the
/// program's, `at`, counts on through all kept pictures, of which there is one: so the two are the
/// same here, and the only place is 0.
#[kernel_contract({ build: each PLACES, on: MESH })]
pub fn embed_places<tokens: Live<ROWS>, build: Each<ROWS>>(
    word: Facts![i32; tokens],
    table: In![bf16; 262_208, 5376],
    kept: In![bf16; 1, 1_376_256],
    at: In![i32; tokens],
    unit: Facts![i32; tokens],
    has: Facts![i32; tokens],
    out: Out![bf16; tokens, 5376],
) {
    let l = launch(
        [1],
        build {
            at: &at,
            table: &flat(table, ROWS),
            kept: &kept,
            out: &mut out,
        },
    );
    items![tokens];
    requires![at l: forall |t < ROWS| 0 <= has[t] && has[t] <= 1];
    requires![at l: forall |t < ROWS| 0 <= unit[t] && unit[t] < 1];
    requires![at l: forall |t < tokens| 0 <= word[t] && word[t] < 262_464];
    // A token of the vocabulary, or a row of the picture that the row says it uses.
    requires![at l: forall |t < tokens| has[t] <= 0 ==> word[t] < 262_208 && at[t] == word[t]];
    requires![at l: forall |t < tokens| 1 <= has[t] ==> 262_208 <= word[t] && at[t] == word[t] + 256 * unit[t]];
    let [own, words] = ports![word, flat(table, tokens)];
    let of_its_picture = port![
        kept[2 * (1_376_256 * unit[t] + el)][t < tokens, _ < 1, el < 1_376_256] when has[t] where 0 <= unit[t] && unit[t] < 1
        key(auxiliary, unit[t])
    ];
    out = op(
        "coral/lookup-or-auxiliary",
        [262_208, 5376, 147, 2, 256, code(bf16)],
        [own, words, of_its_picture],
    );
    in_ranges![];
}

/// `coral/attention-scaled` over the positions `low[t]` to `high[t] - 1` of the row's request,
/// which lie in a table that lists its pages from `first[r]` on.
#[part]
pub fn sees_its_group<
    const ENTRIES: usize,
    const WINDOW: usize,
    const SPAN: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
>(
    l: Launch,
    out: Out![bf16; tokens, 512],
    q: In![bf16; tokens, 512],
    kv: Pool![bf16; pages],
    table: Table![i32; REQS of held <= 64, ENTRIES],
    listed: In![i32; REQS],
    starts: In![i32; REQS + 1],
    lens: Facts![i32; REQS],
    first: Facts![i32; REQS],
    low: Facts![i32; tokens],
    high: In![i32; tokens],
    req: Facts![i32; tokens],
    pos: Facts![i32; tokens],
) {
    let own = |t, r| starts[r] <= t && t < starts[r + 1];
    let at = |t, r| lens[r] - starts[r + 1] + t;
    requires![at l:
        rows_by_request::<tokens, requests>(starts),
        lengths::<LONGEST, requests>(lens, starts),
    ];
    // The program counts from the first listed page, and the table has room for what it lists.
    requires![at l:
        forall |r < REQS| 0 <= listed[r] && listed[r] <= 128 * ENTRIES,
        forall |r < requests| 0 <= first[r] && first[r] <= (LONGEST - WINDOW) / 128 && listed[r] == lens[r] - 128 * first[r],
        forall |r < requests| lens[r] - 128 * first[r] <= 128 * ENTRIES,
    ];
    // Where a row begins to read: as many positions back as the window has, or at position 0.
    requires![at l:
        forall |t < tokens| 0 <= low[t] && low[t] <= LONGEST - WINDOW,
        forall |t < tokens, r < requests| starts[r] <= t && t < starts[r + 1] ==> 128 * first[r] <= low[t] && at(t, r) - low[t] < WINDOW,
        forall |t < tokens, r < requests| starts[r] <= t && t < starts[r + 1] && 1 <= low[t] ==> low[t] + WINDOW <= at(t, r) + 1,
    ];
    // Where it ends: behind its own position, and at the request's end at the latest.
    requires![at l:
        forall |t < tokens| 0 <= high[t] && high[t] <= LONGEST && high[t] - low[t] <= SPAN,
        forall |t < tokens| low[t] < high[t],
        forall |t < tokens, r < requests| starts[r] <= t && t < starts[r + 1] ==> at(t, r) < high[t] && high[t] <= lens[r],
    ];
    // A row that sees behind itself is one of a picture, whose 256 rows are all in the step. Said
    // of each row and the next, whatever their requests: the last row of a request sees none
    // behind.
    requires![at l:
        forall |t < tokens| high[t] - pos[t] <= 256,
        forall |t < tokens - 1| pos[t] + 2 <= high[t] ==> high[t + 1] == high[t],
        forall |t < 1| pos[t] + 2 <= high[t] ==> 256 <= high[t] - pos[t],
        forall |t < tokens - 1| high[t] <= pos[t] + 1 && pos[t + 1] + 2 <= high[t + 1] ==> 256 <= high[t + 1] - pos[t + 1],
    ];
    requires![at l:
        forall |t < tokens, r < requests| starts[r] <= t && t < starts[r + 1] ==> req[t] == r && pos[t] == at(t, r),
        forall |x < held * ENTRIES| 0 <= table[x] && table[x] < pages,
        REQS <= held,
        held <= 64,
    ];
    reads![at l:
        kv[byte(entry(table, ENTRIES, r, p), i, 0, el)][t < ROWS, j < 128 * ENTRIES, el < 256, r < REQS, (p, i) = split(j, 128)]
            where j < listed[r],
        kv[byte(entry(table, ENTRIES, r, p), i, 1, el)][t < ROWS, j < 128 * ENTRIES, el < 256, r < REQS, (p, i) = split(j, 128)]
            where j < listed[r],
    ];
    items![tokens];
    let query = port![q[2 * (512 * t + el)][t < tokens, _ < 1, el < 512] members 1 key(place, req[t], pos[t])];
    let keys = port![
        kv[byte(entry(table, ENTRIES, r, p), i, 0, el)][t < tokens, j < SPAN, el < 256, r < requests, p < ENTRIES, i < 128]
            pin r (own(t, r)) where j < high[t] - low[t]
                && 128 * (first[r] + p) + i <= low[t] + j && low[t] + j - 128 * (first[r] + p) - i <= 0
                && 128 * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    let values = port![
        kv[byte(entry(table, ENTRIES, r, p), i, 1, el)][t < tokens, j < SPAN, el < 256, r < requests, p < ENTRIES, i < 128]
            pin r (own(t, r)) where j < high[t] - low[t]
                && 128 * (first[r] + p) + i <= low[t] + j && low[t] + j - 128 * (first[r] + p) - i <= 0
                && 128 * p + i < listed[r]
            members high[t] - low[t] key(position, low[t] + j)
    ];
    out = op(
        "coral/attention-scaled",
        [1, 4, 2, 128, any, 0, 0, code(bf16), 168],
        [query, keys, values],
    );
}

/// Over the whole text of a request.
#[kernel_contract({ build: each GROUP, ENTRIES: WHOLE_TABLE_ROW, WINDOW: LONGEST, SPAN: LONGEST, on: MESH })]
pub fn attend_group<
    const ENTRIES: usize,
    const WINDOW: usize,
    const SPAN: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    io: sees_its_group::Buffers<ENTRIES, WINDOW, SPAN, tokens, requests, pages, held>,
) {
    masked![none];
    built(build {
        TABLE_ROW: ENTRIES,
        REQUESTS: REQS,
        PAGES,
    });
    let l = launch(
        [1],
        build {
            q: &io.q,
            pool: io.kv,
            table: &io.table,
            listed: &io.listed,
            starts: &io.starts,
            high: &io.high,
            out: &mut io.out,
        },
    );
    in_ranges![];
    sees_its_group(l, io);
}

/// Over the last 1,024 positions up to the row's own and the 255 rows of its picture behind it.
#[kernel_contract({ build: each GROUP_SLID, ENTRIES: WINDOW_TABLE_ROW, WINDOW: 1024, SPAN: 1279, on: MESH })]
pub fn attend_group_slid<
    const ENTRIES: usize,
    const WINDOW: usize,
    const SPAN: usize,
    tokens: Live<ROWS>,
    requests: Live<REQS>,
    pages: Live<PAGES, 1>,
    held: Param,
    build: Each<ROWS>,
>(
    io: sees_its_group::Buffers<ENTRIES, WINDOW, SPAN, tokens, requests, pages, held>,
) {
    masked![none];
    built(build {
        TABLE_ROW: ENTRIES,
        REQUESTS: REQS,
        PAGES,
    });
    let l = launch(
        [1],
        build {
            q: &io.q,
            pool: io.kv,
            table: &io.table,
            listed: &io.listed,
            starts: &io.starts,
            high: &io.high,
            out: &mut io.out,
        },
    );
    in_ranges![];
    sees_its_group(l, io);
}

/// The encoder's last product, whose 256 rows go to place `unit` of the store: there is one.
#[kernel_contract({ build: each KEPT, on: MESH })]
pub fn projection_kept<pictures: Live<ROWS>, unit: Param, build: Each<ROWS>>(
    x: In![bf16; pictures, 294_912],
    w: In![bf16; 6_193_152],
    y: Out![bf16; 1, 1_376_256],
) {
    let l = launch(
        [1],
        build {
            x: &x,
            w: &flat(w, ROWS),
            y: y,
        },
    );
    requires![ROWS == 1];
    requires![at l: 0 <= unit, unit < 1];
    in_ranges![];
    writes![at l: y[2 * (el + 1_376_256 * unit)][i < ROWS, _ < 1, el < 1_376_256]];
    items![pictures];
    let [rows, weight] = ports![x, flat(w, pictures)];
    let by_result: [_; 6_193_152] = op("coral/swap-axes", [1, 1152, 5376, 1], [weight]);
    output![y[2 * (el + 1_376_256 * unit)][i < pictures, _ < 1, el < 1_376_256]] = op(
        "coral/matmul",
        [256, 5376, 1152, code(bf16)],
        [rows, by_result],
    );
}
