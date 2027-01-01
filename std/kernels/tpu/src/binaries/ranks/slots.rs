//! **What the programs over all ranks take, slot by slot.** An operand that each rank has is eight
//! slots, the rank's number behind its name, and one that is asked of rank 0 alone is its slot; a
//! table that the host alone writes is one, for all ranks, without a number. A size is a rank's
//! own: `HEADS` are the heads of one rank. `R` rows, `Q` requests, `P` picks; shapes are row-major.
use coral_plan_schema::binary::formats::{bf16, f32, fp8_e4m3, i32, i64, u32, u8};
use coral_plan_schema::binary::{BinaryFormat, BinaryParam, BinaryParamKind::PtrTo};

pub(super) const fn p(name: &'static str, format: BinaryFormat) -> BinaryParam {
    BinaryParam {
        name,
        kind: PtrTo(format),
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

macro_rules! slots {
    (@ [$($done:tt)*]) => { &[$($done)*] };
    (@ [$($done:tt)*] each $n:literal $f:ident $(, $($rest:tt)*)?) => {
        slots!(@ [$($done)*
            p(concat!($n, 0), $f), p(concat!($n, 1), $f), p(concat!($n, 2), $f), p(concat!($n, 3), $f),
            p(concat!($n, 4), $f), p(concat!($n, 5), $f), p(concat!($n, 6), $f), p(concat!($n, 7), $f),
        ] $($($rest)*)?)
    };
    (@ [$($done:tt)*] first $n:literal $f:ident $(, $($rest:tt)*)?) => {
        slots!(@ [$($done)* p(concat!($n, 0), $f),] $($($rest)*)?)
    };
    (@ [$($done:tt)*] once $n:literal $f:ident $(, $($rest:tt)*)?) => {
        slots!(@ [$($done)* p($n, $f),] $($($rest)*)?)
    };
}

pub(super) use slots;

/// `out[t] = table[tok[t]]`, of which each rank has the table: `tok i32[R]`,
/// `table bf16[VOCAB, WIDTH]`, `out bf16[R, WIDTH]`. A row past the live ones may name no row of
/// the table.
pub const EMBED: &[BinaryParam] = slots!(@ [] once "tok" i32, each "table" bf16, each "out" bf16);

/// The first operator with pictures: `at i32[R]`, `table bf16[VOCAB, WIDTH]`,
/// `kept bf16[UNITS * AUXILIARY, WIDTH]` the rows of the kept pictures, `out bf16[R, WIDTH]`. Where
/// `at[t]` is below `VOCAB`, `out[t]` is that row of the table times `NUM / DEN`, else row
/// `at[t] - VOCAB` of `kept` as it is. At a program's border `kept` is whole numbers of 16
/// bits, the same bits, since a chip gives back in place such arrays alone.
pub const EMBED_AUXILIARY: &[BinaryParam] =
    slots!(@ [] once "at" i32, each "table" bf16, each "kept" bf16, each "out" bf16);

/// The token of each row: the host's, or that of an earlier step out of the kept picks, which chip
/// 0 has. Each other chip hands in an array of its own, of which nothing is used: `leaf`, `has`,
/// `src i32[R]`, `last i64[KEPT]`, `tok i32[R]`.
pub const FEED_ONCE: &[BinaryParam] =
    slots!(@ [] once "leaf" i32, each "last" i64, once "has" i32, once "src" i32, each "tok" i32);

/// The embedding whose table is cut by its rows: `tok i32[R]`, `held bf16[HELD, WIDTH]`,
/// `out bf16[R, WIDTH]`. The `held` of rank `q` are rows `q * HELD` to `(q + 1) * HELD` of the
/// `VOCAB`; a token whose row it has not gives it a row of zeros, and `out` is the ranks' rows
/// added, given to each. A row past the live ones may name no row of the table.
pub const EMBED_BY_ROWS: &[BinaryParam] =
    slots!(@ [] once "tok" i32, each "held" bf16, each "out" bf16);

/// [`EMBED_BY_ROWS`] of the token that each rank has: `tok i32[R]`, one array a chip.
pub const EMBED_FED_BY_ROWS: &[BinaryParam] =
    slots!(@ [] each "tok" i32, each "held" bf16, each "out" bf16);

/// `y = x * NUM / DEN`, each `bf16[R, WIDTH]`.
pub const SCALE: &[BinaryParam] = slots!(@ [] each "x" bf16, each "y" bf16);

/// [`EMBED`] of the token that each rank has.
pub const EMBED_FED: &[BinaryParam] =
    slots!(@ [] each "tok" i32, each "table" bf16, each "out" bf16);

/// The angles of each row's position, of which each rank has the table: `pos i64[R]`,
/// `table bf16[TABLE_ROWS, 2 HALF]`, a row `HALF` cosines and then `HALF` sines; `cos`,
/// `sin bf16[R, 2 HALF]`, the half row twice, one behind the other.
pub const ANGLES: &[BinaryParam] =
    slots!(@ [] once "pos" i64, each "table" bf16, each "cos" bf16, each "sin" bf16);

/// `y = x / sqrt(mean(x^2) + EPS_NUM / EPS_DEN) * w`: `x`, `y bf16[R, WIDTH]`, `w bf16[WIDTH]`; or
/// head by head, times `1 + w` where the program's name says so: `x`, `y bf16[R, HEADS, HEAD]`,
/// `w bf16[HEAD]`, the same for every head.
pub const NORM: &[BinaryParam] = slots!(@ [] each "x" bf16, each "w" bf16, each "y" bf16);

/// `y = a + b`, the sum with a layer's input, each `bf16[R, WIDTH]`.
pub const ADD: &[BinaryParam] = slots!(@ [] each "a" bf16, each "b" bf16, each "y" bf16);

/// `y[t, o] = sum over i of w[o, i] * x[t, i]`: `x bf16[R, K]`, `w bf16[N, K]`, `y bf16[R, N]`; the
/// ranks keep their parts, their sum, or all of them side by side.
pub const PRODUCT: &[BinaryParam] = slots!(@ [] each "x" bf16, each "w" bf16, each "y" bf16);

/// The kept row of a latent attention: `row bf16[R, STAYS + TURNED]`, `pos i64[R]`,
/// `turns f32[TABLE_ROWS, TURNED]`; it goes to row `slots[t]` of `coded u8[PAGES, PAGE, 512]`,
/// whose row has `STAYS` codes, a byte for the scale of each `SCALE` of them, and zeros, and of
/// `turned bf16[PAGES, PAGE, TURNED]`. Both come back in place.
pub const WINDOW_ROW: &[BinaryParam] = slots!(@ [] each "row" bf16, once "pos" i64, each "turns" f32, each "coded" u8, each "turned" bf16, once "slots" i64);

/// A chip's raw rows of a compressor: `values`, `gates f32[R, WIDTH]`, `places f32[BLOCK, WIDTH]`,
/// `pos i64[R]`; the row's values and then its gates, each with the number of its place in the
/// block added, go to row `slots[t]` of `raw f32[PAGES, PAGE, 2 WIDTH]`, which comes back in place.
pub const RAW_ROW: &[BinaryParam] = slots!(@ [] each "values" f32, each "gates" f32, each "places" f32, once "pos" i64, each "raw" f32, once "slots" i64);

/// [`RAW_ROW`] of two compressors, the second one's operands with `_2_`: a row has `WIDTH` values
/// and gates, then `INDEX` values and gates, and zeros up to `ROW`: `raw f32[PAGES, PAGE, ROW]`.
/// The first half of each, of values, gates and places, is for the earlier block.
pub const RAW_ROW_OF_TWO: &[BinaryParam] = slots!(@ [] each "values" f32, each "gates" f32, each "values_2_" f32, each "gates_2_" f32, each "places" f32, each "places_2_" f32, once "pos" i64, each "raw" f32, once "slots" i64);

/// A rank's queries over [`WINDOW_ROW`]'s arrays: `q`, `out bf16[R, HEADS, STAYS + TURNED]`,
/// `sink f32[HEADS]`. Row `t` reads the last `WINDOW` rows of its request, its own the last, on
/// the pages `table i32[REQUESTS, TABLE_ROW]` of its request, which hold its last `listed[r]`
/// positions.
pub const ATTEND_KEPT: &[BinaryParam] = slots!(@ [] each "q" bf16, each "sink" f32, each "coded" u8, each "turned" bf16, once "table" i32, once "starts" i32, once "listed" i32, each "out" bf16);

/// [`ATTEND_KEPT`] with the host's words on where each row is computed: `group_start i32[GROUPS]`,
/// `single i32[SINGLES]`, `seat i32[R]`.
pub const ATTEND_KEPT_GROUPS: &[BinaryParam] = slots!(@ [] each "q" bf16, each "sink" f32, each "coded" u8, each "turned" bf16, once "table" i32, once "starts" i32, once "listed" i32, once "group_start" i32, once "single" i32, once "seat" i32, each "out" bf16);

/// The entry of a closed block: each chip makes its eighth of the numbers of its own raw rows, and
/// each gets the eight parts side by side. The raw rows are those of [`RAW_ROW`]'s arrays on the
/// pages `table i32[REQUESTS, TABLE_ROW]` of each request, for each row of the step that
/// `which i32[ceil(R / BLOCK) + REQUESTS]` names, and stored as [`WINDOW_ROW`]'s row is, in arrays
/// of `ENTRY_PAGES` pages of `PAGE / BLOCK` entries, at place `(slots_2[t] + 1) / BLOCK - 1` for a
/// row whose `slots_2[t] + 1` is a multiple of `BLOCK`, and nowhere for any other.
pub const ENTRY_ROW: &[BinaryParam] = slots!(@ [] each "raw" f32, once "table" i32, once "starts" i32, once "listed" i32, once "which" i32, each "weight" bf16, once "pos" i64, each "turns" f32, each "coded" u8, each "turned" bf16, once "slots_2" i64);

/// [`ATTEND_KEPT`], and over the first `closed_128[t]` entries of its request, on the pages
/// `table_2 i32[REQUESTS, 40960 / PAGE]`, in arrays as [`ENTRY_ROW`] stores them.
pub const ATTEND_ENTRIES_SLOTS: &[BinaryParam] = slots!(@ [] each "q" bf16, each "sink" f32, each "coded" u8, each "turned" bf16, once "table" i32, once "starts" i32, once "listed" i32, each "entries" u8, each "entry_turned" bf16, once "table_2" i32, once "closed_128" i32, each "out" bf16);

/// [`ATTEND_ENTRIES_SLOTS`] with the host's words on where each row is computed.
pub const ATTEND_ENTRIES_GROUPS_SLOTS: &[BinaryParam] = slots!(@ [] each "q" bf16, each "sink" f32, each "coded" u8, each "turned" bf16, once "table" i32, once "starts" i32, once "listed" i32, each "entries" u8, each "entry_turned" bf16, once "table_2" i32, once "closed_128" i32, once "group_start" i32, once "single" i32, once "seat" i32, each "out" bf16);

/// [`ATTEND_ENTRIES_SLOTS`] with entries of blocks of 4, `closed_4[t]` of them, but only over those
/// that `taken u32[R, TRUTHS]` names: entry `j` by bit `j % 32` of number `j / 32`.
pub const ATTEND_TAKEN_SLOTS: &[BinaryParam] = slots!(@ [] each "q" bf16, each "sink" f32, each "coded" u8, each "turned" bf16, once "table" i32, once "starts" i32, once "listed" i32, each "entries" u8, each "entry_turned" bf16, once "table_2" i32, once "closed_4" i32, each "taken" u32, each "out" bf16);

/// [`ATTEND_TAKEN_SLOTS`] with the host's words on where each row is computed.
pub const ATTEND_TAKEN_GROUPS_SLOTS: &[BinaryParam] = slots!(@ [] each "q" bf16, each "sink" f32, each "coded" u8, each "turned" bf16, once "table" i32, once "starts" i32, once "listed" i32, each "entries" u8, each "entry_turned" bf16, once "table_2" i32, once "closed_4" i32, each "taken" u32, once "group_start" i32, once "single" i32, once "seat" i32, each "out" bf16);

/// [`ENTRY_ROW`] of the index: `index u8[ENTRY_PAGES, EACH, CODES]` and `index_scales
/// f32[ENTRY_PAGES, EACH]`, a scale for each entry.
pub const INDEX_ENTRY_ROW: &[BinaryParam] = slots!(@ [] each "raw" f32, once "table" i32, once "starts" i32, once "listed" i32, once "which" i32, each "weight" bf16, once "pos" i64, each "turns" f32, each "index" u8, each "index_scales" f32, once "slots_2" i64);

/// The search of [`INDEX_ENTRY_ROW`]'s index: `q bf16[R, HEADS, WIDTH]`, `weight bf16[R, HEADS]`.
/// Rank `k` scores the entries `j` with `j / RUN % 8 = k` of the first `closed_4[t]` of a row's
/// request, and all ranks store the one choice of `CHOSEN` as `told u32[R, 8 PLACES / 32]`, a bit
/// an entry.
pub const CHOICE_OF_ENTRIES: &[BinaryParam] = slots!(@ [] each "q" bf16, each "weight" bf16, once "pos" i64, each "turns" f32, each "index" u8, each "index_scales" f32, once "table" i32, once "starts" i32, once "closed_4" i32, each "told" u32);

/// `COPIES` equal copies of a row: `x bf16[R, WIDTH]`, `copies bf16[R, COPIES WIDTH]`, one copy
/// behind the other.
pub const COPIES: &[BinaryParam] = slots!(@ [] each "x" bf16, each "copies" bf16);

/// The copies mixed into one row and normed, by weights made from the copies: `copies` as in
/// [`COPIES`]; with `C` the copies and `M = 2 C + C^2`, `matrix f32[M, C WIDTH]`,
/// `scale f32[SCALES]`, `base f32[M]`; `w bf16[WIDTH]` the norm's weight. `y bf16[R, WIDTH]`, and
/// for the way out `post f32[R, C]` and `comb f32[R, C, C]`, whose `[i, j]` is how much of old copy
/// `i` goes into new copy `j`.
pub const MIX_IN: &[BinaryParam] = slots!(@ [] each "copies" bf16, each "matrix" f32, each "scale" f32, each "base" f32, each "w" bf16, each "post" f32, each "comb" f32, each "y" bf16);

/// [`MIX_OUT`] with `old_post` and `old_comb` as its weights, and [`MIX_IN`] of the new copies.
pub const MIX_OUT_IN: &[BinaryParam] = slots!(@ [] each "x" bf16, each "old" bf16, each "old_post" f32, each "old_comb" f32, each "matrix" f32, each "scale" f32, each "base" f32, each "w" bf16, each "new" bf16, each "post" f32, each "comb" f32, each "y" bf16);

/// A half's result `x bf16[R, WIDTH]` mixed into the copies: `new[j] = post[j] * x + sum over i of
/// comb[i, j] * old[i]`, the arrays as in [`MIX_IN`].
pub const MIX_OUT: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "old" bf16, each "post" f32, each "comb" f32, each "new" bf16);

/// The copies behind the last layer mixed into one row, `y bf16[R, WIDTH]`:
/// `matrix f32[C, C WIDTH]`, `scale f32[1]`, `base f32[C]`.
pub const MIX_LAST: &[BinaryParam] = slots!(@ [] each "copies" bf16, each "matrix" f32, each "scale" f32, each "base" f32, each "y" bf16);

/// `x`, `y bf16[R, K]`: `y` is `x` rounded to numbers of 8 bits times a power of two for each
/// `GROUP`, stored as what they are and not as codes.
pub const ROUNDED: &[BinaryParam] = slots!(@ [] each "x" bf16, each "y" bf16);

/// [`PRODUCT`] whose result has 32 bits: `y f32[R, N]`.
pub const RAW_PRODUCT: &[BinaryParam] = slots!(@ [] each "x" bf16, each "w" bf16, each "y" f32);

/// A rank's queries, `q`, `query bf16[R, HEADS, STAYS + 2 PAIRS]`: each over the root of the mean
/// of its squares, its last `2 PAIRS` numbers turned by row `pos[t]` of
/// `turns f32[TABLE_ROWS, 2 PAIRS]`, the cosines and then the sines; `pos i64[R]`.
pub const QUERIES: &[BinaryParam] =
    slots!(@ [] each "q" bf16, once "pos" i64, each "turns" f32, each "query" bf16);

/// The results of a rank's heads, `x`, `y bf16[R, HEADS, STAYS + 2 PAIRS]`, turned back as
/// [`QUERIES`] turns, and then rounded as [`ROUNDED`] over all heads of a row.
pub const TURNED_BACK: &[BinaryParam] =
    slots!(@ [] each "x" bf16, once "pos" i64, each "turns" f32, each "y" bf16);

/// Each row's `TOP_K` experts by their scores, `logits f32[R, EXPERTS]` and `bias f32[EXPERTS]`:
/// `weights f32[R, TOP_K]`, `ids i32[R, TOP_K]`. The ids on every chip are chip 0's, by its logits
/// and its bias, sent as integers; the weights are of these ids, by the chip's own logits.
pub const ROUTE_BIASED: &[BinaryParam] =
    slots!(@ [] each "logits" f32, each "bias" f32, each "weights" f32, each "ids" i32);

/// The same, but the experts are those of row `tok[t]` of `table i64[VOCAB, TOP_K]`: `tok i32[R]`,
/// the word that each rank has.
pub const ROUTE_NAMED: &[BinaryParam] = slots!(@ [] each "logits" f32, each "tok" i32, each "table" i64, each "weights" f32, each "ids" i32);

/// `y = silu(min(gate, LIMIT / OVER)) * up`, `up` cut at `LIMIT / OVER` on either side, each
/// `bf16[R, WIDTH]`.
pub const CUT_GATE: &[BinaryParam] = slots!(@ [] each "gate" bf16, each "up" bf16, each "y" bf16);

/// A rank's `COUNT` of `EXPERTS` experts and its part of the last product of the expert that every
/// row takes, summed over the ranks: `x`, `out bf16[R, HIDDEN]`, `ids i32[R, TOP_K]`,
/// `shares f32[R, TOP_K]`; `gate_up u8[COUNT, 2, INNER, HIDDEN / 2]` and
/// `down u8[COUNT, HIDDEN, INNER / 2]`, two FP4 codes a byte in the order of the checkpoint, one
/// expert behind the other and its gate before its up; their scales
/// `gate_up_scales u8[COUNT, 2, INNER, HIDDEN / CODES]` and
/// `down_scales u8[COUNT, HIDDEN, INNER / CODES]`, E8M0 bytes; `shared_row bf16[R, SHARED]`,
/// `shared_down f8E4M3[HIDDEN, SHARED]` and `shared_scale f32[HIDDEN / 128, SHARED / 128]` as the
/// weight of [`PRODUCT_IN_CODES`]. Chip `q` has the experts from `q COUNT` on.
pub const EXPERTS_FP4: &[BinaryParam] = slots!(@ [] each "x" bf16, each "ids" i32, each "shares" f32, each "gate_up" u8, each "gate_up_scales" u8, each "down" u8, each "down_scales" u8, each "shared_row" bf16, each "shared_down" fp8_e4m3, each "shared_scale" f32, each "out" bf16);

/// [`PRODUCT`] by a weight in codes: `w f8E4M3[N, K]`, and
/// `scale f32[N / 128, K / 128]`, one for each block of 128 by 128 codes. A number of the weight is
/// its code times its block's scale. Codes and scales are two arrays, and each rank has its own of
/// both. A grouped one has `GROUPS` parts of `K` and of `N` in a row, their weights one behind the
/// other.
pub const PRODUCT_IN_CODES: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" fp8_e4m3, each "scale" f32, each "y" bf16);

/// The rotary turn, head by head: `y = x * cos + [-second half, first half] of x * sin`; `x`,
/// `y bf16[R, HEADS, HEAD]`, `cos`, `sin bf16[R, HEAD]`. A program of the first `TURNED` numbers of
/// each head has `TURNED` in the place of `HEAD` for the angles and copies the others, bit by bit.
pub const TURN: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "cos" bf16, each "sin" bf16, each "y" bf16);

/// `y = silu(gate) * up`, each `bf16[R, WIDTH]`.
pub const GATE: &[BinaryParam] = slots!(@ [] each "gate" bf16, each "up" bf16, each "y" bf16);

/// `y = gelu(gate) * up`, each `bf16[R, WIDTH]`, GELU in its tanh form: `x / (1 + exp(-2 z))` with
/// `z = sqrt(2 / pi) (x + 0.044715 x^3)`.
pub const GELU_GATE: &[BinaryParam] = slots!(@ [] each "gate" bf16, each "up" bf16, each "y" bf16);

/// Row `t`'s key and value to position `slots[t]` of the pool, one below 0 to none; the pool comes
/// back in place. `k`, `v bf16[R, KV_HEADS, HEAD]`, `pool bf16[PAGES, PAGE, 2, KV_HEADS, HEAD]`,
/// the keys before the values, `slots i64[R]`: position `s` is row `s % PAGE` of page `s / PAGE`.
pub const KEEP: &[BinaryParam] =
    slots!(@ [] each "k" bf16, each "v" bf16, each "pool" bf16, once "slots" i64);

/// Attention of each row over its request's kept positions up to its own; it stores nothing. `q`,
/// `out bf16[R, HEADS, HEAD]`, the pool as in [`KEEP`], `table i32[SLOTS, TABLE_ROW]` the pages of
/// each request, `lens i32[Q]` its positions with those of this step, `starts i32[Q + 1]`: its rows
/// are `starts[r] .. starts[r + 1]`, and row `t` of it is at position
/// `lens[r] - starts[r + 1] + t`. A score is divided by the root of `HEAD`, or of `DIVISOR` where
/// the program has that number; query head `h` reads key head `h * KV_HEADS / HEADS`.
pub const ATTEND: &[BinaryParam] = slots!(@ [] each "q" bf16, each "pool" bf16, once "table" i32, once "lens" i32, once "starts" i32, each "out" bf16);

/// [`ATTEND`] over the last positions alone, in a pool whose old pages leave: entry `p` of request
/// `r`'s row of `table i32[SLOTS, TABLE_ROW]` is the `p`-th page that it still lists, and
/// `listed i32[Q]` says how many positions stand on those pages, this step's with them. Row `t` of
/// request `r` is at position `listed[r] - starts[r + 1] + t` of them, and reads the last `WINDOW`
/// up to its own, or as many as there are. A score is divided by the root of `DIVISOR`.
pub const ATTEND_SLID: &[BinaryParam] = slots!(@ [] each "q" bf16, each "pool" bf16, once "table" i32, once "listed" i32, once "starts" i32, each "out" bf16);

/// [`ATTEND_SLID`] where the rows of a picture see all of it: `high i32[R]` is the end of what row
/// `t` reads, counted from its request's first position, listed or not. Neighbours of one request
/// with the same `high` are one picture's rows, and a picture stands whole in the step; every other
/// row reads up to its own position.
pub const ATTEND_GROUP: &[BinaryParam] = slots!(@ [] each "q" bf16, each "pool" bf16, once "table" i32, once "listed" i32, once "starts" i32, once "high" i32, each "out" bf16);

/// A token for each row that gives one, from its logits, and the logits are a product:
/// `x bf16[P, K]`, `w bf16[N, K]` a rank's part of the head, whose `N` numbers a row stand side by
/// side in the ranks' order; `words u32[P, 7]` the settings, `pos i64[P]`, `out i64[P]`. The words
/// and the choice: `coral/sample` of `std/ops/dense`; -1 where the settings leave no token, -2
/// where a logit is not finite. The token is chosen once: chip 0's goes to all chips as an integer,
/// by a `collective_broadcast` or an `all_reduce` that adds it to zeros from the others.
pub const HEAD: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, once "words" u32, once "pos" i64, each "out" i64);

/// [`HEAD`] over the rows that a table names, which each rank keeps too: `k[j] = x[pick_rows[j]]`,
/// `pick_rows i32[P]`, `x bf16[OF_ROWS, K]`, `k bf16[P, K]`.
pub const PICKED_HEAD: &[BinaryParam] = slots!(@ [] once "pick_rows" i32, each "x" bf16, each "w" bf16, once "words" u32, once "pos" i64, each "k" bf16, each "out" i64);

/// [`HEAD`], whose tokens chip 0 has. Each other chip gives an array of which nothing is said.
pub const HEAD_ONCE: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, once "words" u32, once "pos" i64, each "out" i64);

/// [`PICKED_HEAD`], the same.
pub const PICKED_HEAD_ONCE: &[BinaryParam] = slots!(@ [] once "pick_rows" i32, each "x" bf16, each "w" bf16, once "words" u32, once "pos" i64, each "k" bf16, each "out" i64);

/// The router with the choice of the experts, which each rank gets: `x bf16[R, K]`, `w bf16[N, K]`
/// a rank's part of the router, whose parts side by side are a row of `EXPERTS` scores. Each row's
/// `TOP_K` experts by their share of the softmax over all `EXPERTS`, largest first, and those
/// shares divided by their sum, or as they are where the program's name says `undivided`:
/// `weights f32[R, TOP_K]`, `ids i32[R, TOP_K]`. The softmax is computed in f32, and where the name
/// says `f32` the scores are too: they are no numbers of 16 bits on the way. The ids of a row are
/// different and in range in the rows past the live ones too. The ids on every chip are chip 0's,
/// sent as integers, and the shares are those of these ids.
pub const ROUTE: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, each "weights" f32, each "ids" i32);

/// The experts of each row with the shared one, a rank's `INNER` inner numbers of each, and the sum
/// over the ranks, which each gets: `x`, `out bf16[R, HIDDEN]`, `ids i32[R, TOP_K]`,
/// `weights f32[R, TOP_K]`.
///
/// **The weights lie in the order of the checkpoint**, the shared expert as number `EXPERTS` right
/// behind the routed ones: `gate_up bf16[EXPERTS + 1, 2 INNER, HIDDEN]`, an expert's `INNER` gate
/// rows before its `INNER` up rows, and `down bf16[EXPERTS + 1, HIDDEN, INNER]`.
/// `share bf16[HIDDEN]` is the weight of the shared expert's gate.
///
/// `e(k) = down[k] * (silu(gate[k] * x) * (up[k] * x))`; a rank's part of the sum, `sum over c of
/// weights[c] * e(ids[c]) + sigmoid(share * x) * e(EXPERTS)`, is over its own inner numbers, and
/// `out` is the ranks' parts added. The weights and the number of the gate are rank 0's for all,
/// and a kernel that weighs before the sum over the ranks has to give them to all.
pub const EXPERTS: &[BinaryParam] = slots!(@ [] each "x" bf16, each "ids" i32, first "weights" f32, each "gate_up" bf16, each "down" bf16, each "share" bf16, each "out" bf16);

/// The RMS norm of each head by its weight as it is stored, then the gate: `y = x /
/// sqrt(mean(x^2) + EPS_NUM / EPS_DEN) * w * silu(gate)`. `x`, `gate`, `y bf16[R, HEADS, HEAD]`,
/// `w bf16[HEAD]`, the same for every head.
pub const HEAD_NORMS: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, each "gate" bf16, each "y" bf16);

/// The gates of a row of queries, of which each has its gate behind it, copied bit by bit:
/// `x bf16[R, HEADS, 2, HEAD]`, `gate[t, h] = x[t, h, 1]`, `gate bf16[R, HEADS, HEAD]`. The norm of
/// the queries reads `x[t, h, 0]` of the same row.
pub const CUT_GATES: &[BinaryParam] = slots!(@ [] each "x" bf16, each "gate" bf16);

/// [`KEEP`] of a row with two key heads, of which a rank stores one: number 0 of a row's keys and
/// of its values goes to the pools of ranks 0 to 3, number 1 to those of ranks 4 to 7.
pub const KEEP_OWN_HEAD: &[BinaryParam] =
    slots!(@ [] each "k" bf16, each "v" bf16, each "pool" bf16, once "slots" i64);

/// [`ATTEND`] of 16 query heads over two key heads, two of them a rank: rank `r` computes query
/// heads `2 r` and `2 r + 1` over the key head in its pool, and each rank gets the heads of all of
/// them, in order.
pub const ATTEND_OWN_HEADS: &[BinaryParam] = slots!(@ [] each "q" bf16, each "pool" bf16, once "table" i32, once "lens" i32, once "starts" i32, each "out" bf16);

/// `y = x * sigmoid(gate)`, each `bf16[R, WIDTH]`.
pub const ATTENTION_GATE: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "gate" bf16, each "y" bf16);

/// What comes before an attention over latents, with the store. `q bf16[R, HEADS, NOPE + ROPE]` a
/// rank's queries; `kv bf16[R, LATENT + ROPE]` a row's latent and then its key's part; `w
/// bf16[LATENT]` the weight of the latent's RMS norm; `freq f32[ROPE / 2]`; `pos i64[R]`; `slots
/// i64[R]`; `pool bf16[PAGES, PAGE, CELL]`; `out` as `q`.
///
/// The angles are `pos[t] * freq[i]`, their cosines and sines computed in f32. The numbers behind
/// the first `NOPE` of a head, and those of the key's part, are pairs of neighbours `(a, b)`, pair
/// `i` from number `2 i` on, which becomes `(a cos - b sin, b cos + a sin)`. The first `NOPE`
/// numbers of a head are copied, bit by bit.
///
/// The normed latent goes to the first `LATENT` numbers of row `slots[t] % PAGE` of page
/// `slots[t] / PAGE`, the turned key to the `ROPE` numbers behind them, and a row with a slot below
/// 0 to none. **The numbers from `LATENT + ROPE` on are left as they were**, as is every other row.
/// The pool comes back in place. A program may take it as `[PAGES, PAGE / 2, 2, CELL]`: the same
/// bytes in the same places.
pub const LATENT_IN: &[BinaryParam] = slots!(@ [] each "q" bf16, each "kv" bf16, each "w" bf16, each "freq" f32, once "pos" i64, each "pool" bf16, once "slots" i64, each "out" bf16);

/// Attention over latents; it stores nothing. `q bf16[R, HEADS, NOPE + ROPE]`, turned; `w
/// bf16[HEADS, NOPE + VALUE, LATENT]`, each head's key rows and then its value rows; the pool as in
/// [`LATENT_IN`], the tables as in [`ATTEND`]; `out bf16[R, HEADS, VALUE]`.
///
/// For head `h` and a kept position with latent `c` and key part `k`: `score = (q[h, ..NOPE] *
/// (w[h, ..NOPE] c) + q[h, NOPE..] * k) * gain^2 / sqrt(NOPE + ROPE)`, and `out[h]` is the sum of
/// `w[h, NOPE..] c` by the softmax of the scores over the row's positions. The gain is the
/// contract's. **What stands in the numbers from `LATENT + ROPE` on, and in the rows past a
/// request's length, may be any bits, a NaN among them, and must not matter.**
pub const ATTEND_LATENT: &[BinaryParam] = slots!(@ [] each "q" bf16, each "w" bf16, each "pool" bf16, once "table" i32, once "lens" i32, once "starts" i32, each "out" bf16);

/// The experts of each row and the shared block, which has no gate: `x`, `ids`, `weights` and `out`
/// as in [`EXPERTS`]. `gate_up bf16[EXPERTS, 2 INNER, HIDDEN]`, an expert's `INNER` gate rows
/// before its up rows, `down bf16[EXPERTS, HIDDEN, INNER]`; `shared_gate`,
/// `shared_up bf16[SHARED, HIDDEN]`, `shared_down bf16[HIDDEN, SHARED]`. A rank has `INNER` and
/// `SHARED` inner numbers. A rank's part is `sum over c of weights[c] * e(ids[c])`, with `e` as
/// there, and `shared_down * (silu(shared_gate * x) * (shared_up * x))`; `out` is the ranks' parts
/// added, once.
pub const EXPERTS_SHARED: &[BinaryParam] = slots!(@ [] each "x" bf16, each "ids" i32, each "weights" f32, each "gate_up" bf16, each "down" bf16, each "shared_gate" bf16, each "shared_up" bf16, each "shared_down" bf16, each "out" bf16);

/// The operators of the form in which a value that all chips need is one ([`super::super::dealt`]):
/// a name without a number is one array that lies whole on every chip. `tok i32[R]`,
/// `table bf16[VOCAB, WIDTH]`, `out bf16[R, WIDTH]`, as in [`EMBED`].
pub const ONE_EMBED: &[BinaryParam] =
    slots!(@ [] once "tok" i32, once "table" bf16, once "out" bf16);

/// `x`, `y bf16[R, WIDTH]`, `w bf16[WIDTH]`, as in [`NORM`].
pub const ONE_NORM: &[BinaryParam] = slots!(@ [] once "x" bf16, once "w" bf16, once "y" bf16);

/// `y = a + b`, each `bf16[R, WIDTH]`.
pub const ONE_ADD: &[BinaryParam] = slots!(@ [] once "a" bf16, once "b" bf16, once "y" bf16);

/// `x bf16[R, K]`, `w bf16[N, K]`, `y bf16[R, N]`, as in [`PRODUCT`].
pub const ONE_PRODUCT: &[BinaryParam] = slots!(@ [] once "x" bf16, once "w" bf16, once "y" bf16);

/// The angles of each row out of the table: `pos i64[R]`, `table f32[TABLE_ROWS, 2 HALF]`, whose
/// row `p` has the cosines of position `p` and then its sines; `cos`, `sin f32[R, HALF]`, each
/// angle once.
pub const ONE_ANGLES: &[BinaryParam] =
    slots!(@ [] once "pos" i64, once "table" f32, once "cos" f32, once "sin" f32);

/// As [`LATENT_IN`], once, for all query heads, with the cosines and sines of [`ONE_ANGLES`] in the
/// place of the frequencies and the position. The pool `bf16[PAGES, PAGE, CELL]` is eight arrays
/// end to end: `pool0` to `pool7` are its pages `k PAGES / 8 .. (k + 1) PAGES / 8`, on chip `k`
/// alone. A row is stored on the chip that has its page.
pub const DEALT_LATENT_IN: &[BinaryParam] = slots!(@ [] once "q" bf16, once "kv" bf16, once "w" bf16, once "cos" f32, once "sin" f32, each "pool" bf16, once "slots" i64, once "out" bf16);

/// As [`ATTEND_LATENT`], once, for all query heads, over the pool of [`DEALT_LATENT_IN`]. A page
/// number of the table counts through the whole pool.
pub const DEALT_ATTEND: &[BinaryParam] = slots!(@ [] once "q" bf16, once "w" bf16, each "pool" bf16, once "table" i32, once "lens" i32, once "starts" i32, once "out" bf16);

/// As [`EXPERTS_SHARED`], of one row `x` and to one row `out`; the choice and its shares are there
/// once. A chip's weights are its own.
pub const ONE_EXPERTS_SHARED: &[BinaryParam] = slots!(@ [] once "x" bf16, once "ids" i32, once "weights" f32, each "gate_up" bf16, each "down" bf16, each "shared_gate" bf16, each "shared_up" bf16, each "shared_down" bf16, once "out" bf16);

/// As [`PICKED_HEAD_ONCE`]: the rows come from [`LAST_NORM`], a chip's own on each.
pub const ONE_PICKED_HEAD: &[BinaryParam] = slots!(@ [] once "pick_rows" i32, each "x" bf16, each "w" bf16, once "words" u32, once "pos" i64, each "k" bf16, each "out" i64);

/// `yq[t] = x[t] * wq`: the one row `x bf16[R, K]`, a chip's rows of the weight `w bf16[N, K]` and
/// its part of the result `y bf16[R, N]`.
pub const ONE_TO_PRODUCTS: &[BinaryParam] =
    slots!(@ [] once "x" bf16, each "w" bf16, each "y" bf16);

/// `y[t] = sum over the chips q of xq[t] * wq`, the sum once.
pub const PRODUCTS_TO_ONE: &[BinaryParam] =
    slots!(@ [] each "x" bf16, each "w" bf16, once "y" bf16);

/// As [`ROUTE`], of one row `x`, with the shares once.
pub const ONE_ROUTE: &[BinaryParam] =
    slots!(@ [] once "x" bf16, each "w" bf16, once "weights" f32, each "ids" i32);

/// As [`HEAD_ONCE`], of one array `x bf16[P, K]`.
pub const ONE_HEAD: &[BinaryParam] =
    slots!(@ [] once "x" bf16, each "w" bf16, once "words" u32, once "pos" i64, each "out" i64);

/// `y = (a + b) / sqrt(mean((a + b)^2) + EPS_NUM / EPS_DEN) * w`: `a`, `b bf16[R, WIDTH]`,
/// `w bf16[WIDTH]`, and the same `y bf16[R, WIDTH]` on each chip, for the program behind this one.
pub const LAST_NORM: &[BinaryParam] =
    slots!(@ [] once "a" bf16, once "b" bf16, once "w" bf16, each "y" bf16);
