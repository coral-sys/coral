//! **What a program of one operator takes that works on whole arrays**: one array for each operand,
//! in the order of the launch. A program over eight ranks takes eight of most
//! (`coral_kernel_tpu::binaries::ranks::slots`). No server has a program of these: the contracts of
//! this folder are launched with them, and those of the small models that `tests/tpu-sim` serves.
//!
//! `R` rows, `Q` requests, `P` picks. Shapes are row-major.
use coral_plan_schema::binary::formats::{bf16, f32, i32, i64, u32};
use coral_plan_schema::binary::{BinaryFormat, BinaryParam, BinaryParamKind::PtrTo};

/// The address of an array of `format`.
const fn p(name: &'static str, format: BinaryFormat) -> BinaryParam {
    BinaryParam {
        name,
        kind: PtrTo(format),
        field: None,
        range32: false,
        multiple_of: 1,
    }
}

/// `out[t] = table[tok[t]]`: `tok i32[R]`, `table bf16[VOCAB, WIDTH]`, `out bf16[R, WIDTH]`. A row
/// past the live ones may name no row of the table.
pub const EMBED: &[BinaryParam] = &[p("tok", i32), p("table", bf16), p("out", bf16)];

/// [`EMBED`] of a part of the table, `held bf16[HELD, WIDTH]`: zeros for a row that it has not.
pub const EMBED_ROWS: &[BinaryParam] = &[p("tok", i32), p("held", bf16), p("out", bf16)];

/// The token of each row: `tok[t] = last[src[t]]` where `has[t]` is 1, else `leaf[t]`; token 0 for
/// one that is no token. `leaf`, `has`, `src`, `tok i32[R]`, `last i64[KEPT]`.
pub const FEED: &[BinaryParam] = &[
    p("leaf", i32),
    p("last", i64),
    p("has", i32),
    p("src", i32),
    p("tok", i32),
];

/// `y = x * NUM / DEN`, each `bf16[R, WIDTH]`.
pub const SCALE: &[BinaryParam] = &[p("x", bf16), p("y", bf16)];

/// The angles of each row's position: `pos i64[R]`, `table bf16[TABLE_ROWS, 2 HALF]`, a row `HALF`
/// cosines and then `HALF` sines; `cos`, `sin bf16[R, 2 HALF]`, the half row twice, one behind the
/// other.
pub const ANGLES: &[BinaryParam] = &[
    p("pos", i64),
    p("table", bf16),
    p("cos", bf16),
    p("sin", bf16),
];

/// `y = x / sqrt(mean(x^2) + EPS_NUM / EPS_DEN) * w`: `x`, `y bf16[R, WIDTH]`, `w bf16[WIDTH]`.
pub const NORM: &[BinaryParam] = &[p("x", bf16), p("w", bf16), p("y", bf16)];

/// `y = a + b`, each `bf16[R, WIDTH]`.
pub const ADD: &[BinaryParam] = &[p("a", bf16), p("b", bf16), p("y", bf16)];

/// `y[t, o] = sum over i of w[o, i] * x[t, i]`: `x bf16[R, K]`, `w bf16[N, K]`, `y bf16[R, N]`. A
/// program `product_k..` has the weight cut over the chips by its outputs, and `product_in_k..` by
/// its inputs, with the chips' results summed: the contract is one, the text is not, so each has a
/// name. `product_k4096_n2048` is cut by its inputs too: no other program has its sizes.
pub const PRODUCT: &[BinaryParam] = &[p("x", bf16), p("w", bf16), p("y", bf16)];

/// The rotary turn, head by head: `y = x * cos + [-second half, first half] of x * sin`; `x`,
/// `y bf16[R, HEADS, HEAD]`, `cos`, `sin bf16[R, HEAD]`.
pub const TURN: &[BinaryParam] = &[p("x", bf16), p("cos", bf16), p("sin", bf16), p("y", bf16)];

/// `y = silu(gate) * up`, or `gelu(gate) * up` where the program's name says so, each
/// `bf16[R, WIDTH]`.
pub const GATE: &[BinaryParam] = &[p("gate", bf16), p("up", bf16), p("y", bf16)];

/// Row `t`'s key and value to position `slots[t]` of the pool, one below 0 to none; the pool comes
/// back in place. `k`, `v bf16[R, KV_HEADS, HEAD]`, `pool bf16[PAGES, PAGE, 2, KV_HEADS, HEAD]`,
/// the keys before the values, `slots i64[R]`: position `s` is row `s % PAGE` of page `s / PAGE`.
pub const KEEP: &[BinaryParam] = &[p("k", bf16), p("v", bf16), p("pool", bf16), p("slots", i64)];

/// Attention of each row over its request's kept positions up to its own; it stores nothing. `q`,
/// `out bf16[R, HEADS, HEAD]`, the pool as in [`KEEP`], `table i32[SLOTS, TABLE_ROW]` the pages of
/// each request, `lens i32[Q]` its positions with those of this step, `starts i32[Q + 1]`: its rows
/// are `starts[r] .. starts[r + 1]`, and row `t` of it is at position
/// `lens[r] - starts[r + 1] + t`. A score is divided by the root of `HEAD`; query head `h` reads
/// key head `h * KV_HEADS / HEADS`.
pub const ATTEND: &[BinaryParam] = &[
    p("q", bf16),
    p("pool", bf16),
    p("table", i32),
    p("lens", i32),
    p("starts", i32),
    p("out", bf16),
];

/// [`ATTEND`] over the last positions alone, where a request's old pages have left the table: in
/// the place of its length `listed i32[Q]`, the positions on the pages that it still lists.
pub const ATTEND_SLID: &[BinaryParam] = &[
    p("q", bf16),
    p("pool", bf16),
    p("table", i32),
    p("listed", i32),
    p("starts", i32),
    p("out", bf16),
];

/// [`ATTEND_SLID`] where the rows of a picture see all of it: `high i32[R]` is the end of what a
/// row reads, counted from its request's first position.
pub const ATTEND_GROUP: &[BinaryParam] = &[
    p("q", bf16),
    p("pool", bf16),
    p("table", i32),
    p("listed", i32),
    p("starts", i32),
    p("high", i32),
    p("out", bf16),
];

/// [`EMBED`] with the rows of kept pictures behind those of the table: `at i32[R]`,
/// `table bf16[VOCAB, WIDTH]`, `kept bf16[ROWS_OF_PICTURES, WIDTH]`, `out bf16[R, WIDTH]`.
pub const EMBED_PLACES: &[BinaryParam] = &[
    p("at", i32),
    p("table", bf16),
    p("kept", bf16),
    p("out", bf16),
];

/// The rows that give a token: `out[j] = x[pick_rows[j]]`, `pick_rows i32[P]`,
/// `x bf16[OF_ROWS, WIDTH]`, `out bf16[P, WIDTH]`.
pub const TAKE: &[BinaryParam] = &[p("pick_rows", i32), p("x", bf16), p("out", bf16)];

/// A token for each pick from its logits: `logits bf16[P, VOCAB]`, `words u32[P, 7]` its settings,
/// `pos i64[P]`, `out i64[P]`. The words and the choice: `coral/sample` of `std/ops/dense`; -1
/// where the settings leave no token, -2 where a logit is not finite. The token is chosen once:
/// chip 0's goes to all chips as an integer, by a `collective_broadcast` or an `all_reduce` that
/// adds it to zeros from the others.
pub const SAMPLE: &[BinaryParam] = &[
    p("logits", bf16),
    p("words", u32),
    p("pos", i64),
    p("out", i64),
];

/// The RMS norm of each head, by a weight that is the distance from 1:
/// `y = x / sqrt(mean(x^2) + EPS_NUM / EPS_DEN) * (1 + w)`. `x`, `y bf16[R, HEADS, HEAD]`,
/// `w bf16[HEAD]`, the same for every head; the mean is a head's.
pub const NORM_PLUS_ONE: &[BinaryParam] = &[p("x", bf16), p("w", bf16), p("y", bf16)];

/// [`NORM_PLUS_ONE`] of the queries in a row that has each query before its gate:
/// `x bf16[R, HEADS, 2, HEAD]`, of which it reads `x[t, h, 0]`; `w bf16[HEAD]`,
/// `y bf16[R, HEADS, HEAD]`.
pub const NORM_QUERIES: &[BinaryParam] = &[p("x", bf16), p("w", bf16), p("y", bf16)];

/// The rotary turn of the first `TURNED` numbers of each head; the others are copied, bit by bit.
/// `x`, `y bf16[R, HEADS, HEAD]`, `cos`, `sin bf16[R, TURNED]`; the turn is that of [`TURN`], its
/// halves those of the `TURNED` numbers.
pub const TURN_FIRST: &[BinaryParam] =
    &[p("x", bf16), p("cos", bf16), p("sin", bf16), p("y", bf16)];

/// The gates of that row, copied bit by bit: `x bf16[R, HEADS, 2, HEAD]`,
/// `gate[t, h] = x[t, h, 1]`, `gate bf16[R, HEADS, HEAD]`.
pub const CUT_GATES: &[BinaryParam] = &[p("x", bf16), p("gate", bf16)];

/// `y = x * sigmoid(gate)`, each `bf16[R, WIDTH]`.
pub const ATTENTION_GATE: &[BinaryParam] = &[p("x", bf16), p("gate", bf16), p("y", bf16)];

/// The RMS norm of each head by its weight as it is stored, then the gate: `y = x /
/// sqrt(mean(x^2) + EPS_NUM / EPS_DEN) * w * silu(gate)`. `x`, `gate`, `y bf16[R, HEADS, HEAD]`,
/// `w bf16[HEAD]`, the same for every head.
pub const HEAD_NORM: &[BinaryParam] = &[p("x", bf16), p("w", bf16), p("gate", bf16), p("y", bf16)];

/// Each row's `TOP_K` experts by their share of the softmax over all `EXPERTS`, largest first, and
/// those shares divided by their sum: `logits bf16[R, EXPERTS]`, `weights f32[R, TOP_K]`,
/// `ids i32[R, TOP_K]`. The softmax is computed in f32. The ids of a row are different and in range
/// in the rows past the live ones too. The ids on every chip are chip 0's, sent as integers, and
/// the shares are those of these ids.
pub const CHOOSE: &[BinaryParam] = &[p("logits", bf16), p("weights", f32), p("ids", i32)];

/// The experts of each row, the shared one and their sum: `x`, `out bf16[R, HIDDEN]`,
/// `ids i32[R, TOP_K]`, `weights f32[R, TOP_K]`.
///
/// **The weights lie in the order of the checkpoint**, the shared expert as number `EXPERTS` right
/// behind the routed ones: `gate_up bf16[EXPERTS + 1, 2 INNER, HIDDEN]`, an expert's `INNER` gate
/// rows before its `INNER` up rows, and `down bf16[EXPERTS + 1, HIDDEN, INNER]`.
/// `share bf16[HIDDEN]` is the weight of the shared expert's gate.
///
/// `e(k) = down[k] * (silu(gate[k] * x) * (up[k] * x))`; `out = sum over c of weights[c] *
/// e(ids[c]) + sigmoid(share * x) * e(EXPERTS)`.
pub const EXPERTS: &[BinaryParam] = &[
    p("x", bf16),
    p("ids", i32),
    p("weights", f32),
    p("gate_up", bf16),
    p("down", bf16),
    p("share", bf16),
    p("out", bf16),
];
