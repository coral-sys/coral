//! **The manifest lines of a BLASLt kernel id** (cuBLASLt or hipBLASLt), read by verified code.
//! Such a kernel id's `coral-code-object 1` manifest is a library-call manifest (`vendor-lib`), and
//! its BLASLt facts are `family` lines, exactly these eight, in this order, each one token per
//! field separated by single spaces:
//!
//! ```text
//! family lt-algo <128 lower-case hex digits: the 64 bytes of the serialized algorithm>
//! family lt-workspace-max <bytes>
//! family lt-op <compute> <scale> <trans_a> <trans_b> <beta: 0 or 1>
//! family lt-matrix a <dtype> <rows> <cols> <ld> <fixed|rows|cols>
//! family lt-matrix b ...
//! family lt-matrix c ...
//! family lt-matrix d ...
//! family lt-batch <count> <stride_a> <stride_b> <stride_c> <stride_d>
//! ```
//!
//! and its row bucket is the `rows <lo> <hi>` line. [`lt_family`] reads the eight lines (each the
//! span of the bytes after `family `), [`lt_rows`] the bucket. Each `ensures` that what it returns
//! is what the bytes spell (`lt_family_is`, `spec_lt_rows`), stated over the manifest's bytes and
//! the fields' positions in them, so the backend's load and the table of launch digests read the
//! same facts from the same bytes. Numbers are decimal digits only (no sign), within the field's
//! width; a `count` of 0 is refused.
#![allow(
    clippy::manual_range_contains,
    reason = "Verus has no specification for RangeInclusive::contains"
)]
#![allow(
    clippy::question_mark,
    reason = "the verified readers spell each refusal as a let-else, which Verus checks"
)]
use vstd::prelude::*;

use super::types::{LtAlgo, LtAxis, LtBatch, LtConfig, LtMatrix, LtOp, LtProblem, LtRows};
use coral_kernel_manifest::{eq_bytes, number};
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::{spec_number, tok_eq};

pub use enums::LtLineError;

/// The enums with fields, apart so the lint exception below covers only Verus's generated
/// accessors.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod enums {
    use vstd::prelude::*;

    verus! {

/// Why a BLASLt kernel id's lines are refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LtLineError {
    /// Not exactly eight `family` lines.
    Count,
    /// `family` line `line` (0-based) is not a span inside the bytes.
    Span {
        /// The line's index among the eight.
        line: usize,
    },
    /// `family` line `line` (0-based) is not its form.
    Family {
        /// The line's index among the eight.
        line: usize,
    },
    /// The `rows` line is missing or is not `rows <lo> <hi>` with `lo < hi`.
    Rows,
}

} // verus!
}

verus! {

/// ASCII space.
pub const SPACE: u8 = 32;

/// `fixed`.
pub const KW_FIXED: [u8; 5] = [102, 105, 120, 101, 100];

/// `rows`.
pub const KW_ROWS: [u8; 4] = [114, 111, 119, 115];

/// `cols`.
pub const KW_COLS: [u8; 4] = [99, 111, 108, 115];

/// `lt-op`.
pub const KEY_OP: [u8; 5] = [108, 116, 45, 111, 112];

/// `lt-matrix`.
pub const KEY_MATRIX: [u8; 9] = [108, 116, 45, 109, 97, 116, 114, 105, 120];

/// `lt-batch`.
pub const KEY_BATCH: [u8; 8] = [108, 116, 45, 98, 97, 116, 99, 104];

/// `lt-algo`.
pub const KEY_ALGO: [u8; 7] = [108, 116, 45, 97, 108, 103, 111];

/// `lt-workspace-max`.
pub const KEY_WORKSPACE: [u8; 16] = [
    108,
    116,
    45,
    119,
    111,
    114,
    107,
    115,
    112,
    97,
    99,
    101,
    45,
    109,
    97,
    120,
];

// ---------------------------------------------------------------------------------------------------------------
// What the bytes spell.
// ---------------------------------------------------------------------------------------------------------------
/// The fields from `i` on, the current one starting at `start`: one field per single space, an
/// empty field where two spaces meet or at either end.
spec fn fields_from(b: Seq<u8>, start: int, i: int, e: int) -> Seq<(int, int)>
    decreases e - i,
{
    if i >= e {
        seq![(start, e)]
    } else if b[i] == SPACE {
        seq![(start, i)] + fields_from(b, i + 1, i + 1, e)
    } else {
        fields_from(b, start, i + 1, e)
    }
}

/// **The fields of line `b[s..e]`**, split on single spaces, as `(start, end)` positions in `b`.
pub closed spec fn spec_fields(b: Seq<u8>, s: int, e: int) -> Seq<(int, int)> {
    fields_from(b, s, s, e)
}

/// The value of lower-case hex digit `c`, if it is one.
spec fn hex_val(c: u8) -> Option<nat> {
    if 48 <= c <= 57 {
        Some((c - 48) as nat)
    } else if 97 <= c <= 102 {
        Some((c - 87) as nat)
    } else {
        None
    }
}

/// Byte `j` of the hex field starting at `s` (digits `s + 2j` and `s + 2j + 1`, high first), if
/// both are hex digits.
spec fn hex_byte(b: Seq<u8>, s: int, j: int) -> Option<nat> {
    match (hex_val(b[s + 2 * j]), hex_val(b[s + 2 * j + 1])) {
        (Some(h), Some(l)) => Some(h * 16 + l),
        _ => None,
    }
}

/// `256^k`.
spec fn pow256(k: int) -> nat
    decreases k,
{
    if k <= 0 {
        1
    } else {
        256 * pow256(k - 1)
    }
}

/// The little-endian value of bytes `8w .. 8w + k` of the hex field starting at `s`, if they are
/// all hex digits.
spec fn hex_word(b: Seq<u8>, s: int, w: int, k: int) -> Option<nat>
    decreases k,
{
    if k <= 0 {
        Some(0)
    } else {
        match (hex_word(b, s, w, k - 1), hex_byte(b, s, 8 * w + k - 1)) {
            (Some(lo), Some(x)) => Some(lo + x * pow256(k - 1)),
            _ => None,
        }
    }
}

/// **Algorithm `a` is what the hex field `b[s..e]` spells**: exactly 128 lower-case hex digits, the
/// 64 bytes of the serialized algorithm in memory order; word `w` is bytes `8w .. 8w + 8`,
/// little-endian.
pub closed spec fn algo_spells(a: LtAlgo, b: Seq<u8>, s: int, e: int) -> bool {
    &&& e - s == 128
    &&& forall|w: int| 0 <= w < 8 ==> hex_word(b, s, w, 8) == Some(#[trigger] a.data@[w] as nat)
}

spec fn key_algo() -> Seq<u8> {
    seq![108u8, 116, 45, 97, 108, 103, 111]
}

spec fn key_workspace() -> Seq<u8> {
    seq![108u8, 116, 45, 119, 111, 114, 107, 115, 112, 97, 99, 101, 45, 109, 97, 120]
}

spec fn key_op() -> Seq<u8> {
    seq![108u8, 116, 45, 111, 112]
}

spec fn key_matrix() -> Seq<u8> {
    seq![108u8, 116, 45, 109, 97, 116, 114, 105, 120]
}

spec fn key_batch() -> Seq<u8> {
    seq![108u8, 116, 45, 98, 97, 116, 99, 104]
}

spec fn kw_fixed() -> Seq<u8> {
    seq![102u8, 105, 120, 101, 100]
}

spec fn kw_rows() -> Seq<u8> {
    seq![114u8, 111, 119, 115]
}

spec fn kw_cols() -> Seq<u8> {
    seq![99u8, 111, 108, 115]
}

/// The matrix axis the field `b[s..e]` names.
spec fn spec_axis(b: Seq<u8>, s: int, e: int) -> Option<LtAxis> {
    if tok_eq(b, s, e, kw_fixed()) {
        Some(LtAxis::Fixed)
    } else if tok_eq(b, s, e, kw_rows()) {
        Some(LtAxis::Rows)
    } else if tok_eq(b, s, e, kw_cols()) {
        Some(LtAxis::Cols)
    } else {
        None
    }
}

/// The number field `f` of `b`, at most `max`.
spec fn num(b: Seq<u8>, f: (int, int), max: u64) -> Option<u64> {
    spec_number(b, f.0, f.1, max)
}

/// `i32::MAX`, the widest non-negative BLASLt enum value.
spec fn i32_max() -> u64 {
    0x7fff_ffff
}

/// The `lt-op` line with fields `f`: its operation (beta 0 or 1).
spec fn spec_op(b: Seq<u8>, f: Seq<(int, int)>) -> Option<LtOp> {
    if f.len() != 6 || !tok_eq(b, f[0].0, f[0].1, key_op()) {
        None
    } else {
        match (
            num(b, f[1], i32_max()),
            num(b, f[2], i32_max()),
            num(b, f[3], i32_max()),
            num(b, f[4], i32_max()),
            num(b, f[5], 1),
        ) {
            (Some(c), Some(s), Some(ta), Some(tb), Some(beta)) => Some(
                LtOp {
                    compute: c as i32,
                    scale: s as i32,
                    trans_a: ta as i32,
                    trans_b: tb as i32,
                    beta: beta as u8,
                },
            ),
            _ => None,
        }
    }
}

/// The `lt-matrix <name> ...` line with fields `f`, for matrix `name` (one byte: `a`, `b`, `c` or
/// `d`).
spec fn spec_matrix(b: Seq<u8>, f: Seq<(int, int)>, name: u8) -> Option<LtMatrix> {
    if f.len() != 7 || !tok_eq(b, f[0].0, f[0].1, key_matrix()) || !tok_eq(
        b,
        f[1].0,
        f[1].1,
        seq![name],
    ) {
        None
    } else {
        match (
            num(b, f[2], i32_max()),
            num(b, f[3], u64::MAX),
            num(b, f[4], u64::MAX),
            num(b, f[5], u64::MAX),
            spec_axis(b, f[6].0, f[6].1),
        ) {
            (Some(t), Some(r), Some(c), Some(l), Some(x)) => Some(
                LtMatrix { dtype: t as i32, rows: r, cols: c, ld: l, m_axis: x },
            ),
            _ => None,
        }
    }
}

/// The `lt-batch` line with fields `f`: its batch (a count of at least 1).
spec fn spec_batch(b: Seq<u8>, f: Seq<(int, int)>) -> Option<LtBatch> {
    if f.len() != 6 || !tok_eq(b, f[0].0, f[0].1, key_batch()) {
        None
    } else {
        match (
            num(b, f[1], 0xffff_ffff),
            num(b, f[2], u64::MAX),
            num(b, f[3], u64::MAX),
            num(b, f[4], u64::MAX),
            num(b, f[5], u64::MAX),
        ) {
            (Some(n), Some(sa), Some(sb), Some(sc), Some(sd)) => if n == 0 {
                None
            } else {
                Some(
                    LtBatch {
                        count: n as u32,
                        stride_a: sa,
                        stride_b: sb,
                        stride_c: sc,
                        stride_d: sd,
                    },
                )
            },
            _ => None,
        }
    }
}

/// The fields of family line `k` of `lines`.
spec fn line_fields(b: Seq<u8>, lines: Seq<(usize, usize)>, k: int) -> Seq<(int, int)> {
    spec_fields(b, lines[k].0 as int, lines[k].1 as int)
}

/// **`problem` and `config` are the facts of a BLASLt kernel id's eight `family` lines**
/// (`lines[i]` the span of `b` after `family `): exactly the eight forms, in order.
pub closed spec fn lt_family_is(
    b: Seq<u8>,
    lines: Seq<(usize, usize)>,
    problem: LtProblem,
    config: LtConfig,
) -> bool {
    &&& lines.len() == 8
    &&& line_fields(b, lines, 0).len() == 2
    &&& tok_eq(b, line_fields(b, lines, 0)[0].0, line_fields(b, lines, 0)[0].1, key_algo())
    &&& algo_spells(config.algo, b, line_fields(b, lines, 0)[1].0, line_fields(b, lines, 0)[1].1)
    &&& line_fields(b, lines, 1).len() == 2
    &&& tok_eq(b, line_fields(b, lines, 1)[0].0, line_fields(b, lines, 1)[0].1, key_workspace())
    &&& num(b, line_fields(b, lines, 1)[1], u64::MAX) == Some(config.workspace_max)
    &&& spec_op(b, line_fields(b, lines, 2)) == Some(problem.op)
    &&& spec_matrix(b, line_fields(b, lines, 3), 97) == Some(problem.a)
    &&& spec_matrix(b, line_fields(b, lines, 4), 98) == Some(problem.b)
    &&& spec_matrix(b, line_fields(b, lines, 5), 99) == Some(problem.c)
    &&& spec_matrix(b, line_fields(b, lines, 6), 100) == Some(problem.d)
    &&& spec_batch(b, line_fields(b, lines, 7)) == Some(problem.batch)
}

/// **The row bucket of the `rows <lo> <hi>` line** `b[s..e]` (the bytes after `rows `): `lo < hi`.
pub closed spec fn spec_lt_rows(b: Seq<u8>, s: int, e: int) -> Option<LtRows> {
    let f = spec_fields(b, s, e);
    if f.len() != 2 {
        None
    } else {
        match (num(b, f[0], u64::MAX), num(b, f[1], u64::MAX)) {
            (Some(lo), Some(hi)) => if lo < hi {
                Some(LtRows { lo, hi })
            } else {
                None
            },
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Exec readers.
// ---------------------------------------------------------------------------------------------------------------
/// **The fields of line `b[s..e]`**, as spans of `b`: `spec_fields`, computed.
pub fn fields(b: &[u8], s: usize, e: usize) -> (r: Vec<(usize, usize)>)
    requires
        s <= e <= b@.len(),
    ensures
        r@.len() == spec_fields(b@, s as int, e as int).len(),
        forall|i: int|
            0 <= i < r@.len() ==> {
                let (fs, fe) = #[trigger] r@[i];
                &&& s <= fs <= fe <= e
                &&& spec_fields(b@, s as int, e as int)[i] == (fs as int, fe as int)
            },
{
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut start = s;
    let mut i = s;
    let ghost mut done: Seq<(int, int)> = Seq::empty();
    loop
        invariant
            s <= start <= i <= e <= b@.len(),
            out@.len() == done.len(),
            fields_from(b@, s as int, s as int, e as int) == done + fields_from(
                b@,
                start as int,
                i as int,
                e as int,
            ),
            forall|k: int|
                0 <= k < out@.len() ==> {
                    let (fs, fe) = #[trigger] out@[k];
                    &&& s <= fs <= fe <= start
                    &&& done[k] == (fs as int, fe as int)
                },
        decreases e - i,
    {
        if i == e {
            let ghost prev = out@;
            proof {
                assert(fields_from(b@, start as int, i as int, e as int) == seq![
                    (start as int, e as int),
                ]);
                let old_done = done;
                done = done.push((start as int, i as int));
                assert(old_done + seq![(start as int, e as int)] =~= done);
            }
            out.push((start, i));
            proof {
                assert(out@ == prev.push((start, i)));
                assert(spec_fields(b@, s as int, e as int) == done);
                assert forall|k: int| 0 <= k < out@.len() implies {
                    let (fs, fe) = #[trigger] out@[k];
                    &&& s <= fs <= fe <= e
                    &&& spec_fields(b@, s as int, e as int)[k] == (fs as int, fe as int)
                } by {
                    if k < prev.len() {
                        assert(out@[k] == prev[k]);
                    }
                }
            }
            return out;
        }
        if b[i] == SPACE {
            proof {
                let rest = fields_from(b@, i + 1, i + 1, e as int);
                assert(fields_from(b@, start as int, i as int, e as int) == seq![
                    (start as int, i as int),
                ] + rest);
                let old_done = done;
                done = done.push((start as int, i as int));
                assert(old_done + (seq![(start as int, i as int)] + rest) =~= done + rest);
            }
            let ghost prev = out@;
            out.push((start, i));
            proof {
                assert(out@ == prev.push((start, i)));
                assert forall|k: int| 0 <= k < out@.len() implies {
                    let (fs, fe) = #[trigger] out@[k];
                    &&& s <= fs <= fe <= i + 1
                    &&& done[k] == (fs as int, fe as int)
                } by {
                    if k < prev.len() {
                        assert(out@[k] == prev[k]);
                    }
                }
            }
            start = i + 1;
            i += 1;
        } else {
            proof {
                assert(fields_from(b@, start as int, i as int, e as int) == fields_from(
                    b@,
                    start as int,
                    i + 1,
                    e as int,
                ));
            }
            i += 1;
        }
    }
}

/// The value of hex digit `c`.
fn hex_digit(c: u8) -> (r: Option<u64>)
    ensures
        r matches Some(v) ==> hex_val(c) == Some(v as nat) && v < 16,
{
    if 48 <= c && c <= 57 {
        Some((c - 48) as u64)
    } else if 97 <= c && c <= 102 {
        Some((c - 87) as u64)
    } else {
        None
    }
}

/// `256^k` fits a `u64` below `k = 8`.
proof fn lemma_pow256(k: int)
    requires
        0 <= k <= 8,
    ensures
        pow256(k) == if k == 0 {
            1nat
        } else {
            256 * pow256(k - 1)
        },
        k < 8 ==> pow256(k) <= 0x0100_0000_0000_0000,
    decreases k,
{
    if k > 0 {
        lemma_pow256(k - 1);
    }
    if k < 8 {
        assert(pow256(0) == 1);
        assert(pow256(1) == 256);
        assert(pow256(2) == 65536);
        assert(pow256(3) == 16777216);
        assert(pow256(4) == 4294967296);
        assert(pow256(5) == 1099511627776);
        assert(pow256(6) == 281474976710656);
        assert(pow256(7) == 72057594037927936);
    }
}

/// One byte more: `v` below `256^k` and a byte at place `k` stay below `256^(k + 1)`, and the sum
/// fits a `u64`.
proof fn lemma_next_byte(v: nat, byte: nat, k: int)
    requires
        0 <= k < 8,
        v < pow256(k),
        byte < 256,
    ensures
        v + byte * pow256(k) < pow256(k + 1),
        byte * pow256(k) <= v + byte * pow256(k) <= u64::MAX,
        pow256(k + 1) == 256 * pow256(k),
        k < 7 ==> 256 * pow256(k) <= u64::MAX,
{
    lemma_pow256(k);
    lemma_pow256(k + 1);
    vstd::arithmetic::mul::lemma_mul_inequality(byte as int, 255, pow256(k) as int);
}

/// Byte `j` of the hex field starting at `s`, if both its digits are hex digits.
fn byte_at(b: &[u8], s: usize, j: usize) -> (r: Option<u64>)
    requires
        j < 64,
        s + 128 <= b@.len() && s + 128 <= usize::MAX,
    ensures
        r matches Some(x) ==> hex_byte(b@, s as int, j as int) == Some(x as nat) && x < 256,
{
    match (hex_digit(b[s + 2 * j]), hex_digit(b[s + 2 * j + 1])) {
        (Some(hi), Some(lo)) => Some(hi * 16 + lo),
        _ => None,
    }
}

/// Word `w` of the hex field starting at `s`: its bytes `8w .. 8w + 8`, little-endian.
fn word(b: &[u8], s: usize, w: usize) -> (r: Option<u64>)
    requires
        w < 8,
        s + 128 <= b@.len() && s + 128 <= usize::MAX,
    ensures
        r matches Some(v) ==> hex_word(b@, s as int, w as int, 8) == Some(v as nat),
{
    let mut v: u64 = 0;
    let mut p: u64 = 1;
    let mut k: usize = 0;
    while k < 8
        invariant
            s + 128 <= b@.len() && s + 128 <= usize::MAX,
            w < 8,
            k <= 8,
            hex_word(b@, s as int, w as int, k as int) == Some(v as nat),
            (v as nat) < pow256(k as int),
            k < 8 ==> p as nat == pow256(k as int),
        decreases 8 - k,
    {
        let byte = byte_at(b, s, 8 * w + k)?;
        proof {
            lemma_next_byte(v as nat, byte as nat, k as int);
        }
        v += byte * p;
        if k < 7 {
            p *= 256;
        }
        k += 1;
    }
    Some(v)
}

/// **The algorithm the hex field `b[s..e]` spells.**
pub fn algo(b: &[u8], s: usize, e: usize) -> (r: Option<LtAlgo>)
    requires
        s <= e <= b@.len(),
    ensures
        r matches Some(a) ==> algo_spells(a, b@, s as int, e as int),
{
    if e - s != 128 {
        return None;
    }
    let mut data = [0u64;8];
    let mut w: usize = 0;
    while w < 8
        invariant
            s + 128 <= b@.len() && s + 128 <= usize::MAX,
            w <= 8,
            forall|x: int|
                0 <= x < w ==> hex_word(b@, s as int, x, 8) == Some(#[trigger] data@[x] as nat),
        decreases 8 - w,
    {
        data[w] = word(b, s, w)?;
        w += 1;
    }
    Some(LtAlgo { data })
}

/// The matrix axis the field `b[s..e]` names.
fn axis(b: &[u8], s: usize, e: usize) -> (r: Option<LtAxis>)
    requires
        s <= e <= b@.len(),
    ensures
        r matches Some(x) ==> spec_axis(b@, s as int, e as int) == Some(x),
{
    proof {
        assert(KW_FIXED@ =~= kw_fixed());
        assert(KW_ROWS@ =~= kw_rows());
        assert(KW_COLS@ =~= kw_cols());
    }
    if eq_bytes(b, s, e, KW_FIXED.as_slice()) {
        Some(LtAxis::Fixed)
    } else if eq_bytes(b, s, e, KW_ROWS.as_slice()) {
        Some(LtAxis::Rows)
    } else if eq_bytes(b, s, e, KW_COLS.as_slice()) {
        Some(LtAxis::Cols)
    } else {
        None
    }
}

/// The fields of line `b[s..e]`, with the key check: `Some` with the field spans when it has `n`
/// fields and the first is `key`.
fn keyed(b: &[u8], s: usize, e: usize, key: &[u8], n: usize) -> (r: Option<Vec<(usize, usize)>>)
    requires
        s <= e <= b@.len(),
    ensures
        r matches Some(f) ==> {
            let sf = spec_fields(b@, s as int, e as int);
            &&& f@.len() == n && sf.len() == n && n > 0
            &&& tok_eq(b@, sf[0].0, sf[0].1, key@)
            &&& forall|i: int|
                0 <= i < n ==> {
                    let (fs, fe) = #[trigger] f@[i];
                    s <= fs <= fe <= e && sf[i] == (fs as int, fe as int)
                }
        },
{
    let f = fields(b, s, e);
    if f.len() != n || n == 0 {
        return None;
    }
    let (ks, ke) = f[0];
    if !eq_bytes(b, ks, ke, key) {
        return None;
    }
    Some(f)
}

/// The `lt-op` line `b[s..e]`.
fn op(b: &[u8], s: usize, e: usize) -> (r: Option<LtOp>)
    requires
        s <= e <= b@.len(),
    ensures
        r matches Some(o) ==> spec_op(b@, spec_fields(b@, s as int, e as int)) == Some(o),
{
    let Some(f) = keyed(b, s, e, KEY_OP.as_slice(), 6) else { return None };
    proof {
        assert(KEY_OP@ =~= key_op());
    }
    let m = 0x7fff_ffffu64;
    let beta_max = 1u64;
    let (Some(c), Some(sc), Some(ta), Some(tb), Some(beta)) = (
        number(b, f[1].0, f[1].1, m),
        number(b, f[2].0, f[2].1, m),
        number(b, f[3].0, f[3].1, m),
        number(b, f[4].0, f[4].1, m),
        number(b, f[5].0, f[5].1, beta_max),
    ) else {
        return None;
    };
    Some(
        LtOp {
            compute: c as i32,
            scale: sc as i32,
            trans_a: ta as i32,
            trans_b: tb as i32,
            beta: beta as u8,
        },
    )
}

/// The `lt-matrix <name>` line `b[s..e]`.
fn matrix(b: &[u8], s: usize, e: usize, name: u8) -> (r: Option<LtMatrix>)
    requires
        s <= e <= b@.len(),
    ensures
        r matches Some(x) ==> spec_matrix(b@, spec_fields(b@, s as int, e as int), name) == Some(x),
{
    let Some(f) = keyed(b, s, e, KEY_MATRIX.as_slice(), 7) else { return None };
    proof {
        assert(KEY_MATRIX@ =~= key_matrix());
    }
    let lit = [name];
    proof {
        assert(lit@ =~= seq![name]);
    }
    if !eq_bytes(b, f[1].0, f[1].1, lit.as_slice()) {
        return None;
    }
    let (Some(t), Some(rows), Some(cols), Some(ld), Some(x)) = (
        number(b, f[2].0, f[2].1, 0x7fff_ffff),
        number(b, f[3].0, f[3].1, u64::MAX),
        number(b, f[4].0, f[4].1, u64::MAX),
        number(b, f[5].0, f[5].1, u64::MAX),
        axis(b, f[6].0, f[6].1),
    ) else {
        return None;
    };
    Some(LtMatrix { dtype: t as i32, rows, cols, ld, m_axis: x })
}

/// The `lt-batch` line `b[s..e]`.
fn batch(b: &[u8], s: usize, e: usize) -> (r: Option<LtBatch>)
    requires
        s <= e <= b@.len(),
    ensures
        r matches Some(x) ==> spec_batch(b@, spec_fields(b@, s as int, e as int)) == Some(x),
{
    let Some(f) = keyed(b, s, e, KEY_BATCH.as_slice(), 6) else { return None };
    proof {
        assert(KEY_BATCH@ =~= key_batch());
    }
    let (Some(n), Some(sa), Some(sb), Some(sc), Some(sd)) = (
        number(b, f[1].0, f[1].1, 0xffff_ffff),
        number(b, f[2].0, f[2].1, u64::MAX),
        number(b, f[3].0, f[3].1, u64::MAX),
        number(b, f[4].0, f[4].1, u64::MAX),
        number(b, f[5].0, f[5].1, u64::MAX),
    ) else {
        return None;
    };
    if n == 0 {
        return None;
    }
    Some(LtBatch { count: n as u32, stride_a: sa, stride_b: sb, stride_c: sc, stride_d: sd })
}

/// **Read a BLASLt kernel id's eight `family` lines**: `lines[i]` is the span `[start, end)` of `b`
/// after `family `. The product and the configuration they spell, or which line is refused; a span
/// outside `b` is refused.
pub fn lt_family(b: &[u8], lines: &[(usize, usize)]) -> (r: Result<
    (LtProblem, LtConfig),
    LtLineError,
>)
    ensures
        r matches Ok((p, c)) ==> lt_family_is(b@, lines@, p, c),
{
    if lines.len() != 8 {
        return Err(LtLineError::Count);
    }
    let mut i: usize = 0;
    while i < lines.len()
        invariant
            i <= lines@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] lines@[j].0 <= lines@[j].1 <= b@.len(),
        decreases lines@.len() - i,
    {
        let end = b.len();
        if lines[i].0 > lines[i].1 || lines[i].1 > end {
            return Err(LtLineError::Span { line: i });
        }
        i += 1;
    }
    let Some(f0) = keyed(b, lines[0].0, lines[0].1, KEY_ALGO.as_slice(), 2) else {
        return Err(LtLineError::Family { line: 0 });
    };
    let Some(a) = algo(b, f0[1].0, f0[1].1) else { return Err(LtLineError::Family { line: 0 }) };
    let Some(f1) = keyed(b, lines[1].0, lines[1].1, KEY_WORKSPACE.as_slice(), 2) else {
        return Err(LtLineError::Family { line: 1 });
    };
    let Some(ws) = number(b, f1[1].0, f1[1].1, u64::MAX) else {
        return Err(LtLineError::Family { line: 1 })
    };
    let Some(o) = op(b, lines[2].0, lines[2].1) else { return Err(LtLineError::Family { line: 2 })
    };
    let Some(ma) = matrix(b, lines[3].0, lines[3].1, 97) else {
        return Err(LtLineError::Family { line: 3 })
    };
    let Some(mb) = matrix(b, lines[4].0, lines[4].1, 98) else {
        return Err(LtLineError::Family { line: 4 })
    };
    let Some(mc) = matrix(b, lines[5].0, lines[5].1, 99) else {
        return Err(LtLineError::Family { line: 5 })
    };
    let Some(md) = matrix(b, lines[6].0, lines[6].1, 100) else {
        return Err(LtLineError::Family { line: 6 })
    };
    let Some(bt) = batch(b, lines[7].0, lines[7].1) else {
        return Err(LtLineError::Family { line: 7 })
    };
    proof {
        assert(KEY_ALGO@ =~= key_algo());
        assert(KEY_WORKSPACE@ =~= key_workspace());
    }
    Ok(
        (
            LtProblem { op: o, a: ma, b: mb, c: mc, d: md, batch: bt },
            LtConfig { algo: a, workspace_max: ws },
        ),
    )
}

/// **Read the `rows <lo> <hi>` line** (`[s, e)`: the bytes after `rows `). `None` for a span
/// outside `b` too.
pub fn lt_rows(b: &[u8], s: usize, e: usize) -> (r: Option<LtRows>)
    ensures
        r matches Some(x) ==> spec_lt_rows(b@, s as int, e as int) == Some(x),
{
    if s > e || e > b.len() {
        return None;
    }
    let f = fields(b, s, e);
    if f.len() != 2 {
        return None;
    }
    let (Some(lo), Some(hi)) = (
        number(b, f[0].0, f[0].1, u64::MAX),
        number(b, f[1].0, f[1].1, u64::MAX),
    ) else {
        return None;
    };
    if lo >= hi {
        return None;
    }
    Some(LtRows { lo, hi })
}

/// What a BLASLt kernel id's eight `family` lines say, with the algorithm's words as a list.
pub struct LtFamilyView {
    /// The product.
    pub problem: LtProblem,
    /// The words of [`LtConfig::algo`].
    pub algo: Seq<u64>,
    /// [`LtConfig::workspace_max`].
    pub workspace_max: u64,
}

/// **What the eight `family` lines `lines` of `b` say**, if they are the eight forms, in order.
pub closed spec fn spec_lt_family(b: Seq<u8>, lines: Seq<(usize, usize)>) -> Option<LtFamilyView> {
    let (algo, workspace) = (line_fields(b, lines, 0), line_fields(b, lines, 1));
    let s = algo[1].0;
    if lines.len() != 8 || algo.len() != 2 || workspace.len() != 2 {
        None
    } else if !tok_eq(b, algo[0].0, algo[0].1, key_algo()) || algo[1].1 - s != 128 || !tok_eq(
        b,
        workspace[0].0,
        workspace[0].1,
        key_workspace(),
    ) || exists|w: int| 0 <= w < 8 && (#[trigger] hex_word(b, s, w, 8)) is None {
        None
    } else {
        match (
            num(b, workspace[1], u64::MAX),
            spec_op(b, line_fields(b, lines, 2)),
            spec_matrix(b, line_fields(b, lines, 3), 97),
            spec_matrix(b, line_fields(b, lines, 4), 98),
            spec_matrix(b, line_fields(b, lines, 5), 99),
            spec_matrix(b, line_fields(b, lines, 6), 100),
            spec_batch(b, line_fields(b, lines, 7)),
        ) {
            (Some(most), Some(op), Some(x), Some(y), Some(z), Some(o), Some(batch)) => Some(
                LtFamilyView {
                    problem: LtProblem { op, a: x, b: y, c: z, d: o, batch },
                    algo: Seq::new(8, |w: int| hex_word(b, s, w, 8)->0 as u64),
                    workspace_max: most,
                },
            ),
            _ => None,
        }
    }
}

/// What `lt_family` reads of eight lines is what they say.
pub proof fn lemma_lt_family_one(
    b: Seq<u8>,
    lines: Seq<(usize, usize)>,
    problem: LtProblem,
    config: LtConfig,
)
    requires
        lt_family_is(b, lines, problem, config),
    ensures
        spec_lt_family(b, lines) == Some(
            LtFamilyView { problem, algo: config.algo.data@, workspace_max: config.workspace_max },
        ),
{
    let s = line_fields(b, lines, 0)[1].0;
    assert forall|w: int| 0 <= w < 8 implies (#[trigger] hex_word(b, s, w, 8)) == Some(
        config.algo.data@[w] as nat,
    ) by {
        let x = config.algo.data@[w];
    }
    assert(Seq::new(8, |w: int| hex_word(b, s, w, 8)->0 as u64) =~= config.algo.data@);
}

} // verus!
