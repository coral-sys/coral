//! **Scalar and index leaf facts, and the rows of a flat tensor.**
//!
//! - Real scalar identities the sums and products need: commutativity, associativity and
//!   distributivity of real multiplication, and the sign of a product.
//! - Mixed-radix facts: a two-digit index stays in range (`lemma_digits`), the digits of an index
//!   (`lemma_index_digits`, and `lemma_row_digits` over the integers), and splitting and shifting
//!   an index (`lemma_split_digits`, `lemma_shift_digits`).
//! - Contiguous blocks: block `k` of size `s` is `k * s .. (k + 1) * s`, inside `n * s`
//!   (`lemma_block`); how many blocks `n` numbers make, the last one perhaps cut short
//!   (`blocks_of`), and that each number below `n` is in one (`lemma_block_below`); blocks do not
//!   overlap (`lemma_blocks_disjoint`), nor do spans of different rows (`lemma_row_gap`); an
//!   element lies in its row and a row in its table (`lemma_cell_in_rows`).
//! - Lists of pages: a page shift moves the base (`lemma_page_shift`); where a list has a position
//!   (`lemma_page_entry`, `lemma_page_entry_from`, `lemma_page_entry_moves`), also when its first
//!   pages have left it (`lemma_index_after_first`, `lemma_place_of_pages`, `lemma_pages_read`).
//!   These and the facts above are Euclidean identities, not memory facts: `core/spec` defines the
//!   byte offsets of views.
//! - Bounded integer products: `c * v` over `v` in `[lo, hi]` is least at one end
//!   (`lemma_scaled_least`), and the product of two 64-bit integers is at most `2^126` in size
//!   (`lemma_i64_product`); a multiple of `c` smaller than `c` in size is 0
//!   (`lemma_less_than_a_step`).
//! - Where `n + k v` turns from negative: at `-(n / k)`, the quotient rounded down
//!   (`lemma_line_sign`).
//! - `row(t, cols, r)`, the entries `r * cols .. (r + 1) * cols` of a flat tensor, and
//!   `rows_of(t, cols)`, all of its rows. Op crates read a matrix through these and never write the
//!   entry formula `r * cols + c` again.
//!
//! Most of the nonlinear arithmetic of `support/math` is in this file. Each lemma that uses it is a
//! leaf over scalars, so no sequence or quantifier is in the solver's context when it runs.
use vstd::prelude::*;

verus! {

// ------------------------------------------------------------------------------------------------
// integer products
/// A multiple of `c` that is smaller than `c` in size is 0 times `c`.
pub proof fn lemma_less_than_a_step(c: int, d: int)
    requires
        -(vstd::math::abs(c) as int) < c * d < vstd::math::abs(c),
    ensures
        d == 0,
{
    if d != 0 && (c >= 0 <==> d > 0) {
        let (e, f) = if c >= 0 {
            (c, d)
        } else {
            (-c, -d)
        };
        vstd::arithmetic::mul::lemma_mul_cancels_negatives(c, d);
        vstd::arithmetic::mul::lemma_mul_inequality(1, f, e);
        vstd::arithmetic::mul::lemma_mul_is_commutative(e, f);
    } else if d != 0 {
        let (e, f) = if c >= 0 {
            (c, -d)
        } else {
            (-c, d)
        };
        vstd::arithmetic::mul::lemma_mul_unary_negation(c, d);
        vstd::arithmetic::mul::lemma_mul_inequality(1, f, e);
        vstd::arithmetic::mul::lemma_mul_is_commutative(e, f);
    }
}

/// `c v` over `v` in `[lo, hi]` is at least its value at the end that makes it least: `c lo` when
/// `c >= 0`, `c hi` when `c < 0`.
pub proof fn lemma_scaled_least(c: int, v: int, lo: int, hi: int)
    requires
        lo <= v <= hi,
    ensures
        c >= 0 ==> c * v >= c * lo,
        c < 0 ==> c * v >= c * hi,
{
    if c >= 0 {
        assert(c * v >= c * lo) by (nonlinear_arith)
            requires
                c >= 0,
                v >= lo,
        ;
    } else {
        assert(c * v >= c * hi) by (nonlinear_arith)
            requires
                c < 0,
                v <= hi,
        ;
    }
}

/// For `k > 0`, `n + k v` is not negative exactly from `v = -(n / k)` on; the quotient rounds down.
pub proof fn lemma_line_sign(k: int, n: int, v: int)
    requires
        k > 0,
    ensures
        n + k * v >= 0 <==> v >= -(n / k),
{
    let (q, r) = (n / k, n % k);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, k);
    if v >= -q {
        assert(k * q + k * v >= 0) by (nonlinear_arith)
            requires
                k > 0,
                v >= -q,
        ;
    } else {
        assert(k * q + k * v <= -k) by (nonlinear_arith)
            requires
                k > 0,
                v <= -q - 1,
        ;
    }
}

/// The product of two 64-bit integers is at most `2^126` in magnitude, so the sum of two such
/// products fits in 128 bits.
pub proof fn lemma_i64_product(c: int, e: int)
    requires
        -0x8000_0000_0000_0000 <= c <= 0x7fff_ffff_ffff_ffff,
        -0x8000_0000_0000_0000 <= e <= 0x7fff_ffff_ffff_ffff,
    ensures
        -0x4000_0000_0000_0000_0000_0000_0000_0000 <= c * e
            <= 0x4000_0000_0000_0000_0000_0000_0000_0000,
{
    assert(c * e <= 0x4000_0000_0000_0000_0000_0000_0000_0000) by (nonlinear_arith)
        requires
            -0x8000_0000_0000_0000 <= c <= 0x7fff_ffff_ffff_ffff,
            -0x8000_0000_0000_0000 <= e <= 0x7fff_ffff_ffff_ffff,
    ;
    assert(c * e >= -0x4000_0000_0000_0000_0000_0000_0000_0000) by (nonlinear_arith)
        requires
            -0x8000_0000_0000_0000 <= c <= 0x7fff_ffff_ffff_ffff,
            -0x8000_0000_0000_0000 <= e <= 0x7fff_ffff_ffff_ffff,
    ;
}

/// The product of two 32-bit numbers fits in 64 bits.
pub proof fn lemma_u32_product(a: u32, b: u32)
    ensures
        0 <= a * b <= u64::MAX,
{
    vstd::arithmetic::mul::lemma_mul_nonnegative(a as int, b as int);
    vstd::arithmetic::mul::lemma_mul_upper_bound(
        a as int,
        u32::MAX as int,
        b as int,
        u32::MAX as int,
    );
}

// ------------------------------------------------------------------------------------------------
// real scalars
/// `a b = b a`.
pub proof fn lemma_real_mul_comm(a: real, b: real)
    ensures
        a * b == b * a,
{
    assert(a * b == b * a) by (nonlinear_arith);
}

/// The product of two whole numbers, as a real number, is that of the two as real numbers.
pub proof fn lemma_product_as_real(a: int, b: int)
    ensures
        (a * b) as real == a as real * b as real,
{
    let (x, y) = (a as real, b as real);
    assert((a * b) as real == x * y) by (nonlinear_arith)
        requires
            x == a as real,
            y == b as real,
    ;
}

/// Zero over anything but zero is zero.
pub proof fn lemma_zero_over(p: real)
    requires
        p != 0real,
    ensures
        0real / p == 0real,
{
    assert(0real / p == 0real) by (nonlinear_arith)
        requires
            p != 0real,
    ;
}

/// `(a b) c = a (b c)`.
pub proof fn lemma_real_mul_assoc(a: real, b: real, c: real)
    ensures
        (a * b) * c == a * (b * c),
{
    assert((a * b) * c == a * (b * c)) by (nonlinear_arith);
}

/// `c (a + b) = c a + c b`.
pub proof fn lemma_real_distrib(c: real, a: real, b: real)
    ensures
        c * (a + b) == c * a + c * b,
{
    assert(c * (a + b) == c * a + c * b) by (nonlinear_arith);
}

/// `a (b c) = b (a c)`.
pub proof fn lemma_real_mul_left_comm(a: real, b: real, c: real)
    ensures
        a * (b * c) == b * (a * c),
{
    assert(a * (b * c) == b * (a * c)) by (nonlinear_arith);
}

/// `a (b c) = c (a b)`.
pub proof fn lemma_real_mul_rotate(a: real, b: real, c: real)
    ensures
        a * (b * c) == c * (a * b),
{
    assert(a * (b * c) == c * (a * b)) by (nonlinear_arith);
}

/// A product of non-negative reals is not negative.
pub proof fn lemma_real_mul_nonneg(a: real, b: real)
    requires
        a >= 0real,
        b >= 0real,
    ensures
        a * b >= 0real,
{
    assert(a * b >= 0real) by (nonlinear_arith)
        requires
            a >= 0real,
            b >= 0real,
    ;
}

/// A product of positive reals is positive.
pub proof fn lemma_real_mul_pos(a: real, b: real)
    requires
        a > 0real,
        b > 0real,
    ensures
        a * b > 0real,
{
    assert(a * b > 0real) by (nonlinear_arith)
        requires
            a > 0real,
            b > 0real,
    ;
}

/// The product of two reals is within the product of their bounds.
pub proof fn lemma_real_mul_within(a: real, b: real, c: real, d: real)
    requires
        -c <= a <= c,
        -d <= b <= d,
    ensures
        -(c * d) <= a * b <= c * d,
{
    assert(-(c * d) <= a * b <= c * d) by (nonlinear_arith)
        requires
            -c <= a <= c,
            -d <= b <= d,
    ;
}

/// A factor of at most 1 makes no non-negative real larger.
pub proof fn lemma_real_mul_shrinks(k: real, a: real)
    requires
        k <= 1real,
        a >= 0real,
    ensures
        k * a <= a,
{
    assert(k * a <= a) by (nonlinear_arith)
        requires
            k <= 1real,
            a >= 0real,
    ;
}

/// **Fractions compared by cross multiplication**: `a / b <= c / d` from `a * d <= c * b`, for
/// positive denominators.
pub proof fn lemma_frac_le(a: int, b: int, c: int, d: int)
    requires
        b > 0,
        d > 0,
        a * d <= c * b,
    ensures
        a as real / b as real <= c as real / d as real,
{
    let (ar, br, cr, dr) = (a as real, b as real, c as real, d as real);
    assert(ar * dr == (a * d) as real) by (nonlinear_arith)
        requires
            ar == a as real,
            dr == d as real,
    ;
    assert(cr * br == (c * b) as real) by (nonlinear_arith)
        requires
            cr == c as real,
            br == b as real,
    ;
    assert(ar / br <= cr / dr) by (nonlinear_arith)
        requires
            br > 0real,
            dr > 0real,
            ar * dr <= cr * br,
    ;
}

/// **Two scaled fractions, compared by cross multiplication**: `a / b * (k p) <= c / d * (k q)`
/// when `a p d <= c q b`, for positive `b`, `d` and `k >= 0` (`k p` and `k q` are the scales, `k`
/// their common factor).
pub proof fn lemma_scaled_frac_le(a: int, b: int, c: int, d: int, k: int, p: int, q: int)
    requires
        b > 0,
        d > 0,
        k >= 0,
        (a * p) * d <= (c * q) * b,
    ensures
        a as real / b as real * (k * p) as real <= c as real / d as real * (k * q) as real,
{
    lemma_frac_le(a * p, b, c * q, d);
    let (x, y) = ((a * p) as real / b as real, (c * q) as real / d as real);
    lemma_scale(a, b, k, p);
    lemma_scale(c, d, k, q);
    assert(k as real * x <= k as real * y) by (nonlinear_arith)
        requires
            k as real >= 0real,
            x <= y,
    ;
}

/// `a / b * (k p) == k ((a p) / b)` over the reals.
proof fn lemma_scale(a: int, b: int, k: int, p: int)
    requires
        b > 0,
    ensures
        a as real / b as real * (k * p) as real == k as real * ((a * p) as real / b as real),
{
    let (ar, br, kr, pr) = (a as real, b as real, k as real, p as real);
    assert((k * p) as real == kr * pr) by (nonlinear_arith)
        requires
            kr == k as real,
            pr == p as real,
    ;
    assert((a * p) as real == ar * pr) by (nonlinear_arith)
        requires
            ar == a as real,
            pr == p as real,
    ;
    assert(ar / br * (kr * pr) == kr * ((ar * pr) / br)) by (nonlinear_arith)
        requires
            br > 0real,
    ;
}

// ------------------------------------------------------------------------------------------------
// nat index facts
/// **A two-digit index stays below its range**: `a < n` and `b < m` give `a * m + b < n * m`.
pub proof fn lemma_digits(a: nat, n: nat, b: nat, m: nat)
    requires
        a < n,
        b < m,
    ensures
        a * m + b < n * m,
{
    assert(a * m + b < n * m) by (nonlinear_arith)
        requires
            a < n,
            b < m,
    ;
}

/// **An entry of a row-major table lies in its first rows**: with `w` entries a row, entry
/// `w * r + c` of row `r < n`, column `c < w`, lies in `[0, w * n)`.
pub proof fn lemma_table_entry(w: int, r: int, c: int, n: int)
    requires
        0 <= r < n,
        0 <= c < w,
    ensures
        0 <= w * r + c < w * n,
{
    lemma_digits(r as nat, n as nat, c as nat, w as nat);
    vstd::arithmetic::mul::lemma_mul_nonnegative(r, w);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, r);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w, n);
}

/// **Splitting a two-digit index**: `a * m + b` with `b < m` has quotient `a` and remainder `b` by
/// `m`.
pub proof fn lemma_split_digits(a: nat, b: nat, m: nat)
    requires
        b < m,
    ensures
        (a * m + b) / m == a,
        (a * m + b) % m == b,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        (a * m + b) as int,
        m as int,
        a as int,
        b as int,
    );
}

/// **The digits of an index below `n * m`**: `m` is positive, `i / m < n`, `i % m < m`, and the two
/// give `i` back.
pub proof fn lemma_index_digits(i: nat, n: nat, m: nat)
    requires
        i < n * m,
    ensures
        m > 0,
        0 <= i / m < n,
        0 <= i % m < m,
        i == (i / m) * m + i % m,
{
    assert(m > 0) by (nonlinear_arith)
        requires
            i < n * m,
    ;
    let (x, d) = (i as int, m as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, d);
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(x, d);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x, d);
    let (q, r) = (x / d, x % d);
    assert(q < n) by (nonlinear_arith)
        requires
            x == d * q + r,
            0 <= r,
            x < n * d,
            d > 0,
    ;
    assert(x == q * d + r) by (nonlinear_arith)
        requires
            x == d * q + r,
    ;
}

/// **The digits of a byte's index in `n` rows of `k` bytes**, over the integers: `i / k` is its row
/// and `i % k` its place there.
pub proof fn lemma_row_digits(i: int, n: int, k: int)
    requires
        0 <= i < k * n && k > 0,
    ensures
        0 <= i / k < n && 0 <= i % k < k && i == k * (i / k) + i % k,
{
    vstd::arithmetic::mul::lemma_mul_is_commutative(k, n);
    if n < 0 {
        vstd::arithmetic::mul::lemma_mul_inequality(n, 0, k);
        vstd::arithmetic::mul::lemma_mul_basics(k);
    }
    lemma_index_digits(i as nat, n as nat, k as nat);
    vstd::arithmetic::mul::lemma_mul_is_commutative(k, i / k);
}

/// Entry `k` of an array that is stored after `g` whole groups, each of `r` rows of `c` entries:
/// counted from the first group, its place in its row is the same and its group is `g` later.
/// `across` is how many numbers belong to a group, so the group's first number is `g * across`
/// later.
pub proof fn lemma_stacked_rows(g: int, k: int, r: int, c: int, across: int)
    requires
        0 <= g && 0 <= k && r > 0 && c > 0,
    ensures
        ({
            let e = g * r * c + k;
            &&& e % c == k % c
            &&& e / c / r * across == g * across + k / c / r * across
        }),
{
    let rows = g * r;
    let e = rows * c + k;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(k, c);
    vstd::arithmetic::div_mod::lemma_mod_bound(k, c);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c, k / c);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(c, rows, k / c);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c, rows);
    vstd::arithmetic::mul::lemma_mul_is_commutative(c, rows + k / c);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(e, c, rows + k / c, k % c);
    let i = k / c;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(i, r);
    vstd::arithmetic::div_mod::lemma_mod_bound(i, r);
    vstd::arithmetic::mul::lemma_mul_is_commutative(r, i / r);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(r, g, i / r);
    vstd::arithmetic::mul::lemma_mul_is_commutative(r, g);
    vstd::arithmetic::mul::lemma_mul_is_commutative(r, g + i / r);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(rows + i, r, g + i / r, i % r);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(across, g, i / r);
}

/// **Shifting an index by whole blocks**: `(a * e + k) / e == a + k / e` and
/// `(a * e + k) % e == k % e` for `e > 0`.
pub proof fn lemma_shift_digits(a: nat, k: nat, e: nat)
    requires
        e > 0,
    ensures
        (a * e + k) / e == a + k / e,
        (a * e + k) % e == k % e,
{
    let (q, r) = (k as int / e as int, k as int % e as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(k as int, e as int);
    vstd::arithmetic::div_mod::lemma_mod_pos_bound(k as int, e as int);
    assert(a * e + k == (a + q) * e + r) by (nonlinear_arith)
        requires
            k == e * q + r,
    ;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        (a * e + k) as int,
        e as int,
        a + q,
        r,
    );
}

/// **Contiguous blocks**: for `k < n`, block `k` of size `s` starts at `k * s`, ends at
/// `(k + 1) * s == k * s + s`, and lies inside `n * s`.
pub proof fn lemma_block(k: nat, n: nat, s: nat)
    requires
        k < n,
    ensures
        (k + 1) * s == k * s + s,
        k * s + s <= n * s,
{
    assert((k + 1) * s == k * s + s && k * s + s <= n * s) by (nonlinear_arith)
        requires
            k < n,
    ;
}

/// How many blocks of `side` entries `n` entries make; the last one may be cut short.
// verus-lint: allow(no-new-open-spec): one division, rounded up
pub open spec fn blocks_of(n: nat, side: nat) -> nat {
    if n % side == 0 {
        n / side
    } else {
        n / side + 1
    }
}

/// A number below `n` is in one of the `blocks_of(n, side)` blocks.
pub proof fn lemma_block_below(x: int, n: nat, side: nat)
    requires
        0 <= x < n,
        side > 0,
    ensures
        0 <= x / side as int,
        (x / side as int) < blocks_of(n, side),
{
    let (q, d) = (n as int / side as int, side as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, d);
    vstd::arithmetic::div_mod::lemma_mod_bound(n as int, d);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(d, q, 1);
    vstd::arithmetic::mul::lemma_mul_basics(d);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(x, d, blocks_of(n, side) as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x, d);
}

/// Whole blocks cover `n`, and one fewer would not.
pub proof fn lemma_blocks_cover(n: nat, side: nat)
    requires
        side > 0,
    ensures
        n <= blocks_of(n, side) * side < n + side,
{
    let (q, d) = (n as int / side as int, side as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n as int, d);
    vstd::arithmetic::div_mod::lemma_mod_bound(n as int, d);
    vstd::arithmetic::mul::lemma_mul_is_commutative(d, q);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(d, q, 1);
    vstd::arithmetic::mul::lemma_mul_basics(d);
}

/// **How many blocks a window of the last `w` numbers touches, with one number more.** Cut the
/// numbers `0 ..= context` into blocks of `side`. The first `first` blocks end before the last `w`
/// numbers below `context` (`first * side + w <= context`, or `first` is 0), and at most
/// `blocks_of(w, side) + 1` blocks follow them, whatever `context` is.
pub proof fn lemma_window_blocks(context: nat, w: nat, side: nat) -> (first: nat)
    requires
        side > 0,
    ensures
        first == 0 || first * side + w <= context,
        first <= blocks_of(context + 1, side) <= first + blocks_of(w, side) + 1,
{
    let (all, own) = (blocks_of(context + 1, side) as int, blocks_of(w, side) as int);
    lemma_blocks_cover(context + 1, side);
    lemma_blocks_cover(w, side);
    let first = if context < w {
        0
    } else {
        (context - w) / side as int
    };
    if context >= w {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(context - w, side as int);
        vstd::arithmetic::div_mod::lemma_mod_bound(context - w, side as int);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(context - w, side as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(first, side as int);
    }
    assert(first <= all <= first + own + 1) by (nonlinear_arith)
        requires
            side > 0,
            first >= 0 && own >= 0 && all >= 0,
            context + 1 <= all * side < context + 1 + side,
            w <= own * side,
            context < w ==> first == 0,
            context >= w ==> first * side <= context - w < first * side + side,
    ;
    first as nat
}

/// **Even steps**: for `k >= 0` and `s >= 0`, `k * s` is not negative and
/// `(k + 1) * s == k * s + s`.
pub proof fn lemma_step(k: int, s: int)
    requires
        k >= 0,
        s >= 0,
    ensures
        k * s >= 0,
        (k + 1) * s == k * s + s,
{
    assert(k * s >= 0 && (k + 1) * s == k * s + s) by (nonlinear_arith)
        requires
            k >= 0,
            s >= 0,
    ;
}

/// **Blocks do not overlap**: for `j < k`, block `j` of size `s` ends at or before block `k`
/// starts.
pub proof fn lemma_blocks_disjoint(j: nat, k: nat, s: nat)
    requires
        j < k,
    ensures
        j * s + s <= k * s,
{
    assert(j * s + s <= k * s) by (nonlinear_arith)
        requires
            j < k,
    ;
}

/// **An element of a row lies in its row, and a row in its rows**: with `ne` elements of `w` bytes
/// in a row of `rb` bytes, element `e` spans `w * e .. w * e + w` inside the row, and row `r` of
/// `n` spans `rb * r .. rb * r + rb` inside them.
pub proof fn lemma_cell_in_rows(w: int, ne: int, rb: int, n: int, e: int, r: int)
    requires
        0 < w,
        ne * w <= rb,
        0 <= e < ne,
        0 <= r < n,
    ensures
        0 <= w * e && w * e + w <= rb,
        0 <= rb * r && rb * r + rb <= n * rb,
{
    assert(0 <= w * e && w * e + w <= rb) by (nonlinear_arith)
        requires
            0 < w,
            ne * w <= rb,
            0 <= e < ne,
    ;
    assert(0 <= rb * r && rb * r + rb <= n * rb) by (nonlinear_arith)
        requires
            0 < w,
            ne * w <= rb,
            0 <= e < ne,
            0 <= r < n,
    ;
}

/// **A product with a factor that equals 0.** The solver does not simplify a product of two
/// variables by itself, even when it knows the value of one.
pub proof fn lemma_factor_zero(a: int, b: int)
    requires
        a == 0,
    ensures
        a * b == 0 && b * a == 0,
{
    assert(a * b == 0 && b * a == 0) by (nonlinear_arith)
        requires
            a == 0,
    ;
}

/// **A product with a factor that equals 1**, for the same reason as [`lemma_factor_zero`].
pub proof fn lemma_factor_one(a: int, b: int)
    requires
        a == 1,
    ensures
        a * b == b && b * a == b,
{
    assert(a * b == b && b * a == b) by (nonlinear_arith)
        requires
            a == 1,
    ;
}

/// **The square of a real that equals 2**, for the same reason as [`lemma_factor_zero`].
pub proof fn lemma_real_two_squared(a: real)
    requires
        a == 2real,
    ensures
        a * a == 4real,
{
    assert(a * a == 4real) by (nonlinear_arith)
        requires
            a == 2real,
    ;
}

/// **`n` rounded down to a multiple of `p`** is at most `n`, and not negative.
pub proof fn lemma_whole_parts_within(n: int, p: int)
    requires
        0 <= n && 0 < p,
    ensures
        0 <= n / p * p <= n,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, p);
    vstd::arithmetic::div_mod::lemma_mod_bound(n, p);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(n, p);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n / p, p);
    vstd::arithmetic::mul::lemma_mul_nonnegative(n / p, p);
}

/// **The difference of two multiples of `p`** is a multiple of `p`.
pub proof fn lemma_between_multiples(old: int, many: int, p: int)
    requires
        0 < p && old % p == 0,
    ensures
        (many * p - old) % p == 0,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(old, p);
    vstd::arithmetic::mul::lemma_mul_is_commutative(p, old / p);
    vstd::arithmetic::mul::lemma_mul_is_distributive_sub_other_way(p, many, old / p);
    vstd::arithmetic::div_mod::lemma_mod_multiples_basic(many - old / p, p);
}

/// **0, 1 and -1 times a number**, on either side, for callers whose factor is a variable that
/// equals one of the three.
pub proof fn lemma_signed(x: int)
    ensures
        0 * x == 0 && 1 * x == x && (-1) * x == -x,
        x * 0 == 0 && x * 1 == x && x * (-1) == -x,
{
}

/// **Negated terms**: `c + (-k) x + (-1) y` is `c - k x - y` (a guard's form with its coefficients
/// negated).
pub proof fn lemma_neg_terms(c: int, k: int, x: int, y: int)
    ensures
        c + (-k) * x + (-1) * y == c - k * x - y,
{
    assert(c + (-k) * x + (-1) * y == c - k * x - y) by (nonlinear_arith);
}

/// **A quotient rounded up**: `(n + block - 1) / block` blocks have room for `n` items, and none of
/// them is empty. When there are items, that is one block and those for the items after the first
/// block.
pub proof fn lemma_rounded_up(n: int, block: int)
    requires
        0 <= n,
        0 < block,
    ensures
        n <= block * ((n + block - 1) / block) < n + block,
        0 <= (n + block - 1) / block,
        n == 0 ==> (n + block - 1) / block == 0,
        0 < n ==> (n + block - 1) / block == 1 + ((if n <= block {
            0
        } else {
            n - block
        }) + block - 1) / block,
{
    let x = n + block - 1;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, block);
    vstd::arithmetic::div_mod::lemma_mod_bound(x, block);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x, block);
    vstd::arithmetic::div_mod::lemma_basic_div(block - 1, block);
    if 0 < n {
        // One block, and those for the items after it.
        vstd::arithmetic::div_mod::lemma_div_plus_one(n - 1, block);
        assert(x == block + (n - 1));
        if n <= block {
            vstd::arithmetic::div_mod::lemma_basic_div(n - 1, block);
        }
    }
}

/// **A page shift moves the base**: page `q - k` at base `b + k * width` is page `q` at base `b`.
pub proof fn lemma_page_shift(width: int, q: int, k: int, b: int)
    ensures
        width * (q - k) + (b + k * width) == b + width * q,
{
    assert(width * (q - k) + (b + k * width) == b + width * q) by (nonlinear_arith);
}

/// **A position has one page and one place in it.** In a list of pages of `rows` positions that
/// starts at page `first`, entry `p` is page `p + first`. So position `x`, at place `r` of that
/// page, determines `p` and `r`.
pub proof fn lemma_page_entry(rows: int, first: int, x: int, p: int, r: int)
    requires
        0 <= r < rows,
        x == rows * (p + first) + r,
    ensures
        p == x / rows - first && r == x % rows,
{
    vstd::arithmetic::mul::lemma_mul_is_commutative(rows, p + first);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(x, rows, p + first, r);
}

/// Position `x` of a request, counted from the end of its first `first` pages, is
/// `x - first * size`: the same cell of a page that is `first` earlier in the count. It is not
/// negative exactly when its page is not one of the first `first`.
pub proof fn lemma_index_after_first(x: int, first: nat, size: int)
    requires
        0 < size,
    ensures
        (x - first * size) / size == x / size - first,
        (x - first * size) % size == x % size,
        0 <= x - first * size <==> first <= x / size,
{
    let (q, m) = (x / size, x % size);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, size);
    vstd::arithmetic::div_mod::lemma_mod_bound(x, size);
    vstd::arithmetic::mul::lemma_mul_is_commutative(size, q);
    vstd::arithmetic::mul::lemma_mul_is_distributive_sub_other_way(size, q, first as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        x - first * size,
        size,
        q - first,
        m,
    );
    if first <= q {
        vstd::arithmetic::mul::lemma_mul_nonnegative(q - first, size);
    } else {
        vstd::arithmetic::mul::lemma_mul_inequality(q - first, -1, size);
    }
}

/// An index whose page `c / size` is one of `n` pages lies inside those pages.
pub proof fn lemma_place_of_pages(c: int, n: int, size: int)
    requires
        0 < size,
        0 <= c / size < n,
    ensures
        0 <= c < n * size,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(c, size);
    vstd::arithmetic::div_mod::lemma_mod_bound(c, size);
    vstd::arithmetic::mul::lemma_mul_is_commutative(size, c / size);
    vstd::arithmetic::mul::lemma_mul_nonnegative(c / size, size);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(size, c / size, 1);
    vstd::arithmetic::mul::lemma_mul_inequality(c / size + 1, n, size);
}

/// **No step from `old` on reads a page that has left.** A step reads `back` positions, its own
/// among them. With `old` steps done, the pages that may leave are those that end at or before
/// position `old - back`; each position `y` that a step `x >= old` reads lies after them.
pub proof fn lemma_pages_read(old: int, back: int, size: int, x: int, y: int)
    requires
        0 < size && 0 <= back && 0 <= old <= x,
        0 <= y && x + 1 - back <= y,
    ensures
        ({
            let gone = if old <= back {
                0
            } else {
                (old - back) / size
            };
            0 <= gone && gone * size <= y && gone * size <= old
        }),
{
    if back < old {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(old - back, size);
        vstd::arithmetic::div_mod::lemma_mod_bound(old - back, size);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(old - back, size);
        let q = (old - back) / size;
        vstd::arithmetic::mul::lemma_mul_is_commutative(size, q);
        vstd::arithmetic::mul::lemma_mul_nonnegative(q, size);
    }
}

/// The entry of position `x` in a list that starts at page `first`, from the position counted from
/// the list's start.
pub proof fn lemma_page_entry_from(rows: int, first: int, x: int, p: int, r: int)
    requires
        0 <= r < rows && 0 <= p && 0 <= first,
        x == rows * (p + first) + r,
    ensures
        0 <= rows * first <= x && (x - rows * first) / rows == p && x % rows == r,
{
    vstd::arithmetic::mul::lemma_mul_is_distributive_add(rows, p, first);
    vstd::arithmetic::mul::lemma_mul_nonnegative(rows, p);
    vstd::arithmetic::mul::lemma_mul_nonnegative(rows, first);
    lemma_page_entry(rows, 0, x - rows * first, p, r);
    lemma_page_entry(rows, first, x, p, r);
}

/// **The same position in a list that starts elsewhere**: `x` is at entry `p` of a list that starts
/// at page `firsts.0`. A list of `width` pages that starts at page `firsts.1` and contains `x` has
/// it at entry `p + firsts.0 - firsts.1`. Either list may start first.
pub proof fn lemma_page_entry_moves(
    rows: int,
    width: int,
    firsts: (int, int),
    x: int,
    p: int,
    r: int,
)
    requires
        0 <= r < rows,
        x == rows * (p + firsts.0) + r,
        rows * firsts.1 <= x < rows * (firsts.1 + width),
    ensures
        0 <= p + firsts.0 - firsts.1 < width,
{
    let (first1, first0) = firsts;
    let g = p + first1;
    assert(first0 < g + 1) by (nonlinear_arith)
        requires
            0 <= r < rows,
            rows * first0 <= rows * g + r,
    ;
    assert(g < first0 + width) by (nonlinear_arith)
        requires
            0 <= r < rows,
            rows * g + r < rows * (first0 + width),
    ;
}

/// **Rows of a row-major layout lie apart**: with in-row parts in `[0, width - w]`, the spans
/// `width * r + v .. width * r + v + w` of two different rows do not overlap, nor do two spans of
/// one row of which one ends before the other starts. Each span has its own length `w`. (For
/// example the rows of a page in a paged pool, or the pages of the pool.)
pub proof fn lemma_row_gap(width: int, w: (int, int), a: (int, int), b: (int, int))
    requires
        0 < w.0 && 0 < w.1,
        0 <= a.1 <= width - w.0,
        0 <= b.1 <= width - w.1,
        a.0 != b.0 || a.1 + w.0 <= b.1 || b.1 + w.1 <= a.1,
    ensures
        width * a.0 + a.1 + w.0 <= width * b.0 + b.1 || width * b.0 + b.1 + w.1 <= width * a.0
            + a.1,
{
    let ((r1, v1), (r2, v2)) = (a, b);
    if r1 < r2 {
        assert(width * r1 + width <= width * r2) by (nonlinear_arith)
            requires
                r1 < r2,
                0 < width,
        ;
    } else if r2 < r1 {
        assert(width * r2 + width <= width * r1) by (nonlinear_arith)
            requires
                r2 < r1,
                0 < width,
        ;
    }
}

/// `(q * m) / m == q` for `m > 0`.
proof fn lemma_div_whole(q: nat, m: nat)
    requires
        m > 0,
    ensures
        (q * m) / m == q,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        (q * m) as int,
        m as int,
        q as int,
        0,
    );
}

/// `(a + b) / m == a / m + b / m` when `m` divides `a` and `b`, and `m` divides the sum.
proof fn lemma_div_add_whole(a: nat, b: nat, m: nat)
    requires
        m > 0,
        a % m == 0,
        b % m == 0,
    ensures
        (a + b) / m == a / m + b / m,
        (a + b) % m == 0,
{
    let (qa, qb) = (a as int / m as int, b as int / m as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a as int, m as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(b as int, m as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(a as int, m as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(b as int, m as int);
    assert(a + b == (qa + qb) * m + 0) by (nonlinear_arith)
        requires
            a == m * qa + 0,
            b == m * qb + 0,
    ;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(
        (a + b) as int,
        m as int,
        qa + qb,
        0,
    );
}

/// `a == (a / m) * m` when `m > 0` divides `a`.
proof fn lemma_whole(a: nat, m: nat)
    requires
        m > 0,
        a % m == 0,
    ensures
        a == (a / m) * m,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a as int, m as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(a as int, m as int);
    let q = a as int / m as int;
    assert(a == q * m) by (nonlinear_arith)
        requires
            a == m * q + 0,
    ;
}

/// **A step inside a block**: where `x % m + j` is below `m`, `x + j` has the quotient of `x`, and
/// its remainder is `j` more.
pub proof fn lemma_add_in_block(x: int, j: int, m: int)
    requires
        m > 0,
        0 <= j,
        x % m + j < m,
    ensures
        (x + j) / m == x / m,
        (x + j) % m == x % m + j,
{
    let (q, r) = (x / m, x % m);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, m);
    vstd::arithmetic::div_mod::lemma_mod_bound(x, m);
    vstd::arithmetic::mul::lemma_mul_is_commutative(m, q);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(x + j, m, q, r + j);
}

/// A multiple of `s` below `s * n` has room for `s` more.
pub proof fn lemma_multiple_has_room(x: int, s: int, n: int)
    requires
        s > 0,
        x % s == 0,
        x < s * n,
    ensures
        x + s <= s * n,
{
    let q = x / s;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(x, s);
    vstd::arithmetic::mul::lemma_mul_is_commutative(s, q);
    vstd::arithmetic::mul::lemma_mul_is_commutative(s, n);
    if q >= n {
        vstd::arithmetic::mul::lemma_mul_inequality(n, q, s);
    }
    vstd::arithmetic::mul::lemma_mul_inequality(q + 1, n, s);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(s, q, 1);
}

/// **The remainder modulo a multiple decides the remainder**: `(v % m) % n == v % n` when `n`
/// divides `m`.
pub proof fn lemma_mod_of_mod(v: int, m: int, n: int)
    requires
        m > 0 && n > 0,
        m % n == 0,
    ensures
        (v % m) % n == v % n,
{
    let q = m / n;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(m, n);
    assert(q > 0) by (nonlinear_arith)
        requires
            m == n * q + 0,
            m > 0 && n > 0,
    ;
    vstd::arithmetic::div_mod::lemma_mod_mod(v, n, q);
}

/// `r * c == q * c + p * c` for `r == q + p`.
pub proof fn lemma_nat_distrib(r: nat, q: nat, p: nat, c: nat)
    requires
        r == q + p,
    ensures
        r * c == q * c + p * c,
{
    assert(r * c == q * c + p * c) by (nonlinear_arith)
        requires
            r == q + p,
    ;
}

/// **Two fractions equal to a third are equal**: `w1 / e1 == w / e` and `w2 / e2 == w / e` (as
/// cross products, with `e > 0`) give `w1 e2 == w2 e1`.
pub proof fn lemma_same_fraction(w1: int, e1: int, w2: int, e2: int, w: int, e: int)
    requires
        e > 0,
        w1 * e == w * e1,
        w2 * e == w * e2,
    ensures
        w1 * e2 == w2 * e1,
{
    // (w1 e2) e = (w1 e) e2 = (w e1) e2 = (w e2) e1 = (w2 e) e1 = (w2 e1) e, one product moved at a
    // time.
    lemma_mul_swap_last(w1, e2, e);
    lemma_mul_swap_last(w, e1, e2);
    lemma_mul_swap_last(w2, e, e1);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w1 * e2, e);
    vstd::arithmetic::mul::lemma_mul_is_commutative(w2 * e1, e);
    vstd::arithmetic::mul::lemma_mul_equality_converse(e, w1 * e2, w2 * e1);
}

/// `(a b) c == (a c) b`.
proof fn lemma_mul_swap_last(a: int, b: int, c: int)
    ensures
        (a * b) * c == (a * c) * b,
{
    vstd::arithmetic::mul::lemma_mul_is_associative(a, b, c);
    vstd::arithmetic::mul::lemma_mul_is_associative(a, c, b);
    vstd::arithmetic::mul::lemma_mul_is_commutative(b, c);
}

// ------------------------------------------------------------------------------------------------
// rows
/// **Row `r` of a flat tensor with `cols` columns**: entries `r * cols .. (r + 1) * cols`.
#[verifier::opaque]
pub open spec fn row<A>(t: Seq<A>, cols: nat, r: nat) -> Seq<A> {
    t.subrange((r * cols) as int, (r * cols + cols) as int)
}

/// **The rows of a flat tensor with `cols` columns**, `t.len() / cols` of them (none when `cols` is
/// 0).
#[verifier::opaque]
pub open spec fn rows_of<A>(t: Seq<A>, cols: nat) -> Seq<Seq<A>> {
    let n: nat = if cols == 0 {
        0
    } else {
        t.len() / cols
    };
    Seq::new(n, |r: int| row(t, cols, r as nat))
}

/// **Row `r` of a `rows x cols` tensor** has `cols` entries, and its entry `c` is
/// `t[r * cols + c]`.
pub proof fn lemma_row<A>(t: Seq<A>, rows: nat, cols: nat, r: nat)
    requires
        t.len() == rows * cols,
        r < rows,
    ensures
        r * cols + cols <= t.len(),
        row(t, cols, r).len() == cols,
        forall|c: int| 0 <= c < cols ==> #[trigger] row(t, cols, r)[c] == t[r * cols + c],
{
    lemma_block(r, rows, cols);
    reveal(row);
}

/// A row that ends inside the tensor has `cols` entries, and its entry `c` is `t[r * cols + c]` (no
/// table shape needed).
pub proof fn lemma_row_in<A>(t: Seq<A>, cols: nat, r: nat)
    requires
        r * cols + cols <= t.len(),
    ensures
        row(t, cols, r).len() == cols,
        forall|c: int| 0 <= c < cols ==> #[trigger] row(t, cols, r)[c] == t[r * cols + c],
{
    reveal(row);
}

/// **A `rows x cols` tensor has `rows` rows** (for `cols > 0`), row `r` of `rows_of` being
/// `row(t, cols, r)`.
pub proof fn lemma_rows_of<A>(t: Seq<A>, rows: nat, cols: nat)
    requires
        t.len() == rows * cols,
        cols > 0,
    ensures
        rows_of(t, cols).len() == rows,
        forall|r: int| 0 <= r < rows ==> #[trigger] rows_of(t, cols)[r] == row(t, cols, r as nat),
{
    reveal(rows_of);
    lemma_div_whole(rows, cols);
}

/// **Rows of a concatenation**: when `cols` divides both lengths, the rows of `a + b` are the rows
/// of `a` then the rows of `b`.
pub proof fn lemma_rows_of_concat<A>(a: Seq<A>, b: Seq<A>, cols: nat)
    requires
        cols > 0,
        a.len() % cols == 0,
        b.len() % cols == 0,
    ensures
        rows_of(a + b, cols) == rows_of(a, cols) + rows_of(b, cols),
{
    reveal(rows_of);
    let ab = a + b;
    lemma_div_add_whole(a.len(), b.len(), cols);
    lemma_whole(a.len(), cols);
    lemma_whole(b.len(), cols);
    let na = a.len() / cols;
    let nb = b.len() / cols;
    let (lhs, rhs) = (rows_of(ab, cols), rows_of(a, cols) + rows_of(b, cols));
    assert(lhs.len() == rhs.len());
    assert forall|r: int| 0 <= r < lhs.len() implies #[trigger] lhs[r] == rhs[r] by {
        let rn = r as nat;
        reveal(row);
        if r < na {
            lemma_block(rn, na, cols);
            assert(row(ab, cols, rn) =~= row(a, cols, rn));
        } else {
            let q = (rn - na) as nat;
            lemma_nat_distrib(rn, q, na, cols);
            lemma_block(q, nb, cols);
            assert(row(ab, cols, rn) =~= row(b, cols, q));
        }
    }
    assert(lhs =~= rhs);
}

/// **Where a number `n = (f + p) * c + x` lies in a list of `len` pages of `c` cells**, when `f`
/// pages come before the list's first: at cell `x` of entry `p`. The entry `p` is at most `n`. If
/// `n` is below the list's end, `p` is one of its entries; if `p` is one, or the cell is the first
/// after the list, `n` is at most the list's end. And the next page starts `c` cells later.
pub proof fn lemma_page_place(f: int, p: int, x: int, c: int, len: int)
    requires
        0 <= f && 0 <= p && 0 <= x < c && 0 <= len,
    ensures
        p <= (f + p) * c + x,
        (f + p) * c + x < c * (f + len) ==> p < len,
        p < len || (p == len && x == 0) ==> (f + p) * c + x <= c * (f + len),
        (f + p + 1) * c == (f + p) * c + c,
{
    assert(p <= (f + p) * c + x) by (nonlinear_arith)
        requires
            0 <= f && 0 <= p && 0 <= x < c,
    ;
    assert((f + p + 1) * c == (f + p) * c + c) by (nonlinear_arith);
    if p >= len {
        assert((f + p) * c >= c * (f + len)) by (nonlinear_arith)
            requires
                p >= len && c > 0,
        ;
        if p == len {
            assert((f + p) * c == c * (f + len)) by (nonlinear_arith)
                requires
                    p == len,
            ;
        }
    } else {
        assert((f + p) * c + c <= c * (f + len)) by (nonlinear_arith)
            requires
                p + 1 <= len && c > 0,
        ;
    }
}

/// **A number in `low * size .. high * size` has its quotient by `size` in `low .. high`**, and
/// that quotient times `size` is at most the number.
pub proof fn lemma_quotient_between(at: int, low: int, high: int, size: int)
    requires
        0 < size && low * size <= at < high * size,
    ensures
        low <= at / size < high && (at / size) * size <= at,
{
    let q = at / size;
    assert(at == size * q + at % size && 0 <= at % size < size) by (nonlinear_arith)
        requires
            q == at / size && 0 < size,
    ;
    assert(low <= q < high && q * size <= at) by (nonlinear_arith)
        requires
            0 < size && low * size <= at < high * size && at == size * q + at % size && 0 <= at
                % size < size,
    ;
}

/// A 32-bit number is the sum of its four bytes, each at its weight, lowest first.
pub proof fn lemma_four_bytes(x: u32)
    ensures
        x == (x as u8) + 256 * ((x >> 8) as u8) + 65536 * ((x >> 16) as u8) + 16777216 * ((x
            >> 24) as u8),
{
    assert(x == (x as u8) + 256 * ((x >> 8) as u8) + 65536 * ((x >> 16) as u8) + 16777216 * ((x
        >> 24) as u8)) by (bit_vector);
}

/// A 64-bit number is its lower half plus `2^32` times its upper half.
pub proof fn lemma_two_halves(x: u64)
    ensures
        x == (x as u32) + 4294967296 * ((x >> 32) as u32),
{
    assert(x == (x as u32) + 4294967296 * ((x >> 32) as u32)) by (bit_vector);
}

} // verus!
