//! **Whole numbers as fractions and decimals**: when two fractions are one, what a digit more does
//! to a number, and the sign and the size of products. A text that says a fraction in decimal
//! digits is proved right from these.
use vstd::prelude::*;

verus! {

/// Two fractions that are one decimal, `x / p` and `y / q`, are one.
pub proof fn lemma_by_decimals(
    (a, b): (int, int),
    (c, d): (int, int),
    (x, p): (int, int),
    (y, q): (int, int),
)
    requires
        p > 0 && q > 0,
        a * p == x * b,
        c * q == y * d,
        x * q == y * p,
    ensures
        a * d == c * b,
{
    let (s, t) = (a * d, c * b);
    assert(s * (p * q) == (a * p) * (d * q)) by (nonlinear_arith)
        requires
            s == a * d,
    ;
    assert((x * b) * (d * q) == (x * q) * (b * d)) by (nonlinear_arith);
    assert((y * p) * (b * d) == (y * d) * (b * p)) by (nonlinear_arith);
    assert((c * q) * (b * p) == t * (p * q)) by (nonlinear_arith)
        requires
            t == c * b,
    ;
    assert(p * q > 0) by (nonlinear_arith)
        requires
            p > 0,
            q > 0,
    ;
    assert(s == t) by (nonlinear_arith)
        requires
            s * (p * q) == t * (p * q),
            p * q > 0,
    ;
}

/// Two fractions that are one third fraction are one.
pub proof fn lemma_by_one_fraction(
    (a, b): (int, int),
    (c, d): (int, int),
    (over, under): (int, int),
)
    requires
        under > 0,
        over * b == a * under,
        over * d == c * under,
    ensures
        a * d == c * b,
{
    let (s, t) = (a * d, c * b);
    assert((a * under) * d == s * under) by (nonlinear_arith)
        requires
            s == a * d,
    ;
    assert((over * b) * d == (over * d) * b) by (nonlinear_arith);
    assert((c * under) * b == t * under) by (nonlinear_arith)
        requires
            t == c * b,
    ;
    assert(s == t) by (nonlinear_arith)
        requires
            s * under == t * under,
            under > 0,
    ;
}

/// Such fractions are one real number.
pub proof fn lemma_one_real(a: int, b: int, c: int, d: int)
    requires
        b > 0 && d > 0,
        a * d == c * b,
    ensures
        a as real / b as real == c as real / d as real,
{
    let (x, y, z, w) = (a as real, b as real, c as real, d as real);
    assert(x * w == z * y) by {
        assert((a * d) as real == x * w) by (nonlinear_arith)
            requires
                x == a as real,
                w == d as real,
        ;
        assert((c * b) as real == z * y) by (nonlinear_arith)
            requires
                z == c as real,
                y == b as real,
        ;
    }
    assert(x / y == z / w) by (nonlinear_arith)
        requires
            x * w == z * y,
            y > 0real,
            w > 0real,
    ;
}

/// A number below ten times `p` has a tenth below `p`.
pub proof fn lemma_tenth_below(n: nat, p: int)
    requires
        n < p * 10,
    ensures
        n / 10 < p,
{
}

/// Ten times a factor is ten times the product.
pub proof fn lemma_times_ten(d: int, p: int)
    ensures
        d * (p * 10) == (d * p) * 10,
{
    assert(d * (p * 10) == (d * p) * 10) by (nonlinear_arith);
}

/// The digits of one fraction with `q` times as many places are `q` times as many.
pub proof fn lemma_more_places((over, under): (int, int), (d, p): (int, int), (e, q): (int, int))
    requires
        under > 0,
        over * p == d * under,
        over * (p * q) == e * under,
    ensures
        e == d * q,
{
    assert(e == d * q) by (nonlinear_arith)
        requires
            under > 0,
            over * p == d * under,
            over * (p * q) == e * under,
    ;
}

/// Equal products of sizes are equal products of numbers with the same sign.
pub proof fn lemma_with_sign((n, m): (int, int), (d, e): (int, int), (p, q): (int, int))
    requires
        n * p == m * q,
        d == n && e == m || d == -n && e == -m,
    ensures
        d * p == e * q,
{
    assert(d * p == e * q) by (nonlinear_arith)
        requires
            n * p == m * q,
            d == n && e == m || d == -n && e == -m,
    ;
}

/// The size of `o` times `p` is the size of `d` times `u`, if the numbers are so.
pub proof fn lemma_size_of_product(o: int, p: int, d: int, u: int)
    requires
        o * p == d * u,
        p > 0 && u > 0,
    ensures
        vstd::math::abs(o) * p == vstd::math::abs(d) * u,
{
    let (s, e) = (vstd::math::abs(o) as int, vstd::math::abs(d) as int);
    assert(s * p == e * u) by (nonlinear_arith)
        requires
            o * p == d * u,
            p > 0,
            u > 0,
            s == if o < 0 {
                -o
            } else {
                o
            },
            e == if d < 0 {
                -d
            } else {
                d
            },
    ;
}

/// And the other way: `o` times `p` is `n` with the sign of `o`, times `u`.
pub proof fn lemma_product_with_sign(o: int, p: int, n: int, u: int)
    requires
        vstd::math::abs(o) * p == n * u,
    ensures
        o * p == (if o < 0 {
            -n
        } else {
            n
        }) * u,
{
    let s = vstd::math::abs(o) as int;
    assert(o * p == (if o < 0 {
        -n
    } else {
        n
    }) * u) by (nonlinear_arith)
        requires
            s * p == n * u,
            s == if o < 0 {
                -o
            } else {
                o
            },
    ;
}

/// A product of two numbers within bounds is within the bounds' product.
pub proof fn lemma_product_within(a: int, b: int, x: int, y: int)
    requires
        0 <= a <= x,
        0 <= b <= y,
    ensures
        0 <= a * b <= x * y,
{
    assert(0 <= a * b <= x * y) by (nonlinear_arith)
        requires
            0 <= a <= x,
            0 <= b <= y,
    ;
}

/// What a positive product is made of besides `u` is positive.
pub proof fn lemma_factor_positive(s: int, p: int, n: int, u: int)
    requires
        s * p == n * u,
        s > 0 && p > 0 && u > 0 && n >= 0,
    ensures
        n > 0,
{
    assert(n > 0) by (nonlinear_arith)
        requires
            s * p == n * u,
            s > 0,
            p > 0,
            u > 0,
            n >= 0,
    ;
}

/// A signed word times an unsigned one fits into 128 bits with a sign.
pub proof fn lemma_words_product(a: i64, b: u64)
    ensures
        i128::MIN <= a * b <= i128::MAX,
{
    assert(-0x8000_0000_0000_0000 * 0xffff_ffff_ffff_ffff <= a * b <= 0x7fff_ffff_ffff_ffff
        * 0xffff_ffff_ffff_ffff) by (nonlinear_arith)
        requires
            -0x8000_0000_0000_0000 <= a <= 0x7fff_ffff_ffff_ffff,
            0 <= b <= 0xffff_ffff_ffff_ffff,
    ;
}

/// Place `at` of row `r` is within the rows.
pub proof fn lemma_place_in_rows(r: int, rows: int, at: int, each: int)
    requires
        0 <= r < rows,
        0 <= at < each,
    ensures
        0 <= r * each,
        r * each + at < rows * each,
{
    assert(0 <= r * each && r * each + at < rows * each) by (nonlinear_arith)
        requires
            0 <= r < rows,
            0 <= at < each,
    ;
}

} // verus!
