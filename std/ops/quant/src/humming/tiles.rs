//! **An FP4 matrix laid out in tiles**: where each number's bits stand in the form that a product
//! kernel on an H100 reads.
//!
//! A matrix has `n` rows of `k` codes, both multiples of 64, stored row after row. The tiled form
//! has as many codes. It consists of tiles of 64 rows and 64 columns, one column of tiles after the
//! other. Within a tile the bits are rearranged, and **a code's three size bits and its sign go to
//! two different positions**. So a stored code is made from two codes of the matrix: it has the
//! size of number `size_from` and the sign of number `sign_from`. In the other direction, number
//! `(r, c)` has its size in stored code `size_at` and its sign in stored code `sign_at`.
//!
//! The order is the one that Humming 0.1.19 writes for FP8 rows by FP4 weights on an H100
//! (`weight_repack_nk` in `humming/kernel/process.cuh`, with a packed K and interleave mode 2).
//! Eight stored codes make a 32-bit word, and 512 words make a tile. A minus zero, code 8, is
//! stored as zero.
#[cfg(verus_keep_ghost)]
use coral_math::index::{
    lemma_add_in_block, lemma_block, lemma_digits, lemma_index_digits, lemma_mod_of_mod,
    lemma_multiple_has_room, lemma_split_digits,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse, lemma_mod_bound,
    lemma_mod_multiples_vanish,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// How many rows a tile has, and how many columns.
pub const TILE: u64 = 64;

// ------------------------------------------------------------------------------------------------
// inside a tile
/// The row of the tile that word `w` of the tile comes from.
#[verifier::opaque]
pub open spec fn tile_row(w: int) -> int {
    w / 128 * 16 + w % 2 * 8 + w % 128 / 16
}

/// The first of the tile's columns that word `w` of the tile comes from.
#[verifier::opaque]
pub open spec fn tile_column(w: int) -> int {
    w % 4 / 2 * 32 + w % 16 / 4 * 4
}

/// The offset, from the word's first column, of the number whose size is in code `at` of the word.
#[verifier::opaque]
pub open spec fn size_step(at: int) -> int {
    at / 4 * 16 + at % 4
}

/// The offset, from the word's first column, of the number whose sign is in code `at` of the word.
#[verifier::opaque]
pub open spec fn sign_step(at: int) -> int {
    at % 2 * 16 + at / 2
}

/// The word of a tile that holds number `(x, y)` of the tile.
#[verifier::opaque]
pub open spec fn word_in_tile(x: int, y: int) -> int {
    x / 16 * 128 + x % 8 * 16 + y % 16 / 4 * 4 + y / 32 * 2 + x % 16 / 8
}

/// Which code of its word holds the size of a number in column `y` of a tile.
#[verifier::opaque]
pub open spec fn size_slot(y: int) -> int {
    y % 32 / 16 * 4 + y % 4
}

/// Which code of its word holds the sign of a number in column `y` of a tile.
#[verifier::opaque]
pub open spec fn sign_slot(y: int) -> int {
    y % 4 * 2 + y % 32 / 16
}

/// A word comes from one row of its tile and from columns inside the tile.
proof fn lemma_in_tile(w: int, at: int)
    requires
        0 <= w < 512,
        0 <= at < 8,
    ensures
        0 <= tile_row(w) < 64,
        0 <= tile_column(w) <= 44,
        tile_column(w) % 4 == 0,
        0 <= size_step(at) < 20,
        0 <= sign_step(at) < 20,
{
    reveal(tile_row);
    reveal(tile_column);
    reveal(size_step);
    reveal(sign_step);
    let (v, a) = (w as u32, at as u32);
    assert(add(add(mul(v / 128, 16), mul(v % 2, 8)), v % 128 / 16) < 64 && add(
        mul(v % 4 / 2, 32),
        mul(v % 16 / 4, 4),
    ) <= 44 && add(mul(v % 4 / 2, 32), mul(v % 16 / 4, 4)) % 4 == 0) by (bit_vector)
        requires
            v < 512,
    ;
}

/// **The word and the codes that hold number `(x, y)` of a tile come from `(x, y)`**, both for its
/// size and for its sign.
proof fn lemma_tile_back(x: int, y: int)
    requires
        0 <= x < 64,
        0 <= y < 64,
    ensures
        0 <= word_in_tile(x, y) < 512,
        0 <= size_slot(y) < 8,
        0 <= sign_slot(y) < 8,
        tile_row(word_in_tile(x, y)) == x,
        tile_column(word_in_tile(x, y)) + size_step(size_slot(y)) == y,
        tile_column(word_in_tile(x, y)) + sign_step(sign_slot(y)) == y,
{
    reveal(tile_row);
    reveal(tile_column);
    reveal(size_step);
    reveal(sign_step);
    reveal(word_in_tile);
    reveal(size_slot);
    reveal(sign_slot);
    let (u, v) = (x as u32, y as u32);
    assert({
        let w = add(
            add(add(add(mul(u / 16, 128), mul(u % 8, 16)), mul(v % 16 / 4, 4)), mul(v / 32, 2)),
            u % 16 / 8,
        );
        &&& w < 512
        &&& add(add(mul(w / 128, 16), mul(w % 2, 8)), w % 128 / 16) == u
        &&& add(mul(w % 4 / 2, 32), mul(w % 16 / 4, 4)) == add(mul(v / 32, 32), mul(v % 16 / 4, 4))
    }) by (bit_vector)
        requires
            u < 64,
            v < 64,
    ;
    assert({
        let (m, s) = (add(mul(v % 32 / 16, 4), v % 4), add(mul(v % 4, 2), v % 32 / 16));
        &&& m < 8
        &&& s < 8
        &&& add(add(mul(v / 32, 32), mul(v % 16 / 4, 4)), add(mul(m / 4, 16), m % 4)) == v
        &&& add(add(mul(v / 32, 32), mul(v % 16 / 4, 4)), add(mul(s % 2, 16), s / 2)) == v
    }) by (bit_vector)
        requires
            v < 64,
    ;
}

// ------------------------------------------------------------------------------------------------
// in a matrix
/// The matrix row that stored word `word` comes from.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn row_from(n: nat, word: int) -> int {
    word % (8 * n as int) / 512 * 64 + tile_row(word % 512)
}

/// The first matrix column that stored word `word` comes from.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn column_from(n: nat, word: int) -> int {
    word / (8 * n as int) * 64 + tile_column(word % 512)
}

/// The number of the matrix whose size is in stored code `p`.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn size_from(n: nat, k: nat, p: int) -> int {
    row_from(n, p / 8) * k + (column_from(n, p / 8) + size_step(p % 8))
}

/// The number of the matrix whose sign is in stored code `p`.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn sign_from(n: nat, k: nat, p: int) -> int {
    row_from(n, p / 8) * k + (column_from(n, p / 8) + sign_step(p % 8))
}

/// The stored word that holds number `(r, c)`.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn word_at(n: nat, r: int, c: int) -> int {
    c / 64 * (8 * n) + (r / 64 * 512 + word_in_tile(r % 64, c % 64))
}

/// The stored code that holds the size of number `(r, c)`.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn size_at(n: nat, r: int, c: int) -> int {
    word_at(n, r, c) * 8 + size_slot(c % 64)
}

/// The stored code that holds the sign of number `(r, c)`.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn sign_at(n: nat, r: int, c: int) -> int {
    word_at(n, r, c) * 8 + sign_slot(c % 64)
}

/// The code made from two codes of the matrix: the size of `size`, with a sign bit if `sign` stands
/// for a number below zero. Code 8, minus zero, does not.
// verus-lint: allow(no-new-open-spec): the bits of a stored code
pub open spec fn joined_code(size: int, sign: int) -> int {
    size % 8 + (if sign > 8 {
        8int
    } else {
        0
    })
}

/// The matrix consists of whole tiles, at least one.
// verus-lint: allow(no-new-open-spec): the shapes that the form is for
pub open spec fn whole_tiles(n: nat, k: nat) -> bool {
    n >= 1 && k >= 1 && n % 64 == 0 && k % 64 == 0
}

/// `a (c b) = c (a b)`.
pub proof fn lemma_scaled(a: int, b: int, c: int)
    ensures
        a * (c * b) == c * (a * b),
{
    lemma_mul_is_associative(a, c, b);
    lemma_mul_is_commutative(a, c);
    lemma_mul_is_associative(c, a, b);
}

/// The codes of a matrix of whole tiles make whole words, `8 n` of them for every 64 columns.
pub proof fn lemma_whole(n: nat, k: nat)
    requires
        whole_tiles(n, k),
    ensures
        n * k == k as int / 64 * (8 * n) * 8,
        n * k % 8 == 0,
        n * k >= 4096,
{
    let line = k as int / 64;
    assert(k == 64 * line);
    lemma_scaled(n as int, line, 64);
    lemma_scaled(line, n as int, 8);
    lemma_mul_is_commutative(n as int, line);
    lemma_mul_inequality(1, line, n as int);
}

/// The position of a word, taken apart: its column of tiles, its tile in that column, and its place
/// in the tile.
proof fn lemma_word_digits(n: nat, word: int, line: int, tile: int, w: int)
    requires
        n >= 1,
        n % 64 == 0,
        word == line * (8 * n) + (tile * 512 + w),
        0 <= line,
        0 <= tile < n as int / 64,
        0 <= w < 512,
    ensures
        word / (8 * n as int) == line,
        word % (8 * n as int) / 512 == tile,
        word % 512 == w,
{
    let (rest, tiles) = (tile * 512 + w, n as int / 64);
    lemma_fundamental_div_mod_converse(word, 8 * n as int, line, rest);
    lemma_fundamental_div_mod_converse(rest, 512, tile, w);
    assert(8 * n == 512 * tiles);
    lemma_scaled(line, tiles, 512);
    lemma_fundamental_div_mod_converse(word, 512, line * tiles + tile, w);
}

/// In the other direction: the parts of a stored word's position are in range.
proof fn lemma_digits_of(n: nat, k: nat, word: int)
    requires
        whole_tiles(n, k),
        0 <= word,
        word * 8 < n * k,
    ensures
        0 <= word / (8 * n as int) < k as int / 64,
        0 <= word % (8 * n as int) / 512 < n as int / 64,
        0 <= word % 512 < 512,
{
    lemma_whole(n, k);
    let (line, m) = (k as int / 64, 8 * n as int);
    lemma_index_digits(word as nat, line as nat, m as nat);
}

/// Number `c` of row `r` lies inside a matrix of `n` rows of `k`.
proof fn lemma_cell(r: int, n: int, c: int, k: int)
    requires
        0 <= r < n,
        0 <= c < k,
    ensures
        0 <= r * k + c < n * k,
{
    lemma_digits(r as nat, n as nat, c as nat, k as nat);
    lemma_mul_nonnegative(r, k);
}

/// A stored word comes from one row of the matrix, and from columns that all lie in the matrix.
proof fn lemma_word_inside(n: nat, k: nat, word: int)
    requires
        whole_tiles(n, k),
        0 <= word,
        word * 8 < n * k,
    ensures
        0 <= row_from(n, word) < n,
        0 <= column_from(n, word),
        column_from(n, word) + 20 <= k,
        column_from(n, word) % 4 == 0,
{
    lemma_digits_of(n, k, word);
    lemma_in_tile(word % 512, 0);
}

/// **Every stored code comes from two numbers inside the matrix**, both in one row.
pub proof fn lemma_from_inside(n: nat, k: nat, p: int)
    requires
        whole_tiles(n, k),
        0 <= p < n * k,
    ensures
        0 <= size_from(n, k, p) < n * k,
        0 <= sign_from(n, k, p) < n * k,
{
    lemma_whole(n, k);
    let word = p / 8;
    lemma_word_inside(n, k, word);
    lemma_in_tile(word % 512, p % 8);
    lemma_cell(row_from(n, word), n as int, column_from(n, word) + size_step(p % 8), k as int);
    lemma_cell(row_from(n, word), n as int, column_from(n, word) + sign_step(p % 8), k as int);
}

/// **The size and the sign of number `(r, c)` are where `size_at` and `sign_at` say**, and both
/// positions lie inside the stored form.
pub proof fn lemma_at_from(n: nat, k: nat, r: int, c: int)
    requires
        whole_tiles(n, k),
        0 <= r < n,
        0 <= c < k,
    ensures
        0 <= size_at(n, r, c) < n * k,
        0 <= sign_at(n, r, c) < n * k,
        size_from(n, k, size_at(n, r, c)) == r * k + c,
        sign_from(n, k, sign_at(n, r, c)) == r * k + c,
{
    let (x, y, tile, line) = (r % 64, c % 64, r / 64, c / 64);
    let (word, w) = (word_at(n, r, c), word_in_tile(x, y));
    lemma_tile_back(x, y);
    lemma_word_digits(n, word, line, tile, w);
    assert(row_from(n, word) == r);
    lemma_word_ends(n, k, line, tile * 512 + w);
    let (m, s) = (size_slot(y), sign_slot(y));
    assert((word * 8 + m) / 8 == word && (word * 8 + m) % 8 == m);
    assert((word * 8 + s) / 8 == word && (word * 8 + s) % 8 == s);
    assert(column_from(n, word) + size_step(m) == c);
    assert(column_from(n, word) + sign_step(s) == c);
}

/// Word `rest` of column of tiles `line` ends inside the stored form.
proof fn lemma_word_ends(n: nat, k: nat, line: int, rest: int)
    requires
        whole_tiles(n, k),
        0 <= line < k as int / 64,
        0 <= rest < 8 * n,
    ensures
        0 <= line * (8 * n) + rest,
        (line * (8 * n) + rest) * 8 + 8 <= n * k,
{
    lemma_whole(n, k);
    let lines = k as int / 64;
    lemma_block(line as nat, lines as nat, 8 * n);
    lemma_mul_nonnegative(line, 8 * n as int);
}

/// Where word `w` of a tile comes from in the tile: its row, and its first column.
fn in_tile(w: u64) -> (r: (u64, u64))
    requires
        w < 512,
    ensures
        r.0 == tile_row(w as int),
        r.1 == tile_column(w as int),
        r.0 < 64,
        r.1 <= 44,
{
    proof {
        lemma_in_tile(w as int, 0);
        reveal(tile_row);
        reveal(tile_column);
    }
    (w / 128 * 16 + w % 2 * 8 + w % 128 / 16, w % 4 / 2 * 32 + w % 16 / 4 * 4)
}

/// All eight codes of stored word `word` come from the 20 numbers that start at `row_from * k +
/// column_from`. That start is a multiple of 4, and all 20 numbers lie in the matrix.
proof fn lemma_word_first(n: nat, k: nat, word: int)
    requires
        whole_tiles(n, k),
        0 <= word,
        word * 8 < n * k,
    ensures
        ({
            let first = row_from(n, word) * k + column_from(n, word);
            &&& first % 4 == 0 && first + 20 <= n * k
            &&& 0 <= row_from(n, word) * k <= first
            &&& forall|at: int|
                0 <= at < 8 ==> #[trigger] size_from(n, k, word * 8 + at) == first + size_step(at)
            &&& forall|at: int|
                0 <= at < 8 ==> #[trigger] sign_from(n, k, word * 8 + at) == first + sign_step(at)
        }),
{
    lemma_word_inside(n, k, word);
    lemma_digits_of(n, k, word);
    lemma_in_tile(word % 512, 0);
    lemma_row_starts(row_from(n, word), n as int, k as int);
    assert forall|at: int| 0 <= at < 8 implies (#[trigger] (word * 8 + at)) / 8 == word && (word * 8
        + at) % 8 == at by {}
}

/// If a word whose number is a multiple of sixteen lies in the matrix, so do the fifteen after it.
pub proof fn lemma_sixteen_inside(n: nat, k: nat, word: int)
    requires
        whole_tiles(n, k),
        word % 16 == 0,
        word * 8 < n * k,
    ensures
        (word + 16) * 8 <= n * k,
{
    let (line, tiles) = (k as int / 64, n as int / 64);
    lemma_whole(n, k);
    lemma_scaled(line, tiles, 512);
    assert(8 * n == 512 * tiles);
    assert(n * k == 4096 * (line * tiles));
    lemma_multiple_has_room(word, 16, 32 * (line * tiles));
}

/// How many codes the row of word `j` of sixteen begins after the upper row of the sixteen.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the function that writes it
pub open spec fn under(k: nat, j: int) -> int {
    if j % 2 == 0 {
        0
    } else {
        8 * k as int
    }
}

/// **Sixteen stored words that begin at a multiple of sixteen come from two rows of the matrix**,
/// eight rows apart, and from the same 64 columns of each. Even words come from the upper row, odd
/// words from the lower one.
pub proof fn lemma_sixteen(n: nat, k: nat, word: int, j: int)
    requires
        whole_tiles(n, k),
        0 <= word,
        word % 16 == 0,
        word * 8 < n * k,
        0 <= j < 16,
    ensures
        ({
            let first = row_from(n, word) * k + column_from(n, word) + under(k, j) + (j % 4 / 2 * 32
                + j / 4 * 4);
            &&& first % 4 == 0 && first + 20 <= n * k
            &&& forall|at: int|
                0 <= at < 8 ==> #[trigger] size_from(n, k, (word + j) * 8 + at) == first
                    + size_step(at)
            &&& forall|at: int|
                0 <= at < 8 ==> #[trigger] sign_from(n, k, (word + j) * 8 + at) == first
                    + sign_step(at)
        }),
{
    hide(size_from);
    hide(sign_from);
    hide(row_from);
    hide(column_from);
    hide(whole_tiles);
    lemma_sixteen_inside(n, k, word);
    lemma_word_first(n, k, word + j);
    lemma_sixteen_rows(n, k, word, j);
    let row = row_from(n, word);
    if j % 2 == 1 {
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(k as int, row, 8);
    }
}

/// The row and the first column of word `j` of the sixteen.
proof fn lemma_sixteen_rows(n: nat, k: nat, word: int, j: int)
    requires
        whole_tiles(n, k),
        0 <= word,
        word % 16 == 0,
        0 <= j < 16,
    ensures
        row_from(n, word + j) == row_from(n, word) + j % 2 * 8,
        column_from(n, word + j) == column_from(n, word) + (j % 4 / 2 * 32 + j / 4 * 4),
{
    lemma_sixteen_digits(word, n as int / 64, j);
    assert(8 * n == 512 * (n as int / 64));
    lemma_tile_sixteen(word % 512, j);
}

/// Sixteen words that begin at a multiple of sixteen lie in one tile.
proof fn lemma_sixteen_digits(word: int, tiles: int, j: int)
    requires
        0 <= word,
        word % 16 == 0,
        1 <= tiles,
        0 <= j < 16,
    ensures
        (word + j) / (512 * tiles) == word / (512 * tiles),
        (word + j) % (512 * tiles) / 512 == word % (512 * tiles) / 512,
        (word + j) % 512 == word % 512 + j,
        word % 512 % 16 == 0,
{
    let m = 512 * tiles;
    let (q, r) = (word / m, word % m);
    lemma_fundamental_div_mod(word, m);
    lemma_mod_bound(word, m);
    lemma_scaled(q, tiles, 512);
    lemma_mul_is_commutative(m, q);
    lemma_sixteen_rest(q * tiles, r, tiles, j);
    lemma_fundamental_div_mod_converse(word + j, m, q, r + j);
}

/// The same for the remainder `r` of `512 a + r`, below `512 tiles`.
proof fn lemma_sixteen_rest(a: int, r: int, tiles: int, j: int)
    requires
        0 <= r < 512 * tiles,
        (512 * a + r) % 16 == 0,
        0 <= j < 16,
    ensures
        r + j < 512 * tiles,
        (r + j) / 512 == r / 512,
        (512 * a + r + j) % 512 == (512 * a + r) % 512 + j,
        (512 * a + r) % 512 % 16 == 0,
{
    let word = 512 * a + r;
    lemma_mod_of_mod(word, 512, 16);
    lemma_mod_bound(word, 512);
    lemma_multiple_has_room(word % 512, 16, 32);
    lemma_add_in_block(word, j, 512);
    // `r` has the same remainders as `word`, by 512 and by 16.
    lemma_mod_multiples_vanish(a, r, 512);
    lemma_add_in_block(r, j, 512);
    lemma_mod_multiples_vanish(32 * a, r, 16);
    lemma_multiple_has_room(r, 16, 32 * tiles);
}

/// Sixteen words of a tile come from two of its rows.
proof fn lemma_tile_sixteen(w: int, j: int)
    requires
        0 <= w < 512,
        w % 16 == 0,
        0 <= j < 16,
    ensures
        tile_row(w + j) == tile_row(w) + j % 2 * 8,
        tile_column(w) == 0,
        tile_column(w + j) == j % 4 / 2 * 32 + j / 4 * 4,
{
    reveal(tile_row);
    reveal(tile_column);
    let (v, i) = (w as u32, j as u32);
    assert({
        let u = add(v, i);
        &&& add(add(mul(u / 128, 16), mul(u % 2, 8)), u % 128 / 16) == add(
            add(add(mul(v / 128, 16), mul(v % 2, 8)), v % 128 / 16),
            mul(i % 2, 8),
        )
        &&& add(mul(v % 4 / 2, 32), mul(v % 16 / 4, 4)) == 0
        &&& add(mul(u % 4 / 2, 32), mul(u % 16 / 4, 4)) == add(mul(i % 4 / 2, 32), mul(i / 4, 4))
    }) by (bit_vector)
        requires
            v < 512,
            v % 16 == 0,
            i < 16,
    ;
}

/// The upper of the two rows that a group of sixteen words comes from, where the group is number
/// `h` of its column of tiles.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the function that writes it
pub open spec fn upper_row(h: int) -> int {
    16 * h / 512 * 64 + tile_row(16 * h % 512)
}

/// `upper_row`, executable.
pub fn upper_row_of(h: u64) -> (r: u64)
    requires
        h < 0x0800_0000_0000_0000,
    ensures
        r == upper_row(h as int),
{
    16 * h / 512 * 64 + in_tile(16 * h % 512).0
}

/// A matrix has 128 codes for each group of sixteen words, and `n / 2` such groups for every 64
/// columns.
pub proof fn lemma_sixteens(n: nat, k: nat)
    requires
        whole_tiles(n, k),
    ensures
        n * k == 128 * (k as int / 64 * (n as int / 2)),
        n as int / 2 >= 32,
{
    lemma_whole(n, k);
    lemma_scaled(k as int / 64, n as int / 2, 16);
    assert(8 * n == 16 * (n as int / 2));
}

/// **Where group `h` of sixteen words in column of tiles `c` comes from.** Its number in the whole
/// matrix is `c * (n / 2) + h`.
pub proof fn lemma_sixteen_at(n: nat, k: nat, c: int, h: int)
    requires
        whole_tiles(n, k),
        0 <= c < k as int / 64,
        0 <= h < n as int / 2,
    ensures
        ({
            let q = c * (n as int / 2) + h;
            &&& 0 <= q && 128 * q + 128 <= n * k
            &&& row_from(n, 16 * q) == upper_row(h) && column_from(n, 16 * q) == 64 * c
            &&& 0 <= upper_row(h) * k && upper_row(h) * k % 4 == 0
            &&& upper_row(h) * k + 64 * c + 8 * k + 64 <= n * k && 64 * c + 64 <= k
        }),
{
    hide(whole_tiles);
    hide(upper_row);
    hide(row_from);
    hide(column_from);
    lemma_sixteen_number(n, k, c, h);
    lemma_sixteen_place(n, k, c, h);
    lemma_upper_row(n, k, h);
}

/// Group `c * (n / 2) + h` of sixteen words lies in the matrix.
proof fn lemma_sixteen_number(n: nat, k: nat, c: int, h: int)
    requires
        whole_tiles(n, k),
        0 <= c < k as int / 64,
        0 <= h < n as int / 2,
    ensures
        0 <= c * (n as int / 2) + h,
        128 * (c * (n as int / 2) + h) + 128 <= n * k,
{
    let (m, lines) = (n as int / 2, k as int / 64);
    lemma_sixteens(n, k);
    lemma_digits(c as nat, lines as nat, h as nat, m as nat);
    lemma_mul_nonnegative(c, m);
}

/// The first word of that group is word `16 h` of its column of tiles.
proof fn lemma_sixteen_word(n: nat, c: int, h: int)
    requires
        n % 64 == 0,
        0 <= c,
        0 <= h < n as int / 2,
    ensures
        ({
            let word = 16 * (c * (n as int / 2) + h);
            &&& word / (8 * n as int) == c && word % (8 * n as int) == 16 * h
            &&& word % 512 == 16 * h % 512
        }),
{
    let m = n as int / 2;
    let word = 16 * (c * m + h);
    lemma_scaled(c, m, 16);
    assert(8 * n == 16 * m);
    lemma_split_digits(c as nat, (16 * h) as nat, (8 * n) as nat);
    lemma_mod_of_mod(word, 8 * n as int, 512);
}

/// The row and the first column of that group.
proof fn lemma_sixteen_place(n: nat, k: nat, c: int, h: int)
    requires
        whole_tiles(n, k),
        0 <= c,
        0 <= h < n as int / 2,
    ensures
        row_from(n, 16 * (c * (n as int / 2) + h)) == upper_row(h),
        column_from(n, 16 * (c * (n as int / 2) + h)) == 64 * c,
{
    lemma_sixteen_word(n, c, h);
    lemma_tile_sixteen(16 * h % 512, 0);
}

/// Both rows of pair `h` lie in the matrix.
proof fn lemma_upper_row(n: nat, k: nat, h: int)
    requires
        whole_tiles(n, k),
        0 <= h < n as int / 2,
    ensures
        0 <= upper_row(h) * k,
        upper_row(h) * k % 4 == 0,
        upper_row(h) * k + 9 * k <= n * k,
{
    hide(upper_row);
    lemma_lower_row(h, n as int);
    let r = upper_row(h);
    lemma_row_starts(r, n as int, k as int);
    lemma_row_starts(r + 8, n as int, k as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(k as int, r, 8);
}

/// The lower of the two rows is a row of the matrix.
proof fn lemma_lower_row(h: int, n: int)
    requires
        n % 64 == 0,
        0 <= h < n / 2,
    ensures
        0 <= upper_row(h),
        upper_row(h) + 8 < n,
{
    let w = 16 * h % 512;
    lemma_tile_sixteen(w, 1);
    lemma_in_tile(w, 0);
    lemma_in_tile(w + 1, 0);
    assert(16 * h / 512 < n / 64);
}

/// Row `r` of `n` rows of `k` numbers, where `k` is a multiple of 64, starts at a multiple of 4 and
/// ends inside the matrix.
proof fn lemma_row_starts(r: int, n: int, k: int)
    requires
        0 <= r < n,
        k >= 1,
        k % 64 == 0,
    ensures
        r * k >= 0,
        r * k % 4 == 0,
        r * k + k <= n * k,
{
    let tiles = k / 64;
    assert(k == 64 * tiles);
    lemma_scaled(r, tiles, 64);
    lemma_block(r as nat, n as nat, k as nat);
    lemma_mul_nonnegative(r, k);
}

} // verus!
