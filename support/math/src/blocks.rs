//! **Blocks of `k` places, of which each keeps one row.** Block `i` is the places
//! `k * i .. k * i + k`, counted from place 0, and its last place, `closing_place(k, i)`, closes
//! it. A packed page keeps one row for each block, so a page of `k * r` places has `r` rows. A row
//! of a packed page and the place that closes its block are therefore in the same page, and each
//! determines the other.
//!
//! With `k == 1` each place is its own block.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_div_is_ordered, lemma_div_pos_is_pos, lemma_fundamental_div_mod,
    lemma_fundamental_div_mod_converse, lemma_mod_bound,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add, lemma_mul_is_distributive_sub, lemma_mul_nonnegative,
    lemma_mul_strict_inequality, lemma_mul_strictly_positive, lemma_mul_unary_negation,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::extended_item;
use vstd::prelude::*;

verus! {

/// The place that closes block `i` of `k` places.
// verus-lint: allow(no-new-open-spec): one sum, which every use computes with
pub open spec fn closing_place(k: int, i: int) -> int {
    k * i + k - 1
}

/// Block `i` ends where block `i + 1` starts.
proof fn lemma_next_block(k: int, i: int)
    ensures
        k * (i + 1) == k * i + k,
{
    lemma_mul_is_distributive_add(k, i, 1);
}

/// **The page of a block, and its row there**: the place that closes block `i` lies in page
/// `i / r`, where it closes the page's block `i % r`.
pub proof fn lemma_place_page(k: int, r: int, i: int)
    requires
        1 <= k && 1 <= r && 0 <= i,
    ensures
        0 < k * r,
        closing_place(k, i) / (k * r) == i / r,
        closing_place(k, i) % (k * r) == closing_place(k, i % r),
        0 <= i % r < r,
{
    let (q, m) = (i / r, i % r);
    lemma_fundamental_div_mod(i, r);
    lemma_mod_bound(i, r);
    // k * i == (k * r) * q + k * m
    lemma_mul_is_distributive_add(k, r * q, m);
    lemma_mul_is_associative(k, r, q);
    lemma_mul_is_commutative(k * r, q);
    // The place in the page is below k * r.
    lemma_next_block(k, m);
    lemma_mul_inequality(m + 1, r, k);
    lemma_mul_is_commutative(m + 1, k);
    lemma_mul_is_commutative(r, k);
    lemma_mul_inequality(0, m, k);
    lemma_mul_is_commutative(m, k);
    lemma_fundamental_div_mod_converse(closing_place(k, i), k * r, q, closing_place(k, m));
}

/// **A packed row and the cell of its closing place**: when block `i` is kept in page `g` of a
/// pool, its row is row `r * g + i % r` of the pool, and the cell of page `g` that holds the
/// block's closing place closes that block of the pool.
pub proof fn lemma_place_cell(k: int, r: int, i: int, g: int)
    requires
        1 <= k && 1 <= r && 0 <= i,
    ensures
        (k * r) * g + closing_place(k, i) % (k * r) == closing_place(k, r * g + i % r),
{
    lemma_place_page(k, r, i);
    lemma_mul_is_distributive_add(k, r * g, i % r);
    lemma_mul_is_associative(k, r, g);
}

/// **A block whose closing place lies in a pool is in one of the pool's pages**: the block is row
/// `at.1` of page `at.0`, and the pool has `np` pages of `k * r` places.
pub proof fn lemma_block_in_pool(k: int, r: int, np: int, at: (int, int))
    requires
        1 <= k && 0 < r && 0 <= at.0 && 0 <= at.1 < r,
        closing_place(k, r * at.0 + at.1) < k * r * np,
    ensures
        at.0 < np && 0 <= r * at.0 + at.1 < r * np,
{
    let (g, i) = (at.0, r * at.0 + at.1);
    lemma_mul_inequality(0, g, r);
    lemma_mul_is_commutative(g, r);
    lemma_mul_is_associative(k, r, np);
    if np <= g {
        lemma_mul_inequality(np, g, r);
        lemma_mul_is_commutative(np, r);
        lemma_mul_is_commutative(g, r);
        lemma_mul_inequality(r * np, i, k);
        lemma_mul_is_commutative(k, r * np);
        lemma_mul_is_commutative(k, i);
    }
    lemma_mul_inequality(g + 1, np, r);
    lemma_mul_is_commutative(g + 1, r);
    lemma_mul_is_commutative(np, r);
    lemma_mul_is_distributive_add(r, g, 1);
}

/// **Two blocks have one closing place only if they are one block.**
pub proof fn lemma_place_once(k: int, i: int, j: int)
    requires
        1 <= k,
        closing_place(k, i) == closing_place(k, j),
    ensures
        i == j,
{
    if i < j {
        lemma_mul_strict_inequality(i, j, k);
    }
    if j < i {
        lemma_mul_strict_inequality(j, i, k);
    }
    lemma_mul_is_commutative(i, k);
    lemma_mul_is_commutative(j, k);
}

/// **How many blocks are closed**: the closing place of block `i` is among the first `n` places
/// exactly when `i` is below `n / k`.
pub proof fn lemma_closed_below(k: int, n: int, i: int)
    requires
        1 <= k && 0 <= n,
    ensures
        closing_place(k, i) < n <==> i < n / k,
{
    let q = n / k;
    lemma_fundamental_div_mod(n, k);
    lemma_mod_bound(n, k);
    lemma_next_block(k, i);
    if i < q {
        lemma_mul_inequality(i + 1, q, k);
        lemma_mul_is_commutative(i + 1, k);
    } else {
        lemma_mul_inequality(q, i, k);
        lemma_mul_is_commutative(i, k);
    }
    lemma_mul_is_commutative(q, k);
}

/// **If `c` whole blocks fit in `n` places and `c + 1` do not, `c` is the number of closed
/// blocks.** So these two bounds on `c` determine it.
pub proof fn lemma_closed_count(k: int, n: int, c: int)
    requires
        1 <= k,
        k * c <= n < k * c + k,
    ensures
        c == n / k,
{
    lemma_mul_is_commutative(k, c);
    lemma_fundamental_div_mod_converse(n, k, c, n - k * c);
}

/// How many whole blocks of `k` places `m` places have. There are none where `m` is below 0, as
/// where a window begins behind the places that are kept.
// verus-lint: allow(no-new-open-spec): one quotient, not below 0
pub open spec fn held_members(k: int, m: int) -> int {
    if m <= 0 {
        0
    } else {
        m / k
    }
}

/// **Two bounds say how many whole blocks there are**: `h` of them, in `m` places.
pub proof fn lemma_held_count(k: int, m: int, h: int)
    requires
        k >= 1 && h >= 0,
        m < k * h + k,
        h >= 1 ==> k * h <= m,
    ensures
        h == held_members(k, m),
{
    if h == 0 {
        lemma_mul_basics(k);
        assert(k * h == 0);
        if m > 0 {
            lemma_closed_count(k, m, h);
        }
    } else {
        lemma_mul_strictly_positive(k, h);
        lemma_closed_count(k, m, h);
    }
}

/// **Where the place that closes block `j` lies, of `m` places, the first `had` of them kept**: it
/// is among the kept ones exactly when block `j` is one of theirs, and their blocks are among all.
pub proof fn lemma_held_in_read(k: int, had: int, m: int, j: int)
    requires
        k >= 1 && had < m && m >= 1 && j >= 0,
    ensures
        0 <= held_members(k, had) <= m / k,
        closing_place(k, j) >= 0,
        j < m / k <==> closing_place(k, j) < m,
        j < held_members(k, had) <==> closing_place(k, j) < had,
{
    lemma_mul_nonnegative(k, j);
    lemma_div_pos_is_pos(m, k);
    lemma_closed_below(k, m, j);
    if had > 0 {
        lemma_div_pos_is_pos(had, k);
        lemma_div_is_ordered(had, m, k);
        lemma_closed_below(k, had, j);
    }
}

/// **The item of member `j` of `n`, counted back from the last by `k`, closes block `j`** of those
/// that begin at item `base`, where the last member is of the item that closes block `n - 1`.
pub proof fn lemma_item_of_member(base: int, k: nat, n: int, j: int)
    ensures
        extended_item(base + k * n - 1, k, n, j) == base + closing_place(k as int, j),
{
    let i = n - 1 - j;
    lemma_mul_is_distributive_sub(k as int, n, i);
    lemma_mul_is_distributive_add(k as int, j, 1);
    assert(n - i == j + 1);
    assert(k * n - k * i == k * j + k);
}

/// **Later blocks close at later places.**
pub proof fn lemma_place_order(k: int, i: int, j: int)
    requires
        1 <= k,
    ensures
        i < j <==> closing_place(k, i) < closing_place(k, j),
        i <= j <==> closing_place(k, i) <= closing_place(k, j),
{
    if i < j {
        lemma_mul_strict_inequality(i, j, k);
    } else if j < i {
        lemma_mul_strict_inequality(j, i, k);
    }
    lemma_mul_is_commutative(k, i);
    lemma_mul_is_commutative(k, j);
}

/// **A place that closes block `c` of its page closes a block `i` of all places**, and that block
/// is row `c` of its page. The converse of `lemma_place_page`.
pub proof fn lemma_place_in_page(k: int, r: int, x: int, c: int) -> (i: int)
    requires
        1 <= k && 1 <= r && 0 <= x,
        x % (k * r) == closing_place(k, c),
    ensures
        0 <= i && x == closing_place(k, i),
        i / r == x / (k * r) && i % r == c && 0 <= c < r,
{
    lemma_mul_strict_inequality(0, r, k);
    lemma_mul_is_commutative(r, k);
    let q = x / (k * r);
    lemma_fundamental_div_mod(x, k * r);
    lemma_mod_bound(x, k * r);
    // `c` is a row of the page, since its closing place lies in the page.
    lemma_place_order(k, -1, c);
    lemma_place_order(k, c, r);
    lemma_mul_is_commutative(k, -1);
    assert(closing_place(k, -1) == -1);
    assert(closing_place(k, c) < closing_place(k, r));
    assert(0 <= q) by {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(x, k * r);
    }
    let i = r * q + c;
    lemma_mul_is_distributive_add(k, r * q, c);
    lemma_mul_is_associative(k, r, q);
    lemma_mul_inequality(0, q, r);
    lemma_mul_is_commutative(q, r);
    lemma_fundamental_div_mod_converse(i, r, q, c);
    i
}

/// A page that has places has at least one row.
pub proof fn lemma_rows_of_page(k: int, r: int)
    requires
        1 <= k && 0 < k * r,
    ensures
        0 < r,
{
    if r <= 0 {
        lemma_mul_inequality(r, 0, k);
        lemma_mul_is_commutative(k, r);
    }
}

/// **In a page list that leaves out the first `first` pages**, the page of a block is found `first`
/// entries earlier. The block lies after those pages exactly when its closing place does.
pub proof fn lemma_block_after_first(k: int, r: int, first: int, i: int)
    requires
        1 <= k && 0 < r && 0 <= first,
    ensures
        (i - r * first) / r == i / r - first,
        r * first <= i <==> first <= i / r,
        r * first <= i <==> (k * r) * first <= closing_place(k, i),
{
    crate::index::lemma_index_after_first(i, first as nat, r);
    lemma_mul_is_commutative(r, first);
    lemma_mul_is_associative(k, r, first);
    lemma_next_block(k, r * first - 1);
    lemma_place_order(k, r * first - 1, i);
}

/// **The quotient**: the multiple of `k` that is at least `y + 1` and at most `y + k` is
/// `k * (y / k + 1)`, and there is no other.
pub proof fn lemma_block_quotient(k: int, y: int, z: int)
    requires
        1 <= k,
    ensures
        y + 1 <= k * z <= y + k <==> z == y / k + 1,
{
    let q = y / k + 1;
    lemma_fundamental_div_mod(y, k);
    lemma_mod_bound(y, k);
    lemma_mul_is_distributive_add(k, y / k, 1);
    lemma_mul_is_commutative(k, z);
    lemma_mul_is_commutative(k, q);
    if z < q {
        lemma_mul_inequality(z + 1, q, k);
        lemma_mul_is_distributive_add(k, z, 1);
        lemma_mul_is_commutative(k, z + 1);
    }
    if q < z {
        lemma_mul_inequality(q + 1, z, k);
        lemma_mul_is_distributive_add(k, q, 1);
        lemma_mul_is_commutative(k, q + 1);
    }
}

/// For a slot `y` of a pool of `c` pages, or -1 for no slot, `y / k + 1` is in `0 ..= r * c`: 0 for
/// -1, and one more than the slot's block otherwise.
pub proof fn lemma_block_quotient_in(k: int, r: int, c: int, y: int)
    requires
        1 <= k && 0 <= r && 0 <= c,
        -1 <= y && (y >= 0 ==> y < k * r * c),
    ensures
        0 <= y / k + 1 <= r * c,
{
    let q = y / k + 1;
    lemma_block_quotient(k, y, q);
    lemma_mul_is_associative(k, r, c);
    lemma_mul_nonnegative(r, c);
    if q < 0 {
        lemma_mul_inequality(q + 1, 0, k);
        lemma_mul_is_commutative(k, q + 1);
        lemma_mul_is_distributive_add(k, q, 1);
    }
    if r * c < q {
        lemma_mul_inequality(r * c + 1, q, k);
        lemma_mul_is_commutative(k, q);
        lemma_mul_is_commutative(k, r * c + 1);
        lemma_mul_is_distributive_add(k, r * c, 1);
    }
}

/// Row `v` of page `p` of a request's page list, after its first `y` pages have left the list, in
/// positions: a row stands for `n` positions and a page has `r` rows, so `n r` positions. With
/// `n - 1` added, both sides are the row's closing position.
pub proof fn lemma_row_places(n: int, r: int, p: int, v: int, y: int)
    ensures
        n * (r * p + v + r * y) == n * r * p + n * v + n * r * y,
{
    lemma_mul_is_distributive_add(n, r * p + v, r * y);
    lemma_mul_is_distributive_add(n, r * p, v);
    lemma_mul_is_associative(n, r, p);
    lemma_mul_is_associative(n, r, y);
}

/// The closing position of row `v` of a page lies in the page, which has `n r` positions.
pub proof fn lemma_place_below(n: int, r: int, v: int)
    requires
        1 <= n && 0 <= v < r,
    ensures
        0 <= closing_place(n, v) < n * r,
{
    lemma_mul_nonnegative(n, v);
    lemma_mul_inequality(v + 1, r, n);
    lemma_mul_is_commutative(n, v + 1);
    lemma_mul_is_commutative(n, r);
    lemma_mul_is_distributive_add(n, v, 1);
}

/// Two rows whose closing positions differ are different rows. A page has `r` rows and `n r`
/// positions.
pub proof fn lemma_closing_rows_differ(n: int, r: int, w: (int, int), o: (int, int))
    requires
        closing_place(n, r * w.0 + w.1) != closing_place(n, o.1) + n * r * o.0,
    ensures
        r * w.0 + w.1 != o.1 + r * o.0,
{
    lemma_mul_is_distributive_add(n, o.1, r * o.0);
    lemma_mul_is_associative(n, r, o.0);
}

/// `z (p + y)` multiplied out, and the products of `-z`, which is how the guards of a slot are
/// written.
pub proof fn lemma_page_terms(z: int, p: int, y: int)
    ensures
        z * (p + y) == z * p + z * y,
        (-z) * p == -(z * p) && (-z) * y == -(z * y),
{
    lemma_mul_is_distributive_add(z, p, y);
    lemma_mul_unary_negation(z, p);
    lemma_mul_unary_negation(z, y);
}

/// The terms of `s * (n - (k * p + i))` for a sign `s`, as a guard writes them: `s == 1` negates
/// `k * p` and `i`, and `s == -1` negates `n`.
pub proof fn lemma_by_sign(s: int, k: int, p: int, i: int, n: int)
    requires
        s == 1 || s == -1,
    ensures
        s == 1 ==> (-s * k) * p == -(k * p) && (-s) * i == -i && s * n == n,
        s == -1 ==> (-s * k) * p == k * p && (-s) * i == i && s * n == -n,
{
    if s == 1 {
        assert((-s * k) * p == -(k * p) && (-s) * i == -i && s * n == n) by (nonlinear_arith)
            requires
                s == 1,
        ;
    } else {
        assert((-s * k) * p == k * p && (-s) * i == i && s * n == -n) by (nonlinear_arith)
            requires
                s == -1,
        ;
    }
}

} // verus!
