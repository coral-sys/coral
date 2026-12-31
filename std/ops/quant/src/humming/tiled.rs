//! **FP4 matrices laid out in tiles, as an operator** ([`Fp4Tiles`]), and the value of a number in
//! such a matrix (`tiled_at`). The positions are those of [`crate::humming::tiles`].
//! `lemma_tiled_at`: laying the codes out in tiles changes no number, so a product may read either
//! form.
#[cfg(verus_keep_ghost)]
use crate::humming::card_scales::{lemma_stored_scale, scale_at, scales_of};
#[cfg(verus_keep_ghost)]
use crate::experts::{fp4_code, fp4_value, scale_powers};
#[cfg(verus_keep_ghost)]
use crate::humming::tiles::*;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse, lemma_mod_bound},
    mul::{
        lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// `coral/fp4-tiles`. Words: rows, columns, all, from, count. Input: the bytes of `all` matrices of
/// `rows` rows of `columns` FP4 codes, one matrix after another, two codes a byte, the low half
/// first. The result is the bytes of the matrices `from .. from + count`, each with its codes laid
/// out in tiles ([`crate::humming::tiles`]): the size of a code and its sign are in two different
/// places, and a minus zero becomes zero.
pub struct Fp4Tiles;

/// Stored code `p` of the matrices from number `from` on, laid out in tiles.
// verus-lint: allow(no-new-open-spec): the meaning of one stored code
pub open spec fn stored_code(bytes: Tensor, n: nat, k: nat, from: int, p: int) -> int {
    let (m, q) = ((p / (n * k) as int + from) * (n * k), p % (n * k) as int);
    joined_code(fp4_code(bytes, m + size_from(n, k, q)), fp4_code(bytes, m + sign_from(n, k, q)))
}

/// The first `len` bytes of the matrices from number `from` on, laid out in tiles.
// verus-lint: allow(no-new-open-spec): the meaning of the operator's result
pub open spec fn tiles_of(bytes: Tensor, n: nat, k: nat, from: int, len: nat) -> Tensor {
    Seq::new(
        len,
        |y: int|
            (stored_code(bytes, n, k, from, 2 * y) + 16 * stored_code(
                bytes,
                n,
                k,
                from,
                2 * y + 1,
            )) as real,
    )
}

/// There is one input, of the length that the words give.
#[verifier::opaque]
pub open spec fn tiles_fit(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    ins.len() == 1 && ins[0].len() == 1 && ins[0][0].len() == w[2] * (w[0] * w[1] / 2)
}

/// Number `(r, c)`, times its scale, of matrices of `n` rows of `columns` that are laid out in
/// tiles, one after another. The scales of a matrix are stored block after block, in the order of
/// [`crate::humming::card_scales`].
// verus-lint: allow(no-new-open-spec): the meaning of a stored FP4 number inside a product
pub open spec fn tiled_at(
    bytes: Tensor,
    scales: Tensor,
    n: nat,
    columns: nat,
    block: nat,
    r: int,
    c: int,
) -> real {
    let (m, i) = (r / n as int * (n * columns), r % n as int);
    let code = fp4_code(bytes, m + size_at(n, i, c)) % 8 + (if fp4_code(bytes, m + sign_at(n, i, c))
        >= 8 {
        8int
    } else {
        0
    });
    fp4_value(code) * scales[r / n as int * (n * (columns / block)) + scale_at(
        n,
        i,
        c / block as int,
    )]
}

/// A code of a file is one of sixteen.
pub proof fn lemma_code_range(bytes: Tensor, e: int)
    ensures
        0 <= fp4_code(bytes, e) < 16,
{
}

/// A stored code is one of sixteen. It has the size bits of one number, and a sign bit exactly if
/// the other number is below zero.
proof fn lemma_joined(a: int, b: int)
    requires
        0 <= a < 16,
    ensures
        0 <= joined_code(a, b) < 16,
        joined_code(a, b) % 8 == a % 8,
        joined_code(a, b) >= 8 <==> b > 8,
{
}

/// **The two halves of a byte of the tiled form** are its two stored codes.
pub proof fn lemma_stored(bytes: Tensor, n: nat, k: nat, from: int, len: nat, p: int)
    requires
        0 <= p < 2 * len,
    ensures
        fp4_code(tiles_of(bytes, n, k, from, len), p) == stored_code(bytes, n, k, from, p),
{
    let y = p / 2;
    let (a, b) = (stored_code(bytes, n, k, from, 2 * y), stored_code(bytes, n, k, from, 2 * y + 1));
    lemma_halves(bytes, n, k, from, 2 * y);
    lemma_halves(bytes, n, k, from, 2 * y + 1);
    let x = tiles_of(bytes, n, k, from, len)[y];
    assert(x == (a + 16 * b) as real);
    assert(x.floor() == a + 16 * b);
    assert((a + 16 * b) % 16 == a && (a + 16 * b) / 16 % 16 == b);
}

/// A stored code is one of sixteen.
proof fn lemma_halves(bytes: Tensor, n: nat, k: nat, from: int, p: int)
    ensures
        0 <= stored_code(bytes, n, k, from, p) < 16,
{
    let (m, q) = ((p / (n * k) as int + from) * (n * k), p % (n * k) as int);
    lemma_code_range(bytes, m + size_from(n, k, q));
    lemma_joined(fp4_code(bytes, m + size_from(n, k, q)), fp4_code(bytes, m + sign_from(n, k, q)));
}

/// Row `r` of `count` matrices of `n` rows is in matrix `r / n`, whose codes are among those of
/// all.
proof fn lemma_matrix_of(n: nat, k: nat, count: nat, r: int)
    requires
        n >= 1,
        n * k % 2 == 0,
        0 <= r < count * n,
    ensures
        0 <= (r / n as int) < count,
        0 <= (r % n as int) < n,
        r == r / n as int * n + r % n as int,
        0 <= r / n as int * (n * k),
        r / n as int * (n * k) + n * k <= 2 * (count * (n * k / 2)),
{
    let (codes, place) = ((n * k) as int, r / n as int);
    lemma_fundamental_div_mod(r, n as int);
    lemma_mod_bound(r, n as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(r, n as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(n as int, place);
    vstd::arithmetic::mul::lemma_mul_is_commutative(count as int, n as int);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(r, n as int, count as int);
    lemma_mul_nonnegative(place, codes);
    lemma_mul_inequality(place + 1, count as int, codes);
    lemma_mul_is_distributive_add_other_way(codes, place, 1);
    lemma_mul_is_associative(count as int, 2, codes / 2);
    vstd::arithmetic::mul::lemma_mul_is_commutative(count as int, 2);
    lemma_mul_is_associative(2, count as int, codes / 2);
}

/// **Stored code `q` of matrix `place`** is made from two codes of the file's matrix
/// `place + from`.
proof fn lemma_stored_in(bytes: Tensor, n: nat, k: nat, from: int, len: nat, place: int, q: int)
    requires
        0 <= q < n * k,
        0 <= place * (n * k),
        place * (n * k) + n * k <= 2 * len,
    ensures
        fp4_code(tiles_of(bytes, n, k, from, len), place * (n * k) + q) == joined_code(
            fp4_code(bytes, (place + from) * (n * k) + size_from(n, k, q)),
            fp4_code(bytes, (place + from) * (n * k) + sign_from(n, k, q)),
        ),
{
    lemma_fundamental_div_mod_converse(place * (n * k) + q, (n * k) as int, place, q);
    lemma_stored(bytes, n, k, from, len, place * (n * k) + q);
}

/// A number whose size is in one stored code and whose sign is in another, read from both, is the
/// file's number. Code 8, minus zero, is read as 0, which is the same number.
proof fn lemma_read_back(orig: int, a: int, b: int)
    requires
        0 <= orig < 16,
        0 <= b < 16,
    ensures
        fp4_value(
            joined_code(orig, a) % 8 + (if joined_code(b, orig) >= 8 {
                8int
            } else {
                0
            }),
        ) == fp4_value(orig),
{
    lemma_joined(orig, a);
    lemma_joined(b, orig);
    assert(fp4_value(8) == 0real && fp4_value(0) == 0real);
}

/// **Laying out the codes in tiles and the scales in their order changes no number**: number
/// `(r, c)` of the `run.1` matrices in the new form is number `(r, c)` of the file's matrices,
/// counted from matrix `run.0` on.
pub proof fn lemma_tiled_at(
    bytes: Tensor,
    scales: Tensor,
    sizes: (nat, nat, nat),
    run: (nat, nat),
    shift: nat,
    r: int,
    c: int,
)
    requires
        whole_tiles(sizes.0, sizes.1),
        sizes.2 >= 1 && sizes.1 % sizes.2 == 0,
        (run.0 + run.1) * (sizes.0 * (sizes.1 / sizes.2)) <= scales.len(),
        0 <= r < run.1 * sizes.0,
        0 <= c < sizes.1,
    ensures
        ({
            let ((n, k, block), (from, count)) = (sizes, run);
            let groups = k / block;
            let laid = scales_of(scales, n, groups, from as int, shift, count * (n * groups));
            tiled_at(
                tiles_of(bytes, n, k, from as int, (count * (n * k / 2)) as nat),
                scale_powers(laid, shift, shift),
                n,
                k,
                block,
                r,
                c,
            ) == fp4_value(fp4_code(bytes, (from * n + r) * k + c)) * scale_powers(
                scales,
                0,
                shift,
            )[(from * n + r) * groups + c / block as int]
        }),
{
    // Hidden: 334,963 with it, 391,769 without (dearest of four seeds).
    hide(size_at);
    hide(sign_at);
    hide(size_from);
    hide(sign_from);
    hide(joined_code);
    hide(fp4_code);
    hide(fp4_value);
    hide(tiles_of);
    hide(scales_of);
    hide(scale_powers);
    hide(scale_at);
    let ((n, k, block), (from, count)) = (sizes, run);
    let groups = k / block;
    let (codes, place, i) = ((n * k) as int, r / n as int, r % n as int);
    let len = (count * (n * k / 2)) as nat;
    let t = tiles_of(bytes, n, k, from as int, len);
    lemma_whole(n, k);
    lemma_matrix_of(n, k, count, r);
    lemma_at_from(n, k, i, c);
    let (a, b) = (size_at(n, i, c), sign_at(n, i, c));
    // The position of the number in the file.
    let e = (from * n + r) * k + c;
    assert(e == (place + from) * codes + (i * k + c)) by {
        lemma_mul_is_distributive_add_other_way(n as int, place, from as int);
        lemma_mul_is_distributive_add_other_way(k as int, (place + from) * n, i);
        lemma_mul_is_associative(place + from, n as int, k as int);
    }
    lemma_stored_in(bytes, n, k, from as int, len, place, a);
    lemma_stored_in(bytes, n, k, from as int, len, place, b);
    let base = (place + from) * codes;
    let (orig, x, y) = (
        fp4_code(bytes, e),
        fp4_code(bytes, base + sign_from(n, k, a)),
        fp4_code(bytes, base + size_from(n, k, b)),
    );
    lemma_code_range(bytes, e);
    lemma_code_range(bytes, base + size_from(n, k, b));
    assert(fp4_code(t, place * codes + a) == joined_code(orig, x));
    assert(fp4_code(t, place * codes + b) == joined_code(y, orig));
    lemma_read_back(orig, x, y);
    // Its scale: the same matrix, row and block.
    let h = c / block as int;
    assert(0 <= h < groups) by {
        lemma_fundamental_div_mod(k as int, block as int);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(c, block as int);
        vstd::arithmetic::div_mod::lemma_multiply_divide_lt(c, block as int, groups as int);
    }
    lemma_stored_scale(scales, (n, groups), run, shift, place, i, h);
    assert((place + from) * n + i == from * n + r) by {
        lemma_mul_is_distributive_add_other_way(n as int, place, from as int);
    }
}

/// A code in bytes that are all zero is zero.
proof fn lemma_zero_code(bytes: Tensor, e: int)
    requires
        0 <= e < 2 * bytes.len(),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] == 0real,
    ensures
        fp4_code(bytes, e) == 0,
{
    assert(bytes[e / 2] == 0real);
}

/// Entry `s` of the matrix that contains code `p`, both counted from matrix `from` on, is among the
/// codes of `from + count` matrices of `codes` each.
proof fn lemma_place_inside(p: int, codes: int, from: int, count: int, s: int)
    requires
        0 <= p < count * codes,
        0 <= s < codes,
        0 <= from,
    ensures
        0 <= (p / codes + from) * codes + s < (from + count) * codes,
{
    let place = p / codes + from;
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(p, codes);
    vstd::arithmetic::mul::lemma_mul_is_commutative(count, codes);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(p, codes, count);
    lemma_mul_nonnegative(place, codes);
    lemma_mul_inequality(place + 1, from + count, codes);
    lemma_mul_is_distributive_add_other_way(codes, place, 1);
}

/// A stored code made from bytes that are all zero is zero.
proof fn lemma_zero_stored(bytes: Tensor, n: nat, k: nat, from: int, count: int, p: int)
    requires
        whole_tiles(n, k),
        0 <= from,
        (from + count) * (n * k) <= 2 * bytes.len(),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] == 0real,
        0 <= p < count * (n * k),
    ensures
        stored_code(bytes, n, k, from, p) == 0,
{
    lemma_whole(n, k);
    let codes = (n * k) as int;
    let (m, q) = ((p / codes + from) * codes, p % codes);
    lemma_mod_bound(p, codes);
    lemma_from_inside(n, k, q);
    lemma_place_inside(p, codes, from, count, size_from(n, k, q));
    lemma_place_inside(p, codes, from, count, sign_from(n, k, q));
    lemma_zero_code(bytes, m + size_from(n, k, q));
    lemma_zero_code(bytes, m + sign_from(n, k, q));
}

/// Byte `y` of `count` matrices of `codes` codes holds two of them, codes `2 y` and `2 y + 1`.
proof fn lemma_codes_of_byte(y: int, codes: int, from: int, count: int, len: int)
    requires
        codes % 2 == 0,
        0 <= y < count * (codes / 2),
        (from + count) * (codes / 2) <= len,
    ensures
        0 <= 2 * y,
        2 * y + 1 < count * codes,
        (from + count) * codes <= 2 * len,
{
    lemma_scaled(count, codes / 2, 2);
    lemma_scaled(from + count, codes / 2, 2);
}

/// A byte of the tiled form made from bytes that are all zero is zero.
proof fn lemma_zero_byte(bytes: Tensor, n: nat, k: nat, from: nat, count: nat, y: int)
    requires
        whole_tiles(n, k),
        (from + count) * (n * k / 2) <= bytes.len(),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] == 0real,
        0 <= y < count * (n * k / 2),
    ensures
        tiles_of(bytes, n, k, from as int, (count * (n * k / 2)) as nat)[y] == 0real,
{
    lemma_whole(n, k);
    lemma_codes_of_byte(y, (n * k) as int, from as int, count as int, bytes.len() as int);
    lemma_zero_stored(bytes, n, k, from as int, count as int, 2 * y);
    lemma_zero_stored(bytes, n, k, from as int, count as int, 2 * y + 1);
}

/// Zeros laid out in tiles are zeros.
pub proof fn lemma_tiles_zero(bytes: Tensor, n: nat, k: nat, from: nat, count: nat)
    requires
        whole_tiles(n, k),
        (from + count) * (n * k / 2) <= bytes.len(),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] == 0real,
    ensures
        forall|y: int|
            0 <= y < count * (n * k / 2) ==> #[trigger] tiles_of(
                bytes,
                n,
                k,
                from as int,
                (count * (n * k / 2)) as nat,
            )[y] == 0real,
{
    assert forall|y: int| 0 <= y < count * (n * k / 2) implies #[trigger] tiles_of(
        bytes,
        n,
        k,
        from as int,
        (count * (n * k / 2)) as nat,
    )[y] == 0real by {
        lemma_zero_byte(bytes, n, k, from, count, y);
    }
}

impl Named for Fp4Tiles {
    open spec fn id() -> Seq<char> {
        "coral/fp4-tiles"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/fp4-tiles"
    }
}

impl OpSpec for Fp4Tiles {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x79,
            0x37,
            0x7b,
            0x7f,
            0x04,
            0x8c,
            0x01,
            0x65,
            0x63,
            0xbe,
            0x02,
            0xf2,
            0x94,
            0x25,
            0xdf,
            0xd5,
            0xb0,
            0xd8,
            0xc3,
            0x77,
            0xeb,
            0xd4,
            0xc1,
            0x49,
            0x17,
            0xe3,
            0x24,
            0x25,
            0x5e,
            0x8c,
            0xdb,
            0xc8,
        ]
    }

    /// The matrices consist of whole tiles, there is at least one, and they are among `all`.
    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 5 && whole_tiles(w[0], w[1]) && w[4] >= 1 && w[3] + w[4] <= w[2]
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if tiles_fit(w, ins) {
            Some(tiles_of(ins[0][0], w[0], w[1], w[3] as int, w[4] * (w[0] * w[1] / 2)))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let one = w[0].checked_mul(w[1])? / 2;
        if lens.len() != 1 || lens[0] != w[2].checked_mul(one)? {
            return None;
        }
        proof {
            reveal(tiles_fit);
            reveal(one_each);
            let ghost ins = seq![seq![Seq::new(lens@[0] as nat, |i: int| 0real)]];
            assert(one_each(ins, lens@));
            assert(Self::exact(attr_words(w@), ins) is Some);
        }
        w[4].checked_mul(one)
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[0] % 64 == 0 && w[1] % 64 == 0 && w[4] >= 1
            && w[4] <= w[2] && w[3] <= w[2] - w[4] {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
