//! **The scales of FP4 matrices in the order that the H100's FP4 product reads, as an operator**
//! ([`Fp4Scales`]). The scales are stored block after block, and those of a block in the order in
//! which eight lanes read the rows. Each byte is less by one number, the shift, so the product
//! counts its powers of two from a different base than the checkpoint. `lemma_stored_scale`: read
//! with that shift, each stored scale is the checkpoint's scale of the same row and block.
#[cfg(verus_keep_ghost)]
use crate::experts::{is_scale, scale_number, scale_powers, scales_ok};
use crate::experts::SCALES;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_mod_of_mod;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

/// `coral/fp4-scales`. Words: rows, groups, all, from, count, shift. Input: the scale bytes of
/// `all` matrices of `rows` rows with `groups` scales each, row after row, one matrix after
/// another. The result is the scale bytes of the matrices `from .. from + count`, each matrix in
/// the order of `scale_from` and each byte less by `shift` (`scale_less`).
///
/// A byte that is no scale (`is_scale`) gives 0, which is no scale either. So no later step can
/// take it for one, and zeros give zeros. Verified startup refuses a checkpoint with such a byte
/// before that, by the number format of the leaf.
pub struct Fp4Scales;

/// The row whose scale is at place `i` of a block, and also the place of row `i`: the same rule in
/// both directions.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn lane(i: int) -> int {
    i / 64 * 64 + i % 8 * 8 + i % 64 / 8
}

/// The place of the scale of row `r` and block `h` in a matrix of `n` rows.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn scale_at(n: nat, r: int, h: int) -> int {
    h * n + lane(r)
}

/// The place in the file of stored scale `q` of a matrix of `n` rows with `groups` scales each:
/// that of row `lane(q % n)` and block `q / n`.
// verus-lint: allow(no-new-open-spec): the order of a stored form, read by the law that says what it means
pub open spec fn scale_from(n: nat, groups: nat, q: int) -> int {
    lane(q % n as int) * groups + q / n as int
}

/// The scale `b` minus `shift`, or 0 for a byte that is no scale.
// verus-lint: allow(no-new-open-spec): the meaning of one stored scale
pub open spec fn scale_less(b: int, shift: nat) -> int {
    if is_scale(b, shift) {
        b - shift
    } else {
        0
    }
}

/// **A stored scale stands for the same number as the original one**, and is a scale exactly if the
/// original is.
pub proof fn lemma_less_more(b: int, shift: nat)
    ensures
        0 <= scale_less(b, shift) <= SCALES,
        scale_number(scale_less(b, shift), shift, shift) == scale_number(b, 0, shift),
        is_scale(scale_less(b, shift) + shift, shift) <==> is_scale(b, shift),
{
}

/// The stored byte at `y`, for the matrices from number `from` on.
// verus-lint: allow(no-new-open-spec): the meaning of one stored scale
pub open spec fn stored_scale(
    t: Tensor,
    n: nat,
    groups: nat,
    from: int,
    shift: nat,
    y: int,
) -> int {
    let one = (n * groups) as int;
    scale_less(t[(y / one + from) * one + scale_from(n, groups, y % one)].floor(), shift)
}

/// The first `len` stored bytes, for the matrices from number `from` on.
// verus-lint: allow(no-new-open-spec): the meaning of the operator's result
pub open spec fn scales_of(
    t: Tensor,
    n: nat,
    groups: nat,
    from: int,
    shift: nat,
    len: nat,
) -> Tensor {
    Seq::new(len, |y: int| stored_scale(t, n, groups, from, shift, y) as real)
}

/// The bytes of the matrices `from .. from + count`, as the checkpoint has them.
// verus-lint: allow(no-new-open-spec): the bytes of a part
pub open spec fn taken_scales(t: Tensor, one: nat, from: nat, count: nat) -> Tensor {
    t.subrange((from * one) as int, ((from + count) * one) as int)
}

/// There is one input, of the length that the words give.
#[verifier::opaque]
pub open spec fn card_scales_fit(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    ins.len() == 1 && ins[0].len() == 1 && ins[0][0].len() == w[2] * (w[0] * w[1])
}

/// The rule within the 64 rows of a tile. Opaque: its users need only that it is its own inverse,
/// not how it is computed.
#[verifier::opaque]
spec fn turned(at: int) -> int {
    at % 8 * 8 + at / 8
}

/// `turned` stays within the tile and is its own inverse.
proof fn lemma_turned(at: int)
    requires
        0 <= at < 64,
    ensures
        0 <= turned(at) < 64,
        turned(turned(at)) == at,
{
    reveal(turned);
    lemma_fundamental_div_mod(at, 8);
    lemma_fundamental_div_mod_converse(at % 8 * 8 + at / 8, 8, at % 8, at / 8);
}

/// `lane` within the tile that begins at row `64 * tile`.
proof fn lemma_lane_in(tile: int, at: int)
    requires
        0 <= at < 64,
    ensures
        lane(tile * 64 + at) == tile * 64 + turned(at),
{
    reveal(turned);
    let x = tile * 64 + at;
    lemma_fundamental_div_mod_converse(x, 64, tile, at);
    lemma_mod_of_mod(x, 64, 8);
}

/// `lane` stays within a block and is its own inverse.
pub proof fn lemma_lane(n: int, i: int)
    requires
        n % 64 == 0,
        0 <= i < n,
    ensures
        0 <= lane(i) < n,
        lane(lane(i)) == i,
{
    hide(lane);
    let (tile, at) = (i / 64, i % 64);
    assert(i == tile * 64 + at && 0 <= at < 64 && 0 <= tile && tile * 64 + 64 <= n);
    lemma_turned(at);
    lemma_lane_in(tile, at);
    lemma_lane_in(tile, turned(at));
}

/// **The scale of a row and block is stored where `scale_at` says, and `scale_from` leads back to
/// it.**
pub proof fn lemma_scale_back(n: nat, groups: nat, r: int, h: int)
    requires
        n % 64 == 0,
        0 <= r < n,
        0 <= h < groups,
    ensures
        0 <= scale_at(n, r, h) < n * groups,
        scale_from(n, groups, scale_at(n, r, h)) == r * groups + h,
        0 <= r * groups + h < n * groups,
{
    lemma_lane(n as int, r);
    let q = scale_at(n, r, h);
    lemma_fundamental_div_mod_converse(q, n as int, h, lane(r));
    lemma_mul_inequality(h + 1, groups as int, n as int);
    lemma_mul_is_distributive_add_other_way(n as int, h, 1);
    lemma_mul_is_commutative(groups as int, n as int);
    lemma_mul_nonnegative(h, n as int);
    lemma_mul_inequality(r + 1, n as int, groups as int);
    lemma_mul_is_distributive_add_other_way(groups as int, r, 1);
    lemma_mul_nonnegative(r, groups as int);
}

/// Every stored place comes from a scale of the same matrix.
pub proof fn lemma_scale_inside(n: nat, groups: nat, q: int)
    requires
        n >= 1,
        n % 64 == 0,
        0 <= q < n * groups,
    ensures
        0 <= scale_from(n, groups, q) < n * groups,
{
    let (g, i) = (q / n as int, q % n as int);
    lemma_mod_bound(q, n as int);
    lemma_div_pos_is_pos(q, n as int);
    lemma_multiply_divide_lt(q, n as int, groups as int);
    lemma_lane(n as int, i);
    lemma_scale_back(n, groups, lane(i), g);
}

/// Matrix `place + from` lies among those taken.
proof fn lemma_matrix_inside(one: nat, from: nat, count: nat, place: int, q: int)
    requires
        0 <= place < count,
        0 <= q < one,
    ensures
        0 <= place * one + q < count * one,
        from * one <= (place + from) * one + q < (from + count) * one,
        (place + from) * one + q - from * one == place * one + q,
{
    let m = one as int;
    lemma_mul_is_distributive_add_other_way(m, place, from as int);
    lemma_mul_is_distributive_add_other_way(m, from as int, count as int);
    lemma_mul_inequality(place + 1, count as int, m);
    lemma_mul_is_distributive_add_other_way(m, place, 1);
    lemma_mul_nonnegative(place, m);
}

/// **The scale of row `r` and block `h` of matrix `place`, read with `shift` where it is stored, is
/// the checkpoint's scale for the same row and block of matrix `place + from`.**
pub proof fn lemma_stored_scale(
    t: Tensor,
    sizes: (nat, nat),
    run: (nat, nat),
    shift: nat,
    place: int,
    r: int,
    h: int,
)
    requires
        sizes.0 % 64 == 0,
        0 <= place < run.1,
        0 <= r < sizes.0,
        0 <= h < sizes.1,
        (run.0 + run.1) * (sizes.0 * sizes.1) <= t.len(),
    ensures
        ({
            let ((n, groups), (from, count)) = (sizes, run);
            let one = n * groups;
            let y = place * one + scale_at(n, r, h);
            &&& 0 <= y < count * one
            &&& scale_powers(
                scales_of(t, n, groups, from as int, shift, count * one),
                shift,
                shift,
            )[y] == scale_powers(t, 0, shift)[((place + from) * n + r) * groups + h]
        }),
{
    let ((n, groups), (from, count)) = (sizes, run);
    let one = n * groups;
    let q = scale_at(n, r, h);
    lemma_scale_back(n, groups, r, h);
    lemma_matrix_inside(one, from, count, place, q);
    lemma_matrix_inside(one, from, count, place, r * groups + h);
    lemma_mul_nonnegative(from as int, one as int);
    let y = place * one + q;
    lemma_fundamental_div_mod_converse(y, one as int, place, q);
    let e = ((place + from) * n + r) * groups + h;
    assert(e == (place + from) * one + (r * groups + h)) by {
        lemma_mul_is_distributive_add_other_way(groups as int, (place + from) * n, r);
        lemma_mul_is_associative(place + from, n as int, groups as int);
    }
    let b = t[e].floor();
    let s = scales_of(t, n, groups, from as int, shift, count * one);
    assert(s[y] == scale_less(b, shift) as real);
    assert(s[y].floor() == scale_less(b, shift));
    lemma_less_more(b, shift);
}

/// **All stored bytes are scales if and only if all the bytes that were taken are.**
pub proof fn lemma_scales_taken_alike(
    t: Tensor,
    n: nat,
    groups: nat,
    from: nat,
    count: nat,
    shift: nat,
)
    requires
        n >= 1 && groups >= 1,
        n % 64 == 0,
        (from + count) * (n * groups) <= t.len(),
    ensures
        scales_ok(scales_of(t, n, groups, from as int, shift, count * (n * groups)), shift, shift)
            <==> scales_ok(taken_scales(t, n * groups, from, count), 0, shift),
{
    reveal(scales_ok);
    let one = n * groups;
    let (s, run) = (
        scales_of(t, n, groups, from as int, shift, count * one),
        taken_scales(t, one, from, count),
    );
    assert(one >= 1) by {
        vstd::arithmetic::mul::lemma_mul_strictly_positive(n as int, groups as int);
    }
    lemma_mul_is_distributive_add_other_way(one as int, from as int, count as int);
    lemma_mul_nonnegative(from as int, one as int);
    lemma_mul_nonnegative(count as int, one as int);
    assert(run.len() == count * one);
    if scales_ok(run, 0, shift) {
        assert forall|y: int| 0 <= y < s.len() implies is_scale(
            (#[trigger] s[y]).floor() + shift,
            shift,
        ) by {
            let (place, q) = (y / one as int, y % one as int);
            lemma_places(one, count, y);
            lemma_scale_inside(n, groups, q);
            let p = scale_from(n, groups, q);
            lemma_matrix_inside(one, from, count, place, p);
            let b = t[(place + from) * one + p].floor();
            assert(run[place * one + p] == t[(place + from) * one + p]);
            assert(is_scale(b, shift));
            assert(s[y] == scale_less(b, shift) as real);
            assert(s[y].floor() == scale_less(b, shift));
            lemma_less_more(b, shift);
        }
    }
    if scales_ok(s, shift, shift) {
        assert forall|e: int| 0 <= e < run.len() implies is_scale(
            (#[trigger] run[e]).floor() + 0,
            shift,
        ) by {
            let (place, p) = (e / one as int, e % one as int);
            lemma_places(one, count, e);
            let (r, h) = (p / groups as int, p % groups as int);
            lemma_places(groups, n, p);
            lemma_stored_scale_bytes(t, (n, groups), (from, count), shift, place, r, h);
        }
    }
}

/// Splits place `y` of `count` pieces of length `one` into its piece and its place in that piece.
proof fn lemma_places(one: nat, count: nat, y: int)
    requires
        one >= 1,
        0 <= y < count * one,
    ensures
        0 <= (y / one as int) < count,
        0 <= (y % one as int) < one,
        y == y / one as int * one + y % one as int,
{
    lemma_fundamental_div_mod(y, one as int);
    lemma_mod_bound(y, one as int);
    lemma_div_pos_is_pos(y, one as int);
    lemma_mul_is_commutative(count as int, one as int);
    lemma_multiply_divide_lt(y, one as int, count as int);
    lemma_mul_is_commutative(one as int, y / one as int);
}

/// The byte of row `r` and block `h` of matrix `place` is a scale where it is stored if and only if
/// it is one in the checkpoint.
proof fn lemma_stored_scale_bytes(
    t: Tensor,
    sizes: (nat, nat),
    run: (nat, nat),
    shift: nat,
    place: int,
    r: int,
    h: int,
)
    requires
        sizes.0 % 64 == 0,
        0 <= place < run.1,
        0 <= r < sizes.0,
        0 <= h < sizes.1,
        (run.0 + run.1) * (sizes.0 * sizes.1) <= t.len(),
    ensures
        ({
            let ((n, groups), (from, count)) = (sizes, run);
            let one = n * groups;
            let (y, e) = (place * one + scale_at(n, r, h), place * one + (r * groups + h));
            let s = scales_of(t, n, groups, from as int, shift, count * one);
            &&& 0 <= y < s.len() && 0 <= e < count * one
            &&& is_scale(s[y].floor() + shift, shift) <==> is_scale(
                taken_scales(t, one, from, count)[e].floor() + 0,
                shift,
            )
        }),
{
    let ((n, groups), (from, count)) = (sizes, run);
    let one = n * groups;
    let q = scale_at(n, r, h);
    lemma_scale_back(n, groups, r, h);
    lemma_matrix_inside(one, from, count, place, q);
    lemma_matrix_inside(one, from, count, place, r * groups + h);
    lemma_mul_nonnegative(from as int, one as int);
    lemma_fundamental_div_mod_converse(place * one + q, one as int, place, q);
    let b = t[(place + from) * one + (r * groups + h)].floor();
    let s = scales_of(t, n, groups, from as int, shift, count * one);
    assert(s[place * one + q] == scale_less(b, shift) as real);
    assert(s[place * one + q].floor() == scale_less(b, shift));
    lemma_less_more(b, shift);
}

/// Zeros stored in this order are zeros.
pub proof fn lemma_card_scales_zeros(t: Tensor, sizes: (nat, nat), run: (nat, nat), shift: nat)
    requires
        sizes.0 >= 1 && sizes.1 >= 1 && sizes.0 % 64 == 0,
        (run.0 + run.1) * (sizes.0 * sizes.1) <= t.len(),
        forall|i: int| 0 <= i < t.len() ==> #[trigger] t[i] == 0real,
    ensures
        forall|y: int|
            0 <= y < run.1 * (sizes.0 * sizes.1) ==> #[trigger] scales_of(
                t,
                sizes.0,
                sizes.1,
                run.0 as int,
                shift,
                run.1 * (sizes.0 * sizes.1),
            )[y] == 0real,
{
    let ((n, groups), (from, count)) = (sizes, run);
    let one = n * groups;
    vstd::arithmetic::mul::lemma_mul_strictly_positive(n as int, groups as int);
    lemma_mul_nonnegative(from as int, one as int);
    assert forall|y: int| 0 <= y < count * one implies #[trigger] scales_of(
        t,
        n,
        groups,
        from as int,
        shift,
        count * one,
    )[y] == 0real by {
        let (place, q) = (y / one as int, y % one as int);
        lemma_places(one, count, y);
        lemma_scale_inside(n, groups, q);
        lemma_matrix_inside(one, from, count, place, scale_from(n, groups, q));
        assert(t[(place + from) * one + scale_from(n, groups, q)] == 0real);
        assert(0real.floor() == 0);
    }
}

impl Named for Fp4Scales {
    open spec fn id() -> Seq<char> {
        "coral/fp4-scales"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/fp4-scales"
    }
}

impl OpSpec for Fp4Scales {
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
            0x33,
            0x33,
            0x82,
            0x5d,
            0x13,
            0x45,
            0x06,
            0x8c,
            0xb5,
            0xc6,
            0x9a,
            0xd0,
            0x3d,
            0x2c,
            0xa8,
            0x3d,
            0xe6,
            0x58,
            0x02,
            0x89,
            0x16,
            0xbb,
            0xcb,
            0xc1,
            0x39,
            0x2a,
            0x6e,
            0x25,
            0x82,
            0x4c,
            0x6b,
            0xf4,
        ]
    }

    /// The number of rows is a positive multiple of 64, the matrices are among `all`, and every
    /// scale that the shift allows is a number.
    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 6 && w[0] >= 1 && w[0] % 64 == 0 && w[1] >= 1 && w[4] >= 1 && w[3] + w[4] <= w[2]
            && w[5] + SCALES < 255
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if card_scales_fit(w, ins) {
            Some(scales_of(ins[0][0], w[0], w[1], w[3] as int, w[5], w[4] * (w[0] * w[1])))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let one = w[0].checked_mul(w[1])?;
        if lens.len() != 1 || lens[0] != w[2].checked_mul(one)? {
            return None;
        }
        proof {
            reveal(card_scales_fit);
            reveal(one_each);
            let v = attr_words(w@);
            let ins = seq![seq![Seq::new(lens@[0] as nat, |i: int| 0real)]];
            assert(one_each(ins, lens@));
            assert(Self::exact(v, ins) is Some);
        }
        w[4].checked_mul(one)
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 6 && w[0] >= 1 && w[0] % 64 == 0 && w[1] >= 1 && w[4] >= 1 && w[4] <= w[2]
            && w[3] <= w[2] - w[4] && w[5] < 255 - SCALES {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
