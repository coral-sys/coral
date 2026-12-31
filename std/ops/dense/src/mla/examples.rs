//! Latent attention worked by hand. One head over two places checks the mask, the scale and whether
//! the weight is read by rows or by columns. Two heads over two steps check the gain, the keys'
//! part with position, which head reads which rows of the weight, and that the scale does not
//! depend on the latent's size. The planted controls claim the results of wrong readings.
#[cfg(verus_keep_ghost)]
use crate::attention::{examples::share_of_one, members};
#[cfg(verus_keep_ghost)]
use crate::examples::{lemma_one_row, lemma_two_terms};
#[cfg(verus_keep_ghost)]
use crate::mla::*;
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_row, row},
    linalg::{lemma_xdot, lemma_xmv, xdot, xmv},
    real::{lemma_root, lemma_square, root},
    sum::{lemma_sum_range_last, lemma_sum_range_zero, sum_range},
    vector::{lemma_quotient_multiple, softmax, softmax_den},
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The softmax share of a score of 0 beside a score of 1.
// verus-lint: allow(no-new-open-spec): the result of an example, computed by its proof
pub open spec fn share_of_zero() -> real {
    exp(0real) / (exp(1real) + exp(0real))
}

/// The root of 4, which both examples divide by.
proof fn lemma_root_of_four()
    ensures
        root(2, 4real) == Some(2real),
{
    lemma_square(2real);
    assert(2real * 2real == 4real) by (compute);
    lemma_root(2, 4real, 2real);
}

/// The only row of a tensor is the tensor.
proof fn lemma_whole(x: Tensor, width: nat)
    requires
        x.len() == width,
    ensures
        row(x, width, 0) == x,
{
    lemma_row(x, 1, width, 0);
    assert(row(x, width, 0) =~= x);
}

/// The two rows of a tensor of four, each two long.
proof fn lemma_halves(x: Tensor)
    requires
        x.len() == 4,
    ensures
        row(x, 2, 0) == seq![x[0], x[1]],
        row(x, 2, 1) == seq![x[2], x[3]],
{
    lemma_row(x, 2, 2, 0);
    lemma_row(x, 2, 2, 1);
    assert(row(x, 2, 0) =~= seq![x[0], x[1]]);
    assert(row(x, 2, 1) =~= seq![x[2], x[3]]);
}

/// A dot product of two terms.
proof fn lemma_dot_two(a: Tensor, b: Tensor)
    requires
        a.len() == 2,
    ensures
        xdot(a, b) == a[0] * b[0] + a[1] * b[1],
{
    lemma_xdot(a, b);
    lemma_two_terms(|j: int| a[j] * b[j]);
}

/// A dot product with a vector of zeros is 0.
proof fn lemma_dot_zeros(a: Tensor, b: Tensor)
    requires
        forall|j: int| 0 <= j < a.len() ==> #[trigger] a[j] == 0real,
    ensures
        xdot(a, b) == 0real,
{
    lemma_xdot(a, b);
    let f = |j: int| a[j] * b[j];
    assert forall|j: int| 0 <= j < a.len() implies #[trigger] f(j) == 0real by {
        assert(a[j] == 0real);
        assert(0real * b[j] == 0real);
    }
    lemma_sum_range_zero(f, 0, a.len() as int);
}

/// A head over one key place gives its value; over two whose scores are 0 and 1, the values
/// weighted by their shares.
proof fn lemma_head(z: LatentHeads, qn: Tensor, qr: Tensor, kvs: Seq<Tensor>, ks: Seq<Tensor>)
    requires
        kvs.len() == 1 || kvs.len() == 2 && latent_score(z, qn, qr, kvs[0], ks[0]) == 0real
            && latent_score(z, qn, qr, kvs[1], ks[1]) == 1real,
    ensures
        attend_latent_head(z, qn, qr, kvs, ks).len() == z.value,
        kvs.len() == 1 ==> forall|e: int|
            0 <= e < z.value ==> #[trigger] attend_latent_head(z, qn, qr, kvs, ks)[e]
                == kvs[0][z.nope + e],
        kvs.len() == 2 ==> forall|e: int|
            0 <= e < z.value ==> #[trigger] attend_latent_head(z, qn, qr, kvs, ks)[e]
                == share_of_zero() * kvs[0][z.nope + e] + share_of_one() * kvs[1][z.nope + e],
{
    reveal(attend_latent_head);
    let s = Seq::new(kvs.len(), |j: int| latent_score(z, qn, qr, kvs[j], ks[j]));
    let t = Seq::new(s.len(), |j: int| exp(s[j]));
    let p = softmax(s);
    lemma_two_terms(|i: int| t[i]);
    axiom_exp_pos(s[0]);
    lemma_quotient_multiple(1real, exp(s[0]));
    assert forall|e: int| 0 <= e < z.value implies #[trigger] attend_latent_head(
        z,
        qn,
        qr,
        kvs,
        ks,
    )[e] == if kvs.len() == 1 {
        kvs[0][z.nope + e]
    } else {
        share_of_zero() * kvs[0][z.nope + e] + share_of_one() * kvs[1][z.nope + e]
    } by {
        let f = |j: int| p[j] * kvs[j][z.nope + e];
        lemma_two_terms(f);
        if kvs.len() == 1 {
            assert(softmax_den(s) == exp(s[0]));
            assert(p[0] == 1real);
            assert(f(0) == 1real * kvs[0][z.nope + e]);
        } else {
            assert(softmax_den(s) == exp(0real) + exp(1real));
            assert(p[0] == share_of_zero() && p[1] == share_of_one());
        }
    }
}

// ---------------------------------------------------------------- one head, two places
/// The words: one head of 2 and 2, latents of 2, values of 2, gain 1.
// verus-lint: allow(no-new-open-spec): an example's input
pub open spec fn one_head_words() -> Seq<nat> {
    seq![2, 1, 2, 2, 2, 2, 1, 1, 0]
}

/// The weight's key rows are `(0, 1)` and `(0, 0)`, its value rows the identity.
// verus-lint: allow(no-new-open-spec): an example's input
pub open spec fn one_head_weight() -> Tensor {
    seq![0real, 1real, 0real, 0real, 1real, 0real, 0real, 1real]
}

/// Both queries are `(2, 0)`, the latents are `(1, 0)` and `(0, 1)`, and all parts with position
/// are 0.
// verus-lint: allow(no-new-open-spec): an example's input
pub open spec fn one_head_inputs() -> Seq<Seq<Tensor>> {
    let zeros = seq![0real, 0real, 0real, 0real];
    seq![
        seq![seq![2real, 0real, 2real, 0real]],
        seq![zeros],
        seq![one_head_weight()],
        seq![seq![1real, 0real, 0real, 1real]],
        seq![zeros],
    ]
}

/// The latent `c` has the key `(c[1], 0)` and the value `c`.
proof fn lemma_one_head_key_value(c: Tensor)
    requires
        c.len() == 2,
    ensures
        key_value(latent_heads_of(one_head_words()), one_head_weight(), c, 0) == seq![
            c[1],
            0real,
            c[0],
            c[1],
        ],
{
    reveal(key_value);
    let m = one_head_weight();
    let x = xmv(m, 4, 2, c);
    lemma_xmv(m, 4, 2, c, 0);
    lemma_xmv(m, 4, 2, c, 1);
    lemma_xmv(m, 4, 2, c, 2);
    lemma_xmv(m, 4, 2, c, 3);
    lemma_two_terms(|j: int| m[0nat * 2nat + j] * c[j]);
    lemma_two_terms(|j: int| m[1nat * 2nat + j] * c[j]);
    lemma_two_terms(|j: int| m[2nat * 2nat + j] * c[j]);
    lemma_two_terms(|j: int| m[3nat * 2nat + j] * c[j]);
    assert(x =~= seq![c[1], 0real, c[0], c[1]]);
    lemma_whole(x, 4);
    assert(1nat * (2nat + 2nat) == 4) by (compute);
}

/// Place `p` of the example: the first place sees its own latent, the second sees both, with scores
/// 0 and 1.
proof fn lemma_one_head_place(p: nat)
    requires
        p < 2,
    ensures
        latent_attended(latent_heads_of(one_head_words()), one_head_inputs(), p, p + 1) == if p
            == 0 {
            seq![1real, 0real]
        } else {
            seq![share_of_zero(), share_of_one()]
        },
{
    let (z, ins, n) = (latent_heads_of(one_head_words()), one_head_inputs(), p + 1);
    let (q, zeros) = (seq![2real, 0real], seq![0real, 0real]);
    let kvs = Seq::new(
        n,
        |t: int| key_value(z, ins[2][0], place_row(ins[3], z.places, z.latent, t as nat), 0),
    );
    let ks = Seq::new(n, |t: int| place_row(ins[4], z.places, z.rope, t as nat));
    let f = |h: nat|
        attend_latent_head(
            z,
            row(row(ins[0][0], z.heads * z.nope, p), z.nope, h),
            row(row(ins[1][0], z.heads * z.rope, p), z.rope, h),
            Seq::new(
                n,
                |t: int|
                    key_value(z, ins[2][0], place_row(ins[3], z.places, z.latent, t as nat), h),
            ),
            Seq::new(n, |t: int| place_row(ins[4], z.places, z.rope, t as nat)),
        );
    lemma_halves(ins[0][0]);
    lemma_halves(ins[1][0]);
    lemma_halves(ins[3][0]);
    lemma_whole(q, 2);
    lemma_whole(zeros, 2);
    lemma_one_head_key_value(seq![1real, 0real]);
    lemma_one_head_key_value(seq![0real, 1real]);
    assert(1nat * 2nat == 2 && 0int / 2int == 0 && 0int % 2int == 0 && 1int / 2int == 0 && 1int
        % 2int == 1);
    assert(row(row(ins[0][0], 2, p), 2, 0) =~= q && row(row(ins[1][0], 2, p), 2, 0) =~= zeros);
    assert(kvs[0] == seq![0real, 0real, 1real, 0real]);
    assert(p == 1 ==> kvs[1] == seq![1real, 0real, 0real, 1real]);
    if p == 1 {
        lemma_root_of_four();
        lemma_dot_two(q, kvs[0].take(2));
        lemma_dot_two(q, kvs[1].take(2));
        lemma_dot_zeros(zeros, ks[0]);
        lemma_dot_zeros(zeros, ks[1]);
        assert(z.gain == 1real) by {
            assert(1real / 1real == 1real) by (compute);
        }
        assert((0real + 0real) * (1real * 1real) / 2real == 0real && (2real + 0real) * (1real
            * 1real) / 2real == 1real) by (compute);
        assert(latent_score(z, q, zeros, kvs[0], ks[0]) == 0real);
        assert(latent_score(z, q, zeros, kvs[1], ks[1]) == 1real);
    }
    lemma_head(z, q, zeros, kvs, ks);
    assert(f(0) == attend_latent_head(z, q, zeros, kvs, ks));
    assert(f(0) =~= if p == 0 {
        seq![1real, 0real]
    } else {
        seq![share_of_zero(), share_of_one()]
    });
    reveal(latent_attended);
    lemma_one_row(2, f);
}

/// **One head over one step of two places.** The first place sees its own latent, whose value is
/// `(1, 0)`. The second sees both: their scores are 0 and `2 / 2`, so its result is the two shares,
/// about 0.2689 and 0.7311.
pub proof fn example_one_head()
    ensures
        AttendLatent::exact(one_head_words(), one_head_inputs()) == Some(
            seq![1real, 0real, share_of_zero(), share_of_one()],
        ),
{
    let (w, ins) = (one_head_words(), one_head_inputs());
    let z = latent_heads_of(w);
    reveal(attend_latent_exact);
    assert(latent_fits(w, ins)) by {
        reveal(latent_fits);
        reveal(members);
    }
    lemma_root_of_four();
    let f = |p: nat| latent_attended(z, ins, p, seen_places(z.places, 1, p));
    lemma_one_head_place(0);
    lemma_one_head_place(1);
    let t = by_row(2, 2, f);
    lemma_by_row_len(2, 2, f);
    lemma_by_row_at(2, 2, f, 0, 0);
    lemma_by_row_at(2, 2, f, 0, 1);
    lemma_by_row_at(2, 2, f, 1, 0);
    lemma_by_row_at(2, 2, f, 1, 1);
    assert(t =~= seq![1real, 0real, share_of_zero(), share_of_one()]);
}

// ---------------------------------------------------------------- two heads, two steps
/// The words: two heads of 3 and 1, latents of 1, values of 1, gain `4 / 2`.
// verus-lint: allow(no-new-open-spec): an example's input
pub open spec fn two_heads_words() -> Seq<nat> {
    seq![1, 2, 3, 1, 1, 1, 4, 2, 0]
}

/// Each head has four rows of the weight, and only its value row is not 0: 1 for the first head, 3
/// for the second.
// verus-lint: allow(no-new-open-spec): an example's input
pub open spec fn two_heads_weight() -> Tensor {
    seq![0real, 0real, 0real, 1real, 0real, 0real, 0real, 3real]
}

/// Two steps of one place, with latents 0 and 1. Only the part with position scores: the queries'
/// is 1, the keys' 0 and one half.
// verus-lint: allow(no-new-open-spec): an example's input
pub open spec fn two_heads_inputs() -> Seq<Seq<Tensor>> {
    seq![
        seq![seq![0real, 0real, 0real, 0real, 0real, 0real]],
        seq![seq![1real, 1real]],
        seq![two_heads_weight()],
        seq![seq![0real], seq![1real]],
        seq![seq![0real], seq![1real / 2real]],
    ]
}

/// Head `h` computes from the latent `c` a key of 0 and the value `c` times the head's value
/// weight.
proof fn lemma_two_heads_key_value(c: real, h: nat)
    requires
        h < 2,
    ensures
        key_value(latent_heads_of(two_heads_words()), two_heads_weight(), seq![c], h) == seq![
            0real,
            0real,
            0real,
            if h == 0 {
                c
            } else {
                3real * c
            },
        ],
{
    reveal(key_value);
    let (m, x) = (two_heads_weight(), xmv(two_heads_weight(), 8, 1, seq![c]));
    assert forall|i: nat| i < 8 implies x.len() == 8 && #[trigger] x[i as int] == m[i as int]
        * c by {
        lemma_xmv(m, 8, 1, seq![c], i);
        let f = |j: int| m[i * 1nat + j] * seq![c][j];
        lemma_two_terms(f);
        assert(f(0) == m[i as int] * c);
    }
    assert(x.len() == 8 && x[0] == 0real) by {
        assert(x[0nat as int] == m[0] * c);
    }
    lemma_row(x, 2, 4, h);
    let r = row(x, 4, h);
    assert forall|i: nat| i < 4 implies #[trigger] r[i as int] == m[(h * 4 + i) as int] * c by {
        assert(x[(h * 4 + i) as nat as int] == m[(h * 4 + i) as int] * c);
    }
    assert(r[0nat as int] == 0real && r[1nat as int] == 0real && r[2nat as int] == 0real);
    assert(r[3nat as int] == m[(h * 4 + 3) as int] * c);
    assert(r =~= seq![
        0real,
        0real,
        0real,
        if h == 0 {
            c
        } else {
            3real * c
        },
    ]);
}

/// The second step's score before its share: a half, twice twice, by a gain of two.
proof fn lemma_score_of_a_half()
    ensures
        (0real + 1real * (1real / 2real)) * (2real * 2real) / 2real == 1real,
{
    let half = 1real / 2real;
    coral_math::vector::lemma_quotient_times(1real, 2real);
    assert(half * 2real == 1real);
    assert((0real + 1real * half) * (2real * 2real) == 2real);
    crate::layer_norm::lemma_quotient_known(2real, 2real, 1real);
}

/// Head `h` of the example: its scores are 0 and 1.
proof fn lemma_two_heads_head(h: nat, qn: Tensor, qr: Tensor, kvs: Seq<Tensor>, ks: Seq<Tensor>)
    requires
        h < 2,
        qn == seq![0real, 0real, 0real] && qr == seq![1real],
        kvs.len() == 2 && ks == two_heads_inputs()[4],
        forall|t: int|
            0 <= t < 2 ==> #[trigger] kvs[t] == key_value(
                latent_heads_of(two_heads_words()),
                two_heads_weight(),
                two_heads_inputs()[3][t],
                h,
            ),
    ensures
        attend_latent_head(latent_heads_of(two_heads_words()), qn, qr, kvs, ks) == seq![
            if h == 0 {
                share_of_one()
            } else {
                3real * share_of_one()
            },
        ],
{
    let z = latent_heads_of(two_heads_words());
    lemma_two_heads_key_value(0real, h);
    lemma_two_heads_key_value(1real, h);
    lemma_root_of_four();
    assert(z.gain == 2real) by {
        assert(4real / 2real == 2real) by (compute);
    }
    assert forall|t: int| 0 <= t < 2 implies #[trigger] latent_score(z, qn, qr, kvs[t], ks[t])
        == t as real by {
        lemma_dot_zeros(qn, kvs[t].take(3));
        lemma_xdot(qr, ks[t]);
        lemma_two_terms(|j: int| qr[j] * ks[t][j]);
        assert((0real + 1real * 0real) * (2real * 2real) / 2real == 0real) by (compute);
        lemma_score_of_a_half();
    }
    lemma_head(z, qn, qr, kvs, ks);
    let y = attend_latent_head(z, qn, qr, kvs, ks);
    assert(kvs[0] == seq![0real, 0real, 0real, 0real]);
    assert(kvs[1][3] == if h == 0 {
        1real
    } else {
        3real
    });
    assert(y[0] == share_of_zero() * 0real + share_of_one() * kvs[1][3]);
    assert(y =~= seq![
        if h == 0 {
            share_of_one()
        } else {
            3real * share_of_one()
        },
    ]);
}

/// **Two heads over two steps of one place.** The score of the second step is `1/2 * 2 * 2 / 2`,
/// which is 1, and the first has the value 0, so each head gives the share of a score of 1 times
/// its own value weight.
pub proof fn example_two_heads()
    ensures
        AttendLatent::exact(two_heads_words(), two_heads_inputs()) == Some(
            seq![share_of_one(), 3real * share_of_one()],
        ),
{
    let (w, ins) = (two_heads_words(), two_heads_inputs());
    let z = latent_heads_of(w);
    reveal(attend_latent_exact);
    assert(latent_fits(w, ins)) by {
        reveal(latent_fits);
        reveal(members);
        assert(1nat * (2nat * 3nat) == 6 && 1nat * (2nat * 1nat) == 2 && 2nat * (3nat + 1nat) * 1nat
            == 8 && 1nat * 1nat == 1);
    }
    lemma_root_of_four();
    let f = |h: nat|
        attend_latent_head(
            z,
            row(row(ins[0][0], z.heads * z.nope, 0), z.nope, h),
            row(row(ins[1][0], z.heads * z.rope, 0), z.rope, h),
            Seq::new(
                2,
                |t: int|
                    key_value(z, ins[2][0], place_row(ins[3], z.places, z.latent, t as nat), h),
            ),
            Seq::new(2, |t: int| place_row(ins[4], z.places, z.rope, t as nat)),
        );
    lemma_whole(ins[0][0], 6);
    lemma_whole(ins[1][0], 2);
    assert(2nat * 3nat == 6 && 2nat * 1nat == 2 && 0int / 1int == 0 && 1int / 1int == 1 && 0int
        % 1int == 0 && 1int % 1int == 0);
    assert forall|x: Tensor| x.len() == 1 implies #[trigger] row(x, 1, 0) == x by {
        lemma_whole(x, 1);
    }
    let ks = Seq::new(2, |t: int| place_row(ins[4], z.places, z.rope, t as nat));
    assert(ks =~= ins[4]);
    assert forall|h: nat| h < 2 implies #[trigger] f(h) == seq![
        if h == 0 {
            share_of_one()
        } else {
            3real * share_of_one()
        },
    ] by {
        lemma_row(ins[0][0], 2, 3, h);
        lemma_row(ins[1][0], 2, 1, h);
        let (qn, qr) = (row(ins[0][0], 3, h), row(ins[1][0], 1, h));
        assert(qn =~= seq![0real, 0real, 0real] && qr =~= seq![1real]);
        let kvs = Seq::new(
            2,
            |t: int| key_value(z, ins[2][0], place_row(ins[3], z.places, z.latent, t as nat), h),
        );
        lemma_two_heads_head(h, qn, qr, kvs, ks);
    }
    lemma_by_row_len(2, 1, f);
    lemma_by_row_at(2, 1, f, 0, 0);
    lemma_by_row_at(2, 1, f, 1, 0);
    let one = by_row(2, 1, f);
    assert(one =~= seq![share_of_one(), 3real * share_of_one()]);
    reveal(latent_attended);
    let g = |p: nat| latent_attended(z, ins, p, seen_places(z.places, 2, p));
    assert(g(0) == one);
    lemma_one_row(2, g);
}

} // verus!
