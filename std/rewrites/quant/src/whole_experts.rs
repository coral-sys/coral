//! **Whole experts with FP4 weights, some on each GPU.** `rounded-experts` adds what the chosen
//! experts of a token give, and a chosen expert that is not among its own adds nothing. So where
//! each expert is on one GPU, the GPUs' results add up to that of all experts together. A part
//! reads the row, the chosen experts and their shares whole, and of each of the four weights the
//! run of its own experts.
//!
//! The whole reads the bytes as the checkpoint has them. The parts read them in one of two forms.
//! Form 0 is the checkpoint's own. In form 1 the codes are laid out in tiles, and the scales stand
//! in the order that the GPU's product takes, each byte less by one number. Form 1 changes no
//! number of the weights.
#[cfg(verus_keep_ghost)]
use coral_rewrite_experts::whole::{bounds_ok, has_expert, lemma_one_holder, lemma_own_count};
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use coral_math::linalg::xdot;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{
    lemma_sum_range_ext, lemma_sum_range_one, lemma_sum_range_swap, lemma_sum_range_zero, sum_range,
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::experts::*;
#[cfg(verus_keep_ghost)]
use coral_op_quant::mx::mx_row;
#[cfg(verus_keep_ghost)]
use coral_op_quant::humming::card_scales::{lemma_scales_taken_alike, scales_of, taken_scales};
#[cfg(verus_keep_ghost)]
use coral_op_quant::humming::tiled::{lemma_tiled_at, tiles_of};
#[cfg(verus_keep_ghost)]
use coral_op_quant::humming::tiles::{lemma_scaled, whole_tiles};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_div_multiples_vanish, lemma_fundamental_div_mod, lemma_hoist_over_denominator,
    lemma_multiply_divide_lt,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_associative, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_is_distributive_sub_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// The words of `rounded-experts` that are the same on every GPU.
pub ghost struct RoundedWords {
    /// How many experts the model has.
    pub experts: nat,
    /// How many experts a token chooses.
    pub chosen: nat,
    /// The numbers of a row.
    pub width: nat,
    /// The numbers inside an expert.
    pub inner: nat,
    /// The limit of the gate and the up, as a numerator.
    pub limit: nat,
    /// Its denominator.
    pub over: nat,
    /// The numbers that share a scale when a row is rounded.
    pub group: nat,
    /// The least scale of a group.
    pub least: nat,
    /// The codes that share a stored scale.
    pub block: nat,
    /// The number format of the result.
    pub format: nat,
    /// The number that every scale byte of the checkpoint is above. In form 1 the parts' scale
    /// bytes are less by it.
    pub shift: nat,
}

impl RoundedWords {
    /// The operator's words for the experts `from .. from + count`, the bytes in the form `form`.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn words(self, from: nat, count: nat, form: nat) -> Seq<nat> {
        seq![
            self.experts,
            self.chosen,
            self.width,
            self.inner,
            self.limit,
            self.over,
            self.group,
            self.least,
            self.block,
            from,
            count,
            self.format,
            form,
            self.shift,
        ]
    }

    /// How much less than the checkpoint's the scale bytes in the form `form` are.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn less(self, form: nat) -> nat {
        if form == 1 {
            self.shift
        } else {
            0
        }
    }

    /// Each row of both matrices is a whole number of bytes and of blocks.
    // verus-lint: allow(no-new-open-spec): a part of what the operator's own check says
    pub open spec fn whole_blocks(self) -> bool {
        self.block >= 2 && self.block % 2 == 0 && self.width % self.block == 0 && self.inner
            % self.block == 0
    }

    /// The form is known, and in form 1 the matrices are whole tiles.
    // verus-lint: allow(no-new-open-spec): a part of what the operator's own check says
    pub open spec fn form_ok(self, form: nat) -> bool {
        form == 0 || form == 1 && self.width % 64 == 0 && self.inner % 64 == 0
    }

    /// The rows that an expert has in weight input `i`, which holds codes, and the numbers of a
    /// row.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn shape(self, i: int) -> (nat, nat) {
        if i == 3 {
            (2 * self.inner, self.width)
        } else {
            (self.width, self.inner)
        }
    }

    /// The scales of a row of the codes of weight input `i`.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn groups(self, i: int) -> nat {
        self.shape(i).1 / self.block
    }

    /// What part `k` takes of `t`, which is weight input `i`: its run. In form 1 the codes of the
    /// run are laid out in tiles, and its scales are in the GPU's order, each less by the shift.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn taken(
        self,
        b: Seq<nat>,
        w: nat,
        form: nat,
        i: int,
        t: Tensor,
        k: int,
    ) -> Tensor {
        if form == 1 && (i == 3 || i == 5) {
            tiles_of(
                t,
                self.shape(i).0,
                self.shape(i).1,
                (b[k] * w) as int,
                (((b[k + 1] - b[k]) * w) as nat * self.unit(i)) as nat,
            )
        } else if form == 1 {
            scales_of(
                t,
                self.shape(i - 1).0,
                self.groups(i - 1),
                (b[k] * w) as int,
                self.shift,
                (((b[k + 1] - b[k]) * w) as nat * self.unit(i)) as nat,
            )
        } else {
            self.cuts(b, w, i).cut(t, k)
        }
    }

    /// The numbers of one matrix of an expert.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn matrix(self) -> nat {
        self.inner * self.width
    }

    /// What one expert has in weight input `i`: the bytes of its gate and up, their scales, the
    /// bytes of its down, their scales.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn unit(self, i: int) -> nat {
        if i == 3 {
            self.matrix()
        } else if i == 4 {
            2 * (self.matrix() / self.block)
        } else if i == 5 {
            self.matrix() / 2
        } else {
            self.matrix() / self.block
        }
    }

    /// How weight input `i` is cut: it is one row, and a unit of it is what `w` whole experts have.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn cuts(self, b: Seq<nat>, w: nat, i: int) -> Cuts {
        Cuts { rows: 1, w: w * self.unit(i), b }
    }

    /// The words of part `k`. Its experts are the units `b[k] .. b[k + 1]`, each of `w` experts,
    /// counted from expert `from` on.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
    pub open spec fn part(self, from: nat, b: Seq<nat>, w: nat, form: nat, k: int) -> Seq<nat> {
        self.words(from + b[k] * w, ((b[k + 1] - b[k]) * w) as nat, form)
    }
}

/// Which experts are split, and how.
pub ghost struct ExpertShare {
    /// The first of them.
    pub from: nat,
    /// The experts of a unit of the axis.
    pub w: nat,
    /// The form in which the parts read the weights.
    pub form: nat,
}

/// What part `k` reads.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
pub open spec fn part_reads(
    z: RoundedWords,
    b: Seq<nat>,
    w: nat,
    form: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> Seq<Seq<Tensor>> {
    Seq::new(
        7,
        |i: int|
            if i < 3 {
                cs[i]
            } else {
                seq![z.taken(b, w, form, i, cs[i][0], k)]
            },
    )
}

/// The weights are one tensor each, as long as all the parts' together.
#[verifier::opaque]
pub open spec fn weights_long(z: RoundedWords, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>) -> bool {
    cs.len() == 7 && forall|i: int|
        3 <= i < 7 ==> (#[trigger] cs[i]).len() == 1 && cs[i][0].len() == z.cuts(b, w, i).width()
}

/// Each input is one tensor of the length that the operator's words ask for, and the choice names
/// at least one of all the model's experts.
#[verifier::opaque]
pub open spec fn lens_fit(v: Seq<nat>, cs: Seq<Seq<Tensor>>) -> bool {
    &&& cs.len() == 7 && forall|i: int|
        0 <= i < 7 ==> (#[trigger] cs[i]).len() == 1 && cs[i][0].len() == expert_lens(v)[i]
    &&& names_some(cs[1][0], v[0])
}

/// The operator accepts the scales of part `k`'s experts, as the checkpoint has them.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the law's lemma unfolds it
pub open spec fn run_scales_ok(
    z: RoundedWords,
    b: Seq<nat>,
    w: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
) -> bool {
    scales_ok(z.cuts(b, w, 4).cut(cs[4][0], k), 0, z.shift) && scales_ok(
        z.cuts(b, w, 6).cut(cs[6][0], k),
        0,
        z.shift,
    )
}

/// How the units of the weights relate to the numbers of a matrix (`matrix`).
proof fn lemma_units(z: RoundedWords)
    requires
        z.whole_blocks(),
    ensures
        z.matrix() == 2 * z.unit(5),
        z.matrix() == z.block * z.unit(6),
        z.unit(4) == 2 * z.unit(6),
{
    let (q, h) = (z.width / z.block, z.block / 2);
    lemma_fundamental_div_mod(z.width as int, z.block as int);
    // inner (block q) = block (inner q), and block = 2 h.
    lemma_mul_is_associative(z.inner as int, z.block as int, q as int);
    lemma_mul_is_commutative(z.inner as int, z.block as int);
    lemma_mul_is_associative(z.block as int, z.inner as int, q as int);
    assert(z.matrix() == z.block * (z.inner * q));
    lemma_div_multiples_vanish((z.inner * q) as int, z.block as int);
    lemma_mul_is_associative(2, h as int, (z.inner * q) as int);
    assert(z.matrix() == 2 * (h * (z.inner * q)));
    lemma_div_multiples_vanish((h * (z.inner * q)) as int, 2);
}

/// For both weights of codes: an expert has half as many bytes as codes, its scales are its rows
/// times the scales of a row, and in form 1 its matrices are whole tiles.
pub proof fn lemma_shapes(z: RoundedWords)
    requires
        z.whole_blocks(),
    ensures
        z.shape(3).0 * z.shape(3).1 == 2 * z.unit(3),
        z.shape(5).0 * z.shape(5).1 == 2 * z.unit(5),
        z.shape(3).0 * z.groups(3) == z.unit(4),
        z.shape(5).0 * z.groups(5) == z.unit(6),
        z.shape(3).1 == z.groups(3) * z.block && z.shape(5).1 == z.groups(5) * z.block,
        forall|form: nat| #[trigger]
            z.form_ok(form) && form == 1 && z.width > 0 && z.inner > 0 ==> whole_tiles(
                z.shape(3).0,
                z.shape(3).1,
            ) && whole_tiles(z.shape(5).0, z.shape(5).1),
{
    lemma_units(z);
    lemma_mul_is_associative(2, z.inner as int, z.width as int);
    lemma_mul_is_commutative(z.inner as int, z.width as int);
    let (g, h, d) = (z.width / z.block, z.inner / z.block, z.block as int);
    lemma_fundamental_div_mod(z.width as int, d);
    lemma_fundamental_div_mod(z.inner as int, d);
    lemma_mul_is_commutative(d, g as int);
    lemma_mul_is_commutative(d, h as int);
    // inner (g block) = (inner g) block, and width (h block) = (width h) block.
    lemma_mul_is_associative(z.inner as int, g as int, d);
    lemma_mul_is_associative(z.width as int, h as int, d);
    lemma_mul_is_commutative((z.inner * g) as int, d);
    lemma_mul_is_commutative((z.width * h) as int, d);
    lemma_div_multiples_vanish((z.inner * g) as int, d);
    lemma_div_multiples_vanish((z.width * h) as int, d);
    lemma_mul_is_associative(2, z.inner as int, g as int);
}

/// For `count` experts, the operator asks for weights of `count` units each.
proof fn lemma_lens(z: RoundedWords, from: nat, count: nat, form: nat)
    requires
        z.whole_blocks(),
    ensures
        forall|i: int|
            3 <= i < 7 ==> #[trigger] expert_lens(z.words(from, count, form))[i] == count * z.unit(
                i,
            ),
        expert_lens(z.words(from, count, form)).take(3) == seq![z.width, z.chosen, z.chosen],
        expert_lens(z.words(from, count, form)).len() == 7,
{
    let (n, m, b, u) = (count as int, z.matrix() as int, z.block as int, z.unit(6) as int);
    lemma_units(z);
    let codes = n * m;
    // codes = block (n u), twice codes = block (n 2 u), codes = 2 (n (m / 2)).
    lemma_mul_is_associative(n, b, u);
    lemma_mul_is_commutative(n, b);
    lemma_mul_is_associative(b, n, u);
    assert(codes == b * (n * u));
    lemma_div_multiples_vanish(n * u, b);
    lemma_mul_is_associative(2, b, n * u);
    lemma_mul_is_commutative(2, b);
    lemma_mul_is_associative(b, 2, n * u);
    assert(2 * codes == b * (2 * (n * u)));
    lemma_div_multiples_vanish(2 * (n * u), b);
    lemma_mul_is_associative(n, 2, u);
    lemma_mul_is_commutative(n, 2);
    lemma_mul_is_associative(2, n, u);
    assert(n * (2 * u) == 2 * (n * u));
    let half = z.unit(5) as int;
    lemma_mul_is_associative(n, 2, half);
    lemma_mul_is_associative(2, n, half);
    assert(codes == 2 * (n * half));
    lemma_div_multiples_vanish(n * half, 2);
    let lens = expert_lens(z.words(from, count, form));
    assert(lens[3] == n * m && lens[4] == n * (2 * u) && lens[5] == n * half && lens[6] == n * u);
    assert(lens.take(3) =~= seq![z.width, z.chosen, z.chosen]);
}

/// A run of `n` units of `w` experts of `u` each is `n w` experts of `u`.
pub proof fn lemma_run_of(n: int, w: nat, u: nat)
    ensures
        n * (w * u) == (n * w) * u,
{
    lemma_mul_is_associative(n, w as int, u as int);
}

/// **A number of a matrix in a run of the experts is the number of the whole `skip.0` rows further
/// on.** `skip` says where the run begins in the whole: in rows, in bytes and in scales.
proof fn lemma_number(
    whole: (Tensor, Tensor),
    run: (Tensor, Tensor),
    columns: nat,
    block: nat,
    at: (int, int),
    skip: (int, int, int),
)
    requires
        block >= 2,
        0 <= at.0 && 0 <= at.1 < columns,
        skip.0 * columns == 2 * skip.1 && skip.0 * columns == block * skip.2,
        at.0 * columns + at.1 < 2 * run.0.len() && at.0 * columns + at.1 < block * run.1.len(),
        forall|i: int| 0 <= i < run.0.len() ==> run.0[i] == #[trigger] whole.0[i + skip.1],
        forall|i: int| 0 <= i < run.1.len() ==> run.1[i] == #[trigger] whole.1[i + skip.2],
    ensures
        fp4_at(run.0, run.1, columns, block, at.0, at.1) == fp4_at(
            whole.0,
            whole.1,
            columns,
            block,
            at.0 + skip.0,
            at.1,
        ),
        fp4_code(run.0, at.0 * columns + at.1) == fp4_code(
            whole.0,
            (at.0 + skip.0) * columns + at.1,
        ),
{
    let (r, c, d, e) = (at.0, at.1, block as int, at.0 * columns + at.1);
    lemma_mul_nonnegative(r, columns as int);
    lemma_mul_is_distributive_add_other_way(columns as int, r, skip.0);
    let f = (r + skip.0) * columns + c;
    assert(f == e + 2 * skip.1 && f == e + d * skip.2);
    assert(f / 2 == e / 2 + skip.1 && f % 2 == e % 2);
    lemma_mul_is_commutative(d, skip.2);
    lemma_hoist_over_denominator(e, skip.2, block);
    assert(f / d == e / d + skip.2);
    lemma_multiply_divide_lt(e, d, run.1.len() as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(e, d);
    assert(run.0[e / 2] == whole.0[e / 2 + skip.1]);
    assert(run.1[e / d] == whole.1[e / d + skip.2]);
}

/// Block `c / block` of row `r` is the block of number `r columns + c`.
proof fn lemma_block_of(r: int, c: int, groups: nat, block: nat)
    requires
        block >= 1,
        0 <= r,
        0 <= c < groups * block,
    ensures
        (r * (groups * block) + c) / block as int == r * groups + c / block as int,
{
    let (g, d) = (groups as int, block as int);
    lemma_mul_is_associative(r, g, d);
    lemma_mul_is_commutative(d, r * g);
    lemma_hoist_over_denominator(c, r * g, block);
}

/// **A row of a matrix in a run of the experts, times `x`, is that of the whole's row `first`
/// experts further on**, whichever form the run's bytes have. `whole` and `kept` are the codes and
/// scale bytes of the whole and of the run. `sizes` are the rows, bytes and scales that an expert
/// has in the weight. `how` is the form, the number of codes that share a scale, and how much less
/// the kept scales are in form 1. `run` is the run's first expert and the one after its last.
proof fn lemma_dot(
    whole: (Tensor, Tensor),
    kept: (Tensor, Tensor),
    sizes: (nat, nat, nat),
    how: (nat, nat, nat),
    run: (nat, nat),
    r: int,
    x: Tensor,
)
    requires
        ({
            let ((rows, bytes, scales), (first, last), (form, block, shift)) = (sizes, run, how);
            let n = (last - first) as nat;
            &&& block >= 2 && x.len() > 0 && 0 <= first <= last
            &&& rows * x.len() == 2 * bytes && rows * x.len() == block * scales
            &&& x.len() == x.len() / block * block && rows * (x.len() / block) == scales
            &&& last * bytes <= whole.0.len() && last * scales <= whole.1.len()
            &&& 0 <= r < (last - first) * rows
            &&& form == 0 ==> kept.0 == whole.0.subrange(first * bytes as int, last * bytes as int)
                && kept.1 == whole.1.subrange(first * scales as int, last * scales as int)
            &&& form == 1 ==> whole_tiles(rows, x.len()) && kept.0 == tiles_of(
                whole.0,
                rows,
                x.len(),
                first as int,
                n * bytes,
            ) && kept.1 == scales_of(
                whole.1,
                rows,
                x.len() / block,
                first as int,
                shift,
                n * scales,
            )
            &&& form <= 1
        }),
    ensures
        ({
            let ((rows, bytes, scales), (first, last), (form, block, shift)) = (sizes, run, how);
            fp4_dot(
                (form, rows),
                kept.0,
                scale_powers(
                    kept.1,
                    if form == 1 {
                        shift
                    } else {
                        0
                    },
                    shift,
                ),
                block,
                r,
                x,
            ) == fp4_dot(
                (0, rows),
                whole.0,
                scale_powers(whole.1, 0, shift),
                block,
                r + first * rows,
                x,
            )
        }),
{
    let ((rows, bytes, scales), (first, last), (form, block, shift)) = (sizes, run, how);
    let (columns, n, d) = (x.len(), last - first, block as int);
    let (first, last) = (first as int, last as int);
    let less = if form == 1 {
        shift
    } else {
        0
    };
    let (powers, own) = (scale_powers(whole.1, 0, shift), scale_powers(kept.1, less, shift));
    lemma_mul_nonnegative(first, bytes as int);
    lemma_mul_nonnegative(first, scales as int);
    lemma_mul_nonnegative(first, rows as int);
    lemma_mul_inequality(first, last, bytes as int);
    lemma_mul_inequality(first, last, scales as int);
    lemma_mul_is_distributive_sub_other_way(bytes as int, last, first);
    lemma_mul_is_distributive_sub_other_way(scales as int, last, first);
    // The numbers of `m` experts are twice their bytes, and `block` times their scales.
    assert forall|m: int| #[trigger]
        (m * rows) * columns == 2 * (m * bytes) && (m * rows) * columns == d * (m * scales) by {
        lemma_mul_is_associative(m, rows as int, columns as int);
        lemma_mul_is_associative(m, 2, bytes as int);
        lemma_mul_is_commutative(m, 2);
        lemma_mul_is_associative(2, m, bytes as int);
        lemma_mul_is_associative(m, d, scales as int);
        lemma_mul_is_commutative(m, d);
        lemma_mul_is_associative(d, m, scales as int);
    }
    let mine = Seq::new(columns, |c: int| fp4_in((form, rows), kept.0, own, columns, block, r, c));
    let theirs = Seq::new(
        columns,
        |c: int| fp4_in((0, rows), whole.0, powers, columns, block, r + first * rows, c),
    );
    assert forall|c: int| 0 <= c < columns implies mine[c] == theirs[c] by {
        if form == 1 {
            assert(columns as nat % block == 0) by {
                vstd::arithmetic::div_mod::lemma_mod_multiples_basic((columns / block) as int, d);
            }
            lemma_tiled_at(
                whole.0,
                whole.1,
                (rows, columns, block),
                (first as nat, n as nat),
                shift,
                r,
                c,
            );
            lemma_block_of(first * rows + r, c, columns / block, block);
            assert(rows * columns / 2 == bytes);
            assert(first * rows + r == r + first * rows);
        } else {
            lemma_mul_inequality(r + 1, n * rows, columns as int);
            lemma_mul_is_distributive_add_other_way(columns as int, r, 1);
            assert(r * columns + c < (n * rows) * columns);
            assert((first * rows) * columns == 2 * (first * bytes));
            assert forall|i: int| 0 <= i < own.len() implies own[i] == #[trigger] powers[i + first
                * scales] by {
                assert(kept.1[i] == whole.1[i + first * scales]);
            }
            lemma_number(
                (whole.0, powers),
                (kept.0, own),
                columns,
                block,
                (r, c),
                (first * rows, first * bytes, first * scales),
            );
        }
    }
    assert(mine =~= theirs);
}

/// What part `k` takes of weight `i`, as a run of the experts, and how long it is.
pub proof fn lemma_run_cut(
    z: RoundedWords,
    b: Seq<nat>,
    w: nat,
    form: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
    i: int,
)
    requires
        bounds_ok(b),
        0 <= k < b.len() - 1,
        weights_long(z, b, w, cs),
        3 <= i < 7,
    ensures
        form == 0 ==> part_reads(z, b, w, form, cs, k)[i][0] == cs[i][0].subrange(
            (b[k] * w) * z.unit(i) as int,
            (b[k + 1] * w) * z.unit(i) as int,
        ),
        (b[k + 1] * w) * z.unit(i) <= cs[i][0].len(),
        part_reads(z, b, w, form, cs, k)[i][0].len() == ((b[k + 1] - b[k]) * w) * z.unit(i),
{
    reveal(weights_long);
    let c = z.cuts(b, w, i);
    lemma_one_row_cut(c, cs[i][0], k);
    lemma_cut_bounds(c, k);
    lemma_own_count(b, w, k, 0);
    lemma_run_of(b[k] as int, w, z.unit(i));
    lemma_run_of(b[k + 1] as int, w, z.unit(i));
    lemma_run_of(b[k + 1] - b[k], w, z.unit(i));
}

/// **The operator accepts the scales that part `k` reads exactly where it accepts that run of the
/// whole's**, whichever form they have.
proof fn lemma_scale_run(
    z: RoundedWords,
    b: Seq<nat>,
    w: nat,
    form: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
    i: int,
)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(form),
        bounds_ok(b),
        0 <= k < b.len() - 1,
        weights_long(z, b, w, cs),
        i == 4 || i == 6,
    ensures
        ({
            let (mine, run) = (
                part_reads(z, b, w, form, cs, k)[i][0],
                ((b[k] * w) * z.unit(i) as int, (b[k + 1] * w) * z.unit(i) as int),
            );
            &&& 0 <= run.0 <= run.1 <= cs[i][0].len()
            &&& z.cuts(b, w, i).cut(cs[i][0], k) == cs[i][0].subrange(run.0, run.1)
            &&& scales_ok(mine, z.less(form), z.shift) <==> scales_ok(
                z.cuts(b, w, i).cut(cs[i][0], k),
                0,
                z.shift,
            )
        }),
{
    reveal(weights_long);
    let (t, c, u) = (cs[i][0], z.cuts(b, w, i), z.unit(i));
    lemma_one_row_cut(c, t, k);
    lemma_cut_bounds(c, k);
    lemma_run_of(b[k] as int, w, u);
    lemma_run_of(b[k + 1] as int, w, u);
    let (first, count) = (b[k] * w, ((b[k + 1] - b[k]) * w) as nat);
    lemma_own_count(b, w, k, 0);
    lemma_mul_nonnegative(first as int, u as int);
    if form == 1 {
        let (rows, groups) = (z.shape(i - 1).0, z.groups(i - 1));
        lemma_shapes(z);
        lemma_some_scales(z);
        assert(rows * groups == u && first + count == b[k + 1] * w);
        assert(groups >= 1) by {
            if groups == 0 {
                vstd::arithmetic::mul::lemma_mul_basics(rows as int);
            }
        }
        lemma_scales_taken_alike(t, rows, groups, first, count, z.shift);
        assert(taken_scales(t, u, first, count) == c.cut(t, k));
    }
}

/// **What part `k` adds for the `j`-th chosen expert**: what the whole adds, where the part has the
/// expert, and nothing otherwise.
proof fn lemma_part_adds(
    z: RoundedWords,
    b: Seq<nat>,
    h: ExpertShare,
    cs: Seq<Seq<Tensor>>,
    k: int,
    j: int,
    e: int,
)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(h.form),
        bounds_ok(b),
        0 <= k < b.len() - 1,
        weights_long(z, b, h.w, cs),
        cs[0][0].len() == z.width,
        0 <= e < z.width,
    ensures
        expert_part(z.part(h.from, b, h.w, h.form, k), part_reads(z, b, h.w, h.form, cs, k), j, e)
            == if has_expert(b, h.w, k, cs[1][0][j].floor() - h.from) {
            expert_part(z.words(h.from, b.last() * h.w, 0), cs, j, e)
        } else {
            0real
        },
{
    reveal(weights_long);
    reveal(expert_inside);
    let (from, w, form) = (h.from, h.w, h.form);
    let (all, own) = (z.words(from, b.last() * w, 0), z.part(from, b, w, form, k));
    let ins = part_reads(z, b, w, form, cs, k);
    let (first, last, p) = (b[k] * w, b[k + 1] * w, cs[1][0][j].floor() - from);
    lemma_own_count(b, w, k, p);
    lemma_units(z);
    assert(ins[0] == cs[0] && ins[1] == cs[1] && ins[2] == cs[2]);
    assert(ins[1][0][j].floor() - (from + first) == p - first);
    if has_expert(b, w, k, p) {
        let q = p - first;
        lemma_run_cut(z, b, w, form, cs, k, 3);
        lemma_run_cut(z, b, w, form, cs, k, 4);
        lemma_run_cut(z, b, w, form, cs, k, 5);
        lemma_run_cut(z, b, w, form, cs, k, 6);
        let (s4, s6) = (
            scale_powers(ins[4][0], z.less(form), z.shift),
            scale_powers(ins[6][0], z.less(form), z.shift),
        );
        let (t4, t6) = (scale_powers(cs[4][0], 0, z.shift), scale_powers(cs[6][0], 0, z.shift));
        let count = ((b[k + 1] - b[k]) * w) as nat;
        assert(count == last - first);
        assert(taken_off(own) == z.less(form) && taken_off(all) == 0 && own[13] == z.shift
            && all[13] == z.shift);
        assert(0 <= first <= last);
        lemma_shapes(z);
        let (up, down) = ((form, 2 * z.inner), (form, z.width));
        let (whole_up, whole_down) = ((0nat, 2 * z.inner), (0nat, z.width));
        let x = mx_row(cs[0][0], z.group, 8, z.least);
        // The gate and the up of an expert are 2 inner rows of the first weight.
        let two = (2 * z.inner) as int;
        assert(x.len() == z.width);
        lemma_mul_is_associative(z.block as int, 2, z.unit(6) as int);
        lemma_mul_is_commutative(z.block as int, 2);
        lemma_mul_is_associative(2, z.block as int, z.unit(6) as int);
        lemma_mul_is_associative(2, z.inner as int, z.width as int);
        assert(two * z.width == 2 * z.unit(3));
        assert(two * z.width == z.block * z.unit(4));
        assert forall|r: int| 0 <= r < (last - first) * two implies #[trigger] fp4_dot(
            up,
            ins[3][0],
            s4,
            z.block,
            r,
            x,
        ) == fp4_dot(whole_up, cs[3][0], t4, z.block, r + first * two, x) by {
            lemma_dot(
                (cs[3][0], cs[4][0]),
                (ins[3][0], ins[4][0]),
                (2 * z.inner, z.unit(3), z.unit(4)),
                (form, z.block, z.shift),
                (first, last),
                r,
                x,
            );
        }
        let (mine, theirs) = (expert_inside(own, ins, q), expert_inside(all, cs, p));
        assert forall|i: int| 0 <= i < z.inner implies mine[i] == theirs[i] by {
            lemma_place(q, first as int, last as int, z.inner as int, i);
            assert(fp4_dot(up, ins[3][0], s4, z.block, 2 * q * z.inner + i, x) == fp4_dot(
                whole_up,
                cs[3][0],
                t4,
                z.block,
                2 * p * z.inner + i,
                x,
            ));
            assert(fp4_dot(up, ins[3][0], s4, z.block, (2 * q + 1) * z.inner + i, x) == fp4_dot(
                whole_up,
                cs[3][0],
                t4,
                z.block,
                (2 * p + 1) * z.inner + i,
                x,
            ));
        }
        assert(mine =~= theirs);
        // The down of an expert is `width` rows of the third weight.
        let y = exact_row(theirs, z.group);
        assert(own[6] == z.group && all[6] == z.group && y.len() == z.inner);
        lemma_mul_is_commutative(z.inner as int, z.width as int);
        lemma_mul_inequality(q + 1, last - first, z.width as int);
        lemma_mul_is_distributive_add_other_way(z.width as int, q, 1);
        lemma_mul_is_distributive_add_other_way(z.width as int, q, first as int);
        lemma_mul_nonnegative(q, z.width as int);
        assert(z.width * z.inner == 2 * z.unit(5) && z.width * z.inner == z.block * z.unit(6));
        assert(0 <= q * z.width + e < (last - first) * z.width);
        lemma_dot(
            (cs[5][0], cs[6][0]),
            (ins[5][0], ins[6][0]),
            (z.width, z.unit(5), z.unit(6)),
            (form, z.block, z.shift),
            (first, last),
            q * z.width + e,
            y,
        );
        assert(q * z.width + e + first * z.width == p * z.width + e);
    }
}

/// Rows `i` of the gate and of the up of expert `q` of a run are among the run's rows. In the whole
/// they are the rows of the expert `first` experts further on.
proof fn lemma_place(q: int, first: int, last: int, inner: int, i: int)
    requires
        0 <= q < last - first,
        0 <= i < inner,
    ensures
        0 <= 2 * q * inner + i < (last - first) * (2 * inner),
        0 <= (2 * q + 1) * inner + i < (last - first) * (2 * inner),
        2 * q * inner + i + first * (2 * inner) == 2 * (q + first) * inner + i,
        (2 * q + 1) * inner + i + first * (2 * inner) == (2 * (q + first) + 1) * inner + i,
{
    let (n, qi, fi) = (last - first, q * inner, first * inner);
    lemma_mul_is_associative(2, q, inner);
    lemma_mul_is_associative(2, q + first, inner);
    lemma_mul_is_distributive_add_other_way(inner, q, first);
    lemma_mul_is_distributive_add_other_way(inner, 2 * q, 1);
    lemma_mul_is_distributive_add_other_way(inner, 2 * (q + first), 1);
    lemma_scaled(first, inner, 2);
    lemma_scaled(n, inner, 2);
    lemma_mul_inequality(q + 1, n, inner);
    lemma_mul_is_distributive_add_other_way(inner, q, 1);
    lemma_mul_nonnegative(q, inner);
}

/// Number `e` of the result, summed as the operator's meaning sums it.
spec fn added(v: Seq<nat>, ins: Seq<Seq<Tensor>>, chosen: nat, e: int) -> real {
    sum_range(|j: int| expert_part(v, ins, j, e), 0, chosen as int)
}

/// **Each number of the whole is the sum of the parts' numbers there.**
proof fn lemma_number_adds(
    z: RoundedWords,
    from: nat,
    b: Seq<nat>,
    w: nat,
    form: nat,
    cs: Seq<Seq<Tensor>>,
    e: int,
)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(form),
        bounds_ok(b),
        weights_long(z, b, w, cs),
        cs[0][0].len() == z.width,
        0 <= e < z.width,
    ensures
        added(z.words(from, b.last() * w, 0), cs, z.chosen, e) == sum_range(
            |k: int|
                added(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k), z.chosen, e),
            0,
            b.len() - 1,
        ),
{
    let (n, chosen, all) = (b.len() - 1, z.chosen as int, z.words(from, b.last() * w, 0));
    let f = |k: int, j: int|
        expert_part(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k), j, e);
    lemma_sum_range_swap(f, n, chosen);
    let by_part = |k: int| sum_range(|j: int| f(k, j), 0, chosen);
    let parts = |k: int|
        added(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k), z.chosen, e);
    assert forall|k: int| 0 <= k < n implies #[trigger] by_part(k) == parts(k) by {
        lemma_sum_range_ext(
            |j: int| f(k, j),
            |j: int|
                expert_part(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k), j, e),
            0,
            chosen,
        );
    }
    lemma_sum_range_ext(by_part, parts, 0, n);
    let by_expert = |j: int| sum_range(|k: int| f(k, j), 0, n);
    let whole = |j: int| expert_part(all, cs, j, e);
    assert forall|j: int| 0 <= j < chosen implies #[trigger] by_expert(j) == whole(j) by {
        let p = cs[1][0][j].floor() - from;
        let g = |k: int| f(k, j);
        assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == if has_expert(b, w, k, p) {
            whole(j)
        } else {
            0real
        } by {
            lemma_part_adds(z, b, ExpertShare { from, w, form }, cs, k, j, e);
        }
        if 0 <= p < b.last() * w {
            let k = lemma_one_holder(b, w, p);
            assert forall|q: int| 0 <= q < n && q != k implies #[trigger] g(q) == 0real by {
                assert(!has_expert(b, w, q, p));
            }
            lemma_sum_range_one(g, 0, n, k);
        } else {
            assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == 0real by {
                lemma_own_count(b, w, k, p);
            }
            lemma_sum_range_zero(g, 0, n);
        }
    }
    lemma_sum_range_ext(by_expert, whole, 0, chosen);
}

/// **A part has a value exactly where the lengths are the whole's and the operator accepts the
/// scales of the part's experts**, for weights as long as all the parts' together.
pub proof fn lemma_part_fits(
    z: RoundedWords,
    from: nat,
    b: Seq<nat>,
    w: nat,
    form: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(form),
        bounds_ok(b),
        0 <= k < b.len() - 1,
        weights_long(z, b, w, cs),
    ensures
        experts_fit(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k)) <==> lens_fit(
            z.words(from, b.last() * w, 0),
            cs,
        ) && run_scales_ok(z, b, w, cs, k),
{
    reveal(weights_long);
    reveal(lens_fit);
    let (all, own, ins) = (
        z.words(from, b.last() * w, 0),
        z.part(from, b, w, form, k),
        part_reads(z, b, w, form, cs, k),
    );
    let count = ((b[k + 1] - b[k]) * w) as nat;
    reveal(experts_fit);
    lemma_own_count(b, w, k, 0);
    lemma_lens(z, from, b.last() * w, 0);
    lemma_lens(z, from + b[k] * w, count, form);
    let (x, y) = (expert_lens(all), expert_lens(own));
    assert forall|i: int| 0 <= i < 3 implies x[i] == #[trigger] y[i] by {
        assert(x.take(3)[i] == x[i] && y.take(3)[i] == y[i]);
    }
    assert forall|i: int| 3 <= i < 7 implies (#[trigger] ins[i]).len() == 1 && ins[i][0].len()
        == y[i] && cs[i][0].len() == x[i] by {
        lemma_run_cut(z, b, w, form, cs, k, i);
        lemma_run_of(b.last() as int, w, z.unit(i));
    }
    lemma_scale_run(z, b, w, form, cs, k, 4);
    lemma_scale_run(z, b, w, form, cs, k, 6);
    assert(taken_off(own) == z.less(form) && own[13] == z.shift);
    // Each part reads the whole choice, among all experts.
    assert(ins[1] == cs[1] && own[0] == all[0]);
    if lens_fit(all, cs) {
        assert forall|i: int| 0 <= i < 7 implies (#[trigger] ins[i]).len() == 1 && ins[i][0].len()
            == y[i] by {
            if i < 3 {
                assert(ins[i] == cs[i] && cs[i].len() == 1);
            }
        }
    }
    if experts_fit(own, ins) {
        assert forall|i: int| 0 <= i < 7 implies (#[trigger] cs[i]).len() == 1 && cs[i][0].len()
            == x[i] by {
            assert(ins[i].len() == 1);
        }
    }
}

/// The operator accepts all the scales of weight `i` exactly where it accepts those of each part's
/// run.
proof fn lemma_all_scales(z: RoundedWords, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>, i: int)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        bounds_ok(b),
        weights_long(z, b, w, cs),
        i == 4 || i == 6,
        z.unit(i) > 0,
    ensures
        scales_ok(cs[i][0], 0, z.shift) <==> forall|k: int|
            0 <= k < b.len() - 1 ==> scales_ok(
                #[trigger] z.cuts(b, w, i).cut(cs[i][0], k),
                0,
                z.shift,
            ),
{
    reveal(weights_long);
    reveal(scales_ok);
    let (t, c, u) = (cs[i][0], z.cuts(b, w, i), z.unit(i) as int);
    assert forall|k: int| scales_ok(t, 0, z.shift) && 0 <= k < b.len() - 1 implies scales_ok(
        #[trigger] c.cut(t, k),
        0,
        z.shift,
    ) by {
        lemma_scale_run(z, b, w, 0, cs, k, i);
        assert forall|j: int| 0 <= j < c.cut(t, k).len() implies is_scale(
            (#[trigger] c.cut(t, k)[j]).floor() + 0,
            z.shift,
        ) by {
            assert(c.cut(t, k)[j] == t[(b[k] * w) * u + j]);
        }
    }
    if forall|k: int| 0 <= k < b.len() - 1 ==> scales_ok(#[trigger] c.cut(t, k), 0, z.shift) {
        assert forall|j: int| 0 <= j < t.len() implies is_scale(
            (#[trigger] t[j]).floor() + 0,
            z.shift,
        ) by {
            let p = j / u;
            lemma_run_of(b.last() as int, w, z.unit(i));
            lemma_fundamental_div_mod(j, u);
            lemma_mul_is_commutative(p, u);
            vstd::arithmetic::div_mod::lemma_mod_bound(j, u);
            lemma_mul_is_commutative((b.last() * w) as int, u);
            lemma_multiply_divide_lt(j, u, (b.last() * w) as int);
            vstd::arithmetic::div_mod::lemma_div_pos_is_pos(j, u);
            let k = lemma_one_holder(b, w, p);
            lemma_own_count(b, w, k, p);
            lemma_scale_run(z, b, w, 0, cs, k, i);
            let (lo, hi) = (b[k] * w, b[k + 1] * w);
            lemma_mul_inequality(lo as int, p, u);
            lemma_mul_inequality(p + 1, hi as int, u);
            lemma_mul_is_distributive_add_other_way(u, p, 1);
            assert(lo * u <= j < hi * u);
            assert(scales_ok(c.cut(t, k), 0, z.shift));
            assert(c.cut(t, k)[j - lo * u] == t[j]);
        }
    }
}

/// **The whole has a value exactly where the lengths are its own and the operator accepts the
/// scales of each part's experts**, for weights as long as all the parts' together.
pub proof fn lemma_whole_fits(z: RoundedWords, from: nat, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        bounds_ok(b),
        weights_long(z, b, w, cs),
    ensures
        experts_fit(z.words(from, b.last() * w, 0), cs) <==> lens_fit(
            z.words(from, b.last() * w, 0),
            cs,
        ) && forall|k: int| 0 <= k < b.len() - 1 ==> #[trigger] run_scales_ok(z, b, w, cs, k),
{
    reveal(weights_long);
    reveal(lens_fit);
    reveal(experts_fit);
    lemma_units(z);
    lemma_some_scales(z);
    lemma_all_scales(z, b, w, cs, 4);
    lemma_all_scales(z, b, w, cs, 6);
    assert(taken_off(z.words(from, b.last() * w, 0)) == 0);
    if forall|k: int| 0 <= k < b.len() - 1 ==> #[trigger] run_scales_ok(z, b, w, cs, k) {
        assert forall|k: int| 0 <= k < b.len() - 1 implies scales_ok(
            #[trigger] z.cuts(b, w, 4).cut(cs[4][0], k),
            0,
            z.shift,
        ) by {
            assert(run_scales_ok(z, b, w, cs, k));
        }
        assert forall|k: int| 0 <= k < b.len() - 1 implies scales_ok(
            #[trigger] z.cuts(b, w, 6).cut(cs[6][0], k),
            0,
            z.shift,
        ) by {
            assert(run_scales_ok(z, b, w, cs, k));
        }
    }
}

/// Each expert has at least one scale in both weights of scales.
pub proof fn lemma_some_scales(z: RoundedWords)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0,
    ensures
        z.unit(4) > 0 && z.unit(6) > 0,
{
    lemma_units(z);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(z.inner as int, z.width as int);
    if z.unit(6) == 0 {
        vstd::arithmetic::mul::lemma_mul_basics(z.block as int);
    }
}

/// Where the whole has a value, its weights are as long as all the parts' together.
pub proof fn lemma_whole_long(z: RoundedWords, from: nat, b: Seq<nat>, w: nat, cs: Seq<Seq<Tensor>>)
    requires
        z.whole_blocks(),
        bounds_ok(b),
        experts_fit(z.words(from, b.last() * w, 0), cs),
    ensures
        weights_long(z, b, w, cs),
        cs[0][0].len() == z.width,
        forall|i: int| 0 <= i < 7 ==> (#[trigger] cs[i]).len() == 1,
{
    reveal(weights_long);
    reveal(experts_fit);
    let lens = expert_lens(z.words(from, b.last() * w, 0));
    lemma_lens(z, from, b.last() * w, 0);
    assert(lens.take(3)[0] == lens[0]);
    assert(cs[0].len() == 1);
    assert forall|i: int| 3 <= i < 7 implies (#[trigger] cs[i]).len() == 1 && cs[i][0].len()
        == z.cuts(b, w, i).width() by {
        lemma_run_of(b.last() as int, w, z.unit(i));
    }
}

/// Where the whole has a value, each part has one, and the weights are as long as all the parts'
/// together.
proof fn lemma_parts_fit(
    z: RoundedWords,
    from: nat,
    b: Seq<nat>,
    w: nat,
    form: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(form),
        bounds_ok(b),
        experts_fit(z.words(from, b.last() * w, 0), cs),
    ensures
        weights_long(z, b, w, cs),
        cs[0][0].len() == z.width,
        forall|k: int|
            0 <= k < b.len() - 1 ==> experts_fit(
                #[trigger] z.part(from, b, w, form, k),
                part_reads(z, b, w, form, cs, k),
            ),
{
    lemma_whole_long(z, from, b, w, cs);
    lemma_whole_fits(z, from, b, w, cs);
    assert forall|k: int| 0 <= k < b.len() - 1 implies experts_fit(
        #[trigger] z.part(from, b, w, form, k),
        part_reads(z, b, w, form, cs, k),
    ) by {
        assert(run_scales_ok(z, b, w, cs, k));
        lemma_part_fits(z, from, b, w, form, cs, k);
    }
}

/// Number `i` of the parts' values adds up to the whole's. `part` is the parts' values as the
/// caller names them, since the solver takes two sums for one only if they are over one function.
proof fn lemma_one_adds(
    z: RoundedWords,
    b: Seq<nat>,
    h: ExpertShare,
    cs: Seq<Seq<Tensor>>,
    part: spec_fn(int) -> Option<Tensor>,
    i: int,
)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(h.form),
        bounds_ok(b),
        RoundedExperts::exact(z.words(h.from, b.last() * h.w, 0), cs) is Some,
        0 <= i < z.width,
        forall|k: int|
            0 <= k < b.len() - 1 ==> experts_fit(
                #[trigger] z.part(h.from, b, h.w, h.form, k),
                part_reads(z, b, h.w, h.form, cs, k),
            ),
        forall|k: int| #[trigger]
            part(k) == RoundedExperts::exact(
                z.part(h.from, b, h.w, h.form, k),
                part_reads(z, b, h.w, h.form, cs, k),
            ),
        weights_long(z, b, h.w, cs) && cs[0][0].len() == z.width,
    ensures
        RoundedExperts::exact(z.words(h.from, b.last() * h.w, 0), cs)->Some_0[i] == sum_range(
            |k: int| part(k)->Some_0[i],
            0,
            b.len() - 1,
        ),
{
    let (from, w, form) = (h.from, h.w, h.form);
    lemma_number_adds(z, from, b, w, form, cs, i);
    let f = |k: int|
        added(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k), z.chosen, i);
    let g = |k: int| part(k)->Some_0[i];
    assert forall|k: int| 0 <= k < b.len() - 1 implies #[trigger] f(k) == g(k) by {
        assert(experts_fit(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k)));
        assert(part(k) == RoundedExperts::exact(
            z.part(from, b, w, form, k),
            part_reads(z, b, w, form, cs, k),
        ));
    }
    lemma_sum_range_ext(f, g, 0, b.len() - 1);
}

/// **The parts add up to the whole, number for number.** Each part has a value where the whole has
/// one.
pub proof fn lemma_experts_add(
    z: RoundedWords,
    from: nat,
    b: Seq<nat>,
    w: nat,
    form: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(form),
        bounds_ok(b),
        RoundedExperts::exact(z.words(from, b.last() * w, 0), cs) is Some,
    ensures
        ({
            let y = RoundedExperts::exact(z.words(from, b.last() * w, 0), cs)->Some_0;
            let part = |k: int|
                RoundedExperts::exact(
                    z.part(from, b, w, form, k),
                    part_reads(z, b, w, form, cs, k),
                );
            &&& y.len() == z.width
            &&& forall|k: int|
                0 <= k < b.len() - 1 ==> (#[trigger] part(k) matches Some(t) && t.len() == z.width)
            &&& forall|i: int|
                0 <= i < y.len() ==> #[trigger] y[i] == sum_range(
                    |k: int| part(k)->Some_0[i],
                    0,
                    b.len() - 1,
                )
        }),
{
    let y = RoundedExperts::exact(z.words(from, b.last() * w, 0), cs)->Some_0;
    let part = |k: int|
        RoundedExperts::exact(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k));
    lemma_parts_fit(z, from, b, w, form, cs);
    assert forall|k: int| 0 <= k < b.len() - 1 implies (#[trigger] part(k) matches Some(t)
        && t.len() == z.width) by {
        assert(experts_fit(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k)));
    }
    assert forall|i: int| 0 <= i < y.len() implies #[trigger] y[i] == sum_range(
        |k: int| part(k)->Some_0[i],
        0,
        b.len() - 1,
    ) by {
        lemma_one_adds(z, b, ExpertShare { from, w, form }, cs, part, i);
    }
}

} // verus!
