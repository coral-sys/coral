//! The split of a rotation by heads. All heads of a place are turned by the same angles, so a part
//! reads its own heads, and the angles whole. Each op says how the angles turn a head ([`Turns`]):
//! as two halves, or in pairs of neighbouring entries.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
#[cfg(verus_keep_ghost)]
use coral_math::runs::lemma_scale_mono;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_nat_distrib, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::vector::turned;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{
    by_row, lemma_by_row, lemma_by_row_at, lemma_by_row_ext, lemma_by_row_len, lemma_by_row_lens,
    single,
};
use coral_op_dense::rotate::{Rotate, RotatePairs};
#[cfg(verus_keep_ghost)]
use coral_op_dense::rotate::{turned_heads, turned_pair_heads, turned_pairs};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::opt_ops;
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::At;
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use coral_graph_ir::plugin::list::Named;
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Runs of heads
/// The run of heads `a .. a + n` of a row built head by head is the row built from those heads
/// alone.
pub proof fn lemma_heads_run(heads: nat, dim: nat, f: spec_fn(nat) -> Tensor, a: nat, n: nat)
    requires
        a + n <= heads,
    ensures
        by_row(n, dim, |h: nat| f(a + h)) == by_row(heads, dim, f).subrange(
            (a * dim) as int,
            ((a + n) * dim) as int,
        ),
{
    let g = |h: nat| f(a + h);
    let (s, t) = (by_row(n, dim, g), by_row(heads, dim, f));
    lemma_by_row_len(n, dim, g);
    lemma_by_row_len(heads, dim, f);
    lemma_nat_distrib(a + n, a, n, dim);
    lemma_nat_distrib(heads, a + n, (heads - (a + n)) as nat, dim);
    assert forall|i: int| 0 <= i < n * dim implies s[i] == t[a * dim + i] by {
        lemma_index_digits(i as nat, n, dim);
        let (h, c) = ((i / dim as int) as nat, (i % dim as int) as nat);
        lemma_by_row_at(n, dim, g, h, c);
        lemma_by_row_at(heads, dim, f, a + h, c);
        lemma_nat_distrib(a + h, a, h, dim);
    }
    assert(s =~= t.subrange((a * dim) as int, ((a + n) * dim) as int));
}

/// Head `h` of the run of heads `a .. a + n` is head `a + h` of the whole row.
pub proof fn lemma_head_of_run(v: Tensor, heads: nat, dim: nat, a: nat, n: nat, h: nat)
    requires
        v.len() == heads * dim,
        a + n <= heads,
        h < n,
    ensures
        row(v.subrange((a * dim) as int, ((a + n) * dim) as int), dim, h) == row(v, dim, a + h),
{
    lemma_nat_distrib(a + n, a, n, dim);
    lemma_nat_distrib(heads, a + n, (heads - (a + n)) as nat, dim);
    lemma_nat_distrib(a + h, a, h, dim);
    let s = v.subrange((a * dim) as int, ((a + n) * dim) as int);
    lemma_row(s, n, dim, h);
    lemma_row(v, heads, dim, a + h);
    assert(row(s, dim, h) =~= row(v, dim, a + h));
}

// ---------------------------------------------------------------- The rotation
/// How a head is turned.
pub ghost struct Turning {
    /// How many cosines a place has, and how many sines.
    pub angles: nat,
    /// The turned head, from the head and the cosines and sines of its place.
    pub turn: spec_fn(Tensor, Tensor, Tensor) -> Tensor,
}

/// One place: every head turned by the same angles.
// verus-lint: allow(no-new-open-spec): what the op computes, by name; the op's lemma unfolds it
pub open spec fn heads_turned(
    t: Turning,
    x: Tensor,
    c: Tensor,
    s: Tensor,
    heads: nat,
    dim: nat,
) -> Tensor {
    by_row(heads, dim, |h: nat| (t.turn)(row(x, dim, h), c, s))
}

/// The rotation for the sizes `z` (places, heads, entries of a head), place by place.
// verus-lint: allow(no-new-open-spec): what the op computes, by name; the op's lemma unfolds it
pub open spec fn rotated(
    t: Turning,
    z: (nat, nat, nat),
    v: Tensor,
    c: Tensor,
    s: Tensor,
) -> Tensor {
    by_row(
        z.0,
        z.1 * z.2,
        |p: nat|
            heads_turned(
                t,
                row(v, z.1 * z.2, p),
                row(c, t.angles, p),
                row(s, t.angles, p),
                z.1,
                z.2,
            ),
    )
}

/// The rotation's value. It exists only for three inputs with the lengths that `z` and `t` give.
// verus-lint: allow(no-new-open-spec): what the op computes, by name; the op's lemma unfolds it
pub open spec fn rotated_value(t: Turning, z: (nat, nat, nat), ins: Seq<Seq<Tensor>>) -> Option<
    Tensor,
> {
    if single(ins, 3) && ins[0][0].len() == z.0 * (z.1 * z.2) && ins[1][0].len() == z.0 * t.angles
        && ins[2][0].len() == z.0 * t.angles {
        Some(rotated(t, z, ins[0][0], ins[1][0], ins[2][0]))
    } else {
        None
    }
}

/// **An op that turns every head of a place by the same angles.** Its words are the places, the
/// heads, the entries of a head and the format. Its inputs are the heads, the cosines and the
/// sines.
pub trait Turns: OpSpec {
    /// How the op turns a head of `dim` entries.
    spec fn turning(dim: nat) -> Turning;

    /// `turning` gives the op's value.
    proof fn lemma_turns(z: (nat, nat, nat), f: nat, ins: Seq<Seq<Tensor>>)
        ensures
            Self::exact(seq![z.0, z.1, z.2, f], ins) == rotated_value(Self::turning(z.2), z, ins),
    ;
}

/// `coral/rotate`: turns each entry together with the one half a head away. Each entry has its own
/// cosine and sine.
impl Turns for Rotate {
    open spec fn turning(dim: nat) -> Turning {
        Turning { angles: dim, turn: |x: Tensor, c: Tensor, s: Tensor| turned(x, c, s) }
    }

    proof fn lemma_turns(z: (nat, nat, nat), f: nat, ins: Seq<Seq<Tensor>>) {
        let t = Self::turning(z.2);
        let at = |k: int, width: nat, p: nat| row(ins[k][0], width, p);
        let g = |p: nat| turned_heads(at(0, z.1 * z.2, p), at(1, z.2, p), at(2, z.2, p), z.1, z.2);
        let h = |p: nat|
            heads_turned(
                t,
                row(ins[0][0], z.1 * z.2, p),
                row(ins[1][0], z.2, p),
                row(ins[2][0], z.2, p),
                z.1,
                z.2,
            );
        assert forall|p: nat| p < z.0 implies #[trigger] g(p) == h(p) by {
            let (x, c, s) = (at(0, z.1 * z.2, p), at(1, z.2, p), at(2, z.2, p));
            lemma_by_row_ext(
                z.1,
                z.2,
                |e: nat| turned(row(x, z.2, e), c, s),
                |e: nat| (t.turn)(row(x, z.2, e), c, s),
            );
        }
        lemma_by_row_ext(z.0, z.1 * z.2, g, h);
    }
}

/// `coral/rotate-pairs`: turns neighbouring entries together, in pairs. Each pair has one cosine
/// and one sine.
impl Turns for RotatePairs {
    open spec fn turning(dim: nat) -> Turning {
        Turning { angles: dim / 2, turn: |x: Tensor, c: Tensor, s: Tensor| turned_pairs(x, c, s) }
    }

    proof fn lemma_turns(z: (nat, nat, nat), f: nat, ins: Seq<Seq<Tensor>>) {
        let (t, half) = (Self::turning(z.2), z.2 / 2);
        let at = |k: int, width: nat, p: nat| row(ins[k][0], width, p);
        let g = |p: nat|
            turned_pair_heads(at(0, z.1 * z.2, p), at(1, half, p), at(2, half, p), z.1, z.2);
        let h = |p: nat|
            heads_turned(
                t,
                row(ins[0][0], z.1 * z.2, p),
                row(ins[1][0], half, p),
                row(ins[2][0], half, p),
                z.1,
                z.2,
            );
        assert forall|p: nat| p < z.0 implies #[trigger] g(p) == h(p) by {
            let (x, c, s) = (at(0, z.1 * z.2, p), at(1, half, p), at(2, half, p));
            lemma_by_row_ext(
                z.1,
                z.2,
                |e: nat| turned_pairs(row(x, z.2, e), c, s),
                |e: nat| (t.turn)(row(x, z.2, e), c, s),
            );
        }
        lemma_by_row_ext(z.0, z.1 * z.2, g, h);
    }
}

/// Op `o` is an `F` for `places` rows of `heads` heads of `dim` entries, in some format.
#[verifier::opaque]
pub open spec fn is_rotate<F: Named>(
    x: SplitAxis,
    o: OpId,
    places: nat,
    heads: nat,
    dim: nat,
) -> bool {
    exists|f: nat| op_is::<F>(x.ops@, o, #[trigger] seq![places, heads, dim, f])
}

/// Op `o` is the rotation that `is_rotate` describes.
pub fn check_rotate<F: Named>(x: &SplitAxis, o: u64, places: u64, heads: u64, dim: u64) -> (r: bool)
    ensures
        r ==> is_rotate::<F>(*x, OpId(o as nat), places as nat, heads as nat, dim as nat),
{
    proof {
        reveal(is_rotate);
    }
    let f = word_of(x.ops, o, 3);
    let words = [places, heads, dim, f];
    let r = check_op_is::<F>(x.ops, o, &words);
    assert(attr_words(words@) =~= seq![places as nat, heads as nat, dim as nat, f as nat]);
    r
}

/// What such an op computes.
proof fn lemma_rotate_means<O: At<F, R>, F: Turns, R>(
    x: SplitAxis,
    o: OpId,
    z: (nat, nat, nat),
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        is_rotate::<F>(x, o, z.0, z.1, z.2),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(o, ins) == rotated_value(
            F::turning(z.2),
            z,
            ins,
        ),
{
    reveal(is_rotate);
    let f = choose|f: nat| op_is::<F>(x.ops@, o, #[trigger] seq![z.0, z.1, z.2, f]);
    lemma_row_means::<O, F, R>(x.ops@, o, seq![z.0, z.1, z.2, f], ins);
    F::lemma_turns(z, f, ins);
}

/// The split's ops. Each part is a rotation of its own heads. It reads those heads, and the angles
/// whole. A unit is `n` heads.
#[verifier::opaque]
pub open spec fn rotate_ops<F: Named>(
    x: SplitAxis,
    u: PartUseData,
    z: (nat, nat, nat),
    n: nat,
) -> bool {
    &&& z.1 == x.extent * n
    &&& is_rotate::<F>(x, OpId(u.op as nat), z.0, z.1, z.2)
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> is_rotate::<F>(
            x,
            OpId(#[trigger] u.ops@[k] as nat),
            z.0,
            x.width(k, n),
            z.2,
        )
    &&& u.in_slices@.len() == 3 && u.in_slices@[1] is None && u.in_slices@[2] is None
    &&& u.in_slices@[0] matches Some(l) && slices_are(x, l.ops@, z.0, n * z.2)
}

/// Every part is a rotation of its heads.
pub fn check_rotate_parts<F: Named>(
    x: &SplitAxis,
    u: &PartUseData,
    places: u64,
    dim: u64,
    n: u64,
) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> is_rotate::<F>(
                *x,
                OpId(#[trigger] u.ops@[k] as nat),
                places as nat,
                x.width(k, n as nat),
                dim as nat,
            ),
{
    let m = x.parts.len();
    if u.ops.len() != m {
        return false;
    }
    let mut k: usize = 0;
    while k < m
        invariant
            x.wf(),
            m == x.parts@.len(),
            u.ops@.len() == m,
            k <= m,
            forall|i: int|
                0 <= i < k ==> is_rotate::<F>(
                    *x,
                    OpId(#[trigger] u.ops@[i] as nat),
                    places as nat,
                    x.width(i, n as nat),
                    dim as nat,
                ),
        decreases m - k,
    {
        let heads = match x.run(k, n) {
            Some((_, h)) => h,
            None => return false,
        };
        if !check_rotate::<F>(x, u.ops[k], places, heads, dim) {
            return false;
        }
        k += 1;
    }
    true
}

/// The bounds of part `k`, counted in heads: it starts at head `b[k] * n` and has
/// `(b[k + 1] - b[k]) * n` heads. A unit is `n` heads of `dim` entries.
pub proof fn lemma_head_bounds(c: Cuts, n: nat, dim: nat, k: int)
    requires
        c.wf(),
        c.w == n * dim,
        0 <= k < c.n(),
    ensures
        c.width() == (c.extent() * n) * dim,
        c.part_width(k) == ((c.b[k + 1] - c.b[k]) * n) as nat * dim,
        c.b[k] * c.w == (c.b[k] * n) * dim,
        c.b[k + 1] * c.w == (c.b[k + 1] * n) * dim,
        c.b[k + 1] * n == c.b[k] * n + ((c.b[k + 1] - c.b[k]) * n) as nat,
        c.b[k + 1] * n <= c.extent() * n,
        c.b[k + 1] >= c.b[k],
{
    lemma_cut_bounds(c, k);
    let (e, lo, hi) = (c.extent(), c.b[k], c.b[k + 1]);
    vstd::arithmetic::mul::lemma_mul_is_associative(e as int, n as int, dim as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(lo as int, n as int, dim as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(hi as int, n as int, dim as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(hi - lo, n as int, dim as int);
    lemma_scale_mono(lo, hi, n);
    lemma_scale_mono(hi, e, n);
}

/// **The rotation of part `k`'s heads is part `k` of the whole rotation.**
proof fn lemma_rotate_part(
    w: Turning,
    c: Cuts,
    z: (nat, nat, nat),
    n: nat,
    t: (Tensor, Tensor, Tensor),
    k: int,
)
    requires
        c.wf(),
        c.rows == z.0 && c.w == n * z.2 && z.1 == c.extent() * n,
        0 <= k < c.n(),
        t.0.len() == z.0 * (z.1 * z.2),
    ensures
        rotated(w, (z.0, ((c.b[k + 1] - c.b[k]) * n) as nat, z.2), c.cut(t.0, k), t.1, t.2)
            == c.cut(rotated(w, z, t.0, t.1, t.2), k),
{
    let (m, dim) = (((c.b[k + 1] - c.b[k]) * n) as nat, z.2);
    let y = rotated(w, z, t.0, t.1, t.2);
    lemma_head_bounds(c, n, dim, k);
    let f = |p: nat|
        heads_turned(
            w,
            row(c.cut(t.0, k), m * dim, p),
            row(t.1, w.angles, p),
            row(t.2, w.angles, p),
            m,
            dim,
        );
    let g = |p: nat| c.piece(y, k, p);
    assert forall|p: nat| p < z.0 implies #[trigger] f(p) == g(p) by {
        lemma_rotate_row(w, c, z, n, t, k, p);
    }
    lemma_by_row_ext(z.0, m * dim, f, g);
}

/// `lemma_rotate_part` for one place `p`.
proof fn lemma_rotate_row(
    w: Turning,
    c: Cuts,
    z: (nat, nat, nat),
    n: nat,
    t: (Tensor, Tensor, Tensor),
    k: int,
    p: nat,
)
    requires
        c.wf(),
        c.rows == z.0 && c.w == n * z.2 && z.1 == c.extent() * n,
        0 <= k < c.n(),
        t.0.len() == z.0 * (z.1 * z.2),
        p < z.0,
    ensures
        ({
            let m = ((c.b[k + 1] - c.b[k]) * n) as nat;
            heads_turned(
                w,
                row(c.cut(t.0, k), m * z.2, p),
                row(t.1, w.angles, p),
                row(t.2, w.angles, p),
                m,
                z.2,
            ) == c.piece(rotated(w, z, t.0, t.1, t.2), k, p)
        }),
{
    let (m, dim, a) = (((c.b[k + 1] - c.b[k]) * n) as nat, z.2, c.b[k] * n);
    let (vp, cp, sp) = (row(t.0, z.1 * dim, p), row(t.1, w.angles, p), row(t.2, w.angles, p));
    lemma_head_bounds(c, n, dim, k);
    lemma_cut_row(c, t.0, k, p);
    lemma_row(t.0, z.0, z.1 * dim, p);
    let whole = |h: nat| (w.turn)(row(vp, dim, h), cp, sp);
    let part = |h: nat| (w.turn)(row(row(c.cut(t.0, k), m * dim, p), dim, h), cp, sp);
    let shifted = |h: nat| whole(a + h);
    assert forall|h: nat| h < m implies #[trigger] part(h) == shifted(h) by {
        lemma_head_of_run(vp, z.1, dim, a, m, h);
    }
    lemma_by_row_ext(m, dim, part, shifted);
    lemma_heads_run(z.1, dim, whole, a, m);
    let rows = |q: nat|
        heads_turned(
            w,
            row(t.0, z.1 * dim, q),
            row(t.1, w.angles, q),
            row(t.2, w.angles, q),
            z.1,
            dim,
        );
    lemma_by_row_len(z.1, dim, whole);
    lemma_by_row(z.0, z.1 * dim, rows, p);
}

/// What part `k` reads, and that its slices are defined.
proof fn lemma_rotate_reads(
    p: OperatorSemantics,
    u: PartUseData,
    c: Cuts,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        single(cs, 3) && cs[0][0].len() == c.rows * c.width(),
        0 <= k < c.n(),
        u.in_slices@.len() == 3 && u.in_slices@[1] is None && u.in_slices@[2] is None,
        u.in_slices@[0] matches Some(l) && takes_cuts(p, coral_graph_ir::data::ops_den(l.ops@), c),
    ensures
        slices_defined(p, u.den(), cs, k),
        part_inputs(p, u.den(), cs, k) == seq![seq![c.cut(cs[0][0], k)], cs[1], cs[2]],
        single(part_inputs(p, u.den(), cs, k), 3),
{
    reveal(slices_defined);
    let po = u.den();
    reveal(single);
    assert(po.in_slices[0] == opt_ops(u.in_slices@[0]) && po.in_slices[1] is None
        && po.in_slices[2] is None);
    lemma_part_reads(p, po, cs, k, 0, c);
    assert(cs[0] =~= seq![cs[0][0]]);
    assert(part_inputs(p, po, cs, k) =~= seq![seq![c.cut(cs[0][0], k)], cs[1], cs[2]]);
}

/// For the inputs `cs`, part `k` is defined and its value is its cut of the whole rotation.
proof fn lemma_rotate_part_at<O: At<F, R> + At<Slice, S>, F: Turns, R, S>(
    x: SplitAxis,
    u: PartUseData,
    z: (nat, nat, nat),
    n: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rotate_ops::<F>(x, u, z, n),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
        0 <= k < u.den().parts.len(),
    ensures
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        part_value(operator_semantics_of::<O>(x.ops@), u.den(), cs, k) == x.cuts(z.0, n * z.2).cut(
            rotated(F::turning(z.2), z, cs[0][0], cs[1][0], cs[2][0]),
            k,
        ),
{
    let (p, po, c, w) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.cuts(z.0, n * z.2),
        F::turning(z.2),
    );
    reveal(rotate_ops);
    lemma_axis_cuts(x, z.0, n * z.2);
    lemma_axis_cuts(x, z.0, n);
    lemma_head_bounds(c, n, z.2, 0);
    lemma_rotate_means::<O, F, R>(x, OpId(u.op as nat), z, cs);
    let t = (cs[0][0], cs[1][0], cs[2][0]);
    lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, z.0, n * z.2);
    lemma_rotate_reads(p, u, c, cs, k);
    assert(po.parts[k] == OpId(u.ops@[k] as nat));
    lemma_head_bounds(c, n, z.2, k);
    assert(x.cuts(z.0, n).part_width(k) == x.width(k, n));
    lemma_by_row_len(z.0, c.part_width(k), |r: nat| c.piece(t.0, k, r));
    lemma_rotate_means::<O, F, R>(
        x,
        po.parts[k],
        (z.0, x.width(k, n), z.2),
        part_inputs(p, po, cs, k),
    );
    lemma_rotate_part(w, c, z, n, t, k);
}

/// For the inputs `cs`, every part's value is its cut of the rotation.
proof fn lemma_rotate_at<O: At<F, R> + At<Slice, S>, F: Turns, R, S>(
    x: SplitAxis,
    u: PartUseData,
    z: (nat, nat, nat),
    n: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rotate_ops::<F>(x, u, z, n),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        cuts_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            x.cuts(z.0, n * z.2),
            cs,
        ),
{
    let (p, po, c, w) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.cuts(z.0, n * z.2),
        F::turning(z.2),
    );
    let y = (p.exact)(OpId(u.op as nat), cs)->Some_0;
    assert(y == rotated(w, z, cs[0][0], cs[1][0], cs[2][0]) && y.len() == c.rows * c.width()) by {
        reveal(rotate_ops);
        lemma_axis_cuts(x, z.0, n * z.2);
        lemma_head_bounds(c, n, z.2, 0);
        lemma_rotate_means::<O, F, R>(x, OpId(u.op as nat), z, cs);
        lemma_by_row_lens();
    }
    // Each claim has a `forall` of its own. In a joint one, only the first claim's term would be a
    // trigger, and the solver would not find the second.
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k) by {
        lemma_rotate_part_at::<O, F, R, S>(x, u, z, n, cs, k);
    }
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_value(p, po, cs, k)
        == c.cut(y, k) by {
        lemma_rotate_part_at::<O, F, R, S>(x, u, z, n, cs, k);
    }
    reveal(cuts_at);
}

/// If part 0 is defined, so is the whole rotation.
proof fn lemma_rotate_whole<O: At<F, R> + At<Slice, S>, F: Turns, R, S>(
    x: SplitAxis,
    u: PartUseData,
    z: (nat, nat, nat),
    n: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rotate_ops::<F>(x, u, z, n),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    reveal(slices_defined);
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), x.cuts(z.0, n * z.2));
    reveal(single);
    reveal(rotate_ops);
    lemma_axis_cuts(x, z.0, n * z.2);
    lemma_head_bounds(c, n, z.2, 0);
    lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, z.0, n * z.2);
    assert(po.in_slices[0] == opt_ops(u.in_slices@[0]) && po.in_slices[1] is None
        && po.in_slices[2] is None);
    let q = part_inputs(p, po, cs, 0);
    assert(po.parts[0] == OpId(u.ops@[0] as nat));
    lemma_rotate_means::<O, F, R>(x, po.parts[0], (z.0, x.width(0, n), z.2), q);
    assert(q[0].len() == cs[0].len() && q[1] == cs[1] && q[2] == cs[2]);
    assert(cs[0].len() == 1 && cs[1].len() == 1 && cs[2].len() == 1) by {
        assert(q[0].len() == 1 && q[1].len() == 1 && q[2].len() == 1);
    }
    lemma_part_reads(p, po, cs, 0, 0, c);
    assert((p.exact)(po.in_slices[0]->Some_0[0], seq![seq![cs[0][0]]]) is Some);
    lemma_rotate_means::<O, F, R>(x, OpId(u.op as nat), z, cs);
}

/// **The split of a rotation by heads is exact**: core's statement for the partition.
pub proof fn lemma_rotate_split<O: At<F, R> + At<Slice, S> + At<Concat, C>, F: Turns, R, S, C>(
    x: SplitAxis,
    u: PartUseData,
    z: (nat, nat, nat),
    n: nat,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        rotate_ops::<F>(x, u, z, n),
        outputs_ok(x, u, z.0, n * z.2),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(z.0, n * z.2),
    );
    assert(u.ops@.len() == x.parts@.len()) by {
        reveal(rotate_ops);
    }
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            lemma_rotate_at::<O, F, R, S>(x, u, z, n, cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_rotate_whole::<O, F, R, S>(x, u, z, n, cs);
        }
        reveal(part_implies_whole);
    }
    assert(slices_ok(p, po, seq![c, c, c], c, c.b)) by {
        reveal(rotate_ops);
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, z.0, n * z.2);
        lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, z.0, n * z.2);
        assert(po.in_slices[0] == opt_ops(u.in_slices@[0]) && po.in_slices[1] is None
            && po.in_slices[2] is None);
        reveal(slices_ok);
    }
    lemma_output_closes::<O, S, C>(x, u, z.0, n * z.2, seq![c, c, c]);
}

} // verus!
