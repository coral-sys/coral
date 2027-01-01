//! The split of an attention over ONE key head by its query heads. The whole and every part read
//! all keys, all values and all marks, and a part reads its run of the queries. Every query head
//! reads key head 0, so any runs of the query heads may be taken: this is where
//! [`super::attention`], whose unit never cuts a group of query heads that share a key head, has
//! none to cut.
#[cfg(verus_keep_ghost)]
use crate::partition::attention::*;
use crate::partition::attention::{check_attention, Attends, Reading};
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::law::{check_input, check_outputs, unit_of, PartitionRefusal};
#[cfg(verus_keep_ghost)]
use crate::partition::rotate::{lemma_head_bounds, lemma_head_of_run, lemma_heads_run};
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
use crate::partition::small_ops::*;
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::opt_ops;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{operator_semantics_of, part_use_ok};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::At;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row, lemma_by_row_ext};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use vstd::prelude::*;

verus! {

/// `z` with `heads` query heads, all over one key head.
// verus-lint: allow(no-new-open-spec): what an attention's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn over_one_key(z: Reading, heads: nat) -> Reading {
    Reading { keys: 1, share: heads as u64, ..z }
}

/// The ops of the split. `z.share` is the query heads in a unit of the axis.
#[verifier::opaque]
pub open spec fn one_key_ops<A: Attends>(x: SplitAxis, u: PartUseData, z: Reading) -> bool {
    &&& z.wf() && z.keys == 1 && x.extent * z.share <= u64::MAX
    &&& is_attention::<A>(
        x,
        OpId(u.op as nat),
        over_one_key(z, x.extent as nat * z.share as nat),
        1,
    )
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> is_attention::<A>(
            x,
            OpId(#[trigger] u.ops@[k] as nat),
            over_one_key(z, x.width(k, z.share as nat)),
            1,
        )
    &&& u.in_slices@.len() == 3 + z.skip
    &&& u.in_slices@[0] matches Some(l) && slices_are(
        x,
        l.ops@,
        z.places as nat,
        z.share as nat * z.dim as nat,
    )
    &&& u.in_slices@[1] is None && u.in_slices@[2] is None
    &&& z.skip == 1 ==> u.in_slices@[3] is None
}

// ---------------------------------------------------------------- The check
/// `z` with `heads` query heads over one key head.
fn with_heads(z: Reading, heads: u64) -> (r: Reading)
    ensures
        r == over_one_key(z, heads as nat),
        heads == 1 * r.heads() && 1 == 1 * r.keys,
{
    let r = Reading {
        places: z.places,
        dim: z.dim,
        mask: z.mask,
        window: z.window,
        skip: z.skip,
        keys: 1,
        share: heads,
        divisor: z.divisor,
    };
    proof {
        vstd::arithmetic::mul::lemma_mul_basics(heads as int);
    }
    r
}

/// Whether this is an attention over one key head whose query heads are to be cut: a cut by key
/// heads, of which there is one, can have one part alone.
pub fn cuts_one_key(x: &SplitAxis, u: &PartUseData) -> bool {
    x.extent > 1 && word_of(x.ops, u.op, 2) == 1
}

/// Checks that every part is an attention of its own run of query heads over one key head.
fn check_one_key_parts<A: Attends>(x: &SplitAxis, u: &PartUseData, z: Reading) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> is_attention::<A>(
                *x,
                OpId(#[trigger] u.ops@[k] as nat),
                over_one_key(z, x.width(k, z.share as nat)),
                1,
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
                0 <= i < k ==> is_attention::<A>(
                    *x,
                    OpId(#[trigger] u.ops@[i] as nat),
                    over_one_key(z, x.width(i, z.share as nat)),
                    1,
                ),
        decreases m - k,
    {
        let heads = match x.run(k, z.share) {
            Some((_, h)) => h,
            None => return false,
        };
        if !check_attention::<A>(x, u.ops[k], with_heads(z, heads), heads, 1, Ghost(1)) {
            return false;
        }
        k += 1;
    }
    true
}

/// **Checks the split of an attention over one key head by its query heads**, where the whole and
/// every part are an `A`. The keys, the values and the marks, if it has them, are read whole.
pub fn check_one_key<A: Attends>(x: &SplitAxis, u: &PartUseData, divisor: u64) -> (r: Result<
    Reading,
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
    ensures
        r matches Ok(z) ==> one_key_ops::<A>(*x, *u, z) && outputs_ok(
            *x,
            *u,
            z.places as nat,
            z.share as nat * z.dim as nat,
        ),
{
    let at = |j: usize| -> (v: u64) { word_of(x.ops, u.op, j) };
    let heads = at(1);
    let share = match unit_of(heads, x.extent) {
        Some(s) => s,
        None => return Err(PartitionRefusal::UnevenUnits),
    };
    if share == 0 {
        return Err(PartitionRefusal::UnevenUnits);
    }
    let z = Reading {
        places: at(0),
        dim: at(3),
        mask: at(4),
        window: at(5),
        skip: at(6),
        keys: 1,
        share,
        divisor,
    };
    if z.skip > 1 || !check_attention::<A>(x, u.op, with_heads(z, heads), heads, 1, Ghost(1)) {
        return Err(PartitionRefusal::UnknownSplit);
    }
    let w = match product(share, z.dim) {
        Some(w) => w,
        None => return Err(PartitionRefusal::TooLarge),
    };
    if !check_one_key_parts::<A>(x, u, z) {
        return Err(PartitionRefusal::PartOp);
    }
    if u.in_slices.len() != 3 + z.skip as usize || u.in_slices[1].is_some()
        || u.in_slices[2].is_some() || (z.skip == 1 && u.in_slices[3].is_some()) {
        return Err(PartitionRefusal::InputShape);
    }
    check_input(x, &u.in_slices[0], z.places, w)?;
    check_outputs(x, u, z.places, w)?;
    proof {
        reveal(one_key_ops);
    }
    Ok(z)
}

// ---------------------------------------------------------------- One place
/// The words of an attention of `heads` query heads over one key head.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn one_key_heads(z: Reading, heads: nat) -> Heads {
    Heads { places: z.places as nat, heads, kv_heads: 1, dim: z.dim as nat }
}

/// **At one place, the run of query heads `a .. a + n` over the same keys and values is that run of
/// the whole**: each of the heads reads key head 0.
proof fn lemma_one_key_place(
    z: Reading,
    all: nat,
    a: nat,
    n: nat,
    q: Tensor,
    kv: (Seq<Tensor>, Seq<Tensor>),
    at: Seq<nat>,
)
    requires
        a + n <= all,
        q.len() == all * z.dim,
    ensures
        ({
            let (lo, hi) = (a * z.dim, (a + n) * z.dim);
            attended(one_key_heads(z, n), q.subrange(lo as int, hi as int), kv.0, kv.1, at)
                == attended(one_key_heads(z, all), q, kv.0, kv.1, at).subrange(lo as int, hi as int)
        }),
{
    reveal(attended);
    let dim = z.dim as nat;
    let (hw, hp) = (one_key_heads(z, all), one_key_heads(z, n));
    let qp = q.subrange((a * dim) as int, ((a + n) * dim) as int);
    let gw = |h: nat| (h as int / (hw.heads as int / hw.kv_heads as int)) as nat;
    let gp = |h: nat| (h as int / (hp.heads as int / hp.kv_heads as int)) as nat;
    let whole = |h: nat|
        attend_head(
            row(q, hw.dim, h),
            head_rows(kv.0, hw.places, hw.kv_heads * hw.dim, hw.dim, gw(h), at),
            head_rows(kv.1, hw.places, hw.kv_heads * hw.dim, hw.dim, gw(h), at),
        );
    let part = |h: nat|
        attend_head(
            row(qp, hp.dim, h),
            head_rows(kv.0, hp.places, hp.kv_heads * hp.dim, hp.dim, gp(h), at),
            head_rows(kv.1, hp.places, hp.kv_heads * hp.dim, hp.dim, gp(h), at),
        );
    let shifted = |h: nat| whole(a + h);
    assert forall|h: nat| h < n implies #[trigger] part(h) == shifted(h) by {
        lemma_head_of_run(q, all, dim, a, n, h);
        vstd::arithmetic::div_mod::lemma_div_basics(all as int);
        vstd::arithmetic::div_mod::lemma_div_basics(n as int);
        vstd::arithmetic::div_mod::lemma_basic_div(h as int, n as int);
        vstd::arithmetic::div_mod::lemma_basic_div((a + h) as int, all as int);
        assert(gp(h) == 0 && gw(a + h) == 0);
    }
    lemma_by_row_ext(n, dim, part, shifted);
    lemma_heads_run(all, dim, whole, a, n);
}

// ---------------------------------------------------------------- All places
/// The cuts of the queries and of the result.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn query_head_cuts(x: SplitAxis, z: Reading) -> Cuts {
    x.cuts(z.places as nat, z.share as nat * z.dim as nat)
}

/// The query heads of the whole.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn all_heads(x: SplitAxis, z: Reading) -> nat {
    x.extent as nat * z.share as nat
}

/// The first query head of part `k`.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn first_head(x: SplitAxis, z: Reading, k: int) -> nat {
    query_head_cuts(x, z).b[k] * z.share as nat
}

/// The cuts counted in query heads: part `k` has the run that starts at `first_head`.
proof fn lemma_query_head_cuts(x: SplitAxis, z: Reading, k: int)
    requires
        x.wf(),
        z.wf(),
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (c, n, a) = (
                query_head_cuts(x, z),
                x.width(k, z.share as nat),
                first_head(x, z, k),
            );
            &&& c.wf() && c.n() == x.parts@.len() && c.rows == z.places
            &&& c.width() == all_heads(x, z) * z.dim
            &&& c.part_width(k) == n * z.dim
            &&& c.b[k] * c.w == a * z.dim && c.b[k + 1] * c.w == (a + n) * z.dim
            &&& 1 <= n && a + n <= all_heads(x, z)
        }),
{
    let (c, s) = (query_head_cuts(x, z), z.share as nat);
    lemma_axis_cuts(x, z.places as nat, s * z.dim as nat);
    lemma_head_bounds(c, s, z.dim as nat, k);
    lemma_run_at(x.parts@, x.extent as nat, k);
    vstd::arithmetic::mul::lemma_mul_strictly_positive(c.b[k + 1] - c.b[k], s as int);
}

/// What the readings of the whole and of a part have in common, and the words that they give.
proof fn lemma_over(z: Reading, heads: nat, ins: Seq<Seq<Tensor>>)
    requires
        z.wf() && z.keys == 1,
        1 <= heads <= u64::MAX,
    ensures
        ({
            let y = over_one_key(z, heads);
            &&& y.wf() && heads_of(y.words(1, 0)) == one_key_heads(z, heads)
            &&& reads_ok(y, ins) == reads_ok(z, ins)
            &&& forall|p: nat| #[trigger] sight(y, ins)(p) == sight(z, ins)(p)
            &&& heads_fit(y, 1, ins) == {
                &&& ins[0][0].len() == z.places as nat * (heads * z.dim)
                &&& members(ins[1], ins[1].len(), z.places as nat * (1 * z.dim as nat))
                &&& members(ins[2], ins[1].len(), z.places as nat * (1 * z.dim as nat))
            }
        }),
{
    reveal(reads_ok);
    let y = over_one_key(z, heads);
    vstd::arithmetic::mul::lemma_mul_basics(heads as int);
    vstd::arithmetic::mul::lemma_mul_basics(y.heads() as int);
    let (w, v) = (y.words(1, 0), z.words(1, 0));
    assert(reach_of(w) == reach_of(v) && marks_of(w, ins) == marks_of(v, ins));
}

/// **Part `k`'s attention is cut `k` of the whole's**, for any queries `q` as long as those of the
/// inputs, where both see the same key places.
proof fn lemma_one_key_part(
    x: SplitAxis,
    z: Reading,
    q: Tensor,
    kv: (Seq<Tensor>, Seq<Tensor>),
    at: (spec_fn(nat) -> Seq<nat>, spec_fn(nat) -> Seq<nat>),
    k: int,
)
    requires
        x.wf(),
        z.wf() && z.keys == 1,
        all_heads(x, z) <= u64::MAX,
        0 <= k < x.parts@.len(),
        q.len() == z.places as nat * (all_heads(x, z) * z.dim),
        forall|p: nat| #[trigger] at.1(p) == at.0(p),
    ensures
        ({
            let c = query_head_cuts(x, z);
            attended_all(over_one_key(z, x.width(k, z.share as nat)), 1, c.cut(q, k), kv, at.1)
                == c.cut(attended_all(over_one_key(z, all_heads(x, z)), 1, q, kv, at.0), k)
        }),
{
    let (c, n, a, all) = (
        query_head_cuts(x, z),
        x.width(k, z.share as nat),
        first_head(x, z, k),
        all_heads(x, z),
    );
    lemma_query_head_cuts(x, z, k);
    lemma_over(z, n, seq![seq![q], seq![], seq![]]);
    lemma_over(z, all, seq![seq![q], seq![], seq![]]);
    let (hw, hp) = (one_key_heads(z, all), one_key_heads(z, n));
    let y = attended_all(over_one_key(z, all), 1, q, kv, at.0);
    let whole = |p: nat| attended(hw, row(q, hw.heads * hw.dim, p), kv.0, kv.1, at.0(p));
    let part = |p: nat| attended(hp, row(c.cut(q, k), hp.heads * hp.dim, p), kv.0, kv.1, at.1(p));
    let piece = |p: nat| c.piece(y, k, p);
    assert(y == by_row(c.rows, hw.heads * hw.dim, whole));
    assert forall|p: nat| p < c.rows implies #[trigger] part(p) == piece(p) by {
        lemma_cut_row(c, q, k, p);
        lemma_row_len(q, c.rows, c.width(), p);
        lemma_one_key_place(z, all, a, n, row(q, c.width(), p), kv, at.0(p));
        lemma_attended_len(hw, row(q, hw.heads * hw.dim, p), kv, at.0(p));
        lemma_by_row(c.rows, hw.heads * hw.dim, whole, p);
    }
    lemma_by_row_ext(c.rows, c.part_width(k), part, piece);
}

/// The length of a row.
proof fn lemma_row_len(t: Tensor, rows: nat, width: nat, p: nat)
    requires
        t.len() == rows * width,
        p < rows,
    ensures
        row(t, width, p).len() == width,
{
    coral_math::index::lemma_row(t, rows, width, p);
}

// ---------------------------------------------------------------- The split
/// How the inputs are read: the queries through their cuts, all others whole.
proof fn lemma_one_key_slices<O: At<Slice, S>, A: Attends, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        one_key_ops::<A>(x, u, z),
    ensures
        ({
            let po = u.den();
            &&& po.in_slices.len() == 3 + z.skip
            &&& po.in_slices[0] matches Some(ops) && takes_cuts(
                operator_semantics_of::<O>(x.ops@),
                ops,
                query_head_cuts(x, z),
            )
            &&& forall|i: int| 1 <= i < po.in_slices.len() ==> #[trigger] po.in_slices[i] is None
        }),
{
    reveal(one_key_ops);
    let po = u.den();
    assert forall|i: int| 0 <= i < u.in_slices@.len() implies #[trigger] po.in_slices[i] == opt_ops(
        u.in_slices@[i],
    ) by {}
    assert forall|i: int|
        1 <= i < po.in_slices.len() implies #[trigger] po.in_slices[i] is None by {
        assert(i == 1 || i == 2 || i == 3);
        assert(u.in_slices@[i] is None);
    }
    lemma_slices_take::<O, S>(
        x,
        u.in_slices@[0]->Some_0.ops@,
        z.places as nat,
        z.share as nat * z.dim as nat,
    );
}

/// What part `k` reads: its slices are defined where the queries have their length, and it reads
/// its cut of them and all of the rest.
proof fn lemma_one_key_reads<O: At<Slice, S>, A: Attends, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        one_key_ops::<A>(x, u, z),
        z.wf(),
        0 <= k < x.parts@.len(),
        cs.len() == 3 + z.skip && cs[0].len() == 1,
    ensures
        ({
            let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), query_head_cuts(x, z));
            let q = part_inputs(p, po, cs, k);
            &&& slices_defined(p, po, cs, k) <==> cs[0][0].len() == c.rows * c.width()
            &&& q.len() == cs.len() && q[0].len() == 1
            &&& forall|i: int| 1 <= i < cs.len() ==> #[trigger] q[i] == cs[i]
            &&& cs[0][0].len() == c.rows * c.width() ==> q[0] == seq![c.cut(cs[0][0], k)]
        }),
{
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), query_head_cuts(x, z));
    lemma_one_key_slices::<O, A, S>(x, u, z);
    lemma_query_head_cuts(x, z, k);
    lemma_part_reads(p, po, cs, k, 0, c);
    reveal(slices_defined);
    if slices_defined(p, po, cs, k) {
        assert((p.exact)(po.in_slices[0]->Some_0[k], seq![seq![cs[0][0]]]) is Some);
    }
    if cs[0][0].len() == c.rows * c.width() {
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            assert(i == 0 && j == 0);
        }
    }
}

/// The whole and part `k` as attentions, by their readings.
proof fn lemma_one_key_are<A: Attends>(x: SplitAxis, u: PartUseData, z: Reading)
    requires
        one_key_ops::<A>(x, u, z),
    ensures
        z.wf() && z.keys == 1 && all_heads(x, z) <= u64::MAX,
        is_attention::<A>(x, OpId(u.op as nat), over_one_key(z, all_heads(x, z)), 1),
        u.ops@.len() == x.parts@.len() && u.den().parts.len() == x.parts@.len(),
        forall|k: int|
            0 <= k < x.parts@.len() ==> is_attention::<A>(
                x,
                #[trigger] u.den().parts[k],
                over_one_key(z, x.width(k, z.share as nat)),
                1,
            ),
{
    reveal(one_key_ops);
    assert forall|k: int| 0 <= k < x.parts@.len() implies is_attention::<A>(
        x,
        #[trigger] u.den().parts[k],
        over_one_key(z, x.width(k, z.share as nat)),
        1,
    ) by {
        assert(u.den().parts[k] == OpId(u.ops@[k] as nat));
    }
}

/// One part at one input that the whole takes: it is defined, and its value is its cut of the
/// whole's.
proof fn lemma_one_key_part_at<O: At<A, I> + At<Slice, S>, A: Attends, I, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        one_key_ops::<A>(x, u, z),
        0 <= k < x.parts@.len(),
        reads_ok(over_one_key(z, all_heads(x, z)), cs) && heads_fit(
            over_one_key(z, all_heads(x, z)),
            1,
            cs,
        ),
    ensures
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        part_value(operator_semantics_of::<O>(x.ops@), u.den(), cs, k) == query_head_cuts(x, z).cut(
            attended_all(
                over_one_key(z, all_heads(x, z)),
                1,
                each(A::change(over_one_key(z, all_heads(x, z))), cs[0][0]),
                (cs[1], cs[2]),
                sight(over_one_key(z, all_heads(x, z)), cs),
            ),
            k,
        ),
{
    let (p, po, c, n, all) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        query_head_cuts(x, z),
        x.width(k, z.share as nat),
        all_heads(x, z),
    );
    let (yw, yp) = (over_one_key(z, all), over_one_key(z, n));
    lemma_one_key_are::<A>(x, u, z);
    lemma_query_head_cuts(x, z, k);
    lemma_over(z, all, cs);
    assert(cs.len() == 3 + z.skip && cs[0].len() == 1) by {
        reveal(reads_ok);
    }
    lemma_one_key_reads::<O, A, S>(x, u, z, cs, k);
    let q = part_inputs(p, po, cs, k);
    lemma_over(z, n, q);
    lemma_cut_row_len(c, cs[0][0], k);
    let w = z.words(1, 0);
    assert(marks_of(w, q) == marks_of(w, cs));
    assert(reads_ok(z, q)) by {
        reveal(reads_ok);
    }
    assert forall|p0: nat| #[trigger] sight(yp, q)(p0) == sight(yw, cs)(p0) by {
        assert(sight(yp, q)(p0) == sight(z, q)(p0));
        assert(sight(yw, cs)(p0) == sight(z, cs)(p0));
    }
    lemma_attention_means::<O, A, I>(x, po.parts[k], yp, 1, q);
    A::lemma_change(yw, yp);
    lemma_each_cut(c, A::change(yw), cs[0][0], k);
    let queries = each(A::change(yw), cs[0][0]);
    lemma_one_key_part(x, z, queries, (cs[1], cs[2]), (sight(yw, cs), sight(yp, q)), k);
}

/// The length of a cut.
proof fn lemma_cut_row_len(c: Cuts, t: Tensor, k: int)
    requires
        c.wf(),
        0 <= k < c.n(),
        t.len() == c.rows * c.width(),
    ensures
        c.cut(t, k).len() == c.rows * c.part_width(k),
{
    coral_op_dense::places::lemma_by_row_len(c.rows, c.part_width(k), |r: nat| c.piece(t, k, r));
}

/// The split at one input: every part's value is its cut of the whole's.
proof fn lemma_one_key_at<O: At<A, I> + At<Slice, S>, A: Attends, I, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        one_key_ops::<A>(x, u, z),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        cuts_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            query_head_cuts(x, z),
            cs,
        ),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        query_head_cuts(x, z),
    );
    lemma_one_key_are::<A>(x, u, z);
    let yw = over_one_key(z, all_heads(x, z));
    lemma_attention_means::<O, A, I>(x, op, yw, 1, cs);
    let queries = each(A::change(yw), cs[0][0]);
    let y = attended_all(yw, 1, queries, (cs[1], cs[2]), sight(yw, cs));
    assert((p.exact)(op, cs) == Some(y));
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == c.cut(y, k) by {
        lemma_one_key_part_at::<O, A, I, S>(x, u, z, cs, k);
    }
    lemma_query_head_cuts(x, z, 0);
    lemma_attended_all_len(yw, 1, queries, (cs[1], cs[2]), sight(yw, cs));
    lemma_over(z, all_heads(x, z), cs);
    lemma_cuts_at(p, op, po, c, cs, y);
}

/// Wherever part 0 is defined, the whole attention is.
proof fn lemma_one_key_whole<O: At<A, I> + At<Slice, S>, A: Attends, I, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        one_key_ops::<A>(x, u, z),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, n, all) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.width(0, z.share as nat),
        all_heads(x, z),
    );
    let (yw, yp) = (over_one_key(z, all), over_one_key(z, n));
    lemma_one_key_are::<A>(x, u, z);
    lemma_query_head_cuts(x, z, 0);
    let q = part_inputs(p, po, cs, 0);
    lemma_attention_means::<O, A, I>(x, po.parts[0], yp, 1, q);
    lemma_over(z, n, q);
    assert(q.len() == 3 + z.skip && q[0].len() == 1) by {
        reveal(reads_ok);
    }
    assert(cs.len() == q.len());
    assert(cs[0].len() == q[0].len());
    lemma_one_key_reads::<O, A, S>(x, u, z, cs, 0);
    let w = z.words(1, 0);
    assert(q[1] == cs[1] && q[2] == cs[2]);
    assert(marks_of(w, q) == marks_of(w, cs));
    assert(reads_ok(z, cs)) by {
        reveal(reads_ok);
    }
    lemma_over(z, all, cs);
    lemma_attention_means::<O, A, I>(x, OpId(u.op as nat), yw, 1, cs);
}

/// **The split of an attention over one key head by its query heads is exact**: the core's
/// statement for the partition.
pub proof fn lemma_one_key_split<O: At<A, I> + At<Slice, S> + At<Concat, C>, A: Attends, I, S, C>(
    x: SplitAxis,
    u: PartUseData,
    z: Reading,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        one_key_ops::<A>(x, u, z),
        outputs_ok(x, u, z.places as nat, z.share as nat * z.dim as nat),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        query_head_cuts(x, z),
    );
    lemma_one_key_are::<A>(x, u, z);
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            lemma_one_key_at::<O, A, I, S>(x, u, z, cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_one_key_whole::<O, A, I, S>(x, u, z, cs);
        }
        reveal(part_implies_whole);
    }
    let ins = Seq::new((3 + z.skip) as nat, |i: int| c);
    assert(slices_ok(p, po, ins, c, c.b)) by {
        lemma_one_key_slices::<O, A, S>(x, u, z);
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(
            x,
            u.out_slices->Some_0.ops@,
            z.places as nat,
            z.share as nat * z.dim as nat,
        );
        assert forall|i: int|
            #![trigger ins[i]]
            0 <= i < ins.len() && po.in_slices[i] is Some implies ins[i].b == c.b && takes_cuts(
            p,
            po.in_slices[i]->Some_0,
            ins[i],
        ) by {
            assert(i == 0);
        }
        reveal(slices_ok);
    }
    lemma_output_closes::<O, S, C>(x, u, z.places as nat, z.share as nat * z.dim as nat, ins);
}

} // verus!
