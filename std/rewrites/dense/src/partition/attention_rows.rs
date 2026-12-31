//! The split of an attention by the rows of its queries. The whole is `coral/attention` with no
//! mask, window or marks. A part is `coral/attention-rows` over its run of the rows, each row
//! reading every key place. So a part reads its own rows of the queries, and all keys and values.
#[cfg(verus_keep_ghost)]
use crate::partition::by_rows::{lemma_axis_rows, lemma_cut_reads, lemma_cut_result, whole_row};
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::format::check_format;
use crate::partition::law::PartitionRefusal;
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_math::real::lemma_root_exists;
use coral_op_dense::attention::Attend;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::{attended, members, Heads};
use coral_op_dense::attention_rows::AttendRows;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_rows::{
    as_rows, attention_rows_exact, attention_rows_fits, first_places,
    lemma_attention_is_of_all_rows, row_heads_of,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_ext, lemma_by_row_len};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::opt_ops;
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::At;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// The sizes and the number format of an attention that is split by its query rows.
#[derive(Clone, Copy)]
pub struct SplitAttention {
    /// Places of the queries, the keys and the values.
    pub places: u64,
    /// Query heads.
    pub heads: u64,
    /// Key heads.
    pub kv_heads: u64,
    /// Numbers per head.
    pub dim: u64,
    /// The number format.
    pub format: u64,
}

/// The words of the whole.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn whole_words(z: SplitAttention) -> Seq<nat> {
    seq![z.places as nat, z.heads as nat, z.kv_heads as nat, z.dim as nat, 0, 0, 0, z.format as nat]
}

/// The words of a part of `rows` rows.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn part_words(z: SplitAttention, rows: nat) -> Seq<nat> {
    seq![rows, z.places as nat, z.heads as nat, z.kv_heads as nat, z.dim as nat, z.format as nat]
}

/// The ops of the split: the whole has `n` places for each unit of the axis, a part has its run of
/// them as rows, and only the queries are cut.
#[verifier::opaque]
pub open spec fn attention_rows_ops(
    x: SplitAxis,
    u: PartUseData,
    z: SplitAttention,
    n: nat,
) -> bool {
    &&& z.places == x.extent * n && n >= 1
    &&& op_is::<Attend>(x.ops@, OpId(u.op as nat), whole_words(z))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<AttendRows>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            part_words(z, x.width(k, n)),
        )
    &&& u.in_slices@.len() == 3 && u.in_slices@[1] is None && u.in_slices@[2] is None
    &&& u.in_slices@[0] matches Some(l) && slices_are(x, l.ops@, 1, n * (z.heads * z.dim) as nat)
}

/// Whether part 0 is a `coral/attention-rows`: then the split is checked as one by the rows of the
/// queries.
pub fn by_query_rows(x: &SplitAxis, u: &PartUseData) -> bool {
    !u.ops.is_empty() && check_op_family::<AttendRows>(x.ops, u.ops[0])
}

/// Checks that every part is a `coral/attention-rows` over its run of the rows.
fn check_parts(x: &SplitAxis, u: &PartUseData, z: SplitAttention, n: u64) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<AttendRows>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                part_words(z, x.width(k, n as nat)),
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
                0 <= i < k ==> op_is::<AttendRows>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[i] as nat),
                    part_words(z, x.width(i, n as nat)),
                ),
        decreases m - k,
    {
        let rows = match x.run(k, n) {
            Some((_, v)) => v,
            None => return false,
        };
        let words = [rows, z.places, z.heads, z.kv_heads, z.dim, z.format];
        if !check_op_is::<AttendRows>(x.ops, u.ops[k], &words) {
            return false;
        }
        assert(attr_words(words@) =~= part_words(z, x.width(k as int, n as nat)));
        k += 1;
    }
    true
}

/// Checks the ops and what the parts read. The result is the attention, the rows per unit of the
/// axis, and the numbers in the rows of one unit.
pub fn check_attention_rows(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (SplitAttention, u64, u64),
    PartitionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
    ensures
        r matches Ok(v) ==> attention_rows_ops(*x, *u, v.0, v.1 as nat) && v.2 == v.1 * (v.0.heads
            * v.0.dim),
{
    let at = |j: usize| -> (w: u64) { word_of(x.ops, u.op, j) };
    let z = SplitAttention {
        places: at(0),
        heads: at(1),
        kv_heads: at(2),
        dim: at(3),
        format: at(7),
    };
    let words = [z.places, z.heads, z.kv_heads, z.dim, 0, 0, 0, z.format];
    if !check_op_is::<Attend>(x.ops, u.op, &words) {
        return Err(PartitionRefusal::UnknownSplit);
    }
    assert(attr_words(words@) =~= whole_words(z));
    let n = z.places / x.extent;
    match product(x.extent, n) {
        Some(v) if v == z.places && n >= 1 => {},
        _ => return Err(PartitionRefusal::UnevenUnits),
    }
    if !check_parts(x, u, z, n) {
        return Err(
            if check_format(x.ops, u) {
                PartitionRefusal::PartOp
            } else {
                PartitionRefusal::Format
            },
        );
    }
    if u.in_slices.len() != 3 || u.in_slices[1].is_some() || u.in_slices[2].is_some() {
        return Err(PartitionRefusal::InputShape);
    }
    let unit = match product(z.heads, z.dim) {
        Some(row) => match product(n, row) {
            Some(v) => v,
            None => return Err(PartitionRefusal::TooLarge),
        },
        None => return Err(PartitionRefusal::TooLarge),
    };
    match &u.in_slices[0] {
        None => return Err(PartitionRefusal::InputShape),
        Some(l) => if !check_slices(x, &l.ops, 1, unit) {
            return Err(PartitionRefusal::InputSlices);
        },
    }
    proof {
        reveal(attention_rows_ops);
    }
    Ok((z, n, unit))
}

/// Numbers in one row of the queries, which is also the size of a row of the result.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn row_of(z: SplitAttention) -> nat {
    (z.heads * z.dim) as nat
}

/// The cuts of the queries and of the result. All rows together are one row of the cut, with `n`
/// query rows per unit.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn query_cuts(x: SplitAxis, z: SplitAttention, n: nat) -> Cuts {
    x.cuts(1, n * row_of(z))
}

/// The lengths of these cuts, counted in query rows.
proof fn lemma_query_cuts(x: SplitAxis, z: SplitAttention, n: nat, k: int)
    requires
        x.wf(),
        z.places == x.extent * n,
        0 <= k < x.parts@.len(),
    ensures
        ({
            let c = query_cuts(x, z, n);
            &&& c.wf() && c.n() == x.parts@.len()
            &&& c.rows * c.width() == z.places as nat * row_of(z)
            &&& c.rows * c.part_width(k) == x.width(k, n) * row_of(z)
        }),
{
    let c = query_cuts(x, z, n);
    lemma_axis_rows(x, 1, n, row_of(z), k);
    lemma_mul_basics(c.width() as int);
    lemma_mul_basics(c.part_width(k) as int);
    assert(c.width() == z.places as nat * row_of(z));
}

/// Row `r` of the result, from row `r` of the queries.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn a_row(z: SplitAttention, ins: Seq<Seq<Tensor>>, r: nat) -> Tensor {
    let of = Heads {
        places: z.places as nat,
        heads: z.heads as nat,
        kv_heads: z.kv_heads as nat,
        dim: z.dim as nat,
    };
    attended(
        of,
        row(ins[0][0], row_of(z), r),
        ins[1],
        ins[2],
        first_places(ins[1].len() * z.places as nat),
    )
}

/// Attention for `rows` rows has a value exactly where the inputs fit, and its rows are `a_row`.
proof fn lemma_rows_value(z: SplitAttention, rows: nat, ins: Seq<Seq<Tensor>>)
    ensures
        attention_rows_exact(part_words(z, rows), ins) == if attention_rows_fits(
            part_words(z, rows),
            ins,
        ) {
            Some(by_row(rows, row_of(z), |r: nat| a_row(z, ins, r)))
        } else {
            None
        },
{
    reveal(attention_rows_exact);
    lemma_root_exists(z.dim as real);
    let w = part_words(z, rows);
    let (of, m) = (row_heads_of(w), ins[1].len());
    lemma_by_row_ext(
        w[0],
        of.heads * of.dim,
        |r: nat|
            attended(
                of,
                row(ins[0][0], of.heads * of.dim, r),
                ins[1],
                ins[2],
                first_places(m * of.places),
            ),
        |r: nat| a_row(z, ins, r),
    );
}

/// What the whole computes: `coral/attention-rows` for all of its rows.
proof fn lemma_whole_means<O: At<Attend, A>, A>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitAttention,
    n: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_rows_ops(x, u, z, n),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) == attention_rows_exact(
            part_words(z, z.places as nat),
            cs,
        ),
{
    reveal(attention_rows_ops);
    lemma_row_means::<O, Attend, A>(x.ops@, OpId(u.op as nat), whole_words(z), cs);
    assert(z.places >= 1) by {
        lemma_axis_cuts(x, 1, n);
        vstd::arithmetic::mul::lemma_mul_strictly_positive(x.extent as int, n as int);
    }
    lemma_attention_is_of_all_rows(whole_words(z), cs);
    assert(as_rows(whole_words(z)) =~= part_words(z, z.places as nat));
}

/// What part `k` computes.
proof fn lemma_part_means<O: At<AttendRows, B>, B>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitAttention,
    n: nat,
    k: int,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        attention_rows_ops(x, u, z, n),
        0 <= k < x.parts@.len(),
    ensures
        u.den().parts.len() == x.parts@.len(),
        (operator_semantics_of::<O>(x.ops@).exact)(u.den().parts[k], ins) == attention_rows_exact(
            part_words(z, x.width(k, n)),
            ins,
        ),
{
    reveal(attention_rows_ops);
    assert(u.den().parts[k] == OpId(u.ops@[k] as nat));
    lemma_row_means::<O, AttendRows, B>(
        x.ops@,
        u.den().parts[k],
        part_words(z, x.width(k, n)),
        ins,
    );
}

/// How the inputs are read: the queries through their cuts, the keys and the values whole.
proof fn lemma_query_slices<O: At<Slice, S>, S>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitAttention,
    n: nat,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_rows_ops(x, u, z, n),
    ensures
        ({
            let po = u.den();
            &&& po.in_slices.len() == 3 && po.in_slices[1] is None && po.in_slices[2] is None
            &&& po.in_slices[0] matches Some(ops) && takes_cuts(
                operator_semantics_of::<O>(x.ops@),
                ops,
                query_cuts(x, z, n),
            )
        }),
{
    reveal(attention_rows_ops);
    let po = u.den();
    assert(po.in_slices[0] == opt_ops(u.in_slices@[0]));
    assert(po.in_slices[1] == opt_ops(u.in_slices@[1]));
    assert(po.in_slices[2] == opt_ops(u.in_slices@[2]));
    lemma_slices_take::<O, S>(x, u.in_slices@[0]->Some_0.ops@, 1, n * row_of(z));
}

/// What part `k` reads of inputs that fit the whole. Its slices are defined, and what it reads fits
/// the part.
proof fn lemma_part_ins<O: At<Slice, S>, S>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitAttention,
    n: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_rows_ops(x, u, z, n),
        attention_rows_fits(part_words(z, z.places as nat), cs),
        0 <= k < x.parts@.len(),
    ensures
        slices_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        part_inputs(operator_semantics_of::<O>(x.ops@), u.den(), cs, k) == seq![
            seq![query_cuts(x, z, n).cut(cs[0][0], k)],
            cs[1],
            cs[2],
        ],
        attention_rows_fits(
            part_words(z, x.width(k, n)),
            part_inputs(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        ),
{
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), query_cuts(x, z, n));
    reveal(attention_rows_fits);
    reveal(members);
    assert(z.places == x.extent * n) by {
        reveal(attention_rows_ops);
    }
    lemma_query_slices::<O, S>(x, u, z, n);
    lemma_query_cuts(x, z, n, k);
    assert(cs.len() == 3 && cs[0].len() == 1 && cs[0][0].len() == c.rows * c.width());
    lemma_part_reads(p, po, cs, k, 0, c);
    lemma_cut_row(c, cs[0][0], k, 0);
    assert(slices_defined(p, po, cs, k)) by {
        reveal(slices_defined);
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            assert(i == 0 && j == 0);
        }
    }
    let got = part_inputs(p, po, cs, k);
    assert(got[1] == cs[1] && got[2] == cs[2]);
    assert(got =~= seq![seq![c.cut(cs[0][0], k)], cs[1], cs[2]]);
}

/// The split at one input: every part's value is its cut of the whole's.
proof fn lemma_query_rows_at<O: At<Attend, A> + At<AttendRows, B> + At<Slice, S>, A, B, S>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitAttention,
    n: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_rows_ops(x, u, z, n),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        cuts_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            query_cuts(x, z, n),
            cs,
        ),
{
    let (p, po, op, c, v) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        query_cuts(x, z, n),
        row_of(z),
    );
    let h = x.extent as nat * n;
    assert(z.places == h) by {
        reveal(attention_rows_ops);
    }
    lemma_whole_means::<O, A>(x, u, z, n, cs);
    lemma_rows_value(z, z.places as nat, cs);
    let f = |r: nat| a_row(z, cs, r);
    let y = by_row(z.places as nat, v, f);
    lemma_by_row_len(z.places as nat, v, f);
    lemma_query_cuts(x, z, n, 0);
    assert(cs[0][0].len() == h * v) by {
        reveal(attention_rows_fits);
        reveal(members);
    }
    lemma_part_means::<O, B>(x, u, z, n, 0, cs);
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == c.cut(y, k) by {
        let (m, got) = (x.width(k, n), part_inputs(p, po, cs, k));
        lemma_part_ins::<O, S>(x, u, z, n, cs, k);
        lemma_part_means::<O, B>(x, u, z, n, k, got);
        lemma_rows_value(z, m, got);
        assert(1 * h == h && 1 * m == m);
        lemma_cut_result(x, 1, n, v, f, k);
        let (own, moved) = (|q: nat| a_row(z, got, q), |q: nat| f(whole_row(x, n, k, q)));
        assert forall|q: nat| q < m implies #[trigger] own(q) == moved(q) by {
            lemma_cut_reads(x, 1, n, v, cs[0][0], k, q);
        }
        lemma_by_row_ext(m, v, own, moved);
    }
    lemma_cuts_at(p, op, po, c, cs, y);
}

/// Wherever part 0 is defined, the whole attention is.
proof fn lemma_query_rows_whole<O: At<Attend, A> + At<AttendRows, B> + At<Slice, S>, A, B, S>(
    x: SplitAxis,
    u: PartUseData,
    z: SplitAttention,
    n: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        attention_rows_ops(x, u, z, n),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, c) = (operator_semantics_of::<O>(x.ops@), u.den(), query_cuts(x, z, n));
    let q = part_inputs(p, po, cs, 0);
    assert(z.places == x.extent * n) by {
        reveal(attention_rows_ops);
    }
    lemma_query_slices::<O, S>(x, u, z, n);
    lemma_query_cuts(x, z, n, 0);
    lemma_part_means::<O, B>(x, u, z, n, 0, q);
    lemma_rows_value(z, x.width(0, n), q);
    assert(attention_rows_fits(part_words(z, z.places as nat), cs)) by {
        reveal(attention_rows_fits);
        reveal(members);
        assert(q.len() == cs.len() && q[0].len() == cs[0].len());
        assert(q[1] == cs[1] && q[2] == cs[2]);
        lemma_part_reads(p, po, cs, 0, 0, c);
        reveal(slices_defined);
        assert((p.exact)(po.in_slices[0]->Some_0[0], seq![seq![cs[0][0]]]) is Some);
    }
    lemma_whole_means::<O, A>(x, u, z, n, cs);
    lemma_rows_value(z, z.places as nat, cs);
}

/// **The split of an attention by the rows of its queries is exact**: core's statement for the
/// partition.
pub proof fn lemma_attention_rows_split<
    O: At<Attend, A> + At<AttendRows, B> + At<Slice, S> + At<Concat, C>,
    A,
    B,
    S,
    C,
>(x: SplitAxis, u: PartUseData, z: SplitAttention, n: nat)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        attention_rows_ops(x, u, z, n),
        outputs_ok(x, u, 1, n * (z.heads * z.dim) as nat),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        query_cuts(x, z, n),
    );
    assert(u.ops@.len() == x.parts@.len()) by {
        reveal(attention_rows_ops);
    }
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            lemma_query_rows_at::<O, A, B, S>(x, u, z, n, cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_query_rows_whole::<O, A, B, S>(x, u, z, n, cs);
        }
        reveal(part_implies_whole);
    }
    let ins = seq![c, c, c];
    assert(slices_ok(p, po, ins, c, c.b)) by {
        lemma_query_slices::<O, S>(x, u, z, n);
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, 1, n * row_of(z));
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
    lemma_output_closes::<O, S, C>(x, u, 1, n * row_of(z), ins);
}

} // verus!
