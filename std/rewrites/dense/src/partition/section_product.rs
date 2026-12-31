//! The output split of a matrix product whose result is cut by sections. One product with one
//! weight can make a row that holds several values: `[q | k | v]`, or four with a gate's inputs
//! after them.
//!
//! Part `k` has a run of each section of the result's row, and the same runs of the weight's rows.
//! Its weight is those rows, one run directly after another. Its result is its runs of `q`, `k` and
//! `v`, also one after another. It reads the input whole.
//!
//! The proof is about exact values only. The split whose parts take one run of the row is in
//! [`products`](crate::partition::products).
#[cfg(verus_keep_ghost)]
use crate::partition::channels::{lemma_part_entry, lemma_read_cut, lemma_read_sound};
use crate::partition::channels::{check_read, ByChannel};
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use crate::partition::division::*;
use crate::partition::small_ops::*;
use crate::partition::section_law::{check_section_outputs, SectionRefusal};
use crate::partition::section_rows::*;
#[cfg(verus_keep_ghost)]
use crate::partition::sections::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_math::linalg::{xdot, xmv};
use coral_op_dense::linear::Matmul;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_at, lemma_by_row_ext, lemma_by_row_lens, single};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sections::{SectionConcat, SectionSlice};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::opt_ops;
use coral_graph_ir::data::PartUseData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OpId, PartitionOps};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The partition
/// A matrix product's sizes: an input of `places` rows of `inner`, and a weight of `out` rows of
/// `inner`.
#[derive(Clone, Copy)]
pub struct Sizes {
    /// Rows of the input.
    pub places: u64,
    /// Rows of the weight.
    pub out: u64,
    /// Columns of the weight.
    pub inner: u64,
}

impl Sizes {
    /// The product's words, at a number format.
    // verus-lint: allow(no-new-open-spec): what a product's split must hold; the check ensures it and the split's lemma unfolds it
    pub open spec fn words(self, f: nat) -> Seq<nat> {
        seq![self.places as nat, self.out as nat, self.inner as nat, f]
    }
}

/// The product of sizes `z` (places, out, inner), row by row.
// verus-lint: allow(no-new-open-spec): what a product's split must hold; the check ensures it and the split's lemma unfolds it
pub open spec fn product_of(z: (nat, nat, nat), v: Tensor, weight: Tensor) -> Tensor {
    by_row(z.0, z.1, |p: nat| xmv(weight, z.1, z.2, row(v, z.2, p)))
}

/// How the parts cut the weight. It has `inner` numbers for each number of the result's row. So it
/// is read as one row, in which a unit has `inner` times as many elements in every section.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; every split's lemma unfolds it
pub open spec fn weight_rows(x: SplitAxis, inner: nat, ws: Seq<nat>) -> Sections {
    sections_of(x, 1, ws).times(inner)
}

/// The split's ops. The sections add up to the product's row. Each part is the product with as many
/// output rows as its runs have, in the whole's number format. It reads the input whole, and its
/// runs of the weight's rows.
#[verifier::opaque]
pub open spec fn section_product_ops(
    x: SplitAxis,
    u: PartUseData,
    z: Sizes,
    f: nat,
    ws: Seq<nat>,
) -> bool {
    let step = sections_of(x, 1, ws);
    &&& z.inner >= 1 && z.out == step.at().width()
    &&& op_is::<Matmul>(x.ops@, OpId(u.op as nat), z.words(f))
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<Matmul>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            seq![z.places as nat, step.at().part_width(k), z.inner as nat, f],
        )
    &&& u.in_slices@.len() == 2 && u.in_slices@[0] is None
    &&& u.in_slices@[1] matches Some(l) && section_slices_are(
        x,
        l.ops@,
        weight_rows(x, z.inner as nat, ws),
    )
}

/// The sizes of a checked split.
pub struct ProductSplit {
    /// The product's sizes.
    pub sizes: Sizes,
    /// Its number format, which every part has.
    pub format: u64,
    /// A unit's elements in each section.
    pub ws: Vec<u64>,
}

/// Op `o` is the product of the sizes `z` in the format `f`.
fn is_product(x: &SplitAxis, o: u64, z: Sizes, f: u64) -> (r: bool)
    ensures
        r ==> op_is::<Matmul>(x.ops@, OpId(o as nat), z.words(f as nat)),
{
    let words = [z.places, z.out, z.inner, f];
    let r = check_op_is::<Matmul>(x.ops, o, &words);
    assert(attr_words(words@) =~= z.words(f as nat));
    r
}

/// **`Ok` if the partition is the split of a product by the sections that its join names**, or else
/// the first reason why it is not.
pub fn check_section_product(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    ProductSplit,
    SectionRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
        u.axis is Output,
    ensures
        r matches Ok(s) ==> units_ok(attr_words(s.ws@)) && section_product_ops(
            *x,
            *u,
            s.sizes,
            s.format as nat,
            attr_words(s.ws@),
        ) && section_outputs_ok(*x, *u, sections_of(*x, s.sizes.places as nat, attr_words(s.ws@))),
{
    let z = Sizes {
        places: word_of(x.ops, u.op, 0),
        out: word_of(x.ops, u.op, 1),
        inner: word_of(x.ops, u.op, 2),
    };
    let f = word_of(x.ops, u.op, 3);
    if z.inner == 0 || !is_product(x, u.op, z, f) {
        return Err(SectionRefusal::UnknownSplit);
    }
    let ws = units_of_join(x, u.combine);
    let unit = match unit_of_sections(&ws) {
        Some(unit) => unit,
        None => return Err(SectionRefusal::Join),
    };
    let ghost step = sections_of(*x, 1, attr_words(ws@));
    proof {
        lemma_axis_cuts(*x, 1, step.at().w);
    }
    match product(x.extent, unit) {
        Some(out) => if out != z.out {
            return Err(SectionRefusal::Sections);
        },
        None => return Err(SectionRefusal::Sections),
    }
    let n = x.parts.len();
    if u.ops.len() != n {
        return Err(SectionRefusal::PartOp);
    }
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len() && n == u.ops@.len(),
            k <= n,
            step == sections_of(*x, 1, attr_words(ws@)),
            unit == step.at().w,
            forall|j: int|
                0 <= j < n ==> #[trigger] step.at().part_width(j) == x.width(j, unit as nat),
            forall|j: int|
                0 <= j < k ==> op_is::<Matmul>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[j] as nat),
                    seq![z.places as nat, step.at().part_width(j), z.inner as nat, f as nat],
                ),
        decreases n - k,
    {
        match x.run(k, unit) {
            Some((_, out)) => if !is_product(x, u.ops[k], Sizes { out, ..z }, f) {
                return Err(SectionRefusal::PartOp);
            },
            None => return Err(SectionRefusal::PartOp),
        }
        assert(step.at().part_width(k as int) == x.width(k as int, unit as nat));
        k += 1;
    }
    if u.in_slices.len() != 2 || u.in_slices[0].is_some() {
        return Err(SectionRefusal::InputShape);
    }
    match &u.in_slices[1] {
        None => return Err(SectionRefusal::InputShape),
        Some(l) => if !check_read(x, &l.ops, ByChannel::Each(z.inner), &ws) {
            return Err(SectionRefusal::InputSlices);
        },
    }
    check_section_outputs(x, u, z.places, &ws)?;
    proof {
        reveal(section_product_ops);
    }
    Ok(ProductSplit { sizes: z, format: f, ws })
}

// ---------------------------------------------------------------- One part, over the numbers
/// Number `i` of row `p` of a product is the dot product of the weight's row `i` and the input's
/// row `p`.
proof fn lemma_product_entry(z: (nat, nat, nat), v: Tensor, weight: Tensor, p: nat, i: nat)
    requires
        p < z.0,
        i < z.1,
    ensures
        product_of(z, v, weight).len() == z.0 * z.1,
        product_of(z, v, weight)[(p * z.1 + i) as int] == xdot(row(weight, z.2, i), row(v, z.2, p)),
{
    let f = |p: nat| xmv(weight, z.1, z.2, row(v, z.2, p));
    lemma_by_row_lens();
    lemma_by_row_at(z.0, z.1, f, p, i);
    reveal(xmv);
}

/// The cut of one row alone is well formed, and has the same runs as `y`'s cut of each of its rows.
proof fn lemma_one_row(y: Sections, k: int)
    requires
        y.wf(),
    ensures
        (Sections { rows: 1, ..y }).wf(),
        (Sections { rows: 1, ..y }).runs(k) == y.runs(k),
{
    reveal(Sections::filled);
    assert((Sections { rows: 1, ..y }).runs(k) =~= y.runs(k));
}

/// Number `e.1` of row `e.0` of a part's product is the number of the whole product that the cut
/// `y` puts there.
proof fn lemma_part_number(
    y: Sections,
    inner: u64,
    v: Tensor,
    weight: Tensor,
    k: int,
    e: (nat, nat),
)
    requires
        y.wf(),
        inner >= 1,
        0 <= k < y.at().n(),
        weight.len() == y.at().width() * inner,
        e.0 < y.rows && e.1 < y.at().part_width(k),
    ensures
        ({
            let part = (Sections { rows: 1, ..y }).times(inner as nat).cut(weight, k);
            let whole = product_of((y.rows, y.at().width(), inner as nat), v, weight);
            same_number(
                y,
                whole,
                k,
                product_of((y.rows, y.at().part_width(k), inner as nat), v, part),
                e.0,
                e.1,
            )
        }),
{
    let (step, q, (r, i)) = (Sections { rows: 1, ..y }, inner as nat, e);
    let part = step.times(q).cut(weight, k);
    let at = part_entry(step, k, i);
    lemma_one_row(y, k);
    lemma_part_entry(step, k, i);
    lemma_read_cut(ByChannel::Each(inner), step, weight, k, i);
    assert(row(part, q, i) == row(weight, q, at));
    lemma_product_entry((y.rows, y.at().part_width(k), q), v, part, r, i);
    lemma_product_entry((y.rows, y.at().width(), q), v, weight, r, at);
}

/// **The product with part `k`'s rows of the weight is part `k` of the whole product**, number for
/// number.
pub proof fn lemma_section_product_part(y: Sections, inner: u64, v: Tensor, weight: Tensor, k: int)
    requires
        y.wf(),
        inner >= 1,
        0 <= k < y.at().n(),
        weight.len() == y.at().width() * inner,
    ensures
        product_of(
            (y.rows, y.at().part_width(k), inner as nat),
            v,
            (Sections { rows: 1, ..y }).times(inner as nat).cut(weight, k),
        ) == y.cut(product_of((y.rows, y.at().width(), inner as nat), v, weight), k),
{
    let part = (Sections { rows: 1, ..y }).times(inner as nat).cut(weight, k);
    let t = product_of((y.rows, y.at().width(), inner as nat), v, weight);
    let t_k = product_of((y.rows, y.at().part_width(k), inner as nat), v, part);
    assert(t.len() == y.rows * y.at().width() && t_k.len() == y.rows * y.at().part_width(k)) by {
        lemma_by_row_lens();
    }
    assert forall|r: nat, i: nat|
        r < y.rows && i < y.at().part_width(k) implies #[trigger] same_number(
        y,
        t,
        k,
        t_k,
        r,
        i,
    ) by {
        lemma_part_number(y, inner, v, weight, k, (r, i));
    }
    lemma_section_cut_is(y, t, k, t_k);
}

// ---------------------------------------------------------------- Over the op table
/// The weight's slices take its parts, part `k` of the weight has `inner` numbers for each of its
/// rows, and the input has no slices.
proof fn lemma_weight_reads<O: At<SectionSlice, S>, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Sizes,
    f: nat,
    ws: Seq<nat>,
    k: int,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        section_product_ops(x, u, z, f, ws),
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (d, step) = (
                by_sections(weight_rows(x, z.inner as nat, ws)),
                sections_of(x, 1, ws),
            );
            &&& step.wf() && step.at().n() == x.parts@.len()
            &&& u.den().in_slices.len() == 2 && u.den().in_slices[0] is None
            &&& u.den().in_slices[1] matches Some(ops) && takes_parts(
                operator_semantics_of::<O>(x.ops@),
                ops,
                d,
            )
            &&& weight_rows(x, z.inner as nat, ws).wf()
            &&& d.wf() && d.at.b == step.b && d.at.n() == x.parts@.len()
            &&& d.len() == z.out * z.inner && d.part_len(k) == step.at().part_width(k) * z.inner
        }),
{
    reveal(section_product_ops);
    let step = sections_of(x, 1, ws);
    let read = ByChannel::Each(z.inner);
    lemma_sections_of(x, 1, ws);
    lemma_read_sound(read, step, k);
    assert(read.cut(step) == weight_rows(x, z.inner as nat, ws));
    assert(u.den().in_slices[0] == opt_ops(u.in_slices@[0]) && u.den().in_slices[1] == opt_ops(
        u.in_slices@[1],
    ));
    lemma_section_slices_take::<O, S>(
        x,
        u.in_slices@[1]->Some_0.ops@,
        weight_rows(x, z.inner as nat, ws),
    );
}

/// What a matrix product of the op table computes.
proof fn lemma_product_row_means<O: At<Matmul, M>, M>(
    x: SplitAxis,
    o: OpId,
    z: (nat, nat, nat),
    f: nat,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        op_is::<Matmul>(x.ops@, o, seq![z.0, z.1, z.2, f]),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(o, ins) == if single(ins, 2) && ins[0][0].len()
            == z.0 * z.2 && ins[1][0].len() == z.1 * z.2 {
            Some(product_of(z, ins[0][0], ins[1][0]))
        } else {
            None
        },
{
    lemma_row_means::<O, Matmul, M>(x.ops@, o, seq![z.0, z.1, z.2, f], ins);
    let g = |p: nat| xmv(ins[1][0], z.1, z.2, row(ins[0][0], z.2, p));
    let h = |p: nat| xmv(ins[1][0], z.1, z.2, row(ins[0][0], z.2, p));
    assert forall|p: nat| p < z.0 implies #[trigger] g(p) == h(p) by {}
    lemma_by_row_ext(z.0, z.1, g, h);
}

/// What part `k` reads: the input whole, and its rows of the weight.
proof fn lemma_section_product_reads<O: At<SectionSlice, S>, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Sizes,
    f: nat,
    ws: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        section_product_ops(x, u, z, f, ws),
        single(cs, 2) && cs[1][0].len() == z.out * z.inner,
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (p, part) = (
                operator_semantics_of::<O>(x.ops@),
                weight_rows(x, z.inner as nat, ws).cut(cs[1][0], k),
            );
            &&& slices_defined(p, u.den(), cs, k)
            &&& part_inputs(p, u.den(), cs, k) == seq![cs[0], seq![part]]
            &&& part.len() == sections_of(x, 1, ws).at().part_width(k) * z.inner
        }),
{
    let (p, po, w) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        weight_rows(x, z.inner as nat, ws),
    );
    reveal(single);
    lemma_weight_reads::<O, S>(x, u, z, f, ws, k);
    lemma_part_takes(p, po, cs, k, 1, by_sections(w));
    lemma_section_cut_len(w, cs[1][0], k);
    assert(part_inputs(p, po, cs, k) =~= seq![cs[0], seq![w.cut(cs[1][0], k)]]);
    assert((p.exact)(po.in_slices[1]->Some_0[k], seq![seq![cs[1][0]]]) is Some);
}

/// **Part `k`'s value is part `k` of the product.**
proof fn lemma_section_product_value<O: At<Matmul, M> + At<SectionSlice, S>, M, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Sizes,
    f: nat,
    ws: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        section_product_ops(x, u, z, f, ws),
        single(cs, 2) && cs[0][0].len() == z.places * z.inner && cs[1][0].len() == z.out * z.inner,
        0 <= k < x.parts@.len(),
    ensures
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        part_value(operator_semantics_of::<O>(x.ops@), u.den(), cs, k) == sections_of(
            x,
            z.places as nat,
            ws,
        ).cut(product_of((z.places as nat, z.out as nat, z.inner as nat), cs[0][0], cs[1][0]), k),
{
    let (p, po, y) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        sections_of(x, z.places as nat, ws),
    );
    let own = (z.places as nat, y.at().part_width(k), z.inner as nat);
    assert(z.out == y.at().width() && z.inner >= 1 && po.parts[k] == OpId(u.ops@[k] as nat)
        && op_is::<Matmul>(x.ops@, po.parts[k], seq![own.0, own.1, own.2, f])) by {
        reveal(section_product_ops);
        assert(op_is::<Matmul>(
            x.ops@,
            OpId(u.ops@[k] as nat),
            seq![own.0, sections_of(x, 1, ws).at().part_width(k), own.2, f],
        ));
    }
    lemma_section_product_reads::<O, S>(x, u, z, f, ws, cs, k);
    assert(single(part_inputs(p, po, cs, k), 2)) by {
        reveal(single);
    }
    lemma_product_row_means::<O, M>(x, po.parts[k], own, f, part_inputs(p, po, cs, k));
    lemma_sections_of(x, z.places as nat, ws);
    lemma_section_product_part(y, z.inner, cs[0][0], cs[1][0], k);
    assert(Sections { rows: 1, ..y } == sections_of(x, 1, ws));
}

/// `parts_at` from its two claims, that each part is defined and that its value is its part, each
/// proved for every part.
proof fn lemma_parts_at(
    p: OperatorSemantics,
    po: PartitionOps,
    d: Division,
    cs: Seq<Seq<Tensor>>,
    y: Tensor,
)
    requires
        y.len() == d.len(),
        forall|k: int| 0 <= k < po.parts.len() ==> #[trigger] part_defined(p, po, cs, k),
        forall|k: int|
            0 <= k < po.parts.len() ==> #[trigger] part_value(p, po, cs, k) == (d.cut)(y, k),
    ensures
        parts_at(p, po, d, cs, y),
{
    reveal(parts_at);
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == (d.cut)(y, k) by {
        assert(part_value(p, po, cs, k) == (d.cut)(y, k));
    }
}

/// For the inputs `cs`, every part's value is its part of the product.
proof fn lemma_section_product_at<O: At<Matmul, M> + At<SectionSlice, S>, M, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Sizes,
    f: nat,
    ws: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        section_product_ops(x, u, z, f, ws),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        parts_at(
            operator_semantics_of::<O>(x.ops@),
            u.den(),
            by_sections(sections_of(x, z.places as nat, ws)),
            cs,
            (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs)->Some_0,
        ),
{
    let (p, po, y) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        sections_of(x, z.places as nat, ws),
    );
    let whole = (z.places as nat, z.out as nat, z.inner as nat);
    assert(op_is::<Matmul>(x.ops@, OpId(u.op as nat), z.words(f)) && z.out == y.at().width()
        && po.parts.len() == x.parts@.len()) by {
        reveal(section_product_ops);
    }
    lemma_product_row_means::<O, M>(x, OpId(u.op as nat), whole, f, cs);
    let (d, t) = (by_sections(y), (p.exact)(OpId(u.op as nat), cs)->Some_0);
    assert(t == product_of(whole, cs[0][0], cs[1][0]));
    assert(t.len() == d.len()) by {
        lemma_by_row_lens();
    }
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k) by {
        lemma_section_product_value::<O, M, S>(x, u, z, f, ws, cs, k);
    }
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_value(p, po, cs, k) == (
    d.cut)(t, k) by {
        lemma_section_product_value::<O, M, S>(x, u, z, f, ws, cs, k);
        assert((d.cut)(t, k) == y.cut(t, k));
    }
    lemma_parts_at(p, po, d, cs, t);
}

/// If part 0 is defined, so is the whole product.
proof fn lemma_section_product_whole<O: At<Matmul, M> + At<SectionSlice, S>, M, S>(
    x: SplitAxis,
    u: PartUseData,
    z: Sizes,
    f: nat,
    ws: Seq<nat>,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        units_ok(ws),
        ids_distinct::<O>(),
        section_product_ops(x, u, z, f, ws),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, step) = (operator_semantics_of::<O>(x.ops@), u.den(), sections_of(x, 1, ws));
    let own = (z.places as nat, step.at().part_width(0), z.inner as nat);
    let ins = part_inputs(p, po, cs, 0);
    lemma_weight_reads::<O, S>(x, u, z, f, ws, 0);
    assert(po.parts[0] == OpId(u.ops@[0] as nat) && op_is::<Matmul>(
        x.ops@,
        po.parts[0],
        seq![own.0, own.1, own.2, f],
    ) && op_is::<Matmul>(x.ops@, OpId(u.op as nat), z.words(f))) by {
        reveal(section_product_ops);
    }
    lemma_product_row_means::<O, M>(x, po.parts[0], own, f, ins);
    reveal(single);
    assert(ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1);
    lemma_part_takes(p, po, cs, 0, 1, by_sections(weight_rows(x, z.inner as nat, ws)));
    assert(ins[0] == cs[0]);
    assert((p.exact)(po.in_slices[1]->Some_0[0], seq![seq![cs[1][0]]]) is Some);
    lemma_product_row_means::<O, M>(
        x,
        OpId(u.op as nat),
        (z.places as nat, z.out as nat, z.inner as nat),
        f,
        cs,
    );
}

/// **The split of a product by the sections of its row is exact**: core's statement for the
/// partition.
pub proof fn lemma_section_product_split<
    O: At<Matmul, M> + At<SectionSlice, S> + At<SectionConcat, C>,
    M,
    S,
    C,
>(x: SplitAxis, u: PartUseData, z: Sizes, f: nat, ws: Seq<nat>)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        units_ok(ws),
        ids_distinct::<O>(),
        section_product_ops(x, u, z, f, ws),
        section_outputs_ok(x, u, sections_of(x, z.places as nat, ws)),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op) = (operator_semantics_of::<O>(x.ops@), u.den(), OpId(u.op as nat));
    let (y, d) = (
        sections_of(x, z.places as nat, ws),
        by_sections(weight_rows(x, z.inner as nat, ws)),
    );
    let ds = seq![d, d];
    lemma_sections_of(x, z.places as nat, ws);
    lemma_by_sections(y);
    lemma_weight_reads::<O, S>(x, u, z, f, ws, 0);
    assert(parts_are_of(p, op, po, by_sections(y))) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies parts_at(
            p,
            po,
            by_sections(y),
            cs,
            (p.exact)(op, cs)->Some_0,
        ) by {
            lemma_section_product_at::<O, M, S>(x, u, z, f, ws, cs);
        }
        reveal(parts_are_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_section_product_whole::<O, M, S>(x, u, z, f, ws, cs);
        }
        reveal(part_implies_whole);
    }
    assert(u.ops@.len() == x.parts@.len()) by {
        reveal(section_product_ops);
    }
    assert(divided(p, po, ds, by_sections(y))) by {
        reveal(section_outputs_ok);
        lemma_section_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, y);
        reveal(divided);
    }
    lemma_section_output_closes::<O, S, C>(x, u, y, ds);
}

} // verus!
