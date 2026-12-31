//! The two splits of an op that computes each row of its result as one matrix times one vector
//! ([`ProductOp`]): a matrix product, where all rows use the same matrix, and the product of a row
//! with the matrix of each expert it takes.
//!
//! - Output split: part `k` has a run of the rows of every matrix and gives that run of each row of
//!   the result.
//! - Reduction split: part `k` has a run of the columns of every matrix and the same run of the
//!   vectors, and gives a partial sum.
//!
//! A unit of the axis is one row or column, or a head of several. The proof does not depend on
//! which matrix a row uses: every part reads the input that chooses it whole.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::format::Formatted;
#[cfg(verus_keep_ghost)]
use crate::partition::reads::*;
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
#[cfg(verus_keep_ghost)]
use crate::partition::split::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_nat_distrib, lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_math::linalg::xmv;
#[cfg(verus_keep_ghost)]
use coral_math::runs::{lemma_runs_scaled, scaled};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, lemma_sum_range_zero, sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{Concat, Slice};
use coral_op_dense::experts::product::ExpertProduct;
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::{names_experts, product::*};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::Add;
use coral_op_dense::linear::Matmul;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{
    by_row, lemma_by_row, lemma_by_row_at, lemma_by_row_ext, lemma_by_row_len, single,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::PartUseData;
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, At};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::zero_tensor;
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What such an op does
/// What one input of such an op holds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProductInput {
    /// This many vectors, each as long as a matrix has columns.
    Vectors(u64),
    /// This many numbers that say which matrix a row uses. Every part reads them whole.
    Choice(u64),
    /// This many matrices, one after another.
    Matrices(u64),
}

impl ProductInput {
    /// The input's length, for matrices of `out` rows of `inner`.
    // verus-lint: allow(no-new-open-spec): what such an op reads; its statement and every op's lemma unfold it
    pub open spec fn len(self, out: nat, inner: nat) -> nat {
        match self {
            ProductInput::Vectors(n) => n as nat * inner,
            ProductInput::Choice(n) => n as nat,
            ProductInput::Matrices(n) => n as nat * (out * inner),
        }
    }

    /// How the parts read the input. `None`: whole. `Some((rows, n))`: cut in each of `rows` rows,
    /// where one unit of the axis (`w` rows or columns of a matrix) has `n` entries.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn read(self, by_out: bool, out: nat, inner: nat, w: nat) -> Option<(nat, nat)> {
        match self {
            ProductInput::Vectors(n) => if by_out {
                None
            } else {
                Some((n as nat, w))
            },
            ProductInput::Choice(_) => None,
            ProductInput::Matrices(n) => Some(
                if by_out {
                    (n as nat, w * inner)
                } else {
                    (n as nat * out, w)
                },
            ),
        }
    }

    /// `read`, executable. `None`: a size does not fit in a `u64`.
    pub fn read_exec(self, by_out: bool, out: u64, inner: u64, w: u64) -> (r: Option<
        Option<(u64, u64)>,
    >)
        ensures
            r matches Some(l) ==> reads_den(seq![l])[0] == self.read(
                by_out,
                out as nat,
                inner as nat,
                w as nat,
            ),
    {
        match (self, by_out) {
            (ProductInput::Vectors(_), true) | (ProductInput::Choice(_), _) => Some(None),
            (ProductInput::Vectors(n), false) => Some(Some((n, w))),
            (ProductInput::Matrices(n), true) => Some(Some((n, product(w, inner)?))),
            (ProductInput::Matrices(n), false) => Some(Some((product(n, out)?, w))),
        }
    }
}

/// How the parts read every input.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn operand_reads(
    operands: Seq<ProductInput>,
    by_out: bool,
    out: nat,
    inner: nat,
    w: nat,
) -> Seq<Option<(nat, nat)>> {
    operands.map_values(|o: ProductInput| o.read(by_out, out, inner, w))
}

/// The matrix and the vector of one row of the result.
pub ghost struct RowFactors {
    /// The input that holds the matrix.
    pub input: int,
    /// Which of its matrices.
    pub block: nat,
    /// Which vector.
    pub vector: nat,
}

/// What such an op computes, for matrices of any size.
pub ghost struct ProductForm {
    /// Rows of the result.
    pub rows: nat,
    /// What each input holds. The first holds the vectors.
    pub operands: Seq<ProductInput>,
    /// Whether the op has a value for these choices.
    pub admits: spec_fn(Seq<Tensor>) -> bool,
    /// The matrix and the vector whose product a row of the result is, given the choices. `None`:
    /// the row is zeros.
    pub pick: spec_fn(Seq<Tensor>, nat) -> Option<RowFactors>,
}

impl ProductForm {
    /// The inputs that hold choices. The entries of the other inputs are empty.
    // verus-lint: allow(no-new-open-spec): what such an op reads; its statement and every op's lemma unfold it
    pub open spec fn choices(self, ins: Seq<Seq<Tensor>>) -> Seq<Tensor> {
        Seq::new(
            self.operands.len(),
            |i: int|
                if self.operands[i] is Choice {
                    ins[i][0]
                } else {
                    Seq::empty()
                },
        )
    }

    /// The first input holds the vectors, and every pick is a vector and a matrix that the inputs
    /// hold.
    #[verifier::opaque]
    pub open spec fn picks_inside(self) -> bool {
        &&& self.operands.len() > 0
        &&& self.operands[0] is Vectors
        &&& forall|said: Seq<Tensor>, p: nat|
            #![trigger (self.pick)(said, p)]
            p < self.rows ==> ((self.pick)(said, p) matches Some(q) ==> {
                &&& q.vector < self.operands[0]->Vectors_0
                &&& 0 <= q.input < self.operands.len()
                &&& (self.operands[q.input] matches ProductInput::Matrices(n) && q.block < n)
            })
    }

    /// Each input is one tensor, as long as what `operands` says it holds.
    #[verifier::opaque]
    pub open spec fn fits(self, out: nat, inner: nat, ins: Seq<Seq<Tensor>>) -> bool {
        single(ins, self.operands.len()) && forall|i: int|
            0 <= i < self.operands.len() ==> (#[trigger] ins[i])[0].len() == self.operands[i].len(
                out,
                inner,
            )
    }

    /// Row `p` of the result.
    // verus-lint: allow(no-new-open-spec): what such an op computes; its statement and every op's lemma unfold it
    pub open spec fn row_at(self, out: nat, inner: nat, ins: Seq<Seq<Tensor>>, p: nat) -> Tensor {
        match (self.pick)(self.choices(ins), p) {
            Some(q) => xmv(
                row(ins[q.input][0], out * inner, q.block),
                out,
                inner,
                row(ins[0][0], inner, q.vector),
            ),
            None => zero_tensor(out),
        }
    }

    /// The op's value, for matrices of `out` rows of `inner`.
    // verus-lint: allow(no-new-open-spec): what such an op computes; its statement and every op's lemma unfold it
    pub open spec fn exact(self, out: nat, inner: nat, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if self.fits(out, inner, ins) && (self.admits)(self.choices(ins)) {
            Some(by_row(self.rows, out, |p: nat| self.row_at(out, inner, ins, p)))
        } else {
            None
        }
    }
}

/// The words of such an op, taken apart.
pub struct ProductWords {
    /// Rows of a matrix.
    pub out: u64,
    /// Its columns.
    pub inner: u64,
    /// The words that no split changes, in their order.
    pub rest: Vec<u64>,
}

/// **An op whose every row of the result is one matrix times one vector.**
pub trait ProductOp: Formatted {
    /// The words `rest`, without the matrices' size, for which the op is such a product.
    spec fn takes(rest: Seq<u64>) -> bool;

    /// The op's words: `rest` with the matrices' size put in its places.
    spec fn words(rest: Seq<u64>, out: nat, inner: nat) -> Seq<nat>;

    /// What the op computes. It does not depend on the matrices' size.
    spec fn form(rest: Seq<u64>) -> ProductForm;

    /// `form` gives the op's value.
    proof fn lemma_products(rest: Seq<u64>, out: nat, inner: nat, ins: Seq<Seq<Tensor>>)
        requires
            Self::takes(rest),
        ensures
            Self::exact(Self::words(rest, out, inner), ins) == Self::form(rest).exact(
                out,
                inner,
                ins,
            ),
            Self::form(rest).picks_inside(),
    ;

    /// Takes the words apart. `None`: with these words the op is not such a product.
    fn sizes(words: &[u64]) -> (r: Option<ProductWords>)
        ensures
            r matches Some(z) ==> Self::takes(z.rest@) && attr_words(words@) == Self::words(
                z.rest@,
                z.out as nat,
                z.inner as nat,
            ),
    ;

    /// The rows of the result and what each input holds. `None`: the op does not have `inputs`
    /// inputs.
    fn operands(rest: &[u64], inputs: usize) -> (r: Option<(u64, Vec<ProductInput>)>)
        requires
            Self::takes(rest@),
        ensures
            r matches Some(z) ==> z.0 == Self::form(rest@).rows && z.1@ == Self::form(
                rest@,
            ).operands,
    ;
}

/// `coral/matmul`: every row of the input times the one matrix.
impl ProductOp for Matmul {
    open spec fn takes(rest: Seq<u64>) -> bool {
        rest.len() == 2
    }

    open spec fn words(rest: Seq<u64>, out: nat, inner: nat) -> Seq<nat> {
        seq![rest[0] as nat, out, inner, rest[1] as nat]
    }

    open spec fn form(rest: Seq<u64>) -> ProductForm {
        ProductForm {
            rows: rest[0] as nat,
            operands: seq![ProductInput::Vectors(rest[0]), ProductInput::Matrices(1)],
            admits: |said: Seq<Tensor>| true,
            pick: |said: Seq<Tensor>, p: nat| Some(RowFactors { input: 1, block: 0, vector: p }),
        }
    }

    proof fn lemma_products(rest: Seq<u64>, out: nat, inner: nat, ins: Seq<Seq<Tensor>>) {
        let (form, places) = (Self::form(rest), rest[0] as nat);
        reveal(ProductForm::picks_inside);
        assert(form.operands[0].len(out, inner) == places * inner && form.operands[1].len(
            out,
            inner,
        ) == 1 * (out * inner));
        assert(form.fits(out, inner, ins) == (single(ins, 2) && ins[0][0].len() == places * inner
            && ins[1][0].len() == out * inner)) by {
            reveal(ProductForm::fits);
        }
        if form.fits(out, inner, ins) {
            let weight = ins[1][0];
            lemma_row(weight, 1, out * inner, 0);
            assert(row(weight, out * inner, 0) =~= weight);
            let f = |p: nat| xmv(ins[1][0], out, inner, row(ins[0][0], inner, p));
            lemma_by_row_ext(places, out, f, |p: nat| form.row_at(out, inner, ins, p));
        }
    }

    fn sizes(words: &[u64]) -> (r: Option<ProductWords>) {
        if words.len() != 4 {
            return None;
        }
        let z = ProductWords { out: words[1], inner: words[2], rest: vec![words[0], words[3]] };
        assert(attr_words(words@) =~= Self::words(z.rest@, z.out as nat, z.inner as nat));
        Some(z)
    }

    fn operands(rest: &[u64], inputs: usize) -> (r: Option<(u64, Vec<ProductInput>)>) {
        if inputs != 2 {
            return None;
        }
        let l = vec![ProductInput::Vectors(rest[0]), ProductInput::Matrices(1)];
        assert(l@ =~= Self::form(rest@).operands);
        Some((rest[0], l))
    }
}

/// `coral/expert-product`: row `j` of the result is the matrix of the `j`-th expert taken, times
/// the one input row, or times input row `j` if the word `own` is 1. The words that no split of the
/// matrices changes are experts, chosen, own, from, count, parts and format.
impl ProductOp for ExpertProduct {
    open spec fn takes(rest: Seq<u64>) -> bool {
        rest.len() == 7 && rest[5] >= 1 && rest[4] as int % rest[5] as int == 0
    }

    open spec fn words(rest: Seq<u64>, out: nat, inner: nat) -> Seq<nat> {
        seq![
            rest[0] as nat,
            rest[1] as nat,
            inner,
            out,
            rest[2] as nat,
            rest[3] as nat,
            rest[4] as nat,
            rest[5] as nat,
            rest[6] as nat,
        ]
    }

    open spec fn form(rest: Seq<u64>) -> ProductForm {
        let (experts, chosen, own, from, count, parts) = (
            rest[0],
            rest[1],
            rest[2],
            rest[3],
            rest[4],
            rest[5],
        );
        let size = count / parts;
        ProductForm {
            rows: chosen as nat,
            operands: Seq::new(
                2 + parts as nat,
                |i: int|
                    if i == 0 {
                        ProductInput::Vectors(
                            if own == 1 {
                                chosen
                            } else {
                                1
                            },
                        )
                    } else if i == 1 {
                        ProductInput::Choice(chosen)
                    } else {
                        ProductInput::Matrices(size)
                    },
            ),
            admits: |said: Seq<Tensor>| names_experts(said[1], experts as nat),
            pick: |said: Seq<Tensor>, j: nat|
                {
                    let b = said[1][j as int].floor() - from;
                    if 0 <= b < count {
                        Some(
                            RowFactors {
                                input: 2 + b / size as int,
                                block: (b % size as int) as nat,
                                vector: if own == 1 {
                                    j
                                } else {
                                    0
                                },
                            },
                        )
                    } else {
                        None
                    }
                },
        }
    }

    proof fn lemma_products(rest: Seq<u64>, out: nat, inner: nat, ins: Seq<Seq<Tensor>>) {
        let (w, form) = (Self::words(rest, out, inner), Self::form(rest));
        lemma_expert_picks(rest);
        assert(form.fits(out, inner, ins) == product_fits(w, ins)) by {
            lemma_expert_fits(rest, out, inner, ins);
        }
        reveal(expert_product_exact);
        if form.fits(out, inner, ins) {
            assert(form.choices(ins)[1] == ins[1][0]);
            let (f, g) = (|j: nat| expert_row(w, ins, j), |p: nat| form.row_at(out, inner, ins, p));
            assert forall|j: nat| j < rest[1] implies #[trigger] f(j) == g(j) by {}
            lemma_by_row_ext(rest[1] as nat, out, f, g);
        }
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn sizes(words: &[u64]) -> (r: Option<ProductWords>) {
        if words.len() != 9 || words[7] == 0 || words[6] % words[7] != 0 {
            return None;
        }
        let rest = vec![words[0], words[1], words[4], words[5], words[6], words[7], words[8]];
        let z = ProductWords { out: words[3], inner: words[2], rest };
        assert(attr_words(words@) =~= Self::words(z.rest@, z.out as nat, z.inner as nat));
        Some(z)
    }

    fn operands(rest: &[u64], inputs: usize) -> (r: Option<(u64, Vec<ProductInput>)>) {
        if inputs < 2 || (inputs - 2) as u64 != rest[5] {
            return None;
        }
        let mut l =
            vec![ProductInput::Vectors(if rest[2] == 1 { rest[1] } else { 1 }), ProductInput::Choice(rest[1])];
        let size = rest[4] / rest[5];
        while l.len() < inputs
            invariant
                2 <= l@.len() <= inputs,
                inputs == 2 + rest@[5],
                rest@.len() == 7 && rest@[5] >= 1,
                size == rest@[4] / rest@[5],
                forall|i: int|
                    0 <= i < l@.len() ==> #[trigger] l@[i] == Self::form(rest@).operands[i],
            decreases inputs - l@.len(),
        {
            l.push(ProductInput::Matrices(size));
        }
        assert(l@ =~= Self::form(rest@).operands);
        Some((rest[1], l))
    }
}

/// The picks of `expert-product` lie in its inputs: an expert outside `from .. from + count` has no
/// pick.
proof fn lemma_expert_picks(rest: Seq<u64>)
    requires
        ExpertProduct::takes(rest),
    ensures
        ExpertProduct::form(rest).picks_inside(),
{
    let form = ExpertProduct::form(rest);
    let (chosen, own, count, parts) = (rest[1], rest[2], rest[4] as int, rest[5] as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(count, parts);
    assert forall|said: Seq<Tensor>, p: nat|
        #![trigger (form.pick)(said, p)]
        p < form.rows implies ((form.pick)(said, p) matches Some(q) ==> {
        &&& q.vector < form.operands[0]->Vectors_0
        &&& 0 <= q.input < form.operands.len()
        &&& (form.operands[q.input] matches ProductInput::Matrices(n) && q.block < n)
    }) by {
        let b = said[1][p as int].floor() - rest[3];
        if 0 <= b < count {
            lemma_index_digits(b as nat, parts as nat, (count / parts) as nat);
        }
    }
    reveal(ProductForm::picks_inside);
}

/// `ProductForm::fits` is the op's own test of its inputs' lengths, `product_fits`.
proof fn lemma_expert_fits(rest: Seq<u64>, out: nat, inner: nat, ins: Seq<Seq<Tensor>>)
    requires
        ExpertProduct::takes(rest),
    ensures
        ExpertProduct::form(rest).fits(out, inner, ins) == product_fits(
            ExpertProduct::words(rest, out, inner),
            ins,
        ),
{
    let (w, form) = (ExpertProduct::words(rest, out, inner), ExpertProduct::form(rest));
    reveal(ProductForm::fits);
    reveal(product_fits);
    reveal(single);
    assert(form.operands[0].len(out, inner) == rows_in(w) * w[2] && form.operands[1].len(out, inner)
        == w[1]);
    assert forall|i: int| 2 <= i < form.operands.len() implies (#[trigger] form.operands[i]).len(
        out,
        inner,
    ) == part_size(w) * (w[3] * w[2]) by {}
    if form.fits(out, inner, ins) {
        assert(ins[0][0].len() == form.operands[0].len(out, inner) && ins[1][0].len()
            == form.operands[1].len(out, inner));
        assert forall|k: int| 2 <= k < ins.len() implies (#[trigger] ins[k])[0].len() == part_size(
            w,
        ) * (w[3] * w[2]) by {
            assert(ins[k][0].len() == form.operands[k].len(out, inner));
        }
    } else if product_fits(w, ins) {
        assert forall|i: int| 0 <= i < form.operands.len() implies (#[trigger] ins[i])[0].len()
            == form.operands[i].len(out, inner) by {
            if i >= 2 {
                assert(form.operands[i].len(out, inner) == part_size(w) * (w[3] * w[2]));
            }
        }
    }
}

// ---------------------------------------------------------------- The partition
/// Op `o` is an `A` with the words `rest`, for matrices of `out` rows of `inner`.
pub fn product_row<A: ProductOp>(
    ops: &[RegisteredSpec],
    o: u64,
    rest: &[u64],
    out: u64,
    inner: u64,
) -> (r: bool)
    ensures
        r ==> op_is::<A>(ops@, OpId(o as nat), A::words(rest@, out as nat, inner as nat)),
{
    if !check_op_family::<A>(ops, o) {
        return false;
    }
    match A::sizes(ops[o as usize].attributes.as_slice()) {
        Some(z) => z.out == out && z.inner == inner && same_words(&z.rest, rest),
        None => false,
    }
}

/// The split by the matrices' rows (`by_out`) or by their columns, in units of `w`.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn products_split<A: ProductOp>(
    by_out: bool,
    rest: Seq<u64>,
    out: nat,
    inner: nat,
    w: nat,
) -> OpSplit {
    OpSplit {
        whole: A::words(rest, out, inner),
        part: |m: nat|
            if by_out {
                A::words(rest, m, inner)
            } else {
                A::words(rest, out, m)
            },
        w,
        reads: operand_reads(A::form(rest).operands, by_out, out, inner, w),
    }
}

/// The split's ops: the whole, the parts with their runs of the matrices' rows or columns, the
/// slices that the parts read, and the combine.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn products_ops<A: ProductOp>(
    x: SplitAxis,
    u: PartUseData,
    rest: Seq<u64>,
    out: nat,
    inner: nat,
    w: nat,
) -> bool {
    let rows = A::form(rest).rows;
    &&& A::takes(rest)
    &&& split_ops::<A>(x, u, products_split::<A>(u.axis is Output, rest, out, inner, w))
    &&& if u.axis is Output {
        out == x.extent * w && outputs_ok(x, u, rows, w)
    } else {
        inner == x.extent * w && u.out_slices is None && is_sum(
            x,
            OpId(u.combine as nat),
            rows * out,
        )
    }
}

// ---------------------------------------------------------------- What a part reads
/// The size of a part's matrices, if the part has `m` of their rows (`by_out`) or `m` of their
/// columns.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn part_size_of(by_out: bool, out: nat, inner: nat, m: nat) -> (nat, nat) {
    if by_out {
        (m, inner)
    } else {
        (out, m)
    }
}

/// If the parts read an input sliced, its rows add up to its length, and what a part reads is as
/// long as the input of an op of the part's size. If they read it whole, its length does not depend
/// on the split.
proof fn lemma_operand_read(
    x: SplitAxis,
    o: ProductInput,
    by_out: bool,
    size: (nat, nat),
    w: nat,
    k: int,
    t: Tensor,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        (if by_out {
            size.0
        } else {
            size.1
        }) == x.extent * w,
    ensures
        o.read(by_out, size.0, size.1, w) matches Some(l) ==> o.len(size.0, size.1) == l.0 * (
        x.extent as nat * l.1),
        ({
            let s = part_size_of(by_out, size.0, size.1, x.width(k, w));
            match o.read(by_out, size.0, size.1, w) {
                Some(l) => x.cuts(l.0, l.1).cut(t, k).len() == o.len(s.0, s.1),
                None => o.len(s.0, s.1) == o.len(size.0, size.1),
            }
        }),
{
    let ((out, inner), e, m) = (size, x.extent as int, x.width(k, w));
    if let Some(l) = o.read(by_out, out, inner, w) {
        let c = x.cuts(l.0, l.1);
        lemma_axis_cuts(x, l.0, l.1);
        lemma_run_at(x.parts@, x.extent as nat, k);
        lemma_by_row_len(l.0, c.part_width(k), |r: nat| c.piece(t, k, r));
        if let ProductInput::Matrices(n) = o {
            if by_out {
                vstd::arithmetic::mul::lemma_mul_is_associative(e, w as int, inner as int);
                vstd::arithmetic::mul::lemma_mul_is_associative(
                    hi_of(x.parts@, k) - lo_of(x.parts@, k),
                    w as int,
                    inner as int,
                );
            } else {
                vstd::arithmetic::mul::lemma_mul_is_associative(n as int, out as int, inner as int);
                vstd::arithmetic::mul::lemma_mul_is_associative(n as int, out as int, m as int);
            }
        }
    }
}

/// The inputs fit the whole exactly if the sliced ones have the lengths of their rows
/// (`fits_reads`) and what part `k` reads fits the part. Then the part reads the same choices as
/// the whole.
proof fn lemma_form_fits(
    x: SplitAxis,
    form: ProductForm,
    by_out: bool,
    size: (nat, nat),
    w: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        (if by_out {
            size.0
        } else {
            size.1
        }) == x.extent * w,
    ensures
        ({
            let reads = operand_reads(form.operands, by_out, size.0, size.1, w);
            let (s, ins) = (
                part_size_of(by_out, size.0, size.1, x.width(k, w)),
                read_ins(x, reads, cs, k),
            );
            &&& form.fits(size.0, size.1, cs) == (fits_reads(x, reads, cs) && form.fits(
                s.0,
                s.1,
                ins,
            ))
            &&& form.fits(size.0, size.1, cs) ==> form.choices(ins) == form.choices(cs)
        }),
{
    let reads = operand_reads(form.operands, by_out, size.0, size.1, w);
    let (s, ins) = (part_size_of(by_out, size.0, size.1, x.width(k, w)), read_ins(x, reads, cs, k));
    reveal(ProductForm::fits);
    reveal(fits_reads);
    reveal(single);
    assert forall|i: int| 0 <= i < form.operands.len() && cs.len() == form.operands.len() implies {
        &&& reads[i] == form.operands[i].read(by_out, size.0, size.1, w)
        &&& reads[i] matches Some(l) ==> #[trigger] form.operands[i].len(size.0, size.1) == l.0 * (
        x.extent as nat * l.1) && ins[i].len() == 1 && ins[i][0].len() == form.operands[i].len(
            s.0,
            s.1,
        )
        &&& reads[i] is None ==> ins[i] == cs[i] && form.operands[i].len(s.0, s.1)
            == form.operands[i].len(size.0, size.1)
    } by {
        lemma_operand_read(x, form.operands[i], by_out, size, w, k, cs[i][0]);
    }
    if form.fits(size.0, size.1, cs) {
        assert forall|i: int| 0 <= i < form.operands.len() implies (#[trigger] ins[i]).len() == 1
            && ins[i][0].len() == form.operands[i].len(s.0, s.1) by {
            assert(cs[i].len() == 1 && cs[i][0].len() == form.operands[i].len(size.0, size.1));
        }
        assert forall|i: int| 0 <= i < reads.len() && reads[i] is Some implies (
        #[trigger] cs[i])[0].len() == reads[i]->Some_0.0 * (x.extent as nat
            * reads[i]->Some_0.1) by {
            assert(cs[i][0].len() == form.operands[i].len(size.0, size.1));
        }
        assert(form.choices(ins) =~= form.choices(cs));
    } else if fits_reads(x, reads, cs) && form.fits(s.0, s.1, ins) {
        assert forall|i: int| 0 <= i < form.operands.len() implies (#[trigger] cs[i])[0].len()
            == form.operands[i].len(size.0, size.1) by {
            assert(ins[i][0].len() == form.operands[i].len(s.0, s.1));
            assert(form.operands[i].len(size.0, size.1) == form.operands[i].len(size.0, size.1));
        }
    }
}

/// Row `p` of the result has `out` entries.
proof fn lemma_row_len(form: ProductForm, out: nat, inner: nat, ins: Seq<Seq<Tensor>>, p: nat)
    ensures
        form.row_at(out, inner, ins, p).len() == out,
{
    reveal(xmv);
}

/// The matrix and the vector that row `p` uses lie in the inputs.
proof fn lemma_picked(form: ProductForm, out: nat, inner: nat, ins: Seq<Seq<Tensor>>, p: nat)
    requires
        form.picks_inside(),
        form.fits(out, inner, ins),
        p < form.rows,
    ensures
        (form.pick)(form.choices(ins), p) matches Some(q) ==> {
            &&& form.operands[0] matches ProductInput::Vectors(n) && q.vector < n && ins[0][0].len()
                == n * inner
            &&& form.operands[q.input] matches ProductInput::Matrices(n) && q.block < n
                && ins[q.input][0].len() == n * (out * inner)
            &&& 0 <= q.input < form.operands.len()
        },
{
    reveal(ProductForm::picks_inside);
    reveal(ProductForm::fits);
    if let Some(q) = (form.pick)(form.choices(ins), p) {
        assert(ins[0][0].len() == form.operands[0].len(out, inner));
        assert(ins[q.input][0].len() == form.operands[q.input].len(out, inner));
    }
}

// ---------------------------------------------------------------- By the matrices' rows
/// **Row `p` of a part is its run of row `p` of the whole.**
proof fn lemma_row_cut(
    x: SplitAxis,
    form: ProductForm,
    size: (nat, nat),
    w: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
    p: nat,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        form.picks_inside(),
        form.fits(size.0, size.1, cs),
        size.0 == x.extent * w,
        p < form.rows,
    ensures
        ({
            let ins = read_ins(x, operand_reads(form.operands, true, size.0, size.1, w), cs, k);
            let b = x.cuts(1, w).b;
            form.row_at(x.width(k, w), size.1, ins, p) == form.row_at(
                size.0,
                size.1,
                cs,
                p,
            ).subrange((b[k] * w) as int, (b[k + 1] * w) as int)
        }),
{
    let ((out, inner), m, c) = (size, x.width(k, w), x.cuts(1, w));
    let ins = read_ins(x, operand_reads(form.operands, true, out, inner, w), cs, k);
    let (lo, hi) = (c.b[k] * w, c.b[k + 1] * w);
    lemma_axis_cuts(x, 1, w);
    lemma_cut_bounds(c, k);
    lemma_form_fits(x, form, true, size, w, cs, k);
    lemma_picked(form, out, inner, cs, p);
    match (form.pick)(form.choices(cs), p) {
        None => lemma_zero_run(out, lo, hi),
        Some(q) => {
            let n = form.operands[q.input]->Matrices_0 as nat;
            let (d, t) = (x.cuts(n, w * inner), cs[q.input][0]);
            lemma_axis_cuts(x, n, w * inner);
            vstd::arithmetic::mul::lemma_mul_is_associative(
                x.extent as int,
                w as int,
                inner as int,
            );
            vstd::arithmetic::mul::lemma_mul_is_associative(c.b[k] as int, w as int, inner as int);
            vstd::arithmetic::mul::lemma_mul_is_associative(
                c.b[k + 1] as int,
                w as int,
                inner as int,
            );
            vstd::arithmetic::mul::lemma_mul_is_associative(
                c.b[k + 1] - c.b[k],
                w as int,
                inner as int,
            );
            lemma_cut_row(d, t, k, q.block);
            lemma_row(t, n, out * inner, q.block);
            lemma_row(cs[0][0], form.operands[0]->Vectors_0 as nat, inner, q.vector);
            assert(form.operands[0] is Vectors && ins[0] == cs[0]) by {
                reveal(ProductForm::fits);
                reveal(single);
            }
            assert(ins[q.input][0] == d.cut(t, k)) by {
                reveal(ProductForm::fits);
                reveal(single);
            }
            lemma_rows_split(
                MatVec {
                    m: row(t, out * inner, q.block),
                    rows: out,
                    cols: inner,
                    x: row(cs[0][0], inner, q.vector),
                },
                lo,
                hi,
            );
        },
    }
}

// ---------------------------------------------------------------- By the matrices' columns
/// Matrix `b` of the cut of a stack of matrices is a run of the columns of the stack's matrix `b`.
/// `c` cuts every row of every matrix.
proof fn lemma_block_cols(c: Cuts, n: nat, out: nat, t: Tensor, v: Tensor, b: nat, k: int)
    requires
        c.wf(),
        0 <= k < c.n(),
        c.rows == n * out,
        t.len() == c.rows * c.width(),
        b < n,
    ensures
        cols_of(
            row(c.cut(t, k), out * c.part_width(k), b),
            MatVec { m: row(t, out * c.width(), b), rows: out, cols: c.width(), x: v },
            c.b[k] * c.w,
            c.b[k + 1] * c.w,
        ),
{
    let (pw, width, lo, hi, s) = (
        c.part_width(k),
        c.width(),
        c.b[k] * c.w,
        c.b[k + 1] * c.w,
        c.cut(t, k),
    );
    lemma_cut_bounds(c, k);
    lemma_by_row_len(c.rows, pw, |r: nat| c.piece(t, k, r));
    vstd::arithmetic::mul::lemma_mul_is_associative(n as int, out as int, pw as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(n as int, out as int, width as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(b as int, out as int, pw as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(b as int, out as int, width as int);
    let (part, whole) = (row(s, out * pw, b), row(t, out * width, b));
    lemma_row(s, n, out * pw, b);
    lemma_row(t, n, out * width, b);
    assert forall|r: int, j: int|
        #![trigger part[r * (hi - lo) + j]]
        0 <= r < out && 0 <= j < hi - lo implies part[r * (hi - lo) + j] == whole[r * width + (lo
        + j)] by {
        let (r, j) = (r as nat, j as nat);
        lemma_digits(b, n, r, out);
        lemma_digits(r, out, j, pw);
        lemma_digits(r, out, lo + j, width);
        lemma_cut_entry(c, t, k, b * out + r, j);
        lemma_nat_distrib(b * out + r, b * out, r, pw);
        lemma_nat_distrib(b * out + r, b * out, r, width);
        assert(part[(r * pw + j) as int] == s[(b * (out * pw) + (r * pw + j)) as int]);
        assert(whole[(r * width + (lo + j)) as int] == t[(b * (out * width) + (r * width + (lo
            + j))) as int]);
    }
    reveal(cols_of);
}

/// **Entry `r` of row `p` of the whole is the sum of the parts' entries there.**
proof fn lemma_row_sum(
    x: SplitAxis,
    form: ProductForm,
    size: (nat, nat),
    w: nat,
    cs: Seq<Seq<Tensor>>,
    p: nat,
    r: nat,
)
    requires
        x.wf(),
        form.picks_inside(),
        form.fits(size.0, size.1, cs),
        size.1 == x.extent * w,
        p < form.rows,
        r < size.0,
    ensures
        form.row_at(size.0, size.1, cs, p)[r as int] == sum_range(
            |k: int|
                form.row_at(
                    size.0,
                    x.width(k, w),
                    read_ins(x, operand_reads(form.operands, false, size.0, size.1, w), cs, k),
                    p,
                )[r as int],
            0,
            x.parts@.len() as int,
        ),
{
    let ((out, inner), c, n) = (size, x.cuts(1, w), x.parts@.len());
    let reads = operand_reads(form.operands, false, out, inner, w);
    let g = |k: int| form.row_at(out, x.width(k, w), read_ins(x, reads, cs, k), p)[r as int];
    lemma_axis_cuts(x, 1, w);
    lemma_picked(form, out, inner, cs, p);
    match (form.pick)(form.choices(cs), p) {
        None => {
            assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == 0real by {
                lemma_form_fits(x, form, false, size, w, cs, k);
            }
            lemma_sum_range_zero(g, 0, n as int);
        },
        Some(q) => {
            let blocks = form.operands[q.input]->Matrices_0 as nat;
            let (d, t) = (x.cuts(blocks * out, w), cs[q.input][0]);
            let whole = MatVec {
                m: row(t, out * inner, q.block),
                rows: out,
                cols: inner,
                x: row(cs[0][0], inner, q.vector),
            };
            let (b, ms) = (
                scaled(c.b, w),
                Seq::new(n, |k: int| row(d.cut(t, k), out * x.width(k, w), q.block)),
            );
            lemma_runs_scaled(c.b, n, w);
            lemma_axis_cuts(x, blocks * out, w);
            vstd::arithmetic::mul::lemma_mul_is_associative(
                blocks as int,
                out as int,
                inner as int,
            );
            lemma_row(t, blocks, out * inner, q.block);
            lemma_row(cs[0][0], form.operands[0]->Vectors_0 as nat, inner, q.vector);
            assert forall|k: int| 0 <= k < ms.len() implies cols_of(
                #[trigger] ms[k],
                whole,
                b[k],
                b[k + 1],
            ) by {
                lemma_block_cols(d, blocks, out, t, whole.x, q.block, k);
            }
            lemma_cols_split(ms, whole, b, r);
            let f = |k: int| part_product(ms[k], whole, b[k], b[k + 1]).value()[r as int];
            assert forall|k: int| 0 <= k < n implies #[trigger] f(k) == g(k) by {
                lemma_part_row(x, form, size, w, cs, k, p);
                assert(ms[k] == row(d.cut(t, k), out * x.width(k, w), q.block));
            }
            lemma_sum_range_ext(f, g, 0, n as int);
        },
    }
}

/// Row `p` of a part of the split by columns, where the row is a product: the part's columns of the
/// matrix times its run of the vector.
proof fn lemma_part_row(
    x: SplitAxis,
    form: ProductForm,
    size: (nat, nat),
    w: nat,
    cs: Seq<Seq<Tensor>>,
    k: int,
    p: nat,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        form.picks_inside(),
        form.fits(size.0, size.1, cs),
        size.1 == x.extent * w,
        p < form.rows,
        (form.pick)(form.choices(cs), p) is Some,
    ensures
        ({
            let (q, m, b) = ((form.pick)(form.choices(cs), p)->0, x.width(k, w), x.cuts(1, w).b);
            let ins = read_ins(x, operand_reads(form.operands, false, size.0, size.1, w), cs, k);
            let stack = x.cuts(form.operands[q.input]->Matrices_0 as nat * size.0, w).cut(
                cs[q.input][0],
                k,
            );
            &&& m == b[k + 1] * w - b[k] * w
            &&& form.row_at(size.0, m, ins, p) == xmv(
                row(stack, size.0 * m, q.block),
                size.0,
                m,
                row(cs[0][0], size.1, q.vector).subrange((b[k] * w) as int, (b[k + 1] * w) as int),
            )
        }),
{
    let ((out, inner), m, c, q) = (
        size,
        x.width(k, w),
        x.cuts(1, w),
        (form.pick)(form.choices(cs), p)->0,
    );
    let reads = operand_reads(form.operands, false, out, inner, w);
    let ins = read_ins(x, reads, cs, k);
    lemma_axis_cuts(x, 1, w);
    lemma_cut_bounds(c, k);
    lemma_form_fits(x, form, false, size, w, cs, k);
    lemma_picked(form, out, inner, cs, p);
    let (n, v) = (form.operands[0]->Vectors_0 as nat, cs[0][0]);
    assert(cs.len() == form.operands.len()) by {
        reveal(ProductForm::fits);
        reveal(single);
    }
    assert(reads[0] == Some((n, w)) && ins[0][0] == x.cuts(n, w).cut(v, k));
    lemma_axis_cuts(x, n, w);
    lemma_cut_row(x.cuts(n, w), v, k, q.vector);
    assert(reads[q.input] == Some((form.operands[q.input]->Matrices_0 as nat * out, w)));
}

// ---------------------------------------------------------------- The three facts
/// **By the matrices' rows, a part gives its run of every row of the result.**
proof fn lemma_products_cut<A: ProductOp>(
    x: SplitAxis,
    rest: Seq<u64>,
    out: nat,
    inner: nat,
    w: nat,
)
    requires
        x.wf(),
        A::takes(rest),
        out == x.extent * w,
    ensures
        gives_cuts::<A>(x, products_split::<A>(true, rest, out, inner, w), A::form(rest).rows),
{
    let (z, form) = (products_split::<A>(true, rest, out, inner, w), A::form(rest));
    let c = x.cuts(form.rows, w);
    lemma_axis_cuts(x, form.rows, w);
    lemma_axis_cuts(x, 1, w);
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger] A::exact(z.whole, cs) is Some implies {
        &&& fits_reads(x, z.reads, cs)
        &&& A::exact(z.whole, cs)->0.len() == form.rows * (x.extent as nat * z.w)
        &&& forall|k: int|
            0 <= k < x.parts@.len() ==> #[trigger] value_of_part::<A>(x, z, cs, k) == Some(
                x.cuts(form.rows, z.w).cut(A::exact(z.whole, cs)->0, k),
            )
    } by {
        A::lemma_products(rest, out, inner, cs);
        let f = |p: nat| form.row_at(out, inner, cs, p);
        let y = by_row(form.rows, out, f);
        lemma_by_row_len(form.rows, out, f);
        lemma_form_fits(x, form, true, (out, inner), w, cs, 0);
        assert forall|k: int| 0 <= k < x.parts@.len() implies #[trigger] value_of_part::<A>(
            x,
            z,
            cs,
            k,
        ) == Some(c.cut(y, k)) by {
            let (m, ins) = (x.width(k, w), read_ins(x, z.reads, cs, k));
            A::lemma_products(rest, m, inner, ins);
            lemma_form_fits(x, form, true, (out, inner), w, cs, k);
            let (g, h) = (|p: nat| form.row_at(m, inner, ins, p), |p: nat| c.piece(y, k, p));
            assert forall|p: nat| p < form.rows implies #[trigger] g(p) == h(p) by {
                lemma_row_cut(x, form, (out, inner), w, cs, k, p);
                lemma_row_len(form, out, inner, cs, p);
                lemma_by_row(form.rows, out, f, p);
            }
            lemma_by_row_ext(form.rows, m, g, h);
        }
    }
    reveal(gives_cuts);
}

/// **By the matrices' columns, the parts' values add up to the result.**
proof fn lemma_products_sum<A: ProductOp>(
    x: SplitAxis,
    rest: Seq<u64>,
    out: nat,
    inner: nat,
    w: nat,
)
    requires
        x.wf(),
        A::takes(rest),
        inner == x.extent * w,
    ensures
        gives_sums::<A>(
            x,
            products_split::<A>(false, rest, out, inner, w),
            A::form(rest).rows * out,
        ),
{
    let (z, form, n) = (
        products_split::<A>(false, rest, out, inner, w),
        A::form(rest),
        x.parts@.len() as int,
    );
    let len = form.rows * out;
    assert forall|cs: Seq<Seq<Tensor>>| #[trigger] A::exact(z.whole, cs) is Some implies {
        &&& fits_reads(x, z.reads, cs)
        &&& A::exact(z.whole, cs)->0.len() == len
        &&& forall|k: int|
            0 <= k < n ==> (#[trigger] value_of_part::<A>(x, z, cs, k) matches Some(t) && t.len()
                == len)
        &&& forall|i: int|
            0 <= i < len ==> #[trigger] A::exact(z.whole, cs)->0[i] == sum_range(
                |k: int| value_of_part::<A>(x, z, cs, k)->0[i],
                0,
                n,
            )
    } by {
        A::lemma_products(rest, out, inner, cs);
        lemma_axis_cuts(x, 1, w);
        lemma_form_fits(x, form, false, (out, inner), w, cs, 0);
        let f = |p: nat| form.row_at(out, inner, cs, p);
        let part = |k: int, p: nat| form.row_at(out, x.width(k, w), read_ins(x, z.reads, cs, k), p);
        lemma_by_row_len(form.rows, out, f);
        assert forall|k: int| 0 <= k < n implies #[trigger] value_of_part::<A>(x, z, cs, k) == Some(
            by_row(form.rows, out, |p: nat| part(k, p)),
        ) && value_of_part::<A>(x, z, cs, k)->0.len() == len by {
            let (m, ins) = (x.width(k, w), read_ins(x, z.reads, cs, k));
            A::lemma_products(rest, out, m, ins);
            lemma_form_fits(x, form, false, (out, inner), w, cs, k);
            lemma_by_row_ext(
                form.rows,
                out,
                |p: nat| form.row_at(out, m, ins, p),
                |p: nat| part(k, p),
            );
            lemma_by_row_len(form.rows, out, |p: nat| part(k, p));
        }
        assert forall|i: int| 0 <= i < len implies #[trigger] A::exact(z.whole, cs)->0[i]
            == sum_range(|k: int| value_of_part::<A>(x, z, cs, k)->0[i], 0, n) by {
            lemma_index_digits(i as nat, form.rows, out);
            let (p, r) = ((i / out as int) as nat, (i % out as int) as nat);
            lemma_by_row_at(form.rows, out, f, p, r);
            lemma_row_sum(x, form, (out, inner), w, cs, p, r);
            let g = |k: int|
                form.row_at(out, x.width(k, w), read_ins(x, z.reads, cs, k), p)[r as int];
            let h = |k: int| value_of_part::<A>(x, z, cs, k)->0[i];
            assert forall|k: int| 0 <= k < n implies #[trigger] g(k) == h(k) by {
                assert(value_of_part::<A>(x, z, cs, k) == Some(
                    by_row(form.rows, out, |p: nat| part(k, p)),
                ));
                lemma_by_row_at(form.rows, out, |p: nat| part(k, p), p, r);
            }
            lemma_sum_range_ext(g, h, 0, n);
        }
    }
    reveal(gives_sums);
}

/// **Where the first part has a value, the whole has one.**
proof fn lemma_products_shape<A: ProductOp>(
    x: SplitAxis,
    by_out: bool,
    rest: Seq<u64>,
    out: nat,
    inner: nat,
    w: nat,
)
    requires
        x.wf(),
        A::takes(rest),
        (if by_out {
            out
        } else {
            inner
        }) == x.extent * w,
    ensures
        part_fixes_shape::<A>(x, products_split::<A>(by_out, rest, out, inner, w)),
{
    let (z, form, m) = (
        products_split::<A>(by_out, rest, out, inner, w),
        A::form(rest),
        x.width(0, w),
    );
    let s = part_size_of(by_out, out, inner, m);
    assert((z.part)(m) == A::words(rest, s.0, s.1));
    assert forall|ins: Seq<Seq<Tensor>>| #[trigger]
        A::exact((z.part)(m), ins) is Some implies single(ins, z.reads.len()) by {
        A::lemma_products(rest, s.0, s.1, ins);
        reveal(ProductForm::fits);
    }
    assert forall|cs: Seq<Seq<Tensor>>|
        fits_reads(x, z.reads, cs) && #[trigger] value_of_part::<A>(
            x,
            z,
            cs,
            0,
        ) is Some implies A::exact(z.whole, cs) is Some by {
        A::lemma_products(rest, s.0, s.1, read_ins(x, z.reads, cs, 0));
        A::lemma_products(rest, out, inner, cs);
        lemma_form_fits(x, form, by_out, (out, inner), w, cs, 0);
    }
    reveal(part_fixes_shape);
}

/// **Both splits of an op whose rows are products are exact**: core's statement for the partition.
pub proof fn lemma_products_split<
    O: At<A, G> + At<Slice, S> + At<Concat, C> + At<Add, D>,
    A: ProductOp,
    G,
    S,
    C,
    D,
>(x: SplitAxis, u: PartUseData, rest: Seq<u64>, out: nat, inner: nat, w: nat)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        products_ops::<A>(x, u, rest, out, inner, w),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let by_out = u.axis is Output;
    let z = products_split::<A>(by_out, rest, out, inner, w);
    lemma_products_shape::<A>(x, by_out, rest, out, inner, w);
    if by_out {
        lemma_products_cut::<A>(x, rest, out, inner, w);
        lemma_cut_split::<O, A, G, S, C>(x, u, z, A::form(rest).rows);
    } else {
        lemma_products_sum::<A>(x, rest, out, inner, w);
        lemma_sum_split::<O, A, G, S, D>(x, u, z, A::form(rest).rows * out);
    }
}

} // verus!
