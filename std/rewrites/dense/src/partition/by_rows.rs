//! The split of an op that makes its result row by row: row `r` of the result comes from row `r` of
//! each input, or from an input that every row reads whole ([`Read`]). What a row stands for, such
//! as a head, a gate or one place of a value, depends on the op. A part has its run of the rows of
//! each place and does to them what the whole does, so one proof serves every such op ([`RowOp`]),
//! for example `slice` and `concat` by rows, the sigmoid gate and the norms.
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
use crate::partition::law::PartitionRefusal;
#[cfg(verus_keep_ghost)]
use crate::partition::rotate::{lemma_head_bounds, lemma_head_of_run, lemma_heads_run};
#[cfg(verus_keep_ghost)]
use crate::partition::small_ops::*;
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{columns_of, concat_exact, pieces_at, width_upto};
#[cfg(verus_keep_ghost)]
use coral_op_dense::gate::gated_sigmoid_exact;
use coral_op_dense::gate::GatedSigmoid;
#[cfg(verus_keep_ghost)]
use coral_math::index::{
    lemma_digits, lemma_index_digits, lemma_nat_distrib, lemma_row, lemma_split_digits, row,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{
    by_row, lemma_by_row, lemma_by_row_at, lemma_by_row_ext, lemma_by_row_len, single,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::delta::sigmoid;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{opt_ops, ops_den, OpListData, PartUseData};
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
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use coral_graph_ir::plugin::op::OpSpec;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What such an op does
/// The marker type under which this crate implements [`RowOp`] for the dense operators.
pub struct Dense;

/// How an op that makes its result row by row reads one input.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Read {
    /// Row `r` of the result reads row `r` of the input, which has this many entries.
    Rows(u64),
    /// Every row of the result reads the whole input, which has this many entries.
    Whole(u64),
}

impl Read {
    /// The number of entries of the input, for a result of `rows` rows.
    // verus-lint: allow(no-new-open-spec): what an op that works row by row reads; its statement and every op's lemma unfold it
    pub open spec fn len(self, rows: nat) -> nat {
        match self {
            Read::Rows(v) => rows * v as nat,
            Read::Whole(v) => v as nat,
        }
    }

    /// What row `r` of the result reads of the input `t`.
    // verus-lint: allow(no-new-open-spec): what an op that works row by row reads; its statement and every op's lemma unfold it
    pub open spec fn at(self, t: Tensor, r: nat) -> Tensor {
        match self {
            Read::Rows(v) => row(t, v as nat, r),
            Read::Whole(_) => t,
        }
    }
}

/// What an op computes that makes its result row by row.
pub ghost struct RowWork {
    /// How it reads each input.
    pub reads: Seq<Read>,
    /// Entries in a row of the result.
    pub out: nat,
    /// One row of the result, from what it reads of each input.
    pub value: spec_fn(Seq<Tensor>) -> Tensor,
}

impl RowWork {
    /// Each input is one tensor, with the length that `rows` rows read.
    #[verifier::opaque]
    pub open spec fn fits(self, rows: nat, ins: Seq<Seq<Tensor>>) -> bool {
        single(ins, self.reads.len()) && forall|i: int|
            0 <= i < self.reads.len() ==> (#[trigger] ins[i])[0].len() == self.reads[i].len(rows)
    }

    /// What row `r` reads of each input.
    // verus-lint: allow(no-new-open-spec): what an op that works row by row reads; its statement and every op's lemma unfold it
    pub open spec fn at(self, ins: Seq<Seq<Tensor>>, r: nat) -> Seq<Tensor> {
        Seq::new(self.reads.len(), |i: int| self.reads[i].at(ins[i][0], r))
    }

    /// The result of `rows` rows.
    // verus-lint: allow(no-new-open-spec): what an op that works row by row computes; its statement and every op's lemma unfold it
    pub open spec fn result(self, rows: nat, ins: Seq<Seq<Tensor>>) -> Tensor {
        by_row(rows, self.out, |r: nat| (self.value)(self.at(ins, r)))
    }

    /// The op's value: its result where the inputs fit, otherwise none.
    // verus-lint: allow(no-new-open-spec): what an op that works row by row computes; its statement and every op's lemma unfold it
    pub open spec fn exact(self, rows: nat, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if self.fits(rows, ins) {
            Some(self.result(rows, ins))
        } else {
            None
        }
    }
}

/// **An op that makes its result row by row.** One of its words counts the rows; the others,
/// `more`, say what it does to one row (`RowOp::words`). `M` is a marker type of the implementing
/// crate, which lets a crate implement this trait for an operator of another crate.
pub trait RowOp<M>: OpSpec {
    /// The words `more` with which the op works row by row.
    spec fn takes(more: Seq<u64>) -> bool;

    /// All words of the op, for `rows` rows.
    spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat>;

    /// What the op does with these words.
    spec fn form(more: Seq<u64>) -> RowWork;

    /// The op's value is that of its form, for any number of rows.
    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>)
        requires
            Self::takes(more),
        ensures
            Self::exact(Self::words(rows, more), ins) == Self::form(more).exact(rows, ins),
    ;

    /// Splits `words` into the number of rows and the other words.
    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>)
        ensures
            r matches Some(z) ==> attr_words(words@) == Self::words(z.0 as nat, z.1@),
    ;

    /// How the op reads its inputs, and the number of entries in a row of its result. Refuses words
    /// with which the op does not work row by row.
    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>)
        ensures
            r matches Ok(z) ==> Self::takes(more@) && z.0@ == Self::form(more@).reads && z.1
                == Self::form(more@).out,
    ;
}

/// The number of rows of an op whose first word counts them, and the words after it.
pub fn first_counts(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>)
    ensures
        r matches Some(z) ==> attr_words(words@) == seq![z.0 as nat] + attr_words(z.1@),
{
    if words.is_empty() {
        return None;
    }
    let mut more: Vec<u64> = Vec::new();
    let mut i: usize = 1;
    while i < words.len()
        invariant
            1 <= i <= words@.len(),
            more@ =~= words@.subrange(1, i as int),
        decreases words@.len() - i,
    {
        more.push(words[i]);
        i += 1;
    }
    assert(attr_words(words@) =~= seq![words@[0] as nat] + attr_words(more@));
    Some((words[0], more))
}

/// **An op that computes what an `A` over all its rows computes, in words of its own**, so it can
/// be split into parts that are `A`s. Every [`RowOp`] is one for itself. Another op can implement
/// this if `A` computes any run of its rows.
pub trait Whole<A: RowOp<M>, M>: OpSpec {
    /// The words of the whole op, for `rows` rows.
    spec fn whole_words(rows: nat, more: Seq<u64>) -> Seq<nat>;

    /// The op has the value of an `A` over `rows` rows.
    proof fn lemma_whole(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>)
        requires
            A::takes(more),
        ensures
            Self::exact(Self::whole_words(rows, more), ins) == A::form(more).exact(rows, ins),
    ;

    /// Splits `words` into the number of rows and the other words, those in the order in which an
    /// `A` has them.
    fn whole_rows(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>)
        ensures
            r matches Some(z) ==> attr_words(words@) == Self::whole_words(z.0 as nat, z.1@),
    ;
}

impl<A: RowOp<M>, M> Whole<A, M> for A {
    open spec fn whole_words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        A::words(rows, more)
    }

    proof fn lemma_whole(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        A::lemma_by_rows(rows, more, ins);
    }

    fn whole_rows(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        A::rows_of(words)
    }
}

/// `coral/slice`: a run of each row.
impl RowOp<Dense> for Slice {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 3
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Rows(more[0])],
            out: more[2] as nat,
            value: |x: Seq<Tensor>| columns_of(x[0], more[1] as nat, more[2] as nat),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let (w, form) = (seq![rows] + attr_words(more), Self::form(more));
        reveal(RowWork::fits);
        reveal(single);
        if form.fits(rows, ins) {
            let f = |r: nat| columns_of(row(ins[0][0], w[1], r), w[2], w[3]);
            lemma_by_row_ext(rows, form.out, f, |r: nat| (form.value)(form.at(ins, r)));
        }
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 3 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let reads = vec![Read::Rows(more[0])];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, more[2]))
    }
}

/// `coral/concat`: the rows of the inputs, one after the other.
impl RowOp<Dense> for Concat {
    open spec fn takes(more: Seq<u64>) -> bool {
        true
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: more.map_values(|w: u64| Read::Rows(w)),
            out: width_upto(seq![0nat] + attr_words(more), more.len()),
            value: |x: Seq<Tensor>| x.flatten(),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let (w, form) = (seq![rows] + attr_words(more), Self::form(more));
        reveal(RowWork::fits);
        reveal(single);
        reveal(concat_exact);
        assert forall|k: int| 0 <= k < more.len() implies form.reads[k].len(rows) == w[0]
            * #[trigger] w[k + 1] by {}
        if form.fits(rows, ins) {
            assert forall|k: int| 0 <= k < more.len() implies (#[trigger] ins[k])[0].len() == w[0]
                * w[k + 1] by {
                assert(form.reads[k].len(rows) == w[0] * w[k + 1]);
            }
            lemma_width_of(w, seq![0nat] + attr_words(more), more.len());
            let (f, g) = (
                |p: nat| pieces_at(w, ins, p).flatten(),
                |r: nat| (form.value)(form.at(ins, r)),
            );
            assert forall|r: nat| r < rows implies #[trigger] f(r) == g(r) by {
                assert(pieces_at(w, ins, r) =~= form.at(ins, r));
            }
            lemma_by_row_ext(rows, form.out, f, g);
        } else if concat_exact(w, ins) is Some {
            assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] ins[i])[0].len()
                == form.reads[i].len(rows) by {
                assert(form.reads[i].len(rows) == w[0] * w[i + 1]);
            }
        }
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        let mut reads: Vec<Read> = Vec::new();
        let mut out: u64 = 0;
        let mut k: usize = 0;
        while k < more.len()
            invariant
                k <= more@.len(),
                reads@.len() == k,
                forall|i: int| 0 <= i < k ==> #[trigger] reads@[i] == Read::Rows(more@[i]),
                out == width_upto(seq![0nat] + attr_words(more@), k as nat),
            decreases more@.len() - k,
        {
            out =
            match out.checked_add(more[k]) {
                Some(v) => v,
                None => return Err(PartitionRefusal::TooLarge),
            };
            reads.push(Read::Rows(more[k]));
            k += 1;
        }
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, out))
    }
}

/// The widths of `concat` do not depend on its first word.
proof fn lemma_width_of(a: Seq<nat>, b: Seq<nat>, k: nat)
    requires
        k < a.len() && k < b.len(),
        forall|i: int| 1 <= i <= k ==> #[trigger] a[i] == b[i],
    ensures
        width_upto(a, k) == width_upto(b, k),
    decreases k,
{
    if k > 0 {
        lemma_width_of(a, b, (k - 1) as nat);
        assert(a[k as int] == b[k as int]);
    }
}

/// `coral/gated-sigmoid`: a row is one gate and its row of values.
impl RowOp<Dense> for GatedSigmoid {
    open spec fn takes(more: Seq<u64>) -> bool {
        more.len() == 2
    }

    open spec fn words(rows: nat, more: Seq<u64>) -> Seq<nat> {
        seq![rows] + attr_words(more)
    }

    open spec fn form(more: Seq<u64>) -> RowWork {
        RowWork {
            reads: seq![Read::Rows(1), Read::Rows(more[0])],
            out: more[0] as nat,
            value: |x: Seq<Tensor>| Seq::new(more[0] as nat, |j: int| sigmoid(x[0][0]) * x[1][j]),
        }
    }

    proof fn lemma_by_rows(rows: nat, more: Seq<u64>, ins: Seq<Seq<Tensor>>) {
        let (w, form, each) = (seq![rows] + attr_words(more), Self::form(more), more[0] as nat);
        reveal(RowWork::fits);
        reveal(single);
        assert(w[0] == rows && w[1] == each);
        assert(form.reads[0] == Read::Rows(1) && form.reads[1] == Read::Rows(more[0]));
        let one = 1u64 as nat;
        assert(form.reads[0].len(rows) == rows * one);
        vstd::arithmetic::mul::lemma_mul_is_commutative(rows as int, 1);
        assert(rows * one == rows);
        assert(form.reads[1].len(rows) == rows * each);
        if form.fits(rows, ins) {
            assert(ins[0][0].len() == form.reads[0].len(rows) && ins[1][0].len()
                == form.reads[1].len(rows));
            let (s, t) = (gated_sigmoid_exact(w, ins)->Some_0, form.result(rows, ins));
            let f = |r: nat| (form.value)(form.at(ins, r));
            lemma_by_row_len(rows, each, f);
            assert forall|i: int| 0 <= i < rows * each implies s[i] == t[i] by {
                lemma_index_digits(i as nat, rows, each);
                let (r, c) = ((i / each as int) as nat, (i % each as int) as nat);
                let x = form.at(ins, r);
                lemma_by_row_at(rows, each, f, r, c);
                lemma_row(ins[0][0], rows, 1, r);
                lemma_row(ins[1][0], rows, each, r);
                assert(x[0] == row(ins[0][0], 1, r) && x[1] == row(ins[1][0], each, r));
                assert(x[0][0int] == ins[0][0][r * 1 + 0int]);
                assert(x[1][c as int] == ins[1][0][r * each + c as int]);
                assert(t[i] == sigmoid(x[0][0int]) * x[1][c as int]);
                assert(s[i] == sigmoid(ins[0][0][r as int]) * ins[1][0][i]);
            }
            assert(s =~= t);
        } else if single(ins, 2) && ins[0][0].len() == rows && ins[1][0].len() == rows * each {
            assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] ins[i])[0].len()
                == form.reads[i].len(rows) by {
                assert(i == 0 || i == 1);
            }
        }
    }

    fn rows_of(words: &[u64]) -> (r: Option<(u64, Vec<u64>)>) {
        first_counts(words)
    }

    fn sizes(more: &[u64]) -> (r: Result<(Vec<Read>, u64), PartitionRefusal>) {
        if more.len() != 2 {
            return Err(PartitionRefusal::UnknownSplit);
        }
        let reads = vec![Read::Rows(1), Read::Rows(more[0])];
        assert(reads@ =~= Self::form(more@).reads);
        Ok((reads, more[0]))
    }
}

// ---------------------------------------------------------------- Rows of places
/// The row of the whole that is row `q` of part `k`. Each place has `n` rows per unit of the axis.
/// The row is in the same place, after the rows of the parts before `k`.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn whole_row(x: SplitAxis, n: nat, k: int, q: nat) -> nat {
    let m = x.width(k, n);
    (q / m) * (x.extent as nat * n) + (lo_of(x.parts@, k) * n + q % m)
}

/// The lengths of the cuts for rows of `v` entries, counted in rows.
pub proof fn lemma_axis_rows(x: SplitAxis, places: nat, n: nat, v: nat, k: int)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (c, h, m, a) = (
                x.cuts(places, n * v),
                x.extent as nat * n,
                x.width(k, n),
                lo_of(x.parts@, k) * n,
            );
            &&& c.wf() && c.n() == x.parts@.len() && c.rows == places
            &&& c.width() == h * v && c.part_width(k) == m * v
            &&& c.b[k] * c.w == a * v && c.b[k + 1] * c.w == (a + m) * v
            &&& a + m <= h
        }),
{
    let c = x.cuts(places, n * v);
    lemma_axis_cuts(x, places, n * v);
    lemma_run_at(x.parts@, x.extent as nat, k);
    lemma_head_bounds(c, n, v, k);
}

/// Row `r` of place `p` of a part is a row of place `p` of the whole: the one `r` rows after those
/// of the parts before it.
proof fn lemma_whole_row(x: SplitAxis, places: nat, n: nat, k: int, p: nat, r: nat)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        p < places,
        r < x.width(k, n),
    ensures
        whole_row(x, n, k, p * x.width(k, n) + r) == p * (x.extent as nat * n) + (lo_of(x.parts@, k)
            * n + r),
        whole_row(x, n, k, p * x.width(k, n) + r) < places * (x.extent as nat * n),
{
    let (h, m, a) = (x.extent as nat * n, x.width(k, n), lo_of(x.parts@, k) * n);
    lemma_axis_rows(x, places, n, 1, k);
    lemma_split_digits(p, r, m);
    lemma_digits(p, places, a + r, h);
}

/// Row `h` of place `p` is row `p * heads + h` of the value.
pub proof fn lemma_row_of_place(t: Tensor, places: nat, heads: nat, dim: nat, p: nat, h: nat)
    requires
        t.len() == places * (heads * dim),
        p < places,
        h < heads,
    ensures
        row(t, heads * dim, p).len() == heads * dim,
        row(t, dim, p * heads + h) == row(row(t, heads * dim, p), dim, h),
{
    let v = row(t, heads * dim, p);
    vstd::arithmetic::mul::lemma_mul_is_associative(places as int, heads as int, dim as int);
    vstd::arithmetic::mul::lemma_mul_is_associative(p as int, heads as int, dim as int);
    lemma_digits(p, places, h, heads);
    lemma_row(t, places, heads * dim, p);
    lemma_row(t, places * heads, dim, p * heads + h);
    lemma_row(v, heads, dim, h);
    lemma_nat_distrib(p * heads + h, p * heads, h, dim);
    assert(row(t, dim, p * heads + h) =~= row(v, dim, h));
}

/// A result built row by row can be built place by place, each place from its own rows.
proof fn lemma_rows_by_place(places: nat, heads: nat, dim: nat, f: spec_fn(nat) -> Tensor)
    ensures
        by_row(places * heads, dim, f) == by_row(
            places,
            heads * dim,
            |p: nat| by_row(heads, dim, |h: nat| f(p * heads + h)),
        ),
{
    let g = |p: nat| by_row(heads, dim, |h: nat| f(p * heads + h));
    let (s, t) = (by_row(places * heads, dim, f), by_row(places, heads * dim, g));
    lemma_by_row_len(places * heads, dim, f);
    lemma_by_row_len(places, heads * dim, g);
    vstd::arithmetic::mul::lemma_mul_is_associative(places as int, heads as int, dim as int);
    assert forall|i: int| 0 <= i < s.len() implies s[i] == t[i] by {
        lemma_index_digits(i as nat, places, heads * dim);
        let (p, j) = ((i / (heads * dim) as int) as nat, (i % (heads * dim) as int) as nat);
        lemma_index_digits(j, heads, dim);
        let (h, e) = ((j as int / dim as int) as nat, (j as int % dim as int) as nat);
        lemma_by_row_at(places, heads * dim, g, p, j);
        lemma_by_row_at(heads, dim, |h: nat| f(p * heads + h), h, e);
        lemma_digits(p, places, h, heads);
        lemma_by_row_at(places * heads, dim, f, p * heads + h, e);
        lemma_nat_distrib(p * heads + h, p * heads, h, dim);
        vstd::arithmetic::mul::lemma_mul_is_associative(p as int, heads as int, dim as int);
    }
    assert(s =~= t);
}

/// **Row `q` of a part's input is the whole input's row `whole_row(q)`.**
pub proof fn lemma_cut_reads(x: SplitAxis, places: nat, n: nat, v: nat, t: Tensor, k: int, q: nat)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        t.len() == places * (x.extent as nat * n) * v,
        q < places * x.width(k, n),
    ensures
        row(x.cuts(places, n * v).cut(t, k), v, q) == row(t, v, whole_row(x, n, k, q)),
{
    let (c, h, m, a) = (
        x.cuts(places, n * v),
        x.extent as nat * n,
        x.width(k, n),
        lo_of(x.parts@, k) * n,
    );
    lemma_axis_rows(x, places, n, v, k);
    lemma_index_digits(q, places, m);
    let (p, r) = ((q as int / m as int) as nat, (q as int % m as int) as nat);
    lemma_whole_row(x, places, n, k, p, r);
    vstd::arithmetic::mul::lemma_mul_is_associative(places as int, h as int, v as int);
    lemma_cut_row(c, t, k, p);
    lemma_row_of_place(c.cut(t, k), places, m, v, p, r);
    lemma_row_of_place(t, places, h, v, p, a + r);
    lemma_head_of_run(row(t, h * v, p), h, v, a, m, r);
}

/// **A part's run of a result built row by row is built from the same rows.**
pub proof fn lemma_cut_result(
    x: SplitAxis,
    places: nat,
    n: nat,
    v: nat,
    f: spec_fn(nat) -> Tensor,
    k: int,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
    ensures
        x.cuts(places, n * v).cut(by_row(places * (x.extent as nat * n), v, f), k) == by_row(
            places * x.width(k, n),
            v,
            |q: nat| f(whole_row(x, n, k, q)),
        ),
{
    let (c, h, m, a) = (
        x.cuts(places, n * v),
        x.extent as nat * n,
        x.width(k, n),
        lo_of(x.parts@, k) * n,
    );
    let (y, own) = (by_row(places * h, v, f), |q: nat| f(whole_row(x, n, k, q)));
    lemma_axis_rows(x, places, n, v, k);
    lemma_rows_by_place(places, h, v, f);
    lemma_rows_by_place(places, m, v, own);
    let g = |p: nat| by_row(h, v, |r: nat| f(p * h + r));
    let d = |p: nat| by_row(m, v, |r: nat| own(p * m + r));
    let e = |p: nat| c.piece(y, k, p);
    assert forall|p: nat| p < places implies #[trigger] e(p) == d(p) by {
        let inner = |r: nat| f(p * h + r);
        lemma_by_row_len(h, v, inner);
        lemma_by_row(places, h * v, g, p);
        lemma_heads_run(h, v, inner, a, m);
        let (s, t) = (|r: nat| own(p * m + r), |r: nat| inner(a + r));
        assert forall|r: nat| r < m implies #[trigger] s(r) == t(r) by {
            lemma_whole_row(x, places, n, k, p, r);
        }
        lemma_by_row_ext(m, v, s, t);
    }
    lemma_by_row_ext(places, m * v, e, d);
}

/// What is split, and into which sizes.
pub ghost struct RowSplit {
    /// What the op does.
    pub form: RowWork,
    /// The places.
    pub places: nat,
    /// Rows per unit of the axis at one place.
    pub n: nat,
}

impl RowSplit {
    /// The rows of the whole.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
    pub open spec fn rows(self, x: SplitAxis) -> nat {
        self.places * (x.extent as nat * self.n)
    }

    /// The cuts of rows of `v` entries.
    // verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
    pub open spec fn cuts(self, x: SplitAxis, v: nat) -> Cuts {
        x.cuts(self.places, self.n * v)
    }
}

/// What part `k` reads.
// verus-lint: allow(no-new-open-spec): names a piece of the split statement; the lemmas of this file unfold it
pub open spec fn form_ins(x: SplitAxis, z: RowSplit, cs: Seq<Seq<Tensor>>, k: int) -> Seq<
    Seq<Tensor>,
> {
    Seq::new(
        cs.len(),
        |i: int|
            match z.form.reads[i] {
                Read::Rows(v) => seq![z.cuts(x, v as nat).cut(cs[i][0], k)],
                Read::Whole(_) => cs[i],
            },
    )
}

/// **From its runs of the inputs' rows a part computes its run of the result.**
proof fn lemma_form_part(x: SplitAxis, z: RowSplit, cs: Seq<Seq<Tensor>>, k: int)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        z.form.fits(z.rows(x), cs),
    ensures
        z.form.exact(z.places * x.width(k, z.n), form_ins(x, z, cs, k)) == Some(
            z.cuts(x, z.form.out).cut(z.form.result(z.rows(x), cs), k),
        ),
{
    let RowSplit { form, places, n } = z;
    let (h, m, part) = (x.extent as nat * n, x.width(k, n), form_ins(x, z, cs, k));
    assert(form.fits(places * m, part)) by {
        reveal(RowWork::fits);
        reveal(single);
        assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] part[i]).len() == 1
            && part[i][0].len() == form.reads[i].len(places * m) by {
            assert(cs[i].len() == 1 && cs[i][0].len() == form.reads[i].len(places * h));
            if let Read::Rows(w) = form.reads[i] {
                let (v, c) = (w as nat, x.cuts(places, n * w as nat));
                lemma_axis_rows(x, places, n, v, k);
                lemma_by_row_len(places, c.part_width(k), |r: nat| c.piece(cs[i][0], k, r));
                vstd::arithmetic::mul::lemma_mul_is_associative(places as int, m as int, v as int);
            }
        }
    }
    let f = |r: nat| (form.value)(form.at(cs, r));
    let (own, moved) = (|q: nat| (form.value)(form.at(part, q)), |q: nat| f(whole_row(x, n, k, q)));
    lemma_cut_result(x, places, n, form.out, f, k);
    assert forall|q: nat| q < places * m implies #[trigger] own(q) == moved(q) by {
        assert forall|i: int| 0 <= i < form.reads.len() implies #[trigger] form.at(part, q)[i]
            == form.at(cs, whole_row(x, n, k, q))[i] by {
            reveal(RowWork::fits);
            assert(cs[i][0].len() == form.reads[i].len(places * h) && cs.len() == form.reads.len())
                by {
                reveal(single);
            }
            if let Read::Rows(v) = form.reads[i] {
                lemma_cut_reads(x, places, n, v as nat, cs[i][0], k, q);
            }
        }
        assert(form.at(part, q) =~= form.at(cs, whole_row(x, n, k, q)));
    }
    lemma_by_row_ext(places * m, form.out, own, moved);
}

// ---------------------------------------------------------------- The partition
/// Op `o` is an `A` of `rows` rows, with the other words `more`.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn has_rows<A: RowOp<M>, M>(
    x: SplitAxis,
    o: OpId,
    rows: nat,
    more: Seq<u64>,
) -> bool {
    op_is::<A>(x.ops@, o, A::words(rows, more))
}

/// Op `o` is a `W` that computes what an `A` of `rows` rows does.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn is_whole<W: Whole<A, M>, A: RowOp<M>, M>(
    x: SplitAxis,
    o: OpId,
    rows: nat,
    more: Seq<u64>,
) -> bool {
    op_is::<W>(x.ops@, o, W::whole_words(rows, more))
}

/// The slices of one input match how the op reads it: the parts read their runs of its rows at each
/// of `places` places, or all of it. A unit is `n` rows.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn read_as(
    x: SplitAxis,
    s: Option<OpListData>,
    read: Read,
    places: nat,
    n: nat,
) -> bool {
    match read {
        Read::Rows(v) => s matches Some(l) && slices_are(x, l.ops@, places, n * v as nat),
        Read::Whole(_) => s is None,
    }
}

/// The ops of the split: the whole has `places` places, each with `n` rows per unit of the axis.
/// Each part is an `A` over its run of those rows, and reads the inputs accordingly.
#[verifier::opaque]
pub open spec fn rows_ops<W: Whole<A, M>, A: RowOp<M>, M>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    places: nat,
    n: nat,
) -> bool {
    &&& A::takes(more)
    &&& is_whole::<W, A, M>(x, OpId(u.op as nat), places * (x.extent as nat * n), more)
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> has_rows::<A, M>(
            x,
            OpId(#[trigger] u.ops@[k] as nat),
            places * x.width(k, n),
            more,
        )
    &&& u.in_slices@.len() == A::form(more).reads.len()
    &&& forall|i: int|
        0 <= i < u.in_slices@.len() ==> read_as(
            x,
            #[trigger] u.in_slices@[i],
            A::form(more).reads[i],
            places,
            n,
        )
}

/// What an op that `has_rows` computes.
proof fn lemma_rows_mean<O: At<A, G>, A: RowOp<M>, M, G>(
    x: SplitAxis,
    o: OpId,
    rows: nat,
    more: Seq<u64>,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        has_rows::<A, M>(x, o, rows, more),
        A::takes(more),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(o, ins) == A::form(more).exact(rows, ins),
{
    lemma_row_means::<O, A, G>(x.ops@, o, A::words(rows, more), ins);
    A::lemma_by_rows(rows, more, ins);
}

/// What the whole op computes.
proof fn lemma_whole_means<O: At<W, J>, W: Whole<A, M>, A: RowOp<M>, M, J>(
    x: SplitAxis,
    o: OpId,
    rows: nat,
    more: Seq<u64>,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        is_whole::<W, A, M>(x, o, rows, more),
        A::takes(more),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(o, ins) == A::form(more).exact(rows, ins),
{
    lemma_row_means::<O, W, J>(x.ops@, o, W::whole_words(rows, more), ins);
    W::lemma_whole(rows, more, ins);
}

/// The slices of every input take the cuts of its rows; an input read whole has none.
#[verifier::opaque]
pub open spec fn reads_take(
    p: OperatorSemantics,
    x: SplitAxis,
    u: PartUseData,
    z: RowSplit,
) -> bool {
    &&& u.in_slices@.len() == z.form.reads.len()
    &&& forall|i: int|
        0 <= i < z.form.reads.len() ==> match #[trigger] z.form.reads[i] {
            Read::Rows(v) => u.in_slices@[i] matches Some(l) && takes_cuts(
                p,
                ops_den(l.ops@),
                z.cuts(x, v as nat),
            ),
            Read::Whole(_) => u.in_slices@[i] is None,
        }
}

/// The slices of a checked split do (`reads_take`).
proof fn lemma_reads_take<O: At<Slice, S>, W: Whole<A, M>, A: RowOp<M>, M, S>(
    x: SplitAxis,
    u: PartUseData,
    more: Seq<u64>,
    places: nat,
    n: nat,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rows_ops::<W, A, M>(x, u, more, places, n),
    ensures
        reads_take(
            operator_semantics_of::<O>(x.ops@),
            x,
            u,
            RowSplit { form: A::form(more), places, n },
        ),
{
    reveal(rows_ops);
    reveal(reads_take);
    let form = A::form(more);
    assert forall|i: int| 0 <= i < form.reads.len() implies match #[trigger] form.reads[i] {
        Read::Rows(v) => u.in_slices@[i] matches Some(l) && takes_cuts(
            operator_semantics_of::<O>(x.ops@),
            ops_den(l.ops@),
            x.cuts(places, n * v as nat),
        ),
        Read::Whole(_) => u.in_slices@[i] is None,
    } by {
        assert(read_as(x, u.in_slices@[i], form.reads[i], places, n));
        if let Read::Rows(v) = form.reads[i] {
            lemma_slices_take::<O, S>(x, u.in_slices@[i]->Some_0.ops@, places, n * v as nat);
        }
    }
}

/// What part `k` reads of input `i`. Its slice is defined exactly where the input has the right
/// length.
proof fn lemma_input_reads(
    p: OperatorSemantics,
    x: SplitAxis,
    u: PartUseData,
    z: RowSplit,
    cs: Seq<Seq<Tensor>>,
    k: int,
    i: int,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        reads_take(p, x, u, z),
        0 <= i < cs.len() == z.form.reads.len(),
        cs[i].len() == 1,
    ensures
        u.den().in_slices.len() == cs.len(),
        z.form.reads[i] is Rows ==> u.den().in_slices[i] is Some && (cs[i][0].len()
            == z.form.reads[i].len(z.rows(x)) <==> (p.exact)(
            u.den().in_slices[i]->Some_0[k],
            seq![seq![cs[i][0]]],
        ) is Some),
        z.form.reads[i] is Whole ==> u.den().in_slices[i] is None,
        cs[i][0].len() == z.form.reads[i].len(z.rows(x)) ==> part_inputs(p, u.den(), cs, k)[i]
            == form_ins(x, z, cs, k)[i],
{
    reveal(reads_take);
    let RowSplit { form, places, n } = z;
    let (po, h) = (u.den(), x.extent as nat * n);
    assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
    if let Read::Rows(w) = form.reads[i] {
        let v = w as nat;
        lemma_axis_rows(x, places, n, v, k);
        lemma_part_reads(p, po, cs, k, i, x.cuts(places, n * v));
        vstd::arithmetic::mul::lemma_mul_is_associative(places as int, h as int, v as int);
    }
}

/// What part `k` reads, and that its slices are defined.
proof fn lemma_part_ins(
    p: OperatorSemantics,
    x: SplitAxis,
    u: PartUseData,
    z: RowSplit,
    cs: Seq<Seq<Tensor>>,
    k: int,
)
    requires
        x.wf(),
        0 <= k < x.parts@.len(),
        reads_take(p, x, u, z),
        z.form.fits(z.rows(x), cs),
    ensures
        slices_defined(p, u.den(), cs, k),
        part_inputs(p, u.den(), cs, k) == form_ins(x, z, cs, k),
{
    let po = u.den();
    assert forall|i: int| 0 <= i < cs.len() implies cs.len() == z.form.reads.len() && (
    #[trigger] cs[i]).len() == 1 && cs[i][0].len() == z.form.reads[i].len(z.rows(x)) by {
        reveal(RowWork::fits);
        reveal(single);
    }
    assert(slices_defined(p, po, cs, k)) by {
        reveal(slices_defined);
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            lemma_input_reads(p, x, u, z, cs, k, i);
        }
    }
    let (a, b) = (part_inputs(p, po, cs, k), form_ins(x, z, cs, k));
    assert forall|i: int| 0 <= i < cs.len() implies a[i] == b[i] by {
        assert(cs[i].len() == 1);
        lemma_input_reads(p, x, u, z, cs, k, i);
    }
    assert(a =~= b);
}

/// The split at one input: every part's value is its cut of the whole's.
proof fn lemma_rows_at<
    O: At<W, J> + At<A, G> + At<Slice, S>,
    W: Whole<A, M>,
    A: RowOp<M>,
    M,
    J,
    G,
    S,
>(x: SplitAxis, u: PartUseData, more: Seq<u64>, places: nat, n: nat, cs: Seq<Seq<Tensor>>)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rows_ops::<W, A, M>(x, u, more, places, n),
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        cuts_at(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            x.cuts(places, n * A::form(more).out),
            cs,
        ),
{
    let (p, po, op, form, h) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        A::form(more),
        x.extent as nat * n,
    );
    let z = RowSplit { form, places, n };
    let (c, y) = (x.cuts(places, n * form.out), form.result(places * h, cs));
    lemma_reads_take::<O, W, A, M, S>(x, u, more, places, n);
    reveal(rows_ops);
    lemma_whole_means::<O, W, A, M, J>(x, op, places * h, more, cs);
    assert forall|k: int| 0 <= k < po.parts.len() implies #[trigger] part_defined(p, po, cs, k)
        && part_value(p, po, cs, k) == c.cut(y, k) by {
        assert(po.parts[k] == OpId(u.ops@[k] as nat));
        lemma_part_ins(p, x, u, z, cs, k);
        lemma_form_part(x, z, cs, k);
        lemma_rows_mean::<O, A, M, G>(
            x,
            po.parts[k],
            places * x.width(k, n),
            more,
            part_inputs(p, po, cs, k),
        );
    }
    lemma_axis_rows(x, places, n, form.out, 0);
    lemma_by_row_len(places * h, form.out, |r: nat| (form.value)(form.at(cs, r)));
    vstd::arithmetic::mul::lemma_mul_is_associative(places as int, h as int, form.out as int);
    lemma_cuts_at(p, op, po, c, cs, y);
}

/// Wherever part 0 is defined, the whole op is.
proof fn lemma_rows_whole<
    O: At<W, J> + At<A, G> + At<Slice, S>,
    W: Whole<A, M>,
    A: RowOp<M>,
    M,
    J,
    G,
    S,
>(x: SplitAxis, u: PartUseData, more: Seq<u64>, places: nat, n: nat, cs: Seq<Seq<Tensor>>)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rows_ops::<W, A, M>(x, u, more, places, n),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, 0),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, form, h) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        A::form(more),
        x.extent as nat * n,
    );
    let z = RowSplit { form, places, n };
    let q = part_inputs(p, po, cs, 0);
    lemma_reads_take::<O, W, A, M, S>(x, u, more, places, n);
    reveal(rows_ops);
    assert(po.parts[0] == OpId(u.ops@[0] as nat));
    lemma_rows_mean::<O, A, M, G>(x, po.parts[0], places * x.width(0, n), more, q);
    reveal(RowWork::fits);
    reveal(single);
    assert forall|i: int| 0 <= i < form.reads.len() implies (#[trigger] cs[i]).len() == 1
        && cs[i][0].len() == form.reads[i].len(places * h) by {
        assert(q[i].len() == 1 && q[i][0].len() == form.reads[i].len(places * x.width(0, n)));
        assert(q[i].len() == cs[i].len());
        lemma_input_reads(p, x, u, z, cs, 0, i);
        if form.reads[i] is Rows {
            reveal(slices_defined);
            assert((p.exact)(po.in_slices[i]->Some_0[0], seq![seq![cs[i][0]]]) is Some);
        }
    }
    lemma_whole_means::<O, W, A, M, J>(x, OpId(u.op as nat), places * h, more, cs);
}

/// **The split by rows of an op that works row by row is exact**: core's statement for the
/// partition.
pub proof fn lemma_rows_split<
    O: At<W, J> + At<A, G> + At<Slice, S> + At<Concat, C>,
    W: Whole<A, M>,
    A: RowOp<M>,
    M,
    J,
    G,
    S,
    C,
>(x: SplitAxis, u: PartUseData, more: Seq<u64>, places: nat, n: nat)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        rows_ops::<W, A, M>(x, u, more, places, n),
        outputs_ok(x, u, places, n * A::form(more).out),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, form) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        A::form(more),
    );
    let (w, c) = (n * form.out, x.cuts(places, n * form.out));
    assert(u.ops@.len() == x.parts@.len()) by {
        reveal(rows_ops);
    }
    assert(parts_are_cuts_of(p, op, po, c)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies cuts_at(
            p,
            op,
            po,
            c,
            cs,
        ) by {
            lemma_rows_at::<O, W, A, M, J, G, S>(x, u, more, places, n, cs);
        }
        reveal(parts_are_cuts_of);
    }
    assert(part_implies_whole(p, op, po)) by {
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            part_defined(p, po, cs, 0) implies (p.exact)(op, cs) is Some by {
            lemma_rows_whole::<O, W, A, M, J, G, S>(x, u, more, places, n, cs);
        }
        reveal(part_implies_whole);
    }
    let ins = Seq::new(
        form.reads.len(),
        |i: int|
            match form.reads[i] {
                Read::Rows(v) => x.cuts(places, n * v as nat),
                Read::Whole(_) => c,
            },
    );
    assert(slices_ok(p, po, ins, c, c.b)) by {
        lemma_reads_take::<O, W, A, M, S>(x, u, more, places, n);
        reveal(reads_take);
        reveal(outputs_ok);
        lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, places, w);
        assert forall|i: int|
            #![trigger ins[i]]
            0 <= i < ins.len() && po.in_slices[i] is Some implies ins[i].b == c.b && takes_cuts(
            p,
            po.in_slices[i]->Some_0,
            ins[i],
        ) by {
            assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
            assert(form.reads[i] is Rows);
        }
        reveal(slices_ok);
    }
    lemma_output_closes::<O, S, C>(x, u, places, w, ins);
}

} // verus!
