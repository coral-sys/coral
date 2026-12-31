//! The small ops of a partition in the op table: the slices, the concatenation and the sum. Each
//! check compares an op's id and words with what the split needs. The lemma beside it turns a
//! passed check into the fact that the proofs in `cuts` ask of the op.
#[cfg(verus_keep_ghost)]
use crate::partition::runs::*;
#[cfg(verus_keep_ghost)]
use crate::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::width_upto;
use coral_op_dense::linear::Add;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{lemma_by_row_ext, single};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::ops_den;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::PartUseData;
use coral_graph_ir::data::{IntervalsData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::{ids_distinct, lemma_index_of_entry};
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{At, OpSpec};
use coral_graph_ir::plugin::text::same_text;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One op of the table
/// Op `o` of the table is family `A` with the words `w`.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn op_is<A: Named>(ops: Seq<RegisteredSpec>, o: OpId, w: Seq<nat>) -> bool {
    o.0 < ops.len() && ops[o.0 as int].id@ == A::id() && attr_words(ops[o.0 as int].attributes@)
        == w
}

/// Op `o` is family `A`.
pub fn check_op_family<A: Named>(ops: &[RegisteredSpec], o: u64) -> (r: bool)
    ensures
        r ==> o < ops@.len() && ops@[o as int].id@ == A::id(),
{
    o < ops.len() as u64 && same_text(ops[o as usize].id.as_str(), A::id_exec())
}

/// Op `o` is family `A` with the words `w`.
pub fn check_op_is<A: Named>(ops: &[RegisteredSpec], o: u64, w: &[u64]) -> (r: bool)
    ensures
        r ==> op_is::<A>(ops@, OpId(o as nat), attr_words(w@)),
{
    if !check_op_family::<A>(ops, o) {
        return false;
    }
    let have = ops[o as usize].attributes.as_slice();
    same_words(have, w)
}

/// `have` and `w` are the same words.
pub fn same_words(have: &[u64], w: &[u64]) -> (r: bool)
    ensures
        r ==> have@ == w@,
{
    if have.len() != w.len() {
        return false;
    }
    let mut j: usize = 0;
    while j < w.len()
        invariant
            j <= w@.len(),
            have@.len() == w@.len(),
            forall|i: int| 0 <= i < j ==> have@[i] == w@[i],
        decreases w@.len() - j,
    {
        if have[j] != w[j] {
            return false;
        }
        j += 1;
    }
    assert(have@ =~= w@);
    true
}

/// Word `j` of op `o`, or 0 if there is none. Nothing is proved of it: callers check what they use
/// it for.
pub fn word_of(ops: &[RegisteredSpec], o: u64, j: usize) -> (r: u64) {
    if o < ops.len() as u64 && j < ops[o as usize].attributes.len() {
        ops[o as usize].attributes[j]
    } else {
        0
    }
}

/// `a * b`, or `None` if it does not fit in a `u64`.
pub fn product(a: u64, b: u64) -> (r: Option<u64>)
    ensures
        r matches Some(v) ==> v == a * b,
{
    a.checked_mul(b)
}

/// **An op of the table has the value that its family gives for its words.**
pub proof fn lemma_row_means<O: At<A, I>, A: OpSpec, I>(
    ops: Seq<RegisteredSpec>,
    o: OpId,
    w: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        op_is::<A>(ops, o, w),
    ensures
        (operator_semantics_of::<O>(ops).exact)(o, ins) == A::exact(w, ins),
{
    reveal(operator_semantics_of);
    O::lemma_at();
    lemma_index_of_entry::<O>(O::pos() as int);
}

// ---------------------------------------------------------------- The axis
/// The axis of a split, with the op table that holds the split's ops. `wf` says that the parts are
/// runs of the axis.
pub struct SplitAxis<'a> {
    /// The op table.
    pub ops: &'a [RegisteredSpec],
    /// The parts.
    pub parts: &'a [IntervalsData],
    /// The extent, in units.
    pub extent: u64,
}

impl<'a> SplitAxis<'a> {
    /// The parts are consecutive runs that cover the extent, and there is at least one.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn wf(self) -> bool {
        &&& self.parts@.len() > 0
        &&& runs_to(self.parts@, self.parts@.len() as int)
        &&& hi_of(self.parts@, self.parts@.len() - 1) == self.extent
    }

    /// How the parts cut a value of `rows` rows, each with the extent's units of `w` entries.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn cuts(self, rows: nat, w: nat) -> Cuts {
        Cuts { rows, w, b: bounds_of(self.parts@, self.extent as nat) }
    }

    /// How many entries part `k` has, for units of `w` entries.
    // verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
    pub open spec fn width(self, k: int, w: nat) -> nat {
        ((hi_of(self.parts@, k) - lo_of(self.parts@, k)) * w) as nat
    }

    /// Where part `k`'s entries start and how many it has, for units of `w` entries. `None` if a
    /// product does not fit in a `u64`.
    pub fn run(&self, k: usize, w: u64) -> (r: Option<(u64, u64)>)
        requires
            self.wf(),
            k < self.parts@.len(),
        ensures
            r matches Some((at, n)) ==> at == lo_of(self.parts@, k as int) * w && n == self.width(
                k as int,
                w as nat,
            ),
    {
        proof {
            lemma_run_at(self.parts@, self.extent as nat, k as int);
            lemma_one_interval(self.parts@, k as int);
        }
        let (lo, hi) = self.parts[k].ranges[0];
        match (product(lo, w), product(hi - lo, w)) {
            (Some(at), Some(n)) => Some((at, n)),
            _ => None,
        }
    }
}

/// The cuts of a checked axis are well formed, and have the axis's number of parts, extent and
/// widths.
pub proof fn lemma_axis_cuts(x: SplitAxis, rows: nat, w: nat)
    requires
        x.wf(),
    ensures
        x.cuts(rows, w).wf(),
        x.cuts(rows, w).n() == x.parts@.len(),
        x.cuts(rows, w).extent() == x.extent,
        x.cuts(rows, w).width() == x.extent * w,
        forall|k: int|
            0 <= k < x.parts@.len() ==> #[trigger] x.cuts(rows, w).part_width(k) == x.width(k, w),
{
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_run_at(x.parts@, x.extent as nat, x.parts@.len() - 1);
    assert forall|k: int| 0 <= k < x.parts@.len() implies #[trigger] x.cuts(rows, w).part_width(k)
        == x.width(k, w) by {
        lemma_run_at(x.parts@, x.extent as nat, k);
    }
}

// ---------------------------------------------------------------- Slices
/// The words of the slice that takes part `k` of `rows` rows.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn slice_words(x: SplitAxis, rows: nat, w: nat, k: int) -> Seq<nat> {
    seq![rows, x.extent as nat * w, lo_of(x.parts@, k) * w, x.width(k, w)]
}

/// The listed ops are the slices that take the parts of the axis, in order.
#[verifier::opaque]
pub open spec fn slices_are(x: SplitAxis, list: Seq<u64>, rows: nat, w: nat) -> bool {
    &&& list.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < list.len() ==> op_is::<Slice>(
            x.ops@,
            OpId(#[trigger] list[k] as nat),
            slice_words(x, rows, w, k),
        )
}

/// **The listed ops take the parts of `rows` rows, where a unit has `w` entries.**
pub fn check_slices(x: &SplitAxis, list: &[u64], rows: u64, w: u64) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> slices_are(*x, list@, rows as nat, w as nat),
{
    let n = x.parts.len();
    if list.len() != n {
        return false;
    }
    let width = match product(x.extent, w) {
        Some(v) => v,
        None => return false,
    };
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len(),
            list@.len() == n,
            k <= n,
            width == x.extent * w,
            forall|i: int|
                0 <= i < k ==> op_is::<Slice>(
                    x.ops@,
                    OpId(#[trigger] list@[i] as nat),
                    slice_words(*x, rows as nat, w as nat, i),
                ),
        decreases n - k,
    {
        let (at, m) = match x.run(k, w) {
            Some(v) => v,
            None => return false,
        };
        let words = [rows, width, at, m];
        if !check_op_is::<Slice>(x.ops, list[k], &words) {
            return false;
        }
        assert(attr_words(words@) =~= slice_words(*x, rows as nat, w as nat, k as int));
        k += 1;
    }
    assert(slices_are(*x, list@, rows as nat, w as nat)) by {
        reveal(slices_are);
    }
    true
}

/// `slice` with part `k`'s words gives cut `k`, and has no value for a tensor of another length.
proof fn lemma_slice_cuts(c: Cuts, k: int, t: Tensor)
    requires
        c.wf(),
        0 <= k < c.n(),
    ensures
        Slice::exact(seq![c.rows, c.width(), c.b[k] * c.w, c.part_width(k)], seq![seq![t]])
            == if t.len() == c.rows * c.width() {
            Some(c.cut(t, k))
        } else {
            None
        },
{
    reveal(single);
    lemma_cut_bounds(c, k);
    let (cols, first, count) = (c.width(), c.b[k] * c.w, c.part_width(k));
    let f = |r: nat|
        coral_op_dense::copy::columns_of(row(seq![seq![t]][0][0], cols, r), first, count);
    let g = |r: nat| c.piece(t, k, r);
    assert forall|r: nat| r < c.rows implies #[trigger] f(r) == g(r) by {}
    lemma_by_row_ext(c.rows, count, f, g);
}

/// **Checked slices take the cuts.**
pub proof fn lemma_slices_take<O: At<Slice, S>, S>(x: SplitAxis, list: Seq<u64>, rows: nat, w: nat)
    requires
        x.wf(),
        ids_distinct::<O>(),
        slices_are(x, list, rows, w),
    ensures
        takes_cuts(operator_semantics_of::<O>(x.ops@), ops_den(list), x.cuts(rows, w)),
{
    let (p, c, ops) = (operator_semantics_of::<O>(x.ops@), x.cuts(rows, w), ops_den(list));
    lemma_axis_cuts(x, rows, w);
    reveal(slices_are);
    assert forall|k: int| 0 <= k < ops.len() implies takes_cut(p, #[trigger] ops[k], c, k) by {
        assert(ops[k] == OpId(list[k] as nat));
        let words = slice_words(x, rows, w, k);
        assert(words =~= seq![c.rows, c.width(), c.b[k] * c.w, c.part_width(k)]) by {
            lemma_run_at(x.parts@, x.extent as nat, k);
        }
        assert forall|t: Tensor| #[trigger]
            (p.exact)(ops[k], seq![seq![t]]) == if t.len() == c.rows * c.width() {
                Some(c.cut(t, k))
            } else {
                None
            } by {
            lemma_row_means::<O, Slice, S>(x.ops@, ops[k], words, seq![seq![t]]);
            lemma_slice_cuts(c, k, t);
        }
        reveal(takes_cut);
    }
    reveal(takes_cuts);
}

// ---------------------------------------------------------------- The combines
/// The words of the concatenation that puts the parts back.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn join_words(x: SplitAxis, places: nat, w: nat) -> Seq<nat> {
    Seq::new(
        x.parts@.len() + 1,
        |i: int|
            if i == 0 {
                places
            } else {
                x.width(i - 1, w)
            },
    )
}

/// **Op `o` concatenates the parts of `places` rows, in order.**
pub fn check_join(x: &SplitAxis, o: u64, places: u64, w: u64) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> op_is::<Concat>(x.ops@, OpId(o as nat), join_words(*x, places as nat, w as nat)),
{
    if !check_op_family::<Concat>(x.ops, o) {
        return false;
    }
    let n = x.parts.len();
    let words = &x.ops[o as usize].attributes;
    if words.is_empty() || words.len() - 1 != n || words[0] != places {
        return false;
    }
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len(),
            words@.len() == n + 1,
            words@[0] == places,
            k <= n,
            forall|i: int| 0 <= i < k ==> #[trigger] words@[i + 1] == x.width(i, w as nat),
        decreases n - k,
    {
        match x.run(k, w) {
            Some((_, m)) => if words[k + 1] != m {
                return false;
            },
            None => return false,
        }
        k += 1;
    }
    assert(attr_words(words@) =~= join_words(*x, places as nat, w as nat)) by {
        assert forall|i: int| 1 <= i <= n implies words@[i] == x.width(i - 1, w as nat) by {
            assert(words@[(i - 1) + 1] == x.width(i - 1, w as nat));
        }
    }
    true
}

/// The first `k` parts' widths add up to where part `k` starts.
proof fn lemma_width_upto(x: SplitAxis, places: nat, w: nat, k: nat)
    requires
        x.wf(),
        k <= x.parts@.len(),
    ensures
        width_upto(join_words(x, places, w), k) == x.cuts(places, w).b[k as int] * w,
    decreases k,
{
    let c = x.cuts(places, w);
    lemma_axis_cuts(x, places, w);
    if k == 0 {
        lemma_run_at(x.parts@, x.extent as nat, 0);
        assert(c.b[0] == 0 && 0 * w == 0);
    } else {
        lemma_width_upto(x, places, w, (k - 1) as nat);
        lemma_cut_bounds(c, k - 1);
        assert(c.part_width(k - 1) == x.width(k - 1, w));
        assert(join_words(x, places, w)[k as int] == x.width(k - 1, w));
    }
}

/// **A checked concatenation puts the cuts back.**
pub proof fn lemma_join_puts<O: At<Concat, C>, C>(x: SplitAxis, o: OpId, places: nat, w: nat)
    requires
        x.wf(),
        ids_distinct::<O>(),
        op_is::<Concat>(x.ops@, o, join_words(x, places, w)),
    ensures
        joins(operator_semantics_of::<O>(x.ops@), o, x.cuts(places, w)),
{
    reveal(shaped);
    reveal(coral_op_dense::copy::concat_exact);
    let (p, c, words) = (
        operator_semantics_of::<O>(x.ops@),
        x.cuts(places, w),
        join_words(x, places, w),
    );
    lemma_axis_cuts(x, places, w);
    lemma_width_upto(x, places, w, c.n());
    assert forall|ins: Seq<Seq<Tensor>>| #[trigger] shaped(ins, c) implies (p.exact)(o, ins)
        == Some(c.joined(ins)) by {
        lemma_row_means::<O, Concat, C>(x.ops@, o, words, ins);
        let f = |r: nat| coral_op_dense::copy::pieces_at(words, ins, r).flatten();
        let g = |r: nat| c.pieces(ins, r).flatten();
        assert forall|k: int| 0 <= k < c.n() implies words[k + 1] == #[trigger] c.part_width(
            k,
        ) by {}
        assert forall|k: int| 0 <= k < c.n() implies (#[trigger] ins[k])[0].len() == words[0]
            * words[k + 1] by {
            assert(words[k + 1] == c.part_width(k));
        }
        assert forall|r: nat| r < places implies #[trigger] f(r) == g(r) by {
            assert(coral_op_dense::copy::pieces_at(words, ins, r) =~= c.pieces(ins, r));
        }
        lemma_by_row_ext(places, c.width(), f, g);
    }
    reveal(joins);
}

/// **Op `o` adds the parts' values, of `len` entries each.** It accepts any format word: the laws
/// that use it compare the format themselves.
pub fn check_sum(x: &SplitAxis, o: u64, len: u64) -> (r: bool)
    ensures
        r ==> is_sum(*x, OpId(o as nat), len as nat),
{
    proof {
        reveal(is_sum);
    }
    let f = word_of(x.ops, o, 2);
    let words = [len, x.parts.len() as u64, f];
    let r = check_op_is::<Add>(x.ops, o, &words);
    assert(attr_words(words@) =~= sum_words(*x, len as nat, f as nat));
    r
}

/// The words of the sum of the parts' values, of `len` entries each, in the format `f`.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn sum_words(x: SplitAxis, len: nat, f: nat) -> Seq<nat> {
    seq![len, x.parts@.len(), f]
}

/// Op `o` is the sum of the parts' values, in some format.
#[verifier::opaque]
pub open spec fn is_sum(x: SplitAxis, o: OpId, len: nat) -> bool {
    exists|f: nat| op_is::<Add>(x.ops@, o, #[trigger] sum_words(x, len, f))
}

/// **A checked sum adds the parts' values.**
pub proof fn lemma_sum_adds<O: At<Add, A>, A>(x: SplitAxis, o: OpId, len: nat)
    requires
        ids_distinct::<O>(),
        is_sum(x, o, len),
    ensures
        adds(operator_semantics_of::<O>(x.ops@), o, x.parts@.len(), len),
{
    reveal(alike);
    reveal(is_sum_of);
    reveal(is_sum);
    let f = choose|f: nat| op_is::<Add>(x.ops@, o, #[trigger] sum_words(x, len, f));
    reveal(coral_op_dense::linear::add_exact);
    reveal(single);
    let p = operator_semantics_of::<O>(x.ops@);
    let n = x.parts@.len();
    assert forall|ins: Seq<Seq<Tensor>>| #[trigger] alike(ins, n, len) implies ((p.exact)(
        o,
        ins,
    ) matches Some(t) && is_sum_of(t, ins, len)) by {
        lemma_row_means::<O, Add, A>(x.ops@, o, sum_words(x, len, f), ins);
    }
    reveal(adds);
}

// ---------------------------------------------------------------- An output split
/// What every output split that is cut in runs has beside its parts: its axis, the concatenation,
/// and the slices of its result.
#[verifier::opaque]
pub open spec fn outputs_ok(x: SplitAxis, u: PartUseData, places: nat, w: nat) -> bool {
    &&& u.axis is Output
    &&& op_is::<Concat>(x.ops@, OpId(u.combine as nat), join_words(x, places, w))
    &&& u.out_slices matches Some(l) && slices_are(x, l.ops@, places, w)
}

/// **An output split is exact**, given three facts about its op: every part's value is its cut of
/// the whole value, the op has a value wherever part 0 has one, and the inputs that are read sliced
/// are cut by `ins`.
pub proof fn lemma_output_closes<O: At<Slice, S> + At<Concat, C>, S, C>(
    x: SplitAxis,
    u: PartUseData,
    places: nat,
    w: nat,
    ins: Seq<Cuts>,
)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        outputs_ok(x, u, places, w),
        u.ops@.len() == x.parts@.len(),
        parts_are_cuts_of(
            operator_semantics_of::<O>(x.ops@),
            OpId(u.op as nat),
            u.den(),
            x.cuts(places, w),
        ),
        part_implies_whole(operator_semantics_of::<O>(x.ops@), OpId(u.op as nat), u.den()),
        slices_ok(
            operator_semantics_of::<O>(x.ops@),
            u.den(),
            ins,
            x.cuts(places, w),
            x.cuts(places, w).b,
        ),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, c) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(places, w),
    );
    lemma_axis_cuts(x, places, w);
    reveal(outputs_ok);
    lemma_join_puts::<O, C>(x, po.combine, places, w);
    lemma_slices_take::<O, S>(x, u.out_slices->Some_0.ops@, places, w);
    lemma_output_exact(p, op, po, c);
    lemma_row_defined(p, op, po);
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_row_zero(p, po, u.axis.den(), ins, c, coral_graph_ir::data::parts_den(u.parts@));
}

} // verus!
