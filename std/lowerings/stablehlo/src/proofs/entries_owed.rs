//! **A node that is the attention over the window and over entries owes nothing more**
//! (`lemma_entries_owed`), for both operators that attend so: all closed entries, or those that the
//! truths of a choice have taken. It is [`super::window_owed`] with three lists more, a row's
//! entries in their three parts, and with what the value is told to be of them
//! ([`super::entries_told`]).
//!
//! **All of it is asked of every row of the request**: the rows of a group are multiplied with the
//! same entries. The unit's promise gives it, since it says nothing of a row that is tied to one
//! without numbers.
#[cfg(verus_keep_ghost)]
use crate::checked::kept_lines::{lines_as, KeptAs};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::world, num::*, ops::*, requests::*, unit::*, RunStart};
use crate::proofs::{
    entries_told::BlocksAsked,
    window_owed::{ThreeLists, WindowNode},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attention::*, block_lines::*, block_node::*, block_rounds::at2, block_told::*, compose::*,
    entries_told::*, kept_bytes::kept_number, operators::*, rows::*, window_owed::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{Meaning, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::{
    attend::{kept_row, AttendBlocks},
    taken::{bit_of, is_taken_by, AttendTakenBlocks},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::power2::pow2;
use vstd::prelude::*;

verus! {

/// **What is known of such a node**: the window's part, and what is beside it.
pub ghost struct EntriesNode {
    /// The window's part. Its words are the node's without those of entries.
    pub near: WindowNode,
    /// What is asked of the step's rows.
    pub a: BlocksAsked,
    /// The operator's words.
    pub words: Seq<nat>,
    /// The pool of the entries' codes and scales, and that of their turned numbers.
    pub arrays: (HloMeaning, HloMeaning),
    /// What a row reads of its closed entries: codes, scales and turned numbers.
    pub lists: ThreeLists,
}

/// The words of entries: a block, and as many numbers of truths as a row has, none where a row
/// reads all.
pub(crate) open spec fn words_of_entries(a: BlocksAsked, w: Seq<nat>) -> bool {
    &&& w.len() == 8 && 1 <= w[5] && w[6] <= u64::MAX
    &&& match a.taken {
        None => w[6] == 0,
        Some(x) => 1 <= w[6] && x.many == w[6],
    }
}

impl EntriesNode {
    /// The node's operands: those of the window, the entries, and the truths where there are any.
    pub(crate) open spec fn operands(self) -> Seq<OperandMeaning> {
        let (x, y, z) = self.lists;
        let all = self.near.operands() + seq![
            OperandMeaning::List(x.0, x.1),
            OperandMeaning::List(y.0, y.1),
            OperandMeaning::List(z.0, z.1),
        ];
        match self.a.taken {
            None => all,
            Some(t) => all.push(OperandMeaning::Rows(t.words)),
        }
    }

    /// The two parts are of one attention, the entries are these arrays' lines, and the truths are
    /// whole numbers, so many a row.
    #[verifier::opaque]
    pub(crate) open spec fn fits(self) -> bool {
        &&& self.near.fits() && self.a.near == self.near.a && words_of_entries(self.a, self.words)
        &&& self.near.words == near_words(self.words)
        &&& self.a.entries == lines_of_codes(self.arrays, self.near.sizes)
        &&& self.a.taken matches Some(x) ==> typed_as(
            x.words,
            Ty { element: Element::U32, shape: seq![self.near.rows, x.many as u64] },
        )
    }

    /// A run of numbers of each closed entry of row `t` of request `q`.
    pub(crate) open spec fn run(
        self,
        (w, t, q): (RunStart, int, int),
        (array, wide): (HloMeaning, int),
        run: (int, int),
        kept: (Element, KeptAs),
    ) -> Seq<TensorNumbers> {
        let far = (self.a.far)(w, self.near.chip);
        let line = |k: int| of_line(array, wide, (w, self.near.chip), far.line(q, k));
        lines_as(
            w,
            Seq::new(far.has(t) as nat, |k: int| numbers_at(wide as nat, |e: int| line(k)(e))),
            run,
            kept,
        )
    }

    /// **The lists are a row's closed entries**, in three parts.
    #[verifier::opaque]
    pub(crate) open spec fn lists_read(self) -> bool {
        // The chip by itself: a name that comes out of a pair makes a trigger that never fires.
        let c = self.near.chip;
        let (width, codes, group) = self.near.sizes;
        let ends = width - codes;
        forall|w: RunStart, t: int, q: int, live: int|
            #![trigger self.a.tables_hold((w, c), live), (self.a.near.calls)(w, c).is_row_of(t, q)]
            self.a.tables_hold((w, c), live) && 0 <= t < live && (self.a.near.calls)(
                w,
                c,
            ).is_row_of(t, q) ==> {
                &&& (self.lists.0.1)(w, c, t) == self.run(
                    (w, t, q),
                    (self.arrays.0, width as int),
                    (0, codes as int),
                    (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)),
                )
                &&& (self.lists.1.1)(w, c, t) == self.run(
                    (w, t, q),
                    (self.arrays.0, width as int),
                    (codes as int, codes as int / group as int),
                    (Element::U8, KeptAs::Power),
                )
                &&& (self.lists.2.1)(w, c, t) == self.run(
                    (w, t, q),
                    (self.arrays.1, ends),
                    (0, ends),
                    (Element::U16, KeptAs::Bits(Element::Bf16)),
                )
            }
    }

    /// The lists of row `t` in run `w` are numbers, and what it has taken is right.
    pub(crate) open spec fn known(self, w: RunStart, t: int) -> bool {
        let ((x, y, z), c) = (self.lists, self.near.chip);
        &&& is_list(x.0, (x.1)(w, c, t)) && float_format(x.0)
        &&& is_list(y.0, (y.1)(w, c, t)) && float_format(y.0)
        &&& is_list(z.0, (z.1)(w, c, t)) && float_format(z.0)
        &&& self.a.taken matches Some(v) ==> v.right((w, c), t, (self.a.far)(w, c).has(t))
    }
}

/// The step's tables of entries are right in each launch.
#[verifier::opaque]
pub(crate) open spec fn entry_tables_right(u: Lowered, g: EntriesNode) -> bool {
    forall|r: ProgramLaunch| #[trigger]
        u.happened(r) ==> g.a.tables_hold((u.start(r), g.near.chip), item_count(r.m0, r.args, u.k))
}

/// **A row whose whole request is known up to node `b` has entries of numbers.**
#[verifier::opaque]
pub(crate) open spec fn entries_lists_known(u: Lowered, b: int, g: EntriesNode) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) && u.request_known(r, i, b) ==> g.known(
            u.start(r),
            i,
        )
}

// ---------------------------------------------------------------- One row's entries
/// **The lists of numbers are the entries that are told of**, and every number of them is one.
proof fn lemma_entries_listed(
    g: EntriesNode,
    (w, live): (RunStart, int),
    (t, q): (int, int),
    ins: Seq<Seq<Tensor>>,
)
    requires
        g.fits() && g.lists_read() && g.known(w, t) && 0 <= t < live,
        g.a.tables_hold((w, g.near.chip), live),
        (g.a.near.calls)(w, g.near.chip).is_row_of(t, q),
        ins.len() == 5 && ins[2] == list_of((g.lists.0.1)(w, g.near.chip, t)),
        ins[3] == list_of((g.lists.1.1)(w, g.near.chip, t)) && ins[4] == list_of(
            (g.lists.2.1)(w, g.near.chip, t),
        ),
    ensures
        ins[2].len() == (g.a.far)(w, g.near.chip).has(t),
        forall|k: int|
            0 <= k < ins[2].len() ==> #[trigger] kept_row(near_words(g.words), ins, 2, k)
                == g.a.entry((w, g.near.chip), q, k),
        forall|k: int, e: int|
            0 <= k < ins[2].len() && 0 <= e < g.a.near.width ==> #[trigger] g.a.number(
                (w, g.near.chip),
                q,
                k,
                e,
            ) is Real,
{
    let (c, sizes, at) = (g.near.chip, g.near.sizes, (w, g.near.chip));
    let (width, codes, group) = sizes;
    let (ends, scales) = (width - codes, codes as int / group as int);
    let (far, words) = ((g.a.far)(w, c), near_words(g.words));
    let n = far.has(t);
    let (x, y, z) = ((g.lists.0.1)(w, c, t), (g.lists.1.1)(w, c, t), (g.lists.2.1)(w, c, t));
    assert(0 <= n) by {
        reveal(EntryCall::right);
    }
    assert(g.a.entries == lines_of_codes(g.arrays, sizes) && words == g.near.words && g.a.near
        == g.near.a && g.near.fits()) by {
        reveal(EntriesNode::fits);
    }
    assert(words_of_window(g.near.a, words) && g.near.a.width == width && words[2] == width - codes
        && words[3] == group && bytes_laid(sizes).right()) by {
        reveal(WindowNode::fits);
    }
    let (bits, half) = (KeptAs::Bits(Element::F8E4M3Fn), KeptAs::Bits(Element::Bf16));
    assert(x == g.run((w, t, q), (g.arrays.0, width as int), (0, codes as int), (Element::U8, bits))
        && y == g.run(
        (w, t, q),
        (g.arrays.0, width as int),
        (codes as int, scales),
        (Element::U8, KeptAs::Power),
    ) && z == g.run((w, t, q), (g.arrays.1, ends), (0, ends), (Element::U16, half))) by {
        reveal(EntriesNode::lists_read);
        let calls = (g.a.near.calls)(w, c);
        assert(g.a.tables_hold((w, c), live) && 0 <= t < live && calls.is_row_of(t, q));
    }
    assert(x.len() == n && y.len() == n && z.len() == n && ins[2].len() == n) by {
        reveal(list_of);
    }
    assert(scales + codes <= width && 0 <= scales) by {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(codes as int, group as int);
    }
    assert forall|k: int| 0 <= k < n implies {
        &&& #[trigger] kept_row(words, ins, 2, k) == g.a.entry(at, q, k)
        &&& forall|e: int| 0 <= e < width ==> #[trigger] g.a.number(at, q, k, e) is Real
    } by {
        let line = far.line(q, k);
        let of = (of_line(g.arrays.0, width as int, at, line), of_line(g.arrays.1, ends, at, line));
        assert(line_listed(w, of, sizes, (x[k], y[k], z[k])));
        lemma_member_known((g.lists.0.0, x), k);
        lemma_member_known((g.lists.1.0, y), k);
        lemma_member_known((g.lists.2.0, z), k);
        lemma_line_in_parts(w, of, sizes, (x, y, z), (ins, k));
        lemma_line_is_row(w, of, sizes, (words, ins, k));
        assert forall|e: int| 0 <= e < width implies #[trigger] g.a.number(at, q, k, e)
            == HloNum::Real(kept_row(words, ins, 2, k)[e]) by {
            assert(kept_number(w, of, bytes_laid(sizes), e) == g.a.number(at, q, k, e));
        }
        assert(kept_row(words, ins, 2, k) =~= g.a.entry(at, q, k));
    }
    assert forall|k: int, e: int|
        0 <= k < ins[2].len() && 0 <= e < g.a.near.width implies #[trigger] g.a.number(
        at,
        q,
        k,
        e,
    ) is Real by {
        assert(kept_row(words, ins, 2, k) == g.a.entry(at, q, k));
    }
}

/// **Every row of the item's request in the step has entries of numbers alone, and what each has
/// taken is right.**
proof fn lemma_request_entries(
    u: Lowered,
    b: int,
    g: EntriesNode,
    (r, i, q): (ProgramLaunch, int, int),
)
    requires
        g.fits() && g.lists_read() && launches_right(u, g.near) && entry_tables_right(u, g)
            && entries_lists_known(u, b, g),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b),
        (g.a.near.calls)(u.start(r), g.near.chip).is_row_of(i, q),
    ensures
        g.a.entries_known((u.start(r), g.near.chip), q),
        g.a.choice_known((u.start(r), g.near.chip), q),
{
    let (w, at, n) = (u.start(r), (u.start(r), g.near.chip), item_count(r.m0, r.args, u.k));
    let call = (g.a.near.calls)(w, g.near.chip);
    assert(g.a.near == g.near.a) by {
        reveal(EntriesNode::fits);
    }
    assert(call.tables_right(n) && forall|k: int| #[trigger]
        call.is_row_of(k, q) ==> rows_with(u.k, u.unit(r), i, k)) by {
        reveal(launches_right);
        assert(call.is_row_of(i, q));
    }
    assert(g.a.tables_hold(at, n)) by {
        reveal(entry_tables_right);
    }
    assert forall|t: int| #[trigger] call.is_row_of(t, q) implies g.known(w, t) && 0 <= t < n by {
        assert(rows_with(u.k, u.unit(r), i, t));
        lemma_tied_row(u, b, r, (i, t));
        reveal(entries_lists_known);
        assert(u.item(r, t));
    }
    assert forall|t: int, k: int, e: int|
        #![trigger call.is_row_of(t, q), g.a.number(at, q, k, e)]
        call.is_row_of(t, q) && 0 <= k < (g.a.far)(w, g.near.chip).has(t) && 0 <= e
            < g.a.near.width implies g.a.number(at, q, k, e) is Real by {
        assert(g.known(w, t) && 0 <= t < n);
        let none = Seq::<Tensor>::empty();
        let ins = seq![
            none,
            none,
            list_of((g.lists.0.1)(w, g.near.chip, t)),
            list_of((g.lists.1.1)(w, g.near.chip, t)),
            list_of((g.lists.2.1)(w, g.near.chip, t)),
        ];
        lemma_entries_listed(g, (w, n), (t, q), ins);
    }
    reveal(BlocksAsked::entries_known);
    assert(g.a.choice_known(at, q)) by {
        reveal(BlocksAsked::choice_known);
    }
}

// ---------------------------------------------------------------- One item
/// What an item is given makes what is told of its row, and the unit's promise makes all premises
/// of the value.
proof fn lemma_item_ready(u: Lowered, b: int, g: EntriesNode, (r, i): (ProgramLaunch, int)) -> (q:
    int)
    requires
        g.fits() && g.lists_read() && launches_right(u, g.near) && entry_tables_right(u, g),
        g.near.lists_read() && lists_known(u, b, g.near) && entries_lists_known(u, b, g),
        g.near.counts_requests(),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b) && 0 <= i < g.near.rows,
        all_known(g.operands(), u.start(r), g.near.chip, i),
    ensures
        ({
            let (at, n) = ((u.start(r), g.near.chip), item_count(r.m0, r.args, u.k));
            let ins = tensors_of(g.operands(), u.start(r), g.near.chip, i);
            &&& (g.a.near.calls)(at.0, at.1).is_row_of(i, q)
            &&& all_lists_make(g.a, (g.words, ins), at, (i, q))
            &&& at.0.exact && g.a.tables_hold(at, n) && g.a.near.row_known(at, i)
            &&& g.a.near.request_known(at, q) && g.a.entries_known(at, q) && g.a.choice_known(at, q)
            &&& g.known(at.0, i)
        }),
{
    reveal(tensors_at);
    let (w, at, n) = (u.start(r), (u.start(r), g.near.chip), item_count(r.m0, r.args, u.k));
    let (c, near, xs) = (g.near.chip, g.near, g.operands());
    let call = (near.a.calls)(w, c);
    let ins = tensors_of(xs, w, c, i);
    assert(w.exact) by {
        reveal(world);
    }
    assert(near.fits() && g.a.near == near.a && words_of_entries(g.a, g.words) && near.words
        == near_words(g.words)) by {
        reveal(EntriesNode::fits);
    }
    assert(call.tables_right(n)) by {
        reveal(launches_right);
    }
    assert(g.a.tables_hold(at, n)) by {
        reveal(entry_tables_right);
    }
    assert(call.start(call.z.requests) == n && 0 <= call.z.requests) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::rows_by_request);
    }
    assert(0 <= i < n);
    let q = lemma_of_some_request(call, n, i, call.z.requests);
    assert(8 <= xs.len() && forall|a: int| 0 <= a < 5 ==> xs[a] == near.operands()[a]);
    assert forall|a: int| 0 <= a < 8 implies (#[trigger] tensors_at(xs[a], w, c, i)) is Some by {
        reveal(all_known);
    }
    let first = ins.take(5);
    assert(first =~= tensors_of(near.operands(), w, c, i));
    assert(tensors_at(xs[0], w, c, i) is Some && tensors_at(xs[1], w, c, i) is Some);
    lemma_row_given(near.query, w, c, i);
    lemma_flat_given(near.a.sink, w, c, i);
    lemma_asked_by_heads(near, w, i, first);
    lemma_request_numbers(u, b, near, (r, i, q));
    lemma_request_entries(u, b, g, (r, i, q));
    assert(near.known(w, i) && g.known(w, i)) by {
        reveal(lists_known);
        reveal(entries_lists_known);
    }
    assert(tensors_at(xs[2], w, c, i) is Some && tensors_at(xs[3], w, c, i) is Some && tensors_at(
        xs[4],
        w,
        c,
        i,
    ) is Some);
    lemma_lines_listed(near, (w, n), (i, q), first);
    lemma_own_position(call, n, (i, q));
    assert(words_of_window(near.a, near.words) && near.a.width == near.sizes.0 && near.words[2]
        == near.sizes.0 - near.sizes.1 && near.words[3] == near.sizes.2 && bytes_laid(
        near.sizes,
    ).right() && near.a.kept == lines_of_codes(near.arrays, near.sizes)) by {
        reveal(WindowNode::fits);
    }
    lemma_kept_rows(near.a, near.arrays, near.sizes, (near.words, first), (at, i, q));
    assert(lists_make(near.a, (near.words, first), at, (i, q))) by {
        reveal(lists_make);
    }
    let far = entries_as_rows(ins);
    assert(tensors_at(xs[5], w, c, i) is Some && tensors_at(xs[6], w, c, i) is Some && tensors_at(
        xs[7],
        w,
        c,
        i,
    ) is Some);
    lemma_entries_listed(g, (w, n), (i, q), far);
    assert(all_lists_make(g.a, (g.words, ins), at, (i, q))) by {
        reveal(all_lists_make);
    }
    q
}

/// The operator's bit `i` of a real is that of the whole number below it.
proof fn lemma_bit_of(x: real, i: int, n: int)
    requires
        x.floor() == n,
    ensures
        bit_of(x, i) == (n / pow2(i as nat) as int % 2 == 1),
{
    let m = pow2(i as nat) as int;
    assert(x.floor() / m == n / m);
}

/// A bit of a whole number is the same, whether it is read as a real or as an integer.
proof fn lemma_bit_same(t: Tensor, k: int, n: int)
    requires
        0 <= k / 32 < t.len() && t[k / 32] == n as real,
    ensures
        is_taken_by(t, k) == (n / pow2((k % 32) as nat) as int % 2 == 1),
{
    let x = t[k / 32];
    assert((n as real).floor() == n);
    assert(x.floor() == n);
    lemma_bit_of(x, k % 32, n);
    assert(is_taken_by(t, k) == bit_of(x, k % 32));
}

/// The truths of an item, as the operator takes them, say which entries the row reads.
proof fn lemma_truths_given(g: EntriesNode, (w, i): (RunStart, int), truths: Tensor)
    requires
        g.fits() && g.known(w, i) && 0 <= i < g.near.rows,
        g.a.taken matches Some(x) && truths == row_of((x.words)(w), g.near.chip, i),
    ensures
        forall|k: int|
            0 <= k < (g.a.far)(w, g.near.chip).has(i) ==> #[trigger] g.a.reads(
                (w, g.near.chip),
                i,
                k,
            ) == is_taken_by(truths, k),
{
    let (c, x) = (g.near.chip, g.a.taken->0);
    let v = (x.words)(w);
    assert(v.ty.shape == seq![g.near.rows, x.many as u64] && x.many <= u64::MAX) by {
        reveal(EntriesNode::fits);
        reveal(typed_as);
    }
    assert forall|k: int| 0 <= k < (g.a.far)(w, c).has(i) implies #[trigger] g.a.reads((w, c), i, k)
        == is_taken_by(truths, k) by {
        reveal(Truths::right);
        reveal(row_of);
        let p = k / 32;
        assert(0 <= p < x.many);
        assert(at2(v, c, i, p) is Int && at2(v, c, i, p) == cell(v, c, i, p));
        let n = at2(v, c, i, p)->Int_0;
        assert(truths.len() == x.many && truths[p] == real_of(cell(v, c, i, p)));
        assert(truths[p] == n as real);
        lemma_bit_same(truths, k, n);
        assert(g.a.reads((w, c), i, k) == x.takes((w, c), i, k));
    }
}

/// **The item's row is the operator's exact value**: each of its numbers is the one that is told,
/// and that is the operator's.
proof fn lemma_row_told<M: Meaning>(
    g: EntriesNode,
    (out, at, i, q): (HloMeaning, ChipAt, int, int),
    (live, ins): (int, Seq<Seq<Tensor>>),
)
    requires
        g.fits() && attends_entries(g.a, out) && typed_as(
            out,
            Ty { element: g.a.near.query_type(), shape: seq![g.near.rows, g.near.whole() as u64] },
        ),
        at.0.exact && g.a.tables_hold(at, live) && (g.a.near.calls)(at.0, at.1).is_row_of(i, q),
        g.a.near.row_known(at, i) && g.a.near.request_known(at, q) && g.a.entries_known(at, q)
            && g.a.choice_known(at, q),
        M::gives(g.words) == g.words[0] * g.words[1] && ShapedOp::<M>::exact(g.words, ins) is Some,
        forall|k: int|
            0 <= k < g.near.whole() ==> #[trigger] M::at(g.words, ins, k) == g.a.answer(
                at,
                (i, q, k / g.a.near.width),
                k % g.a.near.width,
            ),
    ensures
        is_row(out(at.0), at.1, i),
        row_of(out(at.0), at.1, i) == ShapedOp::<M>::exact(g.words, ins)->0,
{
    let (v, n) = (out(at.0), g.near.whole());
    let a = g.a.near;
    assert(g.near.fits() && a == g.near.a && g.near.words == near_words(g.words)) by {
        reveal(EntriesNode::fits);
    }
    assert(words_of_window(a, g.near.words) && float_format(a.query_type()) && n <= u64::MAX) by {
        reveal(WindowNode::fits);
    }
    assert(v.ty.shape == seq![g.near.rows, n as u64] && v.ty.element == a.query_type()) by {
        reveal(typed_as);
    }
    let made = ShapedOp::<M>::exact(g.words, ins)->0;
    assert(made.len() == n) by {
        vstd::arithmetic::mul::lemma_mul_nonnegative(a.heads, a.width);
    }
    assert forall|k: int| 0 <= k < n implies #[trigger] cell(v, at.1, i, k) == HloNum::Real(
        made[k],
    ) by {
        assert(at2(v, at.1, i, k) == HloNum::Real(g.a.answer(at, (i, q, k / a.width), k % a.width)))
            by {
            reveal(attends_entries);
        }
        assert(made[k] == M::at(g.words, ins, k));
    }
    assert(is_row(v, at.1, i)) by {
        reveal(is_row);
    }
    assert(row_of(v, at.1, i) =~= made) by {
        reveal(row_of);
    }
}

// ---------------------------------------------------------------- The node
/// What both operators' nodes have to have.
pub(crate) open spec fn entries_asked(u: Lowered, b: int, g: EntriesNode) -> bool {
    let xs = g.operands();
    &&& 0 <= b < u.k.body.len() && u.nodes[b].chip == g.near.chip
    &&& u.node_shaped(b, g.near.rows as int) && u.k.body[b].args.len() == xs.len()
    &&& forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a])
    &&& g.fits() && g.lists_read() && g.near.lists_read()
    &&& launches_right(u, g.near) && entry_tables_right(u, g)
    &&& lists_known(u, b, g.near) && entries_lists_known(u, b, g)
    &&& attends_entries(g.a, u.nodes[b].m) && typed_as(
        u.nodes[b].m,
        Ty { element: g.a.near.query_type(), shape: seq![g.near.rows, g.near.whole() as u64] },
    )
    &&& g.near.counts_requests()
}

/// **So a node over all closed entries owes nothing more.**
pub(crate) proof fn lemma_entries_owed(u: Lowered, b: int, g: EntriesNode)
    requires
        entries_asked(u, b, g) && g.a.taken is None,
        is_operator::<ShapedOp<AttendBlocks>>(u.sem, u.k.body[b].op, g.words),
    ensures
        u.node_owed(b),
{
    let (xs, c, out) = (g.operands(), g.near.chip, u.nodes[b].m);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.request_known(r, i, b) && 0 <= i < g.near.rows
            && all_known(xs, u.start(r), c, i) && ShapedOp::<AttendBlocks>::exact(
            g.words,
            tensors_of(xs, u.start(r), c, i),
        ) is Some implies is_row(out(u.start(r)), c, i) && row_of(out(u.start(r)), c, i)
        == ShapedOp::<AttendBlocks>::exact(g.words, tensors_of(xs, u.start(r), c, i))->0 by {
        let (at, n) = ((u.start(r), c), item_count(r.m0, r.args, u.k));
        let ins = tensors_of(xs, u.start(r), c, i);
        let q = lemma_item_ready(u, b, g, (r, i));
        lemma_sizes_of(g);
        assert forall|k: int| 0 <= k < g.near.whole() implies #[trigger] AttendBlocks::at(
            g.words,
            ins,
            k,
        ) == g.a.answer(at, (i, q, k / g.a.near.width), k % g.a.near.width) by {
            lemma_all_answer(g.a, (g.words, ins), at, (i, q), k);
        }
        lemma_row_told::<AttendBlocks>(g, (out, at, i, q), (n, ins));
    }
    lemma_owed_by_rows::<AttendBlocks>(u, b, (c, g.near.rows), (g.words, xs));
}

/// **So a node over the entries that a choice has taken owes nothing more.**
pub(crate) proof fn lemma_taken_owed(u: Lowered, b: int, g: EntriesNode)
    requires
        entries_asked(u, b, g) && g.a.taken is Some,
        is_operator::<ShapedOp<AttendTakenBlocks>>(u.sem, u.k.body[b].op, g.words),
    ensures
        u.node_owed(b),
{
    reveal(tensors_at);
    let (xs, c, out) = (g.operands(), g.near.chip, u.nodes[b].m);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.request_known(r, i, b) && 0 <= i < g.near.rows
            && all_known(xs, u.start(r), c, i) && ShapedOp::<AttendTakenBlocks>::exact(
            g.words,
            tensors_of(xs, u.start(r), c, i),
        ) is Some implies is_row(out(u.start(r)), c, i) && row_of(out(u.start(r)), c, i)
        == ShapedOp::<AttendTakenBlocks>::exact(g.words, tensors_of(xs, u.start(r), c, i))->0 by {
        let (w, n) = (u.start(r), item_count(r.m0, r.args, u.k));
        let (at, ins) = ((w, c), tensors_of(xs, w, c, i));
        let q = lemma_item_ready(u, b, g, (r, i));
        lemma_sizes_of(g);
        assert(tensors_at(xs[8], w, c, i) is Some) by {
            reveal(all_known);
        }
        lemma_row_given(g.a.taken->0.words, w, c, i);
        assert(ins[8] == seq![row_of((g.a.taken->0.words)(w), c, i)]);
        lemma_truths_given(g, (w, i), ins[8][0]);
        assert(ins[5].len() == (g.a.far)(w, c).has(i)) by {
            reveal(all_lists_make);
        }
        assert forall|k: int| 0 <= k < g.near.whole() implies #[trigger] AttendTakenBlocks::at(
            g.words,
            ins,
            k,
        ) == g.a.answer(at, (i, q, k / g.a.near.width), k % g.a.near.width) by {
            lemma_taken_answer(g.a, (g.words, ins), at, (i, q), k);
        }
        lemma_row_told::<AttendTakenBlocks>(g, (out, at, i, q), (n, ins));
    }
    lemma_owed_by_rows::<AttendTakenBlocks>(u, b, (c, g.near.rows), (g.words, xs));
}

/// The words' sizes are those of the rows that are asked of.
proof fn lemma_sizes_of(g: EntriesNode)
    requires
        g.fits(),
    ensures
        g.words.len() == 8 && g.words[0] == g.a.near.heads && g.words[1] == g.a.near.width,
        g.near.whole() == g.a.near.heads * g.a.near.width,
        g.a.taken is None ==> g.words[6] == 0,
{
    reveal(EntriesNode::fits);
    reveal(WindowNode::fits);
}

} // verus!
