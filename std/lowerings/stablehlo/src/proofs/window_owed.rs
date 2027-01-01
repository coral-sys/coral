//! **A node that is the attention over the window owes nothing more** (`lemma_window_owed`), once
//! these are known of its unit: its operands, of which three are lists, a row's last codes, scales
//! and turned numbers (`lists_read`); that the step's tables are right in each launch and that all
//! rows of a request in the step are tied (`launches_right`); that a tied row's lists are numbers
//! (`lists_known`); and what the text's value is told to be ([`super::block_told`]).
//!
//! What the value is told of row `i` asks that **every row of its request in the step** reads
//! numbers alone, for rows that are computed in a group read one array. The unit's promise gives
//! it, since it says nothing of a row that is tied to one without numbers.
#[cfg(verus_keep_ghost)]
use crate::checked::kept_lines::{lines_as, KeptAs};
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::world, num::*, ops::*, requests::*, unit::*, RunStart};
use crate::proofs::{block_told::WindowAsked, rows::ListMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attention::*,
    block_lines::*,
    block_node::*,
    block_rounds::{at2, at3},
    block_told::*,
    compose::*,
    last_rows::*,
    operators::*,
    rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::{Meaning, ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::AttendBlocks;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Three lists, each with the type that its numbers are known as.
pub type ThreeLists = ((Element, ListMeaning), (Element, ListMeaning), (Element, ListMeaning));

/// **What is known of such a node**: what its value is told to be of, and its operands.
pub ghost struct WindowNode {
    /// What is asked of the step's rows.
    pub a: WindowAsked,
    /// The operator's words.
    pub words: Seq<nat>,
    /// The node's chip.
    pub chip: int,
    /// How many rows its value has.
    pub rows: u64,
    /// The pool of codes and scales, and that of turned numbers.
    pub arrays: (HloMeaning, HloMeaning),
    /// Numbers of a kept row, how many of them are codes, and how many of these share a scale.
    pub sizes: (u64, u64, u64),
    /// The queries, a row's heads one behind the other.
    pub query: HloMeaning,
    /// What a row reads: codes, scales and turned numbers.
    pub lists: ThreeLists,
}

impl WindowNode {
    /// Numbers of a row's query, and of its result.
    pub(crate) open spec fn whole(self) -> int {
        self.a.heads * self.a.width
    }

    /// The node's operands.
    pub(crate) open spec fn operands(self) -> Seq<OperandMeaning> {
        let (x, y, z) = self.lists;
        seq![
            OperandMeaning::Rows(self.query),
            OperandMeaning::Flat(self.a.sink),
            OperandMeaning::List(x.0, x.1),
            OperandMeaning::List(y.0, y.1),
            OperandMeaning::List(z.0, z.1),
        ]
    }

    /// The words, the types and the shapes go together, and the kept rows are these arrays' lines.
    #[verifier::opaque]
    pub(crate) open spec fn fits(self) -> bool {
        let (a, (width, codes, group)) = (self.a, self.sizes);
        &&& words_of_window(a, self.words) && a.width == width && self.words[2] == width - codes
            && self.words[3] == group
        &&& bytes_laid(self.sizes).right() && a.kept == lines_of_codes(self.arrays, self.sizes)
        &&& self.whole() <= u64::MAX && float_format(a.query_type())
        &&& typed_as(
            self.query,
            Ty { element: a.query_type(), shape: seq![self.rows, self.whole() as u64] },
        )
        &&& a.heads <= u64::MAX && typed_as(
            a.sink,
            Ty { element: Element::F32, shape: seq![a.heads as u64] },
        )
        &&& forall|w: RunStart, c: int, t: int, h: int, e: int|
            w.exact && 0 <= t < self.rows && 0 <= h < a.heads && 0 <= e < a.width
                ==> #[trigger] at3((a.query)(w), c, t, h, e) == cell(
                (self.query)(w),
                c,
                t,
                h * a.width + e,
            )
    }

    /// What one of the lists has of row `t` of request `q`: a run of numbers of each of its last
    /// positions, by the step's tables.
    pub(crate) open spec fn run(
        self,
        (w, t, q): (RunStart, int, int),
        (array, wide): (HloMeaning, int),
        run: (int, int),
        kept: (Element, KeptAs),
    ) -> Seq<TensorNumbers> {
        let call = (self.a.calls)(w, self.chip);
        lines_as(w, last_rows_of(call, (array(w), wide), (t, q), self.a.window), run, kept)
    }

    /// **The lists are a row's last codes, its last scales and its last turned numbers.**
    #[verifier::opaque]
    pub(crate) open spec fn lists_read(self) -> bool {
        let (width, codes, group) = self.sizes;
        let ends = width - codes;
        forall|w: RunStart, t: int, q: int, live: int|
            #![trigger (self.a.calls)(w, self.chip).tables_right(live), (self.a.calls)(w, self.chip).is_row_of(t, q)]
            (self.a.calls)(w, self.chip).tables_right(live) && (self.a.calls)(
                w,
                self.chip,
            ).is_row_of(t, q) ==> {
                &&& (self.lists.0.1)(w, self.chip, t) == self.run(
                    (w, t, q),
                    (self.arrays.0, width as int),
                    (0, codes as int),
                    (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)),
                )
                &&& (self.lists.1.1)(w, self.chip, t) == self.run(
                    (w, t, q),
                    (self.arrays.0, width as int),
                    (codes as int, codes as int / group as int),
                    (Element::U8, KeptAs::Power),
                )
                &&& (self.lists.2.1)(w, self.chip, t) == self.run(
                    (w, t, q),
                    (self.arrays.1, ends),
                    (0, ends),
                    (Element::U16, KeptAs::Bits(Element::Bf16)),
                )
            }
    }

    /// In each run the step's tables are those on the node's chip, of no fewer than no requests.
    pub(crate) open spec fn counts_requests(self) -> bool {
        forall|w: RunStart|
            (#[trigger] (self.a.calls)(w, self.chip)).chip == self.chip && 0 <= (self.a.calls)(
                w,
                self.chip,
            ).z.requests
    }

    /// The lists of row `t` in run `w` are numbers.
    pub(crate) open spec fn known(self, w: RunStart, t: int) -> bool {
        let (x, y, z) = self.lists;
        &&& is_list(x.0, (x.1)(w, self.chip, t)) && float_format(x.0)
        &&& is_list(y.0, (y.1)(w, self.chip, t)) && float_format(y.0)
        &&& is_list(z.0, (z.1)(w, self.chip, t)) && float_format(z.0)
    }
}

impl WindowAsked {
    /// The type of the queries, as the text has it.
    // verus-lint: allow(no-new-open-spec): a word of the statement
    pub open spec fn query_type(self) -> Element {
        (self.query)(arbitrary()).ty.element
    }
}

/// **The step's tables are right in each launch, and all rows of a request in it are tied.**
#[verifier::opaque]
pub(crate) open spec fn launches_right(u: Lowered, g: WindowNode) -> bool {
    forall|r: ProgramLaunch| #[trigger]
        u.happened(r) ==> {
            let (at, n) = ((u.start(r), g.chip), item_count(r.m0, r.args, u.k));
            let call = (g.a.calls)(at.0, at.1);
            &&& g.a.tables_hold(at, n) && call.tables_right(n)
            &&& forall|i: int, k: int, q: int|
                #![trigger call.is_row_of(i, q), call.is_row_of(k, q)]
                call.is_row_of(i, q) && call.is_row_of(k, q) ==> rows_with(u.k, u.unit(r), i, k)
        }
}

/// **A row whose whole request is known up to node `b` has lists of numbers.**
#[verifier::opaque]
pub(crate) open spec fn lists_known(u: Lowered, b: int, g: WindowNode) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) && u.request_known(r, i, b) ==> g.known(
            u.start(r),
            i,
        )
}

// ---------------------------------------------------------------- One row's lists
/// Each live row is of some request.
pub(crate) proof fn lemma_of_some_request(c: PagedCall, live: int, i: int, k: int) -> (q: int)
    requires
        c.tables_right(live) && 0 <= k <= c.z.requests && 0 <= i < c.start(k),
    ensures
        0 <= q < k && c.is_row_of(i, q),
    decreases k,
{
    reveal(PagedCall::tables_right);
    reveal(PagedCall::rows_by_request);
    assert(0 < k);
    if c.start(k - 1) <= i {
        k - 1
    } else {
        lemma_of_some_request(c, live, i, k - 1)
    }
}

/// A row's own position is one.
pub(crate) proof fn lemma_own_position(c: PagedCall, live: int, (t, q): (int, int))
    requires
        c.tables_right(live) && c.is_row_of(t, q),
    ensures
        0 <= c.position(t, q),
{
    reveal(PagedCall::tables_right);
    reveal(PagedCall::lengths_right);
    assert(c.start(q + 1) - c.start(q) <= c.len(q));
}

/// What three lists of numbers have of one line: its codes, its scales and its turned numbers.
pub(crate) open spec fn line_listed(
    w: RunStart,
    of: RowBytes,
    (width, codes, group): (u64, u64, u64),
    (x, y, z): (TensorNumbers, TensorNumbers, TensorNumbers),
) -> bool {
    let scales = codes as int / group as int;
    let (small, whole) = (KeptAs::Bits(Element::F8E4M3Fn), KeptAs::Bits(Element::Bf16));
    &&& x.len() == codes && y.len() == scales && z.len() == width - codes
    &&& forall|e: int|
        0 <= e < codes ==> #[trigger] x.get(e) == small.number(w, Element::U8, (of.0)(e))
    &&& forall|k: int|
        0 <= k < scales ==> #[trigger] y.get(k) == KeptAs::Power.number(
            w,
            Element::U8,
            (of.0)(codes + k),
        )
    &&& forall|e: int|
        0 <= e < width - codes ==> #[trigger] z.get(e) == whole.number(w, Element::U16, (of.1)(e))
}

/// **Three lists of numbers that have a line have its three parts.**
pub(crate) proof fn lemma_line_in_parts(
    w: RunStart,
    of: RowBytes,
    sizes: (u64, u64, u64),
    (x, y, z): (Seq<TensorNumbers>, Seq<TensorNumbers>, Seq<TensorNumbers>),
    (ins, m): (Seq<Seq<Tensor>>, int),
)
    requires
        0 <= m < x.len() && m < y.len() && m < z.len() && line_listed(
            w,
            of,
            sizes,
            (x[m], y[m], z[m]),
        ),
        forall|e: int| 0 <= e < x[m].len() ==> #[trigger] x[m].get(e) is Real,
        forall|e: int| 0 <= e < y[m].len() ==> #[trigger] y[m].get(e) is Real,
        forall|e: int| 0 <= e < z[m].len() ==> #[trigger] z[m].get(e) is Real,
        ins.len() == 5 && ins[2] == list_of(x) && ins[3] == list_of(y) && ins[4] == list_of(z),
    ensures
        parts_of_line(w, of, sizes, (ins, m)),
{
    let (width, codes, group) = sizes;
    reveal(list_of);
    reveal(parts_of_line);
    assert forall|e: int| 0 <= e < codes implies rebitten(
        w.decode,
        #[trigger] (of.0)(e),
        Element::U8,
        Element::F8E4M3Fn,
    ) == HloNum::Real(ins[2][m][e]) by {
        assert(x[m].get(e) is Real);
    }
    assert forall|k: int|
        #![trigger ins[3][m][k]]
        #![trigger (of.0)(codes + k)]
        0 <= k < codes as int / group as int implies crate::proofs::kept_bytes::is_power(
        (of.0)(codes + k),
    ) && ins[3][m][k] == coral_math::field::pow2_real((of.0)(codes + k)->Int_0 - 127) by {
        assert(y[m].get(k) is Real);
    }
    assert forall|e: int| 0 <= e < width - codes implies rebitten(
        w.decode,
        #[trigger] (of.1)(e),
        Element::U16,
        Element::Bf16,
    ) == HloNum::Real(ins[4][m][e]) by {
        assert(z[m].get(e) is Real);
    }
}

/// The members of a list of numbers are numbers.
pub(crate) proof fn lemma_member_known((of, l): (Element, Seq<TensorNumbers>), m: int)
    requires
        is_list(of, l) && float_format(of) && 0 <= m < l.len(),
    ensures
        forall|e: int| 0 <= e < l[m].len() ==> #[trigger] l[m].get(e) is Real,
{
    reveal(is_list);
    assert forall|e: int| 0 <= e < l[m].len() implies #[trigger] l[m].get(e) is Real by {
        assert(is_known(of, l[m].get(e)));
    }
}

/// **The lists of numbers say what the lines of the window say.**
pub(crate) proof fn lemma_lines_listed(
    g: WindowNode,
    (w, live): (RunStart, int),
    (t, q): (int, int),
    ins: Seq<Seq<Tensor>>,
)
    requires
        g.fits() && g.lists_read() && g.known(w, t),
        (g.a.calls)(w, g.chip).tables_right(live) && (g.a.calls)(w, g.chip).is_row_of(t, q),
        (g.a.calls)(w, g.chip).chip == g.chip,
        ins.len() == 5 && ins[2] == list_of((g.lists.0.1)(w, g.chip, t)),
        ins[3] == list_of((g.lists.1.1)(w, g.chip, t)) && ins[4] == list_of(
            (g.lists.2.1)(w, g.chip, t),
        ),
    ensures
        lines_listed(g.a, g.arrays, g.sizes, ins, ((w, g.chip), t, q)),
{
    let (a, (width, codes, group), call) = (g.a, g.sizes, (g.a.calls)(w, g.chip));
    let (own, ends) = (call.position(t, q), width - codes);
    let from = reads_from(own, a.window);
    let (x, y, z) = (
        (g.lists.0.1)(w, g.chip, t),
        (g.lists.1.1)(w, g.chip, t),
        (g.lists.2.1)(w, g.chip, t),
    );
    lemma_own_position(call, live, (t, q));
    reveal(WindowNode::fits);
    assert(x == g.run(
        (w, t, q),
        (g.arrays.0, width as int),
        (0, codes as int),
        (Element::U8, KeptAs::Bits(Element::F8E4M3Fn)),
    ) && y == g.run(
        (w, t, q),
        (g.arrays.0, width as int),
        (codes as int, codes as int / group as int),
        (Element::U8, KeptAs::Power),
    ) && z == g.run(
        (w, t, q),
        (g.arrays.1, ends),
        (0, ends),
        (Element::U16, KeptAs::Bits(Element::Bf16)),
    )) by {
        reveal(WindowNode::lists_read);
    }
    let n = rows_there(call, (t, q), a.window);
    assert(n == own + 1 - from && x.len() == n && y.len() == n && z.len() == n);
    assert(codes as int / group as int + codes <= width && 0 <= codes as int / group as int) by {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(codes as int, group as int);
    }
    assert(ins[2].len() == n) by {
        reveal(list_of);
    }
    assert forall|m: int| 0 <= m < ins[2].len() implies #[trigger] parts_of_line(
        w,
        row_bytes(a, g.arrays, (width, codes), ((w, g.chip), q, from + m)),
        g.sizes,
        (ins, m),
    ) by {
        let of = row_bytes(a, g.arrays, (width, codes), ((w, g.chip), q, from + m));
        assert(line_at(call, q, from + m) == line_of(call, q, own - (n - 1) + m));
        assert(line_listed(w, of, g.sizes, (x[m], y[m], z[m])));
        lemma_member_known((g.lists.0.0, x), m);
        lemma_member_known((g.lists.1.0, y), m);
        lemma_member_known((g.lists.2.0, z), m);
        lemma_line_in_parts(w, of, g.sizes, (x, y, z), (ins, m));
    }
}

// ---------------------------------------------------------------- One item
/// A row that is tied to an item whose request is known is such an item.
pub(crate) proof fn lemma_tied_row(u: Lowered, b: int, r: ProgramLaunch, (i, t): (int, int))
    requires
        u.request_known(r, i, b) && rows_with(u.k, u.unit(r), i, t),
    ensures
        u.item(r, t) && u.request_known(r, t, b),
{
    reveal(Lowered::request_known);
    assert forall|k: int| #[trigger] rows_with(u.k, u.unit(r), t, k) implies rows_with(
        u.k,
        u.unit(r),
        i,
        k,
    ) by {
        reveal(rows_with);
    }
}

/// **Every row of the item's request in the step reads numbers alone.**
pub(crate) proof fn lemma_request_numbers(
    u: Lowered,
    b: int,
    g: WindowNode,
    (r, i, q): (ProgramLaunch, int, int),
)
    requires
        g.fits() && g.lists_read() && launches_right(u, g) && lists_known(u, b, g),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b),
        (g.a.calls)(u.start(r), g.chip).is_row_of(i, q),
        (g.a.calls)(u.start(r), g.chip).chip == g.chip,
    ensures
        g.a.request_known((u.start(r), g.chip), q),
{
    let (w, at, n) = (u.start(r), (u.start(r), g.chip), item_count(r.m0, r.args, u.k));
    let call = (g.a.calls)(w, g.chip);
    assert(call.tables_right(n) && forall|k: int| #[trigger]
        call.is_row_of(k, q) ==> rows_with(u.k, u.unit(r), i, k)) by {
        reveal(launches_right);
        assert(call.is_row_of(i, q));
    }
    assert forall|t: int, j: int, e: int|
        #![trigger call.is_row_of(t, q), g.a.number(at, q, j, e)]
        call.is_row_of(t, q) && reads_from(call.position(t, q), g.a.window) <= j <= call.position(
            t,
            q,
        ) && 0 <= e < g.a.width implies g.a.number(at, q, j, e) is Real by {
        lemma_tied_row(u, b, r, (i, t));
        assert(g.known(w, t)) by {
            reveal(lists_known);
        }
        let none = Seq::<Tensor>::empty();
        let ins = seq![
            none,
            none,
            list_of((g.lists.0.1)(w, g.chip, t)),
            list_of((g.lists.1.1)(w, g.chip, t)),
            list_of((g.lists.2.1)(w, g.chip, t)),
        ];
        lemma_lines_listed(g, (w, n), (t, q), ins);
        assert(words_of_window(g.a, g.words) && g.a.width == g.sizes.0 && g.words[2] == g.sizes.0
            - g.sizes.1 && g.words[3] == g.sizes.2 && bytes_laid(g.sizes).right() && g.a.kept
            == lines_of_codes(g.arrays, g.sizes)) by {
            reveal(WindowNode::fits);
        }
        lemma_kept_rows(g.a, g.arrays, g.sizes, (g.words, ins), (at, t, q));
    }
    reveal(WindowAsked::request_known);
}

/// What an operand of rows gives an item that knows it.
pub(crate) proof fn lemma_row_given(m: HloMeaning, w: RunStart, c: int, i: int)
    ensures
        tensors_at(OperandMeaning::Rows(m), w, c, i) matches Some(t) ==> is_row(m(w), c, i) && t
            == seq![row_of(m(w), c, i)],
{
    reveal(tensors_at);
    reveal(tensor_of);
}

/// And an operand that is the same for all items.
pub(crate) proof fn lemma_flat_given(m: HloMeaning, w: RunStart, c: int, i: int)
    ensures
        tensors_at(OperandMeaning::Flat(m), w, c, i) matches Some(t) ==> is_flat(m(w), c) && t
            == seq![flat_of(m(w), c)],
{
    reveal(tensors_at);
    reveal(tensor_of);
}

/// Number `h` of a flat array of one dimension is its element `h`.
proof fn lemma_flat_of_line(v: HloValue, c: int, n: u64, h: int)
    requires
        v.ty.shape == seq![n] && is_flat(v, c) && v.ty.element is F32 && 0 <= h < n,
    ensures
        sink_at(v, c, h) is Real,
        flat_of(v, c)[h] == real_of(sink_at(v, c, h)),
{
    reveal(is_flat);
    reveal(flat_of);
    reveal_with_fuel(volume, 3);
    reveal_with_fuel(unflat, 3);
    assert(seq![n].drop_last() =~= Seq::<u64>::empty());
    vstd::arithmetic::mul::lemma_mul_basics(n as int);
    vstd::arithmetic::div_mod::lemma_small_mod(h as nat, n as nat);
    assert(volume(seq![n]) == n);
    assert(unflat(seq![n], h) =~= seq![h]);
    assert(is_known(v.ty.element, (v.at)(c, unflat(v.ty.shape, h))));
}

/// The queries and the sinks of an item, as the operator takes them, are those that are told of.
pub(crate) proof fn lemma_asked_by_heads(g: WindowNode, w: RunStart, i: int, ins: Seq<Seq<Tensor>>)
    requires
        w.exact && g.fits() && 0 <= i < g.rows && is_row((g.query)(w), g.chip, i) && is_flat(
            (g.a.sink)(w),
            g.chip,
        ),
        ins.len() == 5 && ins[0] == seq![row_of((g.query)(w), g.chip, i)] && ins[1] == seq![
            flat_of((g.a.sink)(w), g.chip),
        ],
    ensures
        g.a.row_known((w, g.chip), i),
        forall|h: nat|
            h < g.a.heads ==> #[trigger] row(ins[0][0], g.words[1], h) == g.a.asks(
                (w, g.chip),
                i,
                h as int,
            ),
        forall|h: int|
            0 <= h < g.a.heads ==> #[trigger] ins[1][0][h] == real_of(
                sink_at((g.a.sink)(w), g.chip, h),
            ),
{
    let (a, c, q) = (g.a, g.chip, (g.query)(w));
    reveal(WindowNode::fits);
    assert(q.ty.shape == seq![g.rows, g.whole() as u64] && float_format(q.ty.element) && (a.sink)(
        w,
    ).ty == (Ty { element: Element::F32, shape: seq![a.heads as u64] })) by {
        reveal(typed_as);
    }
    assert forall|h: int, e: int| 0 <= h < a.heads && 0 <= e < a.width implies (#[trigger] at3(
        (a.query)(w),
        c,
        i,
        h,
        e,
    )) is Real && 0 <= h * a.width + e < g.whole() && at3((a.query)(w), c, i, h, e) == cell(
        q,
        c,
        i,
        h * a.width + e,
    ) by {
        lemma_line_inside(h, e, a.heads, a.width);
        reveal(is_row);
    }
    assert forall|h: int| 0 <= h < a.heads implies (#[trigger] sink_at((a.sink)(w), c, h)) is Real
        && flat_of((a.sink)(w), c)[h] == real_of(sink_at((a.sink)(w), c, h)) by {
        lemma_flat_of_line((a.sink)(w), c, a.heads as u64, h);
    }
    assert forall|h: nat| h < a.heads implies #[trigger] row(ins[0][0], g.words[1], h) == a.asks(
        (w, c),
        i,
        h as int,
    ) by {
        reveal(row_of);
        let (mine, theirs) = (row(ins[0][0], g.words[1], h), a.asks((w, c), i, h as int));
        lemma_line_inside(h as int, 0, a.heads, a.width);
        coral_math::index::lemma_row(ins[0][0], a.heads as nat, a.width as nat, h);
        assert forall|e: int| 0 <= e < a.width implies mine[e] == theirs[e] by {
            assert(at3((a.query)(w), c, i, h as int, e) == cell(q, c, i, h * a.width + e));
        }
        assert(mine =~= theirs);
    }
    reveal(WindowAsked::row_known);
}

/// **The item's row is the operator's exact value.**
proof fn lemma_window_row(
    u: Lowered,
    b: int,
    g: WindowNode,
    (r, i): (ProgramLaunch, int),
    ins: Seq<Seq<Tensor>>,
)
    requires
        g.fits() && g.lists_read() && launches_right(u, g) && lists_known(u, b, g),
        attends_window(g.a, u.nodes[b].m) && typed_as(
            u.nodes[b].m,
            Ty { element: g.a.query_type(), shape: seq![g.rows, g.whole() as u64] },
        ),
        g.counts_requests(),
        u.happened(r) && u.item(r, i) && u.request_known(r, i, b) && 0 <= i < g.rows,
        all_known(g.operands(), u.start(r), g.chip, i),
        ins == tensors_of(g.operands(), u.start(r), g.chip, i),
        ShapedOp::<AttendBlocks>::exact(g.words, ins) is Some,
    ensures
        is_row((u.nodes[b].m)(u.start(r)), g.chip, i),
        row_of((u.nodes[b].m)(u.start(r)), g.chip, i) == ShapedOp::<AttendBlocks>::exact(
            g.words,
            ins,
        )->0,
{
    reveal(tensors_at);
    let (w, at, n) = (u.start(r), (u.start(r), g.chip), item_count(r.m0, r.args, u.k));
    let (a, xs, out, c) = (g.a, g.operands(), (u.nodes[b].m)(w), g.chip);
    let call = (a.calls)(w, c);
    assert(w.exact) by {
        reveal(world);
    }
    assert(a.tables_hold(at, n) && call.tables_right(n)) by {
        reveal(launches_right);
    }
    assert(call.start(call.z.requests) == n && 0 <= call.z.requests) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::rows_by_request);
    }
    let q = lemma_of_some_request(call, n, i, call.z.requests);
    assert(tensors_at(xs[0], w, c, i) is Some && tensors_at(xs[1], w, c, i) is Some && tensors_at(
        xs[2],
        w,
        c,
        i,
    ) is Some && tensors_at(xs[3], w, c, i) is Some && tensors_at(xs[4], w, c, i) is Some) by {
        reveal(all_known);
    }
    lemma_row_given(g.query, w, c, i);
    lemma_flat_given(a.sink, w, c, i);
    lemma_asked_by_heads(g, w, i, ins);
    lemma_request_numbers(u, b, g, (r, i, q));
    assert(g.known(w, i)) by {
        reveal(lists_known);
    }
    lemma_lines_listed(g, (w, n), (i, q), ins);
    lemma_own_position(call, n, (i, q));
    assert(words_of_window(a, g.words) && a.width == g.sizes.0 && g.words[2] == g.sizes.0
        - g.sizes.1 && g.words[3] == g.sizes.2 && bytes_laid(g.sizes).right() && a.kept
        == lines_of_codes(g.arrays, g.sizes) && float_format(a.query_type()) && g.whole()
        <= u64::MAX) by {
        reveal(WindowNode::fits);
    }
    lemma_kept_rows(a, g.arrays, g.sizes, (g.words, ins), (at, i, q));
    assert(lists_make(a, (g.words, ins), at, (i, q))) by {
        reveal(lists_make);
    }
    let v = ShapedOp::<AttendBlocks>::exact(g.words, ins)->0;
    assert(out.ty.shape == seq![g.rows, g.whole() as u64] && out.ty.element == a.query_type()) by {
        reveal(typed_as);
    }
    assert(v.len() == g.whole()) by {
        vstd::arithmetic::mul::lemma_mul_nonnegative(a.heads, a.width);
    }
    assert forall|k: int| 0 <= k < g.whole() implies #[trigger] cell(out, c, i, k) == HloNum::Real(
        v[k],
    ) by {
        assert(at2(out, c, i, k) == HloNum::Real(a.answer(at, (i, q, k / a.width), k % a.width)))
            by {
            reveal(attends_window);
            assert(call.is_row_of(i, q));
        }
        lemma_answer(a, (g.words, ins), at, (i, q), k);
    }
    assert(is_row(out, c, i)) by {
        reveal(is_row);
    }
    assert(row_of(out, c, i) =~= v) by {
        reveal(row_of);
    }
}

// ---------------------------------------------------------------- The node
/// **A node owes nothing more** where each row of its value is the operator's, for each item whose
/// operands are known and whose whole request is right up to the node.
pub(crate) proof fn lemma_owed_by_rows<M: Meaning>(
    u: Lowered,
    b: int,
    (chip, rows): (int, u64),
    (words, xs): (Seq<nat>, Seq<OperandMeaning>),
)
    requires
        0 <= b < u.k.body.len() && u.nodes[b].chip == chip,
        is_operator::<ShapedOp<M>>(u.sem, u.k.body[b].op, words),
        u.node_shaped(b, rows as int) && u.k.body[b].args.len() == xs.len(),
        forall|a: int| 0 <= a < xs.len() ==> #[trigger] u.operand_is(b, a, xs[a]),
        forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && #[trigger] u.request_known(r, i, b) && 0 <= i < rows
                && all_known(xs, u.start(r), chip, i) && ShapedOp::<M>::exact(
                words,
                tensors_of(xs, u.start(r), chip, i),
            ) is Some ==> is_row((u.nodes[b].m)(u.start(r)), chip, i) && row_of(
                (u.nodes[b].m)(u.start(r)),
                chip,
                i,
            ) == ShapedOp::<M>::exact(words, tensors_of(xs, u.start(r), chip, i))->0,
    ensures
        u.node_owed(b),
{
    reveal(tensors_at);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) && node_defined(u.exact(), u.k, u.unit(r), i, b) implies u.node_known(r, i, b) by {
        let (w, c, ev) = (u.start(r), chip, u.unit(r));
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let given = body_ins(u.k, ev, ins, i, b);
        assert forall|a: int| 0 <= a < xs.len() implies (#[trigger] tensors_at(
            xs[a],
            w,
            c,
            i,
        )) is Some && given[a] == tensors_at(xs[a], w, c, i)->0 by {
            assert(u.operand_is(b, a, xs[a]));
            reveal(Lowered::operand_is);
        }
        assert(all_known(xs, w, c, i)) by {
            reveal(all_known);
        }
        assert(given =~= tensors_of(xs, w, c, i));
        assert(ShapedOp::<M>::exact(words, given) is Some) by {
            reveal(is_operator);
            reveal(node_defined);
            let t = choose|t: Tensor| #[trigger] (u.exact().policy.rel)(u.k.body[b].op, given, t);
            assert((u.sem.policy.exact)(u.k.body[b].op, given) == ShapedOp::<M>::exact(
                words,
                given,
            ));
        }
        assert(u.request_known(r, i, b)) by {
            reveal(Lowered::sources_known);
        }
        assert(body_len(r.m0, r.args, u.k, i, b) == Some((u.nodes[b].m)(w).ty.shape[1] as int) && i
            < rows) by {
            reveal(Lowered::node_shaped);
        }
        assert(ev.body_values[(i, b)] == row_of((u.nodes[b].m)(w), c, i));
        assert(ev.body_values[(i, b)].len() == (u.nodes[b].m)(w).ty.shape[1]) by {
            reveal(row_of);
        }
        assert((u.sem.policy.exact)(u.k.body[b].op, given) == ShapedOp::<M>::exact(words, given))
            by {
            reveal(is_operator);
        }
    }
    reveal(Lowered::node_owed);
}

/// **So the node owes nothing more.**
pub(crate) proof fn lemma_window_owed(u: Lowered, b: int, g: WindowNode)
    requires
        0 <= b < u.k.body.len() && u.nodes[b].chip == g.chip,
        is_operator::<ShapedOp<AttendBlocks>>(u.sem, u.k.body[b].op, g.words),
        u.node_shaped(b, g.rows as int) && u.k.body[b].args.len() == 5,
        forall|a: int| 0 <= a < 5 ==> #[trigger] u.operand_is(b, a, g.operands()[a]),
        g.fits() && g.lists_read() && launches_right(u, g) && lists_known(u, b, g),
        attends_window(g.a, u.nodes[b].m) && typed_as(
            u.nodes[b].m,
            Ty { element: g.a.query_type(), shape: seq![g.rows, g.whole() as u64] },
        ),
        g.counts_requests(),
    ensures
        u.node_owed(b),
{
    let xs = g.operands();
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.request_known(r, i, b) && 0 <= i < g.rows
            && all_known(xs, u.start(r), g.chip, i) && ShapedOp::<AttendBlocks>::exact(
            g.words,
            tensors_of(xs, u.start(r), g.chip, i),
        ) is Some implies is_row((u.nodes[b].m)(u.start(r)), g.chip, i) && row_of(
        (u.nodes[b].m)(u.start(r)),
        g.chip,
        i,
    ) == ShapedOp::<AttendBlocks>::exact(g.words, tensors_of(xs, u.start(r), g.chip, i))->0 by {
        lemma_window_row(u, b, g, (r, i), tensors_of(xs, u.start(r), g.chip, i));
    }
    lemma_owed_by_rows::<AttendBlocks>(u, b, (g.chip, g.rows), (g.words, xs));
}

} // verus!
