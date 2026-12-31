//! The bytes of the reference model (`model_bytes`) and their digest (`model_digest`), which names
//! the opened model to an operator. Nothing reads the bytes back.
//!
//! The form is that of a contract's key bytes (`contract_bytes`): a value becomes a tree, the tree
//! becomes tokens, the tokens become bytes. A struct is a node of its fields in declaration order,
//! a list a node of its items, an option a node of zero or one child (but a weight's scales are its
//! row's last child, or no child at all, and a list of tensors is two children: `Names`, `Shapes`),
//! an enum case its tag, a text a node of its characters. A node's end marker stands where a length
//! would. The node, op and codec numbers go in as they are: renumbering them would give two
//! different models the same bytes.
//!
//! Proved: equal bytes come from the same model (`lemma_model_bytes_same`), field by field. "The
//! same" (`same_model_data`) is about contents: equal numbers and enum cases, texts with the same
//! characters, lists with the same length and the same item at every index. Not proved: that two
//! different byte strings have different digests, which is SHA-256's.
//!
//! Every struct is taken apart with all its fields and no `..`, on both sides of the relation, so a
//! new field does not compile here until it is named. Naming it is not enough: whoever adds a field
//! also writes its line in `same`.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use crate::contract_bytes::enc::*;
use crate::contract_bytes::key::*;
use coral_graph_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::model::{
    LeafCodecData, ModelData, WeightScalesData, CheckpointTensorData, WeightSourceData,
};
use coral_tcb::digest::sha256;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The digest
/// The tree of model `m`: its bytes are `tree_bytes(model_tree(m))`.
pub closed spec fn model_tree(m: ModelData) -> KeyTree {
    m.tree()
}

/// The same model: every field of every part has the same content.
// verus-lint: allow(no-new-open-spec): what equal bytes give; plan-verifier joins it to the plain model's relation
pub open spec fn same_model_data(a: ModelData, b: ModelData) -> bool {
    a.same(b)
}

/// The bytes of model `m`, in one pass over it and one over its tokens.
pub fn model_bytes(m: &ModelData) -> (b: Vec<u8>)
    ensures
        b@ == tree_bytes(model_tree(*m)),
{
    let mut out: Vec<Tok> = Vec::new();
    m.put(&mut out);
    proof {
        assert(out@ =~= enc(m.tree()));
    }
    bytes_of_tree(&out, Ghost(model_tree(*m)))
}

/// **The digest of model `m`**: SHA-256 of its bytes.
pub fn model_digest(m: &ModelData) -> (d: [u8; 32])
    ensures
        d@ == spec_sha256(tree_bytes(model_tree(*m))),
{
    sha256(model_bytes(m).as_slice())
}

/// **Equal bytes come from the same model.**
pub proof fn lemma_model_bytes_same(a: ModelData, b: ModelData)
    requires
        tree_bytes(model_tree(a)) == tree_bytes(model_tree(b)),
    ensures
        same_model_data(a, b),
{
    lemma_tree_bytes(a.tree(), b.tree());
    ModelData::lemma_same(a, b);
}

// ---------------------------------------------------------------- What each type gives
/// A type whose values are written as trees: equal trees come from the same value.
pub trait TreeEncoded: Sized {
    /// The value's tree.
    spec fn tree(self) -> KeyTree;

    /// The two values have the same content.
    spec fn same(self, o: Self) -> bool;

    /// Equal trees come from the same value.
    proof fn lemma_same(a: Self, b: Self)
        requires
            a.tree() == b.tree(),
        ensures
            a.same(b),
    ;

    /// Appends the tokens of the value's tree.
    fn put(&self, out: &mut Vec<Tok>)
        ensures
            final(out)@ == old(out)@ + enc(self.tree()),
    ;
}

// ---------------------------------------------------------------- Nodes, child by child
/// Starts a node.
fn open_node(out: &mut Vec<Tok>) -> (kids: Ghost<Seq<KeyTree>>)
    ensures
        kids@ == Seq::<KeyTree>::empty(),
        final(out)@ == old(out)@ + seq![Tok::Open] + enc_from(kids@, 0),
{
    let ghost start = out@;
    put_open(out);
    proof {
        lemma_open(start, out@);
    }
    Ghost(Seq::empty())
}

/// Writes the next child of the node that was started after the tokens `start` and has the children
/// `kids`.
fn put_kid<T: TreeEncoded>(
    out: &mut Vec<Tok>,
    x: &T,
    Ghost(start): Ghost<Seq<Tok>>,
    Ghost(kids): Ghost<Seq<KeyTree>>,
) -> (r: Ghost<Seq<KeyTree>>)
    requires
        old(out)@ == start + seq![Tok::Open] + enc_from(kids, 0),
    ensures
        r@ == kids.push(x.tree()),
        final(out)@ == start + seq![Tok::Open] + enc_from(r@, 0),
{
    let ghost before = out@;
    x.put(out);
    proof {
        lemma_push_step(start, kids, x.tree(), before, out@);
    }
    Ghost(kids.push(x.tree()))
}

/// Ends the node that was started after the tokens `start` and has the children `kids`.
fn close_node(out: &mut Vec<Tok>, Ghost(start): Ghost<Seq<Tok>>, Ghost(kids): Ghost<Seq<KeyTree>>)
    requires
        old(out)@ == start + seq![Tok::Open] + enc_from(kids, 0),
    ensures
        final(out)@ == start + enc(KeyTree::Node(kids)),
{
    put_close(out);
    proof {
        lemma_node_bytes(start, kids, enc_from(kids, 0));
    }
}

/// Child `i` of two equal nodes, the trees of `a` and of `b`: the two are the same.
proof fn lemma_kid<T: TreeEncoded>(x: Seq<KeyTree>, y: Seq<KeyTree>, i: int, a: T, b: T)
    requires
        x == y,
        0 <= i < x.len(),
        x[i] == a.tree(),
        y[i] == b.tree(),
    ensures
        a.same(b),
{
    T::lemma_same(a, b);
}

// ---------------------------------------------------------------- Numbers, texts, lists, options
// and pairs
/// A number: a leaf.
impl TreeEncoded for u64 {
    closed spec fn tree(self) -> KeyTree {
        KeyTree::Number(self)
    }

    open spec fn same(self, o: Self) -> bool {
        self == o
    }

    proof fn lemma_same(a: Self, b: Self) {
    }

    fn put(&self, out: &mut Vec<Tok>) {
        put_leaf(out, *self);
    }
}

/// A node's index: its number.
impl TreeEncoded for NodeIx {
    closed spec fn tree(self) -> KeyTree {
        KeyTree::Number(self.0)
    }

    open spec fn same(self, o: Self) -> bool {
        self == o
    }

    proof fn lemma_same(a: Self, b: Self) {
    }

    fn put(&self, out: &mut Vec<Tok>) {
        put_leaf(out, self.0);
    }
}

/// A text: a node of its characters.
impl TreeEncoded for String {
    closed spec fn tree(self) -> KeyTree {
        chars_tree(self@)
    }

    open spec fn same(self, o: Self) -> bool {
        self@ == o@
    }

    proof fn lemma_same(a: Self, b: Self) {
        lemma_chars_tree(a@, b@);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        put_chars(out, self);
    }
}

/// A list: a node of its items.
impl<T: TreeEncoded> TreeEncoded for Vec<T> {
    closed spec fn tree(self) -> KeyTree {
        KeyTree::Node(self@.map_values(|e: T| e.tree()))
    }

    open spec fn same(self, o: Self) -> bool {
        &&& self@.len() == o@.len()
        &&& forall|i: int| 0 <= i < self@.len() ==> (#[trigger] self@[i]).same(o@[i])
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a@.map_values(|e: T| e.tree()), b@.map_values(|e: T| e.tree()));
        assert(x == y);
        assert(x.len() == a@.len() && y.len() == b@.len());
        assert forall|i: int| 0 <= i < a@.len() implies (#[trigger] a@[i]).same(b@[i]) by {
            lemma_kid(x, y, i, a@[i], b@[i]);
        }
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let ghost all = self@.map_values(|e: T| e.tree());
        let mut kids = open_node(out);
        let mut i: usize = 0;
        while i < self.len()
            invariant
                i <= self@.len(),
                all == self@.map_values(|e: T| e.tree()),
                kids@ =~= all.take(i as int),
                out@ == start + seq![Tok::Open] + enc_from(kids@, 0),
            decreases self@.len() - i,
        {
            kids = put_kid(out, &self[i], Ghost(start), kids);
            i += 1;
        }
        close_node(out, Ghost(start), kids);
        assert(kids@ =~= all);
    }
}

/// An option: a node of zero or one child.
impl<T: TreeEncoded> TreeEncoded for Option<T> {
    closed spec fn tree(self) -> KeyTree {
        match self {
            None => KeyTree::Node(Seq::empty()),
            Some(x) => KeyTree::Node(seq![x.tree()]),
        }
    }

    open spec fn same(self, o: Self) -> bool {
        match self {
            None => o is None,
            Some(x) => o is Some && x.same(o->Some_0),
        }
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        assert(x.len() == y.len());
        if a is Some {
            lemma_kid(x, y, 0, a->Some_0, b->Some_0);
        }
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let mut kids = open_node(out);
        if let Some(x) = self {
            kids = put_kid(out, x, Ghost(start), kids);
        }
        close_node(out, Ghost(start), kids);
        assert(kids@ =~= self.tree()->Node_0);
    }
}

/// A pair: a node of its two parts.
impl<A: TreeEncoded, B: TreeEncoded> TreeEncoded for (A, B) {
    closed spec fn tree(self) -> KeyTree {
        KeyTree::Node(seq![self.0.tree(), self.1.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        &&& self.0.same(o.0)
        &&& self.1.same(o.1)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.0, b.0);
        lemma_kid(x, y, 1, a.1, b.1);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let k = open_node(out);
        let k = put_kid(out, &self.0, Ghost(start), k);
        let k = put_kid(out, &self.1, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

// ---------------------------------------------------------------- The model's types
/// A kind of operation: a leaf, the case's tag.
impl TreeEncoded for OpKindData {
    closed spec fn tree(self) -> KeyTree {
        match self {
            OpKindData::ClientInput => KeyTree::Number(0),
            OpKindData::Weight => KeyTree::Number(1),
            OpKindData::Continuous => KeyTree::Number(2),
            OpKindData::Discrete => KeyTree::Number(3),
        }
    }

    open spec fn same(self, o: Self) -> bool {
        self == o
    }

    proof fn lemma_same(a: Self, b: Self) {
        assert(a == b);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let tag: u64 = match self {
            OpKindData::ClientInput => 0,
            OpKindData::Weight => 1,
            OpKindData::Continuous => 2,
            OpKindData::Discrete => 3,
        };
        put_leaf(out, tag);
    }
}

/// An axis of a partition: a leaf, the case's tag.
impl TreeEncoded for AxisData {
    closed spec fn tree(self) -> KeyTree {
        match self {
            AxisData::Output => KeyTree::Number(0),
            AxisData::Reduction => KeyTree::Number(1),
            AxisData::Expert => KeyTree::Number(2),
        }
    }

    open spec fn same(self, o: Self) -> bool {
        self == o
    }

    proof fn lemma_same(a: Self, b: Self) {
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let tag: u64 = match self {
            AxisData::Output => 0,
            AxisData::Reduction => 1,
            AxisData::Expert => 2,
        };
        put_leaf(out, tag);
    }
}

/// A node id: a node of its fields in declaration order.
impl TreeEncoded for NodeIdData {
    closed spec fn tree(self) -> KeyTree {
        let NodeIdData { base, sub } = self;
        KeyTree::Node(seq![base.tree(), sub.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let NodeIdData { base, sub } = self;
        let NodeIdData { base: o_base, sub: o_sub } = o;
        &&& base.same(o_base)
        &&& sub.same(o_sub)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.base, b.base);
        lemma_kid(x, y, 1, a.sub, b.sub);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let NodeIdData { base, sub } = self;
        let k = open_node(out);
        let k = put_kid(out, base, Ghost(start), k);
        let k = put_kid(out, sub, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// Which steps of its range an input reads: a leaf, the case's tag, and for blocks a node of their
/// length.
impl TreeEncoded for PickData {
    closed spec fn tree(self) -> KeyTree {
        match self {
            PickData::Each => KeyTree::Number(0),
            PickData::Group => KeyTree::Number(1),
            PickData::Ends(k) => KeyTree::Node(seq![k.tree()]),
        }
    }

    open spec fn same(self, o: Self) -> bool {
        self == o
    }

    proof fn lemma_same(a: Self, b: Self) {
        if let (PickData::Ends(k), PickData::Ends(l)) = (a, b) {
            lemma_kid(a.tree()->Node_0, b.tree()->Node_0, 0, k, l);
        }
    }

    fn put(&self, out: &mut Vec<Tok>) {
        match self {
            PickData::Each => put_leaf(out, 0),
            PickData::Group => put_leaf(out, 1),
            PickData::Ends(size) => {
                let ghost start = out@;
                let k = open_node(out);
                let k = put_kid(out, size, Ghost(start), k);
                close_node(out, Ghost(start), k);
                assert(k@ =~= self.tree()->Node_0);
            },
        }
    }
}

/// An input of a node: a node of its fields in declaration order. What it picks of its range is a
/// last child, which an input that reads each step of its range does not have; the number of
/// children tells the two apart. So the digest of a model whose inputs all read each step does not
/// depend on this field.
impl TreeEncoded for InputData {
    closed spec fn tree(self) -> KeyTree {
        let InputData { source, edge, lo, hi, pick } = self;
        let kids = seq![source.tree(), edge.tree(), lo.tree(), hi.tree()];
        match pick {
            PickData::Each => KeyTree::Node(kids),
            _ => KeyTree::Node(kids.push(pick.tree())),
        }
    }

    open spec fn same(self, o: Self) -> bool {
        let InputData { source, edge, lo, hi, pick } = self;
        let InputData { source: o_source, edge: o_edge, lo: o_lo, hi: o_hi, pick: o_pick } = o;
        &&& source.same(o_source)
        &&& edge.same(o_edge)
        &&& lo.same(o_lo)
        &&& hi.same(o_hi)
        &&& pick.same(o_pick)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.source, b.source);
        lemma_kid(x, y, 1, a.edge, b.edge);
        lemma_kid(x, y, 2, a.lo, b.lo);
        lemma_kid(x, y, 3, a.hi, b.hi);
        assert(x.len() == y.len());
        if !(a.pick is Each) {
            lemma_kid(x, y, 4, a.pick, b.pick);
        }
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let InputData { source, edge, lo, hi, pick } = self;
        let k = open_node(out);
        let k = put_kid(out, source, Ghost(start), k);
        let k = put_kid(out, edge, Ghost(start), k);
        let k = put_kid(out, lo, Ghost(start), k);
        let k = put_kid(out, hi, Ghost(start), k);
        let k = match pick {
            PickData::Each => k,
            _ => put_kid(out, pick, Ghost(start), k),
        };
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A node: a node of its fields in declaration order.
impl TreeEncoded for NodeData {
    closed spec fn tree(self) -> KeyTree {
        let NodeData { op, inputs } = self;
        KeyTree::Node(seq![op.tree(), inputs.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let NodeData { op, inputs } = self;
        let NodeData { op: o_op, inputs: o_inputs } = o;
        &&& op.same(o_op)
        &&& inputs.same(o_inputs)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.op, b.op);
        lemma_kid(x, y, 1, a.inputs, b.inputs);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let NodeData { op, inputs } = self;
        let k = open_node(out);
        let k = put_kid(out, op, Ghost(start), k);
        let k = put_kid(out, inputs, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A length rule: a node of its fields in declaration order.
impl TreeEncoded for LenRuleData {
    closed spec fn tree(self) -> KeyTree {
        let LenRuleData { konst, coeff, of } = self;
        KeyTree::Node(seq![konst.tree(), coeff.tree(), of.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let LenRuleData { konst, coeff, of } = self;
        let LenRuleData { konst: o_konst, coeff: o_coeff, of: o_of } = o;
        &&& konst.same(o_konst)
        &&& coeff.same(o_coeff)
        &&& of.same(o_of)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.konst, b.konst);
        lemma_kid(x, y, 1, a.coeff, b.coeff);
        lemma_kid(x, y, 2, a.of, b.of);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let LenRuleData { konst, coeff, of } = self;
        let k = open_node(out);
        let k = put_kid(out, konst, Ghost(start), k);
        let k = put_kid(out, coeff, Ghost(start), k);
        let k = put_kid(out, of, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A use of a law: a node of its fields in declaration order.
impl TreeEncoded for LawUseData {
    closed spec fn tree(self) -> KeyTree {
        let LawUseData { law, node, nodes, lens } = self;
        KeyTree::Node(seq![law.tree(), node.tree(), nodes.tree(), lens.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let LawUseData { law, node, nodes, lens } = self;
        let LawUseData { law: o_law, node: o_node, nodes: o_nodes, lens: o_lens } = o;
        &&& law.same(o_law)
        &&& node.same(o_node)
        &&& nodes.same(o_nodes)
        &&& lens.same(o_lens)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.law, b.law);
        lemma_kid(x, y, 1, a.node, b.node);
        lemma_kid(x, y, 2, a.nodes, b.nodes);
        lemma_kid(x, y, 3, a.lens, b.lens);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let LawUseData { law, node, nodes, lens } = self;
        let k = open_node(out);
        let k = put_kid(out, law, Ghost(start), k);
        let k = put_kid(out, node, Ghost(start), k);
        let k = put_kid(out, nodes, Ghost(start), k);
        let k = put_kid(out, lens, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A list of intervals: a node of its fields in declaration order.
impl TreeEncoded for IntervalsData {
    closed spec fn tree(self) -> KeyTree {
        let IntervalsData { ranges } = self;
        KeyTree::Node(seq![ranges.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let IntervalsData { ranges } = self;
        let IntervalsData { ranges: o_ranges } = o;
        &&& ranges.same(o_ranges)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.ranges, b.ranges);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let IntervalsData { ranges } = self;
        let k = open_node(out);
        let k = put_kid(out, ranges, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A list of op ids: a node of its fields in declaration order.
impl TreeEncoded for OpListData {
    closed spec fn tree(self) -> KeyTree {
        let OpListData { ops } = self;
        KeyTree::Node(seq![ops.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let OpListData { ops } = self;
        let OpListData { ops: o_ops } = o;
        &&& ops.same(o_ops)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.ops, b.ops);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let OpListData { ops } = self;
        let k = open_node(out);
        let k = put_kid(out, ops, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A split of an operation: a node of its fields in declaration order.
impl TreeEncoded for PartUseData {
    closed spec fn tree(self) -> KeyTree {
        let PartUseData { op, axis, extent, parts, ops, combine, in_axes, in_slices, out_slices } =
            self;
        KeyTree::Node(
            seq![
                op.tree(),
                axis.tree(),
                extent.tree(),
                parts.tree(),
                ops.tree(),
                combine.tree(),
                in_axes.tree(),
                in_slices.tree(),
                out_slices.tree(),
            ],
        )
    }

    open spec fn same(self, o: Self) -> bool {
        let PartUseData { op, axis, extent, parts, ops, combine, in_axes, in_slices, out_slices } =
            self;
        let PartUseData {
            op: o_op,
            axis: o_axis,
            extent: o_extent,
            parts: o_parts,
            ops: o_ops,
            combine: o_combine,
            in_axes: o_in_axes,
            in_slices: o_in_slices,
            out_slices: o_out_slices,
        } = o;
        &&& op.same(o_op)
        &&& axis.same(o_axis)
        &&& extent.same(o_extent)
        &&& parts.same(o_parts)
        &&& ops.same(o_ops)
        &&& combine.same(o_combine)
        &&& in_axes.same(o_in_axes)
        &&& in_slices.same(o_in_slices)
        &&& out_slices.same(o_out_slices)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.op, b.op);
        lemma_kid(x, y, 1, a.axis, b.axis);
        lemma_kid(x, y, 2, a.extent, b.extent);
        lemma_kid(x, y, 3, a.parts, b.parts);
        lemma_kid(x, y, 4, a.ops, b.ops);
        lemma_kid(x, y, 5, a.combine, b.combine);
        lemma_kid(x, y, 6, a.in_axes, b.in_axes);
        lemma_kid(x, y, 7, a.in_slices, b.in_slices);
        lemma_kid(x, y, 8, a.out_slices, b.out_slices);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let PartUseData { op, axis, extent, parts, ops, combine, in_axes, in_slices, out_slices } =
            self;
        let k = open_node(out);
        let k = put_kid(out, op, Ghost(start), k);
        let k = put_kid(out, axis, Ghost(start), k);
        let k = put_kid(out, extent, Ghost(start), k);
        let k = put_kid(out, parts, Ghost(start), k);
        let k = put_kid(out, ops, Ghost(start), k);
        let k = put_kid(out, combine, Ghost(start), k);
        let k = put_kid(out, in_axes, Ghost(start), k);
        let k = put_kid(out, in_slices, Ghost(start), k);
        let k = put_kid(out, out_slices, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A stage: a node of its fields in declaration order.
impl TreeEncoded for StageData {
    closed spec fn tree(self) -> KeyTree {
        let StageData { nodes, outputs } = self;
        let kids = seq![nodes.tree(), outputs.tree()];
        KeyTree::Node(kids)
    }

    open spec fn same(self, o: Self) -> bool {
        let StageData { nodes, outputs } = self;
        let StageData { nodes: o_nodes, outputs: o_outputs } = o;
        &&& nodes.same(o_nodes)
        &&& outputs.same(o_outputs)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.nodes, b.nodes);
        lemma_kid(x, y, 1, a.outputs, b.outputs);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let StageData { nodes, outputs } = self;
        let k = open_node(out);
        let k = put_kid(out, nodes, Ghost(start), k);
        let k = put_kid(out, outputs, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A padded edge: a node of its fields in declaration order.
impl TreeEncoded for PadEdgeData {
    closed spec fn tree(self) -> KeyTree {
        let PadEdgeData { base, steps } = self;
        KeyTree::Node(seq![base.tree(), steps.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let PadEdgeData { base, steps } = self;
        let PadEdgeData { base: o_base, steps: o_steps } = o;
        &&& base.same(o_base)
        &&& steps.same(o_steps)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.base, b.base);
        lemma_kid(x, y, 1, a.steps, b.steps);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let PadEdgeData { base, steps } = self;
        let k = open_node(out);
        let k = put_kid(out, base, Ghost(start), k);
        let k = put_kid(out, steps, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// The padding: a node of its fields in declaration order.
impl TreeEncoded for PaddingSpecData {
    closed spec fn tree(self) -> KeyTree {
        let PaddingSpecData { pad, padded } = self;
        KeyTree::Node(seq![pad.tree(), padded.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let PaddingSpecData { pad, padded } = self;
        let PaddingSpecData { pad: o_pad, padded: o_padded } = o;
        &&& pad.same(o_pad)
        &&& padded.same(o_padded)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.pad, b.pad);
        lemma_kid(x, y, 1, a.padded, b.padded);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let PaddingSpecData { pad, padded } = self;
        let k = open_node(out);
        let k = put_kid(out, pad, Ghost(start), k);
        let k = put_kid(out, padded, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// The graph: a node of its fields in declaration order.
impl TreeEncoded for GraphData {
    closed spec fn tree(self) -> KeyTree {
        let GraphData { nodes, kinds, laws, parts, stages, lens, padding: hist } = self;
        KeyTree::Node(
            seq![
                nodes.tree(),
                kinds.tree(),
                laws.tree(),
                parts.tree(),
                stages.tree(),
                lens.tree(),
                hist.tree(),
            ],
        )
    }

    open spec fn same(self, o: Self) -> bool {
        let GraphData { nodes, kinds, laws, parts, stages, lens, padding: hist } = self;
        let GraphData {
            nodes: o_nodes,
            kinds: o_kinds,
            laws: o_laws,
            parts: o_parts,
            stages: o_stages,
            lens: o_lens,
            padding: o_hist,
        } = o;
        &&& nodes.same(o_nodes)
        &&& kinds.same(o_kinds)
        &&& laws.same(o_laws)
        &&& parts.same(o_parts)
        &&& stages.same(o_stages)
        &&& lens.same(o_lens)
        &&& hist.same(o_hist)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.nodes, b.nodes);
        lemma_kid(x, y, 1, a.kinds, b.kinds);
        lemma_kid(x, y, 2, a.laws, b.laws);
        lemma_kid(x, y, 3, a.parts, b.parts);
        lemma_kid(x, y, 4, a.stages, b.stages);
        lemma_kid(x, y, 5, a.lens, b.lens);
        lemma_kid(x, y, 6, a.padding, b.padding);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let GraphData { nodes, kinds, laws, parts, stages, lens, padding: hist } = self;
        let k = open_node(out);
        let k = put_kid(out, nodes, Ghost(start), k);
        let k = put_kid(out, kinds, Ghost(start), k);
        let k = put_kid(out, laws, Ghost(start), k);
        let k = put_kid(out, parts, Ghost(start), k);
        let k = put_kid(out, stages, Ghost(start), k);
        let k = put_kid(out, lens, Ghost(start), k);
        let k = put_kid(out, hist, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A registered spec: its id and its words: a node of its fields in declaration order.
impl TreeEncoded for RegisteredSpec {
    closed spec fn tree(self) -> KeyTree {
        let RegisteredSpec { id, attributes: words } = self;
        KeyTree::Node(seq![id.tree(), words.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let RegisteredSpec { id, attributes: words } = self;
        let RegisteredSpec { id: o_id, attributes: o_words } = o;
        &&& id.same(o_id)
        &&& words.same(o_words)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.id, b.id);
        lemma_kid(x, y, 1, a.attributes, b.attributes);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let RegisteredSpec { id, attributes: words } = self;
        let k = open_node(out);
        let k = put_kid(out, id, Ghost(start), k);
        let k = put_kid(out, words, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

// ---------------------------------------------------------------- Tensors: their names, then their
// shapes
/// The same tensors: as many, and at every place the same name and the same shape.
// verus-lint: allow(no-new-open-spec): what equal bytes give of a list of tensors; plan-verifier joins it to the plain model's relation
#[verifier::opaque]
pub open spec fn same_tensors(a: Vec<CheckpointTensorData>, b: Vec<CheckpointTensorData>) -> bool {
    &&& a@.len() == b@.len()
    &&& forall|i: int|
        0 <= i < a@.len() ==> (#[trigger] a@[i]).name.same(b@[i].name) && a@[i].shape.same(
            b@[i].shape,
        )
}

/// The names of a list of tensors: a node of their texts.
struct Names<'a>(&'a Vec<CheckpointTensorData>);

impl TreeEncoded for Names<'_> {
    closed spec fn tree(self) -> KeyTree {
        KeyTree::Node(self.0@.map_values(|t: CheckpointTensorData| t.name.tree()))
    }

    closed spec fn same(self, o: Self) -> bool {
        self.0@.len() == o.0@.len() && forall|i: int|
            0 <= i < self.0@.len() ==> (#[trigger] self.0@[i]).name.same(o.0@[i].name)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (
            a.0@.map_values(|t: CheckpointTensorData| t.name.tree()),
            b.0@.map_values(|t: CheckpointTensorData| t.name.tree()),
        );
        assert(x == y);
        assert(x.len() == a.0@.len() && y.len() == b.0@.len());
        assert forall|i: int| 0 <= i < a.0@.len() implies (#[trigger] a.0@[i]).name.same(
            b.0@[i].name,
        ) by {
            lemma_kid(x, y, i, a.0@[i].name, b.0@[i].name);
        }
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let ghost all = self.0@.map_values(|t: CheckpointTensorData| t.name.tree());
        let mut kids = open_node(out);
        let mut i: usize = 0;
        while i < self.0.len()
            invariant
                i <= self.0@.len(),
                all == self.0@.map_values(|t: CheckpointTensorData| t.name.tree()),
                kids@ =~= all.take(i as int),
                out@ == start + seq![Tok::Open] + enc_from(kids@, 0),
            decreases self.0@.len() - i,
        {
            kids = put_kid(out, &self.0[i].name, Ghost(start), kids);
            i += 1;
        }
        close_node(out, Ghost(start), kids);
        assert(kids@ =~= all);
    }
}

/// The shapes of a list of tensors: where all are one, that shape, a node of numbers; else a node
/// of the shapes, which are nodes. So a list has one form, and most weights, of one tensor or of
/// tensors alike, are told by one shape.
struct Shapes<'a>(&'a Vec<CheckpointTensorData>);

/// Every tensor has the shape of the first.
spec fn one_shape(t: Seq<CheckpointTensorData>) -> bool {
    t.len() > 0 && forall|i: int| 0 <= i < t.len() ==> (#[trigger] t[i]).shape@ == t[0].shape@
}

impl Shapes<'_> {
    /// `one_shape`, decided.
    fn alike(&self) -> (r: bool)
        ensures
            r == one_shape(self.0@),
    {
        if self.0.is_empty() {
            return false;
        }
        let mut i: usize = 1;
        while i < self.0.len()
            invariant
                1 <= i <= self.0@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.0@[j]).shape@ == self.0@[0].shape@,
            decreases self.0@.len() - i,
        {
            if !same_words(self.0[i].shape.as_slice(), self.0[0].shape.as_slice()) {
                assert(self.0@[i as int].shape@ != self.0@[0].shape@);
                return false;
            }
            i += 1;
        }
        true
    }
}

impl TreeEncoded for Shapes<'_> {
    closed spec fn tree(self) -> KeyTree {
        if one_shape(self.0@) {
            self.0@[0].shape.tree()
        } else {
            KeyTree::Node(self.0@.map_values(|t: CheckpointTensorData| t.shape.tree()))
        }
    }

    /// Of two lists of one length: the tree of one shape does not say how many tensors have it.
    closed spec fn same(self, o: Self) -> bool {
        self.0@.len() == o.0@.len() ==> forall|i: int|
            0 <= i < self.0@.len() ==> (#[trigger] self.0@[i]).shape.same(o.0@[i].shape)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (s, t) = (a.0@, b.0@);
        if s.len() == t.len() && s.len() > 0 {
            if one_shape(s) && one_shape(t) {
                <Vec<u64> as TreeEncoded>::lemma_same(s[0].shape, t[0].shape);
                assert(s[0].shape@ =~= t[0].shape@);
            } else if one_shape(s) {
                lemma_forms_apart(s[0].shape, t);
            } else if one_shape(t) {
                lemma_forms_apart(t[0].shape, s);
            } else {
                let (x, y) = (
                    s.map_values(|t: CheckpointTensorData| t.shape.tree()),
                    t.map_values(|t: CheckpointTensorData| t.shape.tree()),
                );
                assert(x == y);
                assert forall|i: int| 0 <= i < s.len() implies (#[trigger] s[i]).shape.same(
                    t[i].shape,
                ) by {
                    lemma_kid(x, y, i, s[i].shape, t[i].shape);
                }
            }
        }
    }

    fn put(&self, out: &mut Vec<Tok>) {
        if self.alike() {
            self.0[0].shape.put(out);
            return;
        }
        let ghost start = out@;
        let ghost all = self.0@.map_values(|t: CheckpointTensorData| t.shape.tree());
        let mut kids = open_node(out);
        let mut i: usize = 0;
        while i < self.0.len()
            invariant
                i <= self.0@.len(),
                all == self.0@.map_values(|t: CheckpointTensorData| t.shape.tree()),
                kids@ =~= all.take(i as int),
                out@ == start + seq![Tok::Open] + enc_from(kids@, 0),
            decreases self.0@.len() - i,
        {
            kids = put_kid(out, &self.0[i].shape, Ghost(start), kids);
            i += 1;
        }
        close_node(out, Ghost(start), kids);
        assert(kids@ =~= all);
    }
}

/// One shape is a node of numbers, a list of shapes a node of nodes: no tree is both.
proof fn lemma_forms_apart(one: Vec<u64>, list: Seq<CheckpointTensorData>)
    requires
        list.len() > 0,
    ensures
        one.tree() != KeyTree::Node(list.map_values(|t: CheckpointTensorData| t.shape.tree())),
{
    let (x, y) = (
        one@.map_values(|e: u64| e.tree()),
        list.map_values(|t: CheckpointTensorData| t.shape.tree()),
    );
    if x == y {
        assert(x.len() == y.len());
        assert(x[0] == KeyTree::Number(one@[0]));
        assert(y[0] == list[0].shape.tree());
        assert(list[0].shape.tree() is Node);
    }
}

/// Two lists of numbers are equal.
fn same_words(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// The scales of a weight: a node of its fields in declaration order, but the names of its tensors
/// and then their shapes.
impl TreeEncoded for WeightScalesData {
    closed spec fn tree(self) -> KeyTree {
        let WeightScalesData { tensors, dtype, block_rows, block_cols } = self;
        KeyTree::Node(
            seq![
                Names(&tensors).tree(),
                Shapes(&tensors).tree(),
                dtype.tree(),
                block_rows.tree(),
                block_cols.tree(),
            ],
        )
    }

    open spec fn same(self, o: Self) -> bool {
        let WeightScalesData { tensors, dtype, block_rows, block_cols } = self;
        let WeightScalesData {
            tensors: o_tensors,
            dtype: o_dtype,
            block_rows: o_rows,
            block_cols: o_cols,
        } = o;
        &&& same_tensors(tensors, o_tensors)
        &&& dtype.same(o_dtype)
        &&& block_rows.same(o_rows)
        &&& block_cols.same(o_cols)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        reveal(same_tensors);
        lemma_kid(x, y, 0, Names(&a.tensors), Names(&b.tensors));
        lemma_kid(x, y, 1, Shapes(&a.tensors), Shapes(&b.tensors));
        lemma_kid(x, y, 2, a.dtype, b.dtype);
        lemma_kid(x, y, 3, a.block_rows, b.block_rows);
        lemma_kid(x, y, 4, a.block_cols, b.block_cols);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let WeightScalesData { tensors, dtype, block_rows, block_cols } = self;
        let k = open_node(out);
        let k = put_kid(out, &Names(tensors), Ghost(start), k);
        let k = put_kid(out, &Shapes(tensors), Ghost(start), k);
        let k = put_kid(out, dtype, Ghost(start), k);
        let k = put_kid(out, block_rows, Ghost(start), k);
        let k = put_kid(out, block_cols, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A weight source: a node of its fields in declaration order, but the names of its tensors and
/// then their shapes. The scales are a last child, which a row without them does not have; the
/// number of children tells the two apart. So the digest of a model without scales does not depend
/// on this field.
impl TreeEncoded for WeightSourceData {
    closed spec fn tree(self) -> KeyTree {
        let WeightSourceData { node, tensors, dtype, codec, scales } = self;
        let dtype_tree = dtype.tree();
        let kids = seq![
            node.tree(),
            Names(&tensors).tree(),
            Shapes(&tensors).tree(),
            dtype_tree,
            codec.tree(),
        ];
        match scales {
            Some(s) => KeyTree::Node(kids.push(s.tree())),
            None => KeyTree::Node(kids),
        }
    }

    open spec fn same(self, o: Self) -> bool {
        let WeightSourceData { node, tensors, dtype, codec, scales } = self;
        let WeightSourceData {
            node: o_node,
            tensors: o_tensors,
            dtype: o_dtype,
            codec: o_codec,
            scales: o_scales,
        } = o;
        &&& node.same(o_node)
        &&& same_tensors(tensors, o_tensors)
        &&& dtype.same(o_dtype)
        &&& codec.same(o_codec)
        &&& scales.same(o_scales)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.node, b.node);
        reveal(same_tensors);
        lemma_kid(x, y, 1, Names(&a.tensors), Names(&b.tensors));
        lemma_kid(x, y, 2, Shapes(&a.tensors), Shapes(&b.tensors));
        lemma_kid(x, y, 3, a.dtype, b.dtype);
        lemma_kid(x, y, 4, a.codec, b.codec);
        assert(x.len() == y.len());
        if let (Some(s), Some(o)) = (a.scales, b.scales) {
            lemma_kid(x, y, 5, s, o);
        }
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let WeightSourceData { node, tensors, dtype, codec, scales } = self;
        let k = open_node(out);
        let k = put_kid(out, node, Ghost(start), k);
        let k = put_kid(out, &Names(tensors), Ghost(start), k);
        let k = put_kid(out, &Shapes(tensors), Ghost(start), k);
        let k = put_kid(out, dtype, Ghost(start), k);
        let k = put_kid(out, codec, Ghost(start), k);
        let k = match scales {
            Some(s) => put_kid(out, s, Ghost(start), k),
            None => k,
        };
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// A leaf codec: a node of its fields in declaration order.
impl TreeEncoded for LeafCodecData {
    closed spec fn tree(self) -> KeyTree {
        let LeafCodecData { node, codec } = self;
        KeyTree::Node(seq![node.tree(), codec.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let LeafCodecData { node, codec } = self;
        let LeafCodecData { node: o_node, codec: o_codec } = o;
        &&& node.same(o_node)
        &&& codec.same(o_codec)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.node, b.node);
        lemma_kid(x, y, 1, a.codec, b.codec);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let LeafCodecData { node, codec } = self;
        let k = open_node(out);
        let k = put_kid(out, node, Ghost(start), k);
        let k = put_kid(out, codec, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

/// The model: a node of its fields in declaration order.
impl TreeEncoded for ModelData {
    closed spec fn tree(self) -> KeyTree {
        let ModelData { graph, ops, decode, weights, leaves } = self;
        KeyTree::Node(seq![graph.tree(), ops.tree(), decode.tree(), weights.tree(), leaves.tree()])
    }

    open spec fn same(self, o: Self) -> bool {
        let ModelData { graph, ops, decode, weights, leaves } = self;
        let ModelData {
            graph: o_graph,
            ops: o_ops,
            decode: o_decode,
            weights: o_weights,
            leaves: o_leaves,
        } = o;
        &&& graph.same(o_graph)
        &&& ops.same(o_ops)
        &&& decode.same(o_decode)
        &&& weights.same(o_weights)
        &&& leaves.same(o_leaves)
    }

    proof fn lemma_same(a: Self, b: Self) {
        let (x, y) = (a.tree()->Node_0, b.tree()->Node_0);
        lemma_kid(x, y, 0, a.graph, b.graph);
        lemma_kid(x, y, 1, a.ops, b.ops);
        lemma_kid(x, y, 2, a.decode, b.decode);
        lemma_kid(x, y, 3, a.weights, b.weights);
        lemma_kid(x, y, 4, a.leaves, b.leaves);
    }

    fn put(&self, out: &mut Vec<Tok>) {
        let ghost start = out@;
        let ModelData { graph, ops, decode, weights, leaves } = self;
        let k = open_node(out);
        let k = put_kid(out, graph, Ghost(start), k);
        let k = put_kid(out, ops, Ghost(start), k);
        let k = put_kid(out, decode, Ghost(start), k);
        let k = put_kid(out, weights, Ghost(start), k);
        let k = put_kid(out, leaves, Ghost(start), k);
        close_node(out, Ghost(start), k);
        assert(k@ =~= self.tree()->Node_0);
    }
}

} // verus!
