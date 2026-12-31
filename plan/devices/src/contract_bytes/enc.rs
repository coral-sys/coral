//! Trees and their tokens (`enc`), the proof that the tokens are prefix-free, and the writers of
//! leaves, index leaves and node markers.
use super::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Trees and their tokens
/// A leaf holds a `u64`; an index leaf holds a plan-local number of some kind (a buffer, a
/// parameter, a graph node, a device, a rank, an op, a codec, a kernel or a communicator), which
/// the normal form renames; a node lists its children.
pub enum KeyTree {
    /// A leaf: one integer.
    Number(u64),
    /// An index leaf: its kind (`K_*`) and the plan-local number.
    Index(u64, u64),
    /// A position leaf: a buffer's plan-local number, the width of the position's unit in bytes (1
    /// for a byte offset, a word's width for a word index) and the position's constant (an `i64`'s
    /// bits). The normal form moves it by the buffer's shift.
    Position(u64, u64, u64),
    /// A node: its children, in order.
    Node(Seq<KeyTree>),
}

/// One token of a tree: a leaf, an index leaf, a position leaf, or a node's start or end marker.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tok {
    /// A leaf.
    Leaf(u64),
    /// An index leaf: kind and number.
    Index(u64, u64),
    /// A position leaf: buffer, unit width and constant.
    Position(u64, u64, u64),
    /// A node starts.
    Open,
    /// A node ends.
    Close,
}

/// The tokens of a tree: the one token of a leaf of any kind, or `Open`, the children's tokens,
/// `Close`.
#[verifier::opaque]
pub open spec fn enc(t: KeyTree) -> Seq<Tok>
    decreases t, 0nat,
{
    match t {
        KeyTree::Number(x) => seq![Tok::Leaf(x)],
        KeyTree::Index(k, x) => seq![Tok::Index(k, x)],
        KeyTree::Position(b, w, c) => seq![Tok::Position(b, w, c)],
        KeyTree::Node(ts) => seq![Tok::Open] + enc_from(ts, 0) + seq![Tok::Close],
    }
}

/// The tokens of the children `ts[i..]`, in order.
#[verifier::opaque]
pub open spec fn enc_from(ts: Seq<KeyTree>, i: nat) -> Seq<Tok>
    decreases ts, ts.len() - i,
{
    if i >= ts.len() {
        Seq::empty()
    } else {
        enc(ts[i as int]) + enc_from(ts, i + 1)
    }
}

// ---------------------------------------------------------------- The tokens are prefix-free
/// One step of `enc` on a leaf.
pub proof fn lemma_enc_leaf(x: u64)
    ensures
        enc(KeyTree::Number(x)) == seq![Tok::Leaf(x)],
{
    reveal_with_fuel(enc, 1);
    reveal_with_fuel(enc_from, 1);
}

/// One step of `enc` on an index leaf.
pub proof fn lemma_enc_index(k: u64, x: u64)
    ensures
        enc(KeyTree::Index(k, x)) == seq![Tok::Index(k, x)],
{
    reveal_with_fuel(enc, 1);
    reveal_with_fuel(enc_from, 1);
}

/// One step of `enc` on a position leaf.
pub proof fn lemma_enc_pos(b: u64, w: u64, c: u64)
    ensures
        enc(KeyTree::Position(b, w, c)) == seq![Tok::Position(b, w, c)],
{
    reveal_with_fuel(enc, 1);
    reveal_with_fuel(enc_from, 1);
}

/// One step of `enc` on a node.
pub proof fn lemma_enc_node(ts: Seq<KeyTree>)
    ensures
        enc(KeyTree::Node(ts)) == seq![Tok::Open] + enc_from(ts, 0) + seq![Tok::Close],
{
    reveal_with_fuel(enc, 1);
    reveal_with_fuel(enc_from, 1);
}

/// One step of `enc_from`.
pub proof fn lemma_from_unfold(ts: Seq<KeyTree>, i: nat)
    ensures
        i < ts.len() ==> enc_from(ts, i) == enc(ts[i as int]) + enc_from(ts, i + 1),
        i >= ts.len() ==> enc_from(ts, i) == Seq::<Tok>::empty(),
{
    reveal_with_fuel(enc, 1);
    reveal_with_fuel(enc_from, 1);
}

/// A tree's tokens start with its kind, never the end marker.
pub(super) proof fn lemma_first(t: KeyTree)
    ensures
        enc(t).len() >= 1,
        enc(t)[0] != Tok::Close,
{
    match t {
        KeyTree::Number(x) => lemma_enc_leaf(x),
        KeyTree::Index(k, x) => lemma_enc_index(k, x),
        KeyTree::Position(b, w, c) => lemma_enc_pos(b, w, c),
        KeyTree::Node(ts) => lemma_enc_node(ts),
    }
}

/// **Prefix-free**: if a tree's tokens followed by `s1` equal another tree's tokens followed by
/// `s2`, the trees are equal and so are the rests.
pub proof fn lemma_enc_prefix(t1: KeyTree, t2: KeyTree, s1: Seq<Tok>, s2: Seq<Tok>)
    requires
        enc(t1) + s1 == enc(t2) + s2,
    ensures
        t1 == t2,
        s1 == s2,
    decreases t1, 2nat,
{
    match t1 {
        KeyTree::Node(_) => lemma_prefix_node(t1, t2, s1, s2),
        _ => lemma_prefix_leaf(t1, t2, s1, s2),
    }
}

/// The two trees' first tokens agree.
pub(super) proof fn lemma_first_agree(t1: KeyTree, t2: KeyTree, s1: Seq<Tok>, s2: Seq<Tok>)
    requires
        enc(t1) + s1 == enc(t2) + s2,
    ensures
        enc(t1)[0] == enc(t2)[0],
        enc(t1).len() >= 1,
        enc(t2).len() >= 1,
{
    lemma_first(t1);
    lemma_first(t2);
    let b = enc(t1) + s1;
    assert(b[0] == enc(t1)[0]);
    assert(b[0] == enc(t2)[0]);
}

/// `lemma_enc_prefix` when the first tree is a leaf of any kind.
pub(super) proof fn lemma_prefix_leaf(t1: KeyTree, t2: KeyTree, s1: Seq<Tok>, s2: Seq<Tok>)
    requires
        !(t1 is Node),
        enc(t1) + s1 == enc(t2) + s2,
    ensures
        t1 == t2,
        s1 == s2,
{
    lemma_first_agree(t1, t2, s1, s2);
    let b = enc(t1) + s1;
    match t1 {
        KeyTree::Number(x) => lemma_enc_leaf(x),
        KeyTree::Index(k, x) => lemma_enc_index(k, x),
        KeyTree::Position(b, w, c) => lemma_enc_pos(b, w, c),
        KeyTree::Node(_) => {},
    }
    match t2 {
        KeyTree::Number(y) => lemma_enc_leaf(y),
        KeyTree::Index(k, y) => lemma_enc_index(k, y),
        KeyTree::Position(b, w, y) => lemma_enc_pos(b, w, y),
        KeyTree::Node(ts) => lemma_enc_node(ts),
    }
    assert(s1 =~= b.subrange(1, b.len() as int));
    assert(s2 =~= b.subrange(1, b.len() as int));
}

/// `lemma_enc_prefix` when the first tree is a node.
pub(super) proof fn lemma_prefix_node(t1: KeyTree, t2: KeyTree, s1: Seq<Tok>, s2: Seq<Tok>)
    requires
        t1 is Node,
        enc(t1) + s1 == enc(t2) + s2,
    ensures
        t1 == t2,
        s1 == s2,
    decreases t1, 1nat,
{
    let ts1 = t1->Node_0;
    lemma_first_agree(t1, t2, s1, s2);
    lemma_enc_node(ts1);
    match t2 {
        KeyTree::Number(y) => lemma_enc_leaf(y),
        KeyTree::Index(k, y) => lemma_enc_index(k, y),
        KeyTree::Position(b, w, y) => lemma_enc_pos(b, w, y),
        KeyTree::Node(ts2) => {
            lemma_node_rest(ts1, ts2, s1, s2);
            lemma_from_prefix(ts1, 0, ts2, 0, s1, s2);
            assert(ts1 =~= ts1.subrange(0, ts1.len() as int));
            assert(ts2 =~= ts2.subrange(0, ts2.len() as int));
        },
    }
}

/// Two nodes' tokens with rests: dropping both start markers leaves the children's tokens, the end
/// marker and the rest.
pub(super) proof fn lemma_node_rest(
    ts1: Seq<KeyTree>,
    ts2: Seq<KeyTree>,
    s1: Seq<Tok>,
    s2: Seq<Tok>,
)
    requires
        enc(KeyTree::Node(ts1)) + s1 == enc(KeyTree::Node(ts2)) + s2,
    ensures
        enc_from(ts1, 0) + (seq![Tok::Close] + s1) == enc_from(ts2, 0) + (seq![Tok::Close] + s2),
{
    lemma_enc_node(ts1);
    lemma_enc_node(ts2);
    let b = enc(KeyTree::Node(ts1)) + s1;
    assert(enc_from(ts1, 0) + (seq![Tok::Close] + s1) =~= b.subrange(1, b.len() as int));
    assert(enc_from(ts2, 0) + (seq![Tok::Close] + s2) =~= b.subrange(1, b.len() as int));
}

/// Children lists: equal tokens up to the end marker mean equal remaining children and equal rests.
pub(super) proof fn lemma_from_prefix(
    ts1: Seq<KeyTree>,
    i: nat,
    ts2: Seq<KeyTree>,
    j: nat,
    s1: Seq<Tok>,
    s2: Seq<Tok>,
)
    requires
        i <= ts1.len(),
        j <= ts2.len(),
        enc_from(ts1, i) + (seq![Tok::Close] + s1) == enc_from(ts2, j) + (seq![Tok::Close] + s2),
    ensures
        ts1.subrange(i as int, ts1.len() as int) == ts2.subrange(j as int, ts2.len() as int),
        s1 == s2,
    decreases ts1, ts1.len() - i,
{
    if i == ts1.len() {
        lemma_from_unfold(ts1, i);
        assert(enc_from(ts1, i) + (seq![Tok::Close] + s1) =~= seq![Tok::Close] + s1);
        lemma_from_end(ts2, j, s2, s1);
        assert(ts1.subrange(i as int, ts1.len() as int) =~= Seq::<KeyTree>::empty());
        assert(ts2.subrange(j as int, ts2.len() as int) =~= Seq::<KeyTree>::empty());
    } else if j == ts2.len() {
        lemma_from_unfold(ts2, j);
        assert(enc_from(ts2, j) + (seq![Tok::Close] + s2) =~= seq![Tok::Close] + s2);
        lemma_from_end(ts1, i, s1, s2);
    } else {
        lemma_from_unfold(ts1, i);
        lemma_from_unfold(ts2, j);
        let a = enc_from(ts1, i) + (seq![Tok::Close] + s1);
        let r1 = enc_from(ts1, i + 1) + (seq![Tok::Close] + s1);
        let r2 = enc_from(ts2, j + 1) + (seq![Tok::Close] + s2);
        assert(a =~= enc(ts1[i as int]) + r1);
        assert(a =~= enc(ts2[j as int]) + r2);
        lemma_enc_prefix(ts1[i as int], ts2[j as int], r1, r2);
        lemma_from_prefix(ts1, i + 1, ts2, j + 1, s1, s2);
        assert(ts1.subrange(i as int, ts1.len() as int) =~= seq![ts1[i as int]] + ts1.subrange(
            (i + 1) as int,
            ts1.len() as int,
        ));
        assert(ts2.subrange(j as int, ts2.len() as int) =~= seq![ts2[j as int]] + ts2.subrange(
            (j + 1) as int,
            ts2.len() as int,
        ));
    }
}

/// No child starts with the end marker: when the tokens of some children and their end marker start
/// with an end marker, there are no children.
pub(super) proof fn lemma_from_end(ts: Seq<KeyTree>, j: nat, s: Seq<Tok>, r: Seq<Tok>)
    requires
        j <= ts.len(),
        enc_from(ts, j) + (seq![Tok::Close] + s) == seq![Tok::Close] + r,
    ensures
        j == ts.len(),
        s == r,
{
    lemma_from_unfold(ts, j);
    let a = seq![Tok::Close] + r;
    if j < ts.len() {
        lemma_first(ts[j as int]);
        assert(a =~= enc(ts[j as int]) + (enc_from(ts, j + 1) + (seq![Tok::Close] + s)));
        assert(a[0] == Tok::Close);
    }
    assert(a =~= seq![Tok::Close] + s);
    assert(s =~= a.subrange(1, a.len() as int));
    assert(r =~= a.subrange(1, a.len() as int));
}

/// Appending a child appends its tokens.
pub(super) proof fn lemma_from_push(ts: Seq<KeyTree>, x: KeyTree, i: nat)
    requires
        i <= ts.len(),
    ensures
        enc_from(ts.push(x), i) == enc_from(ts, i) + enc(x),
    decreases ts.len() - i,
{
    lemma_from_unfold(ts.push(x), i);
    lemma_from_unfold(ts.push(x), i + 1);
    lemma_from_unfold(ts, i);
    let p = ts.push(x);
    if i == ts.len() {
        assert(enc_from(p, i + 1) == Seq::<Tok>::empty());
        assert(enc_from(p, i) =~= enc(x));
        assert(enc_from(ts, i) == Seq::<Tok>::empty());
        assert(enc_from(ts, i) + enc(x) =~= enc(x));
    } else {
        lemma_from_push(ts, x, i + 1);
        assert(p[i as int] == ts[i as int]);
        assert(enc_from(p, i) =~= enc(ts[i as int]) + enc_from(p, i + 1));
        assert(enc_from(ts, i) =~= enc(ts[i as int]) + enc_from(ts, i + 1));
    }
}

/// A node's tokens: `Open`, its children's tokens, `Close` (stated for a node built child by
/// child).
pub(super) proof fn lemma_node_push(ts: Seq<KeyTree>, x: KeyTree)
    ensures
        enc(KeyTree::Node(ts.push(x))) == seq![Tok::Open] + (enc_from(ts, 0) + enc(x)) + seq![
            Tok::Close,
        ],
{
    lemma_enc_node(ts.push(x));
    lemma_from_push(ts, x, 0);
}

// ---------------------------------------------------------------- Writers for leaves and node
// markers
pub(crate) fn put_leaf(out: &mut Vec<Tok>, x: u64)
    ensures
        final(out)@ == old(out)@ + enc(KeyTree::Number(x)),
{
    proof {
        lemma_enc_leaf(x);
    }
    out.push(Tok::Leaf(x));
}

/// Writes an index leaf of kind `k`.
pub(super) fn put_index(out: &mut Vec<Tok>, k: u64, x: u64)
    ensures
        final(out)@ == old(out)@ + enc(KeyTree::Index(k, x)),
{
    proof {
        lemma_enc_index(k, x);
    }
    out.push(Tok::Index(k, x));
}

/// Writes a position leaf of buffer `b`, unit width `w`.
pub(super) fn put_pos(out: &mut Vec<Tok>, b: u64, w: u64, c: u64)
    ensures
        final(out)@ == old(out)@ + enc(KeyTree::Position(b, w, c)),
{
    proof {
        lemma_enc_pos(b, w, c);
    }
    out.push(Tok::Position(b, w, c));
}

pub(crate) fn put_open(out: &mut Vec<Tok>)
    ensures
        final(out)@ == old(out)@ + seq![Tok::Open],
{
    out.push(Tok::Open);
}

pub(crate) fn put_close(out: &mut Vec<Tok>)
    ensures
        final(out)@ == old(out)@ + seq![Tok::Close],
{
    out.push(Tok::Close);
}

/// A node of children written one after another: `open`, then each child, then `close` give the
/// node's tokens.
pub(crate) proof fn lemma_node_bytes(start: Seq<Tok>, ts: Seq<KeyTree>, body: Seq<Tok>)
    requires
        body == enc_from(ts, 0),
    ensures
        start + seq![Tok::Open] + body + seq![Tok::Close] == start + enc(KeyTree::Node(ts)),
{
    lemma_enc_node(ts);
    assert(start + seq![Tok::Open] + body + seq![Tok::Close] =~= start + enc(KeyTree::Node(ts)));
}

/// One more child written after an open node: its tokens extend the children's tokens.
pub(crate) proof fn lemma_push_step(
    start: Seq<Tok>,
    acc: Seq<KeyTree>,
    t: KeyTree,
    before: Seq<Tok>,
    after: Seq<Tok>,
)
    requires
        before == start + seq![Tok::Open] + enc_from(acc, 0),
        after == before + enc(t),
    ensures
        after == start + seq![Tok::Open] + enc_from(acc.push(t), 0),
{
    lemma_from_push(acc, t, 0);
    assert(after =~= start + seq![Tok::Open] + enc_from(acc.push(t), 0));
}

/// An open node with no children yet.
pub(crate) proof fn lemma_open(start: Seq<Tok>, now: Seq<Tok>)
    requires
        now == start + seq![Tok::Open],
    ensures
        now == start + seq![Tok::Open] + enc_from(Seq::<KeyTree>::empty(), 0),
{
    lemma_from_unfold(Seq::<KeyTree>::empty(), 0);
    assert(enc_from(Seq::<KeyTree>::empty(), 0) == Seq::<Tok>::empty());
    assert(now =~= start + seq![Tok::Open] + enc_from(Seq::<KeyTree>::empty(), 0));
}

/// The children's tokens of a node with listed children, child by child.
pub(super) proof fn lemma_from_lit(ts: Seq<KeyTree>, k: nat)
    requires
        k <= ts.len(),
    ensures
        enc_from(ts.subrange(0, k as int), 0) + enc_from(ts, k) == enc_from(ts, 0),
    decreases k,
{
    lemma_from_unfold(ts, (k - 1) as nat);
    if k > 0 {
        lemma_from_lit(ts, (k - 1) as nat);
        let pre = ts.subrange(0, k - 1);
        lemma_from_push(pre, ts[k - 1], 0);
        assert(ts.subrange(0, k as int) =~= pre.push(ts[k - 1]));
        assert(enc_from(ts, (k - 1) as nat) =~= enc(ts[k - 1]) + enc_from(ts, k));
    } else {
        assert(ts.subrange(0, 0) =~= Seq::<KeyTree>::empty());
        lemma_from_unfold(Seq::<KeyTree>::empty(), 0);
    }
}

/// A node with no children.
pub proof fn lemma_empty_node(start: Seq<Tok>, out: Seq<Tok>)
    requires
        out == start + seq![Tok::Open] + seq![Tok::Close],
    ensures
        out == start + enc(KeyTree::Node(Seq::<KeyTree>::empty())),
{
    let ts = Seq::<KeyTree>::empty();
    lemma_enc_node(ts);
    lemma_from_unfold(ts, 0);
    assert(out =~= start + enc(KeyTree::Node(ts)));
}

/// A node of 1 children written one after another.
pub proof fn lemma_node1(start: Seq<Tok>, t0: KeyTree, out: Seq<Tok>)
    requires
        out == start + seq![Tok::Open] + enc(t0) + seq![Tok::Close],
    ensures
        out == start + enc(KeyTree::Node(seq![t0])),
{
    let o0 = start + seq![Tok::Open];
    lemma_open(start, o0);
    let a0 = Seq::<KeyTree>::empty();
    let o1 = o0 + enc(t0);
    lemma_push_step(start, a0, t0, o0, o1);
    let a1 = a0.push(t0);
    lemma_node_bytes(start, a1, enc_from(a1, 0));
    assert(a1 =~= seq![t0]);
    assert(out =~= o1 + seq![Tok::Close]);
}

/// A node of 2 children written one after another.
pub proof fn lemma_node2(start: Seq<Tok>, t0: KeyTree, t1: KeyTree, out: Seq<Tok>)
    requires
        out == start + seq![Tok::Open] + enc(t0) + enc(t1) + seq![Tok::Close],
    ensures
        out == start + enc(KeyTree::Node(seq![t0, t1])),
{
    let o0 = start + seq![Tok::Open];
    lemma_open(start, o0);
    let a0 = Seq::<KeyTree>::empty();
    let o1 = o0 + enc(t0);
    lemma_push_step(start, a0, t0, o0, o1);
    let a1 = a0.push(t0);
    let o2 = o1 + enc(t1);
    lemma_push_step(start, a1, t1, o1, o2);
    let a2 = a1.push(t1);
    lemma_node_bytes(start, a2, enc_from(a2, 0));
    assert(a2 =~= seq![t0, t1]);
    assert(out =~= o2 + seq![Tok::Close]);
}

/// A node of 3 children written one after another.
pub proof fn lemma_node3(start: Seq<Tok>, t0: KeyTree, t1: KeyTree, t2: KeyTree, out: Seq<Tok>)
    requires
        out == start + seq![Tok::Open] + enc(t0) + enc(t1) + enc(t2) + seq![Tok::Close],
    ensures
        out == start + enc(KeyTree::Node(seq![t0, t1, t2])),
{
    let o0 = start + seq![Tok::Open];
    lemma_open(start, o0);
    let a0 = Seq::<KeyTree>::empty();
    let o1 = o0 + enc(t0);
    lemma_push_step(start, a0, t0, o0, o1);
    let a1 = a0.push(t0);
    let o2 = o1 + enc(t1);
    lemma_push_step(start, a1, t1, o1, o2);
    let a2 = a1.push(t1);
    let o3 = o2 + enc(t2);
    lemma_push_step(start, a2, t2, o2, o3);
    let a3 = a2.push(t2);
    lemma_node_bytes(start, a3, enc_from(a3, 0));
    assert(a3 =~= seq![t0, t1, t2]);
    assert(out =~= o3 + seq![Tok::Close]);
}

/// A node of 4 children written one after another.
pub proof fn lemma_node4(
    start: Seq<Tok>,
    t0: KeyTree,
    t1: KeyTree,
    t2: KeyTree,
    t3: KeyTree,
    out: Seq<Tok>,
)
    requires
        out == start + seq![Tok::Open] + enc(t0) + enc(t1) + enc(t2) + enc(t3) + seq![Tok::Close],
    ensures
        out == start + enc(KeyTree::Node(seq![t0, t1, t2, t3])),
{
    let o0 = start + seq![Tok::Open];
    lemma_open(start, o0);
    let a0 = Seq::<KeyTree>::empty();
    let o1 = o0 + enc(t0);
    lemma_push_step(start, a0, t0, o0, o1);
    let a1 = a0.push(t0);
    let o2 = o1 + enc(t1);
    lemma_push_step(start, a1, t1, o1, o2);
    let a2 = a1.push(t1);
    let o3 = o2 + enc(t2);
    lemma_push_step(start, a2, t2, o2, o3);
    let a3 = a2.push(t2);
    let o4 = o3 + enc(t3);
    lemma_push_step(start, a3, t3, o3, o4);
    let a4 = a3.push(t3);
    lemma_node_bytes(start, a4, enc_from(a4, 0));
    assert(a4 =~= seq![t0, t1, t2, t3]);
    assert(out =~= o4 + seq![Tok::Close]);
}

/// A node of 5 children written one after another.
pub proof fn lemma_node5(
    start: Seq<Tok>,
    t0: KeyTree,
    t1: KeyTree,
    t2: KeyTree,
    t3: KeyTree,
    t4: KeyTree,
    out: Seq<Tok>,
)
    requires
        out == start + seq![Tok::Open] + enc(t0) + enc(t1) + enc(t2) + enc(t3) + enc(t4) + seq![
            Tok::Close,
        ],
    ensures
        out == start + enc(KeyTree::Node(seq![t0, t1, t2, t3, t4])),
{
    let o0 = start + seq![Tok::Open];
    lemma_open(start, o0);
    let a0 = Seq::<KeyTree>::empty();
    let o1 = o0 + enc(t0);
    lemma_push_step(start, a0, t0, o0, o1);
    let a1 = a0.push(t0);
    let o2 = o1 + enc(t1);
    lemma_push_step(start, a1, t1, o1, o2);
    let a2 = a1.push(t1);
    let o3 = o2 + enc(t2);
    lemma_push_step(start, a2, t2, o2, o3);
    let a3 = a2.push(t2);
    let o4 = o3 + enc(t3);
    lemma_push_step(start, a3, t3, o3, o4);
    let a4 = a3.push(t3);
    let o5 = o4 + enc(t4);
    lemma_push_step(start, a4, t4, o4, o5);
    let a5 = a4.push(t4);
    lemma_node_bytes(start, a5, enc_from(a5, 0));
    assert(a5 =~= seq![t0, t1, t2, t3, t4]);
    assert(out =~= o5 + seq![Tok::Close]);
}

} // verus!
