//! A contract's key bytes: the normal tree (`normal_tree`) of a contract in a plan, its tokens
//! written as bytes (`key_spec`), and the proof that equal key bytes give equal normal trees
//! (`lemma_key_bytes_differ`). The only byte reasoning of the key is here, and the one function
//! that builds them (`key_bytes`).
//!
//! The bytes say what is computed, not on which card: a device enters only as a renumbered index
//! (which buffers share a device, and which device a launch runs on), never as its backend.
use super::normal::*;
use super::*;
use super::contract::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;
use vstd::string::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- The normal tree
/// The tree of an id's characters.
pub closed spec fn chars_tree(s: Seq<char>) -> KeyTree {
    KeyTree::Node(s.map_values(|c: char| KeyTree::Number(c as u32 as u64)))
}

/// A character is given by its number.
proof fn lemma_char(a: char, b: char)
    requires
        a as u32 as u64 == b as u32 as u64,
    ensures
        a == b,
{
}

/// Equal trees of characters come from the same characters.
pub proof fn lemma_chars_tree(a: Seq<char>, b: Seq<char>)
    requires
        chars_tree(a) == chars_tree(b),
    ensures
        a == b,
{
    let x = a.map_values(|c: char| KeyTree::Number(c as u32 as u64));
    let y = b.map_values(|c: char| KeyTree::Number(c as u32 as u64));
    assert(x == y);
    assert(x.len() == a.len() && y.len() == b.len());
    assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
        assert(x[i] == y[i]);
        lemma_char(a[i], b[i]);
    }
    assert(a =~= b);
}

/// The tree of a row's words.
pub closed spec fn words_tree(w: Seq<u64>) -> KeyTree {
    KeyTree::Node(w.map_values(|x: u64| KeyTree::Number(x)))
}

/// The tree of a listed key: an op or codec spec as its kind, id and words; any other key as an
/// empty node.
pub closed spec fn key_tree(q: Key) -> KeyTree {
    match q {
        Key::Spec(k, id, w) => KeyTree::Node(
            seq![KeyTree::Number(k), chars_tree(id), words_tree(w)],
        ),
        _ => KeyTree::Node(Seq::empty()),
    }
}

/// The rows of the list, in list order.
pub closed spec fn rows_tree(ks: Seq<Key>) -> KeyTree {
    KeyTree::Node(ks.map_values(|q: Key| key_tree(q)))
}

/// The device buffer `b` of plan `p` lives on.
pub closed spec fn buffer_device(d: DeploymentData, p: u64, b: u64) -> u64 {
    let f = d.plans@[p as int].frame;
    f.allocs@[f.buffers@[b as int].alloc as int].device
}

/// A listed key's device leaf: a buffer's device as a device index leaf; any other key as a
/// plain 0.
pub closed spec fn dev_leaf(d: DeploymentData, p: u64, q: Key) -> KeyTree {
    match q {
        Key::Num(k, b) => if k == K_BUFFER {
            KeyTree::Index(K_DEVICE, buffer_device(d, p, b))
        } else {
            KeyTree::Number(0)
        },
        _ => KeyTree::Number(0),
    }
}

/// The listed buffers' devices, in list order.
pub closed spec fn dev_tree(d: DeploymentData, p: u64, ks: Seq<Key>) -> KeyTree {
    KeyTree::Node(ks.map_values(|q: Key| dev_leaf(d, p, q)))
}

/// The list after the contract's tokens.
pub closed spec fn numbering_from_contract(pol: PolicyData, c: ContractData) -> Seq<Key> {
    fold(pol, Seq::empty(), enc(tree_contract(c)))
}

/// The list after contract `c`'s tokens (`numbering_from_contract`), as (kind, number) pairs.
/// `None` when a token names no row of the policy (an op or a codec), or a position of another
/// width than a byte or a word.
pub fn find_contract_numbering(pol: &PolicyData, c: &ContractData) -> (r: Option<Vec<(u64, u64)>>)
    ensures
        r matches Some(v) ==> keys_of(*pol, v@) == numbering_from_contract(*pol, *c),
        r is None ==> !toks_ok(*pol, enc(tree_contract(*c))),
{
    let toks = contract_tokens(c);
    let mut list: Vec<(u64, u64)> = Vec::new();
    proof {
        lemma_no_keys(*pol);
    }
    if grow_all(pol, &mut list, &toks) {
        Some(list)
    } else {
        None
    }
}

/// The buffers' device tree of contract `c` in plan `p`.
pub closed spec fn devs(d: DeploymentData, p: u64, c: ContractData) -> KeyTree {
    dev_tree(d, p, numbering_from_contract(d.policy, c))
}

/// **The renumbering list** of contract `c` in plan `p`: after the contract's tokens, then its
/// buffers' devices.
pub closed spec fn list(d: DeploymentData, p: u64, c: ContractData) -> Seq<Key> {
    fold(d.policy, numbering_from_contract(d.policy, c), enc(devs(d, p, c)))
}

/// Each buffer's least place over contract `c`'s positions (its byte offsets and word indices, in
/// bytes).
pub closed spec fn places(c: ContractData) -> Seq<(u64, int)> {
    mins(enc(tree_contract(c)))
}

/// **The normal tree of contract `c` in plan `p`**: the contract and its buffers' devices
/// renumbered, every position moved by its buffer's shift (a multiple of [`ALIGN`], so a buffer's
/// start counts only modulo it), then the rows. A buffer whose least place is in [0, [`ALIGN`]) has
/// shift 0 and keeps its positions; a negative least place gives a negative shift and moves them.
pub closed spec fn normal_tree(d: DeploymentData, p: u64, c: ContractData) -> KeyTree {
    let r = list(d, p, c);
    let ms = places(c);
    KeyTree::Node(
        seq![
            renumber_tree(d.policy, r, ms, tree_contract(c)),
            renumber_tree(d.policy, r, ms, devs(d, p, c)),
            rows_tree(r),
        ],
    )
}

// ---------------------------------------------------------------- Tokens as bytes
/// The 8 little-endian bytes of `x`.
pub closed spec fn le8(x: u64) -> Seq<u8> {
    seq![
        x as u8,
        (x >> 8u64) as u8,
        (x >> 16u64) as u8,
        (x >> 24u64) as u8,
        (x >> 32u64) as u8,
        (x >> 40u64) as u8,
        (x >> 48u64) as u8,
        (x >> 56u64) as u8,
    ]
}

/// One token's bytes: 0 and the value for a leaf; 3, the kind and the number for an index leaf; 4,
/// the buffer, the width and the constant for a position leaf; 1 and 2 for a node's markers.
pub closed spec fn tok_bytes(t: Tok) -> Seq<u8> {
    match t {
        Tok::Leaf(x) => seq![0u8] + le8(x),
        Tok::Index(k, x) => seq![3u8] + le8(k) + le8(x),
        Tok::Position(b, w, c) => seq![4u8] + le8(b) + le8(w) + le8(c),
        Tok::Open => seq![1u8],
        Tok::Close => seq![2u8],
    }
}

/// The bytes of a token sequence.
pub closed spec fn flat(ts: Seq<Tok>) -> Seq<u8>
    decreases ts.len(),
{
    if ts.len() == 0 {
        Seq::empty()
    } else {
        flat(ts.drop_last()) + tok_bytes(ts.last())
    }
}

/// The bytes of a tree: its tokens', in order.
pub closed spec fn tree_bytes(t: KeyTree) -> Seq<u8> {
    flat(enc(t))
}

/// **The key bytes** for contract `c` in plan `p`.
pub closed spec fn key_spec(d: DeploymentData, p: u64, c: ContractData) -> Seq<u8> {
    flat(enc(normal_tree(d, p, c)))
}

proof fn lemma_le8(x: u64, y: u64)
    requires
        le8(x) == le8(y),
    ensures
        x == y,
{
    assert(le8(x)[0] == le8(y)[0]);
    assert(le8(x)[1] == le8(y)[1]);
    assert(le8(x)[2] == le8(y)[2]);
    assert(le8(x)[3] == le8(y)[3]);
    assert(le8(x)[4] == le8(y)[4]);
    assert(le8(x)[5] == le8(y)[5]);
    assert(le8(x)[6] == le8(y)[6]);
    assert(le8(x)[7] == le8(y)[7]);
    assert(x as u8 == y as u8 && (x >> 8u64) as u8 == (y >> 8u64) as u8 && (x >> 16u64) as u8 == (y
        >> 16u64) as u8 && (x >> 24u64) as u8 == (y >> 24u64) as u8 && (x >> 32u64) as u8 == (y
        >> 32u64) as u8 && (x >> 40u64) as u8 == (y >> 40u64) as u8 && (x >> 48u64) as u8 == (y
        >> 48u64) as u8 && (x >> 56u64) as u8 == (y >> 56u64) as u8 ==> x == y) by (bit_vector);
}

/// The bytes of a token followed by a sequence.
proof fn lemma_flat_cons(t: Tok, s: Seq<Tok>)
    ensures
        flat(seq![t] + s) == tok_bytes(t) + flat(s),
    decreases s.len(),
{
    let ts = seq![t] + s;
    if s.len() == 0 {
        assert(ts.drop_last() =~= Seq::<Tok>::empty());
        assert(ts.last() == t);
        assert(flat(Seq::<Tok>::empty()) == Seq::<u8>::empty());
        assert(flat(ts) == flat(ts.drop_last()) + tok_bytes(ts.last()));
        assert(flat(s) == Seq::<u8>::empty());
        assert(flat(ts) =~= tok_bytes(t) + flat(s));
    } else {
        lemma_flat_cons(t, s.drop_last());
        assert(ts.drop_last() =~= seq![t] + s.drop_last());
        assert(ts.last() == s.last());
        assert(flat(ts) == flat(ts.drop_last()) + tok_bytes(ts.last()));
        assert(flat(s) == flat(s.drop_last()) + tok_bytes(s.last()));
        assert(flat(ts) =~= tok_bytes(t) + flat(s));
    }
}

/// A token's first byte names its kind: 0 leaf, 3 index leaf, 4 position leaf, 1 start, 2 end.
proof fn lemma_tok_tag(t: Tok)
    ensures
        tok_bytes(t).len() >= 1,
        t is Leaf <==> tok_bytes(t)[0] == 0u8,
        t is Index <==> tok_bytes(t)[0] == 3u8,
        t is Position <==> tok_bytes(t)[0] == 4u8,
        t is Open <==> tok_bytes(t)[0] == 1u8,
        t is Close <==> tok_bytes(t)[0] == 2u8,
{
}

/// Equal sequences that start with parts of one length have equal parts and equal rests.
proof fn lemma_split(a1: Seq<u8>, a2: Seq<u8>, s1: Seq<u8>, s2: Seq<u8>)
    requires
        a1.len() == a2.len(),
        a1 + s1 == a2 + s2,
    ensures
        a1 == a2,
        s1 == s2,
{
    let b = a1 + s1;
    assert(a1 =~= b.subrange(0, a1.len() as int));
    assert(a2 =~= b.subrange(0, a1.len() as int));
    assert(s1 =~= b.subrange(a1.len() as int, b.len() as int));
    assert(s2 =~= b.subrange(a1.len() as int, b.len() as int));
}

/// Two leaves' bytes, read back.
proof fn lemma_leaf_prefix(x: u64, y: u64, s1: Seq<u8>, s2: Seq<u8>)
    requires
        tok_bytes(Tok::Leaf(x)) + s1 == tok_bytes(Tok::Leaf(y)) + s2,
    ensures
        x == y,
        s1 == s2,
{
    assert(tok_bytes(Tok::Leaf(x)) + s1 =~= seq![0u8] + (le8(x) + s1));
    assert(tok_bytes(Tok::Leaf(y)) + s2 =~= seq![0u8] + (le8(y) + s2));
    lemma_split(seq![0u8], seq![0u8], le8(x) + s1, le8(y) + s2);
    lemma_split(le8(x), le8(y), s1, s2);
    lemma_le8(x, y);
}

/// Eight bytes.
proof fn lemma_le8_len(x: u64)
    ensures
        le8(x).len() == 8,
{
}

/// An index leaf's bytes: the marker and kind, then the number.
proof fn lemma_idx_bytes(k: u64, x: u64, s: Seq<u8>)
    ensures
        tok_bytes(Tok::Index(k, x)) + s == (seq![3u8] + le8(k)) + (le8(x) + s),
{
    hide(le8);
    assert(tok_bytes(Tok::Index(k, x)) + s =~= (seq![3u8] + le8(k)) + (le8(x) + s));
}

/// A position leaf's bytes: the marker and buffer, then the width and the constant.
proof fn lemma_pos_bytes(b: u64, w: u64, c: u64, s: Seq<u8>)
    ensures
        tok_bytes(Tok::Position(b, w, c)) + s == (seq![4u8] + le8(b)) + (le8(w) + (le8(c) + s)),
{
    hide(le8);
    assert(tok_bytes(Tok::Position(b, w, c)) + s =~= (seq![4u8] + le8(b)) + (le8(w) + (le8(c)
        + s)));
}

/// Two position leaves' bytes, read back.
proof fn lemma_pos_prefix(t: Tok, u: Tok, s1: Seq<u8>, s2: Seq<u8>)
    requires
        t is Position,
        u is Position,
        tok_bytes(t) + s1 == tok_bytes(u) + s2,
    ensures
        t == u,
        s1 == s2,
{
    let (b, w, c) = (t->Position_0, t->Position_1, t->Position_2);
    let (b2, w2, c2) = (u->Position_0, u->Position_1, u->Position_2);
    lemma_le8_len(b);
    lemma_le8_len(b2);
    lemma_le8_len(w);
    lemma_le8_len(w2);
    lemma_le8_len(c);
    lemma_le8_len(c2);
    lemma_pos_bytes(b, w, c, s1);
    lemma_pos_bytes(b2, w2, c2, s2);
    lemma_split(
        seq![4u8] + le8(b),
        seq![4u8] + le8(b2),
        le8(w) + (le8(c) + s1),
        le8(w2) + (le8(c2) + s2),
    );
    lemma_split(seq![4u8], seq![4u8], le8(b), le8(b2));
    lemma_split(le8(w), le8(w2), le8(c) + s1, le8(c2) + s2);
    lemma_split(le8(c), le8(c2), s1, s2);
    lemma_le8(b, b2);
    lemma_le8(w, w2);
    lemma_le8(c, c2);
}

/// Two index leaves' bytes, read back.
proof fn lemma_index_prefix(k: u64, x: u64, j: u64, y: u64, s1: Seq<u8>, s2: Seq<u8>)
    requires
        tok_bytes(Tok::Index(k, x)) + s1 == tok_bytes(Tok::Index(j, y)) + s2,
    ensures
        k == j,
        x == y,
        s1 == s2,
{
    lemma_le8_len(k);
    lemma_le8_len(j);
    lemma_le8_len(x);
    lemma_le8_len(y);
    lemma_idx_bytes(k, x, s1);
    lemma_idx_bytes(j, y, s2);
    lemma_split(seq![3u8] + le8(k), seq![3u8] + le8(j), le8(x) + s1, le8(y) + s2);
    lemma_split(seq![3u8], seq![3u8], le8(k), le8(j));
    lemma_split(le8(x), le8(y), s1, s2);
    lemma_le8(k, j);
    lemma_le8(x, y);
}

/// A token followed by bytes starts with the token's first byte.
proof fn lemma_first_byte(t: Tok, s: Seq<u8>)
    ensures
        (tok_bytes(t) + s).len() >= 1,
        (tok_bytes(t) + s)[0] == tok_bytes(t)[0],
{
    lemma_tok_tag(t);
}

/// Two node markers' bytes, read back.
proof fn lemma_marker_prefix(t: Tok, u: Tok, s1: Seq<u8>, s2: Seq<u8>)
    requires
        t is Open || t is Close,
        tok_bytes(t)[0] == tok_bytes(u)[0],
        tok_bytes(t) + s1 == tok_bytes(u) + s2,
    ensures
        t == u,
        s1 == s2,
{
    lemma_tok_tag(t);
    lemma_tok_tag(u);
    let b = tok_bytes(t) + s1;
    assert(s1 =~= b.subrange(1, b.len() as int));
    assert(s2 =~= b.subrange(1, b.len() as int));
}

/// One token's bytes, read back: equal starts give equal tokens and equal rests.
proof fn lemma_tok_prefix(t: Tok, u: Tok, s1: Seq<u8>, s2: Seq<u8>)
    requires
        tok_bytes(t) + s1 == tok_bytes(u) + s2,
    ensures
        t == u,
        s1 == s2,
{
    hide(tok_bytes);
    hide(le8);
    lemma_tok_tag(t);
    lemma_tok_tag(u);
    lemma_first_byte(t, s1);
    lemma_first_byte(u, s2);
    match t {
        Tok::Leaf(x) => lemma_leaf_prefix(x, u->Leaf_0, s1, s2),
        Tok::Index(k, x) => lemma_index_prefix(k, x, u->Index_0, u->Index_1, s1, s2),
        Tok::Position(..) => lemma_pos_prefix(t, u, s1, s2),
        _ => lemma_marker_prefix(t, u, s1, s2),
    }
}

/// Only the empty token sequence has no bytes.
proof fn lemma_flat_len(a: Seq<Tok>)
    ensures
        a.len() == 0 ==> flat(a) == Seq::<u8>::empty(),
        a.len() > 0 ==> flat(a).len() > 0,
{
    if a.len() > 0 {
        lemma_tok_tag(a.last());
    }
}

/// Equal bytes are equal token sequences.
pub proof fn lemma_flat_inj(a: Seq<Tok>, b: Seq<Tok>)
    requires
        flat(a) == flat(b),
    ensures
        a == b,
    decreases a.len(),
{
    lemma_flat_len(a);
    lemma_flat_len(b);
    if a.len() == 0 || b.len() == 0 {
        assert(a =~= b);
    } else {
        lemma_flat_step(a, b);
        lemma_flat_inj(a.drop_first(), b.drop_first());
        assert(a =~= seq![a[0]] + a.drop_first());
        assert(b =~= seq![b[0]] + b.drop_first());
    }
}

/// Equal bytes are equal trees.
pub proof fn lemma_tree_bytes(a: KeyTree, b: KeyTree)
    requires
        tree_bytes(a) == tree_bytes(b),
    ensures
        a == b,
{
    lemma_flat_inj(enc(a), enc(b));
    lemma_enc_prefix(a, b, Seq::empty(), Seq::empty());
}

/// Two non-empty token sequences with equal bytes have equal first tokens and equal rests' bytes.
proof fn lemma_flat_step(a: Seq<Tok>, b: Seq<Tok>)
    requires
        a.len() > 0,
        b.len() > 0,
        flat(a) == flat(b),
    ensures
        a[0] == b[0],
        flat(a.drop_first()) == flat(b.drop_first()),
{
    lemma_flat_cons(a[0], a.drop_first());
    lemma_flat_cons(b[0], b.drop_first());
    assert(a =~= seq![a[0]] + a.drop_first());
    assert(b =~= seq![b[0]] + b.drop_first());
    lemma_tok_prefix(a[0], b[0], flat(a.drop_first()), flat(b.drop_first()));
}

/// **Equal key bytes give equal normal trees**: the renumbered contracts, their buffers' devices
/// and their rows are equal; and each renumbering list holds every key once.
pub proof fn lemma_key_bytes_differ(
    d: DeploymentData,
    p: u64,
    a: ContractData,
    e: DeploymentData,
    q: u64,
    b: ContractData,
)
    requires
        key_spec(d, p, a) == key_spec(e, q, b),
    ensures
        renumber_tree(d.policy, list(d, p, a), places(a), tree_contract(a)) == renumber_tree(
            e.policy,
            list(e, q, b),
            places(b),
            tree_contract(b),
        ),
        renumber_tree(d.policy, list(d, p, a), places(a), devs(d, p, a)) == renumber_tree(
            e.policy,
            list(e, q, b),
            places(b),
            devs(e, q, b),
        ),
        rows_tree(list(d, p, a)) == rows_tree(list(e, q, b)),
        distinct(list(d, p, a)),
        distinct(list(e, q, b)),
{
    let na = normal_tree(d, p, a);
    let nb = normal_tree(e, q, b);
    lemma_flat_inj(enc(na), enc(nb));
    assert(enc(na) + Seq::<Tok>::empty() =~= enc(na));
    assert(enc(nb) + Seq::<Tok>::empty() =~= enc(nb));
    lemma_enc_prefix(na, nb, Seq::empty(), Seq::empty());
    if let (KeyTree::Node(sa), KeyTree::Node(sb)) = (na, nb) {
        assert(sa[0] == sb[0] && sa[1] == sb[1] && sa[2] == sb[2]);
    }
    lemma_list_distinct(d, p, a);
    lemma_list_distinct(e, q, b);
}

/// The renumbering list holds every key once.
pub proof fn lemma_list_distinct(d: DeploymentData, p: u64, c: ContractData)
    ensures
        distinct(list(d, p, c)),
{
    lemma_empty_distinct();
    lemma_fold(d.policy, Seq::empty(), enc(tree_contract(c)));
    lemma_fold(d.policy, numbering_from_contract(d.policy, c), enc(devs(d, p, c)));
}

/// The list after the contract's tokens holds every key once.
pub proof fn lemma_list1_distinct(pol: PolicyData, c: ContractData)
    ensures
        distinct(numbering_from_contract(pol, c)),
{
    lemma_empty_distinct();
    lemma_fold(pol, Seq::empty(), enc(tree_contract(c)));
}

/// The renumbering list starts with the list after the contract's tokens.
pub proof fn lemma_list_starts(d: DeploymentData, p: u64, c: ContractData)
    ensures
        numbering_from_contract(d.policy, c).len() <= list(d, p, c).len(),
        forall|i: int|
            0 <= i < numbering_from_contract(d.policy, c).len() ==> #[trigger] list(d, p, c)[i]
                == numbering_from_contract(d.policy, c)[i],
{
    lemma_fold(d.policy, numbering_from_contract(d.policy, c), enc(devs(d, p, c)));
}

/// Every index leaf of the contract has its key listed: the renumbering is defined on every number
/// the contract uses (with `distinct`, it is a bijection between those numbers and their new ones,
/// kind by kind).
pub proof fn lemma_listed(d: DeploymentData, p: u64, c: ContractData, n: int)
    requires
        0 <= n < enc(tree_contract(c)).len(),
        enc(tree_contract(c))[n] is Index,
        enc(tree_contract(c))[n]->Index_0 < INDEX_KIND_COUNT,
    ensures
        listed(
            list(d, p, c),
            key(d.policy, enc(tree_contract(c))[n]->Index_0, enc(tree_contract(c))[n]->Index_1),
        ),
{
    let ts = enc(tree_contract(c));
    let q = key(d.policy, ts[n]->Index_0, ts[n]->Index_1);
    lemma_fold_lists(d.policy, Seq::empty(), ts, n);
    lemma_listed_keeps(d.policy, numbering_from_contract(d.policy, c), enc(devs(d, p, c)), q);
}

/// A leaf's one token.
pub closed spec fn leaf_tok(t: KeyTree) -> Tok {
    match t {
        KeyTree::Number(x) => Tok::Leaf(x),
        KeyTree::Index(k, x) => Tok::Index(k, x),
        KeyTree::Position(b, w, c) => Tok::Position(b, w, c),
        KeyTree::Node(_) => Tok::Open,
    }
}

/// The children's tokens of a list of leaves from `i` are the leaves' tokens from `i`.
proof fn lemma_leaves_enc(m: Seq<KeyTree>, i: nat)
    requires
        i <= m.len(),
        forall|j: int| 0 <= j < m.len() ==> !(#[trigger] m[j] is Node),
    ensures
        enc_from(m, i) == m.subrange(i as int, m.len() as int).map_values(|t: KeyTree| leaf_tok(t)),
    decreases m.len() - i,
{
    lemma_from_unfold(m, i);
    if i < m.len() {
        lemma_leaves_enc(m, i + 1);
        match m[i as int] {
            KeyTree::Number(x) => lemma_enc_leaf(x),
            KeyTree::Index(k, x) => lemma_enc_index(k, x),
            KeyTree::Position(b, w, c) => lemma_enc_pos(b, w, c),
            KeyTree::Node(_) => {},
        }
        assert(m.subrange(i as int, m.len() as int).map_values(|t: KeyTree| leaf_tok(t)) =~= seq![
            leaf_tok(m[i as int]),
        ] + m.subrange((i + 1) as int, m.len() as int).map_values(|t: KeyTree| leaf_tok(t)));
    } else {
        assert(m.subrange(i as int, m.len() as int).map_values(|t: KeyTree| leaf_tok(t)) =~= Seq::<
            Tok,
        >::empty());
    }
}

/// **The buffers' devices are renumbered too**: for every buffer of the contract, the device it
/// lives on is listed, so two contracts with one normal form keep "these buffers share a device"
/// and "this launch runs where that buffer lives" alike.
pub proof fn lemma_devices_listed(d: DeploymentData, p: u64, c: ContractData, i: int)
    requires
        0 <= i < numbering_from_contract(d.policy, c).len(),
        numbering_from_contract(d.policy, c)[i] is Num,
        numbering_from_contract(d.policy, c)[i]->Num_0 == K_BUFFER,
    ensures
        listed(
            list(d, p, c),
            key(
                d.policy,
                K_DEVICE,
                buffer_device(d, p, numbering_from_contract(d.policy, c)[i]->Num_1),
            ),
        ),
{
    let l1 = numbering_from_contract(d.policy, c);
    let m = l1.map_values(|q: Key| dev_leaf(d, p, q));
    let dev = buffer_device(d, p, l1[i]->Num_1);
    assert forall|j: int| 0 <= j < m.len() implies !(#[trigger] m[j] is Node) by {
        assert(m[j] == dev_leaf(d, p, l1[j]));
    }
    lemma_enc_node(m);
    lemma_leaves_enc(m, 0);
    assert(m.subrange(0, m.len() as int) =~= m);
    let ts = enc(devs(d, p, c));
    assert(ts == seq![Tok::Open] + enc_from(m, 0) + seq![Tok::Close]);
    assert(m[i] == KeyTree::Index(K_DEVICE, dev));
    assert(ts[i + 1] == Tok::Index(K_DEVICE, dev));
    lemma_fold_lists(d.policy, l1, ts, i + 1);
}

// ---------------------------------------------------------------- Writing tokens as bytes
/// Appends the 8 little-endian bytes of `x`.
pub(crate) fn put_le8(out: &mut Vec<u8>, x: u64)
    ensures
        final(out)@ == old(out)@ + le8(x),
{
    out.push(x as u8);
    out.push((x >> 8u64) as u8);
    out.push((x >> 16u64) as u8);
    out.push((x >> 24u64) as u8);
    out.push((x >> 32u64) as u8);
    out.push((x >> 40u64) as u8);
    out.push((x >> 48u64) as u8);
    out.push((x >> 56u64) as u8);
    proof {
        assert(out@ =~= old(out)@ + le8(x));
    }
}

/// Appends one token's bytes.
fn put_tok(out: &mut Vec<u8>, t: Tok)
    ensures
        final(out)@ == old(out)@ + tok_bytes(t),
{
    let ghost start = out@;
    match t {
        Tok::Leaf(x) => {
            out.push(0u8);
            put_le8(out, x);
        },
        Tok::Index(k, x) => {
            out.push(3u8);
            put_le8(out, k);
            put_le8(out, x);
        },
        Tok::Position(b, w, c) => {
            out.push(4u8);
            put_le8(out, b);
            put_le8(out, w);
            put_le8(out, c);
        },
        Tok::Open => out.push(1u8),
        Tok::Close => out.push(2u8),
    }
    proof {
        assert(out@ =~= start + tok_bytes(t));
    }
}

/// The bytes of the tokens `ts`.
pub(super) fn flatten(ts: &Vec<Tok>) -> (b: Vec<u8>)
    ensures
        b@ == flat(ts@),
{
    let mut out: Vec<u8> = Vec::new();
    let mut n: usize = 0;
    while n < ts.len()
        invariant
            n <= ts@.len(),
            out@ == flat(ts@.take(n as int)),
        decreases ts@.len() - n,
    {
        put_tok(&mut out, ts[n]);
        proof {
            let tk = ts@.take(n as int + 1);
            assert(tk.drop_last() =~= ts@.take(n as int));
            assert(tk.last() == ts@[n as int]);
        }
        n += 1;
    }
    proof {
        assert(ts@.take(ts@.len() as int) =~= ts@);
    }
    out
}

/// The bytes of tree `t`, from its tokens.
pub(crate) fn bytes_of_tree(ts: &Vec<Tok>, Ghost(t): Ghost<KeyTree>) -> (b: Vec<u8>)
    requires
        ts@ == enc(t),
    ensures
        b@ == tree_bytes(t),
{
    flatten(ts)
}

// ---------------------------------------------------------------- Building the key
/// The device tokens of the listed buffers of plan `p`; `None` if a buffer is not in the plan's
/// frame.
fn device_tokens(d: &DeploymentData, p: u64, v: &Vec<(u64, u64)>) -> (r: Option<Vec<Tok>>)
    requires
        reps_ok(d.policy, v@),
    ensures
        r matches Some(t) ==> t@ == enc(dev_tree(*d, p, keys_of(d.policy, v@))),
{
    if p >= d.plans.len() as u64 {
        return None;
    }
    let f = &d.plans[p as usize].frame;
    let ghost ks = keys_of(d.policy, v@);
    let ghost m = ks.map_values(|q: Key| dev_leaf(*d, p, q));
    let mut out: Vec<Tok> = Vec::new();
    let ghost start = out@;
    put_open(&mut out);
    proof {
        lemma_from_unfold(m.subrange(0, 0), 0);
        lemma_keys_len(d.policy, v@);
    }
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            p < d.plans@.len(),
            *f == d.plans@[p as int].frame,
            reps_ok(d.policy, v@),
            ks == keys_of(d.policy, v@),
            ks.len() == v@.len(),
            m == ks.map_values(|q: Key| dev_leaf(*d, p, q)),
            out@ == start + seq![Tok::Open] + enc_from(m.subrange(0, i as int), 0),
        decreases v@.len() - i,
    {
        let (k, x) = v[i];
        proof {
            lemma_list_view(d.policy, v@, i as int);
            lemma_key_kinds(d.policy, k, x);
        }
        if k == K_BUFFER {
            if x >= f.buffers.len() as u64 {
                return None;
            }
            let a = f.buffers[x as usize].alloc;
            if a >= f.allocs.len() as u64 {
                return None;
            }
            let dev = f.allocs[a as usize].device;
            put_index(&mut out, K_DEVICE, dev);
            proof {
                assert(m[i as int] == KeyTree::Index(K_DEVICE, dev));
            }
        } else {
            put_leaf(&mut out, 0);
            proof {
                assert(m[i as int] == KeyTree::Number(0));
            }
        }
        proof {
            lemma_from_push(m.subrange(0, i as int), m[i as int], 0);
            assert(m.subrange(0, i + 1) =~= m.subrange(0, i as int).push(m[i as int]));
        }
        i += 1;
    }
    put_close(&mut out);
    proof {
        assert(m.subrange(0, v@.len() as int) =~= m);
        lemma_node_bytes(start, m, enc_from(m, 0));
        assert(out@ =~= enc(KeyTree::Node(m)));
    }
    Some(out)
}

/// Appends the tree of an id's characters.
pub(crate) fn put_chars(out: &mut Vec<Tok>, s: &String)
    ensures
        final(out)@ == old(out)@ + enc(chars_tree(s@)),
{
    let st = s.as_str();
    let n = st.unicode_len();
    let ghost m = s@.map_values(|c: char| KeyTree::Number(c as u32 as u64));
    let ghost start = out@;
    put_open(out);
    proof {
        lemma_from_unfold(m.subrange(0, 0), 0);
    }
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == s@.len(),
            st@ == s@,
            m == s@.map_values(|c: char| KeyTree::Number(c as u32 as u64)),
            out@ == start + seq![Tok::Open] + enc_from(m.subrange(0, i as int), 0),
        decreases n - i,
    {
        let c = st.get_char(i);
        put_leaf(out, c as u32 as u64);
        proof {
            assert(m[i as int] == KeyTree::Number(c as u32 as u64));
            lemma_from_push(m.subrange(0, i as int), m[i as int], 0);
            assert(m.subrange(0, i + 1) =~= m.subrange(0, i as int).push(m[i as int]));
        }
        i += 1;
    }
    put_close(out);
    proof {
        assert(m.subrange(0, n as int) =~= m);
        lemma_node_bytes(start, m, enc_from(m, 0));
    }
}

/// Appends the tree of a row's words.
fn put_words(out: &mut Vec<Tok>, w: &Vec<u64>)
    ensures
        final(out)@ == old(out)@ + enc(words_tree(w@)),
{
    let ghost m = w@.map_values(|x: u64| KeyTree::Number(x));
    let ghost start = out@;
    put_open(out);
    proof {
        lemma_from_unfold(m.subrange(0, 0), 0);
    }
    let mut i: usize = 0;
    while i < w.len()
        invariant
            i <= w@.len(),
            m == w@.map_values(|x: u64| KeyTree::Number(x)),
            out@ == start + seq![Tok::Open] + enc_from(m.subrange(0, i as int), 0),
        decreases w@.len() - i,
    {
        put_leaf(out, w[i]);
        proof {
            lemma_from_push(m.subrange(0, i as int), m[i as int], 0);
            assert(m.subrange(0, i + 1) =~= m.subrange(0, i as int).push(m[i as int]));
        }
        i += 1;
    }
    put_close(out);
    proof {
        assert(m.subrange(0, w@.len() as int) =~= m);
        lemma_node_bytes(start, m, enc_from(m, 0));
    }
}

/// Appends the tree of index `(k, x)`'s key: its row if it is an op or a codec, else an empty node.
fn put_key(out: &mut Vec<Tok>, pol: &PolicyData, k: u64, x: u64)
    requires
        tok_ok(*pol, Tok::Index(k, x)),
    ensures
        final(out)@ == old(out)@ + enc(key_tree(key(*pol, k, x))),
{
    let ghost start = out@;
    proof {
        lemma_key_kinds(*pol, k, x);
        lemma_tok_ok(*pol, k, x);
    }
    put_open(out);
    if k == K_OP || k == K_CODEC {
        let rows = if k == K_OP {
            &pol.ops
        } else {
            &pol.codecs
        };
        let n = rows.len();
        assert(x < n);
        let row = &rows[x as usize];
        put_leaf(out, k);
        put_chars(out, &row.id);
        put_words(out, &row.attributes);
        put_close(out);
        proof {
            lemma_node3(
                start,
                KeyTree::Number(k),
                chars_tree(row.id@),
                words_tree(row.attributes@),
                out@,
            );
        }
    } else {
        put_close(out);
        proof {
            lemma_empty_node(start, out@);
        }
    }
}

/// Appends the rows of the list `v`, in list order.
fn put_rows(out: &mut Vec<Tok>, pol: &PolicyData, v: &Vec<(u64, u64)>)
    requires
        reps_ok(*pol, v@),
    ensures
        final(out)@ == old(out)@ + enc(rows_tree(keys_of(*pol, v@))),
{
    let ghost ks = keys_of(*pol, v@);
    let ghost m = ks.map_values(|q: Key| key_tree(q));
    let ghost start = out@;
    put_open(out);
    proof {
        lemma_from_unfold(m.subrange(0, 0), 0);
        lemma_keys_len(*pol, v@);
    }
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            reps_ok(*pol, v@),
            ks == keys_of(*pol, v@),
            ks.len() == v@.len(),
            m == ks.map_values(|q: Key| key_tree(q)),
            out@ == start + seq![Tok::Open] + enc_from(m.subrange(0, i as int), 0),
        decreases v@.len() - i,
    {
        let (k, x) = v[i];
        proof {
            lemma_list_view(*pol, v@, i as int);
        }
        put_key(out, pol, k, x);
        proof {
            lemma_from_push(m.subrange(0, i as int), m[i as int], 0);
            assert(m.subrange(0, i + 1) =~= m.subrange(0, i as int).push(m[i as int]));
        }
        i += 1;
    }
    put_close(out);
    proof {
        assert(m.subrange(0, v@.len() as int) =~= m);
        lemma_node_bytes(start, m, enc_from(m, 0));
    }
}

/// A contract's tokens, its buffers' device tokens and its renumbering list (as the first index of
/// each key).
pub struct Parts {
    /// The contract's tokens.
    pub raw: Vec<Tok>,
    /// Its buffers' device tokens.
    pub device_tokens: Vec<Tok>,
    /// The renumbering list.
    pub numbering: Vec<(u64, u64)>,
}

/// The parts of contract `c` in plan `plan`; `None` if an op or codec number is past the policy's
/// tables or a buffer is not in the plan's frame.
fn normal_parts(d: &DeploymentData, plan: PlanIx, c: &ContractData) -> (r: Option<Parts>)
    ensures
        r matches Some(x) ==> {
            &&& x.raw@ == enc(tree_contract(*c))
            &&& x.device_tokens@ == enc(devs(*d, plan.0, *c))
            &&& reps_ok(d.policy, x.numbering@) && toks_ok(d.policy, x.raw@) && toks_ok(
                d.policy,
                x.device_tokens@,
            )
            &&& keys_of(d.policy, x.numbering@) == list(*d, plan.0, *c)
        },
{
    let pol = &d.policy;
    let tokens = contract_tokens(c);
    let mut v: Vec<(u64, u64)> = Vec::new();
    proof {
        lemma_no_keys(*pol);
    }
    if !grow_all(pol, &mut v, &tokens) {
        return None;
    }
    let dev = device_tokens(d, plan.0, &v)?;
    if !grow_all(pol, &mut v, &dev) {
        return None;
    }
    Some(Parts { raw: tokens, device_tokens: dev, numbering: v })
}

/// **Two contracts denote the same core contract** when their token bytes are equal: tokens are
/// injective in their bytes (`lemma_flat_inj`), a tree is the one its tokens start with
/// (`lemma_enc_prefix`), and equal contract trees denote the same contract (`lemma_contract_den`).
/// Whole contracts, every field; linear in their size. A false answer says nothing: two forms of
/// one contract may differ.
pub fn same_contract(a: &ContractData, b: &ContractData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    let ba = flatten(&contract_tokens(a));
    let bb = flatten(&contract_tokens(b));
    if ba.len() != bb.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < ba.len()
        invariant
            ba@.len() == bb@.len(),
            i <= ba@.len(),
            forall|j: int| 0 <= j < i ==> ba@[j] == bb@[j],
        decreases ba@.len() - i,
    {
        if ba[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    proof {
        let (ta, tb) = (tree_contract(*a), tree_contract(*b));
        assert(ba@ =~= bb@);
        lemma_flat_inj(enc(ta), enc(tb));
        assert(enc(ta) + Seq::<Tok>::empty() =~= enc(tb) + Seq::<Tok>::empty());
        lemma_enc_prefix(ta, tb, Seq::empty(), Seq::empty());
        lemma_contract_den(*a, *b);
    }
    true
}

/// **The key bytes** for contract `c` in plan `plan`: one pass over the contract, then over its
/// tokens. `None` if an op or codec number is past the policy's tables, a buffer is not in the
/// plan's frame, or a moved position leaves `i64`.
pub fn key_bytes(d: &DeploymentData, plan: PlanIx, c: &ContractData) -> (r: Option<Vec<u8>>)
    ensures
        r matches Some(b) ==> b@ == key_spec(*d, plan.0, *c),
{
    let pol = &d.policy;
    let x = normal_parts(d, plan, c)?;
    let ghost r = keys_of(*pol, x.numbering@);
    proof {
        lemma_toks_widths(*pol, x.raw@);
    }
    let ms = find_position_minimums(&x.raw);
    let ghost m = position_minimums_view(ms@);
    let mut out: Vec<Tok> = Vec::new();
    put_open(&mut out);
    if !put_renamed(pol, &x.numbering, &ms, &x.raw, &mut out) {
        return None;
    }
    if !put_renamed(pol, &x.numbering, &ms, &x.device_tokens, &mut out) {
        return None;
    }
    put_rows(&mut out, pol, &x.numbering);
    put_close(&mut out);
    proof {
        assert(m == places(*c));
        let t0 = renumber_tree(*pol, r, m, tree_contract(*c));
        let t1 = renumber_tree(*pol, r, m, devs(*d, plan.0, *c));
        let t2 = rows_tree(r);
        lemma_renumbered_tree_tokens(*pol, r, m, tree_contract(*c));
        lemma_renumbered_tree_tokens(*pol, r, m, devs(*d, plan.0, *c));
        assert(out@ =~= Seq::<Tok>::empty() + seq![Tok::Open] + enc(t0) + enc(t1) + enc(t2) + seq![
            Tok::Close,
        ]);
        lemma_node3(Seq::<Tok>::empty(), t0, t1, t2, out@);
        assert(out@ =~= enc(normal_tree(*d, plan.0, *c)));
    }
    Some(flatten(&out))
}

/// The rows of kind `k` in the list `ks`, in list order.
pub closed spec fn rows_of(ks: Seq<Key>, k: u64) -> Seq<Key>
    decreases ks.len(),
{
    if ks.len() == 0 {
        Seq::empty()
    } else {
        let pre = rows_of(ks.drop_last(), k);
        match ks.last() {
            Key::Spec(j, _, _) => if j == k {
                pre.push(ks.last())
            } else {
                pre
            },
            _ => pre,
        }
    }
}

/// A copy of `row`: its id and its words.
fn copy_spec(spec: &RegisteredSpec) -> (r: RegisteredSpec)
    ensures
        r.id@ == spec.id@,
        r.attributes@ == spec.attributes@,
{
    let mut words: Vec<u64> = Vec::new();
    let mut w: usize = 0;
    while w < spec.attributes.len()
        invariant
            w <= spec.attributes@.len(),
            words@ == spec.attributes@.subrange(0, w as int),
        decreases spec.attributes@.len() - w,
    {
        words.push(spec.attributes[w]);
        proof {
            assert(words@ =~= spec.attributes@.subrange(0, w + 1));
        }
        w += 1;
    }
    proof {
        assert(words@ =~= spec.attributes@);
    }
    RegisteredSpec { id: spec.id.clone(), attributes: words }
}

/// Copies of the rows of kind `k` (`K_OP` or `K_CODEC`) the list `v` names, in list order.
fn copy_specs(pol: &PolicyData, v: &Vec<(u64, u64)>, k: u64) -> (r: Vec<RegisteredSpec>)
    requires
        reps_ok(*pol, v@),
        k == K_OP || k == K_CODEC,
    ensures
        r@.map_values(|w: RegisteredSpec| Key::Spec(k, w.id@, w.attributes@)) == rows_of(
            keys_of(*pol, v@),
            k,
        ),
{
    let mut out: Vec<RegisteredSpec> = Vec::new();
    let ghost ks = keys_of(*pol, v@);
    proof {
        lemma_keys_len(*pol, v@);
        assert(ks.take(0) =~= Seq::<Key>::empty());
        assert(out@.map_values(|w: RegisteredSpec| Key::Spec(k, w.id@, w.attributes@)) =~= Seq::<
            Key,
        >::empty());
    }
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            reps_ok(*pol, v@),
            k == K_OP || k == K_CODEC,
            ks == keys_of(*pol, v@),
            ks.len() == v@.len(),
            out@.map_values(|w: RegisteredSpec| Key::Spec(k, w.id@, w.attributes@)) == rows_of(
                ks.take(i as int),
                k,
            ),
        decreases v@.len() - i,
    {
        let ghost before = out@;
        let (j, x) = v[i];
        proof {
            lemma_list_view(*pol, v@, i as int);
            lemma_key_kinds(*pol, j, x);
            let tk = ks.take(i as int + 1);
            assert(tk.drop_last() =~= ks.take(i as int));
            assert(tk.last() == ks[i as int]);
        }
        if j == k {
            let rows = if k == K_OP {
                &pol.ops
            } else {
                &pol.codecs
            };
            let n = rows.len();
            assert(x < n);
            out.push(copy_spec(&rows[x as usize]));
            proof {
                assert(out@.map_values(|w: RegisteredSpec| Key::Spec(k, w.id@, w.attributes@))
                    =~= before.map_values(
                    |w: RegisteredSpec| Key::Spec(k, w.id@, w.attributes@),
                ).push(ks[i as int]));
            }
        }
        i += 1;
    }
    proof {
        assert(ks.take(v@.len() as int) =~= ks);
    }
    out
}

/// **The op and codec specs a contract's normal form names**, each in list order. `None` if an op
/// or codec number is past the policy's tables or a buffer is not in the plan's frame.
pub fn normal_rows(d: &DeploymentData, plan: PlanIx, c: &ContractData) -> (r: Option<
    (Vec<RegisteredSpec>, Vec<RegisteredSpec>),
>)
    ensures
        r matches Some((ops, codecs)) ==> {
            &&& ops@.map_values(|w: RegisteredSpec| Key::Spec(K_OP, w.id@, w.attributes@))
                == rows_of(list(*d, plan.0, *c), K_OP)
            &&& codecs@.map_values(|w: RegisteredSpec| Key::Spec(K_CODEC, w.id@, w.attributes@))
                == rows_of(list(*d, plan.0, *c), K_CODEC)
        },
{
    let x = normal_parts(d, plan, c)?;
    let ops = copy_specs(&d.policy, &x.numbering, K_OP);
    let codecs = copy_specs(&d.policy, &x.numbering, K_CODEC);
    Some((ops, codecs))
}

} // verus!
