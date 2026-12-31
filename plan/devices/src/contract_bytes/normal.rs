//! The renumbering of a contract's key bytes.
//!
//! A contract's plan-local numbers are renumbered by first appearance in the contract's tokens.
//! Each number's key carries its kind, so buffer 3 and node 3 never share a name: a buffer,
//! parameter, node, device, rank or communicator number is keyed by its kind and value; an op or
//! codec number by its kind and its row (id and words), so two numbers with one row are one; every
//! kernel number by one key (the kernel number is dropped: the launch's digest names the code). The
//! list of keys in first-appearance order is the renumbering: an index leaf's new number is its
//! key's position.
//!
//! Proved here: the list holds each key once (`distinct`), every index leaf's key is listed
//! (`lemma_fold_lists`), and the tokens of a renumbered tree are the tree's tokens renumbered
//! (`lemma_renumbered_tree_tokens`).
use super::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The number of index kinds (`K_*`).
pub const INDEX_KIND_COUNT: u64 = 9;

// ---------------------------------------------------------------- Keys and the renumbering list
/// What an index leaf is renumbered by.
pub enum Key {
    /// A buffer, parameter, node, device, rank or communicator number: its kind and value.
    Num(u64, u64),
    /// An op or codec number: its kind and its row's id and words.
    Spec(u64, Seq<char>, Seq<u64>),
    /// A kernel number: all kernels are one.
    Same,
    /// An op or codec number past the policy table (the key builder refuses it).
    Bad,
}

/// The key of number `x` of kind `k` under policy `pol`.
pub closed spec fn key(pol: PolicyData, k: u64, x: u64) -> Key {
    if k == K_OP {
        if x < pol.ops@.len() {
            Key::Spec(k, pol.ops@[x as int].id@, pol.ops@[x as int].attributes@)
        } else {
            Key::Bad
        }
    } else if k == K_CODEC {
        if x < pol.codecs@.len() {
            Key::Spec(k, pol.codecs@[x as int].id@, pol.codecs@[x as int].attributes@)
        } else {
            Key::Bad
        }
    } else if k == K_KERNEL {
        Key::Same
    } else {
        Key::Num(k, x)
    }
}

/// The position of `q` in `ks` from `i` on, or `ks.len()` when it is not there.
pub closed spec fn key_pos(ks: Seq<Key>, q: Key, i: nat) -> nat
    decreases ks.len() - i,
{
    if i >= ks.len() {
        ks.len()
    } else if ks[i as int] == q {
        i
    } else {
        key_pos(ks, q, i + 1)
    }
}

/// `ks` with `q` appended if it is not there yet.
pub closed spec fn grow(ks: Seq<Key>, q: Key) -> Seq<Key> {
    if key_pos(ks, q, 0) < ks.len() {
        ks
    } else {
        ks.push(q)
    }
}

/// One token's effect on the list: an index leaf's key joins it.
pub closed spec fn step(pol: PolicyData, r: Seq<Key>, t: Tok) -> Seq<Key> {
    match t {
        Tok::Index(k, x) => if k < INDEX_KIND_COUNT {
            grow(r, key(pol, k, x))
        } else {
            r
        },
        _ => r,
    }
}

/// The list after the tokens `ts`, from `r`.
pub closed spec fn fold(pol: PolicyData, r: Seq<Key>, ts: Seq<Tok>) -> Seq<Key>
    decreases ts.len(),
{
    if ts.len() == 0 {
        r
    } else {
        step(pol, fold(pol, r, ts.drop_last()), ts.last())
    }
}

/// An index leaf's new number: its key's position in the list.
pub closed spec fn renum(pol: PolicyData, r: Seq<Key>, k: u64, x: u64) -> u64 {
    key_pos(r, key(pol, k, x), 0) as u64
}

// ---------------------------------------------------------------- Each buffer's shift
/// The alignment a shift keeps: a buffer moves only by multiples of it (a kernel may depend on its
/// pointers' addresses modulo this, and on nothing more). It is the 256 of the core's
/// `bases_aligned`.
pub const ALIGN: u64 = 256;

/// A position's place in bytes: its constant (an `i64`) times its unit width.
pub closed spec fn pos_bytes(w: u64, c: u64) -> int {
    (c as i64) as int * (w as int)
}

/// The place of buffer `b` in a least-place list, from `i` on, or the list's length.
pub closed spec fn mins_find(ms: Seq<(u64, int)>, b: u64, i: nat) -> nat
    decreases ms.len() - i,
{
    if i >= ms.len() {
        ms.len()
    } else if ms[i as int].0 == b {
        i
    } else {
        mins_find(ms, b, i + 1)
    }
}

/// `mins_find` finds an entry of buffer `b`, or none is at or after `i`.
proof fn lemma_mins_find(ms: Seq<(u64, int)>, b: u64, i: nat)
    ensures
        mins_find(ms, b, i) <= ms.len() || (i > ms.len() && mins_find(ms, b, i) == ms.len()),
        mins_find(ms, b, i) < ms.len() ==> ms[mins_find(ms, b, i) as int].0 == b,
    decreases ms.len() - i,
{
    if i < ms.len() && ms[i as int].0 != b {
        lemma_mins_find(ms, b, i + 1);
    }
}

/// One token's effect on the least-place list: a position leaf lowers its buffer's least place.
pub closed spec fn mins_step(ms: Seq<(u64, int)>, t: Tok) -> Seq<(u64, int)> {
    match t {
        Tok::Position(b, w, c) => {
            let i = mins_find(ms, b, 0);
            let v = pos_bytes(w, c);
            if i < ms.len() {
                ms.update(
                    i as int,
                    (
                        b,
                        if v < ms[i as int].1 {
                            v
                        } else {
                            ms[i as int].1
                        },
                    ),
                )
            } else {
                ms.push((b, v))
            }
        },
        _ => ms,
    }
}

/// **Each buffer's least place in bytes** over the tokens `ts`, buffers in first-appearance order.
pub closed spec fn mins(ts: Seq<Tok>) -> Seq<(u64, int)>
    decreases ts.len(),
{
    if ts.len() == 0 {
        Seq::empty()
    } else {
        mins_step(mins(ts.drop_last()), ts.last())
    }
}

/// **Buffer `b`'s shift**: its least place rounded down to a multiple of [`ALIGN`] (0 for a buffer
/// with no place).
pub closed spec fn shift(ms: Seq<(u64, int)>, b: u64) -> int {
    let i = mins_find(ms, b, 0);
    if i < ms.len() {
        (ms[i as int].1 / ALIGN as int) * ALIGN as int
    } else {
        0
    }
}

/// A position moved by its buffer's shift, in its own units (the shift is a multiple of every unit
/// width).
pub closed spec fn moved(ms: Seq<(u64, int)>, b: u64, w: u64, c: u64) -> u64 {
    ((c as i64) as int - shift(ms, b) / w as int) as i64 as u64
}

/// The moved position fits an `i64` (the key builder refuses one that does not).
pub closed spec fn moved_fits(ms: Seq<(u64, int)>, b: u64, w: u64, c: u64) -> bool {
    i64::MIN <= (c as i64) as int - shift(ms, b) / w as int <= i64::MAX
}

/// **A shift is a multiple of [`ALIGN`]**, and a listed buffer's least place is at most [`ALIGN`]
/// past it.
pub proof fn lemma_shift(ms: Seq<(u64, int)>, b: u64)
    ensures
        shift(ms, b) % ALIGN as int == 0,
        mins_find(ms, b, 0) < ms.len() ==> shift(ms, b) <= ms[mins_find(ms, b, 0) as int].1 < shift(
            ms,
            b,
        ) + ALIGN as int,
{
    let i = mins_find(ms, b, 0);
    if i < ms.len() {
        let m = ms[i as int].1;
        let q = m / 256;
        assert(q * 256 <= m < q * 256 + 256);
        assert((q * 256) % 256 == 0);
    }
}

/// A tree with every index leaf renumbered and every position leaf moved by its buffer's shift.
pub closed spec fn renumber_tree(
    pol: PolicyData,
    r: Seq<Key>,
    ms: Seq<(u64, int)>,
    t: KeyTree,
) -> KeyTree
    decreases t, 1nat,
{
    match t {
        KeyTree::Number(x) => KeyTree::Number(x),
        KeyTree::Index(k, x) => if k < INDEX_KIND_COUNT {
            KeyTree::Index(k, renum(pol, r, k, x))
        } else {
            KeyTree::Index(k, x)
        },
        KeyTree::Position(b, w, c) => KeyTree::Number(moved(ms, b, w, c)),
        KeyTree::Node(ts) => KeyTree::Node(rtrees(pol, r, ms, ts, 0)),
    }
}

/// The children `ts[i..]`, each renumbered.
pub closed spec fn rtrees(
    pol: PolicyData,
    r: Seq<Key>,
    ms: Seq<(u64, int)>,
    ts: Seq<KeyTree>,
    i: nat,
) -> Seq<KeyTree>
    decreases ts, ts.len() - i,
{
    if i >= ts.len() {
        Seq::empty()
    } else {
        seq![renumber_tree(pol, r, ms, ts[i as int])] + rtrees(pol, r, ms, ts, i + 1)
    }
}

/// A token renumbered as `renumber_tree` renumbers its leaf.
pub closed spec fn rtok(pol: PolicyData, r: Seq<Key>, ms: Seq<(u64, int)>, t: Tok) -> Tok {
    match t {
        Tok::Index(k, x) => if k < INDEX_KIND_COUNT {
            Tok::Index(k, renum(pol, r, k, x))
        } else {
            t
        },
        Tok::Position(b, w, c) => Tok::Leaf(moved(ms, b, w, c)),
        _ => t,
    }
}

/// Every key appears once in the list.
pub closed spec fn distinct(r: Seq<Key>) -> bool {
    forall|i: int, j: int|
        0 <= i < r.len() && 0 <= j < r.len() && i != j ==> #[trigger] r[i] != #[trigger] r[j]
}

/// A key is listed.
pub closed spec fn listed(r: Seq<Key>, q: Key) -> bool {
    key_pos(r, q, 0) < r.len()
}

// ---------------------------------------------------------------- Renumbering commutes with tokens
/// The tokens of a renumbered tree are the tree's tokens, each renumbered.
pub proof fn lemma_renumbered_tree_tokens(
    pol: PolicyData,
    r: Seq<Key>,
    ms: Seq<(u64, int)>,
    t: KeyTree,
)
    ensures
        enc(renumber_tree(pol, r, ms, t)) == enc(t).map_values(|x: Tok| rtok(pol, r, ms, x)),
    decreases t, 1nat,
{
    match t {
        KeyTree::Number(x) => {
            lemma_enc_leaf(x);
            assert(enc(t).map_values(|x: Tok| rtok(pol, r, ms, x)) =~= seq![Tok::Leaf(x)]);
        },
        KeyTree::Index(k, x) => {
            lemma_enc_index(k, x);
            lemma_enc_index(k, renum(pol, r, k, x));
            assert(enc(t).map_values(|x: Tok| rtok(pol, r, ms, x)) =~= enc(
                renumber_tree(pol, r, ms, t),
            ));
        },
        KeyTree::Position(b, w, c) => {
            lemma_enc_pos(b, w, c);
            lemma_enc_leaf(moved(ms, b, w, c));
            assert(enc(t).map_values(|x: Tok| rtok(pol, r, ms, x)) =~= enc(
                renumber_tree(pol, r, ms, t),
            ));
        },
        KeyTree::Node(ts) => {
            lemma_enc_node(ts);
            lemma_enc_node(rtrees(pol, r, ms, ts, 0));
            lemma_rtrees_enc(pol, r, ms, ts, 0);
            let m = |x: Tok| rtok(pol, r, ms, x);
            assert((seq![Tok::Open] + enc_from(ts, 0) + seq![Tok::Close]).map_values(m) =~= seq![
                Tok::Open,
            ] + enc_from(ts, 0).map_values(m) + seq![Tok::Close]);
        },
    }
}

/// The children's tokens, renumbered.
proof fn lemma_rtrees_enc(
    pol: PolicyData,
    r: Seq<Key>,
    ms: Seq<(u64, int)>,
    ts: Seq<KeyTree>,
    i: nat,
)
    ensures
        enc_from(rtrees(pol, r, ms, ts, i), 0) == enc_from(ts, i).map_values(
            |x: Tok| rtok(pol, r, ms, x),
        ),
    decreases ts, ts.len() - i,
{
    lemma_from_unfold(ts, i);
    let rs = rtrees(pol, r, ms, ts, i);
    lemma_from_unfold(rs, 0);
    if i < ts.len() {
        lemma_renumbered_tree_tokens(pol, r, ms, ts[i as int]);
        lemma_rtrees_enc(pol, r, ms, ts, i + 1);
        let rest = rtrees(pol, r, ms, ts, i + 1);
        assert(rs =~= seq![renumber_tree(pol, r, ms, ts[i as int])] + rest);
        lemma_from_shift(renumber_tree(pol, r, ms, ts[i as int]), rest);
        let m = |x: Tok| rtok(pol, r, ms, x);
        assert((enc(ts[i as int]) + enc_from(ts, i + 1)).map_values(m) =~= enc(
            ts[i as int],
        ).map_values(m) + enc_from(ts, i + 1).map_values(m));
    } else {
        assert(rs =~= Seq::<KeyTree>::empty());
    }
}

/// The children's tokens of `[t] + rest` from 0 are `t`'s tokens, then `rest`'s.
proof fn lemma_from_shift(t: KeyTree, rest: Seq<KeyTree>)
    ensures
        enc_from(seq![t] + rest, 0) == enc(t) + enc_from(rest, 0),
{
    let s = seq![t] + rest;
    lemma_from_unfold(s, 0);
    assert(s.subrange(1, s.len() as int) =~= rest);
    lemma_from_drop(s, 1, rest);
}

/// The children's tokens of `s` from `n` are those of `s`'s suffix from `n`, from 0.
proof fn lemma_from_drop(s: Seq<KeyTree>, n: nat, rest: Seq<KeyTree>)
    requires
        n <= s.len(),
        rest == s.subrange(n as int, s.len() as int),
    ensures
        enc_from(s, n) == enc_from(rest, 0),
    decreases s.len() - n,
{
    lemma_from_unfold(s, n);
    lemma_from_unfold(rest, 0);
    if n < s.len() {
        let rest1 = s.subrange((n + 1) as int, s.len() as int);
        lemma_from_drop(s, n + 1, rest1);
        assert(rest[0] == s[n as int]);
        assert(rest.subrange(1, rest.len() as int) =~= rest1);
        lemma_from_drop(rest, 1, rest1);
    }
}

// ---------------------------------------------------------------- The list after a token sequence
/// `key_pos` is the first position of `q` at or after `i`, or the length when `q` is not there.
pub proof fn lemma_key_pos(ks: Seq<Key>, q: Key, i: nat)
    ensures
        i <= key_pos(ks, q, i) <= ks.len() || (i > ks.len() && key_pos(ks, q, i) == ks.len()),
        key_pos(ks, q, i) < ks.len() ==> ks[key_pos(ks, q, i) as int] == q,
        forall|j: int| i <= j < key_pos(ks, q, i) ==> ks[j] != q,
    decreases ks.len() - i,
{
    if i < ks.len() && ks[i as int] != q {
        lemma_key_pos(ks, q, i + 1);
    }
}

/// `grow` keeps every listed key at its position, lists `q`, and keeps the keys distinct.
proof fn lemma_grow(ks: Seq<Key>, q: Key)
    ensures
        ks.len() <= grow(ks, q).len(),
        forall|i: int| 0 <= i < ks.len() ==> #[trigger] grow(ks, q)[i] == ks[i],
        listed(grow(ks, q), q),
        distinct(ks) ==> distinct(grow(ks, q)),
{
    lemma_key_pos(ks, q, 0);
    if key_pos(ks, q, 0) >= ks.len() {
        let g = ks.push(q);
        lemma_key_pos(g, q, 0);
        assert(g[ks.len() as int] == q);
    }
}

/// `fold` only appends, and keeps the keys distinct.
pub proof fn lemma_fold(pol: PolicyData, r: Seq<Key>, ts: Seq<Tok>)
    ensures
        r.len() <= fold(pol, r, ts).len(),
        forall|i: int| 0 <= i < r.len() ==> #[trigger] fold(pol, r, ts)[i] == r[i],
        distinct(r) ==> distinct(fold(pol, r, ts)),
    decreases ts.len(),
{
    if ts.len() > 0 {
        lemma_fold(pol, r, ts.drop_last());
        let f = fold(pol, r, ts.drop_last());
        if let Tok::Index(k, x) = ts.last() {
            if k < INDEX_KIND_COUNT {
                lemma_grow(f, key(pol, k, x));
            }
        }
    }
}

/// A listed key stays listed.
pub proof fn lemma_listed_keeps(pol: PolicyData, r: Seq<Key>, ts: Seq<Tok>, q: Key)
    requires
        listed(r, q),
    ensures
        listed(fold(pol, r, ts), q),
{
    lemma_key_pos(r, q, 0);
    let p = key_pos(r, q, 0) as int;
    lemma_fold(pol, r, ts);
    assert(fold(pol, r, ts)[p] == q);
    lemma_key_pos(fold(pol, r, ts), q, 0);
}

/// After the tokens `ts`, the key of every index leaf among them is listed.
pub proof fn lemma_fold_lists(pol: PolicyData, r: Seq<Key>, ts: Seq<Tok>, n: int)
    requires
        0 <= n < ts.len(),
        ts[n] is Index,
        ts[n]->Index_0 < INDEX_KIND_COUNT,
    ensures
        listed(fold(pol, r, ts), key(pol, ts[n]->Index_0, ts[n]->Index_1)),
    decreases ts.len(),
{
    let q = key(pol, ts[n]->Index_0, ts[n]->Index_1);
    let pre = ts.drop_last();
    let f = fold(pol, r, pre);
    if n == ts.len() - 1 {
        lemma_grow(f, q);
    } else {
        lemma_fold_lists(pol, r, pre, n);
        lemma_listed_keeps(pol, f, seq![ts.last()], q);
        assert(fold(pol, f, seq![ts.last()]) == step(pol, f, ts.last())) by {
            reveal_with_fuel(fold, 2);
            assert(seq![ts.last()].drop_last() =~= Seq::<Tok>::empty());
            assert(seq![ts.last()].last() == ts.last());
        }
    }
}

/// The empty list holds each key once.
pub proof fn lemma_empty_distinct()
    ensures
        distinct(Seq::<Key>::empty()),
{
}

/// The position of a listed key names that key.
pub proof fn lemma_renum_names(r: Seq<Key>, q: Key)
    requires
        listed(r, q),
    ensures
        r[key_pos(r, q, 0) as int] == q,
{
    lemma_key_pos(r, q, 0);
}

// ---------------------------------------------------------------- Building the list
/// The keys of a list held as (kind, number) pairs: each pair is the first number that showed its
/// key.
pub closed spec fn keys_of(pol: PolicyData, v: Seq<(u64, u64)>) -> Seq<Key> {
    v.map_values(|e: (u64, u64)| key(pol, e.0, e.1))
}

/// An index token names a kind, and an op or codec number names a row of the policy's table.
pub closed spec fn tok_ok(pol: PolicyData, t: Tok) -> bool {
    match t {
        Tok::Index(k, x) => k < INDEX_KIND_COUNT && (k == K_OP ==> x < pol.ops@.len()) && (k
            == K_CODEC ==> x < pol.codecs@.len()),
        Tok::Position(_, w, _) => w == 1 || w == 4 || w == 8,
        _ => true,
    }
}

/// Every token is `tok_ok`.
pub closed spec fn toks_ok(pol: PolicyData, ts: Seq<Tok>) -> bool {
    forall|n: int| 0 <= n < ts.len() ==> tok_ok(pol, #[trigger] ts[n])
}

/// Every pair of the list is a `tok_ok` index.
pub closed spec fn reps_ok(pol: PolicyData, v: Seq<(u64, u64)>) -> bool {
    forall|i: int| 0 <= i < v.len() ==> tok_ok(pol, Tok::Index(#[trigger] v[i].0, v[i].1))
}

/// Two rows are equal: same id, same words.
fn spec_eq(a: &RegisteredSpec, b: &RegisteredSpec) -> (r: bool)
    ensures
        r == (a.id@ == b.id@ && a.attributes@ == b.attributes@),
{
    if a.id != b.id {
        return false;
    }
    if a.attributes.len() != b.attributes.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.attributes.len()
        invariant
            i <= a.attributes@.len(),
            a.attributes@.len() == b.attributes@.len(),
            forall|j: int| 0 <= j < i ==> a.attributes@[j] == b.attributes@[j],
        decreases a.attributes@.len() - i,
    {
        if a.attributes[i] != b.attributes[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a.attributes@ =~= b.attributes@);
    }
    true
}

/// Two indices have the same key.
fn same_key(pol: &PolicyData, a: (u64, u64), b: (u64, u64)) -> (r: bool)
    requires
        tok_ok(*pol, Tok::Index(a.0, a.1)),
        tok_ok(*pol, Tok::Index(b.0, b.1)),
    ensures
        r == (key(*pol, a.0, a.1) == key(*pol, b.0, b.1)),
{
    let (k, x) = a;
    let (j, y) = b;
    if k == K_KERNEL || j == K_KERNEL {
        return k == j;
    }
    if k != j {
        return false;
    }
    if k == K_OP {
        let n = pol.ops.len();
        assert(x < n && y < n);
        spec_eq(&pol.ops[x as usize], &pol.ops[y as usize])
    } else if k == K_CODEC {
        let n = pol.codecs.len();
        assert(x < n && y < n);
        spec_eq(&pol.codecs[x as usize], &pol.codecs[y as usize])
    } else {
        x == y
    }
}

/// The position of index `(k, x)`'s key in the list `l`.
fn find_in(pol: &PolicyData, l: &Vec<(u64, u64)>, k: u64, x: u64) -> (i: usize)
    requires
        tok_ok(*pol, Tok::Index(k, x)),
        reps_ok(*pol, l@),
    ensures
        i as nat == key_pos(keys_of(*pol, l@), key(*pol, k, x), 0),
        i <= l@.len(),
{
    let ghost ks = keys_of(*pol, l@);
    let ghost q = key(*pol, k, x);
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
            ks == keys_of(*pol, l@),
            q == key(*pol, k, x),
            key_pos(ks, q, 0) == key_pos(ks, q, i as nat),
            tok_ok(*pol, Tok::Index(k, x)),
            reps_ok(*pol, l@),
        decreases l@.len() - i,
    {
        assert(tok_ok(*pol, Tok::Index(l@[i as int].0, l@[i as int].1)));
        if same_key(pol, l[i], (k, x)) {
            return i;
        }
        i += 1;
    }
    i
}

/// A listed key keeps its number when the list grows at its end.
pub proof fn lemma_renum_kept(pol: PolicyData, r: Seq<Key>, to: Seq<Key>, k: u64, x: u64)
    requires
        listed(r, key(pol, k, x)),
        r.len() <= to.len(),
        forall|i: int| 0 <= i < r.len() ==> #[trigger] to[i] == r[i],
    ensures
        renum(pol, to, k, x) == renum(pol, r, k, x),
{
    let q = key(pol, k, x);
    lemma_key_pos(r, q, 0);
    lemma_key_pos(to, q, 0);
    let (i, j) = (key_pos(r, q, 0) as int, key_pos(to, q, 0) as int);
    assert(to[i] == q);
    if j < i {
        assert(to[j] == r[j]);
    }
}

/// In a list that holds each key once, a pair whose key is the number itself has its place as its
/// number.
pub proof fn lemma_num_at(pol: PolicyData, v: Seq<(u64, u64)>, k: u64, x: u64, i: int)
    requires
        k != K_OP && k != K_CODEC && k != K_KERNEL,
        distinct(keys_of(pol, v)),
        0 <= i < v.len() <= u64::MAX,
        v[i] == (k, x),
    ensures
        listed(keys_of(pol, v), key(pol, k, x)),
        renum(pol, keys_of(pol, v), k, x) == i,
{
    let ks = keys_of(pol, v);
    assert forall|j: int| 0 <= j < i implies #[trigger] v[j] != (k, x) by {
        assert(ks[j] != ks[i]);
    }
    lemma_num_place(pol, v, k, x, i);
}

/// A listed key that is the number itself has its pair in the list.
pub proof fn lemma_num_found(pol: PolicyData, v: Seq<(u64, u64)>, k: u64, x: u64) -> (i: int)
    requires
        k != K_OP && k != K_CODEC && k != K_KERNEL,
        listed(keys_of(pol, v), key(pol, k, x)),
    ensures
        0 <= i < v.len(),
        v[i] == (k, x),
{
    let (ks, q) = (keys_of(pol, v), key(pol, k, x));
    lemma_key_pos(ks, q, 0);
    let i = key_pos(ks, q, 0) as int;
    assert(ks[i] == key(pol, v[i].0, v[i].1));
    i
}

/// The list `v` after the tokens `ts`; false if a token is not `tok_ok` (the list is then not
/// used).
pub fn grow_all(pol: &PolicyData, v: &mut Vec<(u64, u64)>, ts: &Vec<Tok>) -> (ok: bool)
    requires
        reps_ok(*pol, old(v)@),
    ensures
        ok ==> reps_ok(*pol, final(v)@) && toks_ok(*pol, ts@) && keys_of(*pol, final(v)@) == fold(
            *pol,
            keys_of(*pol, old(v)@),
            ts@,
        ),
        !ok ==> !toks_ok(*pol, ts@),
{
    let ghost r0 = keys_of(*pol, v@);
    let mut n: usize = 0;
    while n < ts.len()
        invariant
            n <= ts@.len(),
            reps_ok(*pol, v@),
            keys_of(*pol, v@) == fold(*pol, r0, ts@.take(n as int)),
            forall|j: int| 0 <= j < n ==> tok_ok(*pol, #[trigger] ts@[j]),
        decreases ts@.len() - n,
    {
        let ghost before = keys_of(*pol, v@);
        let t = ts[n];
        assert(t == ts@[n as int]);
        if let Tok::Position(_, w, _) = t {
            if w != 1 && w != 4 && w != 8 {
                return false;
            }
        }
        if let Tok::Index(k, x) = t {
            if k >= INDEX_KIND_COUNT {
                return false;
            }
            if k == K_OP && x >= pol.ops.len() as u64 {
                return false;
            }
            if k == K_CODEC && x >= pol.codecs.len() as u64 {
                return false;
            }
            let i = find_in(pol, v, k, x);
            if i == v.len() {
                v.push((k, x));
                proof {
                    assert(keys_of(*pol, v@) =~= before.push(key(*pol, k, x)));
                }
            }
        }
        proof {
            assert(keys_of(*pol, v@) == step(*pol, before, t));
            let tk = ts@.take(n as int + 1);
            assert(tk.drop_last() =~= ts@.take(n as int));
            assert(tk.last() == ts@[n as int]);
        }
        n += 1;
    }
    proof {
        assert(ts@.take(ts@.len() as int) =~= ts@);
    }
    true
}

/// A number of a kind whose key is the number itself stands in the list where its pair first does,
/// and is listed only if its pair is there: `i` is the first place of the pair `(k, x)` in `v`, or
/// `v`'s length.
pub proof fn lemma_num_place(pol: PolicyData, v: Seq<(u64, u64)>, k: u64, x: u64, i: int)
    requires
        k != K_OP && k != K_CODEC && k != K_KERNEL,
        0 <= i <= v.len() <= u64::MAX,
        i < v.len() ==> v[i] == (k, x),
        forall|j: int| 0 <= j < i ==> #[trigger] v[j] != (k, x),
    ensures
        listed(keys_of(pol, v), key(pol, k, x)) <==> i < v.len(),
        i < v.len() ==> renum(pol, keys_of(pol, v), k, x) == i,
{
    let (ks, q) = (keys_of(pol, v), key(pol, k, x));
    lemma_key_pos(ks, q, 0);
    let at = key_pos(ks, q, 0) as int;
    if i < v.len() {
        assert(ks[i] == q);
    }
    if at < i {
        assert(ks[at] == key(pol, v[at].0, v[at].1));
        assert(v[at] == (k, x));
    }
}

// ---------------------------------------------------------------- Building the shifts
/// A least-place list held as (buffer, least place in bytes) pairs.
pub closed spec fn position_minimums_view(v: Seq<(u64, i128)>) -> Seq<(u64, int)> {
    v.map_values(|e: (u64, i128)| (e.0, e.1 as int))
}

/// Every least place is within what an `i64` times a width of at most 8 can reach.
pub closed spec fn ms_small(v: Seq<(u64, i128)>) -> bool {
    forall|i: int|
        0 <= i < v.len() ==> -73786976294838206464 <= #[trigger] v[i].1 <= 73786976294838206464
}

/// A position token's width is 1, 4 or 8.
pub closed spec fn widths_ok(ts: Seq<Tok>) -> bool {
    forall|n: int|
        0 <= n < ts.len() && (#[trigger] ts[n]) is Position ==> ts[n]->Position_1 == 1
            || ts[n]->Position_1 == 4 || ts[n]->Position_1 == 8
}

/// `toks_ok` covers the widths.
pub proof fn lemma_toks_widths(pol: PolicyData, ts: Seq<Tok>)
    requires
        toks_ok(pol, ts),
    ensures
        widths_ok(ts),
{
    assert forall|n: int|
        0 <= n < ts.len() && (#[trigger] ts[n]) is Position implies ts[n]->Position_1 == 1
        || ts[n]->Position_1 == 4 || ts[n]->Position_1 == 8 by {
        assert(tok_ok(pol, ts[n]));
    }
}

/// The place of buffer `b` in the list `v`.
fn find_min(v: &Vec<(u64, i128)>, b: u64) -> (i: usize)
    ensures
        i as nat == mins_find(position_minimums_view(v@), b, 0),
        i <= v@.len(),
{
    let ghost ms = position_minimums_view(v@);
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
            ms == position_minimums_view(v@),
            ms.len() == v@.len(),
            mins_find(ms, b, 0) == mins_find(ms, b, i as nat),
        decreases v@.len() - i,
    {
        if v[i].0 == b {
            return i;
        }
        i += 1;
    }
    i
}

/// Lowers buffer `b`'s least place in `v` to position `c` of width `w` (one step of `mins_step`).
fn add_position_minimum(v: &mut Vec<(u64, i128)>, b: u64, w: u64, c: u64)
    requires
        w == 1 || w == 4 || w == 8,
        ms_small(old(v)@),
    ensures
        position_minimums_view(final(v)@) == mins_step(
            position_minimums_view(old(v)@),
            Tok::Position(b, w, c),
        ),
        ms_small(final(v)@),
{
    let ghost before = v@;
    let ci = c as i64 as i128;
    let val: i128 = if w == 1 {
        ci
    } else if w == 4 {
        ci * 4
    } else {
        ci * 8
    };
    let i = find_min(v, b);
    proof {
        lemma_mins_find(position_minimums_view(before), b, 0);
        assert(val as int == pos_bytes(w, c));
    }
    if i < v.len() {
        if val < v[i].1 {
            v.set(i, (b, val));
            proof {
                assert(position_minimums_view(v@) =~= position_minimums_view(before).update(
                    i as int,
                    (b, val as int),
                ));
            }
        } else {
            proof {
                assert(position_minimums_view(before)[i as int] == (b, before[i as int].1 as int));
                assert(position_minimums_view(before).update(
                    i as int,
                    (b, position_minimums_view(before)[i as int].1),
                ) =~= position_minimums_view(before));
            }
        }
    } else {
        v.push((b, val));
        proof {
            assert(position_minimums_view(v@) =~= position_minimums_view(before).push(
                (b, val as int),
            ));
        }
    }
}

/// **Each buffer's least place** over the tokens `ts`.
pub fn find_position_minimums(ts: &Vec<Tok>) -> (r: Vec<(u64, i128)>)
    requires
        widths_ok(ts@),
    ensures
        position_minimums_view(r@) == mins(ts@),
        ms_small(r@),
{
    let mut v: Vec<(u64, i128)> = Vec::new();
    let mut n: usize = 0;
    proof {
        assert(position_minimums_view(v@) =~= mins(ts@.take(0)));
    }
    while n < ts.len()
        invariant
            n <= ts@.len(),
            widths_ok(ts@),
            position_minimums_view(v@) == mins(ts@.take(n as int)),
            ms_small(v@),
        decreases ts@.len() - n,
    {
        let ghost before = v@;
        let t = ts[n];
        if let Tok::Position(b, w, c) = t {
            add_position_minimum(&mut v, b, w, c);
        }
        proof {
            assert(position_minimums_view(v@) == mins_step(position_minimums_view(before), t));
            let tk = ts@.take(n as int + 1);
            assert(tk.drop_last() =~= ts@.take(n as int));
            assert(tk.last() == ts@[n as int]);
        }
        n += 1;
    }
    proof {
        assert(ts@.take(ts@.len() as int) =~= ts@);
    }
    v
}

/// `m / ALIGN`, rounded down (the spec's `/` on `int`).
fn floor_align(m: i128) -> (q: i128)
    requires
        -73786976294838206464 <= m <= 73786976294838206464,
    ensures
        q as int == m as int / ALIGN as int,
        -288230376151711744 <= q <= 288230376151711744,
{
    if m >= 0 {
        m / 256
    } else {
        let p = (-m + 255) / 256;
        assert(-p == m as int / 256);
        -p
    }
}

/// Position `c` of width `w` in buffer `b`, moved by the shifts of `ms`; `None` if it leaves `i64`.
fn shift_position(ms: &Vec<(u64, i128)>, b: u64, w: u64, c: u64) -> (r: Option<u64>)
    requires
        ms_small(ms@),
        w == 1 || w == 4 || w == 8,
    ensures
        r matches Some(x) ==> x == moved(position_minimums_view(ms@), b, w, c),
{
    let ghost m = position_minimums_view(ms@);
    let i = find_min(ms, b);
    proof {
        lemma_mins_find(m, b, 0);
    }
    let q: i128 = if i < ms.len() {
        floor_align(ms[i].1)
    } else {
        0
    };
    let ci = c as i64 as i128;
    let v: i128 = if w == 1 {
        ci - q * 256
    } else if w == 4 {
        ci - q * 64
    } else {
        ci - q * 32
    };
    if v < i64::MIN as i128 || v > i64::MAX as i128 {
        return None;
    }
    proof {
        let qi = q as int;
        assert(shift(m, b) == qi * 256);
        assert(shift(m, b) / w as int == if w == 1 {
            qi * 256
        } else if w == 4 {
            qi * 64
        } else {
            qi * 32
        });
        assert(v as int == (c as i64) as int - shift(m, b) / w as int);
    }
    Some(v as i64 as u64)
}

/// Appends the tokens `ts`, each index leaf renumbered by the list `v` and each position moved by
/// the shifts of the least-place list `ms`; false if a moved position leaves `i64` (the output is
/// then not used).
pub fn put_renamed(
    pol: &PolicyData,
    v: &Vec<(u64, u64)>,
    ms: &Vec<(u64, i128)>,
    ts: &Vec<Tok>,
    out: &mut Vec<Tok>,
) -> (ok: bool)
    requires
        reps_ok(*pol, v@),
        toks_ok(*pol, ts@),
        ms_small(ms@),
    ensures
        ok ==> final(out)@ == old(out)@ + ts@.map_values(
            |t: Tok| rtok(*pol, keys_of(*pol, v@), position_minimums_view(ms@), t),
        ),
{
    let ghost r = keys_of(*pol, v@);
    let ghost m = position_minimums_view(ms@);
    let ghost start = out@;
    let mut n: usize = 0;
    while n < ts.len()
        invariant
            n <= ts@.len(),
            r == keys_of(*pol, v@),
            m == position_minimums_view(ms@),
            reps_ok(*pol, v@),
            toks_ok(*pol, ts@),
            ms_small(ms@),
            out@ == start + ts@.take(n as int).map_values(|t: Tok| rtok(*pol, r, m, t)),
        decreases ts@.len() - n,
    {
        let t = ts[n];
        assert(tok_ok(*pol, ts@[n as int]));
        let u = match t {
            Tok::Index(k, x) => {
                let i = find_in(pol, v, k, x);
                Tok::Index(k, i as u64)
            },
            Tok::Position(b, w, c) => match shift_position(ms, b, w, c) {
                Some(x) => Tok::Leaf(x),
                None => return false,
            },
            _ => t,
        };
        out.push(u);
        proof {
            assert(u == rtok(*pol, r, m, t));
            assert(ts@.take(n as int + 1).map_values(|t: Tok| rtok(*pol, r, m, t)) =~= ts@.take(
                n as int,
            ).map_values(|t: Tok| rtok(*pol, r, m, t)).push(u));
        }
        n += 1;
    }
    proof {
        assert(ts@.take(ts@.len() as int) =~= ts@);
    }
    true
}

/// The keys of a buffer number and of an op or codec number.
pub proof fn lemma_key_kinds(pol: PolicyData, k: u64, x: u64)
    ensures
        k == K_BUFFER ==> key(pol, k, x) == Key::Num(k, x),
        k == K_OP && x < pol.ops@.len() ==> key(pol, k, x) == Key::Spec(
            k,
            pol.ops@[x as int].id@,
            pol.ops@[x as int].attributes@,
        ),
        k == K_CODEC && x < pol.codecs@.len() ==> key(pol, k, x) == Key::Spec(
            k,
            pol.codecs@[x as int].id@,
            pol.codecs@[x as int].attributes@,
        ),
        key(pol, k, x) is Spec ==> k == K_OP || k == K_CODEC,
        key(pol, k, x) is Num ==> key(pol, k, x) == Key::Num(k, x),
{
}

/// A list's pairs are `tok_ok`, and its keys are the pairs' keys.
pub proof fn lemma_list_view(pol: PolicyData, v: Seq<(u64, u64)>, i: int)
    requires
        reps_ok(pol, v),
        0 <= i < v.len(),
    ensures
        keys_of(pol, v).len() == v.len(),
        keys_of(pol, v)[i] == key(pol, v[i].0, v[i].1),
        tok_ok(pol, Tok::Index(v[i].0, v[i].1)),
        v[i].0 < INDEX_KIND_COUNT,
        v[i].0 == K_OP ==> v[i].1 < pol.ops@.len(),
        v[i].0 == K_CODEC ==> v[i].1 < pol.codecs@.len(),
{
    assert(tok_ok(pol, Tok::Index(v[i].0, v[i].1)));
}

/// The empty list's keys.
pub proof fn lemma_no_keys(pol: PolicyData)
    ensures
        keys_of(pol, Seq::<(u64, u64)>::empty()) == Seq::<Key>::empty(),
        reps_ok(pol, Seq::<(u64, u64)>::empty()),
{
    assert(keys_of(pol, Seq::<(u64, u64)>::empty()) =~= Seq::<Key>::empty());
}

/// The list's length is the number of its pairs.
pub proof fn lemma_keys_len(pol: PolicyData, v: Seq<(u64, u64)>)
    ensures
        keys_of(pol, v).len() == v.len(),
{
}

/// What `tok_ok` says of an index.
pub proof fn lemma_tok_ok(pol: PolicyData, k: u64, x: u64)
    requires
        tok_ok(pol, Tok::Index(k, x)),
    ensures
        k < INDEX_KIND_COUNT,
        k == K_OP ==> x < pol.ops@.len(),
        k == K_CODEC ==> x < pol.codecs@.len(),
{
}

} // verus!
