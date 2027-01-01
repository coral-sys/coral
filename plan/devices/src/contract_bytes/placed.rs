//! **A contract as its declaration has it, put into a plan**: the declaration numbers its buffers,
//! parameters, operators, formats and ranks from 0, and says every position from the first byte of
//! its own buffer. [`OriginData`] says which number of the plan stands for each and where in the
//! plan's buffer its own one begins. `placed` compares the two contracts token by token, so every
//! field of both; nothing is renumbered in silence, and no digest is read.
use super::contract::*;
use super::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// Where one buffer of a declared kernel lies: in a buffer of the plan, from a byte on. The byte
/// may hang on parameters of the plan and on nothing else.
pub struct RolePlace {
    /// The plan's buffer.
    pub buffer: BufferIx,
    /// The byte of it at which the kernel's own buffer begins.
    pub at: LinearData,
}

/// **Where a plan's contract comes from, as whoever made the plan says it**: a hint. A wrong one is
/// refused, and the statement says only that there is one.
pub struct OriginData {
    /// The kernel.
    pub name: String,
    /// Its variant.
    pub variant: u64,
    /// The sizes, in the variant's order.
    pub args: Vec<i64>,
    /// For each buffer of the declaration its place.
    pub places: Vec<RolePlace>,
    /// For each parameter of the declaration the plan's.
    pub params: Vec<ParamIx>,
    /// For each operator of the declaration its number in the plan.
    pub ops: Vec<u64>,
    /// The number formats: each a number of the declaration's own and the plan's.
    pub codecs: Vec<(u64, u64)>,
    /// For each rank of the declaration the plan's rank and device.
    pub cards: Vec<(u64, u64)>,
    /// Whether the plan's contract says what is computed. If not, it has the calls of the declared
    /// one and names no value.
    pub values: bool,
    /// Of a merged unit: its parts. Then nothing else here is read.
    pub join: Option<JoinOrigin>,
}

/// **Where the contract of a merged unit comes from, as whoever made the plan says it**: a hint,
/// like [`OriginData`]. A wrong one is refused.
pub struct JoinOrigin {
    /// The buffers that the parts were written for. Those that stay have the numbers of the merged
    /// plan, and those inside the unit come behind them.
    pub was: FrameData,
    /// The parts in their order, each with its contract and where that comes from.
    pub parts: Vec<UnitPart>,
}

/// One part of a [`JoinOrigin`].
pub struct UnitPart {
    /// Its contract, by the buffers of `was`.
    pub contract: ContractData,
    /// Where it comes from: a kernel, never a join.
    pub origin: OriginData,
}

/// The plan's number `y` stands for number `x` of kind `k` of the declaration. The number of a
/// kernel says nothing: its launch names the code by its digest. A communicator and a graph node
/// are the declaration's own.
pub closed spec fn stands_for(o: OriginData, k: u64, x: u64, y: u64) -> bool {
    let i = x as int;
    if k == K_BUFFER {
        x < o.places@.len() && o.places@[i].buffer.0 == y
    } else if k == K_PARAM {
        x < o.params@.len() && o.params@[i].0 == y
    } else if k == K_OP {
        x < o.ops@.len() && o.ops@[i] == y
    } else if k == K_CODEC {
        o.codecs@.contains((x, y))
    } else if k == K_RANK {
        x < o.cards@.len() && o.cards@[i].0 == y
    } else if k == K_DEVICE {
        x < o.cards@.len() && o.cards@[i].1 == y
    } else {
        k == K_KERNEL || x == y
    }
}

/// The kind of an index leaf that names a parameter by the plan's own number: the terms of a place
/// have those.
const K_OF_PLAN: u64 = 100;

/// Position `d` of the plan, counted in units of `w` bytes, is position `c` of the declaration's
/// buffer `b`, moved by the bytes at which that one begins.
pub closed spec fn moved_by(o: OriginData, b: u64, w: u64, c: u64, d: u64) -> bool {
    b < o.places@.len() && (d as i64 - c as i64) * w == o.places@[b as int].at.constant && (w == 1
        || o.places@[b as int].at.terms@.len() == 0)
}

/// Token `u` of the plan's contract is token `t` of the declaration's.
pub closed spec fn tok_placed(o: OriginData, t: Tok, u: Tok) -> bool {
    match (t, u) {
        (Tok::Leaf(x), Tok::Leaf(y)) => x == y,
        (Tok::Index(k, x), Tok::Index(j, y)) => if k == K_OF_PLAN {
            j == K_PARAM && x == y
        } else {
            k == j && stands_for(o, k, x, y)
        },
        (Tok::Position(b, w, c), Tok::Position(e, v, d)) => w == v && stands_for(o, K_BUFFER, b, e)
            && moved_by(o, b, w, c, d),
        (Tok::Open, Tok::Open) => true,
        (Tok::Close, Tok::Close) => true,
        _ => false,
    }
}

/// The tokens `us` are the tokens `ts`, put where `o` says.
pub closed spec fn toks_placed(o: OriginData, ts: Seq<Tok>, us: Seq<Tok>) -> bool {
    ts.len() == us.len() && forall|i: int|
        0 <= i < ts.len() ==> tok_placed(o, #[trigger] ts[i], us[i])
}

/// Each place of `o` hangs on parameters of the plan alone.
pub closed spec fn places_plain(o: OriginData) -> bool {
    forall|i: int|
        0 <= i < o.places@.len() ==> (#[trigger] o.places@[i]).at.stride_terms@.len() == 0
            && forall|j: int|
            0 <= j < o.places@[i].at.terms@.len() ==> (
            #[trigger] o.places@[i].at.terms@[j]).1 is Param
}

/// A term of a place, as a tree: a number times a parameter of the plan.
pub closed spec fn own_term(t: (i64, VarData)) -> KeyTree {
    KeyTree::Node(
        seq![
            KeyTree::Number(t.0 as u64),
            KeyTree::Node(seq![KeyTree::Number(1), KeyTree::Index(K_OF_PLAN, t.1->Param_0.0)]),
        ],
    )
}

/// The terms by which the place of buffer `b` moves.
pub closed spec fn own_terms(o: OriginData, b: u64) -> Seq<KeyTree> {
    if b < o.places@.len() {
        o.places@[b as int].at.terms@.map_values(|t: (i64, VarData)| own_term(t))
    } else {
        Seq::empty()
    }
}

/// `ts` are the parts of a position: its constant, its terms, and what follows.
pub closed spec fn is_position(ts: Seq<KeyTree>) -> bool {
    ts.len() >= 2 && ts[0] is Position && ts[1] is Node
}

/// **The declaration's tree with the terms of the places in it**: after the terms of each position
/// in a buffer stand those of the buffer's place. All else is as it was.
pub closed spec fn grown(o: OriginData, t: KeyTree) -> KeyTree
    decreases t, 1nat,
{
    match t {
        KeyTree::Node(ts) => if is_position(ts) {
            KeyTree::Node(
                ts.update(1, KeyTree::Node(ts[1]->Node_0 + own_terms(o, ts[0]->Position_0))),
            )
        } else {
            KeyTree::Node(grown_all(o, ts, 0))
        },
        _ => t,
    }
}

/// The same of the parts `ts` from `i` on.
pub closed spec fn grown_all(o: OriginData, ts: Seq<KeyTree>, i: nat) -> Seq<KeyTree>
    decreases ts, ts.len() - i,
{
    if i >= ts.len() {
        Seq::empty()
    } else {
        seq![grown(o, ts[i as int])] + grown_all(o, ts, i + 1)
    }
}

/// Contract `c` names no value: no input, no body, no output, and its item count is the plain
/// number 1.
pub closed spec fn names_no_value(c: ContractData) -> bool {
    let ContractData { events, items, inputs, body, outputs } = c;
    &&& inputs@.len() == 0 && body@.len() == 0 && outputs@.len() == 0
    &&& items.words@.len() == 0
    &&& items.linear.constant == 1 && items.linear.terms@.len() == 0
        && items.linear.stride_terms@.len() == 0
}

/// **Contract `c` of a plan is the declaration's contract `k`, put where `o` says**: the same
/// tokens in the same order, each number the one that stands for the declaration's, each position
/// moved by the one place of its buffer. So an argument, the view that it belongs to and the fact
/// about it can not move apart. A contract without values has the same events, compared alike, and
/// names none.
pub closed spec fn placed(o: OriginData, k: ContractData, c: ContractData) -> bool {
    &&& places_plain(o)
    &&& if o.values {
        toks_placed(o, enc(grown(o, tree_contract(k))), enc(tree_contract(c)))
    } else {
        names_no_value(c) && toks_placed(
            o,
            enc(grown(o, trees_event(k.events@))),
            enc(trees_event(c.events@)),
        )
    }
}

fn pair_in(all: &[(u64, u64)], x: u64, y: u64) -> (r: bool)
    ensures
        r == all@.contains((x, y)),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|j: int| 0 <= j < i ==> all@[j] != (x, y),
        decreases all@.len() - i,
    {
        if all[i].0 == x && all[i].1 == y {
            assert(all@[i as int] == (x, y));
            return true;
        }
        i += 1;
    }
    false
}

fn check_stands_for(o: &OriginData, k: u64, x: u64, y: u64) -> (r: bool)
    ensures
        r == stands_for(*o, k, x, y),
{
    if k == K_BUFFER {
        x < o.places.len() as u64 && o.places[x as usize].buffer.0 == y
    } else if k == K_PARAM {
        x < o.params.len() as u64 && o.params[x as usize].0 == y
    } else if k == K_OP {
        x < o.ops.len() as u64 && o.ops[x as usize] == y
    } else if k == K_CODEC {
        pair_in(o.codecs.as_slice(), x, y)
    } else if k == K_RANK {
        x < o.cards.len() as u64 && o.cards[x as usize].0 == y
    } else if k == K_DEVICE {
        x < o.cards.len() as u64 && o.cards[x as usize].1 == y
    } else {
        k == K_KERNEL || x == y
    }
}

fn check_position_moved_by(o: &OriginData, b: u64, w: u64, c: u64, d: u64) -> (r: bool)
    ensures
        r ==> moved_by(*o, b, w, c, d),
{
    if b >= o.places.len() as u64 {
        return false;
    }
    let by = d as i64 as i128 - c as i64 as i128;
    if w != 1 && !o.places[b as usize].at.terms.is_empty() {
        return false;
    }
    match by.checked_mul(w as i128) {
        Some(bytes) => bytes == o.places[b as usize].at.constant as i128,
        None => false,
    }
}

fn check_token_placed(o: &OriginData, t: Tok, u: Tok) -> (r: bool)
    ensures
        r ==> tok_placed(*o, t, u),
{
    match (t, u) {
        (Tok::Leaf(x), Tok::Leaf(y)) => x == y,
        (Tok::Index(k, x), Tok::Index(j, y)) => if k == K_OF_PLAN {
            j == K_PARAM && x == y
        } else {
            k == j && check_stands_for(o, k, x, y)
        },
        (Tok::Position(b, w, c), Tok::Position(e, v, d)) => w == v && check_stands_for(
            o,
            K_BUFFER,
            b,
            e,
        ) && check_position_moved_by(o, b, w, c, d),
        (Tok::Open, Tok::Open) => true,
        (Tok::Close, Tok::Close) => true,
        _ => false,
    }
}

fn check_token_list_placed(o: &OriginData, ts: &Vec<Tok>, us: &Vec<Tok>) -> (r: bool)
    ensures
        r ==> toks_placed(*o, ts@, us@),
{
    if ts.len() != us.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len() == us@.len(),
            forall|j: int| 0 <= j < i ==> tok_placed(*o, #[trigger] ts@[j], us@[j]),
        decreases ts@.len() - i,
    {
        if !check_token_placed(o, ts[i], us[i]) {
            return false;
        }
        i += 1;
    }
    true
}

fn check_places_plain(o: &OriginData) -> (r: bool)
    ensures
        r ==> places_plain(*o),
{
    let mut i: usize = 0;
    while i < o.places.len()
        invariant
            i <= o.places@.len(),
            forall|a: int|
                0 <= a < i ==> (#[trigger] o.places@[a]).at.stride_terms@.len() == 0 && forall|
                    j: int,
                |
                    0 <= j < o.places@[a].at.terms@.len() ==> (
                    #[trigger] o.places@[a].at.terms@[j]).1 is Param,
        decreases o.places@.len() - i,
    {
        let at = &o.places[i].at;
        if !at.stride_terms.is_empty() {
            return false;
        }
        let mut j: usize = 0;
        while j < at.terms.len()
            invariant
                j <= at.terms@.len(),
                forall|b: int| 0 <= b < j ==> (#[trigger] at.terms@[b]).1 is Param,
            decreases at.terms@.len() - j,
        {
            if !matches!(at.terms[j].1, VarData::Param(_)) {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

/// The tokens of `t` stand in `ts` from `i` on.
spec fn stands_at(ts: Seq<Tok>, i: int, t: KeyTree) -> bool {
    0 <= i && i + enc(t).len() <= ts.len() && ts.subrange(i, i + enc(t).len()) == enc(t)
}

/// The tokens of the parts `kids` from `n` on, and the end of their node, stand in `ts` from `i`
/// on.
spec fn parts_at(ts: Seq<Tok>, i: int, kids: Seq<KeyTree>, n: nat) -> bool {
    0 <= i && i + enc_from(kids, n).len() < ts.len() && ts.subrange(
        i,
        i + enc_from(kids, n).len() + 1,
    ) == enc_from(kids, n) + seq![Tok::Close]
}

/// A node's tokens are its start, its parts and its end.
proof fn lemma_opened(ts: Seq<Tok>, i: int, kids: Seq<KeyTree>)
    requires
        stands_at(ts, i, KeyTree::Node(kids)),
    ensures
        ts[i] == Tok::Open,
        parts_at(ts, i + 1, kids, 0),
        enc(KeyTree::Node(kids)).len() == enc_from(kids, 0).len() + 2,
{
    lemma_enc_node(kids);
    let whole = enc(KeyTree::Node(kids));
    let inner = enc_from(kids, 0);
    assert(whole.len() == inner.len() + 2);
    assert(ts.subrange(i, i + whole.len())[0] == ts[i]);
    assert(ts.subrange(i + 1, i + 1 + inner.len() + 1) =~= whole.subrange(1, whole.len() as int));
    assert(whole.subrange(1, whole.len() as int) =~= inner + seq![Tok::Close]);
}

/// The next part, or the end.
proof fn lemma_next(ts: Seq<Tok>, i: int, kids: Seq<KeyTree>, n: nat)
    requires
        parts_at(ts, i, kids, n),
        n <= kids.len(),
    ensures
        n == kids.len() ==> ts[i] == Tok::Close && enc_from(kids, n).len() == 0,
        n < kids.len() ==> ts[i] != Tok::Close && ts[i] == enc(kids[n as int])[0] && stands_at(
            ts,
            i,
            kids[n as int],
        ) && parts_at(ts, i + enc(kids[n as int]).len(), kids, n + 1) && enc_from(kids, n).len()
            == enc(kids[n as int]).len() + enc_from(kids, n + 1).len(),
{
    lemma_from_unfold(kids, n);
    let part = ts.subrange(i, i + enc_from(kids, n).len() + 1);
    assert(part[0] == ts[i]);
    if n < kids.len() {
        let (t, rest) = (enc(kids[n as int]), enc_from(kids, n + 1));
        lemma_first(kids[n as int]);
        assert(ts.subrange(i, i + t.len()) =~= part.subrange(0, t.len() as int));
        assert(part.subrange(0, t.len() as int) =~= t);
        assert(ts.subrange(i + t.len(), i + t.len() + rest.len() + 1) =~= part.subrange(
            t.len() as int,
            part.len() as int,
        ));
        assert(part.subrange(t.len() as int, part.len() as int) =~= rest + seq![Tok::Close]);
    }
}

/// By how much token `u` changes how many nodes are open.
spec fn opens(u: Tok) -> int {
    match u {
        Tok::Open => 1int,
        Tok::Close => -1int,
        _ => 0int,
    }
}

/// One token more of a tree's: how many nodes are open after it, and that the tree has ended when
/// none is.
proof fn lemma_one_more(start: Seq<Tok>, whole: Seq<Tok>, n: int)
    requires
        ends_once(whole),
        0 <= n < whole.len(),
    ensures
        depth(whole.take(n + 1)) == depth(whole.take(n)) + opens(whole[n]),
        depth(whole.take(n + 1)) >= 0,
        depth(whole.take(n + 1)) == 0 <==> n + 1 == whole.len(),
        (start + whole.take(n)).push(whole[n]) == start + whole.take(n + 1),
        n + 1 == whole.len() ==> whole.take(n + 1) == whole,
{
    let now = whole.take(n + 1);
    assert(now.drop_last() =~= whole.take(n) && now.last() == whole[n]);
    assert((start + whole.take(n)).push(whole[n]) =~= start + now);
    if n + 1 == whole.len() {
        assert(now =~= whole);
    }
}

/// Puts the tree that stands at `i` after `out` as it is, and gives the place after it: a tree ends
/// where its first node has ended.
fn put_same(ts: &Vec<Tok>, i: usize, t: Ghost<KeyTree>, out: &mut Vec<Tok>) -> (j: usize)
    requires
        stands_at(ts@, i as int, t@),
    ensures
        j == i + enc(t@).len(),
        final(out)@ == old(out)@ + enc(t@),
{
    let len = ts.len();
    let ghost start = out@;
    let ghost whole = enc(t@);
    let mut j: usize = i;
    let mut deep: usize = 0;
    proof {
        lemma_first(t@);
        lemma_depth_first(t@);
        assert(whole.take(0) =~= Seq::<Tok>::empty());
        assert(out@ =~= start + whole.take(0));
    }
    loop
        invariant
            start == old(out)@,
            len == ts@.len(),
            whole == enc(t@),
            i + whole.len() <= len,
            ts@.subrange(i as int, i + whole.len()) == whole,
            ends_once(whole),
            i <= j,
            j - i < whole.len(),
            deep == depth(whole.take(j - i)),
            deep <= j - i,
            out@ == start + whole.take(j - i),
        decreases whole.len() - (j - i),
    {
        let u = ts[j];
        proof {
            assert(ts@.subrange(i as int, i + whole.len())[j - i] == ts@[j as int]);
            lemma_one_more(start, whole, j - i);
        }
        out.push(u);
        match u {
            Tok::Open => {
                deep += 1;
            },
            Tok::Close => {
                deep -= 1;
            },
            _ => {},
        }
        j += 1;
        if deep == 0 {
            return j;
        }
    }
}

/// How many nodes of `s` have begun and not ended.
spec fn depth(s: Seq<Tok>) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        depth(s.drop_last()) + opens(s.last())
    }
}

/// `s` ends when its first node has ended, and not before.
spec fn ends_once(s: Seq<Tok>) -> bool {
    depth(s) == 0 && forall|n: int| 0 < n < s.len() ==> depth(#[trigger] s.take(n)) > 0
}

proof fn lemma_depth_join(a: Seq<Tok>, b: Seq<Tok>)
    ensures
        depth(a + b) == depth(a) + depth(b),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
    } else {
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        lemma_depth_join(a, b.drop_last());
    }
}

/// One token alone is as deep as it opens.
proof fn lemma_depth_one(u: Tok)
    ensures
        depth(seq![u]) == opens(u),
{
    reveal_with_fuel(depth, 2);
    assert(seq![u].drop_last() =~= Seq::<Tok>::empty());
}

/// Tokens that never end more than they begin, with a node's start before them and its end behind
/// them: they end with that end, and not before.
proof fn lemma_between_ends(inner: Seq<Tok>)
    requires
        depth(inner) == 0,
        forall|n: int| 0 <= n <= inner.len() ==> depth(#[trigger] inner.take(n)) >= 0,
    ensures
        ends_once(seq![Tok::Open] + inner + seq![Tok::Close]),
{
    let (open, close) = (seq![Tok::Open], seq![Tok::Close]);
    let s = open + inner + close;
    lemma_depth_one(Tok::Open);
    lemma_depth_one(Tok::Close);
    lemma_depth_join(open, inner);
    lemma_depth_join(open + inner, close);
    assert forall|n: int| 0 < n < s.len() implies depth(#[trigger] s.take(n)) > 0 by {
        assert(s.take(n) =~= open + inner.take(n - 1));
        lemma_depth_join(open, inner.take(n - 1));
    }
}

/// A tree's tokens end when its first node has ended.
proof fn lemma_depth_first(t: KeyTree)
    ensures
        ends_once(enc(t)),
    decreases t, 1nat,
{
    match t {
        KeyTree::Number(x) => {
            lemma_enc_leaf(x);
            lemma_depth_one(Tok::Leaf(x));
        },
        KeyTree::Index(k, x) => {
            lemma_enc_index(k, x);
            lemma_depth_one(Tok::Index(k, x));
        },
        KeyTree::Position(b, w, c) => {
            lemma_enc_pos(b, w, c);
            lemma_depth_one(Tok::Position(b, w, c));
        },
        KeyTree::Node(ts) => {
            lemma_enc_node(ts);
            lemma_depth_parts(ts, 0);
            lemma_between_ends(enc_from(ts, 0));
        },
    }
}

/// The parts of a node never end more than they begin.
proof fn lemma_depth_parts(ts: Seq<KeyTree>, i: nat)
    ensures
        depth(enc_from(ts, i)) == 0,
        forall|n: int|
            0 <= n <= enc_from(ts, i).len() ==> depth(#[trigger] enc_from(ts, i).take(n)) >= 0,
    decreases ts, ts.len() - i,
{
    lemma_from_unfold(ts, i);
    let s = enc_from(ts, i);
    if i < ts.len() {
        let (a, b) = (enc(ts[i as int]), enc_from(ts, i + 1));
        lemma_depth_first(ts[i as int]);
        lemma_depth_parts(ts, i + 1);
        lemma_depth_join(a, b);
        assert forall|n: int| 0 <= n <= s.len() implies depth(#[trigger] s.take(n)) >= 0 by {
            if n <= a.len() {
                assert(s.take(n) =~= a.take(n));
                if n == a.len() {
                    assert(a.take(n) =~= a);
                } else if n == 0 {
                    assert(a.take(n) =~= Seq::<Tok>::empty());
                }
            } else {
                assert(s.take(n) =~= a + b.take(n - a.len()));
                lemma_depth_join(a, b.take(n - a.len()));
            }
        }
    } else {
        assert forall|n: int| 0 <= n <= s.len() implies depth(#[trigger] s.take(n)) >= 0 by {
            assert(s.take(n) =~= Seq::<Tok>::empty());
        }
    }
}

/// Puts the terms of the place of buffer `b` after `out`.
fn put_own_terms(o: &OriginData, b: u64, out: &mut Vec<Tok>)
    requires
        places_plain(*o),
    ensures
        final(out)@ == old(out)@ + enc_from(own_terms(*o, b), 0),
{
    let ghost start = out@;
    proof {
        lemma_from_unfold(Seq::<KeyTree>::empty(), 0);
        assert(start + Seq::<Tok>::empty() =~= start);
    }
    if b >= o.places.len() as u64 {
        assert(own_terms(*o, b) =~= Seq::<KeyTree>::empty());
        return;
    }
    let terms = &o.places[b as usize].at.terms;
    let ghost all = own_terms(*o, b);
    let mut j: usize = 0;
    assert(all.take(0) =~= Seq::<KeyTree>::empty());
    while j < terms.len()
        invariant
            places_plain(*o),
            b < o.places@.len(),
            *terms == o.places@[b as int].at.terms,
            all == own_terms(*o, b),
            all.len() == terms@.len(),
            j <= terms@.len(),
            out@ == start + enc_from(all.take(j as int), 0),
        decreases terms@.len() - j,
    {
        let (by, var) = &terms[j];
        assert(o.places@[b as int].at.terms@[j as int].1 is Param);
        let p = match var {
            VarData::Param(p) => p.0,
            _ => 0,
        };
        let ghost had = out@;
        out.push(Tok::Open);
        out.push(Tok::Leaf(*by as u64));
        out.push(Tok::Open);
        out.push(Tok::Leaf(1));
        out.push(Tok::Index(K_OF_PLAN, p));
        out.push(Tok::Close);
        out.push(Tok::Close);
        proof {
            let t = own_term(terms@[j as int]);
            assert(all[j as int] == t);
            lemma_own_term(terms@[j as int]);
            assert(out@ =~= had + enc(t));
            assert(all.take(j + 1) =~= all.take(j as int).push(t));
            lemma_from_push(all.take(j as int), t, 0);
            assert(out@ =~= start + enc_from(all.take(j + 1), 0));
        }
        j += 1;
    }
    assert(all.take(j as int) =~= all);
}

proof fn lemma_own_term(t: (i64, VarData))
    ensures
        enc(own_term(t)) == seq![
            Tok::Open,
            Tok::Leaf(t.0 as u64),
            Tok::Open,
            Tok::Leaf(1),
            Tok::Index(K_OF_PLAN, t.1->Param_0.0),
            Tok::Close,
            Tok::Close,
        ],
{
    let (n, p) = (t.0 as u64, t.1->Param_0.0);
    let inner = seq![KeyTree::Number(1), KeyTree::Index(K_OF_PLAN, p)];
    let outer = seq![KeyTree::Number(n), KeyTree::Node(inner)];
    lemma_enc_leaf(1);
    lemma_enc_index(K_OF_PLAN, p);
    lemma_from_unfold(inner, 0);
    lemma_from_unfold(inner, 1);
    lemma_from_unfold(inner, 2);
    lemma_enc_node(inner);
    assert(enc(KeyTree::Node(inner)) =~= seq![
        Tok::Open,
        Tok::Leaf(1),
        Tok::Index(K_OF_PLAN, p),
        Tok::Close,
    ]);
    lemma_enc_leaf(n);
    lemma_from_unfold(outer, 0);
    lemma_from_unfold(outer, 1);
    lemma_from_unfold(outer, 2);
    lemma_enc_node(outer);
    assert(enc(KeyTree::Node(outer)) =~= seq![
        Tok::Open,
        Tok::Leaf(n),
        Tok::Open,
        Tok::Leaf(1),
        Tok::Index(K_OF_PLAN, p),
        Tok::Close,
        Tok::Close,
    ]);
}

/// The tokens of parts, one joined list after another.
proof fn lemma_from_join(a: Seq<KeyTree>, b: Seq<KeyTree>)
    ensures
        enc_from(a + b, 0) == enc_from(a, 0) + enc_from(b, 0),
    decreases b.len(),
{
    if b.len() == 0 {
        lemma_from_unfold(b, 0);
        assert(a + b =~= a);
        assert(enc_from(a, 0) + enc_from(b, 0) =~= enc_from(a, 0));
    } else {
        let (front, x) = (b.drop_last(), b.last());
        assert(b =~= front.push(x) && a + b =~= (a + front).push(x));
        lemma_from_join(a, front);
        lemma_from_push(a + front, x, 0);
        lemma_from_push(front, x, 0);
        assert(enc_from(a, 0) + enc_from(front, 0) + enc(x) =~= enc_from(a, 0) + (enc_from(front, 0)
            + enc(x)));
    }
}

/// What the first token says of a tree.
proof fn lemma_kind(t: KeyTree)
    ensures
        enc(t).len() >= 1,
        t is Node <==> enc(t)[0] == Tok::Open,
        t is Position <==> enc(t)[0] is Position,
        enc(t)[0] matches Tok::Position(b, _, _) ==> t->Position_0 == b && enc(t).len() == 1,
{
    match t {
        KeyTree::Number(x) => lemma_enc_leaf(x),
        KeyTree::Index(k, x) => lemma_enc_index(k, x),
        KeyTree::Position(b, w, c) => lemma_enc_pos(b, w, c),
        KeyTree::Node(ts) => lemma_enc_node(ts),
    }
}

/// Each part of a node that is no position is grown by itself.
proof fn lemma_grown_all(o: OriginData, ts: Seq<KeyTree>, i: nat)
    requires
        i <= ts.len(),
    ensures
        grown_all(o, ts, i).len() == ts.len() - i,
        forall|a: int|
            0 <= a < ts.len() - i ==> #[trigger] grown_all(o, ts, i)[a] == grown(o, ts[a + i]),
    decreases ts.len() - i,
{
    if i < ts.len() {
        lemma_grown_all(o, ts, i + 1);
        let rest = grown_all(o, ts, i + 1);
        assert forall|a: int| 0 <= a < ts.len() - i implies #[trigger] grown_all(o, ts, i)[a]
            == grown(o, ts[a + i]) by {
            if a > 0 {
                assert(grown_all(o, ts, i)[a] == rest[a - 1]);
            }
        }
    }
}

/// Puts the parts `kids` from `n` on, which stand at `i`, after `out` as they are, and gives the
/// place of their node's end.
fn put_rest(
    ts: &Vec<Tok>,
    i: usize,
    kids: Ghost<Seq<KeyTree>>,
    n: Ghost<nat>,
    out: &mut Vec<Tok>,
) -> (j: usize)
    requires
        n@ <= kids@.len(),
        parts_at(ts@, i as int, kids@, n@),
    ensures
        j == i + enc_from(kids@, n@).len(),
        final(out)@ == old(out)@ + enc_from(kids@, n@),
{
    let ghost start = out@;
    let ghost all = enc_from(kids@, n@);
    let ghost mut m: nat = n@;
    let mut j: usize = i;
    assert(all.take(0) =~= Seq::<Tok>::empty());
    assert(out@ =~= start + all.take(0));
    loop
        invariant_except_break
            n@ <= m <= kids@.len(),
            all == enc_from(kids@, n@),
            i <= j,
            j - i <= all.len(),
            all.subrange(j - i, all.len() as int) == enc_from(kids@, m),
            parts_at(ts@, j as int, kids@, m),
            out@ == start + all.take(j - i),
        ensures
            j == i + all.len(),
            out@ == start + all,
        decreases kids@.len() - m,
    {
        proof {
            lemma_next(ts@, j as int, kids@, m);
        }
        let ended = matches!(ts[j], Tok::Close);
        if ended {
            proof {
                assert(m == kids@.len());
                assert(all.subrange(j - i, all.len() as int).len() == 0);
                assert(all.take(j - i) =~= all);
            }
            break;
        }
        let ghost kid = kids@[m as int];
        let ghost had = j - i;
        j = put_same(ts, j, Ghost(kid), out);
        proof {
            lemma_from_unfold(kids@, m);
            let tail = all.subrange(had, all.len() as int);
            assert(tail == enc(kid) + enc_from(kids@, m + 1));
            assert(all.take(j - i) =~= all.take(had) + tail.take(enc(kid).len() as int));
            assert(tail.take(enc(kid).len() as int) =~= enc(kid));
            assert(all.subrange(j - i, all.len() as int) =~= tail.subrange(
                enc(kid).len() as int,
                tail.len() as int,
            ));
            assert(tail.subrange(enc(kid).len() as int, tail.len() as int) =~= enc_from(
                kids@,
                m + 1,
            ));
            assert(out@ =~= start + all.take(j - i));
            m = m + 1;
        }
    }
    j
}

/// Puts the terms `terms` of a position in buffer `b`, whose node stands at `i`, after `out`, and
/// after them those of the buffer's place; gives the place after the node.
fn put_terms(
    o: &OriginData,
    ts: &Vec<Tok>,
    i: usize,
    b: u64,
    terms: Ghost<Seq<KeyTree>>,
    out: &mut Vec<Tok>,
) -> (j: usize)
    requires
        places_plain(*o),
        stands_at(ts@, i as int, KeyTree::Node(terms@)),
    ensures
        j == i + enc(KeyTree::Node(terms@)).len(),
        final(out)@ == old(out)@ + enc(KeyTree::Node(terms@ + own_terms(*o, b))),
{
    let ghost start = out@;
    let ghost more = own_terms(*o, b);
    let j = put_same(ts, i, Ghost(KeyTree::Node(terms@)), out);
    proof {
        lemma_enc_node(terms@);
        assert(out@ =~= start + seq![Tok::Open] + enc_from(terms@, 0) + seq![Tok::Close]);
        assert(out@.last() == Tok::Close);
    }
    out.pop();
    assert(out@ =~= start + seq![Tok::Open] + enc_from(terms@, 0));
    put_own_terms(o, b, out);
    out.push(Tok::Close);
    proof {
        lemma_from_join(terms@, more);
        lemma_enc_node(terms@ + more);
        lemma_node_joined(start, enc_from(terms@, 0), enc_from(more, 0));
        assert(out@ =~= start + seq![Tok::Open] + enc_from(terms@, 0) + enc_from(more, 0) + seq![
            Tok::Close,
        ]);
    }
    j
}

/// A node's start, two stretches and its end after `start`, one by one or as one.
proof fn lemma_node_joined(start: Seq<Tok>, a: Seq<Tok>, b: Seq<Tok>)
    ensures
        start + seq![Tok::Open] + a + b + seq![Tok::Close] == start + (seq![Tok::Open] + (a + b)
            + seq![Tok::Close]),
{
    assert(start + seq![Tok::Open] + a + b + seq![Tok::Close] =~= start + (seq![Tok::Open] + (a + b)
        + seq![Tok::Close]));
}

/// The tokens of a position with the terms of its place in it: its start, its constant, its terms,
/// and what follows as it was.
proof fn lemma_position(o: OriginData, kids: Seq<KeyTree>)
    requires
        is_position(kids),
    ensures
        enc(grown(o, KeyTree::Node(kids))) == seq![Tok::Open] + (enc(kids[0]) + enc(
            KeyTree::Node(kids[1]->Node_0 + own_terms(o, kids[0]->Position_0)),
        ) + enc_from(kids, 2)) + seq![Tok::Close],
{
    let new = KeyTree::Node(kids[1]->Node_0 + own_terms(o, kids[0]->Position_0));
    let want = kids.update(1, new);
    lemma_from_unfold(want, 0);
    lemma_from_unfold(want, 1);
    lemma_from_same(want, kids, 2);
    lemma_enc_node(want);
    assert(enc_from(want, 0) =~= enc(kids[0]) + enc(new) + enc_from(kids, 2));
}

/// Puts a position, whose parts `kids` stand at `i`, after `out` with the terms of its buffer's
/// place in it.
fn put_position(
    o: &OriginData,
    ts: &Vec<Tok>,
    i: usize,
    kids: Ghost<Seq<KeyTree>>,
    out: &mut Vec<Tok>,
) -> (j: usize)
    requires
        places_plain(*o),
        is_position(kids@),
        parts_at(ts@, i as int, kids@, 0),
    ensures
        j == i + enc_from(kids@, 0).len() + 1,
        final(out)@ == old(out)@ + enc(grown(*o, KeyTree::Node(kids@))),
{
    let len = ts.len();
    assert(i + enc_from(kids@, 0).len() < len);
    let ghost start = out@;
    let ghost terms = kids@[1]->Node_0;
    proof {
        lemma_next(ts@, i as int, kids@, 0);
        lemma_kind(kids@[0]);
        lemma_next(ts@, i + 1, kids@, 1);
    }
    let first = ts[i];
    let b = match first {
        Tok::Position(b, _, _) => b,
        _ => 0,
    };
    out.push(Tok::Open);
    out.push(first);
    let ghost head = enc(kids@[0]);
    let ghost new = enc(KeyTree::Node(terms + own_terms(*o, b)));
    let ghost rest = enc_from(kids@, 2);
    assert(head =~= seq![first]);
    assert(out@ =~= start + seq![Tok::Open] + head);
    let at = put_terms(o, ts, i + 1, b, Ghost(terms), out);
    let end = put_rest(ts, at, kids, Ghost(2), out);
    out.push(Tok::Close);
    proof {
        lemma_position(*o, kids@);
        lemma_three_joined(start, head, new, rest);
        assert(out@ =~= start + seq![Tok::Open] + head + new + rest + seq![Tok::Close]);
    }
    end + 1
}

/// A node's start, three stretches and its end after `start`, one by one or as one.
proof fn lemma_three_joined(start: Seq<Tok>, a: Seq<Tok>, b: Seq<Tok>, c: Seq<Tok>)
    ensures
        start + seq![Tok::Open] + a + b + c + seq![Tok::Close] == start + (seq![Tok::Open] + (a + b
            + c) + seq![Tok::Close]),
{
    assert(start + seq![Tok::Open] + a + b + c + seq![Tok::Close] =~= start + (seq![Tok::Open] + (a
        + b + c) + seq![Tok::Close]));
}

/// Parts that are the same from `i` on have the same tokens from there.
proof fn lemma_from_same(a: Seq<KeyTree>, b: Seq<KeyTree>, i: nat)
    requires
        a.len() == b.len(),
        forall|n: int| i <= n < a.len() ==> a[n] == b[n],
    ensures
        enc_from(a, i) == enc_from(b, i),
    decreases a.len() - i,
{
    lemma_from_unfold(a, i);
    lemma_from_unfold(b, i);
    if i < a.len() {
        lemma_from_same(a, b, i + 1);
    }
}

/// Puts the parts `kids`, which stand at `i`, after `out`, each with the terms of the places in it,
/// and gives the place of their node's end.
fn put_parts(
    o: &OriginData,
    ts: &Vec<Tok>,
    i: usize,
    kids: Ghost<Seq<KeyTree>>,
    out: &mut Vec<Tok>,
) -> (j: usize)
    requires
        places_plain(*o),
        parts_at(ts@, i as int, kids@, 0),
        old(out)@.len() > 0 && old(out)@.last() == Tok::Open,
    ensures
        j == i + enc_from(kids@, 0).len(),
        final(out)@ == old(out)@ + enc_from(grown_all(*o, kids@, 0), 0),
    decreases kids@, 0nat,
{
    let ghost start = out@.drop_last();
    let ghost want = grown_all(*o, kids@, 0);
    let ghost all = enc_from(kids@, 0).len();
    let ghost mut n: nat = 0;
    let mut j: usize = i;
    proof {
        lemma_grown_all(*o, kids@, 0);
        assert(out@ =~= start + seq![Tok::Open]);
        lemma_open(start, out@);
        assert(want.take(0) =~= Seq::<KeyTree>::empty());
    }
    loop
        invariant_except_break
            places_plain(*o),
            want.len() == kids@.len(),
            forall|a: int| 0 <= a < kids@.len() ==> #[trigger] want[a] == grown(*o, kids@[a]),
            n <= kids@.len(),
            parts_at(ts@, j as int, kids@, n),
            j + enc_from(kids@, n).len() == i + all,
            out@ == start + seq![Tok::Open] + enc_from(want.take(n as int), 0),
        ensures
            j == i + all,
            out@ == start + seq![Tok::Open] + enc_from(want, 0),
        decreases kids@.len() - n,
    {
        proof {
            lemma_next(ts@, j as int, kids@, n);
        }
        let ended = matches!(ts[j], Tok::Close);
        if ended {
            proof {
                assert(want.take(n as int) =~= want);
            }
            break;
        }
        let ghost before = out@;
        j = put_grown(o, ts, j, Ghost(kids@[n as int]), out);
        proof {
            lemma_push_step(start, want.take(n as int), want[n as int], before, out@);
            assert(want.take(n as int + 1) =~= want.take(n as int).push(want[n as int]));
            n = n + 1;
        }
    }
    j
}

/// Puts the tree that stands at `i` after `out` with the terms of the places in it (`grown`), and
/// gives the place after it.
fn put_grown(o: &OriginData, ts: &Vec<Tok>, i: usize, t: Ghost<KeyTree>, out: &mut Vec<Tok>) -> (j:
    usize)
    requires
        places_plain(*o),
        stands_at(ts@, i as int, t@),
    ensures
        j == i + enc(t@).len(),
        final(out)@ == old(out)@ + enc(grown(*o, t@)),
    decreases t@, 1nat,
{
    let len = ts.len();
    let ghost start = out@;
    proof {
        lemma_kind(t@);
        assert(ts@.subrange(i as int, i + enc(t@).len())[0] == ts@[i as int]);
        assert(i + enc(t@).len() <= len);
    }
    if !matches!(ts[i], Tok::Open) {
        return put_same(ts, i, t, out);
    }
    let ghost kids = t@->Node_0;
    proof {
        lemma_opened(ts@, i as int, kids);
        lemma_next(ts@, i + 1, kids, 0);
        if kids.len() > 0 {
            lemma_kind(kids[0]);
            lemma_next(ts@, i + 1 + enc(kids[0]).len(), kids, 1);
            if kids.len() > 1 {
                lemma_kind(kids[1]);
            }
        }
    }
    let position = matches!(ts[i + 1], Tok::Position(_, _, _)) && matches!(ts[i + 2], Tok::Open);
    assert(position == is_position(kids));
    if position {
        return put_position(o, ts, i + 1, Ghost(kids), out);
    }
    let ghost want = grown_all(*o, kids, 0);
    out.push(Tok::Open);
    let j = put_parts(o, ts, i + 1, Ghost(kids), out);
    out.push(Tok::Close);
    proof {
        lemma_enc_node(want);
        assert(grown(*o, t@) == KeyTree::Node(want));
        assert(out@ =~= start + enc(KeyTree::Node(want)));
    }
    j + 1
}

/// The tokens `ts` of the tree `t` with the terms of the places in it.
fn grown_toks(o: &OriginData, ts: &Vec<Tok>, t: Ghost<KeyTree>) -> (r: Vec<Tok>)
    requires
        places_plain(*o),
        ts@ == enc(t@),
    ensures
        r@ == enc(grown(*o, t@)),
{
    let mut out: Vec<Tok> = Vec::new();
    assert(ts@.subrange(0, enc(t@).len() as int) =~= enc(t@));
    let _ = put_grown(o, ts, 0, t, &mut out);
    assert(out@ =~= enc(grown(*o, t@)));
    out
}

fn check_names_no_value(c: &ContractData) -> (r: bool)
    ensures
        r == names_no_value(*c),
{
    let one = &c.items.linear;
    c.inputs.is_empty() && c.body.is_empty() && c.outputs.is_empty() && c.items.words.is_empty()
        && one.constant == 1 && one.terms.is_empty() && one.stride_terms.is_empty()
}

/// **The tokens of a declaration's contract**, made once for all the contracts that a plan has of
/// it ([`check_contract_placed`]).
pub struct DeclaredTokens {
    /// Of the whole contract, for a plan's contract that says what is computed.
    whole: Vec<Tok>,
    /// Of its events alone, for one that names no value.
    events: Vec<Tok>,
}

impl DeclaredTokens {
    /// They are those of contract `k`.
    pub closed spec fn are_of(self, k: ContractData) -> bool {
        self.whole@ == enc(tree_contract(k)) && self.events@ == enc(trees_event(k.events@))
    }

    /// The tokens of `k`.
    pub fn of(k: &ContractData) -> (r: Self)
        ensures
            r.are_of(*k),
    {
        let mut events: Vec<Tok> = Vec::new();
        put_events(&mut events, &k.events);
        assert(events@ =~= enc(trees_event(k.events@)));
        DeclaredTokens { whole: contract_tokens(k), events }
    }
}

/// Whether contract `c` is the declaration's contract `k`, whose tokens are `declared`, put where
/// `o` says. Linear in their size.
pub fn check_contract_placed(
    o: &OriginData,
    declared: &DeclaredTokens,
    c: &ContractData,
    Ghost(k): Ghost<ContractData>,
) -> (r: bool)
    requires
        declared.are_of(k),
    ensures
        r ==> placed(*o, k, *c),
{
    if !check_places_plain(o) {
        return false;
    }
    if o.values {
        return check_token_list_placed(
            o,
            &grown_toks(o, &declared.whole, Ghost(tree_contract(k))),
            &contract_tokens(c),
        );
    }
    if !check_names_no_value(c) {
        return false;
    }
    let mut us: Vec<Tok> = Vec::new();
    put_events(&mut us, &c.events);
    assert(us@ =~= enc(trees_event(c.events@)));
    check_token_list_placed(o, &grown_toks(o, &declared.events, Ghost(trees_event(k.events@))), &us)
}

} // verus!
