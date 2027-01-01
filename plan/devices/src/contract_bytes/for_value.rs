//! **What a launch asks for the value alone** (`DeclaredKernel::for_value`), left out of a contract
//! that names no value. The declaration marks such a fact. A plan that states what is computed has
//! to ask it, and one that states no value has to leave it out (`placed`). No length that the
//! declaration states may rest on it (`declared::lengths`).
#[cfg(verus_keep_ghost)]
use super::events::tree_event_unmarked;
use super::events::put_event_unmarked;
use super::views::put_assert;
use super::*;
use coral_plan_analysis::copies::copy_fact;
use coral_plan_ir::data::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The fact `a` is one of `marked`: they say the same, word for word.
pub closed spec fn is_marked(a: AssertData, marked: Seq<AssertData>) -> bool {
    exists|i: int| 0 <= i < marked.len() && tree_assert(#[trigger] marked[i]) == tree_assert(a)
}

/// Where nothing is marked no fact is.
pub proof fn lemma_none_marked(a: AssertData, marked: Seq<AssertData>)
    requires
        marked.len() == 0,
    ensures
        !is_marked(a, marked),
{
}

/// The facts `pre` are ones that `asks` has, and none of them is among `marked`.
pub closed spec fn asked_unmarked(
    pre: Seq<AssertData>,
    asks: Seq<AssertData>,
    marked: Seq<AssertData>,
) -> bool {
    forall|i: int|
        0 <= i < pre.len() ==> exists|j: int|
            0 <= j < asks.len() && !is_marked(asks[j], marked) && (#[trigger] pre[i]).den() == (
            #[trigger] asks[j]).den()
}

/// Those of the facts `asks` that are not among `marked`, in their order.
pub closed spec fn unmarked(asks: Seq<AssertData>, marked: Seq<AssertData>) -> Seq<AssertData>
    decreases asks.len(),
{
    if asks.len() == 0 {
        Seq::empty()
    } else if is_marked(asks.last(), marked) {
        unmarked(asks.drop_last(), marked)
    } else {
        unmarked(asks.drop_last(), marked).push(asks.last())
    }
}

/// Each event of a contract without those of its asks that are among `marked`.
pub closed spec fn trees_event_unmarked(es: Seq<EventData>, marked: Seq<AssertData>) -> KeyTree {
    KeyTree::Node(Seq::new(es.len(), |i: int| tree_event_unmarked(es[i], marked)))
}

fn check_same_tokens(a: &Vec<Tok>, b: &Vec<Tok>) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        let same = match (a[i], b[i]) {
            (Tok::Leaf(x), Tok::Leaf(y)) => x == y,
            (Tok::Index(k, x), Tok::Index(j, y)) => k == j && x == y,
            (Tok::Position(b, w, c), Tok::Position(e, v, d)) => b == e && w == v && c == d,
            (Tok::Open, Tok::Open) => true,
            (Tok::Close, Tok::Close) => true,
            _ => false,
        };
        assert(same == (a@[i as int] == b@[i as int]));
        if !same {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// Whether the fact `a` is one of `marked`.
pub fn check_is_marked(a: &AssertData, marked: &Vec<AssertData>) -> (r: bool)
    ensures
        r == is_marked(*a, marked@),
{
    if marked.is_empty() {
        return false;
    }
    let mut own: Vec<Tok> = Vec::new();
    put_assert(&mut own, a);
    assert(own@ =~= enc(tree_assert(*a)));
    let mut i: usize = 0;
    while i < marked.len()
        invariant
            i <= marked@.len(),
            own@ == enc(tree_assert(*a)),
            forall|j: int| 0 <= j < i ==> tree_assert(#[trigger] marked@[j]) != tree_assert(*a),
        decreases marked@.len() - i,
    {
        let mut one: Vec<Tok> = Vec::new();
        put_assert(&mut one, &marked[i]);
        assert(one@ =~= enc(tree_assert(marked@[i as int])));
        if check_same_tokens(&one, &own) {
            proof {
                let (t, u) = (tree_assert(marked@[i as int]), tree_assert(*a));
                lemma_enc_prefix(t, u, Seq::empty(), Seq::empty());
            }
            return true;
        }
        i += 1;
    }
    false
}

/// Where nothing is marked each fact may stay.
pub proof fn lemma_all_unmarked(asks: Seq<AssertData>, marked: Seq<AssertData>)
    ensures
        marked.len() == 0 ==> asked_unmarked(asks, asks, marked),
{
    if marked.len() == 0 {
        assert forall|i: int| 0 <= i < asks.len() implies exists|j: int|
            0 <= j < asks.len() && !is_marked(asks[j], marked) && (#[trigger] asks[i]).den() == (
            #[trigger] asks[j]).den() by {
            lemma_none_marked(asks[i], marked);
        }
    }
}

/// Copies of those of the facts `asks` that are not among `marked`. A fact that says what a buffer
/// stores is left out: it bounds no number.
pub fn copy_unmarked(asks: &[AssertData], marked: &Vec<AssertData>) -> (pre: Vec<AssertData>)
    ensures
        asked_unmarked(pre@, asks@, marked@),
{
    let mut pre: Vec<AssertData> = Vec::new();
    let mut i: usize = 0;
    while i < asks.len()
        invariant
            i <= asks@.len(),
            asked_unmarked(pre@, asks@, marked@),
        decreases asks@.len() - i,
    {
        if !check_is_marked(&asks[i], marked) {
            if let Some(a) = copy_fact(&asks[i]) {
                assert(a.den() == asks@[i as int].den());
                pre.push(a);
            }
        }
        i += 1;
    }
    pre
}

/// One ask more: it is left out if it is marked, and else stands behind the others.
proof fn lemma_unmarked_step(asks: Seq<AssertData>, marked: Seq<AssertData>, i: int)
    requires
        0 <= i < asks.len(),
    ensures
        is_marked(asks[i], marked) ==> unmarked(asks.take(i + 1), marked) == unmarked(
            asks.take(i),
            marked,
        ),
        !is_marked(asks[i], marked) ==> trees_assert(unmarked(asks.take(i + 1), marked))->Node_0
            == trees_assert(unmarked(asks.take(i), marked))->Node_0.push(tree_assert(asks[i])),
{
    let now = asks.take(i + 1);
    assert(now.drop_last() =~= asks.take(i) && now.last() == asks[i]);
    assert(trees_assert(unmarked(asks.take(i), marked).push(asks[i]))->Node_0 =~= trees_assert(
        unmarked(asks.take(i), marked),
    )->Node_0.push(tree_assert(asks[i])));
}

/// Writes the facts `asks` without those that are among `marked`.
pub(super) fn put_unmarked(out: &mut Vec<Tok>, asks: &Vec<AssertData>, marked: &Vec<AssertData>)
    ensures
        final(out)@ == old(out)@ + enc(trees_assert(unmarked(asks@, marked@))),
{
    let ghost start = out@;
    put_open(out);
    let mut i: usize = 0;
    proof {
        lemma_open(start, out@);
        assert(trees_assert(unmarked(asks@.take(0), marked@))->Node_0 =~= Seq::<KeyTree>::empty());
    }
    while i < asks.len()
        invariant
            i <= asks@.len(),
            out@ == start + seq![Tok::Open] + enc_from(
                trees_assert(unmarked(asks@.take(i as int), marked@))->Node_0,
                0,
            ),
        decreases asks@.len() - i,
    {
        let ghost done = trees_assert(unmarked(asks@.take(i as int), marked@))->Node_0;
        let ghost before = out@;
        proof {
            lemma_unmarked_step(asks@, marked@, i as int);
        }
        if !check_is_marked(&asks[i], marked) {
            put_assert(out, &asks[i]);
            proof {
                lemma_push_step(start, done, tree_assert(asks@[i as int]), before, out@);
            }
        }
        i += 1;
    }
    put_close(out);
    proof {
        assert(asks@.take(i as int) =~= asks@);
        let all = trees_assert(unmarked(asks@, marked@))->Node_0;
        lemma_node_bytes(start, all, enc_from(all, 0));
    }
}

/// Writes the events `es` without those of their asks that are among `marked`.
pub(super) fn put_events_unmarked(out: &mut Vec<Tok>, es: &Vec<EventData>, marked: &Vec<AssertData>)
    ensures
        final(out)@ == old(out)@ + enc(trees_event_unmarked(es@, marked@)),
{
    let ghost start = out@;
    let ghost all = trees_event_unmarked(es@, marked@)->Node_0;
    put_open(out);
    let mut i: usize = 0;
    proof {
        lemma_open(start, out@);
        assert(all.take(0) =~= Seq::<KeyTree>::empty());
    }
    while i < es.len()
        invariant
            i <= es@.len(),
            all == trees_event_unmarked(es@, marked@)->Node_0,
            all.len() == es@.len(),
            out@ == start + seq![Tok::Open] + enc_from(all.take(i as int), 0),
        decreases es@.len() - i,
    {
        let ghost before = out@;
        put_event_unmarked(out, &es[i], marked);
        proof {
            let t = tree_event_unmarked(es@[i as int], marked@);
            assert(all[i as int] == t);
            lemma_push_step(start, all.take(i as int), t, before, out@);
            assert(all.take(i + 1) =~= all.take(i as int).push(t));
        }
        i += 1;
    }
    put_close(out);
    proof {
        assert(all.take(i as int) =~= all);
        lemma_node_bytes(start, all, enc_from(all, 0));
    }
}

} // verus!
