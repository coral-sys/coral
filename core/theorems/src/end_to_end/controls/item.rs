//! Controls of `computed_items_listed`: the servers that it refuses, each of which computes an item
//! that its invocation hides, does not count or names wrongly; what it does not say of a pick; and
//! a weaker sentence that the hidden item fits. A unit may have items of its own from a number on,
//! as one of several GPUs does: an honest server with such a unit passes, the sentence as it was
//! would refuse it, and items past the listed ones or out of order are refused.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{contract_of, plan_unit};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{item_count, item_step};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{eval_affine, DimId, Linear, Names, Var};
use coral_spec::execution::memory::{Affine, ItemKey, Mem};
use coral_spec::execution::session::SessionTrace;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{computed_items_listed, unit_items_listed};
use coral_spec::execution::run::written::SubmittedInvocation;
use vstd::prelude::*;

verus! {

/// Unit `u` of invocation `k` computes: it has a body.
spec fn computes(t: SessionTrace, k: int, u: int) -> bool {
    &&& 0 <= k < t.submitted_invocations.len() && 0 <= u
        < t.opened.d.plans[t.submitted_invocations[k].plan as int].units.len()
    &&& contract_of(t.opened.d, t.submitted_invocations[k].plan, u).body.len() > 0
}

/// How many items it has at memory `m`.
spec fn items_of(t: SessionTrace, k: int, u: int, m: Mem) -> int {
    item_count(
        m,
        t.submitted_invocations[k].args,
        contract_of(t.opened.d, t.submitted_invocations[k].plan, u),
    )
}

/// The count of its items there, if it has a value.
spec fn counted(t: SessionTrace, k: int, u: int, m: Mem) -> Option<int> {
    eval_affine(
        m,
        t.submitted_invocations[k].args,
        Seq::empty(),
        contract_of(t.opened.d, t.submitted_invocations[k].plan, u).items,
    )
}

/// The step that its item `i` names there.
spec fn step_of(t: SessionTrace, k: int, u: int, m: Mem, i: int) -> Option<StepId> {
    item_step(
        m,
        t.submitted_invocations[k].args,
        t.submitted_invocations[k].names,
        plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding,
        i,
    )
}

/// The term that says which key an item has.
spec fn item_term(t: SessionTrace, k: int, u: int) -> Affine {
    plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding.item_index
}

/// Item `i` has the key `x` there.
spec fn keyed(t: SessionTrace, k: int, u: int, m: Mem, i: int, x: int) -> bool {
    eval_affine(m, t.submitted_invocations[k].args, seq![i], item_term(t, k, u)) == Some(x)
}

/// Item `i` has its own number as its key there.
spec fn own_number(t: SessionTrace, k: int, u: int, m: Mem, i: int) -> bool {
    keyed(t, k, u, m, i, i)
}

/// What the claim says of one unit.
proof fn lemma_unit_named(t: SessionTrace, k: int, u: int, m: Mem)
    requires
        computed_items_listed(t) && computes(t, k, u),
    ensures
        unit_items_listed(t.opened.d, t.submitted_invocations[k], u, m),
{
    reveal(computed_items_listed);
}

/// Control: **more items than listed steps**: four items and three steps, or any items and no step.
proof fn control_more_items(t: SessionTrace, k: int, u: int, m: Mem)
    requires
        computes(t, k, u) && items_of(t, k, u, m) > t.submitted_invocations[k].steps.len(),
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
    }
}

/// Control: **a count without a value**, such as a parameter that the invocation does not have: how
/// many items the call computes is then said by nobody.
proof fn control_count_without_value(t: SessionTrace, k: int, u: int, m: Mem)
    requires
        computes(t, k, u) && counted(t, k, u, m) is None,
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
    }
}

/// Control: **a count below zero**, which has no item to ask about and is below every number of
/// steps.
proof fn control_count_below_zero(t: SessionTrace, k: int, u: int, m: Mem)
    requires
        computes(t, k, u) && items_of(t, k, u, m) < 0,
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
    }
}

/// Control: **the key `Dim(0) + 1` without names**: no item's key is its own number, no word of
/// memory is read, and every item hides.
proof fn control_shifted_key(t: SessionTrace, k: int, u: int, m: Mem)
    requires
        computes(t, k, u) && items_of(t, k, u, m) > 0,
        item_term(t, k, u) == (Affine {
            linear: Linear {
                constant: 1,
                terms: seq![(1int, Var::Dim(DimId(0)))],
                stride_terms: Seq::empty(),
            },
            words: Seq::empty(),
        }),
        t.submitted_invocations[k].names == Names::empty(),
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
        assert(step_of(t, k, u, m, 0) is None);
    }
}

/// Control: **a key out of a table, without names**: item `i` reads the word `x` of memory, one of
/// the listed items, and the invocation names nothing. It needs one memory where the word is such
/// an item, and `computed_items_listed` asks of every memory.
proof fn control_key_from_a_table(t: SessionTrace, k: int, u: int, m: Mem, i: int, x: int)
    requires
        computes(t, k, u) && 0 <= i < items_of(t, k, u, m),
        item_term(t, k, u).words.len() > 0 && keyed(t, k, u, m, i, x) && 0 <= x
            < t.submitted_invocations[k].steps.len(),
        t.submitted_invocations[k].names == Names::empty(),
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
        assert(step_of(t, k, u, m, i) is None);
    }
}

/// Control: **a hidden item**: the counts agree, and item `i` has no name. It is another request's,
/// which nobody could find in the invocation.
proof fn control_hidden_item(t: SessionTrace, k: int, u: int, m: Mem, i: int)
    requires
        computes(t, k, u) && 0 <= i < items_of(t, k, u, m)
            <= t.submitted_invocations[k].steps.len(),
        own_number(t, k, u, m, i) && step_of(t, k, u, m, i) is None,
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
    }
}

/// Control: **two items swapped**: each names a step that the invocation lists, and item `i` names
/// the one of item `j`.
proof fn control_items_swapped(t: SessionTrace, k: int, u: int, m: Mem, i: int, j: int)
    requires
        computes(t, k, u) && 0 <= i < items_of(t, k, u, m) <= t.submitted_invocations[k].steps.len()
            && 0 <= j < t.submitted_invocations[k].steps.len() && i != j,
        own_number(t, k, u, m, i) && step_of(t, k, u, m, i) == Some(
            t.submitted_invocations[k].steps[j],
        ),
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
        reveal(computed_items_listed);
        assert(t.submitted_invocations[k].steps.no_duplicates());
    }
}

/// Control: **an item computes under a step that its invocation does not list**, such as an earlier
/// invocation's.
proof fn control_item_of_other_invocation(
    t: SessionTrace,
    k: int,
    u: int,
    m: Mem,
    i: int,
    s: StepId,
)
    requires
        computes(t, k, u) && 0 <= i < items_of(t, k, u, m),
        step_of(t, k, u, m, i) == Some(s) && !t.submitted_invocations[k].steps.contains(s),
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
    }
}

/// Control: **a neighbour's miss on this client's account.** The word that a picked item reads
/// points past the items of the invocation, and the invocation has a name for that key: step `s`,
/// which it lists. The item there is nobody's. If it misses, `s` would have a missed value, and a
/// wrong word of it would be excused.
proof fn control_name_past_the_items(t: SessionTrace, k: int, u: int, m: Mem, i: int, x: int)
    requires
        computes(t, k, u) && 0 <= i < items_of(t, k, u, m) && keyed(t, k, u, m, i, x),
        !(0 <= x < t.submitted_invocations[k].steps.len()) && step_of(t, k, u, m, i) is Some,
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
    }
}

/// Control: **an invocation lists a step twice**, and so has room for an item more.
proof fn control_step_listed_twice(t: SessionTrace, k: int, i: int, j: int)
    requires
        0 <= k < t.submitted_invocations.len() && 0 <= i < j
            < t.submitted_invocations[k].steps.len() && t.submitted_invocations[k].steps[i]
            == t.submitted_invocations[k].steps[j],
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    reveal(computed_items_listed);
    if computed_items_listed(t) {
        assert(t.submitted_invocations[k].steps.no_duplicates());
    }
}

// ---------------------------------------------------------------- Items from a number on
/// The unit is one of several GPUs with items of their own: its keys read no word, its count has
/// the value `n`, and its item `i` has the key `x + i`, which is a listed item and has its name.
spec fn some_items(t: SessionTrace, k: int, u: int, m: Mem, x: int, n: int) -> bool {
    &&& item_term(t, k, u).words.len() == 0 && counted(t, k, u, m) == Some(n)
    &&& 0 <= n && 0 <= x && x + n <= t.submitted_invocations[k].steps.len()
    &&& forall|i: int|
        0 <= i < n ==> keyed(t, k, u, m, i, x + i) && #[trigger] step_of(t, k, u, m, i) == Some(
            t.submitted_invocations[k].steps[x + i],
        )
}

/// The sentence as it was: item `i` of a unit whose keys read no word is the invocation's step `i`.
spec fn at_their_places(t: SessionTrace, k: int, u: int, m: Mem) -> bool {
    item_term(t, k, u).words.len() == 0 ==> forall|i: int|
        0 <= i < items_of(t, k, u, m) ==> #[trigger] step_of(t, k, u, m, i) == Some(
            t.submitted_invocations[k].steps[i],
        )
}

/// **An honest server that has to pass**: GPU 1 has the items from `x` on.
proof fn control_some_items_pass(t: SessionTrace, k: int, u: int, m: Mem, x: int, n: int)
    requires
        some_items(t, k, u, m, x, n) && n >= 1,
    ensures
        unit_items_listed(t.opened.d, t.submitted_invocations[k], u, m),
{
    reveal(unit_items_listed);
    let (r, b) = (
        t.submitted_invocations[k],
        plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding,
    );
    assert(step_of(t, k, u, m, 0) == Some(r.steps[x + 0]));
    assert forall|i: int| 0 <= i < n implies {
        &&& #[trigger] item_step(m, r.args, r.names, b, i) == Some(r.steps[x + i])
        &&& eval_affine(m, r.args, seq![i], b.item_index) == Some(x + i)
    } by {
        assert(step_of(t, k, u, m, i) == Some(r.steps[x + i]));
    }
}

/// Control: **the old sentence refuses that honest server**, wherever its items do not begin at the
/// invocation's first.
proof fn control_old_sentence_too_strong(t: SessionTrace, k: int, u: int, m: Mem, x: int, n: int)
    requires
        some_items(t, k, u, m, x, n) && n >= 1 && x >= 1,
        t.submitted_invocations[k].steps.no_duplicates(),
    ensures
        !at_their_places(t, k, u, m),
{
    assert(step_of(t, k, u, m, 0) == Some(t.submitted_invocations[k].steps[x + 0]));
    assert(t.submitted_invocations[k].steps[x] != t.submitted_invocations[k].steps[0]);
}

/// Where the items begin at the invocation's first, the two sentences say the same of a unit: so of
/// every unit over all items nothing is lost.
proof fn lemma_from_the_first(t: SessionTrace, k: int, u: int, m: Mem)
    requires
        computed_items_listed(t) && computes(t, k, u) && keyed(t, k, u, m, 0, 0),
    ensures
        at_their_places(t, k, u, m),
{
    lemma_unit_named(t, k, u, m);
    reveal(unit_items_listed);
}

/// Control: **a GPU's items run past the listed ones**: item 0 has the key `x`, and there are more
/// than the invocation lists from there on. Whatever the names say of the last one.
proof fn control_run_past_the_items(t: SessionTrace, k: int, u: int, m: Mem, x: int)
    requires
        computes(t, k, u) && item_term(t, k, u).words.len() == 0 && keyed(t, k, u, m, 0, x),
        items_of(t, k, u, m) >= 1 && x + items_of(t, k, u, m)
            > t.submitted_invocations[k].steps.len(),
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
        assert(step_of(t, k, u, m, items_of(t, k, u, m) - 1) is Some);
    }
}

/// Control: **items that are no run**: item 0 has the key `x`, and item `i` is the listed step `j`,
/// not the one `i` places behind it. So are items two apart, items backwards, and all of them one
/// step.
proof fn control_items_no_run(t: SessionTrace, k: int, u: int, m: Mem, x: int, i: int, j: int)
    requires
        computes(t, k, u) && item_term(t, k, u).words.len() == 0 && keyed(t, k, u, m, 0, x),
        0 <= i < items_of(t, k, u, m) && 0 <= j < t.submitted_invocations[k].steps.len() && j != x
            + i,
        step_of(t, k, u, m, i) == Some(t.submitted_invocations[k].steps[j]),
    ensures
        !computed_items_listed(t) && !release_claim(t),
{
    reveal(release_claim);
    if computed_items_listed(t) {
        lemma_unit_named(t, k, u, m);
        reveal(unit_items_listed);
        reveal(computed_items_listed);
        assert(t.submitted_invocations[k].steps.no_duplicates());
    }
}

// ---------------------------------------------------------------- What it does not say
/// `r` with the name `key` taken out.
spec fn unnamed(r: SubmittedInvocation, key: ItemKey) -> SubmittedInvocation {
    SubmittedInvocation { names: r.names.remove(key), ..r }
}

/// An item names what it did before, or its key is the one that was taken out and it names nothing.
proof fn lemma_name_taken(t: SessionTrace, k: int, u: int, m: Mem, i: int, key: ItemKey)
    ensures
        ({
            let (r, b) = (
                t.submitted_invocations[k],
                plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding,
            );
            let (old, new) = (
                item_step(m, r.args, r.names, b, i),
                item_step(m, r.args, unnamed(r, key).names, b, i),
            );
            new == old || new is None && eval_affine(m, r.args, seq![i], b.item_index) == Some(
                key.index,
            )
        }),
{
}

/// The key `key` is none of the listed items of invocation `k`, and no item whose key reads no
/// memory has it.
spec fn past_the_items(t: SessionTrace, k: int, key: ItemKey) -> bool {
    &&& !(0 <= key.index < t.submitted_invocations[k].steps.len())
    &&& forall|u: int, m: Mem, i: int|
        computes(t, k, u) && item_term(t, k, u).words.len() == 0 && 0 <= i < items_of(t, k, u, m)
            ==> !(#[trigger] keyed(t, k, u, m, i, key.index))
}

/// One unit of the invocation that lost such a name.
proof fn lemma_unit_unnamed(t: SessionTrace, k: int, u: int, m: Mem, key: ItemKey)
    requires
        computed_items_listed(t) && computes(t, k, u) && past_the_items(t, k, key),
    ensures
        unit_items_listed(t.opened.d, unnamed(t.submitted_invocations[k], key), u, m),
{
    lemma_unit_named(t, k, u, m);
    reveal(unit_items_listed);
    let (r, b) = (
        t.submitted_invocations[k],
        plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding,
    );
    let names = unnamed(r, key).names;
    assert forall|i: int| 0 <= i < items_of(t, k, u, m) implies {
        &&& #[trigger] item_step(m, r.args, names, b, i) matches Some(s) ==> r.steps.contains(s)
        &&& b.item_index.words.len() == 0 ==> (eval_affine(
            m,
            r.args,
            seq![0int],
            b.item_index,
        ) matches Some(x) && 0 <= x + i < r.steps.len() && item_step(m, r.args, names, b, i)
            == Some(r.steps[x + i]))
        &&& eval_affine(m, r.args, seq![i], b.item_index) matches Some(x) ==> item_step(
            m,
            r.args,
            names,
            b,
            i,
        ) == (if 0 <= x < r.steps.len() {
            Some(r.steps[x])
        } else {
            None
        })
    } by {
        lemma_name_taken(t, k, u, m, i, key);
        assert(step_of(t, k, u, m, i) == item_step(m, r.args, r.names, b, i));
        // A row that no word names keeps its name: its step is a listed one, so its key is one of
        // the listed rows.
        assert(b.item_index.words.len() == 0 ==> step_of(t, k, u, m, i) is Some);
        assert(keyed(t, k, u, m, i, key.index) <==> eval_affine(m, r.args, seq![i], b.item_index)
            == Some(key.index));
    }
}

/// **Not said: that a picked item is one of the invocation's.** Which item a pick means is a word
/// of memory, so it may point past the items, and then the item is nameless
/// (`control_name_past_the_items`). The names of an invocation may have other keys, which no item
/// of a unit that computes has: take one out, and the sentence still holds.
proof fn lemma_picked_item_unsaid(t: SessionTrace, v: SessionTrace, k: int, key: ItemKey)
    requires
        computed_items_listed(t) && 0 <= k < t.submitted_invocations.len(),
        v.opened == t.opened && v.submitted_invocations == t.submitted_invocations.update(
            k,
            unnamed(t.submitted_invocations[k], key),
        ),
        past_the_items(t, k, key),
    ensures
        computed_items_listed(v),
{
    assert forall|q: int| 0 <= q < v.submitted_invocations.len() implies (
    #[trigger] v.submitted_invocations[q]).steps.no_duplicates() by {
        reveal(computed_items_listed);
        assert(t.submitted_invocations[q].steps.no_duplicates());
    }
    reveal(computed_items_listed);
    assert forall|q: int, u: int, m: Mem|
        0 <= q < v.submitted_invocations.len() && 0 <= u
            < v.opened.d.plans[v.submitted_invocations[q].plan as int].units.len() && contract_of(
            v.opened.d,
            v.submitted_invocations[q].plan,
            u,
        ).body.len() > 0 implies #[trigger] unit_items_listed(
        v.opened.d,
        v.submitted_invocations[q],
        u,
        m,
    ) by {
        assert(computes(t, q, u));
        if q == k {
            lemma_unit_unnamed(t, k, u, m, key);
        } else {
            lemma_unit_named(t, q, u, m);
        }
    }
}

// ---------------------------------------------------------------- A weaker sentence
/// **Not enough**: a count, a name that is a listed step, and two items that name two steps where
/// each is its own number. It asks no name of an item.
spec fn items_listed_by_name(d: Deployment, r: SubmittedInvocation, u: int, m: Mem) -> bool {
    let (b, n) = (
        plan_unit(d, r.plan, u).binding,
        item_count(m, r.args, contract_of(d, r.plan, u)),
    );
    &&& n <= r.steps.len()
    &&& forall|i: int|
        0 <= i < n ==> (#[trigger] item_step(m, r.args, r.names, b, i) matches Some(s)
            ==> r.steps.contains(s))
    &&& (forall|i: int|
        0 <= i < n ==> #[trigger] eval_affine(m, r.args, seq![i], b.item_index) == Some(i))
        ==> forall|i: int, j: int|
        0 <= i < n && 0 <= j < n && i != j ==> #[trigger] item_step(m, r.args, r.names, b, i)
            != #[trigger] item_step(m, r.args, r.names, b, j)
}

/// Control: **the hidden item fits the weaker sentence**. Take the name of item `key.index` out of
/// an invocation that `computed_items_listed` accepts: that item hides, and the weaker sentence
/// holds of each unit. So `computed_items_listed` asks that an item that is its own number has a
/// name.
proof fn control_weaker_lets_hide(t: SessionTrace, k: int, u: int, m: Mem, key: ItemKey)
    requires
        computed_items_listed(t) && computes(t, k, u),
    ensures
        items_listed_by_name(t.opened.d, unnamed(t.submitted_invocations[k], key), u, m),
        !unnamed(t.submitted_invocations[k], key).names.contains_key(key),
{
    let (r, b) = (
        t.submitted_invocations[k],
        plan_unit(t.opened.d, t.submitted_invocations[k].plan, u).binding,
    );
    let (n, names) = (items_of(t, k, u, m), unnamed(r, key).names);
    lemma_unit_named(t, k, u, m);
    reveal(unit_items_listed);
    assert(r.steps.no_duplicates()) by {
        reveal(computed_items_listed);
    }
    assert forall|i: int| 0 <= i < n implies (#[trigger] item_step(
        m,
        r.args,
        names,
        b,
        i,
    ) matches Some(s) ==> r.steps.contains(s)) by {
        lemma_name_taken(t, k, u, m, i, key);
        assert(step_of(t, k, u, m, i) matches Some(s) ==> r.steps.contains(s));
    }
    if forall|i: int|
        0 <= i < n ==> #[trigger] eval_affine(m, r.args, seq![i], b.item_index) == Some(i) {
        assert forall|i: int, j: int|
            0 <= i < n && 0 <= j < n && i != j implies #[trigger] item_step(m, r.args, names, b, i)
            != #[trigger] item_step(m, r.args, names, b, j) by {
            assert(eval_affine(m, r.args, seq![i], b.item_index) == Some(i) && eval_affine(
                m,
                r.args,
                seq![j],
                b.item_index,
            ) == Some(j));
            lemma_name_taken(t, k, u, m, i, key);
            lemma_name_taken(t, k, u, m, j, key);
            assert(own_number(t, k, u, m, i) && step_of(t, k, u, m, i) == Some(r.steps[i]));
            assert(own_number(t, k, u, m, j) && step_of(t, k, u, m, j) == Some(r.steps[j]));
        }
    }
}

} // verus!
