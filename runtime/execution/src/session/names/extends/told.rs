//! **The core's clause about an operand that goes on with the record's own values**, from its
//! parts, for `extends::lemma_extends_exact`: the operand's terms have their values
//! (`lemma_terms_told`), the port's name says each step that is read (`lemma_names_told`), no item
//! of the unit computes one that the port has (`lemma_older_told`), and the items that the terms
//! name computed the others (`lemma_own_told`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// **The operand's own terms**, as the core evaluates them at item `at.1`: it has `n` members, and
/// the last one is of item `of.1 + k * n - 1`, in blocks of `k` steps.
pub(super) proof fn lemma_terms_told(
    x: NamedUnit,
    at: (int, int),
    o: Operand,
    of: (int, int),
    n: int,
)
    requires
        o matches Operand::Extended { init, count, own, .. } && init == at.0 && goes_on_counted(
            x,
            at,
            (count, own),
            of,
        ),
        n == of.0 / member_block(x.contract.inputs[at.0].view),
    ensures
        o matches Operand::Extended { init, count, own, .. } && {
            let k = member_block(x.contract.inputs[at.0].view);
            &&& own.every == k
            &&& carry_eval(x.memory, x.args, x.contract, init, count, at.1) == Some(n)
            &&& carry_eval(x.memory, x.args, x.contract, init, own.last, at.1) == Some(
                of.1 + k * n - 1,
            )
        },
{
    reveal(goes_on_counted);
}

/// **What the operand's port has, and what its terms count**, for batch token `at.2` of batched
/// request `at.1`, whose read begins at step `y` of the request's chain.
pub(super) proof fn lemma_port_told(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    at: (int, int, int),
    y: int,
    terms: (Affine, OwnItems),
)
    requires
        before_record_at(x, b, at.0, at.1, at.2, y),
        goes_on_from(x.contract, at.0, terms.0, terms.1) && affine_pinned(terms.0, 1)
            && affine_pinned(terms.1.last, 1),
    ensures
        ({
            let (first, old) = (first_token_index(b, at.1), b[at.1].chain.len() - b[at.1].count);
            let k = member_block(x.contract.inputs[at.0].view);
            let (i, m) = (first + at.2, old + at.2 + 1 - y);
            &&& k >= 1 && 0 <= y < old + at.2 + 1
            &&& member_count(x.memory, x.args, x.contract.inputs[at.0], i) == held_members(
                k,
                old - y,
            )
            &&& members_are(x, i, at.0, read_steps(b[at.1].chain, y, k, m))
            &&& goes_on_counted(x, (at.0, i), terms, (m, first + y - old))
        }),
{
    reveal(before_record_at);
}

/// What an operand that goes on from port `at.0` has at batch token `at.2` of batched request
/// `at.1`, by the port's name and the operand's own terms: a member for each block of a read that
/// begins at step `y` of the request's chain, the first of them the port's.
pub(super) proof fn lemma_read_by_port(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    at: (int, int, int),
    y: int,
    o: Operand,
)
    requires
        before_record_at(x, b, at.0, at.1, at.2, y),
        o matches Operand::Extended { init, count, own, .. } && init == at.0 && goes_on_from(
            x.contract,
            at.0,
            count,
            own,
        ) && affine_pinned(count, 1) && affine_pinned(own.last, 1),
        at.2 >= 0,
    ensures
        ({
            let (c, first) = (b[at.1].chain, first_token_index(b, at.1));
            let (i, old) = (first + at.2, c.len() - b[at.1].count);
            let (k, m) = (member_block(x.contract.inputs[at.0].view) as int, old + at.2 + 1 - y);
            let (had, n) = (held_members(k, old - y), m / k);
            &&& k >= 1 && 0 <= y < old + at.2 + 1 && 0 <= had <= n
            &&& member_count(x.memory, x.args, x.contract.inputs[at.0], i) == had
            &&& forall|j: int|
                0 <= j < n ==> #[trigger] member_id(
                    x.memory,
                    x.args,
                    x.names,
                    x.binding.inputs[at.0],
                    i,
                    j,
                ) == Some(
                    ValueId { step: read_steps(c, y, k, m)[j], node: x.binding.inputs[at.0].node },
                )
            &&& o->Extended_own.every == k
            &&& carry_eval(x.memory, x.args, x.contract, o->Extended_init, o->Extended_count, i)
                == Some(n)
            &&& carry_eval(x.memory, x.args, x.contract, o->Extended_init, o->Extended_own.last, i)
                == Some(first + y - old + k * n - 1)
        }),
{
    let (c, first) = (b[at.1].chain, first_token_index(b, at.1));
    let (i, old) = (first + at.2, c.len() - b[at.1].count);
    lemma_port_told(x, b, at, y, (o->Extended_count, o->Extended_own));
    let (k, m) = (member_block(x.contract.inputs[at.0].view) as int, old + at.2 + 1 - y);
    lemma_held_in_read(k, old - y, m, 0);
    lemma_names_told(x, i, at.0, read_steps(c, y, k, m), x.binding.inputs[at.0].node);
    lemma_terms_told(x, (at.0, i), o, (m, first + y - old), m / k);
}

/// **The items that the operand's terms name computed the record's own members**
/// (`lemma_own_items`), by the core's words: the last of them is no later than the batch token's
/// own. `of`: how many members there are in all, and the item of the last.
pub(super) proof fn lemma_own_told(
    x: NamedUnit,
    bt: Batch,
    at: (int, int),
    y: int,
    every: nat,
    of: (int, int),
    steps: Seq<StepId>,
)
    requires
        bt.wf() && rows_named(x.names, bt.den()),
        batch_token_key(x.binding.item_group, x.binding.item_index),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].count
            <= bt.den()[at.0].chain.len(),
        every >= 1 && 0 <= y <= bt.den()[at.0].chain.len() - bt.den()[at.0].count + at.1,
        forall|h: int|
            0 <= h <= first_token_index(bt.den(), at.0) + at.1 ==> (#[trigger] x.step(h)) is Some,
        ({
            let (c, first) = (bt.den()[at.0].chain, first_token_index(bt.den(), at.0));
            let old = c.len() - bt.den()[at.0].count;
            let m = old + at.1 + 1 - y;
            &&& steps == read_steps(c, y, every as int, m) && of.0 == m / (every as int)
            &&& of.1 == first + y - old + every * of.0 - 1
        }),
    ensures
        ({
            let old = bt.den()[at.0].chain.len() - bt.den()[at.0].count;
            let had = held_members(every as int, old - y);
            &&& of.1 <= first_token_index(bt.den(), at.0) + at.1
            &&& had < of.0 ==> 0 <= extended_item(of.1, every, of.0, had)
            &&& forall|j: int|
                had <= j < of.0 ==> item_step(
                    x.memory,
                    x.args,
                    x.names,
                    x.binding,
                    #[trigger] extended_item(of.1, every, of.0, j),
                ) == Some(steps[j])
        }),
{
    let old = bt.den()[at.0].chain.len() - bt.den()[at.0].count;
    let had = held_members(every as int, old - y);
    lemma_own_items(x, bt, at, y, every);
    let m = old + at.1 + 1 - y;
    lemma_whole_parts_within(m, every as int);
    vstd::arithmetic::mul::lemma_mul_is_commutative(every as int, m / (every as int));
    assert forall|j: int| had <= j < of.0 implies item_step(
        x.memory,
        x.args,
        x.names,
        x.binding,
        #[trigger] extended_item(of.1, every, of.0, j),
    ) == Some(steps[j]) by {
        assert(x.step(extended_item(of.1, every, of.0, j)) == Some(steps[j]));
    }
}

/// The port's name says each step of the read, by the core's own words.
pub(super) proof fn lemma_names_told(
    x: NamedUnit,
    i: int,
    p: int,
    steps: Seq<StepId>,
    node: GraphNodeId,
)
    requires
        members_are(x, i, p, steps) && node == x.binding.inputs[p].node,
    ensures
        forall|j: int|
            0 <= j < steps.len() ==> #[trigger] member_id(
                x.memory,
                x.args,
                x.names,
                x.binding.inputs[p],
                i,
                j,
            ) == Some(ValueId { step: steps[j], node }),
{
    assert forall|j: int| 0 <= j < steps.len() implies #[trigger] member_id(
        x.memory,
        x.args,
        x.names,
        x.binding.inputs[p],
        i,
        j,
    ) == Some(ValueId { step: steps[j], node }) by {
        lemma_step_named(x, i, p, steps, j);
    }
}

/// No item of the unit computes a step that the port has: each is one that request `s` had before
/// the record. `read.0`: the first step that is read, `read.1`: how many a member stands for;
/// `of.0` of the read's `of.1` steps are from before the record.
pub(super) proof fn lemma_older_told(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    s: int,
    read: (int, int),
    of: (int, int),
    steps: Seq<StepId>,
)
    requires
        steps == read_steps(b[s].chain, read.0, read.1, of.1),
        0 <= s < b.len() && b[s].count <= b[s].chain.len(),
        read.0 >= 0 && read.1 >= 1 && of.0 < of.1 && of.1 >= 1,
        read.0 + of.0 == b[s].chain.len() - b[s].count,
        forall|h: int, st: StepId|
            #![trigger x.step(h), earlier_in_batch(b, st)]
            0 <= h < x.items() && earlier_in_batch(b, st) ==> x.step(h) != Some(st),
    ensures
        forall|j: int, h: int|
            0 <= j < held_members(read.1, of.0) && 0 <= h < item_count(x.memory, x.args, x.contract)
                ==> #[trigger] item_step(x.memory, x.args, x.names, x.binding, h) != Some(
                #[trigger] steps[j],
            ),
{
    assert forall|j: int, h: int|
        0 <= j < held_members(read.1, of.0) && 0 <= h < item_count(
            x.memory,
            x.args,
            x.contract,
        ) implies #[trigger] item_step(x.memory, x.args, x.names, x.binding, h) != Some(
        #[trigger] steps[j],
    ) by {
        let to = read.0 + closing_place(read.1, j);
        lemma_held_in_read(read.1, of.0, of.1, j);
        assert(steps[j] == b[s].chain[to] && 0 <= to < b[s].chain.len() - b[s].count);
        assert(earlier_in_batch(b, b[s].chain[to])) by {
            reveal(earlier_in_batch);
        }
        assert(x.step(h) != Some(steps[j]));
    }
}

/// A read of every step ends at the last one.
pub(super) proof fn lemma_whole_read_ends(c: Seq<StepId>, read: (int, int), m: int, pick: Pick)
    requires
        m >= 1 && read.1 >= 1,
        pick is Group ==> read.1 == 1,
    ensures
        read_steps(c, read.0, read.1, m).len() == m / read.1,
        pick is Group ==> read_steps(c, read.0, read.1, m).len() == m && read_steps(
            c,
            read.0,
            read.1,
            m,
        ).last() == c[read.0 + m - 1],
{
    vstd::arithmetic::div_mod::lemma_div_basics(m);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(m, read.1);
    if read.1 == 1 {
        assert(closing_place(1, m - 1) == m - 1);
    }
}

/// **The core's clause from its parts**: the window's steps are `c`, the operand's port names each
/// of them and has the first `at.0`, none of which an item of the launch computes; the operand
/// counts them all, and the items that its terms name, up to item `at.1`, computed the others.
pub(super) proof fn lemma_members_from_steps(
    w: EvaluationContext,
    gi: Input,
    u: (KernelContract, Binding),
    it: ItemContext,
    o: Operand,
    at: (int, int),
    c: Seq<StepId>,
)
    requires
        window_steps(w.step_graph, it.s, gi.window) == c && 0 <= at.0 <= c.len(),
        gi.window.pick is Group ==> 0 < c.len() && c.last() == it.s,
        o matches Operand::Extended { init, count, own, .. } && member_count(
            it.m,
            it.args,
            u.0.inputs[init as int],
            it.i,
        ) == at.0 && carry_eval(it.m, it.args, u.0, init, count, it.i) == Some(c.len() as int)
            && carry_eval(it.m, it.args, u.0, init, own.last, it.i) == Some(at.1) && (at.0 < c.len()
            ==> 0 <= extended_item(at.1, own.every, c.len() as int, at.0) && at.1 <= it.i),
        forall|j: int|
            0 <= j < c.len() ==> #[trigger] member_id(
                it.m,
                it.args,
                it.names,
                u.1.inputs[o->Extended_init as int],
                it.i,
                j,
            ) == Some(ValueId { step: c[j], node: gi.source }),
        forall|j: int|
            at.0 <= j < c.len() ==> item_step(
                it.m,
                it.args,
                it.names,
                u.1,
                #[trigger] extended_item(at.1, o->Extended_own.every, c.len() as int, j),
            ) == Some(c[j]),
        forall|j: int, h: int|
            0 <= j < at.0 && 0 <= h < item_count(it.m, it.args, u.0) ==> #[trigger] item_step(
                it.m,
                it.args,
                it.names,
                u.1,
                h,
            ) != Some(#[trigger] c[j]),
    ensures
        extended_members_exact(w, gi, u.0, u.1, it, o),
{
    reveal(extended_members_exact);
}

} // verus!
