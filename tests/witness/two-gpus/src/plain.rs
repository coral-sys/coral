//! What the core asks about zero points (elements a padded history supplies without a read) and
//! padding steps, for kernels and graphs that have neither: every unit of this run.
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// No operand of `k` reads a value of another item.
pub open spec fn takes_no_other_item(k: KernelContract) -> bool {
    forall|bi: int, a: int|
        #![trigger k.body[bi].args[a]]
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> !(k.body[bi].args[a] is Carry)
            && !(k.body[bi].args[a] is Extended)
}

/// Every port of `k` reads its cells at every point, none has a pinned coordinate, and no operand
/// reads a value of another item.
pub open spec fn plain_ports(k: KernelContract) -> bool {
    &&& takes_no_other_item(k)
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).zero.len() == 0
            && k.inputs[p].pin.get() is None
}

/// Plain ports read no zero-guard word, and the operands no word.
pub proof fn lemma_plain_words(k: KernelContract, args: Args)
    requires
        plain_ports(k),
    ensures
        forall|p: int|
            0 <= p < k.inputs.len() ==> #[trigger] zero_words(args, k.inputs[p]) == ISet::<
                Addr,
            >::empty(),
        forall|i: int, bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_words(
                args,
                k,
                k.body[bi].args[a],
                i,
            ) == ISet::<Addr>::empty(),
{
    reveal(operand_words);
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] zero_words(args, k.inputs[p])
        == ISet::<Addr>::empty() by {
        assert(zero_words(args, k.inputs[p]) =~= ISet::empty());
    }
}

/// Their binding owes nothing for zero points.
pub proof fn lemma_plain_points(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        plain_ports(k),
    ensures
        zero_points_ok(w, k, b, args, names, m),
{
}

/// A term without words reads none.
pub proof fn lemma_no_words(args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        affine_reads(args, pt, a) == ISet::<Addr>::empty(),
{
    assert(affine_reads(args, pt, a) =~= ISet::empty());
}

/// Every count, key and length of the unit is a term without words.
pub open spec fn counts_no_index_words(k: KernelContract, b: Binding) -> bool {
    &&& k.items.words.len() == 0 && b.item_group.words.len() == 0 && b.item_index.words.len() == 0
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).members.words.len() == 0
    &&& forall|bi: int| 0 <= bi < k.body.len() ==> (#[trigger] k.body[bi]).len.words.len() == 0
    &&& forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).live.len() == 0
}

/// So the unit's counts read no index word.
pub proof fn lemma_counts_no_index_words(m: Mem, args: Args, k: KernelContract, b: Binding)
    requires
        plain_ports(k),
        counts_no_index_words(k, b),
    ensures
        unit_index_words(m, args, k, b) == ISet::<Addr>::empty(),
{
    lemma_plain_words(k, args);
    lemma_no_words(args, Seq::empty(), k.items);
    assert forall|i: int| #[trigger]
        item_reads(args, b.item_group, i) == ISet::<Addr>::empty() && item_reads(
            args,
            b.item_index,
            i,
        ) == ISet::<Addr>::empty() by {
        lemma_no_words(args, seq![i], b.item_group);
        lemma_no_words(args, seq![i], b.item_index);
    }
    assert forall|i: int, p: int| 0 <= p < k.inputs.len() implies #[trigger] pin_reads(
        args,
        k.inputs[p].pin,
        i,
        k.inputs[p].members,
    ) == ISet::<Addr>::empty() by {
        lemma_no_words(args, seq![i], k.inputs[p].members);
    }
    assert forall|i: int, bi: int| 0 <= bi < k.body.len() implies #[trigger] item_reads(
        args,
        k.body[bi].len,
        i,
    ) == ISet::<Addr>::empty() by {
        lemma_no_words(args, seq![i], k.body[bi].len);
    }
    assert(unit_index_words(m, args, k, b) =~= ISet::empty());
}

/// `counts_defined` from its parts, for a contract whose outputs have no live guards. `n` is the
/// item count.
pub proof fn lemma_counts_defined(k: KernelContract, args: Args, m: Mem, n: int)
    requires
        takes_no_other_item(k),
        eval_affine(m, args, Seq::empty(), k.items) == Some(n),
        n >= 0,
        forall|i: int, p: int|
            0 <= i < n && 0 <= p < k.inputs.len() ==> #[trigger] members_defined(
                m,
                args,
                k.inputs[p],
                i,
            ),
        forall|i: int, p: int, j: int|
            0 <= i < n && 0 <= p < k.inputs.len() && 0 <= j < member_count(m, args, k.inputs[p], i)
                ==> #[trigger] member_len_defined(args, k.inputs[p].view, i, j),
        forall|o: int| 0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).live.len() == 0,
    ensures
        counts_defined(k, args, m),
{
}

} // verus!
