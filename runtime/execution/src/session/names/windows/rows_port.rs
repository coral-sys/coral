//! **A port whose members are rows from a number on** (`lemma_rows_use`), in a unit that copies
//! them: each member is a batch token of the record, for the plan's ranges are live and each GPU's
//! own count is set.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::no_ranges;

verus! {

/// Such a port stands in a record of token rows alone, and its rows are rows of each record of the
/// plan.
proof fn lemma_range_port_live(x: NamedUnit, rec: InvocationWithGraph, n: KeyParts, i: int, p: int)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && x.binding.inputs.len()
            == x.contract.inputs.len(),
        by_its_rows(x, n, p),
    ensures
        rec.kind is Tokens && range_port(x.binding, p),
        range_live(
            x.frame,
            n,
            x.binding.inputs[p].index.linear.constant,
            x.contract.inputs[p].members,
        ),
{
    assert(range_port(x.binding, p)) by {
        reveal(by_its_rows);
    }
    assert(!names_nothing(x.contract)) by {
        if is_const(x.contract.items, 0) {
            lemma_const(x.memory, x.args, Seq::empty(), x.contract.items, 0);
        }
    }
    assert(ranges_fit(x.frame, n, x.contract, x.binding, record_kind(rec.kind)));
    assert(rec.kind is Tokens && ranges_live(x.frame, n, x.contract, x.binding)) by {
        reveal(ranges_fit);
        reveal(no_ranges);
    }
    reveal(ranges_live);
}

/// A member of a port whose count is a number or a parameter: the row `from + j` is below `tokens`,
/// if all that the port may have are.
proof fn lemma_range_count_below(
    m: Mem,
    args: Args,
    port: Port,
    i: int,
    j: int,
    from: int,
    tokens: int,
)
    requires
        members_defined(m, args, port, i) && 0 <= j < member_count(m, args, port, i),
        is_const(port.members, port.members.linear.constant) && port.members.linear.constant >= 0
            && from + port.members.linear.constant <= tokens || exists|q: ParamId| #[trigger]
            is_var(port.members, Var::Param(q)) && args.ints.contains_key(q) && 0 <= args.ints[q]
                && (args.ints[q] >= 1 ==> from + args.ints[q] <= tokens),
    ensures
        from + j < tokens,
{
    let c = port.members.linear.constant;
    if is_const(port.members, c) {
        lemma_count_const(m, args, port, i, c);
    }
    if !(is_const(port.members, c) && c >= 0 && from + c <= tokens) {
        let q = choose|q: ParamId| #[trigger]
            is_var(port.members, Var::Param(q)) && args.ints.contains_key(q) && 0 <= args.ints[q]
                && (args.ints[q] >= 1 ==> from + args.ints[q] <= tokens);
        lemma_count_param(m, args, port, i, q);
    }
}

/// Each member of such a port is a row of this record.
proof fn lemma_range_port_below(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
)
    requires
        given(x, rec, n) && rec.kind is Tokens,
        range_live(
            x.frame,
            n,
            x.binding.inputs[p].index.linear.constant,
            x.contract.inputs[p].members,
        ),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && 0 <= j < count_of(x, p, i),
    ensures
        x.binding.inputs[p].index.linear.constant + j < batch_steps(
            rec.kind->Tokens_0.den(),
            rec.kind->Tokens_0.den().len() as int,
        ).len(),
{
    let (bt, port, from) = (
        rec.kind->Tokens_0,
        x.contract.inputs[p],
        x.binding.inputs[p].index.linear.constant,
    );
    let tokens = batch_steps(bt.den(), bt.den().len() as int).len() as int;
    assert(batched_requests_of_kind(rec.kind).steps().len() == tokens);
    assert(per_gpu_counts_hold(
        n.per_gpu_counts,
        most_shard_tokens(x.frame, n.per_gpu_counts),
        x.args.ints,
        tokens,
    ) && param_is(x.args.ints, n.token_count_param, tokens)) by {
        reveal(rows_counted);
    }
    assert(in_frame(x.frame, x.args.ints));
    reveal(in_frame);
    lemma_range_live(x.frame, n, from, port.members, x.args.ints, tokens);
    assert(members_defined(x.memory, x.args, port, i));
    lemma_range_count_below(x.memory, x.args, port, i, j, from, tokens);
}

/// The key of such a member is that row's.
proof fn lemma_range_member(x: NamedUnit, bt: Batch, p: int, i: int, j: int)
    requires
        range_port(x.binding, p) && bt.wf() && rows_named(x.names, bt.den()),
        0 <= j && x.binding.inputs[p].index.linear.constant + j < batch_steps(
            bt.den(),
            bt.den().len() as int,
        ).len(),
    ensures
        member_key(
            x,
            p,
            i,
            j,
            ItemKey { group: -2, index: x.binding.inputs[p].index.linear.constant + j },
        ),
{
    let (t, pt) = (x.binding.inputs[p], seq![i, j]);
    let r = t.index.linear.constant + j;
    lemma_const(x.memory, x.args, pt, t.group, -2);
    lemma_from(x.memory, x.args, pt, t.index, Var::Dim(DimId(1)));
    bt.lemma_batch();
    lemma_token_names(bt.den(), StepId(0), r);
    lemma_rows_named(x.names, bt.den(), ItemKey { group: -2, index: r });
}

/// The key of a member that is a row from a number on: a row of the record, since the plan's ranges
/// are live and each GPU's own count is set.
pub(super) proof fn lemma_rows_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    j: int,
) -> (k: ItemKey)
    requires
        given(x, rec, n),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len() && 0 <= j < count_of(x, p, i),
        x.binding.inputs.len() == x.contract.inputs.len(),
        by_its_rows(x, n, p),
    ensures
        member_key(x, p, i, j, k),
        k.group == -2 && names_step_as(
            x.binding,
            x.binding.inputs[p].group,
            x.binding.inputs[p].index,
            Use::BatchToken,
        ),
{
    lemma_range_port_live(x, rec, n, i, p);
    let bt = rec.kind->Tokens_0;
    lemma_range_port_below(x, rec, n, i, p, j);
    lemma_tokens_named(rec.sub, rec.record, bt, rec.prev);
    lemma_range_member(x, bt, p, i, j);
    ItemKey { group: -2, index: x.binding.inputs[p].index.linear.constant + j }
}

} // verus!
