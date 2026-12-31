//! **Every row's choice of experts names an expert.** The experts' operator has no value for a row
//! whose choices name none (`names_some`, `coral-op-quant`), so a claim that a step has the model's
//! value needs the fact that there is no such row. V4's graph makes a choice in two ways, and both
//! are here: the router takes the best few experts by their scores, and in the first layers a table
//! of the checkpoint names them by the token. A table's numbers are read in a format that has the
//! numbers of the experts alone ([`I64Within`](coral_format_tensor::bounded_words::I64Within)).
#[cfg(verus_keep_ghost)]
use coral_format_tensor::bounded_words::I64Within;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_names::{lemma_routed_choice_names_experts, lemma_table_row_names_experts};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{is_whole, lemma_whole, Lookup};
#[cfg(verus_keep_ghost)]
use coral_op_dense::experts::names_experts;
#[cfg(verus_keep_ghost)]
use coral_op_dense::routed::RoutedChoice;
#[cfg(verus_keep_ghost)]
use coral_op_quant::experts::names_some;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Scalar, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, WordKind};
use vstd::prelude::*;

verus! {

/// Some bytes read as the number `x` in the format of V4's tables for `experts` experts.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): one number of a table, as the format reads it
pub open spec fn is_read(x: real, experts: nat) -> bool {
    let words = seq![0nat, (experts - 1) as nat];
    exists|c: Seq<u8>| #[trigger] I64Within::decode(words, 0, seq![c]) == Scalar::Finite(x)
}

/// Every number of `table` is one that the format of V4's tables has for `experts` experts
/// (`is_read`).
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): what verified startup finds of a table's numbers
pub open spec fn read_as_experts(table: Tensor, experts: nat) -> bool {
    forall|i: int| 0 <= i < table.len() ==> is_read(#[trigger] table[i], experts)
}

/// `ids` is the choice of `chosen` of `experts` experts that the router's operator makes of its
/// logits and biases `ins`.
// verus-lint: allow(no-new-open-spec): one of the two nodes of V4's graph that make a choice
pub open spec fn router_gives(
    ins: Seq<Seq<Tensor>>,
    experts: nat,
    chosen: nat,
    ids: Tensor,
) -> bool {
    RoutedChoice::wf(seq![experts, chosen]) && RoutedChoice::decides(
        seq![experts, chosen],
        ins,
        ids,
    )
}

/// `ids` is what `coral/lookup` gives for the inputs `ins`: the row for the token, of a table of
/// `rows` rows whose numbers are all in the format of V4's tables (`read_as_experts`).
// verus-lint: allow(no-new-open-spec): the other of the two
pub open spec fn table_gives(
    ins: Seq<Seq<Tensor>>,
    rows: nat,
    experts: nat,
    chosen: nat,
    ids: Tensor,
) -> bool {
    &&& Lookup::wf(seq![1nat, rows, chosen]) && Lookup::exact(seq![1nat, rows, chosen], ins)
        == Some(ids)
    &&& read_as_experts(ins[1][0], experts)
}

/// A number that the format has is that of an expert.
proof fn lemma_read_is_an_expert(x: real, experts: nat)
    requires
        experts >= 1,
        is_read(x, experts),
    ensures
        is_whole(x, x.floor()),
        0 <= x.floor() < experts,
{
    hide(decode_word);
    reveal(is_read);
    let w = seq![0nat, (experts - 1) as nat];
    let c = choose|c: Seq<u8>| #[trigger] I64Within::decode(w, 0, seq![c]) == Scalar::Finite(x);
    assert(seq![c].len() == 1 && seq![c][0] == c && w.len() == 2 && w[0] == 0 && w[1] == experts
        - 1);
    let n = decode_word(WordKind::I64, c);
    assert(x == n as real && 0 <= n <= experts - 1);
    lemma_whole(x, n);
}

/// A table of such numbers names experts alone.
proof fn lemma_read_as_experts(table: Tensor, experts: nat)
    requires
        experts >= 1,
        read_as_experts(table, experts),
    ensures
        names_experts(table, experts),
{
    reveal(names_experts);
    assert forall|i: int| 0 <= i < table.len() implies is_whole(
        #[trigger] table[i],
        table[i].floor(),
    ) && 0 <= table[i].floor() < experts by {
        assert(is_read(table[i], experts)) by {
            reveal(read_as_experts);
        }
        lemma_read_is_an_expert(table[i], experts);
    }
}

/// **A choice that V4's graph makes, by its scores or by its table, names experts alone**, as the
/// operator that weighs the chosen experts requires, and so at least one. The experts' operator
/// therefore has a value for every row, and what the claim says of a step leaves no row out.
pub proof fn lemma_every_choice_names_an_expert(
    ins: Seq<Seq<Tensor>>,
    rows: nat,
    experts: nat,
    chosen: nat,
    ids: Tensor,
)
    requires
        experts >= 1,
        chosen >= 1,
        router_gives(ins, experts, chosen, ids) || table_gives(ins, rows, experts, chosen, ids),
    ensures
        ids.len() == chosen,
        names_experts(ids, experts),
        names_some(ids, experts),
{
    if router_gives(ins, experts, chosen, ids) {
        lemma_routed_choice_names_experts(experts, chosen, ins, ids);
    } else {
        lemma_read_as_experts(ins[1][0], experts);
        lemma_table_row_names_experts(experts, chosen, rows, ins, ids);
    }
    reveal(names_experts);
    reveal(names_some);
    assert(0 <= ids[0].floor() < experts);
}

} // verus!
