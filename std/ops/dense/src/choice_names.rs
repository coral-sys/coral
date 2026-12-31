//! **A choice of experts names experts**: every element is a whole number below their count. It is
//! proved for the two operators that make such a choice in DeepSeek-V4: `routed-choice` takes the
//! best few by their scores, and `lookup` takes the row of a table that names them.
#[cfg(verus_keep_ghost)]
use crate::choice::{best_few, chooses, moved_scores, names_in};
#[cfg(verus_keep_ghost)]
use crate::copy::{is_whole, lemma_whole, lookup_exact, table_row, Lookup};
#[cfg(verus_keep_ghost)]
use crate::experts::choice::distinct_below;
#[cfg(verus_keep_ghost)]
use crate::experts::names_experts;
#[cfg(verus_keep_ghost)]
use crate::places::{lemma_by_row_at, lemma_by_row_len, single};
#[cfg(verus_keep_ghost)]
use crate::routed::{routed_choice_fits, routed_ranking, routed_slack, RoutedChoice};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Different numbers below `experts`, held as a tensor of just that many elements, name experts.
proof fn lemma_names_in(of: Seq<int>, chosen: nat, experts: nat)
    requires
        distinct_below(of, chosen, experts),
    ensures
        names_experts(names_in(of, chosen), experts),
{
    reveal(distinct_below);
    reveal(names_experts);
    let ids = names_in(of, chosen);
    assert forall|j: int| 0 <= j < ids.len() implies is_whole(#[trigger] ids[j], ids[j].floor())
        && 0 <= ids[j].floor() < experts by {
        assert(0 <= of[j] < experts);
        lemma_whole(ids[j], of[j]);
    }
}

/// The router's choice names `chosen` experts.
pub proof fn lemma_routed_choice_names_experts(
    experts: nat,
    chosen: nat,
    ins: Seq<Seq<Tensor>>,
    ids: Tensor,
)
    requires
        RoutedChoice::wf(seq![experts, chosen]),
        RoutedChoice::decides(seq![experts, chosen], ins, ids),
    ensures
        ids.len() == chosen,
        names_experts(ids, experts),
{
    let w = seq![experts, chosen];
    assert(w.len() == 2 && w[0] == experts && w[1] == chosen);
    let s = routed_ranking(ins);
    assert(s.len() == experts) by {
        reveal(routed_choice_fits);
    }
    assert(chooses(s, chosen, routed_slack(), ids));
    let of = lemma_chosen_numbers(s, chosen, routed_slack(), ids);
    lemma_names_in(of, chosen, experts);
}

/// The numbers that a choice holds, where it takes no more than there are scores: `k` different
/// ones, with no place left over.
proof fn lemma_chosen_numbers(s: Tensor, k: nat, slack: real, out: Tensor) -> (of: Seq<int>)
    requires
        k <= s.len(),
        chooses(s, k, slack, out),
    ensures
        distinct_below(of, k, s.len()),
        out == names_in(of, k),
{
    reveal(chooses);
    let (t, of) = choose|t: Tensor, of: Seq<int>| #[trigger]
        best_few(t, k, of) && moved_scores(s, t, slack) && out == names_in(of, k);
    assert(t.len() == s.len()) by {
        reveal(moved_scores);
    }
    assert(distinct_below(of, k, s.len())) by {
        reveal(best_few);
    }
    of
}

/// A row looked up in a table that names experts names `chosen` experts. A number outside the table
/// gives a row of zeros, and those name expert 0.
pub proof fn lemma_table_row_names_experts(
    experts: nat,
    chosen: nat,
    rows: nat,
    ins: Seq<Seq<Tensor>>,
    ids: Tensor,
)
    requires
        experts >= 1,
        Lookup::exact(seq![1nat, rows, chosen], ins) == Some(ids),
        names_experts(ins[1][0], experts),
    ensures
        ids.len() == chosen,
        names_experts(ids, experts),
{
    reveal(lookup_exact);
    reveal(single);
    reveal(names_experts);
    let (table, x) = (ins[1][0], ins[0][0][0]);
    let f = |p: nat| table_row(table, rows, chosen, ins[0][0][p as int]);
    lemma_by_row_len(1, chosen, f);
    assert(1 * chosen == chosen);
    let n = x.floor();
    if 0 <= n < rows {
        lemma_row(table, rows, chosen, n as nat);
    }
    assert forall|j: int| 0 <= j < ids.len() implies is_whole(#[trigger] ids[j], ids[j].floor())
        && 0 <= ids[j].floor() < experts by {
        lemma_by_row_at(1, chosen, f, 0, j as nat);
        assert(ids[j] == table_row(table, rows, chosen, x)[j]);
        if 0 <= n < rows {
            assert(ids[j] == row(table, chosen, n as nat)[j]);
            assert(ids[j] == table[n * chosen + j]);
        } else {
            lemma_whole(ids[j], 0);
        }
    }
}

} // verus!
