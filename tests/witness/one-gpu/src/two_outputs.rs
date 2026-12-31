//! **A batched request may give two outputs, and what the names proof asks of outputs holds of
//! both** (`two_outputs`). The deployment of this crate gives one output a row, so its run says
//! nothing of a row with more. Here is a record of two rows, built by running code:
//!
//! | Row | Its request's steps | Runs | Token rows | Outputs |
//! |---|---|---|---|---|
//! | 0 | 2, 3, 4 | the three words of an input | 0, 1, 2 | one, of step 4 |
//! | 1 | 1, 5, 6 | two fed words after step 1 | 3, 4 | two, of steps 5 and 6 |
//!
//! The record's outputs are token rows 2, 3 and 4, so output `i` is token row `i + 2`.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    join::pick_is, staged::ends_staged, windows::NamedUnit, SubmittedAs,
};
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::{first_token_index, BatchedRequest},
    staged_facts::record_picks::{output_count_before, gives, output_token, output_step},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, StageId, Step, StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Affine, DimId, Linear, Var};
use vstd::prelude::*;

verus! {

/// Step 0 is the load step; the others follow on edge 0, each step the one before it in its
/// request. Stage 1 takes an input word in, stage 2 the last one, and stage 3 goes on from an
/// output.
pub open spec fn two_step_graph() -> StepGraph {
    let none = IMap::<EdgeId, StepId>::empty();
    let after = |stage: nat, p: nat, s: nat|
        Step { stage: StageId(stage), parents: none.insert(EdgeId(0), StepId(p)), last: StepId(s) };
    StepGraph {
        steps: seq![
            Step { stage: StageId(0), parents: none, last: StepId(0) },
            Step { stage: StageId(2), parents: none, last: StepId(1) },
            Step { stage: StageId(1), parents: none, last: StepId(2) },
            after(1, 2, 3),
            after(2, 3, 4),
            after(3, 1, 5),
            after(3, 5, 6),
        ],
        group: EdgeId(0),
    }
}

/// The rule's stages are those of `two_step_graph`.
pub open spec fn two_stages(l: LinksV) -> bool {
    l.input_stage == StageId(1) && l.first_stage == StageId(2) && l.stage == StageId(3)
}

/// Item `i` is the token row `i + 2`.
pub open spec fn two_index() -> Affine {
    Affine {
        linear: Linear {
            constant: 2,
            terms: seq![(1int, Var::Dim(DimId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// **What the example shows of its batch**: it is well formed; row 1 gives two outputs, of two
/// steps that follow each other; and both facts that the names proof asks of outputs hold together.
/// Each output's step is an output step (`ends_staged`), and each item is the token row of the
/// output that it stands for (`pick_is`), for a unit whose index says `i + 2`.
pub open spec fn two_right(b: Batch) -> bool {
    &&& b.wf() && b.requests@.len() == 2 && b.requests@[1].emit_count() == 2 && output_count_before(
        b,
        2,
    ) == 3
    &&& output_step(b, 1, 0) == StepId(5) && output_step(b, 1, 1) == StepId(6)
    &&& forall|l: LinksV| #[trigger]
        two_stages(l) ==> ends_staged(two_step_graph(), l, SubmittedAs::Tokens(b))
    &&& forall|x: NamedUnit|
        #![trigger x.binding.item_index]
        x.binding.item_index == two_index() ==> pick_is(x, b, 0, (0, 0)) && pick_is(x, b, 1, (1, 0))
            && pick_is(x, b, 2, (1, 1))
}

/// The two rows, as numbers.
spec fn two_rows(b: Batch) -> bool {
    let (p, q) = (b.requests@[0], b.requests@[1]);
    &&& b.requests@.len() == 2
    &&& p.first == 2 && p.count == 3 && p.old == 0 && p.gives == (OutputSteps {
        first: 2,
        count: 1,
    }) && p.chain@ == seq![StepId(2), StepId(3), StepId(4)]
    &&& q.first == 5 && q.count == 2 && q.old == 1 && q.gives == (OutputSteps {
        first: 0,
        count: 2,
    }) && q.chain@ == seq![StepId(1), StepId(5), StepId(6)]
}

/// The rows are well formed, and where each starts and what it gives.
proof fn lemma_two_rows(b: Batch)
    requires
        two_rows(b),
    ensures
        b.wf(),
        first_token_index(b.den(), 0) == 0 && first_token_index(b.den(), 1) == 3,
        output_count_before(b, 0) == 0 && output_count_before(b, 1) == 1 && output_count_before(
            b,
            2,
        ) == 3,
        b.requests@[0].emit_first() == 2 && b.requests@[0].emit_count() == 1
            && b.requests@[1].emit_first() == 0 && b.requests@[1].emit_count() == 2,
        b.den().len() == 2 && b.den()[0].chain == b.requests@[0].chain@ && b.den()[1].chain
            == b.requests@[1].chain@,
{
    b.lemma_batch();
    b.requests@[0].lemma_gives();
    b.requests@[1].lemma_gives();
    b.requests@[0].lemma_den();
    b.requests@[1].lemma_den();
    reveal_with_fuel(first_token_index, 3);
    reveal_with_fuel(output_count_before, 3);
    assert(b.wf()) by {
        reveal(Batch::wf);
        reveal(BatchEntry::wf);
        reveal(BatchedRequest::wf);
        assert forall|s: int| 0 <= s < b.requests@.len() implies (
        #[trigger] b.requests@[s]).wf() by {
            assert(s == 0 || s == 1);
        }
    }
}

/// Item `i` of a unit with that index is token row `i + 2`.
proof fn lemma_two_index(x: NamedUnit, i: int)
    requires
        x.binding.item_index == two_index(),
    ensures
        coral_spec::execution::memory::eval_affine(x.memory, x.args, seq![i], x.binding.item_index)
            == Some(i + 2),
{
    reveal_with_fuel(coral_spec::execution::memory::sum_terms, 2);
    reveal_with_fuel(coral_spec::execution::memory::sum_strides, 1);
    reveal_with_fuel(coral_spec::execution::memory::sum_words, 1);
    assert(two_index().linear.terms.len() == 1 && two_index().linear.terms[0] == (
        1int,
        Var::Dim(DimId(0)),
    ));
}

/// `two_right`, from the numbers.
proof fn lemma_two_right(b: Batch)
    requires
        two_rows(b),
    ensures
        two_right(b),
{
    lemma_two_rows(b);
    assert forall|l: LinksV| #[trigger] two_stages(l) implies ends_staged(
        two_step_graph(),
        l,
        SubmittedAs::Tokens(b),
    ) by {
        reveal(ends_staged);
        assert forall|s: int, j: int| #[trigger] gives(b, s, j) implies output_step(b, s, j)
            == StepId((4 + s + j) as nat) && 0 <= s + j <= 2 by {
            assert(s == 0 || s == 1);
        }
    }
    assert forall|x: NamedUnit|
        #![trigger x.binding.item_index]
        x.binding.item_index == two_index() implies pick_is(x, b, 0, (0, 0)) && pick_is(
        x,
        b,
        1,
        (1, 0),
    ) && pick_is(x, b, 2, (1, 1)) by {
        lemma_two_index(x, 0);
        lemma_two_index(x, 1);
        lemma_two_index(x, 2);
        assert(output_token(b, 0, 0) == 2 && output_token(b, 1, 0) == 3 && output_token(b, 1, 1)
            == 4);
    }
}

/// **A record with a row of two outputs.** It exists, since this function makes it.
#[allow(clippy::vec_init_then_push, reason = "Verus has a specification for push")]
pub fn two_outputs() -> (b: Batch)
    ensures
        two_right(b),
{
    let ghost older = seq![StepId(2), StepId(3), StepId(4)];
    let ghost newer = seq![StepId(1), StepId(5), StepId(6)];
    let input = BatchEntry {
        first: 2,
        count: 3,
        old: 0,
        gives: OutputSteps { first: 2, count: 1 },
        way: None,
        chain: Ghost(older),
    };
    let fed = BatchEntry {
        first: 5,
        count: 2,
        old: 1,
        gives: OutputSteps { first: 0, count: 2 },
        way: None,
        chain: Ghost(newer),
    };
    let mut rows = Vec::new();
    rows.push(input);
    rows.push(fed);
    let b = Batch { requests: rows, load: Ghost(StepId(0)), held: Ghost(Map::empty()) };
    proof {
        lemma_two_right(b);
    }
    b
}

} // verus!
#[cfg(test)]
mod tests {
    /// The steps that give an output, in the order of the table: the input's last, then both fed
    /// words.
    #[test]
    fn the_second_row_gives_two_outputs() {
        assert_eq!(super::two_outputs().picked_steps(), [4, 5, 6]);
    }
}
