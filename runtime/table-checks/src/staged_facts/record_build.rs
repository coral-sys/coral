//! **A record's inbox block, right as it is written** ([`build_written_record`]), for a batch of
//! tokens. None of its words is read back, except for the facts that no law gives
//! (`written::uploads::ask_facts`). The block of a record of one request, which no served plan has,
//! is written and checked in `last_record`.
//!
//! It is made in two halves. [`open_written_record`] makes all that depends on the batched
//! requests, their pages and their units: the block except for its late tokens, and what the step
//! does to the block tables. [`close_written_record`] puts the late tokens in. A record that is
//! made ahead waits between the two for the tokens of the last step; any other record waits for
//! nothing.
use super::kept_block::step::{OpenBlock, CloseBlockInputs, BlockBuilder};
#[cfg(verus_keep_ghost)]
use super::kept_block::step::{lent_by, input_runs_shown, late_tokens_given, BlockBuilderPlan};
use super::record_group::{
    ahead::TablesAhead, CheckedStepInvocations, StepInvocationsFault, CheckedStep, TableState,
};
#[cfg(verus_keep_ghost)]
use super::record_group::{fed_given, judged_for, step_checked};
use super::record_keys::InvocationKeys;
use super::record_writer::PlanBlockWriter;
#[cfg(verus_keep_ghost)]
use super::written::block::{lemma_none_came, tokens_came};
use super::written::rows_give::{PageMarks, StepFault};
use coral_plan_dataflow::table_writer::TableWriter;
use coral_plan_dataflow::block_table::BlockTable;
use vstd::prelude::*;

verus! {

/// **An invocation that has everything but its late tokens.** It has no `Clone`: it is closed once,
/// or given back.
pub struct OpenInvocation {
    block: OpenBlock,
    tables: TablesAhead,
}

impl OpenInvocation {
    /// It was opened for the step `g`, on the plan that `w` writes. `p` is the part of the plan's
    /// side that no step changes.
    pub closed spec fn open_for(
        self,
        p: BlockBuilderPlan,
        w: PlanBlockWriter,
        g: CheckedStep,
    ) -> bool {
        self.block.open_for(p, w, g)
    }

    /// What it does to the block tables was worked out on `t`, for the pages of `g`.
    pub closed spec fn open_on(self, g: CheckedStep, t: TableState) -> bool {
        self.tables.ahead_on(g.places.cells@, g.pages@, t)
    }

    /// Its block belongs to the side `p`.
    pub closed spec fn block_of(self, p: BlockBuilderPlan) -> bool {
        self.block.block_of(p)
    }

    /// The block of an open record belongs to the side that it was opened on.
    pub proof fn lemma_block_of(self, p: BlockBuilderPlan, w: PlanBlockWriter, g: CheckedStep)
        requires
            self.open_for(p, w, g),
        ensures
            self.block_of(p),
    {
        self.block.lemma_block_of(p, w, g);
    }

    /// Gives the block back to its side `side`, for a record that is not made after all.
    pub fn return_unused_block<W: TableWriter, T: BlockTable>(self, side: &mut BlockBuilder<W, T>)
        requires
            self.block_of(old(side).fixed()),
        ensures
            old(side).back_at(final(side)),
    {
        side.return_open_block(self.block);
    }
}

/// **The first half**: makes the block of the step `g`, except for the tokens that are still in
/// flight, and what the step does to the block tables as `table_state` has them. `side` is what
/// verified startup keeps of the plan, and its one block goes out with the record. `Err`: the step
/// does not meet the plan by its numbers, or a block table does not take its pages. The side still
/// has the block then.
pub fn open_written_record<W: TableWriter, T: BlockTable>(
    g: &CheckedStep<'_>,
    w: &PlanBlockWriter,
    side: &mut BlockBuilder<W, T>,
    marks: &mut PageMarks,
    table_state: &TableState,
) -> (r: Result<OpenInvocation, StepInvocationsFault>)
    requires
        g.keys.wf() && g.leaves.wf() && g.owned_right() && table_state.wf() && table_state.agrees(
            g.pages@,
        ),
        old(side).right(
            *w,
            *g.places,
            *g.leaves.opened,
            g.params.names,
            (g.uploads.contracts@, g.uploads.list@),
        ) && old(marks).ok() && input_runs_shown(old(side).fixed(), *w, *g),
    ensures
        final(side).right(
            *w,
            *g.places,
            *g.leaves.opened,
            g.params.names,
            (g.uploads.contracts@, g.uploads.list@),
        ) && final(marks).ok(),
        final(side).fixed() == old(side).fixed(),
        r matches Ok(o) ==> o.open_for(old(side).fixed(), *w, *g) && o.open_on(*g, *table_state),
        r is Err && old(side).has_block() ==> final(side).has_block(),
{
    let open = match side.open_block(w, g, marks) {
        Ok(o) => o,
        Err(e) => return Err(StepInvocationsFault::Unmet(e)),
    };
    match TablesAhead::of(g.places.cells.as_slice(), g.pages, table_state) {
        Ok(tables) => Ok(OpenInvocation { block: open, tables }),
        Err(e) => {
            let ghost out = *side;
            proof {
                open.lemma_block_of(side.fixed(), *w, *g);
            }
            side.return_open_block(open);
            proof {
                out.lemma_back(
                    side,
                    *w,
                    (
                        *g.places,
                        *g.leaves.opened,
                        g.params.names,
                        (g.uploads.contracts@, g.uploads.list@),
                    ),
                );
            }
            Err(e)
        },
    }
}

/// **The second half**: puts the late tokens in and judges the record for the step `gs.1`, which is
/// `gs.0` with the tokens that came. `t`: the block tables that it was opened on, which nobody
/// changed since. `home`: the plan's place, by which its block comes back after the submission.
/// `Err`: a token did not come or lies outside what the plan takes, or a fact that is asked of the
/// block does not hold. The side has the block again then.
pub fn close_written_record<W: TableWriter, T: BlockTable>(
    o: OpenInvocation,
    w: &PlanBlockWriter,
    side: &mut BlockBuilder<W, T>,
    x: &CloseBlockInputs<'_>,
    home: usize,
    Ghost(gs): Ghost<(CheckedStep<'_>, CheckedStep<'_>)>,
    Ghost(t): Ghost<TableState>,
) -> (r: Result<CheckedStepInvocations, StepInvocationsFault>)
    requires
        old(side).right(
            *w,
            *gs.1.places,
            *gs.1.leaves.opened,
            gs.1.params.names,
            (gs.1.uploads.contracts@, gs.1.uploads.list@),
        ),
        o.open_for(old(side).fixed(), *w, gs.0) && o.open_on(gs.0, t) && tokens_came(gs.0, gs.1),
        *gs.1.places == *x.places && *gs.1.keys == InvocationKeys::Tokens(x.batch)
            && gs.1.leaves.late@ == x.token_ids@ && gs.1.fed@ == x.fed@,
        late_tokens_given(old(side).fixed(), *w, gs.1),
        gs.1.uploads.contracts@ == x.uploads.contracts@ && gs.1.uploads.list@ == x.uploads.list@,
        gs.1.leaves.wf() && fed_given(gs.1),
    ensures
        final(side).right(
            *w,
            *gs.1.places,
            *gs.1.leaves.opened,
            gs.1.params.names,
            (gs.1.uploads.contracts@, gs.1.uploads.list@),
        ) && final(side).fixed() == old(side).fixed(),
        r matches Ok(c) ==> judged_for(c.record(), gs.1) && step_checked(
            c.record(),
            c.updates(),
            c.tables(),
        ) && c.checked_against_tables(t) && lent_by(c.record(), old(side).fixed(), home),
        r is Err ==> final(side).has_block(),
{
    let (block, tables) = (o.block, o.tables);
    match side.close_block(w, block, x, home, Ghost(gs.0), Ghost(gs.1)) {
        Ok(record) => {
            proof {
                reveal(tokens_came);
            }
            Ok(tables.with(record, Ghost(gs.1), Ghost(t)))
        },
        Err(e) => Err(StepInvocationsFault::Unmet(e)),
    }
}

/// Writes the block of the step `g` over the plan's last one: the two halves, one after the other.
/// `side` is what verified startup keeps of the plan. The `CheckedStepInvocations` holds the block
/// itself and is judged for exactly this batch, its pages, values, steps, names, parameters and fed
/// tokens (`judged_for`). `home`: the plan's place, by which the block comes back after the
/// submission. `Err`: the step does not meet the plan, or a block table does not take its pages.
/// The side still has the block then.
///
/// Where its requirements come from: verified startup gives that `side` is this plan's
/// (`BlockBuilder::right`); `TableState::open` and `TablesInFlight::settle` give the state's
/// invariant, and `open_uploads` that of the uploads. The session, which has the step's batch and
/// links, gives that the batch and the leaves' values are well formed and that `g.fed` is the
/// links' fed tokens (`fed_given`).
pub fn build_written_record<W: TableWriter, T: BlockTable>(
    g: &CheckedStep<'_>,
    w: &PlanBlockWriter,
    side: &mut BlockBuilder<W, T>,
    marks: &mut PageMarks,
    home: usize,
    table_state: &TableState,
) -> (r: Result<CheckedStepInvocations, StepInvocationsFault>)
    requires
        late_tokens_given(old(side).fixed(), *w, *g),
        g.keys.wf() && g.leaves.wf() && g.uploads.wf() && g.owned_right() && fed_given(*g)
            && table_state.wf() && table_state.agrees(g.pages@),
        old(side).right(
            *w,
            *g.places,
            *g.leaves.opened,
            g.params.names,
            (g.uploads.contracts@, g.uploads.list@),
        ) && old(marks).ok() && input_runs_shown(old(side).fixed(), *w, *g),
    ensures
        final(side).right(
            *w,
            *g.places,
            *g.leaves.opened,
            g.params.names,
            (g.uploads.contracts@, g.uploads.list@),
        ) && final(marks).ok(),
        final(side).fixed() == old(side).fixed(),
        r matches Ok(c) ==> {
            &&& judged_for(c.record(), *g) && lent_by(c.record(), old(side).fixed(), home)
            &&& step_checked(c.record(), c.updates(), c.tables())
            &&& c.checked_against_tables(*table_state)
        },
        r is Err && old(side).has_block() ==> final(side).has_block(),
{
    let InvocationKeys::Tokens(batch) = g.keys else {
        return Err(StepInvocationsFault::Unmet(StepFault::NoStep))
    };
    let o = open_written_record(g, w, side, marks, table_state)?;
    proof {
        lemma_none_came(*g);
    }
    let came = CloseBlockInputs {
        places: g.places,
        batch,
        token_ids: g.leaves.late,
        fed: g.fed,
        uploads: g.uploads,
    };
    close_written_record(o, w, side, &came, home, Ghost((*g, *g)), Ghost(*table_state))
}

} // verus!
