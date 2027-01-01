//! **A note stays true while the module grows** ([`lemma_notes_kept`]): what it says is said of
//! values that the module has, and those keep their type and what they are
//! ([`ModuleValues::keep`]).
//!
//! Each kind of note has one small lemma of its own, and [`lemma_note_kept`] goes by the kinds. So
//! a new kind costs its own lemma and an arm, and makes none of the others dearer: in the whole by
//! one proof each kind made the next one pay.
#[cfg(verus_keep_ghost)]
use super::{all_hold, is_own_rows, LoweringNote, ModuleValues};
#[cfg(verus_keep_ghost)]
use crate::emit::OperatorInput;
#[cfg(verus_keep_ghost)]
use crate::ir::Val;
use vstd::prelude::*;

verus! {

/// The operands that a note names are what they were.
proof fn lemma_operands_kept(xs: Seq<OperatorInput>, now: ModuleValues, was: ModuleValues)
    requires
        now.keep(was),
        forall|a: int| 0 <= a < xs.len() ==> was.has((#[trigger] xs[a]).val()),
    ensures
        xs.map_values(|x: OperatorInput| now.operand(x)) == xs.map_values(
            |x: OperatorInput| was.operand(x),
        ),
{
    reveal(ModuleValues::keep);
    assert forall|a: int| 0 <= a < xs.len() implies now.operand(xs[a]) == was.operand(
        #[trigger] xs[a],
    ) by {
        assert(was.has(xs[a].val()));
    }
    assert(xs.map_values(|x: OperatorInput| now.operand(x)) =~= xs.map_values(
        |x: OperatorInput| was.operand(x),
    ));
}

/// A note of an operator.
proof fn lemma_made(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Made && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
    if let LoweringNote::Made { of, words, rows, operands, value, .. } = n {
        lemma_operands_kept(operands@, now, was);
        assert(operands@.map_values(|x: OperatorInput| (now.m)(x.val())) =~= operands@.map_values(
            |x: OperatorInput| (was.m)(x.val()),
        )) by {
            assert forall|a: int| 0 <= a < operands@.len() implies (now.m)(operands@[a].val()) == (
            was.m)((#[trigger] operands@[a]).val()) by {
                assert(was.has(operands@[a].val()));
            }
        }
    }
}

/// A note of a sum and its rounding.
proof fn lemma_rounded_sum(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is RoundedSum && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of rows that the chips share out.
proof fn lemma_shared_out(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is SharedOut && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::SharedOut { of, words, rows, operands, value } = n {
        lemma_operands_kept(operands@, now, was);
        reveal(ModuleValues::keep);
        assert(was.has(value));
        assert forall|a: int| 0 <= a < operands@.len() implies now.has(
            (#[trigger] operands@[a]).val(),
        ) by {
            assert(was.has(operands@[a].val()));
        }
    }
}

/// What are a chip's own rows of a value stay its own rows.
pub(crate) proof fn lemma_own_rows_kept(
    (rows, all, own): (u64, Val, Val),
    now: ModuleValues,
    was: ModuleValues,
)
    requires
        is_own_rows(was, rows, all, own) && now.keep(was),
    ensures
        is_own_rows(now, rows, all, own),
{
    reveal(is_own_rows);
    reveal(ModuleValues::keep);
    assert(was.has(all) && was.has(own));
}

/// A note of a chip's own rows.
proof fn lemma_own_rows(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is OwnRows && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::OwnRows { rows, all, own } = n {
        lemma_own_rows_kept((rows, all, own), now, was);
    }
}

/// A note of all chips' parts.
proof fn lemma_joined(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Joined && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of a run that each chip begins at its own place.
proof fn lemma_own_run(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is OwnRun && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of a look-up in a chip's part of a table.
proof fn lemma_looked_up_in_part(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is LookedUpInPart && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of a look-up in a table that lies in words.
proof fn lemma_looked_up_in_words(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is LookedUpInWords && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of stored keys and values.
proof fn lemma_stored(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Stored && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of states that were taken.
proof fn lemma_taken(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Taken && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of states that were put back.
proof fn lemma_put(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Put && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of fed tokens.
proof fn lemma_fed(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Fed && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of an attention.
proof fn lemma_attended(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Attended && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of an attention that also stores.
proof fn lemma_stored_and_attended(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is StoredAndAttended && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of weights that the first chip gives to all.
proof fn lemma_given_on(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is GivenOn && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
    if let LoweringNote::GivenOn { of, words, rows, operands, own, value } = n {
        lemma_operands_kept(operands@, now, was);
    }
}

/// A note of a routed sum.
proof fn lemma_routed(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Routed && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of a routed sum with the shared expert.
proof fn lemma_gated(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Gated && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of the gate for all chips.
proof fn lemma_gate_for_all(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is GateForAll && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of chosen experts.
proof fn lemma_experts(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Experts && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of a recurrent step.
proof fn lemma_stepped(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Stepped && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of chosen tokens.
proof fn lemma_chosen(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Chosen && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of an attention with a window or key heads.
proof fn lemma_attended_windowed(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is AttendedWindowed && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of V4's experts by a pinned kernel.
proof fn lemma_tiled(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Tiled && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// The same that also stores.
proof fn lemma_stored_windowed(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is StoredWindowed && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of stored rows.
proof fn lemma_stored_rows(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is StoredRows && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::StoredRows(own) = n {
        own.lemma_kept(now, was);
    }
}

/// A note of the places of ended blocks.
proof fn lemma_ended_places(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is EndedPlaces && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::EndedPlaces(own) = n {
        own.lemma_kept(now, was);
    }
}

/// A note of the last rows.
proof fn lemma_last_rows(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is LastRows && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// A note of lines.
proof fn lemma_of_lines(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is OfLines && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::OfLines(own) = n {
        own.lemma_kept(now, was);
    }
}

/// A note of rows in codes.
proof fn lemma_coded(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Coded && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::Coded(own) = n {
        own.lemma_kept(now, was);
    }
}

/// A note of a part's scores.
proof fn lemma_part_scores(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is PartScores && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::PartScores(own) = n {
        own.lemma_kept(now, was);
    }
}

/// A note of how many entries a part has.
proof fn lemma_part_count(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is PartCount && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::PartCount(own) = n {
        own.lemma_kept(now, was);
    }
}

/// A note of the attention over a window of kept rows.
proof fn lemma_attend_window(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is AttendWindow && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::AttendWindow(own) = n {
        own.lemma_kept(now, was);
    }
}

/// A note of the attention over a window and entries.
proof fn lemma_attend_entries(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is AttendEntries && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::AttendEntries(own) = n {
        own.lemma_kept(now, was);
    }
}

/// A note of a weight that is made of codes and scales.
proof fn lemma_weighed(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Weighed && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    reveal(ModuleValues::keep);
}

/// The same of [`LoweringNote::Codes`].
proof fn lemma_codes(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n is Codes && n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    reveal(LoweringNote::holds);
    if let LoweringNote::Codes(own) = n {
        own.lemma_kept(now, was);
    }
}

/// **A note stays true** while the module grows.
pub(crate) proof fn lemma_note_kept(n: LoweringNote, now: ModuleValues, was: ModuleValues)
    requires
        n.holds(was),
        now.keep(was),
    ensures
        n.holds(now),
{
    match n {
        LoweringNote::Made { .. } => lemma_made(n, now, was),
        LoweringNote::SharedOut { .. } => lemma_shared_out(n, now, was),
        LoweringNote::RoundedSum { .. } => lemma_rounded_sum(n, now, was),
        LoweringNote::OwnRows { .. } => lemma_own_rows(n, now, was),
        LoweringNote::Joined { .. } => lemma_joined(n, now, was),
        LoweringNote::OwnRun { .. } => lemma_own_run(n, now, was),
        LoweringNote::Weighed { .. } => lemma_weighed(n, now, was),
        LoweringNote::LookedUpInPart { .. } => lemma_looked_up_in_part(n, now, was),
        LoweringNote::LookedUpInWords { .. } => lemma_looked_up_in_words(n, now, was),
        LoweringNote::Stored { .. } => lemma_stored(n, now, was),
        LoweringNote::Taken { .. } => lemma_taken(n, now, was),
        LoweringNote::Put { .. } => lemma_put(n, now, was),
        LoweringNote::Fed { .. } => lemma_fed(n, now, was),
        LoweringNote::Attended { .. } => lemma_attended(n, now, was),
        LoweringNote::StoredAndAttended { .. } => lemma_stored_and_attended(n, now, was),
        LoweringNote::GivenOn { .. } => lemma_given_on(n, now, was),
        LoweringNote::Routed { .. } => lemma_routed(n, now, was),
        LoweringNote::Gated { .. } => lemma_gated(n, now, was),
        LoweringNote::GateForAll { .. } => lemma_gate_for_all(n, now, was),
        LoweringNote::Experts { .. } => lemma_experts(n, now, was),
        LoweringNote::Stepped { .. } => lemma_stepped(n, now, was),
        LoweringNote::Chosen { .. } => lemma_chosen(n, now, was),
        LoweringNote::AttendedWindowed(_) => lemma_attended_windowed(n, now, was),
        LoweringNote::Tiled(_) => lemma_tiled(n, now, was),
        LoweringNote::StoredWindowed(_) => lemma_stored_windowed(n, now, was),
        LoweringNote::StoredRows(_) => lemma_stored_rows(n, now, was),
        LoweringNote::EndedPlaces(_) => lemma_ended_places(n, now, was),
        LoweringNote::LastRows(_) => lemma_last_rows(n, now, was),
        LoweringNote::OfLines(_) => lemma_of_lines(n, now, was),
        LoweringNote::Coded(_) => lemma_coded(n, now, was),
        LoweringNote::AttendWindow(_) => lemma_attend_window(n, now, was),
        LoweringNote::AttendEntries(_) => lemma_attend_entries(n, now, was),
        LoweringNote::PartScores(_) => lemma_part_scores(n, now, was),
        LoweringNote::PartCount(_) => lemma_part_count(n, now, was),
        LoweringNote::Codes(_) => lemma_codes(n, now, was),
    }
}

/// All of them do.
pub(crate) proof fn lemma_notes_kept(notes: Seq<LoweringNote>, now: ModuleValues, was: ModuleValues)
    requires
        all_hold(notes, was),
        now.keep(was),
    ensures
        all_hold(notes, now),
{
    reveal(all_hold);
    assert forall|n: int| 0 <= n < notes.len() implies (#[trigger] notes[n]).holds(now) by {
        lemma_note_kept(notes[n], now, was);
    }
}

} // verus!
