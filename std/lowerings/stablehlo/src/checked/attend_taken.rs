//! **Whether a node is the attention over the last kept rows and over the entries that a choice has
//! taken** (`coral/attend-taken-blocks`), as its note says ([`super::entries_note`]). The window
//! and the three lists of entries are those of the attention over all entries, and are checked by
//! the same functions (`super::attend_window::check_near`, `super::attend_entries::check_far`).
//!
//! What is new is the ninth operand, a word of truths for each page of a request's entries, and
//! that the note has no value that says how many blocks are closed at a row: the attention's text
//! looks at none. **The search of the same module does** ([`super::part_scores`]), so the table is
//! found by the operand's own count, and its value is that of a search which goes by the same
//! table (`find_closed`). Where no search does, as one by blocks of another length, the attention
//! is refused. That each truth is right, which the chips have made, is shown from the choice's
//! node ([`super::taken_choice`]).
use super::asked::No;
use super::attend_entries::{check_far, names_of};
#[cfg(verus_keep_ghost)]
use super::attend_entries::{
    EntriesSeenOf, entries_at, is_far, lemma_entries_fit, lemma_entry_lists_read, lemma_far_right,
    lemma_far_unit, lemma_named_typed, named_by, without_choice,
};
use super::attend_window::check_near;
#[cfg(verus_keep_ghost)]
use super::attend_window::{is_near, lemma_lists_read, lemma_near_unit, lemma_note_fits};
#[cfg(verus_keep_ghost)]
use super::attended::is_array;
use super::blocks::reshaped_from;
use super::entries_kept::same_lies;
use super::entries_note::{EntriesNote, EntriesRead};
#[cfg(verus_keep_ghost)]
use super::held::{
    gives_on, head_right, lemma_operand_kept, lemma_unit, node_right, operand_right, read_so,
    HeldAgainst,
};
use super::held::{NodesAsked, PortAsked};
use super::nodes::{check_head, check_operand};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::all_hold;
use super::part_scores::find_laid;
use super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::noted::*;
#[cfg(verus_keep_ghost)]
use super::step_entries::{are_tables, lemma_step_tables_of};
use super::step_entries::{counted_at, find_step_tables, TablesFound};
use super::taken_choice::{check_taken_choice, TakenNamed};
#[cfg(verus_keep_ghost)]
use super::taken_choice::{lemma_truths_told, truths_stand};
#[cfg(verus_keep_ghost)]
use super::window_note::WindowNote;
use crate::emit::OperatorInput;
use crate::ir::Val;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, unit::*, wire::*, RunStart};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    compose::*, entries_owed::*, entries_told::*, operators::*, rows::*, window_owed::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::taken::AttendTakenBlocks;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was found
/// What the note names of the choice.
spec fn choice_of(n: EntriesNote) -> TakenNamed {
    TakenNamed { words: n.read->Taken_words, many: n.listed, most: n.read->most }
}

/// The choice stands in each unit: what it has taken of a row is right, by the contract's table.
#[verifier::opaque]
spec fn choice_stands(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    n: EntriesNote,
    g: TablesFound,
    b: int,
    chip: int,
) -> bool {
    forall|u: Lowered| #[trigger]
        x.held().given(u, asks, b) ==> truths_stand(
            u,
            choice_of(n).truths(x.f.values()),
            g.t.closed,
            b,
            chip,
        )
}

/// What the check has found of such a node.
#[verifier::opaque]
spec fn is_taken_node(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, z, s): (EntriesNote, HloMeaning, EntriesSeenOf),
    (b, chip): (int, int),
) -> bool {
    let f = x.f.values();
    &&& n.read is Taken && 0 < b && is_near(x, asks, (n.near, s.near.found()), (b, chip))
    &&& is_far(x, (n, z, s), (b, chip))
    &&& operand_right(x.held(), asks, b, 8, OperandMeaning::Rows((f.m)(n.read->Taken_words)))
    &&& choice_stands(x, asks, n, s.g, b, chip)
}

// ---------------------------------------------------------------- One unit
/// A row whose lists are numbers, and whose truths are right, is known whole.
proof fn lemma_known_with_choice(at: EntriesNode, v: Truths, w: RunStart, t: int)
    requires
        without_choice(at).known(w, t) && at.a.taken == Some(v),
        v.right((w, at.near.chip), t, (at.a.far)(w, at.near.chip).has(t)),
    ensures
        at.known(w, t),
{
}

/// **The rows' lists and their choice are known** where the row's request is.
proof fn lemma_choice_known(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, z, s): (EntriesNote, HloMeaning, EntriesSeenOf),
    (b, chip): (int, int),
    u: Lowered,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip == chip,
        n.sized() && n.typed(x.f.values()),
        n.read is Taken && 0 < b && are_tables(x, (named_by(n), z), s.g, chip),
        choice_stands(x, asks, n, s.g, b, chip) && x.held().given(u, asks, b),
        x.held().is_unit(u) && u.nodes[b].chip == chip,
        ({
            let at = entries_at((n, z), x.f.values(), s.near.found(), chip);
            entries_lists_known(u, b, without_choice(at))
        }),
    ensures
        entries_lists_known(u, b, entries_at((n, z), x.f.values(), s.near.found(), chip)),
{
    let (f, own, g) = (x.f.values(), named_by(n), s.g);
    let at = entries_at((n, z), f, s.near.found(), chip);
    let v = choice_of(n).truths(f);
    assert(at.a.taken == Some(v) && at.near.chip == chip);
    lemma_named_typed(n, x);
    lemma_step_tables_of(x, (own, g), (u, b));
    assert(truths_stand(u, v, g.t.closed, b, chip)) by {
        reveal(choice_stands);
    }
    assert(is_array(u, z, g.t.closed, chip, seq![own.rows]));
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) && u.request_known(r, i, b) implies at.known(
        u.start(r),
        i,
    ) by {
        assert(without_choice(at).known(u.start(r), i)) by {
            reveal(entries_lists_known);
        }
        lemma_truths_told((f, own, g), (v, z), u, (b, chip), (r, i));
        assert((at.a.far)(u.start(r), chip).has(i) == index_at(z(u.start(r)), chip, i)->Int_0);
        lemma_known_with_choice(at, v, u.start(r), i);
    }
    reveal(entries_lists_known);
}

/// The nine operands, one by one.
proof fn lemma_nine_operands(u: Lowered, b: int, at: EntriesNode, v: Truths)
    requires
        0 <= b < u.k.body.len() && 0 <= u.nodes[b].chip < u.p.chips,
        u.k.body[b].args.len() == 9 && at.a.taken == Some(v) && at.near.operands().len() == 5,
        forall|a: int| 0 <= a < 5 ==> #[trigger] u.operand_is(b, a, at.near.operands()[a]),
        u.operand_is(b, 5, at.operands()[5]) && u.operand_is(b, 6, at.operands()[6]),
        u.operand_is(b, 7, at.operands()[7]) && is_found(u, b, 8, OperandMeaning::Rows(v.words)),
    ensures
        at.operands().len() == 9,
        forall|a: int| 0 <= a < 9 ==> #[trigger] u.operand_is(b, a, at.operands()[a]),
{
    lemma_found_one(u, b, 8, OperandMeaning::Rows(v.words));
    assert forall|a: int| 0 <= a < 9 implies #[trigger] u.operand_is(b, a, at.operands()[a]) by {
        if a < 5 {
            assert(at.operands()[a] == at.near.operands()[a]);
        } else {
            assert(a == 5 || a == 6 || a == 7 || a == 8);
        }
    }
}

/// The node is the operator, with a row for each item.
proof fn lemma_taken_head(x: NodesAsked<'_>, n: EntriesNote, b: int, u: Lowered)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().is_unit(u),
        x.who.nodes@[b].note < x.f.noted().len() && x.f.noted()[x.who.nodes@[b].note as int]
            == LoweringNote::AttendEntries(n),
        x.who.nodes@[b].at == (super::unit::ValueSeen {
            value: n.near.value,
            bits_of: None,
            of: super::unit::SeenAs::Itself,
        }),
        head_right(x.held(), b, ProvedOperator::AttendTakenBlocks, n.words@, n.near.rows),
    ensures
        u.nodes[b].m == (x.f.values().m)(n.near.value),
        u.node_shaped(b, n.near.rows as int),
        is_operator::<ShapedOp<AttendTakenBlocks>>(u.sem, u.k.body[b].op, attr_words(n.words@)),
        gives_on(x.held(), u, b),
{
    reveal(ProvedOperator::stands);
    let (f, words) = (x.f.values(), attr_words(n.words@));
    lemma_unit(x.held(), u);
    assert(has_its_rows(u, b, n.near.rows as int, f.ty(n.near.value)) && stands_for::<
        ShapedOp<AttendTakenBlocks>,
    >(u.sem.policy, u.k.body[b].op, words)) by {
        reveal(head_right);
    }
    lemma_is_operator::<ShapedOp<AttendTakenBlocks>>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, n.near.rows as int, f.ty(n.near.value));
}

/// What one unit has of the node: its operands, its tables, and that its rows are known.
proof fn lemma_taken_unit(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, z, s): (EntriesNote, HloMeaning, EntriesSeenOf),
    (b, chip): (int, int),
    u: Lowered,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()) && n.near.is_laid(
            x.f.values(),
        ),
        x.who.nodes@[b].chip == chip && 0 <= chip < x.f.it().chips,
        x.asked.contract.body@[b].args@.len() == 9 && x.held().given(u, asks, b),
        is_taken_node(x, asks, (n, z, s), (b, chip)),
    ensures
        ({
            let at = entries_at((n, z), x.f.values(), s.near.found(), chip);
            &&& 0 <= b < u.k.body.len() && u.nodes[b].chip == chip && u.k.body[b].args.len() == 9
            &&& at.operands().len() == 9 && at.near.counts_requests()
            &&& forall|a: int| 0 <= a < 9 ==> #[trigger] u.operand_is(b, a, at.operands()[a])
            &&& launches_right(u, at.near) && entry_tables_right(u, at)
            &&& lists_known(u, b, at.near) && entries_lists_known(u, b, at)
        }),
{
    let (f, g) = (x.f.values(), s.near.found());
    let at = entries_at((n, z), f, g, chip);
    let v = choice_of(n).truths(f);
    reveal(is_taken_node);
    assert(n.sized() && n.typed(f)) by {
        reveal(EntriesNote::holds);
    }
    lemma_near_unit(x, asks, (n.near, g), (b, chip), u);
    lemma_unit(x.held(), u);
    lemma_far_unit(x, (n, z, s), (b, chip), u);
    lemma_choice_known(x, asks, (n, z, s), (b, chip), u);
    lemma_taken_tables(x, (n, z, s), (b, chip), u);
    assert(is_found(u, b, 8, OperandMeaning::Rows(v.words))) by {
        reveal(operand_right);
    }
    lemma_nine_operands(u, b, at, v);
}

/// **The node owes nothing more**, in each unit of these parts whose ports read what is asked.
proof fn lemma_taken_right(
    x: NodesAsked<'_>,
    asks: Seq<PortAsked>,
    (n, z, s): (EntriesNote, HloMeaning, EntriesSeenOf),
    (b, chip): (int, int),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && n.holds(x.f.values()) && n.near.is_laid(
            x.f.values(),
        ),
        x.who.nodes@[b].chip == chip && 0 <= chip < x.f.it().chips,
        x.asked.contract.body@[b].args@.len() == 9 && n.read is Taken,
        x.who.nodes@[b].note < x.f.noted().len() && x.f.noted()[x.who.nodes@[b].note as int]
            == LoweringNote::AttendEntries(n),
        x.who.nodes@[b].at == (super::unit::ValueSeen {
            value: n.near.value,
            bits_of: None,
            of: super::unit::SeenAs::Itself,
        }),
        head_right(x.held(), b, ProvedOperator::AttendTakenBlocks, n.words@, n.near.rows),
        is_taken_node(x, asks, (n, z, s), (b, chip)),
    ensures
        node_right(x.held(), asks, b),
{
    let (h, f, g) = (x.held(), x.f.values(), s.near.found());
    let at = entries_at((n, z), f, g, chip);
    lemma_entries_fit((n, z), x, g, chip);
    lemma_note_fits(n.near, x, g, chip);
    lemma_lists_read(n.near, x, g, chip);
    lemma_entry_lists_read((n, z), x, g, chip);
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        assert(h.is_unit(u)) by {
            reveal(HeldAgainst::given);
        }
        lemma_taken_head(x, n, b, u);
        lemma_taken_unit(x, asks, (n, z, s), (b, chip), u);
        lemma_taken_owed(u, b, at);
    }
    reveal(node_right);
}

/// The step's tables are right in each launch.
proof fn lemma_taken_tables(
    x: NodesAsked<'_>,
    (n, z, s): (EntriesNote, HloMeaning, EntriesSeenOf),
    (b, chip): (int, int),
    u: Lowered,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip == chip,
        n.holds(x.f.values()) && x.held().is_unit(u),
        are_tables(x, (named_by(n), z), s.g, chip),
        launches_right(u, entries_at((n, z), x.f.values(), s.near.found(), chip).near),
    ensures
        entry_tables_right(u, entries_at((n, z), x.f.values(), s.near.found(), chip)),
{
    let at = entries_at((n, z), x.f.values(), s.near.found(), chip);
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies at.a.tables_hold(
        (u.start(r), chip),
        item_count(r.m0, r.args, u.k),
    ) by {
        reveal(launches_right);
        lemma_far_right(x, (n, z, s.g), (b, chip), (u, r));
    }
    reveal(entry_tables_right);
}

// ---------------------------------------------------------------- The search's closed blocks
/// **The value by which a search of this module reads the table at `at`**: how many blocks are
/// closed at each row, as the module itself has it.
///
/// # Errors
/// Where no search goes by that table: none of this step, or one by blocks of another length.
fn find_closed(x: NodesAsked<'_>, at: &Lies, rows: u64, chip: u64) -> (r: Result<Val, No>)
    requires
        x.right(),
    ensures
        r matches Ok(v) ==> {
            let f = x.f.values();
            &&& f.has(v)
            &&& forall|u: Lowered| #[trigger]
                x.held().is_unit(u) ==> is_array(u, (f.m)(v), *at, chip as int, seq![rows])
        },
{
    let notes = x.f.notes();
    let mut i: usize = 0;
    while i < notes.len()
        invariant
            x.right() && i <= notes@.len() && all_hold(notes@, x.f.values()),
        decreases notes@.len() - i,
    {
        if let LoweringNote::PartScores(n) = &notes[i] {
            if n.rows == rows {
                if let Ok(seen) = find_laid(x, n.closed, chip) {
                    if same_lies(&seen, at) {
                        proof {
                            reveal(all_hold);
                            assert(notes@[i as int].holds(x.f.values()));
                            reveal(LoweringNote::holds);
                            assert(x.f.values().ty(n.closed).shape == seq![rows]);
                        }
                        return Ok(n.closed);
                    }
                }
            }
        }
        i += 1;
    }
    Err("closed blocks that no search of this step goes by")
}

/// **The step's tables of entries, and the module's value of the closed blocks.**
///
/// # Errors
/// What of the contract or of the text is another, by its name.
fn find_taken_tables(x: NodesAsked<'_>, b: usize, n: &EntriesNote, served: u64) -> (r: Result<
    (TablesFound, Ghost<HloMeaning>),
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len() && n.sized() && n.typed(x.f.values()),
        5 < x.asked.contract.body@[b as int].args@.len(),
    ensures
        r matches Ok((g, z)) ==> are_tables(
            x,
            (named_by(*n), z@),
            g,
            x.who.nodes@[b as int].chip as int,
        ),
{
    let chip = x.who.nodes[b].chip;
    let Some(closed) = counted_at(x, (b, 5)) else {
        return Err("entries that no table of closed blocks counts");
    };
    proof {
        lemma_named_typed(*n, x);
    }
    let g = find_step_tables(x, &names_of(n), (chip, served), closed)?;
    let of_search = find_closed(x, &closed, n.near.rows, chip)?;
    Ok((g, Ghost((x.f.values().m)(of_search))))
}

/// **Whether the truths are those of a choice of this step that is right by these tables.**
///
/// # Errors
/// What of the choice is another, by its name.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn check_choice(x: NodesAsked<'_>, b: usize, n: &EntriesNote, g: &TablesFound) -> (r: Result<
    (),
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len() && n.sized() && n.typed(x.f.values()),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        super::step_entries::tables_found(x, named_by(*n), *g, x.who.nodes@[b as int].chip as int),
    ensures
        r is Ok ==> 0 < b && forall|asks: Seq<PortAsked>| #[trigger]
            choice_stands(x, asks, *n, *g, b as int, x.who.nodes@[b as int].chip as int),
{
    let EntriesRead::Taken { words, most } = n.read else {
        return Err("an attention over all entries, as if a choice had taken them");
    };
    proof {
        lemma_named_typed(*n, x);
    }
    let named = TakenNamed { words, many: n.listed, most };
    check_taken_choice(x, (b, 8), &named, (&names_of(n), g))?;
    proof {
        let c = x.who.nodes@[b as int].chip as int;
        assert forall|asks: Seq<PortAsked>| #[trigger]
            choice_stands(x, asks, *n, *g, b as int, c) by {
            reveal(choice_stands);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- The check
/// **Whether node `b` is the attention over the last kept rows and over the entries that a choice
/// of this step has taken, as its note says.**
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name: another operator or
/// other words, other tables than the step's, a fact that the contract does not say, or a choice
/// that is none of this step's.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn check_attend_taken(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is AttendEntries,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let LoweringNote::AttendEntries(n) = note else {
        return Err("a node whose note is no attention's over entries");
    };
    let EntriesRead::Taken { words, .. } = n.read else {
        return Err("an attention over all entries, as if a choice had taken them");
    };
    proof {
        reveal(LoweringNote::holds);
    }
    let of_the_given = match reshaped_from(x.steps, n.near.query) {
        Some(v) => v.0 == n.near.given.0,
        None => false,
    };
    if !of_the_given {
        return Err("queries by heads that are another shape of other numbers than the given ones");
    }
    proof {
        assert(n.sized() && n.typed(x.f.values())) by {
            reveal(EntriesNote::holds);
        }
        assert(n.near.is_laid(x.f.values())) by {
            reveal(WindowNote::is_laid);
        }
    }
    check_head(
        x,
        b,
        ProvedOperator::AttendTakenBlocks,
        n.words.as_slice(),
        n.near.rows,
        n.near.value,
    )?;
    if x.asked.contract.body[b].args.len() != 9 {
        return Err("an attention over taken entries with other operands than it has");
    }
    check_operand(x, (b, 8), OperatorInput::Rows(words), (None, None), asks)?;
    let ghost first = asks@;
    let near = check_near(x, b, &n.near, asks)?;
    let (g, Ghost(z)) = find_taken_tables(x, b, n, near.given.0.tables.served)?;
    let found = check_far(x, b, n, (near, g), Ghost(z))?;
    check_choice(x, b, n, &g)?;
    proof {
        let (at, c) = (b as int, x.who.nodes@[b as int].chip as int);
        assert(is_taken_node(x, asks@, (*n, z, found), (at, c))) by {
            reveal(is_taken_node);
            let given = read_so(x.f.values(), OperatorInput::Rows(words), None);
            lemma_operand_kept(x.held(), first, asks@, (at, 8), given);
            assert(choice_stands(x, asks@, *n, g, at, c));
        }
        lemma_taken_right(x, asks@, (*n, z, found), (at, c));
    }
    Ok(())
}

} // verus!
