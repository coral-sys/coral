//! **The entry of a block out of a pool of raw rows** (`raw_entry`): each row's last positions
//! are read, and of each line the values and the gates are cut out and given to `coral/block-entry`
//! ([`super::entries`]).
//!
//! A line may have the raw rows of more than one compressor, each with its values and its gates:
//! an entry names the first number of either. The bits of a line are cast before they are cut, so
//! two entries of one line share the read and the cast.
use super::entries::block_entry;
#[cfg(verus_keep_ghost)]
use super::entries::{makes_entries, two_lists};
use super::reads::{last_rows, ReadBy, Requests, Seen};
use crate::builder::ModuleBuilder;
#[cfg(verus_keep_ghost)]
use crate::checked::{last_rows::LastRowsNote, note::ModuleValues, of_lines::*, read_lines::*};
use crate::checked::{note::LoweringNote, of_lines::OfLinesNote};
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::HloNum, HloMeaning, RunStart};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{last_rows::stands_last, rows::*};
use crate::why::EmitError;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::entry::BlockEntry;

verus! {

/// A row whose tables are not right has a list with something that is no number, so nothing is
/// asked of the text there; of every other its numbers stand as the lists.
proof fn lemma_entry_of_read(
    n: LastRowsNote,
    b: ModuleValues,
    words: Seq<nat>,
    (values, gates, out): (HloMeaning, HloMeaning, HloMeaning),
    runs: Seq<(u64, u64)>,
)
    requires
        n.holds(b) && runs.len() == 2 && n.places == (1 + words[1]) * words[0],
        forall|a: int| 0 <= a < 2 ==> (#[trigger] runs[a]).0 + runs[a].1 <= n.wide,
        b.ty(n.array).element is U32,
        cut_of(values, (b.m)(n.seen), runs[0].0 as int, (Element::U32, Element::F32)),
        cut_of(gates, (b.m)(n.seen), runs[1].0 as int, (Element::U32, Element::F32)),
        makes_entries(words, n.asked, (values, gates, (b.m)(n.there)), out),
    ensures
        lowers::<ShapedOp<BlockEntry>>(words, n.asked as int, asked_runs(n, b, runs), out),
{
    reveal(tensors_at);
    let xs = asked_runs(n, b, runs);
    let run = |a: int| (runs[a].0 as int, runs[a].1 as int);
    let (v, g) = (n.asked_run(b, run(0), Element::F32), n.asked_run(b, run(1), Element::F32));
    assert(xs =~= two_lists(v, g));
    assert(runs[0].0 + runs[0].1 <= n.wide && runs[1].0 + runs[1].1 <= n.wide);
    reveal(lowers);
    assert forall|w: RunStart, c: int, k: int|
        w.exact && 0 <= c < w.chips && 0 <= k < n.asked implies #[trigger] lowers_at::<
        ShapedOp<BlockEntry>,
    >(words, xs, out, w, c, k) by {
        let t = n.row_for(b, (w, c, k));
        if n.row_known(b, (w, c, t)) {
            lemma_run_stands(n, b, values, run(0), Element::F32, (w, c, k));
            lemma_run_stands(n, b, gates, run(1), Element::F32, (w, c, k));
            reveal(makes_entries);
            assert(lowers_at::<ShapedOp<BlockEntry>>(words, two_lists(v, g), out, w, c, k));
        } else {
            let l = v(w, c, k);
            assert(l == seq![TensorNumbers { numbers: seq![HloNum::Unknown] }]);
            assert(l[0].get(0) == HloNum::Unknown);
            assert(!is_list(Element::F32, l)) by {
                reveal(is_list);
            }
            assert(tensors_at(xs[0], w, c, k) is None);
            assert(!all_known(xs, w, c, k)) by {
                reveal(all_known);
            }
            reveal(lowers_at);
        }
    }
}

/// `coral/block-entry`, words block, before, width, format, of the raw rows that `array` keeps: for
/// each row of the step, or for those that `which` names, of its request's last positions up to its
/// own. The bits of the values stand in a line from number `firsts.0` on, those of the gates from
/// number `firsts.1` on. A line has bits of f32.
///
/// # Errors
/// Words of no such operator, or a pool, tables or sizes that do not fit them.
#[allow(dead_code, reason = "the emitter of entries out of raw rows is to call it")]
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
pub(crate) fn raw_entry(
    b: &mut ModuleBuilder,
    words: &[u64],
    (of, which): (Requests, Option<Val>),
    (array, by): (Val, ReadBy),
    firsts: (u64, u64),
) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> final(b).has(v)),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    const AT: &str = "raw-entry";
    let no = Err(EmitError::Shape { at: AT, why: "the raw rows are not as the words say" });
    if words.len() != 4 || words[1] > 1 {
        return no;
    }
    let (Some(places), Some(many)) = (
        words[0].checked_mul(words[1] + 1),
        words[2].checked_mul(words[1] + 1),
    ) else {
        return no;
    };
    let (Some(end), Some(last)) = (firsts.0.checked_add(many), firsts.1.checked_add(many)) else {
        return no;
    };
    if by.places != places || end > by.wide || last > by.wide || !b.knows(array)
        || !crate::builder::same_element(b.element(array), Element::U32) {
        return no;
    }
    let ghost was = *b;
    let Seen { there, numbers, note } = last_rows(b, of, which, array, by)?;
    let ghost read = *b;
    let cast = b.bits_as(numbers, Element::F32)?;
    let ghost m_cast = b.m(cast);
    let values = b.slice(cast, 2, firsts.0, end)?;
    let ghost m_values = b.m(values);
    let gates = b.slice(cast, 2, firsts.1, last)?;
    let ghost m_gates = b.m(gates);
    let ghost cut = *b;
    let made = block_entry(b, words, note.asked, (values, gates, there))?;
    let mut own = Vec::new();
    own.extend_from_slice(words);
    let mut runs = Vec::new();
    runs.push((firsts.0, many));
    runs.push((firsts.1, many));
    let entry = OfLinesNote {
        of: ProvedOperator::BlockEntry,
        words: own,
        read: note,
        runs,
        value: made,
    };
    proof {
        if was.wf() {
            let (now, ws) = (b.values(), attr_words(words@));
            read.lemma_typed_as(numbers);
            let line = read.type_of(numbers);
            let wide = Ty { element: Element::F32, shape: line.shape };
            let part = Ty { element: Element::F32, shape: line.shape.update(2, many) };
            assert(m_cast == means::bits_as(read.m(numbers), wide));
            assert(forall|w: RunStart| (#[trigger] read.m(numbers)(w)).ty.element is U32) by {
                reveal(typed_as);
            }
            lemma_cut_of(read.m(numbers), (wide, part), firsts.0, Element::U32);
            lemma_cut_of(read.m(numbers), (wide, part), firsts.1, Element::U32);
            assert(entry.words@ =~= words@);
            assert(ws[0] == words@[0] && ws[1] == words@[1]);
            vstd::arithmetic::mul::lemma_mul_is_commutative(ws[0] as int, (1 + ws[1]) as int);
            b.lemma_values_kept(read);
            assert(LoweringNote::LastRows(note).holds(now)) by {
                crate::checked::note::lemma_note_kept(
                    LoweringNote::LastRows(note),
                    now,
                    read.values(),
                );
            }
            assert(note.holds(now)) by {
                reveal(LoweringNote::holds);
            }
            lemma_entry_of_read(note, now, ws, (m_values, m_gates, b.m(made)), entry.runs@);
            assert(entry.holds(now)) by {
                reveal(OfLinesNote::holds);
            }
            assert(LoweringNote::OfLines(entry).holds(now)) by {
                reveal(LoweringNote::holds);
            }
        }
    }
    b.note(LoweringNote::OfLines(entry));
    Ok(made)
}

} // verus!
