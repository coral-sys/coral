//! **What the plan's tables mean**: a contract names an operator and a codec by its row in the
//! policy's table, and the row has a name and words. That the operator of that name is the one that
//! our lemmas speak of, and that the codec of that name reads such numbers, is the linked library's
//! to show ([`crate::proofs::operators`]): a condition here, by name (`reads_the_tables`).
#[cfg(verus_keep_ghost)]
use crate::compose::formats::{has_row_of, names_format};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::ByteReading, num::width, readings::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    floats::{decodes_float, layout_of_float},
    operators::reads_operators,
    words::word_in,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, Sem};
use vstd::prelude::*;

verus! {

/// The plan's own table of what the wire has: row by row the same id and the same words.
#[verifier::opaque]
pub open spec fn same_rows(wire: Seq<RegisteredSpecWire>, table: Seq<RegisteredSpec>) -> bool {
    wire.len() == table.len() && forall|n: int|
        0 <= n < wire.len() ==> (#[trigger] wire[n]).id@ == table[n].id@ && wire[n].attributes@
            == table[n].attributes@
}

/// Each row of the codecs' table that names a format of ours is what `rd` reads that format by, and
/// one of whole numbers reads a word as the core does.
///
/// A row of a format whose numbers are made of an element, and are not the element itself, gives
/// for all bytes the number that the format's reading says, or none where that says none
/// ([`crate::meaning::readings`]):
/// - a code of 8 bits, a scale kept by itself, which is a byte that names a power of two, and a
///   byte or a 64-bit whole number between the two bounds that the row's own words say
///   (`is_value_row`);
/// - a weight in codes, a code times the f32 that is the scale of its block (`is_weight_row`), if
///   the table says how each of the two is read.
///
/// A start says yes only to a table whose every row is a format of the server's own list, so a
/// server without these formats has no such row. Of a table that such a
/// start took this is the first line alone (`lemma_without_made_rows`).
#[verifier::opaque]
pub open spec fn reads_codecs(rd: ByteReading, codecs: Seq<RegisteredSpecWire>) -> bool {
    &&& forall|n: int, e: Element|
        0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, e) ==> {
            &&& (rd.codec)(e) == CodecId(n as nat)
            &&& word_in(e) matches Some(k) ==> decodes_word(rd.codecs, CodecId(n as nat), k)
        }
    &&& forall|n: int, r: CellReading|
        0 <= n < codecs.len() && #[trigger] is_value_row(codecs[n], r) ==> reads_by(
            rd,
            CodecId(n as nat),
            r,
        )
    &&& has_row_of(codecs, Element::F8E4M3Fn) && has_row_of(codecs, Element::F32) ==> forall|n: int|

        0 <= n < codecs.len() && #[trigger] is_weight_row(codecs[n]) ==> reads_by(
            rd,
            CodecId(n as nat),
            CellReading::Weighed,
        )
}

/// **The run reads the four bytes of an f32 as its format says**: a sign, eight bits of exponent
/// and 23 of fraction, and no number where the format has none. A condition of the check's promise
/// of its own, and asked **only of a unit that draws tokens**: the sampler works on the bits of its
/// logits and of its settings as those of f32 numbers.
///
/// The plan's table of codecs is held to it by its row `coral/f32`, whose codec in the linked
/// library reads so (`lemma_dense_floats` of coral-backend-compiled-texts). A text that draws is
/// refused where the table has no such row ([`has_f32_row`][crate::compose::formats]).
///
/// It says nothing of bf16. For a bf16 the condition would leave the exact runs without most of
/// their numbers (`lemma_bf16_is_left_open`).
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn f32_is_its_format(rd: ByteReading) -> bool {
    decodes_float(
        rd.codecs,
        (rd.codec)(Element::F32),
        layout_of_float(Element::F32),
        width(Element::F32),
    )
}

/// **The model and the reading of bytes are those of these tables.** A condition of the check's
/// promise. Of the operators the plan's verifier gives it: the policy that a contract is read by is
/// what the server's own list of operators makes of the deployment's own table, and no two of the
/// list have one id (`policy_of_table`), so each row is the operator of its name
/// (`lemma_table_read`). Two rows of one format would make it false, so the check refuses such a
/// table (`has_one_row_each`).
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
#[verifier::opaque]
pub open spec fn reads_the_tables(
    sem: Sem,
    rd: ByteReading,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> bool {
    &&& rd.codecs == sem.codecs
    &&& forall|table: Seq<RegisteredSpec>| #[trigger]
        same_rows(ops, table) ==> reads_operators(sem.policy, table)
    &&& reads_codecs(rd, codecs)
}

} // verus!
