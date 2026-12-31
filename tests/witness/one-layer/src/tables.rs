//! **What the rows of a deployment's tables mean**: that a format row is `f32`, `bf16` or a whole
//! number of some kind (`format_of`), and that an operator row is a family of this crate
//! (`row_is`), over any linked lists that hold them.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::formats::*;
pub use super::names::FormatTag;
use super::values::*;
use coral_format_tensor::numeric::{Bf16, F32};
use coral_format_tensor::place::FormatAt;
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
use coral_graph_ir::plugin::list::*;
use coral_graph_ir::plugin::op::*;
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::plugin::codec::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
use coral_spec::model::eval::*;
use coral_spec::model::graph::OpId;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The two formats of numbers that are stored rounded.
#[derive(Clone, Copy)]
pub enum Floats {
    /// `f32`.
    Long,
    /// `bf16`.
    Short,
}

/// The list holds `f32` and `bf16`, at the positions that `I` names.
pub trait HoldsFloats<I>: CodecList {
    /// The position of a format.
    spec fn place(f: Floats) -> nat;

    /// The entry there is the format.
    proof fn lemma_place(f: Floats)
        ensures
            Self::place(f) < Self::len(),
            Self::id_at(Self::place(f) as int) == match f {
                Floats::Long => F32::id(),
                Floats::Short => Bf16::id(),
            },
            forall|w: Seq<nat>, lane: int, cells: Seq<Seq<u8>>| #[trigger]
                Self::decode_at(Self::place(f) as int, w, lane, cells) == match f {
                    Floats::Long => F32::decode(w, lane, cells),
                    Floats::Short => Bf16::decode(w, lane, cells),
                },
    ;
}

impl<C: FormatAt<F32, I> + FormatAt<Bf16, J>, I, J> HoldsFloats<(I, J)> for C {
    open spec fn place(f: Floats) -> nat {
        match f {
            Floats::Long => <C as FormatAt<F32, I>>::format_pos(),
            Floats::Short => <C as FormatAt<Bf16, J>>::format_pos(),
        }
    }

    proof fn lemma_place(f: Floats) {
        match f {
            Floats::Long => <C as FormatAt<F32, I>>::lemma_format_at(),
            Floats::Short => <C as FormatAt<Bf16, J>>::lemma_format_at(),
        }
    }
}

/// What a deployment's operators and formats mean, by its rows.
pub open spec fn meaning<O: OpList, C: CodecList>(
    ops: Seq<RegisteredSpec>,
    codecs: Seq<RegisteredSpec>,
) -> Sem {
    Sem { policy: operator_semantics_of::<O>(ops), codecs: codecs_of::<C>(codecs) }
}

impl FormatTag {
    /// What it stands for.
    pub open spec fn den(self) -> CellFormat {
        match self {
            FormatTag::Float => CellFormat::Float,
            FormatTag::Short => CellFormat::Short,
            FormatTag::Word(k) => CellFormat::Word(k.den()),
        }
    }
}

/// The format of row `c`; `None` for one that this crate does not know.
pub fn format_of<C: HoldsFloats<I>, I>(codecs: &Vec<RegisteredSpec>, c: u64) -> (f: Option<
    FormatTag,
>)
    requires
        ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        f matches Some(t) ==> reads_as(
            codecs_of::<C>(codecs@),
            coral_spec::model::eval::CodecId(c as nat),
            t.den(),
        ),
{
    if c >= codecs.len() as u64 {
        return None;
    }
    let row = &codecs[c as usize];
    let i = match C::find(row.id.as_str()) {
        Some(i) => i,
        None => return None,
    };
    if let Some(NumberFormat::Word(k)) = C::format_at_exec(i, row.attributes.as_slice()) {
        proof {
            C::lemma_word_at(i as int, attr_words(row.attributes@));
            reveal(codecs_of);
            reveal(reads_as);
            reveal(decodes_word);
        }
        return Some(FormatTag::Word(k));
    }
    if same_text(row.id.as_str(), F32::id_exec()) {
        proof {
            C::lemma_place(Floats::Long);
            lemma_index_of_entry::<C>(C::place(Floats::Long) as int);
            reveal(codecs_of);
            reveal(reads_as);
        }
        return Some(FormatTag::Float);
    }
    if same_text(row.id.as_str(), Bf16::id_exec()) {
        proof {
            C::lemma_place(Floats::Short);
            lemma_index_of_entry::<C>(C::place(Floats::Short) as int);
            reveal(codecs_of);
            reveal(reads_as);
        }
        return Some(FormatTag::Short);
    }
    None
}

/// Whether operator row `op` is the family `A`.
pub fn row_is<O: At<A, I>, A: OpSpec, I>(ops: &Vec<RegisteredSpec>, op: u64) -> (r: bool)
    requires
        ids_distinct::<O>(),
    ensures
        r ==> op < ops@.len() && forall|cx: CodecEnv| #[trigger]
            operator_is::<A>(
                Sem { policy: operator_semantics_of::<O>(ops@), codecs: cx },
                OpId(op as nat),
                attr_words(ops@[op as int].attributes@),
            ),
{
    if op >= ops.len() as u64 || !same_text(ops[op as usize].id.as_str(), A::id_exec()) {
        return false;
    }
    proof {
        O::lemma_at();
        lemma_index_of_entry::<O>(O::pos() as int);
        reveal(operator_semantics_of);
        reveal(operator_is);
    }
    true
}

} // verus!
