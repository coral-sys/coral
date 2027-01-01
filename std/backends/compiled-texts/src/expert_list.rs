//! **The number formats of DeepSeek-V4's servers** (`WithFp4ExpertCodecs<DenseCodecs>`): what the
//! check of a text takes for granted of a plan's table of codecs holds of every plan that such a
//! server's start took (`lemma_served_expert_tables`), as `lemma_served_tables` says it of the
//! servers of dense models. The list begins with the five formats of stored codes, scales and
//! bounded numbers, and the plain ones stand behind them.
#[cfg(verus_keep_ghost)]
use crate::{codecs::*, readings::lemma_expert_list_reads_made_rows, whole_plan::*};
#[cfg(verus_keep_ghost)]
use coral_format_tensor::{
    bounded::U8Within,
    bounded_words::I64Within,
    lists::{DenseCodecs, WithFp4ExpertCodecs},
    numeric::{Bf16, F32, I32, I64, U32, U8},
    powers::Ue8m0,
    quant::{Fp8E4m3, Fp8E4m3Blk},
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{data::RegisteredSpec, plugin::list::Named};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::{
    checked::tables::reads_the_tables,
    ir::Element,
    meaning::{num::width, KernelResults},
    proofs::{
        floats::{decodes_float, layout_of_float},
        operators::reads_operators,
        table_reads::*,
        words::word_in,
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    data::DeploymentData,
    plugin::library::{codecs_of, decodes_word},
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::DeploymentWire;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{from_wire::*, verify::library_facts, ServedLibrary};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::plan_verifier::env_matches,
    model::eval::{CodecId, Sem},
};
use vstd::prelude::*;

verus! {

/// Each of the plain formats is the first entry with its id: none of the five in front has a name
/// as short.
proof fn lemma_expert_places()
    ensures
        is_first::<WithFp4ExpertCodecs<DenseCodecs>, I32, _>(),
        is_first::<WithFp4ExpertCodecs<DenseCodecs>, I64, _>(),
        is_first::<WithFp4ExpertCodecs<DenseCodecs>, U32, _>(),
        is_first::<WithFp4ExpertCodecs<DenseCodecs>, U8, _>(),
        is_first::<WithFp4ExpertCodecs<DenseCodecs>, Bf16, _>(),
        is_first::<WithFp4ExpertCodecs<DenseCodecs>, F32, _>(),
{
    reveal_strlit("coral/fp8-e4m3-blk");
    reveal_strlit("coral/fp8-e4m3");
    reveal_strlit("coral/ue8m0");
    reveal_strlit("coral/u8-within");
    reveal_strlit("coral/i64-within");
    reveal_strlit("coral/bf16");
    reveal_strlit("coral/f32");
    reveal_strlit("coral/i32");
    reveal_strlit("coral/i64");
    reveal_strlit("coral/u32");
    reveal_strlit("coral/u8");
    assert(Fp8E4m3Blk::id().len() == 18 && Fp8E4m3::id().len() == 14 && Ue8m0::id().len() == 11);
    assert(U8Within::id().len() == 15 && I64Within::id().len() == 16);
    // The letter before the number of bits, or how long the name is, tells each from those before.
    assert(Bf16::id().len() == 10 && F32::id().len() == 9 && I32::id().len() == 9);
    assert(I64::id().len() == 9 && U32::id().len() == 9 && U8::id().len() == 8);
    assert(F32::id()[6] == 'f' && I32::id()[6] == 'i' && I64::id()[6] == 'i' && U32::id()[6]
        == 'u');
    assert(I32::id()[7] == '3' && I64::id()[7] == '6');
}

/// **A row named `coral/i32`, `coral/u32`, `coral/i64` or `coral/u8` reads a cell as the core reads
/// that word**, for this list.
pub proof fn lemma_expert_words(codecs: Seq<RegisteredSpec>, n: int, e: Element)
    requires
        word_in(e) is Some && 0 <= n < codecs.len() && codecs[n].id@ == word_id(e),
    ensures
        decodes_word(
            codecs_of::<WithFp4ExpertCodecs<DenseCodecs>>(codecs),
            CodecId(n as nat),
            word_in(e)->0,
        ),
{
    lemma_expert_places();
    lemma_words_read::<WithFp4ExpertCodecs<DenseCodecs>, _, _, _, _>(codecs, n, e);
}

/// **A row named `coral/bf16` or `coral/f32` reads a cell as the number that its bits are**, for
/// this list.
pub proof fn lemma_expert_floats(codecs: Seq<RegisteredSpec>, n: int, e: Element)
    requires
        e is Bf16 || e is F32,
        0 <= n < codecs.len() && codecs[n].id@ == float_id(e),
    ensures
        decodes_float(
            codecs_of::<WithFp4ExpertCodecs<DenseCodecs>>(codecs),
            CodecId(n as nat),
            layout_of_float(e),
            width(e),
        ),
{
    lemma_expert_places();
    lemma_floats_read::<WithFp4ExpertCodecs<DenseCodecs>, _, _>(codecs, n, e);
}

/// **What the check took for granted of the plan's tables holds in the served session** of
/// DeepSeek-V4, for every plan that the start said yes to and any pinned kernels: of the reading
/// that the codecs' own table gives. `L` is the server's lists; that its operators read the plan's
/// table is shown where that list is known.
pub proof fn lemma_served_expert_tables<
    L: ServedLibrary<Codecs = WithFp4ExpertCodecs<DenseCodecs>>,
>(w: DeploymentWire, d: DeploymentData, sem: Sem, kernels: KernelResults)
    requires
        plan_is(w, d) && library_facts::<L>(d) && env_matches(L::env(d), sem),
        reads_operators(L::env(d).policy, d.policy.ops@),
        has_one_row_of_each(w.policy.codecs@),
    ensures
        reads_the_tables(
            sem,
            reading_of(sem.codecs, w.policy.codecs@, kernels),
            w.policy.ops@,
            w.policy.codecs@,
        ),
        f32_row_is_its_format(w.policy.codecs@, reading_of(sem.codecs, w.policy.codecs@, kernels)),
{
    let own = d.policy.codecs@;
    lemma_same_rows(w, d);
    assert(sem.codecs == codecs_of::<WithFp4ExpertCodecs<DenseCodecs>>(own));
    assert forall|n: int, e: Element|
        word_in(e) is Some && 0 <= n < own.len() && (#[trigger] own[n]).id@ == #[trigger] word_id(
            e,
        ) implies decodes_word(sem.codecs, CodecId(n as nat), word_in(e)->0) by {
        lemma_expert_words(own, n, e);
    }
    lemma_expert_list_reads_made_rows(w.policy.codecs@, own, kernels);
    assert forall|n: int|
        0 <= n < own.len() && (#[trigger] own[n]).id@ == "coral/f32"@ implies decodes_float(
        sem.codecs,
        CodecId(n as nat),
        layout_of_float(Element::F32),
        width(Element::F32),
    ) by {
        lemma_expert_floats(own, n, Element::F32);
    }
    lemma_tables_by_their_rows(w, d, sem, kernels);
}

} // verus!
