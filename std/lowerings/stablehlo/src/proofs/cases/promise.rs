//! **The promise of the check speaks of something** (`unit_is_right`): one
//! small program for which all that stands in front of the promise holds together, with a launch
//! that the statement speaks of and a run of it. So a false promise would show: no condition rules
//! the others out.
#[cfg(verus_keep_ghost)]
use super::{wrong::*, *};
#[cfg(verus_keep_ghost)]
use crate::checked::{tables::*, unit::kernels_keep};
#[cfg(verus_keep_ghost)]
use crate::compose::formats::names_format;
#[cfg(verus_keep_ghost)]
use crate::ir::BinaryOperation;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    means,
    readings::{is_value_row, is_weight_row, CellReading},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::operators::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::{
    data::RegisteredSpec,
    plugin::op::{acceptable, attr_words, OpSpec},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::Add;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
use vstd::prelude::*;

verus! {

/// The model whose one operator is `coral/add` with these words, over the small unit's codecs.
pub(crate) open spec fn adds(words: Seq<nat>) -> Sem {
    Sem {
        policy: OperatorSemantics {
            exact: |op: OpId, ins: Seq<Seq<Tensor>>| Add::exact(words, ins),
            rel: |op: OpId, ins: Seq<Seq<Tensor>>, t: Tensor| acceptable::<Add>(words, ins, t),
        },
        codecs: small_codecs(),
    }
}

/// The program that adds the two numbers, on one chip.
spec fn adding() -> Program {
    let one = ChipPlace::On(0);
    small_program(
        1,
        one,
        one,
        means::binary(BinaryOperation::Add, input(0), input(1), one_float()),
        one,
    )
}

/// No other known operator has the name of the sum.
proof fn lemma_name_of_the_sum(k: ProvedOperator)
    requires
        k.id() == "coral/add"@,
    ensures
        k is Add,
{
    reveal(ProvedOperator::stands);
    reveal(ProvedOperator::id);
    reveal_strlit("coral/add");
    reveal_strlit("coral/attention");
    reveal_strlit("coral/attention-scaled");
    reveal_strlit("coral/concat");
    reveal_strlit("coral/feed-word");
    reveal_strlit("coral/gated-sigmoid");
    reveal_strlit("coral/gated-gelu-tanh");
    reveal_strlit("coral/gated-silu");
    reveal_strlit("coral/lookup");
    reveal_strlit("coral/lookup-rows");
    reveal_strlit("coral/matmul");
    reveal_strlit("coral/repeat-slice");
    reveal_strlit("coral/rms-norm");
    reveal_strlit("coral/rms-norm-plus-one");
    reveal_strlit("coral/conv-shift");
    reveal_strlit("coral/conv-step");
    reveal_strlit("coral/gated-delta");
    reveal_strlit("coral/gated-delta-read");
    reveal_strlit("coral/expert-choice");
    reveal_strlit("coral/expert-product");
    reveal_strlit("coral/expert-sum");
    reveal_strlit("coral/expert-weights");
    reveal_strlit("coral/rotate");
    reveal_strlit("coral/rotate-pairs");
    reveal_strlit("coral/sample");
    reveal_strlit("coral/scale");
    reveal_strlit("coral/slice");
    reveal_strlit("coral/cut-gated-silu");
    reveal_strlit("coral/grouped-matmul");
    reveal_strlit("coral/rms-scale");
    reveal_strlit("coral/routed-choice");
    reveal_strlit("coral/routed-weights");
    reveal_strlit("coral/unrotate-pairs");
    reveal_strlit("coral/block-entry");
    reveal_strlit("coral/attend-blocks");
    reveal_strlit("coral/attend-taken-blocks");
    reveal_strlit("coral/lookup-back");
    reveal_strlit("coral/lookup-in-block");
    reveal_strlit("coral/block-scores");
    reveal_strlit("coral/entries-of-part");
    reveal_strlit("coral/choice-by-scores");
    reveal_strlit("coral/quant-mx");
    reveal_strlit("coral/rounded-experts-and-product");
    reveal_strlit("coral/mx-codes");
    reveal_strlit("coral/mx-scales");
    reveal_strlit("coral/hyper-in");
    reveal_strlit("coral/hyper-last");
    reveal_strlit("coral/hyper-out");
    reveal_strlit("coral/hyper-weights");
    assert("coral/add"@.len() == 9);
    match k {
        ProvedOperator::Add => {},
        ProvedOperator::Attention => {
            assert(k.id() == "coral/attention"@ && "coral/attention"@.len() == 15);
        },
        ProvedOperator::AttentionScaled => {
            assert(k.id() == "coral/attention-scaled"@ && "coral/attention-scaled"@.len() == 22);
        },
        ProvedOperator::Concat => {
            assert(k.id() == "coral/concat"@ && "coral/concat"@.len() == 12);
        },
        ProvedOperator::FeedToken => {
            assert(k.id() == "coral/feed-word"@ && "coral/feed-word"@.len() == 15);
        },
        ProvedOperator::GatedSigmoid => {
            assert(k.id() == "coral/gated-sigmoid"@ && "coral/gated-sigmoid"@.len() == 19);
        },
        ProvedOperator::GatedGelu => {
            assert(k.id() == "coral/gated-gelu-tanh"@ && "coral/gated-gelu-tanh"@.len() == 21);
        },
        ProvedOperator::GatedSilu => {
            assert(k.id() == "coral/gated-silu"@ && "coral/gated-silu"@.len() == 16);
        },
        ProvedOperator::Lookup => {
            assert(k.id() == "coral/lookup"@ && "coral/lookup"@.len() == 12);
        },
        ProvedOperator::LookupRows => {
            assert(k.id() == "coral/lookup-rows"@ && "coral/lookup-rows"@.len() == 17);
        },
        ProvedOperator::Matmul => {
            assert(k.id() == "coral/matmul"@ && "coral/matmul"@.len() == 12);
        },
        ProvedOperator::RepeatSlice => {
            assert(k.id() == "coral/repeat-slice"@ && "coral/repeat-slice"@.len() == 18);
        },
        ProvedOperator::RmsNorm => {
            assert(k.id() == "coral/rms-norm"@ && "coral/rms-norm"@.len() == 14);
        },
        ProvedOperator::RmsNormPlusOne => {
            assert(k.id() == "coral/rms-norm-plus-one"@ && "coral/rms-norm-plus-one"@.len() == 23);
        },
        ProvedOperator::ConvShift => {
            assert(k.id() == "coral/conv-shift"@ && "coral/conv-shift"@.len() == 16);
        },
        ProvedOperator::ConvStep => {
            assert(k.id() == "coral/conv-step"@ && "coral/conv-step"@.len() == 15);
        },
        ProvedOperator::GatedDelta => {
            assert(k.id() == "coral/gated-delta"@ && "coral/gated-delta"@.len() == 17);
        },
        ProvedOperator::GatedDeltaRead => {
            assert(k.id() == "coral/gated-delta-read"@ && "coral/gated-delta-read"@.len() == 22);
        },
        ProvedOperator::ExpertChoice => {
            assert(k.id() == "coral/expert-choice"@ && "coral/expert-choice"@.len() == 19);
        },
        ProvedOperator::ExpertProduct => {
            assert(k.id() == "coral/expert-product"@ && "coral/expert-product"@.len() == 20);
        },
        ProvedOperator::ExpertSum => {
            assert(k.id() == "coral/expert-sum"@ && "coral/expert-sum"@.len() == 16);
        },
        ProvedOperator::ExpertWeights => {
            assert(k.id() == "coral/expert-weights"@ && "coral/expert-weights"@.len() == 20);
        },
        ProvedOperator::Rotate => {
            assert(k.id() == "coral/rotate"@ && "coral/rotate"@.len() == 12);
        },
        ProvedOperator::RotatePairs => {
            assert(k.id() == "coral/rotate-pairs"@ && "coral/rotate-pairs"@.len() == 18);
        },
        ProvedOperator::Sample => {
            coral_op_dense::sample::lemma_sample_id();
            assert(k.id() == "coral/sample"@ && "coral/sample"@.len() == 12);
        },
        ProvedOperator::Scale => {
            assert(k.id() == "coral/scale"@ && "coral/scale"@.len() == 11);
        },
        ProvedOperator::Slice => {
            assert(k.id() == "coral/slice"@ && "coral/slice"@.len() == 11);
        },
        ProvedOperator::CutGatedSilu => {
            assert(k.id() == "coral/cut-gated-silu"@ && "coral/cut-gated-silu"@.len() == 20);
        },
        ProvedOperator::GroupedMatmul => {
            assert(k.id() == "coral/grouped-matmul"@ && "coral/grouped-matmul"@.len() == 20);
        },
        ProvedOperator::RmsScale => {
            assert(k.id() == "coral/rms-scale"@ && "coral/rms-scale"@.len() == 15);
        },
        ProvedOperator::RoutedChoice => {
            assert(k.id() == "coral/routed-choice"@ && "coral/routed-choice"@.len() == 19);
        },
        ProvedOperator::RoutedWeights => {
            assert(k.id() == "coral/routed-weights"@ && "coral/routed-weights"@.len() == 20);
        },
        ProvedOperator::UnrotatePairs => {
            assert(k.id() == "coral/unrotate-pairs"@ && "coral/unrotate-pairs"@.len() == 20);
        },
        ProvedOperator::BlockEntry => {
            assert(k.id() == "coral/block-entry"@ && "coral/block-entry"@.len() == 17);
        },
        ProvedOperator::AttendBlocks => {
            assert(k.id() == "coral/attend-blocks"@ && "coral/attend-blocks"@.len() == 19);
        },
        ProvedOperator::AttendTakenBlocks => {
            assert(k.id() == "coral/attend-taken-blocks"@ && "coral/attend-taken-blocks"@.len()
                == 25);
        },
        ProvedOperator::LookupBack => {
            assert(k.id() == "coral/lookup-back"@ && "coral/lookup-back"@.len() == 17);
        },
        ProvedOperator::LookupInBlock => {
            assert(k.id() == "coral/lookup-in-block"@ && "coral/lookup-in-block"@.len() == 21);
        },
        ProvedOperator::BlockScores => {
            assert(k.id() == "coral/block-scores"@ && "coral/block-scores"@.len() == 18);
        },
        ProvedOperator::EntriesOfPart => {
            assert(k.id() == "coral/entries-of-part"@ && "coral/entries-of-part"@.len() == 21);
        },
        ProvedOperator::ChoiceByScores => {
            assert(k.id() == "coral/choice-by-scores"@ && "coral/choice-by-scores"@.len() == 22);
        },
        ProvedOperator::QuantMx => {
            assert(k.id() == "coral/quant-mx"@ && "coral/quant-mx"@.len() == 14);
        },
        ProvedOperator::ExpertsAndProduct => {
            let id = "coral/rounded-experts-and-product"@;
            assert(k.id() == id && id.len() == 33);
        },
        ProvedOperator::MxCodes => {
            assert(k.id() == "coral/mx-codes"@ && "coral/mx-codes"@.len() == 14);
        },
        ProvedOperator::MxScales => {
            assert(k.id() == "coral/mx-scales"@ && "coral/mx-scales"@.len() == 15);
        },
        ProvedOperator::HyperIn => {
            assert(k.id() == "coral/hyper-in"@ && "coral/hyper-in"@.len() == 14);
        },
        ProvedOperator::HyperLast => {
            assert(k.id() == "coral/hyper-last"@ && "coral/hyper-last"@.len() == 16);
        },
        ProvedOperator::HyperOut => {
            assert(k.id() == "coral/hyper-out"@ && "coral/hyper-out"@.len() == 15);
        },
        ProvedOperator::HyperWeights => {
            assert(k.id() == "coral/hyper-weights"@ && "coral/hyper-weights"@.len() == 19);
        },
    }
}

/// The tables of one operator, the sum, and of one codec stand for that model.
pub(crate) proof fn lemma_tables_read(ops: Seq<RegisteredSpecWire>, codecs: Seq<RegisteredSpecWire>)
    requires
        ops.len() == 1 && ops[0].id@ == "coral/add"@,
        codecs.len() == 1 && codecs[0].id@ == "coral/f32"@,
    ensures
        reads_the_tables(adds(attr_words(ops[0].attributes@)), small_reading(), ops, codecs),
{
    reveal(ProvedOperator::stands);
    reveal(ProvedOperator::id);
    reveal(reads_the_tables);
    let words = attr_words(ops[0].attributes@);
    let p = adds(words).policy;
    assert forall|table: Seq<RegisteredSpec>| #[trigger]
        same_rows(ops, table) implies reads_operators(p, table) by {
        reveal(same_rows);
        reveal(reads_operators);
        assert forall|k: ProvedOperator, n: int|
            0 <= n < table.len() && table[n].id@ == k.id() implies #[trigger] k.stands(
            p,
            OpId(n as nat),
            attr_words(table[n].attributes@),
        ) by {
            assert(ops[n].id@ == table[n].id@ && ops[n].attributes@ == table[n].attributes@);
            lemma_name_of_the_sum(k);
            reveal(stands_for);
        }
    }
    assert(reads_codecs(small_reading(), codecs)) by {
        reveal_strlit("coral/bf16");
        reveal_strlit("coral/f32");
        reveal_strlit("coral/i32");
        reveal_strlit("coral/u32");
        reveal_strlit("coral/i64");
        reveal_strlit("coral/fp8-e4m3");
        reveal_strlit("coral/fp8-e4m3-blk");
        reveal_strlit("coral/ue8m0");
        reveal_strlit("coral/u8-within");
        reveal_strlit("coral/i64-within");
        reveal_strlit("coral/u8");
        assert("coral/f32"@.len() == 9 && "coral/u8"@.len() == 8 && "coral/fp8-e4m3"@.len() == 14
            && "coral/fp8-e4m3-blk"@.len() == 18 && "coral/ue8m0"@.len() == 11
            && "coral/u8-within"@.len() == 15 && "coral/i64-within"@.len() == 16);
        assert("coral/f32"@[6] == 'f' && "coral/i32"@[6] == 'i' && "coral/u32"@[6] == 'u'
            && "coral/i64"@[6] == 'i');
        assert forall|n: int, e: Element|
            0 <= n < codecs.len() && #[trigger] names_format(codecs[n].id@, e) implies e is F32 by {
            assert(codecs[n].id@ == "coral/f32"@);
        }
        assert forall|n: int, r: CellReading|
            0 <= n < codecs.len() implies !#[trigger] is_value_row(codecs[n], r) by {
            assert(codecs[n].id@ == "coral/f32"@);
        }
        assert(!is_weight_row(codecs[0]));
        reveal(reads_codecs);
    }
}

/// **All that the promise takes for granted holds together**: the plan's tables stand for a model,
/// no kernel is named, and there is a launch and a run of it over the exact reals, and one where
/// nothing is said of a float.
proof fn the_conditions_hold_together(ops: Seq<RegisteredSpecWire>, codecs: Seq<RegisteredSpecWire>)
    requires
        ops.len() == 1 && ops[0].id@ == "coral/add"@,
        codecs.len() == 1 && codecs[0].id@ == "coral/f32"@,
    ensures
        ({
            let (p, k, rd) = (adding(), small_unit(), small_reading());
            let (sem, l) = (adds(attr_words(ops[0].attributes@)), launch_of(k));
            let (m0, m1) = (holding(131, 129, 0), holding(131, 129, 132));
            &&& reads_the_tables(sem, rd, ops, codecs)
            &&& kernels_keep(Seq::empty(), rd)
            &&& launched(p, k, here(), m0)
            &&& ran(p, rd, l, here(), m0, m1, true) && ran(p, rd, l, here(), m0, m1, false)
        }),
{
    let (p, k, rd) = (adding(), small_unit(), small_reading());
    lemma_tables_read(ops, codecs);
    assert(kernels_keep(Seq::empty(), rd)) by {
        reveal(kernels_keep);
    }
    let (x, y, z) = (131u8, 129u8, 132u8);
    lemma_who(p);
    lemma_taken(p, x, y, true, 0, 0, 0);
    lemma_taken(p, x, y, true, 1, 0, 1);
    reveal(world);
    reveal(crate::meaning::num::two);
    reveal(crate::meaning::num::two_reals);
    lemma_left(p, x, y, z, true, 0);
    lemma_left(p, x, y, z, false, 0);
    lemma_placed(p, holding(x, y, 0));
}

} // verus!
