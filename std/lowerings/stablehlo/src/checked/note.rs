//! **What a proved lowering writes down about the value that it made** ([`LoweringNote`]). The
//! builder keeps the notes beside the module, and it is part of the builder's own books that each
//! one is true (`LoweringNote::holds`): a note is written only where the operator's proof stands.
//! At the end the check of a unit reads them, and holds them against the contract.
//!
//! A note speaks of operators alone. What stands between a port and an operand (another shape, a
//! part, bits read as numbers) needs none: the module's own steps say it, and the check reads
//! those.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
use super::attended::{windowed::WindowedNote, windowed_storing::StoredWindowedNote};
use super::last_rows::LastRowsNote;
use super::coded::{CodedNote, CodesNote};
use super::of_lines::OfLinesNote;
use super::part_scores::{count::PartCountNote, PartScoresNote};
use super::window_note::WindowNote;
use super::entries_note::EntriesNote;
use super::stored_rows::StoredRowsNote;
use super::ended_places::EndedPlacesNote;
use crate::calls::PinnedCall;
use crate::emit::{recurrent::StepOperands, OperatorInput};
#[cfg(verus_keep_ghost)]
use crate::emit::recurrent::{sizes_said, words_count};
#[cfg(verus_keep_ghost)]
use super::stepped::{has_step_operands, step_arrays};
use super::routed::{RoutedCounts, RoutedOperands, SharedExpert};
#[cfg(verus_keep_ghost)]
use super::routed::{is_gate_for_all, is_gated_sum, is_routed};
#[cfg(verus_keep_ghost)]
use super::given_on::lowers_on_first;
use super::rounded_experts::TiledNote;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::meaning::HloMeaning;
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::ByteReading, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::{calls_for, decoded_by, pool_for, rows_of, AttentionArrays},
    attention::kernel_attends,
    attention_stores::{kernel_attends_behind, kernel_stores},
    chosen::{is_chosen, is_chosen_unread, is_well_drawn},
    elements::same_numbers,
    experts::{
        by_score::{chooses_by_score, is_bias},
        choice::{chooses_for_all, chooses_largest, is_logits},
        shared_choice::accepted,
    },
    feed::*,
    joins::*,
    lookup::*,
    low_words::{low_words, takes_low_words},
    moves::*,
    given_bits::numbers_given,
    recurrent_call::kernel_does_the_step,
    recurrent_step::{step_result, steps_by, StepResults},
    norm::rows_of as rows_of_lines,
    part_rows::looks_up_in_part,
    rows::*,
    scaled::is_scaled,
    shared_out::{has_its_rows_of, made_by_the_owner, one_value},
    shared_rows::{between_on, one_for_all},
    states::*,
    store::*,
    storing_call::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    activation::GatedSilu,
    copy::{width_upto, Concat, Lookup, RepeatSlice, Slice},
    feed_token::FeedToken,
    gate::GatedSigmoid,
    experts::{choice::ExpertChoice, weights::ExpertWeights},
    gated::GatedGeluTanh,
    linear::{Add, Matmul},
    norm::RmsNorm,
    norm_plus_one::RmsNormPlusOne,
    rotate::{Rotate, RotatePairs},
    routed::{RoutedChoice, RoutedWeights},
    scale::Scale,
};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    mx::QuantMx,
    mx_parts::{MxCodes, MxScales, PartOp},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::rounding::row::lowers_within;
#[cfg(verus_keep_ghost)]
use coral_op_hyper_connections::mixing::{HyperIn, HyperLast, HyperOut, HyperWeights};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::{cut_gated_silu::CutGatedSilu, rms_scale::RmsScale, shaped::ShapedOp};
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::{
    attend::{AttendBlocks, GroupedMatmul, UnrotatePairs},
    entry::{BlockEntry, LookupBack, LookupInBlock},
    taken::AttendTakenBlocks,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::ChoiceByScores;
use vstd::prelude::*;

mod kept;
#[cfg(verus_keep_ghost)]
pub(crate) use kept::{lemma_note_kept, lemma_notes_kept, lemma_own_rows_kept};

verus! {

/// **The values of a module**: what each is in a run, and its type. A builder has them, and the
/// module that it makes has the same.
pub ghost struct ModuleValues {
    /// What a value is.
    pub m: spec_fn(Val) -> HloMeaning,
    /// The type of each.
    pub types: Seq<Ty>,
    /// How many chips run the module.
    pub chips: int,
}

impl ModuleValues {
    /// The module has the value.
    pub(crate) open spec fn has(self, v: Val) -> bool {
        v.0 < self.types.len()
    }

    /// The type of a value.
    pub(crate) open spec fn ty(self, v: Val) -> Ty {
        self.types[v.0 as int]
    }

    /// What an operand is.
    pub(crate) open spec fn operand(self, x: OperatorInput) -> OperandMeaning {
        match x {
            OperatorInput::Rows(v) => OperandMeaning::Rows((self.m)(v)),
            OperatorInput::Flat(v) => OperandMeaning::Flat((self.m)(v)),
        }
    }

    /// All that `old` had is here as it was.
    #[verifier::opaque]
    pub(crate) open spec fn keep(self, old: ModuleValues) -> bool {
        &&& self.chips == old.chips
        &&& forall|v: Val| #[trigger]
            old.has(v) ==> self.has(v) && (self.m)(v) == (old.m)(v) && self.ty(v) == old.ty(v)
    }
}

/// What a lowering says of the value that it made. Each value named is one of the module's.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LoweringNote {
    /// On each chip `value` is the operator of what the chip has of `operands`, for each of `rows`
    /// items. Of an operator that only moves numbers it is said of each element too, whatever it
    /// is.
    Made {
        /// The operator.
        of: ProvedOperator,
        /// Its words.
        words: Vec<u64>,
        /// How many items.
        rows: u64,
        /// Its operands, in order.
        operands: Vec<OperatorInput>,
        /// Whether the check is to show that every chip has the same: then each operand has to be
        /// alike on all chips. The note itself promises nothing of it.
        alike: bool,
        /// The value.
        value: Val,
    },
    /// On every chip each row of `value` is the operator of what ONE chip has of `operands`, the
    /// chip whose run of the rows it is in (`made_by_the_owner`): the chips share the rows out, and
    /// a gather gives all of them to every chip.
    SharedOut {
        /// The operator.
        of: ProvedOperator,
        /// Its words.
        words: Vec<u64>,
        /// How many items, of all chips together.
        rows: u64,
        /// Its operands, in order, each with the rows of all chips.
        operands: Vec<OperatorInput>,
        /// The value.
        value: Val,
    },
    /// On each chip `own` are its own rows of `all`, which has the rows of all chips, one chip's
    /// behind the other's: one value both ways, for an operator that the chips go on with by
    /// shared-out rows.
    OwnRows {
        /// How many items, of all chips together.
        rows: u64,
        /// All rows, on every chip.
        all: Val,
        /// The chip's own.
        own: Val,
    },
    /// On every chip `value` is the operator of all chips' `parts`, chip `p`'s as operand `p`.
    Joined {
        /// The operator: `Add`, or `Concat`.
        of: ProvedOperator,
        /// Its words.
        words: Vec<u64>,
        /// How many items.
        rows: u64,
        /// What each chip has.
        parts: Val,
        /// The value.
        value: Val,
    },
    /// On each chip `value` is the slice `words` of each of `rows` rows of `x`, but from the chip's
    /// own first number on, whatever the words say of it. It is said of each element, whatever that
    /// is.
    OwnRun {
        /// The words of `coral/slice`.
        words: Vec<u64>,
        /// How many items.
        rows: u64,
        /// The first number of each chip.
        firsts: Vec<u64>,
        /// The rows.
        x: Val,
        /// The value.
        value: Val,
    },
    /// On chip `c` `value` is `coral/lookup-rows` of the chip's `numbers` in its own `table`, which
    /// has the rows from `c * entries` on of a larger one: so its last word is another on each
    /// chip. It is said of numbers that name a row of the whole table.
    LookedUpInPart {
        /// The numbers of an item's row.
        places: u64,
        /// The rows that each chip has.
        entries: u64,
        /// The numbers of a row of the table.
        width: u64,
        /// How many items.
        rows: u64,
        /// The rows of numbers.
        numbers: Val,
        /// The chip's rows of the table.
        table: Val,
        /// The value.
        value: Val,
    },
    /// **`value` is a weight that lies as codes and scales**: on every chip it has at `[n, k]` the
    /// exact product of number `[n, k]` of `codes` and number `[n / rows, k / columns]` of
    /// `scales`, wherever both are numbers. It speaks of three values of the program: not of a
    /// port, nor of how the scales were spread.
    Weighed {
        /// The codes.
        codes: Val,
        /// The scale of each block.
        scales: Val,
        /// The rows of a block.
        rows: u64,
        /// The columns of a block.
        columns: u64,
        /// The weight.
        value: Val,
    },
    /// On each chip `value` is `coral/lookup` of the chip's `numbers` in the table of 64-bit
    /// numbers that `table` has as pairs of 32-bit words, the low one first (`low_words`): an array
    /// of i32 whose rows are twice `width` long. And whatever the table has, each number of `value`
    /// is the low word of the pair that `numbers` names.
    LookedUpInWords {
        /// The numbers of an item's row.
        places: u64,
        /// The rows of the table.
        entries: u64,
        /// The numbers of a row of the table, each of two words.
        width: u64,
        /// How many items.
        rows: u64,
        /// The rows of numbers.
        numbers: Val,
        /// The table, in words.
        table: Val,
        /// Whether the check is to show that every chip has the same, as of a made value.
        alike: bool,
        /// The value.
        value: Val,
    },
    /// `value` is `pool` with the keys and values of `rows` rows stored at their slots, and
    /// everything else as it was, to the bit.
    Stored {
        /// How many rows.
        rows: u64,
        /// The pool before.
        pool: Val,
        /// The slot of each row.
        slots: Val,
        /// The keys, as bits.
        keys: Val,
        /// The values, as bits.
        values: Val,
        /// The pool after.
        value: Val,
    },
    /// `value` is, for each of `requests` requests, the unit of `store` that `from` names, to the
    /// bit.
    Taken {
        /// How many requests.
        requests: u64,
        /// The store.
        store: Val,
        /// The unit that each request starts from.
        from: Val,
        /// What stands there.
        value: Val,
    },
    /// `value` is `store` with each request's `new` state in the unit that `to` names, and unit 0
    /// and every unit that no request names as they were, to the bit.
    Put {
        /// How many requests.
        requests: u64,
        /// The store before.
        store: Val,
        /// The unit that each request leaves its state in.
        to: Val,
        /// The states.
        new: Val,
        /// The store after.
        value: Val,
    },
    /// On every chip `value` is the token that each of `rows` items takes in, by what the **first**
    /// chip has: its pick where its word is not 0, else the host's. It is one of the vocabulary.
    Fed {
        /// The one word of `coral/feed-word`, the vocabulary.
        words: Vec<u64>,
        /// How many items.
        rows: u64,
        /// The host's tokens.
        leaf: Val,
        /// The pick that each item's number names.
        picks: Val,
        /// Each item's word.
        has: Val,
        /// The tokens.
        value: Val,
    },
    /// `value` is what the pinned kernel `call` gives for the queries, over the pages of `pool`
    /// that the tables name, the arrays laid as the kernel takes them.
    Attended {
        /// The operator's words.
        words: Vec<u64>,
        /// The kernel.
        call: PinnedCall,
        /// Each row's query.
        queries: Val,
        /// The pool that it reads: behind the step's own store, what that left.
        pool: Val,
        /// Each request's pages.
        pages: Val,
        /// Each request's length.
        lens: Val,
        /// Each request's first row.
        starts: Val,
        /// The value.
        value: Val,
    },
    /// `value` is the attention `words` of each row of `queries` over the pool `left`, and `left`
    /// is `pool` with the step's `keys` and `values` stored, both by the one pinned kernel `call`.
    /// The kernel finds each row's place by the three tables and is given no slots. Whether it does
    /// so is asked beside the note (`LoweringNote::asks`).
    StoredAndAttended {
        /// The operator's words.
        words: Vec<u64>,
        /// The kernel.
        call: PinnedCall,
        /// The rows that ask.
        queries: Val,
        /// Each row's key, in floats.
        keys: Val,
        /// Each row's value, in floats.
        values: Val,
        /// The pool as it was before the step.
        pool: Val,
        /// Each request's pages.
        pages: Val,
        /// Each request's length, the step's rows counted.
        lens: Val,
        /// Each request's first row.
        starts: Val,
        /// The table of the launch's slots, whole, an input of the program. **The kernel is not
        /// given it, and the note says nothing of it** but that it is a value: which table the
        /// contract means is the check's to find out.
        slots: Val,
        /// The rows that came back.
        value: Val,
        /// The pool that came back.
        left: Val,
    },
    /// On every chip `value` is what the **first** chip has of `own`, and `own` is there
    /// `coral/expert-weights` of what the first chip has of `operands`, for each of `rows` items.
    GivenOn {
        /// The operator.
        of: ProvedOperator,
        /// Its words.
        words: Vec<u64>,
        /// How many items.
        rows: u64,
        /// Its operands, in order.
        operands: Vec<OperatorInput>,
        /// What each chip computed.
        own: Val,
        /// The first one's, on all.
        value: Val,
    },
    /// `value` is the routed sum of a row's experts: the contract's nodes for all chips' parts,
    /// their sum over the chips and the weighed sum behind it, as one value
    /// ([`crate::proofs::experts::routed`]).
    Routed {
        /// The counts.
        sizes: RoutedCounts,
        /// What the sum is of.
        operands: RoutedOperands,
        /// The value.
        value: Val,
    },
    /// `value` is the routed sum and the shared expert's result behind its gate, as one value
    /// ([`crate::proofs::experts::shared`]).
    Gated {
        /// The counts of the routed sum.
        sizes: RoutedCounts,
        /// What it is of.
        operands: RoutedOperands,
        /// The shared expert.
        shared: SharedExpert,
        /// How far each row opens it.
        gate: Val,
        /// The value.
        value: Val,
    },
    /// `value` is on every chip how far each row opens the shared expert, by the first chip's row.
    GateForAll {
        /// The rows.
        x: Val,
        /// The line of weights.
        share: Val,
        /// The value.
        value: Val,
    },
    /// `value` is on every chip the numbers of the experts that one chip takes for each row, by
    /// `coral/expert-choice` of what this chip has of `logits`, or with a bias by
    /// `coral/routed-choice` of both.
    Experts {
        /// The operator's words. Of both the first two are how many experts there are, and how many
        /// a row takes.
        words: Vec<u64>,
        /// How many items.
        rows: u64,
        /// The logits, a row an item.
        logits: Val,
        /// A bias for each expert, one run for all items.
        bias: Option<Val>,
        /// Whether each chip takes them for its own run of the rows, and not the first one for all.
        by_owner: bool,
        /// The value.
        value: Val,
    },
    /// `read` is what each row of a recurrent layer reads, `kept` the inputs that each request
    /// keeps and `memories` the store of memories, all three by the one pinned kernel `call`, which
    /// is one of those that are believed. That it does the layer's step is asked beside the note.
    Stepped {
        /// The words of `coral/conv-step`.
        conv: Vec<u64>,
        /// The words of `coral/gated-delta-read`.
        delta: Vec<u64>,
        /// The kernel.
        call: PinnedCall,
        /// What it is given.
        operands: StepOperands,
        /// The inputs that each request keeps now, as bits.
        kept: Val,
        /// The store of memories that came back.
        memories: Val,
        /// What each row reads.
        read: Val,
    },
    /// On every chip `value` is the token that `coral/sample` chooses for each row, where it has
    /// one value for it: of the logits that the chips have in parts, one behind the other, and of
    /// the settings and the position, where all chips have these alike. A row that is drawn has a
    /// token that the operator accepts. And each token lies between two bounds, and is one on all
    /// chips, whatever came in.
    Chosen {
        /// The operator's words: the vocabulary.
        words: Vec<u64>,
        /// How many items.
        rows: u64,
        /// What each chip has of the logits.
        part: Val,
        /// The settings and the position that the text reads. **None: it reads none**, and gives a
        /// drawn row the first of its largest logits as well. So the check has to show that no row
        /// is drawn.
        read: Option<(Val, Val)>,
        /// The value.
        value: Val,
        /// No token is below it.
        least: i64,
        /// No token is above it.
        most: i64,
    },
    /// `value` is `sum`, a sum in f32, in the format that it is stored in: wherever `value` is
    /// known `sum` is that number. An operator that is given `value` may compute on `sum`
    /// ([`crate::emit::NormInput`]). It is of no node: the sum's own note is beside it.
    RoundedSum {
        /// The sum as it was computed.
        sum: Val,
        /// The value.
        value: Val,
    },
    /// `value` is what a pinned kernel with key heads, a window or a scale of its own gives for the
    /// queries, over the pages of a pool.
    AttendedWindowed(WindowedNote),
    /// `value` is what a pinned kernel adds up of a chip's experts for each row, over the bytes of
    /// their file, and the shared expert's last product.
    Tiled(TiledNote),
    /// `value` is what such a kernel gives that also stores the step's rows, and `left` the pool
    /// that it gives back.
    StoredWindowed(StoredWindowedNote),
    /// A value is a pool with rows of numbers stored, one a position.
    StoredRows(StoredRowsNote),
    /// A value is the places that the rows of a list go to in a store of entries.
    EndedPlaces(EndedPlacesNote),
    /// A value has the last rows of each row's request, read out of an array by plain operations.
    LastRows(LastRowsNote),
    /// `value` is an operator of runs of the numbers that such a read has of each row.
    OfLines(OfLinesNote),
    /// `score` is on each chip the scores of its part.
    PartScores(PartScoresNote),
    /// `value` is on each chip how many entries its part has.
    PartCount(PartCountNote),
    /// `value` is the attention of each row over its last kept rows, by plain operations.
    AttendWindow(WindowNote),
    /// The same over entries of closed blocks beside the window.
    AttendEntries(EntriesNote),
    /// Two values have the bytes of a row that is kept in codes.
    Coded(CodedNote),
    /// A value has the bytes of the numbers of a row that is kept in codes without a mark: the
    /// index's, whose scale is an array of its own.
    Codes(CodesNote),
}

impl ProvedOperator {
    /// `out` is this operator of `xs`, for each item on each chip, over the exact reals.
    pub(crate) open spec fn lowers(
        self,
        words: Seq<nat>,
        rows: int,
        xs: Seq<OperandMeaning>,
        out: HloMeaning,
    ) -> bool {
        match self {
            ProvedOperator::Add => lowers::<Add>(words, rows, xs, out),
            ProvedOperator::Concat => lowers::<Concat>(words, rows, xs, out),
            ProvedOperator::ExpertWeights => lowers::<ExpertWeights>(words, rows, xs, out),
            ProvedOperator::GatedSigmoid => lowers::<GatedSigmoid>(words, rows, xs, out),
            ProvedOperator::GatedGelu => lowers::<GatedGeluTanh>(words, rows, xs, out),
            ProvedOperator::GatedSilu => lowers::<GatedSilu>(words, rows, xs, out),
            ProvedOperator::Lookup => lowers::<Lookup>(words, rows, xs, out),
            ProvedOperator::Matmul => lowers::<Matmul>(words, rows, xs, out),
            ProvedOperator::RepeatSlice => lowers::<RepeatSlice>(words, rows, xs, out),
            ProvedOperator::RmsNorm => lowers::<RmsNorm>(words, rows, xs, out),
            ProvedOperator::RmsNormPlusOne => lowers::<RmsNormPlusOne>(words, rows, xs, out),
            ProvedOperator::Rotate => lowers::<Rotate>(words, rows, xs, out),
            ProvedOperator::RotatePairs => lowers::<RotatePairs>(words, rows, xs, out),
            ProvedOperator::Scale => lowers::<Scale>(words, rows, xs, out),
            ProvedOperator::Slice => lowers::<Slice>(words, rows, xs, out),
            ProvedOperator::CutGatedSilu => lowers::<ShapedOp<CutGatedSilu>>(words, rows, xs, out),
            ProvedOperator::GroupedMatmul => lowers::<ShapedOp<GroupedMatmul>>(
                words,
                rows,
                xs,
                out,
            ),
            ProvedOperator::RmsScale => lowers::<ShapedOp<RmsScale>>(words, rows, xs, out),
            ProvedOperator::RoutedWeights => lowers::<RoutedWeights>(words, rows, xs, out),
            ProvedOperator::UnrotatePairs => lowers::<ShapedOp<UnrotatePairs>>(
                words,
                rows,
                xs,
                out,
            ),
            ProvedOperator::BlockEntry => lowers::<ShapedOp<BlockEntry>>(words, rows, xs, out),
            ProvedOperator::AttendBlocks => lowers::<ShapedOp<AttendBlocks>>(words, rows, xs, out),
            ProvedOperator::AttendTakenBlocks => lowers::<ShapedOp<AttendTakenBlocks>>(
                words,
                rows,
                xs,
                out,
            ),
            ProvedOperator::LookupBack => lowers::<ShapedOp<LookupBack>>(words, rows, xs, out),
            ProvedOperator::LookupInBlock => lowers::<ShapedOp<LookupInBlock>>(
                words,
                rows,
                xs,
                out,
            ),
            // For a row that no float holds these say nothing (`lowers_within`).
            ProvedOperator::QuantMx => lowers_within::<QuantMx>(words, rows, xs, out),
            ProvedOperator::MxCodes => lowers_within::<PartOp<MxCodes>>(words, rows, xs, out),
            ProvedOperator::MxScales => lowers_within::<PartOp<MxScales>>(words, rows, xs, out),
            ProvedOperator::HyperIn => lowers::<ShapedOp<HyperIn>>(words, rows, xs, out),
            ProvedOperator::HyperLast => lowers::<ShapedOp<HyperLast>>(words, rows, xs, out),
            ProvedOperator::HyperOut => lowers::<ShapedOp<HyperOut>>(words, rows, xs, out),
            ProvedOperator::HyperWeights => lowers::<ShapedOp<HyperWeights>>(words, rows, xs, out),
            // What these read is not one tensor of each operand: their notes are cases of their
            // own.
            ProvedOperator::Attention
            | ProvedOperator::AttentionScaled
            | ProvedOperator::ExpertsAndProduct
            | ProvedOperator::ConvShift
            | ProvedOperator::ConvStep
            | ProvedOperator::FeedToken
            | ProvedOperator::GatedDelta
            | ProvedOperator::GatedDeltaRead
            | ProvedOperator::ExpertChoice
            | ProvedOperator::RoutedChoice
            | ProvedOperator::ExpertProduct
            | ProvedOperator::ExpertSum
            | ProvedOperator::LookupRows
            | ProvedOperator::BlockScores
            | ProvedOperator::EntriesOfPart
            | ProvedOperator::ChoiceByScores
            | ProvedOperator::Sample => false,
        }
    }

    /// `out` is this operator of `xs` by rows that the chips share out (`made_by_the_owner`);
    /// `size`: the chips, and the rows of them all.
    #[verifier::opaque]
    pub(crate) open spec fn shares_out(
        self,
        words: Seq<nat>,
        size: (int, int),
        xs: Seq<OperandMeaning>,
        out: HloMeaning,
    ) -> bool {
        match self {
            ProvedOperator::Add => { made_by_the_owner(one_value::<Add>(words), size, xs, out) },
            ProvedOperator::Concat => { made_by_the_owner(one_value::<Concat>(words), size, xs, out)
            },
            ProvedOperator::ExpertWeights => {
                made_by_the_owner(one_value::<ExpertWeights>(words), size, xs, out)
            },
            ProvedOperator::GatedSigmoid => {
                made_by_the_owner(one_value::<GatedSigmoid>(words), size, xs, out)
            },
            ProvedOperator::GatedGelu => {
                made_by_the_owner(one_value::<GatedGeluTanh>(words), size, xs, out)
            },
            ProvedOperator::GatedSilu => {
                made_by_the_owner(one_value::<GatedSilu>(words), size, xs, out)
            },
            ProvedOperator::Lookup => { made_by_the_owner(one_value::<Lookup>(words), size, xs, out)
            },
            ProvedOperator::Matmul => { made_by_the_owner(one_value::<Matmul>(words), size, xs, out)
            },
            ProvedOperator::RepeatSlice => {
                made_by_the_owner(one_value::<RepeatSlice>(words), size, xs, out)
            },
            ProvedOperator::RmsNorm => {
                made_by_the_owner(one_value::<RmsNorm>(words), size, xs, out)
            },
            ProvedOperator::RmsNormPlusOne => {
                made_by_the_owner(one_value::<RmsNormPlusOne>(words), size, xs, out)
            },
            ProvedOperator::Rotate => { made_by_the_owner(one_value::<Rotate>(words), size, xs, out)
            },
            ProvedOperator::RotatePairs => {
                made_by_the_owner(one_value::<RotatePairs>(words), size, xs, out)
            },
            ProvedOperator::Scale => { made_by_the_owner(one_value::<Scale>(words), size, xs, out)
            },
            ProvedOperator::Slice => { made_by_the_owner(one_value::<Slice>(words), size, xs, out)
            },
            ProvedOperator::CutGatedSilu => {
                made_by_the_owner(one_value::<ShapedOp<CutGatedSilu>>(words), size, xs, out)
            },
            ProvedOperator::GroupedMatmul => {
                made_by_the_owner(one_value::<ShapedOp<GroupedMatmul>>(words), size, xs, out)
            },
            ProvedOperator::RmsScale => {
                made_by_the_owner(one_value::<ShapedOp<RmsScale>>(words), size, xs, out)
            },
            ProvedOperator::RoutedWeights => {
                made_by_the_owner(one_value::<RoutedWeights>(words), size, xs, out)
            },
            ProvedOperator::UnrotatePairs => {
                made_by_the_owner(one_value::<ShapedOp<UnrotatePairs>>(words), size, xs, out)
            },
            ProvedOperator::BlockEntry => {
                made_by_the_owner(one_value::<ShapedOp<BlockEntry>>(words), size, xs, out)
            },
            ProvedOperator::LookupBack => {
                made_by_the_owner(one_value::<ShapedOp<LookupBack>>(words), size, xs, out)
            },
            ProvedOperator::LookupInBlock => {
                made_by_the_owner(one_value::<ShapedOp<LookupInBlock>>(words), size, xs, out)
            },
            ProvedOperator::HyperIn => {
                made_by_the_owner(one_value::<ShapedOp<HyperIn>>(words), size, xs, out)
            },
            ProvedOperator::HyperLast => {
                made_by_the_owner(one_value::<ShapedOp<HyperLast>>(words), size, xs, out)
            },
            ProvedOperator::HyperOut => {
                made_by_the_owner(one_value::<ShapedOp<HyperOut>>(words), size, xs, out)
            },
            ProvedOperator::HyperWeights => {
                made_by_the_owner(one_value::<ShapedOp<HyperWeights>>(words), size, xs, out)
            },
            ProvedOperator::AttendBlocks => {
                made_by_the_owner(one_value::<ShapedOp<AttendBlocks>>(words), size, xs, out)
            },
            ProvedOperator::AttendTakenBlocks => {
                made_by_the_owner(one_value::<ShapedOp<AttendTakenBlocks>>(words), size, xs, out)
            },
            // Operators with no note of the first kind, and those that choose.
            _ => false,
        }
    }

    /// Of an operator that only moves numbers: **which element of its operands each element of
    /// `out` is, whatever that is**, a number, or the bits of one as memory has them. Nothing of
    /// the others.
    pub(crate) open spec fn moves_elements(
        self,
        words: Seq<nat>,
        rows: int,
        xs: Seq<HloMeaning>,
        out: HloMeaning,
    ) -> bool {
        match self {
            ProvedOperator::Concat => {
                let width = width_upto(words, (words.len() - 1) as nat);
                let from = one_behind_the_other(widths_of(words), width as int);
                words.len() == xs.len() + 1 && moved(out, xs, rows, (words[0] * width) as int, from)
            },
            ProvedOperator::RepeatSlice => {
                let from = run_again(words[1] as int, words[2] as int);
                words.len() == 4 && xs.len() == 1 && moved(
                    out,
                    xs,
                    rows,
                    (words[3] * words[2]) as int,
                    from,
                )
            },
            ProvedOperator::Slice => {
                let from = run_from(words[1] as int, words[2] as int, words[3] as int);
                words.len() == 4 && xs.len() == 1 && moved(
                    out,
                    xs,
                    rows,
                    (words[0] * words[3]) as int,
                    from,
                )
            },
            ProvedOperator::Lookup => xs.len() == 2 && words.len() == 3 && looks_up(
                out,
                xs[0],
                xs[1],
                LookupSizes {
                    rows: rows as u64,
                    places: words[0] as u64,
                    entries: words[1] as u64,
                    width: words[2] as u64,
                },
            ),
            _ => true,
        }
    }

    /// `out` is on every chip this operator of all chips' parts `x`; no other than these has it.
    /// Of the parts one behind the other it is said element by element, whatever they are.
    pub(crate) open spec fn joins(
        self,
        words: Seq<nat>,
        chips: int,
        rows: int,
        x: HloMeaning,
        out: HloMeaning,
    ) -> bool {
        match self {
            ProvedOperator::Add => joins::<Add>(words, chips, rows, x, out),
            ProvedOperator::ChoiceByScores => joins::<ChoiceByScores>(words, chips, rows, x, out),
            ProvedOperator::Concat => {
                &&& words.len() == chips + 1 && words[0] == 1
                &&& forall|p: int| 0 < p < words.len() ==> #[trigger] words[p] == words[1]
                &&& in_order(out, x, chips, words[1] as int)
            },
            _ => false,
        }
    }
}

/// The value has a row of numbers for each of `rows` items.
pub(crate) open spec fn is_rows(t: Ty, rows: u64) -> bool {
    t.shape.len() == 2 && t.shape[0] == rows
}

/// The types of a fed token: the host's tokens, the picks, the words and the tokens.
pub(crate) open spec fn are_fed_types(leaf: Ty, picks: Ty, has: Ty, value: Ty, rows: u64) -> bool {
    let token = Ty { element: Element::I32, shape: seq![rows, 1] };
    &&& leaf == token && value == token
    &&& picks == (Ty { element: Element::I64, shape: seq![rows, 1] })
    &&& has == (Ty { element: Element::I32, shape: seq![rows] })
}

/// **Each chip's `own` are its rows of `all`**, `rows` of them on all chips together.
#[verifier::opaque]
pub(crate) open spec fn is_own_rows(b: ModuleValues, rows: u64, all: Val, own: Val) -> bool {
    &&& b.has(all) && b.has(own) && is_rows(b.ty(all), rows)
    &&& 0 < b.chips && rows as int % b.chips == 0
    &&& b.ty(own) == (Ty {
        element: b.ty(all).element,
        shape: seq![(rows as int / b.chips) as u64, b.ty(all).shape[1]],
    })
    &&& has_its_rows_of(
        OperandMeaning::Rows((b.m)(own)),
        OperandMeaning::Rows((b.m)(all)),
        (b.chips, rows as int),
    )
}

impl LoweringNote {
    /// **The note is true of a module with these values.**
    #[verifier::opaque]
    pub(crate) open spec fn holds(self, b: ModuleValues) -> bool {
        match self {
            LoweringNote::SharedOut { of, words, rows, operands, value } => {
                &&& b.has(value) && is_rows(b.ty(value), rows)
                &&& 0 < b.chips && rows as int % b.chips == 0
                &&& forall|a: int|
                    0 <= a < operands@.len() ==> b.has((#[trigger] operands@[a]).val())
                &&& of.shares_out(
                    attr_words(words@),
                    (b.chips, rows as int),
                    operands@.map_values(|x: OperatorInput| b.operand(x)),
                    (b.m)(value),
                )
            },
            LoweringNote::OwnRows { rows, all, own } => is_own_rows(b, rows, all, own),
            LoweringNote::Made { of, words, rows, operands, value, .. } => {
                let ws = attr_words(words@);
                &&& b.has(value) && is_rows(b.ty(value), rows)
                &&& forall|a: int|
                    0 <= a < operands@.len() ==> b.has((#[trigger] operands@[a]).val())
                &&& of.lowers(
                    ws,
                    rows as int,
                    operands@.map_values(|x: OperatorInput| b.operand(x)),
                    (b.m)(value),
                )
                &&& of.moves_elements(
                    ws,
                    rows as int,
                    operands@.map_values(|x: OperatorInput| (b.m)(x.val())),
                    (b.m)(value),
                )
            },
            LoweringNote::RoundedSum { sum, value } => {
                &&& b.has(sum) && b.has(value)
                &&& b.ty(sum) == (Ty { element: Element::F32, shape: b.ty(value).shape })
                &&& same_numbers((b.m)(sum), (b.m)(value))
            },
            LoweringNote::LookedUpInPart {
                places,
                entries,
                width,
                rows,
                numbers,
                table,
                value,
            } => {
                let s = LookupSizes { rows, places, entries, width };
                &&& b.has(numbers) && b.has(table) && b.has(value)
                &&& b.ty(numbers).shape == seq![rows, places] && !float_format(
                    b.ty(numbers).element,
                )
                &&& b.ty(table).shape == seq![entries, width] && places * width <= u64::MAX
                &&& b.ty(value) == (Ty {
                    element: b.ty(table).element,
                    shape: rows_of_lines(rows, places, width),
                })
                &&& looks_up_in_part((b.m)(value), (b.m)(numbers), (b.m)(table), s, b.chips)
            },
            LoweringNote::LookedUpInWords {
                places,
                entries,
                width,
                rows,
                numbers,
                table,
                value,
                ..
            } => {
                &&& b.has(numbers) && b.has(table) && b.has(value) && is_rows(b.ty(value), rows)
                &&& lowers::<Lookup>(
                    seq![places as nat, entries as nat, width as nat],
                    rows as int,
                    seq![
                        OperandMeaning::Rows((b.m)(numbers)),
                        OperandMeaning::Flat(low_words((b.m)(table))),
                    ],
                    (b.m)(value),
                )
                &&& takes_low_words(
                    (b.m)(value),
                    (b.m)(numbers),
                    (b.m)(table),
                    LookupSizes { rows, places, entries, width },
                )
            },
            LoweringNote::Joined { of, words, rows, parts, value } => {
                &&& b.has(parts) && b.has(value) && is_rows(b.ty(value), rows)
                &&& of.joins(attr_words(words@), b.chips, rows as int, (b.m)(parts), (b.m)(value))
            },
            LoweringNote::OwnRun { words, rows, firsts, x, value } => {
                &&& b.has(x) && b.has(value) && is_rows(b.ty(value), rows)
                &&& b.ty(value).element == b.ty(x).element
                &&& words@.len() == 4 && firsts@.len() == b.chips
                &&& forall|c: int|
                    0 <= c < firsts@.len() ==> #[trigger] moved_on(
                        (b.m)(value),
                        seq![(b.m)(x)],
                        c,
                        rows as int,
                        words@[0] * words@[3],
                        run_from(words@[1] as int, firsts@[c] as int, words@[3] as int),
                    )
            },
            LoweringNote::Weighed { codes, scales, rows, columns, value } => {
                &&& b.has(codes) && b.has(scales) && b.has(value)
                &&& is_scaled(
                    (b.m)(value),
                    ((b.m)(codes), (b.m)(scales)),
                    (rows, columns),
                    b.ty(codes).shape,
                )
            },
            LoweringNote::Stored { rows, pool, slots, keys, values, value } => {
                let t = b.ty(pool);
                &&& b.has(pool) && b.has(slots) && b.has(keys) && b.has(values) && b.has(value)
                &&& is_pool(t) && b.ty(value) == t && b.ty(slots).shape == seq![rows]
                &&& b.ty(keys) == rows_for(t, rows) && b.ty(values) == rows_for(t, rows)
                &&& stores(
                    t,
                    rows,
                    StoreArrays {
                        pool: (b.m)(pool),
                        slots: (b.m)(slots),
                        keys: (b.m)(keys),
                        values: (b.m)(values),
                    },
                    (b.m)(value),
                )
            },
            LoweringNote::Taken { requests, store, from, value } => {
                let t = b.ty(store);
                &&& b.has(store) && b.has(from) && b.has(value)
                &&& is_states(t) && b.ty(from) == a_word_each(requests)
                &&& b.ty(value) == states_for(t, requests)
                &&& takes_states(t, requests, ((b.m)(store), (b.m)(from)), (b.m)(value))
            },
            LoweringNote::Put { requests, store, to, new, value } => {
                let t = b.ty(store);
                &&& b.has(store) && b.has(to) && b.has(new) && b.has(value)
                &&& is_states(t) && b.ty(to) == a_word_each(requests)
                &&& b.ty(new) == states_for(t, requests) && b.ty(value) == t
                &&& puts_states(
                    t,
                    requests,
                    StateArrays { store: (b.m)(store), to: (b.m)(to), new: (b.m)(new) },
                    (b.m)(value),
                )
            },
            LoweringNote::GivenOn { of, words, rows, operands, own, value } => {
                &&& b.has(own) && b.has(value) && is_rows(b.ty(value), rows)
                &&& b.ty(own) == b.ty(value) && float_format(b.ty(value).element)
                &&& forall|a: int|
                    0 <= a < operands@.len() ==> b.has((#[trigger] operands@[a]).val())
                &&& of is ExpertWeights && lowers_on_first::<ExpertWeights>(
                    attr_words(words@),
                    (b.chips, rows as int),
                    operands@.map_values(|x: OperatorInput| b.operand(x)),
                    (b.m)(own),
                )
                &&& numbers_given((b.m)(value), (b.m)(own), b.chips)
            },
            LoweringNote::Experts { words, rows, logits, bias, by_owner, value } => {
                let (experts, chosen) = (words@[0], words@[1]);
                let all = (b.chips, rows as int);
                &&& 1 <= chosen <= experts <= i32::MAX && 0 < b.chips
                &&& b.has(logits) && b.has(value) && is_logits(b.ty(logits), rows, experts)
                &&& b.ty(value) == (Ty { element: Element::I32, shape: seq![rows, chosen] })
                &&& chooses_for_all(
                    (b.m)(value),
                    b.chips,
                    rows as int,
                    experts as nat,
                    chosen as nat,
                )
                &&& by_owner ==> rows as int % b.chips == 0
                &&& match bias {
                    None => {
                        &&& words@ == seq![experts, chosen, 0, 1, 1]
                        &&& if by_owner {
                            made_by_the_owner(
                                accepted::<ExpertChoice>(attr_words(words@)),
                                all,
                                seq![OperandMeaning::Rows((b.m)(logits))],
                                (b.m)(value),
                            )
                        } else {
                            chooses_largest((b.m)(value), (b.m)(logits), all, chosen as nat)
                        }
                    },
                    Some(by) => {
                        &&& words@ == seq![experts, chosen]
                        &&& b.has(by) && is_bias(b.ty(by), experts)
                        &&& if by_owner {
                            made_by_the_owner(
                                accepted::<RoutedChoice>(attr_words(words@)),
                                all,
                                seq![
                                    OperandMeaning::Rows((b.m)(logits)),
                                    OperandMeaning::Flat((b.m)(by)),
                                ],
                                (b.m)(value),
                            )
                        } else {
                            chooses_by_score(
                                (b.m)(value),
                                (b.m)(logits),
                                (b.m)(by),
                                all,
                                chosen as nat,
                            )
                        }
                    },
                }
            },
            LoweringNote::Routed { sizes, operands, value } => {
                is_routed(b, sizes, operands, value)
            },
            LoweringNote::Gated { sizes, operands, shared, gate, value } => {
                is_gated_sum(b, sizes, operands, shared, gate, value)
            },
            LoweringNote::GateForAll { x, share, value } => is_gate_for_all(b, x, share, value),
            LoweringNote::Stepped { conv, delta, call, operands, kept, memories, read } => {
                let z = sizes_said(call, conv@, delta@);
                let out = StepResults {
                    kept: (b.m)(kept),
                    memories: (b.m)(memories),
                    read: (b.m)(read),
                };
                &&& words_count(conv@, delta@) && has_step_operands(b, operands)
                &&& b.has(kept) && b.has(memories) && b.has(read)
                &&& b.ty(kept) == step_result(z, 0) && b.ty(memories) == step_result(z, 1)
                &&& b.ty(read) == step_result(z, 2)
                &&& steps_by(call, z, step_arrays(b, operands), out)
            },
            LoweringNote::Fed { words, rows, leaf, picks, has, value } => {
                let v = FedValues { leaf: (b.m)(leaf), picks: (b.m)(picks), has: (b.m)(has) };
                &&& b.has(leaf) && b.has(picks) && b.has(has) && b.has(value)
                &&& words@.len() == 1 && are_fed_types(
                    b.ty(leaf),
                    b.ty(picks),
                    b.ty(has),
                    b.ty(value),
                    rows,
                )
                &&& lowers::<FeedToken>(
                    attr_words(words@),
                    rows as int,
                    feed_operands(b.chips, v),
                    (b.m)(value),
                )
                &&& in_vocabulary((b.m)(value), v, b.chips, words@[0] as int, rows as int)
            },
            LoweringNote::Attended { words, call, queries, pool, pages, lens, starts, value } => {
                &&& b.has(queries) && b.has(pool) && b.has(pages) && b.has(lens) && b.has(starts)
                    && b.has(value)
                &&& b.ty(queries) == rows_of(call) && b.ty(pool) == pool_for(call) && b.ty(value)
                    == rows_of(call)
                &&& calls_for(
                    call,
                    attr_words(words@),
                    AttentionArrays {
                        queries: (b.m)(queries),
                        pool: (b.m)(pool),
                        pages: (b.m)(pages),
                        lens: (b.m)(lens),
                        starts: (b.m)(starts),
                    },
                    (b.m)(value),
                )
            },
            LoweringNote::StoredAndAttended {
                words,
                call,
                queries,
                keys,
                values,
                pool,
                pages,
                lens,
                starts,
                slots,
                value,
                left,
            } => {
                &&& b.has(queries) && b.has(keys) && b.has(values) && b.has(pool) && b.has(pages)
                    && b.has(lens) && b.has(starts) && b.has(slots) && b.has(value) && b.has(left)
                &&& b.ty(queries) == rows_of(call) && b.ty(value) == rows_of(call)
                &&& b.ty(keys) == new_rows_of(call) && b.ty(values) == new_rows_of(call)
                &&& b.ty(pool) == pool_kept(call) && b.ty(left) == pool_kept(call)
                &&& stores_and_attends(
                    call,
                    attr_words(words@),
                    StoringArrays {
                        queries: (b.m)(queries),
                        keys: (b.m)(keys),
                        values: (b.m)(values),
                        pool: (b.m)(pool),
                        pages: (b.m)(pages),
                        lens: (b.m)(lens),
                        starts: (b.m)(starts),
                    },
                    ((b.m)(value), (b.m)(left)),
                )
            },
            LoweringNote::Chosen { words, rows, part, read, value, least, most } => {
                let (out, x, n) = ((b.m)(value), (b.m)(part), b.ty(part).shape[1]);
                let size = (b.chips as u64, rows, n);
                &&& b.has(part) && b.has(value) && 0 < b.chips <= u64::MAX
                &&& words@.len() == 1 && words@[0] == n * b.chips
                &&& float_format(b.ty(part).element) && b.ty(part).shape == seq![rows, n]
                &&& b.ty(value) == (Ty { element: Element::I64, shape: seq![rows, 1] })
                &&& between_on(out, b.chips, least as int, most as int)
                &&& one_for_all(out, b.chips)
                &&& match read {
                    Some((settings, position)) => {
                        &&& b.has(settings) && b.has(position)
                        &&& is_chosen(out, x, ((b.m)(settings), (b.m)(position)), size)
                        &&& is_well_drawn(out, x, ((b.m)(settings), (b.m)(position)), size)
                    },
                    None => is_chosen_unread(out, x, size),
                }
            },
            LoweringNote::AttendedWindowed(n) => n.holds(b),
            LoweringNote::Tiled(n) => n.holds(b),
            LoweringNote::StoredWindowed(n) => n.holds(b),
            LoweringNote::StoredRows(n) => n.holds(b),
            LoweringNote::EndedPlaces(n) => n.holds(b),
            LoweringNote::LastRows(n) => n.holds(b),
            LoweringNote::OfLines(n) => n.holds(b),
            LoweringNote::PartScores(n) => n.holds(b),
            LoweringNote::PartCount(n) => n.holds(b),
            LoweringNote::AttendWindow(n) => n.holds(b),
            LoweringNote::AttendEntries(n) => n.holds(b),
            LoweringNote::Coded(n) => n.holds(b),
            LoweringNote::Codes(n) => n.holds(b),
        }
    }
}

impl LoweringNote {
    /// The value is one on every chip, whatever the chips have beside it: what all of them made
    /// together, or what the first gave to all.
    pub(crate) open spec fn everywhere(self) -> bool {
        ||| self is Joined || self is Fed || self is Chosen || self is GivenOn
        ||| self is Routed || self is Gated || self is Experts || self is SharedOut
        ||| match self {
            LoweringNote::Made { alike, .. } | LoweringNote::LookedUpInWords { alike, .. } => alike,
            _ => false,
        }
    }

    /// Whether it is.
    pub(crate) fn is_everywhere(&self) -> (r: bool)
        ensures
            r == self.everywhere(),
    {
        match self {
            LoweringNote::Joined { .. } => true,
            LoweringNote::SharedOut { .. } => true,
            LoweringNote::Fed { .. } => true,
            LoweringNote::Made { alike, .. } => *alike,
            LoweringNote::RoundedSum { .. } => false,
            LoweringNote::OwnRun { .. } => false,
            LoweringNote::OwnRows { .. } => false,
            LoweringNote::Weighed { .. } => false,
            LoweringNote::LookedUpInPart { .. } => false,
            LoweringNote::LookedUpInWords { alike, .. } => *alike,
            LoweringNote::Stored { .. } => false,
            LoweringNote::Taken { .. } => false,
            LoweringNote::Put { .. } => false,
            LoweringNote::GivenOn { .. } => true,
            LoweringNote::Routed { .. } => true,
            LoweringNote::Gated { .. } => true,
            LoweringNote::Experts { .. } => true,
            LoweringNote::GateForAll { .. } => false,
            LoweringNote::Stepped { .. } => false,
            LoweringNote::Attended { .. } => false,
            LoweringNote::StoredAndAttended { .. } => false,
            LoweringNote::AttendedWindowed(_) => false,
            LoweringNote::Tiled(_) => false,
            LoweringNote::StoredWindowed(_) => false,
            LoweringNote::StoredRows(_) => false,
            LoweringNote::EndedPlaces(_) => false,
            LoweringNote::LastRows(_) => false,
            LoweringNote::OfLines(_) => false,
            LoweringNote::PartScores(_) => false,
            LoweringNote::PartCount(_) => false,
            LoweringNote::AttendWindow(_) => false,
            LoweringNote::AttendEntries(_) => false,
            LoweringNote::Coded(_) => false,
            LoweringNote::Codes(_) => false,
            LoweringNote::Chosen { .. } => true,
        }
    }

    /// **Rows are drawn by it**: a choice that reads the settings.
    pub(crate) open spec fn draws(self) -> bool {
        self matches LoweringNote::Chosen { read: Some(_), .. }
    }

    /// What the note takes for granted of the pinned kernels: nothing, where it names none. It is
    /// asked of the runs that read bytes as `rd` does, and of no others: what a kernel gives for a
    /// pool of integers is one thing, and which number an integer's bits are is the reading's.
    /// Asked of every reading at once no kernel could keep to it
    /// (`known_kernels::lemma_every_call_keeps` shows that one can of each alone).
    pub(crate) open spec fn asks(self, rd: ByteReading) -> bool {
        match self {
            LoweringNote::Made { .. }
            | LoweringNote::SharedOut { .. }
            | LoweringNote::RoundedSum { .. }
            | LoweringNote::LookedUpInPart { .. }
            | LoweringNote::LookedUpInWords { .. }
            | LoweringNote::Joined { .. }
            | LoweringNote::OwnRun { .. }
            | LoweringNote::OwnRows { .. }
            | LoweringNote::Weighed { .. }
            | LoweringNote::Stored { .. }
            | LoweringNote::StoredRows(_)
            | LoweringNote::EndedPlaces(_)
            | LoweringNote::LastRows(_)
            | LoweringNote::OfLines(_)
            | LoweringNote::PartScores(_)
            | LoweringNote::PartCount(_)
            | LoweringNote::AttendWindow(_)
            | LoweringNote::AttendEntries(_)
            | LoweringNote::Coded(_)
            | LoweringNote::Codes(_)
            | LoweringNote::Taken { .. }
            | LoweringNote::Put { .. }
            | LoweringNote::GivenOn { .. }
            | LoweringNote::Routed { .. }
            | LoweringNote::Gated { .. }
            | LoweringNote::Experts { .. }
            | LoweringNote::GateForAll { .. }
            | LoweringNote::Fed { .. }
            | LoweringNote::Chosen { .. } => true,
            LoweringNote::Attended { call, .. } => forall|w: RunStart|
                w.kernels == rd.kernels && w.decode == decoded_by(rd) ==> #[trigger] kernel_attends(
                    w,
                    call,
                ),
            LoweringNote::Stepped { call, .. } => forall|w: RunStart|
                w.kernels == rd.kernels && w.decode == decoded_by(rd)
                    ==> #[trigger] kernel_does_the_step(w, call),
            // Both readings ask the first: what a step leaves in the pool is said without numbers.
            LoweringNote::StoredAndAttended { call, .. } => {
                &&& forall|w: RunStart|
                    w.kernels == rd.kernels && w.decode == decoded_by(rd)
                        ==> #[trigger] kernel_stores(w, call)
                &&& forall|w: RunStart|
                    w.kernels == rd.kernels && w.decode == decoded_by(rd)
                        ==> #[trigger] kernel_attends_behind(w, call)
            },
            LoweringNote::AttendedWindowed(n) => n.asks(rd),
            LoweringNote::Tiled(n) => n.asks(rd),
            LoweringNote::StoredWindowed(n) => n.asks(rd),
        }
    }
}

/// Each note is true.
#[verifier::opaque]
pub(crate) open spec fn all_hold(notes: Seq<LoweringNote>, b: ModuleValues) -> bool {
    forall|n: int| 0 <= n < notes.len() ==> (#[trigger] notes[n]).holds(b)
}

impl LoweringNote {
    /// The value that it is of.
    pub(crate) fn value(&self) -> Val {
        match self {
            LoweringNote::Made { value, .. } => *value,
            LoweringNote::SharedOut { value, .. } => *value,
            LoweringNote::RoundedSum { value, .. } => *value,
            LoweringNote::LookedUpInPart { value, .. } => *value,
            LoweringNote::LookedUpInWords { value, .. } => *value,
            LoweringNote::Joined { value, .. } => *value,
            LoweringNote::OwnRun { value, .. } => *value,
            LoweringNote::OwnRows { own, .. } => *own,
            LoweringNote::Weighed { value, .. } => *value,
            LoweringNote::Stored { value, .. } => *value,
            LoweringNote::Taken { value, .. } => *value,
            LoweringNote::Put { value, .. } => *value,
            LoweringNote::GivenOn { value, .. } => *value,
            LoweringNote::Routed { value, .. } => *value,
            LoweringNote::Gated { value, .. } => *value,
            LoweringNote::Experts { value, .. } => *value,
            LoweringNote::GateForAll { value, .. } => *value,
            LoweringNote::Stepped { read, .. } => *read,
            LoweringNote::Fed { value, .. } => *value,
            LoweringNote::Attended { value, .. } => *value,
            LoweringNote::StoredAndAttended { value, .. } => *value,
            LoweringNote::AttendedWindowed(n) => n.value,
            LoweringNote::Tiled(n) => n.value,
            LoweringNote::StoredWindowed(n) => n.value,
            LoweringNote::StoredRows(n) => n.value,
            LoweringNote::EndedPlaces(n) => n.value,
            LoweringNote::LastRows(n) => n.seen,
            LoweringNote::OfLines(n) => n.value,
            LoweringNote::PartScores(n) => n.score,
            LoweringNote::PartCount(n) => n.value,
            LoweringNote::AttendWindow(n) => n.value,
            LoweringNote::AttendEntries(n) => n.near.value,
            LoweringNote::Coded(n) => n.code_bytes,
            LoweringNote::Codes(n) => n.code_bytes,
            LoweringNote::Chosen { value, .. } => *value,
        }
    }
}

} // verus!
