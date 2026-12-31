//! **The operators that the servers of dense models share, as one list** ([`DenseOperators`]). A
//! server does not run every operator of the list: a kernel that computes one needs its
//! declaration. An operator of this crate that only one model uses is in that model's own list and
//! not here, since every server with this list accepts all of it in a plan. `coral/yarn-frequency`
//! is in no list: a pinned file is tested against it, and no graph names it.
use crate::activation::GatedSilu;
use crate::affine::AffineMap;
use crate::angles::{RopeCos, RopeSin, TurnCos, TurnSin};
use crate::attention::Attend;
use crate::attention_rows::AttendRows;
use crate::attention_scaled::AttendScaled;
use crate::copy::{Concat, Lookup, RepeatSlice, Slice};
use crate::experts::choice::ExpertChoice;
use crate::experts::product::ExpertProduct;
use crate::experts::sum::ExpertSum;
use crate::experts::weights::ExpertWeights;
use crate::feed_token::FeedToken;
use crate::first_largest::FirstLargest;
use crate::gate::GatedSigmoid;
use crate::gated::GatedGeluTanh;
use crate::gelu::GeluTanh;
use crate::layer_norm::LayerNorm;
use crate::leaf::{ClientWord, Weight};
use crate::linear::{Add, Matmul};
use crate::lookup_or_auxiliary::LookupOrAuxiliary;
use crate::lookup_rows::LookupRows;
use crate::mean_rows::MeanRows;
use crate::mla::AttendLatent;
use crate::norm::RmsNorm;
use crate::norm_plus_one::RmsNormPlusOne;
use crate::recurrent::conv::{ConvShift, ConvStep};
use crate::recurrent::delta::{GatedDelta, GatedDeltaRead};
use crate::rotate::{Rotate, RotatePairs};
use crate::sample::Sample;
use crate::scale::Scale;
use crate::sections::{SectionConcat, SectionSlice};
use crate::swap_axes::SwapAxes;
use coral_graph_ir::operators;

operators! {
    /// The operators. A new one is one more line, at any position: a law or a decode rule finds its
    /// operators by type.
    pub type DenseOperators = [
        Matmul,
        Add,
        Slice,
        Concat,
        Rotate,
        GatedSilu,
        Attend,
        Lookup,
        RmsNorm,
        Sample,
        ClientWord,
        Weight,
        RepeatSlice,
        RopeCos,
        RopeSin,
        RmsNormPlusOne,
        GatedGeluTanh,
        AttendScaled,
        Scale,
        AttendLatent,
        RotatePairs,
        TurnCos,
        TurnSin,
        ExpertChoice,
        ExpertWeights,
        ExpertProduct,
        ExpertSum,
        ConvStep,
        ConvShift,
        GatedDelta,
        GatedDeltaRead,
        GatedSigmoid,
        FeedToken,
        SectionSlice,
        SectionConcat,
        AffineMap,
        SwapAxes,
        LayerNorm,
        GeluTanh,
        MeanRows,
        LookupOrAuxiliary,
        FirstLargest,
        AttendRows,
        LookupRows,
    ];
    /// The position of each operator in [`DenseOperators`], for a law or a decode rule that needs
    /// it.
    pub struct DensePositions;
}
