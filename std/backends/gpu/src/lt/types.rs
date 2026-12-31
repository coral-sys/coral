//! **The BLASLt facts a library-call manifest declares**, as plain types: the product a kernel id
//! computes ([`LtProblem`]: operation, four matrix layouts, strided batch), its row bucket
//! ([`LtRows`]) and its pinned configuration ([`LtConfig`]: algorithm and workspace bound).
//! [`super::lines`] reads them from the manifest's `family lt-*` and `rows` lines, so the backend
//! and the generator of the launch digests take them from one reader.
use vstd::prelude::*;

pub use enums::LtAxis;

/// The enums with fields, apart so the lint exception below covers only Verus's generated
/// accessors.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod enums {
    use super::*;

    verus! {

/// **Which dimension of a matrix is the call's row count `m`**: none (a weight), its rows or its
/// columns.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LtAxis {
    /// Neither: the matrix's shape is fixed.
    Fixed,
    /// Its rows are `m`.
    Rows,
    /// Its columns are `m`.
    Cols,
}

} // verus!
}

verus! {

/// Bytes of a serialized algorithm: a `cublasLtMatmulAlgo_t` (`uint64_t data[8]` in `cublasLt.h`)
/// fills them; a `hipblasLtMatmulAlgo_t` (`uint8_t data[16]` and `size_t max_workspace_bytes`, 24
/// bytes in `hipblaslt.h`) fills the first 24 and the rest are zero.
pub const LT_ALGO_BYTES: usize = 64;

/// **A serialized BLASLt algorithm**: the 8 words of a `cublasLtMatmulAlgo_t`, or the 3 words of a
/// `hipblasLtMatmulAlgo_t` followed by 5 zero words, as recorded for one library version. cuBLASLt
/// documents the struct as serializable and restorable for the same version; for hipBLASLt the same
/// is a trusted premise (assumption `hip-vendor`). At startup the library itself is asked whether
/// it supports each one (`matmulIsAlgoSupported`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LtAlgo {
    /// `cublasLtMatmulAlgo_t::data`.
    pub data: [u64; 8],
}

/// **A row bucket**: the row counts `m` with `lo < m <= hi`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LtRows {
    /// Exclusive lower bound.
    pub lo: u64,
    /// Inclusive upper bound.
    pub hi: u64,
}

/// **The operation**: compute type, scale type and the two transposes (cuBLASLt's enum values).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LtOp {
    /// `cublasComputeType_t`.
    pub compute: i32,
    /// `cudaDataType_t` of `alpha` and `beta`.
    pub scale: i32,
    /// `CUBLASLT_MATMUL_DESC_TRANSA` (`cublasOperation_t`).
    pub trans_a: i32,
    /// `CUBLASLT_MATMUL_DESC_TRANSB`.
    pub trans_b: i32,
    /// `beta`: 0 (`D = op(A) op(B)`, D written) or 1 (`D = op(A) op(B) + D`, accumulate: D read,
    /// then written). The manifest reader refuses any other value.
    pub beta: u8,
}

/// **One matrix's layout** at a row count `m`: element type, rows and columns (the dimension
/// `m_axis` names is replaced by `m`), and leading dimension, in elements.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LtMatrix {
    /// `cudaDataType_t`.
    pub dtype: i32,
    /// Rows (ignored when `m_axis` is `Rows`).
    pub rows: u64,
    /// Columns (ignored when `m_axis` is `Cols`).
    pub cols: u64,
    /// Leading dimension, in elements.
    pub ld: u64,
    /// Which dimension is `m`.
    pub m_axis: LtAxis,
}

impl LtMatrix {
    /// Whether two layouts are the same, field by field (a derived `PartialEq` gives the verifier
    /// no spec fact).
    pub fn same(&self, o: &LtMatrix) -> (r: bool)
        ensures
            r == (*self == *o),
    {
        #[allow(clippy::match_like_matches_macro, reason = "Verus reads a plain match; `matches!` is its own spec syntax")]
        let axis = match (self.m_axis, o.m_axis) {
            (LtAxis::Fixed, LtAxis::Fixed)
            | (LtAxis::Rows, LtAxis::Rows)
            | (LtAxis::Cols, LtAxis::Cols) => true,
            _ => false,
        };
        axis && self.dtype == o.dtype && self.rows == o.rows && self.cols == o.cols && self.ld
            == o.ld
    }
}

/// **The strided batch**: `count` products, matrix `i` of each operand starting `i * stride`
/// elements after the first (`CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT` and
/// `CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET`). A plain product is a batch of one, whose strides
/// are unused.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LtBatch {
    /// Products in the batch (at least 1).
    pub count: u32,
    /// Stride of A, in elements.
    pub stride_a: u64,
    /// Stride of B.
    pub stride_b: u64,
    /// Stride of C.
    pub stride_c: u64,
    /// Stride of D.
    pub stride_d: u64,
}

/// **The product one BLASLt kernel id computes**, as its manifest declares it: the operation, the
/// four matrices' shapes and the strided batch. The id's launch digest covers it
/// ([`crate::key::blaslt_key`]), and the backend admits the pick with it as the library's template
/// ([`crate::table::pick_parts`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LtProblem {
    /// The operation.
    pub op: LtOp,
    /// A.
    pub a: LtMatrix,
    /// B.
    pub b: LtMatrix,
    /// C.
    pub c: LtMatrix,
    /// D.
    pub d: LtMatrix,
    /// The strided batch.
    pub batch: LtBatch,
}

/// **A BLASLt kernel id's loaded configuration**: its pinned algorithm and the most workspace that
/// algorithm may need, in bytes (the check at startup refuses the algorithm if the library asks for
/// more).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LtConfig {
    /// The pinned algorithm.
    pub algo: LtAlgo,
    /// The most workspace the algorithm may need, in bytes.
    pub workspace_max: u64,
}

} // verus!
