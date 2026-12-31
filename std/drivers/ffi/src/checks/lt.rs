//! **One matrix product of a vendor's BLASLt library**: what is admitted at the start, over which
//! row counts, and what a call of it hands over. The same for cuBLASLt and hipBLASLt.
//!
//! The library itself is asked by one trusted leaf a vendor, which [`LtTemplate::admit`] calls with
//! the whole product, its beta included. So what it answered is said of the product that runs. That
//! an operand lies in live memory is the driver's question; how many bytes it spans is answered
//! here ([`batch_span_bytes`]).
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_increases, lemma_mul_is_commutative, lemma_mul_nonnegative};
use vstd::prelude::*;

verus! {

/// The code of 32-bit float, which `cudaDataType_t` and `hipDataType` share: the one type that a
/// product's scalars have.
pub const R_32F: i32 = 0;

/// The code of bf16, which `cudaDataType_t` and `hipDataType` share.
pub const R_16BF: i32 = 14;

/// `cublasComputeType_t`: a product is computed in 32-bit float.
const CUBLAS_COMPUTE_32F: i32 = 68;

/// `cublasOperation_t`: a matrix as it lies.
pub const CUBLAS_OP_N: i32 = 0;

/// `cublasOperation_t`: a matrix transposed.
pub const CUBLAS_OP_T: i32 = 1;

/// `hipblasComputeType_t`: a product is computed in 32-bit float.
const HIPBLAS_COMPUTE_32F: i32 = 2;

/// `hipblasOperation_t`: a matrix as it lies.
const HIPBLAS_OP_N: i32 = 111;

/// `hipblasOperation_t`: a matrix transposed.
const HIPBLAS_OP_T: i32 = 112;

/// Whether a product in 32-bit float takes its first matrix transposed and its second as it lies
/// (`true`), or both as they lie (`false`); `None` for another computation or other transposes. The
/// two vendors have no code of a computation in common, so `compute` says whose codes `a` and `b`
/// are.
pub closed spec fn spec_first_transposed(compute: i32, a: i32, b: i32) -> Option<bool> {
    if (compute == CUBLAS_COMPUTE_32F && a == CUBLAS_OP_T && b == CUBLAS_OP_N) || (compute
        == HIPBLAS_COMPUTE_32F && a == HIPBLAS_OP_T && b == HIPBLAS_OP_N) {
        Some(true)
    } else if (compute == CUBLAS_COMPUTE_32F && a == CUBLAS_OP_N && b == CUBLAS_OP_N) || (compute
        == HIPBLAS_COMPUTE_32F && a == HIPBLAS_OP_N && b == HIPBLAS_OP_N) {
        Some(false)
    } else {
        None
    }
}

/// `spec_first_transposed`, computed.
pub fn first_transposed(compute: i32, a: i32, b: i32) -> (r: Option<bool>)
    ensures
        r == spec_first_transposed(compute, a, b),
{
    if (compute == CUBLAS_COMPUTE_32F && a == CUBLAS_OP_T && b == CUBLAS_OP_N) || (compute
        == HIPBLAS_COMPUTE_32F && a == HIPBLAS_OP_T && b == HIPBLAS_OP_N) {
        Some(true)
    } else if (compute == CUBLAS_COMPUTE_32F && a == CUBLAS_OP_N && b == CUBLAS_OP_N) || (compute
        == HIPBLAS_COMPUTE_32F && a == HIPBLAS_OP_N && b == HIPBLAS_OP_N) {
        Some(false)
    } else {
        None
    }
}

/// The bytes of an element of type code `dtype` (`cudaDataType_t` and `hipDataType` share them), 0
/// for a code that no product here has.
pub closed spec fn spec_dtype_bytes(dtype: i32) -> int {
    if dtype == 0 || dtype == 10 {
        4
    } else if dtype == 2 || dtype == 14 {
        2
    } else if dtype == 3 || dtype == 8 || dtype == 28 || dtype == 29 {
        1
    } else if dtype == 1 {
        8
    } else {
        0
    }
}

/// **Element size in bytes** of a type code that both vendors' BLAS libraries take; `None` for any
/// other code.
pub fn dtype_bytes(dtype: i32) -> (r: Option<u64>)
    ensures
        r == (if spec_dtype_bytes(dtype) > 0 {
            Some(spec_dtype_bytes(dtype) as u64)
        } else {
            None
        }),
{
    match dtype {
        0 | 10 => Some(4),
        2 | 14 => Some(2),
        3 | 8 | 28 | 29 => Some(1),
        1 => Some(8),
        _ => None,
    }
}

/// Why a product, a call of it or a pick is refused, before the library.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LtRefusal {
    /// All 64 bytes of the algorithm are zero.
    NullAlgorithm,
    /// The bucket has no row count, or the call's is outside it.
    Rows,
    /// Beta is neither 0 nor 1.
    Beta,
    /// The scale type is not 32-bit float.
    Scale,
    /// No product, a batch of one with a stride, or a count or a stride that the vendor's signed
    /// attribute cannot carry.
    Batch,
    /// The library wants more workspace than was recorded, or the call has less than the library
    /// wants, or an address without a length.
    Workspace,
    /// A layout of an unknown type, without rows or columns, or with a leading dimension below its
    /// rows; or its bytes pass 64 bits.
    Matrix,
    /// An operand has no address, or its bytes pass the top of the address space.
    Operand,
    /// The call names another pick than the one that it runs, or that one was pinned with another
    /// algorithm.
    Pick,
}

/// A refusal of an admission: this crate's own, or the library's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LtRefused<R> {
    /// Refused before the library, or for what it answered.
    Own(LtRefusal),
    /// The library's.
    Library(R),
}

/// **One matrix layout** at the call's row count: element type, rows, columns and leading dimension
/// in elements (column major).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LibMatrix {
    /// Element type.
    pub dtype: i32,
    /// Rows.
    pub rows: u64,
    /// Columns.
    pub cols: u64,
    /// Leading dimension, in elements.
    pub ld: u64,
}

/// The elements from the first of `count` matrices of layout `m` to behind the last, when matrix
/// `i` starts `i * stride` elements after the first.
pub closed spec fn span_elements(m: LibMatrix, count: u64, stride: u64) -> int {
    (count - 1) * stride + (m.cols - 1) * m.ld + m.rows
}

/// The same in bytes.
pub closed spec fn spec_span_bytes(m: LibMatrix, count: u64, stride: u64) -> int {
    span_elements(m, count, stride) * spec_dtype_bytes(m.dtype)
}

/// Whether `m` is a layout: a known type, at least one row and column, and columns that do not
/// overlap.
pub closed spec fn laid_out(m: LibMatrix) -> bool {
    spec_dtype_bytes(m.dtype) > 0 && m.rows > 0 && m.cols > 0 && m.ld >= m.rows
}

proof fn lemma_span_parts(m: LibMatrix, count: u64, stride: u64)
    requires
        laid_out(m),
        count > 0,
    ensures
        (count - 1) * stride >= 0,
        (m.cols - 1) * m.ld >= 0,
        span_elements(m, count, stride) >= (count - 1) * stride,
        span_elements(m, count, stride) >= (m.cols - 1) * m.ld,
        spec_span_bytes(m, count, stride) >= span_elements(m, count, stride),
{
    let (n, b) = (span_elements(m, count, stride), spec_dtype_bytes(m.dtype));
    lemma_mul_nonnegative(count - 1, stride as int);
    lemma_mul_nonnegative(m.cols - 1, m.ld as int);
    lemma_mul_increases(b, n);
    lemma_mul_is_commutative(b, n);
}

/// **The bytes that `count` matrices of layout `m` span**, when matrix `i` starts `i * stride`
/// elements after the first. `None` for what is no layout, for no matrix, and for more than 64 bits
/// hold.
pub fn batch_span_bytes(m: &LibMatrix, count: u64, stride: u64) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> laid_out(*m) && count > 0 && n == spec_span_bytes(*m, count, stride),
        r is None ==> !laid_out(*m) || count == 0 || spec_span_bytes(*m, count, stride) > u64::MAX,
{
    let bytes = dtype_bytes(m.dtype)?;
    if m.rows == 0 || m.cols == 0 || m.ld < m.rows || count == 0 {
        return None;
    }
    proof {
        lemma_span_parts(*m, count, stride);
    }
    let last = (count - 1).checked_mul(stride)?;
    let columns = (m.cols - 1).checked_mul(m.ld)?;
    last.checked_add(columns)?.checked_add(m.rows)?.checked_mul(bytes)
}

/// The bytes that one matrix of layout `m` spans, as [`batch_span_bytes`].
pub fn span_bytes(m: &LibMatrix) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> laid_out(*m) && n == spec_span_bytes(*m, 1, 0),
        r is None ==> !laid_out(*m) || spec_span_bytes(*m, 1, 0) > u64::MAX,
{
    batch_span_bytes(m, 1, 0)
}

/// **A strided batch**: `count` products, matrix `i` of operand `j` starting `i * strides[j]`
/// elements after its first. A plain product is [`LibBatch::ONE`]: one, and no stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LibBatch {
    /// Products in the batch (at least 1).
    pub count: u64,
    /// The strides of A, B, C and D, in elements (all 0 for a batch of one).
    pub strides: [u64; 4],
}

impl LibBatch {
    /// A plain product: one, no stride.
    pub const ONE: LibBatch = LibBatch { count: 1, strides: [0, 0, 0, 0] };

    /// Whether a library's attributes can carry the batch: a count that a 32-bit `int` holds,
    /// strides that a signed 64-bit number holds, and no stride for a batch of one.
    pub closed spec fn carried(&self) -> bool {
        &&& 0 < self.count <= i32::MAX
        &&& forall|i: int| 0 <= i < 4 ==> #[trigger] self.strides@[i] <= i64::MAX
        &&& self.count == 1 ==> forall|i: int| 0 <= i < 4 ==> #[trigger] self.strides@[i] == 0
    }

    /// **Refuses a batch that no library carries.**
    pub fn check(&self) -> (r: Result<(), LtRefusal>)
        ensures
            r is Ok <==> self.carried(),
    {
        let s = &self.strides;
        let most = i64::MAX as u64;
        let whole = s[0] <= most && s[1] <= most && s[2] <= most && s[3] <= most;
        let none = s[0] == 0 && s[1] == 0 && s[2] == 0 && s[3] == 0;
        if self.count == 0 || self.count > i32::MAX as u64 || !whole || self.count == 1 && !none {
            assert(!self.carried());
            return Err(LtRefusal::Batch);
        }
        assert forall|i: int| 0 <= i < 4 implies #[trigger] self.strides@[i] <= i64::MAX && (
        self.count == 1 ==> self.strides@[i] == 0) by {
            assert(i == 0 || i == 1 || i == 2 || i == 3);
        }
        Ok(())
    }
}

/// **A null algorithm**: all 64 bytes zero. No recording pins one, and a library may accept it
/// (hipBLASLt's first word is a solution index, and index 0 a real solution).
pub closed spec fn spec_null_algo(algo: Seq<u64>) -> bool {
    forall|i: int| 0 <= i < 8 ==> #[trigger] algo[i] == 0
}

/// Whether `algo` is null.
pub fn null_algo(algo: &[u64; 8]) -> (r: bool)
    ensures
        r == spec_null_algo(algo@),
{
    let mut i: usize = 0;
    while i < 8
        invariant
            i <= 8,
            forall|k: int| 0 <= k < i ==> #[trigger] algo@[k] == 0,
        decreases 8 - i,
    {
        if algo[i] != 0 {
            assert(algo@[i as int] != 0);
            return false;
        }
        i += 1;
    }
    true
}

/// Whether `algo` has the length of a `hipblasLtMatmulAlgo_t`: the words after the third are zero.
/// One of cuBLASLt's has more.
pub fn three_words(algo: &[u64; 8]) -> (r: bool)
    ensures
        r <==> forall|k: int| 3 <= k < 8 ==> #[trigger] algo@[k] == 0,
{
    let mut i: usize = 3;
    while i < 8
        invariant
            3 <= i <= 8,
            forall|k: int| 3 <= k < i ==> #[trigger] algo@[k] == 0,
        decreases 8 - i,
    {
        if algo[i] != 0 {
            assert(algo@[i as int] != 0);
            return false;
        }
        i += 1;
    }
    true
}

/// **Whether cuBLASLt may write its result as layout `d`**: not when its elements have 16 bits
/// (`f16`, `bf16`) and its leading dimension is odd, so that its columns do not all start at a
/// multiple of 4 bytes. On an H100, cuBLASLt 13.1 faults on exactly that D
/// (`cudaErrorMisalignedAddress`, sticky), with the null algorithm and with its heuristic's pick.
/// Odd leading dimensions of A, B and C with an even one for D run, and so does `f32` at any.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub fn d_is_aligned(d: &LibMatrix) -> (r: bool)
    ensures
        r <==> (spec_dtype_bytes(d.dtype) == 2 ==> d.ld % 2 == 0),
{
    dtype_bytes(d.dtype) != Some(2) || d.ld % 2 == 0
}

/// Whether the two algorithms are the same 64 bytes.
pub fn same_algo(a: &[u64; 8], b: &[u64; 8]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    let mut i: usize = 0;
    while i < 8
        invariant
            i <= 8,
            forall|k: int| 0 <= k < i ==> #[trigger] a@[k] == b@[k],
        decreases 8 - i,
    {
        if a[i] != b[i] {
            assert(a@[i as int] != b@[i as int]);
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// **Which dimension of a pick's matrix is the call's row count**: none, its rows, or its columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]  // refusal_cover: other
pub enum LtRowAxis {
    /// Fixed at both dimensions.
    Fixed,
    /// Its rows are the row count.
    Rows,
    /// Its columns are the row count.
    Cols,
}

/// **One matrix of a pick's product**: element type, the dimensions it has (the [`LtRowAxis`] one
/// replaced by the call's row count), and its leading dimension in elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LtTemplateMat {
    /// Element type.
    pub dtype: i32,
    /// Rows (when not the row axis).
    pub rows: u64,
    /// Columns (when not the row axis).
    pub cols: u64,
    /// Leading dimension, in elements.
    pub ld: u64,
    /// Which dimension is the row count.
    pub m_axis: LtRowAxis,
}

impl LtTemplateMat {
    /// Its layout at row count `m`.
    pub closed spec fn spec_at(&self, m: u64) -> LibMatrix {
        LibMatrix {
            dtype: self.dtype,
            rows: if self.m_axis is Rows {
                m
            } else {
                self.rows
            },
            cols: if self.m_axis is Cols {
                m
            } else {
                self.cols
            },
            ld: self.ld,
        }
    }

    /// Its layout at row count `m`.
    fn at(&self, m: u64) -> (r: LibMatrix)
        ensures
            r == self.spec_at(m),
    {
        let (rows, cols) = match self.m_axis {
            LtRowAxis::Fixed => (self.rows, self.cols),
            LtRowAxis::Rows => (m, self.cols),
            LtRowAxis::Cols => (self.rows, m),
        };
        LibMatrix { dtype: self.dtype, rows, cols, ld: self.ld }
    }
}

/// **A pick's product at every row count of its bucket**: compute type, scale type, transposes,
/// beta (0 or 1), the four matrices and the batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LtTemplate {
    /// `cublasComputeType_t` / `hipblasComputeType_t`.
    pub compute: i32,
    /// The scale type (32-bit float only).
    pub scale: i32,
    /// Transpose of A and of B (the vendor's operation codes).
    pub trans: [i32; 2],
    /// Beta: 0 (D written) or 1 (D accumulated).
    pub beta: u8,
    /// A, B, C, D.
    pub mats: [LtTemplateMat; 4],
    /// The strided batch ([`LibBatch::ONE`] for a plain product): the same at every row count.
    pub batch: LibBatch,
}

/// Whether `library`, asked whether it runs `product` with algorithm `algo` at `m` rows, may answer
/// yes with at most `most` bytes of workspace. The question names the whole product, its beta
/// included.
#[verifier::prophetic]
pub closed spec fn runs_within<E, F: Fn(LtTemplate, u64, [u64; 8]) -> Result<u64, E>>(
    library: F,
    product: LtTemplate,
    algo: [u64; 8],
    m: u64,
    most: u64,
) -> bool {
    exists|need: u64|
        need <= most && #[trigger] library.ensures((product, m, algo), Ok::<u64, E>(need))
}

/// Whether `library` said so at every row count of `(lo, hi]`.
#[verifier::prophetic]
pub closed spec fn asked_everywhere<E, F: Fn(LtTemplate, u64, [u64; 8]) -> Result<u64, E>>(
    library: F,
    product: LtTemplate,
    algo: [u64; 8],
    lo: u64,
    hi: u64,
    most: u64,
) -> bool {
    forall|m: u64| lo < m <= hi ==> #[trigger] runs_within::<E, F>(library, product, algo, m, most)
}

/// A yes within `before` bytes is one within `now`.
proof fn lemma_more_workspace<E, F: Fn(LtTemplate, u64, [u64; 8]) -> Result<u64, E>>(
    library: F,
    product: LtTemplate,
    algo: [u64; 8],
    m: u64,
    before: u64,
    now: u64,
)
    requires
        runs_within::<E, F>(library, product, algo, m, before),
        before <= now,
    ensures
        runs_within::<E, F>(library, product, algo, m, now),
{
    let n = choose|n: u64|
        n <= before && #[trigger] library.ensures((product, m, algo), Ok::<u64, E>(n));
    assert(n <= now && library.ensures((product, m, algo), Ok::<u64, E>(n)));
}

/// **`(alpha, beta)` of a product with this beta**: the one place that makes them, for a call and
/// for the question before it.
fn scalars_of(beta: u8) -> (r: (f32, f32))
    ensures
        r == (
            1.0f32,
            if beta == 0 {
                0.0f32
            } else {
                1.0f32
            },
        ),
{
    if beta == 0 {
        (1.0, 0.0)
    } else {
        (1.0, 1.0)
    }
}

impl LtTemplate {
    /// The host scalars `(alpha, beta)` of every call of this product: a library's check that takes
    /// them is asked with these.
    pub fn scalars(&self) -> (r: (f32, f32))
        ensures
            r == (
                1.0f32,
                if self.beta == 0 {
                    0.0f32
                } else {
                    1.0f32
                },
            ),
    {
        scalars_of(self.beta)
    }

    /// The four layouts at row count `m`.
    pub closed spec fn spec_mats_at(&self, m: u64) -> Seq<LibMatrix> {
        Seq::new(4, |i: int| self.mats@[i].spec_at(m))
    }

    /// The four layouts at row count `m`.
    pub fn mats_at(&self, m: u64) -> (r: [LibMatrix; 4])
        ensures
            r@ == self.spec_mats_at(m),
    {
        let r = [self.mats[0].at(m), self.mats[1].at(m), self.mats[2].at(m), self.mats[3].at(m)];
        assert(r@ =~= self.spec_mats_at(m));
        r
    }

    /// **Admits this product with algorithm `algo` over row bucket `(lo, hi]`**: `library` is asked
    /// at every row count of it, for this very product. Refused, admitting nothing: a null
    /// algorithm, an empty bucket, a beta other than 0 or 1, a scale type other than 32-bit float,
    /// a batch that no library carries, the library's refusal, and an answer above `most`, the
    /// recording's bound. The admission has the largest answer.
    ///
    /// `library` is the vendor's leaf: it makes the product's descriptor and layouts
    /// ([`LtTemplate::mats_at`]) and calls the library's own check. It has to take every question,
    /// as a closure of plain Rust does.
    pub fn admit<E, F: Fn(LtTemplate, u64, [u64; 8]) -> Result<u64, E>>(
        &self,
        bucket: (u64, u64),
        algo: &[u64; 8],
        most: u64,
        library: F,
    ) -> (r: Result<LtAdmitted, LtRefused<E>>)
        requires
            forall|q: (LtTemplate, u64, [u64; 8])| #[trigger] library.requires(q),
        ensures
            r matches Ok(a) ==> {
                &&& a.product() == *self && (a.lo(), a.hi()) == bucket && a.algorithm() == algo@
                &&& a.need() <= most
                &&& asked_everywhere::<E, F>(library, *self, *algo, a.lo(), a.hi(), a.need())
            },
    {
        let (lo, hi) = bucket;
        if null_algo(algo) {
            return Err(LtRefused::Own(LtRefusal::NullAlgorithm));
        }
        if hi <= lo {
            return Err(LtRefused::Own(LtRefusal::Rows));
        }
        if self.beta > 1 {
            return Err(LtRefused::Own(LtRefusal::Beta));
        }
        if self.scale != R_32F {
            return Err(LtRefused::Own(LtRefusal::Scale));
        }
        if let Err(why) = self.batch.check() {
            return Err(LtRefused::Own(why));
        }
        let mut workspace: u64 = 0;
        let mut at = lo;
        while at < hi
            invariant
                lo <= at <= hi,
                workspace <= most,
                forall|q: (LtTemplate, u64, [u64; 8])| #[trigger] library.requires(q),
                asked_everywhere::<E, F>(library, *self, *algo, lo, at, workspace),
            decreases hi - at,
        {
            let m = at + 1;
            let need = match library(*self, m, *algo) {
                Ok(need) => need,
                Err(why) => return Err(LtRefused::Library(why)),
            };
            if need > most {
                return Err(LtRefused::Own(LtRefusal::Workspace));
            }
            let ghost before = workspace;
            if need > workspace {
                workspace = need;
            }
            proof {
                assert(need <= workspace && library.ensures((*self, m, *algo), Ok::<u64, E>(need)));
                assert forall|k: u64| lo < k <= m implies #[trigger] runs_within::<E, F>(
                    library,
                    *self,
                    *algo,
                    k,
                    workspace,
                ) by {
                    if k < m {
                        lemma_more_workspace::<E, F>(library, *self, *algo, k, before, workspace);
                    }
                }
            }
            at = m;
        }
        Ok(LtAdmitted { template: *self, lo, hi, algo: *algo, workspace })
    }
}

/// **A product that the library accepted at every row count of its bucket**
/// ([`LtTemplate::admit`]). Private fields: only `admit` makes one, and [`LtAdmitted::call`] is the
/// one call that it allows at a row count. It is moved and never copied.
#[derive(Debug, PartialEq, Eq)]
pub struct LtAdmitted {
    template: LtTemplate,
    lo: u64,
    hi: u64,
    algo: [u64; 8],
    workspace: u64,
}

impl LtAdmitted {
    /// What every admission has: an algorithm, a bucket, a beta of 0 or 1, and a batch that the
    /// library carries.
    #[verifier::type_invariant]
    spec fn sound(&self) -> bool {
        &&& !spec_null_algo(self.algo@) && self.lo < self.hi
        &&& self.template.beta <= 1 && self.template.scale == R_32F && self.template.batch.carried()
    }

    /// The product.
    pub closed spec fn product(&self) -> LtTemplate {
        self.template
    }

    /// Under its first row count.
    pub closed spec fn lo(&self) -> u64 {
        self.lo
    }

    /// Its last row count.
    pub closed spec fn hi(&self) -> u64 {
        self.hi
    }

    /// The algorithm.
    pub closed spec fn algorithm(&self) -> Seq<u64> {
        self.algo@
    }

    /// The most workspace that the library wanted over the bucket.
    pub closed spec fn need(&self) -> u64 {
        self.workspace
    }

    /// The product admitted.
    pub fn template(&self) -> (r: &LtTemplate)
        ensures
            *r == self.product(),
    {
        &self.template
    }

    /// The row bucket `(lo, hi]` admitted.
    pub fn rows(&self) -> (r: (u64, u64))
        ensures
            r == (self.lo(), self.hi()),
    {
        (self.lo, self.hi)
    }

    /// The algorithm admitted.
    pub fn algo(&self) -> (r: &[u64; 8])
        ensures
            r@ == self.algorithm(),
            !spec_null_algo(r@),
    {
        proof {
            use_type_invariant(self);
        }
        &self.algo
    }

    /// The workspace that a call has to be handed at least.
    pub fn workspace(&self) -> (r: u64)
        ensures
            r == self.need(),
    {
        self.workspace
    }

    /// **The admitted product's call at `run.m` rows** on `run`'s operands and workspace: the
    /// product, its layouts at `run.m`, its beta and the algorithm are the admission's; the row
    /// count, the addresses and the workspace are the run's. Refused: a row count outside the
    /// bucket, and less workspace than the library wanted.
    pub fn call(&self, run: &LibRun) -> (r: Result<LibMatmul, LtRefusal>)
        ensures
            r is Ok <==> self.lo() < run.m <= self.hi() && run.workspace_len >= self.need(),
            r matches Ok(c) ==> c.is_of(self.product(), self.algorithm(), *run) && c.beta <= 1,
    {
        proof {
            use_type_invariant(self);
        }
        if run.m <= self.lo || run.m > self.hi {
            return Err(LtRefusal::Rows);
        }
        if run.workspace_len < self.workspace {
            return Err(LtRefusal::Workspace);
        }
        let t = &self.template;
        Ok(
            LibMatmul {
                compute: t.compute,
                scale: t.scale,
                trans_a: t.trans[0],
                trans_b: t.trans[1],
                beta: t.beta,
                mats: t.mats_at(run.m),
                addrs: run.addrs,
                batch: t.batch,
                algo: self.algo,
                workspace: run.workspace,
                workspace_len: run.workspace_len,
            },
        )
    }
}

/// **What varies per call of a pick admitted at startup**: the index of the pick that the call
/// names, the row count, the four operands' device addresses (A, B, C, D) and the workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibRun {
    /// The index of the pinned pick that the plan's call names ([`LtPins::check`]).
    pub pick: u32,
    /// The row count.
    pub m: u64,
    /// A, B, C, D.
    pub addrs: [u64; 4],
    /// The workspace's device address (0: none).
    pub workspace: u64,
    /// Its length in bytes (0: none).
    pub workspace_len: u64,
}

/// **What a call's descriptor and layouts are made from** (compute type, scale type, transposes;
/// the four layouts and the batch): the key under which a library handle keeps them, so each
/// distinct product makes them once.
pub type LibShape = ([i32; 4], [LibMatrix; 4], LibBatch);

/// **One product `D = op(A) op(B) + beta * C`** (alpha 1), or a strided batch of them: the vendor's
/// compute type, scale type and transposes, beta 0 or 1, the four layouts and device addresses
/// (each the first matrix of its operand), the batch, the serialized algorithm, and the workspace
/// handed exactly (address 0 and length 0: none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibMatmul {
    /// `cublasComputeType_t` / `hipblasComputeType_t`.
    pub compute: i32,
    /// The scale type (32-bit float).
    pub scale: i32,
    /// Transpose of A (the vendor's operation code).
    pub trans_a: i32,
    /// Transpose of B.
    pub trans_b: i32,
    /// Beta: 0 (D written) or 1 (D accumulated).
    pub beta: u8,
    /// The layouts of A, B, C and D.
    pub mats: [LibMatrix; 4],
    /// The device addresses of A, B, C and D.
    pub addrs: [u64; 4],
    /// The strided batch.
    pub batch: LibBatch,
    /// The serialized algorithm (`cublasLtMatmulAlgo_t`, or a `hipblasLtMatmulAlgo_t` in the first
    /// three words).
    pub algo: [u64; 8],
    /// The workspace's device address (0: none).
    pub workspace: u64,
    /// The workspace's length in bytes (0: none).
    pub workspace_len: u64,
}

impl LibMatmul {
    /// The call's [`LibShape`].
    pub fn shape(&self) -> (r: LibShape)
        ensures
            r.0@ == seq![self.compute, self.scale, self.trans_a, self.trans_b],
            r.1 == self.mats && r.2 == self.batch,
    {
        let words = [self.compute, self.scale, self.trans_a, self.trans_b];
        assert(words@ =~= seq![self.compute, self.scale, self.trans_a, self.trans_b]);
        (words, self.mats, self.batch)
    }

    /// The host scalars `(alpha, beta)`, the same as [`LtTemplate::scalars`].
    pub fn scalars(&self) -> (r: (f32, f32))
        ensures
            r == (
                1.0f32,
                if self.beta == 0 {
                    0.0f32
                } else {
                    1.0f32
                },
            ),
    {
        scalars_of(self.beta)
    }

    /// Whether this is the call of `product` with algorithm `algo` on `run`: nothing of the product
    /// is another.
    pub closed spec fn is_of(&self, product: LtTemplate, algo: Seq<u64>, run: LibRun) -> bool {
        &&& self.compute == product.compute && self.scale == product.scale && self.beta
            == product.beta
        &&& self.trans_a == product.trans@[0] && self.trans_b == product.trans@[1]
        &&& self.mats@ == product.spec_mats_at(run.m) && self.batch == product.batch
        &&& self.algo@ == algo
        &&& self.addrs == run.addrs && self.workspace == run.workspace && self.workspace_len
            == run.workspace_len
    }

    /// Whether operand `i` has an address, is a layout, and ends (all its batch's matrices) under
    /// the top of the address space.
    pub closed spec fn reaches(&self, i: int) -> bool {
        &&& self.addrs@[i] > 0 && laid_out(self.mats@[i])
        &&& self.addrs@[i] + spec_span_bytes(
            self.mats@[i],
            self.batch.count,
            self.batch.strides@[i],
        ) <= u64::MAX
    }

    /// Whether a library may be handed the call: 32-bit float scalars, beta 0 or 1, a batch that it
    /// carries, four operands that end under the top of the address space, and a workspace with
    /// both an address and a length, or neither.
    pub closed spec fn whole(&self) -> bool {
        &&& self.scale == R_32F && self.beta <= 1 && self.batch.carried()
        &&& (self.workspace == 0 <==> self.workspace_len == 0) && self.workspace
            + self.workspace_len <= u64::MAX
        &&& forall|i: int| 0 <= i < 4 ==> #[trigger] self.reaches(i)
    }

    /// **Refuses what no admitted call has** (`whole`). (A wrong shape that the verified launch
    /// admitted is not caught here; the shapes come from the pinned manifest, and the library
    /// refuses a layout that its algorithm does not support.)
    pub fn check(&self) -> (r: Result<(), LtRefusal>)
        ensures
            r is Ok <==> self.whole(),
    {
        if self.scale != R_32F {
            return Err(LtRefusal::Scale);
        }
        if self.beta > 1 {
            return Err(LtRefusal::Beta);
        }
        self.batch.check()?;
        if (self.workspace == 0) != (self.workspace_len == 0) || self.workspace > u64::MAX
            - self.workspace_len {
            return Err(LtRefusal::Workspace);
        }
        let mut i: usize = 0;
        while i < 4
            invariant
                i <= 4,
                self.batch.carried(),
                forall|k: int| 0 <= k < i ==> #[trigger] self.reaches(k),
            decreases 4 - i,
        {
            let Some(n) = batch_span_bytes(
                &self.mats[i],
                self.batch.count,
                self.batch.strides[i],
            ) else {
                assert(!self.reaches(i as int));
                return Err(LtRefusal::Matrix);
            };
            if self.addrs[i] == 0 || self.addrs[i] > u64::MAX - n {
                assert(!self.reaches(i as int));
                return Err(LtRefusal::Operand);
            }
            assert(self.reaches(i as int));
            i += 1;
        }
        Ok(())
    }
}

/// **The picks that a library handle admitted, by index**, each with its algorithm. Startup admits
/// a program's picks in pick order on one handle ([`LtPins::pin`] at each admission), so index `i`
/// is pick `i` of the program's list, the index that a plan's call names. Every call is checked
/// against it before the library ([`LtPins::check`]).
#[derive(Debug)]
pub struct LtPins {
    picks: Vec<[u64; 8]>,
}

impl Default for LtPins {
    /// No pick yet, as [`LtPins::new`].
    fn default() -> (r: LtPins)
        ensures
            r@ == Seq::<[u64; 8]>::empty(),
    {
        LtPins::new()
    }
}

impl LtPins {
    /// The pinned algorithms.
    pub closed spec fn view(&self) -> Seq<[u64; 8]> {
        self.picks@
    }

    /// No pick yet.
    pub fn new() -> (r: LtPins)
        ensures
            r@ == Seq::<[u64; 8]>::empty(),
    {
        LtPins { picks: Vec::new() }
    }

    /// **Pins admission `a` at the next index** and gives that index. Refused where 32 bits do not
    /// hold the index.
    #[allow(clippy::cast_possible_truncation, reason = "Verus proves that the index is the list's length, so it fits")]
    pub fn pin(&mut self, a: &LtAdmitted) -> (r: Result<u32, LtRefusal>)
        ensures
            r matches Ok(i) ==> i == old(self)@.len() && final(self)@.len() == i + 1
                && final(self)@.drop_last() == old(self)@ && final(self)@[i as int]@
                == a.algorithm(),
            r is Err ==> final(self)@ == old(self)@,
    {
        if self.picks.len() > u32::MAX as usize {
            return Err(LtRefusal::Pick);
        }
        let pick = self.picks.len() as u32;
        self.picks.push(*a.algo());
        assert(self@.drop_last() =~= old(self)@);
        Ok(pick)
    }

    /// **The check of each call**, before the library: a call runs the token pinned at index
    /// `token` (admission `a`) for a plan's call that names pick `run.pick`. Refused unless that is
    /// the token's own index, it was pinned here, and with this algorithm.
    pub fn check(&self, run: &LibRun, token: u32, a: &LtAdmitted) -> (r: Result<(), LtRefusal>)
        ensures
            r is Ok <==> run.pick == token && token < self@.len() && self@[token as int]@
                == a.algorithm(),
    {
        if run.pick != token || token as usize >= self.picks.len() {
            return Err(LtRefusal::Pick);
        }
        if same_algo(&self.picks[token as usize], a.algo()) {
            Ok(())
        } else {
            Err(LtRefusal::Pick)
        }
    }
}

} // verus!
