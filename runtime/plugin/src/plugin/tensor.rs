//! One type for the tensors that a client sends, that a step puts out and that a client gets back,
//! and that a step rule reads. A tensor carries its number format, its shape and its bytes; its
//! meaning is the format's decoding, as in the core.
#[cfg(verus_keep_ghost)]
use super::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{numel, tensor_named};
use coral_spec::model::value::{GhostNamedTensor, TensorCodec, TensorDataV, WordKindData};
use coral_collections::same::same_bytes;
use coral_graph_ir::plugin::text::same_text;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{decode_word, le_u32};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

use coral_plan_ir::data::kind_width;

verus! {

/// A tensor in host memory, its elements in row-major order.
pub struct TensorData {
    /// The number format.
    pub codec: TensorCodec,
    /// The dimensions; none for a single element.
    pub shape: Vec<u64>,
    /// The bytes.
    pub bytes: Vec<u8>,
}

/// The eight bytes from `i` on as one number.
fn word_at(b: &[u8], i: usize) -> (w: u64)
    requires
        i + 8 <= b@.len(),
{
    (b[i] as u64) | (b[i + 1] as u64) << 8 | (b[i + 2] as u64) << 16 | (b[i + 3] as u64) << 24 | (
    b[i + 4] as u64) << 32 | (b[i + 5] as u64) << 40 | (b[i + 6] as u64) << 48 | (b[i + 7] as u64)
        << 56
}

/// `h` with `w` mixed in. For one `h`, two different words give two different numbers.
fn stirred(h: u64, w: u64) -> (r: u64) {
    let x = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ (x >> 32)
}

/// A borrowed tensor, such as one step's output inside a record's readback. Reading one copies
/// nothing.
#[derive(Clone, Copy)]
pub struct TensorRef<'a> {
    /// The number format.
    pub codec: TensorCodec,
    /// The dimensions.
    pub shape: &'a [u64],
    /// The bytes.
    pub bytes: &'a [u8],
}

impl View for TensorData {
    type V = TensorDataV;

    // verus-lint: allow(no-new-open-spec): a view
    open spec fn view(&self) -> TensorDataV {
        TensorDataV { codec: self.codec, shape: nats(self.shape@), bytes: self.bytes@ }
    }
}

impl<'a> View for TensorRef<'a> {
    type V = TensorDataV;

    // verus-lint: allow(no-new-open-spec): a view
    open spec fn view(&self) -> TensorDataV {
        TensorDataV { codec: self.codec, shape: nats(self.shape@), bytes: self.bytes@ }
    }
}

/// The views of a list of tensors.
// verus-lint: allow(no-new-open-spec): the view of each element
pub open spec fn tensors(s: Seq<TensorRef<'_>>) -> Seq<TensorDataV> {
    s.map_values(|t: TensorRef<'_>| t@)
}

/// The words of `u32` data.
// verus-lint: allow(no-new-open-spec): a cast of each element
pub open spec fn ints(w: Seq<u32>) -> Seq<int> {
    w.map_values(|x: u32| x as int)
}

/// The four little-endian bytes of a word.
// verus-lint: allow(no-new-open-spec): the four bytes, spelled out
pub open spec fn u32_bytes(w: u32) -> Seq<u8> {
    seq![
        (w % 256) as u8,
        (w / 256 % 256) as u8,
        (w / 256 / 256 % 256) as u8,
        (w / 256 / 256 / 256) as u8,
    ]
}

/// They decode to the word.
pub proof fn lemma_u32_bytes(w: u32)
    ensures
        le_u32(u32_bytes(w)) == w,
{
    let a = w / 256;
    let b = a / 256;
    let c = b / 256;
    assert(w == 256 * a + w % 256);
    assert(a == 256 * b + a % 256);
    assert(b == 256 * c + b % 256);
    assert(c < 256);
}

/// The bytes of `u32` words, in order.
// verus-lint: allow(no-new-open-spec): the bytes of each word
pub open spec fn u32s_bytes(w: Seq<u32>) -> Seq<u8> {
    Seq::new(4 * w.len(), |j: int| u32_bytes(w[j / 4])[j % 4])
}

/// The element counts of a single element and of one axis.
proof fn lemma_numel_small(n: nat)
    ensures
        numel(Seq::empty()) == 1,
        numel(seq![n]) == n,
{
    assert(numel(Seq::empty()) == 1);
    assert(seq![n].drop_last() =~= Seq::empty());
    assert(numel(seq![n]) == numel(seq![n].drop_last()) * n);
    lemma_mul_basics(n as int);
}

/// The cell of word `i`.
proof fn lemma_u32s_cell(w: Seq<u32>, i: int)
    requires
        0 <= i < w.len(),
    ensures
        u32s_bytes(w).subrange(i * 4, i * 4 + 4) == u32_bytes(w[i]),
{
    let c = u32s_bytes(w).subrange(i * 4, i * 4 + 4);
    assert forall|k: int| 0 <= k < 4 implies #[trigger] c[k] == u32_bytes(w[i])[k] by {
        assert((i * 4 + k) / 4 == i && (i * 4 + k) % 4 == k);
    }
    assert(c =~= u32_bytes(w[i]));
}

/// A tensor over the bytes of `u32` words has those words.
pub proof fn lemma_u32s_words(t: TensorDataV, w: Seq<u32>)
    requires
        t.codec == TensorCodec::Int(WordKindData::U32),
        t.shape == seq![w.len()],
        t.bytes == u32s_bytes(w),
    ensures
        t.wf(),
        t.words() == ints(w),
{
    reveal(decode_word);
    lemma_numel_small(w.len());
    assert(t.count() == w.len() && t.cell_width() == 4);
    assert forall|i: int| 0 <= i < w.len() implies #[trigger] t.words()[i] == ints(w)[i] by {
        lemma_u32_bytes(w[i]);
        lemma_u32s_cell(w, i);
        assert(t.cell(i) == u32_bytes(w[i]));
        assert(t.words()[i] == decode_word(WordKindData::U32.den(), t.cell(i)));
    }
    assert(t.words() =~= ints(w));
}

/// Element `i`'s cell lies inside the bytes, starting `i` widths in.
proof fn lemma_cell_inside(t: TensorDataV, i: int)
    requires
        t.wf(),
        0 <= i < t.count(),
    ensures
        0 <= i * t.cell_width() <= i * t.cell_width() + t.cell_width() <= t.bytes.len(),
        t.cell(i).len() == t.cell_width(),
        forall|j: int|
            0 <= j < t.cell_width() ==> #[trigger] t.cell(i)[j] == t.bytes[i * t.cell_width() + j],
{
    let n = t.cell_width() as int;
    lemma_mul_nonnegative(i, n);
    lemma_mul_inequality(i + 1, t.count() as int, n);
    lemma_mul_is_distributive_add_other_way(n, i, 1);
    lemma_mul_basics(n);
}

/// Appends a word's bytes.
fn push_u32(bytes: &mut Vec<u8>, x: u32)
    ensures
        final(bytes)@ == old(bytes)@ + u32_bytes(x),
{
    bytes.push((x % 256) as u8);
    bytes.push((x / 256 % 256) as u8);
    bytes.push((x / 256 / 256 % 256) as u8);
    bytes.push((x / 256 / 256 / 256) as u8);
    assert(bytes@ =~= old(bytes)@ + u32_bytes(x));
}

/// The bytes of one word more.
proof fn lemma_u32s_push(w: Seq<u32>, i: int)
    requires
        0 <= i < w.len(),
    ensures
        u32s_bytes(w.take(i + 1)) == u32s_bytes(w.take(i)) + u32_bytes(w[i]),
{
    let a = u32s_bytes(w.take(i + 1));
    let b = u32s_bytes(w.take(i)) + u32_bytes(w[i]);
    assert forall|j: int| 0 <= j < a.len() implies #[trigger] a[j] == b[j] by {
        if j < 4 * i {
            assert(j / 4 < i);
        } else {
            assert(j / 4 == i && j % 4 == j - 4 * i);
        }
    }
    assert(a =~= b);
}

impl TensorData {
    /// **A number that equal bytes share**, for finding equal tensors quickly. Unequal bytes may
    /// share it too, so whoever uses it then compares the bytes. It is computed over megabytes
    /// while a client waits for its first token, so it is no digest, whose strength nobody here
    /// needs.
    pub fn mark(&self) -> (m: u64) {
        let b = self.bytes.as_slice();
        let n = b.len();
        // Four sums side by side: each step of one waits for the step before it.
        let (mut p, mut q, mut r, mut s) = (n as u64, 1u64, 2u64, 3u64);
        let mut i: usize = 0;
        while n - i >= 32
            invariant
                i <= n == b@.len(),
            decreases n - i,
        {
            p = stirred(p, word_at(b, i));
            q = stirred(q, word_at(b, i + 8));
            r = stirred(r, word_at(b, i + 16));
            s = stirred(s, word_at(b, i + 24));
            i += 32;
        }
        while i < n
            invariant
                i <= n == b@.len(),
            decreases n - i,
        {
            p = stirred(p, b[i] as u64);
            i += 1;
        }
        stirred(stirred(stirred(stirred(0, p), q), r), s)
    }

    /// The tensor, borrowed.
    pub fn as_ref(&self) -> (t: TensorRef<'_>)
        ensures
            t@ == self@,
    {
        TensorRef { codec: self.codec, shape: self.shape.as_slice(), bytes: self.bytes.as_slice() }
    }

    /// The `u32` words `w`, along one axis.
    pub fn of_u32s(w: &[u32]) -> (t: TensorData)
        ensures
            t@.wf(),
            t@.codec == TensorCodec::Int(WordKindData::U32),
            t@.shape == seq![w@.len()],
            t@.bytes == u32s_bytes(w@),
            t@.words() == ints(w@),
    {
        let mut bytes: Vec<u8> = Vec::with_capacity(w.len().checked_mul(4).unwrap_or(0));
        let mut i: usize = 0;
        assert(bytes@ =~= u32s_bytes(w@.take(0)));
        while i < w.len()
            invariant
                i <= w@.len(),
                bytes@ == u32s_bytes(w@.take(i as int)),
            decreases w.len() - i,
        {
            push_u32(&mut bytes, w[i]);
            proof {
                lemma_u32s_push(w@, i as int);
            }
            i += 1;
        }
        let t = TensorData {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: vec![w.len() as u64],
            bytes,
        };
        proof {
            assert(w@.take(w@.len() as int) =~= w@);
            assert(t@.shape =~= seq![w@.len()]);
            lemma_u32s_words(t@, w@);
        }
        t
    }
}

impl<'a> TensorRef<'a> {
    /// A copy that owns its bytes.
    pub fn to_data(&self) -> (t: TensorData)
        ensures
            t@ == self@,
    {
        let shape = slice_to_vec(self.shape);
        let bytes = slice_to_vec(self.bytes);
        assert(shape@ =~= self.shape@);
        assert(bytes@ =~= self.bytes@);
        TensorData { codec: self.codec, shape, bytes }
    }

    /// Both have the same format, shape and bytes.
    pub fn same(&self, other: &TensorRef<'_>) -> (b: bool)
        ensures
            b ==> self@ == other@,
    {
        let codec = match (&self.codec, &other.codec) {
            (TensorCodec::Int(WordKindData::U8), TensorCodec::Int(WordKindData::U8)) => true,
            (TensorCodec::Int(WordKindData::U32), TensorCodec::Int(WordKindData::U32)) => true,
            (TensorCodec::Int(WordKindData::I32), TensorCodec::Int(WordKindData::I32)) => true,
            (TensorCodec::Int(WordKindData::U64), TensorCodec::Int(WordKindData::U64)) => true,
            (TensorCodec::Int(WordKindData::I64), TensorCodec::Int(WordKindData::I64)) => true,
            (TensorCodec::Table(a), TensorCodec::Table(b)) => a.0 == b.0,
            _ => false,
        };
        if !codec || self.shape.len() != other.shape.len() || self.bytes.len()
            != other.bytes.len() {
            return false;
        }
        let mut i: usize = 0;
        while i < self.shape.len()
            invariant
                i <= self.shape@.len(),
                self.shape@.len() == other.shape@.len(),
                forall|j: int| 0 <= j < i ==> self.shape@[j] == other.shape@[j],
            decreases self.shape.len() - i,
        {
            if self.shape[i] != other.shape[i] {
                return false;
            }
            i += 1;
        }
        assert(self.shape@ =~= other.shape@);
        // It looks at every byte and does not stop early, so the compiler compares many at once.
        same_bytes(self.bytes, other.bytes)
    }

    /// The tensor holds integer words.
    pub fn is_int(&self) -> (b: bool)
        ensures
            b == (self@.codec is Int),
    {
        matches!(self.codec, TensorCodec::Int(_))
    }

    /// The tensor has as many bytes as its format and its dimensions say (`TensorDataV::wf`).
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    pub fn whole(&self) -> (b: bool)
        ensures
            b ==> self@.wf(),
    {
        match &self.codec {
            TensorCodec::Int(_) => self.words().is_some(),
            TensorCodec::Table(_) => {
                let Some(count) = product(self.shape) else { return false };
                let size = self.bytes.len() as u64;
                if count == 0 {
                    return size == 0;
                }
                proof {
                    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(size as int, count as int);
                }
                size % count == 0
            },
        }
    }

    /// The words of a well-formed integer tensor, checked here once; `None` for any other tensor.
    pub fn words(&self) -> (w: Option<Words<'a>>)
        ensures
            w is Some <==> self@.wf() && self@.codec is Int,
            w matches Some(x) ==> x@ == self@.words(),
    {
        let n = match &self.codec {
            TensorCodec::Int(k) => kind_width(k),
            TensorCodec::Table(_) => return None,
        };
        let count = product(self.shape);
        proof {
            lemma_wf_size(self@);
        }
        let len = cells(self.bytes.len(), n, count, Ghost(self@.count()))?;
        Some(Words { t: *self, len })
    }
}

/// The bytes of `c` words of `n` bytes each, for the widths there are.
spec fn size_of(n: u64, c: nat) -> nat {
    if n == 1 {
        c
    } else if n == 4 {
        4 * c
    } else {
        8 * c
    }
}

/// An integer tensor is well formed when its bytes are that many.
proof fn lemma_wf_size(t: TensorDataV)
    requires
        t.codec is Int,
    ensures
        t.wf() <==> t.bytes.len() == size_of(t.cell_width() as u64, t.count()),
{
    let c = t.count() as int;
    lemma_mul_basics(c);
    match t.codec->Int_0 {
        WordKindData::U8 => {
            assert(t.cell_width() == 1);
        },
        WordKindData::U32 | WordKindData::I32 => {
            assert(t.cell_width() == 4);
            assert(c * 4 == 4 * c);
        },
        WordKindData::U64 | WordKindData::I64 => {
            assert(t.cell_width() == 8);
            assert(c * 8 == 8 * c);
        },
    }
}

/// `count`, when `size` bytes are that many words of `n` bytes each; else `None`.
fn cells(size: usize, n: u64, count: Option<u64>, c: Ghost<nat>) -> (r: Option<usize>)
    requires
        n == 1 || n == 4 || n == 8,
        fits_u64(count, c@),
    ensures
        r is Some <==> size == size_of(n, c@),
        r matches Some(x) ==> x == c@,
{
    let k = count?;
    let bytes = match n {
        1 => Some(k),
        4 => k.checked_mul(4),
        _ => k.checked_mul(8),
    }?;
    if bytes == size as u64 {
        Some(k as usize)
    } else {
        None
    }
}

/// `c` is the number `n`, or `None` when `n` is past `u64`.
spec fn fits_u64(c: Option<u64>, n: nat) -> bool {
    match c {
        Some(x) => x == n,
        None => n > u64::MAX,
    }
}

/// The element count of one axis more is the one before it times that axis.
proof fn lemma_numel_next(s: Seq<nat>, i: int)
    requires
        0 <= i < s.len(),
    ensures
        numel(s.take(i + 1)) == numel(s.take(i)) * s[i],
{
    let t = s.take(i + 1);
    assert(t.drop_last() =~= s.take(i));
    assert(t.last() == s[i]);
}

/// The element count of a shape; `None` when it is past `u64`. An empty axis makes it 0, whatever
/// stands before it.
// verus-lint: allow(spinoff-prover-cap): rlimit 1,042,216 -> 128,069 with the spinoff; the cost is what the solver did before it: the same text further down the file costs 135,188, and a split of the step still 1,028,957 in its place
#[verifier::spinoff_prover]
fn product(shape: &[u64]) -> (r: Option<u64>)
    ensures
        fits_u64(r, numel(nats(shape@))),
{
    let mut count: Option<u64> = Some(1);
    let mut i: usize = 0;
    assert(nats(shape@).take(0) =~= Seq::empty());
    while i < shape.len()
        invariant
            i <= shape@.len(),
            fits_u64(count, numel(nats(shape@).take(i as int))),
        decreases shape.len() - i,
    {
        proof {
            lemma_numel_next(nats(shape@), i as int);
        }
        count = times(count, shape[i], Ghost(numel(nats(shape@).take(i as int))));
        i += 1;
    }
    assert(nats(shape@).take(shape@.len() as int) =~= nats(shape@));
    count
}

/// The product of a number that may be past `u64` and `d`.
fn times(c: Option<u64>, d: u64, n: Ghost<nat>) -> (r: Option<u64>)
    requires
        fits_u64(c, n@),
    ensures
        fits_u64(r, n@ * d as nat),
{
    if d == 0 {
        proof {
            lemma_mul_basics(n@ as int);
        }
        return Some(0);
    }
    match c {
        Some(x) => x.checked_mul(d),
        None => {
            proof {
                lemma_mul_inequality(1, d as int, n@ as int);
                lemma_mul_is_commutative(n@ as int, d as int);
            }
            None
        },
    }
}

/// The words of a borrowed integer tensor. Only [`TensorRef::words`] makes one, and it checks the
/// tensor, so reading a word only compares its index with the length.
pub struct Words<'a> {
    t: TensorRef<'a>,
    len: usize,
}

impl<'a> View for Words<'a> {
    type V = Seq<int>;

    closed spec fn view(&self) -> Seq<int> {
        self.t@.words()
    }
}

impl<'a> Words<'a> {
    #[verifier::type_invariant]
    spec fn wf(self) -> bool {
        &&& self.t@.wf()
        &&& self.t@.codec is Int
        &&& self.len == self.t@.count()
    }

    /// How many there are.
    pub fn len(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        proof {
            use_type_invariant(self);
        }
        self.len
    }

    /// There are none.
    pub fn is_empty(&self) -> (b: bool)
        ensures
            b == (self@.len() == 0),
    {
        self.len() == 0
    }

    /// Word `i`; `None` past the end.
    pub fn word(&self, i: usize) -> (w: Option<i128>)
        ensures
            w is Some <==> i < self@.len(),
            w matches Some(x) ==> x == self@[i as int],
    {
        proof {
            use_type_invariant(self);
        }
        if i >= self.len {
            return None;
        }
        let k = match &self.t.codec {
            TensorCodec::Int(k) => k,
            TensorCodec::Table(_) => return None,
        };
        let n = kind_width(k) as usize;
        let b = self.t.bytes;
        let len = b.len();
        proof {
            lemma_cell_inside(self.t@, i as int);
        }
        assert(i * n + n <= len);
        let at = i * n;
        let ghost cell = self.t@.cell(i as int);
        proof {
            reveal(decode_word);
        }
        Some(
            match k {
                WordKindData::U8 => {
                    assert(cell[0] == b@[at + 0]);
                    b[at] as i128
                },
                WordKindData::U32 => low_word(b, at, Ghost(cell)) as i128,
                WordKindData::I32 => {
                    let x = low_word(b, at, Ghost(cell)) as i128;
                    if x >= 2147483648 {
                        x - 4294967296
                    } else {
                        x
                    }
                },
                WordKindData::U64 => long_word(b, at, Ghost(cell)) as i128,
                WordKindData::I64 => {
                    let x = long_word(b, at, Ghost(cell)) as i128;
                    if x >= 9223372036854775808 {
                        x - 18446744073709551616
                    } else {
                        x
                    }
                },
            },
        )
    }
}

/// The four bytes at `at`, as the core reads them.
fn low_word(b: &[u8], at: usize, cell: Ghost<Seq<u8>>) -> (w: u64)
    requires
        at + 4 <= b@.len(),
        cell@.len() >= 4,
        forall|j: int| 0 <= j < 4 ==> #[trigger] cell@[j] == b@[at + j],
    ensures
        w == le_u32(cell@),
        w < 4294967296,
{
    // The four bytes are cut out once, so their bounds are checked once.
    let len = b.len();
    assert(at + 4 <= len);
    let w = slice_subrange(b, at, at + 4);
    assert(cell@[0] == w@[0] && cell@[1] == w@[1] && cell@[2] == w@[2] && cell@[3] == w@[3]) by {
        assert(cell@[0] == b@[at + 0] && cell@[1] == b@[at + 1] && cell@[2] == b@[at + 2]
            && cell@[3] == b@[at + 3]);
    }
    w[0] as u64 + 256 * w[1] as u64 + 65536 * w[2] as u64 + 16777216 * w[3] as u64
}

/// The eight bytes at `at`, as the core reads them.
fn long_word(b: &[u8], at: usize, cell: Ghost<Seq<u8>>) -> (w: u64)
    requires
        at + 8 <= b@.len(),
        cell@.len() == 8,
        forall|j: int| 0 <= j < 8 ==> #[trigger] cell@[j] == b@[at + j],
    ensures
        w == coral_spec::execution::memory::le_u64(cell@),
{
    let len = b.len();
    assert(at + 8 <= len);
    let ghost lo = cell@.subrange(0, 4);
    let ghost hi = cell@.subrange(4, 8);
    assert(forall|j: int| 0 <= j < 4 ==> #[trigger] hi[j] == b@[at + 4 + j]) by {
        assert(forall|j: int| 0 <= j < 4 ==> #[trigger] hi[j] == cell@[4 + j]);
    }
    assert(forall|j: int| 0 <= j < 4 ==> #[trigger] lo[j] == b@[at + j]) by {
        assert(forall|j: int| 0 <= j < 4 ==> #[trigger] lo[j] == cell@[j]);
    }
    let l = low_word(b, at, Ghost(lo));
    let h = low_word(b, at + 4, Ghost(hi));
    l + 4294967296 * h
}

// ---------------------------------------------------------------- Rows
/// A shape has as many elements as its first dimension times the elements of a row.
proof fn lemma_numel_rows(s: Seq<nat>)
    requires
        s.len() >= 1,
    ensures
        numel(s) == s[0] * numel(s.subrange(1, s.len() as int)),
    decreases s.len(),
{
    let row = s.subrange(1, s.len() as int);
    let front = s.drop_last();
    assert(numel(s) == numel(front) * s.last());
    if s.len() == 1 {
        assert(numel(front) == 1 && numel(row) == 1);
        vstd::arithmetic::mul::lemma_mul_basics(s[0] as int);
    } else {
        lemma_numel_rows(front);
        assert(front.subrange(1, front.len() as int) =~= row.drop_last());
        assert(numel(row) == numel(row.drop_last()) * row.last());
        vstd::arithmetic::mul::lemma_mul_is_associative(
            s[0] as int,
            numel(row.drop_last()) as int,
            s.last() as int,
        );
    }
}

/// Where a tensor of integers has as many words as rows, row `i` is one integer, its word `i`.
pub proof fn lemma_row_word(t: TensorDataV, i: int)
    requires
        t.wf(),
        t.codec is Int,
        t.count() == t.rows(),
        0 <= i < t.rows(),
    ensures
        t.row(i).wf() && t.row(i).codec is Int && t.row(i).count() == 1,
        t.row(i).words()[0] == t.words()[i],
{
    let (n, w, row) = (t.rows() as int, t.cell_width() as int, t.row(i));
    lemma_numel_rows(t.shape);
    // `n == n * row.count()`, so a row has one element.
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(row.count() as int, n);
    vstd::arithmetic::div_mod::lemma_div_by_self(n);
    vstd::arithmetic::div_mod::lemma_div_multiples_vanish(w, n);
    vstd::arithmetic::mul::lemma_mul_inequality(i + 1, n, w);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, i, 1);
    vstd::arithmetic::mul::lemma_mul_nonnegative(i, w);
    vstd::arithmetic::mul::lemma_mul_basics(w);
    assert(row.bytes == t.cell(i));
    assert(row.cell(0) =~= t.cell(i));
}

/// How many rows a tensor has.
pub fn rows_of(t: &TensorData) -> (n: u64)
    ensures
        n == t@.rows(),
{
    if t.shape.is_empty() {
        0
    } else {
        t.shape[0]
    }
}

// ---------------------------------------------------------------- Named tensors
/// A tensor with a name.
pub struct NamedTensor {
    /// The name.
    pub name: String,
    /// The tensor.
    pub data: TensorData,
}

impl View for NamedTensor {
    type V = GhostNamedTensor;

    // verus-lint: allow(no-new-open-spec): a view
    open spec fn view(&self) -> GhostNamedTensor {
        GhostNamedTensor { name: self.name@, data: self.data@ }
    }
}

/// The views of a list of named tensors.
// verus-lint: allow(no-new-open-spec): the view of each element
pub open spec fn named(s: Seq<NamedTensor>) -> Seq<GhostNamedTensor> {
    s.map_values(|t: NamedTensor| t@)
}

/// `tensor_named`, executable.
#[inline]
pub fn find_tensor<'a>(s: &'a [NamedTensor], name: &str) -> (r: Option<TensorRef<'a>>)
    ensures
        match r {
            Some(t) => tensor_named(named(s@), name@) == Some(t@),
            None => tensor_named(named(s@), name@) is None,
        },
{
    let mut i: usize = 0;
    assert(named(s@).subrange(0, s@.len() as int) =~= named(s@));
    while i < s.len()
        invariant
            i <= s@.len(),
            tensor_named(named(s@), name@) == tensor_named(
                named(s@).subrange(i as int, s@.len() as int),
                name@,
            ),
        decreases s.len() - i,
    {
        let ghost rest = named(s@).subrange(i as int, s@.len() as int);
        assert(rest[0] == s@[i as int]@);
        if same_text(s[i].name.as_str(), name) {
            return Some(s[i].data.as_ref());
        }
        assert(rest.subrange(1, rest.len() as int) =~= named(s@).subrange(i + 1, s@.len() as int));
        i += 1;
    }
    None
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_spec::model::value::CodecIx;
    use coral_spec::model::value::TensorCodec;

    fn int(k: WordKindData, bytes: &[u8], at: usize) -> Option<i128> {
        let n = bytes.len() as u64 / kind_width(&k);
        TensorData {
            codec: TensorCodec::Int(k),
            shape: vec![n],
            bytes: bytes.to_vec(),
        }
        .as_ref()
        .words()?
        .word(at)
    }

    /// Equal bytes have one mark, and one changed bit at any place, or one more byte, gives
    /// another. No answer rests on that: where two marks are the same the bytes are compared.
    #[test]
    fn a_mark_tells_bytes_apart() {
        let of = |bytes: Vec<u8>| {
            TensorData {
                codec: TensorCodec::Int(WordKindData::U8),
                shape: vec![bytes.len() as u64],
                bytes,
            }
            .mark()
        };
        for n in [0, 1, 7, 31, 32, 33, 64, 100] {
            let bytes: Vec<u8> = (0..n).map(|i| (i * 37) as u8).collect();
            let mut marks = std::collections::BTreeSet::from([of(bytes.clone())]);
            assert!(
                !marks.insert(of(bytes.clone())),
                "equal bytes have two marks"
            );
            for bit in 0..8 * n {
                let mut other = bytes.clone();
                other[bit / 8] ^= 1 << (bit % 8);
                assert!(marks.insert(of(other)), "bit {bit} of {n} bytes");
            }
            let more = [&bytes[..], &[0]].concat();
            assert!(marks.insert(of(more)), "a byte behind {n}");
        }
    }

    #[test]
    fn words_round_trip() {
        let w = [0, 1, 255, 256, 65_536, 0x0102_0304, u32::MAX];
        let t = TensorData::of_u32s(&w);
        let v = t.as_ref();
        let words = v.words().expect("integer words");
        assert_eq!(words.len(), w.len());
        assert!((0..w.len()).all(|i| words.word(i) == Some(i128::from(w[i]))));
        assert_eq!(v.to_data().bytes, t.bytes);
        assert!(v.same(&v.to_data().as_ref()) && !v.same(&TensorData::of_u32s(&w[1..]).as_ref()));
    }

    #[test]
    fn every_word_kind_reads_its_bytes_as_rust_does() {
        assert_eq!(int(WordKindData::U8, &[7, 200], 1), Some(200));
        assert_eq!(int(WordKindData::I32, &(-2i32).to_le_bytes(), 0), Some(-2));
        assert_eq!(
            int(WordKindData::I64, &i64::MIN.to_le_bytes(), 0),
            Some(i128::from(i64::MIN))
        );
        assert_eq!(
            int(WordKindData::U64, &u64::MAX.to_le_bytes(), 0),
            Some(i128::from(u64::MAX))
        );
        assert_eq!(
            int(
                WordKindData::U64,
                &0x0102_0304_0506_0708u64.to_le_bytes(),
                0
            ),
            Some(0x0102_0304_0506_0708)
        );
    }

    #[test]
    fn a_word_past_the_end_is_none() {
        let t = TensorData::of_u32s(&[5, 6]);
        let w = t.as_ref().words().expect("integer words");
        assert_eq!(
            (w.word(1), w.word(2), w.word(usize::MAX)),
            (Some(6), None, None)
        );
        let none = TensorData::of_u32s(&[]);
        let w = none.as_ref().words().expect("no words are words");
        assert!(w.is_empty() && w.word(0).is_none());
    }

    #[test]
    fn only_a_well_formed_integer_tensor_has_words() {
        let u32s = TensorCodec::Int(WordKindData::U32);
        let len = |codec, shape: &[u64], bytes: usize| {
            TensorRef {
                codec,
                shape,
                bytes: &vec![0; bytes],
            }
            .words()
            .map(|w| w.len())
        };
        assert_eq!(len(TensorCodec::Table(CodecIx(0)), &[2], 8), None);
        assert_eq!(
            (
                len(u32s, &[2], 8),
                len(u32s, &[2], 7),
                len(u32s, &[3], 8),
                len(u32s, &[1], 8)
            ),
            (Some(2), None, None, None)
        );
        assert_eq!(
            (
                len(u32s, &[], 4),
                len(u32s, &[2, 3], 24),
                len(u32s, &[0], 0)
            ),
            (Some(1), Some(6), Some(0))
        );
        // A product past `u64`, which an empty axis makes 0 again.
        let big = 1 << 40;
        assert_eq!(
            (
                len(u32s, &[big, big], 0),
                len(u32s, &[big, big, 0], 0),
                len(u32s, &[1 << 62], 0)
            ),
            (None, Some(0), None)
        );
    }

    #[test]
    fn a_tensor_is_found_by_its_name() {
        let one = |name: &str, w: u32| NamedTensor {
            name: name.into(),
            data: TensorData::of_u32s(&[w]),
        };
        let s = [one("a", 1), one("b", 2), one("a", 3)];
        assert_eq!(
            find_tensor(&s, "a").and_then(|t| t.words()?.word(0)),
            Some(1)
        );
        assert_eq!(
            find_tensor(&s, "b").and_then(|t| t.words()?.word(0)),
            Some(2)
        );
        assert!(find_tensor(&s, "c").is_none());
    }
}
