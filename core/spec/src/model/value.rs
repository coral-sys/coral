//! The values the claim speaks of: a tensor as its number format, shape and bytes, and the words of
//! an integer tensor.
#[cfg(verus_keep_ghost)]
use crate::model::eval::{CodecEnv, CodecId, Tensor};
#[cfg(verus_keep_ghost)]
use crate::execution::memory::{WordKind, decode_word, word_width};
use vstd::prelude::*;

pub use codec::TensorCodec;

/// [`TensorCodec`], in a module of its own: Verus generates undocumented accessors for variants
/// that carry data, so the module allows that and holds nothing else.
mod codec {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::model::value::WordKindData;
    use crate::model::value::CodecIx;
    use vstd::prelude::*;

    verus! {

/// The number format of a tensor.
#[derive(Clone, Copy)]
pub enum TensorCodec {
    /// Little-endian integer words. The tensor says which, so a client and a rule over words need
    /// no deployment.
    Int(WordKindData),
    /// Any other format: a codec that the deployment registers.
    Table(CodecIx),
}

} // verus!
}

verus! {

/// `NamedTensor` as ghost data.
pub ghost struct GhostNamedTensor {
    /// The name.
    pub name: Seq<char>,
    /// The tensor.
    pub data: TensorDataV,
}

/// `TensorData` as ghost data.
pub ghost struct TensorDataV {
    /// The number format.
    pub codec: TensorCodec,
    /// The dimensions.
    pub shape: Seq<nat>,
    /// The bytes.
    pub bytes: Seq<u8>,
}

impl TensorDataV {
    /// How many elements it has.
    // verus-lint: allow(no-new-open-spec): one call
    pub open spec fn count(self) -> nat {
        numel(self.shape)
    }

    /// The bytes of one element.
    // verus-lint: allow(no-new-open-spec): the width of an element, by format
    pub open spec fn cell_width(self) -> nat {
        match self.codec {
            TensorCodec::Int(k) => word_width(k.den()),
            TensorCodec::Table(_) => if self.count() == 0 {
                0
            } else {
                self.bytes.len() / self.count()
            },
        }
    }

    /// The bytes are the elements' cells, all of one width.
    // verus-lint: allow(no-new-open-spec): one equation
    pub open spec fn wf(self) -> bool {
        self.bytes.len() == self.count() * self.cell_width()
    }

    /// Element `i`'s bytes.
    // verus-lint: allow(bytes): an element as the tensor stores it, decoded by its format
    // verus-lint: allow(no-new-open-spec): one range of the bytes
    pub open spec fn cell(self, i: int) -> Seq<u8> {
        self.bytes.subrange(i * self.cell_width(), i * self.cell_width() + self.cell_width())
    }

    /// The elements of an integer tensor.
    // verus-lint: allow(no-new-open-spec): the decoded cells, which every rule over words reads
    pub open spec fn words(self) -> Seq<int> {
        Seq::new(self.count(), |i: int| decode_word(self.codec->Int_0.den(), self.cell(i)))
    }

    /// The tensor it denotes: `None` when an element is no finite number. An integer tensor's
    /// meaning is its words, in any codec environment.
    // verus-lint: allow(no-new-open-spec): one case for each kind of format
    pub open spec fn meaning(self, cx: CodecEnv) -> Option<Tensor> {
        match self.codec {
            TensorCodec::Int(_) => Some(Seq::new(self.count(), |i: int| self.words()[i] as real)),
            TensorCodec::Table(c) => self.table_meaning(cx, CodecId(c.0 as nat)),
        }
    }

    /// `meaning` for a format of the deployment's codec table.
    // verus-lint: allow(no-new-open-spec): opaque: a caller reveals it to read a table format
    #[verifier::opaque]
    pub open spec fn table_meaning(self, cx: CodecEnv, c: CodecId) -> Option<Tensor> {
        if forall|i: int|
            0 <= i < self.count() ==> #[trigger] (cx.decode)(c, 0, seq![self.cell(i)]) is Finite {
            Some(Seq::new(self.count(), |i: int| (cx.decode)(c, 0, seq![self.cell(i)])->Finite_0))
        } else {
            None
        }
    }

    /// How many rows it has along its first axis.
    // verus-lint: allow(no-new-open-spec): the first dimension
    pub open spec fn rows(self) -> nat {
        if self.shape.len() == 0 {
            0
        } else {
            self.shape[0]
        }
    }

    /// Row `i` along the first axis.
    // verus-lint: allow(no-new-open-spec): one range of the bytes
    pub open spec fn row(self, i: int) -> TensorDataV {
        let n = (self.bytes.len() / self.rows()) as int;
        TensorDataV {
            codec: self.codec,
            shape: self.shape.subrange(1, self.shape.len() as int),
            bytes: self.bytes.subrange(i * n, i * n + n),
        }
    }
}

/// The first tensor named `name`.
// verus-lint: allow(no-new-open-spec): a lookup by name
pub open spec fn tensor_named(s: Seq<GhostNamedTensor>, name: Seq<char>) -> Option<TensorDataV>
    decreases s.len(),
{
    if s.len() == 0 {
        None
    } else if s[0].name == name {
        Some(s[0].data)
    } else {
        tensor_named(s.subrange(1, s.len() as int), name)
    }
}

/// The number of elements of a tensor of dimensions `shape` (1 for no dimensions).
// verus-lint: allow(no-new-open-spec): the definition of a shape's size, unfolded one dimension at a time
pub open spec fn numel(shape: Seq<nat>) -> nat
    decreases shape.len(),
{
    if shape.len() == 0 {
        1
    } else {
        numel(shape.drop_last()) * shape.last()
    }
}

/// The integer type of a word: an index word, or an element of an integer tensor.
#[derive(Clone, Copy)]
pub enum WordKindData {
    /// The core's `U8` case (`den`).
    U8,
    /// The core's `U32` case (`den`).
    U32,
    /// The core's `I32` case (`den`).
    I32,
    /// The core's `U64` case (`den`).
    U64,
    /// The core's `I64` case (`den`).
    I64,
}

impl WordKindData {
    /// The core value this data denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data; every check's soundness lemma unfolds it
    pub open spec fn den(self) -> WordKind {
        match self {
            WordKindData::U8 => WordKind::U8,
            WordKindData::U32 => WordKind::U32,
            WordKindData::I32 => WordKind::I32,
            WordKindData::U64 => WordKind::U64,
            WordKindData::I64 => WordKind::I64,
        }
    }
}

/// A codec (number format): index of `PolicyData::codecs`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CodecIx(pub u64);

/// A decode rule: index of `PolicyData::decode`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RuleIx(pub u64);

} // verus!
