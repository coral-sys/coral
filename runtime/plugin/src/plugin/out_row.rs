//! **One step's output, as the engine holds it and as a client gets it** ([`StepOutput`]). Most
//! outputs are one word of four or eight bytes, one for each request at every step, so a short
//! output lies in the value itself and needs no allocation. A longer one is a tensor of its own.
//! From outside the two look the same: there is the view, and [`StepOutput::as_ref`] and
//! [`StepOutput::into_data`], which give the same for both.
#[cfg(verus_keep_ghost)]
use super::checkpoint::nats;
use super::tensor::{TensorData, TensorRef};
#[cfg(verus_keep_ghost)]
use super::tensor::{ints, lemma_u32s_words, u32_bytes, u32s_bytes};
use coral_spec::model::value::{TensorCodec, TensorDataV, WordKindData};
use vstd::array::array_as_slice;
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

/// The most bytes that lie in place.
const SHORT: usize = 8;

/// Where an output lies.
enum OutputStorage {
    /// One axis of `shape[0]` elements, in the first `n` bytes.
    Here { codec: TensorCodec, shape: [u64; 1], bytes: [u8; 8], n: usize },
    /// Any other.
    Apart(TensorData),
}

/// A step's output.
pub struct StepOutput {
    lies: OutputStorage,
}

/// `n`, or all of them.
spec fn in_place(n: usize) -> int {
    if n <= SHORT {
        n as int
    } else {
        SHORT as int
    }
}

impl View for StepOutput {
    type V = TensorDataV;

    closed spec fn view(&self) -> TensorDataV {
        match self.lies {
            OutputStorage::Here { codec, shape, bytes, n } => TensorDataV {
                codec,
                shape: nats(shape@),
                bytes: bytes@.take(in_place(n)),
            },
            OutputStorage::Apart(t) => t@,
        }
    }
}

impl StepOutput {
    /// The output `t`.
    pub fn of(t: TensorData) -> (r: StepOutput)
        ensures
            r@ == t@,
    {
        StepOutput { lies: OutputStorage::Apart(t) }
    }

    /// The `u32` words `w`, along one axis.
    pub fn of_u32s(w: &[u32]) -> (r: StepOutput)
        ensures
            r@.wf(),
            r@.codec == TensorCodec::Int(WordKindData::U32),
            r@.shape == seq![w@.len()],
            r@.bytes == u32s_bytes(w@),
            r@.words() == ints(w@),
    {
        if w.len() != 1 {
            return StepOutput::of(TensorData::of_u32s(w));
        }
        let x = w[0];
        let bytes: [u8; 8] = [
            (x % 256) as u8,
            (x / 256 % 256) as u8,
            (x / 256 / 256 % 256) as u8,
            (x / 256 / 256 / 256) as u8,
            0,
            0,
            0,
            0,
        ];
        let r = StepOutput {
            lies: OutputStorage::Here {
                codec: TensorCodec::Int(WordKindData::U32),
                shape: [1],
                bytes,
                n: 4,
            },
        };
        proof {
            assert(r@.bytes =~= u32_bytes(x));
            assert(u32s_bytes(w@) =~= u32_bytes(x)) by {
                assert forall|j: int| 0 <= j < 4 implies #[trigger] u32s_bytes(w@)[j] == u32_bytes(
                    x,
                )[j] by {
                    assert(j / 4 == 0 && j % 4 == j);
                }
            }
            assert(r@.shape =~= seq![w@.len()]);
            lemma_u32s_words(r@, w@);
        }
        r
    }

    /// The output in the `len` bytes of `b` from byte `lo` on: `n` elements along one axis, words
    /// of kind `w`.
    pub fn read(b: &[u8], lo: usize, len: usize, n: u64, w: WordKindData) -> (r: StepOutput)
        requires
            lo + len <= b@.len(),
        ensures
            r@ == (TensorDataV {
                codec: TensorCodec::Int(w),
                shape: seq![n as nat],
                bytes: b@.subrange(lo as int, lo + len),
            }),
    {
        assert(b.len() == b@.len());
        if len > SHORT {
            let bytes = slice_to_vec(slice_subrange(b, lo, lo + len));
            let r = StepOutput::of(
                TensorData { codec: TensorCodec::Int(w), shape: vec![n], bytes },
            );
            assert(r@.shape =~= seq![n as nat]);
            assert(r@.bytes =~= b@.subrange(lo as int, lo + len));
            return r;
        }
        let at = |i: usize| -> (x: u8)
            requires
                i < SHORT,
                lo + len <= b@.len() == b.len(),
            ensures
                x == if i < len {
                    b@[lo + i]
                } else {
                    0u8
                },
            {
                if i < len {
                    b[lo + i]
                } else {
                    0
                }
            };
        let bytes: [u8; 8] = [at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7)];
        assert(bytes@.take(len as int) =~= b@.subrange(lo as int, lo + len));
        let r = StepOutput {
            lies: OutputStorage::Here { codec: TensorCodec::Int(w), shape: [n], bytes, n: len },
        };
        assert(r@.shape =~= seq![n as nat]);
        r
    }

    /// The output, borrowed.
    pub fn as_ref(&self) -> (t: TensorRef<'_>)
        ensures
            t@ == self@,
    {
        match &self.lies {
            OutputStorage::Here { codec, shape, bytes, n } => {
                let k = if *n <= SHORT {
                    *n
                } else {
                    SHORT
                };
                let t = TensorRef {
                    codec: *codec,
                    shape: array_as_slice(shape),
                    bytes: slice_subrange(array_as_slice(bytes), 0, k),
                };
                assert(t.bytes@ =~= bytes@.take(in_place(*n)));
                t
            },
            OutputStorage::Apart(t) => t.as_ref(),
        }
    }

    /// The output as a tensor with lists of its own.
    pub fn into_data(self) -> (t: TensorData)
        ensures
            t@ == self@,
    {
        match self.lies {
            OutputStorage::Here { .. } => self.as_ref().to_data(),
            OutputStorage::Apart(t) => t,
        }
    }

    /// A copy of the output.
    pub fn again(&self) -> (c: StepOutput)
        ensures
            c@ == self@,
    {
        match &self.lies {
            OutputStorage::Here { codec, shape, bytes, n } => StepOutput {
                lies: OutputStorage::Here { codec: *codec, shape: *shape, bytes: *bytes, n: *n },
            },
            OutputStorage::Apart(t) => StepOutput::of(t.as_ref().to_data()),
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{OutputStorage, StepOutput};
    use crate::plugin::tensor::TensorData;
    use coral_spec::model::value::{TensorCodec, WordKindData};

    /// An output of one word, of eight bytes and of twelve: each gives its own bytes, borrowed and
    /// as a tensor, and the short ones allocate nothing.
    #[test]
    fn a_row_says_its_bytes_wherever_they_lie() {
        let b: Vec<u8> = (0..40).collect();
        for (n, width, short) in [(1, 4, true), (1, 8, true), (2, 4, true), (3, 4, false)] {
            let len = (n * width) as usize;
            let kind = if width == 8 {
                WordKindData::I64
            } else {
                WordKindData::U32
            };
            for row in [
                StepOutput::read(&b, 5, len, n, kind),
                StepOutput::read(&b, 5, len, n, kind).again(),
            ] {
                let t = row.as_ref();
                assert_eq!((t.shape, t.bytes), (&[n][..], &b[5..5 + len]));
                assert!(matches!(
                    (t.codec, width),
                    (TensorCodec::Int(WordKindData::I64), 8)
                        | (TensorCodec::Int(WordKindData::U32), 4)
                ));
                assert_eq!(
                    matches!(row.lies, OutputStorage::Here { .. }),
                    short,
                    "{n} words of {width} bytes"
                );
                let data = row.into_data();
                assert_eq!((data.shape, data.bytes), (vec![n], b[5..5 + len].to_vec()));
            }
        }
    }

    /// The words of a chunk say the same in place and in a tensor, for no word, one and three.
    #[test]
    fn words_say_the_same_wherever_they_lie() {
        for w in [&[][..], &[0x8765_4321], &[1, 2, u32::MAX]] {
            let row = StepOutput::of_u32s(w);
            assert!(row.as_ref().same(&TensorData::of_u32s(w).as_ref()), "{w:?}");
            assert_eq!(
                matches!(row.lies, OutputStorage::Here { .. }),
                w.len() == 1,
                "{w:?}"
            );
        }
    }
}
