//! The form of an input token: what a step takes in at the graph's input node, whether a client or
//! the engine wrote it. A session has one form, so equal bytes are equal values.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
use coral_runtime_plugin::plugin::tensor::TensorRef;
use coral_spec::model::value::{TensorCodec, WordKindData};
use vstd::prelude::*;

verus! {

/// The form of what one step takes in at the input node: one input token.
pub struct StepInputForm {
    /// The number format.
    pub codec: TensorCodec,
    /// The dimensions of one input token.
    pub shape: Vec<u64>,
    /// The bytes of one input token.
    pub width: usize,
}

/// `t` is a whole number of input tokens of form `f` along its first axis.
// verus-lint: allow(no-new-open-spec): the session's registration states with it what it accepted
pub open spec fn step_inputs_of_form(f: StepInputForm, t: TensorRef) -> bool {
    &&& t@.codec == f.codec
    &&& t@.shape.len() >= 1 && t@.shape.subrange(1, t@.shape.len() as int) == nats(f.shape@)
    &&& t@.bytes.len() == t@.shape[0] * f.width
}

/// Whether both number formats are the same.
fn same_codec(a: TensorCodec, b: TensorCodec) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (TensorCodec::Int(WordKindData::U8), TensorCodec::Int(WordKindData::U8)) => true,
        (TensorCodec::Int(WordKindData::U32), TensorCodec::Int(WordKindData::U32)) => true,
        (TensorCodec::Int(WordKindData::I32), TensorCodec::Int(WordKindData::I32)) => true,
        (TensorCodec::Int(WordKindData::U64), TensorCodec::Int(WordKindData::U64)) => true,
        (TensorCodec::Int(WordKindData::I64), TensorCodec::Int(WordKindData::I64)) => true,
        (TensorCodec::Table(x), TensorCodec::Table(y)) => x.0 == y.0,
        _ => false,
    }
}

impl StepInputForm {
    /// Whether `t` is a whole number of input tokens of this form along its first axis.
    #[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
    pub fn holds(&self, t: TensorRef) -> (r: bool)
        ensures
            r ==> step_inputs_of_form(*self, t),
    {
        if t.shape.len() == 0 || t.shape.len() - 1 != self.shape.len() || !same_codec(
            t.codec,
            self.codec,
        ) {
            return false;
        }
        let mut i: usize = 0;
        while i < self.shape.len()
            invariant
                t.shape@.len() == self.shape@.len() + 1,
                i <= self.shape@.len(),
                forall|j: int| 0 <= j < i ==> t.shape@[j + 1] == self.shape@[j],
            decreases self.shape.len() - i,
        {
            if t.shape[i + 1] != self.shape[i] {
                return false;
            }
            i += 1;
        }
        proof {
            assert(t@.shape.subrange(1, t@.shape.len() as int) =~= nats(self.shape@));
        }
        if t.shape[0] > usize::MAX as u64 {
            return false;
        }
        match (t.shape[0] as usize).checked_mul(self.width) {
            Some(n) => n == t.bytes.len(),
            None => false,
        }
    }
}

} // verus!
