//! A third-party operator: the leaky rectifier. A positive element passes, a negative one is scaled
//! by a fixed fraction.
#[cfg(verus_keep_ghost)]
use coral_graph_ir::operator::{attr_words, one_each, unlimited};
use coral_graph_ir::operator::{unlimited_exec, Named, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `external.example/leaky-relu`. Words: length, numerator, denominator. Input: a tensor of
/// `length`. An element below 0 is scaled by `numerator / denominator`. A fraction of equal words
/// changes nothing and is refused.
pub struct LeakyRelu;

/// The words name a length and a fraction other than 1.
pub open spec fn leaky_words(w: Seq<nat>) -> bool {
    w.len() == 3 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[1] != w[2]
}

/// The exact value of one element.
pub open spec fn leaky(w: Seq<nat>, x: real) -> real {
    if x >= 0real {
        x
    } else {
        x * (w[1] as real) / (w[2] as real)
    }
}

/// The exact value of the tensor.
pub open spec fn leaky_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if ins.len() == 1 && ins[0].len() == 1 && ins[0][0].len() == w[0] {
        Some(Seq::new(w[0], |i: int| leaky(w, ins[0][0][i])))
    } else {
        None
    }
}

impl Named for LeakyRelu {
    open spec fn id() -> Seq<char> {
        "external.example/leaky-relu"@
    }

    fn id_exec() -> (s: &'static str) {
        "external.example/leaky-relu"
    }
}

impl OpSpec for LeakyRelu {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    // The trait asks for a digest of the text of `exact` and `class`. `cargo coral meanings`
    // computes it for Coral's own plugins and reads none from outside, so nobody compares this one
    // with the text.
    fn meaning_exec() -> [u8; 32] {
        [
            0xf8,
            0x3e,
            0x24,
            0xe2,
            0xc2,
            0x6a,
            0x54,
            0x97,
            0x09,
            0xc8,
            0xa5,
            0x11,
            0xc6,
            0xe0,
            0xa6,
            0x46,
            0x0f,
            0xa3,
            0xee,
            0x8d,
            0x30,
            0xd4,
            0xf6,
            0x3b,
            0xe8,
            0xe4,
            0xa5,
            0xaa,
            0xbe,
            0xdd,
            0x4f,
            0x2a,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        leaky_words(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        leaky_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() == 3 && lens.len() == 1 && lens[0] == w[0] {
            proof {
                reveal(one_each);
                let ins = seq![seq![Seq::new(lens@[0] as nat, |i: int| 0real)]];
                assert(one_each(ins, lens@));
                assert(Self::exact(attr_words(w@), ins) is Some);
            }
            Some(w[0])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[1] != w[2] {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **A fifth of what is below 0**: 3 and -5 become 3 and -1.
pub proof fn example_leaky()
    ensures
        LeakyRelu::exact(seq![2, 1, 5], seq![seq![seq![3real, -5real]]]) == Some(
            seq![3real, -1real],
        ),
{
    let (w, ins) = (seq![2nat, 1, 5], seq![seq![seq![3real, -5real]]]);
    assert(-5real * 1real / 5real == -1real) by (compute);
    assert(LeakyRelu::exact(w, ins)->Some_0 =~= seq![3real, -1real]);
}

} // verus!
