//! The gated activation of Gemma 3: a value times the `tanh` form of GELU, applied to its gate.
#[cfg(verus_keep_ghost)]
use crate::activation::GatedSilu;
use crate::places::{check_number_format, lens_are};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::real::{lemma_root_exists, root};
#[cfg(verus_keep_ghost)]
use coral_math::vector::{lemma_quotient_times, lemma_quotient_zero};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_distrib, lemma_real_mul_comm, lemma_real_mul_nonneg};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, axiom_pi_pos, exp, pi};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- what is acceptable
/// Checks the words of a gated activation: a length of at least 1 and a known format.
fn gate_words(w: &[u64]) -> (r: Option<OpKind>)
    ensures
        r is Some ==> GatedSilu::wf(attr_words(w@)) && r == Some(OpKind::Continuous),
{
    if w.len() == 2 && w[0] >= 1 && check_number_format(w[1]) {
        Some(OpKind::Continuous)
    } else {
        None
    }
}

// ---------------------------------------------------------------- gated-gelu-tanh
/// The argument of `tanh` in the `tanh` form of GELU: `sqrt(2 / pi) * (x + 0.044715 x^3)`.
// verus-lint: allow(no-new-open-spec): the meaning of `gated-gelu-tanh`
pub open spec fn gelu_inner(x: real) -> real {
    root(2, 2real / pi())->Some_0 * (x + 44715real / 1000000real * (x * x * x))
}

/// The root in `gelu_inner` exists.
pub proof fn lemma_gelu_root()
    ensures
        root(2, 2real / pi()) is Some,
{
    axiom_pi_pos();
    let (p, q) = (pi(), 2real / pi());
    lemma_quotient_times(2real, p);
    if q < 0real {
        lemma_real_mul_nonneg(p, -q);
        lemma_real_distrib(p, q, -q);
        lemma_real_mul_comm(p, q);
        assert(q + -q == 0real && p * 0real == 0real);
    }
    lemma_root_exists(q);
}

/// **The Gaussian error linear unit in its `tanh` form**: `x / 2 * (1 + tanh z)` with
/// `z = gelu_inner(x)`, written with the exponential as the same number `x / (1 + exp(-2 z))`. The
/// form with the error function is a different activation.
// verus-lint: allow(no-new-open-spec): the meaning of `gated-gelu-tanh`
pub open spec fn gelu_tanh(x: real) -> real {
    x / (1real + exp(-(2real * gelu_inner(x))))
}

/// The value of `gated-gelu-tanh`.
// verus-lint: allow(no-new-open-spec): the meaning of `gated-gelu-tanh`
pub open spec fn gated_gelu_tanh_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 2) && ins[0][0].len() == w[0] && ins[1][0].len() == w[0] {
        Some(Seq::new(w[0], |i: int| gelu_tanh(ins[0][0][i]) * ins[1][0][i]))
    } else {
        None
    }
}

/// `coral/gated-gelu-tanh`. Words: length, format. Inputs: a gate and a value, each of `length`.
/// The result is the value times the activation `gelu_tanh` of its gate, element by element.
pub struct GatedGeluTanh;

impl Named for GatedGeluTanh {
    open spec fn id() -> Seq<char> {
        "coral/gated-gelu-tanh"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/gated-gelu-tanh"
    }
}

impl OpSpec for GatedGeluTanh {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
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

    fn meaning_exec() -> [u8; 32] {
        [
            0x2b,
            0x64,
            0x84,
            0x72,
            0x7a,
            0x83,
            0x9a,
            0x3c,
            0x21,
            0xeb,
            0x5a,
            0x7c,
            0xec,
            0x4f,
            0xb4,
            0x01,
            0x8f,
            0x53,
            0x68,
            0xb4,
            0xd6,
            0x31,
            0x3c,
            0x0b,
            0x39,
            0x90,
            0x6b,
            0x18,
            0xee,
            0x0f,
            0xd0,
            0xd3,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        GatedSilu::wf(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        gated_gelu_tanh_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 2 {
            return None;
        }
        let want = [Some(w[0]), Some(w[0])];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(want@[1] == Some(lens@[1]));
                assert(gated_gelu_tanh_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            Some(w[0])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        gate_words(w)
    }
}

/// A gate of 0 closes: the activation of 0, times 4, is 0. Without its factor `x` the activation,
/// `(1 + tanh z) / 2`, would be one half there and give 2.
pub proof fn example_gated_gelu_tanh()
    ensures
        GatedGeluTanh::exact(seq![1, 0], seq![seq![seq![0real]], seq![seq![4real]]]) == Some(
            seq![0real],
        ),
{
    reveal(single);
    let ins = seq![seq![seq![0real]], seq![seq![4real]]];
    let e = -(2real * gelu_inner(0real));
    axiom_exp_pos(e);
    lemma_quotient_zero(0real, 1real + exp(e));
    assert(gelu_tanh(0real) == 0real);
    assert(Seq::new(1, |i: int| gelu_tanh(ins[0][0][i]) * ins[1][0][i]) =~= seq![0real]);
}

} // verus!
