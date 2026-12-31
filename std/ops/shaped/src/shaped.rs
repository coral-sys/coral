//! **What Coral requires of an operator, proved once for every operator that
//! computes.** Such an operator is a [`Meaning`]: the length of each input, and a formula for each
//! number of its result. [`ShapedOp`] turns it into the plugin that a library lists. Its class is
//! `Rounded`: how close a kernel's numbers have to be is not part of the meaning.
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, members_have, one_each, unlimited};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// An operator that computes: its words, its shapes and its formula.
pub trait Meaning {
    /// The operator's id.
    spec fn name() -> Seq<char>;

    /// Returns the operator's id.
    fn name_exec() -> (s: &'static str)
        ensures
            s@ == Self::name(),
    ;

    /// The digest of the formula's text, as for [`OpSpec::meaning_exec`].
    fn meaning_exec() -> [u8; 32];

    /// The words describe an instance of the operator.
    spec fn sized(w: Seq<nat>) -> bool;

    /// The length of each input's tensors.
    spec fn takes(w: Seq<nat>) -> Seq<nat>;

    /// Whether the inputs have a permitted number of tensors: one for each step if the input reads
    /// several steps, else one. One tensor for each input is always permitted.
    spec fn counts(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool;

    /// The length of the result.
    spec fn gives(w: Seq<nat>) -> nat;

    /// Number `i` of the result.
    spec fn at(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> real;

    /// The lengths of the inputs and of the result. `None`: the words describe no instance, or a
    /// length does not fit a `u64`.
    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>)
        ensures
            r matches Some(x) ==> {
                &&& Self::sized(attr_words(w@)) && attr_words(x.0@) == Self::takes(attr_words(w@))
                &&& x.1 == Self::gives(attr_words(w@))
            },
    ;

    /// One tensor for each input is always permitted.
    proof fn lemma_one_each(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
        requires
            Self::sized(w) && ins.len() == Self::takes(w).len(),
            forall|i: int| 0 <= i < ins.len() ==> (#[trigger] ins[i]).len() == 1,
        ensures
            Self::counts(w, ins),
    ;
}

/// The operator that `M` describes, as a plugin.
pub struct ShapedOp<M: Meaning>(PhantomData<M>);

impl<M: Meaning> Named for ShapedOp<M> {
    open spec fn id() -> Seq<char> {
        M::name()
    }

    fn id_exec() -> (s: &'static str) {
        M::name_exec()
    }
}

impl<M: Meaning> OpSpec for ShapedOp<M> {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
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
        M::meaning_exec()
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        M::sized(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    /// Defined for inputs that have the lengths given by the words and a permitted number of
    /// tensors.
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if ins.len() == M::takes(w).len() && M::counts(w, ins) && (forall|i: int, m: int|
            0 <= i < ins.len() && 0 <= m < ins[i].len() ==> (#[trigger] ins[i][m]).len()
                == M::takes(w)[i]) {
            Some(Seq::new(M::gives(w), |i: int| M::at(w, ins, i)))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        let (takes, gives) = M::sizes(w)?;
        if !same(takes.as_slice(), lens) {
            return None;
        }
        proof {
            let v = attr_words(w@);
            let ins = Seq::new(
                lens@.len(),
                |i: int| seq![Seq::new(lens@[i] as nat, |j: int| 0real)],
            );
            assert(one_each(ins, lens@)) by {
                reveal(one_each);
            }
            assert(attr_words(lens@).len() == lens@.len());
            M::lemma_one_each(v, ins);
            assert forall|i: int, m: int| 0 <= i < ins.len() && 0 <= m < ins[i].len() implies (
            #[trigger] ins[i][m]).len() == M::takes(v)[i] by {
                assert(attr_words(lens@)[i] == lens@[i] as nat);
            }
            assert(Self::exact(v, ins) matches Some(t) && t.len() == gives);
        }
        Some(gives)
    }

    #[allow(clippy::manual_map, reason = "Verus has no specification for the closure of a map")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        match M::sizes(w) {
            Some(_) => Some(OpKind::Continuous),
            None => None,
        }
    }
}

/// Whether `a` and `b` are the same list. `true` only if they are.
pub(crate) fn same(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    assert(a@ =~= b@);
    true
}

/// `a * b`, or `None` if it does not fit a `u64`.
pub fn product(a: u64, b: u64) -> (r: Option<u64>)
    ensures
        r matches Some(k) ==> k == a * b,
{
    a.checked_mul(b)
}

/// Every input is one tensor.
#[verifier::opaque]
pub open spec fn one_tensor_each(ins: Seq<Seq<Tensor>>) -> bool {
    forall|i: int| 0 <= i < ins.len() ==> (#[trigger] ins[i]).len() == 1
}

} // verus!
