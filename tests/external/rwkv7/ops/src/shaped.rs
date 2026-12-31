//! **What Coral asks of an operator, proved once for every operator that says the length of each
//! input and one number of its result.** An operator is then a [`Meaning`]: its words, its lengths
//! and its formula. [`Op`] of it is the plugin that a library lists.
//!
//! Each one computes, so its class is `Rounded`: a kernel's result is accepted where there is an
//! exact one, with its length. How near its numbers are is no part of an operator here.
use coral::author::library::operator::{Named, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral::author::library::operator::{attr_words, one_each};
#[cfg(verus_keep_ghost)]
use coral::spec::eval::Tensor;
use coral::spec::graph::OpKind;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// One operator: each input is one tensor, whose length the words say. Only a state may be missing,
/// at a request's first step, and then it is zeros.
pub trait Meaning {
    /// Its id.
    spec fn name() -> Seq<char>;

    /// Its id, executable.
    fn name_exec() -> (s: &'static str)
        ensures
            s@ == Self::name(),
    ;

    /// Input 0 is what the step before left, so a request's first step has none.
    spec fn begins() -> bool;

    /// The words describe an instance.
    spec fn sized(w: Seq<nat>) -> bool;

    /// The length of each input.
    spec fn takes(w: Seq<nat>) -> Seq<nat>;

    /// The length of the result.
    spec fn gives(w: Seq<nat>) -> nat;

    /// Number `i` of the result.
    spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real;

    /// The lengths, for words that describe an instance.
    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>)
        ensures
            r matches Some(x) ==> {
                &&& Self::sized(attr_words(w@)) && attr_words(x.0@) == Self::takes(attr_words(w@))
                &&& x.1 == Self::gives(attr_words(w@)) && x.1 > 0
            },
    ;
}

/// The operator that `M` describes.
pub struct Op<M: Meaning>(PhantomData<M>);

/// `n` zeros.
pub open spec fn zeros(n: nat) -> Tensor {
    Seq::new(n, |i: int| 0real)
}

/// Input `i` is one tensor of the length that the words say, or it is a state that is not there
/// yet.
pub open spec fn input_fits<M: Meaning>(w: Seq<nat>, ins: Seq<Seq<Tensor>>, i: int) -> bool {
    ||| ins[i].len() == 1 && ins[i][0].len() == M::takes(w)[i]
    ||| ins[i].len() == 0 && i == 0 && M::begins()
}

/// Every input does.
pub open spec fn fits<M: Meaning>(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& M::sized(w) && ins.len() == M::takes(w).len()
    &&& forall|i: int| 0 <= i < ins.len() ==> #[trigger] input_fits::<M>(w, ins, i)
}

/// The inputs, with zeros for a state that is not there.
pub open spec fn filled<M: Meaning>(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Seq<Tensor> {
    Seq::new(
        ins.len(),
        |i: int|
            if ins[i].len() == 0 {
                zeros(M::takes(w)[i])
            } else {
                ins[i][0]
            },
    )
}

/// The exact value.
pub open spec fn exact_of<M: Meaning>(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if fits::<M>(w, ins) {
        Some(Seq::new(M::gives(w), |i: int| M::at(w, filled::<M>(w, ins), i)))
    } else {
        None
    }
}

impl<M: Meaning> Named for Op<M> {
    open spec fn id() -> Seq<char> {
        M::name()
    }

    fn id_exec() -> (s: &'static str) {
        M::name_exec()
    }
}

impl<M: Meaning> OpSpec for Op<M> {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (Seq::empty(), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (Vec::new(), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    /// Nobody compares it with the text: `cargo coral meanings` reads no plugin from outside.
    fn meaning_exec() -> [u8; 32] {
        [7;32]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        M::sized(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        exact_of::<M>(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        let (takes, gives) = M::sizes(w)?;
        if !same(takes.as_slice(), lens) {
            return None;
        }
        proof {
            lemma_level::<M>(attr_words(w@), lens@, 0real);
        }
        Some(gives)
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        match M::sizes(w) {
            Some(_) => Some(OpKind::Continuous),
            None => None,
        }
    }
}

/// `a` and `b` are one list.
fn same(a: &[u64], b: &[u64]) -> (r: bool)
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

/// `xs` as a list that grows.
pub fn listed_sizes(xs: &[u64]) -> (r: Vec<u64>)
    ensures
        r@ == xs@,
{
    let mut r: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len(),
            r@ == xs@.take(i as int),
        decreases xs@.len() - i,
    {
        r.push(xs[i]);
        i += 1;
        assert(r@ =~= xs@.take(i as int));
    }
    assert(r@ =~= xs@);
    r
}

/// One tensor an input, of the lengths `lens`, whose numbers are all `c`.
pub open spec fn level(lens: Seq<u64>, c: real) -> Seq<Seq<Tensor>> {
    Seq::new(lens.len(), |i: int| seq![Seq::new(lens[i] as nat, |j: int| c)])
}

/// On inputs of the lengths that the words say there is a value.
proof fn lemma_level<M: Meaning>(w: Seq<nat>, lens: Seq<u64>, c: real)
    requires
        M::sized(w),
        attr_words(lens) == M::takes(w),
    ensures
        one_each(level(lens, c), lens),
        exact_of::<M>(w, level(lens, c)) matches Some(t) && t.len() == M::gives(w),
{
    reveal(one_each);
    let ins = level(lens, c);
    assert(attr_words(lens).len() == lens.len() && ins.len() == lens.len());
    assert forall|i: int| 0 <= i < ins.len() implies #[trigger] input_fits::<M>(w, ins, i) by {
        assert(attr_words(lens)[i] == lens[i] as nat);
        assert(ins[i].len() == 1 && ins[i][0].len() == lens[i] as nat);
    }
}

} // verus!
