//! Op families and lists of them. An [`OpSpec`] says what one op family computes; an [`OpList`] is
//! the families a root linked, as the types `()` and `Cons<A, T>`; [`At`] names one family's
//! position in a list, so that a law from any crate can speak of it.
use crate::plugin::list::{Cons, IdList, Named};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use core::marker::PhantomData;
use vstd::prelude::*;

verus! {

/// Machine words as naturals.
// verus-lint: allow(no-new-open-spec): a one-line view of machine words
pub open spec fn attr_words(w: Seq<u64>) -> Seq<nat> {
    w.map_values(|x: u64| x as nat)
}

/// Every member of input `i` has `lens[i]` elements, however many members there are.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn members_have(ins: Seq<Seq<Tensor>>, lens: Seq<u64>) -> bool {
    &&& ins.len() == lens.len()
    &&& forall|i: int, j: int|
        0 <= i < ins.len() && 0 <= j < ins[i].len() ==> (#[trigger] ins[i][j]).len()
            == lens[i] as nat
}

/// One member per input, member `i` of length `lens[i]`: the form of `out_len`'s witness, since a
/// window may have any number of members.
// verus-lint: allow(no-new-open-spec): what a plugin's checked specs mean; plugins and the checks read it as stated
#[verifier::opaque]
pub open spec fn one_each(ins: Seq<Seq<Tensor>>, lens: Seq<u64>) -> bool {
    &&& ins.len() == lens.len()
    &&& forall|i: int|
        0 <= i < ins.len() ==> (#[trigger] ins[i]).len() == 1 && ins[i][0].len() == lens[i] as nat
}

/// What an op asks of the values at one of its inputs. It holds on every device, also on one whose
/// kernel would keep to the rule that the op's kernels are tested by with a larger value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PortBound {
    /// The op takes any value there, and verified startup of a session checks nothing.
    Unlimited,
    /// The op takes only a weight there, with no element above `2^exp` in magnitude. With a larger
    /// one a kernel can miss the rule that it is tested by. Verified startup of a session refuses a
    /// checkpoint whose weight has a larger element.
    AtMost {
        /// No element is above `2^exp` in magnitude.
        exp: u32,
        /// A name for the limit, for example `norm.weight_edge`. No check reads it.
        case: &'static str,
    },
}

/// `n` inputs, each of which takes any value.
// verus-lint: allow(no-new-open-spec): what most ops say of their inputs, which a plugin's proof unfolds
pub open spec fn unlimited(n: nat) -> Seq<PortBound> {
    Seq::new(n, |i: int| PortBound::Unlimited)
}

/// `unlimited`, executable.
pub fn unlimited_exec(n: usize) -> (r: Vec<PortBound>)
    ensures
        r@ == unlimited(n as nat),
{
    let mut r: Vec<PortBound> = Vec::new();
    assert(r@ =~= unlimited(0));
    while r.len() < n
        invariant
            r@.len() <= n,
            r@ == unlimited(r@.len()),
        decreases n - r@.len(),
    {
        r.push(PortBound::Unlimited);
        assert(r@ =~= unlimited(r@.len()));
    }
    r
}

/// What an op says of its input `i`, where `ports` is its [`OpSpec::ports`]; `None` when it says
/// nothing, as of an input it does not have.
// verus-lint: allow(no-new-open-spec): one lookup, part of the meaning of what an op says of its inputs
pub open spec fn bound_at(ports: (Seq<PortBound>, Option<PortBound>), i: nat) -> Option<PortBound> {
    if i < ports.0.len() {
        Some(ports.0[i as int])
    } else {
        ports.1
    }
}

/// `bound_at`, executable.
pub fn bound_at_exec(ports: &(Vec<PortBound>, Option<PortBound>), i: usize) -> (r: Option<
    PortBound,
>)
    ensures
        r == bound_at((ports.0@, ports.1), i as nat),
{
    if i < ports.0.len() {
        Some(ports.0[i])
    } else {
        ports.1
    }
}

/// **What an op accepts beside its exact value** (`acceptable`). An op names its class by hand. An
/// [`OpKind`] does not say it: an op that copies is `Continuous`, as one that rounds is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpClass {
    /// The op moves values and computes none: the exact value is the only acceptable result.
    Exact,
    /// The op chooses: a word, an expert. The op itself says which choices are acceptable
    /// (`OpSpec::decides`).
    Decision,
    /// The op computes, and a kernel rounds: a result of the right length is accepted where the op
    /// has a value. How near a kernel comes to the exact value is tested, and no statement here has
    /// a number for it.
    Rounded,
}

/// **`out` is an acceptable result of the op `A`**, by its class. It is the relation of every op,
/// and no op writes one of its own.
// verus-lint: allow(no-new-open-spec): the meaning of a served result, which every claim about values unfolds
pub open spec fn acceptable<A: OpSpec>(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    match A::class(w) {
        OpClass::Exact => A::exact(w, ins) == Some(out),
        OpClass::Decision => A::decides(w, ins, out),
        OpClass::Rounded => A::exact(w, ins) matches Some(t) && out.len() == t.len(),
    }
}

/// The exact value is accepted.
pub proof fn lemma_exact_acceptable<A: OpSpec>(w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor)
    requires
        A::wf(w),
        A::exact(w, ins) == Some(t),
    ensures
        acceptable::<A>(w, ins, t),
{
    A::lemma_class(w, ins, t);
}

/// A discrete op makes a choice, so where its exact value is defined it is the only acceptable
/// result.
pub proof fn lemma_discrete_acceptable<A: OpSpec>(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor)
    requires
        A::wf(w),
        A::kind(w) is Discrete,
        A::exact(w, ins) is Some,
    ensures
        acceptable::<A>(w, ins, out) <==> A::exact(w, ins) == Some(out),
{
    A::lemma_class(w, ins, out);
}

/// One op family. `w` is the instance's attribute words; an input is one tensor per member of its
/// window.
pub trait OpSpec: Named + Sized {
    /// What the op asks of the values at each input: its first inputs one by one, then each further
    /// one, for an op with as many inputs as its words say (`None`: it has no further input). Every
    /// op says it: there is no default, and verified startup refuses a node with an input of which
    /// its op says nothing. It is no part of the op's meaning: `exact` and `decides` do not read
    /// it. It is no constant of the trait, since a proof does not know the value of one.
    spec fn ports() -> (Seq<PortBound>, Option<PortBound>);

    /// `ports`, executable.
    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>))
        ensures
            r.0@ == Self::ports().0,
            r.1 == Self::ports().1,
    ;

    /// The instance's class.
    spec fn class(w: Seq<nat>) -> OpClass;

    /// `class`, executable; `None` says nothing.
    fn class_exec(w: &[u64]) -> (r: Option<OpClass>)
        ensures
            r matches Some(c) ==> c == Self::class(attr_words(w@)),
    ;

    /// The digest of the text of `exact`, `class`, `decides` and every spec function they call.
    /// `cargo coral meanings` computes it, and a test refuses an op whose text changed while its
    /// digest did not. The oracle (`tools/coral-oracle`) pins the digests that its rules were
    /// written for.
    fn meaning_exec() -> [u8; 32];

    /// The attribute words describe an instance.
    spec fn wf(w: Seq<nat>) -> bool;

    /// The instance's kind.
    spec fn kind(w: Seq<nat>) -> OpKind;

    /// The exact value, `None` where the op is not defined.
    spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor>;

    /// `out` is a choice that the op may make, for an instance of the class `Decision`. No other op
    /// writes it, and nothing reads it there. A choice drawn at random has no exact value, and this
    /// is then the set of results it may give.
    // verus-lint: allow(no-new-open-spec): what an op that does not choose says
    open spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        false
    }

    /// An op of the class `Decision` is discrete, and a discrete op never rounds. Where an op that
    /// chooses has an exact value it may choose no other.
    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor)
        requires
            Self::wf(w),
        ensures
            Self::class(w) is Decision ==> Self::kind(w) is Discrete,
            Self::kind(w) is Discrete ==> !(Self::class(w) is Rounded),
            Self::class(w) is Decision && Self::exact(w, ins) is Some ==> (Self::decides(
                w,
                ins,
                out,
            ) <==> Self::exact(w, ins) == Some(out)),
    ;

    /// The length of every exact result on inputs whose members have the lengths `lens`; `None`
    /// when the op has no rule for them. It holds for any number of members, since a window's size
    /// varies from step to step. Where it gives a length, some input of those lengths, one member
    /// each (`one_each`), has a result of it: an op that ignores `lens` cannot accept a width it
    /// has no value for. A random draw has no exact value: its witness is a choice it may make.
    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>)
        ensures
            n matches Some(k) ==> forall|ins: Seq<Seq<Tensor>>|
                members_have(ins, lens@) && #[trigger] Self::exact(attr_words(w@), ins) is Some
                    ==> Self::exact(attr_words(w@), ins)->0.len() == k,
            n matches Some(k) ==> exists|ins: Seq<Seq<Tensor>>| #[trigger]
                one_each(ins, lens@) && {
                    ||| Self::exact(attr_words(w@), ins) matches Some(t) && t.len() == k
                    ||| Self::exact(attr_words(w@), ins) is None && Self::kind(
                        attr_words(w@),
                    ) is Discrete && Self::class(attr_words(w@)) is Decision && exists|t: Tensor|
                     #[trigger]
                        Self::decides(attr_words(w@), ins, t) && t.len() == k
                },
    ;

    /// Whether an instance of the class `Rounded` may hand its input on unchanged. An op that says
    /// nothing may. One that says it does not is held to that by a test, on fixed numbers and for
    /// every registered operator of the plans (`tests/plans/tests/rounded_rows.rs`). Nothing else
    /// reads it, and nothing reads it of the other classes.
    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        true
    }

    /// The instance's kind, or `None` when the words are refused.
    fn check(w: &[u64]) -> (r: Option<OpKind>)
        ensures
            r is Some ==> Self::wf(attr_words(w@)) && r == Some(Self::kind(attr_words(w@))),
    ;
}

/// The op families a root links: `()` and `Cons<A, T>`. Entry 0 is `A`; entry `i + 1` is `T`'s
/// entry `i`.
pub trait OpList: IdList {
    /// Entry `i`'s `wf`; false outside the list.
    spec fn wf_at(i: int, w: Seq<nat>) -> bool;

    /// Entry `i`'s kind.
    spec fn kind_at(i: int, w: Seq<nat>) -> OpKind;

    /// Entry `i`'s exact value; `None` outside the list.
    spec fn exact_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor>;

    /// What entry `i` accepts (`acceptable`); false outside the list.
    spec fn rel_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool;

    /// Entry `i`'s `ports`; `None` outside the list.
    spec fn ports_at(i: int) -> Option<(Seq<PortBound>, Option<PortBound>)>;

    /// `ports_at`, executable.
    fn ports_at_exec(i: usize) -> (r: (Vec<PortBound>, Option<PortBound>))
        requires
            i < Self::len(),
        ensures
            Self::ports_at(i as int) == Some((r.0@, r.1)),
    ;

    /// Entry `i`'s class; `Decision`, which nothing widens, outside the list.
    spec fn class_at(i: int, w: Seq<nat>) -> OpClass;

    /// `class_at`, executable; `None` says nothing.
    fn class_at_exec(i: usize, w: &[u64]) -> (r: Option<OpClass>)
        requires
            i < Self::len(),
        ensures
            r matches Some(c) ==> c == Self::class_at(i as int, attr_words(w@)),
    ;

    /// Entry `i`'s meaning digest.
    fn meaning_at_exec(i: usize) -> [u8; 32]
        requires
            i < Self::len(),
    ;

    /// Entry `i`'s `out_len`.
    fn out_len_at(i: usize, w: &[u64], lens: &[u64]) -> (n: Option<u64>)
        requires
            i < Self::len(),
        ensures
            n matches Some(k) ==> forall|ins: Seq<Seq<Tensor>>|
                members_have(ins, lens@) && #[trigger] Self::exact_at(
                    i as int,
                    attr_words(w@),
                    ins,
                ) is Some ==> Self::exact_at(i as int, attr_words(w@), ins)->0.len() == k,
            n matches Some(k) ==> exists|ins: Seq<Seq<Tensor>>| #[trigger]
                one_each(ins, lens@) && {
                    ||| Self::exact_at(i as int, attr_words(w@), ins) matches Some(t) && t.len()
                        == k
                    ||| Self::exact_at(i as int, attr_words(w@), ins) is None && Self::kind_at(
                        i as int,
                        attr_words(w@),
                    ) is Discrete && exists|t: Tensor| #[trigger]
                        Self::rel_at(i as int, attr_words(w@), ins, t) && t.len() == k
                },
    ;

    /// Entry `i`'s `check`.
    fn check_at(i: usize, w: &[u64]) -> (r: Option<OpKind>)
        requires
            i < Self::len(),
        ensures
            r is Some ==> Self::wf_at(i as int, attr_words(w@)) && r == Some(
                Self::kind_at(i as int, attr_words(w@)),
            ),
    ;

    /// Entry `i`'s `may_hand_on`.
    fn may_hand_on_at(i: usize, w: &[u64]) -> (r: bool)
        requires
            i < Self::len(),
    ;

    /// Entry `i` accepts its exact value (`lemma_exact_acceptable`).
    proof fn lemma_exact_rel_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor)
        requires
            Self::wf_at(i, w),
            Self::exact_at(i, w, ins) == Some(t),
        ensures
            Self::rel_at(i, w, ins, t),
    ;

    /// `lemma_discrete_acceptable` of entry `i`.
    proof fn lemma_discrete_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor)
        requires
            Self::wf_at(i, w),
            Self::kind_at(i, w) is Discrete,
            Self::exact_at(i, w, ins) is Some,
        ensures
            Self::rel_at(i, w, ins, out) <==> Self::exact_at(i, w, ins) == Some(out),
    ;

    /// Entry `i` accepts what its class says.
    proof fn lemma_class_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor)
        requires
            Self::wf_at(i, w),
        ensures
            Self::class_at(i, w) is Exact ==> (Self::rel_at(i, w, ins, out) <==> Self::exact_at(
                i,
                w,
                ins,
            ) == Some(out)),
            Self::class_at(i, w) is Rounded ==> (Self::rel_at(i, w, ins, out) <==> (Self::exact_at(
                i,
                w,
                ins,
            ) matches Some(t) && out.len() == t.len())),
            Self::class_at(i, w) is Decision ==> Self::kind_at(i, w) is Discrete,
            Self::kind_at(i, w) is Discrete ==> !(Self::class_at(i, w) is Rounded),
    ;
}

impl OpList for () {
    open spec fn wf_at(i: int, w: Seq<nat>) -> bool {
        false
    }

    open spec fn kind_at(i: int, w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        None
    }

    open spec fn rel_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        false
    }

    open spec fn ports_at(i: int) -> Option<(Seq<PortBound>, Option<PortBound>)> {
        None
    }

    fn ports_at_exec(i: usize) -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (Vec::new(), None)
    }

    open spec fn class_at(i: int, w: Seq<nat>) -> OpClass {
        OpClass::Decision
    }

    fn class_at_exec(i: usize, w: &[u64]) -> (r: Option<OpClass>) {
        None
    }

    fn meaning_at_exec(i: usize) -> [u8; 32] {
        [0;32]
    }

    fn out_len_at(i: usize, w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        None
    }

    fn check_at(i: usize, w: &[u64]) -> (r: Option<OpKind>) {
        None
    }

    fn may_hand_on_at(i: usize, w: &[u64]) -> (r: bool) {
        true
    }

    proof fn lemma_exact_rel_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor) {
    }

    proof fn lemma_discrete_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    proof fn lemma_class_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }
}

/// `out_len`'s witness for `A` is the witness for entry 0 of `Cons<A, T>`.
proof fn lemma_head_witness<A: OpSpec, T: OpList>(w: Seq<nat>, lens: Seq<u64>, k: u64)
    requires
        exists|ins: Seq<Seq<Tensor>>| #[trigger]
            one_each(ins, lens) && {
                ||| A::exact(w, ins) matches Some(t) && t.len() == k
                ||| A::exact(w, ins) is None && A::kind(w) is Discrete && A::class(w) is Decision
                    && exists|t: Tensor| #[trigger] A::decides(w, ins, t) && t.len() == k
            },
    ensures
        exists|ins: Seq<Seq<Tensor>>| #[trigger]
            one_each(ins, lens) && {
                ||| <Cons<A, T> as OpList>::exact_at(0, w, ins) matches Some(t) && t.len() == k
                ||| <Cons<A, T> as OpList>::exact_at(0, w, ins) is None && <Cons<
                    A,
                    T,
                > as OpList>::kind_at(0, w) is Discrete && exists|t: Tensor| #[trigger]
                    <Cons<A, T> as OpList>::rel_at(0, w, ins, t) && t.len() == k
            },
{
    let ins = choose|ins: Seq<Seq<Tensor>>| #[trigger]
        one_each(ins, lens) && {
            ||| A::exact(w, ins) matches Some(t) && t.len() == k
            ||| A::exact(w, ins) is None && A::kind(w) is Discrete && A::class(w) is Decision
                && exists|t: Tensor| #[trigger] A::decides(w, ins, t) && t.len() == k
        };
    if A::exact(w, ins) is None {
        let t = choose|t: Tensor| #[trigger] A::decides(w, ins, t) && t.len() == k;
        assert(<Cons<A, T> as OpList>::rel_at(0, w, ins, t));
    }
    assert(one_each(ins, lens));
}

/// `out_len_at`'s witness for `T`'s entry `i - 1` is the witness for entry `i` of `Cons<A, T>`.
proof fn lemma_tail_witness<A: OpSpec, T: OpList>(i: int, w: Seq<nat>, lens: Seq<u64>, k: u64)
    requires
        i > 0,
        exists|ins: Seq<Seq<Tensor>>| #[trigger]
            one_each(ins, lens) && {
                ||| T::exact_at(i - 1, w, ins) matches Some(t) && t.len() == k
                ||| T::exact_at(i - 1, w, ins) is None && T::kind_at(i - 1, w) is Discrete
                    && exists|t: Tensor| #[trigger] T::rel_at(i - 1, w, ins, t) && t.len() == k
            },
    ensures
        exists|ins: Seq<Seq<Tensor>>| #[trigger]
            one_each(ins, lens) && {
                ||| <Cons<A, T> as OpList>::exact_at(i, w, ins) matches Some(t) && t.len() == k
                ||| <Cons<A, T> as OpList>::exact_at(i, w, ins) is None && <Cons<
                    A,
                    T,
                > as OpList>::kind_at(i, w) is Discrete && exists|t: Tensor| #[trigger]
                    <Cons<A, T> as OpList>::rel_at(i, w, ins, t) && t.len() == k
            },
{
    let ins = choose|ins: Seq<Seq<Tensor>>| #[trigger]
        one_each(ins, lens) && {
            ||| T::exact_at(i - 1, w, ins) matches Some(t) && t.len() == k
            ||| T::exact_at(i - 1, w, ins) is None && T::kind_at(i - 1, w) is Discrete && exists|
                t: Tensor,
            | #[trigger]
                T::rel_at(i - 1, w, ins, t) && t.len() == k
        };
    if T::exact_at(i - 1, w, ins) is None {
        let t = choose|t: Tensor| #[trigger] T::rel_at(i - 1, w, ins, t) && t.len() == k;
        assert(<Cons<A, T> as OpList>::rel_at(i, w, ins, t));
    }
    assert(one_each(ins, lens));
}

impl<A: OpSpec, T: OpList> OpList for Cons<A, T> {
    open spec fn wf_at(i: int, w: Seq<nat>) -> bool {
        if i == 0 {
            A::wf(w)
        } else {
            T::wf_at(i - 1, w)
        }
    }

    open spec fn kind_at(i: int, w: Seq<nat>) -> OpKind {
        if i == 0 {
            A::kind(w)
        } else {
            T::kind_at(i - 1, w)
        }
    }

    open spec fn exact_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if i == 0 {
            A::exact(w, ins)
        } else {
            T::exact_at(i - 1, w, ins)
        }
    }

    open spec fn rel_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        if i == 0 {
            acceptable::<A>(w, ins, out)
        } else {
            T::rel_at(i - 1, w, ins, out)
        }
    }

    open spec fn ports_at(i: int) -> Option<(Seq<PortBound>, Option<PortBound>)> {
        if i == 0 {
            Some(A::ports())
        } else {
            T::ports_at(i - 1)
        }
    }

    fn ports_at_exec(i: usize) -> (r: (Vec<PortBound>, Option<PortBound>)) {
        if i == 0 {
            A::ports_exec()
        } else {
            T::ports_at_exec(i - 1)
        }
    }

    open spec fn class_at(i: int, w: Seq<nat>) -> OpClass {
        if i == 0 {
            A::class(w)
        } else {
            T::class_at(i - 1, w)
        }
    }

    fn class_at_exec(i: usize, w: &[u64]) -> (r: Option<OpClass>) {
        if i == 0 {
            A::class_exec(w)
        } else {
            T::class_at_exec(i - 1, w)
        }
    }

    fn meaning_at_exec(i: usize) -> [u8; 32] {
        if i == 0 {
            A::meaning_exec()
        } else {
            T::meaning_at_exec(i - 1)
        }
    }

    fn out_len_at(i: usize, w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if i == 0 {
            let n = A::out_len(w, lens);
            assert(forall|ins: Seq<Seq<Tensor>>| #[trigger]
                Self::exact_at(i as int, attr_words(w@), ins) == A::exact(attr_words(w@), ins));
            proof {
                if let Some(k) = n {
                    lemma_head_witness::<A, T>(attr_words(w@), lens@, k);
                }
            }
            n
        } else {
            let n = T::out_len_at(i - 1, w, lens);
            assert(forall|ins: Seq<Seq<Tensor>>| #[trigger]
                Self::exact_at(i as int, attr_words(w@), ins) == T::exact_at(
                    i - 1,
                    attr_words(w@),
                    ins,
                ));
            proof {
                if let Some(k) = n {
                    lemma_tail_witness::<A, T>(i as int, attr_words(w@), lens@, k);
                }
            }
            n
        }
    }

    fn check_at(i: usize, w: &[u64]) -> (r: Option<OpKind>) {
        if i == 0 {
            A::check(w)
        } else {
            T::check_at(i - 1, w)
        }
    }

    fn may_hand_on_at(i: usize, w: &[u64]) -> (r: bool) {
        if i == 0 {
            A::may_hand_on(w)
        } else {
            T::may_hand_on_at(i - 1, w)
        }
    }

    proof fn lemma_exact_rel_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor) {
        if i == 0 {
            lemma_exact_acceptable::<A>(w, ins, t);
        } else {
            T::lemma_exact_rel_at(i - 1, w, ins, t);
        }
    }

    proof fn lemma_discrete_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
        if i == 0 {
            lemma_discrete_acceptable::<A>(w, ins, out);
        } else {
            T::lemma_discrete_at(i - 1, w, ins, out);
        }
    }

    proof fn lemma_class_at(i: int, w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
        if i == 0 {
            A::lemma_class(w, ins, out);
        } else {
            T::lemma_class_at(i - 1, w, ins, out);
        }
    }
}

/// Position 0 of a list.
pub struct Pos0;

/// One position further than `I`.
pub struct There<I>(PhantomData<I>);

/// Op family `A` is at position `I` of this list. The position is a type, so the two
/// implementations never overlap, and a root that names a wrong position does not compile.
pub trait At<A: OpSpec, I>: OpList {
    /// The position as a number.
    spec fn pos() -> nat;

    /// The entry at `pos()` is `A`: its id, and its whole meaning.
    proof fn lemma_at()
        ensures
            Self::pos() < Self::len(),
            Self::id_at(Self::pos() as int) == A::id(),
            forall|w: Seq<nat>| #[trigger] Self::wf_at(Self::pos() as int, w) == A::wf(w),
            forall|w: Seq<nat>| #[trigger] Self::kind_at(Self::pos() as int, w) == A::kind(w),
            forall|w: Seq<nat>| #[trigger] Self::class_at(Self::pos() as int, w) == A::class(w),
            forall|w: Seq<nat>, ins: Seq<Seq<Tensor>>| #[trigger]
                Self::exact_at(Self::pos() as int, w, ins) == A::exact(w, ins),
            forall|w: Seq<nat>, ins: Seq<Seq<Tensor>>, t: Tensor| #[trigger]
                Self::rel_at(Self::pos() as int, w, ins, t) == acceptable::<A>(w, ins, t),
    ;
}

impl<A: OpSpec, T: OpList> At<A, Pos0> for Cons<A, T> {
    open spec fn pos() -> nat {
        0
    }

    proof fn lemma_at() {
    }
}

impl<A: OpSpec, B: OpSpec, T: At<A, I>, I> At<A, There<I>> for Cons<B, T> {
    open spec fn pos() -> nat {
        1 + T::pos()
    }

    proof fn lemma_at() {
        T::lemma_at();
    }
}

/// **The list that `Self` stands for holds the operator `A`**, at the position `Place`.
/// [`operators!`](crate::operators) writes these facts beside the list, one an operator, so nobody
/// counts. Nothing rests on them alone: a law or a rule asks its list for `At<A, PlaceIn<H, A>>`
/// too, and a place that is not `A`'s does not compile.
#[diagnostic::on_unimplemented(message = "the list of operators of `{Self}` does not hold `{A}`")]
pub trait Holds<A> {
    /// The position.
    type Place;
}

} // verus!
/// For [`operators!`](crate::operators), so that a crate that calls it needs no `vstd` of its own.
pub use vstd::prelude::verus;

/// Where the list that `H` stands for holds the operator `A`.
pub type PlaceIn<H, A> = <H as Holds<A>>::Place;

/// A list of operators, and a type that stands for it and finds each of them by its type
/// ([`Holds`]). A law or a rule takes that type, so a new operator is one more line here, at any
/// place.
///
/// Both come from the one text between the brackets, and the macro takes no other, so a list and a
/// type that differ cannot be written with it. An `impl` of [`Holds`] by hand proves nothing: where
/// it names another place than the operator's, the law's `At` does not compile.
///
/// An operator that a law names and the list lacks does not compile:
///
/// ```compile_fail,E0277
/// # use coral_graph_ir::plugin::op::Holds;
/// struct Sum;
/// struct Product;
/// coral_graph_ir::operators! {
///     type Ops = [Sum];
///     struct Held;
/// }
/// fn needs<H: Holds<Product>>() {}
/// needs::<Held>();
/// ```
///
/// Nor does a list with one operator twice:
///
/// ```compile_fail,E0119
/// struct Sum;
/// struct Product;
/// coral_graph_ir::operators! {
///     type Ops = [Sum, Product, Sum];
///     struct Held;
/// }
/// ```
///
/// Both compile without that fault:
///
/// ```
/// # use coral_graph_ir::plugin::op::Holds;
/// struct Sum;
/// struct Product;
/// coral_graph_ir::operators! {
///     type Ops = [Sum, Product];
///     struct Held;
/// }
/// fn needs<H: Holds<Product>>() {}
/// needs::<Held>();
/// ```
#[macro_export]
macro_rules! operators {
    ($(#[$list:meta])* $lv:vis type $ops:ident = [$($op:ty),+ $(,)?]; $(#[$places:meta])* $hv:vis struct $held:ident;) => {
        $(#[$list])*
        $lv type $ops = $crate::list![$($op),+];
        $crate::plugin::op::verus! {
            $(#[$places])*
            $hv struct $held;
        }
$crate::operators!(@places $held, $crate::plugin::op::Pos0, $($op),+);
    };
    (@places $held:ident, $at:ty, $op:ty $(, $rest:ty)*) => {
        $crate::plugin::op::verus! {
            impl $crate::plugin::op::Holds<$op> for $held {
                type Place = $at;
            }
        }
$crate::operators!(@places $held, $crate::plugin::op::There<$at> $(, $rest)*);
    };
    (@places $held:ident, $at:ty) => {};
}
