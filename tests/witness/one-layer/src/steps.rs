//! **Whether each operator of a contract has a value over what it takes in**, asked of the plan's
//! data (`check_step`): of ports, and of the values of the operators before it. And whether each
//! output can say what it stores (`check_says`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::check::*;
use super::formats::*;
use super::lengths::*;
use super::met::*;
use super::operators::*;
use super::tables::*;
use super::values::*;
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::*;
use coral_op_dense::activation::GatedSilu;
use coral_op_dense::attention::Attend;
use coral_op_dense::attention_scaled::AttendScaled;
use coral_op_dense::copy::{Lookup, RepeatSlice};
use coral_op_dense::gated::GatedGeluTanh;
use coral_op_dense::linear::{Add, Matmul};
use coral_op_dense::norm::RmsNorm;
use coral_op_dense::norm_plus_one::RmsNormPlusOne;
use coral_op_dense::rotate::Rotate;
use coral_op_dense::sample::Sample;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::OpId;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What an operator takes in
/// `y` is what is known of operand `o`, by the ports `seen` and the earlier values `xs`, but for
/// its `like`.
spec fn operand_right(o: Operand, seen: Seq<PortSeen>, xs: Seq<OpSeen>, y: PortSeen) -> bool {
    match o {
        Operand::Input(p) => p < seen.len() && y.len == seen[p as int].len && y.one
            == seen[p as int].one && y.whole == seen[p as int].whole && y.natural
            == seen[p as int].natural,
        Operand::Body(c) => c < xs.len() && y.len == xs[c as int].len && y.one && !y.whole
            && !y.natural,
        Operand::Carry { .. } => false,
    }
}

/// Two operands are ports with as many members, by the same count.
spec fn alike(a: Operand, b: Operand, seen: Seq<PortSeen>) -> bool {
    match (a, b) {
        (Operand::Input(p), Operand::Input(q)) => p < seen.len() && q < seen.len()
            && seen[p as int].like == seen[q as int].like && seen[p as int].like < seen.len(),
        _ => false,
    }
}

/// `ys` is what is known of the operands `os`.
spec fn operands_right(
    os: Seq<Operand>,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    ys: Seq<PortSeen>,
) -> bool {
    &&& ys.len() == os.len()
    &&& forall|a: int|
        0 <= a < os.len() ==> operand_right(os[a], seen, xs, #[trigger] ys[a]) && (ys[a].like
            < os.len() ==> alike(os[ys[a].like as int], os[a], seen))
}

/// Then an operator's inputs are so.
proof fn lemma_operands(
    k: KernelContract,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    ys: Seq<PortSeen>,
    b: int,
    ins: Seq<Seq<Tensor>>,
    vs: Seq<Tensor>,
)
    requires
        operands_right(k.body[b].args, seen, xs, ys) && xs.len() == b,
        as_seen(ins, seen) && values_known(ins, vs, xs, b),
    ensures
        as_seen(args_of(k, ins, vs, b), ys),
{
    let (os, us) = (k.body[b].args, args_of(k, ins, vs, b));
    assert forall|a: int| 0 <= a < ys.len() implies {
        let x = #[trigger] us[a];
        &&& x.len() >= 1 && (ys[a].one ==> x.len() == 1)
        &&& ys[a].like < ys.len() ==> x.len() == us[ys[a].like as int].len()
        &&& forall|j: int| 0 <= j < x.len() ==> (#[trigger] x[j]).len() == ys[a].len
        &&& ys[a].whole ==> forall|j: int, e: int|
            0 <= j < x.len() && 0 <= e < x[j].len() ==> #[trigger] x[j][e]
                == x[j][e].floor() as real
        &&& ys[a].natural ==> forall|j: int, e: int|
            0 <= j < x.len() && 0 <= e < x[j].len() ==> #[trigger] x[j][e] >= 0real
    } by {
        assert(operand_right(os[a], seen, xs, ys[a]));
        assert(us[a] == given(ins, vs, os[a]));
        match os[a] {
            Operand::Input(p) => {
                assert(us[a] == ins[p as int]);
                if ys[a].like < ys.len() {
                    let r = ys[a].like as int;
                    assert(alike(os[r], os[a], seen));
                    assert(us[r] == ins[os[r]->Input_0 as int]);
                }
            },
            Operand::Body(c) => {
                assert(vs[c as int].len() == xs[c as int].len);
                assert(us[a] == seq![vs[c as int]]);
            },
            Operand::Carry { .. } => {},
        }
    }
}

/// The first operand that is a port with as many members as operand `a`; none for a value of the
/// body.
fn like_operand(os: &Vec<OperandData>, seen: &Vec<PortSeen>, a: usize) -> (x: usize)
    requires
        a < os@.len(),
    ensures
        x < os@.len() ==> alike(os@[x as int].den(), os@[a as int].den(), seen@),
{
    let OperandData::Input(p) = &os[a] else {
        return os.len();
    };
    let p = *p;
    if p >= seen.len() as u64 || seen[p as usize].like >= seen.len() {
        return os.len();
    }
    let mut x: usize = 0;
    while x < a
        invariant
            x <= a < os@.len() && p < seen@.len() && os@[a as int] == OperandData::Input(p),
            seen@[p as int].like < seen@.len(),
        decreases a - x,
    {
        if let OperandData::Input(q) = &os[x] {
            if *q < seen.len() as u64 && seen[*q as usize].like == seen[p as usize].like {
                return x;
            }
        }
        x += 1;
    }
    a
}

/// What is known of operator `b`'s operands.
fn see_operands(k: &ContractData, seen: &Vec<PortSeen>, xs: &Vec<OpSeen>, b: usize) -> (ys: Option<
    Vec<PortSeen>,
>)
    requires
        b < k.body@.len(),
    ensures
        ys matches Some(v) ==> operands_right(k.den().body[b as int].args, seen@, xs@, v@),
{
    let os = &k.body[b].args;
    let mut ys: Vec<PortSeen> = Vec::new();
    let mut a: usize = 0;
    while a < os.len()
        invariant
            a <= os@.len() && ys@.len() == a,
            forall|x: int|
                0 <= x < a ==> operand_right(os@[x].den(), seen@, xs@, #[trigger] ys@[x]) && (
                ys@[x].like < os@.len() ==> alike(
                    os@[ys@[x].like as int].den(),
                    os@[x].den(),
                    seen@,
                )),
        decreases os@.len() - a,
    {
        let like = like_operand(os, seen, a);
        let y = match &os[a] {
            OperandData::Input(p) => {
                if *p >= seen.len() as u64 {
                    return None;
                }
                let s = &seen[*p as usize];
                PortSeen { len: s.len, one: s.one, like, whole: s.whole, natural: s.natural }
            },
            OperandData::Body(c) => {
                if *c >= xs.len() as u64 {
                    return None;
                }
                PortSeen { len: xs[*c as usize].len, one: true, like, whole: false, natural: false }
            },
            OperandData::Carry { .. } => return None,
        };
        ys.push(y);
        a += 1;
    }
    proof {
        reveal(ContractData::den);
        assert(k.den().body[b as int] == k.body@[b as int].den());
    }
    Some(ys)
}

// ---------------------------------------------------------------- One operator
/// Where the numbers of an operator's value come from: by its class, and for an exact one by the
/// operand `o` that it takes them from.
spec fn numbers_from(o: Operand, xs: Seq<OpSeen>, c: OpClass, w: Seq<nat>, n: NumbersFrom) -> bool {
    match c {
        OpClass::Rounded => n == NumbersFrom::Zeros,
        OpClass::Decision => n matches NumbersFrom::Words(top) && top == w[0],
        OpClass::Exact => match o {
            Operand::Input(p) => p <= u64::MAX && n == NumbersFrom::Port(p as u64),
            Operand::Body(c) => c < xs.len() && n == xs[c as int].numbers && !(n is Words),
            Operand::Carry { .. } => false,
        },
    }
}

/// Then they are known.
proof fn lemma_numbers_from(
    o: Operand,
    ins: Seq<Seq<Tensor>>,
    vs: Seq<Tensor>,
    xs: Seq<OpSeen>,
    c: OpClass,
    w: Seq<nat>,
    n: NumbersFrom,
    t: Tensor,
)
    requires
        numbers_from(o, xs, c, w, n) && values_known(ins, vs, xs, xs.len() as int),
        numbers_known(c, w, given(ins, vs, o)[0], t),
    ensures
        known(n, ins, t),
{
    assert forall|e: int| 0 <= e < t.len() implies {
        let v = #[trigger] t[e];
        match n {
            NumbersFrom::Zeros => v == 0real,
            NumbersFrom::Port(p) => v == 0real || stands_in(ins[p as int][0], v),
            NumbersFrom::Words(top) => whole_word(v) && v.floor() < top,
        }
    } by {
        let v = t[e];
        if c is Exact {
            if let Operand::Body(d) = o {
                let from = vs[d as int];
                assert(given(ins, vs, o)[0] == from);
                assert(known(xs[d as int].numbers, ins, from));
                if v != 0real {
                    let j = choose|j: int| 0 <= j < from.len() && #[trigger] from[j] == v;
                    assert(from[j] == v);
                }
            }
        }
    }
}

/// An operator of family `A` over operands that fit it has a value.
proof fn lemma_family_gives<A: HasResult>(
    sem: Sem,
    k: KernelContract,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    ys: Seq<PortSeen>,
    w: Seq<nat>,
    x: OpSeen,
)
    requires
        operator_is::<A>(sem, k.body[xs.len() as int].op, w) && A::wf(w),
        forall|ins: Seq<Seq<Tensor>>| #[trigger] as_seen(ins, ys) ==> A::takes(w, ins),
        operands_right(k.body[xs.len() as int].args, seen, xs, ys),
        x.len == A::gives(w) && 0 <= A::from() < ys.len(),
        numbers_from(k.body[xs.len() as int].args[A::from()], xs, A::class(w), w, x.numbers),
    ensures
        step_gives(sem, k, seen, xs, xs.len() as int, x),
{
    let b = xs.len() as int;
    assert forall|ins: Seq<Seq<Tensor>>, vs: Seq<Tensor>|
        as_seen(ins, seen) && #[trigger] values_known(ins, vs, xs, b) implies exists|t: Tensor|
     #[trigger]
        step_right(sem, k, ins, vs, b, x, t) by {
        let us = args_of(k, ins, vs, b);
        lemma_operands(k, seen, xs, ys, b, ins, vs);
        let t = A::lemma_has_result(w, us);
        let o = k.body[b].args[A::from()];
        assert(us[A::from()] == given(ins, vs, o));
        lemma_numbers_from(o, ins, vs, xs, A::class(w), w, x.numbers, t);
        assert((sem.policy.rel)(k.body[b].op, us, t)) by {
            reveal(operator_is);
        }
        assert(step_right(sem, k, ins, vs, b, x, t));
    }
    reveal(step_gives);
}

/// What is known of operator `xs@.len()`'s value, if it is `A` over operands whose lengths fit it.
fn check_family<O: At<A, I>, A: Fits, I>(
    k: &ContractData,
    ops: &Vec<RegisteredSpec>,
    Ghost(sem): Ghost<Sem>,
    Ghost(seen): Ghost<Seq<PortSeen>>,
    xs: &Vec<OpSeen>,
    ys: &Vec<PortSeen>,
) -> (r: Option<OpSeen>)
    requires
        xs@.len() < k.body@.len() && ids_distinct::<O>(),
        sem.policy == operator_semantics_of::<O>(ops@),
        operands_right(k.den().body[xs@.len() as int].args, seen, xs@, ys@),
    ensures
        r matches Some(x) ==> step_gives(sem, k.den(), seen, xs@, xs@.len() as int, x)
            && k.den().body[xs@.len() as int].len == const_affine(x.len as int),
{
    let s = &k.body[xs.len()];
    if s.op >= ops.len() as u64 || !row_is::<O, A, I>(ops, s.op) {
        return None;
    }
    let w = ops[s.op as usize].attributes.as_slice();
    if !A::fits(w, ys.as_slice()) {
        return None;
    }
    let (Some(len), Some(c)) = (A::result_len(w), A::class_exec(w)) else {
        return None;
    };
    let from = A::from_port();
    if from >= s.args.len() || !check_const(&s.len, len) {
        return None;
    }
    if w.is_empty() {
        return None;
    }
    let numbers = match c {
        OpClass::Rounded => NumbersFrom::Zeros,
        OpClass::Decision => NumbersFrom::Words(w[0]),
        OpClass::Exact => match &s.args[from] {
            OperandData::Input(p) => NumbersFrom::Port(*p),
            OperandData::Body(d) if *d < xs.len() as u64 => match xs[*d as usize].numbers {
                NumbersFrom::Words(_) => return None,
                n => n,
            },
            _ => return None,
        },
    };
    let x = OpSeen { len, numbers };
    proof {
        reveal(ContractData::den);
        let ws = attr_words(w@);
        assert(k.den().body[xs@.len() as int] == s.den());
        assert(s.den().args[from as int] == s.args@[from as int].den());
        assert(sem == Sem { policy: operator_semantics_of::<O>(ops@), codecs: sem.codecs });
        assert(operator_is::<A>(
            Sem { policy: operator_semantics_of::<O>(ops@), codecs: sem.codecs },
            OpId(s.op as nat),
            ws,
        ));
        lemma_family_gives::<A>(sem, k.den(), seen, xs@, ys@, ws, x);
    }
    Some(x)
}

/// The list holds each operator that this crate knows, at the positions that `I` names.
pub trait HoldsFamilies<I>: OpList + Sized {
    /// **What is known of operator `xs@.len()`'s value**; `None` where it is of no family that the
    /// crate knows, or used in another way.
    fn check_step(
        k: &ContractData,
        ops: &Vec<RegisteredSpec>,
        Ghost(sem): Ghost<Sem>,
        seen: &Vec<PortSeen>,
        xs: &Vec<OpSeen>,
    ) -> (r: Option<OpSeen>)
        requires
            xs@.len() < k.body@.len() && ids_distinct::<Self>(),
            sem.policy == operator_semantics_of::<Self>(ops@),
        ensures
            r matches Some(x) ==> step_gives(sem, k.den(), seen@, xs@, xs@.len() as int, x)
                && k.den().body[xs@.len() as int].len == const_affine(x.len as int),
    ;
}

impl<O, I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11, I12> HoldsFamilies<
    (I1, I2, I3, I4, I5, I6, I7, I8, I9, I10, I11, I12),
> for O where
    O: At<Lookup, I1> + At<RepeatSlice, I2> + At<RmsNorm, I3> + At<Matmul, I4> + At<
        Rotate,
        I5,
    > + At<Attend, I6> + At<Add, I7> + At<GatedSilu, I8> + At<Sample, I9> + At<
        RmsNormPlusOne,
        I10,
    > + At<GatedGeluTanh, I11> + At<AttendScaled, I12>,
 {
    fn check_step(
        k: &ContractData,
        ops: &Vec<RegisteredSpec>,
        Ghost(sem): Ghost<Sem>,
        seen: &Vec<PortSeen>,
        xs: &Vec<OpSeen>,
    ) -> (r: Option<OpSeen>) {
        let ys = see_operands(k, seen, xs, xs.len())?;
        let s = Ghost(sem);
        if let Some(x) = check_family::<O, Lookup, I1>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, RepeatSlice, I2>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, RmsNorm, I3>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, Matmul, I4>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, Rotate, I5>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, Attend, I6>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, Add, I7>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, GatedSilu, I8>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, Sample, I9>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, RmsNormPlusOne, I10>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, GatedGeluTanh, I11>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        if let Some(x) = check_family::<O, AttendScaled, I12>(k, ops, s, Ghost(seen@), xs, &ys) {
            return Some(x);
        }
        None
    }
}

/// What is known of a value stays so when a later one is added.
pub proof fn lemma_step_stays(
    sem: Sem,
    k: KernelContract,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    y: OpSeen,
    b: int,
    x: OpSeen,
)
    requires
        step_gives(sem, k, seen, xs, b, x) && b <= xs.len(),
    ensures
        step_gives(sem, k, seen, xs.push(y), b, x),
{
    reveal(step_gives);
    assert forall|ins: Seq<Seq<Tensor>>, vs: Seq<Tensor>|
        as_seen(ins, seen) && #[trigger] values_known(ins, vs, xs.push(y), b) implies exists|
        t: Tensor,
    | #[trigger]
        step_right(sem, k, ins, vs, b, x, t) by {
        assert forall|c: int| 0 <= c < b implies (#[trigger] vs[c]).len() == xs[c].len && known(
            xs[c].numbers,
            ins,
            vs[c],
        ) by {
            assert(xs.push(y)[c] == xs[c]);
        }
        assert(values_known(ins, vs, xs, b));
    }
}

/// **The contract's first operator is the family `A` with the words `w`**, and takes whatever the
/// ports of a unit that starts right give.
#[verifier::opaque]
pub open spec fn takes_there<A: HasResult>(
    sem: Sem,
    k: KernelContract,
    seen: Seq<PortSeen>,
    w: Seq<nat>,
) -> bool {
    &&& operator_is::<A>(sem, k.body[0].op, w) && A::wf(w)
    &&& forall|ins: Seq<Seq<Tensor>>| #[trigger]
        as_seen(ins, seen) ==> A::takes(w, args_of(k, ins, Seq::empty(), 0))
}

/// `takes_there`: the operator's words.
pub fn check_takes<O: At<A, I>, A: Fits, I>(
    k: &ContractData,
    ops: &Vec<RegisteredSpec>,
    Ghost(sem): Ghost<Sem>,
    seen: &Vec<PortSeen>,
) -> (r: Option<Vec<u64>>)
    requires
        k.body@.len() > 0 && ids_distinct::<O>(),
        sem.policy == operator_semantics_of::<O>(ops@),
    ensures
        r matches Some(w) ==> takes_there::<A>(sem, k.den(), seen@, attr_words(w@)),
{
    let none: Vec<OpSeen> = Vec::new();
    let ys = see_operands(k, seen, &none, 0)?;
    let s = &k.body[0];
    if s.op >= ops.len() as u64 || !row_is::<O, A, I>(ops, s.op) {
        return None;
    }
    let w = copy_words(&ops[s.op as usize].attributes);
    if !A::fits(w.as_slice(), ys.as_slice()) {
        return None;
    }
    proof {
        reveal(ContractData::den);
        let ws = attr_words(w@);
        assert(k.den().body[0] == s.den());
        assert(sem == Sem { policy: operator_semantics_of::<O>(ops@), codecs: sem.codecs });
        assert(operator_is::<A>(
            Sem { policy: operator_semantics_of::<O>(ops@), codecs: sem.codecs },
            OpId(s.op as nat),
            ws,
        ));
        assert forall|ins: Seq<Seq<Tensor>>| #[trigger] as_seen(ins, seen@) implies A::takes(
            ws,
            args_of(k.den(), ins, Seq::empty(), 0),
        ) by {
            assert(values_known(ins, Seq::empty(), none@, 0));
            lemma_operands(k.den(), seen@, none@, ys@, 0, ins, Seq::empty());
        }
        reveal(takes_there);
    }
    Some(w)
}

/// A copy of an operator's words.
fn copy_words(w: &Vec<u64>) -> (r: Vec<u64>)
    ensures
        r@ == w@,
{
    let mut r: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < w.len()
        invariant
            i <= w@.len() && r@ == w@.take(i as int),
        decreases w@.len() - i,
    {
        r.push(w[i]);
        i += 1;
        assert(r@ =~= w@.take(i as int));
    }
    assert(r@ =~= w@);
    r
}

// ---------------------------------------------------------------- One output
/// The format of output `o`, if it can say what the output stores; `None` where it stores no
/// operator's value.
pub fn check_says<C: HoldsFloats<J>, J>(
    k: &ContractData,
    codecs: &Vec<RegisteredSpec>,
    xs: &Vec<OpSeen>,
    o: usize,
) -> (r: Option<Ghost<CellFormat>>)
    requires
        o < k.outputs@.len() && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r matches Some(f) ==> (k.den().outputs[o as int].source matches Operand::Body(b) && b
            < xs@.len() && says(
            codecs_of::<C>(codecs@),
            k.den(),
            xs@[b as int],
            k.den().outputs[o as int].view,
            f@,
        )),
{
    proof {
        reveal(ContractData::den);
        reveal(ViewData::den);
    }
    let x = &k.outputs[o];
    let v = &x.view;
    let OperandData::Body(b) = &x.source else {
        return None;
    };
    if *b >= xs.len() as u64 || v.cells.len() != 1 {
        return None;
    }
    let f = format_of::<C, J>(codecs, v.codec)?;
    let width = match f {
        FormatTag::Float => 4,
        FormatTag::Short => 2,
        FormatTag::Word(w) => width_of(w),
    };
    if v.cells[0].width != width {
        return None;
    }
    let fits = match xs[*b as usize].numbers {
        NumbersFrom::Zeros => true,
        NumbersFrom::Words(_) => matches!(f, FormatTag::Word(WordKindData::I64)),
        NumbersFrom::Port(p) => p < k.inputs.len() as u64 && check_copied(&k.inputs[p as usize], v),
    };
    if !fits {
        return None;
    }
    Some(Ghost(f.den()))
}

} // verus!
