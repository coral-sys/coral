//! What the builder asks of shapes, dimensions and types before it adds an operation: small checks,
//! each with what it promises.
use crate::calls::{CallRole, Generation, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::{is_float, Element, Type};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::{left_of, lengths, volume};
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The number of elements of a shape; `None` where it is no 64-bit number.
#[must_use]
pub fn count(shape: &[u64]) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == volume(shape@),
{
    let mut n: u64 = 1;
    let mut d: usize = 0;
    while d < shape.len()
        invariant
            d <= shape@.len(),
            n == volume(shape@.take(d as int)),
        decreases shape@.len() - d,
    {
        proof {
            assert(shape@.take(d + 1).drop_last() =~= shape@.take(d as int));
        }
        match n.checked_mul(shape[d]) {
            Some(m) => n = m,
            None => return None,
        }
        d += 1;
    }
    proof {
        assert(shape@.take(d as int) =~= shape@);
    }
    Some(n)
}

/// The two types are one.
pub(crate) fn same_element(a: Element, b: Element) -> (r: bool)
    ensures
        r == (a == b),
{
    matches!(
        (a, b),
        (Element::Bool, Element::Bool)
        | (Element::I8, Element::I8)
        | (Element::I32, Element::I32)
        | (Element::I64, Element::I64)
        | (Element::U8, Element::U8)
        | (Element::U16, Element::U16)
        | (Element::U32, Element::U32)
        | (Element::F8E4M3Fn, Element::F8E4M3Fn)
        | (Element::Bf16, Element::Bf16)
        | (Element::F16, Element::F16)
        | (Element::F32, Element::F32)
    )
}

/// The bytes of one element, as [`Element::bytes`].
pub(crate) fn width(e: Element) -> (r: u64)
    ensures
        r == crate::meaning::num::width(e),
{
    match e {
        Element::Bool | Element::I8 | Element::U8 | Element::F8E4M3Fn => 1,
        Element::U16 | Element::Bf16 | Element::F16 => 2,
        Element::I32 | Element::U32 | Element::F32 => 4,
        Element::I64 => 8,
    }
}

/// `low <= n <= high`.
pub(crate) fn between(n: i128, low: i128, high: i128) -> (r: bool)
    ensures
        r == (low <= n <= high),
{
    if n < low {
        false
    } else {
        n <= high
    }
}

/// `over / under` is a number that `element` can come near: it does not run over the type's ends.
/// Every i64 is one of the floats that are not named.
pub(crate) fn holds(element: Element, over: i64, under: u64) -> (r: bool)
    ensures
        r && !float_format(element) ==> crate::meaning::num::range(element).0 <= over
            <= crate::meaning::num::range(element).1,
{
    let (n, under) = (over as i128, under as i128);
    let size = if n < 0 {
        -n
    } else {
        n
    };
    match element {
        Element::Bool => between(n, 0, 1),
        Element::I8 => between(n, -0x80, 0x7f),
        Element::I32 => between(n, -0x8000_0000, 0x7fff_ffff),
        Element::U8 => between(n, 0, 0xff),
        Element::U16 => between(n, 0, 0xffff),
        Element::U32 => between(n, 0, 0xffff_ffff),
        Element::F8E4M3Fn => size <= 448 * under,
        Element::F16 => size <= 65504 * under,
        Element::I64 | Element::Bf16 | Element::F32 => true,
    }
}

/// A sum of products of elements of type `from` may be taken in `to`: the same type, or a wider one
/// of its kind.
pub(crate) fn sums_in(from: Element, to: Element) -> bool {
    let signed = |e: Element| -> bool { matches!(e, Element::I8 | Element::I32 | Element::I64) };
    let wider = is_float(from) == is_float(to) && signed(from) == signed(to) && width(from) < width(
        to,
    );
    !same_element(from, Element::Bool) && (same_element(from, to) || wider)
}

/// The two shapes are one.
pub(crate) fn same_shape(a: &[u64], b: &[u64]) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut d: usize = 0;
    while d < a.len()
        invariant
            d <= a@.len() == b@.len(),
            forall|i: int| 0 <= i < d ==> a@[i] == b@[i],
        decreases a@.len() - d,
    {
        if a[d] != b[d] {
            return false;
        }
        d += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

/// The two types are one.
pub(crate) fn same_type(a: &Type, b: &Type) -> (r: bool)
    ensures
        r == (a.spec() == b.spec()),
{
    same_element(a.element, b.element) && same_shape(&a.shape, &b.shape)
}

/// The two lists of types are one.
pub(crate) fn same_types(a: &[Type], b: &[Type]) -> (r: bool)
    ensures
        r ==> specs(a@) == specs(b@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] a@[k]).spec() == b@[k].spec(),
        decreases a@.len() - i,
    {
        if !same_type(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(specs(a@) =~= specs(b@));
    }
    true
}

/// A copy of a type.
pub(crate) fn copied(t: &Type) -> (r: Type)
    ensures
        r.spec() == t.spec(),
{
    Type { element: t.element, shape: slice_to_vec(&t.shape) }
}

/// Copies of the types.
pub(crate) fn all_copied(ts: &[Type]) -> (r: Vec<Type>)
    ensures
        r@.len() == ts@.len(),
        forall|i: int| 0 <= i < ts@.len() ==> (#[trigger] r@[i]).spec() == ts@[i].spec(),
{
    let mut r: Vec<Type> = Vec::new();
    while r.len() < ts.len()
        invariant
            r@.len() <= ts@.len(),
            forall|i: int| 0 <= i < r@.len() ==> (#[trigger] r@[i]).spec() == ts@[i].spec(),
        decreases ts@.len() - r@.len(),
    {
        let t = copied(&ts[r.len()]);
        r.push(t);
    }
    r
}

/// `dims` names dimension `d`.
pub(crate) fn names(dims: &[usize], d: usize) -> (r: bool)
    ensures
        r == dims@.contains(d),
{
    let mut i: usize = 0;
    while i < dims.len()
        invariant
            i <= dims@.len(),
            forall|j: int| 0 <= j < i ==> dims@[j] != d,
        decreases dims@.len() - i,
    {
        if dims[i] == d {
            return true;
        }
        i += 1;
    }
    false
}

/// `dims` are dimensions of a shape of `rank`, ascending.
#[verifier::opaque]
pub open spec fn are_ascending(dims: Seq<usize>, many: int) -> bool {
    &&& forall|i: int| 0 <= i < dims.len() ==> #[trigger] dims[i] < many
    &&& forall|i: int, j: int| 0 <= i < j < dims.len() ==> #[trigger] dims[i] < #[trigger] dims[j]
}

/// `are_ascending`, executable.
pub(crate) fn ascending(dims: &[usize], rank: usize) -> (r: bool)
    ensures
        r ==> are_ascending(dims@, rank as int),
{
    let mut i: usize = 0;
    while i < dims.len()
        invariant
            i <= dims@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] dims@[j] < rank,
            forall|j: int, k: int| 0 <= j < k < i ==> #[trigger] dims@[j] < #[trigger] dims@[k],
        decreases dims@.len() - i,
    {
        if dims[i] >= rank || (i > 0 && dims[i - 1] >= dims[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(are_ascending);
    }
    true
}

/// No dimension stands twice in `dims`, and each is below `rank`.
#[verifier::opaque]
pub open spec fn are_apart(dims: Seq<usize>, many: int) -> bool {
    &&& forall|i: int| 0 <= i < dims.len() ==> #[trigger] dims[i] < many
    &&& forall|i: int, j: int| 0 <= i < j < dims.len() ==> #[trigger] dims[i] != #[trigger] dims[j]
}

/// `are_apart`, executable.
pub(crate) fn apart(dims: &[usize], rank: usize) -> (r: bool)
    ensures
        r ==> are_apart(dims@, rank as int),
{
    let mut i: usize = 0;
    while i < dims.len()
        invariant
            i <= dims@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] dims@[j] < rank,
            forall|j: int, k: int| 0 <= j < k < i ==> #[trigger] dims@[j] != #[trigger] dims@[k],
        decreases dims@.len() - i,
    {
        if dims[i] >= rank {
            return false;
        }
        let mut j: usize = 0;
        while j < i
            invariant
                j <= i < dims@.len(),
                forall|k: int| 0 <= k < j ==> #[trigger] dims@[k] != dims@[i as int],
            decreases i - j,
        {
            if dims[j] == dims[i] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    proof {
        reveal(are_apart);
    }
    true
}

/// The lengths of the dimensions `dims` of `shape`, all of which it has, put behind `to`.
pub(crate) fn add_lengths(to: &mut Vec<u64>, shape: &[u64], dims: &[usize])
    requires
        forall|i: int| 0 <= i < dims@.len() ==> #[trigger] dims@[i] < shape@.len(),
    ensures
        final(to)@ == old(to)@ + lengths(shape@, dims@),
{
    let ghost first = to@;
    let mut i: usize = 0;
    while i < dims.len()
        invariant
            i <= dims@.len(),
            forall|i: int| 0 <= i < dims@.len() ==> #[trigger] dims@[i] < shape@.len(),
            to@ =~= first + lengths(shape@, dims@.take(i as int)),
        decreases dims@.len() - i,
    {
        to.push(shape[dims[i]]);
        i += 1;
    }
    proof {
        assert(dims@.take(i as int) =~= dims@);
    }
}

/// The lengths of the dimensions of a shape that `used` does not name, in order.
// verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
pub open spec fn lengths_left(shape: Seq<u64>, used: Seq<usize>) -> Seq<u64> {
    left_of(shape.len(), used).map_values(|d: int| shape[d])
}

/// `lengths_left`, put behind `to`.
pub(crate) fn add_left(to: &mut Vec<u64>, shape: &[u64], used: &[usize])
    ensures
        final(to)@ == old(to)@ + lengths_left(shape@, used@),
{
    let ghost first = to@;
    let mut d: usize = 0;
    while d < shape.len()
        invariant
            d <= shape@.len(),
            to@ =~= first + left_of(d as nat, used@).map_values(|d: int| shape@[d]),
        decreases shape@.len() - d,
    {
        if !names(used, d) {
            to.push(shape[d]);
        }
        d += 1;
    }
}

/// `a`, then `b`.
pub(crate) fn joined(a: &[usize], b: &[usize]) -> (r: Vec<usize>)
    ensures
        r@ == a@ + b@,
{
    let mut r = slice_to_vec(a);
    let mut i: usize = 0;
    while i < b.len()
        invariant
            i <= b@.len(),
            r@ =~= a@ + b@.take(i as int),
        decreases b@.len() - i,
    {
        r.push(b[i]);
        i += 1;
    }
    proof {
        assert(b@.take(i as int) =~= b@);
    }
    r
}

/// Dimension `x[i]` of `a` is as long as dimension `y[i]` of `b`, for each `i`.
#[verifier::opaque]
pub open spec fn are_paired(a: Seq<u64>, b: Seq<u64>, x: Seq<usize>, y: Seq<usize>) -> bool {
    &&& x.len() == y.len()
    &&& forall|i: int|
        0 <= i < x.len() ==> #[trigger] x[i] < a.len() && y[i] < b.len() && a[x[i] as int]
            == b[y[i] as int]
}

/// `are_paired`, executable.
pub(crate) fn paired(a: &[u64], b: &[u64], x: &[usize], y: &[usize]) -> (r: bool)
    ensures
        r ==> are_paired(a@, b@, x@, y@),
{
    if x.len() != y.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < x.len()
        invariant
            i <= x@.len() == y@.len(),
            forall|j: int|
                0 <= j < i ==> #[trigger] x@[j] < a@.len() && y@[j] < b@.len() && a@[x@[j] as int]
                    == b@[y@[j] as int],
        decreases x@.len() - i,
    {
        if x[i] >= a.len() || y[i] >= b.len() || a[x[i]] != b[y[i]] {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(are_paired);
    }
    true
}

/// The two are one kernel for one set of types and the same chips.
pub(crate) fn same_call(a: &PinnedCall, b: &PinnedCall) -> (r: bool)
    ensures
        r ==> a.kernel() == b.kernel(),
{
    let role =
        matches!(
        (a.role, b.role),
        (CallRole::AttendPagedRead, CallRole::AttendPagedRead)
        | (CallRole::AttendLatentRead, CallRole::AttendLatentRead)
        | (CallRole::AttendLatentPart, CallRole::AttendLatentPart)
        | (CallRole::AttendPaged, CallRole::AttendPaged)
        | (CallRole::AttendRunsRead, CallRole::AttendRunsRead)
        | (CallRole::RecurrentStep, CallRole::RecurrentStep)
        | (CallRole::ExpertsTiled, CallRole::ExpertsTiled)
    );
    let chips =
        matches!(
        (a.generation, b.generation),
        (Generation::V5e, Generation::V5e) | (Generation::V6e, Generation::V6e)
    );
    if !role || !chips || !same_text(a.text.as_str(), b.text.as_str()) || !same_types(
        &a.inputs,
        &b.inputs,
    ) || !same_types(&a.outputs, &b.outputs) {
        return false;
    }
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            forall|j: int| 0 <= j < i ==> a.sha256@[j] == b.sha256@[j],
        decreases 32 - i,
    {
        if a.sha256[i] != b.sha256[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a.sha256@ =~= b.sha256@);
    }
    true
}

/// How long the operands of a concatenation are together along `dim`.
// verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
pub open spec fn together(tys: Seq<Ty>, dim: int) -> int
    decreases tys.len(),
{
    if tys.len() == 0 {
        0
    } else {
        together(tys.drop_last(), dim) + tys.last().shape[dim]
    }
}

/// Two operands of a concatenation fit: they differ along `dim` at most.
#[verifier::opaque]
pub open spec fn alike(a: Ty, b: Ty, dim: int) -> bool {
    &&& a.element == b.element && a.shape.len() == b.shape.len()
    &&& forall|d: int| 0 <= d < a.shape.len() && d != dim ==> #[trigger] a.shape[d] == b.shape[d]
}

/// The first indices of a slice along `dim` alone.
// verus-lint: allow(no-new-open-spec): what every call of the builder promises, which each operator's proof unfolds
pub open spec fn sliced_from(many: nat, dim: int, from: u64) -> Seq<u64> {
    Seq::new(many, |d: int| 0u64).update(dim, from)
}

/// A copy of a kernel of the list.
pub(crate) fn copied_call(c: &PinnedCall) -> (r: PinnedCall)
    ensures
        r.kernel() == c.kernel(),
{
    PinnedCall {
        role: c.role,
        generation: c.generation,
        name: c.name.clone(),
        text: c.text.clone(),
        sha256: c.sha256,
        inputs: all_copied(&c.inputs),
        outputs: all_copied(&c.outputs),
        constants: c.constants.clone(),
    }
}

} // verus!
