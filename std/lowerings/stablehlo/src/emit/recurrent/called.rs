//! The call of a pinned kernel that does a recurrent layer's step: what it is given and gives back,
//! by the kernel's own words ([`crate::proofs::recurrent_step`]).
use crate::builder::{copied_call, same_element, same_shape, ModuleBuilder};
#[cfg(verus_keep_ghost)]
use crate::calls::believed::is_listed;
use crate::calls::{
    believed::{listed, BELIEVED_EPSILON},
    CallRole, PinnedCall,
};
use crate::checked::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use crate::checked::stepped::{has_step_operands, step_arrays};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::{Element, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::proofs::{recurrent_call::*, recurrent_step::*, rows::typed_as};
use crate::why::EmitError;
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The operands of the call, in the kernel's order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepOperands {
    /// Each row's queries, keys and values before the convolution.
    pub rows: Val,
    /// Each row's numbers for the write gate.
    pub write: Val,
    /// And for the forget gate.
    pub forget: Val,
    /// The inputs that each request had kept, as bits.
    pub kept: Val,
    /// The store of memories, as bits.
    pub memories: Val,
    /// The convolution's weight, in any shape.
    pub weight: Val,
    /// The logarithm of the rate of forgetting.
    pub rate: Val,
    /// Its bias.
    pub bias: Val,
    /// The unit that each request starts from.
    pub from: Val,
    /// The unit that it leaves its state in.
    pub to: Val,
    /// Whether it has a state.
    pub has: Val,
    /// Its first row.
    pub starts: Val,
}

/// What comes back.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepGiven {
    /// The inputs that each request keeps now, as bits.
    pub kept: Val,
    /// The store of memories.
    pub memories: Val,
    /// What each row reads.
    pub read: Val,
    /// The kernel is one of those of which the step is believed.
    pub known: bool,
}

/// What the operands are.
pub(crate) open spec fn arrays_of(b: ModuleBuilder, x: StepOperands) -> StepArrays {
    StepArrays {
        rows: b.m(x.rows),
        write: b.m(x.write),
        forget: b.m(x.forget),
        kept: b.m(x.kept),
        memories: b.m(x.memories),
        weight: b.m(x.weight),
        weight_ty: b.type_of(x.weight),
        rate: b.m(x.rate),
        bias: b.m(x.bias),
        from: b.m(x.from),
        to: b.m(x.to),
        has: b.m(x.has),
        starts: b.m(x.starts),
    }
}

/// And what comes back.
pub(crate) open spec fn results_of(b: ModuleBuilder, v: StepGiven) -> StepResults {
    StepResults { kept: b.m(v.kept), memories: b.m(v.memories), read: b.m(v.read) }
}

/// The sizes of such a call: those of its arrays, and those of the words of `coral/conv-step` and
/// `coral/gated-delta-read`.
pub(crate) open spec fn sizes_said(
    call: PinnedCall,
    conv: Seq<u64>,
    delta: Seq<u64>,
) -> StepKernelSizes {
    StepKernelSizes {
        rows: call.inputs@[0].spec().shape[0] as int,
        requests: call.inputs@[3].spec().shape[0] as int,
        units: call.inputs@[4].spec().shape[0] as int,
        key_heads: delta[0] as int,
        value_heads: delta[1] as int,
        key: delta[2] as int,
        value: delta[3] as int,
        taps: conv[1] as int,
        epsilon: (delta[4] as int, delta[5] as int),
    }
}

/// The words are those of the two operators, and count the same channels.
pub(crate) open spec fn words_count(conv: Seq<u64>, delta: Seq<u64>) -> bool {
    &&& conv.len() == 3 && delta.len() == 7
    &&& conv[0] == 2 * (delta[0] * delta[2]) + delta[1] * delta[3]
}

fn refuse<T>(why: &'static str) -> (r: Result<T, EmitError>)
    ensures
        r is Err,
{
    Err(EmitError::Shape { at: "recurrent step", why })
}

/// The module has all of them.
fn has_them(b: &ModuleBuilder, x: StepOperands) -> (r: bool)
    ensures
        r ==> has_operands(*b, x),
{
    b.knows(x.rows) && b.knows(x.write) && b.knows(x.forget) && b.knows(x.kept) && b.knows(
        x.memories,
    ) && b.knows(x.weight) && b.knows(x.rate) && b.knows(x.bias) && b.knows(x.from) && b.knows(x.to)
        && b.knows(x.has) && b.knows(x.starts)
}

/// Each operand is a value of the module.
pub(crate) open spec fn has_operands(b: ModuleBuilder, x: StepOperands) -> bool {
    &&& b.has(x.rows) && b.has(x.write) && b.has(x.forget) && b.has(x.kept) && b.has(x.memories)
    &&& b.has(x.weight) && b.has(x.rate) && b.has(x.bias) && b.has(x.from) && b.has(x.to)
    &&& b.has(x.has) && b.has(x.starts)
}

/// The type is this one.
fn has_type(t: &Type, element: Element, shape: &[u64]) -> (r: bool)
    ensures
        r == (t.spec() == (Ty { element, shape: shape@ })),
{
    same_element(t.element, element) && same_shape(&t.shape, shape)
}

/// The channels that the words of `coral/gated-delta-read` count, if 64 bits count them.
fn channels(delta: &[u64]) -> (r: Option<u64>)
    requires
        delta@.len() == 7,
    ensures
        r matches Some(n) ==> n == 2 * (delta@[0] * delta@[2]) + delta@[1] * delta@[3],
{
    let keys = delta[0].checked_mul(delta[2])?;
    let values = delta[1].checked_mul(delta[3])?;
    keys.checked_add(keys)?.checked_add(values)
}

/// Whether `call` is a kernel of which a step with these words is believed: by the digest of its
/// text, its types and its one constant.
pub(crate) fn is_step(call: &PinnedCall, conv: &[u64], delta: &[u64]) -> (r: bool)
    ensures
        r ==> {
            let z = sizes_said(*call, conv@, delta@);
            &&& words_count(conv@, delta@) && is_recurrent(*call, z) && call.outputs@.len() == 3
            &&& forall|n: int|
                0 <= n < 3 ==> #[trigger] call.outputs@[n].spec() == step_result(z, n)
        },
{
    let role = match call.role {
        CallRole::RecurrentStep => true,
        CallRole::AttendPaged
        | CallRole::AttendPagedRead
        | CallRole::ExpertsTiled
        | CallRole::AttendRunsRead
        | CallRole::AttendLatentRead
        | CallRole::AttendLatentPart => false,
    };
    proof {
        reveal(is_listed);
    }
    let (takes, gives) = (&call.inputs, &call.outputs);
    if !role || !listed(call) || conv.len() != 3 || delta.len() != 7 || takes.len() != 12
        || gives.len() != 3 || call.constants.len() != 1 {
        return false;
    }
    let (heads, v_heads, key, value) = (delta[0], delta[1], delta[2], delta[3]);
    let (wide, taps) = (conv[0], conv[1]);
    if heads == 0 || v_heads == 0 || key == 0 || value == 0 || taps == 0 || taps == u64::MAX
        || v_heads % heads != 0 || delta[4] == 0 || delta[5] == 0 {
        return false;
    }
    match channels(delta) {
        Some(n) if n == wide => {},
        _ => return false,
    }
    let Some(read) = v_heads.checked_mul(value) else {
        return false;
    };
    if takes[0].shape.len() != 2 || takes[3].shape.len() != 3 || takes[4].shape.len() != 4 {
        return false;
    }
    let (rows, requests, units) = (takes[0].shape[0], takes[3].shape[0], takes[4].shape[0]);
    if requests == u64::MAX {
        return false;
    }
    let (kept, memories) = ([requests, taps, wide], [units, v_heads, value, key]);
    let numbers = has_type(&takes[0], Element::Bf16, &[rows, wide]) && has_type(
        &takes[1],
        Element::Bf16,
        &[rows, v_heads],
    ) && has_type(&takes[2], Element::Bf16, &[rows, v_heads]);
    let stores = has_type(&takes[3], Element::U16, &kept) && has_type(
        &takes[4],
        Element::U32,
        &memories,
    );
    let weights = has_type(&takes[5], Element::Bf16, &[wide, taps + 1]) && has_type(
        &takes[6],
        Element::Bf16,
        &[v_heads],
    ) && has_type(&takes[7], Element::Bf16, &[v_heads]);
    let tables = has_type(&takes[8], Element::I32, &[requests]) && has_type(
        &takes[9],
        Element::I32,
        &[requests],
    ) && has_type(&takes[10], Element::I32, &[requests]) && has_type(
        &takes[11],
        Element::I32,
        &[requests + 1],
    );
    let results = has_type(&gives[0], Element::U16, &kept) && has_type(
        &gives[1],
        Element::U32,
        &memories,
    ) && has_type(&gives[2], Element::Bf16, &[rows, read]);
    let own = &call.constants[0];
    let (over, under) = BELIEVED_EPSILON;
    let epsilon = own.1 == over && own.2 == under && delta[4] == over && delta[5] == under;
    let r = numbers && stores && weights && tables && results && epsilon && same_text(
        own.0.as_str(),
        "epsilon",
    );
    proof {
        if r {
            let z = sizes_said(*call, conv@, delta@);
            assert([rows, wide]@ =~= seq![rows, wide]);
            assert([requests]@ =~= seq![requests]);
            lemma_is_recurrent(*call, z);
            assert(kept@ =~= step_result(z, 0).shape);
            assert(memories@ =~= step_result(z, 1).shape);
            assert([rows, read]@ =~= step_result(z, 2).shape);
        }
    }
    r
}

/// The step of a recurrent layer by the pinned kernel `call`, for `conv`, the words of
/// `coral/conv-step`, and `delta`, those of `coral/gated-delta-read`. **Where the kernel is one of
/// those that are believed (`known`), the three results are what its words say** of the operands.
///
/// # Errors
/// Operands that are not of the call's types.
pub(crate) fn step_by_kernel(
    b: &mut ModuleBuilder,
    call: &PinnedCall,
    conv: &[u64],
    delta: &[u64],
    x: StepOperands,
) -> (r: Result<StepGiven, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() ==> (r matches Ok(v) ==> v.known ==> {
            let z = sizes_said(*call, conv@, delta@);
            &&& words_count(conv@, delta@) && has_operands(*old(b), x)
            &&& final(b).has(v.kept) && final(b).type_of(v.kept) == step_result(z, 0)
            &&& final(b).has(v.memories) && final(b).type_of(v.memories) == step_result(z, 1)
            &&& final(b).has(v.read) && final(b).type_of(v.read) == step_result(z, 2)
            &&& steps_by(*call, z, arrays_of(*old(b), x), results_of(*final(b), v))
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    if call.inputs.len() != 12 || call.outputs.len() != 3 {
        return refuse("a kernel with other operands or results than a step has");
    }
    // Before the weight gets a shape: a number that no value had would name that one.

    if !has_them(b, x) {
        return refuse("the module has no such value");
    }
    let known = is_step(call, conv, delta);
    let ghost was = *b;
    let weight = b.reshape(x.weight, &call.inputs[5].shape)?;
    let ghost before = *b;
    let operands = [
        x.rows,
        x.write,
        x.forget,
        x.kept,
        x.memories,
        weight,
        x.rate,
        x.bias,
        x.from,
        x.to,
        x.has,
        x.starts,
    ];
    let made = b.pinned_call(call, &operands)?;
    if made.len() != 3 {
        return refuse("a kernel that gives another number of results than a step has");
    }
    let v = StepGiven { kept: made[0], memories: made[1], read: made[2], known };
    proof {
        if was.wf() && known {
            let z = sizes_said(*call, conv@, delta@);
            let (a, xs) = (arrays_of(was, x), operands@.map_values(|v: Val| before.m(v)));
            assert forall|i: int| 0 <= i < 12 implies before.has(#[trigger] operands@[i])
                && before.type_of(operands@[i]) == call.inputs@[i].spec() by {}
            lemma_step_shapes(*call, z);
            assert(xs =~= step_handed(z, a));
            assert forall|i: int| 0 <= i < 12 implies typed_as(
                #[trigger] step_handed(z, a)[i],
                call.inputs@[i].spec(),
            ) by {
                before.lemma_typed_as(operands@[i]);
                assert(xs[i] == before.m(operands@[i]));
            }
            was.lemma_typed_as(x.weight);
            assert(call.outputs@[0].spec() == step_result(z, 0));
            assert(call.outputs@[1].spec() == step_result(z, 1));
            assert(call.outputs@[2].spec() == step_result(z, 2));
            reveal(steps_by);
        }
    }
    Ok(v)
}

/// [`step_by_kernel`], and what it says as a note, where the kernel is believed.
///
/// # Errors
/// Those of [`step_by_kernel`].
pub(crate) fn noted_step(
    b: &mut ModuleBuilder,
    call: &PinnedCall,
    conv: &[u64],
    delta: &[u64],
    x: StepOperands,
) -> (r: Result<StepGiven, EmitError>)
    ensures
        final(b).grows(*old(b)),
        r matches Ok(v) ==> v.known ==> {
            &&& final(b).has(v.kept) && final(b).has(v.memories) && final(b).has(v.read)
        },
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    b.has_right_books();
    let ghost was = *b;
    let own = copied_call(call);
    let v = step_by_kernel(b, &own, conv, delta, x)?;
    if !v.known {
        return Ok(v);
    }
    let note = LoweringNote::Stepped {
        conv: slice_to_vec(conv),
        delta: slice_to_vec(delta),
        call: own,
        operands: x,
        kept: v.kept,
        memories: v.memories,
        read: v.read,
    };
    proof {
        let now = b.values();
        assert(has_step_operands(now, x) && step_arrays(now, x) == arrays_of(was, x)) by {
            b.lemma_keeps(was, x.rows);
            b.lemma_keeps(was, x.write);
            b.lemma_keeps(was, x.forget);
            b.lemma_keeps(was, x.kept);
            b.lemma_keeps(was, x.memories);
            b.lemma_keeps(was, x.weight);
            b.lemma_keeps(was, x.rate);
            b.lemma_keeps(was, x.bias);
            b.lemma_keeps(was, x.from);
            b.lemma_keeps(was, x.to);
            b.lemma_keeps(was, x.has);
            b.lemma_keeps(was, x.starts);
        }
        reveal(LoweringNote::holds);
    }
    b.note(note);
    Ok(v)
}

} // verus!
