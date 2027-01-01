//! **The state that a node goes on from** (`check_carry`), as the contract of a recurrent layer
//! says it: what the contract asks of the four tables of a step (`facts`), which is all that the
//! pinned kernel may rest on (`tables`), and who finds them (`find`); what the view of a port over
//! a store of states shows (`view`), which is what the kernel is handed (`kept`); what a launch
//! says that it writes of the store (`written`), so that all else of it comes back (`rest`), of
//! which result that is asked (`stores`); what an output of it shows (`left`); and
//! that all this is what the program has, launch by launch (`port`).
use super::asked::No;
use super::attended::find_array;
#[cfg(verus_keep_ghost)]
use super::attended::is_array;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::blocks::reshaped_from;
use super::held::NodesAsked;
#[cfg(verus_keep_ghost)]
use super::held::lemma_unit;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::step_owed::{carry_right, tables_there};
use super::stepped::CallSeen;
#[cfg(verus_keep_ghost)]
use super::stepped::{carry_of, has_step_operands, step_arrays};
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{ops::*, unit::*, wire::*, HloMeaning, RunStart};
use crate::proofs::recurrent_nodes::InStep;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*,
    compose::{Lowered, ProgramLaunch},
    recurrent_call::*,
    recurrent_nodes::*,
    recurrent_step::*,
    states::*,
};
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_strictly_positive;
use vstd::prelude::*;

pub mod facts;
pub mod find;
pub mod kept;
pub mod left;
pub mod port;
pub mod rest;
pub mod stores;
pub mod tables;
pub mod view;
pub mod written;

use find::find_states;
#[cfg(verus_keep_ghost)]
use find::StatesFound;
#[cfg(verus_keep_ghost)]
use kept::{as_taken, lemma_kept_starts_in};
#[cfg(verus_keep_ghost)]
use port::*;
use view::{check_state_port, StoreSeen};
#[cfg(verus_keep_ghost)]
use view::{goes_on, shows_state};

verus! {

// ---------------------------------------------------------------- The store of a part
/// How many numbers a shape has behind its first coordinate.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn numbers_behind(shape: &Vec<u64>) -> (r: Option<u64>)
    requires
        0 < shape@.len(),
    ensures
        r matches Some(n) ==> n == volume(shape@.skip(1)),
{
    let mut n: u64 = 1;
    let mut k: usize = 1;
    proof {
        assert(shape@.subrange(1, 1).len() == 0);
    }
    while k < shape.len()
        invariant
            1 <= k <= shape@.len(),
            n == volume(shape@.subrange(1, k as int)),
        decreases shape@.len() - k,
    {
        let Some(more) = n.checked_mul(shape[k]) else {
            return None;
        };
        proof {
            let next = shape@.subrange(1, k + 1);
            assert(next.drop_last() =~= shape@.subrange(1, k as int) && next.last()
                == shape@[k as int]);
        }
        n = more;
        k += 1;
    }
    proof {
        assert(shape@.subrange(1, k as int) =~= shape@.skip(1));
    }
    Some(n)
}

/// The note by which value `v` is what requests start from, of their states in a store.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn taken_by(notes: &Vec<LoweringNote>, v: Val) -> (r: Option<(u64, Val, Val)>)
    ensures
        r matches Some((requests, store, from)) ==> exists|n: int|
            0 <= n < notes@.len() && #[trigger] notes@[n] == (LoweringNote::Taken {
                requests,
                store,
                from,
                value: v,
            }),
{
    let mut n = 0;
    while n < notes.len()
        decreases notes.len() - n,
    {
        if let LoweringNote::Taken { requests, store, from, value } = &notes[n] {
            if value.0 == v.0 {
                assert(notes@[n as int] == (LoweringNote::Taken {
                    requests: *requests,
                    store: *store,
                    from: *from,
                    value: v,
                }));
                return Some((*requests, *store, *from));
            }
        }
        n += 1;
    }
    None
}

/// **The store of the state that a part of the call starts from**, and how many numbers one has:
/// the memories are an operand of the call itself, the kept inputs were taken out of theirs.
fn find_store(x: NodesAsked<'_>, s: &CallSeen, part: InStep) -> (r: Result<(Val, u64), No>)
    requires
        x.right() && has_step_operands(x.f.values(), s.operands) && !(part is Mixed),
        exists|call: PinnedCall, out: StepResults| #[trigger]
            steps_by(call, s.sizes(), step_arrays(x.f.values(), s.operands), out),
    ensures
        r matches Ok((store, numbers)) ==> {
            let (f, z) = (x.f.values(), s.sizes());
            &&& f.has(store) && numbers == part.long(z)
            &&& forall|chip: int| #[trigger]
                starts_in(
                    z,
                    step_arrays(f, s.operands),
                    part,
                    ((f.m)(store), f.ty(store).shape, chip),
                )
        },
{
    let ghost (f, z, a) = (x.f.values(), s.sizes(), step_arrays(x.f.values(), s.operands));
    let large = "a state of more numbers than 64 bits count";
    let none = "a recurrent step of no heads, numbers or kept inputs";
    if s.value_heads == 0 || s.value == 0 || s.key == 0 || s.taps == 0 || s.key_heads == 0
        || s.units == 0 || s.requests == 0 {
        return Err(none);
    }
    let Some(matrix) = s.value.checked_mul(s.key) else {
        return Err(large);
    };
    match part {
        InStep::Memory => {
            let Some(numbers) = s.value_heads.checked_mul(matrix) else {
                return Err(large);
            };
            let Some(ty) = x.steps.ty(s.operands.memories) else {
                return Err("a store of memories that the module has not");
            };
            if ty.shape.len() != 4 || ty.shape[0] != s.units || ty.shape[1] != s.value_heads
                || ty.shape[2] != s.value || ty.shape[3] != s.key {
                return Err("a store of memories of another shape than the kernel's");
            }
            proof {
                assert(f.ty(s.operands.memories).shape =~= seq![
                    z.units as u64,
                    z.value_heads as u64,
                    z.value as u64,
                    z.key as u64,
                ]);
                assert forall|chip: int| #[trigger]
                    starts_in(
                        z,
                        a,
                        part,
                        ((f.m)(s.operands.memories), f.ty(s.operands.memories).shape, chip),
                    ) by {
                    lemma_memory_starts_in(z, a, chip);
                }
            }
            Ok((s.operands.memories, numbers))
        },
        InStep::Kept => find_kept(x, s),
        InStep::Mixed => Err("a row that the convolution makes is no state"),
    }
}

/// What the note says of the value that was taken out of a store.
proof fn lemma_taken_out(x: NodesAsked<'_>, requests: u64, (store, from, value): (Val, Val, Val))
    requires
        all_hold(x.f.noted(), x.f.values()),
        exists|n: int|
            0 <= n < x.f.noted().len() && #[trigger] x.f.noted()[n] == (LoweringNote::Taken {
                requests,
                store,
                from,
                value,
            }),
    ensures
        ({
            let (f, t) = (x.f.values(), x.f.values().ty(store));
            &&& takes_states(t, requests, ((f.m)(store), (f.m)(from)), (f.m)(value))
            &&& f.has(store) && f.has(value) && f.ty(value) == states_for(t, requests)
        }),
{
    let n = choose|n: int|
        0 <= n < x.f.noted().len() && #[trigger] x.f.noted()[n] == (LoweringNote::Taken {
            requests,
            store,
            from,
            value,
        });
    assert(x.f.noted()[n].holds(x.f.values())) by {
        reveal(all_hold);
    }
    reveal(LoweringNote::holds);
}

/// The same of the kept inputs.
fn find_kept(x: NodesAsked<'_>, s: &CallSeen) -> (r: Result<(Val, u64), No>)
    requires
        x.right() && has_step_operands(x.f.values(), s.operands),
        0 < s.key_heads && 0 < s.key && 0 < s.value_heads && 0 < s.value && 0 < s.taps && 0
            < s.requests,
    ensures
        r matches Ok((store, numbers)) ==> {
            let (f, z) = (x.f.values(), s.sizes());
            &&& f.has(store) && numbers == InStep::Kept.long(z)
            &&& forall|chip: int| #[trigger]
                starts_in(
                    z,
                    step_arrays(f, s.operands),
                    InStep::Kept,
                    ((f.m)(store), f.ty(store).shape, chip),
                )
        },
{
    let ghost (f, z, a) = (x.f.values(), s.sizes(), step_arrays(x.f.values(), s.operands));
    let large = "a state of more numbers than 64 bits count";
    let (Some(keys), Some(values)) = (
        s.key_heads.checked_mul(s.key),
        s.value_heads.checked_mul(s.value),
    ) else {
        return Err(large);
    };
    let Some(both) = keys.checked_add(keys) else {
        return Err(large);
    };
    let Some(wide) = both.checked_add(values) else {
        return Err(large);
    };
    let Some(numbers) = s.taps.checked_mul(wide) else {
        return Err(large);
    };
    let kept = s.operands.kept;
    let Some(ty) = x.steps.ty(kept) else {
        return Err("kept inputs that the module has not");
    };
    if ty.shape.len() != 3 || ty.shape[0] != s.requests || ty.shape[1] != s.taps || ty.shape[2]
        != wide || !matches!(ty.element, Element::U16) {
        return Err("kept inputs of another shape than the kernel's");
    }
    let taken = match reshaped_from(x.steps, kept) {
        Some(from) => from,
        None => kept,
    };
    let Some((requests, store, from)) = taken_by(x.f.notes(), taken) else {
        return Err("kept inputs that were taken out of no store of states");
    };
    if requests != s.requests || from.0 != s.operands.from.0 {
        return Err("kept inputs that were taken out by another table than the call's");
    }
    let Some(own) = x.steps.ty(store) else {
        return Err("a store of kept inputs that the module has not");
    };
    if own.shape.is_empty() || own.shape[0] != s.units || !matches!(own.element, Element::U16) {
        return Err("a store of kept inputs with other units than the store of memories");
    }
    let behind = numbers_behind(&own.shape);
    if behind != Some(numbers) {
        return Err("a store of kept inputs whose units have other numbers than the kernel's");
    }
    proof {
        let t = f.ty(store);
        assert(wide == z.channels() && numbers == InStep::Kept.long(z));
        assert(0 < z.channels()) by {
            lemma_mul_strictly_positive(s.key_heads as int, s.key as int);
            lemma_mul_strictly_positive(s.value_heads as int, s.value as int);
        }
        assert(takes_states(t, requests, ((f.m)(store), a.from), (f.m)(taken)) && f.has(store)
            && f.has(taken) && f.ty(taken) == states_for(t, requests)) by {
            lemma_taken_out(x, requests, (store, from, taken));
        }
        let to = Ty {
            element: Element::U16,
            shape: seq![z.requests as u64, z.taps as u64, z.channels() as u64],
        };
        assert(f.ty(kept).shape.len() == 3 && f.ty(kept).element is U16);
        assert(wide as u64 == z.channels() as u64);
        assert(f.ty(kept).shape =~= to.shape);
        assert(f.ty(kept) == to);
        lemma_has_types(x.steps);
        assert forall|w: RunStart| (#[trigger] (f.m)(taken)(w)).ty == states_for(t, requests) by {
            reveal(has_types);
        }
        assert(as_taken(z, a.kept, (f.m)(taken), t));
        assert forall|chip: int| #[trigger]
            starts_in(z, a, InStep::Kept, ((f.m)(store), t.shape, chip)) by {
            lemma_kept_starts_in((z, a), (t, (f.m)(store), (f.m)(taken)), chip);
        }
    }
    Ok((store, numbers))
}

// ---------------------------------------------------------------- The state of a node
/// **Whether the first operand of node `b` goes on from the row before as the call's tables say**,
/// and its port shows the state that the call starts from.
///
/// # Errors
/// What of the port, of the tables or of the contract is another, by its name.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn check_carry(x: NodesAsked<'_>, b: usize, s: &CallSeen, part: InStep) -> (r: Result<
    (),
    No,
>)
    requires
        x.right() && b < x.asked.contract.body@.len() && !(part is Mixed),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        has_step_operands(x.f.values(), s.operands),
        exists|call: PinnedCall, out: StepResults| #[trigger]
            steps_by(call, s.sizes(), step_arrays(x.f.values(), s.operands), out),
    ensures
        r is Ok ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> carry_right(
                u,
                (
                    s.sizes(),
                    step_arrays(x.f.values(), s.operands),
                    x.who.nodes@[b as int].chip as int,
                ),
                part,
                carry_of(u, b as int),
            ),
{
    let contract = x.asked.contract;
    let chip = x.who.nodes[b].chip;
    if contract.body[b].args.is_empty() {
        return Err("a node of a recurrent layer without a state from before");
    }
    let OperandWire::Carry { init, cont, .. } = &contract.body[b].args[0] else {
        return Err("a state that does not go on from the row before");
    };
    if *init >= contract.inputs.len() as u64 {
        return Err("a port that the contract has not");
    }
    let found = find_states(x.asked, (x.steps.whole(), x.steps), s, chip)?;
    let (value, numbers) = find_store(x, s, part)?;
    let (_, at) = find_array(x, value, chip)?;
    let (bits, format) = match part {
        InStep::Kept => (Element::U16, Element::Bf16),
        _ => (Element::U32, Element::F32),
    };
    let same =
        matches!(
        (at.element, bits),
        (Element::U16, Element::U16) | (Element::U32, Element::U32)
    );
    if !same {
        return Err("a store of states in other integers than the bits of its numbers");
    }
    let store = StoreSeen { at, format, numbers };
    check_state_port(x.asked, &contract.inputs[*init as usize], cont, &found.t, &store)?;
    proof {
        let h = x.held();
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies carry_right(
            u,
            (s.sizes(), step_arrays(x.f.values(), s.operands), chip as int),
            part,
            carry_of(u, b as int),
        ) by {
            lemma_carry(x, u, (b as int, *s, part), (found, store, value));
        }
    }
    Ok(())
}

/// The tables of the call are the contract's in one launch with a row.
proof fn lemma_tables_there(
    u: Lowered,
    t: StateTables,
    c: (StepKernelSizes, StepArrays, int),
    r: ProgramLaunch,
)
    requires
        states_there(u.p, u.k, t) && takes_tables(t, c.0, c.1) && c.2 == t.chip,
        u.happened(r) && 0 < item_count(r.m0, r.args, u.k),
    ensures
        tables_there(u, c, r),
{
    assert(launched(u.p, u.k, r.args, r.m0)) by {
        reveal(Lowered::happened);
    }
    lemma_call_right((u.p, u.rd, u.k), t, (c.0, c.1), (r.args, r.m0, true, r.own));
    let served = t.t.on(r.args);
    assert(the_step(c.0, c.1, u.start(r), c.2).tables_right(item_count(r.m0, r.args, u.k), served));
    reveal(tables_there);
}

/// What was asked one by one is the whole, in one unit.
proof fn lemma_carry(
    x: NodesAsked<'_>,
    u: Lowered,
    (b, s, part): (int, CallSeen, InStep),
    (found, store, value): (StatesFound, StoreSeen, Val),
)
    requires
        x.right() && 0 <= b < x.asked.contract.body@.len() && !(part is Mixed),
        x.held().is_unit(u),
        ({
            let (f, z, a) = (x.f.values(), s.sizes(), step_arrays(x.f.values(), s.operands));
            let (p, k) = (x.f.it().program(), read_contract(*x.asked.contract));
            let chip = x.who.nodes@[b].chip as int;
            let node = x.asked.contract.body@[b];
            &&& node.args@.len() > 0 && (node.args@[0] matches OperandWire::Carry { init, cont, .. }
                && {
                let port = read_port(x.asked.contract.inputs@[init as int]);
                &&& init < x.asked.contract.inputs@.len()
                &&& forall|rd: crate::meaning::border::ByteReading| #[trigger]
                    super::tables::reads_codecs(rd, x.asked.codecs@) ==> shows_state(
                        port,
                        rd,
                        found.t,
                        store,
                    )
                &&& forall|k: KernelContract, p: nat|
                    p < k.inputs.len() && #[trigger] k.inputs[p as int] == port ==> goes_on(
                        k,
                        p,
                        read_affine(cont),
                        found.t,
                    )
            })
            &&& states_there(p, k, found.tables(f, chip)) && takes_tables(
                found.tables(f, chip),
                z,
                a,
            )
            &&& is_array(u, (f.m)(value), store.at, chip, f.ty(value).shape)
            &&& starts_in(z, a, part, ((f.m)(value), f.ty(value).shape, chip))
            &&& store.numbers == part.long(z) && store.at.element == part.formats().0
                && store.format == part.formats().1
        }),
    ensures
        carry_right(
            u,
            (s.sizes(), step_arrays(x.f.values(), s.operands), x.who.nodes@[b].chip as int),
            part,
            carry_of(u, b),
        ),
{
    reveal(read_operand);
    let (h, f) = (x.held(), x.f.values());
    let (z, a, chip) = (s.sizes(), step_arrays(f, s.operands), x.who.nodes@[b].chip as int);
    let t = found.tables(f, chip);
    let of = ((f.m)(value), f.ty(value).shape, chip);
    lemma_unit(h, u);
    assert(u.p == x.f.it().program()) by {
        reveal(super::held::HeldAgainst::is_unit);
    }
    let node = h.c.body@[b];
    assert(u.k.body[b] == read_body_node(node));
    if let OperandWire::Carry { init, body, cont } = node.args@[0] {
        assert(u.k.body[b].args[0] == (Operand::Carry {
            init: init as nat,
            body: body as nat,
            cont: read_affine(cont),
        }));
        let p = init as nat;
        assert(u.k.inputs[p as int] == read_port(h.c.inputs@[init as int])) by {
            reveal(read_contract);
        }
        assert(holds_store(u, store, of)) by {
            reveal(is_array);
            reveal(holds_store);
        }
        lemma_goes_on_there(u, (p, read_affine(cont)), t, (z, a));
        lemma_port_starts(u, p, (t, store), (z, a, part), of);
        assert forall|r: ProgramLaunch|
            u.happened(r) && 0 < item_count(r.m0, r.args, u.k) implies #[trigger] tables_there(
            u,
            (z, a, chip),
            r,
        ) by {
            lemma_tables_there(u, t, (z, a, chip), r);
        }
        reveal(carry_right);
    }
}

} // verus!
