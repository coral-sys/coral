//! **An attention node** ([`LoweringNote::Attended`]): the check that the call which the note names
//! is the contract's node (`check_attended`). The query is the node's first operand. The keys and
//! the values are what the pool had of the request before the step, and behind them the step's own
//! rows; the text has them in one, since the call reads the pool that the step's own store left
//! ([`LoweringNote::Stored`]). So the check goes from the call's pool to that store, and holds
//! against the contract
//!
//! - which array the pool was before the step, and which arrays the tables are: the ones that the
//!   ports of the two operands read ([`super::paged`]);
//! - whose bits the store was given: those of the two nodes with which the operands go on;
//! - by which slots it stored them, and what the contract says of these and of the tables
//!   ([`step`]).
//!
//! Why such a node owes nothing is in [`node`]. An attention without a store of its step before
//! it is refused. What is found of the store, the tables and the operands (`check_reading`) is one
//! for every call that only reads the pool; one with key heads and a scale of its own is in
//! [`windowed`].
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::asked::{No, UNLISTED};
#[cfg(verus_keep_ghost)]
use super::asked::array_at;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types};
use super::bytes::named::Lies;
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::held::node_right; // the contract's own word of that name is another
use super::nodes::{check_head, check_operand};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::{all_hold, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::noted::*;
use super::outputs::cast_from;
use super::paged::{
    check_paged_port,
    window::{check_window, window_of},
    PagedSeen, WindowSeen,
};
use super::pool::{check_numbers, find_table, flat::is_param, pages_of};
use super::pool::facts::{asks_all, SlotWords};
#[cfg(verus_keep_ghost)]
use super::pool::{flat::param_sum, is_table, lemma_store_said, numbers_fit};
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
#[cfg(verus_keep_ghost)]
use super::unit::{kernels_keep, SeenAs, ValueSeen};
use crate::builder::{same_element, same_shape};
#[cfg(verus_keep_ghost)]
use crate::calls::believed::is_listed_with;
use crate::calls::believed::listed_attention;
use crate::calls::PinnedCall;
use crate::emit::OperatorInput;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, num::*, ops::*, unit::*, wire::*, HloMeaning, RunStart};
use crate::proofs::operators::ProvedOperator;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*,
    attended::*,
    attention::*,
    compose::*,
    member_list::bits_of,
    module::{input, taken_of},
    operators::lemma_is_operator,
    paged_port::*,
    rows::*,
    store::*,
    stored::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::Attend;
use coral_plan_schema::data::{OperandWire, OwnItemsWire, VarWire};
use coral_spec::execution::memory::Affine;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use node::*;
#[cfg(verus_keep_ghost)]
use step::step_fits;
use step::{check_step, Front, TablesSeen};
use crate::checked::pool::TableSeen;
use vstd::prelude::*;

pub mod node;
#[allow(
    clippy::vec_init_then_push,
    reason = "Verus has no vec! literal; the lists of a fact are built by push"
)]
pub mod old;
pub mod said;
#[allow(
    clippy::vec_init_then_push,
    reason = "Verus has no vec! literal; the lists of a fact are built by push"
)]
pub mod step;
pub mod storing;
pub mod tables;
pub mod windowed;
pub mod windowed_storing;

verus! {

// ---------------------------------------------------------------- An array of the launch
/// **Value `x` is the whole array there**, on chip `c`, in each launch of the unit.
#[verifier::opaque]
pub(crate) open spec fn is_array(
    u: Lowered,
    x: HloMeaning,
    at: Lies,
    c: int,
    shape: Seq<u64>,
) -> bool {
    &&& numbers_of(x, u, at.array(), c, shape, |i: HloIndex| flat(shape, i))
    &&& forall|r: ProgramLaunch| #[trigger]
        u.happened(r) ==> r.args.base.contains_key(at.array().buffer)
}

/// The array that value `v` is on chip `chip`: an argument, whole there, and where the launch's
/// pointer goes.
pub(crate) fn find_array(x: NodesAsked<'_>, v: Val, chip: u64) -> (r: Result<(usize, Lies), No>)
    requires
        x.right(),
    ensures
        r matches Ok((_, at)) ==> {
            let f = x.f.values();
            &&& f.has(v) && at.element == f.ty(v).element
            &&& forall|u: Lowered| #[trigger]
                x.held().is_unit(u) ==> is_array(u, (f.m)(v), at, chip as int, f.ty(v).shape)
        },
{
    let (Some(t), Some(ty)) = (x.steps.argument(v, chip), x.steps.ty(v)) else {
        return Err("an array that is no whole argument of the program");
    };
    let module = x.steps.whole();
    if t >= module.takes.len() {
        return Err("an array that is no whole argument of the program");
    }
    let (buffer, first) = x.asked.pointer(module.takes[t].slot)?;
    let at = Lies { buffer, first, element: ty.element };
    proof {
        let (f, h) = (x.f.values(), x.held());
        lemma_has_types(x.steps);
        reveal(has_types);
        let own = module.program().takes[t as int].array.ty;
        let w = arbitrary::<RunStart>();
        assert((f.m)(v) == input(v.0 as int, own));
        assert((f.m)(v)(w).ty == f.ty(v) && input(v.0 as int, own)(w).ty == own);
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies is_array(
            u,
            (f.m)(v),
            at,
            chip as int,
            f.ty(v).shape,
        ) by {
            lemma_one_array(x, u, v, (t, at), chip as int, own);
        }
    }
    Ok((t, at))
}

/// That it is so in one unit.
proof fn lemma_one_array(
    x: NodesAsked<'_>,
    u: Lowered,
    v: Val,
    (t, at): (usize, Lies),
    c: int,
    own: Ty,
)
    requires
        x.right() && x.held().is_unit(u),
        ({
            let (f, p) = (x.f.values(), x.f.it().program());
            &&& t < x.f.it().takes@.len() && own == p.takes[t as int].array.ty && own == f.ty(v)
            &&& is_argument(p, (t as int, v.0 as int), own, c) && (f.m)(v) == input(v.0 as int, own)
            &&& at.element == own.element
            &&& forall|e: Element| #[trigger]
                points_to(
                    read_launch(*x.asked.launch),
                    x.f.it().takes@[t as int].slot as int,
                    array_at(at.buffer, at.first, e),
                )
        }),
    ensures
        is_array(u, (x.f.values().m)(v), at, c, own.shape),
{
    let (h, p, a) = (x.held(), x.f.it().program(), at.array());
    lemma_unit(h, u);
    x.asked.lemma_reads();
    assert(u.p == p) by {
        reveal(HeldAgainst::is_unit);
    }
    assert(launch_of(u.k) == read_launch(*x.asked.launch));
    assert(p.takes[t as int] == taken_of(x.f.it().takes@[t as int]));
    assert(points_to(launch_of(u.k), p.takes[t as int].slot, a));
    reveal(is_argument);
    lemma_argument_lies(u, (t as int, v.0 as int), own, at, c);
}

/// **An argument that is whole on the chip** is the array there, if the launch's pointer is to it.
proof fn lemma_argument_lies(u: Lowered, (t, v): (int, int), own: Ty, at: Lies, c: int)
    requires
        is_argument(u.p, (t, v), own, c) && at.element == own.element,
        points_to(launch_of(u.k), u.p.takes[t].slot, at.array()),
    ensures
        is_array(u, input(v, own), at, c, own.shape),
{
    let a = at.array();
    reveal(is_argument);
    lemma_whole_input(u, a, c, v, t);
    let m = input(v, own);
    assert(numbers_of(m, u, a, c, own.shape, |i: HloIndex| flat(own.shape, i))) by {
        reveal(numbers_of);
    }
    assert forall|r: ProgramLaunch| #[trigger] u.happened(r) implies r.args.base.contains_key(
        a.buffer,
    ) by {
        assert(taken_at(u.p, launch_of(u.k), r.args, r.m0, t) is Some) by {
            reveal(Lowered::happened);
            reveal(placed);
        }
        lemma_points_to(launch_of(u.k), u.p.takes[t].slot, a, r.args, r.m0);
    }
    reveal(is_array);
}

/// Whether the elements are index words.
fn is_index(e: Element) -> (r: bool)
    ensures
        r ==> e is I32 || e is I64,
{
    matches!(e, Element::I32 | Element::I64)
}

// ---------------------------------------------------------------- The store in front of the call
/// The note of the store that left `pool`.
#[allow(clippy::ptr_arg, reason = "the statement reads the list")]
fn store_of(notes: &Vec<LoweringNote>, pool: Val) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> n < notes@.len() && (notes@[n as int] matches LoweringNote::Stored {
            value,
            ..
        } && value == pool),
{
    let mut n = 0;
    while n < notes.len()
        invariant
            n <= notes@.len(),
        decreases notes@.len() - n,
    {
        if let LoweringNote::Stored { value, .. } = &notes[n] {
            if value.0 == pool.0 {
                return Some(n);
            }
        }
        n += 1;
    }
    None
}

/// The operand goes on with the rows of the step up to its own, each of them.
pub(super) fn check_up_to_reader(own: &OwnItemsWire) -> (r: bool)
    ensures
        r ==> read_own_items(*own) == up_to_reader(),
{
    let l = &own.last.linear;
    let ok = own.every == 1 && own.last.words.is_empty() && l.constant == 0
        && l.stride_terms.is_empty() && l.terms.len() == 1 && l.terms[0].0 == 1
        && matches!(
        l.terms[0].1,
        VarWire::Dim(0)
    );
    proof {
        if ok {
            reveal(up_to_reader);
            let (read, want) = (read_own_items(*own).last, up_to_reader().last);
            assert(read.words =~= want.words);
            assert(read.linear.terms =~= want.linear.terms);
            assert(read.linear.stride_terms =~= want.linear.stride_terms);
        }
    }
    ok
}

// ---------------------------------------------------------------- One of the two operands
/// Whether operand `half + 1` of node `b` begins with the pool's keys (`half` 0) or values from
/// before the step, and goes on with a node of `rows` rows of floats, which is the value given.
#[allow(clippy::type_complexity, reason = "the value, and beside it what only the proof has of the operand")]
fn check_goes_on(x: NodesAsked<'_>, b: usize, (s, half): (&PagedSeen, usize), rows: u64) -> (r:
    Result<(Val, Ghost<(nat, nat, Affine)>), No>)
    requires
        x.right() && b < x.who.nodes@.len() && half < 2,
        half + 1 < x.asked.contract.body@[b as int].args@.len(),
    ensures
        r matches Ok((new, own)) ==> {
            let f = x.f.values();
            &&& f.has(new) && f.ty(new) == (Ty { element: Element::Bf16, shape: seq![rows, s.dim] })
            &&& typed_as((f.m)(new), f.ty(new))
            &&& forall|u: Lowered| #[trigger]
                x.held().is_unit(u) ==> goes_on_with(
                    u,
                    b as int,
                    own@,
                    (*s, half as int),
                    (rows, x.who.nodes@[b as int].chip as int),
                ) && u.nodes[own@.1 as int].m == (f.m)(new)
        },
{
    proof {
        reveal(read_operand);
    }
    let OperandWire::Extended { init, body, count, own } = &x.asked.contract.body[b].args[half
        + 1] else {
        return Err("keys or values that do not go on with the step's own rows");
    };
    if !check_up_to_reader(own) {
        return Err("keys or values that go on with other rows of the step than all up to its own");
    }
    if *init >= x.asked.contract.inputs.len() as u64 || *body >= b as u64 {
        return Err("a port that the contract has not, or a node that comes later");
    }
    let port = &x.asked.contract.inputs[*init as usize];
    check_paged_port(x.asked, port, count, s, half as u64)?;
    let own = &x.who.nodes[*body as usize];
    if own.chip != x.who.nodes[b].chip || own.at.bits_of.is_some() {
        return Err("keys or values that another chip has, or that were only moved");
    }
    if !own.at.is_itself() {
        return Err("keys or values that no operation makes");
    }
    let other = "keys or values of another number or type than the attention's rows";
    let Some(new) = x.steps.ty(own.at.value) else {
        return Err(other);
    };
    if !same_element(new.element, Element::Bf16) || new.shape.len() != 2 || new.shape[0] != rows
        || new.shape[1] != s.dim {
        return Err(other);
    }
    let ghost r = (*init as nat, *body as nat, read_affine(*count));
    proof {
        let (h, f) = (x.held(), x.f.values());
        let (ty, m) = (f.ty(own.at.value), (f.m)(own.at.value));
        assert(ty.shape =~= seq![rows, s.dim]);
        lemma_has_types(x.steps);
        assert(typed_as(m, ty)) by {
            reveal(has_types);
            reveal(typed_as);
        }
        assert forall|u: Lowered| #[trigger] h.is_unit(u) implies goes_on_with(
            u,
            b as int,
            r,
            (*s, half as int),
            (rows, x.who.nodes@[b as int].chip as int),
        ) && u.nodes[*body as int].m == m by {
            lemma_unit(h, u);
            assert(u.k.body[b as int] == read_body_node(h.c.body@[b as int]));
            assert(u.k.inputs[*init as int] == read_port(h.c.inputs@[*init as int])) by {
                reveal(read_contract);
            }
            assert(u.nodes[*body as int].m == m);
            assert(reads_codecs(u.rd, x.asked.codecs@)) by {
                reveal(HeldAgainst::is_unit);
            }
            reveal(goes_on_with);
        }
    }
    Ok((own.at.value, Ghost(r)))
}

/// The same, where the store is given `bits`: they have to be the bits of that node's numbers.
fn check_half(x: NodesAsked<'_>, b: usize, at: (&PagedSeen, usize), bits: Val, rows: u64) -> (r:
    Result<Ghost<(nat, nat, Affine)>, No>)
    requires
        x.right() && b < x.who.nodes@.len() && at.1 < 2,
        at.1 + 1 < x.asked.contract.body@[b as int].args@.len(),
        x.f.values().has(bits),
    ensures
        r matches Ok(own) ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> goes_on(
                u,
                b as int,
                own@,
                (*at.0, at.1 as int),
                (rows, x.who.nodes@[b as int].chip as int),
                (x.f.values().m)(bits),
            ),
{
    let (new, own) = check_goes_on(x, b, at, rows)?;
    let other = "the store has other rows than those of the node which the contract names";
    let Some(from) = cast_from(x.steps, bits) else {
        return Err(other);
    };
    let (Some(ty), Some(kept)) = (x.steps.ty(new), x.steps.ty(bits)) else {
        return Err(other);
    };
    if from.0 != new.0 || !same_element(kept.element, Element::U16) || !same_shape(
        &ty.shape,
        &kept.shape,
    ) {
        return Err(other);
    }
    proof {
        let f = x.f.values();
        assert(f.ty(bits) == (Ty { element: Element::U16, shape: f.ty(new).shape }));
        lemma_bits_of((f.m)(new), f.ty(new).shape);
        reveal(goes_on);
    }
    Ok(own)
}

/// **What each row sees, of a call that sees `size` positions at the most**, 0 for all: none where
/// it sees all, and else the tables by which the port of the keys speaks of a window, which has to
/// be of that size. That the port and the contract's facts mean it so is asked of them afterwards.
fn window_seen(x: NodesAsked<'_>, b: usize, s: &PagedSeen, size: u64) -> (r: Result<
    Option<WindowSeen>,
    No,
>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r matches Ok(own) ==> sees_so(own, size),
{
    if size == 0 {
        return Ok(None);
    }
    let other = "keys that are not read through the window that the kernel has";
    let args = &x.asked.contract.body[b].args;
    if args.len() != 3 {
        return Err(other);
    }
    let OperandWire::Extended { init, .. } = &args[1] else {
        return Err(other);
    };
    if *init >= x.asked.contract.inputs.len() as u64 {
        return Err(other);
    }
    match window_of(&x.asked.contract.inputs[*init as usize], s) {
        Some(own) if own.size == size && own.had.is_none() => Ok(Some(own)),
        _ => Err(other),
    }
}

/// The window is of that size, and there is none where the size is 0. An attention's rows all stand
/// together only where no window begins behind the old positions, so its port has to count them by
/// a sum.
spec fn sees_so(own: Option<WindowSeen>, size: u64) -> bool {
    match own {
        Some(w) => w.size == size && 0 < size && w.had is None,
        None => size == 0,
    }
}

/// The number of the launch by which the port of the keys counts the live requests.
fn served_by(x: NodesAsked<'_>, b: usize) -> Option<u64>
    requires
        x.right() && b < x.who.nodes@.len(),
{
    let args = &x.asked.contract.body[b].args;
    if args.len() != 3 {
        return None;
    }
    let OperandWire::Extended { init, .. } = &args[1] else {
        return None;
    };
    if *init >= x.asked.contract.inputs.len() as u64 {
        return None;
    }
    match &x.asked.contract.inputs[*init as usize].pin {
        Some(pin) => is_param(&pin.count),
        None => None,
    }
}

// ---------------------------------------------------------------- What the kernel's types say
/// The arrays of the call, by their sizes.
#[derive(Clone, Copy)]
struct CallSizes {
    /// Rows of a step.
    rows: u64,
    /// Requests that the tables have.
    requests: u64,
    /// Pages that are listed of a request.
    listed: u64,
    /// Pages of the pool.
    pages: u64,
    /// Positions of a page.
    page: u64,
    /// Numbers of a head.
    dim: u64,
}

impl CallSizes {
    /// They are the kernel's.
    spec fn are_of(self, call: PinnedCall) -> bool {
        let z = sizes_of(call);
        &&& z.rows == self.rows && z.requests == self.requests && z.listed == self.listed
        &&& z.pages == self.pages && z.page == self.page && z.dim == self.dim
    }
}

/// The sizes of an attention's call.
fn sizes(call: &PinnedCall) -> (r: Result<CallSizes, No>)
    ensures
        r matches Ok(z) ==> is_attention(*call, sizes_of(*call)) ==> z.are_of(*call) && z.requests
            < u64::MAX && call.inputs@[2].spec().shape == seq![z.requests, z.listed]
            && call.inputs@[3].spec().shape == seq![z.requests] && call.inputs@[4].spec().shape
            == seq![(z.requests + 1) as u64] && pool_for(*call).shape == seq![
            z.pages,
            z.page,
            2,
            1,
            z.dim,
        ],
{
    let other = "a call that is no attention over pages";
    let of = &call.inputs;
    if of.len() != 5 || of[0].shape.len() != 3 || of[1].shape.len() != 5 || of[2].shape.len() != 2
        || of[3].shape.len() != 1 || of[4].shape.len() != 1 {
        return Err(other);
    }
    let (q, p, l) = (&of[0].shape, &of[1].shape, &of[2].shape);
    let z = CallSizes {
        rows: q[0],
        requests: l[0],
        listed: l[1],
        pages: p[0],
        page: p[1],
        dim: p[4],
    };
    if z.requests == u64::MAX || of[3].shape[0] != z.requests || of[4].shape[0] != z.requests + 1
        || q[2] != z.dim {
        return Err(other);
    }
    proof {
        assert(of@[2].shape@ =~= seq![z.requests, z.listed]);
        assert(of@[3].shape@ =~= seq![z.requests]);
        assert(of@[4].shape@ =~= seq![(z.requests + 1) as u64]);
    }
    Ok(z)
}

// ---------------------------------------------------------------- The node
/// **What the check has found of the module and of the contract**, for the proof.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct AttentionFound {
    /// The note's kernel.
    call: PinnedCall,
    /// Its words.
    words: Seq<u64>,
    /// The queries, the pool that the call reads, and the three tables.
    given: (Val, Val, Val, Val, Val),
    /// The store's pool, slots, keys and values.
    stored: (Val, Val, Val, Val),
    /// The sizes.
    z: CallSizes,
    /// The pool and the tables.
    s: PagedSeen,
    /// The tables with the slots.
    t: TablesSeen,
    /// The table of the slots.
    table: TableSeen,
    /// The two operands.
    halves: ((nat, nat, Affine), (nat, nat, Affine)),
    /// The note of the store.
    store: LoweringNote,
}

impl AttentionFound {
    /// What the call is given.
    spec fn arrays(self, f: ModuleValues) -> AttentionArrays {
        let (queries, pool, pages, lens, starts) = self.given;
        AttentionArrays {
            queries: (f.m)(queries),
            pool: (f.m)(pool),
            pages: (f.m)(pages),
            lens: (f.m)(lens),
            starts: (f.m)(starts),
        }
    }

    /// The store of the step, whose pool is `pool` of type `t`.
    spec fn store_into(self, f: ModuleValues, chip: int, (t, pool): (Ty, HloMeaning)) -> PoolStore {
        let (old, slots, keys, values) = self.stored;
        PoolStore {
            at: StoredRows {
                pool: self.s.pool.array(),
                t,
                format: Element::Bf16,
                table: self.table.at.array(),
                words: self.table.words,
                rows: self.z.rows,
                pages: param_sum(self.t.pages),
            },
            chip,
            result: 0,
            pool: (0, old.0 as int),
            table: (self.table.take as int, self.table.value.0 as int),
            kept: StoreArrays {
                pool,
                slots: (f.m)(slots),
                keys: (f.m)(keys),
                values: (f.m)(values),
            },
        }
    }

    /// As the proof of a node takes it, for a kernel with one key head.
    spec fn at(self, f: ModuleValues, chip: int) -> AttentionAt {
        let (x, old) = (self.arrays(f), self.stored.0);
        AttentionAt {
            z: sizes_of(self.call),
            calls: |w: RunStart| the_call(self.call, x, w, chip),
            words: attr_words(self.words),
            x,
            chip,
            s: self.s,
            t: self.t,
            store: self.store_into(f, chip, (f.ty(old), (f.m)(old))),
            keys: self.halves.0,
            values: self.halves.1,
        }
    }
}

/// **Whether node `b` is the attention that its note says**: with the contract's words, of the
/// query, the pool's old rows and the step's own ones that the contract names.
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
pub(crate) fn check_attended(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].note < x.f.noted().len(),
        *note == x.f.noted()[x.who.nodes@[b as int].note as int],
        note.holds(x.f.values()) && note is Attended && !x.held().is_everywhere(b as int)
            && x.held().tokens_of(b as int) is None,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    proof {
        reveal(ProvedOperator::stands);
    }
    let LoweringNote::Attended { words, call, queries, pool, pages, lens, starts, value } =
        note else {
        return Err("a node whose note is no attention's");
    };
    if !listed_attention(call) {
        return Err(UNLISTED);
    }
    let z = sizes(call)?;
    let given = (*queries, *pool, *pages, *lens, *starts);
    let of = (ProvedOperator::Attention, words);
    let found = check_reading(x, b, of, (Ghost(*call), given, *value), (z, 0), asks)?;
    proof {
        let (h, g) = (x.held(), found@);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, b as int) implies u.node_owed(
            b as int,
        ) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            lemma_found_owes(x, u, b as int, *note, g, asks@);
        }
        reveal(node_right);
    }
    Ok(())
}

/// **Whether node `b` is the operator `of` of what a call reads of the pool that the step's own
/// store left**, for a call that is given these arrays and whose rows are `value`: the query, the
/// pool's old rows and the step's own ones are those that the contract names. What the call makes
/// of them is not asked here.
///
/// # Errors
/// What of the node, of the text or of the contract is another, by its name.
#[allow(clippy::type_complexity, reason = "the call's arrays, and beside them what only the proof has of it")]
fn check_reading(
    x: NodesAsked<'_>,
    b: usize,
    (of, words): (ProvedOperator, &Vec<u64>),
    (call, given, value): (Ghost<PinnedCall>, (Val, Val, Val, Val, Val), Val),
    (z, size): (CallSizes, u64),
    asks: &mut Vec<PortAsked>,
) -> (r: Result<Ghost<AttentionFound>, No>)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r matches Ok(g) ==> {
            let f = x.f.values();
            &&& g@.call == call@ && g@.words == words@ && g@.given == given && g@.z == z
            &&& sees_so(g@.s.window, size)
            &&& x.who.nodes@[b as int].at == (ValueSeen {
                value,
                bits_of: None,
                of: SeenAs::Itself,
            })
            &&& x.asked.contract.body@[b as int].args@.len() == 3 && x.who.nodes@[b as int].chip
                < x.f.it().chips
            &&& is_seen(x, b as int, g@) && head_right(x.held(), b as int, of, words@, z.rows)
            &&& operand_right(
                x.held(),
                final(asks)@,
                b as int,
                0,
                read_so(f, OperatorInput::Rows(given.0), None),
            )
            &&& forall|u: Lowered| #[trigger] x.held().is_unit(u) ==> lies_right(x, u, b as int, g@)
        },
{
    let (queries, pool, pages, lens, starts) = given;
    check_head(x, b, of, words, z.rows, value)?;
    let node = &x.asked.contract.body[b];
    let chip = x.who.nodes[b].chip;
    if node.args.len() != 3 {
        return Err("an attention that has not a query, keys and values");
    }
    if x.who.nodes[b].at.bits_of.is_some() {
        return Err("numbers that were computed, marked as the bits of others");
    }
    // What the step stored before the call.

    let notes = x.f.notes();
    let Some(n) = store_of(notes, pool) else {
        return Err("an attention over a pool that no store of the step left");
    };
    let LoweringNote::Stored { rows, pool: old, slots, keys, values, value: _ } = &notes[n] else {
        return Err("an attention over a pool that no store of the step left");
    };
    if *rows != z.rows {
        return Err("a store of another number of rows than the attention's");
    }
    let (_, pool_at) = find_array(x, *old, chip)?;
    let (_, table) = find_array(x, pages, chip)?;
    let (_, lens_at) = find_array(x, lens, chip)?;
    let (_, starts_at) = find_array(x, starts, chip)?;
    if !is_index(table.element) || !is_index(lens_at.element) || !is_index(starts_at.element) {
        return Err("tables that are no index words");
    }
    proof {
        reveal(all_hold);
        assert(notes@[n as int].holds(x.f.values()));
        reveal(LoweringNote::holds);
    }
    let slots_at = find_table(x.asked, (x.steps.whole(), x.steps), chip, *slots, *rows)?;
    // By which numbers of the launch the contract counts.

    let other = "a step whose rows, requests or pages no number of the launch counts";
    let contract = x.asked.contract;
    let (Some(live), Some(served), Some(on)) = (
        is_param(&contract.items.linear),
        served_by(x, b),
        pages_of(&contract.events[0].writes, pool_at.buffer.0),
    ) else {
        return Err(other);
    };
    let all = PagedSeen {
        pool: pool_at,
        format: Element::Bf16,
        powers: None,
        table,
        lens: lens_at,
        starts: starts_at,
        rows: live,
        served,
        requests: z.requests,
        listed: z.listed,
        pages: z.pages,
        page: z.page,
        dim: z.dim,
        heads: 1,
        head: z.dim,
        line: None,
        window: None,
    };
    let t = TablesSeen {
        lens: lens_at,
        starts: starts_at,
        table,
        slots: slots_at.at,
        rows: live,
        served,
        pages: on,
        requests: z.requests,
        listed: z.listed,
        page: z.page,
    };
    let own = SlotWords { table: slots_at.at, rows: live, pages: on, positions: z.page };
    let requests = SlotWords { pages: served, ..own };
    if !contract.items.words.is_empty() || !check_numbers(x.asked, &own, z.rows, z.pages)
        || !check_numbers(x.asked, &requests, z.rows, z.requests) {
        return Err("more rows, requests or pages than the arrays have");
    }
    if !asks_all(&own, x.asked.facts, z.rows) {
        return Err("a contract that does not ask of the slots what a store needs");
    }
    let window = window_seen(x, b, &all, size)?;
    let s = PagedSeen { window, ..all };
    match window {
        Some(own) => {
            let front = Front { whole: own.whole, first: own.first };
            check_step(x.asked.facts, &t, Some(front))?;
            check_window(x.asked.facts, &t, front, &own, z.rows)?;
        },
        None => check_step(x.asked.facts, &t, None)?,
    }
    let first = check_half(x, b, (&s, 0), *keys, z.rows)?;
    let second = check_half(x, b, (&s, 1), *values, z.rows)?;
    check_operand(x, (b, 0), OperatorInput::Rows(queries), (None, None), asks)?;
    let ghost g = AttentionFound {
        call: call@,
        words: words@,
        given,
        stored: (*old, *slots, *keys, *values),
        z,
        s,
        t,
        table: slots_at,
        halves: (first@, second@),
        store: notes@[n as int],
    };
    Ok(Ghost(g))
}

/// What the note of node `b` says of the call of a kernel with one key head.
spec fn is_noted(x: NodesAsked<'_>, b: int, note: LoweringNote, g: AttentionFound) -> bool {
    &&& is_listed_with(g.call.kernel(), sizes_of(g.call).dim) && note.holds(x.f.values())
    &&& note matches LoweringNote::Attended {
        words,
        call,
        queries,
        pool,
        pages,
        lens,
        starts,
        value,
    } && words@ == g.words && call == g.call && (queries, pool, pages, lens, starts) == g.given
        && x.who.nodes@[b].at == (ValueSeen { value, bits_of: None, of: SeenAs::Itself })
    &&& is_attention(g.call, sizes_of(g.call)) ==> g.z.are_of(g.call) && g.z.requests < u64::MAX
        && g.call.inputs@[2].spec().shape == seq![g.z.requests, g.z.listed]
        && g.call.inputs@[3].spec().shape == seq![g.z.requests] && g.call.inputs@[4].spec().shape
        == seq![(g.z.requests + 1) as u64] && pool_for(g.call).shape == seq![
        g.z.pages,
        g.z.page,
        2,
        1,
        g.z.dim,
    ]
}

/// What was found, in the words of a check: every line is one that `check_reading` asked.
spec fn is_seen(x: NodesAsked<'_>, b: int, g: AttentionFound) -> bool {
    let (f, chip) = (x.f.values(), x.who.nodes@[b].chip);
    let (queries, pool, pages, lens, starts) = g.given;
    let (old, slots, keys, values) = g.stored;
    let facts = read_asserts(x.asked.facts@);
    let own = SlotWords {
        table: g.table.at,
        rows: g.t.rows,
        pages: g.t.pages,
        positions: g.z.page,
    };
    &&& g.store.holds(f)
    &&& g.store == (LoweringNote::Stored {
        rows: g.z.rows,
        pool: old,
        slots,
        keys,
        values,
        value: pool,
    })
    &&& g.s == (PagedSeen {
        pool: g.s.pool,
        format: Element::Bf16,
        powers: None,
        table: g.t.table,
        lens: g.t.lens,
        starts: g.t.starts,
        rows: g.t.rows,
        served: g.t.served,
        requests: g.z.requests,
        listed: g.z.listed,
        pages: g.z.pages,
        page: g.z.page,
        dim: g.z.dim,
        heads: 1,
        head: g.z.dim,
        line: None,
        window: g.s.window,
    })
    &&& g.s.window matches Some(w) ==> 0 < w.size
    &&& g.t.requests == g.z.requests && g.t.listed == g.z.listed && g.t.page == g.z.page
        && g.t.slots == g.table.at
    &&& (g.t.table.element is I32 || g.t.table.element is I64) && (g.t.lens.element is I32
        || g.t.lens.element is I64) && (g.t.starts.element is I32 || g.t.starts.element is I64)
    &&& g.s.pool.element == f.ty(old).element
    &&& read_linear(x.asked.contract.items.linear) == param_sum(g.t.rows)
        && x.asked.contract.items.words@.len() == 0
    &&& numbers_fit(facts, own, g.z.rows as int, g.z.pages as int) && numbers_fit(
        facts,
        SlotWords { pages: g.t.served, ..own },
        g.z.rows as int,
        g.z.requests as int,
    )
    &&& super::pool::facts::in_live_pages(own, facts) && super::pool::facts::all_apart(own, facts)
        && super::pool::facts::past_negative(own, facts, g.z.rows as int)
    &&& 0 < g.t.requests && 0 < g.t.listed && 0 < g.t.page
    &&& forall|m: Mem, args: Args| #[trigger]
        ints_hold(facts, m, args) && g.t.has_numbers(args) && g.t.on(args) <= g.t.requests
            && g.t.live(args) <= g.z.rows ==> step_fits(g.t, m, args) && window_right(
            g.s,
            g.t,
            m,
            args,
        )
    &&& is_table(
        x.f.it().program(),
        read_launch(*x.asked.launch),
        f,
        g.table,
        slots,
        g.z.rows,
        chip as int,
    )
}

/// The same of one unit: where its arrays lie, and what its two operands go on with.
spec fn lies_right(x: NodesAsked<'_>, u: Lowered, b: int, g: AttentionFound) -> bool {
    let (f, chip) = (x.f.values(), x.who.nodes@[b].chip as int);
    let (_, _, pages, lens, starts) = g.given;
    let (old, _, keys, values) = g.stored;
    &&& is_array(u, (f.m)(old), g.s.pool, chip, f.ty(old).shape)
    &&& is_array(u, (f.m)(pages), g.t.table, chip, f.ty(pages).shape)
    &&& is_array(u, (f.m)(lens), g.t.lens, chip, f.ty(lens).shape)
    &&& is_array(u, (f.m)(starts), g.t.starts, chip, f.ty(starts).shape)
    &&& goes_on(u, b, g.halves.0, (g.s, 0), (g.z.rows, chip), (f.m)(keys))
    &&& goes_on(u, b, g.halves.1, (g.s, 1), (g.z.rows, chip), (f.m)(values))
}

/// **What was found is an attention node behind the step's own store**, in one unit.
proof fn lemma_found_owes(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    note: LoweringNote,
    g: AttentionFound,
    asks: Seq<PortAsked>,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().given(u, asks, b),
        x.held().is_unit(u) && is_noted(x, b, note, g) && is_seen(x, b, g) && lies_right(
            x,
            u,
            b,
            g,
        ),
        x.who.nodes@[b].note < x.f.noted().len() && note
            == x.f.noted()[x.who.nodes@[b].note as int],
        sees_so(g.s.window, 0),
        x.asked.contract.body@[b].args@.len() == 3 && x.who.nodes@[b].chip < x.f.it().chips,
        head_right(x.held(), b, ProvedOperator::Attention, g.words, g.z.rows),
        operand_right(
            x.held(),
            asks,
            b,
            0,
            read_so(x.f.values(), OperatorInput::Rows(g.given.0), None),
        ),
    ensures
        u.node_owed(b),
{
    reveal(read_operand);
    reveal(ProvedOperator::stands);
    let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b].chip as int);
    let at = g.at(f, chip);
    lemma_unit(h, u);
    assert(u.rd.codecs == u.sem.codecs && u.p == x.f.it().program()) by {
        reveal(HeldAgainst::is_unit);
    }
    assert(u.k.body[b] == read_body_node(h.c.body@[b]));
    lemma_all_there(x, u, b, note, g);
    assert(is_found(u, b, 0, OperandMeaning::Rows((f.m)(g.given.0)))) by {
        reveal(operand_right);
    }
    assert(u.nodes[b].chip == chip);
    lemma_found_one(u, b, 0, OperandMeaning::Rows((f.m)(g.given.0)));
    reveal(head_right);
    lemma_is_operator::<Attend>(u.sem, u.k.body[b].op, attr_words(g.words));
    lemma_has_shape(u, b, g.z.rows as int, type_seen(f, x.who.nodes@[b].at));
    lemma_attention_owes(u, b, at, g.call, g.z.rows as int);
}

/// The call, the arrays, the tables and the two operands that such a node rests on.
proof fn lemma_all_there(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    note: LoweringNote,
    g: AttentionFound,
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().is_unit(u),
        is_noted(x, b, note, g) && is_seen(x, b, g) && lies_right(x, u, b, g),
        sees_so(g.s.window, 0) && x.who.nodes@[b].chip < x.f.it().chips,
        x.who.nodes@[b].note < x.f.noted().len() && note
            == x.f.noted()[x.who.nodes@[b].note as int],
    ensures
        ({
            let at = g.at(x.f.values(), x.who.nodes@[b].chip as int);
            &&& text_there(u, b, at, g.call) && arrays_there(u, at) && tables_said(u, at)
            &&& half_there(u, b, at, 0) && half_there(u, b, at, 1)
        }),
{
    let f = x.f.values();
    let at = g.at(f, x.who.nodes@[b].chip as int);
    lemma_text(x, u, b, note, g);
    lemma_arrays(x, u, b, note, g);
    assert(is_pool(f.ty(g.stored.0)) && g.z.are_of(g.call)) by {
        reveal(LoweringNote::holds);
    }
    lemma_said(x, u, b, g, at, (f.ty(g.stored.0), (f.m)(g.stored.0)));
    lemma_half_there(u, b, at, 0);
    lemma_half_there(u, b, at, 1);
}

/// The call in the text.
proof fn lemma_text(x: NodesAsked<'_>, u: Lowered, b: int, note: LoweringNote, g: AttentionFound)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().is_unit(u),
        is_noted(x, b, note, g) && is_seen(x, b, g) && x.who.nodes@[b].chip < x.f.it().chips,
        sees_so(g.s.window, 0),
        x.who.nodes@[b].note < x.f.noted().len() && note
            == x.f.noted()[x.who.nodes@[b].note as int],
    ensures
        text_there(u, b, g.at(x.f.values(), x.who.nodes@[b].chip as int), g.call),
        is_attention(g.call, sizes_of(g.call)) && x.f.values().ty(g.stored.0) == pool_for(g.call),
{
    let (h, f, chip) = (x.held(), x.f.values(), x.who.nodes@[b].chip as int);
    let at = g.at(f, chip);
    lemma_unit(h, u);
    reveal(LoweringNote::holds);
    assert(calls_for(g.call, at.words, at.x, u.nodes[b].m));
    assert(is_attention(g.call, sizes_of(g.call))) by {
        reveal(calls_for);
    }
    assert forall|w: RunStart|
        w.kernels == u.rd.kernels && w.decode == decoded_by(u.rd) implies #[trigger] kernel_attends(
        w,
        g.call,
    ) by {
        reveal(HeldAgainst::is_unit);
        reveal(kernels_keep);
        assert(note.asks(u.rd));
    }
    reveal(text_there);
}

/// The three tables that the call is given are of the kernel's types.
proof fn lemma_tables_typed(x: NodesAsked<'_>, b: int, note: LoweringNote, g: AttentionFound)
    requires
        x.right() && is_noted(x, b, note, g),
    ensures
        x.f.values().ty(g.given.2) == g.call.inputs@[2].spec(),
        x.f.values().ty(g.given.3) == g.call.inputs@[3].spec(),
        x.f.values().ty(g.given.4) == g.call.inputs@[4].spec(),
{
    let f = x.f.values();
    let (_, _, pages, lens, starts) = g.given;
    let w = arbitrary::<RunStart>();
    lemma_has_types(x.steps);
    reveal(LoweringNote::holds);
    reveal(calls_for);
    reveal(typed_as);
    reveal(has_types);
    assert((f.m)(pages)(w).ty == f.ty(pages));
    assert((f.m)(lens)(w).ty == f.ty(lens));
    assert((f.m)(starts)(w).ty == f.ty(starts));
}

/// The arrays.
proof fn lemma_arrays(x: NodesAsked<'_>, u: Lowered, b: int, note: LoweringNote, g: AttentionFound)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().is_unit(u),
        is_noted(x, b, note, g) && is_seen(x, b, g) && lies_right(x, u, b, g),
        is_attention(g.call, sizes_of(g.call)) && x.f.values().ty(g.stored.0) == pool_for(g.call),
    ensures
        arrays_there(u, g.at(x.f.values(), x.who.nodes@[b].chip as int)),
{
    let (f, chip) = (x.f.values(), x.who.nodes@[b].chip as int);
    let at = g.at(f, chip);
    lemma_tables_typed(x, b, note, g);
    assert(0 < g.z.dim) by {
        reveal(is_attention);
    }
    vstd::arithmetic::mul::lemma_mul_basics(g.z.dim as int);
    lemma_arrays_lie(u, at, f.ty(g.stored.0).shape);
}

/// The pool from before the step and the tables, each whole where the contract has it, are the
/// arrays that a node rests on.
proof fn lemma_arrays_lie(u: Lowered, at: AttentionAt, shape: Seq<u64>)
    requires
        ({
            let (s, x) = (at.s, at.x);
            &&& is_array(u, at.before().pool, s.pool, at.chip, shape)
            &&& shape == seq![s.pages, s.page, 2, s.heads, s.head]
            &&& s.dim == s.heads * s.head && 0 < s.heads && 0 < s.head && s.line is None
            &&& s.window matches Some(w) ==> 0 < w.size
            &&& is_array(u, x.pages, s.table, at.chip, seq![s.requests, s.listed])
            &&& is_array(u, x.lens, s.lens, at.chip, seq![s.requests])
            &&& is_array(u, x.starts, s.starts, at.chip, seq![(s.requests + 1) as u64])
            &&& 0 < s.requests < u64::MAX && 0 < s.page
            &&& s.format is Bf16 && s.powers is None && s.pool.element is U16
            &&& !float_format(s.table.element) && !float_format(s.lens.element) && !float_format(
                s.starts.element,
            )
        }),
    ensures
        arrays_there(u, at),
{
    let chip = at.chip;
    reveal(is_array);
    assert forall|half: int| 0 <= half < 2 implies #[trigger] holds_pool(
        u,
        at.s.rows(half),
        at.before(),
        chip,
    ) && paged_types(at.s.rows(half)) by {
        let p = at.s.rows(half);
        assert(pool_shape(p) =~= shape);
        assert(paged_types(p)) by {
            reveal(paged_types);
        }
        assert(holds_pool(u, p, at.before(), chip)) by {
            reveal(holds_pool);
            reveal(numbers_of);
        }
    }
    reveal(arrays_there);
}

/// What the contract says of the tables, whatever the call is: for a pool of a type `t` with the
/// pages that were found, as which the node's proof takes it.
proof fn lemma_said(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    g: AttentionFound,
    at: AttentionAt,
    (t, pool): (Ty, HloMeaning),
)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.held().is_unit(u) && is_seen(x, b, g),
        at.s == g.s && at.t == g.t && at.store == g.store_into(
            x.f.values(),
            x.who.nodes@[b].chip as int,
            (t, pool),
        ),
        is_pool(t) && t.shape[0] == g.z.pages && t.shape[1] == g.z.page,
        t.element is U16 && g.s.pool.element is U16 && g.z.requests < u64::MAX,
    ensures
        tables_said(u, at),
{
    let (f, facts) = (x.f.values(), read_asserts(x.asked.facts@));
    let own = SlotWords {
        table: g.table.at,
        rows: g.t.rows,
        pages: g.t.pages,
        positions: g.z.page,
    };
    lemma_unit(x.held(), u);
    x.asked.lemma_reads();
    assert(u.p == x.f.it().program()) by {
        reveal(HeldAgainst::is_unit);
    }
    assert(at.store.at.typed()) by {
        reveal(StoredRows::typed);
        reveal(is_table);
    }
    assert(table_lies(u.p, u.k, at.store)) by {
        reveal(is_table);
        reveal(table_lies);
    }
    lemma_store_said(u.k, own, at.store.at);
    assert forall|m: Mem, args: Args| #[trigger]
        ints_hold(u.k.events[0].int_pre, m, args) implies launch_right(at, m, args) by {
        reveal(numbers_fit);
    }
    reveal(tables_said);
}

} // verus!
