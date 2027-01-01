//! **The four nodes of a recurrent layer, by one note** ([`LoweringNote::Stepped`]). The text has
//! one call of a pinned kernel. Of the contract's four nodes only the last, what the rows read, is
//! a value of the text; the others have the values that the call's own words give them
//! ([`crate::proofs::recurrent_nodes`]), and the walk says which of them a node is
//! ([`super::unit::SeenAs`]).
//!
//! Here is the call of such a node by the module's values (`step_in`), which the state's port
//! (`carried`), the outputs and the bytes speak of too.
use super::asked::{is_number, No};
use super::carried::check_carry;
use super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::held::*;
#[cfg(verus_keep_ghost)]
use super::held::node_right; // explicit: the core has a word of that name too
use super::nodes::{check_head, check_operand, same_operator};
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use super::noted::is_found;
#[cfg(verus_keep_ghost)]
use super::step_owed::*;
#[cfg(verus_keep_ghost)]
use super::unit::kernels_keep;
use super::unit::SeenAs;
use crate::builder::same_shape;
use crate::emit::{recurrent::StepOperands, OperatorInput};
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::emit::recurrent::sizes_said;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::world, unit::*, wire::*, RunStart};
use crate::proofs::operators::{known_operator, ProvedOperator};
use crate::proofs::recurrent_nodes::InStep;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::decoded_by, compose::*, recurrent_call::*, recurrent_nodes::*, recurrent_rows::*,
    recurrent_step::*, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_plan_schema::data::OperandWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use vstd::prelude::*;

verus! {

/// The call that a node lives in: what it is given, and its sizes. It has no list, so that a node's
/// place can be copied; the check holds it against the note.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CallSeen {
    /// The operands of the call.
    pub operands: StepOperands,
    /// The rows of the step.
    pub rows: u64,
    /// The requests that its tables speak of.
    pub requests: u64,
    /// The memories of the store.
    pub units: u64,
    /// Heads of queries and of keys.
    pub key_heads: u64,
    /// Heads of values.
    pub value_heads: u64,
    /// Numbers of a query or key head.
    pub key: u64,
    /// Numbers of a value head.
    pub value: u64,
    /// Inputs of each channel that a request keeps.
    pub taps: u64,
    /// What is added under the root of a length, as a quotient.
    pub epsilon: (u64, u64),
}

impl CallSeen {
    /// The sizes, as the words of the kernel have them.
    pub(crate) open spec fn sizes(self) -> StepKernelSizes {
        StepKernelSizes {
            rows: self.rows as int,
            requests: self.requests as int,
            units: self.units as int,
            key_heads: self.key_heads as int,
            value_heads: self.value_heads as int,
            key: self.key as int,
            value: self.value as int,
            taps: self.taps as int,
            epsilon: (self.epsilon.0 as int, self.epsilon.1 as int),
        }
    }
}

/// The arrays that the call is given, of a module with these values.
pub(crate) open spec fn step_arrays(f: ModuleValues, x: StepOperands) -> StepArrays {
    StepArrays {
        rows: (f.m)(x.rows),
        write: (f.m)(x.write),
        forget: (f.m)(x.forget),
        kept: (f.m)(x.kept),
        memories: (f.m)(x.memories),
        weight: (f.m)(x.weight),
        weight_ty: f.ty(x.weight),
        rate: (f.m)(x.rate),
        bias: (f.m)(x.bias),
        from: (f.m)(x.from),
        to: (f.m)(x.to),
        has: (f.m)(x.has),
        starts: (f.m)(x.starts),
    }
}

/// The module has each operand of the call.
pub(crate) open spec fn has_step_operands(f: ModuleValues, x: StepOperands) -> bool {
    &&& f.has(x.rows) && f.has(x.write) && f.has(x.forget) && f.has(x.kept) && f.has(x.memories)
    &&& f.has(x.weight) && f.has(x.rate) && f.has(x.bias) && f.has(x.from) && f.has(x.to)
    &&& f.has(x.has) && f.has(x.starts)
}

/// **The call on chip `chip`, in run `w`**, of a module with these values.
pub(crate) open spec fn step_in(
    f: ModuleValues,
    z: StepKernelSizes,
    x: StepOperands,
    w: RunStart,
    chip: int,
) -> RecurrentCall {
    the_step(z, step_arrays(f, x), w, chip)
}

// ---------------------------------------------------------------- The call of a note
/// The call that a note speaks of, as the place of a node has it.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn seen_call(note: &LoweringNote) -> (r: Option<CallSeen>)
    ensures
        r matches Some(s) ==> (note matches LoweringNote::Stepped {
            conv,
            delta,
            call,
            operands,
            ..
        } && s.operands == operands && s.sizes() == sizes_said(*call, conv@, delta@) && conv@.len()
            == 3 && delta@.len() == 7),
{
    let LoweringNote::Stepped { conv, delta, call, operands, .. } = note else {
        return None;
    };
    if conv.len() != 3 || delta.len() != 7 || call.inputs.len() != 12 {
        return None;
    }
    let (rows, requests, units) = (
        &call.inputs[0].shape,
        &call.inputs[3].shape,
        &call.inputs[4].shape,
    );
    if rows.is_empty() || requests.is_empty() || units.is_empty() {
        return None;
    }
    Some(
        CallSeen {
            operands: *operands,
            rows: rows[0],
            requests: requests[0],
            units: units[0],
            key_heads: delta[0],
            value_heads: delta[1],
            key: delta[2],
            value: delta[3],
            taps: conv[1],
            epsilon: (delta[4], delta[5]),
        },
    )
}

/// Whether the two are one call.
pub(crate) fn same_call(a: &CallSeen, b: &CallSeen) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    let (x, y) = (&a.operands, &b.operands);
    let rows = x.rows.0 == y.rows.0 && x.write.0 == y.write.0 && x.forget.0 == y.forget.0;
    let stores = x.kept.0 == y.kept.0 && x.memories.0 == y.memories.0;
    let weights = x.weight.0 == y.weight.0 && x.rate.0 == y.rate.0 && x.bias.0 == y.bias.0;
    let tables = x.from.0 == y.from.0 && x.to.0 == y.to.0 && x.has.0 == y.has.0 && x.starts.0
        == y.starts.0;
    let sizes = a.rows == b.rows && a.requests == b.requests && a.units == b.units && a.key_heads
        == b.key_heads && a.value_heads == b.value_heads && a.key == b.key && a.value == b.value
        && a.taps == b.taps && a.epsilon.0 == b.epsilon.0 && a.epsilon.1 == b.epsilon.1;
    rows && stores && weights && tables && sizes
}

/// The numbers in a row of the kept inputs, of the mixed row and of the memory.
fn lengths(s: &CallSeen, channels: u64) -> (r: Option<(u64, u64, u64)>)
    requires
        channels == s.sizes().channels(),
    ensures
        r matches Some((kept, mixed, memory)) ==> {
            &&& kept == InStep::Kept.long(s.sizes()) && mixed == InStep::Mixed.long(s.sizes())
            &&& memory == InStep::Memory.long(s.sizes())
        },
{
    let kept = s.taps.checked_mul(channels)?;
    let memory = s.value_heads.checked_mul(s.value.checked_mul(s.key)?)?;
    Some((kept, channels, memory))
}

// ---------------------------------------------------------------- What the check has in hand
/// What the check of each of the four nodes has in hand: the note, its call, and the node's chip.
#[derive(Clone, Copy)]
struct StepHere<'a> {
    /// The note.
    note: &'a LoweringNote,
    /// Its call.
    own: CallSeen,
    /// The words of `coral/conv-step`.
    conv: &'a [u64],
    /// The words of `coral/gated-delta-read`.
    delta: &'a [u64],
    /// The numbers in a row of the kept inputs, the mixed row and the memory.
    longs: (u64, u64, u64),
}

impl StepHere<'_> {
    /// It is of node `b`'s own note, and all of one call.
    spec fn right(self, x: NodesAsked<'_>, b: int) -> bool {
        let n = x.who.nodes@[b].note;
        &&& x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].chip < x.f.it().chips
        &&& n < x.f.noted().len() && *self.note == x.f.noted()[n as int]
        &&& self.note.holds(x.f.values())
        &&& self.note matches LoweringNote::Stepped { conv, delta, call, operands, .. } && {
            &&& conv@ == self.conv@ && delta@ == self.delta@ && self.own.operands == operands
            &&& self.own.sizes() == sizes_said(*call, conv@, delta@)
        }
        &&& self.longs.0 == InStep::Kept.long(self.own.sizes())
        &&& self.longs.1 == InStep::Mixed.long(self.own.sizes())
        &&& self.longs.2 == InStep::Memory.long(self.own.sizes())
    }

    /// The arrays of the call.
    spec fn arrays(self, x: NodesAsked<'_>) -> StepArrays {
        step_arrays(x.f.values(), self.own.operands)
    }

    /// The call as the skeleton's lemmas take it, by the operand `on` of node `by`.
    spec fn step(self, x: NodesAsked<'_>, chip: int, (by, on): (int, GoesOn)) -> StepIn {
        let f = x.f.values();
        match *self.note {
            LoweringNote::Stepped { call, kept, memories, read, .. } => StepIn {
                call,
                z: self.own.sizes(),
                a: self.arrays(x),
                out: StepResults {
                    kept: (f.m)(kept),
                    memories: (f.m)(memories),
                    read: (f.m)(read),
                },
                chip,
                by,
                on,
            },
            _ => arbitrary(),
        }
    }
}

/// The first operand of node `b`, where it goes on from the row before.
pub(crate) open spec fn carry_of(u: Lowered, b: int) -> GoesOn {
    match u.k.body[b].args[0] {
        Operand::Carry { init, body, cont } => (init, body, cont),
        _ => arbitrary(),
    }
}

/// **The call is there in the unit**, once the state of one of its nodes is right.
proof fn lemma_step_there(
    x: NodesAsked<'_>,
    u: Lowered,
    b: int,
    here: StepHere<'_>,
    (by, part): (int, InStep),
)
    requires
        here.right(x, b) && x.held().is_unit(u),
        has_carry(u, by, carry_of(u, by)),
        carry_right(
            u,
            (here.own.sizes(), here.arrays(x), x.who.nodes@[b].chip as int),
            part,
            carry_of(u, by),
        ),
    ensures
        step_there(u, here.step(x, x.who.nodes@[b].chip as int, (by, carry_of(u, by)))),
        sizes_right(here.own.sizes()),
{
    let s = here.step(x, x.who.nodes@[b].chip as int, (by, carry_of(u, by)));
    lemma_unit(x.held(), u);
    assert(steps_by(s.call, s.z, s.a, s.out)) by {
        reveal(LoweringNote::holds);
    }
    assert(sizes_right(s.z)) by {
        reveal(steps_by);
        reveal(is_recurrent);
        reveal(sizes_right);
    }
    assert(here.note.asks(u.rd)) by {
        reveal(HeldAgainst::is_unit);
        reveal(kernels_keep);
    }
    assert forall|r: ProgramLaunch| u.happened(r) implies #[trigger] kernel_reads_the_memories(
        u.start(r),
        s.call,
    ) by {
        let w = u.start(r);
        assert(w.kernels == u.rd.kernels && w.decode == decoded_by(u.rd)) by {
            reveal(world);
        }
        assert(kernel_does_the_step(w, s.call));
        reveal(kernel_does_the_step);
    }
    reveal(carry_right);
    reveal(step_there);
}

// ---------------------------------------------------------------- A node inside the call
/// Whether node `j`, before node `b` and on its chip, is the one of this call that `part` says.
fn is_inside(x: NodesAsked<'_>, b: usize, j: u64, part: InStep, own: &CallSeen) -> (r: bool)
    requires
        x.right() && b < x.who.nodes@.len(),
    ensures
        r ==> j < b && x.who.nodes@[j as int].chip == x.who.nodes@[b as int].chip,
        r ==> forall|u: Lowered| #[trigger]
            x.held().is_unit(u) ==> u.nodes[j as int] == (NodePlace {
                chip: x.who.nodes@[b as int].chip as int,
                m: in_step(own.sizes(), step_arrays(x.f.values(), own.operands), part),
            }),
{
    if j >= b as u64 {
        return false;
    }
    let seen = &x.who.nodes[j as usize];
    let same = match seen.at.of {
        SeenAs::InStep(is, s) => same_part(is, part) && same_call(&s, own),
        _ => false,
    };
    if !same || seen.chip != x.who.nodes[b].chip {
        return false;
    }
    proof {
        assert forall|u: Lowered| #[trigger] x.held().is_unit(u) implies u.nodes[j as int] == (
        NodePlace {
            chip: x.who.nodes@[b as int].chip as int,
            m: in_step(own.sizes(), step_arrays(x.f.values(), own.operands), part),
        }) by {
            lemma_unit(x.held(), u);
        }
    }
    true
}

/// Whether the two are one kind of node.
fn same_part(a: InStep, b: InStep) -> (r: bool)
    ensures
        r == (a == b),
{
    matches!(
        (a, b),
        (InStep::Kept, InStep::Kept)
        | (InStep::Mixed, InStep::Mixed)
        | (InStep::Memory, InStep::Memory)
    )
}

/// Whether node `b`, which no operation makes, is this operator with these words, and has a row of
/// `long` numbers for each item.
fn check_inside_head(
    x: NodesAsked<'_>,
    b: usize,
    of: ProvedOperator,
    words: &[u64],
    (rows, long): (u64, u64),
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        x.who.nodes@[b as int].chip < x.f.it().chips,
        !(x.who.nodes@[b as int].at.of is ForSome),
        type_seen(x.f.values(), x.who.nodes@[b as int].at).shape == seq![rows, long],
    ensures
        r is Ok ==> head_right(x.held(), b as int, of, words@, rows),
{
    let node = &x.asked.contract.body[b];
    if node.op >= x.ops.len() as u64 {
        return Err("an operator that the plan has not");
    }
    let row = &x.ops[node.op as usize];
    let known = match known_operator(row.id.as_str()) {
        Some(known) => known,
        None => return Err("an operator that no note is written for yet"),
    };
    if !same_operator(of, known) || !same_shape(words, &row.attributes) {
        return Err("another operator than the node's, or with other words");
    }
    if x.steps.ty(x.who.nodes[b].at.value).is_none() {
        return Err("a value that the module has not");
    }
    if long > i64::MAX as u64 || !node.len.words.is_empty() || !is_number(
        &node.len.linear,
        long as i64,
    ) {
        return Err("a value of another length than the node's");
    }
    let most = x.asked.most_items()?;
    if most > rows {
        return Err("more items than the value has rows");
    }
    proof {
        x.lemma_head(b as int, of, words@, (rows, most));
    }
    Ok(())
}

// ---------------------------------------------------------------- The four nodes
/// Which body node the first operand of node `b` goes on from.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn goes_on_from(x: NodesAsked<'_>, b: usize) -> (r: Option<u64>)
    requires
        x.right() && b < x.asked.contract.body@.len(),
    ensures
        r matches Some(j) ==> x.asked.contract.body@[b as int].args@.len() > 0 && forall|u: Lowered|
         #[trigger]
            x.held().is_unit(u) ==> has_carry(u, b as int, carry_of(u, b as int)) && carry_of(
                u,
                b as int,
            ).1 == j,
{
    proof {
        reveal(read_operand);
    }
    let node = &x.asked.contract.body[b];
    if node.args.is_empty() {
        return None;
    }
    let OperandWire::Carry { body, .. } = &node.args[0] else {
        return None;
    };
    proof {
        assert forall|u: Lowered| #[trigger] x.held().is_unit(u) implies has_carry(
            u,
            b as int,
            carry_of(u, b as int),
        ) && carry_of(u, b as int).1 == *body by {
            lemma_unit(x.held(), u);
            assert(u.k.body[b as int] == read_body_node(x.held().c.body@[b as int]));
        }
    }
    Some(*body)
}

const OTHER_ORDER: No = "a node of a recurrent layer with other operands than its operator has";

/// What the note says of its call: the words count its channels, the module has the operands, and
/// the text has the call.
proof fn lemma_channels(x: NodesAsked<'_>, b: int, here: StepHere<'_>)
    requires
        here.right(x, b),
    ensures
        here.conv@.len() == 3 && here.delta@.len() == 7,
        here.conv@[0] == here.own.sizes().channels() && here.conv@[1] == here.own.sizes().taps,
        has_step_operands(x.f.values(), here.own.operands),
        exists|call: PinnedCall, out: StepResults| #[trigger]
            steps_by(call, here.own.sizes(), here.arrays(x), out),
        ({
            let (z, l) = (here.own.sizes(), here.longs);
            &&& in_step_type(z, InStep::Kept).shape == seq![here.own.rows, l.0]
            &&& in_step_type(z, InStep::Mixed).shape == seq![here.own.rows, l.1]
            &&& in_step_type(z, InStep::Memory).shape == seq![here.own.rows, l.2]
        }),
{
    reveal(LoweringNote::holds);
    let s = here.step(x, 0, arbitrary());
    assert(steps_by(s.call, here.own.sizes(), here.arrays(x), s.out));
}

/// The inputs that are kept behind the row.
fn check_kept_inputs(
    x: NodesAsked<'_>,
    b: usize,
    here: StepHere<'_>,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        here.right(x, b as int),
        x.who.nodes@[b as int].at.of == SeenAs::InStep(InStep::Kept, here.own),
        x.who.nodes@[b as int].at.bits_of is None,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> owed(x, final(asks)@, b as int),
{
    proof {
        reveal(read_operand);
    }
    proof {
        reveal(ProvedOperator::stands);
    }
    proof {
        lemma_channels(x, b as int, here);
    }
    let own = &here.own;
    let words = [here.conv[0], here.conv[1]];
    check_inside_head(x, b, ProvedOperator::ConvShift, &words, (own.rows, here.longs.0))?;
    if x.asked.contract.body[b].args.len() != 2 {
        return Err(OTHER_ORDER);
    }
    match goes_on_from(x, b) {
        Some(j) if j == b as u64 => {},
        _ => return Err(OTHER_ORDER),
    }
    check_carry(x, b, own, InStep::Kept)?;
    check_operand(x, (b, 1), OperatorInput::Rows(own.operands.rows), (None, None), asks)?;
    proof {
        let (h, f, all, n) = (x.held(), x.f.values(), asks@, b as int);
        let chip = x.who.nodes@[n].chip as int;
        let rows = OperandMeaning::Rows((f.m)(own.operands.rows));
        assert(attr_words(words@) =~= own.sizes().shift_words());
        reveal(owed);
        assert forall|u: Lowered| #[trigger] h.given(u, all, n) implies u.node_owed(n) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            let on = carry_of(u, n);
            lemma_unit(h, u);
            lemma_step_there(x, u, n, here, (n, InStep::Kept));
            assert(is_found(u, n, 1, rows)) by {
                reveal(operand_right);
            }
            assert(u.k.body[n] == read_body_node(h.c.body@[n]));
            reveal(head_right);
            lemma_kept_owed(u, here.step(x, chip, (n, on)), n, on);
        }
    }
    Ok(())
}

/// What the convolution makes of the row.
fn check_mixed(x: NodesAsked<'_>, b: usize, here: StepHere<'_>, asks: &mut Vec<PortAsked>) -> (r:
    Result<(), No>)
    requires
        here.right(x, b as int),
        x.who.nodes@[b as int].at.of == SeenAs::InStep(InStep::Mixed, here.own),
        x.who.nodes@[b as int].at.bits_of is None,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> owed(x, final(asks)@, b as int),
{
    proof {
        reveal(read_operand);
    }
    proof {
        reveal(ProvedOperator::stands);
    }
    proof {
        lemma_channels(x, b as int, here);
    }
    let own = &here.own;
    check_inside_head(x, b, ProvedOperator::ConvStep, here.conv, (own.rows, here.longs.1))?;
    if x.asked.contract.body[b].args.len() != 3 {
        return Err(OTHER_ORDER);
    }
    match goes_on_from(x, b) {
        Some(j) if is_inside(x, b, j, InStep::Kept, own) => {},
        _ => return Err("a convolution over other inputs than those that the call keeps"),
    }
    check_carry(x, b, own, InStep::Kept)?;
    check_operand(x, (b, 1), OperatorInput::Rows(own.operands.rows), (None, None), asks)?;
    let ghost was = asks@;
    check_operand(x, (b, 2), OperatorInput::Flat(own.operands.weight), (None, None), asks)?;
    proof {
        let (h, f, all, n) = (x.held(), x.f.values(), asks@, b as int);
        let chip = x.who.nodes@[n].chip as int;
        let rows = OperandMeaning::Rows((f.m)(own.operands.rows));
        let weight = OperandMeaning::Flat((f.m)(own.operands.weight));
        lemma_operand_kept(h, was, all, (n, 1), rows);
        let words = attr_words(here.conv@);
        reveal(owed);
        assert forall|u: Lowered| #[trigger] h.given(u, all, n) implies u.node_owed(n) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            let on = carry_of(u, n);
            lemma_unit(h, u);
            lemma_step_there(x, u, n, here, (n, InStep::Kept));
            lemma_products(own.sizes());
            assert(is_found(u, n, 1, rows) && is_found(u, n, 2, weight)) by {
                reveal(operand_right);
            }
            assert(u.k.body[n] == read_body_node(h.c.body@[n]));
            reveal(head_right);
            lemma_mixed_owed(u, here.step(x, chip, (n, on)), n, on, words);
        }
    }
    Ok(())
}

/// The memory behind the row.
fn check_memory(x: NodesAsked<'_>, b: usize, here: StepHere<'_>, asks: &mut Vec<PortAsked>) -> (r:
    Result<(), No>)
    requires
        here.right(x, b as int),
        x.who.nodes@[b as int].at.of == SeenAs::InStep(InStep::Memory, here.own),
        x.who.nodes@[b as int].at.bits_of is None,
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> owed(x, final(asks)@, b as int),
{
    proof {
        reveal(read_operand);
    }
    proof {
        reveal(ProvedOperator::stands);
    }
    proof {
        lemma_channels(x, b as int, here);
    }
    let (own, d) = (&here.own, here.delta);
    let words = [d[0], d[1], d[2], d[3], d[4], d[5]];
    check_inside_head(x, b, ProvedOperator::GatedDelta, &words, (own.rows, here.longs.2))?;
    if x.asked.contract.body[b].args.len() != 6 {
        return Err(OTHER_ORDER);
    }
    match goes_on_from(x, b) {
        Some(j) if j == b as u64 => {},
        _ => return Err(OTHER_ORDER),
    }
    let mixed = match &x.asked.contract.body[b].args[1] {
        OperandWire::Body(j) if is_inside(x, b, *j, InStep::Mixed, own) => *j,
        _ => return Err("a memory of another row than the one that the call mixes"),
    };
    check_carry(x, b, own, InStep::Memory)?;
    let v = &own.operands;
    // The two gates have one type, and so have the rate and the bias: only their places in the
    // contract tell which is which.
    let said = check_operand(x, (b, 2), OperatorInput::Rows(v.write), (None, None), asks);
    if said.is_err() {
        return Err("another write gate than the one that the contract names");
    }
    let ghost first = asks@;
    let said = check_operand(x, (b, 3), OperatorInput::Rows(v.forget), (None, None), asks);
    if said.is_err() {
        return Err("another forget gate than the one that the contract names");
    }
    let ghost second = asks@;
    let said = check_operand(x, (b, 4), OperatorInput::Flat(v.rate), (None, None), asks);
    if said.is_err() {
        return Err("another rate of forgetting than the one that the contract names");
    }
    let ghost third = asks@;
    let said = check_operand(x, (b, 5), OperatorInput::Flat(v.bias), (None, None), asks);
    if said.is_err() {
        return Err("another bias of forgetting than the one that the contract names");
    }
    proof {
        let (h, f, all, n) = (x.held(), x.f.values(), asks@, b as int);
        let chip = x.who.nodes@[n].chip as int;
        let write = OperandMeaning::Rows((f.m)(v.write));
        let forget = OperandMeaning::Rows((f.m)(v.forget));
        let (rate, bias) = (
            OperandMeaning::Flat((f.m)(v.rate)),
            OperandMeaning::Flat((f.m)(v.bias)),
        );
        lemma_prefix(first, second, all);
        lemma_operand_kept(h, first, all, (n, 2), write);
        lemma_operand_kept(h, second, all, (n, 3), forget);
        lemma_operand_kept(h, third, all, (n, 4), rate);
        assert(attr_words(words@) =~= own.sizes().delta_words());
        reveal(owed);
        assert forall|u: Lowered| #[trigger] h.given(u, all, n) implies u.node_owed(n) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            let on = carry_of(u, n);
            lemma_unit(h, u);
            lemma_step_there(x, u, n, here, (n, InStep::Memory));
            lemma_products(own.sizes());
            assert(is_found(u, n, 2, write) && is_found(u, n, 3, forget) && is_found(u, n, 4, rate)
                && is_found(u, n, 5, bias)) by {
                reveal(operand_right);
            }
            assert(u.k.body[n] == read_body_node(h.c.body@[n]));
            assert(u.k.body[n].args[1] == Operand::Body(mixed as nat));
            reveal(head_right);
            lemma_memory_owed(u, here.step(x, chip, (n, on)), n, on, mixed as nat);
        }
    }
    Ok(())
}

/// What the rows read, the one of the four that the text has.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn check_read(x: NodesAsked<'_>, b: usize, here: StepHere<'_>, asks: Ghost<Seq<PortAsked>>) -> (r:
    Result<(), No>)
    requires
        here.right(x, b as int),
    ensures
        r is Ok ==> owed(x, asks@, b as int),
{
    proof {
        reveal(read_operand);
    }
    proof {
        reveal(ProvedOperator::stands);
    }
    let LoweringNote::Stepped { read, .. } = here.note else {
        return Err("a node whose note is no operator's");
    };
    proof {
        lemma_channels(x, b as int, here);
    }
    let own = &here.own;
    check_head(x, b, ProvedOperator::GatedDeltaRead, here.delta, own.rows, *read)?;
    let args = &x.asked.contract.body[b].args;
    if args.len() != 2 {
        return Err(OTHER_ORDER);
    }
    let (memory, mixed) = match (&args[0], &args[1]) {
        (OperandWire::Body(memory), OperandWire::Body(mixed)) => (*memory, *mixed),
        _ => return Err(OTHER_ORDER),
    };
    if !is_inside(x, b, memory, InStep::Memory, own) {
        return Err("a read of another memory than the one that the call has behind the row");
    }
    if !is_inside(x, b, mixed, InStep::Mixed, own) {
        return Err("a read by another row than the one that the call mixes");
    }
    if goes_on_from(x, memory as usize).is_none() {
        return Err(OTHER_ORDER);
    }
    check_carry(x, memory as usize, own, InStep::Memory)?;
    proof {
        let (h, f, n, m) = (x.held(), x.f.values(), b as int, memory as int);
        let at = x.who.nodes@[n].at;
        let chip = x.who.nodes@[n].chip as int;
        let words = attr_words(here.delta@);
        assert(words.take(6) =~= own.sizes().delta_words());
        assert(at.bits_of is None && at.of is Itself);
        reveal(owed);
        assert forall|u: Lowered| #[trigger] h.given(u, asks@, n) implies u.node_owed(n) by {
            assert(h.is_unit(u)) by {
                reveal(HeldAgainst::given);
            }
            let on = carry_of(u, m);
            lemma_unit(h, u);
            assert(u.nodes[m].chip == chip);
            lemma_step_there(x, u, n, here, (m, InStep::Memory));
            lemma_products(own.sizes());
            assert(u.k.body[n] == read_body_node(h.c.body@[n]));
            assert(u.k.body[n].args =~= seq![
                Operand::Body(memory as nat),
                Operand::Body(mixed as nat),
            ]);
            reveal(head_right);
            let s = here.step(x, chip, (m, on));
            lemma_read_owed(u, s, n, (memory as nat, mixed as nat), words, type_seen(f, at));
        }
    }
    Ok(())
}

/// The node owes nothing in each unit that is this one.
#[verifier::opaque]
spec fn owed(x: NodesAsked<'_>, asks: Seq<PortAsked>, b: int) -> bool {
    forall|u: Lowered| #[trigger] x.held().given(u, asks, b) ==> u.node_owed(b)
}

/// **Whether node `b` is the one of the layer that the walk says**: the contract's operator with
/// the note's words, over what the call was given, and over the other nodes of the same call.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn check_stepped(
    x: NodesAsked<'_>,
    b: usize,
    note: &LoweringNote,
    asks: &mut Vec<PortAsked>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len(),
        note.holds(x.f.values()) && note is Stepped && !x.held().is_everywhere(b as int)
            && x.held().tokens_of(b as int) is None && !x.held().is_drawn(b as int),
        x.who.nodes@[b as int].note < x.f.noted().len() && *note
            == x.f.noted()[x.who.nodes@[b as int].note as int],
    ensures
        old(asks)@.is_prefix_of(final(asks)@),
        r is Ok ==> node_right(x.held(), final(asks)@, b as int),
{
    let LoweringNote::Stepped { conv, delta, .. } = note else {
        return Err("a node whose note is no operator's");
    };
    let seen = &x.who.nodes[b];
    if seen.chip >= x.f.module().chips {
        return Err("a node on a chip that the mesh has not");
    }
    let Some(own) = seen_call(note) else {
        return Err("a recurrent call with other words or operands than a layer has");
    };
    proof {
        reveal(LoweringNote::holds);
    }
    let Some(longs) = lengths(&own, conv[0]) else {
        return Err("a value of another length than the node's");
    };
    let here = StepHere { note, own, conv: conv.as_slice(), delta: delta.as_slice(), longs };
    let bits = seen.at.bits_of.is_some();
    let said = match seen.at.of {
        SeenAs::InStep(part, s) => {
            if bits || !same_call(&s, &own) {
                return Err("a node inside another call than its note's");
            }
            proof {
                assert(own.sizes().rows == own.rows);
            }
            match part {
                InStep::Kept => check_kept_inputs(x, b, here, asks),
                InStep::Mixed => check_mixed(x, b, here, asks),
                InStep::Memory => check_memory(x, b, here, asks),
            }
        },
        SeenAs::Itself => check_read(x, b, here, Ghost(asks@)),
        _ => Err("a node whose note is no operator's"),
    };
    said?;
    proof {
        reveal(owed);
        reveal(node_right);
    }
    Ok(())
}

} // verus!
