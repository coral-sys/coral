//! What a contract says and never uses: an input that no operation takes, a value that nobody
//! takes, an output that holds none, words that a launch leaves and no fact speaks of. Each is a
//! slip of a text, as a sum with the wrong weights is. [`crate::contract::Builder::finish`] asks
//! here. A check can only refuse, so no reader has to believe it.
#![allow(
    clippy::needless_range_loop,
    clippy::collapsible_match,
    reason = "a loop by a counter of which its invariant speaks; one arm for each use of a buffer"
)]
use crate::buffer::Usage;
use crate::contract::BufferSaid;
use crate::num::WhyNot;
use coral_plan_ir::data::*;
use vstd::prelude::*;

verus! {

/// What an operand may name: the input or the node of this number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UsedName {
    /// An input.
    Input(u64),
    /// A node.
    Node(u64),
}

/// The operand `o` takes `x`.
pub closed spec fn takes(o: OperandData, x: UsedName) -> bool {
    match (o, x) {
        (OperandData::Input(k), UsedName::Input(n)) => k == n,
        (OperandData::Body(k), UsedName::Node(n)) => k == n,
        (OperandData::Carry { init, .. }, UsedName::Input(n)) => init == n,
        (OperandData::Carry { body, .. }, UsedName::Node(n)) => body == n,
        (OperandData::Extended { init, .. }, UsedName::Input(n)) => init == n,
        (OperandData::Extended { body, .. }, UsedName::Node(n)) => body == n,
        _ => false,
    }
}

/// Whether `o` takes `x`.
fn is_taken_by(o: &OperandData, x: UsedName) -> (r: bool)
    ensures
        r == takes(*o, x),
{
    match (o, x) {
        (OperandData::Input(k), UsedName::Input(n)) => *k == n,
        (OperandData::Body(k), UsedName::Node(n)) => *k == n,
        (OperandData::Carry { init, .. }, UsedName::Input(n)) => *init == n,
        (OperandData::Carry { body, .. }, UsedName::Node(n)) => *body == n,
        (OperandData::Extended { init, .. }, UsedName::Input(n)) => *init == n,
        (OperandData::Extended { body, .. }, UsedName::Node(n)) => *body == n,
        _ => false,
    }
}

/// An operation or an output of `c` takes `x`.
pub closed spec fn taken(c: ContractData, x: UsedName) -> bool {
    ||| exists|b: int, a: int|
        0 <= b < c.body@.len() && 0 <= a < c.body@[b].args@.len() && takes(
            #[trigger] c.body@[b].args@[a],
            x,
        )
    ||| exists|o: int| 0 <= o < c.outputs@.len() && takes((#[trigger] c.outputs@[o]).source, x)
}

/// Whether an operation or an output of `c` takes `x`.
fn is_taken(c: &ContractData, x: UsedName) -> (r: bool)
    ensures
        r ==> taken(*c, x),
{
    for b in 0..c.body.len() {
        for a in 0..c.body[b].args.len()
            invariant
                b < c.body.len(),
        {
            if is_taken_by(&c.body[b].args[a], x) {
                assert(takes(c.body@[b as int].args@[a as int], x));
                return true;
            }
        }
    }
    for o in 0..c.outputs.len() {
        if is_taken_by(&c.outputs[o].source, x) {
            assert(takes(c.outputs@[o as int].source, x));
            return true;
        }
    }
    false
}

/// An output of `c` has a cell of the buffer `x`.
pub closed spec fn stored(c: ContractData, x: u64) -> bool {
    exists|o: int, k: int|
        0 <= o < c.outputs@.len() && 0 <= k < c.outputs@[o].view.cells@.len() && (
        #[trigger] c.outputs@[o].view.cells@[k]).buffer.0 == x
}

/// Whether an output of `c` has a cell of the buffer `x`.
fn is_stored(c: &ContractData, x: u64) -> (r: bool)
    ensures
        r ==> stored(*c, x),
{
    for o in 0..c.outputs.len() {
        for k in 0..c.outputs[o].view.cells.len()
            invariant
                o < c.outputs.len(),
        {
            if c.outputs[o].view.cells[k].buffer.0 == x {
                assert(c.outputs@[o as int].view.cells@[k as int].buffer.0 == x);
                return true;
            }
        }
    }
    false
}

/// The number `a` reads a word of the buffer `x`.
pub closed spec fn reads_word(a: AffineData, x: u64) -> bool {
    exists|w: int| 0 <= w < a.words@.len() && (#[trigger] a.words@[w]).1.buffer.0 == x
}

/// Whether the number `a` reads a word of the buffer `x`.
fn is_word_read(a: &AffineData, x: u64) -> (r: bool)
    ensures
        r ==> reads_word(*a, x),
{
    for w in 0..a.words.len() {
        if a.words[w].1.buffer.0 == x {
            assert(a.words@[w as int].1.buffer.0 == x);
            return true;
        }
    }
    false
}

/// One of the numbers `all` reads a word of the buffer `x`.
pub closed spec fn one_reads_word(all: Seq<AffineData>, x: u64) -> bool {
    exists|i: int| 0 <= i < all.len() && reads_word(#[trigger] all[i], x)
}

/// Whether one of the numbers `all` reads a word of the buffer `x`.
fn is_word_read_by_one(all: &Vec<AffineData>, x: u64) -> (r: bool)
    ensures
        r ==> one_reads_word(all@, x),
{
    for i in 0..all.len() {
        if is_word_read(&all[i], x) {
            assert(reads_word(all@[i as int], x));
            return true;
        }
    }
    false
}

/// The fact `f` speaks of a word of the buffer `x`.
pub closed spec fn speaks_of(f: AssertData, x: u64) -> bool {
    match f {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => reads_word(conclusion, x)
            || one_reads_word(guards@, x),
        AssertData::Distinct { guards, value, .. } => reads_word(value, x) || one_reads_word(
            guards@,
            x,
        ),
        AssertData::Apart { left, right } => reads_word(left.value, x) || reads_word(right.value, x)
            || one_reads_word(left.guards@, x) || one_reads_word(right.guards@, x),
    }
}

/// Whether the fact `f` speaks of a word of the buffer `x`.
fn is_spoken_of(f: &AssertData, x: u64) -> (r: bool)
    ensures
        r ==> speaks_of(*f, x),
{
    match f {
        AssertData::Stores { .. } => false,
        AssertData::AllHold { guards, conclusion, .. } => is_word_read(conclusion, x)
            || is_word_read_by_one(guards, x),
        AssertData::Distinct { guards, value, .. } => is_word_read(value, x) || is_word_read_by_one(
            guards,
            x,
        ),
        AssertData::Apart { left, right } => is_word_read(&left.value, x) || is_word_read(
            &right.value,
            x,
        ) || is_word_read_by_one(&left.guards, x) || is_word_read_by_one(&right.guards, x),
    }
}

/// A launch of `c` leaves a fact of the buffer `x`.
pub closed spec fn told(c: ContractData, x: u64) -> bool {
    exists|e: int, k: int|
        0 <= e < c.events@.len() && 0 <= k < c.events@[e].int_post@.len() && speaks_of(
            #[trigger] c.events@[e].int_post@[k],
            x,
        )
}

/// Whether a launch of `c` leaves a fact of the buffer `x`.
fn is_told(c: &ContractData, x: u64) -> (r: bool)
    ensures
        r ==> told(*c, x),
{
    for e in 0..c.events.len() {
        for k in 0..c.events[e].int_post.len()
            invariant
                e < c.events.len(),
        {
            if is_spoken_of(&c.events[e].int_post[k], x) {
                assert(speaks_of(c.events@[e as int].int_post@[k as int], x));
                return true;
            }
        }
    }
    false
}

/// Every input of `c`, but for one that shows another GPU's copy, is taken by something.
closed spec fn inputs_taken(c: ContractData) -> bool {
    forall|n: int|
        0 <= n < c.inputs@.len() ==> (#[trigger] c.inputs@[n]).mirror is Some || taken(
            c,
            UsedName::Input(n as u64),
        )
}

/// Whether every input of `c`, but for one that shows another GPU's copy, is taken by something.
fn are_inputs_taken(c: &ContractData) -> (r: bool)
    ensures
        r ==> inputs_taken(*c),
{
    for n in 0..c.inputs.len()
        invariant
            forall|k: int|
                0 <= k < n ==> (#[trigger] c.inputs@[k]).mirror is Some || taken(
                    *c,
                    UsedName::Input(k as u64),
                ),
    {
        if c.inputs[n].mirror.is_none() && !is_taken(c, UsedName::Input(n as u64)) {
            return false;
        }
    }
    true
}

/// Every value of `c` is taken by something.
closed spec fn nodes_taken(c: ContractData) -> bool {
    forall|n: int| 0 <= n < c.body@.len() ==> taken(c, UsedName::Node(#[trigger] (n as u64)))
}

/// Whether every value of `c` is taken by something.
fn are_nodes_taken(c: &ContractData) -> (r: bool)
    ensures
        r ==> nodes_taken(*c),
{
    for n in 0..c.body.len()
        invariant
            forall|k: int| 0 <= k < n ==> taken(*c, UsedName::Node(#[trigger] (k as u64))),
    {
        if !is_taken(c, UsedName::Node(n as u64)) {
            return false;
        }
    }
    true
}

/// The view `v` has a cell of the buffer `x`.
pub closed spec fn shows(v: ViewData, x: u64) -> bool {
    exists|k: int| 0 <= k < v.cells@.len() && (#[trigger] v.cells@[k]).buffer.0 == x
}

/// Whether the view `v` has a cell of the buffer `x`.
fn is_shown(v: &ViewData, x: u64) -> (r: bool)
    ensures
        r == shows(*v, x),
{
    for k in 0..v.cells.len()
        invariant
            forall|j: int| 0 <= j < k ==> (#[trigger] v.cells@[j]).buffer.0 != x,
    {
        if v.cells[k].buffer.0 == x {
            assert(v.cells@[k as int].buffer.0 == x);
            return true;
        }
    }
    false
}

/// The view `v` finds its elements, or says which it has, by a word of the buffer `x`.
pub closed spec fn goes_by(v: ViewData, x: u64) -> bool {
    ||| one_reads_word(v.guards@, x)
    ||| exists|k: int| 0 <= k < v.cells@.len() && reads_word((#[trigger] v.cells@[k]).offset, x)
}

/// Whether the view `v` finds its elements, or says which it has, by a word of the buffer `x`.
fn is_gone_by(v: &ViewData, x: u64) -> (r: bool)
    ensures
        r ==> goes_by(*v, x),
{
    for k in 0..v.cells.len() {
        if is_word_read(&v.cells[k].offset, x) {
            assert(reads_word(v.cells@[k as int].offset, x));
            return true;
        }
    }
    is_word_read_by_one(&v.guards, x)
}

/// The conditions of the pin `p` read a word of the buffer `x`.
pub closed spec fn pinned_by(p: Option<PinData>, x: u64) -> bool {
    p matches Some(p) && one_reads_word(p.guards@, x)
}

/// Whether the conditions of the pin `p` read a word of the buffer `x`.
fn is_pinned_by(p: &Option<PinData>, x: u64) -> (r: bool)
    ensures
        r ==> pinned_by(*p, x),
{
    match p {
        Some(p) => is_word_read_by_one(&p.guards, x),
        None => false,
    }
}

/// An input or an output of `c` is of the buffer `x`, or found by a word of it.
pub closed spec fn in_values(c: ContractData, x: u64) -> bool {
    ||| exists|i: int| 0 <= i < c.inputs@.len() && in_port(#[trigger] c.inputs@[i], x)
    ||| exists|o: int| 0 <= o < c.outputs@.len() && in_output(#[trigger] c.outputs@[o], x)
}

/// The port `p` is of the buffer `x`, or found or counted by a word of it.
pub closed spec fn in_port(p: PortData, x: u64) -> bool {
    shows(p.view, x) || goes_by(p.view, x) || reads_word(p.members, x) || one_reads_word(p.zero@, x)
        || pinned_by(p.pin, x)
}

/// The output `o` is of the buffer `x`, or found by a word of it.
pub closed spec fn in_output(o: OutputData, x: u64) -> bool {
    shows(o.view, x) || goes_by(o.view, x) || one_reads_word(o.live@, x) || pinned_by(o.pin, x)
}

/// Whether an input or an output of `c` is of the buffer `x`, or found by a word of it.
fn is_in_values(c: &ContractData, x: u64) -> (r: bool)
    ensures
        r ==> in_values(*c, x),
{
    for i in 0..c.inputs.len() {
        let p = &c.inputs[i];
        if is_shown(&p.view, x) || is_gone_by(&p.view, x) || is_word_read(&p.members, x)
            || is_word_read_by_one(&p.zero, x) || is_pinned_by(&p.pin, x) {
            assert(in_port(c.inputs@[i as int], x));
            return true;
        }
    }
    for n in 0..c.outputs.len() {
        let o = &c.outputs[n];
        if is_shown(&o.view, x) || is_gone_by(&o.view, x) || is_word_read_by_one(&o.live, x)
            || is_pinned_by(&o.pin, x) {
            assert(in_output(c.outputs@[n as int], x));
            return true;
        }
    }
    false
}

/// A launch reads or writes elsewhere by a word of the buffer `x`, or a fact speaks of it.
pub closed spec fn in_launch(e: EventData, x: u64) -> bool {
    ||| exists|k: int| 0 <= k < e.reads@.len() && goes_by(#[trigger] e.reads@[k], x)
    ||| exists|k: int| 0 <= k < e.writes@.len() && goes_by(#[trigger] e.writes@[k], x)
    ||| exists|k: int| 0 <= k < e.int_pre@.len() && speaks_of(#[trigger] e.int_pre@[k], x)
    ||| exists|k: int| 0 <= k < e.int_post@.len() && speaks_of(#[trigger] e.int_post@[k], x)
}

/// Whether one of the views `all` goes by a word of the buffer `x`.
fn is_one_gone_by(all: &Vec<ViewData>, x: u64) -> (r: bool)
    ensures
        r ==> exists|k: int| 0 <= k < all@.len() && goes_by(#[trigger] all@[k], x),
{
    for k in 0..all.len() {
        if is_gone_by(&all[k], x) {
            assert(goes_by(all@[k as int], x));
            return true;
        }
    }
    false
}

/// Whether one of the facts `all` speaks of a word of the buffer `x`.
fn is_one_spoken_of(all: &Vec<AssertData>, x: u64) -> (r: bool)
    ensures
        r ==> exists|k: int| 0 <= k < all@.len() && speaks_of(#[trigger] all@[k], x),
{
    for k in 0..all.len() {
        if is_spoken_of(&all[k], x) {
            assert(speaks_of(all@[k as int], x));
            return true;
        }
    }
    false
}

/// Whether a launch of `c` goes by a word of the buffer `x`, or a fact speaks of it.
fn is_in_launches(c: &ContractData, x: u64) -> (r: bool)
    ensures
        r ==> exists|n: int| 0 <= n < c.events@.len() && in_launch(#[trigger] c.events@[n], x),
{
    for n in 0..c.events.len() {
        let e = &c.events[n];
        if is_one_gone_by(&e.reads, x) || is_one_gone_by(&e.writes, x) || is_one_spoken_of(
            &e.int_pre,
            x,
        ) || is_one_spoken_of(&e.int_post, x) {
            assert(in_launch(c.events@[n as int], x));
            return true;
        }
    }
    false
}

/// A launch of `c` writes the buffer `x`.
pub closed spec fn written(c: ContractData, x: u64) -> bool {
    exists|e: int, k: int|
        0 <= e < c.events@.len() && 0 <= k < c.events@[e].writes@.len() && shows(
            #[trigger] c.events@[e].writes@[k],
            x,
        )
}

/// Whether a launch of `c` writes the buffer `x`.
fn is_written(c: &ContractData, x: u64) -> (r: bool)
    ensures
        !r ==> !written(*c, x),
{
    for e in 0..c.events.len()
        invariant
            forall|i: int, k: int|
                0 <= i < e && 0 <= k < c.events@[i].writes@.len() ==> !shows(
                    #[trigger] c.events@[i].writes@[k],
                    x,
                ),
    {
        for k in 0..c.events[e].writes.len()
            invariant
                e < c.events.len(),
                forall|j: int| 0 <= j < k ==> !shows(#[trigger] c.events@[e as int].writes@[j], x),
        {
            if is_shown(&c.events[e].writes[k], x) {
                return true;
            }
        }
    }
    false
}

/// Something that `c` says is of the buffer `x`: a value, the way to one, what a launch goes by, a
/// fact, the number of its items.
pub closed spec fn spoken_of(c: ContractData, x: u64) -> bool {
    ||| in_values(c, x)
    ||| reads_word(c.items, x)
    ||| exists|n: int| 0 <= n < c.events@.len() && in_launch(#[trigger] c.events@[n], x)
}

/// A port of `c` shows the buffer `x`.
pub closed spec fn in_a_port(c: ContractData, x: u64) -> bool {
    exists|i: int| 0 <= i < c.inputs@.len() && shows((#[trigger] c.inputs@[i]).view, x)
}

/// Whether a port of `c` shows the buffer `x`.
fn is_in_a_port(c: &ContractData, x: u64) -> (r: bool)
    ensures
        !r ==> !in_a_port(*c, x),
{
    for i in 0..c.inputs.len()
        invariant
            forall|j: int| 0 <= j < i ==> !shows((#[trigger] c.inputs@[j]).view, x),
    {
        if is_shown(&c.inputs[i].view, x) {
            return true;
        }
    }
    false
}

/// The buffer `b` has what its kind is for: what is only read is spoken of, an output, and what a
/// launch writes anew, has a value, words that a launch leaves have a fact. What a launch takes for
/// nothing is in no port.
closed spec fn has_use(c: ContractData, b: BufferSaid) -> bool {
    &&& b.buffer.usage is Idle ==> !in_a_port(c, b.buffer.ix.0)
    &&& b.buffer.usage is Read ==> spoken_of(c, b.buffer.ix.0)
    &&& b.buffer.usage is Write || (b.buffer.usage is Both && written(c, b.buffer.ix.0)) ==> stored(
        c,
        b.buffer.ix.0,
    )
    &&& b.buffer.usage is Left ==> told(c, b.buffer.ix.0)
}

/// Why one of `buffers` has not what its kind is for.
fn unused_buffer(c: &ContractData, buffers: &Vec<BufferSaid>) -> (r: Option<WhyNot>)
    ensures
        r is None ==> forall|i: int|
            0 <= i < buffers@.len() ==> has_use(*c, #[trigger] buffers@[i]),
{
    for i in 0..buffers.len()
        invariant
            forall|k: int| 0 <= k < i ==> has_use(*c, #[trigger] buffers@[k]),
    {
        let x = buffers[i].buffer.ix.0;
        match buffers[i].buffer.usage {
            Usage::Read => if !is_in_values(c, x) && !is_word_read(&c.items, x) && !is_in_launches(
                c,
                x,
            ) {
                return Some("a buffer that no value and no fact speaks of");
            },
            Usage::Idle => if is_in_a_port(c, x) || is_in_values(c, x) || is_word_read(&c.items, x)
                || is_in_launches(c, x) {
                return Some(
                    "a value or a fact speaks of a buffer that is taken for nothing: `Idle!`",
                );
            },
            Usage::Write => if !is_stored(c, x) {
                return Some("an output buffer without a value");
            },
            Usage::Both => if is_written(c, x) && !is_stored(c, x) {
                return Some("an output buffer without a value");
            },
            Usage::Left => if !is_told(c, x) {
                return Some("words that a launch leaves, and no fact of them");
            },
            _ => {},
        }
    }
    None
}

/// Whether one of `buffers` has words that a launch leaves.
fn is_left(buffers: &Vec<BufferSaid>) -> (r: bool)
    ensures
        r ==> exists|i: int|
            0 <= i < buffers@.len() && (#[trigger] buffers@[i]).buffer.usage is Left,
{
    for i in 0..buffers.len() {
        if matches!(buffers[i].buffer.usage, Usage::Left) {
            assert(buffers@[i as int].buffer.usage is Left);
            return true;
        }
    }
    false
}

/// The ports `a` and `b` show the same buffer as another GPU's copy of the same input.
pub closed spec fn same_copy(a: PortData, b: PortData) -> bool {
    &&& a.mirror is Some && a.mirror == b.mirror
    &&& a.view.cells@.len() > 0 && b.view.cells@.len() > 0
    &&& a.view.cells@[0].buffer.0 == b.view.cells@[0].buffer.0
}

/// Whether the ports `a` and `b` show the same buffer as another GPU's copy of the same input.
fn is_same_copy(a: &PortData, b: &PortData) -> (r: bool)
    ensures
        r == same_copy(*a, *b),
{
    match (a.mirror, b.mirror) {
        (Some(x), Some(y)) => x == y && a.view.cells.len() > 0 && b.view.cells.len() > 0
            && a.view.cells[0].buffer.0 == b.view.cells[0].buffer.0,
        _ => false,
    }
}

/// No copy of an input is said twice.
closed spec fn copies_once(c: ContractData) -> bool {
    forall|i: int, j: int|
        0 <= i < j < c.inputs@.len() ==> !#[trigger] same_copy(c.inputs@[i], c.inputs@[j])
}

/// Whether no copy of an input is said twice.
fn are_copies_once(c: &ContractData) -> (r: bool)
    ensures
        r ==> copies_once(*c),
{
    for j in 0..c.inputs.len()
        invariant
            forall|a: int, b: int|
                0 <= a < b < j ==> !#[trigger] same_copy(c.inputs@[a], c.inputs@[b]),
    {
        for i in 0..j
            invariant
                j < c.inputs.len(),
                forall|a: int|
                    0 <= a < i ==> !#[trigger] same_copy(c.inputs@[a], c.inputs@[j as int]),
        {
            if is_same_copy(&c.inputs[i], &c.inputs[j]) {
                return false;
            }
        }
    }
    true
}

/// Everything that `c` says is used: its inputs, its values and, where `one`, its buffers.
pub closed spec fn all_used(c: ContractData, buffers: Seq<BufferSaid>, one: bool) -> bool {
    inputs_taken(c) && copies_once(c) && nodes_taken(c) && (one ==> forall|i: int|
        0 <= i < buffers.len() ==> has_use(c, #[trigger] buffers[i]))
}

/// Why `c` is refused, if it says what it never uses; `one`: it is of one GPU, so that each buffer
/// stands for itself.
pub(crate) fn refuses(c: &ContractData, buffers: &Vec<BufferSaid>, one: bool) -> (r: Option<WhyNot>)
    ensures
        r is None ==> all_used(*c, buffers@, one),
{
    if !are_inputs_taken(c) {
        return Some("an input that nothing takes");
    }
    if !are_copies_once(c) {
        return Some("a GPU's copy of an input is said twice");
    }
    if !are_nodes_taken(c) {
        return Some("a value that nothing takes");
    }
    if c.outputs.len() == 0 && !is_left(buffers) {
        return Some("the contract gives nothing a value");
    }
    if one {
        unused_buffer(c, buffers)
    } else {
        None
    }
}

} // verus!
