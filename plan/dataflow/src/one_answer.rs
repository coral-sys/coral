//! **A decision with one right answer needs no comparison** (`answer_is_one`): its operator accepts
//! one result alone for the same inputs, and each device that stores it makes it from exact copies
//! of the same inputs. Two devices then part only if a kernel gave a wrong number, which the claim
//! leaves open for every kernel. It is the core's `one_right_answer`, decided by the form of the
//! contract:
//!
//! - every operand is an input port that is no copy of another and has no padding;
//! - on each device that stores the decision, for every operand, an output is a copy of that whole
//!   port: its very places, no guard, stored for every item;
//! - the event that makes the stored decision reads the cells of such copies and nothing else. It
//!   may read rows that no item has, as a captured launch does, and no further in any other
//!   direction;
//! - whoever writes where such a copy lies on that device comes before that event;
//! - some event writes the whole of the decision.
//!
//! Whether the operator leaves one answer is not in the plan: the caller says it, for each operator
//! (`sure`), **and has to prove it** (the core's `leaves_nothing_open`). An operator with several
//! right answers, such as a router with a slack, never passes, whatever its contract says.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#[cfg(verus_keep_ghost)]
use crate::values_src::contracts_named;
use crate::values_src::contract_at;
use coral_graph_ir::data::OpKindData;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::*;
use vstd::prelude::*;

verus! {

/// The view is one cell a number, which lies in the buffer that its writer owns; it has no guard,
/// and no word in memory moves it.
// verus-lint: allow(no-new-open-spec): seven field tests of one view
pub open spec fn plain_view(v: ViewData) -> bool {
    &&& v.guards@.len() == 0 && v.cells@.len() == 1 && v.write_units@.len() == 1
        && v.cells@[0].buffer == v.write_units@[0].buffer
    &&& v.cells@[0].offset.words@.len() == 0 && v.write_units@[0].offset.words@.len() == 0
}

/// No word in memory moves a place of the view.
#[verifier::opaque]
pub open spec fn place_loads_no_word(v: ViewData) -> bool {
    &&& v.guards@.len() == 0
    &&& forall|i: int| 0 <= i < v.cells@.len() ==> (#[trigger] v.cells@[i]).offset.words@.len() == 0
    &&& forall|i: int|
        0 <= i < v.write_units@.len() ==> (#[trigger] v.write_units@[i]).offset.words@.len() == 0
}

/// The device of buffer `b`.
// verus-lint: allow(no-new-open-spec): an index into the frame
pub open spec fn device_of(f: FrameData, b: BufferIx) -> u64 {
    f.allocs@[f.buffers@[b.0 as int].alloc as int].device
}

/// Output `c` is an exact copy of the whole operand `a` of body node `b`, which is an input port.
#[verifier::opaque]
pub open spec fn copies_whole(k: ContractData, b: int, a: int, c: int) -> bool {
    &&& 0 <= c < k.outputs@.len() && plain_view(k.outputs@[c].view) && k.outputs@[c].live@.len()
        == 0
    &&& k.body@[b].args@[a] matches OperandData::Input(p) && k.outputs@[c].source
        == OperandData::Input(p) && p < k.inputs@.len() && {
        let from = k.inputs@[p as int];
        &&& from.mirror is None && from.zero@.len() == 0 && place_loads_no_word(from.view)
        &&& from.view.rank == k.outputs@[c].view.rank && linears_den(from.view.bounds@)
            == linears_den(k.outputs@[c].view.bounds@)
    }
}

/// View `r` reads the cells of output `c` in the places that it has, and beyond them only rows that
/// are no items of the contract: `c`'s first bound is the number of items.
#[verifier::opaque]
pub open spec fn reads_within(k: ContractData, r: ViewData, c: int) -> bool {
    let v = k.outputs@[c].view;
    &&& cells_den(r.cells@) == cells_den(v.cells@) && place_loads_no_word(r) && r.rank == v.rank
        && r.bounds@.len() == v.bounds@.len() && r.bounds@.len() > 0
    &&& forall|i: int|
        1 <= i < r.bounds@.len() ==> (#[trigger] r.bounds@[i]).den() == v.bounds@[i].den()
    &&& k.items.words@.len() == 0 && k.items.linear.den() == v.bounds@[0].den()
}

/// The term is a number that the plan's parameters give: no stride, and each of its terms is a
/// parameter that the frame lists.
#[verifier::opaque]
pub open spec fn by_params(f: FrameData, l: LinearData) -> bool {
    l.stride_terms@.len() == 0 && forall|i: int|
        0 <= i < l.terms@.len() ==> ((#[trigger] l.terms@[i]).1 matches VarData::Param(p) && p.0
            < f.params@.len())
}

/// How many items the contract has is known before any memory is read.
// verus-lint: allow(no-new-open-spec): two field tests
pub open spec fn rows_known(f: FrameData, k: ContractData) -> bool {
    k.items.words@.len() == 0 && by_params(f, k.items.linear)
}

/// Output `c` copies operand `a` of body node `b`, which is an input port, whole or not: whatever
/// its cells and guards are.
// verus-lint: allow(no-new-open-spec): a source and a length, compared
pub open spec fn copies_some(k: ContractData, b: int, a: int, c: int) -> bool {
    0 <= c < k.outputs@.len() && k.outputs@[c].view.cells@.len() > 0 && (
    k.body@[b].args@[a] matches OperandData::Input(p) && k.outputs@[c].source == OperandData::Input(
        p,
    ))
}

/// Event `j` may write in buffer `x`.
#[verifier::opaque]
pub open spec fn writes_in(k: ContractData, j: int, x: BufferIx) -> bool {
    0 <= j < k.events@.len() && exists|w: int, u: int|
        #![trigger k.events@[j].writes@[w].write_units@[u]]
        0 <= w < k.events@[j].writes@.len() && 0 <= u < k.events@[j].writes@[w].write_units@.len()
            && k.events@[j].writes@[w].write_units@[u].buffer.0 == x.0
}

/// Device `on` has an exact copy of the whole operand `a` of body node `b`.
#[verifier::opaque]
pub open spec fn has_copy(f: FrameData, k: ContractData, b: int, a: int, on: u64) -> bool {
    exists|c: int| #[trigger]
        copies_whole(k, b, a, c) && device_of(f, k.outputs@[c].view.cells@[0].buffer) == on
}

/// View `r` reads within a copy of some operand of body node `b`.
#[verifier::opaque]
pub open spec fn reads_copy(k: ContractData, b: int, r: ViewData) -> bool {
    exists|a: int, c: int|
        0 <= a < k.body@[b].args@.len() && #[trigger] copies_whole(k, b, a, c)
            && #[trigger] reads_within(k, r, c)
}

/// Event `j` makes body node `b` on device `on` from exact copies of its operands: the device has
/// one of each, the event reads nothing else, and it waits for every event that may write where
/// such a copy lies.
#[verifier::opaque]
pub open spec fn made_of_copies(f: FrameData, k: ContractData, b: int, j: int, on: u64) -> bool {
    &&& forall|a: int| 0 <= a < k.body@[b].args@.len() ==> #[trigger] has_copy(f, k, b, a, on)
    &&& forall|v: int|
        0 <= v < k.events@[j].reads@.len() ==> reads_copy(k, b, #[trigger] k.events@[j].reads@[v])
    &&& forall|v: int|
        0 <= v < k.events@[j].writes@.len() ==> place_loads_no_word(
            #[trigger] k.events@[j].writes@[v],
        )
    &&& forall|a: int, c: int, w: int|
        0 <= a < k.body@[b].args@.len() && #[trigger] copies_some(k, b, a, c) && device_of(
            f,
            k.outputs@[c].view.cells@[0].buffer,
        ) == on && #[trigger] writes_in(k, w, k.outputs@[c].view.cells@[0].buffer)
            ==> k.events@[j].preds@.contains(w as u64)
}

/// Every place of the output is one that write view `w` has: the same owned cell, the same bounds
/// behind the first, and as many rows or more than the plan's parameters allow.
#[verifier::opaque]
pub open spec fn writes_all(f: FrameData, v: ViewData, w: ViewData) -> bool {
    &&& cells_den(w.write_units@) == cells_den(v.write_units@) && w.guards@.len() == 0 && w.rank
        == v.rank && w.bounds@.len() == v.bounds@.len() && w.bounds@.len() > 0
    &&& forall|i: int|
        1 <= i < w.bounds@.len() ==> (#[trigger] w.bounds@[i]).den() == v.bounds@[i].den()
    &&& at_least(f, w.bounds@[0], v.bounds@[0])
}

/// The bound `l` is `least`, or a constant that parameter `least` never passes.
// verus-lint: allow(no-new-open-spec): two forms of one bound, compared field by field
pub open spec fn at_least(f: FrameData, l: LinearData, least: LinearData) -> bool {
    ||| l.den() == least.den()
    ||| l.terms@.len() == 0 && l.stride_terms@.len() == 0 && least.constant == 0
        && least.stride_terms@.len() == 0 && least.terms@.len() == 1 && least.terms@[0].0 == 1 && (
    least.terms@[0].1 matches VarData::Param(p) && p.0 < f.params@.len() && f.params@[p.0 as int].1
        <= l.constant)
}

/// **Body node `b` has one right answer on every device that stores it.**
#[verifier::opaque]
pub open spec fn answer_is_one(f: FrameData, k: ContractData, b: int, sure: Seq<bool>) -> bool {
    &&& 0 <= b < k.body@.len() && k.body@[b].op < sure.len() && sure[k.body@[b].op as int]
        && rows_known(f, k)
    &&& forall|o: int|
        0 <= o < k.outputs@.len() && ((#[trigger] k.outputs@[o]).source matches OperandData::Body(x)
            && x == b) ==> output_from_copies(f, k, b, o)
}

// ---------------------------------------------------------------- The check
fn all_still(cs: &Vec<CellData>) -> (r: bool)
    ensures
        r ==> forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).offset.words@.len() == 0,
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|n: int| 0 <= n < i ==> (#[trigger] cs@[n]).offset.words@.len() == 0,
        decreases cs@.len() - i,
    {
        if cs[i].offset.words.len() != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// `place_loads_no_word`, computed.
fn check_still(v: &ViewData) -> (r: bool)
    ensures
        r ==> place_loads_no_word(*v),
{
    proof {
        reveal(place_loads_no_word);
    }
    v.guards.len() == 0 && all_still(&v.cells) && all_still(&v.write_units)
}

/// `plain_view`, computed.
fn check_plain_view(v: &ViewData) -> (r: bool)
    ensures
        r ==> plain_view(*v),
{
    proof {
        reveal(place_loads_no_word);
    }
    v.cells.len() == 1 && v.write_units.len() == 1 && v.cells[0].buffer.0
        == v.write_units[0].buffer.0 && check_still(v)
}

/// The device of buffer `b`, if the frame lists it.
fn find_buffer_device(f: &FrameData, b: BufferIx) -> (r: Option<u64>)
    ensures
        r matches Some(x) ==> x == device_of(*f, b),
{
    if b.0 >= f.buffers.len() as u64 {
        return None;
    }
    let a = f.buffers[b.0 as usize].alloc;
    if a >= f.allocs.len() as u64 {
        return None;
    }
    Some(f.allocs[a as usize].device)
}

/// `copies_whole`, computed.
fn check_copy_is_whole(k: &ContractData, b: usize, a: usize, c: usize) -> (r: bool)
    requires
        b < k.body@.len(),
        a < k.body@[b as int].args@.len(),
        c < k.outputs@.len(),
    ensures
        r ==> copies_whole(*k, b as int, a as int, c as int),
{
    proof {
        reveal(copies_whole);
    }
    let o = &k.outputs[c];
    match (&k.body[b].args[a], &o.source) {
        (OperandData::Input(p), OperandData::Input(x)) => {
            if *p != *x || *p >= k.inputs.len() as u64 {
                return false;
            }
            let from = &k.inputs[*p as usize];
            check_plain_view(&o.view) && o.live.len() == 0 && from.mirror.is_none()
                && from.zero.len() == 0 && check_still(&from.view) && from.view.rank == o.view.rank
                && linears_eq(&from.view.bounds, &o.view.bounds)
        },
        _ => false,
    }
}

/// The bounds behind the first are the same, one for one.
fn same_but_rows(v: &Vec<LinearData>, w: &Vec<LinearData>) -> (r: bool)
    ensures
        r ==> v@.len() == w@.len() && v@.len() > 0 && forall|i: int|
            1 <= i < v@.len() ==> (#[trigger] v@[i]).den() == w@[i].den(),
{
    if v.len() == 0 || v.len() != w.len() {
        return false;
    }
    let mut i: usize = 1;
    while i < v.len()
        invariant
            1 <= i <= v@.len() == w@.len(),
            forall|n: int| 1 <= n < i ==> (#[trigger] v@[n]).den() == w@[n].den(),
        decreases v@.len() - i,
    {
        if !linear_eq(&v[i], &w[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// `reads_within`, computed.
fn check_reads_within(k: &ContractData, r: &ViewData, c: usize) -> (ok: bool)
    requires
        c < k.outputs@.len(),
    ensures
        ok ==> reads_within(*k, *r, c as int),
{
    proof {
        reveal(reads_within);
    }
    let v = &k.outputs[c].view;
    cells_eq(&r.cells, &v.cells) && check_still(r) && r.rank == v.rank && same_but_rows(
        &r.bounds,
        &v.bounds,
    ) && k.items.words.len() == 0 && linear_eq(&k.items.linear, &v.bounds[0])
}

/// `writes_in`, computed on the safe side.
fn check_writes_in(k: &ContractData, j: usize, x: BufferIx) -> (r: bool)
    requires
        j < k.events@.len(),
    ensures
        !r ==> !writes_in(*k, j as int, x),
{
    let ws = &k.events[j].writes;
    let mut w: usize = 0;
    while w < ws.len()
        invariant
            w <= ws@.len(),
            *ws == k.events@[j as int].writes,
            forall|i: int, u: int|
                0 <= i < w && 0 <= u < ws@[i].write_units@.len() ==> (
                #[trigger] ws@[i].write_units@[u]).buffer.0 != x.0,
        decreases ws@.len() - w,
    {
        let us = &ws[w].write_units;
        let mut u: usize = 0;
        while u < us.len()
            invariant
                w < ws@.len(),
                u <= us@.len(),
                *us == ws@[w as int].write_units,
                forall|n: int| 0 <= n < u ==> (#[trigger] us@[n]).buffer.0 != x.0,
            decreases us@.len() - u,
        {
            if us[u].buffer.0 == x.0 {
                return true;
            }
            u += 1;
        }
        w += 1;
    }
    proof {
        reveal(writes_in);
    }
    false
}

/// A copy of operand `a` on device `on`.
fn copied_on(f: &FrameData, k: &ContractData, b: usize, a: usize, on: u64) -> (r: bool)
    requires
        b < k.body@.len(),
        a < k.body@[b as int].args@.len(),
    ensures
        r ==> has_copy(*f, *k, b as int, a as int, on),
{
    let mut c: usize = 0;
    while c < k.outputs.len()
        invariant
            b < k.body@.len(),
            a < k.body@[b as int].args@.len(),
        decreases k.outputs@.len() - c,
    {
        if check_copy_is_whole(k, b, a, c) {
            proof {
                reveal(copies_whole);
                reveal(has_copy);
            }
            if let Some(x) = find_buffer_device(f, k.outputs[c].view.cells[0].buffer) {
                if x == on {
                    assert(copies_whole(*k, b as int, a as int, c as int));
                    return true;
                }
            }
        }
        c += 1;
    }
    false
}

/// View `r` reads within a copy of some operand of body node `b`.
fn reads_a_copy(k: &ContractData, b: usize, r: &ViewData) -> (ok: bool)
    requires
        b < k.body@.len(),
    ensures
        ok ==> reads_copy(*k, b as int, *r),
{
    let mut a: usize = 0;
    while a < k.body[b].args.len()
        invariant
            b < k.body@.len(),
        decreases k.body@[b as int].args@.len() - a,
    {
        let mut c: usize = 0;
        while c < k.outputs.len()
            invariant
                b < k.body@.len(),
                a < k.body@[b as int].args@.len(),
            decreases k.outputs@.len() - c,
        {
            if check_copy_is_whole(k, b, a, c) && check_reads_within(k, r, c) {
                proof {
                    reveal(reads_copy);
                }
                assert(copies_whole(*k, b as int, a as int, c as int) && reads_within(
                    *k,
                    *r,
                    c as int,
                ));
                return true;
            }
            c += 1;
        }
        a += 1;
    }
    false
}

/// Whether `w` is among the events that `e` waits for.
fn waits_for(e: &EventData, w: usize) -> (r: bool)
    ensures
        r ==> e.preds@.contains(w as u64),
{
    let mut i: usize = 0;
    while i < e.preds.len()
        decreases e.preds@.len() - i,
    {
        if e.preds[i] == w as u64 {
            assert(e.preds@[i as int] == w as u64);
            return true;
        }
        i += 1;
    }
    false
}

/// Each event that may write where a copied input lies on device `on` is one that event `j` waits
/// for.
fn waits_for_copies(f: &FrameData, k: &ContractData, j: usize, on: u64) -> (r: bool)
    requires
        j < k.events@.len(),
        k.events@.len() < u64::MAX,
    ensures
        r ==> forall|c: int, w: int|
            0 <= c < k.outputs@.len() && k.outputs@[c].source is Input
                && k.outputs@[c].view.cells@.len() > 0 && device_of(
                *f,
                k.outputs@[c].view.cells@[0].buffer,
            ) == on && #[trigger] writes_in(*k, w, (#[trigger] k.outputs@[c]).view.cells@[0].buffer)
                ==> k.events@[j as int].preds@.contains(w as u64),
{
    let mut c: usize = 0;
    while c < k.outputs.len()
        invariant
            c <= k.outputs@.len(),
            j < k.events@.len(),
            forall|x: int, w: int|
                0 <= x < c && k.outputs@[x].source is Input && k.outputs@[x].view.cells@.len() > 0
                    && device_of(*f, k.outputs@[x].view.cells@[0].buffer) == on
                    && #[trigger] writes_in(*k, w, (#[trigger] k.outputs@[x]).view.cells@[0].buffer)
                    ==> k.events@[j as int].preds@.contains(w as u64),
        decreases k.outputs@.len() - c,
    {
        let o = &k.outputs[c];
        if matches!(o.source, OperandData::Input(_)) && o.view.cells.len() > 0 {
            let x = o.view.cells[0].buffer;
            let there = match find_buffer_device(f, x) {
                Some(there) => there,
                None => return false,
            };
            if there == on {
                proof {
                    reveal(writes_in);
                }
                let mut w: usize = 0;
                while w < k.events.len()
                    invariant
                        w <= k.events@.len(),
                        j < k.events@.len(),
                        forall|i: int|
                            0 <= i < w && #[trigger] writes_in(*k, i, x)
                                ==> k.events@[j as int].preds@.contains(i as u64),
                    decreases k.events@.len() - w,
                {
                    if check_writes_in(k, w, x) && !waits_for(&k.events[j], w) {
                        return false;
                    }
                    w += 1;
                }
            }
        }
        c += 1;
    }
    true
}

/// `made_of_copies`, computed.
fn check_made_of_copies(f: &FrameData, k: &ContractData, b: usize, j: usize, on: u64) -> (r: bool)
    requires
        b < k.body@.len(),
        j < k.events@.len(),
        k.events@.len() < u64::MAX,
    ensures
        r ==> made_of_copies(*f, *k, b as int, j as int, on),
{
    let mut a: usize = 0;
    while a < k.body[b].args.len()
        invariant
            b < k.body@.len(),
            a <= k.body@[b as int].args@.len(),
            forall|n: int| 0 <= n < a ==> #[trigger] has_copy(*f, *k, b as int, n, on),
        decreases k.body@[b as int].args@.len() - a,
    {
        if !copied_on(f, k, b, a, on) {
            return false;
        }
        a += 1;
    }
    let e = &k.events[j];
    let mut v: usize = 0;
    while v < e.reads.len()
        invariant
            b < k.body@.len(),
            *e == k.events@[j as int],
            v <= e.reads@.len(),
            forall|n: int| 0 <= n < v ==> reads_copy(*k, b as int, #[trigger] e.reads@[n]),
        decreases e.reads@.len() - v,
    {
        if !reads_a_copy(k, b, &e.reads[v]) {
            return false;
        }
        v += 1;
    }
    let mut w: usize = 0;
    while w < e.writes.len()
        invariant
            w <= e.writes@.len(),
            forall|n: int| 0 <= n < w ==> place_loads_no_word(#[trigger] e.writes@[n]),
        decreases e.writes@.len() - w,
    {
        if !check_still(&e.writes[w]) {
            return false;
        }
        w += 1;
    }
    proof {
        reveal(made_of_copies);
    }
    waits_for_copies(f, k, j, on)
}

/// `by_params`, computed.
pub(crate) fn check_by_params(f: &FrameData, l: &LinearData) -> (r: bool)
    ensures
        r ==> by_params(*f, *l),
{
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|n: int|
                0 <= n < i ==> ((#[trigger] l.terms@[n]).1 matches VarData::Param(p) && p.0
                    < f.params@.len()),
        decreases l.terms@.len() - i,
    {
        match &l.terms[i].1 {
            VarData::Param(p) => if p.0 >= f.params.len() as u64 {
                return false;
            },
            _ => return false,
        }
        i += 1;
    }
    proof {
        reveal(by_params);
    }
    l.stride_terms.len() == 0
}

/// `at_least`, computed.
fn check_at_least(f: &FrameData, l: &LinearData, least: &LinearData) -> (r: bool)
    ensures
        r ==> at_least(*f, *l, *least),
{
    if linear_eq(l, least) {
        return true;
    }
    if l.terms.len() != 0 || l.stride_terms.len() != 0 || least.constant != 0
        || least.stride_terms.len() != 0 || least.terms.len() != 1 || least.terms[0].0 != 1 {
        return false;
    }
    match &least.terms[0].1 {
        VarData::Param(p) => p.0 < f.params.len() as u64 && f.params[p.0 as usize].1 <= l.constant,
        _ => false,
    }
}

/// Some event writes the whole of the output's view `v`.
fn some_writes_all(f: &FrameData, k: &ContractData, v: &ViewData) -> (r: bool)
    ensures
        r ==> exists|j: int, w: int|
            0 <= j < k.events@.len() && 0 <= w < k.events@[j].writes@.len() && writes_all(
                *f,
                *v,
                #[trigger] k.events@[j].writes@[w],
            ),
{
    let mut j: usize = 0;
    while j < k.events.len()
        decreases k.events@.len() - j,
    {
        let ws = &k.events[j].writes;
        let mut n: usize = 0;
        while n < ws.len()
            invariant
                j < k.events@.len(),
                *ws == k.events@[j as int].writes,
            decreases ws@.len() - n,
        {
            let w = &ws[n];
            if cells_eq(&w.write_units, &v.write_units) && w.guards.len() == 0 && w.rank == v.rank
                && same_but_rows(&w.bounds, &v.bounds) && check_at_least(
                f,
                &w.bounds[0],
                &v.bounds[0],
            ) {
                proof {
                    reveal(writes_all);
                }
                assert(writes_all(*f, *v, k.events@[j as int].writes@[n as int]));
                return true;
            }
            n += 1;
        }
        j += 1;
    }
    false
}

/// `answer_is_one`, computed.
pub fn check_answer_is_one(
    f: &FrameData,
    k: &ContractData,
    b: usize,
    sure: &Vec<bool>,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> answer_is_one(*f, *k, b as int, sure@),
{
    if b >= k.body.len() || k.body[b].op >= sure.len() as u64 || !sure[k.body[b].op as usize]
        || k.events.len() as u64 == u64::MAX || k.items.words.len() != 0 || !check_by_params(
        f,
        &k.items.linear,
    ) {
        return false;
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            b < k.body@.len(),
            k.events@.len() < u64::MAX,
            o <= k.outputs@.len(),
            forall|n: int|
                0 <= n < o && ((#[trigger] k.outputs@[n]).source matches OperandData::Body(x) && x
                    == b) ==> output_from_copies(*f, *k, b as int, n),
        decreases k.outputs@.len() - o,
    {
        count(steps, 1);
        let stored = match &k.outputs[o].source {
            OperandData::Body(x) => *x == b as u64,
            _ => false,
        };
        if stored && !check_output_from_copies(f, k, b, o, steps) {
            return false;
        }
        o += 1;
    }
    proof {
        reveal(answer_is_one);
    }
    true
}

/// What `answer_is_one` asks of output `o`.
#[verifier::opaque]
pub open spec fn output_from_copies(f: FrameData, k: ContractData, b: int, o: int) -> bool {
    let v = k.outputs@[o].view;
    &&& plain_view(v)
    &&& exists|j: int, w: int|
        0 <= j < k.events@.len() && 0 <= w < k.events@[j].writes@.len() && writes_all(
            f,
            v,
            #[trigger] k.events@[j].writes@[w],
        )
    &&& forall|j: int| #[trigger]
        writes_in(k, j, v.cells@[0].buffer) ==> made_of_copies(
            f,
            k,
            b,
            j,
            device_of(f, v.cells@[0].buffer),
        )
}

fn check_output_from_copies(
    f: &FrameData,
    k: &ContractData,
    b: usize,
    o: usize,
    steps: &mut u64,
) -> (r: bool)
    requires
        b < k.body@.len(),
        o < k.outputs@.len(),
        k.events@.len() < u64::MAX,
    ensures
        r ==> output_from_copies(*f, *k, b as int, o as int),
{
    let v = &k.outputs[o].view;
    if !check_plain_view(v) || !some_writes_all(f, k, v) {
        return false;
    }
    let x = v.cells[0].buffer;
    let on = match find_buffer_device(f, x) {
        Some(on) => on,
        None => return false,
    };
    let mut j: usize = 0;
    while j < k.events.len()
        invariant
            b < k.body@.len(),
            j <= k.events@.len(),
            k.events@.len() < u64::MAX,
            forall|n: int|
                0 <= n < j && #[trigger] writes_in(*k, n, x) ==> made_of_copies(
                    *f,
                    *k,
                    b as int,
                    n,
                    on,
                ),
        decreases k.events@.len() - j,
    {
        count(steps, 1);
        if check_writes_in(k, j, x) && !check_made_of_copies(f, k, b, j, on) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(output_from_copies);
        reveal(writes_in);
    }
    true
}

/// Whether some unit of plan `q` decides anything: a hint for whom the index of the writers is
/// worth its making.
pub(crate) fn makes_decisions(d: &DeploymentData, q: usize, steps: &mut u64) -> bool
    requires
        q < d.plans@.len(),
        contracts_named(*d, q as int),
{
    let units = d.plans[q].units.len();
    let mut u: usize = 0;
    while u < units
        invariant
            units == d.plans@[q as int].units@.len(),
            q < d.plans@.len(),
            contracts_named(*d, q as int),
        decreases units - u,
    {
        let body = &contract_at(d, q, u).body;
        let mut b: usize = 0;
        while b < body.len()
            decreases body@.len() - b,
        {
            count(steps, 1);
            let op = body[b].op;
            if op < d.reference_graph.kinds.len() as u64 {
                if let OpKindData::Discrete = &d.reference_graph.kinds[op as usize] {
                    return true;
                }
            }
            b += 1;
        }
        u += 1;
    }
    false
}

} // verus!
