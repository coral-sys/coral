//! **What an output hands on is a whole number in the program** (`check_copies`), for what goes in
//! and for what comes out. These chips read the smallest numbers of a 16-bit float as 0, also where
//! they only pass them on, so an array that is handed on is said to be of whole numbers of the same
//! width.
//!
//! An output hands on in two ways. **It copies a port**: a byte that changes there makes the claim
//! false for the whole run (`copies_exact`). **An operator between moves the numbers** and makes
//! none: a changed byte there makes a result that its operator does not accept.
use crate::misfit::ProgramMisfit;
use crate::operators::*;
use coral_plan_ir::data::*;
use coral_plan_schema::program::{ElementWire, ProgramResultWire, ProgramWire};
use vstd::prelude::*;

verus! {

/// The elements are whole numbers.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn whole_number(e: ElementWire) -> bool {
    !(e is F8E4M3Fn || e is Bf16 || e is F16 || e is F32)
}

/// `whole_number`, decided.
pub fn is_whole_number(e: ElementWire) -> (r: bool)
    ensures
        r == whole_number(e),
{
    !matches!(
        e,
        ElementWire::F8E4M3Fn | ElementWire::Bf16 | ElementWire::F16 | ElementWire::F32
    )
}

/// The slot is a pointer into buffer `b`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn slot_in(l: LaunchData, nth: int, b: u64) -> bool {
    0 <= nth < l.args@.len() && (l.args@[nth] matches ArgData::Ptr { buffer, .. } && buffer.0 == b)
}

/// `slot_in`, decided.
pub fn is_slot_in(l: &LaunchData, nth: u32, b: u64) -> (r: bool)
    ensures
        r == slot_in(*l, nth as int, b),
{
    if nth as usize >= l.args.len() {
        return false;
    }
    match &l.args[nth as usize] {
        ArgData::Ptr { buffer, .. } => buffer.0 == b,
        _ => false,
    }
}

/// Every argument that lies in buffer `b` has whole numbers.
#[verifier::opaque]
pub open spec fn taken_whole(w: ProgramWire, l: LaunchData, b: u64) -> bool {
    forall|i: int|
        0 <= i < w.takes@.len() && slot_in(l, (#[trigger] w.takes@[i]).slot as int, b)
            ==> whole_number(w.takes@[i].array.element)
}

/// Every result that lies in buffer `b` has whole numbers.
#[verifier::opaque]
pub open spec fn given_whole(w: ProgramWire, l: LaunchData, b: u64) -> bool {
    forall|r: int|
        0 <= r < w.gives@.len() && slot_in(l, crate::data::slot_of_result(w, r), b)
            ==> whole_number((#[trigger] w.gives@[r]).array.element)
}

/// `taken_whole`, decided.
fn is_taken_whole(w: &ProgramWire, l: &LaunchData, b: u64) -> (r: bool)
    ensures
        r ==> taken_whole(*w, *l, b),
{
    proof {
        reveal(taken_whole);
    }
    let mut i: usize = 0;
    while i < w.takes.len()
        invariant
            i <= w.takes@.len(),
            forall|k: int|
                0 <= k < i && slot_in(*l, (#[trigger] w.takes@[k]).slot as int, b) ==> whole_number(
                    w.takes@[k].array.element,
                ),
        decreases w.takes@.len() - i,
    {
        let t = &w.takes[i];
        if is_slot_in(l, t.slot, b) && !is_whole_number(t.array.element) {
            return false;
        }
        i += 1;
    }
    true
}

/// `given_whole`, decided.
fn is_given_whole(w: &ProgramWire, l: &LaunchData, b: u64) -> (ok: bool)
    ensures
        ok ==> given_whole(*w, *l, b),
{
    proof {
        reveal(given_whole);
    }
    let mut r: usize = 0;
    while r < w.gives.len()
        invariant
            r <= w.gives@.len(),
            forall|k: int|
                0 <= k < r && slot_in(*l, crate::data::slot_of_result(*w, k), b) ==> whole_number(
                    (#[trigger] w.gives@[k]).array.element,
                ),
        decreases w.gives@.len() - r,
    {
        let g = &w.gives[r];
        let slot = match g.into {
            ProgramResultWire::Fresh(slot) => slot,
            ProgramResultWire::InPlace(argument) => {
                if argument as usize >= w.takes.len() {
                    return false;
                }
                w.takes[argument as usize].slot
            },
        };
        if is_slot_in(l, slot, b) && !is_whole_number(g.array.element) {
            return false;
        }
        r += 1;
    }
    true
}

/// The numbers that port `p` reads are whole ones, and those of each other copy of it.
#[verifier::opaque]
pub open spec fn port_whole(w: ProgramWire, l: LaunchData, c: ContractData, p: int) -> bool {
    &&& 0 <= p < c.inputs@.len()
    &&& forall|q: int, k: int|
        #![trigger c.inputs@[q].view.cells@[k]]
        0 <= q < c.inputs@.len() && (q == p || c.inputs@[q].mirror == Some(p as u64)) && 0 <= k
            < c.inputs@[q].view.cells@.len() ==> taken_whole(
            w,
            l,
            c.inputs@[q].view.cells@[k].buffer.0,
        )
}

/// `port_whole`, soundly.
fn check_port_whole(w: &ProgramWire, l: &LaunchData, c: &ContractData, p: u64) -> (ok: bool)
    ensures
        ok ==> port_whole(*w, *l, *c, p as int),
{
    proof {
        reveal(taken_whole);
    }
    if p >= c.inputs.len() as u64 {
        return false;
    }
    let mut q: usize = 0;
    while q < c.inputs.len()
        invariant
            q <= c.inputs@.len(),
            forall|j: int, k: int|
                #![trigger c.inputs@[j].view.cells@[k]]
                0 <= j < q && (j == p || c.inputs@[j].mirror == Some(p)) && 0 <= k
                    < c.inputs@[j].view.cells@.len() ==> taken_whole(
                    *w,
                    *l,
                    c.inputs@[j].view.cells@[k].buffer.0,
                ),
        decreases c.inputs@.len() - q,
    {
        let port = &c.inputs[q];
        let copy = match port.mirror {
            Some(of) => of == p,
            None => false,
        };
        if q as u64 == p || copy {
            let mut k: usize = 0;
            while k < port.view.cells.len()
                invariant
                    k <= port.view.cells@.len(),
                    forall|j: int|
                        0 <= j < k ==> taken_whole(
                            *w,
                            *l,
                            (#[trigger] port.view.cells@[j]).buffer.0,
                        ),
                decreases port.view.cells@.len() - k,
            {
                if !is_taken_whole(w, l, port.view.cells[k].buffer.0) {
                    return false;
                }
                k += 1;
            }
        }
        q += 1;
    }
    proof {
        reveal(port_whole);
    }
    true
}

/// The numbers that output `o` stores are whole ones.
#[verifier::opaque]
pub open spec fn stored_whole(w: ProgramWire, l: LaunchData, o: OutputData) -> bool {
    forall|k: int|
        0 <= k < o.view.write_units@.len() ==> given_whole(
            w,
            l,
            (#[trigger] o.view.write_units@[k]).buffer.0,
        )
}

/// `stored_whole`, soundly.
fn check_stored_whole(w: &ProgramWire, l: &LaunchData, o: &OutputData) -> (ok: bool)
    ensures
        ok ==> stored_whole(*w, *l, *o),
{
    proof {
        reveal(given_whole);
    }
    let mut k: usize = 0;
    while k < o.view.write_units.len()
        invariant
            k <= o.view.write_units@.len(),
            forall|j: int|
                0 <= j < k ==> given_whole(*w, *l, (#[trigger] o.view.write_units@[j]).buffer.0),
        decreases o.view.write_units@.len() - k,
    {
        if !is_given_whole(w, l, o.view.write_units[k].buffer.0) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(stored_whole);
    }
    true
}

/// **Each output that copies a port has whole numbers in the program**, as it goes in and as it
/// comes out. No exception.
#[verifier::opaque]
pub open spec fn copied_whole(w: ProgramWire, l: LaunchData, c: ContractData) -> bool {
    forall|o: int|
        0 <= o < c.outputs@.len() ==> ((#[trigger] c.outputs@[o]).source matches OperandData::Input(
            p,
        ) ==> port_whole(w, l, c, p as int) && stored_whole(w, l, c.outputs@[o]))
}

/// Node `n` of the contract makes no numbers of its own.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn hands_on(d: DeploymentData, c: ContractData, n: int) -> bool {
    !(c.body@[n].op < d.policy.ops@.len() && makes_numbers(d.policy.ops@[c.body@[n].op as int].id@))
}

/// `hands_on`, decided.
fn is_handing_on(d: &DeploymentData, c: &ContractData, n: usize) -> (r: bool)
    requires
        n < c.body@.len(),
    ensures
        r == hands_on(*d, *c, n as int),
{
    let op = c.body[n].op;
    !(op < d.policy.ops.len() as u64 && check_makes_numbers(d.policy.ops[op as usize].id.as_str()))
}

/// Node `n` is there, and if it hands on it is one of `moved`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn followed(d: DeploymentData, c: ContractData, moved: Seq<bool>, n: int) -> bool {
    0 <= n < c.body@.len() && (hands_on(d, c, n) ==> moved[n])
}

/// What a moved node is given has whole numbers: a port has them, and a node that hands on is a
/// moved one too.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn operand_whole(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    moved: Seq<bool>,
    x: OperandData,
) -> bool {
    match x {
        OperandData::Input(p) => port_whole(w, l, c, p as int),
        OperandData::Body(b) => followed(d, c, moved, b as int),
        OperandData::Carry { init, body, .. } | OperandData::Extended { init, body, .. } => {
            port_whole(w, l, c, init as int) && followed(d, c, moved, body as int)
        },
    }
}

/// Output `o` has its numbers from a node that makes them, or from a moved one, and then what is
/// stored has whole numbers.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn output_followed(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    moved: Seq<bool>,
    o: OutputData,
) -> bool {
    match o.source {
        OperandData::Input(_) => true,
        OperandData::Body(b) => followed(d, c, moved, b as int) && (moved[b as int]
            ==> stored_whole(w, l, o)),
        OperandData::Carry { init, body, .. } => followed(d, c, moved, body as int) && (
        moved[body as int] ==> stored_whole(w, l, o) && port_whole(w, l, c, init as int)),
        // No contract has it: a value of another item is that item's to store (`output_follows`).
        OperandData::Extended { .. } => false,
    }
}

/// `moved` are nodes that hand on, every one of them from which an output has its numbers among
/// them, and what they are given has whole numbers.
#[verifier::opaque]
pub open spec fn moves_followed(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
    moved: Seq<bool>,
) -> bool {
    &&& moved.len() == c.body@.len()
    &&& forall|o: int|
        0 <= o < c.outputs@.len() ==> output_followed(d, w, l, c, moved, #[trigger] c.outputs@[o])
    &&& forall|n: int, k: int|
        #![trigger c.body@[n].args@[k]]
        0 <= n < c.body@.len() && moved[n] && 0 <= k < c.body@[n].args@.len() ==> operand_whole(
            d,
            w,
            l,
            c,
            moved,
            c.body@[n].args@[k],
        )
}

/// **What an operator hands on to an output has whole numbers in the program**, from the array that
/// it comes from to the one that it goes to.
#[verifier::opaque]
pub open spec fn moved_whole(
    d: DeploymentData,
    w: ProgramWire,
    l: LaunchData,
    c: ContractData,
) -> bool {
    exists|moved: Seq<bool>| #[trigger] moves_followed(d, w, l, c, moved)
}

/// The node behind operand `x`, if a node is.
fn node_of(x: &OperandData) -> (r: Option<u64>) {
    match x {
        OperandData::Input(_) => None,
        OperandData::Body(b) => Some(*b),
        OperandData::Carry { body, .. } | OperandData::Extended { body, .. } => Some(*body),
    }
}

/// Marks the node behind `x`, if it hands on.
fn mark(d: &DeploymentData, c: &ContractData, x: &OperandData, moved: &mut Vec<bool>)
    requires
        old(moved)@.len() == c.body@.len(),
    ensures
        final(moved)@.len() == old(moved)@.len(),
{
    if let Some(b) = node_of(x) {
        if b < c.body.len() as u64 && is_handing_on(d, c, b as usize) {
            moved.set(b as usize, true);
        }
    }
}

/// The nodes that hand their numbers on to an output. What they are is checked behind it, so
/// nothing is promised here.
fn find_moved(d: &DeploymentData, c: &ContractData) -> (moved: Vec<bool>)
    ensures
        moved@.len() == c.body@.len(),
{
    let mut moved: Vec<bool> = Vec::new();
    while moved.len() < c.body.len()
        invariant
            moved@.len() <= c.body@.len(),
        decreases c.body@.len() - moved@.len(),
    {
        moved.push(false);
    }
    let mut o: usize = 0;
    while o < c.outputs.len()
        invariant
            moved@.len() == c.body@.len(),
        decreases c.outputs@.len() - o,
    {
        mark(d, c, &c.outputs[o].source, &mut moved);
        o += 1;
    }
    let mut n: usize = c.body.len();
    while n > 0
        invariant
            n <= c.body@.len(),
            moved@.len() == c.body@.len(),
        decreases n,
    {
        n -= 1;
        if moved[n] {
            let mut k: usize = 0;
            while k < c.body[n].args.len()
                invariant
                    n < c.body@.len(),
                    moved@.len() == c.body@.len(),
                decreases c.body@[n as int].args@.len() - k,
            {
                mark(d, c, &c.body[n].args[k], &mut moved);
                k += 1;
            }
        }
    }
    moved
}

/// `followed`, decided.
fn is_followed(d: &DeploymentData, c: &ContractData, moved: &Vec<bool>, n: u64) -> (r: bool)
    requires
        moved@.len() == c.body@.len(),
    ensures
        r ==> followed(*d, *c, moved@, n as int),
{
    n < c.body.len() as u64 && (moved[n as usize] || !is_handing_on(d, c, n as usize))
}

/// `operand_whole`, soundly.
fn check_operand_whole(
    d: &DeploymentData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    moved: &Vec<bool>,
    x: &OperandData,
) -> (r: bool)
    requires
        moved@.len() == c.body@.len(),
    ensures
        r ==> operand_whole(*d, *w, *l, *c, moved@, *x),
{
    match x {
        OperandData::Input(p) => check_port_whole(w, l, c, *p),
        OperandData::Body(b) => is_followed(d, c, moved, *b),
        OperandData::Carry { init, body, .. } | OperandData::Extended { init, body, .. } => {
            check_port_whole(w, l, c, *init) && is_followed(d, c, moved, *body)
        },
    }
}

/// `output_followed`, soundly.
fn check_output_followed(
    d: &DeploymentData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
    moved: &Vec<bool>,
    o: &OutputData,
) -> (r: bool)
    requires
        moved@.len() == c.body@.len(),
    ensures
        r ==> output_followed(*d, *w, *l, *c, moved@, *o),
{
    let (init, b) = match &o.source {
        OperandData::Input(_) => return true,
        OperandData::Body(b) => (None, *b),
        OperandData::Carry { init, body, .. } => (Some(*init), *body),
        OperandData::Extended { .. } => return false,
    };
    if b >= c.body.len() as u64 || !is_followed(d, c, moved, b) {
        return false;
    }
    if !moved[b as usize] {
        return true;
    }
    if let Some(p) = init {
        if !check_port_whole(w, l, c, p) {
            return false;
        }
    }
    check_stored_whole(w, l, o)
}

/// `moved_whole`, soundly.
pub fn check_moved_whole(
    d: &DeploymentData,
    w: &ProgramWire,
    l: &LaunchData,
    c: &ContractData,
) -> (ok: bool)
    ensures
        ok ==> moved_whole(*d, *w, *l, *c),
{
    proof {
        reveal(moved_whole);
    }
    let moved = find_moved(d, c);
    let mut o: usize = 0;
    while o < c.outputs.len()
        invariant
            o <= c.outputs@.len(),
            moved@.len() == c.body@.len(),
            forall|j: int|
                0 <= j < o ==> output_followed(*d, *w, *l, *c, moved@, #[trigger] c.outputs@[j]),
        decreases c.outputs@.len() - o,
    {
        if !check_output_followed(d, w, l, c, &moved, &c.outputs[o]) {
            return false;
        }
        o += 1;
    }
    let mut n: usize = 0;
    while n < c.body.len()
        invariant
            n <= c.body@.len(),
            moved@.len() == c.body@.len(),
            forall|m: int, k: int|
                #![trigger c.body@[m].args@[k]]
                0 <= m < n && moved@[m] && 0 <= k < c.body@[m].args@.len() ==> operand_whole(
                    *d,
                    *w,
                    *l,
                    *c,
                    moved@,
                    c.body@[m].args@[k],
                ),
        decreases c.body@.len() - n,
    {
        if moved[n] {
            let args = &c.body[n].args;
            let mut k: usize = 0;
            while k < args.len()
                invariant
                    k <= args@.len(),
                    moved@.len() == c.body@.len(),
                    forall|j: int|
                        0 <= j < k ==> operand_whole(*d, *w, *l, *c, moved@, #[trigger] args@[j]),
                decreases args@.len() - k,
            {
                if !check_operand_whole(d, w, l, c, &moved, &args[k]) {
                    return false;
                }
                k += 1;
            }
        }
        n += 1;
    }
    proof {
        reveal(moves_followed);
        assert(moves_followed(*d, *w, *l, *c, moved@));
    }
    true
}

/// Whether every output that copies a port has whole numbers.
pub fn check_copies(w: &ProgramWire, l: &LaunchData, c: &ContractData) -> (r: Result<
    (),
    ProgramMisfit,
>)
    ensures
        r is Ok ==> copied_whole(*w, *l, *c),
{
    let mut o: usize = 0;
    while o < c.outputs.len()
        invariant
            o <= c.outputs@.len(),
            forall|j: int|
                0 <= j < o ==> ((#[trigger] c.outputs@[j]).source matches OperandData::Input(p)
                    ==> port_whole(*w, *l, *c, p as int) && stored_whole(*w, *l, c.outputs@[j])),
        decreases c.outputs@.len() - o,
    {
        let output = &c.outputs[o];
        if let OperandData::Input(p) = &output.source {
            if !check_port_whole(w, l, c, *p) || !check_stored_whole(w, l, output) {
                return Err(ProgramMisfit::FloatsCopied);
            }
        }
        o += 1;
    }
    proof {
        reveal(copied_whole);
    }
    Ok(())
}

} // verus!
