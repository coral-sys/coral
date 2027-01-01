//! **Every program that a deployment launches fits its launch** (`check_plans`): the sentence that
//! a start says of its plans.
//!
//! It holds for plans of both kinds. A plan over ranks has every part of a value itself, one array
//! on one chip. An older kind cuts a value inside its programs, and of the cut nothing is said
//! here. `cut_inside` names that kind, and `plans_move_whole` is what the older kind does not have
//! either.
use crate::bytes::*;
use crate::chips::*;
use crate::copies::*;
use crate::data::*;
use crate::formats::*;
use crate::misfit::ProgramMisfit;
use crate::one_array::*;
use crate::taken::*;
use crate::two_plans::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_driver::arrays::format_of;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::fits::fits;
use coral_collections::same::same_bytes;
use coral_plan_ir::data::*;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramResultWire, ProgramWire,
};
use vstd::prelude::*;

verus! {

/// Launch `l` runs a program: it is no copy and stands on no host.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn runs_program(devices: Seq<DeviceData>, l: LaunchData) -> bool {
    l.peer is None && !(l.device < devices.len() && devices[l.device as int].kind is Host)
}

/// `runs_program`, decided.
pub fn is_running_program(devices: &[DeviceData], l: &LaunchData) -> (r: bool)
    ensures
        r == runs_program(devices@, *l),
{
    let on_host = l.device < devices.len() as u64
        && matches!(
        devices[l.device as usize].kind,
        DeviceKindData::Host
    );
    l.peer.is_none() && !on_host
}

/// Some launch of contract `c` runs a program.
#[verifier::opaque]
pub open spec fn asks_program(devices: Seq<DeviceData>, c: ContractData) -> bool {
    exists|e: int, l: int|
        0 <= e < c.events@.len() && 0 <= l < c.events@[e].launches@.len() && runs_program(
            devices,
            #[trigger] c.events@[e].launches@[l],
        )
}

/// **Program `w` is the one that contract `c` of plan `q` asks for**: it speaks of the same bytes
/// in the same number formats, it is handed only what the contract names and takes for good only
/// what is written, what it copies from a port has whole numbers, and every value is made on a chip
/// that has all it is made of.
#[verifier::opaque]
pub open spec fn program_fits(d: DeploymentData, q: int, c: ContractData, w: ProgramWire) -> bool {
    let e = c.events@[0];
    let l = e.launches@[0];
    &&& c.events@.len() == 1 && e.launches@.len() == 1
    &&& l.digest@ == w.text_sha256@
    &&& in_place_right(w)
    &&& taken_named(w, l, e)
    &&& taken_written(w, l, e)
    &&& forall|file: Seq<u8>| #[trigger] fits(d.den(), q as nat, data_of(w, file), e.den())
    &&& formats_right(d, q, c, w)
    &&& copied_whole(w, l, c)
    &&& on_their_chips(d, d.plans@[q].frame, w, l, c)
}

/// The contract of unit `u` of plan `q`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn contract_at(d: DeploymentData, q: int, u: int) -> ContractData {
    d.contracts@[d.plans@[q].units@[u].contract.0 as int]
}

/// Unit `u` of plan `q` runs no program, or one of `ps`, which fits.
#[verifier::opaque]
pub open spec fn unit_fits(d: DeploymentData, ps: Seq<&ProgramWire>, q: int, u: int) -> bool {
    &&& d.plans@[q].units@[u].contract.0 < d.contracts@.len()
    &&& asks_program(d.devices@, contract_at(d, q, u)) ==> exists|i: int|
        0 <= i < ps.len() && program_fits(d, q, contract_at(d, q, u), *#[trigger] ps[i])
}

/// Every unit of every plan that runs a program runs one of `ps`, and that one fits.
#[verifier::opaque]
pub open spec fn units_fit(d: DeploymentData, ps: Seq<&ProgramWire>) -> bool {
    forall|q: int, u: int|
        #![trigger d.plans@[q].units@[u]]
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> unit_fits(d, ps, q, u)
}

/// **Every unit of every plan that runs a program runs one of `ps`, and that one fits**
/// (`units_fit`). Each program has a text of its own, and an array means the same to all programs
/// of a plan (`one_array`). What a record leaves for the next one means the same to all programs of
/// any two plans (`one_array_in_both`).
#[verifier::opaque]
pub open spec fn plans_fit(d: DeploymentData, ps: Seq<&ProgramWire>) -> bool {
    &&& units_fit(d, ps)
    &&& texts_differ(ps)
    &&& forall|q: int| 0 <= q < d.plans@.len() ==> #[trigger] one_array(d, q, ps)
    &&& forall|q: int, p: int|
        0 <= q <= p < d.plans@.len() ==> #[trigger] one_array_in_both(d, q, p, ps)
}

/// **A value is cut over the chips inside one of the programs, or lies on several as one result.**
/// The plan does not say so, and the claim about values does not speak of such a server: a target
/// of the served list has none.
#[verifier::opaque]
pub open spec fn cut_inside(ps: Seq<&ProgramWire>) -> bool {
    exists|i: int| 0 <= i < ps.len() && !ported(*#[trigger] ps[i])
}

/// The first program that cuts a value inside itself.
pub fn find_cut_inside(ps: &[&ProgramWire]) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < ps@.len() && !ported(*ps@[i as int]),
        r is Some == cut_inside(ps@),
{
    proof {
        reveal(cut_inside);
    }
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
            forall|j: int| 0 <= j < i ==> ported(*#[trigger] ps@[j]),
        decreases ps@.len() - i,
    {
        proof {
            reveal(cut_inside);
        }
        if !has_ports(ps[i]) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// `cut_inside`, decided.
pub fn is_cut_inside(ps: &[&ProgramWire]) -> (r: bool)
    ensures
        r == cut_inside(ps@),
{
    proof {
        reveal(cut_inside);
    }
    find_cut_inside(ps).is_some()
}

/// Unit `u` of plan `q` runs no program, or one of `ps` in which every number that an operator
/// hands on is a whole one.
#[verifier::opaque]
pub open spec fn unit_moves_whole(
    d: DeploymentData,
    ps: Seq<&ProgramWire>,
    q: int,
    u: int,
) -> bool {
    let c = contract_at(d, q, u);
    let l = c.events@[0].launches@[0];
    asks_program(d.devices@, c) ==> exists|i: int|
        0 <= i < ps.len() && (#[trigger] ps[i]).text_sha256@ == l.digest@ && moved_whole(
            d,
            *ps[i],
            l,
            c,
        )
}

/// **No program of a unit hands on a float by an operator that makes no numbers**, such as the
/// lookup of a row in a table. Where one does, a chip can change the smallest numbers on the way,
/// and the rows that they stand in are then no right ones. A target of the served list has none.
#[verifier::opaque]
pub open spec fn plans_move_whole(d: DeploymentData, ps: Seq<&ProgramWire>) -> bool {
    forall|q: int, u: int|
        #![trigger d.plans@[q].units@[u]]
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> unit_moves_whole(
            d,
            ps,
            q,
            u,
        )
}

/// **A program of the plan copies floats**: an operator that makes no numbers hands them on.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn copies_floats(d: DeploymentData, ps: Seq<&ProgramWire>) -> bool {
    !plans_move_whole(d, ps)
}

/// `unit_moves_whole`, soundly.
fn check_unit_moves(d: &DeploymentData, ps: &[&ProgramWire], q: usize, u: usize) -> (r: Result<
    (),
    ProgramMisfit,
>)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
    ensures
        r is Ok ==> unit_moves_whole(*d, ps@, q as int, u as int),
{
    proof {
        reveal(unit_moves_whole);
    }
    let at = d.plans[q].units[u].contract.0;
    if at >= d.contracts.len() as u64 {
        return Err(ProgramMisfit::NoProgram);
    }
    let c = &d.contracts[at as usize];
    if !is_asking_program(d.devices.as_slice(), c) {
        return Ok(());
    }
    if c.events.len() != 1 || c.events[0].launches.len() != 1 {
        return Err(ProgramMisfit::NotOneLaunch);
    }
    let l = &c.events[0].launches[0];
    let Some(i) = find_program(ps, l.digest.as_slice()) else {
        return Err(ProgramMisfit::NoProgram);
    };
    if !check_moved_whole(d, ps[i], l, c) {
        return Err(ProgramMisfit::FloatsMoved);
    }
    Ok(())
}

/// Whether `plans_move_whole`.
///
/// # Errors
/// The first unit whose program hands on a float.
pub fn check_moves(d: &DeploymentData, ps: &[&ProgramWire]) -> (r: Result<(), ProgramMisfitAt>)
    ensures
        r is Ok ==> plans_move_whole(*d, ps@),
{
    proof {
        reveal(unit_moves_whole);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: int, u: int|
                #![trigger d.plans@[x].units@[u]]
                0 <= x < q && 0 <= u < d.plans@[x].units@.len() ==> unit_moves_whole(*d, ps@, x, u),
        decreases d.plans@.len() - q,
    {
        proof {
            reveal(unit_moves_whole);
        }
        let mut u: usize = 0;
        while u < d.plans[q].units.len()
            invariant
                q < d.plans@.len(),
                u <= d.plans@[q as int].units@.len(),
                forall|y: int|
                    #![trigger d.plans@[q as int].units@[y]]
                    0 <= y < u ==> unit_moves_whole(*d, ps@, q as int, y),
            decreases d.plans@[q as int].units@.len() - u,
        {
            proof {
                reveal(unit_moves_whole);
            }
            if let Err(why) = check_unit_moves(d, ps, q, u) {
                return Err(ProgramMisfitAt { plan: q, unit: u, why });
            }
            u += 1;
        }
        q += 1;
    }
    proof {
        reveal(plans_move_whole);
    }
    Ok(())
}

/// The number of a format.
fn number_of(e: ElementWire) -> (r: u8)
    ensures
        r == format_of(e).0,
{
    match e {
        ElementWire::Bool => 0,
        ElementWire::I8 => 1,
        ElementWire::I32 => 2,
        ElementWire::I64 => 3,
        ElementWire::U8 => 4,
        ElementWire::U16 => 5,
        ElementWire::U32 => 6,
        ElementWire::F8E4M3Fn => 7,
        ElementWire::Bf16 => 8,
        ElementWire::F16 => 9,
        ElementWire::F32 => 10,
    }
}

/// Whether two arrays have one format.
pub fn is_same_element(a: ElementWire, b: ElementWire) -> (r: bool)
    ensures
        r == (a == b),
{
    number_of(a) == number_of(b)
}

/// Whether two arrays are of one kind and lie on the same chips.
pub(crate) fn is_same_array(a: &ProgramArrayWire, b: &ProgramArrayWire) -> (r: bool)
    ensures
        r ==> kind_of(*a) == kind_of(*b) && a.place == b.place && a.element == b.element && a.shape@
            == b.shape@,
{
    let place = match (a.place, b.place) {
        (ProgramPlaceWire::OnChip(x), ProgramPlaceWire::OnChip(y)) => x == y,
        (ProgramPlaceWire::Whole, ProgramPlaceWire::Whole) => true,
        (
            ProgramPlaceWire::Cut { axis: a, parts: p },
            ProgramPlaceWire::Cut { axis: b, parts: q },
        ) => a == b && p == q,
        _ => false,
    };
    if !place || number_of(a.element) != number_of(b.element) || a.shape.len() != b.shape.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.shape.len()
        invariant
            i <= a.shape@.len() && a.shape@.len() == b.shape@.len(),
            forall|j: int| 0 <= j < i ==> a.shape@[j] == b.shape@[j],
        decreases a.shape@.len() - i,
    {
        if a.shape[i] != b.shape[i] {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a.shape@ =~= b.shape@);
        assert(kind_of(*a) == kind_of(*b));
    }
    true
}

/// Whether the results in place are right.
fn check_in_place(w: &ProgramWire) -> (ok: bool)
    ensures
        ok ==> in_place_right(*w),
{
    let mut r: usize = 0;
    while r < w.gives.len()
        invariant
            r <= w.gives@.len(),
            forall|x: int|
                #![trigger w.gives@[x]]
                0 <= x < r ==> (argument_of(*w, x) matches Some(i) ==> i < w.takes@.len()
                    && w.takes@[i].donated && kind_of(w.takes@[i].array) == kind_of(
                    w.gives@[x].array,
                ) && w.takes@[i].array.place == w.gives@[x].array.place && whole_number(
                    w.gives@[x].array.element,
                )),
            forall|x: int, y: int|
                #![trigger w.gives@[x], w.gives@[y]]
                0 <= x < y < r && argument_of(*w, x) is Some ==> argument_of(*w, x) != argument_of(
                    *w,
                    y,
                ),
        decreases w.gives@.len() - r,
    {
        if let ProgramResultWire::InPlace(argument) = w.gives[r].into {
            if argument as usize >= w.takes.len() {
                return false;
            }
            let t = &w.takes[argument as usize];
            if !t.donated || !is_same_array(&t.array, &w.gives[r].array) {
                return false;
            }
            if !is_whole_number(w.gives[r].array.element) {
                return false;
            }
            let mut x: usize = 0;
            while x < r
                invariant
                    x <= r < w.gives@.len(),
                    forall|y: int|
                        0 <= y < x ==> (#[trigger] w.gives@[y]).into != ProgramResultWire::InPlace(
                            argument,
                        ),
                decreases r - x,
            {
                if let ProgramResultWire::InPlace(other) = w.gives[x].into {
                    if other == argument {
                        return false;
                    }
                }
                x += 1;
            }
        }
        r += 1;
    }
    proof {
        reveal(in_place_right);
    }
    true
}

/// `program_fits`, soundly.
fn check_program(d: &DeploymentData, q: usize, c: &ContractData, w: &ProgramWire) -> (r: Result<
    (),
    ProgramMisfit,
>)
    requires
        q < d.plans@.len(),
    ensures
        r is Ok ==> program_fits(*d, q as int, *c, *w),
{
    if c.events.len() != 1 || c.events[0].launches.len() != 1 {
        return Err(ProgramMisfit::NotOneLaunch);
    }
    let e = &c.events[0];
    let l = &e.launches[0];
    if !same_bytes(l.digest.as_slice(), w.text_sha256.as_slice()) {
        return Err(ProgramMisfit::OtherText);
    }
    if !check_in_place(w) {
        return Err(ProgramMisfit::InPlace);
    }
    check_bytes(d, q, e, w)?;
    let f = &d.plans[q].frame;
    check_taken_named(f, w, l, e)?;
    check_taken_written(w, l, e)?;
    // The copies first: a float that is copied is refused as such, whatever its format.
    check_copies(w, l, c)?;
    check_formats(d, q, c, w)?;
    check_chips(d, f, w, l, c)?;
    proof {
        reveal(program_fits);
    }
    Ok(())
}

/// Whether a launch of `c` runs a program.
pub(crate) fn is_asking_program(devices: &[DeviceData], c: &ContractData) -> (r: bool)
    ensures
        r == asks_program(devices@, *c),
{
    proof {
        reveal(asks_program);
    }
    let mut e: usize = 0;
    while e < c.events.len()
        invariant
            e <= c.events@.len(),
            forall|x: int, y: int|
                0 <= x < e && 0 <= y < c.events@[x].launches@.len() ==> !runs_program(
                    devices@,
                    #[trigger] c.events@[x].launches@[y],
                ),
        decreases c.events@.len() - e,
    {
        proof {
            reveal(asks_program);
        }
        let ls = &c.events[e].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                e < c.events@.len() && ls == &c.events@[e as int].launches,
                l <= ls@.len(),
                forall|y: int| 0 <= y < l ==> !runs_program(devices@, #[trigger] ls@[y]),
            decreases ls@.len() - l,
        {
            proof {
                reveal(asks_program);
            }
            if is_running_program(devices, &ls[l]) {
                assert(runs_program(devices@, c.events@[e as int].launches@[l as int]));
                return true;
            }
            l += 1;
        }
        e += 1;
    }
    false
}

/// The program of `ps` with the text of digest `text`.
pub(crate) fn find_program(ps: &[&ProgramWire], text: &[u8]) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < ps@.len() && ps@[i as int].text_sha256@ == text@,
{
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len(),
        decreases ps@.len() - i,
    {
        if same_bytes(ps[i].text_sha256.as_slice(), text) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Where a start found that a program does not fit, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramMisfitAt {
    /// The plan, by its place in the deployment.
    pub plan: usize,
    /// The unit, by its place in the plan.
    pub unit: usize,
    /// Why.
    pub why: ProgramMisfit,
}

/// `unit_fits`, soundly. `false` in a yes: the unit runs no program.
fn check_unit(d: &DeploymentData, ps: &[&ProgramWire], q: usize, u: usize) -> (r: Result<
    bool,
    ProgramMisfit,
>)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
    ensures
        r is Ok ==> unit_fits(*d, ps@, q as int, u as int),
{
    proof {
        reveal(unit_fits);
    }
    let at = d.plans[q].units[u].contract.0;
    if at >= d.contracts.len() as u64 {
        return Err(ProgramMisfit::NoProgram);
    }
    let c = &d.contracts[at as usize];
    if !is_asking_program(d.devices.as_slice(), c) {
        return Ok(false);
    }
    if c.events.len() != 1 || c.events[0].launches.len() != 1 {
        return Err(ProgramMisfit::NotOneLaunch);
    }
    let Some(i) = find_program(ps, c.events[0].launches[0].digest.as_slice()) else {
        return Err(ProgramMisfit::NoProgram);
    };
    check_program(d, q, c, ps[i])?;
    assert(program_fits(*d, q as int, *c, *ps@[i as int]));
    Ok(true)
}

/// **Holds every unit of every plan to its program among `ps`.** Gives how many units run one.
///
/// # Errors
/// The first unit whose program is not there or does not fit.
pub fn check_plans(d: &DeploymentData, ps: &[&ProgramWire]) -> (r: Result<usize, ProgramMisfitAt>)
    ensures
        r is Ok ==> plans_fit(*d, ps@),
{
    proof {
        reveal(unit_fits);
    }
    if !check_texts_differ(ps) {
        return Err(ProgramMisfitAt { plan: 0, unit: 0, why: ProgramMisfit::TextTwice });
    }
    let mut asked: usize = 0;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: int, u: int|
                #![trigger d.plans@[x].units@[u]]
                0 <= x < q && 0 <= u < d.plans@[x].units@.len() ==> unit_fits(*d, ps@, x, u),
        decreases d.plans@.len() - q,
    {
        proof {
            reveal(unit_fits);
        }
        let mut u: usize = 0;
        while u < d.plans[q].units.len()
            invariant
                q < d.plans@.len(),
                u <= d.plans@[q as int].units@.len(),
                forall|y: int|
                    #![trigger d.plans@[q as int].units@[y]]
                    0 <= y < u ==> unit_fits(*d, ps@, q as int, y),
            decreases d.plans@[q as int].units@.len() - u,
        {
            proof {
                reveal(unit_fits);
            }
            match check_unit(d, ps, q, u) {
                Ok(runs) => {
                    if runs {
                        asked = asked.saturating_add(1);
                    }
                },
                Err(why) => return Err(ProgramMisfitAt { plan: q, unit: u, why }),
            }
            u += 1;
        }
        q += 1;
    }
    proof {
        reveal(units_fit);
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            texts_differ(ps@),
            forall|x: int| 0 <= x < q ==> #[trigger] one_array(*d, x, ps@),
        decreases d.plans@.len() - q,
    {
        proof {
            reveal(unit_fits);
        }
        if let Err((unit, why)) = check_one_array(d, q, ps) {
            return Err(ProgramMisfitAt { plan: q, unit, why });
        }
        q += 1;
    }
    if let Err((plan, unit, why)) = check_plan_pairs(d, ps) {
        return Err(ProgramMisfitAt { plan, unit, why });
    }
    proof {
        reveal(plans_fit);
    }
    Ok(asked)
}

} // verus!
