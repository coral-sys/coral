//! **A program and the one launch of a contract speak of the same bytes** (`check_bytes`, which
//! shows `fits`).
use crate::apart::*;
use crate::cover::*;
#[cfg(verus_keep_ghost)]
use crate::data::*;
use crate::misfit::ProgramMisfit;
use crate::places::*;
use crate::reads::*;
use crate::slots::*;
use coral_backend_compiled_driver::arrays::ArrayType;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::fits::*;
use coral_collections::same::same_bytes;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::{buf_ready, lemma_frame_params};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::program::{ProgramArrayWire, ProgramResultWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The bytes of the whole array. `None` when they do not fit the number.
pub(crate) fn length_of(a: &ProgramArrayWire) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == size_of(kind_of(*a)),
{
    let mut dims: Vec<u64> = Vec::new();
    while dims.len() < a.shape.len()
        invariant
            dims@.len() <= a.shape@.len(),
            dims@ == a.shape@.take(dims@.len() as int),
        decreases a.shape@.len() - dims@.len(),
    {
        let ghost was = dims@;
        dims.push(a.shape[dims.len()]);
        assert(dims@ =~= a.shape@.take(dims@.len() as int));
    }
    assert(dims@ =~= a.shape@);
    let of = ArrayType { element: a.element, dims };
    assert(of.kind() == kind_of(*a));
    of.bytes()
}

/// `p` is where the launch lays the array `a` under pointer `nth`.
pub(crate) open spec fn laid_at(
    f: FrameData,
    l: LaunchData,
    nth: int,
    a: ProgramArrayWire,
    p: ArrayPlace,
) -> bool {
    &&& points_to(l, nth, p)
    &&& p.len == size_of(kind_of(a))
    &&& p.buffer < f.buffers@.len() && inside(f, p)
}

/// Where the launch lays the array `a` under pointer `nth`.
fn find_laid(f: &FrameData, l: &LaunchData, nth: u32, a: &ProgramArrayWire, steps: &mut u64) -> (r:
    Option<ArrayPlace>)
    ensures
        r matches Some(p) ==> laid_at(*f, *l, nth as int, *a, p),
{
    let p = find_place(l, nth, length_of(a)?)?;
    if p.buffer < f.buffers.len() as u64 && check_inside(f, &p, steps) {
        Some(p)
    } else {
        None
    }
}

/// Where the arguments lie.
pub(crate) fn find_taken(f: &FrameData, l: &LaunchData, w: &ProgramWire, steps: &mut u64) -> (r:
    Option<Vec<ArrayPlace>>)
    ensures
        r matches Some(ps) ==> ps@.len() == w.takes@.len() && forall|i: int|
            0 <= i < ps@.len() ==> laid_at(
                *f,
                *l,
                w.takes@[i].slot as int,
                w.takes@[i].array,
                #[trigger] ps@[i],
            ),
{
    let mut ps: Vec<ArrayPlace> = Vec::new();
    while ps.len() < w.takes.len()
        invariant
            ps@.len() <= w.takes@.len(),
            forall|i: int|
                0 <= i < ps@.len() ==> laid_at(
                    *f,
                    *l,
                    w.takes@[i].slot as int,
                    w.takes@[i].array,
                    #[trigger] ps@[i],
                ),
        decreases w.takes@.len() - ps@.len(),
    {
        let t = &w.takes[ps.len()];
        ps.push(find_laid(f, l, t.slot, &t.array, steps)?);
    }
    Some(ps)
}

/// Where the results lie.
pub(crate) fn find_given(f: &FrameData, l: &LaunchData, w: &ProgramWire, steps: &mut u64) -> (r:
    Option<Vec<ArrayPlace>>)
    ensures
        r matches Some(ps) ==> ps@.len() == w.gives@.len() && forall|r: int|
            0 <= r < ps@.len() ==> laid_at(
                *f,
                *l,
                slot_of_result(*w, r),
                w.gives@[r].array,
                #[trigger] ps@[r],
            ),
{
    let mut ps: Vec<ArrayPlace> = Vec::new();
    while ps.len() < w.gives.len()
        invariant
            ps@.len() <= w.gives@.len(),
            forall|r: int|
                0 <= r < ps@.len() ==> laid_at(
                    *f,
                    *l,
                    slot_of_result(*w, r),
                    w.gives@[r].array,
                    #[trigger] ps@[r],
                ),
        decreases w.gives@.len() - ps@.len(),
    {
        let g = &w.gives[ps.len()];
        let slot = match g.into {
            ProgramResultWire::Fresh(slot) => slot,
            ProgramResultWire::InPlace(argument) => {
                if argument as usize >= w.takes.len() {
                    return None;
                }
                w.takes[argument as usize].slot
            },
        };
        ps.push(find_laid(f, l, slot, &g.array, steps)?);
    }
    Some(ps)
}

/// The new result `r`, which lies at `p`, begins its buffer, and the event's writes name every byte
/// of it.
spec fn new_all_written(f: FrameData, e: EventData, p: ArrayPlace) -> bool {
    p.from == 0 && bytes_named(f, e.writes@, BufferIx(p.buffer), 0, p.len as int)
}

/// Whether the event's writes name every byte of each new result.
fn check_new_written(f: &FrameData, e: &EventData, w: &ProgramWire, ps: &Vec<ArrayPlace>) -> (ok:
    bool)
    requires
        ps@.len() == w.gives@.len(),
    ensures
        ok ==> forall|r: int|
            0 <= r < ps@.len() && w.gives@[r].into is Fresh ==> new_all_written(
                *f,
                *e,
                #[trigger] ps@[r],
            ),
{
    let mut r: usize = 0;
    while r < ps.len()
        invariant
            r <= ps@.len() && ps@.len() == w.gives@.len(),
            forall|k: int|
                0 <= k < r && w.gives@[k].into is Fresh ==> new_all_written(
                    *f,
                    *e,
                    #[trigger] ps@[k],
                ),
        decreases ps@.len() - r,
    {
        if let ProgramResultWire::Fresh(_) = w.gives[r].into {
            let p = &ps[r];
            if p.from != 0 || p.len > i64::MAX as u64 || !check_all_written(
                f,
                &e.writes,
                BufferIx(p.buffer),
                p.len as i64,
            ) {
                return false;
            }
        }
        r += 1;
    }
    true
}

/// The port of an array that the launch lays at `p` is just the bytes of `p`.
pub(crate) proof fn lemma_port(
    f: FrameData,
    l: LaunchData,
    nth: int,
    a: ProgramArrayWire,
    p: ArrayPlace,
    mesh: int,
    at: (Args, Mem),
)
    requires
        laid_at(f, l, nth, a, p),
        ready(at.0, f),
    ensures
        at.0.base.contains_key(BufferId(p.buffer as nat)),
        port_bytes(port_of(nth, a, mesh), received(l.den(), at.0, at.1)) == bytes_at(at.0, p),
{
    reveal(ready);
    reveal(points_to);
    assert(buf_ready(at.0, f, p.buffer as int));
}

/// The three sentences about bytes, from what the checks have shown.
proof fn lemma_bytes(
    f: FrameData,
    e: EventData,
    w: ProgramWire,
    file: Seq<u8>,
    taken: Seq<ArrayPlace>,
    given: Seq<ArrayPlace>,
    at: (Args, Mem),
)
    requires
        e.launches@.len() == 1,
        ready(at.0, f),
        ints_hold(asserts_den(e.int_pre@), at.1, at.0),
        taken.len() == w.takes@.len() && given.len() == w.gives@.len(),
        forall|i: int|
            0 <= i < taken.len() ==> laid_at(
                f,
                e.launches@[0],
                w.takes@[i].slot as int,
                w.takes@[i].array,
                #[trigger] taken[i],
            ),
        forall|r: int|
            0 <= r < given.len() ==> laid_at(
                f,
                e.launches@[0],
                slot_of_result(w, r),
                w.gives@[r].array,
                #[trigger] given[r],
            ),
        reads_held(f, taken, e.reads@, e.int_pre@),
        writes_held(f, given, e.writes@, e.int_pre@),
        forall|r: int|
            0 <= r < given.len() && w.gives@[r].into is Fresh ==> new_all_written(
                f,
                e,
                #[trigger] given[r],
            ),
    ensures
        reads_taken(data_of(w, file), e.den(), at.0, at.1),
        writes_given(data_of(w, file), e.den(), at.0, at.1),
        new_written(data_of(w, file), e.den(), at.0, at.1),
{
    let (args, m) = at;
    reveal(EventData::den);
    let (p, d, l) = (data_of(w, file), e.den(), e.launches@[0]);
    let words = received(l.den(), args, m);
    assert(d.launches[0] == l.den());
    assert forall|i: int| 0 <= i < p.takes.len() implies port_bytes(#[trigger] p.takes[i], words)
        == bytes_at(args, taken[i]) by {
        lemma_port(f, l, w.takes@[i].slot as int, w.takes@[i].array, taken[i], w.mesh as int, at);
    }
    assert forall|r: int| 0 <= r < p.gives.len() implies port_bytes(#[trigger] p.gives[r], words)
        == bytes_at(args, given[r]) by {
        lemma_port(
            f,
            l,
            slot_of_result(w, r),
            w.gives@[r].array,
            given[r],
            w.mesh as int,
            (args, m),
        );
    }
    assert(reads_taken(p, d, args, m)) by {
        reveal(reads_taken);
        reveal(reads_held);
        reveal(held);
        assert forall|x: Addr| #[trigger]
            views_footprint(m, args, d.reads).contains(x) implies exists|i: int|
            0 <= i < p.takes.len() && port_bytes(#[trigger] p.takes[i], words).contains(x) by {
            assert(held(args, taken, x));
            let i = choose|i: int|
                0 <= i < taken.len() && #[trigger] bytes_at(args, taken[i]).contains(x);
            assert(port_bytes(p.takes[i], words).contains(x));
        }
    }
    assert(writes_given(p, d, args, m)) by {
        reveal(writes_given);
        reveal(writes_held);
        reveal(held);
        assert forall|x: Addr| #[trigger]
            views_write_bytes(m, args, d.writes).contains(x) implies exists|r: int|
            0 <= r < p.gives.len() && port_bytes(#[trigger] p.gives[r], words).contains(x) by {
            assert(held(args, given, x));
            let r = choose|r: int|
                0 <= r < given.len() && #[trigger] bytes_at(args, given[r]).contains(x);
            assert(port_bytes(p.gives[r], words).contains(x));
        }
    }
    assert(new_written(p, d, args, m)) by {
        reveal(new_written);
        reveal(bytes_named);
        assert forall|r: int, x: Addr|
            0 <= r < p.gives.len() && p.in_place[r] is None && #[trigger] port_bytes(
                p.gives[r],
                words,
            ).contains(x) implies views_write_bytes(m, args, d.writes).contains(x) by {
            assert(p.in_place[r] == argument_of(w, r));
            let at = given[r];
            assert(new_all_written(f, e, at));
            assert(bytes_at(args, at).contains(x));
            reveal(ready);
            assert(buf_ready(args, f, at.buffer as int));
            let base = args.base[BufferId(at.buffer as nat)];
            let y = x.offset - base.offset;
            assert(addr_plus(args.base[BufferId(BufferIx(at.buffer).0 as nat)], y) == x);
            assert(0 <= y < at.len);
            assert(d.writes == views_den(e.writes@));
            assert(views_write_bytes(m, args, views_den(e.writes@)).contains(x));
        }
    }
}

/// Every result is set apart from every other one, and from every argument but its own.
spec fn all_set_apart(
    f: FrameData,
    w: ProgramWire,
    taken: Seq<ArrayPlace>,
    given: Seq<ArrayPlace>,
) -> bool {
    &&& forall|r: int, i: int|
        #![trigger given[r], taken[i]]
        0 <= r < given.len() && 0 <= i < taken.len() && argument_of(w, r) != Some(i) ==> set_apart(
            f,
            given[r],
            taken[i],
        )
    &&& forall|r: int, s: int|
        #![trigger given[r], given[s]]
        0 <= s < r < given.len() ==> set_apart(f, given[r], given[s])
}

/// Whether a place is set apart from the first `many` of `others`, but for the one at `own`.
fn check_apart_from(
    f: &FrameData,
    p: &ArrayPlace,
    others: &[ArrayPlace],
    many: usize,
    own: Option<u32>,
) -> (ok: bool)
    requires
        inside(*f, *p),
        many <= others@.len(),
        forall|x: int| 0 <= x < others@.len() ==> inside(*f, #[trigger] others@[x]),
    ensures
        ok ==> forall|j: int|
            0 <= j < many && !(own matches Some(o) && o == j) ==> set_apart(
                *f,
                *p,
                #[trigger] others@[j],
            ),
{
    let mut i: usize = 0;
    while i < many
        invariant
            inside(*f, *p) && i <= many <= others@.len(),
            forall|x: int| 0 <= x < others@.len() ==> inside(*f, #[trigger] others@[x]),
            forall|j: int|
                0 <= j < i && !(own matches Some(o) && o == j) ==> set_apart(
                    *f,
                    *p,
                    #[trigger] others@[j],
                ),
        decreases many - i,
    {
        let is_own = match own {
            Some(o) => o as usize == i,
            None => false,
        };
        if !is_own && !check_apart(f, p, &others[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// `all_set_apart`, soundly.
fn check_results_apart(
    f: &FrameData,
    w: &ProgramWire,
    taken: &[ArrayPlace],
    given: &[ArrayPlace],
) -> (r: Result<(), ProgramMisfit>)
    requires
        given@.len() == w.gives@.len(),
        forall|x: int| 0 <= x < given@.len() ==> inside(*f, #[trigger] given@[x]),
        forall|x: int| 0 <= x < taken@.len() ==> inside(*f, #[trigger] taken@[x]),
    ensures
        r is Ok ==> all_set_apart(*f, *w, taken@, given@),
{
    let mut r: usize = 0;
    while r < given.len()
        invariant
            r <= given@.len() && given@.len() == w.gives@.len(),
            forall|x: int| 0 <= x < given@.len() ==> inside(*f, #[trigger] given@[x]),
            forall|x: int| 0 <= x < taken@.len() ==> inside(*f, #[trigger] taken@[x]),
            forall|x: int, i: int|
                #![trigger given@[x], taken@[i]]
                0 <= x < r && 0 <= i < taken@.len() && argument_of(*w, x) != Some(i) ==> set_apart(
                    *f,
                    given@[x],
                    taken@[i],
                ),
            forall|x: int, s: int|
                #![trigger given@[x], given@[s]]
                0 <= s < x < r ==> set_apart(*f, given@[x], given@[s]),
        decreases given@.len() - r,
    {
        let own = match w.gives[r].into {
            ProgramResultWire::InPlace(argument) => Some(argument),
            ProgramResultWire::Fresh(_) => None,
        };
        if !check_apart_from(f, &given[r], taken, taken.len(), own) {
            return Err(ProgramMisfit::OverArgument);
        }
        if !check_apart_from(f, &given[r], given, r, None) {
            return Err(ProgramMisfit::OverResult);
        }
        r += 1;
    }
    Ok(())
}

/// What the loops of `check_results_apart` have shown, in the words of the statement.
proof fn lemma_results_apart(
    at: (Deployment, nat, FrameData),
    e: EventData,
    w: ProgramWire,
    file: Seq<u8>,
    taken: Seq<ArrayPlace>,
    given: Seq<ArrayPlace>,
    on: (Args, Mem),
)
    requires
        e.launches@.len() == 1,
        args_ok(at.0, at.1, on.0) && at.0.plans[at.1 as int].frame == at.2.den(),
        ready(on.0, at.2),
        taken.len() == w.takes@.len() && given.len() == w.gives@.len(),
        forall|i: int|
            0 <= i < taken.len() ==> laid_at(
                at.2,
                e.launches@[0],
                w.takes@[i].slot as int,
                w.takes@[i].array,
                #[trigger] taken[i],
            ),
        forall|r: int|
            0 <= r < given.len() ==> laid_at(
                at.2,
                e.launches@[0],
                slot_of_result(w, r),
                w.gives@[r].array,
                #[trigger] given[r],
            ),
        all_set_apart(at.2, w, taken, given),
    ensures
        results_apart(data_of(w, file), e.den(), on.0, on.1),
{
    reveal(results_apart);
    reveal(EventData::den);
    let (p, c, l, f) = (data_of(w, file), e.den(), e.launches@[0], at.2);
    let words = received(l.den(), on.0, on.1);
    assert(c.launches[0] == l.den());
    assert forall|r: int, i: int|
        #![trigger p.gives[r], p.takes[i]]
        0 <= r < p.gives.len() && 0 <= i < p.takes.len() && p.in_place[r] != Some(
            i,
        ) implies port_bytes(p.gives[r], words).disjoint(port_bytes(p.takes[i], words)) by {
        assert(p.in_place[r] == argument_of(w, r));
        assert(set_apart(f, given[r], taken[i]));
        lemma_set_apart(at.0, at.1, f, on.0, given[r], taken[i]);
        lemma_port(f, l, slot_of_result(w, r), w.gives@[r].array, given[r], w.mesh as int, on);
        lemma_port(f, l, w.takes@[i].slot as int, w.takes@[i].array, taken[i], w.mesh as int, on);
    }
    assert forall|r: int, s: int|
        #![trigger p.gives[r], p.gives[s]]
        0 <= s < r < p.gives.len() implies port_bytes(p.gives[r], words).disjoint(
        port_bytes(p.gives[s], words),
    ) by {
        assert(set_apart(f, given[r], given[s]));
        lemma_set_apart(at.0, at.1, f, on.0, given[r], given[s]);
        lemma_port(f, l, slot_of_result(w, r), w.gives@[r].array, given[r], w.mesh as int, on);
        lemma_port(f, l, slot_of_result(w, s), w.gives@[s].array, given[s], w.mesh as int, on);
    }
}

/// **Whether `w` is of the form that the event `e` of plan `q` asks** (`fits`): `e` is one launch,
/// of the text that `w` names; the launch's pointers are what the program takes and gives; its
/// arrays have every byte that the event may read, and its results are just the bytes that the
/// event may write.
pub fn check_bytes(d: &DeploymentData, q: usize, e: &EventData, w: &ProgramWire) -> (r: Result<
    (),
    ProgramMisfit,
>)
    ensures
        r is Ok ==> forall|file: Seq<u8>| #[trigger]
            fits(d.den(), q as nat, data_of(*w, file), e.den()),
{
    if q >= d.plans.len() || e.launches.len() != 1 {
        return Err(ProgramMisfit::NotOneLaunch);
    }
    let f = &d.plans[q].frame;
    let l = &e.launches[0];
    if !same_bytes(l.digest.as_slice(), w.text_sha256.as_slice()) {
        return Err(ProgramMisfit::OtherText);
    }
    if !check_slots(w, l) {
        return Err(ProgramMisfit::Slots);
    }
    let mut steps: u64 = 0;
    let Some(taken) = find_taken(f, l, w, &mut steps) else { return Err(ProgramMisfit::NoPlace) };
    let Some(given) = find_given(f, l, w, &mut steps) else { return Err(ProgramMisfit::NoPlace) };
    if !check_reads_held(f, &taken, &e.reads, &e.int_pre, &mut steps) {
        return Err(ProgramMisfit::ReadNotTaken);
    }
    if !check_writes_held(f, &given, &e.writes, &e.int_pre, &mut steps) {
        return Err(ProgramMisfit::WriteNotGiven);
    }
    if !check_new_written(f, e, w, &given) {
        return Err(ProgramMisfit::NewNotWritten);
    }
    check_results_apart(f, w, &taken, &given)?;
    proof {
        assert forall|file: Seq<u8>| #[trigger]
            fits(d.den(), q as nat, data_of(*w, file), e.den()) by {
            reveal(fits);
            reveal(EventData::den);
            reveal(LaunchData::den);
            reveal(PlanData::den);
            let (p, c) = (data_of(*w, file), e.den());
            assert(c.launches[0] == l.den());
            assert(slots_named(p, l.den()));
            assert forall|args: Args, m: Mem| #[trigger]
                args_ok(d.den(), q as nat, args) && #[trigger] ints_hold(
                    c.int_pre,
                    m,
                    args,
                ) implies {
                &&& reads_taken(p, c, args, m)
                &&& writes_given(p, c, args, m)
                &&& new_written(p, c, args, m)
                &&& results_apart(p, c, args, m)
            } by {
                assert(d.den().plans[q as int].frame == f.den());
                lemma_frame_params(d.den(), q as nat, args, *f);
                assert(ready(args, *f)) by {
                    reveal(ready);
                }
                lemma_bytes(*f, *e, *w, file, taken@, given@, (args, m));
                lemma_results_apart(
                    (d.den(), q as nat, *f),
                    *e,
                    *w,
                    file,
                    taken@,
                    given@,
                    (args, m),
                );
            }
        }
    }
    Ok(())
}

} // verus!
