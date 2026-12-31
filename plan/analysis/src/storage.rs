//! Two different buffers of one unit occupy disjoint bytes when the unit writes either of them.
//!
//! A contract says what a kernel computes from the values its inputs hold at the start. A kernel
//! that reads an input again after it wrote an output meets that only if the two do not overlap. A
//! kernel that works in place names **one** buffer for both, so its contract says so. What the
//! contract cannot say is that the plan's frame puts two differently named buffers on the same
//! storage; this check refuses that.
//!
//! The rule is for the whole unit, not one event at a time: a contract's values are those its
//! inputs hold when the unit starts, so an event that reads an input after an earlier event wrote
//! over it breaks the contract as well. A unit that uses one storage twice names one buffer for it.
//!
//! Every buffer an event names counts: the cells and write units of its views, and the tables its
//! guards, offsets and integer facts load. Two buffers the unit only reads may share storage.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_tiles_apart;
use coral_plan_ir::ids::*;
use coral_plan_ir::place::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What a unit names
/// The tables `a` loads.
#[verifier::opaque]
pub open spec fn affine_buffers(a: Affine) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|t: int| 0 <= t < a.words.len() && (#[trigger] a.words[t]).1.buffer == b,
    )
}

/// The tables a list of guards loads.
#[verifier::opaque]
pub open spec fn guard_buffers(gs: Seq<Affine>) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|g: int| 0 <= g < gs.len() && affine_buffers(#[trigger] gs[g]).contains(b),
    )
}

/// The buffers of a cell: its own and the tables its offset loads.
// verus-lint: allow(no-new-open-spec): one buffer added to an opaque set
pub open spec fn cell_buffers(c: Cell) -> ISet<BufferId> {
    affine_buffers(c.offset).insert(c.buffer)
}

/// The buffers of a list of cells.
#[verifier::opaque]
pub open spec fn cells_buffers(cs: Seq<Cell>) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|c: int| 0 <= c < cs.len() && cell_buffers(#[trigger] cs[c]).contains(b),
    )
}

/// Every buffer a view names.
// verus-lint: allow(no-new-open-spec): a union of opaque sets
pub open spec fn view_buffers(v: View) -> ISet<BufferId> {
    guard_buffers(v.guards).union(cells_buffers(v.cells)).union(cells_buffers(v.write_units))
}

/// Every buffer a list of views names.
#[verifier::opaque]
pub open spec fn views_buffers(vs: Seq<View>) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|v: int| 0 <= v < vs.len() && view_buffers(#[trigger] vs[v]).contains(b),
    )
}

/// The tables an integer fact loads (a `Stores` fact is refused before this check).
// verus-lint: allow(no-new-open-spec): a union of opaque sets, by the kind of fact
pub open spec fn fact_buffers(a: MemAssert) -> ISet<BufferId> {
    match a {
        MemAssert::AllHold { rank: _, bounds: _, guards, conclusion } => guard_buffers(
            guards,
        ).union(affine_buffers(conclusion)),
        MemAssert::Distinct { rank: _, bounds: _, guards, value } => guard_buffers(guards).union(
            affine_buffers(value),
        ),
        MemAssert::Apart { left, right } => guard_buffers(left.guards).union(
            affine_buffers(left.value),
        ).union(guard_buffers(right.guards)).union(affine_buffers(right.value)),
        MemAssert::Stores { .. } => ISet::empty(),
    }
}

/// The tables a list of integer facts loads.
#[verifier::opaque]
pub open spec fn facts_buffers(s: Seq<MemAssert>) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId| exists|i: int| 0 <= i < s.len() && fact_buffers(#[trigger] s[i]).contains(b),
    )
}

/// Every buffer an event names.
// verus-lint: allow(no-new-open-spec): a union of opaque sets
pub open spec fn event_buffers(e: AtomicEvent) -> ISet<BufferId> {
    views_buffers(e.reads).union(views_buffers(e.writes)).union(facts_buffers(e.int_pre)).union(
        facts_buffers(e.int_post),
    )
}

/// Every buffer a unit's contract names.
#[verifier::opaque]
pub open spec fn unit_buffers(k: KernelContract) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|j: int|
                0 <= j < k.events.len() && event_buffers(#[trigger] k.events[j]).contains(b),
    )
}

/// The buffers the write units of a view name: what a write through it stores into.
// verus-lint: allow(no-new-open-spec): a short name for one opaque set
pub open spec fn unit_cells_buffers(v: View) -> ISet<BufferId> {
    cells_buffers(v.write_units)
}

/// The buffers an event stores into.
#[verifier::opaque]
pub open spec fn event_written(e: AtomicEvent) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|v: int|
                0 <= v < e.writes.len() && unit_cells_buffers(#[trigger] e.writes[v]).contains(b),
    )
}

/// The buffers a unit stores into (with the tables its write offsets load, which only makes the
/// rule stricter).
#[verifier::opaque]
pub open spec fn unit_written(k: KernelContract) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|j: int|
                0 <= j < k.events.len() && event_written(#[trigger] k.events[j]).contains(b),
    )
}

/// `b1` and `b2` are buffers of the frame on disjoint storage.
// verus-lint: allow(no-new-open-spec): three field tests; the disjointness lemma reads them
pub open spec fn pair_apart(f: ArgFrame, b1: BufferId, b2: BufferId) -> bool {
    f.buffers.contains_key(b1) && f.buffers.contains_key(b2) && tiles_apart(f, b1, b2)
}

/// **A written buffer shares no storage with another buffer of the unit.**
#[verifier::opaque]
pub open spec fn storage_apart(f: ArgFrame, k: KernelContract) -> bool {
    forall|b1: BufferId, b2: BufferId| #[trigger]
        unit_written(k).contains(b1) && #[trigger] unit_buffers(k).contains(b2) && b1 != b2
            ==> pair_apart(f, b1, b2)
}

/// The rule in bytes, for every argument the frame admits.
pub proof fn lemma_storage_apart(
    d: Deployment,
    q: nat,
    args: Args,
    k: KernelContract,
    b1: BufferId,
    b2: BufferId,
)
    requires
        args_ok(d, q, args),
        storage_apart(d.plans[q as int].frame, k),
        unit_written(k).contains(b1),
        unit_buffers(k).contains(b2),
        b1 != b2,
    ensures
        buffer_bytes(args, d.plans[q as int].frame, b1).disjoint(
            buffer_bytes(args, d.plans[q as int].frame, b2),
        ),
{
    reveal(storage_apart);
    reveal(unit_buffers);
    reveal(unit_written);
    assert(pair_apart(d.plans[q as int].frame, b1, b2));
    lemma_tiles_disjoint(d, q, args, b1, b2);
}

// ---------------------------------------------------------------- Lists of buffers
/// `out` lists buffer `b`.
spec fn listed(out: Seq<u64>, b: BufferId) -> bool {
    exists|x: u64| #[trigger] out.contains(x) && b == BufferId(x as nat)
}

/// `out` lists every buffer of `s`.
#[verifier::opaque]
spec fn covers(out: Seq<u64>, s: ISet<BufferId>) -> bool {
    forall|b: BufferId| #[trigger] s.contains(b) ==> listed(out, b)
}

/// Every entry of `a` is one of `b`.
#[verifier::opaque]
spec fn grows(a: Seq<u64>, b: Seq<u64>) -> bool {
    forall|x: u64| #[trigger] a.contains(x) ==> b.contains(x)
}

proof fn lemma_grows_refl(a: Seq<u64>)
    ensures
        grows(a, a),
{
    reveal(grows);
}

proof fn lemma_grows_trans(a: Seq<u64>, b: Seq<u64>, c: Seq<u64>)
    requires
        grows(a, b),
        grows(b, c),
    ensures
        grows(a, c),
{
    reveal(grows);
}

proof fn lemma_push(a: Seq<u64>, x: u64)
    ensures
        grows(a, a.push(x)),
        listed(a.push(x), BufferId(x as nat)),
{
    reveal(grows);
    assert forall|y: u64| #[trigger] a.contains(y) implies a.push(x).contains(y) by {
        let i = choose|i: int| 0 <= i < a.len() && a[i] == y;
        assert(a.push(x)[i] == y);
    }
    assert(a.push(x)[a.len() as int] == x);
    assert(a.push(x).contains(x));
}

proof fn lemma_listed_grows(a: Seq<u64>, b: Seq<u64>, x: BufferId)
    requires
        listed(a, x),
        grows(a, b),
    ensures
        listed(b, x),
{
    reveal(grows);
    let y = choose|y: u64| #[trigger] a.contains(y) && x == BufferId(y as nat);
    assert(b.contains(y));
}

proof fn lemma_covers_grows(a: Seq<u64>, b: Seq<u64>, s: ISet<BufferId>)
    requires
        covers(a, s),
        grows(a, b),
    ensures
        covers(b, s),
{
    reveal(covers);
    reveal(grows);
    assert forall|x: BufferId| #[trigger] s.contains(x) implies listed(b, x) by {
        assert(listed(a, x));
        let y = choose|y: u64| #[trigger] a.contains(y) && x == BufferId(y as nat);
        assert(b.contains(y));
    }
}

proof fn lemma_covers_union(a: Seq<u64>, s: ISet<BufferId>, t: ISet<BufferId>)
    requires
        covers(a, s),
        covers(a, t),
    ensures
        covers(a, s.union(t)),
{
    reveal(covers);
}

// ---------------------------------------------------------------- Listing them
/// Lists `x`, once.
fn list_one(x: u64, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        listed(final(out)@, BufferId(x as nat)),
{
    let ghost o0 = out@;
    let mut i: usize = 0;
    while i < out.len()
        invariant
            i <= out@.len(),
            out@ == o0,
        decreases out@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if out[i] == x {
            proof {
                lemma_grows_refl(o0);
                assert(out@.contains(x));
            }
            return;
        }
        i += 1;
    }
    out.push(x);
    proof {
        lemma_push(o0, x);
    }
}

/// The tables `a` loads.
fn list_affine(a: &AffineData, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, affine_buffers(a.den())),
{
    proof {
        reveal(affine_buffers);
    }
    let ghost (o0, d) = (out@, a.den().words);
    proof {
        lemma_grows_refl(o0);
    }
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            d == a.den().words,
            d.len() == a.words@.len(),
            grows(o0, out@),
            forall|t: int| 0 <= t < i ==> listed(out@, (#[trigger] d[t]).1.buffer),
        decreases a.words@.len() - i,
    {
        proof {
            reveal(affine_buffers);
        }
        *steps = steps.saturating_add(1);
        let ghost o1 = out@;
        let x = a.words[i].1.buffer.0;
        list_one(x, out, steps);
        proof {
            lemma_grows_trans(o0, o1, out@);
            assert(d[i as int].1 == a.words@[i as int].1.den());
            assert forall|t: int| 0 <= t < i + 1 implies listed(
                out@,
                (#[trigger] d[t]).1.buffer,
            ) by {
                if t < i {
                    lemma_listed_grows(o1, out@, d[t].1.buffer);
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(covers);
    }
}

/// The buffer of `c` and the tables its offset loads.
fn list_cell(c: &CellData, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, cell_buffers(c.den())),
{
    let ghost o0 = out@;
    list_affine(&c.offset, out, steps);
    let ghost o1 = out@;
    list_one(c.buffer.0, out, steps);
    proof {
        lemma_grows_trans(o0, o1, out@);
        lemma_covers_grows(o1, out@, affine_buffers(c.offset.den()));
        reveal(covers);
    }
}

/// The tables a list of guards loads.
fn list_guards(gs: &Vec<AffineData>, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, guard_buffers(affines_den(gs@))),
{
    proof {
        reveal(affine_buffers);
        reveal(guard_buffers);
    }
    let ghost (o0, d) = (out@, affines_den(gs@));
    proof {
        lemma_grows_refl(o0);
    }
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            d == affines_den(gs@),
            d.len() == gs@.len(),
            grows(o0, out@),
            forall|k: int| 0 <= k < i ==> covers(out@, affine_buffers(#[trigger] d[k])),
        decreases gs@.len() - i,
    {
        proof {
            reveal(affine_buffers);
            reveal(guard_buffers);
        }
        let ghost o1 = out@;
        list_affine(&gs[i], out, steps);
        proof {
            assert(d[i as int] == gs@[i as int].den());
            lemma_grows_trans(o0, o1, out@);
            assert forall|k: int| 0 <= k < i + 1 implies covers(
                out@,
                affine_buffers(#[trigger] d[k]),
            ) by {
                if k < i {
                    lemma_covers_grows(o1, out@, affine_buffers(d[k]));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(covers);
    }
}

/// The buffers of a list of cells.
fn list_cells(cs: &Vec<CellData>, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, cells_buffers(cells_den(cs@))),
{
    proof {
        reveal(cells_buffers);
    }
    let ghost (o0, d) = (out@, cells_den(cs@));
    proof {
        lemma_grows_refl(o0);
    }
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            d == cells_den(cs@),
            d.len() == cs@.len(),
            grows(o0, out@),
            forall|k: int| 0 <= k < i ==> covers(out@, cell_buffers(#[trigger] d[k])),
        decreases cs@.len() - i,
    {
        proof {
            reveal(cells_buffers);
        }
        let ghost o1 = out@;
        list_cell(&cs[i], out, steps);
        proof {
            assert(d[i as int] == cs@[i as int].den());
            lemma_grows_trans(o0, o1, out@);
            assert forall|k: int| 0 <= k < i + 1 implies covers(
                out@,
                cell_buffers(#[trigger] d[k]),
            ) by {
                if k < i {
                    lemma_covers_grows(o1, out@, cell_buffers(d[k]));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(covers);
    }
}

/// Every buffer a view names.
fn list_view(v: &ViewData, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, view_buffers(v.den())),
{
    let ghost o0 = out@;
    let ghost (s1, s2, s3) = (
        guard_buffers(affines_den(v.guards@)),
        cells_buffers(cells_den(v.cells@)),
        cells_buffers(cells_den(v.write_units@)),
    );
    list_guards(&v.guards, out, steps);
    let ghost o1 = out@;
    list_cells(&v.cells, out, steps);
    let ghost o2 = out@;
    list_cells(&v.write_units, out, steps);
    proof {
        lemma_grows_trans(o0, o1, o2);
        lemma_grows_trans(o0, o2, out@);
        lemma_covers_grows(o1, o2, s1);
        lemma_covers_grows(o2, out@, s1);
        lemma_covers_grows(o2, out@, s2);
        lemma_covers_union(out@, s1, s2);
        lemma_covers_union(out@, s1.union(s2), s3);
        assert(view_buffers(v.den()) == s1.union(s2).union(s3)) by {
            reveal(ViewData::den);
        }
    }
}

/// The buffers a write through `v` stores into.
fn list_stored(v: &ViewData, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, unit_cells_buffers(v.den())),
{
    list_cells(&v.write_units, out, steps);
    proof {
        reveal(ViewData::den);
    }
}

/// Every buffer a list of views names.
fn list_views(vs: &Vec<ViewData>, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, views_buffers(views_den(vs@))),
{
    proof {
        reveal(views_buffers);
    }
    let ghost (o0, d) = (out@, views_den(vs@));
    proof {
        lemma_grows_refl(o0);
    }
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            d == views_den(vs@),
            d.len() == vs@.len(),
            grows(o0, out@),
            forall|k: int| 0 <= k < i ==> covers(out@, view_buffers(#[trigger] d[k])),
        decreases vs@.len() - i,
    {
        proof {
            reveal(views_buffers);
        }
        let ghost o1 = out@;
        list_view(&vs[i], out, steps);
        proof {
            assert(d[i as int] == vs@[i as int].den());
            lemma_grows_trans(o0, o1, out@);
            assert forall|k: int| 0 <= k < i + 1 implies covers(
                out@,
                view_buffers(#[trigger] d[k]),
            ) by {
                if k < i {
                    lemma_covers_grows(o1, out@, view_buffers(d[k]));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(covers);
    }
}

/// The buffers writes through `vs` store into.
spec fn stored_buffers(vs: Seq<View>) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|v: int| 0 <= v < vs.len() && unit_cells_buffers(#[trigger] vs[v]).contains(b),
    )
}

/// Lists the buffers that writes through `vs` store into.
fn list_writes(vs: &Vec<ViewData>, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, stored_buffers(views_den(vs@))),
{
    let ghost (o0, d) = (out@, views_den(vs@));
    proof {
        lemma_grows_refl(o0);
    }
    let mut i: usize = 0;
    while i < vs.len()
        invariant
            i <= vs@.len(),
            d == views_den(vs@),
            d.len() == vs@.len(),
            grows(o0, out@),
            forall|k: int| 0 <= k < i ==> covers(out@, unit_cells_buffers(#[trigger] d[k])),
        decreases vs@.len() - i,
    {
        let ghost o1 = out@;
        list_stored(&vs[i], out, steps);
        proof {
            assert(d[i as int] == vs@[i as int].den());
            lemma_grows_trans(o0, o1, out@);
            assert forall|k: int| 0 <= k < i + 1 implies covers(
                out@,
                unit_cells_buffers(#[trigger] d[k]),
            ) by {
                if k < i {
                    lemma_covers_grows(o1, out@, unit_cells_buffers(d[k]));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(covers);
    }
}

/// The tables an integer fact loads.
fn list_fact(a: &AssertData, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, fact_buffers(a.den())),
{
    let ghost o0 = out@;
    match a {
        AssertData::AllHold { rank: _, bounds: _, guards, conclusion } => {
            list_guards(guards, out, steps);
            let ghost o1 = out@;
            list_affine(conclusion, out, steps);
            proof {
                reveal(AssertData::den);
                lemma_grows_trans(o0, o1, out@);
                lemma_covers_grows(o1, out@, guard_buffers(affines_den(guards@)));
                lemma_covers_union(
                    out@,
                    guard_buffers(affines_den(guards@)),
                    affine_buffers(conclusion.den()),
                );
            }
        },
        AssertData::Distinct { rank: _, bounds: _, guards, value } => {
            list_guards(guards, out, steps);
            let ghost o1 = out@;
            list_affine(value, out, steps);
            proof {
                reveal(AssertData::den);
                lemma_grows_trans(o0, o1, out@);
                lemma_covers_grows(o1, out@, guard_buffers(affines_den(guards@)));
                lemma_covers_union(
                    out@,
                    guard_buffers(affines_den(guards@)),
                    affine_buffers(value.den()),
                );
            }
        },
        AssertData::Apart { left, right } => {
            list_guards(&left.guards, out, steps);
            let ghost o1 = out@;
            list_affine(&left.value, out, steps);
            let ghost o2 = out@;
            list_guards(&right.guards, out, steps);
            let ghost o3 = out@;
            list_affine(&right.value, out, steps);
            proof {
                reveal(AssertData::den);
                let gl = guard_buffers(affines_den(left.guards@));
                let vl = affine_buffers(left.value.den());
                let gr = guard_buffers(affines_den(right.guards@));
                lemma_grows_trans(o2, o3, out@);
                lemma_grows_trans(o1, o2, out@);
                lemma_grows_trans(o0, o1, out@);
                lemma_covers_grows(o1, out@, gl);
                lemma_covers_grows(o2, out@, vl);
                lemma_covers_grows(o3, out@, gr);
                lemma_covers_union(out@, gl, vl);
                lemma_covers_union(out@, gl.union(vl), gr);
                lemma_covers_union(out@, gl.union(vl).union(gr), affine_buffers(right.value.den()));
            }
        },
        AssertData::Stores { .. } => {
            proof {
                reveal(AssertData::den);
                reveal(covers);
                lemma_grows_refl(o0);
            }
        },
    }
}

/// The tables a list of integer facts loads.
fn list_facts(s: &Vec<AssertData>, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, facts_buffers(asserts_den(s@))),
{
    proof {
        reveal(facts_buffers);
    }
    let ghost (o0, d) = (out@, asserts_den(s@));
    proof {
        lemma_grows_refl(o0);
    }
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            d == asserts_den(s@),
            d.len() == s@.len(),
            grows(o0, out@),
            forall|k: int| 0 <= k < i ==> covers(out@, fact_buffers(#[trigger] d[k])),
        decreases s@.len() - i,
    {
        proof {
            reveal(facts_buffers);
        }
        let ghost o1 = out@;
        list_fact(&s[i], out, steps);
        proof {
            assert(d[i as int] == s@[i as int].den());
            lemma_grows_trans(o0, o1, out@);
            assert forall|k: int| 0 <= k < i + 1 implies covers(
                out@,
                fact_buffers(#[trigger] d[k]),
            ) by {
                if k < i {
                    lemma_covers_grows(o1, out@, fact_buffers(d[k]));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(covers);
    }
}

/// Every buffer an event names.
fn list_event(e: &EventData, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, event_buffers(e.den())),
{
    let ghost o0 = out@;
    let ghost (s1, s2) = (views_buffers(views_den(e.reads@)), views_buffers(views_den(e.writes@)));
    let ghost (s3, s4) = (
        facts_buffers(asserts_den(e.int_pre@)),
        facts_buffers(asserts_den(e.int_post@)),
    );
    list_views(&e.reads, out, steps);
    let ghost o1 = out@;
    list_views(&e.writes, out, steps);
    let ghost o2 = out@;
    list_facts(&e.int_pre, out, steps);
    let ghost o3 = out@;
    list_facts(&e.int_post, out, steps);
    proof {
        lemma_grows_trans(o2, o3, out@);
        lemma_grows_trans(o1, o2, out@);
        lemma_grows_trans(o0, o1, out@);
        lemma_covers_grows(o1, out@, s1);
        lemma_covers_grows(o2, out@, s2);
        lemma_covers_grows(o3, out@, s3);
        lemma_covers_union(out@, s1, s2);
        lemma_covers_union(out@, s1.union(s2), s3);
        lemma_covers_union(out@, s1.union(s2).union(s3), s4);
        assert(event_buffers(e.den()) == s1.union(s2).union(s3).union(s4)) by {
            reveal(EventData::den);
        }
    }
}

/// The buffers an event stores into.
fn list_event_writes(e: &EventData, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, event_written(e.den())),
{
    proof {
        reveal(event_written);
    }
    list_writes(&e.writes, out, steps);
    proof {
        reveal(EventData::den);
        assert(event_written(e.den()) =~= stored_buffers(views_den(e.writes@)));
    }
}

/// The events of a contract, as the core reads them.
spec fn events_den(es: Seq<EventData>) -> Seq<AtomicEvent> {
    es.map_values(|e: EventData| e.den())
}

/// Every buffer a list of events names.
spec fn named_buffers(es: Seq<AtomicEvent>) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|j: int| 0 <= j < es.len() && event_buffers(#[trigger] es[j]).contains(b),
    )
}

/// The buffers a list of events stores into.
spec fn written_buffers(es: Seq<AtomicEvent>) -> ISet<BufferId> {
    ISet::new(
        |b: BufferId|
            exists|j: int| 0 <= j < es.len() && event_written(#[trigger] es[j]).contains(b),
    )
}

/// Every buffer a list of events names.
fn list_named(es: &Vec<EventData>, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, named_buffers(events_den(es@))),
{
    let ghost (o0, d) = (out@, events_den(es@));
    proof {
        lemma_grows_refl(o0);
    }
    let mut i: usize = 0;
    while i < es.len()
        invariant
            i <= es@.len(),
            d == events_den(es@),
            d.len() == es@.len(),
            grows(o0, out@),
            forall|k: int| 0 <= k < i ==> covers(out@, event_buffers(#[trigger] d[k])),
        decreases es@.len() - i,
    {
        let ghost o1 = out@;
        list_event(&es[i], out, steps);
        proof {
            assert(d[i as int] == es@[i as int].den());
            lemma_grows_trans(o0, o1, out@);
            assert forall|k: int| 0 <= k < i + 1 implies covers(
                out@,
                event_buffers(#[trigger] d[k]),
            ) by {
                if k < i {
                    lemma_covers_grows(o1, out@, event_buffers(d[k]));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(covers);
    }
}

/// The buffers a list of events stores into.
fn list_written(es: &Vec<EventData>, out: &mut Vec<u64>, steps: &mut u64)
    ensures
        grows(old(out)@, final(out)@),
        covers(final(out)@, written_buffers(events_den(es@))),
{
    let ghost (o0, d) = (out@, events_den(es@));
    proof {
        lemma_grows_refl(o0);
    }
    let mut i: usize = 0;
    while i < es.len()
        invariant
            i <= es@.len(),
            d == events_den(es@),
            d.len() == es@.len(),
            grows(o0, out@),
            forall|k: int| 0 <= k < i ==> covers(out@, event_written(#[trigger] d[k])),
        decreases es@.len() - i,
    {
        let ghost o1 = out@;
        list_event_writes(&es[i], out, steps);
        proof {
            assert(d[i as int] == es@[i as int].den());
            lemma_grows_trans(o0, o1, out@);
            assert forall|k: int| 0 <= k < i + 1 implies covers(
                out@,
                event_written(#[trigger] d[k]),
            ) by {
                if k < i {
                    lemma_covers_grows(o1, out@, event_written(d[k]));
                }
            }
        }
        i += 1;
    }
    proof {
        reveal(covers);
    }
}

// ---------------------------------------------------------------- The check
/// Entry `i` of `ws` shares no storage with a different entry of `ns` before `n`.
spec fn listed_apart(f: FrameData, ws: Seq<u64>, ns: Seq<u64>, i: int, n: int) -> bool {
    forall|k: int|
        0 <= k < n && ws[i] != #[trigger] ns[k] ==> pair_apart(
            f.den(),
            BufferId(ws[i] as nat),
            BufferId(ns[k] as nat),
        )
}

/// **`storage_apart`**, soundly; else a written buffer and the other buffer it shares storage with.
pub fn check_storage(f: &FrameData, k: &ContractData, steps: &mut u64) -> (r: Result<
    (),
    (u64, u64),
>)
    ensures
        r is Ok ==> storage_apart(f.den(), k.den()),
{
    let (mut ns, mut ws): (Vec<u64>, Vec<u64>) = (Vec::new(), Vec::new());
    list_named(&k.events, &mut ns, steps);
    list_written(&k.events, &mut ws, steps);
    let mut i: usize = 0;
    while i < ws.len()
        invariant
            i <= ws@.len(),
            forall|x: int|
                0 <= x < i ==> #[trigger] listed_apart(*f, ws@, ns@, x, ns@.len() as int),
        decreases ws@.len() - i,
    {
        let mut j: usize = 0;
        while j < ns.len()
            invariant
                i < ws@.len(),
                j <= ns@.len(),
                listed_apart(*f, ws@, ns@, i as int, j as int),
            decreases ns@.len() - j,
        {
            *steps = steps.saturating_add(1);
            let (x, y) = (ws[i], ns[j]);
            if x != y {
                let nb = f.buffers.len() as u64;
                let apart = x < nb && y < nb && check_tiles_apart(f, x, y);
                if !apart {
                    return Err((x, y));
                }
                proof {
                    assert(f.den().buffers.contains_key(BufferId(x as nat))
                        && f.den().buffers.contains_key(BufferId(y as nat))) by {
                        reveal(FrameData::den);
                    }
                }
            }
            j += 1;
        }
        i += 1;
    }
    proof {
        lemma_storage_checked(*f, *k, ws@, ns@);
    }
    Ok(())
}

/// The lists cover the unit, so comparing them decides the rule.
proof fn lemma_storage_checked(f: FrameData, k: ContractData, ws: Seq<u64>, ns: Seq<u64>)
    requires
        covers(ns, named_buffers(events_den(k.events@))),
        covers(ws, written_buffers(events_den(k.events@))),
        forall|x: int| 0 <= x < ws.len() ==> #[trigger] listed_apart(f, ws, ns, x, ns.len() as int),
    ensures
        storage_apart(f.den(), k.den()),
{
    reveal(storage_apart);
    reveal(unit_buffers);
    reveal(unit_written);
    let kd = k.den();
    assert(kd.events =~= events_den(k.events@)) by {
        reveal(ContractData::den);
    }
    assert forall|b1: BufferId, b2: BufferId| #[trigger]
        unit_written(kd).contains(b1) && #[trigger] unit_buffers(kd).contains(b2) && b1
            != b2 implies pair_apart(f.den(), b1, b2) by {
        reveal(covers);
        assert(written_buffers(events_den(k.events@)).contains(b1) && named_buffers(
            events_den(k.events@),
        ).contains(b2));
        assert(listed(ws, b1) && listed(ns, b2));
        let x = choose|x: u64| #[trigger] ws.contains(x) && b1 == BufferId(x as nat);
        let y = choose|y: u64| #[trigger] ns.contains(y) && b2 == BufferId(y as nat);
        let i = choose|i: int| 0 <= i < ws.len() && ws[i] == x;
        let j = choose|j: int| 0 <= j < ns.len() && ns[j] == y;
        assert(listed_apart(f, ws, ns, i, ns.len() as int));
        assert(ws[i] != ns[j]);
    }
}

} // verus!
