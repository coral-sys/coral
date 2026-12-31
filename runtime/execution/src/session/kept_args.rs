//! **Neighboring records agree on what an integer entry fact mentions, by the session's homes**
//! (`lemma_session_neighbour_args`, which proves `neighbour_args_agree`).
//!
//! A word that an integer entry fact reads (a page table, an index word) is carried from one record
//! to the next, so its buffer must have the same address in all of them. Four facts give that:
//! - every plan has the buffer, alike (`kept_stated`), and it lies on a device
//!   (`entry_words_off_host`): the plan verifier's;
//! - every plan puts it in one home, at one place there (`kept_allocation_ranges_ok`): checked when
//!   the session opens;
//! - each record's arguments are placed over that record's homes (`records_placed`);
//! - a home on a device is the one made at open (`ranges_from_open`): only host homes get other
//!   names or slots.
//!
//! They use only the plan and the arguments of each plan invocation. So they also hold for a record
//! in flight and for one that failed halfway, since its arguments were fixed before its first
//! entry.
#[cfg(verus_keep_ghost)]
use super::args_given::{ranges_from_open, lemma_device_home_made};
#[cfg(verus_keep_ghost)]
use super::homes::kept::{
    entry_word_buffer, kept_allocation_range_ok, kept_allocation_ranges_ok, lemma_kept_bytes,
};
#[cfg(verus_keep_ghost)]
use super::homes::opened::SessionAllocations;
#[cfg(verus_keep_ghost)]
use super::homes::{
    buffer_placed, allocation_bytes, allocation_fits_range, allocation_ranges_ok, lemma_in_home,
    one_memory_apart, placed, AllocationRange,
};
#[cfg(verus_keep_ghost)]
use super::host_writes::{records_placed, SessionPlaces};
#[cfg(verus_keep_ghost)]
use super::neighbour_args::{lemma_neighbour_args_agree, persistent_kept, records_fit};
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{
    affines_den, AffineData, AssertData, DeploymentData, FamilyData, FrameData, PlanData,
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::entry_words_off_host;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::{
    affine_word_in, fact_word_in, guarded_word_in, kept_stated, same_buffer, stated_by, words_alike,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// **`p` is the memory of a session over `dd` whose plans have the homes `ats`**: its plan data are
/// the plans' own frames, and its allocation homes are the rows of `ats`. This follows from how the
/// session constructs `p`, and says nothing about a run.
#[verifier::opaque]
pub open spec fn memory_of(dd: DeploymentData, p: SessionPlaces, ats: Ragged<usize>) -> bool {
    &&& p.frames.len() == dd.plans@.len()
    &&& forall|q: int|
        0 <= q < dd.plans@.len() ==> #[trigger] p.frames[q] == dd.plans@[q].frame && (
        p.allocation_homes)(q) == ats@[q]
}

/// An integer entry fact of some plan reads a word of buffer `b`.
#[verifier::opaque]
pub open spec fn entry_reads_buffer(d: Deployment, b: BufferId) -> bool {
    exists|q: int, x: int|
        0 <= q < d.plans.len() && 0 <= x < d.plans[q].entry.len() && !(
        d.plans[q].entry[x] is Stores) && #[trigger] assert_uses_buffer(d.plans[q].entry[x], b)
}

/// The addresses that record 0's arguments give the buffers that integer entry facts read.
// verus-lint: allow(no-new-open-spec): one map, whose domain is a named predicate
pub open spec fn first_bases(d: Deployment, r: Run) -> IMap<BufferId, Addr> {
    IMap::new(|b: BufferId| entry_reads_buffer(d, b), |b: BufferId| r.invocations[0].args.base[b])
}

// ---------------------------------------------------------------- One fact
/// A guarded term that uses buffer `b` reads a word of it, by its index in the plan data.
proof fn lemma_guarded_word(gs: Seq<AffineData>, v: AffineData, b: BufferId) -> (w: u64)
    requires
        affine_uses_buffer(v.den(), b) || exists|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b),
    ensures
        b == BufferId(w as nat),
        guarded_word_in(gs, v, w),
{
    reveal(guarded_word_in);
    reveal(affine_word_in);
    if affine_uses_buffer(v.den(), b) {
        let i = choose|i: int|
            0 <= i < v.den().words.len() && (#[trigger] v.den().words[i]).1.buffer == b;
        assert(v.den().words[i].1 == v.words@[i].1.den());
        assert(affine_word_in(v, v.words@[i].1.buffer.0));
        v.words@[i].1.buffer.0
    } else {
        let k = choose|k: int|
            0 <= k < affines_den(gs).len() && affine_uses_buffer(#[trigger] affines_den(gs)[k], b);
        assert(affines_den(gs)[k] == gs[k].den());
        let i = choose|i: int|
            0 <= i < gs[k].den().words.len() && (#[trigger] gs[k].den().words[i]).1.buffer == b;
        assert(gs[k].den().words[i].1 == gs[k].words@[i].1.den());
        assert(affine_word_in(gs[k], gs[k].words@[i].1.buffer.0));
        gs[k].words@[i].1.buffer.0
    }
}

/// An integer fact that uses buffer `b` reads a word of it, by its index in the plan data.
proof fn lemma_fact_word(a: AssertData, b: BufferId) -> (w: u64)
    requires
        !(a.den() is Stores),
        assert_uses_buffer(a.den(), b),
    ensures
        b == BufferId(w as nat),
        fact_word_in(a, w),
        fact_loads(a.den(), b),
{
    reveal(AssertData::den);
    reveal(family_uses_buffer);
    match a {
        AssertData::Stores { .. } => 0,
        AssertData::AllHold { guards, conclusion, .. } => lemma_guarded_word(
            guards@,
            conclusion,
            b,
        ),
        AssertData::Distinct { guards, value, .. } => lemma_guarded_word(guards@, value, b),
        AssertData::Apart { left, right } => {
            if family_uses_buffer(left.den(), b) {
                lemma_guarded_word(left.guards@, left.value, b)
            } else {
                lemma_guarded_word(right.guards@, right.value, b)
            }
        },
    }
}

/// **A buffer that an integer entry fact reads has one home, every plan has it, and it is on a
/// device.** Returns the plan `q` of the fact and the buffer's index `w`.
pub proof fn lemma_read_buffer(dd: DeploymentData, ats: Ragged<usize>, b: BufferId) -> (qw: (
    int,
    u64,
))
    requires
        kept_stated(dd),
        entry_words_off_host(dd.den()),
        kept_allocation_ranges_ok(dd, ats),
        entry_reads_buffer(dd.den(), b),
    ensures
        0 <= qw.0 < dd.plans@.len(),
        b == BufferId(qw.1 as nat),
        kept_allocation_range_ok(dd, ats, qw.0, qw.1),
        forall|p: int| 0 <= p < dd.plans@.len() ==> #[trigger] same_buffer(dd, qw.0, p, qw.1),
        !is_host(dd.den().devices, buffer_device(dd.den().plans[qw.0].frame, b)),
{
    let d = dd.den();
    reveal(entry_reads_buffer);
    let (q, x) = choose|q: int, x: int|
        0 <= q < d.plans.len() && 0 <= x < d.plans[q].entry.len() && !(
        d.plans[q].entry[x] is Stores) && #[trigger] assert_uses_buffer(d.plans[q].entry[x], b);
    let a = dd.plans@[q].entry@[x];
    assert(d.plans[q].entry[x] == a.den() && x < dd.plans@[q].entry@.len()) by {
        reveal(PlanData::den);
    }
    let w = lemma_fact_word(a, b);
    assert(!is_host(d.devices, buffer_device(d.plans[q].frame, b))) by {
        reveal(entry_words_off_host);
        assert(fact_loads(d.plans[q].entry[x], b));
    }
    assert(entry_word_buffer(dd, q, x, w));
    assert(kept_allocation_range_ok(dd, ats, q, w)) by {
        reveal(kept_allocation_ranges_ok);
    }
    assert forall|p: int| 0 <= p < dd.plans@.len() implies #[trigger] same_buffer(dd, q, p, w) by {
        reveal(kept_stated);
        assert(stated_by(dd, q, x, p));
        reveal(words_alike);
    }
    (q, w)
}

/// A guarded term that has a word in buffer `w` uses that buffer in the core's terms: in its value,
/// or in guard `k`.
proof fn lemma_guarded_used(gs: Seq<AffineData>, v: AffineData, w: u64) -> (k: int)
    requires
        guarded_word_in(gs, v, w),
    ensures
        affines_den(gs).len() == gs.len(),
        affine_uses_buffer(v.den(), BufferId(w as nat)) || 0 <= k < gs.len() && affine_uses_buffer(
            affines_den(gs)[k],
            BufferId(w as nat),
        ),
{
    reveal(guarded_word_in);
    reveal(affine_word_in);
    if affine_word_in(v, w) {
        let i = choose|i: int| 0 <= i < v.words@.len() && (#[trigger] v.words@[i]).1.buffer.0 == w;
        assert(v.den().words[i].1 == v.words@[i].1.den());
        0
    } else {
        let k = choose|k: int| 0 <= k < gs.len() && affine_word_in(#[trigger] gs[k], w);
        let i = choose|i: int|
            0 <= i < gs[k].words@.len() && (#[trigger] gs[k].words@[i]).1.buffer.0 == w;
        assert(affines_den(gs)[k] == gs[k].den());
        assert(gs[k].den().words[i].1 == gs[k].words@[i].1.den());
        k
    }
}

/// The same for a family of an `Apart` fact.
proof fn lemma_family_used(f: FamilyData, w: u64)
    requires
        guarded_word_in(f.guards@, f.value, w),
    ensures
        family_uses_buffer(f.den(), BufferId(w as nat)),
{
    let k = lemma_guarded_used(f.guards@, f.value, w);
    let g = f.den();
    assert(g.guards == affines_den(f.guards@) && g.value == f.value.den());
    reveal(family_uses_buffer);
    if !affine_uses_buffer(g.value, BufferId(w as nat)) {
        assert(affine_uses_buffer(g.guards[k], BufferId(w as nat)));
    }
}

/// **A buffer that an integer entry fact reads in the plan data, it also reads in the core's
/// terms.** `lemma_fact_word` is the converse.
pub proof fn lemma_entry_word_read(dd: DeploymentData, q: int, x: int, w: u64)
    requires
        0 <= q < dd.plans@.len(),
        entry_word_buffer(dd, q, x, w),
    ensures
        entry_reads_buffer(dd.den(), BufferId(w as nat)),
{
    let a = dd.plans@[q].entry@[x];
    let (b, m) = (BufferId(w as nat), a.den());
    assert(dd.den().plans[q].entry[x] == m && x < dd.den().plans[q].entry.len()) by {
        reveal(PlanData::den);
    }
    reveal(AssertData::den);
    match a {
        AssertData::Stores { .. } => {},
        AssertData::AllHold { guards, conclusion, .. } => {
            let k = lemma_guarded_used(guards@, conclusion, w);
            assert(m->AllHold_guards == affines_den(guards@) && m->AllHold_conclusion
                == conclusion.den());
            assert(affine_uses_buffer(m->AllHold_conclusion, b) || affine_uses_buffer(
                m->AllHold_guards[k],
                b,
            ));
        },
        AssertData::Distinct { guards, value, .. } => {
            let k = lemma_guarded_used(guards@, value, w);
            assert(m->Distinct_guards == affines_den(guards@) && m->Distinct_value == value.den());
            assert(affine_uses_buffer(m->Distinct_value, b) || affine_uses_buffer(
                m->Distinct_guards[k],
                b,
            ));
        },
        AssertData::Apart { left, right } => {
            assert(m == (MemAssert::Apart { left: left.den(), right: right.den() }));
            if guarded_word_in(left.guards@, left.value, w) {
                lemma_family_used(left, w);
            } else {
                lemma_family_used(right, w);
            }
        },
    }
    assert(!(m is Stores) && assert_uses_buffer(m, b));
    reveal(entry_reads_buffer);
}

// ---------------------------------------------------------------- One record
/// The home of a buffer with one home on a device, in record `k`: it is the one made at open, and
/// the record's arguments give the buffer an address there.
proof fn lemma_home_in_record(
    dd: DeploymentData,
    r: Run,
    p: SessionPlaces,
    ats: Ragged<usize>,
    made: Seq<AllocationRange>,
    qw: (int, u64),
    k: int,
)
    requires
        memory_of(dd, p, ats),
        records_placed(dd.den(), r, p),
        ranges_from_open(dd, r, p, made),
        0 <= k < r.invocations.len(),
        0 <= qw.0 < dd.plans@.len(),
        kept_allocation_range_ok(dd, ats, qw.0, qw.1),
        forall|p2: int| 0 <= p2 < dd.plans@.len() ==> #[trigger] same_buffer(dd, qw.0, p2, qw.1),
        !is_host(
            dd.den().devices,
            buffer_device(dd.den().plans[qw.0].frame, BufferId(qw.1 as nat)),
        ),
    ensures
        ({
            let pk = r.invocations[k].plan as int;
            let h = ats@[qw.0][dd.plans@[qw.0].frame.buffers@[qw.1 as int].alloc as int] as int;
            &&& pk < dd.plans@.len() && same_buffer(dd, qw.0, pk, qw.1)
            &&& placed(
                dd.plans@[pk].frame,
                (p.invocation_homes)(k),
                ats@[pk],
                r.invocations[k].args,
            )
            &&& (p.invocation_homes)(k)[h] == made[h]
            &&& r.invocations[k].args.base.contains_key(BufferId(qw.1 as nat))
        }),
{
    let (q, w) = (qw.0, qw.1);
    let pk = r.invocations[k].plan as int;
    reveal(records_placed);
    reveal(memory_of);
    assert(p.frames[pk] == dd.plans@[pk].frame);
    let (f, g) = (dd.plans@[q].frame, dd.plans@[pk].frame);
    let hs = (p.invocation_homes)(k);
    assert(same_buffer(dd, q, pk, w));
    let a = f.buffers@[w as int].alloc as int;
    let h = ats@[q][a] as int;
    assert(ats@[pk][a] == h) by {
        reveal(kept_allocation_range_ok);
    }
    assert(allocation_fits_range(g, hs, ats@[pk], a)) by {
        reveal(allocation_ranges_ok);
    }
    assert(f.allocs@[a].den() == g.allocs@[a].den());
    assert(buffer_device(dd.den().plans[q].frame, BufferId(w as nat)) == DeviceId(
        f.allocs@[a].device as nat,
    )) by {
        reveal(PlanData::den);
        reveal(FrameData::den);
    }
    lemma_device_home_made(dd, r, p, made, k, h);
    assert(buffer_placed(g, hs, ats@[pk], r.invocations[k].args, w as int)) by {
        reveal(placed);
    }
    reveal(buffer_placed);
}

// ---------------------------------------------------------------- Every record
/// **Every buffer an integer entry fact reads has record 0's address in every record**
/// (`persistent_kept`).
pub proof fn lemma_persistent_kept(
    dd: DeploymentData,
    r: Run,
    p: SessionPlaces,
    ats: Ragged<usize>,
    made: Seq<AllocationRange>,
)
    requires
        kept_stated(dd),
        entry_words_off_host(dd.den()),
        kept_allocation_ranges_ok(dd, ats),
        memory_of(dd, p, ats),
        records_placed(dd.den(), r, p),
        ranges_from_open(dd, r, p, made),
    ensures
        persistent_kept(dd.den(), r, first_bases(dd.den(), r)),
{
    let d = dd.den();
    let base = first_bases(d, r);
    reveal(persistent_kept);
    assert forall|q: int, x: int, b: BufferId|
        0 <= q < d.plans.len() && 0 <= x < d.plans[q].entry.len() && !(
        d.plans[q].entry[x] is Stores) && #[trigger] assert_uses_buffer(
            d.plans[q].entry[x],
            b,
        ) implies base.contains_key(b) by {
        reveal(entry_reads_buffer);
    }
    assert forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] base.contains_key(b) implies (
    #[trigger] r.invocations[k]).args.base.contains_key(b) && r.invocations[k].args.base[b]
        == base[b] by {
        let qw = lemma_read_buffer(dd, ats, b);
        lemma_home_in_record(dd, r, p, ats, made, qw, k);
        lemma_home_in_record(dd, r, p, ats, made, qw, 0);
        lemma_kept_bytes(
            dd,
            ats,
            qw.0,
            qw.1,
            (r.invocations[k].plan as int, r.invocations[k].args, (p.invocation_homes)(k)),
            (r.invocations[0].plan as int, r.invocations[0].args, (p.invocation_homes)(0)),
        );
    }
}

/// **A buffer that an integer entry fact reads is the same bytes in any two records**: at the same
/// address (`persistent_kept` says only that), and of the same length.
pub proof fn lemma_entry_word_kept(
    dd: DeploymentData,
    r: Run,
    p: SessionPlaces,
    ats: Ragged<usize>,
    made: Seq<AllocationRange>,
    of: (int, int, u64),
    ks: (int, int),
)
    requires
        kept_stated(dd),
        entry_words_off_host(dd.den()),
        kept_allocation_ranges_ok(dd, ats),
        memory_of(dd, p, ats),
        records_placed(dd.den(), r, p),
        ranges_from_open(dd, r, p, made),
        0 <= of.0 < dd.plans@.len() && entry_word_buffer(dd, of.0, of.1, of.2),
        0 <= ks.0 < r.invocations.len() && 0 <= ks.1 < r.invocations.len(),
    ensures
        ({
            let (s0, s1, b) = (r.invocations[ks.0], r.invocations[ks.1], BufferId(of.2 as nat));
            &&& s0.plan < dd.plans@.len() && s1.plan < dd.plans@.len()
            &&& s0.args.base.contains_key(b) && s1.args.base.contains_key(b) && s0.args.base[b]
                == s1.args.base[b]
            &&& buffer_bytes(s0.args, dd.den().plans[s0.plan as int].frame, b) == buffer_bytes(
                s1.args,
                dd.den().plans[s1.plan as int].frame,
                b,
            )
        }),
{
    let (k0, k1) = ks;
    lemma_entry_word_read(dd, of.0, of.1, of.2);
    let qw = lemma_read_buffer(dd, ats, BufferId(of.2 as nat));
    assert(qw.1 == of.2);
    lemma_home_in_record(dd, r, p, ats, made, qw, k0);
    lemma_home_in_record(dd, r, p, ats, made, qw, k1);
    lemma_kept_bytes(
        dd,
        ats,
        qw.0,
        qw.1,
        (r.invocations[k0].plan as int, r.invocations[k0].args, (p.invocation_homes)(k0)),
        (r.invocations[k1].plan as int, r.invocations[k1].args, (p.invocation_homes)(k1)),
    );
    reveal(PlanData::den);
}

/// **`neighbour_args_agree` of the session's run**, from its homes (`SessionAllocations::fits`,
/// `at_open`) and what the plan verifier proved of the accepted deployment.
pub proof fn lemma_session_neighbour_args(
    dd: DeploymentData,
    homes: &SessionAllocations,
    r: Run,
    p: SessionPlaces,
)
    requires
        kept_stated(dd),
        entry_words_off_host(dd.den()),
        entry_params_fixed(dd.den()),
        homes.fits(dd),
        memory_of(dd, p, homes.allocation_ranges_of_plans()),
        records_placed(dd.den(), r, p),
        ranges_from_open(dd, r, p, homes.at_open()),
        invocations_args_ok(dd.den(), r),
    ensures
        neighbour_args_agree(dd.den(), r),
{
    let d = dd.den();
    assert(records_fit(d, r)) by {
        reveal(records_fit);
        assert forall|k: int| 0 <= k < r.invocations.len() implies (
        #[trigger] r.invocations[k]).plan < d.plans.len() && args_ok(
            d,
            r.invocations[k].plan,
            r.invocations[k].args,
        ) by {
            assert(invocation_args_ok(d, r.invocations[k]));
        }
    }
    homes.lemma_kept(dd);
    lemma_persistent_kept(dd, r, p, homes.allocation_ranges_of_plans(), homes.at_open());
    lemma_neighbour_args_agree(d, r, first_bases(d, r));
}

/// **A buffer from which an entry word is read shares no byte with a buffer of another
/// allocation**, in one record: both homes are the ones made at open, where no two share an
/// address. `b2`: a buffer of the record's plan on a device that is not a host, such as another
/// block table.
pub proof fn lemma_entry_word_alone(
    dd: DeploymentData,
    r: Run,
    p: SessionPlaces,
    ats: Ragged<usize>,
    made: Seq<AllocationRange>,
    of: (int, int, u64),
    kb: (int, u64),
)
    requires
        kept_stated(dd),
        entry_words_off_host(dd.den()),
        kept_allocation_ranges_ok(dd, ats),
        memory_of(dd, p, ats),
        records_placed(dd.den(), r, p),
        ranges_from_open(dd, r, p, made) && one_memory_apart(made),
        0 <= of.0 < dd.plans@.len() && entry_word_buffer(dd, of.0, of.1, of.2),
        0 <= kb.0 < r.invocations.len(),
        ({
            let f = dd.plans@[r.invocations[kb.0].plan as int].frame;
            &&& of.2 < f.buffers@.len() && kb.1 < f.buffers@.len() && f.buffers@[kb.1 as int].alloc
                != f.buffers@[of.2 as int].alloc
        }),
        !is_host(
            dd.den().devices,
            buffer_device(
                dd.den().plans[r.invocations[kb.0].plan as int].frame,
                BufferId(kb.1 as nat),
            ),
        ),
    ensures
        ({
            let (st, f) = (
                r.invocations[kb.0],
                dd.den().plans[r.invocations[kb.0].plan as int].frame,
            );
            buffer_bytes(st.args, f, BufferId(of.2 as nat)).disjoint(
                buffer_bytes(st.args, f, BufferId(kb.1 as nat)),
            )
        }),
{
    let (k, b2) = kb;
    lemma_entry_word_read(dd, of.0, of.1, of.2);
    let qw = lemma_read_buffer(dd, ats, BufferId(of.2 as nat));
    assert(qw.1 == of.2);
    lemma_home_in_record(dd, r, p, ats, made, qw, k);
    let (st, v) = (r.invocations[k], r.invocations[k].plan as int);
    let (f, hs, at) = (dd.plans@[v].frame, (p.invocation_homes)(k), ats@[v]);
    assert(placed(f, hs, at, st.args) && allocation_ranges_ok(f, hs, at)) by {
        reveal(records_placed);
        reveal(memory_of);
        assert(p.frames[v] == f);
    }
    let (a, a2) = (f.buffers@[of.2 as int].alloc as int, f.buffers@[b2 as int].alloc as int);
    assert(a < at.len() && a2 < at.len() && at.len() == f.allocs@.len() && allocation_fits_range(
        f,
        hs,
        at,
        a,
    ) && allocation_fits_range(f, hs, at, a2)) by {
        reveal(allocation_ranges_ok);
        reveal(placed);
        assert(buffer_placed(f, hs, at, st.args, of.2 as int) && buffer_placed(
            f,
            hs,
            at,
            st.args,
            b2 as int,
        ));
        reveal(buffer_placed);
    }
    let (h, h2) = (at[a] as int, at[a2] as int);
    assert(h != h2) by {
        reveal(allocation_ranges_ok);
        assert(at[a] != at[a2]);
    }
    assert(hs[h] == made[h]) by {
        reveal(kept_allocation_range_ok);
        assert(same_buffer(dd, qw.0, v, qw.1));
    }
    assert(dd.den().plans[v].frame == f.den()) by {
        reveal(PlanData::den);
    }
    assert(buffer_device(dd.den().plans[v].frame, BufferId(b2 as nat)) == DeviceId(
        f.allocs@[a2].device as nat,
    )) by {
        reveal(FrameData::den);
        assert(f.den().buffers[BufferId(b2 as nat)] == f.buffers@[b2 as int].den());
    }
    lemma_device_home_made(dd, r, p, made, k, h2);
    assert(h < made.len()) by {
        reveal(ranges_from_open);
        assert((p.invocation_homes)(k).len() == made.len());
    }
    assert(allocation_bytes(made[h]).disjoint(allocation_bytes(made[h2]))) by {
        reveal(one_memory_apart);
    }
    lemma_in_home(f, hs, at, st.args, of.2 as int);
    lemma_in_home(f, hs, at, st.args, b2 as int);
}

} // verus!
