//! **The frame of one record is reused for the next record of the plan.** A frame has a base for
//! each buffer of the plan, about a thousand, and only a few change from record to record: the
//! buffers in an inbox or a weight, whose homes get names. The next record writes these few again
//! ([`frame_again`]), whatever the record before left there, and the others keep their bases from
//! verified startup (`spare_right`). A record also points some buffers at its slots; after the
//! record each of them gets its base back (`SessionAllocations::base_back`).
use super::fixed::{base_now, StartupBases};
use super::{FrameFault, AllocationRange};
use coral_plan_ir::data::FrameData;
use coral_runtime_plugin::plugin::backend::InvocationFrame;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
#[cfg(verus_keep_ghost)]
use {
    super::fixed::{
        base_at, bases_in_order, bases_kept, allocation_ranges_unchanged, lemma_frame_at, may_move,
        offset_fixed, offsets_fixed,
    },
    super::{allocation_fits_range, allocation_ranges_ok, params_fit, placed},
    coral_plan_analysis::args::ints_den,
    coral_runtime_plugin::plugin::backend::frame_args,
    coral_spec::execution::memory::Args,
};

verus! {

// ---------------------------------------------------------------- What stays
/// What verified startup fixed for a plan: the homes, the home of each allocation, the offset of
/// each buffer in its home, and the bases that follow from these.
pub ghost struct StartupLayout {
    /// The homes as they were made at startup.
    pub made: Seq<AllocationRange>,
    /// For each allocation, its home.
    pub allocation_homes: Seq<usize>,
    /// For each buffer, its offset in its home.
    pub buffer_offsets: Seq<u64>,
    /// The bases over these homes, and which buffers may move.
    pub startup_bases: StartupBases,
}

/// Each record writes the base of buffer `c`, since its home may get a name.
// verus-lint: allow(no-new-open-spec): one look into a list
pub open spec fn written(x: StartupLayout, c: int) -> bool {
    x.startup_bases.moved@.contains(c as usize)
}

/// **A frame that the next record may use, except for the buffers `out`**: every other base that no
/// record writes is the one from verified startup, over the homes `made`. It says nothing about the
/// bases that each record writes, since a record that was refused halfway may have left anything
/// there.
#[verifier::opaque]
pub open spec fn spare_right(
    f: FrameData,
    x: StartupLayout,
    s: InvocationFrame,
    out: ISet<int>,
) -> bool {
    s.bases@.len() == x.buffer_offsets.len() && forall|c: int|
        0 <= c < x.buffer_offsets.len() && !written(x, c) && !out.contains(c) ==> base_at(
            f,
            x.made,
            x.allocation_homes,
            x.buffer_offsets,
            c,
            #[trigger] s.bases@[c],
        )
}

/// The first frame of a plan, with room for `params` parameters.
pub fn spare_of(
    Ghost(f): Ghost<FrameData>,
    Ghost(x): Ghost<StartupLayout>,
    k: &StartupBases,
    params: usize,
) -> (s: InvocationFrame)
    requires
        bases_kept(f, x.made, x.allocation_homes, x.buffer_offsets, x.startup_bases)
            && x.startup_bases == *k,
    ensures
        spare_right(f, x, s, ISet::empty()),
{
    proof {
        reveal(bases_kept);
        reveal(spare_right);
    }
    InvocationFrame { bases: slice_to_vec(k.bases.as_slice()), params: Vec::with_capacity(params) }
}

// ---------------------------------------------------------------- For each record
/// The bases that this record has written so far are right for the homes `hs`: those that no record
/// writes, and the first `m` of `k.moved`.
#[verifier::opaque]
spec fn bases_updated_below(
    f: FrameData,
    hs: Seq<AllocationRange>,
    x: StartupLayout,
    b: Seq<(u64, u64, u64)>,
    m: int,
) -> bool {
    &&& b.len() == x.buffer_offsets.len()
    &&& forall|c: int|
        0 <= c < x.buffer_offsets.len() && !written(x, c) ==> base_at(
            f,
            hs,
            x.allocation_homes,
            x.buffer_offsets,
            c,
            #[trigger] b[c],
        )
    &&& forall|i: int|
        0 <= i < m ==> base_at(
            f,
            hs,
            x.allocation_homes,
            x.buffer_offsets,
            x.startup_bases.moved@[i] as int,
            b[(#[trigger] x.startup_bases.moved@[i]) as int],
        )
}

/// Writing the right base for the next buffer of `k.moved`.
proof fn lemma_upto_set(
    f: FrameData,
    hs: Seq<AllocationRange>,
    x: StartupLayout,
    b: Seq<(u64, u64, u64)>,
    m: int,
    e: (u64, u64, u64),
)
    requires
        bases_updated_below(f, hs, x, b, m) && 0 <= m < x.startup_bases.moved@.len()
            && x.startup_bases.moved@[m] < x.buffer_offsets.len(),
        base_at(f, hs, x.allocation_homes, x.buffer_offsets, x.startup_bases.moved@[m] as int, e),
    ensures
        bases_updated_below(f, hs, x, b.update(x.startup_bases.moved@[m] as int, e), m + 1),
{
    reveal(bases_updated_below);
}

/// After the whole list, all bases are right.
proof fn lemma_upto_all(
    f: FrameData,
    hs: Seq<AllocationRange>,
    x: StartupLayout,
    b: Seq<(u64, u64, u64)>,
)
    requires
        bases_updated_below(f, hs, x, b, x.startup_bases.moved@.len() as int),
        x.buffer_offsets.len() <= usize::MAX,
    ensures
        b.len() == x.buffer_offsets.len() && forall|c: int|
            0 <= c < x.buffer_offsets.len() ==> base_at(
                f,
                hs,
                x.allocation_homes,
                x.buffer_offsets,
                c,
                #[trigger] b[c],
            ),
{
    reveal(bases_updated_below);
    assert forall|c: int| 0 <= c < x.buffer_offsets.len() implies base_at(
        f,
        hs,
        x.allocation_homes,
        x.buffer_offsets,
        c,
        #[trigger] b[c],
    ) by {
        if x.startup_bases.moved@.contains(c as usize) {
            let i = x.startup_bases.moved@.index_of(c as usize);
            assert(x.startup_bases.moved@[i] == c as usize);
        }
    }
}

/// The bases that no record writes are right for the current homes too, since these homes did not
/// change.
proof fn lemma_upto_none(
    f: FrameData,
    hs: Seq<AllocationRange>,
    x: StartupLayout,
    s: InvocationFrame,
)
    requires
        allocation_ranges_ok(f, hs, x.allocation_homes) && offsets_fixed(
            f,
            hs,
            x.allocation_homes,
            x.buffer_offsets,
        ),
        bases_kept(f, x.made, x.allocation_homes, x.buffer_offsets, x.startup_bases)
            && allocation_ranges_unchanged(x.made, hs),
        spare_right(f, x, s, ISet::empty()),
        x.buffer_offsets.len() <= usize::MAX,
    ensures
        bases_updated_below(f, hs, x, s.bases@, 0),
{
    reveal(spare_right);
    reveal(bases_updated_below);
    reveal(bases_kept);
    reveal(allocation_ranges_unchanged);
    assert forall|c: int| 0 <= c < x.buffer_offsets.len() && !written(x, c) implies base_at(
        f,
        hs,
        x.allocation_homes,
        x.buffer_offsets,
        c,
        #[trigger] s.bases@[c],
    ) by {
        assert(base_at(f, x.made, x.allocation_homes, x.buffer_offsets, c, s.bases@[c]));
        let u = c as usize;
        assert(u as int == c && !may_move(f, x.made, x.allocation_homes, u as int));
        reveal(offsets_fixed);
        assert(offset_fixed(f, hs, x.allocation_homes, c, x.buffer_offsets[c]));
        reveal(offset_fixed);
        reveal(allocation_ranges_ok);
        assert(allocation_fits_range(f, hs, x.allocation_homes, f.buffers@[c].alloc as int));
        let i = x.allocation_homes[f.buffers@[c].alloc as int] as int;
        assert(hs[i] == x.made[i]);
    }
}

/// A frame that differs from a right one only in `out` and in what each record writes.
pub proof fn lemma_spare_on(
    f: FrameData,
    x: StartupLayout,
    s: InvocationFrame,
    t: InvocationFrame,
    out: ISet<int>,
)
    requires
        spare_right(f, x, s, ISet::empty()),
        t.bases@.len() == s.bases@.len(),
        forall|c: int|
            0 <= c < s.bases@.len() && !written(x, c) && !out.contains(c) ==> #[trigger] t.bases@[c]
                == s.bases@[c],
    ensures
        spare_right(f, x, t, out),
{
    reveal(spare_right);
}

/// Gives buffer `b` its base from verified startup back.
pub fn put_back(
    Ghost(f): Ghost<FrameData>,
    Ghost(x): Ghost<StartupLayout>,
    k: &StartupBases,
    s: &mut InvocationFrame,
    b: usize,
    Ghost(out): Ghost<ISet<int>>,
)
    requires
        bases_kept(f, x.made, x.allocation_homes, x.buffer_offsets, x.startup_bases)
            && x.startup_bases == *k && b < x.buffer_offsets.len(),
        spare_right(f, x, *old(s), out),
    ensures
        spare_right(f, x, *final(s), out.remove(b as int)),
{
    proof {
        reveal(bases_kept);
        reveal(spare_right);
    }
    s.bases.set(b, k.bases[b]);
}

/// Writes the record's parameters over those of the last record, without a new allocation if the
/// list has room. Refused by name: a parameter out of its range, or a wrong number of parameters.
fn write_params(f: &FrameData, ints: &[i64], to: &mut Vec<(u64, i64)>) -> (r: Result<
    (),
    FrameFault,
>)
    ensures
        r is Ok ==> {
            &&& final(to)@.len() == ints@.len() == f.params@.len()
            &&& forall|i: int|
                0 <= i < ints@.len() ==> #[trigger] final(to)@[i] == (i as u64, ints@[i])
            &&& forall|p: int|
                0 <= p < f.params@.len() ==> (#[trigger] f.params@[p]).0 <= ints@[p]
                    <= f.params@[p].1
        },
{
    if ints.len() != f.params.len() {
        return Err(
            FrameFault::Param(
                if ints.len() < f.params.len() {
                    ints.len()
                } else {
                    f.params.len()
                },
            ),
        );
    }
    to.clear();
    let mut i: usize = 0;
    while i < ints.len()
        invariant
            i <= ints@.len() == f.params@.len() && to@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] to@[j] == (j as u64, ints@[j]),
            forall|p: int| 0 <= p < i ==> (#[trigger] f.params@[p]).0 <= ints@[p] <= f.params@[p].1,
        decreases ints@.len() - i,
    {
        if ints[i] < f.params[i].0 || ints[i] > f.params[i].1 {
            return Err(FrameFault::Param(i));
        }
        to.push((i as u64, ints[i]));
        i += 1;
    }
    Ok(())
}

/// **The arguments of a record, written into the frame of an earlier one.** They meet the contract
/// of `frame_at`, and no list is copied: the bases of `k.moved` are written again, and the others
/// are those of verified startup. A refused record gives the frame back.
pub fn frame_again(
    f: &FrameData,
    hs: &[AllocationRange],
    w: (&[usize], &[u64]),
    k: &StartupBases,
    ints: &[i64],
    spare: InvocationFrame,
    Ghost(x): Ghost<StartupLayout>,
) -> (r: Result<InvocationFrame, (FrameFault, InvocationFrame)>)
    requires
        allocation_ranges_ok(*f, hs@, x.allocation_homes) && offsets_fixed(
            *f,
            hs@,
            x.allocation_homes,
            x.buffer_offsets,
        ),
        x.allocation_homes == w.0@ && x.buffer_offsets == w.1@ && x.startup_bases == *k,
        bases_kept(*f, x.made, x.allocation_homes, x.buffer_offsets, x.startup_bases)
            && allocation_ranges_unchanged(x.made, hs@),
        spare_right(*f, x, spare, ISet::empty()),
    ensures
        r matches Ok(y) ==> placed(*f, hs@, x.allocation_homes, frame_args(y)) && frame_args(y).ints
            == ints_den(ints@) && bases_in_order(*f, y) && spare_right(*f, x, y, ISet::empty()),
        r matches Err(e) ==> spare_right(*f, x, e.1, ISet::empty()),
{
    let (at, os) = w;
    let ghost s = spare;
    let (mut bases, mut params) = (spare.bases, spare.params);
    if let Err(why) = write_params(f, ints, &mut params) {
        let back = InvocationFrame { bases, params };
        proof {
            lemma_spare_on(*f, x, s, back, ISet::empty());
        }
        return Err((why, back));
    }
    let ghost e = Args { ints: ints_den(ints@), base: IMap::empty() };
    proof {
        assert(params_fit(*f, e)) by {
            reveal(params_fit);
        }
        assert(os.len() == os@.len());
        lemma_upto_none(*f, hs@, x, s);
        reveal(spare_right);
        reveal(bases_kept);
    }
    let mut n: usize = 0;
    while n < k.moved.len()
        invariant
            n <= k.moved@.len() && x.startup_bases == *k && x.allocation_homes == at@
                && x.buffer_offsets == os@,
            allocation_ranges_ok(*f, hs@, at@) && offsets_fixed(*f, hs@, at@, os@) && params_fit(
                *f,
                e,
            ),
            forall|i: int| 0 <= i < k.moved@.len() ==> (#[trigger] k.moved@[i]) < os@.len(),
            bases@.len() == os@.len() == s.bases@.len(),
            bases_updated_below(*f, hs@, x, bases@, n as int),
            forall|c: int|
                0 <= c < os@.len() && !written(x, c) ==> #[trigger] bases@[c] == s.bases@[c],
        decreases k.moved@.len() - n,
    {
        let b = k.moved[n];
        let y = base_now(f, hs, at, os, b, Ghost(e));
        proof {
            lemma_upto_set(*f, hs@, x, bases@, n as int, y);
            assert(x.startup_bases.moved@[n as int] == b && written(x, b as int));
        }
        bases.set(b, y);
        n += 1;
    }
    let y = InvocationFrame { bases, params };
    proof {
        lemma_upto_all(*f, hs@, x, y.bases@);
        assert(os@.len() == f.buffers@.len()) by {
            reveal(offsets_fixed);
        }
        assert(y.params.len() <= u64::MAX && y.bases.len() <= u64::MAX);
        lemma_frame_at(*f, hs@, at@, os@, y, ints@);
        assert(bases_in_order(*f, y)) by {
            reveal(bases_in_order);
            assert forall|b: int| 0 <= b < y.bases@.len() implies (#[trigger] y.bases@[b]).0
                == b by {
                assert(base_at(*f, hs@, at@, os@, b, y.bases@[b]));
            }
        }
        lemma_spare_on(*f, x, s, y, ISet::empty());
    }
    Ok(y)
}

} // verus!
