//! **Where a plan's buffers lie, computed once.** The size of a tile may depend on parameters. If
//! each of these has only one value in its range, like the number of pages of a pool, the size is
//! the same for every record that the plan admits, and so is the offset of every buffer in its
//! home. [`offsets_at_open`] computes the offsets at startup, and [`keep_bases`] the addresses.
//! [`frame_at`] then only copies these addresses, computes the few that a name may have changed,
//! and checks the parameters. It guarantees what `frame_of` guarantees.
//!
//! A home may get another address between two records: the home of an inbox or a weight gets a
//! name. The offsets stay the same, and only the addresses of its buffers are computed again.
use super::{all_offsets, offsets_of, params_of, kind_is_source, FrameFault, AllocationRange};
use coral_plan_ir::data::{FrameData, LinearData, VarData};
use coral_plan_ir::place::buffer_ok;
use coral_runtime_plugin::plugin::backend::InvocationFrame;
use coral_spec::execution::memory::Args;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
#[cfg(verus_keep_ghost)]
use {
    super::{
        buffer_placed, allocation_fits_range, allocation_ranges_ok, is_source, lemma_bases_listed,
        lemma_params_listed, offsets_ok, params_fit, placed,
    },
    coral_plan_analysis::args::ints_den,
    coral_plan_ir::data::linears_den,
    coral_plan_ir::place::buffer_wf,
    coral_runtime_plugin::plugin::backend::frame_args,
    coral_spec::execution::plan_verifier::{buffer_span, tile_offset, AllocId},
    coral_spec::execution::memory::{
        eval_linear, sum_strides, sum_terms, var_val, Addr, BufferId, DeviceId, Linear, ParamId,
        Var,
    },
};

verus! {

// ---------------------------------------------------------------- Statements
/// At all arguments that the plan admits, buffer `b` starts at byte `o` of its home and ends inside
/// the home.
#[verifier::opaque]
pub open spec fn offset_fixed(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    b: int,
    o: u64,
) -> bool {
    let x = f.buffers@[b];
    &&& buffer_wf(f, b)
    &&& forall|args: Args| #[trigger]
        params_fit(f, args) ==> (buffer_span(args, f.den(), x.den()) matches Some((lo, hi)) && lo
            == o && lo <= hi <= hs[at[x.alloc as int] as int].size)
}

/// **The offsets of all buffers**, the same for every record of the plan.
#[verifier::opaque]
pub open spec fn offsets_fixed(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    os: Seq<u64>,
) -> bool {
    &&& os.len() == f.buffers@.len()
    &&& forall|b: int| 0 <= b < os.len() ==> offset_fixed(f, hs, at, b, #[trigger] os[b])
}

/// **Buffer `b` is bytes `s.0` to `s.1` of its allocation**, at all arguments that the plan admits.
#[verifier::opaque]
pub open spec fn span_is(f: FrameData, b: int, s: (u64, u64)) -> bool {
    &&& buffer_wf(f, b)
    &&& forall|args: Args| #[trigger]
        params_fit(f, args) ==> buffer_span(args, f.den(), f.buffers@[b].den()) == Some(
            (s.0 as int, s.1 as int),
        )
}

/// `v` is a parameter with only one value in its range.
// verus-lint: allow(no-new-open-spec): one case of a variable
pub open spec fn var_fixed(f: FrameData, v: Var) -> bool {
    match v {
        Var::Param(p) => p.0 < f.params@.len() && f.params@[p.0 as int].0
            == f.params@[p.0 as int].1,
        _ => false,
    }
}

/// The size `l` depends on no coordinate, and only on parameters with one value in their range.
#[verifier::opaque]
pub open spec fn one_value(f: FrameData, l: Linear) -> bool {
    &&& l.stride_terms.len() == 0
    &&& forall|t: int| 0 <= t < l.terms.len() ==> var_fixed(f, (#[trigger] l.terms[t]).1)
}

// ---------------------------------------------------------------- One value for every record
proof fn lemma_term_same(f: FrameData, x: Args, y: Args, l: Linear, n: nat)
    requires
        params_fit(f, x),
        params_fit(f, y),
        one_value(f, l),
        n <= l.terms.len(),
    ensures
        sum_terms(x, Seq::empty(), l.terms, n) == sum_terms(y, Seq::empty(), l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_term_same(f, x, y, l, (n - 1) as nat);
        reveal(params_fit);
        reveal(one_value);
        reveal(var_val);
        let p = l.terms[n - 1].1->Param_0;
        assert(var_fixed(f, l.terms[n - 1].1));
        let r = f.params@[p.0 as int];
        assert(p == ParamId(p.0 as int as nat));
        assert(x.ints[p] == r.0 && y.ints[p] == r.0);
    }
}

proof fn lemma_offset_same(f: FrameData, x: Args, y: Args, ts: Seq<Linear>, k: nat)
    requires
        params_fit(f, x),
        params_fit(f, y),
        forall|t: int| 0 <= t < ts.len() ==> one_value(f, #[trigger] ts[t]),
        k <= ts.len(),
    ensures
        tile_offset(x, ts, k) == tile_offset(y, ts, k),
    decreases k,
{
    if k > 0 {
        lemma_offset_same(f, x, y, ts, (k - 1) as nat);
        let l = ts[k - 1];
        assert(one_value(f, l));
        lemma_term_same(f, x, y, l, l.terms.len());
        assert(sum_strides(x, Seq::empty(), l.stride_terms, l.stride_terms.len()) == sum_strides(
            y,
            Seq::empty(),
            l.stride_terms,
            l.stride_terms.len(),
        )) by {
            reveal(one_value);
            reveal_with_fuel(sum_strides, 1);
        }
        assert(eval_linear(x, Seq::empty(), l) == eval_linear(y, Seq::empty(), l));
    }
}

/// The span of a buffer at one set of admitted arguments is its span at all of them.
proof fn lemma_one_span(f: FrameData, b: int, x: Args, o: Seq<u64>)
    requires
        buffer_wf(f, b),
        params_fit(f, x),
        ({
            let ts = f.allocs@[f.buffers@[b].alloc as int].tiles@;
            &&& forall|t: int| 0 <= t < ts.len() ==> one_value(f, (#[trigger] ts[t]).den())
            &&& offsets_ok(x, linears_den(ts), o, u64::MAX as int)
        }),
    ensures
        span_is(
            f,
            b,
            (o[f.buffers@[b].first as int], o[f.buffers@[b].first + f.buffers@[b].count]),
        ),
{
    let bf = f.buffers@[b];
    let ts = linears_den(f.allocs@[bf.alloc as int].tiles@);
    let (lo, hi) = (bf.first as int, bf.first + bf.count);
    assert(tile_offset(x, ts, lo as nat) == Some(o[lo] as int) && tile_offset(x, ts, hi as nat)
        == Some(o[hi] as int)) by {
        reveal(offsets_ok);
    }
    assert forall|t: int| 0 <= t < ts.len() implies one_value(f, #[trigger] ts[t]) by {
        assert(ts[t] == f.allocs@[bf.alloc as int].tiles@[t].den());
    }
    assert forall|y: Args| #[trigger] params_fit(f, y) implies buffer_span(y, f.den(), bf.den())
        == Some((o[lo] as int, o[hi] as int)) by {
        lemma_offset_same(f, x, y, ts, lo as nat);
        lemma_offset_same(f, x, y, ts, hi as nat);
        reveal(FrameData::den);
        assert(f.den().allocs[AllocId(bf.alloc as nat)].tiles == ts);
    }
    reveal(span_is);
}

/// The offset of a buffer at one set of admitted arguments is its offset at all of them.
proof fn lemma_one_offset(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    b: int,
    x: Args,
    o: Seq<u64>,
)
    requires
        buffer_wf(f, b),
        params_fit(f, x),
        ({
            let a = f.buffers@[b].alloc as int;
            let ts = linears_den(f.allocs@[a].tiles@);
            &&& forall|t: int| 0 <= t < ts.len() ==> one_value(f, #[trigger] ts[t])
            &&& offsets_ok(x, ts, o, hs[at[a] as int].size as int)
        }),
    ensures
        f.buffers@[b].first < o.len(),
        offset_fixed(f, hs, at, b, o[f.buffers@[b].first as int]),
{
    let bf = f.buffers@[b];
    let ts = linears_den(f.allocs@[bf.alloc as int].tiles@);
    let (lo, hi) = (bf.first as int, bf.first + bf.count);
    assert(tile_offset(x, ts, lo as nat) == Some(o[lo] as int) && tile_offset(x, ts, hi as nat)
        == Some(o[hi] as int) && o[lo] <= o[hi] <= o[ts.len() as int]) by {
        reveal(offsets_ok);
    }
    assert(o[ts.len() as int] <= hs[at[bf.alloc as int] as int].size && lo < o.len()) by {
        reveal(offsets_ok);
    }
    assert forall|y: Args| #[trigger] params_fit(f, y) implies (buffer_span(
        y,
        f.den(),
        bf.den(),
    ) matches Some((l, h)) && l == o[lo] && l <= h <= hs[at[bf.alloc as int] as int].size) by {
        lemma_offset_same(f, x, y, ts, lo as nat);
        lemma_offset_same(f, x, y, ts, hi as nat);
        reveal(FrameData::den);
        assert(f.den().allocs[AllocId(bf.alloc as nat)].tiles == ts);
    }
    reveal(offset_fixed);
}

// ---------------------------------------------------------------- At open
fn check_one_value(f: &FrameData, l: &LinearData) -> (ok: bool)
    ensures
        ok ==> one_value(*f, l.den()),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int| 0 <= i < t ==> var_fixed(*f, (#[trigger] l.den().terms[i]).1),
        decreases l.terms@.len() - t,
    {
        match l.terms[t].1 {
            VarData::Param(p) => {
                if p.0 >= f.params.len() as u64 || f.params[p.0 as usize].0
                    != f.params[p.0 as usize].1 {
                    return false;
                }
                assert(l.den().terms[t as int].1 == Var::Param(ParamId(p.0 as nat)));
            },
            _ => {
                return false;
            },
        }
        t += 1;
    }
    proof {
        reveal(one_value);
        assert(l.den().stride_terms.len() == 0);
    }
    true
}

/// Every tile of allocation `a` has one fixed size.
fn tiles_one_value(f: &FrameData, a: usize) -> (ok: bool)
    requires
        a < f.allocs@.len(),
    ensures
        ok ==> forall|t: int|
            0 <= t < f.allocs@[a as int].tiles@.len() ==> one_value(
                *f,
                (#[trigger] f.allocs@[a as int].tiles@[t]).den(),
            ),
{
    let mut t: usize = 0;
    while t < f.allocs[a].tiles.len()
        invariant
            a < f.allocs@.len(),
            t <= f.allocs@[a as int].tiles@.len(),
            forall|u: int|
                0 <= u < t ==> one_value(*f, (#[trigger] f.allocs@[a as int].tiles@[u]).den()),
        decreases f.allocs@[a as int].tiles@.len() - t,
    {
        if !check_one_value(f, &f.allocs[a].tiles[t]) {
            return false;
        }
        t += 1;
    }
    true
}

/// Checks that every tile of the plan has one fixed size. Refused: the first allocation with a tile
/// that has not.
fn all_one_value(f: &FrameData) -> (r: Result<(), FrameFault>)
    ensures
        r is Ok ==> forall|a: int, t: int|
            0 <= a < f.allocs@.len() && 0 <= t < f.allocs@[a].tiles@.len() ==> one_value(
                *f,
                (#[trigger] f.allocs@[a].tiles@[t]).den(),
            ),
{
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            a <= f.allocs@.len(),
            forall|x: int, t: int|
                0 <= x < a && 0 <= t < f.allocs@[x].tiles@.len() ==> one_value(
                    *f,
                    (#[trigger] f.allocs@[x].tiles@[t]).den(),
                ),
        decreases f.allocs@.len() - a,
    {
        if !tiles_one_value(f, a) {
            return Err(FrameFault::Varies(a));
        }
        a += 1;
    }
    Ok(())
}

/// The smallest value of every parameter.
fn least(f: &FrameData) -> (r: Vec<i64>)
    ensures
        r@.len() == f.params@.len(),
        forall|p: int| 0 <= p < r@.len() ==> r@[p] == (#[trigger] f.params@[p]).0,
{
    let mut r: Vec<i64> = Vec::with_capacity(f.params.len());
    let mut p: usize = 0;
    while p < f.params.len()
        invariant
            p <= f.params@.len(),
            r@.len() == p,
            forall|q: int| 0 <= q < p ==> r@[q] == (#[trigger] f.params@[q]).0,
        decreases f.params@.len() - p,
    {
        r.push(f.params[p].0);
        p += 1;
    }
    r
}

/// **Computes the offsets of the plan's buffers in their homes**, once at startup. Refused by name:
/// an allocation whose size depends on what a record chooses (`Varies`), since a home has one size;
/// a parameter with no value; an allocation that does not fit its home; a buffer without its tiles.
pub fn offsets_at_open(f: &FrameData, hs: &[AllocationRange], at: &[usize]) -> (r: Result<
    Vec<u64>,
    FrameFault,
>)
    requires
        allocation_ranges_ok(*f, hs@, at@),
    ensures
        r matches Ok(os) ==> offsets_fixed(*f, hs@, at@, os@),
{
    all_one_value(f)?;
    let ints = least(f);
    let _in_range = params_of(f, ints.as_slice())?;
    let ghost x = Args { ints: ints_den(ints@), base: IMap::empty() };
    assert(params_fit(*f, x)) by {
        reveal(params_fit);
    }
    let all = all_offsets(f, hs, at, ints.as_slice(), Ghost(x))?;
    let mut os: Vec<u64> = Vec::with_capacity(f.buffers.len());
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            b <= f.buffers@.len(),
            os@.len() == b,
            params_fit(*f, x),
            all@.len() == f.allocs@.len(),
            forall|a: int, t: int|
                0 <= a < f.allocs@.len() && 0 <= t < f.allocs@[a].tiles@.len() ==> one_value(
                    *f,
                    (#[trigger] f.allocs@[a].tiles@[t]).den(),
                ),
            forall|a: int|
                0 <= a < all@.len() ==> offsets_ok(
                    x,
                    linears_den(f.allocs@[a].tiles@),
                    #[trigger] all@[a],
                    hs@[at@[a] as int].size as int,
                ),
            forall|c: int| 0 <= c < b ==> offset_fixed(*f, hs@, at@, c, #[trigger] os@[c]),
        decreases f.buffers@.len() - b,
    {
        if !buffer_ok(f, b) {
            return Err(FrameFault::Buffer(b));
        }
        let na = f.allocs.len();
        let a = f.buffers[b].alloc as usize;
        assert(f.buffers@[b as int].alloc < na && a == f.buffers@[b as int].alloc);
        let nt = f.allocs[a].tiles.len();
        let first = f.buffers[b].first as usize;
        assert(f.buffers@[b as int].first <= nt && first == f.buffers@[b as int].first);
        proof {
            let ts = linears_den(f.allocs@[a as int].tiles@);
            assert forall|t: int| 0 <= t < ts.len() implies one_value(*f, #[trigger] ts[t]) by {
                assert(ts[t] == f.allocs@[a as int].tiles@[t].den());
            }
            lemma_one_offset(*f, hs@, at@, b as int, x, all@[a as int]);
        }
        os.push(all.row(a)[first]);
        b += 1;
    }
    proof {
        reveal(offsets_fixed);
    }
    Ok(os)
}

/// **Where buffer `b` starts and ends in its allocation**, one pair of numbers for every record of
/// the plan. It depends on the plan alone, not on the homes. Refused by name: a buffer without its
/// tiles, a parameter with no value, an allocation whose size depends on what a record chooses, a
/// negative size, or a sum past the last address.
pub fn span_at_open(f: &FrameData, b: usize) -> (r: Result<(u64, u64), FrameFault>)
    ensures
        r matches Ok(s) ==> span_is(*f, b as int, s) && s.0 <= s.1,
{
    if !buffer_ok(f, b) {
        return Err(FrameFault::Buffer(b));
    }
    let na = f.allocs.len();
    let a = f.buffers[b].alloc as usize;
    assert(f.buffers@[b as int].alloc < na && a == f.buffers@[b as int].alloc);
    if !tiles_one_value(f, a) {
        return Err(FrameFault::Varies(a));
    }
    let ints = least(f);
    let _in_range = params_of(f, ints.as_slice())?;
    let ghost x = Args { ints: ints_den(ints@), base: IMap::empty() };
    let o = offsets_of(&f.allocs[a], ints.as_slice(), u64::MAX, a, Ghost(x))?;
    let nt = f.allocs[a].tiles.len();
    let (first, count) = (f.buffers[b].first as usize, f.buffers[b].count as usize);
    assert(first == f.buffers@[b as int].first && count == f.buffers@[b as int].count && first
        + count <= nt);
    proof {
        assert(params_fit(*f, x)) by {
            reveal(params_fit);
        }
        reveal(offsets_ok);
        lemma_one_span(*f, b as int, x, o@);
    }
    Ok((o[first], o[first + count]))
}

// ---------------------------------------------------------------- The bases, once
/// **A plan's bases as computed at startup**, and which of its buffers may get another one: those
/// in an inbox or a weight, whose homes get names. A record copies the list and computes only those
/// few again.
pub struct StartupBases {
    /// The base of each buffer, in the order of the buffers.
    pub bases: Vec<(u64, u64, u64)>,
    /// The buffers whose home may get a name.
    pub moved: Vec<usize>,
}

/// Buffer `b` lies in a home that may get a name.
// verus-lint: allow(no-new-open-spec): one mark
pub open spec fn may_move(
    f: FrameData,
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    b: int,
) -> bool {
    is_source(made[at[f.buffers@[b].alloc as int] as int])
}

/// `k` has the bases over the homes `made`, and lists each buffer that may get another base.
#[verifier::opaque]
pub open spec fn bases_kept(
    f: FrameData,
    made: Seq<AllocationRange>,
    at: Seq<usize>,
    os: Seq<u64>,
    k: StartupBases,
) -> bool {
    &&& k.bases@.len() == os.len()
    &&& forall|b: int| 0 <= b < os.len() ==> base_at(f, made, at, os, b, #[trigger] k.bases@[b])
    &&& forall|n: int| 0 <= n < k.moved@.len() ==> (#[trigger] k.moved@[n]) < os.len()
    &&& forall|b: usize|
        b < os.len() && #[trigger] may_move(f, made, at, b as int) ==> k.moved@.contains(b)
}

/// Every home is unchanged, except those that may get a name.
#[verifier::opaque]
pub open spec fn allocation_ranges_unchanged(
    made: Seq<AllocationRange>,
    now: Seq<AllocationRange>,
) -> bool {
    now.len() == made.len() && forall|i: int|
        0 <= i < now.len() ==> (#[trigger] now[i]) == made[i] || is_source(made[i])
}

/// The base of buffer `b` at the current address of its home. `e`: arguments that the plan admits,
/// at which the buffer ends inside its home.
pub(crate) fn base_now(
    f: &FrameData,
    hs: &[AllocationRange],
    at: &[usize],
    os: &[u64],
    b: usize,
    Ghost(e): Ghost<Args>,
) -> (r: (u64, u64, u64))
    requires
        allocation_ranges_ok(*f, hs@, at@),
        offsets_fixed(*f, hs@, at@, os@),
        params_fit(*f, e),
        b < os@.len(),
    ensures
        base_at(*f, hs@, at@, os@, b as int, r),
{
    let na = f.allocs.len();
    proof {
        reveal(offsets_fixed);
        assert(offset_fixed(*f, hs@, at@, b as int, os@[b as int]));
        reveal(offset_fixed);
        reveal(allocation_ranges_ok);
        assert(allocation_fits_range(*f, hs@, at@, f.buffers@[b as int].alloc as int));
        assert(f.buffers@[b as int].alloc < na);
    }
    let h = hs[at[f.buffers[b].alloc as usize]];
    (b as u64, h.device, h.first + os[b])
}

/// Computes the bases of a plan over the homes `hs`, once at startup. Refused by name: a parameter
/// with no value.
pub fn keep_bases(f: &FrameData, hs: &[AllocationRange], at: &[usize], os: &[u64]) -> (r: Result<
    StartupBases,
    FrameFault,
>)
    requires
        allocation_ranges_ok(*f, hs@, at@),
        offsets_fixed(*f, hs@, at@, os@),
    ensures
        r matches Ok(k) ==> bases_kept(*f, hs@, at@, os@, k),
{
    let ints = least(f);
    let _in_range = params_of(f, ints.as_slice())?;
    let ghost e = Args { ints: ints_den(ints@), base: IMap::empty() };
    proof {
        assert(params_fit(*f, e)) by {
            reveal(params_fit);
        }
    }
    let mut k = StartupBases { bases: Vec::with_capacity(os.len()), moved: Vec::new() };
    let mut b: usize = 0;
    while b < os.len()
        invariant
            b <= os@.len(),
            allocation_ranges_ok(*f, hs@, at@),
            offsets_fixed(*f, hs@, at@, os@),
            params_fit(*f, e),
            k.bases@.len() == b,
            forall|c: int| 0 <= c < b ==> base_at(*f, hs@, at@, os@, c, #[trigger] k.bases@[c]),
            forall|n: int| 0 <= n < k.moved@.len() ==> (#[trigger] k.moved@[n]) < b,
            forall|c: usize|
                c < b && #[trigger] may_move(*f, hs@, at@, c as int) ==> k.moved@.contains(c),
        decreases os@.len() - b,
    {
        let x = base_now(f, hs, at, os, b, Ghost(e));
        k.bases.push(x);
        let na = f.allocs.len();
        proof {
            reveal(offsets_fixed);
            assert(offset_fixed(*f, hs@, at@, b as int, os@[b as int]));
            reveal(offset_fixed);
            reveal(allocation_ranges_ok);
            assert(allocation_fits_range(*f, hs@, at@, f.buffers@[b as int].alloc as int));
            assert(f.buffers@[b as int].alloc < na);
        }
        let ghost was = k.moved@;
        if kind_is_source(hs[at[f.buffers[b].alloc as usize]].kind) {
            k.moved.push(b);
            assert(k.moved@[was.len() as int] == b);
        }
        assert forall|c: usize|
            c < b + 1 && #[trigger] may_move(*f, hs@, at@, c as int) implies k.moved@.contains(
            c,
        ) by {
            if c < b {
                assert(was.contains(c));
                let n = was.index_of(c);
                assert(k.moved@[n] == c);
            }
        }
        b += 1;
    }
    proof {
        reveal(bases_kept);
    }
    Ok(k)
}

// ---------------------------------------------------------------- For each record
/// **The arguments of a record**, with the same guarantee as those that `frame_of` computes from
/// the tiles. They come from the plan's fixed offsets `os` and its bases `kept`, computed at
/// verified startup over the homes `made`: the list is copied, and the few buffers whose home may
/// have got a name since then get their new address.
pub fn frame_at(
    f: &FrameData,
    hs: &[AllocationRange],
    at: &[usize],
    os: &[u64],
    kept: &StartupBases,
    ints: &[i64],
    Ghost(made): Ghost<Seq<AllocationRange>>,
) -> (r: Result<InvocationFrame, FrameFault>)
    requires
        allocation_ranges_ok(*f, hs@, at@),
        offsets_fixed(*f, hs@, at@, os@),
        bases_kept(*f, made, at@, os@, *kept) && allocation_ranges_unchanged(made, hs@),
    ensures
        r matches Ok(x) ==> placed(*f, hs@, at@, frame_args(x)) && frame_args(x).ints == ints_den(
            ints@,
        ) && bases_in_order(*f, x),
{
    let params = params_of(f, ints)?;
    let mut bases: Vec<(u64, u64, u64)> = slice_to_vec(kept.bases.as_slice());
    let ghost e = Args { ints: ints_den(ints@), base: IMap::empty() };
    proof {
        assert(params_fit(*f, e)) by {
            reveal(params_fit);
        }
        reveal(bases_kept);
        reveal(allocation_ranges_unchanged);
        assert forall|c: int| 0 <= c < os@.len() && !may_move(*f, made, at@, c) implies base_at(
            *f,
            hs@,
            at@,
            os@,
            c,
            #[trigger] bases@[c],
        ) by {
            assert(base_at(*f, made, at@, os@, c, kept.bases@[c]));
            reveal(offsets_fixed);
            assert(offset_fixed(*f, hs@, at@, c, os@[c]));
            reveal(offset_fixed);
            reveal(allocation_ranges_ok);
            assert(allocation_fits_range(*f, hs@, at@, f.buffers@[c].alloc as int));
            assert(hs@[at@[f.buffers@[c].alloc as int] as int]
                == made[at@[f.buffers@[c].alloc as int] as int]);
        }
    }
    let mut n: usize = 0;
    while n < kept.moved.len()
        invariant
            n <= kept.moved@.len(),
            allocation_ranges_ok(*f, hs@, at@),
            offsets_fixed(*f, hs@, at@, os@),
            params_fit(*f, e),
            bases@.len() == os@.len(),
            forall|m: int| 0 <= m < kept.moved@.len() ==> (#[trigger] kept.moved@[m]) < os@.len(),
            forall|c: int|
                0 <= c < os@.len() && !may_move(*f, made, at@, c) ==> base_at(
                    *f,
                    hs@,
                    at@,
                    os@,
                    c,
                    #[trigger] bases@[c],
                ),
            forall|m: int|
                0 <= m < n ==> base_at(
                    *f,
                    hs@,
                    at@,
                    os@,
                    kept.moved@[m] as int,
                    bases@[(#[trigger] kept.moved@[m]) as int],
                ),
        decreases kept.moved@.len() - n,
    {
        let b = kept.moved[n];
        let x = base_now(f, hs, at, os, b, Ghost(e));
        bases.set(b, x);
        n += 1;
    }
    let x = InvocationFrame { bases, params };
    proof {
        assert forall|c: int| 0 <= c < os@.len() implies base_at(
            *f,
            hs@,
            at@,
            os@,
            c,
            #[trigger] x.bases@[c],
        ) by {
            if may_move(*f, made, at@, c) {
                assert(os.len() == os@.len());
                let u = c as usize;
                assert(u as int == c && may_move(*f, made, at@, u as int));
                assert(kept.moved@.contains(u));
                let m = kept.moved@.index_of(u);
                assert(kept.moved@[m] == u);
            }
        }
        assert(os@.len() == f.buffers@.len()) by {
            reveal(offsets_fixed);
        }
        assert(x.params.len() <= u64::MAX && x.bases.len() <= u64::MAX);
        lemma_frame_at(*f, hs@, at@, os@, x, ints@);
        assert(bases_in_order(*f, x)) by {
            reveal(bases_in_order);
            assert forall|b: int| 0 <= b < x.bases@.len() implies (#[trigger] x.bases@[b]).0
                == b by {
                assert(base_at(*f, hs@, at@, os@, b, x.bases@[b]));
            }
        }
    }
    Ok(x)
}

/// **The frame has one base for each buffer of `f`, in their order**: entry `b` belongs to buffer
/// `b`, so a reader finds it without a search.
#[verifier::opaque]
pub open spec fn bases_in_order(f: FrameData, x: InvocationFrame) -> bool {
    x.bases@.len() == f.buffers@.len() && forall|b: int|
        0 <= b < x.bases@.len() ==> (#[trigger] x.bases@[b]).0 == b
}

/// Entry `b` of the bases is the first byte of the buffer's home plus its offset.
// verus-lint: allow(no-new-open-spec): one entry of the list of bases
pub open spec fn base_at(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    os: Seq<u64>,
    b: int,
    s: (u64, u64, u64),
) -> bool {
    let h = hs[at[f.buffers@[b].alloc as int] as int];
    s == (b as u64, h.device, (h.first + os[b]) as u64) && h.first + os[b] <= u64::MAX
}

/// A frame with these bases, and with parameters in their ranges, is placed over the homes.
pub(crate) proof fn lemma_frame_at(
    f: FrameData,
    hs: Seq<AllocationRange>,
    at: Seq<usize>,
    os: Seq<u64>,
    x: InvocationFrame,
    ints: Seq<i64>,
)
    requires
        offsets_fixed(f, hs, at, os),
        x.params@.len() == ints.len() == f.params@.len(),
        ints.len() <= u64::MAX && os.len() <= u64::MAX,
        forall|i: int| 0 <= i < ints.len() ==> #[trigger] x.params@[i] == (i as u64, ints[i]),
        forall|p: int|
            0 <= p < f.params@.len() ==> (#[trigger] f.params@[p]).0 <= ints[p] <= f.params@[p].1,
        x.bases@.len() == os.len(),
        forall|c: int| 0 <= c < os.len() ==> base_at(f, hs, at, os, c, #[trigger] x.bases@[c]),
    ensures
        placed(f, hs, at, frame_args(x)),
        frame_args(x).ints == ints_den(ints),
{
    let full = frame_args(x);
    let want = ints_den(ints);
    assert forall|p: ParamId| #[trigger] full.ints.dom().contains(p) == want.dom().contains(p) by {
        lemma_params_listed(x.params@, ints, p.0);
    }
    assert forall|p: ParamId| full.ints.dom().contains(p) implies #[trigger] full.ints[p]
        == want[p] by {
        lemma_params_listed(x.params@, ints, p.0);
    }
    assert(full.ints =~= want);
    assert(params_fit(f, full)) by {
        reveal(params_fit);
    }
    reveal(offsets_fixed);
    assert forall|b: int| 0 <= b < f.buffers@.len() implies #[trigger] buffer_placed(
        f,
        hs,
        at,
        full,
        b,
    ) by {
        assert forall|i: int| 0 <= i < x.bases@.len() implies (#[trigger] x.bases@[i]).0 == i by {
            assert(base_at(f, hs, at, os, i, x.bases@[i]));
        }
        assert(base_at(f, hs, at, os, b, x.bases@[b]));
        lemma_bases_listed(x.bases@, b as nat);
        assert(offset_fixed(f, hs, at, b, os[b]));
        reveal(offset_fixed);
        reveal(buffer_placed);
        assert(full.base[BufferId(b as nat)] == Addr {
            device: DeviceId(x.bases@[b].1 as nat),
            offset: x.bases@[b].2 as int,
        });
    }
    assert forall|b: BufferId| #[trigger] full.base.contains_key(b) implies b.0
        < f.buffers@.len() by {
        assert forall|i: int| 0 <= i < x.bases@.len() implies (#[trigger] x.bases@[i]).0 == i by {
            assert(base_at(f, hs, at, os, i, x.bases@[i]));
        }
        lemma_bases_listed(x.bases@, b.0);
    }
    reveal(placed);
}

/// **The offsets stay right if homes get other addresses** and keep their sizes, as when a record's
/// inbox gets its name.
pub proof fn lemma_moved_home(
    f: FrameData,
    hs: Seq<AllocationRange>,
    t: Seq<AllocationRange>,
    at: Seq<usize>,
    os: Seq<u64>,
)
    requires
        allocation_ranges_ok(f, hs, at),
        offsets_fixed(f, hs, at, os),
        t.len() == hs.len(),
        forall|i: int| 0 <= i < hs.len() ==> (#[trigger] t[i]).size == hs[i].size,
    ensures
        offsets_fixed(f, t, at, os),
{
    reveal(offsets_fixed);
    assert forall|b: int| 0 <= b < os.len() implies offset_fixed(f, t, at, b, #[trigger] os[b]) by {
        assert(offset_fixed(f, hs, at, b, os[b]));
        reveal(offset_fixed);
        reveal(allocation_ranges_ok);
        let a = f.buffers@[b].alloc as int;
        assert(allocation_fits_range(f, hs, at, a));
        assert(t[at[a] as int].size == hs[at[a] as int].size);
    }
}

} // verus!
