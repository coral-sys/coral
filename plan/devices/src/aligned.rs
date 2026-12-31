//! Rule::Devices, alignment: every buffer on a device that is not a host starts at a multiple of
//! 256 bytes inside its allocation, at every argument the frame admits (`frames_aligned`).
//!
//! A buffer starts at the sum of the tiles before it, which the plan alone decides. The engine
//! gives each device allocation a base that is a multiple of 256; `lemma_bases_aligned` puts the
//! two together into the core's `bases_aligned`, the frame half of
//! `buffers_aligned_in_allocations`.
//!
//! Only a remainder is followed, here modulo 256. A term of a tile's size counts when its
//! coefficient is a multiple of 256, or when its parameter has one value in this plan (the pool's
//! page count). Any other term is refused, though two of them might add up to an aligned start.
//! Linear in the frame's tiles, terms and buffers.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus has a specification for push"
)]
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_buffer};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_mod_of_mod;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The refusal cause (`site`: the plan and the buffer; `values`: the first tile of the buffer).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NOT_ALIGNED: &'static str =
    "a device buffer does not start at a multiple of 256 bytes at every argument the frame admits";

// ---------------------------------------------------------------- Statement
/// Buffer `b` of plan `q`, under `args`, starts at a multiple of 256 from its allocation's start.
#[verifier::opaque]
pub open spec fn start_aligned(d: Deployment, q: nat, args: Args, b: BufferId) -> bool {
    let f = d.plans[q as int].frame;
    buffer_span(args, f, f.buffers[b]) matches Some(x) ==> x.0 % 256 == 0
}

/// **Every device buffer of every plan starts at a multiple of 256 inside its allocation**, at
/// every admitted argument.
#[verifier::opaque]
pub open spec fn frames_aligned(d: Deployment) -> bool {
    forall|q: nat, args: Args, b: BufferId|
        q < d.plans.len() && args_ok(d, q, args) && d.plans[q as int].frame.buffers.contains_key(b)
            && !is_host(
            d.devices,
            d.plans[q as int].frame.allocs[d.plans[q as int].frame.buffers[b].alloc].device,
        ) ==> #[trigger] start_aligned(d, q, args, b)
}

/// Where buffer `b`'s allocation starts, under `args`.
// verus-lint: allow(no-new-open-spec): one address, named; the engine states its allocations' bases with it
pub open spec fn alloc_start(d: Deployment, q: nat, args: Args, b: BufferId) -> int {
    let f = d.plans[q as int].frame;
    args.base[b].offset - buffer_span(args, f, f.buffers[b])->Some_0.0
}

/// **Aligned allocations give aligned buffers.** An engine that starts every device allocation at a
/// multiple of 256 meets the core's `bases_aligned`.
pub proof fn lemma_bases_aligned(d: Deployment, q: nat, args: Args)
    requires
        frames_aligned(d),
        q < d.plans.len() && args_ok(d, q, args),
        forall|b: BufferId|
            d.plans[q as int].frame.buffers.contains_key(b) && !is_host(
                d.devices,
                d.plans[q as int].frame.allocs[d.plans[q as int].frame.buffers[b].alloc].device,
            ) ==> #[trigger] alloc_start(d, q, args, b) % 256 == 0,
    ensures
        bases_aligned(args, d.plans[q as int].frame, d.devices),
{
    let f = d.plans[q as int].frame;
    reveal(bases_aligned);
    assert forall|b: BufferId|
        #![trigger args.base[b]]
        f.buffers.contains_key(b) && f.allocs.contains_key(f.buffers[b].alloc) && !is_host(
            d.devices,
            f.allocs[f.buffers[b].alloc].device,
        ) && args.base.contains_key(b) implies args.base[b].offset % 256 == 0 by {
        assert(start_aligned(d, q, args, b)) by {
            reveal(frames_aligned);
        }
        assert(buffer_span(args, f, f.buffers[b]) is Some) by {
            reveal(args_ok);
        }
        reveal(start_aligned);
        assert(alloc_start(d, q, args, b) % 256 == 0);
        lemma_add_mod_noop(
            alloc_start(d, q, args, b),
            buffer_span(args, f, f.buffers[b])->Some_0.0,
            256,
        );
    }
}

// ---------------------------------------------------------------- Remainders
/// `x` modulo 256, from 0 to 255.
fn rest(x: i64) -> (r: u64)
    ensures
        r < 256 && r == x as int % 256,
{
    let up = (x as i128 + 0x8000_0000_0000_0000) as u64;
    proof {
        lemma_mod_multiples_vanish(0x80_0000_0000_0000, x as int, 256);
    }
    up % 256
}

/// `l` has remainder `r` modulo `m` at every argument in the frame where it has a value.
// verus-lint: allow(no-new-open-spec): one remainder of a linear form; `argument_multiples` reads it
pub(crate) open spec fn rest_is(l: Linear, ps: Seq<Ivl>, m: int, r: u64) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, ps) ==> (eval_linear(args, Seq::empty(), l) matches Some(v) ==> v % m == r)
}

/// The same of the constant and the first `n` terms.
spec fn terms_rest(l: Linear, ps: Seq<Ivl>, m: int, n: nat, r: u64) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, ps) ==> (sum_terms(args, Seq::empty(), l.terms, n) matches Some(v) ==> (
        l.constant + v) % m == r)
}

/// One more term: its coefficient is a multiple of `m` (`x` is 0), or its parameter has the one
/// value `x`.
proof fn lemma_next_term(l: Linear, ps: Seq<Ivl>, m: int, n: nat, r: u64, s: u64, x: int)
    requires
        m > 0,
        n < l.terms.len(),
        terms_rest(l, ps, m, n, r),
        l.terms[n as int].1 is Param,
        l.terms[n as int].0 % m == 0 && s == r || ({
            let p = l.terms[n as int].1->Param_0.0 as int;
            p < ps.len() && ps[p].0 == ps[p].1 == x
        }) && s == (r + (l.terms[n as int].0 % m) * (x % m)) % m,
    ensures
        terms_rest(l, ps, m, n + 1, s),
{
    let (c, p) = (l.terms[n as int].0, l.terms[n as int].1->Param_0.0 as int);
    assert forall|args: Args| #[trigger] params_in(args, ps) implies (sum_terms(
        args,
        Seq::empty(),
        l.terms,
        n + 1,
    ) matches Some(v) ==> (l.constant + v) % m == s) by {
        reveal_with_fuel(sum_terms, 2);
        reveal(var_val);
        if sum_terms(args, Seq::empty(), l.terms, n + 1) is Some {
            let u = sum_terms(args, Seq::empty(), l.terms, n)->Some_0;
            let y = args.ints[ParamId(p as nat)];
            assert((l.constant + u) % m == r);
            if c % m == 0 && s == r {
                lemma_mul_mod_noop_left(c, y, m);
                assert(0 * y == 0);
                lemma_small_mod(0, m as nat);
                lemma_mod_twice(l.constant + u, m);
            } else {
                assert(y == x) by {
                    reveal(params_in);
                    assert(within(args.ints[ParamId(p as nat)], ps[p]));
                }
                lemma_mul_mod_noop(c, x, m);
                lemma_add_mod_noop_right(r as int, (c % m) * (x % m), m);
            }
            lemma_add_mod_noop(l.constant + u, c * y, m);
        }
    }
}

/// The remainder of `l` modulo `m`, a divisor of 256, if it is the same at every argument in the
/// frame. A term counts when `m` divides its coefficient, or when its parameter has one value in
/// this plan.
pub(crate) fn tile_rest(l: &LinearData, ps: &Vec<Ivl>, m: u64, steps: &mut u64) -> (r: Option<u64>)
    requires
        m > 0 && 256int % (m as int) == 0,
    ensures
        r matches Some(x) ==> x < m && rest_is(l.den(), ps@, m as int, x),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let ghost d = l.den();
    proof {
        if m > 256 {
            lemma_small_mod(256, m as nat);
        }
        lemma_mod_of_mod(l.constant as int, 256, m as int);
    }
    let mut a = rest(l.constant) % m;
    let mut i: usize = 0;
    assert(terms_rest(d, ps@, m as int, 0, a)) by {
        reveal_with_fuel(sum_terms, 1);
    }
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            0 < m <= 256 && 256int % (m as int) == 0,
            d == l.den(),
            d.terms.len() == l.terms@.len(),
            a < m,
            terms_rest(d, ps@, m as int, i as nat, a),
        decreases l.terms@.len() - i,
    {
        count(steps, 1);
        let (c, v) = &l.terms[i];
        let p = match v {
            VarData::Param(p) => p.0,
            _ => return None,
        };
        proof {
            lemma_mod_of_mod(*c as int, 256, m as int);
        }
        let k = rest(*c) % m;
        assert(d.terms[i as int] == (*c as int, Var::Param(ParamId(p as nat))));
        if k == 0 {
            proof {
                lemma_next_term(d, ps@, m as int, i as nat, a, a, 0);
            }
        } else if p < ps.len() as u64 && ps[p as usize].0 == ps[p as usize].1 {
            let x = ps[p as usize].0;
            proof {
                lemma_mod_of_mod(x as int, 256, m as int);
            }
            let y = rest(x) % m;
            assert(k * y <= 255 * 255) by {
                vstd::arithmetic::mul::lemma_mul_upper_bound(k as int, 255, y as int, 255);
            }
            let b = (a + k * y) % m;
            proof {
                lemma_next_term(d, ps@, m as int, i as nat, a, b, x as int);
            }
            a = b;
        } else {
            return None;
        }
        i += 1;
    }
    proof {
        assert forall|args: Args| #[trigger] params_in(args, ps@) implies (eval_linear(
            args,
            Seq::empty(),
            d,
        ) matches Some(v) ==> v % (m as int) == a) by {
            reveal_with_fuel(sum_strides, 1);
            assert(d.stride_terms.len() == 0);
        }
    }
    Some(a)
}

// ---------------------------------------------------------------- One allocation
/// The first `k` tiles of `ts` add up to a multiple-of-256 remainder `r` at every argument in the
/// frame, if `r` is known.
spec fn offset_rest(ts: Seq<Linear>, ps: Seq<Ivl>, k: nat, r: Option<u64>) -> bool {
    r matches Some(x) ==> forall|args: Args| #[trigger]
        params_in(args, ps) ==> (tile_offset(args, ts, k) matches Some(o) ==> o % 256 == x)
}

/// Every tile's start in one allocation, by its remainder: `None` once a tile's size has no fixed
/// remainder.
struct Starts {
    at: Vec<Option<u64>>,
}

impl Starts {
    spec fn ok(self, ts: Seq<LinearData>, ps: Seq<Ivl>) -> bool {
        self.at@.len() == ts.len() + 1 && forall|k: int|
            0 <= k < self.at@.len() ==> offset_rest(
                linears_den(ts),
                ps,
                k as nat,
                #[trigger] self.at@[k],
            )
    }
}

/// One tile further.
proof fn lemma_next_tile(ts: Seq<Linear>, ps: Seq<Ivl>, k: nat, a: u64, t: u64)
    requires
        k < ts.len(),
        a < 256 && t < 256,
        offset_rest(ts, ps, k, Some(a)),
        rest_is(ts[k as int], ps, 256, t),
    ensures
        offset_rest(ts, ps, k + 1, Some(((a + t) % 256) as u64)),
{
    assert forall|args: Args| #[trigger] params_in(args, ps) implies (tile_offset(
        args,
        ts,
        k + 1,
    ) matches Some(o) ==> o % 256 == (a + t) % 256) by {
        reveal_with_fuel(tile_offset, 2);
        if tile_offset(args, ts, k + 1) is Some {
            lemma_add_mod_noop(
                tile_offset(args, ts, k)->Some_0,
                eval_linear(args, Seq::empty(), ts[k as int])->Some_0,
                256,
            );
        }
    }
}

fn tile_starts(ts: &Vec<LinearData>, ps: &Vec<Ivl>, steps: &mut u64) -> (r: Starts)
    ensures
        r.ok(ts@, ps@),
{
    let mut at: Vec<Option<u64>> = Vec::new();
    let mut last: Option<u64> = Some(0);
    at.push(last);
    assert(offset_rest(linears_den(ts@), ps@, 0, last)) by {
        reveal_with_fuel(tile_offset, 1);
    }
    let mut k: usize = 0;
    while k < ts.len()
        invariant
            k <= ts@.len(),
            at@.len() == k + 1,
            last == at@[k as int],
            last matches Some(x) ==> x < 256,
            forall|j: int|
                0 <= j <= k ==> offset_rest(linears_den(ts@), ps@, j as nat, #[trigger] at@[j]),
        decreases ts@.len() - k,
    {
        count(steps, 1);
        last =
        match (last, tile_rest(&ts[k], ps, 256, steps)) {
            (Some(a), Some(t)) => {
                proof {
                    assert(offset_rest(linears_den(ts@), ps@, k as nat, at@[k as int]));
                    lemma_next_tile(linears_den(ts@), ps@, k as nat, a, t);
                }
                Some((a + t) % 256)
            },
            _ => None,
        };
        at.push(last);
        k += 1;
    }
    Starts { at }
}

// ---------------------------------------------------------------- One plan
/// Buffer `b` of `f` is on a listed host, or starts at a multiple of 256 at every argument in the
/// frame.
spec fn buffer_passes(ds: Seq<DeviceData>, f: FrameData, b: int) -> bool {
    let x = f.buffers@[b];
    let a = f.allocs@[x.alloc as int];
    (a.device < ds.len() && ds[a.device as int].kind is Host) || offset_rest(
        linears_den(a.tiles@),
        f.params@,
        x.first as nat,
        Some(0),
    )
}

fn check_frame(ds: &Vec<DeviceData>, f: &FrameData, q: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        forall|b: int|
            0 <= b < f.buffers@.len() ==> (#[trigger] f.buffers@[b]).alloc < f.allocs@.len()
                && f.buffers@[b].first <= f.allocs@[f.buffers@[b].alloc as int].tiles@.len(),
    ensures
        r is Ok ==> forall|b: int|
            0 <= b < f.buffers@.len() ==> #[trigger] buffer_passes(ds@, *f, b),
{
    let mut starts: Vec<Starts> = Vec::new();
    let mut a: usize = 0;
    while a < f.allocs.len()
        invariant
            a <= f.allocs@.len(),
            starts@.len() == a,
            forall|x: int|
                0 <= x < a ==> (#[trigger] starts@[x]).ok(f.allocs@[x].tiles@, f.params@),
        decreases f.allocs@.len() - a,
    {
        starts.push(tile_starts(&f.allocs[a].tiles, &f.params, steps));
        a += 1;
    }
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            b <= f.buffers@.len(),
            starts@.len() == f.allocs@.len(),
            forall|x: int|
                0 <= x < f.allocs@.len() ==> (#[trigger] starts@[x]).ok(
                    f.allocs@[x].tiles@,
                    f.params@,
                ),
            forall|x: int|
                0 <= x < f.buffers@.len() ==> (#[trigger] f.buffers@[x]).alloc < f.allocs@.len()
                    && f.buffers@[x].first <= f.allocs@[f.buffers@[x].alloc as int].tiles@.len(),
            forall|x: int| 0 <= x < b ==> #[trigger] buffer_passes(ds@, *f, x),
        decreases f.buffers@.len() - b,
    {
        count(steps, 1);
        let x = &f.buffers[b];
        let dev = f.allocs[x.alloc as usize].device;
        let host = dev < ds.len() as u64 && matches!(ds[dev as usize].kind, DeviceKindData::Host);
        if !host {
            assert(starts@[x.alloc as int].ok(f.allocs@[x.alloc as int].tiles@, f.params@));
            let start = starts[x.alloc as usize].at[x.first as usize];
            match start {
                Some(0) => {},
                _ => {
                    let site = Site {
                        plan: Some(q as u64),
                        buffer: Some(BufferIx(b as u64)),
                        ..Site::none()
                    };
                    let mut values: Vec<i64> = Vec::new();
                    values.push(x.first as i64);
                    return Err(
                        Refusal::Failed {
                            rule: Rule::Devices,
                            cause: CAUSE_NOT_ALIGNED,
                            site,
                            values,
                        },
                    );
                },
            }
        }
        b += 1;
    }
    Ok(())
}

/// Plan `q` in the core's terms.
proof fn lemma_plan_aligned(d: DeploymentData, q: int, args: Args, b: BufferId)
    requires
        0 <= q < d.plans@.len(),
        forall|x: int|
            0 <= x < d.plans@[q].frame.buffers@.len() ==> #[trigger] buffer_passes(
                d.devices@,
                d.plans@[q].frame,
                x,
            ),
        args_ok(d.den(), q as nat, args),
        d.den().plans[q].frame.buffers.contains_key(b),
        !is_host(
            d.den().devices,
            d.den().plans[q].frame.allocs[d.den().plans[q].frame.buffers[b].alloc].device,
        ),
    ensures
        start_aligned(d.den(), q as nat, args, b),
{
    let f = d.plans@[q].frame;
    assert(d.den().plans[q].frame == f.den() && d.den().devices.len() == d.devices@.len() && forall|
        i: int,
    |
        0 <= i < d.devices@.len() ==> #[trigger] d.den().devices[i] == d.devices@[i].den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_frame_params(d.den(), q as nat, args, f);
    reveal(FrameData::den);
    assert(b.0 < f.buffers@.len() && f.den().buffers[b] == f.buffers@[b.0 as int].den());
    let x = f.buffers@[b.0 as int];
    assert(f.den().allocs.contains_key(AllocId(x.alloc as nat))) by {
        reveal(args_ok);
    }
    assert(f.den().allocs[AllocId(x.alloc as nat)] == f.allocs@[x.alloc as int].den());
    assert(buffer_passes(d.devices@, f, b.0 as int));
    reveal(start_aligned);
}

/// **The alignment check**, sound. Runs after `check_input_bounds`.
pub fn check_aligned(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
    ensures
        r is Ok ==> frames_aligned(d.den()),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            input_bounds_ok(*d),
            forall|p: int, b: int|
                0 <= p < q && 0 <= b < d.plans@[p].frame.buffers@.len()
                    ==> #[trigger] buffer_passes(d.devices@, d.plans@[p].frame, b),
        decreases d.plans@.len() - q,
    {
        let f = &d.plans[q].frame;
        proof {
            assert forall|b: int| 0 <= b < f.buffers@.len() implies (#[trigger] f.buffers@[b]).alloc
                < f.allocs@.len() && f.buffers@[b].first
                <= f.allocs@[f.buffers@[b].alloc as int].tiles@.len() by {
                lemma_bounds_buffer(*d, q as int, b);
            }
        }
        check_frame(&d.devices, f, q, steps)?;
        q += 1;
    }
    proof {
        reveal(frames_aligned);
        let dd = d.den();
        assert(dd.plans.len() == d.plans@.len()) by {
            reveal(DeploymentData::den);
        }
        assert forall|p: nat, args: Args, b: BufferId|
            p < dd.plans.len() && args_ok(dd, p, args)
                && dd.plans[p as int].frame.buffers.contains_key(b) && !is_host(
                dd.devices,
                dd.plans[p as int].frame.allocs[dd.plans[p as int].frame.buffers[b].alloc].device,
            ) implies #[trigger] start_aligned(dd, p, args, b) by {
            lemma_plan_aligned(*d, p as int, args, b);
        }
    }
    Ok(())
}

} // verus!
