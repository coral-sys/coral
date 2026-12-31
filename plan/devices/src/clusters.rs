//! Blocks that run together: a kernel may be built for clusters of blocks that share their memory
//! (a manifest's `cluster 2 1 1`), and then its grid has to be whole clusters. The rule is said of
//! every value that the parameters of the plan take (`in_clusters`). Which cluster a kernel is
//! built for is its manifest's word, and that a launch runs in it is the backend's.
//!
//! **Every launch of a code object has work at every size of the plan** (`grid_full`): its grid has
//! three numbers, and each is 1 or more. A grid with a 0 in it launches nothing, and the backend
//! ends the session at such a record. So verified startup refuses a plan whose grid can have a 0,
//! by the least number that the parameters allow, before any record runs.
//!
//! **A launch runs the block that its code is registered with** (`block_is`): its three numbers are
//! written into the plan. The launch digest names no block, so two kernels of one code may be
//! registered with two; a launch has to have the block of one of them.
//!
//! A cluster of one block asks nothing more of a grid. For any other none of the three numbers is
//! read from memory, and each is a multiple of the cluster's number on its axis. The numbers of a
//! cluster divide 256, as those of a slot do (`argument_multiples`): the reader of manifests takes
//! no cluster of more than 8 blocks.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
use crate::aligned::tile_rest;
use crate::argument_multiples::check_divides_256;
#[cfg(verus_keep_ghost)]
use crate::argument_multiples::{always_multiple, divides_256};
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The grid has one remainder at every size of the plan, and it is not whole clusters.
pub const CAUSE_GRID: &'static str =
    "a launch's grid is not whole clusters of the blocks that its kernel is built for";

/// The grid's remainder changes with a size of the plan, or it is read from memory.
pub const CAUSE_GRID_UNKNOWN: &'static str =
    "a launch's grid is not shown to be whole clusters of the blocks that its kernel is built for";

/// The grid has not three numbers.
pub const CAUSE_GRID_SHAPE: &'static str = "a launch has no grid of three numbers";

/// The launch's block is none that its code is registered with, or it is not written into the plan
/// as three numbers.
pub const CAUSE_BLOCK: &'static str =
    "a launch's block is not the one that its kernel is registered with";

/// A number of the grid may be 0, below 0 or over 32 bits at some size of the plan, or it is read
/// from memory.
pub const CAUSE_GRID_EMPTY: &'static str =
    "a launch's grid is not shown to have 1 or more blocks on each axis at every size of the plan";

/// A number of the cluster does not divide 256.
pub const CAUSE_CLUSTER: &'static str =
    "a kernel is built for a cluster with a number that does not divide 256";

// ---------------------------------------------------------------- Statement
/// The number `g` of a grid is read from no memory and a multiple of `n`, whatever values in their
/// ranges the frame's parameters take.
#[verifier::opaque]
pub open spec fn axis_whole(f: FrameData, g: AffineData, n: u32) -> bool {
    divides_256(n as u64) && g.words@.len() == 0 && always_multiple(f, g.linear.den(), n as int)
}

/// **The grid is whole clusters**: the cluster is one block, or each of the grid's three numbers is
/// a multiple of the cluster's on its axis.
#[verifier::opaque]
pub open spec fn in_clusters(f: FrameData, cluster: Seq<u32>, grid: Seq<AffineData>) -> bool {
    cluster == seq![1u32, 1, 1] || cluster.len() == 3 && grid.len() == 3 && forall|k: int|
        0 <= k < 3 ==> axis_whole(f, #[trigger] grid[k], cluster[k])
}

/// The number `g` of a grid is read from no memory, and is 1 or more and has 32 bits, whatever
/// values in their ranges the frame's parameters take.
#[verifier::opaque]
pub open spec fn axis_full(f: FrameData, g: AffineData) -> bool {
    g.words@.len() == 0 && forall|args: Args| #[trigger]
        params_in(args, f.params@) ==> (eval_linear(
            args,
            Seq::empty(),
            g.linear.den(),
        ) matches Some(v) && 1 <= v && v <= 0xffff_ffff)
}

/// **The grid has three numbers and work on every axis**, whatever values the parameters take.
#[verifier::opaque]
pub open spec fn grid_full(f: FrameData, grid: Seq<AffineData>) -> bool {
    grid.len() == 3 && forall|k: int| 0 <= k < 3 ==> axis_full(f, #[trigger] grid[k])
}

/// The number `x` is written into the plan, and it is `n`.
#[verifier::opaque]
pub open spec fn number_is(x: AffineData, n: u32) -> bool {
    x.words@.len() == 0 && x.linear.terms@.len() == 0 && x.linear.stride_terms@.len() == 0
        && x.linear.constant == n
}

/// **The block `x` of a launch is `block`**, the one that a code object is registered with: the
/// same three numbers at every size of the plan.
#[verifier::opaque]
pub open spec fn block_is(block: Seq<u32>, x: Seq<AffineData>) -> bool {
    block.len() == 3 && x.len() == 3 && forall|k: int|
        0 <= k < 3 ==> number_is(#[trigger] x[k], block[k])
}

/// **What it says of a launch that runs**: under all arguments, each number of its block is the
/// registered one.
pub proof fn lemma_block_runs(args: Args, block: Seq<u32>, x: Seq<AffineData>, k: int)
    requires
        block_is(block, x),
        0 <= k < 3,
    ensures
        block.len() == 3 && x.len() == 3 && x[k].words@.len() == 0,
        eval_linear(args, Seq::empty(), x[k].linear.den()) == Some(block[k] as int),
{
    assert(number_is(x[k], block[k])) by {
        reveal(block_is);
    }
    reveal(block_is);
    reveal(number_is);
    let l = x[k].linear.den();
    assert(l.terms.len() == 0 && l.stride_terms.len() == 0);
}

/// **What it says of a launch that runs**: under all arguments that plan `q` admits, each number of
/// the grid has a value, and that is no 0.
pub proof fn lemma_grid_has_work(
    d: DeploymentData,
    q: nat,
    args: Args,
    grid: Seq<AffineData>,
    k: int,
)
    requires
        q < d.plans@.len(),
        grid_full(d.plans@[q as int].frame, grid),
        args_ok(d.den(), q, args),
        0 <= k < 3,
    ensures
        grid.len() == 3,
        eval_linear(args, Seq::empty(), grid[k].linear.den()) matches Some(v) && 1 <= v && v
            <= 0xffff_ffff,
{
    let f = d.plans@[q as int].frame;
    reveal(grid_full);
    assert(axis_full(f, grid[k]));
    assert(d.den().plans[q as int].frame == f.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_frame_params(d.den(), q, args, f);
    reveal(axis_full);
}

/// **What it says of a launch that runs**: under all arguments that plan `q` admits, each number of
/// the grid is a multiple of the cluster's.
pub proof fn lemma_grid_whole(
    d: DeploymentData,
    q: nat,
    args: Args,
    cluster: Seq<u32>,
    grid: Seq<AffineData>,
    k: int,
)
    requires
        q < d.plans@.len(),
        in_clusters(d.plans@[q as int].frame, cluster, grid),
        args_ok(d.den(), q, args),
        cluster.len() == 3 && 0 <= k < 3 && k < grid.len(),
    ensures
        eval_linear(args, Seq::empty(), grid[k].linear.den()) matches Some(v) ==> v % (
        cluster[k] as int) == 0,
{
    reveal(in_clusters);
    let f = d.plans@[q as int].frame;
    if cluster == seq![1u32, 1, 1] {
        assert(cluster[k] == 1);
    } else {
        assert(axis_whole(f, grid[k], cluster[k]));
        reveal(axis_whole);
        assert(d.den().plans[q as int].frame == f.den()) by {
            reveal(DeploymentData::den);
            reveal(PlanData::den);
        }
        lemma_frame_params(d.den(), q, args, f);
        reveal(always_multiple);
    }
}

// ---------------------------------------------------------------- The check
/// Why the number `g` of a grid is not whole clusters.
fn check_axis_whole(f: &FrameData, g: &AffineData, n: u32, steps: &mut u64) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> axis_whole(*f, *g, n),
{
    if !check_divides_256(n as u64) {
        return Err(CAUSE_CLUSTER);
    }
    if !g.words.is_empty() {
        return Err(CAUSE_GRID_UNKNOWN);
    }
    proof {
        reveal(divides_256);
    }
    match tile_rest(&g.linear, &f.params, n as u64, steps) {
        None => Err(CAUSE_GRID_UNKNOWN),
        Some(x) => {
            if x != 0 {
                return Err(CAUSE_GRID);
            }
            proof {
                reveal(always_multiple);
                reveal(axis_whole);
            }
            Ok(())
        },
    }
}

/// Whether `x` is the block `block`, written into the plan.
pub(crate) fn check_block_is(block: &[u32; 3], x: &[AffineData]) -> (r: bool)
    ensures
        r ==> block_is(block@, x@),
{
    if x.len() != 3 {
        return false;
    }
    let mut k: usize = 0;
    while k < 3
        invariant
            k <= 3 && x@.len() == 3 && block@.len() == 3,
            forall|j: int| 0 <= j < k ==> number_is(#[trigger] x@[j], block@[j]),
        decreases 3 - k,
    {
        let a = &x[k];
        if !a.words.is_empty() || !a.linear.terms.is_empty() || !a.linear.stride_terms.is_empty()
            || a.linear.constant != block[k] as i64 {
            return false;
        }
        proof {
            reveal(number_is);
        }
        k += 1;
    }
    proof {
        reveal(block_is);
    }
    true
}

/// Why the grid has not three numbers, each 1 or more at every size of the plan.
pub(crate) fn check_grid_full(f: &FrameData, grid: &[AffineData]) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> grid_full(*f, grid@),
{
    if grid.len() != 3 {
        return Err(CAUSE_GRID_SHAPE);
    }
    let none: Vec<Ivl> = Vec::new();
    let mut k: usize = 0;
    while k < grid.len()
        invariant
            k <= grid@.len() && grid@.len() == 3 && none@.len() == 0,
            forall|j: int| 0 <= j < k ==> axis_full(*f, #[trigger] grid@[j]),
        decreases grid@.len() - k,
    {
        let g = &grid[k];
        if !g.words.is_empty() {
            return Err(CAUSE_GRID_EMPTY);
        }
        let Some((least, most)) = linear_range(&g.linear, &f.params, &none) else {
            return Err(CAUSE_GRID_EMPTY);
        };
        if least < 1 || most > 0xffff_ffff {
            return Err(CAUSE_GRID_EMPTY);
        }
        proof {
            reveal(axis_full);
            let l = g.linear.den();
            assert forall|args: Args| #[trigger] params_in(args, f.params@) implies (eval_linear(
                args,
                Seq::empty(),
                l,
            ) matches Some(v) && 1 <= v && v <= 0xffff_ffff) by {
                assert(in_ranges(args, Seq::<int>::empty(), f.params@, none@)) by {
                    reveal(in_ranges);
                }
            }
        }
        k += 1;
    }
    proof {
        reveal(grid_full);
    }
    Ok(())
}

/// Why the grid is not whole clusters, and the cluster's number that says so.
pub(crate) fn check_in_clusters(
    f: &FrameData,
    cluster: &[u32; 3],
    grid: &[AffineData],
    steps: &mut u64,
) -> (r: Result<(), (&'static str, Option<u64>)>)
    ensures
        r is Ok ==> in_clusters(*f, cluster@, grid@),
{
    proof {
        reveal(in_clusters);
    }
    if cluster[0] == 1 && cluster[1] == 1 && cluster[2] == 1 {
        assert(cluster@ =~= seq![1u32, 1, 1]);
        return Ok(());
    }
    if grid.len() != 3 {
        return Err((CAUSE_GRID_SHAPE, None));
    }
    let mut k: usize = 0;
    while k < 3
        invariant
            k <= 3 && grid@.len() == 3 && cluster@.len() == 3,
            forall|j: int| 0 <= j < k ==> axis_whole(*f, #[trigger] grid@[j], cluster@[j]),
        decreases 3 - k,
    {
        if let Err(why) = check_axis_whole(f, &grid[k], cluster[k], steps) {
            return Err((why, Some(cluster[k] as u64)));
        }
        k += 1;
    }
    Ok(())
}

} // verus!
