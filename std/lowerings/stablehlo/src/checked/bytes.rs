//! **Everything that no write view names comes back, and copies are exact**, in a run of which
//! nothing is known of the floats (`bytes_shown`). And an output that copies a port holds the
//! port's numbers (`copies_shown`), which is asked in the run with exact floats.
use super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::blocks::Block;
use super::origin::Steps;
use super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::note::all_hold;
#[cfg(verus_keep_ghost)]
use super::outputs::is_left;
use super::outputs::Left;
use super::carried::stores::{check_states_rest, is_state_store};
use super::pool::{check_written, find_pool};
use super::rows_found::has_rows;
#[cfg(verus_keep_ghost)]
use super::pool::{pool_left, store_is, view::is_of};
#[cfg(verus_keep_ghost)]
use super::unit::kernels_keep;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::ir::Module;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{ByteReading, Program},
    unit::launch_of,
    wire::*,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    bytes::{lemma_finished_fits, UnitBytes},
    compose::Lowered,
    copies::{exact_bytes, has_its_members, output_copied},
    stored::{leaves_rows, lemma_pool_comes_back, rows_written, PoolStore},
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::ContractWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use copies::{copy_is_right, copy_lands, lemma_copies_land, one_member};
#[cfg(verus_keep_ghost)]
use kept::{comes_back_whole, stays};
#[cfg(verus_keep_ghost)]
use named::{may_write, Named};
use rest::check_columns;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{copy_source, KernelContract};
use coral_plan_schema::data::ViewWire;
use vstd::prelude::*;

pub mod copied;
pub mod copies;
pub mod kept;
pub mod named;
pub mod rest;
pub mod row_rest;

verus! {

/// The unit's bytes in a run of which nothing is known of the floats.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn any_floats(p: Program, k: KernelContract, rd: ByteReading) -> UnitBytes {
    UnitBytes { p, k, rd, exact: false }
}

/// **What this part has to show, of the bytes**: what is not named comes back, and copies land.
/// That a result fits the argument that it goes over is the finished module's.
#[verifier::opaque]
pub(crate) open spec fn bytes_shown(u: Lowered) -> bool {
    let b = any_floats(u.p, u.k, u.rd);
    b.all_fit_back() && b.rest_comes_back() && b.copies_land()
}

/// **And of the numbers**: no output that copies a port owes anything (`lemma_output_copied`).
#[verifier::opaque]
pub(crate) open spec fn copies_shown(u: Lowered) -> bool {
    forall|o: int|
        0 <= o < u.k.outputs.len() && copy_source(u.k, o) >= 0 ==> #[trigger] output_copied(u, o)
}

// ---------------------------------------------------------------- What is not named
/// **Result `g` keeps what the event does not name**: such an element was there, and is made as
/// the integer that it was. What the check of one result shows, whichever kind it is of.
#[verifier::opaque]
pub(crate) open spec fn result_rests(u: UnitBytes, g: int) -> bool {
    forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(g, x) && !#[trigger] u.is_named(args, m, g, x) ==> stays(
            u,
            args,
            m,
            g,
            x,
        )
}

/// Each result does, so all that no write view names comes back.
pub(crate) proof fn lemma_rest(u: UnitBytes)
    requires
        forall|g: int| 0 <= g < u.p.gives.len() ==> #[trigger] result_rests(u, g),
    ensures
        u.rest_comes_back(),
{
    assert forall|args: Args, m: Mem, g: int, x: int|
        u.starts(args, m) && u.has_element(g, x) && !#[trigger] u.is_named(
            args,
            m,
            g,
            x,
        ) implies u.p.gives[g].into is InPlace && (u.bytes_in(args, m, m, g, x) matches Some(b)
        ==> u.makes_bits(args, m, g, x, b)) by {
        assert(result_rests(u, g));
        reveal(result_rests);
        reveal(stays);
    }
    reveal(UnitBytes::rest_comes_back);
}

/// The rectangles have the block whole.
pub(crate) open spec fn has_whole(named: Seq<Named>, b: Block) -> bool {
    forall|x: int, y: int| #[trigger]
        b.has(x, y) ==> exists|n: int| 0 <= n < named.len() && #[trigger] named[n].has(x, y)
}

/// Of a result that is made of blocks, each is named whole or comes back whole.
pub(crate) proof fn lemma_result_rests(
    u: UnitBytes,
    g: int,
    wide: int,
    all: Seq<Block>,
    named: Seq<Named>,
)
    requires
        forall|x: int| #[trigger]
            u.has_element(g, x) ==> exists|n: int|
                0 <= n < all.len() && #[trigger] all[n].has(x / wide, x % wide),
        forall|n: int| 0 <= n < named.len() ==> may_write(u, g, wide, #[trigger] named[n]),
        forall|n: int|
            0 <= n < all.len() ==> has_whole(named, #[trigger] all[n]) || comes_back_whole(
                u,
                g,
                wide,
                all[n],
            ),
    ensures
        result_rests(u, g),
{
    assert forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(g, x) && !#[trigger] u.is_named(
            args,
            m,
            g,
            x,
        ) implies stays(u, args, m, g, x) by {
        let n = choose|n: int| 0 <= n < all.len() && #[trigger] all[n].has(x / wide, x % wide);
        if has_whole(named, all[n]) {
            let k = choose|k: int|
                0 <= k < named.len() && #[trigger] named[k].has(x / wide, x % wide);
            assert(may_write(u, g, wide, named[k]));
            reveal(may_write);
        } else {
            reveal(comes_back_whole);
        }
    }
    reveal(result_rests);
}

// ---------------------------------------------------------------- The pool
/// **A pool that comes back with the rows stored keeps all that the event does not name.**
proof fn lemma_pool_rests(u: UnitBytes, s: PoolStore)
    requires
        store_is(u.p, u.k, s) && rows_written(u.k, s.at) && leaves_rows(u.p, u.rd, u.k, s),
    ensures
        result_rests(u, s.result),
{
    reveal(store_is);
    assert forall|args: Args, m: Mem, x: int|
        u.starts(args, m) && u.has_element(s.result, x) && !#[trigger] u.is_named(
            args,
            m,
            s.result,
            x,
        ) implies stays(u, args, m, s.result, x) by {
        lemma_pool_comes_back(u, s, args, m, x);
        reveal(stays);
    }
    reveal(result_rests);
}

/// The contract's write views, as its data has them.
pub(crate) proof fn lemma_writes(c: ContractWire)
    requires
        c.events@.len() > 0,
    ensures
        read_contract(c).events[0].writes == read_views(c.events@[0].writes@),
{
    reveal(read_contract);
    reveal(read_event);
}

/// Whether result `left` is a pool of which all comes back that the event does not name.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn check_pool_rest(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0 && all_hold(of.2@, of.1.values()),
        asked.right() && *writes == asked.contract.events@[0].writes,
    ensures
        r is Ok ==> forall|u: UnitBytes, g: int|
            u.p == of.0.program() && u.k == read_contract(*asked.contract) && kernels_keep(
                of.2@,
                u.rd,
            ) && #[trigger] is_left(*of.0, of.1.kept_types(), launch_of(u.k), g, *left)
                ==> #[trigger] result_rests(u, g),
{
    let seen = find_pool(asked, of, writes, left)?;
    check_written(asked, &seen, writes, left.array.shape[0])?;
    proof {
        lemma_writes(*asked.contract);
        let k = read_contract(*asked.contract);
        let own = Ty { element: left.array.element, shape: left.array.shape@ };
        assert forall|u: UnitBytes, g: int|
            u.p == of.0.program() && u.k == k && kernels_keep(of.2@, u.rd) && #[trigger] is_left(
                *of.0,
                of.1.kept_types(),
                launch_of(u.k),
                g,
                *left,
            ) implies #[trigger] result_rests(u, g) by {
            let s = seen.store(of.2@, of.1.values(), *left, g);
            assert(s.at == seen.at(own) && is_of(seen.bytes, s.at));
            assert(rows_written(k, s.at));
            assert(leaves_rows(u.p, u.rd, u.k, s)) by {
                reveal(kernels_keep);
                reveal(pool_left);
                assert(of.2@[seen.note as int].asks(u.rd));
            }
            lemma_pool_rests(u, s);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- All of them together
/// **Each result keeps what the event does not name, and each copy lands: then this part has shown
/// what it has to**, of the bytes and of the numbers.
pub(crate) proof fn lemma_shown(u: Lowered, module: Module)
    requires
        module.right() && u.p == module.program(),
        forall|g: int|
            0 <= g < u.p.gives.len() ==> #[trigger] result_rests(any_floats(u.p, u.k, u.rd), g),
        forall|o: int|
            0 <= o < u.k.outputs.len() && #[trigger] copy_source(u.k, o) >= 0 ==> copy_source(
                u.k,
                o,
            ) < u.k.inputs.len() && copy_is_right(any_floats(u.p, u.k, u.rd), o) && copy_is_right(
                exact_bytes(u),
                o,
            ),
    ensures
        bytes_shown(u) && copies_shown(u),
{
    let (any, exact) = (any_floats(u.p, u.k, u.rd), exact_bytes(u));
    lemma_rest(any);
    lemma_finished_fits(any, module);
    assert(any.copies_land()) by {
        assert forall|o: int|
            0 <= o < any.k.outputs.len() && copy_source(any.k, o)
                >= 0 implies #[trigger] copy_lands(any, o) by {
            assert(copy_source(u.k, o) >= 0);
        }
        lemma_copies_land(any);
    }
    assert(exact.copies_land()) by {
        assert forall|o: int|
            0 <= o < exact.k.outputs.len() && copy_source(exact.k, o)
                >= 0 implies #[trigger] copy_lands(exact, o) by {
            assert(copy_source(u.k, o) >= 0);
        }
        lemma_copies_land(exact);
    }
    assert forall|o: int|
        0 <= o < u.k.outputs.len() && copy_source(u.k, o) >= 0 implies #[trigger] output_copied(
        u,
        o,
    ) by {
        let q = copy_source(u.k, o);
        assert(one_member(u.k.outputs[o].view, u.k.inputs[q]));
        assert(has_its_members(u, o, q)) by {
            reveal(one_member);
            reveal(has_its_members);
        }
    }
    reveal(bytes_shown);
    reveal(copies_shown);
}

/// **Whether everything of result `left` that the event does not name comes back as it was.**
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn check_rest(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>, &Vec<LoweringNote>),
    writes: &Vec<ViewWire>,
    left: &Left<'_>,
) -> (r: Result<(), No>)
    requires
        of.1.right() && of.1.it() == *of.0 && all_hold(of.2@, of.1.values()),
        asked.right() && *writes == asked.contract.events@[0].writes,
    ensures
        r is Ok ==> forall|u: UnitBytes, g: int|
            u.p == of.0.program() && u.k == read_contract(*asked.contract) && kernels_keep(
                of.2@,
                u.rd,
            ) && #[trigger] is_left(*of.0, of.1.kept_types(), launch_of(u.k), g, *left)
                ==> #[trigger] result_rests(u, g),
{
    // A store of rows is told by its note, whatever shape its pool has.
    if has_rows(of.2, left.value) {
        return row_rest::check_rows_rest(asked, of, writes, left);
    }
    // A pool is told by its shape: no array of rows has five dimensions.

    if left.array.shape.len() == 5 {
        return check_pool_rest(asked, of, writes, left);
    }
    // A store of states is told by its note.

    if is_state_store(of.2, left.value) {
        return check_states_rest(asked, of, writes, left);
    }
    proof {
        lemma_writes(*asked.contract);
    }
    check_columns((of.0, of.1), writes, left)
}

} // verus!
