//! **A store whose contract does not bound the pages** ([`a_store_without_a_bound_is_right`]): why
//! `program_right` of the model speaks of the arguments that a plan allows, and of no others.
//!
//! The pool is one array of two pages of four bytes. The contract says that the launch writes the
//! last of `pages` pages, and forgets to say that there are at most two. The program writes the
//! last page of its array, whatever the count: it does not look at it, as the storing attention of
//! the mesh looks at no bound.
//!
//! - With any count, the sentence is false of this program: with three pages the event may write
//!   the four bytes behind the array alone, and the program changed the ones before them.
//! - With the counts of a plan that has two pages it is true, though the contract says no bound.
//! - With those of a plan that also allows one page it stays false: the program writes past that
//!   pool.
#[cfg(verus_keep_ghost)]
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::declared::*;
#[cfg(verus_keep_ghost)]
use crate::small::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Where the last of `pages` pages begins: `4 * pages - 4`.
pub(crate) open spec fn last_page() -> Affine {
    Affine {
        linear: Linear {
            constant: -4,
            terms: seq![(4int, Var::Param(ParamId(0)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The four bytes of the last page, written.
pub(crate) open spec fn writes_last() -> View {
    at_origin(
        Seq::empty(),
        seq![Cell { buffer: BufferId(0), offset: last_page(), dtype: DType { width: 4 } }],
    )
}

/// The store's event. It asks no fact, so nothing bounds the count.
pub(crate) open spec fn stores_last() -> AtomicEvent {
    event(1, 1, seq![read(0, 0, 8)], seq![writes_last()])
}

/// The arguments of a launch with so many pages.
pub(crate) open spec fn with_pages(pages: int) -> Args {
    Args { ints: IMap::empty().insert(ParamId(0), pages), ..places() }
}

/// What the program does: bytes 4 to 7 alone may come back as others.
// verus-lint: allow(bytes): a file is named by its digest, as the model names it
pub(crate) open spec fn writes_the_arrays_last(file: Seq<u8>, ran: RanLists) -> bool {
    let (took, gave) = (ran.takes[0].arrays[0].bytes, ran.gives[0].arrays[0].bytes);
    file == seq![7u8] ==> gave.len() == took.len() && forall|k: int|
        0 <= k < took.len() && k < 4 ==> #[trigger] gave[k] == took[k]
}

/// A plan with the pool alone, that allows `least` to `most` pages.
pub(crate) open spec fn plan_of(least: int, most: int) -> Deployment {
    let frame = ArgFrame {
        params: IMap::empty().insert(ParamId(0), ParamRange { lo: least, hi: most }),
        allocs: IMap::empty().insert(
            AllocId(0),
            AllocFrame { device: chip(), tiles: seq![linear(8)] },
        ),
        buffers: IMap::empty().insert(
            BufferId(0),
            BufferFrame { alloc: AllocId(0), first: 0, count: 1 },
        ),
    };
    let plan = ExecutionPlan {
        units: Seq::empty(),
        streams: 1,
        sync: ISet::empty(),
        entry: Seq::empty(),
        exit: Seq::empty(),
        frame,
    };
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::empty(),
        plans: seq![plan],
        devices: Seq::empty(),
    }
}

/// The event may write the last page, by the count of the launch.
proof fn lemma_last(m: Mem, args: Args)
    requires
        args.base.contains_key(BufferId(0)) && args.ints.contains_key(ParamId(0)),
    ensures
        views_write_bytes(m, args, stores_last().writes) == byte_range(
            addr_plus(args.base[BufferId(0)], 4 * args.ints[ParamId(0)] - 4),
            4,
        ),
{
    let v = writes_last();
    let at = 4 * args.ints[ParamId(0)] - 4;
    let bytes = byte_range(addr_plus(args.base[BufferId(0)], at), 4);
    lemma_one_write(m, args, v);
    assert(eval_affine(m, args, origin(), last_page()) == Some(at)) by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        assert(last_page().linear.terms[0] == (4int, Var::Param(ParamId(0))));
    }
    assert(cell_bytes(m, args, origin(), v.write_units[0]) == bytes);
    assert forall|x: Addr| view_write_bytes(m, args, v).contains(x) <==> bytes.contains(x) by {
        if view_write_bytes(m, args, v).contains(x) {
            let pt = choose|pt: Point| #[trigger]
                point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
            assert(pt =~= origin());
        }
        if bytes.contains(x) {
            assert(point_ok(m, args, v, origin()));
            assert(cells_bytes(m, args, origin(), v.write_units).contains(x));
        }
    }
    assert(view_write_bytes(m, args, v) =~= bytes);
}

/// One run with two pages keeps to the event, wherever the pool lies.
proof fn lemma_keeps_two(ran: RanLists, args: Args, laid: Seq<Laid>, on: LaunchAt, l: LaunchNote)
    requires
        writes_the_arrays_last(stores_page_1().file, ran),
        args.ints.contains_key(ParamId(0)) && args.ints[ParamId(0)] == 2,
        on.m == mem_of(laid),
        receives(stores_last(), args, on),
        lies_right(stores_page_1(), on, l, ran),
    ensures
        program_ok(stores_last(), args, run_of_launch(stores_page_1(), laid, l)),
{
    let (p, e) = (stores_page_1(), stores_last());
    let run = run_of_launch(p, laid, l);
    let m0 = mem_of(run.before);
    lemma_table(ran, on, l);
    lemma_constant(on.m, args, Seq::empty(), 0);
    let slot = ArgSlot::Ptr { buffer: BufferId(0), offset: constant(0) };
    assert(e.launches[0].slots[0] == slot);
    reveal(received);
    assert(on.sent.words[0] == SlotWord::Ptr(Some(l.takes[0].at.addr())));
    assert(args.base.contains_key(BufferId(0)));
    assert(args.base[BufferId(0)] == l.takes[0].at.addr());
    lemma_last(m0, args);
    let writes = views_write_bytes(m0, args, e.writes);
    let (took, back) = (l.takes[0], l.gives[0]);
    assert(run.before[laid.len() as int] == took);
    assert(result_keeps(run.before, run.gives[0], writes)) by {
        reveal(result_keeps);
        assert forall|x: Addr| #[trigger] covers(back, x) && !writes.contains(x) implies byte_at(
            back,
            x,
        ) == byte_at(took, x) by {
            let k = x.offset - took.at.base;
            assert(k < 4);
            assert(back.bytes[k] == took.bytes[k]);
        }
    }
    reveal(program_ok);
}

/// A run with one page, or with three, that changed byte 4 breaks the event: it may write bytes 0
/// to 3 alone, or the four behind the array.
proof fn lemma_breaks(pages: int, allowed: spec_fn(Args) -> bool)
    requires
        pages == 1 || pages == 3,
        allowed(with_pages(pages)),
    ensures
        !program_right(
            stores_page_1(),
            stores_last(),
            allowed,
            |file: Seq<u8>, ran: RanLists| writes_the_arrays_last(file, ran),
        ),
{
    let (p, e, args) = (stores_page_1(), stores_last(), with_pages(pages));
    let does = |file: Seq<u8>, ran: RanLists| writes_the_arrays_last(file, ran);
    lemma_wrong_lies();
    let l = e.launches[0];
    assert(received(l, args, wrong_on().m) == wrong_on().sent.words) by {
        lemma_wrong_words();
        lemma_constant(wrong_on().m, args, Seq::empty(), 0);
        assert(l.slots.len() == 1 && l.slots[0] == (ArgSlot::Ptr {
            buffer: BufferId(0),
            offset: constant(0),
        }));
        reveal(received);
        assert(args.base[BufferId(0)] == byte(0));
        assert(received(l, args, wrong_on().m) =~= seq![SlotWord::Ptr(Some(byte(0)))]);
    }
    assert(receives(e, args, wrong_on()));
    assert(does(p.file, wrote_page_2()));
    let run = run_of_launch(p, seq![kept()], wrong_note());
    let m0 = mem_of(run.before);
    lemma_last(m0, args);
    assert(!program_ok(e, args, run)) by {
        assert(p.in_place[0] == Some(0int));
        assert(run.before[1] == kept() && run.gives[0].from == ResultFrom::InPlace(1));
        assert(covers(run.gives[0].array, byte(4)));
        assert(!result_keeps(run.before, run.gives[0], byte_range(byte(4 * pages - 4), 4))) by {
            reveal(result_keeps);
        }
        reveal(program_ok);
    }
    reveal(program_right);
}

/// So many pages fit the plan that allows them.
proof fn lemma_fits(least: int, most: int, pages: int)
    requires
        least <= pages <= most,
    ensures
        args_ok(plan_of(least, most), 0, with_pages(pages)),
{
    let (f, args) = (plan_of(least, most).plans[0].frame, with_pages(pages));
    let tiles = f.allocs[AllocId(0)].tiles;
    assert(eval_linear(args, Seq::empty(), tiles[0]) == Some(8int)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    reveal_with_fuel(tile_offset, 2);
    assert(buffer_span(args, f, f.buffers[BufferId(0)]) == Some((0int, 8int)));
}

/// **A store without a bound on its pages, both ways.** For any arguments the sentence is false of
/// it. For those of a plan with two pages it is true, with no line of the contract. For those of a
/// plan that also allows one page it stays false, since there the program writes past the pool.
pub(crate) proof fn a_store_without_a_bound_is_right()
    ensures
        ({
            let does = |file: Seq<u8>, ran: RanLists| writes_the_arrays_last(file, ran);
            let (p, e) = (stores_page_1(), stores_last());
            &&& !program_right(p, e, any_args(), does)
            &&& program_right(p, e, allowed_by(plan_of(2, 2), 0), does)
            &&& !program_right(p, e, allowed_by(plan_of(1, 2), 0), does)
        }),
{
    let does = |file: Seq<u8>, ran: RanLists| writes_the_arrays_last(file, ran);
    let (p, e, allowed) = (stores_page_1(), stores_last(), allowed_by(plan_of(2, 2), 0));
    lemma_breaks(3, any_args());
    lemma_fits(1, 2, 1);
    lemma_breaks(1, allowed_by(plan_of(1, 2), 0));
    assert(program_right(p, e, allowed, does)) by {
        reveal(program_right);
        assert forall|ran: RanLists, args: Args, laid: Seq<Laid>, on: LaunchAt, l: LaunchNote|
            allowed(args) && does(p.file, ran) && on.m == mem_of(laid) && #[trigger] receives(
                e,
                args,
                on,
            ) && #[trigger] lies_right(p, on, l, ran) implies #[trigger] program_ok(
            e,
            args,
            run_of_launch(p, laid, l),
        ) by {
            let f = plan_of(2, 2).plans[0].frame;
            assert(f.params.contains_key(ParamId(0)));
            lemma_keeps_two(ran, args, laid, on, l);
        }
    }
}

} // verus!
