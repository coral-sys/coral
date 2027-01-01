//! **An element that no array has is not known** (`meaning::border::has_place`), so a program that
//! gives one back meets no contract that says something of it.
//!
//! Memory has bytes behind an array, and what a chip was given has none. A meaning that read the
//! memory there would promise what no chip can keep. Two programs hand a pool back in place and
//! read one element outside it:
//! - of a pool of one element, the element behind it. The contract's facts name that byte, so by
//!   the memory the program would be right.
//! - of a pool of two rows of two, element `[0, 2]`. It is out in one dimension and flattens onto
//!   `[1, 0]`, the very element that has to come back.
#[cfg(verus_keep_ghost)]
use super::wrong::here;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::array_places::{lemma_index_of, lemma_place_of};
#[cfg(verus_keep_ghost)]
use crate::proofs::indices::lemma_two;
use vstd::prelude::*;

verus! {

/// A pool of bytes, of `rows` rows of `length`.
spec fn pool(rows: u64, length: u64) -> Ty {
    Ty { element: Element::U8, shape: seq![rows, length] }
}

/// The program on one chip that gives its pool back in place, with the element at `from` where the
/// one at `at` was.
spec fn puts(ty: Ty, at: HloIndex, from: HloIndex) -> Program {
    let array = Array { ty, place: ChipPlace::On(0) };
    let out: HloMeaning = |w: RunStart|
        made(
            w,
            ty,
            |c: int, i: HloIndex|
                (w.inputs[0])(
                    c,
                    if i == at {
                        from
                    } else {
                        i
                    },
                ),
        );
    Program {
        chips: 1,
        takes: seq![ProgramTaken { array, slot: 0 }],
        outputs: seq![out],
        gives: seq![ProgramGiven { array, into: ResultPlace::InPlace(0) }],
    }
}

/// A unit that may write the first byte of its pool, with these facts before and after.
spec fn first_byte_written(before: Seq<MemAssert>, after: Seq<MemAssert>) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                int_pre: before,
                int_post: after,
                ..event_with(seq![spot(0)], seq![spot(0)])
            },
        ],
        items: just_term(1),
        inputs: Seq::empty(),
        body: Seq::empty(),
        outputs: Seq::empty(),
    }
}

/// Memory with the byte `b` everywhere.
spec fn filled_with(b: u8) -> Mem {
    Mem { bytes: IMap::new(|a: Addr| true, |a: Addr| b) }
}

/// The same with the byte `z` at place `n` of the pool.
spec fn but_at(b: u8, n: int, z: u8) -> Mem {
    let there = addr_plus(here().base[BufferId(0)], n);
    Mem {
        bytes: IMap::new(
            |a: Addr| true,
            |a: Addr|
                if a == there {
                    z
                } else {
                    b
                },
        ),
    }
}

/// Where the arrays of such a program lie.
proof fn lemma_places(ty: Ty, at: HloIndex, from: HloIndex, k: KernelContract, m: Mem)
    requires
        launch_of(k) == small_launch(),
    ensures
        ({
            let (p, l, base) = (puts(ty, at, from), small_launch(), here().base[BufferId(0)]);
            &&& taken_at(p, l, here(), m, 0) == Some(base) && given_at(p, l, here(), m, 0) == Some(
                base,
            )
            &&& those_on(taken_arrays(p), 0) == seq![0int]
            &&& those_on(given_arrays(p), 0) == seq![0int]
            &&& taken_arrays(p)[0].ty == ty && placed(p, k, here(), m)
        }),
{
    let p = puts(ty, at, from);
    lemma_pointers(m, here(), 0);
    assert(buffer(0) == BufferId(0));
    reveal_with_fuel(those_on, 2);
    assert(taken_arrays(p).drop_last() =~= Seq::<Array>::empty());
    assert(given_arrays(p).drop_last() =~= Seq::<Array>::empty());
    assert(those_on(taken_arrays(p), 0) =~= seq![0int]);
    assert(those_on(given_arrays(p), 0) =~= seq![0int]);
    reveal(placed);
}

/// **Whatever the chip leaves at `at` is a run of such a program**, if `from` is no index of the
/// pool.
proof fn lemma_any_byte(
    ty: Ty,
    (at, from): (HloIndex, HloIndex),
    k: KernelContract,
    (b, z): (u8, u8),
)
    requires
        launch_of(k) == small_launch(),
        ty.element is U8,
        inside(ty.shape, at) && !inside(ty.shape, from),
    ensures
        ran(
            puts(ty, at, from),
            small_reading(),
            launch_of(k),
            here(),
            filled_with(b),
            but_at(b, flat(ty.shape, at), z),
            false,
        ),
{
    let (p, l, rd, args) = (puts(ty, at, from), small_launch(), small_reading(), here());
    let (n, base) = (flat(ty.shape, at), args.base[BufferId(0)]);
    let (m0, m1) = (filled_with(b), but_at(b, n, z));
    let w = world(p, rd, l, args, m0, false, as_they_are());
    lemma_places(ty, at, from, k, m0);
    lemma_place_of(ty.shape, at);
    assert(given_bytes(p, l, args, m0) =~= byte_range(base, volume(ty.shape) as nat)) by {
        reveal(given_bytes);
        assert(given_at(p, l, args, m0, 0) is Some);
    }
    assert(same_outside(m0, m1, given_bytes(p, l, args, m0)));
    assert forall|g: int, x: int|
        0 <= g < p.gives.len() && 0 <= x < volume(p.gives[g].array.ty.shape) implies {
        let bytes = #[trigger] element_bytes(
            m1,
            given_at(p, l, args, m0, g)->0,
            p.gives[g].array.ty.element,
            x,
        );
        bytes is Some && exists|by: (int, int, HloIndex)| #[trigger]
            left_by(p, w, rd, g, x, bytes->0, by)
    } by {
        let i = unflat(ty.shape, x);
        lemma_index_of(ty.shape, x);
        let there = element_bytes(m1, base, Element::U8, x)->0;
        assert(addr_plus(addr_plus(base, x * 1), 0) == addr_plus(base, x));
        assert(there =~= seq![
            if x == n {
                z
            } else {
                b
            },
        ]);
        assert(holds_element(rd, Element::U8, (p.outputs[0](w).at)(0, i), there)) by {
            reveal(world);
            if i != at {
                let was = element_bytes(m0, base, Element::U8, x)->0;
                assert(was =~= seq![b]);
                assert(x != n);
                assert(was == there);
                reveal_with_fuel(little_endian, 2);
                assert(seq![b].drop_first() =~= Seq::<u8>::empty());
            }
        }
        assert(left_by(p, w, rd, 0, x, there, (0, 0, i))) by {
            reveal(left_by);
        }
    }
    reveal(ran_by);
    lemma_as_they_are();
    assert(ran_by(p, rd, l, args, (m0, m1), false, as_they_are()));
    reveal(ran);
}

/// The byte at place `n` of the pool, less `least`.
spec fn byte_less(n: int, least: int) -> Affine {
    Affine {
        linear: just(-least),
        words: seq![(1int, Word { buffer: BufferId(0), index: just(n), kind: WordKind::U8 })],
    }
}

/// The byte at place `n` of the pool is `least` or more.
spec fn byte_at_least(n: int, least: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: byte_less(n, least),
    }
}

/// The value of that term, where the byte has one.
proof fn lemma_byte_less(m: Mem, pt: Point, n: int, least: int)
    requires
        m.bytes.contains_key(addr_plus(here().base[BufferId(0)], n)),
    ensures
        eval_affine(m, here(), pt, byte_less(n, least)) == Some(
            m.bytes[addr_plus(here().base[BufferId(0)], n)] - least,
        ),
{
    let (args, y) = (here(), addr_plus(here().base[BufferId(0)], n));
    let ws = byte_less(n, least).words;
    lemma_just(m, args, pt, n);
    lemma_just(m, args, pt, -least);
    assert(read_bytes(m, y, 1)->0 =~= seq![m.bytes[y]]) by {
        assert(addr_plus(y, 0) == y);
    }
    assert(ws.len() == 1);
    assert(word_value(m, args, pt, ws[0].1) == Some(m.bytes[y] as int));
    reveal_with_fuel(sum_words, 2);
}

/// What the fact says, where the byte has a value.
proof fn lemma_byte_at_least(m: Mem, n: int, least: int)
    requires
        m.bytes.contains_key(addr_plus(here().base[BufferId(0)], n)),
    ensures
        ints_hold(seq![byte_at_least(n, least)], m, here()) <==> m.bytes[addr_plus(
            here().base[BufferId(0)],
            n,
        )] >= least,
{
    let args = here();
    let v = m.bytes[addr_plus(args.base[BufferId(0)], n)] - least;
    let a = byte_at_least(n, least);
    let pt: Point = Seq::empty();
    assert forall|p: Point| #[trigger] eval_affine(m, args, p, byte_less(n, least)) == Some(v) by {
        lemma_byte_less(m, p, n, least);
    }
    assert(a->AllHold_conclusion == byte_less(n, least));
    assert(in_box(args, pt, a->AllHold_rank, a->AllHold_bounds));
    assert(guards_hold(m, args, pt, a->AllHold_guards));
    assert(eval_affine(m, args, pt, byte_less(n, least)) == Some(v));
    let there = holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty());
    if there {
        assert(v >= 0);
    }
    if v >= 0 {
        assert forall|p: Point| #[trigger]
            in_box(args, p, a->AllHold_rank, a->AllHold_bounds) implies guards_defined(
            m,
            args,
            p,
            a->AllHold_guards,
        ) && (guards_hold(m, args, p, a->AllHold_guards) ==> match eval_affine(
            m,
            args,
            p,
            a->AllHold_conclusion,
        ) {
            Some(x) => x >= 0,
            None => false,
        }) by {
            assert(eval_affine(m, args, p, byte_less(n, least)) == Some(v));
        }
        assert(there);
    }
    let facts = seq![a];
    assert(facts.len() == 1 && facts[0] == a);
}

/// Such a program is launched over memory that is filled, if the contract's facts hold there.
proof fn lemma_launched(ty: Ty, at: HloIndex, from: HloIndex, k: KernelContract, b: u8)
    requires
        launch_of(k) == small_launch(),
        ints_hold(k.events[0].int_pre, filled_with(b), here()),
    ensures
        launched(puts(ty, at, from), k, here(), filled_with(b)),
{
    lemma_places(ty, at, from, k, filled_with(b));
    reveal(filled);
}

/// A run of it would keep to the contract's event, if the program met the byte half.
proof fn lemma_would_keep(p: Program, k: KernelContract, (m0, m1): (Mem, Mem))
    requires
        one_launch(k),
        bytes_right(p, k, small_reading()),
        launched(p, k, here(), m0),
        ran(p, small_reading(), launch_of(k), here(), m0, m1, false),
    ensures
        event_ok(k.events[0], here(), execution_of(p, k, here(), m0, m1)),
{
    let ev = unit_of(p, k, here(), m0, m1, IMap::empty());
    assert(meets_frame(k, small_reading().codecs, ev)) by {
        reveal(bytes_right);
    }
    reveal(meets_frame);
    assert(ev.events[0] == execution_of(p, k, here(), m0, m1));
}

/// The program that gives back the element behind its pool of one.
#[verifier::opaque]
spec fn reads_behind() -> Program {
    puts(pool(1, 1), seq![0int, 0int], seq![0int, 1int])
}

/// Its contract: before the launch the byte behind the pool is 7 or more, and after it the pool's
/// own shall be. By the memory alone the program would be right.
#[verifier::opaque]
spec fn asks_behind() -> KernelContract {
    first_byte_written(seq![byte_at_least(1, 7)], seq![byte_at_least(0, 7)])
}

/// It is launched over memory of sevens, and may leave a 0.
proof fn lemma_behind_ran()
    ensures
        one_launch(asks_behind()),
        launched(reads_behind(), asks_behind(), here(), filled_with(7)),
        ran(
            reads_behind(),
            small_reading(),
            launch_of(asks_behind()),
            here(),
            filled_with(7),
            but_at(7, 0, 0),
            false,
        ),
{
    let (ty, at, from) = (pool(1, 1), seq![0int, 0int], seq![0int, 1int]);
    reveal(reads_behind);
    reveal(asks_behind);
    lemma_two(1, 1, 0, 0);
    assert(inside(ty.shape, at) && !inside(ty.shape, from)) by {
        reveal(inside);
        assert(from[1] == 1 && ty.shape[1] == 1);
    }
    lemma_byte_at_least(filled_with(7), 1, 7);
    lemma_launched(ty, at, from, asks_behind(), 7);
    lemma_any_byte(ty, (at, from), asks_behind(), (7, 0));
}

/// The 0 is not what the contract asks afterwards.
proof fn lemma_behind_left()
    ensures
        !ints_hold(asks_behind().events[0].int_post, but_at(7, 0, 0), here()),
{
    reveal(asks_behind);
    lemma_byte_at_least(but_at(7, 0, 0), 0, 7);
}

/// A run of a program that meets the byte half leaves the facts that the contract names.
proof fn lemma_would_leave(p: Program, k: KernelContract, m: (Mem, Mem))
    requires
        one_launch(k),
        bytes_right(p, k, small_reading()),
        launched(p, k, here(), m.0),
        ran(p, small_reading(), launch_of(k), here(), m.0, m.1, false),
    ensures
        ints_hold(k.events[0].int_post, m.1, here()),
{
    lemma_would_keep(p, k, m);
}

/// **The element behind a pool of one is not known**, though the contract's facts name its byte. So
/// the program that gives it back meets no contract that rests on it.
proof fn the_element_behind_the_array_is_refused()
    ensures
        !bytes_right(reads_behind(), asks_behind(), small_reading()),
{
    lemma_behind_ran();
    lemma_behind_left();
    if bytes_right(reads_behind(), asks_behind(), small_reading()) {
        lemma_would_leave(reads_behind(), asks_behind(), (filled_with(7), but_at(7, 0, 0)));
    }
}

/// **An index that is out in one dimension is not known, though it flattens onto an element that
/// the array has**: `[0, 2]` of two rows of two would be `[1, 0]`, which has to come back.
proof fn an_index_that_flattens_onto_another_is_refused()
    ensures
        !bytes_right(
            puts(pool(2, 2), seq![1int, 0int], seq![0int, 2int]),
            first_byte_written(Seq::empty(), Seq::empty()),
            small_reading(),
        ),
{
    let (ty, at, from) = (pool(2, 2), seq![1int, 0int], seq![0int, 2int]);
    let k = first_byte_written(Seq::empty(), Seq::empty());
    let (p, rd, args) = (puts(ty, at, from), small_reading(), here());
    let next = addr_plus(args.base[BufferId(0)], 2);
    let (m0, m1) = (filled_with(5), but_at(5, 2, 7));
    lemma_two(2, 2, 1, 0);
    assert(inside(ty.shape, at) && !inside(ty.shape, from)) by {
        reveal(inside);
        assert(from[1] == 2 && ty.shape[1] == 2);
    }
    lemma_launched(ty, at, from, k, 5);
    lemma_any_byte(ty, (at, from), k, (5, 7));
    if bytes_right(p, k, rd) {
        lemma_would_keep(p, k, (m0, m1));
        lemma_may_store(m0, args, 0);
        assert(execution_of(p, k, args, m0, m1).stores.complement().contains(next));
        assert(m0.bytes[next] == m1.bytes[next]);
        assert(false);
    }
}

} // verus!
