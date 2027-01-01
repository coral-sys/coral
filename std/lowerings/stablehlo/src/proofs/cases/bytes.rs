//! **The byte half refuses a write outside the contract, and a copy that travels as floats**
//! (`meaning::unit::bytes_right`). A copy of the same byte as an integer is accepted, for every
//! memory and arguments, and so is a pool that comes back in place with a row written.
#[cfg(verus_keep_ghost)]
use super::wrong::{here, input, lemma_one_element};
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
#[cfg(verus_keep_ghost)]
use crate::proofs::{bytes::*, compose::*, copies::*};
use vstd::prelude::*;

verus! {

/// A unit without an operator: it reads buffer 0 and may write the first byte of buffer `to`. With
/// `copies` that byte is to be buffer 0's.
spec fn plain_unit(to: nat, copies: bool) -> KernelContract {
    KernelContract {
        events: seq![event_with(seq![spot(0)], seq![spot(to)])],
        items: just_term(1),
        inputs: seq![spot_port(0)],
        body: Seq::empty(),
        outputs: if copies {
            seq![left_at(to, Operand::Input(0))]
        } else {
            Seq::empty()
        },
    }
}

/// A program on one chip that takes an array of type `ty` at buffer 0 and leaves `out`, of the same
/// type, where `into` says.
spec fn plain_program(ty: Ty, out: HloMeaning, into: ResultPlace) -> Program {
    let array = Array { ty, place: ChipPlace::On(0) };
    Program {
        chips: 1,
        takes: seq![ProgramTaken { array, slot: 0 }],
        outputs: seq![out],
        gives: seq![ProgramGiven { array, into }],
    }
}

/// Where the arrays of such a program lie.
proof fn lemma_plain_places(
    ty: Ty,
    out: HloMeaning,
    into: ResultPlace,
    k: KernelContract,
    args: Args,
    m: Mem,
)
    requires
        launch_of(k) == small_launch(),
        into == ResultPlace::InPlace(0) || into == ResultPlace::Fresh(2),
    ensures
        ({
            let (p, l) = (plain_program(ty, out, into), launch_of(k));
            let to = if into == ResultPlace::InPlace(0) {
                0nat
            } else {
                2nat
            };
            &&& taken_at(p, l, args, m, 0) == (if args.base.contains_key(BufferId(0)) {
                Some(args.base[BufferId(0)])
            } else {
                None
            })
            &&& given_at(p, l, args, m, 0) == (if args.base.contains_key(BufferId(to)) {
                Some(args.base[BufferId(to)])
            } else {
                None
            })
            &&& those_on(taken_arrays(p), 0) == seq![0int]
            &&& those_on(given_arrays(p), 0) == seq![0int]
        }),
{
    let (p, l) = (plain_program(ty, out, into), launch_of(k));
    lemma_pointers(m, args, 0);
    lemma_pointers(m, args, 2);
    assert(buffer(0) == BufferId(0nat) && buffer(2) == BufferId(2nat));
    reveal_with_fuel(those_on, 2);
    assert(taken_arrays(p).drop_last() =~= Seq::<Array>::empty());
    assert(given_arrays(p).drop_last() =~= Seq::<Array>::empty());
    assert(those_on(taken_arrays(p), 0) =~= seq![0int]);
    assert(those_on(given_arrays(p), 0) =~= seq![0int]);
}

// ---------------------------------------------------------------- One byte of a unit
/// An element of one byte at the first byte of buffer `b` is one that the unit may write, if it
/// writes there.
proof fn lemma_spot_named(u: UnitBytes, args: Args, m0: Mem, g: int, x: int, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
        u.k.events[0].writes == seq![spot(b)],
        width(u.element(g)) == 1,
        u.at(args, m0, g, x) == args.base[BufferId(b)],
    ensures
        u.is_named(args, m0, g, x),
{
    let base = args.base[BufferId(b)];
    lemma_may_store(m0, args, b);
    reveal(UnitBytes::is_named);
    assert(addr_plus(base, 0) == base);
    assert forall|j: int| 0 <= j < width(u.element(g)) implies views_write_bytes(
        m0,
        args,
        u.k.events[0].writes,
    ).contains(#[trigger] addr_plus(u.at(args, m0, g, x), j)) by {
        assert(j == 0);
    }
}

/// The one element of a `spot`'s port stands at the point, and is the byte there.
proof fn lemma_spot_read(m: Mem, args: Args, b: nat)
    requires
        args.base.contains_key(BufferId(b)),
    ensures
        elem_point(m, args, spot(b), 0, 0, 0) == Some(the_point()),
        cell_value(m, args, the_point(), spot(b).cells[0]) == read_bytes(
            m,
            args.base[BufferId(b)],
            1,
        ),
{
    lemma_spot_points(m, args, b);
    lemma_spot_cell(m, args, b);
    assert(spot(b).rank == 3) by {
        lemma_spot_parts(b);
    }
    assert(point_ok(m, args, spot(b), seq![0, 0, 0]));
    reveal(elem_point);
    reveal_with_fuel(first_point, 1);
}

/// A byte that the unit copies from buffer `from`, its first port, to buffer `to`, its first
/// output, lands there, if the program makes the integer that it is.
proof fn lemma_spot_lands(u: UnitBytes, r: ByteLaunch, g: int, x: int, from: nat, to: nat)
    requires
        r.args.base.contains_key(BufferId(from)) && r.args.base.contains_key(BufferId(to)),
        u.k.inputs[0] == spot_port(from) && u.k.outputs[0].view == spot(to),
        u.has_element(g, x),
        width(u.element(g)) == 1,
        u.at(r.args, r.m0, g, x) == r.args.base[BufferId(to)],
        read_bytes(r.m0, r.args.base[BufferId(from)], 1) matches Some(b) ==> u.makes_bits(
            r.args,
            r.m0,
            g,
            x,
            b,
        ),
    ensures
        u.lands_at(r, 0, 0, the_point(), g, x),
{
    lemma_spot_read(r.m0, r.args, from);
    lemma_spot_cell(r.m1, r.args, to);
    lemma_spot_parts(from);
    lemma_spot_parts(to);
    lemma_just(r.m0, r.args, the_point(), 0);
    reveal(UnitBytes::lands_at);
}

// ---------------------------------------------------------------- A copy
/// One byte, as an integer.
spec fn one_byte() -> Ty {
    Ty { element: Element::U8, shape: seq![1u64, 1u64] }
}

/// What the program hands on, as it was given.
spec fn handed_on(ty: Ty) -> HloMeaning {
    |w: RunStart| made(w, ty, w.inputs[0])
}

/// The copy, for the byte half, in either of the two runs.
spec fn copied(exact: bool) -> UnitBytes {
    UnitBytes {
        p: plain_program(one_byte(), handed_on(one_byte()), ResultPlace::Fresh(2)),
        k: plain_unit(2, true),
        rd: small_reading(),
        exact,
    }
}

/// The copy's one element, and where it stands.
proof fn lemma_copy_places(exact: bool, args: Args, m0: Mem)
    requires
        copied(exact).starts(args, m0),
    ensures
        args.base.contains_key(BufferId(0)) && args.base.contains_key(BufferId(2)),
        forall|g: int, x: int| #[trigger] copied(exact).has_element(g, x) <==> g == 0 && x == 0,
        copied(exact).element(0) == Element::U8,
        copied(exact).at(args, m0, 0, 0) == args.base[BufferId(2)],
{
    let (u, into) = (copied(exact), ResultPlace::Fresh(2));
    let l = launch_of(u.k);
    lemma_plain_places(one_byte(), handed_on(one_byte()), into, u.k, args, m0);
    lemma_one_element();
    assert(taken_at(u.p, l, args, m0, 0) is Some && given_at(u.p, l, args, m0, 0) is Some) by {
        reveal(UnitBytes::starts);
        reveal(placed);
    }
    let base = args.base[BufferId(2)];
    assert(addr_plus(base, 0) == base);
}

/// The program makes the integer that the argument's byte is.
proof fn lemma_copy_made(exact: bool, args: Args, m0: Mem, b: Seq<u8>)
    requires
        copied(exact).starts(args, m0),
        read_bytes(m0, args.base[BufferId(0)], 1) == Some(b),
    ensures
        copied(exact).makes_bits(args, m0, 0, 0, b),
{
    let (u, into) = (copied(exact), ResultPlace::Fresh(2));
    lemma_copy_places(exact, args, m0);
    lemma_plain_places(one_byte(), handed_on(one_byte()), into, u.k, args, m0);
    lemma_one_element();
    reveal(UnitBytes::makes_bits);
    reveal_with_fuel(little_endian, 2);
    assert(b.drop_first() =~= Seq::<u8>::empty());
    assert forall|by: (int, int, HloIndex), own: RunsOwn| #[trigger]
        u.stands_at(0, 0, by) && #[trigger] is_own(own) implies (u.p.outputs[by.1](
        u.start(args, m0, own),
    ).at)(by.0, by.2) == element_of(u.rd, Element::U8, b) by {
        reveal(UnitBytes::stands_at);
        reveal(inside);
        reveal(world);
        assert(by.2 =~= seq![0int, 0int]);
        assert(addr_plus(args.base[BufferId(0)], 0) == args.base[BufferId(0)]);
    }
}

/// A unit whose one output copies its first port to a `spot` copies at the one point.
proof fn lemma_one_copy(u: UnitBytes, r: ByteLaunch, o: int, q: int, pt: Point, to: nat)
    requires
        u.k.outputs.len() == 1 && u.k.outputs[0] == left_at(to, Operand::Input(0)),
        u.copies(r, o, q, pt),
    ensures
        o == 0 && q == 0 && pt == the_point(),
{
    reveal(UnitBytes::copies);
    assert(0 <= o < u.k.outputs.len() && q == copy_source(u.k, o) && point_ok(
        r.m1,
        r.args,
        u.k.outputs[o].view,
        pt,
    ));
    lemma_only_point(r.m1, r.args, to, pt);
}

/// A `spot` has the one point.
proof fn lemma_only_point(m: Mem, args: Args, b: nat, pt: Point)
    requires
        point_ok(m, args, spot(b), pt),
    ensures
        pt == the_point(),
{
    lemma_spot_points(m, args, b);
}

/// The member of a `spot`'s port has one element.
proof fn lemma_spot_len(args: Args, b: nat)
    ensures
        member_len(args, spot(b), 0, 0) == 1,
{
    let m = Mem { bytes: IMap::empty() };
    lemma_spot_parts(b);
    lemma_just(m, args, seq![0int, 0int], 1);
}

/// The copy's one element lands.
proof fn lemma_copy_lands(exact: bool, r: ByteLaunch)
    requires
        copied(exact).happened(r),
    ensures
        copied(exact).lands_at(r, 0, 0, the_point(), 0, 0),
{
    let u = copied(exact);
    assert(u.starts(r.args, r.m0)) by {
        reveal(UnitBytes::happened);
    }
    lemma_copy_places(exact, r.args, r.m0);
    if let Some(b) = read_bytes(r.m0, r.args.base[BufferId(0)], 1) {
        lemma_copy_made(exact, r.args, r.m0, b);
    }
    assert(u.k.inputs[0] == spot_port(0) && u.k.outputs[0] == left_at(2, Operand::Input(0)));
    lemma_spot_lands(u, r, 0, 0, 0, 2);
}

/// An element that the unit copies is that one.
proof fn lemma_copied_lands(exact: bool, r: ByteLaunch, o: int, q: int, pt: Point)
    requires
        copied(exact).happened(r),
        copied(exact).copies(r, o, q, pt),
    ensures
        0 <= pt[2] < member_len(r.args, copied(exact).k.inputs[q].view, pt[0], pt[1]),
        copied(exact).lands_at(r, o, q, pt, 0, 0),
{
    reveal(UnitBytes::copies);
    let u = copied(exact);
    assert(u.k.inputs[0] == spot_port(0) && u.k.outputs.len() == 1 && u.k.outputs[0] == left_at(
        2,
        Operand::Input(0),
    ));
    lemma_one_copy(u, r, o, q, pt, 2);
    lemma_spot_len(r.args, 0);
    lemma_copy_lands(exact, r);
}

/// All that the unit copies lands.
proof fn lemma_copies_land(exact: bool)
    ensures
        copied(exact).copies_land(),
{
    reveal(UnitBytes::copies);
    let u = copied(exact);
    assert forall|r: ByteLaunch, o: int, q: int, pt: Point|
        u.happened(r) && #[trigger] u.copies(r, o, q, pt) implies 0 <= pt[2] < member_len(
        r.args,
        u.k.inputs[q].view,
        pt[0],
        pt[1],
    ) && exists|g: int, x: int| #[trigger] u.lands_at(r, o, q, pt, g, x) by {
        lemma_copied_lands(exact, r, o, q, pt);
    }
    reveal(UnitBytes::copies_land);
}

/// All that the copy writes the unit may write.
proof fn lemma_copy_named(exact: bool)
    ensures
        copied(exact).rest_comes_back(),
{
    let u = copied(exact);
    assert forall|args: Args, m0: Mem, g: int, x: int|
        u.starts(args, m0) && u.has_element(g, x) implies #[trigger] u.is_named(args, m0, g, x) by {
        lemma_copy_places(exact, args, m0);
        lemma_spot_named(u, args, m0, 0, 0, 2);
    }
    lemma_all_named(u);
}

/// **A copy as an integer is exact**, whatever the byte is and whatever number it stands for.
proof fn a_copy_as_an_integer_is_exact()
    ensures
        bytes_right(
            plain_program(one_byte(), handed_on(one_byte()), ResultPlace::Fresh(2)),
            plain_unit(2, true),
            small_reading(),
        ),
{
    let u = copied(false);
    assert(u.all_fit_back()) by {
        reveal(UnitBytes::all_fit_back);
    }
    lemma_copy_named(false);
    lemma_copies_land(false);
    lemma_no_ints(u);
    theorem_bytes(u);
}

/// The copy as a whole unit. It has no operator, so the policy is any.
spec fn copied_unit() -> Lowered {
    Lowered {
        p: copied(true).p,
        k: plain_unit(2, true),
        sem: small_sem(|x: real, y: real| x - y),
        rd: small_reading(),
        ops: Seq::empty(),
        nodes: Seq::empty(),
    }
}

/// A point of the output is at a member that the port has.
proof fn lemma_copy_member(m0: Mem, m1: Mem, args: Args, pt: Point)
    requires
        point_ok(m1, args, spot(2), pt),
    ensures
        0 <= pt[1] < member_count(m0, args, spot_port(0), pt[0]),
{
    lemma_only_point(m1, args, 2, pt);
    lemma_port_counts(m0, args, 0);
}

/// Its output has the one member that its port has.
proof fn lemma_copy_members()
    ensures
        has_its_members(copied_unit(), 0, 0),
{
    let u = copied_unit();
    assert(u.k.inputs[0] == spot_port(0) && u.k.outputs[0].view == spot(2));
    assert forall|r: ProgramLaunch, pt: Point|
        u.happened(r) && #[trigger] point_ok(r.m1, r.args, u.k.outputs[0].view, pt) && pt.len() >= 3
            && 0 <= pt[0] < item_count(r.m0, r.args, u.k) implies 0 <= pt[1] < member_count(
        r.m0,
        r.args,
        u.k.inputs[0],
        pt[0],
    ) by {
        lemma_copy_member(r.m0, r.m1, r.args, pt);
    }
    reveal(has_its_members);
}

/// **A copy as an integer meets the whole statement**: the numbers of the output are the port's,
/// and its bytes are.
proof fn a_copy_as_an_integer_is_right()
    ensures
        meets_unit(
            copied_unit().p,
            copied_unit().k,
            copied_unit().sem,
            copied_unit().rd,
            Seq::empty(),
        ),
{
    let u = copied_unit();
    lemma_copies_land(true);
    lemma_copy_members();
    assert(exact_bytes(u) == copied(true) && copy_source(u.k, 0) == 0);
    lemma_output_copied(u, 0);
    assert(u.outputs_owed()) by {
        reveal(Lowered::outputs_owed);
    }
    assert(u.draws_owed()) by {
        reveal(Lowered::draws_owed);
    }
    a_copy_as_an_integer_is_exact();
    theorem_unit(u);
}

/// **The same copy as a float does not prove**: nothing is known of the bits of a float that a chip
/// hands on, and a small number may come back as 0.
proof fn a_copy_as_a_float_is_refused()
    ensures
        !bytes_right(
            plain_program(one_float(), handed_on(one_float()), ResultPlace::Fresh(2)),
            plain_unit(2, true),
            small_reading(),
        ),
{
    let (p, k, rd) = (
        plain_program(one_float(), handed_on(one_float()), ResultPlace::Fresh(2)),
        plain_unit(2, true),
        small_reading(),
    );
    let (l, args, cx) = (launch_of(k), here(), small_codecs());
    let flat_memory = |x: u8, z: u8|
        Mem {
            bytes: IMap::new(
                |a: Addr| true,
                |a: Addr|
                    if a == here().base[BufferId(2)] {
                        z
                    } else {
                        x
                    },
            ),
        };
    let (m0, m1) = (flat_memory(131, 131), flat_memory(131, 0));
    let (from, base) = (args.base[BufferId(0)], args.base[BufferId(2)]);
    lemma_plain_places(one_float(), handed_on(one_float()), ResultPlace::Fresh(2), k, args, m0);
    lemma_one_element();
    assert(addr_plus(base, 0int) == base && addr_plus(from, 0int) == from);
    assert(launched(p, k, args, m0)) by {
        reveal(placed);
        reveal(filled);
    }
    let w = world(p, rd, l, args, m0, false, as_they_are());
    assert(read_bytes(m1, base, 1)->0 =~= seq![0u8] && read_bytes(m0, from, 1)->0 =~= seq![131u8]);
    assert(from != base);
    assert(given_bytes(p, l, args, m0) =~= byte_range(base, 1)) by {
        reveal(given_bytes);
        assert(given_at(p, l, args, m0, 0) is Some);
    }
    assert(ran(p, rd, l, args, m0, m1, false)) by {
        reveal(ran);
        reveal(ran_by);
        lemma_as_they_are();
        reveal(world);
        reveal(left_by);
        assert(byte_range(base, 1).contains(base));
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
            assert(left_by(p, w, rd, 0, 0, seq![0u8], (0, 0, seq![0int, 0int])));
        }
        assert(ran_by(p, rd, l, args, (m0, m1), false, as_they_are()));
    }
    if bytes_right(p, k, rd) {
        assert(meets_frame(k, cx, unit_of(p, k, args, m0, m1, IMap::empty()))) by {
            reveal(bytes_right);
        }
        lemma_no_copy(p, args, m0, m1, 131, 0);
    }
}

/// A run after which the byte stands for another number is no copy.
proof fn lemma_no_copy(p: Program, args: Args, m0: Mem, m1: Mem, x: u8, z: u8)
    requires
        args.base.contains_key(BufferId(0)),
        args.base.contains_key(BufferId(2)),
        read_bytes(m0, args.base[BufferId(0)], 1) == Some(seq![x]),
        read_bytes(m1, args.base[BufferId(2)], 1) == Some(seq![z]),
        x != z,
    ensures
        !meets_frame(
            plain_unit(2, true),
            small_codecs(),
            unit_of(p, plain_unit(2, true), args, m0, m1, IMap::empty()),
        ),
{
    let (k, cx) = (plain_unit(2, true), small_codecs());
    let ev = unit_of(p, k, args, m0, m1, IMap::empty());
    if meets_frame(k, cx, ev) {
        lemma_frame_copies(k, cx, ev);
        lemma_other_byte(ev, x, z);
    }
}

/// A unit of one item that asks no integer facts and meets the byte half copies that item.
proof fn lemma_frame_copies(k: KernelContract, cx: CodecEnv, ev: UnitEvent)
    requires
        meets_frame(k, cx, ev),
        k.events.len() == 1 && k.events[0].int_pre.len() == 0,
        k.items == just_term(1),
    ensures
        copies_exact(cx, k, ev, 0),
{
    lemma_just(entry(ev), ev.args, Seq::empty(), 1);
    reveal(meets_frame);
    assert(all_int_pre(k, ev));
}

/// Another byte after the run is no copy of the one before it.
proof fn lemma_other_byte(ev: UnitEvent, x: u8, z: u8)
    requires
        ev.args.base.contains_key(BufferId(0)),
        ev.args.base.contains_key(BufferId(2)),
        read_bytes(entry(ev), ev.args.base[BufferId(0)], 1) == Some(seq![x]),
        read_bytes(exit(ev), ev.args.base[BufferId(2)], 1) == Some(seq![z]),
        x != z,
    ensures
        !copies_exact(small_codecs(), plain_unit(2, true), ev, 0),
{
    let (k, cx, args) = (plain_unit(2, true), small_codecs(), ev.args);
    lemma_port_member(cx, entry(ev), args, 0);
    lemma_spot(cx, exit(ev), args, 2);
    assert(k.inputs[0] == spot_port(0) && k.outputs[0] == left_at(2, Operand::Input(0)));
    assert(point_ok(exit(ev), args, k.outputs[0].view, the_point()));
    assert(member_tensor(cx, entry(ev), args, k.inputs[0], 0, 0) == Some(seq![number_of(x)]));
    assert(view_scalar(cx, exit(ev), args, k.outputs[0].view, the_point()) == Some(
        Scalar::Finite(number_of(z)),
    ));
}

// ---------------------------------------------------------------- A write
/// Two bytes of a pool, a row each.
spec fn two_bytes() -> Ty {
    Ty { element: Element::U8, shape: seq![2u64, 1u64] }
}

/// The pool with row `row` replaced by the byte 7.
spec fn stored_at(row: i64) -> HloMeaning {
    means::put_rows(
        |w: RunStart| made(w, two_bytes(), w.inputs[0]),
        means::constant(
            crate::ir::Number::Int(row),
            Ty { element: Element::I32, shape: seq![1u64] },
        ),
        means::constant(crate::ir::Number::Int(7), one_byte()),
        two_bytes(),
    )
}

/// **A write one byte past the contract's view is refused**: the unit may write the first byte of
/// its pool, and the program stores at the second.
proof fn a_write_outside_the_view_is_refused()
    ensures
        !bytes_right(
            plain_program(two_bytes(), stored_at(1), ResultPlace::InPlace(0)),
            plain_unit(0, false),
            small_reading(),
        ),
{
    let (p, k, rd) = (
        plain_program(two_bytes(), stored_at(1), ResultPlace::InPlace(0)),
        plain_unit(0, false),
        small_reading(),
    );
    let (l, args) = (launch_of(k), here());
    let base = args.base[BufferId(0)];
    let next = addr_plus(base, 1);
    let m0 = Mem { bytes: IMap::new(|a: Addr| true, |a: Addr| 5u8) };
    let m1 = Mem {
        bytes: IMap::new(
            |a: Addr| true,
            |a: Addr|
                if a == next {
                    7u8
                } else {
                    5u8
                },
        ),
    };
    lemma_plain_places(two_bytes(), stored_at(1), ResultPlace::InPlace(0), k, args, m0);
    crate::proofs::indices::lemma_two(2, 1, 0, 0);
    crate::proofs::indices::lemma_two(2, 1, 1, 0);
    assert(launched(p, k, args, m0)) by {
        reveal(placed);
        reveal(filled);
    }
    let w = world(p, rd, l, args, m0, false, as_they_are());
    assert(given_bytes(p, l, args, m0) =~= byte_range(base, 2)) by {
        reveal(given_bytes);
        assert(given_at(p, l, args, m0, 0) is Some);
    }
    assert(ran(p, rd, l, args, m0, m1, false)) by {
        reveal(ran);
        reveal(ran_by);
        lemma_as_they_are();
        assert(byte_range(base, 2).contains(next));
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
            lemma_stored(x);
        }
        assert(ran_by(p, rd, l, args, (m0, m1), false, as_they_are()));
    }
    if bytes_right(p, k, rd) {
        reveal(bytes_right);
        reveal(meets_frame);
        let ev = unit_of(p, k, args, m0, m1, IMap::empty());
        assert(event_ok(k.events[0], args, ev.events[0]));
        lemma_may_store(m0, args, 0);
        assert(ev.events[0].stores.complement().contains(next));
        assert(m0.bytes[next] == m1.bytes[next]);
        assert(false);
    }
}

/// What the program leaves at place `x` of the pool, by the memory of the case.
proof fn lemma_stored(x: int)
    requires
        0 <= x < 2,
    ensures
        ({
            let p = plain_program(two_bytes(), stored_at(1), ResultPlace::InPlace(0));
            let (k, rd, args) = (plain_unit(0, false), small_reading(), here());
            let base = args.base[BufferId(0)];
            let m0 = Mem { bytes: IMap::new(|a: Addr| true, |a: Addr| 5u8) };
            let m1 = Mem {
                bytes: IMap::new(
                    |a: Addr| true,
                    |a: Addr|
                        if a == addr_plus(base, 1) {
                            7u8
                        } else {
                            5u8
                        },
                ),
            };
            let w = world(p, rd, launch_of(k), args, m0, false, as_they_are());
            let bytes = element_bytes(m1, base, Element::U8, x);
            &&& bytes is Some
            &&& left_by(p, w, rd, 0, x, bytes->0, (0, 0, seq![x, 0int]))
        }),
{
    let p = plain_program(two_bytes(), stored_at(1), ResultPlace::InPlace(0));
    let (k, rd, args) = (plain_unit(0, false), small_reading(), here());
    let base = args.base[BufferId(0)];
    let m0 = Mem { bytes: IMap::new(|a: Addr| true, |a: Addr| 5u8) };
    lemma_plain_places(two_bytes(), stored_at(1), ResultPlace::InPlace(0), k, args, m0);
    crate::proofs::indices::lemma_two(2, 1, x, 0);
    let w = world(p, rd, launch_of(k), args, m0, false, as_they_are());
    let at = Ty { element: Element::I32, shape: seq![1u64] };
    let numbers = means::constant(crate::ir::Number::Int(1), at)(w);
    reveal(world);
    reveal(left_by);
    reveal(inside);
    reveal(put_rows);
    reveal(number);
    reveal_with_fuel(last_to, 2);
    reveal_with_fuel(little_endian, 2);
    assert(index_at(numbers, 0, 0) == HloNum::Int(1));
    assert(goes_to(numbers, 0, 0, 1) && !goes_to(numbers, 0, 0, 0));
    let five = read_bytes(m0, addr_plus(base, x), 1)->0;
    assert(five =~= seq![5u8] && five.drop_first() =~= Seq::<u8>::empty());
    assert(seq![7u8].drop_first() =~= Seq::<u8>::empty());
    let m1 = Mem {
        bytes: IMap::new(
            |a: Addr| true,
            |a: Addr|
                if a == addr_plus(base, 1) {
                    7u8
                } else {
                    5u8
                },
        ),
    };
    let left = read_bytes(m1, addr_plus(base, x), 1)->0;
    assert(left =~= seq![
        if x == 1 {
            7u8
        } else {
            5u8
        },
    ]);
}

// ---------------------------------------------------------------- A pool that comes back in place
/// A program that gives its pool back in place, with the first row written. The unit may write that
/// row alone.
spec fn first_row_stored() -> Program {
    plain_program(two_bytes(), stored_at(0), ResultPlace::InPlace(0))
}

/// What such a program computes: the byte 7 for the first row, and for the second what it took, if
/// that is known.
proof fn lemma_first_row_stored(args: Args, m: Mem, x: int, own: RunsOwn)
    requires
        args.base.contains_key(BufferId(0)),
        0 <= x < 2,
    ensures
        ({
            let (p, l) = (first_row_stored(), launch_of(plain_unit(0, false)));
            let w = world(p, small_reading(), l, args, m, false, own);
            let had = element_bytes(m, args.base[BufferId(0)], Element::U8, x);
            (p.outputs[0](w).at)(0, seq![x, 0int]) == if x == 0 {
                HloNum::Int(7)
            } else {
                match had {
                    Some(b) => HloNum::Int(b[0] as int),
                    None => HloNum::Unknown,
                }
            }
        }),
{
    let (p, l) = (first_row_stored(), launch_of(plain_unit(0, false)));
    let base = args.base[BufferId(0)];
    lemma_plain_places(
        two_bytes(),
        stored_at(0),
        ResultPlace::InPlace(0),
        plain_unit(0, false),
        args,
        m,
    );
    crate::proofs::indices::lemma_two(2, 1, x, 0);
    let w = world(p, small_reading(), l, args, m, false, own);
    let at = Ty { element: Element::I32, shape: seq![1u64] };
    let numbers = means::constant(crate::ir::Number::Int(0), at)(w);
    reveal(world);
    reveal(inside);
    reveal(put_rows);
    reveal(number);
    reveal_with_fuel(last_to, 2);
    reveal_with_fuel(little_endian, 2);
    assert(index_at(numbers, 0, 0) == HloNum::Int(0));
    assert(goes_to(numbers, 0, 0, 0) && !goes_to(numbers, 0, 0, 1));
    if let Some(b) = element_bytes(m, base, Element::U8, x) {
        assert(b.drop_first() =~= Seq::<u8>::empty());
    }
}

/// The pool that comes back, for the byte half.
spec fn pool_back() -> UnitBytes {
    UnitBytes { p: first_row_stored(), k: plain_unit(0, false), rd: small_reading(), exact: false }
}

/// The pool's two elements, and where they stand.
proof fn lemma_pool_places(args: Args, m0: Mem)
    requires
        pool_back().starts(args, m0),
    ensures
        args.base.contains_key(BufferId(0)),
        forall|g: int, x: int| #[trigger] pool_back().has_element(g, x) <==> g == 0 && 0 <= x < 2,
        pool_back().element(0) == Element::U8,
        given_at(pool_back().p, launch_of(pool_back().k), args, m0, 0) == Some(
            args.base[BufferId(0)],
        ),
        pool_back().at(args, m0, 0, 0) == args.base[BufferId(0)],
{
    let (u, into) = (pool_back(), ResultPlace::InPlace(0));
    let l = launch_of(u.k);
    lemma_plain_places(two_bytes(), stored_at(0), into, u.k, args, m0);
    crate::proofs::indices::lemma_two(2, 1, 1, 0);
    assert(taken_at(u.p, l, args, m0, 0) is Some) by {
        reveal(UnitBytes::starts);
        reveal(placed);
    }
    let base = args.base[BufferId(0)];
    assert(addr_plus(base, 0) == base);
}

/// The program makes of the second row the integer that was there.
proof fn lemma_second_row_made(args: Args, m0: Mem, b: Seq<u8>)
    requires
        pool_back().starts(args, m0),
        pool_back().bytes_in(args, m0, m0, 0, 1) == Some(b),
    ensures
        pool_back().makes_bits(args, m0, 0, 1, b),
{
    let (u, into) = (pool_back(), ResultPlace::InPlace(0));
    lemma_pool_places(args, m0);
    lemma_plain_places(two_bytes(), stored_at(0), into, u.k, args, m0);
    reveal_with_fuel(little_endian, 2);
    assert(b.drop_first() =~= Seq::<u8>::empty());
    assert forall|by: (int, int, HloIndex), own: RunsOwn| #[trigger]
        u.stands_at(0, 1, by) && #[trigger] is_own(own) implies (u.p.outputs[by.1](
        u.start(args, m0, own),
    ).at)(by.0, by.2) == element_of(u.rd, Element::U8, b) by {
        lemma_first_row_stored(args, m0, 1, own);
        assert(by == (0int, 0int, seq![1int, 0int])) by {
            reveal(UnitBytes::stands_at);
            reveal(inside);
            let i = by.2;
            assert(i =~= seq![i[0], i[1]]);
            crate::proofs::indices::lemma_two(2, 1, i[0], i[1]);
        }
    }
    reveal(UnitBytes::makes_bits);
}

/// **A program that gives its pool back in place and writes some rows meets the byte half**,
/// whatever the pool holds: the row that the unit may not write comes back as it was, since each of
/// its bytes had a value.
proof fn a_pool_given_back_in_place_is_right()
    ensures
        bytes_right(first_row_stored(), plain_unit(0, false), small_reading()),
{
    let u = pool_back();
    assert(u.all_fit_back()) by {
        reveal(UnitBytes::all_fit_back);
    }
    assert forall|args: Args, m0: Mem, g: int, x: int|
        u.starts(args, m0) && u.has_element(g, x) && !#[trigger] u.is_named(
            args,
            m0,
            g,
            x,
        ) implies u.p.gives[g].into is InPlace && (u.bytes_in(args, m0, m0, g, x) matches Some(b)
        ==> u.makes_bits(args, m0, g, x, b)) by {
        lemma_pool_places(args, m0);
        if x == 0 {
            lemma_spot_named(u, args, m0, 0, 0, 0);
        } else if let Some(b) = u.bytes_in(args, m0, m0, 0, 1) {
            lemma_second_row_made(args, m0, b);
        }
    }
    assert(u.rest_comes_back()) by {
        reveal(UnitBytes::rest_comes_back);
    }
    lemma_no_copies(u);
    lemma_no_ints(u);
    theorem_bytes(u);
}

/// A run that no right unit has: every array has its place, a byte of the pool has no value, and
/// the run is no execution of the unit's event.
spec fn strays(args: Args, m0: Mem, m1: Mem) -> bool {
    let (p, k, rd) = (first_row_stored(), plain_unit(0, false), small_reading());
    &&& placed(p, k, args, m0) && !filled(p, k, args, m0)
    &&& ran(p, rd, launch_of(k), args, m0, m1, false)
    &&& !meets_frame(k, rd.codecs, unit_of(p, k, args, m0, m1, IMap::empty()))
}

/// **Places alone do not make it right**: if the second byte of the pool has no value, the same
/// program may leave any there, and that is a write that the unit may not do. So a launch is asked
/// for the bytes too (`filled`).
proof fn a_byte_without_a_value_may_change()
    ensures
        exists|args: Args, m0: Mem, m1: Mem| #[trigger] strays(args, m0, m1),
{
    let (p, k, rd) = (first_row_stored(), plain_unit(0, false), small_reading());
    let (l, args) = (launch_of(k), here());
    let base = args.base[BufferId(0)];
    let next = addr_plus(base, 1);
    let m0 = Mem { bytes: IMap::new(|a: Addr| a != next, |a: Addr| 5u8) };
    let m1 = Mem {
        bytes: IMap::new(
            |a: Addr| true,
            |a: Addr|
                if a == base {
                    7u8
                } else {
                    5u8
                },
        ),
    };
    lemma_plain_places(two_bytes(), stored_at(0), ResultPlace::InPlace(0), k, args, m0);
    crate::proofs::indices::lemma_two(2, 1, 0, 0);
    crate::proofs::indices::lemma_two(2, 1, 1, 0);
    assert(placed(p, k, args, m0)) by {
        reveal(placed);
    }
    assert(!filled(p, k, args, m0)) by {
        reveal(filled);
        assert(array_bytes(taken_at(p, l, args, m0, 0)->0, two_bytes()).contains(next));
        assert(!m0.bytes.contains_key(next));
    }
    let w = world(p, rd, l, args, m0, false, as_they_are());
    assert(given_bytes(p, l, args, m0) =~= byte_range(base, 2)) by {
        reveal(given_bytes);
        assert(given_at(p, l, args, m0, 0) is Some);
    }
    assert(ran(p, rd, l, args, m0, m1, false)) by {
        reveal(ran);
        reveal(ran_by);
        lemma_as_they_are();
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
            crate::proofs::indices::lemma_two(2, 1, x, 0);
            lemma_first_row_stored(args, m0, x, as_they_are());
            let bytes = element_bytes(m1, base, Element::U8, x)->0;
            assert(bytes.drop_first() =~= Seq::<u8>::empty());
            assert(element_bytes(m0, base, Element::U8, 1) is None) by {
                assert(addr_plus(addr_plus(base, 1), 0) == next);
                assert(!m0.bytes.contains_key(addr_plus(addr_plus(base, 1), 0)));
            }
            assert(left_by(p, w, rd, 0, x, bytes, (0, 0, seq![x, 0int]))) by {
                reveal(left_by);
                reveal(inside);
                reveal_with_fuel(little_endian, 2);
            }
        }
        assert(ran_by(p, rd, l, args, (m0, m1), false, as_they_are()));
    }
    let ev = unit_of(p, k, args, m0, m1, IMap::empty());
    if meets_frame(k, rd.codecs, ev) {
        reveal(meets_frame);
        assert(event_ok(k.events[0], args, ev.events[0]));
        lemma_may_store(m0, args, 0);
        assert(ev.events[0].stores.complement().contains(next));
        assert(m0.bytes.contains_key(next) == m1.bytes.contains_key(next));
        assert(false);
    }
    assert(strays(args, m0, m1));
}

} // verus!
