//! **What a program copies in whole numbers it copies exactly** (`theorem_copies_right`): what the
//! backend believes of a program's copies (`copies_right`) follows from what the emitter proves of
//! its text (`meets_unit`) and from one sentence about the compiler and the chips
//! (`file_keeps_meaning`). That one is taken as a premise here, and proved from what is believed of
//! the text's lines in [`crate::program_lines`].
//!
//! The byte half of `meets_unit` says that each copy is exact, in the memory of the very run. The
//! backend's words ask it in each memory that has the same bytes wherever the event looks
//! (`ran_as`). An event that reads each word by which the copy is found (`copy_is_found`), and
//! names the copied bytes (`copy_is_named`), finds the same copy in both, with the same numbers.
//!
//! Nothing here asks whether the numbers are whole ones: a text that copies floats does not meet
//! its contract to begin with, for of a run of the chips the meaning leaves each moved float open.
#[cfg(verus_keep_ghost)]
use crate::launch::*;
#[cfg(verus_keep_ghost)]
use crate::program::*;
#[cfg(verus_keep_ghost)]
use crate::right::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::declared::receives;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::exact::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::program::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::meaning::{believed::*, border::*, num::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_lowering_stablehlo::proofs::bytes::new_named_whole;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::apply;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::{
    frame_proof::{lemma_affine_agree, lemma_cells_at_agree, lemma_guards_agree, lemma_read_agree},
    lemma_footprint_agree, lemma_frame, lemma_pinned_at,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::contract_reads;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Two memories, one view
/// Memories that agree on some bytes agree on each part of them.
proof fn lemma_agree_part(m: Mem, n: Mem, all: ISet<Addr>, part: ISet<Addr>)
    requires
        agree_on(m, n, all),
        forall|x: Addr| #[trigger] part.contains(x) ==> all.contains(x),
    ensures
        agree_on(m, n, part),
{
}

/// At a point of its box a view has the same guards and covers the same bytes in two memories that
/// agree on its index words.
proof fn lemma_point_alike(m: Mem, n: Mem, args: Args, v: View, pt: Point)
    requires
        agree_on(m, n, view_index_words(args, v)),
        in_box(args, pt, v.rank, v.bounds),
    ensures
        guards_hold(m, args, pt, v.guards) == guards_hold(n, args, pt, v.guards),
        point_ok(m, args, v, pt) == point_ok(n, args, v, pt),
        cells_bytes(m, args, pt, v.cells) == cells_bytes(n, args, pt, v.cells),
        cells_bytes(m, args, pt, v.write_units) == cells_bytes(n, args, pt, v.write_units),
        agree_on(m, n, cells_reads(args, pt, v.cells)),
{
    let words = view_index_words(args, v);
    lemma_agree_part(m, n, words, guards_reads(args, pt, v.guards));
    lemma_agree_part(m, n, words, cells_reads(args, pt, v.cells));
    lemma_agree_part(m, n, words, cells_reads(args, pt, v.write_units));
    lemma_guards_agree(m, n, args, pt, v.guards);
    lemma_cells_at_agree(m, n, args, pt, v.cells);
    lemma_cells_at_agree(m, n, args, pt, v.write_units);
}

/// What the views `vs` may read and write in one memory, they may in another that agrees with it on
/// their index words.
proof fn lemma_views_in(m: Mem, n: Mem, args: Args, vs: Seq<View>, x: Addr)
    requires
        agree_on(m, n, views_index_words(args, vs)),
    ensures
        views_footprint(m, args, vs).contains(x) ==> views_footprint(n, args, vs).contains(x),
        views_write_bytes(m, args, vs).contains(x) ==> views_write_bytes(n, args, vs).contains(x),
{
    assert forall|k: int| 0 <= k < vs.len() implies agree_on(
        m,
        n,
        #[trigger] view_index_words(args, vs[k]),
    ) by {
        lemma_agree_part(m, n, views_index_words(args, vs), view_index_words(args, vs[k]));
    }
    if views_footprint(m, args, vs).contains(x) {
        let k = choose|k: int|
            0 <= k < vs.len() && #[trigger] view_footprint(m, args, vs[k]).contains(x);
        let v = vs[k];
        let pt = choose|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) && (guards_reads(args, pt, v.guards).contains(x)
                || cells_reads(args, pt, v.cells).contains(x) || cells_reads(
                args,
                pt,
                v.write_units,
            ).contains(x) || (guards_hold(m, args, pt, v.guards) && cells_bytes(
                m,
                args,
                pt,
                v.cells,
            ).contains(x)));
        assert(agree_on(m, n, view_index_words(args, v)));
        lemma_point_alike(m, n, args, v, pt);
        assert(view_footprint(n, args, vs[k]).contains(x));
    }
    if views_write_bytes(m, args, vs).contains(x) {
        let k = choose|k: int|
            0 <= k < vs.len() && #[trigger] view_write_bytes(m, args, vs[k]).contains(x);
        let v = vs[k];
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && cells_bytes(m, args, pt, v.write_units).contains(x);
        assert(agree_on(m, n, view_index_words(args, v)));
        lemma_point_alike(m, n, args, v, pt);
        assert(point_ok(n, args, v, pt));
        assert(view_write_bytes(n, args, vs[k]).contains(x));
    }
}

/// So both sets are the same in both memories.
proof fn lemma_views_alike(m: Mem, n: Mem, args: Args, vs: Seq<View>)
    requires
        agree_on(m, n, views_index_words(args, vs)),
    ensures
        views_footprint(m, args, vs) == views_footprint(n, args, vs),
        views_write_bytes(m, args, vs) == views_write_bytes(n, args, vs),
{
    assert forall|x: Addr|
        views_footprint(m, args, vs).contains(x) == views_footprint(n, args, vs).contains(x)
            && views_write_bytes(m, args, vs).contains(x) == views_write_bytes(
            n,
            args,
            vs,
        ).contains(x) by {
        lemma_views_in(m, n, args, vs, x);
        lemma_views_in(n, m, args, vs, x);
    }
    assert(views_footprint(m, args, vs) =~= views_footprint(n, args, vs));
    assert(views_write_bytes(m, args, vs) =~= views_write_bytes(n, args, vs));
}

/// An element is one number in two memories that agree on the words of its cells and on the cells.
proof fn lemma_scalar_alike(cx: CodecEnv, m: Mem, n: Mem, args: Args, v: View, pt: Point)
    requires
        agree_on(m, n, cells_reads(args, pt, v.cells)),
        agree_on(m, n, cells_bytes(m, args, pt, v.cells)),
    ensures
        view_scalar(cx, m, args, v, pt) == view_scalar(cx, n, args, v, pt),
{
    let cs = v.cells;
    lemma_cells_at_agree(m, n, args, pt, cs);
    assert forall|k: int| 0 <= k < cs.len() implies #[trigger] cell_value(m, args, pt, cs[k])
        == cell_value(n, args, pt, cs[k]) by {
        assert(cell_addr(m, args, pt, cs[k]) == cell_addr(n, args, pt, cs[k]));
        if let Some(a) = cell_addr(m, args, pt, cs[k]) {
            let bytes = byte_range(a, cs[k].dtype.width);
            assert forall|x: Addr| #[trigger] bytes.contains(x) implies cells_bytes(
                m,
                args,
                pt,
                cs,
            ).contains(x) by {
                assert(cell_bytes(m, args, pt, cs[k]).contains(x));
            }
            lemma_agree_part(m, n, cells_bytes(m, args, pt, cs), bytes);
            lemma_read_agree(m, n, a, cs[k].dtype.width);
        }
    }
    if forall|k: int| 0 <= k < cs.len() ==> (#[trigger] cell_value(m, args, pt, cs[k])) is Some {
        assert forall|k: int| 0 <= k < cs.len() implies (#[trigger] cell_value(
            n,
            args,
            pt,
            cs[k],
        )) is Some by {
            assert(cell_value(m, args, pt, cs[k]) is Some);
        }
        assert(Seq::new(cs.len(), |k: int| cell_value(m, args, pt, cs[k]).unwrap()) =~= Seq::new(
            cs.len(),
            |k: int| cell_value(n, args, pt, cs[k]).unwrap(),
        ));
    } else {
        let k = choose|k: int|
            0 <= k < cs.len() && !((#[trigger] cell_value(m, args, pt, cs[k])) is Some);
        assert(cell_value(n, args, pt, cs[k]) is None);
    }
}

// ---------------------------------------------------------------- Two memories, one port
/// The two memories have the same points of `v`.
#[verifier::opaque]
spec fn same_points(m: Mem, n: Mem, args: Args, v: View) -> bool {
    forall|pt: Point| #[trigger] point_ok(m, args, v, pt) == point_ok(n, args, v, pt)
}

/// So the search for an element's point ends at the same one.
proof fn lemma_first_alike(m: Mem, n: Mem, args: Args, v: View, head: Point)
    requires
        same_points(m, n, args, v),
    ensures
        first_point(m, args, v, head) == first_point(n, args, v, head),
    decreases v.rank - head.len(), 1nat, 0nat,
{
    if head.len() >= v.rank {
        reveal(same_points);
        assert(point_ok(m, args, v, head) == point_ok(n, args, v, head));
    } else if let Some(most) = eval_linear(args, head, v.bounds[head.len() as int]) {
        lemma_below_alike(
            m,
            n,
            args,
            v,
            head,
            if most > 0 {
                most as nat
            } else {
                0
            },
        );
    }
}

/// The same of the search below one coordinate.
proof fn lemma_below_alike(m: Mem, n: Mem, args: Args, v: View, head: Point, most: nat)
    requires
        same_points(m, n, args, v),
    ensures
        first_below(m, args, v, head, most) == first_below(n, args, v, head, most),
    decreases v.rank - head.len(), 0nat, most,
{
    if most > 0 && head.len() < v.rank {
        lemma_below_alike(m, n, args, v, head, (most - 1) as nat);
        lemma_first_alike(m, n, args, v, head.push(most - 1));
    }
}

/// **What the event sees of port `p`**: the words by which its elements are found, those that say
/// which of them are zero, and the cells of each of its points in `m`, all lie in `seen`.
#[verifier::opaque]
spec fn port_seen(m: Mem, args: Args, p: Port, seen: ISet<Addr>) -> bool {
    &&& forall|x: Addr| #[trigger] view_index_words(args, p.view).contains(x) ==> seen.contains(x)
    &&& forall|pt: Point, x: Addr| #[trigger]
        in_box(args, pt, p.view.rank, p.view.bounds) && #[trigger] guards_reads(
            args,
            pt,
            p.zero,
        ).contains(x) ==> seen.contains(x)
    &&& forall|pt: Point, x: Addr| #[trigger]
        point_ok(m, args, p.view, pt) && #[trigger] cells_bytes(m, args, pt, p.view.cells).contains(
            x,
        ) ==> seen.contains(x)
}

/// A point of the port has one number in two memories that agree on what is seen of it.
proof fn lemma_port_point_alike(
    cx: CodecEnv,
    m: Mem,
    n: Mem,
    args: Args,
    p: Port,
    seen: ISet<Addr>,
    pt: Point,
)
    requires
        port_seen(m, args, p, seen),
        agree_on(m, n, seen),
        point_ok(m, args, p.view, pt),
    ensures
        port_scalar(cx, m, args, p, pt) == port_scalar(cx, n, args, p, pt),
{
    reveal(port_seen);
    lemma_agree_part(m, n, seen, view_index_words(args, p.view));
    lemma_point_alike(m, n, args, p.view, pt);
    lemma_agree_part(m, n, seen, guards_reads(args, pt, p.zero));
    lemma_guards_agree(m, n, args, pt, p.zero);
    lemma_agree_part(m, n, seen, cells_bytes(m, args, pt, p.view.cells));
    lemma_scalar_alike(cx, m, n, args, p.view, pt);
}

/// **A member of the port is one tensor in both memories.**
proof fn lemma_member_alike(
    cx: CodecEnv,
    m: Mem,
    n: Mem,
    args: Args,
    p: Port,
    seen: ISet<Addr>,
    (i, j): (int, int),
)
    requires
        port_seen(m, args, p, seen),
        agree_on(m, n, seen),
    ensures
        member_tensor(cx, m, args, p, i, j) == member_tensor(cx, n, args, p, i, j),
{
    let v = p.view;
    assert(same_points(m, n, args, v)) by {
        assert(agree_on(m, n, view_index_words(args, v))) by {
            reveal(port_seen);
            lemma_agree_part(m, n, seen, view_index_words(args, v));
        }
        assert forall|pt: Point| #[trigger]
            point_ok(m, args, v, pt) == point_ok(n, args, v, pt) by {
            if in_box(args, pt, v.rank, v.bounds) {
                lemma_point_alike(m, n, args, v, pt);
            }
        }
        reveal(same_points);
    }
    assert forall|e: int| #[trigger]
        elem_at(cx, m, args, p, i, j, e) == elem_at(cx, n, args, p, i, j, e) by {
        assert(elem_point(m, args, v, i, j, e) == elem_point(n, args, v, i, j, e)) by {
            reveal(elem_point);
            lemma_first_alike(m, n, args, v, seq![i, j, e]);
        }
        if let Some(pt) = elem_point(m, args, v, i, j, e) {
            lemma_elem_point(m, args, v, i, j, e);
            lemma_port_point_alike(cx, m, n, args, p, seen, pt);
        }
    }
    let len = member_len(args, v, i, j);
    let whole = |a: Mem|
        forall|e: int|
            0 <= e < len ==> (#[trigger] elem_at(cx, a, args, p, i, j, e)) matches Some(
                Scalar::Finite(_),
            );
    if len >= 0 && whole(m) {
        assert forall|e: int| 0 <= e < len implies (#[trigger] elem_at(
            cx,
            n,
            args,
            p,
            i,
            j,
            e,
        )) matches Some(Scalar::Finite(_)) by {
            assert(elem_at(cx, m, args, p, i, j, e) matches Some(Scalar::Finite(_)));
        }
        assert(Seq::new(len as nat, |e: int| finite_val(elem_at(cx, m, args, p, i, j, e)))
            =~= Seq::new(len as nat, |e: int| finite_val(elem_at(cx, n, args, p, i, j, e))));
    } else if len >= 0 {
        let e = choose|e: int|
            0 <= e < len && !((#[trigger] elem_at(cx, m, args, p, i, j, e)) matches Some(
                Scalar::Finite(_),
            ));
        assert(!(elem_at(cx, n, args, p, i, j, e) matches Some(Scalar::Finite(_))));
    }
}

/// The hits of a pin are the same where each of its values is.
proof fn lemma_hits_alike(m: Mem, n: Mem, args: Args, p: Pin, i: int, most: nat)
    requires
        forall|q: int|
            0 <= q < most ==> #[trigger] pin_hit(m, args, p, i, q) == pin_hit(n, args, p, i, q),
    ensures
        pin_hits(m, args, p, i, most) == pin_hits(n, args, p, i, most),
    decreases most,
{
    if most > 0 {
        lemma_hits_alike(m, n, args, p, i, (most - 1) as nat);
        assert(pin_hit(m, args, p, i, most - 1) == pin_hit(n, args, p, i, most - 1));
    }
}

/// The words that an item's term may read hold those of the pin's guards and of the term itself, at
/// each value of the pinned coordinate.
proof fn lemma_pin_words(args: Args, pin: PinRef, p: Pin, (i, q): (int, int), a: Affine, x: Addr)
    requires
        pin.get() == Some(p),
        0 <= q < pin_count(args, p),
        guards_reads(args, pin_point(i, 0, q), p.guards).contains(x) || affine_reads(
            args,
            pin_point(i, 0, q),
            a,
        ).contains(x),
    ensures
        pin_reads(args, pin, i, a).contains(x),
{
    // Names the word by which the set's `exists` finds `q`.
    if guards_reads(args, pin_point(i, 0, q), p.guards).contains(x) {
    }
}

/// The pinned coordinate of an item is the same in both memories.
proof fn lemma_pinned_alike(m: Mem, n: Mem, args: Args, pin: PinRef, p: Pin, i: int, a: Affine)
    requires
        pin.get() == Some(p),
        agree_on(m, n, pin_reads(args, pin, i, a)),
    ensures
        pinned_at(m, args, p, i) == pinned_at(n, args, p, i),
{
    let words = pin_reads(args, pin, i, a);
    assert forall|q: int| 0 <= q < pin_count(args, p) implies #[trigger] pin_hit(m, args, p, i, q)
        == pin_hit(n, args, p, i, q) by {
        let of = guards_reads(args, pin_point(i, 0, q), p.guards);
        assert forall|x: Addr| #[trigger] of.contains(x) implies words.contains(x) by {
            lemma_pin_words(args, pin, p, (i, q), a, x);
        }
        lemma_agree_part(m, n, words, of);
        lemma_guards_agree(m, n, args, pin_point(i, 0, q), p.guards);
    }
    lemma_hits_alike(m, n, args, p, i, pin_count(args, p));
    reveal(pinned_at);
}

/// A term of an item has one value in two memories that agree on the words that it may read.
proof fn lemma_item_term_alike(m: Mem, n: Mem, args: Args, pin: PinRef, i: int, a: Affine)
    requires
        agree_on(m, n, pin_reads(args, pin, i, a)),
    ensures
        pin_eval(m, args, pin, seq![i], a) == pin_eval(n, args, pin, seq![i], a),
{
    match pin.get() {
        None => {
            lemma_affine_agree(m, n, args, seq![i], a);
        },
        Some(p) => {
            lemma_pinned_alike(m, n, args, pin, p, i, a);
            if let Some(q) = pinned_at(m, args, p, i) {
                lemma_pinned_at(m, args, p, i, q);
                let (words, of) = (
                    pin_reads(args, pin, i, a),
                    affine_reads(args, pin_point(i, 0, q), a),
                );
                assert forall|x: Addr| #[trigger] of.contains(x) implies words.contains(x) by {
                    lemma_pin_words(args, pin, p, (i, q), a, x);
                }
                lemma_agree_part(m, n, words, of);
                lemma_affine_agree(m, n, args, pin_point(i, 0, q), a);
            }
            assert(seq![i][0] == i && seq![i].len() == 1);
        },
    }
}

// ---------------------------------------------------------------- One run in both memories
/// The event's facts about whole numbers held where the program began, if they held where the event
/// did, and the two agree on what the facts read.
proof fn lemma_facts_alike(s: Seq<MemAssert>, m: Mem, n: Mem, args: Args)
    requires
        ints_hold(s, n, args),
        agree_on(m, n, asserts_footprint(m, args, s)),
    ensures
        ints_hold(s, m, args),
{
    assert forall|k: int| 0 <= k < s.len() implies !(s[k] is Stores) && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] s[k],
        IMap::empty(),
    ) by {
        let of = footprint(m, args, s[k]);
        assert forall|x: Addr| #[trigger] of.contains(x) implies asserts_footprint(
            m,
            args,
            s,
        ).contains(x) by {
            assert(footprint(m, args, s[k]).contains(x));
        }
        lemma_agree_part(m, n, asserts_footprint(m, args, s), of);
        lemma_footprint_agree(m, n, args, s[k]);
        lemma_agree_part(n, m, of, footprint(n, args, s[k]));
        lemma_frame(no_codecs(), n, m, args, IMap::empty(), s[k], IMap::empty());
    }
}

/// **The event looks the same in both memories**, before and after, wherever it looks: at the bytes
/// that it reads and at those that it may write.
proof fn lemma_ran_alike(k: KernelContract, ev: UnitEvent, run: ProgramRun)
    requires
        ran_as(k, ev, run),
        handed_over(run),
        program_ok(k.events[0], ev.args, run),
    ensures
        ints_hold(k.events[0].int_pre, mem_of(run.before), ev.args),
        ({
            let reads = views_footprint(entry(ev), ev.args, k.events[0].reads);
            let writes = views_write_bytes(entry(ev), ev.args, k.events[0].writes);
            &&& agree_on(entry(ev), mem_of(run.before), reads)
            &&& agree_on(exit(ev), mem_of(run.after()), reads)
            &&& agree_on(exit(ev), mem_of(run.after()), writes)
        }),
{
    reveal(ran_as);
    let (e, args) = (k.events[0], ev.args);
    let (m0, m1, n0, n1) = (mem_of(run.before), mem_of(run.after()), entry(ev), exit(ev));
    let looks = contract_reads(e, args, m0, m1);
    let stores = stored_by(e, args, run);
    lemma_agree_part(n0, m0, looks, asserts_footprint(m0, args, e.int_pre));
    lemma_facts_alike(e.int_pre, m0, n0, args);
    let (reads, writes) = (
        views_footprint(m0, args, e.reads),
        views_write_bytes(m0, args, e.writes),
    );
    lemma_agree_part(n0, m0, looks, reads);
    lemma_agree_part(n0, m0, looks, writes);
    lemma_agree_part(n0, m0, looks, views_index_words(args, e.writes));
    assert forall|x: Addr| #[trigger]
        views_index_words(args, e.reads).contains(x) implies reads.contains(x) by {
        let v = choose|v: int|
            0 <= v < e.reads.len() && #[trigger] view_index_words(args, e.reads[v]).contains(x);
        assert(view_footprint(m0, args, e.reads[v]).contains(x));
    }
    lemma_agree_part(n0, m0, reads, views_index_words(args, e.reads));
    lemma_views_alike(n0, m0, args, e.reads);
    lemma_views_alike(n0, m0, args, e.writes);
    lemma_program_frame(e, args, run);
    assert(agree_on(n1, m1, looks)) by {
        assert forall|x: Addr| #[trigger] looks.contains(x) implies (n1.bytes.contains_key(x)
            <==> m1.bytes.contains_key(x)) && (n1.bytes.contains_key(x) ==> n1.bytes[x]
            == m1.bytes[x]) by {
            if !stores.contains(x) {
                assert(stores.complement().contains(x));
            }
        }
    }
    lemma_agree_part(n1, m1, looks, reads);
    lemma_agree_part(n1, m1, looks, writes);
}

// ---------------------------------------------------------------- The copy in both
/// **`ev` and `own` look the same where the event looks**: before and after, at the bytes that the
/// event reads, and after also at those that it may write.
#[verifier::opaque]
spec fn look_alike(k: KernelContract, ev: UnitEvent, own: UnitEvent) -> bool {
    let reads = views_footprint(entry(ev), ev.args, k.events[0].reads);
    let writes = views_write_bytes(entry(ev), ev.args, k.events[0].writes);
    &&& own.args == ev.args
    &&& agree_on(entry(ev), entry(own), reads) && agree_on(exit(ev), exit(own), reads)
    &&& agree_on(exit(ev), exit(own), writes)
}

/// **What `copy_is_named` and `copy_is_found` say, line by line**, for the lemmas below: this is
/// the one place that opens them. Each of the two takes a tuple apart before its lines, and the
/// solver finds their terms only where the proof has written the same tuple.
proof fn lemma_named_open(k: KernelContract, ev: UnitEvent, o: int)
    requires
        0 <= o < k.outputs.len(),
        0 <= copy_source(k, o) < k.inputs.len(),
        copy_is_named(k, ev, o),
    ensures
        ({
            let port = k.inputs[copy_source(k, o)];
            let to = k.outputs[o].view;
            let reads = views_footprint(entry(ev), ev.args, k.events[0].reads);
            let writes = views_write_bytes(entry(ev), ev.args, k.events[0].writes);
            &&& forall|x: Addr| #[trigger]
                view_index_words(ev.args, port.view).contains(x) ==> reads.contains(x)
            &&& forall|x: Addr| #[trigger]
                view_index_words(ev.args, to).contains(x) ==> reads.contains(x)
            &&& forall|i: int, x: Addr|
                0 <= i < item_count(entry(ev), ev.args, k) && #[trigger] pin_reads(
                    ev.args,
                    port.pin,
                    i,
                    port.members,
                ).contains(x) ==> reads.contains(x)
            &&& forall|pt: Point, x: Addr| #[trigger]
                in_box(ev.args, pt, port.view.rank, port.view.bounds) && #[trigger] guards_reads(
                    ev.args,
                    pt,
                    port.zero,
                ).contains(x) ==> reads.contains(x)
            &&& forall|x: Addr| #[trigger]
                affine_reads(ev.args, Seq::empty(), k.items).contains(x) ==> reads.contains(x)
            &&& forall|pt: Point, x: Addr| #[trigger]
                point_ok(entry(ev), ev.args, port.view, pt) && #[trigger] cells_bytes(
                    entry(ev),
                    ev.args,
                    pt,
                    port.view.cells,
                ).contains(x) ==> reads.contains(x)
            &&& forall|pt: Point, x: Addr| #[trigger]
                point_ok(exit(ev), ev.args, to, pt) && #[trigger] cells_bytes(
                    exit(ev),
                    ev.args,
                    pt,
                    to.cells,
                ).contains(x) ==> writes.contains(x)
        }),
{
    let (args, port, to) = (ev.args, k.inputs[copy_source(k, o)], k.outputs[o].view);
    let (e, args2, from, to2) = (
        k.events[0],
        ev.args,
        k.inputs[copy_source(k, o)].view,
        k.outputs[o].view,
    );
    reveal(copy_is_named);
    reveal(copy_is_found);
}

/// The event sees the port of a copy that it names.
proof fn lemma_port_named(k: KernelContract, ev: UnitEvent, o: int)
    requires
        0 <= o < k.outputs.len(),
        0 <= copy_source(k, o) < k.inputs.len(),
        copy_is_named(k, ev, o),
    ensures
        port_seen(
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            views_footprint(entry(ev), ev.args, k.events[0].reads),
        ),
{
    lemma_named_open(k, ev, o);
    reveal(port_seen);
}

/// Both have the same number of items, and item `i` the same number of members at the port.
proof fn lemma_counts_alike(k: KernelContract, ev: UnitEvent, own: UnitEvent, i: int, o: int)
    requires
        0 <= o < k.outputs.len(),
        0 <= copy_source(k, o) < k.inputs.len(),
        look_alike(k, ev, own),
        copy_is_named(k, ev, o),
    ensures
        item_count(entry(ev), ev.args, k) == item_count(entry(own), ev.args, k),
        0 <= i < item_count(entry(ev), ev.args, k) ==> member_count(
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            i,
        ) == member_count(entry(own), ev.args, k.inputs[copy_source(k, o)], i),
{
    let (args, port, n0, m0) = (ev.args, k.inputs[copy_source(k, o)], entry(ev), entry(own));
    let reads = views_footprint(n0, args, k.events[0].reads);
    assert(agree_on(n0, m0, reads)) by {
        reveal(look_alike);
    }
    lemma_named_open(k, ev, o);
    lemma_agree_part(n0, m0, reads, affine_reads(args, Seq::empty(), k.items));
    lemma_affine_agree(n0, m0, args, Seq::empty(), k.items);
    if 0 <= i < item_count(n0, args, k) {
        let words = pin_reads(args, port.pin, i, port.members);
        assert forall|x: Addr| #[trigger] words.contains(x) implies reads.contains(x) by {
            assert(pin_reads(args, port.pin, i, port.members).contains(x));
        }
        lemma_agree_part(n0, m0, reads, words);
        lemma_item_term_alike(n0, m0, args, port.pin, i, port.members);
    }
}

/// A point of the copy is one in both, with one number.
proof fn lemma_stored_alike(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    own: UnitEvent,
    o: int,
    pt: Point,
)
    requires
        0 <= o < k.outputs.len(),
        0 <= copy_source(k, o) < k.inputs.len(),
        look_alike(k, ev, own),
        copy_is_named(k, ev, o),
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt),
    ensures
        point_ok(exit(own), ev.args, k.outputs[o].view, pt),
        view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == view_scalar(
            cx,
            exit(own),
            ev.args,
            k.outputs[o].view,
            pt,
        ),
{
    let (args, to, n1, m1) = (ev.args, k.outputs[o].view, exit(ev), exit(own));
    let reads = views_footprint(entry(ev), args, k.events[0].reads);
    let writes = views_write_bytes(entry(ev), args, k.events[0].writes);
    assert(agree_on(n1, m1, reads) && agree_on(n1, m1, writes)) by {
        reveal(look_alike);
    }
    assert(agree_on(n1, m1, view_index_words(args, to))) by {
        lemma_named_open(k, ev, o);
        lemma_agree_part(n1, m1, reads, view_index_words(args, to));
    }
    lemma_point_alike(n1, m1, args, to, pt);
    let bytes = cells_bytes(n1, args, pt, to.cells);
    assert forall|x: Addr| #[trigger] bytes.contains(x) implies writes.contains(x) by {
        lemma_named_open(k, ev, o);
        assert(point_ok(exit(ev), ev.args, k.outputs[o].view, pt));
    }
    lemma_agree_part(n1, m1, writes, bytes);
    lemma_scalar_alike(cx, n1, m1, args, to, pt);
}

/// What `copies_exact` says of one point of output `o`.
#[verifier::opaque]
spec fn exact_there(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    (i, o): (int, int),
    pt: Point,
) -> bool {
    let from = k.inputs[copy_source(k, o)];
    let told = member_tensor(cx, entry(ev), ev.args, from, i, pt[1]);
    0 <= pt[1] < member_count(entry(ev), ev.args, from, i) && told is Some ==> 0 <= pt[2]
        < told->0.len() && view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == Some(
        Scalar::Finite(told->0[pt[2]]),
    )
}

/// One point of a copy that is exact.
proof fn lemma_exact_there(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    (i, o): (int, int),
    pt: Point,
)
    requires
        copies_exact(cx, k, ev, i),
        0 <= o < k.outputs.len(),
        0 <= copy_source(k, o) < k.inputs.len(),
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt),
        pt.len() >= 3 && pt[0] == i,
    ensures
        exact_there(cx, k, ev, (i, o), pt),
{
    reveal(exact_there);
}

/// So a point that is exact in one is so in the other.
proof fn lemma_exact_moves(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    own: UnitEvent,
    (i, o): (int, int),
    pt: Point,
)
    requires
        0 <= o < k.outputs.len(),
        0 <= copy_source(k, o) < k.inputs.len(),
        look_alike(k, ev, own),
        copy_is_named(k, ev, o),
        0 <= i < item_count(entry(ev), ev.args, k),
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt),
        exact_there(cx, k, own, (i, o), pt),
    ensures
        exact_there(cx, k, ev, (i, o), pt),
{
    let port = k.inputs[copy_source(k, o)];
    let reads = views_footprint(entry(ev), ev.args, k.events[0].reads);
    assert(own.args == ev.args && agree_on(entry(ev), entry(own), reads)) by {
        reveal(look_alike);
    }
    lemma_counts_alike(k, ev, own, i, o);
    lemma_port_named(k, ev, o);
    lemma_member_alike(cx, entry(ev), entry(own), ev.args, port, reads, (i, pt[1]));
    lemma_stored_alike(cx, k, ev, own, o, pt);
    reveal(exact_there);
}

/// **A copy that is exact in one memory is so in the other**, if the two look alike where the event
/// looks, and the event names the copy.
proof fn lemma_copy_alike(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    own: UnitEvent,
    i: int,
    o: int,
)
    requires
        look_alike(k, ev, own),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= o < k.outputs.len(),
        0 <= copy_source(k, o) < k.inputs.len(),
        copy_is_named(k, ev, o),
        0 <= i < item_count(entry(own), ev.args, k) ==> copies_exact(cx, k, own, i),
    ensures
        output_exact(cx, k, ev, i, o),
{
    lemma_counts_alike(k, ev, own, i, o);
    assert(own.args == ev.args) by {
        reveal(look_alike);
    }
    assert forall|pt: Point|
        #![trigger point_ok(exit(ev), ev.args, k.outputs[o].view, pt)]
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt) && pt.len() >= 3 && pt[0]
            == i implies exact_there(cx, k, ev, (i, o), pt) by {
        lemma_stored_alike(cx, k, ev, own, o, pt);
        lemma_exact_there(cx, k, own, (i, o), pt);
        lemma_exact_moves(cx, k, ev, own, (i, o), pt);
    }
    reveal(exact_there);
    reveal(output_exact);
}

/// **A program is right in what it copies**, if its text meets the contract, and the compiler and
/// the chips keep what the text means.
pub proof fn theorem_copies_right(
    d: ProgramData,
    p: Program,
    k: KernelContract,
    sem: Sem,
    rd: ByteReading,
    ops: Seq<RegisteredSpecWire>,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
)
    requires
        meets_unit(p, k, sem, rd, ops),
        file_keeps_meaning(p, rd, d.file, gave(file_ran)),
        one_program(d, p),
        one_border(p),
        new_named_whole(p, k),
    ensures
        copies_right(d, k, rd.codecs, file_ran),
{
    assert(one_launch(k) && bytes_right(p, k, rd)) by {
        reveal(meets_unit);
    }
    assert forall|
        ran: RanLists,
        laid: Seq<Laid>,
        on: LaunchAt,
        l: LaunchNote,
        ev: UnitEvent,
        i: int,
        o: int,
    |
        file_ran(d.file, ran) && on.m == mem_of(laid) && #[trigger] receives(
            k.events[0],
            ev.args,
            on,
        ) && #[trigger] lies_right(d, on, l, ran) && #[trigger] ran_as(
            k,
            ev,
            run_of_launch(d, laid, l),
        ) && 0 <= i < item_count(entry(ev), ev.args, k) && 0 <= o < k.outputs.len()
            && is_whole_copy(d, k, ev, o) implies #[trigger] output_exact(
        rd.codecs,
        k,
        ev,
        i,
        o,
    ) by {
        let made = MadeLaunch { args: ev.args, on, note: l, ran, laid };
        let run = run_of_launch(d, laid, l);
        theorem_one_launch(d, p, k, rd, file_ran, made);
        assert(d.in_place.len() == d.gives.len()) by {
            reveal(one_memory);
        }
        lemma_launch_hands_over(d, laid, on, l, ran);
        lemma_ran_alike(k, ev, run);
        theorem_launch_meets(d, p, k, rd, file_ran, made);
        let own = unit_of(p, k, ev.args, on.m, mem_of(run.after()), IMap::empty());
        assert(0 <= i < item_count(entry(own), ev.args, k) ==> copies_exact(rd.codecs, k, own, i))
            by {
            reveal(meets_frame);
            assert(all_int_pre(k, own));
        }
        assert(look_alike(k, ev, own)) by {
            reveal(look_alike);
        }
        lemma_copy_alike(rd.codecs, k, ev, own, i, o);
    }
    reveal(copies_right);
}

} // verus!
