//! **An output's view is the array that is left** (`Lowered::outputs_owed`): after the run a
//! contract reads by it just the numbers of the output's source.
//!
//! It goes as a port's proof does ([`crate::proofs::ports`]), from the other end. The view reads a
//! run of rows ([`crate::proofs::ports::RowRun`]). `leaves` says that what the program puts at the
//! run's places are the source's numbers, whichever chip's bytes are taken. Then each number is a
//! real one in the run's format, or the same as bits: an array that comes back in place travels as
//! integers.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::*, means, num::*, ops::*, requests::nodes_up_to, unit::launch_of, RunStart,
};
use crate::proofs::ports::RowRun;
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::ArrayIn, compose::*, ports::*, rows::*, words::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{Scalar, Tensor};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the view reads
/// Number `e` of item `i` of the run is `q` in memory `m`.
// verus-lint: allow(no-new-open-spec): one number, which both halves of an output's proof name
pub open spec fn reads_number(
    rd: ByteReading,
    at: RowRun,
    m: Mem,
    args: Args,
    i: int,
    e: int,
    q: real,
) -> bool {
    bytes_in(at, m, args, i, e) matches Some(bs) && float_of(rd, at.array.element, bs)
        == HloNum::Real(q)
}

/// What a contract reads at a number's point.
proof fn lemma_point_reads(rd: ByteReading, m: Mem, args: Args, v: View, at: RowRun, i: int, e: int)
    requires
        stands_in(as_port(v), rd, at),
        in_items(v, args, point_of(i, e)),
        args.base.contains_key(at.array.buffer),
        0 <= e < at.count,
    ensures
        view_scalar(rd.codecs, m, args, v, point_of(i, e)) == match bytes_in(at, m, args, i, e) {
            Some(bs) => Some((rd.codecs.decode)((rd.codec)(at.array.element), 0, seq![bs])),
            None => None,
        },
{
    let pt = point_of(i, e);
    lemma_at_cell(rd, m, args, as_port(v), at, i, e);
    assert(eval_linear(args, pt, v.lane) == Some(0int) && v.codec == (rd.codec)(at.array.element))
        by {
        reveal(stands_in);
    }
    lemma_one_cell(rd.codecs, m, args, v, pt);
}

/// **An output whose view reads a run holds a tensor**, if each number of the item's row of it is
/// the tensor's.
pub proof fn lemma_view_holds(
    rd: ByteReading,
    m: Mem,
    args: Args,
    out: Output,
    at: RowRun,
    i: int,
    want: Tensor,
)
    requires
        stands_in(as_port(out.view), rd, at),
        args.base.contains_key(at.array.buffer),
        want.len() == at.count,
        forall|e: int|
            0 <= e < at.count ==> #[trigger] reads_number(rd, at, m, args, i, e, want[e]),
    ensures
        output_stored(rd.codecs, m, args, out, i, seq![want]),
{
    let (v, vals) = (out.view, seq![want]);
    assert forall|pt: Point| #[trigger]
        point_ok(m, args, v, pt) && pt.len() >= 3 && pt[0] == i implies 0 <= pt[1] < vals.len() && 0
        <= pt[2] < vals[pt[1]].len() && view_scalar(rd.codecs, m, args, v, pt) == Some(
        Scalar::Finite(vals[pt[1]][pt[2]]),
    ) by {
        lemma_point_of_run(rd, m, args, v, at, pt);
        assert(reads_number(rd, at, m, args, i, pt[2], want[pt[2]]));
        lemma_point_reads(rd, m, args, v, at, i, pt[2]);
    }
}

/// The view as a port of one member an item: a view that is written reads as one that is read.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each output's proof names
pub open spec fn as_port(v: View) -> Port {
    port(
        v,
        Affine {
            linear: Linear { constant: 1, terms: Seq::empty(), stride_terms: Seq::empty() },
            words: Seq::empty(),
        },
    )
}

/// A point of such a view is an item, its one member and an element.
pub(crate) proof fn lemma_point_of_run(
    rd: ByteReading,
    m: Mem,
    args: Args,
    v: View,
    at: RowRun,
    pt: Point,
)
    requires
        stands_in(as_port(v), rd, at),
        point_ok(m, args, v, pt),
    ensures
        0 <= pt[2] < at.count,
        pt == point_of(pt[0], pt[2]),
        in_items(v, args, pt),
{
    reveal(stands_in);
    assert(pt.len() == 3);
    assert(eval_linear(args, pt, v.bounds[0]) is Some);
    assert(eval_linear(args, pt, v.bounds[1]) == Some(1int));
    assert(eval_linear(args, pt, v.bounds[2]) == Some(at.count as int));
    assert(pt =~= point_of(pt[0], pt[2]));
}

// ---------------------------------------------------------------- What the program leaves
/// What a chip has for the number `q` in format `f`: the number itself in an array of that format,
/// a float or an integer, or in an array of integers the bits of a float.
// verus-lint: allow(no-new-open-spec): one number, which both halves of an output's proof name
pub open spec fn is_number(n: HloNum, e: Element, f: Element, q: real) -> bool {
    n == HloNum::Held(f, q) || (e == f && is_known(e, n) && real_of(n) == q)
}

/// The tensor that output `o` of item `i` is to hold.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each output's proof names
pub open spec fn wanted(u: Lowered, r: ProgramLaunch, i: int, o: int) -> Seq<Tensor> {
    operand_vals(
        u.k,
        u.unit(r),
        item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0,
        i,
        u.k.outputs[o].source,
    )
}

/// **At the places of the run the program leaves the numbers `want` of item `i`** in result `g`:
/// whichever chip that has the result is asked, and at whichever index of its output the number's
/// place is.
#[verifier::opaque]
pub open spec fn leaves(
    u: Lowered,
    r: ProgramLaunch,
    g: int,
    at: RowRun,
    i: int,
    want: Tensor,
) -> bool {
    let a = u.p.gives[g].array;
    forall|c: int, v: int, x: HloIndex, e: int|
        #![trigger (u.p.outputs[v](u.start(r)).at)(c, x), number_at(at, i, e)]
        0 <= c < u.p.chips && lies_on(a, c) && 0 <= v < u.p.outputs.len() && v < those_on(
            given_arrays(u.p),
            c,
        ).len() && those_on(given_arrays(u.p), c)[v] == g && inside(own_type(a).shape, x) && 0 <= e
            < at.count && flat(a.ty.shape, whole_index(a, u.p.chips as int, c, x)) == number_at(
            at,
            i,
            e,
        ) ==> is_number(
            (u.p.outputs[v](u.start(r)).at)(c, x),
            a.ty.element,
            at.array.element,
            want[e],
        )
}

/// The run's places for item `i` are in result `g`, which lies where the run's array does and has
/// numbers of its width.
#[verifier::opaque]
pub open spec fn lies_in(u: Lowered, r: ProgramLaunch, g: int, at: RowRun, i: int) -> bool {
    let a = u.p.gives[g].array;
    &&& 0 <= g < u.p.gives.len() && width(a.ty.element) == width(at.array.element)
    &&& given_at(u.p, launch_of(u.k), r.args, r.m0, g) == Some(at.array.begins(r.args))
    &&& r.args.base.contains_key(at.array.buffer)
    &&& forall|e: int|
        0 <= e < at.count ==> 0 <= #[trigger] number_at(at, i, e) < volume(a.ty.shape)
}

/// One number that the run left.
proof fn lemma_number_left(
    u: Lowered,
    r: ProgramLaunch,
    g: int,
    at: RowRun,
    i: int,
    want: Tensor,
    e: int,
)
    requires
        u.happened(r),
        lies_in(u, r, g, at, i),
        leaves(u, r, g, at, i, want),
        has_numbers(u.rd, at.array.element),
        0 <= e < at.count,
    ensures
        reads_number(u.rd, at, r.m1, r.args, i, e, want[e]),
{
    let (a, l, w, n) = (u.p.gives[g].array, launch_of(u.k), u.start(r), number_at(at, i, e));
    assert(0 <= g < u.p.gives.len() && 0 <= n < volume(a.ty.shape) && width(a.ty.element) == width(
        at.array.element,
    ) && given_at(u.p, l, r.args, r.m0, g) == Some(at.array.begins(r.args))) by {
        reveal(lies_in);
    }
    let bytes = element_bytes(
        r.m1,
        given_at(u.p, l, r.args, r.m0, g)->0,
        u.p.gives[g].array.ty.element,
        n,
    );
    assert(bytes is Some && exists|by: (int, int, HloIndex)| #[trigger]
        left_by(u.p, w, u.rd, g, n, bytes->0, by)) by {
        reveal(Lowered::happened);
        reveal(ran_by);
    }
    assert(bytes == bytes_in(at, r.m1, r.args, i, e));
    let by = choose|by: (int, int, HloIndex)| #[trigger] left_by(u.p, w, u.rd, g, n, bytes->0, by);
    let made = (u.p.outputs[by.1](w).at)(by.0, by.2);
    assert(holds_element(u.rd, a.ty.element, made, bytes->0) && is_number(
        made,
        a.ty.element,
        at.array.element,
        want[e],
    )) by {
        reveal(left_by);
        reveal(leaves);
    }
    if made != HloNum::Held(at.array.element, want[e]) {
        lemma_number_held(u.rd, at.array.element, made, bytes->0);
    }
}

/// **Output `o` holds item `i`'s value**, where the program leaves its numbers at the places that
/// the output's view reads.
pub proof fn lemma_output_left(
    u: Lowered,
    r: ProgramLaunch,
    g: int,
    at: RowRun,
    i: int,
    o: int,
    want: Tensor,
)
    requires
        u.happened(r),
        u.rd.codecs == u.sem.codecs,
        has_numbers(u.rd, at.array.element),
        stands_in(as_port(u.k.outputs[o].view), u.rd, at),
        lies_in(u, r, g, at, i),
        leaves(u, r, g, at, i, want),
        want.len() == at.count,
        wanted(u, r, i, o) == seq![want],
    ensures
        u.output_holds(r, i, o),
{
    assert forall|e: int| 0 <= e < at.count implies #[trigger] reads_number(
        u.rd,
        at,
        r.m1,
        r.args,
        i,
        e,
        want[e],
    ) by {
        lemma_number_left(u, r, g, at, i, want, e);
    }
    assert(r.args.base.contains_key(at.array.buffer)) by {
        reveal(lies_in);
    }
    lemma_view_holds(u.rd, r.m1, r.args, u.k.outputs[o], at, i, want);
    reveal(Lowered::output_holds);
}

/// The number of a node's element, in a format that holds it: what a program that stores the node's
/// value itself leaves.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each output's proof names
pub open spec fn node_cell(u: Lowered, r: ProgramLaunch, b: int, i: int, e: int) -> HloNum {
    cell((u.nodes[b].m)(u.start(r)), u.nodes[b].chip, i, e)
}

/// The value of a node whose row its chip knows, as an output wants it.
pub proof fn lemma_node_wanted(u: Lowered, r: ProgramLaunch, i: int, o: int, b: nat)
    requires
        u.k.outputs[o].source == Operand::Body(b),
        b < u.k.body.len(),
        is_row((u.nodes[b as int].m)(u.start(r)), u.nodes[b as int].chip, i),
    ensures
        ({
            let v = (u.nodes[b as int].m)(u.start(r));
            let want = row_of(v, u.nodes[b as int].chip, i);
            &&& wanted(u, r, i, o) == seq![want] && want.len() == v.ty.shape[1]
            &&& forall|e: int|
                0 <= e < v.ty.shape[1] ==> is_known(
                    v.ty.element,
                    #[trigger] node_cell(u, r, b as int, i, e),
                ) && real_of(node_cell(u, r, b as int, i, e)) == want[e]
        }),
{
    reveal(is_row);
    reveal(row_of);
}

// ---------------------------------------------------------------- A whole array of rows
/// Row `i` of value `z` has on chip `c` the numbers `want` in format `f`, or their bits.
#[verifier::opaque]
pub open spec fn has_row(z: HloValue, c: int, i: int, f: Element, want: Tensor) -> bool {
    z.ty.shape.len() == 2 && z.ty.shape[1] == want.len() && forall|e: int|
        0 <= e < want.len() ==> is_number(#[trigger] cell(z, c, i, e), z.ty.element, f, want[e])
}

/// **The bits of a row are the row**: a value of floats, read as integers of their size.
pub proof fn lemma_row_in_bits(w: RunStart, z: HloMeaning, to: Ty, c: int, i: int, want: Tensor)
    requires
        w.exact,
        float_format(z(w).ty.element) && !float_format(to.element) && to.shape == z(w).ty.shape,
        has_row(z(w), c, i, z(w).ty.element, want),
    ensures
        has_row(means::bits_as(z, to)(w), c, i, z(w).ty.element, want),
{
    reveal(has_row);
    reveal(rebitten);
    let bits = means::bits_as(z, to)(w);
    assert forall|e: int| 0 <= e < want.len() implies is_number(
        #[trigger] cell(bits, c, i, e),
        bits.ty.element,
        z(w).ty.element,
        want[e],
    ) by {
        assert(is_number(cell(z(w), c, i, e), z(w).ty.element, z(w).ty.element, want[e]));
    }
}

/// The run of a whole array of rows of `count` numbers.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each output's proof names
pub open spec fn whole_rows(a: ArrayIn, count: nat) -> RowRun {
    RowRun { array: a, row: 0, first: 0, width: count as int, count, shared: false }
}

/// **A result that is all the rows of a value, in the shape of its array, leaves each item its
/// row.** `seen`: the array, in the format that the contract reads there. The array lies whole on
/// the chips that have it, and each of them has the item's numbers.
pub proof fn lemma_whole_rows_left(
    u: Lowered,
    r: ProgramLaunch,
    g: int,
    z: HloMeaning,
    seen: ArrayIn,
    i: int,
    want: Tensor,
)
    requires
        !(u.p.gives[g].array.place is Parts),
        z(u.start(r)).ty.shape.len() == 2 && 0 <= i < z(u.start(r)).ty.shape[0],
        z(u.start(r)).ty.element == u.p.gives[g].array.ty.element,
        volume(u.p.gives[g].array.ty.shape) == z(u.start(r)).ty.shape[0] * z(
            u.start(r),
        ).ty.shape[1],
        forall|c: int, v: int|
            0 <= c < u.p.chips && lies_on(u.p.gives[g].array, c) && 0 <= v < u.p.outputs.len() && v
                < those_on(given_arrays(u.p), c).len() && #[trigger] those_on(
                given_arrays(u.p),
                c,
            )[v] == g ==> u.p.outputs[v] == means::reshape(z, u.p.gives[g].array.ty),
        forall|c: int|
            0 <= c < u.p.chips && lies_on(u.p.gives[g].array, c) ==> #[trigger] has_row(
                z(u.start(r)),
                c,
                i,
                seen.element,
                want,
            ),
    ensures
        leaves(u, r, g, whole_rows(seen, want.len()), i, want),
{
    let f = seen.element;
    let (a, w, at) = (u.p.gives[g].array, u.start(r), whole_rows(seen, want.len()));
    let rows = z(w).ty.shape;
    assert(w.exact) by {
        reveal(world);
    }
    assert forall|c: int, v: int, x: HloIndex, e: int|
        #![trigger (u.p.outputs[v](w).at)(c, x), number_at(at, i, e)]
        0 <= c < u.p.chips && lies_on(a, c) && 0 <= v < u.p.outputs.len() && v < those_on(
            given_arrays(u.p),
            c,
        ).len() && those_on(given_arrays(u.p), c)[v] == g && inside(own_type(a).shape, x) && 0 <= e
            < at.count && flat(a.ty.shape, whole_index(a, u.p.chips as int, c, x)) == number_at(
            at,
            i,
            e,
        ) implies is_number((u.p.outputs[v](w).at)(c, x), a.ty.element, f, want[e]) by {
        assert(has_row(z(w), c, i, f, want));
        assert(rows.len() == 2 && rows[1] == want.len()) by {
            reveal(has_row);
        }
        assert(rows =~= seq![rows[0], rows[1]]);
        crate::proofs::indices::lemma_two(rows[0], rows[1], i, e);
        assert(flat(a.ty.shape, x) == i * rows[1] + e);
        assert((u.p.outputs[v](w).at)(c, x) == cell(z(w), c, i, e));
        reveal(has_row);
    }
    reveal(leaves);
}

/// Where an output of a node's value lies: the run that its view reads, and which result of the
/// program has it.
pub ghost struct OutputPlace {
    /// The run.
    pub at: RowRun,
    /// The result.
    pub result: int,
}

/// **Output `o` stands at `place`**: it is the value of a node, its view reads the place's run, and
/// for every item whose node is known the program leaves the node's row there.
#[verifier::opaque]
pub open spec fn output_stands(u: Lowered, o: int, place: OutputPlace) -> bool {
    let at = place.at;
    &&& has_numbers(u.rd, at.array.element) && stands_in(as_port(u.k.outputs[o].view), u.rd, at)
    &&& u.k.outputs[o].source matches Operand::Body(b) && b < u.k.body.len() && forall|
        r: ProgramLaunch,
        i: int,
    | #[trigger]
        u.node_known(r, i, b as int) && u.happened(r) && u.item(r, i) ==> {
            let v = (u.nodes[b as int].m)(u.start(r));
            &&& v.ty.shape[1] == at.count && lies_in(u, r, place.result, at, i)
            &&& leaves(u, r, place.result, at, i, row_of(v, u.nodes[b as int].chip, i))
        }
}

/// **What such an output owes.**
pub proof fn lemma_output_stands(u: Lowered, o: int, place: OutputPlace)
    requires
        u.rd.codecs == u.sem.codecs,
        output_stands(u, o, place),
    ensures
        u.output_owed(o),
{
    reveal(Lowered::output_owed);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.request_known(
            r,
            i,
            nodes_up_to(u.k.outputs[o].source),
        ) implies #[trigger] u.output_holds(r, i, o) by {
        reveal(output_stands);
        let b = u.k.outputs[o].source->Body_0;
        assert(u.request_known(r, i, b as int + 1)) by {
            reveal(nodes_up_to);
        }
        lemma_known_with(u, r, i, b as int);
        let want = row_of((u.nodes[b as int].m)(u.start(r)), u.nodes[b as int].chip, i);
        lemma_node_wanted(u, r, i, o, b);
        lemma_output_left(u, r, place.result, place.at, i, o, want);
    }
}

} // verus!
