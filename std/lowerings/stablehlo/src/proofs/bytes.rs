//! **The byte half of the statement** (`theorem_bytes`): nothing but what the contract names is
//! written, and copies are exact, whatever a chip made of the floats.
//!
//! It rests on one thing: an integer that comes out of a program is known to the bit
//! (`lemma_bits_arrive`). So an element that no write view names has to come back as the integer
//! that was there, and an element that the unit copies as the integer that it was copied from.
//!
//! What is not proved of a unit is a condition of the theorem, by name:
//! - `rest_comes_back`: an element that no write view names is one of an array that comes back in
//!   place, and the program makes of it the integer that was there. So a result in a place of its
//!   own is named whole;
//! - `copies_land`: each number that the unit copies is made as the integer that its port has;
//! - `ints_left`: the integer facts that the contract gives afterwards.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Module, Ty};
use crate::meaning::border::{ByteReading, Program};
use crate::meaning::RunsOwn;
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
#[cfg(verus_keep_ghost)]
use crate::meaning::border::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::unit::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::store::{lemma_patterns, lemma_same_number};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits};
use coral_spec::execution::kernel_contract::KernelContract;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Scalar, Tensor};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_nonnegative;
use vstd::prelude::*;

verus! {

/// A program for a unit, and how bytes are read: what the byte half speaks of.
pub ghost struct UnitBytes {
    /// The program.
    pub p: Program,
    /// The unit's contract.
    pub k: KernelContract,
    /// How bytes are read.
    pub rd: ByteReading,
    /// Whether the run is the one whose floats are exact. The byte half is about the other, of
    /// which nothing is said of the floats; an integer is one in both.
    pub exact: bool,
}

/// One launch of it.
pub ghost struct ByteLaunch {
    /// The arguments.
    pub args: Args,
    /// Memory before.
    pub m0: Mem,
    /// Memory after.
    pub m1: Mem,
    /// What the run has of its own.
    pub own: RunsOwn,
}

impl UnitBytes {
    /// The launch is one that the statement speaks of: its arrays have places, and the contract's
    /// integer facts hold.
    #[verifier::opaque]
    pub open spec fn starts(self, args: Args, m0: Mem) -> bool {
        launched(self.p, self.k, args, m0)
    }

    /// The program ran.
    #[verifier::opaque]
    pub open spec fn happened(self, r: ByteLaunch) -> bool {
        self.starts(r.args, r.m0) && is_own(r.own) && ran_by(
            self.p,
            self.rd,
            launch_of(self.k),
            r.args,
            (r.m0, r.m1),
            self.exact,
            r.own,
        )
    }

    /// The run as the unit's execution.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn unit(self, r: ByteLaunch) -> UnitEvent {
        unit_of(self.p, self.k, r.args, r.m0, r.m1, IMap::empty())
    }

    /// Result `g` has an element `x`.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn has_element(self, g: int, x: int) -> bool {
        0 <= g < self.p.gives.len() && 0 <= x < volume(self.p.gives[g].array.ty.shape)
    }

    /// The type of the elements of result `g`.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn element(self, g: int) -> Element {
        self.p.gives[g].array.ty.element
    }

    /// The first byte of element `x` of result `g`.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn at(self, args: Args, m0: Mem, g: int, x: int) -> Addr {
        addr_plus(given_at(self.p, launch_of(self.k), args, m0, g)->0, x * width(self.element(g)))
    }

    /// The bytes of element `x` of result `g` in memory `m`, one of the two of a launch at `m0`.
    // verus-lint: allow(bytes): what a launch leaves is bytes, and that they are kept is what this file proves
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn bytes_in(self, args: Args, m0: Mem, m: Mem, g: int, x: int) -> Option<
        Seq<u8>,
    > {
        element_bytes(m, given_at(self.p, launch_of(self.k), args, m0, g)->0, self.element(g), x)
    }

    /// Chip `by.0` has element `x` of result `g`, as output `by.1` of the text at index `by.2`.
    #[verifier::opaque]
    pub open spec fn stands_at(self, g: int, x: int, by: (int, int, HloIndex)) -> bool {
        let (c, v, i) = by;
        let a = self.p.gives[g].array;
        &&& 0 <= c < self.p.chips && lies_on(a, c)
        &&& 0 <= v < self.p.outputs.len() && v < those_on(given_arrays(self.p), c).len()
        &&& those_on(given_arrays(self.p), c)[v] == g
        &&& inside(own_type(a).shape, i)
        &&& flat(a.ty.shape, whole_index(a, self.p.chips as int, c, i)) == x
    }

    /// What a launch at `m0` starts from, where the run has this of its own.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn start(self, args: Args, m0: Mem, own: RunsOwn) -> RunStart {
        world(self.p, self.rd, launch_of(self.k), args, m0, self.exact, own)
    }

    /// **Each chip that has element `x` of result `g` makes the integer whose bytes are `b`**,
    /// whatever the run has of its own.
    // verus-lint: allow(bytes): what a launch leaves is bytes, and that they are kept is what this file proves
    #[verifier::opaque]
    pub open spec fn makes_bits(self, args: Args, m0: Mem, g: int, x: int, b: Seq<u8>) -> bool {
        let e = self.element(g);
        &&& !float_format(e) && !(e is Bool) && b.len() == width(e)
        &&& forall|by: (int, int, HloIndex), own: RunsOwn| #[trigger]
            self.stands_at(g, x, by) && #[trigger] is_own(own) ==> (self.p.outputs[by.1](
                self.start(args, m0, own),
            ).at)(by.0, by.2) == element_of(self.rd, e, b)
    }

    /// The event may write each byte of element `x` of result `g`.
    #[verifier::opaque]
    pub open spec fn is_named(self, args: Args, m0: Mem, g: int, x: int) -> bool {
        forall|j: int|
            0 <= j < width(self.element(g)) ==> views_write_bytes(
                m0,
                args,
                self.k.events[0].writes,
            ).contains(#[trigger] addr_plus(self.at(args, m0, g, x), j))
    }

    /// Result `g`, if it is written over an argument, is an array of that argument's type.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn fits_back(self, g: int) -> bool {
        self.p.gives[g].into matches ResultPlace::InPlace(t) ==> 0 <= t < self.p.takes.len()
            && self.p.takes[t].array.ty == self.p.gives[g].array.ty
    }

    /// Each result does: every finished module has it so (`lemma_finished_fits`).
    #[verifier::opaque]
    pub open spec fn all_fit_back(self) -> bool {
        forall|g: int| 0 <= g < self.p.gives.len() ==> #[trigger] self.fits_back(g)
    }

    /// **What the results owe**: an element that no write view names is one of an array that comes
    /// back in place, and comes back as the integer that was there.
    #[verifier::opaque]
    pub open spec fn rest_comes_back(self) -> bool {
        forall|args: Args, m0: Mem, g: int, x: int|
            self.starts(args, m0) && self.has_element(g, x) && !#[trigger] self.is_named(
                args,
                m0,
                g,
                x,
            ) ==> self.p.gives[g].into is InPlace && (self.bytes_in(
                args,
                m0,
                m0,
                g,
                x,
            ) matches Some(b) ==> self.makes_bits(args, m0, g, x, b))
    }

    /// Point `pt` of output `o`, which copies port `q`, is element `x` of result `g`, made as the
    /// integer that the port's element has; the two are read alike.
    #[verifier::opaque]
    pub open spec fn lands_at(
        self,
        r: ByteLaunch,
        o: int,
        q: int,
        pt: Point,
        g: int,
        x: int,
    ) -> bool {
        let (out, port) = (self.k.outputs[o].view, self.k.inputs[q]);
        let from = elem_point(r.m0, r.args, port.view, pt[0], pt[1], pt[2]);
        &&& self.has_element(g, x)
        &&& out.cells.len() == 1 && out.cells[0].dtype.width == width(self.element(g))
        &&& cell_addr(r.m1, r.args, pt, out.cells[0]) == Some(self.at(r.args, r.m0, g, x))
        &&& from is Some && !zero_at(r.m0, r.args, port, from->0) && port.view.cells.len() == 1
        &&& cell_value(r.m0, r.args, from->0, port.view.cells[0]) matches Some(b)
            ==> self.makes_bits(r.args, r.m0, g, x, b)
        &&& out.codec == port.view.codec
        &&& eval_linear(r.args, pt, out.lane) is Some
        &&& eval_linear(r.args, pt, out.lane) == eval_linear(r.args, from->0, port.view.lane)
    }

    /// The unit has item `i`, and port `q` has its member `j`.
    // verus-lint: allow(no-new-open-spec): the skeleton's words, which each piece's proof unfolds
    pub open spec fn has_member(self, r: ByteLaunch, q: int, i: int, j: int) -> bool {
        0 <= i < item_count(r.m0, r.args, self.k) && 0 <= j < member_count(
            r.m0,
            r.args,
            self.k.inputs[q],
            i,
        )
    }

    /// `pt` is a point of output `o` for a member that port `q` has, all of it numbers. A row that
    /// a word names has none where the word names no row, and nothing is asked of such a copy.
    #[verifier::opaque]
    pub open spec fn copies(self, r: ByteLaunch, o: int, q: int, pt: Point) -> bool {
        &&& 0 <= o < self.k.outputs.len() && q == copy_source(self.k, o) && 0 <= q
            < self.k.inputs.len()
        &&& point_ok(r.m1, r.args, self.k.outputs[o].view, pt) && pt.len() >= 3
        &&& self.has_member(r, q, pt[0], pt[1])
        &&& member_tensor(self.rd.codecs, r.m0, r.args, self.k.inputs[q], pt[0], pt[1]) is Some
    }

    /// **What the copies owe**: each element that an output copies is one of its port's, and lands.
    #[verifier::opaque]
    pub open spec fn copies_land(self) -> bool {
        forall|r: ByteLaunch, o: int, q: int, pt: Point|
            self.happened(r) && #[trigger] self.copies(r, o, q, pt) ==> 0 <= pt[2] < member_len(
                r.args,
                self.k.inputs[q].view,
                pt[0],
                pt[1],
            ) && exists|g: int, x: int| #[trigger] self.lands_at(r, o, q, pt, g, x)
    }

    /// **What the integer facts afterwards owe.** A contract that gives none owes nothing
    /// (`lemma_no_ints`).
    #[verifier::opaque]
    pub open spec fn ints_left(self) -> bool {
        forall|r: ByteLaunch| #[trigger]
            self.happened(r) ==> ints_hold(self.k.events[0].int_post, r.m1, r.args)
    }
}

// ---------------------------------------------------------------- An integer is known to the bit
/// **Two strings of bytes that are one integer are one.**
pub proof fn lemma_same_bytes(rd: ByteReading, e: Element, a: Seq<u8>, b: Seq<u8>)
    requires
        !float_format(e) && !(e is Bool),
        a.len() == width(e) && b.len() == width(e),
        element_of(rd, e, a) == element_of(rd, e, b),
    ensures
        a == b,
        element_of(rd, e, a) is Int,
{
    lemma_patterns(e, a);
    lemma_patterns(e, b);
    lemma_same_number(a, b);
}

/// **An integer that every chip makes arrives as its bytes.**
pub proof fn lemma_bits_arrive(u: UnitBytes, r: ByteLaunch, g: int, x: int, b: Seq<u8>)
    requires
        u.happened(r),
        u.has_element(g, x),
        u.makes_bits(r.args, r.m0, g, x, b),
    ensures
        u.bytes_in(r.args, r.m0, r.m1, g, x) == Some(b),
{
    reveal(UnitBytes::happened);
    reveal(ran_by);
    reveal(UnitBytes::makes_bits);
    let (l, e) = (launch_of(u.k), u.element(g));
    let w = u.start(r.args, r.m0, r.own);
    let now = u.bytes_in(r.args, r.m0, r.m1, g, x);
    assert(now is Some);
    let by = choose|by: (int, int, HloIndex)| #[trigger] left_by(u.p, w, u.rd, g, x, now->0, by);
    assert(u.stands_at(g, x, by) && holds_element(
        u.rd,
        e,
        (u.p.outputs[by.1](w).at)(by.0, by.2),
        now->0,
    )) by {
        reveal(left_by);
        reveal(UnitBytes::stands_at);
    }
    lemma_same_bytes(u.rd, e, b, b);
    lemma_same_bytes(u.rd, e, now->0, b);
}

// ---------------------------------------------------------------- What is written
/// A shape has no negative number of elements.
proof fn lemma_volume(shape: Seq<u64>)
    ensures
        volume(shape) >= 0,
    decreases shape.len(),
{
    if shape.len() > 0 {
        lemma_volume(shape.drop_last());
        lemma_mul_nonnegative(volume(shape.drop_last()), shape.last() as int);
    }
}

/// A byte of an array is one of an element's.
proof fn lemma_element_of_byte(a: Addr, ty: Ty, y: Addr) -> (r: (int, int))
    requires
        array_bytes(a, ty).contains(y),
    ensures
        0 <= r.0 < volume(ty.shape),
        0 <= r.1 < width(ty.element),
        y == addr_plus(addr_plus(a, r.0 * width(ty.element)), r.1),
{
    lemma_volume(ty.shape);
    let (n, w, d) = (volume(ty.shape), width(ty.element) as int, y.offset - a.offset);
    lemma_mul_nonnegative(n, w);
    let x = d / w;
    let j = d % w;
    lemma_index_digits(d as nat, n as nat, w as nat);
    (x, j)
}

/// What an array held that comes back in place: the launch promises a value in every byte of what
/// the program takes.
proof fn lemma_was_there(u: UnitBytes, args: Args, m0: Mem, g: int, x: int)
    requires
        u.starts(args, m0),
        u.has_element(g, x),
        u.all_fit_back(),
        u.p.gives[g].into is InPlace,
    ensures
        u.bytes_in(args, m0, m0, g, x) is Some,
{
    let l = launch_of(u.k);
    let t = u.p.gives[g].into->InPlace_0;
    assert(u.fits_back(g)) by {
        reveal(UnitBytes::all_fit_back);
    }
    let ty = u.p.takes[t].array.ty;
    let (a, n, w) = (taken_at(u.p, l, args, m0, t)->0, volume(ty.shape), width(ty.element) as int);
    assert(filled(u.p, u.k, args, m0)) by {
        reveal(UnitBytes::starts);
    }
    assert(given_at(u.p, l, args, m0, g) == taken_at(u.p, l, args, m0, t));
    assert forall|j: int| 0 <= j < width(ty.element) implies #[trigger] m0.bytes.contains_key(
        addr_plus(addr_plus(a, x * width(ty.element)), j),
    ) by {
        lemma_digits(x as nat, n as nat, j as nat, w as nat);
        lemma_mul_nonnegative(x, w);
        reveal(filled);
        assert(array_bytes(a, ty).contains(addr_plus(addr_plus(a, x * w), j)));
    }
}

/// Which byte of which element of which result a byte is that the results lie over.
proof fn lemma_byte_of(u: UnitBytes, args: Args, m0: Mem, y: Addr) -> (r: (int, int, int))
    requires
        given_bytes(u.p, launch_of(u.k), args, m0).contains(y),
    ensures
        u.has_element(r.0, r.1),
        0 <= r.2 < width(u.element(r.0)),
        y == addr_plus(u.at(args, m0, r.0, r.1), r.2),
{
    let l = launch_of(u.k);
    reveal(given_bytes);
    let g = choose|g: int|
        0 <= g < u.p.gives.len() && (#[trigger] given_at(u.p, l, args, m0, g)) is Some
            && array_bytes(given_at(u.p, l, args, m0, g)->0, u.p.gives[g].array.ty).contains(y);
    let (x, j) = lemma_element_of_byte(given_at(u.p, l, args, m0, g)->0, u.p.gives[g].array.ty, y);
    (g, x, j)
}

/// An element with a byte that no write view names had a value, and has it still.
proof fn lemma_unnamed_stays(u: UnitBytes, r: ByteLaunch, g: int, x: int, j: int)
    requires
        u.happened(r),
        u.all_fit_back(),
        u.rest_comes_back(),
        u.has_element(g, x),
        0 <= j < width(u.element(g)),
        !views_write_bytes(r.m0, r.args, u.k.events[0].writes).contains(
            addr_plus(u.at(r.args, r.m0, g, x), j),
        ),
    ensures
        u.bytes_in(r.args, r.m0, r.m0, g, x) is Some,
        u.bytes_in(r.args, r.m0, r.m1, g, x) == u.bytes_in(r.args, r.m0, r.m0, g, x),
{
    assert(!u.is_named(r.args, r.m0, g, x)) by {
        reveal(UnitBytes::is_named);
    }
    assert(u.starts(r.args, r.m0)) by {
        reveal(UnitBytes::happened);
    }
    let b = u.bytes_in(r.args, r.m0, r.m0, g, x);
    assert(u.p.gives[g].into is InPlace && (b is Some ==> u.makes_bits(r.args, r.m0, g, x, b->0)))
        by {
        reveal(UnitBytes::rest_comes_back);
    }
    lemma_was_there(u, r.args, r.m0, g, x);
    lemma_bits_arrive(u, r, g, x, b->0);
}

/// Two memories that hold the same `n` bytes at `a` hold the same byte `j` of them.
proof fn lemma_one_of(m0: Mem, m1: Mem, a: Addr, n: nat, j: int)
    requires
        read_bytes(m0, a, n) is Some && read_bytes(m1, a, n) == read_bytes(m0, a, n),
        0 <= j < n,
    ensures
        m0.bytes.contains_key(addr_plus(a, j)) && m1.bytes.contains_key(addr_plus(a, j)),
        m0.bytes[addr_plus(a, j)] == m1.bytes[addr_plus(a, j)],
{
    assert(read_bytes(m0, a, n)->0[j] == m0.bytes[addr_plus(a, j)]);
    assert(read_bytes(m1, a, n)->0[j] == m1.bytes[addr_plus(a, j)]);
}

/// A byte that a result lies over and no write view names is as it was.
proof fn lemma_rest_stays(u: UnitBytes, r: ByteLaunch, y: Addr)
    requires
        u.happened(r),
        u.all_fit_back(),
        u.rest_comes_back(),
        given_bytes(u.p, launch_of(u.k), r.args, r.m0).contains(y),
        !views_write_bytes(r.m0, r.args, u.k.events[0].writes).contains(y),
    ensures
        r.m0.bytes.contains_key(y) && r.m1.bytes.contains_key(y),
        r.m0.bytes[y] == r.m1.bytes[y],
{
    let (g, x, j) = lemma_byte_of(u, r.args, r.m0, y);
    lemma_unnamed_stays(u, r, g, x, j);
    lemma_one_of(r.m0, r.m1, u.at(r.args, r.m0, g, x), width(u.element(g)), j);
}

/// The event's own bytes changed, and no others.
proof fn lemma_written(u: UnitBytes, r: ByteLaunch)
    requires
        u.happened(r),
        u.all_fit_back(),
        u.rest_comes_back(),
    ensures
        same_outside(r.m0, r.m1, execution_of(u.p, u.k, r.args, r.m0, r.m1).stores),
{
    let given = given_bytes(u.p, launch_of(u.k), r.args, r.m0);
    let stores = execution_of(u.p, u.k, r.args, r.m0, r.m1).stores;
    assert(same_outside(r.m0, r.m1, given)) by {
        reveal(UnitBytes::happened);
        reveal(ran_by);
    }
    assert forall|y: Addr| #[trigger] stores.complement().contains(y) implies (
    r.m0.bytes.contains_key(y) <==> r.m1.bytes.contains_key(y)) && (r.m0.bytes.contains_key(y)
        ==> r.m0.bytes[y] == r.m1.bytes[y]) by {
        if given.contains(y) {
            lemma_rest_stays(u, r, y);
        } else {
            assert(given.complement().contains(y));
        }
    }
    assert forall|y: Addr| #[trigger] stores.contains(y) implies r.m1.bytes.contains_key(y) by {
        assert(given.contains(y));
    }
}

// ---------------------------------------------------------------- What is copied
/// A view of one cell a point has the scalar of that cell's bytes, and none without them.
proof fn lemma_one_cell(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v: coral_spec::execution::memory::View,
    pt: Point,
)
    requires
        v.cells.len() == 1,
        eval_linear(args, pt, v.lane) is Some,
    ensures
        view_scalar(cx, m, args, v, pt) == match cell_value(m, args, pt, v.cells[0]) {
            Some(b) => Some((cx.decode)(v.codec, eval_linear(args, pt, v.lane)->0, seq![b])),
            None => None,
        },
{
    let was = cell_value(m, args, pt, v.cells[0]);
    if was is Some {
        assert(Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap())
            =~= seq![was->0]);
    }
}

/// The cell of a copied element that lands has the bytes that the port's cell had.
proof fn lemma_cell_arrives(u: UnitBytes, r: ByteLaunch, o: int, q: int, pt: Point, g: int, x: int)
    requires
        u.happened(r),
        u.lands_at(r, o, q, pt, g, x),
        cell_value(
            r.m0,
            r.args,
            elem_point(r.m0, r.args, u.k.inputs[q].view, pt[0], pt[1], pt[2])->0,
            u.k.inputs[q].view.cells[0],
        ) is Some,
    ensures
        cell_value(r.m1, r.args, pt, u.k.outputs[o].view.cells[0]) == cell_value(
            r.m0,
            r.args,
            elem_point(r.m0, r.args, u.k.inputs[q].view, pt[0], pt[1], pt[2])->0,
            u.k.inputs[q].view.cells[0],
        ),
{
    let port = u.k.inputs[q].view;
    let from = elem_point(r.m0, r.args, port, pt[0], pt[1], pt[2])->0;
    reveal(UnitBytes::lands_at);
    lemma_bits_arrive(u, r, g, x, cell_value(r.m0, r.args, from, port.cells[0])->0);
}

/// A copied element that lands holds what the port held.
pub proof fn lemma_landed(u: UnitBytes, r: ByteLaunch, o: int, q: int, pt: Point, g: int, x: int)
    requires
        u.happened(r),
        u.lands_at(r, o, q, pt, g, x),
        elem_at(u.rd.codecs, r.m0, r.args, u.k.inputs[q], pt[0], pt[1], pt[2]) is Some,
    ensures
        view_scalar(u.rd.codecs, r.m1, r.args, u.k.outputs[o].view, pt) == elem_at(
            u.rd.codecs,
            r.m0,
            r.args,
            u.k.inputs[q],
            pt[0],
            pt[1],
            pt[2],
        ),
{
    let (cx, out, port) = (u.rd.codecs, u.k.outputs[o].view, u.k.inputs[q]);
    let from = elem_point(r.m0, r.args, port.view, pt[0], pt[1], pt[2]);
    assert(from is Some && !zero_at(r.m0, r.args, port, from->0) && port.view.cells.len() == 1
        && out.cells.len() == 1 && out.codec == port.view.codec && eval_linear(
        r.args,
        pt,
        out.lane,
    ) is Some && eval_linear(r.args, pt, out.lane) == eval_linear(r.args, from->0, port.view.lane))
        by {
        reveal(UnitBytes::lands_at);
    }
    lemma_one_cell(cx, r.m0, r.args, port.view, from->0);
    lemma_one_cell(cx, r.m1, r.args, out, pt);
    let was = cell_value(r.m0, r.args, from->0, port.view.cells[0]);
    assert(was is Some);
    lemma_cell_arrives(u, r, o, q, pt, g, x);
}

/// The copies of one item are exact.
proof fn lemma_copied(u: UnitBytes, r: ByteLaunch, i: int)
    requires
        u.happened(r),
        u.copies_land(),
        0 <= i < item_count(r.m0, r.args, u.k),
    ensures
        copies_exact(u.rd.codecs, u.k, u.unit(r), i),
{
    reveal(UnitBytes::copies);
    let (cx, k, ev) = (u.rd.codecs, u.k, u.unit(r));
    assert(entry(ev) == r.m0 && exit(ev) == r.m1);
    assert forall|o: int, pt: Point|
        #![trigger point_ok(exit(ev), ev.args, k.outputs[o].view, pt)]
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len() && point_ok(
            exit(ev),
            ev.args,
            k.outputs[o].view,
            pt,
        ) && pt.len() >= 3 && pt[0] == i && 0 <= pt[1] < member_count(
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            i,
        ) && member_tensor(
            cx,
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            i,
            pt[1],
        ) is Some implies {
        let t = member_tensor(
            cx,
            entry(ev),
            ev.args,
            k.inputs[copy_source(k, o)],
            i,
            pt[1],
        ).unwrap();
        &&& 0 <= pt[2] < t.len()
        &&& view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == Some(
            Scalar::Finite(t[pt[2]]),
        )
    } by {
        let q = copy_source(k, o);
        assert(u.copies(r, o, q, pt));
        assert(0 <= pt[2] < member_len(r.args, k.inputs[q].view, i, pt[1]) && exists|g: int, x: int|
         #[trigger]
            u.lands_at(r, o, q, pt, g, x)) by {
            reveal(UnitBytes::copies_land);
        }
        let (g, x) = choose|g: int, x: int| #[trigger] u.lands_at(r, o, q, pt, g, x);
        let t: Tensor = member_tensor(cx, r.m0, r.args, k.inputs[q], i, pt[1])->0;
        assert(elem_at(cx, r.m0, r.args, k.inputs[q], i, pt[1], pt[2]) == Some(
            Scalar::Finite(t[pt[2]]),
        ));
        lemma_landed(u, r, o, q, pt, g, x);
    }
}

// ---------------------------------------------------------------- The whole
/// A contract that gives no integer facts afterwards owes none.
pub proof fn lemma_no_ints(u: UnitBytes)
    requires
        u.k.events[0].int_post.len() == 0,
    ensures
        u.ints_left(),
{
    reveal(UnitBytes::ints_left);
}

/// A contract whose outputs copy no port owes no copy.
pub proof fn lemma_no_copies(u: UnitBytes)
    requires
        forall|o: int| 0 <= o < u.k.outputs.len() ==> #[trigger] copy_source(u.k, o) < 0,
    ensures
        u.copies_land(),
{
    reveal(UnitBytes::copies_land);
    reveal(UnitBytes::copies);
}

/// Results that the write views name whole owe nothing.
pub proof fn lemma_all_named(u: UnitBytes)
    requires
        forall|args: Args, m0: Mem, g: int, x: int|
            u.starts(args, m0) && u.has_element(g, x) ==> #[trigger] u.is_named(args, m0, g, x),
    ensures
        u.rest_comes_back(),
{
    reveal(UnitBytes::rest_comes_back);
}

/// A finished module's results in place are its arguments' arrays.
pub proof fn lemma_finished_fits(u: UnitBytes, module: Module)
    requires
        module.right(),
        u.p == module.program(),
    ensures
        u.all_fit_back(),
{
    reveal(UnitBytes::all_fit_back);
    lemma_right_gives_back(module);
    assert forall|g: int| 0 <= g < u.p.gives.len() implies #[trigger] u.fits_back(g) by {
        assert(goes_back(module.takes@, module.gives@, g));
        assert(u.p.gives[g] == given_of(module.gives@[g]));
        if let ResultPlace::InPlace(t) = u.p.gives[g].into {
            assert(u.p.takes[t] == taken_of(module.takes@[t]));
        }
    }
}

/// **The event may write every byte of each new result.** The backend asks it: memory of its own
/// that a result gets is the program's to fill.
#[verifier::opaque]
pub open spec fn new_named_whole(p: Program, k: KernelContract) -> bool {
    forall|args: Args, m: Mem, g: int| #[trigger]
        launched(p, k, args, m) && 0 <= g < p.gives.len() && p.gives[g].into is Fresh
            ==> array_bytes(
            (#[trigger] given_at(p, launch_of(k), args, m, g))->0,
            p.gives[g].array.ty,
        ).subset_of(views_write_bytes(m, args, k.events[0].writes))
}

/// It is so where all that no view names comes back: a new result has nothing to come back from.
pub proof fn lemma_new_named_whole(u: UnitBytes)
    requires
        u.rest_comes_back(),
    ensures
        new_named_whole(u.p, u.k),
{
    reveal(new_named_whole);
    assert forall|args: Args, m: Mem, g: int| #[trigger]
        launched(u.p, u.k, args, m) && 0 <= g < u.p.gives.len()
            && u.p.gives[g].into is Fresh implies array_bytes(
        (#[trigger] given_at(u.p, launch_of(u.k), args, m, g))->0,
        u.p.gives[g].array.ty,
    ).subset_of(views_write_bytes(m, args, u.k.events[0].writes)) by {
        let (a, ty) = (given_at(u.p, launch_of(u.k), args, m, g)->0, u.p.gives[g].array.ty);
        let named = views_write_bytes(m, args, u.k.events[0].writes);
        assert(u.starts(args, m)) by {
            reveal(UnitBytes::starts);
        }
        assert forall|y: Addr| #[trigger] array_bytes(a, ty).contains(y) implies named.contains(
            y,
        ) by {
            let (x, j) = lemma_element_of_byte(a, ty, y);
            assert(u.is_named(args, m, g, x)) by {
                reveal(UnitBytes::rest_comes_back);
                assert(u.has_element(g, x));
            }
            reveal(UnitBytes::is_named);
            assert(addr_plus(u.at(args, m, g, x), j) == y);
        }
    }
}

/// **The byte half from its pieces.**
pub proof fn theorem_bytes(u: UnitBytes)
    requires
        !u.exact,
        one_launch(u.k),
        u.all_fit_back(),
        u.rest_comes_back(),
        u.copies_land(),
        u.ints_left(),
    ensures
        bytes_right(u.p, u.k, u.rd),
{
    reveal(bytes_right);
    assert forall|args: Args, m0: Mem, m1: Mem|
        launched(u.p, u.k, args, m0) && #[trigger] ran(
            u.p,
            u.rd,
            launch_of(u.k),
            args,
            m0,
            m1,
            false,
        ) implies meets_frame(u.k, u.rd.codecs, unit_of(u.p, u.k, args, m0, m1, IMap::empty())) by {
        reveal(ran);
        let own = choose|own: RunsOwn|
            is_own(own) && #[trigger] ran_by(u.p, u.rd, launch_of(u.k), args, (m0, m1), false, own);
        let r = ByteLaunch { args, m0, m1, own };
        let ev = u.unit(r);
        reveal(meets_frame);
        assert(u.happened(r)) by {
            reveal(UnitBytes::happened);
            reveal(UnitBytes::starts);
        }
        lemma_written(u, r);
        assert(ints_hold(u.k.events[0].int_post, m1, args)) by {
            reveal(UnitBytes::ints_left);
        }
        assert(event_ok(u.k.events[0], args, ev.events[0]));
        assert forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, u.k) implies #[trigger] copies_exact(
            u.rd.codecs,
            u.k,
            ev,
            i,
        ) by {
            lemma_copied(u, r, i);
        }
    }
}

} // verus!
