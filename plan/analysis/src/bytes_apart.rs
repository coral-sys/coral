//! Two places of a frame that never share a byte. A place is a run of bytes in a buffer, repeated
//! over a view's box: a cell, or an index word of a guard.
//!
//! Two places are apart when their buffers lie on apart tiles, or when they are in one buffer and,
//! for every argument the frame admits, one ends at or before the other's first byte, wherever the
//! two boxes put them. The gap between them is computed with the parameters kept symbolic (`room`),
//! so places that grow with a parameter pass too.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_tiles_apart;
use coral_plan_ir::ids::*;
use crate::inside::*;
use coral_plan_ir::place::*;
use crate::ranges::*;
use crate::room::*;
use coral_graph_ir::steps::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- Statements
/// The `w` bytes from byte `k * l` of buffer `buf`, for every point of the box `bs`.
pub ghost struct Place {
    /// The buffer.
    pub buf: BufferIx,
    /// Its first byte is `k` times this.
    pub l: Linear,
    /// The box: a bound a coordinate.
    pub bs: Seq<Linear>,
    /// Bytes a step of `l`.
    pub k: int,
    /// Its length in bytes.
    pub w: nat,
}

/// The place of cell `c` of view `v`, whose offset loads no word.
// verus-lint: allow(no-new-open-spec): names the fields of one record
pub open spec fn cell_place(c: CellData, v: ViewData) -> Place {
    Place {
        buf: c.buffer,
        l: c.offset.linear.den(),
        bs: linears_den(v.bounds@),
        k: 1,
        w: c.width as nat,
    }
}

/// The place of index word `w` of view `v`.
// verus-lint: allow(no-new-open-spec): names the fields of one record
pub open spec fn word_place(w: WordData, v: ViewData) -> Place {
    let n = word_width(w.kind.den());
    Place { buf: w.buffer, l: w.index.den(), bs: linears_den(v.bounds@), k: n as int, w: n }
}

/// Buffers `x` and `y` are frame buffers on apart tiles.
#[verifier::opaque]
pub open spec fn bufs_apart(f: FrameData, x: BufferIx, y: BufferIx) -> bool {
    x.0 < f.buffers@.len() && y.0 < f.buffers@.len() && tiles_apart(
        f.den(),
        BufferId(x.0 as nat),
        BufferId(y.0 as nat),
    )
}

/// Place `a` ends at or before the first byte of place `b`, at every point of either box, for
/// parameters in `ps`.
#[verifier::opaque]
pub open spec fn ends_before(ps: Seq<Ivl>, a: Place, b: Place) -> bool {
    forall|args: Args, x: Point, y: Point|
        #![trigger at_box(args, x, a.bs), at_box(args, y, b.bs), params_in(args, ps)]
        params_in(args, ps) && at_box(args, x, a.bs) && at_box(args, y, b.bs) ==> {
            &&& eval_linear(args, x, a.l) is Some && eval_linear(args, y, b.l) is Some
            &&& a.k * eval_linear(args, x, a.l)->Some_0 + a.w <= b.k * eval_linear(
                args,
                y,
                b.l,
            )->Some_0
        }
}

/// Places `a` and `b` share no byte: apart tiles, or one buffer and one before the other.
#[verifier::opaque]
pub open spec fn places_apart(f: FrameData, a: Place, b: Place) -> bool {
    bufs_apart(f, a.buf, b.buf) || (a.buf == b.buf && (ends_before(f.params@, a, b) || ends_before(
        f.params@,
        b,
        a,
    )))
}

/// Byte `x` is one of place `p`'s, and lies in its buffer.
#[verifier::opaque]
pub open spec fn in_place(args: Args, f: ArgFrame, p: Place, x: Addr) -> bool {
    let b = BufferId(p.buf.0 as nat);
    &&& buffer_bytes(args, f, b).contains(x)
    &&& exists|pt: Point| #[trigger]
        at_box(args, pt, p.bs) && eval_linear(args, pt, p.l) is Some && byte_range(
            addr_plus(args.base[b], p.k * eval_linear(args, pt, p.l)->Some_0),
            p.w,
        ).contains(x)
}

// ---------------------------------------------------------------- What it gives
/// The bytes of a cell that loads no word are its place's.
pub proof fn lemma_cell_place(
    m: Mem,
    args: Args,
    f: ArgFrame,
    pt: Point,
    c: CellData,
    v: ViewData,
    x: Addr,
)
    requires
        at_box(args, pt, linears_den(v.bounds@)),
        c.offset.words@.len() == 0,
        cell_bytes(m, args, pt, c.den()).contains(x),
        buffer_bytes(args, f, BufferId(c.buffer.0 as nat)).contains(x),
    ensures
        in_place(args, f, cell_place(c, v), x),
{
    reveal(in_place);
    reveal(sum_words);
    let p = cell_place(c, v);
    assert(sum_words(m, args, pt, c.den().offset.words, 0) == Some(0int));
    assert(at_box(args, pt, p.bs) && eval_linear(args, pt, p.l) is Some);
}

/// The bytes of an index word are its place's.
pub proof fn lemma_word_place(args: Args, f: ArgFrame, pt: Point, w: WordData, v: ViewData, x: Addr)
    requires
        at_box(args, pt, linears_den(v.bounds@)),
        word_bytes(args, pt, w.den()).contains(x),
        buffer_bytes(args, f, BufferId(w.buffer.0 as nat)).contains(x),
    ensures
        in_place(args, f, word_place(w, v), x),
{
    reveal(in_place);
    let p = word_place(w, v);
    assert(at_box(args, pt, p.bs) && eval_linear(args, pt, p.l) is Some);
}

/// A byte of a place is not in one that starts after it.
proof fn lemma_before_miss(args: Args, f: FrameData, a: Place, b: Place, x: Addr)
    requires
        params_in(args, f.params@),
        a.buf == b.buf,
        ends_before(f.params@, a, b),
        in_place(args, f.den(), a, x),
    ensures
        !in_place(args, f.den(), b, x),
{
    reveal(in_place);
    reveal(ends_before);
    let base = args.base[BufferId(a.buf.0 as nat)];
    let p = choose|p: Point| #[trigger]
        at_box(args, p, a.bs) && eval_linear(args, p, a.l) is Some && byte_range(
            addr_plus(base, a.k * eval_linear(args, p, a.l)->Some_0),
            a.w,
        ).contains(x);
    if in_place(args, f.den(), b, x) {
        let q = choose|q: Point| #[trigger]
            at_box(args, q, b.bs) && eval_linear(args, q, b.l) is Some && byte_range(
                addr_plus(base, b.k * eval_linear(args, q, b.l)->Some_0),
                b.w,
            ).contains(x);
        assert(a.k * eval_linear(args, p, a.l)->Some_0 + a.w <= b.k * eval_linear(
            args,
            q,
            b.l,
        )->Some_0);
    }
}

/// **Apart places share no byte**, for every argument the frame admits.
pub proof fn lemma_places_miss(
    d: Deployment,
    q: nat,
    args: Args,
    f: FrameData,
    a: Place,
    b: Place,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        places_apart(f, a, b),
        in_place(args, f.den(), a, x),
    ensures
        !in_place(args, f.den(), b, x),
{
    reveal(places_apart);
    if bufs_apart(f, a.buf, b.buf) {
        reveal(bufs_apart);
        reveal(in_place);
        reveal(FrameData::den);
        lemma_tiles_disjoint(d, q, args, BufferId(a.buf.0 as nat), BufferId(b.buf.0 as nat));
    } else {
        lemma_frame_params(d, q, args, f);
        if ends_before(f.params@, a, b) {
            lemma_before_miss(args, f, a, b, x);
        } else if in_place(args, f.den(), b, x) {
            lemma_before_miss(args, f, b, a, x);
        }
    }
}

// ---------------------------------------------------------------- The check
/// A place, as data.
#[derive(Clone, Copy)]
pub struct PlaceRef<'a> {
    /// `Place::buf`.
    pub buf: BufferIx,
    /// `Place::l`.
    pub l: &'a LinearData,
    /// `Place::bs`.
    pub bs: &'a Vec<LinearData>,
    /// `Place::k`.
    pub k: i64,
    /// `Place::w`.
    pub w: u64,
}

impl PlaceRef<'_> {
    /// The place it denotes.
    // verus-lint: allow(no-new-open-spec): names the fields of one record
    pub open spec fn den(self) -> Place {
        Place {
            buf: self.buf,
            l: self.l.den(),
            bs: linears_den(self.bs@),
            k: self.k as int,
            w: self.w as nat,
        }
    }
}

/// `cell_place`, as data.
pub fn cell_place_ref<'a>(c: &'a CellData, v: &'a ViewData) -> (r: PlaceRef<'a>)
    ensures
        r.den() == cell_place(*c, *v),
{
    PlaceRef { buf: c.buffer, l: &c.offset.linear, bs: &v.bounds, k: 1, w: c.width }
}

/// `word_place`, as data.
pub fn word_place_ref<'a>(w: &'a WordData, v: &'a ViewData) -> (r: PlaceRef<'a>)
    ensures
        r.den() == word_place(*w, *v),
{
    let n = kind_width(&w.kind);
    PlaceRef { buf: w.buffer, l: &w.index, bs: &v.bounds, k: n as i64, w: n }
}

/// `ends_before`, soundly: the least gap between the two is not negative.
pub(crate) fn check_ends_before(
    ps: &Vec<Ivl>,
    a: PlaceRef<'_>,
    b: PlaceRef<'_>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> ends_before(ps@, a.den(), b.den()),
{
    if a.w > i64::MAX as u64 || b.k == i64::MIN {
        return false;
    }
    let mut r = zero_room(ps.len());
    let ghost r0 = r;
    if !sub_max(&mut r, b.l, b.bs, -b.k, ps) {
        return false;
    }
    let ghost r1 = r;
    if !sub_max(&mut r, a.l, a.bs, a.k, ps) {
        return false;
    }
    let ghost r2 = r;
    let na = add_steps(a.l.terms.len() as u64, a.l.stride_terms.len() as u64);
    let nb = add_steps(b.l.terms.len() as u64, b.l.stride_terms.len() as u64);
    count(steps, mul_steps(add_steps(1, add_steps(na, nb)), add_steps(1, r.t.len() as u64)));
    if !add_const(&mut r, -(a.w as i64)) {
        return false;
    }
    assert(room_in(r, ps@.len() as int)) by {
        reveal(room_in);
    }
    if !room_left(&r, ps) {
        return false;
    }
    proof {
        reveal(below);
        reveal(ends_before);
        let (x, y) = (a.den(), b.den());
        assert forall|args: Args, p: Point, q: Point|
            #![trigger at_box(args, p, x.bs), at_box(args, q, y.bs), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, p, x.bs) && at_box(args, q, y.bs) implies {
            &&& eval_linear(args, p, x.l) is Some && eval_linear(args, q, y.l) is Some
            &&& x.k * eval_linear(args, p, x.l)->Some_0 + x.w <= y.k * eval_linear(
                args,
                q,
                y.l,
            )->Some_0
        } by {
            let (s, t) = (eval_linear(args, p, x.l)->Some_0, eval_linear(args, q, y.l)->Some_0);
            assert(r1.val(args) <= r0.val(args) - (-y.k) * t);
            assert(r2.val(args) <= r1.val(args) - x.k * s);
            assert(r.val(args) == r2.val(args) - x.w);
            lemma_mul_unary_negation(y.k, t);
        }
    }
    true
}

/// `places_apart`, soundly.
pub fn check_places_apart(f: &FrameData, a: PlaceRef<'_>, b: PlaceRef<'_>, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> places_apart(*f, a.den(), b.den()),
{
    proof {
        reveal(places_apart);
        reveal(bufs_apart);
    }
    if a.buf.0 == b.buf.0 {
        return check_ends_before(&f.params, a, b, steps) || check_ends_before(
            &f.params,
            b,
            a,
            steps,
        );
    }
    a.buf.0 < f.buffers.len() as u64 && b.buf.0 < f.buffers.len() as u64 && check_tiles_apart(
        f,
        a.buf.0,
        b.buf.0,
    )
}

} // verus!
