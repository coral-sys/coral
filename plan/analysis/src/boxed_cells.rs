//! **Two cells that share no byte, whatever points of their boxes are taken** (`cells_miss`).
//! Guards count for nothing here: the codes and the scales of a value are asked for any two
//! elements, and two columns that a kernel only reads at any two rows. Nothing is known but the
//! ranges of the parameters, so a cell whose place a loaded word tells is not taken.
//!
//! In one buffer the answer is the overlap rule's (`overlap::meet_only`, with `Never`). In two
//! buffers it is their tiles'.
//!
//! What each clause is for:
//! - *`told`.* A place that hangs on a parameter or a coordinate that is not there has no bytes,
//!   and would lie apart from all.
//! - *every point of the box, without the guards.* Nobody has to say that a guard holds, or that
//!   its words are there.
//! - *the tiles, for two buffers.* Two buffers of a plan may name the same tiles, so their numbers
//!   say nothing.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::defined::*;
use crate::overlap::answered::Answers;
use crate::overlap::*;
use crate::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_tiles_apart;
#[cfg(verus_keep_ghost)]
use {
    crate::room::at_box,
    coral_plan_ir::place::{lemma_tiles_disjoint, tiles_apart},
    coral_spec::execution::plan_verifier::{args_ok, buffer_bytes, Deployment},
};
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The `width` bytes from byte `by + at` of a buffer, at every point of a box: a cell of a view.
pub ghost struct Boxed {
    /// The box: a bound a coordinate.
    pub bounds: Seq<Linear>,
    /// The buffer.
    pub buffer: BufferId,
    /// The place, in bytes.
    pub at: Affine,
    /// The bytes that its buffer begins behind a start of the asker's.
    pub by: int,
    /// How many bytes.
    pub width: nat,
}

/// Cell `c` over the box of view `v`.
// verus-lint: allow(no-new-open-spec): names the fields of one record
pub open spec fn boxed(v: ViewData, c: CellData) -> Boxed {
    Boxed {
        bounds: linears_den(v.bounds@),
        buffer: c.den().buffer,
        at: c.offset.den(),
        by: 0,
        width: c.width as nat,
    }
}

impl Boxed {
    /// The access it is: no guard.
    // verus-lint: allow(no-new-open-spec): names the fields of one record
    pub open spec fn access(self) -> Access {
        Access {
            bounds: self.bounds,
            guards: Seq::empty(),
            at: self.at,
            factor: 1,
            by: self.by,
            width: self.width,
        }
    }

    /// No word tells its place, which names coordinates of the box and the first `np` parameters
    /// alone.
    // verus-lint: allow(no-new-open-spec): one field test and one opaque part
    pub open spec fn told(self, np: nat) -> bool {
        self.at.words.len() == 0 && linear_known(self.at.linear, self.bounds.len(), np)
    }

    /// Its bytes at point `p`.
    // verus-lint: allow(no-new-open-spec): the core's `cell_bytes`, by one name
    pub open spec fn bytes(self, m: Mem, args: Args, p: Point) -> ISet<Addr> {
        match first_byte(m, args, self.access(), p) {
            Some(x) if args.base.contains_key(self.buffer) => byte_range(
                addr_plus(args.base[self.buffer], x),
                self.width,
            ),
            _ => ISet::empty(),
        }
    }
}

/// **`a` and `b`, counted from one start, share no byte** at any point of the one box and any of
/// the other, for parameters in `ps`.
#[verifier::opaque]
pub open spec fn never_meet(ps: Seq<Ivl>, a: Boxed, b: Boxed) -> bool {
    a.told(ps.len()) && b.told(ps.len()) && meet_only(
        ps,
        Seq::empty(),
        a.access(),
        b.access(),
        Meeting::Never,
    )
}

/// **`a` and `b`, of a plan with frame `f`, share no byte**: in one buffer they never meet, and two
/// buffers have no common tile.
#[verifier::opaque]
pub open spec fn cells_miss(f: FrameData, a: Boxed, b: Boxed) -> bool {
    &&& a.by == 0 && b.by == 0 && a.told(f.params@.len()) && b.told(f.params@.len())
    &&& if a.buffer == b.buffer {
        never_meet(f.params@, a, b)
    } else {
        &&& a.buffer.0 < f.buffers@.len() && b.buffer.0 < f.buffers@.len()
        &&& tiles_apart(f.den(), a.buffer, b.buffer)
    }
}

// ---------------------------------------------------------------- What it says of the bytes
/// **Two such places share no byte**, at a point of each box, for every argument that the frame
/// admits.
pub proof fn lemma_boxed_miss(
    d: Deployment,
    q: nat,
    f: FrameData,
    m: Mem,
    args: Args,
    a: (Boxed, Point),
    b: (Boxed, Point),
)
    requires
        args_ok(d, q, args) && d.plans[q as int].frame == f.den() && params_in(args, f.params@),
        cells_miss(f, a.0, b.0),
        at_box(args, a.1, a.0.bounds) && at_box(args, b.1, b.0.bounds),
        a.0.bytes(m, args, a.1).subset_of(buffer_bytes(args, f.den(), a.0.buffer)),
        b.0.bytes(m, args, b.1).subset_of(buffer_bytes(args, f.den(), b.0.buffer)),
    ensures
        a.0.bytes(m, args, a.1).disjoint(b.0.bytes(m, args, b.1)),
{
    reveal(cells_miss);
    if a.0.buffer == b.0.buffer {
        reveal(never_meet);
        reveal(meet_only);
        let (x, y) = (a.0.access(), b.0.access());
        assert(counts(m, args, x, a.1) && counts(m, args, y, b.1));
        assert(!share(m, args, x, a.1, y, b.1));
    } else {
        reveal(FrameData::den);
        lemma_tiles_disjoint(d, q, args, a.0.buffer, b.0.buffer);
    }
}

/// The bytes of a cell.
pub proof fn lemma_boxed_bytes(m: Mem, args: Args, p: Point)
    ensures
        forall|v: ViewData, c: CellData| #[trigger]
            boxed(v, c).bytes(m, args, p) == cell_bytes(m, args, p, c.den()),
{
    reveal_with_fuel(sum_words, 1);
}

// ---------------------------------------------------------------- Executable
/// `Boxed`, as plan data.
#[derive(Clone, Copy)]
pub struct BoxedRef<'a> {
    /// `Boxed::bounds`.
    pub bounds: &'a Vec<LinearData>,
    /// `Boxed::buffer`.
    pub buffer: u64,
    /// `Boxed::at`.
    pub at: &'a AffineData,
    /// `Boxed::by`.
    pub by: i64,
    /// `Boxed::width`.
    pub width: u64,
}

/// `boxed`, `by` bytes behind a start of the asker's.
pub fn boxed_ref<'a>(v: &'a ViewData, c: &'a CellData, by: i64) -> (r: BoxedRef<'a>)
    ensures
        r.den() == (Boxed { by: by as int, ..boxed(*v, *c) }),
{
    BoxedRef { bounds: &v.bounds, buffer: c.buffer.0, at: &c.offset, by, width: c.width }
}

impl BoxedRef<'_> {
    /// What it denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data
    pub open spec fn den(self) -> Boxed {
        Boxed {
            bounds: linears_den(self.bounds@),
            buffer: BufferId(self.buffer as nat),
            at: self.at.den(),
            by: self.by as int,
            width: self.width as nat,
        }
    }

    /// `Boxed::told`.
    fn check_told(self, np: u64) -> (ok: bool)
        ensures
            ok ==> self.den().told(np as nat),
    {
        self.at.words.is_empty() && check_linear_known(
            &self.at.linear,
            self.bounds.len() as u64,
            np,
        )
    }
}

/// `never_meet`, soundly.
pub fn check_never_meet(
    ps: &Vec<Ivl>,
    a: BoxedRef<'_>,
    b: BoxedRef<'_>,
    asked: &mut Answers,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> never_meet(ps@, a.den(), b.den()),
{
    if !a.check_told(ps.len() as u64) || !b.check_told(ps.len() as u64) {
        return false;
    }
    let (none, known): (Vec<AffineData>, Vec<&AssertData>) = (Vec::new(), Vec::new());
    let (x, y) = (
        AccessRef {
            bounds: a.bounds,
            guards: &none,
            at: a.at,
            factor: 1,
            by: a.by,
            width: a.width,
        },
        AccessRef {
            bounds: b.bounds,
            guards: &none,
            at: b.at,
            factor: 1,
            by: b.by,
            width: b.width,
        },
    );
    proof {
        reveal(never_meet);
        assert(affines_den(none@) =~= Seq::empty());
        assert(listed(known@) =~= Seq::empty());
        assert(x.den() == a.den().access() && y.den() == b.den().access());
    }
    asked.meet_only(ps, &known, (x, y), MeetingRef::Never, steps)
}

/// `cells_miss`, soundly.
pub fn check_cells_miss(
    f: &FrameData,
    a: BoxedRef<'_>,
    b: BoxedRef<'_>,
    asked: &mut Answers,
    steps: &mut u64,
) -> (ok: bool)
    requires
        a.by == 0 && b.by == 0,
    ensures
        ok ==> cells_miss(*f, a.den(), b.den()),
{
    proof {
        reveal(cells_miss);
    }
    if a.buffer != b.buffer {
        let (np, nb) = (f.params.len() as u64, f.buffers.len() as u64);
        return a.check_told(np) && b.check_told(np) && a.buffer < nb && b.buffer < nb
            && check_tiles_apart(f, a.buffer, b.buffer);
    }
    proof {
        reveal(never_meet);
    }
    check_never_meet(&f.params, a, b, asked, steps)
}

} // verus!
