//! **Where can two accesses meet?** The statement is `meet_only`; the check is `check_meet_only`.
//!
//! **An access** (`Access`) is a box of points with guards. At each point that counts it takes
//! `width` bytes from the byte `by + factor * at`: `factor` is 1 for a cell and the width of a word
//! for an index word, whose place is told in words. The offset and the guards may read index words:
//! a row's page out of a table, a token's slot, the owner of a token. **The statement counts from
//! one start and names no buffer.** For two buffers of one allocation `by` carries the distance of
//! their starts, and `lemma_cells_miss` asks for exactly that distance. Buffers of two allocations
//! have none: there the answer comes from the tiles.
//!
//! **What is known:** each parameter is in its range, and the integer facts `pre` hold of the
//! memory in which both accesses are taken. Which facts those are is the caller's to justify: for
//! an output they are the first event's entry facts, for a write between a fact and its reader the
//! event's own and those carried to it. A list that no memory satisfies lets everything pass; that
//! the facts have a source is another check's (`reaching_defs_ok`).
//!
//! **What may be answered** (`Meeting`): they never meet; they meet at one and the same point
//! alone; or, wherever they meet, a term of the one point has the value of a term of the other.
//! `Says` is as strong as its terms: a caller writes them itself and takes none from a plan.
//!
//! What it says, by what a lying plan could do without it:
//! - *`ints_hold(pre)`, and not "the tables are right".* A list that names one place twice, or a
//!   slot on another request's page, is refused because no fact of the plan says otherwise.
//! - *Every pair of points whose guards hold, at every parameter in its range*, not the sizes of
//!   one launch.
//!
//! **What it does not say**, and who has to:
//! - *That a row is there at all.* A guard or a bound may leave out a row; that each stored element
//!   has a point is the coverage check's.
//! - *That the words are written.* A point whose guard or offset reads a word that nobody wrote is
//!   no point of that access. `view_defined` has to stand beside this.
//! - *Two memories.* Both accesses are taken in one. Who has a write at one time and a read at
//!   another has to show that nobody wrote the words between, or that the read's places hang on no
//!   word.
//! - *Parts of a byte.* Two halves of one byte are one place here, as in every check of an output's
//!   form.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use crate::ranges::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

pub mod answered;
pub mod ask;
pub mod drive;
pub mod facts;
pub mod known;
pub mod search;
pub mod terms;

verus! {

// ---------------------------------------------------------------- The statement
/// At each point of the box whose guards hold, the `width` bytes from byte `by + factor * at`.
pub ghost struct Access {
    /// The box: a bound a coordinate.
    pub bounds: Seq<Linear>,
    /// What must hold at a point for it to count.
    pub guards: Seq<Affine>,
    /// The place, in steps of `factor` bytes.
    pub at: Affine,
    /// The bytes of a step.
    pub factor: int,
    /// The bytes in front, from the start that both accesses count from.
    pub by: int,
    /// How many bytes.
    pub width: nat,
}

/// Point `p` counts.
// verus-lint: allow(no-new-open-spec): a word for the box and the guards, which every user of the rule unfolds
pub open spec fn counts(m: Mem, args: Args, a: Access, p: Point) -> bool {
    in_box(args, p, a.bounds.len(), a.bounds) && guards_hold(m, args, p, a.guards)
}

/// The first byte of access `a` at point `p`.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn first_byte(m: Mem, args: Args, a: Access, p: Point) -> Option<int> {
    match eval_affine(m, args, p, a.at) {
        Some(x) => Some(a.by + a.factor * x),
        None => None,
    }
}

/// Access `a` at point `p` and access `b` at point `q` share a byte.
// verus-lint: allow(no-new-open-spec): two comparisons, which every user of the rule unfolds
pub open spec fn share(m: Mem, args: Args, a: Access, p: Point, b: Access, q: Point) -> bool {
    match (first_byte(m, args, a, p), first_byte(m, args, b, q)) {
        (Some(x), Some(y)) => 0 < a.width && 0 < b.width && x < y + b.width && y < x + a.width,
        _ => false,
    }
}

/// Where two accesses may meet.
pub ghost enum Meeting {
    /// Nowhere.
    Never,
    /// Where the two points are one.
    SamePoint,
    /// Where the first term has at the first point the value that the second term has at the
    /// second.
    Says(Affine, Affine),
}

/// The points `p` and `q` may meet.
// verus-lint: allow(no-new-open-spec): three cases
pub open spec fn may_meet(m: Mem, args: Args, w: Meeting, p: Point, q: Point) -> bool {
    match w {
        Meeting::Never => false,
        Meeting::SamePoint => p == q,
        Meeting::Says(x, y) => eval_affine(m, args, p, x) is Some && eval_affine(m, args, p, x)
            == eval_affine(m, args, q, y),
    }
}

/// **Accesses `a` and `b` share a byte only where `w` lets them**, for every value of the
/// parameters in `ps` and in every memory in which the facts `pre` hold.
#[verifier::opaque]
pub open spec fn meet_only(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    a: Access,
    b: Access,
    w: Meeting,
) -> bool {
    forall|m: Mem, args: Args, p: Point, q: Point|
        #![trigger counts(m, args, a, p), counts(m, args, b, q)]
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args) && counts(m, args, a, p)
            && counts(m, args, b, q) && share(m, args, a, p, b, q) ==> may_meet(m, args, w, p, q)
}

// ---------------------------------------------------------------- What its users have of it
/// Cell `c` of view `v`, `by` bytes behind the common start.
// verus-lint: allow(no-new-open-spec): names the fields of one record
pub open spec fn cell_access(v: View, c: Cell, by: int) -> Access {
    Access { bounds: v.bounds, guards: v.guards, at: c.offset, factor: 1, by, width: c.dtype.width }
}

/// Index word `w`, read at every point of a box whose guards hold, in a buffer `by` bytes behind
/// the common start. A guard's own word is read at every point of the box: there `guards` is empty.
// verus-lint: allow(no-new-open-spec): names the fields of one record
pub open spec fn word_access(bounds: Seq<Linear>, guards: Seq<Affine>, w: Word, by: int) -> Access {
    Access {
        bounds,
        guards,
        at: Affine { linear: w.index, words: Seq::empty() },
        factor: word_width(w.kind) as int,
        by,
        width: word_width(w.kind),
    }
}

/// **Two cells that may not meet at their points share no byte**, where the first one's buffer
/// starts `s` bytes behind the second's.
pub proof fn lemma_cells_miss(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    x: (View, Cell, int),
    y: (View, Cell),
    w: Meeting,
    at: (Mem, Args, Point, Point),
)
    requires
        meet_only(ps, pre, cell_access(x.0, x.1, x.2), cell_access(y.0, y.1, 0), w),
        params_in(at.1, ps) && ints_hold(asserts_den(pre), at.0, at.1),
        x.0.rank == x.0.bounds.len() && point_ok(at.0, at.1, x.0, at.2),
        y.0.rank == y.0.bounds.len() && point_ok(at.0, at.1, y.0, at.3),
        at.1.base.contains_key(x.1.buffer) && at.1.base.contains_key(y.1.buffer)
            ==> at.1.base[x.1.buffer] == addr_plus(at.1.base[y.1.buffer], x.2),
        !may_meet(at.0, at.1, w, at.2, at.3),
    ensures
        cell_bytes(at.0, at.1, at.2, x.1).disjoint(cell_bytes(at.0, at.1, at.3, y.1)),
{
    reveal(meet_only);
    let (m, args, p, q) = at;
    let (a, b) = (cell_access(x.0, x.1, x.2), cell_access(y.0, y.1, 0));
    assert(counts(m, args, a, p) && counts(m, args, b, q));
    assert(!share(m, args, a, p, b, q));
}

/// One write unit twice may meet itself at one point; two write units may not meet.
// verus-lint: allow(no-new-open-spec): two cases
pub open spec fn of_units(k: int, j: int) -> Meeting {
    if k == j {
        Meeting::SamePoint
    } else {
        Meeting::Never
    }
}

/// `v` has a write unit, each has a byte, and all lie in one buffer.
#[verifier::opaque]
pub open spec fn stores_in_one_buffer(v: View) -> bool {
    &&& v.rank == v.bounds.len() && v.write_units.len() >= 1
    &&& forall|k: int|
        0 <= k < v.write_units.len() ==> (#[trigger] v.write_units[k]).buffer
            == v.write_units[0].buffer && v.write_units[k].dtype.width > 0
}

/// Two write units of `v` never meet, and one unit meets itself at one point alone.
#[verifier::opaque]
pub open spec fn keeps_elements_apart(ps: Seq<Ivl>, pre: Seq<AssertData>, v: View) -> bool {
    &&& stores_in_one_buffer(v)
    &&& forall|k: int, j: int|
        0 <= k < v.write_units.len() && 0 <= j < v.write_units.len() ==> #[trigger] meet_only(
            ps,
            pre,
            cell_access(v, v.write_units[k], 0),
            cell_access(v, v.write_units[j], 0),
            of_units(k, j),
        )
}

/// No write unit of `v` meets one of `u`, in one buffer. Two outputs in two buffers are apart by
/// their tiles, which is not asked here.
#[verifier::opaque]
pub open spec fn keeps_views_apart(ps: Seq<Ivl>, pre: Seq<AssertData>, v: View, u: View) -> bool {
    &&& stores_in_one_buffer(v) && stores_in_one_buffer(u)
    &&& v.write_units[0].buffer == u.write_units[0].buffer
    &&& forall|k: int, j: int|
        0 <= k < v.write_units.len() && 0 <= j < u.write_units.len() ==> #[trigger] meet_only(
            ps,
            pre,
            cell_access(v, v.write_units[k], 0),
            cell_access(u, u.write_units[j], 0),
            Meeting::Never,
        )
}

/// **An output that passes keeps its elements apart**: the core's `view_injective`.
pub proof fn lemma_elements_apart(ps: Seq<Ivl>, pre: Seq<AssertData>, v: View, m: Mem, args: Args)
    requires
        keeps_elements_apart(ps, pre, v),
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args),
    ensures
        view_injective(m, args, v),
{
    reveal(keeps_elements_apart);
    reveal(stores_in_one_buffer);
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v.write_units[k1]), cell_bytes(m, args, p2, v.write_units[k2])]
        point_ok(m, args, v, p1) && point_ok(m, args, v, p2) && (p1 != p2 || k1 != k2) && 0 <= k1
            < v.write_units.len() && 0 <= k2 < v.write_units.len() implies units_separate(
        m,
        args,
        v,
        p1,
        k1,
        v,
        p2,
        k2,
    ) by {
        let (c, d) = (v.write_units[k1], v.write_units[k2]);
        lemma_cells_miss(ps, pre, (v, c, 0), (v, d), of_units(k1, k2), (m, args, p1, p2));
    }
}

/// **Two outputs that pass never claim one place**: the core's `views_separate`.
pub proof fn lemma_views_apart(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    v: View,
    u: View,
    m: Mem,
    args: Args,
)
    requires
        keeps_views_apart(ps, pre, v, u),
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args),
    ensures
        views_separate(m, args, v, u),
{
    reveal(keeps_views_apart);
    reveal(stores_in_one_buffer);
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v.write_units[k1]), cell_bytes(m, args, p2, u.write_units[k2])]
        point_ok(m, args, v, p1) && point_ok(m, args, u, p2) && 0 <= k1 < v.write_units.len() && 0
            <= k2 < u.write_units.len() implies units_separate(m, args, v, p1, k1, u, p2, k2) by {
        let (c, d) = (v.write_units[k1], u.write_units[k2]);
        lemma_cells_miss(ps, pre, (v, c, 0), (u, d), Meeting::Never, (m, args, p1, p2));
    }
}

// ---------------------------------------------------------------- The check
/// `Access`, as plan data.
#[derive(Clone, Copy)]
pub struct AccessRef<'a> {
    /// `Access::bounds`.
    pub bounds: &'a Vec<LinearData>,
    /// `Access::guards`.
    pub guards: &'a Vec<AffineData>,
    /// `Access::at`.
    pub at: &'a AffineData,
    /// `Access::factor`.
    pub factor: i64,
    /// `Access::by`.
    pub by: i64,
    /// `Access::width`.
    pub width: u64,
}

impl AccessRef<'_> {
    /// The access it denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data
    pub open spec fn den(self) -> Access {
        Access {
            bounds: linears_den(self.bounds@),
            guards: affines_den(self.guards@),
            at: self.at.den(),
            factor: self.factor as int,
            by: self.by as int,
            width: self.width as nat,
        }
    }
}

/// `Meeting`, as plan data.
#[derive(Clone, Copy)]
pub enum MeetingRef<'a> {
    /// `Meeting::Never`.
    Never,
    /// `Meeting::SamePoint`.
    SamePoint,
    /// `Meeting::Says`.
    Says(&'a AffineData, &'a AffineData),
}

impl MeetingRef<'_> {
    /// What it denotes.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the plan data
    pub open spec fn den(self) -> Meeting {
        match self {
            MeetingRef::Never => Meeting::Never,
            MeetingRef::SamePoint => Meeting::SamePoint,
            MeetingRef::Says(x, y) => Meeting::Says(x.den(), y.den()),
        }
    }
}

/// `cell_access`, as plan data.
pub fn cell_access_ref<'a>(v: &'a ViewData, c: &'a CellData, by: i64) -> (r: AccessRef<'a>)
    ensures
        r.den() == cell_access(v.den(), c.den(), by as int),
{
    proof {
        reveal(ViewData::den);
    }
    AccessRef { bounds: &v.bounds, guards: &v.guards, at: &c.offset, factor: 1, by, width: c.width }
}

/// The facts that a list of references names.
// verus-lint: allow(no-new-open-spec): one map
pub open spec fn listed(pre: Seq<&AssertData>) -> Seq<AssertData> {
    pre.map_values(|a: &AssertData| *a)
}

/// The facts of a list, by reference.
pub fn refs_of(xs: &Vec<AssertData>) -> (r: Vec<&AssertData>)
    ensures
        listed(r@) == xs@,
{
    let mut r: Vec<&AssertData> = Vec::new();
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs@.len() && r@.len() == i,
            forall|j: int| 0 <= j < i ==> *(#[trigger] r@[j]) == xs@[j],
        decreases xs@.len() - i,
    {
        r.push(&xs[i]);
        i += 1;
    }
    assert(listed(r@) =~= xs@);
    r
}

/// `meet_only`, soundly, and beside the answer whether the question was given up: then it says
/// nothing of the two accesses.
pub(crate) fn check_meet_only_or_give_up(
    ps: &Vec<Ivl>,
    pre: &Vec<&AssertData>,
    a: AccessRef<'_>,
    b: AccessRef<'_>,
    w: MeetingRef<'_>,
    steps: &mut u64,
) -> (r: ask::Answer)
    ensures
        r.yes ==> meet_only(ps@, listed(pre@), a.den(), b.den(), w.den()),
{
    *steps = steps.saturating_add(1);
    ask::answer(ps, pre, (&a, &b), &w)
}

/// `meet_only`, soundly.
pub fn check_meet_only(
    ps: &Vec<Ivl>,
    pre: &Vec<&AssertData>,
    a: AccessRef<'_>,
    b: AccessRef<'_>,
    w: MeetingRef<'_>,
    steps: &mut u64,
) -> (r: bool)
    ensures
        r ==> meet_only(ps@, listed(pre@), a.den(), b.den(), w.den()),
{
    check_meet_only_or_give_up(ps, pre, a, b, w, steps).yes
}

} // verus!
