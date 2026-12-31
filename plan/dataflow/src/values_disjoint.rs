//! Rule::ReachingDefs, value half: an event between a source and its reader writes nothing that the
//! source stores (`event_misses`).
//!
//! The question is `write_spares`'s: each write unit of the event against every place that the
//! value is read from. The value's cells load no word here (`view_fits`), and its guards are left
//! out, so its places hang on no memory: the event misses it at every time. A source whose cells
//! load a word, as a paged pool's, is judged with its carried facts (`values_given`).
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
use coral_plan_analysis::bytes_apart::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::read_places::*;
use coral_plan_analysis::room::*;
use coral_plan_analysis::shared_answers::SharedAnswers;
use coral_plan_analysis::write_spares::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **Event `e` writes nothing that the value `(v, t)` is read from**, at any time.
#[verifier::opaque]
pub open spec fn event_misses(f: FrameData, e: EventData, v: ViewData, t: TargetData) -> bool {
    event_spares_always(f, e, MemAssert::Stores { view: v.den(), target: t.den() })
}

/// What it gives, at every argument the frame admits: the core's `writes_disjoint_from_fact`.
pub proof fn lemma_event_misses(
    d: Deployment,
    q: nat,
    args: Args,
    f: FrameData,
    e: EventData,
    v: ViewData,
    t: TargetData,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        event_misses(f, e, v, t),
    ensures
        writes_disjoint_from_fact(
            e.den(),
            args,
            MemAssert::Stores { view: v.den(), target: t.den() },
        ),
{
    reveal(event_misses);
    lemma_event_spares_always(
        (d, q, args, f),
        e,
        MemAssert::Stores { view: v.den(), target: t.den() },
    );
}

/// The places that a value is read from whose cells load no word: they hang on no memory.
pub fn fixed_reads_of_value<'a>(f: Ghost<FrameData>, v: &'a ViewData, t: &'a TargetData) -> (r: Vec<
    ReadRef<'a>,
>)
    requires
        view_fits(f@, *v),
        name_fits(f@, *v, *t),
    ensures
        fixed(places_den(r@)),
        reads_all(
            f@,
            places_den(r@),
            MemAssert::Stores { view: v.den(), target: t.den() },
            Seq::empty(),
        ),
{
    proof {
        lemma_view_fits_pre(f@, *v, Seq::empty());
    }
    reads_of_value(f, v, t, Ghost(Seq::empty()), true)
}

/// `event_misses`, soundly, of one event. The caller has checked that the reader stays in its
/// buffers.
pub fn check_event_misses(
    f: &FrameData,
    e: &EventData,
    v: &ViewData,
    t: &TargetData,
    steps: &mut u64,
) -> (r: bool)
    requires
        view_fits(*f, *v),
        name_fits(*f, *v, *t),
    ensures
        r ==> event_misses(*f, *e, *v, *t),
{
    let rs = fixed_reads_of_value(Ghost(*f), v, t);
    proof {
        reveal(event_misses);
    }
    let ghost a = MemAssert::Stores { view: v.den(), target: t.den() };
    check_event_spares_always(f, e, Ghost(a), &rs, &SharedAnswers::new(), steps)
}

// ---------------------------------------------------------------- The reader's own checks
// ---------------------------------------------------------------- The reader's own checks
/// `name_fits`, computed. A name without words passes at once.
pub fn name_fits_x(f: &FrameData, v: &ViewData, t: &TargetData, steps: &mut u64) -> (r: bool)
    ensures
        r ==> name_fits(*f, *v, *t),
{
    proof {
        reveal(name_fits);
    }
    check_words_fit(f, &t.group, &v.bounds, steps) && check_words_fit(f, &t.index, &v.bounds, steps)
        && check_words_fit(f, &t.element, &v.bounds, steps)
}

// ---------------------------------------------------------------- The condition
/// The target reads no index word.
#[verifier::opaque]
pub open spec fn target_plain(t: TargetData) -> bool {
    t.group.words@.len() == 0 && t.index.words@.len() == 0 && t.element.words@.len() == 0
}

/// `target_plain`, computed.
pub fn check_target_plain(t: &TargetData) -> (r: bool)
    ensures
        r == target_plain(*t),
{
    proof {
        reveal(target_plain);
    }
    t.group.words.len() == 0 && t.index.words.len() == 0 && t.element.words.len() == 0
}

// ---------------------------------------------------------------- A write view that loads no word
// ---------------------------------------------------------------- A write view that loads no word
// ---------------------------------------------------------------- From the condition to
// writes_miss
/// A byte of a fitted view's cells at a box point is in the place of one of them.
proof fn lemma_cell_of(
    m: Mem,
    args: Args,
    f: ArgFrame,
    pt: Point,
    cs: Seq<CellData>,
    v: ViewData,
    x: Addr,
) -> (k: int)
    requires
        at_box(args, pt, linears_den(v.bounds@)),
        coral_plan_analysis::inside::cells_in(m, args, f, pt, cells_den(cs)),
        forall|k: int| 0 <= k < cs.len() ==> (#[trigger] cs[k]).offset.words@.len() == 0,
        cells_bytes(m, args, pt, cells_den(cs)).contains(x),
    ensures
        0 <= k < cs.len(),
        in_place(args, f, cell_place(cs[k], v), x),
{
    reveal(coral_plan_analysis::inside::cells_in);
    let k = choose|k: int|
        0 <= k < cells_den(cs).len() && #[trigger] cell_bytes(
            m,
            args,
            pt,
            cells_den(cs)[k],
        ).contains(x);
    assert(cell_in(m, args, f, pt, cells_den(cs)[k]));
    lemma_cell_place(m, args, f, pt, cs[k], v, x);
    k
}

/// The cells and write units of a fitted view load no word.
proof fn lemma_no_words(f: FrameData, v: ViewData)
    requires
        view_fits(f, v),
    ensures
        v.rank == v.bounds@.len(),
        forall|k: int|
            0 <= k < v.cells@.len() ==> (#[trigger] v.cells@[k]).offset.words@.len() == 0,
        forall|k: int|
            0 <= k < v.write_units@.len() ==> (#[trigger] v.write_units@[k]).offset.words@.len()
                == 0,
{
    reveal(view_fits);
    reveal(cells_fit);
}

/// A byte a fitted write view writes is in the place of one of its write units.
pub proof fn lemma_write_in(
    d: Deployment,
    q: nat,
    args: Args,
    m: Mem,
    f: FrameData,
    w: ViewData,
    x: Addr,
) -> (k: int)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        view_fits(f, w),
        view_write_bytes(m, args, w.den()).contains(x),
    ensures
        0 <= k < w.write_units@.len(),
        in_place(args, f.den(), cell_place(w.write_units@[k], w), x),
{
    reveal(view_in);
    reveal(ViewData::den);
    let wd = w.den();
    lemma_view_in(d, q, args, m, f, w);
    lemma_no_words(f, w);
    let pt = choose|pt: Point| #[trigger]
        point_ok(m, args, wd, pt) && cells_bytes(m, args, pt, wd.write_units).contains(x);
    assert(in_box(args, pt, wd.rank, wd.bounds));
    lemma_cell_of(m, args, f.den(), pt, w.write_units@, w, x)
}

} // verus!
