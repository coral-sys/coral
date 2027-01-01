//! **An array in memory that plans keep means the same to the programs of any two of them**
//! (`check_plan_pairs`). A record leaves weights, pages and tables for the next one, which another
//! plan may make. What one plan's program has there as one array has to be that array to the
//! other's.
//!
//! All other memory is dead between two records. The start may give one place to a table of one
//! plan and to a result of another: nobody reads there what the other left, and nothing is asked of
//! it.
//!
//! What a record leaves is what an entry fact speaks of (`kept`), and such a buffer is one memory
//! in two plans if the plan verifier takes it for one (`same_buffer`). An array is noted by its
//! distance from each kept buffer of its allocation, so that the arrays of two plans stand in one
//! list and are compared as those of one plan are.
use crate::apart::*;
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::chips::{names_word, reads_from};
#[cfg(verus_keep_ghost)]
use crate::data::*;
use crate::misfit::ProgramMisfit;
use crate::one_array::*;
use crate::places::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::tiles::shift_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::check_tiles_apart;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::tiles_apart;
use coral_plan_dataflow::kept_stated::same_buffer_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::{affine_word_in, fact_word_in, guarded_word_in, same_buffer};
use coral_plan_schema::program::{ProgramArrayWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// The fact speaks of buffer `b`: a number of its value lies there, or a word that says where its
/// numbers are or whether it holds.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn speaks_of(a: AssertData, b: u64) -> bool {
    match a {
        AssertData::Stores { view, .. } => reads_from(view, b),
        _ => fact_word_in(a, b),
    }
}

/// **A record leaves buffer `b` of plan `q` for the next one**: an entry fact speaks of it, of this
/// plan or of another that has the same buffer. Where the fact's plan has another buffer under the
/// number, the fact says nothing of this one.
#[verifier::opaque]
pub open spec fn kept(d: DeploymentData, q: int, b: u64) -> bool {
    exists|of: int, x: int|
        0 <= of < d.plans@.len() && 0 <= x < d.plans@[of].entry@.len() && speaks_of(
            #[trigger] d.plans@[of].entry@[x],
            b,
        ) && same_buffer(d, of, q, b)
}

/// Byte `at` lies in buffer `b` in an invocation of plan `q`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn in_buffer(d: DeploymentData, q: int, args: Args, b: u64, at: Addr) -> bool {
    buffer_bytes(args, d.plans@[q].frame.den(), BufferId(b as nat)).contains(at)
}

/// **Two arrays that share a byte of a buffer that both plans keep mean the same**, `x` in a record
/// of plan `q` and `y` in one of plan `p`, if both records have the buffer at one address. Each
/// record has its own numbers and its own memory; `q` and `p` may be one plan.
///
/// The one address is a condition here, and the engine shows it (`runtime/execution/src/session`):
/// the open gives each buffer of a kept value, and each that an integer fact reads a word of, one
/// home in all plans (`kept_allocation_ranges_ok`). So a kept value begins at one address in any
/// two records (`lemma_kept_base`, `homes/kept.rs`), and a table does (`lemma_entry_word_kept`,
/// `kept_args.rs`). `kept` counts one more: a buffer whose words only say where a stored value lies
/// or whether it counts. Nothing shows one address for that one. Where two records have it at two,
/// nothing is said of it here.
#[verifier::opaque]
pub open spec fn one_array_in_both(
    d: DeploymentData,
    q: int,
    p: int,
    ps: Seq<&ProgramWire>,
) -> bool {
    forall|b: u64, x: NamedArray, y: NamedArray, args: Args, brgs: Args, m: Mem, n: Mem, at: Addr|
        #![trigger kept(d, q, b), named_bytes(d, q, ps, x, (args, m)).contains(at), named_bytes(d, p, ps, y, (brgs, n)).contains(at)]
        kept(d, q, b) && same_buffer(d, q, p, b) && is_named(d, q, ps, x) && is_named(d, p, ps, y)
            && args_ok(d.den(), q as nat, args) && args_ok(d.den(), p as nat, brgs)
            && args.base[BufferId(b as nat)] == brgs.base[BufferId(b as nat)] && in_buffer(
            d,
            q,
            args,
            b,
            at,
        ) && in_buffer(d, p, brgs, b, at) && named_bytes(d, q, ps, x, (args, m)).contains(at)
            && named_bytes(d, p, ps, y, (brgs, n)).contains(at) ==> mean_the_same(
            ps,
            x,
            y,
            (named_bytes(d, q, ps, x, (args, m)), named_bytes(d, p, ps, y, (brgs, n))),
        )
}

// ---------------------------------------------------------------- What is kept
/// No mark is lost.
pub(crate) open spec fn grows(was: Seq<bool>, now: Seq<bool>) -> bool {
    was.len() == now.len() && forall|i: int| 0 <= i < was.len() && was[i] ==> #[trigger] now[i]
}

/// Marks one buffer.
fn mark(b: u64, marks: &mut Vec<bool>)
    ensures
        grows(old(marks)@, final(marks)@),
        b < final(marks)@.len() ==> final(marks)@[b as int],
{
    if b < marks.len() as u64 {
        marks.set(b as usize, true);
    }
}

/// Marks the buffers of a term's words.
fn mark_words(a: &AffineData, marks: &mut Vec<bool>)
    ensures
        grows(old(marks)@, final(marks)@),
        forall|b: u64| #[trigger]
            names_word(*a, b) && b < final(marks)@.len() ==> final(marks)@[b as int],
{
    proof {
        reveal(names_word);
    }
    let ghost was = marks@;
    let mut j: usize = 0;
    while j < a.words.len()
        invariant
            j <= a.words@.len(),
            grows(was, marks@),
            forall|i: int|
                0 <= i < j && (#[trigger] a.words@[i]).1.buffer.0 < marks@.len()
                    ==> marks@[a.words@[i].1.buffer.0 as int],
        decreases a.words@.len() - j,
    {
        mark(a.words[j].1.buffer.0, marks);
        j += 1;
    }
}

/// The same of a list of terms.
fn mark_all_words(all: &Vec<AffineData>, marks: &mut Vec<bool>)
    ensures
        grows(old(marks)@, final(marks)@),
        forall|b: u64, i: int|
            0 <= i < all@.len() && #[trigger] names_word(all@[i], b) && b < final(marks)@.len()
                ==> final(marks)@[b as int],
{
    proof {
        reveal(names_word);
    }
    let ghost was = marks@;
    let mut j: usize = 0;
    while j < all.len()
        invariant
            j <= all@.len(),
            grows(was, marks@),
            forall|b: u64, i: int|
                0 <= i < j && #[trigger] names_word(all@[i], b) && b < marks@.len()
                    ==> marks@[b as int],
        decreases all@.len() - j,
    {
        mark_words(&all[j], marks);
        j += 1;
    }
}

/// Marks the buffers that a view reads.
fn mark_view(v: &ViewData, marks: &mut Vec<bool>)
    ensures
        grows(old(marks)@, final(marks)@),
        forall|b: u64| #[trigger]
            reads_from(*v, b) && b < final(marks)@.len() ==> final(marks)@[b as int],
{
    proof {
        reveal(names_word);
        reveal(reads_from);
    }
    let ghost was = marks@;
    let mut c: usize = 0;
    while c < v.cells.len()
        invariant
            c <= v.cells@.len(),
            grows(was, marks@),
            forall|i: int|
                0 <= i < c && (#[trigger] v.cells@[i]).buffer.0 < marks@.len()
                    ==> marks@[v.cells@[i].buffer.0 as int],
            forall|b: u64, i: int|
                0 <= i < c && #[trigger] names_word(v.cells@[i].offset, b) && b < marks@.len()
                    ==> marks@[b as int],
        decreases v.cells@.len() - c,
    {
        mark(v.cells[c].buffer.0, marks);
        mark_words(&v.cells[c].offset, marks);
        c += 1;
    }
    mark_all_words(&v.guards, marks);
}

/// The words of a guarded term, in the words of `chips`.
proof fn lemma_guarded(gs: Seq<AffineData>, v: AffineData, b: u64)
    requires
        guarded_word_in(gs, v, b),
    ensures
        names_word(v, b) || exists|k: int| 0 <= k < gs.len() && #[trigger] names_word(gs[k], b),
{
    reveal(names_word);
    reveal(guarded_word_in);
    reveal(affine_word_in);
    if !affine_word_in(v, b) {
        let k = choose|k: int| 0 <= k < gs.len() && affine_word_in(#[trigger] gs[k], b);
        assert(names_word(gs[k], b));
    }
}

/// Marks the buffers of a guarded term's words.
fn mark_guarded(gs: &Vec<AffineData>, v: &AffineData, marks: &mut Vec<bool>)
    ensures
        grows(old(marks)@, final(marks)@),
        forall|b: u64| #[trigger]
            guarded_word_in(gs@, *v, b) && b < final(marks)@.len() ==> final(marks)@[b as int],
{
    mark_all_words(gs, marks);
    mark_words(v, marks);
    proof {
        assert forall|b: u64| #[trigger]
            guarded_word_in(gs@, *v, b) && b < marks@.len() implies marks@[b as int] by {
            lemma_guarded(gs@, *v, b);
        }
    }
}

/// Marks every buffer that a fact speaks of.
fn mark_fact(a: &AssertData, marks: &mut Vec<bool>)
    ensures
        grows(old(marks)@, final(marks)@),
        forall|b: u64| #[trigger]
            speaks_of(*a, b) && b < final(marks)@.len() ==> final(marks)@[b as int],
{
    match a {
        AssertData::Stores { view, target: _ } => mark_view(view, marks),
        AssertData::AllHold { rank: _, bounds: _, guards, conclusion } => mark_guarded(
            guards,
            conclusion,
            marks,
        ),
        AssertData::Distinct { rank: _, bounds: _, guards, value } => mark_guarded(
            guards,
            value,
            marks,
        ),
        AssertData::Apart { left, right } => {
            mark_guarded(&left.guards, &left.value, marks);
            mark_guarded(&right.guards, &right.value, marks);
        },
    }
}

/// The marks have every buffer of plan `q` that a record leaves.
#[verifier::opaque]
pub(crate) open spec fn marks_kept(d: DeploymentData, q: int, marks: Seq<bool>) -> bool {
    &&& marks.len() == d.plans@[q].frame.buffers@.len()
    &&& forall|b: u64| #[trigger] kept(d, q, b) && b < marks.len() ==> marks[b as int]
}

/// So many marks, none of them set.
fn no_marks(many: usize) -> (marks: Vec<bool>)
    ensures
        marks@.len() == many,
{
    let mut marks: Vec<bool> = Vec::new();
    while marks.len() < many
        invariant
            marks@.len() <= many,
        decreases many - marks.len(),
    {
        marks.push(false);
    }
    marks
}

/// The numbers below `many` that the facts of plan `of` speak of.
fn find_spoken(d: &DeploymentData, of: usize, many: usize) -> (marks: Vec<bool>)
    requires
        of < d.plans@.len(),
    ensures
        marks@.len() == many,
        forall|x: int, b: u64|
            0 <= x < d.plans@[of as int].entry@.len() && #[trigger] speaks_of(
                d.plans@[of as int].entry@[x],
                b,
            ) && b < many ==> marks@[b as int],
{
    let mut marks = no_marks(many);
    let mut x: usize = 0;
    while x < d.plans[of].entry.len()
        invariant
            of < d.plans@.len() && x <= d.plans@[of as int].entry@.len() && marks@.len() == many,
            forall|i: int, b: u64|
                0 <= i < x && #[trigger] speaks_of(d.plans@[of as int].entry@[i], b) && b < many
                    ==> marks@[b as int],
        decreases d.plans@[of as int].entry@.len() - x,
    {
        mark_fact(&d.plans[of].entry[x], &mut marks);
        x += 1;
    }
    marks
}

/// Marks what the facts of plan `of` say of plan `q`: the buffers that are the same in both.
fn mark_from(d: &DeploymentData, of: usize, q: usize, marks: &mut Vec<bool>)
    requires
        of < d.plans@.len() && q < d.plans@.len(),
    ensures
        grows(old(marks)@, final(marks)@),
        forall|x: int, b: u64|
            0 <= x < d.plans@[of as int].entry@.len() && #[trigger] speaks_of(
                d.plans@[of as int].entry@[x],
                b,
            ) && same_buffer(*d, of as int, q as int, b) && b < final(marks)@.len()
                ==> final(marks)@[b as int],
{
    let ghost was = marks@;
    let spoken = find_spoken(d, of, marks.len());
    let mut b: usize = 0;
    while b < marks.len()
        invariant
            of < d.plans@.len() && q < d.plans@.len(),
            b <= marks@.len() == spoken@.len() && grows(was, marks@),
            forall|i: u64|
                i < b && spoken@[i as int] && #[trigger] same_buffer(*d, of as int, q as int, i)
                    ==> marks@[i as int],
        decreases marks@.len() - b,
    {
        if spoken[b] && same_buffer_x(d, of, q, b as u64) {
            marks.set(b, true);
        }
        b += 1;
    }
}

/// The buffers of plan `q` that a record leaves.
fn find_kept(d: &DeploymentData, q: usize) -> (marks: Vec<bool>)
    requires
        q < d.plans@.len(),
    ensures
        marks_kept(*d, q as int, marks@),
{
    let mut marks = no_marks(d.plans[q].frame.buffers.len());
    let ghost many = marks@.len();
    let mut of: usize = 0;
    while of < d.plans.len()
        invariant
            q < d.plans@.len() && of <= d.plans@.len() && marks@.len() == many,
            many == d.plans@[q as int].frame.buffers@.len(),
            forall|i: int, x: int, b: u64|
                0 <= i < of && 0 <= x < d.plans@[i].entry@.len() && #[trigger] speaks_of(
                    d.plans@[i].entry@[x],
                    b,
                ) && same_buffer(*d, i, q as int, b) && b < many ==> marks@[b as int],
        decreases d.plans@.len() - of,
    {
        mark_from(d, of, q, &mut marks);
        of += 1;
    }
    proof {
        reveal(marks_kept);
        reveal(kept);
    }
    marks
}

// ---------------------------------------------------------------- What two plans have in common
/// The kept buffers of one allocation.
pub(crate) struct KeptIn {
    pub(crate) buffers: Vec<u64>,
}

/// `common` has buffer `b`, at its allocation in the frame `f`.
pub(crate) open spec fn lists(common: Seq<KeptIn>, f: FrameData, b: u64) -> bool {
    &&& b < f.buffers@.len() && f.buffers@[b as int].alloc < common.len()
    &&& common[f.buffers@[b as int].alloc as int].buffers@.contains(b)
}

/// Every buffer in `common` is one of both frames, in the allocation where it stands.
#[verifier::opaque]
pub(crate) open spec fn common_right(common: Seq<KeptIn>, f: FrameData, g: FrameData) -> bool {
    forall|a: int, k: int|
        #![trigger common[a].buffers@[k]]
        0 <= a < common.len() && 0 <= k < common[a].buffers@.len() ==> {
            let b = common[a].buffers@[k] as int;
            &&& b < f.buffers@.len() && f.buffers@[b].alloc == a
            &&& b < g.buffers@.len() && g.buffers@[b].alloc == a
        }
}

/// `common` has every kept buffer that is one memory in plans `q` and `p`.
#[verifier::opaque]
pub(crate) open spec fn covers(common: Seq<KeptIn>, d: DeploymentData, q: int, p: int) -> bool {
    forall|b: u64| #[trigger]
        kept(d, q, b) && same_buffer(d, q, p, b) ==> lists(common, d.plans@[q].frame, b)
}

/// The kept buffers that plans `q` and `p` have both, by their allocation.
fn find_common(d: &DeploymentData, q: usize, p: usize, marks: &Vec<bool>) -> (all: Vec<KeptIn>)
    requires
        q < d.plans@.len() && p < d.plans@.len(),
        marks_kept(*d, q as int, marks@),
    ensures
        common_right(all@, d.plans@[q as int].frame, d.plans@[p as int].frame),
        common_right(all@, d.plans@[q as int].frame, d.plans@[q as int].frame),
        covers(all@, *d, q as int, p as int),
{
    let f = &d.plans[q].frame;
    let ghost g = d.plans@[p as int].frame;
    let mut all: Vec<KeptIn> = Vec::new();
    while all.len() < f.allocs.len()
        invariant
            all@.len() <= f.allocs@.len(),
            forall|a: int| 0 <= a < all@.len() ==> (#[trigger] all@[a]).buffers@.len() == 0,
        decreases f.allocs@.len() - all.len(),
    {
        all.push(KeptIn { buffers: Vec::new() });
    }
    proof {
        reveal(common_right);
        reveal(marks_kept);
    }
    let mut b: usize = 0;
    while b < f.buffers.len()
        invariant
            q < d.plans@.len() && p < d.plans@.len(),
            *f == d.plans@[q as int].frame && g == d.plans@[p as int].frame,
            b <= f.buffers@.len() == marks@.len() && all@.len() == f.allocs@.len(),
            common_right(all@, *f, g),
            forall|i: u64|
                i < b && marks@[i as int] && #[trigger] same_buffer(*d, q as int, p as int, i)
                    ==> lists(all@, *f, i),
        decreases f.buffers@.len() - b,
    {
        if marks[b] && same_buffer_x(d, q, p, b as u64) {
            let a = f.buffers[b].alloc as usize;
            let mut own = KeptIn { buffers: all[a].buffers.clone() };
            let ghost was = all@;
            assert(own.buffers@ =~= was[a as int].buffers@);
            own.buffers.push(b as u64);
            all.set(a, own);
            proof {
                lemma_listed(*f, g, was, all@, a as int, b as u64);
            }
        }
        b += 1;
    }
    proof {
        reveal(common_right);
        reveal(covers);
        reveal(marks_kept);
    }
    all
}

/// With one buffer more in its allocation the list is right again, and has all that it had.
proof fn lemma_listed(
    f: FrameData,
    g: FrameData,
    was: Seq<KeptIn>,
    now: Seq<KeptIn>,
    a: int,
    b: u64,
)
    requires
        common_right(was, f, g),
        0 <= a < was.len() == now.len(),
        forall|i: int| 0 <= i < was.len() && i != a ==> #[trigger] now[i] == was[i],
        now[a].buffers@ == was[a].buffers@.push(b),
        b < f.buffers@.len() && f.buffers@[b as int].alloc == a,
        b < g.buffers@.len() && g.buffers@[b as int].alloc == a,
    ensures
        common_right(now, f, g),
        lists(now, f, b),
        forall|i: u64| #[trigger] lists(was, f, i) ==> lists(now, f, i),
{
    reveal(common_right);
    assert(now[a].buffers@[was[a].buffers@.len() as int] == b);
    assert forall|i: u64| #[trigger] lists(was, f, i) implies lists(now, f, i) by {
        let c = f.buffers@[i as int].alloc as int;
        let k = choose|k: int| 0 <= k < was[c].buffers@.len() && was[c].buffers@[k] == i;
        assert(now[c].buffers@[k] == i);
    }
    assert forall|c: int, k: int|
        #![trigger now[c].buffers@[k]]
        0 <= c < now.len() && 0 <= k < now[c].buffers@.len() implies {
        let i = now[c].buffers@[k] as int;
        &&& i < f.buffers@.len() && f.buffers@[i].alloc == c
        &&& i < g.buffers@.len() && g.buffers@[i].alloc == c
    } by {
        if c != a || k < was[a].buffers@.len() {
            assert(now[c].buffers@[k] == was[c].buffers@[k]);
        }
    }
}

// ---------------------------------------------------------------- An array by its distance from
// what is kept
/// The array of `k`, whose buffer begins `s` bytes behind buffer `b`, in the bytes of `b`.
pub(crate) open spec fn moved(k: ArrayKey, b: u64, s: int) -> ArrayKey {
    ArrayKey {
        place: ArrayPlace { buffer: b, from: (k.place.from + s) as i64, len: k.place.len },
        ..k
    }
}

/// The array of `k`, in the frame `g`, lies in another allocation than `b` or on other tiles of it,
/// or is noted by its distance from `b`.
#[verifier::opaque]
pub(crate) open spec fn near(all: Seq<Noted>, g: FrameData, b: u64, k: ArrayKey) -> bool {
    ||| alloc_of(g, k.place) != g.buffers@[b as int].alloc
    ||| tiles_apart(g.den(), BufferId(k.place.buffer as nat), BufferId(b as nat))
    ||| exists|s: int| #[trigger]
        shifted(g, k.place.buffer, b, s) && i64::MIN <= k.place.from + s <= i64::MAX && among_notes(
            all,
            moved(k, b, s),
        )
}

/// What is noted stays noted.
proof fn lemma_near_stays(was: Seq<Noted>, now: Seq<Noted>, g: FrameData, b: u64, k: ArrayKey)
    requires
        near(was, g, b, k),
        was.is_prefix_of(now),
    ensures
        near(now, g, b, k),
{
    reveal(near);
    if alloc_of(g, k.place) == g.buffers@[b as int].alloc && !tiles_apart(
        g.den(),
        BufferId(k.place.buffer as nat),
        BufferId(b as nat),
    ) {
        let s = choose|s: int| #[trigger]
            shifted(g, k.place.buffer, b, s) && i64::MIN <= k.place.from + s <= i64::MAX
                && among_notes(was, moved(k, b, s));
        let j = choose|j: int| 0 <= j < was.len() && (#[trigger] was[j]).key() == moved(k, b, s);
        assert(now[j] == was[j]);
        assert(among_notes(now, moved(k, b, s)));
    }
}

/// Where a listed buffer stands, and that the other frame has it in the same allocation.
proof fn lemma_listed_at(common: Seq<KeptIn>, f: FrameData, g: FrameData, b: u64) -> (k: int)
    requires
        common_right(common, f, g),
        lists(common, f, b),
    ensures
        ({
            let c = f.buffers@[b as int].alloc as int;
            &&& 0 <= k < common[c].buffers@.len() && common[c].buffers@[k] == b
            &&& b < g.buffers@.len() && g.buffers@[b as int].alloc == c
        }),
{
    reveal(common_right);
    let c = f.buffers@[b as int].alloc as int;
    let k = choose|k: int| 0 <= k < common[c].buffers@.len() && common[c].buffers@[k] == b;
    assert(common[c].buffers@[k] == b);
    k
}

/// An array on other tiles than the next kept buffer needs no note there.
proof fn lemma_apart_near(all: Seq<Noted>, g: FrameData, own: Seq<u64>, k: int, key: ArrayKey)
    requires
        0 <= k < own.len(),
        forall|i: int| 0 <= i < k ==> near(all, g, #[trigger] own[i], key),
        tiles_apart(g.den(), BufferId(key.place.buffer as nat), BufferId(own[k] as nat)),
    ensures
        forall|i: int| 0 <= i <= k ==> near(all, g, #[trigger] own[i], key),
{
    assert(near(all, g, own[k], key)) by {
        reveal(near);
    }
}

/// Notes an array of a plan whose frame is `g` by where it lies from each kept buffer of its
/// allocation, in the numbers of the frame `f`.
fn note_from_kept<'a>(
    frames: (&FrameData, &FrameData),
    common: &Vec<KeptIn>,
    notes: &mut Notes<'a>,
    place: &ArrayPlace,
    array: &'a ProgramArrayWire,
    given: bool,
) -> (ok: bool)
    requires
        common_right(common@, *frames.0, *frames.1),
        old(notes).right(*frames.0),
    ensures
        ok ==> final(notes).right(*frames.0) && old(notes).all@.is_prefix_of(final(notes).all@)
            && forall|b: u64| #[trigger]
            lists(common@, *frames.0, b) ==> near(
                final(notes).all@,
                *frames.1,
                b,
                ArrayKey {
                    place: *place,
                    element: array.element,
                    shape: array.shape@,
                    chips: array.place,
                    given,
                },
            ),
{
    let (f, g) = frames;
    let ghost key = ArrayKey {
        place: *place,
        element: array.element,
        shape: array.shape@,
        chips: array.place,
        given,
    };
    proof {
        reveal(common_right);
        reveal(near);
    }
    if place.buffer >= g.buffers.len() as u64 {
        return false;
    }
    let a = g.buffers[place.buffer as usize].alloc;
    if a >= common.len() as u64 {
        assert forall|b: u64| #[trigger] lists(common@, *f, b) implies near(
            notes.all@,
            *g,
            b,
            key,
        ) by {
            let _ = lemma_listed_at(common@, *f, *g, b);
        }
        return true;
    }
    let own = &common[a as usize].buffers;
    let ghost began = notes.all@;
    let mut k: usize = 0;
    while k < own.len()
        invariant
            a < common@.len() && own@ == common@[a as int].buffers@ && k <= own@.len(),
            common_right(common@, *f, *g),
            a == alloc_of(*g, *place) && key.place == *place && key.element == array.element
                && key.shape == array.shape@ && key.chips == array.place && key.given == given,
            notes.right(*f) && began.is_prefix_of(notes.all@),
            forall|i: int|
                0 <= i < k ==> near(notes.all@, *g, #[trigger] common@[a as int].buffers@[i], key),
        decreases own@.len() - k,
    {
        proof {
            reveal(common_right);
        }
        let b = own[k];
        assert(common@[a as int].buffers@[k as int] == b);
        if check_tiles_apart(g, place.buffer, b) {
            proof {
                lemma_apart_near(notes.all@, *g, common@[a as int].buffers@, k as int, key);
            }
            k += 1;
            continue;
        }
        let Some(s) = find_distance(g, place.buffer, b) else {
            return false;
        };
        let from = place.from as i128 + s as i128;
        if from < i64::MIN as i128 || from > i64::MAX as i128 {
            return false;
        }
        let ghost was = notes.all@;
        if !note(
            f,
            notes,
            ArrayPlace { buffer: b, from: from as i64, len: place.len },
            array,
            given,
        ) {
            return false;
        }
        proof {
            lemma_noted_near(
                was,
                notes.all@,
                *g,
                common@[a as int].buffers@,
                k as int,
                key,
                s as int,
            );
        }
        k += 1;
    }
    proof {
        assert forall|b: u64| #[trigger] lists(common@, *f, b) implies near(
            notes.all@,
            *g,
            b,
            key,
        ) by {
            let _ = lemma_listed_at(common@, *f, *g, b);
        }
    }
    true
}

/// With the array noted from one kept buffer more, it is noted from all so far.
proof fn lemma_noted_near(
    was: Seq<Noted>,
    now: Seq<Noted>,
    g: FrameData,
    own: Seq<u64>,
    k: int,
    key: ArrayKey,
    s: int,
)
    requires
        0 <= k < own.len(),
        was.is_prefix_of(now),
        forall|i: int| 0 <= i < k ==> near(was, g, #[trigger] own[i], key),
        shifted(g, key.place.buffer, own[k], s),
        i64::MIN <= key.place.from + s <= i64::MAX,
        among_notes(now, moved(key, own[k], s)),
    ensures
        forall|i: int| 0 <= i <= k ==> near(now, g, #[trigger] own[i], key),
{
    assert forall|i: int| 0 <= i <= k implies near(now, g, #[trigger] own[i], key) by {
        if i < k {
            lemma_near_stays(was, now, g, own[i], key);
        } else {
            reveal(near);
        }
    }
}

// ---------------------------------------------------------------- A whole plan
/// Array `n` of `w`, which launch `l` lays in the frame `g`, is noted from buffer `b` if it lies in
/// its allocation.
pub(crate) open spec fn from_kept(
    all: Seq<Noted>,
    g: FrameData,
    l: LaunchData,
    w: ProgramWire,
    n: int,
    b: u64,
) -> bool {
    exists|k: ArrayKey| #[trigger] is_key(g, l, w, n, k) && near(all, g, b, k)
}

/// The first `end` arrays of a program are noted from everything that `common` has.
#[verifier::opaque]
pub(crate) open spec fn first_from_kept(
    all: Seq<Noted>,
    f: FrameData,
    g: FrameData,
    common: Seq<KeptIn>,
    l: LaunchData,
    w: ProgramWire,
    end: int,
) -> bool {
    forall|n: int, b: u64|
        0 <= n < end && lists(common, f, b) ==> #[trigger] from_kept(all, g, l, w, n, b)
}

/// With one array more.
proof fn lemma_one_more(
    all: (Seq<Noted>, Seq<Noted>),
    frames: (FrameData, FrameData),
    common: Seq<KeptIn>,
    of: (LaunchData, ProgramWire),
    end: int,
    key: ArrayKey,
)
    requires
        0 <= end,
        first_from_kept(all.0, frames.0, frames.1, common, of.0, of.1, end),
        all.0.is_prefix_of(all.1),
        is_key(frames.1, of.0, of.1, end, key),
        forall|b: u64| #[trigger] lists(common, frames.0, b) ==> near(all.1, frames.1, b, key),
    ensures
        first_from_kept(all.1, frames.0, frames.1, common, of.0, of.1, end + 1),
{
    reveal(first_from_kept);
    let g = frames.1;
    assert forall|n: int, b: u64|
        0 <= n < end + 1 && lists(common, frames.0, b) implies #[trigger] from_kept(
        all.1,
        g,
        of.0,
        of.1,
        n,
        b,
    ) by {
        if n < end {
            assert(from_kept(all.0, g, of.0, of.1, n, b));
            let k = choose|k: ArrayKey| #[trigger]
                is_key(g, of.0, of.1, n, k) && near(all.0, g, b, k);
            lemma_near_stays(all.0, all.1, g, b, k);
        }
    }
}

/// Notes the arrays of a program, its arguments and behind them its results, from everything that
/// two plans keep.
fn note_arrays<'a>(
    frames: (&FrameData, &FrameData),
    common: &Vec<KeptIn>,
    l: &LaunchData,
    w: &'a ProgramWire,
    notes: &mut Notes<'a>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        common_right(common@, *frames.0, *frames.1),
        old(notes).right(*frames.0),
    ensures
        ok ==> final(notes).right(*frames.0) && old(notes).all@.is_prefix_of(final(notes).all@)
            && first_from_kept(
            final(notes).all@,
            *frames.0,
            *frames.1,
            common@,
            *l,
            *w,
            arrays_of(*w),
        ),
{
    let g = frames.1;
    let Some(taken) = find_taken(g, l, w, steps) else {
        return false;
    };
    let Some(given) = find_given(g, l, w, steps) else {
        return false;
    };
    let ghost began = notes.all@;
    let ghost both = (*frames.0, *frames.1);
    let ghost many = w.takes@.len() as int;
    proof {
        reveal(first_from_kept);
    }
    let mut i: usize = 0;
    while i < taken.len()
        invariant
            both == (*frames.0, *frames.1) && *g == both.1 && common_right(common@, both.0, both.1),
            i <= taken@.len() && taken@.len() == w.takes@.len(),
            forall|k: int|
                0 <= k < taken@.len() ==> laid_at(
                    *g,
                    *l,
                    w.takes@[k].slot as int,
                    w.takes@[k].array,
                    #[trigger] taken@[k],
                ),
            notes.right(both.0) && began.is_prefix_of(notes.all@),
            first_from_kept(notes.all@, both.0, both.1, common@, *l, *w, i as int),
        decreases taken@.len() - i,
    {
        let ghost was = notes.all@;
        let ghost key = ArrayKey {
            place: taken@[i as int],
            element: w.takes@[i as int].array.element,
            shape: w.takes@[i as int].array.shape@,
            chips: w.takes@[i as int].array.place,
            given: false,
        };
        assert(is_key(*g, *l, *w, i as int, key));
        if !note_from_kept(frames, common, notes, &taken[i], &w.takes[i].array, false) {
            return false;
        }
        proof {
            lemma_one_more((was, notes.all@), both, common@, (*l, *w), i as int, key);
        }
        i += 1;
    }
    let mut r: usize = 0;
    while r < given.len()
        invariant
            both == (*frames.0, *frames.1) && *g == both.1 && common_right(common@, both.0, both.1),
            r <= given@.len() && given@.len() == w.gives@.len() && many == w.takes@.len(),
            forall|k: int|
                0 <= k < given@.len() ==> laid_at(
                    *g,
                    *l,
                    slot_of_result(*w, k),
                    w.gives@[k].array,
                    #[trigger] given@[k],
                ),
            notes.right(both.0) && began.is_prefix_of(notes.all@),
            first_from_kept(notes.all@, both.0, both.1, common@, *l, *w, many + r),
        decreases given@.len() - r,
    {
        let ghost was = notes.all@;
        let ghost key = ArrayKey {
            place: given@[r as int],
            element: w.gives@[r as int].array.element,
            shape: w.gives@[r as int].array.shape@,
            chips: w.gives@[r as int].array.place,
            given: true,
        };
        assert(is_key(*g, *l, *w, many + r, key));
        if !note_from_kept(frames, common, notes, &given[r], &w.gives[r].array, true) {
            return false;
        }
        proof {
            lemma_one_more((was, notes.all@), both, common@, (*l, *w), many + r, key);
        }
        r += 1;
    }
    true
}

/// Every array that the first `end` units of plan `z` name is noted from everything that `common`
/// has.
#[verifier::opaque]
pub(crate) open spec fn plan_noted(
    d: DeploymentData,
    z: int,
    ps: Seq<&ProgramWire>,
    all: Seq<Noted>,
    f: FrameData,
    common: Seq<KeptIn>,
    end: int,
) -> bool {
    forall|x: NamedArray, b: u64|
        #![trigger is_named(d, z, ps, x), lists(common, f, b)]
        is_named(d, z, ps, x) && x.unit < end && lists(common, f, b) ==> from_kept(
            all,
            d.plans@[z].frame,
            launch_at(d, z, x.unit),
            *ps[x.program],
            x.array,
            b,
        )
}

/// What a plan has noted stays noted.
proof fn lemma_plan_stays(
    d: DeploymentData,
    z: int,
    ps: Seq<&ProgramWire>,
    all: (Seq<Noted>, Seq<Noted>),
    common: (FrameData, Seq<KeptIn>),
    end: int,
)
    requires
        plan_noted(d, z, ps, all.0, common.0, common.1, end),
        all.0.is_prefix_of(all.1),
    ensures
        plan_noted(d, z, ps, all.1, common.0, common.1, end),
{
    reveal(plan_noted);
    let g = d.plans@[z].frame;
    assert forall|x: NamedArray, b: u64|
        #![trigger is_named(d, z, ps, x), lists(common.1, common.0, b)]
        is_named(d, z, ps, x) && x.unit < end && lists(common.1, common.0, b) implies from_kept(
        all.1,
        g,
        launch_at(d, z, x.unit),
        *ps[x.program],
        x.array,
        b,
    ) by {
        let (l, w) = (launch_at(d, z, x.unit), *ps[x.program]);
        assert(from_kept(all.0, g, l, w, x.array, b));
        let k = choose|k: ArrayKey| #[trigger] is_key(g, l, w, x.array, k) && near(all.0, g, b, k);
        lemma_near_stays(all.0, all.1, g, b, k);
    }
}

/// With the arrays of one unit more.
proof fn lemma_unit_from_kept(
    d: DeploymentData,
    at: (int, int),
    ps: Seq<&ProgramWire>,
    i: int,
    all: Seq<Noted>,
    common: (FrameData, Seq<KeptIn>),
)
    requires
        texts_differ(ps),
        0 <= i < ps.len() && launch_at(d, at.0, at.1).digest@ == ps[i].text_sha256@,
        plan_noted(d, at.0, ps, all, common.0, common.1, at.1),
        first_from_kept(
            all,
            common.0,
            d.plans@[at.0].frame,
            common.1,
            launch_at(d, at.0, at.1),
            *ps[i],
            arrays_of(*ps[i]),
        ),
    ensures
        plan_noted(d, at.0, ps, all, common.0, common.1, at.1 + 1),
{
    reveal(plan_noted);
    reveal(first_from_kept);
    let (z, u) = at;
    assert forall|x: NamedArray, b: u64|
        #![trigger is_named(d, z, ps, x), lists(common.1, common.0, b)]
        is_named(d, z, ps, x) && x.unit < u + 1 && lists(common.1, common.0, b) implies from_kept(
        all,
        d.plans@[z].frame,
        launch_at(d, z, x.unit),
        *ps[x.program],
        x.array,
        b,
    ) by {
        if x.unit >= u {
            reveal(texts_differ);
            assert(ps[x.program].text_sha256@ == ps[i].text_sha256@);
            assert(x.program == i);
            assert(from_kept(all, d.plans@[z].frame, launch_at(d, z, u), *ps[i], x.array, b));
        }
    }
}

/// Notes the arrays of all programs that plan `z` runs, from everything that `common` has, in the
/// numbers of plan `of`.
fn note_plan<'a>(
    d: &DeploymentData,
    of: usize,
    z: usize,
    ps: &[&'a ProgramWire],
    common: &Vec<KeptIn>,
    notes: &mut Notes<'a>,
) -> (r: Result<(), (usize, ProgramMisfit)>)
    requires
        of < d.plans@.len() && z < d.plans@.len(),
        texts_differ(ps@),
        common_right(common@, d.plans@[of as int].frame, d.plans@[z as int].frame),
        old(notes).right(d.plans@[of as int].frame),
    ensures
        r is Ok ==> final(notes).right(d.plans@[of as int].frame) && old(notes).all@.is_prefix_of(
            final(notes).all@,
        ) && plan_noted(
            *d,
            z as int,
            ps@,
            final(notes).all@,
            d.plans@[of as int].frame,
            common@,
            d.plans@[z as int].units@.len() as int,
        ),
{
    let f = &d.plans[of].frame;
    let g = &d.plans[z].frame;
    let ghost began = notes.all@;
    let ghost own = (*f, common@);
    let mut steps: u64 = 0;
    let mut u: usize = 0;
    proof {
        reveal(plan_noted);
    }
    while u < d.plans[z].units.len()
        invariant
            of < d.plans@.len() && z < d.plans@.len() && texts_differ(ps@),
            *f == d.plans@[of as int].frame && *g == d.plans@[z as int].frame,
            own == (*f, common@) && common_right(common@, *f, *g),
            u <= d.plans@[z as int].units@.len(),
            notes.right(*f) && began.is_prefix_of(notes.all@),
            plan_noted(*d, z as int, ps@, notes.all@, *f, common@, u as int),
        decreases d.plans@[z as int].units@.len() - u,
    {
        let at = d.plans[z].units[u].contract.0;
        if at >= d.contracts.len() as u64 {
            return Err((u, ProgramMisfit::NoProgram));
        }
        let c = &d.contracts[at as usize];
        if is_asking_program(d.devices.as_slice(), c) {
            if c.events.len() != 1 || c.events[0].launches.len() != 1 {
                return Err((u, ProgramMisfit::NotOneLaunch));
            }
            let l = &c.events[0].launches[0];
            let Some(i) = find_program(ps, l.digest.as_slice()) else {
                return Err((u, ProgramMisfit::NoProgram));
            };
            let ghost was = notes.all@;
            if !note_arrays((f, g), common, l, ps[i], notes, &mut steps) {
                return Err((u, ProgramMisfit::OtherPlan));
            }
            proof {
                lemma_plan_stays(*d, z as int, ps@, (was, notes.all@), own, u as int);
                lemma_unit_from_kept(*d, (z as int, u as int), ps@, i as int, notes.all@, own);
            }
        } else {
            proof {
                reveal(plan_noted);
            }
        }
        u += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- Two plans
/// Two arrays by their distance from one buffer that agree, and share a byte.
proof fn lemma_agreed_in_one(f: FrameData, args: Args, a: ArrayKey, b: ArrayKey, x: Addr)
    requires
        a.place.buffer == b.place.buffer,
        agree(f, a, b),
        bytes_at(args, a.place).contains(x) && bytes_at(args, b.place).contains(x),
    ensures
        a.element == b.element,
        a.given || b.given ==> a.shape == b.shape && a.chips == b.chips && bytes_at(args, a.place)
            == bytes_at(args, b.place),
{
    reveal(agree);
    reveal(shift_ok);
    let s = choose|s: int| #[trigger] agree_at(f, a, b, s);
    if !(a.element == b.element && !a.given && !b.given) {
        assert(shifted(f, a.place.buffer, b.place.buffer, s));
        assert(s == 0);
    }
}

/// An array of plan `z` that shares byte `x` of the kept buffer `b` is among the notes, and its
/// bytes are those of its note.
proof fn lemma_in_notes(
    at: (Deployment, nat, FrameData),
    of: (LaunchData, ProgramWire, int),
    all: Seq<Noted>,
    b: u64,
    on: (Args, Mem),
    x: Addr,
) -> (k: ArrayKey)
    requires
        args_ok(at.0, at.1, on.0) && at.0.plans[at.1 as int].frame == at.2.den(),
        0 <= of.2 < arrays_of(of.1),
        b < at.2.buffers@.len(),
        from_kept(all, at.2, of.0, of.1, of.2, b),
        buffer_bytes(on.0, at.2.den(), BufferId(b as nat)).contains(x),
        array_bytes(of.1, of.0, on, of.2).contains(x),
    ensures
        among_notes(all, k) && k.place.buffer == b,
        k.element == array_at(of.1, of.2).element && k.shape == array_at(of.1, of.2).shape@,
        k.chips == array_at(of.1, of.2).place && k.given == is_given(of.1, of.2),
        array_bytes(of.1, of.0, on, of.2) == bytes_at(on.0, k.place),
{
    let (g, l, w, n) = (at.2, of.0, of.1, of.2);
    let own = choose|k: ArrayKey| #[trigger] is_key(g, l, w, n, k) && near(all, g, b, k);
    lemma_frame_params(at.0, at.1, on.0, g);
    assert(ready(on.0, g)) by {
        reveal(ready);
    }
    lemma_key_bytes(g, of, own, on);
    reveal(near);
    if alloc_of(g, own.place) != g.buffers@[b as int].alloc {
        lemma_not_in_another(at.0, at.1, g, on.0, own.place, b, x);
    }
    if tiles_apart(g.den(), BufferId(own.place.buffer as nat), BufferId(b as nat)) {
        lemma_not_on_other_tiles(at.0, at.1, g, on.0, own.place, b, x);
    }
    let s = choose|s: int| #[trigger]
        shifted(g, own.place.buffer, b, s) && i64::MIN <= own.place.from + s <= i64::MAX
            && among_notes(all, moved(own, b, s));
    lemma_shifted(at, on.0, own.place.buffer, b, s);
    assert(bytes_at(on.0, own.place) =~= bytes_at(on.0, moved(own, b, s).place));
    moved(own, b, s)
}

/// An array that plan `z` names, and that shares byte `at` of the kept buffer `b`, is among the
/// notes by its distance from `b`.
proof fn lemma_named_in_notes(
    d: DeploymentData,
    z: int,
    ps: Seq<&ProgramWire>,
    noted: (Seq<Noted>, FrameData, Seq<KeptIn>),
    of: (u64, NamedArray),
    on: (Args, Mem),
    at: Addr,
) -> (k: ArrayKey)
    requires
        0 <= z < d.plans@.len(),
        plan_noted(d, z, ps, noted.0, noted.1, noted.2, d.plans@[z].units@.len() as int),
        lists(noted.2, noted.1, of.0) && of.0 < d.plans@[z].frame.buffers@.len(),
        is_named(d, z, ps, of.1),
        args_ok(d.den(), z as nat, on.0),
        in_buffer(d, z, on.0, of.0, at),
        named_bytes(d, z, ps, of.1, on).contains(at),
    ensures
        among_notes(noted.0, k) && k.place.buffer == of.0,
        k.element == array_at(*ps[of.1.program], of.1.array).element,
        k.shape == array_at(*ps[of.1.program], of.1.array).shape@,
        k.chips == array_at(*ps[of.1.program], of.1.array).place,
        k.given == is_given(*ps[of.1.program], of.1.array),
        named_bytes(d, z, ps, of.1, on) == bytes_at(on.0, k.place),
{
    let (b, x) = of;
    let g = d.plans@[z].frame;
    assert(d.den().plans[z].frame == g.den()) by {
        reveal(PlanData::den);
    }
    let (l, w, n) = (launch_at(d, z, x.unit), *ps[x.program], x.array);
    assert(from_kept(noted.0, g, l, w, n, b)) by {
        reveal(plan_noted);
    }
    lemma_in_notes((d.den(), z as nat, g), (l, w, n), noted.0, b, on, at)
}

/// Two arrays of two plans that share a byte of a kept buffer mean the same.
proof fn lemma_one_pair(
    d: DeploymentData,
    plans: (int, int),
    ps: Seq<&ProgramWire>,
    notes: Notes,
    common: Seq<KeptIn>,
    of: (u64, NamedArray, NamedArray),
    on: (Args, Args, Mem, Mem, Addr),
)
    requires
        0 <= plans.0 < d.plans@.len() && 0 <= plans.1 < d.plans@.len(),
        notes.right(d.plans@[plans.0].frame),
        plan_noted(
            d,
            plans.0,
            ps,
            notes.all@,
            d.plans@[plans.0].frame,
            common,
            d.plans@[plans.0].units@.len() as int,
        ),
        plan_noted(
            d,
            plans.1,
            ps,
            notes.all@,
            d.plans@[plans.0].frame,
            common,
            d.plans@[plans.1].units@.len() as int,
        ),
        covers(common, d, plans.0, plans.1) && kept(d, plans.0, of.0) && same_buffer(
            d,
            plans.0,
            plans.1,
            of.0,
        ),
        is_named(d, plans.0, ps, of.1) && is_named(d, plans.1, ps, of.2),
        args_ok(d.den(), plans.0 as nat, on.0) && args_ok(d.den(), plans.1 as nat, on.1),
        on.0.base[BufferId(of.0 as nat)] == on.1.base[BufferId(of.0 as nat)],
        in_buffer(d, plans.0, on.0, of.0, on.4) && in_buffer(d, plans.1, on.1, of.0, on.4),
        named_bytes(d, plans.0, ps, of.1, (on.0, on.2)).contains(on.4),
        named_bytes(d, plans.1, ps, of.2, (on.1, on.3)).contains(on.4),
    ensures
        mean_the_same(
            ps,
            of.1,
            of.2,
            (
                named_bytes(d, plans.0, ps, of.1, (on.0, on.2)),
                named_bytes(d, plans.1, ps, of.2, (on.1, on.3)),
            ),
        ),
{
    let (q, p) = plans;
    let (b, x, y) = of;
    let (args, brgs, m, n, at) = on;
    let f = d.plans@[q].frame;
    assert(lists(common, f, b)) by {
        reveal(covers);
    }
    let k = lemma_named_in_notes(d, q, ps, (notes.all@, f, common), (b, x), (args, m), at);
    let h = lemma_named_in_notes(d, p, ps, (notes.all@, f, common), (b, y), (brgs, n), at);
    assert(bytes_at(brgs, h.place) == bytes_at(args, h.place));
    lemma_noted_pair(f, notes, args, k, h, at);
}

/// What the notes of two plans say, in the words of `one_array_in_both`.
proof fn lemma_one_array_in_both(
    d: DeploymentData,
    q: int,
    p: int,
    ps: Seq<&ProgramWire>,
    notes: Notes,
    common: Seq<KeptIn>,
)
    requires
        0 <= q < d.plans@.len() && 0 <= p < d.plans@.len(),
        notes.right(d.plans@[q].frame),
        plan_noted(
            d,
            q,
            ps,
            notes.all@,
            d.plans@[q].frame,
            common,
            d.plans@[q].units@.len() as int,
        ),
        plan_noted(
            d,
            p,
            ps,
            notes.all@,
            d.plans@[q].frame,
            common,
            d.plans@[p].units@.len() as int,
        ),
        covers(common, d, q, p),
    ensures
        one_array_in_both(d, q, p, ps),
{
    reveal(one_array_in_both);
    assert forall|
        b: u64,
        x: NamedArray,
        y: NamedArray,
        args: Args,
        brgs: Args,
        m: Mem,
        n: Mem,
        at: Addr,
    |
        #![trigger kept(d, q, b), named_bytes(d, q, ps, x, (args, m)).contains(at), named_bytes(d, p, ps, y, (brgs, n)).contains(at)]
        kept(d, q, b) && same_buffer(d, q, p, b) && is_named(d, q, ps, x) && is_named(d, p, ps, y)
            && args_ok(d.den(), q as nat, args) && args_ok(d.den(), p as nat, brgs)
            && args.base[BufferId(b as nat)] == brgs.base[BufferId(b as nat)] && in_buffer(
            d,
            q,
            args,
            b,
            at,
        ) && in_buffer(d, p, brgs, b, at) && named_bytes(d, q, ps, x, (args, m)).contains(at)
            && named_bytes(d, p, ps, y, (brgs, n)).contains(at) implies mean_the_same(
        ps,
        x,
        y,
        (named_bytes(d, q, ps, x, (args, m)), named_bytes(d, p, ps, y, (brgs, n))),
    ) by {
        lemma_one_pair(d, (q, p), ps, notes, common, (b, x, y), (args, brgs, m, n, at));
    }
}

/// Two noted arrays by their distance from one buffer mean the same wherever they share a byte.
proof fn lemma_noted_pair(f: FrameData, notes: Notes, args: Args, k: ArrayKey, h: ArrayKey, x: Addr)
    requires
        notes.right(f),
        among_notes(notes.all@, k) && among_notes(notes.all@, h),
        k.place.buffer == h.place.buffer,
        bytes_at(args, k.place).contains(x) && bytes_at(args, h.place).contains(x),
    ensures
        k.element == h.element,
        k.given || h.given ==> k.shape == h.shape && k.chips == h.chips && bytes_at(args, k.place)
            == bytes_at(args, h.place),
{
    reveal(Notes::right);
    let i = choose|j: int| 0 <= j < notes.all@.len() && (#[trigger] notes.all@[j]).key() == k;
    let j = choose|j: int| 0 <= j < notes.all@.len() && (#[trigger] notes.all@[j]).key() == h;
    if i < j {
        lemma_agreed_in_one(f, args, k, h, x);
    } else if j < i {
        lemma_agreed_in_one(f, args, h, k, x);
    }
}

/// Whether what plans `q` and `p` keep both is one array to the programs of either.
///
/// # Errors
/// The plan and the unit with an array that another one means otherwise.
fn check_plan_pair(
    d: &DeploymentData,
    q: usize,
    p: usize,
    ps: &[&ProgramWire],
    marks: &Vec<bool>,
) -> (r: Result<(), (usize, usize, ProgramMisfit)>)
    requires
        q < d.plans@.len() && p < d.plans@.len() && texts_differ(ps@),
        marks_kept(*d, q as int, marks@),
    ensures
        r is Ok ==> one_array_in_both(*d, q as int, p as int, ps@),
{
    let common = find_common(d, q, p, marks);
    let mut notes = no_notes(&d.plans[q].frame);
    if let Err((u, why)) = note_plan(d, q, q, ps, &common, &mut notes) {
        return Err((q, u, why));
    }
    let ghost was = notes.all@;
    if let Err((u, why)) = note_plan(d, q, p, ps, &common, &mut notes) {
        return Err((p, u, why));
    }
    proof {
        lemma_plan_stays(
            *d,
            q as int,
            ps@,
            (was, notes.all@),
            (d.plans@[q as int].frame, common@),
            d.plans@[q as int].units@.len() as int,
        );
        lemma_one_array_in_both(*d, q as int, p as int, ps@, notes, common@);
    }
    Ok(())
}

/// Whether an array in memory that plans keep means the same to the programs of any two plans, and
/// of one plan in two records.
///
/// # Errors
/// The plan and the unit with an array that another one means otherwise.
pub fn check_plan_pairs(d: &DeploymentData, ps: &[&ProgramWire]) -> (r: Result<
    (),
    (usize, usize, ProgramMisfit),
>)
    requires
        texts_differ(ps@),
    ensures
        r is Ok ==> forall|q: int, p: int|
            0 <= q <= p < d.plans@.len() ==> #[trigger] one_array_in_both(*d, q, p, ps@),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len() && texts_differ(ps@),
            forall|i: int, p: int|
                0 <= i < q && i <= p < d.plans@.len() ==> #[trigger] one_array_in_both(
                    *d,
                    i,
                    p,
                    ps@,
                ),
        decreases d.plans@.len() - q,
    {
        let marks = find_kept(d, q);
        let mut p: usize = q;
        while p < d.plans.len()
            invariant
                q <= p <= d.plans@.len() && q < d.plans@.len() && texts_differ(ps@),
                marks_kept(*d, q as int, marks@),
                forall|i: int| q <= i < p ==> #[trigger] one_array_in_both(*d, q as int, i, ps@),
            decreases d.plans@.len() - p,
        {
            check_plan_pair(d, q, p, ps, &marks)?;
            p += 1;
        }
        q += 1;
    }
    Ok(())
}

} // verus!
