//! **An array means the same to all programs of a plan** (`check_one_array`). What one program
//! gives and the next one takes has to be one array for both: the same bytes, the same lengths, on
//! the same chips. If it is not, the device finds none, or cuts the bytes anew where it should not.
//!
//! Bytes that the host alone writes may be named in pieces, as the tables of a step are; then their
//! number format alone is asked.
use crate::apart::*;
use crate::bytes::*;
#[cfg(verus_keep_ghost)]
use crate::data::*;
#[cfg(verus_keep_ghost)]
use crate::formats::*;
use crate::misfit::ProgramMisfit;
use crate::places::*;
use crate::plans::*;
use coral_collections::same::same_bytes;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::*;
use coral_plan_ir::data::*;
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// The launch of unit `u` of plan `q`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn launch_at(d: DeploymentData, q: int, u: int) -> LaunchData {
    contract_at(d, q, u).events@[0].launches@[0]
}

/// Unit `u` of plan `q` runs program `w`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn unit_runs(d: DeploymentData, q: int, u: int, w: ProgramWire) -> bool {
    &&& 0 <= u < d.plans@[q].units@.len()
    &&& asks_program(d.devices@, contract_at(d, q, u))
    &&& launch_at(d, q, u).digest@ == w.text_sha256@
}

/// How many arrays a program names: its arguments, and behind them its results.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn arrays_of(w: ProgramWire) -> int {
    w.takes@.len() as int + w.gives@.len() as int
}

/// Array `n` is given by the program.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_given(w: ProgramWire, n: int) -> bool {
    n >= w.takes@.len()
}

/// Array `n`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn array_at(w: ProgramWire, n: int) -> ProgramArrayWire {
    if is_given(w, n) {
        w.gives@[n - w.takes@.len()].array
    } else {
        w.takes@[n].array
    }
}

/// The bytes of array `n` where launch `l` lays it.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn array_bytes(w: ProgramWire, l: LaunchData, on: (Args, Mem), n: int) -> ISet<Addr> {
    if is_given(w, n) {
        result_bytes(w, l, on, n - w.takes@.len())
    } else {
        argument_bytes(w, l, on, n)
    }
}

/// Array `n` of the program of unit `u`, which is one of `ps`.
pub ghost struct NamedArray {
    /// The unit.
    pub unit: int,
    /// The program, by its place among those of the start.
    pub program: int,
    /// The array.
    pub array: int,
}

/// There is such an array.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_named(d: DeploymentData, q: int, ps: Seq<&ProgramWire>, x: NamedArray) -> bool {
    &&& 0 <= x.program < ps.len() && unit_runs(d, q, x.unit, *ps[x.program])
    &&& 0 <= x.array < arrays_of(*ps[x.program])
}

/// Its bytes in an invocation with these arguments and this memory.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn named_bytes(
    d: DeploymentData,
    q: int,
    ps: Seq<&ProgramWire>,
    x: NamedArray,
    on: (Args, Mem),
) -> ISet<Addr> {
    array_bytes(*ps[x.program], launch_at(d, q, x.unit), on, x.array)
}

/// The two mean the same: elements of one format; and if a program gives one of them, they are one
/// array, of the same bytes and lengths and on the same chips.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn mean_the_same(
    ps: Seq<&ProgramWire>,
    x: NamedArray,
    y: NamedArray,
    bytes: (ISet<Addr>, ISet<Addr>),
) -> bool {
    let (a, b) = (array_at(*ps[x.program], x.array), array_at(*ps[y.program], y.array));
    &&& a.element == b.element
    &&& is_given(*ps[x.program], x.array) || is_given(*ps[y.program], y.array) ==> bytes.0
        == bytes.1 && a.shape@ == b.shape@ && a.place == b.place
}

/// **Two arrays that share a byte in an invocation of plan `q` mean the same**, whichever units
/// name them and whatever the plan's numbers are.
#[verifier::opaque]
pub open spec fn one_array(d: DeploymentData, q: int, ps: Seq<&ProgramWire>) -> bool {
    forall|x: NamedArray, y: NamedArray, args: Args, m: Mem, n: Mem, at: Addr|
        #![trigger named_bytes(d, q, ps, x, (args, m)).contains(at), named_bytes(d, q, ps, y, (args, n)).contains(at)]
        is_named(d, q, ps, x) && is_named(d, q, ps, y) && args_ok(d.den(), q as nat, args)
            && named_bytes(d, q, ps, x, (args, m)).contains(at) && named_bytes(
            d,
            q,
            ps,
            y,
            (args, n),
        ).contains(at) ==> mean_the_same(
            ps,
            x,
            y,
            (named_bytes(d, q, ps, x, (args, m)), named_bytes(d, q, ps, y, (args, n))),
        )
}

/// No two programs have one text, so the program of a launch is one.
#[verifier::opaque]
pub open spec fn texts_differ(ps: Seq<&ProgramWire>) -> bool {
    forall|i: int, j: int|
        #![trigger ps[i], ps[j]]
        0 <= i < j < ps.len() ==> ps[i].text_sha256@ != ps[j].text_sha256@
}

// ---------------------------------------------------------------- What is noted of an array
/// What counts of an array, whoever names it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "specifications alone make one"))]
pub(crate) ghost struct ArrayKey {
    pub(crate) place: ArrayPlace,
    pub(crate) element: ElementWire,
    pub(crate) shape: Seq<u64>,
    pub(crate) chips: ProgramPlaceWire,
    pub(crate) given: bool,
}

/// An array that a program named, and the one before it in its allocation.
pub(crate) struct Noted<'a> {
    pub(crate) place: ArrayPlace,
    pub(crate) array: &'a ProgramArrayWire,
    pub(crate) given: bool,
    pub(crate) before: Option<usize>,
}

impl Noted<'_> {
    pub(crate) open spec fn key(&self) -> ArrayKey {
        ArrayKey {
            place: self.place,
            element: self.array.element,
            shape: self.array.shape@,
            chips: self.array.place,
            given: self.given,
        }
    }
}

/// `k` is the key of array `n` of `w`, which launch `l` lays there.
pub(crate) open spec fn is_key(
    f: FrameData,
    l: LaunchData,
    w: ProgramWire,
    n: int,
    k: ArrayKey,
) -> bool {
    let a = array_at(w, n);
    &&& laid_at(
        f,
        l,
        if is_given(w, n) {
            slot_of_result(w, n - w.takes@.len())
        } else {
            w.takes@[n].slot as int
        },
        a,
        k.place,
    )
    &&& k.element == a.element && k.shape == a.shape@ && k.chips == a.place && k.given == is_given(
        w,
        n,
    )
}

/// The two agree: they share no byte, or mean the same. `s` is how far the first one's buffer
/// begins behind the other's.
pub(crate) open spec fn agree_at(f: FrameData, a: ArrayKey, b: ArrayKey, s: int) -> bool {
    ||| alloc_of(f, a.place) != alloc_of(f, b.place)
    ||| a.element == b.element && !a.given && !b.given
    ||| shifted(f, a.place.buffer, b.place.buffer, s) && (a.place.from + s + a.place.len
        <= b.place.from || b.place.from + b.place.len <= a.place.from + s)
    ||| shifted(f, a.place.buffer, b.place.buffer, s) && a.place.from + s == b.place.from
        && a.place.len == b.place.len && a.element == b.element && a.shape == b.shape && a.chips
        == b.chips
}

/// The two agree.
#[verifier::opaque]
pub(crate) open spec fn agree(f: FrameData, a: ArrayKey, b: ArrayKey) -> bool {
    exists|s: int| #[trigger] agree_at(f, a, b, s)
}

/// An array agrees with itself.
pub(crate) proof fn lemma_agrees_with_itself(f: FrameData, a: ArrayKey)
    ensures
        agree(f, a, a),
{
    reveal(agree);
    assert(agree_at(f, a, a, 0));
}

/// Whether two noted arrays agree.
fn check_agree(f: &FrameData, a: &Noted<'_>, b: &Noted<'_>) -> (r: bool)
    ensures
        r ==> agree(*f, a.key(), b.key()),
{
    proof {
        reveal(agree);
    }
    let same = is_same_element(a.array.element, b.array.element);
    if same && !a.given && !b.given {
        assert(agree_at(*f, a.key(), b.key(), 0));
        return true;
    }
    let Some(s) = find_distance(f, a.place.buffer, b.place.buffer) else {
        return false;
    };
    let from = a.place.from as i128 + s as i128;
    let own = b.place.from as i128;
    assert(shifted(*f, a.place.buffer, b.place.buffer, s as int));
    if from + a.place.len as i128 <= own || own + b.place.len as i128 <= from {
        assert(agree_at(*f, a.key(), b.key(), s as int));
        return true;
    }
    if from == own && a.place.len == b.place.len && is_same_array(a.array, b.array) {
        assert(agree_at(*f, a.key(), b.key(), s as int));
        return true;
    }
    false
}

/// One of the noted arrays has the key `k`.
pub(crate) open spec fn among_notes(all: Seq<Noted>, k: ArrayKey) -> bool {
    exists|j: int| 0 <= j < all.len() && (#[trigger] all[j]).key() == k
}

/// The arrays noted so far, and of each allocation the last.
pub(crate) struct Notes<'a> {
    pub(crate) all: Vec<Noted<'a>>,
    pub(crate) last: Vec<Option<usize>>,
}

/// `at` is the last of the first `end` arrays in allocation `a`; `None`: there is none.
pub(crate) open spec fn is_last(
    f: FrameData,
    all: Seq<Noted>,
    a: int,
    end: int,
    at: Option<usize>,
) -> bool {
    match at {
        Some(j) => {
            &&& j < end && alloc_of(f, all[j as int].place) == a
            &&& forall|k: int| j < k < end ==> alloc_of(f, (#[trigger] all[k]).place) != a
        },
        None => forall|k: int| 0 <= k < end ==> alloc_of(f, (#[trigger] all[k]).place) != a,
    }
}

impl Notes<'_> {
    /// Each knows the one before it in its allocation, and any two agree.
    #[verifier::opaque]
    pub(crate) open spec fn right(&self, f: FrameData) -> bool {
        &&& self.last@.len() == f.allocs@.len()
        &&& forall|a: int|
            0 <= a < self.last@.len() ==> is_last(
                f,
                self.all@,
                a,
                self.all@.len() as int,
                #[trigger] self.last@[a],
            )
        &&& forall|j: int|
            0 <= j < self.all@.len() ==> is_last(
                f,
                self.all@,
                alloc_of(f, self.all@[j].place) as int,
                j,
                (#[trigger] self.all@[j]).before,
            )
        &&& forall|i: int, j: int|
            #![trigger self.all@[i], self.all@[j]]
            0 <= i < j < self.all@.len() ==> agree(f, self.all@[i].key(), self.all@[j].key())
    }

    /// Array `n` of `w` has its key among the notes.
    spec fn has(&self, f: FrameData, l: LaunchData, w: ProgramWire, n: int) -> bool {
        exists|k: ArrayKey| #[trigger] among_notes(self.all@, k) && is_key(f, l, w, n, k)
    }
}

/// Whether two arrays are one to every program: the same place, kind, chips and giver.
fn is_same_note(a: &Noted<'_>, b: &Noted<'_>) -> (r: bool)
    ensures
        r ==> a.key() == b.key(),
{
    a.place.buffer == b.place.buffer && a.place.from == b.place.from && a.place.len == b.place.len
        && a.given == b.given && is_same_array(a.array, b.array)
}

/// What the notes say of one more array: it is one of them, or agrees with all. `None`: one of them
/// means it otherwise.
fn look_back(f: &FrameData, notes: &Notes<'_>, one: &Noted<'_>) -> (r: Option<bool>)
    requires
        notes.right(*f),
        alloc_of(*f, one.place) < notes.last@.len(),
        one.before == notes.last@[alloc_of(*f, one.place) as int],
    ensures
        r == Some(true) ==> among_notes(notes.all@, one.key()),
        r == Some(false) ==> forall|k: int|
            0 <= k < notes.all@.len() ==> agree(*f, (#[trigger] notes.all@[k]).key(), one.key()),
{
    let ghost all = notes.all@;
    let ghost a = alloc_of(*f, one.place);
    let mut at = one.before;
    let ghost mut end: int = all.len() as int;
    proof {
        reveal(Notes::right);
    }
    while let Some(j) = at
        invariant
            notes.right(*f) && notes.all@ == all,
            0 <= end <= all.len(),
            a == alloc_of(*f, one.place) && a < notes.last@.len(),
            is_last(*f, all, a as int, end, at),
            forall|k: int|
                end <= k < all.len() && alloc_of(*f, (#[trigger] all[k]).place) == a ==> agree(
                    *f,
                    all[k].key(),
                    one.key(),
                ),
        ensures
            forall|k: int|
                0 <= k < all.len() && alloc_of(*f, (#[trigger] all[k]).place) == a ==> agree(
                    *f,
                    all[k].key(),
                    one.key(),
                ),
        decreases end,
    {
        proof {
            reveal(Notes::right);
        }
        let other = &notes.all[j];
        if is_same_note(other, one) {
            assert(all[j as int].key() == one.key());
            return Some(true);
        }
        if !check_agree(f, other, one) {
            return None;
        }
        at = other.before;
        proof {
            end = j as int;
        }
    }
    proof {
        lemma_agrees_with_all(*f, all, *one);
    }
    Some(false)
}

/// Notes an array, if it agrees with all before it.
pub(crate) fn note<'a>(
    f: &FrameData,
    notes: &mut Notes<'a>,
    place: ArrayPlace,
    array: &'a ProgramArrayWire,
    given: bool,
) -> (ok: bool)
    requires
        old(notes).right(*f),
        place.buffer < f.buffers@.len(),
    ensures
        ok ==> final(notes).right(*f) && old(notes).all@.is_prefix_of(final(notes).all@)
            && among_notes(
            final(notes).all@,
            ArrayKey {
                place,
                element: array.element,
                shape: array.shape@,
                chips: array.place,
                given,
            },
        ),
{
    if place.buffer >= f.buffers.len() as u64 {
        return false;
    }
    let a = f.buffers[place.buffer as usize].alloc;
    if a >= notes.last.len() as u64 {
        return false;
    }
    let one = Noted { place, array, given, before: notes.last[a as usize] };
    let Some(noted) = look_back(f, notes, &one) else {
        return false;
    };
    if noted {
        return true;
    }
    let here = notes.all.len();
    let ghost was = *notes;
    notes.all.push(one);
    notes.last.set(a as usize, Some(here));
    proof {
        lemma_noted(*f, was, *notes, one);
    }
    true
}

/// With one array more, which agrees with all before it, the notes are right again.
proof fn lemma_noted(f: FrameData, was: Notes, now: Notes, one: Noted)
    requires
        was.right(f),
        one.place.buffer < f.buffers@.len() && alloc_of(f, one.place) < was.last@.len(),
        one.before == was.last@[alloc_of(f, one.place) as int],
        was.all@.len() <= usize::MAX,
        now.all@ == was.all@.push(one),
        now.last@ == was.last@.update(alloc_of(f, one.place) as int, Some(was.all@.len() as usize)),
        forall|k: int|
            0 <= k < was.all@.len() ==> agree(f, (#[trigger] was.all@[k]).key(), one.key()),
    ensures
        now.right(f),
        was.all@.is_prefix_of(now.all@),
        among_notes(now.all@, one.key()),
{
    reveal(Notes::right);
    let (all, more, a, here) = (
        was.all@,
        now.all@,
        alloc_of(f, one.place) as int,
        was.all@.len() as int,
    );
    assert(more[here] == one);
    assert forall|b: int| 0 <= b < now.last@.len() implies is_last(
        f,
        more,
        b,
        more.len() as int,
        #[trigger] now.last@[b],
    ) by {
        if b != a {
            assert(is_last(f, all, b, here, was.last@[b]));
            lemma_last_stays(f, all, one, b, was.last@[b]);
        }
    }
    assert forall|j: int| 0 <= j < more.len() implies is_last(
        f,
        more,
        alloc_of(f, more[j].place) as int,
        j,
        (#[trigger] more[j]).before,
    ) by {
        if j < here {
            assert(more[j] == all[j]);
            assert(is_last(f, all, alloc_of(f, all[j].place) as int, j, all[j].before));
            lemma_last_in_longer(f, all, more, alloc_of(f, all[j].place) as int, j, all[j].before);
        } else {
            assert(is_last(f, all, a, here, was.last@[a]));
            lemma_last_in_longer(f, all, more, a, here, one.before);
        }
    }
}

/// An array that agrees with those of its allocation agrees with all.
proof fn lemma_agrees_with_all(f: FrameData, all: Seq<Noted>, one: Noted)
    requires
        forall|k: int|
            0 <= k < all.len() && alloc_of(f, (#[trigger] all[k]).place) == alloc_of(f, one.place)
                ==> agree(f, all[k].key(), one.key()),
    ensures
        forall|k: int| 0 <= k < all.len() ==> agree(f, (#[trigger] all[k]).key(), one.key()),
{
    reveal(agree);
    assert forall|k: int| 0 <= k < all.len() implies agree(
        f,
        (#[trigger] all[k]).key(),
        one.key(),
    ) by {
        if alloc_of(f, all[k].place) != alloc_of(f, one.place) {
            assert(agree_at(f, all[k].key(), one.key(), 0));
        }
    }
}

/// One more array of another allocation leaves the last of this one.
proof fn lemma_last_stays(f: FrameData, all: Seq<Noted>, one: Noted, a: int, at: Option<usize>)
    requires
        is_last(f, all, a, all.len() as int, at),
        alloc_of(f, one.place) != a,
    ensures
        is_last(f, all.push(one), a, all.len() as int + 1, at),
{
    let more = all.push(one);
    assert forall|k: int| 0 <= k < more.len() && k != all.len() implies #[trigger] more[k]
        == all[k] by {}
}

/// The last of the first ones is that in a longer list too.
proof fn lemma_last_in_longer(
    f: FrameData,
    all: Seq<Noted>,
    more: Seq<Noted>,
    a: int,
    end: int,
    at: Option<usize>,
)
    requires
        is_last(f, all, a, end, at),
        end <= all.len() <= more.len(),
        forall|k: int| 0 <= k < all.len() ==> #[trigger] more[k] == all[k],
    ensures
        is_last(f, more, a, end, at),
{
}

// ---------------------------------------------------------------- A whole plan
/// What is noted stays noted.
proof fn lemma_has_stays(
    f: FrameData,
    of: (LaunchData, ProgramWire, int),
    old_notes: Notes,
    notes: Notes,
)
    requires
        old_notes.has(f, of.0, of.1, of.2),
        old_notes.all@.is_prefix_of(notes.all@),
    ensures
        notes.has(f, of.0, of.1, of.2),
{
    let k = choose|k: ArrayKey| #[trigger]
        among_notes(old_notes.all@, k) && is_key(f, of.0, of.1, of.2, k);
    let j = choose|j: int|
        0 <= j < old_notes.all@.len() && (#[trigger] old_notes.all@[j]).key() == k;
    assert(notes.all@[j] == old_notes.all@[j]);
    assert(among_notes(notes.all@, k));
}

/// The first `end` arrays of `w` are noted.
spec fn has_first(notes: Notes, f: FrameData, l: LaunchData, w: ProgramWire, end: int) -> bool {
    forall|n: int| 0 <= n < end ==> #[trigger] notes.has(f, l, w, n)
}

/// They stay noted, and with one more they are one more.
proof fn lemma_first_stay(
    f: FrameData,
    of: (LaunchData, ProgramWire, int),
    old_notes: Notes,
    notes: Notes,
)
    requires
        has_first(old_notes, f, of.0, of.1, of.2),
        old_notes.all@.is_prefix_of(notes.all@),
        notes.has(f, of.0, of.1, of.2),
    ensures
        has_first(notes, f, of.0, of.1, of.2 + 1),
{
    assert forall|n: int| 0 <= n < of.2 + 1 implies #[trigger] notes.has(f, of.0, of.1, n) by {
        if n < of.2 {
            assert(old_notes.has(f, of.0, of.1, n));
            lemma_has_stays(f, (of.0, of.1, n), old_notes, notes);
        }
    }
}

/// Notes every array of `w`, which launch `l` runs.
fn note_program<'a>(
    f: &FrameData,
    l: &LaunchData,
    w: &'a ProgramWire,
    notes: &mut Notes<'a>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        old(notes).right(*f),
    ensures
        ok ==> final(notes).right(*f) && old(notes).all@.is_prefix_of(final(notes).all@)
            && has_first(*final(notes), *f, *l, *w, arrays_of(*w)),
{
    let Some(taken) = find_taken(f, l, w, steps) else {
        return false;
    };
    let Some(given) = find_given(f, l, w, steps) else {
        return false;
    };
    note_taken(f, l, w, &taken, notes) && note_given(f, l, w, &given, notes)
}

/// Notes the arguments of a program, which lie at `taken`.
fn note_taken<'a>(
    f: &FrameData,
    l: &LaunchData,
    w: &'a ProgramWire,
    taken: &[ArrayPlace],
    notes: &mut Notes<'a>,
) -> (ok: bool)
    requires
        old(notes).right(*f),
        taken@.len() == w.takes@.len(),
        forall|k: int|
            0 <= k < taken@.len() ==> laid_at(
                *f,
                *l,
                w.takes@[k].slot as int,
                w.takes@[k].array,
                #[trigger] taken@[k],
            ),
    ensures
        ok ==> final(notes).right(*f) && old(notes).all@.is_prefix_of(final(notes).all@)
            && has_first(*final(notes), *f, *l, *w, w.takes@.len() as int),
{
    let ghost began = notes.all@;
    let mut i: usize = 0;
    while i < taken.len()
        invariant
            i <= taken@.len() && taken@.len() == w.takes@.len(),
            forall|k: int|
                0 <= k < taken@.len() ==> laid_at(
                    *f,
                    *l,
                    w.takes@[k].slot as int,
                    w.takes@[k].array,
                    #[trigger] taken@[k],
                ),
            notes.right(*f) && began.is_prefix_of(notes.all@),
            has_first(*notes, *f, *l, *w, i as int),
        decreases taken@.len() - i,
    {
        let ghost was = *notes;
        assert(laid_at(
            *f,
            *l,
            w.takes@[i as int].slot as int,
            w.takes@[i as int].array,
            taken@[i as int],
        ));
        let p = ArrayPlace { buffer: taken[i].buffer, from: taken[i].from, len: taken[i].len };
        if !note(f, notes, p, &w.takes[i].array, false) {
            return false;
        }
        proof {
            assert(notes.has(*f, *l, *w, i as int));
            lemma_first_stay(*f, (*l, *w, i as int), was, *notes);
        }
        i += 1;
    }
    true
}

/// Notes the results of a program, which lie at `given`, behind its arguments.
fn note_given<'a>(
    f: &FrameData,
    l: &LaunchData,
    w: &'a ProgramWire,
    given: &[ArrayPlace],
    notes: &mut Notes<'a>,
) -> (ok: bool)
    requires
        old(notes).right(*f),
        has_first(*old(notes), *f, *l, *w, w.takes@.len() as int),
        given@.len() == w.gives@.len(),
        forall|k: int|
            0 <= k < given@.len() ==> laid_at(
                *f,
                *l,
                slot_of_result(*w, k),
                w.gives@[k].array,
                #[trigger] given@[k],
            ),
    ensures
        ok ==> final(notes).right(*f) && old(notes).all@.is_prefix_of(final(notes).all@)
            && has_first(*final(notes), *f, *l, *w, arrays_of(*w)),
{
    let ghost began = notes.all@;
    let mut r: usize = 0;
    let ghost many = w.takes@.len() as int;
    while r < given.len()
        invariant
            r <= given@.len() && given@.len() == w.gives@.len(),
            many == w.takes@.len(),
            forall|k: int|
                0 <= k < given@.len() ==> laid_at(
                    *f,
                    *l,
                    slot_of_result(*w, k),
                    w.gives@[k].array,
                    #[trigger] given@[k],
                ),
            notes.right(*f) && began.is_prefix_of(notes.all@),
            has_first(*notes, *f, *l, *w, many + r),
        decreases given@.len() - r,
    {
        let ghost was = *notes;
        assert(laid_at(
            *f,
            *l,
            slot_of_result(*w, r as int),
            w.gives@[r as int].array,
            given@[r as int],
        ));
        let p = ArrayPlace { buffer: given[r].buffer, from: given[r].from, len: given[r].len };
        if !note(f, notes, p, &w.gives[r].array, true) {
            return false;
        }
        proof {
            assert(notes.has(*f, *l, *w, many + r));
            lemma_first_stay(*f, (*l, *w, many + r), was, *notes);
        }
        r += 1;
    }
    true
}

/// Two places that agree, and share a byte, in the words of their bytes.
proof fn lemma_agreed(
    at: (Deployment, nat, FrameData),
    args: Args,
    a: ArrayKey,
    b: ArrayKey,
    x: Addr,
)
    requires
        args_ok(at.0, at.1, args) && at.0.plans[at.1 as int].frame == at.2.den(),
        inside(at.2, a.place) && inside(at.2, b.place),
        agree(at.2, a, b),
        bytes_at(args, a.place).contains(x) && bytes_at(args, b.place).contains(x),
    ensures
        a.element == b.element,
        a.given || b.given ==> a.shape == b.shape && a.chips == b.chips && bytes_at(args, a.place)
            == bytes_at(args, b.place),
{
    reveal(agree);
    let f = at.2;
    let s = choose|s: int| #[trigger] agree_at(f, a, b, s);
    if alloc_of(f, a.place) != alloc_of(f, b.place) {
        lemma_set_apart(at.0, at.1, f, args, a.place, b.place);
    } else if !(a.element == b.element && !a.given && !b.given) {
        lemma_shifted(at, args, a.place.buffer, b.place.buffer, s);
        assert(bytes_at(args, a.place) =~= bytes_at(args, b.place));
    }
}

/// Two arrays with keys that agree mean the same wherever they share a byte.
proof fn lemma_mean_the_same(
    at: (Deployment, nat, FrameData),
    of: (LaunchData, ProgramWire, int),
    to: (LaunchData, ProgramWire, int),
    a: ArrayKey,
    b: ArrayKey,
    on: (Args, Mem, Mem),
    x: Addr,
)
    requires
        args_ok(at.0, at.1, on.0) && at.0.plans[at.1 as int].frame == at.2.den(),
        ready(on.0, at.2),
        0 <= of.2 < arrays_of(of.1) && 0 <= to.2 < arrays_of(to.1),
        is_key(at.2, of.0, of.1, of.2, a) && is_key(at.2, to.0, to.1, to.2, b),
        agree(at.2, a, b),
        array_bytes(of.1, of.0, (on.0, on.1), of.2).contains(x),
        array_bytes(to.1, to.0, (on.0, on.2), to.2).contains(x),
    ensures
        a.element == b.element,
        a.given || b.given ==> a.shape == b.shape && a.chips == b.chips && array_bytes(
            of.1,
            of.0,
            (on.0, on.1),
            of.2,
        ) == array_bytes(to.1, to.0, (on.0, on.2), to.2),
{
    lemma_key_bytes(at.2, of, a, (on.0, on.1));
    lemma_key_bytes(at.2, to, b, (on.0, on.2));
    lemma_agreed(at, on.0, a, b, x);
}

/// The bytes of an array are those of its key's place.
pub(crate) proof fn lemma_key_bytes(
    f: FrameData,
    of: (LaunchData, ProgramWire, int),
    k: ArrayKey,
    on: (Args, Mem),
)
    requires
        ready(on.0, f),
        0 <= of.2 < arrays_of(of.1),
        is_key(f, of.0, of.1, of.2, k),
    ensures
        array_bytes(of.1, of.0, on, of.2) == bytes_at(on.0, k.place),
        inside(f, k.place),
{
    let (l, w, n) = of;
    let slot = if is_given(w, n) {
        slot_of_result(w, n - w.takes@.len())
    } else {
        w.takes@[n].slot as int
    };
    lemma_port(f, l, slot, array_at(w, n), k.place, w.mesh as int, on);
}

/// Every array that the first `end` units name is noted.
spec fn noted_until(
    d: DeploymentData,
    q: int,
    ps: Seq<&ProgramWire>,
    notes: Notes,
    end: int,
) -> bool {
    forall|x: NamedArray| #[trigger]
        is_named(d, q, ps, x) && x.unit < end ==> notes.has(
            d.plans@[q].frame,
            launch_at(d, q, x.unit),
            *ps[x.program],
            x.array,
        )
}

/// Two named arrays whose keys are noted mean the same.
proof fn lemma_pair(
    at: (Deployment, nat, FrameData),
    of: (LaunchData, ProgramWire, int),
    to: (LaunchData, ProgramWire, int),
    notes: Notes,
    on: (Args, Mem, Mem),
    x: Addr,
)
    requires
        args_ok(at.0, at.1, on.0) && at.0.plans[at.1 as int].frame == at.2.den(),
        ready(on.0, at.2),
        0 <= of.2 < arrays_of(of.1) && 0 <= to.2 < arrays_of(to.1),
        notes.right(at.2),
        notes.has(at.2, of.0, of.1, of.2) && notes.has(at.2, to.0, to.1, to.2),
        array_bytes(of.1, of.0, (on.0, on.1), of.2).contains(x),
        array_bytes(to.1, to.0, (on.0, on.2), to.2).contains(x),
    ensures
        array_at(of.1, of.2).element == array_at(to.1, to.2).element,
        is_given(of.1, of.2) || is_given(to.1, to.2) ==> array_at(of.1, of.2).shape@ == array_at(
            to.1,
            to.2,
        ).shape@ && array_at(of.1, of.2).place == array_at(to.1, to.2).place && array_bytes(
            of.1,
            of.0,
            (on.0, on.1),
            of.2,
        ) == array_bytes(to.1, to.0, (on.0, on.2), to.2),
{
    reveal(Notes::right);
    let f = at.2;
    let a = choose|k: ArrayKey| #[trigger]
        among_notes(notes.all@, k) && is_key(f, of.0, of.1, of.2, k);
    let b = choose|k: ArrayKey| #[trigger]
        among_notes(notes.all@, k) && is_key(f, to.0, to.1, to.2, k);
    let i = choose|j: int| 0 <= j < notes.all@.len() && (#[trigger] notes.all@[j]).key() == a;
    let j = choose|j: int| 0 <= j < notes.all@.len() && (#[trigger] notes.all@[j]).key() == b;
    if i <= j {
        if i == j {
            lemma_agrees_with_itself(f, a);
        }
        lemma_mean_the_same(at, of, to, a, b, on, x);
    } else {
        lemma_mean_the_same(at, to, of, b, a, (on.0, on.2, on.1), x);
    }
}

/// What the notes of a whole plan say, in the words of `one_array`.
proof fn lemma_one_array(d: DeploymentData, q: int, ps: Seq<&ProgramWire>, notes: Notes)
    requires
        0 <= q < d.plans@.len(),
        notes.right(d.plans@[q].frame),
        noted_until(d, q, ps, notes, d.plans@[q].units@.len() as int),
    ensures
        one_array(d, q, ps),
{
    reveal(one_array);
    let f = d.plans@[q].frame;
    assert(d.den().plans[q].frame == f.den()) by {
        reveal(PlanData::den);
    }
    assert forall|x: NamedArray, y: NamedArray, args: Args, m: Mem, n: Mem, at: Addr|
        #![trigger named_bytes(d, q, ps, x, (args, m)).contains(at), named_bytes(d, q, ps, y, (args, n)).contains(at)]
        is_named(d, q, ps, x) && is_named(d, q, ps, y) && args_ok(d.den(), q as nat, args)
            && named_bytes(d, q, ps, x, (args, m)).contains(at) && named_bytes(
            d,
            q,
            ps,
            y,
            (args, n),
        ).contains(at) implies mean_the_same(
        ps,
        x,
        y,
        (named_bytes(d, q, ps, x, (args, m)), named_bytes(d, q, ps, y, (args, n))),
    ) by {
        lemma_frame_params(d.den(), q as nat, args, f);
        assert(ready(args, f)) by {
            reveal(ready);
        }
        lemma_pair(
            (d.den(), q as nat, f),
            (launch_at(d, q, x.unit), *ps[x.program], x.array),
            (launch_at(d, q, y.unit), *ps[y.program], y.array),
            notes,
            (args, m, n),
            at,
        );
    }
}

/// The last arrays of a frame of which nothing is noted.
pub(crate) fn no_notes<'a>(f: &FrameData) -> (r: Notes<'a>)
    ensures
        r.right(*f) && r.all@.len() == 0,
{
    let mut last: Vec<Option<usize>> = Vec::new();
    while last.len() < f.allocs.len()
        invariant
            last@.len() <= f.allocs@.len(),
            forall|a: int| 0 <= a < last@.len() ==> (#[trigger] last@[a]) is None,
        decreases f.allocs@.len() - last@.len(),
    {
        last.push(None);
    }
    proof {
        reveal(Notes::right);
    }
    Notes { all: Vec::new(), last }
}

/// Whether an array means the same to all programs of plan `q`.
///
/// # Errors
/// The first unit with an array that another one means otherwise.
pub fn check_one_array(d: &DeploymentData, q: usize, ps: &[&ProgramWire]) -> (r: Result<
    (),
    (usize, ProgramMisfit),
>)
    requires
        q < d.plans@.len(),
        texts_differ(ps@),
    ensures
        r is Ok ==> one_array(*d, q as int, ps@),
{
    let f = &d.plans[q].frame;
    let mut notes = no_notes(f);
    let mut steps: u64 = 0;
    let mut u: usize = 0;
    while u < d.plans[q].units.len()
        invariant
            q < d.plans@.len() && *f == d.plans@[q as int].frame,
            u <= d.plans@[q as int].units@.len(),
            texts_differ(ps@),
            notes.right(*f),
            noted_until(*d, q as int, ps@, notes, u as int),
        decreases d.plans@[q as int].units@.len() - u,
    {
        let at = d.plans[q].units[u].contract.0;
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
            let ghost was = notes;
            if !note_program(f, l, ps[i], &mut notes, &mut steps) {
                return Err((u, ProgramMisfit::OtherArray));
            }
            proof {
                lemma_unit_noted(*d, (q as int, u as int), ps@, i as int, was, notes);
            }
        }
        u += 1;
    }
    proof {
        lemma_one_array(*d, q as int, ps@, notes);
    }
    Ok(())
}

/// With the arrays of one unit more, those of all units so far are noted.
proof fn lemma_unit_noted(
    d: DeploymentData,
    at: (int, int),
    ps: Seq<&ProgramWire>,
    i: int,
    was: Notes,
    notes: Notes,
)
    requires
        texts_differ(ps),
        0 <= i < ps.len() && launch_at(d, at.0, at.1).digest@ == ps[i].text_sha256@,
        noted_until(d, at.0, ps, was, at.1),
        was.all@.is_prefix_of(notes.all@),
        has_first(notes, d.plans@[at.0].frame, launch_at(d, at.0, at.1), *ps[i], arrays_of(*ps[i])),
    ensures
        noted_until(d, at.0, ps, notes, at.1 + 1),
{
    let (q, u) = at;
    let f = d.plans@[q].frame;
    assert forall|x: NamedArray| #[trigger]
        is_named(d, q, ps, x) && x.unit < u + 1 implies notes.has(
        f,
        launch_at(d, q, x.unit),
        *ps[x.program],
        x.array,
    ) by {
        if x.unit < u {
            lemma_has_stays(f, (launch_at(d, q, x.unit), *ps[x.program], x.array), was, notes);
        } else {
            reveal(texts_differ);
            assert(ps[x.program].text_sha256@ == ps[i].text_sha256@);
            assert(x.program == i);
        }
    }
}

/// Whether no two programs have one text.
pub fn check_texts_differ(ps: &[&ProgramWire]) -> (r: bool)
    ensures
        r ==> texts_differ(ps@),
{
    let mut j: usize = 0;
    while j < ps.len()
        invariant
            j <= ps@.len(),
            forall|x: int, y: int|
                #![trigger ps@[x], ps@[y]]
                0 <= x < y < j ==> ps@[x].text_sha256@ != ps@[y].text_sha256@,
        decreases ps@.len() - j,
    {
        let mut i: usize = 0;
        while i < j
            invariant
                i <= j < ps@.len(),
                forall|x: int|
                    0 <= x < i ==> (#[trigger] ps@[x]).text_sha256@ != ps@[j as int].text_sha256@,
            decreases j - i,
        {
            if same_bytes(ps[i].text_sha256.as_slice(), ps[j].text_sha256.as_slice()) {
                return false;
            }
            i += 1;
        }
        j += 1;
    }
    proof {
        reveal(texts_differ);
    }
    true
}

} // verus!
