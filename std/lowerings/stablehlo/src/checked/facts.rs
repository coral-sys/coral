//! **The contract's facts about whole numbers hold afterwards** (`leaves_its_facts`,
//! `check_facts`): that a token is one of the vocabulary, or a number that says that there is
//! none.
//!
//! The operator that makes such numbers ends with an operation whose result is an integer between
//! two bounds, whatever comes in, so its note says "each number of the value is from `least` to
//! `most`", in both readings of a run (`bounds_of`). **The bounds are the lemma's behind the
//! note, and no number that a plain part writes**: a note is true of the module that has it
//! (`LoweringNote::holds`). Another shape keeps them, and another integer type that has all of
//! them. **They are asked of the first numbers alone, as many as the fact speaks of**: a step of
//! fewer rows than its table lays the new tokens before the old ones, of which no note says
//! anything (`bounds_at`). The check reads those steps backwards from the result that has the
//! table, and holds the contract's fact against the bounds.
//!
//! That no two experts of a row are one is asked of a whole table, and the note of a choice of
//! experts says it (`facts/alike.rs`).
//!
//! **A fact that no note gives is refused by name**, and so is a fact of a kind that nobody shows:
//! that two tables have no number in common.
use super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::asked::array_at;
#[cfg(verus_keep_ghost)]
use super::blocks::{has_types, lemma_has_types, lemma_volume_of_two, meanings_of, number_of};
use super::blocks::joined_from;
#[cfg(verus_keep_ghost)]
use super::bytes::any_floats;
#[cfg(verus_keep_ghost)]
use super::note::all_hold;
use super::note::{ModuleValues, LoweringNote};
use super::origin::Steps;
#[cfg(verus_keep_ghost)]
use super::outputs::{are_left, is_left, lemma_element_there};
use super::outputs::{elements, Left};
use super::pool::flat::{flat, word_sum, WordSum};
#[cfg(verus_keep_ghost)]
use super::pool::flat::{coordinate, lemma_factors, lemma_simple};
use crate::builder::{count, finished::NotedModule, same_shape};
#[cfg(verus_keep_ghost)]
use crate::builder::finished::values_of;
use crate::compose::formats::{bytes, has_words};
use crate::ir::{Element, Operation, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Module, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, num::*, ops::*, result, unit::*, wire::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::lemma_index_of,
    bytes::{ByteLaunch, UnitBytes},
    indices::{lemma_split_row, lemma_two},
    shared_rows::between_on,
    words::{lemma_word_is_element, word_in},
};
use coral_plan_schema::data::AssertWire;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::ContractWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, KernelContract, Launch};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_is_distributive_add};
use vstd::prelude::*;

pub(crate) mod alike;

verus! {

/// **What this part has to show.** A contract that says no such fact has it (`lemma_no_ints`).
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn leaves_its_facts(p: Program, k: KernelContract, rd: ByteReading) -> bool {
    any_floats(p, k, rd).ints_left()
}

// ---------------------------------------------------------------- The bounds of a value
/// Each of the FIRST `many` numbers of a value, in the order in which it lies in memory, is an
/// integer between the bounds, on each chip, in both readings of a run and whatever the program was
/// given, for each order that the run's own sorts can have (`is_own`).
#[verifier::opaque]
pub(crate) open spec fn firsts_between(
    v: HloMeaning,
    chips: int,
    many: int,
    bounds: (int, int),
) -> bool {
    forall|w: RunStart, c: int, n: int|
        is_own(w.own) && w.chips == chips && 0 <= c < chips && 0 <= n < many ==> (
        #[trigger] number_of(v(w), c, n) matches HloNum::Int(q) && bounds.0 <= q <= bounds.1)
}

/// The first `many` numbers of value `v` of the module lie between the bounds.
pub(crate) open spec fn is_between(f: ModuleValues, v: Val, many: i64, bounds: (i64, i64)) -> bool {
    f.has(v) && firsts_between((f.m)(v), f.chips, many as int, (bounds.0 as int, bounds.1 as int))
}

/// The value of a note and the bounds that it gives for the first `many` numbers of it, if its kind
/// has any. Of a token's choice they are what `lemma_given_between` and
/// `SharedValues::lemma_between` prove (`proofs/shared_rows.rs`), from the clamp that the sampler
/// ends with; of a row's experts what a sort of their numbers can give (`chooses_for_all`).
fn bounds_of(note: &LoweringNote, many: i64) -> (r: Option<(Val, (i64, i64))>)
    ensures
        r matches Some((v, bounds)) ==> forall|f: ModuleValues| #[trigger]
            note.holds(f) && has_types(f) ==> is_between(f, v, many, bounds),
{
    match note {
        LoweringNote::Chosen { value, least, most, .. } => {
            proof {
                reveal(LoweringNote::holds);
                assert forall|f: ModuleValues| #[trigger]
                    note.holds(f) && has_types(f) implies is_between(
                    f,
                    *value,
                    many,
                    (*least, *most),
                ) by {
                    let both = (*least as int, *most as int);
                    lemma_all_firsts((f.m)(*value), f.chips, many as int, both);
                }
            }
            Some((*value, (*least, *most)))
        },
        LoweringNote::Experts { words, rows, value, .. } => {
            if words.len() < 2 || words[0] == 0 || words[0] > i32::MAX as u64 {
                return None;
            }
            let last = words[0] as i64 - 1;
            match rows.checked_mul(words[1]) {
                Some(all) if many >= 0 && many as u64 <= all => {},
                _ => return None,
            }
            proof {
                assert forall|f: ModuleValues| #[trigger]
                    note.holds(f) && has_types(f) implies is_between(
                    f,
                    *value,
                    many,
                    (0, last),
                ) by {
                    lemma_experts_between(f, *note, many as int);
                }
            }
            Some((*value, (0, last)))
        },
        LoweringNote::Made { .. } => None,
        LoweringNote::SharedOut { .. } => None,
        LoweringNote::RoundedSum { .. } => None,
        LoweringNote::LookedUpInPart { .. } => None,
        LoweringNote::LookedUpInWords { .. } => None,
        LoweringNote::Joined { .. } => None,
        LoweringNote::OwnRun { .. } => None,
        LoweringNote::OwnRows { .. } => None,
        LoweringNote::Weighed { .. } => None,
        LoweringNote::Stored { .. } => None,
        LoweringNote::StoredRows(_) => None,
        LoweringNote::EndedPlaces(_) => None,
        LoweringNote::LastRows(_) => None,
        LoweringNote::OfLines(_) => None,
        LoweringNote::AttendWindow(_) | LoweringNote::AttendEntries(_) => None,
        LoweringNote::Coded(_) => None,
        LoweringNote::PartScores(_) | LoweringNote::PartCount(_) => None,
        LoweringNote::Codes(_) => None,
        LoweringNote::Taken { .. } => None,
        LoweringNote::Put { .. } => None,
        LoweringNote::GivenOn { .. } => None,
        LoweringNote::Routed { .. } => None,
        LoweringNote::Gated { .. } => None,
        LoweringNote::GateForAll { .. } => None,
        LoweringNote::Stepped { .. } => None,
        LoweringNote::Fed { .. } => None,
        LoweringNote::Attended { .. } => None,
        LoweringNote::StoredAndAttended { .. } => None,
        LoweringNote::AttendedWindowed(_) => None,
        LoweringNote::Tiled(_) => None,
        LoweringNote::StoredWindowed(_) => None,
    }
}

/// The bounds that a note gives of the first `many` numbers of `v`.
fn noted_bounds(notes: &[LoweringNote], v: Val, many: i64, Ghost(f): Ghost<ModuleValues>) -> (r:
    Option<(i64, i64)>)
    requires
        all_hold(notes@, f) && has_types(f),
    ensures
        r matches Some(bounds) ==> is_between(f, v, many, bounds),
{
    let mut n = notes.len();
    while n > 0
        invariant
            n <= notes@.len() && all_hold(notes@, f) && has_types(f),
        decreases n,
    {
        n -= 1;
        if notes[n].value().0 == v.0 {
            if let Some((value, bounds)) = bounds_of(&notes[n], many) {
                if value.0 == v.0 {
                    proof {
                        reveal(all_hold);
                        assert(notes@[n as int].holds(f));
                        assert(value == v);
                    }
                    return Some(bounds);
                }
            }
        }
    }
    None
}

/// The numbers of experts are below as many as there are.
proof fn lemma_experts_between(f: ModuleValues, note: LoweringNote, many: int)
    requires
        note.holds(f) && has_types(f) && note is Experts,
        0 <= many <= note->Experts_rows * note->Experts_words@[1],
    ensures
        f.has(note->Experts_value),
        firsts_between((f.m)(note->Experts_value), f.chips, many, (0, note->Experts_words@[0] - 1)),
{
    let (v, words) = (note->Experts_value, note->Experts_words@);
    let (rows, chosen, experts) = (note->Experts_rows, words[1], words[0]);
    reveal(LoweringNote::holds);
    reveal(firsts_between);
    assert forall|w: RunStart, c: int, n: int|
        is_own(w.own) && w.chips == f.chips && 0 <= c < f.chips && 0 <= n < many implies (
    #[trigger] number_of((f.m)(v)(w), c, n) matches HloNum::Int(q) && 0 <= q <= experts - 1) by {
        lemma_split_row(rows, chosen, n);
        let j = n % chosen as int;
        alike::lemma_experts_at(f, note, w, (c, n / chosen as int), (j, j));
    }
}

/// Whether integers of type `e` have all numbers from `bounds.0` to `bounds.1`.
pub(crate) fn has_all(e: Element, bounds: (i64, i64)) -> (r: bool)
    ensures
        r ==> !float_format(e) && !(e is Bool) && range(e).0 <= bounds.0 && bounds.1 <= range(e).1,
{
    match e {
        Element::I64 => true,
        Element::I32 => i32::MIN as i64 <= bounds.0 && bounds.1 <= i32::MAX as i64,
        _ => false,
    }
}

/// What holds of all numbers holds of the first ones.
proof fn lemma_all_firsts(x: HloMeaning, chips: int, many: int, bounds: (int, int))
    requires
        between_on(x, chips, bounds.0, bounds.1),
    ensures
        firsts_between(x, chips, many, bounds),
{
    reveal(between_on);
    reveal(firsts_between);
    assert forall|w: RunStart, c: int, n: int|
        is_own(w.own) && w.chips == chips && 0 <= c < chips && 0 <= n < many implies (
    #[trigger] number_of(x(w), c, n) matches HloNum::Int(q) && bounds.0 <= q <= bounds.1) by {
        assert((x(w).at)(c, unflat(x(w).ty.shape, n)) is Int);
    }
}

/// Another integer type that has all of them keeps the bounds.
proof fn lemma_converted(x: HloMeaning, to: Ty, chips: int, many: int, bounds: (int, int))
    requires
        firsts_between(x, chips, many, bounds),
        forall|w: RunStart| (#[trigger] x(w)).ty.shape == to.shape,
        !float_format(to.element) && !(to.element is Bool),
        range(to.element).0 <= bounds.0 && bounds.1 <= range(to.element).1,
    ensures
        firsts_between(means::convert(x, to), chips, many, bounds),
{
    let y = means::convert(x, to);
    reveal(firsts_between);
    assert forall|w: RunStart, c: int, n: int|
        is_own(w.own) && w.chips == chips && 0 <= c < chips && 0 <= n < many implies (
    #[trigger] number_of(y(w), c, n) matches HloNum::Int(q) && bounds.0 <= q <= bounds.1) by {
        reveal(converted);
        assert(x(w).ty.shape == to.shape);
        assert(number_of(x(w), c, n) is Int);
    }
}

/// So does another shape: number `n` stays number `n`.
proof fn lemma_reshaped(x: HloMeaning, to: Ty, chips: int, many: int, bounds: (int, int))
    requires
        firsts_between(x, chips, many, bounds),
        many <= volume(to.shape),
        !float_format(to.element),
    ensures
        firsts_between(means::reshape(x, to), chips, many, bounds),
{
    let y = means::reshape(x, to);
    reveal(firsts_between);
    assert forall|w: RunStart, c: int, n: int|
        is_own(w.own) && w.chips == chips && 0 <= c < chips && 0 <= n < many implies (
    #[trigger] number_of(y(w), c, n) matches HloNum::Int(q) && bounds.0 <= q <= bounds.1) by {
        lemma_index_of(to.shape, n);
        assert(number_of(y(w), c, n) == number_of(x(w), c, n));
    }
}

/// **The first numbers of a join along the rows are those of its first part**, as many as that has.
/// Of the parts behind it nothing is asked and nothing is said: a step of fewer rows than its table
/// lays the new tokens before the old ones.
proof fn lemma_joined(
    parts: Seq<HloMeaning>,
    to: Ty,
    first: Seq<u64>,
    chips: int,
    many: int,
    bounds: (int, int),
)
    requires
        parts.len() > 0 && firsts_between(parts[0], chips, many, bounds),
        forall|w: RunStart| (#[trigger] parts[0](w)).ty.shape == first,
        first.len() == 2 && to.shape.len() == 2,
        first[0] <= to.shape[0] && first[1] == to.shape[1],
        many <= volume(first),
        !float_format(to.element),
    ensures
        firsts_between(means::concatenate(0, parts, to), chips, many, bounds),
{
    let y = means::concatenate(0, parts, to);
    let (own, all, k) = (first[0], to.shape[0], first[1]);
    assert(first =~= seq![own, k] && to.shape =~= seq![all, k]);
    lemma_volume_of_two(own, k);
    reveal(firsts_between);
    assert forall|w: RunStart, c: int, n: int|
        is_own(w.own) && w.chips == chips && 0 <= c < chips && 0 <= n < many implies (
    #[trigger] number_of(y(w), c, n) matches HloNum::Int(q) && bounds.0 <= q <= bounds.1) by {
        lemma_split_row(own, k, n);
        let (row, e) = (n / k as int, n % k as int);
        lemma_two(own, k, row, e);
        lemma_two(all, k, row, e);
        let x = parts[0](w);
        assert(x.ty.shape == first);
        assert(number_of(x, c, n) == (x.at)(c, seq![row, e]));
        assert(means::all_in(parts, w)[0] == x);
        assert(number_of(y(w), c, n) == (x.at)(c, seq![row, e]));
    }
}

/// How many numbers a type has, if they are at least `many`.
fn has_many(t: &Type, many: i64) -> (r: bool)
    ensures
        r ==> 0 <= many <= volume(t.shape@),
{
    match count(&t.shape) {
        Some(n) => many >= 0 && many as u64 <= n,
        None => false,
    }
}

/// **The bounds of the first `many` numbers of value `v`**: those of a note, back through other
/// shapes, other integer types, and the first part of a join along the rows.
pub(crate) fn bounds_at(steps: &Steps<'_>, notes: &[LoweringNote], v: Val, many: i64) -> (r: Option<
    (i64, i64),
>)
    requires
        steps.right(),
        all_hold(notes@, steps.values()),
    ensures
        r matches Some(bounds) ==> is_between(steps.values(), v, many, bounds),
    decreases v.0,
{
    let ghost f = steps.values();
    proof {
        lemma_has_types(steps);
    }
    if let Some(bounds) = noted_bounds(notes, v, many, Ghost(f)) {
        return Some(bounds);
    }
    proof {
        reveal(has_types);
    }
    let to = steps.ty(v)?;
    if let Some((dim, parts)) = joined_from(steps, v) {
        if dim != 0 || parts.is_empty() {
            return None;
        }
        let first = steps.ty(parts[0])?;
        if first.shape.len() != 2 || to.shape.len() != 2 || first.shape[0] > to.shape[0]
            || first.shape[1] != to.shape[1] || !has_many(first, many) {
            return None;
        }
        let bounds = bounds_at(steps, notes, parts[0], many)?;
        if !has_all(to.element, bounds) {
            return None;
        }
        proof {
            let all = meanings_of(f, parts@);
            assert(all[0] == (f.m)(parts@[0]));
            assert forall|w: RunStart| (#[trigger] all[0](w)).ty.shape == first.shape@ by {
                assert((f.m)(parts@[0])(w).ty == f.ty(parts@[0]));
            }
            lemma_joined(
                all,
                f.ty(v),
                first.shape@,
                f.chips,
                many as int,
                (bounds.0 as int, bounds.1 as int),
            );
        }
        return Some(bounds);
    }
    let (op, from) = steps.maker(v)?;
    if from.len() != 1 {
        return None;
    }
    let own = steps.ty(from[0])?;
    let moves = match op {
        Operation::Reshape => has_many(to, many),
        Operation::Convert => same_shape(&own.shape, &to.shape),
        _ => false,
    };
    if !moves {
        return None;
    }
    let bounds = bounds_at(steps, notes, from[0], many)?;
    if !has_all(to.element, bounds) {
        return None;
    }
    proof {
        reveal(result);
        let (x, t) = ((f.m)(from@[0]), f.ty(v));
        let both = (bounds.0 as int, bounds.1 as int);
        if op is Reshape {
            lemma_reshaped(x, t, f.chips, many as int, both);
            assert((f.m)(v) =~= means::reshape(x, t));
        } else {
            assert forall|w: RunStart| (#[trigger] x(w)).ty.shape == t.shape by {
                assert((f.m)(from@[0])(w).ty == f.ty(from@[0]));
            }
            lemma_converted(x, t, f.chips, many as int, both);
            assert((f.m)(v) =~= means::convert(x, t));
        }
    }
    Some(bounds)
}

// ---------------------------------------------------------------- The words of a result
/// The words of `w` are the elements of `left`, from the first on.
pub(crate) open spec fn are_words_of(w: WordSum, left: Left<'_>) -> bool {
    let e = left.array.element;
    &&& w.table.0 == left.buffer.0 && word_in(e) == Some(read_word_kind(w.kind))
    &&& w.index.constant * width(e) == left.first && w.index.param is None
    &&& w.index.d0 == 1 && w.index.d1 == 0 && w.index.d2 == 0 && w.index.d3 == 0 && w.index.d4 == 0
}

/// Whether they are.
fn is_table(w: &WordSum, left: &Left<'_>) -> (r: bool)
    ensures
        r ==> are_words_of(*w, *left),
{
    let e = left.array.element;
    if w.table.0 != left.buffer.0 || !has_words(e, w.kind) {
        return false;
    }
    match w.index.constant.checked_mul(bytes(e) as i64) {
        Some(first) => first == left.first && w.index.is(w.index.constant, (1, 0, 0), (0, 0)),
        None => false,
    }
}

/// The value of a result in a run.
pub(crate) open spec fn left_in(
    module: Module,
    left: Left<'_>,
    (u, r): (UnitBytes, ByteLaunch),
) -> HloValue {
    module.m(left.value)(
        world(module.program(), u.rd, launch_of(u.k), r.args, r.m0, u.exact, r.own),
    )
}

/// **Word `n` of such a table, as a run leaves it, is number `n` of the result's value**, where
/// that is an integer.
pub(crate) proof fn lemma_word_is(
    module: Module,
    types: Seq<Type>,
    (g, left): (int, Left<'_>),
    w: WordSum,
    (u, r): (UnitBytes, ByteLaunch),
    n: int,
)
    requires
        has_types(values_of(module, types)),
        is_left(module, types, launch_of(u.k), g, left),
        u.p == module.program() && u.happened(r),
        are_words_of(w, left),
        0 <= n < volume(left.array.shape@),
    ensures
        number_of(left_in(module, left, (u, r)), left.chip as int, n) matches HloNum::Int(q)
            ==> w.word(r.m1, r.args, seq![n]) == Some(q),
{
    let e = left.array.element;
    let a = array_at(left.buffer, left.first, e);
    let k = read_word_kind(w.kind);
    reveal(UnitBytes::happened);
    reveal(UnitBytes::starts);
    let start = world(module.program(), u.rd, launch_of(u.k), r.args, r.m0, u.exact, r.own);
    lemma_element_there(
        (module, types),
        u.k,
        u.rd,
        (g, left),
        (r.args, r.m0, r.m1),
        (u.exact, r.own),
        n,
    );
    let bs = element_bytes(r.m1, a.begins(r.args), e, n)->0;
    let z = module.m(left.value)(start);
    let q = number_of(z, left.chip as int, n);
    if !(q is Int) {
        return;
    }
    lemma_word_is_element(u.rd, e, k, bs);
    let pt = seq![n];
    lemma_factors(w.index, pt);
    assert(coordinate(pt, 0) == n && coordinate(pt, 1) == 0 && coordinate(pt, 2) == 0 && coordinate(
        pt,
        3,
    ) == 0 && coordinate(pt, 4) == 0);
    assert(w.index.at(r.args, pt) == Some(w.index.constant + n));
    let base = r.args.base[a.buffer];
    let (first, size) = (w.index.constant as int, width(e) as int);
    // By the law and not by search: next to all of the above a product of two unknowns is not
    // always found.
    assert(word_width(k) as int == size && a.start == first * size);
    lemma_mul_is_distributive_add(size, first, n);
    lemma_mul_is_commutative(size, first);
    lemma_mul_is_commutative(size, n);
    assert(word_width(k) * (w.index.constant + n) == a.start + n * width(e));
    assert(addr_plus(base, word_width(k) * (w.index.constant + n)) == addr_plus(
        a.begins(r.args),
        n * width(e),
    ));
}

/// **So it lies between the bounds of the result's value**, and what a run starts from is one of
/// those that a value's facts speak of.
proof fn lemma_word_left(
    module: Module,
    types: Seq<Type>,
    (g, left): (int, Left<'_>),
    w: WordSum,
    (u, r): (UnitBytes, ByteLaunch),
    (many, bounds): (i64, (i64, i64)),
    n: int,
)
    requires
        has_types(values_of(module, types)),
        is_left(module, types, launch_of(u.k), g, left),
        u.p == module.program() && u.happened(r),
        are_words_of(w, left),
        is_between(values_of(module, types), left.value, many, bounds),
        0 <= n < many <= volume(left.array.shape@),
    ensures
        w.word(r.m1, r.args, seq![n]) matches Some(q) && bounds.0 <= q <= bounds.1,
{
    let start = world(module.program(), u.rd, launch_of(u.k), r.args, r.m0, u.exact, r.own);
    lemma_word_is(module, types, (g, left), w, (u, r), n);
    lemma_run_starts(module, types, (g, left), (u, r));
    let f = values_of(module, types);
    reveal(firsts_between);
    assert(number_of((f.m)(left.value)(start), left.chip as int, n) is Int);
}

/// A run starts from what the facts of a value speak of, and the module's values are the check's.
pub(crate) proof fn lemma_run_starts(
    module: Module,
    types: Seq<Type>,
    (g, left): (int, Left<'_>),
    (u, r): (UnitBytes, ByteLaunch),
)
    requires
        is_left(module, types, launch_of(u.k), g, left),
        u.p == module.program() && u.happened(r),
    ensures
        ({
            let f = values_of(module, types);
            let w = world(module.program(), u.rd, launch_of(u.k), r.args, r.m0, u.exact, r.own);
            &&& w.chips == f.chips && is_own(w.own) && 0 <= left.chip < f.chips
            &&& (f.m)(left.value) == module.m(left.value)
        }),
{
    reveal(UnitBytes::happened);
    reveal(is_left);
    reveal(world);
}

// ---------------------------------------------------------------- One fact
/// Fact `a` holds after each run of a unit with this program and this launch.
pub(crate) open spec fn is_kept(module: Module, l: Launch, a: AssertWire) -> bool {
    forall|u: UnitBytes, r: ByteLaunch|
        u.p == module.program() && launch_of(u.k) == l && #[trigger] u.happened(r) ==> !(
        read_assert(a) is Stores) && holds(
            no_codecs(),
            r.m1,
            r.args,
            IMap::empty(),
            read_assert(a),
            IMap::empty(),
        )
}

/// The result whose words these are, with at least `many` of them.
pub(crate) fn table_of<'a>(results: &[Left<'a>], w: &WordSum, many: i64) -> (r: Option<usize>)
    ensures
        r matches Some(g) ==> g < results@.len() && are_words_of(*w, results@[g as int]) && many
            <= volume(results@[g as int].array.shape@),
{
    let mut g: usize = 0;
    while g < results.len()
        invariant
            g <= results@.len(),
        decreases results@.len() - g,
    {
        if is_table(w, &results[g]) {
            // 0 where they are more than 64 bits count.
            let there = elements(results[g].array);
            if many > 0 && many as u64 <= there {
                return Some(g);
            }
        }
        g += 1;
    }
    None
}

/// Whether `base + times * n` is not below 0 for each `n` between the bounds.
fn reaches(base: i64, times: i64, bounds: (i64, i64)) -> (r: bool)
    ensures
        r ==> (times == 1 || times == -1) && forall|n: int|
            bounds.0 <= n <= bounds.1 ==> base + #[trigger] (times * n) >= 0,
{
    let r = if times == 1 {
        match base.checked_add(bounds.0) {
            Some(x) => x >= 0,
            None => false,
        }
    } else if times == -1 {
        match base.checked_sub(bounds.1) {
            Some(x) => x >= 0,
            None => false,
        }
    } else {
        false
    };
    proof {
        if r {
            assert forall|n: int| bounds.0 <= n <= bounds.1 implies base + #[trigger] (times * n)
                >= 0 by {
                lemma_simple(times as int, n);
            }
        }
    }
    r
}

/// A range over the first words of a result, as wide as the bounds of its value, holds after each
/// run. `of` are the fact's bounds, conditions and conclusion; `w` is the conclusion by its parts.
proof fn lemma_range_kept(
    (module, types): (Module, Seq<Type>),
    l: Launch,
    a: AssertWire,
    of: (Seq<Linear>, Seq<Affine>, Affine),
    (g, left): (int, Left<'_>),
    w: WordSum,
    (many, bounds): (i64, (i64, i64)),
)
    requires
        has_types(values_of(module, types)),
        is_left(module, types, l, g, left),
        are_words_of(w, left) && many <= volume(left.array.shape@),
        is_between(values_of(module, types), left.value, many, bounds),
        read_assert(a) == (MemAssert::AllHold {
            rank: 1,
            bounds: of.0,
            guards: of.1,
            conclusion: of.2,
        }),
        of.0.len() == 1 && of.1.len() == 0,
        forall|args: Args, pt: Point|
            pt.len() == 1 ==> #[trigger] eval_linear(args, pt, of.0[0]) == Some(many as int),
        forall|m: Mem, args: Args, pt: Point|
            pt.len() == 1 ==> #[trigger] eval_affine(m, args, pt, of.2) == w.at(m, args, pt),
        w.sum.param is None && w.sum.d0 == 0 && w.sum.d1 == 0 && w.sum.d2 == 0 && w.sum.d3 == 0
            && w.sum.d4 == 0,
        forall|n: int| bounds.0 <= n <= bounds.1 ==> w.sum.constant + #[trigger] (w.times * n) >= 0,
    ensures
        is_kept(module, l, a),
{
    let (bs, gs, c) = of;
    assert forall|u: UnitBytes, r: ByteLaunch|
        u.p == module.program() && launch_of(u.k) == l && #[trigger] u.happened(r) implies !(
    read_assert(a) is Stores) && holds(
        no_codecs(),
        r.m1,
        r.args,
        IMap::empty(),
        read_assert(a),
        IMap::empty(),
    ) by {
        assert forall|pt: Point| #[trigger] in_box(r.args, pt, 1, bs) implies guards_defined(
            r.m1,
            r.args,
            pt,
            gs,
        ) && (guards_hold(r.m1, r.args, pt, gs) ==> match eval_affine(r.m1, r.args, pt, c) {
            Some(x) => x >= 0,
            None => false,
        }) by {
            assert(eval_linear(r.args, pt, bs[0]) == Some(many as int));
            let n = pt[0];
            assert(pt =~= seq![n] && 0 <= n < many);
            lemma_word_left(module, types, (g, left), w, (u, r), (many, bounds), n);
            lemma_factors(w.sum, pt);
            let q = w.word(r.m1, r.args, pt)->0;
            assert(w.sum.at(r.args, pt) == Some(w.sum.constant as int));
            assert(w.sum.constant + w.times * q >= 0);
        }
    }
}

/// Whether fact `a` holds after each run: **a range of the words of one result**, whose value has
/// bounds that are as narrow. It is asked of each number of the box, and the bounds are of each
/// of those numbers, also of a row behind the live ones.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
fn check_fact(
    asked: Asked<'_>,
    steps: &Steps<'_>,
    notes: &[LoweringNote],
    results: &[Left<'_>],
    a: &AssertWire,
) -> (r: Result<(), No>)
    requires
        steps.right() && all_hold(notes@, steps.values()),
        are_left(*steps, read_launch(*asked.launch), results@),
    ensures
        r is Ok ==> is_kept(steps.it(), read_launch(*asked.launch), *a),
{
    let (rank, bounds, guards, conclusion) = match a {
        AssertWire::AllHold { rank, bounds, guards, conclusion } => (
            *rank,
            bounds,
            guards,
            conclusion,
        ),
        AssertWire::Distinct { .. } => {
            return alike::check_none_alike(asked, (steps, notes, results), a);
        },
        AssertWire::Apart { .. } => return Err("that two tables have no number in common"),
        AssertWire::Stores { .. } => return Err("a fact about stored values"),
    };
    if rank != 1 || bounds.len() != 1 || !guards.is_empty() {
        return Err("a range that is asked of some points alone, or of several numbers");
    }
    let (Some(across), Some(w)) = (flat(&bounds[0], 1), word_sum(conclusion, 1)) else {
        return Err("a range of no single word");
    };
    let (many, base) = (across.constant, w.sum.constant);
    if !across.is(many, (0, 0, 0), (0, 0)) || !w.sum.is(base, (0, 0, 0), (0, 0)) {
        return Err("a range that the launch's numbers or the place move");
    }
    let Some(g) = table_of(results, &w, many) else {
        return Err("a range of words that no result of the program has");
    };
    let Some(between) = bounds_at(steps, notes, results[g].value, many) else {
        return Err("a range of numbers of which no note says one");
    };
    if !reaches(base, w.times, between) {
        return Err("a narrower range than the note's");
    }
    proof {
        let (module, types, l) = (steps.it(), steps.kept_types(), read_launch(*asked.launch));
        let of = (read_linears(bounds@), read_affines(guards@), read_affine(*conclusion));
        assert(read_assert(*a) == (MemAssert::AllHold {
            rank: 1,
            bounds: of.0,
            guards: of.1,
            conclusion: of.2,
        })) by {
            reveal(read_assert);
        }
        lemma_has_types(steps);
        assert(is_left(module, types, l, g as int, results@[g as int]));
        assert forall|args: Args, pt: Point| pt.len() == 1 implies #[trigger] eval_linear(
            args,
            pt,
            of.0[0],
        ) == Some(many as int) by {
            lemma_factors(across, pt);
        }
        lemma_range_kept(
            (module, types),
            l,
            *a,
            of,
            (g as int, results@[g as int]),
            w,
            (many, between),
        );
    }
    Ok(())
}

// ---------------------------------------------------------------- All of them
/// All facts of the contract hold after a run of the module, however floats are read.
pub(crate) open spec fn all_facts_left(f: NotedModule, c: ContractWire) -> bool {
    forall|rd: ByteReading| #[trigger] leaves_its_facts(f.it().program(), read_contract(c), rd)
}

/// **Each of the contract's facts that is not shown to hold afterwards, and why.** If there is
/// none, all of them hold (`leaves_its_facts`), however floats are read.
pub(crate) fn check_facts(
    asked: Asked<'_>,
    f: &NotedModule,
    steps: &Steps<'_>,
    results: &[Left<'_>],
) -> (r: Vec<(usize, No)>)
    requires
        asked.right() && steps.right(),
        steps.it() == f.it() && steps.values() == f.values(),
        are_left(*steps, read_launch(*asked.launch), results@),
    ensures
        r@.len() == 0 ==> all_facts_left(*f, *asked.contract),
{
    let (facts, notes) = (&asked.contract.events[0].int_post, f.notes());
    let mut all: Vec<(usize, No)> = Vec::new();
    let mut k: usize = 0;
    while k < facts.len()
        invariant
            k <= facts@.len() && asked.right() && steps.right(),
            all_hold(notes@, steps.values()),
            are_left(*steps, read_launch(*asked.launch), results@),
            all@.len() == 0 ==> forall|j: int|
                0 <= j < k ==> is_kept(
                    steps.it(),
                    read_launch(*asked.launch),
                    #[trigger] facts@[j],
                ),
        decreases facts@.len() - k,
    {
        match check_fact(asked, steps, notes, results, &facts[k]) {
            Ok(()) => {},
            Err(why) => all.push((k, why)),
        }
        k += 1;
    }
    proof {
        if all@.len() == 0 {
            let (p, c) = (f.it().program(), read_contract(*asked.contract));
            asked.lemma_reads();
            assert(c.events[0].int_post == read_asserts(facts@)) by {
                reveal(read_contract);
                reveal(read_event);
            }
            assert forall|rd: ByteReading| #[trigger] leaves_its_facts(p, c, rd) by {
                let u = any_floats(p, c, rd);
                reveal(UnitBytes::ints_left);
                assert forall|r: ByteLaunch| #[trigger] u.happened(r) implies ints_hold(
                    c.events[0].int_post,
                    r.m1,
                    r.args,
                ) by {
                    assert forall|j: int| 0 <= j < facts@.len() implies !(#[trigger] read_asserts(
                        facts@,
                    )[j] is Stores) && holds(
                        no_codecs(),
                        r.m1,
                        r.args,
                        IMap::empty(),
                        read_asserts(facts@)[j],
                        IMap::empty(),
                    ) by {
                        assert(is_kept(steps.it(), read_launch(*asked.launch), facts@[j]));
                    }
                }
            }
        }
    }
    all
}

} // verus!
