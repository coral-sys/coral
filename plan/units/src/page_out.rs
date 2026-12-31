//! The served KV-cache write, as a unit output: token `t` stores its values at slot `T[t]`, in page
//! `q = T[t] / pp` at cached position `r = T[t] % pp`. A page has room for more than one kind of
//! cached position, so the byte address is `base + pb * q + rb * r + w * e` and not a multiple of
//! the slot.
//!
//! The view's coordinates are (token, 0, element, page, cached position in the page); two guards
//! pin the page and the cached position to the slot, and a first guard says that the slot is not
//! negative: vLLM skips a padded token, whose slot is -1. That guard is the output's live term.
//!
//! Facts, at the memory the unit starts from, over the tokens whose slot is not negative
//! (`slot_low`, `slot_distinct`): every such slot is below `pp * np`, and different ones have
//! different slots. They say nothing of padded tokens, which may all have slot -1.
//!
//! The page count `np` is a term over the plan's parameters, not a number: a pool's size is chosen
//! at start-up. It is at least 1 for every parameter value the frame admits (`pages_some`).
//!
//! That each stored element has one point and no two share a byte is asked of every output alike
//! (`one_output`). That two outputs of a unit which share pages never meet is `unit_pairs`'s, and
//! where cached positions fit a page and when two values lie apart is `paged_value_layout`' rule.
#![allow(
    clippy::question_mark,
    reason = "Verus has no specification for `?` on an Option"
)]
#![allow(
    clippy::collapsible_match,
    reason = "a proof block follows each condition"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_analysis::coverage::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::defined::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::page_bound::*;
use coral_plan_analysis::ranges::*;
use coral_plan_analysis::room::*;
use coral_plan_ir::terms::*;
use crate::paged_value_layout::PagedValueLayoutData;
#[cfg(verus_keep_ghost)]
use crate::paged_value_layout::{lemma_cached_positions_apart, value_fits_page, PagedValueLayout};
use crate::words::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_blocks_disjoint, lemma_index_digits};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_commutative;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The numbers of a paged output: cached positions a page (`pp`), pages (`np`), elements a cached
/// position (`ne`), and the bytes of the first cached position (`base`), a page (`pb`), a cached
/// position (`rb`) and an element (`w`).
pub struct Pages {
    /// Cached positions a page.
    pub pp: int,
    /// Pages, as a term over the plan's parameters.
    pub np: Linear,
    /// Elements a cached position.
    pub ne: int,
    /// The first cached position's first byte in a page.
    pub base: int,
    /// Bytes a page.
    pub pb: int,
    /// Bytes between cached positions.
    pub rb: int,
    /// Bytes an element.
    pub w: int,
}

impl Pages {
    /// The cached positions in a page.
    // verus-lint: allow(no-new-open-spec): a record of fields
    pub open spec fn layout(self) -> PagedValueLayout {
        PagedValueLayout { w: self.w, base: self.base, rb: self.rb, ne: self.ne, pr: self.pp }
    }
}

/// A cached position has an element, a page has room for its cached positions, and a cached
/// position for its elements.
// verus-lint: allow(no-new-open-spec): the page numbers a caller reads
pub open spec fn pages_ok(g: Pages) -> bool {
    0 < g.ne && value_fits_page(g.pb, g.layout())
}

/// The slot is not negative: the token is stored.
// verus-lint: allow(no-new-open-spec): a guard, named
pub open spec fn stored(t: Word) -> Seq<Affine> {
    seq![one_word(0, 1, t)]
}

/// How many pages the pool has.
// verus-lint: allow(no-new-open-spec): a term's value, named
pub open spec fn page_count(args: Args, g: Pages) -> Option<int> {
    eval_linear(args, Seq::empty(), g.np)
}

/// The pool has a page, for every parameter value in `ps`.
#[verifier::opaque]
pub open spec fn pages_some(g: Pages, ps: Seq<Ivl>) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, ps) ==> (page_count(args, g) matches Some(n) && n >= 1)
}

/// Every stored token's slot is below `pp * np`: `pp * np - 1 - T[t] >= 0`.
// verus-lint: allow(no-new-open-spec): a fact, named
pub open spec fn slot_low(items: Linear, g: Pages, t: Word) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![items],
        guards: stored(t),
        conclusion: slot_room(g, t),
    }
}

/// `pp * np - 1 - T[t]`.
// verus-lint: allow(no-new-open-spec): a term, named
pub open spec fn slot_room(g: Pages, t: Word) -> Affine {
    Affine { linear: with_page(lin_c(-1), g.pp, g.np), words: seq![(-1int, t)] }
}

/// Different stored tokens have different slots.
// verus-lint: allow(no-new-open-spec): a fact, named
pub open spec fn slot_distinct(items: Linear, t: Word) -> MemAssert {
    MemAssert::Distinct {
        rank: 1,
        bounds: seq![items],
        guards: stored(t),
        value: one_word(0, 1, t),
    }
}

/// The slot of token `i`.
// verus-lint: allow(no-new-open-spec): a word's value, named
pub open spec fn slot(m: Mem, args: Args, t: Word, i: int) -> int {
    word_value(m, args, seq![i], t)->Some_0
}

// ---------------------------------------------------------------- Terms at a point
pub(crate) proof fn lemma_const(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, lin_c(c)) == Some(c),
{
    reveal(sum_strides);
    reveal(sum_terms);
    assert(sum_terms(args, pt, lin_c(c).terms, 0) == Some(0int));
    assert(sum_strides(args, pt, lin_c(c).stride_terms, 0) == Some(0int));
}

/// A word at a token's point is its value for the token.
pub(crate) proof fn lemma_slot_at(m: Mem, args: Args, pt: Point, t: Word)
    requires
        pt.len() >= 1,
        linear_dims_below(t.index, 1),
    ensures
        word_value(m, args, pt, t) == word_value(m, args, seq![pt[0]], t),
{
    reveal(linear_dims_below);
    lemma_linear_prefix(args, pt, seq![pt[0]], t.index, 1);
}

/// `l + k * w` at a point where the word is defined.
pub(crate) proof fn lemma_with_word(m: Mem, args: Args, pt: Point, l: Linear, k: int, t: Word)
    requires
        eval_linear(args, pt, l) is Some,
        word_value(m, args, pt, t) is Some,
    ensures
        eval_affine(m, args, pt, Affine { linear: l, words: seq![(k, t)] }) == Some(
            eval_linear(args, pt, l)->Some_0 + k * word_value(m, args, pt, t)->Some_0,
        ),
{
    reveal(sum_words);
    let a = Affine { linear: l, words: seq![(k, t)] };
    assert(a.words[0] == (k, t));
    reveal_with_fuel(sum_words, 2);
}

/// Guard `k` of a list that holds is not negative.
pub(crate) proof fn lemma_guard_not_negative(
    m: Mem,
    args: Args,
    pt: Point,
    gs: Seq<Affine>,
    k: int,
    x: int,
)
    requires
        guards_hold(m, args, pt, gs),
        0 <= k < gs.len(),
        eval_affine(m, args, pt, gs[k]) == Some(x),
    ensures
        x >= 0,
{
    reveal(guards_hold);
}

pub(crate) proof fn lemma_guards_all(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, xs: Seq<int>)
    requires
        gs.len() == xs.len(),
        forall|k: int|
            0 <= k < gs.len() ==> #[trigger] eval_affine(m, args, pt, gs[k]) == Some(xs[k]),
    ensures
        guards_defined(m, args, pt, gs),
        (forall|k: int| 0 <= k < xs.len() ==> #[trigger] xs[k] >= 0) ==> guards_hold(
            m,
            args,
            pt,
            gs,
        ),
{
    reveal(guards_defined);
    reveal(guards_hold);
}

// ---------------------------------------------------------------- The facts, at one token and at
// two
pub(crate) proof fn lemma_token_box(args: Args, items: Linear, i: int)
    requires
        linear_dims_below(items, 0),
        eval_linear(args, Seq::empty(), items) matches Some(n) && 0 <= i < n,
    ensures
        in_box(args, seq![i], 1, seq![items]),
{
    reveal(in_box);
    reveal(linear_dims_below);
    lemma_linear_prefix(args, seq![i], Seq::empty(), items, 0);
    assert forall|k: int|
        #![trigger eval_linear(args, seq![i], seq![items][k])]
        0 <= k < 1 implies match eval_linear(args, seq![i], seq![items][k]) {
        Some(x) => 0 <= seq![i][k] < x,
        None => false,
    } by {
        assert(k == 0);
    }
}

/// The guard of the facts, at one token.
proof fn lemma_stored(m: Mem, args: Args, t: Word, i: int)
    ensures
        guards_defined(m, args, seq![i], stored(t)) ==> word_value(m, args, seq![i], t) is Some,
        word_value(m, args, seq![i], t) is Some && slot(m, args, t, i) >= 0 ==> guards_hold(
            m,
            args,
            seq![i],
            stored(t),
        ),
{
    reveal(guards_defined);
    reveal(guards_hold);
    let gs = stored(t);
    lemma_word_term(m, args, seq![i], 0, 1, t);
    assert(gs.len() == 1 && gs[0] == one_word(0, 1, t));
    if guards_defined(m, args, seq![i], gs) {
        assert(eval_affine(m, args, seq![i], gs[0]) is Some);
    }
}

/// The conclusion of the range fact, at one token.
proof fn lemma_slot_room(m: Mem, args: Args, g: Pages, t: Word, i: int)
    requires
        linear_dims_below(g.np, 0) && g.np.stride_terms.len() == 0,
        word_value(m, args, seq![i], t) is Some,
    ensures
        page_count(args, g) matches Some(c) ==> eval_affine(m, args, seq![i], slot_room(g, t))
            == Some(g.pp * c - 1 - slot(m, args, t, i)),
{
    let pt = seq![i];
    lemma_linear_prefix(args, pt, Seq::empty(), g.np, 0);
    lemma_const(args, pt, -1);
    if page_count(args, g) is Some {
        lemma_with_page(args, pt, lin_c(-1), g.pp, g.np);
        lemma_with_word(m, args, pt, with_page(lin_c(-1), g.pp, g.np), -1, t);
    }
}

/// A token's slot exists, stored or not, and a stored one is below `pp * np`.
pub(crate) proof fn lemma_slot_low(m: Mem, args: Args, items: Linear, g: Pages, t: Word, i: int)
    requires
        fact_holds(m, args, slot_low(items, g, t)),
        linear_dims_below(items, 0),
        linear_dims_below(g.np, 0) && g.np.stride_terms.len() == 0,
        eval_linear(args, Seq::empty(), items) matches Some(n) && 0 <= i < n,
    ensures
        word_value(m, args, seq![i], t) is Some,
        slot(m, args, t, i) >= 0 ==> (page_count(args, g) matches Some(c) ==> slot(m, args, t, i)
            < g.pp * c),
{
    reveal(holds);
    reveal(guards_defined);
    reveal(guards_hold);
    reveal(in_box);
    reveal(linear_dims_below);
    lemma_token_box(args, items, i);
    match slot_low(items, g, t) {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert(in_box(args, seq![i], rank, bounds));
        },
        _ => {},
    }
    lemma_stored(m, args, t, i);
    if slot(m, args, t, i) >= 0 {
        lemma_all_hold(m, args, slot_low(items, g, t), seq![i]);
        lemma_slot_room(m, args, g, t, i);
    }
}

// ---------------------------------------------------------------- Why it is refused
/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const COUNT: &'static str = "the token count loads an index word";

/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const ROOM: &'static str =
    "a page has no room for its cached positions, or a cached position for its elements";

/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const LENGTH: &'static str = "the cached position length is not the value's length";

/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const SLOT_RANGE: &'static str =
    "no fact at the unit's entry keeps every stored slot inside the pool's pages";

/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const SLOT_TWICE: &'static str = "no fact at the unit's entry says that stored slots differ";

/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const LANE: &'static str = "the view's lane reads a parameter the plan does not have";

/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const NO_PAGE: &'static str =
    "the page count may be zero, or cannot be bounded, at some parameter the frame admits";

/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const LEAVES: &'static str =
    "an element of the last page or cached position may lie outside the pool";

/// See `PINNED`.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const TABLE: &'static str =
    "the slot table shares a tile with a buffer the unit writes, or a write of the unit may leave its buffer";

// ---------------------------------------------------------------- Executable
/// `Pages`, as plan data.
pub struct PagesData<'a> {
    /// Cached positions a page.
    pub pp: i64,
    /// Pages, as a term over the plan's parameters.
    pub np: &'a LinearData,
    /// Elements a cached position.
    pub ne: i64,
    /// The first cached position's first byte in a page.
    pub base: i64,
    /// Bytes a page.
    pub pb: i64,
    /// Bytes between cached positions.
    pub rb: i64,
    /// Bytes an element.
    pub w: i64,
}

impl PagesData<'_> {
    /// The numbers it stands for.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the data
    pub open spec fn den(self) -> Pages {
        Pages {
            pp: self.pp as int,
            np: self.np.den(),
            ne: self.ne as int,
            base: self.base as int,
            pb: self.pb as int,
            rb: self.rb as int,
            w: self.w as int,
        }
    }

    /// The cached positions in a page, as plan numbers.
    pub(crate) fn layout_data(&self) -> (r: PagedValueLayoutData)
        ensures
            r.den() == self.den().layout(),
    {
        PagedValueLayoutData {
            w: self.w as i128,
            base: self.base as i128,
            rb: self.rb,
            ne: self.ne,
            pr: self.pp,
        }
    }
}

/// `pages_ok`, soundly.
pub(crate) fn check_pages_ok(g: &PagesData) -> (ok: bool)
    ensures
        ok ==> pages_ok(g.den()),
{
    g.ne > 0 && g.layout_data().find_rows_end(g.pb).is_some()
}

/// `pp * np - 1`.
fn build_slot_room(g: &PagesData) -> (r: Option<LinearData>)
    ensures
        r matches Some(l) ==> l.den() == with_page(lin_c(-1), g.den().pp, g.den().np),
{
    let one = LinearData { constant: -1, terms: Vec::new(), stride_terms: Vec::new() };
    proof {
        assert(one.den().terms =~= lin_c(-1).terms);
        assert(one.den().stride_terms =~= lin_c(-1).stride_terms);
    }
    compute_offset_at_page_bound(&one, g.pp, g.np)
}

/// `a` is `room - t`.
fn room_is(a: &AffineData, room: &LinearData, t: &WordData) -> (ok: bool)
    ensures
        ok ==> a.den() == (Affine { linear: room.den(), words: seq![(-1int, t.den())] }),
{
    if a.words.len() != 1 || a.words[0].0 != -1 || !word_eq(&a.words[0].1, t) || !linear_eq(
        &a.linear,
        room,
    ) {
        return false;
    }
    assert(a.den().words =~= seq![(-1int, t.den())]);
    true
}

/// `pages_some`, soundly.
pub(crate) fn check_pages_some(g: &PagesData, ps: &Vec<Ivl>) -> (ok: bool)
    ensures
        ok ==> pages_some(g.den(), ps@),
{
    let none: Vec<Ivl> = Vec::new();
    let r = match linear_range(g.np, ps, &none) {
        Some(r) => r,
        None => return false,
    };
    proof {
        if r.0 >= 1 {
            reveal(pages_some);
            assert forall|args: Args| #[trigger] params_in(args, ps@) implies (page_count(
                args,
                g.den(),
            ) matches Some(n) && n >= 1) by {
                assert(in_ranges(args, Seq::empty(), ps@, none@)) by {
                    reveal(in_ranges);
                }
            }
        }
    }
    r.0 >= 1
}

/// Both facts about the slots are listed.
pub(crate) fn check_slot_facts(
    pre: &Vec<AssertData>,
    items: &LinearData,
    g: &PagesData,
    t: &WordData,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> has_fact(pre@, slot_low(items.den(), g.den(), t.den())) && has_fact(
            pre@,
            slot_distinct(items.den(), t.den()),
        ),
{
    proof {
        reveal(AssertData::den);
    }
    let room = match build_slot_room(g) {
        Some(x) => x,
        None => return Err(SLOT_RANGE),
    };
    let (mut low, mut differ) = (false, false);
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
            room.den() == with_page(lin_c(-1), g.den().pp, g.den().np),
            low ==> has_fact(pre@, slot_low(items.den(), g.den(), t.den())),
            differ ==> has_fact(pre@, slot_distinct(items.den(), t.den())),
        decreases pre@.len() - i,
    {
        *steps = steps.saturating_add(1);
        match &pre[i] {
            AssertData::AllHold { rank, bounds, guards, conclusion } => {
                if *rank == 1 && bounds.len() == 1 && guards.len() == 1 && one_word_is(
                    &guards[0],
                    0,
                    1,
                    t,
                ) && linear_eq(&bounds[0], items) && room_is(conclusion, &room, t) {
                    proof {
                        reveal(AssertData::den);
                        assert(linears_den(bounds@) =~= seq![items.den()]);
                        assert(affines_den(guards@) =~= stored(t.den()));
                        assert(pre@[i as int].den() == slot_low(items.den(), g.den(), t.den()));
                        reveal(has_fact);
                    }
                    low = true;
                }
            },
            AssertData::Distinct { rank, bounds, guards, value } => {
                if *rank == 1 && bounds.len() == 1 && guards.len() == 1 && one_word_is(
                    &guards[0],
                    0,
                    1,
                    t,
                ) && linear_eq(&bounds[0], items) && one_word_is(value, 0, 1, t) {
                    proof {
                        reveal(AssertData::den);
                        assert(linears_den(bounds@) =~= seq![items.den()]);
                        assert(affines_den(guards@) =~= stored(t.den()));
                        assert(pre@[i as int].den() == slot_distinct(items.den(), t.den()));
                        reveal(has_fact);
                    }
                    differ = true;
                }
            },
            _ => {},
        }
        i += 1;
    }
    if !low {
        return Err(SLOT_RANGE);
    }
    if !differ {
        return Err(SLOT_TWICE);
    }
    Ok(())
}

} // verus!
