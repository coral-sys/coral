//! **The write of a value that is kept once in `k` places**, `k` at least 2: a batch token stores
//! it only where its place is the last of a block of `k`.
//!
//! Batch token `t` has the slot `T[t]`, a place of the pool as in `page_out`: place `T[t] % P` of
//! page `T[t] / P`, for `P = k * R` places a page. The value has `R` cached positions a page, one a
//! block. No new table names the cached position: `k` divides `P`, so the slot alone says whether
//! the place ends a block (`T[t] % k == k - 1`) and which packed position the block has
//! (`T[t] / k`).
//!
//! **The view.** (token, 0, element, `z`, page, cached position in the page), six coordinates. No
//! term of a view divides, so the output's pin finds the quotient: its two guards,
//! `T[t] + k - k * z >= 0` and `k * z - 1 - T[t] >= 0`, hold at `z = T[t] / k + 1` alone
//! (`coral_math::blocks::lemma_block_quotient`). The output is live where `T[t] >= 0`, a token that
//! is stored, and `T[t] + 1 - k * z >= 0`, which with the pin says that the place ends its block.
//! Two guards without a word tie page and cached position to `z - 1`.
//!
//! **What is asked**, all of it of the tables that `page_out` has: every slot is `-1` or more, a
//! stored one is below `P * np`, and two stored ones differ. The page count of these facts is in
//! places, so a page whose places `k` does not divide has no such view. The core asks the pin's
//! words of the events' reads (`pin_bound`), so an event declares that it reads the slot of every
//! token (`slots_read`).
//!
//! That each stored element has one point and no two share a byte is asked of every output alike
//! (`one_output`). A value kept at every place has `page_out`'s view and never this one: `k = 1` is
//! refused.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
use crate::page_out::*;
#[cfg(verus_keep_ghost)]
use crate::paged_read::{dims_lin, lemma_dims_one, lemma_no_words};
#[cfg(verus_keep_ghost)]
use coral_math::blocks::{closing_place, lemma_block_quotient, lemma_block_quotient_in};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::*;
use coral_plan_analysis::coverage::*;
use coral_plan_analysis::defined::*;
use coral_plan_analysis::page_bound::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_pinned_at;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_commutative, lemma_mul_is_distributive_add, lemma_mul_unary_negation,
};
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// `T[t] + c - k * z`.
// verus-lint: allow(no-new-open-spec): a term, named
pub open spec fn slot_over(t: Word, c: int, k: int) -> Affine {
    Affine { linear: dims_lin(c, seq![(-k, 3)]), words: seq![(1int, t)] }
}

/// `k * z + c - T[t]`.
// verus-lint: allow(no-new-open-spec): a term, named
pub open spec fn slot_under(t: Word, c: int, k: int) -> Affine {
    Affine { linear: dims_lin(c, seq![(k, 3)]), words: seq![(-1int, t)] }
}

/// `r * page + position + 1 - z`.
// verus-lint: allow(no-new-open-spec): a term, named
pub open spec fn slot_excess(r: int) -> Affine {
    Affine { linear: dims_lin(1, seq![(r, 4), (1, 5), (-1, 3)]), words: Seq::empty() }
}

/// `z - 1 - r * page - position`.
// verus-lint: allow(no-new-open-spec): a term, named
pub open spec fn slot_shortfall(r: int) -> Affine {
    Affine { linear: dims_lin(-1, seq![(1, 3), (-r, 4), (-1, 5)]), words: Seq::empty() }
}

/// `r * np + 1`: one more than the packed positions of the pool.
// verus-lint: allow(no-new-open-spec): a term, named
pub open spec fn cached_positions_up(g: Pages) -> Linear {
    with_page(lin_c(1), g.pp, g.np)
}

/// **The six guards** of a packed write of the slot `t`: the live terms, the pin's two, and the two
/// that tie the page and the cached position.
// verus-lint: allow(no-new-open-spec): six terms, compared whole
pub open spec fn packed_guards(t: Word, k: int, r: int) -> Seq<Affine> {
    seq![
        one_word(0, 1, t),
        slot_over(t, 1, k),
        slot_over(t, k, k),
        slot_under(t, -1, k),
        slot_excess(r),
        slot_shortfall(r),
    ]
}

/// **The pin**: `z` is one more than the quotient of the slot by `k`, among `up` numbers.
// verus-lint: allow(no-new-open-spec): two guards and their range, compared whole
pub open spec fn packed_pin(t: Word, k: int, up: Linear) -> Pin {
    Pin { guards: seq![slot_over(t, k, k), slot_under(t, -1, k)], count: up }
}

/// The numbers of a packed output: `page_out`'s, with `R` cached positions a page, and the places
/// of a cached position.
pub ghost struct PackedWriteForm {
    /// The view.
    pub v: View,
    /// The token count.
    pub items: Linear,
    /// The page numbers: `pp` is the packed positions of a page.
    pub g: Pages,
    /// The slot word.
    pub t: Word,
    /// Places a cached position.
    pub k: int,
}

impl PackedWriteForm {
    /// The live terms: the token is stored, and its place ends a block.
    // verus-lint: allow(no-new-open-spec): two terms, compared whole
    pub open spec fn live(self) -> Seq<Affine> {
        seq![one_word(0, 1, self.t), slot_over(self.t, 1, self.k)]
    }

    /// The pin, over the packed positions of the pool and one.
    // verus-lint: allow(no-new-open-spec): the pin with its numbers
    pub open spec fn pin(self) -> Pin {
        packed_pin(self.t, self.k, cached_positions_up(self.g))
    }

    /// The view's six guards, in their order.
    // verus-lint: allow(no-new-open-spec): the guards with their numbers
    pub open spec fn guards(self) -> Seq<Affine> {
        packed_guards(self.t, self.k, self.g.pp)
    }

    /// The page numbers counted in places, which are what the slots' facts are about.
    // verus-lint: allow(no-new-open-spec): one product
    pub open spec fn places(self) -> Pages {
        Pages { pp: self.k * self.g.pp, ..self.g }
    }

    /// **The view** of a packed output.
    #[verifier::opaque]
    pub open spec fn ok(self) -> bool {
        let (v, g, t) = (self.v, self.g, self.t);
        &&& 2 <= self.k && 0 < g.pp
        &&& v.rank == 6
        &&& v.bounds == seq![
            self.items,
            lin_c(1),
            lin_c(g.ne),
            cached_positions_up(g),
            g.np,
            lin_c(g.pp),
        ]
        &&& linear_dims_below(g.np, 0) && g.np.stride_terms.len() == 0
        &&& linear_dims_below(self.items, 0) && linear_dims_below(t.index, 1)
        &&& v.guards == self.guards()
        &&& v.write_units.len() == 1
        &&& v.write_units[0].offset == (Affine {
            linear: dims_lin(g.base, seq![(g.pb, 4), (g.rb, 5), (g.w, 2)]),
            words: Seq::empty(),
        })
        &&& v.write_units[0].dtype.width == g.w
        &&& v.cells == v.write_units
    }

    /// The facts about the slots, at a memory: each is at least `-low`, a stored one lies in the
    /// pool, and two stored ones differ.
    // verus-lint: allow(no-new-open-spec): three facts, named
    pub open spec fn slots(self, m: Mem, args: Args, low: int) -> bool {
        &&& low <= 1 && fact_holds(m, args, slot_least(self.items, self.t, low))
        &&& fact_holds(m, args, slot_low(self.items, self.places(), self.t))
        &&& fact_holds(m, args, slot_distinct(self.items, self.t))
    }

    /// Token `i` is there, and the pool has pages.
    // verus-lint: allow(no-new-open-spec): two ranges
    pub open spec fn there(self, args: Args, i: int) -> bool {
        &&& eval_linear(args, Seq::empty(), self.items) matches Some(n) && 0 <= i < n
        &&& page_count(args, self.g) matches Some(c) && c >= 1
    }
}

/// `T[t] + low >= 0` at every token.
// verus-lint: allow(no-new-open-spec): a fact, named
pub open spec fn slot_least(items: Linear, t: Word, low: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![items],
        guards: Seq::empty(),
        conclusion: one_word(low, 1, t),
    }
}

/// View `w` reads the word `t` of every token: an entry of its width for each.
#[verifier::opaque]
pub open spec fn slots_view(w: View, items: Linear, t: Word) -> bool {
    let (b, at) = (word_width(t.kind) as int, t.index.constant);
    &&& w.rank == 3 && w.bounds == seq![items, lin_c(1), lin_c(1)] && w.guards.len() == 0
        && w.cells.len() == 1
    &&& t.index == dims_lin(at, seq![(1, 0)])
    &&& w.cells[0].buffer == t.buffer && w.cells[0].dtype.width == b
    &&& w.cells[0].offset == (Affine {
        linear: dims_lin(b * at, seq![(b, 0)]),
        words: Seq::empty(),
    })
}

// ---------------------------------------------------------------- Terms at a point
/// A term of three coordinates.
pub(crate) proof fn lemma_dims_three(
    args: Args,
    pt: Point,
    c: int,
    a: int,
    b: int,
    d: int,
    at: (nat, nat, nat),
)
    requires
        at.0 < pt.len() && at.1 < pt.len() && at.2 < pt.len(),
    ensures
        eval_linear(args, pt, dims_lin(c, seq![(a, at.0), (b, at.1), (d, at.2)])) == Some(
            c + a * pt[at.0 as int] + b * pt[at.1 as int] + d * pt[at.2 as int],
        ),
{
    reveal(var_val);
    reveal_with_fuel(sum_terms, 4);
    reveal_with_fuel(sum_strides, 1);
    let ts = dims_lin(c, seq![(a, at.0), (b, at.1), (d, at.2)]).terms;
    assert(ts[0] == (a, Var::Dim(DimId(at.0))) && ts[1] == (b, Var::Dim(DimId(at.1))) && ts[2] == (
        d,
        Var::Dim(DimId(at.2)),
    ));
}

/// The terms with the slot, at a point of quotient `pt[3]`: `y` is the slot there.
pub proof fn lemma_slot_terms(m: Mem, args: Args, t: Word, k: int, pt: Point, y: int)
    requires
        pt.len() >= 4,
        word_value(m, args, pt, t) == Some(y),
    ensures
        eval_affine(m, args, pt, one_word(0, 1, t)) == Some(y),
        eval_affine(m, args, pt, slot_over(t, 1, k)) == Some(y + 1 - k * pt[3]),
        eval_affine(m, args, pt, slot_over(t, k, k)) == Some(y + k - k * pt[3]),
        eval_affine(m, args, pt, slot_under(t, -1, k)) == Some(k * pt[3] - 1 - y),
{
    hide(eval_affine);
    lemma_word_term(m, args, pt, 0, 1, t);
    lemma_mul_unary_negation(k, pt[3]);
    lemma_dims_one(args, pt, 1, -k, 3);
    lemma_dims_one(args, pt, k, -k, 3);
    lemma_dims_one(args, pt, -1, k, 3);
    lemma_with_word(m, args, pt, dims_lin(1, seq![(-k, 3)]), 1, t);
    lemma_with_word(m, args, pt, dims_lin(k, seq![(-k, 3)]), 1, t);
    lemma_with_word(m, args, pt, dims_lin(-1, seq![(k, 3)]), -1, t);
}

/// The two terms of the page and the cached position.
proof fn lemma_row_terms(m: Mem, args: Args, pt: Point, r: int)
    requires
        pt.len() == 6,
    ensures
        eval_affine(m, args, pt, slot_excess(r)) == Some(1 + r * pt[4] + pt[5] - pt[3]),
        eval_affine(m, args, pt, slot_shortfall(r)) == Some(pt[3] - 1 - r * pt[4] - pt[5]),
{
    lemma_mul_unary_negation(r, pt[4]);
    lemma_dims_three(args, pt, 1, r, 1, -1, (4, 5, 3));
    lemma_dims_three(args, pt, -1, 1, -r, -1, (3, 4, 5));
    lemma_no_words(m, args, pt, dims_lin(1, seq![(r, 4), (1, 5), (-1, 3)]));
    lemma_no_words(m, args, pt, dims_lin(-1, seq![(1, 3), (-r, 4), (-1, 5)]));
}

/// **The six guards**, at a point of a token with the slot `y`: they are defined, and they hold
/// where the token is stored, `y` ends block `z - 1` and that block has the packed position of the
/// point.
pub proof fn lemma_six_guards(m: Mem, args: Args, t: Word, k: int, r: int, pt: Point, y: int)
    requires
        1 <= k,
        pt.len() == 6,
        word_value(m, args, pt, t) == Some(y),
    ensures
        guards_defined(m, args, pt, packed_guards(t, k, r)),
        guards_hold(m, args, pt, packed_guards(t, k, r)) <==> 0 <= y && k * pt[3] == y + 1 && pt[3]
            == 1 + r * pt[4] + pt[5],
{
    hide(eval_affine);
    let (z, v, gs) = (pt[3], r * pt[4] + pt[5], packed_guards(t, k, r));
    let xs = seq![y, y + 1 - k * z, y + k - k * z, k * z - 1 - y, 1 + v - z, z - 1 - v];
    lemma_slot_terms(m, args, t, k, pt, y);
    lemma_row_terms(m, args, pt, r);
    assert forall|j: int| 0 <= j < gs.len() implies #[trigger] eval_affine(m, args, pt, gs[j])
        == Some(xs[j]) by {
        assert(j == 0 || j == 1 || j == 2 || j == 3 || j == 4 || j == 5);
    }
    lemma_guards_all(m, args, pt, gs, xs);
    if guards_hold(m, args, pt, gs) {
        assert(eval_affine(m, args, pt, gs[0]) == Some(xs[0]));
        lemma_guard_not_negative(m, args, pt, gs, 0, y);
        assert(eval_affine(m, args, pt, gs[1]) == Some(xs[1]));
        lemma_guard_not_negative(m, args, pt, gs, 1, y + 1 - k * z);
        assert(eval_affine(m, args, pt, gs[3]) == Some(xs[3]));
        lemma_guard_not_negative(m, args, pt, gs, 3, k * z - 1 - y);
        assert(eval_affine(m, args, pt, gs[4]) == Some(xs[4]));
        lemma_guard_not_negative(m, args, pt, gs, 4, 1 + v - z);
        assert(eval_affine(m, args, pt, gs[5]) == Some(xs[5]));
        lemma_guard_not_negative(m, args, pt, gs, 5, z - 1 - v);
    }
}

/// **A cached position that such a write stores**: at a point whose guards hold, the token's slot
/// is the place that ends the block of the point's packed position.
pub proof fn lemma_packed_position(m: Mem, args: Args, t: Word, k: int, r: int, pt: Point) -> (y:
    int)
    requires
        1 <= k,
        pt.len() == 6,
        guards_hold(m, args, pt, packed_guards(t, k, r)),
    ensures
        word_value(m, args, pt, t) == Some(y) && 0 <= y,
        y == closing_place(k, r * pt[4] + pt[5]) && pt[3] == 1 + r * pt[4] + pt[5],
{
    hide(eval_affine);
    let gs = packed_guards(t, k, r);
    assert(eval_affine(m, args, pt, gs[0]) is Some) by {
        reveal(guards_hold);
    }
    lemma_word_term(m, args, pt, 0, 1, t);
    let y = word_value(m, args, pt, t)->Some_0;
    lemma_six_guards(m, args, t, k, r, pt, y);
    lemma_mul_is_distributive_add(k, r * pt[4] + pt[5], 1);
    y
}

/// **Where a write stores the cached position**: the guards hold at the point of the packed
/// position that the slot's block has.
pub proof fn lemma_packed_stored(m: Mem, args: Args, t: Word, k: int, r: int, pt: Point)
    requires
        1 <= k,
        pt.len() == 6 && 0 <= r * pt[4] + pt[5] && pt[3] == 1 + r * pt[4] + pt[5],
        word_value(m, args, pt, t) == Some(closing_place(k, r * pt[4] + pt[5])),
    ensures
        guards_hold(m, args, pt, packed_guards(t, k, r)),
{
    lemma_mul_is_distributive_add(k, r * pt[4] + pt[5], 1);
    vstd::arithmetic::mul::lemma_mul_nonnegative(k, r * pt[4] + pt[5]);
    lemma_six_guards(m, args, t, k, r, pt, closing_place(k, r * pt[4] + pt[5]));
}

/// The value of the pin's range.
proof fn lemma_cached_positions_up(args: Args, pt: Point, g: Pages)
    requires
        linear_dims_below(g.np, 0) && g.np.stride_terms.len() == 0,
        page_count(args, g) is Some,
    ensures
        eval_linear(args, pt, g.np) == page_count(args, g),
        eval_linear(args, pt, cached_positions_up(g)) == Some(
            1 + g.pp * page_count(args, g)->Some_0,
        ),
{
    lemma_linear_prefix(args, pt, Seq::empty(), g.np, 0);
    lemma_const(args, pt, 1);
    lemma_with_page(args, pt, lin_c(1), g.pp, g.np);
}

/// The box, coordinate by coordinate, for a pool with a page count.
pub proof fn lemma_packed_box(args: Args, x: PackedWriteForm, pt: Point)
    requires
        x.ok(),
        page_count(args, x.g) is Some,
    ensures
        in_box(args, pt, x.v.rank, x.v.bounds) == ({
            let c = page_count(args, x.g)->Some_0;
            &&& pt.len() == 6 && (eval_linear(args, Seq::empty(), x.items) matches Some(n) && 0
                <= pt[0] < n) && pt[1] == 0 && 0 <= pt[2] < x.g.ne
            &&& 0 <= pt[3] < 1 + x.g.pp * c && 0 <= pt[4] < c && 0 <= pt[5] < x.g.pp
        }),
{
    reveal(PackedWriteForm::ok);
    reveal(in_box);
    let (g, b) = (x.g, x.v.bounds);
    if pt.len() == 6 {
        lemma_linear_prefix(args, pt, Seq::empty(), x.items, 0);
        lemma_const(args, pt, 1);
        lemma_const(args, pt, g.ne);
        lemma_const(args, pt, g.pp);
        lemma_cached_positions_up(args, pt, g);
        assert(b[0] == x.items && b[1] == lin_c(1) && b[2] == lin_c(g.ne) && b[3]
            == cached_positions_up(g) && b[4] == g.np && b[5] == lin_c(g.pp));
        if in_box(args, pt, x.v.rank, b) {
            assert(eval_linear(args, pt, b[0]) is Some && eval_linear(args, pt, b[1]) is Some
                && eval_linear(args, pt, b[2]) is Some);
            assert(eval_linear(args, pt, b[3]) is Some && eval_linear(args, pt, b[4]) is Some
                && eval_linear(args, pt, b[5]) is Some);
        }
        let c = page_count(args, g)->Some_0;
        assert forall|j: int|
            #![trigger eval_linear(args, pt, b[j])]
            (eval_linear(args, Seq::empty(), x.items) matches Some(n) && 0 <= pt[0] < n) && pt[1]
                == 0 && 0 <= pt[2] < g.ne && 0 <= pt[3] < 1 + g.pp * c && 0 <= pt[4] < c && 0
                <= pt[5] < g.pp && 0 <= j < 6 implies match eval_linear(args, pt, b[j]) {
            Some(z) => 0 <= pt[j] < z,
            None => false,
        } by {
            assert(j == 0 || j == 1 || j == 2 || j == 3 || j == 4 || j == 5);
        }
    }
}

// ---------------------------------------------------------------- One token
/// The slot of a token: it exists, it is `-1` or more, and a stored one lies in the pool.
pub proof fn lemma_slot_of(m: Mem, args: Args, x: PackedWriteForm, low: int, i: int) -> (y: int)
    requires
        x.ok(),
        x.slots(m, args, low),
        x.there(args, i),
    ensures
        word_value(m, args, seq![i], x.t) == Some(y),
        -1 <= y && (y >= 0 ==> y < x.k * x.g.pp * page_count(args, x.g)->Some_0),
{
    reveal(PackedWriteForm::ok);
    lemma_slot_low(m, args, x.items, x.places(), x.t, i);
    lemma_token_box(args, x.items, i);
    assert(guards_hold(m, args, seq![i], Seq::<Affine>::empty())) by {
        reveal(guards_hold);
    }
    lemma_all_hold(m, args, slot_least(x.items, x.t, low), seq![i]);
    lemma_word_term(m, args, seq![i], low, 1, x.t);
    slot(m, args, x.t, i)
}

// ---------------------------------------------------------------- Points
// ---------------------------------------------------------------- Storage
/// Where a cell lies.
pub proof fn lemma_packed_cell(m: Mem, args: Args, x: PackedWriteForm, pt: Point)
    requires
        x.ok(),
        pt.len() == 6,
    ensures
        eval_affine(m, args, pt, x.v.write_units[0].offset) == Some(
            x.g.base + x.g.pb * pt[4] + x.g.rb * pt[5] + x.g.w * pt[2],
        ),
{
    reveal(PackedWriteForm::ok);
    let g = x.g;
    lemma_dims_three(args, pt, g.base, g.pb, g.rb, g.w, (4, 5, 2));
    lemma_no_words(m, args, pt, dims_lin(g.base, seq![(g.pb, 4), (g.rb, 5), (g.w, 2)]));
}

// ---------------------------------------------------------------- Words
/// A word that a term with the slot alone loads, at a point of token `i`, is the token's slot.
pub proof fn lemma_slot_word(args: Args, a: Affine, t: Word, pt: Point, z: Addr)
    requires
        a.words.len() == 1 && a.words[0].1 == t,
        linear_dims_below(t.index, 1),
        pt.len() >= 1,
        affine_reads(args, pt, a).contains(z),
    ensures
        word_bytes(args, seq![pt[0]], t).contains(z),
{
    reveal(affine_reads);
    let j = choose|j: int|
        0 <= j < a.words.len() && #[trigger] word_bytes(args, pt, a.words[j].1).contains(z);
    assert(j == 0);
    lemma_linear_prefix(args, pt, seq![pt[0]], t.index, 1);
}

// ---------------------------------------------------------------- Executable: the terms as plan
// data
/// The word of token `pt[0]` in a table with one word a token, from entry `s.1` of buffer `s.0` on.
// verus-lint: allow(no-new-open-spec): a word, named
pub open spec fn slot_word(s: (BufferIx, i64, WordKindData)) -> Word {
    Word {
        buffer: BufferId(s.0.0 as nat),
        index: dims_lin(s.1 as int, seq![(1, 0)]),
        kind: s.2.den(),
    }
}

/// `c + kz * z + w * T[t]`.
fn build_slot_term(s: (BufferIx, i64, WordKindData), c: i64, kz: i64, w: i64) -> (r: AffineData)
    ensures
        r.den() == (Affine {
            linear: dims_lin(c as int, seq![(kz as int, 3)]),
            words: seq![(w as int, slot_word(s))],
        }),
{
    let index = LinearData {
        constant: s.1,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: Vec::new(),
    };
    let word = WordData { buffer: s.0, index, kind: s.2 };
    let linear = LinearData {
        constant: c,
        terms: vec![(kz, VarData::Dim(3))],
        stride_terms: Vec::new(),
    };
    let r = AffineData { linear, words: vec![(w, word)] };
    proof {
        assert(index.den().terms =~= dims_lin(s.1 as int, seq![(1, 0)]).terms);
        assert(index.den().stride_terms =~= Seq::empty());
        assert(linear.den().terms =~= dims_lin(c as int, seq![(kz as int, 3)]).terms);
        assert(linear.den().stride_terms =~= Seq::empty());
        assert(r.den().words =~= seq![(w as int, slot_word(s))]);
    }
    r
}

/// `c + a * pt[i] + b * pt[j] + d * pt[l]`.
fn three_term_x(c: i64, a: (i64, u64), b: (i64, u64), d: (i64, u64)) -> (r: AffineData)
    ensures
        r.den() == (Affine {
            linear: dims_lin(
                c as int,
                seq![(a.0 as int, a.1 as nat), (b.0 as int, b.1 as nat), (d.0 as int, d.1 as nat)],
            ),
            words: Seq::empty(),
        }),
{
    let terms: Vec<(i64, VarData)> =
        vec![(a.0, VarData::Dim(a.1)), (b.0, VarData::Dim(b.1)), (d.0, VarData::Dim(d.1))];
    let r = AffineData {
        linear: LinearData { constant: c, terms, stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        let w = dims_lin(
            c as int,
            seq![(a.0 as int, a.1 as nat), (b.0 as int, b.1 as nat), (d.0 as int, d.1 as nat)],
        );
        assert(r.den().linear.terms =~= w.terms);
        assert(r.den().linear.stride_terms =~= w.stride_terms);
        assert(r.den().words =~= Seq::empty());
    }
    r
}

/// `packed_guards`, as plan data.
pub fn build_packed_guards(s: (BufferIx, i64, WordKindData), k: i64, r: i64) -> (gs: Vec<
    AffineData,
>)
    requires
        0 < k && 0 < r,
    ensures
        affines_den(gs@) == packed_guards(slot_word(s), k as int, r as int),
{
    let ghost t = slot_word(s);
    let gs =
        vec![
        build_slot_live_term(s),
        build_slot_term(s, 1, -k, 1),
        build_slot_term(s, k, -k, 1),
        build_slot_term(s, -1, k, -1),
        three_term_x(1, (r, 4), (1, 5), (-1, 3)),
        three_term_x(-1, (1, 3), (-r, 4), (-1, 5)),
    ];
    assert(affines_den(gs@) =~= packed_guards(t, k as int, r as int));
    gs
}

/// `T[t]`.
fn build_slot_live_term(s: (BufferIx, i64, WordKindData)) -> (r: AffineData)
    ensures
        r.den() == one_word(0, 1, slot_word(s)),
{
    let index = LinearData {
        constant: s.1,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: Vec::new(),
    };
    let linear = LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() };
    let r = AffineData { linear, words: vec![(1, WordData { buffer: s.0, index, kind: s.2 })] };
    proof {
        assert(index.den().terms =~= dims_lin(s.1 as int, seq![(1, 0)]).terms);
        assert(index.den().stride_terms =~= Seq::empty());
        assert(linear.den().terms =~= lin_c(0).terms && linear.den().stride_terms =~= lin_c(
            0,
        ).stride_terms);
        assert(r.den().words =~= one_word(0, 1, slot_word(s)).words);
    }
    r
}

/// `packed_pin`, as plan data.
pub fn build_packed_pin(s: (BufferIx, i64, WordKindData), k: i64, count: LinearData) -> (p: PinData)
    requires
        0 < k,
    ensures
        p.den() == packed_pin(slot_word(s), k as int, count.den()),
{
    let p = PinData {
        guards: vec![build_slot_term(s, k, -k, 1), build_slot_term(s, -1, k, -1)],
        count,
    };
    assert(p.den().guards =~= packed_pin(slot_word(s), k as int, count.den()).guards);
    p
}

} // verus!
