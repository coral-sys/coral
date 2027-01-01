//! **What the pinned kernel of DeepSeek-V4's experts gives a row is the operator's sum over the
//! row's experts** (`lemma_adds_the_row`), where the list of tiles is the program's
//! ([`super::tile_choices`]) and the kernel's arrays have the chip's experts.
//!
//! The kernel adds over the places of its tiles that name the row. By the list that is the sum over
//! the step's choices whose expert is the chip's, and of those the row's own are left. What one
//! expert makes of the row by its own bytes is what the operator makes of it
//! ([`super::tiled_alone`]).
//!
//! **Nothing here needs that a dead row is in no tile**: only the row asked for is looked at.
#[cfg(verus_keep_ghost)]
use super::{tile_calls::*, tile_choices::*, tile_list::*, tiled_alone::*, tiled_call::*};
#[cfg(verus_keep_ghost)]
use crate::emit::experts::tiles::TileSizes;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::HloNum;
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::{cell, real_of};
#[cfg(verus_keep_ghost)]
use coral_math::{index::lemma_split_digits, sum::*};
#[cfg(verus_keep_ghost)]
use coral_op_quant::{experts::expert_part, mx::mx_row};
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The list that the kernel is given.
pub(crate) open spec fn list_of(x: TiledCall) -> TileList {
    TileList { order: x.xs[1], expert: x.xs[2], begin: x.xs[3], size: x.xs[4], chip: x.chip }
}

/// The row `r` that is asked for: what the operator is given of it, and what the program has.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct AskedRow {
    /// The operator's words, by the chip's own first expert.
    pub words: Seq<nat>,
    /// Its seven operands.
    pub ins: Seq<Seq<Tensor>>,
    /// Every row's experts.
    pub ids: HloValue,
    /// And their shares.
    pub shares: HloValue,
    /// The row.
    pub r: int,
}

impl AskedRow {
    /// The words are the list's sizes, and the kernel's.
    pub(crate) open spec fn fits(self, x: TiledCall, s: TileSizes) -> bool {
        &&& words_fit(self.words) && 0 <= self.r < s.rows && 0 < s.chosen
        &&& self.words[1] == s.chosen && self.words[10] == s.count
        &&& self.words[9] == s.first + x.chip * s.count
        &&& x.tiles() == room_of(s).tiles
    }

    /// The operands are the row's, and the weights those of the chip's experts.
    #[verifier::opaque]
    pub(crate) open spec fn is_given(self, x: TiledCall, s: TileSizes) -> bool {
        &&& mx_row(self.ins[0][0], self.words[6], 8, self.words[7]).len() == width()
        &&& forall|j: int|
            0 <= j < s.chosen ==> (#[trigger] cell(self.ids, x.chip, self.r, j)) is Int
        &&& forall|j: int|
            0 <= j < s.chosen ==> #[trigger] self.ins[1][0][j] == real_of(
                cell(self.ids, x.chip, self.r, j),
            )
        &&& forall|j: int|
            0 <= j < s.chosen ==> #[trigger] self.ins[2][0][j] == real_of(
                cell(self.shares, x.chip, self.r, j),
            )
        &&& forall|q: int|
            0 <= q < s.count ==> #[trigger] has_expert_at(self.ins, x, (s.moved as int, q))
    }

    /// What a choice of row `row` adds to number `e` of the row asked for.
    pub(crate) open spec fn adds(self, x: TiledCall, e: int) -> Addend {
        |row: int, expert: int, share: HloNum|
            if row == self.r {
                expert_part(
                    of_one_expert(self.words),
                    x.alone(self.ins[0][0], expert, real_of(share)),
                    0,
                    e,
                )
            } else {
                0real
            }
    }

    /// The operator's terms.
    pub(crate) open spec fn parts(self, e: int) -> spec_fn(int) -> real {
        |j: int| expert_part(self.words, self.ins, j, e)
    }
}

/// The kernel's sum is that of the list's places.
proof fn lemma_sum_by_places(x: TiledCall, a: AskedRow, e: int)
    ensures
        x.row_sum(a.words, a.ins[0][0], a.r, e) == sum_of_places(
            list_of(x),
            x.xs[5],
            a.adds(x, e),
            x.tiles(),
        ),
{
    let (t, f, u) = (list_of(x), a.adds(x, e), a.ins[0][0]);
    let tiles = tile_adds(t, x.xs[5], f);
    let theirs = |g: int|
        sum_range(|n: int| x.place_adds(a.words, u, (a.r, e), (g, n)), 0, x.size(g));
    assert forall|g: int| 0 <= g < x.tiles() implies #[trigger] theirs(g) == tiles(g) by {
        let (one, other) = (
            |n: int| x.place_adds(a.words, u, (a.r, e), (g, n)),
            place_adds(t, x.xs[5], f, g),
        );
        assert forall|n: int| 0 <= n < x.size(g) implies #[trigger] one(n) == other(n) by {
            assert(x.names(g, n, a.r) <==> x.row_at(x.begin(g) + n) == a.r);
        }
        lemma_sum_range_ext(one, other, 0, x.size(g));
    }
    lemma_sum_range_ext(theirs, tiles, 0, x.tiles());
}

/// What choice `j` of the row adds, by the list and by the operator.
proof fn lemma_choice_of_row(x: TiledCall, a: AskedRow, s: TileSizes, (j, e): (int, int))
    requires
        a.fits(x, s) && a.is_given(x, s) && 0 <= j < s.chosen && 0 <= e < width(),
    ensures
        own_adds((a.ids, a.shares), x.chip, s, a.adds(x, e))(a.r * s.chosen + j) == a.parts(e)(j),
{
    let q = a.r * s.chosen + j;
    lemma_split_digits(a.r as nat, j as nat, s.chosen as nat);
    assert(q / (s.chosen as int) == a.r && q % (s.chosen as int) == j);
    let (id, own) = (cell(a.ids, x.chip, a.r, j), own_expert(a.ids, x.chip, s, q));
    reveal(AskedRow::is_given);
    assert(id is Int);
    assert(a.ins[1][0][j] == real_of(id));
    assert((id->Int_0 as real).floor() == id->Int_0);
    assert(a.ins[2][0][j] == real_of(cell(a.shares, x.chip, a.r, j)));
    assert(a.ins[1][0][j].floor() - a.words[9] == own);
    if 0 <= own < s.count {
        assert(has_expert_at(a.ins, x, (s.moved as int, own)));
        lemma_part_alone(a.words, a.ins, x, s.moved as int, (j, e));
    }
}

/// **The sum over the step's choices has the row's alone left.**
proof fn lemma_sum_of_row(x: TiledCall, a: AskedRow, s: TileSizes, e: int)
    requires
        a.fits(x, s) && a.is_given(x, s) && 0 <= e < width(),
    ensures
        sum_of_choices((a.ids, a.shares), x.chip, s, a.adds(x, e)) == sum_range(
            a.parts(e),
            0,
            s.chosen as int,
        ),
{
    let (rows, k) = (s.rows as nat, s.chosen as nat);
    let own = own_adds((a.ids, a.shares), x.chip, s, a.adds(x, e));
    let blocks = |i: int| sum_range(own, i * k, i * k + k);
    lemma_sum_range_blocks(own, rows, k);
    assert forall|i: int| 0 <= i < rows && i != a.r implies #[trigger] blocks(i) == 0real by {
        assert forall|q: int| i * k <= q < i * k + k implies #[trigger] own(q) == 0real by {
            lemma_split_digits(i as nat, (q - i * k) as nat, k);
            assert(q / (s.chosen as int) == i);
        }
        lemma_sum_range_zero(own, i * k, i * k + k);
    }
    lemma_sum_range_one(blocks, 0, rows as int, a.r);
    assert forall|j: int| 0 <= j < k implies #[trigger] a.parts(e)(j) == own(j + a.r * k) by {
        lemma_choice_of_row(x, a, s, (j, e));
        assert(a.r * s.chosen + j == j + a.r * k);
    }
    lemma_sum_range_shift(own, a.parts(e), a.r * k, 0, k as int);
}

/// **The kernel's sum for the row is the operator's over the row's experts.**
pub(crate) proof fn lemma_adds_the_row(x: TiledCall, a: AskedRow, s: TileSizes, e: int)
    requires
        a.fits(x, s) && a.is_given(x, s) && 0 <= e < width(),
        has_the_choices(list_of(x), x.xs[5], (a.ids, a.shares), s),
    ensures
        x.row_sum(a.words, a.ins[0][0], a.r, e) == sum_range(a.parts(e), 0, s.chosen as int),
{
    lemma_sum_by_places(x, a, e);
    lemma_sum_of_row(x, a, s, e);
    reveal(has_the_choices);
    let f = a.adds(x, e);
    assert(sum_of_places(list_of(x), x.xs[5], f, room_of(s).tiles) == sum_of_choices(
        (a.ids, a.shares),
        x.chip,
        s,
        f,
    ));
}

} // verus!
