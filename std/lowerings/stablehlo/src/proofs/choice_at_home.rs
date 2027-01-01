//! **The choice over all parts' lists, each row cut on the chip that is its home, is the
//! contract's** (`lemma_home_joins`). Each chip has its part's list as an array: the scores, and
//! behind them how many entries there are. One exchange gives chip `c` its share of the rows with
//! all parts' lists side by side, in the chips' order; that is the line of the contract
//! (`scores_of`), so the cut of one chip, which takes the first of equal scores, takes what the
//! contract takes. The truths go to all chips as words, 32 to one, by page.
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::*, means, num::*, ops::*, HloMeaning};
use crate::meaning::RunStart;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::{lines::*, sums::*},
    indices::lemma_two,
    joins::*,
    moves::lemma_three,
    rows::*,
    shared_rows::{exchanged, lemma_exchanged, lemma_holds_own},
    truth_words::*,
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_by_scores::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_in_parts::is_taken;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::lemma_each_is_one;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::sum_among;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::*, mul::*, power2::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The sizes
/// How large a choice is: a part has `pages` pages of 32 places, and each of `parts` chips is home
/// to `own` rows.
pub ghost struct HomeSizes {
    /// The rows of one chip.
    pub own: u64,
    /// The pages of one part.
    pub pages: u64,
    /// The parts, one a chip.
    pub parts: u64,
}

impl HomeSizes {
    /// The places of one part.
    pub(crate) open spec fn places(self) -> u64 {
        (self.pages * 32) as u64
    }

    /// The places of all parts.
    pub(crate) open spec fn all(self) -> u64 {
        (self.parts * self.places()) as u64
    }

    /// The pages of all parts.
    pub(crate) open spec fn all_pages(self) -> u64 {
        (self.parts * self.pages) as u64
    }

    /// The numbers of all parts' lists of a row.
    pub(crate) open spec fn wide(self) -> u64 {
        ((self.places() + 1) * self.parts) as u64
    }

    /// All rows.
    pub(crate) open spec fn rows(self) -> u64 {
        (self.own * self.parts) as u64
    }

    /// The sizes that the lines are for.
    pub(crate) open spec fn fit(self) -> bool {
        &&& 1 < self.parts && 1 <= self.pages && self.parts * (self.pages * 32) <= 0x10_0000
        &&& self.own * self.parts <= u64::MAX
    }
}

/// No size is cut off.
pub(crate) proof fn lemma_sizes(s: HomeSizes)
    requires
        s.fit(),
    ensures
        s.places() == s.pages * 32 && 32 <= s.places() <= 0x10_0000,
        s.all() == s.parts * s.places() && 1 <= s.all() <= 0x10_0000,
        s.all_pages() == s.parts * s.pages && s.all_pages() * 32 == s.all(),
        s.all_pages() == s.pages * s.parts,
        s.wide() == s.parts * (s.places() + 1) && s.wide() == (s.places() + 1) * s.parts,
        s.rows() == s.own * s.parts && s.rows() == s.parts * s.own,
{
    let (n, g) = (s.parts as int, s.pages as int);
    lemma_mul_inequality(1, n, g * 32);
    lemma_mul_inequality(1, g * 32, n);
    lemma_mul_is_commutative(n, g * 32);
    lemma_mul_is_associative(n, g, 32);
    lemma_mul_is_commutative(n, g);
    lemma_mul_is_commutative(s.own as int, n);
    lemma_mul_is_distributive_add(n, g * 32, 1);
    lemma_mul_is_commutative(n, g * 32 + 1);
}

/// The sizes as the text counts them.
pub(crate) proof fn lemma_sizes_of(s: HomeSizes, (rows, places, all): (u64, u64, u64))
    requires
        1 < s.parts && places >= 1 && places == s.pages * 32,
        all == s.parts * places && all <= 0x10_0000 && rows == s.own * s.parts,
    ensures
        s.fit() && s.places() == places && s.all() == all && s.rows() == rows,
        s.wide() == (places + 1) * s.parts,
        all as int / 32 == s.all_pages() && all as int / 32 / s.parts as int == s.pages,
{
    lemma_sizes(s);
    lemma_div_by_multiple(s.all_pages() as int, 32);
    lemma_div_by_multiple(s.pages as int, s.parts as int);
}

/// Place `k` of part `d` is one place of the row.
proof fn lemma_place_there(d: int, k: int, own: int, parts: int)
    requires
        0 <= k < own && 0 <= d < parts,
    ensures
        (d * own + k) / own == d,
        (d * own + k) % own == k,
        0 <= d * own + k < parts * own,
{
    lemma_fundamental_div_mod_converse(d * own + k, own, d, k);
    lemma_mul_nonnegative(d, own);
    lemma_mul_is_distributive_add_other_way(own, d, 1);
    lemma_mul_inequality(d + 1, parts, own);
}

/// And each place of the row is a part's.
proof fn lemma_place_whose(q: int, own: int, parts: int)
    requires
        0 <= q < parts * own && own >= 1,
    ensures
        0 <= q / own < parts,
        0 <= q % own < own,
        q == q / own * own + q % own,
{
    lemma_fundamental_div_mod(q, own);
    lemma_mod_bound(q, own);
    lemma_div_pos_is_pos(q, own);
    lemma_mul_is_commutative(own, q / own);
    if q / own >= parts {
        lemma_mul_inequality(parts, q / own, own);
    }
}

// ---------------------------------------------------------------- The exchange
/// The lists of the chip's own rows, `[own, parts, places + 1]`.
pub(crate) open spec fn lists_by(list: HloMeaning, s: HomeSizes) -> HloMeaning {
    means::reshape(
        means::all_to_all(
            Cut { axis: 1, parts: s.parts },
            0,
            list,
            long_of(Element::F32, s.own, s.wide()),
        ),
        deep_of(Element::F32, s.own, s.parts, (s.places() + 1) as u64),
    )
}

/// The scores of all parts side by side, `[own, places of all]`.
pub(crate) open spec fn scores_by(list: HloMeaning, s: HomeSizes) -> HloMeaning {
    means::reshape(
        means::slice(
            sliced_from(3, 2, 0),
            lists_by(list, s),
            deep_of(Element::F32, s.own, s.parts, s.places()),
        ),
        long_of(Element::F32, s.own, s.all()),
    )
}

/// How many entries each part has, `[own, parts]`.
pub(crate) open spec fn counts_by(list: HloMeaning, s: HomeSizes) -> HloMeaning {
    means::reshape(
        means::slice(
            sliced_from(3, 2, s.places()),
            lists_by(list, s),
            deep_of(Element::F32, s.own, s.parts, 1),
        ),
        long_of(Element::F32, s.own, s.parts),
    )
}

/// Which places have an entry: those whose number in their part is below its count.
pub(crate) open spec fn there_by(list: HloMeaning, s: HomeSizes) -> HloMeaning {
    let of = deep_of(Element::F32, s.own, s.parts, s.places());
    means::reshape(
        means::compare(
            Order::Lt,
            means::convert(means::iota(2, deep_of(Element::I32, s.own, s.parts, s.places())), of),
            means::broadcast(seq![0usize, 1usize], counts_by(list, s), of),
            deep_of(Element::Bool, s.own, s.parts, s.places()),
        ),
        long_of(Element::Bool, s.own, s.all()),
    )
}

/// One place of a run: chip `c`, its row `t`, and place `j` of part `p`.
pub ghost struct AtHome {
    /// The run.
    pub w: RunStart,
    /// The chip.
    pub c: int,
    /// The chip's row.
    pub t: int,
}

impl AtHome {
    /// The row among all.
    pub(crate) open spec fn row(self, s: HomeSizes) -> int {
        self.c * s.own + self.t
    }

    /// An exact run over as many chips as there are parts, each with its list.
    pub(crate) open spec fn is_of(self, list: HloMeaning, s: HomeSizes) -> bool {
        &&& s.fit() && self.w.exact && self.w.chips == s.parts
        &&& 0 <= self.c < s.parts && 0 <= self.t < s.own
        &&& list(self.w).ty == long_of(Element::F32, s.rows(), (s.places() + 1) as u64)
    }
}

/// **The exchange:** number `j` of part `p`'s list of a row is what chip `p` has of it.
proof fn lemma_sent(list: HloMeaning, s: HomeSizes, a: AtHome, (p, j): (int, int))
    requires
        a.is_of(list, s),
        0 <= p < s.parts && 0 <= j <= s.places(),
    ensures
        deep(lists_by(list, s)(a.w), a.c, a.t, p, j) == cell(list(a.w), p, a.row(s), j),
{
    lemma_sizes(s);
    let (n, e) = (s.places() + 1, p * (s.places() + 1) + j);
    let to = long_of(Element::F32, s.own, s.wide());
    let sent = means::all_to_all(Cut { axis: 1, parts: s.parts }, 0, list, to);
    lemma_place_there(p, j, n, s.parts as int);
    lemma_mul_is_commutative(n, s.parts as int);
    lemma_exchanged(
        list,
        long_of(Element::F32, s.rows(), (s.places() + 1) as u64),
        to,
        s.parts,
        a.w,
        (a.c, a.t, e),
    );
    assert(cell(sent(a.w), a.c, a.t, e) == cell(list(a.w), p, a.row(s), j));
    assert(sent(a.w).ty == to) by {
        reveal(all_to_all);
    }
    lemma_three(s.own, s.parts, (s.places() + 1) as u64, a.t, p, j);
    lemma_two(s.own, s.wide(), a.t, e);
}

/// The score at place `j` of part `p`.
proof fn lemma_score(list: HloMeaning, s: HomeSizes, a: AtHome, (p, j): (int, int))
    requires
        a.is_of(list, s) && is_row(list(a.w), p, a.row(s)),
        0 <= p < s.parts && 0 <= j < s.places(),
    ensures
        cell(scores_by(list, s)(a.w), a.c, a.t, p * s.places() + j) == HloNum::Real(
            row_of(list(a.w), p, a.row(s))[j],
        ),
{
    lemma_sizes(s);
    lemma_sent(list, s, a, (p, j));
    lemma_three(s.own, s.parts, s.places(), a.t, p, j);
    let at = seq![a.t, p, j];
    assert(Seq::new(at.len(), |d: int| at[d] + sliced_from(3, 2, 0)[d]) =~= at);
    assert(is_known(Element::F32, cell(list(a.w), p, a.row(s), j))) by {
        reveal(is_row);
    }
    reveal(row_of);
}

/// How many entries part `p` has.
proof fn lemma_count(list: HloMeaning, s: HomeSizes, a: AtHome, p: int)
    requires
        a.is_of(list, s) && is_row(list(a.w), p, a.row(s)),
        0 <= p < s.parts,
    ensures
        cell(counts_by(list, s)(a.w), a.c, a.t, p) == HloNum::Real(
            row_of(list(a.w), p, a.row(s))[s.places() as int],
        ),
{
    lemma_sizes(s);
    let n = s.places() as int;
    lemma_sent(list, s, a, (p, n));
    lemma_three(s.own, s.parts, 1, a.t, p, 0);
    lemma_mul_basics(s.parts as int);
    lemma_mul_basics(p);
    let at = seq![a.t, p, 0int];
    assert(Seq::new(at.len(), |d: int| at[d] + sliced_from(3, 2, s.places())[d]) =~= seq![
        a.t,
        p,
        n,
    ]);
    assert(is_known(Element::F32, cell(list(a.w), p, a.row(s), n))) by {
        reveal(is_row);
    }
    reveal(row_of);
}

/// Place `j` of part `p` has an entry where `j` is below the part's count.
proof fn lemma_there(list: HloMeaning, s: HomeSizes, a: AtHome, (p, j): (int, int))
    requires
        a.is_of(list, s) && is_row(list(a.w), p, a.row(s)),
        0 <= p < s.parts && 0 <= j < s.places(),
    ensures
        cell(there_by(list, s)(a.w), a.c, a.t, p * s.places() + j) == truth(
            (j as real) < row_of(list(a.w), p, a.row(s))[s.places() as int],
        ),
{
    lemma_sizes(s);
    let of = deep_of(Element::F32, s.own, s.parts, s.places());
    let place = means::convert(
        means::iota(2, deep_of(Element::I32, s.own, s.parts, s.places())),
        of,
    );
    let spread = means::broadcast(seq![0usize, 1usize], counts_by(list, s), of);
    lemma_count(list, s, a, p);
    lemma_spread(counts_by(list, s), of, a.w, (a.c, a.t, p, j));
    assert(deep(place(a.w), a.c, a.t, p, j) == HloNum::Real(j as real)) by {
        reveal(converted);
    }
    let on = means::compare(
        Order::Lt,
        place,
        spread,
        deep_of(Element::Bool, s.own, s.parts, s.places()),
    );
    assert(deep(on(a.w), a.c, a.t, p, j) == truth(
        (j as real) < row_of(list(a.w), p, a.row(s))[s.places() as int],
    )) by {
        reveal(compared);
    }
    lemma_three(s.own, s.parts, s.places(), a.t, p, j);
}

// ---------------------------------------------------------------- The cut
/// Which entries of its own rows a chip finds taken: the cut that one chip makes over the scores
/// `[own, places]`, of which `there` are, `most` of them.
pub(crate) open spec fn cut_at_home(
    (score, there): (HloMeaning, HloMeaning),
    (own, places): (u64, u64),
    most: int,
) -> HloMeaning {
    let words = long_of(Element::U32, own, places);
    means::front(
        32,
        (
            means::rank_key(score, means::bits_as(score, words), words),
            there,
            same_everywhere(1, long_of(Element::I32, own, places)),
            same_everywhere(most, short_of(Element::I32, own)),
        ),
        long_of(Element::Bool, own, places),
    )
}

/// The key of a score is the score's own.
proof fn lemma_key(score: HloMeaning, words: Ty, w: RunStart, at: (int, int, int), x: real)
    requires
        w.exact && score(w).ty.element is F32 && words.element is U32,
        cell(score(w), at.0, at.1, at.2) == HloNum::Real(x),
    ensures
        cell(means::rank_key(score, means::bits_as(score, words), words)(w), at.0, at.1, at.2)
            == HloNum::Ranked(Element::F32, x),
{
    reveal(rebitten);
    reveal(ranked_by_bits);
}

/// **A chip finds of its rows what the contract takes**, over all parts' places.
proof fn lemma_cut_at_home(list: HloMeaning, s: HomeSizes, most: nat, a: AtHome, q: int)
    requires
        a.is_of(list, s) && parts_known(list, a.w, a.row(s)),
        1 <= most <= i32::MAX && 0 <= q < s.all(),
    ensures
        cell(
            cut_at_home((scores_by(list, s), there_by(list, s)), (s.own, s.all()), most as int)(
                a.w,
            ),
            a.c,
            a.t,
            q,
        ) == truth(
            is_taken(
                scores_of(parts_of(list, a.w, a.row(s)), s.places() as nat),
                has_entry(parts_of(list, a.w, a.row(s)), s.places() as nat),
                most,
                q,
            ),
        ),
{
    lemma_sizes(s);
    let (w, lists, n) = (a.w, parts_of(list, a.w, a.row(s)), s.places() as int);
    let (t, p) = (scores_of(lists, n as nat), has_entry(lists, n as nat));
    let (score, there) = (scores_by(list, s), there_by(list, s));
    let words = long_of(Element::U32, s.own, s.all());
    let key = means::rank_key(score, means::bits_as(score, words), words);
    let ones = same_everywhere(1, long_of(Element::I32, s.own, s.all()));
    let limit = same_everywhere(most as int, short_of(Element::I32, s.own));
    let at = seq![a.t, q];
    assert(at.drop_last() =~= seq![a.t] && at.last() == q);
    let (ks, xs, ms) = (line(key(w), a.c, at), line(there(w), a.c, at), line(ones(w), a.c, at));
    assert(t.len() == s.all());
    assert forall|x: int| #![trigger ks[x]] #![trigger xs[x]] 0 <= x < t.len() implies ks[x]
        == HloNum::Ranked(Element::F32, t[x]) && xs[x] == truth(p(x)) by {
        lemma_place_whose(x, n, s.parts as int);
        let (d, j) = (x / n, x % n);
        assert(seq![a.t].push(x) =~= seq![a.t, x]);
        assert(is_row(list(w), d, a.row(s))) by {
            reveal(parts_known);
        }
        lemma_score(list, s, a, (d, j));
        lemma_there(list, s, a, (d, j));
        lemma_key(score, words, w, (a.c, a.t, x), t[x]);
    }
    assert forall|x: int| 0 <= x < t.len() implies #[trigger] ms[x] == HloNum::Int(1) by {
        reveal(number);
    }
    lemma_cut_takes((t, p), (ks, xs, ms), most, q);
    assert((limit(w).at)(a.c, seq![a.t]) == HloNum::Int(most as int)) by {
        reveal(number);
    }
    reveal(front_of);
}

// ---------------------------------------------------------------- The words for all chips
/// The words of all chips' rows, each row by page: word `g` of part `p`, `[own, parts, pages]`, is
/// number `g parts + p`, and the chips' rows stand one behind the other.
pub(crate) open spec fn rows_by_page(
    words: HloMeaning,
    (own, pages): (u64, u64),
    parts: u64,
) -> HloMeaning {
    let all = (pages * parts) as u64;
    means::all_gather(
        Cut { axis: 0, parts },
        means::reshape(
            means::transpose(
                seq![0usize, 2usize, 1usize],
                means::reshape(words, deep_of(Element::U32, own, parts, pages)),
                deep_of(Element::U32, own, pages, parts),
            ),
            long_of(Element::U32, own, all),
        ),
        long_of(Element::U32, (own * parts) as u64, all),
    )
}

/// The last two of three dimensions, exchanged.
proof fn lemma_turned(i: (int, int, int))
    ensures
        ({
            let (perm, ix) = (seq![0usize, 2usize, 1usize], seq![i.0, i.1, i.2]);
            Seq::new(ix.len(), |d: int| ix[perm.index_of(d as usize)]) =~= seq![i.0, i.2, i.1]
        }),
{
    let perm = seq![0usize, 2usize, 1usize];
    assert(perm[0] == 0 && perm[1] == 2 && perm[2] == 1);
    assert(perm.index_of(0usize) == 0 && perm.index_of(1usize) == 2 && perm.index_of(2usize) == 1);
}

/// **Number `g parts + p` of row `r`** is, on every chip, word `g` of part `p` of that row on the
/// chip that is its home.
pub(crate) proof fn lemma_by_page(
    words: HloMeaning,
    s: HomeSizes,
    w: RunStart,
    (c, r, g, p): (int, int, int, int),
)
    requires
        s.fit() && w.chips == s.parts,
        words(w).ty == long_of(Element::U32, s.own, s.all_pages()),
        0 <= r < s.rows() && 0 <= g < s.pages && 0 <= p < s.parts,
    ensures
        s.own > 0,
        cell(rows_by_page(words, (s.own, s.pages), s.parts)(w), c, r, g * s.parts + p) == cell(
            words(w),
            r / s.own as int,
            r % s.own as int,
            p * s.pages + g,
        ),
{
    lemma_sizes(s);
    let (own, pages, parts) = (s.own, s.pages, s.parts);
    if own == 0 {
        lemma_mul_basics(parts as int);
    }
    lemma_place_whose(r, own as int, parts as int);
    let (d, t) = (r / own as int, r % own as int);
    let all = (pages * parts) as u64;
    let by_part = means::reshape(words, deep_of(Element::U32, own, parts, pages));
    let by_page = means::transpose(
        seq![0usize, 2usize, 1usize],
        by_part,
        deep_of(Element::U32, own, pages, parts),
    );
    let flat_rows = means::reshape(by_page, long_of(Element::U32, own, all));
    // A word at home.
    lemma_three(own, parts, pages, t, p, g);
    lemma_place_there(p, g, pages as int, parts as int);
    lemma_two(own, s.all_pages(), t, p * pages + g);
    assert(deep(by_part(w), d, t, p, g) == cell(words(w), d, t, p * pages + g));
    lemma_turned((t, g, p));
    assert(deep(by_page(w), d, t, g, p) == deep(by_part(w), d, t, p, g));
    lemma_three(own, pages, parts, t, g, p);
    assert(cell(flat_rows(w), d, t, g * parts + p) == deep(by_page(w), d, t, g, p));
    // And all chips' rows.
    lemma_holds_own(parts as int, c, d);
    let i = seq![r, g * parts + p];
    assert(i.update(0, t) =~= seq![t, g * parts + p]);
    reveal(all_gather);
}

// ---------------------------------------------------------------- The whole
/// **The calls of the choice**, from a chip's own list to the words of all rows.
pub(crate) open spec fn home_choice_by(list: HloMeaning, s: HomeSizes, most: int) -> HloMeaning {
    let on = cut_at_home((scores_by(list, s), there_by(list, s)), (s.own, s.all()), most);
    rows_by_page(words_by(on, s.own, s.all_pages()), (s.own, s.pages), s.parts)
}

/// A sum of bits is the word that the operator speaks of.
proof fn lemma_word_of(on: spec_fn(int) -> bool, p: spec_fn(int) -> bool)
    requires
        forall|i: int| 0 <= i < 32 ==> #[trigger] on(i) == p(i),
    ensures
        word_of(on) == sum_among(p, worth_of_bit(), 32) as real,
{
    let f = |i: int|
        if on(i) {
            pow2(i as nat) as real
        } else {
            0real
        };
    assert forall|i: int| 0 <= i < 32 implies #[trigger] f(i) == if p(i) {
        pow2(i as nat) as real
    } else {
        0real
    } by {
        assert(on(i) == p(i));
    }
    lemma_word_in_reals(p, f, 32);
}

/// **The cell of an entry**: entry `i` of page `g parts + d` is at place `32 g + i` of part `d`.
proof fn lemma_cell_of_page(parts: nat, places: nat, (g, d, i): (int, int, int))
    requires
        0 <= g && 0 <= d < parts && 0 <= i < 32,
    ensures
        cell_of(32, parts, places, 32 * (g * parts + d) + i) == d * places + (g * 32 + i),
{
    let page = g * parts + d;
    lemma_fundamental_div_mod_converse(32 * page + i, 32, page, i);
    lemma_fundamental_div_mod_converse(page, parts as int, g, d);
}

/// The words of the operator for these sizes.
pub(crate) open spec fn words_of_choice(s: HomeSizes, most: nat) -> Seq<nat> {
    seq![s.parts as nat, most, 32, s.places() as nat]
}

/// Whether entry `i` of page `g` of part `p` is taken.
spec fn taken_of_page(
    lists: Seq<Seq<Seq<real>>>,
    s: HomeSizes,
    most: nat,
    (g, p): (int, int),
) -> spec_fn(int) -> bool {
    |i: int|
        is_taken(
            scores_of(lists, s.places() as nat),
            has_entry(lists, s.places() as nat),
            most,
            p * s.places() + (g * 32 + i),
        )
}

/// A word at the row's home is the sum of the bits of the entries that are taken.
proof fn lemma_word_at_home(
    list: HloMeaning,
    s: HomeSizes,
    most: nat,
    a: AtHome,
    (g, p): (int, int),
)
    requires
        a.is_of(list, s) && parts_known(list, a.w, a.row(s)),
        1 <= most <= i32::MAX && 0 <= g < s.pages && 0 <= p < s.parts,
    ensures
        ({
            let on = cut_at_home(
                (scores_by(list, s), there_by(list, s)),
                (s.own, s.all()),
                most as int,
            );
            let words = words_by(on, s.own, s.all_pages())(a.w);
            &&& words.ty == long_of(Element::U32, s.own, s.all_pages())
            &&& cell(words, a.c, a.t, p * s.pages + g) == HloNum::Int(
                sum_among(
                    taken_of_page(parts_of(list, a.w, a.row(s)), s, most, (g, p)),
                    worth_of_bit(),
                    32,
                ),
            )
        }),
{
    lemma_sizes(s);
    let on = cut_at_home((scores_by(list, s), there_by(list, s)), (s.own, s.all()), most as int);
    let taken = taken_of_page(parts_of(list, a.w, a.row(s)), s, most, (g, p));
    let word = p * s.pages + g;
    lemma_place_there(p, g, s.pages as int, s.parts as int);
    assert forall|i: int| 0 <= i < 32 implies #[trigger] cell(on(a.w), a.c, a.t, word * 32 + i)
        == truth(taken(i)) by {
        let j = g * 32 + i;
        lemma_mul_is_distributive_add_other_way(32, p * s.pages, g);
        lemma_mul_is_associative(p, s.pages as int, 32);
        assert(word * 32 + i == p * s.places() + j);
        lemma_place_there(p, j, s.places() as int, s.parts as int);
        lemma_cut_at_home(list, s, most, a, p * s.places() + j);
    }
    lemma_word(on, (s.own, s.all_pages()), a.w, (a.c, a.t, word), taken);
}

/// The operator's own number `g parts + p` for lists of these sizes: the sum of the bits of the
/// entries of page `g` of part `p` that are taken.
proof fn lemma_number_of_lists(
    lists: Seq<Seq<Seq<real>>>,
    s: HomeSizes,
    most: nat,
    (g, p): (int, int),
)
    requires
        s.fit() && lists.len() == s.parts && 0 <= g < s.pages && 0 <= p < s.parts,
        forall|q: int|
            0 <= q < lists.len() ==> (#[trigger] lists[q]).len() == 1 && lists[q][0].len()
                == s.places() + 1,
    ensures
        choice_by_scores_exact(words_of_choice(s, most), lists) matches Some(v) && v.len()
            == s.pages * s.parts && 0 <= g * s.parts + p < v.len() && v[g * s.parts + p]
            == sum_among(taken_of_page(lists, s, most, (g, p)), worth_of_bit(), 32) as real,
{
    lemma_sizes(s);
    let (z, n) = (words_of_choice(s, most), s.parts as int);
    let (page, taken) = (g * n + p, taken_of_page(lists, s, most, (g, p)));
    assert(lists_fit(z, lists)) by {
        reveal(lists_fit);
        lemma_each_is_one(lists, s.parts as nat);
    }
    let truths = |i: int| takes_entry(z, lists, 32 * page + i);
    assert forall|i: int| 0 <= i < 32 implies #[trigger] truths(i) == taken(i) by {
        lemma_cell_of_page(s.parts as nat, s.places() as nat, (g, p, i));
    }
    lemma_word_of(truths, taken);
    lemma_place_there(g, p, n, s.pages as int);
    assert(z[0] * z[3] / 32 == s.pages * n) by {
        lemma_div_by_multiple(s.all_pages() as int, 32);
    }
    reveal(choice_by_scores_exact);
}

/// **One number of the result is the operator's**: number `g parts + p` of row `r`, on chip `c`.
proof fn lemma_number_of_choice(
    list: HloMeaning,
    s: HomeSizes,
    most: nat,
    w: RunStart,
    (c, r, g, p): (int, int, int, int),
) -> (x: int)
    requires
        s.fit() && w.exact && w.chips == s.parts,
        list(w).ty == long_of(Element::F32, s.rows(), (s.places() + 1) as u64),
        parts_known(list, w, r) && 1 <= most <= i32::MAX,
        0 <= r < s.rows() && 0 <= g < s.pages && 0 <= p < s.parts,
    ensures
        cell(home_choice_by(list, s, most as int)(w), c, r, g * s.parts + p) == HloNum::Int(x),
        choice_by_scores_exact(words_of_choice(s, most), parts_of(list, w, r)) matches Some(v)
            && v.len() == s.pages * s.parts && 0 <= g * s.parts + p < v.len() && v[g * s.parts + p]
            == x as real,
{
    lemma_sizes(s);
    let (lists, own, n) = (parts_of(list, w, r), s.own as int, s.parts as int);
    let on = cut_at_home((scores_by(list, s), there_by(list, s)), (s.own, s.all()), most as int);
    if own == 0 {
        lemma_mul_basics(n);
    }
    lemma_place_whose(r, own, n);
    let a = AtHome { w, c: r / own, t: r % own };
    assert(a.row(s) == r);
    lemma_word_at_home(list, s, most, a, (g, p));
    lemma_by_page(words_by(on, s.own, s.all_pages()), s, w, (c, r, g, p));
    assert forall|q: int| 0 <= q < lists.len() implies (#[trigger] lists[q]).len() == 1
        && lists[q][0].len() == s.places() + 1 by {
        reveal(row_of);
    }
    lemma_number_of_lists(lists, s, most, (g, p));
    sum_among(taken_of_page(lists, s, most, (g, p)), worth_of_bit(), 32)
}

/// **The choice is the operator of all chips' lists**: what its note says.
pub(crate) proof fn lemma_home_joins(list: HloMeaning, s: HomeSizes, most: nat)
    requires
        s.fit() && 1 <= most <= i32::MAX,
        typed_as(list, long_of(Element::F32, s.rows(), (s.places() + 1) as u64)),
    ensures
        joins::<ChoiceByScores>(
            words_of_choice(s, most),
            s.parts as int,
            s.rows() as int,
            list,
            home_choice_by(list, s, most as int),
        ),
{
    lemma_sizes(s);
    let (z, out) = (words_of_choice(s, most), home_choice_by(list, s, most as int));
    reveal(typed_as);
    assert forall|w: RunStart, c: int, i: int|
        w.exact && w.chips == s.parts && 0 <= c < s.parts && 0 <= i
            < s.rows() implies #[trigger] joins_at::<ChoiceByScores>(z, list, out, w, c, i) by {
        if parts_known(list, w, i) {
            lemma_row_of_choice(list, s, most, w, (c, i));
        }
        reveal(joins_at);
    }
    reveal(joins);
}

/// A whole row of it.
proof fn lemma_row_of_choice(
    list: HloMeaning,
    s: HomeSizes,
    most: nat,
    w: RunStart,
    (c, r): (int, int),
)
    requires
        s.fit() && w.exact && w.chips == s.parts,
        list(w).ty == long_of(Element::F32, s.rows(), (s.places() + 1) as u64),
        parts_known(list, w, r) && 1 <= most <= i32::MAX,
        0 <= r < s.rows(),
    ensures
        ({
            let v = home_choice_by(list, s, most as int)(w);
            &&& is_row(v, c, r)
            &&& choice_by_scores_exact(words_of_choice(s, most), parts_of(list, w, r)) == Some(
                row_of(v, c, r),
            )
        }),
{
    lemma_sizes(s);
    let (v, n) = (home_choice_by(list, s, most as int)(w), s.parts as int);
    let x0 = lemma_number_of_choice(list, s, most, w, (c, r, 0, 0));
    let want = choice_by_scores_exact(words_of_choice(s, most), parts_of(list, w, r))->0;
    assert forall|e: int| 0 <= e < s.pages * s.parts implies #[trigger] cell(v, c, r, e) is Int
        && real_of(cell(v, c, r, e)) == want[e] by {
        lemma_place_whose(e, n, s.pages as int);
        let x = lemma_number_of_choice(list, s, most, w, (c, r, e / n, e % n));
        assert(e / n * n + e % n == e);
    }
    assert(v.ty == long_of(Element::U32, s.rows(), (s.pages * s.parts) as u64)) by {
        reveal(all_gather);
    }
    assert(is_row(v, c, r)) by {
        reveal(is_row);
    }
    assert(row_of(v, c, r) =~= want) by {
        reveal(row_of);
    }
}

} // verus!
