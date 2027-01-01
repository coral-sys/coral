//! The proof of `lemma_choice_by_scores`: a cell of the parts' lists is an entry of the text, and
//! an entry has one cell.
#[cfg(verus_keep_ghost)]
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{is_list, score_words};
#[cfg(verus_keep_ghost)]
use crate::copy::{concat_exact, pieces_at, width_upto, Concat};
#[cfg(verus_keep_ghost)]
use crate::examples::{lemma_one_row, lemma_only_row};
#[cfg(verus_keep_ghost)]
use crate::choice_in_parts::{best_among, lemma_filtered, lemma_taken_cells, taken_cells};
#[cfg(verus_keep_ghost)]
use crate::experts::choice::distinct_below;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_real_distrib, lemma_real_mul_nonneg};
#[cfg(verus_keep_ghost)]
use coral_math::pages::lemma_next_multiple;
#[cfg(verus_keep_ghost)]
use coral_math::real::{lemma_none_of, lemma_over_as_product, lemma_over_pos, lemma_root_exists, root};
#[cfg(verus_keep_ghost)]
use coral_math::sum::lemma_sum_range_scale;
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::*, mul::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, lemma_len_subset, set_int_range};

verus! {

/// The place in its part of entry `e`.
pub(super) open spec fn place_in_its_part(run: nat, parts: nat, e: int) -> int {
    e / run as int / parts as int * run as int + e % run as int
}

/// An entry stands at its place, and at no other: `entry_at` and `cell_of` undo each other.
proof fn lemma_entry_at(run: nat, parts: nat, p: int, j: int)
    requires
        run >= 1,
        0 <= p < parts,
        0 <= j,
    ensures
        ({
            let e = entry_at(run, parts, p, j);
            &&& 0 <= e && e / run as int % parts as int == p && place_in_its_part(run, parts, e)
                == j
        }),
{
    let (a, r) = (j / run as int, j % run as int);
    lemma_fundamental_div_mod(j, run as int);
    lemma_mod_bound(j, run as int);
    lemma_div_pos_is_pos(j, run as int);
    lemma_mul_nonnegative(a, parts as int);
    let b = a * parts as int + p;
    lemma_mul_nonnegative(b, run as int);
    lemma_fundamental_div_mod_converse(b * run as int + r, run as int, b, r);
    lemma_fundamental_div_mod_converse(b, parts as int, a, p);
    lemma_mul_is_commutative(run as int, a);
}

pub(super) proof fn lemma_place_in_its_part(run: nat, parts: nat, e: int)
    requires
        run >= 1,
        parts >= 1,
        0 <= e,
    ensures
        0 <= e / run as int % parts as int,
        e / run as int % (parts as int) < parts,
        0 <= place_in_its_part(run, parts, e),
        entry_at(run, parts, e / run as int % parts as int, place_in_its_part(run, parts, e)) == e,
{
    let (b, r) = (e / run as int, e % run as int);
    lemma_fundamental_div_mod(e, run as int);
    lemma_mod_bound(e, run as int);
    lemma_div_pos_is_pos(e, run as int);
    let (a, p) = (b / parts as int, b % parts as int);
    lemma_fundamental_div_mod(b, parts as int);
    lemma_mod_bound(b, parts as int);
    lemma_div_pos_is_pos(b, parts as int);
    lemma_mul_nonnegative(a, run as int);
    lemma_fundamental_div_mod_converse(a * run as int + r, run as int, a, r);
    lemma_mul_is_commutative(parts as int, a);
    lemma_mul_is_commutative(run as int, b);
}

/// **A part's entries fill its places from the first on**: place `j` holds an entry of a text of
/// `n` exactly if it is below the number of the part's entries.
pub proof fn lemma_entries_of(run: nat, parts: nat, p: int, n: nat, j: int)
    requires
        run >= 1,
        0 <= p < parts,
        0 <= j,
    ensures
        j < entries_of(run, parts, p, n) <==> entry_at(run, parts, p, j) < n,
{
    let round = (run * parts) as int;
    let (u, z) = (run as int, parts as int);
    lemma_mul_strictly_positive(u, z);
    let (q, m) = (n as int / round, n as int % round);
    lemma_fundamental_div_mod(n as int, round);
    lemma_mod_bound(n as int, round);
    let (a, r) = (j / u, j % u);
    lemma_fundamental_div_mod(j, u);
    lemma_mod_bound(j, u);
    lemma_div_pos_is_pos(j, u);
    let e = entry_at(run, parts, p, j);
    assert(e == round * a + p * u + r) by {
        lemma_mul_is_distributive_add_other_way(u, a * z, p);
        lemma_mul_is_associative(a, z, u);
        lemma_mul_is_commutative(z, u);
        lemma_mul_is_commutative(a, round);
    }
    assert(0 <= p * u && p * u + u <= round) by {
        lemma_mul_nonnegative(p, u);
        lemma_next_multiple(u, p, z);
        lemma_mul_is_commutative(u, p);
    }
    assert(j == u * a + r);
    lemma_mul_is_commutative(q, u);
    if a < q {
        lemma_next_multiple(round, a, q);
        lemma_next_multiple(u, a, q);
    } else if a > q {
        lemma_next_multiple(round, q, a);
        lemma_next_multiple(u, q, a);
    }
}

/// The score of `coral/block-choice` is that of the parts over the root of `heads * width`.
proof fn lemma_scores(w: Seq<nat>, v: Seq<nat>, ins: Seq<Seq<Tensor>>, e: int)
    requires
        BlockChoice::wf(w),
        v.len() == 8 && v[0] == w[0] && v[1] == w[1] && v[3] == w[4],
        0 <= e < ins[2].len(),
    ensures
        ({
            let r = root(2, (w[0] * w[1]) as real)->Some_0;
            r > 0real && block_scores(w, ins)[e] == (1real / r) * worth(v, ins, e)
        }),
{
    let x = (w[0] * w[1]) as real;
    let r = root(2, x)->Some_0;
    lemma_mul_strictly_positive(w[0] as int, w[1] as int);
    lemma_root_exists(x);
    coral_math::real::lemma_root(2, x, r);
    coral_math::real::lemma_square(r);
    if r == 0real {
        lemma_none_of(r, r);
    }
    let entry = entry_row(ins[2][e], ins[3][e], w[4]);
    let (f, g) = (|h: int| head_worth(v[1], ins, entry, h), |h: int| head_score(w, ins, entry, h));
    assert forall|h: int| 0 <= h < w[0] implies #[trigger] g(h) == (1real / r) * f(h) by {
        let found = xdot(row(ins[0][0], w[1], h as nat), entry);
        let y = (if found >= 0real {
            found
        } else {
            0real
        }) * ins[1][0][h];
        lemma_over_as_product(y, r);
    }
    lemma_sum_range_scale(f, g, 1real / r, 0, w[0] as int);
}

/// A row joined with one number has the number behind it.
pub(super) proof fn lemma_one_behind(places: nat, a: Tensor, b: Tensor)
    requires
        a.len() == places && b.len() == 1,
    ensures
        Concat::exact(seq![1, places, 1], seq![seq![a], seq![b]]) == Some(a + b),
{
    reveal(single);
    reveal(concat_exact);
    let (w, ins) = (seq![1nat, places, 1nat], seq![seq![a], seq![b]]);
    let f = |p: nat| pieces_at(w, ins, p).flatten();
    lemma_only_row(a, places);
    lemma_only_row(b, 1);
    assert(row(a, places, 0) =~= a && row(b, 1, 0) =~= b);
    assert(pieces_at(w, ins, 0) =~= seq![a, b]);
    reveal_with_fuel(Seq::flatten, 3);
    assert(f(0) =~= a + b);
    reveal_with_fuel(width_upto, 3);
    lemma_one_row(places + 1, f);
}

/// What the proof speaks of throughout.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code))]
pub(super) ghost struct Search {
    pub(super) w: Seq<nat>,
    pub(super) parts: nat,
    pub(super) places: nat,
    pub(super) ins: Seq<Seq<Tensor>>,
    pub(super) lists: Seq<Seq<Tensor>>,
}

impl Search {
    pub(super) open spec fn wf(self) -> bool {
        &&& BlockChoice::wf(self.w) && self.parts >= 1 && self.places >= 1 && self.places % 32 == 0
        &&& self.lists.len() == self.parts
        &&& forall|p: int|
            0 <= p < self.parts ==> is_list(
                self.w,
                (32, self.parts, self.places),
                p as nat,
                self.ins,
                #[trigger] self.lists[p],
            )
    }

    pub(super) open spec fn words(self, p: int) -> Seq<nat> {
        score_words(self.w, 32, self.parts, p as nat, self.places)
    }

    /// The entries of the text.
    pub(super) open spec fn n(self) -> nat {
        self.ins[2].len()
    }

    pub(super) open spec fn t(self) -> Tensor {
        scores_of(self.lists, self.places)
    }

    pub(super) open spec fn has(self) -> spec_fn(int) -> bool {
        has_entry(self.lists, self.places)
    }

    pub(super) open spec fn cells(self) -> Seq<int> {
        taken_cells(self.t(), self.has(), self.w[3])
    }

    /// The entry of cell `c`.
    pub(super) open spec fn entry(self, c: int) -> int {
        entry_at(32, self.parts, c / self.places as int, c % self.places as int)
    }

    /// The cell of entry `e`.
    pub(super) open spec fn cell(self, e: int) -> int {
        cell_of(32, self.parts, self.places, e)
    }

    pub(super) open spec fn ids(self) -> Seq<int> {
        self.cells().map_values(|c: int| self.entry(c))
    }

    /// The list of part `p` is there, and no more entries are in the part than it has places.
    proof fn lemma_made(self, p: int)
        requires
            self.wf(),
            0 <= p < self.parts,
        ensures
            ({
                let n = entries_of(32, self.parts, p, self.n());
                &&& n <= self.places && BlockScores::exact(self.words(p), self.ins) is Some
                &&& self.lists[p].len() == 1 && self.lists[p][0] == BlockScores::exact(
                    self.words(p),
                    self.ins,
                )->Some_0 + seq![n as real]
            }),
    {
        reveal(is_list);
        reveal(block_scores_exact);
        reveal(entries_of_part_exact);
        reveal(block_choice_fits);
        assert(is_list(self.w, (32, self.parts, self.places), p as nat, self.ins, self.lists[p]));
        let scores = BlockScores::exact(self.words(p), self.ins)->Some_0;
        let count = seq![entries_of(32, self.parts, p, self.n()) as real];
        assert(EntriesOfPart::exact(
            seq![32, self.parts, p as nat, self.places],
            seq![self.ins[3]],
        )->Some_0 =~= count);
        lemma_one_behind(self.places, scores, count);
    }

    /// What the list of part `p` holds: its number of entries last, and the score of each.
    proof fn lemma_list(self, p: int, j: int)
        requires
            self.wf(),
            0 <= p < self.parts,
            0 <= j < self.places,
        ensures
            self.lists[p][0][self.places as int] == entries_of(32, self.parts, p, self.n()) as real,
            j < entries_of(32, self.parts, p, self.n()) ==> self.lists[p][0][j] == worth(
                self.words(0),
                self.ins,
                entry_at(32, self.parts, p, j),
            ),
    {
        self.lemma_made(p);
        reveal(block_scores_exact);
        let e = entry_at(32, self.parts, p, j);
        assert(worth(self.words(p), self.ins, e) == worth(self.words(0), self.ins, e));
    }

    /// A cell with an entry: which entry it is, and what it scores.
    proof fn lemma_cell(self, c: int)
        requires
            self.wf(),
            0 <= c < self.parts * self.places,
        ensures
            self.has()(c) <==> self.entry(c) < self.n(),
            0 <= self.entry(c),
            self.cell(self.entry(c)) == c,
            self.has()(c) ==> self.t()[c] == worth(self.words(0), self.ins, self.entry(c)),
    {
        let k = self.places as int;
        lemma_fundamental_div_mod(c, k);
        lemma_mod_bound(c, k);
        lemma_div_pos_is_pos(c, k);
        let (p, j) = (c / k, c % k);
        lemma_mul_is_commutative(k, p);
        if p >= self.parts {
            lemma_mul_inequality(self.parts as int, p, k);
        }
        self.lemma_list(p, j);
        lemma_entry_at(32, self.parts, p, j);
        lemma_entries_of(32, self.parts, p, self.n(), j);
        let count = entries_of(32, self.parts, p, self.n());
        assert((j as real) < count as real <==> j < count);
    }

    /// An entry has a cell, and the cell has the entry.
    proof fn lemma_entry(self, e: int)
        requires
            self.wf(),
            0 <= e < self.n(),
        ensures
            0 <= self.cell(e) < self.parts * self.places,
            self.has()(self.cell(e)),
            self.entry(self.cell(e)) == e,
    {
        let k = self.places as int;
        lemma_place_in_its_part(32, self.parts, e);
        let (p, j) = (e / 32 % self.parts as int, place_in_its_part(32, self.parts, e));
        self.lemma_made(p);
        lemma_entries_of(32, self.parts, p, self.n(), j);
        assert(j < k);
        lemma_fundamental_div_mod_converse(p * k + j, k, p, j);
        lemma_mul_nonnegative(p, k);
        lemma_mul_is_distributive_add_other_way(k, p, 1);
        lemma_mul_inequality(p + 1, self.parts as int, k);
        self.lemma_cell(self.cell(e));
    }

    /// The taken cells are the taken entries.
    pub(super) proof fn lemma_ids(self)
        requires
            self.wf(),
        ensures
            best_few(block_scores(self.w, self.ins), self.w[3], self.ids()),
            forall|e: int|
                0 <= e < self.parts * self.places ==> (is_taken(
                    self.t(),
                    self.has(),
                    self.w[3],
                    #[trigger] self.cell(e),
                ) <==> self.ids().contains(e)),
    {
        let (t, has, k, n) = (self.t(), self.has(), self.w[3], self.n());
        let (cells, ids) = (self.cells(), self.ids());
        lemma_taken_cells(t, has, k);
        reveal(best_among);
        assert forall|i: int| 0 <= i < ids.len() implies 0 <= #[trigger] ids[i] < n && self.cell(
            ids[i],
        ) == cells[i] by {
            assert(has(cells[i]));
            self.lemma_cell(cells[i]);
        }
        assert(ids.no_duplicates()) by {
            assert forall|i: int, j: int|
                0 <= i < ids.len() && 0 <= j < ids.len() && i != j implies ids[i] != ids[j] by {
                assert(self.cell(ids[i]) == cells[i] && self.cell(ids[j]) == cells[j]);
            }
        }
        // An entry that is left out has a cell that is left out.
        assert forall|e: int| 0 <= e < n && !#[trigger] ids.contains(e) implies !cells.contains(
            self.cell(e),
        ) by {
            self.lemma_entry(e);
            if cells.contains(self.cell(e)) {
                let i = choose|i: int| 0 <= i < cells.len() && cells[i] == self.cell(e);
                assert(ids[i] == e);
            }
        }
        self.lemma_count();
        let s = block_scores(self.w, self.ins);
        assert(best_few(s, k, ids)) by {
            reveal(best_few);
            reveal(distinct_below);
            assert forall|j: int, e: int|
                0 <= j < ids.len() && 0 <= e < s.len() && !#[trigger] ids.contains(
                    e,
                ) implies #[trigger] s[ids[j]] >= s[e] by {
                self.lemma_entry(e);
                self.lemma_cell(self.cell(e));
                self.lemma_cell(cells[j]);
                assert(t[cells[j]] >= t[self.cell(e)]);
                lemma_scores(self.w, self.words(0), self.ins, ids[j]);
                lemma_scores(self.w, self.words(0), self.ins, e);
                let r = root(2, (self.w[0] * self.w[1]) as real)->Some_0;
                let (x, y) = (t[cells[j]], t[self.cell(e)]);
                lemma_over_pos(1real, r);
                lemma_real_mul_nonneg(1real / r, x - y);
                lemma_real_distrib(1real / r, y, x - y);
            }
        }
        reveal(taken_cells);
        lemma_filtered(t.len(), |c: int| is_taken(t, has, k, c));
        assert forall|e: int| 0 <= e < self.parts * self.places implies (is_taken(
            t,
            has,
            k,
            #[trigger] self.cell(e),
        ) <==> ids.contains(e)) by {
            if ids.contains(e) {
                let i = choose|i: int| 0 <= i < ids.len() && ids[i] == e;
                assert(self.cell(e) == cells[i]);
                assert(is_taken(t, has, k, cells[i]));
            } else if e < n {
                self.lemma_entry(e);
                assert(!cells.contains(self.cell(e)));
            } else {
                self.lemma_behind(e);
            }
        }
    }

    /// A place behind the text's last entry has none.
    proof fn lemma_behind(self, e: int)
        requires
            self.wf(),
            self.n() <= e < self.parts * self.places,
        ensures
            !self.has()(self.cell(e)),
    {
        let (k, z) = (self.places as int, self.parts as int);
        lemma_place_in_its_part(32, self.parts, e);
        let (b, r) = (e / 32, e % 32);
        let (a, p, m) = (b / z, b % z, k / 32);
        let j = a * 32 + r;
        lemma_fundamental_div_mod(b, z);
        assert(k == 32 * m);
        lemma_mul_is_associative(z, m, 32);
        assert(b < z * m);
        lemma_mul_is_commutative(z, a);
        lemma_mul_is_commutative(z, m);
        lemma_mul_strict_inequality_converse(a, m, z);
        assert(j < k);
        lemma_fundamental_div_mod_converse(p * k + j, k, p, j);
        lemma_mul_nonnegative(p, k);
        lemma_mul_is_distributive_add_other_way(k, p, 1);
        lemma_mul_inequality(p + 1, z, k);
        self.lemma_cell(self.cell(e));
    }

    /// As many are taken as a choice takes.
    proof fn lemma_count(self)
        requires
            self.wf(),
            self.ids().no_duplicates(),
            forall|i: int| 0 <= i < self.ids().len() ==> 0 <= #[trigger] self.ids()[i] < self.n(),
            forall|e: int|
                0 <= e < self.n() && !#[trigger] self.ids().contains(e) ==> !self.cells().contains(
                    self.cell(e),
                ),
        ensures
            self.ids().len() == taken(self.n(), self.w[3]),
    {
        let (ids, n, k) = (self.ids(), self.n(), self.w[3]);
        lemma_taken_cells(self.t(), self.has(), k);
        reveal(best_among);
        let all = set_int_range(0, n as int);
        lemma_int_range(0, n as int);
        ids.unique_seq_to_set();
        assert(ids.to_set().subset_of(all)) by {
            assert forall|e: int| ids.to_set().contains(e) implies all.contains(e) by {
                let i = choose|i: int| 0 <= i < ids.len() && ids[i] == e;
                assert(0 <= ids[i] < n);
            }
        }
        lemma_len_subset(ids.to_set(), all);
        if ids.len() < k {
            assert forall|e: int| all.contains(e) implies ids.to_set().contains(e) by {
                if !ids.contains(e) {
                    self.lemma_entry(e);
                    assert(!self.cells().contains(self.cell(e)));
                }
            }
            assert(ids.to_set() =~= all);
        }
    }
}

} // verus!
