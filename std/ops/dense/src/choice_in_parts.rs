//! **The best few entries of a long text, found in parts**: `coral/block-choice-part` names the
//! best entries of one part of the text and returns the scores that it chose by, and
//! `coral/choice-of-parts` takes the best by those scores. `lemma_choice_of_parts`: the two
//! together give a `coral/block-choice` of the whole text, within the same slack, so a graph that
//! uses them in its place says nothing weaker. The proof needs both halves of what a part promises:
//! that each returned score lies within the slack, and that its entries are the best **by the
//! returned scores**, with no further slack.
#[cfg(verus_keep_ghost)]
use crate::choice::*;
#[cfg(verus_keep_ghost)]
use crate::copy::{is_whole, lemma_whole};
#[cfg(verus_keep_ghost)]
use crate::experts::choice::distinct_below;
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::*, mul::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{
    lemma_int_range, lemma_len_subset, lemma_map_size, lemma_subset_equality, set_int_range,
};

pub mod examples;

verus! {

/// Of the numbers that `stands` admits, `ids` are the `k` best by the scores `t`, or all where
/// there are fewer: none that is left out scores more than any of them.
#[verifier::opaque]
pub open spec fn best_among(
    t: Tensor,
    stands: spec_fn(int) -> bool,
    k: nat,
    ids: Seq<int>,
) -> bool {
    &&& ids.len() <= k && ids.no_duplicates()
    &&& forall|j: int| 0 <= j < ids.len() ==> 0 <= #[trigger] ids[j] < t.len() && stands(ids[j])
    &&& forall|e: int|
        0 <= e < t.len() && stands(e) && !#[trigger] ids.contains(e) ==> ids.len() == k
    &&& forall|j: int, e: int|
        0 <= j < ids.len() && 0 <= e < t.len() && stands(e) && !#[trigger] ids.contains(e)
            ==> #[trigger] t[ids[j]] >= t[e]
}

/// `t` are the scores `s`, where each that `stands` admits is moved by at most `slack`. Nothing is
/// said of the others.
#[verifier::opaque]
pub open spec fn moved_among(
    s: Tensor,
    t: Tensor,
    stands: spec_fn(int) -> bool,
    slack: real,
) -> bool {
    t.len() == s.len() && forall|i: int|
        0 <= i < s.len() && stands(i) ==> s[i] - slack <= #[trigger] t[i] <= s[i] + slack
}

/// The numbers `ids` in `k` places, as `names_in` holds them, followed by the score of each in `k`
/// more places: 0 where there is no number.
// verus-lint: allow(no-new-open-spec): the layout of a part's result
pub open spec fn names_and_scores(t: Tensor, ids: Seq<int>, k: nat) -> Tensor {
    names_in(ids, k) + Seq::new(
        k,
        |j: int|
            if j < ids.len() {
                t[ids[j]]
            } else {
                0real
            },
    )
}

/// `out` holds the numbers `ids`, which are the best by the scores `t`, and their scores in `t`,
/// which lie within `slack` of the exact scores `s`.
#[verifier::opaque]
pub open spec fn part_result_by(
    s: Tensor,
    stands: spec_fn(int) -> bool,
    k: nat,
    slack: real,
    out: Tensor,
    t: Tensor,
    ids: Seq<int>,
) -> bool {
    best_among(t, stands, k, ids) && moved_among(s, t, stands, slack) && out == names_and_scores(
        t,
        ids,
        k,
    )
}

/// **What the result of a part may be**: the best by some scores within the slack, with those very
/// scores.
#[verifier::opaque]
pub open spec fn chooses_among(
    s: Tensor,
    stands: spec_fn(int) -> bool,
    k: nat,
    slack: real,
    out: Tensor,
) -> bool {
    exists|t: Tensor, ids: Seq<int>| #[trigger] part_result_by(s, stands, k, slack, out, t, ids)
}

/// Which entries belong to part `part`: the entries are cut into runs of `each`, and the runs are
/// dealt to the `parts` parts in turn.
// verus-lint: allow(no-new-open-spec): how a text is cut
pub open spec fn in_part(each: nat, parts: nat, part: nat) -> spec_fn(int) -> bool {
    |j: int| (j / each as int) % parts as int == part
}

/// The elements of `z` that `stands` admits, and 0 in the place of the others.
// verus-lint: allow(no-new-open-spec): the sizes of a part
pub open spec fn only(z: Tensor, stands: spec_fn(int) -> bool) -> Tensor {
    Seq::new(
        z.len(),
        |j: int|
            if stands(j) {
                z[j]
            } else {
                0real
            },
    )
}

/// The entry number in cell `c` of the parts' results. Each part has `k` cells, and the cells are
/// counted through one part after another.
// verus-lint: allow(no-new-open-spec): the layout of the parts' results
pub open spec fn part_entry(part_results: Seq<Seq<Tensor>>, k: nat, c: int) -> real {
    part_results[c / k as int][0][c % k as int]
}

/// The scores of all cells.
// verus-lint: allow(no-new-open-spec): the layout of the parts' results
pub open spec fn part_scores(part_results: Seq<Seq<Tensor>>, k: nat) -> Tensor {
    Seq::new(part_results.len() * k, |c: int| part_results[c / k as int][0][k + c % k as int])
}

/// Which cells hold an entry: a number below 0 marks an empty cell.
// verus-lint: allow(no-new-open-spec): the layout of the parts' results
pub open spec fn part_has_entry(part_results: Seq<Seq<Tensor>>, k: nat) -> spec_fn(int) -> bool {
    |c: int| part_entry(part_results, k, c) >= 0real
}

/// The whole part of `x`, and `top` where that is larger.
#[verifier::opaque]
pub open spec fn whole_up_to(x: real, top: int) -> real {
    if x.floor() <= top {
        x.floor() as real
    } else {
        top as real
    }
}

/// The number of an entry as a choice tells it: its whole part, and 2^31 - 1 for a larger one. A
/// part tells whole numbers far below that (`most_entries`), which stay as they are. Said for
/// every other number too, so that each choice is one of whole numbers that 32 bits hold.
#[verifier::opaque]
pub open spec fn told_entry(x: real) -> real {
    whole_up_to(x, 0x7fff_ffff)
}

/// The entry numbers in the cells `cells` as a tensor of `k` elements (`told_entry`), with -1 in
/// each place that is left over.
// verus-lint: allow(no-new-open-spec): the layout of a choice's result
pub open spec fn names_of(part_results: Seq<Seq<Tensor>>, k: nat, cells: Seq<int>) -> Tensor {
    Seq::new(
        k,
        |j: int|
            if j < cells.len() {
                told_entry(part_entry(part_results, k, cells[j]))
            } else {
                -1real
            },
    )
}

/// **What a best choice among the parts may be**: the entries of the parts' results with the best
/// scores. The scores are compared as the parts returned them, with no slack.
#[verifier::opaque]
pub open spec fn best_of_parts(part_results: Seq<Seq<Tensor>>, k: nat, out: Tensor) -> bool {
    exists|cells: Seq<int>| #[trigger]
        best_among(part_scores(part_results, k), part_has_entry(part_results, k), k, cells) && out
            == names_of(part_results, k, cells)
}

/// Cell `d` goes before cell `c`: `stands` admits it, and it has a higher score, or the same score
/// and a lower cell number.
// verus-lint: allow(no-new-open-spec): the order of the cells, two comparisons
pub open spec fn goes_before(t: Tensor, stands: spec_fn(int) -> bool, d: int, c: int) -> bool {
    stands(d) && (t[d] > t[c] || t[d] == t[c] && d < c)
}

/// The cells that go before `c`.
// verus-lint: allow(no-new-open-spec): a set by its condition
pub open spec fn all_before(t: Tensor, stands: spec_fn(int) -> bool, c: int) -> Set<int> {
    set_int_range(0, t.len() as int).filter(|d: int| goes_before(t, stands, d, c))
}

/// Cell `c` is taken: `stands` admits it, and fewer than `k` cells go before it.
// verus-lint: allow(no-new-open-spec): one count
pub open spec fn is_taken(t: Tensor, stands: spec_fn(int) -> bool, k: nat, c: int) -> bool {
    stands(c) && all_before(t, stands, c).len() < k
}

/// The taken cells, by rising cell number, whatever their scores.
#[verifier::opaque]
pub open spec fn taken_cells(t: Tensor, stands: spec_fn(int) -> bool, k: nat) -> Seq<int> {
    Seq::new(t.len(), |c: int| c).filter(|c: int| is_taken(t, stands, k, c))
}

/// **The one choice among the parts**: the entry numbers in the cells with the best scores, in the
/// order of the cells; of equal scores the lower cells win. A cell is a place in the parts'
/// results, one part after another, and not the entry that its number names: an entry of an earlier
/// part wins over one of a later part with the same score, whatever their entry numbers.
// verus-lint: allow(no-new-open-spec): the operator's own value
pub open spec fn choice_among_parts(part_results: Seq<Seq<Tensor>>, k: nat) -> Tensor {
    names_of(
        part_results,
        k,
        taken_cells(part_scores(part_results, k), part_has_entry(part_results, k), k),
    )
}

/// A filter of the numbers below `n` keeps exactly those that it admits, in rising order.
proof fn lemma_filtered(n: nat, admits: spec_fn(int) -> bool)
    ensures
        ({
            let left = Seq::new(n, |c: int| c).filter(admits);
            &&& forall|i: int, j: int|
                0 <= i < j < left.len() ==> #[trigger] left[i] < #[trigger] left[j]
            &&& forall|i: int|
                0 <= i < left.len() ==> 0 <= #[trigger] left[i] < n && admits(left[i])
            &&& forall|c: int| 0 <= c < n && admits(c) ==> #[trigger] left.contains(c)
        }),
    decreases n,
{
    reveal(Seq::filter);
    let all = Seq::new(n, |c: int| c);
    if n > 0 {
        let fewer = Seq::new((n - 1) as nat, |c: int| c);
        assert(all.drop_last() =~= fewer);
        assert(all.last() == n - 1);
        lemma_filtered((n - 1) as nat, admits);
        let (left, was) = (all.filter(admits), fewer.filter(admits));
        assert(left == if admits(n - 1) {
            was.push(n - 1)
        } else {
            was
        });
        assert forall|c: int| 0 <= c < n && admits(c) implies #[trigger] left.contains(c) by {
            if c < n - 1 {
                assert(was.contains(c));
                let i = choose|i: int| 0 <= i < was.len() && was[i] == c;
                assert(left[i] == c);
            } else {
                assert(left[was.len() as int] == c);
            }
        }
    }
}

/// If `d` goes before `c`, fewer cells go before `d` than before `c`.
proof fn lemma_more_before(t: Tensor, stands: spec_fn(int) -> bool, d: int, c: int)
    requires
        0 <= d < t.len(),
        goes_before(t, stands, d, c),
    ensures
        all_before(t, stands, d).len() < all_before(t, stands, c).len(),
{
    let (a, b) = (all_before(t, stands, d), all_before(t, stands, c));
    lemma_int_range(0, t.len() as int);
    assert(!a.contains(d));
    assert(a.insert(d).subset_of(b));
    lemma_len_subset(a.insert(d), b);
}

/// The cells that `stands` admits, as a set.
spec fn admitted(t: Tensor, stands: spec_fn(int) -> bool) -> Set<int> {
    set_int_range(0, t.len() as int).filter(stands)
}

/// The rank of a cell: how many cells go before it.
spec fn rank_by(t: Tensor, stands: spec_fn(int) -> bool) -> spec_fn(int) -> int {
    |c: int| all_before(t, stands, c).len() as int
}

/// The ranks of the admitted cells are the numbers below their count, each once.
proof fn lemma_ranks(t: Tensor, stands: spec_fn(int) -> bool)
    ensures
        admitted(t, stands).finite(),
        admitted(t, stands).injective_on(rank_by(t, stands)),
        admitted(t, stands).map(rank_by(t, stands)) == set_int_range(
            0,
            admitted(t, stands).len() as int,
        ),
        forall|c: int| #[trigger]
            admitted(t, stands).contains(c) ==> 0 <= all_before(t, stands, c).len() < admitted(
                t,
                stands,
            ).len(),
{
    broadcast use Set::lemma_map_contains;

    let (all, rank) = (admitted(t, stands), rank_by(t, stands));
    let m = all.len() as int;
    lemma_int_range(0, t.len() as int);
    assert forall|c: int| #[trigger] all.contains(c) implies 0 <= all_before(t, stands, c).len()
        < m by {
        let before = all_before(t, stands, c);
        assert(!before.contains(c));
        assert(before.insert(c).subset_of(all));
        lemma_len_subset(before.insert(c), all);
    }
    assert(all.injective_on(rank)) by {
        assert forall|c: int, d: int|
            all.contains(c) && all.contains(d) && #[trigger] rank(c) == #[trigger] rank(d) implies c
            == d by {
            if c != d {
                if goes_before(t, stands, c, d) {
                    lemma_more_before(t, stands, c, d);
                } else {
                    lemma_more_before(t, stands, d, c);
                }
            }
        }
    }
    let ranks = all.map(rank);
    lemma_map_size(all, ranks, rank);
    lemma_int_range(0, m);
    assert(ranks.subset_of(set_int_range(0, m)));
    lemma_subset_equality(ranks, set_int_range(0, m));
}

/// The taken cells are the admitted ones with a rank below `k`, each once.
proof fn lemma_taken_ids(t: Tensor, stands: spec_fn(int) -> bool, k: nat)
    ensures
        taken_cells(t, stands, k).no_duplicates(),
        forall|c: int| #[trigger]
            taken_cells(t, stands, k).contains(c) <==> admitted(t, stands).contains(c)
                && all_before(t, stands, c).len() < k,
{
    reveal(taken_cells);
    lemma_filtered(t.len(), |c: int| is_taken(t, stands, k, c));
    lemma_int_range(0, t.len() as int);
}

/// Each number below both `k` and the count of the admitted cells is the rank of a taken cell.
proof fn lemma_rank_is_taken(t: Tensor, stands: spec_fn(int) -> bool, k: nat, r: int)
    requires
        0 <= r < k,
        r < admitted(t, stands).len(),
    ensures
        taken_cells(t, stands, k).to_set().map(rank_by(t, stands)).contains(r),
{
    let (all, rank, taken) = (
        admitted(t, stands),
        rank_by(t, stands),
        taken_cells(t, stands, k).to_set(),
    );
    lemma_ranks(t, stands);
    lemma_int_range(0, all.len() as int);
    assert(all.map(rank).contains(r));
    all.lemma_map_contains(rank, r);
    let c = choose|c: int| all.contains(c) && r == rank(c);
    lemma_taken_ids(t, stands, k);
    assert(taken_cells(t, stands, k).contains(c));
    assert(taken.contains(c));
    taken.lemma_map_contains(rank, r);
}

/// The ranks of the taken cells are the numbers below `few`, the lesser of `k` and the count of the
/// admitted cells.
proof fn lemma_taken_ranks(t: Tensor, stands: spec_fn(int) -> bool, k: nat, few: int)
    requires
        few == if admitted(t, stands).len() < k {
            admitted(t, stands).len() as int
        } else {
            k as int
        },
    ensures
        taken_cells(t, stands, k).to_set().map(rank_by(t, stands)) == set_int_range(0, few),
{
    let (rank, ids) = (rank_by(t, stands), taken_cells(t, stands, k));
    let ranks = ids.to_set().map(rank);
    lemma_int_range(0, few);
    assert forall|r: int| 0 <= r < few implies ranks.contains(r) by {
        lemma_rank_is_taken(t, stands, k, r);
    }
    assert forall|r: int| ranks.contains(r) implies 0 <= r < few by {
        ids.to_set().lemma_map_contains(rank, r);
        let c = choose|c: int| ids.to_set().contains(c) && r == rank(c);
        lemma_taken_ids(t, stands, k);
        assert(ids.contains(c));
        lemma_ranks(t, stands);
    }
    assert(ranks =~= set_int_range(0, few));
}

/// `k` cells are taken, or all admitted ones where they are fewer: those with a rank below `k`.
proof fn lemma_how_many_taken(t: Tensor, stands: spec_fn(int) -> bool, k: nat)
    ensures
        taken_cells(t, stands, k).len() == if admitted(t, stands).len() < k {
            admitted(t, stands).len()
        } else {
            k
        },
{
    let (all, rank, ids) = (admitted(t, stands), rank_by(t, stands), taken_cells(t, stands, k));
    let few = if all.len() < k {
        all.len() as int
    } else {
        k as int
    };
    lemma_taken_ids(t, stands, k);
    lemma_ranks(t, stands);
    lemma_taken_ranks(t, stands, k, few);
    ids.unique_seq_to_set();
    lemma_int_range(0, few);
    assert(ids.to_set().subset_of(all)) by {
        assert forall|c: int| ids.to_set().contains(c) implies all.contains(c) by {
            assert(ids.contains(c));
        }
    }
    lemma_map_size(ids.to_set(), set_int_range(0, few), rank);
}

/// **The taken cells are a best choice.** No two admitted cells have the same rank, so the ranks
/// are the numbers below the count of the admitted cells, and the cells with a rank below `k` are
/// taken. A cell with a higher score has a lower rank.
proof fn lemma_taken_cells(t: Tensor, stands: spec_fn(int) -> bool, k: nat)
    ensures
        best_among(t, stands, k, taken_cells(t, stands, k)),
{
    reveal(taken_cells);
    reveal(best_among);
    let (n, ids) = (t.len(), taken_cells(t, stands, k));
    lemma_filtered(n, |c: int| is_taken(t, stands, k, c));
    lemma_ranks(t, stands);
    lemma_how_many_taken(t, stands, k);
    assert forall|e: int| 0 <= e < n && stands(e) && !#[trigger] ids.contains(e) implies ids.len()
        == k by {
        assert(admitted(t, stands).contains(e));
        assert(!is_taken(t, stands, k, e));
    }
    assert forall|j: int, e: int|
        0 <= j < ids.len() && 0 <= e < n && stands(e) && !#[trigger] ids.contains(
            e,
        ) implies #[trigger] t[ids[j]] >= t[e] by {
        assert(is_taken(t, stands, k, ids[j]));
        assert(!is_taken(t, stands, k, e));
        if t[ids[j]] < t[e] {
            lemma_more_before(t, stands, e, ids[j]);
        }
    }
}

/// `choice_among_parts` is a choice that `best_of_parts` allows.
pub proof fn lemma_choice_among_parts(part_results: Seq<Seq<Tensor>>, k: nat)
    ensures
        best_of_parts(part_results, k, choice_among_parts(part_results, k)),
{
    reveal(best_of_parts);
    lemma_taken_cells(part_scores(part_results, k), part_has_entry(part_results, k), k);
}

/// A whole number from -1 to 2^31 - 1: one that a signed word of 32 bits holds.
#[verifier::opaque]
pub open spec fn fits_a_word(x: real) -> bool {
    is_whole(x, x.floor()) && -1 <= x.floor() <= 0x7fff_ffff
}

/// The whole number that `whole_up_to` gives for a number of 0 or more.
proof fn lemma_whole_up_to(x: real, top: int) -> (n: int)
    requires
        x >= 0real && top >= 0,
    ensures
        is_whole(whole_up_to(x, top), n) && 0 <= n <= top,
{
    reveal(whole_up_to);
    if x.floor() <= top {
        x.floor()
    } else {
        top
    }
}

/// A whole number up to `top` stays as it is.
proof fn lemma_whole_stays(n: int, top: int)
    requires
        n <= top,
    ensures
        whole_up_to(n as real, top) == n as real,
{
    reveal(whole_up_to);
    lemma_whole(n as real, n);
}

/// A whole number up to 2^31 - 1 is told as it is.
pub proof fn lemma_told_as_it_is(n: int)
    requires
        n <= 0x7fff_ffff,
    ensures
        told_entry(n as real) == n as real,
{
    reveal(told_entry);
    lemma_whole_stays(n, 0x7fff_ffff);
}

/// **Every number of a choice is whole and from -1 to 2^31 - 1**, whatever numbers and scores the
/// parts told: a word of 32 bits holds it.
pub proof fn lemma_choice_fits_a_word(part_results: Seq<Seq<Tensor>>, k: nat)
    ensures
        choice_among_parts(part_results, k).len() == k,
        forall|j: int|
            0 <= j < k ==> fits_a_word(#[trigger] choice_among_parts(part_results, k)[j]),
{
    let (t, there) = (part_scores(part_results, k), part_has_entry(part_results, k));
    let (cells, out) = (taken_cells(t, there, k), choice_among_parts(part_results, k));
    reveal(told_entry);
    reveal(fits_a_word);
    assert forall|j: int| 0 <= j < k implies fits_a_word(#[trigger] out[j]) by {
        if j < cells.len() {
            lemma_taken_ids(t, there, k);
            assert(cells.contains(cells[j]));
            assert(there(cells[j]));
            let n = lemma_whole_up_to(part_entry(part_results, k, cells[j]), 0x7fff_ffff);
            lemma_whole(out[j], n);
        } else {
            lemma_whole(out[j], -1);
        }
    }
}

/// What a slack allows, a larger one allows too.
proof fn lemma_wider_slack(
    s: Tensor,
    stands: spec_fn(int) -> bool,
    k: nat,
    slack: real,
    wider: real,
    out: Tensor,
)
    requires
        slack <= wider,
        chooses_among(s, stands, k, slack, out),
    ensures
        chooses_among(s, stands, k, wider, out),
{
    reveal(chooses_among);
    reveal(part_result_by);
    reveal(moved_among);
    let (t, ids) = choose|t: Tensor, ids: Seq<int>| #[trigger]
        part_result_by(s, stands, k, slack, out, t, ids);
    assert(part_result_by(s, stands, k, wider, out, t, ids));
}

/// If all of the different numbers `a` are in `b`, `a` is no longer than `b`.
proof fn lemma_no_more(a: Seq<int>, b: Seq<int>)
    requires
        a.no_duplicates(),
        forall|j: int| 0 <= j < a.len() ==> b.contains(#[trigger] a[j]),
    ensures
        a.len() <= b.len(),
{
    a.unique_seq_to_set();
    b.lemma_cardinality_of_set();
    assert(a.to_set().subset_of(b.to_set())) by {
        assert forall|x: int| a.to_set().contains(x) implies b.to_set().contains(x) by {
            let j = choose|j: int| 0 <= j < a.len() && a[j] == x;
            assert(b.contains(a[j]));
        }
    }
    lemma_len_subset(a.to_set(), b.to_set());
}

/// If all of the different numbers `a` are in `b`, and `b` is no longer than `a`, then `b` holds no
/// others.
proof fn lemma_no_others(a: Seq<int>, b: Seq<int>)
    requires
        a.no_duplicates(),
        b.len() <= a.len(),
        forall|j: int| 0 <= j < a.len() ==> b.contains(#[trigger] a[j]),
    ensures
        a.len() == b.len(),
        forall|j: int| 0 <= j < b.len() ==> a.contains(#[trigger] b[j]),
{
    lemma_no_more(a, b);
    a.unique_seq_to_set();
    b.lemma_cardinality_of_set();
    assert(a.to_set().subset_of(b.to_set())) by {
        assert forall|x: int| a.to_set().contains(x) implies b.to_set().contains(x) by {
            let j = choose|j: int| 0 <= j < a.len() && a[j] == x;
            assert(b.contains(a[j]));
        }
    }
    lemma_len_subset(a.to_set(), b.to_set());
    lemma_subset_equality(a.to_set(), b.to_set());
    assert forall|j: int| 0 <= j < b.len() implies a.contains(#[trigger] b[j]) by {
        assert(b.to_set().contains(b[j]));
        assert(a.to_set().contains(b[j]));
    }
}

/// The number of the cell at place `p` of part `q`.
// verus-lint: allow(no-new-open-spec): the layout of the parts' results
spec fn cell(q: int, k: nat, p: int) -> int {
    q * k + p
}

/// `cell(q, k, p)` is the number of a cell, and its part and its place are `q` and `p`.
proof fn lemma_cell(q: int, k: nat, p: int, parts: nat)
    requires
        0 <= q < parts,
        0 <= p < k,
    ensures
        0 <= cell(q, k, p) < parts * k,
        cell(q, k, p) / k as int == q,
        cell(q, k, p) % k as int == p,
{
    lemma_fundamental_div_mod_converse(cell(q, k, p), k as int, q, p);
    lemma_mul_nonnegative(q, k as int);
    lemma_mul_is_distributive_add_other_way(k as int, q, 1);
    lemma_mul_inequality(q + 1, parts as int, k as int);
}

/// Every cell belongs to a part.
proof fn lemma_cell_of(c: int, k: nat, parts: nat)
    requires
        0 <= c < parts * k,
        k >= 1,
    ensures
        0 <= c / k as int,
        c / (k as int) < parts,
        0 <= c % (k as int),
        c % (k as int) < k,
        c == cell(c / k as int, k, c % k as int),
{
    lemma_fundamental_div_mod(c, k as int);
    lemma_mod_bound(c, k as int);
    lemma_div_pos_is_pos(c, k as int);
    let q = c / k as int;
    lemma_mul_is_commutative(k as int, q);
    if q >= parts {
        lemma_mul_inequality(parts as int, q, k as int);
    }
}

/// Every entry belongs to one of the parts.
proof fn lemma_part_of(each: nat, parts: nat, j: int)
    requires
        each >= 1,
        parts >= 1,
        0 <= j,
    ensures
        0 <= (j / each as int) % parts as int,
        (j / each as int) % (parts as int) < parts,
{
    lemma_mod_bound(j / each as int, parts as int);
}

/// What the proof below speaks of throughout: the exact scores `s`, how they are cut into parts,
/// the parts' results, the moved scores and the entries `by` which each part's result was made, and
/// the `cells` that the choice among the parts takes.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code))]
ghost struct PartResults {
    s: Tensor,
    each: nat,
    parts: nat,
    k: nat,
    slack: real,
    part_results: Seq<Seq<Tensor>>,
    by: Seq<(Tensor, Seq<int>)>,
    cells: Seq<int>,
}

impl PartResults {
    spec fn wf(self) -> bool {
        &&& self.each >= 1 && self.parts >= 1 && self.k >= 1 && self.part_results.len()
            == self.parts
        &&& forall|q: int|
            0 <= q < self.parts ==> part_result_by(
                self.s,
                in_part(self.each, self.parts, q as nat),
                self.k,
                self.slack,
                (#[trigger] self.part_results[q])[0],
                self.t(q),
                self.ids(q),
            )
        &&& best_among(
            part_scores(self.part_results, self.k),
            part_has_entry(self.part_results, self.k),
            self.k,
            self.cells,
        )
    }

    /// The part that entry `j` belongs to.
    spec fn part(self, j: int) -> int {
        (j / self.each as int) % self.parts as int
    }

    /// The scores that part `q` chose by.
    spec fn t(self, q: int) -> Tensor {
        self.by[q].0
    }

    /// The entries that part `q` took.
    spec fn ids(self, q: int) -> Seq<int> {
        self.by[q].1
    }

    /// Each entry's score, as its own part moved it.
    spec fn all(self) -> Tensor {
        Seq::new(self.s.len(), |j: int| self.t(self.part(j))[j])
    }

    /// The entry that cell `c` names.
    spec fn entry(self, c: int) -> int {
        self.ids(c / self.k as int)[c % self.k as int]
    }

    /// The entries that the choice among the parts takes.
    spec fn taken(self) -> Seq<int> {
        Seq::new(self.cells.len(), |i: int| self.entry(self.cells[i]))
    }

    /// What `wf` says of part `q`, unfolded.
    proof fn lemma_part(self, q: int)
        requires
            self.wf(),
            0 <= q < self.parts,
        ensures
            self.ids(q).len() <= self.k,
            self.ids(q).no_duplicates(),
            self.t(q).len() == self.s.len(),
            forall|p: int|
                0 <= p < self.ids(q).len() ==> 0 <= #[trigger] self.ids(q)[p] < self.s.len()
                    && self.part(self.ids(q)[p]) == q,
            forall|e: int|
                0 <= e < self.s.len() && self.part(e) == q && !#[trigger] self.ids(q).contains(e)
                    ==> self.ids(q).len() == self.k,
            forall|p: int, e: int|
                0 <= p < self.ids(q).len() && 0 <= e < self.s.len() && self.part(e) == q
                    && !#[trigger] self.ids(q).contains(e) ==> #[trigger] self.t(q)[self.ids(q)[p]]
                    >= self.t(q)[e],
            forall|i: int|
                0 <= i < self.s.len() && self.part(i) == q ==> self.s[i] - self.slack
                    <= #[trigger] self.t(q)[i] <= self.s[i] + self.slack,
            self.part_results[q][0] == names_and_scores(self.t(q), self.ids(q), self.k),
    {
        let out = self.part_results[q];
        reveal(part_result_by);
        reveal(best_among);
        reveal(moved_among);
    }

    /// What the cell at place `p` of part `q` holds: the part's `p`-th entry and its score, or
    /// nothing.
    proof fn lemma_holds(self, q: int, p: int)
        requires
            self.wf(),
            0 <= q < self.parts,
            0 <= p < self.k,
        ensures
            0 <= cell(q, self.k, p) < part_scores(self.part_results, self.k).len(),
            part_has_entry(self.part_results, self.k)(cell(q, self.k, p)) <==> p < self.ids(
                q,
            ).len(),
            p < self.ids(q).len() ==> {
                &&& self.entry(cell(q, self.k, p)) == self.ids(q)[p]
                &&& part_entry(self.part_results, self.k, cell(q, self.k, p)) == self.ids(
                    q,
                )[p] as real
                &&& part_scores(self.part_results, self.k)[cell(q, self.k, p)] == self.t(
                    q,
                )[self.ids(q)[p]]
            },
    {
        lemma_cell(q, self.k, p, self.parts);
        self.lemma_part(q);
        let out = self.part_results[q][0];
        assert(out[p] == names_in(self.ids(q), self.k)[p]);
        assert(out[self.k + p] == if p < self.ids(q).len() {
            self.t(q)[self.ids(q)[p]]
        } else {
            0real
        });
    }

    /// The `i`-th taken cell holds the `i`-th taken entry and that entry's score.
    proof fn lemma_cell_taken(self, i: int)
        requires
            self.wf(),
            0 <= i < self.cells.len(),
        ensures
            ({
                let (c, q, p) = (
                    self.cells[i],
                    self.cells[i] / self.k as int,
                    self.cells[i] % self.k as int,
                );
                &&& 0 <= q < self.parts && 0 <= p < self.ids(q).len() && self.ids(q).len() <= self.k
                    && c == cell(q, self.k, p)
                &&& self.taken()[i] == self.ids(q)[p] && 0 <= self.ids(q)[p] < self.s.len()
                    && self.part(self.ids(q)[p]) == q
                &&& part_entry(self.part_results, self.k, c) == self.taken()[i] as real
                &&& part_scores(self.part_results, self.k)[c] == self.all()[self.taken()[i]]
            }),
    {
        let c = self.cells[i];
        assert(0 <= c < part_scores(self.part_results, self.k).len() && part_has_entry(
            self.part_results,
            self.k,
        )(c)) by {
            reveal(best_among);
        }
        lemma_cell_of(c, self.k, self.parts);
        let (q, p) = (c / self.k as int, c % self.k as int);
        self.lemma_holds(q, p);
        self.lemma_part(q);
    }

    /// Different cells name different entries.
    proof fn lemma_taken_differ(self)
        requires
            self.wf(),
        ensures
            self.taken().no_duplicates(),
    {
        assert forall|i: int, j: int|
            0 <= i < self.taken().len() && 0 <= j < self.taken().len() && i
                != j implies self.taken()[i] != self.taken()[j] by {
            self.lemma_cell_taken(i);
            self.lemma_cell_taken(j);
            let (a, b) = (self.cells[i], self.cells[j]);
            assert(a != b) by {
                reveal(best_among);
            }
            let q = a / self.k as int;
            if q == b / self.k as int {
                self.lemma_part(q);
                assert(a % self.k as int != b % self.k as int);
            }
        }
    }

    /// If a cell with an entry is not taken, `k` others are, and it scores no more than any of
    /// them.
    proof fn lemma_cell_left(self, q: int, p: int)
        requires
            self.wf(),
            0 <= q < self.parts,
            0 <= p < self.ids(q).len(),
            !self.cells.contains(cell(q, self.k, p)),
        ensures
            self.cells.len() == self.k,
            forall|i: int|
                0 <= i < self.cells.len() ==> self.all()[#[trigger] self.taken()[i]] >= self.t(
                    q,
                )[self.ids(q)[p]],
    {
        self.lemma_part(q);
        self.lemma_holds(q, p);
        reveal(best_among);
        let c = cell(q, self.k, p);
        assert(!self.cells.contains(c));
        assert forall|i: int|
            0 <= i < self.cells.len() implies self.all()[#[trigger] self.taken()[i]] >= self.t(
            q,
        )[self.ids(q)[p]] by {
            self.lemma_cell_taken(i);
            assert(part_scores(self.part_results, self.k)[self.cells[i]] >= part_scores(
                self.part_results,
                self.k,
            )[c]);
        }
    }

    /// **If an entry is left out**, `k` others are taken, and it scores no more than any of them.
    proof fn lemma_left(self, e: int)
        requires
            self.wf(),
            0 <= e < self.s.len(),
            !self.taken().contains(e),
        ensures
            self.taken().len() == self.k,
            forall|i: int|
                0 <= i < self.taken().len() ==> self.all()[#[trigger] self.taken()[i]]
                    >= self.all()[e],
    {
        let q = self.part(e);
        lemma_part_of(self.each, self.parts, e);
        self.lemma_part(q);
        let ids = self.ids(q);
        if ids.contains(e) {
            // Its part took it, so the choice among the parts saw it and left it out.
            let p = choose|p: int| 0 <= p < ids.len() && ids[p] == e;
            let c = cell(q, self.k, p);
            if self.cells.contains(c) {
                let i = choose|i: int| 0 <= i < self.cells.len() && self.cells[i] == c;
                self.lemma_holds(q, p);
                assert(self.taken()[i] == e);
            }
            self.lemma_cell_left(q, p);
        } else {
            // Its part took `k` others, and each of them scores no less.
            assert(ids.len() == self.k);
            let own = Seq::new(self.k, |p: int| cell(q, self.k, p));
            if forall|p: int| 0 <= p < self.k ==> self.cells.contains(#[trigger] own[p]) {
                // All of those are taken in the end, so nothing else is.
                assert(own.no_duplicates());
                assert(self.cells.len() <= self.k) by {
                    reveal(best_among);
                }
                lemma_no_others(own, self.cells);
                assert forall|i: int|
                    0 <= i < self.taken().len() implies self.all()[#[trigger] self.taken()[i]]
                    >= self.all()[e] by {
                    self.lemma_cell_taken(i);
                    assert(own.contains(self.cells[i]));
                    let p = choose|p: int| 0 <= p < own.len() && own[p] == self.cells[i];
                    lemma_cell(q, self.k, p, self.parts);
                    assert(self.t(q)[ids[p]] >= self.t(q)[e]);
                }
            } else {
                let p = choose|p: int| 0 <= p < self.k && !self.cells.contains(#[trigger] own[p]);
                self.lemma_cell_left(q, p);
                assert(self.t(q)[ids[p]] >= self.t(q)[e]);
            }
        }
    }

    /// **The entries in the taken cells are a choice from the whole text.**
    proof fn lemma_whole(self)
        requires
            self.wf() && self.s.len() <= 0x8000_0000,
        ensures
            chooses(self.s, self.k, self.slack, names_of(self.part_results, self.k, self.cells)),
    {
        let (t, ids, n) = (self.all(), self.taken(), self.s.len());
        assert(moved_scores(self.s, t, self.slack)) by {
            reveal(moved_scores);
            assert forall|i: int| 0 <= i < n implies self.s[i] - self.slack <= #[trigger] t[i]
                <= self.s[i] + self.slack by {
                lemma_part_of(self.each, self.parts, i);
                self.lemma_part(self.part(i));
            }
        }
        self.lemma_taken_differ();
        assert(ids.len() <= self.k) by {
            reveal(best_among);
        }
        assert forall|i: int| 0 <= i < ids.len() implies 0 <= #[trigger] ids[i] < n by {
            self.lemma_cell_taken(i);
        }
        let every = counted(n);
        lemma_counted(n, n);
        assert forall|j: int| 0 <= j < ids.len() implies every.contains(#[trigger] ids[j]) by {}
        lemma_no_more(ids, every);
        if forall|e: int| 0 <= e < n ==> #[trigger] ids.contains(e) {
            reveal(distinct_below);
            assert forall|j: int| 0 <= j < every.len() implies ids.contains(
                #[trigger] every[j],
            ) by {}
            lemma_no_more(every, ids);
        } else {
            let e = choose|e: int| 0 <= e < n && !#[trigger] ids.contains(e);
            self.lemma_left(e);
        }
        assert(best_few(t, self.k, ids)) by {
            reveal(best_few);
            reveal(distinct_below);
            assert forall|j: int, e: int|
                0 <= j < ids.len() && 0 <= e < t.len() && !#[trigger] ids.contains(
                    e,
                ) implies #[trigger] t[ids[j]] >= t[e] by {
                self.lemma_left(e);
            }
        }
        assert(names_of(self.part_results, self.k, self.cells) =~= names_in(ids, self.k)) by {
            assert forall|j: int| 0 <= j < ids.len() implies told_entry(
                part_entry(self.part_results, self.k, self.cells[j]),
            ) == #[trigger] ids[j] as real by {
                self.lemma_cell_taken(j);
                lemma_told_as_it_is(ids[j]);
            }
        }
        reveal(chooses);
    }
}

/// **The best of the parts' best is the best of all**, for any scores: the slack of the whole is
/// that of each part, and is not added up. The text has at most 2^31 entries, so that a choice
/// tells the number of each as it is.
pub proof fn lemma_best_of_parts(
    s: Tensor,
    each: nat,
    parts: nat,
    k: nat,
    slack: real,
    part_results: Seq<Seq<Tensor>>,
    out: Tensor,
)
    requires
        each >= 1,
        parts >= 1,
        k >= 1,
        s.len() <= 0x8000_0000,
        part_results.len() == parts,
        forall|q: int|
            0 <= q < parts ==> chooses_among(
                s,
                in_part(each, parts, q as nat),
                k,
                slack,
                (#[trigger] part_results[q])[0],
            ),
        best_of_parts(part_results, k, out),
    ensures
        chooses(s, k, slack, out),
{
    reveal(best_of_parts);
    let cells = choose|cells: Seq<int>| #[trigger]
        best_among(part_scores(part_results, k), part_has_entry(part_results, k), k, cells) && out
            == names_of(part_results, k, cells);
    let by = Seq::new(
        parts,
        |q: int|
            choose|x: (Tensor, Seq<int>)| #[trigger]
                part_result_by(
                    s,
                    in_part(each, parts, q as nat),
                    k,
                    slack,
                    part_results[q][0],
                    x.0,
                    x.1,
                ),
    );
    assert forall|q: int| 0 <= q < parts implies part_result_by(
        s,
        in_part(each, parts, q as nat),
        k,
        slack,
        (#[trigger] part_results[q])[0],
        by[q].0,
        by[q].1,
    ) by {
        reveal(chooses_among);
        let (t, ids) = choose|t: Tensor, ids: Seq<int>| #[trigger]
            part_result_by(s, in_part(each, parts, q as nat), k, slack, part_results[q][0], t, ids);
        let x = (t, ids);
        assert(part_result_by(
            s,
            in_part(each, parts, q as nat),
            k,
            slack,
            part_results[q][0],
            x.0,
            x.1,
        ));
    }
    PartResults { s, each, parts, k, slack, part_results, by, cells }.lemma_whole();
}

/// `coral/block-choice-part`. Words: those of `coral/block-choice` (`BlockChoice`), then each,
/// parts, part. Inputs: those of `coral/block-choice`, with **all entries** of the text, of which
/// it chooses among those of its own part (`in_part`). The result has twice `chosen` numbers: first
/// the numbers of the entries, counted among all entries and best by `chooses_among`, -1 in the
/// places left over; then the score that each was chosen by, 0 in the places left over. The slack
/// is relative to the sizes of the part's own scores (`part_slack`).
pub struct BlockChoicePart;

/// The most entries that a text may have, `2^24`: a 32-bit float holds every whole number up to
/// there exactly.
// verus-lint: allow(no-new-open-spec): one number, a premise of the operator
pub open spec fn most_entries() -> nat {
    16777216
}

/// The words of `coral/block-choice` among those of a part.
// verus-lint: allow(no-new-open-spec): the first five words
pub open spec fn whole_words(w: Seq<nat>) -> Seq<nat> {
    w.take(5)
}

/// The slack of a part: `2^-10` of the largest size of a score in the part.
// verus-lint: allow(no-new-open-spec): part of the rule of a choice
pub open spec fn part_slack(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> real {
    most_of(only(score_sizes(whole_words(w), ins), in_part(w[5], w[6], w[7]))) / 1024real
}

impl Named for BlockChoicePart {
    open spec fn id() -> Seq<char> {
        "coral/block-choice-part"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/block-choice-part"
    }
}

impl OpSpec for BlockChoicePart {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(4), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(4), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Decision
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Decision)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x49,
            0xc9,
            0xc6,
            0xd6,
            0x4a,
            0xf3,
            0x0c,
            0xcc,
            0x33,
            0x46,
            0x17,
            0x44,
            0xf2,
            0xec,
            0x29,
            0x56,
            0x43,
            0x49,
            0xc6,
            0x0a,
            0x12,
            0x2a,
            0x8b,
            0x34,
            0x61,
            0x65,
            0x4b,
            0x87,
            0xbb,
            0xea,
            0x62,
            0x53,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 8 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[3] >= 1 && w[4] >= 1
            && w[1] as int % w[4] as int == 0
        &&& w[5] >= 1 && w[7] < w[6]
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    /// There is no exact value: close scores leave several choices open, and `decides` says which.
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        None
    }

    open spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        &&& block_choice_fits(whole_words(w), ins) && ins[2].len() <= most_entries()
        &&& chooses_among(
            block_scores(whole_words(w), ins),
            in_part(w[5], w[6], w[7]),
            w[3],
            part_slack(w, ins),
            out,
        )
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let queries = product(w[0], w[1]);
        if !lens_are(lens, &[queries, Some(w[0]), Some(w[1]), Some(w[1] / w[4])]) {
            return None;
        }
        let n = product(2, w[3])?;
        proof {
            let v = attr_words(w@);
            let ins = inputs(lens@, 0real);
            lemma_inputs(lens@, 0real);
            assert(ins[2].len() == 1 && block_choice_fits(whole_words(v), ins)) by {
                reveal(block_choice_fits);
                reveal(single);
                assert(ins[0][0].len() == lens@[0] && ins[1][0].len() == lens@[1] && ins[2][0].len()
                    == lens@[2] && ins[3][0].len() == lens@[3]);
            }
            // There is one entry: its own part takes it, and any other part takes none.
            let (s, stands) = (block_scores(whole_words(v), ins), in_part(v[5], v[6], v[7]));
            assert(s.len() == 1);
            let ids = if stands(0) {
                counted(1)
            } else {
                counted(0)
            };
            lemma_counted(1, 1);
            assert(best_among(s, stands, v[3], ids)) by {
                reveal(best_among);
                assert(stands(0) ==> ids.contains(0));
            }
            lemma_most_of(only(score_sizes(whole_words(v), ins), stands));
            assert(moved_among(s, s, stands, part_slack(v, ins))) by {
                reveal(moved_among);
            }
            let out = names_and_scores(s, ids, v[3]);
            assert(part_result_by(s, stands, v[3], part_slack(v, ins), out, s, ids)) by {
                reveal(part_result_by);
            }
            reveal(chooses_among);
            assert(one_each(ins, lens@) && Self::exact(v, ins) is None);
            assert(Self::decides(v, ins, out) && out.len() == n);
        }
        Some(n)
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 8 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[3] >= 1 && w[4] >= 1 && w[1]
            % w[4] == 0 && w[5] >= 1 && w[7] < w[6] {
            Some(OpKind::Discrete)
        } else {
            None
        }
    }
}

/// `coral/choice-of-parts`. Words: parts, chosen. Inputs: the `coral/block-choice-part` result of
/// each part, in order, twice `chosen` numbers each. The result has `chosen` numbers: the entries
/// with the best scores, by the scores that the parts returned, in the order of the cells; of equal
/// scores the lower cells win (`choice_among_parts`); -1 in the places left over. A number that
/// names no entry has an answer too, a whole number that 32 bits hold (`told_entry`,
/// `lemma_choice_fits_a_word`). It chooses, so its kind is discrete, and it has one answer, so its
/// class is `Exact`: nothing else is accepted.
pub struct ChoiceOfParts;

/// The inputs are one tensor for each part, each of the length of a part's result.
#[verifier::opaque]
pub open spec fn parts_fit(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    single(ins, w[0]) && forall|q: int|
        0 <= q < ins.len() ==> (#[trigger] ins[q])[0].len() == 2 * w[1]
}

impl Named for ChoiceOfParts {
    open spec fn id() -> Seq<char> {
        "coral/choice-of-parts"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/choice-of-parts"
    }
}

impl OpSpec for ChoiceOfParts {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x09,
            0xb4,
            0xcb,
            0x7b,
            0x5a,
            0xff,
            0x93,
            0x63,
            0x80,
            0xa3,
            0xc3,
            0x71,
            0xd9,
            0xf6,
            0x6f,
            0xa7,
            0x54,
            0x97,
            0xa7,
            0x45,
            0xe2,
            0x76,
            0xbf,
            0x47,
            0x22,
            0x8a,
            0xaf,
            0x7b,
            0x6e,
            0xd0,
            0x52,
            0xf2,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    /// There is one choice, also among equal scores, so every GPU that makes it from the same
    /// results gets the same numbers in the same order.
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if parts_fit(w, ins) {
            Some(choice_among_parts(ins, w[1]))
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let own = product(2, w[1])?;
        if lens.len() as u64 != w[0] {
            return None;
        }
        let mut i = 0;
        while i < lens.len()
            invariant
                i <= lens@.len(),
                own == 2 * w@[1],
                forall|j: int| 0 <= j < i ==> #[trigger] lens@[j] == own,
            decreases lens@.len() - i,
        {
            if lens[i] != own {
                return None;
            }
            i += 1;
        }
        proof {
            let (v, ins) = (attr_words(w@), inputs(lens@, 0real));
            lemma_inputs(lens@, 0real);
            assert(parts_fit(v, ins)) by {
                reveal(parts_fit);
            }
            assert(one_each(ins, lens@) && Self::exact(v, ins) == Some(
                choice_among_parts(ins, v[1]),
            ));
        }
        Some(w[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 2 && w[0] >= 1 && w[1] >= 1 {
            Some(OpKind::Discrete)
        } else {
            None
        }
    }
}

/// The words of `block-choice-part` for part `part` of a `block-choice` with the words `w`.
// verus-lint: allow(no-new-open-spec): the words of one node
pub open spec fn part_words(w: Seq<nat>, each: nat, parts: nat, part: nat) -> Seq<nat> {
    w + seq![each, parts, part]
}

/// If no number is above `b`, and `b` is not below 0, the largest is not above `b`.
proof fn lemma_most_at_most(z: Tensor, b: real)
    requires
        b >= 0real,
        forall|i: int| 0 <= i < z.len() ==> #[trigger] z[i] <= b,
    ensures
        most_of(z) <= b,
    decreases z.len(),
{
    reveal(most_of);
    if z.len() > 0 {
        let t = z.drop_last();
        assert forall|i: int| 0 <= i < t.len() implies #[trigger] t[i] <= b by {
            assert(t[i] == z[i]);
        }
        lemma_most_at_most(t, b);
        assert(z.last() == z[z.len() - 1]);
    }
}

/// **The choice in parts says all that the one choice says**: if each part of a text has a result
/// that `coral/block-choice-part` allows, and `out` is the `coral/choice-of-parts` of these
/// results, then `coral/block-choice` of the whole text allows `out`.
pub proof fn lemma_choice_of_parts(
    w: Seq<nat>,
    each: nat,
    parts: nat,
    ins: Seq<Seq<Tensor>>,
    part_results: Seq<Seq<Tensor>>,
    out: Tensor,
)
    requires
        BlockChoice::wf(w),
        each >= 1,
        parts >= 1,
        part_results.len() == parts,
        forall|q: int|
            0 <= q < parts ==> BlockChoicePart::decides(
                part_words(w, each, parts, q as nat),
                ins,
                (#[trigger] part_results[q])[0],
            ),
        ChoiceOfParts::exact(seq![parts, w[3]], part_results) == Some(out),
    ensures
        BlockChoice::decides(w, ins, out),
{
    let (s, z, slack) = (block_scores(w, ins), score_sizes(w, ins), index_slack(w, ins));
    lemma_most_of(z);
    assert forall|q: int| 0 <= q < parts implies chooses_among(
        s,
        in_part(each, parts, q as nat),
        w[3],
        slack,
        (#[trigger] part_results[q])[0],
    ) by {
        let (v, stands) = (part_words(w, each, parts, q as nat), in_part(each, parts, q as nat));
        assert(whole_words(v) =~= w && v[3] == w[3] && v[5] == each && v[6] == parts && v[7] == q);
        assert(BlockChoicePart::decides(v, ins, part_results[q][0]));
        lemma_most_at_most(only(z, stands), most_of(z));
        lemma_wider_slack(s, stands, w[3], part_slack(v, ins), slack, part_results[q][0]);
    }
    assert(whole_words(part_words(w, each, parts, 0)) =~= w);
    assert(BlockChoicePart::decides(part_words(w, each, parts, 0nat), ins, part_results[0][0]));
    assert(s.len() <= most_entries());
    lemma_choice_among_parts(part_results, w[3]);
    lemma_best_of_parts(s, each, parts, w[3], slack, part_results, out);
}

} // verus!
