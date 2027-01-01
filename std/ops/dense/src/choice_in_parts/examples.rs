//! What the result of a part may be, and what the choice among the parts may be, on numbers worked
//! by hand. The planted controls (`mut-block-choice-part-*` and `mut-choice-of-parts-*` in
//! `config/planted-faults/`) each claim that a wrong choice is allowed.
#[cfg(verus_keep_ghost)]
use crate::choice::*;
#[cfg(verus_keep_ghost)]
use crate::choice_in_parts::*;
#[cfg(verus_keep_ghost)]
use crate::experts::choice::distinct_below;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// `chooses_among` for `k` = 1, spelled out: the result is one entry and its score.
proof fn lemma_one_part_result(
    s: Tensor,
    stands: spec_fn(int) -> bool,
    slack: real,
    e: int,
    x: real,
)
    requires
        0 <= e < s.len(),
    ensures
        chooses_among(s, stands, 1, slack, seq![e as real, x]) <==> exists|t: Tensor| #[trigger]
            best_among(t, stands, 1, seq![e]) && moved_among(s, t, stands, slack) && t[e] == x,
{
    reveal(chooses_among);
    reveal(part_result_by);
    let out = seq![e as real, x];
    if chooses_among(s, stands, 1, slack, out) {
        let (t, ids) = choose|t: Tensor, ids: Seq<int>| #[trigger]
            part_result_by(s, stands, 1, slack, out, t, ids);
        reveal(best_among);
        assert(out[0] == names_in(ids, 1)[0]);
        assert(ids.len() == 1 && ids[0] == e);
        assert(ids =~= seq![e]);
        assert(out[1] == names_and_scores(t, ids, 1)[1]);
        assert(best_among(t, stands, 1, seq![e]) && moved_among(s, t, stands, slack) && t[e] == x);
    }
    if exists|t: Tensor| #[trigger]
        best_among(t, stands, 1, seq![e]) && moved_among(s, t, stands, slack) && t[e] == x {
        let t = choose|t: Tensor| #[trigger]
            best_among(t, stands, 1, seq![e]) && moved_among(s, t, stands, slack) && t[e] == x;
        assert(out =~= names_and_scores(t, seq![e], 1));
        assert(part_result_by(s, stands, 1, slack, out, t, seq![e]));
    }
}

/// **The scores in a part's result are those that it chose by.** Of the scores 2, 1 and 0 with a
/// slack of 1/2 a part may take the second entry, since the first two may both have come out as
/// 3/2, and then its result must say 3/2. It may not return the second entry with its exact score
/// 1, though that choice alone is within the slack and so is that score alone: with such a score
/// the choice among the parts would use the slack a second time.
pub proof fn example_part_scores()
    ensures
        chooses(seq![2real, 1real, 0real], 1, 0.5real, names_in(seq![1int], 1)),
        chooses_among(
            seq![2real, 1real, 0real],
            in_part(1, 1, 0),
            1,
            0.5real,
            seq![1real, 1.5real],
        ),
        !chooses_among(seq![2real, 1real, 0real], in_part(1, 1, 0), 1, 0.5real, seq![1real, 1real]),
        !chooses_among(seq![2real, 1real, 0real], in_part(1, 1, 0), 1, 0.5real, seq![1real, 2real]),
{
    let (s, stands, one) = (seq![2real, 1real, 0real], in_part(1, 1, 0), seq![1int]);
    assert(stands(0) && stands(1) && stands(2));
    assert(one[0] == 1 && !one.contains(0));
    reveal(best_among);
    reveal(moved_among);
    lemma_chooses_within_slack(s, 1, 0.5real, one);
    assert(within_slack(s, 1, 0.5real, one)) by {
        reveal(within_slack);
        reveal(distinct_below);
    }
    lemma_one_part_result(s, stands, 0.5real, 1, 1.5real);
    lemma_one_part_result(s, stands, 0.5real, 1, 1real);
    lemma_one_part_result(s, stands, 0.5real, 1, 2real);
    let t = seq![1.5real, 1.5real, 0real];
    assert(one.contains(1)) by {
        assert(one[0] == 1);
    }
    assert(best_among(t, stands, 1, one) && moved_among(s, t, stands, 0.5real) && t[1] == 1.5real);
    assert forall|t: Tensor| #[trigger]
        best_among(t, stands, 1, one) && moved_among(s, t, stands, 0.5real) implies t[1] >= 1.5real
        && t[1] <= 1.5real by {
        assert(t[one[0]] >= t[0]);
        assert(t[0] >= 2real - 0.5real && t[1] <= 1real + 0.5real);
    }
}

/// **A part with fewer entries than places returns all that it has**, and marks each remaining
/// place as empty. Of three entries, the second of two parts has only the second entry: it may not
/// leave it out, and it may not fill the empty place with an entry of the other part.
pub proof fn example_short_part()
    ensures
        chooses_among(
            seq![5real, 1real, 7real],
            in_part(1, 2, 1),
            2,
            0real,
            seq![1real, -1real, 1real, 0real],
        ),
        !chooses_among(
            seq![5real, 1real, 7real],
            in_part(1, 2, 1),
            2,
            0real,
            seq![-1real, -1real, 0real, 0real],
        ),
        !chooses_among(
            seq![5real, 1real, 7real],
            in_part(1, 2, 1),
            2,
            0real,
            seq![1real, 2real, 1real, 7real],
        ),
{
    let (s, stands, one) = (seq![5real, 1real, 7real], in_part(1, 2, 1), seq![1int]);
    assert(!stands(0) && stands(1) && !stands(2));
    reveal(chooses_among);
    reveal(part_result_by);
    reveal(best_among);
    reveal(moved_among);
    assert(one.contains(1)) by {
        assert(one[0] == 1);
    }
    let (a, b, c) = (
        seq![1real, -1real, 1real, 0real],
        seq![-1real, -1real, 0real, 0real],
        seq![1real, 2real, 1real, 7real],
    );
    assert(a =~= names_and_scores(s, one, 2));
    assert(part_result_by(s, stands, 2, 0real, a, s, one));
    assert forall|t: Tensor, ids: Seq<int>|
        !#[trigger] part_result_by(s, stands, 2, 0real, b, t, ids) by {
        if part_result_by(s, stands, 2, 0real, b, t, ids) {
            assert(b[0] == names_in(ids, 2)[0]);
            assert(ids.len() == 0);
            assert(!ids.contains(1));
        }
    }
    assert forall|t: Tensor, ids: Seq<int>|
        !#[trigger] part_result_by(s, stands, 2, 0real, c, t, ids) by {
        if part_result_by(s, stands, 2, 0real, c, t, ids) {
            assert(c[1] == names_in(ids, 2)[1]);
            assert(ids.len() == 2 && ids[1] == 2);
        }
    }
}

/// The results of two parts with one entry each: its number and its score.
// verus-lint: allow(no-new-open-spec): the numbers of an example
pub open spec fn two(a: real, x: real, b: real, y: real) -> Seq<Seq<Tensor>> {
    seq![seq![seq![a, x]], seq![seq![b, y]]]
}

/// Which entry `best_of_parts` allows as the one best of two such parts, of numbers that a choice
/// tells as they are. It never allows an empty result.
proof fn lemma_one_of_two(a: real, x: real, b: real, y: real)
    requires
        b >= 0real && told_entry(b) == b && told_entry(a) == a,
    ensures
        best_of_parts(two(a, x, b, y), 1, seq![b]) <==> a < 0real || y >= x || a == b,
        a >= 0real ==> (best_of_parts(two(a, x, b, y), 1, seq![a]) <==> x >= y || a == b),
        !best_of_parts(two(a, x, b, y), 1, seq![-1real]),
{
    let part_results = two(a, x, b, y);
    let (t, there) = (part_scores(part_results, 1), part_has_entry(part_results, 1));
    assert(t.len() == 2 && t[0] == x && t[1] == y);
    assert(part_entry(part_results, 1, 0) == a && part_entry(part_results, 1, 1) == b);
    reveal(best_of_parts);
    reveal(best_among);
    let (first, second) = (seq![0int], seq![1int]);
    assert(first.contains(0) && !first.contains(1)) by {
        assert(first[0] == 0);
    }
    assert(second.contains(1) && !second.contains(0)) by {
        assert(second[0] == 1);
    }
    assert(names_of(part_results, 1, first) =~= seq![a]);
    assert(names_of(part_results, 1, second) =~= seq![b]);
    if a < 0real || y >= x {
        assert(best_among(t, there, 1, second));
    }
    if a >= 0real && x >= y {
        assert(best_among(t, there, 1, first));
    }
    assert forall|cells: Seq<int>| #[trigger] best_among(t, there, 1, cells) implies cells =~= first
        && a >= 0real && x >= y || cells =~= second && (a < 0real || y >= x) by {
        if cells.len() == 0 {
            assert(!cells.contains(1));
        } else if cells[0] == 0 {
            assert(!cells.contains(1));
            assert(t[cells[0]] >= t[1]);
        } else {
            assert(cells[0] == 1);
            assert(!cells.contains(0));
            if there(0) {
                assert(t[cells[0]] >= t[0]);
            }
        }
    }
    assert(seq![a][0] == a && seq![b][0] == b && seq![-1real][0] == -1real);
}

/// Of two parts' entries with equal scores, `choice_among_parts` takes that of the first part, and
/// tells its number by `told_entry`.
proof fn lemma_the_first_of_equals(a: real, b: real, x: real)
    requires
        a >= 0real,
        b >= 0real,
    ensures
        choice_among_parts(two(a, x, b, x), 1) == seq![told_entry(a)],
{
    let part_results = two(a, x, b, x);
    let (t, there) = (part_scores(part_results, 1), part_has_entry(part_results, 1));
    assert(t.len() == 2 && t[0] == x && t[1] == x);
    assert(part_entry(part_results, 1, 0) == a && part_entry(part_results, 1, 1) == b);
    let cells = taken_cells(t, there, 1);
    lemma_one_taken(t, there, cells);
    assert(cells =~= seq![0int]);
    assert(choice_among_parts(part_results, 1) =~= seq![told_entry(a)]);
}

/// Of two cells with the same score, only the first is taken.
proof fn lemma_one_taken(t: Tensor, there: spec_fn(int) -> bool, cells: Seq<int>)
    requires
        t.len() == 2 && t[0] == t[1] && there(0) && there(1),
        cells == taken_cells(t, there, 1),
    ensures
        cells == seq![0int],
{
    reveal(taken_cells);
    reveal_with_fuel(Seq::filter, 3);
    lemma_int_range(0, 2);
    assert(all_before(t, there, 0) =~= Set::<int>::empty());
    let one = set![0int];
    assert(one.subset_of(all_before(t, there, 1)));
    lemma_len_subset(one, all_before(t, there, 1));
    assert(one.len() == 1);
    assert(is_taken(t, there, 1, 0) && !is_taken(t, there, 1, 1));
    let all = Seq::new(2, |c: int| c);
    assert(all.drop_last().drop_last() =~= Seq::<int>::empty());
    assert(cells =~= seq![0int]);
}

/// **The one choice among the parts**: of two entries with the same score it is that of the first
/// part, also where its entry number is the higher. What `best_of_parts` refuses in
/// `example_of_two_parts`, it does not give either.
pub proof fn example_of_the_one_choice()
    ensures
        choice_among_parts(two(0real, 3real, 1real, 3real), 1) == seq![0real],
        choice_among_parts(two(7real, 3real, 1real, 3real), 1) == seq![7real],
        choice_among_parts(two(0real, 2real, 1real, 3real), 1) != seq![0real],
        choice_among_parts(two(-1real, 9real, 1real, 3real), 1) != seq![-1real],
{
    lemma_told_as_it_is(0);
    lemma_told_as_it_is(7);
    lemma_the_first_of_equals(0real, 1real, 3real);
    lemma_the_first_of_equals(7real, 1real, 3real);
    example_of_two_parts();
    lemma_choice_among_parts(two(0real, 2real, 1real, 3real), 1);
    lemma_choice_among_parts(two(-1real, 9real, 1real, 3real), 1);
}

/// **A number that names no entry has an answer as well**: 2.5 is told as 2, and 3,000,000,000,
/// which no signed word of 32 bits holds, as the largest number that one does.
pub proof fn example_of_numbers_that_name_no_entry()
    ensures
        choice_among_parts(two(2.5real, 3real, 1real, 3real), 1) == seq![2real],
        choice_among_parts(two(3000000000real, 3real, 1real, 3real), 1) == seq![2147483647real],
{
    reveal(told_entry);
    reveal(whole_up_to);
    assert(2.5real.floor() == 2 && 3000000000real.floor() == 3000000000);
    lemma_the_first_of_equals(2.5real, 1real, 3real);
    lemma_the_first_of_equals(3000000000real, 1real, 3real);
}

/// **What a best choice among the parts may be**: the entry with the better score; of two with the
/// same score either one, but never none; and never an empty place, whatever score is beside it.
pub proof fn example_of_two_parts()
    ensures
        best_of_parts(two(0real, 2real, 1real, 3real), 1, seq![1real]),
        !best_of_parts(two(0real, 2real, 1real, 3real), 1, seq![0real]),
        best_of_parts(two(0real, 3real, 1real, 3real), 1, seq![0real]),
        best_of_parts(two(0real, 3real, 1real, 3real), 1, seq![1real]),
        !best_of_parts(two(0real, 3real, 1real, 3real), 1, seq![-1real]),
        best_of_parts(two(-1real, 9real, 1real, 3real), 1, seq![1real]),
        !best_of_parts(two(-1real, 9real, 1real, 3real), 1, seq![-1real]),
{
    lemma_told_as_it_is(-1);
    lemma_told_as_it_is(0);
    lemma_told_as_it_is(1);
    lemma_one_of_two(0real, 2real, 1real, 3real);
    lemma_one_of_two(0real, 3real, 1real, 3real);
    lemma_one_of_two(-1real, 9real, 1real, 3real);
}

} // verus!
