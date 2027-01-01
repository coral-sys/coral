//! **What is taken is counted**: the places before one are what a program adds up
//! (`lemma_counted_before`), and as many are taken as may be, or as there are (`lemma_how_many`).
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::sample::drawn::{in_front, is_before, one_each_token, sum_before};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, set_int_range};

verus! {

/// The places before `x` among the first `n`.
spec fn first_before(t: Tensor, stands: spec_fn(int) -> bool, x: int, n: int) -> Set<int> {
    set_int_range(0, n).filter(|d: int| goes_before(t, stands, d, x))
}

/// They are counted one by one.
proof fn lemma_count_first(t: Tensor, stands: spec_fn(int) -> bool, x: int, n: int)
    requires
        0 <= n,
    ensures
        sum_before(t, stands, one_each_token(), x, n) == first_before(t, stands, x, n).len(),
    decreases n,
{
    lemma_int_range(0, n);
    let now = first_before(t, stands, x, n);
    if n > 0 {
        lemma_count_first(t, stands, x, n - 1);
        lemma_int_range(0, n - 1);
        let was = first_before(t, stands, x, n - 1);
        assert(!was.contains(n - 1));
        assert(goes_before(t, stands, n - 1, x) == (stands(n - 1) && is_before(t, n - 1, x)));
        if goes_before(t, stands, n - 1, x) {
            assert(now =~= was.insert(n - 1));
        } else {
            assert(now =~= was);
        }
    } else {
        assert(now =~= Set::<int>::empty());
    }
}

/// **A place is taken where less than `k` are counted before it**: a front in which each place
/// counts 1 is this choice.
pub proof fn lemma_counted_before(t: Tensor, stands: spec_fn(int) -> bool, k: nat, x: int)
    requires
        0 <= x < t.len(),
    ensures
        in_front(t, stands, one_each_token(), k as int, x) == is_taken(t, stands, k, x),
{
    lemma_count_first(t, stands, x, t.len() as int);
    assert(first_before(t, stands, x, t.len() as int) =~= all_before(t, stands, x));
}

/// **How many are taken**: `k`, or all seen places where they are fewer. They are listed once each.
pub proof fn lemma_how_many(t: Tensor, stands: spec_fn(int) -> bool, k: nat)
    ensures
        ({
            let (ids, all) = (
                taken_cells(t, stands, k),
                set_int_range(0, t.len() as int).filter(stands),
            );
            &&& ids.no_duplicates() && ids.len() == if all.len() < k {
                all.len()
            } else {
                k
            }
            &&& forall|x: int| #[trigger]
                ids.contains(x) <==> 0 <= x < t.len() && is_taken(t, stands, k, x)
        }),
{
    lemma_how_many_taken(t, stands, k);
    lemma_taken_ids(t, stands, k);
    lemma_int_range(0, t.len() as int);
}

} // verus!
