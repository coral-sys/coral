//! A map keyed by numbers that are given out one after another ([`NumberMap`]), such as those of a
//! session's requests.
//!
//! Its view and its `get`, `insert`, `remove` and `contains_key` are those of
//! `vstd::hash_map::HashMapWithView<u64, V>`, so a caller's proof reads the same. It computes no
//! hash: number `k` is in row `k % ROWS`, which is searched from its start. With about as many live
//! numbers as a server has requests, a row holds one or two. A row keeps its capacity when entries
//! leave, so in a steady state no call allocates.
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, lemma_len_subset, lemma_map_size, set_int_range};

verus! {

/// The number of rows. It is a power of two, so the compiler can compute the row of a number with a
/// bit mask.
const ROWS: usize = 256;

/// `row` has an entry for number `k` with the value `v`.
spec fn has<V>(row: Seq<(u64, V)>, k: u64, v: V) -> bool {
    exists|i: int| 0 <= i < row.len() && #[trigger] row[i] == (k, v)
}

/// Row `r` holds only entries of `all` whose number belongs in row `r`, and no number twice.
spec fn row_ok<V>(row: Seq<(u64, V)>, r: int, all: Map<u64, V>) -> bool {
    &&& forall|i: int|
        0 <= i < row.len() ==> (#[trigger] row[i]).0 as int % ROWS as int == r && all.contains_key(
            row[i].0,
        ) && all[row[i].0] == row[i].1
    &&& forall|i: int, j: int|
        0 <= i < j < row.len() ==> (#[trigger] row[i]).0 != (#[trigger] row[j]).0
}

/// The rows hold exactly the entries of `all`. A map without rows is empty.
#[verifier::opaque]
spec fn rows_ok<V>(rows: Seq<Vec<(u64, V)>>, all: Map<u64, V>) -> bool {
    &&& rows.len() == ROWS || rows.len() == 0 && all == Map::<u64, V>::empty()
    &&& forall|r: int| 0 <= r < rows.len() ==> row_ok((#[trigger] rows[r])@, r, all)
    &&& forall|k: u64| #[trigger]
        all.contains_key(k) ==> has(rows[k as int % ROWS as int]@, k, all[k])
}

/// A map keyed by numbers that are given out one after another. See the module's text.
pub struct NumberMap<V> {
    rows: Vec<Vec<(u64, V)>>,
    /// How many entries there are. A map can have 2^64 of them, which a `u64` could not count.
    many: u128,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, read only by specifications"))]
    all: Ghost<Map<u64, V>>,
}

impl<V> View for NumberMap<V> {
    type V = Map<u64, V>;

    closed spec fn view(&self) -> Map<u64, V> {
        self.all@
    }
}

/// The index of number `k`'s entry in `row`.
fn place<V>(row: &[(u64, V)], k: u64) -> (p: Option<usize>)
    ensures
        match p {
            Some(i) => i < row@.len() && row@[i as int].0 == k,
            None => forall|i: int| 0 <= i < row@.len() ==> (#[trigger] row@[i]).0 != k,
        },
{
    let mut i: usize = 0;
    while i < row.len()
        invariant
            i <= row@.len() && forall|j: int| 0 <= j < i ==> (#[trigger] row@[j]).0 != k,
        decreases row@.len() - i,
    {
        if row[i].0 == k {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The row of number `k`.
fn row_of(k: u64) -> (r: usize)
    ensures
        r == k as int % ROWS as int && r < ROWS,
{
    (k % ROWS as u64) as usize
}

/// A map that has any row has all `ROWS` of them.
proof fn lemma_whole<V>(rows: Seq<Vec<(u64, V)>>, all: Map<u64, V>)
    requires
        rows_ok(rows, all) && rows.len() > 0,
    ensures
        rows.len() == ROWS,
{
    reveal(rows_ok);
}

/// The row of `k` satisfies `row_ok`, and has an entry for `k` exactly when the map does.
proof fn lemma_at<V>(rows: Seq<Vec<(u64, V)>>, all: Map<u64, V>, k: u64)
    requires
        rows_ok(rows, all) && rows.len() == ROWS,
    ensures
        row_ok(rows[k as int % ROWS as int]@, k as int % ROWS as int, all),
        all.contains_key(k) ==> has(rows[k as int % ROWS as int]@, k, all[k]),
        !all.contains_key(k) ==> forall|i: int|
            0 <= i < rows[k as int % ROWS as int]@.len() ==> (#[trigger] rows[k as int
                % ROWS as int]@[i]).0 != k,
{
    reveal(rows_ok);
    let r = k as int % ROWS as int;
    assert(row_ok(rows[r]@, r, all));
}

/// Replacing the row of `k` alone gives rows that hold `to`, when `to` differs from `all` at `k`
/// alone and the new row is right for `to`.
proof fn lemma_other_rows<V>(
    rows: Seq<Vec<(u64, V)>>,
    all: Map<u64, V>,
    new: Seq<Vec<(u64, V)>>,
    to: Map<u64, V>,
    k: u64,
)
    requires
        rows_ok(rows, all) && rows.len() == ROWS && new.len() == ROWS,
        forall|r: int|
            0 <= r < ROWS && r != k as int % ROWS as int ==> #[trigger] new[r] == rows[r],
        to.remove(k) == all.remove(k),
        row_ok(new[k as int % ROWS as int]@, k as int % ROWS as int, to),
        forall|j: u64| #[trigger]
            to.contains_key(j) && j as int % ROWS as int == k as int % ROWS as int ==> has(
                new[k as int % ROWS as int]@,
                j,
                to[j],
            ),
    ensures
        rows_ok(new, to),
{
    reveal(rows_ok);
    let at = k as int % ROWS as int;
    assert forall|j: u64| j != k implies #[trigger] to.contains_key(j) == all.contains_key(j) && (
    all.contains_key(j) ==> to[j] == all[j]) by {
        assert(to.remove(k).contains_key(j) == to.contains_key(j) && all.remove(k).contains_key(j)
            == all.contains_key(j));
        if all.contains_key(j) {
            assert(to.remove(k)[j] == to[j] && all.remove(k)[j] == all[j]);
        }
    }
    assert forall|r: int| 0 <= r < ROWS implies row_ok((#[trigger] new[r])@, r, to) by {
        if r != at {
            let row = rows[r]@;
            assert(new[r] == rows[r] && row_ok(row, r, all));
            assert forall|i: int| 0 <= i < row.len() implies (#[trigger] row[i]).0 as int
                % ROWS as int == r && to.contains_key(row[i].0) && to[row[i].0] == row[i].1 by {
                assert(row[i].0 != k);
            }
        }
    }
    assert forall|j: u64| #[trigger] to.contains_key(j) implies has(
        new[j as int % ROWS as int]@,
        j,
        to[j],
    ) by {
        let r = j as int % ROWS as int;
        if r != at {
            assert(all.contains_key(j) && has(rows[r]@, j, all[j]));
            assert(new[r] == rows[r]);
        }
    }
}

/// The row of `k` after an insert is right for the new map. The new value is at index `p`: in place
/// of the old one, or after all other entries when `k` had none.
proof fn lemma_put<V>(
    rows: Seq<Vec<(u64, V)>>,
    all: Map<u64, V>,
    k: u64,
    v: V,
    row: Seq<(u64, V)>,
    p: int,
)
    requires
        rows_ok(rows, all) && rows.len() == ROWS,
        ({
            let old = rows[k as int % ROWS as int]@;
            0 <= p < old.len() && old[p].0 == k && row == old.update(p, (k, v)) || p == old.len()
                && row == old.push((k, v)) && !all.contains_key(k)
        }),
    ensures
        row_ok(row, k as int % ROWS as int, all.insert(k, v)),
        forall|j: u64| #[trigger]
            all.insert(k, v).contains_key(j) && j as int % ROWS as int == k as int % ROWS as int
                ==> has(row, j, all.insert(k, v)[j]),
        all.insert(k, v).remove(k) == all.remove(k),
        all.insert(k, v).len() == all.len() + if p == rows[k as int % ROWS as int]@.len() {
            1int
        } else {
            0
        },
{
    let (at, to) = (k as int % ROWS as int, all.insert(k, v));
    let old = rows[at]@;
    lemma_at(rows, all, k);
    assert forall|i: int| 0 <= i < row.len() implies (#[trigger] row[i]).0 as int % ROWS as int
        == at && to.contains_key(row[i].0) && to[row[i].0] == row[i].1 by {
        if i != p {
            assert(row[i] == old[i]);
            assert(p < old.len() ==> old[i].0 != old[p].0);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < row.len() implies (#[trigger] row[i]).0 != (
    #[trigger] row[j]).0 by {
        assert(i < old.len() && row[i].0 == old[i].0);
        assert(j < old.len() ==> row[j].0 == old[j].0);
    }
    assert forall|j: u64| #[trigger] to.contains_key(j) && j as int % ROWS as int == at implies has(
        row,
        j,
        to[j],
    ) by {
        if j == k {
            assert(row[p] == (k, v));
        } else {
            lemma_at(rows, all, j);
            let i = choose|i: int| 0 <= i < old.len() && #[trigger] old[i] == (j, all[j]);
            assert(row[i] == old[i]);
        }
    }
    assert(to.remove(k) =~= all.remove(k));
    assert(to.dom() =~= all.dom().insert(k));
    if p < old.len() {
        assert(all.contains_key(old[p].0));
        assert(all.dom().insert(k) =~= all.dom());
    }
}

/// The row of `k` after a removal is right for the new map. The entry of `k` at index `p` is gone,
/// and the row's last entry has taken its place.
proof fn lemma_taken<V>(
    rows: Seq<Vec<(u64, V)>>,
    all: Map<u64, V>,
    k: u64,
    row: Seq<(u64, V)>,
    p: int,
)
    requires
        rows_ok(rows, all) && rows.len() == ROWS,
        ({
            let old = rows[k as int % ROWS as int]@;
            0 <= p < old.len() && old[p].0 == k && row == old.update(p, old.last()).drop_last()
        }),
    ensures
        all.contains_key(k) && rows[k as int % ROWS as int]@[p].1 == all[k],
        row_ok(row, k as int % ROWS as int, all.remove(k)),
        forall|j: u64| #[trigger]
            all.remove(k).contains_key(j) && j as int % ROWS as int == k as int % ROWS as int
                ==> has(row, j, all.remove(k)[j]),
        all.remove(k).remove(k) == all.remove(k),
        all.len() == all.remove(k).len() + 1,
{
    let (at, to) = (k as int % ROWS as int, all.remove(k));
    let old = rows[at]@;
    let last = old.len() - 1;
    lemma_at(rows, all, k);
    assert(all.contains_key(old[p].0));
    assert forall|j: int| 0 <= j < row.len() implies #[trigger] row[j] == old[if j == p {
        last
    } else {
        j
    }] by {}
    assert forall|j: int| 0 <= j < row.len() implies (#[trigger] row[j]).0 as int % ROWS as int
        == at && to.contains_key(row[j].0) && to[row[j].0] == row[j].1 by {
        let q = if j == p {
            last
        } else {
            j
        };
        assert(row[j] == old[q] && q != p);
        assert(old[q].0 != old[p].0);
    }
    assert forall|j: u64| #[trigger] to.contains_key(j) && j as int % ROWS as int == at implies has(
        row,
        j,
        to[j],
    ) by {
        lemma_at(rows, all, j);
        let q = choose|q: int| 0 <= q < old.len() && #[trigger] old[q] == (j, all[j]);
        assert(q != p);
        if q == last {
            assert(row[p] == old[q]);
        } else {
            assert(row[q] == old[q]);
        }
    }
    assert(to.remove(k) =~= to);
    assert(to.dom() =~= all.dom().remove(k));
    assert(all.dom().contains(k));
}

/// A map has at most as many entries as there are `u64` values.
proof fn lemma_len<V>(all: Map<u64, V>)
    ensures
        all.len() <= 0x1_0000_0000_0000_0000,
{
    broadcast use Set::lemma_map_contains;

    let f = |k: u64| k as int;
    let (x, y) = (all.dom(), all.dom().map(f));
    let z = set_int_range(0, 0x1_0000_0000_0000_0000);
    lemma_int_range(0, 0x1_0000_0000_0000_0000);
    lemma_map_size(x, y, f);
    assert(y.subset_of(z));
    lemma_len_subset(y, z);
}

impl<V> NumberMap<V> {
    #[verifier::type_invariant]
    closed spec fn wf(&self) -> bool {
        rows_ok(self.rows@, self.all@) && self.many == self.all@.len()
    }

    /// The empty map. It allocates its rows at the first [`NumberMap::insert`].
    #[allow(clippy::new_without_default, reason = "the empty value is named, as for the other containers")]
    pub fn new() -> (m: Self)
        ensures
            m@ == Map::<u64, V>::empty(),
    {
        proof {
            reveal(rows_ok);
        }
        NumberMap { rows: Vec::new(), many: 0, all: Ghost(Map::empty()) }
    }

    /// The value of number `k`, if it has one.
    pub fn get(&self, k: &u64) -> (v: Option<&V>)
        ensures
            match v {
                Some(v) => self@.contains_key(*k) && *v == self@[*k],
                None => !self@.contains_key(*k),
            },
    {
        proof {
            use_type_invariant(self);
        }
        if self.rows.is_empty() {
            proof {
                reveal(rows_ok);
            }
            return None;
        }
        proof {
            lemma_whole(self.rows@, self.all@);
            lemma_at(self.rows@, self.all@, *k);
        }
        let row = &self.rows[row_of(*k)];
        match place(row.as_slice(), *k) {
            Some(i) => Some(&row[i].1),
            None => None,
        }
    }

    /// Whether at least `n` numbers have a value.
    pub fn len_at_least(&self, n: usize) -> (b: bool)
        ensures
            b == (self@.len() >= n),
    {
        proof {
            use_type_invariant(self);
        }
        self.many >= n as u128
    }

    /// Whether number `k` has a value.
    pub fn contains_key(&self, k: &u64) -> (b: bool)
        ensures
            b == self@.contains_key(*k),
    {
        self.get(k).is_some()
    }

    /// Gives number `k` the value `v`, in place of any earlier one.
    pub fn insert(&mut self, k: u64, v: V)
        ensures
            final(self)@ == old(self)@.insert(k, v),
    {
        let mut had = NumberMap::new();
        core::mem::swap(self, &mut had);
        proof {
            use_type_invariant(&had);
        }
        let ghost all = had.all@;
        let (mut rows, mut many) = (had.rows, had.many);
        if rows.is_empty() {
            proof {
                reveal(rows_ok);
            }
            rows = Self::empty_rows();
        }
        let ghost was = rows@;
        let at = row_of(k);
        let mut row: Vec<(u64, V)> = Vec::new();
        proof {
            lemma_whole(was, all);
            lemma_at(was, all, k);
        }
        core::mem::swap(&mut rows[at], &mut row);
        let p = match place(row.as_slice(), k) {
            Some(i) => {
                row.set(i, (k, v));
                i
            },
            None => {
                proof {
                    lemma_len(all);
                }
                many += 1;
                row.push((k, v));
                row.len() - 1
            },
        };
        proof {
            lemma_put(was, all, k, v, row@, p as int);
        }
        core::mem::swap(&mut rows[at], &mut row);
        proof {
            lemma_other_rows(was, all, rows@, all.insert(k, v), k);
        }
        *self = NumberMap { rows, many, all: Ghost(all.insert(k, v)) };
    }

    /// Removes number `k` and returns its value, if it had one.
    pub fn remove(&mut self, k: &u64) -> (out: Option<V>)
        ensures
            match out {
                Some(v) => old(self)@.contains_key(*k) && v == old(self)@[*k] && final(self)@
                    == old(self)@.remove(*k),
                None => !old(self)@.contains_key(*k) && final(self)@ == old(self)@,
            },
    {
        let (k, at) = (*k, row_of(*k));
        let mut had = NumberMap::new();
        core::mem::swap(self, &mut had);
        proof {
            use_type_invariant(&had);
        }
        let ghost (was, all) = (had.rows@, had.all@);
        if had.rows.is_empty() {
            proof {
                reveal(rows_ok);
            }
            *self = had;
            return None;
        }
        proof {
            lemma_whole(was, all);
            lemma_at(was, all, k);
        }
        let Some(p) = place(had.rows[at].as_slice(), k) else {
            *self = had;
            return None;
        };
        let (mut rows, many) = (had.rows, had.many);
        let mut row: Vec<(u64, V)> = Vec::new();
        core::mem::swap(&mut rows[at], &mut row);
        let (_, v) = row.swap_remove(p);
        proof {
            lemma_taken(was, all, k, row@, p as int);
        }
        core::mem::swap(&mut rows[at], &mut row);
        proof {
            lemma_other_rows(was, all, rows@, all.remove(k), k);
        }
        *self = NumberMap { rows, many: many - 1, all: Ghost(all.remove(k)) };
        Some(v)
    }

    /// The rows of an empty map.
    fn empty_rows() -> (rows: Vec<Vec<(u64, V)>>)
        ensures
            rows@.len() == ROWS && rows_ok(rows@, Map::<u64, V>::empty()),
    {
        let mut rows: Vec<Vec<(u64, V)>> = Vec::with_capacity(ROWS);
        while rows.len() < ROWS
            invariant
                rows@.len() <= ROWS && forall|r: int|
                    0 <= r < rows@.len() ==> (#[trigger] rows@[r])@.len() == 0,
            decreases ROWS - rows@.len(),
        {
            rows.push(Vec::new());
        }
        proof {
            reveal(rows_ok);
        }
        rows
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// The same calls on this map and on a `BTreeMap` give the same answers, for numbers that share
    /// rows.
    #[test]
    fn it_answers_as_a_map_does() {
        let (mut a, mut b) = (NumberMap::new(), BTreeMap::new());
        assert!(
            a.get(&7).is_none()
                && a.remove(&7).is_none()
                && a.len_at_least(0)
                && !a.len_at_least(1)
        );
        let mut x = 1_u64;
        for step in 0..20_000_u64 {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let k = (x >> 33) % 40 * (ROWS as u64 / 2);
            match x >> 60 {
                0..=6 => {
                    a.insert(k, step);
                    b.insert(k, step);
                }
                7..=11 => assert_eq!(a.remove(&k), b.remove(&k)),
                _ => {
                    assert_eq!(
                        (a.get(&k), a.contains_key(&k)),
                        (b.get(&k), b.contains_key(&k))
                    );
                    assert!(a.len_at_least(b.len()) && !a.len_at_least(b.len() + 1));
                }
            }
        }
        assert!((0..40).all(|k| a.get(&(k * 128)) == b.get(&(k * 128))) && !b.is_empty());
        // Remove every entry, then try the largest number.
        assert!(
            (0..40).all(|k| a.remove(&(k * 128)) == b.remove(&(k * 128))) && !a.len_at_least(1)
        );
        a.insert(u64::MAX, 1);
        assert_eq!((a.remove(&u64::MAX), a.remove(&u64::MAX)), (Some(1), None));
    }
}
