//! **Numbers under keys** (`group`): of each buffer the arrays that lie in it, of each allocation
//! the same. The checks ask of every number that a contract reads or writes which arrays meet it,
//! and only those of one buffer or one allocation can. A number may stand under several keys, as an
//! array over several buffers does.
use coral_collections::nested_lists::NestedLists;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use crate::chips::{names_word, reads_from};
use vstd::prelude::*;

verus! {

/// `n` stands in the list.
#[verifier::opaque]
pub(crate) open spec fn listed(list: Seq<usize>, n: int) -> bool {
    exists|j: int| 0 <= j < list.len() && #[trigger] list[j] == n
}

/// The key `k` and the number `n` are one of the pairs.
#[verifier::opaque]
pub(crate) open spec fn paired(pairs: Seq<(u64, usize)>, k: int, n: int) -> bool {
    exists|j: int| 0 <= j < pairs.len() && (#[trigger] pairs[j]).0 == k && pairs[j].1 == n
}

/// Of each key the numbers that stand under it.
pub(crate) struct Groups {
    /// The lists, by their keys.
    lists: NestedLists<usize>,
}

impl Groups {
    /// The keys are the numbers below this one.
    pub(crate) closed spec fn keys(&self) -> int {
        self.lists@.len() as int
    }

    /// Number `n` stands under key `k`.
    pub(crate) closed spec fn has(&self, k: int, n: int) -> bool {
        0 <= k < self.lists@.len() && listed(self.lists@[k], n)
    }

    /// The numbers under key `k`. `None`: no such key, so none.
    pub(crate) fn of(&self, k: u64) -> (r: Option<&[usize]>)
        ensures
            r matches Some(list) ==> k < self.keys() && forall|n: int|
                #![trigger listed(list@, n)]
                #![trigger self.has(k as int, n)]
                listed(list@, n) <==> self.has(k as int, n),
            r is None ==> forall|n: int| !#[trigger] self.has(k as int, n),
    {
        if k < self.lists.lists() as u64 {
            self.lists.list(k as usize)
        } else {
            None
        }
    }
}

/// Where a number of the list stands in it.
pub(crate) proof fn lemma_where_listed(list: Seq<usize>, n: int) -> (x: int)
    requires
        listed(list, n),
    ensures
        0 <= x < list.len() && list[x] == n,
{
    reveal(listed);
    choose|x: int| 0 <= x < list.len() && #[trigger] list[x] == n
}

/// One number more in a list.
pub(crate) proof fn lemma_one_listed_more(list: Seq<usize>, more: usize)
    ensures
        forall|n: int| #[trigger] listed(list.push(more), n) <==> listed(list, n) || n == more,
{
    reveal(listed);
    let now = list.push(more);
    assert forall|n: int| #[trigger] listed(now, n) <==> listed(list, n) || n == more by {
        if listed(list, n) {
            let j = choose|j: int| 0 <= j < list.len() && #[trigger] list[j] == n;
            assert(now[j] == n);
        }
        if n == more {
            assert(now[list.len() as int] == n);
        }
        if listed(now, n) {
            let j = choose|j: int| 0 <= j < now.len() && #[trigger] now[j] == n;
            if j < list.len() {
                assert(list[j] == n);
            }
        }
    }
}

/// One pair more.
proof fn lemma_one_pair_more(pairs: Seq<(u64, usize)>, i: int)
    requires
        0 <= i < pairs.len(),
    ensures
        forall|k: int, n: int| #[trigger]
            paired(pairs.take(i + 1), k, n) <==> paired(pairs.take(i), k, n) || (pairs[i].0 == k
                && pairs[i].1 == n),
{
    reveal(paired);
    let (was, now) = (pairs.take(i), pairs.take(i + 1));
    assert forall|k: int, n: int| #[trigger]
        paired(now, k, n) <==> paired(was, k, n) || (pairs[i].0 == k && pairs[i].1 == n) by {
        if paired(was, k, n) {
            let j = choose|j: int|
                0 <= j < was.len() && (#[trigger] was[j]).0 == k && was[j].1 == n;
            assert(now[j] == was[j]);
        }
        if pairs[i].0 == k && pairs[i].1 == n {
            assert(now[i] == pairs[i]);
        }
        if paired(now, k, n) {
            let j = choose|j: int|
                0 <= j < now.len() && (#[trigger] now[j]).0 == k && now[j].1 == n;
            if j < i {
                assert(was[j] == now[j]);
            }
        }
    }
}

/// One pair more in a list.
pub(crate) proof fn lemma_paired_with(pairs: Seq<(u64, usize)>, more: (u64, usize))
    ensures
        forall|k: int, n: int| #[trigger]
            paired(pairs.push(more), k, n) <==> paired(pairs, k, n) || (more.0 == k && more.1 == n),
{
    let now = pairs.push(more);
    lemma_one_pair_more(now, pairs.len() as int);
    assert(now.take(pairs.len() as int) =~= pairs);
    assert(now.take(pairs.len() as int + 1) =~= now);
}

/// **The numbers of the pairs, each under its key**, the keys below `many`. `None`: a key is none
/// of these.
pub(crate) fn group(pairs: &Vec<(u64, usize)>, many: usize) -> (r: Option<Groups>)
    ensures
        r matches Some(g) ==> g.keys() == many && forall|k: int, n: int| #[trigger]
            g.has(k, n) <==> paired(pairs@, k, n),
{
    let mut g = Groups { lists: NestedLists::with_lists(many) };
    let mut i: usize = 0;
    proof {
        reveal(listed);
        reveal(paired);
        assert(pairs@.take(0).len() == 0);
    }
    while i < pairs.len()
        invariant
            i <= pairs@.len() && g.keys() == many,
            forall|k: int, n: int| #[trigger] g.has(k, n) <==> paired(pairs@.take(i as int), k, n),
        decreases pairs@.len() - i,
    {
        let (k, n) = pairs[i];
        if k >= many as u64 {
            return None;
        }
        let ghost was = g;
        if g.lists.push(k as usize, n).is_err() {
            return None;
        }
        proof {
            lemma_one_pair_more(pairs@, i as int);
            lemma_one_listed_more(was.lists@[k as int], n);
            assert forall|x: int, y: int| #[trigger]
                g.has(x, y) <==> paired(pairs@.take(i + 1), x, y) by {
                assert(was.has(x, y) <==> paired(pairs@.take(i as int), x, y));
                if 0 <= x < many {
                    assert(g.lists@[x] == if x == k {
                        was.lists@[x].push(n)
                    } else {
                        was.lists@[x]
                    });
                }
            }
        }
        i += 1;
    }
    proof {
        assert(pairs@.take(pairs@.len() as int) =~= pairs@);
    }
    Some(g)
}

// ---------------------------------------------------------------- The buffers that a view names
/// One buffer more in a list.
proof fn lemma_one_buffer_more(list: Seq<u64>, more: u64)
    ensures
        forall|b: u64| #[trigger] list.push(more).contains(b) <==> list.contains(b) || b == more,
{
    let now = list.push(more);
    assert forall|b: u64| #[trigger] now.contains(b) <==> list.contains(b) || b == more by {
        if list.contains(b) {
            let j = choose|j: int| 0 <= j < list.len() && list[j] == b;
            assert(now[j] == b);
        }
        if b == more {
            assert(now[list.len() as int] == b);
        }
        if now.contains(b) {
            let j = choose|j: int| 0 <= j < now.len() && now[j] == b;
            if j < list.len() {
                assert(list[j] == b);
            }
        }
    }
}

/// Puts the buffers of a term's words behind the others.
fn push_words(a: &AffineData, out: &mut Vec<u64>)
    ensures
        forall|b: u64| #[trigger]
            final(out)@.contains(b) <==> old(out)@.contains(b) || names_word(*a, b),
{
    let mut j: usize = 0;
    let ghost was = out@;
    while j < a.words.len()
        invariant
            j <= a.words@.len() && was == old(out)@,
            forall|b: u64| #[trigger]
                out@.contains(b) <==> was.contains(b) || exists|i: int|
                    0 <= i < j && (#[trigger] a.words@[i]).1.buffer.0 == b,
        decreases a.words@.len() - j,
    {
        let b = a.words[j].1.buffer.0;
        proof {
            lemma_one_buffer_more(out@, b);
            assert(a.words@[j as int].1.buffer.0 == b);
        }
        out.push(b);
        j += 1;
    }
    proof {
        reveal(names_word);
    }
}

/// **The buffers that view `v` reads**: those of its numbers, and those of the words that say which
/// numbers they are.
pub(crate) fn buffers_read(v: &ViewData) -> (r: Vec<u64>)
    ensures
        forall|b: u64| #[trigger] r@.contains(b) <==> reads_from(*v, b),
{
    let mut out: Vec<u64> = Vec::new();
    let mut j: usize = 0;
    while j < v.cells.len()
        invariant
            j <= v.cells@.len(),
            forall|b: u64| #[trigger]
                out@.contains(b) <==> exists|i: int|
                    0 <= i < j && ((#[trigger] v.cells@[i]).buffer.0 == b || names_word(
                        v.cells@[i].offset,
                        b,
                    )),
        decreases v.cells@.len() - j,
    {
        let c = &v.cells[j];
        proof {
            lemma_one_buffer_more(out@, c.buffer.0);
            assert(v.cells@[j as int] == *c);
        }
        out.push(c.buffer.0);
        push_words(&c.offset, &mut out);
        j += 1;
    }
    let ghost cells = out@;
    let mut j: usize = 0;
    while j < v.guards.len()
        invariant
            j <= v.guards@.len(),
            forall|b: u64| #[trigger]
                out@.contains(b) <==> cells.contains(b) || exists|i: int|
                    0 <= i < j && names_word(#[trigger] v.guards@[i], b),
        decreases v.guards@.len() - j,
    {
        proof {
            assert(v.guards@[j as int] == v.guards@[j as int]);
        }
        push_words(&v.guards[j], &mut out);
        j += 1;
    }
    proof {
        reveal(reads_from);
    }
    out
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_stands_under_each_of_its_keys() {
        let by = group(&vec![(2, 7), (0, 1), (2, 3), (1, 7)], 4).expect("four keys");
        let of = |k| by.of(k).map(<[usize]>::to_vec);
        assert_eq!(of(0), Some(vec![1]));
        assert_eq!(of(1), Some(vec![7]));
        assert_eq!(of(2), Some(vec![7, 3]));
        assert_eq!((of(3), of(4)), (Some(vec![]), None));
        assert!(group(&vec![(4, 0)], 4).is_none(), "a key that is none");
    }
}
