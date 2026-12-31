//! **The live counts that a part is given** are what its header says of them
//! ([`PartCounts::live`]): `n: Live<N, 1>` is a live count of the contract, at least 1, and all
//! that the header says up to `N` have one captured size. A part's facts and views speak of them
//! so, and nothing else would see that a contract hands it another number of the plan, which
//! nothing bounds.
use crate::contract::Builder;
use crate::num::LiveCount;
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;

verus! {

/// The captured sizes of the counts that a part was given so far, each by the name that the part's
/// header has for it.
pub struct PartCounts {
    sizes: Vec<(&'static str, usize)>,
}

impl PartCounts {
    /// A count up to `name` was given, and its captured size is `n`.
    pub closed spec fn says(self, name: Seq<char>, n: usize) -> bool {
        exists|i: int|
            0 <= i < self.sizes@.len() && (#[trigger] self.sizes@[i]).0@ == name && self.sizes@[i].1
                == n
    }

    /// None yet.
    pub fn none() -> (r: Self)
        ensures
            forall|name: Seq<char>, n: usize| !r.says(name, n),
    {
        PartCounts { sizes: Vec::new() }
    }

    /// The captured size of `n`, which the part's header calls `name`, for a count that is at least
    /// `least`.
    pub fn live(&mut self, b: &mut Builder, name: &'static str, n: LiveCount, least: usize) -> (r:
        usize)
        ensures
            r == n.size,
            final(b).said() == old(b).said(),
            final(b).ok() ==> old(b).ok(),
            final(b).ok() ==> old(b).said().lives.contains(n) && least <= n.least,
            final(b).ok() ==> forall|m: usize| #[trigger] old(self).says(name@, m) ==> m == n.size,
            final(self).says(name@, n.size),
            forall|of: Seq<char>, m: usize| #[trigger]
                old(self).says(of, m) ==> final(self).says(of, m),
    {
        if !is_live(b, &n) {
            b.refuse(
                "a part wants a live count, and another number of the plan is given, which nothing bounds",
            );
        } else if n.least < least {
            b.refuse(
                "a part's count is at least 1, and one that may be less is given: say `Live<.., 1>`",
            );
        }
        let mut i = 0;
        while i < self.sizes.len()
            invariant
                i <= self.sizes@.len(),
                self.sizes == old(self).sizes,
                b.said() == old(b).said(),
                b.ok() ==> old(b).ok() && old(b).said().lives.contains(n) && least <= n.least,
                b.ok() ==> forall|j: int|
                    0 <= j < i && (#[trigger] self.sizes@[j]).0@ == name@ ==> self.sizes@[j].1
                        == n.size,
            decreases self.sizes@.len() - i,
        {
            if same_text(self.sizes[i].0, name) && self.sizes[i].1 != n.size {
                b.refuse("a part's counts up to one size are given counts of two sizes");
            }
            i += 1;
        }
        self.sizes.push((name, n.size));
        proof {
            let (was, now) = (old(self).sizes@, self.sizes@);
            assert(now[was.len() as int] == (name, n.size));
            assert forall|of: Seq<char>, m: usize| #[trigger]
                old(self).says(of, m) implies self.says(of, m) by {
                lemma_says_still(*old(self), *self, of, m);
            }
        }
        n.size
    }
}

/// What `was` says, `now` says too, which has more counts behind the same ones.
proof fn lemma_says_still(was: PartCounts, now: PartCounts, of: Seq<char>, m: usize)
    requires
        was.says(of, m),
        was.sizes@.len() <= now.sizes@.len(),
        forall|j: int| 0 <= j < was.sizes@.len() ==> now.sizes@[j] == was.sizes@[j],
    ensures
        now.says(of, m),
{
    let j = choose|j: int|
        0 <= j < was.sizes@.len() && (#[trigger] was.sizes@[j]).0@ == of && was.sizes@[j].1 == m;
    assert(now.sizes@[j] == was.sizes@[j]);
}

/// Whether `n` is a live count of the contract.
fn is_live(b: &Builder, n: &LiveCount) -> (r: bool)
    ensures
        r ==> b.said().lives.contains(*n),
{
    let mut i = 0;
    while i < b.lives.len()
        decreases b.lives@.len() - i,
    {
        let m = &b.lives[i];
        if m.param.0 == n.param.0 && m.size == n.size && m.least == n.least {
            assert(b.said().lives[i as int] == *n);
            return true;
        }
        i += 1;
    }
    false
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::OnGpu;
    use crate::contract::AskedSizes;
    use coral_plan_ir::ids::ParamIx;

    /// A contract with a count up to 4, one of at least 1, one up to 5, and another number of the
    /// plan; and why it is refused once a part was given `counts`, each by a name and with its
    /// least.
    fn why(counts: &[(&'static str, usize, usize)]) -> Option<&'static str> {
        let asked = AskedSizes {
            sizes: vec![4, 5],
            params: (0..4).map(ParamIx).collect(),
        };
        let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
        let all = [
            b.live("rows", "ROWS", 0),
            b.live("some", "ROWS", 1),
            b.live("others", "MORE", 0),
            b.param("slots"),
        ];
        let mut given = PartCounts::none();
        for (name, nth, least) in counts {
            assert_eq!(given.live(&mut b, name, all[*nth], *least), all[*nth].size);
        }
        b.refused
    }

    #[test]
    fn a_part_is_given_the_counts_that_its_header_says() {
        assert_eq!(why(&[("N", 0, 0), ("N", 1, 1), ("M", 2, 0)]), None);
        let least = why(&[("N", 0, 1)]);
        assert!(
            least.is_some_and(|w| w.contains("is at least 1")),
            "{least:?}"
        );
        let sizes = why(&[("N", 0, 0), ("M", 2, 0), ("N", 2, 0)]);
        assert!(
            sizes.is_some_and(|w| w.contains("of two sizes")),
            "{sizes:?}"
        );
        let number = why(&[("N", 3, 0)]);
        assert!(
            number.is_some_and(|w| w.contains("a live count")),
            "{number:?}"
        );
    }
}
