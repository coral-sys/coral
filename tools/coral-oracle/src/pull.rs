//! **How far a whole output pulls one way** ([`Pull`]):
//! `sum(stored * exact) / sum(exact * exact) - 1`, one number over all the numbers of an output
//! that were judged.
//!
//! The judge asks number by number, and a number may be off by its rounding and by what the hidden
//! steps before it leave. Rounding goes both ways, so over a thousand numbers it adds up to
//! nothing. A kernel that cuts a running sum toward 0 is short at each of them: half a per cent
//! passes number by number, and stands here whole, with its sign.
//!
//! It is told and refuses nothing. Large numbers weigh more in it than small ones, by their square,
//! so it says little of an output that a few numbers rule.
use crate::judge::relation::Relation;
use crate::judge::stored::Elem;

/// **The two sums over the numbers of an output**, and how many they are.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pull {
    /// What is stored times the exact value, over the numbers.
    pub stored_by_exact: f64,
    /// The exact value times itself.
    pub exact_by_exact: f64,
    /// The numbers in both sums.
    pub numbers: usize,
    /// Those left out: one of the two is no finite number.
    pub left_out: usize,
}

impl Pull {
    /// The sums over one item's part of an output. A copy, a choice and a code have no distance
    /// from right, so an output of these has no numbers here.
    pub(crate) fn of(rel: Relation, elem: Elem, bytes: &[u8], exact: &[f64]) -> Pull {
        let mut sums = Pull::default();
        if !matches!(rel, Relation::Within { .. }) {
            return sums;
        }
        for (i, x) in exact.iter().enumerate() {
            match elem.get(bytes, i).filter(|got| got.is_finite()) {
                Some(got) if x.is_finite() => {
                    sums.stored_by_exact += got * x;
                    sums.exact_by_exact += x * x;
                    sums.numbers += 1;
                }
                _ => sums.left_out += 1,
            }
        }
        sums
    }

    /// Both together.
    #[must_use]
    pub fn and(self, more: Pull) -> Pull {
        Pull {
            stored_by_exact: self.stored_by_exact + more.stored_by_exact,
            exact_by_exact: self.exact_by_exact + more.exact_by_exact,
            numbers: self.numbers + more.numbers,
            left_out: self.left_out + more.left_out,
        }
    }

    /// The pull: 0 where nothing pulls, -0.006 where each number is 0.6 % short. `None` where every
    /// exact number is 0, or there is none.
    #[must_use]
    pub fn share(&self) -> Option<f64> {
        (self.exact_by_exact > 0.0).then(|| self.stored_by_exact / self.exact_by_exact - 1.0)
    }

    /// The line for a log.
    #[must_use]
    pub fn said(&self) -> String {
        let of = match self.share() {
            Some(share) => format!("{share:+.1e}"),
            None => "no number other than 0".into(),
        };
        let left = match self.left_out {
            0 => String::new(),
            n => format!(", {n} left out that are no finite number"),
        };
        format!(
            "the pull of all its numbers is {of} ({} numbers{left})",
            self.numbers
        )
    }
}

#[cfg(test)]
#[path = "pull_tests.rs"]
mod tests;
