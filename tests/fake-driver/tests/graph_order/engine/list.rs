//! **A list that a unit's kernel sorts by owner, laid as its reader takes it** (`card::SORTED`: the
//! entries that each expert works on). The vendor's sort gives an entry the next free place of its
//! owner by an atomic add, so the same launch leaves the list in another order each time, and the
//! contract leaves that order open. A contract that states a value is held to its outputs, and the
//! list is none. One without ([`Unit::alone`]), as those of a drafter's passes, is held to all that
//! its launches may write, the list among it. So after each run of such a unit the entries of each
//! owner are laid in order ([`Sorted::by_owner`]), as many of each as the run left: two runs then
//! leave the same bytes where they agree for the reader, and an entry of another owner, one too
//! many or one too few still shows.
//!
//! That the launches behind the sort give the same bytes in any order is not taken for granted:
//! what they write is compared as it stands.
use super::ranges::Span;
use super::unit::Unit;
use super::{Bytes, Engine, Setting, R};
use crate::card::SORTED;
use crate::home::{own_lists, Sorted};
use crate::probe::has_role;
use std::collections::BTreeSet;

impl Engine<'_, '_> {
    /// Lays the lists that `u` just sorted. `given`: of each GPU the addresses that its launches
    /// were given, `to` the ranges by which they were moved.
    ///
    /// # Errors
    /// The GPU's.
    pub fn lay_lists(
        &mut self,
        s: &Setting,
        u: &Unit,
        given: &[BTreeSet<u64>],
        to: &[(Span, i64)],
    ) -> R<()> {
        let Some(roles) = SORTED.filter(|_| u.alone) else {
            return Ok(());
        };
        let moved = |x: Span| {
            let by = to
                .iter()
                .find(|(r, _)| r.gpu == x.gpu && r.at <= x.at && x.at < r.end())
                .map_or(0, |r| r.1);
            Span {
                at: x.at.wrapping_add_signed(by),
                ..x
            }
        };
        let all = self.buffers(s);
        let of = |(gpu, given): (usize, &BTreeSet<u64>)| {
            let named = |x: Span| x.gpu == gpu && given.contains(&moved(x).at);
            own_lists(&all, |name, k| has_role(name, roles[k]), named)
        };
        for at in given.iter().enumerate().flat_map(of) {
            let at = at.map(moved);
            let stands = self.get(&at)?;
            let [l, o, p] = &stands[..] else {
                return Err(format!("a list: {} pieces were read", stands.len()));
            };
            let laid = Sorted {
                list: &l.bytes,
                owners: &o.bytes,
                padded: &p.bytes,
            }
            .by_owner()?;
            let bytes: Vec<u8> = laid.iter().flat_map(|w| w.to_le_bytes()).collect();
            if bytes != l.bytes {
                self.put(&[Bytes { at: at[0], bytes }])?;
            }
        }
        Ok(())
    }
}
