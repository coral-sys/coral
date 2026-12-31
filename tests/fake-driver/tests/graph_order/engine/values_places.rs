//! **Where the numbers of an item's ports lie.** The rows of a request read the same keys, each up
//! to its own position. Over 131,072 positions of a page whose heads lie apart those are a million
//! pieces, and a step has up to 2,432 such rows: so rows that read one list hold it together, and
//! whoever goes over the bytes of all rows goes over each list once.
use super::super::ranges::Span;
use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::Arc;

/// **The bytes of a port that an item reads**, in the order in which the operator reads them: the
/// first ones of a list that other items may hold too.
#[derive(Clone, Debug)]
pub struct Place {
    all: Arc<[Span]>,
    n: usize,
    bytes: u64,
}

impl Place {
    /// How many bytes they are.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// No byte is read there.
    pub fn clear(&mut self) {
        *self = Place::from(vec![]);
    }

    /// Its first `n` pieces, over the same list; `None` where it has not so many.
    pub fn first_pieces(&self, n: usize) -> Option<Place> {
        let bytes = self.get(..n)?.iter().map(|s| s.bytes).sum();
        let all = self.all.clone();
        Some(Place { all, n, bytes })
    }

    /// Whether both hold one list, each some of its first pieces.
    pub fn shares(&self, other: &Place) -> bool {
        Arc::ptr_eq(&self.all, &other.all)
    }
}

impl From<Vec<Span>> for Place {
    fn from(all: Vec<Span>) -> Place {
        Place {
            n: all.len(),
            bytes: all.iter().map(|s| s.bytes).sum(),
            all: all.into(),
        }
    }
}

impl Default for Place {
    fn default() -> Place {
        Place::from(vec![])
    }
}

impl Deref for Place {
    type Target = [Span];

    fn deref(&self) -> &[Span] {
        &self.all[..self.n]
    }
}

impl PartialEq for Place {
    fn eq(&self, other: &Place) -> bool {
        self.n == other.n && (self.shares(other) || self[..] == other[..])
    }
}

impl<'p> IntoIterator for &'p Place {
    type Item = &'p Span;
    type IntoIter = std::slice::Iter<'p, Span>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// `all`, an item's own list for each.
pub fn own(all: Vec<Vec<Span>>) -> Vec<Place> {
    all.into_iter().map(Place::from).collect()
}

/// **Of the places that hold one list the longest, which has all the others' bytes**, and none that
/// is empty.
pub fn each_list<'p>(all: impl IntoIterator<Item = &'p Place>) -> Vec<&'p Place> {
    let mut at: BTreeMap<*const Span, usize> = BTreeMap::new();
    let mut out: Vec<&'p Place> = vec![];
    for one in all.into_iter().filter(|x| !x.is_empty()) {
        let k = *at.entry(one.all.as_ptr()).or_insert(out.len());
        match out.get_mut(k) {
            None => out.push(one),
            Some(longest) if longest.n < one.n => *longest = one,
            Some(_) => {}
        }
    }
    out
}

/// **The first bytes of one list, for several of its readers**: where they end between two pieces
/// the readers hold the list together.
pub struct FirstBytes<'p> {
    of: &'p Place,
    /// By piece, the bytes up to its end.
    ends: Vec<u64>,
}

impl<'p> FirstBytes<'p> {
    pub fn of(of: &'p Place) -> FirstBytes<'p> {
        let mut all = 0;
        let ends = of.iter().map(|s| {
            all += s.bytes;
            all
        });
        FirstBytes {
            ends: ends.collect(),
            of,
        }
    }

    /// The first `bytes` bytes; `None` where the list has not so many.
    pub fn take(&self, bytes: u64) -> Option<Place> {
        let whole = self.ends.partition_point(|end| *end <= bytes);
        let had = whole.checked_sub(1).map_or(0, |k| self.ends[k]);
        if had == bytes {
            let all = self.of.all.clone();
            return Some(Place {
                all,
                n: whole,
                bytes,
            });
        }
        let mut own = self.of.get(..=whole)?.to_vec();
        own[whole].bytes = bytes - had;
        Some(Place::from(own))
    }
}
