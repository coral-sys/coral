//! The table compared with a plain list of marks: random requests that begin alike, run again
//! beside equal pages, and are evicted and withdrawn.
use super::{Nodes, Way};
use crate::bytes::hash_bytes;
use crate::numbered::{Mark, Numbered};
use std::collections::BTreeMap;
use vstd::prelude::*;

verus! {

/// A page of one store, and the tokens up to its end.
struct Page {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "what the mark stands for: proofs read it"))]
    tokens: Vec<u8>,
    page: usize,
}

impl Mark for Page {
    type Session = ();

    closed spec fn stands_for(&self, sid: (), tokens: Seq<u8>) -> bool {
        self.tokens@ == tokens
    }

    closed spec fn belongs(&self, sid: ()) -> bool {
        true
    }

    proof fn lemma_belongs(&self, sid: (), tokens: Seq<u8>) {
    }
}

impl Numbered for Page {
    closed spec fn numbered(&self) -> usize {
        self.page
    }

    fn number(&self) -> usize {
        self.page
    }
}

} // verus!
const PAGE: usize = 4;

/// A mark of the plain list: its text, the mark before it and the time of its last use.
#[derive(Clone, Debug, PartialEq)]
struct Plain {
    text: Vec<u8>,
    up: Option<usize>,
    used: u64,
}

#[derive(Default)]
struct Both {
    table: Option<Nodes<Page>>,
    plain: BTreeMap<usize, Plain>,
    now: u64,
}

fn text(ks: &[u8]) -> Vec<u8> {
    ks.iter().flat_map(|k| [*k; PAGE]).collect()
}

impl Both {
    fn new() -> Self {
        Self {
            table: Some(Nodes::new(PAGE, Ghost::assume_new())),
            ..Self::default()
        }
    }

    fn t(&mut self) -> &mut Nodes<Page> {
        self.table.as_mut().unwrap()
    }

    /// Inserts page `n` after `up`, whose text is `w` without its last page.
    fn put(&mut self, n: usize, up: Option<usize>, w: &[u8]) {
        self.now += 1;
        let now = self.now;
        self.t().put(
            Page {
                tokens: w.to_vec(),
                page: n,
            },
            up,
            &w[w.len() - PAGE..],
            Ghost::assume_new(),
            now,
        );
        self.plain.insert(
            n,
            Plain {
                text: w.to_vec(),
                up,
                used: now,
            },
        );
    }

    /// Inserts the pages of `w` after `up`, except the first `have`, which are there already. The
    /// new pages are numbered from `n` on.
    fn run(&mut self, w: &[u8], mut up: Option<usize>, have: usize, n: usize) -> Vec<usize> {
        (have..w.len() / PAGE)
            .zip(n..)
            .map(|(k, n)| {
                self.put(n, up, &w[..(k + 1) * PAGE]);
                up = Some(n);
                n
            })
            .collect()
    }

    /// The marks from `n` back to the first of its text.
    fn way(&self, n: usize) -> Vec<usize> {
        std::iter::successors(Some(n), |n| self.plain[n].up).collect()
    }

    /// What the plain list gives for a lookup: the farthest mark with these tokens after which a
    /// request can continue, of equally far ones the one used last, and the longest path through
    /// it; and how many pages the longest path of all has.
    fn look_plain(
        &self,
        w: &[u8],
        back: usize,
        can: &dyn Fn(usize) -> bool,
    ) -> (Vec<usize>, usize, usize) {
        let on: Vec<usize> = self
            .plain
            .iter()
            .filter(|(_, x)| w.starts_with(&x.text))
            .map(|(n, _)| *n)
            .collect();
        let known = on
            .iter()
            .map(|n| self.plain[n].text.len())
            .max()
            .unwrap_or(0)
            / PAGE;
        let len = |n: &usize| self.plain[n].text.len();
        let good = |n: &usize| self.way(*n).into_iter().take(back).all(can);
        // For a path that ends there: its farthest usable mark, when that was last used, and the
        // path's own length.
        let worth = |n: &usize| {
            let g = self.way(*n).into_iter().filter(good).max_by_key(len);
            (
                g.map_or(0, |g| len(&g)),
                g.map_or(0, |g| self.plain[&g].used),
                len(n),
            )
        };
        let best = on.iter().copied().max_by_key(worth);
        let top = best.map(|n| worth(&n));
        // Several paths can be equally good, and any of them is right.
        let all = on
            .iter()
            .copied()
            .filter(|n| Some(worth(n)) == top)
            .collect();
        (all, best.map_or(0, |n| len(&n) / PAGE), known)
    }

    fn agree(&mut self) {
        let plain = std::mem::take(&mut self.plain);
        let t = self.t();
        for n in 0..t.numbers().max(plain.len()) {
            assert_eq!(
                t.mark(n).map(|m| m.tokens.clone()),
                plain.get(&n).map(|x| x.text.clone()),
                "mark {n}"
            );
            assert_eq!(t.before(n), plain.get(&n).and_then(|x| x.up), "before {n}");
            let end = plain.contains_key(&n) && plain.values().all(|x| x.up != Some(n));
            assert_eq!(
                t.end_used(n),
                end.then(|| plain[&n].used),
                "whether {n} is an end"
            );
            let Some(x) = plain.get(&n) else { continue };
            // Its ring: each equal mark once, and then the mark itself again.
            let mut ring: Vec<usize> =
                std::iter::successors(Some(n), |k| t.next_equal(*k).filter(|k| *k != n))
                    .take(99)
                    .collect();
            ring.sort_unstable();
            let like: Vec<usize> = plain
                .iter()
                .filter(|(_, y)| y.text == x.text)
                .map(|(k, _)| *k)
                .collect();
            assert_eq!(ring, like, "the equals of {n}");
        }
        self.plain = plain;
    }
}

/// Two conversations begin alike, and the second one also ran from token 0. Each finds its own end,
/// by where it can continue, and the longest path tells where token sequences diverge.
#[test]
fn equal_pages_stand_beside_each_other() {
    let mut b = Both::new();
    let (one, two) = (text(&[1, 2, 3, 4, 5, 6]), text(&[1, 2, 3, 4, 8, 9, 10]));
    let (x, y) = (b.run(&one, None, 0, 0), b.run(&two, None, 0, 100));
    let look = |b: &mut Both, w: &[u8], back: usize, can: &dyn Fn(usize) -> bool| {
        b.t().look(w, w.len(), back, |m| can(m.page))
    };
    for (w, own) in [(&one, &x), (&two, &y)] {
        let end = own[own.len() - 1];
        let Way {
            last, pages, known, ..
        } = look(&mut b, w, 1, &|n| n == end);
        assert_eq!((last, pages, known), (Some(end), own.len(), own.len()));
    }
    // A request that begins alike can continue only after the second conversation's second page,
    // and token sequences diverge after the fifth page.
    let third = text(&[1, 2, 3, 4, 5, 11]);
    let r = look(&mut b, &third, 1, &|n| n == y[1]);
    assert_eq!(
        (r.last, r.pages, r.known, r.parts),
        (Some(y[3]), 4, 5, true)
    );
    // With a window of two pages, both must be there; at the beginning of a text there are fewer.
    let r = look(&mut b, &third, 2, &|n| {
        n == x[0] || n == x[2] || n == y[2] || n == y[3]
    });
    assert_eq!((r.last, r.pages), (Some(y[3]), 4));
    let r = look(&mut b, &third, 2, &|n| n == x[0]);
    assert_eq!((r.last, r.pages), (Some(x[4]), 5));
    // A request can continue nowhere: the longest path is taken.
    let r = look(&mut b, &third, 1, &|_| false);
    assert_eq!((r.last, r.pages, r.known), (Some(x[4]), 5, 5));
    assert!(
        b.t().no_divergence_after(x[0])
            && b.t().no_divergence_after(x[4])
            && b.t().no_divergence_after(x[5])
    );
    b.put(200, Some(x[3]), &text(&[1, 2, 3, 4, 7]));
    assert!(!b.t().no_divergence_after(x[3]));
    b.agree();
}

/// Random calls, compared with the plain list. There are few different tokens, so most texts begin
/// alike.
#[test]
fn random_calls_beside_a_plain_list() {
    for seed in 0..300u64 {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut roll = |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 20) % n
        };
        let mut b = Both::new();
        let mut free: Vec<usize> = (0..64).rev().collect();
        for _ in 0..80 {
            let w = text(
                &(0..1 + roll(7))
                    .map(|k| if k < 3 { 1 } else { 1 + roll(2) as u8 })
                    .collect::<Vec<u8>>(),
            );
            let (salt, back) = (roll(5), roll(4) as usize);
            let can = move |n: usize| !(n as u64 + salt).is_multiple_of(5);
            let says = move |m: &Page| can(m.page);
            let want = b.look_plain(&w, back, &can);
            let r = b.t().look(&w, w.len(), back, says);
            assert_eq!((r.pages, r.known), (want.1, want.2), "seed {seed}");
            assert_eq!(r.last.is_none(), want.0.is_empty(), "seed {seed}");
            assert!(
                r.last.is_none_or(|n| want.0.contains(&n)),
                "seed {seed}: {:?} of {:?}",
                r.last,
                want.0
            );
            match roll(5) {
                // Continue from what was found, or from a mark before it, beside the marks that are
                // there.
                0..=2 => {
                    let way = r.last.map(|n| b.way(n)).unwrap_or_default();
                    let have = if way.is_empty() {
                        0
                    } else {
                        roll(way.len() as u64 + 1) as usize
                    };
                    let mut up = if have == 0 {
                        None
                    } else {
                        Some(way[way.len() - have])
                    };
                    for k in have..w.len() / PAGE {
                        let Some(n) = free.pop() else { break };
                        b.put(n, up, &w[..(k + 1) * PAGE]);
                        up = Some(n);
                    }
                    if let Some(n) = up {
                        b.now += 1;
                        let now = b.now;
                        b.t().touch(n, now);
                        for k in b.way(n) {
                            b.plain.get_mut(&k).unwrap().used = now;
                        }
                    }
                }
                3 => {
                    let n = roll(64) as usize;
                    let end = b.plain.contains_key(&n) && b.plain.values().all(|x| x.up != Some(n));
                    assert_eq!(
                        b.t().take_end(n).map(|m| m.page),
                        end.then_some(n),
                        "seed {seed}"
                    );
                    if end {
                        b.plain.remove(&n);
                        free.push(n);
                    }
                }
                _ => {
                    let n = roll(64) as usize;
                    let mut gone = vec![];
                    b.t().take_subtree(n, &mut gone);
                    let mut went: Vec<usize> = gone.iter().map(|m| m.page).collect();
                    let mut all: Vec<usize> = b
                        .plain
                        .keys()
                        .copied()
                        .filter(|k| b.way(*k).contains(&n))
                        .collect();
                    went.sort_unstable();
                    all.sort_unstable();
                    assert_eq!(went, all, "seed {seed}");
                    b.plain.retain(|k, _| !went.contains(k));
                    free.extend(went);
                }
            }
            b.agree();
        }
    }
}

/// Two pages with the same hash are kept beside each other, and each text finds its own: the hash
/// decides nothing.
#[test]
fn two_pages_with_one_hash() {
    const LONG: usize = 12;
    let mut t = Nodes::new(LONG, Ghost::assume_new());
    let (a, b): ([u8; LONG], [u8; LONG]) = (
        [0, 10, 0, 8, 7, 0, 0, 11, 18, 8, 14, 0],
        [4, 0, 3, 0, 0, 4, 13, 0, 0, 0, 0, 8],
    );
    assert_eq!(hash_bytes(&a, 0, LONG), hash_bytes(&b, 0, LONG));
    let put = |t: &mut Nodes<Page>, n: usize, w: &[u8]| {
        t.put(
            Page {
                tokens: w.to_vec(),
                page: n,
            },
            None,
            w,
            Ghost::assume_new(),
            1,
        )
    };
    put(&mut t, 1, &a);
    assert_eq!(t.look(&b, LONG, 0, |_| true).last, None);
    put(&mut t, 2, &b);
    for (n, w) in [(1, a), (2, b)] {
        assert_eq!(t.look(&w, LONG, 0, |_| true).last, Some(n));
    }
}
