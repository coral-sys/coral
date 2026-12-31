//! Which page is evicted next, compared with a walk over all marks for each page; and equal pages
//! are kept side by side.
use super::{PageTree, Paged};
use crate::numbered::{Mark, Numbered};
use std::collections::{BTreeMap, BTreeSet};
use vstd::prelude::*;

verus! {

/// A page of one store, and the tokens up to its end.
struct Page {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "what the mark stands for: proofs read it"))]
    tokens: Vec<u8>,
    page: u32,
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
        self.page as usize
    }

    fn number(&self) -> usize {
        self.page as usize
    }
}

impl Paged for Page {
    closed spec fn page_in(&self, e: int) -> int {
        self.page as int
    }

    closed spec fn kept(&self) -> Option<nat> {
        None
    }

    fn page(&self, e: usize) -> u32 {
        self.page
    }

    fn recurrent_state(&self) -> Option<u64> {
        None
    }

    proof fn lemma_number(&self) {
    }
}

} // verus!
/// The bytes of a page.
const PAGE: usize = 2;

/// A small deterministic generator.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % n) as usize
    }
}

/// A tree into which texts are inserted a page at a time, as a running request does it, and a clock
/// that gives each call a time of its own.
struct Cache {
    tree: PageTree<Page>,
    now: u64,
    fresh: u32,
    held: BTreeSet<u32>,
    walks: usize,
}

/// A request: its text, how far it has come, and the pages it reads.
struct Chat {
    text: Vec<u8>,
    at: Option<u32>,
    len: usize,
    pages: Vec<u32>,
}

impl Cache {
    fn new() -> Self {
        Self {
            tree: PageTree::empty(PAGE, 1, Ghost::assume_new()),
            now: 0,
            fresh: 0,
            held: BTreeSet::new(),
            walks: 0,
        }
    }

    /// A request begins after the pages that one path has of its text, and holds those pages.
    fn begin(&mut self, text: Vec<u8>) -> Chat {
        self.now += 1;
        let way = self.tree.find(&text, text.len(), self.now, 0, |_| true);
        let at = way.last.map(|n| u32::try_from(n).expect("a page's number"));
        let pages: Vec<u32> = at.map_or_else(Vec::new, |n| {
            self.tree.path(n).iter().map(|m| m.page).collect()
        });
        assert_eq!(pages.len(), way.pages);
        self.held.extend(&pages);
        Chat {
            text,
            at,
            len: way.pages * PAGE,
            pages,
        }
    }

    /// Inserts the next page of its text. `false`: the text has no further page.
    fn step(&mut self, c: &mut Chat) -> bool {
        let end = c.len + PAGE;
        if end > c.text.len() {
            return false;
        }
        self.now += 1;
        self.fresh += 1;
        let mark = Page {
            tokens: c.text[..end].to_vec(),
            page: self.fresh,
        };
        self.tree.insert(
            mark,
            c.at,
            &c.text[c.len..end],
            Ghost::assume_new(),
            self.now,
        );
        (c.at, c.len) = (Some(self.fresh), end);
        c.pages.push(self.fresh);
        self.held.insert(self.fresh);
        true
    }

    /// Runs a whole text, which nobody reads afterwards.
    fn run(&mut self, text: Vec<u8>) {
        let mut c = self.begin(text);
        while self.step(&mut c) {}
        self.held.clear();
    }

    /// Time of last use and page of each evictable mark with none after it, in the order of the
    /// marks' numbers.
    fn leaves(&self) -> Vec<(u64, u32)> {
        let one = |n| Some((self.tree.nodes.end_used(n)?, self.tree.nodes.mark(n)?.page));
        (0..self.tree.nodes.numbers())
            .filter_map(one)
            .filter(|(_, p)| !self.held.contains(p))
            .collect()
    }

    /// Evicts one page and returns it with its time of last use.
    fn evict(&mut self) -> Option<(u64, u32)> {
        let leaves = self.leaves();
        self.walks += usize::from(self.tree.next_end().is_none_or(|p| self.held.contains(&p)));
        let ok = self.tree.take_oldest(|p| !self.held.contains(&p));
        let gone: Vec<u32> = std::iter::from_fn(|| self.tree.take_away())
            .map(|m| m.page)
            .collect();
        assert_eq!(
            (ok, gone.len()),
            (!leaves.is_empty(), usize::from(ok)),
            "a page goes if one may, and one alone"
        );
        leaves.into_iter().find(|(_, p)| gone.contains(p))
    }
}

/// `pages` pages of few different tokens, so that many texts begin alike.
fn alike(r: &mut Rng, pages: usize) -> Vec<u8> {
    (0..pages)
        .flat_map(|_| [u8::from(r.below(4) == 0), 0])
        .collect()
}

/// For random texts, with some pages held, the pages are evicted in the order that a fresh walk for
/// each page gives.
#[test]
fn the_pages_go_in_the_order_of_a_walk_for_each() {
    let (mut gone, mut walks) = (0, 0);
    for seed in 0..200 {
        let (mut r, mut c) = (Rng(seed), Cache::new());
        for _ in 0..40 {
            let pages = 1 + r.below(14);
            let text = alike(&mut r, pages);
            c.run(text);
        }
        for _ in 0..r.below(4) {
            let pages = 1 + r.below(8);
            let text = alike(&mut r, pages);
            c.begin(text);
        }
        while let Some(want) = c.leaves().into_iter().min_by_key(|(used, _)| *used) {
            assert_eq!(c.evict(), Some(want), "seed {seed}");
            gone += 1;
        }
        assert_eq!(c.evict(), None);
        walks += c.walks;
    }
    assert!(walks * 2 < gone, "{walks} walks for {gone} pages");
}

/// All marks are walked once for each text, however long it is: 60 texts of 58 pages each, after 3
/// pages that all share.
#[test]
fn one_walk_a_text() {
    let mut c = Cache::new();
    for i in 0..60 {
        c.run(
            [[9, 9]; 3]
                .into_iter()
                .chain([[i, 1]; 58])
                .flatten()
                .collect(),
        );
    }
    for _ in 0..60 * 58 + 3 {
        assert!(c.evict().is_some());
    }
    assert_eq!(c.walks, 60);
    assert_eq!(c.evict(), None);
}

/// Requests arrive, run and end between evictions. The page evicted is either the least recently
/// used one or the page before the one evicted last. In the second case, no older page could have
/// gone when the least recently used page of all was last evicted: each one that can go now was
/// held then, or had others after it. It was released since, and waits until the text being evicted
/// is gone.
#[test]
fn a_page_goes_that_is_the_oldest_or_the_next_of_its_text() {
    let mut others = 0;
    for seed in 0..100 {
        let (mut r, mut c, mut chats) = (Rng(seed), Cache::new(), Vec::<Chat>::new());
        let (mut next, mut there) = (None, BTreeSet::new());
        for _ in 0..1500 {
            match r.below(8) {
                0 if chats.len() < 6 => {
                    let pages = 1 + r.below(14);
                    let text = alike(&mut r, pages);
                    chats.push(c.begin(text));
                }
                1 if !chats.is_empty() => {
                    let _ended = chats.swap_remove(r.below(chats.len() as u64));
                    c.held = chats.iter().flat_map(|x| x.pages.iter().copied()).collect();
                }
                2..=5 if !chats.is_empty() => {
                    let n = r.below(chats.len() as u64);
                    let _more = c.step(&mut chats[n]);
                }
                _ => {
                    let leaves = c.leaves();
                    let oldest = leaves.iter().map(|(used, _)| *used).min();
                    let before: BTreeMap<u32, _> = leaves
                        .iter()
                        .map(|(_, p)| (*p, c.tree.nodes.before(*p as usize)))
                        .collect();
                    let went = c.evict();
                    if went.map(|(used, _)| used) == oldest {
                        there = leaves.iter().map(|(_, p)| *p).collect();
                    } else {
                        let (used, page) = went.expect("one may go");
                        assert_eq!(
                            next,
                            Some(page as usize),
                            "seed {seed}: neither the oldest nor the next of its text"
                        );
                        let older: Vec<_> = leaves
                            .iter()
                            .filter(|(u, p)| *u < used && there.contains(p))
                            .collect();
                        assert!(
                            older.is_empty(),
                            "seed {seed}: {older:?} could have gone before {page}"
                        );
                        others += 1;
                    }
                    next = went.and_then(|(_, p)| before[&p]);
                }
            }
        }
    }
    assert!(others > 0, "no leaf was let go in the middle of a text");
}

/// A text that is asked for again while it is being evicted gets a new time: the rest of it stays,
/// and an older text goes first.
#[test]
fn a_text_that_is_used_again_stays() {
    let mut c = Cache::new();
    c.run([[1, 1]; 8].concat());
    c.run([[2, 2]; 8].concat());
    let first: Vec<u32> = (0..3).filter_map(|_| c.evict()).map(|(_, p)| p).collect();
    assert_eq!(first, [8, 7, 6]);
    c.begin([[1, 1]; 8].concat());
    c.held.clear();
    let rest: Vec<u32> = (0..13).filter_map(|_| c.evict()).map(|(_, p)| p).collect();
    assert_eq!(rest, [16, 15, 14, 13, 12, 11, 10, 9, 5, 4, 3, 2, 1]);
    assert_eq!(c.evict(), None);
}

/// A last page that is removed by its number, as a redundant copy is, does not decide which text is
/// evicted next: the oldest text is, and not the rest of the younger one.
#[test]
fn an_end_taken_by_its_number_does_not_send_its_text_after_it() {
    let mut c = Cache::new();
    c.run([[1, 1]; 3].concat());
    c.run([[2, 2]; 3].concat());
    assert!(c.tree.remove_leaf_mark(6));
    assert_eq!(std::iter::from_fn(|| c.tree.take_away()).count(), 1);
    let rest: Vec<u32> = (0..5).filter_map(|_| c.evict()).map(|(_, p)| p).collect();
    assert_eq!((rest, c.walks), (vec![3, 2, 1, 5, 4], 2));
}

/// A withdrawal removes the mark that is remembered as next, and a new page then gets its number,
/// at the very time of the page evicted last. An older page is still evicted before it.
#[test]
fn a_new_page_with_the_remembered_number_does_not_go_first() {
    let mut c = Cache::new();
    c.run([[1, 1]; 1].concat());
    c.run([[2, 2]; 3].concat());
    // The older text is held while the last page of the younger one is evicted.
    c.held = BTreeSet::from([1]);
    assert_eq!(c.evict().map(|(_, p)| p), Some(4));
    let (number, then) = c.tree.next.expect("the mark before it");
    c.tree.take_named(&[3]);
    let gone: Vec<u32> = std::iter::from_fn(|| c.tree.take_away())
        .map(|m| m.page)
        .collect();
    assert_eq!((gone, number), (vec![3], 3));
    (c.now, c.fresh) = (then - 2, 2);
    c.run([[3, 3]; 1].concat());
    assert_eq!(
        (
            c.tree.nodes.end_used(3),
            c.tree.nodes.mark(3).map(|m| m.page)
        ),
        (Some(then), Some(3)),
        "the case is made"
    );
    let rest: Vec<u32> = (0..3).filter_map(|_| c.evict()).map(|(_, p)| p).collect();
    assert_eq!(rest[0], 1, "the oldest first: {rest:?}");
}

/// **Two requests that read the same beginning at the same time both keep all of their pages.**
/// Each finds its whole text again on its own pages, though the first four pages have the same
/// tokens. A third request with those tokens continues from one of the two.
#[test]
fn equal_beginnings_that_are_read_at_once_are_both_kept() {
    let mut c = Cache::new();
    let text = |own: u8| {
        [[7, 7]; 4]
            .into_iter()
            .chain([[own, 1]; 5])
            .flatten()
            .collect::<Vec<u8>>()
    };
    let (mut a, mut b) = (c.begin(text(1)), c.begin(text(2)));
    assert_eq!((a.at, b.at), (None, None), "neither finds anything");
    // They run in turns, so each page of the beginning is there already when the other request's
    // copy comes.
    while c.step(&mut a) | c.step(&mut b) {}
    c.held.clear();
    for x in [&a, &b] {
        let again = c.begin(x.text.clone());
        let mut own = x.pages.clone();
        own.reverse();
        assert_eq!(
            (again.len, &again.pages),
            (x.text.len(), &own),
            "the whole text, on the pages that it went in with"
        );
    }
    let third = c.begin(text(3));
    assert_eq!(third.len, 4 * PAGE);
    assert!([a.at, b.at].iter().flatten().any(|n| c
        .tree
        .path(*n)
        .iter()
        .any(|m| Some(m.page) == third.at)));
    // A withdrawal of one leaves the other whole.
    c.tree.take_named(&a.pages[..1]);
    assert_eq!(std::iter::from_fn(|| c.tree.take_away()).count(), 9);
    assert_eq!(c.begin(b.text.clone()).len, b.text.len());
    assert_eq!(
        c.begin(a.text.clone()).len,
        4 * PAGE,
        "its tokens are found on the other's way"
    );
}
