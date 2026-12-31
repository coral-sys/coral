//! **Words that keep all facts of a contract at once**, looked for. A search, no proof: a yes shows
//! words, and a no is said only where it is shown.
//!
//! *How words are found.* Each word starts at the least value of its kind and is raised only as far
//! as a fact asks. A fact with guards is also kept where a raised word makes a guard false. A word
//! whose reason is gone, as one that was raised for a list that was longer then, is taken back.
//! Where a fact cannot be kept behind a choice, the next way to choose is tried ([`WAYS`]).
//!
//! *When no words are there.* If nothing was chosen, the first fact that cannot be kept says it.
//! Behind a choice, facts without a guard say it that form a ring which asks a word to be more than
//! itself.
//!
//! *Boxes of millions.* The points of a fact's box are not gone through one by one: its guards say
//! from where to where each coordinate may go ([`Words::walk`]).
use coral_plan_ir::data::*;
use coral_spec::model::value::WordKindData;
use std::collections::{HashMap, HashSet};

/// The width of a word of kind `k`, and the least and the most that the search lets it be.
pub fn kind_of(k: WordKindData) -> (i64, i64, i64) {
    match k {
        WordKindData::U8 => (1, 0, 255),
        WordKindData::U32 => (4, 0, i64::from(u32::MAX)),
        WordKindData::I32 => (4, i64::from(i32::MIN), i64::from(i32::MAX)),
        WordKindData::U64 => (8, 0, i64::MAX / 4),
        WordKindData::I64 => (8, i64::MIN / 4, i64::MAX / 4),
    }
}

/// Why no words were found.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Why {
    /// No words keep the facts.
    Never(String),
    /// The program does not know.
    Unknown(String),
}

pub fn linear(l: &LinearData, p: &[i64], pt: &[i64]) -> i64 {
    let mut s = l.constant;
    for (k, v) in &l.terms {
        s += k * match v {
            VarData::Dim(d) => pt[*d as usize],
            VarData::Param(x) => p[x.0 as usize],
            VarData::ItemDiv(m) => pt[0].div_euclid(*m as i64),
            VarData::ItemMod(m) => pt[0].rem_euclid(*m as i64),
        };
    }
    for (d, x) in &l.stride_terms {
        s += pt[*d as usize] * p[*x as usize];
    }
    s
}

/// A linear term with the launch's numbers put in.
#[derive(Clone, Debug)]
pub struct Lin {
    constant: i64,
    /// The factor of each coordinate.
    by: Vec<i64>,
    /// Factor, divisor and whether the rest is meant, of coordinate 0.
    parts: Vec<(i64, i64, bool)>,
}
impl Lin {
    fn of(l: &LinearData, p: &[i64], rank: usize) -> Self {
        let mut out = Lin {
            constant: l.constant,
            by: vec![0; rank],
            parts: vec![],
        };
        for (k, v) in &l.terms {
            match v {
                VarData::Dim(d) => out.by[*d as usize] += k,
                VarData::Param(x) => out.constant += k * p[x.0 as usize],
                VarData::ItemDiv(m) => out.parts.push((*k, *m as i64, false)),
                VarData::ItemMod(m) => out.parts.push((*k, *m as i64, true)),
            }
        }
        for (d, x) in &l.stride_terms {
            out.by[*d as usize] += p[*x as usize];
        }
        out
    }
    fn at(&self, pt: &[i64]) -> i64 {
        let part = |x: &(i64, i64, bool)| {
            x.0 * if x.2 {
                pt[0].rem_euclid(x.1)
            } else {
                pt[0].div_euclid(x.1)
            }
        };
        self.constant
            + self.by.iter().zip(pt).map(|(k, x)| k * x).sum::<i64>()
            + self.parts.iter().map(part).sum::<i64>()
    }
    /// Whether its value is known where the coordinates `fixed` are.
    fn known(&self, fixed: &[bool]) -> bool {
        self.by.iter().zip(fixed).all(|(k, f)| *k == 0 || *f) && (self.parts.is_empty() || fixed[0])
    }
}

/// A term with words, each by its factor, the number of its store and its place there.
#[derive(Clone, Debug)]
pub struct Term {
    linear: Lin,
    words: Vec<(i64, usize, Lin)>,
}

/// A box with its guards: the points at which all guards hold.
pub struct Region {
    bounds: Vec<Lin>,
    pub guards: Vec<Term>,
}

/// How far a walk is: the coordinates, 0 where one is open, which of them are fixed, the steps that
/// it may still take, and who is given each point.
struct Going<'f> {
    pt: Vec<i64>,
    fixed: Vec<bool>,
    left: usize,
    f: &'f mut dyn FnMut(&[i64]),
}

/// The words of one buffer and one kind.
pub struct Store {
    buffer: u64,
    width: i64,
    least: i64,
    most: i64,
    of: Vec<i64>,
    /// The most that a fact about one word alone lets it be.
    bound: Vec<i64>,
}

/// Some bytes of some buffers.
#[derive(Default)]
struct Bytes(HashMap<u64, Vec<bool>>);
impl Bytes {
    fn add(&mut self, buffer: u64, at: i64, width: i64) {
        let of = self.0.entry(buffer).or_default();
        let (at, end) = (
            usize::try_from(at).expect("a write in front of its buffer"),
            usize::try_from(at + width).expect("its end"),
        );
        if of.len() < end {
            of.resize(end, false);
        }
        of[at..end].fill(true);
    }
    /// Whether every byte of word `k` of `s` is among them.
    fn has(&self, s: &Store, k: usize) -> bool {
        let n = usize::try_from(s.width).expect("a width");
        self.0
            .get(&s.buffer)
            .and_then(|b| b.get(k * n..(k + 1) * n))
            .is_some_and(|b| b.iter().all(|x| *x))
    }
}

/// One way to choose. A search that ends without an answer in one of them is tried in the next.
#[derive(Clone, Copy, Debug, Default)]
pub struct Way {
    /// The points at which a fact is false are taken as the walk gives them, and not in the order
    /// of their coordinates.
    as_walked: bool,
    /// Of the guards that a raised word may make false the last one is taken first.
    last_guard: bool,
}
const WAYS: [Way; 4] = [
    Way {
        as_walked: false,
        last_guard: false,
    },
    Way {
        as_walked: false,
        last_guard: true,
    },
    Way {
        as_walked: true,
        last_guard: false,
    },
    Way {
        as_walked: true,
        last_guard: true,
    },
];

/// A word: its store and its place there.
type Key = (usize, usize);

/// The words that a contract's facts speak of, at the numbers `p`.
pub struct Words<'a> {
    p: &'a [i64],
    pub stores: Vec<Store>,
    /// The bytes that may change, by buffer; `None`: all.
    free: Option<Bytes>,
    /// Raising one word or another would have done, or a guard read a word that may change.
    pub chose: bool,
    /// Which of several words is raised, where there is a choice.
    way: Way,
    /// By word, the fact and the point that raised it, where that fact has a guard over words that
    /// may change: when the guard is false later, nobody asks for the word any more.
    reason: HashMap<Key, (usize, Point)>,
    /// How often a word was taken back.
    back: HashMap<Key, u8>,
    /// Whose raising this is, and whether its guards may change.
    by: (usize, Point, bool),
}

impl<'a> Words<'a> {
    /// No word is known yet, and every one may be raised.
    pub fn at(p: &'a [i64], way: Way) -> Self {
        Words {
            p,
            stores: vec![],
            free: None,
            chose: false,
            way,
            reason: HashMap::new(),
            back: HashMap::new(),
            by: Default::default(),
        }
    }

    fn store(&mut self, w: &WordData) -> usize {
        let (width, least, most) = kind_of(w.kind);
        let same = |s: &Store| (s.buffer, s.width, s.least) == (w.buffer.0, width, least);
        self.stores.iter().position(same).unwrap_or_else(|| {
            self.stores.push(Store {
                buffer: w.buffer.0,
                width,
                least,
                most,
                of: vec![],
                bound: vec![],
            });
            self.stores.len() - 1
        })
    }
    pub fn term(&mut self, a: &AffineData, rank: usize) -> Term {
        let words = a
            .words
            .iter()
            .map(|(c, w)| (*c, self.store(w), Lin::of(&w.index, self.p, rank)))
            .collect();
        Term {
            linear: Lin::of(&a.linear, self.p, rank),
            words,
        }
    }
    pub fn region(&mut self, bounds: &[LinearData], guards: &[AffineData]) -> Region {
        let rank = bounds.len();
        Region {
            bounds: bounds.iter().map(|b| Lin::of(b, self.p, rank)).collect(),
            guards: guards.iter().map(|g| self.term(g, rank)).collect(),
        }
    }
    fn get(&self, (s, k): Key) -> i64 {
        self.stores[s]
            .of
            .get(k)
            .copied()
            .unwrap_or(self.stores[s].least)
    }
    pub fn set(&mut self, (s, k): Key, x: i64) {
        let s = &mut self.stores[s];
        if s.of.len() <= k {
            s.of.resize(k + 1, s.least);
        }
        s.of[k] = x;
    }
    fn most(&self, (s, k): Key) -> i64 {
        let s = &self.stores[s];
        s.bound.get(k).map_or(s.most, |b| s.most.min(*b))
    }
    fn key(s: usize, l: &Lin, pt: &[i64]) -> Key {
        (
            s,
            usize::try_from(l.at(pt)).expect("a word in front of its buffer"),
        )
    }
    fn may(&self, (s, k): Key) -> bool {
        self.free.as_ref().is_none_or(|f| f.has(&self.stores[s], k))
    }
    pub fn value(&self, t: &Term, pt: &[i64]) -> i64 {
        t.linear.at(pt)
            + t.words
                .iter()
                .map(|(c, s, l)| c * self.get(Self::key(*s, l, pt)))
                .sum::<i64>()
    }

    /// **Each point of `r`, once**: `f` is given it. The coordinates are not gone through one by
    /// one: where the words of a guard are known, the guard says from where to where each
    /// coordinate that is still open may go, and the one with the fewest values left is next. Two
    /// guards that make a sum of coordinates one number leave one value of a box of thousands.
    pub fn walk(&self, r: &Region, f: &mut dyn FnMut(&[i64])) -> Result<(), Why> {
        let n = r.bounds.len();
        // A bound that hangs on a coordinate takes the coordinates in their order.
        let plain = r
            .bounds
            .iter()
            .all(|b| b.by.iter().all(|k| *k == 0) && b.parts.is_empty());
        self.node(
            r,
            plain,
            None,
            &mut Going {
                pt: vec![0; n],
                fixed: vec![false; n],
                left: MOST_NODES,
                f,
            },
        )
        .map(|_| ())
    }

    fn node(
        &self,
        r: &Region,
        plain: bool,
        strongest: Option<&Term>,
        at: &mut Going<'_>,
    ) -> Result<bool, Why> {
        if at.left == 0 {
            return Err(Why::Unknown("too many points".into()));
        }
        at.left -= 1;
        let n = at.pt.len();
        // From where to where each open coordinate may go.
        let mut range: Vec<(i64, i64)> = vec![(0, 0); n];
        for i in 0..n {
            if !at.fixed[i] {
                let b = &r.bounds[i];
                range[i] = (
                    0,
                    if b.known(&at.fixed) {
                        b.at(&at.pt) - 1
                    } else {
                        i64::MAX / 1_000_000
                    },
                );
                if range[i].1 < 0 {
                    return Ok(false);
                }
            }
        }
        for g in &r.guards {
            if !g.words.iter().all(|w| w.2.known(&at.fixed))
                || !(g.linear.parts.is_empty() || n == 0 || at.fixed[0])
            {
                continue;
            }
            // Open coordinates are 0 in `pt`, so this is what is known.
            let known = self.value(g, &at.pt);
            let best = |i: usize, range: &[(i64, i64)]| {
                (g.linear.by[i] * range[i].0).max(g.linear.by[i] * range[i].1)
            };
            let all: i64 = known
                + (0..n)
                    .filter(|i| !at.fixed[*i])
                    .map(|i| best(i, &range))
                    .sum::<i64>();
            if all < 0 {
                return Ok(false);
            }
            for i in 0..n {
                let k = g.linear.by[i];
                if at.fixed[i] || k == 0 {
                    continue;
                }
                // k * x + rest >= 0, where the others help as much as they can.
                let rest = all - best(i, &range);
                if k > 0 {
                    range[i].0 = range[i]
                        .0
                        .max((-rest).div_euclid(k) + i64::from((-rest).rem_euclid(k) != 0));
                } else {
                    range[i].1 = range[i].1.min(rest.div_euclid(-k));
                }
            }
        }
        let open = (0..n).filter(|i| !at.fixed[*i]);
        // A coordinate with one value left costs nothing; then one by which a word of a guard is
        // found, for that guard says more of the others; then the one with the fewest values.
        let finds = |i: usize| {
            r.guards
                .iter()
                .flat_map(|g| &g.words)
                .any(|w| w.2.by[i] != 0 || (i == 0 && !w.2.parts.is_empty()))
        };
        let next = if plain {
            open.min_by_key(|i| {
                let left = range[*i].1 - range[*i].0;
                (left > 0 && !finds(*i), left)
            })
        } else {
            open.min()
        };
        let Some(i) = next else {
            (at.f)(&at.pt);
            return Ok(true);
        };
        at.fixed[i] = true;
        let mut any = false;
        // Of the points that differ in a coordinate by which no word of the term is found, the one
        // at which the term is least says it for all of them.
        let one = strongest.filter(|t| {
            !t.words
                .iter()
                .any(|w| w.2.by[i] != 0 || (i == 0 && !w.2.parts.is_empty()))
        });
        let (from, to) = range[i];
        for k in 0..=(to - from) {
            at.pt[i] = if one.is_some_and(|t| t.linear.by[i] < 0) {
                to - k
            } else {
                from + k
            };
            any |= self.node(r, plain, strongest, at)?;
            if any && one.is_some() {
                break;
            }
        }
        at.pt[i] = 0;
        at.fixed[i] = false;
        Ok(any)
    }

    /// **Points at which `t` is less than 0 and every guard of `r` holds: none only if there is
    /// none.** Of many that ask the same words for more the strongest is given: whoever raises the
    /// words asks again.
    pub fn false_at(&self, r: &Region, t: &Term) -> Result<Vec<Point>, Why> {
        let not = Term {
            linear: Lin {
                constant: -1 - t.linear.constant,
                by: t.linear.by.iter().map(|k| -k).collect(),
                parts: t.linear.parts.iter().map(|x| (-x.0, x.1, x.2)).collect(),
            },
            words: t
                .words
                .iter()
                .map(|(c, s, l)| (-c, *s, l.clone()))
                .collect(),
        };
        let wrong = Region {
            bounds: r.bounds.clone(),
            guards: r.guards.iter().cloned().chain([not]).collect(),
        };
        let plain = r
            .bounds
            .iter()
            .all(|b| b.by.iter().all(|k| *k == 0) && b.parts.is_empty());
        let (n, mut out) = (r.bounds.len(), vec![]);
        self.node(
            &wrong,
            plain,
            Some(t),
            &mut Going {
                pt: vec![0; n],
                fixed: vec![false; n],
                left: MOST_NODES,
                f: &mut |pt| out.push(packed(pt)),
            },
        )?;
        Ok(out)
    }

    /// Whether `r` has so few points that all of them may be looked at.
    fn is_small(r: &Region) -> bool {
        r.bounds
            .iter()
            .all(|b| b.by.iter().all(|k| *k == 0) && b.parts.is_empty())
            && r.bounds
                .iter()
                .try_fold(1_i64, |all, b| all.checked_mul(b.constant.max(0)))
                .is_some_and(|n| n <= FEW)
    }

    /// The word `k` becomes `x`, by whoever `by` names.
    fn raised(&mut self, k: Key, x: i64) {
        self.set(k, x);
        if self.by.2 {
            self.reason.insert(k, (self.by.0, self.by.1));
        } else {
            self.reason.remove(&k);
        }
    }

    /// **Takes back each word whose reason is gone**: with the least number in its place the fact
    /// that raised it holds at its point. Whether there was one.
    fn take_back(&mut self, facts: &[Fact]) -> bool {
        let all: Vec<(Key, usize, Point)> = self
            .reason
            .iter()
            .map(|(k, (n, pt))| (*k, *n, *pt))
            .collect();
        let mut some = false;
        for (k, n, pt) in all {
            let Fact::Holds(r, t) = &facts[n] else {
                continue;
            };
            let pt: Vec<i64> = pt[..r.bounds.len()].iter().map(|x| i64::from(*x)).collect();
            let is = self.get(k);
            self.set(k, self.stores[k.0].least);
            let asked = r.guards.iter().all(|g| self.value(g, &pt) >= 0) && self.value(t, &pt) < 0;
            let times = self.back.entry(k).or_default();
            if asked || *times >= 20 {
                self.set(k, is);
            } else {
                *times += 1;
                self.reason.remove(&k);
                some = true;
            }
        }
        some
    }

    /// Raises a word of `a` until it is at least `want`. `false`: there is none to raise.
    fn raise(&mut self, a: &Term, guards: &[Term], pt: &[i64], want: i64) -> bool {
        let now = self.value(a, pt);
        let up: Vec<(i64, Key)> = a
            .words
            .iter()
            .map(|(c, s, l)| (*c, Self::key(*s, l, pt)))
            .filter(|(c, k)| *c > 0 && self.may(*k))
            .collect();
        if up.len() > 1 {
            self.chose = true;
        }
        let next =
            |w: &Self, c: i64, k: Key| w.get(k).saturating_add((want - now + c - 1).div_euclid(c));
        let fits = up.iter().find(|(c, k)| next(self, *c, *k) <= self.most(*k));
        let any = up
            .iter()
            .find(|(c, k)| next(self, *c, *k) <= self.stores[k.0].most);
        if fits.is_none() {
            // The other way: a guard that a raised word makes false, as "or it is above 2,032".
            let mut order: Vec<&Term> = guards.iter().collect();
            if self.way.last_guard {
                order.reverse();
            }
            for g in order {
                let now = self.value(g, pt);
                for (c, s, l) in &g.words {
                    let key = Self::key(*s, l, pt);
                    let v = self
                        .get(key)
                        .saturating_add((now + 1 - c - 1).div_euclid(-c));
                    if *c < 0 && self.may(key) && v <= self.most(key) {
                        self.chose = true;
                        self.raised(key, v);
                        if self.value(g, pt) < 0 {
                            return true;
                        }
                    }
                }
            }
        }
        if let Some((c, k)) = fits.or(any) {
            let v = next(self, *c, *k);
            self.raised(*k, v);
            return self.value(a, pt) >= want;
        }
        // No word alone is enough: each goes as far as its own bound lets it, one after the other.
        for (c, k) in &up {
            let short = want - self.value(a, pt);
            if short <= 0 {
                break;
            }
            let v = self
                .get(*k)
                .saturating_add((short + c - 1).div_euclid(*c))
                .min(self.most(*k));
            if v > self.get(*k) {
                self.raised(*k, v);
            }
        }
        self.value(a, pt) >= want
    }

    /// The most that each word may be by the facts that name it alone.
    fn bound(&mut self, facts: &[Fact]) -> Result<(), Why> {
        for f in facts {
            if let Fact::Holds(r, t) = f {
                if r.guards.is_empty() && t.words.len() == 1 && t.words[0].0 < 0 {
                    let (c, s, l) = t.words[0].clone();
                    let mut all = vec![];
                    self.walk(r, &mut |pt| {
                        all.push((Self::key(s, &l, pt).1, t.linear.at(pt).div_euclid(-c)))
                    })?;
                    let s = &mut self.stores[s];
                    for (k, most) in all {
                        if s.bound.len() <= k {
                            s.bound.resize(k + 1, i64::MAX);
                        }
                        s.bound[k] = s.bound[k].min(most);
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether a guard of `r` reads a word that may change: then a false fact may also be cured by
    /// a guard that is false.
    fn open_guard(&self, r: &Region) -> bool {
        r.guards.iter().flat_map(|g| &g.words).any(|(_, s, _)| {
            self.free
                .as_ref()
                .is_none_or(|f| f.0.contains_key(&self.stores[*s].buffer))
        })
    }

    /// The points `all` of `r`, one after the other, in the order that is asked.
    fn taken(&self, mut all: Vec<Point>, r: &Region) -> impl Iterator<Item = Vec<i64>> + use<> {
        if !self.way.as_walked {
            all.sort_unstable();
        }
        let n = r.bounds.len();
        all.into_iter()
            .map(move |pt| pt[..n].iter().map(|x| i64::from(*x)).collect())
    }

    /// Raises words until every fact holds.
    pub fn keep(&mut self, facts: &[Fact]) -> Result<(), Why> {
        self.bound(facts)?;
        let start = std::time::Instant::now();
        'round: for round in 0..2_000 {
            if start.elapsed().as_secs() >= 3 * LONG {
                break;
            }
            let mut same = round == 0 || !self.take_back(facts);
            for (n, f) in facts.iter().enumerate() {
                let began = std::time::Instant::now();
                match f {
                    Fact::Holds(r, t) => {
                        self.chose |= self.open_guard(r);
                        // It holds before the next one is looked at: a word that one point raises
                        // may make the next point false, and what stands in between would raise
                        // other words for good.
                        let (open, small) = (self.open_guard(r), Self::is_small(r));
                        for pass in 0..=PASSES {
                            let mut wrong = self.false_at(r, t)?;
                            if wrong.is_empty() {
                                break;
                            }
                            if pass == PASSES || began.elapsed().as_secs() >= LONG {
                                return Err(Why::Unknown(format!("fact {n}: no end")));
                            }
                            same = false;
                            // Of few points each is looked at anew behind the raising of those
                            // before it.
                            if small {
                                wrong.clear();
                                self.walk(r, &mut |pt| wrong.push(packed(pt)))?;
                            }
                            if !self.way.as_walked {
                                wrong.sort_unstable();
                            }
                            for packed in wrong {
                                let pt: Vec<i64> = packed[..r.bounds.len()]
                                    .iter()
                                    .map(|x| i64::from(*x))
                                    .collect();
                                self.by = (n, packed, open);
                                if r.guards.iter().all(|g| self.value(g, &pt) >= 0)
                                    && self.value(t, &pt) < 0
                                    && !self.raise(t, &r.guards, &pt, 0)
                                {
                                    if self.take_back(facts) {
                                        continue 'round;
                                    }
                                    return Err(self.no(facts, n, t, &pt));
                                }
                            }
                        }
                    }
                    Fact::Distinct(r, t) => {
                        self.by = (n, Point::default(), false);
                        self.chose |= self.open_guard(r);
                        let mut all = vec![];
                        self.walk(r, &mut |pt| all.push(packed(pt)))?;
                        let mut seen = HashSet::new();
                        for pt in self.taken(all, r) {
                            let v = self.value(t, &pt);
                            if seen.insert(v) {
                                continue;
                            }
                            same = false;
                            // The next value that nobody has yet: a choice, so a later "no" says
                            // nothing.
                            let mut want = v + 1;
                            while seen.contains(&want) {
                                want += 1;
                            }
                            let free = t
                                .words
                                .iter()
                                .any(|(_, s, l)| self.may(Self::key(*s, l, &pt)));
                            if !self.raise(t, &r.guards, &pt, want) {
                                return Err(if free {
                                    Why::Unknown(format!("fact {n}: values twice"))
                                } else {
                                    Why::Never(format!("fact {n}: one value twice, at {pt:?}"))
                                });
                            }
                            self.chose = true;
                            seen.insert(self.value(t, &pt));
                        }
                    }
                    Fact::Apart((r, t), (q, u)) => {
                        self.by = (n, Point::default(), false);
                        let mut seen = HashSet::new();
                        self.walk(r, &mut |pt| {
                            seen.insert(self.value(t, pt));
                        })?;
                        let mut meet = vec![];
                        self.walk(q, &mut |pt| {
                            if seen.contains(&self.value(u, pt)) {
                                meet.push(packed(pt))
                            }
                        })?;
                        for pt in self.taken(meet, q) {
                            same = false;
                            self.chose = true;
                            let v = self.value(u, &pt);
                            if !self.raise(u, &q.guards, &pt, v + 1) {
                                return Err(Why::Unknown(format!("fact {n}: two sides meet")));
                            }
                        }
                    }
                }
            }
            if same {
                return Ok(());
            }
        }
        Err(Why::Unknown("no end".into()))
    }

    fn no(&self, facts: &[Fact], n: usize, t: &Term, pt: &[i64]) -> Why {
        let words = t.words.iter().map(|(c, s, l)| {
            let k = Self::key(*s, l, pt);
            format!(
                "{c}*[{}@{}]={}{}",
                self.stores[k.0].buffer,
                k.1 as i64 * self.stores[k.0].width,
                self.get(k),
                if self.may(k) { "" } else { " fixed" }
            )
        });
        let text = format!(
            "fact {n} at {pt:?}, numbers {:?}: {} + {}",
            self.p,
            t.linear.at(pt),
            words.collect::<Vec<_>>().join(" + ")
        );
        if !self.chose {
            return Why::Never(text);
        }
        match self.ring(facts) {
            Ok(Some(ring)) => Why::Never(format!(
                "{text}; these facts together ask a word to be more than itself: {ring}"
            )),
            _ => Why::Unknown(format!("a choice before: {text}")),
        }
    }

    /// **Facts without a guard that no words keep, whatever was chosen before**: those that say
    /// `x + d >= y` of two words, or bound one, are the edges of a graph, and a ring of them whose
    /// `d` sum to less than 0 says `x > x`. The facts of such a ring.
    fn ring(&self, facts: &[Fact]) -> Result<Option<String>, Why> {
        // Node 0 is the number 0. An edge (y, x, d, n): y <= x + d, by fact n.
        let mut nodes: HashMap<Key, usize> = HashMap::new();
        let mut edges: Vec<(usize, usize, i64, usize)> = vec![];
        for (n, f) in facts.iter().enumerate() {
            let Fact::Holds(r, t) = f else { continue };
            if !r.guards.is_empty() {
                continue;
            }
            self.walk(r, &mut |pt| {
                let (mut d, mut more, mut less) = (t.linear.at(pt), vec![], vec![]);
                for (c, s, l) in &t.words {
                    let k = Self::key(*s, l, pt);
                    match c {
                        _ if !self.may(k) => d += c * self.get(k),
                        1 => more.push(k),
                        -1 => less.push(k),
                        _ => return,
                    }
                }
                // more + d >= less.
                if more.len() > 1 || less.len() > 1 {
                    return;
                }
                let mut node = |k: Option<&Key>| {
                    k.map_or(0, |k| {
                        let m = nodes.len() + 1;
                        *nodes.entry(*k).or_insert(m)
                    })
                };
                let (x, y) = (node(more.first()), node(less.first()));
                edges.push((y, x, d, n));
            })?;
        }
        let all = nodes.len() + 1;
        let (mut far, mut by) = (vec![0_i64; all], vec![usize::MAX; all]);
        let mut last = None;
        for _ in 0..all {
            last = None;
            for (e, (y, x, d, _)) in edges.iter().enumerate() {
                if far[*x] + d < far[*y] {
                    far[*y] = far[*x] + d;
                    by[*y] = e;
                    last = Some(*y);
                }
            }
            if last.is_none() {
                break;
            }
        }
        let Some(mut at) = last else { return Ok(None) };
        for _ in 0..all {
            at = edges[by[at]].1;
        }
        let (start, mut ring, mut sum) = (at, vec![], 0);
        loop {
            let (_, x, d, n) = edges[by[at]];
            ring.push(n);
            sum += d;
            at = x;
            if at == start {
                break;
            }
        }
        // Looked at once more, by itself: its sum is what says it.
        assert!(sum < 0, "a ring that says nothing");
        ring.sort_unstable();
        ring.dedup();
        Ok(Some(format!("facts {ring:?}, {sum} in all")))
    }
}

/// The most coordinates of a box.
pub const RANK: usize = 10;
/// A point, in few bytes: a fact may be false at millions.
pub type Point = [i32; RANK];

fn packed(pt: &[i64]) -> Point {
    assert!(pt.len() <= RANK, "a box of {} coordinates", pt.len());
    std::array::from_fn(|i| {
        pt.get(i)
            .map_or(0, |x| i32::try_from(*x).expect("a coordinate of 31 bits"))
    })
}

/// So many points of a fact are looked at one after the other; of more only those at which it is
/// false.
const FEW: i64 = 200_000;
/// How often one fact is gone through before it has to hold.
const PASSES: usize = 20_000;
/// So many seconds one fact is raised for in one go.
const LONG: u64 = 20;

/// How many steps one walk may take.
const MOST_NODES: usize = 40_000_000;

/// A fact with the launch's numbers put in.
pub enum Fact {
    Holds(Region, Term),
    Distinct(Region, Term),
    Apart((Region, Term), (Region, Term)),
}

pub fn facts_of(v: &[AssertData], w: &mut Words<'_>) -> Result<Vec<Fact>, Why> {
    let mut one = |bounds: &[LinearData], guards: &[AffineData], t: &AffineData| {
        (w.region(bounds, guards), w.term(t, bounds.len()))
    };
    v.iter()
        .map(|a| match a {
            AssertData::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => {
                let (r, t) = one(bounds, guards, conclusion);
                Ok(Fact::Holds(r, t))
            }
            AssertData::Distinct {
                bounds,
                guards,
                value,
                ..
            } => {
                let (r, t) = one(bounds, guards, value);
                Ok(Fact::Distinct(r, t))
            }
            AssertData::Apart { left, right } => Ok(Fact::Apart(
                one(&left.bounds, &left.guards, &left.value),
                one(&right.bounds, &right.guards, &right.value),
            )),
            AssertData::Stores { .. } => Err(Why::Unknown("a fact about values".into())),
        })
        .collect()
}

/// The bytes that a write through `views` covers, of the buffers `of`.
fn covered(views: &[ViewData], w: &mut Words<'_>, of: &HashSet<u64>) -> Result<Bytes, Why> {
    let mut bytes = Bytes::default();
    for v in views {
        let cells: Vec<(u64, i64, Term)> = v
            .write_units
            .iter()
            .filter(|c| of.contains(&c.buffer.0))
            .map(|c| {
                (
                    c.buffer.0,
                    c.width as i64,
                    w.term(&c.offset, v.bounds.len()),
                )
            })
            .collect();
        if cells.is_empty() {
            continue;
        }
        let r = w.region(&v.bounds, &v.guards);
        w.walk(&r, &mut |pt| {
            for (b, width, t) in &cells {
                bytes.add(*b, w.value(t, pt), *width);
            }
        })?;
    }
    Ok(bytes)
}

/// The buffers of which a fact reads words.
pub fn read_by(v: &[AssertData]) -> HashSet<u64> {
    let mut out = HashSet::new();
    let mut of = |guards: &[AffineData], t: &AffineData| {
        out.extend(
            guards
                .iter()
                .chain([t])
                .flat_map(|a| &a.words)
                .map(|w| w.1.buffer.0),
        )
    };
    for a in v {
        match a {
            AssertData::AllHold {
                guards,
                conclusion: t,
                ..
            }
            | AssertData::Distinct {
                guards, value: t, ..
            } => of(guards, t),
            AssertData::Apart { left, right } => {
                of(&left.guards, &left.value);
                of(&right.guards, &right.value);
            }
            AssertData::Stores { .. } => {}
        }
    }
    out
}

/// What was found of a contract.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Found {
    /// What the contract asks cannot be met at these numbers: no step has them, and nothing is left
    /// there.
    NeverAsked(String),
    Met,
    /// Met, but a fact speaks of a word that an operator's value stands in.
    MetBesideAValue,
    Unknown(String),
    No(String),
}

/// The contract at the numbers `p`.
pub fn at_numbers(k: &ContractData, p: &[i64]) -> Found {
    let mut first = None;
    for way in WAYS {
        match in_way(k, p, way) {
            Found::Unknown(t) => first = first.or(Some(t)),
            found => return found,
        }
    }
    Found::Unknown(first.expect("four ways were tried"))
}

fn in_way(k: &ContractData, p: &[i64], way: Way) -> Found {
    match run(k, p, way) {
        Ok(false) => Found::Met,
        Ok(true) => Found::MetBesideAValue,
        Err((true, Why::Never(t))) => Found::NeverAsked(t),
        Err((false, Why::Never(t))) => Found::No(t),
        Err((asked, Why::Unknown(t))) => {
            Found::Unknown(format!("{}{t}", if asked { "what it asks: " } else { "" }))
        }
    }
}

/// Whether a fact speaks of a value's word; the error says whether it is about what the contract
/// asks.
fn run(k: &ContractData, p: &[i64], way: Way) -> Result<bool, (bool, Why)> {
    let asked = |w| (true, w);
    let left = |j: usize| {
        move |w: Why| {
            (
                false,
                match w {
                    Why::Never(t) => Why::Never(format!("event {j}, {t}")),
                    Why::Unknown(t) => Why::Unknown(format!("event {j}, {t}")),
                },
            )
        }
    };
    let mut w = Words::at(p, way);
    let first = facts_of(&k.events[0].int_pre, &mut w).map_err(asked)?;
    w.keep(&first).map_err(asked)?;
    let outs: Vec<ViewData> = k
        .outputs
        .iter()
        .filter(|o| matches!(o.source, OperandData::Body(_)))
        .map(|o| o.view.clone())
        .collect();
    let mut value = false;
    for (j, e) in k.events.iter().enumerate() {
        let facts = facts_of(&e.int_post, &mut w).map_err(left(j))?;
        let read = read_by(&e.int_post);
        let writable = covered(&e.writes, &mut w, &read).map_err(left(j))?;
        // What the event may write starts again from the least, and what an earlier event's facts
        // let a word be says nothing of it.
        for s in &mut w.stores {
            s.bound.clear();
            for n in 0..s.of.len() {
                if writable.has(s, n) {
                    s.of[n] = s.least;
                }
            }
        }
        w.chose = false;
        w.free = Some(writable);
        w.reason.clear();
        w.back.clear();
        w.keep(&facts).map_err(left(j))?;
        // The words that the facts read where their guards hold, held against the results' bytes.
        let values = covered(&outs, &mut w, &read).map_err(left(j))?;
        if !values.0.is_empty() {
            for f in &facts {
                let sides = match f {
                    Fact::Holds(r, t) | Fact::Distinct(r, t) => vec![(r, t)],
                    Fact::Apart((r, t), (q, u)) => vec![(r, t), (q, u)],
                };
                for (r, t) in sides {
                    let of: Vec<_> = r
                        .guards
                        .iter()
                        .chain([t])
                        .flat_map(|t| &t.words)
                        .filter(|x| values.0.contains_key(&w.stores[x.1].buffer))
                        .collect();
                    if of.is_empty() || value {
                        continue;
                    }
                    w.walk(r, &mut |pt| {
                        value |= of.iter().any(|(_, s, l)| {
                            let (s, k) = Words::key(*s, l, pt);
                            values.has(&w.stores[s], k)
                        });
                    })
                    .map_err(left(j))?;
                }
            }
        }
    }
    Ok(value)
}
