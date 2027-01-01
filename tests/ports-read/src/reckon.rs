//! **Whether the cells of one view lie in those of another, by arithmetic.** A point of the read is
//! proposed for each point of the port, as sums of the port's coordinates, parameters and words of
//! memory (`propose`); then it is checked ([`lies_in`]): the place is the same, term for term,
//! and each bound and each condition of the read follows from the port's own. A proposal that is
//! wrong fails there, so a yes needs no belief in how it was found. A no says nothing.
use coral_plan_ir::data::{AffineData, AssertData, LinearData, VarData, ViewData};
use coral_spec::model::value::WordKindData;
use std::cell::RefCell;
use std::collections::BTreeMap;

/// What a sum is made of.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Atom {
    /// A coordinate of the port.
    Port(u64),
    /// A coordinate of the read.
    Read(u64),
    /// A coordinate of a fact.
    Fact(u64),
    /// A parameter.
    Param(u64),
    /// The item over a number, rounded down, and what is left of it.
    Div(u64),
    /// What is left of the item over a number.
    Mod(u64),
    /// A word of memory: its buffer, its kind, and its index.
    Word(u64, u8, Sum),
}

/// A whole number and so many of each atom, none of them 0.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct Sum {
    constant: i128,
    of: BTreeMap<Atom, i128>,
}

impl Sum {
    /// The whole number `n`.
    pub fn number(n: i128) -> Sum {
        Sum {
            constant: n,
            of: BTreeMap::new(),
        }
    }

    fn add(&mut self, n: i128, a: Atom) {
        let had = self.of.remove(&a).unwrap_or(0) + n;
        if had != 0 {
            self.of.insert(a, had);
        }
    }

    /// `self` and `by` times `other`.
    pub fn plus(&self, by: i128, other: &Sum) -> Sum {
        let mut all = self.clone();
        all.constant += by * other.constant;
        other
            .of
            .iter()
            .for_each(|(a, n)| all.add(by * n, a.clone()));
        all
    }

    /// `self` with `what` in the place of `x`, in the indices of its words too.
    fn with(&self, x: &Atom, what: &Sum) -> Sum {
        let mut all = Sum::number(self.constant);
        for (a, n) in &self.of {
            match a {
                _ if a == x => all = all.plus(*n, what),
                Atom::Word(b, kind, at) => {
                    all.add(*n, Atom::Word(*b, *kind, at.with(x, what)));
                }
                _ => all.add(*n, a.clone()),
            }
        }
        all
    }

    /// Whether the index of a word has `x`.
    fn has_in_a_word(&self, x: &Atom) -> bool {
        self.of.keys().any(|a| match a {
            Atom::Word(_, _, at) => at.of.contains_key(x) || at.has_in_a_word(x),
            _ => false,
        })
    }

    /// Whether a coordinate of the read is left anywhere.
    fn names_the_read(&self) -> bool {
        self.of.keys().any(|a| match a {
            Atom::Read(_) => true,
            Atom::Word(_, _, at) => at.names_the_read(),
            _ => false,
        })
    }
}

/// Coordinate `d` of the port. From [`MADE_UP`] on they are a proposal's own.
pub fn port(d: u64) -> Sum {
    let mut all = Sum::default();
    all.add(1, Atom::Port(d));
    all
}

/// The first coordinate that no port has.
pub const MADE_UP: u64 = 200;

/// Parameter `p`.
pub fn param(p: u64) -> Sum {
    let mut all = Sum::default();
    all.add(1, Atom::Param(p));
    all
}

/// The 32-bit whole number of buffer `b` at `at`.
pub fn word(b: u64, at: Sum) -> Sum {
    let mut all = Sum::default();
    all.add(1, Atom::Word(b, 0, at));
    all
}

/// Whose coordinates a sum has.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Of {
    Port,
    Read,
    Fact,
}

/// `l` as a sum with the coordinates of `whose`. `None`: it has a stride.
fn linear(l: &LinearData, whose: Of) -> Option<Sum> {
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut all = Sum::number(l.constant.into());
    for (n, v) in &l.terms {
        let atom = match v {
            VarData::Dim(d) => match whose {
                Of::Port => Atom::Port(*d),
                Of::Read => Atom::Read(*d),
                Of::Fact => Atom::Fact(*d),
            },
            VarData::Param(p) => Atom::Param(p.0),
            // The item of a read or a fact is no item of the port.
            VarData::ItemDiv(_) | VarData::ItemMod(_) if whose != Of::Port => return None,
            VarData::ItemDiv(m) => Atom::Div(*m),
            VarData::ItemMod(m) => Atom::Mod(*m),
        };
        all.add((*n).into(), atom);
    }
    Some(all)
}

fn affine(a: &AffineData, whose: Of) -> Option<Sum> {
    let mut all = linear(&a.linear, whose)?;
    for (n, w) in &a.words {
        let kind = match w.kind {
            WordKindData::I32 => 0,
            WordKindData::U8 => 1,
            WordKindData::U32 => 2,
            WordKindData::U64 => 3,
            WordKindData::I64 => 4,
        };
        all.add(
            (*n).into(),
            Atom::Word(w.buffer.0, kind, linear(&w.index, whose)?),
        );
    }
    Some(all)
}

/// A view with one cell: its place, and the sums that are 0 or more at each of its points: its
/// conditions, and for each coordinate `x`, `x` and its bound less one less `x`. A coordinate that
/// two conditions fix is gone from all of them.
struct Solved {
    place: Sum,
    width: i128,
    holds: Vec<Sum>,
}

fn solved(v: &ViewData, read: bool) -> Option<Solved> {
    let whose = if read { Of::Read } else { Of::Port };
    let [cell] = &v.cells[..] else { return None };
    let own = |d: usize| match read {
        true => Atom::Read(d as u64),
        false => Atom::Port(d as u64),
    };
    let mut place = affine(&cell.offset, whose)?;
    let mut holds: Vec<Sum> = (v.guards.iter())
        .map(|g| affine(g, whose))
        .collect::<Option<_>>()?;
    let boxed = |holds: &mut Vec<Sum>, gone: &[(Atom, Sum)]| -> Option<()> {
        for (d, b) in v.bounds.iter().enumerate() {
            let mut one = Sum::default();
            one.add(1, own(d));
            let one = gone.iter().fold(one, |s, (x, what)| s.with(x, what));
            holds.push(linear(b, whose)?.plus(-1, &one).plus(1, &Sum::number(-1)));
            holds.push(one);
        }
        Some(())
    };
    // Of the port a coordinate with one place is that place. The read keeps it: the port may have a
    // word there, of which a condition says that it is 0.
    if !read {
        boxed(&mut holds, &[])?;
    }
    let mut gone: Vec<(Atom, Sum)> = vec![];
    // `e` and `-e` are both 0 or more, so it is 0: where one coordinate alone has its sign there,
    // and once, it is the sum of the others.
    while let Some((x, what)) = fixed(&holds, read) {
        place = place.with(&x, &what);
        gone.push((x.clone(), what.clone()));
        holds = holds.iter().map(|h| h.with(&x, &what)).collect();
        holds.retain(|h| !(h.of.is_empty() && h.constant >= 0));
    }
    if read {
        boxed(&mut holds, &gone)?;
    }
    Some(Solved {
        place,
        width: cell.width.into(),
        holds,
    })
}

/// The same with cells of one byte: a coordinate more for the byte of a cell. Where a coordinate of
/// the read goes in steps of a cell and neither a condition nor the index of a word has it, the two
/// are one, of as many bytes. An index would keep the old coordinate, and the two would move apart.
fn by_bytes(mut s: Solved, read: bool) -> Solved {
    let own = |d: u64| if read { Atom::Read(d) } else { Atom::Port(d) };
    let byte = own(MADE_UP - 1);
    let one = |a: &Atom| {
        let mut all = Sum::default();
        all.add(1, a.clone());
        all
    };
    let whole = s.place.of.iter().find(|(a, n)| {
        // Each condition of it alone is that it is above a number or below one.
        let other = |h: &Sum| {
            h.has_in_a_word(a) || h.of.get(*a).is_some_and(|n| h.of.len() > 1 || n.abs() != 1)
        };
        read && matches!(a, Atom::Read(_))
            && **n == s.width
            && !s.place.has_in_a_word(a)
            && !s.holds.iter().any(other)
    });
    let whole = whole.map(|(a, _)| a.clone());
    match whole {
        Some(x) => {
            // `x` from its least number on and below its bound: the bytes of as many cells.
            let from = s.holds.iter().filter(|h| h.of.get(&x) == Some(&1));
            let least = from.map(|h| -h.constant).max();
            let bounds = s.holds.iter().filter(|h| h.of.get(&x) == Some(&-1));
            let most = bounds.map(|h| h.constant + 1).min();
            s.holds.retain(|h| !h.of.contains_key(&x));
            s.place.of.remove(&x);
            s.place.add(1, byte.clone());
            let bytes = most.unwrap_or(0) * s.width;
            s.holds.push(Sum::number(bytes - 1).plus(-1, &one(&byte)));
            let first = Sum::number(-least.unwrap_or(0) * s.width);
            s.holds.push(first.plus(1, &one(&byte)));
        }
        None => {
            s.place.add(1, byte.clone());
            s.holds.push(Sum::number(s.width - 1).plus(-1, &one(&byte)));
        }
    }
    s.holds.push(one(&byte));
    s.width = 1;
    s
}

/// A coordinate that two of the conditions fix, and the sum that it is.
fn fixed(holds: &[Sum], read: bool) -> Option<(Atom, Sum)> {
    for e in holds {
        let turned = Sum::default().plus(-1, e);
        if e.of.is_empty() || !holds.contains(&turned) {
            continue;
        }
        // A page that a list names stays the read's own: the port has it by another word.
        if read && e.of.keys().any(|a| matches!(a, Atom::Word(..))) {
            continue;
        }
        let coordinate = |a: &&Atom| match a {
            Atom::Read(_) => read,
            Atom::Port(_) => !read,
            _ => false,
        };
        let of: Vec<(&Atom, i128)> = (e.of.iter().filter(|(a, _)| coordinate(a)))
            .map(|(a, n)| (a, *n))
            .collect();
        let alone = |x: &&(&Atom, i128)| {
            x.1.abs() == 1 && of.iter().filter(|o| o.1.signum() == x.1.signum()).count() == 1
        };
        // Of two, the one whose partner counts in steps; of one, itself.
        let found = match &of[..] {
            [one] if one.1.abs() == 1 => Some(one),
            _ => of.iter().find(alone),
        };
        if let Some((x, n)) = found {
            let mut rest = e.clone();
            rest.of.remove(x);
            return Some(((*x).clone(), Sum::default().plus(-n, &rest)));
        }
    }
    None
}

/// What each coordinate of the read is, as sums over the port.
type Sent = BTreeMap<Atom, Sum>;

/// A point of the read for each of the port: the words of its place are the same words, which gives
/// the coordinates in their indices; each other coordinate takes the terms that it divides, and the
/// one of the smallest step what is left.
fn propose(v: &Solved, w: &Solved) -> Option<(Sent, i128)> {
    let mut sent = Sent::new();
    let words = |s: &Sum| -> Vec<(Atom, i128)> {
        let word = |a: &Atom| matches!(a, Atom::Word(..));
        let of = s.of.iter().filter(|(a, _)| word(a));
        of.map(|(a, n)| (a.clone(), *n)).collect()
    };
    for (a, n) in words(&w.place) {
        let Atom::Word(b, kind, at) = &a else {
            continue;
        };
        if !at.names_the_read() {
            continue;
        }
        let same = |(x, m): &(Atom, i128)| {
            matches!(x, Atom::Word(c, k, _) if c == b && k == kind) && *m == n
        };
        let (Atom::Word(_, _, own), _) = words(&v.place).into_iter().find(same)? else {
            return None;
        };
        share(at, &own, &mut sent)?;
    }
    let mut place = w.place.clone();
    for (x, what) in &sent {
        place = place.with(x, what);
    }
    // What the coordinates that are left have to make up.
    let mut rest = place.clone();
    rest.of.retain(|a, _| !matches!(a, Atom::Read(_)));
    let left = v.place.plus(-1, &rest);
    let mut steps = Sum::default();
    for (a, n) in place.of.iter().filter(|(a, _)| matches!(a, Atom::Read(_))) {
        steps.add(*n, a.clone());
    }
    let odd = share_rest(&steps, &left, &mut sent, w.width)?;
    Some((sent, odd))
}

/// The coordinates of the read in `at`, so that `at` is `own`.
fn share(at: &Sum, own: &Sum, sent: &mut Sent) -> Option<()> {
    let mut steps = Sum::default();
    let mut rest = Sum::number(at.constant);
    for (a, n) in &at.of {
        match a {
            Atom::Read(_) => steps.add(*n, a.clone()),
            _ => rest.add(*n, a.clone()),
        }
    }
    (share_rest(&steps, &own.plus(-1, &rest), sent, 1)? == 0).then_some(())
}

/// Gives each coordinate of `steps` the terms of `left` whose number its step divides, the largest
/// step that does, and the constant to the smallest. What is left over of that, below `width`.
fn share_rest(steps: &Sum, left: &Sum, sent: &mut Sent, width: i128) -> Option<i128> {
    let mut by: Vec<(i128, Atom)> = steps.of.iter().map(|(a, n)| (*n, a.clone())).collect();
    by.sort_by_key(|(n, _)| -n);
    if by.iter().any(|(n, _)| *n <= 0) {
        return None;
    }
    let mut all: Vec<Sum> = by.iter().map(|_| Sum::default()).collect();
    for (a, n) in &left.of {
        let at = by.iter().position(|(c, _)| n % c == 0)?;
        all[at].add(n / by[at].0, a.clone());
    }
    let odd = match by.last() {
        Some((c, _)) => {
            let last = all.last_mut().expect("as many as steps");
            last.constant += left.constant.div_euclid(*c);
            left.constant.rem_euclid(*c)
        }
        None => left.constant,
    };
    for ((_, x), what) in by.into_iter().zip(all) {
        sent.insert(x, what);
    }
    (0..width).contains(&odd).then_some(odd)
}

/// The most that each coordinate of the port can be, where its bound is a number at every parameter
/// in `ps`.
fn tops(holds: &[Sum], ps: &[(i64, i64)]) -> BTreeMap<Atom, i128> {
    let mut all = BTreeMap::new();
    for h in holds {
        let (mut x, mut most) = (None, Some(h.constant));
        for (a, n) in &h.of {
            match a {
                Atom::Port(_) if *n == -1 && x.is_none() => x = Some(a.clone()),
                Atom::Param(p) => {
                    let top = ps
                        .get(*p as usize)
                        .map(|(lo, hi)| (n * i128::from(*lo)).max(n * i128::from(*hi)));
                    most = most.zip(top).map(|(a, b)| a + b);
                }
                _ => most = None,
            }
        }
        if let (Some(x), Some(most)) = (x, most) {
            let had = all.entry(x).or_insert(most);
            *had = most.min(*had);
        }
    }
    all
}

/// What is known where a sum is asked: the sums that are 0 or more, the parameters' ranges, and the
/// most of each coordinate.
struct Known<'a> {
    holds: &'a [Sum],
    ps: &'a [(i64, i64)],
    tops: BTreeMap<Atom, i128>,
    /// The sums that were not shown, and how many steps were looked for.
    failed: RefCell<BTreeMap<Sum, usize>>,
}

impl<'a> Known<'a> {
    fn of(holds: &'a [Sum], ps: &'a [(i64, i64)]) -> Known<'a> {
        Known {
            holds,
            ps,
            tops: tops(holds, ps),
            failed: RefCell::default(),
        }
    }
}

/// Whether `e` is 0 or more wherever all of `known` is: `e` less some of the sums that are, has no
/// word left and nothing that can make it less than 0.
fn follows(e: &Sum, known: &Known<'_>, depth: usize) -> bool {
    // The same sum comes again, by the same steps in another order.
    if known.failed.borrow().get(e).is_some_and(|d| *d >= depth) {
        return false;
    }
    let least = |(a, n): (&Atom, &i128)| match a {
        Atom::Param(p) => {
            let (lo, hi) = known.ps.get(*p as usize)?;
            Some((n * i128::from(*lo)).min(n * i128::from(*hi)))
        }
        // Coordinates and the item's parts are 0 or more.
        Atom::Port(_) | Atom::Div(_) | Atom::Mod(_) if *n >= 0 => Some(0),
        Atom::Port(_) => known.tops.get(a).map(|top| n * top),
        _ => None,
    };
    let sum: Option<i128> = e.of.iter().map(least).sum();
    if let Some(sum) = sum {
        if sum + e.constant >= 0 {
            return true;
        }
        // Or one that says more of an atom than that it is 0 or more, taken away as it stands.
        let more = known.holds.iter().filter(|h| h.constant < 0);
        let mut left = more.filter_map(|h| {
            let same = |(a, m): (&Atom, &i128)| {
                let n = e.of.get(a).filter(|n| **n > 0 && *m > 0)?;
                Some((n / m).max(1))
            };
            let left = e.plus(-h.of.iter().find_map(same)?, h);
            let sum: Option<i128> = left.of.iter().map(least).sum();
            Some(sum? + left.constant)
        });
        if left.any(|s| s >= 0) {
            return true;
        }
    }
    if depth == 0 {
        return false;
    }
    // One, as often as it takes away the first atom that stands in the way, or some of what is
    // below 0.
    let bad = e.of.iter().find(|x| least((x.0, x.1)).is_none());
    let times = |h: &Sum| match bad {
        Some((a, n)) => {
            let m = h.of.get(a)?;
            (n % m == 0 && n / m >= 1).then(|| n / m)
        }
        None => (h.of.iter())
            .filter(|(_, m)| **m < 0)
            .filter_map(|(a, m)| e.of.get(a).filter(|n| **n < 0).map(|n| (n / m).max(1)))
            .next(),
    };
    let shown = (known.holds.iter().filter_map(|h| Some((times(h)?, h))))
        .any(|(n, h)| follows(&e.plus(-n, h), known, depth - 1));
    if !shown {
        known.failed.borrow_mut().insert(e.clone(), depth);
    }
    shown
}

/// What is not shown of this: that each point of `v`, at the point of `w` that `sent` makes of it,
/// has its cell there, `odd` bytes behind the other's first, and keeps the bounds and the
/// conditions of `w`.
fn missing_there(
    ps: &[(i64, i64)],
    v: &Solved,
    w: &Solved,
    (sent, odd): &(Sent, i128),
) -> Option<String> {
    // A coordinate that nothing names is 0.
    let at = |s: &Sum| {
        let s = sent.iter().fold(s.clone(), |s, (x, what)| s.with(x, what));
        let left: Vec<Atom> = (s.of.keys().filter(|a| matches!(a, Atom::Read(_))))
            .cloned()
            .collect();
        left.iter().fold(s, |s, x| s.with(x, &Sum::default()))
    };
    let known = Known::of(&v.holds, ps);
    let place = at(&w.place).plus(1, &Sum::number(*odd));
    if place != v.place || *odd < 0 || odd + v.width > w.width {
        return Some(format!("the place is {place:?} and not {:?}", v.place));
    }
    let asked = |h: &Sum| h.names_the_read() || !follows(h, &known, 5);
    let not = (w.holds.iter().map(at)).find(asked);
    not.map(|h| format!("not shown to be 0 or more: {h:?}"))
}

fn holds_there(ps: &[(i64, i64)], v: &Solved, w: &Solved, sent: &(Sent, i128)) -> bool {
    missing_there(ps, v, w, sent).is_none()
}

/// **Whether each cell of `v` is one of `w`**, for parameters in the ranges `ps`, whatever the
/// memory holds. Each view has one cell.
pub fn lies_in(ps: &[(i64, i64)], v: &ViewData, w: &ViewData) -> bool {
    let (Some(v), Some(w)) = (solved(v, false), solved(w, true)) else {
        return false;
    };
    let inside =
        |v: &Solved, w: &Solved| propose(v, w).is_some_and(|sent| holds_there(ps, v, w, &sent));
    inside(&v, &w) || inside(&by_bytes(v, false), &by_bytes(w, true))
}

/// A fact of a contract: where each of `bounds` is over its coordinate and each of `guards` is 0 or
/// more, `conclusion` is.
#[derive(Clone, PartialEq, Eq)]
pub struct Fact {
    /// The bound of each coordinate.
    pub bounds: Vec<Sum>,
    /// What is 0 or more where it holds.
    pub guards: Vec<Sum>,
    /// What it concludes is 0 or more.
    pub conclusion: Sum,
}

impl Fact {
    /// `None`: it says something else, or is no sum.
    pub fn of(a: &AssertData) -> Option<Fact> {
        let AssertData::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } = a
        else {
            return None;
        };
        Some(Fact {
            bounds: (bounds.iter().map(|b| linear(b, Of::Fact))).collect::<Option<_>>()?,
            guards: (guards.iter().map(|g| affine(g, Of::Fact))).collect::<Option<_>>()?,
            conclusion: affine(conclusion, Of::Fact)?,
        })
    }

    /// Whether what it concludes is about a word of buffer `b`, and how many times it has one.
    pub fn about(&self, b: u64) -> Option<i128> {
        let of = self.conclusion.of.iter();
        let mut of = of.filter(|(a, _)| matches!(a, Atom::Word(c, ..) if *c == b));
        of.next().map(|(_, n)| *n)
    }

    /// The fact of all but the last item, where its coordinate `row` is an item, one of `items`.
    pub fn but_for_the_last(&mut self, items: u64, row: u64) {
        let mut less = Sum::number(-2);
        less.add(1, Atom::Param(items));
        less.add(-1, Atom::Fact(row));
        self.guards.push(less);
    }

    /// What its one coordinate is below, where that is a number.
    pub fn over(&self) -> Option<i128> {
        match &self.bounds[..] {
            [one] if one.of.is_empty() => Some(one.constant),
            _ => None,
        }
    }

    /// The same of a number one larger: what it says of the number itself is one weaker where it
    /// says that it is large enough.
    pub fn one_less(&mut self, b: u64) {
        if let Some(n) = self.about(b).filter(|n| *n > 0) {
            self.conclusion.constant += n;
        }
    }
}

/// The buffer of a [`WayStep::Fact`] whose conclusion is about no word.
pub const NO_WORD: u64 = u64::MAX;

/// One step of what is known: none is believed.
#[derive(Clone)]
pub enum WayStep {
    /// Each fact that concludes something of such a buffer, at these coordinates.
    Fact(u64, Vec<Sum>),
    /// The word of such a buffer there is a 32-bit whole number.
    InRange(u64, Sum),
    /// `of`, which is 0 or more, is `by` times a whole number and a rest below `by`: coordinates
    /// `whole` and `whole + 1`, which nothing else names. The whole number is below `below`.
    Parts {
        /// The sum.
        of: Sum,
        /// What it is a whole number of times.
        by: i128,
        /// The coordinate of the whole number.
        whole: u64,
        /// What the whole number is below.
        below: i128,
    },
    /// This is 0 or more, which is shown here for those behind.
    So(Sum),
    /// One case of two: the other one is looked at too, by who writes this.
    Case(Sum),
}

/// The facts that conclude something of a buffer, at coordinates: the buffer and the coordinates.
#[derive(Clone)]
pub struct FactsAt(pub u64, pub Vec<Sum>);

/// How a cell is shown to be read by the facts of its contract. Nothing of it is believed but
/// `counted`: the operator says it, or it is shown apart (`lists::Blocks::not_shown`).
#[derive(Clone, Default)]
pub struct Way {
    /// What holds of the members that the operator counts, 0 or more each. Empty: it counts all.
    pub counted: Vec<Sum>,
    /// Both of a sum being 0 or more and of its being less are looked at.
    pub cases: Vec<Sum>,
    /// Each fact that concludes something of such a buffer, at these coordinates.
    pub facts: Vec<FactsAt>,
    /// What is gone by behind those, in this order.
    pub steps: Vec<WayStep>,
    /// A word of the port's place that is another by the facts.
    pub instead: Option<(Atom, Sum)>,
    /// Coordinates of the read that no place names.
    pub read: Vec<(u64, Sum)>,
    /// That a count is large enough for each member that the operator counts.
    pub enough: Vec<Sum>,
}

/// `n` times a whole number and `n` less one is 0 or more only if the number is.
fn whole_follows(s: &Sum, known: &Known<'_>) -> bool {
    let of = |n: i128| Sum::number(n - 1).plus(n, s);
    [1, 4, 8, 128].iter().any(|n| follows(&of(*n), known, 5))
}

/// What holds behind `steps`, at every point where `holds` is, and of each step that could not be
/// taken a condition of it that is not shown.
fn behind(
    ps: &[(i64, i64)],
    mut holds: Vec<Sum>,
    facts: &[Fact],
    steps: &[WayStep],
) -> (Vec<Sum>, Vec<String>) {
    let mut unused = vec![];
    let alone = facts
        .iter()
        .filter(|f| f.bounds.is_empty() && f.guards.is_empty());
    holds.extend(alone.map(|f| f.conclusion.clone()));
    let not_shown = |holds: &[Sum], asked: &[Sum]| {
        let known = Known::of(holds, ps);
        (asked.iter().find(|a| !whole_follows(a, &known))).cloned()
    };
    let less = |x: &Sum, n: i128| Sum::number(n - 1).plus(-1, x);
    for step in steps {
        match step {
            WayStep::Case(s) => holds.push(s.clone()),
            WayStep::So(s) => match not_shown(&holds, std::slice::from_ref(s)) {
                Some(a) => unused.push(format!("a step asks {a:?}")),
                None => holds.push(s.clone()),
            },
            WayStep::InRange(b, at) => {
                let w = word(*b, at.clone());
                holds.push(w.plus(1, &Sum::number(1 << 31)));
                holds.push(less(&w, 1 << 31));
            }
            WayStep::Parts {
                of,
                by,
                whole,
                below,
            } => {
                if let Some(a) = not_shown(&holds, &[of.clone(), less(of, by * below)]) {
                    unused.push(format!("the parts of {of:?} ask {a:?}"));
                    continue;
                }
                let (q, rest) = (port(*whole), port(whole + 1));
                let same = of.plus(-by, &q).plus(-1, &rest);
                holds.push(Sum::default().plus(-1, &same));
                holds.extend([same, less(&q, *below), less(&rest, *by)]);
            }
            WayStep::Fact(b, at) => {
                let own = |f: &&Fact| match *b {
                    NO_WORD => !(f.conclusion.of.keys()).any(|a| matches!(a, Atom::Word(..))),
                    b => f.about(b).is_some(),
                };
                for f in (facts.iter().filter(own)).filter(|f| f.bounds.len() == at.len()) {
                    let here = |s: &Sum| {
                        let all = at.iter().enumerate();
                        all.fold(s.clone(), |s, (d, x)| s.with(&Atom::Fact(d as u64), x))
                    };
                    let below = |(b, x): (&Sum, &Sum)| {
                        [x.clone(), here(b).plus(-1, x).plus(1, &Sum::number(-1))]
                    };
                    let mut asked: Vec<Sum> = f.bounds.iter().zip(at).flat_map(below).collect();
                    asked.extend(f.guards.iter().map(here));
                    match not_shown(&holds, &asked) {
                        Some(a) => unused.push(format!("a fact on {b} asks {a:?}")),
                        None => holds.push(here(&f.conclusion)),
                    }
                }
            }
        }
    }
    (holds, unused)
}

/// Whether each of `asked` is 0 or more wherever `holds` are, by `steps`: no word where it is.
pub fn not_behind(
    ps: &[(i64, i64)],
    holds: Vec<Sum>,
    facts: &[Fact],
    steps: &[WayStep],
    asked: &[Sum],
) -> Option<String> {
    let (holds, unused) = behind(ps, holds, facts, steps);
    let known = Known::of(&holds, ps);
    let not = asked.iter().find(|a| !whole_follows(a, &known))?;
    Some(format!("not shown to be 0 or more: {not:?}; {unused:?}"))
}

/// What the facts that `way` names give ([`behind`]).
fn with_facts(
    ps: &[(i64, i64)],
    holds: Vec<Sum>,
    facts: &[Fact],
    way: &Way,
) -> (Vec<Sum>, Vec<String>) {
    let named = way
        .facts
        .iter()
        .cloned()
        .map(|FactsAt(b, at)| WayStep::Fact(b, at));
    let steps: Vec<WayStep> = named.chain(way.steps.iter().cloned()).collect();
    behind(ps, holds, facts, &steps)
}

/// **Whether each cell of `v` that counts is one of `w`, by `way` and the facts of the contract**:
/// no word where it is, and else what was not shown.
pub fn not_shown_by(
    ps: &[(i64, i64)],
    v: &ViewData,
    w: &ViewData,
    facts: &[Fact],
    way: &Way,
) -> Option<String> {
    let (Some(v), Some(w)) = (solved(v, false), solved(w, true)) else {
        return Some("a cell or a condition is no sum".into());
    };
    let (v, w) = (by_bytes(v, false), by_bytes(w, true));
    let mut cases = (0..1_u32 << way.cases.len()).map(|case| {
        let mut holds = v.holds.clone();
        holds.extend(way.counted.iter().cloned());
        for (at, s) in way.cases.iter().enumerate() {
            holds.push(match case >> at & 1 {
                0 => s.clone(),
                _ => Sum::number(-1).plus(-1, s),
            });
        }
        let (holds, unused) = with_facts(ps, holds, facts, way);
        let known = Known::of(&holds, ps);
        // `n` times a whole number and `n` less one is 0 or more only if the number is.
        let whole = |s: &&Sum| {
            let of = |n: i128| Sum::number(n - 1).plus(n, s);
            ![1, 4, 32, 128].iter().any(|n| follows(&of(*n), &known, 6))
        };
        if let Some(s) = way.enough.iter().find(whole) {
            return Some(format!("the count is not shown to be large enough: {s:?}"));
        }
        let mut place = v.place.clone();
        if let Some((a, other)) = &way.instead {
            let mut one = Sum::default();
            one.add(1, a.clone());
            let more = other.plus(-1, &one);
            if !follows(&more, &known, 5) || !follows(&Sum::default().plus(-1, &more), &known, 5) {
                return Some(format!("{a:?} is not shown to be {other:?}"));
            }
            place = place.with(a, other);
        }
        let v = Solved {
            place,
            width: v.width,
            holds: holds.clone(),
        };
        let Some((mut sent, odd)) = propose(&v, &w) else {
            return Some(format!("no point of the read for {:?}", v.place));
        };
        for (d, x) in &way.read {
            sent.insert(Atom::Read(*d), x.clone());
        }
        missing_there(ps, &v, &w, &(sent, odd)).map(|why| format!("{why}; {unused:?}"))
    });
    cases.find_map(|why| why)
}

/// Of the proposals that are one off in one coordinate of the place, or in the bytes, how many are
/// taken; and how many there are. None may be taken: a proposal is not believed.
pub fn wrong_ones_taken(ps: &[(i64, i64)], v: &ViewData, w: &ViewData) -> (usize, usize) {
    let (v, w) = (
        solved(v, false).expect("one cell"),
        solved(w, true).expect("one cell"),
    );
    let (sent, odd) = propose(&v, &w).expect("a proposal");
    let named = |x: &&Atom| w.place.with(x, &Sum::default()) != w.place;
    let mut wrong: Vec<(Sent, i128)> = vec![(sent.clone(), odd + 1), (sent.clone(), odd - 1)];
    for x in sent.keys().filter(named) {
        for by in [-1, 1] {
            let mut other = sent.clone();
            other.entry(x.clone()).and_modify(|s| s.constant += by);
            wrong.push((other, odd));
        }
    }
    let taken = wrong
        .iter()
        .filter(|one| holds_there(ps, &v, &w, one))
        .count();
    (taken, wrong.len())
}
