//! An order for names that only unordered items carry. It follows from the items alone: neither the
//! order of the items nor the numbers that the names have on entry change what the ordered items
//! say.
//!
//! 1. Names are joined when one item has both. Each part is ordered alone, and the parts come in
//!    the order of their forms. Two parts of one form say the same, so which comes first does not
//!    show.
//! 2. In a part, each name gets a colour from the places where it stands, again and again until no
//!    colour splits. When two names still share a colour, each of them is taken first in turn, and
//!    the least form is kept.
//! 3. A name is not taken when that could give nothing new: its exchange with a name already taken
//!    leaves the items as they are, or a renaming that leaves them as they are, met on the way,
//!    leads from one to the other. When such a renaming is met, the search goes back to where the
//!    two orders part: the rest of the second one says what the first one said.
use std::collections::{BTreeMap, BTreeSet};

/// What stands in an unordered list: `shape` is all of it but its names, and `names` are those, in
/// written order.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct ShapedNames {
    pub shape: usize,
    pub names: Vec<usize>,
}

/// How much work an order may take.
pub struct Work {
    /// How many names may still be read.
    pub left: u64,
    /// Why the work ends when there are no more.
    pub refusal: &'static str,
}

impl Work {
    fn reads(&mut self, names: usize) -> Result<(), &'static str> {
        self.left = self.left.checked_sub(names as u64).ok_or(self.refusal)?;
        Ok(())
    }
}

/// The names `0..kinds.len()` in an order that follows from `items` alone. `kinds[x]` is the kind
/// of name `x`, and names of two kinds are never exchanged. A caller that numbers each kind apart
/// takes the names of that kind in this order.
///
/// # Errors
/// `work.refusal`, when the search reads more names than `work.left`.
pub fn order(
    kinds: &[usize],
    items: Vec<ShapedNames>,
    work: &mut Work,
) -> Result<Vec<usize>, &'static str> {
    let mut joined = Groups::apart(kinds.len());
    for i in &items {
        i.names.windows(2).for_each(|w| joined.join(w[0], w[1]));
    }
    let mut parts: BTreeMap<usize, (Vec<usize>, Vec<ShapedNames>)> = BTreeMap::new();
    for x in 0..kinds.len() {
        parts.entry(joined.of(x)).or_default().0.push(x);
    }
    for i in items {
        if let Some(x) = i.names.first() {
            parts.entry(joined.of(*x)).or_default().1.push(i);
        }
    }
    let mut ordered = vec![];
    for (names, mut items) in parts.into_values() {
        // Inside the part a name is its place in `names`, which rises.
        items
            .iter_mut()
            .flat_map(|i| &mut i.names)
            .for_each(|x| *x = names.partition_point(|y| y < x));
        let (form, places) =
            Part::of(items, names.len()).least(names.iter().map(|x| kinds[*x]).collect(), work)?;
        let mut at: Vec<(usize, usize)> = places.into_iter().zip(names).collect();
        at.sort_unstable();
        ordered.push((form, at));
    }
    ordered.sort();
    Ok(ordered
        .into_iter()
        .flat_map(|(_, at)| at)
        .map(|(_, x)| x)
        .collect())
}

/// Numbers in groups. A group's number is its least member.
struct Groups(Vec<usize>);

impl Groups {
    /// `0..n`, each alone.
    fn apart(n: usize) -> Groups {
        Groups((0..n).collect())
    }

    fn of(&self, mut x: usize) -> usize {
        while self.0[x] != x {
            x = self.0[x];
        }
        x
    }

    fn join(&mut self, x: usize, y: usize) {
        let (x, y) = (self.of(x), self.of(y));
        self.0[x.max(y)] = x.min(y);
    }
}

/// `items` with `to(x)` for each name `x`, sorted.
fn renamed<'a>(
    items: impl Iterator<Item = &'a ShapedNames>,
    to: impl Fn(usize) -> usize,
) -> Vec<ShapedNames> {
    let mut out: Vec<ShapedNames> = items
        .map(|i| ShapedNames {
            shape: i.shape,
            names: i.names.iter().map(|x| to(*x)).collect(),
        })
        .collect();
    out.sort();
    out
}

/// For each name, the one it becomes.
struct Renaming(Vec<usize>);

/// A form of a part.
struct Best {
    form: Vec<ShapedNames>,
    /// Each name's place in it.
    places: Vec<usize>,
    /// The names taken on the way to it.
    taken: Vec<usize>,
}

/// Names that the items join, with the search for their least form.
struct Part {
    /// Sorted.
    items: Vec<ShapedNames>,
    /// For each name, the places in `items` of those that have it.
    with: Vec<BTreeSet<usize>>,
    /// How many names all items have.
    size: usize,
    /// How many names one round of [`Part::coloured`] reads.
    round: usize,
    /// The least form so far.
    best: Option<Best>,
    /// Renamings that leave the items as they are, met on the way.
    same: Vec<Renaming>,
}

impl Part {
    fn of(mut items: Vec<ShapedNames>, names: usize) -> Part {
        items.sort();
        let mut with = vec![BTreeSet::new(); names];
        for (at, i) in items.iter().enumerate() {
            i.names.iter().for_each(|x| _ = with[*x].insert(at));
        }
        let size = items.iter().map(|i| i.names.len()).sum();
        let round = with.iter().flatten().map(|at| items[*at].names.len()).sum();
        Part {
            items,
            with,
            size,
            round,
            best: None,
            same: vec![],
        }
    }

    /// The least form, and each name's place in it. The names start with the colours `kinds`.
    fn least(
        mut self,
        kinds: Vec<usize>,
        work: &mut Work,
    ) -> Result<(Vec<ShapedNames>, Vec<usize>), &'static str> {
        self.search(kinds, &mut vec![], work)?;
        Ok(self.best.map(|b| (b.form, b.places)).unwrap_or_default())
    }

    /// Tries every order that the colours leave open, once the names `taken` have colours of their
    /// own. Returns how many of `taken` still stand: fewer than all when the rest of their search
    /// gives nothing new.
    fn search(
        &mut self,
        colours: Vec<usize>,
        taken: &mut Vec<usize>,
        work: &mut Work,
    ) -> Result<usize, &'static str> {
        let colours = self.coloured(colours, work)?;
        let mut sharing = vec![vec![]; colours.len()];
        colours
            .iter()
            .enumerate()
            .for_each(|(x, c)| sharing[*c].push(x));
        let Some(open) = sharing.into_iter().find(|names| names.len() > 1) else {
            return self.keep(colours, taken, work);
        };
        let mut tried = vec![];
        for x in open {
            if self.nothing_new(x, &tried, taken, work)? {
                continue;
            }
            tried.push(x);
            taken.push(x);
            // `x` just before the others of its colour.
            let first = colours
                .iter()
                .enumerate()
                .map(|(y, c)| 2 * c + usize::from(y != x))
                .collect();
            let stand = self.search(first, taken, work)?;
            taken.pop();
            if stand < taken.len() {
                return Ok(stand);
            }
        }
        Ok(taken.len())
    }

    /// `colours` split by where each name stands and which colours stand beside it, until nothing
    /// splits. The colours that come out are `0..` without a gap, and a name of a lower colour
    /// keeps a lower one.
    fn coloured(
        &self,
        mut colours: Vec<usize>,
        work: &mut Work,
    ) -> Result<Vec<usize>, &'static str> {
        let mut count = colours.iter().collect::<BTreeSet<_>>().len();
        loop {
            work.reads(self.round)?;
            let seen: Vec<(usize, Vec<ShapedNames>)> = (0..colours.len())
                .map(|x| {
                    let items = self.with[x].iter().map(|at| &self.items[*at]);
                    (
                        colours[x],
                        renamed(items, |y| if y == x { 0 } else { 1 + colours[y] }),
                    )
                })
                .collect();
            let all: BTreeSet<_> = seen.iter().collect();
            let place: BTreeMap<_, usize> = all.into_iter().zip(0..).collect();
            colours = seen.iter().map(|s| place[s]).collect();
            if place.len() == count {
                return Ok(colours);
            }
            count = place.len();
        }
    }

    /// Every name has a colour of its own: its place. Keeps the form if it is the least so far. The
    /// same form again is a renaming that leaves the items as they are. It leaves each name that
    /// both orders took first, and leads from the next name of the one to that of the other, since
    /// a name that is taken comes first of its colour. So all that begins as the second order did,
    /// up to there, is done. Returns how many of `taken` still stand.
    fn keep(
        &mut self,
        places: Vec<usize>,
        taken: &[usize],
        work: &mut Work,
    ) -> Result<usize, &'static str> {
        work.reads(self.size)?;
        let form = renamed(self.items.iter(), |x| places[x]);
        match &self.best {
            Some(best) if best.form < form => {}
            Some(best) if best.form == form => {
                let mut name = vec![0; places.len()];
                best.places
                    .iter()
                    .enumerate()
                    .for_each(|(x, place)| name[*place] = x);
                self.same
                    .push(Renaming(places.iter().map(|place| name[*place]).collect()));
                return Ok(best
                    .taken
                    .iter()
                    .zip(taken)
                    .take_while(|(a, b)| a == b)
                    .count());
            }
            _ => {
                self.best = Some(Best {
                    form,
                    places,
                    taken: taken.to_vec(),
                })
            }
        }
        Ok(taken.len())
    }

    /// Taking `x` gives a form that taking one of `tried` gave, with the names `taken` before it in
    /// both.
    fn nothing_new(
        &self,
        x: usize,
        tried: &[usize],
        taken: &[usize],
        work: &mut Work,
    ) -> Result<bool, &'static str> {
        work.reads(self.with.len() * self.same.len())?;
        let mut led = Groups::apart(self.with.len());
        for to in self
            .same
            .iter()
            .filter(|to| taken.iter().all(|t| to.0[*t] == *t))
        {
            to.0.iter()
                .enumerate()
                .for_each(|(from, to)| led.join(from, *to));
        }
        for y in tried {
            work.reads(self.size)?;
            let exchanged = |z| {
                if z == x {
                    *y
                } else if z == *y {
                    x
                } else {
                    z
                }
            };
            if led.of(x) == led.of(*y) || renamed(self.items.iter(), exchanged) == self.items {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
