//! **At which places a fact says something of the words in question.** A fact speaks of a table,
//! entry by entry; the caller speaks of a few words at a point. Where a word of the fact is one of
//! those words, its entry gives the fact's coordinates as sums of what is known: `T[x]` is `T[s]`
//! at `x = s`. A coordinate of two that no word gives is the item, and a fact of which no word is
//! in question says nothing. A fact that loads no word is read at the item.
//!
//! The overlap rule's rounds (`overlap::drive`) look for places by the words that are known. Here a
//! word may be one of which nobody has shown yet that it has a value: that is often the question.
//!
//! Nothing is proved of the places: a fact is taken at one only where it is seen to speak there. A
//! place that is missed may cost an answer and never a wrong one.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::manual_map,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::follows::*;
use crate::overlap::known::*;
use crate::overlap::search::show;
use crate::overlap::terms::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::kind_eq;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The most guards that are tried as two cases.
const CASES: usize = 8;

/// An index word whose entry is a sum of what is known; whether it has a value is not said.
pub struct WordForm {
    /// The buffer.
    pub buffer: u64,
    /// How its bytes are read.
    pub kind: WordKindData,
    /// The entry.
    pub entry: Inequality,
}

/// A fact, by its number, and a row for each of its coordinates.
pub struct FactPlace {
    /// Which fact.
    pub fact: usize,
    /// Its coordinates.
    pub rows: Vec<Inequality>,
    /// How many rows were known when the fact gave nothing there; `usize::MAX` where it gave its
    /// row.
    pub seen: usize,
}

// ---------------------------------------------------------------- Copies and comparisons
/// `p` again.
pub fn copy_place(p: &FactPlace, seen: usize) -> (r: FactPlace) {
    FactPlace { fact: p.fact, rows: copy_rows(&p.rows), seen }
}

/// Whether the two are one place of one fact.
fn same_place(d: &FactPlace, p: &FactPlace) -> (r: bool) {
    d.fact == p.fact && same_rows(&d.rows, &p.rows)
}

/// Whether row `r` names unknown `x`.
fn row_names(r: &Inequality, x: usize) -> (y: bool) {
    let mut i: usize = 0;
    while i < r.terms.len()
        decreases r.terms@.len() - i,
    {
        if r.terms[i].1 == x {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether one of the rows names unknown `x`.
fn rows_name(rows: &Vec<Inequality>, x: usize) -> (y: bool) {
    let mut i: usize = 0;
    while i < rows.len()
        decreases rows@.len() - i,
    {
        if row_names(&rows[i], x) {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether row `r` says something of a coordinate of the place, or of a word whose entry is a sum
/// of them.
fn speaks_of(k: &Known, r: &Inequality, rows: &Vec<Inequality>) -> (y: bool) {
    let mut i: usize = 0;
    while i < r.terms.len()
        decreases r.terms@.len() - i,
    {
        let x = r.terms[i].1;
        if rows_name(rows, x) {
            return true;
        }
        if x < k.us.len() {
            if let Unknown::Word { entry, .. } = &k.us[x] {
                let mut j: usize = 0;
                while j < entry.terms.len()
                    decreases entry.terms@.len() - j,
                {
                    if rows_name(rows, entry.terms[j].1) {
                        return true;
                    }
                    j += 1;
                }
            }
        }
        i += 1;
    }
    false
}

/// Whether the fact may give something at the place: it did not yet, and was not asked there since
/// something new was known of the place. The last time counts.
pub fn worth_asking(k: &Known, done: &Vec<FactPlace>, p: &FactPlace) -> (r: bool) {
    let mut i: usize = done.len();
    while i > 0
        invariant
            i <= done@.len(),
        decreases i,
    {
        i -= 1;
        if same_place(&done[i], p) {
            let seen = done[i].seen;
            if seen == usize::MAX {
                return false;
            }
            if seen > k.rows.len() {
                return true;
            }
            let mut j: usize = seen;
            while j < k.rows.len()
                decreases k.rows@.len() - j,
            {
                if speaks_of(k, &k.rows[j], &p.rows) {
                    return true;
                }
                j += 1;
            }
            return false;
        }
    }
    true
}

/// The word is in the list.
pub fn among(all: &Vec<WordForm>, w: &WordForm) -> (r: bool) {
    let mut i: usize = 0;
    while i < all.len()
        decreases all@.len() - i,
    {
        let v = &all[i];
        if v.buffer == w.buffer && kind_eq(&v.kind, &w.kind) && same_row(&v.entry, &w.entry) {
            return true;
        }
        i += 1;
    }
    false
}

// ---------------------------------------------------------------- Coordinates from an entry
/// `x / k` for a multiple `x` of `k`, both 0 or more and `k` above 0.
fn part_of(x: i128, k: i64) -> (r: Option<i128>) {
    if x < 0 || k <= 0 {
        return None;
    }
    match (x.checked_rem(k as i128), x.checked_div(k as i128)) {
        (Some(0), q) => q,
        _ => None,
    }
}

/// The step from one entry to the next along coordinate `d`, where the index reads coordinates
/// alone and this one once.
fn step_of(l: &LinearData, d: u64) -> (r: Option<i64>) {
    let mut found: Option<i64> = None;
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms.len() - i,
    {
        match &l.terms[i].1 {
            VarData::Dim(x) => {
                if *x == d {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(l.terms[i].0);
                }
            },
            _ => {
                return None;
            },
        }
        i += 1;
    }
    found
}

/// The value of coordinate `d` at which the fact's word `w` has the entry `at`; `other` is the step
/// of the other coordinate, which takes the terms that are no multiple of this one's.
fn coordinate_at(w: &WordData, at: &Inequality, d: u64, other: Option<i64>) -> (r: Option<
    Inequality,
>) {
    let step = step_of(&w.index, d)?;
    let mut terms: Vec<(i128, usize)> = Vec::new();
    let mut i: usize = 0;
    while i < at.terms.len()
        decreases at.terms.len() - i,
    {
        let (c, x) = at.terms[i];
        let mine = part_of(c, step);
        let theirs = match other {
            Some(k) => part_of(c, k),
            None => None,
        };
        match (mine, theirs) {
            (Some(k), None) => {
                terms.push((k, x));
            },
            // A term that is a multiple of both steps goes with the longer one.
            (Some(k), Some(_)) => {
                if step >= other? {
                    terms.push((k, x));
                }
            },
            (None, Some(_)) => {},
            (None, None) => {
                return None;
            },
        }
        i += 1;
    }
    let left = at.constant.checked_sub(w.index.constant as i128)?;
    let constant = match other {
        // An entry beside the ones in question says nothing of them.
        None => if left != 0 {
            return None;
        } else {
            0
        },
        Some(k) => {
            if left < 0 || step <= 0 || k <= 0 {
                return None;
            }
            if step >= k {
                left.checked_div(step as i128)?
            } else {
                part_of(left.checked_rem(k as i128)?, step)?
            }
        },
    };
    Some(Inequality { terms, constant })
}

/// Adds the row, if it is new.
fn add_new(all: &mut Vec<Inequality>, r: Inequality) {
    let mut i: usize = 0;
    while i < all.len()
        decreases all@.len() - i,
    {
        if same_row(&all[i], &r) {
            return;
        }
        i += 1;
    }
    all.push(r);
}

/// What the words of `a` give for coordinate `d` of a fact of `rank` coordinates.
fn add_coordinates(
    k: &Known,
    wanted: &Vec<WordForm>,
    a: &AffineData,
    d: u64,
    rank: usize,
    all: &mut Vec<Inequality>,
) {
    let mut i: usize = 0;
    while i < a.words.len()
        decreases a.words@.len() - i,
    {
        let w = &a.words[i].1;
        let other = if rank == 2 {
            step_of(
                &w.index,
                if d == 0 {
                    1
                } else {
                    0
                },
            )
        } else {
            None
        };
        let mut x: usize = 0;
        while x < k.us.len()
            invariant
                i < a.words@.len(),
                *w == a.words@[i as int].1,
            decreases k.us@.len() - x,
        {
            if let Unknown::Word { buffer, kind, entry } = &k.us[x] {
                if *buffer == w.buffer.0 && kind_eq(kind, &w.kind) {
                    if let Some(r) = coordinate_at(w, entry, d, other) {
                        add_new(all, r);
                    }
                }
            }
            x += 1;
        }
        let mut x: usize = 0;
        while x < wanted.len()
            invariant
                i < a.words@.len(),
                *w == a.words@[i as int].1,
            decreases wanted@.len() - x,
        {
            let v = &wanted[x];
            if v.buffer == w.buffer.0 && kind_eq(&v.kind, &w.kind) {
                if let Some(r) = coordinate_at(w, &v.entry, d, other) {
                    add_new(all, r);
                }
            }
            x += 1;
        }
        i += 1;
    }
}

/// Whether the word is an unknown already.
fn known_word(k: &Known, w: &WordForm) -> (r: bool) {
    let mut i: usize = 0;
    while i < k.us.len()
        decreases k.us@.len() - i,
    {
        if let Unknown::Word { buffer, kind, entry } = &k.us[i] {
            if *buffer == w.buffer && kind_eq(kind, &w.kind) && same_row(entry, &w.entry) {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Whether each word that the term loads at the place is known, or in question.
fn words_told(k: &Known, wanted: &Vec<WordForm>, a: &AffineData, rows: &Vec<Inequality>) -> (r:
    bool)
    requires
        point_in(rows@, k.us@.len() as int),
{
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            point_in(rows@, k.us@.len() as int),
        decreases a.words@.len() - i,
    {
        let w = &a.words[i].1;
        match linear_row(k, &w.index, rows) {
            Some(entry) => {
                let word = WordForm { buffer: w.buffer.0, kind: w.kind, entry };
                if !known_word(k, &word) && !among(wanted, &word) {
                    return false;
                }
            },
            None => return false,
        }
        i += 1;
    }
    true
}

/// Whether the fact names no new word at the place. One that does makes the question larger, and
/// with it all that comes after: each new entry of a list is a place for every fact that speaks of
/// the list.
pub fn names_no_new_word(
    k: &Known,
    wanted: &Vec<WordForm>,
    a: &AssertData,
    rows: &Vec<Inequality>,
) -> (r: bool)
    requires
        point_in(rows@, k.us@.len() as int),
{
    let (guards, last) = match a {
        AssertData::AllHold { guards, conclusion, .. } => (guards, conclusion),
        _ => return false,
    };
    let mut g: usize = 0;
    while g < guards.len()
        invariant
            point_in(rows@, k.us@.len() as int),
        decreases guards@.len() - g,
    {
        if !words_told(k, wanted, &guards[g], rows) {
            return false;
        }
        g += 1;
    }
    words_told(k, wanted, last, rows)
}

/// The values of coordinate `d` that the fact's words give.
fn coordinates(
    k: &Known,
    wanted: &Vec<WordForm>,
    guards: &Vec<AffineData>,
    last: &AffineData,
    d: u64,
    rank: usize,
) -> (r: Vec<Inequality>) {
    let mut all: Vec<Inequality> = Vec::new();
    add_coordinates(k, wanted, last, d, rank, &mut all);
    let mut g: usize = 0;
    while g < guards.len()
        decreases guards.len() - g,
    {
        add_coordinates(k, wanted, &guards[g], d, rank, &mut all);
        g += 1;
    }
    all
}

/// **The places at which fact `n` is worth a question**: of one coordinate or two, or of none.
/// `own` has the rows of the point's coordinates, the item first.
pub fn places_of_fact(
    k: &Known,
    wanted: &Vec<WordForm>,
    own: &Vec<Inequality>,
    n: usize,
    a: &AssertData,
) -> (r: Vec<FactPlace>) {
    let mut all: Vec<FactPlace> = Vec::new();
    let (rank, guards, last) = match a {
        AssertData::AllHold { bounds, guards, conclusion, .. } => (
            bounds.len(),
            guards,
            conclusion,
        ),
        _ => return all,
    };
    if rank == 0 {
        all.push(FactPlace { fact: n, rows: Vec::new(), seen: 0 });
    } else if rank == 1 {
        let mut xs = coordinates(k, wanted, guards, last, 0, 1);
        // A fact that loads no word is about the item's number.
        if last.words.is_empty() && !own.is_empty() {
            xs.push(copy_row(&own[0]));
        }
        let mut i: usize = 0;
        while i < xs.len()
            decreases xs@.len() - i,
        {
            let mut rows: Vec<Inequality> = Vec::new();
            rows.push(copy_row(&xs[i]));
            all.push(FactPlace { fact: n, rows, seen: 0 });
            i += 1;
        }
    } else if rank == 2 {
        let mut xs = coordinates(k, wanted, guards, last, 0, 2);
        let mut ys = coordinates(k, wanted, guards, last, 1, 2);
        if xs.is_empty() && !ys.is_empty() && !own.is_empty() {
            xs.push(copy_row(&own[0]));
        } else if ys.is_empty() && !xs.is_empty() && !own.is_empty() {
            ys.push(copy_row(&own[0]));
        }
        let mut i: usize = 0;
        while i < xs.len()
            decreases xs@.len() - i,
        {
            let mut j: usize = 0;
            while j < ys.len()
                invariant
                    i < xs@.len(),
                decreases ys@.len() - j,
            {
                let mut rows: Vec<Inequality> = Vec::new();
                rows.push(copy_row(&xs[i]));
                rows.push(copy_row(&ys[j]));
                all.push(FactPlace { fact: n, rows, seen: 0 });
                j += 1;
            }
            i += 1;
        }
    }
    all
}

/// The places of one fact, and what was known when they were made.
struct PlacesOf {
    places: Vec<FactPlace>,
    /// How many unknowns there were; the most a number can be where nothing is kept.
    us: usize,
    /// How many wanted words there were.
    wanted: usize,
}

/// **The places of each fact, as long as no word is new.** The rounds of a question and its cases
/// ask for them again and again.
pub struct PlacesKept {
    /// For each fact, by its number.
    of: Vec<PlacesOf>,
}

impl PlacesKept {
    /// Nothing is kept.
    #[allow(clippy::new_without_default, reason = "a question makes one, by name")]
    pub fn new() -> (r: PlacesKept) {
        PlacesKept { of: Vec::new() }
    }

    /// The places of fact `n` (`places_of_fact`).
    pub fn look(
        &mut self,
        k: &Known,
        wanted: &Vec<WordForm>,
        own: &Vec<Inequality>,
        n: usize,
        a: &AssertData,
    ) -> (r: &Vec<FactPlace>) {
        while self.of.len() <= n
            decreases n + 1 - self.of@.len(),
        {
            self.of.push(PlacesOf { places: Vec::new(), us: usize::MAX, wanted: 0 });
        }
        if self.of[n].us != k.us.len() || self.of[n].wanted != wanted.len() {
            let places = places_of_fact(k, wanted, own, n, a);
            self.of.set(n, PlacesOf { places, us: k.us.len(), wanted: wanted.len() });
        }
        &self.of[n].places
    }

    /// The unknowns from number `us` on were taken back: what was kept with them is forgotten, for
    /// others may take their numbers.
    pub fn take_back(&mut self, us: usize) {
        let mut n: usize = 0;
        while n < self.of.len()
            decreases self.of@.len() - n,
        {
            if self.of[n].us > us && self.of[n].us != usize::MAX {
                self.of.set(n, PlacesOf { places: Vec::new(), us: usize::MAX, wanted: 0 });
            }
            n += 1;
        }
    }
}

// ---------------------------------------------------------------- Cases
/// `-1 - r`.
fn below_zero(r: &Inequality) -> (s: Option<Inequality>) {
    row_sum(&Inequality { terms: Vec::new(), constant: -1 }, r, -1)
}

/// **The guards of facts, at the places in question, that nothing decides**: a question may be
/// asked in both cases of one.
pub fn open_guards(
    k: &Known,
    wanted: &Vec<WordForm>,
    own: &Vec<Inequality>,
    pre: &Vec<AssertData>,
) -> (r: Vec<Inequality>) {
    let mut all: Vec<Inequality> = Vec::new();
    let mut n: usize = 0;
    while n < pre.len() && all.len() < CASES
        decreases pre@.len() - n,
    {
        if let AssertData::AllHold { guards, .. } = &pre[n] {
            if !guards.is_empty() {
                let places = places_of_fact(k, wanted, own, n, &pre[n]);
                let mut i: usize = 0;
                while i < places.len()
                    decreases places@.len() - i,
                {
                    let rows = &places[i].rows;
                    if check_point_in(rows, k.us.len()) {
                        let mut g: usize = 0;
                        while g < guards.len()
                            invariant
                                point_in(rows@, k.us@.len() as int),
                            decreases guards@.len() - g,
                        {
                            if let Some(r) = known_affine_row(k, &guards[g], rows, false) {
                                if let Some(s) = below_zero(&r) {
                                    if !show(k, &r) && !show(k, &s) {
                                        add_new(&mut all, r);
                                    }
                                }
                            }
                            g += 1;
                        }
                    }
                    i += 1;
                }
            }
        }
        n += 1;
    }
    all
}

} // verus!
