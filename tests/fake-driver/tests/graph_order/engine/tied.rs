//! **A port's word that a fact ties to another table.** A contract may give a value by one word of
//! an item and hand its launch another one that a fact sets by it:
//! `at[t] == word[t] + 256 * unit[t]`. Whoever writes a made number into the port has to write the
//! other word too, or the launch goes by the old one and a right kernel is told faulty. The tie is
//! read from the contract's own facts, whatever the kernel.
use coral_oracle::views::{never_has_a_member, same_for_every_item};
use coral_plan_ir::data::{
    kind_width, AffineData, ArgData, AssertData, CellData, ContractData, LinearData, OperandData,
    PortData, VarData, ViewData, WordData,
};
use coral_spec::model::value::WordKindData;

/// What the facts say of the port's word at one item, each where its guards hold.
#[derive(Clone)]
pub struct Rule {
    pub guards: Vec<AffineData>,
    pub says: Says,
}

impl std::fmt::Debug for Rule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let guards: Vec<_> = self.guards.iter().map(|g| form(g, 1)).collect();
        match &self.says {
            Says::Least(n) => write!(f, "at least {n} where {guards:?}"),
            Says::Most(n) => write!(f, "at most {n} where {guards:?}"),
            Says::With { own, other } => write!(
                f,
                "{} goes with {} where {guards:?}",
                word(other),
                word(own)
            ),
        }
    }
}

/// See [`Rule`].
#[derive(Clone)]
pub enum Says {
    /// It is this number at the least.
    Least(i64),
    /// And this at the most.
    Most(i64),
    /// `other` is as far from it, `own`, as it is now, whatever number stands there.
    With { own: WordData, other: WordData },
}

/// The plan's data has no form of its own to be printed or compared by: these three say all of it.
fn var(v: &VarData) -> String {
    match v {
        VarData::Dim(x) => format!("dim {x}"),
        VarData::Param(x) => format!("param {}", x.0),
        VarData::ItemDiv(x) => format!("item / {x}"),
        VarData::ItemMod(x) => format!("item % {x}"),
    }
}

fn line(l: &LinearData) -> String {
    let mut terms: Vec<String> = l
        .terms
        .iter()
        .map(|(k, v)| format!("{k} {}", var(v)))
        .collect();
    // One place is one, in whatever order its terms were written.
    terms.sort_unstable();
    format!("{} {terms:?} {:?}", l.constant, l.stride_terms)
}

/// Which word it is: two with one name are one word.
pub fn word(w: &WordData) -> String {
    let kind = match w.kind {
        WordKindData::U8 => "u8",
        WordKindData::U32 => "u32",
        WordKindData::I32 => "i32",
        WordKindData::U64 => "u64",
        WordKindData::I64 => "i64",
    };
    format!("{kind} {} [{}]", w.buffer.0, line(&w.index))
}

/// `a` with every number turned round, or as it is, in a form that does not hang on the order of
/// its terms.
fn form(a: &AffineData, by: i64) -> Option<(i64, Vec<String>)> {
    let l = &a.linear;
    if !l.stride_terms.is_empty() {
        return None;
    }
    let terms = l
        .terms
        .iter()
        .map(|(k, v)| format!("{} {}", k * by, var(v)));
    let mut all: Vec<String> = terms
        .chain(
            a.words
                .iter()
                .map(|(k, w)| format!("{} {}", k * by, word(w))),
        )
        .collect();
    all.sort_unstable();
    Some((l.constant * by, all))
}

/// Whether the word is its item's own in a table with one for each: one step on from item to item,
/// from wherever the table begins in its buffer. A step uploads several tables as one buffer.
fn of_the_item(w: &WordData) -> bool {
    let (items, rest): (Vec<_>, Vec<_>) = w
        .index
        .terms
        .iter()
        .partition(|t| matches!(t.1, VarData::Dim(0)));
    w.index.stride_terms.is_empty()
        && matches!(items[..], [(1, _)])
        && rest.iter().all(|t| matches!(t.1, VarData::Param(_)))
}

/// Whether `a` and `b` are one word: by the buffer and the place in it, for each item.
fn same(a: &WordData, b: &WordData) -> bool {
    word(a) == word(b)
}

/// Whether the cell `x` is the word `w` itself: a cell says its place in bytes, a word in words.
#[must_use]
pub fn is_cell(w: &WordData, x: &CellData) -> bool {
    let by = i64::try_from(kind_width(&w.kind)).unwrap_or(0);
    let bytes = LinearData {
        constant: w.index.constant.saturating_mul(by),
        terms: w
            .index
            .terms
            .iter()
            .map(|(k, v)| (k.saturating_mul(by), v.clone()))
            .collect(),
        stride_terms: w.index.stride_terms.clone(),
    };
    x.offset.words.is_empty()
        && x.buffer.0 == w.buffer.0
        && x.width == kind_width(&w.kind)
        && line(&bytes) == line(&x.offset.linear)
}

/// **The bytes of a buffer that a place reaches**, over all points of a box.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reach {
    pub buffer: u64,
    /// From, and to. `None`: nobody knows, so it may be any byte of the buffer.
    pub bytes: Option<(i64, i64)>,
}

/// What a place `index` of `width` bytes each in `buffer` reaches where coordinate `d` goes from 0
/// to below `bounds[d]`; `param` has the step's numbers. An index that reads a coordinate without a
/// bound, or goes by strides, reaches all of the buffer.
pub fn reach(
    buffer: u64,
    index: &LinearData,
    width: i64,
    bounds: &[i64],
    param: &dyn Fn(u64) -> Option<i64>,
) -> Reach {
    let last = |d: u64| bounds.get(usize::try_from(d).ok()?).map(|b| (b - 1).max(0));
    let of = || {
        let (mut from, mut to) = (index.constant, index.constant);
        if !index.stride_terms.is_empty() {
            return None;
        }
        for (k, v) in &index.terms {
            let (least, most) = match v {
                VarData::Param(p) => (param(p.0)?, param(p.0)?),
                VarData::Dim(d) => (0, last(*d)?),
                VarData::ItemDiv(n) => (0, last(0)? / i64::try_from(*n).ok().filter(|n| *n > 0)?),
                VarData::ItemMod(n) => (0, last(0)?.min(i64::try_from(*n).ok()?.checked_sub(1)?)),
            };
            let (a, b) = (k.checked_mul(least)?, k.checked_mul(most)?);
            (from, to) = (from.checked_add(a.min(b))?, to.checked_add(a.max(b))?);
        }
        Some((
            from.checked_mul(width)?,
            to.checked_add(1)?.checked_mul(width)?,
        ))
    };
    Reach {
        buffer,
        bytes: of(),
    }
}

/// Whether two of them have a byte in common, or may have one.
#[must_use]
pub fn meet(a: &Reach, b: &Reach) -> bool {
    let apart = matches!((a.bytes, b.bytes), (Some(a), Some(b)) if a.1 <= b.0 || b.1 <= a.0);
    a.buffer == b.buffer && !apart
}

/// **A word of the step by which each item finds its numbers in a table of equal parts**, as the
/// place of the value that it reads, and that a tie names beside the item's own word:
/// `other == own + by * word`.
#[derive(Clone)]
pub struct Place {
    pub word: WordData,
    /// The numbers that the facts allow it.
    pub least: i64,
    pub most: i64,
    /// How far the tied word goes with it.
    pub by: i64,
}

/// **What `facts` say of the word `place`**, where `other` is a word that is tied to an item's own
/// ([`Says::With`]). So a tester may give an item another place, and knows what goes with it.
///
/// # Errors
/// They do not bound it by numbers on both sides, or speak of it in another form: then the step's
/// own place stays.
pub fn place(
    facts: &[&AssertData],
    place: &WordData,
    other: &WordData,
) -> Result<Place, &'static str> {
    const FORM: &str =
        "a fact speaks of the place in another form than a bound and what goes with it";
    let has = |a: &AffineData| a.words.iter().any(|w| same(&w.1, place));
    let (mut found, mut least, mut most, mut by) =
        (None::<WordData>, None::<i64>, None::<i64>, None::<i64>);
    for f in facts {
        let (rank, guards, a) = match f {
            AssertData::AllHold {
                rank,
                guards,
                conclusion,
                ..
            } => (rank, guards, conclusion),
            AssertData::Distinct { guards, value, .. } if guards.iter().chain([value]).any(has) => {
                return Err(FORM)
            }
            AssertData::Apart { left, right }
                if [left, right]
                    .iter()
                    .any(|x| x.guards.iter().chain([&x.value]).any(has)) =>
            {
                return Err(FORM);
            }
            _ => continue,
        };
        if guards.iter().any(has) {
            return Err(FORM);
        }
        let mine: Vec<&(i64, WordData)> = a.words.iter().filter(|w| same(&w.1, place)).collect();
        let [(k, at)] = mine[..] else {
            if mine.is_empty() {
                continue;
            }
            return Err(FORM);
        };
        if *rank != 1
            || !of_the_item(at)
            || !a.linear.terms.is_empty()
            || !a.linear.stride_terms.is_empty()
        {
            return Err(FORM);
        }
        found = Some(at.clone());
        if a.words.len() == 1 {
            match *k {
                1 => least = least.max(Some(-a.linear.constant)),
                -1 => most = Some(most.map_or(a.linear.constant, |m| m.min(a.linear.constant))),
                _ => return Err(FORM),
            }
            continue;
        }
        let with: Vec<i64> = a
            .words
            .iter()
            .filter(|w| same(&w.1, other))
            .map(|w| w.0)
            .collect();
        let [one @ (1 | -1)] = with[..] else {
            return Err(FORM);
        };
        let now = -k * one;
        if by.is_some_and(|by| by != now) {
            return Err(FORM);
        }
        by = Some(now);
    }
    match (found, least, most, by) {
        (Some(word), Some(least), Some(most), Some(by)) => Ok(Place {
            word,
            least,
            most,
            by,
        }),
        _ => Err("no facts bound the place, or none says what goes with it"),
    }
}

/// **What `facts` say of the word `own` at each item**, where one of them speaks of it and of
/// another word together; nothing where none does, and its bounds are all that is said of it.
///
/// # Errors
/// They speak of it in another form than a bound of its own and an equation, `other == own + ..`,
/// of the same item: then nobody knows what has to move with it.
pub fn rules(facts: &[&AssertData], own: &WordData) -> Result<Vec<Rule>, &'static str> {
    let has = |a: &AffineData| a.words.iter().filter(|w| same(&w.1, own)).count();
    let ties = |f: &&AssertData| matches!(f, AssertData::AllHold { conclusion: c, .. } if has(c) > 0 && has(c) < c.words.len());
    if !facts.iter().any(ties) {
        return Ok(vec![]);
    }
    let mut out = vec![];
    for f in facts {
        let (rank, bounds, guards, conclusion) = match f {
            AssertData::AllHold {
                rank,
                bounds,
                guards,
                conclusion,
            } => (rank, bounds, guards, conclusion),
            AssertData::Distinct { guards, value, .. }
                if guards.iter().chain([value]).any(|a| has(a) > 0) =>
            {
                return Err(
                    "a fact ties it to another table, and one says that it differs from others",
                );
            }
            AssertData::Apart { left, right }
                if [left, right]
                    .iter()
                    .any(|x| x.guards.iter().chain([&x.value]).any(|a| has(a) > 0)) =>
            {
                return Err(
                    "a fact ties it to another table, and one says that places by it lie apart",
                );
            }
            _ => continue,
        };
        if guards.iter().any(|g| has(g) > 0) {
            return Err(
                "a fact ties it to another table, and one holds only where it is some number",
            );
        }
        let mine: Vec<&(i64, WordData)> = conclusion
            .words
            .iter()
            .filter(|w| same(&w.1, own))
            .collect();
        let [(k, word)] = mine[..] else {
            if mine.is_empty() {
                continue;
            }
            return Err("a fact ties it to another table, and one speaks of two of its words");
        };
        if *rank != 1 || !of_the_item(word) || k.abs() != 1 {
            return Err(
                "a fact ties it to another table, in another form than an item's word by itself",
            );
        }
        let says = if conclusion.words.len() == 1 {
            if !conclusion.linear.terms.is_empty() || !conclusion.linear.stride_terms.is_empty() {
                return Err(
                    "a fact ties it to another table, and one bounds it by a number of the step",
                );
            }
            let c = conclusion.linear.constant;
            if *k > 0 {
                Says::Least(-c)
            } else {
                Says::Most(c)
            }
        } else {
            // Both ways round, so that it is an equation.
            let turned = |g: &&AssertData| match g {
                AssertData::AllHold {
                    rank: r,
                    bounds: b,
                    guards: h,
                    conclusion: d,
                } => {
                    let same = |x: &[AffineData], y: &[AffineData]| {
                        x.len() == y.len()
                            && x.iter().all(|x| {
                                y.iter()
                                    .any(|y| form(x, 1).is_some_and(|x| Some(x) == form(y, 1)))
                            })
                    };
                    r == rank
                        && b.iter().map(line).eq(bounds.iter().map(line))
                        && same(h, guards)
                        && form(d, 1).is_some()
                        && form(d, 1) == form(conclusion, -1)
                }
                _ => false,
            };
            if !facts.iter().any(turned) {
                return Err("a fact ties it to another table by more than an equation");
            }
            let with: Vec<&WordData> = conclusion
                .words
                .iter()
                .filter(|w| w.0 == -k && of_the_item(&w.1))
                .map(|w| &w.1)
                .collect();
            let [other] = with[..] else {
                return Err("an equation ties it to several tables, and none of them is the one that goes with it");
            };
            Says::With {
                own: word.clone(),
                other: other.clone(),
            }
        };
        out.push(Rule {
            guards: guards.clone(),
            says,
        });
    }
    Ok(out)
}

/// **The step's numbers**: how many items the unit has, and each number of its frame that a form
/// may name.
pub struct Step<'a> {
    pub items: i64,
    pub param: &'a dyn Fn(u64) -> Option<i64>,
}

impl Step<'_> {
    /// `l`, which goes by the step's numbers alone.
    fn number(&self, l: &LinearData) -> Option<i64> {
        let at = reach(0, l, 1, &[], self.param).bytes?;
        (at.1 == at.0 + 1).then_some(at.0)
    }
}

/// The entry facts of `c` over whole numbers.
pub fn facts(c: &ContractData) -> Vec<&AssertData> {
    c.events
        .iter()
        .flat_map(|e| &e.int_pre)
        .filter(|f| !matches!(f, AssertData::Stores { .. }))
        .collect()
}

/// What the words of `a` reach over the box `bounds`.
fn words_reach(at: &Step<'_>, a: &AffineData, bounds: &[i64]) -> Vec<Reach> {
    let width = |w: &WordData| i64::try_from(kind_width(&w.kind)).unwrap_or(i64::MAX);
    let of = |(_, w): &(i64, WordData)| reach(w.buffer.0, &w.index, width(w), bounds, at.param);
    a.words.iter().map(of).collect()
}

fn box_of(at: &Step<'_>, bounds: &[LinearData]) -> Vec<i64> {
    // One without a value is told as no bound: what reads it reaches the whole buffer.
    bounds.iter().map_while(|b| at.number(b)).collect()
}

/// **The words that send a view or a launch somewhere**, each with the bytes that it may lie in: of
/// the views, the pins, the counts, the grids and the arguments, and of the facts over values.
/// Another number there changes what the unit reads or what is launched. Those of the entry facts
/// over whole numbers are not among them.
pub fn go_by(at: &Step<'_>, c: &ContractData) -> Vec<Reach> {
    let mut out = vec![];
    let mut view = |v: &ViewData| {
        let bounds = box_of(at, &v.bounds);
        let forms = v
            .guards
            .iter()
            .chain(v.cells.iter().chain(&v.write_units).map(|x| &x.offset));
        forms.for_each(|a| out.extend(words_reach(at, a, &bounds)));
    };
    c.inputs
        .iter()
        .map(|p| &p.view)
        .chain(c.outputs.iter().map(|o| &o.view))
        .for_each(&mut view);
    for e in &c.events {
        e.reads.iter().chain(&e.writes).for_each(&mut view);
        for f in &e.int_pre {
            if let AssertData::Stores { view: v, .. } = f {
                view(v);
            }
        }
    }
    // The forms with no box of their own go by the item, if by any coordinate.
    let pins = c
        .inputs
        .iter()
        .filter_map(|p| p.pin.as_ref())
        .chain(c.outputs.iter().filter_map(|o| o.pin.as_ref()));
    let conts = c.body.iter().flat_map(|n| &n.args).filter_map(|a| match a {
        OperandData::Carry { cont: term, .. } | OperandData::Extended { count: term, .. } => {
            Some(term)
        }
        _ => None,
    });
    let launches = || c.events.iter().flat_map(|e| &e.launches);
    let args = launches().flat_map(|l| &l.args).filter_map(|a| match a {
        ArgData::Ptr { offset: a, .. } | ArgData::Scalar { value: a, .. } => Some(a),
        ArgData::Null => None,
    });
    let of = pins
        .flat_map(|p| &p.guards)
        .chain(
            c.inputs
                .iter()
                .flat_map(|p| p.zero.iter().chain([&p.members])),
        )
        .chain([&c.items])
        .chain(c.body.iter().map(|n| &n.len))
        .chain(conts)
        .chain(c.outputs.iter().flat_map(|o| &o.live))
        .chain(launches().flat_map(|l| l.grid.iter().chain(&l.block)))
        .chain(args);
    of.for_each(|a| out.extend(words_reach(at, a, &[at.items])));
    out
}

/// What the cells of `p` reach. One that is found by a word may be anywhere in its buffer.
pub fn cells_reach(at: &Step<'_>, p: &PortData) -> Vec<Reach> {
    let bounds = box_of(at, &p.view.bounds);
    let one = |x: &CellData| {
        if !x.offset.words.is_empty() {
            return Reach {
                buffer: x.buffer.0,
                bytes: None,
            };
        }
        // A cell says its place in bytes, and has `width` of them there.
        let first = reach(x.buffer.0, &x.offset.linear, 1, &bounds, at.param);
        let width = i64::try_from(x.width).ok();
        let bytes = first
            .bytes
            .zip(width)
            .and_then(|((from, to), w)| Some((from, to.checked_add(w - 1)?)));
        Reach { bytes, ..first }
    };
    p.view.cells.iter().map(one).collect()
}

/// What a word of a fact has of a port's bytes, over all points of the fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Has {
    Nothing,
    /// Whole numbers of the port, some or all.
    Numbers,
    /// Parts of its numbers, or nobody knows what.
    Bytes,
}

/// **What the word `w` has of the port `p`** where its coordinates go through `bounds`. A row that
/// names several experts has a port of two coordinates, and its fact goes through all numbers of
/// all rows by one; the settings of a sampled row are one port, and facts bound two of them. No
/// form of such a word is the port's own, and yet each of them is one of its numbers.
pub fn has_of(at: &Step<'_>, w: &WordData, bounds: &[LinearData], p: &PortData) -> Has {
    let width = kind_width(&w.kind);
    let by = i64::try_from(width).unwrap_or(i64::MAX);
    let words = reach(w.buffer.0, &w.index, by, &box_of(at, bounds), at.param);
    if !cells_reach(at, p).iter().any(|c| meet(c, &words)) {
        return Has::Nothing;
    }
    // A word begins at a multiple of its width. So does each number of a port of that width whose
    // cells do, and then two that meet are one.
    let whole = |c: &CellData| {
        let l = &c.offset.linear;
        let steps = l.terms.iter().map(|t| t.0).chain([l.constant]);
        c.width == width
            && c.offset.words.is_empty()
            && l.stride_terms.is_empty()
            && steps.into_iter().all(|k| k % by == 0)
    };
    if words.bytes.is_some() && p.view.cells.iter().all(whole) {
        Has::Numbers
    } else {
        Has::Bytes
    }
}

/// **The word of a port that is one of its item's own and that no view and no launch goes by,
/// though facts do.** By the word's place and not by its buffer: a step uploads the tables of one
/// operator as one buffer, and beside a row's word there lies the place of the value that it reads,
/// by which a view finds its cells.
pub fn by_facts_alone(at: &Step<'_>, c: &ContractData, p: &PortData) -> Option<WordData> {
    let [cell] = &p.view.cells[..] else {
        return None;
    };
    if never_has_a_member(p) || same_for_every_item(p) {
        return None;
    }
    let facts = facts(c);
    let forms = || {
        facts
            .iter()
            .flat_map(|f| forms_of(f))
            .flat_map(|a| &a.words)
            .map(|w| &w.1)
    };
    let own = forms().find(|w| is_cell(w, cell))?.clone();
    let mine = cells_reach(at, p);
    let read = go_by(at, c);
    (!mine.iter().any(|m| read.iter().any(|r| meet(m, r)))).then_some(own)
}

/// Whether the facts of `c` tie the word of `p` to another table in a form that [`rules`] does not
/// know, or name its bytes in another form too. Then nobody writes there.
pub fn tied_somehow(at: &Step<'_>, c: &ContractData, p: &PortData) -> Option<&'static str> {
    let Some(own) = by_facts_alone(at, c, p) else {
        return held(at, c, p);
    };
    let mine = cells_reach(at, p);
    // One that keeps two families apart ties the word itself too: another number there may be one
    // of the other family's.
    let other = |f: &AssertData| {
        let itself = matches!(f, AssertData::Apart { .. });
        in_boxes(f).into_iter().any(|(a, bounds)| {
            let words = a.words.iter().zip(words_reach(at, a, &box_of(at, bounds)));
            words
                .filter(|x| itself || word(&x.0 .1) != word(&own))
                .any(|x| mine.iter().any(|m| meet(m, &x.1)))
        })
    };
    if facts(c).into_iter().any(other) {
        return Some("a fact names the bytes of its word in another form too");
    }
    rules(&facts(c), &own).err()
}

/// Whether a fact holds bytes of the port `p`, of which no fact names the item's word itself: one
/// of wider words, one that ties some of its numbers to another table, or one of a table that
/// shares a byte with it. Then nobody knows what may stand there. A bound by a number, of one word
/// alone that is a number of the port, holds nothing: [`super::largest`] takes it for all of them.
fn held(at: &Step<'_>, c: &ContractData, p: &PortData) -> Option<&'static str> {
    let holds = |f: &AssertData| {
        let of = |w: &WordData, bounds: &[LinearData]| has_of(at, w, bounds, p);
        match f {
            AssertData::Stores { .. } => false,
            AssertData::AllHold {
                bounds,
                guards,
                conclusion: a,
                ..
            } => {
                let bound = matches!(&a.words[..], [(1 | -1, w)] if of(w, bounds) == Has::Numbers)
                    && a.linear.terms.is_empty()
                    && a.linear.stride_terms.is_empty();
                guards
                    .iter()
                    .flat_map(|g| &g.words)
                    .any(|w| of(&w.1, bounds) != Has::Nothing)
                    || !bound && a.words.iter().any(|w| of(&w.1, bounds) != Has::Nothing)
            }
            AssertData::Distinct {
                bounds,
                guards,
                value,
                ..
            } => guards
                .iter()
                .chain([value])
                .flat_map(|a| &a.words)
                .any(|w| of(&w.1, bounds) != Has::Nothing),
            AssertData::Apart { .. } => in_boxes(f)
                .into_iter()
                .any(|(a, bounds)| a.words.iter().any(|w| of(&w.1, bounds) != Has::Nothing)),
        }
    };
    facts(c)
        .into_iter()
        .any(holds)
        .then_some("a fact names bytes of its numbers, and none the word itself")
}

/// The forms of a fact ([`forms_of`]), each with the bounds of its coordinates: one that keeps two
/// families apart has a box for either.
fn in_boxes(f: &AssertData) -> Vec<(&AffineData, &[LinearData])> {
    match f {
        AssertData::Stores { .. } => vec![],
        AssertData::AllHold { bounds, .. } | AssertData::Distinct { bounds, .. } => {
            forms_of(f).into_iter().map(|a| (a, &bounds[..])).collect()
        }
        AssertData::Apart { left, right } => [left, right]
            .into_iter()
            .flat_map(|side| {
                let forms = side.guards.iter().chain([&side.value]);
                forms.map(|a| (a, &side.bounds[..]))
            })
            .collect(),
    }
}

/// The affine forms of a fact, but of one over a value of the graph.
fn forms_of(f: &AssertData) -> Vec<&AffineData> {
    match f {
        AssertData::Stores { .. } => vec![],
        AssertData::AllHold {
            guards,
            conclusion: a,
            ..
        }
        | AssertData::Distinct {
            guards, value: a, ..
        } => guards.iter().chain([a]).collect(),
        AssertData::Apart { left, right } => left
            .guards
            .iter()
            .chain([&left.value])
            .chain(&right.guards)
            .chain([&right.value])
            .collect(),
    }
}
