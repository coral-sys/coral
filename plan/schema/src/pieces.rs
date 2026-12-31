//! The hints for reads without a verbatim source (`ProofHintWire::Pieces`), found for any plan.
//! **Untrusted**: the value check verifies each certificate, and a read this cannot do gets no
//! hint, so the check names it.
//!
//! A reader and its source store one value in different coordinates: a weight that every row reads
//! against the fact about its one item, or a window over earlier rows and the record's own. For
//! each such read [`pieces`] takes the latest earlier output of the node, or else an entry fact,
//! writes the source's coordinates in the reader's (`substitution`), and shows that they stay in
//! the source's box by adding up facts of the read. One piece is tried first, then two, as the rows
//! an output wrote and the rows before them from the entry, then more, as the rows that a gather
//! brought from each GPU. A read through index words (a kept value, found through the page table,
//! or a row that a table picks) is `paged`'s.
//!
//! A candidate that the value check would refuse is dropped here by comparisons of its own
//! (`alike`, `fits`, and in `live` the word a fact reads), so that the next one is tried. They are
//! plain forms of what the check asks, not the check.
use crate::data::*;
use crate::ids::UnitIxWire;
use form::{Form, VarKey};
use std::collections::BTreeMap;

mod form;
mod last;
mod paged;
mod position;

pub use position::by_position;

/// One read or stored value: its view and its name.
type Stored<'a> = (&'a ViewWire, &'a TargetWire);

/// One read of a value: input port `port` of unit `unit`, or with `None` the plan's exit fact
/// `port`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReadSite {
    /// The reading unit.
    pub unit: Option<UnitIxWire>,
    /// Its input port, or the exit fact's index.
    pub port: u64,
}

/// The most facts one inequality is added up from.
const MOST: usize = 3;

/// More than the rows of any step.
const MUCH: i64 = 1 << 16;

/// The most pieces a read is cut into.
const MOST_PARTS: usize = 16;

/// Up to so many sources the fewest pieces are searched for. The search goes over the orders in
/// which sources may follow one another, twice as many for each more.
const MOST_SEARCHED: usize = 8;

/// From so many sources on, those that store one part of the rows each are asked in the rows' order
/// first.
const FEW: usize = 3;

/// A source of a read, with its coordinates in the reader's.
type Placed<'a> = (ValSrcWire, Stored<'a>, Vec<LinearWire>);

/// The hints of `plan`, whose units' contracts are in `contracts`: one row for each unit input and
/// each stored exit fact that has no verbatim source and a certificate that holds.
pub fn pieces(plan: &PlanWire, contracts: &[ContractWire]) -> Vec<ProofHintWire> {
    let p = Search::of(plan, contracts);
    let mut answers = BTreeMap::new();
    p.reads()
        .into_iter()
        .filter_map(|(c, at, read)| p.row(c, at, read, &mut answers))
        .collect()
}

/// The reads of `plan` that nothing before them stores: no verbatim source, and no certificate in
/// the plan's hints. A read through an index word is not listed: its bytes are not known here. A
/// builder's test wants none.
pub fn unsourced(plan: &PlanWire, contracts: &[ContractWire]) -> Vec<ReadSite> {
    let p = Search::of(plan, contracts);
    let hinted = |at: ReadSite| {
        plan.hints
            .iter()
            .any(|ProofHintWire::Pieces { unit, port, .. }| *unit == at.unit && *port == at.port)
    };
    let open = |(c, at, read): (usize, ReadSite, Stored<'_>)| {
        (!loads_word(read) && !hinted(at) && !p.verbatim(c, read)).then_some(at)
    };
    p.reads().into_iter().filter_map(open).collect()
}

/// The view or the name depends on a word of memory.
fn loads_word((v, t): Stored<'_>) -> bool {
    let offsets = v.cells.iter().map(|c| &c.offset);
    t.pin.is_some()
        || v.guards
            .iter()
            .chain(offsets)
            .chain([&t.group, &t.index, &t.element])
            .any(|a| !a.words.is_empty())
}

/// All that the pieces of a read hang on once its sources are found: a source that is asked is the
/// read at its coordinates ([`Search::alike`]), so neither the nodes nor the bytes count any more.
/// The reads of equal layers, and of one value's parts on several GPUs, ask the same.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct Asked {
    /// How many facts about the record's numbers hold by then.
    numbers: usize,
    /// The read's bounds, then its guards.
    read: (Forms, Forms),
    /// The same of each source, and its coordinates in the reader's.
    sources: Vec<(Forms, Forms, Forms)>,
}

/// Terms in their order, `None` for one that no certificate covers.
type Forms = Vec<Option<Form>>;

/// The guards of a read's pieces, and the pieces.
type Pieces = (Vec<AffineWire>, Vec<PieceWire>);

/// The pieces that an [`Asked`] has, each with the number of its source among those that were
/// asked. `None`: it has none.
type Answer = Option<(Vec<AffineWire>, Vec<(usize, PieceWire)>)>;

struct Search<'a> {
    plan: &'a PlanWire,
    contracts: &'a [ContractWire],
    /// The integer facts a piece may carry (`paged::carriable`).
    known: Vec<paged::Known<'a>>,
    /// The facts about the record's numbers alone, in the plan's order.
    of_numbers: Vec<NumberFact<'a>>,
    /// What stores each node, by its base and sub.
    stores: BTreeMap<(u64, u64), Stores<'a>>,
    /// Each buffer's allocation, and its first byte there ([`starts`]).
    starts: Vec<Option<(u64, Form)>>,
    /// What the frame says of its parameters ([`of_params`]).
    params: Option<Vec<Form>>,
}

/// What stores one node: the outputs, each with its unit, the latest unit first and a unit's in
/// their order, and the entry facts in theirs. The order is part of the result: the first source
/// that fits is the hint's.
#[derive(Default)]
struct Stores<'a> {
    outputs: Vec<(usize, ValSrcWire, Stored<'a>)>,
    entry: Vec<(ValSrcWire, Stored<'a>)>,
}

/// A fact that says of the record's numbers, and of no word: where its guard holds, `conclusion`
/// does.
struct NumberFact<'a> {
    /// It holds before unit `from`.
    from: usize,
    src: SrcWire,
    /// Where its guard does not hold.
    fails: AffineWire,
    conclusion: &'a AffineWire,
}

/// Those that the last event of a unit leaves.
fn of_numbers<'a>(plan: &'a PlanWire, contracts: &'a [ContractWire]) -> Vec<NumberFact<'a>> {
    let mut all = vec![];
    for (u, unit) in plan.units.iter().enumerate() {
        let events = contracts
            .get(unit.contract.0 as usize)
            .map_or(&[][..], |k| &k.events);
        let Some((event, last)) = events.iter().enumerate().next_back() else {
            continue;
        };
        all.extend(last.int_post.iter().enumerate().filter_map(|(i, fact)| {
            let AssertWire::AllHold {
                rank: 0,
                bounds,
                guards,
                conclusion,
            } = fact
            else {
                return None;
            };
            let [guard] = &guards[..] else { return None };
            if !bounds.is_empty() || !guard.words.is_empty() || !conclusion.words.is_empty() {
                return None;
            }
            let fails = Form::of_affine(guard)?.scaled(-1)?.plus(-1)?.affine();
            let src = SrcWire::Post {
                unit: u as u64,
                event: event as u64,
                index: i as u64,
            };
            Some(NumberFact {
                from: u + 1,
                src,
                fails,
                conclusion,
            })
        }));
    }
    all
}

impl<'a> Search<'a> {
    fn of(plan: &'a PlanWire, contracts: &'a [ContractWire]) -> Search<'a> {
        let node = |t: &TargetWire| (t.node.base.0, t.node.sub);
        let mut stores: BTreeMap<(u64, u64), Stores<'a>> = BTreeMap::new();
        for (u, unit) in plan.units.iter().enumerate().rev() {
            let Some(k) = contracts.get(unit.contract.0 as usize) else {
                continue;
            };
            for (o, (out, target)) in k.outputs.iter().zip(&unit.binding.outputs).enumerate() {
                let src = ValSrcWire::Out {
                    unit: UnitIxWire(u as u64),
                    output: o as u64,
                };
                stores
                    .entry(node(target))
                    .or_default()
                    .outputs
                    .push((u, src, (&out.view, target)));
            }
        }
        for (i, fact) in plan.entry.iter().enumerate() {
            if let AssertWire::Stores { view, target } = fact {
                stores
                    .entry(node(target))
                    .or_default()
                    .entry
                    .push((ValSrcWire::Entry(i as u64), (view, target)));
            }
        }
        Search {
            plan,
            contracts,
            known: paged::carriable(plan, contracts),
            of_numbers: of_numbers(plan, contracts),
            stores,
            starts: starts(&plan.frame),
            params: of_params(&plan.frame.params),
        }
    }

    /// Every read of a value, with the number of units that come before it.
    fn reads(&self) -> Vec<(usize, ReadSite, Stored<'a>)> {
        let mut all = vec![];
        for (u, unit) in self.plan.units.iter().enumerate() {
            let Some(k) = self.contracts.get(unit.contract.0 as usize) else {
                continue;
            };
            for (port, (input, target)) in k.inputs.iter().zip(&unit.binding.inputs).enumerate() {
                all.push((
                    u,
                    ReadSite {
                        unit: Some(UnitIxWire(u as u64)),
                        port: port as u64,
                    },
                    (&input.view, target),
                ));
            }
        }
        for (i, fact) in self.plan.exit.iter().enumerate() {
            if let AssertWire::Stores { view, target } = fact {
                all.push((
                    self.plan.units.len(),
                    ReadSite {
                        unit: None,
                        port: i as u64,
                    },
                    (view, target),
                ));
            }
        }
        all
    }

    /// A source stores just what is read, under the same name. The bytes a source also marks as
    /// written say nothing about the value.
    fn verbatim(&self, c: usize, read: Stored<'_>) -> bool {
        let cells = |v: &ViewWire| ViewWire {
            write_units: vec![],
            ..v.clone()
        };
        let want = cells(read.0);
        self.sources(c, read.1)
            .iter()
            .any(|(_, s)| read.1 == s.1 && want == cells(s.0))
    }

    /// The hint of a read before unit `c`, if it needs one and has one. A read whose place a word
    /// names needs one though a source stores just what is read: it says which facts keep the word
    /// in range.
    fn row(
        &self,
        c: usize,
        at: ReadSite,
        read: Stored<'_>,
        answers: &mut BTreeMap<Asked, Answer>,
    ) -> Option<ProofHintWire> {
        if self.verbatim(c, read) && read.0.cells.iter().all(|x| x.offset.words.is_empty()) {
            return None;
        }
        if !read.1.index.words.is_empty() {
            if let Some((view, name)) = self.said_by_position(at, read) {
                return self.paged(c, at, (&view, &name));
            }
        }
        if loads_word(read) {
            return self
                .paged(c, at, read)
                .or_else(|| self.gathered(c, at, read))
                .or_else(|| self.by_its_word(c, at, read));
        }
        let sources: Vec<(ValSrcWire, Stored<'a>)> = self.sources(c, read.1);
        // One that lies elsewhere, as another GPU's copy does, or has another form gives no piece,
        // whatever the cuts are: it is asked here, once, and not at each cut.
        let there = |(_, s, sig): &Placed<'a>| {
            let at: Vec<Option<Form>> = sig.iter().map(Form::of).collect();
            self.alike(read, *s, &at).is_some()
        };
        let sources: Vec<Placed<'a>> = sources
            .into_iter()
            .filter_map(|(x, s)| Some((x, s, substitution(read, s)?)))
            .filter(there)
            .collect();
        let (guards, pieces) = self.kept_or_found(c, read, &sources, answers)?;
        Some(ProofHintWire::Pieces {
            unit: at.unit,
            port: at.port,
            guards,
            pieces,
        })
    }

    /// The pieces of a read from `sources`, each of which is alike: those that the same question
    /// had before, from these sources.
    fn kept_or_found(
        &self,
        c: usize,
        read: Stored<'_>,
        sources: &[Placed<'a>],
        answers: &mut BTreeMap<Asked, Answer>,
    ) -> Option<Pieces> {
        let bounds = |v: &ViewWire| v.bounds.iter().map(Form::of).collect::<Forms>();
        let guards = |v: &ViewWire| v.guards.iter().map(Form::of_affine).collect::<Forms>();
        let asked = Asked {
            numbers: self.of_numbers.iter().filter(|f| f.from <= c).count(),
            read: (bounds(read.0), guards(read.0)),
            sources: sources
                .iter()
                .map(|(_, s, sig)| (bounds(s.0), guards(s.0), sig.iter().map(Form::of).collect()))
                .collect(),
        };
        if let Some(answer) = answers.get(&asked) {
            let (guards, pieces) = answer.as_ref()?;
            let named = |(at, piece): &(usize, PieceWire)| {
                Some(PieceWire {
                    src: sources.get(*at)?.0.clone(),
                    ..piece.clone()
                })
            };
            return Some((
                guards.clone(),
                pieces.iter().map(named).collect::<Option<_>>()?,
            ));
        }
        let found = self.found(c, read, sources);
        let mut answer: Answer = None;
        if let Some((guards, pieces)) = &found {
            let mut numbered = vec![];
            for p in pieces {
                let at = sources.iter().position(|(src, _, _)| *src == p.src)?;
                numbered.push((at, p.clone()));
            }
            answer = Some((guards.clone(), numbered));
        }
        answers.insert(asked, answer);
        found
    }

    fn found(&self, c: usize, read: Stored<'_>, sources: &[Placed<'a>]) -> Option<Pieces> {
        let in_order = (sources.len() >= FEW)
            .then(|| self.in_order(read, sources))
            .flatten();
        if in_order.is_some() {
            in_order
        } else if sources.len() > MOST_SEARCHED {
            self.taken_off((c, read), sources.to_vec())
        } else {
            (1..=sources.len()).find_map(|parts| self.parts((c, read), &[], sources, parts))
        }
    }

    /// The pieces of a read whose sources each store the rows from one of their own on, one behind
    /// the other: the last rows first, each by a certificate that leans on no fact. Where one
    /// source stores all, it is the only piece.
    fn in_order(
        &self,
        read: Stored<'_>,
        sources: &[Placed<'a>],
    ) -> Option<(Vec<AffineWire>, Vec<PieceWire>)> {
        let piece = |src: &ValSrcWire, reindex| PieceWire {
            src: src.clone(),
            reindex,
            facts: vec![],
            live: vec![],
            alias: vec![],
        };
        if let Some(one) = sources
            .iter()
            .find_map(|(x, s, sig)| Some(piece(x, self.certificate(read, &[], *s, sig)?)))
        {
            return Some((vec![], vec![one]));
        }
        // The constant of a source's cut is its first row, negated.
        let upward = |cut: &Form| !cut.terms.is_empty() && cut.terms.values().all(|n| *n > 0);
        let first = |(_, s, sig): &Placed<'a>| {
            self.cuts(*s, sig)
                .iter()
                .filter(|c| upward(c))
                .map(|c| c.constant)
                .min()
        };
        let mut order: Vec<_> = sources
            .iter()
            .filter_map(|x| Some((first(x)?, x)))
            .collect();
        order.sort_by_key(|(first, _)| *first);
        order.dedup_by_key(|(first, _)| *first);
        let (mut guards, mut pieces, mut left) = (vec![], vec![], vec![]);
        for (first, (src, s, sig)) in order {
            if pieces.len() == MOST_PARTS {
                return None;
            }
            // It begins behind the last row that is left of the read, so nothing of the read is its
            // own.
            let before = |cut: &Form| cut.scaled(-1)?.plus(-1);
            let known = self.facts_with(read, &left)?;
            let mut begin = self
                .cuts(*s, sig)
                .into_iter()
                .filter(|c| upward(c) && c.constant == first);
            if begin.any(|cut| before(&cut).is_some_and(|goal| added_up(&goal, &known).is_some())) {
                continue;
            }
            if let Some(reindex) = self.certificate(read, &left, *s, sig) {
                pieces.push(piece(src, reindex));
                return Some((guards, pieces));
            }
            let (after, before, reindex) =
                self.cuts(*s, sig)
                    .into_iter()
                    .filter(upward)
                    .find_map(|cut| {
                        let (after, before) = (cut.affine(), before(&cut)?.affine());
                        let with: Vec<AffineWire> =
                            left.iter().cloned().chain([after.clone()]).collect();
                        Some((after, before, self.certificate(read, &with, *s, sig)?))
                    })?;
            guards.push(after);
            left.push(before);
            pieces.push(piece(src, reindex));
        }
        None
    }

    /// The pieces of a read with many sources, taken off one after the other: a piece that fits is
    /// what its source stores of all that is left on one side of a cut, so none has to be put back,
    /// and each source gives one.
    fn taken_off(
        &self,
        (c, read): (usize, Stored<'_>),
        mut sources: Vec<Placed<'a>>,
    ) -> Option<(Vec<AffineWire>, Vec<PieceWire>)> {
        let (mut guards, mut pieces): (Vec<AffineWire>, Vec<PieceWire>) = (vec![], vec![]);
        let mut left: Vec<AffineWire> = vec![];
        while pieces.len() < MOST_PARTS {
            if let Some((_, last)) = self.parts((c, read), &left, &sources, 1) {
                pieces.extend(last);
                return Some((guards, pieces));
            }
            let (at, after, before, piece) = (0..sources.len()).find_map(|at| {
                let (after, before, piece) = self.one_side((c, read), &left, &sources[at])?;
                Some((at, after, before, piece))
            })?;
            guards.push(after);
            left.push(before);
            pieces.push(piece);
            sources.remove(at);
        }
        None
    }

    /// What one source gives of the read where the guards `left` hold, on one side of a cut: the
    /// guard of that side, that of the other, and the piece.
    fn one_side(
        &self,
        (c, read): (usize, Stored<'_>),
        left: &[AffineWire],
        (src, s, sig): &Placed<'a>,
    ) -> Option<(AffineWire, AffineWire, PieceWire)> {
        self.cuts(*s, sig).into_iter().find_map(|cut| {
            let (after, before) = (cut.affine(), cut.scaled(-1)?.plus(-1)?.affine());
            let with: Vec<AffineWire> = left.iter().cloned().chain([after.clone()]).collect();
            let (reindex, facts) = self.split_by_fact(c, read, &with, *s, sig)?;
            Some((
                after,
                before,
                PieceWire {
                    src: src.clone(),
                    reindex,
                    facts,
                    live: vec![],
                    alias: vec![],
                },
            ))
        })
    }

    /// Where a source may begin to give a read: its coordinates' first ones, or where one of its
    /// own guards begins to hold, for it stores some rows alone.
    fn cuts(&self, s: Stored<'_>, sig: &[LinearWire]) -> Vec<Form> {
        let at: Vec<Option<Form>> = sig.iter().map(Form::of).collect();
        let begins =
            s.0.guards
                .iter()
                .filter_map(|g| Form::of_affine(g)?.at(&at));
        sig.iter().filter_map(Form::of).chain(begins).collect()
    }

    /// `parts` pieces for the read where the guards `left` hold. The first is what one source
    /// stores from its first coordinate 0 on, by one of the read's coordinates; the others are the
    /// rows before it, in the same way.
    fn parts(
        &self,
        (c, read): (usize, Stored<'_>),
        left: &[AffineWire],
        sources: &[Placed<'a>],
        parts: usize,
    ) -> Option<(Vec<AffineWire>, Vec<PieceWire>)> {
        let piece = |src: &ValSrcWire, (reindex, facts)| PieceWire {
            src: src.clone(),
            reindex,
            facts,
            live: vec![],
            alias: vec![],
        };
        let with = |more: AffineWire| left.iter().cloned().chain([more]).collect::<Vec<_>>();
        for (src, s, sig) in sources {
            if parts == 1 {
                let Some(reindex) = self.split_by_fact(c, read, left, *s, sig) else {
                    continue;
                };
                return Some((vec![], vec![piece(src, reindex)]));
            }
            for cut in self.cuts(*s, sig) {
                let (after, before) = (cut.affine(), cut.scaled(-1)?.plus(-1)?.affine());
                let Some(first) = self.split_by_fact(c, read, &with(after.clone()), *s, sig) else {
                    continue;
                };
                let Some((guards, pieces)) =
                    self.parts((c, read), &with(before), sources, parts - 1)
                else {
                    continue;
                };
                let guards = [after].into_iter().chain(guards).collect();
                return Some((
                    guards,
                    [piece(src, first)].into_iter().chain(pieces).collect(),
                ));
            }
        }
        None
    }

    /// A unit's read whose members are counted from a word of the row, by position (`by_position`).
    fn said_by_position(&self, at: ReadSite, read: Stored<'_>) -> Option<(ViewWire, TargetWire)> {
        let unit = self.plan.units.get(at.unit?.0 as usize)?;
        let start = self
            .contracts
            .get(unit.contract.0 as usize)?
            .events
            .first()?;
        by_position(read.0, read.1, &start.int_pre)
    }

    /// Everything before unit `c` that stores the read's node: the outputs, the latest first, then
    /// the entry facts.
    fn sources(&self, c: usize, read: &TargetWire) -> Vec<(ValSrcWire, Stored<'a>)> {
        let Some(of) = self.stores.get(&(read.node.base.0, read.node.sub)) else {
            return vec![];
        };
        let outputs = of
            .outputs
            .iter()
            .filter(|(u, _, _)| *u < c)
            .map(|(_, src, s)| (src.clone(), *s));
        outputs
            .chain(of.entry.iter().map(|(src, s)| (src.clone(), *s)))
            .collect()
    }

    /// What holds at every point of the read where `guards` do.
    fn facts_with(&self, read: Stored<'_>, guards: &[AffineWire]) -> Option<Vec<Form>> {
        let all = read.0.guards.iter().chain(guards);
        facts_of(&read.0.bounds, all, self.params.as_ref()?)
    }

    /// The certificate that `source` gives the read where `guards` hold. The two are alike: `row`
    /// has asked that of each source.
    fn certificate(
        &self,
        read: Stored<'_>,
        guards: &[AffineWire],
        source: Stored<'_>,
        sig: &[LinearWire],
    ) -> Option<ReindexWire> {
        self.shown(read, guards, source, sig, false)
    }

    /// The same. `contradicted`: what holds there may contradict itself, as where no such point is,
    /// and then it shows everything.
    fn shown(
        &self,
        read: Stored<'_>,
        guards: &[AffineWire],
        source: Stored<'_>,
        sig: &[LinearWire],
        contradicted: bool,
    ) -> Option<ReindexWire> {
        let known = self.facts_with(read, guards)?;
        let at: Vec<Option<Form>> = sig.iter().map(Form::of).collect();
        let none = contradicted.then(|| contradiction(&known)).flatten();
        let show = |goal: &Form| {
            added_up(goal, &known).or_else(|| {
                none.as_ref()
                    .and_then(|none| from_nothing(goal, &known, none))
            })
        };
        let mut hints = box_hints(&source.0.bounds, &at, show)?;
        for g in &source.0.guards {
            hints.push(show(&Form::of_affine(g)?.at(&at)?)?);
        }
        Some(ReindexWire {
            sig: sig.to_vec(),
            hints,
        })
    }

    /// The certificate, or else one that leans on a fact about the record's numbers alone, and that
    /// fact: shown once where the fact's conclusion holds, and once where its guard does not.
    fn split_by_fact(
        &self,
        c: usize,
        read: Stored<'_>,
        left: &[AffineWire],
        source: Stored<'_>,
        sig: &[LinearWire],
    ) -> Option<(ReindexWire, Vec<SrcWire>)> {
        if let Some(reindex) = self.certificate(read, left, source, sig) {
            return Some((reindex, vec![]));
        }
        let with = |more: &AffineWire| {
            left.iter()
                .cloned()
                .chain([more.clone()])
                .collect::<Vec<_>>()
        };
        self.of_numbers
            .iter()
            .filter(|fact| fact.from <= c)
            .find_map(|fact| {
                let mut all = self.certificate(read, &with(fact.conclusion), source, sig)?;
                all.hints.extend(
                    self.shown(read, &with(&fact.fails), source, sig, true)?
                        .hints,
                );
                Some((all, vec![fact.src.clone()]))
            })
    }

    /// The source at the coordinates `at` is the read: the same number format and lane, the same
    /// addresses, the same name. Another output or fact of the node may differ in any of them.
    fn alike(
        &self,
        (view, name): Stored<'_>,
        (stored, other): Stored<'_>,
        at: &[Option<Form>],
    ) -> Option<()> {
        let same = |mine: &AffineWire, theirs: &AffineWire| {
            Some(Form::of_affine(theirs)?.at(at)? == Form::of_affine(mine)?).filter(|same| *same)
        };
        // The value check takes no source whose name is pinned.
        (view.codec == stored.codec
            && view.cells.len() == stored.cells.len()
            && other.pin.is_none())
        .then_some(())?;
        (Form::of(&stored.lane)?.at(at)? == Form::of(&view.lane)?).then_some(())?;
        for (mine, theirs) in view.cells.iter().zip(&stored.cells) {
            let ((a, here), (b, there)) = (self.address(mine)?, self.address(theirs)?);
            (a == b && mine.width == theirs.width && here == there.at(at)?).then_some(())?;
        }
        for (mine, theirs) in [
            (&name.group, &other.group),
            (&name.index, &other.index),
            (&name.element, &other.element),
        ] {
            same(mine, theirs)?;
        }
        Some(())
    }

    /// The cell's allocation, and its first byte there.
    fn address(&self, cell: &CellWire) -> Option<(u64, Form)> {
        let (alloc, start) = self.starts.get(cell.buffer.0 as usize)?.as_ref()?;
        Some((*alloc, Form::of_affine(&cell.offset)?.with(start, 1)?))
    }
}

/// Each buffer's allocation, and its first byte there: its tiles come after the earlier ones. An
/// allocation may have a thousand tiles and as many buffers, and each cell of each source is asked
/// for its place, so the sums are made once.
fn starts(frame: &FrameWire) -> Vec<Option<(u64, Form)>> {
    let sums: Vec<Vec<Option<Form>>> = frame
        .allocs
        .iter()
        .map(|alloc| {
            let mut sum = Some(Form::constant(0));
            let mut all = vec![sum.clone()];
            for tile in &alloc.tiles {
                sum = sum.and_then(|at| at.with(&Form::of(tile)?, 1));
                all.push(sum.clone());
            }
            all
        })
        .collect();
    let start = |b: &BufferWire| {
        let first = sums.get(b.alloc as usize)?.get(b.first as usize)?.clone()?;
        Some((b.alloc, first))
    };
    frame.buffers.iter().map(start).collect()
}

/// The source's coordinates in the reader's: the one that numbers the elements, or that the name's
/// index counts one by one, is what the reader has there; one that takes a single value is 0; any
/// other is the reader's own.
fn substitution(read: Stored<'_>, source: Stored<'_>) -> Option<Vec<LinearWire>> {
    let ((_, to), (view, from)) = (read, source);
    let coordinate = |(k, bound): (usize, &LinearWire)| {
        let me = VarKey::Dim(k as u64);
        for (theirs, mine) in [(&from.element, &to.element), (&from.index, &to.index)] {
            let mut rest = Form::of(&theirs.linear)?;
            if rest.terms.remove(&me) == Some(1)
                && !rest.terms.keys().any(|v| matches!(v, VarKey::Dim(_)))
            {
                return Some(Form::of(&mine.linear)?.with(&rest, -1)?.linear());
            }
        }
        let bound = Form::of(bound)?;
        let one = bound.terms.is_empty() && bound.constant == 1;
        let terms = if one {
            vec![]
        } else {
            vec![(1, VarWire::Dim(k as u64))]
        };
        Some(LinearWire {
            constant: 0,
            terms,
            stride_terms: vec![],
        })
    };
    view.bounds.iter().enumerate().map(coordinate).collect()
}

/// What holds at every point of a view, as terms of at least 0: `2 k` is coordinate `k`, `2 k + 1`
/// its bound less it and 1, then the guards, then what the frame says: each parameter less its
/// least value, and its greatest value less it.
fn facts(v: &ViewWire, params: &[(i64, i64)]) -> Option<Vec<Form>> {
    facts_of(&v.bounds, v.guards.iter(), &of_params(params)?)
}

/// The same of a view's bounds and guards.
fn facts_of<'g>(
    bounds: &[LinearWire],
    guards: impl Iterator<Item = &'g AffineWire>,
    params: &[Form],
) -> Option<Vec<Form>> {
    let mut all = vec![];
    for (k, bound) in bounds.iter().enumerate() {
        let at = Form::var(VarKey::Dim(k as u64));
        let room = Form::of(bound)?.plus(-1)?.with(&at, -1)?;
        all.extend([at, room]);
    }
    for g in guards {
        all.push(Form::of_affine(g)?);
    }
    all.extend_from_slice(params);
    Some(all)
}

/// Each parameter less its least value, and its greatest value less it.
fn of_params(params: &[(i64, i64)]) -> Option<Vec<Form>> {
    let mut all = vec![];
    for (p, (lo, hi)) in params.iter().enumerate() {
        let value = Form::var(VarKey::Param(p as u64));
        all.extend([
            value.clone().plus(lo.checked_neg()?)?,
            value.scaled(-1)?.plus(*hi)?,
        ]);
    }
    Some(all)
}

/// The hints that the point `at` is in the box of `bounds`: goals `2 k` and `2 k + 1` for
/// coordinate `k`, each as `show` has it.
fn box_hints(
    bounds: &[LinearWire],
    at: &[Option<Form>],
    show: impl Fn(&Form) -> Option<HintWire>,
) -> Option<Vec<HintWire>> {
    let mut hints = vec![];
    for (k, bound) in bounds.iter().enumerate() {
        let x = at.get(k)?.as_ref()?;
        hints.push(show(x)?);
        hints.push(show(&Form::of(bound)?.at(at)?.plus(-1)?.with(x, -1)?)?);
    }
    Some(hints)
}

/// Facts of `known` that contradict one another: together they say that a number below 0 is none.
fn contradiction(known: &[Form]) -> Option<HintWire> {
    known.iter().enumerate().find_map(|(i, f)| {
        let mut h = added_up(&f.scaled(-1)?.plus(-1)?, known)?;
        h.pairs.push((1, i as u64));
        Some(h)
    })
}

/// `goal` where the facts of `known` named by `none` contradict one another ([`contradiction`]):
/// any number less than [`MUCH`] short is made up by them.
fn from_nothing(goal: &Form, known: &[Form], none: &HintWire) -> Option<HintWire> {
    let mut h = added_up(&goal.clone().plus(MUCH)?, known)?;
    h.pairs
        .extend(none.pairs.iter().map(|(k, i)| (k * MUCH, *i)));
    Some(h)
}

/// Up to [`MOST`] of the facts whose sum is `goal` less a constant of at least 0, the fewest. Some
/// fact of a sum has the goal's first variable with its sign, so only those are tried next.
fn added_up(goal: &Form, known: &[Form]) -> Option<HintWire> {
    let mut open: Vec<(Form, Vec<(i64, u64)>)> = vec![(goal.clone(), vec![])];
    for _ in 0..=MOST {
        if let Some((_, pairs)) = open
            .iter()
            .find(|(f, _)| f.terms.is_empty() && f.constant >= 0)
        {
            return Some(HintWire {
                pairs: pairs.clone(),
            });
        }
        let mut next = vec![];
        for (left, pairs) in &open {
            let Some((v, k)) = left.terms.first_key_value() else {
                continue;
            };
            for (i, fact) in known
                .iter()
                .enumerate()
                .filter(|(_, f)| f.terms.get(v).is_some_and(|c| c.signum() == k.signum()))
            {
                next.push((
                    left.with(fact, -1)?,
                    [&pairs[..], &[(1, i as u64)]].concat(),
                ));
            }
        }
        open = next;
    }
    None
}
