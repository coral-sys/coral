//! The pieces of a read through index words: a kept value's rows, read through the page table. The
//! rows that earlier records wrote are what an entry fact stores, in the coordinates that the names
//! and the cells' words give ([`coordinates`]). Its guards read the record's inbox, the reader's
//! the table that the upload copied, so the piece carries the facts that say the blocks are equal
//! and names the words read through them.
use super::form::{Form, Terms, VarKey};
use super::{added_up, box_hints, facts, ReadSite, Search, Stored};
use crate::data::*;
use crate::ids::BufferIxWire;

/// An integer fact that holds before unit `from`, and stays unless a unit writes what it reads.
pub(super) struct Known<'a> {
    from: usize,
    src: SrcWire,
    fact: &'a AssertWire,
    /// It has no guards.
    plain: bool,
    bounds: &'a [LinearWire],
    conclusion: Form,
    /// The two blocks that it compares word by word ([`ends`]), and the words' kind.
    ends: Option<(u64, u64, u8)>,
}

/// Two blocks whose first `words` words are equal: `from - to >= 0` and `to - from >= 0` for each
/// (indices into the known facts).
struct Equal {
    words: i64,
    direction_facts: (usize, usize),
}

/// The facts one piece carries, each once.
#[derive(Default)]
struct Carried {
    known: Vec<usize>,
    srcs: Vec<SrcWire>,
    facts: Vec<AssertWire>,
}

/// Where a source stands in a read.
struct Placing {
    /// The source's coordinates in the read's.
    sig: Vec<Option<Form>>,
    /// The facts of the read's box and of the parameters.
    boxed: Vec<Form>,
    /// The source's guards in the read's coordinates and blocks.
    goals: Vec<(Form, AffineWire)>,
    /// The facts and the entries that say that the blocks are equal.
    blocks: Blocks,
}

/// What a piece says of words read in equal blocks: the copy facts it carries, and one entry a
/// word.
#[derive(Default)]
struct Blocks {
    carried: Carried,
    alias: Vec<AliasWire>,
}

/// The integer facts of `plan` that a piece may carry: the entry's, and what each unit's last event
/// leaves behind, the latest first.
pub(super) fn carriable<'a>(plan: &'a PlanWire, contracts: &'a [ContractWire]) -> Vec<Known<'a>> {
    let known = |from, src, fact: &'a AssertWire| match fact {
        AssertWire::AllHold {
            bounds,
            guards,
            conclusion,
            ..
        } if !conclusion.words.is_empty() => {
            let conclusion = Form::of_affine(conclusion)?;
            Some(Known {
                from,
                src,
                fact,
                plain: guards.is_empty(),
                bounds,
                ends: ends(bounds, &conclusion),
                conclusion,
            })
        }
        _ => None,
    };
    let mut all = vec![];
    for (u, unit) in plan.units.iter().enumerate().rev() {
        let events = contracts
            .get(unit.contract.0 as usize)
            .map_or(&[][..], |k| &k.events);
        let Some((event, last)) = events.iter().enumerate().next_back() else {
            continue;
        };
        let src = |i: usize| SrcWire::Post {
            unit: u as u64,
            event: event as u64,
            index: i as u64,
        };
        all.extend(
            last.int_post
                .iter()
                .enumerate()
                .filter_map(|(i, a)| known(u + 1, src(i), a)),
        );
    }
    all.extend(
        plan.entry
            .iter()
            .enumerate()
            .filter_map(|(i, a)| known(0, SrcWire::Entry(i as u64), a)),
    );
    all
}

impl Search<'_> {
    /// The hint of a read through the page table: the kept rows, and with a guard also the rows
    /// this record writes. Where there is none, the kept rows alone, with what the plan's facts say
    /// of the tables that count them.
    pub(super) fn paged(&self, c: usize, at: ReadSite, read: Stored<'_>) -> Option<ProofHintWire> {
        let sources = self.sources(c, read.1);
        let (guards, pieces) = self.split(c, at, read, &sources).or_else(|| {
            let whole = |(src, s): &(ValSrcWire, Stored<'_>)| self.given_rows(c, read, src, *s);
            Some((vec![], vec![sources.iter().find_map(whole)?]))
        })?;
        Some(ProofHintWire::Pieces {
            unit: at.unit,
            port: at.port,
            guards,
            pieces,
        })
    }

    /// The kept rows, and where a guard cuts them off the rows this record writes.
    fn split(
        &self,
        c: usize,
        at: ReadSite,
        read: Stored<'_>,
        sources: &[(ValSrcWire, Stored<'_>)],
    ) -> Option<(Vec<AffineWire>, Vec<PieceWire>)> {
        let (guard, old) = sources
            .iter()
            .find_map(|(src, s)| self.old_rows(c, (read, &[]), src, *s))?;
        let mut pieces = vec![old];
        if let Some(cut) = &guard {
            pieces.push(
                sources.iter().find_map(|(src, s)| {
                    self.new_rows((c, at.unit.is_none()), read, cut, src, *s)
                })?,
            );
        }
        Some((guard.into_iter().collect(), pieces))
    }

    /// The rows of the read that this record's store wrote, where `cut` is negative: the facts that
    /// say which slot a row went to (both halves), that the table's pages are pages (both halves),
    /// and that a request's first row is one. An exit fact names no row, so there one more: a
    /// request's rows end within the record's. A read that counts its rows by a word of the
    /// reader's, one row a closed block, has two more: the word is not negative, and that many
    /// blocks fit in the places up to the reader's own.
    fn new_rows(
        &self,
        (c, exit): (usize, bool),
        read: Stored<'_>,
        cut: &AffineWire,
        src: &ValSrcWire,
        source: Stored<'_>,
    ) -> Option<PieceWire> {
        let dim = |d| Form::var(VarKey::Dim(d));
        let word = |w: (u64, u8, Form)| Form::var(VarKey::Word(w.0, w.1, Box::new(w.2)));
        // The store's one word is the row's slot, which counts places. A guard says that the slot
        // is `rows * page + row in page`; or, where a row stands for `k` places, that one
        // coordinate is the slot's quotient by `k`: then the last two coordinates are the page and
        // the row there.
        let stores: Vec<Form> = source
            .0
            .guards
            .iter()
            .map(Form::of_affine)
            .collect::<Option<_>>()?;
        let (block, kind, index) = stores.iter().find_map(|g| g.words().next())?;
        let key = VarKey::Word(block, kind, Box::new(index.clone()));
        let place = stores.iter().find(|g| g.terms.get(&key) == Some(&-1))?;
        let slot = Form::var(key);
        let dims = place.terms.iter().filter_map(|(v, k)| match v {
            VarKey::Dim(d) => Some((*d as usize, *k)),
            _ => None,
        });
        let (page, rows) = match dims.clone().count() {
            1 => {
                let row = source.0.bounds.last()?.constant;
                (
                    source.0.bounds.len().checked_sub(2)?,
                    dims.map(|(_, k)| k).next()?.checked_mul(row)?,
                )
            }
            _ => dims.max_by_key(|(_, k)| *k)?,
        };
        let pages = Form::of(source.0.bounds.get(page)?)?;
        // The read's one cell word is the table's entry of a request and a page of it.
        let request = Form::of_affine(&read.1.group)?;
        let cell = Form::of_affine(&read.0.cells.first()?.offset)?;
        let (table, entries, entry) = cell.words().next()?;
        let row = entry.terms.iter().map(|(v, k)| {
            if request.terms.contains_key(v) {
                (1, *k)
            } else {
                (2, *k)
            }
        });
        let first = Form::constant(entry.constant);
        let entry = row
            .clone()
            .try_fold(first.clone(), |f, (d, k)| f.with(&dim(d), k))?;
        let slots = slot
            .with(&word((table, entries, entry)), -rows)?
            .with(&dim(3), -1)?;
        let any = word((table, entries, first.with(&dim(0), 1)?));
        // The split's two words with sign 1 are the length and the request's first row; the first
        // row's place is one before the next request's, which has sign -1.
        let cut = Form::of_affine(cut)?;
        let words = |sign| {
            cut.terms.iter().filter_map(move |(v, k)| match v {
                VarKey::Word(b, kind, index) if *k == sign => Some((*b, *kind, &**index)),
                _ => None,
            })
        };
        let (starts, ints, next) = words(-1).next()?;
        let (_, _, start) = words(1)
            .find(|w| (w.0, w.1) == (starts, ints) && w.2.clone().plus(1).as_ref() == Some(next))?;
        let first_of = |s: i64| {
            Some(word((
                starts,
                ints,
                Form::constant(start.constant + s).with(&dim(0), 1)?,
            )))
        };
        let below = pages.plus(-1)?.with(&any, -1)?;
        let mut wants = vec![slots.clone(), slots.scaled(-1)?, any, below, first_of(0)?];
        if exit {
            wants.push(Form::of(source.0.bounds.first()?)?.with(&first_of(1)?, -1)?);
        }
        // The guard on the member: that word, less one, less the member.
        let counted = read
            .0
            .guards
            .iter()
            .filter_map(Form::of_affine)
            .find_map(|g| {
                let (b, kind, index) = g.words().next()?;
                let one = g.words().count() == 1 && g.terms.get(&VarKey::Dim(1)) == Some(&-1);
                (one && index.terms.keys().eq([&VarKey::Dim(0)]))
                    .then(|| word((b, kind, index.clone())))
            });
        if let Some(count) = counted {
            // The name says how many places a row has. The other word of the split with sign 1 is
            // the request's length.
            let places = *Form::of_affine(&read.1.index)?.terms.get(&VarKey::Dim(1))?;
            let length = words(1).find(|w| (w.0, w.1) != (starts, ints) || w.2 != start)?;
            let of = |b, kind, index: &Form| {
                Some(word((
                    b,
                    kind,
                    Form::constant(index.constant).with(&dim(1), 1)?,
                )))
            };
            let own = Form::constant(1)
                .with(&dim(0), 1)?
                .with(&of(length.0, length.1, length.2)?, 1)?;
            wants.push(count.clone());
            wants.push(
                own.with(&of(starts, ints, next)?, -1)?
                    .with(&count, -places)?,
            );
        }
        let mut carried = Carried::default();
        for want in wants {
            let known = self
                .known
                .iter()
                .position(|k| k.from <= c && k.conclusion == want)?;
            self.carry(&mut carried, known);
        }
        let none = ReindexWire {
            sig: vec![],
            hints: vec![],
        };
        Some(PieceWire {
            src: src.clone(),
            reindex: none,
            facts: carried.srcs,
            live: vec![],
            alias: vec![],
        })
    }

    /// The part of the read that `source` stores: with a guard, the points where it is at least 0.
    /// `said`: the known facts whose conclusions are the read's last guards, at its own first
    /// coordinates ([`super::last`]).
    pub(super) fn old_rows(
        &self,
        c: usize,
        (read, said): (Stored<'_>, &[usize]),
        src: &ValSrcWire,
        source: Stored<'_>,
    ) -> Option<(Option<AffineWire>, PieceWire)> {
        let params = &self.plan.frame.params;
        let Placing {
            sig,
            boxed,
            goals,
            blocks,
        } = self.placing(c, read, source)?;
        let Blocks { mut carried, alias } = blocks;
        // The one guard that the read does not give cuts it.
        let mut slice = read.0.clone();
        let known = facts(&slice, params)?;
        let mut open = goals.iter().filter(|(g, _)| added_up(g, &known).is_none());
        let guard = open.next().map(|(_, g)| g.clone());
        if open.next().is_some() {
            return None;
        }
        slice.guards.extend(guard.clone());
        let known = facts(&slice, params)?;
        let mut hints = box_hints(&source.0.bounds, &sig, |goal| added_up(goal, &known))?;
        for (g, _) in &goals {
            hints.push(added_up(g, &known)?);
        }
        let reindex = ReindexWire {
            sig: sig.iter().flatten().map(Form::linear).collect(),
            hints,
        };
        let live = match said {
            [] => self.live(c, &slice, &boxed, &mut carried)?,
            _ => self.at_own_row(said, &boxed, &mut carried)?,
        };
        for cell in &source.0.cells {
            self.bounds(c, source.0, &Form::of_affine(&cell.offset)?, &mut carried)?;
        }
        self.fits(c, source.0)?;
        Some((
            guard,
            PieceWire {
                src: src.clone(),
                reindex,
                facts: carried.srcs,
                live,
                alias,
            },
        ))
    }

    /// The rows of the read that `source` stores, all of them, where a fact about the tables that
    /// count both joins their guards: its conclusion stands as one more guard of the read
    /// (`given_facts`, in the check). Every word of the read's guards is read by such a fact, so it
    /// has a value.
    fn given_rows(
        &self,
        c: usize,
        read: Stored<'_>,
        src: &ValSrcWire,
        source: Stored<'_>,
    ) -> Option<PieceWire> {
        let params = &self.plan.frame.params;
        let Placing {
            sig,
            boxed,
            goals,
            blocks,
        } = self.placing(c, read, source)?;
        let Blocks { mut carried, alias } = blocks;
        let mine: Vec<Form> = read
            .0
            .guards
            .iter()
            .map(Form::of_affine)
            .collect::<Option<_>>()?;
        let named = |f: &Form, w: &VarKey| f.terms.contains_key(w);
        let word =
            |(b, kind, index): (u64, u8, &Form)| VarKey::Word(b, kind, Box::new(index.clone()));
        let mut read_too = read.0.clone();
        let mut live = vec![];
        for (k, fact) in self.known.iter().enumerate() {
            if fact.from > c || !fact.plain {
                continue;
            }
            // Where one of the fact's words is one of the read's: the fact's coordinates in the
            // read's.
            let place = fact.conclusion.words().find_map(|(b, kind, i)| {
                mine.iter().flat_map(Form::words).find_map(|(x, y, index)| {
                    let mut at = vec![None; fact.bounds.len()];
                    ((x, y) == (b, kind)).then(|| solve(i, index, &mut at))?;
                    let one = |f: &Option<Form>| *f == Some(Form::var(VarKey::Dim(dim_of(f))));
                    (at.iter().all(one) && i.at(&at).as_ref() == Some(index)).then_some(at)
                })
            });
            let Some(place) = place else { continue };
            let Some(says) = fact.conclusion.at(&place) else {
                continue;
            };
            // It speaks of the words of the two guards alone, and joins them.
            let of_source = |w: &VarKey| goals.iter().any(|(g, _)| named(g, w));
            let of_read = |w: &VarKey| mine.iter().any(|g| named(g, w));
            let words: Vec<VarKey> = says.words().map(word).collect();
            if !words.iter().all(|w| of_source(w) || of_read(w)) || !words.iter().any(of_source) {
                continue;
            }
            let Some(hints) = box_hints(fact.bounds, &place, |goal| added_up(goal, &boxed)) else {
                continue;
            };
            read_too.guards.push(says.affine());
            live.push(LiveWire {
                fact: self.carry(&mut carried, k),
                map: ReindexWire {
                    sig: place.iter().flatten().map(Form::linear).collect(),
                    hints,
                },
            });
        }
        let known = facts(&read_too, params)?;
        let mut hints = box_hints(&source.0.bounds, &sig, |goal| added_up(goal, &known))?;
        for (g, _) in &goals {
            hints.push(added_up(g, &known)?);
        }
        for cell in &source.0.cells {
            self.bounds(c, source.0, &Form::of_affine(&cell.offset)?, &mut carried)?;
        }
        self.fits(c, source.0)?;
        Some(PieceWire {
            src: src.clone(),
            reindex: ReindexWire {
                sig: sig.iter().flatten().map(Form::linear).collect(),
                hints,
            },
            facts: carried.srcs,
            live,
            alias,
        })
    }

    /// Where `source` stands in the read: its coordinates and its guards in the read's, with their
    /// words in the read's blocks.
    fn placing(&self, c: usize, read: Stored<'_>, source: Stored<'_>) -> Option<Placing> {
        let params = &self.plan.frame.params;
        let sig = coordinates(read, source)?;
        // A coordinate that is an index word picks one entry of the source, and `Search::gathered`
        // finds that piece.
        if sig.iter().flatten().any(|f| f.words().next().is_some()) {
            return None;
        }
        let boxed = facts(
            &ViewWire {
                guards: vec![],
                ..read.0.clone()
            },
            params,
        )?;
        let mut blocks = Blocks::default();
        // The source's cells with their words in the blocks of the reader's cells: the row of a
        // slot, staged in the inbox and read on the device.
        let mut cells = source.0.cells.clone();
        for (cell, reads) in cells.iter_mut().zip(&read.0.cells) {
            let mine: Vec<u64> = reads.offset.words.iter().map(|(_, x)| x.buffer.0).collect();
            for (_, w) in cell
                .offset
                .words
                .iter_mut()
                .filter(|(_, w)| !mine.contains(&w.buffer.0))
            {
                let there = WordWire {
                    index: Form::of(&w.index)?.at(&sig)?.linear(),
                    ..w.clone()
                };
                w.buffer = self.own(c, &mine, &there, &boxed, &mut blocks)?.buffer;
            }
        }
        // The same for a word in its name: the first row of a request's piece.
        let mut name = source.1.clone();
        let named = [&read.1.group, &read.1.index, &read.1.element];
        let of_name: Vec<u64> = named
            .iter()
            .flat_map(|a| &a.words)
            .map(|(_, x)| x.buffer.0)
            .collect();
        for term in [&mut name.group, &mut name.index, &mut name.element] {
            for (_, w) in term
                .words
                .iter_mut()
                .filter(|(_, w)| !of_name.contains(&w.buffer.0))
            {
                let there = WordWire {
                    index: Form::of(&w.index)?.at(&sig)?.linear(),
                    ..w.clone()
                };
                w.buffer = self.own(c, &of_name, &there, &boxed, &mut blocks)?.buffer;
            }
        }
        self.alike(
            read,
            (
                &ViewWire {
                    cells,
                    ..source.0.clone()
                },
                &name,
            ),
            &sig,
        )?;
        // The source's guards in the reader's coordinates, their words in the reader's blocks.
        let mine = guard_blocks(read.0);
        let mut goals = vec![];
        for g in &source.0.guards {
            let mut here = AffineWire {
                linear: Form::of(&g.linear)?.at(&sig)?.linear(),
                words: vec![],
            };
            for (k, w) in &g.words {
                let there = WordWire {
                    index: Form::of(&w.index)?.at(&sig)?.linear(),
                    ..w.clone()
                };
                here.words
                    .push((*k, self.own(c, &mine, &there, &boxed, &mut blocks)?));
            }
            goals.push((Form::of_affine(&here)?, here));
        }
        Some(Placing {
            sig,
            boxed,
            goals,
            blocks,
        })
    }

    /// The word `w`, at a point of the reader's box `boxed`, in the first of the reader's blocks
    /// `mine` that is equal to its own: where that is another block, with the facts that say the
    /// two are equal and the entry that names it.
    fn own(
        &self,
        c: usize,
        mine: &[u64],
        w: &WordWire,
        boxed: &[Form],
        blocks: &mut Blocks,
    ) -> Option<WordWire> {
        let (block, path) = mine
            .iter()
            .find_map(|m| Some((*m, self.path(c, *m, w.buffer.0, w.kind as u8)?)))?;
        let index = Form::of(&w.index)?;
        let named = blocks
            .alias
            .iter()
            .any(|a| Form::of(&a.index).as_ref() == Some(&index));
        if let (Some(bound), false) = (path.iter().map(|e| e.words).min(), named) {
            let below = Form::constant(bound - 1).with(&index, -1)?;
            let hints = vec![added_up(&index, boxed)?, added_up(&below, boxed)?];
            let mut half = |h| self.carry(&mut blocks.carried, h);
            let pairs = path
                .iter()
                .map(|e| (half(e.direction_facts.0), half(e.direction_facts.1)))
                .collect();
            blocks.alias.push(AliasWire {
                index: w.index.clone(),
                bound: bound as u64,
                hints,
                pairs,
            });
        }
        Some(WordWire {
            buffer: BufferIxWire(block),
            ..w.clone()
        })
    }

    /// The hint of a gather: a read of the rows that a table picks, from the unit that stored them
    /// row by row. The row is a word of the reader, so the source's coordinate is that word's, one
    /// past the reader's own.
    pub(super) fn gathered(
        &self,
        c: usize,
        at: ReadSite,
        read: Stored<'_>,
    ) -> Option<ProofHintWire> {
        let found = self
            .sources(c, read.1)
            .into_iter()
            .find_map(|(src, s)| self.picked(c, read, src, s))?;
        Some(ProofHintWire::Pieces {
            unit: at.unit,
            port: at.port,
            guards: vec![],
            pieces: vec![found],
        })
    }

    fn picked(
        &self,
        c: usize,
        read: Stored<'_>,
        src: ValSrcWire,
        source: Stored<'_>,
    ) -> Option<PieceWire> {
        let (view, frame) = (read.0, &self.plan.frame);
        let boxed = facts(
            &ViewWire {
                guards: vec![],
                ..view.clone()
            },
            &frame.params,
        )?;
        let mut blocks = Blocks::default();
        let mine = guard_blocks(view);
        let mut name = read.1.clone();
        for term in [&mut name.group, &mut name.index, &mut name.element] {
            for (_, w) in &mut term.words {
                *w = self.own(c, &mine, w, &boxed, &mut blocks)?;
            }
        }
        let sig = coordinates((view, &name), source)?;
        self.alike((view, &name), source, &sig)?;
        // The facts of the reader with its words as coordinates: the box, the words' ranges, the
        // guards, the parameters.
        let atoms: Vec<(Form, i64, i64)> =
            slice_atoms(view)?.iter().map(atom).collect::<Option<_>>()?;
        let all = facts(view, &frame.params)?;
        let (own, rest) = all.split_at_checked(2 * view.bounds.len())?;
        let mut known = own.to_vec();
        for (w, shift, span) in &atoms {
            known.push(w.clone().plus(*shift)?);
            known.push(Form::constant(span - 1 - shift).with(w, -1)?);
        }
        known.extend_from_slice(rest);
        let mut hints = box_hints(&source.0.bounds, &sig, |goal| added_up(goal, &known))?;
        for g in &source.0.guards {
            hints.push(added_up(&Form::of_affine(g)?.at(&sig)?, &known)?);
        }
        let sig = sig
            .iter()
            .flatten()
            .map(|f| f.coordinates(view.bounds.len(), &atoms))
            .collect::<Option<_>>()?;
        let reindex = ReindexWire { sig, hints };
        let Blocks { mut carried, alias } = blocks;
        let live = self.live(c, view, &boxed, &mut carried)?;
        Some(PieceWire {
            src,
            reindex,
            facts: carried.srcs,
            live,
            alias,
        })
    }

    /// Carries what bounds each word of a cell's offset, from below and from above, so that the
    /// cell lies in its buffer. A bound that a guard of the view gives needs no fact.
    fn bounds(
        &self,
        c: usize,
        view: &ViewWire,
        offset: &Form,
        carried: &mut Carried,
    ) -> Option<()> {
        for word in offset.terms.keys() {
            let VarKey::Word(b, kind, index) = word else {
                continue;
            };
            for sign in [1, -1] {
                match self.limit(c, (*b, *kind, index), sign) {
                    Some(k) => {
                        self.carry(carried, k);
                    }
                    None => {
                        guarded(view, word, sign)?;
                    }
                }
            }
        }
        Some(())
    }

    /// A known fact that bounds the word `index` of block `b`, from below (`sign` 1) or from above
    /// (-1). Several tables lie in one block, so a fact that reads the word by the same index comes
    /// first. Then one by the same index with its coordinates named otherwise, as a source has
    /// them. Then one about the table that starts at the same place: a table of more than one row
    /// has its index written otherwise. Last one about the table in which the index starts: the
    /// second of several words that a request has there. Never one about another table of the
    /// block. Of the lower bounds all that say `word >= 0` come before the others, since the check
    /// of a buffer's bounds asks for 0 in so many words and does not conclude it from `word >= 1`:
    /// a table's second half may have `word >= 1` by its own index and `word >= 0` as part of the
    /// whole table.
    fn limit(&self, c: usize, (b, kind, index): (u64, u8, &Form), sign: i64) -> Option<usize> {
        let find = |same: &dyn Fn(&Form, &[LinearWire]) -> bool, plain: bool| {
            let one = |known: &Known<'_>| {
                let f = &known.conclusion;
                let words = f
                    .terms
                    .iter()
                    .filter(|(v, _)| matches!(v, VarKey::Word(..)))
                    .collect::<Vec<_>>();
                matches!(words[..], [(VarKey::Word(x, w, i), k)]
                    if (*x, *w, *k) == (b, kind, sign) && same(i, known.bounds))
                    && (!plain || sign == -1 || f.wordless() == Form::constant(0))
            };
            self.known
                .iter()
                .position(|k| k.from <= c && k.plain && one(k))
        };
        let own = |i: &Form, _: &[LinearWire]| i == index;
        let named = |i: &Form, _: &[LinearWire]| renamed(i, index);
        let beside = |i: &Form, _: &[LinearWire]| dimless(i) == dimless(index);
        // A fact over so many entries that follow each other, among them the one at which the index
        // starts.
        let around = |i: &Form, bounds: &[LinearWire]| {
            let (Some(first), [bound]) = (dimless(index).with(&dimless(i), -1), bounds) else {
                return false;
            };
            let entries = i.terms.get(&VarKey::Dim(0)) == Some(&1) && i.terms.len() == 1;
            entries
                && bound.terms.is_empty()
                && first.terms.is_empty()
                && (0..bound.constant).contains(&first.constant)
        };
        let any = |plain: bool| {
            find(&own, plain)
                .or_else(|| find(&named, plain))
                .or_else(|| find(&beside, plain))
                .or_else(|| find(&around, plain))
        };
        any(true).or_else(|| any(false))
    }

    /// Every cell of `view` (for a paged cell, both with and without its index words) and every
    /// index word of its guards lies in its buffer at every point of the box: what a source must
    /// show of itself. A model cut to fewer layers or a 0-page pool can have a buffer too small for
    /// the kernels' pages.
    fn fits(&self, c: usize, view: &ViewWire) -> Option<()> {
        let inside = |buffer: BufferIxWire, first: &Form, width: u64| {
            let frame = &self.plan.frame;
            let b = frame.buffers.get(buffer.0 as usize)?;
            let tiles = frame
                .allocs
                .get(b.alloc as usize)?
                .tiles
                .iter()
                .skip(b.first as usize)
                .take(b.count as usize);
            let size = tiles
                .clone()
                .try_fold(Form::constant(0), |all, tile| all.with(&Form::of(tile)?, 1))?;
            let room = size
                .plus(i64::try_from(width).ok()?.checked_neg()?)?
                .with(first, -1)?;
            (self.least(c, view, first)? >= 0 && self.least(c, view, &room)? >= 0).then_some(())
        };
        for cell in view.cells.iter().chain(&view.write_units) {
            let offset = Form::of_affine(&cell.offset)?;
            inside(cell.buffer, &offset, cell.width)?;
            if !cell.offset.words.is_empty() {
                inside(cell.buffer, &offset.wordless(), cell.width)?;
            }
        }
        for (_, w) in view.guards.iter().flat_map(|g| &g.words) {
            inside(
                w.buffer,
                &Form::of(&w.index)?.scaled(w.kind.width() as i64)?,
                w.kind.width(),
            )?;
        }
        Some(())
    }

    /// A number that `f` is never below over the box of `view`: each coordinate, word and parameter
    /// at its worse end.
    fn least(&self, c: usize, view: &ViewWire, f: &Form) -> Option<i64> {
        let mut over = Form::constant(f.constant);
        for (v, k) in f.terms.iter() {
            match v {
                VarKey::Dim(_) if *k > 0 => {}
                VarKey::Dim(d) => {
                    over = over.with(&Form::of(view.bounds.get(*d as usize)?)?.plus(-1)?, *k)?
                }
                VarKey::Param(_) => over = over.with(&Form::var(v.clone()), *k)?,
                // `word + rest >= 0` puts the word at `-rest` or above, `rest - word >= 0` at
                // `rest` or below.
                VarKey::Word(b, kind, index) => {
                    let rest = match self.limit(c, (*b, *kind, index), k.signum()) {
                        Some(l) => self.known[l].conclusion.wordless(),
                        None => guarded(view, v, k.signum())?,
                    };
                    over = over.with(&rest, k.checked_abs()?.checked_neg()?)?;
                }
            }
        }
        let mut least = over.constant;
        for (v, k) in over.terms.iter() {
            let VarKey::Param(p) = v else { return None };
            let (lo, hi) = self.plan.frame.params.get(*p as usize)?;
            least = least.checked_add(k.checked_mul(if *k > 0 { *lo } else { *hi })?)?;
        }
        Some(least)
    }

    /// Known fact `k` as one of the piece's.
    fn carry(&self, carried: &mut Carried, k: usize) -> u64 {
        let at = carried
            .known
            .iter()
            .position(|x| *x == k)
            .unwrap_or_else(|| {
                carried.known.push(k);
                carried.srcs.push(self.known[k].src.clone());
                carried.facts.push(self.known[k].fact.clone());
                carried.known.len() - 1
            });
        at as u64
    }

    /// For each word of the slice's guards, a carried fact that reads it, so it has a value.
    fn live(
        &self,
        c: usize,
        slice: &ViewWire,
        boxed: &[Form],
        carried: &mut Carried,
    ) -> Option<Vec<LiveWire>> {
        let mut live: Vec<LiveWire> = vec![];
        let mut done: Vec<VarKey> = vec![];
        for g in &slice.guards {
            for (b, kind, index) in Form::of_affine(g)?.words() {
                let word = VarKey::Word(b, kind, Box::new(index.clone()));
                if done.contains(&word) {
                    continue;
                }
                let before = (0..self.known.len())
                    .filter(|k| self.known[*k].from <= c && self.known[*k].plain);
                let (k, (read, map)) =
                    carried
                        .known
                        .clone()
                        .into_iter()
                        .chain(before)
                        .find_map(|k| {
                            let fact = &self.known[k];
                            let reads = fact.conclusion.words().filter(|w| (w.0, w.1) == (b, kind));
                            let map = reads.filter_map(|(_, _, i)| {
                                let mut sig = vec![None; fact.bounds.len()];
                                solve(i, index, &mut sig);
                                let hints =
                                    box_hints(fact.bounds, &sig, |goal| added_up(goal, boxed))?;
                                let reindex = ReindexWire {
                                    sig: sig.iter().flatten().map(Form::linear).collect(),
                                    hints,
                                };
                                Some((i.at(&sig), reindex))
                            });
                            Some((k, map.into_iter().next()?))
                        })?;
                // The fact is about this word, not about another one of the block.
                (read.as_ref() == Some(index)).then_some(())?;
                live.push(LiveWire {
                    fact: self.carry(carried, k),
                    map,
                });
                done.push(word);
            }
        }
        Some(live)
    }

    /// Each fact of `said` at the reader's first coordinates.
    fn at_own_row(
        &self,
        said: &[usize],
        boxed: &[Form],
        carried: &mut Carried,
    ) -> Option<Vec<LiveWire>> {
        let one = |k: &usize| {
            let map = self.own_row(*k, boxed)?;
            Some(LiveWire {
                fact: self.carry(carried, *k),
                map,
            })
        };
        said.iter().map(one).collect()
    }

    /// The map of fact `k` at the first coordinates of the box `boxed`. `None`: the box is not seen
    /// to lie in the fact's.
    fn own_row(&self, k: usize, boxed: &[Form]) -> Option<ReindexWire> {
        let bounds = self.known[k].bounds;
        let sig: Vec<Option<Form>> = (0..bounds.len())
            .map(|d| Some(Form::var(VarKey::Dim(d as u64))))
            .collect();
        let hints = box_hints(bounds, &sig, |goal| added_up(goal, boxed))?;
        Some(ReindexWire {
            sig: sig.iter().flatten().map(Form::linear).collect(),
            hints,
        })
    }

    /// The facts before unit `c`, each once, that read words of `these` alone and hold at the
    /// reader's own first coordinates, of which there are `rank`. `None`: one of `these` is read by
    /// none of them, so nothing says that it has a value.
    pub(super) fn about(
        &self,
        c: usize,
        these: &[Form],
        (rank, boxed): (usize, &[Form]),
    ) -> Option<Vec<usize>> {
        let words = |f: &Form| -> Vec<Form> {
            f.terms
                .keys()
                .filter(|v| matches!(v, VarKey::Word(..)))
                .map(|v| Form::var(v.clone()))
                .collect()
        };
        let mut all: Vec<usize> = vec![];
        for (i, k) in self
            .known
            .iter()
            .enumerate()
            .filter(|(_, k)| k.from <= c && k.plain && k.bounds.len() <= rank)
        {
            let stated = all
                .iter()
                .any(|a| self.known[*a].conclusion == k.conclusion);
            let of_these = words(&k.conclusion).iter().all(|w| these.contains(w));
            if !stated && of_these && self.own_row(i, boxed).is_some() {
                all.push(i);
            }
        }
        let read: Vec<Form> = all
            .iter()
            .flat_map(|k| words(&self.known[*k].conclusion))
            .collect();
        these.iter().all(|w| read.contains(w)).then_some(all)
    }

    /// The conclusion of fact `k`.
    pub(super) fn conclusion(&self, k: usize) -> &Form {
        &self.known[k].conclusion
    }

    /// The equal blocks from `from` to `to` before unit `c`, the fewest: none when they are one
    /// block.
    fn path(&self, c: usize, from: u64, to: u64, kind: u8) -> Option<Vec<Equal>> {
        let mut paths = vec![(from, vec![])];
        let mut next = 0;
        while let Some((block, path)) = paths
            .get(next)
            .map(|p: &(u64, Vec<(usize, usize)>)| (p.0, p.1.clone()))
        {
            if block == to {
                return path.iter().map(|h| self.equal(*h)).collect();
            }
            for (i, k) in self
                .known
                .iter()
                .enumerate()
                .filter(|(_, k)| k.from <= c && k.plain)
            {
                let Some((x, y, _)) = k
                    .ends
                    .filter(|e| e.2 == kind && e.0 == block && !paths.iter().any(|p| p.0 == e.1))
                else {
                    continue;
                };
                let back =
                    |o: &Known<'_>| o.plain && o.from == k.from && o.ends == Some((y, x, kind));
                let Some(j) = self.known.iter().position(back) else {
                    continue;
                };
                paths.push((y, [&path[..], &[(i, j)]].concat()));
            }
            next += 1;
        }
        None
    }

    /// The two halves as one step.
    fn equal(&self, halves: (usize, usize)) -> Option<Equal> {
        let words = |k: usize| self.known[k].bounds.first().map(|b| b.constant);
        Some(Equal {
            words: words(halves.0)?.min(words(halves.1)?),
            direction_facts: halves,
        })
    }
}

/// The two are one index with their coordinates named otherwise: the same place, and each
/// coordinate once for one of the other with the same factor.
fn renamed(a: &Form, b: &Form) -> bool {
    let factors = |f: &Form| {
        let mut all: Vec<i64> = f
            .terms
            .iter()
            .filter(|(v, _)| matches!(v, VarKey::Dim(_)))
            .map(|(_, k)| *k)
            .collect();
        all.sort_unstable();
        all
    };
    factors(a) == factors(b) && dimless(a) == dimless(b)
}

/// Where the table of an index starts: the index without its coordinates.
fn dimless(f: &Form) -> Form {
    let rest = f.terms.iter().filter(|(v, _)| !matches!(v, VarKey::Dim(_)));
    Form {
        constant: f.constant,
        terms: Terms::in_order(rest.map(|(v, k)| (v.clone(), *k))),
    }
}

/// The blocks that the guards of `view` read words of.
fn guard_blocks(view: &ViewWire) -> Vec<u64> {
    view.guards
        .iter()
        .flat_map(|g| &g.words)
        .map(|(_, x)| x.buffer.0)
        .collect()
}

/// What a guard of `view` that reads `word` alone adds to it: `rest`, where
/// `sign * word + rest >= 0`.
fn guarded(view: &ViewWire, word: &VarKey, sign: i64) -> Option<Form> {
    view.guards
        .iter()
        .filter_map(Form::of_affine)
        .find_map(|g| {
            let one = g.words().count() == 1 && g.terms.get(word) == Some(&sign);
            one.then(|| g.wordless())
        })
}

/// The blocks `(x, y)` when the fact is `x[d] - y[d] >= 0` over a constant count of words of one
/// kind.
fn ends(bounds: &[LinearWire], conclusion: &Form) -> Option<(u64, u64, u8)> {
    let [bound] = bounds else { return None };
    let d = Form::var(VarKey::Dim(0));
    let block = |sign: i64| {
        conclusion.terms.iter().find_map(|(v, c)| match v {
            VarKey::Word(b, w, index) if *c == sign && **index == d => Some((*b, *w)),
            _ => None,
        })
    };
    let plain = bound.terms.is_empty()
        && bound.stride_terms.is_empty()
        && conclusion.constant == 0
        && conclusion.terms.len() == 2;
    let ((x, kind), (y, other)) = plain.then_some((block(1)?, block(-1)?))?;
    (kind == other).then_some((x, y, kind))
}

/// The source's coordinates in the reader's, from what the two must have in common: the names'
/// terms, then the cells' words and offsets. `None` when one stays open.
pub(super) fn coordinates(read: Stored<'_>, source: Stored<'_>) -> Option<Vec<Option<Form>>> {
    let ((to, name), (from, stored)) = (read, source);
    let terms = [
        (&stored.element, &name.element),
        (&stored.index, &name.index),
        (&stored.group, &name.group),
    ];
    let mut pairs: Vec<(Form, Form)> = vec![];
    for (theirs, mine) in terms {
        pairs.push((Form::of_affine(theirs)?, Form::of_affine(mine)?));
    }
    for (theirs, mine) in from
        .cells
        .iter()
        .zip(&to.cells)
        .filter(|(a, b)| a.buffer == b.buffer)
    {
        let (theirs, mine) = (
            Form::of_affine(&theirs.offset)?,
            Form::of_affine(&mine.offset)?,
        );
        for ((b, kind, i), (_, _, j)) in theirs
            .words()
            .zip(mine.words())
            .filter(|(x, y)| (x.0, x.1) == (y.0, y.1))
        {
            let _ = (b, kind);
            pairs.push((i.clone(), j.clone()));
        }
        // With words on one side only, a coordinate may be a word.
        let both = theirs.words().next().is_some();
        pairs.push(if both {
            (theirs.wordless(), mine.wordless())
        } else {
            (theirs, mine)
        });
    }
    let mut sig = vec![None; from.bounds.len()];
    while pairs
        .iter()
        .any(|(theirs, mine)| solve(theirs, mine, &mut sig))
    {}
    for (at, bound) in sig.iter_mut().zip(&from.bounds) {
        // A coordinate with one value.
        if at.is_none() && Form::of(bound)? == Form::constant(1) {
            *at = Some(Form::constant(0));
        }
    }
    if sig.iter().any(Option::is_none) {
        // Names by one word each, in two blocks: the word's entry says which request, and
        // [`Search::own`] asks whether the blocks are equal.
        let words = |a: &AffineWire| {
            Form::of_affine(a).map(|f| {
                f.words()
                    .map(|(_, k, i)| (k, i.clone()))
                    .collect::<Vec<_>>()
            })
        };
        if let ([(k, theirs)], [(l, mine)]) = (&words(&stored.index)?[..], &words(&name.index)?[..])
        {
            pairs.extend((k == l).then(|| (theirs.clone(), mine.clone())));
        }
        while pairs
            .iter()
            .any(|(theirs, mine)| solve(theirs, mine, &mut sig))
        {}
    }
    sig.iter().all(Option::is_some).then_some(sig)
}

/// Every word of the view's guards and cells, each once. `None`: one has 64 bits.
fn slice_atoms(v: &ViewWire) -> Option<Vec<WordWire>> {
    let mut atoms: Vec<WordWire> = vec![];
    for (_, w) in v
        .guards
        .iter()
        .chain(v.cells.iter().map(|c| &c.offset))
        .flat_map(|a| &a.words)
    {
        if !atoms.contains(w) {
            atoms.push(
                matches!(
                    w.kind,
                    WordKindWire::U8 | WordKindWire::U32 | WordKindWire::I32
                )
                .then(|| w.clone())?,
            );
        }
    }
    Some(atoms)
}

/// A word as a coordinate of the check: the word, the shift that puts its values at or above 0, and
/// their span.
pub(super) fn atom(w: &WordWire) -> Option<(Form, i64, i64)> {
    let word = Form::of_affine(&AffineWire {
        linear: Form::constant(0).linear(),
        words: vec![(1, w.clone())],
    })?;
    let span = if matches!(w.kind, WordKindWire::U8) {
        1 << 8
    } else {
        1 << 32
    };
    Some((
        word,
        if w.kind == WordKindWire::I32 {
            1 << 31
        } else {
            0
        },
        span,
    ))
}

/// The first coordinate that the term names, or one that no read has.
fn dim_of(f: &Option<Form>) -> u64 {
    let dims = f.iter().flat_map(|f| f.terms.keys());
    dims.filter_map(|v| match v {
        VarKey::Dim(d) => Some(*d),
        _ => None,
    })
    .next()
    .unwrap_or(u64::MAX)
}

/// Finds the one coordinate of `theirs` that `sig` lacks, so that `theirs` is `mine`; whether it
/// found one.
fn solve(theirs: &Form, mine: &Form, sig: &mut [Option<Form>]) -> bool {
    let open = |v: &VarKey| match v {
        VarKey::Dim(d) => sig
            .get(*d as usize)
            .is_some_and(Option::is_none)
            .then_some(*d as usize),
        _ => None,
    };
    let lacks: Vec<(usize, i64)> = theirs
        .terms
        .iter()
        .filter_map(|(v, k)| Some((open(v)?, *k)))
        .collect();
    let [(d, k)] = lacks[..] else { return false };
    let mut rest = theirs.clone();
    rest.terms.remove(&VarKey::Dim(d as u64));
    let found = rest.at(sig).and_then(|r| mine.with(&r, -1)?.divided(k));
    let any = found.is_some();
    sig[d] = found;
    any
}
