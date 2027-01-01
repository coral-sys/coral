//! **The check of index words on the open server** ([`super::words`]): the tables that the step
//! uploaded and that a unit's views read, word by word.
use super::index::{index_words, words_of, Index};
use super::memory::{self, Edit, Held};
use super::memory_on::{floating, stored, On};
use super::ranges::{both, joined, without, Span};
use super::reading::{part_reading, points_of};
use super::seen::{self, Blind, Numbered};
use super::unit::{at_its_edge, facts_given, read_by, At, Unit, EXTENDED};
use super::words::{
    beside, common, cuts, equal, left, none_below_0, weighty, Laid, Line, Range, Table, Tables,
    LAID,
};
use super::{to_usize, Engine, LastPage, Ran, Setting, R};
use crate::qualify::decide::SHUT;
use crate::qualify::windows::{windowed, Operator};
use coral_plan_ir::data::{kind_width, AffineData, AssertData, ContractData, LinearData, OperandData};
use coral_oracle::views::Units;
use coral_plan_analysis::args::{affine_at, linear_at, DeviceAddr, RealArgs};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_plan_analysis::frame_sizes::frame_sizes;
use coral_spec::model::value::WordKindData;
use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// A fact by its name, and the word with what it is to hold for the fact to stand at its edge.
pub type AtEdge = (String, Option<Numbered>);

/// A unit with the tables that it reads.
pub struct WithTables<'x, 'a, 'f> {
    on: On<'x, 'a, 'f>,
    /// Every upload of the step, and the words that the unit finds made, as the GPUs hold them.
    uploads: Vec<super::Bytes>,
    tables: Vec<Table>,
    /// The entry facts that hold over `uploads` ([`Unit::holding`]), once somebody asked for
    /// another word.
    hold: OnceCell<BTreeSet<(usize, usize)>>,
}

/// How many values of a word are asked at once: each walks the views that go by it, over a memory
/// of its own.
const AT_ONCE: usize = 8;

/// The words of `uploads`, a later one over an earlier one, with `bytes` at `word`. `first`: the
/// row of the first GPU.
fn words_with(uploads: &[super::Bytes], first: u64, more: Option<(Span, &[u8])>) -> ByteMemory {
    let mut mem = ByteMemory::empty();
    let all = uploads.iter().map(|x| (x.at, &x.bytes[..])).chain(more);
    for (at, bytes) in all {
        let place = DeviceAddr {
            device: first + at.gpu as u64,
            offset: at.at,
        };
        mem.replace(place, bytes.to_vec());
    }
    mem
}

/// The words of a step with one word's own value, and with another one there, `by` more: 1, or -1
/// for the largest number of its kind.
struct Two<'m> {
    args: &'m RealArgs,
    /// Where the word lies, and how many bytes it has.
    word: (DeviceAddr, u64),
    mem: [&'m ByteMemory; 2],
    by: i128,
}

/// What a fact says at one point of its box: where its guards hold, by how much more the word is
/// than its own value, and the number that it speaks of. `None` for a number that cannot be worked
/// out: there the fact holds with no value of the word for which the guards do.
type Term = (Range, Option<Line>);

/// The most points of one fact's box that are looked at.
const POINTS: i64 = 1 << 24;

/// How many points of a box one thread asks alone.
const ALONE: usize = 1 << 12;

/// The point of number `n` in a box with these lengths, whose last coordinate goes first.
fn point_at(n: i64, sizes: &[i64]) -> Vec<i64> {
    let (mut rest, mut x) = (n, vec![0; sizes.len()]);
    for (x, size) in x.iter_mut().zip(sizes).rev() {
        (*x, rest) = (rest % size, rest / size);
    }
    x
}

/// What `of` says of each of `n` things, in their order, by several threads where there are many.
fn of_each<T: Send>(n: usize, of: &(dyn Fn(usize) -> R<Option<T>> + Sync)) -> R<Vec<T>> {
    let some = |all: std::ops::Range<usize>| -> R<Vec<T>> {
        all.filter_map(|k| of(k).transpose()).collect()
    };
    if n <= ALONE {
        return some(0..n);
    }
    let each = n.div_ceil(AT_ONCE);
    std::thread::scope(|scope| {
        let all: Vec<_> = (0..n)
            .step_by(each)
            .map(|from| scope.spawn(move || some(from..n.min(from + each))))
            .collect();
        let done = all
            .into_iter()
            .map(|x| x.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        Ok(done.collect::<R<Vec<_>>>()?.into_iter().flatten().collect())
    })
}

impl Two<'_> {
    /// `a` at the point `x`, by the word: it is linear in it, since no index of a word hangs on
    /// another word.
    fn line(&self, x: &[i64], a: &AffineData) -> Option<Line> {
        let [own, other] = self
            .mem
            .map(|m| affine_at(m, self.args, x, a).map(i128::from));
        let own = own?;
        Some(Line {
            own,
            by: (other? - own) * self.by,
        })
    }

    /// The lengths of a fact's box.
    fn sizes(&self, bounds: &[LinearData]) -> R<Vec<i64>> {
        let sizes: Option<Vec<i64>> = bounds
            .iter()
            .map(|b| linear_at(self.args, &[], b))
            .collect();
        Ok(sizes.ok_or("a fact's box has no size")?)
    }

    /// The term at the point `x`, and whether it hangs on the word. `None` where its guards hold
    /// for no value of the word.
    fn term(
        &self,
        x: &[i64],
        guards: &[AffineData],
        number: &AffineData,
    ) -> R<Option<(Term, bool)>> {
        let lines: Option<Vec<Line>> = guards.iter().map(|g| self.line(x, g)).collect();
        let lines = lines.ok_or("a guard of a fact has no value")?;
        let Some(holds) = none_below_0(&lines) else {
            return Ok(None);
        };
        let number = self.line(x, number);
        let hangs = lines.iter().chain(&number).any(|l| l.by != 0);
        Ok(Some(((holds, number), hangs)))
    }

    /// The terms of a fact's box at which its guards hold for some value of the word, and whether
    /// each hangs on the word.
    fn terms(
        &self,
        bounds: &[LinearData],
        guards: &[AffineData],
        number: &AffineData,
    ) -> R<Vec<(Term, bool)>> {
        let sizes = self.sizes(bounds)?;
        let points = sizes
            .iter()
            .try_fold(1i64, |n, s| n.checked_mul((*s).max(0)))
            .filter(|n| *n <= POINTS);
        let points = points.ok_or("a fact over too many points")?;
        of_each(usize::try_from(points).map_err(|e| e.to_string())?, &|n| {
            self.term(&point_at(n as i64, &sizes), guards, number)
        })
    }

    /// Those of [`Two::terms`] that hang on the word: only the parts of the box in which it can be
    /// read are gone through.
    fn terms_that_hang(
        &self,
        bounds: &[LinearData],
        guards: &[AffineData],
        number: &AffineData,
    ) -> R<Vec<Term>> {
        let sizes = self.sizes(bounds)?;
        // By their numbers in the box, which are in the order of the points.
        let mut points: Vec<i64> = vec![];
        for (_, w) in guards.iter().chain([number]).flat_map(|a| &a.words) {
            let part = part_reading(self.args, &sizes, w, self.word);
            let Some(part) = part.ok_or("a word of a fact has no place")? else {
                continue;
            };
            let n = i64::try_from(points_of(&part))
                .ok()
                .filter(|n| *n <= POINTS);
            let lengths: Vec<i64> = part.iter().map(|(from, to)| to - from).collect();
            for k in 0..n.ok_or("a fact over too many points")? {
                let x = point_at(k, &lengths);
                let mut number = x.iter().zip(&part).zip(&sizes);
                let number = number.try_fold(0i64, |n, ((x, (from, _)), size)| {
                    n.checked_mul(*size)?.checked_add(from + x)
                });
                points.push(number.ok_or("a box of too many points")?);
            }
        }
        points.sort_unstable();
        points.dedup();
        of_each(points.len(), &|k| {
            let term = self.term(&point_at(points[k], &sizes), guards, number)?;
            Ok(term.filter(|t| t.1).map(|t| t.0))
        })
    }

    /// By how much more than its own value the word breaks fact `f`.
    fn breaks(&self, f: &AssertData) -> R<Vec<Range>> {
        // Two terms with one number, of which one at least hangs on the word: with a number that
        // has no value the fact holds nowhere.
        let same = |(a, x): &Term, (b, y): &Term| {
            let both = common(*a, *b)?;
            x.zip(*y).map_or(Some(both), |(x, y)| equal(x, y, both))
        };
        Ok(match f {
            AssertData::Stores { .. } => vec![],
            AssertData::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => {
                let below = |(holds, number): Term| {
                    // At most -1 is at least 0 of its opposite less 1.
                    let below = number.map_or(Some(holds), |l| {
                        none_below_0(&[Line {
                            own: -l.own - 1,
                            by: -l.by,
                        }])
                    });
                    common(holds, below?)
                };
                self.terms_that_hang(bounds, guards, conclusion)?
                    .into_iter()
                    .filter_map(below)
                    .collect()
            }
            AssertData::Distinct {
                bounds,
                guards,
                value,
                ..
            } => {
                let all = self.terms(bounds, guards, value)?;
                let hang = all.iter().enumerate().filter(|x| x.1 .1);
                let of = |(i, x): (usize, &(Term, bool))| {
                    let others = all.iter().enumerate().filter(|y| y.0 != i);
                    others
                        .filter_map(|y| same(&x.0, &y.1 .0))
                        .collect::<Vec<_>>()
                };
                hang.flat_map(of).collect()
            }
            AssertData::Apart { left, right } => {
                let [left, right] =
                    [left, right].map(|f| self.terms(&f.bounds, &f.guards, &f.value));
                let (left, right) = (left?, right?);
                let of = |some: &[(Term, bool)], all: &[(Term, bool)]| {
                    let hang = some.iter().filter(|x| x.1);
                    hang.flat_map(|x| all.iter().filter_map(|y| same(&x.0, &y.0)))
                        .collect::<Vec<_>>()
                };
                [of(&left, &right), of(&right, &left)].concat()
            }
        })
    }
}

/// The least and the largest number of `kind`.
fn ends(kind: &WordKindData) -> Range {
    match kind {
        WordKindData::U8 => (0, u8::MAX.into()),
        WordKindData::U32 => (0, u32::MAX.into()),
        WordKindData::I32 => (i32::MIN.into(), i32::MAX.into()),
        WordKindData::U64 => (0, u64::MAX.into()),
        WordKindData::I64 => (i64::MIN.into(), i64::MAX.into()),
    }
}

/// The index words of the guards of `c`'s ports and outputs at `at`, each once and by itself, also
/// where they shut a row out.
///
/// # Errors
/// A view's.
pub fn guard_words(at: &At<'_>, c: &ContractData) -> R<Vec<Span>> {
    let views = c
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(c.outputs.iter().map(|o| &o.view));
    let all: BTreeSet<Span> = views
        .map(|v| at.guard_words(v))
        .collect::<R<Vec<_>>>()?
        .into_iter()
        .flatten()
        .collect();
    Ok(all.into_iter().collect())
}

impl<'x, 'a, 'f> WithTables<'x, 'a, 'f> {
    /// # Errors
    /// A view that has no value at the setting, and what the engine gives.
    pub fn new(e: &'x mut Engine<'a, 'f>, s: &'x Setting, u: &'x Unit) -> R<Self> {
        // The words that an earlier launch made are read as the GPU holds them in the unit's turn:
        // facts speak of them too.
        let uploads = [e.get(&s.uploads)?, e.get(&u.made)?].concat();
        let at = e.at(s);
        let c = u.contract();
        // What an attention with a sliding window leaves out by its words, its views name all the
        // same: a plan keeps every page of such a layer.
        let port = |a: &OperandData| {
            if let OperandData::Input(p) = a {
                Some(to_usize(*p))
            } else {
                None
            }
        };
        let mut body: Vec<Operator<'_>> = vec![];
        for n in &c.body {
            if n.args
                .iter()
                .any(|a| matches!(a, OperandData::Extended { .. }))
            {
                return Err(EXTENDED.into());
            }
            let r =
                at.d.policy
                    .ops
                    .get(to_usize(n.op))
                    .ok_or("an operator that the policy has not")?;
            body.push(Operator {
                id: &r.id,
                words: &r.attributes,
                inputs: n.args.iter().map(port).collect(),
            });
        }
        let found = index_words(&at, c, &windowed(&body))?;
        // A list that an earlier launch made is none that the host may write: it is no table of the
        // step.
        let inside = |w: &Span| {
            s.uploads
                .iter()
                .any(|x| x.gpu == w.gpu && x.at <= w.at && w.end() <= x.end())
        };
        let names = e.buffers(s);
        let name = |w: &Span, b: u64| {
            let of = names
                .iter()
                .find(|(_, x)| x.gpu == w.gpu && x.at <= w.at && w.end() <= x.end());
            of.map_or_else(|| format!("buffer {b}"), |(n, _)| n.clone())
        };
        let mut tables = vec![];
        for (
            b,
            Index {
                live,
                words,
                longest,
            },
        ) in found
        {
            let [words, longest] =
                [words, longest].map(|x| x.into_iter().filter(inside).collect::<Vec<Span>>());
            if let Some(first) = words.first() {
                tables.push(Table {
                    name: name(first, b),
                    words,
                    live,
                    longest,
                });
            }
        }
        // The words of a guard that shuts a row out: no live row goes by them, so nothing may show
        // them here.
        let lived: Vec<Span> = joined(tables.iter().flat_map(|t| t.words.clone()).collect());
        let mut shut: BTreeMap<String, Vec<Span>> = BTreeMap::new();
        for w in guard_words(&at, c)?
            .into_iter()
            .filter(|w| inside(w) && both(&[*w], &lived).is_empty())
        {
            shut.entry(name(&w, 0)).or_default().push(w);
        }
        let shut = shut
            .into_iter()
            .map(|(n, words)| (format!("{n}, {SHUT}"), words));
        tables.extend(shut.map(|(name, words)| Table {
            name,
            words,
            live: false,
            longest: vec![],
        }));
        Ok(WithTables {
            on: On { e, s, u },
            uploads,
            tables,
            hold: OnceCell::new(),
        })
    }

    /// **The words of each fact that the step has at its edge nowhere, with one word there by
    /// hand**: one of `values`, the whole numbers of the unit's items, with which the fact does
    /// stand at its edge and the unit is asked the same ([`Unit::is_asked_with`]). None for a fact
    /// without such a word.
    pub fn at_edges(&self, blind: &Blind, values: &[Span]) -> Vec<AtEdge> {
        let u = self.on.u;
        let (mem, at) = (self.memory(), self.on.e.at(self.on.s));
        let own = At { mem: &mem, ..at };
        let still = self
            .on
            .e
            .held(self.on.s)
            .into_iter()
            .filter(|h| matches!(h.0, super::Held::Table | super::Held::Weight));
        let still = joined(still.map(|h| h.2).collect());
        let asked = |f: &AssertData, x: &Numbered| {
            let mem = self.memory_with(&own, x.0, &x.2);
            let with = At { mem: &mem, ..own };
            at_its_edge(f, with.mem, with.args) == Some(true)
                && u.is_asked_with(&with, &own, &still)
        };
        let off = u.off_edge(&own, blind).into_iter();
        off.map(|(name, f)| {
            (
                name,
                seen::to_edge(&own, f, values)
                    .into_iter()
                    .find(|x| asked(f, x)),
            )
        })
        .collect()
    }

    /// The words as the step has them.
    fn memory(&self) -> ByteMemory {
        words_with(&self.uploads, self.on.e.at(self.on.s).first_row, None)
    }

    /// The entry facts that hold over them.
    fn hold(&self) -> &BTreeSet<(usize, usize)> {
        self.hold.get_or_init(|| {
            let at = self.on.e.at(self.on.s);
            let mem = self.memory();
            self.on.u.holding(&At { mem: &mem, ..at }, None)
        })
    }

    /// [`Engine::last_pages`] of the unit.
    #[must_use]
    pub fn last_pages(&self) -> Vec<LastPage> {
        self.on.e.last_pages(self.on.s, self.on.u)
    }

    /// The kept rows that the unit reads or writes by `word` and not with `bytes` there, and those
    /// that it reads or writes with `bytes` alone.
    fn moves(&self, word: Span, bytes: &[u8]) -> R<(Vec<Span>, Vec<Span>)> {
        let (at, u) = (self.on.e.at(self.on.s), self.on.u);
        let mem = self.memory_with(&at, word, bytes);
        let with = At { mem: &mem, ..at };
        let pool = joined(
            memory::Unit::held(&self.on)
                .into_iter()
                .filter(|h| h.0 == Held::Pool)
                .map(|h| h.2)
                .collect(),
        );
        let c = u.contract();
        let ports = (0..).zip(&c.inputs).map(|(p, x)| (u.input(p), &x.view));
        let ports = ports.chain((0..).zip(&c.outputs).map(|(o, x)| (u.output(o), &x.view)));
        let (mut gone, mut come) = (vec![], vec![]);
        for (own, view) in ports {
            let own = both(&joined(own.to_vec()), &pool);
            if !own.is_empty() {
                let then = both(&with.lying(view, Units::Cells, false)?, &pool);
                gone.extend(without(&own, &then));
                come.extend(without(&then, &own));
            }
        }
        Ok((joined(gone), joined(come)))
    }

    /// The words as the step has them, with `bytes` at `word`.
    fn memory_with(&self, at: &At<'_>, word: Span, bytes: &[u8]) -> ByteMemory {
        words_with(&self.uploads, at.first_row, Some((word, bytes)))
    }
}

impl Tables for WithTables<'_, '_, '_> {
    fn tables(&self) -> Vec<Table> {
        self.tables.clone()
    }

    fn with_word(&mut self, word: Span, bytes: &[u8]) -> R<Option<Vec<Span>>> {
        Ok(self.first_with(word, &[bytes])?.map(|x| x.1))
    }

    fn first_with(&mut self, word: Span, values: &[&[u8]]) -> R<Option<(usize, Vec<Span>)>> {
        let hold = self.hold();
        let (at, u, uploads) = (self.on.e.at(self.on.s), self.on.u, &self.uploads[..]);
        // The next value to ask, and the first that may be launched: none behind that one is asked
        // any more.
        let (next, first) = (AtomicUsize::new(0), AtomicUsize::new(values.len()));
        let some = || {
            let mut out = vec![];
            loop {
                let n = next.fetch_add(1, Relaxed);
                if n >= first.load(Relaxed) {
                    return out;
                }
                let mem = words_with(uploads, at.first_row, Some((word, values[n])));
                if let Some(lands) = u.lands(&At { mem: &mem, ..at }, Some((hold, &[word]))) {
                    first.fetch_min(n, Relaxed);
                    out.push((n, lands));
                }
            }
        };
        let found: Vec<(usize, Vec<Span>)> = std::thread::scope(|scope| {
            let all: Vec<_> = (0..AT_ONCE.min(values.len()))
                .map(|_| scope.spawn(some))
                .collect();
            let done = all
                .into_iter()
                .map(|x| x.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
            done.flatten().collect()
        });
        Ok(found.into_iter().min_by_key(|x| x.0))
    }

    fn count_as(&mut self, word: Span, bytes: &[u8]) {
        let hold = self.hold().clone();
        self.uploads.push(super::Bytes {
            at: word,
            bytes: bytes.to_vec(),
        });
        let mem = self.memory();
        let at = self.on.e.at(self.on.s);
        let now = (self.on.u).holding(&At { mem: &mem, ..at }, Some((&hold, &[word])));
        self.hold = OnceCell::from(now);
    }

    fn admits(&mut self, word: Span) -> R<Vec<Range>> {
        let mut own = vec![];
        memory::Unit::get_each(&mut self.on, &[word], &mut |_, b| {
            own.extend_from_slice(b);
            Ok(())
        })?;
        let (at, c) = (self.on.e.at(self.on.s), self.on.u.contract());
        // The buffers that hold it. A fact that reads none of them says nothing of it.
        let sizes = frame_sizes(&at.d.plans[at.plan].frame, &at.args.ints)
            .map_err(|e| format!("no sizes: {e:?}"))?;
        let device = at.first_row + word.gpu as u64;
        let holds = |(x, (lo, hi)): (&DeviceAddr, &(i64, i64))| {
            let end = x.offset.checked_add(u64::try_from(hi - lo).ok()?)?;
            Some(x.device == device && x.offset <= word.at && word.end() <= end)
        };
        let of = (0..)
            .zip(at.args.base.iter().zip(&sizes.spans))
            .filter(|x| holds(x.1) == Some(true));
        let near: BTreeSet<u64> = of.map(|x| x.0).collect();
        let u = self.on.u;
        let facts = facts_given(c).filter(|(place, f)| {
            !read_by(f).is_disjoint(&near) && !u.asked_on_its_way(&at, *place, f)
        });
        let facts: Vec<&AssertData> = facts.map(|x| x.1).collect();
        // How the word is read: a buffer's words are of one kind, and those of another width are no
        // words of it.
        let views = c
            .inputs
            .iter()
            .map(|p| &p.view)
            .chain(c.outputs.iter().map(|o| &o.view));
        let views = views.chain(
            c.events
                .iter()
                .flat_map(|e| e.reads.iter().chain(&e.writes)),
        );
        let read = views
            .flat_map(|v| words_of(v).collect::<Vec<_>>())
            .flat_map(|a| &a.words)
            .map(|x| &x.1);
        let mut kinds = read
            .filter(|w| near.contains(&w.buffer.0) && kind_width(&w.kind) == word.bytes)
            .map(|w| ends(&w.kind));
        let kind = kinds.next().ok_or("a word of no kind")?;
        // Of two kinds of one width only what both have.
        let kind = kinds.try_fold(kind, common).ok_or("a word of two kinds")?;
        let mut all = [0; 8];
        all.get_mut(..own.len())
            .ok_or("a word of more than 8 bytes")?
            .copy_from_slice(&own);
        let raw = i128::from(u64::from_le_bytes(all));
        // A number with a sign lies above the half as so much below 0.
        let value = if raw > kind.1 {
            raw - (1 << (8 * own.len()))
        } else {
            raw
        };
        let range = common(
            (kind.0 - value, kind.1 - value),
            (i64::MIN.into(), i64::MAX.into()),
        );
        let range = range
            .filter(|r| r.0 <= 0 && 0 <= r.1)
            .ok_or("a word outside its kind")?;
        let by: i64 = if range.1 > 0 { 1 } else { -1 };
        let next = u64::from_le_bytes(all)
            .wrapping_add_signed(by)
            .to_le_bytes();
        let mem = [&own[..], &next[..own.len()]].map(|b| self.memory_with(&at, word, b));
        let place = DeviceAddr {
            device,
            offset: word.at,
        };
        let two = Two {
            args: at.args,
            word: (place, word.bytes),
            mem: [&mem[0], &mem[1]],
            by: by.into(),
        };
        let mut out = vec![];
        for f in facts {
            out.extend(two.breaks(f)?);
        }
        Ok(left(range, out))
    }

    fn laid(&mut self, word: Span, bytes: &[u8]) -> R<Vec<Laid>> {
        let (at, u) = (self.on.e.at(self.on.s), self.on.u);
        let mem = self.memory_with(&at, word, bytes);
        let with = At { mem: &mem, ..at };
        let kept = memory::Unit::held(&self.on)
            .into_iter()
            .filter(|h| h.0 == Held::Pool)
            .map(|h| h.2);
        // No launch may write what is laid: a run would put its own numbers there.
        let kept = without(
            &joined(kept.collect()),
            &joined(memory::Unit::may_write(&self.on)),
        );
        let mut rows = vec![];
        for (p, port) in u.contract().inputs.iter().enumerate() {
            let own = both(&joined(u.input(p).to_vec()), &kept);
            let Some(elem) = stored(u, &port.view).filter(|x| floating(*x) && !own.is_empty())
            else {
                continue;
            };
            let then = with.lying(&port.view, Units::Cells, false)?;
            rows.extend(without(&own, &then).into_iter().map(|s| (elem, s)));
        }
        let mut sets = vec![vec![]; if rows.is_empty() { 0 } else { to_usize(LAID) }];
        for (elem, s) in rows {
            let n = elem.bytes();
            if s.bytes % n as u64 != 0 {
                return Err(format!("{s:x?} holds no whole number of {n} bytes"));
            }
            let mut was = vec![];
            memory::Unit::get_each(&mut self.on, &[s], &mut |_, b| {
                was.extend_from_slice(b);
                Ok(())
            })?;
            let largest = elem
                .values(&was)
                .into_iter()
                .filter(|x| x.is_finite())
                .fold(0.0, |m: f64, x| m.max(x.abs()));
            for (set, laid) in (0..).zip(&mut sets) {
                let mut now = vec![0; was.len()];
                for (at, x) in (s.at..).step_by(n).zip(now.chunks_exact_mut(n)) {
                    let number = weighty(at, set, largest);
                    elem.encode_to(number, x);
                    // A format of few numbers may have none so large.
                    if !elem.values(x).iter().all(|x| x.is_finite()) {
                        elem.encode_to(largest.copysign(number), x);
                    }
                }
                laid.push((s, now));
            }
        }
        Ok(sets)
    }

    fn cut(&self, word: Span) -> R<Vec<(u64, i64)>> {
        let own = self
            .uploads
            .iter()
            .find(|x| x.at.gpu == word.gpu && x.at.at <= word.at && word.end() <= x.at.end());
        let own = own.map_or(&[][..], |x| {
            &x.bytes[to_usize(word.at - x.at.at)..][..to_usize(word.bytes)]
        });
        let mut out = vec![];
        for last in self.last_pages().into_iter().filter(|l| l.reached) {
            let Some(page) = last.page.filter(|p| p.gpu == word.gpu) else {
                continue;
            };
            for (border, pages) in cuts((page.at - last.from) / last.stride, last.stride) {
                // The word counts pages, or rows. The addresses say which: with the right one, its
                // rows lie just so many pages lower.
                for each in [1, self.on.e.f.cells as u64] {
                    let by = i64::try_from(pages * each).map_err(|e| e.to_string())?;
                    let Some(low) = beside(own, -by) else {
                        continue;
                    };
                    let (gone, come) = self.moves(word, &low)?;
                    let first = |x: &[Span]| {
                        both(
                            x,
                            &[Span {
                                at: last.from,
                                bytes: page.end() - last.from,
                                ..page
                            }],
                        )
                        .first()
                        .map(|x| x.at)
                    };
                    let there = both(&gone, &[page]).first().map(|x| x.at);
                    if there.is_some()
                        && there == first(&gone)
                        && there
                            .zip(first(&come))
                            .is_some_and(|(a, b)| a - pages * last.stride == b)
                    {
                        out.push((border, by));
                        break;
                    }
                }
            }
        }
        Ok(out)
    }

    fn kept_by(&self, word: Span, bytes: &[u8]) -> R<Vec<Span>> {
        Ok(self.moves(word, bytes)?.0)
    }
}

impl memory::Unit for WithTables<'_, '_, '_> {
    fn name(&self) -> String {
        memory::Unit::name(&self.on)
    }
    fn claims_each_byte(&self) -> bool {
        self.on.claims_each_byte()
    }
    fn launches(&self) -> usize {
        self.on.launches()
    }
    fn held(&self) -> Vec<(Held, String, Span)> {
        self.on.held()
    }
    fn inputs(&self) -> Vec<Span> {
        self.on.inputs()
    }
    fn outputs(&self) -> Vec<Span> {
        self.on.outputs()
    }
    fn may_write(&self) -> Vec<Span> {
        self.on.may_write()
    }
    fn unnamed(&self) -> Vec<Span> {
        self.on.unnamed()
    }
    fn own_pages(&self) -> R<Vec<Span>> {
        self.on.own_pages()
    }
    fn uploaded(&self) -> Vec<Span> {
        self.on.uploaded()
    }
    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
        self.on.get_each(x, f)
    }
    fn get_all(&mut self, x: &[Span]) -> R<Vec<(Span, Vec<u8>)>> {
        self.on.get_all(x)
    }
    fn marked(&mut self, x: &[Span]) -> R<Vec<(Span, u64)>> {
        self.on.marked(x)
    }
    fn odd_ones(&mut self, x: &[Span], odd: &memory::Odd<'_>) -> R<Vec<(usize, u64)>> {
        self.on.odd_ones(x, odd)
    }
    fn put(&mut self, gpu: usize, at: u64, bytes: &[u8]) -> R<()> {
        self.on.put(gpu, at, bytes)
    }
    fn put_all(&mut self, x: &[(Span, Vec<u8>)]) -> R<()> {
        self.on.put_all(x)
    }
    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        self.on.fill(x, byte)
    }
    fn fill_local(&mut self, byte: u8) -> R<bool> {
        self.on.fill_local(byte)
    }
    fn run(&mut self, edit: Option<Edit>) -> R<Ran> {
        self.on.run(edit)
    }
}
