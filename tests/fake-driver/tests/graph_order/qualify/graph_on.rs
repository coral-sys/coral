//! **The graph check on the open server** ([`super::graph`]): a unit of a real step, and the tables
//! of other steps of the same plan, which the server took before it with other requests.
use super::decide::Answer;
use super::graph::{self, Case, Held as Bits, Other, Rig, Tables};
use super::Around;
use crate::card::SORTED;
use crate::engine::own::{Filled, Graphed};
use crate::engine::index::index_words;
use crate::engine::memory_on;
use crate::engine::seen;
use crate::engine::ranges::{both, bytes, joined, without, Span};
use crate::engine::unit::{At, Unit};
use crate::engine::words_on::guard_words;
use crate::engine::{AsGraph, Bytes, Captured, Edit, Engine, Held, How, Ran, Setting};
use crate::{gpu, say};
use coral_oracle::views::never_has_a_member;
use coral_plan_ir::data::{OperandData, OutputData, PortData};
use std::collections::BTreeMap;

type R<T> = Result<T, String>;

struct ServerUnit<'x, 'a, 'f> {
    e: &'x mut Engine<'a, 'f>,
    s: &'x Setting,
    u: &'x Unit,
    /// Of each other set of tables the step whose numbers go with it, and the unit as it is under
    /// it: its facts, and what it may write.
    others: Vec<(&'x Setting, Unit)>,
    /// The one that stands: 0 is `s` with `u`.
    under: usize,
    /// The seconds and the bytes of reading, of writing, and the seconds of launches.
    took: [(f64, usize); 3],
}

impl<'a, 'f> ServerUnit<'_, 'a, 'f> {
    /// The unit with its graph, under the tables that stand. The launches are those of `s`: the
    /// graph was captured with them.
    fn now<'e>(&'e mut self, edits: &'e [Edit]) -> AsGraph<'e, 'a, 'f> {
        let of = self.under.checked_sub(1).and_then(|n| self.others.get(n));
        let (by, u) = of.map_or((self.s, self.u), |x| (x.0, &x.1));
        AsGraph {
            e: self.e,
            by,
            s: self.s,
            u,
            edits,
            filled: Filled::default(),
        }
    }

    fn timed<T>(&mut self, what: usize, bytes: usize, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        let start = std::time::Instant::now();
        let done = f(self);
        self.took[what].0 += start.elapsed().as_secs_f64();
        self.took[what].1 += bytes;
        done
    }
}

fn placed(x: &Bytes) -> (Span, Vec<u8>) {
    (x.at, x.bytes.clone())
}

impl Graphed for ServerUnit<'_, '_, '_> {
    type Graph = Captured;

    fn get(&mut self, at: &[Span]) -> R<Bits> {
        let bytes = at
            .iter()
            .map(|x| usize::try_from(x.bytes).unwrap_or(usize::MAX))
            .sum();
        self.timed(0, bytes, |on| {
            Ok(on.e.get(at)?.into_iter().map(|b| (b.at, b.bytes)).collect())
        })
    }

    fn put(&mut self, x: &[(Span, Vec<u8>)]) -> R<()> {
        let bytes = x.iter().map(|x| x.1.len()).sum();
        self.timed(1, bytes, |on| {
            on.e.put(
                &x.iter()
                    .map(|(at, b)| Bytes {
                        at: *at,
                        bytes: b.clone(),
                    })
                    .collect::<Vec<_>>(),
            )
        })
    }

    fn launches(&mut self) -> R<Ran> {
        self.timed(2, 1, |on| on.now(&[]).launches())
    }

    fn send(&mut self, g: &Captured) -> R<()> {
        self.timed(2, 1, |on| on.e.replay(g))
    }

    fn goes_by_own(&self) -> bool {
        let of = self.under.checked_sub(1).and_then(|n| self.others.get(n));
        gpu::KERNELS_RUN && !of.map_or(self.u, |x| &x.1).own_events().is_empty()
    }

    fn check_after_graph(&mut self) -> R<Ran> {
        self.now(&[]).check_after_graph()
    }
}

impl Rig for ServerUnit<'_, '_, '_> {
    fn capture(&mut self) -> R<Captured> {
        self.e.capture(self.s, self.u, &[])
    }

    fn under(&mut self, n: usize) {
        self.under = n;
    }

    fn gone(&mut self, g: Captured) -> R<()> {
        self.e.release(g)
    }

    fn late(&mut self) -> R<Option<Ran>> {
        match self.e.late(self.s, self.u)? {
            None => Ok(None),
            Some(edit) => self.now(&[edit]).launches().map(Some),
        }
    }
}

/// The bytes of the unit `u` as it is with `up` for tables, the set number `of` ([`On::others`]).
fn tables(u: &Unit, up: Bits, of: usize) -> Tables {
    Tables {
        up,
        results: u.results(),
        writes: u.classes.may_write.clone(),
        of,
    }
}

/// What the unit reads: its ports, and the bytes that no port names.
fn read(u: &Unit) -> Vec<Span> {
    let ports = (0..u.contract().inputs.len()).flat_map(|p| u.input(p));
    joined(
        ports
            .chain(&u.classes.kept)
            .chain(&u.classes.unnamed)
            .copied()
            .collect(),
    )
}

/// **The units before `u` that write the words which its launches read** ([`Unit::for_launches`]),
/// each with what it writes of them, in the plan's order: of each word the last one that writes
/// there ([`graph::last_writers`]), and what none of them writes.
///
/// What a unit may write is known before anything runs. What it reads is not: an attention may go
/// by a list that a launch makes, and nobody has made that list for the step `o`. So only the
/// makers are worked out whole.
///
/// `handed`: what the step before a drafter's passes left them, which no unit of theirs makes
/// ([`graph::handed_on`]).
///
/// # Errors
/// A unit that cannot be worked out.
fn makers(
    e: &Engine<'_, '_>,
    o: &Setting,
    u: &Unit,
    handed: &[Span],
) -> R<(graph::Makers, Vec<Span>)> {
    let mut before: Vec<usize> = e.units(o).into_iter().filter(|n| *n < u.unit).collect();
    // Their numbers are the plan's order.
    before.sort_unstable();
    let at = without(&joined(u.for_launches.clone()), handed);
    graph::last_writers(&at, &before, &mut |n| {
        Ok(e.unit_to_pass(o, n)?.classes.may_write)
    })
}

/// **The words that an earlier unit makes for the launches of `u` alone, as it makes them in the
/// step `o`** ([`makers`]). They are made of the step's tables, so with another step's tables those
/// of this one are wrong, and a fact ties the two. The last unit before `u` that writes them is
/// run under the tables of `o`, and its memory put back. Or why they cannot be made for `o`: no
/// unit writes them, or one that does reads more than the step's uploads, and what stands there now
/// is of this step. Then the question is not asked of `u`, and the run goes on.
///
/// # Errors
/// A run that failed.
fn scheduled(
    e: &mut Engine<'_, '_>,
    o: &Setting,
    u: &Unit,
    handed: &[Span],
) -> R<Result<Bits, String>> {
    let (makers, left) = makers(e, o, u, handed)?;
    if !left.is_empty() {
        return Ok(Err(format!(
            "no unit before unit {} makes {left:?}, which its launches read",
            u.unit
        )));
    }
    if makers.is_empty() {
        return Ok(Ok(vec![]));
    }
    let up = e.tables(o);
    let sent = joined(up.iter().map(|x| x.at).collect());
    let mut out = vec![];
    for (n, makes) in makers {
        let maker = e.unit(o, n)?;
        let more = without(&joined([read(&maker), maker.made.clone()].concat()), &sent);
        if !more.is_empty() {
            return Ok(Err(format!(
                "unit {n} makes words for the launches of unit {} of more than the step's tables: {} bytes, and what stands there now is of this step",
                u.unit,
                bytes(&more)
            )));
        }
        say(&format!(
            "GRAPH unit {}: unit {n} makes {} bytes of the words that its launches read",
            u.unit,
            bytes(&makes)
        ));
        if !gpu::KERNELS_RUN {
            continue;
        }
        let kept = e.get(&joined(
            [maker.classes.may_write.clone(), sent.clone()].concat(),
        ))?;
        e.put(&up)?;
        let ran = e.run(o, &maker, How::Launches, &[]);
        let made = e.get(&makes);
        e.put(&kept)?;
        ran?.whole()?;
        out.extend(made?.iter().map(placed));
    }
    Ok(Ok(out))
}

/// Where each port of `u` and each of its outputs lies.
fn places(u: &Unit) -> Vec<&[Span]> {
    let ports = (0..u.contract().inputs.len()).map(|p| u.input(p));
    ports
        .chain((0..u.contract().outputs.len()).map(|o| u.output(o)))
        .collect()
}

/// **The tables of the step `s` that still stand**, by name and place, with `up` for its uploads. A
/// plan uses its storage again: where a late unit has a result of the units before it, an early one
/// had a table.
fn standing(e: &mut Engine<'_, '_>, s: &Setting, up: &Bits) -> R<Vec<(String, Vec<Span>)>> {
    let mut out: BTreeMap<String, Vec<Span>> = BTreeMap::new();
    for (name, x) in e.members(s) {
        let sent = graph::cut(up, &[x]);
        let at: Vec<Span> = sent.iter().map(|b| b.0).collect();
        if !at.is_empty() && e.get(&at)?.iter().map(placed).eq(sent) {
            out.entry(name).or_default().extend(at);
        }
    }
    Ok(out.into_iter().collect())
}

/// What `u` reads of the uploads of `s`: its index words with those of its guards, the tables that
/// its launches are given and no view goes by, as the lists of whole blocks, and what lies there of
/// its ports.
fn reads_and_ports(e: &Engine<'_, '_>, s: &Setting, u: &Unit) -> R<[Vec<Span>; 3]> {
    let (at, c) = (e.at(s), u.contract());
    let mut index: Vec<Span> = index_words(&at, c, &BTreeMap::new())?
        .into_values()
        .flat_map(|x| x.words)
        .collect();
    index.extend(guard_words(&at, c)?);
    let ports: Vec<Span> = (0..c.inputs.len())
        .flat_map(|p| u.input(p))
        .copied()
        .collect();
    let known = joined([index.clone(), ports.clone()].concat());
    let given = without(&joined(u.given().to_vec()), &known);
    let sent = joined(at.uploads.to_vec());
    Ok([index, given, ports].map(|x| both(&joined(x), &sent)))
}

/// The outputs that hold one value on two GPUs, computed or handed on from an input: of one format,
/// and each in the order of its points.
fn same(at: &At<'_>, u: &Unit) -> R<Vec<[Vec<Span>; 2]>> {
    let of = |o: &OutputData| match o.source {
        OperandData::Body(n) => Some((false, n, o.view.codec)),
        // One GPU's words that a collective brings to both.
        OperandData::Input(n) => Some((true, n, o.view.codec)),
        OperandData::Carry { .. } | OperandData::Extended { .. } => None,
    };
    let mut seen: BTreeMap<_, Vec<Span>> = BTreeMap::new();
    let mut out = vec![];
    for o in &u.contract().outputs {
        let Some(value) = of(o) else { continue };
        let runs: Vec<Span> = at.cells(&o.view)?.into_iter().map(|c| c.2).collect();
        let Some(gpu) = runs.first().map(|r| r.gpu) else {
            continue;
        };
        match seen.get(&value) {
            Some(first) if first.first().is_some_and(|f| f.gpu != gpu) => {
                out.push([first.clone(), runs])
            }
            Some(_) => {}
            None => {
                seen.insert(value, runs);
            }
        }
    }
    Ok(out)
}

/// The list of [`SORTED`] that a launch of `u` fills.
fn sorted(e: &Engine<'_, '_>, s: &Setting, u: &Unit) -> Vec<Span> {
    let name = SORTED.map(|s| format!("Shared({:?})", s[0]));
    let lists = e
        .buffers(s)
        .into_iter()
        .filter(|b| Some(&b.0) == name.as_ref())
        .map(|b| b.1)
        .collect();
    both(&joined(lists), &u.classes.may_write)
}

/// By GPU, the inputs of `u` there that hold floating numbers and lie in no weight; `None` where
/// the contract has no input. That is the contract's to say, by the buffers of its ports: one that
/// this step alone leaves empty is an input all the same, and the question of its part stays open
/// by its name.
fn parts(at: &At<'_>, u: &Unit, weights: &[Span]) -> Vec<Option<Vec<Span>>> {
    let floating = |id: &str| ["f16", "f32", "fp8"].iter().any(|x| id.contains(x));
    let ports = || u.contract().inputs.iter().enumerate();
    let of = ports().filter(|(_, p)| u.format(&p.view).is_some_and(|f| floating(&f.id)));
    let all = without(
        &joined(of.flat_map(|(n, _)| u.input(n)).copied().collect()),
        weights,
    );
    let on_gpu = |b: usize, gpu: usize| {
        at.args
            .base
            .get(b)
            .is_some_and(|x| x.device == at.first_row + gpu as u64)
    };
    let named = |p: &PortData, gpu| {
        p.view
            .cells
            .iter()
            .any(|c| usize::try_from(c.buffer.0).is_ok_and(|b| on_gpu(b, gpu)))
    };
    let gives = |gpu: usize| ports().any(|(_, p)| !never_has_a_member(p) && named(p, gpu));
    let on =
        |gpu: usize| gives(gpu).then(|| all.iter().filter(|x| x.gpu == gpu).copied().collect());
    (0..u.calls.len()).map(on).collect()
}

/// **Asks unit `u` at the setting `s`, whose inputs are in place, and puts its memory back.**
///
/// # Errors
/// A call that failed: the run is broken.
pub fn check(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit, around: &Around) -> R<Answer> {
    let start = std::time::Instant::now();
    let first: Bits = e.tables(s).iter().map(placed).collect();
    let mut reads = vec![read(u)];
    let mut stand: Bits = e.get(&u.for_launches)?.iter().map(placed).collect();
    let made = e.get(&u.made)?;
    let others = match &around.others {
        Err(why) => Err(why.clone()),
        Ok(all) => match all.iter().find(|o| o.plan != s.plan) {
            Some(o) => Err(format!("another step ran by plan {}", o.plan)),
            None => Ok(all.as_slice()),
        },
    };
    let named = standing(e, s, &first)?;
    let place = |name: &String| {
        named
            .iter()
            .filter(|n| n.0 == *name)
            .flat_map(|n| n.1.clone())
            .collect::<Vec<_>>()
    };
    // A table that no launch goes by stands in the facts of the contract alone: whether a graph
    // kept it is no question. Asked here again, with the kernels that stand now, and for each other
    // step by the launches under its tables ([`Other::not_given`]).
    let (blind, _) = memory_on::gone_by(&mut memory_on::On { e: &mut *e, s, u }, &[])?;
    let gone = |name: &String, not_given: &[Span]| {
        let at = place(name);
        !at.is_empty() && at.iter().all(|x| blind.has(x) && seen::lies(x, not_given))
    };
    // Of each other step its uploads, the unit there, and the unit's tables with whether they
    // differ.
    let mut there = vec![];
    for o in others.iter().copied().flatten() {
        let (up, its): (Bits, _) = (e.tables(o).iter().map(placed).collect(), e.unit(o, u.unit)?);
        reads.push(read(&its));
        let ([index, given, ports], [more, more_given, beside]) =
            (reads_and_ports(e, s, u)?, reads_and_ports(e, o, &its)?);
        let given = [given, more_given].concat();
        let index = [index, more, given.clone()].concat();
        let ports = [ports, beside].concat();
        let now: Bits = e.get(&joined(ports.clone()))?.iter().map(placed).collect();
        let none = bytes(&graph::uncovered(&named, &index, &ports, &first, &now));
        let words = [index.clone(), ports].concat();
        let tables = graph::unlike(&named, &words, &first, &up);
        // One request's rows begin at 0 in every step: a table that says so is the right one,
        // however old.
        let alone = s.rows.len() == 1 && o.rows.len() == 1;
        let zero = |x: &&(String, bool)| {
            let read = both(&joined(place(&x.0)), &joined(words.clone()));
            alone
                && !read.is_empty()
                && graph::cut(&first, &read)
                    .iter()
                    .all(|b| b.1.iter().all(|b| *b == 0))
        };
        let not_given = its.not_given(&e.at(o));
        let (zeros, alike): (Vec<_>, Vec<_>) = tables
            .iter()
            .filter(|x| !x.1 && !gone(&x.0, &not_given))
            .partition(zero);
        let names =
            |x: Vec<&(String, bool)>| x.into_iter().map(|x| x.0.clone()).collect::<Vec<_>>();
        let same = [names(zeros), names(alike)];
        there.push((o, up, its, tables, none, same, [index, given]));
    }
    // Of a drafter's passes what the step before them handed on goes with its tables, or the
    // question is not asked.
    let used = joined(reads.concat());
    let handed = |e: &mut Engine<'_, '_>, o: &Setting| {
        let of = |e: &Engine<'_, '_>, s: &Setting| e.handed_on(s).iter().map(placed).collect();
        let (mine, theirs): (Bits, Bits) = (of(e, s), of(e, o));
        graph::handed_on(&mine, &theirs, [&used, &around.written], |at| {
            Ok(e.get(at)?.iter().map(placed).collect())
        })
    };
    let own = match handed(e, s) {
        Ok([own, _]) => own,
        Err(why) => return Ok(Answer::NotAsked(why)),
    };
    let at_hand = joined(own.iter().map(|b| b.0).collect());
    stand.extend(own.iter().cloned());
    let mine: Vec<Span> = joined(
        there
            .iter()
            .flat_map(|t| &t.3)
            .flat_map(|x| place(&x.0))
            .collect(),
    );
    let (mut cases, mut under) = (vec![], Vec::<(&Setting, Unit)>::new());
    // Why the tables of a step were not laid.
    let mut broken: Option<String> = None;
    let mut refused = |why: String| {
        let why = format!("the tables of the other step cannot be laid whole: {why}");
        say(&format!("GRAPH unit {}: {why}", u.unit));
        broken.get_or_insert(why);
    };
    for (o, up, its, tables_of, none, [zeros, alike], [index, given]) in there {
        let mut theirs = match scheduled(e, o, &its, &at_hand)? {
            Ok(theirs) => theirs,
            Err(why) => {
                refused(why);
                continue;
            }
        };
        match handed(e, o) {
            Ok([_, more]) => {
                if !more.is_empty() {
                    let others = own.iter().zip(&more).filter(|(a, b)| a != b).count();
                    say(&format!(
                        "GRAPH unit {}: with them {} bytes that the other step handed on to the drafter's passes, {others} of {} pieces unlike this step's",
                        u.unit,
                        bytes(&at_hand),
                        more.len()
                    ));
                }
                theirs.extend(more);
            }
            Err(why) => {
                refused(why);
                continue;
            }
        }
        if gpu::KERNELS_RUN {
            // With the step's own tables, and what else earlier units made as it stands: no launch
            // goes by a schedule that nobody asked.
            let laid = theirs.iter().map(|(at, b)| Bytes {
                at: *at,
                bytes: b.clone(),
            });
            let mem = e.words_in(
                &e.tables(o)
                    .into_iter()
                    .chain(made.clone())
                    .chain(laid)
                    .collect::<Vec<_>>(),
            );
            let asked = its.ask(&At {
                mem: &mem,
                ..e.at(o)
            });
            if let Err(why) = asked {
                refused(format!("the words that earlier units made: {why}"));
                continue;
            }
        }
        let (mut kept, mut open) = (vec![], vec![]);
        if none > 0 {
            let name = format!("{none} bytes of tables that the unit reads");
            open.push((name, "no table that still stands holds them".to_string()));
        }
        let zeros: Vec<_> = zeros
            .into_iter()
            .map(|x| (x, "it holds 0 alone in both steps, each of one request"))
            .collect();
        // Where each request has one row, the rows begin at 0, 1, 2 and so on, whoever they are of.
        let why = if s.rows.iter().chain(&o.rows).all(|r| r.end - r.start == 1) {
            "the unit reads the same words there in both steps, and each request of both has one row"
        } else {
            "the unit reads the same words there in both steps"
        };
        let alike = alike.into_iter().map(|x| (x, why)).chain(zeros).collect();
        let unlike = tables_of
            .iter()
            .filter(|x| x.1)
            .map(|x| (x.0.clone(), graph::cut(&first, &joined(place(&x.0)))));
        let not_given = its.not_given(&e.at(o));
        let (of_facts, unlike): (Vec<(String, Bits)>, Vec<_>) =
            unlike.partition(|x| gone(&x.0, &not_given));
        let of_facts: Bits = of_facts.into_iter().flat_map(|x| x.1).collect();
        let its_up = [graph::cut(&up, &mine), theirs.clone()].concat();
        let laid = joined(its_up.iter().map(|x| x.0).collect());
        let under_laid = |laid: &[Span]| {
            let words: Vec<Bytes> = graph::stands(&up, &first, &index, laid)
                .into_iter()
                .map(|(at, bytes)| Bytes { at, bytes })
                .collect();
            e.unit_under(o, u.unit, &words)
        };
        if let Err(why) = under_laid(&laid) {
            refused(why);
            continue;
        }
        let stood = graph::stands(&up, &first, &index, &laid);
        let names: Vec<_> = tables_of.iter().map(|x| &x.0).collect();
        say(&format!(
            "GRAPH unit {}: of the other step are laid {names:?}",
            u.unit
        ));
        // Planted: this step's lists beside the other's tables. Where a fact ties the two, that is
        // no step, and it is told here that the facts say so.
        let lists = both(&joined(given), &laid);
        if graph::cut(&first, &lists) != graph::cut(&up, &lists) {
            let said = match under_laid(&without(&laid, &lists)) {
                Err(why) => format!("are refused: {why}"),
                Ok(_) => "break no entry fact".to_string(),
            };
            say(&format!(
                "GRAPH unit {}: planted, its own lists under the tables of the other step {said}",
                u.unit
            ));
        }
        for (i, a) in unlike.iter().enumerate() {
            for b in &unlike[i..] {
                let (name, old) = if a.0 == b.0 {
                    (a.0.clone(), a.1.clone())
                } else {
                    (
                        format!("{} and {}", a.0, b.0),
                        [a.1.clone(), b.1.clone()].concat(),
                    )
                };
                // A table may be tied by a fact to one that no launch sees, as the pages of a
                // request to its length. With the old one of those beside it the facts can hold,
                // and the launches read the same.
                let ways = [
                    Some(old.clone()),
                    (!of_facts.is_empty()).then(|| [old, of_facts.clone()].concat()),
                ];
                let found = ways.into_iter().flatten().find_map(|old| {
                    let all: Vec<Bytes> = stood
                        .iter()
                        .chain(&old)
                        .map(|(at, b)| Bytes {
                            at: *at,
                            bytes: b.clone(),
                        })
                        .collect();
                    let with = e.unit_under(o, u.unit, &all).ok()?;
                    // Under the mixed tables too no launch may be given one of those.
                    let not_given = with.not_given(&At {
                        mem: &e.words_in(&all),
                        ..e.at(o)
                    });
                    of_facts
                        .iter()
                        .all(|x| seen::lies(&x.0, &not_given))
                        .then_some((with, old, all))
                });
                // Tables that break an entry fact could send a kernel to a wild address: those are
                // not run.
                let Some((with, old, all)) = found else {
                    // The only table that the unit reads other words in: with it kept the unit
                    // reads what it reads in the first step, whose facts hold. So it may run, as
                    // with all of them kept. The slots of a cache write are such a table: its facts
                    // tie them to the block table, the lengths and the starts, and no launch is
                    // given those.
                    if unlike.len() == 1 {
                        kept.push((
                            name,
                            tables(u, [graph::cut(&first, &mine), stand.clone()].concat(), 0),
                        ));
                        continue;
                    }
                    let why =
                        "an entry fact or a view breaks beside the other tables, so it was not run";
                    open.push((name, why.to_string()));
                    continue;
                };
                // Two that are kept together matter where one makes up for the other: the unit then
                // reads and gives the very bytes that it should. Else the second adds nothing, and
                // with sixteen tables there are 120 of them. Two that an earlier step left open are
                // asked all the same.
                let left = cases
                    .iter()
                    .any(|c: &Other| c.open.iter().any(|x| x.0 == name));
                if a.0 != b.0 && !left && places(&with) != places(&its) {
                    continue;
                }
                // The schedule of the step whose tables these are, but where a fact ties it to the
                // one that was kept: then the first step's, which is as good a one.
                let fits = |x: &&Bits| {
                    let laid = x.iter().map(|(at, b)| Bytes {
                        at: *at,
                        bytes: b.clone(),
                    });
                    let mem = e.words_in(
                        &all.iter()
                            .chain(&made)
                            .cloned()
                            .chain(laid)
                            .collect::<Vec<_>>(),
                    );
                    stand.is_empty()
                        || !gpu::KERNELS_RUN
                        || with
                            .ask(&At {
                                mem: &mem,
                                ..e.at(o)
                            })
                            .is_ok()
                };
                let Some(schedule) = [&theirs, &stand].into_iter().find(fits) else {
                    open.push((
                        name,
                        "an entry fact breaks beside either step's schedule, so it was not run"
                            .to_string(),
                    ));
                    continue;
                };
                reads.push(read(&with));
                kept.push((
                    name,
                    tables(
                        &with,
                        [its_up.clone(), schedule.clone(), old].concat(),
                        under.len() + 1,
                    ),
                ));
                under.push((o, with));
            }
        }
        let not_given = (!of_facts.is_empty()).then(|| {
            tables(
                &its,
                [its_up.clone(), of_facts.clone()].concat(),
                under.len() + 1,
            )
        });
        let tables = tables(&its, its_up, under.len() + 1);
        under.push((o, its));
        cases.push(Other {
            tables,
            not_given,
            kept,
            unlike: unlike.into_iter().map(|x| x.0).collect(),
            alike,
            open,
        });
    }
    let weights = e
        .held(s)
        .into_iter()
        .filter(|h| h.0 == Held::Weight)
        .map(|h| h.2)
        .collect();
    let weights: Vec<Span> = joined(weights);
    if let Some(why) = broken.filter(|_| cases.is_empty()) {
        return Ok(Answer::NotAsked(why));
    }
    let case = Case {
        first: tables(u, [graph::cut(&first, &mine), stand].concat(), 0),
        others: others.map(|_| cases),
        reads: without(&joined(reads.concat()), &weights),
        same: same(&e.at(s), u)?,
        sorted: sorted(e, s, u),
        ranks: e.has_collective(s, u)?,
        parts: parts(&e.at(s), u, &weights),
        written_over: [u]
            .into_iter()
            .chain(under.iter().map(|x| &x.1))
            .flat_map(|u| u.written_over.clone())
            .collect(),
    };
    let (walked, sets) = (
        start.elapsed().as_secs_f64(),
        case.others
            .iter()
            .flatten()
            .map(|o| o.kept.len())
            .sum::<usize>(),
    );
    let mut on = ServerUnit {
        e,
        s,
        u,
        others: under,
        under: 0,
        took: Default::default(),
    };
    let answer = graph::ask(&mut on, &case);
    let gb = |x: (f64, usize)| format!("{:.1} s for {:.2} GB", x.0, x.1 as f64 / 1e9);
    let [read, written, run] = on.took;
    say(&format!(
        "GRAPH unit {}: {walked:.1} s for its bytes and {sets} sets of kept tables; read {}, written {}; {} runs {:.1} s",
        u.unit,
        gb(read),
        gb(written),
        run.1,
        run.0
    ));
    answer
}
