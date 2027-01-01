//! **The values' check on the open server** ([`super::values`]): one unit of a real step's plan,
//! with its ports, outputs and facts read from its contract.
use super::coded;
use super::largest::largest as largest_in;
use super::ranges::{both, joined, Span};
use super::tied::{self, facts, rules, Rule, Says, Step};
use super::unit::{point_of, word_buffers, At, Items, Unit, EXTENDED};
use super::values::copies::{self, Copies, Stood};
use super::values::tape::{Recorder, Written};
use super::values::places::{self, FirstBytes, Place};
use super::values::{
    self,
    runs::{Carried, State},
    Out, Port, Said, Shape, Stop, Tie, Tied,
};
use super::{Bytes, Engine, How, Setting, R};
use crate::gpu;
use coral_oracle::views::{never_has_a_member, same_for_every_item};
use coral_oracle::fused::UnitStep;
use coral_oracle::judge::stored::Elem;
use coral_oracle::oracle::OpArg;
use coral_oracle::unit::NOT_ASKED;
use coral_plan_ir::data::{
    kind_width, AffineData, AssertData, ContractData, DeviceKindData, LinearData, OperandData,
    PinData, PortData, VarData, ViewData, WordData,
};
use coral_plan_ir::ids::ParamIx;
use coral_plan_analysis::args::{affine_at, linear_at};
use coral_plan_analysis::byte_memory::ByteMemory;
use coral_tester_facts::int_facts::ints_ok;
use coral_spec::model::value::WordKindData;
use super::words::weighty;
use std::collections::{BTreeMap, BTreeSet};
use std::iter;

/// Unit `u` of the setting `s`.
struct ServerUnit<'x, 'a, 'f> {
    e: &'x mut Engine<'a, 'f>,
    s: &'x Setting,
    u: &'x Unit,
    /// The step's tables, where this check gave some items other places ([`On::other_places`]).
    moved: Option<ByteMemory>,
    /// Where the ports' numbers stand once more, on the other GPUs: what is written for a port goes
    /// there too.
    copies: Copies,
}

/// An item that gets another place, how far its tied word goes with it, and the word of the place
/// with its new number.
type Moved = (usize, i64, (Span, Vec<u8>));

fn to_usize(x: u64) -> R<usize> {
    usize::try_from(x).map_err(|e| e.to_string())
}

/// Whether `a` is 1 in every step.
fn is_one(a: &AffineData) -> bool {
    let LinearData {
        constant,
        terms,
        stride_terms,
    } = &a.linear;
    *constant == 1 && terms.is_empty() && stride_terms.is_empty() && a.words.is_empty()
}

fn arg(a: &OperandData) -> R<OpArg> {
    match a {
        OperandData::Input(p) => Ok(OpArg::Input(to_usize(*p)?)),
        OperandData::Body(j) => Ok(OpArg::Body(to_usize(*j)?)),
        // The port that a run starts from. Where an item goes on from another is said beside
        // ([`On::carried`]).
        OperandData::Carry { init, .. } => Ok(OpArg::Input(to_usize(*init)?)),
        OperandData::Extended { .. } => Err(EXTENDED.into()),
    }
}

/// The number `p` of the step's frame.
fn param(at: &At<'_>, p: u64) -> Option<i64> {
    let of = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(p)))],
        stride_terms: vec![],
    };
    linear_at(at.args, &[], &of)
}

/// What `rules` say at item `item`: `own` is the port's word there.
fn tie(at: &At<'_>, rules: &[Rule], item: usize) -> R<Tie> {
    let point = [i64::try_from(item).map_err(|e| e.to_string())?];
    let value = |a: &AffineData| {
        affine_at(at.mem, at.args, &point, a).ok_or(format!("item {item}: a fact without a value"))
    };
    let word = |w: &WordData| {
        value(&AffineData {
            linear: LinearData {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![(1, w.clone())],
        })
    };
    let (mut range, mut with) = ((i64::MIN, i64::MAX), None::<(&WordData, &WordData)>);
    for r in rules {
        let mut holds = true;
        for g in &r.guards {
            holds &= value(g)? >= 0;
        }
        match &r.says {
            _ if !holds => {}
            Says::Least(n) => range.0 = range.0.max(*n),
            Says::Most(n) => range.1 = range.1.min(*n),
            Says::With { own, other } => match with {
                Some((_, o)) if tied::word(o) != tied::word(other) => {
                    return Err(format!("item {item}: its word goes with two tables"));
                }
                _ => with = Some((own, other)),
            },
        }
    }
    let (own, other) = with.ok_or(format!("item {item}: no fact says what goes with its word"))?;
    let elem = elem_of(&other.kind)?;
    let other_at = word_at(at, &point, other).map_err(|why| format!("item {item}: {why}"))?;
    Ok(Tie {
        other: other_at,
        elem,
        above: word(other)? - word(own)?,
        range,
    })
}

/// Where the word `w` of the item at `point` lies.
fn word_at(at: &At<'_>, point: &[i64], w: &WordData) -> R<Span> {
    let bytes = kind_width(&w.kind);
    let index = linear_at(at.args, point, &w.index).and_then(|i| u64::try_from(i).ok());
    let (whole, index) = at
        .whole(w.buffer.0)
        .zip(index)
        .ok_or("a word of the step without a place")?;
    Ok(Span {
        gpu: whole.gpu,
        at: whole.at + index * bytes,
        bytes,
    })
}

fn elem_of(kind: &WordKindData) -> R<Elem> {
    match kind {
        WordKindData::I32 => Ok(Elem::I32),
        WordKindData::I64 => Ok(Elem::I64),
        WordKindData::U32 => Ok(Elem::U32),
        _ => Err("a word of another width goes with a port's".into()),
    }
}

impl<'x, 'a, 'f> ServerUnit<'x, 'a, 'f> {
    fn new(e: &'x mut Engine<'a, 'f>, s: &'x Setting, u: &'x Unit) -> Self {
        ServerUnit {
            e,
            s,
            u,
            moved: None,
            copies: Copies::default(),
        }
    }

    /// Whether every item reads the same bytes of `p`, as of a weight. The one item of a contract
    /// that only brings bytes to other GPUs reads them all too, and they are its own numbers.
    fn is_shared(&self, p: &PortData) -> bool {
        let c = self.u.contract();
        same_for_every_item(p) && !(c.body.is_empty() && is_one(&c.items))
    }

    /// The places of port `p` by item, or the one that all items have.
    fn places_of(&self, p: &PortData) -> R<Vec<Place>> {
        if self.is_shared(p) {
            return Ok(vec![self.of_all(&p.view)?.into()]);
        }
        let items = usize::try_from(self.u.items).map_err(|e| e.to_string())?;
        self.by_item(&p.view, items)
    }

    /// The ports that are copies on another GPU, each with the port that it copies.
    fn copied(&self) -> R<Vec<(usize, &PortData, usize, &PortData)>> {
        let ports = &self.u.contract().inputs;
        let mut out = vec![];
        for (n, p) in ports.iter().enumerate() {
            if let Some(of) = p.mirror {
                let of = to_usize(of)?;
                let q = ports.get(of).ok_or("a copy of no port")?;
                out.push((n, p, of, q));
            }
        }
        Ok(out)
    }

    /// Where the numbers of the ports stand once more ([`Copies`]).
    fn find_copies(&self) -> R<Copies> {
        let mut out = Copies::default();
        for (n, p, of, q) in self.copied()? {
            let why = |why: String| format!("port {n}, the copy of port {of}: {why}");
            if self.elem(&p.view)? != self.elem(&q.view)? {
                return Err(why("its numbers have another format".into()));
            }
            if never_has_a_member(p) && never_has_a_member(q) {
                continue;
            }
            out.add(&self.places_of(q)?, &self.places_of(p)?)
                .map_err(why)?;
        }
        out.check()?;
        Ok(out)
    }

    /// **Finds the copies, and that they are alike**; else what the check says of the unit, a
    /// fault. What it gives has to be put back behind the question: on a pretend card no kernel
    /// made the copies, so they are laid alike first, and all but the comparison is tried there.
    fn copies_alike(&mut self) -> Result<Result<Stood, Said>, Stop> {
        let copies = self.find_copies()?;
        let unlike = copies.unlike(self)?;
        let stood = match unlike {
            None => Ok(vec![]),
            Some(fault) if gpu::KERNELS_RUN => Err(Said {
                faults: vec![fault],
                ..Said::default()
            }),
            Some(why) => {
                crate::say(&format!(
                    "VALUES: unit {}: no kernel made the copies here, so they are laid alike: {why}",
                    self.u.unit
                ));
                Ok(copies.lay_alike(self).map_err(Stop::Broken)?)
            }
        };
        self.copies = copies;
        Ok(stood)
    }

    /// Has `check` ask the unit with the copies known, once they are alike.
    fn with_copies(
        &mut self,
        check: impl FnOnce(&mut Self) -> Result<Said, Stop>,
    ) -> Result<Said, Stop> {
        let stood = match self.copies_alike()? {
            Ok(stood) => stood,
            Err(said) => return Ok(said),
        };
        let said = check(self);
        self.write(&stood).map_err(Stop::Broken)?;
        said
    }

    /// The control of the copies in a run whose judge comes later: that judge has the launches of
    /// the check alone, so what the control says is told here. One that saw nothing is an answer
    /// now, as a fault is.
    fn controlled_now(&mut self, said: Result<Said, Stop>) -> R<Result<Said, Stop>> {
        if said != Err(Stop::Later) || !gpu::KERNELS_RUN {
            return Ok(said);
        }
        let mut control = Said::default();
        self.one_copy_alone(&mut control)?;
        for line in &control.caught {
            crate::say(&format!("VALUES: unit {}: {line}", self.u.unit));
        }
        if control.faults.is_empty() && control.missed.is_empty() {
            return Ok(said);
        }
        Ok(Ok(control))
    }

    /// Asks the control of the copies ([`copies::one_copy_alone`]) of the ports that hold floating
    /// numbers.
    fn one_copy_alone(&mut self, said: &mut Said) -> R<()> {
        let mut by_gpu: BTreeMap<usize, Vec<(Elem, Span)>> = BTreeMap::new();
        for (_, p, _, _) in self.copied()? {
            let elem = self.elem(&p.view)?;
            if !elem.is_floating() || elem == Elem::Scaled || never_has_a_member(p) {
                continue;
            }
            let places = self.places_of(p)?;
            let all = places::each_list(&places).into_iter().flatten().copied();
            for s in joined(all.collect()) {
                by_gpu.entry(s.gpu).or_default().push((elem, s));
            }
        }
        if by_gpu.is_empty() {
            return Ok(());
        }
        let results = (0..self.u.contract().outputs.len()).flat_map(|o| self.u.output(o).to_vec());
        let results = joined(results.collect());
        let together = self.e.has_collective(self.s, self.u)?;
        let made = |elem: Elem| {
            (0..copies::MADE as u64)
                .flat_map(|k| elem.encode(weighty(k, 0, 1.0)))
                .collect()
        };
        copies::one_copy_alone(self, &by_gpu, &results, (&made, together), said)
    }

    fn at(&self) -> At<'_> {
        let at = self.e.at(self.s);
        match &self.moved {
            Some(mem) => At { mem, ..at },
            None => at,
        }
    }

    /// The index words of the contract that the step uploaded.
    fn index_words(&self) -> Vec<Span> {
        let at = self.at();
        let up = |x: &Span| {
            at.uploads
                .iter()
                .any(|u| u.gpu == x.gpu && u.at <= x.at && x.end() <= u.end())
        };
        word_buffers(self.u.contract())
            .into_iter()
            .filter_map(|b| at.whole(b))
            .filter(up)
            .collect()
    }

    /// **Which items get another place**, how far their tied word goes with it, and the word of the
    /// place with its new number, for port `p`, whose place is `place`: of the items beside each
    /// other that read one list the second half gets the highest place that the facts allow, or the
    /// lowest where that is their own.
    fn places_moved(&self, p: &PortData, place: &tied::Place, items: usize) -> R<Vec<Moved>> {
        let at = self.at();
        let lists = self.by_item(&p.view, items)?;
        let mut out = vec![];
        let mut from = 0;
        while from < lists.len() {
            let n = lists[from..]
                .iter()
                .take_while(|x| **x == lists[from])
                .count();
            let half = if lists[from].is_empty() {
                from + n
            } else {
                from + n.div_ceil(2)
            };
            for item in half..from + n {
                let point = [i64::try_from(item).map_err(|e| e.to_string())?];
                let value = |w: &WordData| {
                    let linear = LinearData {
                        constant: 0,
                        terms: vec![],
                        stride_terms: vec![],
                    };
                    let one = AffineData {
                        linear,
                        words: vec![(1, w.clone())],
                    };
                    affine_at(at.mem, at.args, &point, &one)
                        .ok_or(format!("item {item}: its place has no value"))
                };
                let old = value(&place.word)?;
                let new = if old == place.most {
                    place.least
                } else {
                    place.most
                };
                let own = elem_of(&place.word.kind)?.encode(new as f64);
                out.push((
                    item,
                    place.by * (new - old),
                    (word_at(&at, &point, &place.word)?, own),
                ));
            }
            from += n;
        }
        Ok(out)
    }

    /// **Rows of two places beside each other, in every step.** Where each item finds the numbers
    /// of a port by a word of the step, as the place of the value that it reads, a step may have
    /// one value alone, and on whichever place the session gave it. So the second half of a value's
    /// rows gets the store's last place here, or the first where that is its own, by the contract's
    /// own facts; what goes with it goes along, other numbers are written there, and the facts are
    /// asked again. Gives what stood there. Nothing for a unit without such a port.
    ///
    /// # Errors
    /// Why it could not be laid, such as a fact that does not hold with it, once all stands again
    /// as it was; and memory that nobody could put back.
    fn other_places(&mut self) -> Result<Stood, Stop> {
        let mut stood: Stood = vec![];
        let laid = self.lay_places(&mut stood);
        let holds = |on: &mut Self| {
            values::Unit::check_facts(on).map_err(|why| {
                format!("another place of the store is laid, and a fact does not allow it: {why}")
            })
        };
        match laid.and_then(|()| {
            if stood.is_empty() {
                Ok(())
            } else {
                holds(self)
            }
        }) {
            Ok(()) => Ok(stood),
            Err(why) => {
                self.put_back(stood).map_err(Stop::Broken)?;
                Err(why.into())
            }
        }
    }

    /// See [`On::other_places`]: what stood goes into `stood` before anything is written over it.
    fn lay_places(&mut self, stood: &mut Stood) -> R<()> {
        let c = self.u.contract();
        let facts = facts(c);
        let items = usize::try_from(self.u.items).map_err(|e| e.to_string())?;
        // The word that goes with an item's own.
        let mut with = None;
        for p in &c.inputs {
            let at = self.at();
            let param = |p| param(&at, p);
            let step = Step {
                items: self.u.items,
                param: &param,
            };
            let Some(own) = tied::by_facts_alone(&step, c, p) else {
                continue;
            };
            let None = tied::tied_somehow(&step, c, p) else {
                continue;
            };
            let Ok(rules) = rules(&facts, &own) else {
                continue;
            };
            let other = rules.iter().find_map(|r| {
                if let Says::With { other, .. } = &r.says {
                    Some(other.clone())
                } else {
                    None
                }
            });
            let Some(other) = other else { continue };
            with = Some((
                other,
                (0..items)
                    .map(|t| tie(&at, &rules, t))
                    .collect::<R<Vec<_>>>()?,
            ));
        }
        let Some((other, ties)) = with else {
            return Ok(());
        };
        if c.inputs.iter().any(|p| p.mirror.is_some()) {
            crate::say(&format!(
                "VALUES: unit {}: every GPU has a copy of a port, so each item keeps the step's place",
                self.u.unit
            ));
            return Ok(());
        }
        for (n, p) in c.inputs.iter().enumerate() {
            if never_has_a_member(p) || same_for_every_item(p) {
                continue;
            }
            let [cell] = &p.view.cells[..] else { continue };
            let [(_, word)] = &cell.offset.words[..] else {
                continue;
            };
            let place = match tied::place(&facts, word, &other) {
                Ok(place) if place.least < place.most => place,
                Ok(_) => continue,
                Err(why) => {
                    crate::say(&format!(
                        "VALUES: unit {}, port {n}: {why}; each item keeps the step's place",
                        self.u.unit
                    ));
                    continue;
                }
            };
            let was = self.by_item(&p.view, items)?;
            let moved = self.places_moved(p, &place, items)?;
            let (Some(first), Some(last)) = (moved.first().map(|x| x.0), moved.last().map(|x| x.0))
            else {
                continue;
            };
            let beside: Vec<Span> = moved.iter().map(|x| ties[x.0].other).collect();
            let mut new: Stood = vec![];
            for ((item, by, own), old) in moved.into_iter().zip(self.e.get(&beside)?) {
                let elem = ties[item].elem;
                let now = elem
                    .values(&old.bytes)
                    .first()
                    .copied()
                    .ok_or("a word without a value")?;
                new.extend([own, (old.at, elem.encode(now + by as f64))]);
            }
            let all: Vec<Span> = new.iter().map(|x| x.0).collect();
            stood.extend(self.e.get(&all)?.into_iter().map(|b| (b.at, b.bytes)));
            self.write(&new)?;
            let words = self.index_words();
            self.moved = Some(self.e.words_now(self.s, &words)?);
            // Other numbers than the step's own place has, each a number that stands there.
            let now = self.by_item(&p.view, items)?;
            let turn = self.elem(&p.view)?.bytes();
            let mut seen: Vec<&Place> = vec![];
            let mut numbers: Stood = vec![];
            for (item, to) in now
                .iter()
                .enumerate()
                .filter(|(item, to)| **to != was[*item])
            {
                if seen.contains(&to) {
                    continue;
                }
                seen.push(to);
                let mut bytes: Vec<u8> = self
                    .e
                    .get(&was[item])?
                    .into_iter()
                    .flat_map(|b| b.bytes)
                    .collect();
                bytes.rotate_left(turn);
                let mut rest = &bytes[..];
                for s in to {
                    let (one, after) = rest
                        .split_at_checked(to_usize(s.bytes)?)
                        .ok_or("two places of other sizes")?;
                    numbers.push((*s, one.to_vec()));
                    rest = after;
                }
            }
            let all: Vec<Span> = numbers.iter().map(|x| x.0).collect();
            stood.extend(self.e.get(&all)?.into_iter().map(|b| (b.at, b.bytes)));
            self.write(&numbers)?;
            crate::say(&format!(
                "VALUES: unit {}, port {n}: {} of the items {first} to {last} read another place than the step gave them, laid by hand: {} of {} to {}, or {} where that is their own",
                self.u.unit,
                all_moved(&now, &was),
                place.most,
                place.least,
                place.most,
                place.least
            ));
        }
        Ok(())
    }

    fn write(&mut self, all: &[(Span, Vec<u8>)]) -> R<()> {
        self.e.put(
            &all.iter()
                .map(|(at, bytes)| Bytes {
                    at: *at,
                    bytes: bytes.clone(),
                })
                .collect::<Vec<_>>(),
        )
    }

    /// Puts back what [`On::other_places`] found, the last first.
    fn put_back(&mut self, stood: Stood) -> R<()> {
        self.moved = None;
        let all: Stood = stood.into_iter().rev().collect();
        self.write(&all)
    }

    fn elem(&self, v: &ViewData) -> R<Elem> {
        let spec = self.u.format(v).ok_or("a view without a format")?;
        if (spec.id.as_str(), spec.attributes.as_slice()) == ("coral/fp8-e4m3-blk", &[0]) {
            return Ok(Elem::Scaled);
        }
        // Codes alone are numbers: whether the operator that gives them says so is asked with the
        // unit's steps.
        if spec.id.starts_with("coral/fp8-") && spec.id != "coral/fp8-e4m3" {
            return Err(format!(
                "{NOT_ASKED}: numbers in {} {:?} are not judged yet",
                spec.id, spec.attributes
            ));
        }
        Elem::of_codec(&spec.id, &spec.attributes)
    }

    /// Whether item `item` stores an output that is live where every one of `terms` is not
    /// negative.
    fn stores(&self, terms: &[AffineData], pin: Option<&PinData>, item: usize) -> R<bool> {
        if terms.is_empty() {
            return Ok(true);
        }
        let (at, point) = (self.at(), point_of(&self.at(), pin, item)?);
        for a in terms {
            if affine_at(at.mem, at.args, &point, a).ok_or("a term of an output without a value")?
                < 0
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Where the items go on from one another; `None` in a unit without such an operand.
    fn carried(&self, c: &ContractData, items: usize) -> R<Option<Carried>> {
        let all = c.body.iter().flat_map(|n| &n.args).filter_map(|a| match a {
            OperandData::Carry { init, body, cont } => Some((*init, *body, cont)),
            _ => None,
        });
        let mut found: Option<Carried> = None;
        for (init, body, cont) in all {
            let port = c
                .inputs
                .get(to_usize(init)?)
                .ok_or_else(|| format!("no port {init}"))?;
            let goes = |item| -> R<bool> {
                let point = point_of(&self.at(), port.pin.as_ref(), item)?;
                let at = self.at();
                Ok(affine_at(at.mem, at.args, &point, cont)
                    .ok_or("where an item goes on from has no value")?
                    >= 0)
            };
            let state = State {
                init: to_usize(init)?,
                step: to_usize(body)?,
            };
            let on = (0..items).map(goes).collect::<R<Vec<_>>>()?;
            let Some(all) = &mut found else {
                found = Some(Carried {
                    states: vec![state],
                    on,
                });
                continue;
            };
            if all.on != on {
                return Err("two states that go on at different items".into());
            }
            // One state may be the operand of several steps.
            if all.states.contains(&state) {
                continue;
            }
            if all
                .states
                .iter()
                .any(|s| s.init == state.init || s.step == state.step)
            {
                return Err("two states at one port, or after one step".into());
            }
            all.states.push(state);
        }
        Ok(found)
    }

    /// By item, the request that has it; nothing where the unit does not say.
    fn requests(&self) -> Vec<usize> {
        let of = &self.s.rows;
        let by_row = || {
            of.iter()
                .enumerate()
                .flat_map(|(r, rows)| rows.clone().map(move |_| r))
                .collect::<Vec<usize>>()
        };
        // How many rows give a token on the GPU, which may be more than a client hears.
        let outputs = self
            .s
            .ints
            .get(3)
            .and_then(|n| usize::try_from(*n).ok())
            .unwrap_or(0);
        match self.u.items_are {
            Items::Rows => by_row(),
            Items::Requests => (0..of.len()).collect(),
            // Each request of a setting gives one token, in their order; or, over draft tokens,
            // each row does.
            Items::Picks if outputs == of.len() && self.s.words.len() == of.len() => {
                (0..of.len()).collect()
            }
            Items::Picks
                if of
                    .last()
                    .is_some_and(|rows| usize::try_from(rows.end) == Ok(outputs)) =>
            {
                by_row()
            }
            Items::Picks | Items::Other => vec![],
        }
    }

    /// The bytes of view `v` by item, in the order in which the operator reads them.
    fn by_item(&self, v: &ViewData, items: usize) -> R<Vec<Place>> {
        let codes = self.elem(v)? == Elem::Scaled;
        // The scales of codes stand in a list of their own, so no row's are the first ones of
        // another's.
        let (cells, nested) = if codes {
            (self.at().cells(v)?, vec![])
        } else {
            self.at().cells_nested(v)?
        };
        let mut out: Vec<Vec<Span>> = vec![vec![]; items];
        let mut scales = out.clone();
        for (item, cell, at) in cells {
            if codes && cell < 2 {
                let of = if cell == 0 { &mut out } else { &mut scales };
                let own = usize::try_from(item).ok().and_then(|i| of.get_mut(i));
                own.ok_or_else(|| format!("item {item} of {items}"))?
                    .push(at);
                continue;
            }
            if cell != 0 {
                return Err("numbers of several cells".into());
            }
            let own = usize::try_from(item)
                .ok()
                .and_then(|i| out.get_mut(i))
                .ok_or_else(|| format!("item {item} of {items}"))?;
            match own.last_mut() {
                Some(last) if last.gpu == at.gpu && last.end() == at.at => last.bytes += at.bytes,
                _ => own.push(at),
            }
        }
        if codes {
            return out
                .into_iter()
                .zip(scales)
                .map(|(codes, scales)| Ok(coded::place(codes, scales)?.into()))
                .collect();
        }
        let mut out = places::own(out);
        let width = v.cells.first().map_or(0, |c| c.width);
        for of in nested.chunk_by(|a, b| a.of == b.of) {
            let walked = usize::try_from(of[0].of).ok().and_then(|i| out.get(i));
            let walked = walked.ok_or("a row of no item")?.clone();
            let first = FirstBytes::of(&walked);
            for one in of {
                let own = usize::try_from(one.item).ok();
                let own = own.and_then(|i| out.get_mut(i)).ok_or("a row of no item")?;
                let bytes = one.points.checked_mul(width).and_then(|n| first.take(n));
                *own = bytes.ok_or("a row that reads more than the one that was walked")?;
            }
        }
        Ok(out)
    }

    /// The bytes of view `v`, which are every item's, in the same order.
    fn of_all(&self, v: &ViewData) -> R<Vec<Span>> {
        let runs: Vec<Span> = self.at().runs(v, true)?.into_iter().map(|r| r.1).collect();
        if self.elem(v)? != Elem::Scaled {
            return Ok(runs);
        }
        // A run of codes and its scale stand side by side.
        let cell = |k: usize| runs.iter().skip(k).step_by(2).copied().collect();
        coded::place(cell(0), cell(1))
    }
}

impl copies::EachGpu for ServerUnit<'_, '_, '_> {
    fn read(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(self.e.get(of)?.into_iter().map(|b| b.bytes).collect())
    }

    fn write(&mut self, all: &[(Span, &[u8])]) -> R<()> {
        self.e.put_these(all)
    }

    fn launch(&mut self) -> R<()> {
        self.e.run(self.s, self.u, How::Launches, &[])?.whole()
    }
}

impl values::Unit for ServerUnit<'_, '_, '_> {
    fn shape(&self) -> R<Shape> {
        let (c, u) = (self.u.contract(), self.u);
        let items = usize::try_from(u.items).map_err(|e| e.to_string())?;
        let steps = c.body.iter().zip(u.operators()).map(|(n, spec)| {
            Ok(UnitStep {
                id: spec.id.clone(),
                words: spec.attributes.clone(),
                args: n.args.iter().map(arg).collect::<R<_>>()?,
            })
        });
        let steps = steps.collect::<R<Vec<_>>>()?;
        if steps.len() != c.body.len() {
            return Err("an operator without a row in the plan's table".into());
        }
        let at = self.at();
        let param = |p| param(&at, p);
        let step = Step {
            items: u.items,
            param: &param,
        };
        let read = tied::go_by(&step, c);
        let copied = self.copied()?;
        let port = |n: usize, p: &PortData| -> R<Port> {
            if !p.zero.is_empty() {
                return Err("a port with zero points".into());
            }
            // First the format, so that one which is not judged yet is told by its name.
            let elem = self.elem(&p.view)?;
            // A port without a member names a cell all the same, and no item reads it: so what else
            // lies there says nothing of it. Nor does an operator read a copy: what is laid for the
            // port that it copies stands there too, and its GPU's results are judged by those
            // numbers.
            if never_has_a_member(p) || p.mirror.is_some() {
                return Ok(Port {
                    elem,
                    shared: false,
                    still: false,
                    places: vec![Place::default(); items],
                    largest: None,
                });
            }
            let shared = self.is_shared(p);
            // What the facts say of a copy holds for the port: the same numbers stand there.
            let copies = copied.iter().filter(|x| x.2 == n).map(|x| x.1);
            let (mut still, mut unknown, mut tied, mut with_another) = (false, false, false, false);
            let mut largest: Option<u64> = None;
            for x in iter::once(p).chain(copies) {
                still |= tied::cells_reach(&step, x)
                    .iter()
                    .any(|x| read.iter().any(|r| tied::meet(x, r)));
                let (most, nobody_knows) = largest_in(&step, c, x);
                largest = largest.into_iter().chain(most).min();
                unknown |= nobody_knows;
                tied |= tied::tied_somehow(&step, c, x).is_some();
                let own = tied::by_facts_alone(&step, c, x).map(|own| rules(&facts(c), &own));
                with_another |= matches!(own, Some(Ok(rules)) if !rules.is_empty());
            }
            let still = still || unknown || tied;
            // Another number there would have to go into the other table of each GPU as well, which
            // nobody does yet. One that keeps the step's own asks nothing.
            if with_another && !still && copied.iter().any(|x| x.2 == n) {
                return Err(
                    "each GPU has a copy of it, and its words go with another table's".into(),
                );
            }
            let places = self.places_of(p)?;
            Ok(Port {
                elem,
                shared,
                still,
                places,
                largest,
            })
        };
        let ports = c
            .inputs
            .iter()
            .enumerate()
            .map(|(n, p)| port(n, p).map_err(|e| format!("port {n}: {e}")));
        let mut ports = ports.collect::<R<Vec<_>>>()?;
        let carried = self.carried(c, items)?;
        let states = carried
            .iter()
            .flat_map(|c| c.states.iter().map(|s| (s.init, &c.on)));
        for (init, on) in states {
            let port = ports
                .get_mut(init)
                .filter(|p| !p.shared)
                .ok_or("a state that every item shares")?;
            // The contract gives each item of a run the state that the run starts from. The first
            // alone reads it.
            port.places
                .iter_mut()
                .zip(on)
                .filter(|(_, on)| **on)
                .for_each(|(place, _)| place.clear());
        }
        let outputs = c.outputs.iter().map(|o| {
            let elem = self.elem(&o.view)?;
            let mut places: Vec<Vec<Span>> = self
                .by_item(&o.view, items)?
                .iter()
                .map(|x| x.to_vec())
                .collect();
            for (item, place) in places.iter_mut().enumerate() {
                if !self.stores(&o.live, o.pin.as_ref(), item)? {
                    place.clear();
                }
            }
            Ok(Out {
                of: arg(&o.source)?,
                elem,
                places,
            })
        });
        let outputs = outputs.collect::<R<Vec<_>>>()?;
        let results = joined(
            outputs
                .iter()
                .flat_map(|o| &o.places)
                .flatten()
                .copied()
                .collect(),
        );
        let copies = joined(self.copies.pairs()?.into_iter().map(|x| x.1).collect());
        if let Some(s) = both(&results, &copies).first() {
            return Err(format!("a result at {s:x?}, over the copy of a port"));
        }
        let requests = self.requests();
        if !requests.is_empty() && requests.len() != items {
            return Err(format!(
                "{items} items, and the step has {} for its requests",
                requests.len()
            ));
        }
        let absent = c.inputs.iter().map(never_has_a_member).collect();
        // How a card adds FP8 numbers is asked of its kind. A target of two kinds names none.
        let kinds: BTreeSet<&str> = (self.e.d.devices.iter())
            .filter_map(|x| match &x.kind {
                DeviceKindData::Device { backend } => Some(backend.as_str()),
                DeviceKindData::Host => None,
            })
            .collect();
        let target = if let [one] = kinds.into_iter().collect::<Vec<_>>()[..] {
            one.to_string()
        } else {
            String::new()
        };
        values::groups::ungrouped(Shape {
            steps,
            ports,
            outputs,
            items,
            requests,
            carried,
            absent,
            target,
        })
    }

    fn tied(&self) -> R<Vec<Tied>> {
        let (c, at) = (self.u.contract(), self.at());
        let items = usize::try_from(self.u.items).map_err(|e| e.to_string())?;
        let param = |p| param(&at, p);
        let step = Step {
            items: self.u.items,
            param: &param,
        };
        let mut out = vec![];
        for (port, p) in c.inputs.iter().enumerate().filter(|x| x.1.mirror.is_none()) {
            let Some(own) = tied::by_facts_alone(&step, c, p) else {
                continue;
            };
            let rules =
                match tied::tied_somehow(&step, c, p).map_or_else(|| rules(&facts(c), &own), Err) {
                    Ok(rules) if !rules.is_empty() => rules,
                    Ok(_) => continue,
                    Err(why) => {
                        crate::say(&format!(
                            "VALUES: unit {}, port {port}: {why}; it keeps what the step put there",
                            self.u.unit
                        ));
                        continue;
                    }
                };
            out.push(Tied {
                port,
                items: (0..items).map(|t| tie(&at, &rules, t)).collect::<R<_>>()?,
            });
        }
        Ok(out)
    }

    fn check_facts(&mut self) -> R<()> {
        let c = self.u.contract();
        let at = self.at();
        let facts: Vec<&AssertData> = facts(c)
            .into_iter()
            .filter(|f| at.words_lie(f, at.uploads))
            .collect();
        let words = self.index_words();
        let mem = self.e.words_now(self.s, &words)?;
        let args = self.at().args;
        facts.into_iter().enumerate().try_for_each(|(k, f)| {
            ints_ok(std::slice::from_ref(f), &mem, args)
                .map_err(|why| format!("entry fact {k} is broken: {why:?}"))
        })
    }

    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>> {
        Ok(self.e.get(of)?.into_iter().map(|b| b.bytes).collect())
    }

    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()> {
        self.put_each(&[(at, bytes)])
    }

    fn put_each(&mut self, all: &[(Span, &[u8])]) -> R<()> {
        self.e.put_these(&self.copies.with(all)?)
    }

    fn run(&mut self) -> R<()> {
        self.e.run(self.s, self.u, How::Launches, &[])?.whole()
    }

    fn kernels_run(&self) -> bool {
        gpu::KERNELS_RUN
    }
}

/// How many items read other bytes `now` than they did.
fn all_moved(now: &[Place], was: &[Place]) -> usize {
    now.iter().zip(was).filter(|(a, b)| a != b).count()
}

/// **Asks unit `u` at the setting `s`**, whose inputs are in place, and puts back what it wrote.
///
/// # Errors
/// Why it has no answer.
pub fn check(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit) -> Result<Said, Stop> {
    let mut on = ServerUnit::new(e, s, u);
    let stood = on.other_places()?;
    let said = on.with_copies(|on| {
        let mut said = values::check(on)?;
        if said.faults.is_empty() && gpu::KERNELS_RUN {
            on.one_copy_alone(&mut said).map_err(Stop::Broken)?;
        }
        Ok(said)
    });
    on.put_back(stood).map_err(Stop::Broken)?;
    said
}

/// [`values::check_own`] of `u`.
///
/// # Errors
/// As [`check`].
pub fn check_own(e: &mut Engine<'_, '_>, s: &Setting, u: &Unit) -> Result<Said, Stop> {
    ServerUnit::new(e, s, u).with_copies(|on| values::check_own(on))
}

/// **Makes every launch of that check and writes its calls into the file `at`**, for a judge who
/// comes later: [`Stop::Later`]. The file of a unit that could not be asked is worth nothing.
///
/// # Errors
/// Outside: the file's. Inside as [`check`].
pub fn written(
    (e, s, u): (&mut Engine<'_, '_>, &Setting, &Unit),
    at: &std::path::Path,
    head: &str,
) -> R<(Result<Said, Stop>, Option<Written>)> {
    let mut on = ServerUnit::new(e, s, u);
    let stood = match on.other_places() {
        Ok(stood) => stood,
        Err(why) => return Ok((Err(why), None)),
    };
    let said = match on.copies_alike() {
        Err(why) => (Err(why), None),
        Ok(Err(said)) => (Ok(said), None),
        Ok(Ok(copies)) => {
            let said = match values::Unit::shape(&on) {
                Err(why) => (Err(why.into()), None),
                Ok(shape) => {
                    let mut file = Recorder::new(&mut on, &shape, at, head)?;
                    let said = values::check(&mut file);
                    let written = Some(file.finish()?);
                    (on.controlled_now(said)?, written)
                }
            };
            on.write(&copies)?;
            said
        }
    };
    on.put_back(stood)?;
    Ok(said)
}
