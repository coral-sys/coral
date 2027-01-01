//! **Does every place that a contract names lie in its buffer?** Asked of the contract alone, by
//! its own bounds, guards and facts, at the least and at the largest numbers of a step: of each
//! load, store, operand and result, and of each word that a view or a fact reads. No second text
//! helps here: one that was made after the same pattern has the same mistake.
//!
//! A place is computed with the least and the greatest value of each coordinate and of each word in
//! it. What a word may be says a guard of the same view, or a fact that is asked of the launch for
//! every index that the view has, under no guard but the view's own. A word that nothing bounds is
//! a fault too.
use coral_plan_schema::data::*;
use coral_plan_schema::declared::{DeclaredParam, DeclaredWire};
use coral_plan_schema::ids::BufferIxWire;

/// Both ends of a number.
type Ends = (i128, i128);

/// A contract at given numbers of a step.
struct At<'a> {
    of: &'a DeclaredWire,
    params: Vec<i128>,
    /// The bytes of a page of a pool, whose pages the parameter of that name counts.
    page: i128,
}

/// The coordinates of a box, or none if it is empty.
type Coordinates = Option<Vec<Ends>>;

impl At<'_> {
    fn linear(&self, l: &LinearWire, at: &[Ends]) -> Option<Ends> {
        let mut out = (i128::from(l.constant), i128::from(l.constant));
        let mut add = |k: i128, (a, b): Ends| {
            let (a, b) = (k * a, k * b);
            out = (out.0 + a.min(b), out.1 + a.max(b));
        };
        for (k, v) in &l.terms {
            let ends = match v {
                VarWire::Dim(d) => *at.get(*d as usize)?,
                VarWire::Param(p) => (self.params[p.0 as usize], self.params[p.0 as usize]),
                VarWire::ItemDiv(_) | VarWire::ItemMod(_) => return None,
            };
            add(i128::from(*k), ends);
        }
        for (d, p) in &l.stride_terms {
            add(self.params[*p as usize], *at.get(*d as usize)?);
        }
        Some(out)
    }

    /// The coordinates of a box with these bounds.
    fn inside(&self, bounds: &[LinearWire]) -> Coordinates {
        let mut at = vec![];
        for b in bounds {
            let points = self.linear(b, &at).expect("a bound").1;
            if points <= 0 {
                return None;
            }
            at.push((0, points - 1));
        }
        Some(at)
    }

    /// The bytes of a buffer.
    fn bytes(&self, b: BufferIxWire) -> i128 {
        let of = &self.of.buffers[b.0 as usize];
        let one = |p: &DeclaredParam| p.name == "pages";
        match of.bytes {
            Some(bytes) => i128::from(bytes) * i128::from(of.requests.max(1)),
            None => {
                let pages = self.of.params.iter().position(one).expect("the pages");
                self.params[pages] * self.page
            }
        }
    }

    /// What the word `w` may be in a view with the coordinates `at` and the guards `guards`. The
    /// first number is above the second where it can be none: then the view has no point there, as
    /// a fed row has none where the earlier step made no pick.
    fn word(&self, w: &WordWire, at: &[Ends], guards: &[AffineWire]) -> Option<Ends> {
        let (mut least, mut most) = (None::<i128>, None::<i128>);
        // `sign * word + rest` is at least 0, and `b` the most that the rest is.
        let mut take = |sign: i64, (_, b): Ends| match sign {
            1 => least = Some(least.map_or(-b, |x| x.max(-b))),
            -1 => most = Some(most.map_or(b, |x| x.min(b))),
            _ => {}
        };
        for g in guards {
            if let [(sign, x)] = &g.words[..] {
                if x == w {
                    take(*sign, self.linear(&g.linear, at)?);
                }
            }
        }
        let own = LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Dim(0))],
            stride_terms: vec![],
        };
        let index = self.linear(&w.index, at)?;
        for f in &self.of.contract.events[0].int_pre {
            let AssertWire::AllHold {
                bounds,
                guards: under,
                conclusion,
                ..
            } = f
            else {
                continue;
            };
            let ([bound], [(sign, x)]) = (&bounds[..], &conclusion.words[..]) else {
                continue;
            };
            if x.buffer != w.buffer || x.index != own {
                continue;
            }
            // It speaks of every index that the view has, and under no guard that the view has not.
            let spoken = self.linear(bound, &[])?.1;
            let of_all = index.0 >= 0 && index.1 < spoken;
            let as_here = |g: &AffineWire| {
                let mut g = g.clone();
                let plain = g.linear.terms.is_empty() && g.linear.stride_terms.is_empty();
                let same = g.words.iter().all(|(_, x)| x.index == own);
                g.words
                    .iter_mut()
                    .for_each(|(_, x)| x.index = w.index.clone());
                plain && same && guards.contains(&g)
            };
            if of_all && under.iter().all(as_here) {
                if let Some(ends) = self.linear(&conclusion.linear, &[]) {
                    take(*sign, ends);
                }
            }
        }
        Some((least?, most?))
    }

    /// Asks each word that `a` reads for its own place.
    fn words(&self, what: &str, a: &AffineWire, at: &[Ends], out: &mut Asked) {
        for (_, w) in &a.words {
            let size = match w.kind {
                WordKindWire::U8 => 1,
                WordKindWire::U32 | WordKindWire::I32 => 4,
                WordKindWire::U64 | WordKindWire::I64 => 8,
            };
            let ends = self.linear(&w.index, at);
            let ends = ends.map(|(a, b)| (a * size, b * size));
            self.place(what, w.buffer, ends, size, out);
        }
    }

    fn place(&self, what: &str, b: BufferIxWire, ends: Option<Ends>, width: i128, out: &mut Asked) {
        out.asked += 1;
        let (name, bytes) = (self.of.buffers[b.0 as usize].name, self.bytes(b));
        match ends {
            None => out.past.push(format!(
                "{what}: a place of {name} by a word without a bound"
            )),
            Some((a, b)) if a < 0 || b + width > bytes => out.past.push(format!(
                "{what}: bytes {a} to {} of {name}, which has {bytes}",
                b + width
            )),
            Some(_) => {}
        }
    }

    fn view(&self, what: &str, v: &ViewWire, more: &[AffineWire], out: &mut Asked) {
        let Some(at) = self.inside(&v.bounds) else {
            return;
        };
        let guards = [&v.guards[..], more].concat();
        guards.iter().for_each(|g| self.words(what, g, &at, out));
        for c in v.cells.iter().chain(&v.write_units) {
            self.words(what, &c.offset, &at, out);
            let mut ends = self.linear(&c.offset.linear, &at);
            let mut is_empty = false;
            for (k, w) in &c.offset.words {
                let k = i128::from(*k);
                let word = self.word(w, &at, &guards);
                is_empty |= word.is_some_and(|(x, y)| x > y);
                ends = ends.zip(word).map(|((a, b), (x, y))| {
                    let (x, y) = (k * x, k * y);
                    (a + x.min(y), b + x.max(y))
                });
            }
            if !is_empty {
                self.place(what, c.buffer, ends, i128::from(c.width), out);
            }
        }
    }

    fn family(&self, bounds: &[LinearWire], terms: &[&AffineWire], out: &mut Asked) {
        if let Some(at) = self.inside(bounds) {
            terms.iter().for_each(|a| self.words("a fact", a, &at, out));
        }
    }
}

/// What was asked, and what does not lie in its buffer.
#[derive(Default)]
pub struct Asked {
    /// How many places were asked.
    pub asked: usize,
    /// Those that lie past their buffer, or of which the contract does not say where they lie.
    pub past: Vec<String>,
}

/// Every place that `of` names, at the least and at the largest numbers of its step. `page` are the
/// bytes of a page, for a contract with a pool.
pub fn places(of: &DeclaredWire, page: u64) -> Asked {
    let mut out = Asked::default();
    let ends = of.params.iter().map(|p| p.range.expect("a range"));
    let ends: Vec<(i64, i64)> = ends.collect();
    for params in [
        ends.iter().map(|e| i128::from(e.0)).collect(),
        ends.iter().map(|e| i128::from(e.1)).collect(),
    ] {
        let page = i128::from(page);
        let at = At { of, params, page };
        let c = &of.contract;
        let [e] = &c.events[..] else {
            panic!("a contract of several launches")
        };
        for v in &e.reads {
            at.view("a load", v, &[], &mut out);
        }
        for v in &e.writes {
            at.view("a store", v, &[], &mut out);
        }
        let pinned = |p: &Option<PinWire>| -> Vec<AffineWire> {
            p.iter().flat_map(|p| p.guards.clone()).collect()
        };
        for p in &c.inputs {
            let own = pinned(&p.pin);
            at.view("an operand", &p.view, &own, &mut out);
        }
        for o in &c.outputs {
            let own = pinned(&o.pin);
            at.view("a result", &o.view, &own, &mut out);
        }
        for f in e.int_pre.iter().chain(&e.int_post) {
            let all = |guards: &[AffineWire], x: &AffineWire| -> Vec<AffineWire> {
                guards.iter().chain([x]).cloned().collect()
            };
            match f {
                AssertWire::AllHold {
                    bounds,
                    guards,
                    conclusion: x,
                    ..
                }
                | AssertWire::Distinct {
                    bounds,
                    guards,
                    value: x,
                    ..
                } => {
                    let terms = all(guards, x);
                    at.family(bounds, &terms.iter().collect::<Vec<_>>(), &mut out);
                }
                AssertWire::Apart { left, right } => {
                    for x in [left, right] {
                        let terms = all(&x.guards, &x.value);
                        at.family(&x.bounds, &terms.iter().collect::<Vec<_>>(), &mut out);
                    }
                }
                AssertWire::Stores { .. } => panic!("a fact of a kept value"),
            }
        }
    }
    out
}
