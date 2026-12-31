//! **The tape of one step**: for each unit what its ports read before it ran and what its outputs
//! hold after it, while the step is made again of its units. It holds tokens of a prompt: it never
//! goes into the repository. [`sources`] asks of each byte that a unit read who wrote it.
use super::ranges::Span;
use super::unit::Items;
use super::{Engine, Held, How, Setting};
use coral_oracle::views::{never_has_a_member, same_for_every_item, BufRange};
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

type R<T> = Result<T, String>;

/// A run of bytes, by its buffer and by its address.
pub struct Run {
    pub buffer: BufRange,
    pub at: Span,
    pub bytes: Vec<u8>,
}

/// One unit of the tape.
pub struct Taken {
    pub unit: usize,
    pub items: i64,
    pub items_are: Items,
    /// Its input ports, all but the weights.
    pub before: Vec<Run>,
    pub after: Vec<Run>,
}

/// The seconds of each part of the tape.
#[derive(Default, Debug)]
pub struct Secs {
    pub views: f64,
    pub reads: f64,
    pub launches: f64,
}

impl Engine<'_, '_> {
    fn read(&mut self, runs: Vec<(BufRange, Span)>) -> R<Vec<Run>> {
        let one = |(buffer, at): (BufRange, Span)| {
            let bytes = self.get(&[at])?.pop().ok_or("nothing read")?.bytes;
            Ok(Run { buffer, at, bytes })
        };
        runs.into_iter().map(one).collect()
    }

    /// The step of `s` made again out of junk ([`Engine::fresh`]), taped.
    ///
    /// # Errors
    /// A unit's, or a call's.
    pub fn tape(&mut self, s: &Setting) -> R<(Vec<Taken>, Secs)> {
        let weights: Vec<Span> = self
            .held(s)
            .into_iter()
            .filter(|h| h.0 == Held::Weight)
            .map(|h| h.2)
            .collect();
        let is_weight = |x: &Span| {
            weights
                .iter()
                .any(|w| w.gpu == x.gpu && w.at <= x.at && x.end() <= w.end())
        };
        let units = self
            .units(s)
            .into_iter()
            .map(|n| self.unit(s, n))
            .collect::<R<Vec<_>>>()?;
        self.fresh(s, &units)?;
        let (mut out, mut secs) = (vec![], Secs::default());
        for u in units {
            let n = u.unit;
            let from = Instant::now();
            let (mut ins, mut outs) = (vec![], vec![]);
            for p in u
                .contract()
                .inputs
                .iter()
                .filter(|p| !never_has_a_member(p))
            {
                ins.extend(
                    self.at(s)
                        .runs(&p.view, same_for_every_item(p))?
                        .into_iter()
                        .filter(|r| !is_weight(&r.1)),
                );
            }
            for o in &u.contract().outputs {
                outs.extend(self.at(s).runs(&o.view, false)?);
            }
            secs.views += from.elapsed().as_secs_f64();
            let from = Instant::now();
            let before = self.read(ins)?;
            secs.reads += from.elapsed().as_secs_f64();
            let from = Instant::now();
            self.run(s, &u, How::Launches, &[])?.whole()?;
            secs.launches += from.elapsed().as_secs_f64();
            let from = Instant::now();
            let after = self.read(outs)?;
            secs.reads += from.elapsed().as_secs_f64();
            out.push(Taken {
                unit: n,
                items: u.items,
                items_are: u.items_are,
                before,
                after,
            });
        }
        Ok((out, secs))
    }
}

/// Which bytes were last written by which unit of the step, a page of 4096 at a time.
#[derive(Default)]
struct Written(HashMap<(usize, u64), Box<Page>>);

/// The bytes of a page, and the unit that wrote each.
type Page = ([u8; 4096], [u16; 4096]);

/// The page of address `x` and the place in it.
fn page(x: u64) -> (u64, usize) {
    (x >> 12, usize::try_from(x & 4095).unwrap_or(0))
}

/// What [`sources`] found.
#[derive(Default, Debug)]
pub struct Sources {
    /// Bytes read that are the step's own last write there.
    pub own: usize,
    /// Bytes read that no unit of the step had written, by where they lie.
    pub elsewhere: BTreeMap<String, usize>,
    /// The first byte of a read that is not what the step last wrote there: the reader, the
    /// address, the writer.
    pub others: Vec<(usize, u64, usize)>,
}

/// **Where each byte comes from that a unit of `tape` read**: `name` says what lies at an address.
pub fn sources(tape: &[Taken], name: &dyn Fn(&Span) -> String) -> Sources {
    let (mut w, mut out) = (Written::default(), Sources::default());
    for t in tape {
        for r in &t.before {
            let (mut none, mut other) = (0, None);
            for (x, b) in (r.at.at..).zip(&r.bytes) {
                let (p, i) = page(x);
                match w
                    .0
                    .get(&(r.at.gpu, p))
                    .map(|p| (p.0[i], p.1[i]))
                    .filter(|x| x.1 != u16::MAX)
                {
                    Some((was, _)) if was == *b => out.own += 1,
                    Some((_, by)) => other = other.or(Some((t.unit, x, usize::from(by)))),
                    None => none += 1,
                }
            }
            if none > 0 {
                *out.elsewhere.entry(name(&r.at)).or_default() += none;
            }
            out.others.extend(other);
        }
        let by = u16::try_from(t.unit).unwrap_or(u16::MAX - 1);
        for r in &t.after {
            for (x, b) in (r.at.at..).zip(&r.bytes) {
                let (p, i) = page(x);
                let page =
                    w.0.entry((r.at.gpu, p))
                        .or_insert_with(|| Box::new(([0; 4096], [u16::MAX; 4096])));
                (page.0[i], page.1[i]) = (*b, by);
            }
        }
    }
    out
}
