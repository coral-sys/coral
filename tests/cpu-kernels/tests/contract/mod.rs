//! A contract held to its kernel, for tests: the terms of its views and facts at given words, and
//! its launch on a memory of its own.
#![allow(dead_code, reason = "each target uses a part")]
use coral_cpu_kernels::table;
use coral_simulated_driver::device::{ArgKind, DeviceMem, KernelArg};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::*;
use std::collections::BTreeSet;

/// The bytes of a contract's buffers, and the values of its frame's parameters by their numbers.
#[derive(Clone, PartialEq, Debug)]
pub struct World {
    pub bytes: Vec<Vec<u8>>,
    pub params: Vec<i64>,
}

impl World {
    /// Word `index` of a table.
    pub fn word(&self, buffer: BufferIxWire, index: i64, width: usize) -> i64 {
        let at = usize::try_from(index).expect("an index") * width;
        let word = &self.bytes[buffer.0 as usize][at..at + width];
        match width {
            4 => i64::from(i32::from_le_bytes(word.try_into().expect("four bytes"))),
            _ => i64::from_le_bytes(word.try_into().expect("eight bytes")),
        }
    }

    pub fn linear(&self, l: &LinearWire, pt: &[i64]) -> i64 {
        let term = |(k, v): &(i64, VarWire)| match v {
            VarWire::Dim(d) => k * pt[*d as usize],
            VarWire::Param(p) => k * self.params[p.0 as usize],
            other => panic!("no {other:?} here"),
        };
        l.constant + l.terms.iter().map(term).sum::<i64>()
    }

    pub fn affine(&self, a: &AffineWire, pt: &[i64]) -> i64 {
        let word = |w: &WordWire| {
            let width = if w.kind == WordKindWire::I64 { 8 } else { 4 };
            self.word(w.buffer, self.linear(&w.index, pt), width)
        };
        self.linear(&a.linear, pt) + a.words.iter().map(|(k, w)| k * word(w)).sum::<i64>()
    }

    /// The points of a box at which every guard holds. A guard is asked as soon as its coordinates
    /// are there.
    pub fn points(&self, bounds: &[LinearWire], guards: &[AffineWire]) -> Vec<Vec<i64>> {
        let last = |g: &AffineWire| {
            let of = |l: &LinearWire| {
                l.terms
                    .iter()
                    .filter_map(|(_, v)| {
                        if let VarWire::Dim(d) = v {
                            Some(d + 1)
                        } else {
                            None
                        }
                    })
                    .max()
            };
            g.words
                .iter()
                .filter_map(|(_, w)| of(&w.index))
                .chain(of(&g.linear))
                .max()
                .unwrap_or(0) as usize
        };
        let holds = |p: &Vec<i64>| {
            guards
                .iter()
                .filter(|g| last(g) == p.len())
                .all(|g| self.affine(g, p) >= 0)
        };
        let mut all: Vec<Vec<i64>> = Some(vec![]).into_iter().filter(holds).collect();
        for n in bounds {
            let n = self.linear(n, &[]);
            all = all
                .iter()
                .flat_map(|p| (0..n).map(move |i| [&p[..], &[i]].concat()))
                .filter(holds)
                .collect();
        }
        all
    }

    /// The bytes that `views` name, as (buffer, byte).
    pub fn named<'a>(
        &self,
        views: impl IntoIterator<Item = &'a ViewWire>,
    ) -> BTreeSet<(usize, usize)> {
        let mut out = BTreeSet::new();
        for v in views {
            for p in self.points(&v.bounds, &v.guards) {
                for c in &v.cells {
                    let at = usize::try_from(self.affine(&c.offset, &p)).expect("inside");
                    out.extend((at..at + c.width as usize).map(|x| (c.buffer.0 as usize, x)));
                }
            }
        }
        out
    }

    /// The facts that do not hold, by their places.
    pub fn broken(&self, facts: &[AssertWire]) -> Vec<usize> {
        let values = |bounds: &[LinearWire], guards: &[AffineWire], x: &AffineWire| -> Vec<i64> {
            self.points(bounds, guards)
                .iter()
                .map(|p| self.affine(x, p))
                .collect()
        };
        let breaks = |f: &AssertWire| match f {
            AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => values(bounds, guards, conclusion).iter().any(|x| *x < 0),
            AssertWire::Distinct {
                bounds,
                guards,
                value,
                ..
            } => {
                let all = values(bounds, guards, value);
                all.iter().collect::<BTreeSet<_>>().len() != all.len()
            }
            AssertWire::Apart { left, right } => {
                let of = |f: &FamilyWire| values(&f.bounds, &f.guards, &f.value);
                let left = of(left);
                of(right).iter().any(|x| left.contains(x))
            }
            AssertWire::Stores { .. } => panic!("a kernel states no stored value"),
        };
        (0..facts.len()).filter(|i| breaks(&facts[*i])).collect()
    }

    /// The same after the launch of `contract`, which has one event with one launch.
    pub fn after(&self, contract: &ContractWire) -> World {
        let mut mem = DeviceMem::new();
        let at: Vec<u64> = self
            .bytes
            .iter()
            .map(|x| mem.alloc(x.len()).expect("room"))
            .collect();
        at.iter()
            .zip(&self.bytes)
            .for_each(|(at, x)| mem.write(*at, x).expect("inside"));
        let [event] = &contract.events[..] else {
            panic!("one event")
        };
        let [l] = &event.launches[..] else {
            panic!("one launch")
        };
        let arg = |a: &ArgWire| match a {
            ArgWire::Ptr { buffer, offset } => {
                let at = at[buffer.0 as usize] + self.affine(offset, &[]) as u64;
                KernelArg {
                    kind: ArgKind::Ptr,
                    word: at,
                    width: 8,
                }
            }
            ArgWire::Scalar { value, width } => KernelArg {
                kind: ArgKind::Scalar,
                word: self.affine(value, &[]) as u64,
                width: *width as u8,
            },
            other => panic!("no {other:?} here"),
        };
        let digest: [u8; 32] = l.digest.clone().try_into().expect("a digest");
        let grid = [0, 1, 2].map(|i| self.affine(&l.grid[i], &[]) as u32);
        let kernel = table()
            .expect("distinct digests")
            .get(&digest)
            .expect("the contract's own kernel");
        kernel(
            grid,
            [1; 3],
            &l.args.iter().map(arg).collect::<Vec<_>>(),
            &mut mem,
        )
        .expect("inside every buffer");
        let bytes = at
            .iter()
            .zip(&self.bytes)
            .map(|(at, x)| mem.read(*at, x.len()).expect("inside"))
            .collect();
        World {
            bytes,
            ..self.clone()
        }
    }
}
