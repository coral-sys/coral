//! The buffers that outlive a plan invocation: those in one class's plan, and those of every class
//! merged into one list, where each weight has one place.
use super::frame::{Frame, Home, RankIx, Table};
use super::kv::ReadTogether;
use super::load::by_input;
use super::visit::names_live;
use super::{fact_buffers, BuildError};
use coral_plan_schema::data::{
    AffineWire, AssertWire, LinearWire, SrcWire, TargetWire, UnitWire, ViewWire,
};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};
use std::collections::{BTreeMap, BTreeSet};

/// The facts of the weights that every plan passes on: one of each weight in each order in which
/// some plan reads its numbers, in the order in which they came.
#[derive(Default)]
pub(super) struct PassedOn {
    facts: Vec<WeightFact>,
    homes: BTreeSet<(u64, Home)>,
}

impl PassedOn {
    /// Adds `fact`, unless there is one of that weight in that order.
    pub(super) fn add(&mut self, fact: &WeightFact) {
        if self.homes.insert((fact.0, weight_home(fact))) {
            self.facts.push(fact.clone());
        }
    }

    /// The facts so far.
    pub(super) fn facts(&self) -> &[WeightFact] {
        &self.facts
    }
}

/// What a first build shows of a weight that it reads: the weight's fact, in the buffers of that
/// build, and where the weight begins in its buffer there.
pub(super) struct WeightRead {
    fact: WeightFact,
    at: Option<i64>,
}

impl WeightRead {
    /// The facts `weighed` of a build whose buffers that outlive it are `outlive`.
    pub(super) fn all(weighed: Vec<WeightFact>, outlive: &[Table]) -> Vec<WeightRead> {
        let homes = outlive
            .iter()
            .flat_map(|(r, homes, _)| homes.iter().map(move |(h, at)| ((*r, h), *at)));
        let begins: BTreeMap<_, _> = homes.collect();
        weighed
            .into_iter()
            .map(|fact| WeightRead {
                at: begins.get(&(fact.0, &weight_home(&fact))).copied(),
                fact,
            })
            .collect()
    }

    /// The same fact in the buffers of `frame`, which every plan numbers first: a plan that has
    /// these from the start states the weight so.
    ///
    /// # Errors
    /// The weight has no place there, or its numbers do not lie in one buffer.
    pub(super) fn in_frame(&self, frame: &Frame) -> Result<WeightFact, BuildError> {
        let (rank, node, sub, fact) = &self.fact;
        let home = weight_home(&self.fact);
        let there = frame.find(RankIx(*rank), &home);
        let (Some(b), Some(from), AssertWire::Stores { view, target }) = (there, self.at, fact)
        else {
            return Err(BuildError::WeightPlace { node: node.0 });
        };
        let by = frame.made_at(RankIx(*rank), &home).unwrap_or(0) - from;
        let mut view = view.clone();
        let was = view.cells.first().map(|c| c.buffer);
        for c in view.cells.iter_mut().chain(&mut view.write_units) {
            if Some(c.buffer) != was || !c.offset.words.is_empty() {
                return Err(BuildError::WeightPlace { node: node.0 });
            }
            c.buffer = b;
            c.offset.linear.constant += by;
        }
        let target = target.clone();
        Ok((*rank, *node, *sub, AssertWire::Stores { view, target }))
    }
}

/// The home of the weight of `fact`, by the order that the fact gives its numbers.
pub(super) fn weight_home((_, w, s, fact): &WeightFact) -> Home {
    match fact {
        AssertWire::Stores { view, .. } if by_input(view).is_some() => Home::ByInput(w.0, *s),
        _ => Home::Value(w.0, *s),
    }
}

/// The buffers of `frame` that outlive a plan invocation, each with all its homes: first those of
/// the weights (from `weights`, each a rank and a home), ordered by their lowest node and then
/// rank, then the pool's regions, ordered by region and then rank.
pub(super) fn outliving(frame: &Frame, weights: &[(u64, Home)]) -> Vec<Table> {
    let homes = frame.homes();
    // Each buffer's homes, in order. A home has one buffer, so two weights in one buffer are in one
    // group.
    let mut groups: BTreeMap<(u64, u64), Vec<(Home, i64)>> = BTreeMap::new();
    for (r, h, b) in &homes {
        groups
            .entry((*r, b.0))
            .or_default()
            .push((h.clone(), frame.made_at(RankIx(*r), h).unwrap_or(0)));
    }
    let mut out: Vec<(u64, u64, Table)> = vec![];
    let node = |h: &Home| {
        if let Home::Value(n, _) | Home::ByInput(n, _) = h {
            Some(*n)
        } else {
            None
        }
    };
    for (r, home) in weights {
        let Some(b) = frame.find(RankIx(*r), home) else {
            continue;
        };
        if let Some(hs) = groups.remove(&(*r, b.0)) {
            let least = hs.iter().filter_map(|(h, _)| node(h)).min();
            out.push((
                least.or(node(home)).unwrap_or(0),
                *r,
                (*r, hs, frame.bytes(b).unwrap_or(0)),
            ));
        }
    }
    out.sort_by_key(|(n, r, _)| (*n, *r));
    let mut pools: Vec<(u64, u64, Table)> = homes
        .iter()
        .filter_map(|(r, h, _)| {
            if let Home::Pool(l) = h {
                Some((*l, *r, (*r, vec![(h.clone(), 0)], 0)))
            } else {
                None
            }
        })
        .collect();
    pools.sort_by_key(|(l, r, _)| (*l, *r));
    out.into_iter().chain(pools).map(|(_, _, t)| t).collect()
}

/// Merges `b` into `a`, so that every plan numbers the outliving buffers of all classes. A group of
/// `b` that shares homes with groups of `a` joins all of these into one, in the place of the first;
/// any other is appended, in `b`'s order. A joined group has the homes of all its parts at
/// unchanged distances, and is long enough for each part. Refused: homes that lie at one distance
/// in one class and at another in the other.
pub(super) fn merge_outliving(mut a: Vec<Table>, b: Vec<Table>) -> Result<Vec<Table>, BuildError> {
    // The group of `a` that has each home.
    let mut group: BTreeMap<(u64, Home), usize> = BTreeMap::new();
    for (i, (r, hs, _)) in a.iter().enumerate() {
        group.extend(hs.iter().map(|(h, _)| ((*r, h.clone()), i)));
    }
    for (r, hs, n) in b {
        let met: BTreeSet<usize> = hs
            .iter()
            .filter_map(|(h, _)| group.get(&(r, h.clone())).copied())
            .collect();
        // Moves every group that it shares homes with to where `b` has those homes. Bytes are
        // counted from the start of `b`'s group, and a group of `a` may begin before that.
        let (mut homes, mut front, mut end): (Vec<(Home, i64)>, i64, i64) = (vec![], 0, n as i64);
        for (_, of, bytes) in met.iter().map(|at| &a[*at]) {
            let mut moves = of.iter().filter_map(|(h, at)| {
                let (_, here) = hs.iter().find(|(x, _)| x == h)?;
                Some((h, here - at))
            });
            let Some((_, by)) = moves.next() else {
                continue;
            };
            if let Some((h, _)) = moves.find(|(_, other)| *other != by) {
                return Err(BuildError::TwoPlaces {
                    rank: r,
                    home: format!("{h:?}"),
                });
            }
            homes.extend(of.iter().map(|(h, at)| (h.clone(), at + by)));
            front = front.min(by);
            end = end.max(*bytes as i64 + by);
        }
        let new: Vec<_> = hs
            .iter()
            .filter(|(h, _)| !homes.iter().any(|(x, _)| x == h))
            .collect();
        homes.extend(new.into_iter().cloned());
        let to = met.first().copied().unwrap_or(a.len());
        group.extend(homes.iter().map(|(h, _)| ((r, h.clone()), to)));
        let joined = (
            r,
            homes.into_iter().map(|(h, at)| (h, at - front)).collect(),
            (end - front) as u64,
        );
        match a.get_mut(to) {
            Some(table) => *table = joined,
            None => a.push(joined),
        }
        // The other groups that were joined have no homes left.
        met.iter().skip(1).for_each(|gone| a[*gone].1.clear());
    }
    a.retain(|(_, homes, _)| !homes.is_empty());
    Ok(a)
}

/// Where some weights of a product that is read by input are read in the file's order too, gives
/// all weights of that product a place in the file's order, one after the other in one buffer. The
/// load plan's launch that stores a product by input reads its weights from one such buffer, and so
/// each weight is uploaded once (`load.rs`). `bytes` has the bytes of each weight that is read by
/// input, by rank, node and `sub`.
pub(super) fn whole_products(
    tables: Vec<Table>,
    bytes: &BTreeMap<(u64, u64, u64), u64>,
) -> Result<Vec<Table>, BuildError> {
    let in_file: BTreeSet<(u64, u64, u64)> = tables
        .iter()
        .flat_map(|(r, homes, _)| homes.iter().map(move |(h, _)| (*r, h)))
        .filter_map(|(r, h)| match h {
            Home::Value(n, sub) => Some((r, *n, *sub)),
            _ => None,
        })
        .collect();
    let mut whole: Vec<Table> = vec![];
    for (r, homes, _) in &tables {
        let mut product: Vec<(i64, (u64, u64, u64))> = homes
            .iter()
            .filter_map(|(h, at)| match h {
                Home::ByInput(n, sub) => Some((*at, (*r, *n, *sub))),
                _ => None,
            })
            .collect();
        product.sort_unstable();
        let both = product.iter().filter(|(_, w)| in_file.contains(w)).count();
        if both == 0 || both == product.len() {
            continue;
        }
        let mut end = 0;
        let mut placed = vec![];
        for (_, w) in product {
            placed.push((Home::Value(w.1, w.2), end as i64));
            end += bytes.get(&w).ok_or(BuildError::WeightSpan { node: w.1 })?;
        }
        whole.push((*r, placed, end));
    }
    merge_outliving(tables, whole)
}

/// The bytes of the weight of `fact` if it is read by input.
pub(super) fn bytes_by_input((rank, w, s, fact): &WeightFact) -> Option<((u64, u64, u64), u64)> {
    let AssertWire::Stores { view, .. } = fact else {
        return None;
    };
    let [outputs, inputs] = by_input(view)?;
    Some(((*rank, w.0, *s), view.cells[0].width * outputs * inputs))
}

/// What every plan states of a weight at its start and its end, with the weight's rank, node and
/// `sub`.
pub(super) type WeightFact = (u64, NodeIxWire, u64, AssertWire);

/// The fact that a weight's load leaves: the port's view over one item (a weight's cells do not
/// depend on the row), and its target at the load step's key (-1, 0). So it holds whatever the live
/// rows and picks are.
pub(super) fn weight_fact(view: &ViewWire, target: &TargetWire) -> AssertWire {
    let mut v = view.clone();
    if let Some(b) = v.bounds.first_mut() {
        *b = LinearWire {
            constant: 1,
            terms: vec![],
            stride_terms: vec![],
        };
    }
    let key = |c: i64| AffineWire {
        linear: LinearWire {
            constant: c,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let mut t = target.clone();
    t.group = key(-1);
    t.index = key(0);
    t.pin = None;
    AssertWire::Stores { view: v, target: t }
}

/// The persistent tables of rank `rank`, and the facts about them that go from one execution to the
/// next.
///
/// A table that its kernels call persistent lives on the device from one plan invocation to the
/// next, outside the upload block. Its facts that name no live count are at the plan's entry, from
/// place `next` on, and at its exit, and `units` take them from the entry. The upload states the
/// rest (including a fact that also names a live count), and it never stages the table. So `tables`
/// and `facts`, those of the rank, keep what its upload has to stage and to state. `persists` says
/// of each table what its kernels call it, and `once_made` names the tables that units of the plan
/// write. `prev`: the parameter that counts the last plan invocation's picks, if the plan has one.
pub(super) fn persistent_tables(
    frame: &Frame,
    (persists, once_made): (&BTreeMap<u64, (String, bool)>, &BTreeSet<u64>),
    rank: u64,
    tables: &mut [ReadTogether],
    facts: &mut Vec<(String, AssertWire)>,
    units: &mut [UnitWire],
    (next, prev): (u64, Option<u64>),
) -> (Vec<AssertWire>, Vec<Table>) {
    // A table is persistent if its kernels say so. The facts that name it never decide.
    let mut persistent: Vec<BufferIxWire> = vec![];
    for unit in tables {
        unit.tables.retain(|b| {
            let stays = persists.get(&b.0).is_some_and(|(_, p)| *p);
            if stays && !persistent.contains(b) {
                persistent.push(*b);
            }
            !stays && !once_made.contains(&b.0)
        });
    }
    let mut lasting: Vec<Table> = vec![];
    for b in &persistent {
        if let (Some(r), Some(h)) = (frame.rank_of(*b), frame.home_of(*b)) {
            lasting.push((r, vec![(h.clone(), 0)], frame.bytes(*b).unwrap_or(0)));
        }
    }
    let mut carried: Vec<AssertWire> = vec![];
    // Where each fact of the rank is now, by its old place among them.
    let mut places: Vec<SrcWire> = vec![];
    for (key, fact) in std::mem::take(facts) {
        let bufs = fact_buffers(&fact);
        let stays = !names_live(&fact, prev)
            && !bufs.is_empty()
            && bufs.iter().all(|b| persistent.contains(b));
        if stays {
            places.push(SrcWire::Entry(next + carried.len() as u64));
            carried.push(fact);
        } else {
            places.push(SrcWire::Post {
                unit: rank,
                event: 0,
                index: facts.len() as u64,
            });
            facts.push((key, fact));
        }
    }
    let srcs = units.iter_mut().flat_map(|u| &mut u.int_srcs);
    for src in srcs.flat_map(|e| &mut e.srcs) {
        let place = match src {
            SrcWire::Post { unit, index, .. } if *unit == rank => places.get(*index as usize),
            _ => None,
        };
        if let Some(place) = place {
            src.clone_from(place);
        }
    }
    (carried, lasting)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::frame::Pool;
    use coral_plan_schema::data::{CellWire, NodeIdWire};

    fn number(constant: i64) -> AffineWire {
        AffineWire {
            linear: LinearWire {
                constant,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        }
    }

    /// The fact of weight `node`, whose two cells lie at these buffers and offsets.
    fn weight(node: u64, cells: [(u64, i64); 2]) -> WeightFact {
        let cell = |(buffer, at)| CellWire {
            buffer: BufferIxWire(buffer),
            offset: number(at),
            width: 2,
        };
        let view = ViewWire {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            cells: cells.map(cell).into(),
            write_units: vec![],
            codec: 0,
            lane: number(0).linear,
        };
        let base = NodeIxWire(node);
        let target = TargetWire {
            node: NodeIdWire { base, sub: 0 },
            group: number(-1),
            index: number(0),
            element: number(0),
            pin: None,
        };
        (0, base, 0, AssertWire::Stores { view, target })
    }

    fn at(node: u64, begins: i64) -> (Home, i64) {
        (Home::Value(node, 0), begins)
    }

    /// A first build has weight 7 alone, from byte 16 of its buffer 3. Of the buffers that every
    /// plan numbers first, it lies in the second one, from byte 48.
    #[test]
    fn a_weight_of_a_first_build_is_said_where_every_plan_has_it() {
        let outlive = [(0, vec![at(7, 16)], 64)];
        let tables = [(0, vec![at(5, 0)], 8), (0, vec![at(6, 0), at(7, 48)], 96)];
        let frame = Frame::with_tables(
            Pool {
                regions: vec![],
                once: false,
            },
            &tables,
            &[],
        );
        let said = |fact| {
            let read = WeightRead::all(vec![fact], &outlive);
            read[0].in_frame(&frame)
        };
        assert_eq!(
            said(weight(7, [(3, 16), (3, 18)])),
            Ok(weight(7, [(1, 48), (1, 50)]))
        );
        // Weight 5 is not in the first build's list, weight 7 lies in two buffers.
        let none = |node| Err(BuildError::WeightPlace { node });
        assert_eq!(said(weight(5, [(3, 16), (3, 18)])), none(5));
        assert_eq!(said(weight(7, [(3, 16), (4, 18)])), none(7));
    }

    /// The first fact of a weight stays, also where another one says it in another buffer.
    #[test]
    fn a_weight_is_passed_on_once() {
        let (first, second) = (weight(7, [(1, 0), (1, 2)]), weight(8, [(1, 4), (1, 6)]));
        let mut held = PassedOn::default();
        for fact in [&first, &second, &weight(7, [(2, 0), (2, 2)]), &second] {
            held.add(fact);
        }
        assert_eq!(held.facts(), [first, second]);
    }
}
