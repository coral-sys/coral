//! The map against a slow model, which keeps one owner for each byte; the refusals; and planted
//! faults, each of which the model has to catch for its own reason.
use super::*;

/// The model keeps this many bytes of each allocation.
const BYTES: u64 = 24;
/// Allocations of a sequence.
const RANGES: u64 = 2;

/// Numbers from a fixed seed (splitmix64).
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }
}

/// The rule, byte by byte.
#[derive(Clone, Default)]
struct Model {
    /// For each allocation, its first address and the array of each byte.
    ranges: Vec<(u64, Vec<Option<LaidId>>)>,
    /// How each array was laid: its number, first address and length.
    laid: Vec<(LaidId, u64, u64)>,
}

impl Model {
    fn of(&self, address: u64) -> Option<LaidId> {
        let (at, owners) = self.ranges.iter().rfind(|(at, _)| *at <= address)?;
        *owners.get(usize::try_from(address - at).ok()?)?
    }

    fn has(&self, id: LaidId) -> bool {
        self.ranges.iter().any(|(_, o)| o.contains(&Some(id)))
    }

    /// Changes the owner of each byte as `to` says of its address and its owner.
    fn change(&mut self, to: impl Fn(u64, Option<LaidId>) -> Option<LaidId>) {
        for (at, owners) in &mut self.ranges {
            for (address, owner) in (*at..).zip(owners) {
                *owner = to(address, *owner);
            }
        }
    }

    fn lay(&mut self, at: u64, len: u64, array: LaidId) -> Vec<LaidId> {
        let had: Vec<LaidId> = self.live().map(|l| l.0).collect();
        self.change(|a, o| {
            if at <= a && a < at + len {
                Some(array)
            } else {
                o
            }
        });
        self.laid.push((array, at, len));
        had.into_iter().filter(|id| !self.has(*id)).collect()
    }

    fn live(&self) -> impl Iterator<Item = (LaidId, u64, u64)> + '_ {
        self.laid.iter().copied().filter(|l| self.has(l.0))
    }

    fn whole(&self, at: u64, len: u64) -> LaidOver {
        let owners: Vec<_> = (at..at + len).map(|a| self.of(a)).collect();
        let Some(first) = owners.iter().flatten().next() else {
            return LaidOver::Nothing;
        };
        if owners.contains(&None) {
            LaidOver::Short
        } else if owners.iter().all(|o| *o == Some(*first))
            && self.laid.contains(&(*first, at, len))
        {
            LaidOver::One(*first)
        } else {
            LaidOver::Mixed
        }
    }

    fn inside_one(&self, at: u64, len: u64) -> Option<Inside> {
        let id = self.of(at)?;
        let (_, first, _) = self.laid.iter().find(|l| l.0 == id)?;
        let offset = at - first;
        let all = len > 0 && (at..at + len).all(|a| self.of(a) == Some(id));
        all.then_some(Inside { id, offset })
    }
}

impl Model {
    /// Byte by byte; neighbours of one array are one part.
    fn pieces(&self, at: u64, len: u64) -> Vec<PieceOver> {
        let mut parts: Vec<PieceOver> = Vec::new();
        for address in at..at + len {
            let Some(over) = self.inside_one(address, 1) else {
                continue;
            };
            match parts.last_mut() {
                Some(p) if p.at + p.len == address && p.over.id == over.id => p.len += 1,
                _ => parts.push(PieceOver {
                    at: address,
                    len: 1,
                    over,
                }),
            }
        }
        parts
    }
}

/// What a planted fault does after the map has laid an array: the map, the map as it was, the first
/// address after the array, and what the map said is gone.
type Fault = fn(&mut RangeMap, &RangeMap, u64, &mut Vec<LaidId>);

fn copy(map: &RangeMap) -> RangeMap {
    RangeMap {
        allocations: map.allocations.clone(),
        next: map.next,
        pieces: map.pieces.clone(),
        newest: map.newest,
    }
}

/// Every byte alone: its array, and where in it.
fn compare_bytes(map: &RangeMap, model: &Model) -> Result<(), String> {
    for (at, _) in &model.ranges {
        for address in *at..at + BYTES {
            let (says, rule) = (map.inside_one(address, 1), model.inside_one(address, 1));
            if says != rule {
                return Err(format!(
                    "byte {address}: the map says {says:?}, the rule {rule:?}"
                ));
            }
        }
    }
    Ok(())
}

/// Every range of the allocations.
fn compare_ranges(map: &RangeMap, model: &Model) -> Result<(), String> {
    for (at, _) in &model.ranges {
        for from in 0..=BYTES {
            for len in 0..=BYTES - from {
                let asked = (at + from, len);
                let says = (map.whole(asked.0, len), map.inside_one(asked.0, len));
                let rule = (model.whole(asked.0, len), model.inside_one(asked.0, len));
                if says != rule {
                    return Err(format!(
                        "range {asked:?}: the map says {says:?}, the rule {rule:?}"
                    ));
                }
                let (says, rule) = (map.pieces(asked.0, len), model.pieces(asked.0, len));
                if says != rule {
                    return Err(format!(
                        "pieces of {asked:?}: the map says {says:?}, the rule {rule:?}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// How often arrays were laid and were gone.
type Seen = [u32; 2];

/// One sequence of calls. The error names the first difference between the map and the model.
fn sequence(
    dice: &mut Dice,
    calls: u32,
    fault: Option<Fault>,
    seen: &mut Seen,
) -> Result<(), String> {
    let mut map = RangeMap::new();
    let mut model = Model::default();
    for _ in 0..RANGES {
        let at = map.alloc(BYTES).map_err(|e| e.to_string())?;
        model.ranges.push((at, vec![None; BYTES as usize]));
    }
    let mut number = 0;
    for _ in 0..calls {
        number += 1 + dice.below(3);
        let new = LaidId(number);
        let from = dice.below(BYTES);
        let len = 1 + dice.below(BYTES - from);
        let at = model.ranges[dice.below(RANGES) as usize].0 + from;
        let before = copy(&map);
        let mut says = map.lay(at, len, new).map_err(|e| e.to_string())?;
        if let Some(fault) = fault {
            fault(&mut map, &before, at + len, &mut says);
        }
        let mut rule = model.lay(at, len, new);
        says.sort_unstable();
        rule.sort_unstable();
        for id in &says {
            if !rule.contains(id) {
                return Err(format!("{id:?} was given back too early"));
            }
        }
        if says != rule {
            return Err(format!("gone: the map says {says:?}, the rule {rule:?}"));
        }
        seen[0] += 1;
        seen[1] += rule.len() as u32;
        compare_bytes(&map, &model)?;
    }
    compare_ranges(&map, &model)
}

fn sequences(fault: Option<Fault>) -> (Seen, Result<(), String>) {
    let mut dice = Dice(20_261_230);
    let mut seen = [0; 2];
    for at in 0..300 {
        if let Err(why) = sequence(&mut dice, 1 + at % 24, fault, &mut seen) {
            return (seen, Err(why));
        }
    }
    (seen, Ok(()))
}

#[test]
fn the_map_follows_the_rule_byte_by_byte() {
    let (seen, end) = sequences(None);
    assert_eq!(end, Ok(()));
    assert!(seen.iter().all(|n| *n > 100), "too few of a kind: {seen:?}");
}

/// The array that byte `address` belongs to.
fn owner(map: &RangeMap, address: u64) -> Option<LaidId> {
    map.inside_one(address, 1).map(|i| i.id)
}

/// A long array forgets what it has after a short one that was laid over its middle or its front.
fn tail_forgotten(map: &mut RangeMap, before: &RangeMap, end: u64, _: &mut Vec<LaidId>) {
    let was = owner(before, end - 1);
    let mut upto = end;
    while was.is_some() && owner(map, upto) == was {
        upto += 1;
    }
    if upto > end {
        map.pieces.clear(end, upto);
    }
}

/// An array is given back as soon as its last byte is covered, though it has others.
fn too_early(map: &mut RangeMap, before: &RangeMap, end: u64, gone: &mut Vec<LaidId>) {
    gone.extend(
        owner(before, end - 1)
            .filter(|id| map.pieces(0, u64::MAX).iter().any(|p| p.over.id == *id)),
    );
}

/// One array that has no byte left is not named.
fn never(_: &mut RangeMap, _: &RangeMap, _: u64, gone: &mut Vec<LaidId>) {
    gone.pop();
}

#[test]
fn each_planted_fault_is_caught_for_its_reason() {
    let cases: [(Fault, &str); 3] = [
        (tail_forgotten, "the map says None, the rule Some"),
        (too_early, "was given back too early"),
        (never, "gone: the map says []"),
    ];
    for (fault, why) in cases {
        let said = sequences(Some(fault)).1.expect_err("a fault");
        assert!(said.contains(why), "wanted {why:?}, got {said:?}");
    }
}

fn one_range() -> (RangeMap, u64) {
    let mut map = RangeMap::new();
    let at = map.alloc(1000).expect("addresses");
    (map, at)
}

#[test]
fn a_long_array_stays_with_its_tail() {
    let (mut map, at) = one_range();
    assert_eq!(map.lay(at, 1000, LaidId(1)), Ok(vec![]));
    assert_eq!(map.lay(at, 100, LaidId(2)), Ok(vec![]));
    let tail = Inside {
        id: LaidId(1),
        offset: 100,
    };
    assert_eq!(map.inside_one(at + 100, 900), Some(tail));
    assert_eq!(map.whole(at, 100), LaidOver::One(LaidId(2)));
    assert_eq!(map.whole(at, 1000), LaidOver::Mixed);
    assert_eq!(map.whole(at + 100, 900), LaidOver::Mixed);
    assert_eq!(map.lay(at + 100, 900, LaidId(3)), Ok(vec![LaidId(1)]));
}

#[test]
fn the_pieces_of_a_range_leave_out_what_no_array_has() {
    let (mut map, at) = one_range();
    assert_eq!(map.lay(at, 100, LaidId(1)), Ok(vec![]));
    assert_eq!(map.lay(at + 200, 100, LaidId(2)), Ok(vec![]));
    let part = |from, len, id, offset| PieceOver {
        at: at + from,
        len,
        over: Inside {
            id: LaidId(id),
            offset,
        },
    };
    let both = vec![part(50, 50, 1, 50), part(200, 10, 2, 0)];
    assert_eq!(map.pieces(at + 50, 160), both);
    assert_eq!(map.pieces(at + 100, 100), vec![]);
    assert_eq!(map.pieces(at + 50, 0), vec![]);
    assert_eq!(map.pieces(at + 250, u64::MAX), vec![part(250, 50, 2, 50)]);
}

#[test]
fn addresses_are_new_multiples_of_256_and_end_with_the_number() {
    let mut map = RangeMap::new();
    let mut end = 0;
    for len in [1, 256, 257, 0, 0, 5000] {
        let at = map.alloc(len).expect("addresses");
        assert!(at.is_multiple_of(256) && at > end, "{at} after {end}");
        assert!(map.inside(at, len) && !map.inside(at, len + 1));
        end = at + len.max(1) - 1;
    }
    assert!(!map.inside(0, 0) && !map.inside(255, 1) && !map.inside(u64::MAX, 1));
    let next = map.next;
    for len in [u64::MAX, u64::MAX - next + 1, u64::MAX - next] {
        assert_eq!(map.alloc(len), Err(RangeRefusal::NoAddresses));
    }
    // The last grains that fit: their end is still a number.
    let last = (u64::MAX - next) / 256 * 256;
    assert_eq!(map.alloc(last), Ok(next));
    assert_eq!(map.lay(next, last, LaidId(1)), Ok(vec![]));
    assert_eq!(map.alloc(1), Err(RangeRefusal::NoAddresses));
    // A range that would end past the number.
    assert_eq!(map.whole(next, u64::MAX), LaidOver::Short);
    assert_eq!(map.whole(u64::MAX, u64::MAX), LaidOver::Nothing);
    assert_eq!(map.inside_one(next, u64::MAX), None);
}

/// Each refusal by its own reason, and none changes the map.
#[test]
fn each_refusal_has_its_reason_and_changes_nothing() {
    let (mut map, at) = one_range();
    let other = map.alloc(1000).expect("addresses");
    assert_eq!(map.lay(at, 500, LaidId(5)), Ok(vec![]));
    assert_eq!(map.lay(at + 400, 200, LaidId(7)), Ok(vec![]));
    let before = format!("{map:?}");
    let id = LaidId(8);
    assert_eq!(map.lay(at, 0, id), Err(RangeRefusal::Empty));
    assert_eq!(map.lay(at, 1001, id), Err(RangeRefusal::Outside));
    assert_eq!(map.lay(at, other - at + 1, id), Err(RangeRefusal::Outside));
    assert_eq!(map.lay(at + 1, u64::MAX, id), Err(RangeRefusal::Outside));
    assert_eq!(map.lay(at, 10, LaidId(7)), Err(RangeRefusal::UsedId));
    assert_eq!(map.lay(at, 10, LaidId(6)), Err(RangeRefusal::UsedId));
    assert_eq!(format!("{map:?}"), before);
    // The same call with nothing wrong.
    assert_eq!(map.lay(at + 400, 200, id), Ok(vec![LaidId(7)]));
    assert_eq!(map.whole(at + 400, 200), LaidOver::One(id));
}

/// **The ranges of a launch are held against each other as by pairs**: the same yes and no for
/// each, whatever lies there, and a clash that it names is one.
#[test]
fn the_ranges_of_a_launch_clash_just_where_two_of_them_do() {
    let mut dice = Dice(7);
    let mut seen = [0; 4];
    for _ in 0..3000 {
        let mut map = RangeMap::new();
        let at = map.alloc(BYTES).unwrap();
        for id in 1..=dice.below(6) {
            let from = dice.below(BYTES);
            let len = 1 + dice.below(BYTES - from);
            map.lay(at + from, len, LaidId(id)).unwrap();
        }
        let mut ranges = LaunchRanges::new(&map);
        let mut all: Vec<LaunchRange> = vec![];
        for _ in 0..8 {
            let from = dice.below(BYTES);
            let one = LaunchRange {
                at: at + from,
                len: dice.below(6).min(BYTES - from),
                alone: dice.below(3) == 0,
            };
            let clash = |o: &LaunchRange| {
                (o.alone || one.alone) && o.at < one.at + one.len && one.at < o.at + o.len
            };
            let said = ranges.add(one.at, one.len, one.alone);
            assert_eq!(
                said.clash.is_some(),
                all.iter().any(clash),
                "{one:?} {all:?}"
            );
            seen[usize::from(said.clash.is_some())] += 1;
            seen[2 + usize::from(said.of.is_some())] += 1;
            match said.clash {
                Some(i) => assert!(clash(&all[i])),
                None => all.push(one),
            }
            if let Some(of) = said.of {
                let inside = Inside {
                    id: of.id,
                    offset: one.at - of.at,
                };
                assert_eq!(map.inside_one(one.at, one.len), Some(inside));
            }
        }
    }
    assert!(seen.iter().all(|n| *n > 1000), "{seen:?}");
}
