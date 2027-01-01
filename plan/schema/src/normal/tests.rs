//! [`normal`](super::normal) is held against a slow rule that tries every order of the free
//! numbers. "Free" is a number that only the sorted lists name.
use super::names::Work;
use super::*;
use crate::ids::{BufferIxWire, ParamIxWire};
use std::time::Instant;

/// [`normal`], with this much work for the order of the names.
fn within(c: ContractWire, work: &mut Work) -> Result<ContractWire, &'static str> {
    crate::sorted::sorted_by(c, |c| places_within(c, work))
}

/// The lists of an event that are sorted.
fn sorted(e: &mut EventWire, see: &mut dyn FnMut(Kind, &mut u64)) {
    let EventWire {
        launches: _,
        preds: _,
        reads,
        writes,
        int_pre,
        int_post,
    } = e;
    reads
        .iter_mut()
        .chain(writes)
        .for_each(|v| super::view(v, see));
    int_pre
        .iter_mut()
        .chain(int_post)
        .for_each(|f| super::fact(f, see));
}

fn linear(constant: i64, params: &[u64]) -> LinearWire {
    let terms = params
        .iter()
        .map(|p| (1, VarWire::Param(ParamIxWire(*p))))
        .collect();
    LinearWire {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn affine(constant: i64, params: &[u64]) -> AffineWire {
    AffineWire {
        linear: linear(constant, params),
        words: vec![],
    }
}

/// Word `at` of buffer `b` is at least `least`.
fn fact(b: u64, at: i64, least: i64) -> AssertWire {
    let word = WordWire {
        buffer: BufferIxWire(b),
        index: linear(at, &[]),
        kind: WordKindWire::I32,
    };
    let conclusion = AffineWire {
        linear: linear(-least, &[]),
        words: vec![(1, word)],
    };
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

fn view(b: u64) -> ViewWire {
    let cells = vec![CellWire {
        buffer: BufferIxWire(b),
        offset: affine(0, &[]),
        width: 4,
    }];
    ViewWire {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        cells,
        write_units: vec![],
        codec: 0,
        lane: linear(0, &[]),
    }
}

/// One launch with a pointer to each of `slots`; the event reads `reads` and needs `int_pre`.
fn contract(slots: &[u64], reads: &[u64], int_pre: Vec<AssertWire>) -> ContractWire {
    let args = slots
        .iter()
        .map(|b| ArgWire::Ptr {
            buffer: BufferIxWire(*b),
            offset: affine(0, &[]),
        })
        .collect();
    let launch = LaunchWire {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args,
        comm: None,
    };
    let event = EventWire {
        launches: vec![launch],
        preds: vec![2, 0, 1],
        reads: reads.iter().map(|b| view(*b)).collect(),
        writes: vec![],
        int_pre,
        int_post: vec![],
    };
    ContractWire {
        events: vec![event],
        items: affine(1, &[]),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// The buffers the first event reads, in order.
fn read(c: &ContractWire) -> Vec<u64> {
    c.events[0]
        .reads
        .iter()
        .map(|v| v.cells[0].buffer.0)
        .collect()
}

#[test]
fn the_lists_follow_the_slots_and_the_rest_stays() {
    let c = contract(
        &[7, 3, 5],
        &[3, 5, 7],
        vec![fact(5, 0, 1), fact(3, 0, 1), fact(5, 0, 1)],
    );
    let n = normal(c.clone()).expect("no free number");
    assert_eq!(read(&n), [7, 3, 5]);
    assert_eq!(
        n.events[0].int_pre,
        [fact(3, 0, 1), fact(5, 0, 1)],
        "sorted, the repeat dropped"
    );
    assert_eq!(n.events[0].preds, [0, 1, 2]);
    assert_eq!(n.events[0].launches, c.events[0].launches);
    assert_eq!(normal(n.clone()), Ok(n), "a sorted contract stays");
}

/// Two reads of one buffer are two reads: only a repeated fact says nothing new.
#[test]
fn a_repeated_read_is_kept() {
    assert_eq!(
        read(&normal(contract(&[1], &[1, 1], vec![])).expect("no free number")),
        [1, 1]
    );
}

/// Buffers 8 and 9 have no slot, and only the facts tell them apart: whichever number each has, the
/// one with the lower bound comes first.
#[test]
fn a_number_without_a_slot_is_named_by_what_is_said_of_it() {
    let c = |low: u64, high: u64| {
        contract(
            &[1],
            &[high, 1, low],
            vec![fact(low, 0, 0), fact(high, 0, 5)],
        )
    };
    let (a, b) = (
        normal(c(8, 9)).expect("two free"),
        normal(c(9, 8)).expect("two free"),
    );
    let mut renamed = a.clone();
    sorted(&mut renamed.events[0], &mut |kind, b| {
        if kind == Kind::Buffer {
            *b = [8, 9].iter().position(|x| x == b).map_or(*b, |i| [9, 8][i]);
        }
    });
    assert_eq!(renamed, b);
    assert_ne!(read(&a), read(&b), "the contract keeps its own numbers");
}

/// Buffers 8 and 9 have no slot either, and by the facts 9 comes first. The term of an operand that
/// reads other items names 8: then 8 comes first, whatever the facts say.
#[test]
fn a_number_in_an_operands_term_is_named_by_it() {
    let facts = || vec![fact(8, 0, 0), fact(9, 0, 5)];
    let mut c = contract(&[1], &[8, 1, 9], facts());
    assert_eq!(read(&normal(c.clone()).expect("two free")), [1, 9, 8]);
    let word = WordWire {
        buffer: BufferIxWire(8),
        index: linear(0, &[]),
        kind: WordKindWire::I32,
    };
    let cont = AffineWire {
        linear: linear(-1, &[]),
        words: vec![(-1, word)],
    };
    let carry = OperandWire::Carry {
        init: 0,
        body: 0,
        cont: cont.clone(),
    };
    let extended = OperandWire::Extended {
        init: 0,
        body: 0,
        count: cont.clone(),
        own: OwnItemsWire::up_to_reader(),
    };
    // A word that says which item has the last member is one of the contract's too.
    let by_table = OperandWire::Extended {
        init: 0,
        body: 0,
        count: affine(1, &[]),
        own: OwnItemsWire {
            last: cont,
            every: 4,
        },
    };
    for of in [carry, extended, by_table] {
        c.body = vec![BodyNodeWire {
            op: 0,
            args: vec![of],
            len: affine(1, &[]),
        }];
        assert_eq!(read(&normal(c.clone()).expect("one free")), [1, 8, 9]);
    }
}

#[test]
fn a_changed_fact_is_another_form() {
    let form = |least| {
        normal(contract(&[1], &[1], vec![fact(1, 0, least), fact(1, 1, 0)]))
            .expect("no free number")
    };
    assert_ne!(form(0), form(1));
}

// ---------------------------------------------------------------- Contracts with many free numbers

/// Buffers 0 and 1 have a slot and parameter 0 is the item count; every other number is free.
const SLOTS: [u64; 2] = [0, 1];

/// A sorted list's entry: the event, the list (reads, writes, facts before, facts after), what else
/// it says, and the buffers and the parameters it names.
type Entry = (usize, usize, i64, Vec<u64>, Vec<u64>);

/// Two events with these entries.
fn many(entries: &[Entry]) -> ContractWire {
    let mut c = contract(&SLOTS, &[], vec![]);
    c.items = affine(0, &[0]);
    c.events.push(EventWire {
        launches: vec![],
        preds: vec![0],
        ..c.events[0].clone()
    });
    for (event, list, says, buffers, params) in entries {
        let bounds = vec![linear(*says, params)];
        let e = &mut c.events[*event];
        if *list < 2 {
            let cells = buffers.iter().map(|b| view(*b).cells.remove(0)).collect();
            [&mut e.reads, &mut e.writes][*list].push(ViewWire {
                bounds,
                cells,
                ..view(0)
            });
        } else {
            let word = |b: &u64| WordWire {
                buffer: BufferIxWire(*b),
                index: linear(0, &[]),
                kind: WordKindWire::I32,
            };
            let conclusion = AffineWire {
                linear: linear(0, &[]),
                words: buffers.iter().map(|b| (1, word(b))).collect(),
            };
            let f = AssertWire::AllHold {
                rank: 0,
                bounds,
                guards: vec![],
                conclusion,
            };
            [&mut e.int_pre, &mut e.int_post][*list - 2].push(f);
        }
    }
    c
}

/// `c` with `to(kind, n)` for every number `n`.
fn numbered(mut c: ContractWire, mut to: impl FnMut(Kind, u64) -> u64) -> ContractWire {
    let mut see = |kind, n: &mut u64| *n = to(kind, *n);
    kept(&mut c, &mut see);
    c.events.iter_mut().for_each(|e| sorted(e, &mut see));
    c
}

/// `c` with its numbers in the order in which it names them: two contracts that a rule returns are
/// one form when these are equal.
fn form(c: ContractWire) -> ContractWire {
    let mut naming = Naming::default();
    numbered(c, |kind, n| {
        naming.add(kind, n);
        naming.name(kind, n)
    })
}

/// Every order of `of`.
fn orders(of: &[u64]) -> Vec<Vec<u64>> {
    if of.is_empty() {
        return vec![vec![]];
    }
    let with = |i: usize| {
        let mut rest = of.to_vec();
        let first = rest.remove(i);
        orders(&rest)
            .into_iter()
            .map(move |o| [vec![first], o].concat())
    };
    (0..of.len()).flat_map(with).collect()
}

/// `c` with its lists sorted under the names `naming`.
fn sorted_by(mut c: ContractWire, naming: &Naming) -> ContractWire {
    for e in &mut c.events {
        e.preds.sort_unstable();
        e.reads.sort_by_cached_key(|v| naming.view(v));
        e.writes.sort_by_cached_key(|v| naming.view(v));
        for facts in [&mut e.int_pre, &mut e.int_post] {
            facts.sort();
            facts.dedup();
            facts.sort_by_cached_key(|f| naming.fact(f));
        }
    }
    c
}

/// The names of the numbers that are not free, and the free buffers and parameters in rising order.
fn free_numbers(c: &ContractWire) -> (Naming, Vec<u64>, Vec<u64>) {
    let (mut naming, mut all) = (Naming::default(), Naming::default());
    kept(&mut c.clone(), &mut |kind, n| naming.add(kind, *n));
    numbered(c.clone(), |kind, n| {
        all.add(kind, n);
        n
    });
    let free = |all: Vec<u64>, named: &[u64]| {
        let mut free: Vec<u64> = all.into_iter().filter(|n| !named.contains(n)).collect();
        free.sort_unstable();
        free
    };
    let (buffers, params) = (
        free(all.buffers, &naming.buffers),
        free(all.params, &naming.params),
    );
    (naming, buffers, params)
}

/// The judge: `c` sorted under the names that give the least lists, of every order of its free
/// numbers.
fn every_order(c: &ContractWire) -> ContractWire {
    let (naming, buffers, params) = free_numbers(c);
    let params = orders(&params);
    let namings = orders(&buffers).into_iter().flat_map(|b| {
        params
            .iter()
            .map(move |p| (b.clone(), p.clone()))
            .collect::<Vec<_>>()
    });
    let least = namings.map(|(b, p)| {
        let naming = Naming {
            buffers: [&naming.buffers[..], &b].concat(),
            params: [&naming.params[..], &p].concat(),
        };
        let c = sorted_by(c.clone(), &naming);
        let named = numbered(c.clone(), |kind, n| naming.name(kind, n));
        let lists = named
            .events
            .into_iter()
            .map(|e| (e.reads, e.writes, e.int_pre, e.int_post))
            .collect::<Vec<_>>();
        (lists, c)
    });
    least
        .min_by(|a, b| a.0.cmp(&b.0))
        .expect("one order at least")
        .1
}

/// A fixed sequence of numbers (a linear congruence), so that a failure repeats.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }

    fn shuffle<T>(&mut self, xs: &mut [T]) {
        for i in (1..xs.len()).rev() {
            let j = self.below(i + 1);
            xs.swap(i, j);
        }
    }

    /// `of` entries of at most six shapes over so many free buffers and parameters.
    fn entries(&mut self, buffers: usize, params: usize, of: usize) -> Vec<Entry> {
        let mut out: Vec<Entry> = vec![];
        let shapes = 1 + self.below(6);
        for _ in 0..of {
            // A free number twice as often as one that has a name.
            let mut some = |named: usize, free: usize| -> Vec<u64> {
                let count = self.below(3);
                let mut one = || match self.below(named + 2 * free) {
                    n if n < named => n as u64,
                    n => (named + (n - named) / 2) as u64,
                };
                (0..count).map(|_| one()).collect()
            };
            let (b, p) = (some(2, buffers), some(1, params));
            let shape = self.below(shapes);
            out.push((shape / 4, shape % 4, 0, b, p));
        }
        out
    }

    /// `c` as another author writes it: other numbers, and the lists in another order.
    fn rewritten(&mut self, c: &ContractWire) -> ContractWire {
        let (mut buffers, mut params): (Vec<u64>, Vec<u64>) =
            ((0..100).collect(), (0..100).collect());
        self.shuffle(&mut buffers);
        self.shuffle(&mut params);
        let mut c = numbered(c.clone(), |kind, n| {
            [&buffers, &params][kind as usize][n as usize]
        });
        for e in &mut c.events {
            self.shuffle(&mut e.reads);
            self.shuffle(&mut e.writes);
            self.shuffle(&mut e.int_pre);
            self.shuffle(&mut e.int_post);
        }
        c
    }
}

/// How `rule` and the judge compare on random pairs of contracts with up to four free buffers and
/// four free parameters: equal pairs and different pairs that both see so, one form for two
/// contracts, two forms for one contract.
fn judged(rule: impl Fn(&ContractWire) -> ContractWire) -> [usize; 4] {
    let mut dice = Dice(7);
    let mut found = [0; 4];
    for pair in 0..1500 {
        let (buffers, params, of) = (dice.below(5), dice.below(5), 1 + dice.below(6));
        let mut entries = dice.entries(buffers, params, of);
        let a = many(&entries);
        let b = match pair % 3 {
            0 => a.clone(),
            1 => {
                // One entry names another buffer.
                let at = dice.below(of);
                match entries[at].3.first_mut() {
                    Some(b) => *b = dice.below(2 + buffers) as u64,
                    None => entries[at].3.push(0),
                }
                many(&entries)
            }
            _ => many(&dice.entries(buffers, params, of)),
        };
        let b = dice.rewritten(&b);
        let same = form(every_order(&a)) == form(every_order(&b));
        let says = form(rule(&a)) == form(rule(&b));
        found[usize::from(same != says) * 2 + usize::from(!same)] += 1;
    }
    let [equal, different, split, merged] = found;
    [equal, different, merged, split]
}

fn rule(c: &ContractWire) -> ContractWire {
    normal(c.clone()).expect("little work")
}

#[test]
fn the_rule_agrees_with_every_order() {
    let [equal, different, merged, split] = judged(rule);
    println!("{equal} equal and {different} different pairs, both as every order says");
    assert_eq!(
        (merged, split),
        (0, 0),
        "one form for two contracts, two forms for one"
    );
    assert!(equal >= 500 && different >= 500, "{equal} and {different}");
}

/// Planted: the free numbers named in the author's order, as a rule without a search would.
#[test]
fn two_forms_for_one_contract_are_seen() {
    let [_, _, merged, split] = judged(|c| {
        let (naming, buffers, params) = free_numbers(c);
        let naming = Naming {
            buffers: [naming.buffers, buffers].concat(),
            params: [naming.params, params].concat(),
        };
        sorted_by(c.clone(), &naming)
    });
    assert!(split >= 50, "{split}");
    println!("{merged} merged and {split} split pairs by the author's order");
}

/// Planted: every free number taken for the first of its kind, as a rule that stops at equal
/// colours would.
#[test]
fn one_form_for_two_contracts_is_seen() {
    let [_, _, merged, split] = judged(|c| {
        let (naming, buffers, params) = free_numbers(c);
        rule(&numbered(c.clone(), |kind, n| match kind {
            Kind::Buffer if !naming.buffers.contains(&n) => buffers[0],
            Kind::Param if !naming.params.contains(&n) => params[0],
            _ => n,
        }))
    });
    assert_eq!(split, 0);
    assert!(merged >= 20, "{merged}");
    println!("{merged} merged pairs with one name for all");
}

/// With at most one free buffer and one free parameter there is one order only, so such a contract
/// gets the lists that every order gives.
#[test]
fn one_free_number_of_a_kind_keeps_the_lists() {
    let mut dice = Dice(11);
    for _ in 0..500 {
        let (buffers, params, of) = (dice.below(2), dice.below(2), 1 + dice.below(8));
        let c = many(&dice.entries(buffers, params, of));
        let c = dice.rewritten(&c);
        assert_eq!(rule(&c), every_order(&c));
    }
}

#[test]
fn many_free_numbers_have_one_form() {
    let mut dice = Dice(13);
    for _ in 0..200 {
        let (buffers, params) = (4 + dice.below(9), 4 + dice.below(9));
        let c = many(&dice.entries(buffers, params, 24));
        assert_eq!(form(rule(&dice.rewritten(&c))), form(rule(&c)));
    }
}

/// Entry `i` names these two free buffers.
fn pair(a: usize, b: usize) -> Entry {
    (1, 0, 0, vec![2 + a as u64, 2 + b as u64], vec![])
}

/// `count` rings of `len` free buffers from number `from` on: each buffer in an entry with the next
/// one of its ring.
fn rings(from: usize, count: usize, len: usize) -> Vec<Entry> {
    let ring =
        |r: usize| (0..len).map(move |i| pair(from + r * len + i, from + r * len + (i + 1) % len));
    (0..count).flat_map(ring).collect()
}

/// `entries`, and one free buffer in an entry with each of the first `n`: one part, whose names
/// look alike to every colour.
fn hub(n: usize, entries: Vec<Entry>) -> Vec<Entry> {
    (0..n)
        .map(|i| (1, 1, 0, vec![2 + n as u64, 2 + i as u64], vec![]))
        .chain(entries)
        .collect()
}

/// `n` free buffers, each in entries with two others, taken at random.
fn random_graph(dice: &mut Dice, n: usize) -> Vec<Entry> {
    let mut out = vec![];
    for _ in 0..2 {
        let mut to: Vec<usize> = (0..n).collect();
        dice.shuffle(&mut to);
        out.extend(to.into_iter().enumerate().map(|(a, b)| pair(a, b)));
    }
    out
}

/// Contracts that a search without parts, colours or exchanges does not finish. The work is held,
/// not the time.
#[test]
fn the_design_cases_take_little_work() {
    let one = |i: usize| (1, 0, 0, vec![2 + i as u64], vec![]);
    let both = |i: usize| (1, 0, 0, vec![2 + i as u64], vec![1 + i as u64]);
    let one_moved = |event, list| {
        let mut ring = rings(0, 1, 5);
        ring.iter_mut().for_each(|e| e.0 = 0);
        (ring[0].0, ring[0].1) = (event, list);
        ring
    };
    let cases: Vec<(&str, Vec<Entry>, u64)> = vec![
        ("a ring of 5, one of it a write", one_moved(0, 1), 5_000),
        (
            "a ring of 5, one of it in the other event",
            one_moved(1, 0),
            5_000,
        ),
        (
            "20 pairs of buffers",
            (0..20).map(|i| pair(2 * i, 2 * i + 1)).collect(),
            500,
        ),
        (
            "20 pairs of a buffer and a parameter",
            (0..20).map(both).collect(),
            500,
        ),
        ("10 rings of 5", rings(0, 10, 5), 5_000),
        (
            "24 that nothing tells apart",
            (0..24).map(one).collect(),
            500,
        ),
        (
            "24 in one entry each with one more",
            hub(24, vec![]),
            50_000,
        ),
        (
            "a ring of 3 and one of 4, joined",
            hub(7, [rings(0, 1, 3), rings(3, 1, 4)].concat()),
            5_000,
        ),
        ("8 rings of 3, joined", hub(24, rings(0, 8, 3)), 1_000_000),
        (
            "20 pairs, joined",
            hub(40, (0..20).map(|i| pair(2 * i, 2 * i + 1)).collect()),
            1_000_000,
        ),
    ];
    let mut dice = Dice(17);
    for (name, entries, most) in cases {
        let c = many(&entries);
        let mut work = Work {
            left: MOST_READS,
            refusal: TOO_MUCH_WORK,
        };
        let start = Instant::now();
        let n = within(c.clone(), &mut work).expect(name);
        let (took, reads) = (start.elapsed(), MOST_READS - work.left);
        println!("{name}: {reads} reads, {:.2} ms", took.as_secs_f64() * 1e3);
        for _ in 0..5 {
            assert_eq!(form(rule(&dice.rewritten(&c))), form(n.clone()), "{name}");
        }
        assert!(reads <= most, "{name}: {reads} reads");
    }
}

/// Graphs whose names every colour leaves alike, though not every one can take another's place.
#[test]
fn alike_to_every_colour_and_still_one_form() {
    let mut dice = Dice(19);
    for round in 0..100 {
        let n = 6 + round % 14;
        let graph = random_graph(&mut dice, n);
        let c = many(&hub(n, graph));
        let form_of_c = form(rule(&c));
        for _ in 0..3 {
            assert_eq!(form(rule(&dice.rewritten(&c))), form_of_c, "graph {round}");
        }
    }
}

/// Pieces in which each buffer stands beside three others, in one part. Every colour leaves all
/// buffers alike, each piece has many renamings of its own, and a buffer of one piece cannot take
/// the place of one of another. So a search that skips what a renaming does not allow, or goes back
/// too far, misses the least form for some numbers.
#[test]
fn pieces_with_renamings_of_their_own_have_one_form() {
    let pieces: [(usize, Vec<(usize, usize)>); 4] = [
        (
            4,
            (0..4).flat_map(|a| (0..a).map(move |b| (a, b))).collect(),
        ),
        (
            6,
            (0..3).flat_map(|a| (3..6).map(move |b| (a, b))).collect(),
        ),
        (
            6,
            (0..3)
                .flat_map(|a| [(a, (a + 1) % 3), (a + 3, (a + 1) % 3 + 3), (a, a + 3)])
                .collect(),
        ),
        (
            8,
            (0..8)
                .flat_map(|a| [1, 2, 4].map(|bit| (a, a ^ bit)))
                .filter(|(a, b)| a < b)
                .collect(),
        ),
    ];
    let mut dice = Dice(23);
    let mut most = 0;
    for round in 0..40 {
        let (mut n, mut graph) = (0, vec![]);
        for _ in 0..2 + round % 2 {
            let (size, beside) = &pieces[dice.below(4)];
            graph.extend(
                beside
                    .iter()
                    .flat_map(|(a, b)| [pair(n + a, n + b), pair(n + b, n + a)]),
            );
            n += size;
        }
        let c = many(&hub(n, graph));
        let form_of_c = form(rule(&c));
        for _ in 0..10 {
            let mut work = Work {
                left: MOST_READS,
                refusal: TOO_MUCH_WORK,
            };
            assert_eq!(
                form(within(dice.rewritten(&c), &mut work).expect("little work")),
                form_of_c,
                "round {round}"
            );
            most = most.max(MOST_READS - work.left);
        }
    }
    println!("two or three pieces of up to 8: at most {most} reads");
}

/// Two graphs of 16 buffers, each beside six others. When one buffer has a colour of its own the
/// colours split the rest into six and nine, and in the first graph the nine are not all alike.
#[test]
fn two_graphs_that_colours_do_not_tell_apart_have_forms_of_their_own() {
    let shrikhande = [(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)];
    let rook = [(1, 0), (2, 0), (3, 0), (0, 1), (0, 2), (0, 3)];
    let graph = |from: usize, steps: &[(usize, usize)]| -> Vec<Entry> {
        let beside = |x: usize| {
            steps
                .iter()
                .map(move |(a, b)| (x / 4 + a) % 4 * 4 + (x % 4 + b) % 4)
        };
        (0..16)
            .flat_map(|x| beside(x).map(move |y| pair(from + x, from + y)))
            .collect()
    };
    let mut dice = Dice(29);
    let mut forms = vec![];
    for graphs in [
        vec![shrikhande],
        vec![rook],
        vec![shrikhande, shrikhande],
        vec![shrikhande, rook],
        vec![rook, rook],
    ] {
        let entries = graphs
            .iter()
            .enumerate()
            .flat_map(|(i, steps)| graph(16 * i, steps))
            .collect();
        let c = many(&hub(16 * graphs.len(), entries));
        let mut work = Work {
            left: MOST_READS,
            refusal: TOO_MUCH_WORK,
        };
        let form_of_c = form(within(c.clone(), &mut work).expect("little work"));
        println!(
            "{} graphs of 16: {} reads",
            graphs.len(),
            MOST_READS - work.left
        );
        for _ in 0..5 {
            assert_eq!(form(rule(&dice.rewritten(&c))), form_of_c);
        }
        assert!(!forms.contains(&form_of_c));
        forms.push(form_of_c);
    }
}

/// The limit is on the work alone: 200 free numbers that nothing joins pass, and 400 in one part do
/// not.
#[test]
fn too_much_work_is_refused_by_name() {
    assert!(TOO_MUCH_WORK.contains(&format!(" {MOST_READS} ")));
    assert!(normal(many(
        &(0..200).map(|i| pair(2 * i, 2 * i + 1)).collect::<Vec<_>>()
    ))
    .is_ok());
    let c = many(&hub(
        400,
        (0..200).map(|i| pair(2 * i, 2 * i + 1)).collect(),
    ));
    let start = Instant::now();
    assert_eq!(normal(c), Err(TOO_MUCH_WORK));
    println!(
        "refused after {:.0} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
}
