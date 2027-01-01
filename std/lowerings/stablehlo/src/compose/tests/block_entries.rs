//! DeepSeek-V4's entry of a block from a contract written by hand (`entry_rows` of the TPU's V4
//! parts): the values and the gates of the block's rows, read through a window, their mean, and its
//! store by the row that ends the block. The tables and the step are those of [`super::window`].
//! In V4 each chip makes its part of an entry by raw rows of its own, and the parts are joined over
//! the chips for the same rows alone ([`Entry::in_parts`]).
use super::super::view::{linear, sum, word};
use super::by_hand::{dim, Hand, LIVE, REQUESTS};
use super::kept_own_rows::{before, fits, of_had, HAD};
use super::kept_read::run;
use super::kept_rows::{ask, entry_at, numbers_at, store};
use super::window::{ofs, slid_slots, words, By, C, LISTED, OWN, P, ROWS, STARTS, TABLE};
use super::ranks::case_left;
use super::bf16_bits;
use crate::checked::unit::{SeenAs, Unchecked};
use crate::ir::Element::{Bf16, F32, I32, I64, U16, U32};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;

/// The numbers of an entry, those that a raw row has in front of its values, if nothing else is
/// said, and those behind its gates, which are another compressor's.
const WIDTH: usize = 3;
pub(super) const AT: usize = 2;
const BEHIND: usize = 1;
/// Entries a page of their store.
pub(super) const EACH: usize = 4;
const RAW: BufferIxWire = BufferIxWire(3);
const TO: BufferIxWire = BufferIxWire(5);
const SLOTS: BufferIxWire = BufferIxWire(6);
const RAW_SLOTS: BufferIxWire = BufferIxWire(8);
/// The entries' table of pages, the places of the rows in the table of those that end a block, and
/// how many blocks are closed at a row. No program is given them.
const ENTRY_TABLE: BufferIxWire = BufferIxWire(930);
const NTH: BufferIxWire = BufferIxWire(931);
pub(super) const CLOSED: BufferIxWire = BufferIxWire(932);
/// Pages of entries that a request lists.
pub(super) const LONG: usize = 2;

/// A kind of entry, and how the step is laid.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub block: usize,
    /// Blocks before its own that it is made of too: none or one.
    pub before: usize,
    /// Whether the step makes and stores its raw rows itself.
    pub own: bool,
    /// Whether a row's own numbers are added to its entry before the store.
    pub added: bool,
    /// Numbers of a raw row in front of its values.
    pub at: usize,
    /// Other numbers by another one.
    pub seed: usize,
}

/// The rows that end a block, by the facts of `closed_blocks` and `closing_rows`.
fn closing(by: &By, block: i64, which: BufferIxWire, many: i64) -> Vec<AssertWire> {
    let hold = |bounds: Vec<LinearWire>, guards: Vec<AffineWire>, conclusion| AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    };
    let live = || linear(0, &[(1, LIVE)]);
    let of_requests = || vec![live(), linear(0, &[(1, REQUESTS)])];
    let less = |more: i64| {
        let words = [
            (block, ofs(CLOSED, 0, 0)),
            (-1, ofs(by.lens, 0, 1)),
            (1, ofs(by.starts, 1, 1)),
        ];
        sum(more - 1, &[(-1, dim(0))], &words)
    };
    let nth = |s: i64| sum(0, &[(-s, dim(1))], &[(s, ofs(NTH, 0, 0))]);
    let row = |s: i64| sum(0, &[(-s, dim(0))], &[(s, ofs(which, 0, 1))]);
    let ends = [by.own(0, 1), vec![less(0)]].concat();
    let mut whole = by.behind(1, 1, (0, 1));
    whole.words[2] = (-block, ofs(CLOSED, 0, 0));
    let all = || vec![live(), linear(many, &[])];
    vec![
        hold(of_requests(), by.own(0, 1), whole),
        hold(of_requests(), by.own(0, 1), less(block - 1)),
        hold(
            vec![linear(ROWS as i64, &[])],
            vec![],
            sum(many - 1, &[], &[(-1, ofs(NTH, 0, 0))]),
        ),
        hold(of_requests(), ends, sum(0, &[], &[(1, ofs(NTH, 0, 0))])),
        hold(all(), vec![nth(1), nth(-1)], row(1)),
        hold(all(), vec![nth(1), nth(-1)], row(-1)),
        hold(all(), vec![row(1), row(-1)], nth(1)),
        hold(all(), vec![row(1), row(-1)], nth(-1)),
    ]
}

/// That a row's slot is the place of its position in the entries' store, which keeps every page:
/// by the store's slots and its table of pages.
pub(super) fn slot_is_place(
    by: &By,
    block: i64,
    (slots, table): (BufferIxWire, BufferIxWire),
) -> [AssertWire; 2] {
    let (page, long) = (EACH as i64 * block, LONG as i64);
    let place = |s: i64| {
        let words = [(-s, ofs(by.lens, 0, 1)), (s, ofs(by.starts, 1, 1))];
        sum(0, &[(s * page, dim(2)), (s, dim(3)), (-s, dim(0))], &words)
    };
    let mut guards = by.own(0, 1);
    guards.extend([place(1), place(-1)]);
    let slot = word(slots, WordKindWire::I64, 0, &[(1, dim(0))]);
    let entry = [(long, dim(1)), (1, dim(2))];
    let its_page = word(table, WordKindWire::I32, 0, &entry);
    [1, -1].map(|s| AssertWire::AllHold {
        rank: 4,
        bounds: vec![
            linear(0, &[(1, LIVE)]),
            linear(0, &[(1, REQUESTS)]),
            linear(long, &[]),
            linear(page, &[]),
        ],
        guards: guards.clone(),
        conclusion: sum(
            0,
            &[(-s, dim(3))],
            &[(s, slot.clone()), (-s * page, its_page.clone())],
        ),
    })
}

impl Entry {
    fn most(self) -> usize {
        self.block * (1 + self.before)
    }

    /// Values of a raw row, and as many gates.
    fn all(self) -> usize {
        WIDTH * (1 + self.before)
    }

    fn wide(self) -> usize {
        self.at + 2 * self.all() + BEHIND
    }

    /// Room for the rows that end a block, as the host's table has it.
    fn many(self) -> usize {
        ROWS.div_ceil(self.block) + 2
    }

    /// The unit.
    pub(super) fn unit(self) -> (Hand, By) {
        let mut h = Hand::new(ROWS as i64, 0);
        let by = By {
            window: self.most(),
            ..By::new(&mut h)
        };
        let n = |x: usize| x as i64;
        let of = |x: &[usize]| x.iter().map(|x| *x as u64).collect::<Vec<u64>>();
        let raw = h.array(U32, &of(&[P, C, self.wide()]));
        let which = h.array(I32, &of(&[self.many()]));
        let to = h.array(U16, &of(&[4, EACH, WIDTH]));
        let slots = h.array(I64, &of(&[ROWS]));
        assert_eq!((raw, to, slots), (RAW, TO, SLOTS));
        let all = self.all();
        let firsts = [self.at, self.at + all];
        let mut args = vec![];
        if self.own {
            let x = h.array(U32, &of(&[ROWS, 2 * all]));
            assert_eq!(h.array(I64, &of(&[ROWS])), RAW_SLOTS);
            let x = h.row(x, F32, n(2 * all));
            for (first, at) in firsts.into_iter().zip([0, all]) {
                let words = of(&[1, 2 * all, at, all]);
                let made = h.node("coral/slice", &words, std::slice::from_ref(&x), n(all));
                let view = numbers_at(raw, RAW_SLOTS, (n(self.wide()), F32), (n(first), n(all)));
                store(&mut h, view, RAW_SLOTS, made.clone());
                args.push(made);
            }
            ask(&mut h, RAW_SLOTS, n(C));
            let tables = [by.table, by.lens, by.starts, by.first];
            h.event().int_pre.extend(slid_slots(RAW_SLOTS, tables));
            h.event().int_pre.push(fits(&by));
            h.event().int_pre.extend(of_had(&by));
        }
        for (part, first) in firsts.into_iter().enumerate() {
            let mut port = run(&by, (raw, F32), [4 * self.wide(), 4 * first, all]);
            let init = h.contract.inputs.len() as u64;
            if self.own {
                port.view.guards[2] = sum(-1, &[(-1, dim(1))], &before(&by, 1, (0, 3)));
                port.members = sum(0, &[], &[(1, ofs(HAD, 0, 0))]);
                args[part] = OperandWire::Extended {
                    init,
                    body: part as u64,
                    count: by.behind(1, 1, (0, 3)),
                    own: OwnItemsWire::up_to_reader(),
                };
            } else {
                args.push(OperandWire::Input(init));
            }
            h.contract.inputs.push(port);
        }
        let words = of(&[self.block, self.before, WIDTH, 0]);
        let mut made = h.node("coral/block-entry", &words, &args, n(WIDTH));
        if self.added {
            let own = h.array(U16, &of(&[ROWS, WIDTH]));
            let own = h.row(own, Bf16, n(WIDTH));
            made = h.node("coral/add", &of(&[WIDTH, 2, 0]), &[made, own], n(WIDTH));
        }
        let block = n(self.block);
        let mut o = entry_at(block, (to, slots), (n(WIDTH), Bf16), (0, n(WIDTH)));
        o.source = made;
        h.event().writes.push(o.view.clone());
        h.contract.outputs.push(o);
        ask(&mut h, slots, n(EACH) * block);
        h.event().int_pre.extend(by.facts());
        h.event()
            .int_pre
            .extend(slot_is_place(&by, block, (SLOTS, ENTRY_TABLE)));
        h.event()
            .int_pre
            .extend(closing(&by, block, which, n(self.many())));
        (h, by)
    }

    /// The unit of `chips` chips, each with raw rows of its own, which it makes and stores as
    /// [`Entry::unit`] does, and its part of each entry. The parts are joined, and each chip stores
    /// the whole: with `behind` what it makes of the join for itself. The tables are one for all
    /// chips. Besides the unit it gives the number of the join among the nodes.
    fn in_parts(self, chips: usize, behind: bool) -> (Hand, usize) {
        let mut h = Hand::new(ROWS as i64, 0);
        let by = By {
            window: self.most(),
            ..By::new(&mut h)
        };
        let n = |x: usize| x as i64;
        let of = |x: &[usize]| x.iter().map(|x| *x as u64).collect::<Vec<u64>>();
        let (all, whole) = (self.all(), WIDTH * chips);
        let which = h.array(I32, &of(&[self.many()]));
        let [slots, raw_slots] = [0; 2].map(|_| h.array(I64, &of(&[ROWS])));
        let mut each = |shape: &[usize], element| -> Vec<BufferIxWire> {
            let one = |chip| {
                let b = h.array(element, &of(shape));
                h.on_chip(b.0 as usize, chip);
                b
            };
            (0..chips).map(one).collect()
        };
        let made = each(&[ROWS, 2 * all], U32);
        let raws = each(&[P, C, self.wide()], U32);
        let kept = each(&[4, EACH, whole], U16);
        let mut parts = vec![];
        for (x, raw) in made.into_iter().zip(raws) {
            let x = h.row(x, F32, n(2 * all));
            let mut args = vec![];
            for at in [0, all] {
                let words = of(&[1, 2 * all, at, all]);
                let made = h.node("coral/slice", &words, std::slice::from_ref(&x), n(all));
                let run = (n(self.at + at), n(all));
                let view = numbers_at(raw, raw_slots, (n(self.wide()), F32), run);
                store(&mut h, view, raw_slots, made);
                let body = h.contract.body.len() as u64 - 1;
                let mut port = super::kept_read::run(
                    &by,
                    (raw, F32),
                    [4 * self.wide(), 4 * (self.at + at), all],
                );
                port.view.guards[2] = sum(-1, &[(-1, dim(1))], &before(&by, 1, (0, 3)));
                port.members = sum(0, &[], &[(1, ofs(HAD, 0, 0))]);
                args.push(OperandWire::Extended {
                    init: h.contract.inputs.len() as u64,
                    body,
                    count: by.behind(1, 1, (0, 3)),
                    own: OwnItemsWire::up_to_reader(),
                });
                h.contract.inputs.push(port);
            }
            let words = of(&[self.block, self.before, WIDTH, 0]);
            parts.push(h.node("coral/block-entry", &words, &args, n(WIDTH)));
        }
        let words = [vec![1], vec![WIDTH; chips]].concat();
        let joined = h.node("coral/concat", &of(&words), &parts, n(whole));
        let join = h.contract.body.len() - 1;
        for to in kept {
            let mut source = joined.clone();
            if behind {
                source = h.node(
                    "coral/slice",
                    &of(&[1, whole, 0, whole]),
                    &[source],
                    n(whole),
                );
            }
            let line = (n(whole), Bf16);
            let o = entry_at(n(self.block), (to, slots), line, (0, n(whole)));
            h.event().writes.push(o.view.clone());
            h.contract.outputs.push(OutputWire { source, ..o });
        }
        ask(&mut h, raw_slots, n(C));
        let tables = [by.table, by.lens, by.starts, by.first];
        let block = n(self.block);
        ask(&mut h, slots, n(EACH) * block);
        let facts = [
            slid_slots(raw_slots, tables).to_vec(),
            vec![fits(&by)],
            of_had(&by).to_vec(),
            by.facts().to_vec(),
            slot_is_place(&by, block, (slots, ENTRY_TABLE)).to_vec(),
            closing(&by, block, which, n(self.many())),
        ];
        h.event().int_pre.extend(facts.concat());
        (h, join)
    }

    /// What the buffers of that unit hold before the step and behind it. Chip `c`'s part is this
    /// entry with other numbers, those of seed `c`.
    fn numbers_in_parts(self, chips: usize) -> [Vec<Vec<f64>>; 2] {
        let of: Vec<[Vec<Vec<f64>>; 2]> = (0..chips)
            .map(|seed| Entry { seed, ..self }.numbers())
            .collect();
        [0, 1].map(|when| {
            let at = |c: usize, b: BufferIxWire| of[c][when][b.0 as usize].clone();
            let made = BufferIxWire(RAW_SLOTS.0 - 1);
            let lines: Vec<f64> = (0..4 * EACH)
                .flat_map(|l| (0..chips).flat_map(move |c| (0..WIDTH).map(move |e| (l, c, e))))
                .map(|(l, c, e)| of[c][when][TO.0 as usize][l * WIDTH + e])
                .collect();
            let tables = [0, 1, 2, 4, SLOTS.0, RAW_SLOTS.0].map(|b| at(0, BufferIxWire(b)));
            let own = [made, RAW].into_iter();
            let own = own.flat_map(|b| (0..chips).map(move |c| (c, b)));
            let own: Vec<Vec<f64>> = own.map(|(c, b)| at(c, b)).collect();
            [tables.to_vec(), own, vec![lines; chips]].concat()
        })
    }

    /// The values and the gates of position `p` of request `r`. Among a few positions one behind
    /// the other no two gates are nearer than 200, so an entry is one row's value, exactly.
    fn raw(self, r: usize, p: usize) -> Vec<f64> {
        let all = self.all();
        let value = |e: usize| ((p * 7 + e * 5 + r * 3 + self.seed * 17) % 61) as f64 / 8.0 - 3.75;
        let gate = |e: usize| -200.0 * ((p * 5 + e * 3 + r + self.seed) % 11) as f64;
        (0..all).map(value).chain((0..all).map(gate)).collect()
    }

    /// The entry of the block that ends at position `own` of request `r`.
    fn entry(self, r: usize, own: usize) -> Vec<f64> {
        let first = own as i64 + 1 - self.most() as i64;
        let of = |e: usize| {
            // The block before takes the first numbers of a row, the block itself the next.
            let places = (0..self.most()).filter_map(|k| {
                let p = usize::try_from(first + k as i64).ok()?;
                let e = match self.before {
                    0 => e,
                    _ => k / self.block * WIDTH + e,
                };
                let row = self.raw(r, p);
                Some((row[self.all() + e], row[e]))
            });
            let best = places.reduce(|a, b| if b.0 > a.0 { b } else { a });
            best.expect("a row").1
        };
        (0..WIDTH).map(of).collect()
    }

    /// Whether row `t` ends a block.
    fn ends(self, t: usize) -> bool {
        (OWN[t].2 + 1).is_multiple_of(self.block)
    }
}

fn bits(x: &[f64]) -> Vec<f64> {
    x.iter().map(|x| f64::from((*x as f32).to_bits())).collect()
}

impl Entry {
    /// The numbers that row `t` adds to its entry.
    fn beside(self, t: usize) -> Vec<f64> {
        (0..WIDTH)
            .map(|e| (t * 3 + e + self.seed) as f64 / 8.0)
            .collect()
    }

    /// What each buffer of the unit holds before the step and behind it. Every number of the raw
    /// store that no entry of the step is made of is none.
    pub(super) fn numbers(self) -> [Vec<Vec<f64>>; 2] {
        let ends: Vec<usize> = (0..ROWS).filter(|t| self.ends(*t)).collect();
        assert!(!ends.is_empty() && ends.len() < ROWS);
        let mut table = vec![-1.0; self.many()];
        for (at, t) in ends.iter().enumerate() {
            table[at] = *t as f64;
        }
        // The raw rows: those that are read, and those of the step where it makes them.
        let line = |r: usize, p: usize| {
            let first = OWN.iter().find(|o| o.0 == r).expect("a request").1;
            super::kept_read::line(r, p, first)
        };
        let wide = self.wide();
        let mut raw = vec![f64::from(0x7fc0_0000); P * C * wide];
        let of_step = |r: usize, p: usize| OWN.iter().any(|o| (o.0, o.2) == (r, p));
        let put = |raw: &mut Vec<f64>, r: usize, p: usize| {
            let row = bits(&self.raw(r, p));
            raw[line(r, p) * wide + self.at..][..row.len()].copy_from_slice(&row);
        };
        for t in &ends {
            let (r, _, last) = OWN[*t];
            for p in (last + 1).saturating_sub(self.most())..=last {
                if !(self.own && of_step(r, p)) {
                    put(&mut raw, r, p);
                }
            }
        }
        // The entries: request 0 lists pages 2 and 0, request 1 page 3.
        let page = EACH * self.block;
        let slots = OWN.map(|(r, _, p)| [[2, 0], [3, 1]][r][p / page] * page + p % page);
        let old: Vec<f64> = (0..4 * EACH * WIDTH)
            .map(|i| ((i * 37 + self.seed) % 251) as f64)
            .collect();
        let mut entries = old.clone();
        for t in &ends {
            let at = (slots[*t] + 1) / self.block - 1;
            let mut entry = self.entry(OWN[*t].0, OWN[*t].2);
            if self.added {
                let own = self.beside(*t);
                entry.iter_mut().zip(own).for_each(|(x, y)| *x += y);
            }
            entries[at * WIDTH..][..WIDTH].copy_from_slice(&bf16_bits(&entry));
        }
        let mut given = vec![
            words(&TABLE),
            words(&LISTED),
            words(&STARTS),
            raw,
            table,
            old,
            words(&slots),
        ];
        let mut behind = given.clone();
        behind[TO.0 as usize] = entries;
        if self.own {
            let made: Vec<f64> = OWN.iter().flat_map(|o| bits(&self.raw(o.0, o.2))).collect();
            given.extend([made, words(&OWN.map(|o| line(o.0, o.2)))]);
            OWN.iter()
                .for_each(|o| put(&mut behind[RAW.0 as usize], o.0, o.2));
        }
        if self.added {
            let all: Vec<f64> = (0..ROWS).flat_map(|t| self.beside(t)).collect();
            given.push(bf16_bits(&all));
        }
        behind.extend_from_slice(&given[behind.len()..]);
        [given, behind]
    }
}

/// The entries of the blocks that end in the step go to their places, and all else stays.
#[test]
fn the_rows_that_end_a_block_make_its_entry() {
    let kinds = [(3, 1, "both-blocks"), (4, 0, "one-block")];
    for (block, before, name) in kinds {
        for (kind, own, named, added) in [
            ("named", false, true, false),
            ("each", false, false, false),
            ("own", true, true, false),
            ("added", true, true, true),
        ] {
            let of = Entry {
                block,
                before,
                own,
                added,
                at: AT,
                seed: 0,
            };
            let (mut h, by) = of.unit();
            if !named {
                let which = BufferIxWire(4);
                let facts = closing(&by, block as i64, which, of.many() as i64);
                h.event().int_pre.retain(|f| !facts.contains(f));
            }
            let module = h.module();
            let module = module.unwrap_or_else(|why| panic!("{name}, {kind}: {why:?}"));
            let [given, behind] = of.numbers();
            let name = format!("unit-entry-{name}-{kind}");
            case_left(&name, &module, &given, &behind, 0.0);
        }
    }
}

fn refused(change: impl FnOnce(&mut Hand, &By)) -> &'static str {
    let of = Entry {
        block: 3,
        before: 1,
        own: false,
        added: false,
        at: AT,
        seed: 0,
    };
    let (mut h, by) = of.unit();
    change(&mut h, &by);
    match h.module() {
        Err(EmitError::View { why, .. } | EmitError::Unit { why, .. }) => why,
        other => panic!("{other:?}"),
    }
}

/// The program has the entries of the rows that end a block alone, so nothing else may be made of
/// one.
#[test]
fn an_entry_of_another_row_is_not_given() {
    let made = |h: &Hand| OperandWire::Body(h.contract.body.len() as u64 - 1);
    let why = refused(|h, _| {
        let out = h.array(Bf16, &[ROWS as u64, WIDTH as u64]);
        let made = made(h);
        h.store(out, Bf16, WIDTH as i64, made);
    });
    assert!(why.contains("rows that do not end its block"), "{why}");
    // By slots of blocks of another length, and by slots that are the places of no positions.
    let why = refused(|h, _| {
        let source = made(h);
        let view = entry_at(2, (TO, SLOTS), (WIDTH as i64, Bf16), (0, WIDTH as i64));
        h.contract.outputs[0] = OutputWire { source, ..view };
        let view = h.contract.outputs[0].view.clone();
        h.event().writes[0] = view;
        ask(h, SLOTS, 2 * EACH as i64);
    });
    assert!(why.contains("rows that do not end its block"), "{why}");
    for one in 0..2 {
        let why = refused(|h, by| {
            let fact = &slot_is_place(by, 3, (SLOTS, ENTRY_TABLE))[one];
            h.event().int_pre.retain(|f| f != fact);
        });
        assert!(why.contains("the place of its position"), "{one}: {why}");
    }
    // Rows of another window than the entry's blocks.
    let why = refused(|h, _| h.ops[0].attributes[0] = 2);
    assert!(why.contains("other rows than its block's"), "{why}");
}

/// What is made for the rows that end a block is told to the check: the entry by the rows that it
/// is read from, and what is made of it by the same table. The check takes what is made of it, and
/// of the entry all that the program says; it stops at what this small contract leaves out of its
/// tables ([`super::raw_entry`] has a contract that says it all). Where the walk says that the
/// value is one of every row, the check refuses the node for that.
#[test]
fn what_is_made_for_the_rows_that_end_a_block_is_told() {
    for (block, before, cut) in [(3, 1, false), (4, 0, false), (3, 1, true)] {
        // The check is of an entry whose rows go on with those of its own step, and whose values
        // and gates are whole runs of a line, as in each of V4's: a run begins at a multiple of its
        // length.
        let of = Entry {
            block,
            before,
            own: true,
            added: false,
            at: 2 * WIDTH,
            seed: 0,
        };
        // Its table of pages has a line for each request that is served and no other.
        let (mut h, by) = of.unit();
        h.arrays.arrays[by.table.0 as usize].array.shape[0] = LISTED.len() as u64;
        if cut {
            // A slice stands between the entry and its store.
            let last = h.contract.outputs.last().expect("the entries' store");
            let entry = last.source.clone();
            let words = [1, WIDTH as u64, 0, WIDTH as u64];
            let made = h.node("coral/slice", &words, &[entry], WIDTH as i64);
            h.contract.outputs.last_mut().expect("the same").source = made;
        }
        let why = |said: &[Unchecked], b: usize| {
            let of_node = |x: &Unchecked| match x {
                Unchecked::Node(n, why) if *n == b => Some(*why),
                _ => None,
            };
            said.iter().find_map(of_node)
        };
        let left_out = "a contract that does not say";
        let mut told = vec![];
        let said = h.checked_as_told(&h, 1, |who| {
            let some = |b: &usize| matches!(who.nodes[*b].at.of, SeenAs::ForSome(_));
            told = (0..who.nodes.len()).filter(some).collect();
        });
        let (entry, made) = told.split_first().expect("an entry that is told");
        assert_eq!(made.len(), usize::from(cut), "{told:?}");
        let whole = |x: &Unchecked| matches!(x, Unchecked::Unit(_));
        assert!(!said.iter().any(whole), "{said:?}");
        let of_entry = why(&said, *entry);
        assert!(of_entry.is_none_or(|w| w.contains(left_out)), "{said:?}");
        for b in made {
            assert_eq!(why(&said, *b), None, "node {b} of {told:?}: {said:?}");
        }
        let untold = h.checked_as_told(&h, 1, |who| {
            for b in &told {
                who.nodes[*b].at.of = SeenAs::Itself;
            }
        });
        for b in &told {
            let w = why(&untold, *b).unwrap_or_else(|| panic!("node {b}: {untold:?}"));
            assert!(!w.contains(left_out), "node {b}: {w}");
        }
    }
}

/// The parts that the chips make for the rows that end a block are joined for these rows, in the
/// chips' order, and every chip stores the whole entry in its place. No two chips have the same
/// numbers, and no two closing rows.
#[test]
fn the_chips_parts_of_an_entry_are_joined() {
    for (chips, behind) in [(2, false), (2, true), (8, true)] {
        for (block, before) in [(3, 1), (4, 0)] {
            let of = Entry {
                block,
                before,
                own: true,
                added: false,
                at: AT,
                seed: 0,
            };
            let (h, _) = of.in_parts(chips, behind);
            let name = format!("unit-entry-joined-{chips}-{block}-{behind}");
            let module = h.on(chips as u64);
            let module = module.unwrap_or_else(|why| panic!("{name}: {why:?}"));
            let [given, left] = of.numbers_in_parts(chips);
            case_left(&name, &module, &given, &left, 0.0);
        }
    }
}

/// The check is told of the join, and takes it with what each chip makes of it.
#[test]
fn a_join_of_the_chips_parts_is_told_and_taken() {
    let of = Entry {
        block: 3,
        before: 1,
        own: true,
        added: false,
        at: 2 * WIDTH,
        seed: 0,
    };
    let (mut h, join) = of.in_parts(2, true);
    h.arrays.arrays[0].array.shape[0] = LISTED.len() as u64;
    let mut told = vec![];
    let said = h.checked_as_told(&h, 2, |who| {
        let some = |b: &usize| matches!(who.nodes[*b].at.of, SeenAs::ForSome(_));
        told = (0..who.nodes.len()).filter(some).collect();
    });
    assert!(told.ends_with(&[join, join + 1, join + 2]), "{told:?}");
    let of_join = |x: &Unchecked| match x {
        Unchecked::Unit(_) => true,
        Unchecked::Node(b, _) => *b >= join,
        _ => false,
    };
    assert!(!said.iter().any(of_join), "{said:?}");
}
