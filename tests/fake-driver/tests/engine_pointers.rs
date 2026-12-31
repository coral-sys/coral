//! **Moved pointers, on host memory**: two launches with every kind of pointer. No GPU and no
//! kernel is here.
#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::unwrap_used,
    reason = "a test: it fails loudly"
)]

#[path = "graph_order/engine/memory.rs"]
#[allow(
    dead_code,
    reason = "its other questions are tested in engine_memory.rs"
)]
mod memory;
#[path = "graph_order/engine/elsewhere.rs"]
mod elsewhere;
#[path = "graph_order/engine/pointers.rs"]
mod pointers;
#[path = "graph_order/engine/own.rs"]
#[allow(
    dead_code,
    reason = "how a graph is sent is tested in qualify_graph.rs"
)]
mod own;
#[path = "graph_order/engine/ranges.rs"]
#[allow(
    dead_code,
    reason = "the sorting of a unit's bytes is tested in engine_ranges.rs"
)]
mod ranges;

use elsewhere::{elsewhere, places, Elsewhere, There};
use memory::{ask, asked, Edit, Held, Unit, R};
use pointers::{moved, reader, unnamed, Does, Not, On, Pointers, Said, Slot, Why, STEP};
use own::Ran;
use ranges::Span;

/// Numbers in each buffer that the launches use.
const N: u64 = 4;
/// Where things lie. The storage is one piece; the weights are another, with memory before and
/// after them that the server does not hold.
const X: u64 = 0x10000;
const SCRATCH: u64 = 0x10200;
const Y: u64 = 0x10400;
const TABLE: u64 = 0x10600;
const WORK: u64 = 0x10800;
/// A schedule that no view reads as index words, and an error word.
const PLAN: u64 = 0x10a00;
const ERROR: u64 = 0x10c00;
const STORAGE_END: u64 = 0x10e00;
const POOL: u64 = 0x14000;
const POOL_END: u64 = 0x14800;
/// The unit's own page in the pool.
const PAGE: u64 = 0x14200;
const WEIGHT: u64 = 0x18000;
const WEIGHT_END: u64 = 0x18400;
const SMALL: u64 = 0x1c000;
const SMALL_END: u64 = 0x1c100;

/// `scratch[i] = x[i] * w[i] + s[i]` with a weight `w` and a small one `s`, then
/// `y[i] = scratch[table[i]]` and `page[i] = y[i]`. The second launch gets scratch twice and reads
/// the first of them, and a workspace that it leaves alone.
struct Host {
    bytes: Vec<u8>,
    /// The first launch takes its weight from the place that the plan says, whatever its argument
    /// is.
    deaf: bool,
    /// No launch does anything.
    idle: bool,
    /// The output is the page in the pool.
    page: bool,
    /// The ranges of the storage whose buffers lie elsewhere, each with its distance, and where the
    /// storage ends.
    to: Vec<(Span, i64)>,
    end: u64,
    /// Memory beside it that the server holds and the unit does not touch.
    spare: Option<(u64, u64)>,
    /// The first launch goes by the address of its input rounded down to 512 bytes.
    rounds: bool,
    /// The second one writes at the place that the plan says, too.
    planned: bool,
    /// The run on moved buffers ends with an error after its launches.
    breaks: bool,
    /// The buffers lie in two ranges, the second a small one at the far end.
    apart: bool,
    /// The second launch goes by what the first left as by index words: a fact says that each is a
    /// number from 0 up to this one.
    fact: Option<f32>,
    /// The first launch is a library's product: it is refused with an operand that does not lie
    /// whole in one allocation.
    product: bool,
    /// The weight's allocation ends here, inside the next [`STEP`] bytes after its buffer, and
    /// another one begins.
    border: Option<u64>,
    /// Lists of places at these addresses, which the second launch follows.
    lists: Vec<u64>,
}

fn span(at: u64, bytes: u64) -> Span {
    Span { gpu: 0, at, bytes }
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

fn index(at: u64) -> usize {
    to_usize(at - X)
}

impl Host {
    fn new(deaf: bool) -> Host {
        let mut h = Host {
            bytes: vec![0; index(SMALL_END)],
            deaf,
            idle: false,
            page: false,
            to: vec![],
            end: STORAGE_END,
            spare: None,
            rounds: false,
            planned: false,
            breaks: false,
            apart: false,
            fact: None,
            product: false,
            border: None,
            lists: vec![],
        };
        for i in 0..N {
            h.set(X + 4 * i, 1.0 + i as f32);
            h.set(SMALL + 4 * i, 0.25);
            h.bytes[index(TABLE + 4 * i)] = u8::try_from(N - 1 - i).unwrap_or(u8::MAX);
        }
        for (i, at) in (WEIGHT..WEIGHT_END).step_by(4).enumerate() {
            h.set(at, 2.0 + i as f32);
        }
        for (i, at) in (POOL..POOL_END).step_by(4).enumerate() {
            h.set(at, -1.0 - i as f32);
        }
        h
    }

    fn get(&self, at: u64) -> f32 {
        f32::from_le_bytes(self.bytes[index(at)..][..4].try_into().unwrap())
    }

    fn set(&mut self, at: u64, x: f32) {
        self.bytes[index(at)..][..4].copy_from_slice(&x.to_le_bytes());
    }
}

/// The pointers of the first launch and of the second: the address, the buffer's bytes.
const FIRST: [(u64, u64); 4] = [
    (X, 0x200),
    (WEIGHT, 0x100),
    (SMALL, 0x100),
    (SCRATCH, 0x200),
];
const SECOND: [(u64, u64); 8] = [
    (SCRATCH, 0x200),
    (SCRATCH, 0x200),
    (TABLE, 0x200),
    (Y, 0x200),
    (PAGE, 0x100),
    (WORK, 0x200),
    (PLAN, 0x200),
    (ERROR, 0x200),
];

impl Unit for Host {
    fn name(&self) -> String {
        "host".into()
    }

    fn claims_each_byte(&self) -> bool {
        true
    }

    fn launches(&self) -> usize {
        2
    }

    fn held(&self) -> Vec<(Held, String, Span)> {
        let one = |kind, name: &str, at, to| (kind, name.to_string(), span(at, to - at));
        let mut all = vec![
            one(Held::Storage, "storage", X, self.end),
            one(Held::Pool, "pages", POOL, POOL_END),
            one(
                Held::Still,
                "weight",
                WEIGHT,
                self.border.unwrap_or(WEIGHT_END),
            ),
            one(Held::Still, "small", SMALL, SMALL_END),
        ];
        all.extend(
            self.border
                .map(|at| one(Held::Still, "the next weight", at, WEIGHT_END)),
        );
        all
    }

    fn inputs(&self) -> Vec<Span> {
        [X, WEIGHT, SMALL, TABLE].map(|at| span(at, 4 * N)).to_vec()
    }

    fn outputs(&self) -> Vec<Span> {
        vec![span(if self.page { PAGE } else { Y }, 4 * N)]
    }

    fn may_write(&self) -> Vec<Span> {
        [SCRATCH, Y, PAGE].map(|at| span(at, 4 * N)).to_vec()
    }

    fn unnamed(&self) -> Vec<Span> {
        vec![]
    }

    fn own_pages(&self) -> R<Vec<Span>> {
        Ok(vec![])
    }
    fn uploaded(&self) -> Vec<Span> {
        vec![]
    }
    fn get_each(&mut self, x: &[Span], f: &mut dyn FnMut(Span, &[u8]) -> R<()>) -> R<()> {
        x.iter()
            .try_for_each(|s| f(*s, &self.bytes[index(s.at)..][..to_usize(s.bytes)]))
    }

    fn put(&mut self, _: usize, at: u64, bytes: &[u8]) -> R<()> {
        self.bytes[index(at)..][..bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        x.iter()
            .for_each(|s| self.bytes[index(s.at)..][..to_usize(s.bytes)].fill(byte));
        Ok(())
    }

    fn fill_local(&mut self, _: u8) -> R<bool> {
        Ok(false)
    }

    fn run(&mut self, edit: Option<Edit>) -> R<Ran> {
        if self.idle {
            return Ok(Ran::Whole);
        }
        if let Some(Edit::Pointer {
            launch: 0,
            slot,
            by,
        }) = edit.filter(|_| self.product)
        {
            let (at, bytes) = FIRST[slot];
            let there = span(at.checked_add_signed(by).unwrap(), bytes);
            if !self
                .held()
                .iter()
                .any(|h| h.2.at <= there.at && there.end() <= h.2.end())
            {
                return Err(
                    "the binding refuses an operand over the border of two allocations".into(),
                );
            }
        }
        let to_go = self.to.clone();
        let moved = |to: u64| {
            to_go
                .iter()
                .find(|(x, _)| x.at <= to && to < x.end())
                .map_or(0, |x| x.1)
        };
        let at = |k: usize, i: usize, to: u64| match edit {
            Some(Edit::Pointer { launch, slot, by }) if (launch, slot) == (k, i) => {
                to.checked_add_signed(by).unwrap()
            }
            _ if to < STORAGE_END => to.checked_add_signed(moved(to)).unwrap(),
            _ => to,
        };
        let [x, w, s, scratch] = [0, 1, 2, 3].map(|i| at(0, i, FIRST[i].0));
        let w = if self.deaf { WEIGHT } else { w };
        let x = if self.rounds { x / 512 * 512 } else { x };
        for i in 0..N {
            self.set(
                scratch + 4 * i,
                self.get(x + 4 * i) * self.get(w + 4 * i) + self.get(s + 4 * i),
            );
        }
        let words = SCRATCH.checked_add_signed(moved(SCRATCH)).unwrap();
        if self
            .fact
            .is_some_and(|most| (0..N).any(|i| !(0.0..=most).contains(&self.get(words + 4 * i))))
        {
            return Ok(Ran::Stopped("a word is out of its range".into()));
        }
        let [scratch, _, table, y, page] = [0, 1, 2, 3, 4].map(|i| at(1, i, SECOND[i].0));
        for i in 0..N {
            let row = u64::from(self.bytes[index(table + 4 * i)]);
            let z = self.get(scratch + 4 * row);
            self.set(y + 4 * i, z);
            self.set(page + 4 * i, z);
            if self.planned {
                self.set(Y + 4 * i, z);
            }
        }
        Ok(Ran::Whole)
    }
}

impl Pointers for Host {
    fn pointers(&self) -> R<Vec<Slot>> {
        let of = |launch: usize, all: &[(u64, u64)]| -> Vec<Slot> {
            let slot = |(slot, (to, bytes)): (usize, &(u64, u64))| Slot {
                launch,
                slot,
                on: vec![On {
                    to: *to,
                    number: 0,
                    buffer: span(*to, *bytes),
                    writes: self
                        .may_write()
                        .into_iter()
                        .filter(|w| w.at == *to)
                        .collect(),
                }],
                movable: true,
                whole_numbers: [TABLE, PLAN, ERROR].contains(to),
                table: *to == TABLE,
                named: ![WORK, ERROR].contains(to),
                product: launch == 0 && self.product,
            };
            all.iter().enumerate().map(slot).collect()
        };
        let lists = self
            .lists
            .iter()
            .zip(SECOND.len()..)
            .map(|(at, slot)| Slot {
                launch: 1,
                slot,
                on: vec![On {
                    to: *at,
                    number: 0,
                    buffer: span(*at, 4 * N),
                    writes: vec![],
                }],
                movable: true,
                whole_numbers: true,
                table: false,
                named: true,
                product: false,
            });
        Ok([of(0, &FIRST), of(1, &SECOND), lists.collect()].concat())
    }
}

/// Each kind of pointer gets its answer, and the memory is as it was: also the page beside the
/// unit's own, which a moved write goes into.
#[test]
fn each_pointer_is_seen_or_has_its_reason() {
    let mut u = Host::new(false);
    assert!(ask(&mut u).unwrap().is_clean());
    let before = u.bytes.clone();
    let m = moved(&mut u).unwrap();
    let said: Vec<Said> = m.0.iter().map(|(_, said)| *said).collect();
    assert_eq!(
        said,
        [
            Said::Seen(STEP),
            Said::Seen(STEP),
            Said::NotMoved(Not::Edge),
            Said::Seen(STEP),
            Said::Seen(STEP),
            Said::Blind(Some(Why::SameAddress { slot: 0 })),
            Said::NotMoved(Not::Words),
            Said::Seen(STEP),
            Said::Seen(STEP),
            Said::Blind(Some(Why::Unnamed)),
            // A schedule is told as not asked; the error word has its reason, and neither is moved.
            Said::NotMoved(Not::WholeNumbers),
            Said::Blind(Some(Why::Unnamed)),
        ]
    );
    assert!(m.blind().is_empty());
    assert!(u.bytes == before);
}

/// A pointer moved onto more of the same weight gives the same wrong result in each of the check's
/// runs, which therefore agree. Only the right outputs tell it.
#[test]
fn a_move_onto_another_input_is_seen_by_the_right_outputs_alone() {
    let mut u = Host::new(false);
    let edit = Edit::Pointer {
        launch: 0,
        slot: 1,
        by: STEP,
    };
    assert!(asked(&mut u, Some(edit)).unwrap().is_clean());
    assert_eq!(moved(&mut u).unwrap().0[1].1, Said::Seen(STEP));
}

/// **A product's operand is not moved over the border of two allocations that touch**, since its
/// binding refuses that: the pointer is told as at an edge, and the unit's others are asked as
/// before. A kernel is moved there, and a product whose buffer has room in its own allocation too.
#[test]
fn a_product_is_not_moved_into_the_next_allocation() {
    let of = |product: bool, border: Option<u64>| {
        let mut u = Host::new(false);
        (u.product, u.border) = (product, border);
        moved(&mut u).map(|m| m.0.into_iter().map(|x| x.1).collect::<Vec<Said>>())
    };
    let (kernel, touch) = (of(false, None).expect("a right run"), Some(WEIGHT + 0x180));
    assert_eq!(kernel[1], Said::Seen(STEP));
    assert_eq!(of(false, touch), Ok(kernel.clone()), "a kernel");
    assert_eq!(of(true, None), Ok(kernel.clone()), "a product with room");
    let mut at_the_edge = kernel;
    at_the_edge[1] = Said::NotMoved(Not::Edge);
    assert_eq!(of(true, touch), Ok(at_the_edge), "a product at the border");
}

/// **What is written through a moved pointer never lands on a list of places**: a kernel follows
/// what it finds there. DeepSeek's list of ones, moved by 256 bytes, lay over such a list; the
/// driver ended the program, and on 29 December 2026 a run stood there. It goes to the other side,
/// and stays where both sides have one. The pointers beside it are asked as without the lists.
#[test]
fn no_moved_write_lands_on_a_list_of_places() {
    let of = |lists: Vec<u64>| {
        let mut u = Host {
            lists,
            ..Host::new(false)
        };
        let before = u.bytes.clone();
        let said: Vec<Said> = moved(&mut u).unwrap().0.into_iter().map(|x| x.1).collect();
        assert!(u.bytes == before);
        said
    };
    let (after, before) = (SCRATCH + STEP.unsigned_abs(), SCRATCH - STEP.unsigned_abs());
    let none = of(vec![]);
    assert_eq!(none[3], Said::Seen(STEP));
    assert_eq!(of(vec![after])[3], Said::Seen(-STEP));
    let both = of(vec![after, before]);
    assert_eq!(both[3], Said::NotMoved(Not::OverNumbers));
    assert_eq!(both[..3], none[..3]);
    // A list whose last place is the first byte that a moved write would take, and one that ends
    // before it.
    assert_eq!(
        of(vec![after - 4 * N + 1, before])[3],
        Said::NotMoved(Not::OverNumbers)
    );
    assert_eq!(of(vec![after - 4 * N, before])[3], Said::Seen(STEP));
}

/// Planted: a launch that does not listen to its argument. Its slot is blind, and no reason of the
/// contract excuses it.
#[test]
fn a_launch_that_ignores_its_pointer_is_told() {
    assert_eq!(moved(&mut Host::new(true)).unwrap().blind(), [(0, 1)]);
}

/// **A weight that is one number everywhere shows no move, whatever a launch reads**: so other
/// numbers stand there for the question, and go back. A launch that does not listen to its argument
/// is told over them all the same.
#[test]
fn a_weight_that_repeats_is_asked_over_other_numbers() {
    for deaf in [false, true] {
        let mut u = Host::new(deaf);
        for at in (WEIGHT..WEIGHT_END).step_by(4) {
            u.set(at, 1.0);
        }
        let before = u.bytes.clone();
        let m = moved(&mut u).unwrap();
        let said = if deaf {
            Said::Blind(None)
        } else {
            Said::SeenOverOthers(STEP)
        };
        assert_eq!((m.0[1].1, m.0[0].1), (said, Said::Seen(STEP)));
        assert_eq!(m.blind().is_empty(), !deaf);
        assert!(u.bytes == before);
    }
}

/// Planted: launches that do nothing. Their outputs are the fill, another one in each run, and that
/// must not count as pointers that were seen.
#[test]
fn a_unit_that_does_nothing_shows_no_pointer() {
    for page in [false, true] {
        let mut u = Host {
            idle: true,
            page,
            ..Host::new(false)
        };
        let before = u.bytes.clone();
        let why = moved(&mut u).unwrap_err();
        assert!(why.contains("follow the fill"), "{why}");
        assert!(u.bytes == before);
        assert_eq!(
            moved(&mut Host {
                page,
                ..Host::new(false)
            })
            .unwrap()
            .blind(),
            []
        );
    }
}

impl Elsewhere for Host {
    fn buffers(&self) -> R<Vec<Span>> {
        let all = self
            .pointers()?
            .into_iter()
            .flat_map(|s| s.on)
            .map(|on| on.buffer);
        let all = all.filter(|b| b.at < STORAGE_END);
        let small = |b: Span| if b.at == ERROR { span(ERROR, 4 * N) } else { b };
        Ok(if self.apart {
            all.filter(|b| b.at != PLAN).map(small).collect()
        } else {
            all.collect()
        })
    }

    fn index(&self) -> Vec<Span> {
        vec![span(TABLE, 4 * N)]
    }

    fn spare(&self) -> R<Vec<Span>> {
        Ok(self
            .spare
            .map(|(at, end)| span(at, end - at))
            .into_iter()
            .collect())
    }

    fn run_moved(&mut self, to: &[(Span, i64)]) -> R<()> {
        self.to = to.to_vec();
        // Of these buffers none may lie over the storage's end.
        let over = to.iter().any(|(x, by)| {
            x.at < self.end && x.end().checked_add_signed(*by).unwrap() > self.end && *by < 0x1000
        });
        let ran = self.run(None).and_then(Ran::whole);
        self.to = vec![];
        if self.breaks || over {
            Err("a launch that was refused".to_string())
        } else {
            ran
        }
    }
}

/// On moved buffers a right unit gives the same bits, and so does a page in the pool, which stays.
/// One that rounds its address down, and one that writes at the place that it had, are told; and
/// that there is no room is told too. The memory is as it was.
#[test]
fn a_result_that_hangs_on_an_address_is_told() {
    let end = STORAGE_END + STEP.unsigned_abs();
    let there = |x: Span| (Y..Y + 4 * N).contains(&x.at);
    for page in [false, true] {
        assert_eq!(
            elsewhere(&mut Host {
                page,
                end,
                ..Host::new(false)
            }),
            Ok(There::Same {
                bytes: 4 * N,
                by: vec![STEP]
            })
        );
    }
    for (rounds, planned) in [(true, false), (false, true)] {
        let mut u = Host {
            rounds,
            planned,
            end,
            ..Host::new(false)
        };
        let before = u.bytes.clone();
        assert!(
            ask(&mut u).unwrap().is_clean(),
            "where it lies nothing shows it"
        );
        let told = elsewhere(&mut u).unwrap();
        assert!(
            matches!(told, There::Other(x) if rounds && there(x))
                || matches!(told, There::Wrote(x) if planned && there(x))
        );
        assert!(u.bytes == before);
    }
    assert_eq!(elsewhere(&mut Host::new(false)), Ok(There::NoRoom));
    // The storage is full, and the unit goes into what is spare, where it is asked the same. It
    // does not begin at the same place in a page there.
    let spare = Some((0x11000, 0x13000));
    let mut right = Host {
        spare,
        ..Host::new(false)
    };
    let before = right.bytes.clone();
    assert_eq!(
        elsewhere(&mut right),
        Ok(There::Same {
            bytes: 4 * N,
            by: vec![0x1100]
        })
    );
    assert!(right.bytes == before);
    let told = elsewhere(&mut Host {
        spare,
        rounds: true,
        ..Host::new(false)
    });
    assert!(matches!(told, Ok(There::Other(x)) if there(x)), "{told:?}");
    let told = elsewhere(&mut Host {
        spare,
        planned: true,
        ..Host::new(false)
    });
    assert!(matches!(told, Ok(There::Wrote(x)) if there(x)), "{told:?}");
    // What is spare begins where the storage ends: a buffer does not go over the border, and lies
    // whole after it.
    let beside = Some((STORAGE_END, 0x13000));
    let told = elsewhere(&mut Host {
        spare: beside,
        ..Host::new(false)
    });
    assert_eq!(
        told,
        Ok(There::Same {
            bytes: 4 * N,
            by: vec![0x1100]
        })
    );
    // A run that breaks off there is told as that, and the memory is put back all the same.
    let mut broken = Host {
        spare,
        breaks: true,
        ..Host::new(false)
    };
    assert_eq!(
        elsewhere(&mut broken),
        Err("a launch that was refused".to_string())
    );
    assert!(broken.bytes == before);
    // The first buffer begins the storage and the last one ends it: no distance is good for both,
    // and each goes its own way. The same faults are seen there: a launch that reads its input
    // where the plan says, for its address rounded down is that one, and one that writes there.
    let end = ERROR + 4 * N;
    let apart = || Host {
        apart: true,
        end,
        ..Host::new(false)
    };
    let mut right = apart();
    assert_eq!(
        elsewhere(&mut right),
        Ok(There::Same {
            bytes: 4 * N,
            by: vec![-STEP, STEP]
        })
    );
    assert!(right.bytes == before);
    let told = elsewhere(&mut Host {
        rounds: true,
        ..apart()
    });
    assert!(matches!(told, Ok(There::Other(x)) if there(x)), "{told:?}");
    let told = elsewhere(&mut Host {
        planned: true,
        ..apart()
    });
    assert!(
        matches!(told, Ok(There::Wrote(_) | There::Other(_))),
        "{told:?}"
    );
    // The small one has no other place: that is told, and not asked.
    let (first, last) = (span(X, 0x200), span(X + 0x200, 0x10));
    let room = [span(X, 0x300)];
    assert_eq!(places(&[first], &room, &[]), Some(vec![(first, STEP)]));
    assert_eq!(places(&[first, last], &room, &[]), None);
    // Too small by some bytes.
    assert_eq!(
        elsewhere(&mut Host {
            spare: Some((0x11000, 0x11e00)),
            ..Host::new(false)
        }),
        Ok(There::NoRoom)
    );
}

/// A buffer that no port names may stay unseen as an error word or a work buffer, and only where no
/// unit of the plan reads what was left there.
#[test]
fn what_a_later_unit_reads_is_no_error_word_and_no_work_buffer() {
    let word = "an error word that nothing in the plan reads but to write it again";
    let work = "a work buffer, whose old bytes were tried two ways";
    let none = "a buffer that nobody else has";
    for (stored, kept, only_read, want) in [
        (true, true, false, word),
        (true, false, false, work),
        (true, false, true, none),
        (false, true, false, none),
        (false, false, false, none),
    ] {
        assert_eq!(
            unnamed(stored, kept, only_read, None),
            want,
            "{stored} {kept} {only_read}"
        );
        let read = unnamed(stored, kept, only_read, Some(327));
        assert_eq!(read, "a buffer that no port names, and unit 327 reads it");
    }
}

/// **Whoever reads a buffer of the plan has its number, or that of another buffer over the same
/// place which nobody has written since.** The storage's next owner writes its own first, so what
/// it or the host reads of rows that no request has is no read of what lay there before.
#[test]
fn a_place_with_two_numbers_is_read_under_both() {
    let does = |reads: &[u64], writes: &[u64]| {
        Some(Does {
            events: vec![(reads.to_vec(), writes.to_vec())],
            ..Does::default()
        })
    };
    let host = |reads: &[u64]| {
        Some(Does {
            events: vec![(reads.to_vec(), vec![])],
            by_the_host: true,
            ..Does::default()
        })
    };
    // Buffer 1 is the unit's own error word or work buffer; 2 lies over the same place, 3 does not.
    let of = |before: Option<Does>, after: Vec<Option<Does>>| {
        let units = [vec![before, does(&[1], &[1])], after].concat();
        reader(&units, 1, 1, &std::collections::BTreeSet::from([2]))
    };
    let nothing = || does(&[], &[]);
    // Under its own number: to write it again is no read, a read alone is one, wherever it stands.
    assert_eq!(
        of(nothing(), vec![does(&[1], &[1]), does(&[3], &[3])]),
        None
    );
    assert_eq!(
        of(nothing(), vec![does(&[1], &[1]), does(&[1], &[3])]),
        Some(3)
    );
    assert_eq!(of(host(&[1]), vec![]), Some(0));
    assert_eq!(
        of(
            nothing(),
            vec![Some(Does {
                named: vec![1],
                ..Does::default()
            })]
        ),
        Some(2),
        "an input or an index word"
    );
    // A part of a larger buffer, which nobody writes in between.
    assert_eq!(of(nothing(), vec![does(&[2], &[3])]), Some(2));
    assert_eq!(of(nothing(), vec![does(&[3], &[3]), host(&[2])]), Some(3));
    // As the list of all draft tokens, of which each pass of the drafter writes a part under a
    // number of its own: the read of the whole finds the part.
    let input = |b| {
        Some(Does {
            named: vec![b],
            events: vec![(vec![b], vec![b])],
            ..Does::default()
        })
    };
    assert_eq!(
        of(nothing(), vec![input(2)]),
        Some(2),
        "an input that is written over in place is read first"
    );
    // To add to what stands there is no read, and no new writing either: a read after it finds
    // both.
    assert_eq!(of(nothing(), vec![does(&[2], &[2])]), None);
    assert_eq!(of(nothing(), vec![does(&[2], &[2]), host(&[2])]), Some(3));
    // The next owner of the place writes it first: whoever reads it then, the host too, reads what
    // that one left.
    assert_eq!(
        of(
            nothing(),
            vec![does(&[3], &[2]), does(&[2], &[3]), host(&[2])]
        ),
        None
    );
    // The owner writes it and reads it in one unit, in this order alone.
    let two = |a: (Vec<u64>, Vec<u64>), b| {
        Some(Does {
            events: vec![a, b],
            ..Does::default()
        })
    };
    assert_eq!(
        of(nothing(), vec![two((vec![], vec![2]), (vec![2], vec![3]))]),
        None
    );
    assert_eq!(
        of(nothing(), vec![two((vec![2], vec![3]), (vec![], vec![2]))]),
        Some(2)
    );
    // Before the unit a GPU has read already, the host perhaps not yet.
    assert_eq!(of(does(&[2], &[3]), vec![]), None);
    assert_eq!(of(host(&[2]), vec![]), Some(0));
    // A unit that nobody knows could read anything.
    assert_eq!(of(nothing(), vec![None]), Some(2));
}

/// **Gemma's two attentions of 32 requests find room**, by the places that its plan gives their
/// buffers. The large ones lie at the beginning of the step's storage or a little after; the small
/// one is the whole of an allocation of its own, the step's upload block. On a fake GPU that one
/// lies after the storage, 242 MB on, and a long free piece of the pool takes all by one distance.
/// On a card it lies anywhere, and no distance is good for all: each by itself needs no more than
/// one free page.
#[test]
fn the_buffers_of_two_allocations_go_each_to_its_own_place() {
    let first = 0x7e93_56f7_e200;
    let storage = span(first, 0x280_2800);
    // A pool of 7,840 pages of 64 KiB: 374 are held and the others lie in one piece, or no two that
    // lie side by side are free.
    let pool = first - 7840 * 0x1_0000;
    let page = |n: u64| span(pool + n * 0x1_0000, 0x1_0000);
    let one_piece = vec![span(page(374).at, 7466 * 0x1_0000)];
    let single: Vec<Span> = (0..7840).step_by(2).map(page).collect();
    let (after, far) = (
        span(first + 0xe70_0100, 0x900),
        span(first + 0x2_0000_0100, 0x900),
    );
    let moved = |x: &Span, by: i64| span(x.at.checked_add_signed(by).unwrap(), x.bytes);
    for (block, free, one_distance) in [
        (after, &one_piece, true),
        (after, &single, false),
        (far, &one_piece, false),
        (far, &single, false),
    ] {
        let rooms = [vec![storage, block], free.clone()].concat();
        let inside = |x: &Span| rooms.iter().any(|r| r.at <= x.at && x.end() <= r.end());
        for buffers in [
            vec![span(first, 0x100_1000), block],
            vec![
                span(first + 0x2_0000, 0x2_0000),
                span(first + 0x5_4000, 0x5_4000),
                block,
            ],
        ] {
            let to = places(&buffers, &rooms, free).expect("room for each");
            assert_eq!(
                to.iter().map(|x| x.0).collect::<Vec<_>>(),
                buffers,
                "each buffer once, in order"
            );
            assert_eq!(to.iter().all(|x| x.1 == to[0].1), one_distance, "{to:x?}");
            let there: Vec<Span> = to.iter().map(|(x, by)| moved(x, *by)).collect();
            assert!(
                there.iter().all(inside) && to.iter().all(|x| x.1 % 4096 != 0),
                "{to:x?}"
            );
            let over = |a: &Span, b: &Span| a.at < b.end() && b.at < a.end();
            assert!(
                (0..there.len()).all(|i| (0..i).all(|j| !over(&there[i], &there[j]))),
                "{there:x?}"
            );
        }
    }
    // With no free page the small one stays where it is: that is told, and nothing is called asked.
    assert_eq!(
        places(&[span(first, 0x100_1000), far], &[storage, far], &[]),
        None
    );
}

/// **A moved pointer after which a launch was not made is told by the fact that broke**, and no
/// output is taken for it: the input's rows moved onto the fill leave words that are no numbers.
/// The others are seen as without the fact, a launch that writes elsewhere by the place that it
/// wrote.
#[test]
fn a_pointer_that_breaks_the_units_own_words_is_told_by_the_fact() {
    let said = |fact| {
        let mut u = Host {
            fact,
            ..Host::new(false)
        };
        let before = u.bytes.clone();
        let said: Vec<Said> = moved(&mut u)
            .unwrap()
            .0
            .iter()
            .map(|(_, said)| *said)
            .collect();
        assert!(u.bytes == before);
        said
    };
    let (with, without) = (said(Some(1000.0)), said(None));
    assert_eq!(
        (with[0], without[0]),
        (Said::ByFact(STEP), Said::Seen(STEP))
    );
    assert_eq!((with[3], &with[1..]), (Said::Seen(STEP), &without[1..]));
}
