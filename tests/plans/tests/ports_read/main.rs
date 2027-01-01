//! **Each cell that a port of a declared kernel shows lies in a read that its contract states**,
//! over every kernel that a card of this repository declares, at many sizes: the search of
//! `coral-ports-read` (which an outside library's author runs on theirs), asked of the H100's
//! and the MI210's tables, and of the contracts that the CPU's test kernels make of the cards'
//! parts. A kernel with a cell in no stated read is refused by its name, buffer,
//! port and cell, and a row that had no answer by its number: each row that the pinned list of
//! contracts counts is inside, refused, barred or unknown, and the last is a fault.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_kernel_h100::declared as h100;
use coral_kernel_mi210::declared as mi210;
use coral_plan_ir::data::{AffineData, LinearData, VarData, ViewData};
use coral_plan_ir::plugin::kernels::DeclaredKernel;
use coral_plan_kernel_declarations::kernel_of;
use coral_plan_schema::declared::{CardKernel, DeclaredWire, ONCE};
use coral_ports_read::each_point::{bytes, first_outside};
use coral_ports_read::reckon::{self, Fact};
use coral_ports_read::{
    cells, facts_of, form, kind_by_facts, kind_of, lists, ports_read, reads_of, PortsAsk, CellKind,
    KernelAnswer, KernelAsks, NoKernel, Report,
};
use coral_test_contract_answers::{contracts, each, sizes_of, ContractText};
use std::collections::{BTreeMap, BTreeSet};

type CardAsk = fn(&str, u64, &[i64]) -> Option<DeclaredWire>;

/// Whose contracts are searched: the name in the pinned list of contracts, its table of the kernels
/// that a plan may run, and how it declares one.
struct Searched {
    name: &'static str,
    table: &'static [CardKernel],
    ask: CardAsk,
}

const H100: Searched = Searched {
    name: "H100",
    table: h100::KERNELS,
    ask: h100::declared,
};
const MI210: Searched = Searched {
    name: "MI210",
    table: mi210::KERNELS,
    ask: mi210::declared,
};
/// The CPU's test kernels for a text with pictures. No table bars one.
const CPU: Searched = Searched {
    name: "CPU",
    table: &[],
    ask: |name, row, size| {
        // None has a name of its own for launches that run once a step.
        let own = contracts::ALL
            .iter()
            .find(|t| t.0 == "CPU" && t.1 == name)?;
        (own.2)(row, size)
    },
};
const ALL: [Searched; 3] = [H100, MI210, CPU];

/// The pinned contract `name` of `card`.
fn text_of(card: &str, name: &str) -> &'static ContractText {
    let own = contracts::ALL.iter().find(|t| t.0 == card && t.1 == name);
    own.unwrap_or_else(|| panic!("no pinned contract {card}/{name}"))
}

/// The sizes at which a kernel is asked whose most are `most`: a step's rows, in front of the
/// requests or behind them, and the pages that some program is made for, the most among them. The
/// last size of some kernels is how many blocks a launch has, behind the pages: one for each row or
/// request and one for each full block of rows.
fn sizes(most: &[i64]) -> BTreeSet<Vec<i64>> {
    const POOL: i64 = 16_384;
    let v4 = i64::try_from(coral_kernel_h100::pools::V4_INDEX_PAGES).expect("a number of pages");
    let blocks =
        matches!(most, [.., pages, last] if *pages > POOL && *last > POOL && pages != last);
    let mut all = BTreeSet::from([most.to_vec()]);
    for rows in [1, 32, 1_024] {
        for q in [1, 64, i64::MAX] {
            for pages in [64, v4, i64::MAX] {
                for of in [[rows, q], [q, rows]] {
                    let size = |(i, m): (usize, &i64)| match i {
                        0 | 1 => of[i].min(*m),
                        _ => pages.min(*m),
                    };
                    let mut one: Vec<i64> = most.iter().enumerate().map(size).collect();
                    all.insert(one.clone());
                    if blocks {
                        for (base, a_block) in [(rows, 128), (q, 128), (rows, 16), (q, 16)] {
                            *one.last_mut().expect("the blocks") = base.min(POOL) + rows / a_block;
                            all.insert(one.clone());
                        }
                    }
                }
            }
        }
    }
    all
}

/// A card's answer as the search takes it: the kernel and the names of its buffers, or why the
/// plan's own reader makes no kernel of what was declared. That a parameter has no range is the
/// reason only where it is the one: with ranges in their places there is a kernel.
fn declared_by(
    ask: CardAsk,
) -> impl Fn(&str, u64, &[i64]) -> Option<Result<KernelAnswer, NoKernel>> + Sync {
    move |name, row, size| read_as_a_kernel(ask(name, row, size)?)
}

fn read_as_a_kernel(d: DeclaredWire) -> Option<Result<KernelAnswer, NoKernel>> {
    let buffers = d.buffers.iter().map(|b| b.name.to_string()).collect();
    let open: Vec<usize> = (0..d.params.len())
        .filter(|p| d.params[*p].range.is_none())
        .collect();
    let mut closed = d.clone();
    if let Some(kernel) = kernel_of(d) {
        return Some(Ok(KernelAnswer { kernel, buffers }));
    }
    let names: Vec<&str> = open.iter().map(|p| closed.params[*p].name).collect();
    let names = names.join(", ");
    open.iter()
        .for_each(|p| closed.params[*p].range = Some((1, 1)));
    Some(Err(match kernel_of(closed) {
        Some(_) => NoKernel::NoRange(names),
        None => NoKernel::Other("`kernel_of` gives none with every range in its place".into()),
    }))
}

/// The kernel that a card declares there.
fn kernel_at(ask: CardAsk, name: &str, row: u64, size: &[i64]) -> Option<KernelAnswer> {
    declared_by(ask)(name, row, size)?.ok()
}

impl Searched {
    /// The questions of the contract `text`: each row that the pinned list counts at each of
    /// [`sizes`], and at the smallest and the largest of those that the list's own search finds for
    /// that row; under the contract's own name, and the one of its launches that run once a step.
    fn questions(&self, text: &ContractText) -> KernelAsks {
        let (name, rows) = (text.1, text.3);
        let listed = self.table.iter().find(|k| k.text.name == name);
        let mut at: BTreeSet<(u64, Vec<i64>)> = BTreeSet::new();
        for size in listed.map(|k| sizes(k.most)).unwrap_or_default() {
            at.extend((0..rows).map(|row| (row, size.clone())));
        }
        let (found, _) = sizes_of(text);
        for row in 0..rows {
            let own = found.iter().filter(|(r, _)| *r == row);
            let taken: Vec<_> = own
                .filter(|(_, s)| (self.ask)(name, row, s).is_some())
                .collect();
            at.extend(taken.first().map(|s| (*s).clone()));
            at.extend(taken.last().map(|s| (*s).clone()));
        }
        let names = [name.to_string(), format!("{name}{ONCE}")];
        let barred = listed.map_or(&[][..], |k| k.without).iter();
        let why = format!(
            "the table of the {} says that no plan may run it",
            self.name
        );
        KernelAsks {
            name: name.to_string(),
            rows,
            barred: barred.map(|row| (*row, why.clone())).collect(),
            asks: (names.iter())
                .flat_map(|name| {
                    at.iter().map(|(row, sizes)| PortsAsk {
                        name: name.clone(),
                        row: *row,
                        sizes: sizes.clone(),
                    })
                })
                .collect(),
        }
    }

    /// The questions of every contract of the pinned list.
    fn all_questions(&self) -> Vec<KernelAsks> {
        let own = contracts::ALL.iter().filter(|t| t.0 == self.name);
        let own: Vec<&ContractText> = own.collect();
        each(&own, |text| self.questions(text))
    }

    /// Asks the search of every row that the pinned list counts, prints what is said of each, and
    /// refuses a row that is not inside and that nothing bars. Gives how many are inside, and how
    /// many there are.
    fn every_row(&self) -> (usize, usize) {
        let listed = contracts::ALL.iter().filter(|t| t.0 == self.name);
        let pinned: u64 = listed.map(|t| t.3).sum();
        let found: Report = ports_read(&self.all_questions(), &declared_by(self.ask));
        found.print(self.name);
        let refused = found.refused();
        assert!(
            refused.is_empty(),
            "{}: {} faults:\n  {}",
            self.name,
            refused.len(),
            refused.join("\n  ")
        );
        let [inside, _, barred, _] = found.counts();
        assert_eq!(
            (inside + barred) as u64,
            pinned,
            "{}: the rows do not add up",
            self.name
        );
        (inside, inside + barred)
    }

    /// The same, and that the trusted page says these two numbers.
    fn every_row_as_the_page_says(&self) {
        let (inside, all) = self.every_row();
        let said = format!("{inside} of {all} rows for the {}", self.name);
        let page = page();
        assert!(
            page.contains(&said),
            "the page kernel-contracts does not say: {said}"
        );
    }
}

/// The trusted page of what a contract is taken to say.
fn page() -> String {
    let at = "../../trust/assumptions/kernel-contracts.md";
    let at = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(at);
    std::fs::read_to_string(at).expect("the trusted page")
}

/// Of the H100's kernels.
#[test]
fn each_cell_of_a_port_of_the_h100_lies_in_a_stated_read() {
    H100.every_row_as_the_page_says();
}

/// Of the MI210's kernels.
#[test]
fn each_cell_of_a_port_of_the_mi210_lies_in_a_stated_read() {
    MI210.every_row_as_the_page_says();
}

/// Of the CPU's test kernels, of which the page does not speak.
#[test]
fn each_cell_of_a_port_of_the_cpu_lies_in_a_stated_read() {
    CPU.every_row();
}

/// The most points of a view that are compared one by one, and the most sizes of a row at which a
/// cell is tried.
const POINTS: usize = 1_000_000;
const TRIED: usize = 8;

/// What the comparison with every point says of an input cell.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Compared {
    /// Each byte that it names is a byte of a stated read.
    Right,
    /// Not compared: it is inside by a fact of its contract, and a made-up memory keeps no facts.
    ByFact,
    /// Not compared: it named no byte in any of the made-up memories.
    Empty,
    /// Not compared: it or a read has too many points at each size tried.
    Large,
}

/// Input cell `at` of `x` against every point, at the least and the most of each parameter and in
/// two made-up memories, more where it named no byte in these.
fn compared(x: &mut DeclaredKernel, at: usize, which: &str) -> Compared {
    let v = x.contract.inputs.iter().flat_map(cells).nth(at);
    let v = v.expect("the same cells at each size");
    if !matches!(
        kind_of(x, v.clone()),
        CellKind::AsMasked | CellKind::Reckoned
    ) {
        return Compared::ByFact;
    }
    let reads = reads_of(x, &v);
    let ends: [Vec<i64>; 2] = [
        x.params.iter().map(|p| p.0).collect(),
        x.params.iter().map(|p| p.1).collect(),
    ];
    let mut some = false;
    for salt in 0..8_u64 {
        if salt > 1 && some {
            break;
        }
        // Small numbers, so that conditions hold here and fail there.
        let memory = |b: u64, kind: u8, index: i64| {
            let x = index as u64 ^ b << 40 ^ u64::from(kind) << 50 ^ salt << 57;
            (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 33) as i64 % 5 - 1
        };
        for p in &ends {
            let of = |v: &ViewData| bytes(v, p, &memory, POINTS);
            let read: Option<Vec<_>> = reads.iter().map(of).collect();
            let (Some(shown), Some(read)) = (of(&v), read) else {
                return Compared::Large;
            };
            some |= !shown.is_empty();
            let left = first_outside(&shown, &read.concat());
            assert_eq!(left, None, "{which}: {}", form(x, &v));
        }
    }
    [Compared::Empty, Compared::Right][usize::from(some)]
}

/// **Each yes that needs no fact, held against every point, on the real rows**: of each row at the
/// smallest of the sizes that the list's search finds for it, and a cell that is too large there at
/// the next ones. The bytes are those of `each_point`, which shares no code with the arithmetic.
/// What is not compared is counted by its reason, and the trusted page says how many are.
#[test]
fn each_yes_without_a_fact_is_right_at_every_point() {
    let mut on_cards = BTreeMap::new();
    for card in &ALL {
        let own = contracts::ALL.iter().filter(|t| t.0 == card.name);
        let rows = own.flat_map(|t| (0..t.3).map(move |row| (t, row)));
        let rows: Vec<(&ContractText, u64)> = rows.collect();
        let said = each(&rows, |(t, row)| {
            let (found, _) = sizes_of(t);
            let own = found.into_iter().filter(|(r, _)| r == row).map(|(_, s)| s);
            let mut own: Vec<Vec<i64>> = own.collect();
            own.sort_by_key(|s| s.iter().map(|n| i128::from(*n)).product::<i128>());
            let at = |s: Vec<i64>| Some((kernel_at(card.ask, t.1, *row, &s)?.kernel, s));
            let taken = own.into_iter().filter_map(at).take(TRIED);
            let mut kernels: Vec<(DeclaredKernel, Vec<i64>)> = taken.collect();
            let many = |x: &DeclaredKernel| x.contract.inputs.iter().flat_map(cells).count();
            let all = kernels.first().map_or(0, |k| many(&k.0));
            kernels.retain(|k| many(&k.0) == all);
            let of = |cell| {
                let mut best = Compared::Large;
                for (x, size) in &mut kernels {
                    let which = format!("{} {} row {row}, near {size:?}", card.name, t.1);
                    best = best.min(compared(x, cell, &which));
                    if best < Compared::Empty {
                        break;
                    }
                }
                best
            };
            (0..all).map(of).collect::<Vec<Compared>>()
        });
        let mut by: BTreeMap<Compared, usize> = BTreeMap::new();
        for cell in said.into_iter().flatten() {
            *by.entry(cell).or_default() += 1;
            if card.name != CPU.name {
                *on_cards.entry(cell).or_insert(0) += 1;
            }
        }
        println!(
            "POINTS {}: of {} input cells {by:?}; all but the right ones are not compared",
            card.name,
            by.values().sum::<usize>()
        );
    }
    let of = |c: Compared| on_cards.get(&c).copied().unwrap_or(0);
    let all: usize = on_cards.values().sum();
    let (right, large, empty) = (
        of(Compared::Right),
        of(Compared::Large),
        of(Compared::Empty),
    );
    let said = format!("{right} of {all} input cells");
    let not = format!(
        "{large} have too many points, and {} rest on a fact",
        of(Compared::ByFact)
    );
    println!("POINTS of both cards: {said} compared; not compared: {not}, {empty} named no byte");
    let page = page();
    assert!(
        page.contains(&said) && page.contains(&not),
        "the page kernel-contracts does not say: {said}; {not}"
    );
}

/// A kernel of a target at a row and a size, and the first cell of a port on a buffer whose name
/// begins so.
fn cell_of(target: &str, name: &str, size: &[i64], buffer: &str) -> (DeclaredKernel, ViewData) {
    let card = ALL.iter().find(|c| c.name == target).expect("a card");
    let ask = card.ask;
    let d = (0..99).find_map(|row| ask(name, row, size));
    let d = d.unwrap_or_else(|| panic!("{target} {name} at {size:?}"));
    let names: Vec<&str> = d.buffers.iter().map(|b| b.name).collect();
    let x = kernel_of(d).expect("a kernel");
    let all: Vec<ViewData> = x.contract.inputs.iter().flat_map(cells).collect();
    let own = |v: &ViewData| names[v.cells[0].buffer.0 as usize].starts_with(buffer);
    let v = all.into_iter().find(own);
    (
        x,
        v.unwrap_or_else(|| panic!("{name} has no port on {buffer}")),
    )
}

/// Takes `less` from each bound `of` of the reads of the buffer of `v`.
fn shorten(x: &mut DeclaredKernel, v: &ViewData, of: i64, less: i64) -> usize {
    let mut cut = 0;
    for r in x.contract.events.iter_mut().flat_map(|e| &mut e.reads) {
        if r.cells.iter().any(|c| c.buffer.0 == v.cells[0].buffer.0) {
            for b in r
                .bounds
                .iter_mut()
                .filter(|b| b.terms.is_empty() && b.constant == of)
            {
                b.constant -= less;
                cut += 1;
            }
        }
    }
    cut
}

/// **What is planted is seen**: a read of one row too few, a read of a weight one column short, and
/// a port without the condition that keeps its row below the step's. Each is inside before.
#[test]
fn a_read_that_is_too_short_is_seen() {
    for (target, name, size, buffer, of, less) in [
        ("H100", "head_rows", &[32, 32][..], "x", 32, 1),
        ("H100", "fp8_matmul1", &[32], "w", 128, 1),
    ] {
        let (mut x, v) = cell_of(target, name, size, buffer);
        let clean = kind_of(&mut x, v.clone());
        assert!(
            clean <= CellKind::Reckoned,
            "{name}: {clean:?}, {}",
            form(&x, &v)
        );
        assert!(shorten(&mut x, &v, of, less) > 0, "{name}: no bound {of}");
        let planted = kind_of(&mut x, v);
        println!("PLANTED {target} {name}: {clean:?}, and {less} of {of} less: {planted:?}");
        assert_eq!(planted, CellKind::Open, "{name}");
    }
}

/// **A read that leaves out the first number of each row is no read of it**: a condition on the
/// number alone, from below. Each port is inside before.
#[test]
fn a_read_without_its_first_numbers_is_seen() {
    for (name, size, buffer) in [
        ("fp8_matmul1", &[32][..], "w"),
        ("head_rows", &[32, 32], "x"),
    ] {
        let (mut x, v) = cell_of("H100", name, size, buffer);
        let clean = kind_of(&mut x, v.clone());
        assert!(clean <= CellKind::Reckoned, "{name}: {clean:?}");
        let b = v.cells[0].buffer.0;
        let mut cut = 0;
        for r in x.contract.events.iter_mut().flat_map(|e| &mut e.reads) {
            let own = r.cells.iter().filter(|c| c.buffer.0 == b);
            let mut numbers = own.flat_map(|c| {
                let terms = c.offset.linear.terms.iter();
                terms.filter(|(n, v)| {
                    u64::try_from(*n) == Ok(c.width) && matches!(v, VarData::Dim(_))
                })
            });
            let Some((_, at)) = numbers.next().cloned() else {
                continue;
            };
            let linear = LinearData {
                constant: -1,
                terms: vec![(1, at)],
                stride_terms: vec![],
            };
            r.guards.push(AffineData {
                linear,
                words: vec![],
            });
            cut += 1;
        }
        assert!(cut > 0, "{name}: no number goes in steps of a cell");
        let planted = kind_of(&mut x, v);
        println!("PLANTED h100 {name}: {clean:?}, and without the first numbers: {planted:?}");
        assert_eq!(planted, CellKind::Open, "{name}");
    }
}

#[test]
fn a_port_without_its_condition_is_seen() {
    let (mut x, v) = cell_of("H100", "head_rows", &[32, 32], "x");
    assert!(kind_of(&mut x, v.clone()) <= CellKind::Reckoned);
    let seen = |g: &usize| {
        let mut v = v.clone();
        v.guards.remove(*g);
        kind_of(&mut cell_of("H100", "head_rows", &[32, 32], "x").0, v) == CellKind::Open
    };
    let needed = (0..v.guards.len()).filter(seen).count();
    println!(
        "PLANTED head_rows: {needed} of {} conditions are needed",
        v.guards.len()
    );
    // The row that a table picks is none below 0, and below the rows of the step.
    assert_eq!(needed, 2);
}

/// **A wrong proposal of the reckoner is refused**: each that is one off, for the forms that it
/// decides.
#[test]
fn the_reckoner_is_not_believed() {
    let (mut all, mut forms) = (0, 0);
    for (target, name, size, buffer) in [
        ("H100", "head_rows", &[32, 32][..], "x"),
        ("H100", "fp8_matmul1", &[32], "w"),
        ("H100", "latent_split", &[32, 32, 1_024], "pool"),
        ("MI210", "uattn_slid", &[32, 32, 1_024], "kv"),
    ] {
        let (x, v) = cell_of(target, name, size, buffer);
        for w in reads_of(&x, &v) {
            if reckon::lies_in(&x.params, &v, &w) {
                let (taken, of) = reckon::wrong_ones_taken(&x.params, &v, &w);
                assert_eq!(taken, 0, "{name}: of {of}");
                forms += 1;
                all += of;
            }
        }
    }
    println!("PLANTED {all} wrong proposals in {forms} forms, none taken");
    assert!(forms >= 4, "{forms}");
}

/// **Planted: the stated reads of one input taken out.** The search refuses the kernel by its name,
/// the buffer, the port and the first cell; as declared it passes. `embed_auxiliary` is given `at`
/// and not `word`, which a fact ties to it: a tie is no read, so `word` is refused all the same.
#[test]
fn an_input_taken_out_of_the_stated_reads_is_refused_by_name() {
    let asked = [
        (MI210, "head_rows", "x"),
        (MI210, "embed_auxiliary", "word"),
        (CPU, "embed_auxiliary", "word"),
    ];
    for (card, name, buffer) in asked {
        let k = [card.questions(text_of(card.name, name))];
        let (target, ask) = (card.name, card.ask);
        let whole = ports_read(&k, &declared_by(ask));
        assert!(whole.contracts > 0, "{target} {name} has no answer");
        assert_eq!(whole.refused(), Vec::<String>::new());
        let cut = |name: &str, row: u64, size: &[i64]| {
            let mut d = kernel_at(ask, name, row, size)?;
            let x = d.buffers.iter().position(|b| b == buffer)? as u64;
            for e in &mut d.kernel.contract.events {
                e.reads.retain(|r| r.cells.iter().all(|c| c.buffer.0 != x));
            }
            Some(Ok(d))
        };
        let planted = ports_read(&k, &cut).refused();
        println!("PLANTED {target} {name} without its reads of {buffer}: {planted:?}");
        let by_name = format!("{name} {buffer}: ");
        assert!(
            planted
                .iter()
                .any(|t| t.starts_with(&by_name) && t.contains(" port 0: PORT ")),
            "{planted:?}"
        );
    }
}

/// **A row that nobody asked is a fault, by its name, and so is one that no list counts**; one that
/// the card bars is counted as that.
#[test]
fn a_row_that_is_not_asked_is_refused_by_name() {
    let asked = |k: KernelAsks| ports_read(&[k], &declared_by(MI210.ask));
    let whole = || MI210.questions(text_of("MI210", "head_rows"));
    let rows = whole().rows as usize;
    assert!(rows > 1, "head_rows has one row");
    assert_eq!(asked(whole()).counts(), [rows, 0, 0, 0]);
    let without = || {
        let mut k = whole();
        k.asks.retain(|a| a.row != 1);
        k
    };
    let said = asked(without());
    println!(
        "PLANTED MI210 head_rows without a size for row 1: {:?}",
        said.refused()
    );
    assert_eq!(said.counts(), [rows - 1, 0, 0, 1]);
    assert_eq!(
        said.refused(),
        ["head_rows row 1: UNKNOWN, it had no answer at any size asked"]
    );
    let mut barred = without();
    barred.barred.push((1, "planted".into()));
    let said = asked(barred);
    assert_eq!(said.counts(), [rows - 1, 0, 1, 0]);
    assert_eq!(said.refused(), Vec::<String>::new());
    // An answer whose parameter has no range is counted, and is no answer. One that is no kernel
    // for another reason is a fault, though the row has others.
    let planted = |name: &str, row: u64, size: &[i64], open: bool| {
        let mut d = (MI210.ask)(name, row, size)?;
        if row == 1 && open {
            d.params.iter_mut().for_each(|p| p.range = None);
        } else if row == 1 && size[0] == 32 {
            d.codecs.iter_mut().for_each(|c| c.1 .1.push(None));
        }
        read_as_a_kernel(d)
    };
    let said = ports_read(&[whole()], &|n, r, s| planted(n, r, s, true));
    assert_eq!(said.counts(), [rows - 1, 0, 0, 1]);
    assert!(
        said.no_range.0 > 0 && said.broken.is_empty(),
        "{:?}",
        said.no_range
    );
    let said = ports_read(&[whole()], &|n, r, s| planted(n, r, s, false));
    println!(
        "PLANTED MI210 head_rows row 1 with an open format: {:?}",
        said.refused()
    );
    assert_eq!(said.counts(), [rows - 1, 1, 0, 0]);
    assert!(said
        .refused()
        .iter()
        .all(|t| t.starts_with("head_rows row 1 at [32, ") && t.contains("no kernel, ")));
    // The launches that run once a step do not answer for the others.
    let asks = || [H100.questions(text_of("H100", "chosen_attention"))];
    let whole_name = ports_read(&asks(), &declared_by(H100.ask)).counts();
    let once = |name: &str, row: u64, size: &[i64]| {
        let is_once = name.ends_with(ONCE);
        is_once.then(|| declared_by(H100.ask)(name, row, size))?
    };
    let said = ports_read(&asks(), &once);
    assert!(said.contracts > 0, "it has no launch that runs once a step");
    assert!(whole_name[0] > 0 && whole_name[1..] == [0, 0, 0]);
    assert_eq!(said.counts(), [0, 0, 0, whole_name[0]]);
    let mut short = whole();
    short.rows -= 1;
    let said = asked(short).refused();
    let last = rows - 1;
    assert_eq!(
        said,
        [format!(
            "head_rows row {last}: it answers, and no list counts it"
        )]
    );
}

/// The facts by which each row is in a block (`lists::ListBlocks::not_shown`), each needed. Of the
/// words of the blocks: the most of any, none of a whole `APART`, the most rows of a block, both
/// ends of the first one's, that a next one is there and where it begins, and where the last one
/// ends. Of the requests: a block ends with its own, the first begins at 0, and none before the one
/// in front.
const NEEDED_BY_BLOCKS: usize = 11;

/// **A fact of a list is needed, for every row, and so is a count that is large enough**: without
/// the fact, with the fact of all rows but the last, and with a count that may be one too small,
/// each kernel that reads by a list has the cell open.
#[test]
fn a_list_without_its_fact_is_seen() {
    let pages = [32, 32, 1_024];
    let both = [32, 32, 1_024, 1_024];
    let index = [32, 32, i64::MAX];
    let mut asked = 0;
    for (name, size, buffer) in [
        ("window_attention", &pages[..], "pool"),
        ("entries_attention", &both, "pool"),
        ("entries_attention", &both, "pool_2"),
        ("chosen_attention", &both, "pool"),
        ("chosen_attention", &both, "pool_2"),
        ("prompt_entries", &both, "pool"),
        ("prompt_entries", &both, "pool_2"),
        ("prompt_chosen", &both, "pool"),
        ("prompt_chosen_at_once", &both, "pool"),
        ("index_choice", &index, "pool"),
        ("index_choice_many", &index, "pool"),
    ] {
        let most = h100::KERNELS.iter().find(|k| k.text.name == name);
        let most = most.expect("a kernel").most;
        let size: Vec<i64> = size.iter().zip(most).map(|(n, m)| *n.min(m)).collect();
        // The size asked, or else the first of the test's own that the card declares.
        let mut tried = std::iter::once(size.clone()).chain(sizes(most));
        let d = tried.find_map(|s| (0..99).find_map(|row| h100::declared(name, row, &s)));
        let d = d.unwrap_or_else(|| panic!("{name} at {size:?} or any size of the test"));
        let names: Vec<&str> = d.buffers.iter().map(|b| b.name).collect();
        let mut x = kernel_of(d).expect("a kernel");
        let own = |v: &ViewData| names[v.cells[0].buffer.0 as usize] == buffer;
        let v = x.contract.inputs.iter().flat_map(cells).find(own);
        let v = v.unwrap_or_else(|| panic!("{name} has no port on {buffer}"));
        let listed = lists::way(name, buffer, &names, &x, &v, &facts_of(&x)).expect("a way");
        let number = |b: &str| names.iter().position(|n| *n == b).expect("a buffer") as u64;
        let on = number(listed.stands_on);
        let items = match v.bounds[0].terms[..] {
            [(1, VarData::Param(p))] => p.0,
            _ => panic!("{name}: the rows of a step are no parameter"),
        };
        let all = facts_of(&x);
        let mut ask = |facts: &[Fact]| kind_by_facts(&mut x, v.clone(), (name, &names), facts);
        let clean = ask(&all);
        let right = [CellKind::ByFacts, CellKind::NotAllCount][usize::from(listed.not_all_count)];
        let without: Vec<Fact> = all
            .iter()
            .filter(|f| f.about(on).is_none())
            .cloned()
            .collect();
        let mut some = all.clone();
        some.iter_mut()
            .filter(|f| f.about(on).is_some())
            .for_each(|f| {
                let row = listed.row.min(f.bounds.len().saturating_sub(1) as u64);
                f.but_for_the_last(items, row);
            });
        let mut said = vec![ask(&without), ask(&some)];
        if let Some(count) = listed.count {
            let mut less = all.clone();
            less.iter_mut().for_each(|f| f.one_less(number(count)));
            said.push(ask(&less));
        }
        println!("PLANTED {name} {buffer}: {clean:?}, and without {}, for some rows, a count less: {said:?}", listed.stands_on);
        let why: Vec<_> = (reads_of(&x, &v).iter())
            .map(|r| reckon::not_shown_by(&x.params, &v, r, &all, &listed.way))
            .collect();
        assert_eq!(clean, right, "{name} {buffer}: {why:#?}");
        if let Some(b) = &listed.blocks {
            let not = |facts: &[Fact]| b.not_shown(&x.params, facts);
            let mut each: Vec<&Fact> = vec![];
            for f in &all {
                if !each.contains(&f) {
                    each.push(f);
                }
            }
            let without =
                |f: &Fact| -> Vec<Fact> { all.iter().filter(|g| *g != f).cloned().collect() };
            let needed = each.iter().filter(|f| not(&without(f)).is_some()).count();
            println!("PLANTED {name} {buffer}, each row in a block: of {} facts, each left out alone, {needed} are missed", each.len());
            assert_eq!(not(&all), None, "{name} {buffer}");
            assert_eq!(needed, NEEDED_BY_BLOCKS, "{name} {buffer}");
        }
        assert!(
            said.iter().all(|k| *k == CellKind::Open),
            "{name} {buffer}: {said:?}"
        );
        asked += said.len();
    }
    assert_eq!(asked, 25);
}
