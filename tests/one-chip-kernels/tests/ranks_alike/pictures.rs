//! **The contracts of a step with pictures, asked twice.** Each rank's is the second text's
//! ([`super::pictures_share_texts`]); and the attention by groups is computed at whole steps, row
//! by row: its facts hold of the tables that the engine lays, and the keys and values that a row is
//! given are those that the authors' mask lets it see, each in the byte where the store has it. The
//! second question does not go by a text: a mistake that both texts have is seen by it.
use super::pictures_share_texts as one;
use super::{differs, gemma_share_texts, made, one_term_changed, within, PAGE};
use coral_kernel_tpu::binaries::ranks::pictures_5376::BUILT_FOR_PICTURES as BUILT_FOR;
use coral_kernel_tpu::contracts::ranks::all_keep;
use coral_kernel_tpu::contracts::ranks::windowed::{all_attend_scaled, all_attend_slid, all_keep_slid};
use coral_kernel_tpu::contracts::ranks::pictures::{
    all_attend_group, all_attend_group_slid, all_embeds_auxiliary, all_embeds_none_auxiliary,
    all_picture_projections_kept,
};
use coral_kernel_tpu::pools::{WHOLE_TABLE_ROW, WINDOW_TABLE_ROW};
use coral_plan_schema::data::*;
use coral_plan_schema::declared::DeclaredWire;
use coral_plan_schema::ids::BufferIxWire;
use std::collections::BTreeSet;

type Pair = (&'static str, DeclaredWire, DeclaredWire);

/// The rows of the steps that hold a picture, each of 64 requests at the most.
const STEPS: [i64; 2] = [512, 1024];
const REQUESTS: usize = 64;

/// The attention by groups in both stores at a step of `rows` rows.
fn groups(rows: i64) -> [Pair; 2] {
    let [whole, window] = BUILT_FOR.map(|pages| [rows, REQUESTS as i64, pages as i64]);
    [
        (
            "attention by groups",
            made(all_attend_group::said(0, &whole)),
            made(one::attend_group::said(0, &whole)),
        ),
        (
            "attention by groups with a window",
            made(all_attend_group_slid::said(0, &window)),
            made(one::attend_group_slid::said(0, &window)),
        ),
    ]
}

/// How many [`pairs`] gives.
pub const PAIRS: usize = 6 * 4 + 2 * 4 + 1;

/// Every contract of a step of the graph with pictures that the text's graph has not.
pub fn pairs() -> Vec<Pair> {
    let mut all = vec![];
    for (rows, requests) in super::GEMMA_STEPS {
        let window = [rows, requests, BUILT_FOR[1] as i64];
        all.push((
            "first operator without a picture",
            made(all_embeds_none_auxiliary::said(0, &[rows])),
            made(one::embed_words::said(0, &[rows])),
        ));
        let whole = [rows, requests, BUILT_FOR[0] as i64];
        all.push((
            "store of the smaller whole text",
            made(all_keep::said(3, &whole)),
            made(gemma_share_texts::keep::said(1, &whole)),
        ));
        all.push((
            "attention over the smaller whole text",
            made(all_attend_scaled::said(1, &whole)),
            made(gemma_share_texts::attend_scaled::said(1, &whole)),
        ));
        all.push((
            "attention with a window that names none",
            made(all_attend_slid::said(1, &window)),
            made(gemma_share_texts::attend_slid::said(1, &window)),
        ));
    }
    for rows in STEPS {
        let whole = [rows, REQUESTS as i64, BUILT_FOR[0] as i64];
        all.push((
            "first operator with a picture",
            made(all_embeds_auxiliary::said(0, &[rows])),
            made(one::embed_places::said(0, &[rows])),
        ));
        all.push((
            "store of the whole text by its first listed page",
            made(all_keep_slid::said(1, &whole)),
            made(gemma_share_texts::keep_slid::said(1, &whole)),
        ));
        all.extend(groups(rows));
    }
    all.push((
        "rows of a picture into their store",
        made(all_picture_projections_kept::said(0, &[1])),
        made(one::projection_kept::said(0, &[1])),
    ));
    all
}

/// Every place that one of them names lies in its buffer, by its own bounds.
#[test]
fn every_place_of_a_step_with_pictures_lies_in_its_buffer() {
    let mut asked = 0;
    for (name, all, own) in &pairs() {
        for of in [all, own] {
            let said = within::places(of, PAGE);
            assert_eq!(said.past, Vec::<String>::new(), "{name}");
            assert!(said.asked > 0, "{name}: nothing was asked");
            asked += said.asked;
        }
    }
    println!("{asked} places asked, each in its buffer");
}

/// Planted in each contract that reads a table's fact: every word of `named` left out, at one term
/// after the other.
#[test]
fn a_word_left_out_is_seen() {
    for (name, all, own) in &pairs() {
        for word in ["first", "low", "high", "unit", "has"] {
            let Some(at) = all.buffers.iter().position(|b| b.name == word) else {
                continue;
            };
            let at = BufferIxWire(at as u64);
            let bad = one_term_changed(
                all,
                |a| a.words.iter().any(|(_, w)| w.buffer == at),
                |a| a.words.retain(|(_, w)| w.buffer != at),
            );
            assert!(!bad.is_empty(), "{name}: {word} is nowhere");
            super::all_seen(&format!("{name}, no {word}"), bad, own);
        }
    }
}

/// A piece of what a request brings to a step.
#[derive(Clone, Copy)]
enum Piece {
    /// So many rows of words.
    Words(i64),
    /// The 256 rows of a picture.
    Picture,
}
use Piece::{Picture, Words};

/// A row of a step: its request, its position there, and where its picture ends if it is one's row.
#[derive(Clone, Copy)]
struct Row {
    of: usize,
    at: i64,
    end: Option<i64>,
}

/// The positions that a row sees in a layer with a window of `window` positions, as the authors'
/// code has it: a word those before it and itself, a picture's row those and its whole picture, and
/// of the past only what is less than `window` back from the row itself.
fn seen(row: Row, window: i64) -> std::ops::Range<i64> {
    let from = (row.at - (window - 1)).max(0);
    from..row.end.unwrap_or(row.at + 1)
}

/// One step in one store: its rows, the numbers of its parameters, and the tables by their names.
struct Step {
    rows: Vec<Row>,
    window: i64,
    /// The pages of each request that are still listed, and the first of them.
    pages: Vec<(i64, Vec<i64>)>,
    tables: Vec<(&'static str, Vec<i64>)>,
    params: [(&'static str, i64); 4],
}

impl Step {
    /// The step of `size` rows in which each request, with so many positions before it, brings its
    /// pieces. The tables are laid as the engine lays them (design of the trial: the engine's
    /// tables of a step with a picture). In the store of a window every page is gone that can be.
    fn of(size: usize, window: Option<i64>, brings: &[(i64, &[Piece])]) -> Step {
        let entries = window.map_or(WHOLE_TABLE_ROW, |_| WINDOW_TABLE_ROW);
        let all_pages = BUILT_FOR[usize::from(window.is_some())] as i64;
        let longest = 128 * WHOLE_TABLE_ROW as i64;
        let (mut rows, mut starts) = (vec![], vec![0]);
        let (mut lens, mut first, mut listed) = (vec![], vec![], vec![]);
        let (mut table, mut pages, mut given) = (vec![], vec![], 0);
        for (of, (before, pieces)) in brings.iter().enumerate() {
            let mut at = *before;
            for piece in *pieces {
                let (many, end) = match piece {
                    Words(n) => (*n, None),
                    Picture => (256, Some(at + 256)),
                };
                rows.extend((at..at + many).map(|at| Row { of, at, end }));
                at += many;
            }
            starts.push(rows.len() as i64);
            lens.push(at);
            let gone = window.map_or(0, |w| (before + 1 - w).max(0) / 128);
            first.push(gone);
            listed.push(at - 128 * gone);
            // No two requests have a page in common, and no page lies where its number says.
            let own: Vec<i64> = (gone..(at + 127) / 128)
                .map(|_| {
                    given += 1;
                    (given * 37 + 11) % all_pages
                })
                .collect();
            assert!(own.len() <= entries && at <= longest);
            table.extend(
                own.iter()
                    .copied()
                    .chain(std::iter::repeat(0))
                    .take(entries),
            );
            pages.push((gone, own));
        }
        assert!(rows.len() <= size && brings.len() <= REQUESTS);
        let live = rows.len() as i64;
        let to = |mut of: Vec<i64>, many: usize, with: i64| {
            of.resize(many, with);
            of
        };
        let reach = window.unwrap_or(longest);
        let by_row = |f: &dyn Fn(&Row) -> i64| to(rows.iter().map(f).collect(), size, 0);
        let tables = vec![
            ("high", by_row(&|r| r.end.unwrap_or(r.at + 1))),
            ("low", by_row(&|r| (r.at + 1 - reach).max(0))),
            ("req", by_row(&|r| r.of as i64)),
            ("pos", by_row(&|r| r.at)),
            ("starts", to(starts, REQUESTS + 1, live)),
            ("lens", to(lens, REQUESTS, 0)),
            ("first", to(first, REQUESTS, 0)),
            ("listed", to(listed, REQUESTS, 0)),
            ("table", to(table, REQUESTS * entries, 0)),
        ];
        let params = [
            ("tokens", live),
            ("requests", brings.len() as i64),
            ("pages", all_pages),
            ("slots", REQUESTS as i64),
        ];
        Step {
            rows,
            window: reach,
            pages,
            tables,
            params,
        }
    }

    /// The rows that are asked: the first and the last of each piece, and one of 29 between them.
    fn asked(&self) -> Vec<usize> {
        let kind = |t: usize| self.rows.get(t).map(|r| (r.of, r.end));
        let ends = |t: usize| (t == 0 || kind(t - 1) != kind(t)) || kind(t + 1) != kind(t);
        let all = 0..self.rows.len();
        all.filter(|t| ends(*t) || t % 29 == 0).collect()
    }

    /// The first byte of the keys, or with `value` 1 of the values, of position `at` of request
    /// `of`.
    fn byte(&self, of: usize, at: i64, value: i64) -> i64 {
        let (gone, pages) = &self.pages[of];
        let page = pages[(at / 128 - gone) as usize];
        131_072 * page + 1024 * (at % 128) + 512 * value
    }
}

/// A contract at one step.
struct At<'a> {
    of: &'a DeclaredWire,
    params: Vec<i64>,
    /// The words of each buffer that a table of the step is.
    words: Vec<Option<&'a [i64]>>,
}

impl<'a> At<'a> {
    fn new(of: &'a DeclaredWire, step: &'a Step) -> Self {
        let param = |name: &str| {
            let found = step.params.iter().find(|p| p.0 == name);
            found.unwrap_or_else(|| panic!("no number for {name}")).1
        };
        let table = |name: &str| {
            let found = step.tables.iter().find(|t| t.0 == name);
            found.map(|t| &t.1[..])
        };
        At {
            of,
            params: of.params.iter().map(|p| param(p.name)).collect(),
            words: of.buffers.iter().map(|b| table(b.name)).collect(),
        }
    }

    fn linear(&self, l: &LinearWire, at: &[i64]) -> i64 {
        let term = |(k, v): &(i64, VarWire)| match v {
            VarWire::Dim(d) => k * at[*d as usize],
            VarWire::Param(p) => k * self.params[p.0 as usize],
            VarWire::ItemDiv(_) | VarWire::ItemMod(_) => panic!("a part of an item"),
        };
        let stride = |(d, p): &(u64, u64)| at[*d as usize] * self.params[*p as usize];
        l.constant
            + l.terms.iter().map(term).sum::<i64>()
            + l.stride_terms.iter().map(stride).sum::<i64>()
    }

    fn value(&self, a: &AffineWire, at: &[i64]) -> i64 {
        let word = |(k, w): &(i64, WordWire)| {
            let index = self.linear(&w.index, at);
            let b = w.buffer.0 as usize;
            let name = self.of.buffers[b].name;
            let all = self.words[b].unwrap_or_else(|| panic!("{name} is no table"));
            let word = usize::try_from(index).ok().and_then(|i| all.get(i));
            k * word.unwrap_or_else(|| panic!("word {index} of {name}"))
        };
        self.linear(&a.linear, at) + a.words.iter().map(word).sum::<i64>()
    }

    /// Whether every one of `guards` says yes at `at`.
    fn all(&self, guards: &[AffineWire], at: &[i64]) -> bool {
        guards.iter().all(|g| self.value(g, at) >= 0)
    }

    /// The facts that the launch asks for and the step does not have, and how many it asks for.
    fn broken(&self) -> (Vec<usize>, usize) {
        let facts = &self.of.contract.events[0].int_pre;
        let holds = |f: &AssertWire| {
            let AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } = f
            else {
                panic!("a fact of another kind")
            };
            let ask = |at: &[i64]| !self.all(guards, at) || self.value(conclusion, at) >= 0;
            match &bounds[..] {
                [] => ask(&[]),
                [n] => (0..self.linear(n, &[])).all(|x| ask(&[x])),
                [n, m] => (0..self.linear(n, &[]))
                    .all(|x| (0..self.linear(m, &[x])).all(|y| ask(&[x, y]))),
                _ => panic!("a fact of three numbers"),
            }
        };
        let broken = facts.iter().enumerate().filter(|(_, f)| !holds(f));
        (broken.map(|(i, _)| i).collect(), facts.len())
    }

    /// The first byte of each member of `port` for row `t`, in their order. An error: the port has
    /// no pinned request or two, a member that lies nowhere or twice, or one past its count.
    ///
    /// The coordinates are the row, the member, the number, the request, the entry of its table and
    /// the position on the page.
    fn members(&self, port: &PortWire, t: usize) -> Result<Vec<i64>, String> {
        let v = &port.view;
        assert_eq!((v.bounds.len(), v.cells.len()), (6, 1));
        let start = [t as i64, 0, 0, 0, 0, 0];
        let bound = |d: usize| self.linear(&v.bounds[d], &start);
        assert!((t as i64) < bound(0), "row {t}");
        let pin = port.pin.as_ref().expect("a request");
        let pinned = (0..bound(3)).filter(|r| self.all(&pin.guards, &[t as i64, 0, 0, *r, 0, 0]));
        let [r] = pinned.collect::<Vec<_>>()[..] else {
            return Err(format!("row {t} has not one request"));
        };
        let many = self.value(&port.members, &start);
        let mut out = vec![];
        for j in 0..bound(1) {
            let at = |p: i64, i: i64| [t as i64, j, 0, r, p, i];
            // Each guard is a number and so much more for each entry and each place.
            let guards: Vec<[i64; 3]> = (v.guards.iter())
                .map(|g| {
                    let [a, p, i] = [at(0, 0), at(1, 0), at(0, 1)].map(|at| self.value(g, &at));
                    [a, p - a, i - a]
                })
                .collect();
            let yes = |p: i64, i: i64| guards.iter().all(|[a, x, y]| a + x * p + y * i >= 0);
            // The entries at which each guard says yes for some place of a page, all of them.
            let (mut from, mut to) = (0, bound(4));
            for [a, x, y] in &guards {
                let most = a + (y * (bound(5) - 1)).max(0);
                match x {
                    0 if most < 0 => to = 0,
                    0 => {}
                    1.. => from = from.max(-most.div_euclid(*x)),
                    _ => to = to.min(most.div_euclid(-x) + 1),
                }
            }
            let entries = from..to;
            let places = entries.flat_map(|p| (0..bound(5)).map(move |i| (p, i)));
            let there: Vec<_> = places.filter(|(p, i)| yes(*p, *i)).collect();
            match there[..] {
                [(p, i)] if j < many => out.push(self.value(&v.cells[0].offset, &at(p, i))),
                // A guard stops the members in their order, so a few behind the last are asked.
                [] if j >= many + 2 => break,
                [] if j >= many => {}
                _ => return Err(format!("row {t}: member {j} of {many} in {}", there.len())),
            }
        }
        Ok(out)
    }

    /// Why the operands of rank `rank` are not those that each asked row of `step` is to have.
    fn wrong(&self, step: &Step, rank: u64) -> Option<String> {
        let name = |p: &PortWire| self.of.buffers[p.view.cells[0].buffer.0 as usize].name;
        let of = |what: &str| -> Vec<&PortWire> {
            let own = format!("{what}{rank}");
            let all = self.of.contract.inputs.iter();
            all.filter(|p| name(p) == own).collect()
        };
        let ([query], [keys, values]) = (&of("q")[..], &of("kv")[..]) else {
            return Some("not a query, its keys and its values".into());
        };
        for t in step.asked() {
            let row = step.rows[t];
            let own = self.value(&query.view.cells[0].offset, &[t as i64, 0, 0]);
            if own != 1024 * t as i64 {
                return Some(format!("row {t}: another row's query"));
            }
            for (value, port) in [(0, keys), (1, values)] {
                let right: Vec<i64> = seen(row, step.window)
                    .map(|at| step.byte(row.of, at, value))
                    .collect();
                match self.members(port, t) {
                    Ok(has) if has == right => {}
                    Ok(has) => {
                        return Some(format!(
                            "row {t}: {} members, and {} are right",
                            has.len(),
                            right.len()
                        ))
                    }
                    Err(why) => return Some(why),
                }
            }
        }
        None
    }
}

/// A step: what it holds, its rows, and what each request brings.
type Case = (&'static str, usize, &'static [(i64, &'static [Piece])]);

/// The steps that are asked.
const CASES: [Case; 6] = [
    (
        "a picture between words, beside an answer and a new request",
        512,
        &[
            (700, &[Words(1)]),
            (1300, &[Words(10), Picture, Words(14)]),
            (0, &[Words(40)]),
        ],
    ),
    (
        "a picture that begins its request's rows, once at the start of the text",
        1024,
        &[
            (0, &[Picture, Words(20)]),
            (90, &[Words(1)]),
            (1500, &[Picture, Words(3)]),
        ],
    ),
    (
        "a picture that ends its request and the whole step",
        512,
        &[(5, &[Words(1)]), (200, &[Words(255), Picture])],
    ),
    (
        "a picture at whose rows the window begins to leave the text's first positions",
        512,
        &[(1000, &[Picture, Words(2)])],
    ),
    (
        "a picture behind a window whose first page is just gone",
        512,
        &[(1151, &[Picture]), (1150, &[Words(1)])],
    ),
    (
        "two pictures side by side, and one alone",
        1024,
        &[
            (3, &[Words(3), Picture, Picture, Words(2)]),
            (2000, &[Picture]),
        ],
    ),
];

/// Both contracts, each with its window.
fn both(size: usize) -> [(&'static str, Option<i64>, DeclaredWire); 2] {
    let [whole, window] = groups(size as i64);
    [(whole.0, None, whole.1), (window.0, Some(1024), window.1)]
}

/// **A row of a step with a picture is given what the authors' mask lets it see.**
#[test]
fn each_row_sees_what_the_model_says() {
    let mut rows = 0;
    for (case, size, brings) in CASES {
        for (name, window, of) in &both(size) {
            let step = Step::of(size, *window, brings);
            let at = At::new(of, &step);
            let (broken, asked) = at.broken();
            assert_eq!(broken, Vec::<usize>::new(), "{name}, {case}: facts");
            assert!(asked > 10, "{name}: {asked} facts");
            for rank in [0, 7] {
                assert_eq!(at.wrong(&step, rank), None, "{name}, {case}, rank {rank}");
            }
            rows += step.asked().len();
        }
    }
    println!(
        "{} steps in both stores, {rows} rows asked on each of two chips",
        CASES.len()
    );
    assert!(rows > 200);
}

/// Planted in the tables: what no engine lays is refused by a fact, or gives a row other keys than
/// the model says.
#[test]
fn wrong_tables_are_seen() {
    let (_, size, brings) = CASES[0];
    // Rows 11 to 266 are the picture's: positions 1310 to 1565 of a text of 1580.
    type Planted = (
        &'static str,
        &'static str,
        std::ops::Range<usize>,
        fn(i64, i64) -> i64,
    );
    let planted: [Planted; 7] = [
        ("each row up to itself alone", "high", 11..267, |t, _| {
            1300 + t
        }),
        (
            "a picture that ends one row early",
            "high",
            11..267,
            |_, h| h - 1,
        ),
        (
            "a picture that ends one row late",
            "high",
            11..267,
            |_, h| h + 1,
        ),
        ("a word that sees the next one", "high", 10..11, |_, h| {
            h + 1
        }),
        ("a group behind the text's end", "high", 281..320, |_, _| {
            2000
        }),
        (
            "a window from the picture's end back",
            "low",
            11..267,
            |_, _| 542,
        ),
        ("a row that begins one later", "low", 100..101, |_, l| l + 1),
    ];
    let mut said = vec![];
    for (name, window, of) in &both(size) {
        for (what, table, rows, to) in planted.clone() {
            let mut step = Step::of(size, *window, brings);
            let all = step.tables.iter_mut().find(|t| t.0 == table);
            let all = &mut all.expect("a table").1;
            for t in rows {
                all[t] = to(t as i64, all[t]);
            }
            let at = At::new(of, &step);
            let refused = !at.broken().0.is_empty();
            let seen = refused || at.wrong(&step, 0).is_some();
            assert!(seen, "{name}: {what} is not seen");
            // The one that no fact refuses lays the picture's rows as words, which a step may well
            // have: it is another text, and each row's keys tell it.
            assert_eq!(
                refused,
                what != "each row up to itself alone",
                "{name}: {what}"
            );
            said.push((what, refused));
        }
    }
    println!(
        "{} of {} planted tables seen: {said:?}",
        said.len(),
        said.len()
    );
}

/// **Each fact of a picture's length is needed**: tables that a program, which knows a picture by
/// neighbours with one `high`, would read otherwise than the contract says or has no room for. Each
/// is refused by one sentence alone, and all four are among them; that a row ends where the next
/// one does is an equality, so it stands there as two facts. In the first step request 1 has rows 1
/// to 280 from position 1300 on, with the picture in rows 11 to 266, and request 2 rows 281 to 320
/// from position 0 on; in the second one request has rows 0 to 39.
#[test]
fn a_picture_that_is_not_whole_is_refused() {
    let (_, size, first) = CASES[0];
    let second: &[(i64, &[Piece])] = &[(0, &[Words(40)]), (700, &[Words(1)])];
    type Planted<'a> = (
        &'static str,
        &'a [(i64, &'a [Piece])],
        std::ops::Range<usize>,
        i64,
    );
    let planted: [Planted<'_>; 5] = [
        ("a group of 257 rows", first, 10..267, 1566),
        (
            "a row inside a picture that ends elsewhere",
            first,
            150..151,
            1560,
        ),
        (
            "a step whose rows begin inside a picture",
            second,
            0..40,
            40,
        ),
        (
            "a later request's rows that begin inside a picture",
            first,
            281..321,
            40,
        ),
        ("two words as a picture", first, 300..302, 21),
    ];
    for (name, window, of) in &both(size) {
        let mut broken: BTreeSet<usize> = BTreeSet::new();
        for (what, brings, rows, high) in planted.clone() {
            let mut step = Step::of(size, *window, brings);
            assert_eq!(At::new(of, &step).broken().0, Vec::<usize>::new());
            let all = step.tables.iter_mut().find(|t| t.0 == "high");
            all.expect("a table").1[rows].fill(high);
            let own = At::new(of, &step).broken().0;
            // Through a window a row of 257 reads one position more than the span has.
            let too_long = window.is_some() && what.contains("257");
            let facts = if too_long || what.contains("ends elsewhere") {
                2
            } else {
                1
            };
            assert_eq!(own.len(), facts, "{name}: {what}: {own:?}");
            broken.extend(own);
        }
        let all = 5 + usize::from(window.is_some());
        assert_eq!(broken.len(), all, "{name}: {broken:?}");
        println!("{name}: 5 of 5 pictures that are not whole refused, by the facts {broken:?}");
    }
}

/// Planted in the contract: the number of each guard, of the place and of the count of rank 0's
/// keys and values one more and one less, in turn; a guard that the pinned request has too, in
/// both. One is not seen, and need not be: a member may lie one place behind the listed ones, where
/// no member of a row does lie.
#[test]
fn wrong_numbers_in_the_contract_are_seen() {
    for (name, window, of) in &both(512) {
        let steps: Vec<Step> = (CASES.iter().filter(|c| c.1 == 512))
            .map(|c| Step::of(512, *window, c.2))
            .collect();
        let name_of = |b: BufferIxWire| of.buffers[b.0 as usize].name;
        let own = |p: &PortWire| name_of(p.view.cells[0].buffer) == "kv0";
        let (mut seen, mut free) = (0, 0);
        for (port, right) in of.contract.inputs.iter().enumerate() {
            if !own(right) {
                continue;
            }
            for n in 0..right.view.guards.len() + 2 {
                for by in [-1, 1] {
                    let mut bad = of.clone();
                    change(&mut bad.contract.inputs[port], n, by);
                    let wrong = |s: &Step| At::new(&bad, s).wrong(s, 0).is_some();
                    if steps.iter().any(wrong) {
                        seen += 1;
                        continue;
                    }
                    let guard = right.view.guards.get(n);
                    let listed = guard.is_some_and(|g| {
                        let mut words = g.words.iter();
                        words.any(|(_, w)| name_of(w.buffer) == "listed")
                    });
                    assert!(
                        listed && by == 1,
                        "{name}: {n} by {by} is not seen: {guard:?}"
                    );
                    free += 1;
                }
            }
        }
        println!("{name}: {seen} planted numbers seen, {free} that nothing asks");
        assert_eq!(
            (seen > 20, free),
            (true, 2),
            "{name}: one for the keys, one for the values"
        );
    }
}

/// Adds `by` to number `n` of a port: that of a guard, and of the same guard of the pinned request
/// where it stands there too, or behind them all that of the place and that of the count.
fn change(p: &mut PortWire, n: usize, by: i64) {
    let guards = p.view.guards.len();
    if n < guards {
        let was = p.view.guards[n].clone();
        let pin = p.pin.as_mut().expect("a request");
        let same = pin.guards.iter_mut().filter(|g| **g == was);
        let all = same.chain([&mut p.view.guards[n]]);
        all.for_each(|g| g.linear.constant += by);
    } else if n == guards {
        p.view.cells[0].offset.linear.constant += by;
    } else {
        p.members.linear.constant += by;
    }
}

/// The two texts of an attention by groups are held against each other, not against themselves:
/// the one with a window is not the one without.
#[test]
fn the_two_attentions_are_two() {
    let [(_, whole, _), (_, _, window)] = groups(512);
    assert!(differs(&whole, std::slice::from_ref(&window)).is_some());
}
