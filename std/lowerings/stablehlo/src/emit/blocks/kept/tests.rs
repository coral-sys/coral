//! One small step from its tables to its results, against the operator's words worked out row by
//! row: each row reads the last positions of its own request, itself among them. Once each row
//! reads for itself and once in groups; the two have to give the same numbers.
//!
//! A position of the pool that no live row reads has no number, so that a place taken wrongly
//! spoils the row, or is another row's key.
use super::*;
use crate::cases::{builder, finish, given, write_case, write_text, Given};
use crate::emit::reads::stand;
use Element::{Bf16, F32, I32, U16, U32, U8};

const HEADS: usize = 2;
const WIDTH: usize = 8;
const PAGE: usize = 4;
const LISTED: usize = 4;
const POOL: usize = 12;
/// The rows of the step: 11 with two dead ones behind the last request.
const ROWS: usize = 11;
/// The first row of each request, how many it has in the step, and how many positions behind it.
const REQUESTS: [(usize, usize, usize); 3] = [(0, 1, 1), (1, 6, 14), (7, 2, 9)];
const LISTS: [[i32; LISTED]; 3] = [[7, -1, -1, -1], [2, 11, 0, 5], [9, 3, 8, -1]];
/// Rows of a group.
const MANY: u64 = 4;
/// Three groups and one that is not used; one single row and one place that is not used.
const STARTS: [i32; 4] = [1, 5, 7, -1];
const SINGLE: [i32; 2] = [0, -1];
const SEAT: [i32; ROWS] = [4, 0, 0, 0, 0, 1, 1, 2, 2, -1, -1];
/// As in the attention's own tests: one rounding of the powers and one of the result.
const LIMIT: f64 = 1.0 / 256.0;

/// The request and the position of row `t`; none of a dead one.
fn stands(t: usize) -> Option<(usize, usize)> {
    let of = |(r, (first, rows, len)): (usize, &(usize, usize, usize))| {
        (*first..first + rows)
            .contains(&t)
            .then(|| (r, len - rows + t - first))
    };
    REQUESTS.iter().enumerate().find_map(of)
}

/// The place in the pool of position `p` of request `r`.
fn line(r: usize, p: usize) -> usize {
    LISTS[r][p / PAGE] as usize * PAGE + p % PAGE
}

/// What a wrong reader would do.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Reads {
    Right,
    /// One position too few.
    Short,
    /// All but the row itself, and one more before.
    NotItself,
    /// The pages of the request behind.
    OfTheNext,
}

/// The lines of the pool that row `t` reads.
fn read(t: usize, window: usize, reads: Reads) -> Vec<usize> {
    let Some((r, own)) = stands(t) else {
        return vec![];
    };
    let last = own + usize::from(reads != Reads::NotItself);
    let window = window - usize::from(reads == Reads::Short);
    let r = match reads {
        Reads::OfTheNext => (r + 1) % REQUESTS.len(),
        _ => r,
    };
    (last.saturating_sub(window)..last)
        .filter(|p| LISTS[r][p / PAGE] >= 0)
        .map(|p| line(r, p))
        .collect()
}

struct Step {
    query: Vec<f64>,
    sink: Vec<f64>,
    /// `[POOL * PAGE, WIDTH]`.
    pool: Vec<f64>,
}

impl Step {
    fn new() -> Self {
        let numbers = |n, seed| -> Vec<f64> {
            let sixteenths = crate::emit::dense::tests::numbers(n, seed);
            sixteenths.iter().map(|x| x / 8.0).collect()
        };
        Step {
            query: numbers(ROWS * HEADS * WIDTH, 43),
            sink: vec![0.5, -1.25],
            pool: numbers(POOL * PAGE * WIDTH, 47),
        }
    }

    /// Each row's result by the operator's words, over its window and what it has taken of `far`. A
    /// dead row has none.
    fn wanted(&self, window: usize, reads: Reads, far: Option<&FarAway>) -> Vec<f64> {
        let mut out = vec![];
        for t in 0..ROWS {
            let lines = read(t, window, reads);
            let more = far.map_or(vec![], |far| far.taken(t));
            let of_pool = lines.iter().map(|l| &self.pool[l * WIDTH..][..WIDTH]);
            let rows: Vec<&[f64]> = of_pool.chain(more.iter().map(Vec::as_slice)).collect();
            for head in 0..HEADS {
                let q = &self.query[(t * HEADS + head) * WIDTH..][..WIDTH];
                let (mut whole, mut sum) = (self.sink[head].exp(), [0.0; WIDTH]);
                for x in &rows {
                    let dot: f64 = q.iter().zip(*x).map(|(a, b)| a * b).sum();
                    let power = (dot / (WIDTH as f64).sqrt()).exp();
                    whole += power;
                    sum.iter_mut().zip(*x).for_each(|(s, e)| *s += power * e);
                }
                let live = stands(t).is_some();
                out.extend(sum.map(|s| if live { s / whole } else { f64::NAN }));
            }
        }
        out
    }

    /// The pool's bits, with no number at each position that nobody reads.
    fn bits(&self, window: usize) -> Vec<f64> {
        let mut read_ones: Vec<usize> = (0..ROWS)
            .flat_map(|t| read(t, window, Reads::Right))
            .collect();
        read_ones.sort_unstable();
        let one = |(at, x): (usize, &f64)| {
            let seen = read_ones.binary_search(&(at / WIDTH)).is_ok();
            f64::from(if seen {
                ((*x as f32).to_bits() >> 16) as u16
            } else {
                0x7fc0
            })
        };
        self.pool.iter().enumerate().map(one).collect()
    }
}

fn table(of: &[i32]) -> Given {
    let numbers: Vec<f64> = of.iter().map(|x| f64::from(*x)).collect();
    given(I32, &[of.len() as u64], numbers)
}

impl Step {
    /// Its tables, the queries, the sinks and the pool.
    fn inputs(&self, window: usize) -> Vec<Given> {
        let starts: Vec<i32> = REQUESTS
            .iter()
            .map(|r| r.0 as i32)
            .chain([ROWS as i32 - 2])
            .collect();
        let lens: Vec<i32> = REQUESTS.iter().map(|r| r.2 as i32).collect();
        let mut lists = table(LISTS.as_flattened());
        lists.shape = vec![3, LISTED as u64];
        vec![
            table(&starts),
            table(&lens),
            lists,
            table(&STARTS),
            table(&SINGLE),
            table(&SEAT),
            given(
                Bf16,
                &[ROWS as u64, HEADS as u64, WIDTH as u64],
                self.query.clone(),
            ),
            given(F32, &[HEADS as u64], self.sink.clone()),
            given(
                U16,
                &[POOL as u64, PAGE as u64, WIDTH as u64],
                self.bits(window),
            ),
        ]
    }
}

/// Where the tables stand among [`Step::inputs`].
fn tables() -> (Requests, SeatLists) {
    let of = Requests {
        starts: Val(0),
        lens: Val(1),
        lists: Val(2),
    };
    let tables = SeatLists {
        group_start: Val(3),
        alone: Val(4),
        seat: Val(5),
    };
    (of, tables)
}

#[test]
fn a_step_reads_its_windows_by_pages() {
    let step = Step::new();
    // One row alone, a window within a page and one over three.
    for window in [1, 3, 6] {
        let wanted = step.wanted(window, Reads::Right, None);
        for reads in [Reads::Short, Reads::NotItself, Reads::OfTheNext] {
            let other = step.wanted(window, reads, None);
            let off = |(a, b): (&f64, &f64)| (a - b).abs();
            let most = wanted
                .iter()
                .zip(&other)
                .map(off)
                .filter(|x| !x.is_nan())
                .fold(0.0, f64::max);
            assert!(most > 10.0 * LIMIT, "{window}, {reads:?}: {most}");
        }
        let inputs = step.inputs(window);
        let mut b = builder(1, &inputs);
        let (of, tables) = tables();
        let asked = BlockQuestion {
            query: Val(6),
            sink: Val(7),
            kept: KeptForm::Numbers(Val(8)),
            window: window as u64,
            page: PAGE as u64,
            far: None,
        };
        let mut both = || -> Result<Vec<Val>, EmitError> {
            let all = stand(&mut b, of, ROWS as u64)?;
            Ok(vec![
                each_for_itself(&mut b, of, all, asked)?,
                in_groups(&mut b, of, all, (tables, MANY), asked)?,
            ])
        };
        let made = both().unwrap_or_else(|why| panic!("{window}: {why:?}"));
        let module = finish(b, made);
        let given: Vec<_> = inputs.into_iter().map(|g| vec![g.numbers]).collect();
        write_case(
            &format!("kept-window-{window}"),
            &module,
            &given,
            &[vec![wanted.clone()], vec![wanted]],
            LIMIT,
        );
    }
}

/// Pages that each request's list of entries has room for, and which of them are there: both sides
/// of 64 and of 128.
const FAR_LISTED: usize = 130;
const FAR_THERE: [usize; 4] = [0, 63, 64, 129];
/// Codes of an entry and codes a power; then as many turned numbers.
const FAR_CODES: usize = 4;
const FAR_GROUP: usize = 2;
const FAR_PAGE: usize = 32;

/// The entries of the three requests, [`FAR_PAGE`] a page.
struct FarAway {
    coded: Vec<f64>,
    turned: Vec<f64>,
    numbers: Vec<Vec<f64>>,
}

impl FarAway {
    /// So many pages are there.
    const PAGES: usize = REQUESTS.len() * FAR_THERE.len();

    /// What row `t` takes of its request's entries: some of up to five, none for some rows, as page
    /// of the list and entry there.
    fn takes(t: usize) -> Vec<(usize, usize)> {
        let all = FAR_THERE.len() * FAR_PAGE;
        let mut places: Vec<usize> = (0..(t + 3) % 6).map(|k| (t * 29 + k * 37) % all).collect();
        places.sort_unstable();
        let at = |j: usize| (j / FAR_PAGE, j % FAR_PAGE);
        places.into_iter().map(at).collect()
    }

    fn line(r: usize, (page, entry): (usize, usize)) -> usize {
        (r * FAR_THERE.len() + page) * FAR_PAGE + entry
    }

    /// Entries that a live row takes are numbers; of the others the turned ones are none.
    fn new() -> Self {
        let live = (0..ROWS).filter_map(|t| stands(t).map(|(r, _)| (t, r)));
        let read: Vec<usize> = live
            .flat_map(|(t, r)| Self::takes(t).into_iter().map(move |at| Self::line(r, at)))
            .collect();
        let (mut coded, mut turned, mut numbers) = (vec![], vec![], vec![]);
        for at in 0..Self::PAGES * FAR_PAGE {
            // Codes of 1 to 1.875 and powers of 1/4 and 1/2: below 1, for which the limit is.
            let code = |i: usize| (at * 5 + i * 3) % 8;
            let mut own: Vec<f64> = (0..FAR_CODES)
                .map(|i| (1.0 + code(i) as f64 / 8.0) * [0.25, 0.5][i / FAR_GROUP])
                .collect();
            coded.extend((0..FAR_CODES).map(|i| 56.0 + code(i) as f64));
            coded.extend([125.0, 126.0, 0.0, 0.0]);
            for i in 0..WIDTH - FAR_CODES {
                let x = ((at * 13 + i * 29) % 65) as f64 / 32.0 - 1.0;
                own.push(x);
                let bits = f64::from(((x as f32).to_bits() >> 16) as u16);
                turned.push(if read.contains(&at) { bits } else { 32704.0 });
            }
            numbers.push(own);
        }
        FarAway {
            coded,
            turned,
            numbers,
        }
    }

    fn taken(&self, t: usize) -> Vec<Vec<f64>> {
        let Some((r, _)) = stands(t) else {
            return vec![];
        };
        let one = |at| self.numbers[Self::line(r, at)].clone();
        Self::takes(t).into_iter().map(one).collect()
    }

    /// The pages of each request, and the words of each row.
    fn lists(&self) -> [Given; 2] {
        let mut lists = vec![-1.0; REQUESTS.len() * FAR_LISTED];
        for r in 0..REQUESTS.len() {
            for (k, at) in FAR_THERE.iter().enumerate() {
                lists[r * FAR_LISTED + at] = (r * FAR_THERE.len() + k) as f64;
            }
        }
        let mut words = vec![0_u32; ROWS * FAR_LISTED];
        for t in 0..ROWS {
            for (page, entry) in Self::takes(t) {
                words[t * FAR_LISTED + FAR_THERE[page]] |= 1 << entry;
            }
        }
        let words: Vec<f64> = words.into_iter().map(f64::from).collect();
        [
            given(I32, &[REQUESTS.len() as u64, FAR_LISTED as u64], lists),
            given(U32, &[ROWS as u64, FAR_LISTED as u64], words),
        ]
    }
}

/// **Rounds that wait for each other change no number.** Eleven rows that each read for themselves
/// are three rounds; in groups they are four groups and the single rows after them. Each row gets
/// its window and the entries that it has taken, whatever is fetched in the other rounds.
#[test]
fn rounds_over_taken_entries_change_no_number() {
    let (step, window, far) = (Step::new(), 3, FarAway::new());
    let wanted = step.wanted(window, Reads::Right, Some(&far));
    let without = step.wanted(window, Reads::Right, None);
    let least = (0..ROWS)
        .filter(|t| (t + 3) % 6 > 0 && stands(*t).is_some())
        .map(|t| {
            let all = HEADS * WIDTH;
            let pairs = wanted[t * all..][..all].iter().zip(&without[t * all..]);
            pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
        });
    assert!(
        least.fold(1.0, f64::min) > 5.0 * LIMIT,
        "the entries are not seen"
    );
    let mut inputs = step.inputs(window);
    let pages = [FarAway::PAGES as u64, FAR_PAGE as u64];
    inputs.push(given(
        U8,
        &[pages[0], pages[1], WIDTH as u64],
        far.coded.clone(),
    ));
    let turned = (WIDTH - FAR_CODES) as u64;
    inputs.push(given(
        U16,
        &[pages[0], pages[1], turned],
        far.turned.clone(),
    ));
    inputs.extend(far.lists());
    let mut b = builder(1, &inputs);
    let (of, tables) = tables();
    let entries = Entries {
        coded: Val(9),
        turned: Val(10),
        page: FAR_PAGE as u64,
        wide: WIDTH as u64,
        codes: FAR_CODES as u64,
        group: FAR_GROUP as u64,
    };
    let which = Which::Taken {
        words: Val(12),
        most: 6,
    };
    let asked = BlockQuestion {
        query: Val(6),
        sink: Val(7),
        kept: KeptForm::Numbers(Val(8)),
        window: window as u64,
        page: PAGE as u64,
        far: Some(Far {
            entries,
            lists: Val(11),
            which,
        }),
    };
    let mut both = || -> Result<Vec<Val>, EmitError> {
        let all = stand(&mut b, of, ROWS as u64)?;
        Ok(vec![
            each_for_itself(&mut b, of, all, asked)?,
            in_groups(&mut b, of, all, (tables, MANY), asked)?,
        ])
    };
    let made = both().unwrap_or_else(|why| panic!("{why:?}"));
    let module = finish(b, made);
    let given: Vec<_> = inputs.into_iter().map(|g| vec![g.numbers]).collect();
    let text = crate::cases::shown(&module);
    // Two rounds that wait, and the single rows behind the groups, if nothing more.
    assert!(text.matches("optimization_barrier").count() >= 3);
    let both = [vec![wanted.clone()], vec![wanted]];
    write_case("kept-rounds-taken", &module, &given, &both, LIMIT);
}

/// The window at V4's own sizes, for the compiler of the real chips: one chip's 8 heads of 512, at
/// 32 rows and at 1,024 in 6 groups with 32 single rows.
#[test]
fn the_window_at_the_published_sizes() {
    let empty = |element, shape: &[u64]| given(element, shape, vec![]);
    for (rows, grouped) in [(32, false), (1024, true)] {
        let inputs = [
            empty(I32, &[33]),
            empty(I32, &[32]),
            empty(I32, &[32, 1024]),
            empty(I32, &[6]),
            empty(I32, &[32]),
            empty(I32, &[rows]),
            empty(Bf16, &[rows, 8, 512]),
            empty(F32, &[8]),
            empty(U16, &[1600, 128, 512]),
        ];
        let mut b = builder(1, &inputs);
        let of = Requests {
            starts: Val(0),
            lens: Val(1),
            lists: Val(2),
        };
        let tables = SeatLists {
            group_start: Val(3),
            alone: Val(4),
            seat: Val(5),
        };
        let asked = BlockQuestion {
            query: Val(6),
            sink: Val(7),
            kept: KeptForm::Numbers(Val(8)),
            window: 128,
            page: 128,
            far: None,
        };
        let all = stand(&mut b, of, rows).expect("tables that fit");
        let made = if grouped {
            in_groups(&mut b, of, all, (tables, 256), asked)
        } else {
            each_for_itself(&mut b, of, all, asked)
        };
        let made = made.expect("a text");
        write_text(&format!("size-kept-window-{rows}"), &finish(b, vec![made]));
    }
}
