//! **Rows in which the faults of a formula show**, looked for among drawn ones. It knows of a port
//! its format, its length and how long a run a sum goes over, and no operator.
use super::formula_context::{Change, FormulaContext, Fault, Numbers};
use crate::inputs::{plain, LARGE};
use crate::judge::stored::Elem;
use crate::oracle::Value;

/// By how much nearer to the right result a fault is drawn, before it is stored, and has to be
/// refused all the same: a real kernel's own error takes some of the room.
pub(super) const MARGIN: f64 = 1.5;

/// How much larger the one large number of a run is than those beside it.
const ALONE: f64 = 4096.0;

/// How many draws without a new fault end a search.
const PATIENCE: usize = 64;

/// The sizes at which each found row is asked: beside a norm's epsilon, where a row that only
/// another step reads shows its own size; as drawn; and above every number inside the largest
/// served model.
const SIZES: [(&str, i32); 3] = [("small", -10), ("found", 0), ("large", 42)];

/// **What a port holds.**
#[derive(Clone, Copy, Debug)]
pub(crate) struct Port {
    /// The format of its numbers.
    pub(crate) elem: Elem,
    /// How many of them an item has.
    pub(crate) len: usize,
    /// How many stand beside each other in one row of it.
    pub(crate) run: usize,
    /// Whether it takes part when a row is asked at another size: the result grows with these ports
    /// together.
    pub(crate) sized: bool,
}

/// The numbers of one port at one item.
#[derive(Clone, Debug)]
pub(crate) struct PortValues(pub(crate) Vec<f64>);

impl std::ops::Deref for PortValues {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        &self.0
    }
}

impl std::ops::DerefMut for PortValues {
    fn deref_mut(&mut self) -> &mut [f64] {
        &mut self.0
    }
}

impl FromIterator<f64> for PortValues {
    fn from_iter<I: IntoIterator<Item = f64>>(numbers: I) -> PortValues {
        PortValues(numbers.into_iter().collect())
    }
}

/// A row that was found.
pub(crate) struct Row {
    /// Its name: its number and its size.
    pub(crate) name: String,
    /// Its numbers by port.
    pub(crate) own: Vec<PortValues>,
    /// Those of the row behind it, where one of the faults needs them.
    pub(crate) next: Option<Vec<PortValues>>,
    /// The places in the list of the faults that show in it; none for one of the [`kinds`], where
    /// they are not looked for.
    pub(crate) shows: Vec<usize>,
}

impl Row {
    /// Its numbers as a formula takes them.
    #[must_use]
    pub(crate) fn numbers(&self) -> Numbers<'_> {
        Numbers {
            own: slices(&self.own),
            next: self.next.as_deref().map(slices).unwrap_or_default(),
        }
    }
}

/// Numbers of no order, the same ones in each search.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// In (-2, 2) and never 0, so on both sides of 1, with more digits than 32 bits hold.
    fn plain(&mut self) -> f64 {
        (2 * (self.next() >> 12) + 1) as f64 / 2f64.powi(51) - 2.0
    }
}

/// The numbers of port `p`: plain ones, or one of its runs alone, or one place of each run alone,
/// or that place far larger than the others.
fn drawn(p: &Port, plain: bool, rng: &mut Rng) -> PortValues {
    let (run, runs) = (p.run.max(1), p.len.div_ceil(p.run.max(1)));
    let shape = if plain { 0 } else { rng.below(5) };
    let (a_run, a_place) = (rng.below(runs), rng.below(run));
    let one = |i: usize| match shape {
        2 if i / run != a_run => 0.0,
        3 if i % run != a_place => 0.0,
        4 if i % run == a_place => ALONE * rng.plain(),
        _ => rng.plain(),
    };
    (0..p.len).map(one).map(|x| p.elem.round(x)).collect()
}

fn slices(x: &[PortValues]) -> Vec<&[f64]> {
    x.iter().map(|x| &x[..]).collect()
}

/// An operator's exact value at a row, and whether its judge refuses a result there beside that
/// value.
pub(super) trait Judged {
    /// The value; `None` where the operator has none.
    fn value(&self, own: &[PortValues]) -> Option<Value>;
    /// The numbers of a row of the result.
    fn row(&self) -> usize;
    /// Whether `got` is refused.
    fn refuses(&self, own: &[PortValues], value: &Value, got: &[f64]) -> bool;
}

/// Which of the faults `asked` show at the row `own` with `next` behind it. `None`: no row for a
/// card, since a right kernel is refused there, or one that keeps each step in 32 bits.
fn shown(
    (faults, asked): (&[Fault], &[usize]),
    (own, next): (&[PortValues], &[PortValues]),
    formula: &dyn Fn(&FormulaContext<'_>) -> Vec<f64>,
    judge: &dyn Judged,
) -> Option<Vec<usize>> {
    let numbers = Numbers {
        own: slices(own),
        next: slices(next),
    };
    let (value, right) = (judge.value(own)?, formula(&FormulaContext::right(&numbers)));
    if judge.refuses(own, &value, &right)
        || judge.refuses(own, &value, &formula(&FormulaContext::in_32_bits(&numbers)))
    {
        return None;
    }
    let shows = |i: &usize| {
        let wrong = FormulaContext::wrong(&numbers, faults[*i], judge.row(), formula);
        let near: Vec<f64> = wrong
            .iter()
            .zip(&right)
            .map(|(w, r)| r + (w - r) / MARGIN)
            .collect();
        wrong != right && judge.refuses(own, &value, &near)
    };
    Some(asked.iter().copied().filter(shows).collect())
}

/// The port `p` with `x` in its last run.
fn with_last_run(p: &Port, own: &[f64], x: impl Fn(usize) -> f64) -> PortValues {
    let from = p.len - p.run;
    own.iter()
        .enumerate()
        .map(|(i, old)| {
            if i < from {
                *old
            } else {
                p.elem.round(x(i - from))
            }
        })
        .collect()
}

/// `own` with the last run of port `at` such that the terms cancel: each of the first results is a
/// sixty-fourth of what it is without that run. `None` where no such run is found: the formula is
/// not a sum that each number of the run goes into by a factor.
fn that_cancel(
    ports: &[Port],
    own: &[PortValues],
    at: usize,
    formula: &dyn Fn(&FormulaContext<'_>) -> Vec<f64>,
) -> Option<Vec<PortValues>> {
    let with = |x: &dyn Fn(usize) -> f64| {
        let mut own = own.to_vec();
        own[at] = with_last_run(&ports[at], &own[at], x);
        own
    };
    let result = |own: &[PortValues]| {
        formula(&FormulaContext::right(&Numbers {
            own: slices(own),
            next: vec![],
        }))
    };
    let (without, one) = (result(&with(&|_| 0.0)), result(&with(&|_| 1.0)));
    let cancelled = with(&|e| -without[e] / (one[e] - without[e]) * (63.0 / 64.0));
    let left = result(&cancelled);
    let small =
        (0..ports[at].run).all(|e| left[e].is_finite() && left[e].abs() * 32.0 <= without[e].abs());
    small.then_some(cancelled)
}

/// **What the numbers that others are multiplied by are drawn from.**
#[derive(Clone, Copy, Debug)]
enum Factors {
    /// All of either sign and up to 2.
    Any,
    /// All between 0 and 1, as a model has them.
    Shares,
    /// One input of them of another range, the others shares.
    But {
        input: usize,
        signed: bool,
        most: f64,
    },
}

impl Factors {
    /// All that `ports` can have.
    fn all(ports: &[Port]) -> Vec<Factors> {
        let mut all = vec![Factors::Any];
        for (input, _) in ports.iter().enumerate().filter(|(_, p)| !p.sized) {
            if all.len() == 1 {
                all.push(Factors::Shares);
            }
            let but = |(signed, most)| Factors::But {
                input,
                signed,
                most,
            };
            all.extend([(true, 1.0), (false, 2.0), (true, 2.0)].map(but));
        }
        all
    }

    /// How the name of a row with them ends.
    fn name_suffix(self) -> String {
        match self {
            Factors::Any => String::new(),
            Factors::Shares => "-with-shares".into(),
            Factors::But {
                input,
                signed,
                most,
            } => {
                format!(
                    "-with-shares-and-input-{input}-{}up-to-{most}",
                    if signed { "signed-" } else { "" }
                )
            }
        }
    }

    /// The numbers of the factor port `i`. Of the first four the first and the third are over half
    /// of the largest, the others under a quarter, and with signs those in the middle are negative.
    fn of_port(self, i: usize, p: &Port, rng: &mut Rng) -> PortValues {
        let (signed, most) = match self {
            Factors::Any => return drawn(p, true, rng),
            Factors::But {
                input,
                signed,
                most,
            } if input == i => (signed, most),
            _ => (false, 1.0),
        };
        let one = |at: usize| {
            let x = rng.plain();
            let size = match at {
                0 | 2 => 0.5 + x.abs() / 4.0,
                1 | 3 => x.abs() / 8.0,
                _ => x.abs() / 2.0,
            };
            let minus = signed && (p.len == 1 || at == 1 || at == 2 || at > 3 && x < 0.0);
            p.elem.round(if minus { -size * most } else { size * most })
        };
        (0..p.len).map(one).collect()
    }

    /// Dense numbers for each of `ports`: the factors out of these, the others in [-1, 1) with a 0
    /// here and there.
    fn dense(self, ports: &[Port], rng: &mut Rng) -> Vec<PortValues> {
        let one = |(i, p): (usize, &Port)| {
            if p.sized {
                plain(rng.below(1 << 20), i, p.len)
                    .into_iter()
                    .map(|x| p.elem.round(x))
                    .collect()
            } else {
                self.of_port(i, p, rng)
            }
        };
        ports.iter().enumerate().map(one).collect()
    }
}

/// **The kinds of rows that are asked whatever faults show elsewhere**, each with its name: what
/// goes wrong at them alone nobody names. They are every shape of the numbers that the result goes
/// with, beside every kind of [`Factors`]. The shapes: dense up to 1, up to 2, and above every
/// number inside the largest served model; one input without any number, or its last run alone; one
/// number of each run far larger than those beside it; and terms that cancel, `None` where no such
/// row was found.
fn kinds(
    ports: &[Port],
    rng: &mut Rng,
    formula: &dyn Fn(&FormulaContext<'_>) -> Vec<f64>,
) -> Vec<(String, Option<Vec<PortValues>>)> {
    let sized: Vec<usize> = (0..ports.len()).filter(|i| ports[*i].sized).collect();
    let mut all = Vec::new();
    for factors in Factors::all(ports) {
        let mut put = |name: String, own| all.push((name + &factors.name_suffix(), own));
        put("dense".into(), Some(factors.dense(ports, rng)));
        let [mut to_2, mut large, mut one] = [(); 3].map(|()| factors.dense(ports, rng));
        for i in &sized {
            let p = &ports[*i];
            to_2[*i] = drawn(p, true, rng);
            large[*i]
                .iter_mut()
                .for_each(|x| *x = p.elem.round(*x * LARGE));
            one[*i].iter_mut().step_by(p.run).for_each(|x| *x = ALONE);
            let mut own = factors.dense(ports, rng);
            own[*i].fill(0.0);
            put(format!("without-input-{i}"), Some(own));
            if p.len > p.run {
                let mut own = factors.dense(ports, rng);
                own[*i][..p.len - p.run].fill(0.0);
                put(format!("last-run-of-input-{i}-alone"), Some(own));
            }
            // One run of one input alone has nothing to cancel with.
            if p.len > p.run || sized.len() > 1 {
                put(
                    format!("cancelled-by-input-{i}"),
                    that_cancel(ports, &factors.dense(ports, rng), *i, formula),
                );
            }
        }
        put("dense-up-to-2".into(), Some(to_2));
        put("dense-large".into(), Some(large));
        put("one-large-number".into(), Some(one));
    }
    all
}

/// **The rows for `faults` of `formula`**, those of [`kinds`] behind them, the places in the list
/// of the faults that none shows, and the names of the kinds that no row could be made of. The
/// first draw is plain.
pub(super) fn search(
    ports: &[Port],
    faults: &[Fault],
    formula: &dyn Fn(&FormulaContext<'_>) -> Vec<f64>,
    judge: &dyn Judged,
) -> (Vec<Row>, Vec<usize>, Vec<String>) {
    let mut rng = Rng(27);
    let (mut rows, mut left) = (Vec::new(), (0..faults.len()).collect::<Vec<_>>());
    let (mut draws, mut last) = (0, 0);
    while !left.is_empty() && draws - last < PATIENCE {
        let item = |rng: &mut Rng| {
            ports
                .iter()
                .map(|p| drawn(p, draws == 0, rng))
                .collect::<Vec<_>>()
        };
        let (own, next) = (item(&mut rng), item(&mut rng));
        draws += 1;
        let new = shown((faults, &left), (&own, &next), formula, judge).unwrap_or_default();
        if new.is_empty() {
            continue;
        }
        let needs_next = new.iter().any(|i| faults[*i].change == Change::Neighbour);
        for (name, by) in SIZES {
            let at = |x: &[PortValues]| -> Vec<PortValues> {
                let one = |(p, x): (&Port, &PortValues)| {
                    let by = if p.sized { 2f64.powi(by) } else { 1.0 };
                    x.iter().map(|x| p.elem.round(x * by)).collect()
                };
                ports.iter().zip(x).map(one).collect()
            };
            let (own, next) = (at(&own), at(&next));
            let asked: Vec<usize> = (0..faults.len())
                .filter(|i| needs_next || faults[*i].change != Change::Neighbour)
                .collect();
            let shows = shown((faults, &asked), (&own, &next), formula, judge).unwrap_or_default();
            if !shows.is_empty() {
                rows.push(Row {
                    name: format!("{name}-{}", draws - 1),
                    own,
                    next: needs_next.then_some(next),
                    shows,
                });
            }
        }
        left.retain(|i| !new.contains(i));
        last = draws;
    }
    let mut missing = Vec::new();
    for (name, own) in kinds(ports, &mut rng, formula) {
        // One at which a right kernel is refused is no row for a card, and is told as one that was
        // not found. The faults were looked for above.
        match own.filter(|own| shown((faults, &[]), (own, &[]), formula, judge).is_some()) {
            Some(own) => rows.push(Row {
                name,
                own,
                next: None,
                shows: vec![],
            }),
            None => missing.push(name),
        }
    }
    (rows, left, missing)
}
