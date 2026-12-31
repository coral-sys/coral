use super::*;
use crate::inputs::Set;
use crate::judge::stored::Elem;
use crate::oracle::{Members, Term};
use std::collections::BTreeMap;

/// A step: by live item its request and the places that it sees at each port with a window.
pub struct Step(pub Vec<(usize, usize)>);

impl Unit for Step {
    fn weight(&self, _: usize, _: usize, _: usize) -> Option<Vec<f64>> {
        None
    }

    fn largest(&self, _: usize) -> Option<u64> {
        None
    }

    fn items(&self) -> usize {
        self.0.len()
    }

    fn members(&self, _: usize, item: usize) -> usize {
        self.0[item].1
    }

    fn request(&self, item: usize) -> usize {
        self.0[item].0
    }
}

/// A step of one request in which some places are a group: by live item the places that it sees,
/// `from..to`.
pub struct Grouped(pub Vec<(usize, usize)>);

impl Grouped {
    /// The last `asks` places of `keys`, of which those of `group` see all of it; behind a window
    /// where `window` says how long, which no row of the group begins after the group.
    pub fn of(
        keys: usize,
        asks: usize,
        group: std::ops::Range<usize>,
        window: Option<usize>,
    ) -> Grouped {
        let one = |t: usize| {
            let (first, to) = if group.contains(&t) {
                (group.start, group.end)
            } else {
                (t, t + 1)
            };
            (
                window.map_or(0, |w| first.min((t + 1).saturating_sub(w))),
                to,
            )
        };
        Grouped((keys - asks..keys).map(one).collect())
    }
}

impl Unit for Grouped {
    fn weight(&self, _: usize, _: usize, _: usize) -> Option<Vec<f64>> {
        None
    }

    fn largest(&self, _: usize) -> Option<u64> {
        None
    }

    fn items(&self) -> usize {
        self.0.len()
    }

    fn members(&self, _: usize, item: usize) -> usize {
        self.0[item].1 - self.0[item].0
    }

    fn request(&self, _: usize) -> usize {
        0
    }

    fn window_end_gap(&self, _: usize, item: usize, next: usize) -> usize {
        self.0[next].1 - self.0[item].1
    }
}

/// **The rows of a group end together**, wherever it lies among the step's rows, and each row's
/// window is found again at its own places: 256 places of a picture at 2,500 of 3,000, a group
/// before the step's last tokens and one that ends with it.
#[test]
fn the_rows_of_a_group_end_at_its_last_place() {
    for (keys, asks, group) in [
        (3000, 500, 2500..2756),
        (40, 12, 32..39),
        (40, 12, 33..40),
        (40, 12, 20..31),
    ] {
        for window in [None, Some(24), Some(1024)] {
            let step = Grouped::of(keys, asks, group.clone(), window);
            let [request] = &requests(&step, 1, &[2]).expect("requests")[..] else {
                panic!("one request")
            };
            // A request's places are counted from the first one that any row sees.
            let first = step.0.iter().map(|(from, _)| *from).min().expect("a row");
            let row =
                |(item, (from, to)): (usize, &(usize, usize))| (item, from - first, to - first);
            let own: Vec<_> = step.0.iter().enumerate().map(row).collect();
            assert_eq!(
                (request.places, &request.rows),
                (keys - first, &own),
                "{keys} {asks} {group:?} {window:?}"
            );
            let gives = request.givers();
            let given = |at| {
                own.iter()
                    .zip(&gives)
                    .any(|((_, from, to), g)| *g && (*from..*to).contains(&at))
            };
            assert!(
                own.iter().all(|(_, from, to)| (*from..*to).all(given)),
                "{keys} {asks} {group:?} {window:?}"
            );
        }
    }
}

/// A row's ports by member, as a kernel reads them in bf16. `width` is a member's numbers at each
/// port, `None` where it is all of the port.
pub fn stored(set: &Set, row: usize, width: &[Option<usize>]) -> Vec<Vec<Vec<f64>>> {
    let [ports] = &set.cases[row].items[..] else {
        panic!("one item")
    };
    let one = |(port, width): (usize, &Option<usize>)| {
        let of = |x: &PortNumbers| match x {
            PortNumbers::Of(x) => x.iter().map(|x| Elem::Bf16.round(*x)).collect::<Vec<f64>>(),
            x => panic!("port {port}: {x:?}"),
        };
        let put = set.put.iter().find(|(p, _)| *p == port).map(|(_, x)| x);
        let x = of(if ports[port] == PortNumbers::Held {
            put.expect("written for the set")
        } else {
            &ports[port]
        });
        match width {
            Some(width) => x.chunks(*width).map(<[f64]>::to_vec).collect(),
            None => vec![x],
        }
    };
    width.iter().enumerate().map(one).collect()
}

/// Stored operands as the oracle takes them.
pub fn members(of: &[Vec<Vec<f64>>]) -> Vec<Members<'_>> {
    of.iter()
        .map(|m| {
            Members(
                m.iter()
                    .map(|x| Term {
                        values: x,
                        bounds: &[],
                    })
                    .collect(),
            )
        })
        .collect()
}

/// **By mistake, how far it lies over the rule** in the rows of one set, as multiples of what is
/// allowed: the least and the largest over the rows. 1 and less passes.
#[derive(Default)]
pub struct Over(pub BTreeMap<String, (f64, f64)>);

/// The name under which [`Over`] has a right kernel's own error.
pub const RIGHT: &str = "right";

/// What a mistake has to lie over the rule in a row that names it. Another draw, and a real step's
/// lengths, are others than these.
const MARGIN: f64 = 1.5;

impl Over {
    pub fn take(&mut self, name: &str, far: f64) {
        let had = self.0.entry(name.to_string()).or_insert((far, far));
        *had = (had.0.min(far), had.1.max(far));
    }
}

/// **Each mistake lies over the rule in one of the two sets**, whatever the length, a right kernel
/// well inside it in both, and what a set says that its rows show lies [`MARGIN`] times over in
/// each. `least` gathers by set the nearest that each mistake ever comes.
pub fn held(
    what: &str,
    shows: [&[&str]; 2],
    kinds: &[Over; 2],
    least: &mut [Over; 2],
) -> Vec<String> {
    let mut open = Vec::new();
    for (kind, (shows, least)) in kinds.iter().zip(shows.iter().zip(least)) {
        for (name, (low, _)) in &kind.0 {
            least.take(name, *low);
            if shows.contains(&name.as_str()) && *low < MARGIN {
                open.push(format!(
                    "{what}: a row names {name}, and it is {low:.2} times over"
                ));
            }
        }
    }
    let right = kinds.iter().map(|k| k.0[RIGHT].1).fold(0.0, f64::max);
    let both = |name: &str| {
        kinds
            .iter()
            .filter_map(|k| k.0.get(name))
            .map(|x| x.1)
            .fold(0.0, f64::max)
    };
    let mistakes = kinds[0].0.keys().filter(|name| *name != RIGHT);
    let (far, name) = mistakes
        .map(|name| (both(name), name))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .expect("mistakes");
    println!("{what}: the right kernel at {right:.2} of the rule, the nearest mistake {far:.2} times over: {name}");
    if far <= 1.0 || right > 0.6 {
        open.push(format!(
            "{what}: {name} at {far:.2}, the right kernel at {right:.2}"
        ));
    }
    open
}

/// Three rows of a prompt and one of another request: the prompt's rows are one place apart, and so
/// where their windows are full.
#[test]
fn rows_of_one_request_share_their_places() {
    let of = |step: &[(usize, usize)]| requests(&Step(step.to_vec()), 1, &[2]).expect("requests");
    let prompt = Request {
        id: 0,
        places: 7,
        rows: vec![(0, 0, 5), (1, 0, 6), (3, 0, 7)],
    };
    assert_eq!(
        of(&[(0, 5), (0, 6), (4, 9), (0, 7)]),
        [
            prompt,
            Request {
                id: 4,
                places: 9,
                rows: vec![(2, 0, 9)]
            }
        ]
    );
    assert_eq!(
        of(&[(0, 7), (0, 8), (0, 8)]),
        [Request {
            id: 0,
            places: 9,
            rows: vec![(0, 0, 7), (1, 0, 8), (2, 1, 9)]
        }]
    );
    assert!(
        requests(&Step(vec![(0, 0)]), 1, &[2]).is_err(),
        "a row that sees nothing"
    );
}

/// **The fewest rows give their window that give every place**: the last one alone while no window
/// slides; before a sliding one the first too; and over a prompt longer than the window one in as
/// many rows as the window has places.
#[test]
fn the_fewest_rows_give_every_place() {
    let of = |windows: &[(usize, usize)]| {
        let rows: Vec<_> = windows
            .iter()
            .enumerate()
            .map(|(item, (from, to))| (item, *from, *to))
            .collect();
        let request = Request {
            id: 0,
            places: windows.last().expect("a row").1,
            rows,
        };
        let gives = request.givers();
        for (_, from, to) in &request.rows {
            let given = |at: usize| {
                request
                    .rows
                    .iter()
                    .zip(&gives)
                    .any(|((_, a, b), g)| *g && (*a..*b).contains(&at))
            };
            assert!((*from..*to).all(given), "{windows:?}: {gives:?}");
        }
        gives
    };
    assert_eq!(of(&[(0, 9)]), [true]);
    assert_eq!(of(&[(0, 5), (0, 6), (0, 7)]), [false, false, true]);
    assert_eq!(of(&[(0, 7), (0, 8), (1, 9)]), [true, false, true]);
    // Six rows of a prompt with a window of three places.
    assert_eq!(
        of(&[(0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (3, 6)]),
        [false, false, true, false, false, true]
    );
    assert_eq!(
        of(&[(0, 1), (1, 2), (2, 3)]),
        [true; 3],
        "a window of one place"
    );
}

/// The rows of `set` in a step of a prompt's three rows (5, 6 and 7 places) and another request's
/// row, in the ports `windows`: the last row of each request gives all its places, and the prompt's
/// others leave theirs as they are. No two rows ask the same in the ports `asks`.
pub fn a_prompt_is_given_once(
    set: &Set,
    width: &[Option<usize>],
    windows: [usize; 2],
    asks: &[usize],
) {
    let port = |row: usize, port: usize| -> &PortNumbers {
        let [ports] = &set.cases[row].items[..] else {
            panic!("one item")
        };
        &ports[port]
    };
    for at in windows {
        assert_eq!(
            [0, 1].map(|row| port(row, at)),
            [&PortNumbers::Held; 2],
            "port {at}"
        );
        let [prompt, other] = [2, 3].map(|row| stored(set, row, width).swap_remove(at));
        assert_eq!([prompt.len(), other.len()], [7, 6], "port {at}");
        assert!(
            prompt[..6] != other[..],
            "port {at}: another request's places"
        );
    }
    for at in asks {
        assert!(
            (0..4).all(|a| (0..a).all(|b| port(a, *at) != port(b, *at))),
            "port {at}"
        );
    }
    let named: Vec<bool> = set
        .cases
        .iter()
        .map(|r| r.name.ends_with("last row") && !r.name.contains("before"))
        .collect();
    assert_eq!(named, [false, false, true, true]);
}

/// [`a_prompt_is_given_once`]'s step.
pub fn prompt() -> Step {
    Step(vec![(0, 5), (0, 6), (0, 7), (1, 6)])
}
