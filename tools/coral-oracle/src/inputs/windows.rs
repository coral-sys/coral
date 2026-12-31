//! **The windows of a step**: which places the rows that run together see, so that rows of one
//! request hold the same keys at the places that they share.
//!
//! An attention's row reads its request's places up to its own. Two rows of one request, as a
//! prompt has them, read the same memory but for the newest places. So numbers are made once a
//! request, over all its places.
//!
//! **Where a window ends** the unit says, by the memory that its rows read
//! ([`Unit::window_end_gap`]): a row of a text at its own place, one of a group, such as a
//! picture's, at the group's last. Counted by the rows instead, the made numbers of a group's last
//! places would lie where no row looks, and a kernel that never reads that place would pass.
//!
//! **Who gives them.** The last row gives all that it sees, and every other row leaves its window
//! as it is ([`PortNumbers::Held`]): the same bytes stand there once the rows are written, and over
//! 131,072 positions a row's own copy is 2 GB. Only where windows slide does an earlier row see a
//! place that no later one gives; then it gives its window too. Whoever runs a set writes all its
//! rows before the launch, and reads each row's window back.
use super::{PortNumbers, Ports, InputCase, Unit};
use crate::oracle::par_map;

/// **A request's live rows**, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Request {
    /// Its number, as the unit gives it.
    pub id: u64,
    /// The places that any of its rows sees.
    pub places: usize,
    /// By row: its item, and the places `from..to` that it sees; the last is its own, or its
    /// group's last.
    pub rows: Vec<(usize, usize, usize)>,
}

/// **The requests of a step**, by the places that each live item sees at port `port`.
///
/// # Errors
/// An item without a place, or whose places at a port of `beside` are others, or end elsewhere
/// there.
pub(super) fn requests(
    unit: &dyn Unit,
    port: usize,
    beside: &[usize],
) -> Result<Vec<Request>, String> {
    let mut all: Vec<(u64, Vec<(usize, usize)>)> = Vec::new();
    for item in 0..unit.items() {
        let (id, n) = (unit.request(item) as u64, unit.members(port, item));
        if n == 0 || beside.iter().any(|p| unit.members(*p, item) != n) {
            return Err(format!(
                "item {item} sees {n} places at port {port}, and not as many at each of {beside:?}"
            ));
        }
        match all.iter_mut().find(|(of, _)| *of == id) {
            Some((_, rows)) => rows.push((item, n)),
            None => all.push((id, vec![(item, n)])),
        }
    }
    let request = |(id, rows): (u64, Vec<(usize, usize)>)| -> Result<Request, String> {
        // By row, how many places it ends before the last row.
        let mut later = vec![0; rows.len()];
        for i in (1..rows.len()).rev() {
            let (item, next) = (rows[i - 1].0, rows[i].0);
            let apart = unit.window_end_gap(port, item, next);
            if let Some(p) = beside
                .iter()
                .find(|p| unit.window_end_gap(**p, item, next) != apart)
            {
                return Err(format!(
                    "item {item} ends {apart} places before item {next} at port {port}, and not at port {p}"
                ));
            }
            later[i - 1] = later[i] + apart;
        }
        let places = rows
            .iter()
            .zip(&later)
            .map(|((_, n), later)| n + later)
            .max()
            .unwrap_or(0);
        let seen = |((item, n), later): (&(usize, usize), &usize)| {
            (*item, places - later - n, places - later)
        };
        let rows = rows.iter().zip(&later).map(seen).collect();
        Ok(Request { id, places, rows })
    };
    all.into_iter().map(request).collect()
}

impl Request {
    /// **By row, whether it gives its window**: the last one, and as few before it as give every
    /// place that any row sees.
    pub fn givers(&self) -> Vec<bool> {
        let mut gives = vec![false; self.rows.len()];
        // The places from here on are given.
        let mut given = self.places;
        for (i, (_, from, _)) in self.rows.iter().enumerate().rev() {
            // The row before would leave a gap, or there is none.
            let gap = i == 0 || self.rows[i - 1].2 < given;
            if *from < given && (given == self.places || gap) {
                gives[i] = true;
                given = *from;
            }
        }
        gives
    }
}

/// **Rows of one width**, one after another: a request's queries, or the keys of its places.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct EvenRows {
    width: usize,
    all: Vec<f64>,
}

impl EvenRows {
    /// `n` rows of `width` numbers, each what `one` gives. The threads share them, some thousand at
    /// a time, so that a long window does not stand here twice.
    pub fn made(n: usize, width: usize, one: impl Fn(usize) -> Vec<f64> + Sync) -> EvenRows {
        const AT_ONCE: usize = 4096;
        // A number is several hashes.
        let cost = 8 * width;
        let mut all: Vec<f64> = Vec::with_capacity(n * width);
        for from in (0..n).step_by(AT_ONCE) {
            let rows = par_map(AT_ONCE.min(n - from), cost, &|i| one(from + i));
            rows.iter().for_each(|row| all.extend_from_slice(row));
        }
        debug_assert_eq!(all.len(), n * width);
        EvenRows { width, all }
    }

    /// The same rows, each as `one` leaves it.
    pub fn each(mut self, one: impl Fn(&mut [f64])) -> EvenRows {
        self.all.chunks_exact_mut(self.width).for_each(one);
        self
    }

    /// The rows `from..to`, as a port holds them.
    pub fn part(&self, from: usize, to: usize) -> PortNumbers {
        PortNumbers::Of(self.all[from * self.width..to * self.width].to_vec())
    }

    /// **What each row of `request` puts into its window**, these being the request's places: a
    /// part of them where the row gives it ([`Request::givers`]). The last one takes them over, so
    /// that nothing stands twice.
    pub fn windows(mut self, request: &Request) -> Vec<PortNumbers> {
        let gives = request.givers();
        let mut out = vec![PortNumbers::Held; request.rows.len()];
        for (i, (_, from, to)) in request.rows.iter().enumerate().filter(|(i, _)| gives[*i]) {
            out[i] = if i + 1 < request.rows.len() {
                self.part(*from, *to)
            } else {
                self.all.truncate(to * self.width);
                self.all.drain(..from * self.width);
                PortNumbers::Of(std::mem::take(&mut self.all))
            };
        }
        out
    }
}

/// **A row a live item**, in the items' order. `of` gives a request's ports by row; `shows` is what
/// its last row shows, whose own place is the request's newest.
pub(super) fn cases(
    requests: &[Request],
    kind: &str,
    shows: &'static [&'static str],
    of: impl Fn(&Request) -> Vec<Ports>,
) -> Vec<InputCase> {
    let mut all: Vec<(usize, InputCase)> = Vec::new();
    for request in requests {
        let n = request.rows.len();
        for (i, ((item, ..), ports)) in request.rows.iter().zip(of(request)).enumerate() {
            let case = match n - 1 - i {
                0 => InputCase::one(
                    format!("{kind}, request {}'s last row", request.id),
                    shows,
                    ports,
                ),
                later => InputCase::one(
                    format!(
                        "{kind}, request {}, {later} before its last row",
                        request.id
                    ),
                    &[],
                    ports,
                ),
            };
            all.push((*item, case));
        }
    }
    all.sort_by_key(|(item, _)| *item);
    all.into_iter().map(|(_, row)| row).collect()
}

/// A number in `[-1, 1)` for the place `at`, another one for each: SplitMix64's steps, so that
/// neighbouring places have nothing to do with each other.
pub(super) fn number(at: &[u64]) -> f64 {
    let mut x = 0u64;
    for n in at {
        x = (x ^ n).wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
    }
    (x >> 40) as f64 / f64::from(1 << 23) - 1.0
}

/// The number that stands for row `later` before the last of request `request`; the last row's is
/// the request's own.
pub(super) fn asking(request: u64, later: usize) -> u64 {
    request | (later as u64) << 32
}

#[cfg(test)]
#[path = "windows_tests.rs"]
pub(super) mod tests;
