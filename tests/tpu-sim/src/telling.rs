//! **Simulated chips that tell what went wrong** ([`LoggedChips`]), and that have not-a-numbers
//! where nobody has written.
//!
//! **Unwritten pages.** A pool goes to the chips as zeros, and here each of its numbers is a NaN
//! instead. No program may rely on a position that no request has written, so a row that reads one
//! has no word. A page that comes back from a request keeps that request's numbers, as on the
//! chips; what a row takes of them shows in its words alone.
//!
//! **Words.** The backend hands on a fault in words of its own and a code, since that is what the
//! session's interface has room for; the chips say which number of which result is wrong. So every
//! error of a call is written down here as the driver said it, with the last program that was run.
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ChipArrays, CompiledProgram, Element, ProgramArgument,
    ProgramSignature, Waited,
};
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, ExecuteError, Executed};
use coral_simulated_programs::control::TestHand;
use coral_simulated_programs::driver::{ChipArray, Simulated};
use crate::small::KeptStore;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Which numbers of a store of `element` are NaNs, of its bytes.
fn are_nans(element: Element, bytes: &[u8]) -> impl Iterator<Item = bool> + '_ {
    let one = |x: &[u8]| match x {
        [a, b] => u16::from_le_bytes([*a, *b]) & 0x7FFF > 0x7F80,
        [a, b, c, d] => f32::from_le_bytes([*a, *b, *c, *d]).is_nan(),
        other => panic!("a number of {} bytes", other.len()),
    };
    bytes.chunks(element.bytes() as usize).map(one)
}

/// Whether an entry of a result has a NaN in it.
fn has_nan(element: Element, bytes: &[u8]) -> bool {
    matches!(element, Element::U16 | Element::U32) && are_nans(element, bytes).any(|nan| nan)
}

/// `long` bytes of NaNs in a store of `element`: the bits of bf16, or of f32, whose upper half is
/// that of bf16.
fn nans(element: Element, long: usize) -> Arc<Vec<u8>> {
    let nan: &[u8] = match element {
        Element::U16 => &[0xC0, 0x7F],
        Element::U32 => &[0, 0, 0xC0, 0x7F],
        other => panic!("a store of {other:?}"),
    };
    Arc::new(nan.iter().copied().cycle().take(long).collect())
}

/// A weight of two dimensions as a chip has it.
#[derive(Clone, Debug)]
pub struct HeldWeight {
    /// The chip.
    pub chip: usize,
    /// Its dimensions there.
    pub dims: Vec<u64>,
    /// Its bytes, read back from the chip and not taken from what was sent.
    pub bytes: Vec<u8>,
}

/// A pool of a layer as a chip had it when the session let go of it.
#[derive(Clone, Debug)]
pub struct HeldPool {
    /// The chip.
    pub chip: usize,
    /// Its numbers, 16 bits each.
    pub numbers: Vec<u16>,
}

/// What the programs gave, on chips whose programs ask for a look at it
/// (`Programs::sick_word`).
#[derive(Clone, Debug, Default)]
pub struct SeenResults {
    /// For each run that gives tokens, those of each chip.
    pub tokens: Vec<Vec<Vec<i64>>>,
    /// How many entries of all results of all runs, one chip at a time, are bit for bit those of
    /// the twin (`Twin`), with no NaN in them: a row, a position of a page or a whole state.
    pub same: usize,
    /// How many are others than the twin's, where the tables of the steps say that a sick request
    /// has the row, the position or the state (`MaySick`).
    pub sick: usize,
    /// Where one is another than the twin's anywhere else, and whose row that is.
    pub unlike: Vec<String>,
    /// Where one is another than the twin's in a program that runs before those with the tables
    /// that say whose the rows of its step are. Once they come, each is counted above.
    pub unowned: Vec<String>,
    /// How many of `sick` were told so, and by nothing before: neither the sick word nor an earlier
    /// step named them.
    pub told_later: usize,
    /// How many places of a sick state another request took, starting from zeros or from a state
    /// that is well.
    pub taken_again: usize,
    /// For each result of a run that gives a list of i32 for each row, such as the experts of a
    /// row: how long a row's list is, and the numbers of each chip.
    pub lists: Vec<(usize, Vec<Vec<i32>>)>,
}

/// The rows of a step, as its tables on chip 0 say them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepSeen {
    /// The rows that its programs are made for.
    pub size: usize,
    /// Of each request with rows in it: how many, and how long the request is behind them.
    pub requests: Vec<(usize, usize)>,
    /// The rows that took their token from the picks of the step before, on the chips. `None`: its
    /// programs take every token from the host.
    pub fed: Option<usize>,
    /// The last place among those picks that such a row took.
    pub fed_from: Option<usize>,
    /// For how many requests its programs have page lists.
    pub lists: Option<usize>,
    /// The picks that chip 0 keeps behind it, if the programs ask for a look at them
    /// (`Programs::looks_at_picks`).
    pub picks: Vec<i64>,
    /// The name of its last program so far, which has the head once the step is whole.
    pub last: String,
}

/// The state that a step left for a request that read words of its prompt there, on chips whose
/// programs ask for a look at it (`Programs::looks_at_states`).
#[derive(Clone, Debug, PartialEq)]
pub struct StateSeen {
    /// All words that the request has read, this step's last. A word that it took on the chips is
    /// none of the host's, and is -1.
    pub words: Vec<i64>,
    /// How many of them it read in this step.
    pub rows: usize,
    /// The words behind which its unit had a state before, of whatever request.
    pub before: Vec<i64>,
    /// The unit whose state it went on from, if it did from any, and the one that it left its own
    /// in.
    pub units: (Option<i64>, i64),
    /// The numbers of its unit in each store of states, each chip's one behind the other, with the
    /// type that the store has: `U16` the inputs that a recurrent layer keeps, `U32` its memory.
    pub numbers: Vec<(Element, Vec<f32>)>,
}

/// What the chips said, for whoever holds a copy.
#[derive(Clone, Debug, Default)]
pub struct ChipLog(
    Arc<Mutex<Vec<String>>>,
    Arc<AtomicU64>,
    Arc<Mutex<BTreeMap<String, u64>>>,
    Arc<Mutex<Vec<HeldWeight>>>,
    Arc<Mutex<SeenResults>>,
    Arc<AtomicU64>,
    Arc<Mutex<Vec<StepSeen>>>,
    Arc<(Mutex<Hold>, Condvar)>,
    PoolsHeld,
    Arc<Mutex<Vec<StateSeen>>>,
    Arc<Mutex<Vec<String>>>,
);

/// Whether a step is as somebody wants it.
type Wanted = Box<dyn Fn(&StepSeen) -> bool + Send>;

/// What holds the chips, each hold by its number.
#[derive(Default)]
struct Hold {
    /// How many there were.
    all: u64,
    /// The one that holds them now: they begin no run.
    by: Option<u64>,
    /// Those that hold behind the first step that is as they say.
    behind: Vec<(u64, Wanted)>,
    /// The one whose step has come: it holds them where the next step begins.
    came: Option<u64>,
    /// A run waits.
    waits: bool,
}

impl std::fmt::Debug for Hold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Hold {{ by: {:?}, waits: {} }}", self.by, self.waits)
    }
}

/// **The chips hold**: no run begins until this is dropped. The server makes no step meanwhile and
/// lets nobody in, and its frontend goes on.
pub struct Held {
    chips: ChipLog,
    number: u64,
}

impl Held {
    /// Whether a run waits by this hold, so that nothing goes on.
    #[must_use]
    pub fn waits(&self) -> bool {
        let hold = self.chips.hold();
        hold.waits && hold.by == Some(self.number)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut hold = self.chips.hold();
        hold.behind.retain(|(number, _)| *number != self.number);
        if hold.came == Some(self.number) {
            hold.came = None;
        }
        if hold.by == Some(self.number) {
            (hold.by, hold.waits) = (None, false);
            self.chips.7 .1.notify_all();
        }
    }
}

/// The longest that a run is held. The server ends its process after 60 s in one call.
const HELD: Duration = Duration::from_secs(45);

/// The pools that were let go, in that order.
type PoolsHeld = Arc<Mutex<Vec<HeldPool>>>;

impl ChipLog {
    /// All of it, in order.
    #[must_use]
    pub fn all(&self) -> Vec<String> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// How many pools had their zeros replaced, one chip at a time.
    #[must_use]
    pub fn unwritten(&self) -> u64 {
        self.1.load(Ordering::Relaxed)
    }

    /// How many runs the program of each name had.
    #[must_use]
    pub fn runs(&self) -> BTreeMap<String, u64> {
        self.2
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The name of each run's program, in the order in which the runs came.
    #[must_use]
    pub fn order(&self) -> Vec<String> {
        self.10
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// How many results were compared over all chips, as copies of one value, and were the same.
    #[must_use]
    pub fn compared(&self) -> u64 {
        self.5.load(Ordering::Relaxed)
    }

    /// The weights of two dimensions, in the order in which they came to the chips.
    #[must_use]
    pub fn weights(&self) -> Vec<HeldWeight> {
        self.3
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The pools as they were when the session let go of them, in that order.
    #[must_use]
    pub fn pools(&self) -> Vec<HeldPool> {
        let all = self.8.lock().unwrap_or_else(PoisonError::into_inner);
        all.clone()
    }

    /// What the programs gave, if their results are looked at. A step that is under way is waited
    /// for until its tables say whose each row is. If they do not, a row is nobody's who may have
    /// another one.
    #[must_use]
    pub fn seen(&self) -> SeenResults {
        let began = Instant::now();
        loop {
            let seen = self.4.lock().unwrap_or_else(PoisonError::into_inner);
            let mut seen = seen.clone();
            if seen.unowned.is_empty() || began.elapsed() > HELD {
                seen.unlike.append(&mut seen.unowned);
                return seen;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    fn hold(&self) -> MutexGuard<'_, Hold> {
        self.7 .0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn new_hold(&self, of: impl FnOnce(&mut Hold, u64)) -> Held {
        let mut hold = self.hold();
        hold.all += 1;
        let number = hold.all;
        of(&mut hold, number);
        drop(hold);
        let chips = self.clone();
        Held { chips, number }
    }

    /// Holds the chips from now on: the run that comes next waits.
    ///
    /// # Panics
    /// They are held.
    #[must_use]
    pub fn held(&self) -> Held {
        self.new_hold(|hold, number| {
            assert!(hold.by.is_none(), "the chips are held");
            hold.by = Some(number);
        })
    }

    /// Holds them behind the first step from now on that is as `wanted` says: the first run of the
    /// next step waits. The server says how many requests run once it has made a step, so by then
    /// its count has those of the step that was wanted.
    #[must_use]
    pub fn held_behind(&self, wanted: impl Fn(&StepSeen) -> bool + Send + 'static) -> Held {
        self.new_hold(|hold, number| hold.behind.push((number, Box::new(wanted))))
    }

    /// A run is about to begin, the first of a step if `step` says so: waits as long as the chips
    /// are held. It is in no list yet.
    fn begins(&self, step: bool) {
        let mut hold = self.hold();
        if step && hold.by.is_none() {
            hold.by = hold.came.take();
        }
        hold.waits = hold.by.is_some();
        let on = |h: &mut Hold| h.by.is_some();
        let _go_on = self.7 .1.wait_timeout_while(hold, HELD, on);
    }

    /// The tables of the last step are known: the next one is held if such a step was wanted.
    fn known(&self) {
        let Some(last) = self.steps().pop() else {
            return;
        };
        let mut hold = self.hold();
        let is = |(_, wanted): &(u64, Wanted)| wanted(&last);
        if let Some(at) = hold.behind.iter().position(is) {
            hold.came = Some(hold.behind.remove(at).0);
        }
    }

    /// The states, in the order of the steps, if they are looked at.
    #[must_use]
    pub fn states(&self) -> Vec<StateSeen> {
        self.9
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The steps, in their order.
    #[must_use]
    pub fn steps(&self) -> Vec<StepSeen> {
        self.6
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn add(&self, line: String) {
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        all.push(line);
    }
}

/// **Chips beside the others that get every call that those get, without the planted fault.** So
/// each step has the same rows at the same places, and what differs behind it comes of the fault
/// alone. A server of its own would not do: its steps have a request's rows at other places, and
/// the memory of a recurrent layer is rounded by them.
pub(crate) struct Twin {
    chips: Simulated,
    may: MaySick,
    /// The tables of a step that the program of each name takes.
    tables: TablesOf,
    /// The twin of each array, by the number of the first.
    arrays: BTreeMap<u64, ChipArray>,
    /// The programs by their names.
    programs: BTreeMap<String, <Simulated as ProgramDriver>::Program>,
}

/// The tables of a step that the program of this name takes, and which of a chip's arguments each
/// is.
pub(crate) type TablesOf = fn(&str) -> Vec<(&'static str, usize)>;

/// **What a sick request may leave other than it would be, told by the tables of the steps alone
/// and by no number that the chips made**: its rows from the sick word on, their positions in the
/// pool, and the unit of its state, until another request writes there. A request that goes on from
/// one of these is sick from its first row.
#[derive(Default)]
struct MaySick {
    word: i64,
    /// The positions of a page.
    page: i64,
    /// The tables of this step so far, each with the length of its last dimension.
    tables: BTreeMap<&'static str, (Vec<i64>, usize)>,
    rows: BTreeSet<usize>,
    positions: BTreeSet<i64>,
    units: BTreeSet<i64>,
    /// The entries of the array of picks that a sick row wrote last. A step writes the first ones,
    /// as many as it picks, and the others stay as an earlier step left them.
    picks: BTreeSet<usize>,
    /// The words that were picked last, as chip 0 keeps them: a row that is fed takes one of these,
    /// and the host's table does not have its word.
    words: Vec<i64>,
    /// What is another one in this step before its tables say whose the rows are.
    unowned: Vec<Open>,
    /// How many of those were a sick request's, and where the others are.
    owned: (usize, Vec<String>),
    /// How many of a sick request's were known neither by the sick word nor by an earlier step.
    told_later: usize,
    /// The positions and units before this step.
    before: (BTreeSet<i64>, BTreeSet<i64>),
    taken_again: usize,
}

/// What outlives a step, by its number: a position of the pool of pages, or a unit with a state.
#[derive(Clone, Copy, Debug)]
enum Place {
    Position(i64),
    Unit(i64),
}

/// An entry of a result that is another one than the twin's, before the tables of its step came.
#[derive(Clone, Debug)]
struct Open {
    /// Where it is.
    at: String,
    /// Its row in the step.
    row: Option<usize>,
    /// What of a store it is, if it is that.
    place: Option<Place>,
    /// The sick word or an earlier step says already that it may be another one.
    known: bool,
}

impl MaySick {
    /// Takes in the tables of a program that runs next. The one with the tokens begins a step.
    fn learn(&mut self, tables: Vec<(&'static str, (Vec<i64>, usize))>) {
        if tables.iter().any(|t| t.0 == "tok") {
            self.taken_again += self.before.1.difference(&self.units).count();
            self.before = (self.positions.clone(), self.units.clone());
            self.tables.clear();
            let nobodys = self.unowned.drain(..).map(|open| open.at);
            self.owned.1.extend(nobodys);
        }
        self.tables.extend(tables);
        let none = (vec![], 1);
        let of = |name| self.tables.get(name).unwrap_or(&none);
        let at = |name, i: usize| of(name).0.get(i).copied();
        let (tokens, starts) = (&of("tok").0, &of("starts").0);
        let fed = |t: usize| at("fed", t).is_some_and(|fed| fed != 0);
        let is_word = |t: &usize| {
            if fed(*t) {
                let from = at("src", *t).and_then(|place| usize::try_from(place).ok());
                from.and_then(|place| self.words.get(place)) == Some(&self.word)
            } else {
                tokens[*t] == self.word
            }
        };
        let mut rows: BTreeSet<usize> = (0..tokens.len()).filter(is_word).collect();
        (self.positions, self.units) = self.before.clone();
        for (r, own) in starts.windows(2).enumerate() {
            let own = own[0] as usize..own[1] as usize;
            if own.is_empty() {
                continue;
            }
            let state = at("has", r) == Some(1)
                && at("from", r).is_some_and(|unit| self.before.1.contains(&unit));
            let (table, wide) = of("table");
            let kept = at("lens", r).map_or(0, |n| n - own.len() as i64);
            let pages = (0..kept).any(|p| {
                let page = table.get(r * wide + (p / self.page) as usize);
                page.is_some_and(|page| self.before.0.contains(&(page * self.page + p % self.page)))
            });
            let first = if state || pages {
                Some(own.start)
            } else {
                own.clone().find(|t| rows.contains(t))
            };
            if let Some(first) = first {
                rows.extend(first..own.end);
            }
            if let Some(unit) = at("to", r) {
                if first.is_some() {
                    self.units.insert(unit);
                } else {
                    self.units.remove(&unit);
                }
            }
        }
        // A row stores in a page that its own request has, and no other request of the step. If it
        // does not, what it leaves there is another's, and is no sick request's.
        let listed = |r: usize| {
            let (table, wide) = of("table");
            let long = at("lens", r).unwrap_or(0);
            let pages = usize::try_from((long + self.page - 1) / self.page).unwrap_or(0);
            table.get(r * wide..r * wide + pages).unwrap_or(&[])
        };
        let live: Vec<usize> = (0..starts.len().saturating_sub(1))
            .filter(|r| starts[*r] < starts[*r + 1])
            .collect();
        let is_own = |t: usize, position: i64| {
            let page = position / self.page;
            let has: Vec<usize> = live
                .iter()
                .copied()
                .filter(|r| listed(*r).contains(&page))
                .collect();
            has.len() == 1 && (starts[has[0]]..starts[has[0] + 1]).contains(&(t as i64))
        };
        for (t, position) in of("slots").0.iter().enumerate() {
            if rows.contains(&t) && (!self.knows_pages() || is_own(t, *position)) {
                self.positions.insert(*position);
            } else {
                self.positions.remove(position);
            }
        }
        self.rows = rows;
        if self.knows_owners() {
            self.judge();
        }
    }

    /// Whether the tables of this step so far say whose each row is, and what its request goes on
    /// from.
    fn knows_owners(&self) -> bool {
        let has = |name| self.tables.contains_key(name);
        has("starts") && has("lens") && (has("table") || has("from"))
    }

    /// Whether they say which pages each request has. Before that no place is judged.
    fn knows_pages(&self) -> bool {
        self.knows_owners() && self.tables.contains_key("table")
    }

    /// Whether they say whose an entry of a store is, or a row if it is of none.
    fn knows_owner(&self, place: Option<Place>) -> bool {
        match place {
            Some(Place::Position(_)) => self.knows_pages(),
            _ => self.knows_owners(),
        }
    }

    /// Counts what was open until the tables came by whose row it is. **A row that is fed what a
    /// sick row picked is a sick request's by the pages or the state that this one goes on from.**
    /// Beside those are the rows whose own word is the sick one, a fed one among them, and the rows
    /// of their request behind them. Nothing else that is said of a pick makes a row sick.
    fn judge(&mut self) {
        let mut told = BTreeSet::new();
        let all = std::mem::take(&mut self.unowned).into_iter();
        let (now, later): (Vec<_>, Vec<_>) = all.partition(|open| self.knows_owner(open.place));
        self.unowned = later;
        for open in now {
            let (whose, row) = (self.whose_entry(&open), open.row);
            // A place in the pool is the sick one's by the page that it is in, not by who wrote it.
            let own = match open.place {
                Some(Place::Position(place)) => self.positions.contains(&place),
                // A state is the sick one's by the unit, also where an earlier step left it and
                // nobody has taken the unit since.
                Some(Place::Unit(unit)) => self.units.contains(&unit),
                None => row.is_some_and(|t| self.rows.contains(&t)),
            };
            if own {
                self.owned.0 += 1;
                self.told_later += usize::from(!open.known);
                let before = if open.known { "as was known: " } else { "" };
                told.insert(format!("{before}{whose}"));
            } else {
                self.owned.1.push(format!("{}; {whose}", open.at));
            }
        }
        for whose in told {
            println!("known behind its program: {whose}");
        }
    }

    /// What was counted since this was asked last: how many are a sick request's, and where the
    /// others are. **What another one is found in while the tables are known is judged by
    /// [`Self::has`] alone**, so it is of the others.
    fn counted(&mut self) -> (usize, Vec<String>) {
        let all = std::mem::take(&mut self.unowned).into_iter();
        let (now, later): (Vec<_>, Vec<_>) = all.partition(|open| self.knows_owner(open.place));
        self.unowned = later;
        for open in now {
            let whose = self.whose_entry(&open);
            self.owned.1.push(format!("{}; {whose}", open.at));
        }
        std::mem::take(&mut self.owned)
    }

    /// Row `t` as the tables of this step have it: its place in its request, and its token, or the
    /// pick that it is fed.
    fn row(&self, t: usize) -> String {
        let at = |name: &str, i: usize| {
            let table = self.tables.get(name)?;
            table.0.get(i).copied()
        };
        let place = at("pos", t).unwrap_or(-1);
        let token = match (at("fed", t), at("src", t)) {
            (Some(1..), Some(from)) => {
                let word = usize::try_from(from).ok();
                let word = word.and_then(|from| self.words.get(from).copied());
                let sick = usize::try_from(from).is_ok_and(|from| self.picks.contains(&from));
                let of = if sick { "a sick row's" } else { "a well row's" };
                format!(
                    "fed on the chips from pick {from}, which is {of} and has the word {word:?}"
                )
            }
            _ => format!("with the host's token {:?}", at("tok", t)),
        };
        format!("row {t} at place {place} of its request, {token}")
    }

    /// The row whose numbers entry `n` of a result has: of `store`, of a program that picks rows,
    /// or of one that does not. `None`: no row of this step.
    fn row_of(&self, store: Option<&KeptStore>, picks: bool, n: usize) -> Option<usize> {
        let of = |name| self.tables.get(name).map(|t: &(Vec<i64>, usize)| &t.0);
        match store {
            Some(s) if s.first_is_nobodys => None,
            Some(_) => of("slots")?.iter().position(|slot| *slot == n as i64),
            None if picks => usize::try_from(*of("pick_rows")?.get(n)?).ok(),
            None => Some(n),
        }
    }

    /// Row `t`, and whose it is by the tables of this step.
    fn whose(&self, t: usize) -> String {
        let of = |name: &str| self.tables.get(name).map_or(&[][..], |t| &t.0);
        let has = |own: &[i64]| (own[0]..own[1]).contains(&(t as i64));
        let row = self.row(t);
        let Some(r) = of("starts").windows(2).position(has) else {
            return format!("{row}, is nobody's");
        };
        let long = of("lens").get(r).copied().unwrap_or(-1);
        let last = of("starts")[r + 1] == t as i64 + 1;
        let a = if last { "the last row" } else { "a row" };
        let is = if self.rows.contains(&t) {
            "sick"
        } else {
            "well"
        };
        format!("{row}, is {a} of request {r}, which is {long} long and {is} up to there")
    }

    /// Whose the page is that place `place` of the pool is in, by the lists of this step.
    fn whose_page(&self, place: i64) -> String {
        let of = |name: &str| self.tables.get(name).map_or((&[][..], 1), |t| (&t.0, t.1));
        let ((starts, _), (table, wide)) = (of("starts"), of("table"));
        let page = place / self.page;
        let has = |r: &usize| {
            let long = of("lens").0.get(*r).copied().unwrap_or(0);
            let pages = usize::try_from((long + self.page - 1) / self.page).unwrap_or(0);
            let own = table.get(r * wide..r * wide + pages);
            starts[*r] < starts[*r + 1] && own.is_some_and(|own| own.contains(&page))
        };
        let is = |r: usize| {
            let first = usize::try_from(starts[r]).unwrap_or(0);
            let own = first..usize::try_from(starts[r + 1]).unwrap_or(0);
            let sick = own.into_iter().any(|t| self.rows.contains(&t));
            format!(
                "request {r}, which is {}",
                if sick { "sick" } else { "well" }
            )
        };
        let all: Vec<_> = (0..starts.len().saturating_sub(1))
            .filter(has)
            .map(is)
            .collect();
        if all.is_empty() {
            return format!("page {page} is in no list of the step");
        }
        format!("page {page} is in the list of {}", all.join(" and of "))
    }

    /// Whose the state in unit `unit` is, by the tables of this step.
    fn whose_state(&self, unit: i64) -> String {
        let of = |name: &str| self.tables.get(name).map_or(&[][..], |t| &t.0);
        let starts = of("starts");
        let live = |r: &usize| {
            starts
                .get(*r)
                .zip(starts.get(r + 1))
                .is_some_and(|(a, b)| a < b)
        };
        let is = if self.units.contains(&unit) {
            "sick"
        } else {
            "well"
        };
        let writes = (0..of("to").len()).find(|r| live(r) && of("to")[*r] == unit);
        let had = (0..of("from").len()).find(|r| live(r) && of("from")[*r] == unit);
        match (writes, had) {
            (Some(r), _) => format!("unit {unit} gets the state of request {r}, which is {is}"),
            (None, Some(r)) => {
                format!("unit {unit} has the state that request {r} goes on from, which is {is}")
            }
            (None, None) if self.before.1.contains(&unit) => {
                format!("unit {unit} is no request's of this step, and an earlier one left it sick")
            }
            (None, None) => format!("unit {unit} is no request's of this step"),
        }
    }

    /// Whose an open entry is.
    fn whose_entry(&self, open: &Open) -> String {
        let row = open.row.map(|t| self.whose(t));
        let page = open.place.map(|place| match place {
            Place::Position(place) => self.whose_page(place),
            Place::Unit(unit) => self.whose_state(unit),
        });
        let both: Vec<String> = page.into_iter().chain(row).collect();
        both.join(", and ")
    }

    /// Takes in that the program with the tables of this step picks words: of the rows that its
    /// table names, or of each row.
    fn picked(&mut self, picks: bool) {
        let named = self.tables.get("pick_rows").filter(|_| picks);
        let rows: Vec<usize> = match (named, self.tables.get("tok")) {
            (Some(named), _) => named.0.iter().map(|row| *row as usize).collect(),
            (None, Some(tokens)) => (0..tokens.0.len()).collect(),
            (None, None) => vec![],
        };
        for (n, row) in rows.into_iter().enumerate() {
            if self.rows.contains(&row) {
                self.picks.insert(n);
            } else {
                self.picks.remove(&n);
            }
        }
    }

    /// Whether entry `n` of a result of the type `of` may be another one: of `store`, or of a
    /// program that picks rows or does not.
    fn has(&self, of: &ArrayType, store: Option<&KeptStore>, picks: bool, n: usize) -> bool {
        match store {
            Some(s) if s.first_is_nobodys => self.units.contains(&(n as i64)),
            Some(_) => self.positions.contains(&(n as i64)),
            // The experts of a row stand by the rows of the step, also where the last program picks
            // rows.
            None if of.element == Element::I64 && of.dims.len() == 1 => self.picks.contains(&n),
            None if picks && of.element != Element::I32 => {
                let row = self.tables["pick_rows"].0[n];
                self.rows.contains(&(row as usize))
            }
            None => self.rows.contains(&n),
        }
    }
}

/// The number of each argument's array, on each chip, and whether the program takes it for good.
type NumbersGiven = Vec<Vec<(u64, bool)>>;

impl Twin {
    /// The chips `chips`, beside others whose word `word` is sick.
    pub(crate) fn new(chips: Simulated, word: u32, tables: TablesOf, stores: &[KeptStore]) -> Self {
        let mut pools = stores.iter().filter(|s| !s.first_is_nobodys);
        Twin {
            chips,
            may: MaySick {
                word: i64::from(word),
                page: pools.next().map_or(1, |s| {
                    s.of.dims[1..s.entry_dims].iter().product::<u64>() as i64
                }),
                ..MaySick::default()
            },
            tables,
            arrays: BTreeMap::new(),
            programs: BTreeMap::new(),
        }
    }

    /// The same run on the twins of these arrays; what it makes are the twins of `made`.
    fn execute(
        &mut self,
        program: &str,
        given: &NumbersGiven,
        made: &[ChipArrays<ChipArray>],
    ) -> Result<(), String> {
        let mut taken = vec![];
        for (number, _) in given.iter().flatten().filter(|g| g.1) {
            taken.push(
                self.arrays
                    .remove(number)
                    .ok_or("an array without a twin")?,
            );
        }
        let (mut taken, arrays) = (taken.into_iter(), &self.arrays);
        let mut inputs = vec![];
        for own in given {
            let arguments = own.iter().map(|(number, donated)| {
                if *donated {
                    taken.next().map(ProgramArgument::Donated)
                } else {
                    arrays.get(number).map(ProgramArgument::Borrowed)
                }
            });
            let arguments: Option<Vec<_>> = arguments.collect();
            inputs.push(ChipArguments {
                arguments: arguments.ok_or("an array without a twin")?,
            });
        }
        let program = self.programs.get(program).ok_or("no such program")?;
        let run = self.chips.execute(program, inputs);
        let run = run.map_err(|e| match e {
            ExecuteError::Refused { why, .. } | ExecuteError::Uncertain(why) => why.message(),
        })?;
        while !self.chips.ready(&run.done).map_err(|e| e.message())? {}
        for (own, made) in run.outputs.into_iter().zip(made) {
            let numbers = made.arrays.iter().map(ChipArray::number);
            self.arrays.extend(numbers.zip(own.arrays));
        }
        Ok(())
    }
}

/// The bytes of `array`, waited for. An error is that of the run that was to make it.
fn bytes_of(chips: &mut Simulated, array: &ChipArray) -> Result<Vec<u8>, DriverError> {
    let (reading, done) = chips.read(array).map_err(DriverError::from)?;
    while !chips.ready(&done)? {}
    chips.bytes(reading)
}

/// The chips, with what they said.
pub struct LoggedChips {
    chips: Simulated,
    hand: TestHand,
    /// How many of their comparisons are written down.
    compared: u64,
    told: ChipLog,
    /// What outlives a step, on one chip.
    stores: Vec<KeptStore>,
    /// The names of the programs, by the SHA-256 of their files.
    name: ProgramNamed,
    /// What a planted fault puts in the place of an upload.
    sent: PutInPlace,
    /// The tables of a step that the program of each name takes.
    tables: TablesOf,
    /// The chips without the fault, if each run's results are to be compared with theirs.
    twin: Option<Twin>,
    /// Whether the picks that chip 0 keeps are read behind each run that gives them.
    looks_at_picks: bool,
    /// Whether the states of requests that read words of their prompt are.
    looks_at_states: bool,
    /// The words that the state of each unit has behind it, if they are.
    words: BTreeMap<usize, Vec<i64>>,
    /// The program that was run last, and how many were.
    last: (String, u64),
    /// How long that run took, with the looks at its operands and results.
    took: Duration,
    /// The chip of each pool that is on the chips, by its array's number.
    pools: BTreeMap<u64, usize>,
}

/// The name of the program whose file has this SHA-256.
pub(crate) type ProgramNamed = fn(&[u8; 32]) -> String;

/// What a chip gets in place of the bytes that are sent to it, if a fault is planted there.
pub(crate) type PutInPlace = fn(usize, &ArrayType, &[u8]) -> Option<Vec<u8>>;

/// A program and its name.
pub struct NamedProgram(<Simulated as ProgramDriver>::Program, String);

impl LoggedChips {
    /// `chips`, with pages and states of the types `stores` and programs of the names `name`,
    /// telling `told`.
    pub(crate) fn new(
        (chips, hand): (Simulated, TestHand),
        told: ChipLog,
        stores: Vec<KeptStore>,
        (name, sent, tables, twin, [looks_at_picks, looks_at_states]): (
            ProgramNamed,
            PutInPlace,
            TablesOf,
            Option<Twin>,
            [bool; 2],
        ),
    ) -> Self {
        LoggedChips {
            chips,
            hand,
            compared: 0,
            told,
            stores,
            name,
            sent,
            tables,
            twin,
            looks_at_picks,
            looks_at_states,
            words: BTreeMap::new(),
            last: (String::new(), 0),
            took: Duration::ZERO,
            pools: BTreeMap::new(),
        }
    }

    /// The store that an array of the type `of` is, if it is one.
    fn store(&self, of: &ArrayType) -> Option<&KeptStore> {
        self.stores.iter().find(|s| s.of == *of)
    }

    /// Writes down the step that `program` begins, or the requests of the one that is under way
    /// ([`StepSeen`]). The program that takes the tokens begins one.
    fn step_of(
        &mut self,
        program: &NamedProgram,
        inputs: &[ChipArguments<'_, <Self as ProgramDriver>::Array>],
    ) {
        let tables = (self.tables)(&program.1);
        let of = |name| tables.iter().find(|t| t.0 == name).map(|t| t.1);
        if let Some(at) = of("tok") {
            let size = self.chips.signature(&program.0).inputs[at].of.dims[0] as usize;
            let mut all = self.told.6.lock().unwrap_or_else(PoisonError::into_inner);
            all.push(StepSeen {
                size,
                ..StepSeen::default()
            });
        }
        let mut all = self.told.6.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(step) = all.last_mut() {
            step.last.clone_from(&program.1);
        }
        drop(all);
        let mut table = |at: usize| -> Vec<usize> {
            let ProgramArgument::Borrowed(array) = &inputs[0].arguments[at] else {
                panic!("{} takes a table for good", program.1);
            };
            let bytes = bytes_of(&mut self.chips, array);
            let bytes = bytes.unwrap_or_else(|e| panic!("a table of {}: {e}", program.1));
            let one = |x: &[u8]| i32::from_le_bytes(x.try_into().expect("4 bytes")) as usize;
            bytes.chunks(4).map(one).collect()
        };
        if let Some(at) = of("fed") {
            let is_fed = table(at);
            let from = of("src").map_or(vec![], &mut table);
            let from = is_fed.iter().zip(from).filter(|(has, _)| **has != 0);
            let from = from.map(|(_, place)| place).max();
            let fed = is_fed.into_iter().filter(|has| *has != 0).count();
            let mut all = self.told.6.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(step) = all.last_mut() {
                step.fed = Some(fed);
                step.fed_from = from;
            }
        }
        let (Some(lens), Some(starts)) = (of("lens"), of("starts")) else {
            return;
        };
        let begun = |s: &StepSeen| s.requests.is_empty();
        if !self.told.steps().last().is_some_and(begun) {
            return;
        }
        let (lens, starts) = (table(lens), table(starts));
        let lists = starts.len() - 1;
        let own = starts.windows(2).map(|w| w[1] - w[0]).zip(lens);
        let requests = own.filter(|(rows, _)| *rows > 0).collect();
        let mut all = self.told.6.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(step) = all.last_mut() {
            step.requests = requests;
            step.lists = Some(lists);
        }
        drop(all);
        self.told.known();
    }

    /// With `CORAL_SIM_NANS` set: writes down the lists of i32 that an attention or a recurrent
    /// step is given on chip 0. The last entry of its first rows is the number of the step's live
    /// rows.
    fn tables_of(
        &mut self,
        program: &NamedProgram,
        inputs: &[ChipArguments<'_, <Self as ProgramDriver>::Array>],
    ) {
        let of_requests = ["attend_", "recurrent_"]
            .iter()
            .any(|n| program.1.starts_with(n));
        if std::env::var_os("CORAL_SIM_NANS").is_none() || !of_requests {
            return;
        }
        for (at, argument) in inputs[0].arguments.iter().enumerate() {
            let array = match argument {
                ProgramArgument::Borrowed(array) => *array,
                ProgramArgument::Donated(_) => continue,
            };
            let of = &self.chips.signature(&program.0).inputs[at].of;
            if of.element != Element::I32 || of.dims.len() != 1 {
                continue;
            }
            let begun = self.chips.read(array).map_err(DriverError::from);
            let read = begun.and_then(|(reading, done)| {
                while let Ok(false) = self.chips.ready(&done) {}
                self.chips.bytes(reading)
            });
            let numbers = |b: Vec<u8>| -> Vec<i32> {
                let one = |x: &[u8]| x.try_into().map_or(-1, i32::from_le_bytes);
                b.chunks(4).map(one).collect()
            };
            let n = self.last.1;
            self.told.add(format!(
                "tables: run {n} ({}), argument {at}: {:?}",
                program.1,
                read.map(numbers)
            ));
        }
    }

    /// With `CORAL_SIM_NANS` set: writes down which rows of which result of chip 0 have a NaN, for
    /// whoever looks for where one came from. What outlives a step is left out, whose unwritten
    /// numbers are NaNs.
    ///
    /// Every run is waited for, so a run with it says nothing of steps in flight.
    fn looked_through(
        &mut self,
        program: &NamedProgram,
        r: Executed<<Self as ProgramDriver>::Array, <Self as ProgramDriver>::Event>,
    ) -> Executed<<Self as ProgramDriver>::Array, <Self as ProgramDriver>::Event> {
        let Ok(run) = r else { return r };
        if std::env::var_os("CORAL_SIM_NANS").is_none() {
            return Ok(run);
        }
        while let Ok(false) = self.chips.ready(&run.done) {}
        let gives = self.chips.signature(&program.0).outputs.clone();
        for (at, (array, of)) in run.outputs[0].arrays.iter().zip(gives).enumerate() {
            let rows = of.dims.first().copied().unwrap_or(1) as usize;
            if self.store(&of).is_some() || !matches!(of.element, Element::U16 | Element::U32) {
                continue;
            }
            let begun = self.chips.read(array).map_err(DriverError::from);
            let read = begun.and_then(|(reading, done)| {
                while let Ok(false) = self.chips.ready(&done) {}
                self.chips.bytes(reading)
            });
            let bytes = match read {
                Ok(bytes) => bytes,
                Err(e) => {
                    self.told.add(format!("a look at {}: {e}", program.1));
                    continue;
                }
            };
            let number = |x: &[u8]| match x {
                [a, b] => f32::from_bits(u32::from(u16::from_le_bytes([*a, *b])) << 16),
                [a, b, c, d] => f32::from_le_bytes([*a, *b, *c, *d]),
                _ => 0.0,
            };
            let row = |r: &[u8]| {
                r.chunks(of.element.bytes() as usize)
                    .any(|x| number(x).is_nan())
            };
            let sick: Vec<usize> = (bytes.chunks(bytes.len() / rows).enumerate())
                .filter_map(|(n, r)| row(r).then_some(n))
                .collect();
            if !sick.is_empty() {
                let n = self.last.1;
                self.told.add(format!(
                    "NaNs: run {n} ({}), result {at}, rows {sick:?}",
                    program.1
                ));
            }
        }
        Ok(run)
    }

    /// Holds all that a run gave, on every chip, against the same run of the twin, and writes down
    /// the tokens and the lists of i32. `given`: the numbers of its arguments. The run is waited
    /// for. Of one that fails its error alone is written down, and whoever waits for it hears the
    /// same.
    fn look_at(
        &mut self,
        program: &NamedProgram,
        given: &NumbersGiven,
        r: Executed<<Self as ProgramDriver>::Array, <Self as ProgramDriver>::Event>,
    ) -> Executed<<Self as ProgramDriver>::Array, <Self as ProgramDriver>::Event> {
        let Ok(run) = r else { return r };
        if self.twin.is_none() {
            return Ok(run);
        }
        let over = loop {
            match self.chips.ready(&run.done) {
                Ok(false) => {}
                Ok(true) => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        if self.heard("a look at a run", over).is_err() {
            return Ok(run);
        }
        let (chips, Some(twin)) = (&mut self.chips, &mut self.twin) else {
            return Ok(run);
        };
        let name = &program.1;
        let same_run = twin.execute(name, given, &run.outputs);
        same_run.unwrap_or_else(|e| panic!("the twin of {name}: {e}"));
        let gives = chips.signature(&program.0).outputs.clone();
        let tables = (twin.tables)(name);
        let picks = tables.iter().any(|t| t.0 == "pick_rows");
        let tables = tables.into_iter().map(|(of, at)| {
            let array = &twin.arrays[&given[0][at].0];
            let long = &chips.signature(&program.0).inputs[at].of;
            let bytes = bytes_of(&mut twin.chips, array);
            let bytes = bytes.unwrap_or_else(|e| panic!("a table of {name}: {e}"));
            let one = |x: &[u8]| match x {
                [a, b, c, d] => i64::from(i32::from_le_bytes([*a, *b, *c, *d])),
                x => i64::from_le_bytes(x.try_into().expect("8 bytes")),
            };
            let numbers = bytes.chunks(long.element.bytes() as usize).map(one);
            let last = long.dims.last().map_or(1, |n| *n as usize);
            (of, (numbers.collect(), last))
        });
        let tables = tables.collect();
        twin.may.learn(tables);
        if gives
            .iter()
            .any(|of| of.element == Element::I64 && of.dims.len() == 1)
        {
            twin.may.picked(picks);
        }
        let mut seen = SeenResults::default();
        for (at, of) in gives.iter().enumerate() {
            let store = self.stores.iter().find(|s| s.of == *of);
            // What a pool has at a position, a state or a row is one entry.
            let from = store.map_or(1, |s| s.entry_dims);
            let long = of.dims[from..].iter().product::<u64>() * of.element.bytes();
            let entries = |x: &[u8]| -> Vec<Vec<u8>> {
                x.chunks(long as usize).map(<[u8]>::to_vec).collect()
            };
            let (mut tokens, mut lists) = (vec![], vec![]);
            for (chip, own) in run.outputs.iter().enumerate() {
                let array = &own.arrays[at];
                let other = &twin.arrays[&array.number()];
                let read = [bytes_of(chips, array), bytes_of(&mut twin.chips, other)];
                let [read, other] =
                    read.map(|r| r.unwrap_or_else(|e| panic!("a look at {name}: {e}")));
                let read = entries(&read);
                // The tables count the positions through the parts of all chips.
                let before = store.map_or(0, |s| usize::from(s.dealt) * chip * read.len());
                for (n, (x, y)) in read.iter().zip(entries(&other)).enumerate() {
                    let n = before + n;
                    if *x != y {
                        let known = twin.may.has(of, store, picks, n);
                        let place = store.map(|s| match s.first_is_nobodys {
                            true => Place::Unit(n as i64),
                            false => Place::Position(n as i64),
                        });
                        if known && twin.may.knows_owner(place) {
                            seen.sick += 1;
                        } else {
                            let row = twin.may.row_of(store, picks, n);
                            let at = format!(
                                "run {} ({name}), result {at}, chip {chip}, entry {n}: {x:?}, and {y:?}",
                                self.last.1
                            );
                            twin.may.unowned.push(Open {
                                at,
                                row,
                                place,
                                known,
                            });
                        }
                    } else if !has_nan(of.element, x) {
                        // What has a NaN on both nobody has written.
                        seen.same += 1;
                    }
                }
                match (of.element, of.dims.len()) {
                    (Element::I64, 1) => {
                        let one =
                            |x: &Vec<u8>| i64::from_le_bytes(x[..].try_into().expect("8 bytes"));
                        tokens.push(read.iter().map(one).collect());
                    }
                    (Element::I32, 2) => {
                        let one = |x: &[u8]| i32::from_le_bytes(x.try_into().expect("4 bytes"));
                        lists.push(read.concat().chunks(4).map(one).collect());
                    }
                    _ => {}
                }
            }
            if let Some(words) = tokens.first() {
                twin.may.words.clone_from(words);
            }
            if !tokens.is_empty() {
                seen.tokens.push(tokens);
            }
            if !lists.is_empty() {
                seen.lists.push((of.dims[1] as usize, lists));
            }
        }
        let (sick, unlike) = twin.may.counted();
        let mut told = self.told.4.lock().unwrap_or_else(PoisonError::into_inner);
        told.tokens.extend(seen.tokens);
        told.lists.extend(seen.lists);
        told.unlike.extend(unlike);
        let open = twin.may.unowned.iter().map(|open| open.at.clone());
        told.unowned = open.collect();
        told.same += seen.same;
        told.sick += seen.sick + sick;
        told.told_later = twin.may.told_later;
        told.taken_again = twin.may.taken_again;
        drop(told);
        Ok(run)
    }

    /// Writes down the picks that a run leaves on chip 0, if they are asked for. The run is waited
    /// for; of one that fails nothing is written down, and whoever waits for it hears it.
    fn read_picks(
        &mut self,
        program: &NamedProgram,
        r: &Executed<<Self as ProgramDriver>::Array, <Self as ProgramDriver>::Event>,
    ) {
        let (true, Ok(run)) = (self.looks_at_picks, r) else {
            return;
        };
        let gives = &self.chips.signature(&program.0).outputs;
        let is_picks = |of: &ArrayType| of.element == Element::I64 && of.dims.len() == 1;
        let Some(at) = gives.iter().position(is_picks) else {
            return;
        };
        let bytes = bytes_of(&mut self.chips, &run.outputs[0].arrays[at]);
        if let Ok(bytes) = bytes {
            let one = |x: &[u8]| i64::from_le_bytes(x.try_into().expect("8 bytes"));
            let mut all = self.told.6.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(step) = all.last_mut() {
                step.picks = bytes.chunks(8).map(one).collect();
            }
        }
    }

    /// The unit that each request of this step leaves its state in, and what is said of that state,
    /// but for its numbers; if states are looked at. A request is known by the unit that it goes on
    /// from. One that only answers is left out.
    fn states_asked(
        &mut self,
        program: &NamedProgram,
        inputs: &[ChipArguments<'_, <Self as ProgramDriver>::Array>],
    ) -> Vec<(usize, StateSeen)> {
        let tables = (self.tables)(&program.1);
        let mut table = |name: &str| -> Option<Vec<i64>> {
            let at = tables.iter().find(|t| t.0 == name)?.1;
            let ProgramArgument::Borrowed(array) = &inputs[0].arguments[at] else {
                panic!("{} takes a table for good", program.1);
            };
            let bytes = bytes_of(&mut self.chips, array);
            let bytes = bytes.unwrap_or_else(|e| panic!("a table of {}: {e}", program.1));
            let one = |x: &[u8]| i64::from(i32::from_le_bytes(x.try_into().expect("4 bytes")));
            Some(bytes.chunks(4).map(one).collect())
        };
        if !self.looks_at_states {
            return vec![];
        }
        let all = ["tok", "fed", "starts", "from", "to", "has"].map(&mut table);
        let [Some(tok), Some(fed), Some(starts), Some(from), Some(to), Some(has)] = all else {
            return vec![];
        };
        let (mut asked, mut left) = (vec![], vec![]);
        for (r, own) in starts.windows(2).enumerate() {
            let own = own[0] as usize..own[1] as usize;
            if own.is_empty() {
                continue;
            }
            let earlier = self.words.get(&(from[r] as usize));
            let mut words = match earlier.filter(|_| has[r] != 0) {
                Some(words) => words.clone(),
                None => vec![],
            };
            words.extend(own.clone().map(|t| if fed[t] == 0 { tok[t] } else { -1 }));
            if fed[own.end - 1] == 0 {
                let rows = own.len();
                let before = self.words.get(&(to[r] as usize));
                let seen = StateSeen {
                    words: words.clone(),
                    rows,
                    before: before.cloned().unwrap_or_default(),
                    units: ((has[r] != 0).then_some(from[r]), to[r]),
                    numbers: vec![],
                };
                asked.push((to[r] as usize, seen));
            }
            left.push((to[r] as usize, words));
        }
        self.words.extend(left);
        asked
    }

    /// Writes down the states that were `asked` for behind the run that leaves them. The run is
    /// waited for; of one that fails nothing is written down, and whoever waits for it hears it.
    fn read_states(
        &mut self,
        program: &NamedProgram,
        asked: Vec<(usize, StateSeen)>,
        r: &Executed<<Self as ProgramDriver>::Array, <Self as ProgramDriver>::Event>,
    ) {
        let Ok(run) = r else { return };
        if asked.is_empty() {
            return;
        }
        let gives = &self.chips.signature(&program.0).outputs;
        let is = |of: &ArrayType| {
            self.stores
                .iter()
                .any(|s| s.first_is_nobodys && s.of == *of)
        };
        let kept: Vec<_> = gives.iter().enumerate().filter(|(_, of)| is(of)).collect();
        let kept: Vec<(usize, ArrayType)> =
            kept.into_iter().map(|(n, of)| (n, of.clone())).collect();
        let mut asked = asked;
        for (at, of) in kept {
            let long = (of.dims[1..].iter().product::<u64>() * of.element.bytes()) as usize;
            let mut numbers = vec![vec![]; asked.len()];
            for own in &run.outputs {
                let Ok(bytes) = bytes_of(&mut self.chips, &own.arrays[at]) else {
                    return;
                };
                for (out, (unit, _)) in numbers.iter_mut().zip(&asked) {
                    let state = &bytes[unit * long..(unit + 1) * long];
                    match of.element {
                        Element::U16 => out.extend(state.chunks(2).map(|x| {
                            let bits = u16::from_le_bytes(x.try_into().expect("2 bytes"));
                            f32::from_bits(u32::from(bits) << 16)
                        })),
                        _ => out.extend(
                            state
                                .chunks(4)
                                .map(|x| f32::from_le_bytes(x.try_into().expect("4 bytes"))),
                        ),
                    }
                }
            }
            for (numbers, (_, seen)) in numbers.into_iter().zip(&mut asked) {
                seen.numbers.push((of.element, numbers));
            }
        }
        let mut all = self.told.9.lock().unwrap_or_else(PoisonError::into_inner);
        all.extend(asked.into_iter().map(|(_, seen)| seen));
    }

    /// Keeps in mind which arrays are pools of 16-bit numbers: those of `made`, each on its chip,
    /// and no more those that a program took for good.
    fn pools_are(&mut self, taken: &NumbersGiven, made: Vec<(usize, u64)>) {
        let gone = taken.iter().flatten().filter(|t| t.1);
        for t in gone {
            self.pools.remove(&t.0);
        }
        self.pools
            .extend(made.into_iter().map(|(chip, number)| (number, chip)));
    }

    /// Whether an array of the type `of` is a pool of pages.
    fn is_pool(&self, of: &ArrayType) -> bool {
        self.store(of).is_some_and(|s| !s.first_is_nobodys) && of.element == Element::U16
    }

    /// Writes down what `chip` has in `array`, by a readback of its own.
    fn read_back(
        &mut self,
        chip: usize,
        of: &ArrayType,
        array: &<Self as ProgramDriver>::Array,
    ) -> Result<(), CopyNotDone> {
        let (reading, over) = self.chips.read(array)?;
        let waited = self.chips.wait(&over, Duration::from_secs(60));
        waited.map_err(CopyNotDone::Uncertain)?;
        let bytes = self.chips.bytes(reading).map_err(CopyNotDone::Uncertain)?;
        let mut all = self.told.3.lock().unwrap_or_else(PoisonError::into_inner);
        all.push(HeldWeight {
            chip,
            dims: of.dims.clone(),
            bytes,
        });
        Ok(())
    }

    fn heard<T>(&self, call: &str, r: Result<T, DriverError>) -> Result<T, DriverError> {
        if let Err(e) = &r {
            self.tell(call, e);
        }
        r
    }

    /// The same of a copy, whichever of its two errors it gave.
    fn heard_copy<T>(&self, call: &str, r: Result<T, CopyNotDone>) -> Result<T, CopyNotDone> {
        if let Err(e) = &r {
            self.tell(call, e.why());
        }
        r
    }

    fn tell(&self, call: &str, why: &DriverError) {
        let (name, n) = &self.last;
        self.told
            .add(format!("{call}, behind run {n} ({name}): {why}"));
    }
}

impl KeepsCalls for LoggedChips {}

impl ProgramDriver for LoggedChips {
    type Program = NamedProgram;
    type Array = <Simulated as ProgramDriver>::Array;
    type Event = <Simulated as ProgramDriver>::Event;
    type Reading = <Simulated as ProgramDriver>::Reading;

    fn chips(&self) -> usize {
        self.chips.chips()
    }

    fn target(&self) -> String {
        self.chips.target()
    }

    fn load(&mut self, compiled: &CompiledProgram) -> Result<NamedProgram, DriverError> {
        let name = (self.name)(&compiled.sha256);
        let made = self.chips.load(compiled);
        if let Some(twin) = &mut self.twin {
            twin.programs
                .insert(name.clone(), twin.chips.load(compiled)?);
        }
        Ok(NamedProgram(
            self.heard(&format!("load of {name}"), made)?,
            name,
        ))
    }

    fn signature<'a>(&self, program: &'a NamedProgram) -> &'a ProgramSignature {
        self.chips.signature(&program.0)
    }

    fn to_device(
        &mut self,
        chip: usize,
        bytes: Arc<Vec<u8>>,
        of: &ArrayType,
    ) -> Result<(Self::Array, Self::Event), CopyNotDone> {
        let zeros = self.store(of).is_some() && bytes.iter().all(|b| *b == 0);
        let bytes = if zeros {
            self.told.1.fetch_add(1, Ordering::Relaxed);
            nans(of.element, bytes.len())
        } else {
            bytes
        };
        let planted = (self.sent)(chip, of, &bytes).map(Arc::new);
        let given = planted.unwrap_or_else(|| Arc::clone(&bytes));
        let r = self.chips.to_device(chip, given, of);
        if let (Ok((array, _)), true) = (&r, self.is_pool(of)) {
            self.pools.insert(array.number(), chip);
        }
        if let (Ok((array, _)), Some(twin)) = (&r, &mut self.twin) {
            let (own, _) = twin.chips.to_device(chip, bytes, of)?;
            twin.arrays.insert(array.number(), own);
        }
        // The table of the words is only copied from, so it is of whole numbers.
        if let (Ok((array, _)), Element::Bf16 | Element::U16, 2) = (&r, of.element, of.dims.len()) {
            self.read_back(chip, of, array)?;
        }
        self.heard_copy("an upload", r)
    }

    fn execute(
        &mut self,
        program: &NamedProgram,
        inputs: Vec<ChipArguments<'_, Self::Array>>,
    ) -> Executed<Self::Array, Self::Event> {
        let step = (self.tables)(&program.1).iter().any(|t| t.0 == "tok");
        self.told.begins(step);
        self.last = (program.1.clone(), self.last.1 + 1);
        // The server ends the process when a run takes too long, so the last line names that run.
        let (name, number) = &self.last;
        println!(
            "run {number} of {name}; the one before took {:?}",
            self.took
        );
        let began = Instant::now();
        *self
            .told
            .2
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(program.1.clone())
            .or_default() += 1;
        self.told
            .10
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(program.1.clone());
        self.step_of(program, &inputs);
        self.tables_of(program, &inputs);
        let asked = self.states_asked(program, &inputs);
        let given = inputs.iter().map(|own| {
            let numbers = own.arguments.iter().map(|a| match a {
                ProgramArgument::Donated(a) => (a.number(), true),
                ProgramArgument::Borrowed(a) => (a.number(), false),
            });
            numbers.collect()
        });
        let given: NumbersGiven = given.collect();
        let r = self.chips.execute(&program.0, inputs);
        let compared = self.hand.report().same_compared;
        let more = compared - self.compared;
        self.told.5.fetch_add(more, Ordering::Relaxed);
        self.compared = compared;
        let r = self.looked_through(program, r);
        let r = self.look_at(program, &given, r);
        self.read_picks(program, &r);
        if let Ok(run) = &r {
            let gives = &self.chips.signature(&program.0).outputs;
            let pools: Vec<usize> = (0..gives.len())
                .filter(|at| self.is_pool(&gives[*at]))
                .collect();
            let made = run.outputs.iter().enumerate().flat_map(|(chip, own)| {
                pools.iter().map(move |at| (chip, own.arrays[*at].number()))
            });
            let made = made.collect();
            self.pools_are(&given, made);
        }
        self.read_states(program, asked, &r);
        if let Err(ExecuteError::Refused { why, .. } | ExecuteError::Uncertain(why)) = &r {
            self.told.add(format!("run of {}: {why}", program.1));
        }
        self.took = began.elapsed();
        r
    }

    fn ready(&mut self, event: &Self::Event) -> Result<bool, DriverError> {
        let r = self.chips.ready(event);
        self.heard("a look at an end", r)
    }

    fn wait(&mut self, event: &Self::Event, limit: Duration) -> Result<Waited, DriverError> {
        let r = self.chips.wait(event, limit);
        self.heard("a wait", r)
    }

    fn read(&mut self, array: &Self::Array) -> Result<(Self::Reading, Self::Event), CopyNotDone> {
        let r = self.chips.read(array);
        self.heard_copy("a readback", r)
    }

    fn bytes(&mut self, reading: Self::Reading) -> Result<Vec<u8>, DriverError> {
        let r = self.chips.bytes(reading);
        self.heard("the bytes of a readback", r)
    }

    fn free(&mut self, array: Self::Array) -> Result<(), DriverError> {
        if let Some(chip) = self.pools.remove(&array.number()) {
            let bytes = bytes_of(&mut self.chips, &array);
            let bytes = self.heard("a look at a pool", bytes)?;
            let one = |x: &[u8]| u16::from_le_bytes([x[0], x[1]]);
            let numbers = bytes.chunks(2).map(one).collect();
            let mut all = self.told.8.lock().unwrap_or_else(PoisonError::into_inner);
            all.push(HeldPool { chip, numbers });
        }
        if let Some(twin) = &mut self.twin {
            if let Some(own) = twin.arrays.remove(&array.number()) {
                twin.chips.free(own)?;
            }
        }
        let r = self.chips.free(array);
        self.heard("a free", r)
    }

    fn unload(&mut self, program: NamedProgram) -> Result<(), DriverError> {
        if let Some(twin) = &mut self.twin {
            if let Some(own) = twin.programs.remove(&program.1) {
                twin.chips.unload(own)?;
            }
        }
        let r = self.chips.unload(program.0);
        self.heard("an unload", r)
    }

    fn close(self) -> Result<(), DriverError> {
        if let Some(twin) = self.twin {
            twin.chips.close()?;
        }
        self.chips.close()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sick word, and what a row gives that has no word.
    const SICK: i64 = 7;
    const NONE: i64 = -2;

    /// What a step shows of its requests: the first row of each, its length, and its pages, up to
    /// four of two positions.
    fn lists(of: &[(i64, i64, [i64; 4])], rows: i64) -> Vec<(&'static str, (Vec<i64>, usize))> {
        let starts = of.iter().map(|r| r.0).chain([rows]).collect();
        let lens = of.iter().map(|r| r.1).collect();
        let table = of.iter().flat_map(|r| r.2).collect();
        vec![
            ("starts", (starts, rows as usize + 1)),
            ("lens", (lens, of.len())),
            ("table", (table, 4)),
        ]
    }

    /// What its first program shows: whose token each row takes of the picks, and where it stores.
    fn rows(slots: &[i64]) -> Vec<(&'static str, (Vec<i64>, usize))> {
        let n = slots.len();
        vec![
            ("tok", (vec![i64::from(i32::MAX); n], n)),
            ("fed", (vec![1; n], n)),
            ("src", ((0..n as i64).collect(), n)),
            ("slots", (slots.to_vec(), n)),
        ]
    }

    /// Two requests of three tokens each. The first takes in the sick word, stores at place 11 and
    /// gives no word; the second one is well.
    fn behind_a_sick_step() -> MaySick {
        let mut may = MaySick {
            word: SICK,
            page: 2,
            words: vec![SICK, 3],
            ..MaySick::default()
        };
        let own = [(0, 4, [4, 5, 0, 0]), (1, 4, [6, 7, 0, 0])];
        may.learn([rows(&[11, 15]), lists(&own, 2)].concat());
        assert!(may.positions.contains(&11) && !may.positions.contains(&15));
        may.words = vec![NONE, 4];
        may
    }

    /// Row `row` of the step, or its place in the pool, as the first program finds it.
    fn open(at: &str, row: usize, place: Option<i64>) -> Open {
        let place = place.map(Place::Position);
        Open {
            at: at.to_string(),
            row: Some(row),
            place,
            known: false,
        }
    }

    /// **The step behind a sick one, under way before anybody knew**: its first program has no list
    /// of the requests, so nobody can say yet whose its rows are. With the lists they are the sick
    /// request's, and what is another's stays another's.
    #[test]
    fn a_row_behind_a_sick_one_is_judged_once_the_lists_are_there() {
        let mut may = behind_a_sick_step();
        may.learn(rows(&[16, 18]));
        may.unowned = vec![
            open("the sick one's place", 0, Some(16)),
            open("its row", 0, None),
            open("the well one's place", 1, Some(18)),
            open("the well one's row", 1, None),
        ];
        assert_eq!(may.counted(), (0, vec![]), "too early");
        let own = [(0, 5, [4, 5, 8, 0]), (1, 5, [6, 7, 9, 0])];
        may.learn(lists(&own, 2));
        let (sick, others) = may.counted();
        assert_eq!((sick, others.len(), may.told_later), (2, 2, 2));
        assert!(
            others.iter().all(|at| at.starts_with("the well one's")),
            "{others:?}"
        );
    }

    /// **A page that was given away too early is seen**: the sick request's step is still under way
    /// and stores in page 8, which the well request has already. What stands there is no sick
    /// request's, whether both have the page in their lists or the well one alone.
    #[test]
    fn a_row_stored_in_the_page_of_another_is_not_the_sick_ones() {
        for sick in [[4, 5, 8, 0], [4, 5, 9, 0]] {
            let mut may = behind_a_sick_step();
            may.learn(rows(&[16, 17]));
            may.unowned = vec![open("page 8", 0, Some(16))];
            let own = [(0, 5, sick), (1, 6, [6, 7, 8, 0])];
            may.learn(lists(&own, 2));
            let (own, others) = may.counted();
            assert_eq!((own, others.len()), (0, 1), "{sick:?}");
            assert!(others[0].starts_with("page 8"), "{others:?}");
            assert!(!may.positions.contains(&16), "{sick:?}");
        }
    }

    /// **A state that a sick request left stays its own until another takes the unit**: a step may
    /// give the store before its lists are there, and then the unit says whose the state is.
    #[test]
    fn a_sick_state_is_told_by_its_unit() {
        let mut may = behind_a_sick_step();
        may.units.insert(3);
        may.learn(rows(&[16, 18]));
        let unit = |unit| Open {
            at: format!("unit {unit}"),
            row: None,
            place: Some(Place::Unit(unit)),
            known: true,
        };
        may.unowned = vec![unit(3), unit(4)];
        let own = [(0, 5, [4, 5, 8, 0]), (1, 5, [6, 7, 9, 0])];
        may.learn(lists(&own, 2));
        let (sick, others) = may.counted();
        assert_eq!((sick, others.len(), may.told_later), (1, 1, 0));
        assert!(others[0].starts_with("unit 4"), "{others:?}");
    }

    /// A step that never shows its lists leaves what was open as nobody's.
    #[test]
    fn without_lists_nothing_is_forgiven() {
        let mut may = behind_a_sick_step();
        may.learn(rows(&[16, 18]));
        may.unowned = vec![open("a place", 0, Some(16))];
        may.learn(rows(&[17, 19]));
        let own = [(0, 6, [4, 5, 8, 0]), (1, 6, [6, 7, 9, 0])];
        may.learn(lists(&own, 2));
        assert_eq!(may.counted(), (0, vec!["a place".to_string()]));
    }
}
