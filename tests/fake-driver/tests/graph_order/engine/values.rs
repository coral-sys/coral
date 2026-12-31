//! **Are a unit's results right?** The rows of `coral_oracle::inputs` are written over its live
//! items on the plan's own buffers, it runs, and `coral_oracle::unit` holds what it stored against
//! the exact values. Then each listed mistake is made on the processor, on the same inputs, and has
//! to be refused: a check that lets one pass says nothing. No GPU is here ([`Unit`]), no tolerance,
//! and no kernel's name.
//!
//! The last run has the numbers that the real step left. The inputs are read back before every run,
//! so what is judged is what the unit read. Everything that was written goes back.
use super::coded;
use super::ranges::{joined, without, Span};
use coral_oracle::few::{steps_up_to, SomeExperts};
use coral_oracle::fused::{
    not_shown_here, before_the_last, in_groups, kernel, mistakes_over, of_a_long_window,
    over_codes, stored, Hidden, KernelOutputs, PortsSaid, UnitOverInputs, UnitStep,
};
use coral_oracle::inputs::copies::OF_A_WEIGHT;
use coral_oracle::inputs::unit::{cases, JoinedCases};
use coral_oracle::inputs::{self, StepCoverage, InputCase, PortNumbers, Ports, Set};
use coral_oracle::judge::stored::Elem;
use coral_oracle::mistakes::Mistake;
use coral_oracle::oracle::cuts::CodedRows;
use coral_oracle::oracle::family::FamilyOp;
use coral_oracle::oracle::{int_at, par_map, Members, Op, OpArg, OpNode, Term};
use coral_oracle::pull::Pull;
use coral_oracle::unit::{judge_on, OutputAnswer, UnitInputs, UnitItem, UnitOutput};
use coral_oracle::questions::{OF_A_ROW, SETS_AT_THE_LONGEST};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::Hasher;
use std::ops::Range;
use std::sync::{Arc, Mutex};
use places::{each_list, Place};
use std::time::Instant;

/// The ports that every GPU has a copy of.
#[path = "values_copies.rs"]
#[allow(
    dead_code,
    reason = "a program without a unit on several GPUs asks nothing of it; engine_copies.rs and a card's program ask all"
)]
pub mod copies;
/// A product by groups.
#[path = "values_groups.rs"]
#[allow(
    dead_code,
    reason = "a program without a product by groups asks nothing of it; engine_groups.rs and a card's program do"
)]
pub mod groups;
/// The lists that rows of a request read together.
#[path = "values_places.rs"]
pub mod places;
/// A unit whose items hand a state on.
#[path = "values_runs.rs"]
pub mod runs;
/// A check in two steps.
#[path = "values_tape.rs"]
pub mod tape;

pub type R<T> = Result<T, String>;

/// **Why a unit has no answer.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// It cannot be asked, and all that was written stands again as it was.
    NotAsked(String),
    /// A launch failed, or something that was written is not put back: no later unit finds what the
    /// step left, so the run ends here.
    Broken(String),
    /// Every launch was made and nothing was judged: the unit's calls are written down, and the
    /// same check over them says the rest ([`Unit::judged_now`]).
    Later,
}

impl From<String> for Stop {
    fn from(why: String) -> Stop {
        Stop::NotAsked(why)
    }
}

/// What a check ends with: `ran`, once everything stands again as it was (`back`) and no launch
/// failed (`broken`). A fault that was found before the check had to stop is told.
fn ended(said: &mut Said, ran: R<()>, back: R<()>, broken: Option<String>) -> Result<(), Stop> {
    // The run ends there, and what was found before it is told with the reason.
    let with_the_first = |why: String| match &said.faults[..] {
        [] => Stop::Broken(why),
        [first, ..] => Stop::Broken(format!(
            "{why}; {} faults were found before it, the first: {first}",
            said.faults.len()
        )),
    };
    if let Some(why) = broken {
        return Err(with_the_first(why));
    }
    back.map_err(|why| with_the_first(format!("what stood there is not put back: {why}")))?;
    match ran {
        Err(why) if said.faults.is_empty() => Err(Stop::NotAsked(why)),
        Err(why) => {
            said.open.push(format!("the rest of the check: {why}"));
            Ok(())
        }
        Ok(()) => Ok(()),
    }
}

/// The numbers of an item, port by port; nothing for a port that all items share.
type ItemNumbers = Vec<Vec<f64>>;

/// What stood in a part of a shared port before a set wrote it.
struct KeptPart {
    port: usize,
    /// The part's first element.
    from: usize,
    at: Vec<Span>,
    was: Vec<u8>,
}

/// What an item stores, output by output, and what the judge says of each.
type Answered = (Vec<Vec<u8>>, Vec<OutputAnswer>);

/// Says where the time goes, with `VALUES_TIMES` set.
fn spent(what: &str, since: Instant) {
    if std::env::var_os("VALUES_TIMES").is_some() {
        println!("VALUES {:7.1} s {what}", since.elapsed().as_secs_f64());
    }
}

fn to_usize(x: u64) -> usize {
    usize::try_from(x).unwrap_or(usize::MAX)
}

/// The items of the real step in which the mistakes are made too: the first ones and the last ones.
const OF_THE_STEP: usize = 8;

/// How many numbers the items that are judged with the real step's own may have together: 64 rows
/// of a window of 131,072 places. The items after them are an open question by number.
const NUMBERS_OF_THE_STEP: usize = 1 << 34;

/// The name of an item that has the real step's numbers.
pub(super) const OWN_ROW: &str = "the step's own";

/// The items whose numbers are decoded at one time: a row of an attention brings its whole window.
const AT_ONCE: usize = 32;

/// How many numbers the items decoded at one time may have together, 2 GB of them, but for one item
/// alone and the one beside it: a window of 131,072 positions has 268 million.
const NUMBERS_AT_ONCE: usize = 1 << 28;

/// **An input port at this step.**
#[derive(Clone, Debug)]
pub struct Port {
    pub elem: Elem,
    /// Every item reads the same bytes: a weight or a table. `places` has one entry then.
    pub shared: bool,
    /// It holds index words by which a view finds its cells, so another number there would send a
    /// launch elsewhere: it keeps what the step put there.
    pub still: bool,
    /// By item: its bytes, in the order in which the operator reads them; those of codes with
    /// scales as [`coded`] has them.
    pub places: Vec<Place>,
    /// The largest whole number that the plan's facts allow in it.
    pub largest: Option<u64>,
}

/// **An output**, and whose numbers it holds.
#[derive(Clone, Debug)]
pub struct Out {
    pub of: OpArg,
    pub elem: Elem,
    /// By item; nothing for an item that stores no result, such as a row that has no place in the
    /// cache.
    pub places: Vec<Vec<Span>>,
}

/// **The unit at this step.**
#[derive(Clone, Debug)]
pub struct Shape {
    pub steps: Vec<UnitStep>,
    pub ports: Vec<Port>,
    pub outputs: Vec<Out>,
    pub items: usize,
    /// By item, whose it is; nothing where the unit does not say, so that each item stands for
    /// itself.
    pub requests: Vec<usize>,
    /// Where an item goes on from the one before it, as a prompt's rows do in a layer with a state.
    pub carried: Option<runs::Carried>,
    /// By port, whether it never has a member by the contract itself. A port past the end has some.
    pub absent: Vec<bool>,
    /// The GPU's kind, as the target names it. Empty: it is not said, and then nothing is known of
    /// how the card adds FP8 numbers.
    pub target: String,
}

impl Shape {
    /// What the unit says of its ports: `shared` says of each whether every item reads the same
    /// numbers there.
    fn said<'a>(&'a self, shared: &'a [bool]) -> PortsSaid<'a> {
        PortsSaid {
            shared,
            absent: &self.absent,
        }
    }

    /// The ports that hold codes with scales, on this card.
    fn coded_rows(&self) -> CodedRows {
        CodedRows::on(
            &self.target,
            (0..self.ports.len()).filter(|p| self.ports[*p].elem == Elem::Scaled),
        )
    }
}

/// **A port whose word at each item goes with another table's** ([`super::tied`]): a made number is
/// written into both, and only where the facts allow it at that item.
#[derive(Clone, Debug)]
pub struct Tied {
    pub port: usize,
    /// By item.
    pub items: Vec<Tie>,
}

/// See [`Tied`].
#[derive(Clone, Debug)]
pub struct Tie {
    /// Where the other word lies, and its format.
    pub other: Span,
    pub elem: Elem,
    /// How much larger it is than the port's.
    pub above: i64,
    /// The least and the largest number that the facts allow in the port.
    pub range: (i64, i64),
}

/// What the check needs of a unit on a GPU.
pub trait Unit {
    /// # Errors
    /// Why the check cannot ask this unit.
    fn shape(&self) -> R<Shape>;
    /// The ports whose words go with others.
    ///
    /// # Errors
    /// A tie that the step's own numbers do not have.
    fn tied(&self) -> R<Vec<Tied>> {
        Ok(vec![])
    }
    /// **That the contract's facts over the step's tables hold as these stand now.** Asked of a
    /// unit with such ports before each launch over made numbers.
    ///
    /// # Errors
    /// One that does not.
    fn check_facts(&mut self) -> R<()> {
        Ok(())
    }
    /// The bytes of each span.
    fn get(&mut self, of: &[Span]) -> R<Vec<Vec<u8>>>;
    fn put(&mut self, at: Span, bytes: &[u8]) -> R<()>;
    /// Several spans at once: a pass over a table may have 131,072 launches, and each wait for a
    /// copy counts there.
    ///
    /// # Errors
    /// As [`Unit::put`].
    fn put_each(&mut self, all: &[(Span, &[u8])]) -> R<()> {
        all.iter().try_for_each(|(at, bytes)| self.put(*at, bytes))
    }
    /// All its launches, waited for.
    fn run(&mut self) -> R<()>;
    /// Whether kernels run. Where none does, the check stores the right results in their place, so
    /// that everything but the kernel is tried.
    fn kernels_run(&self) -> bool;
    /// Whether what the unit stored is judged while the unit is there. Where it is not, the check
    /// makes every launch that a judge could ask for, and ends with [`Stop::Later`].
    fn judged_now(&self) -> bool {
        true
    }
    /// Says that the calls after this one are those of `name`, each name once in a check. `fewer`:
    /// the judge had enough before all launches ahead of it were made, as after a fault, so a file
    /// that has more of them is passed over up to here. Nowhere else may it have more.
    ///
    /// # Errors
    /// The file has no such place, or calls ahead of it that nobody asked for.
    fn place(&mut self, _name: &str, _fewer: bool) -> R<()> {
        Ok(())
    }
}

/// **What the check says of one unit.**
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Said {
    /// How many stored numbers were judged.
    pub compared: u64,
    /// By row and output: what is wrong, with the worst number.
    pub faults: Vec<String>,
    /// The listed mistakes that a row refuses, each as `operator name: by row`. A question that one
    /// run of a contract leaves open is closed by the same words before the first `: ` here.
    pub caught: Vec<String>,
    /// Those that every row lets pass.
    pub missed: Vec<String>,
    /// Those that change nothing here: at every row that was judged the exact result is the same
    /// with them. Another run of the contract has to refuse each.
    pub idle: Vec<String>,
    /// Rows that do not reach this unit's ports, in words, for the log. What nobody asks for that
    /// reason is in `missed` or `open` too.
    pub left_out: Vec<String>,
    /// What was not asked, each as `question: why`. No yes covers it.
    pub open: Vec<String>,
    /// The rows that some live item of this step took and another one could not, each by the words
    /// that it stands open with in a step in which no item takes it. They were judged here.
    pub asked: Vec<String>,
    /// The number nearest to its limit in the unit's own results, as a share of what is allowed,
    /// and where.
    pub nearest: Option<(f64, String)>,
    /// What is right by the card's own sums of FP8 numbers and not by the exact ones: stored
    /// numbers, items of a unit that stores none of its products, and inner numbers of those that
    /// do not say the card's sum.
    pub by_card: [usize; 3],
    /// By output and its operator, how far all the numbers of the kernel's own answers together
    /// pull one way. It is told and refuses nothing.
    pub pulls: BTreeMap<(usize, &'static str), Pull>,
    /// How many attention heads had every sum rounded once, because plain sums did not tell them
    /// well enough.
    pub summed_exactly: usize,
    /// Of an attention, by set of made numbers: how many numbers the largest item had at which a
    /// row of it was judged; 0 where none was.
    pub sets: BTreeMap<String, usize>,
}

/// Memory as it was read: disjoint pieces, in order.
#[derive(Clone, Debug, Default)]
struct Image(Vec<(Span, Vec<u8>)>);

impl Image {
    fn of(on: &mut dyn Unit, places: Vec<Span>) -> R<Image> {
        let spans = joined(places);
        let bytes = on.get(&spans)?;
        if bytes.len() != spans.len()
            || spans
                .iter()
                .zip(&bytes)
                .any(|(s, b)| s.bytes != b.len() as u64)
        {
            return Err("the memory was read in other pieces than asked".into());
        }
        Ok(Image(spans.into_iter().zip(bytes).collect()))
    }

    /// The piece that has `s`, and where `s` starts in it.
    fn find(&self, s: &Span) -> R<(usize, usize)> {
        let i = self
            .0
            .partition_point(|(x, _)| (x.gpu, x.end()) <= (s.gpu, s.at));
        let has = self
            .0
            .get(i)
            .filter(|(x, _)| x.gpu == s.gpu && x.at <= s.at && s.end() <= x.end());
        let (x, _) = has.ok_or_else(|| format!("{s:?} was not read"))?;
        Ok((i, usize::try_from(s.at - x.at).map_err(|e| e.to_string())?))
    }

    fn bytes(&self, of: &[Span]) -> R<Vec<u8>> {
        let mut out = vec![];
        for s in of {
            let (i, from) = self.find(s)?;
            out.extend_from_slice(&self.0[i].1[from..][..to_usize(s.bytes)]);
        }
        Ok(out)
    }

    fn set(&mut self, of: &[Span], bytes: &[u8]) -> R<()> {
        let size: u64 = of.iter().map(|s| s.bytes).sum();
        if size != bytes.len() as u64 {
            return Err(format!("{} bytes for a place of {size}", bytes.len()));
        }
        let mut left = bytes;
        for s in of {
            let (now, rest) = left.split_at(to_usize(s.bytes));
            let (i, from) = self.find(s)?;
            self.0[i].1[from..][..now.len()].copy_from_slice(now);
            left = rest;
        }
        Ok(())
    }

    /// Writes the numbers `x` of an item at its places `of`. One that the item does not read stays
    /// as it stands: it may be of a row that was laid ahead of this one.
    fn lay(&mut self, elem: Elem, of: &[Span], x: &PortNumbers) -> R<()> {
        let bytes = match x {
            PortNumbers::Read(x) => some_over(elem, self.bytes(of)?, x)?,
            _ => encoded(elem, of, x)?,
        };
        self.set(of, &bytes)
    }

    fn write(&self, on: &mut dyn Unit) -> R<()> {
        on.put_each(
            &self
                .0
                .iter()
                .map(|(at, bytes)| (*at, bytes.as_slice()))
                .collect::<Vec<_>>(),
        )
    }
}

/// The places of `size` bytes from byte `from` of `of` on.
fn part_of(of: &[Span], from: u64, size: u64) -> R<Vec<Span>> {
    let (mut before, mut left, mut out) = (from, size, vec![]);
    for s in of {
        let skip = before.min(s.bytes);
        before -= skip;
        let bytes = (s.bytes - skip).min(left);
        if bytes > 0 {
            out.push(Span {
                gpu: s.gpu,
                at: s.at + skip,
                bytes,
            });
            left -= bytes;
        }
    }
    if left > 0 {
        return Err(format!(
            "{size} bytes from byte {from} on go past the port's end"
        ));
    }
    Ok(out)
}

/// `now`, what stands at an item's place of format `elem`, with the numbers that `x` has.
pub fn some_over(elem: Elem, mut now: Vec<u8>, x: &[Option<f64>]) -> R<Vec<u8>> {
    if elem == Elem::Scaled {
        return Err("some of the codes with scales".into());
    }
    let new = elem.stored(&x.iter().map(|x| x.unwrap_or(0.0)).collect::<Vec<_>>());
    if now.len() != new.len() {
        return Err(format!("{} bytes for a place of {}", new.len(), now.len()));
    }
    let size = elem.bytes();
    for (i, _) in x.iter().enumerate().filter(|(_, x)| x.is_some()) {
        now[i * size..][..size].copy_from_slice(&new[i * size..][..size]);
    }
    Ok(now)
}

/// `x` as a port of format `elem` stores it.
fn encoded(elem: Elem, of: &[Span], x: &PortNumbers) -> R<Vec<u8>> {
    match x {
        PortNumbers::Of(x) | PortNumbers::From(_, x) if elem == Elem::Scaled => {
            coded::written(of, x)
        }
        PortNumbers::Bits(_) if elem == Elem::Scaled => {
            Err("patterns for codes with scales".into())
        }
        PortNumbers::Of(x) | PortNumbers::From(_, x) => Ok(elem.stored(x)),
        PortNumbers::Bits(x) => Ok(x
            .iter()
            .flat_map(|x| x.to_le_bytes().into_iter().take(elem.bytes()))
            .collect()),
        PortNumbers::Held | PortNumbers::Nothing | PortNumbers::Before => {
            Err("no numbers of its own".into())
        }
        PortNumbers::Read(_) => {
            Err("numbers beside some that stay, which an item alone has".into())
        }
    }
}

/// **Where `x` goes in a port of format `elem` that lies at `whole`**, and as which bytes: its
/// first element, the places in order, the bytes for them. A part may be shorter than the port and
/// says where it begins; anything else is the whole port.
pub fn placed(elem: Elem, whole: &[Span], x: &PortNumbers) -> R<(usize, Vec<Span>, Vec<u8>)> {
    let (from, part) = if let PortNumbers::From(first, _) = x {
        (*first, true)
    } else {
        (0, false)
    };
    // Codes go with the scales of their blocks, which lie elsewhere.
    let codes = match x {
        PortNumbers::Of(x) | PortNumbers::From(_, x) if elem == Elem::Scaled => {
            Some(coded::some(whole, from, x.len())?)
        }
        _ => None,
    };
    let bytes = encoded(elem, codes.as_deref().unwrap_or(whole), x)?;
    let size: u64 = whole.iter().map(|s| s.bytes).sum();
    if bytes.is_empty() || !part && bytes.len() as u64 != size {
        return Err(format!("{} bytes for a port of {size}", bytes.len()));
    }
    let at = match codes {
        Some(at) => at,
        None => part_of(whole, (from * elem.bytes()) as u64, bytes.len() as u64)?,
    };
    Ok((from, at, bytes))
}

/// The numbers in `bytes` of format `elem`. In a unit that only moves elements they are the bit
/// patterns, as whole numbers: some patterns are no numbers, and those have to come through bit for
/// bit too. Those of 8 bytes there are the numbers of a table's rows alone ([`only_ids`]).
fn read(elem: Elem, of: &[Span], bytes: &[u8], patterns: bool) -> Vec<f64> {
    if elem == Elem::Scaled {
        return coded::read(of, bytes);
    }
    if !patterns || matches!(elem, Elem::I32 | Elem::I64) {
        return elem.values(bytes);
    }
    Elem::I32.values(&wide(elem, bytes))
}

/// Patterns of 16 bits as whole numbers of 32; those of 32 bits as they are.
fn wide(elem: Elem, bytes: &[u8]) -> Vec<u8> {
    if elem.bytes() != 2 {
        return bytes.to_vec();
    }
    bytes
        .chunks_exact(2)
        .flat_map(|b| [b[0], b[1], 0, 0])
        .collect()
}

/// The other way round.
fn narrow(elem: Elem, bytes: Vec<u8>) -> Vec<u8> {
    if elem.bytes() != 2 {
        return bytes;
    }
    bytes.chunks_exact(4).flat_map(|b| [b[0], b[1]]).collect()
}

/// How many numbers a member of each port has, where the operator takes the port as a list of
/// members: attention's keys, values and marks one a position, a recurrent state as one or none.
fn members(nodes: &[OpNode], ports: usize) -> Vec<Option<usize>> {
    let mut out = vec![None; ports];
    for node in nodes {
        let sizes = match &node.op {
            Op::Attention(a) => {
                let kv = a.places * a.kv_heads * a.dim;
                vec![(1, kv), (2, kv), (3, a.places)]
            }
            Op::AttendLatent(a) => vec![(3, a.places * a.latent), (4, a.places * a.rope)],
            Op::FeedToken { .. } => vec![(1, 1)],
            Op::LookupOrAuxiliary {
                width, auxiliary, ..
            } => vec![(2, auxiliary * width)],
            Op::ConvStep { channels, taps, .. } | Op::ConvShift { channels, taps } => {
                vec![(0, channels * taps)]
            }
            Op::GatedDelta { sizes, .. } => vec![(0, sizes.v_heads * sizes.matrix())],
            Op::Family(of) => (0..of.arity())
                .filter_map(|at| Some((at, of.member(at)?)))
                .collect(),
            _ => vec![],
        };
        for (at, size) in sizes {
            if let Some(slot) = node.args.get(at).and_then(|a| {
                if let OpArg::Input(p) = a {
                    out.get_mut(*p)
                } else {
                    None
                }
            }) {
                *slot = Some(size);
            }
        }
    }
    out
}

/// [`numbers`] of an item's place, whose bytes are counted already.
fn numbers_at(of: &Place, elem: Elem) -> usize {
    if elem == Elem::Scaled {
        return coded::count(of);
    }
    to_usize(of.bytes()) / elem.bytes()
}

/// How many numbers of format `elem` lie in `of`.
fn numbers(of: &[Span], elem: Elem) -> usize {
    if elem == Elem::Scaled {
        return coded::count(of);
    }
    to_usize(of.iter().map(|s| s.bytes).sum()) / elem.bytes()
}

/// The numbers `part` of those in `bytes`, which lie at `of`.
fn decoded_part(elem: Elem, of: &[Span], bytes: &[u8], part: &Range<usize>) -> R<Vec<f64>> {
    if elem == Elem::Scaled {
        return coded::part(of, bytes, part);
    }
    let size = elem.bytes();
    let of = bytes.get(part.start * size..part.end * size);
    of.map(|b| elem.values(b))
        .ok_or_else(|| format!("numbers {part:?} are not all there"))
}

/// What the rows are made for: the shared ports' numbers, and what the facts allow.
struct Given<'a> {
    live: &'a [usize],
    /// By item, its request.
    requests: &'a [usize],
    ports: &'a [Port],
    shared: &'a [Option<Vec<f64>>],
    raw: &'a [Option<Vec<u8>>],
    members: &'a [Option<usize>],
    items: usize,
    /// The shared ports that a set may write as a whole ([`tables`]).
    tables: &'a [usize],
    /// By port, whether it never has a member by the contract ([`Shape::absent`]).
    absent: &'a [bool],
}

impl inputs::Unit for Given<'_> {
    fn weight(&self, port: usize, from: usize, count: usize) -> Option<Vec<f64>> {
        if self.tables.contains(&port) {
            return None;
        }
        let to = from.checked_add(count)?;
        if let Some(bytes) = self.raw.get(port)? {
            let port = &self.ports[port];
            return decoded_part(port.elem, port.places.first()?, bytes, &(from..to)).ok();
        }
        self.shared
            .get(port)?
            .as_ref()?
            .get(from..to)
            .map(<[f64]>::to_vec)
    }

    fn largest(&self, port: usize) -> Option<u64> {
        self.ports.get(port)?.largest
    }

    fn absent(&self, port: usize) -> bool {
        self.absent.get(port) == Some(&true)
    }

    fn keeps(&self, port: usize) -> bool {
        self.ports.get(port).is_some_and(|port| port.still)
    }

    fn items(&self) -> usize {
        self.items
    }

    fn request(&self, item: usize) -> usize {
        self.live
            .get(item)
            .and_then(|item| self.requests.get(*item))
            .copied()
            .unwrap_or(item)
    }

    fn group(&self, port: usize) -> Option<usize> {
        let port = self.ports.get(port).filter(|p| p.elem == Elem::Scaled)?;
        coded::group(port.places.iter().find(|of| !of.is_empty())?)
    }

    fn members(&self, port: usize, item: usize) -> usize {
        let Some(size) = self.members.get(port).copied().flatten() else {
            return 1;
        };
        self.live
            .get(item)
            .and_then(|item| self.ports[port].places.get(*item))
            .map_or(0, |of| numbers_at(of, self.ports[port].elem) / size.max(1))
    }

    /// By the memory: where the last member of `item` stands among those of `next`. Two windows
    /// that share none are one place apart.
    fn window_end_gap(&self, port: usize, item: usize, next: usize) -> usize {
        let of = |item: usize| self.ports.get(port)?.places.get(*self.live.get(item)?);
        let (Some(size), Some(own), Some(later)) = (
            self.members.get(port).copied().flatten(),
            of(item),
            of(next),
        ) else {
            return 1;
        };
        places_after((size * self.ports[port].elem.bytes()) as u64, own, later).unwrap_or(1)
    }
}

impl Given<'_> {
    /// How many members the longest row sees at port `port` that the next row goes on behind: one
    /// of the same request that sees one more. 0 where there is none.
    fn followed(&self, port: usize) -> usize {
        use inputs::Unit as _;
        let lists = self.members.get(port).is_some_and(Option::is_some);
        let seen = |i: usize| self.members(port, i);
        let goes_on = |i: &usize| {
            self.request(i - 1) == self.request(*i)
                && seen(*i) == seen(i - 1) + 1
                && self.window_end_gap(port, i - 1, *i) == 1
        };
        let rows = (1..self.items).filter(|i| lists && goes_on(i));
        rows.map(|i| seen(i - 1)).max().unwrap_or(0)
    }

    /// The longest window at port `port`, in members.
    fn longest(&self, port: usize) -> usize {
        use inputs::Unit as _;
        let lists = self.members.get(port).is_some_and(Option::is_some);
        let of = (0..self.items).filter(|_| lists);
        of.map(|i| self.members(port, i)).max().unwrap_or(0)
    }

    /// Whether two rows of one request, one after the other, end at one place at port `port`.
    fn two_end_together(&self, port: usize) -> bool {
        use inputs::Unit as _;
        let lists = self.members.get(port).is_some_and(Option::is_some);
        lists
            && (1..self.items).any(|i| {
                self.request(i - 1) == self.request(i) && self.window_end_gap(port, i - 1, i) == 0
            })
    }
}

/// How many members of `member` bytes stand in `later` after the last one of `own`; `None` where
/// `later` has not that one.
pub fn places_after(member: u64, own: &[Span], later: &[Span]) -> Option<usize> {
    let last = own.last().filter(|s| member > 0 && s.bytes >= member)?;
    let at = last.end() - member;
    let mut after = 0;
    for s in later.iter().rev() {
        if s.gpu == last.gpu && s.at <= at && last.end() <= s.end() {
            let bytes = after + (s.end() - last.end());
            return bytes
                .is_multiple_of(member)
                .then(|| to_usize(bytes / member));
        }
        after += s.bytes;
    }
    None
}

/// The most numbers of a table that a set writes as a whole: the model's own rows of words are
/// more.
const TABLE: usize = 1 << 26;

/// **The tables that are written with all bit patterns for a set**: those that a lookup reads in a
/// unit of several steps that only move numbers. The steps after the lookup get every pattern from
/// it alone, as no row can write what they read.
fn tables(shape: &Shape, nodes: &[OpNode]) -> Vec<Whole> {
    if nodes.len() < 2 || nodes.iter().any(|n| n.format.is_some()) {
        return vec![];
    }
    let of = |n: &OpNode| match (&n.op, n.args.get(1)) {
        (Op::Lookup { places, width, .. }, Some(OpArg::Input(p))) => {
            let port = shape
                .ports
                .get(*p)
                .filter(|port| port.shared && !port.still)?;
            let whole = Whole {
                port: *p,
                places: *places,
                width: *width,
            };
            (numbers(port.places.first()?, port.elem) <= TABLE).then_some(whole)
        }
        _ => None,
    };
    nodes.iter().filter_map(of).collect()
}

/// Whether port `p` is read for the numbers of a table's rows alone: a kernel moves none of them,
/// so no pattern of theirs is asked.
fn only_ids(nodes: &[OpNode], p: usize) -> bool {
    let ids = |n: &OpNode, k: usize| match &n.op {
        Op::Lookup { .. } => k == 0,
        Op::Family(of) => of.names_a_row(k),
        _ => false,
    };
    let read = |n: &OpNode| n.args.contains(&OpArg::Input(p));
    nodes.iter().any(read)
        && nodes.iter().all(|n| {
            n.args
                .iter()
                .enumerate()
                .all(|(k, a)| *a != OpArg::Input(p) || ids(n, k))
        })
}

/// Whether an operator makes numbers that it did not read: one with a format of its own, and the
/// rounding to codes, whose format is its codes'.
fn makes(n: &OpNode) -> bool {
    n.format.is_some() || matches!(n.op, Op::QuantFp8(_))
}

/// Whether all numbers of `arg` are made by an operator of the unit, and none only moved there from
/// an input.
fn computed(nodes: &[OpNode], arg: &OpArg) -> bool {
    let OpArg::Body(j) = arg else { return false };
    nodes.get(*j).is_some_and(|n| match n.op {
        _ if makes(n) => true,
        Op::Lookup { .. } => n.args.get(1).is_some_and(|table| computed(nodes, table)),
        _ => !n.args.is_empty() && n.args.iter().all(|a| computed(nodes, a)),
    })
}

/// Whether numbers of step `j` come to `arg` without a step that makes new ones of them.
fn moves(nodes: &[OpNode], arg: &OpArg, j: usize) -> bool {
    let OpArg::Body(k) = arg else { return false };
    *k == j
        || nodes
            .get(*k)
            .is_some_and(|n| !makes(n) && n.args.iter().any(|a| moves(nodes, a, j)))
}

/// **What is said of the steps that take a part of a weight**, `lines` those that no row can be
/// made for: the plan gives the operand, so only the steps after show what such a step does wrong.
/// Where rows made for them refused each of the step's listed mistakes in this run, that is told
/// with the rows; else the row stays an open question, as any other that was not made.
pub fn of_weights(said: &mut Said, lines: Vec<String>, mistakes: &[Planted]) {
    for line in lines {
        let step = line.split(' ').next().and_then(|n| n.parse::<usize>().ok());
        let own = mistakes.iter().filter(|m| Some(m.0) == step);
        let by = own.map(|(_, m, by)| {
            Some(format!(
                "{} by {}",
                m.name,
                by.as_ref().filter(|by| !by.starts_with(OWN_ROW))?
            ))
        });
        match by.collect::<Option<Vec<_>>>() {
            Some(by) if !by.is_empty() => {
                let of = line.split(": ").next().unwrap_or(&line);
                said.caught.push(format!(
                    "a weight's part, shown by the steps behind {of}: {}",
                    by.join(", ")
                ));
                said.left_out.push(line);
            }
            _ => rows_not_made(said, vec![line]),
        }
    }
}

/// A table that is written as a whole: its port, how many of its rows an item takes, and the
/// numbers of one.
struct Whole {
    port: usize,
    places: usize,
    width: usize,
}

/// Whether all numbers that `arg` moves come from the tables `written`: then what the patterns in
/// them show is shown of it, and else a part of a result may hide that another part had none.
fn from_tables(nodes: &[OpNode], arg: &OpArg, written: &[usize]) -> bool {
    match arg {
        OpArg::Input(p) => written.contains(p),
        OpArg::Body(j) => nodes.get(*j).is_some_and(|n| match n.op {
            Op::Lookup { .. } => n
                .args
                .get(1)
                .is_some_and(|table| from_tables(nodes, table, written)),
            _ => !n.args.is_empty() && n.args.iter().all(|a| from_tables(nodes, a, written)),
        }),
    }
}

/// **The rows of a table that a set writes with bit patterns, where the table is too large to be
/// written as a whole**, as that of the model's words is: its last ones, as many as hold all
/// patterns.
struct SomeRows {
    /// The table's port, and that of the numbers of its rows.
    table: usize,
    ids: usize,
    /// The rows of the table, the first of those that are written, how many they are, and the
    /// numbers of one.
    rows: usize,
    first: usize,
    count: usize,
    width: usize,
}

/// The [`SomeRows`] of each lookup in a unit that only moves numbers whose table is none of
/// `whole`.
fn some_rows(shape: &Shape, nodes: &[OpNode], whole: &[usize]) -> Vec<SomeRows> {
    if nodes.iter().any(|n| n.format.is_some()) {
        return vec![];
    }
    let of = |n: &OpNode| {
        let (
            Op::Lookup {
                places: 1,
                rows,
                width,
            },
            [OpArg::Input(ids), OpArg::Input(table)],
        ) = (&n.op, &n.args[..])
        else {
            return None;
        };
        let free = |p: usize| shape.ports.get(p).filter(|port| !port.still);
        let (port, own) = (free(*table)?, free(*ids)?);
        if !port.shared
            || own.shared
            || whole.contains(table)
            || ![2, 4].contains(&port.elem.bytes())
        {
            return None;
        }
        let end = own
            .largest
            .and_then(|most| usize::try_from(most).ok())
            .map_or(*rows, |most| (*rows).min(most.saturating_add(1)));
        let count = PATTERNS.div_ceil(*width).min(end);
        Some(SomeRows {
            table: *table,
            ids: *ids,
            rows: *rows,
            first: end - count,
            count,
            width: *width,
        })
    };
    nodes.iter().filter_map(of).collect()
}

/// How many patterns a number of 16 bits has.
const PATTERNS: usize = 1 << 16;

/// How many times a table of patterns is written, moved on by so great a part of its row each time.
const MOVES: u32 = 8;

/// **Which of `rows` rows of a table are looked up in the turn `k`**, so that `count` of them hold
/// all patterns: one of each rest by `count`, as the patterns begin again after as many rows, and
/// spread over the whole table, in each turn others. All where they are few; and the first and the
/// last one always.
#[must_use]
pub fn spread(rows: usize, count: usize, k: usize) -> Vec<usize> {
    let blocks = rows / count.max(1);
    if blocks < 2 {
        return (0..rows).collect();
    }
    let of = |rest: usize| {
        ((rest * blocks + k * blocks / MOVES as usize) / count % blocks + k) % blocks * count + rest
    };
    let mut all: BTreeSet<usize> = (0..count).map(of).collect();
    all.extend([0, rows - 1]);
    all.into_iter().collect()
}

/// **A pass over each row of a table, once**, with numbers that differ from row to row: a kernel
/// may be wrong at one row alone, and the patterns begin again after some rows, so that one that
/// takes the row so many places on stores the same.
struct EachRow {
    /// The table's port and what is written there for the pass. Nothing where the table keeps its
    /// own numbers, as it is too large to be written, or no set may write it, or the unit computes
    /// with it: two rows may be alike then, and the log says how many are.
    put: Option<(usize, PortNumbers)>,
    input_cases: Vec<InputCase>,
}

/// How many different rows a table of rows of `width` numbers has.
fn different(table: &[f64], width: usize) -> usize {
    let rows: Vec<&[f64]> = table.chunks(width.max(1)).collect();
    let of = |k: usize| {
        let mut all = std::hash::DefaultHasher::new();
        rows[k].iter().for_each(|x| all.write_u64(x.to_bits()));
        all.finish()
    };
    par_map(rows.len(), width, &of)
        .into_iter()
        .collect::<BTreeSet<u64>>()
        .len()
}

/// The open questions of the lookups in a unit that keeps a state: its check makes no pass over a
/// table. No served layer has one.
#[must_use]
pub fn lookups_of_a_layer(nodes: &[OpNode]) -> Vec<String> {
    let lookup = |(_, n): &(usize, &OpNode)| matches!(n.op, Op::Lookup { .. });
    let open = |(j, _): (usize, &OpNode)| {
        format!("each row of a table: the lookup {j} has no pass: the unit keeps a state")
    };
    nodes.iter().enumerate().filter(lookup).map(open).collect()
}

/// **The pass of each lookup of a unit over its table**, one for all lookups of the same row in the
/// same table, and the open question of each that can have none, by its number: a kernel that takes
/// another row at one place gives a request a wrong word, so no lookup goes without one or the
/// other. `written`: the tables that a set may write as a whole. The third result is what the log
/// says of tables that keep their numbers.
fn passes(
    shape: &Shape,
    nodes: &[OpNode],
    written: &[usize],
    shared: &[Option<Vec<f64>>],
) -> (Vec<EachRow>, Vec<String>, Vec<String>) {
    let (mut passes, mut open, mut own_numbers) = (vec![], vec![], vec![]);
    let mut had = BTreeSet::new();
    for (j, n) in nodes.iter().enumerate() {
        // Those that find their row by a place in a block have a row for each place
        // (`inputs::entries`).
        if n.op.id() == "coral/lookup-back" {
            open.push(format!(
                "each row of a table: the lookup {j} so many places back has no pass: its rows are a few of the table's"
            ));
        }
        let Op::Lookup {
            places,
            rows,
            width,
        } = n.op
        else {
            continue;
        };
        let port = |k: usize| match n.args.get(k) {
            Some(OpArg::Input(p)) => shape.ports.get(*p).map(|port| (*p, port)),
            _ => None,
        };
        let ids = port(0).filter(|(_, port)| !port.shared && !port.still);
        let (Some((ids, own)), Some((table, port))) =
            (ids, port(1).filter(|(_, port)| port.shared))
        else {
            open.push(format!(
                "each row of a table: the lookup {j} has no pass: a row can not say which row it takes, or its table is not one that all items read"
            ));
            continue;
        };
        // A launch gives all outputs of the unit, and all of them are judged: a second lookup of
        // the same row, as for each part of a row's heads, would have the same launches once more.
        if !had.insert((ids, table, places, rows, width)) {
            own_numbers.push(format!("each row of a table: the lookup {j} takes the rows of an earlier one, and their pass judges both"));
            continue;
        }
        let end = own
            .largest
            .and_then(|most| usize::try_from(most).ok())
            .map_or(rows, |most| rows.min(most.saturating_add(1)));
        let put = written.contains(&table).then(|| {
            let of = 0..numbers(&port.places[0], port.elem);
            (
                table,
                PortNumbers::Bits(
                    of.map(|at| own_word(at / width.max(1), at % width.max(1)))
                        .collect(),
                ),
            )
        });
        if put.is_none() {
            let of = shared.get(table).and_then(Option::as_ref);
            let alike = of.map_or("nobody counted its different rows".into(), |x| {
                format!("{} of its {rows} rows are different", different(x, width))
            });
            own_numbers
                .push(format!("each row of a table: the lookup {j} is asked with the table's own numbers: {alike}"));
        }
        let row = |from: usize| {
            let of: Vec<f64> = (from..from + places)
                .map(|id| id.min(end - 1) as f64)
                .collect();
            let one = |p| {
                if p == ids {
                    PortNumbers::Of(of.clone())
                } else {
                    PortNumbers::Held
                }
            };
            InputCase::one(
                format!("each-row-of-the-table {from}"),
                &[],
                (0..shape.ports.len()).map(one).collect(),
            )
        };
        passes.push(EachRow {
            put,
            input_cases: (0..end).step_by(places.max(1)).map(row).collect(),
        });
    }
    (passes, open, own_numbers)
}

/// The number at `column` of the row `row` of a table for [`EachRow`]: two neighbours in a row say
/// together which row it is. Where a row has one number alone, the rows 65,536 places apart are
/// alike.
fn own_word(row: usize, column: usize) -> u32 {
    let of = if column.is_multiple_of(2) {
        row
    } else {
        row >> 16
    };
    // Both halves of a number of 32 bits have it.
    u32::try_from((of + column) & 0xffff).unwrap_or(0) * 0x1_0001
}

/// The row that looks up the row `id` of a table by the port `ids` of `ports`.
fn row_of(name: &str, ids: usize, ports: usize, id: usize) -> InputCase {
    let one = |p| {
        if p == ids {
            PortNumbers::Of(vec![id as f64])
        } else {
            PortNumbers::Held
        }
    };
    InputCase::one(name, &[], (0..ports).map(one).collect())
}

/// The sets with a table of patterns, each [`MOVES`] times with the table moved on: a step that
/// takes an eighth of each row or more has all patterns then, whichever part that is. A model's
/// 131,072 positions would be as many rows, so [`spread`] says which are looked up; the second
/// result is how many are not, of how many, by table. Whether all patterns came is counted in the
/// outputs.
fn moved_on(sets: Vec<Set>, tables: &[Whole]) -> (Vec<Set>, Vec<(usize, usize)>) {
    let moved = |set: &Set, input_cases: Vec<InputCase>, by: u32| {
        let put = set.put.iter().map(|(p, x)| match x {
            PortNumbers::Bits(x) if tables.iter().any(|t| t.port == *p) => {
                // Both halves of a number of 32 bits have the pattern.
                let next = |x: &u32| (x.wrapping_add(by) & 0xffff) * 0x1_0001;
                (*p, PortNumbers::Bits(x.iter().map(next).collect()))
            }
            x => (*p, x.clone()),
        });
        Set {
            put: put.collect(),
            cases: input_cases,
            ..set.clone()
        }
    };
    let (mut out, mut not) = (vec![], vec![]);
    for set in sets {
        let Some(table) = tables
            .iter()
            .find(|t| set.put.iter().any(|(p, _)| t.port == *p))
        else {
            out.push(set);
            continue;
        };
        let (all, set) = (
            set.cases.clone(),
            Set {
                cases: vec![],
                ..set
            },
        );
        let mut seen = BTreeSet::new();
        let part = u32::try_from(table.width.div_ceil(MOVES as usize)).unwrap_or(1);
        for k in 0..MOVES {
            let count = PATTERNS.div_ceil((table.places * table.width).max(1));
            let some = spread(all.len(), count, k as usize);
            seen.extend(some.iter().copied());
            out.push(moved(
                &set,
                some.iter().map(|at| all[*at].clone()).collect(),
                k * part,
            ));
        }
        if seen.len() < all.len() {
            not.push((all.len() - seen.len(), all.len()));
        }
    }
    (out, not)
}

/// **The largest whole number that facts allow**, from what each allows and whether it holds under
/// a guard; and whether no made number may go there. A number under every bound is allowed at each
/// item, whichever guards hold there. But a guard that leaves an item 0 alone says nothing of the
/// others, so the port keeps what the step put there.
#[must_use]
pub fn bound(facts: &[(u64, bool)]) -> (Option<u64>, bool) {
    let zero = |f: &&(u64, bool)| f.1 && f.0 == 0;
    (
        facts.iter().filter(|f| !zero(f)).map(|f| f.0).min(),
        facts.iter().any(|f| zero(&f)),
    )
}

/// A listed mistake: its step, and the row that refused it.
pub type Planted = (usize, &'static Mistake, Option<String>);

/// The unit while it is asked.
struct Asking<'a> {
    on: &'a mut dyn Unit,
    shape: &'a Shape,
    tied: &'a [Tied],
    nodes: Vec<OpNode>,
    members: Vec<Option<usize>>,
    /// The shared ports' numbers now.
    shared: Vec<Option<Vec<f64>>>,
    /// The unit without its steps that only read shared ports ([`Asking::thin`]); nothing before
    /// the first launch, and after a shared port got other numbers.
    thin: Option<Option<Thin>>,
    /// The bytes of the routed experts' matrices, of which each run decodes those that its rows
    /// take; nothing for any other port.
    raw: Vec<Option<Vec<u8>>>,
    /// The matrices that the last group of rows needed, decoded.
    kept: Mutex<Option<Arc<Kept>>>,
    /// The listed mistakes, by step, with the row that refused each.
    mistakes: Vec<Planted>,
    /// By output: the row that refuses what stood there before the run, so that a launch which
    /// writes nothing shows.
    unwritten: Vec<Option<String>>,
    /// The outputs that lie where an input is, each with the items in which the numbers that stood
    /// there would have been refused.
    in_place: Vec<(usize, BTreeSet<usize>)>,
    /// The mistakes that only a row beside another one shows.
    of_two: Vec<(usize, &'static str)>,
    /// Whether two rows lay beside each other in a launch in which the mistakes were made.
    beside: bool,
    reached: Reached,
    /// The items with a judged result.
    judged: BTreeSet<usize>,
    /// The items that store a result.
    live: Vec<usize>,
    /// Whether the unit only moves elements, so that they are held as patterns.
    patterns: bool,
    /// By output, where it is so: which of the [`PATTERNS`] a judged result had.
    had: Vec<Vec<bool>>,
    /// Why no later unit of the run can be asked.
    broken: Option<String>,
    /// Whether an answer of the judge ended a part of the asking early.
    fewer: bool,
    /// How often rows were laid until each item held one.
    rounds: usize,
    /// The steps that take a part of a weight, by the line that says why no row is made for them
    /// ([`of_weights`]).
    of_weights: Vec<String>,
    /// The mistakes, by their places in the list, that changed a number of the exact result in a
    /// judged row, or of which that was not asked at one.
    moved: BTreeSet<usize>,
    /// Those that need a row beside the one that is asked, and were asked of a row that has one.
    asked_beside: BTreeSet<usize>,
    said: Said,
}

/// **Which mistakes had a row**, by the rows' own lists.
#[derive(Clone, Debug, Default)]
pub struct Reached {
    /// Those that a row left out is there for.
    pub left_out: Vec<&'static str>,
    /// Those that a row is there for which was judged.
    pub ran: BTreeSet<&'static str>,
    /// Those that need two rows beside each other, by step, where no two were.
    pub no_neighbour: Vec<(usize, &'static str)>,
    /// No row that starts from a state was judged, so what such rows show is asked of none.
    pub no_state: bool,
    /// Those that left every number of every judged row as it was, by step ([`unmoved`]).
    pub unmoved: Vec<(usize, &'static str)>,
    /// Those that need a row beside the one that is asked, and were asked of the rows that have one
    /// ([`unmoved`]).
    pub beside: Vec<(usize, &'static str)>,
    /// In a unit of several operators, whose rows have no mistakes of their own to name: by step
    /// those that its own row is there for, which came whole in a row that was judged
    /// ([`StepCoverage`]); without a name, that such a row came through a step that only moves
    /// numbers.
    pub brought: BTreeSet<(usize, Option<&'static str>)>,
}

impl Reached {
    /// A row that was judged brings `all`.
    fn brings(&mut self, all: &[StepCoverage]) {
        for brings in all {
            match brings {
                StepCoverage::Own(step, shows) => self
                    .brought
                    .extend(shows.iter().map(|name| (*step, Some(*name)))),
                StepCoverage::Through(step) => _ = self.brought.insert((*step, None)),
            }
        }
    }

    /// Whether a row that is there for the mistake `name` of step `step` was judged.
    fn had_a_row(&self, step: usize, name: &'static str) -> bool {
        self.ran.contains(name)
            || [Some(name), None]
                .iter()
                .any(|x| self.brought.contains(&(step, *x)))
    }
}

/// `row` does not reach the unit, and why. It stays open by its own name, and so do the mistakes
/// that no other row is there for.
pub fn row_left_out(said: &mut Said, reached: &mut Reached, input_case: &InputCase, why: &str) {
    reached.left_out.extend(input_case.shows);
    let line = format!("{}: {why}", input_case.name);
    said.open.push(format!("{OF_A_ROW}{line}"));
    said.left_out.push(line);
}

/// **The rows that `coral_oracle::inputs` could not make for the unit**, each a question that stays
/// open by its name. Rows of all bit patterns alone are left out for good where the unit computes:
/// of a pattern that is no number there is no right result.
pub fn rows_not_made(said: &mut Said, lines: Vec<String>) {
    for line in lines {
        if !line.ends_with(": rows of patterns, in a unit that computes") {
            said.open.push(format!("the row {line}"));
        }
        said.left_out.push(line);
    }
}

/// `items`, as the ranges that they fill.
pub fn ranges_of(items: impl IntoIterator<Item = usize>) -> String {
    let mut all: Vec<Range<usize>> = vec![];
    for i in items {
        match all.last_mut() {
            Some(r) if r.end == i => r.end += 1,
            _ => all.push(i..i + 1),
        }
    }
    let one = |r: &Range<usize>| {
        if r.len() == 1 {
            r.start.to_string()
        } else {
            format!("{} to {}", r.start, r.end - 1)
        }
    };
    all.iter().map(one).collect::<Vec<_>>().join(", ")
}

/// **By row the one that lies beside it in the launch**, by its place in `rows`: `rows` are the
/// items of the rows, `again` the items that hold a row once more, each with the row's place.
/// `None` where the item after holds none of them: nobody knows then what a kernel that reads it
/// gets.
#[must_use]
pub fn neighbours(rows: &[usize], again: &[(usize, usize)]) -> Vec<Option<usize>> {
    let who: BTreeMap<usize, usize> = rows
        .iter()
        .enumerate()
        .map(|(k, item)| (*item, k))
        .chain(again.iter().copied())
        .collect();
    rows.iter()
        .map(|item| who.get(&(item + 1)).copied())
        .collect()
}

/// `f` of each number below `n`, on all cores where `wide` says that each is much work of one core,
/// or that there are many of them: a row of the routed experts is much, and a product with a large
/// matrix uses the cores by itself.
fn map_on_cores<T: Send>(wide: bool, n: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    if wide {
        par_map(n, 1 << 24, f)
    } else {
        (0..n).map(f).collect()
    }
}

/// **The items of a run that are decoded together**, in order: [`AT_ONCE`] at the most, of a pass
/// over a table [`IN_A_PASS`], and no more numbers than [`NUMBERS_AT_ONCE`], but always one.
fn groups(shape: &Shape, windows: &Windows, asked: &[Asked<'_>], pass: bool) -> Vec<Range<usize>> {
    let most = if pass { IN_A_PASS } else { AT_ONCE };
    let size = |a: &Asked<'_>| -> usize {
        let own = shape
            .ports
            .iter()
            .enumerate()
            .filter(|(p, port)| !port.shared && !windows.has(*p));
        own.map(|(_, port)| numbers_at(&port.places[a.item], port.elem))
            .sum()
    };
    let (mut out, mut from, mut held) = (vec![], 0, 0);
    for (k, a) in asked.iter().enumerate() {
        let own = size(a);
        if k > from && (k - from == most || held + own > NUMBERS_AT_ONCE) {
            out.push(from..k);
            (from, held) = (k, 0);
        }
        held += own;
    }
    if from < asked.len() {
        out.push(from..asked.len());
    }
    out
}

/// One item of a run: its number, the row that it holds, and what its result has to be one of.
#[derive(Clone, Copy)]
pub struct Asked<'a> {
    pub item: usize,
    pub row: &'a str,
    pub one_of: &'a [f64],
    /// The mistakes that the row is there for.
    pub shows: &'a [&'static str],
    /// In a unit of several operators: what it brings to which step.
    pub brings: &'a [StepCoverage],
    /// The one that lies beside it, by its place in the run's list ([`neighbours`]).
    pub next: Option<usize>,
}

/// What stood in the memory before a launch, inputs and outputs, and the outputs after it; and the
/// numbers of `was` that several rows read.
struct Stood {
    was: Image,
    left: Image,
    windows: Windows,
}

/// How many numbers the windows of a launch may have together, 8 GB of them. Beyond it each row
/// decodes its own.
const NUMBERS_OF_WINDOWS: usize = 1 << 30;

/// **The numbers of the ports that are lists of members**, by port and in pieces, each decoded once
/// a launch: the rows of a request see the same keys and values but for the newest, and over
/// 131,072 positions one row's own copy is 2 GB. Nothing for a port of which a member may lie in
/// two places, and for one that is no list.
struct Windows(Vec<Option<Pieces>>);

/// Numbers by where they lie, in order.
type Pieces = Vec<(Span, Vec<f64>)>;

impl Windows {
    /// Those of the rows `asked`, whose inputs are in `was`.
    fn of(
        (shape, members): (&Shape, &[Option<usize>]),
        was: &Image,
        asked: &[Asked<'_>],
        patterns: bool,
    ) -> R<Windows> {
        let mut left = NUMBERS_OF_WINDOWS;
        let mut out = vec![];
        for (port, size) in shape.ports.iter().zip(members) {
            let member = size.unwrap_or(0) * port.elem.bytes();
            // A port that all rows share has one place, not one a row.
            if port.shared || member == 0 || port.elem == Elem::Scaled {
                out.push(None);
                continue;
            }
            let lists = each_list(asked.iter().map(|a| &port.places[a.item]));
            let places = || lists.iter().copied().flatten();
            if places().any(|s| s.bytes % member as u64 != 0) {
                out.push(None);
                continue;
            }
            let pieces = joined(places().copied().collect());
            let Some(rest) = left.checked_sub(numbers(&pieces, port.elem)) else {
                out.push(None);
                continue;
            };
            left = rest;
            let one = |k: usize| {
                was.bytes(&pieces[k..=k])
                    .map(|b| read(port.elem, &pieces[k..=k], &b, patterns))
            };
            let cost = numbers(&pieces, port.elem) / pieces.len().max(1);
            let read = par_map(pieces.len(), cost, &one)
                .into_iter()
                .collect::<R<Vec<_>>>()?;
            out.push(Some(pieces.into_iter().zip(read).collect()));
        }
        Ok(Windows(out))
    }

    fn has(&self, port: usize) -> bool {
        self.0.get(port).is_some_and(Option::is_some)
    }

    /// The members of `size` numbers that lie at `of` in port `port`, whose format is `elem`;
    /// `None` for a port that is not here.
    fn members(
        &self,
        port: usize,
        (elem, size): (Elem, usize),
        of: &[Span],
    ) -> R<Option<Members<'_>>> {
        let Some(pieces) = self.0.get(port).and_then(Option::as_ref) else {
            return Ok(None);
        };
        let mut all = vec![];
        for s in of {
            let k = pieces.partition_point(|(x, _)| (x.gpu, x.end()) <= (s.gpu, s.at));
            let part = pieces
                .get(k)
                .filter(|(x, _)| x.gpu == s.gpu && x.at <= s.at)
                .and_then(|(x, held)| {
                    let from = to_usize(s.at - x.at) / elem.bytes();
                    held.get(from..from + to_usize(s.bytes) / elem.bytes())
                });
            let part = part.ok_or_else(|| format!("port {port}: {s:?} was not decoded"))?;
            all.extend(part.chunks(size).map(|values| Term {
                values,
                bounds: &[],
            }));
        }
        Ok(Some(Members(all)))
    }
}

/// The bytes of output `o` at `item`, as the judge takes them.
fn held_out(patterns: bool, of: &Image, o: &Out, item: usize) -> R<Vec<u8>> {
    let bytes = of.bytes(&o.places[item])?;
    Ok(match o.elem {
        // The judge takes a code times its scale as one number.
        Elem::Scaled => coded::read(&o.places[item], &bytes)
            .iter()
            .flat_map(|x| o.elem.encode(*x))
            .collect(),
        _ if patterns => wide(o.elem, &bytes),
        _ => bytes,
    })
}

/// One run of the unit: the rows that are judged; the items that hold one of them once more, each
/// with its place in `rows`; and whether the mistakes are made in it.
struct Launch<'a> {
    rows: Vec<Asked<'a>>,
    again: Vec<(usize, usize)>,
    plant: bool,
    /// It is one of a pass over a table: many rows of little work each, which are judged side by
    /// side.
    pass: bool,
}

/// The set of made numbers that a row's name begins with ([`coral_oracle::inputs`]).
fn set_of(row: &str) -> &str {
    row.split_once(',').map_or(row, |x| x.0)
}

/// How many numbers item `item` has of its own: with an attention those of the keys and the values
/// that it sees are nearly all.
fn own_numbers(shape: &Shape, item: usize) -> usize {
    shape
        .ports
        .iter()
        .filter(|p| !p.shared)
        .map(|p| numbers_at(&p.places[item], p.elem))
        .sum()
}

/// **Whether each set of made numbers was judged at the item that has the most**, `most` numbers:
/// with the names of them all, or as an open question with those that were not.
pub fn sets_at_the_longest(said: &mut Said, most: usize) {
    if said.sets.is_empty() {
        return;
    }
    let of = |there: bool| {
        let all = said.sets.iter().filter(|(_, n)| (**n >= most) == there);
        all.map(|(set, _)| set.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let (there, not) = (of(true), of(false));
    if not.is_empty() {
        said.asked
            .push(format!("{SETS_AT_THE_LONGEST}: {there}, of {most} numbers"));
    } else {
        said.open.push(format!(
            "{SETS_AT_THE_LONGEST}: not {not}, of {most} numbers"
        ));
    }
}

impl Said {
    /// Adds an answer of the kernel's own to the pull of its output. More items that store the same
    /// count once.
    fn pulled(&mut self, answer: &OutputAnswer) {
        let of = self.pulls.entry((answer.output, answer.op)).or_default();
        *of = of.and(answer.pull);
    }

    /// What the judge says of the row `a` where it lies at `item`, and at `copies` items more that
    /// store the same. `had`: by output the patterns that an accepted result had.
    fn told(
        &mut self,
        (shape, patterns): (&Shape, bool),
        a: &Asked<'_>,
        (item, copies): (usize, usize),
        (stored, answers): Answered,
        had: &mut [Vec<bool>],
    ) {
        if let Some(most) = self.sets.get_mut(set_of(a.row)) {
            *most = own_numbers(shape, item).max(*most);
        }
        for (answer, (o, bytes)) in answers.into_iter().zip(shape.outputs.iter().zip(&stored)) {
            let one = bytes.len() / if patterns { 4 } else { o.elem.bytes() };
            self.compared += (one * (1 + copies)) as u64;
            let at = format!(
                "{}, item {item}, output {} ({})",
                a.row, answer.output, answer.op
            );
            self.pulled(&answer);
            for (all, more) in self.by_card.iter_mut().zip([
                answer.by_card.numbers,
                answer.by_card.items,
                answer.by_card.without,
            ]) {
                *all += more;
            }
            if let Some(w) = &answer.worst {
                if self
                    .nearest
                    .as_ref()
                    .is_none_or(|(share, _)| w.share > *share)
                {
                    self.nearest = Some((w.share, format!("{at}, element {}", w.element)));
                }
            }
            let alike = if copies > 0 {
                format!("; {copies} more items with this row store the same")
            } else {
                String::new()
            };
            if let Some((_, why)) = answer.refused {
                let worst = answer.worst.map(|w| {
                    format!(
                        "; the worst is element {}: {} is stored, {} is right, {} is allowed",
                        w.element, w.stored, w.exact, w.allowed
                    )
                });
                self.faults
                    .push(format!("{at}: {why}{}{alike}", worst.unwrap_or_default()));
            } else if !one_of(a, o.elem, bytes) {
                self.faults.push(format!(
                    "{at}: {:?} is none of {:?}{alike}",
                    o.elem.values(bytes),
                    a.one_of
                ));
            } else if let Some(had) = had.get_mut(answer.output) {
                patterns_of(o.elem, bytes).for_each(|x| had[x] = true);
            }
        }
    }
}

/// How many rows of a pass over a table are judged together: the threads start anew for each part.
const IN_A_PASS: usize = 1 << 9;

/// How many numbers come before the made ones begin again: no width of a matrix has a factor in
/// common with it.
const AGAIN: usize = 4099;

/// From how many numbers on a weight is taken for a matrix.
const MATRIX: usize = 1 << 16;

/// **Where the made weights of a unit lie, told without an address**: the pieces of memory that its
/// shared ports take, those that overlap as one, numbered in the order of the ports. The numbers of
/// a made weight go by this place, so two runs of one program make the same ones, though each has
/// its memory elsewhere; and two ports over one piece of memory make the same numbers there. Pieces
/// that only touch stay two: whether two buffers touch is luck.
pub struct Homes {
    /// In order, none over another.
    pieces: Vec<Span>,
    /// By piece its number.
    numbers: Vec<u64>,
}

/// How far the numbers of one piece of memory are from those of the next, in bytes: of the first
/// 4,099 pieces no two begin alike.
const APART: u64 = 4 * 1009;

impl Homes {
    /// Those of `ports`, the places of each.
    pub fn of<'x, P: IntoIterator<Item = &'x Span>>(ports: impl Iterator<Item = P>) -> Homes {
        let order: Vec<Span> = ports.flatten().filter(|s| s.bytes > 0).copied().collect();
        let mut all = order.clone();
        all.sort_unstable();
        let mut pieces: Vec<Span> = vec![];
        for s in all {
            match pieces.last_mut() {
                Some(l) if l.gpu == s.gpu && s.at < l.end() => {
                    l.bytes = l.end().max(s.end()) - l.at
                }
                _ => pieces.push(s),
            }
        }
        let mut homes = Homes {
            numbers: vec![u64::MAX; pieces.len()],
            pieces,
        };
        let mut next = 0;
        for s in &order {
            if let Some(k) = homes.piece(s).filter(|k| homes.numbers[*k] == u64::MAX) {
                (homes.numbers[k], next) = (next, next + 1);
            }
        }
        homes
    }

    /// The piece in which `s` begins, by its place in the list.
    fn piece(&self, s: &Span) -> Option<usize> {
        let after = self
            .pieces
            .partition_point(|p| (p.gpu, p.at) <= (s.gpu, s.at));
        let k = after.checked_sub(1)?;
        let p = &self.pieces[k];
        (p.gpu == s.gpu && s.at < p.end()).then_some(k)
    }

    /// The place of `s`.
    fn place(&self, s: &Span) -> R<u64> {
        let k = self.piece(s).ok_or("a made weight without a home")?;
        Ok(self.numbers[k] * APART + (s.at - self.pieces[k].at))
    }
}

/// The bytes at `of`, one of `homes`, of numbers of format `elem` that stand for a weight. Each
/// place begins elsewhere in them: two matrices alike would hide their exchange. A matrix has
/// numbers of about 0.01, as a checkpoint has: a row that cannot be made over so small ones has to
/// fail here and not on a card first.
///
/// # Errors
/// A weight without a place.
pub fn made(elem: Elem, of: &[Span], homes: &Homes) -> R<Vec<u8>> {
    let mut block = inputs::plain(1_000, 9, AGAIN);
    let first = homes.place(of.first().ok_or("a weight without a place")?)? / 2 % AGAIN as u64;
    block.rotate_left(to_usize(first));
    let size = to_usize(of.iter().map(|s| s.bytes).sum());
    if elem == Elem::Scaled {
        let by = if coded::count(of) < MATRIX { 4.0 } else { 64.0 };
        let mut all: Vec<f64> = block
            .iter()
            .cycle()
            .take(coded::count(of))
            .map(|x| (x + 0.125) / by)
            .collect();
        // The numbers of a block have a size of its own, or all scales would be alike and one taken
        // for another would not show. The block after has another one of 13 sizes, and so has the
        // one below, but where a row has a multiple of 13 blocks.
        let (runs, scales) = of.split_at(of.len() / 2);
        let mut left = &mut all[..];
        for (run, scale) in runs.iter().zip(scales) {
            let (now, rest) = left.split_at_mut(to_usize(run.bytes));
            let own = (7 + homes.place(scale)? / 4 % 13) as f64 / 20.0;
            now.iter_mut().for_each(|x| *x *= own);
            left = rest;
        }
        return coded::written(of, &all);
    }
    let by = if size / elem.bytes() < MATRIX {
        4.0
    } else {
        64.0
    };
    let block: Vec<u8> = block
        .iter()
        .flat_map(|x| elem.encode((x + 0.125) / by))
        .collect();
    let mut all = Vec::with_capacity(size);
    while all.len() < size {
        all.extend_from_slice(&block[..block.len().min(size - all.len())]);
    }
    Ok(all)
}

/// The homes of the unit's shared ports, if any weight is to be made there: a matrix of codes has a
/// piece for each 128 of them, and with a kernel none is made.
pub(super) fn homes(shape: &Shape, wanted: bool) -> Homes {
    Homes::of(
        shape
            .ports
            .iter()
            .filter(|p| wanted && p.shared)
            .filter_map(|p| p.places.first()),
    )
}

/// **Asks one unit**, whose inputs are in place, and puts back what it wrote.
///
/// # Errors
/// Why it has no answer.
pub fn check(on: &mut dyn Unit) -> Result<Said, Stop> {
    asked(on, true)
}

/// **[`check`] with the real step's own numbers alone**: no row that is made for a mistake is laid.
/// So a unit without a fault here is not refused, and not known to be right.
///
/// # Errors
/// Why it has no answer.
pub fn check_own(on: &mut dyn Unit) -> Result<Said, Stop> {
    asked(on, false)
}

/// `with_rows`: with the rows that are made for each listed mistake, and the mistakes themselves.
fn asked(on: &mut dyn Unit, with_rows: bool) -> Result<Said, Stop> {
    let (mut shape, tied) = (on.shape()?, on.tied()?);
    // By item the facts allow another range there, which each row is held to.
    for t in &tied {
        shape
            .ports
            .get_mut(t.port)
            .ok_or_else(|| "a tie of no port".to_string())?
            .largest = None;
        if t.items.len() != shape.items {
            return Err(Stop::NotAsked(format!(
                "port {}: {} ties for {} items",
                t.port,
                t.items.len(),
                shape.items
            )));
        }
    }
    let shape = shape;
    let mut nodes = shape
        .steps
        .iter()
        .map(UnitStep::node)
        .collect::<R<Vec<_>>>()?;
    // A code is a number only by its scale, which stands with it in a place of [`Elem::Scaled`];
    // but for the operator that gives the codes themselves.
    let gives_codes = |o: &Out| {
        let id = |i: usize| nodes.get(i).map(|n| n.op.id());
        matches!(o.of, OpArg::Body(i) if id(i) == Some("coral/mx-codes"))
    };
    if shape.ports.iter().any(|p| p.elem == Elem::E4m3)
        || shape
            .outputs
            .iter()
            .any(|o| o.elem == Elem::E4m3 && !gives_codes(o))
    {
        return Err(Stop::NotAsked("FP8 codes without their scales".into()));
    }
    if let Some(carried) = shape
        .carried
        .clone()
        .or_else(|| runs::of_one_row(&shape, &nodes))
    {
        if !tied.is_empty() {
            return Err(Stop::NotAsked(
                "a port whose words go with another table's, in a unit that keeps a state".into(),
            ));
        }
        // That check asks no mistake about codes that a port holds. Those that the unit makes
        // itself are its last step's result like any other.
        if shape.ports.iter().any(|p| p.elem == Elem::Scaled) {
            return Err(Stop::NotAsked(
                "a port of FP8 codes in a unit that keeps a state".into(),
            ));
        }
        let mut said = runs::check(on, &shape, &carried, with_rows)?;
        said.open.extend(lookups_of_a_layer(&nodes));
        return Ok(said);
    }
    if shape.outputs.is_empty() {
        return Err(Stop::NotAsked(
            "a unit without an output: nothing of it can be judged".into(),
        ));
    }
    let stores = |item: &usize| shape.outputs.iter().all(|o| !o.places[*item].is_empty());
    let live: Vec<usize> = (0..shape.items).filter(stores).collect();
    if live.is_empty() {
        return Err(Stop::NotAsked(
            "no item of the unit stores a result at this step".into(),
        ));
    }
    let part =
        |item: &usize| !stores(item) && shape.outputs.iter().any(|o| !o.places[*item].is_empty());
    if let Some(item) = (0..shape.items).find(part) {
        return Err(Stop::NotAsked(format!(
            "item {item} stores some outputs and others not"
        )));
    }
    let from = Instant::now();
    // The matrices of all routed experts are 6 GB as numbers.
    // A unit that chooses the experts itself has to store which: the judge goes by that.
    let given = |x: &SomeExperts| match x.ids() {
        OpArg::Input(_) => true,
        choice => shape.outputs.iter().any(|o| o.of == choice),
    };
    let experts = SomeExperts::of(&shape.steps, shape.ports.len(), &[0, 1])
        .ok()
        .flatten()
        .filter(given);
    let matrices = |p: usize| experts.as_ref().is_some_and(|x| x.numbers(p).is_some());
    let mut raw = vec![None; shape.ports.len()];
    let (mut shared, mut zeros) = (vec![], vec![]);
    let homes = homes(&shape, !on.kernels_run());
    for (p, port) in shape.ports.iter().enumerate() {
        shared.push(if port.shared {
            let of = port
                .places
                .first()
                .ok_or_else(|| "a shared port without a place".to_string())?;
            let mut bytes = Image::of(on, of.to_vec())?.bytes(of)?;
            // Where no kernel runs the weights are zeros, and nothing shows after a product with
            // zero. Of codes the scales beside them are not.
            let codes = if port.elem == Elem::Scaled {
                coded::count(of)
            } else {
                bytes.len()
            };
            if !on.kernels_run()
                && port.elem.is_floating()
                && bytes[..codes].iter().all(|b| *b == 0)
            {
                zeros.push((of.to_vec(), bytes.split_off(codes)));
                bytes = made(port.elem, of, &homes)?;
            }
            if matrices(p) {
                raw[p] = Some(bytes);
                None
            } else {
                Some(read(port.elem, of, &bytes, false))
            }
        } else {
            None
        });
    }
    let members = members(&nodes, shape.ports.len());
    let first = live[0];
    let elements = |p: &Port| {
        p.places
            .get(if p.shared { 0 } else { first })
            .map_or(0, |of| numbers(of, p.elem))
    };
    let ports: Vec<usize> = shape.ports.iter().map(elements).collect();
    let whole = tables(&shape, &nodes);
    let tables: Vec<usize> = whole.iter().map(|t| t.port).collect();
    let given = Given {
        live: &live,
        requests: &shape.requests,
        ports: &shape.ports,
        shared: &shared,
        raw: &raw,
        members: &members,
        items: live.len(),
        tables: &tables,
        absent: &shape.absent,
    };
    let together: Vec<bool> = (0..shape.ports.len())
        .map(|p| given.two_end_together(p))
        .collect();
    let texts: Vec<(usize, usize)> = (0..shape.ports.len())
        .map(|p| (given.followed(p), given.longest(p)))
        .collect();
    spent("the shared ports read", from);
    let from = Instant::now();
    let mut joined_rows = if with_rows {
        cases(&shape.steps, &ports, &given)?
    } else {
        JoinedCases::default()
    };
    let (sets, not_looked_up) = moved_on(joined_rows.sets, &whole);
    // The first set shows nearly all mistakes, and those of one row the last ones. What is still
    // open is asked of each row of a set, so the sets of many rows, load for a kernel that works by
    // expert, come after them: for 2,048 rows of the experts these would ask in vain for many
    // minutes.
    let (few, many): (Vec<_>, Vec<_>) = sets
        .into_iter()
        .enumerate()
        .partition(|(k, set)| *k == 0 || set.cases.len() == 1);
    joined_rows.sets = few.into_iter().chain(many).map(|x| x.1).collect();
    let counts: Vec<(usize, usize)> = joined_rows
        .sets
        .iter()
        .map(|s| (s.cases.len(), s.beside.len()))
        .collect();
    spent(
        &format!("the rows made: sets of (judged, beside) {counts:?}"),
        from,
    );
    let bits = |x: &PortNumbers| matches!(x, PortNumbers::Bits(_));
    let some_rows = if with_rows {
        some_rows(&shape, &nodes, &tables)
    } else {
        vec![]
    };
    let patterns = !some_rows.is_empty()
        || joined_rows.sets.iter().any(|s| {
            s.put.iter().any(|(_, x)| bits(x))
                || s.cases.iter().flat_map(|r| &r.items).flatten().any(bits)
        });
    if patterns {
        // What stands in the shared ports is moved too, so it is read again as patterns.
        for (port, numbers) in shape
            .ports
            .iter()
            .zip(&mut shared)
            .filter(|(p, _)| p.shared)
        {
            let of = &port.places[0];
            let replaced = zeros.iter().any(|z| z.0[..] == of[..]);
            let bytes = if replaced {
                made(port.elem, of, &homes)?
            } else {
                Image::of(on, of.to_vec())?.bytes(of)?
            };
            *numbers = None;
            *numbers = Some(read(port.elem, of, &bytes, true));
        }
        nodes.iter_mut().for_each(|n| n.format = None);
        let moved = shape
            .ports
            .iter()
            .enumerate()
            .filter(|(p, port)| port.elem != Elem::I64 || !only_ids(&nodes, *p));
        let mut sizes = moved
            .map(|(_, port)| port.elem)
            .chain(shape.outputs.iter().map(|o| o.elem));
        if let Some(elem) = sizes.find(|e| ![2, 4].contains(&e.bytes())) {
            return Err(Stop::NotAsked(format!(
                "patterns of numbers of {} bytes ({elem:?})",
                elem.bytes()
            )));
        }
    }
    let common: Vec<bool> = shape.ports.iter().map(|p| p.shared).collect();
    let listed = |n: u64| {
        if with_rows {
            mistakes_over(&shape.steps, shape.said(&common), n)
        } else {
            Ok(vec![])
        }
    };
    let mut mistakes = listed(shape.items as u64)?;
    let alone = listed(1)?;
    let of_one = |j: usize, name: &str| alone.iter().any(|(k, m)| *k == j && m.name == name);
    let mut of_two: Vec<_> = mistakes
        .iter()
        .filter(|(j, m)| !of_one(*j, m.name))
        .map(|(j, m)| (*j, m.name))
        .collect();
    // Those of a group, which a row shows by the one beside it.
    let groups = if with_rows {
        in_groups(&shape.steps, &|p| together.get(p) == Some(&true))
    } else {
        vec![]
    };
    of_two.extend(groups.iter().map(|(j, m)| (*j, m.name)));
    mistakes.extend(groups);
    // Those of a row before the last one of a long text, which it shows by the one behind it, and
    // those of a long window.
    if with_rows {
        let of = |p: usize| texts.get(p).copied().unwrap_or_default();
        let before = before_the_last(&shape.steps, &|p| of(p).0);
        of_two.extend(before.iter().map(|(j, m)| (*j, m.name)));
        mistakes.extend(before);
        mistakes.extend(of_a_long_window(&shape.steps, &|p| of(p).1));
    }
    // Those that only a product over codes has, which one item shows.
    let codes = |p: usize| shape.ports.get(p).is_some_and(|p| p.elem == Elem::Scaled);
    if with_rows {
        mistakes.extend(over_codes(&shape.steps, &codes));
    }
    let mistakes = mistakes.into_iter().map(|(j, m)| (j, m, None)).collect();
    let ports = || {
        shape
            .ports
            .iter()
            .filter(|p| !p.shared)
            .flat_map(|p| each_list(&p.places))
            .flatten()
    };
    let others = tied.iter().flat_map(|t| t.items.iter().map(|x| &x.other));
    let results = shape.outputs.iter().flat_map(|o| o.places.iter().flatten());
    let before = Image::of(on, ports().chain(results).chain(others).copied().collect())?;
    let mut said = Said::default();
    // Where a lookup's table has all patterns the steps after it get them from there.
    // A step whose numbers all come from tables with patterns has its own counted in the outputs
    // ([`Asking::end`]). A line begins with the step's number.
    let written: Vec<usize> = tables
        .iter()
        .copied()
        .chain(some_rows.iter().map(|x| x.table))
        .collect();
    let of_table = |line: &String| {
        let step = line.split(' ').next().and_then(|n| n.parse().ok());
        // The oracle writes numbers alone into a lookup's table; the patterns come from what is
        // written here.
        let of_a_lookup = [
            ": operator ",
            ": only numbers are written into the table of the lookup ",
        ];
        line.contains(" every-pattern")
            && of_a_lookup.iter().any(|x| line.contains(x))
            && step.is_some_and(|j| from_tables(&nodes, &OpArg::Body(j), &written))
    };
    let (of_weights, others) = joined_rows
        .left_out
        .iter()
        .cloned()
        .partition::<Vec<String>, _>(|line| {
            let step = line.split(' ').next().and_then(|n| n.parse().ok());
            line.ends_with(OF_A_WEIGHT)
                && step.is_some_and(|j| !shape.outputs.iter().any(|o| moves(&nodes, &o.of, j)))
        });
    let (by_table, not_made) = others.into_iter().partition::<Vec<String>, _>(of_table);
    said.left_out.extend(
        by_table
            .into_iter()
            .map(|line| format!("{line}; its patterns are counted in the outputs")),
    );
    rows_not_made(&mut said, not_made);
    let of_words = some_rows
        .iter()
        .map(|x| (x.rows - x.count, x.rows))
        .filter(|x| x.0 > 0);
    for (not, all) in not_looked_up.into_iter().chain(of_words) {
        said.open.push(format!(
            "rows of a table: {not} of {all} were not looked up with bit patterns"
        ));
    }
    let written = if patterns { &tables[..] } else { &[] };
    let (mut passes, no_pass, own_numbers) = passes(&shape, &nodes, written, &shared);
    if !with_rows {
        passes.clear();
    }
    said.open.extend(no_pass);
    said.left_out.extend(own_numbers);
    let only_moved = |o: &Out| o.elem.is_floating() && !computed(&nodes, &o.of);
    if !patterns && nodes.iter().all(|n| n.format.is_none()) && shape.outputs.iter().any(only_moved)
    {
        said.open.push(
            "every-pattern: the unit only moves numbers, and no row of bit patterns reaches it"
                .into(),
        );
    }
    let unwritten = vec![None; shape.outputs.len()];
    let all_in = joined(
        shape
            .ports
            .iter()
            .flat_map(|p| each_list(&p.places))
            .flatten()
            .copied()
            .collect(),
    );
    let lies_in = |o: &usize| {
        let all = joined(shape.outputs[*o].places.iter().flatten().copied().collect());
        without(&all, &all_in) != all
    };
    let in_place = (0..shape.outputs.len())
        .filter(lies_in)
        .map(|o| (o, BTreeSet::new()))
        .collect();
    if experts.is_some() && live.len() < OF_THE_STEP {
        said.left_out.push(format!(
            "load for a kernel that works by expert: none is made for {} rows",
            live.len()
        ));
    }
    let mut asking = Asking {
        on,
        shape: &shape,
        tied: &tied,
        nodes,
        members,
        shared,
        thin: None,
        raw,
        kept: Mutex::new(None),
        mistakes,
        unwritten,
        in_place,
        of_two,
        beside: false,
        reached: Reached::default(),
        judged: BTreeSet::new(),
        live,
        patterns,
        had: if patterns {
            vec![vec![false; PATTERNS]; shape.outputs.len()]
        } else {
            vec![]
        },
        broken: None,
        fewer: false,
        rounds: 0,
        of_weights,
        moved: BTreeSet::new(),
        asked_beside: BTreeSet::new(),
        said,
    };
    let ran = asking
        .stand_in(&zeros, true)
        .and_then(|()| asking.all(&before, &joined_rows.sets, &some_rows, &passes));
    let at_the_end = asking.on.place("the end", asking.fewer || ran.is_err());
    let back = at_the_end
        .and_then(|()| before.write(asking.on))
        .and_then(|()| asking.stand_in(&zeros, false));
    let broken = asking.broken.take();
    let later = !asking.on.judged_now() && broken.is_none() && back.is_ok();
    if later {
        // Also where a call of the way ended it: the judge comes to the same place, and may know a
        // fault before it.
        return Err(Stop::Later);
    }
    ended(&mut asking.said, ran, back, broken)?;
    Ok(asking.end())
}

/// Room for `ports` ports in each item's own numbers: those after its own are shared ones.
fn widen(held: &mut [ItemNumbers], ports: usize) {
    held.iter_mut()
        .for_each(|own| own.resize(ports.max(own.len()), vec![]));
}

/// An item's inputs as the oracle takes them: a shared port's numbers, or the item's own, cut into
/// members where the operator takes a list of them.
fn operands<'x>(
    shared: &'x [Option<Vec<f64>>],
    own: &'x [Vec<f64>],
    members: &[Option<usize>],
) -> UnitInputs<'x> {
    let mut all = Vec::with_capacity(own.len());
    for ((shared, own), size) in shared.iter().zip(own).zip(members) {
        let x: &'x [f64] = shared.as_deref().unwrap_or(own);
        // A list may have no member, a tensor is one.
        let size = size.unwrap_or(x.len()).max(1);
        all.push(Members(
            x.chunks(size)
                .map(|values| Term {
                    values,
                    bounds: &[],
                })
                .collect(),
        ));
    }
    UnitInputs(all)
}

/// [`operands`] of item `item` of `shape`, whose lists come from `windows` where these have them.
fn operands_at<'x>(
    (shape, windows, item): (&Shape, &'x Windows, usize),
    shared: &'x [Option<Vec<f64>>],
    own: &'x [Vec<f64>],
    members: &[Option<usize>],
) -> R<UnitInputs<'x>> {
    let mut all = operands(shared, own, members);
    for ((p, port), size) in shape.ports.iter().enumerate().zip(members) {
        // A port that every item reads has one place.
        let Some(size) = size.filter(|_| windows.has(p)) else {
            continue;
        };
        if let Some(of) = windows.members(p, (port.elem, size), &port.places[item])? {
            all.0[p] = of;
        }
    }
    Ok(all)
}

/// [`operands_at`] of each of the rows `some`, whose own numbers are `held`.
fn operands_of<'x>(
    (shape, windows, some): (&Shape, &'x Windows, &[Asked<'_>]),
    shared: &'x [Option<Vec<f64>>],
    held: &'x [ItemNumbers],
    members: &[Option<usize>],
) -> R<Vec<UnitInputs<'x>>> {
    let one = |(a, own): (&Asked<'_>, &'x ItemNumbers)| {
        operands_at((shape, windows, a.item), shared, own, members)
    };
    some.iter().zip(held).map(one).collect()
}

/// **A unit of routed experts over those that some rows take**, with the numbers of its shared
/// ports.
struct Cut {
    steps: Vec<UnitStep>,
    nodes: Vec<OpNode>,
    shared: Vec<Option<Vec<f64>>>,
    members: Vec<Option<usize>>,
}

/// **The experts' matrices that one group of rows needed, kept for the next one**
/// ([`Asking::cut`]). To decode 64 experts is 550 million numbers, and in a step of 8,192 rows each
/// group of 32 rows takes nearly all of them.
struct Kept {
    /// Which experts are here; `None`: all of them.
    some: Option<SomeExperts>,
    cut: Cut,
    /// The same without the steps that give every item the same.
    thin: Thin,
}

impl Kept {
    /// Whether it has each of `experts`.
    fn has(&self, experts: &[usize]) -> bool {
        self.some
            .as_ref()
            .is_none_or(|some| experts.iter().all(|e| some.kept().contains(e)))
    }
}

/// How many numbers of the experts' matrices may be kept beside those that a group needs itself, 8
/// GB of them: so many as the 32 rows of a group need at once in the models that we have.
const NUMBERS_KEPT: usize = 1 << 30;

/// How many experts' matrices of a port are decoded at one time.
const PARTS_AT_ONCE: usize = 16;

/// **A unit without the steps that give every item the same**, such as the slices of the experts'
/// matrices or of the vocabulary's: each result is one shared port more. To work these out again
/// for each item is most of the time: 300 MB are copied for a row that needs 27 million products.
struct Thin {
    cut: Cut,
    /// By step of the whole unit its place here; nothing for one that is gone.
    at: Vec<Option<usize>>,
}

/// What the step of this number chose for each of some rows, whose own numbers are given: for a
/// unit that takes the experts itself.
type Chosen<'a> = &'a dyn Fn(usize, &[ItemNumbers]) -> R<Vec<Vec<f64>>>;

/// A unit's steps, the numbers of its shared ports, and the members of each port.
type UnitParts<'a> = (&'a [UnitStep], &'a [Option<Vec<f64>>], &'a [Option<usize>]);

/// The numbers of a unit's shared ports, and the unit without the steps that only read these, where
/// it has such steps.
type Common<'a> = (&'a [Option<Vec<f64>>], Option<&'a Thin>);

impl Cut {
    fn whole(&self) -> UnitParts<'_> {
        (&self.steps, &self.shared, &self.members)
    }
}

impl Thin {
    /// The unit of `whole`, by its steps, the numbers of its shared ports and their members; a step
    /// that one of the unit's `outputs` holds stays.
    fn of(whole: UnitParts<'_>, outputs: &[UnitOutput]) -> R<Thin> {
        let (whole_steps, given, members) = whole;
        let (mut more, mut members) = (vec![], members.to_vec());
        let (mut steps, mut at, mut port) = (vec![], vec![], vec![]);
        for (j, step) in whole_steps.iter().enumerate() {
            // Where each operand stands here: a port, or a step that stays.
            let arg = |a: &OpArg| match *a {
                OpArg::Input(p) => OpArg::Input(p),
                OpArg::Body(b) => port[b],
            };
            let args: Vec<OpArg> = step.args.iter().map(arg).collect();
            let numbers = |a: &OpArg| match *a {
                OpArg::Input(p) if p < given.len() => given[p].as_deref(),
                OpArg::Input(p) => more.get(p - given.len()).map(Vec::as_slice),
                OpArg::Body(_) => None,
            };
            let same: Option<Vec<&[f64]>> = args.iter().map(numbers).collect();
            let step = UnitStep {
                id: step.id.clone(),
                words: step.words.clone(),
                args,
            };
            // A step that computes stays: a kernel may round it, and the judge gives it room for
            // that.
            let moves = step.node()?.format.is_none();
            match same.filter(|_| moves && outputs.iter().all(|o| o.of != OpArg::Body(j))) {
                Some(same) => {
                    let alone = UnitStep {
                        args: (0..same.len()).map(OpArg::Input).collect(),
                        ..step
                    };
                    let made = stored(
                        &[alone],
                        &[UnitInputs::of_tensors(&same)],
                        &[None],
                        Hidden::Kept,
                        None,
                    )?;
                    let made = made
                        .into_iter()
                        .next()
                        .and_then(|m| m.0.into_iter().next())
                        .ok_or("a step without a result")?;
                    port.push(OpArg::Input(given.len() + more.len()));
                    more.push(made.values);
                    members.push(None);
                    at.push(None);
                }
                None => {
                    port.push(OpArg::Body(steps.len()));
                    at.push(Some(steps.len()));
                    steps.push(step);
                }
            }
        }
        // What nobody reads here any more is not kept twice.
        let read = |p: usize| {
            steps
                .iter()
                .any(|s: &UnitStep| s.args.contains(&OpArg::Input(p)))
        };
        let given_here = given.iter().enumerate().map(|(p, x)| {
            if read(p) {
                x.clone()
            } else {
                x.as_ref().map(|_| vec![])
            }
        });
        let more_here = more
            .into_iter()
            .enumerate()
            .map(|(k, x)| Some(if read(given.len() + k) { x } else { vec![] }));
        let shared = given_here.chain(more_here).collect();
        let nodes = steps.iter().map(UnitStep::node).collect::<R<_>>()?;
        Ok(Thin {
            cut: Cut {
                steps,
                nodes,
                shared,
                members,
            },
            at,
        })
    }

    /// The unit's outputs, by the steps here.
    fn outputs(&self, of: &[UnitOutput]) -> R<Vec<UnitOutput>> {
        let one = |o: &UnitOutput| match o.of {
            OpArg::Input(_) => Ok(*o),
            OpArg::Body(j) => Ok(UnitOutput {
                of: OpArg::Body(self.at[j].ok_or("an output of no step")?),
                ..*o
            }),
        };
        of.iter().map(one).collect()
    }
}

/// **A unit as it is judged**: whole, or without the steps that give every item the same.
#[derive(Clone, Copy)]
pub struct Form<'a> {
    pub steps: &'a [UnitStep],
    pub nodes: &'a [OpNode],
    pub inputs: &'a [UnitInputs<'a>],
    pub outputs: &'a [UnitOutput],
}

impl Asking<'_> {
    /// The unit over the experts that the items take whose numbers `held` has, by item and port:
    /// each gets its picks in the new numbers as one port more. `None` for a unit without routed
    /// experts. Where the unit takes the experts itself, `chosen` says which.
    fn cut(
        &self,
        shared: &[Option<Vec<f64>>],
        held: &mut [ItemNumbers],
        chosen: Chosen<'_>,
    ) -> R<Option<Arc<Kept>>> {
        if self.raw.iter().all(Option::is_none) {
            return Ok(None);
        }
        let ports = self.shape.ports.len();
        let of = |taken: &[usize]| SomeExperts::of(&self.shape.steps, ports, taken);
        let ids: Vec<Vec<f64>> = match of(&[0, 1])?
            .ok_or("the experts are not found a second time")?
            .ids()
        {
            OpArg::Input(p) => held.iter().map(|h| h[p].clone()).collect(),
            OpArg::Body(j) => {
                // A stored word may name no expert, which the judge refuses at the choice. It is
                // none for the products too.
                let experts = self.shape.steps[j].words[0] as f64;
                let known = |e: f64| if (0.0..experts).contains(&e) { e } else { -1.0 };
                let mut all = chosen(j, held)?;
                all.iter_mut().flatten().for_each(|e| *e = known(*e));
                all
            }
        };
        // A number below 0 names no expert.
        let named = ids
            .iter()
            .flatten()
            .map(|e| int_at(*e))
            .collect::<R<Vec<i64>>>()?;
        let mut taken: Vec<usize> = named
            .into_iter()
            .filter_map(|e| usize::try_from(e).ok())
            .collect();
        taken.sort_unstable();
        taken.dedup();
        let mut last = self
            .kept
            .lock()
            .map_err(|_| "a thread broke off with the experts' matrices")?;
        let kept = match last.as_ref().filter(|kept| kept.has(&taken)) {
            Some(kept) => Arc::clone(kept),
            None => {
                let before = last.take();
                let own = of(&taken)?;
                // With those of the group before, so that a long step soon has all that it takes.
                let both = match before.as_ref().and_then(|kept| kept.some.as_ref()) {
                    Some(some) => {
                        let mut both = [&taken[..], some.kept()].concat();
                        both.sort_unstable();
                        both.dedup();
                        Some(of(&both)?)
                            .filter(|both| self.numbers_of(both.as_ref()) <= NUMBERS_KEPT)
                    }
                    None => None,
                };
                // Gone before the next ones are decoded: the two do not stand here at once.
                drop(before);
                let made = Arc::new(self.keep(shared, both.unwrap_or(own))?);
                *last = Some(Arc::clone(&made));
                made
            }
        };
        if let Some(some) = &kept.some {
            for (item, ids) in held.iter_mut().zip(&ids) {
                item.push(some.picks(ids)?);
            }
        }
        Ok(Some(kept))
    }

    /// How many numbers of the experts' matrices `some` has.
    fn numbers_of(&self, some: Option<&SomeExperts>) -> usize {
        let raw = self
            .raw
            .iter()
            .enumerate()
            .filter(|(_, bytes)| bytes.is_some());
        raw.map(|(p, _)| {
            let port = &self.shape.ports[p];
            match some.and_then(|some| some.numbers(p)) {
                Some(parts) => parts.iter().map(|part| part.len()).sum(),
                None => numbers(&port.places[0], port.elem),
            }
        })
        .sum()
    }

    /// The unit over the experts of `some`, their matrices decoded, one part a core.
    fn keep(&self, shared: &[Option<Vec<f64>>], some: Option<SomeExperts>) -> R<Kept> {
        let (mut shared, mut members) = (shared.to_vec(), self.members.clone());
        for (p, bytes) in self
            .raw
            .iter()
            .enumerate()
            .filter_map(|(p, b)| Some((p, b.as_ref()?)))
        {
            let (elem, of) = (self.shape.ports[p].elem, &self.shape.ports[p].places[0]);
            let whole = 0..numbers(of, elem);
            let parts = some
                .as_ref()
                .and_then(|x| x.numbers(p))
                .unwrap_or(std::slice::from_ref(&whole));
            let mut all = Vec::with_capacity(parts.iter().map(|part| part.len()).sum());
            // Some at a time, so that a port does not stand here twice.
            for some in parts.chunks(PARTS_AT_ONCE) {
                let one = |k: usize| decoded_part(elem, of, bytes, &some[k]);
                for part in map_on_cores(true, some.len(), &one) {
                    all.extend(part?);
                }
            }
            shared[p] = Some(all);
        }
        let steps = match &some {
            None => self.shape.steps.clone(),
            Some(some) => {
                shared.push(None);
                members.push(None);
                some.steps().to_vec()
            }
        };
        let nodes = steps.iter().map(UnitStep::node).collect::<R<_>>()?;
        let cut = Cut {
            steps,
            nodes,
            shared,
            members,
        };
        let thin = Thin::of(cut.whole(), &self.outputs())?;
        Ok(Kept { some, cut, thin })
    }

    /// Writes the made weights over the places `zeros`, or again what stood there: zeros, and the
    /// scales of codes, which come with their place.
    fn stand_in(&mut self, zeros: &[(Vec<Span>, Vec<u8>)], put: bool) -> R<()> {
        let homes = homes(self.shape, !zeros.is_empty());
        for (port, of) in self
            .shape
            .ports
            .iter()
            .filter_map(|p| Some((p, p.places.first()?)))
        {
            if let Some((_, scales)) = zeros.iter().find(|z| port.shared && z.0[..] == of[..]) {
                let size = to_usize(of.iter().map(|s| s.bytes).sum());
                let was = || [vec![0; size - scales.len()], scales.clone()].concat();
                self.write_all(
                    of,
                    &if put {
                        made(port.elem, of, &homes)?
                    } else {
                        was()
                    },
                )?;
            }
        }
        Ok(())
    }

    fn all(
        &mut self,
        before: &Image,
        sets: &[Set],
        some_rows: &[SomeRows],
        passes: &[EachRow],
    ) -> R<()> {
        for (n, set) in sets.iter().enumerate() {
            let mut kept = vec![];
            let ran = self
                .put_shared(&set.put, &mut kept)
                .and_then(|()| self.rows(before, &set.cases, &set.beside));
            self.on.place(&format!("set {n} goes back"), ran.is_err())?;
            // Also after an error, and the last one first: a port may be written twice.
            while let Some(k) = kept.pop() {
                if let Err(why) = self.write_part(k.port, k.from, &k.at, &k.was) {
                    self.broken
                        .get_or_insert(format!("a shared port is not put back: {why}"));
                }
            }
            ran?;
            if let Some(why) = &self.broken {
                return Err(why.clone());
            }
        }
        let times = if self.shape.steps.len() > 1 { MOVES } else { 1 };
        for of in some_rows {
            for k in 0..times {
                self.by_some_rows(before, of, k)?;
            }
        }
        // Where no kernel runs nobody made what the units before this one leave, so an item may
        // hold no numbers.
        let stands = if self.on.kernels_run() {
            before.clone()
        } else {
            runs::numbered(self.shape, before)?
        };
        passes
            .iter()
            .enumerate()
            .try_for_each(|(n, of)| self.each_row(&stands, of, n))?;
        // The real step.
        match self.own(&stands) {
            // What only a kernel before this unit makes, such as the number of an expert, is no
            // number of the model there.
            Err(why) if !self.on.kernels_run() && self.broken.is_none() => {
                self.said.left_out.push(format!("{OWN_ROW}: {why}"));
                self.fewer = true;
                Ok(())
            }
            ran => ran,
        }
    }

    /// The real step's own numbers: its ends, in which the mistakes are made too, and each item
    /// that no launch has judged yet.
    fn own(&mut self, stands: &Image) -> R<()> {
        let n = self.live.len();
        let ends = |k: &usize| *k < OF_THE_STEP / 2 || *k + OF_THE_STEP / 2 >= n;
        let first: Vec<usize> = (0..n).filter(ends).map(|k| self.live[k]).collect();
        stands.write(self.on)?;
        self.once(&of_the_step(&first, true))?;
        // Each item that no launch has judged yet, with its own numbers.
        let mut left = NUMBERS_OF_THE_STEP;
        let mut rest = vec![];
        for item in self.live.iter().filter(|item| !self.judged.contains(item)) {
            let ports = self.shape.ports.iter().filter(|p| !p.shared);
            let own: usize = ports.map(|p| numbers(&p.places[*item], p.elem)).sum();
            let Some(now) = left.checked_sub(own) else {
                break;
            };
            left = now;
            rest.push(*item);
        }
        if !rest.is_empty() {
            stands.write(self.on)?;
            self.once(&of_the_step(&rest, false))?;
        }
        Ok(())
    }

    /// Writes the rows `of` of a table with bit patterns, moved on `k` times, looks each of them
    /// up, and puts them back.
    fn by_some_rows(&mut self, before: &Image, of: &SomeRows, k: u32) -> R<()> {
        let port = &self.shape.ports[of.table];
        let part = u32::try_from(of.width.div_ceil(MOVES as usize)).unwrap_or(1);
        let codes = (k * part..)
            .take(of.count * of.width)
            .map(|x| (x & 0xffff) * 0x1_0001)
            .collect();
        let new = encoded(port.elem, &port.places[0], &PortNumbers::Bits(codes))?;
        let from = of.first * of.width;
        let at = part_of(
            &port.places[0],
            (from * port.elem.bytes()) as u64,
            new.len() as u64,
        )?;
        let was = Image::of(self.on, at.clone())?.bytes(&at)?;
        let row = |id| row_of("patterns-in-the-table", of.ids, self.shape.ports.len(), id);
        let input_cases: Vec<InputCase> = (of.first..of.first + of.count).rev().map(row).collect();
        let ran = self
            .write_part(of.table, from, &at, &new)
            .and_then(|()| self.rows(before, &input_cases, &[]));
        self.on.place(
            &format!("rows {from} of table {} go back, {k}", of.table),
            ran.is_err(),
        )?;
        if let Err(why) = self.write_part(of.table, from, &at, &was) {
            self.broken
                .get_or_insert(format!("the rows of a table are not put back: {why}"));
            return Err(why);
        }
        ran
    }

    /// The pass over each row of a table: every launch has other rows, no mistake is made in it,
    /// and none is laid twice. The first launch with a fault is the last one.
    fn each_row(&mut self, before: &Image, of: &EachRow, n: usize) -> R<()> {
        let (mut kept, had) = (vec![], self.said.faults.len());
        let ran = self
            .put_shared(of.put.as_slice(), &mut kept)
            .and_then(|()| self.each_row_once(before, &of.input_cases));
        self.on.place(
            &format!("pass {n} goes back"),
            ran.is_err() || self.said.faults.len() > had,
        )?;
        while let Some(k) = kept.pop() {
            if let Err(why) = self.write_part(k.port, k.from, &k.at, &k.was) {
                self.broken
                    .get_or_insert(format!("a shared port is not put back: {why}"));
                return Err(why);
            }
        }
        ran
    }

    fn each_row_once(&mut self, before: &Image, input_cases: &[InputCase]) -> R<()> {
        let from = Instant::now();
        let Some([first]) = input_cases.first().map(|input_case| &input_case.items[..]) else {
            return Ok(());
        };
        let takes = self
            .live
            .iter()
            .copied()
            .filter(|item| self.fits_at(first, *item).is_ok());
        let takes: Vec<usize> = takes.collect();
        let fits = input_cases
            .iter()
            .try_for_each(|row| self.fits(&row.items[0]));
        let why = match fits {
            Err(why) => Some(why),
            Ok(()) => takes.is_empty().then(|| "no item takes one".into()),
        };
        if let Some(why) = why {
            self.said.open.push(format!(
                "each row of a table: not each of {} was looked up: {why}",
                input_cases.len()
            ));
            return Ok(());
        }
        let (had, mut done) = (self.said.faults.len(), 0);
        // Where the matrices of routed experts are read, each launch decodes those that its rows
        // take.
        let alone = self.raw.iter().any(Option::is_some);
        let mut waiting = vec![];
        for some in input_cases.chunks(takes.len()) {
            let own: Vec<(usize, &InputCase)> = takes.iter().copied().zip(some).collect();
            let launch = match self.laid(before, vec![], &own, vec![], false) {
                Ok(launch) => launch,
                // What ran before is judged first: a wrong row among it is told, whatever ends the
                // pass.
                Err(why) => return self.judge_pass(&waiting).and(Err(why)),
            };
            done += own.len();
            if alone {
                self.once(&launch)?;
            } else {
                let thin = self.shared_steps()?;
                let shared = std::mem::take(&mut self.shared);
                let stood = self.stood((&shared, thin.as_ref()), &launch);
                self.shared = shared;
                self.thin = Some(thin);
                match stood {
                    Ok(stood) => waiting.push((launch, stood)),
                    Err(why) => return self.judge_pass(&waiting).and(Err(why)),
                }
                if done < input_cases.len() && waiting.len() * takes.len() < IN_A_PASS {
                    continue;
                }
                self.judge_pass(&waiting)?;
                waiting.clear();
            }
            if self.said.faults.len() > had {
                break;
            }
        }
        spent(
            &format!(
                "{done} of {} rows of a table looked up once, {} a launch",
                input_cases.len(),
                takes.len()
            ),
            from,
        );
        Ok(())
    }

    fn write_all(&mut self, of: &[Span], bytes: &[u8]) -> R<()> {
        let mut left = bytes;
        let mut all = Vec::with_capacity(of.len());
        for s in of {
            let (now, rest) = left.split_at(to_usize(s.bytes));
            all.push((*s, now));
            left = rest;
        }
        // In one copy: a matrix of codes has a span for each 128 of them and one for their scale.
        self.on.put_each(&all)
    }

    /// Writes a set's shared ports; `kept` gets what stood there, before each write.
    fn put_shared(&mut self, put: &[(usize, PortNumbers)], kept: &mut Vec<KeptPart>) -> R<()> {
        // All is looked at before anything is written.
        let mut all = vec![];
        for (p, x) in put {
            let port = self.shape.ports.get(*p).filter(|q| q.shared && !q.still);
            let port = port.ok_or_else(|| format!("port {p} is not one that a set may write"))?;
            let (from, at, bytes) =
                placed(port.elem, &port.places[0], x).map_err(|why| format!("port {p}: {why}"))?;
            all.push((*p, from, at, bytes));
        }
        for (port, from, at, bytes) in all {
            let was = Image::of(self.on, at.clone())?.bytes(&at)?;
            kept.push(KeptPart {
                port,
                from,
                at: at.clone(),
                was,
            });
            self.write_part(port, from, &at, &bytes)?;
        }
        Ok(())
    }

    /// Writes the part `at` of a shared port, from its element `from` on, reads it back, and holds
    /// the port's numbers to it.
    fn write_part(&mut self, p: usize, from: usize, at: &[Span], bytes: &[u8]) -> R<()> {
        self.write_all(at, bytes)?;
        if Image::of(self.on, at.to_vec())?.bytes(at)? != bytes {
            return Err(format!(
                "port {p}: other bytes stand there than were written"
            ));
        }
        let elem = self.shape.ports[p].elem;
        // They hold what stood there before.
        self.kept = Mutex::new(None);
        if let Some(raw) = &mut self.raw[p] {
            if elem == Elem::Scaled {
                return coded::lay(raw, &self.shape.ports[p].places[0], from, bytes);
            }
            let first = from * elem.bytes();
            raw.get_mut(first..first + bytes.len())
                .ok_or("a part behind the port's end")?
                .copy_from_slice(bytes);
            return Ok(());
        }
        self.thin = None;
        let new = read(elem, at, bytes, self.patterns);
        let held = self.shared[p]
            .as_mut()
            .ok_or("a shared port without numbers")?;
        held.get_mut(from..from + new.len())
            .ok_or("a part behind the port's end")?
            .copy_from_slice(&new);
        Ok(())
    }

    /// The rows over the live items, as many at a time as there are. A row of an attention is made
    /// for its own item. With load beside them the rows are the last ones, and nobody judges the
    /// load. All other rows are laid again and again until each live item holds one: a kernel may
    /// be wrong in one row of the middle alone.
    fn rows(&mut self, before: &Image, input_cases: &[InputCase], beside: &[Ports]) -> R<()> {
        beside
            .iter()
            .try_for_each(|ports| self.fits(ports))
            .map_err(|why| format!("the load beside the rows: {why}"))?;
        let live = self.live.clone();
        let by_item = self
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Attention(_) | Op::AttendLatent(_)));
        if by_item {
            for input_case in input_cases {
                self.said
                    .sets
                    .entry(set_of(&input_case.name).to_string())
                    .or_insert(0);
            }
        }
        let mut waiting: Vec<(usize, &InputCase)> = vec![];
        let mut of_some: Vec<String> = vec![];
        for (k, input_case) in input_cases.iter().enumerate() {
            let own = if by_item {
                &live[k % live.len()..][..1]
            } else {
                &live[..]
            };
            let one = match &input_case.items[..] {
                [ports] => self.fits(ports).and_then(|()| {
                    let sizes = own.iter().map(|item| self.fits_at(ports, *item));
                    sizes
                        .reduce(Result::or)
                        .unwrap_or_else(|| Err("no item".into()))
                }),
                _ => Err("rows that go on from one another are not asked yet".into()),
            };
            match one {
                Ok(()) => {
                    if own
                        .iter()
                        .any(|item| self.fits_at(&input_case.items[0], *item).is_err())
                    {
                        of_some.push(format!(
                            "{OF_A_ROW}{}: judged at the items that take it",
                            input_case.name
                        ));
                    }
                    waiting.push((k, input_case));
                }
                Err(why) => row_left_out(&mut self.said, &mut self.reached, input_case, &why),
            }
        }
        if by_item || !beside.is_empty() {
            for from in (0..input_cases.len()).step_by(live.len()) {
                let some: Vec<(usize, &InputCase)> = waiting
                    .iter()
                    .filter(|(k, _)| (from..from + live.len()).contains(k))
                    .copied()
                    .collect();
                let of = input_cases.len().min(from + live.len()) - from;
                let free = live.len() - of;
                self.said.open.extend(load_left_out(beside.len(), free));
                let first = if beside.is_empty() { 0 } else { free };
                let load = live[..first]
                    .iter()
                    .zip(beside)
                    .map(|(item, ports)| (*item, "the load beside the rows", ports));
                let own: Vec<(usize, &InputCase)> = some
                    .iter()
                    .map(|(k, input_case)| (live[first + k - from], *input_case))
                    .collect();
                self.lay(before, load.collect(), &own, vec![], true)?;
            }
            return Ok(());
        }
        let mut waiting: Vec<&InputCase> = waiting
            .into_iter()
            .map(|(_, input_case)| input_case)
            .collect();
        self.until_each_item_has_one(before, waiting.clone())?;
        let judged = self.judged.clone();
        // A row that changes nothing, such as a turn by no angle, does not show that a result was
        // written over it: its items get another one.
        for _ in 0..waiting.len().min(4) {
            if self
                .in_place
                .iter()
                .all(|(_, seen)| live.iter().all(|item| seen.contains(item)))
            {
                break;
            }
            waiting.rotate_left(1);
            self.until_each_item_has_one(before, waiting.clone())?;
        }
        // How many rounds more there are hangs on what the judge saw, and which items the step's
        // own numbers are asked at must not.
        self.judged = judged;
        // An item that held the made row of its list's last one had no word of its own beside its
        // neighbours: the step's own are asked there too ([`Asking::own`]).
        let home = self.last_of_its_list();
        for (_, item) in live.iter().enumerate().filter(|(at, _)| home[*at] != *at) {
            self.judged.remove(item);
        }
        self.said.asked.extend(of_some);
        self.said.asked.sort_unstable();
        self.said.asked.dedup();
        self.rounds += 1;
        self.on.place(
            &format!("behind the rounds {}", self.rounds),
            !self.in_place.is_empty(),
        )
    }

    /// Lays `waiting` over the live items, as many launches as they take, and in each some of them
    /// again until each item holds one. Where a mistake reads the next row, a launch begins with
    /// the last row of the one before: else two rows that show it only beside each other are never
    /// in one launch, as with 8 items and the 16th and 17th row. It does so also after the row that
    /// showed the mistake: which rows lie in a launch hangs on no answer of the judge, who may come
    /// later.
    ///
    /// Items that read one list, as the rows of one value, hold one row together: it lies at the
    /// last of them, beside an item of another list, and the ones before it hold it once more. Else
    /// each row would write its own numbers over those of the row before it, and all lists would
    /// end with the same ones.
    fn until_each_item_has_one(&mut self, before: &Image, mut waiting: Vec<&InputCase>) -> R<()> {
        let live = self.live.clone();
        let home = self.last_of_its_list();
        while !waiting.is_empty() {
            let (mut own, mut again, mut turn): (Vec<(usize, &InputCase)>, _, _) =
                (vec![], vec![], 0);
            for (_, item) in live.iter().enumerate().filter(|(at, _)| home[*at] == *at) {
                let fits =
                    |input_case: &InputCase| self.fits_at(&input_case.items[0], *item).is_ok();
                if let Some(k) = waiting.iter().position(|input_case| fits(input_case)) {
                    own.push((*item, waiting.remove(k)));
                    continue;
                }
                // A row that leaves a port of the item as it is holds other numbers at another
                // item.
                let whole = |input_case: &InputCase| {
                    let ports = input_case.items[0].iter().zip(&self.shape.ports);
                    ports
                        .into_iter()
                        .all(|(x, port)| port.shared || *x != PortNumbers::Held)
                        && fits(input_case)
                };
                let m = own.len();
                if let Some(k) = (0..m).map(|d| (turn + d) % m).find(|k| whole(own[*k].1)) {
                    turn = k + 1;
                    again.push((*item, k));
                }
            }
            if own.is_empty() {
                return Err(format!(
                    "the row {} fits at no item that is the last one of its list",
                    waiting[0].name
                ));
            }
            let holds: BTreeMap<usize, usize> = own
                .iter()
                .enumerate()
                .map(|(k, x)| (x.0, k))
                .chain(again.iter().copied())
                .collect();
            for (at, item) in live.iter().enumerate().filter(|(at, _)| home[*at] != *at) {
                let of_its_list = holds.get(&live[home[at]]).copied();
                again.extend(
                    of_its_list
                        .filter(|k| self.fits_at(&own[*k].1.items[0], *item).is_ok())
                        .map(|k| (*item, k)),
                );
            }
            self.lay(before, vec![], &own, again, true)?;
            let of_two = !self.of_two.is_empty();
            if let Some((_, last)) = own
                .last()
                .filter(|_| of_two && own.len() > 1 && !waiting.is_empty())
            {
                waiting.insert(0, last);
            }
        }
        Ok(())
    }

    /// **By live item the last one that reads the same list as it**, by their places in the order:
    /// itself, where it reads none.
    fn last_of_its_list(&self) -> Vec<usize> {
        let lists: Vec<&Port> = self
            .shape
            .ports
            .iter()
            .zip(&self.members)
            .filter(|(p, m)| m.is_some() && !p.shared)
            .map(|x| x.0)
            .collect();
        let mut home: Vec<usize> = (0..self.live.len()).collect();
        for p in lists {
            // The lists of a step are few beside its items, or each item has one of its own.
            let mut last: BTreeMap<(usize, usize, u64, u64), Vec<usize>> = BTreeMap::new();
            for (at, item) in self
                .live
                .iter()
                .enumerate()
                .rev()
                .filter(|x| !p.places[*x.1].is_empty())
            {
                let of = &p.places[*item];
                let Some(end) = of.last() else { continue };
                // Few lists are as long and end at one place, and most of those are one.
                let alike = last
                    .entry((of.len(), end.gpu, end.at, end.bytes))
                    .or_default();
                let one = alike
                    .iter()
                    .copied()
                    .find(|k| p.places[self.live[*k]] == *of);
                home[at] = home[at].max(one.unwrap_or(at));
                if one.is_none() {
                    alike.push(at);
                }
            }
        }
        home
    }

    /// One launch with `own` rows, and some of them once more, over what the step put there; `load`
    /// is written and not judged. `plant`: whether the mistakes are made.
    fn lay(
        &mut self,
        before: &Image,
        load: Vec<(usize, &str, &Ports)>,
        own: &[(usize, &InputCase)],
        again: Vec<(usize, usize)>,
        plant: bool,
    ) -> R<()> {
        if own.is_empty() {
            return Ok(());
        }
        let launch = self.laid(before, load, own, again, plant)?;
        self.once(&launch)
    }

    /// Writes what a launch reads, and says which row lies where.
    fn laid<'r>(
        &mut self,
        before: &Image,
        load: Vec<(usize, &str, &Ports)>,
        own: &[(usize, &'r InputCase)],
        again: Vec<(usize, usize)>,
        plant: bool,
    ) -> R<Launch<'r>> {
        let mut now = before.clone();
        let rows = own
            .iter()
            .map(|(item, input_case)| (*item, input_case.name.as_str(), &input_case.items[0]));
        let twice = again
            .iter()
            .map(|(item, k)| (*item, own[*k].1.name.as_str(), &own[*k].1.items[0]));
        for (item, name, ports) in load.into_iter().chain(rows).chain(twice) {
            for (p, x) in ports
                .iter()
                .enumerate()
                .filter(|(_, x)| !matches!(x, PortNumbers::Held | PortNumbers::Nothing))
            {
                let port = &self.shape.ports[p];
                now.lay(port.elem, &port.places[item], x)
                    .map_err(|e| format!("{name}, port {p}: {e}"))?;
                if let Some(tie) = self.tie(p, item) {
                    let PortNumbers::Of(x) = x else {
                        return Err(format!(
                            "{name}, port {p}: bit patterns for a word that goes with another"
                        ));
                    };
                    let [x] = x[..] else {
                        return Err(format!(
                            "{name}, port {p}: {} numbers for a word that goes with another",
                            x.len()
                        ));
                    };
                    let other = tie.elem.encode(x + tie.above as f64);
                    now.set(&[tie.other], &other)
                        .map_err(|e| format!("{name}, what goes with port {p}: {e}"))?;
                }
            }
        }
        now.write(self.on)?;
        if !self.tied.is_empty() {
            self.on
                .check_facts()
                .map_err(|why| format!("rows are laid, and nothing is judged over them: {why}"))?;
        }
        let items: Vec<usize> = own.iter().map(|(item, _)| *item).collect();
        let next = neighbours(&items, &again);
        let rows = own.iter().zip(next).map(|((item, r), next)| Asked {
            item: *item,
            row: &r.name,
            one_of: &r.one_of,
            shows: r.shows,
            brings: &r.brings,
            next,
        });
        Ok(Launch {
            rows: rows.collect(),
            again,
            plant,
            pass: !plant,
        })
    }

    /// Whether these numbers can be written at an item of this unit.
    fn fits(&self, ports: &[PortNumbers]) -> R<()> {
        if ports.len() != self.shape.ports.len() {
            return Err(format!(
                "numbers for {} ports, the unit has {}",
                ports.len(),
                self.shape.ports.len()
            ));
        }
        for (p, (x, port)) in ports.iter().zip(&self.shape.ports).enumerate() {
            let why = match x {
                PortNumbers::Held => continue,
                PortNumbers::Before => "a state of a request, which is not asked yet",
                PortNumbers::From(..) => "a part of a port, which only a set may write",
                _ if port.shared => "every item reads it",
                _ if port.still => {
                    "a view finds its cells by it, or a fact holds it at 0 in some items"
                }
                _ => continue,
            };
            return Err(format!("port {p}: {why}"));
        }
        Self::in_bound(ports, &self.shape.ports)
    }

    /// Whether each number that is made for a port with a bound lies in it: a kernel may form an
    /// address of it.
    fn in_bound(ports: &[PortNumbers], of: &[Port]) -> R<()> {
        for (p, (x, port)) in ports.iter().zip(of).enumerate() {
            let Some(most) = port.largest else { continue };
            let x = match x {
                PortNumbers::Of(x) => x,
                PortNumbers::Bits(_) | PortNumbers::Read(_) => {
                    return Err(format!(
                        "port {p}: bit patterns or some numbers, where the plan's facts allow {most}"
                    ));
                }
                _ => continue,
            };
            if let Some(x) = x.iter().find(|x| !(0.0..=most as f64).contains(*x)) {
                return Err(format!(
                    "port {p}: {x} is not in 0 to {most}, which the plan's facts allow"
                ));
            }
        }
        Ok(())
    }

    /// What goes with the word of port `p` at `item`.
    fn tie(&self, p: usize, item: usize) -> Option<&Tie> {
        self.tied.iter().find(|t| t.port == p)?.items.get(item)
    }

    /// Whether they have the sizes of the places of `item`, which may differ from item to item: one
    /// has a word of the step before, another has none.
    fn fits_at(&self, ports: &[PortNumbers], item: usize) -> R<()> {
        for (p, (x, port)) in ports
            .iter()
            .zip(&self.shape.ports)
            .enumerate()
            .filter(|(_, (_, port))| !port.shared)
        {
            let has = match x {
                PortNumbers::Held | PortNumbers::Before => continue,
                PortNumbers::Nothing => 0,
                PortNumbers::From(..) => {
                    return Err(format!(
                        "port {p}: a part of a port, which only a set may write"
                    ))
                }
                PortNumbers::Of(x) => x.len(),
                PortNumbers::Read(x) => x.len(),
                PortNumbers::Bits(x) => x.len(),
            };
            let room = numbers_at(&port.places[item], port.elem);
            if has != room {
                return Err(format!("port {p}: {has} numbers for a place of {room}"));
            }
            if let (Some(tie), PortNumbers::Of(x)) = (self.tie(p, item), x) {
                let (least, most) = tie.range;
                if let Some(x) = x
                    .iter()
                    .find(|x| !(least as f64..=most as f64).contains(*x))
                {
                    return Err(format!(
                        "port {p}: {x} is not in {least} to {most}, which the plan's facts allow at this item"
                    ));
                }
            }
        }
        Ok(())
    }

    /// One run with what now stands there, judged at the rows of `launch`.
    fn once(&mut self, launch: &Launch<'_>) -> R<()> {
        let thin = self.shared_steps()?;
        // The numbers are read by the inputs while the answers are written.
        let shared = std::mem::take(&mut self.shared);
        let ran = self.over((&shared, thin.as_ref()), launch);
        self.shared = shared;
        self.thin = Some(thin);
        ran
    }

    /// The unit without the steps that only read shared ports, made once for all launches over the
    /// same numbers; who takes it puts it back. `None` for a unit without such a step, for one that
    /// only moves patterns, and for one with routed experts, which each launch cuts for itself
    /// ([`Asking::cut`]).
    fn thin(&mut self) -> R<Option<Thin>> {
        if let Some(thin) = self.thin.take() {
            return Ok(thin);
        }
        let (steps, outputs) = (&self.shape.steps, self.outputs());
        let common = |a: &OpArg| matches!(a, OpArg::Input(p) if self.shared.get(*p).is_some_and(Option::is_some));
        let moves = |(j, step): (usize, &UnitStep)| -> R<bool> {
            let stored = outputs.iter().any(|o| o.of == OpArg::Body(j));
            Ok(!stored && step.args.iter().all(common) && step.node()?.format.is_none())
        };
        let some = steps
            .iter()
            .enumerate()
            .map(moves)
            .collect::<R<Vec<bool>>>()?
            .contains(&true);
        if !some || self.patterns || self.raw.iter().any(Option::is_some) {
            return Ok(None);
        }
        Thin::of((steps, &self.shared, &self.members), &outputs).map(Some)
    }

    /// [`Asking::thin`] for whoever computes a result: a card's step, which judges nothing, does
    /// not.
    fn shared_steps(&mut self) -> R<Option<Thin>> {
        if self.on.judged_now() || !self.on.kernels_run() {
            self.thin()
        } else {
            Ok(None)
        }
    }

    /// The rows of `launch` are told as judged where the judge comes later: he asks each of them.
    fn left_to_the_judge(&mut self, launch: &Launch<'_>) {
        self.judged.extend(
            launch
                .rows
                .iter()
                .map(|a| a.item)
                .chain(launch.again.iter().map(|x| x.0)),
        );
    }

    /// One launch over what was laid: what stood before it and what it left.
    fn stood(&mut self, (shared, common): Common<'_>, launch: &Launch<'_>) -> R<Stood> {
        let (shape, asked) = (self.shape, &launch.rows[..]);
        let items = || {
            asked
                .iter()
                .map(|a| a.item)
                .chain(launch.again.iter().map(|x| x.0))
        };
        let own = |item: usize| {
            shape
                .ports
                .iter()
                .filter(|p| !p.shared)
                .flat_map(|p| p.places[item].iter().copied())
                .collect::<Vec<_>>()
        };
        let read = || {
            let ports = shape.ports.iter().filter(|p| !p.shared);
            let lists = ports.flat_map(|p| each_list(items().map(move |item| &p.places[item])));
            lists.flatten().copied()
        };
        let places = |item: usize| {
            shape
                .outputs
                .iter()
                .flat_map(|o| o.places[item].clone())
                .collect::<Vec<_>>()
        };
        let results: Vec<Span> = joined(items().flat_map(places).collect());
        // Where no input lies, an output starts with no number. In place of an input its old bytes
        // have to be wrong, which the rows are asked below.
        let all_in = joined(
            shape
                .ports
                .iter()
                .flat_map(|p| each_list(&p.places))
                .flatten()
                .copied()
                .collect(),
        );
        let bare = without(&results, &all_in)
            .into_iter()
            .map(|s| (s, vec![0xff; to_usize(s.bytes)]));
        Image(bare.collect()).write(self.on)?;
        // What stands before the run, inputs and outputs in one read: an output may lie where an
        // input is.
        let was = Image::of(self.on, read().chain(results.iter().copied()).collect())?;
        for (item, k) in &launch.again {
            if was.bytes(&own(*item))? != was.bytes(&own(asked[*k].item))? {
                return Err(format!(
                    "item {item}: other bytes stand there than the row {} has",
                    asked[*k].row
                ));
            }
        }
        self.on
            .run()
            .inspect_err(|why| self.broken = Some(format!("a launch failed: {why}")))?;
        let mut left = Image::of(self.on, results.clone())?;
        let from = Instant::now();
        // Nobody reads them beside a GPU whose launches are judged later.
        let windows = if self.on.judged_now() || !self.on.kernels_run() {
            Windows::of((shape, &self.members), &was, asked, self.patterns)?
        } else {
            Windows(vec![])
        };
        if !launch.pass {
            let has: Vec<usize> = (0..shape.ports.len()).filter(|p| windows.has(*p)).collect();
            spent(
                &format!("the lists of the ports {has:?} decoded, once for all rows"),
                from,
            );
        }
        if !self.on.kernels_run() {
            let (from, patterns, outputs) = (Instant::now(), self.patterns, self.outputs());
            for some in groups(shape, &windows, asked, launch.pass)
                .into_iter()
                .map(|g| &asked[g])
            {
                let mut held = self.decoded(&was, &windows, some)?;
                let chosen = |j: usize, held: &[ItemNumbers]| -> R<Vec<Vec<f64>>> {
                    let steps = steps_up_to(&shape.steps, j);
                    let of = OpArg::Body(steps.len() - 1);
                    let elem = Elem::I32;
                    let inputs = operands_of((shape, &windows, some), shared, held, &self.members)?;
                    let made = kernel(
                        &steps,
                        &[UnitOutput { of, elem }],
                        &inputs,
                        Hidden::Rounded,
                        None,
                    )?;
                    let row = |x: KernelOutputs| {
                        x.0.into_iter().flat_map(|x| elem.values(&x.0)).collect()
                    };
                    Ok(made.into_iter().map(row).collect())
                };
                let cut = self.cut(shared, &mut held, &chosen)?;
                let of_cut = cut.as_ref().map(|kept| &kept.thin);
                let (steps, shared, members, outputs) = match of_cut.or(common) {
                    Some(t) => (
                        &t.cut.steps,
                        &t.cut.shared[..],
                        &t.cut.members,
                        t.outputs(&outputs)?,
                    ),
                    None => (&shape.steps, shared, &self.members, outputs.clone()),
                };
                widen(&mut held, shared.len());
                let inputs = operands_of((shape, &windows, some), shared, &held, members)?;
                let one = |k: usize| kernel(steps, &outputs, &inputs[k..=k], Hidden::Rounded, None);
                for (a, right) in some.iter().zip(map_on_cores(
                    cut.is_some() || launch.pass && some.len() > 1,
                    some.len(),
                    &one,
                )) {
                    for (o, bytes) in shape
                        .outputs
                        .iter()
                        .zip(right?.into_iter().flat_map(|x| x.0))
                    {
                        let bytes = bytes.0.into_vec();
                        let of = &o.places[a.item];
                        let bytes = match o.elem {
                            Elem::Scaled => coded::written(of, &o.elem.values(&bytes))?,
                            _ if patterns => narrow(o.elem, bytes),
                            _ => bytes,
                        };
                        left.set(of, &bytes)?;
                    }
                }
            }
            for (item, k) in &launch.again {
                for o in &shape.outputs {
                    let bytes = left.bytes(&o.places[asked[*k].item])?;
                    left.set(&o.places[*item], &bytes)?;
                }
            }
            // A pass has too many launches for a line each.
            if !launch.pass {
                spent("the oracle in the kernel's place", from);
            }
            left.write(self.on)?;
            left = Image::of(self.on, results)?;
        }
        Ok(Stood { was, left, windows })
    }

    /// The outputs as the judge takes them.
    fn outputs(&self) -> Vec<UnitOutput> {
        let elem = |o: &Out| if self.patterns { Elem::I32 } else { o.elem };
        self.shape
            .outputs
            .iter()
            .map(|o| UnitOutput {
                of: o.of,
                elem: elem(o),
            })
            .collect()
    }

    /// The numbers that each item of `some` reads, as `was` has them, but those that `windows`
    /// have.
    fn decoded(&self, was: &Image, windows: &Windows, some: &[Asked<'_>]) -> R<Vec<ItemNumbers>> {
        let one = |a: &Asked<'_>| {
            let port = |(k, p): (usize, &Port)| {
                if p.shared || windows.has(k) {
                    Ok(vec![])
                } else {
                    was.bytes(&p.places[a.item])
                        .map(|b| read(p.elem, &p.places[a.item], &b, self.patterns))
                }
            };
            self.shape.ports.iter().enumerate().map(port).collect()
        };
        some.iter().map(one).collect()
    }

    /// The rows of several launches of a pass, each with what stood before its launch and what that
    /// left, judged side by side: in a step of one row a launch has one alone.
    fn judge_pass(&mut self, waiting: &[(Launch<'_>, Stood)]) -> R<()> {
        if !self.on.judged_now() {
            waiting
                .iter()
                .for_each(|(launch, _)| self.left_to_the_judge(launch));
            return Ok(());
        }
        let all: Vec<(&Asked<'_>, &Stood)> = waiting
            .iter()
            .flat_map(|(launch, stood)| launch.rows.iter().map(move |a| (a, stood)))
            .collect();
        let mut held = vec![];
        for (launch, stood) in waiting {
            held.extend(self.decoded(&stood.was, &stood.windows, &launch.rows)?);
        }
        let thin = self.thin()?;
        let (shape, outputs, patterns) = (self.shape, self.outputs(), self.patterns);
        let (nodes, shared, members, outputs) = match &thin {
            Some(t) => (
                &t.cut.nodes,
                &t.cut.shared,
                &t.cut.members,
                t.outputs(&outputs)?,
            ),
            None => (&self.nodes, &self.shared, &self.members, outputs),
        };
        widen(&mut held, shared.len());
        let mut inputs = Vec::with_capacity(all.len());
        for ((a, stood), own) in all.iter().zip(&held) {
            inputs.push(operands_at(
                (shape, &stood.windows, a.item),
                shared,
                own,
                members,
            )?);
        }
        let coded_rows = shape.coded_rows();
        let answered = |k: usize| -> R<Answered> {
            let (a, stood) = all[k];
            let one = |o: &Out| held_out(patterns, &stood.left, o, a.item);
            let stored = shape.outputs.iter().map(one).collect::<R<Vec<_>>>()?;
            let item = UnitItem {
                number: a.item,
                inputs: inputs[k].clone(),
                stored: stored.iter().map(Vec::as_slice).collect(),
            };
            let answers = judge_on(nodes, &outputs, &[item], &coded_rows)?;
            Ok((stored, answers))
        };
        let answers = map_on_cores(all.len() > 1, all.len(), &answered);
        for ((a, _), answered) in all.iter().zip(answers) {
            self.said
                .told((shape, patterns), a, (a.item, 0), answered?, &mut self.had);
            self.judged.insert(a.item);
        }
        drop(inputs);
        self.thin = Some(thin);
        // No mistake is made in a pass, so nobody knows whether one would move a number of its
        // rows.
        if !waiting.is_empty() {
            self.moved.extend(0..self.mistakes.len());
        }
        Ok(())
    }

    fn over(&mut self, (shared, common): Common<'_>, launch: &Launch<'_>) -> R<()> {
        let Stood { was, left, windows } = self.stood((shared, common), launch)?;
        if !self.on.judged_now() {
            self.left_to_the_judge(launch);
            return Ok(());
        }
        let (shape, asked, patterns, outputs) =
            (self.shape, &launch.rows[..], self.patterns, self.outputs());
        // What the rows of this run are there for.
        let named: BTreeSet<&'static str> = asked.iter().flat_map(|a| a.shows).copied().collect();
        for group in groups(shape, &windows, asked, launch.pass) {
            let from = Instant::now();
            let own = &asked[group.clone()];
            // A row beside one of them that is in another group is there for the mistakes that read
            // it.
            let far: BTreeSet<usize> = own
                .iter()
                .filter_map(|a| a.next)
                .filter(|k| !group.contains(k))
                .collect();
            let place = |k: usize| {
                let after = || far.iter().position(|f| *f == k).map(|at| own.len() + at);
                if group.contains(&k) {
                    Some(k - group.start)
                } else {
                    after()
                }
            };
            let mut some = own.to_vec();
            some.iter_mut()
                .for_each(|a| a.next = a.next.and_then(place));
            some.extend(far.iter().map(|k| Asked {
                next: None,
                ..asked[*k]
            }));
            // An item that holds a row once more and stores another choice of experts, as at a tie,
            // is judged by its own.
            let choice = SomeExperts::of(&shape.steps, shape.ports.len(), &[0, 1])
                .ok()
                .flatten()
                .and_then(|x| shape.outputs.iter().find(|o| o.of == x.ids()));
            let mut own_choice: BTreeMap<usize, usize> = BTreeMap::new();
            if let Some(o) = choice.filter(|_| self.raw.iter().any(Option::is_some)) {
                for (item, k) in launch.again.iter().filter(|x| group.contains(&x.1)) {
                    let row = asked[*k];
                    if left.bytes(&o.places[*item])? != left.bytes(&o.places[row.item])? {
                        own_choice.insert(*item, some.len());
                        some.push(Asked {
                            item: *item,
                            next: None,
                            ..row
                        });
                    }
                }
            }
            let mut held = self.decoded(&was, &windows, &some)?;
            let chosen = |j: usize, _: &[ItemNumbers]| -> R<Vec<Vec<f64>>> {
                let out = shape
                    .outputs
                    .iter()
                    .find(|o| o.of == OpArg::Body(j))
                    .ok_or("the experts that a unit chose are not stored")?;
                let stored = |a: &Asked<'_>| {
                    let of = &out.places[a.item];
                    Ok(read(out.elem, of, &left.bytes(of)?, false))
                };
                some.iter().map(stored).collect()
            };
            let cut = self.cut(shared, &mut held, &chosen)?;
            spent(
                &format!(
                    "{group:?}: decoded, {} experts' numbers",
                    cut.as_ref()
                        .map_or(0, |c| c.cut.shared.iter().flatten().map(Vec::len).sum())
                ),
                from,
            );
            let thin = cut.as_ref().map(|kept| &kept.thin).or(common);
            let (steps, nodes, shared, members) = match cut.as_ref().map(|kept| &kept.cut) {
                Some(c) => (&c.steps, &c.nodes, &c.shared[..], &c.members),
                None => (&shape.steps, &self.nodes, shared, &self.members),
            };
            widen(&mut held, thin.map_or(shared.len(), |t| t.cut.shared.len()));
            let inputs = operands_of((shape, &windows, &some), shared, &held, members)?;
            let whole = Form {
                steps,
                nodes,
                inputs: &inputs,
                outputs: &outputs,
            };
            let thin_outputs = thin
                .map(|t| t.outputs(&outputs))
                .transpose()?
                .unwrap_or_default();
            let thin_inputs = match thin {
                Some(t) => operands_of(
                    (shape, &windows, &some),
                    &t.cut.shared,
                    &held,
                    &t.cut.members,
                )?,
                None => vec![],
            };
            let without = thin.map(|t| {
                let form = Form {
                    steps: &t.cut.steps,
                    nodes: &t.cut.nodes,
                    inputs: &thin_inputs,
                    outputs: &thin_outputs,
                };
                (form, &t.at[..])
            });
            let Form {
                inputs, outputs, ..
            } = without.map_or(whole, |w| w.0);
            // The exact values once for all that is asked of this group.
            let once = UnitOverInputs::of(without.map_or(steps, |w| w.0.steps), outputs, inputs)?
                .on(shape.coded_rows());
            self.said.summed_exactly += once.summed_exactly();
            spent(
                &format!("{group:?}: the shared steps and the exact values"),
                from,
            );
            // What the item `item` stores, which has the numbers of row `k`, and what is said of
            // it; `was`: with what stood there before in the place of the outputs `old`.
            let answered = |k: usize, item: usize, old: &[usize]| -> R<Answered> {
                let one = |(o, out): (usize, &Out)| {
                    held_out(
                        patterns,
                        if old.contains(&o) { &was } else { &left },
                        out,
                        item,
                    )
                };
                let stored = shape
                    .outputs
                    .iter()
                    .enumerate()
                    .map(one)
                    .collect::<R<Vec<_>>>()?;
                let answers = once.judge_one(
                    k,
                    item,
                    &stored.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                )?;
                Ok((stored, answers))
            };
            // Whether what stood in output `o` before the run would have passed there, asked after
            // the item's own answer: so an error can only be of the words that are laid back. The
            // judge goes by an output of whole numbers itself, as by the experts that a row was
            // given, and refuses a word that names none, such as the -1 of an output that nobody
            // wrote: that does not pass. Any other error is one.
            let answered_old = |k: usize, item: usize, o: usize| -> R<bool> {
                match answered(k, item, &[o]) {
                    Err(_) if shape.outputs[o].elem.is_integer() => Ok(false),
                    said => Ok(said?.1[o].right()),
                }
            };
            let from = Instant::now();
            // Each row where it lies, and again where an item that holds it too stores other bytes.
            // A copy with the same bytes has the same answer.
            let mut asks: Vec<(usize, usize)> = own.iter().map(|a| a.item).enumerate().collect();
            let mut same: Vec<(usize, usize)> = vec![];
            for (item, k) in launch.again.iter().filter(|x| group.contains(&x.1)) {
                let k = k - group.start;
                let alike = |of: &Image| -> R<bool> {
                    let one = |o: &Out| {
                        Ok(of.bytes(&o.places[*item])? == of.bytes(&o.places[own[k].item])?)
                    };
                    shape
                        .outputs
                        .iter()
                        .map(one)
                        .try_fold(true, |all, one: R<bool>| Ok(all && one?))
                };
                if alike(&left)? && (self.in_place.is_empty() || alike(&was)?) {
                    same.push((k, *item));
                } else {
                    asks.push((own_choice.get(item).copied().unwrap_or(k), *item));
                }
            }
            let wide = cut.is_some() || launch.pass && asks.len() > 1;
            let answers = map_on_cores(wide, asks.len(), &|n| answered(asks[n].0, asks[n].1, &[]));
            for ((k, item), answered) in asks.iter().zip(answers) {
                let (a, answered) = (&some[*k], answered?);
                for o in (0..shape.outputs.len())
                    .filter(|o| self.unwritten[*o].is_none())
                    .collect::<Vec<_>>()
                {
                    if !answered_old(*k, *item, o)? {
                        self.unwritten[o] = Some(a.row.to_string());
                    }
                }
                for (o, seen) in &mut self.in_place {
                    if !answered_old(*k, *item, *o)? {
                        seen.insert(*item);
                        seen.extend(
                            same.iter()
                                .filter(|x| x.0 == *k && *item == a.item)
                                .map(|x| x.1),
                        );
                    }
                }
                let copies = if *k < own.len() && *item == a.item {
                    same.iter().filter(|x| x.0 == *k).count()
                } else {
                    0
                };
                self.said.told(
                    (shape, patterns),
                    a,
                    (*item, copies),
                    answered,
                    &mut self.had,
                );
            }
            self.judged.extend(asks.iter().chain(&same).map(|x| x.1));
            spent(&format!("{group:?}: judged"), from);
            let (hidden, places) = (hides(whole.nodes, whole.outputs), without.map(|w| w.1));
            let long = cut.is_some() || (0..shape.ports.len()).any(|p| windows.has(p));
            let work = Work {
                experts: cut.is_some(),
                long,
            };
            if !launch.plant {
                let rows = (&some[..], own.len());
                unmoved(
                    &self.mistakes,
                    &self.of_two,
                    (&mut self.moved, &mut self.asked_beside),
                    rows,
                    hidden,
                    (&once, places, work),
                )?;
                continue;
            }
            self.beside |= some[..own.len()].iter().any(|a| a.next.is_some());
            self.reached
                .ran
                .extend(own.iter().flat_map(|a| a.shows).copied());
            own.iter().for_each(|a| self.reached.brings(a.brings));
            let from = Instant::now();
            let open = self.mistakes.iter().filter(|m| m.2.is_none()).count();
            plant(
                &mut self.mistakes,
                &self.of_two,
                (&some, own.len(), &named),
                whole,
                (&once, places, work),
            )?;
            let rows = (&some[..], own.len());
            unmoved(
                &self.mistakes,
                &self.of_two,
                (&mut self.moved, &mut self.asked_beside),
                rows,
                hidden,
                (&once, places, work),
            )?;
            spent(&format!("{group:?}: {open} mistakes asked"), from);
        }
        Ok(())
    }

    fn end(mut self) -> Said {
        let not = self
            .live
            .iter()
            .copied()
            .filter(|item| !self.judged.contains(item))
            .collect::<Vec<_>>();
        if !not.is_empty() {
            self.said.open.push(format!(
                "items that nobody judged: {} of {}: {}",
                not.len(),
                self.live.len(),
                ranges_of(not)
            ));
        }
        sets_at_the_longest(
            &mut self.said,
            self.live
                .iter()
                .map(|i| own_numbers(self.shape, *i))
                .max()
                .unwrap_or(0),
        );
        let not = |seen: &BTreeSet<usize>| {
            self.live
                .iter()
                .copied()
                .filter(|item| !seen.contains(item))
                .collect()
        };
        in_place(
            &mut self.said,
            self.in_place
                .iter()
                .map(|(o, seen)| (*o, not(seen)))
                .collect(),
        );
        for (o, had) in self.had.iter().enumerate() {
            let not = had.iter().filter(|had| !**had).count();
            if not > 0 {
                self.said
                    .open
                    .push(format!("every-pattern, output {o}: {not} of {PATTERNS} patterns are in no judged result"));
            }
        }
        of_weights(&mut self.said, self.of_weights, &self.mistakes);
        if !self.beside {
            self.reached.no_neighbour.clone_from(&self.of_two);
        }
        let [numbers, items, without] = self.said.by_card;
        if numbers + items > 0 {
            println!(
                "VALUES: right by the card's own sums of FP8 numbers and not by the exact ones: {numbers} stored numbers, and {items} items of units that store none of their products, with {without} \
                 inner numbers that do not say the card's sum"
            );
        }
        if self.said.summed_exactly > 0 {
            println!(
                "VALUES: attention heads whose plain sums did not suffice, each worked out again with every sum rounded once: {}",
                self.said.summed_exactly
            );
        }
        let of = |m: &usize| (self.mistakes[*m].0, self.mistakes[*m].1.name);
        self.reached.beside = self.asked_beside.iter().map(of).collect();
        // One that needs a row beside it and was asked of none that has one is no question of
        // whether it moves a number.
        let asked = |m: &usize| !self.of_two.contains(&of(m)) || self.asked_beside.contains(m);
        let still = (0..self.mistakes.len())
            .filter(|m| self.mistakes[*m].2.is_none() && !self.moved.contains(m));
        self.reached.unmoved = still.filter(asked).map(|m| of(&m)).collect();
        summed(
            self.shape,
            self.said,
            (self.mistakes, self.unwritten),
            &self.reached,
        )
    }
}

/// The patterns of 16 bits in `bytes`, four to a number as the judge takes them ([`wide`]): the
/// number itself where `elem` has 16 bits, and a half of one of 32 bits whose halves are alike, as
/// the rows have them. Another number of 32 bits says nothing of what a kernel does with the
/// patterns.
fn patterns_of(elem: Elem, bytes: &[u8]) -> impl Iterator<Item = usize> + '_ {
    let one = move |b: &[u8]| {
        let (low, high) = (
            usize::from(b[0]) | usize::from(b[1]) << 8,
            usize::from(b[2]) | usize::from(b[3]) << 8,
        );
        (elem.bytes() == 2 || high == low).then_some(low)
    };
    bytes.chunks_exact(4).filter_map(one)
}

/// The items `items` of the real step as they stand there.
fn of_the_step(items: &[usize], plant: bool) -> Launch<'static> {
    let row = |(item, next): (&usize, Option<usize>)| Asked {
        item: *item,
        row: OWN_ROW,
        one_of: &[],
        shows: &[],
        brings: &[],
        next,
    };
    Launch {
        rows: items.iter().zip(neighbours(items, &[])).map(row).collect(),
        again: vec![],
        plant,
        pass: false,
    }
}

/// What is said of the outputs that lie where an input is: the memory check leaves to the numbers,
/// by this one name for all of them, whether each item was written. `not`: by output the items in
/// which what stood there before would have passed. While one output has such an item, no other one
/// says the question's name in `caught`, which would close it.
pub fn in_place(said: &mut Said, not: Vec<(usize, Vec<usize>)>) {
    let (whole, some): (Vec<_>, Vec<_>) = not.into_iter().partition(|(_, items)| items.is_empty());
    if some.is_empty() && !whole.is_empty() {
        let all = ranges_of(whole.iter().map(|x| x.0));
        said.caught.push(format!(
            "outputs in place: the outputs {all} as they were are refused in every item"
        ));
    }
    for (o, items) in some {
        let items = ranges_of(items);
        said.open.push(format!(
            "outputs in place: output {o}: what stood there would pass in the items {items}"
        ));
    }
}

/// `said` with the listed mistakes and the outputs that no launch wrote, each by the row that
/// refuses it.
pub fn summed(
    shape: &Shape,
    mut said: Said,
    (mistakes, unwritten): (Vec<Planted>, Vec<Option<String>>),
    reached: &Reached,
) -> Said {
    for ((output, op), pull) in said.pulls.iter().filter(|(_, pull)| pull.numbers > 0) {
        println!("VALUES: output {output} ({op}): {}", pull.said());
    }
    let many = shape.steps.len() > 1;
    // The step's own numbers may show a mistake by chance; the rows are made for it. That a launch
    // wrote something says nothing of a mistake.
    let rows = |by: &Option<String>| by.as_ref().is_some_and(|by| !by.starts_with(OWN_ROW));
    let by_rows = if mistakes.is_empty() {
        unwritten.iter().any(rows)
    } else {
        mistakes.iter().any(|m| rows(&m.2))
    };
    if !by_rows {
        said.open.push(
            "rows made for the mistakes: none of them refused anything, so the step's own numbers alone speak".into(),
        );
    }
    for (step, mistake, by) in mistakes {
        let of = &shape.steps[step].id;
        // Two steps of a unit may have one operator.
        let name = if many {
            format!("{of} {} at step {step}", mistake.name)
        } else {
            format!("{of} {}", mistake.name)
        };
        match by {
            Some(row) => said.caught.push(format!("{name}: by {row}")),
            None if reached.no_neighbour.contains(&(step, mistake.name)) => {
                said.open
                    .push(format!("{name}: no two rows lay beside each other"));
            }
            // A row that is there for it and lets it pass is a miss, whatever another row would
            // have shown.
            None if reached.no_state
                || reached.left_out.contains(&mistake.name)
                    && !reached.ran.contains(mistake.name) =>
            {
                said.open
                    .push(format!("{name}: no row made for it reached the unit"));
            }
            // As with one key an attention, whose result is that key's value whatever the scale. A
            // row that is there for it was judged, and no number of the exact result moved.
            None if reached.unmoved.contains(&(step, mistake.name))
                && reached.had_a_row(step, mistake.name) =>
            {
                let rows = if reached.beside.contains(&(step, mistake.name)) {
                    " that has another one beside it"
                } else {
                    ""
                };
                said.idle.push(format!(
                    "{name}: it cannot be made here, or the exact result is the same with it in every row{rows}"
                ));
            }
            None => match not_shown_here(&shape.steps, step, mistake.name) {
                Some(why) => said.idle.push(format!("{name}: it {why}")),
                None => said.missed.push(format!("{name}: every row lets it pass")),
            },
        }
    }
    for (o, by) in unwritten.into_iter().enumerate() {
        match by {
            Some(row) => said
                .caught
                .push(format!("output {o} not written: by {row}")),
            // Such as a state on a prompt's way, for which no request of the step is long enough:
            // another step closes the question.
            None if shape.outputs[o].places.iter().all(Vec::is_empty) => {
                said.open.push(format!(
                    "output {o} not written: no item of the step stores it"
                ));
            }
            None => said.missed.push(format!(
                "output {o} not written: what stood there passes in every row"
            )),
        }
    }
    said
}

/// **Whether a unit has a step that computes and that no output holds.** Without one a kernel that
/// keeps such steps and one that rounds them store the same bytes.
pub fn hides(nodes: &[OpNode], outputs: &[UnitOutput]) -> bool {
    let held = |j: usize| outputs.iter().any(|o| o.of == OpArg::Body(j));
    nodes
        .iter()
        .enumerate()
        .any(|(j, node)| node.format.is_some() && !held(j))
}

/// **By item, whether a wrong kernel is refused in each way that it may treat the steps that no
/// output holds**: keep them or round them. Nobody knows which one a kernel does, so a mistake that
/// shows in one way alone is not shown. `hides`: whether there are such steps. `refused` says it of
/// `n` items for one way.
///
/// # Errors
/// Those of `refused`.
pub fn in_each_way(
    hides: bool,
    n: usize,
    refused: &mut dyn FnMut(Hidden) -> R<Vec<bool>>,
) -> R<Vec<bool>> {
    let ways: &[Hidden] = if hides {
        &[Hidden::Kept, Hidden::Rounded]
    } else {
        &[Hidden::Kept]
    };
    let mut all = vec![true; n];
    for hidden in ways {
        let now = refused(*hidden)?;
        if now.len() != n {
            return Err(format!("{} answers of {n} items", now.len()));
        }
        all.iter_mut()
            .zip(now)
            .for_each(|(all, now)| *all = *all && now);
        if !all.contains(&true) {
            break;
        }
    }
    Ok(all)
}

/// The question that stays open where `beside` items of load find `free` places in the step; `None`
/// where all do.
#[must_use]
pub fn load_left_out(beside: usize, free: usize) -> Option<String> {
    (beside > free).then(|| format!("load beside the rows: {free} of {beside} found an item"))
}

/// What the mistakes are asked of: the exact values of a group of items, worked out once for all
/// kernels. Where they are of the unit without the steps that give every item the same, the second
/// has by step of the whole unit its place there, `None` for one that is left out. The third says
/// how much work one mistake is.
type Judged<'x> = (&'x UnitOverInputs<'x>, Option<&'x [Option<usize>]>, Work);

/// How much work one mistake at one row is.
#[derive(Clone, Copy, Debug, Default)]
pub struct Work {
    /// The unit is one of routed experts.
    pub experts: bool,
    /// It takes long enough for a thread of its own: products of experts, or an attention's whole
    /// window.
    pub long: bool,
}

/// **Each listed mistake of each operator that no row has shown yet**, made of the same inputs,
/// carried through to the outputs and judged as a kernel's result. A large matrix takes a second a
/// row, so the rows that are there for a mistake come first, each with the row beside it alone;
/// what none of the rows shows so is made over all of them at once, for a mistake that reads
/// farther away. A mistake in a step that gives every item the same is made in the whole unit,
/// whose outputs are the same ones.
pub fn plant(
    mistakes: &mut [Planted],
    of_two: &[(usize, &'static str)],
    (asked, n, named): (&[Asked<'_>], usize, &BTreeSet<&'static str>),
    whole: Form<'_>,
    (once, places, work): Judged<'_>,
) -> R<()> {
    // One that has a row of its own in this run waits for that row's group. If its row lets it
    // pass, the later runs ask it of all theirs.
    let turn = |m: &usize| {
        let name = mistakes[*m].1.name;
        mistakes[*m].2.is_none()
            && (!named.contains(name) || asked[..n].iter().any(|a| a.shows.contains(&name)))
    };
    let open: Vec<usize> = (0..mistakes.len()).filter(turn).collect();
    let search = |m: usize| -> R<Option<String>> {
        let (step, mistake, _) = mistakes[open[m]];
        let two = of_two.contains(&(step, mistake.name));
        let within = places.map_or(Some(step), |at| at[step]);
        let hidden_steps = hides(whole.nodes, whole.outputs);
        let refuses = |k: usize, stored: &KernelOutputs| -> R<bool> {
            let stored: Vec<&[u8]> = stored.0.iter().map(|x| &*x.0).collect();
            let right = once
                .judge_one(k, asked[k].item, &stored)?
                .iter()
                .all(OutputAnswer::right);
            Ok(!right
                || !whole
                    .outputs
                    .iter()
                    .zip(stored)
                    .all(|(o, bytes)| one_of(&asked[k], o.elem, bytes)))
        };
        // The first `judged` of the items at the places `of`, one beside the other in this order;
        // the others are there to be read.
        let wrong = |of: &[usize], judged: usize, hidden: Hidden| match within {
            Some(step) => once.kernel_of(of, judged, hidden, Some((step, mistake))),
            None => {
                let inputs: Vec<UnitInputs<'_>> =
                    of.iter().map(|k| whole.inputs[*k].clone()).collect();
                kernel(
                    whole.steps,
                    whole.outputs,
                    &inputs,
                    hidden,
                    Some((step, mistake)),
                )
            }
        };
        let mut first: Vec<usize> = (0..n).collect();
        first.sort_by_key(|k| !asked[*k].shows.contains(&mistake.name));
        for k in first {
            let beside = asked[k].next;
            // Without a row beside it nobody knows what the kernel would read.
            if two && beside.is_none() {
                continue;
            }
            let pair: Vec<usize> = [k].into_iter().chain(beside).collect();
            let mut one = |hidden: Hidden| -> R<Vec<bool>> {
                Ok(vec![refuses(k, &wrong(&pair, 1, hidden)?[0])?])
            };
            if in_each_way(hidden_steps, 1, &mut one)?[0] {
                return Ok(Some(asked[k].row.to_string()));
            }
        }
        // Some read the row before, or the first of a pair of rows. In the experts' unit none does.
        for rows in if work.experts {
            vec![]
        } else {
            side_by_side(asked, n)
        } {
            let mut one = |hidden: Hidden| -> R<Vec<bool>> {
                let made = wrong(&rows.clone().collect::<Vec<_>>(), rows.len(), hidden)?;
                // The last one would read the first of these rows, which does not lie beside it.
                let counts = |k: usize| k < n && !(two && k + 1 == rows.end);
                rows.clone()
                    .zip(&made)
                    .map(|(k, made)| Ok(counts(k) && refuses(k, made)?))
                    .collect()
            };
            let shown = in_each_way(hidden_steps, rows.len(), &mut one)?;
            if let Some(k) = shown.iter().position(|shown| *shown) {
                return Ok(Some(asked[rows.start + k].row.to_string()));
            }
        }
        Ok(None)
    };
    let found = map_on_cores(work.long, open.len(), &search);
    for (m, by) in open.into_iter().zip(found) {
        mistakes[m].2 = by?;
    }
    Ok(())
}

/// The rows of `asked` that lie side by side, several at a time: of each such run the places from
/// an item of an even number on, where a pair begins. The first `n` are judged.
fn side_by_side(asked: &[Asked<'_>], n: usize) -> Vec<Range<usize>> {
    let (mut from, mut all) = (0, vec![]);
    while from < n {
        let mut to = from + 1;
        while to < asked.len() && asked[to - 1].next == Some(to) {
            to += 1;
        }
        all.push(from + asked[from].item % 2..to);
        from = to;
    }
    all.retain(|rows| rows.len() >= 2);
    all
}

/// **Which mistakes that no row has shown move a number of the exact result** in the first `n` rows
/// of `asked`, each alone, with the row beside it, and in the rows side by side, as [`plant`] makes
/// them, and in each way that hidden steps may be treated: they go into `moved`, by their places in
/// the list. One that stays out of it in every row of a run changes nothing there, so no row could
/// have shown it. A number that moves and stays within what is allowed is a mistake that was
/// missed.
///
/// One that needs a row beside it is asked of the rows that have one, and goes into `beside` then:
/// the last row of a launch has none, and nobody knows what the kernel would read. One in a step
/// that gives every item the same goes into `moved`: it is not asked here.
///
/// # Errors
/// As [`UnitOverInputs::unmoved_by`].
pub fn unmoved(
    mistakes: &[Planted],
    of_two: &[(usize, &'static str)],
    (moved, beside): (&mut BTreeSet<usize>, &mut BTreeSet<usize>),
    (asked, n): (&[Asked<'_>], usize),
    hidden_steps: bool,
    (once, places, work): Judged<'_>,
) -> R<()> {
    let ways: &[Hidden] = if hidden_steps {
        &[Hidden::Kept, Hidden::Rounded]
    } else {
        &[Hidden::Kept]
    };
    let runs = if work.experts {
        vec![]
    } else {
        side_by_side(asked, n)
    };
    let left: Vec<usize> = (0..mistakes.len())
        .filter(|m| mistakes[*m].2.is_none() && !moved.contains(m))
        .collect();
    let needs_two = |m: usize| of_two.contains(&(mistakes[m].0, mistakes[m].1.name));
    if asked.iter().take(n).any(|a| a.next.is_some()) {
        beside.extend(left.iter().copied().filter(|m| needs_two(*m)));
    }
    let moves = |m: usize| -> R<bool> {
        let (step, mistake, _) = mistakes[left[m]];
        let two = needs_two(left[m]);
        let Some(step) = places.map_or(Some(step), |at| at[step]) else {
            return Ok(true);
        };
        for hidden in ways {
            for (k, a) in asked
                .iter()
                .enumerate()
                .take(n)
                .filter(|x| !two || x.1.next.is_some())
            {
                let pair: Vec<usize> = [k].into_iter().chain(a.next).collect();
                if !once.unmoved_by(&pair, 1, *hidden, (step, mistake))?[0] {
                    return Ok(true);
                }
            }
            for rows in &runs {
                let same = once.unmoved_by(
                    &rows.clone().collect::<Vec<_>>(),
                    rows.len(),
                    *hidden,
                    (step, mistake),
                )?;
                // As in `plant`: the last one would read the first of these rows.
                if rows
                    .clone()
                    .zip(same)
                    .any(|(k, same)| k < n && !(two && k + 1 == rows.end) && !same)
                {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    };
    for (m, moves) in left.iter().zip(map_on_cores(work.long, left.len(), &moves)) {
        if moves? {
            moved.insert(*m);
        }
    }
    Ok(())
}

/// Whether a result is one of those that the row allows; so where the row names none.
fn one_of(a: &Asked<'_>, elem: Elem, bytes: &[u8]) -> bool {
    a.one_of.is_empty() || elem.values(bytes).iter().all(|x| a.one_of.contains(x))
}
