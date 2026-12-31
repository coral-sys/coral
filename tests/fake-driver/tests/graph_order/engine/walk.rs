//! **The walk to the first wrong unit** ([`super::first_wrong`]), without a GPU: which units are
//! asked, in what order, when it stops, and what its answer leaves open. `tests/first_wrong.rs`
//! tries it on host memory.
use coral_plan_ir::data::BindingData;

type R<T> = Result<T, String>;

/// **The nodes of the model's graph that a unit has to do with**: those that it computes, and those
/// whose values it stores. A unit that only moves a value, as a write into a cache does, computes
/// none.
pub fn nodes_of(b: &BindingData) -> Vec<u64> {
    let mut all: Vec<u64> = b
        .body_nodes
        .iter()
        .map(|n| n.base.0)
        .chain(b.outputs.iter().map(|o| o.node.base.0))
        .collect();
    all.sort_unstable();
    all.dedup();
    all
}

/// What the judge says of one unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// So many of its stored numbers were judged, and none is out of its bound.
    NotRefused(u64),
    /// What is wrong, by row and output.
    Wrong(Vec<String>),
    /// Why nobody could judge it.
    NotAsked(String),
}

impl Verdict {
    /// What the judge found: how many numbers it `compared`, what is wrong, and what it left out.
    pub fn of(compared: u64, faults: Vec<String>, left_out: &[String]) -> Verdict {
        if !faults.is_empty() {
            Verdict::Wrong(faults)
        } else if compared == 0 {
            // Where the step's own numbers were left out nothing was judged.
            Verdict::NotAsked(format!("no number was judged: {left_out:?}"))
        } else {
            Verdict::NotRefused(compared)
        }
    }
}

/// The units of a step, in their order. No GPU is here.
pub trait Walk {
    /// All units, the ones to ask among them.
    fn units(&self) -> Vec<usize>;
    /// The nodes that the unit has to do with ([`nodes_of`]).
    fn nodes(&self, unit: usize) -> Vec<u64>;
    /// The unit, for a reader.
    fn name(&self, unit: usize) -> String;
    /// Judges the unit, whose inputs stand as the units before it left them, and puts back what it
    /// wrote.
    ///
    /// # Errors
    /// The run is broken.
    fn ask(&mut self, unit: usize) -> R<Verdict>;
    /// Runs the unit, for those after it.
    ///
    /// # Errors
    /// A launch failed.
    fn go_on(&mut self, unit: usize) -> R<()>;
}

/// What a walk found.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// The first unit that is wrong, by its name, and what is.
    pub first: Option<(String, Vec<String>)>,
    /// How many units before it were judged and not refused.
    pub not_refused: usize,
    /// Those before it that nobody could judge, and why. The fault may lie in one of them.
    pub not_asked: Vec<(String, String)>,
}

/// Whether one of the nodes `own` is from `nodes.0` to `nodes.1`.
fn lies_in(nodes: (u64, u64), own: &[u64]) -> bool {
    own.iter().any(|n| (nodes.0..=nodes.1).contains(n))
}

/// **Walks the units up to the first wrong one**, or after the last one to ask: those with a node
/// from `nodes.0` to `nodes.1`. A unit with no node at all, which makes words that others go by, is
/// told as one that nobody asked, wherever it stands before that last one.
///
/// # Errors
/// No unit is to be asked, or the run is broken.
pub fn first_wrong(on: &mut dyn Walk, nodes: (u64, u64), tell: &mut dyn FnMut(String)) -> R<Found> {
    let units = on.units();
    let mut left = units
        .iter()
        .filter(|u| lies_in(nodes, &on.nodes(**u)))
        .count();
    if left == 0 {
        return Err("no unit of the plan computes or stores a node between the two".into());
    }
    let mut found = Found::default();
    for unit in units {
        let own = on.nodes(unit);
        if own.is_empty() {
            let (name, why) = (
                on.name(unit),
                "it computes and stores no node of the graph".to_string(),
            );
            tell(format!("{name}: {:?}", Verdict::NotAsked(why.clone())));
            found.not_asked.push((name, why));
        } else if lies_in(nodes, &own) {
            let name = on.name(unit);
            let verdict = on.ask(unit)?;
            tell(format!("{name}: {verdict:?}"));
            match verdict {
                Verdict::Wrong(why) => {
                    found.first = Some((name, why));
                    return Ok(found);
                }
                Verdict::NotRefused(_) => found.not_refused += 1,
                Verdict::NotAsked(why) => found.not_asked.push((name, why)),
            }
            left -= 1;
            if left == 0 {
                break;
            }
        }
        on.go_on(unit)?;
    }
    Ok(found)
}

impl Found {
    /// The answer in a sentence, and what it does not say.
    pub fn told(&self) -> String {
        let open = match self.not_asked.len() {
            0 => String::new(),
            n => format!(
                "; {n} NOT ASKED, and the fault may lie there: {:?}",
                self.not_asked
            ),
        };
        match &self.first {
            Some((name, why)) => format!("WRONG FIRST: {name}: {why:?}; {} before it not refused{open}", self.not_refused),
            None => format!(
                "NONE REFUSED: {} units judged on the numbers that they read. What a kernel cannot be blamed for is left: weights that were loaded wrong, the graph's own formula, or the captured graph{open}",
                self.not_refused
            ),
        }
    }
}

/// The words of `FIRST_WRONG`.
#[derive(Debug, PartialEq, Eq)]
pub struct Asked {
    /// The words up to the place, its own the last one.
    pub words: Vec<u32>,
    /// The first and the last node.
    pub nodes: (u64, u64),
}

/// `said` is the value of `FIRST_WRONG`; `read` gives a file's text.
///
/// # Errors
/// It is not as [`super::first_wrong`] says, or the text has no such place.
pub fn words(said: &str, read: impl Fn(&str) -> R<String>) -> R<Asked> {
    let form =
        || format!("FIRST_WRONG={said:?}: a file of tokens, a place, the first node and the last");
    let [file, place, first, last] = said.split_whitespace().collect::<Vec<_>>()[..] else {
        return Err(form());
    };
    let number = |x: &str| x.parse::<u64>().map_err(|_| form());
    let (place, nodes) = (
        usize::try_from(number(place)?).map_err(|_| form())?,
        (number(first)?, number(last)?),
    );
    if nodes.0 > nodes.1 {
        return Err(form());
    }
    let word = |x: &str| {
        x.parse::<u32>()
            .map_err(|_| format!("{file}: {x:?} is no token's number"))
    };
    let mut words = read(file)?
        .split_whitespace()
        .map(word)
        .collect::<R<Vec<u32>>>()?;
    if place >= words.len() {
        return Err(format!(
            "{file} has {} tokens, and no place {place}",
            words.len()
        ));
    }
    words.truncate(place + 1);
    Ok(Asked { words, nodes })
}
