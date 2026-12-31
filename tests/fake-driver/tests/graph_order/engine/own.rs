//! **What a run came to, for a unit whose launches go by words that an earlier launch of the same
//! unit writes**, such as the order in which a sort left the rows. The contract has facts about
//! these words, and nobody can ask one before the word is there. So the launches go one at a time,
//! and each such fact is asked in front of the event that needs it ([`super::unit::in_turn`]).
//!
//! Where one does not hold, the launches after it are not made, since one may form an address from
//! the word. What stands in their places then is no result of theirs. [`Ran`] says so, and each
//! check has to say what it makes of that: a run that stopped is never read as one that ended.
//!
//! A captured graph goes whole: nobody can look at a word between its launches. [`replayed`] is the
//! one way to send it.
use super::ranges::{both, joined, without, Span};

type R<T> = Result<T, String>;

/// Bytes, each run with its place.
pub type Held = Vec<(Span, Vec<u8>)>;

/// What the error of a right run begins with that a word of the unit's own stopped
/// ([`Ran::whole`]).
pub const OWN_WORDS: &str =
    "a word that the unit wrote for itself breaks an entry fact, so what the run left is no result";

/// What a run of a unit came to.
#[must_use = "behind a run that stopped nothing that stands there is a result"]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ran {
    /// Every launch was made, by words of which each fact holds.
    Whole,
    /// A fact over the unit's own words does not hold: why. The launches after the word were not
    /// made; or, of a graph, they went by it.
    Stopped(String),
}

impl Ran {
    /// For a run that is to be right: one that stopped is an error, which begins with
    /// [`OWN_WORDS`].
    ///
    /// # Errors
    /// That one.
    pub fn whole(self) -> R<()> {
        match self {
            Ran::Whole => Ok(()),
            Ran::Stopped(why) => Err(format!("{OWN_WORDS}: {why}")),
        }
    }
}

/// A unit as launches and as a captured graph, on a GPU or on host memory. Each call has ended when
/// it returns.
pub trait Graphed {
    type Graph;
    fn get(&mut self, at: &[Span]) -> R<Held>;
    fn put(&mut self, x: &[(Span, Vec<u8>)]) -> R<()>;
    /// What holds one byte over and over, and which, as whoever runs the unit laid it and nobody
    /// wrote over since. It need not be read to be put back: it may be gigabytes.
    fn filled(&self) -> Filled {
        Filled::default()
    }
    /// Every byte of `x` becomes `byte`.
    fn fill(&mut self, x: &[Span], byte: u8) -> R<()> {
        let of = |x: &Span| {
            (
                *x,
                vec![byte; usize::try_from(x.bytes).unwrap_or(usize::MAX)],
            )
        };
        self.put(&x.iter().map(of).collect::<Vec<_>>())
    }
    /// The unit's launches, one at a time, with each fact over its own words asked in front of the
    /// event that needs it.
    fn launches(&mut self) -> R<Ran>;
    /// The graph, whole, and nothing asked.
    fn send(&mut self, g: &Self::Graph) -> R<()>;
    /// Whether an event of the unit goes by words of its own, as the tables stand now.
    fn goes_by_own(&self) -> bool;
    /// Asks the same facts of the words that stand there after the graph. One whose words a later
    /// launch wrote over is left out: whoever tells what was asked has to name it
    /// ([`super::unit::Unit::written_over`]).
    fn check_after_graph(&mut self) -> R<Ran>;
}

/// What the facts over a unit's own words are asked by, but for the words: the plan, the unit and
/// the event whose facts they are, the plan's numbers, and the first byte of each buffer with its
/// device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AskedBy {
    pub plan: usize,
    pub unit: usize,
    pub event: usize,
    pub ints: Vec<i64>,
    pub base: Vec<(u64, u64)>,
}

/// **The words over which a unit's own facts held**, the last few times. The facts are asked in
/// every run of a check, and most runs leave the same words. DeepSeek-V4's attention has a fact
/// over 30 million points, a second or two for each walk of it. Whether facts hold is a matter of
/// these numbers and bytes alone, so the same ones need no second walk; what did not hold is never
/// kept.
#[derive(Default)]
pub struct Walked(Vec<(AskedBy, Held)>);

/// The words of a unit under the tables of its step, of another step, and with a row's changed.
const KEPT: usize = 4;

impl Walked {
    /// Whether the facts held over just these words.
    pub fn held(&self, by: &AskedBy, words: &Held) -> bool {
        self.0.iter().any(|(b, w)| b == by && w == words)
    }

    /// They held.
    pub fn keep(&mut self, by: AskedBy, words: Held) {
        // Another unit's are asked no more: the list of one step may have 17 MB.
        self.0
            .retain(|(b, _)| (b.plan, b.unit) == (by.plan, by.unit));
        let same = self.0.iter().filter(|(b, _)| b.event == by.event).count();
        if same >= KEPT {
            if let Some(oldest) = self.0.iter().position(|(b, _)| b.event == by.event) {
                self.0.remove(oldest);
            }
        }
        self.0.push((by, words));
    }
}

/// Places that hold one byte over and over ([`Graphed::filled`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Filled {
    pub at: Vec<Span>,
    pub byte: u8,
}

impl Filled {
    /// Others are written now, `x`: they are known no more.
    pub fn written(&mut self, x: impl Iterator<Item = Span>) {
        if !self.at.is_empty() {
            self.at = without(&self.at, &joined(x.collect()));
        }
    }
}

/// **The launches once, and what they wrote put back**, whatever came of them. `writes`: all that
/// they may write, as the tables stand now.
///
/// # Errors
/// What the GPU gives.
pub fn tried<G: Graphed>(u: &mut G, writes: &[Span]) -> R<Ran> {
    let (writes, filled) = (joined(writes.to_vec()), u.filled());
    let at = joined(filled.at);
    let before = u.get(&without(&writes, &at))?;
    let ran = u.launches();
    let back = u
        .put(&before)
        .and_then(|()| u.fill(&both(&writes, &at), filled.byte));
    // The first error: on a card that is dead already the way back fails too.
    let ran = ran?;
    back?;
    Ok(ran)
}

/// **Sends the graph `g`**. Where its launches go by words of the unit's own they are made one at a
/// time first ([`tried`]), so no graph is sent over inputs with which a launch would go by a word
/// that breaks a fact. A kernel whose words come in another order each time, as a sort by an atomic
/// add may, can write others in the graph: so the facts are asked again of what the graph wrote.
///
/// # Errors
/// What the GPU gives.
pub fn replayed<G: Graphed>(u: &mut G, writes: &[Span], g: &G::Graph) -> R<Ran> {
    if !u.goes_by_own() {
        return u.send(g).map(|()| Ran::Whole);
    }
    match tried(u, writes)? {
        Ran::Whole => {}
        stopped => return Ok(stopped),
    }
    u.send(g)?;
    Ok(match u.check_after_graph()? {
        Ran::Stopped(why) => Ran::Stopped(format!("after the captured graph, {why}")),
        whole => whole,
    })
}
