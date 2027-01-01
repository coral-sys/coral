//! **Prompts whose words may be asked of a server that rounds** ([`Sure`]).
//!
//! The programs round each operator's result to bf16, and the separate program computes every logit
//! twice, with that rounding and without. The root of the mean square of the difference is what
//! rounding does to a logit here. The server rounds at the same places by other sums, so its logits
//! are off by as much and not by the same. Two of them are compared for a word, so their difference
//! is off by the root of 2 times that: a lead of [`LEAD`] times it is more than 5 of these. A
//! prompt is asked where every word has that lead in both ways. The prompts of the tests were
//! looked for by that rule alone, with no server; each is held to it again here.
use crate::model::WordsTold;
use crate::small::{LlamaInRanks, SmallModel};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The least lead of a word, in root mean squares of what rounding does to a logit.
pub const LEAD: f64 = 8.0;

/// The `n` words that the separate program told without rounding and with it, if they may be asked
/// of a server that rounds.
///
/// # Errors
/// They may not, and why.
pub fn sure_words([plain, rounded]: [WordsTold; 2], n: usize) -> Result<Vec<u32>, String> {
    if plain.words != rounded.words {
        let (a, b) = (plain.words, rounded.words);
        return Err(format!("{a:?}, and with rounding {b:?}"));
    }
    let logits = |t: &WordsTold| t.logits.concat();
    let pairs = logits(&plain).into_iter().zip(logits(&rounded));
    let squares: Vec<f64> = pairs.map(|(a, b)| (a - b).powi(2)).collect();
    let off = (squares.iter().sum::<f64>() / squares.len() as f64).sqrt();
    let lead = plain.lead.min(rounded.lead);
    if plain.words.len() != n || squares.is_empty() {
        return Err(format!("{} of {n} words", plain.words.len()));
    }
    if lead <= LEAD * off {
        return Err(format!("a word leads by {lead}, and rounding is {off}"));
    }
    Ok(plain.words)
}

/// A prompt and the words of the separate program.
#[derive(Clone, Debug)]
pub struct Sure {
    /// The prompt.
    pub prompt: Vec<u32>,
    /// The words behind it.
    pub words: Vec<u32>,
}

impl Sure {
    /// The first `n` words of the small Llama behind `prompt`.
    ///
    /// # Panics
    /// It is no prompt that may be asked.
    #[must_use]
    pub fn of(prompt: Vec<u32>, n: usize) -> Self {
        Self::by::<LlamaInRanks>(prompt, n).unwrap_or_else(|why| panic!("{why}"))
    }

    /// The first `n` words of the model `M` behind `prompt`.
    ///
    /// # Errors
    /// It is no prompt that may be asked, and why.
    pub fn by<M: SmallModel>(prompt: Vec<u32>, n: usize) -> Result<Self, String> {
        let told = [false, true].map(|r| M::told(r, &prompt, n));
        let words = sure_words(told, n).map_err(|why| format!("{prompt:?}: {why}"))?;
        Ok(Sure { prompt, words })
    }

    /// `n` prompts of the model `M` that may be asked for `words` words, of the lengths `lengths`
    /// in turn. Each is the first of 300 seeds of its own, from `first` on, that the rule
    /// takes, so which they are does not depend on how many processors look.
    ///
    /// # Panics
    /// The rule takes none of the 300.
    #[must_use]
    pub fn found<M: SmallModel>(
        first: u64,
        lengths: &[usize],
        n: usize,
        words: usize,
    ) -> Vec<Self> {
        Self::found_among::<M>(300, first, lengths, n, words)
    }

    /// The same with `many` seeds for each prompt, for a model of which the rule takes few.
    ///
    /// # Panics
    /// The rule takes none of them.
    #[must_use]
    pub fn found_among<M: SmallModel>(
        many: u64,
        first: u64,
        lengths: &[usize],
        n: usize,
        words: usize,
    ) -> Vec<Self> {
        let one = |i: usize| {
            let long = lengths[i % lengths.len()];
            let mut seeds = (0..many).map(|s| first + many * i as u64 + s);
            seeds
                .find_map(|s| Self::by::<M>(crate::model::prompt(s, long), words).ok())
                .unwrap_or_else(|| panic!("no prompt {i} of {long} words for {words}"))
        };
        let next = AtomicUsize::new(0);
        let some = || -> Vec<(usize, Self)> {
            let mine = std::iter::from_fn(|| Some(next.fetch_add(1, Ordering::Relaxed)));
            mine.take_while(|i| *i < n).map(|i| (i, one(i))).collect()
        };
        let hands = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let mut all: Vec<_> = std::thread::scope(|s| {
            let hands: Vec<_> = (0..hands).map(|_| s.spawn(some)).collect();
            let found = hands.into_iter().map(|t| t.join().expect("a sure prompt"));
            found.flatten().collect()
        });
        all.sort_by_key(|a| a.0);
        assert_eq!(all.len(), n, "prompts that may be asked");
        all.into_iter().map(|a| a.1).collect()
    }

    /// Those of `prompts`, each a seed and a length, worked out side by side.
    #[must_use]
    pub fn all<const N: usize>(prompts: [(u64, usize); N], n: usize) -> [Self; N] {
        std::thread::scope(|s| {
            let one = |(seed, long)| s.spawn(move || Sure::of(crate::model::prompt(seed, long), n));
            prompts.map(one).map(|t| t.join().expect("a sure prompt"))
        })
    }
}
