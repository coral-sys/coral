//! **Requests of a random run** ([`script`]): they come, share first pages, end in every way there
//! is and read as they like, each heard against the tokens that follow from its own prompt
//! ([`hears`], by `two_gpus::story`). A test names `two_gpus` at its root.
#![allow(dead_code, reason = "each test uses part of it")]
use crate::two_gpus::story::{next, story};
use coral_runtime_requests::EndWire;
use std::collections::BTreeSet;

/// A request of a random run, and when it comes.
pub struct Asked {
    pub at: usize,
    pub prompt: Vec<u32>,
    pub most: u32,
    pub stop: Option<u32>,
    /// Its client leaves once it has heard so many tokens.
    pub leaves: Option<usize>,
    /// Its client reads in one turn of so many.
    pub every: usize,
}

/// The tokens, each with its position, that a request's row computes on and that no token comes
/// after.
pub type Faults = BTreeSet<(i64, i64)>;

/// What a client heard, and its request's end: none if it left first.
pub type Heard = (Vec<i64>, Option<EndWire>);

impl Asked {
    /// The token and the position that the row of its first token computes on.
    pub fn last(&self) -> (i64, i64) {
        (
            i64::from(*self.prompt.last().expect("a token")),
            self.prompt.len() as i64 - 1,
        )
    }
}

/// What it hears if its client stays.
pub fn hears(a: &Asked, faults: &Faults) -> (Vec<i64>, EndWire) {
    let mut on = a.last();
    let mut tokens = vec![];
    while tokens.len() < a.most as usize {
        if faults.contains(&on) {
            return (tokens, EndWire::Fault);
        }
        on = (next(on.0, on.1), on.1 + 1);
        tokens.push(on.0);
        if a.stop.map(i64::from) == Some(on.0) {
            break;
        }
    }
    (tokens, EndWire::Done)
}

/// 40 requests in 60 turns. `long`: their input has over 200 pages, more than the pool. Many begin
/// with pages that others have too, and some end by a stop token, by a fault, or since the client
/// left.
pub fn script(mut seed: u64, long: bool) -> (Vec<Asked>, Faults) {
    let mut below = |n: u32| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 33) % u64::from(n)) as u32
    };
    let mut faults = Faults::new();
    let asked = (0..40).map(|_| {
        let (group, pages) = (below(4), below(4));
        let tail = 1 + below(20) + if long { 80 } else { 0 };
        let mut prompt: Vec<u32> = (0..16 * pages).map(|i| 100 + 200 * group + i).collect();
        prompt.extend((0..tail).map(|_| 1 + below(3000)));
        let most = 1 + below(24);
        let at = below(most) as usize;
        let tokens = story(&prompt, most as usize);
        let mut a = Asked {
            at: below(60) as usize,
            prompt,
            most,
            stop: None,
            leaves: None,
            every: 1,
        };
        match below(8) {
            0 | 1 => a.stop = Some(u32::try_from(tokens[at]).expect("a token")),
            2 => {
                let on = if at == 0 { a.last().0 } else { tokens[at - 1] };
                let _new = faults.insert((on, (a.prompt.len() + at) as i64 - 1));
            }
            3 => a.leaves = Some(at),
            4 => a.every = 3 + below(9) as usize,
            _ => {}
        }
        a
    });
    (asked.collect(), faults)
}

/// The requests whose client heard another token or another end than its prompt gives, each with
/// both. One that left heard the first tokens.
pub fn misheard(asked: &[Asked], faults: &Faults, heard: &[Heard]) -> Vec<(usize, String)> {
    let mut wrong = vec![];
    for (i, (a, (tokens, end))) in asked.iter().zip(heard).enumerate() {
        let want = hears(a, faults);
        let right = match end {
            None => a.leaves.is_some() && want.0.starts_with(tokens),
            Some(end) => (tokens, *end) == (&want.0, want.1),
        };
        if !right {
            wrong.push((
                i,
                format!("request {i} heard {tokens:?}, {end:?}, not {want:?}"),
            ));
        }
    }
    wrong
}
