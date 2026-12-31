//! **The walk over all states** ([`walk`]), breadth first, so that what goes wrong is told by the
//! shortest way to it. It asks of each state whether it is right, and of the whole that the run can
//! still come to its end from everywhere, without anybody leaving.
use crate::moves::{moves, ModelMet, ModelMove};
use crate::state::State;
use crate::Setting;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher, Hash, Hasher};

/// What a walk found.
#[derive(Debug, Default)]
pub struct ModelFound {
    pub states: usize,
    pub steps: usize,
    /// What was met, a bit each ([`ModelMet`]).
    pub met: u32,
    /// What went wrong first, and the moves to it.
    pub wrong: Option<(String, Vec<ModelMove>)>,
    /// The walk stopped at its limit: nothing is said of the rest.
    pub cut: bool,
}

impl ModelFound {
    /// What it did not meet.
    pub fn missed(&self) -> Vec<ModelMet> {
        ModelMet::ALL
            .into_iter()
            .filter(|m| self.met >> *m as u32 & 1 == 0)
            .collect()
    }
}

/// Two hashes of a state in place of the state itself: 128 bits, so that two of some million states
/// share them by no chance that counts.
fn mark(st: &State) -> u128 {
    let mut one = DefaultHasher::new();
    st.hash(&mut one);
    let mut two = DefaultHasher::new();
    (0x9e37_79b9_u32, st).hash(&mut two);
    u128::from(one.finish()) << 64 | u128::from(two.finish())
}

/// The marks are hashes already.
#[derive(Default)]
struct Plain(u64);

impl Hasher for Plain {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {}
    fn write_u128(&mut self, x: u128) {
        self.0 = x as u64;
    }
}

type Marks<S> = HashMap<u128, u32, S>;

/// Walks over every state of `s`, `limit` at the most.
pub fn walk(s: &Setting, limit: usize) -> ModelFound {
    let first = State::new(s).named_anew(s);
    let mut seen: Marks<BuildHasherDefault<Plain>> =
        HashMap::with_hasher(BuildHasherDefault::default());
    walk_with(s, limit, first, &mut seen)
}

fn walk_with<S: BuildHasher>(
    s: &Setting,
    limit: usize,
    first: State,
    seen: &mut Marks<S>,
) -> ModelFound {
    let mut found = ModelFound::default();
    seen.insert(mark(&first), 0);
    // The state before each, and the move from there. The states after each, by where their list
    // starts.
    let mut from: Vec<(u32, ModelMove)> = vec![(0, ModelMove::Stops)];
    let (mut after, mut starts, mut over) =
        (Vec::<u32>::new(), Vec::<usize>::new(), Vec::<bool>::new());
    let mut next = VecDeque::from([first]);
    let way = |from: &[(u32, ModelMove)], mut at: usize| {
        let mut all = vec![];
        while at != 0 {
            all.push(from[at].1);
            at = from[at].0 as usize;
        }
        all.reverse();
        all
    };
    while let Some(st) = next.pop_front() {
        let at = starts.len();
        starts.push(after.len());
        over.push(st.is_over(s));
        let steps = moves(&st, s);
        if steps.iter().all(|step| step.by.is_from_outside()) && !st.is_over(s) {
            found.wrong = Some((
                "nothing happens any more unless somebody leaves, and the run is not over".into(),
                way(&from, at),
            ));
            break;
        }
        for step in steps {
            found.steps += 1;
            found.met |= step.met;
            let told = step.to.and_then(|to| to.is_right(s).map(|()| to));
            let to = match told {
                Ok(to) => to,
                Err(why) => {
                    let mut all = way(&from, at);
                    all.push(step.by);
                    found.wrong = Some((why, all));
                    found.states = from.len();
                    return found;
                }
            };
            let new = from.len() as u32;
            let id = *seen.entry(mark(&to)).or_insert(new);
            if id == new {
                from.push((at as u32, step.by));
                next.push_back(to);
            }
            if !step.by.is_from_outside() {
                after.push(id);
            }
        }
        if from.len() > limit {
            found.cut = true;
            break;
        }
    }
    found.states = from.len();
    if !found.cut && found.wrong.is_none() {
        if let Some(at) = never_over(&after, &starts, &over) {
            found.wrong = Some((
                "from here the run never comes to its end".into(),
                way(&from, at),
            ));
        }
    }
    found
}

/// A state from which no way leads to one where the run is over.
fn never_over(after: &[u32], starts: &[usize], over: &[bool]) -> Option<usize> {
    let n = starts.len();
    let end = |i: usize| starts.get(i + 1).copied().unwrap_or(after.len());
    // The states before each one.
    let mut count = vec![0_usize; n + 1];
    after.iter().for_each(|b| count[*b as usize + 1] += 1);
    for i in 0..n {
        count[i + 1] += count[i];
    }
    let (mut before, mut at) = (vec![0_u32; after.len()], count.clone());
    for i in 0..n {
        for b in &after[starts[i]..end(i)] {
            let b = *b as usize;
            before[at[b]] = i as u32;
            at[b] += 1;
        }
    }
    let mut ends = over.to_vec();
    let mut todo: Vec<usize> = (0..n).filter(|i| over[*i]).collect();
    while let Some(i) = todo.pop() {
        for b in &before[count[i]..count[i + 1]] {
            if !std::mem::replace(&mut ends[*b as usize], true) {
                todo.push(*b as usize);
            }
        }
    }
    ends.iter().position(|e| !e)
}
