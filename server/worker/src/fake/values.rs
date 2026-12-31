//! Auxiliary inputs of requests ("values"), in the session of [`super`]. Some tokens of a prompt
//! stand for a value. A batch of its own computes the value into a unit, and the tokens that stand
//! for it read it there. A batch is refused where the engine would refuse it. A batch by a plan
//! that can read units, though no request in it reads one, is noted.
use super::*;

/// The session's state for values.
#[derive(Clone, Debug, Default)]
pub(crate) struct Units {
    /// The plan that computes a value, and the plans whose batches can read one.
    pub(crate) plan: u32,
    pub(crate) using: Vec<u32>,
    /// How many tokens stand for one value.
    pub(crate) tokens_per_value: u32,
    /// For each unit, the value that it holds and the batch that computed it.
    pub(crate) held: Vec<Option<(u32, u64)>>,
    /// The batches in flight, the oldest first: whether each computes a value.
    pub(crate) way: VecDeque<bool>,
    pub(crate) depth: usize,
    /// The requests whose values the session keeps: from a request's admission until it is over and
    /// somebody asks for the next value.
    pub(crate) kept: Vec<u64>,
    /// How many values were computed.
    pub(crate) made: u32,
    /// A value that its plan does not take.
    pub(crate) bad: Option<u32>,
    /// The next wait for the batch of a value ends with a fault.
    pub(crate) faults: bool,
    /// The batches of a plan of `using` in which no request read a value: the plan, and the steps
    /// of all requests together.
    pub(crate) lone: Vec<(u32, u32)>,
    /// This many of the next batches that read a value find it gone.
    pub(crate) gone: u32,
}

impl Units {
    /// `n` units, for values of `tokens_per_value` tokens. Plan `plan` computes a value, and the
    /// plans `using` read them.
    pub(crate) fn new(n: usize, tokens_per_value: u32, plan: u32, using: &[u32]) -> Self {
        Units {
            plan,
            using: using.to_vec(),
            tokens_per_value,
            held: vec![None; n],
            depth: 1,
            ..Units::default()
        }
    }

    fn lies(&self, number: u32) -> bool {
        self.held.iter().flatten().any(|(n, _)| *n == number)
    }

    /// The values that the tokens `from..to` of a prompt with `values` read.
    pub(crate) fn read(&self, values: &[(u32, u32)], from: u32, to: u32) -> Vec<(u32, u32)> {
        values
            .iter()
            .copied()
            .filter(|(first, _)| *first < to && first + self.tokens_per_value > from)
            .collect()
    }

    /// Why a batch of plan `plan` is refused, if it is. `requests` has for each request the values
    /// of its prompt and the range of tokens that it runs.
    #[allow(
        clippy::type_complexity,
        reason = "of each request its values and its tokens, as the seam has them"
    )]
    pub(crate) fn refuses(
        &self,
        plan: u32,
        requests: &[(&[(u32, u32)], u32, u32)],
    ) -> Option<CallRefusalWire> {
        let told = self.using.contains(&plan);
        for (values, from, to) in requests {
            for (first, number) in self.read(values, *from, *to) {
                match () {
                    () if !told => return Some(CallRefusalWire::BadBinding),
                    () if first < *from || first + self.tokens_per_value > *to => {
                        return Some(CallRefusalWire::OutOfRange)
                    }
                    () if !self.lies(number) => return Some(CallRefusalWire::NotStored),
                    () => {}
                }
            }
        }
        None
    }
}

impl World {
    fn values_of(&self, q: ReqIdWire) -> &'static [(u32, u32)] {
        self.reqs
            .get(&q.number)
            .filter(|r| r.live)
            .map_or(&[], |r| r.asked.values)
    }

    /// [`BatchExecutor::values_for`]. Whatever is asked, the values of ended requests go first. The
    /// unit is chosen as in the engine: an empty one, else the oldest that no piece reads, else the
    /// oldest that only a later piece reads.
    pub(crate) fn computes(
        &mut self,
        plan: u32,
        next: &[(ReqIdWire, u32, u32)],
    ) -> Result<Option<InvocationIdWire>, CallErrWire> {
        if let Some(u) = &mut self.values {
            u.kept.retain(|q| self.reqs.get(q).is_some_and(|r| r.live));
        }
        let Some(u) = &self.values else {
            return Ok(None);
        };
        assert_eq!(plan, u.plan);
        let reads: Vec<Vec<u32>> = next
            .iter()
            .map(|(q, from, to)| {
                u.read(self.values_of(*q), *from, *to)
                    .iter()
                    .map(|v| v.1)
                    .collect()
            })
            .collect();
        let lacks =
            (0..reads.len()).find_map(|p| Some((p, *reads[p].iter().find(|n| !u.lies(**n))?)));
        let Some((p, number)) = lacks else {
            return Ok(None);
        };
        let unread = |n: usize| {
            let free = |i: &usize| {
                u.held[*i].is_some_and(|(v, _)| !reads[..n].iter().flatten().any(|r| *r == v))
            };
            (0..u.held.len())
                .filter(free)
                .min_by_key(|i| u.held[*i].map(|h| h.1))
        };
        let unit = u
            .held
            .iter()
            .position(Option::is_none)
            .or_else(|| unread(reads.len()))
            .or_else(|| unread(p + 1));
        let Some(unit) = unit else { return Ok(None) };
        if u.way.len() >= u.depth {
            return refused(CallRefusalWire::Full);
        }
        if u.bad == Some(number) {
            return refused(CallRefusalWire::BadBinding);
        }
        (self.batches, self.looks) = (self.batches + 1, 0);
        let invocation = self.batches;
        if let Some(u) = &mut self.values {
            u.held[unit] = Some((number, invocation));
            u.way.push_back(true);
            u.made += 1;
        }
        Ok(Some(InvocationIdWire(invocation)))
    }

    /// [`BatchExecutor::piece_end`].
    pub(crate) fn ends_at(&self, q: ReqIdWire, from: u32, to: u32, units: u32) -> u32 {
        let Some(u) = &self.values else { return to };
        let mut seen: Vec<u32> = vec![];
        for (first, number) in u.read(self.values_of(q), from, to) {
            if !seen.contains(&number) {
                if seen.len() as u32 >= units {
                    return first;
                }
                seen.push(number);
            }
        }
        to
    }

    /// [`BatchExecutor::aux_inputs_ready`].
    pub(crate) fn all_lie(&self, q: ReqIdWire, from: u32, to: u32) -> bool {
        self.values.as_ref().is_none_or(|u| {
            u.read(self.values_of(q), from, to)
                .iter()
                .all(|(_, n)| u.lies(*n))
        })
    }

    /// The oldest batch in flight is over. `value`: whether the caller expects it to be one that
    /// computes a value.
    pub(crate) fn way_over(&mut self, value: bool) {
        if let Some(u) = &mut self.values {
            assert_eq!(
                u.way.pop_front(),
                Some(value),
                "a wait for the other kind of batch"
            );
        }
    }
}
