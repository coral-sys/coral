//! **The drafter of a deployment** ([`of`]), made from the plans that only propose tokens, each
//! behind one class of batches. A deployment without such a plan has no
//! drafter. A draft token never goes to a client as it is: the decode rule judges each.
//!
//! **The block of a pass is written here word by word**, as its plan lays it out
//! ([`ProposingPlanLayout`]). There are three kinds of pass:
//! - The first pass of a batch ([`TokenRule::Every`]) has every row that the model's batch had,
//!   with the token after it, so that every position of the network's cache is written. This
//!   includes rows that the decode rule refused, which a later row overwrites.
//! - Each further pass ([`TokenRule::One`]) has one row for each request that wants draft
//!   tokens, and continues from the draft token before.
//! - A block ([`TokenRule::Block`]) has a few rows for each such request, at the positions
//!   after its last token.
//!
//! A position in the cache is named by the request's row and place, and the session fills in the
//! number. If the session refuses a pass, only the draft tokens of that batch are lost.
use coral_plan_schema::data::{AssertWire, ContractWire, DeploymentWire, PlanWire, WordKindWire};
use coral_plan_schema::planned::{PlanPurpose, PlanUses};
use coral_plan_schema::token_step::ops::FIRST_LARGEST;
use coral_plan_schema::token_step::{ProposingPlanLayout, PassWords, PassLayout, TokenRule};
use coral_server_worker::wire::{
    InvocationIdWire, IntKind, PassPositionsWire, PassRunWire, PassStageWire, PassWire, PassValue,
    BatchIndex,
};
use coral_server_worker::{Drafter, DraftOutput, DraftBatch};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// A drafter that the scheduler asks behind each batch.
#[derive(Clone)]
pub struct Drafting(pub Arc<dyn Drafter>);

impl fmt::Debug for Drafting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Drafting")
    }
}

/// The drafter of the plans of `d`. `None`: no plan proposes. Requests share pages also beside this
/// network, and with them what the network keeps there (`BatchScheduler::drafting`).
///
/// # Errors
/// - A plan proposes behind no plan that runs steps, or by no pass.
/// - Two plans of the same kind propose behind one plan.
/// - A plan that takes prompts has one with further passes behind it and none with the first pass
///   alone.
/// - A plan that takes prompts has none with the first pass alone behind it.
/// - The tables of a block do not fit it.
pub fn of(d: &DeploymentWire, uses: &PlanUses) -> Result<Option<Drafting>, String> {
    let (mut behind, mut alone) = (BTreeMap::new(), BTreeMap::new());
    let first_largest = (0u64..)
        .zip(&d.policy.ops)
        .filter(|(_, o)| o.id == FIRST_LARGEST);
    let first_largest: Vec<u64> = first_largest.map(|(i, _)| i).collect();
    let mute = mute(&d.contracts, &first_largest);
    for draft in uses.proposing.iter().flatten() {
        let q = draft.plan;
        let kind = |q: u64| Some(uses.plans.get(usize::try_from(q).ok()?)?.purpose);
        let (Some(PlanPurpose::RunsAfter(p)), Some(plan)) = (kind(q), d.plans.get(q as usize))
        else {
            return Err(format!("plan {q} drafts, and runs after no other"));
        };
        let Some(PlanPurpose::Steps(of)) = kind(p) else {
            return Err(format!(
                "plan {q} drafts behind plan {p}, which runs no steps"
            ));
        };
        if draft.passes.is_empty() {
            return Err(format!(
                "plan {q} is to draft behind plan {p} and has no pass"
            ));
        }
        let made = PassWriter::new(draft, plan, (of.requests, of.steps))
            .map_err(|why| format!("draft plan {q}: {why}"))?;
        let of = if draft.passes.iter().any(|w| w.tokens != TokenRule::Every) {
            &mut behind
        } else {
            &mut alone
        };
        if of.insert(few(p), PassWriter { mute, ..made }).is_some() {
            return Err(format!("two plans draft behind plan {p}"));
        }
    }
    if behind.is_empty() && alone.is_empty() {
        return Ok(None);
    }
    // Behind a piece of a prompt it can be that no request wants a draft token. Then a plan of
    // several passes does not run ([`PassWriter::passes_behind`]), and the draft model's cache
    // would lack that piece.
    let prompts = |k: PlanPurpose| matches!(k, PlanPurpose::Steps(l) if l.takes_prompts);
    let takes = |p: &u32| {
        uses.plans
            .get(*p as usize)
            .is_some_and(|u| prompts(u.purpose))
    };
    if let Some((p, b)) = behind
        .iter()
        .find(|(p, _)| takes(p) && !alone.contains_key(p))
    {
        let (q, n) = (lock(&b.pass).plan, b.rules.len());
        return Err(format!(
            "plan {q}, behind plan {p}, drafts by {n} passes behind a class which takes prompts"
        ));
    }
    let drafter = ByPlans {
        all: behind,
        alone,
        last_pass_proposes: AtomicBool::new(true),
    };
    // The network's positions for such a prompt would stay unwritten. So neither its request nor a
    // later one that finds its pages could draft from what is before them, and nothing would say
    // why.
    let bare = (0u32..)
        .zip(&uses.plans)
        .find(|(p, u)| prompts(u.purpose) && !drafter.alone.contains_key(p));
    if let Some((p, u)) = bare {
        return Err(format!(
            "plan {p}, {:?}, takes prompts, and no plan of one pass drafts behind it: nobody could draft from the prompts that it runs",
            u.purpose
        ));
    }
    Ok(Some(Drafting(Arc::new(drafter))))
}

/// The draft plans, by the number of the serving plan whose batches they follow.
struct ByPlans {
    /// The plans with every pass of the network.
    all: BTreeMap<u32, PassWriter>,
    /// The plans with the first pass alone. That pass gives a draft token itself, or it only keeps
    /// the rows of a batch after which no request wants one.
    alone: BTreeMap<u32, PassWriter>,
    /// Whether the last pass that [`Drafter::prepare_draft_pass`] gave leaves draft tokens.
    last_pass_proposes: AtomicBool,
}

impl ByPlans {
    fn each(&self) -> impl Iterator<Item = &PassWriter> {
        self.all.values().chain(self.alone.values())
    }

    /// The draft plan to run behind `batch`, a batch of plan `plan`: the one with every pass if
    /// some request wants a draft token, else the one with the first pass alone.
    ///
    /// **If there is no plan with the first pass alone, no pass runs behind a batch without such a
    /// request**, and the network's rows for its positions stay unwritten. With a network that
    /// needs the next token this happens at each page's end when a request runs alone, and the
    /// request then drafts without its history before that point. So a target has such a plan
    /// beside each one of several passes.
    fn of(&self, plan: u32, batch: &DraftBatch) -> Option<&PassWriter> {
        let (all, alone) = (self.all.get(&plan), self.alone.get(&plan));
        if batch.requests.iter().any(|r| r.resume_step.is_some()) {
            all.or(alone)
        } else {
            alone.or(all)
        }
    }
}

/// A plan that proposes tokens. **Its pass is allocated once, when the server starts**, with every
/// run as long as its table, and reused: each pass writes the words of its rows, and zeros where
/// the last one had more.
struct PassWriter {
    /// The most requests of the batch that a pass follows. `steps`: the most rows of that batch.
    requests: usize,
    steps: usize,
    /// The rows of each pass.
    rules: Vec<PassRule>,
    /// For each pass, the first byte of its draft tokens in what the host reads.
    draft_tokens: Vec<usize>,
    /// Its draft tokens are picked by a kernel that does not report a number that is not finite
    /// ([`mute`]).
    mute: bool,
    /// The least and the most of each parameter, in this order: the pages, the rows, the requests,
    /// those that give a draft token, the rows of the block table, the pages of each further store,
    /// and the rows of each block.
    ranges: Vec<(i64, i64)>,
    /// A pick table says which rows of the first pass give a draft token. Without one all of them
    /// do.
    picks: bool,
    /// The table that each run of the pass holds: its pass and its contents. `None`: zeros between
    /// two tables.
    tables: Vec<Option<(usize, PassWords)>>,
    pass: Mutex<PassWire>,
    kept: Mutex<Kept>,
}

/// The rows of a pass and what it does with them.
#[derive(Clone, Copy)]
struct PassRule {
    rows: TokenRule,
    /// How many positions its row, of a pass with one for each request, is after the row that gives
    /// the first draft token, as the planner says it ([`PassLayout::ahead`]). 0: that row again.
    ahead: u32,
    /// A pass before it has proposed a draft token.
    fed: bool,
    /// The rows a request has in the block before it.
    block: Option<u32>,
    /// It writes rows into the cache, so the session is told which.
    keeps: bool,
    /// It reads a token.
    reads: bool,
}

impl PassRule {
    /// The position of the row that this pass, which has one for each request, computes. `behind`:
    /// the position after the row that gives the first draft token.
    fn position(&self, behind: u32) -> u32 {
        (behind + self.ahead).saturating_sub(1)
    }
}

/// `n`, a number of rows from a plan, in 32 bits. No plan has more.
fn few(n: u64) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// The rule of each of `passes`. `keeps`: whether the pass with an index has a table of cache
/// slots. `Err`: a pass that computes a kept row again and stores one too, over what the first one
/// made.
fn rules(passes: &[PassLayout], keeps: impl Fn(usize) -> bool) -> Result<Vec<PassRule>, String> {
    let mut before = PassRule {
        rows: TokenRule::Every,
        ahead: 0,
        fed: false,
        block: None,
        keeps: false,
        reads: false,
    };
    let of = |(k, w): (usize, &PassLayout)| {
        let keeps = keeps(k);
        if w.tokens == TokenRule::One && w.ahead == 0 && keeps {
            return Err(format!(
                "pass {k} stores a row that an earlier one has stored"
            ));
        }
        let rule = PassRule {
            rows: w.tokens,
            ahead: few(w.ahead),
            keeps,
            reads: w.token.is_some(),
            ..before
        };
        before.fed |= w.proposed_tokens.is_some();
        if let TokenRule::Block { tokens, .. } = w.tokens {
            before.block = Some(few(tokens));
        }
        Ok(rule)
    };
    passes.iter().enumerate().map(of).collect()
}

/// Buffers that a pass leaves for the next one.
#[derive(Default)]
struct Kept {
    passes: BatchPasses,
    /// How many words of each run the last pass wrote. After them the run has zeros.
    written: Vec<usize>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Writes the words `all` at the start of `run`, and zeros after them up to `written`, where the
/// last ones ended. `false`: the run is shorter.
fn put(run: &mut [PassValue], written: &mut usize, all: impl Iterator<Item = PassValue>) -> bool {
    let (mut n, had) = (0, std::mem::replace(written, run.len()));
    for word in all {
        let Some(place) = run.get_mut(n) else {
            return false;
        };
        *place = word;
        n += 1;
    }
    run[n..had.max(n)].fill(PassValue::Number(0));
    *written = n;
    true
}

/// The settings of a request that takes the likeliest token, as the decode rule writes them for a
/// row: temperature 0, no bound on the number of tokens, `top_p` 1.0 as the bits of a 32-bit float,
/// `min_p` 0, and no seed. The sampler refuses a `top_p` of 0.
const GREEDY_SETTINGS: [i64; 7] = [0, 0, 0x3F80_0000, 0, 0, 0, 0];

/// What a sampler gives in the place of a token for a row with a number that is not finite.
const NOT_FINITE: i64 = -2;

/// Whether a kernel that picks draft tokens gives a token for every row, also for one with a number
/// that is not finite. `first_largest`: the operators of that name, by their numbers.
///
/// A number that is not finite is outside [`FIRST_LARGEST`], so its kernel may give anything for
/// such a row. vLLM's gives token ID 0, and its contract says of every result that it is 0 or more:
/// so none can be [`NOT_FINITE`]. A contract that does not say so is of a kernel that reports the
/// row, as a sampler does.
///
/// All contracts of the deployment are asked, not those that a draft plan's units name: these say
/// nothing of values, and the whole contract of each kernel stands beside them.
fn mute(contracts: &[ContractWire], first_largest: &[u64]) -> bool {
    // A 64-bit word that is 0 or more by itself, in every row.
    let from_zero = |f: &AssertWire| {
        let AssertWire::AllHold {
            guards, conclusion, ..
        } = f
        else {
            return false;
        };
        let alone = guards.is_empty()
            && conclusion.linear.constant <= 0
            && conclusion.linear.terms.is_empty()
            && conclusion.linear.stride_terms.is_empty();
        alone && matches!(&conclusion.words[..], [(1, w)] if w.kind == WordKindWire::I64)
    };
    contracts
        .iter()
        .filter(|c| c.body.iter().any(|n| first_largest.contains(&n.op)))
        .any(|c| c.events.iter().flat_map(|e| &e.int_post).any(from_zero))
}

/// Whether the first pass may have computed numbers that are not finite for a request, judged by
/// its draft tokens `tokens`, where a [`mute`] kernel picks them. That pick gives token ID 0 for
/// such a row and does not report it. Each later pass goes on from that row, so it gives 0 too.
///
/// Token ID 0 is also a token of the vocabulary, so this can be wrong if all of them are 0. Then
/// the draft tokens are not used, and the request's pages are not shared.
///
/// **A first draft token other than 0 clears the request**, whatever follows it: the first pass had
/// finite numbers, and only its rows stay in the pages. Where a later pass writes, the first pass
/// of a later step writes again before that position is in a page that stays. That need not be the
/// next step, which may have fewer rows.
///
/// It is asked only if a draft token was wanted. `prompt`: the batch had more than one row of the
/// request, as with a prompt's last piece. Then a single 0 counts as well, since other requests may
/// read the prompt's pages from then on. Behind a single row, a single 0 may be a real draft token.
fn of_no_number(tokens: &[u32], prompt: bool) -> bool {
    (prompt || tokens.len() > 1) && !tokens.is_empty() && tokens.iter().all(|t| *t == 0)
}

/// The kind of the words of a table, and the bytes of one.
fn word_of(what: PassWords) -> (IntKind, u64) {
    match what {
        PassWords::Place | PassWords::PickedPlace | PassWords::Slots => (IntKind::I64, 8),
        PassWords::Settings | PassWords::PickedSettings => (IntKind::U32, 4),
        _ => (IntKind::I32, 4),
    }
}

/// The rows of the passes behind one invocation.
#[derive(Default)]
struct BatchPasses {
    /// For each request, in the order of the batch: its cached positions before the first pass,
    /// and its rows in that pass.
    first: Vec<(u32, u32)>,
    /// For each request the position after its row that gives the first draft token. `None`: it
    /// gets none.
    behind: Vec<Option<u32>>,
    /// The requests that get draft tokens, each with the row of the batch that gives its first
    /// one, and the position after that row.
    picked: Vec<(BatchIndex, u32, u32)>,
    /// For each of these, the token after that row.
    resume_tokens: Vec<PassValue>,
}

impl BatchPasses {
    /// For each request the cached positions before the pass, and its rows in it.
    ///
    /// **A request without a row in a pass is given with all of its positions before it.** They
    /// count from [`PassWords::FirstRow`] up to its length ([`PassWords::Lens`]), and the first may
    /// be anywhere up to that length, as for a request that has ended or came back from host
    /// memory. A block gives such a request in the same way. A pass behind a block reads no
    /// positions.
    fn stage(&self, pass: PassRule) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.first
            .iter()
            .zip(&self.behind)
            .map(move |(first, behind)| match (pass.rows, behind) {
                (TokenRule::Every, _) => *first,
                (TokenRule::Block { tokens, .. }, Some(behind)) => (*behind, few(tokens)),
                (TokenRule::One, Some(behind)) => (pass.position(*behind), 1),
                (TokenRule::One, None) if pass.block.is_some() => (0, 0),
                (TokenRule::Block { .. } | TokenRule::One, None) => (first.0 + first.1, 0),
            })
    }

    /// Request `s` gets its first draft token from its own row `j`, which `token` follows. Its rows
    /// begin at row `at` of the batch.
    fn pick(&mut self, s: BatchIndex, at: u32, j: u32, token: PassValue) {
        let behind = self.first[s.index()].0 + j + 1;
        self.behind[s.index()] = Some(behind);
        self.picked.push((s, at + j, behind));
        self.resume_tokens.push(token);
    }
}

/// How many positions the passes look back over at most ([`PassStageWire::reach`]), for all of them
/// read from one place. That is a window only for passes that draft: if the first one attends too,
/// for every step of the batch, each of its rows would need a window of its own, and it reads all.
/// `Err`: more than 32 bits hold.
fn reach_of(passes: &[PassLayout]) -> Result<u32, String> {
    let of = |w: &PassLayout| {
        if w.tokens == TokenRule::Every {
            w.reach.map(|_| 0)
        } else {
            w.reach
        }
    };
    let widest = passes
        .iter()
        .filter_map(of)
        .reduce(|a, b| if a == 0 || b == 0 { 0 } else { a.max(b) });
    u32::try_from(widest.unwrap_or(0))
        .map_err(|_| format!("its passes look back over {widest:?} positions"))
}

/// The numbers `all` as words of a pass.
fn numbers(all: impl Iterator<Item = i64>) -> impl Iterator<Item = PassValue> {
    all.map(PassValue::Number)
}

impl PassWriter {
    fn new(
        draft: &ProposingPlanLayout,
        plan: &PlanWire,
        class: (u64, u64),
    ) -> Result<PassWriter, String> {
        let (frame, passes) = (&plan.frame, &draft.passes[..]);
        let bytes_of = |b: u64| -> Option<u64> {
            let b = frame.buffers.get(b as usize)?;
            let tiles = frame
                .allocs
                .get(b.alloc as usize)?
                .tiles
                .get(b.first as usize..(b.first + b.count) as usize)?;
            let bytes = |t: &coral_plan_schema::data::LinearWire| {
                t.terms
                    .is_empty()
                    .then_some(t.constant)
                    .and_then(|c| u64::try_from(c).ok())
            };
            tiles.iter().map(bytes).sum()
        };
        // The parts of a block are in the order of their buffers, as startup takes them
        // (`open_places`).
        let mut parts: BTreeMap<u64, Vec<(u64, usize, PassWords)>> = BTreeMap::new();
        for t in &draft.tables {
            let part = (t.at, t.pass as usize, t.words);
            parts.entry(t.buffer.0).or_default().push(part);
        }
        let (mut runs, mut tables) = (Vec::new(), Vec::new());
        for (buffer, mut of) in parts {
            of.sort_by_key(|t| t.0);
            let bytes =
                bytes_of(buffer).ok_or_else(|| format!("inbox {buffer} has no fixed length"))?;
            let mut run = |kind, n: u64, table| {
                if n > 0 {
                    runs.push(PassRunWire {
                        buffer,
                        kind,
                        words: vec![PassValue::Number(0); n as usize],
                    });
                    tables.push(table);
                }
            };
            // The zeros from one byte to another, as 32-bit words.
            let zeros = |from: u64, to: u64| {
                to.checked_sub(from)
                    .filter(|n| n % 4 == 0)
                    .ok_or("its tables do not fit their buffer")
                    .map(|n| n / 4)
            };
            run(
                IntKind::U32,
                zeros(0, of.first().map_or(bytes, |t| t.0))?,
                None,
            );
            let ends = of.iter().skip(1).map(|t| t.0).chain([bytes]);
            for ((first, k, what), end) in of.iter().zip(ends) {
                let (kind, width) = word_of(*what);
                let words = zeros(*first, end)? * 4 / width;
                run(kind, words, Some((*k, *what)));
                run(IntKind::U32, zeros(first + width * words, end)?, None);
            }
        }
        let ranges = frame.params.clone();
        let rules = rules(passes, |k| tables.contains(&Some((k, PassWords::Slots))))?;
        // The pages of each store and the rows of the block table have one possible value each.
        let blocks = rules
            .iter()
            .filter(|r| matches!(r.rows, TokenRule::Block { .. }))
            .count();
        let of_blocks = ranges.len().checked_sub(blocks).filter(|n| *n >= 5);
        let fixed = |i: usize| ranges[i].0 == ranges[i].1;
        if !of_blocks.is_some_and(|n| [0].into_iter().chain(4..n).all(fixed)) {
            return Err(format!("its parameters are {ranges:?}"));
        }
        let draft_tokens = passes
            .iter()
            .filter_map(|w| w.proposed_tokens)
            .map(|at| at as usize)
            .collect();
        let (requests, steps) = (class.0 as usize, class.1 as usize);
        let reach = reach_of(passes)?;
        let stages = rules
            .iter()
            .filter(|r| r.keeps)
            .map(|_| PassStageWire {
                requests: Vec::with_capacity(requests),
                reach,
            })
            .collect();
        let pass = PassWire {
            plan: few(draft.plan),
            behind: InvocationIdWire(0),
            params: Vec::with_capacity(ranges.len()),
            runs,
            stages,
        };
        let kept = Kept {
            passes: BatchPasses::default(),
            written: vec![0; tables.len()],
        };
        let (pass, kept) = (Mutex::new(pass), Mutex::new(kept));
        let made = PassWriter {
            requests,
            steps,
            rules,
            draft_tokens,
            mute: false,
            ranges,
            picks: draft.has_pick_table,
            tables,
            pass,
            kept,
        };
        // The largest batch fits, so every one does.
        let steps_of = |s: usize| (steps / requests + usize::from(s < steps % requests)) as u32;
        let mut kept = lock(&made.kept);
        kept.passes.first = (0..requests).map(|s| (0, steps_of(s))).collect();
        kept.passes.behind = vec![None; requests];
        (0..requests as u32)
            .for_each(|s| kept.passes.pick(BatchIndex(s), 0, 0, PassValue::Number(0)));
        made.write(
            &mut lock(&made.pass),
            &mut kept,
            std::iter::repeat_n(PassValue::Number(0), steps),
        )?;
        drop(kept);
        Ok(made)
    }

    /// Sets `passes` to those behind `batch`. `false`: the plan has no room for it, or
    /// no row gives a draft token.
    fn passes_behind(&self, batch: &DraftBatch, passes: &mut BatchPasses) -> bool {
        passes.first.clear();
        passes.first.extend(
            batch
                .requests
                .iter()
                .map(|r| (r.first, r.step_inputs.len() as u32)),
        );
        passes.behind.clear();
        passes.behind.resize(batch.requests.len(), None);
        passes.picked.clear();
        passes.resume_tokens.clear();
        let steps: usize = batch.requests.iter().map(|r| r.step_inputs.len()).sum();
        if passes.first.is_empty() || passes.first.len() > self.requests || steps > self.steps {
            return false;
        }
        // Without a pick table each row gives a draft token, and the further passes have as many
        // rows. That is right only with one row for each request.
        if !self.picks && passes.first.iter().any(|r| r.1 != 1) {
            return false;
        }
        let mut at = 0;
        for (s, r) in (0u32..).map(BatchIndex).zip(&batch.requests) {
            let n = passes.first[s.index()].1;
            let resume_step = if self.picks {
                r.resume_step
            } else {
                n.checked_sub(1)
            };
            if let Some(j) = resume_step {
                passes.pick(s, at, j, r.resume_token);
            }
            at += n;
        }
        // The kernels need at least one such row. If no pass continues from the draft token, any
        // row will do: this batch only fills the cache behind a piece of a prompt.
        if passes.picked.is_empty() && self.rules.iter().all(|r| r.rows == TokenRule::Every) {
            let Some(j) = passes.first[0].1.checked_sub(1) else {
                return false;
            };
            passes.pick(BatchIndex(0), 0, j, PassValue::Number(0));
        }
        // With further passes and no row that wants a draft token, as when no page is left, no pass
        // runs, and these rows stay unwritten in the draft model's cache. Later draft tokens of
        // these requests, and of those that find their pages, may be worse for it. No output token
        // is wrong, since the decode rule judges each draft token.
        !passes.picked.is_empty()
    }

    /// Writes the table `what` of pass `k` into `run`: the words of the rows that there are, and 0
    /// after them. `false`: the run is shorter.
    fn table(
        &self,
        r: &BatchPasses,
        words: impl Iterator<Item = PassValue>,
        (k, what): (usize, PassWords),
        run: &mut [PassValue],
        had: &mut usize,
    ) -> bool {
        let rule = self.rules[k];
        let tokens = || {
            (0u32..)
                .map(BatchIndex)
                .zip(r.stage(rule))
                .flat_map(|(s, (old, n))| (0..n).map(move |i| (s, old + i)))
        };
        let picked = || r.picked.iter();
        match what {
            PassWords::Token => match rule.rows {
                TokenRule::Every => put(run, had, words),
                TokenRule::Block {
                    tokens: rows,
                    token,
                } => {
                    let others = few(rows).saturating_sub(1) as usize;
                    let of = |last| {
                        std::iter::once(last)
                            .chain(std::iter::repeat_n(PassValue::Number(token.into()), others))
                    };
                    put(run, had, r.resume_tokens.iter().copied().flat_map(of))
                }
                // Its token is the draft token before it, which the GPU has.
                TokenRule::One if rule.fed => put(run, had, std::iter::empty()),
                TokenRule::One => put(run, had, r.resume_tokens.iter().copied()),
            },
            PassWords::Settings => put(run, had, numbers(tokens().flat_map(|_| GREEDY_SETTINGS))),
            PassWords::PickedSettings => {
                put(run, had, numbers(picked().flat_map(|_| GREEDY_SETTINGS)))
            }
            PassWords::Place => put(run, had, numbers(tokens().map(|(_, at)| at.into()))),
            PassWords::PickedPlace => put(
                run,
                had,
                numbers(picked().map(|(_, _, behind)| i64::from(*behind) - 1)),
            ),
            PassWords::Lens => {
                // Counted from the first page that the request still holds, as its rows lie in the
                // cache; the engine knows how many pages have left.
                let held = |(batch_index, (old, n)): (u32, (u32, u32))| PassValue::HeldLength {
                    batch_index: BatchIndex(batch_index),
                    to: old + n,
                };
                put(run, had, (0u32..).zip(r.stage(rule)).map(held))
            }
            PassWords::Starts => {
                let live = r.stage(rule).map(|x| i64::from(x.1)).sum();
                let ends = r.stage(rule).scan(0, |n, x| {
                    *n += i64::from(x.1);
                    Some(*n)
                });
                let all = std::iter::once(0)
                    .chain(ends)
                    .chain(std::iter::repeat(live))
                    .take(self.requests + 1);
                put(run, had, numbers(all))
            }
            PassWords::FirstRow => {
                let first = |(batch_index, _)| PassValue::OwnFirst { batch_index };
                put(
                    run,
                    had,
                    (0u32..).map(BatchIndex).zip(r.stage(rule)).map(first),
                )
            }
            PassWords::Slots => {
                let most = match rule.rows {
                    TokenRule::Every => self.steps,
                    TokenRule::Block { tokens: rows, .. } => self.requests * few(rows) as usize,
                    TokenRule::One => self.requests,
                };
                let cells = tokens().map(|(batch_index, at)| PassValue::Cell { batch_index, at });
                put(
                    run,
                    had,
                    cells
                        .chain(std::iter::repeat(PassValue::Number(-1)))
                        .take(most),
                )
            }
            PassWords::PickRows => match (rule.rows, rule.block) {
                // A block has only the rows of requests that want draft tokens, one request after
                // the other.
                (TokenRule::One, Some(of)) => {
                    let place = |(i, _)| i * i64::from(of) + i64::from(rule.ahead) - 1;
                    put(run, had, numbers((0i64..).zip(picked()).map(place)))
                }
                _ => put(run, had, numbers(picked().map(|(_, at, _)| (*at).into()))),
            },
            PassWords::Has => put(run, had, numbers(picked().map(|_| 1))),
            PassWords::Src => put(run, had, numbers((0i64..).zip(picked()).map(|(i, _)| i))),
            PassWords::AtLeast(n) => put(run, had, numbers(std::iter::once(n))),
        }
    }

    /// Writes the pass for the rows in `kept`, with the tokens `words` in the first one: its
    /// parameters, what each pass does in the cache, and the tables of the block. The bytes between
    /// the tables stay 0.
    fn write(
        &self,
        pass: &mut PassWire,
        kept: &mut Kept,
        words: impl Iterator<Item = PassValue> + Clone,
    ) -> Result<(), String> {
        let Kept { passes, written } = kept;
        let steps: i64 = passes.first.iter().map(|r| i64::from(r.1)).sum();
        pass.params.clear();
        let (requests, picked) = (passes.first.len() as i64, passes.picked.len() as i64);
        pass.params
            .extend([self.ranges[0].0, steps, requests, picked]);
        let of_blocks = self.rules.iter().filter_map(|r| match r.rows {
            TokenRule::Block { tokens, .. } => Some(i64::from(few(tokens)) * picked),
            _ => None,
        });
        let fixed = self.ranges.len() - of_blocks.clone().count();
        pass.params
            .extend(self.ranges[4..fixed].iter().map(|r| r.0).chain(of_blocks));
        for (rule, stage) in self.rules.iter().filter(|r| r.keeps).zip(&mut pass.stages) {
            stage.requests.clear();
            stage.requests.extend(
                passes
                    .stage(*rule)
                    .map(|(old, count)| PassPositionsWire { old, count }),
            );
        }
        for ((run, table), had) in pass.runs.iter_mut().zip(&self.tables).zip(written) {
            let Some((k, what)) = *table else { continue };
            if !self.table(passes, words.clone(), (k, what), &mut run.words, had) {
                return Err(format!("{what:?} of pass {k} does not fit its table"));
            }
        }
        Ok(())
    }
}

impl Drafter for ByPlans {
    fn proposes_draft_tokens(&self, plan: u32) -> bool {
        match (self.all.get(&plan), self.alone.get(&plan)) {
            (Some(_), Some(_)) => self.last_pass_proposes.load(Ordering::Relaxed),
            (one, other) => one.or(other).is_none_or(|b| !b.draft_tokens.is_empty()),
        }
    }

    /// Whether some plan has a pass over every row of a batch that writes into the cache and reads
    /// the token after each row.
    fn needs_next_token(&self) -> bool {
        self.each()
            .flat_map(|b| &b.rules)
            .any(|r| r.rows == TokenRule::Every && r.keeps && r.reads)
    }

    /// Whether every plan that proposes makes its first draft token in a pass of its own, which
    /// reads the token behind the row that it goes on from out of a table of its own, and stores a
    /// further row. One that computes the kept row again ([`PassRule::ahead`]) reads the key and
    /// value that were made with the fixed token in the place of the real one.
    fn drafts_behind_a_page(&self) -> bool {
        let own = |r: &PassRule| r.rows != TokenRule::Every && r.reads && !r.fed && r.ahead > 0;
        !self.needs_next_token()
            || self
                .each()
                .filter(|b| !b.draft_tokens.is_empty())
                .all(|b| b.rules.iter().any(own))
    }

    fn past(&self, _judged: u32) -> u32 {
        let behind = |r: &PassRule| match r.rows {
            TokenRule::Every => 0,
            TokenRule::Block { tokens, .. } => few(tokens),
            TokenRule::One => r.position(1),
        };
        self.each()
            .flat_map(|b| b.rules.iter().filter(|r| r.keeps))
            .map(behind)
            .max()
            .unwrap_or(0)
    }

    fn prepare_draft_pass(
        &self,
        plan: u32,
        batch: &DraftBatch,
    ) -> Result<Option<MutexGuard<'_, PassWire>>, String> {
        let Some(b) = self.of(plan, batch) else {
            return Ok(None);
        };
        self.last_pass_proposes
            .store(!b.draft_tokens.is_empty(), Ordering::Relaxed);
        let mut kept = lock(&b.kept);
        if !b.passes_behind(batch, &mut kept.passes) {
            return Ok(None);
        }
        let mut pass = lock(&b.pass);
        pass.behind = batch.invocation;
        b.write(
            &mut pass,
            &mut kept,
            batch
                .requests
                .iter()
                .flat_map(|r| r.step_inputs.iter().copied()),
        )?;
        Ok(Some(pass))
    }

    fn read_draft_outputs(
        &self,
        plan: u32,
        batch: &DraftBatch,
        left: &[u8],
        each: &mut dyn FnMut(BatchIndex, DraftOutput),
    ) {
        let Some(b) = self.of(plan, batch) else {
            return;
        };
        let mut kept = lock(&b.kept);
        if !b.passes_behind(batch, &mut kept.passes) {
            return;
        }
        for (at, (batch_index, ..)) in kept.passes.picked.iter().enumerate() {
            let number = |first: &usize| {
                Some(i64::from_le_bytes(
                    *left.get(first + 8 * at..)?.first_chunk::<8>()?,
                ))
            };
            // A value that is not a token ends the list, since the later ones continued from it.
            let token_ids = b
                .draft_tokens
                .iter()
                .map_while(|first| u32::try_from(number(first)?).ok())
                .collect::<Vec<_>>();
            let next = b.draft_tokens.get(token_ids.len()).and_then(number);
            // In the middle of a prompt no draft token is wanted, but the pick takes a row all the
            // same ([`PassWriter::passes_behind`]), and its token says nothing. The first later
            // pass that is asked for a draft token reads all that this one wrote, and shows then
            // whether it was finite.
            let wanted = batch
                .requests
                .get(batch_index.index())
                .is_some_and(|r| r.resume_step.is_some());
            let has_invalid_output = next == Some(NOT_FINITE)
                || (b.mute
                    && wanted
                    && of_no_number(&token_ids, kept.passes.first[batch_index.index()].1 > 1));
            each(
                *batch_index,
                DraftOutput {
                    token_ids,
                    has_invalid_output,
                },
            );
        }
    }
}
