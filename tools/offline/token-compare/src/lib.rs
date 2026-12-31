//! **Greedy token comparison** (`token-compare`): two runs' greedy tokens for the same prompts,
//! judged position by position against an fp32 reference (`hf_reference.py`'s JSON: per case its
//! prompt ids, the reference's tokens and, per step, its highest logits as `[id, logit]` pairs).
//!
//! Per prompt, the verdict is one of:
//! - **Match:** the two token lists are equal (over the shorter's length, which must be the
//!   reference's).
//! - **Tie:** at the first difference both prefixes equal the reference's (so the reference has
//!   logits for that context), and both picks are among the reference's listed logits within
//!   `tie_logits` of its top logit.
//! - **Fail:** at the first difference the reference has logits there and a pick is listed outside
//!   the margin, or is not listed while the reference's lowest listed logit is already outside the
//!   margin (an unlisted pick is lower).
//! - **Unjudged:** a first difference the reference cannot judge: past its tokens, after a prefix
//!   that left the reference's path, or a pick not listed while the listed logits do not exclude
//!   it.
//!
//! The gate passes with 0 Fail and 0 Unjudged. Nothing after a first difference is compared: the
//! two contexts differ from there. Ties are counted and listed (with the gap), so a margin that is
//! too loose shows, and the report counts the positions really judged (a matched prompt's tokens,
//! else its prefix up to and including the first difference).
//!
//! **The forced run** judges every position, so no tie ends the check: the run is fed the
//! reference's own tokens (teacher-forced prefill) and its rank-1 pick at each position is judged
//! against the reference's token there, by the same rule (a match, a tie within the margin, a fail,
//! or unjudged).
//!
//! The gate's margin is [`TIE_MARGIN_LOGITS`]; the gate judges Coral against the fp32 reference,
//! with Coral against vLLM reported beside it.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

/// The gate's tie margin in logits. vLLM's bf16 runs against the fp32 reference have every real gap
/// below 0.38, so 0.5 admits them; a planted gap of 0.6 must fail
/// (`the_gate_margin_admits_0_45_and_fails_0_6`).
pub const TIE_MARGIN_LOGITS: f64 = 0.5;

/// One case of a reference: its prompt ids, its tokens and, per step, its listed `(id, logit)`
/// pairs.
#[derive(Clone, Debug, PartialEq)]
pub struct RefCase {
    /// The prompt's token ids.
    pub prompt: Vec<u32>,
    /// The reference's greedy tokens after the prompt.
    pub tokens: Vec<u32>,
    /// Per step, the reference's listed logits.
    pub top: Vec<TopRow>,
}

/// The reference's listed `(id, logit)` pairs at one step (its highest logits).
#[derive(Clone, Debug, PartialEq)]
pub struct TopRow {
    /// The listed `(id, logit)` pairs.
    pub picks: Vec<(u32, f64)>,
}

/// One run's tokens for one prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct RunCase {
    /// The prompt's token ids (the key that matches a run's case to the reference's).
    pub prompt: Vec<u32>,
    /// The run's greedy tokens after the prompt.
    pub tokens: Vec<u32>,
}

/// The verdict on one prompt.
#[derive(Clone, Debug, PartialEq)]
pub enum TokenVerdict {
    /// The two token lists are equal.
    Match,
    /// A near-tie at the first difference.
    Tie {
        /// The first difference's position (0 = the first generated token).
        pos: usize,
        /// The larger of the two picks' gaps to the reference's top logit.
        gap: f64,
    },
    /// A first difference the reference rules out.
    Fail {
        /// The first difference's position.
        pos: usize,
        /// Why it fails.
        why: String,
    },
    /// A first difference the reference cannot judge.
    Unjudged {
        /// The first difference's position.
        pos: usize,
        /// Why it cannot be judged.
        why: String,
    },
}

/// The verdict on runs `a` and `b` of one prompt against its reference case `r` at margin
/// `tie_logits`.
pub fn judge(a: &[u32], b: &[u32], r: &RefCase, tie_logits: f64) -> TokenVerdict {
    let n = a.len().min(b.len());
    let Some(k) = (0..n).find(|&j| a[j] != b[j]) else {
        return if a.len() == b.len() {
            TokenVerdict::Match
        } else {
            TokenVerdict::Unjudged {
                pos: n,
                why: format!("lengths {} and {} differ", a.len(), b.len()),
            }
        };
    };
    if k >= r.tokens.len() || k >= r.top.len() {
        return TokenVerdict::Unjudged {
            pos: k,
            why: "past the reference's tokens".into(),
        };
    }
    if a[..k] != r.tokens[..k] {
        return TokenVerdict::Unjudged {
            pos: k,
            why: "the prefix left the reference's path".into(),
        };
    }
    judge_picks(&[a[k], b[k]], &r.top[k], k, tie_logits)
}

/// The verdict at position `k` on `picks` that differ there, from the reference's listed logits
/// `row` at `k`: a Tie when every pick is listed within `tie_logits` of the top, else a Fail or
/// Unjudged.
fn judge_picks(picks: &[u32], row: &TopRow, k: usize, tie_logits: f64) -> TokenVerdict {
    let top = &row.picks;
    let Some(best) = top.iter().map(|&(_, v)| v).reduce(f64::max) else {
        return TokenVerdict::Unjudged {
            pos: k,
            why: "the reference lists no logits there".into(),
        };
    };
    let lowest = top.iter().map(|&(_, v)| v).fold(f64::INFINITY, f64::min);
    let mut gaps = Vec::new();
    for &pick in picks {
        match top.iter().find(|&&(id, _)| id == pick) {
            Some(&(_, v)) => gaps.push(best - v),
            None if best - lowest > tie_logits => {
                return TokenVerdict::Fail {
                    pos: k,
                    why: format!("pick {pick} is not among the reference's listed logits, all above it, the lowest {:.3} below the top", best - lowest),
                }
            }
            None => {
                return TokenVerdict::Unjudged { pos: k, why: format!("pick {pick} is not listed and the listed logits do not exclude it") }
            }
        }
    }
    let gap = gaps.iter().copied().fold(0.0, f64::max);
    if gap <= tie_logits {
        TokenVerdict::Tie { pos: k, gap }
    } else {
        TokenVerdict::Fail {
            pos: k,
            why: format!(
                "a pick is {gap:.3} logits below the reference's top (margin {tie_logits})"
            ),
        }
    }
}

/// The positions a verdict judged on a prompt of `n` generated tokens: all `n` on a Match, else the
/// prefix up to and including the first difference (an Unjudged difference itself is not judged).
fn judged_positions(v: &TokenVerdict, n: usize) -> usize {
    match v {
        TokenVerdict::Match => n,
        TokenVerdict::Tie { pos, .. } | TokenVerdict::Fail { pos, .. } => pos + 1,
        TokenVerdict::Unjudged { pos, .. } => *pos,
    }
}

/// Counts of a comparison over every prompt, and its ties with their gaps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tally {
    /// Prompts whose two runs match.
    pub matched: usize,
    /// The ties: (prompt index, position, gap).
    pub ties: Vec<(usize, usize, f64)>,
    /// The failures: (prompt index, verdict).
    pub fails: Vec<(usize, TokenVerdict)>,
    /// The unjudged prompts: (prompt index, verdict).
    pub unjudged: Vec<(usize, TokenVerdict)>,
    /// Token positions really judged, over every prompt.
    pub judged: usize,
    /// The reference's token positions, over every prompt.
    pub positions: usize,
}

impl Tally {
    /// The gate: no Fail and no Unjudged.
    pub fn passes(&self) -> bool {
        self.fails.is_empty() && self.unjudged.is_empty()
    }
}

/// Runs `a` and `b` (one entry per prompt, matched by prompt ids) against the reference `refs`. A
/// prompt either run lacks, or that the reference lacks, is Unjudged.
pub fn compare(a: &[RunCase], b: &[RunCase], refs: &[RefCase], tie_logits: f64) -> Tally {
    let by_prompt = |v: &[RunCase]| {
        v.iter()
            .map(|c| (c.prompt.clone(), c.tokens.clone()))
            .collect::<BTreeMap<_, _>>()
    };
    let (ma, mb) = (by_prompt(a), by_prompt(b));
    let mut t = Tally::default();
    for (i, r) in refs.iter().enumerate() {
        let (Some(ta), Some(tb)) = (ma.get(&r.prompt), mb.get(&r.prompt)) else {
            t.unjudged.push((
                i,
                TokenVerdict::Unjudged {
                    pos: 0,
                    why: "a run has no output for this prompt".into(),
                },
            ));
            continue;
        };
        t.positions += r.tokens.len();
        let v = judge(ta, tb, r, tie_logits);
        t.judged += judged_positions(&v, ta.len().min(tb.len()));
        match v {
            TokenVerdict::Match => t.matched += 1,
            TokenVerdict::Tie { pos, gap } => t.ties.push((i, pos, gap)),
            v @ TokenVerdict::Fail { .. } => t.fails.push((i, v)),
            v @ TokenVerdict::Unjudged { .. } => t.unjudged.push((i, v)),
        }
    }
    t
}

/// One forced run of one prompt: the tokens it was fed after the prompt, and its rank-1 pick at
/// each of them (the pick at position `k` is predicted from the prompt and `forced[..k]`).
#[derive(Clone, Debug, PartialEq)]
pub struct ForcedCase {
    /// The prompt's token ids.
    pub prompt: Vec<u32>,
    /// The tokens fed after the prompt, which must be the reference's.
    pub forced: Vec<u32>,
    /// The run's rank-1 pick at each fed position.
    pub picks: Vec<u32>,
}

/// Counts of a forced comparison: every position of every prompt is judged on its own.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForcedTally {
    /// The reference's token positions, over every prompt.
    pub positions: usize,
    /// Positions where the run's pick is the reference's token.
    pub matched: usize,
    /// The ties: (prompt index, position, gap).
    pub ties: Vec<(usize, usize, f64)>,
    /// The failing positions: (prompt index, verdict).
    pub fails: Vec<(usize, TokenVerdict)>,
    /// The unjudged positions or prompts: (prompt index, verdict).
    pub unjudged: Vec<(usize, TokenVerdict)>,
}

impl ForcedTally {
    /// The gate: no Fail and no Unjudged.
    pub fn passes(&self) -> bool {
        self.fails.is_empty() && self.unjudged.is_empty()
    }
}

/// A forced run (one entry per prompt, matched by prompt ids) against the reference `refs`,
/// position by position. A prompt the run lacks, or fed with tokens other than the reference's, is
/// Unjudged as a whole.
pub fn compare_forced(run: &[ForcedCase], refs: &[RefCase], tie_logits: f64) -> ForcedTally {
    let by_prompt = run
        .iter()
        .map(|c| (c.prompt.clone(), c))
        .collect::<BTreeMap<_, _>>();
    let mut t = ForcedTally::default();
    for (i, r) in refs.iter().enumerate() {
        t.positions += r.tokens.len();
        let Some(c) = by_prompt.get(&r.prompt) else {
            t.unjudged.push((
                i,
                TokenVerdict::Unjudged {
                    pos: 0,
                    why: "the run has no output for this prompt".into(),
                },
            ));
            continue;
        };
        if c.forced != r.tokens || c.picks.len() != r.tokens.len() || r.top.len() < r.tokens.len() {
            let why = format!(
                "fed {} tokens ({}), {} picks, {} reference tokens with {} listed steps",
                c.forced.len(),
                if c.forced == r.tokens {
                    "the reference's"
                } else {
                    "not the reference's"
                },
                c.picks.len(),
                r.tokens.len(),
                r.top.len()
            );
            t.unjudged.push((i, TokenVerdict::Unjudged { pos: 0, why }));
            continue;
        }
        for (k, (&pick, &want)) in c.picks.iter().zip(&r.tokens).enumerate() {
            if pick == want {
                t.matched += 1;
                continue;
            }
            match judge_picks(&[pick, want], &r.top[k], k, tie_logits) {
                TokenVerdict::Tie { pos, gap } => t.ties.push((i, pos, gap)),
                v @ TokenVerdict::Fail { .. } => t.fails.push((i, v)),
                v => t.unjudged.push((i, v)),
            }
        }
    }
    t
}

/// A forced run's cases (`cases`: `prompt`, `tokens` as the fed tokens, `picks`; anything else
/// ignored).
pub fn read_forced(json: &serde_json::Value) -> Result<Vec<ForcedCase>, String> {
    cases(json)?
        .iter()
        .enumerate()
        .map(|(i, c)| {
            Ok(ForcedCase {
                prompt: ids(c, "prompt", i)?,
                forced: ids(c, "tokens", i)?,
                picks: ids(c, "picks", i)?,
            })
        })
        .collect()
}

/// The reference's cases from `hf_reference.py`'s JSON (`cases`: `prompt`, `tokens`, `top` as
/// `[[id, logit], ...]`).
pub fn read_reference(json: &serde_json::Value) -> Result<Vec<RefCase>, String> {
    cases(json)?
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let top = c
                .get("top")
                .and_then(|t| t.as_array())
                .ok_or(format!("case {i}: no top"))?
                .iter()
                .map(|step| {
                    step.as_array()
                        .ok_or(format!("case {i}: a step of top is not a list"))?
                        .iter()
                        .map(|p| match p.as_array().map(Vec::as_slice) {
                            Some([id, v]) => Ok((
                                as_u32(id)?,
                                v.as_f64().ok_or(format!("case {i}: logit not a number"))?,
                            )),
                            _ => Err(format!("case {i}: a listed logit is not [id, value]")),
                        })
                        .collect::<Result<Vec<_>, _>>()
                        .map(|picks| TopRow { picks })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(RefCase {
                prompt: ids(c, "prompt", i)?,
                tokens: ids(c, "tokens", i)?,
                top,
            })
        })
        .collect()
}

/// A run's cases (`cases`: `prompt`, `tokens`; anything else ignored): vLLM's and Coral's token
/// files.
pub fn read_run(json: &serde_json::Value) -> Result<Vec<RunCase>, String> {
    cases(json)?
        .iter()
        .enumerate()
        .map(|(i, c)| {
            Ok(RunCase {
                prompt: ids(c, "prompt", i)?,
                tokens: ids(c, "tokens", i)?,
            })
        })
        .collect()
}

fn cases(json: &serde_json::Value) -> Result<&Vec<serde_json::Value>, String> {
    json.get("cases")
        .and_then(|c| c.as_array())
        .ok_or_else(|| "no `cases` list".to_string())
}

fn ids(c: &serde_json::Value, key: &str, i: usize) -> Result<Vec<u32>, String> {
    c.get(key)
        .and_then(|v| v.as_array())
        .ok_or(format!("case {i}: no `{key}` list"))?
        .iter()
        .map(as_u32)
        .collect()
}

fn as_u32(v: &serde_json::Value) -> Result<u32, String> {
    v.as_u64()
        .and_then(|x| u32::try_from(x).ok())
        .ok_or_else(|| format!("{v} is not a token id"))
}

/// One line per comparison for the report: counts, the gate's verdict, then each tie (prompt,
/// position, gap) and each failure or unjudged case with its reason.
pub fn report(name: &str, t: &Tally) -> String {
    let mut s = format!(
        "COMPARE {name} {} match={} tie={} fail={} unjudged={} judged_positions={}/{}\n",
        if t.passes() { "PASS" } else { "FAIL" },
        t.matched,
        t.ties.len(),
        t.fails.len(),
        t.unjudged.len(),
        t.judged,
        t.positions
    );
    for (i, pos, gap) in &t.ties {
        s += &format!("  tie prompt {i} position {pos} gap {gap:.3}\n");
    }
    for (i, v) in t.fails.iter().chain(&t.unjudged) {
        s += &format!("  prompt {i}: {v:?}\n");
    }
    s
}

/// The forced comparison's report: counts over positions, the gate's verdict, then each tie and
/// each failing or unjudged position with its reason.
pub fn report_forced(name: &str, t: &ForcedTally) -> String {
    let mut s = format!(
        "FORCED {name} {} positions={} match={} tie={} fail={} unjudged={}\n",
        if t.passes() { "PASS" } else { "FAIL" },
        t.positions,
        t.matched,
        t.ties.len(),
        t.fails.len(),
        t.unjudged.len()
    );
    for (i, pos, gap) in &t.ties {
        s += &format!("  tie prompt {i} position {pos} gap {gap:.3}\n");
    }
    for (i, v) in t.fails.iter().chain(&t.unjudged) {
        s += &format!("  prompt {i}: {v:?}\n");
    }
    s
}

#[cfg(test)]
#[path = "compare_tests.rs"]
mod tests;
