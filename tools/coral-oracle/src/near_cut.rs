//! **The sampler's cases at the edge of what its settings allow** ([`EDGE`]): rows with tokens just
//! inside and just past the top-p and min-p cuts, where the kernel is most likely to be wrong and
//! no plain case has a token. And its cases at the end of top-k ([`TOP_K`]): the token ranked just
//! behind it and the last one that it keeps. Top-k counts tokens and has no band. And one of the
//! draw among kept tokens ([`DRAW`]): the larger of two, which only its score lets win.
//!
//! **Distance.** A token's distance `x` from a cut is counted in the op's bands (`2^-15`), positive
//! on the refused side: its weight is `min_p (1 - x band)` times the largest, or the weight ranked
//! above it is `top_p + x band` of the weight min-p leaves. So past `x = 1` the op refuses it,
//! within `-1 .. 1` either answer is legal, and below `-1` it is legal by more than the band. The
//! logits are bf16 values (near 0, where bf16's steps are far finer than the band) and the settings
//! `f32` bits; [`Near::x`] is computed in `f64` from the stored values, never from the kernel's
//! `f32` weights.
//!
//! **Why one draw per row is enough.** The kernel's race is a fixed function of the stream and the
//! position (`oracle::race`), so each row's stream is chosen such that its target, the tokens at
//! one distance, holds the winner if the kernel keeps it, by [`MARGIN`]. A kernel that keeps a
//! token it must refuse then picks it, and the judge refuses the pick. Whether a pick is right is
//! the judge's alone, from the op's own text; the race decides no verdict.
//!
//! **What a case must show** ([`NearCutPick::before`], [`seen`]): before the launch, by the judge's
//! relation, that each token past the band is refused for its own cut and each other near token is
//! accepted; after it, that the kernel picked the target wherever the target is legal by more than
//! the band (a case that never draws there shows nothing).
use crate::judge::plant::plant_choice;
use crate::oracle::race::{winner, DrawWords};
use crate::oracle::sample::{band, cut_by, f32_value, SampleCut, SampleSettings};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// The name of the cases near a cut.
pub const EDGE: &str = "choice.edge";

/// The same for the cases at the end of top-k. With one pick a case, no other case has a row that
/// top-k cuts.
pub const TOP_K: &str = "choice.top-k";

/// The same for the case of the draw among kept tokens. The operator claims nothing of it, so
/// [`seen`] alone looks at it.
pub const DRAW: &str = "choice.draw";

/// By how much the target's winner beats the next token of the race; the kernel's `f32` scores err
/// by about `2^-19`.
pub const MARGIN: f64 = 1.0 / 1024.0;

/// The distances of the near tokens, in sixteenths of a band.
const NEAR: [i32; 5] = [-17, -8, 0, 8, 17];

/// The temperature of every row (not a bf16 value nor a power of two, so the kernel's division
/// rounds).
const TEMPERATURE: f32 = 0.7;

/// The logit of the tokens far from every cut: weight about `e^-140`.
const FAR: f32 = -90.0;

/// What a row places near a cut.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    /// Top-p alone: two tokens, the second near the cut.
    TopP,
    /// Top-p alone: four tokens of one logit, the third near the cut (the rank order splits them by
    /// index).
    TopPTie,
    /// Min-p alone, its threshold `e^-(l / T)` for this largest logit `l`: a tie group at each
    /// distance of [`NEAR`], `.1` tokens each.
    MinP(f32, usize),
    /// Both cuts: a tie group just past min-p, and the second token near the top-p cut of what
    /// min-p leaves.
    Both,
    /// Both cuts, top-p far away: the tie group just past min-p is the target.
    BothMinP,
    /// Top-k alone: four tokens in falling order, of which it keeps three.
    TopK,
    /// Top-k alone, two tokens kept, the larger one the target, by a stream in which only its score
    /// lets it win: at temperature 1, or without scores, the other one is drawn. In every other row
    /// the target is the smaller one, which such a sampler favours.
    ByScore,
}

/// Min-p's two thresholds: `e^-2.86`, and `e^-10` with groups large enough that their small weights
/// add up.
const SHALLOW: Shape = Shape::MinP(2.0, 1000);
const DEEP: Shape = Shape::MinP(7.0, 25_000);

/// The least vocabulary that has the places of every row's tokens.
const LEAST_VOCAB: usize = 100_000;

/// The tokens that the groups of [`DEEP`] leave far from the cut at the least.
const AWAY: usize = 1000;

/// **Every row**, with its target's distance in sixteenths of a band. A case takes them in turn
/// from its start ([`picks_of`]), and the judge plants its wrong pick in a case's first row, so a
/// top-p row past its cut is first and the min-p rows lie where some case of every split starts.
const ROWS: [(Shape, i32); 22] = [
    (Shape::TopP, 17),
    (Shape::TopP, -17),
    (Shape::TopP, -8),
    (Shape::TopP, 8),
    (Shape::Both, 17),
    (Shape::Both, -17),
    (Shape::BothMinP, 17),
    (SHALLOW, 17),
    (SHALLOW, -17),
    (SHALLOW, -8),
    (SHALLOW, 0),
    (DEEP, 17),
    (SHALLOW, 8),
    (DEEP, -17),
    (DEEP, -8),
    (DEEP, 0),
    (DEEP, 8),
    (Shape::TopPTie, 17),
    (Shape::TopPTie, -17),
    (Shape::TopPTie, -8),
    (Shape::TopPTie, 0),
    (Shape::TopPTie, 8),
];

/// The rows at the end of top-k: the token just behind it is the target, then the last that it
/// keeps. A distance past the band stands for the one, a distance before it for the other.
const TOP_K_CASES: [(Shape, i32); 2] = [(Shape::TopK, 17), (Shape::TopK, -17)];

/// The row of the draw: a distance before the end of top-k, so that its target must be drawn.
const DRAW_CASES: [(Shape, i32); 1] = [(Shape::ByScore, -17)];

/// By how much a wrong draw of [`Shape::ByScore`] must miss the target, and the right one hit it:
/// far above the kernel's rounding.
const PLAIN: f64 = 1.0 / 16.0;

/// **Tokens at one distance from one cut.**
#[derive(Clone, Debug, PartialEq)]
pub struct Near {
    /// The cut.
    pub cut: SampleCut,
    /// The distance asked, in sixteenths of a band.
    pub sixteenths: i32,
    /// The distance of the stored values, in bands (see the module text).
    pub x: f64,
    /// The tokens, one logit's.
    pub tokens: Vec<usize>,
}

/// **One pick's inputs**: its logits, settings and draw, and the tokens it places near a cut.
#[derive(Clone, Debug, PartialEq)]
pub struct NearCutPick {
    /// Its name in the lines: the cuts it uses.
    pub name: &'static str,
    /// The logits, each a bf16 value.
    pub logits: Vec<f64>,
    /// The settings.
    pub settings: SampleSettings,
    /// The stream, the seeded flag and the position.
    pub at: DrawWords,
    /// The near tokens.
    pub near: Vec<Near>,
    /// Which of [`NearCutPick::near`] the stream is chosen for.
    pub target: usize,
    /// Whether the stream must be one in which the target wins by its score alone.
    pub by_score: bool,
}

/// `x` as the nearest bf16 value.
fn bf16(x: f64) -> f64 {
    let e = crate::judge::stored::Elem::Bf16;
    e.round(x)
}

/// The rows' first case of `picks` picks each, and how many cases cover them all: at least two, so
/// that the plant is made in a top-p row and in a min-p row.
#[must_use]
pub fn cases(picks: usize) -> usize {
    ROWS.len().div_ceil(picks.max(1)).max(2)
}

/// **The edge cases** at `picks` picks: a name, and which of how many of that name.
#[must_use]
pub fn kinds(picks: usize) -> Vec<(&'static str, usize, usize)> {
    let (n, top_k) = (cases(picks), TOP_K_CASES.len().div_ceil(picks.max(1)));
    let top_k = (0..top_k).map(|k| (TOP_K, k, top_k));
    (0..n)
        .map(|k| (EDGE, k, n))
        .chain(top_k)
        .chain([(DRAW, 0, 1)])
        .collect()
}

/// **The rows of case `number` called `name`** at `picks` picks over a vocabulary of `vocab`
/// tokens; none for a name that is not one of [`kinds`].
///
/// # Errors
/// A vocabulary too small for the rows, or a row whose stored values are not where they were meant
/// to be.
pub fn picks_of(
    name: &str,
    number: usize,
    picks: usize,
    vocab: usize,
) -> Result<Vec<NearCutPick>, String> {
    // The rows at the end of top-k are numbered behind the others, and the draw's behind those; so
    // are their picks.
    let top_k = TOP_K_CASES.len().div_ceil(picks.max(1));
    let (from, of, start, serial) = match name {
        EDGE => (
            0,
            ROWS.len(),
            number * ROWS.len() / cases(picks),
            number * picks,
        ),
        TOP_K => (
            ROWS.len(),
            TOP_K_CASES.len(),
            number * picks,
            (cases(picks) + number) * picks,
        ),
        DRAW => (
            ROWS.len() + TOP_K_CASES.len(),
            DRAW_CASES.len(),
            0,
            (cases(picks) + top_k) * picks,
        ),
        _ => return Ok(Vec::new()),
    };
    (0..picks)
        .map(|j| row(from + (start + j) % of, serial + j, vocab))
        .collect()
}

/// **Every row once**, each with a stream of its own: those near a cut, those at the end of top-k
/// and that of the draw.
///
/// # Errors
/// As [`picks_of`].
pub fn every(vocab: usize) -> Result<Vec<NearCutPick>, String> {
    (0..ROWS.len() + TOP_K_CASES.len() + DRAW_CASES.len())
        .map(|i| row(i, i, vocab))
        .collect()
}

/// Row `i` of [`ROWS`], then [`TOP_K_CASES`] and [`DRAW_CASES`], the `serial`-th pick of all cases
/// (its stream search starts there, so no two picks share a draw).
fn row(i: usize, serial: usize, vocab: usize) -> Result<NearCutPick, String> {
    let body = body(i, vocab)?;
    let mut out = body.row.clone();
    out.at = DrawWords {
        key: [0, 7],
        seeded: (serial % 2) as u32,
        position: 1000 + serial as u64,
    };
    out.choose_stream(serial, &body.raced)?;
    Ok(out)
}

/// A row but for its draw, checked ([`NearCutPick::before`]), and the tokens its stream is chosen
/// among.
struct Body {
    row: NearCutPick,
    raced: Vec<bool>,
}

/// The bodies made so far, by row and vocabulary: a process builds each once (about 1 MB of logits
/// a row).
static BODIES: Mutex<BTreeMap<(usize, usize), Arc<Body>>> = Mutex::new(BTreeMap::new());

/// Row `i`'s body.
fn body(i: usize, vocab: usize) -> Result<Arc<Body>, String> {
    let known = BODIES
        .lock()
        .map_err(|e| e.to_string())?
        .get(&(i, vocab))
        .cloned();
    if let Some(b) = known {
        return Ok(b);
    }
    let row = undrawn(i, vocab)?;
    row.before()?;
    let raced = row.raced();
    let made = Arc::new(Body { row, raced });
    BODIES
        .lock()
        .map_err(|e| e.to_string())?
        .insert((i, vocab), made.clone());
    Ok(made)
}

/// Row `i` with its logits, settings and near tokens, its draw not chosen yet.
fn undrawn(i: usize, vocab: usize) -> Result<NearCutPick, String> {
    if vocab < LEAST_VOCAB {
        return Err(format!(
            "a vocabulary of {vocab} tokens is too small for the edge rows"
        ));
    }
    let (shape, target) = *ROWS
        .iter()
        .chain(&TOP_K_CASES)
        .chain(&DRAW_CASES)
        .nth(i)
        .ok_or_else(|| format!("no edge row {i}"))?;
    let b = band();
    let t = f64::from(TEMPERATURE);
    let mut logits = vec![f64::from(FAR); vocab];
    let weight = |l: f64, top: f64| ((l - top) / t).exp();
    let (mut top_p, mut min_p, mut top_k) = (1.0f32, 0.0f32, 0);
    let mut near: Vec<Near> = Vec::new();
    // Top-p as an f32 that puts a token with `above` of the weight above it at `x` sixteenths, and
    // where that is.
    let top_p_at = |above: f64, x: i32| {
        let p = (above - f64::from(x) / 16.0 * b) as f32;
        (p, (above - f64::from(p)) / b)
    };
    // The largest logit sits past the middle of the row, the others on both sides of it.
    let (first, second) = (77_777, 40_001);
    let name = match shape {
        Shape::TopP => {
            logits[first] = 8.0;
            logits[second] = 7.5;
            let (p, x) = top_p_at(1.0 / (1.0 + weight(7.5, 8.0)), target);
            top_p = p;
            near.push(Near {
                cut: SampleCut::TopP,
                sixteenths: target,
                x,
                tokens: vec![second],
            });
            "top-p"
        }
        Shape::TopPTie => {
            let tie = [5, second, 90_001, vocab - 1];
            for j in tie {
                logits[j] = 3.0;
            }
            let (p, x) = top_p_at(0.5, target);
            top_p = p;
            near.push(Near {
                cut: SampleCut::TopP,
                sixteenths: target,
                x,
                tokens: vec![tie[2]],
            });
            "top-p tie"
        }
        Shape::MinP(top, each) => {
            logits[first] = f64::from(top);
            min_p = weight(0.0, f64::from(top)) as f32;
            // A small vocabulary has fewer tokens than the large groups ask for, and some must stay
            // far from the cut.
            let each = each.min((vocab - AWAY) / NEAR.len());
            for (g, sixteenths) in NEAR.into_iter().enumerate() {
                let l = bf16(t * (-f64::from(sixteenths) / 16.0 * b).ln_1p());
                let tokens: Vec<usize> = (0..each)
                    .map(|m| NEAR.len() * m + g)
                    .filter(|&j| j != first)
                    .collect();
                for &j in &tokens {
                    logits[j] = l;
                }
                let x = (1.0 - weight(l, f64::from(top)) / f64::from(min_p)) / b;
                near.push(Near {
                    cut: SampleCut::MinP,
                    sixteenths,
                    x,
                    tokens,
                });
            }
            if shape == SHALLOW {
                "min-p"
            } else {
                "min-p deep"
            }
        }
        Shape::TopK => {
            let ranked = [first, second, 90_001, 5];
            for (j, logit) in ranked.into_iter().zip([8.0, 7.5, 7.0, 6.5]) {
                logits[j] = logit;
            }
            top_k = 3;
            let at = if target > 0 { ranked[3] } else { ranked[2] };
            near.push(Near {
                cut: SampleCut::TopK,
                sixteenths: target,
                x: f64::from(target) / 16.0,
                tokens: vec![at],
            });
            "top-k"
        }
        Shape::ByScore => {
            (logits[first], logits[second]) = (8.0, 6.0);
            top_k = 2;
            near.push(Near {
                cut: SampleCut::TopK,
                sixteenths: target,
                x: f64::from(target) / 16.0,
                tokens: vec![first],
            });
            "draw"
        }
        Shape::Both | Shape::BothMinP => {
            logits[first] = 2.0;
            logits[second] = 1.5;
            min_p = (weight(0.0, 2.0) / (1.0 - 17.0 / 16.0 * b)) as f32;
            let tokens: Vec<usize> = (0..1000).map(|m| 100 * m + 3).collect();
            for &j in &tokens {
                logits[j] = 0.0;
            }
            let x = (1.0 - weight(0.0, 2.0) / f64::from(min_p)) / b;
            let past_min_p = Near {
                cut: SampleCut::MinP,
                sixteenths: 17,
                x,
                tokens,
            };
            if shape == Shape::Both {
                let (p, x) = top_p_at(1.0 / (1.0 + weight(1.5, 2.0)), target);
                top_p = p;
                near.push(Near {
                    cut: SampleCut::TopP,
                    sixteenths: target,
                    x,
                    tokens: vec![second],
                });
                near.push(past_min_p);
                "both, top-p"
            } else {
                top_p = 0.99;
                near.push(past_min_p);
                "both, min-p"
            }
        }
    };
    let at = near
        .iter()
        .position(|n| n.sixteenths == target)
        .ok_or("no near token at the target's distance")?;
    let settings = SampleSettings {
        temperature: TEMPERATURE.to_bits(),
        top_k,
        top_p: top_p.to_bits(),
        min_p: min_p.to_bits(),
    };
    let by_score = shape == Shape::ByScore;
    let draw = DrawWords {
        key: [0, 7],
        seeded: 0,
        position: 0,
    };
    Ok(NearCutPick {
        name,
        logits,
        settings,
        at: draw,
        near,
        target: at,
        by_score,
    })
}

impl NearCutPick {
    /// The near tokens the stream is chosen for.
    #[must_use]
    pub fn target(&self) -> &Near {
        &self.near[self.target]
    }

    /// The tokens the stream is chosen among: those kept at band 0 and every near token of the
    /// target's cut, those past the band too.
    fn raced(&self) -> Vec<bool> {
        let cut = self.target().cut;
        let mut keep: Vec<bool> = cut_by(self.settings, &self.logits, 0.0)
            .iter()
            .map(Option::is_none)
            .collect();
        for n in self.near.iter().filter(|n| n.cut == cut) {
            n.tokens.iter().for_each(|&j| keep[j] = true);
        }
        keep
    }

    /// The first stream from `serial`'s own range where the target holds the race's winner by
    /// [`MARGIN`] among `keep` ([`NearCutPick::raced`]). A winner of that race also wins among any
    /// of those tokens that include it, so the target is drawn wherever the kernel's cut lies,
    /// inside the band or past it, as long as the kernel keeps the target.
    fn choose_stream(&mut self, serial: usize, keep: &[bool]) -> Result<(), String> {
        let t = f32_value(self.settings.temperature);
        let target = self.near[self.target].clone();
        let from = 1 + 1000 * serial as u32;
        for key in from..from + 1000 {
            self.at.key[0] = key;
            // Whether the target wins at temperature `t`, and that the race is won by `least`.
            let hit = |t: f64, least: f64| {
                let won = winner(&self.logits, t, self.at, &|j| keep[j])
                    .filter(|(_, margin)| *margin >= least);
                won.map(|(j, _)| target.tokens.binary_search(&j).is_ok())
            };
            let found = if self.by_score {
                hit(t, PLAIN) == Some(true)
                    && [1.0, f64::INFINITY]
                        .iter()
                        .all(|&t| hit(t, PLAIN) == Some(false))
            } else {
                hit(t, MARGIN) == Some(true)
            };
            if found {
                return Ok(());
            }
        }
        Err(format!(
            "{}: no stream of 1000 draws a token at {}/16 of the band",
            self.name, target.sixteenths
        ))
    }

    /// **The row is what it says**, by the judge's relation: each near token within 1/64 band of
    /// where it was meant to be; past the band refused, for its own cut, else accepted (the planted
    /// picks a judge must refuse, and the legal ones inside the band it must accept); and the
    /// judge's own plant in this row a token just past a cut, if it has one.
    ///
    /// # Errors
    /// The first of these that fails, named.
    pub fn before(&self) -> Result<(), String> {
        let cuts = cut_by(self.settings, &self.logits, band());
        for n in &self.near {
            let what = format!(
                "{}: the token at {}/16 of the band",
                self.name, n.sixteenths
            );
            if (n.x - f64::from(n.sixteenths) / 16.0).abs() > 1.0 / 64.0 {
                return Err(format!("{what} lies at {} bands", n.x));
            }
            let j = *n
                .tokens
                .first()
                .ok_or_else(|| format!("{what}: no token"))?;
            let refused = (n.sixteenths > 16).then_some(n.cut);
            // The judge's `allowed` is this same evaluation, one token at a time.
            if cuts[j] != refused {
                return Err(format!(
                    "{what}: the relation says {:?}, not {refused:?}",
                    cuts[j]
                ));
            }
        }
        let past = self
            .near
            .iter()
            .filter(|n| n.sixteenths > 16)
            .flat_map(|n| n.tokens.first());
        let plant = plant_choice(self.settings, &self.logits, band())?;
        let mut past = past.map(|&j| j as i64).peekable();
        if past.peek().is_some() && !past.any(|j| j == plant) {
            return Err(format!(
                "{}: the judge plants pick {plant}, no token just past a cut",
                self.name
            ));
        }
        Ok(())
    }

    /// Settings word `e` of seven.
    #[must_use]
    pub fn word(&self, e: usize) -> u32 {
        let s = self.settings;
        [
            s.temperature,
            s.top_k,
            s.top_p,
            s.min_p,
            self.at.key[0],
            self.at.key[1],
            self.at.seeded,
        ][e % 7]
    }

    /// The value of the sampler's port `port` at a point whose last coordinate is `e`: the logits,
    /// the settings words, the position.
    #[must_use]
    pub fn value(&self, port: usize, e: usize) -> Option<f64> {
        match port {
            0 => self.logits.get(e).copied(),
            1 => Some(f64::from(self.word(e))),
            2 => Some(self.at.position as f64),
            _ => None,
        }
    }
}

/// The judge's planted pick in row `r` and the cut it tests, as one line.
///
/// # Errors
/// A row the judge plants nothing in.
fn plant_line(r: &NearCutPick) -> Result<String, String> {
    let pick = plant_choice(r.settings, &r.logits, band())?;
    let cuts = cut_by(r.settings, &r.logits, band());
    let cut = match usize::try_from(pick)
        .ok()
        .and_then(|p| cuts.get(p).copied().flatten())
    {
        Some(SampleCut::MinP) => "min-p",
        Some(SampleCut::TopK) => "top-k",
        Some(SampleCut::TopP) => "top-p",
        None => {
            return Err(format!(
                "{}: the planted pick {pick} is no refused token",
                r.name
            ))
        }
    };
    let near = r
        .near
        .iter()
        .find(|n| n.tokens.first().is_some_and(|&j| j as i64 == pick));
    let at = near.map_or("far past it".to_string(), |n| format!("at x {:+.4}", n.x));
    Ok(format!(
        "edge plant: pick {pick} in the first row, outside {cut} {at}"
    ))
}

/// **What the kernel's `picks` show on `rows`**: the judge's plant and the cut it tests (the first
/// row has it), then one line a row, the target's distance and whether the kernel picked it.
///
/// # Errors
/// Another number of picks than rows, or a target legal by more than the band that was not picked:
/// the kernel's draw or cut is not what the case was built on, so it shows nothing there.
pub fn seen(rows: &[NearCutPick], picks: &[i64]) -> Result<Vec<String>, String> {
    if rows.len() != picks.len() {
        return Err(format!("{} picks for {} rows", picks.len(), rows.len()));
    }
    let mut out = vec![plant_line(rows.first().ok_or("no rows")?)?];
    for (j, (row, &pick)) in rows.iter().zip(picks).enumerate() {
        let n = row.target();
        let drawn = usize::try_from(pick).is_ok_and(|p| n.tokens.binary_search(&p).is_ok());
        let side = match n.sixteenths {
            s if s > 16 => "past the band",
            s if s < -16 => "legal",
            _ => "in the band",
        };
        let line = format!(
            "edge pick {j} {} {side} x {:+.4}: {} ({pick})",
            row.name,
            n.x,
            if drawn { "drawn" } else { "not drawn" }
        );
        if side == "legal" && !drawn {
            return Err(format!(
                "{line}: the row was built so that a kernel that keeps this token draws it"
            ));
        }
        out.push(line);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "near_cut_tests.rs"]
mod tests;
