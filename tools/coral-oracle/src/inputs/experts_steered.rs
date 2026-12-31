//! **Rows for a unit that takes its experts from the row itself**, by a router's matrix: the scores
//! are products of the row, the largest ones are taken, and each expert's weight is its part of the
//! softmax over all experts. So nothing but the row says which experts it has and how much each
//! counts.
//!
//! **Where the unit gets the scores at a port of their own**, the row's numbers stay as they are
//! and the wanted scores are laid beside them: `weights` of a row then holds the score of every
//! expert.
//!
//! A row that was made for other reasons is moved by the shortest step after which its scores are
//! the wanted ones; what makes it that row stays as it is ([`Keeps`]). Then the scores are read
//! from the row as it is stored: a row that takes other experts than it should is none.
//!
//! - All the weight at a later place: a choice stands with its best expert first, so there the
//!   experts up to that place weigh alike.
//! - No weight for any: every expert's score is alike but for the row's own, which lie a little
//!   above. With 64 experts and 6 taken these have a fifth of the weight between them.
use super::{solved, stored, Choice, RoutedCase, RoutedSizes, Unit};

/// How far under the best score an expert of no weight stands: its weight is under a
/// hundred-thousandth, and what it gives under the rounding of the sum.
const NO_WEIGHT: f64 = 12.0;
/// How far under the last one taken the others stand.
const NOT_TAKEN: f64 = 1.0;
/// How far apart two scores have to be in the stored row, one of which is taken and the other not.
const APART: f64 = 1.0 / 16.0;

/// What of a row stays while it is moved.
pub(super) enum Keeps {
    /// Nothing: its numbers were drawn.
    Nothing,
    /// Its number at this place, which leads it.
    Number(usize),
    /// Its products with these lines, each as long as the row, one behind the other.
    Lines(Vec<f64>),
}

/// Where the scores of a row's `experts` experts come from.
pub(super) enum Router {
    /// From the row, by the router's matrix: a line for each expert, as long as a row, one behind
    /// the other.
    OfRow { lines: Vec<f64>, experts: usize },
    /// From a port of the unit.
    Laid { experts: usize },
}

impl Router {
    /// That of `choice`; `None` where a row's experts are given with their weights.
    ///
    /// # Errors
    /// A router's port that is no weight.
    pub(super) fn of(
        s: RoutedSizes,
        unit: &dyn Unit,
        choice: Choice,
    ) -> Result<Option<Router>, String> {
        let experts = s.experts;
        let port = match choice {
            Choice::Given { .. } => return Ok(None),
            Choice::Scored(_) => return Ok(Some(Router::Laid { experts })),
            Choice::Routed(port) => port,
        };
        let lines = unit
            .weight(port, 0, experts * s.hidden)
            .ok_or_else(|| format!("port {port} has no matrix of a router"))?;
        Ok(Some(Router::OfRow { lines, experts }))
    }

    fn scores(&self, row: &RoutedCase) -> Vec<f64> {
        let one = |line: &[f64]| line.iter().zip(&row.x).map(|(a, x)| a * x).sum();
        match self {
            Router::OfRow { lines, .. } => lines.chunks_exact(row.x.len()).map(one).collect(),
            Router::Laid { .. } => row.weights.clone(),
        }
    }

    /// How far each expert of `row` stands from the best one in the scores that give it its
    /// weights.
    fn taken_by(row: &RoutedCase) -> Vec<f64> {
        let alone = row
            .name
            .strip_prefix("alone")
            .and_then(|j| j.parse::<usize>().ok());
        let weights: Vec<f64> = match alone {
            Some(last) => (0..row.ids.len())
                .map(|j| f64::from(u8::from(j <= last)))
                .collect(),
            None => row.weights.clone(),
        };
        let most = weights.iter().copied().fold(0.0, f64::max);
        if most == 0.0 {
            return vec![0.0; weights.len()];
        }
        weights
            .iter()
            .map(|w| (w / most).ln().max(-NO_WEIGHT))
            .collect()
    }

    /// `row`, moved so that the router gives it its experts with its weights.
    ///
    /// # Errors
    /// A row that takes others as it is stored.
    pub(super) fn row(&self, row: RoutedCase, keeps: &Keeps) -> Result<RoutedCase, String> {
        let taken = Router::taken_by(&row);
        self.moved(row, &taken, keeps)
    }

    /// `row`, moved so that its first expert stands `lead` above its others.
    ///
    /// # Errors
    /// As [`Router::row`].
    pub(super) fn led(
        &self,
        row: RoutedCase,
        lead: f64,
        keeps: &Keeps,
    ) -> Result<RoutedCase, String> {
        let taken: Vec<f64> = (0..row.ids.len())
            .map(|j| if j == 0 { lead } else { 0.0 })
            .collect();
        self.moved(row, &taken, keeps)
    }

    /// `row` with all the weight at its experts, nearly alike and the last one behind the others;
    /// `None` where the scores are the row's own, for they would take the row's numbers with them.
    pub(super) fn all_weight(&self, mut row: RoutedCase) -> Option<Result<RoutedCase, String>> {
        let Router::Laid { experts } = self else {
            return None;
        };
        row.weights = vec![-2.0 * NO_WEIGHT; *experts];
        for (j, e) in row.ids.iter().enumerate() {
            row.weights[*e] = -(j as f64) * APART;
        }
        Some(self.holds(&row).map(|()| row))
    }

    /// `row`, moved so that its experts have the scores `taken` and all others one a little under
    /// the least of them, but for a number that all have more or less.
    fn moved(
        &self,
        mut row: RoutedCase,
        taken: &[f64],
        keeps: &Keeps,
    ) -> Result<RoutedCase, String> {
        let least = taken.iter().copied().fold(f64::INFINITY, f64::min);
        let (Router::OfRow { experts, .. } | Router::Laid { experts }) = self;
        let mut wanted = vec![least - NOT_TAKEN; *experts];
        row.ids
            .iter()
            .zip(taken)
            .for_each(|(e, score)| wanted[*e] = *score);
        let Router::OfRow { lines: own, .. } = self else {
            row.weights = wanted.into_iter().map(stored).collect();
            self.holds(&row)?;
            return Ok(row);
        };
        let now = self.scores(&row);
        // All scores may be higher or lower by one number: the shortest step has the mean that the
        // row has.
        let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
        let by = mean(&now) - mean(&wanted);
        let (mut lines, mut steps) = (Vec::new(), Vec::new());
        // Each line as long as the others, for the solution is damped by their mean.
        let mut add = |line: &[f64], step: f64| {
            let mut line = line.to_vec();
            if let Keeps::Number(c) = keeps {
                line[*c] = 0.0;
            }
            let long = line.iter().map(|a| a * a).sum::<f64>().sqrt();
            if long > 0.0 {
                lines.extend(line.iter().map(|a| a / long));
                steps.push(step / long);
            }
        };
        if let Keeps::Lines(kept) = keeps {
            kept.chunks_exact(row.x.len())
                .for_each(|line| add(line, 0.0));
        }
        let own = own.chunks_exact(row.x.len());
        for (line, (now, wanted)) in own.zip(now.iter().zip(&wanted)) {
            add(line, wanted + by - now);
        }
        let step = solved(&lines, &steps);
        row.x
            .iter_mut()
            .zip(step)
            .for_each(|(x, step)| *x = stored(*x + step));
        self.holds(&row)?;
        Ok(row)
    }

    /// `row` as it is, with the experts that the router takes for it; with its own where the scores
    /// are laid.
    ///
    /// # Errors
    /// A row for which two scores are too near to each other.
    pub(super) fn taken(&self, mut row: RoutedCase) -> Result<RoutedCase, String> {
        if let Router::Laid { .. } = self {
            return self.row(row, &Keeps::Nothing);
        }
        let scores = self.scores(&row);
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        order.truncate(row.ids.len());
        row.ids = order;
        self.holds(&row)?;
        Ok(row)
    }

    /// Whether the scores of `row` take its experts, clearly.
    fn holds(&self, row: &RoutedCase) -> Result<(), String> {
        if let Some(bad) = row.x.iter().find(|x| !x.is_finite()) {
            return Err(format!("row {} holds {bad}", row.name));
        }
        let scores = self.scores(row);
        let least = row
            .ids
            .iter()
            .map(|e| scores[*e])
            .fold(f64::INFINITY, f64::min);
        let others = (0..scores.len()).filter(|e| !row.ids.contains(e));
        let most = others.map(|e| scores[e]).fold(f64::NEG_INFINITY, f64::max);
        if least - most < APART {
            return Err(format!(
                "row {}: the router does not take its experts: the least of their scores is {least}, the largest of the others {most}",
                row.name
            ));
        }
        Ok(())
    }
}
