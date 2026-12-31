//! **Rows for the gated delta rule behind a convolution of the same unit**, whose result no output
//! holds. The rule's own rows write its queries, keys and values, and here no port has them: they
//! are made of the convolution's inputs. So two of its questions had no row of their own:
//! - a key and a query so short that the epsilon under the root counts;
//! - a request of more rows than a kernel takes at once, whose last row goes by what the rows
//!   before it left. With ordinary gates over the weights that a test or a model has, a head may
//!   forget all of it within a row, and then a lost state changes nothing.
use super::states::{delta_sizes, RUN, SHORT};
use super::{plain, size, InputCase, PortNumbers, Ports, Unit};
use crate::fused::UnitStep;
use crate::oracle::OpArg;

/// What a row leaves of the state before it: enough for the last row to go by several of them, and
/// so little that one row alone counts.
const KEPT: f64 = 0.7;
/// The gate of what a row writes, before the sigmoid: 0.88 of it.
const WRITES: f64 = 2.0;
/// The first of these rows, by a number that no other rows here have.
const FIRST: usize = 700;

fn port(arg: Option<&OpArg>) -> Option<usize> {
    match arg {
        Some(OpArg::Input(p)) => Some(*p),
        _ => None,
    }
}

/// Adds the rows of [`cases`] to `rows`, in the place of the rule's own long row: that one sets the
/// gates alone here, so two of its rows are nearly the same and one taken for the other shows
/// nothing.
pub fn add(rows: &mut Vec<InputCase>, steps: &[UnitStep], ports: usize, unit: &dyn Unit) {
    let own = cases(steps, ports, unit);
    if !own.is_empty() {
        rows.retain(|r| r.items.len() < RUN || !r.name.contains(" coral/gated-delta "));
    }
    rows.extend(own);
}

/// The two rows of a unit of `ports` ports with such a pair of steps; none for another unit.
fn cases(steps: &[UnitStep], ports: usize, unit: &dyn Unit) -> Vec<InputCase> {
    let of = |rule: &UnitStep| {
        let Some(OpArg::Body(at)) = rule.args.get(1) else {
            return None;
        };
        let conv = steps.get(*at)?;
        (rule.id == "coral/gated-delta" && conv.id == "coral/conv-step")
            .then(|| rows(conv, rule, ports, unit))?
    };
    steps.iter().find_map(of).unwrap_or_default()
}

fn rows(conv: &UnitStep, rule: &UnitStep, ports: usize, unit: &dyn Unit) -> Option<Vec<InputCase>> {
    let h = delta_sizes(&rule.words).ok()?;
    let (dim, taps) = (size(&conv.words, 0).ok()?, size(&conv.words, 1).ok()?);
    let [inputs, own] = [0, 1].map(|i| port(conv.args.get(i)));
    let [state, write, forget] = [0, 2, 3].map(|i| port(rule.args.get(i)));
    let weight = |i: usize| unit.weight(port(rule.args.get(i))?, 0, h.v_heads);
    let (rates, biases) = (weight(4)?, weight(5)?);
    // exp(-exp(rate) softplus(x)) is KEPT.
    let slow: Vec<f64> = rates
        .iter()
        .zip(&biases)
        .map(|(rate, bias)| ((-KEPT.ln() * (-rate).exp()).exp() - 1.0).ln() - bias)
        .collect();
    let (inputs, own, state) = (inputs?, own?, state?);
    let (write, forget) = (write?, forget?);
    let row = |at: usize, by: f64, begins: bool, gates: Option<&[f64]>| -> Ports {
        let sized = |port: usize, n: usize, by: f64| {
            PortNumbers::Of(plain(at, port, n).into_iter().map(|x| x * by).collect())
        };
        let mut all = vec![PortNumbers::Held; ports];
        all[own] = sized(own, dim, by);
        all[write] = match gates {
            Some(_) => PortNumbers::Of(vec![WRITES; h.v_heads]),
            None => sized(write, h.v_heads, 1.0),
        };
        all[forget] = match gates {
            Some(slow) => PortNumbers::Of(slow.to_vec()),
            None => sized(forget, h.v_heads, 1.0),
        };
        (all[inputs], all[state]) = if begins {
            let kept = sized(inputs, dim * taps, by);
            (kept, sized(state, h.v_heads * h.matrix(), by * by))
        } else {
            (PortNumbers::Before, PortNumbers::Before)
        };
        all
    };
    let short = InputCase::one(
        "short-key-behind-a-convolution",
        &["no-epsilon"],
        row(FIRST, SHORT, true, None),
    );
    let run = InputCase {
        name: "one-row-more-than-a-block-behind-a-convolution".into(),
        shows: &[],
        items: (0..RUN)
            .map(|t| row(FIRST + 1 + t, 1.0, t == 0, Some(&slow)))
            .collect(),
        one_of: vec![],
        brings: vec![],
    };
    Some(vec![short, run])
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Weights;

    impl Unit for Weights {
        fn weight(&self, port: usize, _: usize, count: usize) -> Option<Vec<f64>> {
            (port >= 6).then(|| (0..count).map(|i| i as f64 - 1.0).collect())
        }
        fn largest(&self, _: usize) -> Option<u64> {
            None
        }
        fn items(&self) -> usize {
            RUN
        }
        fn members(&self, _: usize, _: usize) -> usize {
            1
        }
        fn request(&self, _: usize) -> usize {
            0
        }
    }

    fn unit(conv: &str) -> Vec<UnitStep> {
        let step = |id: &str, words: &[u64], args: &[OpArg]| UnitStep {
            id: id.into(),
            words: words.to_vec(),
            args: args.to_vec(),
        };
        let of = OpArg::Input;
        vec![
            step(conv, &[48, 3, 0], &[of(0), of(1), of(5)]),
            step(
                "coral/gated-delta",
                &[1, 2, 12, 12, 1, 1_000_000],
                &[of(2), OpArg::Body(0), of(3), of(4), of(6), of(7)],
            ),
        ]
    }

    /// **The long row's gates leave what they say**, and its first item alone brings states; a unit
    /// with no convolution before the rule gets none.
    #[test]
    fn the_long_row_keeps_what_it_says() {
        let made = cases(&unit("coral/conv-step"), 8, &Weights);
        let [short, run] = &made[..] else {
            panic!("{} rows", made.len())
        };
        assert_eq!((short.items.len(), run.items.len()), (1, RUN));
        for (t, item) in run.items.iter().enumerate() {
            let brings = |p: usize| matches!(item[p], PortNumbers::Of(_));
            assert_eq!((brings(0), brings(2)), (t == 0, t == 0), "row {t}");
            let PortNumbers::Of(forget) = &item[4] else {
                panic!("no gate")
            };
            for (head, x) in forget.iter().enumerate() {
                let weight = head as f64 - 1.0;
                let kept = (-weight.exp() * crate::oracle::recurrent::softplus(x + weight)).exp();
                assert!((kept - KEPT).abs() < 1e-9, "head {head} keeps {kept}");
            }
        }
        let long = |name: &str| InputCase {
            name: name.into(),
            ..run.clone()
        };
        let before = [
            long("1 coral/gated-delta one-row-more-than-a-block"),
            long("0 coral/conv-step a-run"),
        ];
        for (conv, left) in [("coral/conv-step", 3), ("coral/add", 2)] {
            let mut rows = before.to_vec();
            add(&mut rows, &unit(conv), 8, &Weights);
            assert_eq!(rows.len(), left, "{conv}");
            let own = rows.iter().any(|r| r.name == before[0].name);
            assert_eq!(own, conv == "coral/add", "{conv}");
        }
    }
}
