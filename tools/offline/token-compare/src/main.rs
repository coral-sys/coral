//! **Greedy token gate on files** (see `coral_token_compare`).
//!
//! ```text
//! token-compare free   REF RUN [OTHER|ref] [TIE]   free run: RUN against OTHER (default: the reference's own tokens)
//! token-compare forced REF FORCED [TIE]            forced run: the rank-1 pick at every reference position
//! ```
//! REF is an fp32 reference (`cases`: `prompt`, `tokens`, `top` as `[[id, logit], ...]`); RUN and
//! OTHER are token files (`cases`: `prompt`, `tokens`); FORCED holds `prompt`, `tokens` (the fed
//! tokens) and `picks`. TIE defaults to the gate's margin. Prints one COMPARE or FORCED line with
//! the counts, then each tie and each failure; exits 0 when the gate passes, 1 when it fails, 2 on
//! bad input.
use coral_token_compare::{
    compare, compare_forced, read_forced, read_reference, read_run, report, report_forced, RunCase,
    TIE_MARGIN_LOGITS,
};
use std::process::ExitCode;

const USAGE: &str =
    "usage: token-compare free REF RUN [OTHER|ref] [TIE] | token-compare forced REF FORCED [TIE]";

fn load(path: &str) -> Result<serde_json::Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
}

fn tie(arg: Option<&String>) -> Result<f64, String> {
    arg.map_or(Ok(TIE_MARGIN_LOGITS), |t| {
        t.parse().map_err(|_| format!("TIE '{t}' is not a number"))
    })
}

fn run(args: &[String]) -> Result<bool, String> {
    match args {
        [mode, r, f, rest @ ..] if mode == "forced" && rest.len() <= 1 => {
            let refs = read_reference(&load(r)?)?;
            let run = read_forced(&load(f)?)?;
            let t = compare_forced(&run, &refs, tie(rest.first())?);
            print!(
                "{}",
                report_forced(
                    &format!("{f} (reference {r}, tie {})", tie(rest.first())?),
                    &t
                )
            );
            Ok(t.passes())
        }
        [mode, r, a, rest @ ..] if mode == "free" && rest.len() <= 2 => {
            let refs = read_reference(&load(r)?)?;
            let ra = read_run(&load(a)?)?;
            let (other, margin) = match rest {
                [] => ("ref", None),
                [x] if x.parse::<f64>().is_ok() => ("ref", Some(x)),
                [x] => (x.as_str(), None),
                [x, t] => (x.as_str(), Some(t)),
                _ => unreachable!(),
            };
            let rb = if other == "ref" {
                refs.iter()
                    .map(|c| RunCase {
                        prompt: c.prompt.clone(),
                        tokens: c.tokens.clone(),
                    })
                    .collect()
            } else {
                read_run(&load(other)?)?
            };
            let margin = tie(margin)?;
            let t = compare(&ra, &rb, &refs, margin);
            print!(
                "{}",
                report(&format!("{a} vs {other} (reference {r}, tie {margin})"), &t)
            );
            Ok(t.passes())
        }
        _ => Err(USAGE.into()),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("token-compare: {e}");
            ExitCode::from(2)
        }
    }
}
