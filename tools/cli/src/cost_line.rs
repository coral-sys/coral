//! **`cargo coral cost-gate --line`**: the pre-merge bar's check of what each accepted proof costs.
//!
//! The pre-merge check ([`line_verdict`]) runs no Verus. The head costs come from the bar's own
//! Verus run (seed 0, `--output-json --time-expanded`, read as [`crate::cost_gate::head_costs`]
//! does), main's from the newest record of a post-merge sweep (coral-main-verus, `--record`) at the
//! merge base or a first-parent ancestor of it. It refuses a function at or over
//! [`cost::REFUSE_LINE`], a sixth of what the solver gives any function, whether the diff edits it
//! or not; one that main runs there already is not this change's. Every other function over the
//! soft line ([`cost::SOFT_LINE`]) passes with a note.

use std::collections::BTreeMap;

use crate::cost;

/// One package's costs on main as a post-merge sweep recorded them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded {
    /// The commit the sweep ran on: the merge base or an ancestor of it.
    pub rev: String,
    /// Each function's rlimit there.
    pub costs: BTreeMap<String, u64>,
}

/// The pre-merge verdict (the module doc's rule) on every head function at or over
/// [`cost::SOFT_LINE`], dearest first, a line each with its cost on main. `heads`: each package's
/// costs in the bar's run; `recorded`: main's, a package with no record absent; `unjudged`:
/// (package, why) for each with no head costs in this run (named, never a failure). `true` when
/// none is refused.
pub fn line_verdict(
    heads: &[(String, BTreeMap<String, u64>)],
    recorded: &BTreeMap<String, Recorded>,
    unjudged: &[(String, String)],
) -> (String, bool) {
    let (line, refuse) = (cost::SOFT_LINE, cost::REFUSE_LINE);
    let mut over: Vec<(u64, &str, &str)> = heads
        .iter()
        .flat_map(|(p, fs)| fs.iter().map(move |(f, &r)| (r, f.as_str(), p.as_str())))
        .collect();
    over.retain(|&(r, _, _)| r >= line);
    over.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    let (mut s, mut refused) = (String::new(), 0);
    for &(r, f, p) in &over {
        let main = recorded.get(p).and_then(|b| {
            b.costs
                .get(f)
                .map(|&c| (c, b.rev.get(..12).unwrap_or(&b.rev)))
        });
        let bad = r >= refuse && main.is_none_or(|(c, _)| c < refuse);
        refused += usize::from(bad);
        let was = main.map_or("no cost recorded on main".to_string(), |(c, rev)| {
            format!("{c} on main at {rev}")
        });
        s.push_str(&format!(
            "{}: {r:>10}  {f}: {was}\n",
            if bad { "refused" } else { "note" }
        ));
    }
    for (p, why) in unjudged {
        s.push_str(&format!("{p}: not judged ({why})\n"));
    }
    s.push_str(&format!(
        "rlimit line {refuse}: {} functions in {} package(s); {refused} refused, {} over {line} and not refused \
         (notes above), {} package(s) with no recorded cost, {} not judged\n",
        heads.iter().map(|(_, fs)| fs.len()).sum::<usize>(),
        heads.len(),
        over.len() - refused,
        heads.iter().filter(|(p, _)| !recorded.contains_key(p)).count(),
        unjudged.len(),
    ));
    if refused > 0 {
        s.push_str(&format!(
            "refused: Verus stops a function at {}, and another seed or name can cost several times more: split it or cut \
             its proof cost (the verus-proof-cost skill) until it is under {refuse}\n",
            cost::BUDGET
        ));
    }
    (s, refused == 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cost_gate::head_costs;

    /// The sweep's fixture run: `srv::regress::f` at 1.2M, `srv::steady::h` at 1.6M, two functions
    /// under the line.
    const RUN: &str = include_str!("cost_gate_sweep_fixture.json");

    /// Negative control: a head that fails to verify has no costs at all (`head_costs` is an
    /// error), so the gate fails before any verdict, red base or not.
    #[test]
    fn a_head_that_fails_to_verify_has_no_costs() {
        let failed = RUN.replace(
            "\"success\": true,\n    \"verified\": 4,\n    \"errors\": 0",
            "\"success\": false,\n    \"verified\": 3,\n    \"errors\": 1",
        );
        assert_ne!(failed, RUN, "the fixture names its success");
        let files = vec![("srv.srv.4242".to_string(), failed)];
        let e = head_costs(&files, "srv", "srv").unwrap_err();
        assert!(e.contains("failed verification of srv"), "{e}");
    }

    /// One function of `srv` at `r`, with main's record of the package when `main` has one: the
    /// report, and whether it passes.
    fn judged(r: u64, main: Option<&[(&str, u64)]>) -> (String, bool) {
        let costs = |fs: &[(&str, u64)]| {
            fs.iter()
                .map(|(f, r)| (f.to_string(), *r))
                .collect::<BTreeMap<_, _>>()
        };
        let recorded = main.map(|m| {
            (
                "srv".to_string(),
                Recorded {
                    rev: "0123456789abcdef".into(),
                    costs: costs(m),
                },
            )
        });
        line_verdict(
            &[("srv".to_string(), costs(&[("srv::a::f", r)]))],
            &recorded.into_iter().collect(),
            &[],
        )
    }

    /// Under a sixth of the solver's limit a dear proof passes, new or not, with a note that has
    /// its cost on main.
    #[test]
    fn a_dear_function_under_the_refusal_passes_with_a_note() {
        for (r, main, note) in [
            (
                4_000_000,
                Some(&[("srv::a::f", 350_000)][..]),
                "350000 on main at 0123456789ab",
            ),
            (1_000_000, Some(&[][..]), "no cost recorded on main"),
            (4_999_999, None, "no cost recorded on main"),
        ] {
            let (s, ok) = judged(r, main);
            assert!(
                ok && s.contains(&format!("note: {r:>10}  srv::a::f: {note}\n")),
                "{s}"
            );
            assert!(
                s.contains("0 refused, 1 over 1000000 and not refused"),
                "{s}"
            );
        }
        let (s, ok) = judged(999_999, None);
        assert!(ok && !s.contains("srv::a::f"), "under the soft line: {s}");
    }

    /// Negative control: a change that takes a function to a sixth of the limit, or adds one there,
    /// is refused.
    #[test]
    fn a_function_brought_to_a_sixth_of_the_limit_is_refused() {
        assert_eq!(cost::REFUSE_LINE, 5_000_000);
        for main in [
            Some(&[("srv::a::f", 4_999_999)][..]),
            Some(&[("srv::a::other", 5)][..]),
            None,
        ] {
            let (s, ok) = judged(5_000_000, main);
            assert!(
                !ok && s.contains("refused:    5000000  srv::a::f: ")
                    && s.contains("; 1 refused, 0 over"),
                "{s}"
            );
        }
    }

    /// A function that main runs there already holds no request that only proves its crate.
    #[test]
    fn a_function_that_main_runs_there_already_is_a_note() {
        let (s, ok) = judged(5_173_093, Some(&[("srv::a::f", 5_005_299)]));
        assert!(
            ok && s.contains("note:    5173093  srv::a::f: 5005299 on main"),
            "{s}"
        );
    }

    #[test]
    fn a_package_not_judged_is_named() {
        let (s, ok) = line_verdict(
            &[],
            &BTreeMap::new(),
            &[("fresh".into(), "cargo found it fresh".into())],
        );
        assert!(
            ok && s.contains("fresh: not judged (cargo found it fresh)")
                && s.contains("1 not judged"),
            "{s}"
        );
    }
}
