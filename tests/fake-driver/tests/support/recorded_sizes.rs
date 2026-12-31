//! **Which sizes of a step a recording lacks.** A graph is written down at its sixth replay, so a
//! size that too few steps had is in no line of `steps.txt`, and the number of steps alone does not
//! say so.

/// The names of `sizes` that `steps` has no step of. `sizes` are those of the server's plans, plan
/// 0 first; `steps` is the text of `steps.txt`, whose lines `STEP <n> plan <p> calls <c>` name a
/// plan by its number.
pub fn lacking(steps: &str, sizes: &[String]) -> Vec<String> {
    let has = |plan: usize| {
        steps.lines().any(|line| {
            let words: Vec<&str> = line.split_whitespace().collect();
            matches!(words[..], ["STEP", _, "plan", p, "calls", _] if p.parse() == Ok(plan))
        })
    };
    sizes
        .iter()
        .enumerate()
        .filter(|(plan, _)| !has(*plan))
        .map(|(_, name)| name.clone())
        .collect()
}
