//! **The first unit of a step whose numbers are wrong.** Where a server says a wrong word, and one
//! layer is known to be at fault, this walks the units of that layer in the plan's order, each on
//! the numbers that the ones before it left on the card, and names the first that the judge
//! refuses. It is a look: a unit that it passes is *not refused*, never *right*, as no row that
//! would show a listed mistake is laid.
//!
//! `FIRST_WRONG="<file of words> <place> <first node> <last node>"` beside `GRAPH_ORDER`: the words
//! of a text as numbers with space between, the place whose step is looked at, from 0, and the
//! nodes of the model's graph between which the units lie. Nothing here names a model.
use super::unit::Unit;
use super::values::Stop;
use super::walk::{first_wrong, nodes_of, words, Asked, Found, Verdict, Walk};
use super::{values_on, Engine, How, Request, Setting, R};
use crate::drive::GREEDY;
use crate::say;

/// Whether the program is asked for this.
pub fn asked() -> bool {
    std::env::var_os("FIRST_WRONG").is_some()
}

/// A step of the open server.
struct ServerUnit<'x, 'a, 'f> {
    e: &'x mut Engine<'a, 'f>,
    s: &'x Setting,
    units: Vec<Unit>,
}

impl ServerUnit<'_, '_, '_> {
    fn unit(&self, unit: usize) -> R<&Unit> {
        self.units
            .iter()
            .find(|u| u.unit == unit)
            .ok_or_else(|| format!("no unit {unit}"))
    }

    /// **Asks the unit's entry facts over words that earlier units made**, before a launch goes by
    /// them.
    fn may_run(&mut self, unit: usize) -> R<()> {
        let u = self
            .units
            .iter()
            .find(|u| u.unit == unit)
            .ok_or_else(|| format!("no unit {unit}"))?;
        self.e
            .ask(self.s, u)
            .map(|_| ())
            .map_err(|why| format!("unit {unit} is not run, an earlier one is at fault: {why}"))
    }
}

impl Walk for ServerUnit<'_, '_, '_> {
    fn units(&self) -> Vec<usize> {
        self.units.iter().map(|u| u.unit).collect()
    }

    fn nodes(&self, unit: usize) -> Vec<u64> {
        nodes_of(&self.e.d.plans[self.s.plan].units[unit].binding)
    }

    fn name(&self, unit: usize) -> String {
        let operators: Vec<&str> = self
            .unit(unit)
            .map(|u| u.operators().iter().map(|o| o.id.as_str()).collect())
            .unwrap_or_default();
        format!(
            "unit {unit}, nodes {:?}, {}",
            self.nodes(unit),
            operators.join(" + ")
        )
    }

    fn ask(&mut self, unit: usize) -> R<Verdict> {
        self.may_run(unit)?;
        let u = self
            .units
            .iter()
            .find(|u| u.unit == unit)
            .ok_or_else(|| format!("no unit {unit}"))?;
        self.e
            .ask_on_its_way(self.s, u)
            .map_err(|why| format!("unit {unit}: {why}"))?;
        match values_on::check_own(self.e, self.s, u) {
            Err(Stop::Broken(why)) => Err(format!("unit {unit}: {why}")),
            Err(Stop::NotAsked(why)) => Ok(Verdict::NotAsked(why)),
            Err(Stop::Later) => Err(format!(
                "unit {unit}: its judge comes later, and this look goes by what it says"
            )),
            Ok(x) => Ok(Verdict::of(x.compared, x.faults, &x.left_out)),
        }
    }

    fn go_on(&mut self, unit: usize) -> R<()> {
        self.may_run(unit)?;
        let u = self
            .units
            .iter()
            .find(|u| u.unit == unit)
            .ok_or_else(|| format!("no unit {unit}"))?;
        self.e.run(self.s, u, How::Launches, &[])?.whole()
    }
}

/// **The look that `FIRST_WRONG` asks for**: the words before the place are taken in as the server
/// takes them, the place's word is one step, and that step is made again of its units, out of junk.
///
/// # Errors
/// As [`words`] and [`first_wrong`]; a unit is wrong; or none could be judged.
pub fn look(e: &mut Engine<'_, '_>) -> R<()> {
    say("FIRST_WRONG: a look at one step. What it does not refuse is not known to be right");
    let said = std::env::var("FIRST_WRONG").map_err(|e| format!("FIRST_WRONG: {e}"))?;
    let read = |file: &str| std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"));
    let Asked { words, nodes } = words(&said, read)?;
    let before = words.len() - 1;
    let s = e.step(
        &[Request {
            tokens: words,
            before,
            beside: vec![],
            part: None,
            drafts: false,
            settings: GREEDY,
            stays: false,
        }],
        1,
    )?;
    say(&format!(
        "FIRST_WRONG: place {before}, plan {}, nodes {} to {}",
        s.plan, nodes.0, nodes.1
    ));
    let units = e
        .units(&s)
        .into_iter()
        .map(|n| e.unit(&s, n))
        .collect::<R<Vec<_>>>()?;
    e.fresh(&s, &units)?;
    let mut on = ServerUnit {
        e: &mut *e,
        s: &s,
        units,
    };
    let found = first_wrong(&mut on, nodes, &mut |line| {
        say(&format!("FIRST_WRONG: {line}"))
    });
    drop(on);
    e.leave(s)?;
    let found = found?;
    say(&format!("FIRST_WRONG: {}", found.told()));
    match found {
        Found {
            first: Some((name, _)),
            ..
        } => Err(format!("{name} is wrong")),
        Found { not_refused: 0, .. } => Err("no unit could be judged".into()),
        _ => Ok(()),
    }
}
