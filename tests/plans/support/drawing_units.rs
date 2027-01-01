//! **Which units choose a token, which of them draw it, and what they give back beside it**, by
//! the contracts of a deployment alone. Over exact numbers the proved check says next to nothing of
//! a unit that draws and gives back an f32: its promise reads every f32 by its format where a token
//! is drawn, and an exact number is, as a rule, no f32.
use coral_plan_schema::data::{AssertWire, ContractWire, DeploymentWire, OperandWire};
use coral_plan_schema::ids::BufferIxWire;
use std::collections::BTreeMap;

/// The first word of the settings that a token's choice of the contract takes, as its buffer counts
/// them, with the buffer; `None` where no token is chosen.
pub fn settings_of(d: &DeploymentWire, c: &ContractWire) -> Option<(BufferIxWire, i64)> {
    let chooses = |op: usize| d.policy.ops[op].id == "coral/sample";
    let choice = c.body.iter().find(|node| chooses(node.op as usize))?;
    let OperandWire::Input(port) = choice.args[1] else {
        panic!("settings that are no port");
    };
    let cell = &c.inputs[port as usize].view.cells[0];
    Some((cell.buffer, cell.offset.linear.constant / 4))
}

/// The fact that bounds setting `column` of each row from above, or from below (`times` 1).
pub fn bounds(fact: &AssertWire, of: (BufferIxWire, i64), column: i64, times: i64) -> bool {
    let AssertWire::AllHold { conclusion, .. } = fact else {
        return false;
    };
    let [(factor, word)] = &conclusion.words[..] else {
        return false;
    };
    *factor == times && word.buffer == of.0 && word.index.constant == of.1 + column
}

/// Whether a unit with this contract draws: it chooses a token, and no fact says that the
/// temperature of each row, its first setting, is at most 0.
pub fn draws(d: &DeploymentWire, c: &ContractWire) -> bool {
    settings_of(d, c).is_some_and(|of| {
        let mut facts = c.events.iter().flat_map(|e| &e.int_pre);
        !facts.any(|f| bounds(f, of, 0, -1))
    })
}

/// Tells each unit that chooses a token with the formats of its outputs, and gives those that draw
/// and give back an f32, by plan and unit.
pub fn drawing_beside_f32(d: &DeploymentWire) -> Vec<(usize, usize)> {
    let (mut with, mut choose, mut draw) = (vec![], 0, 0);
    for (plan, p) in d.plans.iter().enumerate() {
        for (unit, u) in p.units.iter().enumerate() {
            let c = &d.contracts[u.contract.0 as usize];
            if settings_of(d, c).is_none() {
                continue;
            }
            let draws = draws(d, c);
            choose += 1;
            draw += usize::from(draws);
            let mut formats = BTreeMap::<&str, usize>::new();
            for out in &c.outputs {
                let codec = &d.policy.codecs[out.view.codec as usize];
                *formats.entry(codec.id.as_str()).or_default() += 1;
            }
            let f32s = formats.get("coral/f32").copied().unwrap_or(0);
            println!(
                "CHOICE plan {plan} unit {unit}: {}, {f32s} of {} outputs are f32: {formats:?}",
                if draws { "draws" } else { "nobody draws" },
                c.outputs.len()
            );
            if draws && f32s > 0 {
                with.push((plan, unit));
            }
        }
    }
    println!(
        "CHOICE {choose} units choose a token, {draw} of them draw, {} of these give back an f32",
        with.len()
    );
    assert!(draw > 0, "no unit draws, so nothing was asked");
    with
}
