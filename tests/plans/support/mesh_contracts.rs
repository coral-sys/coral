//! **The contract of a unit, line by line, for a reader outside of this workspace**,
//! who holds each text against it. A line is
//! `L<rows> U<unit> <kind> <number> ..` with the fact as the plan's own data prints it: `ARG` an
//! argument of the launch, `PORT` what the unit reads (a `mirror` is a
//! second copy of the value of another port), `BOUND` the value of
//! the plan that a port reads, `NODE` what it computes, `OUT` what it
//! leaves, and `WRITE` what its launch may write, of which no output need speak.
use coral_plan_schema::data::{ContractWire, RegisteredSpecWire, TargetWire};
use std::fmt::Write;

/// The lines of one unit, whose launch is the only one of its contract.
pub fn lines(
    ops: &[RegisteredSpecWire],
    (rows, unit): (u64, usize),
    c: &ContractWire,
    bound: &[TargetWire],
) -> String {
    const TAKES_ALL: &str = "a String takes all";
    let [event] = &c.events[..] else {
        panic!("unit {unit}: {} events", c.events.len());
    };
    let [launch] = &event.launches[..] else {
        panic!("unit {unit}: {} launches", event.launches.len());
    };
    let (mut said, at) = (String::new(), format!("L{rows} U{unit}"));
    for (i, a) in launch.args.iter().enumerate() {
        writeln!(said, "{at} ARG {i} {a:?}").expect(TAKES_ALL);
    }
    for (i, p) in c.inputs.iter().enumerate() {
        let (mirror, members, view) = (&p.mirror, &p.members, &p.view);
        writeln!(
            said,
            "{at} PORT {i} mirror {mirror:?} members {members:?} view {view:?}"
        )
        .expect(TAKES_ALL);
    }
    for (i, target) in bound.iter().enumerate() {
        writeln!(said, "{at} BOUND {i} {target:?}").expect(TAKES_ALL);
    }
    for (i, n) in c.body.iter().enumerate() {
        let op = &ops[n.op as usize];
        writeln!(
            said,
            "{at} NODE {i} args {:?} len {:?} op {op:?}",
            n.args, n.len
        )
        .expect(TAKES_ALL);
    }
    for (i, o) in c.outputs.iter().enumerate() {
        let (source, view) = (&o.source, &o.view);
        writeln!(said, "{at} OUT {i} source {source:?} view {view:?}").expect(TAKES_ALL);
    }
    for (i, v) in event.writes.iter().enumerate() {
        writeln!(said, "{at} WRITE {i} view {v:?}").expect(TAKES_ALL);
    }
    said
}
