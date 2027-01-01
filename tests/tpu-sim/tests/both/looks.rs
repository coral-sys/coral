//! **What the start says of a planted plan or program**, for the models whose plans are over ranks.
use coral_backend_compiled_fit::named::check_copies_named;
use coral_backend_compiled_fit::plans::{check_moves, check_plans, find_cut_inside};
use coral_backend_compiled_fit::ProgramMisfit;
use coral_plan_schema::data::{ArgWire, ContractWire, DeploymentWire, ViewWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::open::{OpenConfig, SessionConfig};
use coral_plan_schema::program::ProgramPlaceWire::Cut;
use coral_plan_schema::program::{ProgramArrayWire, ProgramWire};
use coral_plan_verifier::from_wire::deployment_of;
use coral_server_worker::Executor;
use coral_tpu_sim::chips::{hand, EmittedPrograms, Programs, SimulatedMesh};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::root;
use coral_tpu_sim::server::pins_of;
use coral_tpu_sim::small::SmallModel;
use coral_tpu_sim::texts::{all_of, Emitted, CHIPS};
use std::sync::Mutex;

/// A server is ended by a signal, which reaches every one of the process: so a test that ends one
/// and those that start one take turns.
pub static TURN: Mutex<()> = Mutex::new(());

/// What a start hands the root.
pub type Given = (OpenConfig, SessionConfig);

/// What the start says to the plan that `lie` makes of the honest one. `None`: it takes it, and the
/// session runs.
pub fn said<M: SmallModel>(given: &Given, lie: impl Fn(&mut OpenConfig)) -> Option<String> {
    let (mut config, session) = given.clone();
    lie(&mut config);
    let pins = pins_of(&config.files);
    let mut opened = match root::open_for::<M, SimulatedMesh<EmittedPrograms, M>>(config, pins) {
        Ok(opened) => opened,
        Err(not) => {
            let (why, closed) = not.into_parts();
            assert_eq!(closed, Ok(()), "nothing stays open");
            assert!(hand().is_none(), "the chips were opened: {why:?}");
            return Some(format!("{why:?}"));
        }
    };
    opened.opened_with().expect("a whole session");
    match opened.running(session) {
        Ok(running) => {
            running.close().map(drop).expect("the chips come to rest");
            None
        }
        Err(not) => Some(format!("as the session starts: {:?}", not.into_parts().0)),
    }
}

/// The refusal of a lie, which is printed: the log is where its words are read.
pub fn refused<M: SmallModel>(given: &Given, what: &str, lie: impl Fn(&mut OpenConfig)) -> String {
    let why = said::<M>(given, lie).unwrap_or_else(|| panic!("{what}: the start takes it"));
    println!("REFUSED {what}: {why}");
    why
}

/// Why the server with the programs `P` does not start, whose fault is `what`. The plan is right,
/// so only what the start holds a program's data to can refuse it.
pub fn does_not_start<M: SmallModel, P: Programs>(name: &'static str, what: &str) -> String {
    let all = all_of::<M>();
    let other = all
        .iter()
        .filter(|p| P::of(p) != EmittedPrograms::of(p))
        .count();
    assert!(other > 0, "{what}: no program has the fault");
    let _turn = TURN.lock();
    let why = match start_for::<M, P>(name) {
        Err(lines) => lines.join("\n"),
        Ok(_) => panic!("{what}: the server starts"),
    };
    let line = why.lines().find(|l| l.contains("refused: "));
    let line = line.unwrap_or_else(|| panic!("{what}: no refusal: {why}"));
    println!("REFUSED {what}, in {other} programs: {line}");
    why
}

/// Holds that the start refuses the fault `what` of `P` in the words of the clause `clause`, and
/// that the check of the data by itself says that clause, and takes the plans without the fault.
pub fn refuses_by<M: SmallModel, P: Programs>(
    given: &Given,
    name: &'static str,
    what: &str,
    clause: ProgramMisfit,
) {
    let why = does_not_start::<M, P>(name, what);
    assert!(why.contains(clause.words()), "{why}");
    data_refused::<M, P>(&given.0.plan, what, clause);
}

/// What the served start asks of the programs' data, by itself and in the start's order: how many
/// launches of the honest plans it held with the data of `P`, or which clause is broken.
pub fn checked<M: SmallModel, P: Programs>(plan: &DeploymentWire) -> Result<usize, ProgramMisfit> {
    let plans = deployment_of(plan.clone());
    let data: Vec<ProgramWire> = all_of::<M>().iter().map(|p| P::of(p).0).collect();
    let data: Vec<&ProgramWire> = data.iter().collect();
    assert_eq!(
        find_cut_inside(&data),
        None,
        "no program cuts inside itself"
    );
    let moves = check_moves(&plans, &data);
    moves
        .and_then(|()| check_plans(&plans, &data))
        .and_then(|launches| check_copies_named(&plans, &data).map(|()| launches))
        .map_err(|at| at.why)
}

/// Holds that the check of the data refuses the fault `what` of `P` by the clause `why`, and takes
/// the plans without it.
fn data_refused<M: SmallModel, P: Programs>(plan: &DeploymentWire, what: &str, why: ProgramMisfit) {
    let honest = checked::<M, EmittedPrograms>(plan);
    assert!(honest.is_ok_and(|launches| launches > 0), "{honest:?}");
    let said = checked::<M, P>(plan).expect_err("the check takes it");
    println!(
        "REFUSED BY THE CHECK OF THE DATA {what}: {said:?}: {}",
        said.words()
    );
    assert_eq!(said, why, "{what}");
}

/// Every program says that the first array that it takes in rows is cut over the chips, as one that
/// cuts a value inside itself would.
pub struct CutsInside;

impl Programs for CutsInside {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        let (mut wire, text) = EmittedPrograms::of(p);
        let rows = |a: &&mut ProgramArrayWire| a.shape[0].is_multiple_of(u64::from(CHIPS));
        let first = wire.takes.iter_mut().map(|t| &mut t.array).find(rows);
        first.expect("an array of rows").place = Cut {
            axis: 0,
            parts: CHIPS,
        };
        (wire, text)
    }
}

/// **Holds that a whole start refuses programs that cut a value over the chips inside themselves,
/// in those words**, before a chip is opened: no claim could speak of them.
pub fn refuses_a_cut_inside_a_program<M: SmallModel>(given: &Given, name: &'static str) {
    let why = does_not_start::<M, CutsInside>(name, "a value cut inside a program");
    let says = "cuts a value over the chips inside itself, and this server takes no such program";
    assert!(why.contains(says), "{why}");
    let cut: Vec<ProgramWire> = all_of::<M>().iter().map(|p| CutsInside::of(p).0).collect();
    assert_eq!(find_cut_inside(&cut.iter().collect::<Vec<_>>()), Some(0));
    // The programs as they are have none, and the start takes them.
    assert!(checked::<M, EmittedPrograms>(&given.0.plan).is_ok_and(|n| n > 0));
}

/// `c` with `to(b)` in the place of each buffer `b`, in its views and its launches. No buffer that
/// is exchanged here is read for a number, so no fact and no offset names one.
pub fn renamed(c: &mut ContractWire, to: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    let view = |v: &mut ViewWire| {
        let cells = v.cells.iter_mut().chain(&mut v.write_units);
        cells.for_each(|c| c.buffer = to(c.buffer));
    };
    for e in &mut c.events {
        e.reads.iter_mut().chain(&mut e.writes).for_each(view);
        for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
            if let ArgWire::Ptr { buffer, .. } = a {
                *buffer = to(*buffer);
            }
        }
    }
    c.inputs.iter_mut().for_each(|p| view(&mut p.view));
    c.outputs.iter_mut().for_each(|o| view(&mut o.view));
}

/// `a` for `b` and `b` for `a`.
pub fn exchanged(a: BufferIxWire, b: BufferIxWire) -> impl Fn(BufferIxWire) -> BufferIxWire {
    move |x| match x {
        x if x == a => b,
        x if x == b => a,
        x => x,
    }
}
