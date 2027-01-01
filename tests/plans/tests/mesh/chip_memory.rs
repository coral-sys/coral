//! **What a start says of each of the eight chips** (`check_chips` of `coral-server-startup`), over
//! Llama's merged plans with the data of their own programs: the fullest chip has room.
//! Planted: what would hide a full chip, or put more on one.
use crate::merged::JOINED;
use coral_llama31_tpu::{Form as _, Tpu};
use coral_plan_schema::data::{DeploymentWire, DeviceKindWire};
use coral_plan_schema::open::TargetConstants;
use coral_plan_schema::program::{ProgramPlaceWire, ProgramWire};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_server_startup::{check_chips, Application, ChipMemory};

const DEVICE: u64 = 1;
/// The most batches in flight that a target of the mesh has.
const BATCHES: u32 = 2;

/// The target.
const LLAMA: Application = coral_llama31_tpu::tpu();

/// The data of a program, whichever target has it.
fn chips() -> ChipMemory {
    LLAMA.card.chips.expect("the mesh is several chips")
}

/// The root's constants of a target, where programs may use `bytes` on each chip.
fn with(target: &Application, bytes: u64) -> TargetConstants {
    let mut all = (target.card.root.constants)();
    let kept_free = all.device_memory_bytes - all.max_plan_device_bytes;
    all.max_plan_device_bytes = bytes * chips().count as u64;
    all.device_memory_bytes = all.max_plan_device_bytes + kept_free;
    all
}

/// A target, and the lists of its block table.
type Asked = (&'static Application, u64);

/// What the start of `target` says of `p` on `chips` with room for `room` on each: the bytes of its
/// fullest chip, or its refusal.
fn said(of: Asked, p: &Plans, chips: &ChipMemory, room: u64) -> Result<(u64, String), String> {
    said_with(of, p, chips, BATCHES, room)
}

/// The same, with `batches` in flight.
fn said_with(
    (target, slots): Asked,
    p: &Plans,
    chips: &ChipMemory,
    batches: u32,
    room: u64,
) -> Result<(u64, String), String> {
    let pages = p.deployment.plans[0].frame.params[0].1;
    let sizing = [pages, 0, 0, 0, slots as i64];
    let lines = check_chips(
        &p.deployment,
        &p.uses()?,
        &sizing,
        DEVICE,
        chips,
        batches,
        &with(target, room),
    )?;
    let line = lines.first().ok_or("no line")?;
    let all = line
        .split_once("together ")
        .and_then(|(_, x)| x.split_once(' '))
        .ok_or("no number")?;
    let bytes = all.0.parse().map_err(|e| format!("{line}: {e}"))?;
    Ok((bytes, line.clone()))
}

/// The data of the programs, where every array of chip 3 is said to lie whole on all.
fn said_whole(text: &[u8; 32]) -> Option<ProgramWire> {
    let mut w = (chips().program)(text)?;
    let places = w.takes.iter_mut().map(|t| &mut t.array.place);
    for place in places.chain(w.gives.iter_mut().map(|g| &mut g.array.place)) {
        if *place == ProgramPlaceWire::OnChip(3) {
            *place = ProgramPlaceWire::Whole;
        }
    }
    Some(w)
}

/// The same, where each array of chip 5 that a program takes for good, such as a pool, has twice
/// its rows.
fn one_chip_doubled(text: &[u8; 32]) -> Option<ProgramWire> {
    let mut w = (chips().program)(text)?;
    for t in w.takes.iter_mut().filter(|t| t.donated) {
        if t.array.place == ProgramPlaceWire::OnChip(5) {
            t.array.shape[0] *= 2;
        }
    }
    Some(w)
}

fn asked(of: Asked, p: &Plans) {
    let all = chips();
    let fixed = (of.0.card.root.constants)();
    let limit = fixed.max_plan_device_bytes / all.count as u64;
    // Room enough, to read a number that is over the limit.
    let any = 4 * limit;
    let (bytes, line) = said(of, p, &all, limit).unwrap_or_else(|e| panic!("{e}"));
    eprintln!("CHIPS {line}");
    assert!(bytes > 0 && bytes <= limit);

    // The limit to the byte.
    assert_eq!(said(of, p, &all, bytes).map(|x| x.0), Ok(bytes));
    let why = said(of, p, &all, bytes - 1).expect_err("a refusal");
    let words = format!("together {bytes} of {}", bytes - 1);
    assert!(why.contains(&words), "{why}");

    // A program that nobody has the data of: there is no sum, and the start refuses it here by that
    // name. No other check of a start is asked in this test.
    let no_sum = |why: String| {
        let words = "cannot be added up: plan ";
        assert!(
            why.contains(words) && why.contains(" launches a program without data, of the text "),
            "{why}"
        );
    };
    let unknown = ChipMemory {
        program: |_| None,
        ..all
    };
    no_sum(said(of, p, &unknown, limit).expect_err("a refusal"));

    // The host's own kernel, of whatever name, is no program. The same launch on the chips is one,
    // and nobody has its data.
    let (mut told, uses) = (p.deployment.clone(), p.uses().expect("the plans' uses"));
    let pages = p.deployment.plans[0].frame.params[0].1;
    let sizing = [pages, 0, 0, 0, of.1 as i64];
    let sum = |d: &DeploymentWire| {
        check_chips(d, &uses, &sizing, DEVICE, &all, BATCHES, &with(of.0, limit))
    };
    let mut own = 0;
    let host = |at: u64| matches!(p.deployment.devices[at as usize].kind, DeviceKindWire::Host);
    for on_chips in [false, true] {
        let events = told.contracts.iter_mut().flat_map(|k| &mut k.events);
        for l in events.flat_map(|e| &mut e.launches) {
            if l.peer.is_none() && host(l.device) {
                l.digest = vec![9; 32];
                l.device = if on_chips { DEVICE } else { l.device };
                own += 1;
            }
        }
        let sum = sum(&told);
        if on_chips {
            no_sum(sum.expect_err("a refusal"));
        } else {
            let lines = sum.expect("room enough");
            assert!(lines[0].contains("together"), "{lines:?}");
        }
    }
    eprintln!("CHIPS {own} launches of the host's own, renamed and then moved to the chips");
    assert!(own > 0, "nothing was planted");

    // A value of one chip said whole: every other chip has more.
    let whole = ChipMemory {
        program: said_whole,
        ..all
    };
    assert!(said(of, p, &whole, bytes).is_err());

    // One chip, and not the first, has pools of twice the size: all chips together would still have
    // room, and it alone has not.
    let doubled = ChipMemory {
        program: one_chip_doubled,
        ..all
    };
    let (more, line) = said(of, p, &doubled, any).expect("room enough");
    assert!(line.starts_with("chip 5, "), "{line}");
    assert!(bytes * 7 + more < (more - 1) * 8, "all chips together");
    let why = said(of, p, &doubled, more - 1).expect_err("a refusal");
    assert!(why.contains("chip 5, the fullest of 8"), "{why}");

    // An array that a batch in flight laid another over is still there: each batch more takes as
    // much again.
    let [none, one, three] =
        [0, 1, 3].map(|n| said_with(of, p, &all, n, any).expect("room enough").0);
    eprintln!("CHIPS with 0, 1, 2 and 3 batches in flight: {none} {one} {bytes} {three}");
    assert!(none < one);
    assert_eq!([bytes - one, three - bytes], [one - none; 2]);

    // What another plan leaves on the chips counts: without the plans of the largest step there is
    // less.
    let mut fewer = (p.deployment.clone(), p.uses().expect("the plans' uses"));
    let largest = |r: &PlanRole| matches!(r, PlanRole::Serving(size) if size.tokens > 32);
    let small: Vec<bool> = p.plans.iter().map(|o| !largest(&o.role)).collect();
    let mut keep = small.iter();
    fewer.0.plans.retain(|_| *keep.next().expect("a plan"));
    let mut keep = small.iter();
    fewer.1.plans.retain(|_| *keep.next().expect("a plan"));
    let pages = p.deployment.plans[0].frame.params[0].1;
    let sizing = [pages, 0, 0, 0, of.1 as i64];
    let without = check_chips(
        &fewer.0,
        &fewer.1,
        &sizing,
        DEVICE,
        &all,
        BATCHES,
        &with(of.0, bytes - 1),
    );
    assert!(without.is_ok_and(|l| l[0].contains("together")));
}

#[test]
fn each_chip_has_room_for_llama() {
    asked((&LLAMA, Tpu::REQUESTS), &JOINED);
}
