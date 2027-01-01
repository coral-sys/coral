//! One test for each rule of the owner, over a driver on the host.
mod arrive;
mod host;

use std::sync::{mpsc, Arc, Weak};
use std::time::Duration;

use super::*;
use coral_backend_compiled_driver::arrays::{Element, ProgramParameter};
use host::{planted, Control, End, HostDriver, Plant};

type Owner = DeviceOwner<HostDriver>;

/// The owner's limit for one wait.
const WAIT: Duration = Duration::from_secs(600);

fn of(n: u64) -> ArrayType {
    ArrayType {
        element: Element::U8,
        dims: vec![n],
    }
}

fn limits() -> OwnerLimits {
    OwnerLimits {
        steps_in_flight: 2,
        wait: WAIT,
        call: WAIT,
        end: WAIT,
    }
}

/// An owner whose watch calls `end` with its last line.
fn over(
    driver: HostDriver,
    limits: OwnerLimits,
    end: impl Fn(String) + Send + 'static,
) -> Result<Owner, OwnerRefusal> {
    if let Some(why) = refusal(&driver, &limits) {
        return Err(why);
    }
    let watch = WatchThread::start_with(limits, end).expect("a watch");
    Ok(DeviceOwner::over(driver, limits, watch))
}

fn opened(chips: usize) -> (Owner, Control) {
    let control = Control::default();
    let driver = HostDriver {
        chips,
        control: control.clone(),
    };
    let end = |line| panic!("the process would end: {line}");
    let owner = over(driver, limits(), end);
    (owner.expect("an owner"), control)
}

fn program(inputs: &[(u64, bool)], outputs: &[u64]) -> CompiledProgram {
    let input = |(n, donated): &(u64, bool)| ProgramParameter {
        of: of(*n),
        donated: *donated,
    };
    CompiledProgram {
        bytes: Vec::new(),
        sha256: [0; 32],
        signature: ProgramSignature {
            inputs: inputs.iter().map(input).collect(),
            outputs: outputs.iter().map(|n| of(*n)).collect(),
        },
    }
}

/// The refusal of a planted error of `call`, about an array of this chip and so many bytes.
fn refused_by_driver(call: &'static str, array: Option<(usize, u64)>) -> OwnerRefusal {
    OwnerRefusal::Driver {
        call,
        array: array.map(|(chip, bytes)| ArrayAsked { chip, bytes }),
        why: planted(call),
    }
}

/// The end by a planted error of `call`, about an array of this chip and so many bytes.
fn uncertain_after(call: &'static str, array: Option<(usize, u64)>) -> OwnerEnd {
    OwnerEnd::Uncertain {
        call,
        array: array.map(|(chip, bytes)| ArrayAsked { chip, bytes }),
        why: planted(call),
    }
}

/// A value of chip 0 with these bytes, on the host.
fn holding(owner: &mut Owner, bytes: &[u8]) -> DeviceValue {
    let value = owner.declare(0, of(bytes.len() as u64)).expect("a value");
    owner.put(value, bytes.to_vec().into()).expect("its bytes");
    value
}

/// A step of one chip.
fn step(program: LoadedProgram, takes: &[DeviceValue], gives: &[ResultGoes]) -> StepRequest {
    StepRequest {
        program,
        chips: vec![ChipValues {
            takes: takes.to_vec(),
            gives: gives.to_vec(),
        }],
    }
}

fn refused<T: std::fmt::Debug>(gave: Result<T, OwnerError>) -> OwnerRefusal {
    match gave {
        Err(OwnerError::Refused(why)) => why,
        other => panic!("no refusal: {other:?}"),
    }
}

fn ended<T: std::fmt::Debug>(gave: Result<T, OwnerError>) -> OwnerEnd {
    match gave {
        Err(OwnerError::Ended(why)) => why,
        other => panic!("no end: {other:?}"),
    }
}

/// The bytes of a value, by a read-back that is over at once.
fn bytes_of(owner: &mut Owner, control: &Control, value: DeviceValue) -> Vec<u8> {
    let was = std::mem::replace(&mut control.plan().at_once, true);
    let read = owner.read(value).expect("a read-back");
    control.plan().at_once = was;
    match owner.take(read) {
        Ok(ReadTaken::Bytes(bytes)) => bytes,
        other => panic!("no bytes: {other:?}"),
    }
}

fn holds(owner: &Owner, value: DeviceValue) -> ValueHolds {
    owner.value(value).expect("a value").2
}

use ResultGoes::{Into, New, Nowhere};

#[test]
fn an_owner_without_a_chip_or_a_step_does_not_open() {
    for (chips, steps, why) in [
        (0, 1, OwnerRefusal::NoChip),
        (1, 0, OwnerRefusal::NoStepAllowed),
    ] {
        let driver = HostDriver {
            chips,
            control: Control::default(),
        };
        let limits = OwnerLimits {
            steps_in_flight: steps,
            ..limits()
        };
        assert_eq!(over(driver, limits, drop).map(drop), Err(why));
    }
}

#[test]
fn a_value_is_declared_put_whole_and_gone_after_its_free() {
    let (mut o, control) = opened(2);
    let no_chip = OwnerRefusal::NoSuchChip { chip: 2, chips: 2 };
    assert_eq!(refused(o.declare(2, of(4))), no_chip);
    let huge = ArrayType {
        element: Element::F32,
        dims: vec![u64::MAX],
    };
    let too_large = OwnerRefusal::TooLarge(huge.clone());
    assert_eq!(refused(o.declare(0, huge)), too_large);

    let v = o.declare(1, of(4)).expect("a value");
    assert_eq!(o.value(v), Ok((1, &of(4), ValueHolds::Nothing)));
    assert_eq!(refused(o.read(v)), OwnerRefusal::Empty(v));
    let short = OwnerRefusal::WrongLength {
        value: v,
        given: 3,
        has: 4,
    };
    assert_eq!(refused(o.put(v, vec![1, 2, 3].into())), short);
    assert_eq!(holds(&o, v), ValueHolds::Nothing);
    o.put(v, vec![1, 2, 3, 4].into()).expect("whole");
    assert_eq!(holds(&o, v), ValueHolds::HostBytes);
    assert_eq!(control.log(), [""; 0], "nothing was sent yet");
    assert_eq!(bytes_of(&mut o, &control, v), [1, 2, 3, 4]);
    assert_eq!(control.log(), ["to_device 1", "read"]);
    o.zeros(v).expect("zeros");
    assert_eq!(bytes_of(&mut o, &control, v), [0; 4]);

    o.free(v).expect("free");
    assert_eq!(control.plan().alive.len(), 0);
    let next = o.declare(1, of(4)).expect("a value in the same place");
    assert_eq!(next.at, v.at);
    for gave in [
        o.free(v),
        o.zeros(v),
        o.send_now(v),
        o.put(v, vec![0; 4].into()),
    ] {
        assert_eq!(refused(gave), OwnerRefusal::NoSuchValue(v));
    }
}

#[test]
fn a_step_gives_into_the_donated_value_into_a_new_one_and_to_nobody() {
    let (mut o, control) = opened(1);
    let p = o
        .load(&program(&[(2, true), (3, false), (1, true)], &[2, 3, 1]))
        .expect("a program");
    let (state, lent, spent) = (
        holding(&mut o, &[1, 2]),
        holding(&mut o, &[5, 6, 7]),
        holding(&mut o, &[9]),
    );
    control.log();
    let sent = o.submit(&step(
        p,
        &[state, lent, spent],
        &[Into(state), New, Nowhere],
    ));
    let sent = sent.expect("a step");
    assert_eq!(
        control.log(),
        ["to_device 0", "to_device 0", "to_device 0", "execute"]
    );
    let [new] = sent.made[..] else {
        panic!("one new value: {:?}", sent.made)
    };
    assert_eq!(o.value(new), Ok((0, &of(3), ValueHolds::DeviceArray)));
    assert_eq!(holds(&o, spent), ValueHolds::Nothing, "donated, no result");
    assert_eq!(
        control.plan().alive.len(),
        4,
        "the third result still lives"
    );
    assert_eq!(o.ready(&sent.ticket), Ok(false));
    control.end(0, End::Over);
    assert_eq!(o.ready(&sent.ticket), Ok(true));
    assert_eq!(control.log(), ["free"], "the result that nobody wanted");
    assert_eq!(bytes_of(&mut o, &control, state), [2, 3]);
    assert_eq!(bytes_of(&mut o, &control, new), [6, 7, 8]);
    assert_eq!(bytes_of(&mut o, &control, lent), [5, 6, 7]);
    let again = step(p, &[state, lent, spent], &[Into(state), New, Nowhere]);
    assert_eq!(refused(o.submit(&again)), OwnerRefusal::Empty(spent));
}

/// Each fault alone. Nothing is sent, and every value stays as it was.
#[test]
fn each_wrong_step_is_refused_by_its_name_before_the_driver_is_asked() {
    let (mut o, control) = opened(2);
    let p = o
        .load(&program(&[(2, true), (2, false)], &[2, 2]))
        .expect("a program");
    let mut on = |chip, n| {
        let value = o.declare(chip, of(n)).expect("a value");
        o.zeros(value).expect("zeros");
        value
    };
    let (a, b, c) = (on(0, 2), on(0, 2), on(0, 2));
    let (x, y) = (on(1, 2), on(1, 2));
    let long = on(0, 3);
    let empty = o.declare(0, of(2)).expect("a value");
    let gone = o.declare(0, of(2)).expect("a value");
    o.free(gone).expect("free");
    let no_program = LoadedProgram { at: 7 };
    control.log();

    let good = |takes: [DeviceValue; 2], gives: [ResultGoes; 2]| StepRequest {
        program: p,
        chips: vec![
            ChipValues {
                takes: takes.into(),
                gives: gives.into(),
            },
            ChipValues {
                takes: vec![x, y],
                gives: vec![Into(x), Nowhere],
            },
        ],
    };
    let right = good([a, b], [Into(a), Into(c)]);
    let mut other = right.clone();
    other.program = no_program;
    let mut one_chip = right.clone();
    one_chip.chips.pop();
    let mut few_arguments = right.clone();
    few_arguments.chips[1].takes.pop();
    let mut few_results = right.clone();
    few_results.chips[1].gives.pop();
    let argument = |at| RequestPlace::Argument { chip: 0, at };
    let result = |at| RequestPlace::Result { chip: 0, at };
    let chip = |place| OwnerRefusal::OtherChip {
        place,
        value: x,
        lies_on: 1,
    };
    let kind = |place| OwnerRefusal::OtherType {
        place,
        value: long,
        is: of(3),
        asked: of(2),
    };
    let cases = [
        (other, OwnerRefusal::NoSuchProgram(no_program)),
        (
            one_chip,
            OwnerRefusal::WrongChipCount { given: 1, chips: 2 },
        ),
        (
            few_arguments,
            OwnerRefusal::WrongArgumentCount {
                chip: 1,
                given: 1,
                takes: 2,
            },
        ),
        (
            few_results,
            OwnerRefusal::WrongResultCount {
                chip: 1,
                given: 1,
                gives: 2,
            },
        ),
        (good([a, gone], [New, New]), OwnerRefusal::NoSuchValue(gone)),
        (
            good([a, b], [New, Into(gone)]),
            OwnerRefusal::NoSuchValue(gone),
        ),
        (good([a, empty], [New, New]), OwnerRefusal::Empty(empty)),
        (good([a, x], [New, New]), chip(argument(1))),
        (good([a, b], [Into(x), New]), chip(result(0))),
        (good([long, b], [New, New]), kind(argument(0))),
        (good([a, b], [New, Into(long)]), kind(result(1))),
        (good([a, a], [New, New]), OwnerRefusal::DonatedAndLent(a)),
        (
            good([a, b], [Into(c), Into(c)]),
            OwnerRefusal::GivenTwice(c),
        ),
    ];
    for (request, why) in cases {
        assert_eq!(refused(o.submit(&request)), why);
        assert_eq!(control.log(), [""; 0], "{why}");
        assert_eq!(holds(&o, a), ValueHolds::HostBytes);
    }
    let _ticket = o
        .submit(&right)
        .expect("control: the right one goes")
        .ticket;

    let (mut o, _control) = opened(1);
    let twice = o
        .load(&program(&[(2, true), (2, true)], &[]))
        .expect("a program");
    let v = holding(&mut o, &[1, 2]);
    let both = step(twice, &[v, v], &[]);
    assert_eq!(refused(o.submit(&both)), OwnerRefusal::DonatedTwice(v));
}

#[test]
fn a_refused_step_leaves_everything_as_it_was() {
    let (mut o, control) = opened(1);
    let p = o
        .load(&program(&[(2, true), (2, false)], &[2]))
        .expect("a program");
    let (a, b) = (holding(&mut o, &[1, 2]), holding(&mut o, &[3, 4]));
    let request = step(p, &[a, b], &[Into(a)]);
    control.plan().refuses = Some("to_device");
    let why = refused_by_driver("to_device", Some((0, 2)));
    assert_eq!(refused(o.submit(&request)), why);
    assert_eq!(holds(&o, a), ValueHolds::HostBytes);
    control.plan().execute = Some(Plant::Refused);
    let why = refused_by_driver("execute", None);
    assert_eq!(refused(o.submit(&request)), why);
    assert_eq!(o.steps_in_flight(), 0);
    assert_eq!(bytes_of(&mut o, &control, a), [1, 2]);
    assert_eq!(bytes_of(&mut o, &control, b), [3, 4]);
    let _ticket = o.submit(&request).expect("the same step goes now").ticket;
    assert_eq!(o.steps_in_flight(), 1);
}

/// After it no array can be named, and the driver hears of nothing but its close.
#[test]
fn an_uncertain_step_ends_the_owner() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(2, true)], &[2])).expect("a program");
    let (a, other) = (holding(&mut o, &[1, 2]), holding(&mut o, &[3]));
    o.send_now(other).expect("sent");
    let health = o.health();
    assert!(health.usable());
    control.plan().execute = Some(Plant::Uncertain);
    let why = uncertain_after("execute", None);
    let request = step(p, &[a], &[Into(a)]);
    assert_eq!(ended(o.submit(&request)), why);
    assert!(!health.usable());
    control.log();
    assert_eq!(ended(o.submit(&request)), why);
    assert_eq!(ended(o.value(other)), why);
    assert_eq!(ended(o.read(other)), why);
    assert_eq!(ended(o.free(other)), why);
    assert_eq!(ended(o.declare(0, of(1))), why);
    assert_eq!(ended(o.drain()), why);
    let closed = o.close();
    assert_eq!(control.log(), ["close"]);
    assert_eq!(closed.at_rest, Ok(()));
    let left = [
        Unended::Ended(why),
        Unended::Arrays(1),
        Unended::Programs(1),
    ];
    assert_eq!(closed.left, left);
}

/// The results of a step that failed are read by nobody.
#[test]
fn a_failed_step_ends_the_owner_and_its_results_are_not_given() {
    for asks in ["take", "ready", "wait", "drain"] {
        let (mut o, control) = opened(1);
        let p = o.load(&program(&[(2, false)], &[2])).expect("a program");
        let a = holding(&mut o, &[1, 2]);
        let sent = o.submit(&step(p, &[a], &[New])).expect("a step");
        let read = o.read(sent.made[0]).expect("a read-back");
        control.end(1, End::Over);
        control.end(0, End::Failed);
        let why = match asks {
            "take" => ended(o.take(read)),
            "ready" => ended(o.ready(&sent.ticket)),
            "wait" => ended(o.wait(&sent.ticket)),
            _ => ended(o.drain()),
        };
        assert_eq!(why, OwnerEnd::StepFailed(planted("event")), "{asks}");
        assert_eq!(ended(o.read(a)), why);
    }
}

#[test]
fn two_steps_in_flight_pass_values_on_and_a_third_is_refused() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(1, true)], &[1])).expect("a program");
    let a = holding(&mut o, &[1]);
    let request = step(p, &[a], &[Into(a)]);
    let first = o.submit(&request).expect("the first").ticket;
    let second = o.submit(&request).expect("the second").ticket;
    assert_eq!(control.plan().ends, [End::Runs, End::Runs]);
    assert_eq!(o.steps_in_flight(), 2);
    let limit = OwnerRefusal::TooManySteps { limit: 2 };
    assert_eq!(refused(o.submit(&request)), limit);

    // Only the second is over: it does not count before the first.
    control.end(1, End::Over);
    assert_eq!(o.ready(&second), Ok(false));
    assert_eq!(o.wait(&second), Ok(Waited::Late), "the first still runs");
    control.end(0, End::Over);
    control.log();
    assert_eq!(o.wait(&second), Ok(Waited::Done));
    assert_eq!(control.log(), ["wait 0", "wait 1"], "in their order");
    assert_eq!(o.wait(&first), Ok(Waited::Done), "it is over already");
    assert_eq!(o.steps_in_flight(), 0);
    assert_eq!(bytes_of(&mut o, &control, a), [3]);
    let _ticket = o.submit(&request).expect("there is room again").ticket;
}

/// It waits for the oldest step alone, and only when there is no room.
#[test]
fn room_is_made_by_the_end_of_the_oldest_step() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(1, false)], &[])).expect("a program");
    let a = holding(&mut o, &[1]);
    let request = step(p, &[a], &[]);
    let _read = o.read(a).expect("a read-back");
    let _first = o.submit(&request).expect("the first");
    control.log();
    assert_eq!(o.make_room(), Ok(Waited::Done), "one of two is in flight");
    assert_eq!(control.log(), [""; 0], "nobody waited");
    let second = o.submit(&request).expect("the second").ticket;
    assert_eq!(o.make_room(), Ok(Waited::Late));
    let limit = OwnerRefusal::TooManySteps { limit: 2 };
    assert_eq!(refused(o.submit(&request)), limit);
    control.end(0, End::Over);
    control.end(1, End::Over);
    control.log();
    assert_eq!(o.make_room(), Ok(Waited::Done));
    assert_eq!(control.log(), ["wait 0", "wait 1"], "the second runs on");
    let _third = o.submit(&request).expect("there is room");
    assert_eq!(o.ready(&second), Ok(false));
    control.end(2, End::Failed);
    let failed = OwnerEnd::StepFailed(planted("event"));
    assert_eq!(ended(o.make_room()), failed);
}

/// What a running step may use is freed after it: a value that is freed, put anew or given a
/// result.
#[test]
fn an_array_is_freed_only_after_the_steps_that_may_use_it() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
    let (a, b) = (holding(&mut o, &[1]), holding(&mut o, &[2]));
    // The result displaces the array that the same step reads.
    let first = o.submit(&step(p, &[a], &[Into(a)])).expect("a step").ticket;
    let second = o.submit(&step(p, &[b], &[Nowhere])).expect("a step").ticket;
    o.free(b).expect("free");
    o.put(a, vec![9].into()).expect("put");
    assert!(!control.log().contains(&"free".into()));
    assert_eq!(control.plan().alive.len(), 4);
    control.end(0, End::Over);
    assert_eq!(o.ready(&first), Ok(true));
    assert_eq!(control.plan().alive.len(), 3, "the displaced array");
    control.end(1, End::Over);
    assert_eq!(o.ready(&second), Ok(true));
    assert_eq!(control.plan().alive.len(), 0);
    o.send_now(a).expect("sent");
    o.free(a).expect("free");
    assert_eq!(control.plan().alive.len(), 0, "at once: no step runs");
}

/// Asks for the end of something: `true` waits.
type Asks = Box<dyn FnOnce(&mut Owner, bool) -> Result<bool, OwnerError>>;

/// Begins a step or a read-back of `a`, and gives how to ask for its end.
fn begun(o: &mut Owner, what: &str, p: LoadedProgram, a: DeviceValue) -> Asks {
    if what == "step" {
        let ticket = o.submit(&step(p, &[a], &[Nowhere])).expect("a step").ticket;
        Box::new(move |o, waits| {
            if waits {
                o.wait(&ticket).map(|gave| gave == Waited::Done)
            } else {
                o.ready(&ticket)
            }
        })
    } else {
        let read = o.read(a).expect("a read-back");
        Box::new(move |o, waits| {
            if waits {
                o.read_wait(&read).map(|gave| gave == Waited::Done)
            } else {
                o.read_ready(&read)
            }
        })
    }
}

/// The second is over and well. While the first runs, nobody hears that; when the first fails late,
/// the question for the second alone gives that failure and ends the owner.
#[test]
fn an_end_is_reported_only_after_every_earlier_one_ended_well() {
    let kinds = ["step", "read"];
    for (first, second) in kinds.iter().flat_map(|f| kinds.map(|s| (*f, s))) {
        for waits in [false, true] {
            for ends in [End::Runs, End::Failed, End::Over] {
                let (mut o, control) = opened(1);
                let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
                let a = holding(&mut o, &[1]);
                let _first = begun(&mut o, first, p, a);
                // The first still runs, and the second is sent all the same.
                let asks = begun(&mut o, second, p, a);
                assert_eq!(control.plan().ends, [End::Runs, End::Runs]);
                control.end(1, End::Over);
                control.end(0, ends);
                let gave = asks(&mut o, waits);
                let case = format!("{first}, {second}, {waits}, {ends:?}");
                match ends {
                    End::Runs => assert_eq!(gave, Ok(false), "{case}"),
                    End::Over => assert_eq!(gave, Ok(true), "{case}"),
                    End::Failed => {
                        let why = match first {
                            "step" => OwnerEnd::StepFailed(planted("event")),
                            _ => OwnerEnd::ReadFailed(planted("event")),
                        };
                        assert_eq!(ended(gave), why, "{case}");
                        assert_eq!(ended(o.value(a)), why, "{case}");
                    }
                }
            }
        }
    }
}

/// A noted call is over by itself, and hears of what stands before it: a step, a read-back, or
/// both.
#[test]
fn a_noted_call_is_over_only_behind_all_calls_before_it() {
    let earlier: [&[&str]; 3] = [&["step"], &["read"], &["step", "read"]];
    for (before, waits) in earlier.iter().flat_map(|b| [(*b, false), (*b, true)]) {
        for ends in [End::Runs, End::Failed, End::Over] {
            let (mut o, control) = opened(1);
            let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
            let a = holding(&mut o, &[1]);
            let first = o.note().expect("a number");
            assert_eq!(o.ready(&first), Ok(true), "nothing stands before it");
            for what in before {
                let _asks = begun(&mut o, what, p, a);
            }
            let steps = o.steps_in_flight();
            let noted = o.note().expect("a number");
            assert_eq!(o.steps_in_flight(), steps, "it is no step");
            let _later = begun(&mut o, "step", p, a);
            assert_eq!(o.ready(&noted), Ok(false));
            for event in 1..before.len() {
                control.end(event, End::Over);
            }
            control.end(0, ends);
            let gave = if waits {
                o.wait(&noted).map(|gave| gave == Waited::Done)
            } else {
                o.ready(&noted)
            };
            let case = format!("{before:?}, {waits}, {ends:?}");
            match (ends, before[0]) {
                (End::Runs, _) => assert_eq!(gave, Ok(false), "{case}"),
                (End::Over, _) => assert_eq!(gave, Ok(true), "{case}: a later step runs"),
                (End::Failed, "step") => {
                    assert_eq!(
                        ended(gave),
                        OwnerEnd::StepFailed(planted("event")),
                        "{case}"
                    );
                }
                (End::Failed, _) => {
                    assert_eq!(
                        ended(gave),
                        OwnerEnd::ReadFailed(planted("event")),
                        "{case}"
                    );
                }
            }
        }
    }
}

/// A value of chip 0, sent, and a look at its host bytes that does not hold them.
fn watched(o: &mut Owner) -> (DeviceValue, Weak<Vec<u8>>) {
    let bytes: Arc<Vec<u8>> = Arc::new(vec![1, 1]);
    let look = Arc::downgrade(&bytes);
    let value = o.declare(0, of(2)).expect("a value");
    o.put(value, bytes).expect("put");
    o.send_now(value).expect("sent");
    (value, look)
}

fn is_held(bytes: &Weak<Vec<u8>>) -> bool {
    bytes.strong_count() > 0
}

fn copy_failed(bytes: u64) -> OwnerEnd {
    OwnerEnd::CopyFailed {
        array: Some(ArrayAsked { chip: 0, bytes }),
        why: planted("event"),
    }
}

/// **The host's bytes of a copy stay until its own end was seen**, whatever takes the array first,
/// wherever the array goes meanwhile, and though everything that took it is over.
#[test]
fn host_bytes_go_only_by_the_end_of_their_own_copy() {
    for what in ["lend", "donate", "displace", "read", "free", "put"] {
        for ends in [End::Failed, End::Over] {
            let (mut o, control) = opened(1);
            control.plan().copies_run = true;
            let takes = o.load(&program(&[(2, true)], &[])).expect("a program");
            let reads = o.load(&program(&[(2, false)], &[2]));
            let reads = reads.expect("a program");
            let (a, bytes) = watched(&mut o);
            control.plan().execute = Some(Plant::Refused);
            let refusal = refused(o.submit(&step(takes, &[a], &[])));
            assert_eq!(refusal, refused_by_driver("execute", None));
            assert!(is_held(&bytes), "{what}: a refused step took nothing");
            let gave = match what {
                "donate" => o.submit(&step(takes, &[a], &[])).map(drop),
                "displace" => o.submit(&step(reads, &[a], &[Into(a)])).map(drop),
                "read" => o.read(a).map(drop),
                _ => o.submit(&step(reads, &[a], &[Nowhere])).map(drop),
            };
            assert_eq!(gave, Ok(()));
            match what {
                "free" => o.free(a).expect("free"),
                "put" => o.zeros(a).expect("zeros"),
                _ => {}
            }
            control.end(0, End::Over);
            assert_eq!(o.drain(), Ok(Waited::Late));
            assert_eq!(o.steps_in_flight(), 0, "{what}: what took it is over");
            assert!(is_held(&bytes), "{what}: its copy still runs");
            control.plan().copies[0] = ends;
            assert!(is_held(&bytes), "{what}: nobody saw its end");
            if ends == End::Over {
                assert_eq!(o.drain(), Ok(Waited::Done));
                assert!(!is_held(&bytes), "{what}: its copy is over");
            } else {
                assert_eq!(ended(o.drain()), copy_failed(2), "{what}");
            }
        }
    }
}

/// A step that was refused gives its array back with the number of its own copy: the end of that
/// copy still tells of it.
#[test]
fn an_array_that_comes_back_from_a_refused_step_is_known_by_its_own_copy() {
    let (mut o, control) = opened(1);
    control.plan().copies_run = true;
    let takes = o.load(&program(&[(2, true)], &[])).expect("a program");
    let (a, bytes) = watched(&mut o);
    let (b, _) = watched(&mut o);
    control.plan().execute = Some(Plant::Refused);
    refused(o.submit(&step(takes, &[a], &[])));
    assert_eq!(o.copied(a, false), Ok(false), "its copy runs");
    control.plan().copies[0] = End::Over;
    assert_eq!(o.copied(a, false), Ok(true), "its copy is over");
    assert_eq!(o.copied(b, false), Ok(false), "the other one runs");
    assert!(!is_held(&bytes));
}

/// Only the end of its own copy says that a value's bytes came, once somebody saw it. That a step
/// or a read-back took the array and is over says nothing.
#[test]
fn bytes_came_once_the_end_of_their_own_copy_is_seen() {
    for what in ["step", "read"] {
        let (mut o, control) = opened(1);
        control.plan().copies_run = true;
        let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
        let a = o.declare(0, of(1)).expect("a value");
        assert_eq!(o.came(a), Ok(false), "{what}: it holds nothing");
        o.zeros(a).expect("zeros");
        assert_eq!(o.came(a), Ok(false), "{what}: host bytes");
        o.send_now(a).expect("sent");
        assert_eq!(o.came(a), Ok(false), "{what}: on its way");
        let asks = begun(&mut o, what, p, a);
        control.end(0, End::Over);
        assert_eq!(asks(&mut o, false), Ok(true));
        assert_eq!(o.came(a), Ok(false), "{what}: only what took it is over");
        control.plan().copies[0] = End::Over;
        control.log();
        assert_eq!(o.came(a), Ok(false), "{what}: nobody saw the end");
        assert_eq!(control.log(), [""; 0], "the driver is not asked");
        assert_eq!(o.drain(), Ok(Waited::Done));
        assert_eq!(o.came(a), Ok(true), "{what}");

        // Bytes that are put anew have come by nothing from before.
        o.zeros(a).expect("zeros");
        assert_eq!(o.came(a), Ok(false), "{what}: host bytes again");
        o.send_now(a).expect("sent");
        assert_eq!(o.came(a), Ok(false), "{what}: another array");
        control.plan().copies[1] = End::Failed;
        assert_eq!(ended(o.drain()), copy_failed(1));
        assert_eq!(ended(o.came(a)), copy_failed(1));
    }
    let (mut o, _control) = opened(1);
    let p = o.load(&program(&[(1, true)], &[1])).expect("a program");
    let a = holding(&mut o, &[1]);
    let sent = o.submit(&step(p, &[a], &[New])).expect("a step");
    assert_eq!(o.came(sent.made[0]), Ok(false), "a step made it");
    assert_eq!(o.came(a), Ok(false), "donated: it holds nothing");
    o.free(a).expect("free");
    assert_eq!(refused(o.came(a)), OwnerRefusal::NoSuchValue(a));
}

/// **The question for a step looks at the copies too**, so their bytes do not wait on the host for
/// the next step. A copy that runs makes the answer no later.
#[test]
fn a_question_for_a_step_lets_the_bytes_go_of_copies_that_are_over() {
    for waits in [false, true] {
        let (mut o, control) = opened(1);
        control.plan().copies_run = true;
        let reads = o.load(&program(&[(2, false)], &[])).expect("a program");
        let (a, first) = watched(&mut o);
        let (_b, second) = watched(&mut o);
        let sent = o.submit(&step(reads, &[a], &[])).expect("a step");
        control.end(0, End::Over);
        control.plan().copies[0] = End::Over;
        let gave = match waits {
            true => o.wait(&sent.ticket).map(|gave| gave == Waited::Done),
            false => o.ready(&sent.ticket),
        };
        assert_eq!(gave, Ok(true), "the other copy runs, and the step is over");
        assert!(!is_held(&first) && is_held(&second), "{waits}");
    }
}

/// Bytes that were put and sent later wait for the end of their own copy, and not for that of the
/// older one.
#[test]
fn the_end_of_an_earlier_copy_does_not_let_newer_host_bytes_go() {
    let (mut o, control) = opened(1);
    control.plan().copies_run = true;
    let reads = o.load(&program(&[(2, false)], &[])).expect("a program");
    let (a, old) = watched(&mut o);
    let request = step(reads, &[a], &[]);
    let _first = o.submit(&request).expect("a step");
    let newer: Arc<Vec<u8>> = Arc::new(vec![2, 2]);
    let new = Arc::downgrade(&newer);
    o.put(a, newer).expect("put");
    let _second = o.submit(&request).expect("a step");
    control.end(0, End::Over);
    control.end(1, End::Over);
    control.plan().copies[0] = End::Over;
    assert_eq!(o.drain(), Ok(Waited::Late));
    assert!(!is_held(&old), "the first copy is over");
    assert!(is_held(&new), "the second one runs");
    control.plan().copies[1] = End::Over;
    assert_eq!(o.drain(), Ok(Waited::Done));
    assert!(!is_held(&new));
}

/// Whatever takes the array away while it is read is not held back, and the read-back gives the
/// bytes from before.
#[test]
fn a_running_read_back_holds_nothing_back_and_gives_the_old_bytes() {
    for what in ["donate", "displace", "free", "put", "zeros"] {
        let (mut o, control) = opened(1);
        let takes = o.load(&program(&[(1, true)], &[1])).expect("a program");
        let reads = o.load(&program(&[(1, false)], &[1])).expect("a program");
        let (a, b) = (holding(&mut o, &[1]), holding(&mut o, &[2]));
        let read = o.read(a).expect("a read-back");
        control.log();
        let gave = match what {
            "donate" => o.submit(&step(takes, &[a], &[Into(a)])).map(drop),
            "displace" => o.submit(&step(reads, &[b], &[Into(a)])).map(drop),
            "free" => o.free(a),
            "put" => o.put(a, vec![7].into()),
            _ => o.zeros(a),
        };
        assert_eq!(gave, Ok(()), "{what}");
        let log = control.log();
        assert!(log.iter().all(|call| !call.starts_with("wait")), "{log:?}");
        assert_eq!(o.read_ready(&read), Ok(false), "{what}: it still runs");
        assert_eq!(o.read_wait(&read), Ok(Waited::Late), "{what}");
        control.end(0, End::Over);
        assert_eq!(o.take(read), Ok(ReadTaken::Bytes(vec![1])), "{what}");
    }
}

#[test]
fn a_read_back_gives_its_bytes_once_and_never_before_its_step_is_over() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
    let a = holding(&mut o, &[1]);
    let sent = o.submit(&step(p, &[a], &[New])).expect("a step");
    let read = o.read(sent.made[0]).expect("a read-back");
    control.end(1, End::Over);
    let Ok(ReadTaken::Running(read)) = o.take(read) else {
        panic!("the step still runs")
    };
    control.end(0, End::Over);
    let number = read.number;
    assert_eq!(o.read_wait(&read), Ok(Waited::Done));
    assert_eq!(o.take(read), Ok(ReadTaken::Bytes(vec![2])));
    let again = ReadTicket { number };
    assert_eq!(refused(o.take(again)), OwnerRefusal::NoSuchRead);

    control.plan().refuses = Some("read");
    let why = refused_by_driver("read", Some((0, 1)));
    assert_eq!(refused(o.read(a)), why, "the driver's own refusal");
    assert_eq!(holds(&o, a), ValueHolds::DeviceArray);
}

/// An error of the library does not say that nothing was begun.
#[test]
fn a_read_back_that_may_have_begun_ends_the_owner() {
    let (mut o, control) = opened(1);
    let a = holding(&mut o, &[1, 2]);
    o.send_now(a).expect("sent");
    let health = o.health();
    control.plan().fails = Some("read");
    let why = uncertain_after("read", Some((0, 2)));
    assert_eq!(ended(o.read(a)), why);
    assert!(!health.usable());
    control.log();
    assert_eq!(ended(o.read(a)), why);
    assert_eq!(ended(o.value(a)), why);
    assert_eq!(
        control.log(),
        [""; 0],
        "the driver is asked for nothing more"
    );
}

/// The same of a sending, by itself and before a step.
#[test]
fn a_sending_that_may_have_begun_ends_the_owner() {
    for by_a_step in [false, true] {
        let (mut o, control) = opened(1);
        let p = o.load(&program(&[(2, false)], &[2])).expect("a program");
        let a = holding(&mut o, &[1, 2]);
        let health = o.health();
        control.log();
        control.plan().fails = Some("to_device");
        let gave = if by_a_step {
            o.submit(&step(p, &[a], &[Nowhere])).map(drop)
        } else {
            o.send_now(a)
        };
        let why = uncertain_after("to_device", Some((0, 2)));
        assert_eq!(ended(gave), why);
        assert!(!health.usable());
        assert_eq!(control.log(), ["to_device 0"], "no step was sent after it");
        assert_eq!(ended(o.value(a)), why);
    }
}

#[test]
fn a_read_back_that_failed_ends_the_owner() {
    for fault in ["event", "bytes", "short"] {
        let (mut o, control) = opened(1);
        let a = holding(&mut o, &[1, 2]);
        control.plan().short = fault == "short";
        let read = o.read(a).expect("a read-back");
        let failed = fault == "event";
        control.end(0, if failed { End::Failed } else { End::Over });
        if fault == "bytes" {
            control.plan().fails = Some("bytes");
        }
        let why = match fault {
            "short" => OwnerEnd::WrongAnswer("another number of bytes than a value has"),
            _ => OwnerEnd::ReadFailed(planted(fault)),
        };
        assert_eq!(ended(o.take(read)), why);
        assert_eq!(ended(o.value(a)), why);
    }
}

#[test]
fn a_program_that_is_refused_changes_nothing() {
    let (mut o, control) = opened(1);
    let of_two = program(&[(1, true)], &[1]);
    let p = o.load(&of_two).expect("a program");
    control.plan().fails = Some("load");
    let why = refused_by_driver("load", None);
    assert_eq!(refused(o.load(&program(&[], &[]))), why);
    let next = LoadedProgram { at: p.at + 1 };
    assert_eq!(
        refused(o.signature(next).cloned()),
        OwnerRefusal::NoSuchProgram(next)
    );
    assert_eq!(o.signature(p), Ok(&of_two.signature));
    assert_eq!(o.load(&program(&[], &[1])), Ok(next));
}

#[test]
fn an_answer_that_the_interface_does_not_have_ends_the_owner() {
    let results = OwnerEnd::WrongAnswer("another number of results than the program's");
    let arrays = OwnerEnd::WrongAnswer("another number of arrays than a refused step had taken");
    for (plant, why) in [
        (Plant::OneResultTooFew, results),
        (Plant::RefusedWithoutArrays, arrays),
    ] {
        let (mut o, control) = opened(1);
        let p = o.load(&program(&[(1, true)], &[1])).expect("a program");
        let a = holding(&mut o, &[1]);
        control.plan().execute = Some(plant);
        assert_eq!(ended(o.submit(&step(p, &[a], &[Into(a)]))), why);
    }
}

#[test]
fn an_array_that_cannot_be_freed_ends_the_owner() {
    let (mut o, control) = opened(1);
    let a = holding(&mut o, &[1]);
    o.send_now(a).expect("sent");
    control.plan().fails = Some("free");
    assert_eq!(ended(o.free(a)), OwnerEnd::FreeFailed(planted("free")));
}

#[test]
fn a_panic_of_the_driver_leaves_no_array_to_name() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(1, true)], &[1])).expect("a program");
    let a = holding(&mut o, &[1]);
    control.plan().execute = Some(Plant::Panic);
    let request = step(p, &[a], &[Into(a)]);
    let act = std::panic::AssertUnwindSafe(|| o.submit(&request).map(drop));
    assert!(std::panic::catch_unwind(act).is_err(), "it panicked");
    assert!(!o.health().usable());
    assert_eq!(ended(o.value(a)), OwnerEnd::CallPanicked);
    assert_eq!(o.close().left, [Unended::Ended(OwnerEnd::CallPanicked)]);
}

/// The call stands still for longer than both limits: another thread sees that at the first, the
/// planted end gets one line at the second, and the call's results are given to nobody.
#[test]
fn a_call_that_hangs_is_seen_by_others_and_ends_the_process() {
    let control = Control::default();
    let driver = HostDriver {
        chips: 1,
        control: control.clone(),
    };
    let ms = Duration::from_millis;
    let limits = OwnerLimits {
        steps_in_flight: 2,
        wait: WAIT,
        call: ms(200),
        end: ms(200),
    };
    let (says, said) = mpsc::channel();
    let end = move |line| says.send(line).expect("the test listens");
    let mut o = over(driver, limits, end).expect("an owner");
    let p = o.load(&program(&[(1, true)], &[1])).expect("a program");
    let a = holding(&mut o, &[1]);
    let health = o.health();
    assert!(health.usable(), "control: a call in time harms nothing");
    control.plan().execute = Some(Plant::Stands(ms(2000)));
    let stuck = std::thread::spawn(move || {
        let gave = o.submit(&step(p, &[a], &[Into(a)]));
        (gave, o)
    });
    let line = said.recv_timeout(ms(1900)).expect("the process would end");
    assert!(
        line.contains("the driver's execute has not come back"),
        "{line}"
    );
    assert!(!health.usable());
    assert!(!stuck.is_finished(), "the call still stands");
    let (gave, o) = stuck.join().expect("the call came back at last");
    assert_eq!(ended(gave), OwnerEnd::CallLate("execute"));
    let closed = o.close();
    assert_eq!(closed.at_rest, Ok(()));
    assert_eq!(
        closed.left.first(),
        Some(&Unended::Ended(OwnerEnd::CallLate("execute")))
    );
    assert!(said.try_recv().is_err(), "one line for one call");
}

#[test]
fn a_drain_waits_for_steps_and_read_backs() {
    let (mut o, control) = opened(1);
    let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
    let a = holding(&mut o, &[1]);
    let _step = o.submit(&step(p, &[a], &[Nowhere])).expect("a step");
    let _read = o.read(a).expect("a read-back");
    assert_eq!(o.drain(), Ok(Waited::Late));
    control.end(0, End::Over);
    assert_eq!(o.drain(), Ok(Waited::Late), "the read-back runs");
    control.end(1, End::Over);
    assert_eq!(o.drain(), Ok(Waited::Done));
    assert_eq!(o.steps_in_flight(), 0);
}

#[test]
fn a_close_gives_everything_back_in_order() {
    let (mut o, control) = opened(1);
    control.plan().at_once = true;
    let p = o.load(&program(&[(1, false)], &[1, 1])).expect("a program");
    let a = holding(&mut o, &[1]);
    let _host_only = holding(&mut o, &[2]);
    let _sent = o.submit(&step(p, &[a], &[New, Nowhere])).expect("a step");
    control.log();
    let closed = o.close();
    assert_eq!(closed.at_rest, Ok(()));
    assert_eq!(closed.left, []);
    let order = ["wait 0", "free", "free", "free", "unload", "close"];
    assert_eq!(control.log(), order);
    assert_eq!(control.plan().alive.len(), 0);
}

/// What did not end is named, and what still runs is neither freed nor unloaded.
#[test]
fn a_close_names_what_did_not_end() {
    let running = |control: &Control| {
        let mut o = {
            let driver = HostDriver {
                chips: 1,
                control: control.clone(),
            };
            over(driver, limits(), drop).expect("an owner")
        };
        let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
        let a = holding(&mut o, &[1]);
        let _sent = o.submit(&step(p, &[a], &[Nowhere])).expect("a step");
        let _read = o.read(a).expect("a read-back");
        control.log();
        o
    };
    let control = Control::default();
    let closed = running(&control).close();
    assert_eq!(control.log(), ["wait 0", "close"]);
    let left = [
        Unended::Steps(1),
        Unended::Reads(1),
        Unended::Arrays(2),
        Unended::Programs(1),
    ];
    assert_eq!(closed.left, left);
    assert_eq!(closed.at_rest, Ok(()), "the driver's word");

    for (fault, at_rest, left) in [
        ("close", Err(planted("close")), vec![]),
        ("free", Ok(()), vec![Unended::Arrays(1)]),
        ("unload", Ok(()), vec![Unended::Programs(1)]),
    ] {
        let control = Control::default();
        let mut o = running(&control);
        control.end(0, End::Over);
        control.end(1, End::Over);
        assert_eq!(o.drain(), Ok(Waited::Done));
        control.plan().fails = Some(fault);
        assert_eq!(o.close(), ClosedDevice { at_rest, left }, "{fault}");
    }
}

/// An owner whose one copy to the chip runs, and whose one step, which took the array, is over.
fn copying() -> (Owner, Control) {
    let (mut o, control) = opened(1);
    control.plan().copies_run = true;
    let p = o.load(&program(&[(1, false)], &[1])).expect("a program");
    let a = holding(&mut o, &[1]);
    let _sent = o.submit(&step(p, &[a], &[Nowhere])).expect("a step");
    control.end(0, End::Over);
    (o, control)
}

/// A copy's end stands beside the line of the steps: neither is told by the other.
#[test]
fn a_drain_waits_for_the_copies_to_the_chips_too() {
    let (mut o, control) = copying();
    assert_eq!(
        o.drain(),
        Ok(Waited::Late),
        "the step is over, and the copy runs"
    );
    assert_eq!(o.steps_in_flight(), 0);
    control.plan().copies[0] = End::Over;
    assert_eq!(o.drain(), Ok(Waited::Done));
    let closed = o.close();
    assert_eq!((closed.left, closed.at_rest), (vec![], Ok(())));
}

#[test]
fn a_copy_that_failed_ends_the_owner() {
    let (mut o, control) = copying();
    control.plan().copies[0] = End::Failed;
    assert_eq!(
        ended(o.drain()),
        OwnerEnd::CopyFailed {
            array: Some(ArrayAsked { chip: 0, bytes: 1 }),
            why: planted("event")
        }
    );
    // The next sending sees it as well.
    let (mut o, control) = copying();
    control.plan().copies[0] = End::Failed;
    let next = holding(&mut o, &[2]);
    let seen = ended(o.read(next));
    assert_eq!(
        seen,
        OwnerEnd::CopyFailed {
            array: Some(ArrayAsked { chip: 0, bytes: 1 }),
            why: planted("event")
        }
    );
}

#[test]
fn a_close_names_the_copies_that_did_not_end() {
    let (o, control) = copying();
    control.log();
    let left = o.close().left;
    assert_eq!(
        left,
        [Unended::Copies(1), Unended::Arrays(1), Unended::Programs(1)]
    );
    // The result of the step that ended is freed, and the array whose copy runs is not.
    let freed = control.log().iter().filter(|call| *call == "free").count();
    assert_eq!(freed, 1);
}
