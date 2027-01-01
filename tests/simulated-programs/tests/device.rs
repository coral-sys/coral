//! The device as its caller sees it: what is in flight, what is refused, each planted fault, and
//! the rule of the stores.
mod common;

use std::time::Duration;

use common::{bytes, compiled, list, module, of, written};
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, CompiledProgram, Element, Execution, ProgramArgument, Waited,
};
use coral_backend_compiled_driver::driver::ProgramDriver;
use coral_backend_compiled_driver::refusal::ExecuteError;
use coral_simulated_programs::control::{DeviceFault, DriverCall, NoRoom, Pace, TestHand};
use coral_simulated_programs::driver::{ChipArray, LoadedText, Opening, RunningEvent, Simulated, OPEN};
use ProgramArgument::{Borrowed, Donated};

const LONG: Duration = Duration::from_secs(5);
const SHORT: Duration = Duration::from_millis(5);

fn ints(n: u64) -> ArrayType {
    of(Element::I32, &[n])
}

/// The state becomes the state plus the sum of the added numbers of all chips. It is taken for
/// good, the other is read.
fn step(chips: usize) -> CompiledProgram {
    let groups = list((0..chips).map(|c| c.to_string()));
    let t = "tensor<2xi32>";
    let s = "tensor<i32>";
    let body = format!("  %v0 = \"stablehlo.all_reduce\"(%arg1) <{{replica_groups = dense<[[{groups}]]> : tensor<1x{chips}xi64>}}> ({{\n  ^bb0(%a: {s}, %b: {s}):\n    %c = \"stablehlo.add\"(%a, %b) : ({s}, {s}) -> {s}\n    \"stablehlo.return\"(%c) : ({s}) -> ()\n  }}) : ({t}) -> {t}\n  %v1 = \"stablehlo.add\"(%arg0, %v0) : ({t}, {t}) -> {t}");
    compiled(&module(
        chips,
        &[(ints(2), Some(0)), (ints(2), None)],
        &body,
        &[("%v1", ints(2))],
        "",
    ))
}

struct Bench {
    device: Simulated,
    hand: TestHand,
    program: LoadedText,
}

fn bench(chips: usize, pace: Pace) -> Bench {
    let opening = Opening {
        pace,
        ..Opening::chips(chips)
    };
    let (mut device, hand) = Simulated::open(opening).expect("opens");
    let program = device.load(&step(chips)).expect("loads");
    Bench {
        device,
        hand,
        program,
    }
}

type Done = Execution<ChipArray, RunningEvent>;

impl Bench {
    /// An array on each chip; the numbers are given for each.
    fn arrays(&mut self, x: impl Fn(usize) -> [f64; 2]) -> Vec<ChipArray> {
        let chips = self.device.chips();
        let mut put = |c: usize| self.device.to_device(c, bytes(&ints(2), &x(c)), &ints(2));
        (0..chips).map(|c| put(c).expect("sent").0).collect()
    }

    fn step(
        &mut self,
        state: Vec<ChipArray>,
        add: &[ChipArray],
    ) -> Result<Done, ExecuteError<ChipArray>> {
        let lists = state.into_iter().zip(add).map(|(s, a)| ChipArguments {
            arguments: vec![Donated(s), Borrowed(a)],
        });
        self.device.execute(&self.program, lists.collect())
    }

    fn numbers(&mut self, a: &ChipArray) -> Vec<i32> {
        let (reading, event) = self.device.read(a).expect("begins");
        assert_eq!(self.device.wait(&event, LONG), Ok(Waited::Done));
        let all = self.device.bytes(reading).expect("read");
        all.chunks(4)
            .map(|c| i32::from_le_bytes(c.try_into().expect("four")))
            .collect()
    }
}

/// The one array of each chip.
fn first(done: Done) -> (Vec<ChipArray>, RunningEvent) {
    let own = done.outputs.into_iter().map(|mut c| c.arrays.remove(0));
    (own.collect(), done.done)
}

fn refused<T: std::fmt::Debug>(r: Result<T, ExecuteError<ChipArray>>) -> (String, usize) {
    match r {
        Err(ExecuteError::Refused { why, donated }) => {
            (why.message(), donated.iter().map(|c| c.arrays.len()).sum())
        }
        other => panic!("no refusal: {other:?}"),
    }
}

#[test]
fn two_steps_are_in_flight_on_1_4_and_8_chips() {
    for chips in [1, 4, 8] {
        let mut b = bench(chips, Pace::Polls(2));
        let state = b.arrays(|c| [c as f64, 100.0]);
        let add = b.arrays(|c| [1.0, c as f64]);
        let (state, one) = first(b.step(state, &add).expect("begins"));
        // The second takes what the first has not made yet.
        let (state, two) = first(b.step(state, &add).expect("begins"));
        let (reading, read) = b.device.read(&state[chips - 1]).expect("begins");
        assert_eq!(b.device.ready(&one), Ok(false));
        assert_eq!(b.device.ready(&two), Ok(false));
        assert_eq!(b.device.ready(&one), Ok(true), "asked for twice");
        assert_eq!(b.device.ready(&two), Ok(false));
        assert_eq!(b.device.wait(&read, LONG), Ok(Waited::Done));
        assert_eq!(
            b.device.ready(&two),
            Ok(true),
            "it began before the read-back"
        );
        let got = b.device.bytes(reading).expect("read");
        let n = chips as i32;
        let want = [n - 1 + 2 * n, 100 + n * (n - 1)];
        let want: Vec<u8> = want.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(got, want);
        let report = b.hand.report();
        assert_eq!((report.executions, report.in_flight), (2, 3));

        // One array and the program are left behind.
        for a in state.into_iter().chain(add).skip(1) {
            b.device.free(a).expect("freed");
        }
        b.device.close().expect("closed");
        let report = b.hand.report();
        assert_eq!(
            (report.closed, report.arrays_left, report.programs_left),
            (true, 1, 1)
        );
    }
}

#[test]
fn nothing_is_seen_before_the_test_says_that_it_is_over() {
    let mut b = bench(1, Pace::Told);
    let (state, add) = (b.arrays(|_| [1.0, 2.0]), b.arrays(|_| [3.0, 4.0]));
    let (state, done) = first(b.step(state, &add).expect("begins"));
    let (reading, read) = b.device.read(&state[0]).expect("begins");
    let (early, _) = b.device.read(&state[0]).expect("begins");
    assert_eq!(b.device.wait(&done, SHORT), Ok(Waited::Late));
    assert_eq!(b.device.ready(&done), Ok(false));
    let said = b.device.bytes(early).expect_err("too early");
    assert!(
        said.message().contains("before their read-back was over"),
        "{said}"
    );
    assert_eq!(b.hand.end(1), 1);
    assert_eq!(b.device.ready(&done), Ok(true));
    assert_eq!(b.device.ready(&read), Ok(false));
    // Another thread says so while the caller waits.
    let hand = b.hand.clone();
    let other = std::thread::spawn(move || {
        std::thread::sleep(SHORT);
        hand.end(5)
    });
    assert_eq!(b.device.wait(&read, LONG), Ok(Waited::Done));
    assert_eq!(other.join().expect("ended"), 2);
    assert_eq!(
        b.device.bytes(reading).expect("read"),
        [4, 0, 0, 0, 6, 0, 0, 0]
    );
}

/// The chips do so: a read-back that was begun gives the old bytes, whatever becomes of the array.
#[test]
fn an_array_may_go_while_it_is_read() {
    let mut b = bench(1, Pace::Polls(3));
    let (state, add) = (b.arrays(|_| [1.0, 2.0]), b.arrays(|_| [3.0, 4.0]));
    let (of_state, one) = b.device.read(&state[0]).expect("begins");
    let (of_add, two) = b.device.read(&add[0]).expect("begins");
    let (_, done) = first(b.step(state, &add).expect("begins"));
    assert_eq!(b.device.wait(&done, LONG), Ok(Waited::Done));
    let (again, three) = b.device.read(&add[0]).expect("begins");
    b.device
        .free(add.into_iter().next().expect("one"))
        .expect("freed");
    for (event, reading, want) in [
        (one, of_state, [1, 2]),
        (two, of_add, [3, 4]),
        (three, again, [3, 4]),
    ] {
        assert_eq!(b.device.wait(&event, LONG), Ok(Waited::Done));
        let got = b.device.bytes(reading).expect("read");
        assert_eq!((got[0], got[4]), (want[0], want[1]));
    }
}

#[test]
fn what_the_library_would_take_in_silence_is_refused() {
    let mut b = bench(2, Pace::Polls(1));
    let (state, add) = (b.arrays(|_| [0.0; 2]), b.arrays(|_| [0.0; 2]));
    // The same bytes as another type.
    let floats = of(Element::F32, &[2]);
    let floats: Vec<_> = (0..2)
        .map(|c| {
            b.device
                .to_device(c, bytes(&floats, &[0.0; 2]), &floats)
                .expect("sent")
                .0
        })
        .collect();
    let (why, back) = refused(b.step(state, &floats));
    assert!(why.contains("argument 1 of chip 0 is"), "{why}");
    assert_eq!(back, 2, "what was given for good comes back");

    let mut other = bench(2, Pace::Polls(1));
    let state = b.arrays(|_| [0.0; 2]);
    let foreign = other.arrays(|_| [0.0; 2]);
    let (why, _) = refused(b.step(state, &foreign));
    assert!(why.contains("of another device"), "{why}");

    let mut state = b.arrays(|_| [0.0; 2]);
    state.reverse();
    let (why, _) = refused(b.step(state, &add));
    assert!(why.contains("argument 0 of chip 0 lies on chip 1"), "{why}");

    let state = b.arrays(|_| [0.0; 2]);
    let short = state
        .into_iter()
        .map(|s| ChipArguments {
            arguments: vec![Donated(s)],
        })
        .collect();
    let (why, back) = refused(b.device.execute(&b.program, short));
    assert!(
        why.contains("was given 1 arguments, and the program takes 2"),
        "{why}"
    );
    assert_eq!(back, 2);

    let state = b.arrays(|_| [0.0; 2]);
    let lists = state.into_iter().zip(&add).map(|(s, a)| ChipArguments {
        arguments: vec![Donated(s), Borrowed(a)],
    });
    let (why, _) = refused(b.device.execute(&other.program, lists.collect()));
    assert!(why.contains("not loaded on this device"), "{why}");

    let (_, done) = other.device.read(&foreign[0]).expect("begins");
    assert!(b
        .device
        .ready(&done)
        .is_err_and(|e| e.message().contains("another device")));
    let no = |r: Result<(ChipArray, RunningEvent), _>| {
        r.map(|_| ())
            .map_err(|e: coral_backend_compiled_driver::refusal::CopyNotDone| e.why().message())
    };
    let sent = no(b.device.to_device(2, bytes(&ints(2), &[0.0; 2]), &ints(2)));
    assert!(sent.is_err_and(|e| e.contains("no chip 2")));
    let sent = no(b.device.to_device(0, bytes(&ints(2), &[0.0; 2]), &ints(3)));
    assert!(sent.is_err_and(|e| e.contains("8 bytes are no")));
    let sent = no(b
        .device
        .to_device(0, vec![2u8].into(), &of(Element::Bool, &[1])));
    assert!(sent.is_err_and(|e| e.contains("neither 0 nor 1")));

    // In flight: the state that the step makes, and the one that it reads.
    let state = b.arrays(|_| [0.0; 2]);
    let (state, done) = first(b.step(state, &add).expect("begins"));
    for a in state.into_iter().take(1).chain(add) {
        let said = b.device.free(a).expect_err("in use");
        assert!(
            said.message()
                .contains("an execution that was begun uses it"),
            "{said}"
        );
    }
    assert_eq!(b.device.wait(&done, LONG), Ok(Waited::Done));
}

#[test]
fn a_program_is_what_its_maker_says() {
    let (mut device, _) = Simulated::open(Opening::chips(2)).expect("opens");
    let right = step(2);
    let mut no = |p: &CompiledProgram| device.load(p).map(|_| ()).expect_err("a refusal").message();
    let mut damaged = right.clone();
    damaged.bytes[40] ^= 1;
    assert!(no(&damaged).contains("another SHA-256"));
    let mut lent = right.clone();
    lent.signature.inputs[0].donated = false;
    assert!(no(&lent).contains("argument 0 of the program is"));
    let mut wide = right.clone();
    wide.signature.outputs[0] = of(Element::F32, &[2]);
    assert!(no(&wide).contains("result 0 of the program is"));
    let mut fewer = right.clone();
    fewer.signature.inputs.pop();
    assert!(no(&fewer).contains("another number of arrays"));
    assert!(no(&step(4)).contains("runs on 4 chips, and the device has 2"));
    let t = ints(2);
    let call = format!(
        "  %v0 = \"func.call\"(%arg0) <{{callee = @other_v1}}> : ({0}) -> {0}",
        written(&t)
    );
    let function = format!("func.func private @other_v1(%x: {0}) -> {0} {{\n  // a comment with one }} and one \"\n  %y = stablehlo.custom_call @f(%x) {{a = \"}}\"}} : ({0}) -> {0}\n  return %y : {0}\n}}\n", written(&t));
    let text = module(2, &[(t.clone(), None)], &call, &[("%v0", t)], &function);
    assert!(no(&compiled(&text)).contains("no kernel stands for the function `other_v1`"));
    let program = device.load(&right).expect("the right one");
    device.unload(program).expect("unloaded");
}

#[test]
fn each_planted_fault_is_met_by_its_name() {
    use DeviceFault::{Failed, Hang, Late, Refuse, Uncertain};
    let mut b = bench(2, Pace::Polls(0));
    let add = b.arrays(|_| [1.0, 1.0]);
    let state = b.arrays(|_| [0.0, 0.0]);

    // The second execution from now is refused, and gives everything back.
    b.hand.plant(DriverCall::Execute, 1, Refuse).expect("fits");
    let (state, _) = first(b.step(state, &add).expect("begins"));
    let Err(ExecuteError::Refused { why, donated }) = b.step(state, &add) else {
        panic!("no refusal")
    };
    assert!(
        why.message().contains("planted refusal of Execute"),
        "{why}"
    );
    let state: Vec<ChipArray> = donated.into_iter().flat_map(|c| c.arrays).collect();

    // Late: the first wait gives up, the next does not, and the numbers are right.
    b.hand.plant(DriverCall::Execute, 0, Late).expect("fits");
    let (state, done) = first(b.step(state, &add).expect("begins"));
    assert_eq!(b.device.ready(&done), Ok(false));
    assert_eq!(b.device.wait(&done, SHORT), Ok(Waited::Late));
    assert_eq!(b.device.wait(&done, SHORT), Ok(Waited::Done));
    assert_eq!(b.numbers(&state[1]), [4, 4]);

    // Failed: the event says so, and so does whatever uses its results.
    b.hand.plant(DriverCall::Execute, 0, Failed).expect("fits");
    let (state, done) = first(b.step(state, &add).expect("begins"));
    let said = b.device.wait(&done, LONG).expect_err("failed");
    assert!(said.message().contains("a planted failure"), "{said}");
    let (_, read) = b.device.read(&state[0]).expect("begins");
    let said = b.device.wait(&read, LONG).expect_err("failed");
    assert!(
        said.message()
            .contains("from an execution or a copy that failed"),
        "{said}"
    );
    let (_, next) = first(b.step(state, &add).expect("begins"));
    assert!(b.device.wait(&next, LONG).is_err());

    b.hand.plant(DriverCall::Read, 0, Refuse).expect("fits");
    assert!(b.device.read(&add[0]).is_err());
    b.hand.plant(DriverCall::ToDevice, 0, Refuse).expect("fits");
    assert!(b
        .device
        .to_device(0, bytes(&ints(2), &[0.0; 2]), &ints(2))
        .is_err());

    // Uncertain: only the close is left.
    b.hand
        .plant(DriverCall::Execute, 0, Uncertain)
        .expect("fits");
    let state = b.arrays(|_| [0.0, 0.0]);
    assert!(matches!(
        b.step(state, &add),
        Err(ExecuteError::Uncertain(_))
    ));
    assert!(b
        .device
        .read(&add[0])
        .is_err_and(|e| e.why().message().contains("can only be closed")));
    b.device.close().expect("closed");

    let mut b = bench(1, Pace::Polls(0));
    b.hand.plant(DriverCall::Execute, 0, Hang).expect("fits");
    let (state, add) = (b.arrays(|_| [0.0; 2]), b.arrays(|_| [0.0; 2]));
    let (_, done) = first(b.step(state, &add).expect("begins"));
    for _ in 0..3 {
        assert_eq!(b.device.wait(&done, SHORT), Ok(Waited::Late));
    }
    assert!(b
        .device
        .close()
        .is_err_and(|e| e.message().contains("do not end")));
    assert!(!b.hand.report().closed);

    let hand = bench(1, Pace::Told).hand;
    assert!(hand.plant(DriverCall::Free, 0, Hang).is_err());
    assert!(hand.plant(DriverCall::Read, 0, Uncertain).is_err());
    assert!(hand.plant(DriverCall::ToDevice, 0, Uncertain).is_err());
}

/// A bench whose copies to the chips end as `copies` says.
fn copying(chips: usize, copies: Pace) -> Bench {
    let opening = Opening {
        pace: Pace::Polls(0),
        copies,
        ..Opening::chips(chips)
    };
    let (mut device, hand) = Simulated::open(opening).expect("opens");
    let program = device.load(&step(chips)).expect("loads");
    Bench {
        device,
        hand,
        program,
    }
}

impl Bench {
    fn send(&mut self, chip: usize, n: u64) -> Result<(ChipArray, RunningEvent), (i32, String)> {
        let of = ints(n);
        let zeros = vec![0; 4 * n as usize];
        let sent = self.device.to_device(chip, zeros.into(), &of);
        sent.map_err(|e| (e.why().code, e.why().message()))
    }
}

/// The array may be used at once, and what uses it ends behind its copy.
#[test]
fn a_copy_ends_when_the_test_says_so_and_the_step_that_takes_it_after() {
    let mut b = copying(1, Pace::Told);
    let (state, one) = b.send(0, 2).expect("sent");
    let (add, two) = b.send(0, 2).expect("sent");
    let (made, done) = first(b.step(vec![state], &[add]).expect("begins"));
    assert_eq!(b.device.wait(&done, SHORT), Ok(Waited::Late));
    assert_eq!(b.device.ready(&one), Ok(false));
    assert_eq!((b.hand.copies_running(), b.hand.end_copies(1)), (2, 1));
    assert_eq!(b.device.ready(&one), Ok(true));
    assert_eq!(b.device.ready(&two), Ok(false));
    assert_eq!(
        b.device.ready(&done),
        Ok(false),
        "its other argument still comes"
    );
    assert_eq!(b.hand.end_copies(5), 1);
    assert_eq!(b.device.wait(&done, SHORT), Ok(Waited::Done));
    assert_eq!(b.numbers(&made[0]), [0, 0]);
}

#[test]
fn a_copy_ends_after_so_many_asks_also_of_the_step_that_takes_it() {
    let mut b = copying(1, Pace::Polls(2));
    let (state, arrival) = b.send(0, 2).expect("sent");
    for over in [false, false, true, true] {
        assert_eq!(b.device.ready(&arrival), Ok(over));
    }
    // Nobody asks for this one but by the step.
    let (add, _) = b.send(0, 2).expect("sent");
    let (_, done) = first(b.step(vec![state], &[add]).expect("begins"));
    for over in [false, false, true] {
        assert_eq!(b.device.ready(&done), Ok(over));
    }
    b.device.close().expect("closed");
}

#[test]
fn a_chip_without_room_says_so_at_the_call_or_by_the_arrival() {
    let words = "no memory on chip 1 for an array of 12 bytes";
    let mut b = copying(2, Pace::Polls(0));
    b.hand.no_room(1, 8, NoRoom::AtTheCall);
    assert_eq!(b.send(1, 3).map(|_| ()), Err((8, words.into())));
    // Another chip, and an array that is no larger, are not concerned.
    for (chip, n) in [(0, 3), (1, 2)] {
        let (_, arrival) = b.send(chip, n).expect("room");
        assert_eq!(b.device.wait(&arrival, SHORT), Ok(Waited::Done));
    }
    b.hand.room();
    b.send(1, 3).expect("room again");

    b.hand.no_room(1, 4, NoRoom::ByTheArrival);
    let (state, arrival) = b.send(1, 2).expect("the call goes well");
    let said = b.device.wait(&arrival, SHORT).expect_err("no room");
    assert_eq!(said.code, 8);
    assert!(said
        .message()
        .contains("no memory on chip 1 for an array of 8 bytes"));
    // What takes the array fails, and a read-back of it too.
    let (_, read) = b.device.read(&state).expect("begins");
    assert!(b.device.wait(&read, SHORT).is_err());
    b.hand.room();
    let add = b.arrays(|_| [0.0; 2]);
    let (other, _) = b.send(0, 2).expect("room");
    let (_, done) = first(b.step(vec![other, state], &add).expect("begins"));
    let said = b
        .device
        .wait(&done, SHORT)
        .expect_err("an argument is lost");
    assert!(said.message().contains("or a copy that failed"), "{said}");
}

#[test]
fn a_copy_that_runs_keeps_its_array_and_the_device() {
    let mut b = copying(1, Pace::Told);
    // Its event is dropped, which ends nothing.
    let (array, _) = b.send(0, 2).expect("sent");
    let said = b.device.free(array).expect_err("its copy runs");
    assert!(said.message().contains("while its copy to the chip runs"));
    let hand = b.hand.clone();
    let said = b.device.close().expect_err("its copy runs");
    assert!(
        said.message().contains("1 copies to the chips do not end"),
        "{said}"
    );
    assert!(!hand.report().closed);

    let mut b = copying(1, Pace::Told);
    let (array, _) = b.send(0, 2).expect("sent");
    b.hand.end_copies(1);
    b.device.free(array).expect("it has arrived");
    b.device.close().expect("closed");
}

#[test]
fn a_copy_meets_each_planted_fault() {
    use DeviceFault::{Failed, Hang, Late};
    let mut b = copying(1, Pace::Polls(0));
    b.hand.plant(DriverCall::ToDevice, 1, Late).expect("fits");
    b.hand.plant(DriverCall::ToDevice, 2, Failed).expect("fits");
    b.hand.plant(DriverCall::ToDevice, 3, Hang).expect("fits");
    let sent: Vec<_> = (0..4).map(|_| b.send(0, 2).expect("sent").1).collect();
    assert_eq!(b.device.wait(&sent[0], SHORT), Ok(Waited::Done));
    assert_eq!(b.device.wait(&sent[1], SHORT), Ok(Waited::Late));
    assert_eq!(b.device.wait(&sent[1], SHORT), Ok(Waited::Done));
    let said = b.device.wait(&sent[2], SHORT).expect_err("failed");
    assert!(said.message().contains("a planted failure"));
    for _ in 0..2 {
        assert_eq!(b.device.wait(&sent[3], SHORT), Ok(Waited::Late));
    }
    assert!(b.device.close().is_err());
}

/// The chips do so: in an array of `bf16` that comes back in place, numbers that nobody wrote
/// change. The same bits as whole numbers stay.
#[test]
fn a_float_array_in_place_loses_bits_and_an_integer_one_does_not() {
    let (mut device, _) = Simulated::open(Opening::chips(1)).expect("opens");
    // Below the least normal number, the same with a sign, no number, no number with a sign, -0, 1,
    // infinity.
    let given: Vec<u8> = [0x0001u16, 0x8001, 0x7F81, 0xFF81, 0x8000, 0x3F80, 0x7F80]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let mut through = |e: Element| -> Vec<u16> {
        let t = of(e, &[7]);
        let text = module(1, &[(t.clone(), Some(0))], "", &[("%arg0", t.clone())], "");
        let program = device.load(&compiled(&text)).expect("loads");
        let (x, _) = device.to_device(0, given.clone().into(), &t).expect("sent");
        let one = vec![ChipArguments {
            arguments: vec![Donated(x)],
        }];
        let (made, _) = first(device.execute(&program, one).expect("begins"));
        let (reading, event) = device.read(&made[0]).expect("begins");
        assert_eq!(device.wait(&event, LONG), Ok(Waited::Done));
        let all = device.bytes(reading).expect("read");
        all.chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    };
    assert_eq!(
        through(Element::Bf16),
        [0, 0x8000, 0x7FC0, 0xFFC0, 0x8000, 0x3F80, 0x7F80]
    );
    assert_eq!(
        through(Element::U16),
        [0x0001, 0x8001, 0x7F81, 0xFF81, 0x8000, 0x3F80, 0x7F80]
    );
}

/// A store of 3 pages of 2 numbers. The step's row is the sum of the two pages that it names, where
/// its mask holds; it goes to a page and to the host.
fn on_pages() -> CompiledProgram {
    let gather = "<{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>, indices_are_sorted = false}>";
    let scatter = "<{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({\n  ^bb0(%a: tensor<i32>, %b: tensor<i32>):\n    \"stablehlo.return\"(%b) : (tensor<i32>) -> ()\n  })";
    let two = "tensor<2x2xi32>";
    let body = format!(
        "  %v0 = \"stablehlo.gather\"(%arg0, %arg1) {gather} : (tensor<3x2xi32>, tensor<2xi32>) -> {two}
  %v1 = \"stablehlo.constant\"() <{{value = dense<0> : {two}}}> : () -> {two}
  %v2 = \"stablehlo.select\"(%arg2, %v0, %v1) : (tensor<2x2xi1>, {two}, {two}) -> {two}
  %i3 = \"stablehlo.constant\"() <{{value = dense<0> : tensor<i32>}}> : () -> tensor<i32>
  %v3 = \"stablehlo.reduce\"(%v2, %i3) <{{dimensions = array<i64: 0>}}> ({{\n  ^bb0(%a: tensor<i32>, %b: tensor<i32>):\n    %c = \"stablehlo.add\"(%a, %b) : (tensor<i32>, tensor<i32>) -> tensor<i32>\n    \"stablehlo.return\"(%c) : (tensor<i32>) -> ()\n  }}) : ({two}, tensor<i32>) -> tensor<2xi32>
  %v4 = \"stablehlo.reshape\"(%v3) : (tensor<2xi32>) -> tensor<1x2xi32>
  %v5 = \"stablehlo.scatter\"(%arg0, %arg3, %v4) {scatter} : (tensor<3x2xi32>, tensor<1xi32>, tensor<1x2xi32>) -> tensor<3x2xi32>"
    );
    let inputs = [
        (of(Element::I32, &[3, 2]), Some(0)),
        (ints(2), None),
        (of(Element::Bool, &[2, 2]), None),
        (ints(1), None),
    ];
    let outputs = [("%v5", of(Element::I32, &[3, 2])), ("%v3", ints(2))];
    compiled(&module(1, &inputs, &body, &outputs, ""))
}

#[test]
fn a_live_row_that_depends_on_the_first_entry_of_such_a_store_is_a_fault_by_name() {
    let pool = of(Element::I32, &[3, 2]);
    // The pages read, whether the second is masked out, the page written; whether the step fails,
    // and what the host gets of the row.
    let open = OPEN as i32;
    let cases = [
        ([1, 2], true, 2, false, [3, 4]),
        ([1, 0], true, 2, false, [3, 4]),
        ([1, 0], false, 2, true, [0, 0]),
        // A row of padding: it reads and writes the first one, and only the host sees what it made.
        ([0, 0], false, 0, false, [open, open]),
    ];
    for (read, masked, write, fails, row) in cases {
        for is_store in [true, false] {
            let opening = Opening {
                stores: if is_store { vec![pool.clone()] } else { vec![] },
                ..Opening::chips(1)
            };
            let (mut device, hand) = Simulated::open(opening).expect("opens");
            let program = device.load(&on_pages()).expect("loads");
            let second = if masked { 0.0 } else { 1.0 };
            let mut put =
                |t: &ArrayType, x: &[f64]| device.to_device(0, bytes(t, x), t).expect("sent").0;
            let kept = put(&pool, &[9.0, 9.0, 3.0, 4.0, 5.0, 6.0]);
            let pages = put(&ints(2), &read.map(f64::from));
            let mask = put(&of(Element::Bool, &[2, 2]), &[1.0, 1.0, second, second]);
            let at = put(&ints(1), &[f64::from(write)]);
            let arguments = vec![
                Donated(kept),
                Borrowed(&pages),
                Borrowed(&mask),
                Borrowed(&at),
            ];
            let done = device
                .execute(&program, vec![ChipArguments { arguments }])
                .expect("begins");
            let end = device.wait(&done.done, LONG);
            if !is_store {
                assert_eq!(end, Ok(Waited::Done), "without the rule nothing is asked");
                continue;
            }
            if fails {
                let said = end.expect_err("the rule").message();
                assert!(
                    said.contains("depends on the first entry of a store, which belongs to nobody"),
                    "{said}"
                );
                assert!(said.contains("in entry 2"), "{said}");
                continue;
            }
            assert_eq!(end, Ok(Waited::Done), "{read:?}");
            let (reading, event) = device.read(&done.outputs[0].arrays[1]).expect("begins");
            assert_eq!(device.wait(&event, LONG), Ok(Waited::Done));
            let want: Vec<u8> = row.iter().flat_map(|x: &i32| x.to_le_bytes()).collect();
            assert_eq!(device.bytes(reading).expect("read"), want);
            assert_eq!(
                hand.report().open_numbers_read,
                if row[0] == open { 2 } else { 0 }
            );
        }
    }
}

/// The text of a step that is one call of the pinned kernel `name`, with these operands. Nobody
/// reads the kernel's body.
fn calls(name: &str, takes: &[&ArrayType], gives: &[&ArrayType]) -> String {
    let types = list(takes.iter().map(|t| written(t)));
    let results = list(gives.iter().map(|t| written(t)));
    let (made, given) = if gives.len() == 1 {
        ("%v0".to_string(), results.clone())
    } else {
        (format!("%v0:{}", gives.len()), format!("({results})"))
    };
    let arguments = list((0..takes.len()).map(|i| format!("%arg{i}")));
    let named = takes.iter().enumerate();
    let named = list(named.map(|(i, t)| format!("%a{i}: {}", written(t))));
    let body = format!(
        "  {made} = \"func.call\"({arguments}) <{{callee = @{name}}}> : ({types}) -> {given}"
    );
    let function = format!("func.func private @{name}({named}) -> {given} {{\n  %0 = stablehlo.custom_call @kernel(%a0) {{backend_config = \"a \\\" }} b\"}} : ({types}) -> {given}\n  return %0 : {results}\n}}\n");
    let inputs: Vec<_> = takes.iter().map(|t| ((*t).clone(), None)).collect();
    let names: Vec<String> = (0..gives.len())
        .map(|k| {
            if gives.len() == 1 {
                "%v0".into()
            } else {
                format!("%v0#{k}")
            }
        })
        .collect();
    let outputs: Vec<_> = names
        .iter()
        .map(String::as_str)
        .zip(gives.iter().map(|t| (*t).clone()))
        .collect();
    module(1, &inputs, &body, &outputs, &function)
}

/// A pinned kernel, called through the device: its fault is the execution's.
#[test]
fn a_pinned_kernel_runs_and_its_fault_ends_the_step() {
    let (q, pool) = (
        of(Element::Bf16, &[1, 1, 1]),
        of(Element::U16, &[2, 2, 1, 2, 1]),
    );
    let (pages, lens, starts) = (of(Element::I32, &[1, 1]), ints(1), ints(2));
    let takes = [&q, &pool, &pages, &lens, &starts];
    let program = compiled(&calls("attend_paged_read_h1g1d1_v5e", &takes, &[&q]));
    // Page 1 holds the key 2 and the value 3 at its first position, as bits.
    let kept = [
        0.0,
        0.0,
        0.0,
        0.0,
        f64::from(0x4000),
        f64::from(0x4040),
        0.0,
        0.0,
    ];
    for (page, fault) in [(1.0, false), (2.0, true)] {
        let (mut device, _) = Simulated::open(Opening::chips(1)).expect("opens");
        let program = device.load(&program).expect("loads");
        let numbers = [
            vec![1.0],
            kept.to_vec(),
            vec![page],
            vec![1.0],
            vec![0.0, 1.0],
        ];
        let mut put =
            |t: &ArrayType, x: &[f64]| device.to_device(0, bytes(t, x), t).expect("sent").0;
        let arrays: Vec<_> = takes.iter().zip(&numbers).map(|(t, x)| put(t, x)).collect();
        let arguments = arrays.iter().map(Borrowed).collect();
        let done = device
            .execute(&program, vec![ChipArguments { arguments }])
            .expect("begins");
        let end = device.wait(&done.done, LONG);
        if fault {
            assert!(end.is_err_and(|e| e
                .message()
                .contains("request 0 has a page that the pool lacks")));
            continue;
        }
        assert_eq!(end, Ok(Waited::Done));
        let (reading, event) = device.read(&done.outputs[0].arrays[0]).expect("begins");
        assert_eq!(device.wait(&event, LONG), Ok(Waited::Done));
        assert_eq!(
            device.bytes(reading).expect("read"),
            [0x40, 0x40],
            "3, the one value it can draw"
        );
    }
}

/// A call that stores and attends at once has a function of its own. Its name begins as that of the
/// one that only reads, and neither stands in for the other: with the other's arrays none runs.
#[test]
fn a_text_with_the_kernel_that_stores_and_attends_is_loaded_by_its_name() {
    let (q, pool) = (
        of(Element::Bf16, &[1, 1, 1]),
        of(Element::U16, &[2, 2, 1, 2, 1]),
    );
    let (pages, lens, starts) = (of(Element::I32, &[1, 1]), ints(1), ints(2));
    let takes = [&q, &q, &q, &pool, &pages, &lens, &starts];
    let (mut device, _) = Simulated::open(Opening::chips(1)).expect("opens");
    for name in ["attend_paged", "attend_paged_h1g1d1_v5e"] {
        let program = compiled(&calls(name, &takes, &[&q, &pool]));
        device
            .load(&program)
            .map(|_| ())
            .expect("a kernel of its own");
    }
    let program = compiled(&calls("attend_pages", &takes, &[&q, &pool]));
    let said = device.load(&program).map(|_| ()).expect_err("a refusal");
    let why = "no kernel stands for the function `attend_pages`";
    assert!(said.message().contains(why), "{said}");
}
