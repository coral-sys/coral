//! The weights go to the chips before the first launch.
use super::*;
use coral_backend_compiled_driver::arrays::{ArrayType, Element};
use std::time::Instant;

const LONG_LEN: usize = LONG_BYTES as usize;

/// A session after its start: `texts` are the launches that it packed, each of a weight and a
/// result, and the weight came in two uploads. Nobody waited yet.
fn uploaded(texts: &[[u8; 32]]) -> (Session, [u64; 2], CompiledTicket) {
    let mut s = Session::new();
    let at = [s.alloc(LONG_BYTES), s.alloc(LONG_BYTES)];
    for text in texts {
        s.pack(&[launch_of(*text, &at)]).expect("it is packed");
    }
    s.upload(at[0], &[3; 100]).expect("a piece");
    assert_eq!(s.control.calls(), [""; 0], "it is not whole yet");
    let last = s.upload(at[0] + 100, &vec![3; LONG_LEN - 100]);
    (s, at, last.expect("the rest"))
}

/// A weight of `value` for `text`, packed and then uploaded. Gives its range and its result's, and
/// the answer.
fn weight(s: &mut Session, text: [u8; 32], value: u8) -> ([u64; 2], Result<CompiledTicket, Fault>) {
    let at = [s.alloc(LONG_BYTES), s.alloc(LONG_BYTES)];
    s.pack(&[launch_of(text, &at)]).expect("it is packed");
    let gave = s.upload(at[0], &vec![value; LONG_LEN]);
    (at, gave)
}

/// Whether the host has the bytes of the long range at `at`, whatever they are.
fn the_host_has_some(s: &mut Session, at: u64) -> bool {
    let there = s.device.memory.read(s.device.story.ask(), at, LONG_BYTES);
    matches!(there, Ok(ReadPlan::Bytes(_)))
}

/// The bytes of each array that was sent since the last time.
fn sends(control: &Control) -> Vec<u64> {
    let calls = control.calls();
    let all = calls.iter().filter_map(|call| call.strip_prefix("send "));
    all.map(|bytes| bytes.parse().expect("a number")).collect()
}

/// **Every later call is refused by `words`**, whichever it is: the first one, and then each of the
/// others.
fn all_refused(mut s: Session, at: [u64; 2], ticket: &CompiledTicket, words: &[&str]) {
    let has = |fault: Fault| {
        let said = format!("{fault:?}");
        for word in words {
            assert!(said.contains(word), "{word}: {said}");
        }
    };
    has(s.upload(at[0], &[1]).err().expect("another upload"));
    has(s.launch(LONG, &at).err().expect("a launch"));
    has(s.device.host_wait(ticket).expect_err("a wait"));
    has(s.device.host_query(ticket).expect_err("a question"));
    has(s.read_ticket(at[0], 1).err().expect("a read-back"));
    assert!(s.device.drain().is_err());
    assert_eq!(s.control.shared().told, [], "the start has failed");
    s.device.abandon();
}

/// **The first launch sends no long array, and the host's bytes are gone before it.** The operator
/// is told what was sent, once.
#[test]
fn a_long_weight_is_on_every_chip_after_the_first_wait() {
    let (mut s, at, last) = uploaded(&[LONG]);
    assert_eq!(sends(&s.control), [LONG_BYTES; 2], "one for each chip");
    assert!(the_host_has(&mut s, at[0], 3), "nobody saw them come");
    assert_eq!(s.control.shared().told, []);
    assert!(s.device.host_wait(&last).is_ok());
    assert!(!the_host_has(&mut s, at[0], 3), "the chips have it alone");
    let right = EarlyWeights {
        arrays: 2,
        bytes: 2 * LONG_BYTES,
        on_host: 0,
        stayed: vec![],
    };
    assert_eq!(s.control.shared().told, std::slice::from_ref(&right));
    s.control.calls();
    s.launch(LONG, &at).expect("the first launch");
    assert_eq!(sends(&s.control), []);
    assert_eq!(s.read(at[1] + 9, 2), Ok(vec![4, 4]), "the right weight");
    // Nothing goes early any more, and it is told once.
    let later = s.upload(at[0], &vec![5; LONG_LEN]).expect("a weight");
    assert!(s.device.host_wait(&later).is_ok());
    assert_eq!(sends(&s.control), []);
    assert_eq!(s.control.shared().told, [right]);
}

/// **A chip is full at the third weight.** The third upload has done its own work and says yes.
/// Every call after it is refused with the array, the chip and the driver's own sentence. The host
/// has let go only what is on every chip.
#[test]
fn a_chip_that_is_full_at_the_third_weight_ends_the_start_at_the_next_call() {
    let mut s = Session::new();
    let mut all = Vec::new();
    for value in 1..=3 {
        if value == 3 {
            s.control.shared().full_at_the_library = Some(1);
        }
        let (at, gave) = weight(&mut s, LONG, value);
        all.push((at, value, gave.expect("the upload did its own work")));
    }
    let has: Vec<bool> = all
        .iter()
        .map(|w| the_host_has(&mut s, w.0[0], w.1))
        .collect();
    assert_eq!(
        has,
        [false, false, true],
        "the third upload saw the first two on both chips"
    );
    let array = format!("{LONG_BYTES} bytes on chip 1");
    let last = all.pop().expect("the third");
    all_refused(s, last.0, &last.2, &[&array, NO_MEMORY]);
}

/// **A copy fails on its way**, and the upload of the next weight sees it. That upload says yes,
/// and every call after it is refused with what did not come. The host has the bytes of each weight
/// that is not known to be on every chip.
#[test]
fn a_copy_that_fails_on_its_way_ends_the_start_at_the_call_after_the_one_that_sees_it() {
    let mut s = Session::new();
    let mut all = Vec::new();
    for value in 1..=5 {
        s.control.shared().copies_run = value == 4;
        if value == 5 {
            // The second chip's copy of the fourth weight.
            s.control.shared().copy_failed = Some(7);
        }
        let (at, gave) = weight(&mut s, LONG, value);
        all.push((at, value, gave.expect("the upload did its own work")));
        assert_eq!(s.device.ended.is_some(), value == 5, "seen by the fifth");
    }
    let has: Vec<bool> = all
        .iter()
        .map(|w| the_host_has(&mut s, w.0[0], w.1))
        .collect();
    assert_eq!(has, [false, false, false, true, true]);
    let array = format!("{LONG_BYTES} bytes on chip 1");
    let last = all.pop().expect("the fifth");
    all_refused(s, last.0, &last.2, &[&array, HALTED]);
}

/// One chip of two whose array is late, and one whose copy failed, seen by the wait: the start is
/// refused by the bytes and the chip, and the host has its bytes still, though the other chip's
/// copy ended well.
#[test]
fn a_weight_that_one_chip_does_not_get_refuses_the_start() {
    for (late, chip) in [(true, 0), (true, 1), (false, 0), (false, 1)] {
        let mut s = Session::new();
        s.control.shared().copies_run = true;
        let (at, gave) = weight(&mut s, LONG, 3);
        s.control.shared().copies_run = false;
        if late {
            s.control.shared().copy_late = Some(chip);
        } else {
            s.control.shared().copy_failed = Some(chip);
        }
        let last = gave.expect("a weight");
        let part = format!("{LONG_BYTES} bytes on chip {chip}");
        let said = format!(
            "{:?}",
            s.device.host_wait(&last).expect_err("no weight there")
        );
        assert!(said.contains(&part), "{said}");
        assert!(the_host_has(&mut s, at[0], 3), "{late}, {chip}");
        all_refused(s, at, &last, &[&part]);
    }
}

/// **A wrong guess costs time and never the session.** Two programs take one weight by two types:
/// it goes by both, the host keeps its bytes, and both launches are right, in either order and
/// again after the other one.
#[test]
fn a_weight_of_two_types_goes_twice_and_stays_on_the_host() {
    for order in [[LONG, WORDS], [WORDS, LONG]] {
        let (mut s, at, last) = uploaded(&order);
        assert!(s.device.host_wait(&last).is_ok());
        assert_eq!(sends(&s.control), [LONG_BYTES; 4]);
        assert!(the_host_has(&mut s, at[0], 3));
        let stays = StayedCopy {
            bytes: LONG_BYTES,
            why: words::STAYS_FOR_TWO_TYPES,
        };
        let right = EarlyWeights {
            arrays: 4,
            bytes: 4 * LONG_BYTES,
            on_host: LONG_BYTES,
            stayed: vec![stays],
        };
        assert_eq!(s.control.shared().told, [right]);
        for text in [order[0], order[1], order[0]] {
            let sent = s.launch(text, &at).expect("a launch");
            assert!(s.device.host_wait(&sent).is_ok());
            assert_eq!(sends(&s.control), []);
            assert_eq!(s.read(at[1], 2), Ok(vec![4, 4]));
            assert!(the_host_has(&mut s, at[0], 3), "the other type needs it");
        }
    }
}

/// A launch that takes only a part of a weight finds it, whatever another launch took before.
#[test]
fn a_weight_of_which_a_launch_takes_a_part_stays_on_the_host() {
    let (mut s, at, last) = uploaded(&[LONG]);
    let part = s.alloc(16);
    s.pack(&[launch_of(NEXT, &[at[0] + 256, part])])
        .expect("it is packed");
    assert!(s.device.host_wait(&last).is_ok());
    let why = s.control.shared().told[0].stayed[0].why;
    assert_eq!(why, words::STAYS_FOR_A_PART);
    let sent = s.launch(LONG, &at).expect("a launch");
    assert!(s.device.host_wait(&sent).is_ok());
    s.launch(NEXT, &[at[0] + 256, part]).expect("of a part");
    assert_eq!(s.both(part, 16), Ok(vec![4; 16]));
}

/// **An upload after the sending makes the array void**: the weight goes again, and a launch gets
/// the newer bytes.
#[test]
fn an_upload_into_a_weight_that_was_sent_early_is_what_the_launch_gets() {
    let (mut s, at, last) = uploaded(&[LONG, WORDS]);
    assert!(s.device.host_wait(&last).is_ok());
    s.control.calls();
    s.upload(at[0] + 5, &[7, 8]).expect("newer bytes");
    assert_eq!(sends(&s.control).len(), 4, "the weight goes again");
    for text in [LONG, WORDS] {
        s.launch(text, &at).expect("a launch");
        assert_eq!(s.read(at[1] + 4, 4), Ok(vec![4, 8, 9, 4]));
    }
    assert_eq!(sends(&s.control), []);
}

/// The limit is one array's. Here all of them together take twice as long as a call or a wait may.
#[test]
fn many_slow_copies_are_no_call_that_hangs() {
    let limit = Duration::from_millis(1000);
    let control = Control::default();
    let opener = opener_by(vec![long()], &control, limit, 2);
    let device = open(opener);
    let device = device.unwrap_or_else(|e| panic!("{:?}", e.file));
    let mut s = Session { device, control };
    s.control.shared().copy_takes = Duration::from_millis(200);
    let mut last = None;
    for value in 0..5 {
        last = Some(weight(&mut s, LONG, value).1.expect("a weight"));
    }
    let start = Instant::now();
    assert!(s.device.host_wait(&last.expect("a ticket")).is_ok());
    assert!(start.elapsed() >= limit * 2, "{:?}", start.elapsed());
    assert_eq!(s.control.shared().told[0].arrays, 10);
}

/// A piece of a weight is not sent, a drain sends nothing, and after the first launch a weight
/// waits for its own.
#[test]
fn nothing_goes_early_but_a_whole_weight_before_the_first_launch() {
    let mut s = Session::new();
    let at = [s.alloc(LONG_BYTES), s.alloc(LONG_BYTES)];
    s.pack(&[launch_of(LONG, &at)]).expect("packed");
    let half = s.upload(at[0], &vec![5; 1 << 20]).expect("a piece");
    assert!(matches!(s.device.drain(), Ok(Drained::Clean)));
    assert!(s.device.host_wait(&half).is_ok());
    assert_eq!(sends(&s.control), [], "it is not whole yet");
    let rest = vec![5; LONG_LEN - (1 << 20)];
    let rest = s.upload(at[0] + (1 << 20), &rest).expect("the rest");
    assert_eq!(sends(&s.control).len(), 2);
    assert!(matches!(s.device.drain(), Ok(Drained::Clean)));
    assert!(s.device.host_wait(&rest).is_ok());
    assert_eq!(sends(&s.control), []);

    s.launch(LONG, &at).expect("the first launch");
    let (_, late) = weight(&mut s, LONG, 6);
    assert!(s.device.host_wait(&late.expect("a weight")).is_ok());
    assert_eq!(sends(&s.control), []);
}

/// A short table that no launch names, a weight that none names, and one whose launch was packed
/// only after its bytes had come are not sent early. The long ones are named, with why each stayed.
#[test]
fn what_no_launch_named_when_its_bytes_came_is_not_sent() {
    let (mut s, _, last) = uploaded(&[]);
    let table = s.alloc(16);
    s.upload(table, &[1; 16]).expect("a table");
    let at = [s.alloc(LONG_BYTES), s.alloc(LONG_BYTES)];
    s.upload(at[0], &vec![3; LONG_LEN]).expect("a weight");
    s.pack(&[launch_of(LONG, &at)]).expect("packed too late");
    assert!(s.device.host_wait(&last).is_ok());
    assert_eq!(sends(&s.control), []);
    // The first weight came in two pieces, and the short one is no long copy.
    let stayed = |bytes, why| StayedCopy { bytes, why };
    let right = [
        stayed(LONG_BYTES - 100, words::STAYS_UNNAMED),
        stayed(LONG_BYTES, words::STAYS_UNTIL_TAKEN),
    ];
    assert_eq!(s.control.shared().told[0].stayed, right);
    s.launch(LONG, &at).expect("the first launch");
    assert_eq!(
        sends(&s.control),
        [LONG_BYTES; 2],
        "it goes with its launch"
    );
}

/// The order in which the pieces of a load's weights come.
#[derive(Clone, Copy)]
enum Pieces {
    /// All of one weight, then all of the next one.
    ByWeight,
    /// The first of every weight, then the second of every weight.
    InTurn,
}

/// Where the weights of a load lie.
#[derive(Clone, Copy)]
enum Lie {
    /// Each in an allocation of its own.
    Apart,
    /// End to end in one allocation, as the layers of a role in a stack.
    InOne,
}

/// A load of `n` long weights, each in `pieces` pieces with other bytes, on chips to which every
/// copy takes a while. `most` is what the host may hold. Gives the most that it held after an
/// upload, with what was on its way.
fn load(n: u64, most: u64, pieces: u64, order: Pieces, lie: Lie) -> u64 {
    let mut s = Session::new();
    s.device.memory.holds_at_most(most);
    s.control.shared().copy_takes = Duration::from_millis(1);
    let result = s.alloc(LONG_BYTES);
    let weights: Vec<u64> = match lie {
        Lie::Apart => (0..n).map(|_| s.alloc(LONG_BYTES)).collect(),
        Lie::InOne => {
            let first = s.alloc(n * LONG_BYTES);
            (0..n).map(|i| first + i * LONG_BYTES).collect()
        }
    };
    for at in &weights {
        s.pack(&[launch_of(LONG, &[*at, result])]).expect("packed");
    }
    let len = LONG_BYTES / pieces;
    assert_eq!(len * pieces, LONG_BYTES, "pieces of one length");
    let value = |weight: u64, piece: u64| (weight * pieces + piece) as u8;
    let mut uploads: Vec<_> = (0..n)
        .flat_map(|weight| (0..pieces).map(move |piece| (weight, piece)))
        .collect();
    if let Pieces::InTurn = order {
        uploads.sort_by_key(|(weight, piece)| (*piece, *weight));
    }
    let (mut held, mut last) = (0, None);
    for (weight, piece) in uploads {
        let at = weights[weight as usize] + piece * len;
        let bytes = vec![value(weight, piece); len as usize];
        last = Some(s.upload(at, &bytes).expect("a piece"));
        let there = s.device.memory.host_bytes() + s.control.shared().on_the_way();
        held = held.max(there);
    }
    assert!(s.device.host_wait(&last.expect("a ticket")).is_ok());
    assert_eq!(s.device.memory.host_bytes(), 0, "all have left the host");
    assert_eq!(s.control.shared().on_the_way(), 0);
    let told = std::mem::take(&mut s.control.shared().told);
    assert_eq!(
        (told[0].bytes, told[0].stayed.len()),
        (2 * n * LONG_BYTES, 0)
    );
    s.control.calls();
    for (weight, at) in (0..n).zip(&weights) {
        s.launch(LONG, &[*at, result]).expect("a launch");
        for piece in 0..pieces {
            // The program adds one to each byte: the piece's own, at its first and its last.
            let right = Ok(vec![value(weight, piece) + 1; 1]);
            assert_eq!(s.read(result + piece * len, 1), right);
            assert_eq!(s.read(result + (piece + 1) * len - 1, 1), right);
        }
    }
    assert_eq!(sends(&s.control), []);
    held
}

/// **The host holds no more than its bound, one weight more or less**, however many weights the
/// load has. Without a bound it holds all of them.
#[test]
fn a_load_holds_few_weights_at_a_time() {
    let most = 8 * LONG_BYTES;
    let held = load(12, most, 2, Pieces::ByWeight, Lie::Apart);
    assert!(held <= most + LONG_BYTES, "{held}");
    let held = load(12, u64::MAX, 2, Pieces::ByWeight, Lie::Apart);
    assert!(held >= 2 * 12 * LONG_BYTES, "control: {held}");
}

/// **Where one weight passes the bound alone**, as the weights of all layers in one array do, the
/// host holds the one on its way, twice, and the pieces of the next one. Control: if the pieces of
/// all weights come in turn, as in the order of the layers, it holds nearly the whole load.
#[test]
fn a_weight_over_the_bound_is_on_its_way_alone() {
    for lie in [Lie::Apart, Lie::InOne] {
        let held = load(6, LONG_BYTES, 4, Pieces::ByWeight, lie);
        assert!(held <= 3 * LONG_BYTES, "{held}");
        let held = load(6, LONG_BYTES, 4, Pieces::InTurn, lie);
        assert!(held > 4 * LONG_BYTES, "control: {held}");
    }
}

/// **What a start is told of the host's memory holds** (`HOST_HOLDS`): beside the bound and one
/// long weight the host holds just the short ones, and those stay when all have come.
#[test]
fn a_load_of_long_and_short_weights_holds_the_bound_and_all_the_short_ones() {
    const SHORT: u64 = 16;
    let (n, most) = (12, 8 * LONG_BYTES);
    let mut s = Session::new();
    s.device.memory.holds_at_most(most);
    s.control.shared().copy_takes = Duration::from_millis(1);
    let (long_result, short_result) = (s.alloc(LONG_BYTES), s.alloc(SHORT));
    let mut weights = Vec::new();
    for _ in 0..n {
        let (long, short) = (s.alloc(LONG_BYTES), s.alloc(SHORT));
        s.pack(&[launch_of(LONG, &[long, long_result])])
            .expect("packed");
        s.pack(&[launch_of(NEXT, &[short, short_result])])
            .expect("packed");
        weights.extend([(long, LONG_BYTES), (short, SHORT)]);
    }
    let (mut held, mut last) = (0, None);
    for (at, bytes) in weights {
        last = Some(s.upload(at, &vec![3; bytes as usize]).expect("a weight"));
        let there = s.device.memory.host_bytes() + s.control.shared().on_the_way();
        held = held.max(there);
    }
    // A short one is there twice while it is on its way.
    let short = 2 * n * SHORT;
    assert!(held <= most + LONG_BYTES + short, "{held}");
    assert!(s.device.host_wait(&last.expect("a ticket")).is_ok());
    assert_eq!(s.device.memory.host_bytes(), n * SHORT, "the short ones");
    let told = s.control.shared().told[0].clone();
    assert_eq!((told.on_host, told.stayed.len()), (n * SHORT, 0));
}

/// **A weight whose launch is packed only after its bytes came does not go early**, and no bound
/// counts it: the host holds all of them, and the operator is told of each.
#[test]
fn weights_whose_launches_are_packed_late_stay_and_are_told() {
    let mut s = Session::new();
    s.device.memory.holds_at_most(2 * LONG_BYTES);
    let result = s.alloc(LONG_BYTES);
    let mut last = None;
    for _ in 0..6 {
        let at = s.alloc(LONG_BYTES);
        last = Some(s.upload(at, &vec![3; LONG_LEN]).expect("a weight"));
        s.pack(&[launch_of(LONG, &[at, result])]).expect("packed");
    }
    assert!(s.device.host_wait(&last.expect("a ticket")).is_ok());
    assert_eq!(s.device.memory.host_bytes(), 6 * LONG_BYTES);
    let told = s.control.shared().told[0].clone();
    assert_eq!((told.arrays, told.on_host), (0, 6 * LONG_BYTES));
    let why: Vec<_> = told.stayed.iter().map(|copy| copy.why).collect();
    assert_eq!(why, [words::STAYS_UNTIL_TAKEN; 6]);
}

/// A part of a weight is written again while its copies are on their way: they are void, the weight
/// goes again, and the launch gets the newer bytes in the older ones' place.
#[test]
fn a_weight_that_is_written_again_on_its_way_is_right() {
    let mut s = Session::new();
    s.control.shared().copy_takes = Duration::from_millis(1);
    let (at, gave) = weight(&mut s, LONG, 3);
    gave.expect("a weight");
    assert_eq!(sends(&s.control).len(), 2, "it went at once");
    let last = s.upload(at[0] + 5, &[7, 8]).expect("newer bytes");
    assert_eq!(sends(&s.control).len(), 2, "it goes again");
    assert_eq!(s.device.memory.host_bytes(), LONG_BYTES, "none has come");
    assert!(s.device.host_wait(&last).is_ok());
    assert_eq!(s.device.memory.host_bytes(), 0);
    s.launch(LONG, &at).expect("a launch");
    assert_eq!(s.read(at[1] + 4, 4), Ok(vec![4, 8, 9, 4]));
    let end = LONG_BYTES - 2;
    assert_eq!(s.read(at[1] + end, 2), Ok(vec![4, 4]), "the rest is there");
}

/// A weight has left the host, and an upload writes a part of it, which no load does: the part is
/// covered, the device is asked for nothing, and the launch that wants the weight is refused by
/// name.
#[test]
fn an_upload_into_a_weight_that_left_the_host_covers_a_part() {
    let (mut s, at, last) = uploaded(&[LONG]);
    assert!(s.device.host_wait(&last).is_ok());
    assert_eq!(s.device.memory.host_bytes(), 0, "it has left the host");
    s.control.calls();
    s.upload(at[0], &[7; 16]).expect("a part");
    assert_eq!(s.control.calls(), [""; 0], "an upload asks nothing");
    no(s.launch(LONG, &at), words::SEVERAL_ARRAYS);
}

/// **A range that is written again before the first launch loses its own early array and nothing
/// else.** Three short tables went early; a part of the first one is new, so that one goes again,
/// and the launch sends none of them.
#[test]
fn a_table_that_is_written_again_loses_its_early_array_and_nothing_else() {
    let mut s = Session::new();
    let [a, b, c, out] = [16, 16, 16, 96].map(|long| s.alloc(long));
    s.pack(&[launch_of(TABLES, &[a, b, c, out])])
        .expect("packed");
    for (at, value) in [(a, 1), (b, 2), (c, 3)] {
        s.upload(at, &[value; 16]).expect("a table");
        assert_eq!(sends(&s.control), [16; 2], "one for each chip");
    }
    let last = s.upload(a + 4, &[9; 4]).expect("a part of the first");
    assert_eq!(sends(&s.control), [16; 2], "the first one alone goes again");
    assert!(s.device.host_wait(&last).is_ok());
    let told = s.control.shared().told[0].clone();
    assert_eq!((told.arrays, told.on_host), (8, 48));
    let sent = s.launch(TABLES, &[a, b, c, out]).expect("a launch");
    assert!(s.device.host_wait(&sent).is_ok());
    assert_eq!(sends(&s.control), []);
    let first = [1, 1, 1, 1, 9, 9, 9, 9, 1, 1, 1, 1, 1, 1, 1, 1];
    let own = [first, [2; 16], [3; 16]].concat();
    assert_eq!(s.both(out, 96), Ok([&own[..], &own].concat()));
    assert_eq!(s.device.drain(), Ok(Drained::Clean));
    assert_eq!(
        s.control.shared().alive,
        8,
        "three tables and the result, on two chips"
    );
}

/// Launches come while the weights are on their way: each is right, and the host gives their bytes
/// up afterwards.
#[test]
fn a_launch_before_the_loads_wait_finds_its_weights() {
    let mut s = Session::new();
    s.control.shared().copies_run = true;
    let all = [1, 2, 3].map(|value| weight(&mut s, LONG, value).0);
    assert_eq!(sends(&s.control).len(), 6);
    for (at, value) in [(all[2], 4), (all[0], 2), (all[1], 3)] {
        s.launch(LONG, &at).expect("a launch");
        assert_eq!(s.read(at[1], 1), Ok(vec![value]));
    }
    assert_eq!(sends(&s.control), []);
    s.control.shared().copies_run = false;
    assert!(matches!(s.device.drain(), Ok(Drained::Clean)));
    assert_eq!(s.device.memory.host_bytes(), 0);
}

/// The start's log says that it was looked at, also where no weight is long. A question and a drain
/// are no wait, a wait before any upload has nothing to say, and a session that closes before its
/// load says nothing.
#[test]
fn a_load_without_long_weights_is_told_with_zeros() {
    let mut s = Session::new();
    let at = s.alloc(16);
    assert_eq!(s.read(at, 16), Ok(vec![0; 16]), "a wait before any upload");
    let table = s.upload(at, &[1; 16]).expect("a table");
    assert!(s.device.host_query(&table).is_ok_and(|over| over.is_some()));
    assert!(matches!(s.device.drain(), Ok(Drained::Clean)));
    assert_eq!(s.control.shared().told, []);
    assert!(s.device.host_wait(&table).is_ok());
    let nothing = EarlyWeights {
        arrays: 0,
        bytes: 0,
        on_host: 16,
        stayed: vec![],
    };
    assert_eq!(s.control.shared().told, [nothing]);

    let mut s = Session::new();
    let (_, gave) = weight(&mut s, LONG, 1);
    gave.expect("a weight");
    let control = s.control.clone();
    assert!(s.device.close().is_ok());
    assert_eq!(control.shared().told, []);
}

/// **A short weight goes early as well, and the host keeps its bytes**: an upload into a part of it
/// is right, before the first launch and after it. The opener says what is short, and here it is
/// all below one byte more than the weight has.
#[test]
fn a_short_weight_is_sent_early_and_stays_on_the_host() {
    let control = Control::default();
    let opener = opener_by(vec![long()], &control, Duration::from_secs(600), 2);
    let opener = opener.telling(Box::new(Told(control.clone())), LONG_BYTES + 1);
    let device = open(opener);
    let device = device.unwrap_or_else(|e| panic!("{:?}", e.file));
    let mut s = Session { device, control };
    let (at, gave) = weight(&mut s, LONG, 3);
    assert!(s.device.host_wait(&gave.expect("a weight")).is_ok());
    assert_eq!(sends(&s.control), [LONG_BYTES; 2]);
    let told = s.control.shared().told[0].clone();
    assert_eq!(
        (told.on_host, told.stayed.len()),
        (LONG_BYTES, 0),
        "not long"
    );
    s.upload(at[0], &[7])
        .expect("a part, before the first launch");
    for (first, value) in [(0, 8), (1, 9)] {
        s.control.calls();
        s.launch(LONG, &at).expect("a launch");
        let again = if first == 0 { 0 } else { 2 };
        assert_eq!(
            sends(&s.control).len(),
            again,
            "the part came early or late"
        );
        assert_eq!(s.read(at[1], 2), Ok(vec![value, 4]));
        assert!(the_host_has_some(&mut s, at[0]));
        s.upload(at[0], &[8]).expect("a part, after it");
    }
}

/// **One chip of two whose copy is late, and a launch before the load's wait.** The next upload saw
/// the first chip's copy of the weight end. Then a launch takes the weight, and a question for the
/// end of something else is no evidence that the second chip has it: the host keeps the bytes until
/// that copy was seen over too.
#[test]
fn a_launch_lets_no_bytes_go_that_one_chip_has_not_got() {
    let mut s = Session::new();
    // The second chip's copy of the first weight.
    s.control.shared().copy_late = Some(1);
    let (at, gave) = weight(&mut s, LONG, 3);
    gave.expect("a weight");
    let (_, other) = weight(&mut s, LONG, 4);
    let other = other.expect("another weight");
    assert!(the_host_has(&mut s, at[0], 3), "one chip has not got it");
    s.launch(LONG, &at).expect("a launch");
    assert!(
        the_host_has(&mut s, at[0], 3),
        "nothing was seen to end since"
    );
    let _of_the_upload = s.device.host_query(&other).expect("a question");
    assert!(
        the_host_has(&mut s, at[0], 3),
        "the second chip's copy still runs, and the host gave the bytes up"
    );
}

/// **A launch that is packed only after the first one still counts.** It takes the weight by
/// another type, so the host keeps the bytes; without it they go once the launch that took the
/// weight has ended.
#[test]
fn a_launch_packed_late_keeps_the_bytes_that_it_needs() {
    for late in [false, true] {
        let mut s = Session::new();
        let small = [s.alloc(16), s.alloc(16)];
        s.launch(NEXT, &small).expect("the first launch");
        let (at, gave) = weight(&mut s, LONG, 3);
        gave.expect("a weight");
        // Packed again and again, as each step does.
        for _ in 0..3 {
            s.pack(&[launch_of(LONG, &at)]).expect("packed");
        }
        if late {
            s.pack(&[launch_of(WORDS, &at)]).expect("packed");
        }
        let sent = s.launch(LONG, &at).expect("a launch");
        assert!(s.device.host_wait(&sent).is_ok());
        assert_eq!(the_host_has_some(&mut s, at[0]), late);
        assert_eq!(s.read(at[1], 2), Ok(vec![4, 4]));
    }
}

/// A session whose packed launch takes a store for good that nobody has written, and its four
/// numbers, `first` in front.
fn with_store(first: u8) -> (Session, [u64; 3], CompiledTicket) {
    let mut s = Session::new();
    let at = [s.alloc(STORE_BYTES), s.alloc(16), s.alloc(STORE_BYTES)];
    s.pack(&[launch_of(STORE, &at)]).expect("it is packed");
    let last = s.upload(at[1], &[first; 16]).expect("the numbers");
    assert_eq!(sends(&s.control), [16; 2]);
    (s, at, last)
}

/// **What a program takes for good and nobody has written is on its chips before the first
/// launch**, as zeros, and it is told behind the weights. The first launch sends nothing, and gives
/// what it gives without that.
#[test]
fn a_store_that_nobody_has_written_is_on_its_chips_after_the_first_wait() {
    let (mut s, at, last) = with_store(5);
    assert_eq!(s.control.shared().told_zeros, []);
    assert!(s.device.host_wait(&last).is_ok());
    assert_eq!(sends(&s.control), [STORE_BYTES / 2; 2], "one for each chip");
    let zeros = EarlyZeros {
        arrays: 2,
        bytes: STORE_BYTES,
    };
    assert_eq!(s.control.shared().told_zeros, std::slice::from_ref(&zeros));
    assert_eq!(s.control.shared().told[0].arrays, 2, "the numbers alone");
    assert_eq!(s.read(at[0], 4), Ok(vec![0; 4]), "the memory's bytes stay");
    for first in [5, 6] {
        s.control.calls();
        s.launch(STORE, &at).expect("a launch");
        let numbers = if first == 5 { 0 } else { 2 };
        assert_eq!(sends(&s.control).len(), numbers, "no store goes with it");
        assert_eq!(s.read(at[0], 4), Ok(vec![first, 0, 0, 0]));
        assert_eq!(s.read(at[2], 4), Ok(vec![first, 0, 0, 0]));
        s.upload(at[1], &[6; 16]).expect("other numbers");
    }
    assert_eq!(s.control.shared().told_zeros, [zeros], "told once");
}

/// A step's table that has no byte yet gets no zeros: they would be of no use, since its bytes come
/// before its launch.
#[test]
fn a_table_that_nobody_has_written_waits_for_its_upload() {
    let mut s = Session::new();
    let at = [s.alloc(16), s.alloc(16), s.alloc(16), s.alloc(96)];
    s.pack(&[launch_of(TABLES, &at)]).expect("packed");
    let last = s.upload(at[0], &[1; 16]).expect("the first table");
    s.control.calls();
    assert!(s.device.host_wait(&last).is_ok());
    assert_eq!(sends(&s.control), []);
    assert_eq!(s.control.shared().told_zeros[0].arrays, 0);
}

/// Bytes that come for the store after its zeros went are what the launch gets.
#[test]
fn an_upload_over_zeros_that_were_sent_early_is_what_the_launch_gets() {
    let (mut s, at, last) = with_store(5);
    assert!(s.device.host_wait(&last).is_ok());
    s.upload(at[0], &vec![9; STORE_BYTES as usize])
        .expect("a store");
    // A program takes no array for good that only the host has written.
    no(s.launch(STORE, &at), words::HOST_BYTES_FOR_GOOD);
    assert_eq!(s.read(at[0], 4), Ok(vec![9; 4]));
}

/// A store that another launch takes in part, or in another shape, waits for its launch.
#[test]
fn a_store_that_two_launches_take_otherwise_is_not_sent_early() {
    // A part of the first chip's array, and all of both.
    for (text, bytes, others) in [(NEXT, 16, 1), (STORE_FLAT, STORE_BYTES, 0)] {
        let (mut s, at, last) = with_store(5);
        let other = s.alloc(bytes);
        s.pack(&[launch_of(text, &[at[0], other])]).expect("packed");
        assert!(s.device.host_wait(&last).is_ok());
        assert_eq!(sends(&s.control), vec![STORE_BYTES / 2; others]);
        assert_eq!(s.control.shared().told_zeros[0].arrays, others as u64);
        // The other launch comes first and finds zeros, as it would without any sending.
        s.launch(text, &[at[0], other]).expect("the other launch");
        assert_eq!(s.read(other, 4), Ok(vec![1; 4]));
        s.control.calls();
        s.launch(STORE, &at).expect("a launch");
        assert_eq!(sends(&s.control), vec![STORE_BYTES / 2; 2 - others]);
        assert_eq!(s.read(at[0], 4), Ok(vec![5, 0, 0, 0]));
    }
}

/// The start ends when a chip has no room for the zeros or does not get them, with the bytes and
/// the chip. The weights were told, and the zeros are not.
#[test]
fn zeros_that_do_not_come_refuse_the_start() {
    for full in [true, false] {
        let (mut s, at, last) = with_store(5);
        if full {
            s.control.shared().full_at_the_library = Some(1);
        } else {
            // Behind the two of the numbers and the first chip's zeros.
            s.control.shared().copy_failed = Some(3);
        }
        let said = format!(
            "{:?}",
            s.device.host_wait(&last).expect_err("no zeros there")
        );
        let array = format!("{} bytes on chip 1", STORE_BYTES / 2);
        assert!(said.contains(&array), "{full}: {said}");
        assert!(s.launch(STORE, &at).is_err());
        assert_eq!(s.control.shared().told_zeros, []);
        s.device.abandon();
    }
}

/// Zeros that are called sent though nothing was sent for them end the start: the wait asks the
/// owner, and takes no for an answer.
#[test]
fn zeros_that_were_never_sent_refuse_the_start() {
    let (mut s, _, last) = with_store(5);
    let of = ArrayType {
        element: Element::U8,
        dims: vec![1],
    };
    let owner = s.device.story.ask();
    let value = owner.declare(0, of).expect("a value");
    owner.zeros(value).expect("zeros on the host");
    s.device.memory.says_that_zeros_went(value);
    let said = format!("{:?}", s.device.host_wait(&last).expect_err("not all came"));
    assert!(said.contains(words::LOST_ARRAY), "{said}");
    assert_eq!(s.control.shared().told_zeros, []);
    s.device.abandon();
}

/// **The host holds few of the zeros at a time**, one array more or less, however many stores there
/// are. Without a bound it holds all.
#[test]
fn many_stores_go_a_few_at_a_time() {
    for (most, holds) in [
        (4 * STORE_BYTES, 3 * STORE_BYTES),
        (u64::MAX, 20 * STORE_BYTES),
    ] {
        let mut s = Session::new();
        s.device.memory.holds_at_most(most);
        let numbers = s.alloc(16);
        for _ in 0..20 {
            let at = [s.alloc(STORE_BYTES), numbers, s.alloc(STORE_BYTES)];
            s.pack(&[launch_of(STORE, &at)]).expect("packed");
        }
        let last = s.upload(numbers, &[1; 16]).expect("the numbers");
        s.control.shared().copy_takes = Duration::from_millis(1);
        assert!(s.device.host_wait(&last).is_ok());
        assert_eq!(s.control.shared().told_zeros[0].arrays, 40);
        assert_eq!(s.control.shared().on_the_way(), 0, "all have come");
        let held = s.control.shared().most_on_the_way;
        if most == u64::MAX {
            assert!(held >= holds, "control: {held}");
        } else {
            assert!(held <= holds, "{held}");
        }
    }
}
