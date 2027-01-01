//! **What a launch says of its ranges**, by cases and by chance. Of thousands of launches by chance
//! every answer with its reason, each call of the driver, the bytes and the arrays that are held
//! make one number, which has to be the one of the comparison of all pairs ([`ALL_PAIRS`]).
use super::*;
use std::collections::BTreeMap;

/// What a call answered, in words.
fn answer<T>(it: &Result<T, Fault>) -> String {
    match it {
        Ok(_) => "yes".into(),
        Err(fault) => format!("{:?}: {}", fault.kind, fault.reason),
    }
}

/// A device, and all that it answered so far in one number.
struct Noted(Session, u64);

impl Noted {
    fn new() -> Self {
        Noted(Session::new(), 0)
    }

    /// Some work, and what came of it goes into the number.
    fn each<T: std::fmt::Debug>(
        &mut self,
        work: impl Fn(&mut Session) -> Result<T, Fault>,
    ) -> Result<T, Fault> {
        let s = &mut self.0;
        let it = work(s);
        let (calls, alive) = (s.control.calls(), s.control.shared().alive);
        let one = format!("{} {calls:?} {alive} {:?}", answer(&it), it.as_ref().ok());
        for b in one.bytes() {
            self.1 = (self.1 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        it
    }

    fn launch(&mut self, text: [u8; 32], at: &[u64]) -> Result<(), Fault> {
        self.each(|s| s.launch(text, at).map(|_| ()))
    }

    fn read(&mut self, at: u64, len: usize) -> Result<Vec<u8>, Fault> {
        self.each(|s| s.read(at, len))
    }

    fn alloc(&mut self, len: u64) -> u64 {
        self.0.alloc(len)
    }
}

/// One fault each, by where the bytes lie that two arguments share, or almost share. The refusal is
/// the one of all pairs, nothing was sent for it, and the next right launch goes.
#[test]
fn what_lies_over_no_one_piece_is_refused_as_before() {
    // The tables before and behind, the pages between, the copies out: `BETWEEN`.
    type Case = (&'static str, fn([u64; 4]) -> [u64; 4], Option<&'static str>);
    let overlap = Some(words::ARGUMENTS_OVERLAP);
    // `at` is: pages that a program gave, one table, room that nobody wrote, room for results.
    let cases: [Case; 12] = [
        (
            "over two pieces, both taken",
            |[p, _, _, o]| [p, p, p, o],
            overlap,
        ),
        (
            "over two pieces, from behind",
            |[p, t, _, o]| [t, p, p + 4, o],
            overlap,
        ),
        (
            "nothing and a piece that is taken",
            |[p, t, _, o]| [p - 8, p, t, o],
            overlap,
        ),
        (
            "a piece that is taken and nothing",
            |[p, t, _, o]| [t, p, p + 8, o],
            overlap,
        ),
        ("just before it", |[p, t, _, o]| [p - 16, p, t, o], None),
        ("just behind it", |[p, t, _, o]| [t, p, p + 16, o], None),
        ("a part of one piece", |[_, t, _, o]| [t, t, t, o], overlap),
        (
            "bytes that no piece has",
            |[_, t, r, o]| [r, r, t, o],
            overlap,
        ),
        ("some of them", |[_, t, r, o]| [t, r, r + 12, o], overlap),
        ("beside them", |[_, t, r, o]| [t, r, r + 16, o], None),
        (
            "a result over a table",
            |[p, t, _, _]| [t, p, t, t],
            Some(words::RESULT_OVER_ARGUMENT),
        ),
        (
            "the host's bytes for good",
            |[_, t, r, o]| [r, t, r, o],
            Some(words::HOST_BYTES_FOR_GOOD),
        ),
    ];
    for (what, at, why) in cases {
        let mut noted = Noted::new();
        let room = noted.alloc(256);
        let [p, t, r, o] = [room + 32, room + 80, room + 128, room + 192];
        noted
            .each(|s| s.upload(t, &[7; 16]).map(|_| ()))
            .expect("a table");
        for _ in 0..2 {
            noted
                .launch(BETWEEN, &[t, p, t, o])
                .expect("a right launch");
        }
        let gave = noted.launch(BETWEEN, &at([p, t, r, o]));
        match why {
            Some(why) => no(gave, why),
            None => gave.unwrap_or_else(|f| panic!("{what}: {}", f.reason)),
        }

        noted
            .launch(BETWEEN, &[t, p, t, o])
            .expect("a right launch");

        for k in 0..32 {
            noted.read(room + k * 8, 8).ok();
        }
    }
}

/// **An array that a program reads and takes for good in one launch**, the reading before the
/// taking and behind it. Both have the right type and are one whole piece, so nothing else refuses
/// it.
#[test]
fn one_array_read_and_taken_for_good_is_refused() {
    let mut noted = Noted::new();
    let room = noted.alloc(256);
    let [p, q, t, o] = [room, room + 32, room + 64, room + 128];
    noted
        .each(|s| s.upload(t, &[7; 16]).map(|_| ()))
        .expect("a table");
    for pages in [p, q] {
        noted.launch(KEEP, &[pages, t, o]).expect("pages");
    }
    let right = [q, q + 8, p, p + 8, q, q + 8, o, o + 8];
    noted
        .launch(READ_AND_TAKEN, &right)
        .expect("a right launch");
    for (k, at) in [(0, p), (1, p + 8), (4, p), (5, p + 8), (2, q), (3, q + 8)] {
        let mut wrong = right;
        wrong[k] = at;
        no(
            noted.launch(READ_AND_TAKEN, &wrong),
            words::ARGUMENTS_OVERLAP,
        );
        noted
            .launch(READ_AND_TAKEN, &right)
            .expect("a right launch");
    }
}

/// **Two copies of the host's that one argument each takes, and a third takes both as one**: they
/// become one copy while the launch is prepared, and what was found before is looked up again.
#[test]
fn copies_that_become_one_are_found_again() {
    let mut s = Session::new();
    let room = s.alloc(64);
    s.upload(room, &[3; 8]).expect("the first half");
    s.upload(room + 8, &[5; 8]).expect("the second half");
    s.launch(HALVES_AND_WHOLE, &[room, room, room + 32])
        .expect("a right launch");
    assert_eq!(s.both(room + 32, 16), Ok([[4; 8], [6; 8]].concat()));
}

/// Numbers that look like chance and are the same each time.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 20) % n as u64) as usize
    }

    fn one<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

const ROOM: u64 = 256;

/// What the comparison of all pairs answered to these launches.
const ALL_PAIRS: u64 = 0xda9e_b9b2_fd81_e6ca;

/// The addresses of each slot of a program. Half of the launches are right ones at a few places;
/// the others have one slot or two somewhere else: on another slot's, beside it, half over it, or
/// anywhere, the end of the room and beyond it included.
fn somewhere(dice: &mut Dice, text: [u8; 32], room: u64) -> Vec<u64> {
    let place = |k: usize| room + 32 * k as u64;
    let from = dice.one(&[0, 0, 0, 3]);
    let at = match text {
        KEEP => slots(text, &[place(from), place(1), place(2)]),
        READ_AND_TAKEN => slots(
            text,
            &[place(3 - from), place(from), place(3 - from), place(2)],
        ),
        NEXT => slots(text, &[place(2), place(from + 1)]),
        TABLES => slots(text, &[place(1), place(1), place(1), place(5)]),
        _ => slots(text, &[place(1), place(from), place(1), place(2)]),
    };
    let mut at = at;
    for _ in 0..dice.one(&[0, 0, 0, 1, 1, 2]) {
        let k = dice.below(at.len());
        let other = dice.one(&at);
        let beside = dice.one(&[4, 8, 12, 16, 24]);
        at[k] = match dice.below(4) {
            0 => other,
            1 => other + beside,
            2 => other.saturating_sub(beside),
            _ => room + 4 * dice.below(ROOM as usize / 4 + 4) as u64,
        };
    }
    at
}

#[test]
fn launches_by_chance_are_answered_as_by_all_pairs() {
    let mut said: BTreeMap<String, usize> = BTreeMap::new();
    let programs = [
        KEEP,
        KEEP,
        NEXT,
        BETWEEN,
        BETWEEN,
        TABLES,
        READ_AND_TAKEN,
        READ_AND_TAKEN,
        READ_AND_TAKEN,
    ];
    let mut seen = 0_u64;
    for seed in 1..=60_u64 {
        let mut dice = Dice(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut noted = Noted::new();
        let room = noted.alloc(ROOM);
        for n in 0..150 {
            match dice.below(8) {
                0 => {
                    let at = room + 8 * dice.below(24) as u64;
                    let bytes = vec![n as u8; dice.one(&[8, 16, 32, 64])];
                    noted.each(|s| s.upload(at, &bytes).map(|_| ())).ok();
                }
                1 => {
                    let at = room + 8 * dice.below(32) as u64;
                    noted.read(at, dice.one(&[8, 16])).ok();
                }
                2 if dice.below(4) == 0 => {
                    // The next launch or copy is refused in the middle.
                    let (program, chip) = (dice.below(2) == 0, dice.below(2));
                    let text = dice.one(&programs);
                    let at = somewhere(&mut dice, text, room);
                    let gave = noted.each(|s| {
                        if program {
                            s.control.shared().fails = Some(Fails::Refused);
                        } else {
                            s.control.shared().full = Some(chip);
                        }
                        let gave = s.launch(text, &at).map(|_| ());
                        s.control.shared().fails = None;
                        s.control.shared().full = None;
                        gave
                    });
                    *said
                        .entry(format!("planted, {}", gave.is_ok()))
                        .or_default() += 1;
                }
                _ => {
                    let text = dice.one(&programs);
                    let at = somewhere(&mut dice, text, room);
                    let gave = noted.each(|s| s.launch(text, &at).map(|_| ()));
                    let why = answer(&gave);
                    let why = why.split(": ").nth(1).unwrap_or("yes").to_string();
                    *said.entry(why).or_default() += 1;
                }
            }
        }
        for k in 0..ROOM / 8 {
            noted.read(room + k * 8, 8).ok();
        }
        seen = seen.rotate_left(5) ^ noted.1;
    }
    println!("BOTH seen {seen:#x}; all answers: {said:#?}");
    assert_eq!(seen, ALL_PAIRS, "an answer is another one");
    let yes = said["yes"];
    assert!(yes > 500, "right launches too: {yes}");
    for why in [
        words::OUTSIDE,
        words::PARTLY_THERE,
        words::SEVERAL_ARRAYS,
        words::OTHER_ARRAY,
        words::ARGUMENTS_OVERLAP,
        words::HOST_BYTES_FOR_GOOD,
        words::RESULTS_OVERLAP,
        words::RESULT_OVER_ARGUMENT,
        "planted, false",
    ] {
        assert!(said.get(why).is_some_and(|n| *n > 3), "never seen: {why}");
    }
}
