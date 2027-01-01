//! **A picture on its way into a step**: its bytes go to every chip, the encoder takes the store of
//! the kept picture for good and gives it back in place with the picture's rows in it, and a step
//! only reads that store. The host waits for none of them, since the device keeps their order.
//! Or the encoder takes no store and gives a new one each time, which is laid over the old one.
use super::*;

const ENCODE: [u8; 32] = [21; 32];
const STEP: [u8; 32] = [22; 32];
const ANEW: [u8; 32] = [23; 32];

/// A picture here: three colours of 4 by 4 points, a byte each.
const PICTURE: usize = 48;
/// A kept picture here: rows of 8 numbers of 16 bits.
const ROWS: usize = 16;
const WIDE: usize = 8;
const KEPT: usize = ROWS * WIDE * 2;
/// The rows of a step.
const STEP_ROWS: usize = 6;
const OUT: usize = STEP_ROWS * WIDE * 2;

fn whole(element: ElementWire, shape: &[u64]) -> ProgramArrayWire {
    array(element, shape, ProgramPlaceWire::Whole)
}

/// The kept picture of one chip. Each chip has the whole of it in an array of its own, since a
/// result may lie on one chip alone.
fn kept(chip: usize) -> ProgramArrayWire {
    array(ElementWire::U16, &[ROWS as u64, WIDE as u64], on(chip))
}

/// Slot 0 the picture's bytes, slots 1 and 2 each chip's store, which come back in place. Row `r`
/// of a store is made of `r` and of a number that each byte of the picture goes into.
fn encoder() -> ProgramFile {
    let picture = whole(ElementWire::U8, &[3, 4, 4]);
    let all = vec![
        takes(0, picture, false),
        takes(1, kept(0), true),
        takes(2, kept(1), true),
    ];
    let back = [0, 1].map(|chip| (ProgramResultWire::InPlace(1 + chip as u32), kept(chip)));
    file(ENCODE, 5, all, back.into())
}

/// The same without a store among its arguments: slots 1 and 2 are new arrays, one a chip.
fn encoder_anew() -> ProgramFile {
    let picture = whole(ElementWire::U8, &[3, 4, 4]);
    let new = [0, 1].map(|chip| (ProgramResultWire::Fresh(1 + chip as u32), kept(chip)));
    file(ANEW, 5, vec![takes(0, picture, false)], new.into())
}

pub(super) fn encodes(_: usize, given: &[Vec<u8>]) -> Vec<Vec<u8>> {
    vec![rows_of(&given[0])]
}

/// The store with `picture` in it.
fn rows_of(picture: &[u8]) -> Vec<u8> {
    let said = picture.iter().fold(7u8, |n, b| n.wrapping_mul(31) ^ b);
    let row = |r: usize| [said, r as u8].repeat(WIDE);
    (0..ROWS).flat_map(row).collect()
}

/// Slots 0 and 1 each chip's store, which it only reads. Slot 2 says for each row of the step which
/// of the store's rows it is, -1 for a token's. Slots 3 and 4 are the step's rows on each chip.
fn step() -> ProgramFile {
    let all = vec![
        takes(0, kept(0), false),
        takes(1, kept(1), false),
        takes(2, whole(ElementWire::I32, &[STEP_ROWS as u64]), false),
    ];
    file(STEP, 6, all, parts(3, OUT as u64).into())
}

pub(super) fn reads_rows(_: usize, given: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let row = |at: &[u8]| {
        let at = i32::from_ne_bytes(at.try_into().expect("four bytes"));
        match usize::try_from(at) {
            Ok(at) => given[0][at * WIDE * 2..][..WIDE * 2].to_vec(),
            Err(_) => vec![0xaa; WIDE * 2],
        }
    };
    vec![given[1].chunks(4).flat_map(row).collect()]
}

/// What a step gives that reads rows `at` of the picture.
fn right(picture: &[u8], at: [i32; STEP_ROWS]) -> Vec<u8> {
    let at: Vec<u8> = at.iter().flat_map(|n| n.to_ne_bytes()).collect();
    reads_rows(0, &[rows_of(picture), at]).remove(0)
}

struct Pictures {
    encoder: [u8; 32],
    s: Session,
    bytes: u64,
    kept: u64,
    at: u64,
}

impl Pictures {
    /// Nothing is over before a test says so.
    fn new(encoder: [u8; 32]) -> Self {
        let control = Control::default();
        let by = opener_by(
            vec![super::picture::encoder(), encoder_anew(), step()],
            &control,
            Duration::from_secs(600),
            4,
        );
        let device = open(by).unwrap_or_else(|e| panic!("{:?}", e.file));
        let mut s = Session { device, control };
        let [bytes, kept, at] = [PICTURE, CHIPS * KEPT, STEP_ROWS * 4].map(|n| s.alloc(n as u64));
        s.control.calls();
        s.control.shared().ends = Ends::Never;
        Pictures {
            encoder,
            s,
            bytes,
            kept,
            at,
        }
    }

    fn encode(&mut self, picture: &[u8]) {
        self.s.upload(self.bytes, picture).expect("the picture");
        self.s
            .launch(
                self.encoder,
                &[self.bytes, self.kept, self.kept + KEPT as u64],
            )
            .expect("the encoder");
    }

    /// Launches a step, and says where its rows will be.
    fn step(&mut self, at: [i32; STEP_ROWS]) -> u64 {
        let out = self.s.alloc(2 * OUT as u64);
        let at: Vec<u8> = at.iter().flat_map(|n| n.to_ne_bytes()).collect();
        self.s.upload(self.at, &at).expect("the table");
        let to = [
            self.kept,
            self.kept + KEPT as u64,
            self.at,
            out,
            out + OUT as u64,
        ];
        self.s.launch(STEP, &to).expect("a step");
        out
    }

    /// What each chip has at `out`, once all is over.
    fn rows(&mut self, out: u64) -> [Vec<u8>; CHIPS] {
        self.s.control.shared().ends = Ends::Well;
        [0, 1].map(|chip| self.s.read(out + chip * OUT as u64, OUT).expect("rows"))
    }
}

/// Both forms of the encoder.
const FORMS: [[u8; 32]; 2] = [ENCODE, ANEW];

/// Two pictures that differ in one byte, the last.
fn two() -> [Vec<u8>; 2] {
    let one: Vec<u8> = (0..PICTURE as u8).collect();
    let mut other = one.clone();
    other[PICTURE - 1] ^= 1;
    [one, other]
}

/// **A step reads the picture that was encoded before it, and a new picture may be written into the
/// same place while that step still runs.** Nobody waits, the bytes go to each chip once for a
/// picture, and each step has its own picture's rows on both chips.
#[test]
fn a_new_picture_is_encoded_while_the_step_that_reads_the_old_one_runs() {
    for form in FORMS {
        let mut p = Pictures::new(form);
        let [one, other] = two();
        let (first, second) = ([-1, 0, 1, 15, -1, 7], [3, -1, 2, 1, 0, -1]);
        p.encode(&one);
        let a = p.step(first);
        p.encode(&other);
        let b = p.step(second);
        let calls = p.s.control.calls();
        assert!(!calls.contains(&"wait".to_string()), "{calls:?}");
        assert_eq!(calls.iter().filter(|c| *c == "execute").count(), 4);
        let zeros = calls
            .iter()
            .filter(|c| **c == format!("send {KEPT}"))
            .count();
        assert_eq!(
            zeros,
            if form == ENCODE { CHIPS } else { 0 },
            "a first store of zeros"
        );
        assert_eq!(
            p.s.device.story.ask().steps_in_flight(),
            4,
            "all of them still run"
        );
        let (a, b) = (p.rows(a), p.rows(b));
        assert_eq!(a, [0, 1].map(|_| right(&one, first)));
        assert_eq!(b, [0, 1].map(|_| right(&other, second)));
        assert_ne!(
            right(&one, first),
            right(&other, first),
            "a byte of the picture is seen"
        );
    }
}

/// **Planted: the new picture goes before the step that wants the old one.** The device does as it
/// is told, so the step has the wrong rows, and the comparison above sees it. That order is the
/// scheduler's to keep: the backend cannot know whose picture lies there.
#[test]
fn a_picture_written_before_the_step_that_wants_the_old_one_is_seen() {
    for form in FORMS {
        let mut p = Pictures::new(form);
        let [one, other] = two();
        p.encode(&one);
        p.encode(&other);
        let at = [0, 1, 2, 3, 4, 5];
        let out = p.step(at);
        let has = p.rows(out);
        assert_ne!(has[0], right(&one, at));
        assert_eq!(has[0], right(&other, at));
    }
}

/// **Later steps read the same picture again without another upload or encoding**: a second
/// question to the same chat.
#[test]
fn a_kept_picture_is_read_by_as_many_steps_as_want_it() {
    for form in FORMS {
        let mut p = Pictures::new(form);
        let [one, _] = two();
        p.encode(&one);
        let outs = [[0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15]].map(|at| (at, p.step(at)));
        // The picture once for each chip, and each step's table.
        let sent = p.s.control.calls();
        let long = format!("send {PICTURE}");
        assert_eq!(
            sent.iter().filter(|c| **c == long).count(),
            CHIPS,
            "{sent:?}"
        );
        for (at, out) in outs {
            assert_eq!(p.rows(out)[1], right(&one, at));
        }
    }
}
