//! One test for each rule of the seam, through the traits that a session calls, over a driver whose
//! programs are Rust functions. The permits of a session's arena are not to be had here, so a test
//! takes a range and a slot from the device's own fields.
mod by_chance;
mod early;
mod functions;
mod notes;
mod picture;
mod two_steps;

use super::*;
use super::memory::{ReadPlan, HOST_KEEPS};
use crate::own::OwnerLimits;
use coral_plan_ir::data::{AffineData, ArgData, LaunchData, LinearData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_schema::program::{
    ElementWire, ProgramArrayWire, ProgramGivesWire, ProgramPlaceWire, ProgramResultWire,
    ProgramTakesWire,
};
use coral_runtime_plugin::plugin::backend::{FaultKind, InvocationFrame};
use coral_runtime_plugin::plugin::open::DeviceOpenRefused;
use coral_runtime_submission::registration::{DeviceRegistration, SessionAuthority};
use functions::{Control, Ends, Fails, Fetch, Function, Functions, HALTED, NO_MEMORY};
use std::time::Duration;

type Opened = CompiledDevice<Functions>;

const CHIPS: usize = 2;
/// The row of the device in its session.
const ROW: u64 = 3;

/// The digests of the programs' texts.
const KEEP: [u8; 32] = [1; 32];
const NEXT: [u8; 32] = [2; 32];
const LONG: [u8; 32] = [3; 32];
const TABLES: [u8; 32] = [4; 32];
const WORDS: [u8; 32] = [5; 32];
const BETWEEN: [u8; 32] = [8; 32];
const STORE: [u8; 32] = [7; 32];
const READ_AND_TAKEN: [u8; 32] = [11; 32];
const HALVES_AND_WHOLE: [u8; 32] = [12; 32];
const STORE_FLAT: [u8; 32] = [10; 32];

fn array(element: ElementWire, shape: &[u64], place: ProgramPlaceWire) -> ProgramArrayWire {
    ProgramArrayWire {
        element,
        shape: shape.to_vec(),
        place,
    }
}

/// The place of an array that lies on one chip.
fn on(chip: usize) -> ProgramPlaceWire {
    ProgramPlaceWire::OnChip(chip as u32)
}

fn takes(slot: u32, array: ProgramArrayWire, donated: bool) -> ProgramTakesWire {
    ProgramTakesWire {
        slot,
        array,
        donated,
    }
}

fn file(
    text: [u8; 32],
    function: u8,
    takes: Vec<ProgramTakesWire>,
    gives: Vec<(ProgramResultWire, ProgramArrayWire)>,
) -> ProgramFile {
    let gives = gives.into_iter();
    ProgramFile {
        wire: ProgramWire {
            text_sha256: text,
            mesh: CHIPS as u32,
            takes,
            gives: gives
                .map(|(into, array)| ProgramGivesWire { into, array })
                .collect(),
        },
        bytes: vec![function],
        sha256: [0; 32],
    }
}

/// Each program below does on each chip the same with arrays of that chip alone, as the programs of
/// a plan over ranks do. A test names the two arrays of one kind by the first one's address: the
/// second chip's lies right behind it ([`slots`]).
///
/// One chip's pages: 4 numbers of 8 bytes in all.
fn pages(element: ElementWire, chip: usize) -> ProgramArrayWire {
    array(element, &[4], on(chip))
}

/// `long` bytes on one chip.
fn part(long: u64, chip: usize) -> ProgramArrayWire {
    array(ElementWire::U8, &[long], on(chip))
}

/// A new result of `long` bytes on each chip, from slot `slot` on.
fn parts(slot: u32, long: u64) -> [(ProgramResultWire, ProgramArrayWire); CHIPS] {
    [0, 1].map(|chip| {
        let into = ProgramResultWire::Fresh(slot + chip as u32);
        (into, part(long, chip))
    })
}

/// How far behind the first chip's array the second chip's lies.
fn apart(text: [u8; 32]) -> u64 {
    match text {
        LONG | WORDS => LONG_BYTES / 2,
        STORE | STORE_FLAT => STORE_BYTES / 2,
        TABLES => 48,
        _ => 8,
    }
}

/// The slots of a launch of `text`, from the addresses that a test names: one for each array of the
/// program.
fn slots(text: [u8; 32], at: &[u64]) -> Vec<u64> {
    let two = |at: u64| [at, at + apart(text)];
    match (text, at) {
        (KEEP | STORE, [pages, numbers, copy]) => {
            [&two(*pages)[..], &[*numbers], &two(*copy)].concat()
        }
        (HALVES_AND_WHOLE, [halves, whole, to]) => {
            [&two(*halves)[..], &[*whole], &two(*to)].concat()
        }
        (READ_AND_TAKEN, [read, pages, more, copy]) => {
            [two(*read), two(*pages), two(*more), two(*copy)].concat()
        }
        (NEXT | STORE_FLAT, [from, to]) => [two(*from), two(*to)].concat(),
        (LONG | WORDS, [from, to]) => [&[*from][..], &two(*to)].concat(),
        (TABLES, [a, b, c, out]) => [&[*a, *b, *c][..], &two(*out)].concat(),
        (BETWEEN, [before, pages, behind, copy]) => {
            [&[*before][..], &two(*pages), &[*behind], &two(*copy)].concat()
        }
        _ => at.to_vec(),
    }
}

/// `KEEP`: slots 0 and 1 the pages, slot 2 four numbers, slots 3 and 4 a copy of each chip's pages.
/// It writes the first number, and the chip, into its first page number.
fn keep(element: ElementWire) -> ProgramFile {
    let numbers = array(ElementWire::I32, &[4], ProgramPlaceWire::Whole);
    let mut gives: Vec<_> = [0, 1]
        .map(|chip| {
            (
                ProgramResultWire::InPlace(chip),
                pages(element, chip as usize),
            )
        })
        .into();
    gives.extend(parts(3, 8));
    file(
        KEEP,
        0,
        vec![
            takes(0, pages(element, 0), true),
            takes(1, pages(element, 1), true),
            takes(2, numbers, false),
        ],
        gives,
    )
}

fn keeps(chip: usize, given: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut own = given[0].clone();
    own[0] = given[1][0];
    own[1] = chip as u8;
    vec![own.clone(), own]
}

/// `NEXT`: slots 2 and 3 are slots 0 and 1 with one added to each byte.
fn next() -> ProgramFile {
    adding(NEXT, 8)
}

/// A program that adds one to each byte of `long` bytes on each chip.
fn adding(text: [u8; 32], long: u64) -> ProgramFile {
    let from = vec![
        takes(0, part(long, 0), false),
        takes(1, part(long, 1), false),
    ];
    file(text, 1, from, parts(2, long).into())
}

fn adds_one(_: usize, given: &[Vec<u8>]) -> Vec<Vec<u8>> {
    vec![given[0].iter().map(|b| b.wrapping_add(1)).collect()]
}

/// `LONG`: slot 0 lies whole on each chip, an array too long for the host to keep a copy. Slots 1
/// and 2 are its halves, with one added to each byte.
const LONG_BYTES: u64 = HOST_KEEPS + 256;

fn long() -> ProgramFile {
    let of = array(ElementWire::U8, &[LONG_BYTES], ProgramPlaceWire::Whole);
    let gives = parts(1, LONG_BYTES / 2);
    file(LONG, 4, vec![takes(0, of, false)], gives.into())
}

/// `WORDS`: `LONG`, with the same bytes as other numbers.
fn words_of_long() -> ProgramFile {
    let of = array(ElementWire::I32, &[LONG_BYTES / 4], ProgramPlaceWire::Whole);
    let gives = parts(1, LONG_BYTES / 2);
    file(WORDS, 4, vec![takes(0, of, false)], gives.into())
}

fn adds_one_to_its_half(chip: usize, given: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let half = given[0].len() / CHIPS;
    let own = given[0][chip * half..][..half].to_vec();
    adds_one(chip, &[own])
}

/// `STORE`: `KEEP` with a longer store in the place of the pages, half of it on each chip.
const STORE_BYTES: u64 = 4096;

fn store() -> ProgramFile {
    let of = |chip| array(ElementWire::U16, &[STORE_BYTES / 4], on(chip));
    let numbers = array(ElementWire::I32, &[4], ProgramPlaceWire::Whole);
    let takes = vec![
        takes(0, of(0), true),
        takes(1, of(1), true),
        takes(2, numbers, false),
    ];
    let gives = vec![
        (ProgramResultWire::InPlace(0), of(0)),
        (ProgramResultWire::InPlace(1), of(1)),
        (ProgramResultWire::Fresh(3), of(0)),
        (ProgramResultWire::Fresh(4), of(1)),
    ];
    file(STORE, 0, takes, gives)
}

/// `STORE_FLAT`: `NEXT` over a store of `STORE`, as single bytes.
fn store_flat() -> ProgramFile {
    adding(STORE_FLAT, STORE_BYTES / 2)
}

/// Where three tables of 16 bytes lie in their block, and the block's length.
const TABLES_AT: [u64; 3] = [0, 256, 512];
const BLOCK: u64 = 768;

/// `TABLES`: slots 0 to 2 are three tables of two types, and slots 3 and 4 are what each chip was
/// given of them, one table behind the other.
fn tables() -> ProgramFile {
    let whole = |element, long| array(element, &[long], ProgramPlaceWire::Whole);
    let all = vec![
        takes(0, whole(ElementWire::I32, 4), false),
        takes(1, whole(ElementWire::I64, 2), false),
        takes(2, whole(ElementWire::I32, 4), false),
    ];
    file(TABLES, 2, all, parts(3, 48).into())
}

fn hands_on(_: usize, given: &[Vec<u8>]) -> Vec<Vec<u8>> {
    vec![given.concat()]
}

/// `BETWEEN`: slots 1 and 2 the pages, which it takes for good, between the numbers of slots 0 and
/// 3, which it only reads. Slots 4 and 5 are a copy of each chip's pages.
fn between() -> ProgramFile {
    let numbers = || array(ElementWire::I32, &[4], ProgramPlaceWire::Whole);
    let pages = |chip| pages(ElementWire::U16, chip);
    let all = vec![
        takes(0, numbers(), false),
        takes(1, pages(0), true),
        takes(2, pages(1), true),
        takes(3, numbers(), false),
    ];
    let mut gives = vec![
        (ProgramResultWire::InPlace(1), pages(0)),
        (ProgramResultWire::InPlace(2), pages(1)),
    ];
    gives.extend(parts(4, 8));
    file(BETWEEN, 3, all, gives)
}

/// Reads pages of the very type that it takes for good: on each chip one array before those, and
/// one behind.
fn read_and_taken() -> ProgramFile {
    let both = |slot: u32, donated| {
        let one = |chip| takes(slot + chip, pages(ElementWire::U16, chip as usize), donated);
        [one(0), one(1)]
    };
    let mut gives: Vec<_> = [0, 1]
        .map(|chip| {
            let into = ProgramResultWire::InPlace(2 + chip);
            (into, pages(ElementWire::U16, chip as usize))
        })
        .into();
    gives.extend(parts(6, 8));
    let all = [both(0, false), both(2, true), both(4, false)].concat();
    file(READ_AND_TAKEN, 0, all, gives)
}

/// Reads one half of a table on each chip, and a whole table on both.
fn halves_and_whole() -> ProgramFile {
    let of = array(ElementWire::I32, &[4], ProgramPlaceWire::Whole);
    let all = vec![
        takes(0, part(8, 0), false),
        takes(1, part(8, 1), false),
        takes(2, of, false),
    ];
    file(HALVES_AND_WHOLE, 1, all, parts(3, 8).into())
}

fn gives_the_second_twice(_: usize, given: &[Vec<u8>]) -> Vec<Vec<u8>> {
    vec![given[1].clone(), given[1].clone()]
}

const FUNCTIONS: [Function; 7] = [
    keeps,
    adds_one,
    hands_on,
    gives_the_second_twice,
    adds_one_to_its_half,
    picture::encodes,
    picture::reads_rows,
];

/// Writes down what a device tells of the weights that it sent early.
struct Told(Control);

impl HearsSent for Told {
    fn hears(&self, sent: &EarlyWeights) {
        self.0.shared().told.push(sent.clone());
    }

    fn hears_zeros(&self, sent: &EarlyZeros) {
        self.0.shared().told_zeros.push(sent.clone());
    }
}

fn opener(programs: Vec<ProgramFile>, control: &Control) -> CompiledOpener<Functions> {
    opener_by(programs, control, Duration::from_secs(600), 2)
}

/// An opener with `limit` for each wait and each call and with `launches` in flight, which writes
/// down what it is told.
fn opener_by(
    programs: Vec<ProgramFile>,
    control: &Control,
    limit: Duration,
    launches: usize,
) -> CompiledOpener<Functions> {
    let driver = Functions {
        chips: CHIPS,
        list: FUNCTIONS.to_vec(),
        control: control.clone(),
    };
    let limits = OwnerLimits {
        steps_in_flight: launches,
        wait: limit,
        call: limit,
        end: limit,
    };
    let told = Box::new(Told(control.clone()));
    CompiledOpener::new(driver, programs, limits).telling(told, HOST_KEEPS)
}

fn row() -> DeviceRegistration {
    let registration = SessionAuthority::open().register(ROW);
    registration.expect("the first registration")
}

/// The device, opened as the claim's start opens it.
fn open(by: CompiledOpener<Functions>) -> Result<Opened, DeviceOpenRefused> {
    by.open_claimed(row(), Ghost::assume_new())
}

fn opened() -> (Opened, Control) {
    let control = Control::default();
    let mut programs = vec![keep(ElementWire::U16), next(), long(), tables()];
    programs.extend([words_of_long(), store(), store_flat(), between()]);
    programs.extend([read_and_taken(), halves_and_whole()]);
    let device = open(opener(programs, &control));
    let device = device.unwrap_or_else(|e| panic!("{:?}", e.file));
    assert_eq!(control.calls(), ["load"; 10]);
    (device, control)
}

/// The words of a refused start.
fn refused_start(programs: Vec<ProgramFile>) -> (String, Vec<String>) {
    let control = Control::default();
    let Err(why) = open(opener(programs, &control)) else {
        panic!("the start took it")
    };
    assert_eq!((why.code, why.held), (REFUSED, None));
    (why.file.expect("the words"), control.calls())
}

/// What stands in a call for proofs alone.
fn no_value<T>() -> Tracked<T> {
    Tracked::assume_new()
}

fn waits<'t>() -> Waits<'t, Opened> {
    Waits {
        device: &[],
        host: no_value(),
        sid: Ghost::assume_new(),
    }
}

fn slot(of: &Opened, bytes: &[u8]) -> CompiledSlot {
    CompiledSlot {
        handle: of.handle,
        range: DevRange::new(0, super::slots::HOST_FIRST, bytes.len() as u64),
        one_copy: false,
        bytes: bytes.to_vec(),
        of: Ghost::assume_new(),
    }
}

fn number(n: u64) -> AffineData {
    let linear = LinearData {
        constant: n as i64,
        terms: vec![],
        stride_terms: vec![],
    };
    AffineData {
        linear,
        words: vec![],
    }
}

/// A launch of the text `text` with a pointer to each of its [`slots`] by the addresses `at`.
fn launch_of(text: [u8; 32], at: &[u64]) -> LaunchData {
    let pointer = |at: &u64| ArgData::Ptr {
        buffer: BufferIx(0),
        offset: number(*at),
    };
    LaunchData {
        kernel: 0,
        rank: 0,
        device: ROW,
        digest: text.to_vec(),
        grid: vec![number(1)],
        block: vec![number(1)],
        peer: None,
        args: slots(text, at).iter().map(pointer).collect(),
        comm: None,
    }
}

/// The device, and what a session does with it.
struct Session {
    device: Opened,
    control: Control,
}

impl Session {
    fn new() -> Self {
        let (device, control) = opened();
        Session { device, control }
    }

    fn alloc(&mut self, len: u64) -> u64 {
        self.device.memory.alloc(len).expect("addresses")
    }

    fn pack(&mut self, launches: &[LaunchData]) -> Result<CompiledLaunch, Fault> {
        let frame = InvocationFrame {
            bases: vec![(0, ROW, 0)],
            params: vec![],
        };
        self.device.pack(&PackIn {
            launches,
            frame: &frame,
        })
    }

    fn launch(&mut self, text: [u8; 32], at: &[u64]) -> Result<CompiledTicket, Fault> {
        let packed = self.pack(&[launch_of(text, at)])?;
        let at = Ghost::assume_new();
        let sent = self.device.launch(0, at, &packed, &waits(), true)?;
        Ok(sent.expect("a ticket was asked for"))
    }

    fn upload(&mut self, at: u64, bytes: &[u8]) -> Result<CompiledTicket, Fault> {
        let to = DevRange::new(ROW, at, bytes.len() as u64);
        let event = Ghost::assume_new();
        let sent = {
            let from = slot(&self.device, bytes);
            self.device.upload(0, event, from, &to, &waits())
        };
        sent.map_err(|(fault, back)| {
            let back = back.map(|slot| slot.bytes);
            let kept = (fault.kind == FaultKind::NotEnqueued).then(|| bytes.to_vec());
            assert_eq!(back, kept, "the slot comes back from a refusal alone");
            fault
        })
    }

    fn read_ticket(&mut self, at: u64, len: usize) -> Result<CompiledTicket, Fault> {
        let from = DevRange::new(ROW, at, len as u64);
        let event = Ghost::assume_new();
        let into = slot(&self.device, &vec![0xee; len]);
        let sent = self.device.read_into(0, event, &from, into, &waits());
        sent.map_err(|(fault, _)| fault)
    }

    fn bytes_of(&mut self, ticket: CompiledTicket) -> Result<Vec<u8>, Fault> {
        self.device.host_wait(&ticket)?;
        let slot = self.device.recycle_event(ticket, no_value());
        Ok(slot.expect("a readback has a slot").bytes)
    }

    fn read(&mut self, at: u64, len: usize) -> Result<Vec<u8>, Fault> {
        let ticket = self.read_ticket(at, len)?;
        self.bytes_of(ticket)
    }

    /// What lies in two arrays of the same length, one behind the other.
    fn both(&mut self, at: u64, len: usize) -> Result<Vec<u8>, Fault> {
        let first = self.read(at, len / 2)?;
        let second = self.read(at + len as u64 / 2, len / 2)?;
        Ok([first, second].concat())
    }

    /// Pages, numbers and a copy, with the numbers uploaded and `KEEP` launched.
    fn kept(first: u8) -> (Self, [u64; 3]) {
        let mut s = Session::new();
        let at = [s.alloc(16), s.alloc(16), s.alloc(16)];
        s.upload(at[1], &[first; 16]).expect("an upload");
        s.launch(KEEP, &at).expect("a launch");
        (s, at)
    }
}

/// The pages after `KEEP` began from zeros: each chip wrote its own first number.
fn pages_after(first: u8) -> Vec<u8> {
    let mut all = vec![0; 16];
    all[0] = first;
    all[8..10].copy_from_slice(&[first, 1]);
    all
}

/// The copy that `KEEP` gives of them.
fn copy_after(first: u8) -> Vec<u8> {
    pages_after(first)
}

fn no<T>(it: Result<T, Fault>, why: &str) {
    let Err(fault) = it else {
        panic!("taken, not refused: {why}")
    };
    assert_eq!(fault.kind, FaultKind::NotEnqueued);
    assert!(has_words(fault.reason, why), "{why}, not {}", fault.reason);
}

/// Whether a fault says these words: they are all of it, or more stands behind them.
fn has_words(said: &str, why: &str) -> bool {
    said.strip_prefix(why)
        .is_some_and(|more| more.is_empty() || more.starts_with(": "))
}

/// Rules 1, 2, 4, 5, 6 and 8, on the good path. The numbers come in three uploads, the pages begin
/// as zeros, and the second launch takes what the first one gives without a wait between.
#[test]
fn a_launch_takes_what_the_one_before_it_gives() {
    let mut s = Session::new();
    s.control.shared().ends = Ends::Never;
    let [pages, numbers, copy, more] = [(); 4].map(|()| s.alloc(16));
    s.upload(numbers + 4, &[5; 8]).expect("the middle");
    s.upload(numbers + 12, &[6; 4]).expect("the end");
    s.upload(numbers, &[7, 0, 0, 0]).expect("the beginning");
    assert!(s.control.calls().is_empty(), "an upload is no call");
    let first = s.launch(KEEP, &[pages, numbers, copy]).expect("first");
    let second = s.launch(NEXT, &[copy, more]).expect("second");
    let calls = s.control.calls();
    assert_eq!(calls.iter().filter(|c| *c == "execute").count(), 2);
    assert!(!calls.contains(&"wait".to_string()), "{calls:?}");
    assert!(s.device.host_query(&second).expect("a state").is_none());
    s.control.shared().ends = Ends::Well;
    assert!(s.device.host_query(&first).expect("a state").is_some());
    assert_eq!(s.both(pages, 16), Ok(pages_after(7)));
    assert_eq!(s.both(copy, 16), Ok(copy_after(7)));
    let one_more: Vec<u8> = copy_after(7).iter().map(|b| b + 1).collect();
    assert_eq!(s.both(more, 16), Ok(one_more));
    s.control.calls();
    assert_eq!(s.read(numbers + 4, 12), Ok([&[5; 8][..], &[6; 4]].concat()));
    let calls = s.control.calls();
    assert!(calls.iter().all(|c| !c.starts_with("read")), "{calls:?}");
}

/// Who asks whether a launch's code is here gets a yes for a text of this device's alone.
#[test]
fn a_device_has_the_programs_that_it_loaded_and_no_other() {
    let (device, _) = opened();
    assert!(device.has_program(&NEXT));
    for other in [&COPY_DIGEST[..], &[9; 32], &NEXT[..31], &[]] {
        assert!(!device.has_program(other), "{other:?}");
    }
}

/// A block of three tables: each byte of table `t` is `first + t`, and what lies between them
/// is 99.
fn block(first: u8) -> Vec<u8> {
    let mut all = vec![99; BLOCK as usize];
    for (t, at) in (0..).zip(TABLES_AT) {
        all[at as usize..][..16].fill(first + t);
    }
    all
}

/// **A step's tables lie side by side in one block, and each pointer of the launch is to its own
/// table.** Each argument gets its own numbers. The next step's block takes the place of all that
/// the launch before it had laid there.
#[test]
fn each_table_of_a_block_goes_to_its_own_argument() {
    let mut s = Session::new();
    let [at, out] = [BLOCK, 96].map(|long| s.alloc(long));
    let mut alive = None;
    for first in [10, 20, 30] {
        s.upload(at, &block(first)).expect("the block");
        // Nothing is left of the arrays that the last launch laid over it: all of it is the new
        // block.
        assert_eq!(s.read(at, BLOCK as usize), Ok(block(first)));
        let [a, b, c] = TABLES_AT.map(|table| at + table);
        s.launch(TABLES, &[a, b, c, out]).expect("a launch");
        let right = [[first; 16], [first + 1; 16], [first + 2; 16]].concat();
        assert_eq!(s.both(out, 96), Ok([&right[..], &right].concat()));
        assert_eq!(s.device.drain(), Ok(Drained::Clean));
        let now = s.control.shared().alive;
        assert_eq!(now, *alive.get_or_insert(now), "no array of an old block");
    }
}

/// **For bytes that only the host has written, the host's copy is the memory**: a new upload is
/// seen by the next launch though an array of the old bytes is on the chips, and with two launches
/// in flight each sees its own. Without an upload between them the array is not sent again.
#[test]
fn each_step_in_flight_sees_the_table_of_its_own_upload() {
    let mut s = Session::new();
    s.control.shared().ends = Ends::Never;
    let [table, one, two] = [(); 3].map(|()| s.alloc(16));
    s.upload(table, &[1; 16]).expect("the first table");
    s.launch(NEXT, &[table, one]).expect("the first step");
    s.upload(table + 4, &[7; 2])
        .expect("a part of the second table");
    s.launch(NEXT, &[table, two]).expect("the second step");
    s.control.shared().ends = Ends::Well;
    let mut second = vec![2; 16];
    second[4..6].fill(8);
    assert_eq!(s.both(one, 16), Ok(vec![2; 16]));
    assert_eq!(s.both(two, 16), Ok(second.clone()));
    s.control.calls();
    s.launch(NEXT, &[table, one])
        .expect("the same table once more");
    let calls = s.control.calls();
    assert!(calls.iter().all(|c| !c.starts_with("send")), "{calls:?}");
    assert_eq!(s.both(one, 16), Ok(second));
}

/// The same bytes by two types, in one launch and in the next one.
#[test]
fn two_types_of_the_same_host_bytes_are_both_right() {
    let mut s = Session::new();
    let [table, out, sum] = [16, 96, 16].map(|long| s.alloc(long));
    let bytes: Vec<u8> = (1..17).collect();
    s.upload(table, &bytes).expect("the table");
    s.launch(TABLES, &[table, table, table, out])
        .expect("a launch");
    s.launch(NEXT, &[table, sum]).expect("a launch");
    assert_eq!(s.both(out, 96), Ok(bytes.repeat(6)));
    assert_eq!(s.both(sum, 16), Ok((2..18).collect()));
}

/// What a program may not take of the host's copy, and of an array that a program gave: not a range
/// that begins inside and ends behind it, not a part of an array, and no bytes of the host's for
/// good.
#[test]
fn a_range_that_no_one_copy_or_array_is_the_memory_of_is_refused() {
    let (mut s, [pages, numbers, copy]) = Session::kept(1);
    let [block, wide, free] = [48, 32, 16].map(|long| s.alloc(long));
    s.upload(block, &[1; 24])
        .expect("a copy with a hole behind it");
    s.launch(NEXT, &[copy, wide]).expect("a launch");
    s.upload(wide + 16, &[1; 16])
        .expect("a copy behind an array");
    let other = s.alloc(16);
    s.control.calls();
    no(s.launch(NEXT, &[block + 20, other]), words::PARTLY_THERE);
    no(s.launch(NEXT, &[wide + 4, other]), words::SEVERAL_ARRAYS);
    s.upload(block + 24, &[1; 8])
        .expect("another copy behind it");
    no(s.launch(NEXT, &[block + 20, other]), words::SEVERAL_ARRAYS);
    s.upload(free, &[1; 16]).expect("pages of the host's");
    let why = words::HOST_BYTES_FOR_GOOD;
    no(s.launch(KEEP, &[free, numbers, other]), why);
    let long = s.alloc(96);
    s.launch(TABLES, &[numbers, numbers, numbers, long])
        .expect("a launch");
    s.control.calls();
    no(s.launch(NEXT, &[long + 16, other]), words::SEVERAL_ARRAYS);
    assert!(s.control.calls().iter().all(|c| c != "execute"));
    assert_eq!(s.both(pages, 16), Ok(pages_after(1)));
}

/// A long copy that a program takes whole leaves the host: the chips' array is the memory then. One
/// of which only a part is taken stays.
#[test]
fn a_long_copy_leaves_the_host_once_a_program_took_all_of_it() {
    let mut s = Session::new();
    let [long, other, sum] = [LONG_BYTES, LONG_BYTES, 16].map(|long| s.alloc(long));
    s.upload(long, &vec![1; LONG_BYTES as usize])
        .expect("a weight");
    s.upload(long, &[5; 4]).expect("it is the host's");
    s.launch(LONG, &[long, other]).expect("a launch");
    s.upload(long + 4, &[6; 4])
        .expect("and still, while nobody saw the launch end");
    let sent = s.launch(LONG, &[long, other]).expect("a launch");
    assert!(s.device.host_wait(&sent).is_ok());
    s.control.calls();
    assert_eq!(s.read(long, 8), Ok(vec![5, 5, 5, 5, 6, 6, 6, 6]));
    let calls = s.control.calls();
    assert!(calls.iter().any(|c| c.starts_with("read")), "{calls:?}");
    s.launch(LONG, &[long, other]).expect("once more");
    s.upload(long, &vec![9; LONG_BYTES as usize])
        .expect("a new weight");
    s.launch(NEXT, &[long, sum]).expect("a launch");
    assert_eq!(s.both(sum, 16), Ok(vec![10; 16]));
}

/// Whether the host has the bytes of the long range at `at`, all of them `right`.
fn the_host_has(s: &mut Session, at: u64, right: u8) -> bool {
    let there = s.device.memory.read(s.device.story.ask(), at, LONG_BYTES);
    let Ok(ReadPlan::Bytes(bytes)) = there else {
        return false;
    };
    assert!(bytes.iter().all(|b| *b == right));
    true
}

/// Two launches in flight took a long copy whole. That one of them is over says nothing of the
/// bytes: the chips' array takes their place once its own copy is known to be over, also while the
/// second launch runs. When the first fails, the host has its bytes still.
#[test]
fn a_long_copy_of_two_launches_leaves_with_the_end_of_its_own_copy() {
    for fails in [false, true] {
        let mut s = Session::new();
        s.control.shared().copies_run = true;
        s.control.shared().ends = Ends::Never;
        let [long, one, two] = [LONG_BYTES; 3].map(|long| s.alloc(long));
        s.upload(long, &vec![3; LONG_BYTES as usize])
            .expect("a weight");
        let first = s.launch(LONG, &[long, one]).expect("a launch");
        let second = s.launch(LONG, &[long, two]).expect("a launch");
        assert!(s.device.host_query(&second).expect("an answer").is_none());
        assert!(the_host_has(&mut s, long, 3), "nobody saw an end");
        if fails {
            s.control.shared().failed = Some(0);
            assert!(s.device.host_wait(&second).is_err());
            assert!(the_host_has(&mut s, long, 3), "the first one failed");
            s.device.abandon();
            continue;
        }
        s.control.shared().over = 1;
        assert!(s.device.host_query(&first).expect("an answer").is_some());
        assert!(the_host_has(&mut s, long, 3), "its copy still runs");
        s.control.shared().copies_run = false;
        assert!(s.device.host_query(&first).expect("an answer").is_some());
        assert!(s.device.host_query(&second).expect("an answer").is_none());
        assert!(
            !the_host_has(&mut s, long, 3),
            "the array is the memory now"
        );
        s.control.shared().ends = Ends::Well;
        assert_eq!(s.read(two + 5, 2), Ok(vec![4, 4]));
        assert_eq!(s.read(long + 5, 2), Ok(vec![3, 3]));
    }
}

/// The launch that takes a long copy whole fails: the host has its bytes still, and the handle has
/// ended.
#[test]
fn a_long_copy_stays_when_the_launch_that_took_it_fails() {
    for fails_at in [0, 1] {
        let mut s = Session::new();
        s.control.shared().copies_run = true;
        let [long, other, zeros, sum] = [LONG_BYTES, LONG_BYTES, 16, 16].map(|long| s.alloc(long));
        s.upload(long, &vec![3; LONG_BYTES as usize])
            .expect("a weight");
        s.control.shared().failed = Some(fails_at);
        // The one before it, or it.
        s.launch(NEXT, &[zeros, sum]).expect("a launch");
        let sent = s.launch(LONG, &[long, other]).expect("a launch");
        assert!(s.device.host_wait(&sent).is_err());
        assert!(s.device.ended.is_some());
        let there = s.device.memory.read(s.device.story.ask(), long, LONG_BYTES);
        let Ok(ReadPlan::Bytes(bytes)) = there else {
            panic!("the host gave its bytes up")
        };
        assert!(bytes.iter().all(|b| *b == 3));
    }
}

/// Rule 3. Each fault alone; the driver is never asked.
#[test]
fn a_launch_that_no_program_takes_is_not_packed() {
    let (mut s, at) = Session::kept(1);
    s.control.calls();
    let good = || launch_of(KEEP, &at);
    let with = |change: &dyn Fn(&mut LaunchData)| {
        let mut launch = good();
        change(&mut launch);
        [launch]
    };
    let scalar = ArgData::Scalar {
        value: number(1),
        width: 4,
    };
    let cases: Vec<([LaunchData; 1], &str)> = vec![
        (with(&|l| l.digest = vec![9; 32]), words::UNKNOWN_PROGRAM),
        (with(&|l| l.digest.truncate(31)), words::UNKNOWN_PROGRAM),
        (with(&|l| l.args[1] = scalar.clone()), words::NO_POINTER),
        (with(&|l| l.args[2] = ArgData::Null), words::NO_POINTER),
        (with(&|l| l.args.truncate(2)), words::ARGUMENT_COUNT),
        (with(&|l| l.args.push(ArgData::Null)), words::ARGUMENT_COUNT),
        (with(&|l| l.grid = vec![number(2)]), words::GRID),
        (with(&|l| l.block = vec![number(1), number(4)]), words::GRID),
        (with(&|l| l.grid = vec![]), words::GRID),
    ];
    for (launch, why) in &cases {
        no(s.pack(launch), why);
    }
    no(s.pack(&[good(), good()]), words::ONE_LAUNCH);
    let frame = InvocationFrame {
        bases: vec![(0, ROW + 1, 0)],
        params: vec![],
    };
    let elsewhere = PackIn {
        launches: &[good()],
        frame: &frame,
    };
    no(s.device.pack(&elsewhere), words::OTHER_DEVICE);
    assert!(s.pack(&[good()]).is_ok());
    assert!(s.control.calls().is_empty());
}

/// Rule 4. Each fault alone, then the bytes are as they were and the same device goes on.
#[test]
fn a_launch_whose_arguments_are_not_there_is_refused() {
    let (mut s, [pages, numbers, copy]) = Session::kept(1);
    let fresh = s.alloc(16);
    let [wide, holes] = [(); 2].map(|()| s.alloc(32));
    s.launch(NEXT, &[copy, holes + 8]).expect("a launch");
    s.control.calls();
    let cases = [
        (NEXT, vec![holes + 4, fresh], words::PARTLY_THERE),
        (NEXT, vec![pages, fresh], words::OTHER_ARRAY),
        (NEXT, vec![1, fresh], words::OUTSIDE),
        (NEXT, vec![copy, fresh + 8], words::OUTSIDE),
        (KEEP, vec![pages, numbers, pages], words::RESULTS_OVERLAP),
        (KEEP, vec![wide, wide + 8, fresh], words::ARGUMENTS_OVERLAP),
        (KEEP, vec![pages, pages, fresh], words::ARGUMENTS_OVERLAP),
    ];
    for (text, at, why) in cases {
        no(s.launch(text, &at), why);
    }
    assert!(s.control.calls().is_empty(), "nothing was sent");
    assert_eq!(s.both(pages, 16), Ok(pages_after(1)));
}

/// **What a program takes for good shares no byte with another argument, before it or behind it.**
/// Two that it only reads may be one range.
#[test]
fn what_is_taken_for_good_is_held_against_the_arguments_on_both_sides() {
    let (mut s, [pages, numbers, _]) = Session::kept(1);
    let fresh = s.alloc(16);
    s.control.calls();
    for at in [
        [pages, pages, numbers, fresh],
        [numbers, pages, pages, fresh],
    ] {
        no(s.launch(BETWEEN, &at), words::ARGUMENTS_OVERLAP);
    }
    assert!(s.control.calls().is_empty(), "nothing was sent");
    s.launch(BETWEEN, &[numbers, pages, numbers, fresh])
        .expect("two that are only read are one range");
    assert_eq!(s.both(fresh, 16), Ok(copy_after(1)));
}

/// A byte that nothing was laid over is zero, for a program that only reads and for a readback
/// alike.
#[test]
fn what_nothing_was_laid_over_is_zero() {
    let mut s = Session::new();
    let [empty, half, sum] = [(); 3].map(|()| s.alloc(16));
    s.launch(NEXT, &[empty, sum]).expect("a launch");
    assert_eq!(s.both(sum, 16), Ok(vec![1; 16]));
    s.upload(half + 4, &[8; 4]).expect("an upload");
    let mut right = vec![0; 16];
    right[4..8].copy_from_slice(&[8; 4]);
    assert_eq!(s.read(half, 16), Ok(right.clone()));
    s.launch(NEXT, &[half, sum]).expect("a launch");
    right.iter_mut().for_each(|b| *b += 1);
    assert_eq!(s.both(sum, 16), Ok(right));
    // The tail behind a short array, and a range that is both.
    let long = s.alloc(32);
    s.launch(NEXT, &[empty, long]).expect("a launch");
    assert_eq!(s.read(long + 16, 16), Ok(vec![0; 16]));
    no(s.read(long + 8, 16), words::READ_SEVERAL);
}

/// Rule 4: an argument that a newer array covers in part is no array any more; the tail of the old
/// one is still its own (rule 1).
#[test]
fn a_shorter_array_over_the_front_leaves_the_tail_of_the_longer() {
    let (mut s, [pages, numbers, copy]) = Session::kept(1);
    let other = s.alloc(16);
    let room = s.alloc(32);
    s.upload(room, &[4; 32]).expect("an upload");
    s.launch(NEXT, &[room + 16, other]).expect("a launch");
    s.launch(KEEP, &[pages, numbers, room]).expect("a launch");
    s.launch(NEXT, &[room, copy]).expect("the newest is whole");
    // Over bytes 4 to 20 lie two more: none that they cover is a whole array now.
    s.launch(NEXT, &[copy, room + 4]).expect("a launch");
    no(s.launch(NEXT, &[room, other]), words::SEVERAL_ARRAYS);
    no(s.launch(NEXT, &[room + 16, other]), words::SEVERAL_ARRAYS);
    assert_eq!(s.read(room, 4), Ok(copy_after(1)[..4].to_vec()));
    assert_eq!(s.read(room + 24, 8), Ok(vec![4; 8]));
    no(s.read(room, 16), words::READ_SEVERAL);
}

/// Arrays that no byte is left of are freed, and a close frees the others.
#[test]
fn what_is_covered_is_freed_and_a_close_frees_the_rest() {
    let (mut s, [pages, numbers, copy]) = Session::kept(1);
    let more = s.alloc(16);
    s.launch(NEXT, &[copy, more]).expect("a launch");
    assert_eq!(s.device.drain(), Ok(Drained::Clean));
    let alive = s.control.shared().alive;
    assert_eq!(alive, 4 * CHIPS, "pages, numbers, copy, more");
    for _ in 0..5 {
        s.upload(numbers, &[2; 16]).expect("an upload");
        s.launch(KEEP, &[pages, numbers, copy]).expect("a launch");
        s.launch(NEXT, &[copy, more]).expect("a launch");
    }
    assert_eq!(s.device.drain(), Ok(Drained::Clean));
    assert_eq!(s.control.shared().alive, alive);
    s.control.calls();
    let control = s.control.clone();
    assert_eq!(s.device.close(), Ok(()));
    assert_eq!(control.shared().alive, 0);
    assert_eq!(control.calls().last().map(String::as_str), Some("close"));
}

/// Rule 5: a part of what the host gave is changed, and the whole goes again before the next
/// launch.
#[test]
fn an_upload_into_a_part_of_the_hosts_array_sends_the_whole_again() {
    let mut s = Session::new();
    let [table, sum] = [(); 2].map(|()| s.alloc(16));
    s.upload(table, &[10; 16]).expect("the table");
    s.launch(NEXT, &[table, sum]).expect("a launch");
    s.control.calls();
    // Two bytes of one chip's and one of the other's.
    s.upload(table + 6, &[20, 21, 22]).expect("a part");
    assert!(s.control.calls().is_empty());
    s.launch(NEXT, &[table, sum]).expect("a launch");
    let sent = s.control.calls();
    assert_eq!(
        sent.iter().filter(|c| *c == "send 8").count(),
        2,
        "{sent:?}"
    );
    let mut right = vec![11; 16];
    right[6..9].copy_from_slice(&[21, 22, 23]);
    assert_eq!(s.both(sum, 16), Ok(right));
}

/// **Two plans that share a range**, one after the other, both ways round and several times: a long
/// result and then a short block of tables, a short result and then a long block. Each step has its
/// own words.
#[test]
fn plans_of_other_sizes_share_their_ranges() {
    let mut s = Session::new();
    let [home, out, sum] = [128, 96, 16].map(|long| s.alloc(long));
    let tables = |first: u8| [[first; 16], [first + 1; 16], [first + 2; 16]].concat();
    let mut alive = None;
    for first in [10, 20, 30] {
        // The large plan has its tables in the range, and then a long result.
        s.upload(home, &tables(first)).expect("a long block");
        s.launch(TABLES, &[home, home + 16, home + 32, out])
            .expect("the large plan's step");
        assert_eq!(s.both(out, 96), Ok(tables(first).repeat(2)));
        s.upload(out, &tables(first + 5))
            .expect("a block over a part of its result");
        s.launch(TABLES, &[out, out + 16, out + 32, home])
            .expect("the large plan's other step");
        assert_eq!(s.both(home, 96), Ok(tables(first + 5).repeat(2)));
        // The small plan has a short block there, and then a short result.
        s.upload(home, &[first; 16]).expect("a short block");
        s.launch(NEXT, &[home, sum]).expect("the small plan's step");
        assert_eq!(s.both(sum, 16), Ok(vec![first + 1; 16]));
        s.upload(sum, &[first + 7; 16]).expect("a block");
        s.launch(NEXT, &[sum, home])
            .expect("the small plan's other step");
        assert_eq!(s.both(home, 16), Ok(vec![first + 8; 16]));
        assert_eq!(s.device.drain(), Ok(Drained::Clean));
        let now = s.control.shared().alive;
        assert_eq!(now, *alive.get_or_insert(now), "nothing piles up");
    }
}

/// The planted reverse: whoever asks for what the short block did not cover, or for both, is
/// refused before anything is sent, and so is a program that takes pages for good which another
/// plan's block lies over.
#[test]
fn what_a_shorter_block_left_of_an_array_is_no_array() {
    let (mut s, [pages, numbers, copy]) = Session::kept(1);
    let [home, out] = [96, 16].map(|long| s.alloc(long));
    s.launch(TABLES, &[numbers, numbers, numbers, home])
        .expect("a long result");
    s.upload(home, &[7; 16])
        .expect("a short block over its front");
    s.upload(pages + 4, &[7; 4])
        .expect("a block over a part of the pages");
    s.control.calls();
    for at in [home + 8, home + 16, home + 80] {
        no(s.launch(NEXT, &[at, out]), words::SEVERAL_ARRAYS);
    }
    no(
        s.launch(KEEP, &[pages, numbers, copy]),
        words::SEVERAL_ARRAYS,
    );
    no(s.read(home, 96), words::READ_SEVERAL);
    no(s.read(home + 8, 16), words::READ_SEVERAL);
    no(s.read(pages, 16), words::READ_SEVERAL);
    assert!(s.control.calls().is_empty(), "nothing was sent");
    assert_eq!(s.both(home, 16), Ok(vec![7; 16]));
    s.launch(NEXT, &[home, out]).expect("the block itself");
    assert_eq!(s.both(out, 16), Ok(vec![8; 16]));
}

/// **The first refusal about a range names all of it**: who asks, the range by its allocation, and
/// each thing that lies there with its own range and the program that laid it. Later ones have the
/// fixed words.
#[test]
fn a_refusal_about_a_range_names_the_range_and_what_lies_there() {
    let mut s = Session::new();
    let [numbers, home, out] = [16, 128, 16].map(|long| s.alloc(long));
    s.launch(TABLES, &[numbers, numbers, numbers, home + 16])
        .expect("a result");
    s.upload(home + 8, &[7; 16])
        .expect("a block over its front");
    let fault = s
        .launch(NEXT, &[home + 20, out])
        .map(|_| ())
        .expect_err("a refusal");
    let right = format!(
        "{}: argument 0 of program 0202020202020202 asks for 8 bytes from 20 on of allocation 1 (128 bytes)\
         ; there lies the host's bytes over 16 bytes from 8 on of allocation 1 (128 bytes), bytes 4 of it from 12 on\
         ; there lies an array U8[48] laid by program 0404040404040404 over 48 bytes from 16 on of allocation 1 \
         (128 bytes), bytes 4 of it from 8 on",
        words::SEVERAL_ARRAYS
    );
    assert_eq!(fault.reason, right);
    let again = s
        .launch(NEXT, &[home + 20, out])
        .map(|_| ())
        .expect_err("a refusal");
    assert_eq!(again.reason, words::SEVERAL_ARRAYS);
}

/// The same of a weight whose host bytes are gone.
#[test]
fn a_part_of_a_weight_that_left_the_host_is_no_weight() {
    let mut s = Session::new();
    let [long, other, sum] = [LONG_BYTES, LONG_BYTES, 16].map(|long| s.alloc(long));
    s.upload(long, &vec![1; LONG_BYTES as usize])
        .expect("a weight");
    s.launch(LONG, &[long, other]).expect("a launch");
    assert_eq!(s.device.drain(), Ok(Drained::Clean));
    s.upload(long, &[3; 16]).expect("a block over its front");
    s.control.calls();
    no(s.launch(LONG, &[long, other]), words::SEVERAL_ARRAYS);
    assert!(s.control.calls().is_empty(), "nothing was sent");
    s.launch(NEXT, &[long, sum]).expect("the block itself");
    assert_eq!(s.both(sum, 16), Ok(vec![4; 16]));
    assert_eq!(s.read(other + 3, 2), Ok(vec![2, 2]));
}

/// Rule 6.
#[test]
fn a_readback_is_of_what_one_array_holds() {
    let (mut s, [pages, _, copy]) = Session::kept(1);
    let host = s.alloc(32);
    s.upload(host, &[1; 8]).expect("an upload");
    s.upload(host + 8, &[2; 8]).expect("an upload");
    s.control.calls();
    assert_eq!(s.read(host + 4, 8), Ok([[1; 4], [2; 4]].concat()));
    let asked = s.control.calls();
    assert!(
        asked.iter().all(|c| c == "wait"),
        "the host has these bytes: {asked:?}"
    );
    // A part is cut from a read of the whole.
    assert_eq!(s.read(copy + 9, 4), Ok(copy_after(1)[9..13].to_vec()));
    assert_eq!(s.read(pages + 8, 2), Ok(vec![1, 1]));
    no(s.read(copy + 6, 4), words::READ_SEVERAL);
    no(s.read(pages + 8, 16), words::OUTSIDE);
    no(s.read(pages, 0), words::NO_BYTES);
    // What was asked for before the next launch is what was there then.
    let numbers = s.alloc(16);
    s.upload(numbers, &[8; 16]).expect("an upload");
    let before = s.read_ticket(pages + 8, 8).expect("a readback");
    s.launch(KEEP, &[pages, numbers, copy]).expect("a launch");
    assert_eq!(s.bytes_of(before), Ok(pages_after(1)[8..].to_vec()));
    assert_eq!(s.both(pages, 16), Ok(pages_after(8)));
}

/// A read of the pages is begun, and before it is over a launch takes them in place. The launch
/// does not wait for it, and the read gives the bytes that were there when it was begun.
#[test]
fn a_running_read_gives_the_pages_as_they_were_before_the_launch_that_took_them() {
    let (mut s, [pages, numbers, copy]) = Session::kept(1);
    s.upload(numbers, &[2; 16]).expect("an upload");
    s.control.shared().ends = Ends::Never;
    s.control.calls();
    let read = s.read_ticket(pages + 8, 8).expect("a readback");
    let sent = s.launch(KEEP, &[pages, numbers, copy]).expect("a launch");
    let calls = s.control.calls();
    let place = |what: &str| calls.iter().position(|c| c.starts_with(what));
    assert!(place("read").expect("a read") < place("execute").expect("an execution"));
    assert!(!calls.contains(&"wait".to_string()), "{calls:?}");
    assert!(s.device.host_query(&read).expect("an answer").is_none());
    s.control.shared().ends = Ends::Well;
    assert!(s.device.host_wait(&sent).is_ok());
    assert_eq!(s.bytes_of(read), Ok(pages_after(1)[8..].to_vec()));
    assert_eq!(s.both(pages, 16), Ok(pages_after(2)));
}

/// Rule 7: the driver's own refusal began nothing, and the same launch is good again.
#[test]
fn a_refusal_of_the_driver_changes_nothing() {
    let (mut s, at) = Session::kept(1);
    s.upload(at[1], &[2; 16]).expect("an upload");
    s.control.shared().fails = Some(Fails::Refused);
    let right = format!("{}, execute: planted", words::DRIVER_REFUSED);
    no(s.launch(KEEP, &at), &right);
    assert_eq!(s.both(at[0], 16), Ok(pages_after(1)));
    s.launch(KEEP, &at).expect("a launch");
    assert_eq!(s.both(at[0], 16), Ok(pages_after(2)));
}

/// **A chip without memory**: the first refusal says the call, the bytes and the chip, and what the
/// driver says. The second has the fixed words. Both have the driver's code, and the handle goes on
/// after them: for bytes of the host's and for zeros alike.
#[test]
fn the_first_refusal_of_the_driver_says_what_was_asked_of_which_chip() {
    for zeros in [false, true] {
        let (mut s, [pages, numbers, copy]) = Session::kept(1);
        let at = if zeros {
            [s.alloc(16), numbers, copy]
        } else {
            s.upload(numbers, &[2; 16]).expect("an upload");
            [pages, numbers, copy]
        };
        let bytes = if zeros { 8 } else { 16 };
        s.control.shared().full = Some(1);
        let mut refusal = || {
            let fault = s.launch(KEEP, &at).map(|_| ()).expect_err("a refusal");
            assert_eq!(fault.kind, FaultKind::NotEnqueued);
            assert_eq!(fault.code(), Some(13));
            fault.reason
        };
        let right = format!(
            "{}, to_device of {bytes} bytes on chip 1: {NO_MEMORY}",
            words::DRIVER_REFUSED
        );
        assert_eq!(refusal(), right);
        assert_eq!(refusal(), words::DRIVER_REFUSED);
        assert!(s.device.usable && s.device.ended.is_none());
        s.control.shared().full = None;
        s.launch(KEEP, &at).expect("there is memory again");
        assert_eq!(
            s.both(pages, 16),
            Ok(pages_after(if zeros { 1 } else { 2 }))
        );
    }
}

/// After an end nothing is sent or read, and no wait gives evidence, also of what was over before.
fn ended(s: &mut Session, at: [u64; 3], over: &CompiledTicket) {
    assert!(!s.device.usable);
    let said = s.device.ended.expect("the last words").why;
    s.control.calls();
    no(s.launch(KEEP, &at), said);
    no(s.upload(at[1], &[0; 16]), said);
    no(s.both(at[0], 16), said);
    for answer in [
        s.device.host_wait(over).map(|_| ()),
        s.device.host_query(over).map(|_| ()),
    ] {
        let answer = answer.map_err(|f| (f.kind, f.reason));
        assert_eq!(answer, Err((FaultKind::Device, said)));
    }
    assert!(s.control.calls().is_empty());
}

/// Rule 7: nobody knows what the device did.
#[test]
fn an_uncertain_launch_ends_the_handle() {
    let (mut s, at) = Session::kept(1);
    let over = s.launch(NEXT, &[at[2], at[1]]).expect("a launch");
    assert!(s.device.host_wait(&over).is_ok());
    s.upload(at[1], &[2; 16]).expect("an upload");
    s.control.shared().fails = Some(Fails::Uncertain);
    let fault = s.launch(KEEP, &at).map(|_| ()).expect_err("a fault");
    assert_eq!(
        (fault.kind, fault.code()),
        (FaultKind::MaybeEnqueued, Some(13))
    );
    ended(&mut s, at, &over);
    assert!(s.device.drain().is_err());
    let alive = s.control.shared().alive;
    let control = s.control.clone();
    s.device.abandon();
    assert_eq!(control.shared().alive, alive, "nothing is freed");
    assert!(!control.calls().contains(&"close".to_string()));
}

/// The same of a chip that is full by the library's own word, as it is on a TPU: the copy may have
/// begun.
#[test]
fn a_chip_that_is_full_by_the_librarys_word_ends_the_handle() {
    let (mut s, at) = Session::kept(1);
    let over = s.launch(NEXT, &[at[2], at[1]]).expect("a launch");
    assert!(s.device.host_wait(&over).is_ok());
    s.upload(at[1], &[2; 16]).expect("an upload");
    s.control.shared().full_at_the_library = Some(1);
    let fault = s.launch(KEEP, &at).map(|_| ()).expect_err("a fault");
    assert_eq!(
        (fault.kind, fault.code()),
        (FaultKind::MaybeEnqueued, Some(13))
    );
    let right = format!(
        "{}, to_device of 16 bytes on chip 1: {NO_MEMORY}",
        words::DRIVER_ENDED
    );
    assert_eq!(fault.reason, right);
    ended(&mut s, at, &over);
}

/// **The driver's own words reach the session**: out of the launch that ended the handle, and out
/// of every later wait, question, drain and refusal. They are made once: 100 later calls of each
/// kind give the very same text.
#[test]
fn the_drivers_words_come_out_of_every_call_after_the_end() {
    let (mut s, at) = Session::kept(1);
    let before = s.launch(NEXT, &[at[2], at[1]]).expect("a launch");
    s.upload(at[1], &[2; 16]).expect("an upload");
    s.control.shared().fails = Some(Fails::Uncertain);
    let first = s.launch(KEEP, &at).map(|_| ()).expect_err("a fault");
    assert_eq!(first.code(), Some(13));
    let right = format!("{}, execute: {NO_MEMORY}", words::DRIVER_ENDED);
    assert_eq!(first.reason, right);
    // Another failure after it does not change them.
    s.control.shared().ends = Ends::Failed;
    for _ in 0..100 {
        let later = [
            s.launch(KEEP, &at).map(|_| ()),
            s.upload(at[1], &[0; 16]).map(|_| ()),
            s.both(at[0], 16).map(|_| ()),
            s.device.host_wait(&before).map(|_| ()),
            s.device.host_query(&before).map(|_| ()),
            s.device.drain().map(|_| ()),
            s.device.no_abort_yet(),
        ];
        for fault in later {
            let said = fault.expect_err("a fault").reason;
            assert!(std::ptr::eq(said, first.reason), "another text: {said}");
        }
    }
    s.control.shared().close_fails = true;
    let closed = s.device.close().expect_err("the close failed");
    assert!(std::ptr::eq(closed.reason, first.reason));
}

/// The same of a program that failed as it ran, told by a wait and by a drain, and of a close.
#[test]
fn a_wait_a_drain_and_a_close_say_the_drivers_words() {
    let right = format!("{}, the end of an execute: {HALTED}", words::DRIVER_ENDED);
    let (mut s, at) = Session::kept(1);
    s.control.shared().ends = Ends::Failed;
    let sent = s.launch(NEXT, &[at[2], at[1]]).expect("a launch");
    let waited = s.device.host_wait(&sent).map(|_| ()).expect_err("a fault");
    assert_eq!((waited.code(), waited.reason), (Some(13), &right[..]));
    let (mut s, _) = Session::kept(1);
    s.control.shared().ends = Ends::Failed;
    let drained = s.device.drain().expect_err("a fault");
    assert_eq!((drained.code(), drained.reason), (Some(13), &right[..]));
    let (mut s, _) = Session::kept(1);
    assert_eq!(s.device.drain(), Ok(Drained::Clean));
    s.control.shared().close_fails = true;
    let closed = s.device.close().expect_err("the close failed");
    let right = format!("{}, close: {HALTED}", words::DRIVER_ENDED);
    assert_eq!((closed.code(), closed.reason), (Some(13), &right[..]));
}

/// Rule 7: a program that failed as it ran, and one that does not end.
#[test]
fn a_failed_or_a_late_program_ends_the_handle() {
    for ends in [Ends::Failed, Ends::Never] {
        let (mut s, at) = Session::kept(1);
        s.control.shared().ends = ends;
        let sent = s.launch(NEXT, &[at[2], at[1]]).expect("a launch");
        let fault = s.device.host_wait(&sent).map(|_| ()).expect_err("a fault");
        assert_eq!(fault.kind, FaultKind::Device);
        ended(&mut s, at, &sent);
        s.device.abandon();

        let (mut s, _) = Session::kept(1);
        s.control.shared().ends = ends;
        assert_eq!(s.device.drain().map_err(|f| f.kind), Err(FaultKind::Device));
        assert!(!s.device.usable);
        s.device.abandon();
    }
}

/// A wait, and a question, that must be answered by the failure of an earlier call. Then the handle
/// is dead.
fn fails_by_an_earlier_one(mut s: Session, at: [u64; 3], ticket: CompiledTicket, ask: bool) {
    let answer = if ask {
        s.device.host_query(&ticket).map(|_| ())
    } else {
        s.device.host_wait(&ticket).map(|_| ())
    };
    let fault = answer.expect_err("the failure before it");
    assert_eq!((fault.kind, fault.code()), (FaultKind::Device, Some(13)));
    ended(&mut s, at, &ticket);
    assert!(s.device.no_abort_yet().is_err());
    s.device.abandon();
}

/// **Ends are told in the order of the log.** The first launch fails as it runs, and what comes
/// after it is fine: a launch, an upload, a readback between them, a readback of host bytes, and
/// one of an array that the failed launch never had. A wait for the later one alone fails, and so
/// does a question.
#[test]
fn a_failure_is_the_answer_to_every_later_wait() {
    type Later = fn(&mut Session, [u64; 3], u64) -> CompiledTicket;
    let later: [Later; 5] = [
        |s, at, more| s.launch(NEXT, &[at[2], more]).expect("a launch"),
        |s, _, more| s.upload(more, &[1; 16]).expect("an upload"),
        |s, at, more| {
            let _between = s.read_ticket(at[0], 8).expect("a readback");
            s.upload(more, &[1; 16]).expect("an upload")
        },
        |s, _, more| s.read_ticket(more, 16).expect("a readback of zeros"),
        |s, _, more| {
            let other = s.alloc(16);
            s.launch(NEXT, &[other, more]).expect("a launch");
            s.read_ticket(more, 8).expect("a readback")
        },
    ];
    for later in later {
        for ask in [false, true] {
            let (mut s, at) = Session::kept(1);
            let more = s.alloc(16);
            s.control.shared().failed = Some(0);
            let ticket = later(&mut s, at, more);
            fails_by_an_earlier_one(s, at, ticket, ask);
        }
    }
}

/// The clean twin: while the first launch runs, no later call is over; then all are.
#[test]
fn nothing_is_over_while_an_earlier_launch_runs() {
    let mut s = Session::new();
    s.control.shared().ends = Ends::Never;
    let [pages, numbers, copy, more] = [(); 4].map(|()| s.alloc(16));
    let before = s.upload(numbers, &[1; 16]).expect("an upload");
    let over = |s: &mut Session, t: &CompiledTicket| {
        let answer = s.device.host_query(t).expect("an answer");
        answer.is_some()
    };
    assert!(over(&mut s, &before), "nothing runs before it");
    let first = s.launch(KEEP, &[pages, numbers, copy]).expect("a launch");
    let all = [
        first,
        s.upload(more, &[2; 16]).expect("an upload"),
        s.read_ticket(more, 16).expect("a readback"),
        s.read_ticket(copy, 8).expect("a readback"),
    ];
    assert!(all.iter().all(|t| !over(&mut s, t)));
    assert!(over(&mut s, &before));
    s.control.shared().ends = Ends::Well;
    assert!(all.iter().rev().all(|t| over(&mut s, t)));
    let [_, _, host, array] = all;
    assert_eq!(s.bytes_of(array), Ok(copy_after(1)[..8].to_vec()));
    assert_eq!(s.bytes_of(host), Ok(vec![2; 16]));
}

/// A launch past the most that may be in flight waits for the oldest one.
#[test]
fn one_launch_too_many_waits_for_the_oldest() {
    let (mut s, [_, _, copy]) = Session::kept(1);
    let more = s.alloc(16);
    s.launch(NEXT, &[copy, more]).expect("a launch");
    assert!(!s.control.calls().contains(&"wait".to_string()));
    s.launch(NEXT, &[copy, more]).expect("a launch");
    assert_eq!(s.device.story.ask().steps_in_flight(), 2);
    s.control.shared().ends = Ends::Never;
    let fault = s.launch(NEXT, &[copy, more]).map(|_| ()).expect_err("late");
    assert_eq!(fault.kind, FaultKind::MaybeEnqueued);
    s.device.abandon();
}

/// A session packs every event of a plan, and some have no launch on this device: one of another
/// device, and one of none at all. They are packed to nothing, and nobody launches one: that is
/// refused, and nothing is sent.
#[test]
fn an_event_without_a_launch_here_is_packed_to_nothing_and_never_launched() {
    let mut s = Session::new();
    let mut elsewhere = launch_of([9; 32], &[1]);
    elsewhere.device = ROW + 1;
    for launches in [&[][..], &[elsewhere]] {
        let packed = s.pack(launches).expect("nothing to refuse");
        let sent = s
            .device
            .launch(0, Ghost::assume_new(), &packed, &waits(), true);
        no(sent.map(|_| ()), words::NOTHING_TO_LAUNCH);
    }
    assert!(s.device.usable);
    assert!(s.control.calls().is_empty());
}

/// A new result over bytes that its own launch was given: over an argument that is only read, whole
/// and in part, and over the tail of one that the program takes for good. Apart from them the same
/// launches are taken.
#[test]
fn a_new_result_over_an_argument_of_its_launch_is_refused() {
    let (mut s, [pages, numbers, copy]) = Session::kept(1);
    let [wide, long] = [(); 2].map(|()| s.alloc(32));
    s.upload(wide, &[3; 16]).expect("an upload");
    s.control.calls();
    let why = words::RESULT_OVER_ARGUMENT;
    no(s.launch(NEXT, &[copy, copy]), why);
    no(s.launch(NEXT, &[wide, wide + 8]), why);
    no(s.launch(KEEP, &[pages, numbers, numbers]), why);
    // A donated one comes back in place, so a new result over its tail meets that result first.
    no(
        s.launch(KEEP, &[long, numbers, long + 8]),
        words::RESULTS_OVERLAP,
    );
    assert!(s.control.calls().is_empty(), "nothing was sent");
    assert_eq!(s.both(copy, 16), Ok(copy_after(1)));
    s.launch(NEXT, &[wide, wide + 16]).expect("beside it");
    s.launch(KEEP, &[long, numbers, long + 16])
        .expect("beside it");
    assert_eq!(s.both(wide + 16, 16), Ok(vec![4; 16]));
}

/// The start: pages that come back in place are of whole numbers. As `Bf16` the start is refused by
/// the words of the check, before anything is loaded; as `U16` it is taken.
#[test]
fn kept_pages_of_floats_refuse_the_start_and_their_whole_number_twin_is_taken() {
    let (why, calls) = refused_start(vec![next(), keep(ElementWire::Bf16)]);
    assert!(
        why.contains("may change bits of it that nobody wrote"),
        "{why}"
    );
    assert!(why.contains("0101010101"), "it names the program: {why}");
    assert_eq!(
        calls,
        ["close"],
        "nothing was loaded, and the device is at rest"
    );
    let control = Control::default();
    let taken = open(opener(vec![next(), keep(ElementWire::U16)], &control));
    assert!(taken.is_ok());
    assert_eq!(control.calls(), ["load"; 2]);
}

/// The start: each other program that cannot be what a launch asks for.
#[test]
fn a_program_that_no_launch_could_name_refuses_the_start() {
    let with = |change: &dyn Fn(&mut ProgramFile)| {
        let mut file = keep(ElementWire::U16);
        change(&mut file);
        vec![file]
    };
    let cases = [
        (with(&|f| f.wire.mesh = 4), "a program for 4 chips"),
        (
            with(&|f| f.wire.takes[2].donated = true),
            "is taken for good and does not come back in place",
        ),
        (
            with(&|f| f.wire.takes[2].slot = 6),
            "argument 2 of its launch",
        ),
        (
            with(&|f| f.wire.takes[2].array.shape = vec![0]),
            "an array of no bytes",
        ),
        (
            with(&|f| f.wire.takes[2].array.place = on(0)),
            "chip 1 has other arguments",
        ),
        (vec![next(), next()], "its text was given twice"),
    ];
    for (programs, why) in cases {
        let (said, calls) = refused_start(programs);
        assert!(said.contains(why), "{said}");
        assert_eq!(calls, ["close"], "{why}");
    }
    let (said, calls) = refused_start(with(&|f| f.bytes = vec![77]));
    assert!(said.contains("a damaged file"), "{said}");
    assert_eq!(calls, ["load", "close"]);
}

/// A slot for one copy gives its bytes away, and has its length afterwards.
#[test]
fn a_slot_for_one_copy_gives_its_bytes_away() {
    let mut s = Session::new();
    let at = s.alloc(16);
    let mut once = slot(&s.device, &[6; 16]);
    once.one_copy = true;
    let to = DevRange::new(ROW, at, 16);
    let sent = s.device.upload(0, Ghost::assume_new(), once, &to, &waits());
    let Ok(ticket) = sent else {
        panic!("the upload was refused")
    };
    assert!(ticket.slot.as_ref().is_some_and(|s| s.bytes.is_empty()));
    assert_eq!(s.bytes_of(ticket).map(|b| b.len()), Ok(0));
    assert_eq!(s.read(at, 16), Ok(vec![6; 16]));
}

/// A refused upload gives a slot for one copy back with its bytes, so that the same upload can be
/// asked for again. Each refusal there is, the owner's own too.
#[test]
fn a_refused_upload_leaves_the_bytes_in_a_slot_for_one_copy() {
    let (mut s, [pages, ..]) = Session::kept(1);
    let cases = [(pages + 12, words::OUTSIDE), (1, words::OUTSIDE)];
    for (at, why) in cases {
        let mut once = slot(&s.device, &[6; 8]);
        once.one_copy = true;
        let to = DevRange::new(ROW, at, 8);
        let sent = s.device.upload(0, Ghost::assume_new(), once, &to, &waits());
        let Err((fault, back)) = sent else {
            panic!("taken, not refused: {why}")
        };
        assert_eq!(fault.kind, FaultKind::NotEnqueued);
        assert!(has_words(fault.reason, why), "{}", fault.reason);
        assert_eq!(back.expect("the slot").all_bytes(), [6; 8], "{why}");
    }
}

/// A launch keeps the text and the addresses that it was packed with, and the table is asked by
/// them again when it is sent. One of another text, of a place that is not there, or with an
/// address too few is refused, and nothing changed.
#[test]
fn a_packed_launch_that_the_table_does_not_know_is_refused() {
    let changes: [fn(&mut Call); 4] = [
        |call| call.text[31] ^= 1,
        |call| call.program = 99,
        |call| call.program = usize::from(call.program == 0),
        |call| call.at.truncate(call.at.len() - 1),
    ];
    let (mut s, at) = Session::kept(1);
    for change in changes {
        let mut packed = s.pack(&[launch_of(KEEP, &at)]).expect("a launch");
        change(packed.call.as_mut().expect("a call"));
        let sent = s
            .device
            .launch(0, Ghost::assume_new(), &packed, &waits(), true);
        no(sent.map(|_| ()), words::UNKNOWN_PROGRAM);
    }
    assert_eq!(s.both(at[0], 16), Ok(pages_after(1)), "nothing changed");
    assert!(s.launch(KEEP, &at).is_ok(), "the handle goes on");
}

/// Two handles of one process, with the same row and the same programs. What one made, the other
/// refuses by name, before anything else.
#[test]
fn what_another_handle_made_is_refused() {
    let (mut s, at) = Session::kept(1);
    let (mut other, _) = Session::kept(2);
    assert_ne!(s.device.handle, other.device.handle);
    let event = || Ghost::assume_new();
    let packed = other.pack(&[launch_of(KEEP, &at)]).expect("a launch");
    let sent = s.device.launch(0, event(), &packed, &waits(), true);
    no(sent.map(|_| ()), words::OTHER_HANDLE);
    let range = DevRange::new(ROW, at[1], 16);
    let its = || slot(&other.device, &[9; 16]);
    let sent = s.device.upload(0, event(), its(), &range, &waits());
    let back = sent.map(|_| ()).map_err(|(fault, back)| {
        assert_eq!(back.expect("the slot").all_bytes(), [9; 16]);
        fault
    });
    no(back, words::OTHER_HANDLE);
    let sent = s.device.read_into(0, event(), &range, its(), &waits());
    let back = sent.map(|_| ()).map_err(|(fault, back)| {
        assert!(back.is_some());
        fault
    });
    no(back, words::OTHER_HANDLE);
    assert_eq!(s.read(at[1], 16), Ok(vec![1; 16]), "nothing changed");

    for ask in [false, true] {
        let (mut s, _) = Session::kept(1);
        let ticket = other.read_ticket(at[0], 8).expect("a readback");
        let answer = if ask {
            s.device.host_query(&ticket).map(|_| ())
        } else {
            s.device.host_wait(&ticket).map(|_| ())
        };
        let fault = answer.expect_err("no evidence of another handle's");
        let said = (fault.kind, fault.reason);
        assert_eq!(said, (FaultKind::Device, words::OTHER_HANDLE));
        assert!(!s.device.usable);
        s.device.recycle_event(ticket, no_value());
        assert!(s.device.no_abort_yet().is_err());
    }
    assert_eq!(
        other.both(at[0], 16),
        Ok(pages_after(2)),
        "the other goes on"
    );
}

/// A slot that is shorter than the range, for an upload and for a readback: refused, the slot comes
/// back as it was, and nothing changes.
#[test]
fn a_slot_of_another_length_than_the_range_is_refused() {
    let (mut s, at) = Session::kept(1);
    let range = DevRange::new(ROW, at[1], 16);
    for reads in [false, true] {
        let short = slot(&s.device, &[9; 8]);
        let event = Ghost::assume_new();
        let sent = if reads {
            s.device.read_into(0, event, &range, short, &waits())
        } else {
            s.device.upload(0, event, short, &range, &waits())
        };
        let refused = sent.map(|_| ()).map_err(|(fault, back)| {
            assert_eq!(back.expect("the slot").all_bytes(), [9; 8]);
            fault
        });
        no(refused, words::OUTSIDE);
        assert_eq!(s.read(at[1], 16), Ok(vec![1; 16]), "nothing changed");
    }
}

/// A readback ended well, and then its bytes do not come, or not all of them. The wait has said
/// "over" by then. The slot gets none of them, whoever reads it hears of it, and the handle has
/// ended.
#[test]
fn bytes_that_do_not_come_are_never_the_slots() {
    for fetch in [Fetch::Fails, Fetch::Short] {
        let (mut s, at) = Session::kept(1);
        let before = s.launch(NEXT, &[at[2], at[1]]).expect("a launch");
        let read = s.read_ticket(at[0], 8).expect("a readback");
        assert!(s.device.host_wait(&read).is_ok());
        assert!(s.device.no_abort_yet().is_ok());
        s.control.shared().fetch = fetch;
        let slot = s.device.recycle_event(read, no_value());
        assert_eq!(slot.expect("the slot").bytes, [0xee; 8], "{fetch:?}");
        assert!(s.device.no_abort_yet().is_err(), "{fetch:?}");
        let said = s.device.ended.expect("the last words").why;
        no(s.launch(KEEP, &at), said);
        no(s.upload(at[1], &[0; 16]), said);
        no(s.both(at[0], 16), said);
        assert!(s.device.host_wait(&before).is_err());
    }
}

/// A session that ends by an abort marks the handle, and what was submitted can still come to rest.
#[test]
fn a_marked_handle_takes_no_work_and_still_closes() {
    let (mut s, at) = Session::kept(1);
    s.device.usable = false;
    no(s.launch(KEEP, &at), words::ENDED);
    assert_eq!(s.device.drain(), Ok(Drained::Clean));
    assert_eq!(s.device.close(), Ok(()));
}

/// The digest is written as numbers, for Verus. Plans name it by its letters.
#[test]
fn the_copy_digest_spells_its_name() {
    assert_eq!(&COPY_DIGEST, b"coral compiled device copy\0\0\0\0\0\0");
    assert_eq!(life::copy_digest(), COPY_DIGEST);
}

/// Nothing is claimed of a program that cuts a value over the chips, or gives a result on several
/// of them. It is refused before anything is loaded.
#[test]
fn a_program_without_ports_refuses_the_start() {
    let cut = ProgramPlaceWire::Cut { axis: 0, parts: 2 };
    let cases: [fn(&mut ProgramWire, ProgramPlaceWire); 3] = [
        |wire, cut| wire.takes[0].array.place = cut,
        |wire, cut| wire.gives[0].array.place = cut,
        |wire, _| wire.gives[0].array.place = ProgramPlaceWire::Whole,
    ];
    for change in cases {
        let mut one = next();
        assert!(
            coral_backend_compiled_fit::data::has_ports(&one.wire),
            "control"
        );
        change(&mut one.wire, cut);
        let (why, calls) = refused_start(vec![one]);
        assert_eq!(why, UNCOVERED);
        // The driver is closed, and got no other call.
        assert_eq!(calls, ["close"]);
    }
}
