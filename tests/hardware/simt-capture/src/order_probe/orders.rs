//! The orders, one function a statement. Each runs its cells (a pair of entry kinds, mostly)
//! `trials` times. A cell holds when every run gave what the same entries give with everything
//! finished after each, when the earlier work was still running as the later entry was handed over
//! (else a run shows nothing), and when its control, the order broken by the probe itself, gave
//! something else.
use crate::common::*;
use crate::rig::*;
use coral_backend_gpu::backend::VendorDriver;
use std::collections::BTreeMap;

/// One cell's runs.
pub struct Cell {
    pub name: String,
    pub out: Outcome,
    /// The runs in which the earlier work was still running when the later entry had been handed
    /// over.
    pub queued: u32,
}

impl Cell {
    pub fn new(name: String) -> Cell {
        Cell {
            name,
            out: Outcome::new(),
            queued: 0,
        }
    }
    /// A plain run: what differed, and whether the earlier work was still running.
    pub fn run(&mut self, failure: Option<String>, queued: bool) {
        self.out.plain(failure);
        self.queued += u32::from(queued);
    }
    pub fn pass(&self) -> bool {
        self.out.pass() && self.queued > 0
    }
}

type View = [(String, Vec<u8>)];

/// The first place where two views differ.
fn differs(got: &View, want: &View) -> Option<String> {
    got.iter()
        .zip(want)
        .find_map(|((name, g), (_, w))| compare(name, g, w))
}

/// The first GPU whose bytes are not the wanted ones.
fn differ(got: &[Vec<u8>], want: &[Vec<u8>]) -> Option<String> {
    got.iter()
        .zip(want)
        .enumerate()
        .find_map(|(n, (g, w))| compare(&format!("GPU {n}"), g, w))
}

/// The kinds a case of `gpus` GPUs has that can write a block, and those that can read one.
fn writers(gpus: usize) -> Vec<Kind> {
    let all = [
        Kind::Launch,
        Kind::Copy,
        Kind::Upload,
        Kind::Replay,
        Kind::Product,
    ];
    all.into_iter()
        .chain(
            [Kind::Reduce, Kind::Gather]
                .into_iter()
                .filter(|_| gpus > 1),
        )
        .collect()
}
fn readers(gpus: usize) -> Vec<Kind> {
    writers(gpus)
        .into_iter()
        .map(|k| if k == Kind::Upload { Kind::Readback } else { k })
        .collect()
}

/// **Every pair of kinds that meets in `MID`**: the later entry reads what the earlier wrote, or
/// overwrites what the earlier reads. The earlier one is heavy, so it reaches `MID` late. Left out:
/// two all-reduces, whose sums are the same in either order, so that no bytes can tell; an
/// all-reduce with an all-gather asks for the order of two collectives.
pub fn pairs(gpus: usize) -> Vec<(Op, Op)> {
    let (w, r) = (writers(gpus), readers(gpus));
    let meet = |first: &[Kind], second: &[Kind], [a, b, c, d]: [Place; 4]| {
        let of = |kind, heavy, from, to| Op {
            kind,
            heavy,
            from,
            to,
        };
        let one = |x: &Kind| {
            second
                .iter()
                .map(|y| (of(*x, true, a, b), of(*y, false, c, d)))
                .collect::<Vec<_>>()
        };
        first.iter().flat_map(one).collect::<Vec<_>>()
    };
    let mut all = meet(&w, &r, [IN, MID, MID, OUT]);
    all.extend(meet(&r, &w, [MID, OUT, IN2, MID]));
    all.retain(|(a, b)| (a.kind, b.kind) != (Kind::Reduce, Kind::Reduce));
    all
}

fn pair_name(a: &Op, b: &Op) -> String {
    let how = if a.to == MID {
        "reads it"
    } else {
        "overwrites it"
    };
    format!("{:?} then {:?} ({how})", a.kind, b.kind)
}

/// What the pair gives with everything finished after each entry.
fn apart<V: VendorDriver>(
    rig: &mut Rig<V>,
    a: &Op,
    b: &Op,
) -> Result<Vec<(String, Vec<u8>)>, String> {
    rig.reset()?;
    for op in [a, b] {
        rig.emit(0, op, false)?;
        rig.drain()?;
    }
    rig.view()
}

/// **1. Two entries of one stream run in the order of the calls**, for every pair of kinds, with no
/// event between them. Control: the two calls the other way round.
pub fn one_stream<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let mut cells = Vec::new();
    for (a, b) in pairs(rig.gpus.len()) {
        let mut cell = Cell::new(pair_name(&a, &b));
        rig.step(&format!("statement 1: {}", cell.name));
        let want = apart(rig, &a, &b)?;
        for t in 0..trials {
            rig.trial = t as usize;
            for (first, second, control) in [(&a, &b, false), (&b, &a, true)] {
                rig.reset()?;
                let slow = rig.slow(0, true)?;
                rig.emit(0, first, false)?;
                let last = rig.emit(0, second, true)?;
                let queued = rig.asked(&slow)? == 0;
                rig.done(last)?;
                rig.done(slow)?;
                let bad = differs(&rig.view()?, &want);
                if control {
                    cell.out.control(bad.is_some())
                } else {
                    cell.run(bad, queued)
                }
            }
        }
        cells.push(cell);
    }
    Ok(cells)
}

/// Statement 2's graph: rounds of a norm, a product, an all-reduce (two GPUs) and a norm, each
/// reading what the one before wrote.
pub fn chain_calls(gpus: usize) -> Vec<Call> {
    let mut calls = Vec::new();
    let mut from = IN;
    for r in 0..ROUNDS {
        let [a, b, c] = [0, 1, 2].map(|i| Place(CHAIN + 3 * r + i));
        calls.extend([Call::Norm { from, to: a }, Call::Product { from: a, to: b }]);
        calls.extend((gpus > 1).then_some(Call::Reduce { at: b }));
        calls.push(Call::Norm { from: b, to: c });
        from = c;
    }
    calls
}

/// The product of round 4 among `len` calls: the control swaps it with the call after it.
pub fn swapped_at(len: usize) -> usize {
    len / ROUNDS * 4 + 1
}

/// **2. A replay runs its graph's calls in order.** Control: a graph with two neighbours the other
/// way round.
pub fn one_graph<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let calls = chain_calls(rig.gpus.len());
    let mut swapped = calls.clone();
    let at = swapped_at(calls.len());
    swapped.swap(at, at + 1);
    let mut cell = Cell::new(format!("one graph of {} calls", calls.len()));
    cell.out.note = format!("the control swaps calls {at} and {}", at + 1);
    rig.step("statement 2: the captures");
    let good = rig.each(|g, c| g.capture(c, &calls))?;
    let bad = rig.each(|g, c| g.capture(c, &swapped))?;
    rig.step("statement 2");
    rig.reset_chain()?;
    rig.one_by_one(&calls)?;
    let want = rig.chain()?;
    if let Some((name, _)) = want.iter().find(|(_, b)| non_finite(b) > 0) {
        return Err(format!("statement 2: {name} holds a non-finite value"));
    }
    for t in 0..trials {
        rig.trial = t as usize;
        for (graphs, control) in [(&good, false), (&bad, true)] {
            rig.reset_chain()?;
            let slow = rig.slow(0, true)?;
            // `each` calls in another order than by index: the graph is found by its GPU's serial.
            let of: BTreeMap<u64, _> = rig
                .gpus
                .iter()
                .map(|g| g.dev.serial())
                .zip(graphs.iter().copied())
                .collect();
            let last = rig.each(|g, _| {
                g.dev
                    .replay(of[&g.dev.serial()], true)
                    .map_err(|f| vendor("a replay", f.err.code()))
            })?;
            let queued = rig.asked(&slow)? == 0;
            rig.done(last)?;
            rig.done(slow)?;
            let bad = differs(&rig.chain()?, &want);
            if control {
                cell.out.control(bad.is_some())
            } else {
                cell.run(bad, queued)
            }
        }
    }
    Ok(vec![cell])
}

/// **3. An entry that waits on a ticket starts after the ticket's entry finished**, on the other
/// stream of its GPU, for every pair of kinds that two streams can hold; the ticket is pending at
/// the wait. Control: the two calls the other way round. The same calls without the wait are
/// counted apart, in the cell's note: where they never break the order, the driver keeps it by
/// itself and the cell does not show what the wait does.
pub fn two_streams<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let mut cells = Vec::new();
    for (a, b) in pairs(rig.gpus.len()) {
        let want = apart(rig, &a, &b)?;
        for (sa, sb) in [(0, 1), (1, 0)] {
            if (sa == 1 && !a.kind.any_stream()) || (sb == 1 && !b.kind.any_stream()) {
                continue;
            }
            let mut cell = Cell::new(format!("{}, from stream {sa} to {sb}", pair_name(&a, &b)));
            rig.step(&format!("statement 3: {}", cell.name));
            let mut broke = 0;
            for t in 0..trials {
                rig.trial = t as usize;
                rig.reset()?;
                rig.slow(sa, false)?;
                let first = rig.emit(sa, &a, true)?;
                rig.wait_device(sb, &first)?;
                let last = rig.emit(sb, &b, true)?;
                let queued = rig.asked(&first)? == 0;
                rig.done(last)?;
                rig.done(first)?;
                cell.run(differs(&rig.view()?, &want), queued);
                for swapped in [false, true] {
                    rig.reset()?;
                    rig.slow(sa, false)?;
                    let both = [(sa, &a), (sb, &b)];
                    for (stream, op) in if swapped { [both[1], both[0]] } else { both } {
                        rig.emit(stream, op, false)?;
                    }
                    let bad = differs(&rig.view()?, &want).is_some();
                    if swapped {
                        cell.out.control(bad)
                    } else {
                        broke += u32::from(bad)
                    }
                }
            }
            cell.out.note = format!("without the wait the order broke in {broke}/{trials}");
            cells.push(cell);
        }
    }
    Ok(cells)
}

/// **3, between two GPUs.** One GPU's entry, its block read back to a slot; the host waits for that
/// read-back's ticket, copies the slot's bytes to the other GPU, and a norm there reads them. A GPU
/// never waits on another GPU's event: the host's wait is the order. Control: the host reads the
/// slot without waiting.
pub fn two_gpus<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let mut cells = Vec::new();
    if rig.gpus.len() < 2 {
        return Ok(cells);
    }
    let read = Op {
        kind: Kind::Readback,
        heavy: false,
        from: MID,
        to: OUT,
    };
    let send = Op {
        kind: Kind::Upload,
        heavy: false,
        from: IN2,
        to: MID,
    };
    let norm = Op {
        kind: Kind::Launch,
        heavy: false,
        from: MID,
        to: SIDE,
    };
    let kept = rig.each(|g, _| g.input_bytes(1))?;
    for kind in writers(2) {
        let a = Op {
            kind,
            heavy: true,
            from: IN,
            to: MID,
        };
        let mut cell = Cell::new(format!("{kind:?} on one GPU, a norm on the other"));
        rig.step(&format!("statement 3, two GPUs: {}", cell.name));
        // The two GPUs exchange their blocks.
        let relay = |rig: &mut Rig<V>, how: How| -> Result<(Vec<Vec<u8>>, bool), String> {
            rig.reset()?;
            if how != How::Apart {
                rig.slow(0, false)?;
            }
            rig.emit(0, &a, false)?;
            let mut t = rig.emit(0, &read, true)?;
            let queued = how != How::Apart && rig.asked(&t)? == 0;
            match how {
                How::Apart => rig.drain()?,
                How::Waits => rig.done(std::mem::take(&mut t))?,
                How::Broken => {}
            }
            let mut got = rig.result_bytes(&read, 0)?;
            if !t.is_empty() {
                rig.done(t)?;
            }
            rig.drain()?;
            got.reverse();
            for (g, bytes) in rig.gpus.iter_mut().zip(&got) {
                g.input(1, bytes)?;
            }
            rig.emit(0, &send, false)?;
            let last = rig.emit(0, &norm, true)?;
            rig.done(last)?;
            Ok((rig.result_bytes(&norm, 1)?, queued))
        };
        let (want, _) = relay(rig, How::Apart)?;
        for t in 0..trials {
            rig.trial = t as usize;
            let (got, queued) = relay(rig, How::Waits)?;
            cell.run(differ(&got, &want), queued);
            let (got, _) = relay(rig, How::Broken)?;
            cell.out.control(differ(&got, &want).is_some());
        }
        cells.push(cell);
    }
    for (g, bytes) in rig.gpus.iter_mut().zip(&kept) {
        g.input(1, bytes)?;
    }
    Ok(cells)
}

/// How a run of [`two_gpus`] orders its steps.
#[derive(Clone, Copy, PartialEq, Eq)]
enum How {
    Apart,
    Waits,
    Broken,
}

/// The heavy entries that statements 4, 5 and 9 ask about: every writer of `MID`, and a read-back
/// of it.
fn heavies(gpus: usize) -> Vec<Op> {
    let write = |kind| Op {
        kind,
        heavy: true,
        from: IN,
        to: MID,
    };
    let read = Op {
        kind: Kind::Readback,
        heavy: true,
        from: MID,
        to: OUT,
    };
    writers(gpus).into_iter().map(write).chain([read]).collect()
}

/// What `op` alone leaves, everything finished.
fn alone<V: VendorDriver>(rig: &mut Rig<V>, op: &Op) -> Result<Vec<Vec<u8>>, String> {
    rig.reset()?;
    rig.emit(0, op, false)?;
    rig.drain()?;
    rig.result_bytes(op, 0)
}

/// Asks until every ticket's event is reported complete.
fn ask_until_done<V: VendorDriver>(rig: &mut Rig<V>, t: &Tickets) -> Result<(), String> {
    while rig.asked(t)? < t.len() {}
    Ok(())
}

/// **4. A ticket is done only after everything before it on its stream**, also a call that recorded
/// no event: a heavy entry with none, then a small one that shares nothing with it and has the
/// ticket. When that is done (asked by a query and by a wait, by turns), the heavy entry's bytes
/// are read over the other stream. Control: read without waiting.
pub fn ticket_covers<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let mut cells = Vec::new();
    let gpus = rig.gpus.len();
    for a in heavies(gpus) {
        let want = alone(rig, &a)?;
        for kind in writers(gpus).into_iter().chain([Kind::Readback]) {
            let small = Op {
                kind,
                heavy: false,
                from: IN2,
                to: SIDE,
            };
            let mut cell = Cell::new(format!(
                "{:?} without an event, then {kind:?} with one",
                a.kind
            ));
            rig.step(&format!("statement 4: {}", cell.name));
            // Captures the small entry's graph before anything is timed.
            alone(rig, &small)?;
            for t in 0..trials {
                rig.trial = t as usize;
                for control in [false, true] {
                    rig.reset()?;
                    let slow = rig.slow(0, true)?;
                    rig.emit(0, &a, false)?;
                    let last = rig.emit(0, &small, true)?;
                    let queued = rig.asked(&slow)? == 0;
                    if control {
                        let early = rig.result_bytes(&a, 1)?;
                        cell.out.control(differ(&early, &want).is_some());
                    } else {
                        if t % 2 == 0 {
                            ask_until_done(rig, &last)?;
                        } else {
                            rig.done_kept(&last)?;
                        }
                        cell.run(differ(&rig.result_bytes(&a, 1)?, &want), queued);
                    }
                    rig.done(last)?;
                    rig.done(slow)?;
                }
            }
            cells.push(cell);
        }
    }
    Ok(cells)
}

/// **5. A drain covers entries without a ticket, on both streams of every GPU**: a heavy entry on
/// each stream, no event at all, then the drain; each entry's bytes are then read over the other's
/// stream. Control: the same reads with no drain, of the entry on the stream that also has slow
/// work, before the other entry is handed over.
pub fn drain_covers<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let mut cells = Vec::new();
    for a in heavies(rig.gpus.len()) {
        let want_a = alone(rig, &a)?;
        for kind in [Kind::Launch, Kind::Copy, Kind::Upload, Kind::Readback] {
            let b = Op {
                kind,
                heavy: true,
                from: IN2,
                to: SIDE,
            };
            let want_b = alone(rig, &b)?;
            for slow_on in [0, 1] {
                let mut cell = Cell::new(format!(
                    "{:?} on stream 0, {kind:?} on 1, stream {slow_on} late",
                    a.kind
                ));
                rig.step(&format!("statement 5: {}", cell.name));
                for t in 0..trials {
                    rig.trial = t as usize;
                    for control in [false, true] {
                        rig.reset()?;
                        // Its event is asked only to see that the work still ran; a drain needs
                        // none.
                        let slow = rig.slow(slow_on, true)?;
                        let late = if slow_on == 0 {
                            (&a, &want_a)
                        } else {
                            (&b, &want_b)
                        };
                        rig.emit(slow_on, late.0, false)?;
                        if control {
                            cell.out.control(
                                differ(&rig.result_bytes(late.0, 1 - slow_on)?, late.1).is_some(),
                            );
                        }
                        rig.emit(1 - slow_on, if slow_on == 0 { &b } else { &a }, false)?;
                        let queued = rig.asked(&slow)? == 0;
                        if !control {
                            rig.drain()?;
                            let bad = differ(&rig.result_bytes(&a, 1)?, &want_a);
                            cell.run(bad.or(differ(&rig.result_bytes(&b, 0)?, &want_b)), queued);
                        }
                        rig.drain()?;
                        rig.done(slow)?;
                    }
                }
                cells.push(cell);
            }
        }
    }
    Ok(cells)
}

/// **7. Upload, replay, read-back in one chain, new bytes each round**: the replay reads the new
/// bytes, the read-back gives the replay's. Control: the replay handed over before the upload.
pub fn upload_replay_readback<V: VendorDriver>(
    rig: &mut Rig<V>,
    trials: u32,
) -> Result<Vec<Cell>, String> {
    let of = |kind, heavy, from, to| Op {
        kind,
        heavy,
        from,
        to,
    };
    let upload = of(Kind::Upload, true, IN, MID);
    let replay = of(Kind::Replay, false, MID, OUT);
    let read = of(Kind::Readback, false, OUT, SIDE);
    let mut cell = Cell::new("upload, replay, read-back".into());
    rig.step("statement 7");
    let kept = rig.each(|g, _| g.input_bytes(0))?;
    alone(rig, &replay)?;
    let mut rng = Lcg(0x0707_0707);
    for t in 0..trials {
        rig.trial = t as usize;
        for g in &mut rig.gpus {
            g.input(0, &rng.bytes(BLOCK / 2, 1.0))?;
        }
        rig.reset()?;
        for op in [&upload, &replay, &read] {
            rig.emit(0, op, false)?;
            rig.drain()?;
        }
        let want = rig.result_bytes(&read, 1)?;
        for (x, y, control) in [(&upload, &replay, false), (&replay, &upload, true)] {
            rig.reset()?;
            let slow = rig.slow(0, true)?;
            rig.emit(0, x, false)?;
            rig.emit(0, y, false)?;
            let last = rig.emit(0, &read, true)?;
            let queued = rig.asked(&slow)? == 0;
            rig.done(last)?;
            let bad = differ(&rig.result_bytes(&read, 1)?, &want);
            rig.done(slow)?;
            if control {
                cell.out.control(bad.is_some())
            } else {
                cell.run(bad, queued)
            }
        }
    }
    for (g, bytes) in rig.gpus.iter_mut().zip(&kept) {
        g.input(0, bytes)?;
    }
    Ok(vec![cell])
}

/// **9. An event used again after it was seen complete answers for its new record**: a small
/// entry's ticket is waited for and given back; the heavy entry's ticket takes the same event.
/// Asked at once it is not done; when it says done, the heavy entry's bytes are there. Control:
/// before it was given back the event did say done, and the bytes read at once, as after an answer
/// for the old record, are not the heavy entry's.
pub fn event_again<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let small = Op {
        kind: Kind::Launch,
        heavy: false,
        from: IN2,
        to: SIDE,
    };
    let mut cells = Vec::new();
    for a in heavies(rig.gpus.len()) {
        let want = alone(rig, &a)?;
        let mut cell = Cell::new(format!("the event of a {:?}", a.kind));
        rig.step(&format!("statement 9: {}", cell.name));
        for t in 0..trials {
            rig.trial = t as usize;
            for control in [false, true] {
                rig.reset()?;
                let old = rig.emit(0, &small, true)?;
                rig.done_kept(&old)?;
                let said_done = rig.asked(&old)? == old.len();
                // A ticket prints its device, its event slot and its stream.
                let names = format!("{old:?}");
                rig.done(old)?;
                rig.slow(0, false)?;
                let new = rig.emit(0, &a, true)?;
                let at_once = rig.asked(&new)?;
                if control {
                    let early = rig.result_bytes(&a, 1)?;
                    cell.out
                        .control(said_done && differ(&early, &want).is_some());
                } else {
                    let same = format!("{new:?}") == names;
                    ask_until_done(rig, &new)?;
                    let bad = differ(&rig.result_bytes(&a, 1)?, &want);
                    let bad = bad.or((!same)
                        .then(|| "the ticket took another event: it shows nothing".to_string()));
                    let bad =
                        bad.or((at_once > 0).then(|| "the event said done at once".to_string()));
                    cell.run(bad, at_once == 0);
                }
                rig.done(new)?;
            }
        }
        cells.push(cell);
    }
    Ok(cells)
}

/// **11. After a read-back's ticket is done, every byte of its full slot is the copy's**, while a
/// later copy into another slot still runs. The slot holds the other pattern before. Control: the
/// slot read without waiting shows an old byte.
pub fn full_slot<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let mut cells = Vec::new();
    let patterns = [rig.gpus[0].pattern(0), rig.gpus[0].pattern(1)];
    for later_on in [0, 1] {
        let mut cell = Cell::new(format!(
            "a slot of {} MiB, the later copy on stream {later_on}",
            FULL >> 20
        ));
        rig.step(&format!("statement 11: {}", cell.name));
        for t in 0..trials {
            rig.trial = t as usize;
            let new = t as usize % 2;
            for control in [false, true] {
                rig.each(|g, _| g.fill_full(&patterns[1 - new]))?;
                rig.slow(0, false)?;
                if later_on == 1 {
                    // Else the later copy, alone on its stream, ends before the first one has
                    // begun.
                    rig.slow(1, false)?;
                }
                let first = rig.each(|g, _| g.read_full(0, 0, new, 1))?;
                // Many times the bytes, so that it outlasts the host's read.
                let later = rig.each(|g, _| g.read_full(later_on, 1, 1 - new, 48))?;
                if control {
                    let early = rig.each(|g, _| g.full_differs(&patterns[new]))?;
                    cell.out.control(early.iter().any(Option::is_some));
                    rig.done(first)?;
                } else {
                    if t % 4 < 2 {
                        rig.done_kept(&first)?;
                    } else {
                        ask_until_done(rig, &first)?;
                    }
                    let bad = rig.each(|g, _| g.full_differs(&patterns[new]))?;
                    let running = rig.asked(&later)? == 0;
                    cell.run(bad.into_iter().flatten().next(), running);
                    rig.done(first)?;
                }
                rig.done(later)?;
                rig.drain()?;
            }
        }
        cells.push(cell);
    }
    Ok(cells)
}
