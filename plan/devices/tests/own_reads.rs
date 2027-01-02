//! What a declaration says of a launch's reads of the kernel's own buffers
//! (`declared::reads_named`): each honest form beside the lies that are one thing apart from it,
//! and each refusal by its cause and its buffer.
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_devices::declared::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, OwnRead, OwnReadWhy};
use coral_spec::model::value::WordKindData;
use std::slice::from_ref;

/// The buffers: the input, the output, the scratch, and a second scratch.
const INPUT: u64 = 0;
const OUTPUT: u64 = 1;
const SCRATCH: u64 = 2;
const OTHER: u64 = 3;

/// The rows of a call, 1 to 8.
const ROWS: VarData = VarData::Param(ParamIx(0));

fn sum(constant: i64, terms: &[(i64, VarData)]) -> LinearData {
    LinearData {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn plain(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// `linear` and the first word of buffer `b`.
fn by_word(linear: LinearData, b: u64) -> AffineData {
    let word = WordData {
        buffer: BufferIx(b),
        index: sum(0, &[]),
        kind: WordKindData::I32,
    };
    AffineData {
        linear,
        words: vec![(1, word)],
    }
}

/// Cells of 4 bytes of buffer `b` from byte `from` on, one for each of `rows`.
fn rows(b: u64, from: i64, rows: LinearData) -> ViewData {
    let cell = CellData {
        buffer: BufferIx(b),
        offset: plain(sum(from, &[(4, VarData::Dim(0))])),
        width: 4,
    };
    ViewData {
        rank: 1,
        bounds: vec![rows],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: sum(0, &[]),
    }
}

/// The live rows of `b`, read.
fn read(b: u64) -> ViewData {
    rows(b, 0, sum(0, &[(1, ROWS)]))
}

/// The view `v`, written.
fn written(v: ViewData) -> ViewData {
    ViewData {
        write_units: v.cells.clone(),
        ..v
    }
}

fn write(b: u64) -> ViewData {
    written(read(b))
}

/// That the first word of `b` is at least 0.
fn fact(b: u64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![sum(1, &[])],
        guards: vec![],
        conclusion: by_word(sum(0, &[]), b),
    }
}

/// An event of `launches` launches, each of a communicator if there are several, that waits for
/// `preds`.
fn event(launches: usize, preds: &[u64], reads: Vec<ViewData>, writes: Vec<ViewData>) -> EventData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 0,
        digest: vec![],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: (launches > 1).then_some(0),
    };
    EventData {
        launches: vec![launch; launches],
        preds: preds.to_vec(),
        reads,
        writes,
        int_pre: vec![],
        int_post: vec![],
    }
}

/// A kernel of these events whose input is buffer [`INPUT`] and whose output is [`OUTPUT`], and
/// which names `own_reads`.
fn kernel(events: Vec<EventData>, own_reads: Vec<OwnRead>) -> DeclaredKernel {
    let input = PortData {
        view: read(INPUT),
        members: plain(sum(1, &[])),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = OutputData {
        view: read(OUTPUT),
        source: OperandData::Input(0),
        live: vec![],
        pin: None,
    };
    DeclaredKernel {
        contract: ContractData {
            events,
            items: plain(sum(0, &[(1, ROWS)])),
            inputs: vec![input],
            body: vec![],
            outputs: vec![output],
        },
        ops: vec![],
        codecs: vec![],
        params: vec![(1, 8)],
        roles: vec![],
        places: vec![],
        masked: vec![],
        own_reads,
        for_value: vec![],
    }
}

fn name(event: u64, view: ViewData, why: OwnReadWhy) -> OwnRead {
    OwnRead { event, view, why }
}

fn inside(event: u64, view: ViewData) -> Vec<OwnRead> {
    vec![name(event, view, OwnReadWhy::WrittenInside)]
}

fn old(event: u64, buffer: u64, cause: &'static str) -> Result<(), OldRead> {
    Err(OldRead {
        event,
        buffer,
        cause,
    })
}

/// A launch that writes the scratch, and one that reads `read` and writes the output.
fn two(first: ViewData, preds: &[u64], second: ViewData) -> DeclaredKernel {
    let first = event(1, &[], vec![read(INPUT)], vec![first]);
    kernel(
        vec![first, event(1, preds, vec![second], vec![write(OUTPUT)])],
        vec![],
    )
}

/// One launch that reads the scratch and writes it.
fn adds(names: Vec<OwnRead>) -> DeclaredKernel {
    let (reads, writes) = (
        vec![read(INPUT), read(SCRATCH)],
        vec![write(SCRATCH), write(OUTPUT)],
    );
    kernel(vec![event(1, &[], reads, writes)], names)
}

#[test]
fn a_read_lies_in_what_an_earlier_launch_writes() {
    let (untold, not_held) = (
        old(1, SCRATCH, read_untold()),
        old(1, SCRATCH, read_not_held()),
    );
    let all = |k| check_reads_named(&k);
    assert_eq!(all(two(write(SCRATCH), &[0], read(SCRATCH))), Ok(()));
    // All eight rows are written, of which the live ones are read; and the other way round.
    let most = rows(SCRATCH, 0, sum(8, &[]));
    assert_eq!(all(two(written(most.clone()), &[0], read(SCRATCH))), Ok(()));
    assert_eq!(all(two(write(SCRATCH), &[0], most)), not_held);
    // It does not wait; one row further on; another buffer.
    assert_eq!(all(two(write(SCRATCH), &[], read(SCRATCH))), untold);
    let next = rows(SCRATCH, 4, sum(0, &[(1, ROWS)]));
    assert_eq!(all(two(write(SCRATCH), &[0], next)), not_held);
    assert_eq!(all(two(write(OTHER), &[0], read(SCRATCH))), untold);
    // A view without a write unit writes nothing.
    assert_eq!(all(two(read(SCRATCH), &[0], read(SCRATCH))), untold);
}

/// A box of the scratch: of each coordinate how many places it has and how many bytes lie between
/// two, and the first byte. Each place has `width` bytes.
fn block(from: i64, steps: &[(LinearData, i64)], width: u64) -> ViewData {
    let terms = (0..).zip(steps).map(|(d, s)| (s.1, VarData::Dim(d)));
    let mut v = rows(SCRATCH, 0, sum(0, &[]));
    v.rank = steps.len() as u64;
    v.bounds = steps.iter().map(|s| s.0.clone()).collect();
    v.cells[0].offset = plain(sum(from, &terms.collect::<Vec<_>>()));
    v.cells[0].width = width;
    v
}

/// `n` words of 4 bytes from byte `from` on.
fn words(from: i64, n: i64) -> ViewData {
    block(from, &[(sum(n, &[]), 4)], 4)
}

/// Each of `firsts` is a launch that writes these views; the last one waits for those of `preds`
/// and reads `reads`.
fn after(firsts: &[&[ViewData]], preds: &[u64], reads: ViewData) -> DeclaredKernel {
    let mut events: Vec<_> = firsts
        .iter()
        .map(|all| {
            let writes = all.iter().cloned().map(written).collect();
            event(1, &[], vec![read(INPUT)], writes)
        })
        .collect();
    events.push(event(1, preds, vec![reads], vec![write(OUTPUT)]));
    kernel(events, vec![])
}

/// **Each byte that is read is one that some earlier launch writes**, whichever, and in whatever
/// shape it is written and read.
#[test]
fn several_writes_hold_one_read_together() {
    let told = |k| assert_eq!(check_reads_named(&k), Ok(()));
    let (low, high, all) = (words(0, 8), words(32, 8), words(0, 16));
    let square = block(0, &[(sum(4, &[]), 16), (sum(4, &[]), 4)], 4);
    told(after(&[&[low.clone(), high.clone()]], &[0], all.clone()));
    // The last half first, and by a launch each.
    told(after(&[&[high.clone(), low.clone()]], &[0], all.clone()));
    told(after(
        &[from_ref(&low), from_ref(&high)],
        &[0, 1],
        all.clone(),
    ));
    told(after(&[&[high], &[low]], &[0, 1], square.clone()));
    told(after(&[from_ref(&all)], &[0], words(8, 3)));
    told(after(&[from_ref(&all)], &[0], square.clone()));
    told(after(&[&[square]], &[0], all.clone()));
    // Two that lie on each other.
    told(after(&[&[words(0, 12), words(16, 12)]], &[0], all.clone()));
    // The live rows, of which there are at most eight, a word each.
    told(after(&[&[words(0, 3), words(12, 5)]], &[0], read(SCRATCH)));
}

/// **One byte that nobody writes is enough to refuse the read.**
#[test]
fn a_hole_between_two_writes_is_found() {
    let refused = |k| assert_eq!(check_reads_named(&k), old(1, SCRATCH, read_not_held()));
    let bytes = |from, n| block(from, &[(sum(n, &[]), 1)], 1);
    let all = words(0, 16);
    let fits = after(&[&[bytes(0, 32), bytes(32, 32)]], &[0], all.clone());
    assert_eq!(check_reads_named(&fits), Ok(()));
    // Byte 32, the last byte, and the first one; the same half twice.
    refused(after(&[&[bytes(0, 32), bytes(33, 31)]], &[0], all.clone()));
    refused(after(&[&[bytes(0, 32), bytes(32, 31)]], &[0], all.clone()));
    refused(after(&[&[bytes(1, 31), bytes(32, 32)]], &[0], all.clone()));
    refused(after(&[&[words(0, 8), words(0, 8)]], &[0], all.clone()));
    refused(after(&[&[words(0, 8), words(16, 7)]], &[0], all.clone()));
    // A read that goes one byte past the last write.
    refused(after(&[from_ref(&all)], &[0], bytes(1, 64)));
    refused(after(&[from_ref(&all)], &[0], bytes(-1, 64)));
    // Every other word, and a row of 12 bytes every 16.
    refused(after(
        &[&[block(0, &[(sum(16, &[]), 8)], 4)]],
        &[0],
        all.clone(),
    ));
    let rows = [(sum(4, &[]), 16), (sum(3, &[]), 4)];
    refused(after(&[&[block(0, &rows, 4)]], &[0], all.clone()));
    // Both coordinates are one, so the places are a diagonal.
    let mut one = block(0, &[(sum(16, &[]), 4)], 4);
    one.cells[0].offset = plain(sum(0, &[(4, VarData::Dim(0)), (4, VarData::Dim(0))]));
    refused(after(&[&[one]], &[0], all));
}

/// A write of as many rows as the call has is not counted as the most of them, nor as none.
#[test]
fn a_write_by_a_parameter_closes_no_hole() {
    let refused = |k| assert_eq!(check_reads_named(&k), old(1, SCRATCH, read_not_held()));
    let live = |from, less: i64| block(from, &[(sum(-less, &[(1, ROWS)]), 4)], 4);
    refused(after(&[&[words(0, 8), live(32, 0)]], &[0], words(0, 16)));
    // There may be one row, and then the second write has none.
    refused(after(&[&[words(0, 8), live(32, 1)]], &[0], words(0, 9)));
    // It reads the live rows alone, which the other writes hold.
    let k = after(
        &[&[words(0, 4), words(16, 4), live(0, 1)]],
        &[0],
        live(0, 0),
    );
    assert_eq!(check_reads_named(&k), Ok(()));
}

/// Each write that counts has the duties of a write that holds the read alone.
#[test]
fn one_of_two_writes_that_does_not_count_leaves_a_hole() {
    let (low, high, all) = (words(0, 8), words(32, 8), words(0, 16));
    let not_held = || old(1, SCRATCH, read_not_held());
    let mut guarded = high.clone();
    guarded.guards = vec![plain(sum(3, &[(-1, VarData::Dim(0))]))];
    let k = after(&[&[low.clone(), guarded]], &[0], all.clone());
    assert_eq!(check_reads_named(&k), not_held());
    let mut moved = high.clone();
    moved.cells[0].offset = by_word(sum(32, &[(4, VarData::Dim(0))]), INPUT);
    let k = after(&[&[low.clone(), moved]], &[0], all.clone());
    assert_eq!(check_reads_named(&k), not_held());
    // It waits for one of the two launches, whichever.
    for preds in [[0], [1]] {
        let k = after(&[from_ref(&low), from_ref(&high)], &preds, all.clone());
        assert_eq!(check_reads_named(&k), old(2, SCRATCH, read_not_held()));
    }
    // The half that it writes itself.
    let mut k = after(&[&[low]], &[0], all);
    k.contract.events[1].writes.push(written(high));
    assert_eq!(check_reads_named(&k), not_held());
}

/// What the writes hold together needs no name.
#[test]
fn a_name_for_what_several_writes_hold_is_refused() {
    let all = words(0, 16);
    let mut k = after(&[&[words(0, 8), words(32, 8)]], &[0], all.clone());
    k.contract.events[1].writes.push(written(all.clone()));
    k.own_reads = inside(1, all);
    assert_eq!(check_reads_named(&k), old(1, SCRATCH, name_not_needed()));
}

#[test]
fn a_write_under_a_condition_or_at_a_moved_place_is_none() {
    let not_held = old(1, SCRATCH, read_not_held());
    let mut guarded = write(SCRATCH);
    guarded.guards = vec![plain(sum(0, &[(1, VarData::Dim(0))]))];
    assert_eq!(
        check_reads_named(&two(guarded, &[0], read(SCRATCH))),
        not_held
    );
    // The same words move the write and the read, so a start would find them alike; what the word
    // is at the write nobody says at the read.
    let moved = |mut v: ViewData| {
        v.cells[0].offset = by_word(sum(0, &[(4, VarData::Dim(0))]), INPUT);
        v
    };
    let k = two(written(moved(read(SCRATCH))), &[0], moved(read(SCRATCH)));
    assert_eq!(check_reads_named(&k), not_held);
}

#[test]
fn a_launch_that_adds_to_its_scratch_has_to_say_so() {
    assert_eq!(
        check_reads_named(&adds(vec![])),
        old(0, SCRATCH, read_untold())
    );
    for why in [OwnReadWhy::WrittenInside, OwnReadWhy::ChangesNothing] {
        let named = adds(vec![name(0, read(SCRATCH), why)]);
        assert_eq!(check_reads_named(&named), Ok(()));
    }
    // A name for fewer rows than it reads, of eight that it writes, tells not all of them.
    let mut k = adds(inside(0, rows(SCRATCH, 0, sum(1, &[]))));
    k.contract.events[0].writes[0] = written(rows(SCRATCH, 0, sum(8, &[])));
    assert_eq!(check_reads_named(&k), old(0, SCRATCH, name_not_needed()));
}

#[test]
fn a_name_is_for_one_cell_that_its_launch_writes() {
    let only_reads = |names| {
        let reads = vec![read(INPUT), read(SCRATCH)];
        kernel(vec![event(1, &[], reads, vec![write(OUTPUT)])], names)
    };
    let named = only_reads(inside(0, read(SCRATCH)));
    assert_eq!(
        check_reads_named(&named),
        old(0, SCRATCH, named_not_written())
    );
    let mut both = read(SCRATCH);
    both.cells.push(both.cells[0].clone());
    for (event, view) in [(1, read(SCRATCH)), (0, both)] {
        let named = adds(inside(event, view));
        assert_eq!(check_reads_named(&named), old(event, 0, name_of_no_read()));
    }
}

#[test]
fn a_name_is_for_a_buffer_on_which_nothing_rests() {
    let refused = |k: DeclaredKernel, b, cause| {
        assert_eq!(check_reads_named(&k), old(0, b, cause));
    };
    // An input and an output that the launch writes too.
    for b in [INPUT, OUTPUT] {
        let mut k = adds(inside(0, read(b)));
        k.contract.events[0].reads.push(read(b));
        k.contract.events[0].writes.push(write(b));
        refused(k, b, named_rested_on());
    }
    // A fact that is asked, and a place that goes by a word.
    let mut k = adds(inside(0, read(SCRATCH)));
    k.contract.events[0].int_pre.push(fact(SCRATCH));
    refused(k, SCRATCH, named_rested_on());
    let mut k = adds(inside(0, read(SCRATCH)));
    k.contract.events[0].reads[0].guards = vec![by_word(sum(0, &[]), SCRATCH)];
    refused(k, SCRATCH, named_rested_on());
    // A fact that is left is fine for what the launch wrote itself, and not for any bytes.
    let left = |why| {
        let mut k = adds(vec![name(0, read(SCRATCH), why)]);
        k.contract.events[0].int_post.push(fact(SCRATCH));
        k
    };
    assert_eq!(check_reads_named(&left(OwnReadWhy::WrittenInside)), Ok(()));
    refused(left(OwnReadWhy::ChangesNothing), SCRATCH, named_and_left());
}

#[test]
fn a_name_that_nobody_needs_is_refused() {
    let needless = |event| old(event, SCRATCH, name_not_needed());
    // An earlier launch writes it all.
    let mut k = two(write(SCRATCH), &[0], read(SCRATCH));
    k.contract.events[1].writes.push(write(SCRATCH));
    assert_eq!(check_reads_named(&k), Ok(()));
    k.own_reads = inside(1, read(SCRATCH));
    assert_eq!(check_reads_named(&k), needless(1));
    // The launch does not read it.
    let mut k = adds(inside(0, read(SCRATCH)));
    k.contract.events[0].reads.pop();
    assert_eq!(check_reads_named(&k), needless(0));
}

#[test]
fn a_launch_goes_by_words_that_were_written() {
    // The second launch reads the input where a word of the other scratch allows it.
    let by = |first: ViewData, preds: &[u64]| {
        let mut guarded = read(INPUT);
        guarded.guards = vec![by_word(sum(0, &[]), OTHER)];
        check_reads_named(&two(first, preds, guarded))
    };
    assert_eq!(by(write(OTHER), &[0]), Ok(()));
    assert_eq!(by(write(SCRATCH), &[0]), old(1, OTHER, word_untold()));
    assert_eq!(by(write(OTHER), &[]), old(1, OTHER, word_untold()));
    // A store of its own comes too late.
    let mut k = adds(inside(0, read(SCRATCH)));
    k.contract.events[0].writes.push(write(OTHER));
    k.contract.events[0].reads[0].guards = vec![by_word(sum(0, &[]), OTHER)];
    assert_eq!(check_reads_named(&k), old(0, OTHER, word_untold()));
}

#[test]
fn what_comes_from_outside_is_the_plans_to_fill() {
    // A fact of the first launch about a word of the scratch comes from who runs the kernel.
    let mut k = two(write(OTHER), &[0], read(SCRATCH));
    assert_eq!(check_reads_named(&k), old(1, SCRATCH, read_untold()));
    k.contract.events[1].int_pre.push(fact(SCRATCH));
    assert_eq!(check_reads_named(&k), Ok(()));
    // One that an earlier launch leaves does not, and it has to be about what was written.
    k.contract.events[0].int_post.push(fact(SCRATCH));
    assert_eq!(check_reads_named(&k), old(0, SCRATCH, fact_untold()));
    k.contract.events[0]
        .writes
        .push(written(rows(SCRATCH, 0, sum(1, &[]))));
    assert_eq!(check_reads_named(&k), old(1, SCRATCH, read_not_held()));
}

#[test]
fn a_gpu_may_have_nothing_to_send() {
    let sends = |launches, reads| {
        kernel(
            vec![event(launches, &[], reads, vec![write(OUTPUT)])],
            vec![],
        )
    };
    let untold = old(0, SCRATCH, read_untold());
    assert_eq!(
        check_reads_named(&sends(2, vec![read(INPUT), read(SCRATCH)])),
        Ok(())
    );
    // One launch is no collective, and one that sends old bytes alone sends nothing else.
    assert_eq!(
        check_reads_named(&sends(1, vec![read(INPUT), read(SCRATCH)])),
        untold
    );
    assert_eq!(check_reads_named(&sends(2, vec![read(SCRATCH)])), untold);
}

/// That a value is stored there names no buffer from outside: a contract asks it of nobody.
#[test]
fn a_stored_value_speaks_of_no_word() {
    let target = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: plain(sum(0, &[])),
        index: plain(sum(0, &[])),
        element: plain(sum(0, &[])),
        pin: None,
    };
    let mut k = two(write(OTHER), &[0], read(SCRATCH));
    let view = read(SCRATCH);
    k.contract.events[1]
        .int_pre
        .push(AssertData::Stores { view, target });
    assert_eq!(check_reads_named(&k), old(1, SCRATCH, read_untold()));
}
