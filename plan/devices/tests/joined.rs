//! **What is the join of parts and what is not** (`declared::is_joined`), on contracts of a few
//! buffers written by hand. Buffers 0 to 4 are the plan's, and 5 and up lie inside the unit. Each
//! refusal is asked for by its cause.
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_devices::declared::*;
use coral_spec::model::value::WordKindData;

/// How many buffers the plan has.
const PLAN: u64 = 5;
/// The rows that a kernel is made for, and those of a larger buffer.
const ROWS: i64 = 32;
const MORE: i64 = 64;
/// The numbers of a value.
const WIDE: i64 = 8;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn aff(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

/// Word `d0` of the table in buffer `b`.
fn word(b: u64) -> AffineData {
    let index = lin(0, vec![(1, VarData::Dim(0))]);
    let word = WordData {
        buffer: BufferIx(b),
        index,
        kind: WordKindData::I32,
    };
    AffineData {
        linear: lin(0, vec![]),
        words: vec![(1, word)],
    }
}

/// The value of each of `rows` rows in buffer `b`.
fn view(b: u64, rows: LinearData) -> ViewData {
    let place = || CellData {
        buffer: BufferIx(b),
        offset: aff(lin(
            0,
            vec![(4 * WIDE, VarData::Dim(0)), (4, VarData::Dim(2))],
        )),
        width: 4,
    };
    ViewData {
        rank: 3,
        bounds: vec![rows, lin(1, vec![]), lin(WIDE, vec![])],
        guards: vec![],
        cells: vec![place()],
        write_units: vec![place()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// All rows that a kernel is made for, and the live ones.
fn fixed(b: u64) -> ViewData {
    view(b, lin(ROWS, vec![]))
}

fn live() -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(0)))])
}

fn port(b: u64) -> PortData {
    PortData {
        view: view(b, live()),
        members: aff(lin(1, vec![])),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

fn output(b: u64, source: OperandData) -> OutputData {
    OutputData {
        view: view(b, live()),
        source,
        live: vec![],
        pin: None,
    }
}

fn ptr(b: u64) -> ArgData {
    ArgData::Ptr {
        buffer: BufferIx(b),
        offset: aff(lin(0, vec![])),
    }
}

/// The words of buffer `b` are below `bound`.
fn below(b: u64, bound: i64) -> AssertData {
    let mut conclusion = word(b);
    conclusion.words[0].0 = -1;
    conclusion.linear = lin(bound - 1, vec![]);
    AssertData::AllHold {
        rank: 1,
        bounds: vec![lin(ROWS, vec![])],
        guards: vec![],
        conclusion,
    }
}

fn node(op: u64, args: Vec<OperandData>) -> BodyNodeData {
    BodyNodeData {
        op,
        args,
        len: aff(lin(WIDE, vec![])),
    }
}

fn input(p: u64) -> OperandData {
    OperandData::Input(p)
}

fn body(b: u64) -> OperandData {
    OperandData::Body(b)
}

/// One launch that is given the buffers `args`.
fn launched(args: &[u64], reads: &[u64], writes: &[u64]) -> ContractData {
    let launch = LaunchData {
        kernel: 0,
        rank: 0,
        device: 1,
        digest: vec![7; 32],
        grid: vec![aff(lin(1, vec![]))],
        block: vec![aff(lin(1, vec![]))],
        peer: None,
        args: args.iter().map(|b| ptr(*b)).collect(),
        comm: None,
    };
    let event = EventData {
        launches: vec![launch],
        preds: vec![],
        reads: reads.iter().map(|b| fixed(*b)).collect(),
        writes: writes.iter().map(|b| fixed(*b)).collect(),
        int_pre: vec![],
        int_post: vec![],
    };
    ContractData {
        events: vec![event],
        items: aff(live()),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// Operator `op` of the values in `from`, stored in `to`.
fn part(op: u64, from: &[u64], to: u64) -> ContractData {
    let args: Vec<u64> = from.iter().copied().chain([to]).collect();
    let mut k = launched(&args, from, &[to]);
    k.inputs = from.iter().map(|b| port(*b)).collect();
    k.body = vec![node(op, (0..from.len() as u64).map(input).collect())];
    k.outputs = vec![output(to, body(0))];
    k
}

/// Operator 1 of buffer 0, inside, and operator 2 of that and of buffer 1, stored in buffer 2.
fn parts() -> Vec<ContractData> {
    vec![part(1, &[0], 5), part(2, &[5, 1], 2)]
}

/// The same as one unit.
fn unit() -> ContractData {
    let mut k = launched(&[0, 1, 2], &[0, 1], &[2]);
    k.inputs = vec![port(0), port(1)];
    k.body = vec![node(1, vec![input(0)]), node(2, vec![body(0), input(1)])];
    k.outputs = vec![output(2, body(1))];
    k
}

fn says(parts: &[ContractData], k: &ContractData) -> Result<(), (usize, &'static str)> {
    is_joined(&parts.iter().collect(), PLAN, k)
}

/// The cause for which `parts` have no joined contract, or `k` is not that one.
fn why(parts: &[ContractData], k: &ContractData) -> Option<&'static str> {
    says(parts, k).err().map(|(_, cause)| cause)
}

#[test]
fn a_value_is_handed_on_inside() {
    assert_eq!(says(&parts(), &unit()), Ok(()));
}

/// The code is not asked here: the target names it for the parts.
#[test]
fn any_code_is_taken_here() {
    let mut k = unit();
    k.events[0].launches[0].digest = vec![9; 32];
    k.events[0].launches[0].kernel = 3;
    assert_eq!(says(&parts(), &k), Ok(()));
}

#[test]
fn parts_in_another_order_are_refused() {
    let [a, b] = parts().try_into().unwrap_or_else(|_| unreachable!());
    // Behind the part that reads its value the first one writes where that has read.
    assert!(why(&[b, a], &unit()).is_some());
    // Two parts that nothing binds: the order is told by the contract.
    let two = [part(1, &[0], 2), part(2, &[1], 3)];
    let mut k = launched(&[0, 2, 1, 3], &[0, 1], &[2, 3]);
    k.inputs = vec![port(0), port(1)];
    k.body = vec![node(1, vec![input(0)]), node(2, vec![input(1)])];
    k.outputs = vec![output(2, body(0)), output(3, body(1))];
    assert_eq!(says(&two, &k), Ok(()));
    let [a, b] = two;
    assert_eq!(why(&[b, a], &k), Some(other_launch()));
}

#[test]
fn a_part_left_out_is_refused() {
    let [a, b] = parts().try_into().unwrap_or_else(|_| unreachable!());
    assert_eq!(why(std::slice::from_ref(&a), &unit()), Some(other_launch()));
    // Without the part that makes it, the value inside is read from memory that the plan has not.
    assert_eq!(why(&[b], &unit()), Some(reads_inside()));
    assert_eq!(why(&[], &unit()), Some(no_one_call()));
}

#[test]
fn a_pointer_of_another_buffer_is_refused() {
    for slot in 0..3 {
        let mut k = unit();
        k.events[0].launches[0].args[slot] = ptr(4);
        assert_eq!(why(&parts(), &k), Some(other_launch()), "slot {slot}");
    }
    let mut k = unit();
    k.events[0].launches[0].args.push(ptr(5));
    assert_eq!(why(&parts(), &k), Some(other_launch()));
}

#[test]
fn two_inputs_exchanged_are_refused() {
    let mut k = unit();
    k.body[1].args.reverse();
    assert_eq!(why(&parts(), &k), Some(other_ports()));
    let mut k = unit();
    k.inputs.reverse();
    assert_eq!(why(&parts(), &k), Some(other_ports()));
}

#[test]
fn a_read_or_a_port_less_or_more_is_refused() {
    let mut k = unit();
    k.events[0].reads.pop();
    assert_eq!(why(&parts(), &k), Some(other_ports()));
    let mut k = unit();
    k.events[0].reads.push(fixed(3));
    assert_eq!(why(&parts(), &k), Some(other_ports()));
    let mut k = unit();
    k.inputs.pop();
    assert_eq!(why(&parts(), &k), Some(other_ports()));
    let mut k = unit();
    k.events[0].writes.push(fixed(3));
    assert_eq!(why(&parts(), &k), Some(other_results()));
    let mut k = unit();
    k.outputs.clear();
    assert_eq!(why(&parts(), &k), Some(other_results()));
}

/// Two reads of one buffer, and the unit names one: the plan verifier asks for buffers and does not
/// see it.
#[test]
fn a_read_less_beside_another_of_its_buffer_is_refused() {
    let all = [part(1, &[0], 5), part(2, &[5, 0], 2)];
    let mut k = launched(&[0, 2], &[0, 0], &[2]);
    k.inputs = vec![port(0), port(0)];
    k.body = vec![node(1, vec![input(0)]), node(2, vec![body(0), input(1)])];
    k.outputs = vec![output(2, body(1))];
    assert_eq!(says(&all, &k), Ok(()));
    k.events[0].reads.pop();
    assert_eq!(why(&all, &k), Some(other_ports()));
}

/// The first part writes the rows that it is made for. A read of just those is of what it made; a
/// read of the whole buffer takes in what lay there before, so the unit has to say it.
#[test]
fn a_read_of_more_than_was_written_stays() {
    let taken = [part(1, &[0], 3), part(2, &[3], 2)];
    let mut k = launched(&[0, 3, 2], &[0], &[3, 2]);
    k.inputs = vec![port(0)];
    k.body = vec![node(1, vec![input(0)]), node(2, vec![body(0)])];
    k.outputs = vec![output(3, body(0)), output(2, body(1))];
    assert_eq!(says(&taken, &k), Ok(()));
    let mut wide = taken;
    wide[1].events[0].reads[0] = view(3, lin(MORE, vec![]));
    assert_eq!(why(&wide, &k), Some(other_ports()));
    k.events[0].reads.push(view(3, lin(MORE, vec![])));
    assert_eq!(says(&wide, &k), Ok(()));
}

/// A read that belongs to no port and lies in two buffers, one of them written before, does not
/// fall away with it.
#[test]
fn a_read_of_two_buffers_is_refused() {
    let mut all = parts();
    let mut both = fixed(5);
    both.cells.push(fixed(3).cells.remove(0));
    all[1].events[0].reads.push(both);
    assert_eq!(why(&all, &unit()), Some(reads_inside()));
}

/// A port that reads what was stored, but not as it was stored.
#[test]
fn a_value_read_otherwise_than_stored_is_refused() {
    let mut other = parts();
    other[1].inputs[0].view.codec = 1;
    assert_eq!(says(&other, &unit()), Err((1, reads_written())));
    let mut many = parts();
    many[1].inputs[0].members = aff(live());
    assert_eq!(says(&many, &unit()), Err((1, reads_written())));
    let mut some = parts();
    some[0].outputs[0].live = vec![word(3)];
    assert_eq!(says(&some, &unit()), Err((1, reads_written())));
}

#[test]
fn a_read_through_a_table_that_a_part_wrote_is_refused() {
    let mut all = parts();
    all[1].inputs[1].view.guards = vec![word(5)];
    assert_eq!(says(&all, &unit()), Err((1, goes_by_written())));
    let mut all = parts();
    all[1].events[0].reads[1].cells[0].offset = word(5);
    assert_eq!(says(&all, &unit()), Err((1, goes_by_written())));
    // The other way round: the later part writes the table that the first goes by.
    let mut all = parts();
    all[0].inputs[0].view.guards = vec![word(2)];
    assert_eq!(says(&all, &unit()), Err((1, goes_by_written())));
}

/// `k`, whose launch also writes byte `at` of each row of buffer 3: no output says what stands
/// there.
fn with_a_mark(mut k: ContractData, at: i64) -> ContractData {
    let mut mark = fixed(3);
    mark.bounds[2] = lin(1, vec![]);
    for c in mark.cells.iter_mut().chain(&mut mark.write_units) {
        c.offset.linear.constant = at;
        c.width = 1;
    }
    k.events[0].writes.push(mark);
    k
}

/// **A part writes where its unit does not declare it.** Whatever runs behind the unit trusts the
/// writes that the unit declares, so a write that belongs to no output is compared as well.
#[test]
fn a_write_of_no_output_one_byte_on_is_refused() {
    let marked = |at| {
        let mut all = parts();
        all[1] = with_a_mark(part(2, &[5, 1], 2), at);
        all
    };
    assert_eq!(says(&marked(7), &with_a_mark(unit(), 7)), Ok(()));
    assert_eq!(
        why(&marked(8), &with_a_mark(unit(), 7)),
        Some(other_results())
    );
    assert_eq!(
        why(&marked(7), &with_a_mark(unit(), 8)),
        Some(other_results())
    );
    assert_eq!(why(&marked(7), &unit()), Some(other_results()));
}

/// `v` with a second cell, and where it is written a second write unit, in the plan's buffer 3.
fn half_there(mut v: ViewData) -> ViewData {
    let mut there = fixed(3);
    v.cells.append(&mut there.cells);
    v.write_units.append(&mut there.write_units);
    v
}

/// **One view that is written inside and in the plan.** The unit leaves out what is stored inside,
/// and would leave out with it that the part writes into buffer 3.
#[test]
fn a_write_half_inside_is_refused() {
    let mut all = parts();
    all[0].events[0].writes.push(half_there(fixed(6)));
    assert_eq!(why(&all, &unit()), Some(half_inside()));
    // All of it inside is stored nowhere.
    let mut all = parts();
    all[0].events[0].writes.push(fixed(6));
    assert_eq!(says(&all, &unit()), Ok(()));
    // The same of an output alone.
    let mut all = parts();
    let mut more = output(6, body(0));
    more.view = half_there(more.view);
    all[0].outputs.push(more);
    assert_eq!(why(&all, &unit()), Some(half_inside()));
}

#[test]
fn two_parts_that_write_one_buffer_are_refused() {
    let all = [part(1, &[0], 2), part(2, &[1], 2)];
    assert_eq!(says(&all, &unit()), Err((1, writes_twice())));
}

/// A choice into buffer 2, whose numbers are below 9, and a part that asks for that.
fn choice(bound: i64) -> [ContractData; 2] {
    let mut all = [part(1, &[0], 2), part(2, &[2], 3)];
    all[0].events[0].int_post = vec![below(2, 9)];
    all[1].events[0].int_pre = vec![below(2, bound)];
    all
}

fn chosen() -> ContractData {
    let mut k = launched(&[0, 2, 3], &[0], &[2, 3]);
    k.events[0].int_post = vec![below(2, 9)];
    k.inputs = vec![port(0)];
    k.body = vec![node(1, vec![input(0)]), node(2, vec![body(0)])];
    k.outputs = vec![output(2, body(0)), output(3, body(1))];
    k
}

/// A fact that a part leaves is not asked for behind it, and the unit leaves it still.
#[test]
fn a_fact_that_a_part_leaves_is_not_asked_for() {
    assert_eq!(says(&choice(9), &chosen()), Ok(()));
    let mut k = chosen();
    k.events[0].int_post.clear();
    assert_eq!(why(&choice(9), &k), Some(other_results()));
}

/// **A fact that a part leaves about a buffer inside the unit is left no more.** The later part's
/// demand is met inside, word for word; one with a narrower bound than was left is not, and one
/// that nobody inside meets is not handed up to the plan. A unit that leaves the fact all the same
/// is refused.
#[test]
fn a_fact_about_a_buffer_inside_is_left_no_more() {
    let tokens = |bound| {
        let mut all = [part(1, &[0], 5), part(2, &[5], 3)];
        all[0].events[0].int_post = vec![below(5, 9)];
        all[1].events[0].int_pre = vec![below(5, bound)];
        all
    };
    let mut k = launched(&[0, 3], &[0], &[3]);
    k.inputs = vec![port(0)];
    k.body = vec![node(1, vec![input(0)]), node(2, vec![body(0)])];
    k.outputs = vec![output(3, body(1))];
    assert_eq!(says(&tokens(9), &k), Ok(()));
    assert_eq!(says(&tokens(8), &k), Err((1, asks_of_written())));
    let mut other = tokens(9);
    other[1].events[0].int_pre.push(below(6, 9));
    assert_eq!(why(&other, &k), Some(reads_inside()));
    k.events[0].int_post = vec![below(5, 9)];
    assert_eq!(why(&tokens(9), &k), Some(other_results()));
}

#[test]
fn a_fact_with_another_bound_is_refused() {
    assert_eq!(says(&choice(8), &chosen()), Err((1, asks_of_written())));
}

/// What nobody inside leaves stays asked for, and the plan's own check wants a source for it.
#[test]
fn a_fact_about_another_buffer_stays_asked_for() {
    let mut all = choice(9);
    all[1].events[0].int_pre.push(below(4, 9));
    assert_eq!(why(&all, &chosen()), Some(other_ports()));
    let mut k = chosen();
    k.events[0].int_pre = vec![below(4, 9)];
    assert_eq!(says(&all, &k), Ok(()));
}

/// **A fact that two parts ask for stands once in the unit**, where the first of them has it. A
/// unit that asks for it twice is another contract, and so is one that asks for it nowhere. A fact
/// of other words stays beside it.
#[test]
fn a_fact_that_two_parts_ask_for_stands_once() {
    let mut all = choice(9);
    all[0].events[0].int_pre = vec![below(4, 9)];
    all[1].events[0].int_pre.push(below(4, 9));
    let asks = |facts: Vec<AssertData>| {
        let mut k = chosen();
        k.events[0].int_pre = facts;
        k
    };
    assert_eq!(says(&all, &asks(vec![below(4, 9)])), Ok(()));
    let twice = asks(vec![below(4, 9), below(4, 9)]);
    assert_eq!(why(&all, &twice), Some(other_ports()));
    assert_eq!(why(&all, &chosen()), Some(other_ports()));
    all[1].events[0].int_pre.push(below(4, 8));
    assert_eq!(why(&all, &asks(vec![below(4, 9)])), Some(other_ports()));
    let both = asks(vec![below(4, 9), below(4, 8)]);
    assert_eq!(says(&all, &both), Ok(()));
}

/// **An earlier part that asks for the same fact does not stand in for one that leaves it.** The
/// earlier part writes the number that the fact is about, so what it asked for says nothing of what
/// the later part finds there.
#[test]
fn a_fact_that_was_asked_for_before_the_number_was_written_is_refused() {
    let mut all = choice(9);
    all[0].events[0].int_pre = vec![below(2, 9)];
    all[0].events[0].int_post.clear();
    let mut k = chosen();
    k.events[0].int_pre = vec![below(2, 9)];
    k.events[0].int_post.clear();
    assert_eq!(says(&all, &k), Err((1, asks_of_written())));
}

#[test]
fn a_view_that_goes_by_the_chosen_number_is_refused() {
    let mut all = choice(9);
    all[1].inputs[0].view.guards = vec![word(2)];
    assert_eq!(says(&all, &chosen()), Err((1, goes_by_written())));
}

/// A part between writes over the numbers that the fact speaks of.
#[test]
fn a_fact_that_a_part_between_writes_over_is_refused() {
    let [a, c] = choice(9);
    assert_eq!(
        says(&[a, part(3, &[1], 2), c], &chosen()),
        Err((1, writes_twice()))
    );
    // Of a buffer that the first part speaks of and does not write.
    let mut a = part(1, &[0], 3);
    a.events[0].int_post = vec![below(2, 9)];
    assert_eq!(
        says(&[a, part(3, &[1], 2)], &chosen()),
        Err((1, goes_by_written()))
    );
}

/// Operator 1 of buffers 0 and 4, inside, and operator 2 of that, of buffer 1 and of buffer 3,
/// whose port says that it is a copy of the one of buffer 1. And the same as one unit.
fn with_a_copy() -> (Vec<ContractData>, ContractData) {
    let mut all = vec![part(1, &[0, 4], 5), part(2, &[5, 1, 3], 2)];
    all[1].inputs[2].mirror = Some(1);
    let mut k = launched(&[0, 4, 1, 3, 2], &[0, 4, 1, 3], &[2]);
    k.inputs = vec![port(0), port(4), port(1), port(3)];
    k.inputs[3].mirror = Some(2);
    k.body = vec![
        node(1, vec![input(0), input(1)]),
        node(2, vec![body(0), input(2), input(3)]),
    ];
    k.outputs = vec![output(2, body(1))];
    (all, k)
}

/// **A port that is a copy of another stays one of the same port**, by the number that this has in
/// the unit. Another number, or none, would say that other ports agree, or that none has to.
#[test]
fn a_copy_names_its_port_by_the_new_number() {
    let (all, k) = with_a_copy();
    assert_eq!(says(&all, &k), Ok(()));
    // The number that it had in its part, those of two other ports, its own, and none.
    for of in [Some(1), Some(0), Some(3), Some(4), None] {
        let mut k = k.clone();
        k.inputs[3].mirror = of;
        assert_eq!(why(&all, &k), Some(other_ports()), "{of:?}");
    }
    // A port that is no copy does not become one.
    let mut more = k.clone();
    more.inputs[2].mirror = Some(1);
    assert_eq!(why(&all, &more), Some(other_ports()));
    // The first part's ports keep their numbers.
    let (mut all, mut k) = (all, k);
    all[0].inputs[1].mirror = Some(0);
    assert_eq!(why(&all, &k), Some(other_ports()));
    k.inputs[1].mirror = Some(0);
    assert_eq!(says(&all, &k), Ok(()));
}

/// **Both have to be read from memory still**, the port that is named in front of its copy and no
/// copy itself: of a value that the unit hands on there is no port left to compare.
#[test]
fn a_copy_without_its_port_is_refused() {
    let (all, k) = with_a_copy();
    let refused = |all: &[ContractData]| {
        assert_eq!(says(all, &k), Err((1, copy_not_kept())));
    };
    // A copy of the value that the first part stores.
    let mut of_inside = all.clone();
    of_inside[1].inputs[2].mirror = Some(0);
    refused(&of_inside);
    // The value that is handed on says that it is a copy.
    let mut inside = all.clone();
    inside[1].inputs.swap(0, 1);
    inside[1].inputs[1].mirror = Some(0);
    inside[1].inputs[2].mirror = None;
    refused(&inside);
    // A copy of itself, of a port that is not there, and of one behind it.
    for of in [2, 3, 1 << 40] {
        let mut wrong = all.clone();
        wrong[1].inputs[2].mirror = Some(of);
        refused(&wrong);
    }
    let mut behind = all.clone();
    behind[1].inputs[1].mirror = Some(2);
    behind[1].inputs[2].mirror = None;
    refused(&behind);
    // A copy of a copy.
    let mut twice = vec![part(1, &[0], 5), part(2, &[5, 1, 3, 4], 2)];
    twice[1].inputs[2].mirror = Some(1);
    twice[1].inputs[3].mirror = Some(2);
    refused(&twice);
}

#[test]
fn parts_that_are_not_called_alike_are_refused() {
    let mut all = parts();
    all[1].items = aff(lin(1, vec![]));
    assert_eq!(says(&all, &unit()), Err((1, called_otherwise())));
    let mut all = parts();
    all[1].events[0].launches[0].device = 2;
    assert_eq!(says(&all, &unit()), Err((1, called_otherwise())));
    let mut all = parts();
    all[1].events[0].launches[0].peer = Some(0);
    assert_eq!(says(&all, &unit()), Err((1, no_one_call())));
}

/// **A part stores some rows into a pool and a later one reads old rows of it**, as a layer's store
/// and its own attention: whatever else of the pool was handed on. A port of the old rows that has
/// not the form of `goes_on` is refused, and a read without a port stays in the unit.
#[test]
fn a_store_and_a_read_of_older_rows_are_refused() {
    // Buffer 3 is the pool, of which the first part writes its own rows.
    let store = part(1, &[0], 3);
    let mut attend = part(2, &[3, 3], 2);
    attend.inputs[1].view = view(3, lin(MORE, vec![]));
    attend.events[0].reads[1] = view(3, lin(MORE, vec![]));
    assert_eq!(
        says(&[store.clone(), attend.clone()], &unit()),
        Err((1, reads_written()))
    );
    // The event says no more than the port that is handed on: the other port has no value.
    attend.events[0].reads.pop();
    assert_eq!(
        says(&[store.clone(), attend.clone()], &unit()),
        Err((1, reads_written()))
    );
    // The event reads the old rows and no port says so: the unit reads them too.
    let mut attend = part(2, &[3], 2);
    attend.events[0].reads.push(view(3, lin(MORE, vec![])));
    let mut k = launched(&[0, 3, 2], &[0], &[3, 2]);
    k.inputs = vec![port(0)];
    k.body = vec![node(1, vec![input(0)]), node(2, vec![body(0)])];
    k.outputs = vec![output(3, body(0)), output(2, body(1))];
    let all = [store, attend];
    assert_eq!(why(&all, &k), Some(other_ports()));
    k.events[0].reads.push(view(3, lin(MORE, vec![])));
    assert_eq!(says(&all, &k), Ok(()));
}

/// **A pointer that two parts have is named once, where it stands first; a number is told as often
/// as the parts have it, and the same buffer from another byte is another pointer.** Refused: the
/// pointer named twice, one left out that stands nowhere before, and one of two equal numbers left
/// out.
#[test]
fn a_pointer_of_two_parts_is_named_once() {
    let far = ArgData::Ptr {
        buffer: BufferIx(0),
        offset: aff(lin(256, vec![])),
    };
    let word = ArgData::Scalar {
        value: aff(lin(7, vec![])),
        width: 4,
    };
    let args = |k: &mut ContractData, more: &[&ArgData]| {
        let all = more.iter().map(|a| ArgData::clone(a));
        k.events[0].launches[0].args.extend(all);
    };
    // Both parts are told of buffer 0 from its first byte and of the number, and the second of
    // buffer 0 from another byte too.
    let mut all = [part(1, &[0], 5), part(2, &[5, 0], 2)];
    args(&mut all[0], &[&word]);
    args(&mut all[1], &[&word, &far]);
    let mut k = launched(&[], &[0, 0], &[2]);
    k.inputs = vec![port(0), port(0)];
    k.body = vec![node(1, vec![input(0)]), node(2, vec![body(0), input(1)])];
    k.outputs = vec![output(2, body(1))];
    let told = |list: &[&ArgData]| {
        let mut k = k.clone();
        args(&mut k, list);
        why(&all, &k)
    };
    let (first, last) = (ptr(0), ptr(2));
    assert_eq!(told(&[&first, &word, &last, &word, &far]), None);
    let twice = [&first, &word, &first, &last, &word, &far];
    assert_eq!(told(&twice), Some(other_launch()));
    let without = [&first, &word, &last, &word];
    assert_eq!(told(&without), Some(other_launch()));
    let one_number = [&first, &word, &last, &far];
    assert_eq!(told(&one_number), Some(other_launch()));
}

/// A fact that says what a buffer stores is about a value, and a part of a merged unit neither asks
/// for one nor leaves one.
#[test]
fn a_fact_about_a_value_is_refused() {
    let stores = || AssertData::Stores {
        view: fixed(1),
        target: TargetData {
            node: NodeIdData {
                base: NodeIx(0),
                sub: 0,
            },
            group: aff(lin(0, vec![])),
            index: aff(lin(0, vec![])),
            element: aff(lin(0, vec![])),
            pin: None,
        },
    };
    let mut all = parts();
    all[0].events[0].int_pre = vec![stores()];
    assert_eq!(says(&all, &unit()), Err((0, asks_a_value())));
    // Of a later part it is refused with the facts that no part leaves.
    let mut all = parts();
    all[1].events[0].int_pre = vec![stores()];
    assert_eq!(says(&all, &unit()), Err((1, asks_of_written())));
    let mut all = parts();
    all[1].events[0].int_post = vec![stores()];
    assert_eq!(says(&all, &unit()), Err((1, asks_a_value())));
    let mut all = parts();
    all[0].events[0].int_post = vec![stores()];
    assert_eq!(says(&all, &unit()), Err((0, asks_a_value())));
}

/// A node or an output that names a port or a node that its part has not.
#[test]
fn an_operand_that_a_part_has_not_is_refused() {
    let mut all = parts();
    all[1].body[0].args[1] = input(2);
    assert_eq!(says(&all, &unit()), Err((1, no_operand())));
    let mut all = parts();
    all[1].body[0].args[1] = body(1);
    assert_eq!(says(&all, &unit()), Err((1, no_operand())));
    let mut all = parts();
    all[1].outputs[0].source = body(1);
    assert_eq!(says(&all, &unit()), Err((1, no_operand())));
    // The first part is asked too: nothing stands before it that could have its node.
    let mut all = parts();
    all[0].outputs[0].source = body(9);
    assert_eq!(says(&all, &unit()), Err((0, no_operand())));
}

/// A node or an output that reads the values of several items behind those of a port is joined in
/// no part, also not in the first.
#[test]
fn an_operand_behind_the_members_of_a_port_is_refused() {
    let extended = || OperandData::Extended {
        init: 0,
        body: 0,
        count: aff(lin(2, vec![])),
        own: OwnItemsData::up_to_reader(),
    };
    for part in [0, 1] {
        let mut all = parts();
        all[part].body[0].args[0] = extended();
        assert_eq!(says(&all, &unit()), Err((part, no_operand())));
        let mut all = parts();
        all[part].outputs[0].source = extended();
        assert_eq!(says(&all, &unit()), Err((part, no_operand())));
    }
}
