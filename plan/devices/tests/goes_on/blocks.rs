//! **The same pair where a row stands for a block of positions**, as the entries of a long text do:
//! the item that ends a block stores its row, and a member of the read is a block that is closed.
//! Slots, lengths and pages are counted in positions all the same. Each fault is one change in that
//! pair.
use super::*;

/// The positions of a block, and the rows of a page.
const K: i64 = 2;
const EACH: i64 = PAGE / K;
/// Where the words of the host lie: how many blocks are closed at each item, and how many of each
/// request were before the step.
const CLOSED: i64 = 48;
const BEFORE: i64 = CLOSED + ROWS;

fn closed(t: u64) -> WordData {
    word(WORDS, WordKindData::I32, CLOSED, vec![(1, d(t))])
}

fn were(r: u64) -> WordData {
    word(WORDS, WordKindData::I32, BEFORE, vec![(1, d(r))])
}

/// The item has a slot, and the slot ends its block.
fn makes() -> Vec<AffineData> {
    vec![
        sum(0, vec![], vec![(1, slot(0))]),
        sum(1, vec![(-K, d(3))], vec![(1, slot(0))]),
    ]
}

/// Coordinate 3 is one more than the slot's row in the pool.
fn past() -> Vec<AffineData> {
    vec![
        sum(K, vec![(-K, d(3))], vec![(1, slot(0))]),
        sum(-1, vec![(K, d(3))], vec![(-1, slot(0))]),
    ]
}

fn past_rows() -> LinearData {
    lin(1, vec![(EACH, p(PAGES))])
}

/// The key or the value of the block that row `t` ends.
fn made(half: i64) -> ViewData {
    let place = || {
        let at = vec![(PB, d(4)), (RB, d(5)), (W, d(2))];
        cell(of(0, 0), sum(half * KEYS, at, vec![]))
    };
    let bounds = vec![
        live(LIVE),
        lin(1, vec![]),
        lin(WIDE, vec![]),
        past_rows(),
        live(PAGES),
        lin(EACH, vec![]),
    ];
    let in_page = vec![
        sum(1, vec![(EACH, d(4)), (1, d(5)), (-1, d(3))], vec![]),
        sum(-1, vec![(1, d(3)), (-EACH, d(4)), (-1, d(5))], vec![]),
    ];
    let guards = [makes(), past(), in_page].concat();
    let mut v = view(bounds, guards, vec![place()]);
    v.write_units = vec![place()];
    v
}

fn blocks_store() -> ContractData {
    let mut a = store(1);
    for half in 0..2 {
        a.events[0].writes[half] = made(half as i64);
        let out = &mut a.outputs[half];
        out.view = made(half as i64);
        out.live = makes();
        out.pin = Some(PinData {
            guards: past(),
            count: past_rows(),
        });
    }
    a
}

/// The blocks of the request that are closed at `t`'s position.
fn all_closed(half: i64) -> PortData {
    let mut q = up_to_own(of(0, 0), half);
    q.members = sum(0, vec![], vec![(1, closed(0))]);
    q.view.bounds[1] = lin(EACH * ROW, vec![]);
    q.view.bounds[5] = lin(EACH, vec![]);
    let g = &mut q.view.guards;
    g[2] = sum(-1, vec![(-1, d(1))], vec![(1, closed(0))]);
    g[3] = sum(0, vec![(1, d(1)), (-EACH, d(4)), (-1, d(5))], vec![]);
    g[4] = sum(0, vec![(-1, d(1)), (EACH, d(4)), (1, d(5))], vec![]);
    q
}

/// Those that were closed before the step.
fn were_closed(half: i64) -> PortData {
    let mut q = all_closed(half);
    let old = vec![(1, len(3)), (-1, end(3)), (1, first(3))];
    q.view.guards[2] = sum(-K, vec![(-K, d(1))], old);
    q.members = sum(0, vec![], vec![(1, were(3))]);
    q
}

/// Where the four facts of the counts stand, behind those of [`table_facts`].
const NO_MORE_CLOSED: usize = 8;
const NO_FEWER_CLOSED: usize = 9;
const NO_FEWER_BEFORE: usize = 10;
const NO_MORE_BEFORE: usize = 11;

fn asks() -> Vec<AssertData> {
    let mut f = table_facts();
    let items = |conclusion| all(vec![live(LIVE), live(LIVE_REQS)], own(0, 1), conclusion);
    let requests = |conclusion| all(vec![live(LIVE_REQS)], vec![], conclusion);
    f.extend([
        items(sum(
            1,
            vec![(1, d(0))],
            vec![(1, len(1)), (-1, end(1)), (-K, closed(0))],
        )),
        items(sum(
            K - 2,
            vec![(-1, d(0))],
            vec![(-1, len(1)), (1, end(1)), (K, closed(0))],
        )),
        requests(sum(
            K - 1,
            vec![],
            vec![(K, were(0)), (-1, len(0)), (1, end(0)), (-1, first(0))],
        )),
        requests(sum(
            0,
            vec![],
            vec![(1, len(0)), (-1, end(0)), (1, first(0)), (-K, were(0))],
        )),
    ]);
    f
}

fn blocks_read(facts: Vec<AssertData>) -> ContractData {
    let mut k = attention(1);
    for half in 0..2 {
        k.inputs[1 + half] = all_closed(half as i64);
    }
    k.events[0].int_pre = facts;
    k
}

/// The items that end a block, `K` apart, up to the last one that is closed at the reader's.
fn ends_of_blocks() -> OwnItemsData {
    OwnItemsData {
        last: sum(-1, vec![], vec![(1, end(3)), (-1, len(3)), (K, closed(0))]),
        every: K as u64,
    }
}

fn blocks_unit(facts: Vec<AssertData>) -> ContractData {
    let (mut one, a) = (unit(1), blocks_store());
    one.events[0].writes[..2].clone_from_slice(&a.events[0].writes);
    one.outputs[..2].clone_from_slice(&a.outputs);
    for half in 0..2 {
        one.inputs[3 + half] = were_closed(half as i64);
        let arg = &mut one.body[2].args[1 + half];
        let OperandData::Extended { count, own, .. } = arg else {
            unreachable!()
        };
        *count = all_closed(half as i64).members;
        *own = ends_of_blocks();
    }
    one.events[0].int_pre = [slot_facts(LIVE_REQS), facts].concat();
    one
}

/// The pair has no joined contract, by the cause of a port that neither is handed on nor goes on.
fn no_blocks(a: &ContractData, k: &ContractData, fault: &str) {
    let said = says(a, k, &blocks_unit(asks()));
    assert_eq!(said, Err((1, reads_written())), "{fault}");
}

/// The unit is not the joined contract.
fn other_unit(change: impl Fn(&mut ContractData), fault: &str) {
    let mut one = blocks_unit(asks());
    change(&mut one);
    let said = says(&blocks_store(), &blocks_read(asks()), &one);
    assert!(matches!(said, Err((2, _))), "{fault}: {said:?}");
}

#[test]
fn an_attention_goes_on_over_a_row_for_each_block() {
    let (a, k, one) = (blocks_store(), blocks_read(asks()), blocks_unit(asks()));
    assert_eq!(says(&a, &k, &one), Ok(()));
}

#[test]
fn a_count_of_blocks_that_is_not_bounded_from_both_sides_is_refused() {
    for at in [
        NO_MORE_CLOSED,
        NO_FEWER_CLOSED,
        NO_FEWER_BEFORE,
        NO_MORE_BEFORE,
    ] {
        let mut f = asks();
        f.remove(at);
        no_blocks(&blocks_store(), &blocks_read(f), &format!("fact {at}"));
    }
}

/// Pages of three rows of a block of two are pages of six positions, and the facts of the slots
/// speak of four.
#[test]
fn a_page_of_other_positions_than_the_slots_is_refused() {
    let mut k = blocks_read(asks());
    for q in &mut k.inputs[1..] {
        q.view.bounds[5] = lin(EACH + 1, vec![]);
        q.view.bounds[1] = lin((EACH + 1) * ROW, vec![]);
        q.view.guards[3].linear.terms[1].0 = -(EACH + 1);
        q.view.guards[4].linear.terms[1].0 = EACH + 1;
    }
    let said = says(&blocks_store(), &k, &blocks_unit(asks()));
    assert_eq!(said, Err((1, reads_other_pages())), "three rows a page");
}

/// A row that each item made would be made by all items of its block.
#[test]
fn a_store_that_forgets_where_a_block_ends_is_refused() {
    let mut a = blocks_store();
    for half in 0..2 {
        a.events[0].writes[half].guards.remove(1);
        a.outputs[half].view.guards.remove(1);
        a.outputs[half].live.remove(1);
    }
    no_blocks(&a, &blocks_read(asks()), "every item makes one");
}

#[test]
fn a_store_without_its_pin_is_refused() {
    let mut a = blocks_store();
    a.outputs[0].pin = None;
    no_blocks(&a, &blocks_read(asks()), "no pin");
}

#[test]
fn a_unit_with_another_count_or_other_items_is_another() {
    other_unit(
        |one| one.inputs[3].members = sum(0, vec![], vec![(1, closed(0))]),
        "the blocks closed now for those before",
    );
    other_unit(
        |one| one.inputs[3].view.guards[2].linear.constant += 1,
        "a block that the step closes, shown as old",
    );
    let own = |one: &mut ContractData, change: &dyn Fn(&mut OwnItemsData)| {
        let OperandData::Extended { own, .. } = &mut one.body[2].args[1] else {
            unreachable!()
        };
        change(own);
    };
    other_unit(
        |one| own(one, &|o| o.last.linear.constant += K),
        "the last one a block further",
    );
    other_unit(|one| own(one, &|o| o.every = 1), "every item");
    other_unit(
        |one| own(one, &|o| *o = OwnItemsData::up_to_reader()),
        "up to the reader",
    );
}
