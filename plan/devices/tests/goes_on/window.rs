//! **The same pair where an item sees the last positions alone**, in the words of the mesh's
//! `keeps_slid` and `attends_slid`: a request gives back the pages that nobody sees any more, so
//! entry `p` of its row of the table is its page `first[r] + p`, and member `j` of an item is
//! position `low[t] + j`. Each fault is one change in that pair.
use super::*;

#[path = "counted.rs"]
mod counted;

/// The most positions that an item sees: another number than a row of the table has room for, and
/// no fewer than the rows of a step.
const WINDOW: i64 = 10;
/// Where the words of the window lie, behind the first rows: the pages given back and the positions
/// listed of each request, and the first position that each item reads.
const GONE: i64 = STARTS + REQS + 1;
const LISTED: i64 = GONE + REQS;
const LOW: i64 = LISTED + REQS;
/// Another table of each kind, behind all of these.
const FURTHER: i64 = 64;

fn gone(r: u64) -> WordData {
    word(WORDS, WordKindData::I32, GONE, vec![(1, d(r))])
}

fn listed(r: u64) -> WordData {
    word(WORDS, WordKindData::I32, LISTED, vec![(1, d(r))])
}

fn low(t: u64) -> WordData {
    word(WORDS, WordKindData::I32, LOW, vec![(1, d(t))])
}

/// The port, from that of the whole text.
fn seen(pool: u64, half: i64) -> PortData {
    let mut q = up_to_own(pool, half);
    q.members.words.push((-1, low(0)));
    q.view.bounds[1] = lin(WINDOW, vec![]);
    let g = &mut q.view.guards;
    g[2].words.push((-1, low(0)));
    g[3].words = vec![(1, low(0)), (-PAGE, gone(3))];
    g[4].words = vec![(-1, low(0)), (PAGE, gone(3))];
    g.push(sum(
        -1,
        vec![(-PAGE, d(4)), (-1, d(5))],
        vec![(1, listed(3))],
    ));
    q
}

/// That port with the positions from before the step.
fn seen_before(pool: u64, half: i64) -> PortData {
    let (mut q, whole) = (seen(pool, half), before(pool, half));
    q.members = whole.members;
    q.view.guards[2] = whole.view.guards[2].clone();
    q.members.words.push((-1, low(0)));
    q.view.guards[2].words.push((-1, low(0)));
    q
}

fn guards_of(f: &mut AssertData) -> &mut Vec<AffineData> {
    match f {
        AssertData::AllHold { guards, .. } => guards,
        AssertData::Apart { right, .. } => &mut right.guards,
        _ => unreachable!("no fact of a place"),
    }
}

/// What the store asks: the places are counted from the first page that is listed.
fn places() -> Vec<AssertData> {
    let mut f = slot_facts(LIVE_REQS);
    for at in [AT_LEAST, AT_MOST] {
        let g = guards_of(&mut f[at]);
        g[2].words.insert(0, (PAGE, gone(1)));
        g[3].words.push((-PAGE, gone(1)));
    }
    guards_of(&mut f[APART])[0].words.push((-PAGE, gone(0)));
    f
}

/// Where the facts of the window stand, behind those of [`table_facts`].
const ALL_LISTED: usize = 8;
const NO_FEWER_GONE: usize = 9;
const LOW_COUNTED: usize = 10;
const LOW_LISTED: usize = 11;
const IN_WINDOW: usize = 12;
const WINDOW_FULL: usize = 13;
const FEW_ROWS: usize = 14;

/// What the attention asks.
fn windows() -> Vec<AssertData> {
    let mut f = table_facts();
    f[LENGTHS] = all(
        vec![live(LIVE_REQS)],
        vec![],
        sum(PAGE * ROW, vec![], vec![(-1, len(0)), (PAGE, gone(0))]),
    );
    let requests = |words| all(vec![live(LIVE_REQS)], vec![], sum(0, vec![], words));
    let items = |more: Vec<AffineData>, conclusion| {
        let guards = [own(0, 1), more].concat();
        all(vec![live(LIVE), live(LIVE_REQS)], guards, conclusion)
    };
    f.extend([
        requests(vec![(1, listed(0)), (-1, len(0)), (PAGE, gone(0))]),
        requests(vec![(1, gone(0))]),
        all(vec![live(LIVE)], vec![], sum(0, vec![], vec![(1, low(0))])),
        items(vec![], sum(0, vec![], vec![(1, low(0)), (-PAGE, gone(1))])),
        items(
            vec![],
            sum(
                WINDOW - 1,
                vec![(-1, d(0))],
                vec![(-1, len(1)), (1, end(1)), (1, low(0))],
            ),
        ),
        items(
            vec![sum(-1, vec![], vec![(1, low(0))])],
            sum(
                1 - WINDOW,
                vec![(1, d(0))],
                vec![(1, len(1)), (-1, end(1)), (-1, low(0))],
            ),
        ),
        all(vec![], vec![], sum(ROWS, vec![(-1, p(LIVE))], vec![])),
    ]);
    f
}

/// A launch reads what a request lists.
fn listed_reads(k: &mut ContractData, ranks: u64) {
    for v in &mut k.events[0].reads {
        if (0..ranks).any(|r| v.cells[0].buffer == BufferIx(of(r, 0))) {
            v.guards[0].words = vec![(1, listed(3))];
        }
    }
}

fn store_of(ranks: u64) -> ContractData {
    let mut a = store(ranks);
    a.events[0].int_pre = places();
    a
}

fn attention_of(ranks: u64) -> ContractData {
    let mut k = attention(ranks);
    listed_reads(&mut k, ranks);
    for r in 0..ranks {
        for half in 0..2 {
            k.inputs[(3 * r + 1 + half) as usize] = seen(of(r, 0), half as i64);
        }
    }
    k.events[0].int_pre = windows();
    k
}

fn unit_of(ranks: u64) -> ContractData {
    let mut one = unit(ranks);
    listed_reads(&mut one, ranks);
    let (ports, nodes) = (2 * ranks, 2 * ranks);
    for r in 0..ranks {
        for half in 0..2 {
            one.inputs[(ports + 3 * r + 1 + half) as usize] = seen_before(of(r, 0), half as i64);
            let arg = &mut one.body[(nodes + r) as usize].args[(1 + half) as usize];
            let OperandData::Extended { count, .. } = arg else {
                unreachable!()
            };
            *count = seen(of(r, 0), half as i64).members;
        }
    }
    one.events[0].int_pre = [places(), windows()].concat();
    one
}

/// The pair has no joined contract, by the cause of a port that neither is handed on nor goes on.
fn refused(a: &ContractData, k: &ContractData, fault: &str) {
    assert_eq!(
        says(a, k, &unit_of(1)),
        Err((1, reads_written())),
        "{fault}"
    );
}

/// The unit is not the joined contract.
fn no_join(one: &ContractData, fault: &str) {
    let said = says(&store_of(1), &attention_of(1), one);
    assert_eq!(said, Err((2, other_ports())), "{fault}");
}

/// The attention with both of its ports changed.
fn other_ports_of(change: impl Fn(&mut PortData)) -> ContractData {
    let mut k = attention_of(1);
    k.inputs[1..].iter_mut().for_each(change);
    k
}

/// The attention with one of its facts changed.
fn other_fact(at: usize, change: impl Fn(&mut AssertData)) -> ContractData {
    let mut k = attention_of(1);
    change(&mut k.events[0].int_pre[at]);
    k
}

/// The store with some of its facts changed.
fn other_places(at: &[usize], change: impl Fn(&mut AssertData)) -> ContractData {
    let mut a = store_of(1);
    for at in at {
        change(&mut a.events[0].int_pre[*at]);
    }
    a
}

fn conclusion_of(f: &mut AssertData) -> &mut AffineData {
    match f {
        AssertData::AllHold { conclusion, .. } => conclusion,
        _ => unreachable!("no fact with a conclusion"),
    }
}

/// Every word of table `at` in the port, moved to another place.
fn move_words(q: &mut PortData, at: i64, by: i64) {
    let guards = q.view.guards.iter_mut();
    for a in guards.chain([&mut q.members]) {
        for (_, w) in &mut a.words {
            if w.index.constant == at {
                w.index.constant += by;
            }
        }
    }
}

fn is_gone(w: &WordData) -> bool {
    w.index.constant == GONE
}

#[test]
fn an_attention_through_a_window_goes_on() {
    for ranks in [1, 8] {
        let said = says(&store_of(ranks), &attention_of(ranks), &unit_of(ranks));
        assert_eq!(said, Ok(()), "{ranks} ranks");
    }
}

/// A read through a window behind the store of the whole text, and the other way round: the two
/// speak of other places.
#[test]
fn a_window_and_the_whole_text_do_not_meet() {
    refused(&store(1), &attention_of(1), "the store of the whole text");
    refused(&store_of(1), &attention(1), "the read of the whole text");
}

/// The store counts its places from other first pages than the port does.
#[test]
fn a_store_by_other_first_pages_is_refused() {
    let further = |f: &mut AssertData| moved(f, is_gone, |w| w.index.constant += FURTHER);
    for at in [
        &[AT_LEAST][..],
        &[AT_MOST],
        &[APART],
        &[AT_LEAST, AT_MOST, APART],
    ] {
        let a = other_places(at, further);
        refused(&a, &attention_of(1), &format!("facts {at:?}"));
    }
}

/// The store counts its places from the request's first page: that page may be another's by now.
#[test]
fn a_store_that_leaves_the_first_pages_out_is_refused() {
    for at in [APART, AT_LEAST, AT_MOST] {
        let a = other_places(&[at], |f| {
            for g in guards_of(f) {
                g.words.retain(|(_, w)| !is_gone(w));
            }
        });
        refused(&a, &attention_of(1), &format!("fact {at}"));
    }
}

/// Only a request's first row is said to read from its listed pages on.
#[test]
fn a_window_that_is_listed_for_one_row_a_request_is_refused() {
    let k = other_fact(LOW_LISTED, |f| {
        guards_of(f).push(sum(0, vec![(-1, d(0))], vec![(1, first(1))]));
    });
    refused(&store_of(1), &k, "the first row alone");
}

/// The port begins where another row's window does, or by the table of another store.
#[test]
fn a_port_by_another_low_is_refused() {
    for (by, fault) in [(-1, "the row before"), (FURTHER, "the other store's")] {
        let k = other_ports_of(|q| move_words(q, LOW, by));
        refused(&store_of(1), &k, fault);
        let mut one = unit_of(1);
        move_words(&mut one.inputs[3], LOW, by);
        no_join(&one, fault);
    }
}

/// The count says that the first positions are left out, and the places are those of the first.
#[test]
fn a_port_with_low_in_its_count_alone_is_refused() {
    let k = other_ports_of(|q| {
        for g in &mut q.view.guards[3..5] {
            g.words.remove(0);
        }
    });
    refused(&store_of(1), &k, "no low in the places");
}

/// The cut port ends before the step's own rows, counted from the window's first position.
#[test]
fn a_cut_port_with_another_end_is_refused() {
    let with = |change: fn(&mut Vec<(i64, WordData)>)| {
        let mut one = unit_of(1);
        change(&mut one.inputs[3].members.words);
        change(&mut one.inputs[3].view.guards[2].words);
        one
    };
    no_join(&with(|w| w.truncate(3)), "low is not taken away");
    no_join(&with(|w| w.push((-1, first(3)))), "the first row twice");
}

/// The request has a page more than it lists: the members on it would have no place.
#[test]
fn a_list_that_is_a_page_short_is_refused() {
    let k = other_fact(ALL_LISTED, |f| conclusion_of(f).linear.constant += PAGE);
    refused(&store_of(1), &k, "a page short");
}

/// `low[t]` may be one less than the window begins: then the count is one more than the port has
/// members.
#[test]
fn a_count_of_one_more_than_the_window_is_refused() {
    let k = other_fact(IN_WINDOW, |f| conclusion_of(f).linear.constant += 1);
    refused(&store_of(1), &k, "window + 1");
}

/// A step of more rows than the window: the port from before it would have fewer members than none.
#[test]
fn a_step_past_the_window_is_refused() {
    let rows = |n: i64| other_fact(FEW_ROWS, |f| conclusion_of(f).linear.constant = n);
    refused(&store_of(1), &rows(WINDOW + 1), "a row more");
    // As many as the window has are taken: then the attention's own demand is another word.
    let mut one = unit_of(1);
    let at = places().len() + FEW_ROWS;
    conclusion_of(&mut one.events[0].int_pre[at])
        .linear
        .constant = WINDOW;
    assert_eq!(says(&store_of(1), &rows(WINDOW), &one), Ok(()));
}

#[test]
fn a_window_that_does_not_ask_a_fact_is_refused() {
    let facts = [
        LENGTHS,
        ALL_LISTED,
        NO_FEWER_GONE,
        LOW_COUNTED,
        LOW_LISTED,
        IN_WINDOW,
        WINDOW_FULL,
        FEW_ROWS,
    ];
    for at in facts {
        let mut k = attention_of(1);
        k.events[0].int_pre.remove(at);
        refused(&store_of(1), &k, &format!("without fact {at}"));
        let mut a = store_of(1);
        a.events[0].int_post = vec![windows().swap_remove(at)];
        refused(&a, &attention_of(1), &format!("the store leaves fact {at}"));
    }
}
