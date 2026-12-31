//! **Four cards that each chose their experts compare the lists at a step's end**: five launches a
//! card bring its 40 lists together, a gather sends every card's to all, one launch counts. An
//! honest step gives 0, and one number of one card, at any layer, row and place that a request has,
//! gives 1. What the count cannot see is said too: a gather that sends the first card's lists in
//! every card's place.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_cpu_kernels::{codes, table};
use coral_simulated_driver::device::{run_alone, ArgKind, DeviceMem, KernelArg};

const CARDS: usize = 4;
const LAYERS: usize = 40;
const JOINED: usize = 8;
const TOP_K: usize = 6;
/// The rows of a step, those that requests have, and where the requests' rows start.
const ROWS: usize = 5;
const STARTS: [i32; 3] = [0, 1, 4];

/// A card's lists, layer by layer.
type Lists = Vec<Vec<i32>>;

fn ptr(word: u64) -> KernelArg {
    KernelArg {
        kind: ArgKind::Ptr,
        word,
        width: 8,
    }
}

fn put(mem: &mut DeviceMem, words: &[i32]) -> u64 {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let at = mem.alloc(bytes.len()).expect("room");
    mem.write(at, &bytes).expect("written");
    at
}

fn get(mem: &DeviceMem, at: u64, n: usize) -> Vec<i32> {
    let bytes = mem.read(at, 4 * n).expect("in range");
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().expect("four bytes")))
        .collect()
}

fn launch(name: &str, mem: &mut DeviceMem, pointers: &[u64], sizes: &[usize]) {
    let sizes = sizes.iter().map(|n| KernelArg {
        kind: ArgKind::Scalar,
        word: *n as u64,
        width: 4,
    });
    let args: Vec<_> = pointers.iter().map(|p| ptr(*p)).chain(sizes).collect();
    let code = codes()
        .find(|c| c.name == name)
        .expect("a kernel of this name");
    run_alone(
        &table().expect("distinct digests"),
        &code.digest(),
        [1, 1, 1],
        [1, 1, 1],
        &args,
        mem,
    )
    .expect("it runs");
}

/// What the kernels say of the four cards' lists where the gather puts `from[c]`'s in card `c`'s
/// place.
fn counted(cards: &[Lists], from: [usize; CARDS]) -> i32 {
    let numbers = ROWS * TOP_K;
    let sent: Vec<Vec<i32>> = cards
        .iter()
        .map(|lists| {
            let mut mem = DeviceMem::new();
            let at: Vec<u64> = lists.iter().map(|l| put(&mut mem, l)).collect();
            let joined = put(&mut mem, &vec![-7; LAYERS * numbers]);
            for (g, eight) in at.chunks_exact(JOINED).enumerate() {
                let to = joined + (4 * g * JOINED * numbers) as u64;
                launch("lists_join", &mut mem, &[eight, &[to]].concat(), &[numbers]);
            }
            get(&mem, joined, LAYERS * numbers)
        })
        .collect();
    let mut mem = DeviceMem::new();
    let gathered = put(
        &mut mem,
        &from
            .iter()
            .flat_map(|c| sent[*c].clone())
            .collect::<Vec<_>>(),
    );
    let (starts, unlike) = (put(&mut mem, &STARTS), put(&mut mem, &[-7]));
    launch(
        "lists_unlike",
        &mut mem,
        &[gathered, starts, unlike],
        &[STARTS.len() - 1, CARDS, LAYERS, ROWS, TOP_K],
    );
    get(&mem, unlike, 1)[0]
}

/// Lists in which no two places of a card hold one number, the same on every card.
fn honest() -> Vec<Lists> {
    let one = (0..LAYERS)
        .map(|l| {
            (0..ROWS * TOP_K)
                .map(|i| (l * ROWS * TOP_K + i) as i32)
                .collect()
        })
        .collect();
    vec![one; CARDS]
}

const EACH: [usize; CARDS] = [0, 1, 2, 3];

#[test]
fn cards_that_chose_alike_count_0() {
    assert_eq!(counted(&honest(), EACH), 0);
}

/// Planted: one number of one card, for each card and layer, at the first and the last place of the
/// live rows. Two of them count 2.
#[test]
fn one_number_of_one_card_is_seen_at_every_layer() {
    let last = 4 * TOP_K - 1;
    for (c, l, i) in
        (1..CARDS).flat_map(|c| (0..LAYERS).flat_map(move |l| [(c, l, 0), (c, l, last)]))
    {
        let mut cards = honest();
        cards[c][l][i] += 1;
        assert_eq!(counted(&cards, EACH), 1, "card {c} layer {l} place {i}");
        cards[1][LAYERS - 1][7] += 1;
        assert_eq!(
            counted(&cards, EACH),
            2,
            "card {c} layer {l} place {i} and one more"
        );
    }
}

/// The first card is the one that the others are held against: where it alone parts, all three
/// differ.
#[test]
fn the_first_card_alone_counts_three() {
    let mut cards = honest();
    cards[0][11][3] += 1;
    assert_eq!(counted(&cards, EACH), 3);
}

/// The same six in another order are another list: the plan's copies hold their numbers place by
/// place.
#[test]
fn another_order_is_another_list() {
    let mut cards = honest();
    cards[2][5].swap(0, 1);
    assert_eq!(counted(&cards, EACH), 2);
}

/// Row 4 is of no request: what it chose reaches no word, and the step is not stopped for it.
#[test]
fn a_row_of_no_request_is_not_counted() {
    let mut cards = honest();
    cards[3][20][4 * TOP_K] += 1;
    assert_eq!(counted(&cards, EACH), 0);
}

/// **What the count cannot see**: a gather that brings the first card's lists in every card's place
/// counts 0 over cards that parted. The plan's check has to refuse such a gather; no number tells
/// it.
#[test]
fn a_gather_of_one_cards_lists_hides_a_card_that_parted() {
    let mut cards = honest();
    cards[2][0][0] += 1;
    assert_eq!(counted(&cards, EACH), 1);
    assert_eq!(counted(&cards, [0; CARDS]), 0);
}

/// A layer by itself: one list is given and seven are null. Its numbers come first, and nothing is
/// written in the others' places.
#[test]
fn a_null_list_is_left_out() {
    let numbers = ROWS * TOP_K;
    let mut mem = DeviceMem::new();
    let list: Vec<i32> = (0..numbers as i32).collect();
    let (from, joined) = (
        put(&mut mem, &list),
        put(&mut mem, &vec![-7; JOINED * numbers]),
    );
    let null = KernelArg {
        kind: ArgKind::Null,
        word: 0,
        width: 8,
    };
    let count = KernelArg {
        kind: ArgKind::Scalar,
        word: numbers as u64,
        width: 4,
    };
    let args: Vec<_> = [
        vec![ptr(from)],
        vec![null; JOINED - 1],
        vec![ptr(joined), count],
    ]
    .concat();
    let code = codes()
        .find(|c| c.name == "lists_join")
        .expect("a kernel of this name");
    let kernels = table().expect("distinct digests");
    run_alone(
        &kernels,
        &code.digest(),
        [1, 1, 1],
        [1, 1, 1],
        &args,
        &mut mem,
    )
    .expect("it runs");
    assert_eq!(
        get(&mem, joined, JOINED * numbers),
        [list, vec![-7; (JOINED - 1) * numbers]].concat()
    );
}
