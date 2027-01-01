//! Operations over the buffers of several GPUs: `x.on(q)` is GPU `q`'s own buffer.
use coral_kernel_contract_forms::part;

/// Every GPU's part becomes the sum of all of them, in place.
#[part]
pub fn all_reduce<F: Format, const WORLD: usize, const WIDTH: usize, n: Live<ROWS>>(
    part: InOut![F; n, WIDTH],
) {
    items![n];
    let parts = each![q < WORLD: port![live_rows(part.on(q))]];
    let sum = over("coral/add", [WIDTH, WORLD, code(F)], parts, WIDTH);
    for q in 0..WORLD {
        part.on(q) = sum;
    }
}

/// Every GPU gets the parts of all GPUs one behind the other, each item whole: what an all-gather
/// leaves of one item. Whoever takes this part asks for one.
#[part]
pub fn whole_of_parts<F: Format, const WORLD: usize, const WIDTH: usize, n: Live<ROWS>>(
    part: In![F; n, WIDTH],
    whole: Out![F; n, WORLD * WIDTH],
) {
    items![n];
    let parts = each![q < WORLD: port![live_rows(part.on(q))]];
    let all = over("coral/concat", [1], [WIDTH; WORLD], parts, WORLD * WIDTH);
    for q in 0..WORLD {
        whole.on(q) = all;
    }
}

/// Every GPU gets the rows of all shards side by side, by way of a gathered copy, which has one
/// GPU's rows behind another's.
#[part]
pub fn concat<F: Format, const WORLD: usize, const WIDTH: usize, n: Live<PICKS>>(
    shard: In![F; n, WIDTH],
    gathered: Scratch![F; WORLD * PICKS, WIDTH],
    logits: Out![F; n, WORLD * WIDTH],
) {
    items![n];
    let shards = each![q < WORLD: port![live_rows(shard.on(q))]];
    let row = over("coral/concat", [1], [WIDTH; WORLD], shards, WORLD * WIDTH);
    for q in 0..WORLD {
        logits.on(q) = row;
    }
}

/// **The sum of all GPUs' parts, each row on one GPU alone, its owner**: GPU `q` gets rows
/// `q * OWN` on, `OWN` of them, at their places in a buffer for all rows, whose other rows nobody
/// writes. Each GPU has a part of every row. It is one value on one GPU, so what reads it on
/// another has to get it from there ([`gather_own_rows`]).
#[part]
pub fn sum_to_owner<
    F: Format,
    const WORLD: usize,
    const WIDTH: usize,
    const OWN: usize,
    n: Live<ROWS>,
>(
    l: Launch,
    part: In![F; n, WIDTH],
    mine: Out![F; n, WIDTH],
) {
    items![n];
    requires![at l: ROWS == WORLD * OWN];
    let parts = each![q < WORLD: port![live_rows(part.on(q))]];
    let sum = over("coral/add", [WIDTH, WORLD, code(F)], parts, WIDTH);
    for q in 0..WORLD {
        writes![at l: mine.on(q)[size(F) * (WIDTH * t + e)][t < ROWS, _ < 1, e < WIDTH] where q * OWN <= t && t < (q + 1) * OWN];
        output![mine.on(q)[size(F) * (WIDTH * t + e)][t < n, _ < 1, e < WIDTH] live q * OWN <= t && t < (q + 1) * OWN] =
            sum;
    }
}

/// **The rows of all owners on every GPU**: GPU `q` has made `c` of them, the rows of the step from
/// `q * OWN` on, and every GPU gets them at their places among all. One item, whose ports have the
/// rows as members: a GPU with no row then has a port without a member, and not an item that is not
/// there. The call moves `OWN` rows of each GPU, whatever the counts are; nothing is said of the
/// rows behind them.
#[part]
pub fn gather_own_rows<
    F: Format,
    const WORLD: usize,
    const WIDTH: usize,
    const OWN: usize,
    c0: Param,
    c1: Param,
    c2: Param,
    c3: Param,
>(
    l: Launch,
    mine: In![F; WORLD * OWN, WIDTH],
    all: Out![F; WORLD * OWN, WIDTH],
) {
    checks![WORLD == 4];
    // No GPU has more rows than its place holds: the next one's would stand on them.
    requires![at l:
        0 <= c0, c0 <= OWN,
        0 <= c1, c1 <= OWN,
        0 <= c2, c2 <= OWN,
        0 <= c3, c3 <= OWN
    ];
    items![1];
    let p0 = port![mine.on(0)[size(F) * (WIDTH * j + e)][_ < 1, j < c0, e < WIDTH] members c0];
    let p1 =
        port![mine.on(1)[size(F) * (WIDTH * (OWN + j) + e)][_ < 1, j < c1, e < WIDTH] members c1];
    let p2 = port![mine.on(2)[size(F) * (WIDTH * (2 * OWN + j) + e)][_ < 1, j < c2, e < WIDTH] members c2];
    let p3 = port![mine.on(3)[size(F) * (WIDTH * (3 * OWN + j) + e)][_ < 1, j < c3, e < WIDTH] members c3];
    for q in 0..WORLD {
        output![all.on(q)[size(F) * (WIDTH * j + e)][_ < 1, j < c0, e < WIDTH]] = gather(p0);
    }
    for q in 0..WORLD {
        output![all.on(q)[size(F) * (WIDTH * (OWN + j) + e)][_ < 1, j < c1, e < WIDTH]] =
            gather(p1);
    }
    for q in 0..WORLD {
        output![all.on(q)[size(F) * (WIDTH * (2 * OWN + j) + e)][_ < 1, j < c2, e < WIDTH]] =
            gather(p2);
    }
    for q in 0..WORLD {
        output![all.on(q)[size(F) * (WIDTH * (3 * OWN + j) + e)][_ < 1, j < c3, e < WIDTH]] =
            gather(p3);
    }
}

/// The first `n` words of GPU `FROM` on every GPU, in block `FROM` of its buffer: the same value in
/// a second place. The call moves `ROOM` words of each GPU, whatever `n` is; nothing is said of
/// what the other GPU, `IDLE`, sent, nor of the blocks it lies in.
#[part]
pub fn words_of_one<
    const WORLD: usize,
    const FROM: usize,
    const IDLE: usize,
    const ROOM: usize,
    n: Live<PICKS>,
>(
    send: In![i64; ROOM],
    recv: Out![i64; WORLD * ROOM],
) {
    items![n];
    checks![PICKS <= ROOM];
    let sent = port![rows(send.on(FROM), n)];
    for q in 0..WORLD {
        output![rows_from(recv.on(q), FROM * ROOM, n)] = gather(sent);
    }
    idle![send.on(IDLE)];
}

/// GPU 0's rows on every GPU, in block 0 of each GPU's buffer: the same value in a second place.
/// Nothing is said of what the other GPUs sent, nor of the blocks that it lies in, nor of any range
/// of the numbers: who forms an address from them says that for itself.
#[part]
pub fn rows_of_first<F: Format, const WORLD: usize, const WIDTH: usize, n: Live<ROWS>>(
    send: In![F; n, WIDTH],
    recv: Out![F; WORLD * ROWS, WIDTH],
) {
    items![n];
    let first = port![live_rows(send.on(0))];
    for q in 0..WORLD {
        output![rows(recv.on(q), n)] = gather(first);
    }
    for q in 1..WORLD {
        idle![send.on(q)];
    }
}

/// The last choice among what every GPU chose from its part, once more on every GPU, from a copy of
/// all parts that each GPU has: of the places that name an entry the `CHOSEN` with the highest
/// scores told, and -1 behind them where there are fewer.
///
/// **It is one value on all GPUs, so what makes it has to give the same numbers in the same order
/// from the same bytes**, of equal scores too: the operator has this one answer
/// (`choice_among_parts`).
///
/// **It asks nothing of the numbers.** They stand in f32, of which no fact can speak. So the
/// operator has an answer for every one, which the i32 of the result holds (`told_entry`): its
/// whole part, and 2^31 - 1 for a larger one, as the card turns an f32 into an i32. The parts tell
/// whole numbers below 2^24, which stay as they are.
#[part]
pub fn choice_of_parts<const WORLD: usize, const CHOSEN: usize, n: Live<ROWS>>(
    told: In![f32; n, CHOSEN + CHOSEN],
    gathered: Out![f32; WORLD * ROWS, CHOSEN + CHOSEN],
    choice: Out![i32; n, CHOSEN],
) {
    items![n];
    let parts = each![q < WORLD: port![live_rows(told.on(q))]];
    // The very values that a GPU chooses from, so that all are seen to choose from the same.
    for q in 0..WORLD {
        for p in 0..WORLD {
            output![rows_from(gathered.on(q), p * ROWS, n)] = parts.nth(p);
        }
    }
    let list = over("coral/choice-of-parts", [WORLD, CHOSEN], parts, CHOSEN);
    for q in 0..WORLD {
        choice.on(q) = list;
    }
}

/// Eight lists of numbers on each GPU, `WIDTH` a row, side by side on GPU 0, and how many numbers
/// of the other GPUs' are not GPU 0's own. **Where `unlike` is 0, each GPU's list holds GPU 0's
/// numbers, in every live row.** Of a count above 0 it says nothing.
///
/// The lists are DeepSeek-V4's experts of a row, `WIDTH` of `EXPERTS`. Each copy on GPU 0 is the
/// copy of ONE GPU's list, so whose list it is can be read off the contract, and a copy has its
/// input's numbers also where a result is wrong. The fact is of GPU 0's own memory: no event can
/// speak of another GPU's. That a GPU's list is a right choice says nothing here, for two right
/// choices may differ.
///
/// It asks of each GPU's lists that they are there, by the fact that the choice leaves on its own
/// GPU: every number is 0 or more. The start behind the last request is the number of live rows.
/// What the other GPUs gather and count is not spoken of.
#[part]
pub fn eight_lists_compared<
    const WORLD: usize,
    const LISTS: usize,
    const EXPERTS: usize,
    const WIDTH: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    each_joined: Launches,
    each_counted: Launches,
    l0: In![i32; n, WIDTH],
    l1: In![i32; n, WIDTH],
    l2: In![i32; n, WIDTH],
    l3: In![i32; n, WIDTH],
    l4: In![i32; n, WIDTH],
    l5: In![i32; n, WIDTH],
    l6: In![i32; n, WIDTH],
    l7: In![i32; n, WIDTH],
    starts: In![i32; REQS + 1],
    joined: Scratch![i32; LISTS * ROWS, WIDTH],
    gathered: Out![i32; WORLD * LISTS * ROWS, WIDTH],
    unlike: Index![i32; 1],
) {
    items![n];
    checks![LISTS == 8];
    let all = list![l0, l1, l2, l3, l4, l5, l6, l7];
    let chosen = each![k < LISTS: each![q < WORLD: port![live_rows(all.nth(k).on(q))]]];
    for q in 0..WORLD {
        requires![at each_counted.nth(q): starts.on(q)[REQS] == n];
        ensures![at each_counted.nth(q): 0 <= unlike.on(q)[0]];
        for k in 0..LISTS {
            requires![at each_joined.nth(q): forall |e < ROWS * WIDTH| 0 <= all.nth(k).on(q)[e]];
            output![rows_from(gathered.on(0), (q * LISTS + k) * ROWS, n)] = gather(
                "coral/routed-choice",
                [EXPERTS, WIDTH],
                chosen.nth(k).nth(q),
            );
        }
    }
    for q in 1..WORLD {
        idle![gathered.on(q)];
        for k in 0..LISTS {
            ensures![at each_counted.nth(0): forall |t < n, _ < 1, e < WIDTH| unlike.on(0)[0] <= 0
                ==> gathered.on(0)[(q * LISTS + k) * ROWS + t][e] == gathered.on(0)[k * ROWS + t][e]];
        }
    }
}

/// [`eight_lists_compared`] of one list, for the layers that eight do not divide.
#[part]
pub fn one_list_compared<
    const WORLD: usize,
    const EXPERTS: usize,
    const WIDTH: usize,
    n: Live<ROWS>,
    s: Live<REQS>,
>(
    each_joined: Launches,
    each_counted: Launches,
    list: In![i32; n, WIDTH],
    starts: In![i32; REQS + 1],
    joined: Scratch![i32; ROWS, WIDTH],
    gathered: Out![i32; WORLD * ROWS, WIDTH],
    unlike: Index![i32; 1],
) {
    items![n];
    for q in 0..WORLD {
        requires![at each_counted.nth(q): starts.on(q)[REQS] == n];
        requires![at each_joined.nth(q): forall |e < ROWS * WIDTH| 0 <= list.on(q)[e]];
        ensures![at each_counted.nth(q): 0 <= unlike.on(q)[0]];
        let chosen = port![live_rows(list.on(q))];
        output![rows_from(gathered.on(0), q * ROWS, n)] =
            gather("coral/routed-choice", [EXPERTS, WIDTH], chosen);
    }
    for q in 1..WORLD {
        idle![gathered.on(q)];
        ensures![at each_counted.nth(0): forall |t < n, _ < 1, e < WIDTH| unlike.on(0)[0] <= 0
            ==> gathered.on(0)[q * ROWS + t][e] == gathered.on(0)[t][e]];
    }
}
