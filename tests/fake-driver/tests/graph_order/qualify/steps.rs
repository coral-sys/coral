//! **The steps that a run of `qualify` asks of the server**, from the sizes of its plans alone: for
//! each plan a full step, of as many requests and rows as it takes, and further ones. No GPU is
//! here.

/// A step: of each request its tokens, and how many of them an earlier step takes in; and the rows
/// that the step has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    /// The size of the plan it is for: requests, rows.
    pub size: (usize, usize),
    /// The plan takes no token of a prompt, so each of its requests goes on from a state that it
    /// has: none begins here.
    pub running: bool,
    pub requests: Vec<(usize, usize)>,
}

impl Step {
    /// The rows that the step takes in.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.requests.iter().map(|(all, before)| all - before).sum()
    }

    /// The pages of `cells` rows that its requests need.
    #[must_use]
    pub fn pages(&self, cells: usize) -> usize {
        self.pages_with_a_pass(cells, 0)
    }

    /// The same with the pages that a draft pass behind the step finds: it writes `past` places
    /// behind the rows of each request, so one whose last row stands so near a page's end has the
    /// next page too. 0 for a server without draft tokens.
    #[must_use]
    pub fn pages_with_a_pass(&self, cells: usize, past: usize) -> usize {
        self.requests
            .iter()
            .map(|(all, _)| (all + past).div_ceil(cells))
            .sum()
    }
}

/// The step for a plan of `requests` requests and `rows` rows. **No two of its requests have one
/// length, nor one distance from where their rows start in the step to where they start in the
/// request**: a kernel that takes another request's length, or its length and start together, reads
/// other rows. One of as many rows as requests goes on by one token each. In any other the second
/// request has one row, the last an earlier page before it, and with three rows for each or more no
/// two beside each other have as many; but in one over draft tokens alone, where each has the same.
/// The two longest have as many pages ([`paired`]).
#[must_use]
#[allow(dead_code, reason = "the tests of the steps ask it")]
pub fn full(requests: usize, rows: usize, long: usize, cells: usize) -> Step {
    full_of((requests, rows), false, long, cells)
}

/// The same for a plan that takes running requests alone, where `running` says so: then no request
/// begins.
#[must_use]
pub fn full_of(size: (usize, usize), running: bool, long: usize, cells: usize) -> Step {
    with_one(size, running, long, cells, 1)
}

/// [`full_of`], whose request of one row is the one of number `at`.
fn with_one(
    (requests, rows): (usize, usize),
    running: bool,
    long: usize,
    cells: usize,
    at: usize,
) -> Step {
    // A page of the target and a row more: so a request that goes on reads an earlier page before
    // the one that it writes.
    let page = cells + 1;
    // The rows of each request, and how many it has before them at the least.
    let mut of: Vec<(usize, usize)> = vec![];
    // Of several requests the first one begins, where the plan takes that: it has no kept rows and
    // no state to read, beside others that go on.
    if requests == rows {
        let begins = |r: usize| r == 0 && requests > 1 && !running;
        let least = |r: usize| {
            if begins(r) {
                0
            } else {
                (r * 7 % 37 + 5) * cells / 16
            }
        };
        of.extend((0..requests).map(|r| (1, least(r))));
    } else if requests == 1 {
        // With an earlier step before it, and so that it ends inside a page: the cells after its
        // last row are its own page's.
        of.push((rows, page));
    } else if running {
        // A step over draft tokens alone: each request has its last token and as many draft tokens
        // as the others, and the plan takes no more of them.
        let (each, more) = (rows / requests, rows % requests);
        of.extend((0..requests).map(|r| (each + usize::from(r < more), page)));
    } else {
        let (others, left) = (requests - 1, rows - 1);
        let each = left / others;
        for r in 0..others {
            // Two by two one is longer by as much as the other is shorter.
            let by = if r + 1 == others && r % 2 == 0 {
                0
            } else {
                each / 3
            };
            of.push((if r % 2 == 0 { each + by } else { each - by }, 0));
        }
        // The last one of `long` rows, where the others have a row each beside it.
        if long > 0 && others > 1 && each < long && left >= long + others - 1 {
            let (few, more) = ((left - long) / (others - 1), (left - long) % (others - 1));
            of.iter_mut()
                .enumerate()
                .for_each(|(r, x)| x.0 = few + usize::from(r < more));
            if let Some(last) = of.last_mut() {
                *last = (long, page);
            }
        } else {
            // What is left goes to the last one. With a row for each it goes to the first, so that
            // a prompt begins such a step too, and its request gives its token by another row than
            // the step's row 0.
            let more = if each == 1 { 0 } else { others - 1 };
            of.iter_mut()
                .skip(more)
                .take(1)
                .for_each(|x| x.0 += left - each * others);
            if let Some(last) = of.last_mut() {
                last.1 = if others > 1 { page } else { 0 };
            }
        }
        // The one row alone goes on. In a full step it stands after the prompt that begins.
        of.insert(at, (1, page));
    }
    paired(
        Step {
            running,
            ..spread((requests, rows), &[], of)
        },
        cells,
    )
}

/// **`step` with a second request of as many pages as its longest one has**: the last page of a
/// request that has the most alone is a word that no other item has at its place, so no check could
/// put another item's word there. One that goes on gets more rows before it, and where that is not
/// enough the longest one too. The rows of the step stay the same, and the lengths and starts as
/// far apart as [`spread`] has them. A step where that cannot be stays as it is, and the check says
/// that it did not ask.
fn paired(step: Step, cells: usize) -> Step {
    let pages = |all: usize| all.div_ceil(cells);
    let of = &step.requests;
    let longest = (0..of.len()).max_by_key(|r| of[*r].0);
    let Some(top) =
        longest.filter(|t| of.iter().filter(|x| pages(x.0) == pages(of[*t].0)).count() == 1)
    else {
        return step;
    };
    let starts: Vec<usize> = (0..of.len())
        .map(|r| of[..r].iter().map(|x| x.0 - x.1).sum())
        .collect();
    let more = |r: usize, by: usize| (of[r].0 + by, of[r].1 + by);
    let apart = |a: (usize, (usize, usize)), b: (usize, (usize, usize))| {
        let off = |x: (usize, (usize, usize))| step.rows() + x.1 .1 - starts[x.0];
        a.1 .0.abs_diff(b.1 .0) >= 10 && off(a).abs_diff(off(b)) >= 10
    };
    let mut others: Vec<usize> = (0..of.len())
        .filter(|r| *r != top && of[*r].1 > 0)
        .collect();
    others.sort_by_key(|r| std::cmp::Reverse(of[*r].0));
    let most = pages(of[top].0);
    let grows = |all: usize| all == of[top].0 || of[top].1 > 0;
    // As many pages as the longest has, or one or two more for both.
    let ways = (most..most + 3).flat_map(|p| others.iter().map(move |r| (p * cells, *r)));
    let found = ways.into_iter().find_map(|(end, r)| {
        let page = end + 1 - cells..=end;
        let tops = page.clone().filter(|all| *all >= of[top].0 && grows(*all));
        let both = tops.flat_map(|t| page.clone().map(move |all| (t, all)));
        both.map(|(t, all)| [(top, more(top, t - of[top].0)), (r, more(r, all - of[r].0))])
            .find(|two| {
                let rest = (0..of.len()).filter(|x| *x != top && *x != r);
                apart(two[0], two[1])
                    && rest
                        .into_iter()
                        .all(|x| two.iter().all(|a| apart(*a, (x, of[x]))))
            })
    });
    let mut requests = of.clone();
    found
        .into_iter()
        .flatten()
        .for_each(|(r, x)| requests[r] = x);
    Step { requests, ..step }
}

/// **The order in which a plan takes requests with draft tokens beside pieces of prompts**, for a
/// step of `requests`: their numbers, first those that go on with at most `most` rows, then the
/// pieces, each kind as it stood. The engine refuses such a record in any other order
/// (`BadBinding`), and the server's scheduler makes none (`batch_scheduler/passes.rs`).
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in, and other tests of the steps too"
)]
pub fn short_first(requests: &[(usize, usize)], most: usize) -> Vec<usize> {
    let short = |r: &usize| requests[*r].1 > 0 && requests[*r].0 - requests[*r].1 <= most;
    let (first, then): (Vec<usize>, Vec<usize>) = (0..requests.len()).partition(short);
    [first, then].concat()
}

/// **`step` of a plan that takes draft tokens beside prompts, with a short request of `most`
/// rows**, as many as the plan takes of a request that goes on: a state is kept after each of them.
/// With one row alone the state after it is the request's last one, which another launch of the
/// unit leaves there too, so nobody would miss the launch that lays the others. The rows come from
/// the longest piece, and the step has as many as before. A step that has such a request, or none
/// that goes on with a few rows, stays as it is.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in, and other tests of the steps too"
)]
pub fn with_short(step: &Step, most: usize) -> Step {
    let rows = |x: &(usize, usize)| x.0 - x.1;
    let of = &step.requests;
    let short = (0..of.len())
        .filter(|r| of[*r].1 > 0 && rows(&of[*r]) <= most)
        .max_by_key(|r| rows(&of[*r]));
    let longest = (0..of.len()).max_by_key(|r| rows(&of[*r]));
    let mut out = step.clone();
    if let (Some(short), Some(longest)) = (short, longest) {
        let more = most - rows(&of[short]);
        if short != longest && rows(&of[longest]) > most + more {
            out.requests[short].0 += more;
            // One that goes on has more rows before it, and one that begins has fewer.
            match &mut out.requests[longest] {
                (all, 0) => *all -= more,
                (_, before) => *before += more,
            }
        }
    }
    out
}

/// **`step` over draft tokens alone, its rows dealt unevenly**, where the plan takes more rows of a
/// request than an equal share: the first request has `most` rows, the next one row, then
/// `most - 1` and two, and so on, as far as the rows go. The step has as many requests and rows as
/// before. With an equal share no request had `most` rows, as one with all its draft tokens has,
/// and none had few: a kernel that goes by a request's rows takes another way for each count. A
/// step whose share is `most` stays as it is, and so does one of a row a request, one request
/// alone, and one of a plan that takes prompts ([`with_short`]).
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in, and other tests of the steps too"
)]
pub fn uneven(step: &Step, most: usize, cells: usize) -> Step {
    let (requests, rows) = (step.requests.len(), step.rows());
    if !step.running || requests < 2 || rows <= requests || rows >= requests * most {
        return step.clone();
    }
    let mut left = rows;
    let of = (0..requests).map(|r| {
        let (rest, by) = (requests - 1 - r, r / 2 % most.div_ceil(2));
        let wanted = if r % 2 == 0 { most - by } else { by + 1 };
        // Each request behind it has a row at the least and `most` at the most.
        let least = left.saturating_sub(rest * most).max(1);
        let n = wanted.clamp(least, most.min(left - rest));
        left -= n;
        (n, cells + 1)
    });
    let of = of.collect();
    paired(
        Step {
            running: true,
            ..spread(step.size, &[], of)
        },
        cells,
    )
}

/// The step for a plan of `size` of requests that have so many rows, and at the least so many
/// before them. Before them stand those of `fixed`, with so many before them and not more.
fn spread(size: (usize, usize), fixed: &[(usize, usize)], of: Vec<(usize, usize)>) -> Step {
    let rows = fixed.iter().chain(&of).map(|x| x.0).sum::<usize>();
    let (mut all, mut start) = (Vec::<(usize, usize)>::new(), 0);
    let mut seen: Vec<(usize, usize)> = vec![];
    for (r, (n, least)) in fixed.iter().copied().chain(of).enumerate() {
        // Each request before it rules out two spans of 19 numbers at the most, so one is found.
        // Ten rows apart: a kernel that reads another's length sees more than one key more or less.
        let fits = |b: &usize| {
            seen.iter().all(|(length, off)| {
                length.abs_diff(n + b) >= 10 && off.abs_diff(rows + b - start) >= 10
            })
        };
        let before = if r < fixed.len() {
            least
        } else {
            (least..).find(fits).unwrap_or(least)
        };
        seen.push((n + before, rows + before - start));
        all.push((n + before, before));
        start += n;
    }
    Step {
        size,
        running: false,
        requests: all,
    }
}

/// Whether two requests of `step` have one length, or one distance from the start of their rows in
/// the step to the start in the request.
#[must_use]
#[allow(dead_code, reason = "the tests of the steps ask it")]
pub fn alike(step: &Step) -> bool {
    let (mut start, mut seen) = (0, vec![]);
    for (all, before) in &step.requests {
        let off = step.rows() + before - start;
        if seen.iter().any(|(length, o)| length == all || *o == off) {
            return true;
        }
        seen.push((*all, off));
        start += all - before;
    }
    false
}

/// By what a request draws its token: temperature, top-k, top-p and min-p, all but the top-k by the
/// bits of an f32; and the two halves of its seed, the lower one first, where it names one.
pub type Draws = ([u32; 4], Option<[u32; 2]>);
/// The bits of the f32 1.0, the most that a top-p and a min-p may be.
const ONE: u32 = 0x3f80_0000;
/// A request with the least top-p that the session lets in: the bits 1, the least number above 0.
/// The most likely token alone is left, and a kernel that takes so small a number for 0 finds none.
/// The server's front end sends no top-p below 1e-19; the contract of a sampler goes down to this
/// one.
const LEAST_TOP_P: Draws = ([ONE, 0, 1, 0], Some([7, 1]));
/// One with the largest min-p, 1: only the tokens with the largest score are left, whatever its
/// temperature (2.0) and its top-k. Its top-p is the largest too, and it names no seed. So each of
/// the seven tokens by which a kernel draws has two values in a step of these two.
const MOST_MIN_P: Draws = ([0x4000_0000, 2, ONE, ONE], None);
/// One whose token hangs on its top-k: at temperature 4.0 nearly every token has some weight, and
/// it keeps the two most likely ones. In the two above no other row's top-k would show.
const OF_TWO: Draws = ([0x4080_0000, 2, ONE, 0], Some([9, 2]));

/// **By what request `r` of `step` draws its token**. `None`: greedy, as nearly all of them. A
/// sampler's contract bounds its top-p and its min-p, and a greedy request says nothing of either,
/// since the kernel looks at none then. So one request of each step has the least top-p and another
/// the largest min-p, all among the first of the step: those the check of the values judges with
/// the step's own numbers. A plan of one request has them in two of its further steps ([`beside`]),
/// and its full step is greedy. One that takes a running request alone has no step that begins, so
/// there the least top-p stays an open question. A request whose token hangs on its top-k is the
/// fourth of a step, and the second, behind a greedy one, in a step at the edge of a tile and in
/// one of two requests that does not fill its plan: a plan of two or three requests with more rows
/// has no other place for it. Where such a step is not taken, the plan's contracts have that as a
/// gap ([`left_out`]).
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in, and other tests of the steps too"
)]
pub fn draws_by(step: &Step, r: usize) -> Option<Draws> {
    let of: &[Option<Draws>] = match (step.requests.as_slice(), step.size.0) {
        ([(_, 0)], 1) => &[Some(LEAST_TOP_P)],
        ([(_, FOUR_TILES)], 1) => &[Some(MOST_MIN_P)],
        ([_], _) => &[],
        ([(_, TILE), ..], _) => &[None, Some(OF_TWO)],
        ([_, _], _) if (2, step.rows()) != step.size => &[None, Some(OF_TWO)],
        ([_, _], _) => &[Some(LEAST_TOP_P), Some(MOST_MIN_P)],
        _ => &[None, Some(LEAST_TOP_P), Some(MOST_MIN_P), Some(OF_TWO)],
    };
    of.get(r).copied().flatten()
}

/// **By what request `r` of another step of the plan draws its token**: at temperature 64.0 from
/// all tokens, by a seed of its own. A graph that kept the settings, the position or the seed of
/// the step it was captured in gives another token then. Were they as in the step itself, or
/// greedy, the one that is left would be the same under both, and the question of the graph would
/// stay open.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in, and other tests of the steps too"
)]
pub fn draws_elsewhere(r: usize) -> Draws {
    (
        [0x4280_0000, 0, ONE, 0],
        Some([u32::try_from(r).unwrap_or(0) + 11, 3]),
    )
}

/// **Where token 0 and the last token of the vocabulary stand in the requests of `step`**: the
/// number of the request, and the place of the token in it. A table of words is bounded by the two,
/// and no made up text has them. They are the last two rows of the step: the check of the values
/// judges those with the step's own numbers. A step of one row has one of them: the last token
/// where the request begins or has several tiles behind it, else token 0, so each plan of one row
/// has both, in its full step and in a further one ([`beside`]).
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in, and other tests of the steps too"
)]
pub fn ends_at(step: &Step) -> [Option<(usize, usize)>; 2] {
    let rows = step
        .requests
        .iter()
        .enumerate()
        .rev()
        .flat_map(|(r, (all, before))| (*before..*all).rev().map(move |p| (r, p)));
    match rows.take(2).collect::<Vec<_>>()[..] {
        [last, first] => [Some(first), Some(last)],
        [one] if matches!(one.1, 0 | FOUR_TILES) => [None, Some(one)],
        [one] => [Some(one), None],
        _ => [None, None],
    }
}

/// **How long the text is that a row reads where an attention's kernel does another thing**: the
/// last position of a tile of 16 or 32 or of all tiles of 16, 32 or 64 parts, and the first one
/// behind it, where the last part with work has a position alone; the first rows behind a window of
/// 1,024 and of 512; and one position behind each power of two up to half of the longest text.
/// Every other step has texts of a few pages, or the longest one.
#[allow(
    dead_code,
    reason = "tests/qualify_decide takes this file in without them"
)]
pub const LENGTHS: [usize; 19] = [
    16, 17, 32, 33, 256, 257, 512, 513, 640, 1_024, 1_025, 1_040, 2_048, 2_049, 4_097, 8_193,
    16_385, 32_769, 65_537,
];

/// How many rows a request takes in that ends at one of [`LENGTHS`], where the plan leaves it free
/// and has so many rows over: one of 31 requests and 32 rows has not, and there it takes in one.
const FEW_ROWS: usize = 8;

/// **The steps for a plan of `size` in which some request ends at each of [`LENGTHS`]**, and the
/// lengths at which none does: those over the `most` rows of a request, and those with which a step
/// takes more than `pages` pages of `cells` rows.
///
/// It has to end there: the numbers that show a key too few or too many are made for a request's
/// last row, and in the rows before it that key has no weight of its own. Of the numbers that a
/// step brings itself a kernel that is one position short was seen in 12 of 20 cases alone.
///
/// A plan of many requests has all lengths in one step. The requests that end at a length take in
/// few rows, and the last one what is left. A request alone takes in all rows of its plan, so it
/// cannot end before them: those lengths are read by the rows of the full step, and no step here is
/// for them. Requests over draft tokens keep the rows that they have in the full step.
///
/// `lengths`: [`LENGTHS`], or the ones that the command names in their place.
///
/// `last`: the last request takes in so many rows at the least, one where nothing asks for more. In
/// a plan whose rows read a picture they are the picture's, which one request has whole.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in, and other tests of the steps too"
)]
pub fn by_lengths(
    size: (usize, usize),
    running: bool,
    cells: usize,
    (most, pages): (usize, usize),
    last: usize,
    lengths: &[usize],
) -> (Vec<Step>, Vec<usize>) {
    let full = full_of(size, running, 0, cells);
    let of: Vec<usize> = full
        .requests
        .iter()
        .map(|(all, before)| all - before)
        .collect();
    let (requests, rows) = size;
    let free = !running && requests > 1 && rows > requests;
    let need = |all: usize| all.div_ceil(cells);
    let few = if FEW_ROWS + requests + last <= rows + 2 {
        FEW_ROWS
    } else {
        1
    };
    // How many rows the request at place `r` takes in where it ends at `l`.
    let takes = |r: usize, l: usize| if free { few.min(l - 1) } else { of[r] };
    let mut left: Vec<usize> = lengths
        .iter()
        .copied()
        .filter(|l| requests > 1 || *l > rows)
        .collect();
    let mut steps = vec![];
    loop {
        let (mut taken, mut had, before) = (vec![], 0, left.len());
        // The last request takes in what the others leave, and no length is for it.
        let ends = if free { requests - 1 } else { requests };
        let mut room = pages.saturating_sub(need(rows + cells) + 3 * requests);
        for r in 0..ends {
            let fits = |l: &usize| {
                let n = takes(r, *l);
                *l <= most
                    && *l > n
                    && need(*l) <= room
                    && (!free || had + n + (requests - r - 2) + last <= rows)
            };
            let Some(k) = left.iter().position(fits) else {
                break;
            };
            let l = left.remove(k);
            room -= need(l);
            had += takes(r, l);
            taken.push((l, l - takes(r, l)));
        }
        if left.len() == before {
            return (steps, left);
        }
        // The others go on behind a page or two or three.
        for (r, own) in of.iter().enumerate().skip(taken.len()) {
            let n = match (free, r + 1 == requests) {
                (false, _) => *own,
                (true, false) => 1,
                (true, true) => rows - had,
            };
            had += n;
            let on = (r % 3 + 1) * cells;
            taken.push((on + n, on));
        }
        steps.push(Step {
            size,
            running,
            requests: taken,
        });
    }
}

/// **Another step for the plan of `step`**, on as many pages: every request has the length of the
/// one before it, and the first that of the last. So the tables name other rows, and no table is
/// made up. A request alone gives up its last row and begins later; one whose whole text is one
/// token has a token before it instead. `None`: a request alone that has nothing before the other
/// step's row.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn other(step: &Step) -> Option<Step> {
    let mut requests = step.requests.clone();
    match requests.as_mut_slice() {
        // The other length of a prompt of one token: it lies on the same page.
        [only @ (1, 0)] => *only = (2, 1),
        [(all, before)] => {
            let short = *all - 1;
            *before = if *before > 0 { *before - 1 } else { short / 2 };
            *all = short;
            (*all > *before && *before > 0).then_some(())?;
        }
        _ => requests.rotate_right(1),
    }
    Some(Step { requests, ..*step })
}

/// **The further steps for the plan of `step`, beside [`other`]**, on as many pages: they ask of
/// the attention that a graph kept one table and let the rest go. A graph holds a pointer for each
/// table, so one can stay old alone. Under [`other`] the old lengths and the new starts are no
/// batch, and are not run. In the first of these each request has the rows of `step` and another
/// length; in the second it has the length and other rows, so the starts alone differ from those of
/// `step`. None where each request has one row, or one is alone: every step of as many rows has the
/// same starts there, and [`fewer`] asks of them.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn others(step: &Step, cells: usize) -> Vec<Step> {
    if step.requests.len() == 1 || step.rows() == step.requests.len() {
        return vec![];
    }
    // As far as its last page goes, up or down.
    let another = |(all, before): &(usize, usize)| {
        let (up, down) = (
            all.next_multiple_of(cells) - all,
            (*before).min((all - 1) % cells),
        );
        if up >= down {
            (all + up, before + up)
        } else {
            (all - down, before - down)
        }
    };
    let lengths = step.requests.iter().map(another).collect();
    let mut rows = step.requests.clone();
    // The first request with several rows takes in fewer, and the last one with rows before it as
    // many more: the rows of all between them start elsewhere.
    let from = rows.iter().position(|(all, before)| all - before > 1);
    let to = (0..rows.len())
        .rev()
        .find(|r| Some(*r) != from && rows[*r].1 > 0);
    if let (Some(from), Some(to)) = (from, to) {
        let n = rows[to].1.min(rows[from].0 - rows[from].1 - 1);
        rows[from].1 += n;
        rows[to].1 -= n;
    }
    let all = [lengths, rows].map(|requests| Step { requests, ..*step });
    all.into_iter().filter(|s| s != step).collect()
}

/// **A step for the plan of `step` that does not fill it**: about three quarters of its requests,
/// and of its rows. A plan is taken by any step that it is large enough for, so its last rows and
/// requests may be nobody's: a kernel that goes over all of them, by the size that a graph was
/// captured at or by the plan's largest, reads or writes there. `None` where the plan takes no
/// smaller step of several rows. No request is alone that was not alone before, so each check has
/// its question. Of its requests the first has one row: so the row that a request gives its token
/// by is the step's row 0 once, the least that a kernel which picks rows can be given.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn part(step: &Step, cells: usize) -> Option<Step> {
    let (requests, rows) = (step.requests.len(), step.rows());
    let some = |n: usize, least: usize| (n - n.div_ceil(4)).max(least.min(n));
    let fewer = some(requests, 2);
    let less = if rows == requests {
        fewer
    } else {
        some(rows, fewer)
    };
    ((fewer, less) != (requests, rows)).then(|| Step {
        size: step.size,
        ..with_one((fewer, less), step.running, 0, cells, 0)
    })
}

/// **A step for the plan of `step` with fewer requests, or with fewer rows of its only one**:
/// [`part`], and of a plan of two requests the first alone. `None` of a plan for one row.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn fewer(step: &Step, cells: usize) -> Option<Step> {
    if step.requests.len() != 2 {
        return part(step, cells);
    }
    Some(Step {
        requests: vec![(cells + 2, cells + 1)],
        ..*step
    })
}

/// **The step of the fewest rows of two requests, for a plan for more rows than requests**: one row
/// of a request that goes on and four of one that begins, so that two rows beside each other give
/// results of one form and a wrong one can be laid by hand (`watched.rs`); with two rows the first
/// gave another form than the last. The server gives the smallest such plan any prompt, so nearly
/// all its rows may be nobody's, and [`part`] leaves a quarter of them empty and no more. A kernel
/// that takes another way there, or lets one row into another where a block is nearly empty, is not
/// seen in either. `None` where each request has one row: the server has a plan for nearly each
/// count of those, and the smaller step is near the least that comes to it.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn fewest(step: &Step, cells: usize) -> Option<Step> {
    let (requests, rows) = step.size;
    let least = part(step, cells).filter(|p| requests > 1 && rows > requests && p.rows() > 5)?;
    Some(Step {
        size: least.size,
        ..with_one((2, 5), step.running, 0, cells, 0)
    })
}

/// The tokens before the step of a long text in [`between`]: DeepSeek-V4's index leaves an entry
/// out from 2,052 on, and a row that reads all of them shows no wrong score.
const LONG_TEXT: usize = 2_560;
/// The fewest rows of a step of [`between`], and the rows of a block of FlashInfer's gated delta
/// rule ([`last_place`]).
const FEW: usize = 64;

/// The texts of a step of [`between`], a long one by `true`: a short one in front of a long one,
/// between two, two in a row, and behind the last.
const MAX_REQUEST_TOKENS: [bool; 8] = [false, true, false, true, false, false, true, false];

/// **A step whose short texts stand between long ones** ([`MAX_REQUEST_TOKENS`]); of a plan of
/// fewer requests one between two. A kernel that shares the rows of a step out over its blocks may
/// step over a row that has nothing to read there, as a text of some tokens has in a table that
/// only later tokens fill. If it has fetched that row's input by then, the row behind it is worked
/// out with another request's. So a neighbour is told only where such a row stands behind one with
/// entries and in front of one that has more than all of its entries. `None` for a plan of running
/// requests or of one row each: it has too few rows for a block to go on from one text to the next.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn between(step: &Step, cells: usize) -> Option<Step> {
    let (requests, rows) = step.size;
    if step.running || requests < 3 || requests == rows || rows < FEW {
        return None;
    }
    let texts = if requests < MAX_REQUEST_TOKENS.len() {
        &MAX_REQUEST_TOKENS[1..4]
    } else {
        &MAX_REQUEST_TOKENS[..]
    };
    // Of the short ones the first has a row and the next a dozen, by turns.
    let short = |r: usize| {
        if texts[..r].iter().filter(|long| !**long).count() % 2 == 0 {
            1
        } else {
            12
        }
    };
    let taken: usize = (0..texts.len()).filter(|r| !texts[*r]).map(short).sum();
    let (left, long) = (rows - taken, texts.iter().filter(|long| **long).count());
    // The first long one gives a sixteenth of them to the last, which has what does not divide too.
    // With as many for each the short ones stand at a half or a third of the step, and there a
    // block's share begins.
    let (first, last) = (
        texts.iter().position(|long| *long),
        texts.iter().rposition(|long| *long),
    );
    let rows_of = |r: usize| match Some(r) {
        r if r == first => left / long - left / 16,
        r if r == last => left - left / long * (long - 1) + left / 16,
        _ => left / long,
    };
    let of = |(r, long): (usize, &bool)| {
        if *long {
            (rows_of(r), LONG_TEXT)
        } else {
            (short(r), 0)
        }
    };
    Some(paired(
        spread(step.size, &[], texts.iter().enumerate().map(of).collect()),
        cells,
    ))
}

/// **A step in which the last request of the plan has nearly all rows, and the plan more than the
/// step**: every place of a request is taken, those before the last by a row each, and an eighth of
/// the plan's rows is nobody's. [`part`] leaves places of requests empty, and [`between`] no rows.
/// A kernel that knows the end of the last piece by its place may take the plan's rows for the
/// step's there: FlashInfer's gated delta rule in chunks stores its last block of 64 rows whole
/// where the last chunk has the last place, so rows behind the step's. The last request's rows are
/// no multiple of 64. `None` where a plan has too few rows for that.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn last_place(step: &Step, cells: usize) -> Option<Step> {
    let (requests, rows) = step.size;
    if step.running || requests < 3 || requests == rows {
        return None;
    }
    let long = (rows - rows / 8)
        .checked_sub(requests - 1)
        .filter(|n| *n > FEW)?;
    let long = long - usize::from(long % FEW == 0);
    let of = (0..requests - 1)
        .map(|r| (1, (r * 7 % 37 + 5) * cells / 16))
        .chain([(long, cells + 1)]);
    Some(paired(spread(step.size, &[], of.collect()), cells))
}

/// The keys that an H100's attention reads as one tile.
const TILE: usize = 128;
/// The rows before the one step of a plan of one request that has several tiles before it.
const FOUR_TILES: usize = 2 * TILE + 80;

/// **The further steps for the plan of `step`**, its full one ([`steps`]), each for a way through a
/// kernel that the full one does not take:
/// - one that does not fill the plan ([`part`]), and one that leaves it nearly empty ([`fewest`]);
/// - of a plan for prompts of three requests or more, one whose short texts stand between long ones
///   ([`between`]);
/// - of the same, one whose last request has nearly all rows and does not fill the plan
///   ([`last_place`]);
/// - of a plan of two requests, one that has a request alone, so that the other place is empty: a
///   kernel goes over it, and its tables hold there what a missing request has;
/// - of a plan of one request, one that begins: the kernel of a prompt reads no kept row then, and
///   its rows are all that the request has. A prompt of one token is such a step of a plan of one
///   row;
/// - of the same, one with 336 rows before it: an H100's attention takes them as four tiles at
///   once, single ones and a cut one, and each has much of the weight. An MI210's split attention
///   for one row lays them over several segments: over one alone the largest score of a segment
///   decides nothing;
/// - of a plan with as many rows as requests, one whose first two requests read 129 keys and 128,
///   so an edge between two tiles lies between them. Each has one row: the attention of such a plan
///   takes no second one of a request, on an MI210 and on an H100.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn beside(step: &Step, cells: usize) -> Vec<Step> {
    let (requests, rows) = step.size;
    let one = |before: usize| Step {
        requests: vec![(before + rows, before)],
        ..*step
    };
    let begins = (requests == 1 && !step.running).then(|| one(0));
    let tiles = (requests == 1).then(|| one(FOUR_TILES));
    let least = |r: usize| (1, (r * 7 % 37 + 5) * cells / 16);
    let edge = (requests == rows && rows > 1).then(|| Step {
        running: step.running,
        ..spread(
            step.size,
            &[(1, TILE), (1, TILE - 1)],
            (2..requests).map(least).collect(),
        )
    });
    // Without it a plan of two requests has no step with an empty place: the smaller ones of a plan
    // leave two.
    let alone = fewer(step, cells).filter(|_| requests == 2);
    [
        part(step, cells),
        fewest(step, cells),
        between(step, cells),
        last_place(step, cells),
        begins,
        tiles,
        edge,
        alone,
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// **The step for the plan of `size` whose requests go on from states that stay**, for a model with
/// states: the state of each before the step is kept for others, as the server keeps that after a
/// page for a chat's next turn, so the step reads one unit of the store and writes another. Each
/// has whole pages before it, and no two as many. A plan for prompts of several requests gets two:
/// where the plan's kernels can leave a state on the way both do, if there are rows for it, a page
/// and one more for each, else the first alone.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn aside(size: (usize, usize), running: bool, cells: usize) -> Step {
    let (requests, rows) = size;
    let of = if requests == rows {
        vec![1; requests]
    } else if requests == 1 {
        vec![rows]
    } else if rows > 2 * (cells + 2) {
        vec![rows / 2 + 1, rows - rows / 2 - 1]
    } else {
        vec![rows - 1, 1]
    };
    let requests = of
        .into_iter()
        .enumerate()
        .map(|(r, n)| ((r + 1) * cells + n, (r + 1) * cells))
        .collect();
    Step {
        size,
        running,
        requests,
    }
}

/// **The steps in which a request is on the first unit of the store of states, 1, and one on the
/// last**, for the plan of `size`: each with the units that its requests get, in their order. One
/// step where the plan takes two requests, else two. A request has a page before it, so it reads
/// the state in its unit and writes it, and takes one row more.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn on_units(
    size: (usize, usize),
    running: bool,
    cells: usize,
    last: u64,
) -> Vec<(Step, Vec<u64>)> {
    let step = |n: usize| {
        let requests = (0..n)
            .map(|r| ((r + 1) * cells + 1, (r + 1) * cells))
            .collect();
        Step {
            size,
            running,
            requests,
        }
    };
    if size.0 > 1 {
        vec![(step(2), vec![1, last])]
    } else {
        vec![(step(1), vec![1]), (step(1), vec![last])]
    }
}

/// Why the step `part`, one of [`beside`], is not taken: the command leaves it out (`asked` is
/// false), a pool of `pages` pages of `cells` rows has too few, or the server takes `most` rows of
/// a request and not more. The contracts of the plan have that as a gap.
#[must_use]
#[allow(
    dead_code,
    reason = "tests/qualify_covers.rs takes this file in for the full steps alone"
)]
pub fn left_out(
    part: &Step,
    asked: bool,
    pages: usize,
    cells: usize,
    most: usize,
) -> Option<&'static str> {
    match (asked, part.pages(cells) > pages) {
        (false, _) => Some("a further step of the plan was left out by --steps"),
        (true, true) => Some("a further step of the plan found too few pages"),
        (true, false) if part.requests.iter().any(|r| r.0 > most) => {
            Some("a further step of the plan has a longer request than the server takes")
        }
        (true, false) => None,
    }
}

/// The rows of one request in a wide step of a model with states: a kernel that hands a state on
/// from one block of 64 rows to the next is asked for that.
const LONG: usize = 96;

/// The full step for each size of `sizes`, each once, the small ones first; `recurrent_states` says
/// whether the model keeps states. [`beside`] has the others. Beside a size stands whether its plan
/// takes tokens of a prompt: one that does not gets running requests alone.
#[must_use]
pub fn steps_of(
    sizes: &[((usize, usize), bool)],
    recurrent_states: bool,
    cells: usize,
) -> Vec<Step> {
    let mut all = sizes.to_vec();
    all.sort_unstable_by_key(|((requests, rows), prompts)| (*rows, *requests, *prompts));
    all.dedup();
    let long = if recurrent_states { LONG } else { 0 };
    all.into_iter()
        .map(|(size, prompts)| full_of(size, !prompts, long, cells))
        .collect()
}

/// The same for plans that all take prompts.
#[must_use]
#[allow(dead_code, reason = "the tests of the steps ask it")]
pub fn steps(sizes: &[(usize, usize)], recurrent_states: bool, cells: usize) -> Vec<Step> {
    steps_of(
        &sizes.iter().map(|size| (*size, true)).collect::<Vec<_>>(),
        recurrent_states,
        cells,
    )
}
