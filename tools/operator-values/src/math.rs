//! One function an operator, or a step of one, written from the operators' meanings (the crates of `std/ops`). A list of rows is what a node reads of earlier steps, oldest first.

/// Numbers in a row.
pub type WideNumbers = Vec<f64>;

/// The sum of the products, number by number.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    // Eight sums side by side, which the compiler can keep in one register.
    let mut lanes = [0.0; 8];
    let (whole, rest) = (a.chunks_exact(8), a.chunks_exact(8).remainder());
    for (x, y) in whole.zip(b.chunks_exact(8)) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    let tail: f64 = rest
        .iter()
        .zip(&b[b.len() - rest.len()..])
        .map(|(x, y)| x * y)
        .sum();
    lanes.iter().sum::<f64>() + tail
}

/// `w`, rows of `x.len()`, times `x`.
pub fn linear(w: &[f64], x: &[f64]) -> WideNumbers {
    w.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}

/// `1 / (1 + exp(-x))`.
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `x` times its sigmoid.
pub fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

/// The exponentials over their sum, computed from the largest number down.
pub fn softmax(z: &[f64]) -> WideNumbers {
    let top = z.iter().copied().fold(f64::MIN, f64::max);
    let e: WideNumbers = z.iter().map(|x| (x - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|x| x / sum).collect()
}

fn mean_square(x: &[f64]) -> f64 {
    dot(x, x) / x.len() as f64
}

/// `coral/rms-norm`, one row.
pub fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> WideNumbers {
    let r = (mean_square(x) + eps).sqrt();
    x.iter().zip(w).map(|(v, s)| v / r * s).collect()
}

/// `coral/rms-scale`: each row of `width` over the root of the mean of its squares.
pub fn rms_scale(x: &[f64], width: usize, eps: f64) -> WideNumbers {
    let row = |r: &[f64]| {
        let n = (mean_square(r) + eps).sqrt();
        r.iter().map(|v| v / n).collect::<WideNumbers>()
    };
    x.chunks_exact(width).flat_map(row).collect()
}

/// The numbers from which the weights of the mixing are made: `F.linear(x, fn) * rsqrt`.
fn mixes(x: &[f64], f: &[f64], eps: f64) -> WideNumbers {
    let r = (mean_square(x) + eps).sqrt();
    linear(f, x).iter().map(|m| m / r).collect()
}

/// `coral/hyper-weights`: a weight a copy on the way in, one on the way out, and the balanced matrix, row by row.
pub fn hyper_weights(
    [x, f, scale, base]: [&[f64]; 4],
    copies: usize,
    rounds: usize,
    eps: f64,
    mix_eps: f64,
) -> WideNumbers {
    let (m, k) = (mixes(x, f, eps), copies);
    let z = |i: usize| m[i] * scale[(i / k).min(2)] + base[i];
    let on_the_way_in = (0..k).map(|i| sigmoid(z(i)) + mix_eps);
    let out = (k..2 * k).map(|i| 2.0 * sigmoid(z(i)));
    let start = |j: usize| softmax(&(0..k).map(|i| z((2 + j) * k + i)).collect::<WideNumbers>());
    let mut a: WideNumbers = (0..k).flat_map(start).map(|x| x + mix_eps).collect();
    let columns = |a: &mut WideNumbers| {
        for j in 0..k {
            let sum: f64 = (0..k).map(|i| a[i * k + j]).sum();
            (0..k).for_each(|i| a[i * k + j] /= sum + mix_eps);
        }
    };
    columns(&mut a);
    for _ in 1..rounds {
        for row in a.chunks_exact_mut(k) {
            let sum: f64 = row.iter().sum();
            row.iter_mut().for_each(|x| *x /= sum + mix_eps);
        }
        columns(&mut a);
    }
    on_the_way_in.chain(out).chain(a).collect()
}

/// `coral/hyper-last`.
pub fn hyper_last([x, f, scale, base]: [&[f64]; 4], eps: f64, mix_eps: f64) -> WideNumbers {
    mixes(x, f, eps)
        .iter()
        .zip(base)
        .map(|(m, b)| sigmoid(m * scale[0] + b) + mix_eps)
        .collect()
}

/// `coral/hyper-in`: the copies times a weight each, added.
pub fn hyper_in(copies: &[f64], weights: &[f64], width: usize) -> WideNumbers {
    let of = |e: usize| {
        copies
            .chunks_exact(width)
            .zip(weights)
            .map(|(c, w)| w * c[e])
            .sum()
    };
    (0..width).map(of).collect()
}

/// `coral/hyper-out`: new copy `j` is `x` times its weight, and old copy `i` times entry `(i, j)` of the matrix, over all `i`.
pub fn hyper_out(x: &[f64], old: &[f64], out: &[f64], matrix: &[f64]) -> WideNumbers {
    let (width, copies) = (x.len(), out.len());
    let of = |j: usize, e: usize| {
        out[j] * x[e]
            + (0..copies)
                .map(|i| matrix[i * copies + j] * old[i * width + e])
                .sum::<f64>()
    };
    (0..copies)
        .flat_map(|j| (0..width).map(move |e| (j, e)))
        .map(|(j, e)| of(j, e))
        .collect()
}

/// The nearest number of a format with `man` bits of fraction, whose least step is `2^low`, and of two that are as near the even one; at most `top`.
pub fn nearest(x: f64, man: i32, low: i32, top: f64) -> f64 {
    let a = x.abs();
    if a == 0.0 {
        return 0.0;
    }
    // The exponent of the power of two at or below `a`: exact, as `log2` need not be.
    let exponent = ((a.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let step = 2f64.powi((exponent - man).max(low));
    ((a / step).round_ties_even() * step).min(top).copysign(x)
}

/// `coral/mx-codes` and `coral/mx-scales`: each group of `group` numbers in FP8 (E4M3, `bits` 8) or FP4 (E2M1, `bits` 4), and its scale, the least power of two
/// that brings its largest number within the format, and no lower one than `2^-least`.
pub fn mx_parts(x: &[f64], group: usize, bits: u64, least: u64) -> [WideNumbers; 2] {
    let (man, low, top) = if bits == 8 {
        (3, -9, 448.0)
    } else {
        (1, -1, 6.0)
    };
    let scale = |g: &[f64]| {
        let largest = g.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        let mut scale = 2f64.powi(-(least as i32));
        while scale * top < largest {
            scale *= 2.0;
        }
        scale
    };
    let scales: WideNumbers = x.chunks_exact(group).map(scale).collect();
    let codes = x
        .iter()
        .enumerate()
        .map(|(i, x)| nearest(x / scales[i / group], man, low, top))
        .collect();
    [codes, scales]
}

/// `coral/quant-mx`: the product of both.
pub fn quant_mx(x: &[f64], group: usize, bits: u64, least: u64) -> WideNumbers {
    let [codes, scales] = mx_parts(x, group, bits, least);
    codes
        .iter()
        .enumerate()
        .map(|(i, code)| code * scales[i / group])
        .collect()
}

/// A kept row from its three parts: numbers of a small format times their scales, one for `group` of them, then the numbers that have none.
pub fn joined(codes: &[f64], scales: &[f64], turned: &[f64], group: usize) -> WideNumbers {
    codes
        .iter()
        .enumerate()
        .map(|(i, code)| code * scales[i / group])
        .chain(turned.iter().copied())
        .collect()
}

/// `coral/lookup-back`: the row of `width` numbers `back` places before `position`, the first of the table where there is none, and the last after its end.
pub fn lookup_back(position: f64, table: &[f64], width: usize, back: usize) -> WideNumbers {
    let row = (position as usize)
        .saturating_sub(back)
        .min(table.len() / width - 1);
    table[row * width..][..width].to_vec()
}

/// `coral/rotate-pairs` with `way` 1, `coral/unrotate-pairs` with -1: elements `2 i` and `2 i + 1` of each head of `dim` are turned by angle `i`.
pub fn rotate_pairs(x: &[f64], dim: usize, cos: &[f64], sin: &[f64], way: f64) -> WideNumbers {
    let turned = |(e, x): (usize, &f64), head: &[f64]| {
        let other = if e % 2 == 0 {
            -head[e + 1]
        } else {
            head[e - 1]
        };
        x * cos[e / 2] + way * other * sin[e / 2]
    };
    x.chunks_exact(dim)
        .flat_map(|h| {
            h.iter()
                .enumerate()
                .map(|x| turned(x, h))
                .collect::<WideNumbers>()
        })
        .collect()
}

/// `coral/hadamard`: number `i` of a row is the sum of its numbers `j`, less where `i` and `j` share an odd number of bits, over the root of the size.
pub fn hadamard(x: &[f64], width: usize) -> WideNumbers {
    let root = (width as f64).sqrt();
    let row = |r: &[f64]| -> WideNumbers {
        let mut y = r.to_vec();
        // The butterflies: at each distance the sum and the difference of two numbers.
        let mut far = 1;
        while far < width {
            for two in y.chunks_exact_mut(2 * far) {
                let (a, b) = two.split_at_mut(far);
                a.iter_mut()
                    .zip(b)
                    .for_each(|(a, b)| (*a, *b) = (*a + *b, *a - *b));
            }
            far *= 2;
        }
        y.iter().map(|x| x / root).collect()
    };
    x.chunks_exact(width).flat_map(row).collect()
}

/// `coral/lookup-in-block`: the row of `width` numbers of the position's place in its block of `block`.
pub fn lookup_in_block(position: f64, table: &[f64], block: usize, width: usize) -> WideNumbers {
    table[position as usize % block * width..][..width].to_vec()
}

/// `coral/block-entry`: from the last `(1 + before) block` rows of values and of gates, oldest first. Number `e` is the mean of its column over the places, weighted by the
/// softmax of the column's gates. With `before`, the first `width` columns are of the block before and the others of the block itself. A place before the first word is not there.
pub fn block_entry(
    rows: &[&[f64]],
    gates: &[&[f64]],
    block: usize,
    before: usize,
    width: usize,
) -> WideNumbers {
    assert_eq!(rows.len(), gates.len());
    let count = rows.len().min((1 + before) * block);
    let (rows, gates) = (&rows[rows.len() - count..], &gates[gates.len() - count..]);
    let missing = (1 + before) * block - count;
    let number = |e: usize| {
        let column = |m: usize| (m + missing) / block * width + e;
        let share = softmax(
            &(0..count)
                .map(|m| gates[m][column(m)])
                .collect::<WideNumbers>(),
        );
        (0..count).map(|m| share[m] * rows[m][column(m)]).sum()
    };
    (0..width).map(number).collect()
}

/// The numbers of the `k` largest scores, the first of equal ones first.
pub fn largest(s: &[f64], k: usize) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..s.len()).collect();
    ids.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    ids.truncate(k);
    ids
}

/// The score of each entry for the queries: the sum over the heads of what is positive of the query times the entry, times the head's weight, over the root of the query's length.
pub fn block_scores(query: &[f64], weights: &[f64], entries: &[&[f64]]) -> WideNumbers {
    let (width, root) = (query.len() / weights.len(), (query.len() as f64).sqrt());
    let score = |entry: &&[f64]| -> f64 {
        query
            .chunks_exact(width)
            .zip(weights)
            .map(|(q, w)| dot(q, entry).max(0.0) * (w / root))
            .sum()
    };
    entries.iter().map(score).collect()
}

/// `coral/block-choice`: the numbers of the `chosen` best entries, the lower of equal ones first, and -1 for each that is not there.
pub fn block_choice(
    query: &[f64],
    weights: &[f64],
    entries: &[&[f64]],
    chosen: usize,
) -> WideNumbers {
    let mut ids: WideNumbers = largest(&block_scores(query, weights, entries), chosen)
        .iter()
        .map(|j| *j as f64)
        .collect();
    ids.resize(chosen, -1.0);
    ids
}

/// `coral/block-choice-part`: of the entries `j` with `(j / each) % parts == part` the numbers of the `chosen` best, the lower of equal ones first, and -1 for each that is not there; then the score of
/// each, and 0 where there is none.
pub fn block_choice_part(
    query: &[f64],
    weights: &[f64],
    entries: &[&[f64]],
    chosen: usize,
    [each, parts, part]: [usize; 3],
) -> WideNumbers {
    let scores = block_scores(query, weights, entries);
    let own: Vec<usize> = (0..entries.len())
        .filter(|j| j / each % parts == part)
        .collect();
    let taken = largest(
        &own.iter().map(|j| scores[*j]).collect::<WideNumbers>(),
        chosen,
    );
    let mut told = vec![-1.0; chosen];
    told.resize(2 * chosen, 0.0);
    for (at, i) in taken.into_iter().enumerate() {
        (told[at], told[chosen + at]) = (own[i] as f64, scores[own[i]]);
    }
    told
}

/// `coral/choice-of-parts`: of the numbers that the parts tell, each `chosen` numbers and then their scores, those of the `chosen` best scores, and -1 for each that is not there. A place is one of all parts' numbers, one part behind another: of equal
/// scores the lower place is taken, and the result has the numbers in the order of their places. With the parts of one text it is a `coral/block-choice` of the whole.
pub fn choice_of_parts(told: &[&[f64]], chosen: usize) -> WideNumbers {
    let places: Vec<(f64, f64)> = told
        .iter()
        .flat_map(|part| part[..chosen].iter().zip(&part[chosen..]))
        .map(|(j, s)| (*j, *s + 0.0))
        .collect();
    let mut taken: Vec<usize> = (0..places.len()).filter(|c| places[*c].0 >= 0.0).collect();
    taken.sort_by(|a, b| places[*b].1.total_cmp(&places[*a].1).then(a.cmp(b)));
    taken.truncate(chosen);
    taken.sort_unstable();
    let mut ids: WideNumbers = taken.into_iter().map(|c| places[c].0).collect();
    ids.resize(chosen, -1.0);
    ids
}

/// `coral/block-scores`: the scores of the entries of part `part`, without the root that is the same for all, 0 at the places behind them.
pub fn block_scores_part(
    query: &[f64],
    weights: &[f64],
    entries: &[&[f64]],
    places: usize,
    [run, parts, part]: [usize; 3],
) -> Option<WideNumbers> {
    let width = query.len() / weights.len();
    let score = |e: &[f64]| {
        let heads = query.chunks_exact(width).zip(weights);
        heads.map(|(q, w)| dot(q, e).max(0.0) * w).sum::<f64>()
    };
    let own = (0..entries.len()).filter(|j| j / run % parts == part);
    let mut told: WideNumbers = own.map(|j| score(entries[j])).collect();
    if told.len() > places {
        return None;
    }
    told.resize(places, 0.0);
    Some(told)
}

/// `coral/entries-of-part`: how many of `count` entries belong to part `part`.
pub fn entries_of_part(
    count: usize,
    places: usize,
    [run, parts, part]: [usize; 3],
) -> Option<WideNumbers> {
    let own = (0..count).filter(|j| j / run % parts == part).count();
    (own <= places).then(|| vec![own as f64])
}

/// `coral/choice-by-scores`: of lists that are each a part's scores and last their count, a truth for each entry of the text, 32 in a whole number, for the `chosen` entries with the best scores of all parts; of equal scores the lower part's, then the lower place's.
pub fn choice_by_scores(told: &[&[f64]], chosen: usize, run: usize) -> WideNumbers {
    let places = told[0].len() - 1;
    let mut cells: Vec<(f64, usize, usize)> = vec![];
    for (p, part) in told.iter().enumerate() {
        cells.extend((0..part[places] as usize).map(|j| (part[j] + 0.0, p, j)));
    }
    cells.sort_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    let mut truths = vec![0u32; told.len() * places / 32];
    for (_, p, j) in cells.into_iter().take(chosen) {
        let entry = (j / run * told.len() + p) * run + j % run;
        truths[entry / 32] |= 1 << (entry % 32);
    }
    truths.into_iter().map(f64::from).collect()
}

/// The numbers of the entries that such truths take, of `count` entries.
pub fn taken_by(truths: &[f64], count: usize) -> WideNumbers {
    let taken = |j: &usize| truths[j / 32] as u32 >> (j % 32) & 1 == 1;
    (0..count).filter(taken).map(|j| j as f64).collect()
}

/// The rows that attention reads: the last `window` of `rows`, then the entries, one a closed block, all of them or those that the first places of `choice` name, as many as there are entries.
pub fn read_rows<'a>(
    rows: &[&'a [f64]],
    window: usize,
    entries: &[&'a [f64]],
    choice: Option<&[f64]>,
) -> Vec<&'a [f64]> {
    let mut read = rows[rows.len().saturating_sub(window)..].to_vec();
    match choice {
        Some(ids) => {
            let first = ids.iter().take(entries.len());
            read.extend(first.filter(|j| **j >= 0.0).map(|j| entries[*j as usize]));
        }
        None => read.extend(entries),
    }
    read
}

/// The share that each head gives to each of the rows that it reads, and at the end the one of its sink.
pub fn attention_shares([query, sink]: [&[f64]; 2], read: &[&[f64]]) -> Vec<WideNumbers> {
    let width = query.len() / sink.len();
    let root = (width as f64).sqrt();
    let of = |(q, sink): (&[f64], &f64)| {
        let scores: WideNumbers = read
            .iter()
            .map(|r| dot(q, r) / root)
            .chain([*sink])
            .collect();
        softmax(&scores)
    };
    query.chunks_exact(width).zip(sink).map(of).collect()
}

/// `coral/attend-blocks`: each head's mean of the rows that it reads, which are their own keys. The sink takes a share and gives nothing.
pub fn attend(query_and_sink: [&[f64]; 2], read: &[&[f64]]) -> WideNumbers {
    let (heads, shares) = (
        query_and_sink[1].len(),
        attention_shares(query_and_sink, read),
    );
    let mut out = vec![0.0; query_and_sink[0].len()];
    let width = out.len() / heads;
    for (out, shares) in out.chunks_exact_mut(width).zip(&shares) {
        for (share, row) in shares.iter().zip(read) {
            out.iter_mut()
                .zip(row.iter())
                .for_each(|(o, x)| *o += share * x);
        }
    }
    out
}

/// `coral/grouped-matmul`: part `g` of `x` times rows `g out .. (g + 1) out` of `w`.
pub fn grouped_matmul(x: &[f64], w: &[f64], groups: usize) -> WideNumbers {
    let (inn, one) = (x.len() / groups, w.len() / groups);
    x.chunks_exact(inn)
        .zip(w.chunks_exact(one))
        .flat_map(|(x, w)| linear(w, x))
        .collect()
}

/// The router's score of each expert: the root of the softplus.
pub fn root_softplus(x: &[f64]) -> WideNumbers {
    // `ln(1 + exp(x))`, without the loss of a large or a small `x`.
    x.iter()
        .map(|x| (x.max(0.0) + (-x.abs()).exp().ln_1p()).sqrt())
        .collect()
}

/// `coral/routed-choice`: the numbers of the `chosen` best by the score and the bias, the lower of equal ones first.
pub fn routed_choice(logits: &[f64], bias: &[f64], chosen: usize) -> WideNumbers {
    let ranked: WideNumbers = root_softplus(logits)
        .iter()
        .zip(bias)
        .map(|(s, b)| s + b)
        .collect();
    largest(&ranked, chosen).iter().map(|e| *e as f64).collect()
}

/// `coral/routed-weights`: the scores that `ids` name over their sum, times a factor. The bias of the choice is in none.
pub fn routed_weights(logits: &[f64], ids: &[f64], factor: f64) -> WideNumbers {
    let scores = root_softplus(logits);
    let taken: WideNumbers = ids.iter().map(|e| scores[*e as usize]).collect();
    let sum: f64 = taken.iter().sum();
    taken.iter().map(|s| factor * s / sum).collect()
}

/// `coral/cut-gated-silu`.
pub fn cut_gated_silu(gate: &[f64], up: &[f64], limit: f64) -> WideNumbers {
    gate.iter()
        .zip(up)
        .map(|(g, u)| silu(g.min(limit)) * u.clamp(-limit, limit))
        .collect()
}

/// The FP4 numbers (E2M1) of the 16 codes: the fourth bit is the sign.
pub const FP4: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// The scale that the byte `b` stands for, of which `less` was taken off.
///
/// # Panics
/// Where the byte is none of the twelve scales above `shift`: the operator has no value for it.
pub fn scale_of(b: f64, less: u64, shift: u64) -> f64 {
    let e = b as u64 + less;
    assert!(
        shift < e && e <= shift + 12,
        "{b} is no scale above {shift}"
    );
    2f64.powi(e as i32 - 127)
}

/// Where a matrix of `rows` rows that is laid in tiles has the size of the code of row `r` and column `c`, and where its sign, counted in codes, two a byte: words of eight codes, tiles of 64 rows and
/// 64 columns, all tiles of the first 64 columns first.
pub fn tile_places(rows: usize, r: usize, c: usize) -> [usize; 2] {
    let (x, y) = (r % 64, c % 64);
    let word = c / 64 * (rows * 8)
        + r / 64 * 512
        + x / 16 * 128
        + x % 8 * 16
        + y % 16 / 4 * 4
        + y / 32 * 2
        + x % 16 / 8;
    let half = y % 32 / 16;
    [8 * word + half * 4 + y % 4, 8 * word + y % 4 * 2 + half]
}

/// The bytes of a matrix of `rows` rows as the checkpoint has them, two codes a byte and row after row, from those in tiles. A minus zero of the file is a zero there, which is the same number.
pub fn from_tiles(stored: &[f64], rows: usize) -> WideNumbers {
    let columns = 2 * stored.len() / rows;
    let code = |at: usize| stored[at / 2] as usize >> (4 * (at % 2)) & 15;
    let of = |e: usize| {
        let [size, sign] = tile_places(rows, e / columns, e % columns);
        code(size) & 7 | code(sign) & 8
    };
    (0..stored.len())
        .map(|byte| (of(2 * byte) | of(2 * byte + 1) << 4) as f64)
        .collect()
}

/// Where a matrix of `rows` rows whose scales lie in a card's order has the scale of row `r` and block `h` of its codes: all rows of the first block, then those of the next; of 64 rows every eighth,
/// eight times.
pub fn lane_place(rows: usize, r: usize, h: usize) -> usize {
    h * rows + r / 64 * 64 + r % 8 * 8 + r % 64 / 8
}

/// The scales of a matrix of `rows` rows, row after row, from those in a card's order ([`lane_place`]).
pub fn from_lanes(stored: &[f64], rows: usize) -> WideNumbers {
    let blocks = stored.len() / rows;
    (0..stored.len())
        .map(|i| stored[lane_place(rows, i / blocks, i % blocks)])
        .collect()
}

/// Row `r` of a matrix of FP4 numbers times `x`: two codes in each byte, the low half first, and a scale for `block` of them, a byte that stands for one by [`scale_of`].
fn fp4_dot(
    [bytes, scales]: [&[f64]; 2],
    (less, shift): (u64, u64),
    r: usize,
    block: usize,
    x: &[f64],
) -> f64 {
    let (bytes, scales) = (&bytes[r * x.len() / 2..], &scales[r * x.len() / block..]);
    let part = |(x, bytes): (&[f64], &[f64])| {
        let pairs = x.chunks_exact(2).zip(bytes);
        pairs
            .map(|(x, b)| FP4[*b as usize & 15] * x[0] + FP4[*b as usize >> 4] * x[1])
            .sum::<f64>()
    };
    let parts = x
        .chunks_exact(block)
        .zip(bytes.chunks_exact(block / 2))
        .map(part);
    parts
        .zip(scales)
        .map(|(sum, scale)| sum * scale_of(*scale, less, shift))
        .sum()
}

/// Groups of `group` numbers in FP8, each with the scale that brings its largest number to the format's: `max / 448` itself, and no lower one than `10^-30`.
///
/// A number over such a scale can lie exactly in the middle of two codes, where the largest number and it are products with one factor: the experts' cut gives them. Which code is taken then hangs
/// on the last bit of a 64-bit number, so a quotient is first brought to 36 bits after its first one, and a middle goes to the even code, as in the formula. The formula over exact numbers takes the
/// nearest code where a quotient lies beside a middle by less than `2^-37` of itself, and here it counts as the middle. That cannot tell a right kernel from a wrong one: a kernel's quotient has 24 bits,
/// so it cannot tell such a number from the middle either, and whoever judges it takes both neighbours there. A smaller cut would not cure it, for what is rounded here is itself no exact number.
pub fn quant_exact(x: &[f64], group: usize) -> WideNumbers {
    let rounded = |g: &[f64]| {
        let scale = (g.iter().fold(0.0f64, |a, x| a.max(x.abs())) / 448.0).max(1e-30);
        let of = |x: &f64| nearest(nearest(x / scale, 36, -1000, f64::MAX), 3, -9, 448.0) * scale;
        g.iter().map(of).collect::<WideNumbers>()
    };
    x.chunks_exact(group).flat_map(rounded).collect()
}

/// `coral/rounded-experts`: the results of the experts `ids`, added. `both` has the bytes of the gate and the up of each expert, and their scales; `downs`
/// those of the down. A scale is a byte; `held` says how much was taken off it, and above which number the operator takes one. `sizes`: the numbers inside an expert, those rounded with one scale before a product, and those of a weight under one scale. `least`: the least scale
/// of a rounding, and with `exact` the second one is [`quant_exact`] and the share stands after the last product; without it the share stands before the second rounding, as the authors have it. `held`: the number of the first expert whose matrices there are, and how many; another one adds nothing.
pub fn rounded_experts(
    [x, ids, shares]: [&[f64]; 3],
    both: [&[f64]; 2],
    downs: [&[f64]; 2],
    [inner, group, block]: [usize; 3],
    limit: f64,
    (least, exact): (u64, bool),
    ([from, count], shifts): ([usize; 2], (u64, u64)),
) -> WideNumbers {
    let width = x.len();
    // Matrix `m` of a weight, of `rows` rows, times `x`.
    let product = |weight: [&[f64]; 2], m: usize, rows: usize, x: &[f64]| -> WideNumbers {
        (m * rows..(m + 1) * rows)
            .map(|r| fp4_dot(weight, shifts, r, block, x))
            .collect()
    };
    let rounded = quant_mx(x, group, 8, least);
    let mut out = vec![0.0; x.len()];
    for (e, share) in ids.iter().map(|e| *e as usize).zip(shares) {
        let Some(e) = e.checked_sub(from).filter(|e| *e < count) else {
            continue;
        };
        let [gate, up] = [2 * e, 2 * e + 1].map(|m| product(both, m, inner, &rounded));
        let act = cut_gated_silu(&gate, &up, limit);
        let (act, behind) = if exact {
            (quant_exact(&act, group), *share)
        } else {
            (
                quant_mx(
                    &act.iter().map(|a| share * a).collect::<WideNumbers>(),
                    group,
                    8,
                    least,
                ),
                1.0,
            )
        };
        let result = product(downs, e, width, &act);
        out.iter_mut()
            .zip(result)
            .for_each(|(o, r)| *o += behind * r);
    }
    out
}
