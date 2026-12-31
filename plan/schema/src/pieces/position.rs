//! A read through a window, said by position. The kernels of a store whose old pages leave name
//! member `j` of token row `t` as position `low[t] + j`, with `low` a word a row; the facts about
//! kept values, and the hints of a read, speak of positions.
use crate::data::*;

/// The word is one of the row, coordinate 0.
fn of_row(w: &WordWire) -> bool {
    w.index
        .terms
        .iter()
        .any(|(_, v)| matches!(v, VarWire::Dim(0)))
}

/// The guard speaks of the table entry, coordinate 4, and the row in its page, coordinate 5, and of
/// no member.
fn on_place_alone(g: &AffineWire) -> bool {
    let reads = |d: u64| {
        g.linear
            .terms
            .iter()
            .any(|(_, v)| matches!(v, VarWire::Dim(x) if *x == d))
    };
    reads(4) && reads(5) && !reads(1)
}

/// The guard that ends a read at the row's own position, `last(t, s) - low[t] - j`, in place of
/// `g`, one of the read's guards `of`, which goes on to the end of the row's group:
/// `high[t] - low[t] - 1 - j`. The position is `last(t, s) = length[s] - start[s + 1] + t`.
///
/// It follows from the fact of `pre` that the group ends behind the row, `last(t, s) < high[t]`.
/// That fact is over the rows and their requests, coordinates 0 and 1 there and 0 and 3 in the
/// read. It speaks of a row and its own request, by guards that the read has too. Every position
/// that such a row reads is one that a row of the same request has for its own, so the read of the
/// last row of the group stands for it.
fn own_end(
    g: &AffineWire,
    of: &[AffineWire],
    low: &WordWire,
    pre: &[AssertWire],
) -> Option<AffineWire> {
    let [(1, high), (-1, from)] = &g.words[..] else {
        return None;
    };
    let to_the_end = g.linear.constant == -1
        && g.linear.stride_terms.is_empty()
        && matches!(g.linear.terms[..], [(-1, VarWire::Dim(1))]);
    if from != low || !of_row(high) || !to_the_end {
        return None;
    }
    let linear = |l: &LinearWire| {
        let var = |v: &VarWire| {
            if matches!(v, VarWire::Dim(1)) {
                VarWire::Dim(3)
            } else {
                v.clone()
            }
        };
        LinearWire {
            terms: l.terms.iter().map(|(k, v)| (*k, var(v))).collect(),
            ..l.clone()
        }
    };
    let request = |w: &WordWire| WordWire {
        index: linear(&w.index),
        ..w.clone()
    };
    let asked = |g: &AffineWire| {
        let words = g.words.iter().map(|(k, w)| (*k, request(w))).collect();
        of.contains(&AffineWire {
            linear: linear(&g.linear),
            words,
        })
    };
    pre.iter().find_map(|a| {
        let AssertWire::AllHold {
            rank: 2,
            guards,
            conclusion,
            ..
        } = a
        else {
            return None;
        };
        let [(1, end), (-1, length), (1, next)] = &conclusion.words[..] else {
            return None;
        };
        let behind = conclusion.linear.constant == -1
            && conclusion.linear.stride_terms.is_empty()
            && matches!(conclusion.linear.terms[..], [(-1, VarWire::Dim(0))]);
        let terms = vec![(1, VarWire::Dim(0)), (-1, VarWire::Dim(1))];
        (end == high && behind && guards.iter().all(asked)).then(|| AffineWire {
            linear: LinearWire {
                constant: 0,
                terms,
                stride_terms: vec![],
            },
            words: vec![(1, request(length)), (-1, request(next)), (-1, low.clone())],
        })
    })
}

/// A read whose member `j`, coordinate 1, is position `low[t] + j`, with the position as coordinate
/// 1: `low` falls out of the name and of each guard, where it stands beside `j` with one factor.
/// The guard on the listed places goes: the facts about kept values have none. The box is then as
/// long as the longest request, which `pre` says. A read up to the end of the row's group is said
/// as one up to the row's own position (`own_end`). `None` for another form.
pub fn by_position(
    view: &ViewWire,
    target: &TargetWire,
    pre: &[AssertWire],
) -> Option<(ViewWire, TargetWire)> {
    let member = |a: &AffineWire| -> i64 {
        a.linear
            .terms
            .iter()
            .filter(|(_, v)| matches!(v, VarWire::Dim(1)))
            .map(|(k, _)| *k)
            .sum()
    };
    let [(1, low)] = &target.index.words[..] else {
        return None;
    };
    if !of_row(low) || member(&target.index) != 1 {
        return None;
    }
    let (mut v, mut t) = (view.clone(), target.clone());
    v.guards.retain(|g| !on_place_alone(g));
    let mut lengths = vec![];
    for g in &mut v.guards {
        if let Some(own) = own_end(g, &view.guards, low, pre) {
            *g = own;
        }
        let j = member(g);
        // The guard on the row's own position has the length, plain, and the member less one.
        if j == -1 {
            lengths.extend(
                g.words
                    .iter()
                    .filter(|(k, w)| *k == 1 && !of_row(w))
                    .map(|(_, w)| w.clone()),
            );
        }
        let lows: i64 = g
            .words
            .iter()
            .filter(|(_, w)| w == low)
            .map(|(k, _)| *k)
            .sum();
        if lows != j {
            return None;
        }
        g.words.retain(|(_, w)| w != low);
    }
    t.index.words.clear();
    // Neither the member nor `low` stands anywhere else.
    let elsewhere = |a: &AffineWire| member(a) != 0 || a.words.iter().any(|(_, w)| w == low);
    let lane = AffineWire {
        linear: v.lane.clone(),
        words: vec![],
    };
    if v.cells
        .iter()
        .map(|c| &c.offset)
        .chain([&lane, &t.group, &t.element])
        .any(elsewhere)
    {
        return None;
    }
    v.bounds
        .get_mut(1)?
        .clone_from(&lengths.iter().find_map(|w| longest(w, pre))?);
    Some((v, t))
}

/// It has no term.
fn number(l: &LinearWire) -> bool {
    l.terms.is_empty() && l.stride_terms.is_empty()
}

/// The number that a fact of `pre`, over a number of requests, says no request's length is above,
/// for the length that `word` loads.
fn longest(word: &WordWire, pre: &[AssertWire]) -> Option<LinearWire> {
    pre.iter().find_map(|a| {
        let AssertWire::AllHold {
            rank: 1,
            bounds,
            guards,
            conclusion,
        } = a
        else {
            return None;
        };
        let [(-1, w)] = &conclusion.words[..] else {
            return None;
        };
        let whole = guards.is_empty()
            && bounds.iter().all(number)
            && conclusion.linear.terms.is_empty()
            && conclusion.linear.stride_terms.is_empty();
        let same = w.buffer == word.buffer
            && w.kind == word.kind
            && w.index.constant == word.index.constant
            && w.index.stride_terms.is_empty()
            && matches!(w.index.terms[..], [(1, VarWire::Dim(0))]);
        (whole && same).then(|| conclusion.linear.clone())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::BufferIxWire;

    /// The word `constant` behind coordinate `d`'s in table `at`.
    fn word(at: u64, d: u64, constant: i64) -> WordWire {
        let index = LinearWire {
            constant,
            terms: vec![(1, VarWire::Dim(d))],
            stride_terms: vec![],
        };
        WordWire {
            buffer: BufferIxWire(at),
            index,
            kind: WordKindWire::I32,
        }
    }

    fn sum(constant: i64, dims: &[(i64, u64)], words: Vec<(i64, WordWire)>) -> AffineWire {
        let terms = dims.iter().map(|(k, d)| (*k, VarWire::Dim(*d))).collect();
        AffineWire {
            linear: LinearWire {
                constant,
                terms,
                stride_terms: vec![],
            },
            words,
        }
    }

    const LOW: u64 = 0;
    const HIGH: u64 = 1;
    const LENGTHS: u64 = 2;
    const STARTS: u64 = 3;

    /// Row `t`, coordinate 0, is of request `r`, coordinate `r`: `starts[r] <= t < starts[r + 1]`.
    fn of_request(r: u64) -> Vec<AffineWire> {
        vec![
            sum(0, &[(1, 0)], vec![(-1, word(STARTS, r, 0))]),
            sum(-1, &[(-1, 0)], vec![(1, word(STARTS, r, 1))]),
        ]
    }

    /// The guard of a read up to the end of the row's group, `j < high[t] - low[t]`.
    fn to_the_end() -> AffineWire {
        sum(
            -1,
            &[(-1, 1)],
            vec![(1, word(HIGH, 0, 0)), (-1, word(LOW, 0, 0))],
        )
    }

    /// The fact that a row of a request stands before its group's end, under `guards`.
    fn ends_behind(guards: Vec<AffineWire>) -> Vec<AssertWire> {
        let words = vec![
            (1, word(HIGH, 0, 0)),
            (-1, word(LENGTHS, 1, 0)),
            (1, word(STARTS, 1, 1)),
        ];
        vec![AssertWire::AllHold {
            rank: 2,
            bounds: vec![],
            guards,
            conclusion: sum(-1, &[(-1, 0)], words),
        }]
    }

    /// A read to the end of its row's group is said by the row's own position,
    /// `lengths[r] - starts[r + 1] + t - low[t] - j`, where it reads of the row's request alone, as
    /// the fact speaks of it.
    #[test]
    fn a_read_to_the_groups_end_is_said_by_the_rows_position() {
        let (low, own) = (word(LOW, 0, 0), of_request(3));
        let said =
            |g: &AffineWire, of: &[AffineWire], pre: &[AssertWire]| own_end(g, of, &low, pre);
        let words = vec![
            (1, word(LENGTHS, 3, 0)),
            (-1, word(STARTS, 3, 1)),
            (-1, low.clone()),
        ];
        let want = sum(0, &[(1, 0), (-1, 1)], words);
        assert_eq!(
            said(&to_the_end(), &own, &ends_behind(of_request(1))),
            Some(want.clone())
        );
        assert_eq!(
            said(&to_the_end(), &[], &ends_behind(vec![])),
            Some(want),
            "a fact about every row"
        );

        // The fact is of a row's own request, and the read of any: with one of the two guards, or
        // with none.
        for of in [&own[..1], &own[1..], &[]] {
            assert_eq!(
                said(&to_the_end(), of, &ends_behind(of_request(1))),
                None,
                "{of:?}"
            );
        }
        // The same words in a guard that says something else: no member in it, one more, the other
        // sign, and a stride.
        let mut wrong = [(); 4].map(|()| to_the_end());
        wrong[0].linear.terms.clear();
        wrong[1].linear.constant = 0;
        wrong[2].linear.terms[0].0 = 1;
        wrong[3].linear.stride_terms.push((0, 0));
        for g in &wrong {
            assert_eq!(said(g, &own, &ends_behind(of_request(1))), None, "{g:?}");
        }
    }
}
