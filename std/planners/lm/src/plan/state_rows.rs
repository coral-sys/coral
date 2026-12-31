//! What a plan states of a recurrent state at the start and the end of a plan invocation: **one
//! fact for each batch row**, whatever the kernels' items are. A kernel for one step a request has
//! the batch row as its item, and its port states the fact as it is. A kernel that runs a piece of
//! each request has the token row as its item, and it pins the batch row that the token belongs to.
//! Here the pinned coordinate takes the item's place. The state is named by the piece's first token
//! row at the start and by its last one at the end. If the kernel also leaves a state after a row
//! inside the piece, that state is named by that row.
use super::names::is_row;
use coral_plan_schema::data::{
    PINNED_DIM, AffineWire, AssertWire, LinearWire, OperandWire, OutputWire, PinWire, PortWire,
    TargetWire, VarWire, ViewWire, WordWire,
};
use coral_plan_schema::graph::{ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::BatchBucketWire;

/// The new number of coordinate `d` when the item is removed and the pinned coordinate takes its
/// place. `None`: `d` is the item.
fn dim(d: u64) -> Option<u64> {
    match d {
        0 => None,
        PINNED_DIM => Some(0),
        d if d > PINNED_DIM => Some(d - 1),
        d => Some(d),
    }
}

fn linear(l: &LinearWire) -> Option<LinearWire> {
    let term = |(k, v): &(i64, VarWire)| match v {
        VarWire::Dim(d) => dim(*d).map(|d| (*k, VarWire::Dim(d))),
        other => Some((*k, other.clone())),
    };
    // A state's place is a multiple of its unit's bytes: no kernel with a state has a stride that
    // is a word.
    if !l.stride_terms.is_empty() {
        return None;
    }
    Some(LinearWire {
        terms: l.terms.iter().map(term).collect::<Option<_>>()?,
        ..l.clone()
    })
}

fn affine(a: &AffineWire) -> Option<AffineWire> {
    let mut out = AffineWire {
        linear: linear(&a.linear)?,
        words: a.words.clone(),
    };
    for (_, w) in &mut out.words {
        w.index = linear(&w.index)?;
    }
    Some(out)
}

/// `v` for each batch row that `pin` fixes. `None`: the view depends on the token row in more than
/// the guards that fix it, which are the pin's own and `last`.
fn by_batched_request(v: &ViewWire, pin: &PinWire, last: &[AffineWire]) -> Option<ViewWire> {
    if v.bounds.len() as u64 <= PINNED_DIM {
        return None;
    }
    let fixes = |g: &&AffineWire| pin.guards.contains(g) || last.contains(g);
    let mut bounds = v.bounds.clone();
    bounds[0] = bounds.remove(PINNED_DIM as usize);
    let mut out = ViewWire {
        rank: v.rank - 1,
        bounds: bounds.iter().map(linear).collect::<Option<_>>()?,
        guards: v
            .guards
            .iter()
            .filter(|g| !fixes(g))
            .map(affine)
            .collect::<Option<_>>()?,
        lane: linear(&v.lane)?,
        ..v.clone()
    };
    for c in out.cells.iter_mut().chain(&mut out.write_units) {
        c.offset = affine(&c.offset)?;
    }
    Some(out)
}

/// The words by which `pin` finds the batch row `r` of token row `t`: where the piece starts, from
/// `t - T[r] >= 0`, and where the next piece starts, from `T[r + 1] - 1 - t >= 0`. The table lies
/// in an upload block, so an entry's place alone does not say which of the two it is.
fn piece(pin: &PinWire) -> Option<(&WordWire, &WordWire)> {
    let word = |constant: i64, t: i64, k: i64| {
        pin.guards
            .iter()
            .find_map(|g| match (&g.words[..], &g.linear.terms[..]) {
                ([(by, w)], [(of, VarWire::Dim(0))])
                    if g.linear.stride_terms.is_empty()
                        && (g.linear.constant, *of, *by) == (constant, t, k) =>
                {
                    Some(w)
                }
                _ => None,
            })
    };
    Some((word(0, 1, -1)?, word(-1, -1, 1)?))
}

/// Whether argument `k` of a kernel's operator, `arg`, may serve a class of `rows`. If the graph
/// reads the step before and a request has several rows, only a carry says what the second row
/// reads. The error is the node of the value.
pub(super) fn goes_on(
    graph: &ModelGraph,
    consumer: NodeIxWire,
    (k, arg): (usize, &OperandWire),
    bucket: BatchBucketWire,
) -> Result<(), u64> {
    match graph.nodes[consumer.0 as usize].inputs.get(k) {
        Some((n, Reach::Before))
            if bucket.tokens > bucket.requests && !matches!(arg, OperandWire::Carry { .. }) =>
        {
            Err(n.0)
        }
        _ => Ok(()),
    }
}

/// What output `o` leaves under the name `t`: a state as [`left`] states it, any other value as the
/// kernel does.
pub(super) fn stored(
    recurrent_states: &[NodeIxWire],
    o: &OutputWire,
    t: &TargetWire,
) -> Option<AssertWire> {
    if recurrent_states.contains(&t.node.base) {
        return left(o, t);
    }
    Some(AssertWire::Stores {
        view: o.view.clone(),
        target: t.clone(),
    })
}

/// The state that a plan invocation finds, by the port that reads it. `None`: the port names it
/// neither by its row nor by the first row of its piece, or its name and its view have different
/// pins.
pub(super) fn found(port: &PortWire, t: &TargetWire) -> Option<AssertWire> {
    let Some(pin) = &t.pin else {
        return (port.pin.is_none() && is_row(&t.index)).then(|| AssertWire::Stores {
            view: port.view.clone(),
            target: t.clone(),
        });
    };
    let AffineWire {
        linear: rest,
        words,
    } = &t.index;
    let plain = rest.constant == 0 && rest.terms.is_empty() && rest.stride_terms.is_empty();
    if !plain
        || port.pin.as_ref() != Some(pin)
        || !matches!(&words[..], [(1, w)] if w == piece(pin)?.0)
    {
        return None;
    }
    let target = TargetWire {
        group: affine(&t.group)?,
        index: affine(&t.index)?,
        element: affine(&t.element)?,
        pin: None,
        ..t.clone()
    };
    Some(AssertWire::Stores {
        view: by_batched_request(&port.view, pin, &[])?,
        target,
    })
}

/// The state that a plan invocation leaves, by the output that writes it. The state of a piece is
/// that of its last row, which the output's first live guard says: `t + 1 - next >= 0`, where
/// `next` is where the next piece starts. Any further guard says which requests have such a state,
/// and it stays with the fact. `None`: the output states it in another form.
fn left(o: &OutputWire, t: &TargetWire) -> Option<AssertWire> {
    let Some(pin) = &o.pin else {
        return Some(AssertWire::Stores {
            view: o.view.clone(),
            target: t.clone(),
        });
    };
    let (first, others) = o.live.split_first()?;
    let next = piece(pin)?.1;
    let end = AffineWire {
        linear: LinearWire {
            constant: 1,
            terms: vec![(1, VarWire::Dim(0))],
            stride_terms: vec![],
        },
        words: vec![(-1, next.clone())],
    };
    if *first != end {
        let (to, others) = others.split_first()?;
        return left_by_step(o, t, pin, ([first, to], others)).or_else(|| match &o.live[..] {
            [from, to] => mid_prompt_state_output(o, t, pin, [from, to]),
            _ => None,
        });
    }
    if !is_row(&t.index) {
        return None;
    }
    let mut next = next.clone();
    next.index = linear(&next.index)?;
    let index = AffineWire {
        linear: LinearWire {
            constant: -1,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![(1, next)],
    };
    let target = TargetWire {
        group: affine(&t.group)?,
        index,
        element: affine(&t.element)?,
        pin: None,
        ..t.clone()
    };
    let mut view = by_batched_request(&o.view, pin, &o.live)?;
    view.guards.extend(of_requests(others)?);
    Some(AssertWire::Stores { view, target })
}

/// Live guards that depend on the batch row alone, restated for each batch row. `None`: one depends
/// on the token row.
fn of_requests(guards: &[AffineWire]) -> Option<Vec<AffineWire>> {
    guards.iter().map(affine).collect()
}

/// The sort key of `fact` among the facts of one unit: the row of a piece after which it states a
/// state. The fact for the last row, whichever row that is, comes after all others. The fact for a
/// row that a table names has the same constant and comes before it. The two are told apart by a
/// guard: the first kind is guarded by the word that names its row, and the fact for the last row
/// is not.
pub(super) fn step(fact: &AssertWire) -> (i64, bool) {
    match fact {
        AssertWire::Stores { view, target } => {
            let named = |g: &AffineWire| {
                g.words.len() == 2
                    && g.words
                        .iter()
                        .any(|(_, w)| target.index.words.iter().any(|(_, x)| x == w))
            };
            let way = target.index.linear.constant == -1 && view.guards.iter().any(named);
            let last = target.index.linear.constant == -1 && !way;
            (
                if last {
                    i64::MAX
                } else {
                    target.index.linear.constant
                },
                last,
            )
        }
        _ => (0, false),
    }
}

/// The state after row `j` of each piece that has one, by an output that is live in that row alone:
/// `t - start - j >= 0` and `start + j - t >= 0`. The fact is guarded by the condition that the row
/// exists, `next - start - 1 - j >= 0`, and by the `others`, which say which requests have such a
/// state.
fn left_by_step(
    o: &OutputWire,
    t: &TargetWire,
    pin: &PinWire,
    ([from, to], others): ([&AffineWire; 2], &[AffineWire]),
) -> Option<AssertWire> {
    let (start, next) = piece(pin)?;
    let j = to.linear.constant;
    let is = |a: &AffineWire, k: i64, by: i64| {
        a.linear.constant == k * -j
            && a.linear.stride_terms.is_empty()
            && a.linear.terms == [(k, VarWire::Dim(0))]
            && a.words == [(by, start.clone())]
    };
    if j < 0 || !is(from, 1, -1) || !is(to, -1, 1) || !is_row(&t.index) {
        return None;
    }
    let at = |w: &WordWire| {
        Some(WordWire {
            index: linear(&w.index)?,
            ..w.clone()
        })
    };
    let (start, next) = (at(start)?, at(next)?);
    let plain = |constant| LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    let mut view = by_batched_request(&o.view, pin, &o.live)?;
    view.guards.push(AffineWire {
        linear: plain(-1 - j),
        words: vec![(1, next), (-1, start.clone())],
    });
    view.guards.extend(of_requests(others)?);
    let index = AffineWire {
        linear: plain(j),
        words: vec![(1, start)],
    };
    let target = TargetWire {
        group: affine(&t.group)?,
        index,
        element: affine(&t.element)?,
        pin: None,
        ..t.clone()
    };
    Some(AssertWire::Stores { view, target })
}

/// The state before the row that a table of the kernel's own names, by an output that is live only
/// in the last row before it: `t + 1 - cut >= 0` and `cut - 1 - t >= 0`. The fact is guarded by the
/// condition that the piece has a row there: `cut - start - 1 >= 0`. The table must be neither the
/// one of the starts nor the one of the next starts.
fn mid_prompt_state_output(
    o: &OutputWire,
    t: &TargetWire,
    pin: &PinWire,
    [from, to]: [&AffineWire; 2],
) -> Option<AssertWire> {
    let (start, next) = piece(pin)?;
    let [(1, cut)] = &to.words[..] else {
        return None;
    };
    let is = |a: &AffineWire, k: i64| {
        a.linear.constant == k
            && a.linear.stride_terms.is_empty()
            && a.linear.terms == [(k, VarWire::Dim(0))]
            && a.words == [(-k, cut.clone())]
    };
    if !is(from, 1) || !is(to, -1) || !is_row(&t.index) || cut == start || cut == next {
        return None;
    }
    let at = |w: &WordWire| {
        Some(WordWire {
            index: linear(&w.index)?,
            ..w.clone()
        })
    };
    let (start, cut) = (at(start)?, at(cut)?);
    let one_less = || LinearWire {
        constant: -1,
        terms: vec![],
        stride_terms: vec![],
    };
    let mut view = by_batched_request(&o.view, pin, &o.live)?;
    view.guards.push(AffineWire {
        linear: one_less(),
        words: vec![(1, cut.clone()), (-1, start)],
    });
    let index = AffineWire {
        linear: one_less(),
        words: vec![(1, cut)],
    };
    let target = TargetWire {
        group: affine(&t.group)?,
        index,
        element: affine(&t.element)?,
        pin: None,
        ..t.clone()
    };
    Some(AssertWire::Stores { view, target })
}

#[cfg(test)]
mod tests;
