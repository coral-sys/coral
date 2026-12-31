//! The contracts of the kernels that take several rows of a request in one step and leave its state
//! **twice**: after the request's last row, and after the row before `cut[r + 1]`, on the way. Each
//! is the contract of the same operators for one row a request ([`super::slots`]), told once more
//! over token rows: token row `t` is pinned to the request `r`, coordinate 3, with
//! `starts[r] <= t < starts[r + 1]`, and goes on from the row before it, the request's first one
//! from the store. The facts on the tables are those of the served kernels (`rows_kept` of
//! std/kernels/contract-parts), but for its list of pages, which is one of those kernels' own.
use super::slots::Words;
use super::*;

/// The request of a token row, once the row has coordinate 0.
const REQUEST: VarWire = VarWire::Dim(3);
const ROW: VarWire = VarWire::Dim(0);

/// A word of a table: how often it counts, the table, and its place.
type Term = (i64, BufferIxWire, LinearWire);

fn sum(of: LinearWire, words: Vec<Term>) -> AffineWire {
    let word = |(k, buffer, index)| {
        (
            k,
            WordWire {
                buffer,
                index,
                kind: WordKindWire::I32,
            },
        )
    };
    AffineWire {
        linear: of,
        words: words.into_iter().map(word).collect(),
    }
}

fn count(n: i64) -> LinearWire {
    linear(n, vec![])
}

/// `of >= 0` over `bounds`, where `guards` hold.
fn holds(bounds: Vec<LinearWire>, guards: Vec<AffineWire>, conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    }
}

/// The tables of a step.
struct Tables<'a> {
    w: &'a Words,
    /// The parameter that says how many token rows run.
    tokens: ParamIxWire,
    starts: BufferIxWire,
    cut: BufferIxWire,
}

impl Tables<'_> {
    /// `k` times word `at` more than the row of `table`.
    fn word(&self, k: i64, table: BufferIxWire, at: i64) -> Term {
        (k, table, linear(at, vec![(1, ROW)]))
    }

    /// The same, for the row's request.
    fn of_request(&self, k: i64, table: BufferIxWire, at: i64) -> Term {
        (k, table, linear(at, vec![(1, REQUEST)]))
    }

    fn requests(&self) -> i64 {
        self.w.class as i64
    }

    fn steps(&self, k: i64) -> LinearWire {
        linear(0, vec![(k, VarWire::Param(self.tokens))])
    }

    /// The token row is one of its request's.
    fn pin(&self) -> PinWire {
        let row = |c, k| linear(c, vec![(k, ROW)]);
        let guards = vec![
            sum(row(0, 1), vec![self.of_request(-1, self.starts, 0)]),
            sum(row(-1, -1), vec![self.of_request(1, self.starts, 1)]),
        ];
        PinWire {
            guards,
            count: self.w.live(),
        }
    }

    /// The token row is the one in front of `cut`, or its request's last.
    fn before(&self, table: BufferIxWire) -> [AffineWire; 2] {
        let row = |k| linear(k, vec![(k, ROW)]);
        [1, -1].map(|k| sum(row(k), vec![self.of_request(-k, table, 1)]))
    }

    /// Whose the token rows are: the live requests have one each at least, and all of them
    /// together.
    fn run_facts(&self) -> Vec<AssertWire> {
        let (all, s) = (|| vec![count(self.requests())], self.starts);
        let at = |k, place: LinearWire, of| holds(vec![], vec![], sum(of, vec![(k, s, place)]));
        let ends = |place: LinearWire| {
            [
                at(1, place.clone(), self.steps(-1)),
                at(-1, place, self.steps(1)),
            ]
        };
        let mut facts = vec![
            holds(all(), vec![], sum(count(0), vec![self.word(1, s, 0)])),
            holds(
                all(),
                vec![],
                sum(count(0), vec![self.word(1, s, 1), self.word(-1, s, 0)]),
            ),
            holds(all(), vec![], sum(self.steps(1), vec![self.word(-1, s, 1)])),
            holds(
                vec![self.w.live()],
                vec![],
                sum(count(-1), vec![self.word(1, s, 1), self.word(-1, s, 0)]),
            ),
            at(1, count(0), count(0)),
            at(-1, count(0), count(0)),
        ];
        facts.extend(ends(self.w.live()));
        facts.extend(ends(count(self.requests())));
        facts
    }

    /// The facts on the units. `from` has the ones that the requests start from. `to` has two
    /// halves: in the second the units of the last states, in the first those of the states on the
    /// way, 0 where there is none.
    fn units(&self) -> Vec<AssertWire> {
        let (reqs, last, live) = (self.requests(), self.w.store as i64 - 1, || {
            vec![self.w.live()]
        });
        let Words { from, to, has, .. } = *self.w;
        let within = |table, places, most| {
            [(0, 1), (most, -1)].map(|(c, k)| {
                holds(
                    vec![count(places)],
                    vec![],
                    sum(count(c), vec![self.word(k, table, 0)]),
                )
            })
        };
        // Both signs of each word after the live requests: it is 0.
        let after = |table, at| {
            let place = move || linear(at, vec![(1, ROW), (1, VarWire::Param(self.w.live))]);
            let rest = || linear(reqs, vec![(-1, VarWire::Param(self.w.live))]);
            [1, -1].map(|k| {
                holds(
                    vec![rest()],
                    vec![],
                    sum(count(0), vec![(k, table, place())]),
                )
            })
        };
        let some = |table, at| {
            holds(
                live(),
                vec![],
                sum(count(-1), vec![self.word(1, table, at)]),
            )
        };
        let family = |guards, table, at| FamilyWire {
            rank: 1,
            bounds: live(),
            guards,
            value: sum(count(0), vec![self.word(1, table, at)]),
        };
        let either = |c| {
            sum(
                count(c),
                vec![(1, to, linear(0, vec![(1, ROW), (reqs, VarWire::Dim(1))]))],
            )
        };
        let mut facts: Vec<AssertWire> = within(to, 2 * reqs, last).into();
        facts.extend([
            some(to, reqs),
            AssertWire::Distinct {
                rank: 2,
                bounds: vec![self.w.live(), count(2)],
                guards: vec![either(-1)],
                value: either(0),
            },
        ]);
        facts.extend(after(to, 0).into_iter().chain(after(to, reqs)));
        facts.extend(
            within(has, reqs, 1)
                .into_iter()
                .chain(within(from, reqs, last)),
        );
        facts.push(some(from, 0));
        facts.extend(after(from, 0));
        // Nobody reads a unit that another writes. Its own last one a request may, and the one of a
        // state on the way it may not.
        for (high, low) in [((to, reqs), (from, 0)), ((from, 0), (to, reqs))] {
            let other = sum(
                count(-1),
                vec![self.word(1, high.0, high.1), self.word(-1, low.0, low.1)],
            );
            facts.push(AssertWire::Apart {
                left: family(vec![], to, reqs),
                right: family(vec![other], from, 0),
            });
        }
        let kept = sum(count(-1), vec![self.word(1, to, 0)]);
        facts.push(AssertWire::Apart {
            left: family(vec![kept], to, 0),
            right: family(vec![], from, 0),
        });
        facts
    }

    /// Where the states on the way are: `cut[r + 1]` lies within the request's rows, and after its
    /// first one where it has a unit for a state there and nowhere else.
    fn cuts(&self) -> Vec<AssertWire> {
        let (reqs, c, s) = (self.requests(), self.cut, self.starts);
        let live = || vec![self.w.live()];
        let some = || sum(count(-1), vec![self.word(1, c, 1), self.word(-1, s, 0)]);
        let kept = || sum(count(-1), vec![self.word(1, self.w.to, 0)]);
        let mut facts: Vec<AssertWire> = [1, -1]
            .map(|k| holds(vec![], vec![], sum(count(0), vec![(k, c, count(0))])))
            .into();
        for (places, at) in [(reqs, 1), (reqs + 1, 0)] {
            facts.push(holds(
                vec![count(places)],
                vec![],
                sum(count(0), vec![self.word(1, c, at)]),
            ));
            facts.push(holds(
                vec![count(places)],
                vec![],
                sum(self.steps(1), vec![self.word(-1, c, at)]),
            ));
        }
        facts.extend([
            holds(
                live(),
                vec![],
                sum(count(-1), vec![self.word(1, s, 1), self.word(-1, c, 1)]),
            ),
            holds(
                vec![count(reqs)],
                vec![],
                sum(count(0), vec![self.word(1, c, 1), self.word(-1, s, 0)]),
            ),
            holds(live(), vec![some()], kept()),
            holds(live(), vec![kept()], some()),
        ]);
        facts
    }

    /// `v`, of a request's unit, for each token row that `guards` leave: the row's request has
    /// coordinate 3.
    fn pinned(&self, v: &ViewWire, guards: &[AffineWire]) -> ViewWire {
        let mut v = v.clone();
        v.rank = 4;
        v.bounds[0] = self.steps(1);
        v.bounds.push(self.w.live());
        v.guards = guards
            .iter()
            .cloned()
            .chain(v.guards.iter().map(by_request))
            .collect();
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .for_each(|c| c.offset = by_request(&c.offset));
        v
    }
}

/// `a` with each word taken at the row's request.
fn by_request(a: &AffineWire) -> AffineWire {
    let mut a = a.clone();
    for (_, v) in a.words.iter_mut().flat_map(|(_, w)| &mut w.index.terms) {
        if *v == ROW {
            *v = REQUEST;
        }
    }
    a
}

/// The contract `one`, whose states are a request's and whose other rows are token rows, for runs
/// of rows. `w`: its words. `tokens`: the parameter of the token rows. `codec`: how the bytes of a
/// table are read. The kernel gets the two tables more after its buffers, and the number of
/// requests last.
pub(super) fn of_runs(
    one: BuiltWire,
    w: &Words,
    tokens: ParamIxWire,
    codec: u64,
) -> Result<BuiltWire, &'static str> {
    let BuiltWire {
        contract: mut c,
        run_first: before,
        mut binding,
        mut buffers,
        origin: _,
    } = one;
    let first = buffers.len() as u64;
    let (starts, cut) = (BufferIxWire(first), BufferIxWire(first + 1));
    let t = Tables {
        w,
        tokens,
        starts,
        cut,
    };
    let (pin, table) = (t.pin(), |b, words| {
        super::paged::table_view(b, words, Format::U32, codec)
    });
    let own = |more: &[AffineWire]| [more, &pin.guards].concat();
    let ([old, ..], [new, _]) = (&mut c.inputs[..], &mut c.outputs[..]) else {
        return Err("no kernel of a state");
    };
    let [event] = &mut c.events[..] else {
        return Err("no kernel of one event");
    };

    // The unit of a last state stands in the table's second half.
    let on_the_way = new.view.clone();
    let mut last = on_the_way.clone();
    for (_, word) in last
        .cells
        .iter_mut()
        .chain(&mut last.write_units)
        .flat_map(|c| &mut c.offset.words)
    {
        word.index.constant += w.class as i64;
    }
    let mut kept = on_the_way;
    kept.guards.push(sum(count(-1), vec![t.word(1, w.to, 0)]));
    event.writes.splice(..1, [last.clone(), kept.clone()]);
    event.reads.retain(|v| v.cells[0].buffer != w.to);
    event.reads.extend([
        table(w.to, 2 * w.class),
        table(starts, w.class + 1),
        table(cut, w.class + 1),
    ]);
    event.int_pre = [t.run_facts(), t.units(), t.cuts()].concat();
    let args = &mut event.launches.first_mut().ok_or("no launch")?.args;
    let more = [starts, cut].map(|buffer| ArgWire::Ptr {
        buffer,
        offset: constant_affine(0),
    });
    args.splice(first as usize..first as usize, more);
    args.extend(consts(&[w.class]));

    old.view = t.pinned(&old.view, &pin.guards);
    old.members = by_request(&old.members);
    old.pin = Some(pin.clone());
    let [ends, _] = t.before(starts);
    let left = |view: &ViewWire, live: Vec<AffineWire>| OutputWire {
        view: t.pinned(view, &own(&live)),
        source: OperandWire::Body(0),
        live,
        pin: Some(pin.clone()),
    };
    *new = left(&last, vec![ends]);
    c.outputs.insert(1, left(&kept, t.before(cut).into()));

    // What a row finds: what the row before it made, body node 0, and in a request's first row the
    // store's.
    let found = OperandWire::Carry {
        init: 0,
        body: 0,
        cont: sum(
            linear(-1, vec![(1, ROW)]),
            vec![t.of_request(-1, starts, 0)],
        ),
    };
    for arg in c
        .body
        .iter_mut()
        .flat_map(|n| &mut n.args)
        .filter(|a| **a == OperandWire::Input(0))
    {
        *arg = found.clone();
    }

    binding.outputs[0].pin = Some(pin.clone());
    binding.outputs.insert(1, binding.outputs[0].clone());
    binding.inputs[0].index = sum(count(0), vec![t.of_request(1, starts, 0)]);
    binding.inputs[0].pin = Some(pin.clone());
    let to = &mut buffers[w.to.0 as usize].bytes;
    *to = to.map(|b| 2 * b);
    buffers.extend(
        [(starts, "starts"), (cut, "cut")].map(|(buffer, role)| BufferRoleWire {
            buffer,
            role: role.to_string(),
            bytes: Some(4 * (w.class + 1)),
            scratch: false,
            rank: None,
            persistent: false,
        }),
    );
    Ok(BuiltWire {
        origin: None,
        contract: c,
        run_first: before,
        binding,
        buffers,
    })
}
