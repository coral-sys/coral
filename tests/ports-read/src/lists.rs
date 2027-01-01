//! **The kernels of DeepSeek-V4 that read by a list**: which facts of their contracts say that each
//! cell of a port is one that the list names, and how. Each step is checked against the facts
//! themselves ([`crate::reckon::not_shown_by`]), so a fact that is taken away is missed.
//!
//! Three of them show their operator more than they read: the operator counts the entries that a
//! choice names, or those of one part. What it says of that is `counted` here, and stands in the
//! operator's own words (`coral/attend-blocks`, `coral/block-choice-part`).
use crate::reckon::{
    not_behind, param, port, word, Atom, Fact, FactsAt, Sum, Way, WayStep, MADE_UP, NO_WORD,
};
use coral_plan_ir::data::{VarData, ViewData};
use coral_plan_ir::plugin::kernels::DeclaredKernel;

/// Rows a page of the window; the widths of the tables of pages and of the lists; positions a block
/// of a choice.
const PAGE: i128 = 128;
const TABLE: i128 = 4_096;
const WINDOW: i128 = 128;
const CHOSEN: i128 = 512;
const BLOCK: i128 = 4;
/// The blocks of a step: rows of one request in each, by what the word of a block goes, the places
/// that it has, and by what a place goes that shares its word with who reads it.
const TOGETHER: i128 = 4;
const APART: i128 = 8;
const PLACES: i128 = 4_352;
const SPAN: i128 = 1 << 28;

/// A way, by the buffer whose fact it stands on, and whether the operator counts less than the port
/// shows.
#[derive(Default)]
pub struct ListWay {
    /// The way.
    pub way: Way,
    /// The buffer whose fact it stands on.
    pub stands_on: &'static str,
    /// Whether the operator counts less than the port shows.
    pub not_all_count: bool,
    /// The count that has to be large enough.
    pub count: Option<&'static str>,
    /// Which coordinate of the facts on `stands_on` is a row.
    pub row: u64,
    /// The way takes it that each live row is in a block of its request
    /// ([`ListBlocks::not_shown`]).
    pub blocks: Option<ListBlocks>,
}

/// The blocks of a step, by the word behind the places of each.
pub struct ListBlocks {
    list: u64,
    starts: u64,
    /// How many there are, and rows and requests, the most and by parameter.
    many: i128,
    rows: i128,
    n: u64,
    s: u64,
}

impl ListBlocks {
    /// That block `g` holds the rows from `t` on up to `t + d`.
    fn holds(&self, g: &Sum, t: &Sum, d: &Sum) -> [Sum; 2] {
        let at = Sum::number(PLACES).plus(PLACES + 1, g);
        let same = word(self.list, at).plus(-APART, t).plus(-1, d);
        let same = same.plus(1, &Sum::number(-1));
        [Sum::default().plus(-1, &same), same]
    }

    /// **That each live row `t` is in a block that begins with a row of `t`'s own request**: no
    /// word where the facts say it, and else what they do not.
    ///
    /// The first block begins with row 0. One that begins at or before `t` and ends before it has a
    /// next one, which begins where it ends, so at or before `t`. The last one does not end before
    /// `t`. So some block holds `t`.
    /// Let it begin with row `u`. Request 0 begins at 0; so of the requests up to `t`'s own, `r`,
    /// there is a last one, `q`, that begins at or before `u`. If `q` is not `r`, the next one
    /// begins behind `u`: `u` is a row of `q`, and its block ends with `q` at the latest. No
    /// request begins before the one in front of it, so `r` begins behind the block, and `t` too.
    /// What is asked of the facts here is each single step of that.
    pub fn not_shown(&self, ps: &[(i64, i64)], facts: &[Fact]) -> Option<String> {
        let (t, r, g, u, d) = (port(0), port(3), port(210), port(211), port(212));
        let next = 220;
        let (v, e) = (port(next), port(next + 1));
        let zero = Sum::default();
        let up = |x: &Sum, n: i128| x.plus(1, &Sum::number(n));
        // `a` is at the most `b`; `a` is below `b`.
        let most = |a: &Sum, b: &Sum| b.plus(-1, a);
        let below = |a: &Sum, b: &Sum| up(&most(a, b), -1);
        let of_block = |g: &Sum| word(self.list, Sum::number(PLACES).plus(PLACES + 1, g));
        let start = |r: &Sum| word(self.starts, r.clone());
        let list = |at: Vec<Sum>| WayStep::Fact(self.list, at);
        let none = |at: Vec<Sum>| WayStep::Fact(NO_WORD, at);
        let (n, s) = (param(self.n), param(self.s));
        let full = Sum::number(TOGETHER);
        let last = Sum::number(self.many - 1);
        let behind = up(&u.plus(1, &d), 1);

        let is = |name: &str, not: Option<String>| not.map(|why| format!("{name}: {why}"));
        let first = of_block(&zero);
        let begins = || {
            let asked = [up(&first, -1), most(&first, &full)];
            let steps = [list(vec![zero.clone(), zero.clone()])];
            // There is a live row, so the step has one.
            not_behind(ps, vec![up(&n, -1)], facts, &steps, &asked)
        };
        let in_block = |g: &Sum| {
            let mut holds = vec![most(&u, &t), below(&t, &n), below(&d, &full)];
            holds.extend(self.holds(g, &u, &d));
            holds
        };
        let g_next = up(&g, 1);
        let after = |case: Sum, then: Vec<WayStep>, asked: &[Sum]| {
            let mut holds = in_block(&g);
            holds.extend([below(&g, &last), most(&behind, &t)]);
            let of = up(&of_block(&g_next), -1);
            let mut steps = vec![
                list(vec![
                    zero.clone(),
                    g.clone(),
                    u.clone(),
                    d.clone(),
                    t.clone(),
                ]),
                list(vec![zero.clone(), g_next.clone()]),
                WayStep::Parts {
                    of,
                    by: APART,
                    whole: next,
                    below: self.rows,
                },
                WayStep::Case(case),
            ];
            steps.extend(then);
            not_behind(ps, holds, facts, &steps, asked)
        };
        let goes_on = || {
            let at = vec![zero.clone(), g_next.clone(), v.clone(), e.clone()];
            let both = vec![
                zero.clone(),
                g.clone(),
                u.clone(),
                d.clone(),
                v.clone(),
                e.clone(),
            ];
            let asked = [below(&e, &full), most(&v, &t)];
            let case = Sum::number(APART - 2).plus(-1, &e);
            after(case, vec![none(at), none(both)], &asked)
        };
        // A word of a whole `APART` more than 0: that the row behind `v` is 0 at the most.
        let no_other = || {
            let row = up(&v, 1);
            let at = vec![zero.clone(), g_next.clone(), row.clone()];
            let asked = [most(&row, &zero)];
            after(up(&e, 1 - APART), vec![none(at)], &asked)
        };
        let ends = || {
            let at = vec![zero.clone(), u.clone(), d.clone(), t.clone()];
            let asked = [most(&t, &u.plus(1, &d))];
            not_behind(ps, in_block(&last), facts, &[none(at)], &asked)
        };
        let request = || {
            let q = port(213);
            let q_next = up(&q, 1);
            let steps = [WayStep::Fact(self.starts, vec![q.clone()])];
            let asked = [
                most(&start(&zero), &zero),
                most(&start(&q), &start(&q_next)),
            ];
            let rises = not_behind(ps, vec![below(&q, &s)], facts, &steps, &asked);
            rises.or_else(|| {
                let mut holds = in_block(&g);
                holds.extend([
                    below(&g, &Sum::number(self.many)),
                    below(&r, &s),
                    most(&start(&r), &t),
                    most(&start(&q), &u),
                    below(&u, &start(&q_next)),
                    most(&q_next, &r),
                    most(&start(&q_next), &start(&r)),
                ]);
                let at = vec![zero.clone(), g.clone(), u.clone(), d.clone(), q.clone()];
                let steps = [WayStep::Fact(self.starts, at)];
                not_behind(ps, holds, facts, &steps, &[most(&behind, &t)])
            })
        };
        let all = [
            is("the first block", begins()),
            is("the next block", goes_on()),
            is("the next block's word", no_other()),
            is("the last block", ends()),
            is("the block's request", request()),
        ];
        let not: Vec<String> = all.into_iter().flatten().collect();
        (!not.is_empty()).then(|| not.join("; "))
    }
}

/// The way for the port on `buffer` of `kernel`. `None`: it reads by no list that is known here.
pub fn way(
    kernel: &str,
    buffer: &str,
    names: &[&str],
    x: &DeclaredKernel,
    v: &ViewData,
    facts: &[Fact],
) -> Option<ListWay> {
    let b = |name: &str| {
        let at = names.iter().position(|n| *n == name);
        at.unwrap_or_else(|| panic!("{kernel} has no {name}, but {names:?}")) as u64
    };
    let of = |name: &str, at: Sum| word(b(name), at);
    let times = |n: i128, x: &Sum| Sum::default().plus(n, x);
    let add = |x: &Sum, n: i128| x.plus(1, &Sum::number(n));
    // The row, its request, the page in the request's table and the row of the page.
    // A page with one row has it at 0.
    let each = i128::from(v.bounds.get(5)?.constant);
    let i = if each == 1 { Sum::default() } else { port(5) };
    let (t, r, p) = (port(0), port(3), port(4));
    let row = vec![t.clone(), r.clone()];
    let in_table = times(TABLE, &r).plus(1, &p);
    let seen = || {
        let end = of("starts", add(&r, 1));
        add(&of("lens", r.clone()).plus(-1, &end).plus(1, &t), 1)
    };
    // The window by a list of rows: its place for the port's position.
    let window = || {
        let position = times(PAGE, &of("first", r.clone()).plus(1, &p)).plus(1, &i);
        let place = position.plus(-1, &seen()).plus(1, &of("counts", t.clone()));
        ListWay {
            way: Way {
                cases: vec![add(&seen(), -WINDOW)],
                facts: vec![
                    FactsAt(b("first"), vec![r.clone()]),
                    FactsAt(b("low"), row.clone()),
                    FactsAt(b("counts"), vec![t.clone()]),
                    FactsAt(b("counts"), row.clone()),
                    FactsAt(b("table"), vec![in_table.clone()]),
                    FactsAt(
                        b("list"),
                        vec![t.clone(), place.clone(), r.clone(), p.clone(), i.clone()],
                    ),
                ],
                read: vec![(0, t.clone()), (1, place)],
                ..Way::default()
            },
            stands_on: "list",
            ..ListWay::default()
        }
    };
    // The window by a list of pages.
    let pages = || {
        let place = of("from", r.clone())
            .plus(1, &of("first", r.clone()))
            .plus(1, &p);
        let at = vec![t.clone(), r.clone(), p.clone(), i.clone()];
        let at_place = [at.clone(), vec![place.clone()]].concat();
        ListWay {
            way: Way {
                facts: vec![
                    FactsAt(b("first"), vec![r.clone()]),
                    FactsAt(b("low"), row.clone()),
                    FactsAt(b("table"), vec![in_table.clone()]),
                    FactsAt(b("from"), at),
                    FactsAt(b("taken"), at_place),
                ],
                read: vec![(0, place)],
                ..Way::default()
            },
            stands_on: "taken",
            ..ListWay::default()
        }
    };
    let number = times(each, &p).plus(1, &i);
    // By the places of the block that holds the row: `in_window`, or an entry behind those. The
    // block, its first row and its last are `g`, `t - back` and `t + on`.
    let by_blocks = |in_window: bool| {
        let over = |name: &str| {
            let own = facts.iter().filter(|f| f.about(b(name)).is_some());
            own.filter_map(Fact::over).max()
        };
        let live = |d: usize| match v.bounds[d].terms[..] {
            [(1, VarData::Param(p))] => Some(p.0),
            _ => None,
        };
        let (g, back, on) = (port(MADE_UP), port(MADE_UP + 1), port(MADE_UP + 2));
        let (z, k) = (MADE_UP + 3, MADE_UP + 5);
        let blocks = ListBlocks {
            list: b("list"),
            starts: b("starts"),
            many: over("counts")?,
            rows: over("closed")?,
            n: live(0)?,
            s: live(3)?,
        };
        let first = t.plus(-1, &back);
        let d = back.plus(1, &on);
        let end = t.plus(1, &on);
        let low = of("low", first.clone());
        let in_block = vec![g.clone(), first.clone(), d.clone(), r.clone()];
        let and = |x: &Sum| [in_block.clone(), vec![x.clone()]].concat();
        let long = seen().plus(1, &on);
        let j = match in_window {
            true => times(PAGE, &of("first", r.clone()).plus(1, &p))
                .plus(1, &i)
                .plus(-1, &low),
            false => long.plus(-1, &low).plus(1, &number),
        };
        let at = times(PLACES + 1, &g).plus(1, &j);
        let (front, page, taken) = match in_window {
            true => (0, PAGE, "taken"),
            false => (over("taken")? * PAGE, each, "taken_2"),
        };
        let mut counted = vec![
            Sum::number(blocks.many - 1).plus(-1, &g),
            first.clone(),
            Sum::number(TOGETHER - 1).plus(-1, &d),
            first.plus(-1, &of("starts", r.clone())),
        ];
        counted.extend(blocks.holds(&g, &first, &d));
        let fact = |name: &str, at: &[&Sum]| {
            WayStep::Fact(b(name), at.iter().map(|s| (*s).clone()).collect())
        };
        let zero = Sum::default();
        let mut steps = vec![
            fact("first", &[&r]),
            fact("lens", &[&r]),
            fact("low", &[&t]),
            fact("low", &[&t, &r]),
            fact("low", &[&first]),
            fact("low", &[&first, &r]),
            fact("counts", &[&g]),
            WayStep::Fact(b("counts"), in_block.clone()),
        ];
        match in_window {
            true => steps.push(fact("table", &[&in_table])),
            false => steps.extend([
                fact("table_2", &[&in_table]),
                WayStep::Fact(
                    NO_WORD,
                    [vec![zero.clone()], in_block[..3].to_vec()].concat(),
                ),
                WayStep::Fact(b("starts"), [vec![zero], in_block.clone()].concat()),
                fact("closed", &[&t, &r]),
                fact("closed", &[&end, &r]),
                WayStep::Fact(b("counts"), and(&end)),
                // The block's last row has closed the entry too, so its place is a counted one.
                WayStep::So(add(&of("closed", end.clone()), -1).plus(-1, &number)),
                WayStep::So(add(&of("counts", g.clone()), -1).plus(-1, &j)),
            ]),
        }
        let place = [and(&j), vec![port(z)]].concat();
        let named = add(&of("list", at.clone()), APART * SPAN);
        steps.extend([
            WayStep::InRange(b("list"), at),
            WayStep::Parts {
                of: named.clone(),
                by: SPAN,
                whole: z,
                below: APART + APART,
            },
            WayStep::Fact(b("list"), place.clone()),
            WayStep::Parts {
                of: add(&named, -front).plus(-SPAN, &port(z)),
                by: page,
                whole: k,
                below: over(taken)?,
            },
            WayStep::Fact(
                b(taken),
                [place, vec![port(k), port(k + 1), p.clone(), i.clone()]].concat(),
            ),
        ]);
        Some(ListWay {
            way: Way {
                counted,
                cases: vec![add(&low, -1)],
                steps,
                read: vec![(0, port(k))],
                ..Way::default()
            },
            stands_on: taken,
            row: 1,
            blocks: Some(blocks),
            ..ListWay::default()
        })
    };
    Some(match (kernel, buffer) {
        ("window_attention" | "entries_attention" | "chosen_attention", "pool") => window(),
        ("prompt_entries", _) => by_blocks(buffer == "pool")?,
        ("prompt_chosen" | "prompt_chosen_at_once", "pool") => pages(),
        ("entries_attention", "pool_2") => ListWay {
            way: Way {
                facts: vec![
                    FactsAt(b("table_2"), vec![in_table.clone()]),
                    FactsAt(b("list_2"), vec![t.clone(), r, p, i]),
                ],
                read: vec![(0, t), (1, number)],
                ..Way::default()
            },
            stands_on: "list_2",
            ..ListWay::default()
        },
        // Of the places of a choice as many count as there are entries, and an entry that none of
        // them names does not.
        ("chosen_attention", "pool_2") => {
            let c = port(MADE_UP);
            let chosen = of("choice", times(CHOSEN, &t).plus(1, &c));
            let closed = of("closed", t.clone());
            let same = chosen.plus(-1, &number);
            ListWay {
                way: Way {
                    counted: vec![
                        Sum::number(CHOSEN - 1).plus(-1, &c),
                        add(&closed, -1).plus(-1, &c),
                        same.clone(),
                        times(-1, &same),
                    ],
                    cases: vec![add(&seen(), -BLOCK * CHOSEN)],
                    facts: vec![
                        FactsAt(b("table_2"), vec![in_table.clone()]),
                        FactsAt(b("closed"), row.clone()),
                        FactsAt(b("counts_2"), row.clone()),
                        FactsAt(b("list_2"), vec![t.clone(), c.clone(), r, p, i]),
                    ],
                    read: vec![(0, t.clone()), (1, c.clone())],
                    enough: vec![add(&of("counts_2", t), -1).plus(-1, &c)],
                    ..Way::default()
                },
                stands_on: "list_2",
                not_all_count: true,
                count: Some("counts_2"),
                ..ListWay::default()
            }
        }
        // The entries on each `parts`-th page from page `nth` on.
        ("index_choice" | "index_choice_many", "pool") => {
            let op = x.ops.iter().find(|o| o.id == "coral/block-choice-part")?;
            let [.., Some(_), Some(parts), Some(nth)] = op.words[..] else {
                return None;
            };
            let (parts, nth) = (i128::from(parts), i128::from(nth));
            let q = port(MADE_UP);
            let share = TABLE / parts;
            let own = p.plus(-parts, &q).plus(1, &Sum::number(-nth));
            let page = of("pages_of", times(share, &t).plus(1, &q));
            ListWay {
                way: Way {
                    counted: vec![
                        Sum::number(share - 1).plus(-1, &q),
                        own.clone(),
                        times(-1, &own),
                    ],
                    facts: vec![
                        FactsAt(b("closed"), row.clone()),
                        FactsAt(
                            b("pages_of"),
                            vec![t.clone(), r.clone(), q.clone(), p.clone()],
                        ),
                        FactsAt(b("held"), vec![t.clone(), r, q.clone(), i.clone()]),
                    ],
                    instead: Some((Atom::Word(b("table"), 0, in_table), page)),
                    enough: vec![add(&of("held", t), -1).plus(-each, &q).plus(-1, &i)],
                    ..Way::default()
                },
                stands_on: "pages_of",
                not_all_count: true,
                count: Some("held"),
                ..ListWay::default()
            }
        }
        _ => return None,
    })
}
