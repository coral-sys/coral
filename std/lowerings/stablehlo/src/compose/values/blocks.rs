//! DeepSeek-V4's attention over the last rows that a request has kept (`coral/attend-blocks`), and
//! over entries of its closed blocks beside them, all or those that a row has taken
//! (`coral/attend-taken-blocks`): the ports as the reads and the softmax of
//! [`crate::emit::blocks`].
use super::super::kept::{By, Holds, KeptRun};
use super::super::pool::{Ends, Tables as PoolTables};
use super::super::unit::{Reads, Source};
use super::own_rows::GoesOn;
use super::Program;
use crate::emit::blocks::codes::Entries;
use crate::emit::blocks::groups::SeatLists;
use crate::emit::blocks::kept::{BlockQuestion, Far, KeptForm, Which};
use crate::emit::blocks::window::attended;
use crate::emit::reads::Requests;
use crate::emit::OperatorInput;
use crate::ir::{Element, Val};
use crate::why::EmitError;
use coral_plan_schema::data::{BodyNodeWire, OperandWire};

/// The parts of the rows that one attention reads: codes and scales in one pool, the rest in
/// another.
struct Parts<'a, 'o> {
    codes: &'a KeptRun,
    scales: &'a KeptRun,
    turned: &'a KeptRun,
    /// What the codes, the scales and the rest go on with behind the rows from before the step,
    /// where this program makes and stores the step's own rows.
    own: Option<[GoesOn<'o>; 3]>,
}

/// How an attention's words lay out a kept row.
#[derive(Clone, Copy)]
struct Laid {
    width: u64,
    turned: u64,
    group: u64,
}

impl<'a> Program<'a> {
    /// The run of kept rows that an operand is, and the program's own that follow.
    pub(super) fn kept_run<'o>(
        &self,
        o: &'o OperandWire,
    ) -> Result<(&'a KeptRun, Option<GoesOn<'o>>), EmitError> {
        let other = "an attention over something other than rows that were kept";
        let other = || self.unit.no(other);
        let (port, own) = match o {
            OperandWire::Extended {
                init,
                body,
                count,
                own,
            } => {
                let body = *body;
                (*init as usize, Some(GoesOn { body, count, own }))
            }
            _ => match self.unit.source(o, self.body.len())? {
                Source::Port(i) => (i, None),
                Source::Body(_) => return Err(other()),
            },
        };
        let port = self.ranks.ports.get(port).copied().flatten();
        match &self.said.reads[port.ok_or_else(other)?] {
            Reads::Kept(k) => Ok((k, own)),
            _ => Err(other()),
        }
    }

    /// The parts of the rows that three operands are: codes and scales side by side in one pool,
    /// the rest in another, all of the same positions.
    fn parts<'o>(&self, laid: Laid, of: &'o [OperandWire]) -> Result<Parts<'a, 'o>, EmitError> {
        let [codes, scales, turned] = of else {
            return Err(self.unit.no("an attention with other operands than it has"));
        };
        let (codes, own_codes) = self.kept_run(codes)?;
        let (scales, own_scales) = self.kept_run(scales)?;
        let (turned, own_turned) = self.kept_run(turned)?;
        let no = |why| Err(self.unit.view(codes.buffer)(why));
        let own = match (own_codes, own_scales, own_turned) {
            (None, None, None) => None,
            (Some(codes), Some(scales), Some(turned)) => Some([codes, scales, turned]),
            _ => return no("a kept row of which the step makes some parts and not the others"),
        };
        let holds = [codes, scales, turned].map(|k| k.holds);
        if holds != [Holds::Codes, Holds::Scales, Holds::Numbers] || codes.buffer != scales.buffer {
            return no(
                "an attention over other parts of a kept row than codes, scales and numbers",
            );
        }
        let one = |k: &KeptRun| (&k.by, k.run.positions) == (&codes.by, codes.run.positions);
        if ![scales, turned].into_iter().all(one) {
            return no("the parts of a kept row are not read by the same tables");
        }
        // The text reads whole positions: the codes first, the scales behind them, and bytes that
        // no port names. What is left of a row of bytes is as long as the turned numbers.
        let (c, s, t) = (codes.run, scales.run, turned.run);
        let lies = c.position == s.position
            && c.position == laid.width
            && (c.first, s.first, t.first) == (0, c.count, 0)
            && s.first + s.count <= s.position
            && t.position == t.count * t.number;
        let sizes = laid.group > 0
            && c.count % laid.group == 0
            && s.count == c.count / laid.group
            && t.count == laid.turned
            && c.count.checked_add(t.count) == Some(laid.width);
        if !lies || !sizes {
            return no("a kept row whose parts lie otherwise than the attention's text reads them");
        }
        Ok(Parts {
            codes,
            scales,
            turned,
            own,
        })
    }

    /// The pool of codes and that of turned numbers as an attention through a window finds them:
    /// as they are where each row reads up to its own place, and with the step's own rows in them
    /// where the program makes these.
    fn window_pools(
        &mut self,
        parts: &Parts<'a, '_>,
        (tables, ends): (&PoolTables, Ends),
    ) -> Result<[Val; 2], EmitError> {
        let unit = self.unit;
        let pools = [parts.codes.buffer, parts.turned.buffer];
        let [codes, scales, turned] = match (ends, parts.own) {
            (Ends::AtItsOwn, None) => {
                return Ok([self.input(pools[0])?, self.input(pools[1])?]);
            }
            (Ends::BeforeTheStep, Some(own)) => own,
            _ => {
                return Err(unit.view(parts.codes.buffer)(
                    "an attention that has its step's rows twice or not at all",
                ))
            }
        };
        let coded = self.stores_kept_rows(parts.codes, tables, codes)?;
        self.stores_kept_rows(parts.scales, tables, scales)?;
        let rest = self.stores_kept_rows(parts.turned, tables, turned)?;
        Ok([
            self.left(pools[0], coded, unit.array(pools[0])?)?,
            self.left(pools[1], rest, unit.array(pools[1])?)?,
        ])
    }

    /// How many entries a row has taken at the most: a word of the choice that says which. **No
    /// fact of a launch can say it**, nor that every entry taken is one of a closed block, for the
    /// truths are made on the chips. So the choice has to stand beside the attention in one unit.
    fn most_taken(&self, taken: &OperandWire) -> Result<u64, EmitError> {
        let unit = self.unit;
        let why = "entries that a row has taken, and no choice beside them that says how many";
        let Source::Body(at) = unit.source(taken, self.body.len())? else {
            return Err(unit.no(why));
        };
        let choice = unit.operator(unit.contract.body[at].op)?;
        match (&choice.id[..], &choice.attributes[..]) {
            ("coral/choice-by-scores", [_, most, _, _]) => Ok(*most),
            _ => Err(unit.no(why)),
        }
    }

    /// The entries that an attention reads beside its window. `taken` is the operand that names
    /// those of each row, where it does not read all.
    fn far(
        &mut self,
        (laid, truths): (Laid, u64),
        of: &[OperandWire],
        taken: Option<&OperandWire>,
    ) -> Result<Far, EmitError> {
        let unit = self.unit;
        let parts = self.parts(laid, of)?;
        let pools = [parts.codes.buffer, parts.turned.buffer];
        let ([pages, starts], closed, [coded, turned]) = match (&parts.codes.by, parts.own) {
            (By::Closed(c), None) => {
                let pools = [self.input(pools[0])?, self.input(pools[1])?];
                ([c.pages, c.starts], c.closed, pools)
            }
            // The step's own entries are stored before any is read.
            (By::Before(b), Some([codes, scales, rest])) => {
                let (coded, closed) = self.stores_entries(parts.codes, b, codes)?;
                self.stores_entries(parts.scales, b, scales)?;
                let (turned, again) = self.stores_entries(parts.turned, b, rest)?;
                if again != closed {
                    return Err(unit.no("the parts of an entry are counted by two tables"));
                }
                let pools = [
                    self.left(pools[0], coded, unit.array(pools[0])?)?,
                    self.left(pools[1], turned, unit.array(pools[1])?)?,
                ];
                ([b.pages, b.starts], closed, pools)
            }
            (By::Window(..), _) => {
                return Err(unit.no("entries that are read through a window"));
            }
            _ => {
                return Err(unit.view(pools[0])(
                    "an attention that has its step's entries twice or not at all",
                ))
            }
        };
        let run = parts.codes.run;
        let shape = &unit.array(pages)?.shape;
        let requests = unit.array(starts)?.shape[0] - 1;
        let listed = shape[1];
        let lists = self.input(pages)?;
        let lists = self.part(lists, 0, 0, requests)?;
        // A pool of one entry a page may have no side for it; the text reads the lines of a page.
        let [coded, turned] = {
            let of = |k: &KeptRun| k.run.position / k.run.number;
            let wide = [of(parts.codes), of(parts.turned)];
            let held = unit.array(pools[0])?.shape[0];
            let mut pages_of = |pool: Val, wide: u64| match self.b.shape(pool).len() {
                2 => self.b.reshape(pool, &[held, run.positions, wide]),
                _ => Ok(pool),
            };
            [pages_of(coded, wide[0])?, pages_of(turned, wide[1])?]
        };
        let entries = Entries {
            coded,
            turned,
            page: run.positions,
            wide: run.position,
            codes: run.count,
            group: laid.group,
        };
        let rows = self.said.rows;
        let which = match taken {
            None => {
                let closed = self.input(closed)?;
                Which::Closed(self.part(closed, 0, 0, rows)?)
            }
            Some(taken) => {
                let OperatorInput::Rows(words) = self.value(taken)? else {
                    return Err(unit.no("the same entries for every row"));
                };
                let own = self.b.element(words) == Element::U32;
                if !own || self.b.shape(words) != [rows, truths] || truths != listed {
                    return Err(
                        unit.no("not a word of truths for each page of a request's entries")
                    );
                }
                let most = self.most_taken(taken)?;
                Which::Taken { words, most }
            }
        };
        Ok(Far {
            entries,
            lists,
            which,
        })
    }

    /// The attention of each row's queries over the last positions of its request, and over
    /// entries.
    pub(super) fn attend_blocks(
        &mut self,
        id: &str,
        words: &[u64],
        node: &BodyNodeWire,
    ) -> Result<OperatorInput, EmitError> {
        let unit = self.unit;
        let other = "an attention over blocks with other words or operands than it has";
        let other = || unit.no(other);
        // How long the blocks are changes nothing in the text: a port has the entries themselves.
        let &[heads, width, turned, group, window, block, truths, _] = words else {
            return Err(other());
        };
        let laid = Laid {
            width,
            turned,
            group,
        };
        let ([query, sink], rest) = node.args.split_at_checked(2).ok_or_else(other)? else {
            return Err(other());
        };
        let (near, far, taken) = match (id, rest.len(), block, truths) {
            ("coral/attend-blocks", 3, 0, 0) => (rest, None, None),
            ("coral/attend-blocks", 6, 1.., 0) => (&rest[..3], Some(&rest[3..]), None),
            ("coral/attend-taken-blocks", 7, 1.., 1..) => {
                (&rest[..3], Some(&rest[3..6]), Some(&rest[6]))
            }
            _ => return Err(other()),
        };
        let parts = self.parts(laid, near)?;
        let By::Window(tables, ends) = &parts.codes.by else {
            return Err(unit.no("an attention over a window that is none"));
        };
        if tables.window.map(|w| w.size) != Some(window) {
            return Err(unit.view(parts.codes.buffer)(
                "an attention whose window is another than that of the positions that it is given",
            ));
        }
        let [coded, turned] = self.window_pools(&parts, (tables, *ends))?;
        let (given, sink) = self.asks(query, sink)?;
        // The entries' own text stands behind the queries by heads.
        let (query, far) = match far {
            Some(of) => {
                let by_heads = self.b.reshape(given, &[self.said.rows, heads, width])?;
                (by_heads, Some(self.far((laid, truths), of, taken)?))
            }
            None => (given, None),
        };
        let rows = self.said.rows;
        // The text of the window alone lays its queries, cuts the lists and the seats itself, each
        // where the text has had it since it was settled.
        let of = match far {
            Some(_) => self.requests(tables)?,
            None => Requests {
                starts: self.input(tables.starts)?,
                lens: self.input(tables.lens)?,
                lists: self.input(tables.pages)?,
            },
        };
        let run = parts.codes.run;
        let asked = BlockQuestion {
            query,
            sink,
            kept: KeptForm::Coded {
                coded,
                position: run.position,
                codes: run.count,
                group,
                turned,
            },
            window,
            page: run.positions,
            far,
        };
        let seats = match self.said.grouped {
            None => None,
            Some(g) => {
                let tables = SeatLists {
                    group_start: self.input(g.group_start)?,
                    alone: self.input(g.single)?,
                    seat: self.input(g.seat)?,
                };
                Some((tables, g.many))
            }
        };
        let made = attended(&mut self.b, (words, given), of, asked, seats)?;
        Ok(OperatorInput::Rows(made))
    }

    /// The tables by which a row finds the positions of its window.
    pub(super) fn requests(&mut self, tables: &PoolTables) -> Result<Requests, EmitError> {
        let requests = self.unit.array(tables.lens)?.shape[0];
        let lists = self.input(tables.pages)?;
        Ok(Requests {
            starts: self.input(tables.starts)?,
            lens: self.input(tables.lens)?,
            lists: self.part(lists, 0, 0, requests)?,
        })
    }

    /// The queries, a row's heads one behind the other, and the sinks.
    fn asks(&mut self, query: &OperandWire, sink: &OperandWire) -> Result<(Val, Val), EmitError> {
        let (OperatorInput::Rows(query), OperatorInput::Flat(sink)) =
            (self.value(query)?, self.value(sink)?)
        else {
            let why = "an attention whose queries are no rows, or whose sinks are";
            return Err(self.unit.no(why));
        };
        if self.b.element(query) != Element::Bf16 || self.b.element(sink) != Element::F32 {
            let why = "an attention of queries or sinks in another format";
            return Err(self.unit.no(why));
        }
        Ok((query, sink))
    }
}
