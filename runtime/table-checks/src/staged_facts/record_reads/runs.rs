//! **The lists of blocks that a plan's kernels read, found in its facts**
//! (`InboxReadWalk::find_runs`): where their tables lie, how many runs and places they have, and
//! how many batch tokens a block has. A fact in another form than those of `record_run_facts` gives
//! no table, so its words have no writer, and verified startup refuses the plan.
//!
//! Refused by name: runs that are not those of a store's starts; half an equality; a list whose
//! first begin is not said to be 0, or whose last block is not said to have a place; two facts that
//! disagree about one table; two tables that share a byte; and a list that a step of the class
//! could overrun. **What a record's block holds is not judged here**: the facts are evaluated on
//! the block that the writer fills (`record_write_runs`).
use super::super::record_run_facts::{run_fact, RunFact};
use super::super::record_write_runs::{RunList, RunTable, ListWord, RunsWritePlan};
use super::super::record_write_states::StateWritePlan;
use super::super::record_writer::{BlocksCause, CellsWritePlan, WriterFault};
use super::{contract_of, Filled, InboxReadWalk};
use coral_plan_ir::data::{kind_width, AssertData, DeploymentData};
use coral_plan_ir::terms::kind_eq;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::super::record_write_runs::{table_word, tables_have},
    super::{is_filled, lemma_filled_more},
    coral_plan_ir::bounds::input_bounds_ok,
    coral_spec::execution::memory::word_width,
};

verus! {

/// A list of blocks as the facts state it: its table of begins, and which halves of the fact about
/// its size were seen.
#[derive(Clone, Copy)]
struct ListFound {
    at: usize,
    kind: WordKindData,
    runs: u32,
    block: u64,
    /// Where the store's starts lie, and their kind.
    starts: (usize, WordKindData),
    up: bool,
    down: bool,
    /// Which halves of "the first begin is 0" were seen.
    zero_up: bool,
    zero_down: bool,
    /// The least number of places that a fact says is enough.
    enough: Option<u64>,
}

/// A table of a list, the byte after its last word, which halves of the fact about its places were
/// seen, and whether a fact says what it holds after the last block.
struct ColumnFound {
    table: RunTable,
    end: usize,
    up: bool,
    down: bool,
    past_set: bool,
}

/// What `find_runs` has found so far.
struct FoundRunLists {
    lists: Vec<ListFound>,
    columns: Vec<ColumnFound>,
}

/// One of the plan's stores has its requests' starts at byte `at` of the block, for a class of
/// `runs` batched requests.
fn starts_there(
    recurrent_states: &[StateWritePlan],
    at: usize,
    kind: WordKindData,
    runs: u64,
) -> (r: bool) {
    let mut i: usize = 0;
    while i < recurrent_states.len()
        decreases recurrent_states@.len() - i,
    {
        if let Some((from, own)) = recurrent_states[i].starts_at {
            if from == at && kind_eq(&own, &kind) && recurrent_states[i].requests as u64 == runs {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Whether two tables have no byte in common: one ends before the other begins, or their words
/// alternate at one common step.
fn no_byte_shared(x: &RunTable, x_end: usize, y: &RunTable, y_end: usize) -> (r: bool) {
    if x_end <= y.at || y_end <= x.at {
        return true;
    }
    let (first, second) = if x.at <= y.at {
        (x, y)
    } else {
        (y, x)
    };
    if x.step != y.step || x.step == 0 {
        return false;
    }
    let off = ((second.at - first.at) % x.step) as u64;
    kind_width(&first.kind) <= off && kind_width(&second.kind) <= x.step as u64 - off
}

/// The refusal of a list one of whose tables begins at byte `at`.
fn wrong_list(at: usize, cause: BlocksCause) -> (r: Result<(), WriterFault>) {
    Err(WriterFault::Blocks { at, cause })
}

impl FoundRunLists {
    /// The list whose begins lie at byte `at`.
    fn list_at(&self, at: usize) -> (r: Option<usize>)
        ensures
            r matches Some(i) ==> i < self.lists@.len(),
    {
        let mut i: usize = 0;
        while i < self.lists.len()
            decreases self.lists@.len() - i,
        {
            if self.lists[i].at == at {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// The list whose begins lie at byte `at` and are words of kind `kind`. A fact that reads them
    /// as words of another kind speaks only of a part of each, so it says nothing about the list.
    fn list_of(&self, at: usize, kind: &WordKindData) -> (r: Option<usize>)
        ensures
            r matches Some(i) ==> i < self.lists@.len(),
    {
        match self.list_at(at) {
            Some(i) if kind_eq(&self.lists[i].kind, kind) => Some(i),
            _ => None,
        }
    }

    /// The table that begins at byte `at`.
    fn column_at(&self, at: usize) -> (r: Option<usize>)
        ensures
            r matches Some(i) ==> i < self.columns@.len(),
    {
        let mut i: usize = 0;
        while i < self.columns.len()
            decreases self.columns@.len() - i,
        {
            if self.columns[i].table.at == at {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Adds a list, or the other half of one. Two facts about one table of begins have to agree.
    fn add_list(&mut self, x: ListFound) -> (r: Result<(), WriterFault>) {
        let Some(i) = self.list_at(x.at) else {
            self.lists.push(x);
            return Ok(());
        };
        let l = &self.lists[i];
        if l.block != x.block || l.runs != x.runs || l.starts.0 != x.starts.0 || !kind_eq(
            &l.kind,
            &x.kind,
        ) || !kind_eq(&l.starts.1, &x.starts.1) {
            return wrong_list(x.at, BlocksCause::Twice);
        }
        let (up, down) = (l.up || x.up, l.down || x.down);
        self.lists.set(i, ListFound { up, down, ..x });
        Ok(())
    }

    /// Records one half of the fact that the word at byte `at` is 0. If the word is no list's first
    /// begin, the fact is ignored.
    fn add_first(&mut self, at: usize, kind: &WordKindData, up: bool) {
        if let Some(i) = self.list_of(at, kind) {
            let l = self.lists[i];
            self.lists.set(
                i,
                ListFound { zero_up: l.zero_up || up, zero_down: l.zero_down || !up, ..l },
            );
        }
    }

    /// Records that no block lies after place `most`. The fact speaks of the last begin, which lies
    /// at byte `at`, or, with `by_run`, of each run: `by_run` has the batch tokens of a block, the
    /// number of runs and where their starts lie, and `at` is then the first byte of the begins. A
    /// fact about fewer runs, or about other starts, is ignored.
    fn add_last(
        &mut self,
        at: usize,
        kind: &WordKindData,
        by_run: Option<(u64, u64, (usize, WordKindData))>,
        most: u64,
    ) {
        let mut i: usize = 0;
        while i < self.lists.len()
            decreases self.lists@.len() - i,
        {
            let l = self.lists[i];
            let own = match by_run {
                Some((block, runs, starts)) => l.at == at && l.block == block && l.runs as u64
                    == runs && l.starts.0 == starts.0 && kind_eq(&l.starts.1, &starts.1),
                None => at >= l.at && Some(at - l.at) == (l.runs as usize).checked_mul(
                    kind_width(&l.kind) as usize,
                ),
            };
            let less = match l.enough {
                Some(n) => most < n,
                None => true,
            };
            if own && less && kind_eq(&l.kind, kind) {
                self.lists.set(i, ListFound { enough: Some(most), ..l });
            }
            i += 1;
        }
    }

    /// Adds a table, or the other half of what is said of one. Two facts about one table have to
    /// agree.
    fn add_column(&mut self, x: ColumnFound) -> (r: Result<(), WriterFault>) {
        let Some(i) = self.column_at(x.table.at) else {
            self.columns.push(x);
            return Ok(());
        };
        let (c, t) = (&self.columns[i], &self.columns[i].table);
        let word =
            matches!((t.word, x.table.word), (ListWord::Run, ListWord::Run) | (ListWord::Block, ListWord::Block));
        if t.list != x.table.list || t.step != x.table.step || t.n != x.table.n || !kind_eq(
            &t.kind,
            &x.table.kind,
        ) || !word {
            return wrong_list(x.table.at, BlocksCause::Twice);
        }
        let (up, down) = (c.up || x.up, c.down || x.down);
        self.columns.set(i, ColumnFound { up, down, ..x });
        Ok(())
    }

    /// Records what the table at byte `at` holds after the last block: `past`, or `past` more than
    /// the word `plus`. The word at byte `end.0`, of kind `end.1`, gives the first place after the
    /// last block. A fact about a table of no list, or about another place than the one after the
    /// list's last block, is ignored.
    fn add_past(
        &mut self,
        at: usize,
        step: usize,
        places: u64,
        end: (usize, WordKindData),
        past: i64,
        plus: Option<(usize, WordKindData)>,
    ) -> (r: Result<(), WriterFault>) {
        let Some(i) = self.column_at(at) else {
            return Ok(());
        };
        let list = self.columns[i].table.list;
        if list >= self.lists.len() {
            return Ok(());
        }
        let l = &self.lists[list];
        let width = kind_width(&l.kind) as usize;
        if l.at.checked_add(
            match (l.runs as usize).checked_mul(width) {
                Some(n) => n,
                None => return Ok(()),
            },
        ) != Some(end.0) || !kind_eq(&l.kind, &end.1) {
            return Ok(());
        }
        let plus = match plus {
            None => None,
            Some((p, kind)) => {
                let run = if p >= l.at {
                    (p - l.at) / width
                } else {
                    return Ok(());
                };
                if run.checked_mul(width) != Some(p - l.at) || run > l.runs as usize || !kind_eq(
                    &kind,
                    &l.kind,
                ) {
                    return Ok(());
                }
                Some(run as u32)
            },
        };
        let c = &self.columns[i];
        let new = RunTable { past, plus, ..c.table };
        let one = c.table.past == past && match (c.table.plus, plus) {
            (None, None) => true,
            (Some(x), Some(y)) => x == y,
            _ => false,
        };
        if step != c.table.step || places != c.table.n as u64 || c.past_set && !one {
            return wrong_list(at, BlocksCause::Twice);
        }
        self.columns.set(
            i,
            ColumnFound { table: new, end: c.end, up: c.up, down: c.down, past_set: true },
        );
        Ok(())
    }

    /// The lists and their tables, if each fact has both its halves, no two tables share a byte,
    /// and each list has a place for every block that the class's batch tokens can fill in its
    /// runs. A run has at most one block that is not full.
    fn finish(&self, cells: &[CellsWritePlan]) -> (r: Result<RunsWritePlan, WriterFault>) {
        let mut p = RunsWritePlan { lists: Vec::new(), tables: Vec::new() };
        let mut ends: Vec<usize> = Vec::new();
        let mut i: usize = 0;
        while i < self.lists.len()
            invariant
                p.tables@.len() == ends@.len(),
            decreases self.lists@.len() - i,
        {
            let l = &self.lists[i];
            if !l.up || !l.down {
                return Err(WriterFault::Blocks { at: l.at, cause: BlocksCause::Half });
            }
            if !l.zero_up || !l.zero_down {
                return Err(WriterFault::Blocks { at: l.at, cause: BlocksCause::First });
            }
            let mut places: u32 = u32::MAX;
            let mut j: usize = 0;
            while j < self.columns.len()
                invariant
                    p.tables@.len() == ends@.len(),
                decreases self.columns@.len() - j,
            {
                let c = &self.columns[j];
                if c.table.list == i {
                    if !c.up || !c.down {
                        return Err(
                            WriterFault::Blocks { at: c.table.at, cause: BlocksCause::Half },
                        );
                    }
                    if c.table.n < places {
                        places = c.table.n;
                    }
                    p.tables.push(c.table);
                    ends.push(c.end);
                }
                j += 1;
            }
            let said = match l.enough {
                Some(n) => n <= places as u64,
                None => false,
            };
            if !said {
                return Err(WriterFault::Blocks { at: l.at, cause: BlocksCause::Last });
            }
            let mut c: usize = 0;
            while c < cells.len()
                decreases cells@.len() - c,
            {
                // The most blocks: all batch tokens in full blocks, but for the last block of each
                // run, which may have only one.
                let most = most_blocks(cells[c].tokens, l.runs, l.block);
                if most > places as u64 {
                    return Err(
                        WriterFault::Blocks {
                            at: l.at,
                            cause: BlocksCause::Places { most, places: places as u64 },
                        },
                    );
                }
                c += 1;
            }
            let (width, n) = (kind_width(&l.kind) as usize, l.runs as u64 + 1);
            let end = match n.checked_mul(width as u64) {
                Some(len) if len <= (usize::MAX - l.at) as u64 => l.at + len as usize,
                _ => return Err(WriterFault::Blocks { at: l.at, cause: BlocksCause::Twice }),
            };
            if n > u32::MAX as u64 {
                return Err(WriterFault::Blocks { at: l.at, cause: BlocksCause::Twice });
            }
            p.tables.push(
                RunTable {
                    list: i,
                    word: ListWord::Begins,
                    at: l.at,
                    step: width,
                    kind: l.kind,
                    n: n as u32,
                    past: 0,
                    plus: None,
                },
            );
            ends.push(end);
            p.lists.push(RunList { runs: l.runs, block: l.block, places });
            i += 1;
        }
        let mut x: usize = 0;
        while x < p.tables.len()
            invariant
                p.tables@.len() == ends@.len(),
            decreases p.tables@.len() - x,
        {
            let mut y: usize = 0;
            while y < x
                invariant
                    y <= x < p.tables@.len() == ends@.len(),
                decreases x - y,
            {
                if !no_byte_shared(&p.tables[x], ends[x], &p.tables[y], ends[y]) {
                    return Err(
                        WriterFault::Blocks { at: p.tables[x].at, cause: BlocksCause::Twice },
                    );
                }
                y += 1;
            }
            x += 1;
        }
        Ok(p)
    }
}

/// The most blocks of `block` batch tokens that `rows` batch tokens in at most `runs` runs can
/// fill, or the largest `u64`. Each run has at most one block that is not full.
fn most_blocks(requests: u32, runs: u32, block: u64) -> (r: u64) {
    if block == 0 {
        return u64::MAX;
    }
    match (block - 1).checked_mul(runs as u64) {
        Some(more) => match more.checked_add(requests as u64) {
            Some(all) => all / block,
            None => u64::MAX,
        },
        None => u64::MAX,
    }
}

impl InboxReadWalk<'_> {
    /// Records what fact `a` says about a list of blocks. The facts about sizes are read first
    /// (`round` 0), then those about the first begins, the last blocks and the places (1), then
    /// those about what comes after the last block (2). `recurrent_states`: the plan's stores,
    /// whose starts give the only runs that the writer knows.
    fn add_run(
        &self,
        a: &AssertData,
        round: u8,
        recurrent_states: &[StateWritePlan],
        f: &mut FoundRunLists,
    ) -> (r: Result<(), WriterFault>) {
        match (run_fact(a), round) {
            (Some(RunFact::Size { begins, starts, runs, block, is_upper_half }), 0) => {
                let (Some((at, _, end)), Some(from)) = (
                    self.table_at(begins, 1, runs.saturating_add(1)),
                    self.place_of(starts),
                ) else {
                    return Ok(());
                };
                if end < at || self.taken(at, (end - at) as u64) {
                    return Ok(());
                }
                if runs > u32::MAX as u64 || !starts_there(
                    recurrent_states,
                    from,
                    starts.kind,
                    runs,
                ) {
                    return wrong_list(at, BlocksCause::Runs);
                }
                f.add_list(
                    ListFound {
                        at,
                        kind: begins.kind,
                        runs: runs as u32,
                        block,
                        starts: (from, starts.kind),
                        up: is_upper_half,
                        down: !is_upper_half,
                        zero_up: false,
                        zero_down: false,
                        enough: None,
                    },
                )
            },
            (Some(RunFact::First { begins, is_upper_half }), 1) => {
                if let Some(at) = self.place_of(begins) {
                    f.add_first(at, &begins.kind, is_upper_half);
                }
                Ok(())
            },
            (Some(RunFact::Last { end, by_run, most }), 1) => {
                let Some(at) = self.place_of(end) else {
                    return Ok(());
                };
                let by_run = match by_run {
                    None => None,
                    Some(x) => match self.place_of(x.starts) {
                        Some(from) => Some((x.block, x.runs, (from, x.starts.kind))),
                        None => return Ok(()),
                    },
                };
                f.add_last(at, &end.kind, by_run, most);
                Ok(())
            },
            (
                Some(RunFact::Place { column, step, places, runs, begins, counts, is_upper_half }),
                1,
            ) => {
                let (Some((at, by, end)), Some(from)) = (
                    self.table_at(column, step, places),
                    self.place_of(begins),
                ) else {
                    return Ok(());
                };
                match f.list_of(from, &begins.kind) {
                    Some(list) if f.lists[list].runs as u64 == runs && places <= u32::MAX as u64
                        && at <= end && !self.taken(at, (end - at) as u64) => {
                        let table = RunTable {
                            list,
                            word: if counts {
                                ListWord::Block
                            } else {
                                ListWord::Run
                            },
                            at,
                            step: by,
                            kind: column.kind,
                            n: places as u32,
                            past: -1,
                            plus: None,
                        };
                        f.add_column(
                            ColumnFound {
                                table,
                                end,
                                up: is_upper_half,
                                down: !is_upper_half,
                                past_set: false,
                            },
                        )
                    },
                    _ => Ok(()),
                }
            },
            (Some(RunFact::Past { column, step, places, end, past, plus }), 2) => {
                let (Some((at, by, _)), Some(from)) = (
                    self.table_at(column, step, places),
                    self.place_of(end),
                ) else {
                    return Ok(());
                };
                let plus = match plus {
                    None => None,
                    Some(w) => match self.place_of(w) {
                        Some(p) => Some((p, w.kind)),
                        None => return Ok(()),
                    },
                };
                f.add_past(at, by, places, (from, end.kind), past, plus)
            },
            _ => Ok(()),
        }
    }

    /// **Finds the lists of blocks that the kernels of plan `q` read**, from the facts of all its
    /// events. From here on the bytes of their tables count as filled. `cells`: the tables of its
    /// stores of pages, which say how many batch tokens the class has; without them only a record's
    /// own check says whether its blocks have places.
    ///
    /// Refused by name: a negative number that is said to be 0 or more (`Never`); and as `Blocks`,
    /// half an equality, no fact that the first begin is 0 or that the last block has a place, two
    /// facts that disagree, two tables that share a byte, and a list that a step of the class could
    /// overrun.
    pub(super) fn find_runs(
        &mut self,
        d: &DeploymentData,
        q: usize,
        recurrent_states: &[StateWritePlan],
        cells: &[CellsWritePlan],
    ) -> (r: Result<RunsWritePlan, WriterFault>)
        requires
            input_bounds_ok(*d),
            q < d.plans@.len(),
    {
        let units = &d.plans[q].units;
        let mut f = FoundRunLists { lists: Vec::new(), columns: Vec::new() };
        let mut round: u8 = 0;
        while round < 3
            invariant
                input_bounds_ok(*d),
                q < d.plans@.len(),
                *units == d.plans@[q as int].units,
            decreases 3 - round,
        {
            let mut u: usize = 0;
            while u < units.len()
                invariant
                    input_bounds_ok(*d),
                    q < d.plans@.len(),
                    *units == d.plans@[q as int].units,
                decreases units@.len() - u,
            {
                let k = contract_of(d, q, u);
                let mut j: usize = 0;
                while j < k.events.len()
                    decreases k.events@.len() - j,
                {
                    self.add_runs(
                        k.events[j].int_pre.as_slice(),
                        u,
                        round,
                        recurrent_states,
                        &mut f,
                    )?;
                    self.add_runs(
                        k.events[j].int_post.as_slice(),
                        u,
                        round,
                        recurrent_states,
                        &mut f,
                    )?;
                    j += 1;
                }
                u += 1;
            }
            // Without a list, no fact can name a place of one.
            if f.lists.is_empty() {
                break;
            }
            round += 1;
        }
        let p = f.finish(cells)?;
        if !push_tables(&mut self.spans, p.tables.as_slice()) {
            return Err(WriterFault::Blocks { at: 0, cause: BlocksCause::Twice });
        }
        Ok(p)
    }

    /// `add_run` for each fact of a list of facts, those of unit `unit`.
    fn add_runs(
        &self,
        xs: &[AssertData],
        unit: usize,
        round: u8,
        recurrent_states: &[StateWritePlan],
        f: &mut FoundRunLists,
    ) -> (r: Result<(), WriterFault>) {
        let mut i: usize = 0;
        while i < xs.len()
            decreases xs@.len() - i,
        {
            if let (0, Some(RunFact::Never)) = (round, run_fact(&xs[i])) {
                return Err(WriterFault::Never { unit });
            }
            self.add_run(&xs[i], round, recurrent_states, f)?;
            i += 1;
        }
        Ok(())
    }
}

/// Adds the words of the lists of blocks: **the bytes that count as filled for them are exactly
/// those that their writer writes** (`tables_have`). `false`: the words of a table share bytes, or
/// its end does not fit a `usize`.
fn push_tables(spans: &mut Vec<Filled>, ts: &[RunTable]) -> (r: bool)
    ensures
        r ==> forall|b: int| #[trigger]
            is_filled(final(spans)@, b) <==> is_filled(old(spans)@, b) || tables_have(
                ts@,
                ts@.len() as int,
                b,
            ),
{
    let mut j: usize = 0;
    assert(forall|b: int| !#[trigger] tables_have(ts@, 0, b)) by {
        reveal(tables_have);
    }
    while j < ts.len()
        invariant
            j <= ts@.len(),
            forall|b: int| #[trigger]
                is_filled(spans@, b) <==> is_filled(old(spans)@, b) || tables_have(
                    ts@,
                    j as int,
                    b,
                ),
        decreases ts@.len() - j,
    {
        let (t, len) = (&ts[j], kind_width(&ts[j].kind) as usize);
        if t.step < len {
            return false;
        }
        let to = match (t.n as u64).checked_mul(t.step as u64) {
            Some(n) if n <= (usize::MAX - t.at) as u64 => t.at + n as usize,
            _ => return false,
        };
        let x = Filled { from: t.at, to, step: t.step, len };
        proof {
            lemma_filled_more(spans@, x);
            lemma_run_table(x, *t);
            lemma_tables_more(ts@, j as int);
        }
        spans.push(x);
        j += 1;
    }
    true
}

/// The bytes of a table's words, told by the remainder of their distance from its first byte.
proof fn lemma_run_table(x: Filled, t: RunTable)
    requires
        x.from == t.at && x.to == t.at + t.n * t.step && x.step == t.step && x.len == word_width(
            t.kind.den(),
        ),
        0 < x.step,
    ensures
        forall|b: int| #[trigger] x.has(b) <==> table_word(t, b),
{
    let step = x.step as int;
    assert forall|b: int| #[trigger] x.has(b) <==> table_word(t, b) by {
        let d = b - x.from;
        if 0 <= d {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(d, step);
            vstd::arithmetic::div_mod::lemma_mod_bound(d, step);
            vstd::arithmetic::mul::lemma_mul_is_commutative(step, d / step);
            if d < t.n * step {
                vstd::arithmetic::mul::lemma_mul_is_commutative(t.n as int, step);
                vstd::arithmetic::div_mod::lemma_multiply_divide_lt(d, step, t.n as int);
            }
            if d / step < t.n {
                vstd::arithmetic::mul::lemma_mul_inequality(d / step + 1, t.n as int, step);
                vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(step, d / step, 1);
            }
        }
    }
}

/// One more table.
proof fn lemma_tables_more(ts: Seq<RunTable>, n: int)
    requires
        0 <= n < ts.len(),
    ensures
        forall|b: int| #[trigger]
            tables_have(ts, n + 1, b) <==> tables_have(ts, n, b) || table_word(ts[n], b),
{
    reveal(tables_have);
    assert forall|b: int| #[trigger]
        tables_have(ts, n + 1, b) <==> tables_have(ts, n, b) || table_word(ts[n], b) by {
        if table_word(ts[n], b) {
            assert(table_word(ts[n], b) && n < n + 1);
        }
        if tables_have(ts, n, b) {
            let j = choose|j: int| 0 <= j < n && table_word(#[trigger] ts[j], b);
            assert(0 <= j < n + 1 && table_word(ts[j], b));
        }
    }
}

} // verus!
#[cfg(test)]
mod tests;
