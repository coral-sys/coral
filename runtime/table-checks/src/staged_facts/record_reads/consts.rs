//! **The words of a record's block that take a constant** (`InboxReadWalk::find_consts`). A copy
//! states that a word is at least some number, or two facts together give each word of a table
//! exactly one number, and the plan says nothing else of the word. The head of `record_reads.rs`
//! says when a constant may fill such a word.
use super::super::record_write_leaves::fits_word_kind;
use super::super::record_writer::{ConstWriteSpec, WriterFault};
use super::{contract_of, only_moves, InboxReadWalk, MOST_VALUES_IN_TURN};
use coral_plan_ir::data::{kind_width, AssertData, DeploymentData, LinearData, VarData, WordData};
use coral_plan_ir::terms::kind_eq;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;

verus! {

/// The word `w` that fact `a` bounds by a number, as `(w, c, n)`: `n + c * w` is at least 0, with
/// `c` 1 or -1. `None` if the fact says anything else, or if the place of `w` is not a number.
fn word_bound(a: &AssertData) -> (r: Option<(&WordData, i64, i64)>) {
    let (rank, bounds, guards, conclusion) = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    if *rank != 0 || !bounds.is_empty() || !guards.is_empty() || conclusion.words.len() != 1 {
        return None;
    }
    let (l, c, w) = (&conclusion.linear, conclusion.words[0].0, &conclusion.words[0].1);
    if !l.terms.is_empty() || !l.stride_terms.is_empty() || !w.index.terms.is_empty()
        || !w.index.stride_terms.is_empty() {
        return None;
    }
    if c != 1 && c != -1 {
        return None;
    }
    Some((w, c, l.constant))
}

/// What a fact says of the words of a table. For every `r` below `n`, word `step * r` after the
/// first is at least `from + by * r` (`up`), or at most that.
#[derive(Clone, Copy)]
struct TableWordsBound {
    step: i64,
    n: i64,
    from: i64,
    by: i64,
    up: bool,
}

/// How far `l` moves from one item of the first coordinate to the next; `None` if anything else
/// moves it.
fn by_item(l: &LinearData) -> (r: Option<i64>) {
    if !l.stride_terms.is_empty() || l.terms.len() > 1 {
        return None;
    }
    if l.terms.is_empty() {
        return Some(0);
    }
    match &l.terms[0].1 {
        VarData::Dim(0) => Some(l.terms[0].0),
        _ => None,
    }
}

/// The first word and the bound, if fact `a` bounds each word of a table by a number of its own and
/// says nothing else.
fn words_bound(a: &AssertData) -> (r: Option<(&WordData, TableWordsBound)>) {
    let (rank, bounds, guards, conclusion) = match a {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    if *rank != 1 || bounds.len() != 1 || !guards.is_empty() || conclusion.words.len() != 1 {
        return None;
    }
    let (n, l, c, w) = (
        &bounds[0],
        &conclusion.linear,
        conclusion.words[0].0,
        &conclusion.words[0].1,
    );
    if !n.terms.is_empty() || !n.stride_terms.is_empty() || n.constant < 1 {
        return None;
    }
    let (step, by) = (by_item(&w.index)?, by_item(l)?);
    if step < 1 {
        return None;
    }
    match c {
        1 => Some(
            (
                w,
                TableWordsBound {
                    step,
                    n: n.constant,
                    from: 0i64.checked_sub(l.constant)?,
                    by: 0i64.checked_sub(by)?,
                    up: true,
                },
            ),
        ),
        -1 => Some((w, TableWordsBound { step, n: n.constant, from: l.constant, by, up: false })),
        _ => None,
    }
}

/// Facts `a` and `b` together give each word of one table exactly one number: `a` from below, `b`
/// from above.
fn pins_words(a: (&WordData, TableWordsBound), b: (&WordData, TableWordsBound)) -> (r: bool) {
    let ((v, x), (w, y)) = (a, b);
    x.up && !y.up && v.buffer.0 == w.buffer.0 && v.index.constant == w.index.constant && kind_eq(
        &v.kind,
        &w.kind,
    ) && x.step == y.step && x.n == y.n && x.from == y.from && x.by == y.by
}

/// The number that bound `b` gives for word `n` of the table.
fn number_of_word(b: TableWordsBound, n: i64) -> (r: Option<i64>) {
    b.from.checked_add(b.by.checked_mul(n)?)
}

impl InboxReadWalk<'_> {
    /// Adds the constant that fact `a` of a copy asks for, if it asks for one: the fact says that a
    /// word is at least some number, and no table and no leaf fills the word. If two facts speak of
    /// one word, the larger number is taken. Refused: a number that does not fit the word, and two
    /// different words that share a byte.
    pub(super) fn add_const(&mut self, a: &AssertData) -> (r: Result<(), WriterFault>) {
        let Some((w, 1, n)) = word_bound(a) else {
            return Ok(());
        };
        let Some(at) = self.place_of(w) else {
            return Ok(());
        };
        let width = kind_width(&w.kind);
        if self.taken(at, width) {
            return Ok(());
        }
        let refused = Err(
            WriterFault::Constant { buffer: w.buffer, word: w.index.constant as u64 },
        );
        // The word is at least `-n`. A bound below 0 asks nothing of a word that holds 0.
        let least = match 0i64.checked_sub(n) {
            Some(x) => if x > 0 {
                x
            } else {
                0
            },
            None => return refused,
        };
        if !fits_word_kind(w.kind, least) || !self.put_const(at, w.kind, least) {
            return refused;
        }
        Ok(())
    }

    /// Takes the word of kind `kind` at byte `at` as a constant of at least `least`. `false`: it
    /// shares a byte with another word that takes one.
    fn put_const(&mut self, at: usize, kind: WordKindData, least: i64) -> (r: bool) {
        let width = kind_width(&kind);
        let mut i: usize = 0;
        while i < self.consts.len()
            decreases self.consts@.len() - i,
        {
            let c = self.consts[i];
            if c.at == at && kind_eq(&c.kind, &kind) {
                if c.value < least {
                    self.consts.set(i, ConstWriteSpec { at, kind, value: least });
                }
                return true;
            }
            if (c.at as i128) < at as i128 + width as i128 && (at as i128) < c.at as i128
                + kind_width(&c.kind) as i128 {
                return false;
            }
            i += 1;
        }
        self.consts.push(ConstWriteSpec { at, kind, value: least });
        true
    }

    /// Adds the constants of a table whose words `b` fixes to one number each; `w` is the first of
    /// them. Adds none if a table or a leaf fills one of the words, or if one does not lie in
    /// exactly one part of the block. Refused: a table of more than [`MOST_VALUES_IN_TURN`] words,
    /// and what [`Self::add_const`] refuses.
    fn add_constants(&mut self, w: &WordData, b: TableWordsBound) -> (r: Result<(), WriterFault>) {
        let refused = Err(
            WriterFault::Constant { buffer: w.buffer, word: w.index.constant as u64 },
        );
        if b.n > MOST_VALUES_IN_TURN {
            return refused;
        }
        let mut n: i64 = 0;
        while n < b.n
            decreases b.n - n,
        {
            let Some(at) = self.place_of_word(w, b, n) else {
                return Ok(());
            };
            if self.taken(at, kind_width(&w.kind)) {
                return Ok(());
            }
            n += 1;
        }
        n = 0;
        while n < b.n
            decreases b.n - n,
        {
            let (Some(at), Some(value)) = (self.place_of_word(w, b, n), number_of_word(b, n)) else {
                return refused;
            };
            if !fits_word_kind(w.kind, value) || !self.put_const(at, w.kind, value) {
                return refused;
            }
            n += 1;
        }
        Ok(())
    }

    /// The byte of the block where word `b.step * n` after `w` lies.
    fn place_of_word(&self, w: &WordData, b: TableWordsBound, n: i64) -> (r: Option<usize>) {
        self.place_at(w.buffer, w.index.constant.checked_add(b.step.checked_mul(n)?)?, w.kind)
    }

    /// Adds the constants that the facts `xs` of one copy ask for: those of single words
    /// ([`Self::add_const`]), and those of tables whose words two facts fix
    /// ([`Self::add_constants`]).
    pub(super) fn add_consts(&mut self, xs: &[AssertData]) -> (r: Result<(), WriterFault>) {
        let mut i: usize = 0;
        while i < xs.len()
            decreases xs@.len() - i,
        {
            self.add_const(&xs[i])?;
            if let Some((w, b)) = words_bound(&xs[i]) {
                let mut j: usize = 0;
                while j < xs.len()
                    decreases xs@.len() - j,
                {
                    if let Some(other) = words_bound(&xs[j]) {
                        if pins_words((w, b), other) {
                            self.add_constants(w, b)?;
                        }
                    }
                    j += 1;
                }
            }
            i += 1;
        }
        Ok(())
    }

    /// **Finds the words of the block that take a constant**, from what the plan's copies state
    /// (`add_consts`).
    pub(super) fn find_consts(&mut self, d: &DeploymentData, q: usize) -> (r: Result<
        (),
        WriterFault,
    >)
        requires
            input_bounds_ok(*d),
            q < d.plans@.len(),
    {
        let units = &d.plans[q].units;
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
                let e = &k.events[j];
                if only_moves(d, e, self.params) {
                    self.add_consts(e.int_post.as_slice())?;
                }
                j += 1;
            }
            u += 1;
        }
        Ok(())
    }

    /// Fact `a` bounds words that take constants, says nothing else, and holds of these constants.
    /// A fact that does not hold would refuse every record, so the walk over the plan's reads
    /// refuses the plan.
    pub(super) fn bounds_const(&self, a: &AssertData) -> (r: bool) {
        if let Some((w, c, n)) = word_bound(a) {
            let Some(at) = self.place_of(w) else {
                return false;
            };
            return match self.const_at(at, &w.kind) {
                Some(value) => if c == 1 {
                    n as i128 + value as i128 >= 0
                } else {
                    n as i128 - value as i128 >= 0
                },
                None => false,
            };
        }
        let Some((w, b)) = words_bound(a) else {
            return false;
        };
        if b.n > MOST_VALUES_IN_TURN {
            return false;
        }
        let mut n: i64 = 0;
        while n < b.n
            decreases b.n - n,
        {
            let (Some(at), Some(than)) = (self.place_of_word(w, b, n), number_of_word(b, n)) else {
                return false;
            };
            match self.const_at(at, &w.kind) {
                Some(value) => if b.up && value < than || !b.up && value > than {
                    return false;
                },
                None => return false,
            }
            n += 1;
        }
        true
    }

    /// The constant of the word of kind `kind` at byte `at`, if it takes one.
    fn const_at(&self, at: usize, kind: &WordKindData) -> (r: Option<i64>) {
        let mut i: usize = 0;
        while i < self.consts.len()
            decreases self.consts@.len() - i,
        {
            if self.consts[i].at == at && kind_eq(&self.consts[i].kind, kind) {
                return Some(self.consts[i].value);
            }
            i += 1;
        }
        None
    }
}

} // verus!
