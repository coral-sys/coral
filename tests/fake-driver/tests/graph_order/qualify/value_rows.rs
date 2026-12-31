//! **The steps for a plan whose rows read an auxiliary input of a request**, from the rows that one
//! value takes and the plan's size alone. No GPU is here.
use super::steps::{self, Step};
use super::windows::{Longest, Taken};

/// How many rows of a prompt one value takes.
#[derive(Clone, Copy, Debug)]
pub struct ValueRows(pub usize);

impl ValueRows {
    /// The rows that `n` values take in a prompt: each has a token of the text before it, and one
    /// stands after the last.
    #[must_use]
    pub fn room(self, n: usize) -> usize {
        n * (self.0 + 1) + 1
    }

    /// How many values fit into `rows` rows.
    #[must_use]
    pub fn fit(self, rows: usize) -> usize {
        rows.saturating_sub(1) / (self.0 + 1)
    }

    /// How many tokens the prompt of a request has that takes in the rows from `before` up to
    /// `all`: one more than those where they are one value and nothing else, since a value never
    /// ends a prompt.
    #[must_use]
    pub fn laid(self, all: usize, before: usize) -> usize {
        all + usize::from(all - before == self.0)
    }

    /// Whether a request that takes in `rows` rows has an auxiliary input in them: it has room for
    /// one, or its rows are one and nothing else, and its prompt goes on behind them.
    #[must_use]
    pub fn holds(self, rows: usize) -> bool {
        self.fit(rows) > 0 || rows == self.0
    }
}

/// **The full step of a plan of `size` whose rows read values**: the last request has as many
/// values as fit beside a row for each other one, and rows before it. Of the further ones
/// ([`steps::beside`] has those of a plan of tokens): one with three quarters of the requests and
/// rows, and with more rows than that where a value would not fit beside a row for each other
/// request; a request alone with one value that begins with it; and two requests that each take in
/// one value and nothing else, side by side: so rows of two values stand beside each other in the
/// smallest plan too, where one request has room for a single one.
#[must_use]
pub fn taken(value: ValueRows, size: (usize, usize), parts: bool, cells: usize) -> Vec<Taken> {
    let full_of = |requests: usize, rows: usize| {
        let n = value.fit(rows.saturating_sub(requests));
        let step = steps::full_of((requests, rows), false, value.room(n), cells);
        let holds = step
            .requests
            .iter()
            .any(|(all, before)| value.holds(all - before));
        (n > 0 && holds).then_some(Step { size, ..step })
    };
    let less = |n: usize| n - n / 4;
    let requests = less(size.0).max(2);
    let rows = less(size.1).max(value.room(1) + requests);
    let part = Some(rows)
        .filter(|rows| size.0 > 1 && *rows < size.1)
        .and_then(|rows| full_of(requests, rows));
    let alone = Step {
        size,
        running: false,
        requests: vec![(value.room(1), 0)],
    };
    let left = (!parts).then_some("a further step of the plan was left out by --steps");
    let none = part
        .is_none()
        .then_some("the plan has no smaller step with a value and several requests");
    let mut out: Vec<Taken> = full_of(size.0, size.1)
        .map(|s| (s, left.or(none), Longest::EndsItsPage))
        .into_iter()
        .collect();
    if parts {
        out.extend(part.map(|s| (s, None, Longest::EndsInside)));
        out.push((alone, None, Longest::No));
        // A prompt goes on after a value by one token. That token lies in the page of the value's
        // last row, so the prompt has the pages that the step counts.
        let two = Step {
            size,
            running: false,
            requests: vec![(value.0 + 1, 1), (value.0 + cells - 1, cells - 1)],
        };
        out.extend(
            Some(two)
                .filter(|s| size.0 > 1 && s.rows() <= size.1)
                .map(|s| (s, None, Longest::No)),
        );
    }
    out
}
