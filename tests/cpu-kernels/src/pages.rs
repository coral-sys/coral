//! What the attention kernels over pages share: which rows of the pages one query row sees.
use super::words::{cell, floats, index, Slots};
use crate::device::{DeviceMem, OutOfRange};

/// The tables of one launch and the sizes of a page.
pub(super) struct Pages {
    table: u64,
    lens: u64,
    starts: u64,
    requests: usize,
    entries: usize,
    rows: usize,
    bytes: u64,
}

impl Pages {
    /// The block table, the lengths and the query starts in slot `tables` and the two after it; the requests in slot
    /// `requests`; table entries a request, rows a page and bytes a page in slot `sizes` and the two after it.
    pub(super) fn of(
        a: &Slots<'_>,
        tables: usize,
        requests: usize,
        sizes: usize,
    ) -> Result<Pages, OutOfRange> {
        Ok(Pages {
            table: a.ptr(tables)?,
            lens: a.ptr(tables + 1)?,
            starts: a.ptr(tables + 2)?,
            requests: a.count(requests)?,
            entries: a.count(sizes)?,
            rows: a.count(sizes + 1)?.max(1),
            bytes: a.scalar(sizes + 2)?,
        })
    }

    /// The places that row `t` sees, each as its page and its row there: of the request `s` whose rows
    /// `starts[s] .. starts[s + 1]` hold it, those up to its own, `lens[s] - starts[s + 1] + t`; the last `window` of them, or
    /// all for a window of 0. Place `j` is row `j % P` of page `table[C s + j / P]`. A row of no request sees none.
    pub(super) fn seen(
        &self,
        mem: &DeviceMem,
        t: usize,
        window: usize,
    ) -> Result<Vec<(u64, usize)>, OutOfRange> {
        let mut places = vec![];
        for s in 0..self.requests {
            let end = index(mem, self.starts, s + 1)?;
            if (index(mem, self.starts, s)?..end).contains(&t) {
                let upto = (index(mem, self.lens, s)? + t + 1)
                    .checked_sub(end)
                    .ok_or(OutOfRange)?;
                let first = if window == 0 {
                    0
                } else {
                    upto.saturating_sub(window)
                };
                for j in first..upto {
                    places.push((
                        index(mem, self.table, self.entries * s + j / self.rows)? as u64,
                        j % self.rows,
                    ));
                }
            }
        }
        Ok(places)
    }

    /// The `len` numbers kept at `place` in the pages whose rows of `len` numbers start at `pool`.
    pub(super) fn row(
        &self,
        mem: &DeviceMem,
        pool: u64,
        (page, row): (u64, usize),
        len: usize,
    ) -> Result<Vec<f64>, OutOfRange> {
        row_in(mem, pool, self.bytes, (page, row), len)
    }
}

/// The `len` numbers kept at a page and its row, in pages of `bytes` whose rows of `len` numbers start at `pool`.
pub(super) fn row_in(
    mem: &DeviceMem,
    pool: u64,
    bytes: u64,
    (page, row): (u64, usize),
    len: usize,
) -> Result<Vec<f64>, OutOfRange> {
    let page = page
        .checked_mul(bytes)
        .and_then(|b| b.checked_add(pool))
        .ok_or(OutOfRange)?;
    floats(mem, cell(page, row * len)?, len)
}
