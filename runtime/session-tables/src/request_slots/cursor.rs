//! **Where a request's next step writes, without a division.** A request's cells in one store lie
//! page after page, each page of `size` cells. The cursor is the page, counted from the request's
//! first, and the cell in it. One step on is the next cell, or the next page's first.
//!
//! `at` says that a cursor stands after `n` steps. Only this file opens it: everybody else uses the
//! lemmas and the promises here.
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_block;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{lemma_mul_inequality, lemma_mul_is_commutative},
};

verus! {

/// The next cell of a row in one store.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cursor {
    /// The page, counted from the row's first.
    pub page: u32,
    /// The cell in it.
    pub cell: u16,
}

/// The cursor `c` stands after `n` steps, on pages of `size` cells.
#[verifier::opaque]
pub closed spec fn at(c: Cursor, size: nat, n: nat) -> bool {
    c.cell < size && c.page * size + c.cell == n
}

/// One place after `n` steps.
pub proof fn lemma_one_place(a: Cursor, b: Cursor, size: nat, n: nat)
    requires
        at(a, size, n),
        at(b, size, n),
    ensures
        a == b,
{
    lemma_page_and_cell(a, size, n);
    lemma_page_and_cell(b, size, n);
}

/// For a caller that counts by division: the cursor is what a division gives.
pub proof fn lemma_page_and_cell(c: Cursor, size: nat, n: nat)
    requires
        at(c, size, n),
    ensures
        size > 0 && c.cell < size,
        c.page == n as int / size as int && c.cell == n as int % size as int,
        c.page * size + c.cell == n,
{
    reveal(at);
    lemma_fundamental_div_mod_converse(n as int, size as int, c.page as int, c.cell as int);
}

impl Cursor {
    /// After `pages` whole pages: at 0 for a row that begins, else after the pages that it goes on
    /// from.
    pub fn after_pages(pages: u32, Ghost(size): Ghost<nat>) -> (c: Cursor)
        requires
            size > 0,
        ensures
            at(c, size, pages as nat * size),
            c.page == pages && c.cell == 0,
    {
        reveal(at);
        Cursor { page: pages, cell: 0 }
    }

    /// One step on. Whether the page is full now.
    pub fn step(&mut self, size: u16, Ghost(n): Ghost<nat>) -> (full: bool)
        requires
            at(*old(self), size as nat, n),
            n < u32::MAX,
        ensures
            at(*final(self), size as nat, n + 1),
            full ==> final(self).page == old(self).page + 1 && final(self).cell == 0,
            !full ==> final(self).page == old(self).page && final(self).cell == old(self).cell + 1,
    {
        reveal(at);
        if self.cell + 1 < size {
            self.cell += 1;
            return false;
        }
        proof {
            lemma_block(self.page as nat, (self.page + 1) as nat, size as nat);
            lemma_mul_inequality(1, size as int, self.page as int);
            lemma_mul_is_commutative(self.page as int, size as int);
        }
        self.page += 1;
        self.cell = 0;
        true
    }

    /// `left` steps on, but no farther than the page's end. How many are still to go, and whether
    /// the page is full now.
    pub fn fill(&mut self, size: u16, left: u32, Ghost(n): Ghost<nat>) -> (r: (u32, bool))
        requires
            at(*old(self), size as nat, n),
            n + left <= u32::MAX,
        ensures
            r.0 <= left && at(*final(self), size as nat, (n + left - r.0) as nat),
            !r.1 ==> r.0 == 0 && final(self).page == old(self).page,
            r.1 ==> left > 0 && r.0 < left && final(self).page == old(self).page + 1
                && final(self).cell == 0,
    {
        reveal(at);
        let fits = size - self.cell;
        if left < fits as u32 {
            self.cell += left as u16;
            return (0, false);
        }
        proof {
            lemma_block(self.page as nat, (self.page + 1) as nat, size as nat);
            lemma_mul_inequality(1, size as int, self.page as int);
            lemma_mul_is_commutative(self.page as int, size as int);
        }
        self.page += 1;
        self.cell = 0;
        (left - fits as u32, true)
    }

    /// How many pages the row has begun or filled after its steps: those that its record has to
    /// name.
    pub fn pages(&self, Ghost(size): Ghost<nat>, Ghost(n): Ghost<nat>) -> (k: u32)
        requires
            at(*self, size, n),
            n < u32::MAX,
        ensures
            k == self.page + if self.cell > 0 {
                1int
            } else {
                0
            },
            n <= k * size,
    {
        reveal(at);
        proof {
            lemma_block(self.page as nat, (self.page + 1) as nat, size as nat);
            lemma_mul_inequality(1, size as int, self.page as int);
            lemma_mul_is_commutative(self.page as int, size as int);
        }
        if self.cell > 0 {
            self.page + 1
        } else {
            self.page
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::Cursor;
    use vstd::prelude::*;

    /// Step by step and piece by piece the cursor is where a division says, and each full page is
    /// told once.
    #[test]
    fn a_cursor_is_where_a_division_says() {
        for size in [1u16, 2, 16, 256] {
            let mut c = Cursor::after_pages(3, Ghost::assume_new());
            let mut n = 3 * u32::from(size);
            for k in 0..2_000u32 {
                let full = if k % 3 > 0 {
                    n += 1;
                    c.step(size, Ghost::assume_new())
                } else {
                    let left = k * 7 % 600;
                    let (more, full) = c.fill(size, left, Ghost::assume_new());
                    n += left - more;
                    assert!(full || more == 0);
                    full && left > 0
                };
                assert_eq!(
                    (c.page, u32::from(c.cell)),
                    (n / u32::from(size), n % u32::from(size))
                );
                assert!(!full || c.cell == 0);
                assert_eq!(
                    c.pages(Ghost::assume_new(), Ghost::assume_new()),
                    n.div_ceil(size.into())
                );
            }
        }
    }
}
