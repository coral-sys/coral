//! **12. The orders that a second copy queue rests on, on pages that lie side by side.** A page is
//! [`PAGE`] bytes, the smallest stride of a served pool (DeepSeek-V2-Lite's 16 rows of one layer);
//! each round has new random bytes, so an early read brings another round's. A kernel here is the
//! norm of two rows, which writes the first [`PART`] bytes of a page.
//!
//! - A kernel writes a page, a copy out of it on the other stream waits for the kernel's event on
//!   the GPU.
//! - A copy fills a page, a kernel on the other stream waits for the copy's event on the GPU and
//!   reads the page.
//! - Kernels write every second page while copies on the other stream read, or fill, the pages
//!   between, with no wait.
//!
//! Controls: the wait left out; the copy one stride over, on the pages that the kernels write.
use crate::common::*;
use crate::orders::Cell;
use crate::rig::{Gpu, Rig};
use coral_backend_gpu::device::HostSlot;
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_gpu::backend::VendorDriver;

/// The bytes from one page to the next, and the pages.
pub const PAGE: usize = 16 * (512 + 64) * 2;
pub const PAGES: usize = 64;
/// The rows of a kernel's launch and their bytes.
const ROWS: u64 = 2;
pub const PART: usize = rows_bytes(ROWS) as usize;
/// The rounds of a cell for each trial asked for.
const ROUNDS: u32 = 20;
/// The kernels before each copy in a round of neighbours, which is also how often they go over
/// their pages.
const OVER: usize = 8;

/// The pages, what the kernels read, and where two of their results go, on the GPU; the host's
/// slots.
struct Pool {
    pages: u64,
    x: u64,
    spare: [u64; 2],
    up: HostSlot,
    down: HostSlot,
    /// The norm of `x` into each page, into the first spare, and of each page into either spare.
    to: Vec<Packed>,
    alone: Packed,
    of: [Vec<Packed>; 2],
    rng: Lcg,
}

/// The bytes of slot `s`.
fn read<V: VendorDriver>(g: &Gpu<V>, s: &HostSlot, n: usize) -> Result<Vec<u8>, String> {
    let mut v = vec![0; n];
    g.dev
        .read_host(s, 0, &mut v)
        .map_err(|e| vendor("read_host", e.code()))?;
    Ok(v)
}

impl Pool {
    fn on<V: VendorDriver>(g: &mut Gpu<V>) -> Result<Pool, String> {
        let mut alloc = |n: usize| g.dev.alloc(n).map_err(|e| vendor("alloc", e.code()));
        let (pages, x, spare) = (
            alloc(PAGES * PAGE)?,
            alloc(PART)?,
            [alloc(PART)?, alloc(PART)?],
        );
        let mut slot = || {
            g.dev
                .alloc_host(PAGES * PAGE)
                .map_err(|e| vendor("alloc_host", e.code()))
        };
        let (up, down) = (slot()?, slot()?);
        let at = |p: usize| pages + (p * PAGE) as u64;
        let to = (0..PAGES)
            .map(|p| g.norm_between(ROWS, x, at(p)))
            .collect::<Result<_, _>>()?;
        let mut of = |s: u64| {
            (0..PAGES)
                .map(|p| g.norm_between(ROWS, at(p), s))
                .collect::<Result<Vec<_>, _>>()
        };
        let of = [of(spare[0])?, of(spare[1])?];
        let alone = g.norm_between(ROWS, x, spare[0])?;
        Ok(Pool {
            pages,
            x,
            spare,
            up,
            down,
            to,
            alone,
            of,
            rng: Lcg(0x5eed_0c0b),
        })
    }

    fn page_address(&self, p: usize) -> u64 {
        self.pages + (p * PAGE) as u64
    }

    /// New bytes of `n` finite values in the upload slot, and up to `to`, waited.
    fn fresh<V: VendorDriver>(
        &mut self,
        g: &mut Gpu<V>,
        to: u64,
        n: usize,
    ) -> Result<Vec<u8>, String> {
        let bytes = self.rng.bytes(n / 2, 1.0);
        g.dev
            .write_host(&self.up, 0, &bytes)
            .map_err(|e| vendor("write_host", e.code()))?;
        let t = g
            .dev
            .copy(0, &[(Device(to), MappedHost(self.up.addr()), n)], true);
        g.done(t.map_err(|f| vendor("an upload", f.err.code()))?)?;
        Ok(bytes)
    }

    /// `n` bytes from `from` on, by a copy that is waited for.
    fn back<V: VendorDriver>(
        &self,
        g: &mut Gpu<V>,
        from: u64,
        n: usize,
    ) -> Result<Vec<u8>, String> {
        let t = g
            .dev
            .copy(0, &[(MappedHost(self.down.addr()), Device(from), n)], true);
        g.done(t.map_err(|f| vendor("a read-back", f.err.code()))?)?;
        read(g, &self.down, n)
    }

    /// A kernel writes page `p` on stream `s[0]` behind slow work, and it goes out on stream
    /// `s[1]`: what differs from the page as it is at the end, and whether the slow work still ran
    /// when the copy was handed over.
    fn out<V: VendorDriver>(
        &mut self,
        rig: &mut Rig<V>,
        s: [u32; 2],
        p: usize,
        wait: bool,
    ) -> Result<(Option<String>, bool), String> {
        self.fresh(&mut rig.gpus[0], self.x, PART)?;
        let slow = rig.slow(s[0], true)?;
        let g = &mut rig.gpus[0];
        let wrote = g.norm_on(s[0], &self.to[p])?;
        if wait {
            g.dev
                .wait_device(s[1], &wrote)
                .map_err(|e| vendor("a stream's wait", e.code()))?;
        }
        let out = g.dev.copy(
            s[1],
            &[(
                MappedHost(self.down.addr()),
                Device(self.page_address(p)),
                PART,
            )],
            true,
        );
        let out = out.map_err(|f| vendor("a copy out", f.err.code()))?;
        let queued = rig.asked(&slow)? == 0;
        let g = &mut rig.gpus[0];
        g.done(out)?;
        let got = read(g, &self.down, PART)?;
        g.done(Some(wrote))?;
        rig.done(slow)?;
        let want = self.back(&mut rig.gpus[0], self.page_address(p), PART)?;
        finite(&want)?;
        Ok((compare("the copy out", &got, &want), queued))
    }

    /// New bytes go into page `p` on stream `s[0]` behind slow work, and a kernel on stream `s[1]`
    /// reads the page: what differs from the same kernel's result after all of it.
    fn filled<V: VendorDriver>(
        &mut self,
        rig: &mut Rig<V>,
        s: [u32; 2],
        p: usize,
        wait: bool,
    ) -> Result<(Option<String>, bool), String> {
        let bytes = self.rng.bytes(PART / 2, 1.0);
        rig.gpus[0]
            .dev
            .write_host(&self.up, 0, &bytes)
            .map_err(|e| vendor("write_host", e.code()))?;
        let slow = rig.slow(s[0], true)?;
        let g = &mut rig.gpus[0];
        let copy = g.dev.copy(
            s[0],
            &[(
                Device(self.page_address(p)),
                MappedHost(self.up.addr()),
                PART,
            )],
            true,
        );
        let copy = copy
            .map_err(|f| vendor("a copy in", f.err.code()))?
            .ok_or("a copy gave no ticket")?;
        if wait {
            g.dev
                .wait_device(s[1], &copy)
                .map_err(|e| vendor("a stream's wait", e.code()))?;
        }
        let ran = g.norm_on(s[1], &self.of[0][p])?;
        let queued = rig.asked(&slow)? == 0;
        let g = &mut rig.gpus[0];
        g.done(Some(ran))?;
        g.done(Some(copy))?;
        rig.done(slow)?;
        let g = &mut rig.gpus[0];
        let again = g.norm_on(0, &self.of[1][p])?;
        g.done(Some(again))?;
        let (got, want) = (
            self.back(g, self.spare[0], PART)?,
            self.back(g, self.spare[1], PART)?,
        );
        finite(&want)?;
        Ok((compare("the kernel's result", &got, &want), queued))
    }

    /// Kernels write the odd pages on stream `s[0]`, over and over, and between them copies on
    /// stream `s[1]` read (`fills`: fill) the pages from `first` on, every second one, each a copy
    /// with its own event: what differs in the copies or, after it all, in any byte of the pool,
    /// and whether a kernel handed over before a copy still ran after it.
    fn beside<V: VendorDriver>(
        &mut self,
        rig: &mut Rig<V>,
        s: [u32; 2],
        fills: bool,
        first: usize,
    ) -> Result<(Option<String>, bool), String> {
        let g = &mut rig.gpus[0];
        let mut want = self.fresh(g, self.pages, PAGES * PAGE)?;
        let old = want.clone();
        self.fresh(g, self.x, PART)?;
        let t = g.norm_on(0, &self.alone)?;
        g.done(Some(t))?;
        let norm = self.back(g, self.spare[0], PART)?;
        finite(&norm)?;
        for p in (1..PAGES).step_by(2) {
            want[p * PAGE..p * PAGE + PART].copy_from_slice(&norm);
        }
        let bytes = self.rng.bytes(PAGES * PAGE / 2, 1.0);
        g.dev
            .write_host(&self.up, 0, &bytes)
            .map_err(|e| vendor("write_host", e.code()))?;
        let pair = |p: usize| {
            let on = Device(self.page_address(p));
            if fills {
                (on, MappedHost(self.up.addr() + (p * PAGE) as u64), PAGE)
            } else {
                (MappedHost(self.down.addr() + (p * PAGE) as u64), on, PAGE)
            }
        };
        let mut odd = (1..PAGES).step_by(2).cycle();
        let (mut kernels, mut copies, mut queued) = (Vec::new(), Vec::new(), false);
        for p in (first..PAGES).step_by(2) {
            for to in odd.by_ref().take(OVER) {
                kernels.push(g.norm_on(s[0], &self.to[to])?);
            }
            let copy = g.dev.copy(s[1], &[pair(p)], true);
            copies.push(copy.map_err(|f| vendor("a copy beside", f.err.code()))?);
            queued |= !g.asked(kernels.last().ok_or("no kernel")?)?;
        }
        for t in copies {
            g.done(t)?;
        }
        let got = read(g, &self.down, PAGES * PAGE)?;
        for t in kernels {
            g.done(Some(t))?;
        }
        let mut bad = None;
        for p in (0..PAGES).step_by(2) {
            let at = p * PAGE..(p + 1) * PAGE;
            if fills {
                want[at.clone()].copy_from_slice(&bytes[at]);
            } else {
                // One stride over, the control reads what the kernels write; the page that it was
                // meant to read is `p`.
                let read = (p + first) * PAGE..(p + first + 1) * PAGE;
                bad = bad.or(compare(
                    &format!("page {p}, copied out"),
                    &got[read.clone()],
                    &old[read],
                ));
            }
        }
        let now = self.back(g, self.pages, PAGES * PAGE)?;
        Ok((
            bad.or(compare("the pool behind it all", &now, &want)),
            queued,
        ))
    }
}

/// A result that is not finite says nothing.
fn finite(b: &[u8]) -> Result<(), String> {
    if non_finite(b) == 0 {
        Ok(())
    } else {
        Err("a norm has a value that is not finite".into())
    }
}

/// The statement's cells, each way between the two streams.
pub fn second_queue<V: VendorDriver>(rig: &mut Rig<V>, trials: u32) -> Result<Vec<Cell>, String> {
    let mut m = Pool::on(&mut rig.gpus[0])?;
    let mut cells = Vec::new();
    for s in [[0, 1], [1, 0]] {
        for (n, what) in [
            "a kernel writes, a copy out waits for it",
            "a copy fills, a kernel waits for it",
            "kernels beside a copy out of the pages between",
            "kernels beside a copy into the pages between",
        ]
        .into_iter()
        .enumerate()
        {
            let mut cell = Cell::new(format!("{what}, from stream {} to {}", s[0], s[1]));
            rig.step(&format!("statement 12: {}", cell.name));
            for k in 0..(trials * ROUNDS) as usize {
                let p = k * 7 % PAGES;
                for right in [true, false] {
                    let (bad, queued) = match n {
                        0 => m.out(rig, s, p, right)?,
                        1 => m.filled(rig, s, p, right)?,
                        _ => m.beside(rig, s, n == 3, usize::from(!right))?,
                    };
                    if right {
                        cell.run(bad, queued)
                    } else {
                        cell.out.control(bad.is_some())
                    }
                }
            }
            cells.push(cell);
        }
    }
    Ok(cells)
}
