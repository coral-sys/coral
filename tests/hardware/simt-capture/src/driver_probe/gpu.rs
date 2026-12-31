//! The memories of a case on a GPU, by the calls of `std/drivers` that a server's copies go
//! through.
use super::common::vendor;
use super::rounds::{Memories, Move, Side};
use coral_driver_ffi::RawAddr::{Device, MappedHost};
use coral_driver_ffi::{
    DeviceBuffer, DriverRuntime, EventHandle, MappedHostAlloc, RawAddr, VendorError,
};
use std::collections::HashSet;

/// An error of the driver, by what was asked.
pub fn err(what: &'static str) -> impl Fn(VendorError) -> String {
    move |e| vendor(what, e.code())
}

/// The GPU's memory and the host's of one case, and the slot by which the GPU's comes home to be
/// looked at.
pub struct OnGpu<'a> {
    pub rt: &'a mut DriverRuntime,
    gpu: DeviceBuffer,
    host: Option<MappedHostAlloc>,
    seen: MappedHostAlloc,
    /// The bytes of a store, and how far apart the stores lie on the GPU: the same, or further,
    /// with memory between them that nothing looks at.
    stores: (usize, usize),
    /// For each stream, the event that the other one waits for.
    marks: [EventHandle; 2],
    /// Where the host's memory has been, and how often it came to a place again.
    places: HashSet<u64>,
    pub again: u64,
}

impl<'a> OnGpu<'a> {
    /// `half` bytes on the GPU and twice as many of pinned, mapped memory of the host. The GPU's
    /// are cut into stores of `stores.0` bytes that begin `stores.1` apart, in one allocation.
    pub fn new(
        rt: &'a mut DriverRuntime,
        half: usize,
        stores: (usize, usize),
    ) -> Result<Self, String> {
        if stores.0 == 0 || stores.1 < stores.0 || !half.is_multiple_of(stores.0) {
            return Err(format!("{half} bytes in stores of {stores:?}"));
        }
        // A row of one: so the runtime takes it for the stores of pages, and their pieces may go by
        // one call.
        let gpu = rt
            .malloc_row(half / stores.0 * stores.1, 1)
            .map_err(err("the GPU's memory"))?
            .pop()
            .ok_or("the GPU's memory is no buffer")?;
        let host = rt
            .host_alloc_mapped(2 * half)
            .map_err(err("the host's memory"))?;
        let seen = rt.host_alloc_mapped(half).map_err(err("the slot"))?;
        let mut mark = || rt.event_create(0).map_err(err("an event"));
        let marks = [mark()?, mark()?];
        Ok(OnGpu {
            places: HashSet::from([host.dev_addr()]),
            rt,
            gpu,
            host: Some(host),
            seen,
            stores,
            marks,
            again: 0,
        })
    }

    fn host(&self) -> Result<&MappedHostAlloc, String> {
        self.host
            .as_ref()
            .ok_or_else(|| "the host's memory is gone".into())
    }

    fn at(&self, (side, at): (Side, usize)) -> Result<RawAddr, String> {
        Ok(match side {
            Side::Gpu => {
                let far = at / self.stores.0 * self.stores.1 + at % self.stores.0;
                Device(self.gpu.addr() + far as u64)
            }
            Side::Host => MappedHost(self.host()?.dev_addr() + at as u64),
        })
    }
}

impl Memories for OnGpu<'_> {
    fn renew(&mut self) -> Result<(), String> {
        let old = self.host.take().ok_or("the host's memory is gone")?;
        let n = old.len();
        self.rt.idle().map_err(err("a wait"))?.give_back(old);
        let new = self
            .rt
            .host_alloc_mapped(n)
            .map_err(err("the host's memory anew"))?;
        self.again += u64::from(!self.places.insert(new.dev_addr()));
        self.host = Some(new);
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Result<(), String> {
        let host = self.host.as_mut().ok_or("the host's memory is gone")?;
        host.write(0, bytes);
        Ok(())
    }
    fn one(&mut self, stream: u32, m: &Move) -> Result<(), String> {
        let mut done = 0;
        while done < m.n {
            let (to, from) = ((m.to.0, m.to.1 + done), (m.from.0, m.from.1 + done));
            // To the end of the store on either side, where the next one does not stand behind it.
            let left = |(side, at): (Side, usize)| match side {
                Side::Gpu if self.stores.0 < self.stores.1 => self.stores.0 - at % self.stores.0,
                _ => m.n,
            };
            let n = (m.n - done).min(left(to)).min(left(from));
            let (to, from) = (self.at(to)?, self.at(from)?);
            self.rt
                .copy_raw(stream, to, from, n)
                .map_err(err("a copy"))?;
            done += n;
        }
        Ok(())
    }
    fn list(&mut self, stream: u32, moves: &[Move]) -> Result<(), String> {
        let piece = |m: &Move| {
            let (to, from) = (self.at(m.to)?, self.at(m.from)?);
            self.rt.piece(to, from, m.n).map_err(err("a piece"))
        };
        let pieces = moves.iter().map(piece).collect::<Result<Vec<_>, _>>()?;
        self.rt
            .copy_batch(stream, &pieces)
            .map_err(err("a list of copies"))
    }
    fn behind(&mut self, stream: u32) -> Result<(), String> {
        let other = 1 - stream;
        let mark = self.marks[other as usize];
        self.rt
            .event_record_on(other, mark)
            .map_err(err("a mark"))?;
        self.rt
            .stream_wait_event(stream, mark)
            .map_err(err("a wait of a stream"))
    }
    fn settle(&mut self) -> Result<(), String> {
        self.rt.stream_sync().map_err(err("the host's wait"))
    }
    fn look(&mut self, side: Side, out: &mut [u8]) -> Result<(), String> {
        let from = match side {
            Side::Host => self.host()?,
            Side::Gpu => {
                let store = self.stores.0;
                for at in (0..out.len()).step_by(store) {
                    let to = MappedHost(self.seen.dev_addr() + at as u64);
                    let from = self.at((Side::Gpu, at))?;
                    self.rt
                        .copy_raw(0, to, from, store.min(out.len() - at))
                        .map_err(err("the look"))?;
                }
                self.rt.stream_sync().map_err(err("the look's wait"))?;
                &self.seen
            }
        };
        from.read(0, out)
            .map_err(err("a read of the host's memory"))
    }
}
