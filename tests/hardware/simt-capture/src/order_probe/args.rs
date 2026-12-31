//! **10. A call's arguments are taken when the call is made**: the host writes other arguments into
//! the same block right after a launch, and right after a launch was captured. The block is the
//! bindings' `KernelArgs`, whose storage stays where it is when it is written again; the backend's
//! packed form cannot be written again, so this case calls the HIP bindings directly, in a process
//! of its own. Control: the block written before the call.
use crate::common::*;
use crate::orders::Cell;
use coral_driver_hip::{LiveHipFfi, RocmClosure};
use coral_backend_gpu::device::RawAddr::{Device, MappedHost};
use coral_backend_gpu::files::KernelFile;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_backend_gpu::pack::Slot;
use coral_driver_ffi::{
    DeviceBuffer, GraphHandle, KernelArgs, KernelHandle, MappedHostAlloc, PinnedBytes, VendorError,
};

const ROWS: u64 = 4;
const BLOCK: usize = rows_bytes(ROWS) as usize;
const BIG_ROWS: u64 = 16384;
const SLOW: usize = 64;

fn err(what: &'static str) -> impl Fn(VendorError) -> String {
    move |e| vendor(what, e.code())
}

/// The slots written into `args`, in the storage it has.
fn write(args: &mut KernelArgs, slots: &[Slot]) -> Result<(), String> {
    args.clear();
    for s in slots {
        let went = match *s {
            Slot::Ptr(a) => args.add_address(a),
            Slot::Null => args.add_number(0, 8),
            Slot::Scalar { value, width } => args.add_number(value, width),
        };
        if !went {
            return Err("an argument that no launch takes".into());
        }
    }
    Ok(())
}

/// One GPU through the bindings: two inputs, two outputs, and the words of the norm from one to the
/// other.
struct Direct {
    rt: LiveHipFfi,
    id: KernelHandle,
    grid: [u32; 3],
    host: MappedHostAlloc,
    /// Inputs 0 and 1, outputs 2 and 3; then the scratch norm's input and output, the weight.
    bufs: Vec<DeviceBuffer>,
    /// The launch the block says at the call, and the one written over it.
    said: Vec<Slot>,
    other: Vec<Slot>,
    big: (KernelArgs, [u32; 3]),
}

impl Direct {
    fn open(
        k: &KernelFile,
        closure: &[PinnedFile],
    ) -> Result<(Direct, std::sync::Arc<RocmClosure>), String> {
        let refs: Vec<(&str, &[u8], [u8; 32])> = closure
            .iter()
            .map(|(p, b, d)| (p.as_str(), b.as_slice(), *d))
            .collect();
        let closure =
            RocmClosure::require_pinned(&refs).map_err(|e| format!("the closure: {e:?}"))?;
        let rt = LiveHipFfi::open_on_device(0).map_err(|e| format!("the runtime: {e:?}"))?;
        let code =
            PinnedBytes::check(&k.code, &k.code_sha256).map_err(|_| "the object is off its pin")?;
        let name = std::ffi::CString::new(k.symbol.clone()).map_err(|_| "a symbol with a NUL")?;
        let id = rt
            .register_pinned(&code, &name, [1; 3], k.block, k.smem, false)
            .map_err(err("the norm"))?;
        let big = rows_bytes(BIG_ROWS) as usize;
        let sizes = [BLOCK, BLOCK, BLOCK, BLOCK, big, big, rows_bytes(1) as usize];
        let bufs = sizes
            .iter()
            .map(|&n| rt.malloc(n).map_err(err("alloc")))
            .collect::<Result<Vec<_>, _>>()?;
        let at: Vec<u64> = bufs.iter().map(|b| b.addr()).collect();
        let (said, grid) = norm_words(false, ROWS, [at[0], at[6], at[2]])?;
        let (other, _) = norm_words(false, ROWS, [at[1], at[6], at[3]])?;
        let (words, big_grid) = norm_words(false, BIG_ROWS, [at[4], at[6], at[5]])?;
        let mut big_args = KernelArgs::new();
        write(&mut big_args, &words)?;
        let host = rt.host_alloc_mapped(big).map_err(err("a host slot"))?;
        let mut d = Direct {
            rt,
            id,
            grid,
            host,
            bufs,
            said,
            other,
            big: (big_args, big_grid),
        };
        let mut rng = Lcg(0x0a0a_0a0a);
        for (i, n) in [
            (0, BLOCK),
            (1, BLOCK),
            (4, big),
            (6, rows_bytes(1) as usize),
        ] {
            d.put(i, &rng.bytes(n / 2, 1.0))?;
        }
        Ok((d, closure))
    }

    fn put(&mut self, i: usize, bytes: &[u8]) -> Result<(), String> {
        self.host.write(0, bytes);
        let to = Device(self.bufs[i].addr());
        self.rt
            .copy_raw(0, to, MappedHost(self.host.dev_addr()), bytes.len())
            .map_err(err("an upload"))?;
        self.rt.stream_sync().map_err(err("a wait"))
    }

    fn get(&mut self, i: usize) -> Result<Vec<u8>, String> {
        let from = Device(self.bufs[i].addr());
        self.rt
            .copy_raw(0, MappedHost(self.host.dev_addr()), from, BLOCK)
            .map_err(err("a read-back"))?;
        self.rt.stream_sync().map_err(err("a wait"))?;
        self.host.to_vec(0, BLOCK).map_err(err("the slot"))
    }

    /// Both outputs poisoned, then slow work queued, so that a launch runs long after its call.
    fn start(&mut self) -> Result<(), String> {
        for i in [2, 3] {
            self.put(i, &[POISON; BLOCK])?;
        }
        for _ in 0..SLOW {
            self.rt
                .launch_with_args_on(0, self.id, &self.big.0, Some(self.big.1))
                .map_err(err("slow work"))?;
        }
        Ok(())
    }

    /// The launch of `args`. The block is written over right after the call, and with `broken`
    /// before it too.
    fn launch(&mut self, args: &mut KernelArgs, broken: bool) -> Result<(), String> {
        write(args, &self.said)?;
        if broken {
            write(args, &self.other)?;
        }
        self.rt
            .launch_with_args_on(0, self.id, args, Some(self.grid))
            .map_err(err("the launch"))?;
        write(args, &self.other)
    }

    fn capture(&mut self, args: &mut KernelArgs, broken: bool) -> Result<GraphHandle, String> {
        self.rt.begin_capture().map_err(err("begin_capture"))?;
        let launched = self.launch(args, broken);
        let exec = self.rt.end_capture().map_err(err("end_capture"))?;
        launched.map(|()| exec)
    }

    /// Whether the slow work still runs, by an event recorded behind it.
    fn still_running(&mut self, mark: coral_driver_ffi::EventHandle) -> Result<bool, String> {
        Ok(!self.rt.event_query(mark).map_err(err("a query"))?)
    }

    /// What is wrong with the outputs: the launch as first said wrote output 2, and nothing wrote
    /// output 3.
    fn wrong(&mut self, want: &[u8]) -> Result<Option<String>, String> {
        let (said, other) = (self.get(2)?, self.get(3)?);
        Ok(compare("the output first named", &said, want).or(compare(
            "the other output",
            &other,
            &[POISON; BLOCK],
        )))
    }
}

/// The cells of statement 10: a launch, and a captured launch replayed (its block written again
/// before every replay).
pub fn arguments(k: &KernelFile, closure: &[PinnedFile], trials: u32) -> Result<Vec<Cell>, String> {
    let (mut d, _closure) = Direct::open(k, closure)?;
    let mut args = KernelArgs::new();
    write(&mut args, &d.said)?;
    d.rt.launch_with_args_on(0, d.id, &args, Some(d.grid))
        .map_err(err("the reference"))?;
    let want = d.get(2)?;
    if non_finite(&want) > 0 {
        return Err("the reference holds a non-finite value".into());
    }
    let mark = d.rt.event_create(0).map_err(err("an event"))?;
    let mut launch = Cell::new("the block written right after the launch".into());
    let mut replay =
        Cell::new("the block written right after the capture, and before each replay".into());
    let graphs = [d.capture(&mut args, false)?, d.capture(&mut args, true)?];
    for _ in 0..trials {
        for (broken, &graph) in [false, true].into_iter().zip(&graphs) {
            for captured in [false, true] {
                d.start()?;
                d.rt.event_record_on(0, mark).map_err(err("the mark"))?;
                if captured {
                    write(&mut args, &d.other)?;
                    d.rt.graph_launch(graph).map_err(err("a replay"))?;
                } else {
                    d.launch(&mut args, broken)?;
                }
                let queued = d.still_running(mark)?;
                d.rt.stream_sync().map_err(err("a wait"))?;
                let bad = d.wrong(&want)?;
                let cell = if captured { &mut replay } else { &mut launch };
                if broken {
                    cell.out.control(bad.is_some())
                } else {
                    cell.run(bad, queued)
                }
            }
        }
    }
    Ok(vec![launch, replay])
}
