//! Runs a deployment's plans on the simulated device from the plan data alone: allocations, buffer
//! addresses, launch arguments and shapes are what the frame and the launches say.
#![allow(dead_code, reason = "each test target uses part of the support")]
use coral_simulated_driver::device::{run_alone, ArgKind, DeviceMem, KernelArg, KernelTable, BASE};
use coral_cpu_kernels::table;
use coral_plan_ir::data::{AffineData, ArgData, DeploymentData, LaunchData};
use coral_plan_analysis::args::{DeviceAddr, RealArgs};
use coral_plan_ir::ids::BufferIx;
use coral_test_plans::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST, HOST_SLICE_DIGEST};
use coral_test_plans::tiny::record::{value, PlanMemory};
use std::collections::BTreeMap;

/// The devices' memory and the parameters of the record that runs.
pub struct Machine<'a> {
    data: &'a DeploymentData,
    table: KernelTable,
    /// Per device: its memory.
    mem: BTreeMap<u64, DeviceMem>,
    memory: PlanMemory,
    /// Per piece of memory: the first byte's address.
    starts: Vec<u64>,
    /// The record's parameters.
    pub params: Vec<i64>,
    /// Whether each run is kept in `ran`.
    pub keep: bool,
    /// The runs kept, in order.
    pub ran: Vec<Ran>,
    /// What a control does to what each card sends in a call of all cards.
    pub sent: fn(&mut Vec<Vec<u8>>),
}

/// One run of a plan, as the sourcing test reads it: the plan, its arguments, and each piece of
/// memory (device, first byte's address, bytes) at the run's start and at its end.
pub struct Ran {
    pub plan: usize,
    pub args: RealArgs,
    pub entry: Vec<(u64, u64, Vec<u8>)>,
    pub exit: Vec<(u64, u64, Vec<u8>)>,
}

impl Clone for Ran {
    fn clone(&self) -> Ran {
        let args = RealArgs {
            ints: self.args.ints.clone(),
            base: self.args.base.clone(),
        };
        Ran {
            plan: self.plan,
            args,
            entry: self.entry.clone(),
            exit: self.exit.clone(),
        }
    }
}

impl<'a> Machine<'a> {
    /// The devices at parameters `params`. `name` says which piece of memory an allocation of a
    /// plan is.
    pub fn new(
        data: &'a DeploymentData,
        params: Vec<i64>,
        name: impl Fn(usize, usize) -> String,
    ) -> Machine<'a> {
        Machine::new_at(data, params, name, true)
    }

    /// The devices at parameters `params`; when `apart`, each device's memory is numbered from its
    /// own range (2^36 bytes a device, as one process's address space has them), else every
    /// device's from the simulator's one base.
    pub fn new_at(
        data: &'a DeploymentData,
        params: Vec<i64>,
        name: impl Fn(usize, usize) -> String,
        apart: bool,
    ) -> Machine<'a> {
        let memory = PlanMemory::new(data, &params, name);
        let mut mem: BTreeMap<u64, DeviceMem> = BTreeMap::new();
        let open = |d: u64| {
            if apart {
                DeviceMem::new_in(BASE + (d << 36), 1 << 36)
            } else {
                DeviceMem::new()
            }
        };
        let mut alloc = |(d, n): &(u64, u64)| {
            mem.entry(*d)
                .or_insert_with(|| open(*d))
                .alloc(*n as usize)
                .expect("room")
        };
        let starts = memory.pieces.iter().map(&mut alloc).collect();
        Machine {
            data,
            table: table().expect("kernels"),
            mem,
            memory,
            starts,
            params,
            keep: false,
            ran: vec![],
            sent: |_| (),
        }
    }

    fn device(&self, plan: usize, b: BufferIx) -> u64 {
        let frame = &self.data.plans[plan].frame;
        frame.allocs[frame.buffers[b.0 as usize].alloc as usize].device
    }

    fn base(&self, plan: usize, b: BufferIx) -> u64 {
        self.memory
            .bases(self.data, plan, &self.params, &self.starts)[b.0 as usize]
            .2
    }

    /// Stores `bytes` at the start of a buffer.
    pub fn write(&mut self, plan: usize, b: BufferIx, bytes: &[u8]) {
        self.write_at(plan, b, 0, bytes);
    }

    /// Stores `bytes` at byte `offset` of a buffer.
    pub fn write_at(&mut self, plan: usize, b: BufferIx, offset: u64, bytes: &[u8]) {
        let at = self.base(plan, b) + offset;
        let mem = self.mem.get_mut(&self.device(plan, b)).expect("a device");
        mem.write(at, bytes).expect("in the buffer");
    }

    /// The i64 number at `index` of a buffer.
    pub fn word(&self, plan: usize, b: BufferIx, index: usize) -> i64 {
        let mem = &self.mem[&self.device(plan, b)];
        let bytes = mem
            .read(self.base(plan, b) + 8 * index as u64, 8)
            .expect("in the buffer");
        i64::from_le_bytes(bytes.try_into().expect("8 bytes"))
    }

    /// The `n` 32-bit floats of a buffer from number `first` on.
    pub fn floats_at(&self, plan: usize, b: BufferIx, first: usize, n: usize) -> Vec<f32> {
        let mem = &self.mem[&self.device(plan, b)];
        let bytes = mem
            .read(self.base(plan, b) + 4 * first as u64, 4 * n)
            .expect("in the buffer");
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect()
    }

    /// Every piece of memory: its device, its first byte's address and its bytes.
    pub fn pieces(&self) -> Vec<(u64, u64, Vec<u8>)> {
        let piece = |(i, (device, len)): (usize, &(u64, u64))| {
            (
                *device,
                self.starts[i],
                self.mem[device]
                    .read(self.starts[i], *len as usize)
                    .expect("a piece"),
            )
        };
        self.memory.pieces.iter().enumerate().map(piece).collect()
    }

    /// The arguments a record of `plan` runs with now: the parameters and each buffer's address.
    pub fn args(&self, plan: usize) -> RealArgs {
        let bases = self
            .memory
            .bases(self.data, plan, &self.params, &self.starts);
        RealArgs {
            ints: self.params.clone(),
            base: bases
                .iter()
                .map(|(_, d, a)| DeviceAddr {
                    device: *d,
                    offset: *a,
                })
                .collect(),
        }
    }

    /// Runs every launch of a plan in order; kept in `ran` when `keep` is set.
    pub fn run(&mut self, plan: usize) {
        let kept = self.keep.then(|| (self.args(plan), self.pieces()));
        self.run_launches(plan);
        if let Some((args, entry)) = kept {
            let exit = self.pieces();
            self.ran.push(Ran {
                plan,
                args,
                entry,
                exit,
            });
        }
    }

    fn run_launches(&mut self, plan: usize) {
        let data = self.data;
        for unit in &data.plans[plan].units {
            for (launch, event) in data.contracts[unit.contract.0 as usize]
                .events
                .iter()
                .flat_map(|e| e.launches.iter().map(move |l| (l, e)))
            {
                if launch.comm.is_some() {
                    // One call of all cards: it is done where the first of them stands.
                    if std::ptr::eq(launch, &event.launches[0]) {
                        self.gather(plan, &event.launches);
                    }
                    continue;
                }
                let slots: Vec<KernelArg> =
                    launch.args.iter().map(|a| self.slot(plan, a)).collect();
                if launch.digest == COPY_DIGEST || launch.digest == HOST_COPY_DIGEST {
                    self.copy(plan, launch);
                    continue;
                }
                if launch.digest == HOST_SLICE_DIGEST {
                    self.cut(launch.device, &slots);
                    continue;
                }
                // The reading host only reads the output the test then takes from the host buffer.
                if launch.digest == HOST_READ_DIGEST {
                    continue;
                }
                let digest: [u8; 32] = launch.digest.as_slice().try_into().expect("a digest");
                let shape = |s: &[AffineData]| -> [u32; 3] {
                    let all: Vec<u32> = s.iter().map(|a| self.read(a) as u32).collect();
                    all.try_into().expect("three sizes")
                };
                let shapes = (shape(&launch.grid), shape(&launch.block));
                let mem = self.mem.get_mut(&launch.device).expect("a device");
                run_alone(&self.table, &digest, shapes.0, shapes.1, &slots, mem).expect("runs");
            }
        }
    }

    /// The host's cut of a weight: from, to, the weight's rows and columns, the first column of the
    /// part and its number of them, the bytes of a number.
    fn cut(&mut self, host: u64, slots: &[KernelArg]) {
        let words: Vec<u64> = slots.iter().map(|a| a.word).collect();
        let [from, to, rows, columns, first, count, width] = words[..] else {
            panic!("one run of columns")
        };
        let mem = self.mem.get_mut(&host).expect("a device");
        for row in 0..rows {
            let run = mem
                .read(
                    from + (row * columns + first) * width,
                    (count * width) as usize,
                )
                .expect("in the buffer");
            mem.write(to + row * count * width, &run)
                .expect("in the buffer");
        }
    }

    /// An all-gather of 32-bit floats, the only call between cards that the CPU's plans have: each
    /// card sends so many numbers, and block `k` of what each gets is card `k`'s.
    fn gather(&mut self, plan: usize, all: &[LaunchData]) {
        let (mut sent, mut to) = (vec![], vec![]);
        for l in all {
            let slots: Vec<KernelArg> = l.args.iter().map(|a| self.slot(plan, a)).collect();
            let [send, receive, count] = slots[..] else {
                panic!("a gather names what it sends, where it goes and how much")
            };
            assert_eq!(l.comm, all[0].comm, "two communicators in one call");
            sent.push(
                self.mem[&l.device]
                    .read(send.word, 4 * count.word as usize)
                    .expect("in the buffer"),
            );
            to.push((l.device, receive.word));
        }
        (self.sent)(&mut sent);
        let whole = sent.concat();
        for (device, at) in to {
            self.mem
                .get_mut(&device)
                .expect("a device")
                .write(at, &whole)
                .expect("in the buffer");
        }
    }

    /// A copy, between two devices or on one: from, to, bytes.
    fn copy(&mut self, plan: usize, l: &LaunchData) {
        let [ArgData::Ptr { buffer: from, .. }, ArgData::Ptr { buffer: to, .. }, ArgData::Scalar { .. }] =
            l.args[..]
        else {
            panic!("a copy names where it writes, where it reads and how much");
        };
        let slots: Vec<KernelArg> = l.args.iter().map(|a| self.slot(plan, a)).collect();
        let bytes = self.mem[&self.device(plan, from)].read(slots[0].word, slots[2].word as usize);
        let mem = self.mem.get_mut(&self.device(plan, to)).expect("a device");
        mem.write(slots[1].word, &bytes.expect("in the buffer"))
            .expect("in the buffer");
    }

    fn read(&self, a: &AffineData) -> u64 {
        assert!(a.words.is_empty());
        value(&a.linear, &self.params) as u64
    }

    fn slot(&self, plan: usize, a: &ArgData) -> KernelArg {
        match a {
            ArgData::Ptr { buffer, offset } => KernelArg {
                kind: ArgKind::Ptr,
                word: self.base(plan, *buffer) + self.read(offset),
                width: 8,
            },
            ArgData::Scalar { value, width: 8 } => KernelArg {
                kind: ArgKind::Scalar,
                word: self.read(value),
                width: 8,
            },
            _ => panic!("no kernel of the tiny plans has another kind of argument"),
        }
    }
}

/// Numbers as the device stores them.
pub fn floats(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|x| x.to_le_bytes()).collect()
}
