//! A program from outside that uses both drivers of Coral's standard library. Building it needs no
//! GPU, and nothing here runs on one.
#![forbid(unsafe_code)]

macro_rules! by_driver {
    ($(#[$doc:meta])* $driver:ident, $live:ident) => {
        $(#[$doc])*
        pub mod $driver {
            use coral_std::drivers::$driver::{
                ClusterReq, DeviceBuffer, DeviceFacts, DeviceMemory, DriverRuntime, FfiErr, Idle,
                KernelArgs, KernelHandle, $live, MappedHostAlloc, PinnedBytes, RawAddr, TakenCopy,
                Teardown, VendorError,
            };

            /// The device `device`.
            pub fn open(device: i32) -> Result<$live, FfiErr> {
                $live::open_on_device(device)
            }

            /// `bytes`, to the device and back.
            pub fn round_trip(gpu: &mut $live, bytes: &[u8]) -> Result<Vec<u8>, VendorError> {
                let mut host: MappedHostAlloc = gpu.host_alloc_mapped(2 * bytes.len())?;
                let there: DeviceBuffer = gpu.malloc(bytes.len())?;
                host.write(0, bytes);
                let (near, far) = (host.dev_addr(), RawAddr::Device(there.addr()));
                gpu.copy_raw(0, far, RawAddr::MappedHost(near), bytes.len())?;
                gpu.stream_sync()?;
                let back = RawAddr::MappedHost(near + bytes.len() as u64);
                let piece: TakenCopy = gpu.piece(back, far, bytes.len())?;
                gpu.copy_batch(0, &[piece])?;
                gpu.stream_sync()?;
                let out = host.to_vec(bytes.len(), bytes.len());
                let mut idle: Idle<'_> = gpu.idle()?;
                idle.give_back(host);
                out
            }

            /// A kernel that a program keeps, to launch it more than once.
            pub struct Loaded {
                kernel: KernelHandle,
                /// What it asks of the launch, if it asks for a cluster.
                pub cluster: Option<ClusterReq>,
            }

            impl Loaded {
                /// The kernel `name` of `code`, on one block of one thread.
                pub fn new(
                    gpu: &$live,
                    code: &PinnedBytes<'_>,
                    name: &std::ffi::CStr,
                ) -> Result<Loaded, VendorError> {
                    let kernel = gpu.register_pinned(code, name, [1; 3], [1; 3], 0, false)?;
                    let cluster = gpu.kernel_cluster_req(kernel);
                    Ok(Loaded { kernel, cluster })
                }

                /// Launches it with `args`.
                pub fn launch(&self, gpu: &mut $live, args: &KernelArgs) -> Result<(), VendorError> {
                    gpu.launch_with_args(self.kernel, args, None)
                }
            }

            /// What the device says of itself, its memory, and the end of its work.
            pub fn about(gpu: &DriverRuntime) -> Result<(DeviceFacts, DeviceMemory, Teardown), VendorError> {
                Ok((gpu.device_facts(), gpu.mem_info()?, gpu.teardown()))
            }
        }
    };
}

by_driver! {
    /// NVIDIA GPUs.
    cuda, LiveCudaFfi
}
by_driver! {
    /// AMD GPUs.
    hip, LiveHipFfi
}
