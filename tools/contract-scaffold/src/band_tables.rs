//! The band tables that a group of GPUs runs its collectives under, for the launch digests. They
//! are the devices' own (`pins::TABLES` of `std/devices/h100` and `std/devices/mi210`), which this
//! program cannot depend on: it writes files that those crates are compiled from. So the texts are
//! read from the devices' files, and what stands beside a text is said again here. The tests hold
//! each table against the device's.
use coral_backend_cuda::nccl::TunerFile;
use coral_backend_gpu::backend::comms::bands::BandTable;

/// The H100's: that of two GPUs, then that of four.
pub(crate) const H100: [BandTable<TunerFile>; 2] = [
    BandTable {
        bands: include_str!("../../../std/devices/h100/src/collectives/bands.txt"),
        with: TunerFile::Plain,
    },
    BandTable {
        bands: include_str!("../../../std/devices/h100/src/collectives/bands_four.txt"),
        with: TunerFile::Sums {
            own_halves: [32_768, 33_554_432],
        },
    },
];

/// The MI210's: that whose all-reduce runs the ring, then that whose all-reduce runs the tree. Each
/// with its channels.
pub(crate) const MI210: [BandTable<u32>; 2] = [
    BandTable {
        bands: include_str!("../../../std/devices/mi210/src/collectives/bands.txt"),
        with: 32,
    },
    BandTable {
        bands: include_str!("../../../std/devices/mi210/src/collectives/bands_tree.txt"),
        with: 32,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// What a plug-in is, as values that compare: its name, and the halves that it makes itself.
    fn plug_in(t: TunerFile) -> (&'static str, Option<[u64; 2]>) {
        match t {
            TunerFile::Plain => ("Plain", None),
            TunerFile::Sums { own_halves } => ("Sums", Some(own_halves)),
        }
    }

    #[test]
    fn the_h100s_tables_are_the_devices() {
        let devices = coral_device_h100::pins::TABLES;
        assert_eq!(H100.len(), devices.len(), "the H100's number of tables");
        for (i, (here, device)) in H100.iter().zip(&devices).enumerate() {
            assert_eq!(here.bands, device.bands, "the H100's table {i}: its text");
            let (here, device) = (plug_in(here.with), plug_in(device.with));
            assert_eq!(here.0, device.0, "the H100's table {i}: its plug-in");
            assert_eq!(here.1, device.1, "the H100's table {i}: its own halves");
        }
    }

    #[test]
    fn the_mi210s_tables_are_the_devices() {
        let devices = coral_device_mi210::pins::TABLES;
        assert_eq!(MI210.len(), devices.len(), "the MI210's number of tables");
        for (i, (here, device)) in MI210.iter().zip(&devices).enumerate() {
            assert_eq!(here.bands, device.bands, "the MI210's table {i}: its text");
            assert_eq!(
                here.with, device.with,
                "the MI210's table {i}: its channels"
            );
        }
    }
}
