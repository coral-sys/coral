//! Finds the MI210s of this machine in the kernel driver's list. An MI250X has the same version
//! there, so each of its entries counts as an MI210.
use coral_server_startup::{Listed, NodesMemory};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Where the kernel driver lists its GPUs, a directory for each, and how an MI210 (gfx90a, version
/// 9.0.10) is written there.
const DRIVER_NODES: &str = "/sys/class/kfd/kfd/topology/nodes";
const VERSION: &str = "gfx_target_version ";
const GFX90A: u32 = 90010;
/// Where a GPU's PCI address is in its properties: the domain, and one number with the bus (times
/// 256), the device (times 8) and the function.
const DOMAIN: &str = "domain ";
const LOCATION: &str = "location_id ";
/// Where Linux lists the PCI devices, a directory for each, named by its address.
const PCI: &str = "/sys/bus/pci/devices";

/// The GPUs of this machine.
pub(crate) fn gpus() -> Result<Listed, String> {
    listed(Path::new(DRIVER_NODES))
}

/// Where Linux lists the process's own memory mappings, one per line, with the memory policy after
/// the address.
const OWN_MEMORY: &str = "/proc/self/numa_maps";

/// The free memory of the host's memory nodes that pinned memory is taken from: the node that this
/// process was started for (`numactl`), or else those that the MI210s are attached to.
pub(crate) fn nodes_memory() -> Option<NodesMemory> {
    let asked = std::fs::read_to_string(OWN_MEMORY)
        .ok()
        .and_then(|own| asked_for(&own));
    NodesMemory::of(match asked {
        Some(node) => vec![node],
        None => attached(Path::new(DRIVER_NODES), Path::new(PCI)),
    })
}

/// The memory node that the process's policy names first, read from its mappings `own`: that of
/// `numactl --preferred` or `--membind`. ROCm asks only this first node for pinned memory. `None`:
/// no policy, or one of another kind; ROCm then uses the node of the GPU that it pins for.
fn asked_for(own: &str) -> Option<u32> {
    let (kind, nodes) = own
        .lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .split_once(':')?;
    let first = nodes.split([',', '-']).next()?;
    ["prefer", "bind"]
        .contains(&kind.split('=').next()?)
        .then(|| first.parse().ok())?
}

/// The memory of each MI210 of this machine in bytes, as the kernel driver reports it: that of the
/// smallest.
pub(crate) fn card_memory() -> Option<u64> {
    least_memory(Path::new(DRIVER_NODES), Path::new(PCI))
}

/// The number after `key` in a GPU's properties.
fn property(text: &str, key: &str) -> Option<u32> {
    text.lines()
        .find_map(|l| l.trim().strip_prefix(key)?.trim().parse().ok())
}

/// The number in the file `file` of each MI210's PCI device, for the MI210s that the driver lists
/// under `nodes` and the PCI devices under `devices`. `None`: there is no list, or one of the
/// MI210s has no such number.
fn of_each<N: FromStr>(nodes: &Path, devices: &Path, file: &str) -> Option<Vec<N>> {
    let list = std::fs::read_dir(nodes).ok()?;
    let texts = list
        .filter_map(Result::ok)
        .filter_map(|e| std::fs::read_to_string(e.path().join("properties")).ok());
    let of = |text: String| {
        let (domain, at) = (property(&text, DOMAIN)?, property(&text, LOCATION)?);
        let address = format!(
            "{domain:04x}:{:02x}:{:02x}.{}",
            at >> 8,
            (at >> 3) & 31,
            at & 7
        );
        std::fs::read_to_string(devices.join(address).join(file))
            .ok()?
            .trim()
            .parse()
            .ok()
    };
    texts
        .filter(|t| property(t, VERSION) == Some(GFX90A))
        .map(of)
        .collect()
}

/// The memory nodes of the MI210s, sorted and without duplicates. Empty if one of them is not
/// known: Linux writes -1 for a device whose node it does not know.
fn attached(nodes: &Path, devices: &Path) -> Vec<u32> {
    let own: BTreeSet<u32> = of_each(nodes, devices, "numa_node")
        .unwrap_or_default()
        .into_iter()
        .collect();
    own.into_iter().collect()
}

/// The memory in bytes of the MI210 with the least. `None`: one of them does not report its own, or
/// there is none.
fn least_memory(nodes: &Path, devices: &Path) -> Option<u64> {
    of_each(nodes, devices, "mem_info_vram_total")?
        .into_iter()
        .min()
}

/// The driver's GPUs under `nodes`. Refused: no gfx90a is there.
fn listed(nodes: &Path) -> Result<Listed, String> {
    let list = std::fs::read_dir(nodes)
        .map_err(|e| format!("no MI210 device: {}: {e}", nodes.display()))?;
    // Each node's version; 0 is a node that is not a GPU. A node that cannot be read is skipped:
    // the vendor's library cannot open it either.
    let version = |dir: PathBuf| {
        property(
            &std::fs::read_to_string(dir.join("properties")).ok()?,
            VERSION,
        )
    };
    let versions: Vec<u32> = list
        .filter_map(Result::ok)
        .filter_map(|e| version(e.path()))
        .filter(|v| *v != 0)
        .collect();
    match versions.iter().filter(|v| **v == GFX90A).count() {
        0 => Err(format!(
            "no MI210 device: the driver lists none under {}",
            nodes.display()
        )),
        own => Ok(Listed {
            own,
            all: versions.len(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A new directory of the test's own.
    fn dir(name: &str) -> Result<PathBuf, std::io::Error> {
        let d =
            std::env::temp_dir().join(format!("coral-serve-mi210-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d)?;
        Ok(d)
    }

    /// Node `n` of a driver's list in `nodes`, of version `version`.
    fn node(nodes: &Path, n: &str, version: &str) -> Result<(), std::io::Error> {
        std::fs::create_dir_all(nodes.join(n))?;
        std::fs::write(
            nodes.join(n).join("properties"),
            format!("simd_count 0\ngfx_target_version {version}\n"),
        )
    }

    /// With a CPU node, another GPU and an MI210 the list has one MI210 and two GPUs. Without the
    /// MI210 it is refused, and so is a machine without the driver.
    #[test]
    fn only_an_mi210_in_the_drivers_list_is_found() -> Result<(), std::io::Error> {
        let nodes = dir("nodes")?;
        node(&nodes, "0", "0")?;
        assert!(
            listed(&nodes).is_err_and(|e| e.starts_with("no MI210 device: the driver lists none"))
        );
        node(&nodes, "1", "100300")?;
        assert!(listed(&nodes).is_err(), "another GPU is no MI210");
        node(&nodes, "2", "90010")?;
        assert_eq!(listed(&nodes), Ok(Listed { own: 1, all: 2 }));
        std::fs::remove_dir_all(&nodes)?;
        assert!(listed(&nodes).is_err_and(|e| e.starts_with("no MI210 device: ")));
        Ok(())
    }

    /// **The node that the process was started for**, as Linux writes it: a preferred or bound
    /// policy, with or without a mode flag, names the first of its nodes. Any other policy, or
    /// none, names no node.
    #[test]
    fn a_policy_names_the_node_that_is_asked() {
        let of = |policy: &str| {
            asked_for(&format!(
                "55d0a000 {policy} file=/usr/bin/coral mapped=9\n7f00 bind:7 anon=1\n"
            ))
        };
        for (policy, node) in [
            ("prefer:0", 0),
            ("bind:1", 1),
            ("prefer=static:1", 1),
            ("bind:2-3", 2),
            ("bind:3,5", 3),
        ] {
            assert_eq!(of(policy), Some(node), "{policy}");
        }
        for policy in [
            "default",
            "local",
            "interleave:0-1",
            "prefer",
            "prefer (many):0",
            "prefer:",
            "prefer:x",
        ] {
            assert_eq!(of(policy), None, "{policy}");
        }
        assert_eq!(asked_for(""), None);
    }

    /// **The memory nodes of the MI210s, without duplicates**, and not those of processors or other
    /// GPUs. If the node of one MI210 is not known, the result is empty.
    #[test]
    fn the_memory_nodes_are_those_the_mi210s_are_attached_to() -> Result<(), std::io::Error> {
        let (nodes, devices) = (dir("attached")?, dir("devices")?);
        let gpu = |n: &str, version: &str, (at, address): (u32, &str), on: &str| {
            std::fs::create_dir_all(nodes.join(n))?;
            let text = format!("location_id {at}\ndomain 0\ngfx_target_version {version}\n");
            std::fs::write(nodes.join(n).join("properties"), text)?;
            std::fs::create_dir_all(devices.join(address))?;
            std::fs::write(devices.join(address).join("numa_node"), format!("{on}\n"))
        };
        node(&nodes, "0", "0")?;
        assert_eq!(attached(&nodes, &devices), [0u32; 0], "no GPU");
        gpu("1", "100300", (0x0100, "0000:01:00.0"), "0")?;
        gpu("2", "90010", (0xa300, "0000:a3:00.0"), "1")?;
        gpu("3", "90010", (0xc32a, "0000:c3:05.2"), "1")?;
        assert_eq!(attached(&nodes, &devices), [1]);
        gpu("4", "90010", (0x2300, "0000:23:00.0"), "0")?;
        assert_eq!(attached(&nodes, &devices), [0, 1]);
        gpu("4", "90010", (0x2300, "0000:23:00.0"), "-1")?;
        assert_eq!(
            attached(&nodes, &devices),
            [0u32; 0],
            "a node that Linux does not know"
        );
        std::fs::remove_dir_all(devices.join("0000:23:00.0"))?;
        assert_eq!(
            attached(&nodes, &devices),
            [0u32; 0],
            "a GPU that is no PCI device"
        );
        std::fs::remove_dir_all(&nodes)?;
        std::fs::remove_dir_all(&devices)?;
        assert_eq!(attached(&nodes, &devices), [0u32; 0], "no list");
        Ok(())
    }

    /// **A start counts with the memory of the smallest MI210**, not of another GPU. If one MI210
    /// does not report its memory, the result is unknown.
    #[test]
    fn the_memory_is_that_of_the_smallest_mi210() -> Result<(), std::io::Error> {
        let (nodes, devices) = (dir("memory")?, dir("memory-devices")?);
        let gpu = |n: &str, version: &str, (at, address): (u32, &str), has: Option<u64>| {
            std::fs::create_dir_all(nodes.join(n))?;
            let text = format!("location_id {at}\ndomain 0\ngfx_target_version {version}\n");
            std::fs::write(nodes.join(n).join("properties"), text)?;
            std::fs::create_dir_all(devices.join(address))?;
            has.map_or(Ok(()), |b| {
                std::fs::write(
                    devices.join(address).join("mem_info_vram_total"),
                    format!("{b}\n"),
                )
            })
        };
        node(&nodes, "0", "0")?;
        assert_eq!(least_memory(&nodes, &devices), None, "no GPU");
        gpu("1", "100300", (0x0100, "0000:01:00.0"), Some(1 << 30))?;
        gpu("2", "90010", (0xa300, "0000:a3:00.0"), Some(68_702_699_520))?;
        assert_eq!(least_memory(&nodes, &devices), Some(68_702_699_520));
        gpu("3", "90010", (0xc300, "0000:c3:00.0"), Some(68_702_699_519))?;
        assert_eq!(least_memory(&nodes, &devices), Some(68_702_699_519));
        gpu("4", "90010", (0x2300, "0000:23:00.0"), None)?;
        assert_eq!(least_memory(&nodes, &devices), None, "one does not tell");
        std::fs::remove_dir_all(&nodes)?;
        std::fs::remove_dir_all(&devices)?;
        assert_eq!(least_memory(&nodes, &devices), None, "no list");
        Ok(())
    }
}
