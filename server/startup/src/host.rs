//! How much host memory this process may still take, as Linux reports it, and whether a load fits
//! into it. Another program may take the memory a moment later.
//!
//! **What a load holds** (`load_fits`, [`LoadTakes`]):
//! - the scales that startup makes from those in the files
//! - the one weight that is on its way to a GPU
//! - pinned memory: a small ring for each GPU, the slots that a later step may use too, and the
//!   host cache
//! - the checkpoint's files, whole, with the tensors that the model does not read
//!
//! The files are there until the load is over: each weight's bytes are read where they lie. **On
//! several GPUs there is a moment before**: the card's collective library is opened while the files
//! are there, and may take gigabytes that it gives back at once. The larger of the two counts.
//! Startup itself adds up only the load plan, so it knows neither the scales nor the files.
//!
//! **Where the card's driver takes each weight as a copy of its own** (`LoadTakes::held`), there is
//! no pinned memory. What the driver holds at once stands in its place, with what the server itself
//! has: `Card::load_holds`.
//!
//! **Pinned memory must also fit into the memory nodes that it is taken from** (`pins_fit`). A host
//! with several processors has a part of its memory at each. The driver takes pinned memory from
//! the part that the GPUs are attached to, or from the one that the server was started for
//! (`numactl`), and the free memory of the whole host does not show how much is left there.
//!
//! **A number that cannot be read refuses nothing.** It is left out, and a host with too little
//! memory then fails late, in the middle of the load.
use crate::placement::LoadTakes;
use std::path::{Path, PathBuf};

/// What to do if the host has too little memory for the host cache. A target may have a cache
/// without being asked for one, so this names the option that turns it off.
pub(crate) const FEWER_HOST_CACHE_PAGES: &str =
    "start with fewer, or with --host-cache-pages 0 for none";

/// The files of a memory control group (cgroup), in one of Linux's two versions of them.
struct Version {
    /// Where the memory groups are, under the directory of all groups.
    under: &'static str,
    /// The most bytes that the group may hold.
    limit: &'static str,
    /// The bytes that it holds.
    held: &'static str,
    /// The lines of its `memory.stat` that count the files that the kernel only caches.
    cached: [&'static str; 2],
}

const FIRST: Version = Version {
    under: "memory",
    limit: "memory.limit_in_bytes",
    held: "memory.usage_in_bytes",
    cached: ["total_inactive_file ", "total_active_file "],
};
const SECOND: Version = Version {
    under: "",
    limit: "memory.max",
    held: "memory.current",
    cached: ["inactive_file ", "active_file "],
};

/// The number after `key` in `text`, which has a line `<key> <number>` for each key.
fn number(text: &str, key: &str) -> Option<u64> {
    text.lines()
        .find_map(|l| l.strip_prefix(key)?.split_whitespace().next()?.parse().ok())
}

/// The bytes that the group in `dir` may still take: its limit less what it holds. Files that the
/// kernel only caches do not count as held, as it drops them first. `None`: the group has no limit,
/// or one of the numbers cannot be read.
fn left(dir: &Path, version: &Version) -> Option<u64> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).ok();
    let bytes = |name: &str| read(name)?.trim().parse::<u64>().ok();
    let (limit, held, stat) = (
        bytes(version.limit)?,
        bytes(version.held)?,
        read("memory.stat")?,
    );
    let [inactive, active] = version.cached.map(|key| number(&stat, key));
    Some(limit.saturating_sub(held.saturating_sub(inactive?.saturating_add(active?))))
}

/// What each memory group around the process has left. `line` is one of `/proc/self/cgroup`,
/// `<number>:<controllers>:<path>`; version 2 names no controller.
fn around(line: &str, cgroups: &Path) -> Vec<u64> {
    let mut parts = line.splitn(3, ':').skip(1);
    let (Some(controllers), Some(path)) = (parts.next(), parts.next()) else {
        return vec![];
    };
    let version = match controllers {
        "" => &SECOND,
        names if names.split(',').any(|c| c == "memory") => &FIRST,
        _ => return vec![],
    };
    let top = cgroups.join(version.under);
    let own = top.join(path.trim_start_matches('/'));
    own.ancestors()
        .take_while(|dir| dir.starts_with(&top))
        .filter_map(|dir| left(dir, version))
        .collect()
}

/// **The bytes of host memory that this process may still take**: the least of what Linux says is
/// available (`<proc>/meminfo`) and what each control group around the process has left, in either
/// version (under `cgroups`). `None`: Linux reports none of them.
fn host_memory(proc: &Path, cgroups: &Path) -> Option<u64> {
    let read = |name: &str| std::fs::read_to_string(proc.join(name)).unwrap_or_default();
    let free = number(&read("meminfo"), "MemAvailable:").map(|kib| kib.saturating_mul(1024));
    free.into_iter()
        .chain(read("self/cgroup").lines().flat_map(|l| around(l, cgroups)))
        .min()
}

/// Where Linux reports the free memory, and where it keeps the groups that bound a process.
const PROC: &str = "/proc";
const CGROUPS: &str = "/sys/fs/cgroup";

/// The bytes of host memory that this process may still take, as this machine's Linux reports them
/// now. `None`: it does not report them.
pub fn free_host_memory() -> Option<u64> {
    host_memory(Path::new(PROC), Path::new(CGROUPS))
}

/// Where Linux reports the memory of each node of the host.
const NODES: &str = "/sys/devices/system/node";

/// Memory nodes of the host, and what is free on them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct NodesMemory {
    /// Their numbers in Linux.
    pub nodes: Vec<u32>,
    /// The bytes that they still have together: free memory, and files that the kernel only caches.
    pub bytes: u64,
}

impl NodesMemory {
    /// What `nodes` have now. `None`: the list is empty, or Linux does not report the memory of one
    /// of them.
    pub fn of(nodes: Vec<u32>) -> Option<NodesMemory> {
        let bytes = nodes_memory(Path::new(NODES), &nodes)?;
        Some(NodesMemory { nodes, bytes })
    }

    /// The host's other memory nodes, the lowest number first. Empty if Linux does not list them.
    pub(crate) fn others(&self) -> Vec<u32> {
        other_nodes(Path::new(NODES), &self.nodes)
    }
}

/// The numbers of the folders `<nodes>/node<n>` that are not in `on`.
fn other_nodes(nodes: &Path, on: &[u32]) -> Vec<u32> {
    let names = std::fs::read_dir(nodes)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name());
    let number = |name: std::ffi::OsString| name.to_str()?.strip_prefix("node")?.parse().ok();
    let mut all: Vec<u32> = names
        .filter_map(number)
        .filter(|n| !on.contains(n))
        .collect();
    all.sort_unstable();
    all
}

/// The bytes of [`NodesMemory`], as Linux reports them for each node in `<nodes>/node<n>/meminfo`.
fn nodes_memory(nodes: &Path, on: &[u32]) -> Option<u64> {
    let of = |n: &u32| {
        let text = std::fs::read_to_string(nodes.join(format!("node{n}")).join("meminfo")).ok()?;
        let bytes = |what: &str| number(&text, &format!("Node {n} {what}:"))?.checked_mul(1024);
        let [free, active, inactive] = ["MemFree", "Active(file)", "Inactive(file)"].map(bytes);
        free?.checked_add(active?)?.checked_add(inactive?)
    };
    if on.is_empty() {
        return None;
    }
    on.iter().try_fold(0u64, |sum, n| sum.checked_add(of(n)?))
}

/// The sizes in bytes of the files at `paths`. No file is read.
pub(crate) fn file_sizes(paths: impl Iterator<Item = PathBuf>) -> Result<Vec<u64>, String> {
    paths
        .map(|p| {
            std::fs::metadata(&p)
                .map(|m| m.len())
                .map_err(|e| format!("{}: {e}", p.display()))
        })
        .collect()
}

/// **Checks that a load of files of these `sizes`, which takes `takes` beside them, fits in `has`
/// bytes of memory.** Returns the most that the session may pin for slots and the host cache: what
/// is left beside the files, the scales that startup makes, the weight on its way and the rings.
/// The session does not count the rings itself, since they are no slots. Refused with every number,
/// and also if the sum does not fit in 64 bits.
pub(crate) fn load_fits(sizes: &[u64], takes: LoadTakes, has: u64) -> Result<u64, String> {
    let sum = |all: &[u64]| all.iter().try_fold(0u64, |sum, n| sum.checked_add(*n));
    let LoadTakes {
        made,
        largest_transient_slot_bytes,
        kept,
        opening,
        rings,
        ..
    } = takes;
    let over = || "the load takes over 2^64 bytes of host memory".to_string();
    let files = sum(sizes).ok_or_else(over)?;
    let pinned = takes.pinned().ok_or_else(over)?;
    if let (Some(needs), Some(held)) = (takes.at_once(sizes)?, takes.held) {
        if needs > has {
            return Err(format!(
                "the load takes {needs} bytes of host memory, and the host has {has}: {files} for the checkpoint's files, {made} for the scales that the start makes, {held} for the weights on their way to the card and for the server itself, and {kept} for the host cache"
            ));
        }
        // The session counts every slot for as long as it runs, though the driver holds a long copy
        // only until the card has it. So what is left takes the slots' own bytes again: this check
        // decides, and the session's does not refuse what it let through.
        return Ok((has - needs)
            .saturating_add(takes.staged)
            .saturating_add(kept));
    }
    let load = sum(&[files, made, largest_transient_slot_bytes, pinned]).ok_or_else(over)?;
    let opened = sum(&[files, opening]).ok_or_else(over)?;
    let needs = load.max(opened);
    if needs > has {
        let sent = pinned - kept;
        let parts = format!(
            "the load takes {needs} bytes of host memory, and the host has {has}: {files} for the checkpoint's files, {made} for the scales that the start makes, {largest_transient_slot_bytes} for the longest that is on its way to a GPU, and {sent} that are pinned for it"
        );
        // Before the load the files are in memory with only the opening beside them, and nothing
        // that a user may choose makes this less.
        if opened > load {
            return Err(format!(
                "the start takes {needs} bytes of host memory before the load, and the host has {has}: {files} for the checkpoint's files, and {opening} for a moment beside them, as the \
                 collective library is opened"
            ));
        }
        return Err(match kept {
            0 => parts,
            n => format!("{parts}; and {n} for the host cache: {FEWER_HOST_CACHE_PAGES}"),
        });
    }
    Ok(has - files - made - largest_transient_slot_bytes - rings)
}

/// **Checks that what a start of `takes` pins fits in the memory nodes `on`**: the slots and rings,
/// until the weights are on the GPUs, and beside them the host cache, for as long as the server
/// runs. Refused with every number. If it does not fit there, the driver takes the rest from
/// another node, or Linux swaps it out, and the GPUs' work can stop while pages move.
pub(crate) fn pins_fit(takes: LoadTakes, on: &NodesMemory) -> Result<(), String> {
    let kept = takes.kept;
    let pinned = takes
        .pinned()
        .ok_or("the start pins over 2^64 bytes of host memory")?;
    let sent = pinned - kept;
    let has = on.bytes;
    if pinned <= has {
        return Ok(());
    }
    let on = on
        .nodes
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let parts = format!(
        "the start pins {pinned} bytes of host memory until its weights are on the GPUs, and the host's memory node {on}, where pinned memory goes, has {has}, free or in cached files: {sent} for what the GPUs are sent"
    );
    Err(match kept {
        0 => parts,
        n => format!("{parts}; and {n} for the host cache, for as long as the server runs: {FEWER_HOST_CACHE_PAGES}"),
    })
}

/// **What a start says if its pinned memory fits in the memory nodes `on`, but not with the
/// checkpoint's `files` beside it.** The files and the scales made from them are the server's
/// ordinary memory until the weights are on the GPUs, and may lie there or on one of the `others`.
/// `None`: they fit, or there is no other node. This refuses nothing: with the files on another
/// node the same start is good, and nobody can tell beforehand where they will lie.
pub(crate) fn files_beside_pins(
    files: &[u64],
    takes: LoadTakes,
    on: &NodesMemory,
    others: &[u32],
) -> Option<String> {
    let own = files.iter().fold(
        takes
            .made
            .saturating_add(takes.largest_transient_slot_bytes),
        |sum, n| sum.saturating_add(*n),
    );
    let pinned = takes.pinned()?;
    let other = others
        .first()
        .filter(|_| own.saturating_add(pinned) > on.bytes)?;
    Some(format!(
        "the checkpoint's files take {own} bytes of memory while it loads, and beside the {pinned} that are pinned they do not fit in the {} bytes of memory node {:?}: start with `numactl --preferred-many={other}` (numactl 2.0.15 or newer), so that they lie on another",
        on.bytes, on.nodes
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A load that is too large is refused with every part of it. One of exactly as many bytes as
    /// the host has passes, and leaves the slots their own. **Each of the three parts is counted**
    /// (the files, the scales, and the rest): a host with room for any two of them is
    /// refused. A missing file is refused by its path.
    #[test]
    fn a_load_larger_than_the_free_memory_is_refused() -> Result<(), String> {
        let dir = std::env::temp_dir().join(format!("coral-serve-boot-fit-{}", std::process::id()));
        let paths = [dir.join("a"), dir.join("b")];
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        for (path, bytes) in paths.iter().zip([700, 300]) {
            std::fs::write(path, vec![0; bytes]).map_err(|e| e.to_string())?;
        }
        let sizes = file_sizes(paths.iter().cloned());
        assert_eq!(sizes, Ok(vec![700, 300]));
        std::fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
        assert!(file_sizes(paths.iter().cloned()).is_err_and(|e| e.contains("/a: ")));

        let takes = LoadTakes {
            made: 90,
            staged: 5,
            largest_transient_slot_bytes: 2,
            rings: 1,
            ..LoadTakes::default()
        };
        let fit = |has: u64| load_fits(&[700, 300], takes, has);
        // What is left beside the files, the copies, the one weight on its way and the ring. On the
        // smallest host that is exactly the slots' own bytes.
        assert_eq!((fit(1098), fit(1099)), (Ok(5), Ok(6)));
        for two in [1000 + 90, 1000 + 8, 90 + 8, 1097] {
            let why = format!(
                "the load takes 1098 bytes of host memory, and the host has {two}: 1000 for the checkpoint's files, 90 for the scales that the start makes, 2 for \
                 the longest that is on its way to a GPU, and 6 that are pinned for it"
            );
            assert_eq!(fit(two), Err(why));
        }
        // With a host cache there is a fourth part, which may be pinned as the slots may.
        let takes = LoadTakes { kept: 5, ..takes };
        assert_eq!(load_fits(&[700, 300], takes, 1103), Ok(10));
        let why = load_fits(&[700, 300], takes, 1102).unwrap_err();
        assert!(
            why.starts_with("the load takes 1103 bytes of host memory, and the host has 1102: "),
            "{why}"
        );
        assert!(
            why.ends_with("; and 5 for the host cache: start with fewer, or with --host-cache-pages 0 for none"),
            "{why}"
        );
        Ok(())
    }

    /// **Where the driver takes a copy of each weight, what it holds stands in place of the
    /// slots**: 1,000 for the files, 90 for the scales, 40 held and 5 for the host cache. A host
    /// with room for all but the server's own part is refused, with every number. The slots' own
    /// bytes, more than the host has, refuse nothing, and the session may count all of them.
    /// Without the driver's word the same load is refused for them, as on every other card.
    #[test]
    fn what_the_driver_holds_stands_in_place_of_the_slots() {
        let takes = LoadTakes {
            made: 90,
            staged: 5_000,
            largest_transient_slot_bytes: 700,
            rings: 60,
            kept: 5,
            held: Some(40),
            ..LoadTakes::default()
        };
        let fit = |has: u64| load_fits(&[700, 300], takes, has);
        assert_eq!((fit(1_135), fit(1_136)), (Ok(5_005), Ok(5_006)));
        for less in [1_134, 1_135 - 40] {
            let why = format!(
                "the load takes 1135 bytes of host memory, and the host has {less}: 1000 for the checkpoint's files, 90 for the scales that the start makes, 40 for \
                 the weights on their way to the card and for the server itself, and 5 for the host cache"
            );
            assert_eq!(fit(less), Err(why));
        }
        let pinned = LoadTakes {
            held: None,
            ..takes
        };
        let why = load_fits(&[700, 300], pinned, 1_136).unwrap_err();
        assert!(why.starts_with("the load takes 6855 bytes "), "{why}");
        let most = LoadTakes {
            held: Some(u64::MAX),
            ..takes
        };
        assert!(load_fits(&[1], most, u64::MAX).is_err_and(|why| why.contains("over 2^64")));
    }

    /// **The opening of the collective library counts beside the files and beside nothing else**:
    /// the larger of that moment and of the load must fit. A host one byte too small is refused by
    /// the name of the larger one. On one GPU nothing is opened, and the same host is large enough.
    /// The opening does not lower what may be pinned, since it is over by then.
    #[test]
    fn the_opening_of_the_collective_library_counts_beside_the_files_alone() {
        // The load: 1,000 + 20 + 30.
        let takes = |opening| LoadTakes {
            largest_transient_slot_bytes: 20,
            staged: 30,
            opening,
            ..LoadTakes::default()
        };
        let fit = |opening, has| load_fits(&[600, 400], takes(opening), has);
        assert_eq!(
            (fit(131, 1131), fit(0, 1131), fit(0, 1050)),
            (Ok(111), Ok(111), Ok(30))
        );
        let why = "the start takes 1131 bytes of host memory before the load, and the host has 1130: 1000 for the checkpoint's files, and 131 for a moment beside them, as the \
                   collective library is opened";
        assert_eq!(fit(131, 1130), Err(why.to_string()));
        // An opening as large as the load beside the files, and a smaller one: the load is the
        // larger moment, and the message is that of one GPU.
        for opening in [50, 49] {
            assert_eq!(fit(opening, 1050), Ok(30));
            assert_eq!(fit(opening, 1049), fit(0, 1049));
        }
        assert!(fit(0, 1049).is_err_and(|w| w.starts_with("the load takes 1050 bytes")));
        assert_eq!(
            fit(u64::MAX, u64::MAX),
            Err("the load takes over 2^64 bytes of host memory".to_string())
        );
    }

    /// Sizes whose sum exceeds 64 bits are refused, whatever the host has. The largest sum that
    /// does not is compared as any other.
    #[test]
    fn a_sum_over_64_bits_is_refused() {
        let of = |sizes: [u64; 2], made, staged| {
            load_fits(
                &sizes,
                LoadTakes {
                    made,
                    staged,
                    ..LoadTakes::default()
                },
                u64::MAX,
            )
        };
        assert_eq!(of([u64::MAX - 3, 1], 1, 1), Ok(1));
        let kept = load_fits(
            &[u64::MAX, 0],
            LoadTakes {
                kept: 1,
                ..LoadTakes::default()
            },
            u64::MAX,
        );
        for past in [
            kept,
            of([u64::MAX, 1], 0, 0),
            of([u64::MAX - 1, 1], 1, 0),
            of([u64::MAX - 1, 1], 0, 1),
        ] {
            assert_eq!(
                past,
                Err("the load takes over 2^64 bytes of host memory".to_string())
            );
        }
    }

    /// A host made for a test: its files, by their paths under `root`.
    struct Host {
        root: PathBuf,
    }

    impl Host {
        fn new(name: &str) -> Host {
            Host {
                root: std::env::temp_dir()
                    .join(format!("coral-serve-boot-{name}-{}", std::process::id())),
            }
        }

        fn put(&self, path: &str, text: &str) -> Result<(), String> {
            let path = self.root.join(path);
            let made = path
                .parent()
                .map_or(Ok(()), std::fs::create_dir_all)
                .and_then(|()| std::fs::write(&path, text));
            made.map_err(|e| format!("{}: {e}", path.display()))
        }

        /// Writes the group in `dir`, in the files of version 2.
        fn group(&self, dir: &str, limit: &str, held: u64, cached: [u64; 2]) -> Result<(), String> {
            self.put(&format!("{dir}/memory.max"), limit)?;
            self.put(&format!("{dir}/memory.current"), &format!("{held}\n"))?;
            let [inactive, active] = cached;
            self.put(
                &format!("{dir}/memory.stat"),
                &format!("file 9\ninactive_file {inactive}\nactive_file {active}\n"),
            )
        }

        fn memory(&self) -> Option<u64> {
            host_memory(&self.root.join("proc"), &self.root.join("groups"))
        }

        fn end(self) -> Result<(), String> {
            std::fs::remove_dir_all(&self.root).map_err(|e| e.to_string())
        }
    }

    const TEN_KIB: &str = "MemTotal:       99 kB\nMemAvailable:   10 kB\n";

    /// The least of the free memory and of what every group has left counts, the outer groups too.
    /// A group without a limit bounds nothing, and cached files count as free.
    #[test]
    fn the_tightest_of_the_free_memory_and_the_groups_counts() -> Result<(), String> {
        let host = Host::new("tightest");
        host.put("proc/meminfo", TEN_KIB)?;
        assert_eq!(host.memory(), Some(10240), "no group");
        host.put("proc/self/cgroup", "0::/a/b\n")?;
        host.group("groups/a/b", "max\n", 4000, [0, 0])?;
        assert_eq!(host.memory(), Some(10240), "a group without a limit");
        host.group("groups/a", "9000\n", 5000, [0, 0])?;
        assert_eq!(host.memory(), Some(4000), "the outer group's rest");
        host.group("groups/a", "9000\n", 5000, [1000, 500])?;
        assert_eq!(host.memory(), Some(5500), "cached files are free");
        host.group("groups/a", "9000\n", 5000, [u64::MAX, 1])?;
        assert_eq!(
            host.memory(),
            Some(9000),
            "a sum over 64 bits is the largest number"
        );
        host.group("groups/a/b", "3000\n", 4000, [0, 0])?;
        assert_eq!(host.memory(), Some(0), "a group over its limit");
        host.end()
    }

    /// Version 1: the process's group of the memory controller and those around it count. A line of
    /// another controller bounds nothing.
    #[test]
    fn a_group_of_version_1_counts_too() -> Result<(), String> {
        let host = Host::new("version1");
        host.put("proc/meminfo", TEN_KIB)?;
        host.put(
            "proc/self/cgroup",
            "5:cpu,cpuacct:/c\n4:memory:/a/b\n0::/\n",
        )?;
        let files = [("limit_in_bytes", "9000\n"), ("usage_in_bytes", "5000\n")];
        let stat =
            "inactive_file 1\nactive_file 1\ntotal_inactive_file 1000\ntotal_active_file 500\n";
        for (name, text) in files.into_iter().chain([("stat", stat)]) {
            host.put(&format!("groups/cpu,cpuacct/c/memory.{name}"), "1\n")?;
            host.put(&format!("groups/memory/a/memory.{name}"), text)?;
        }
        assert_eq!(host.memory(), Some(5500));
        host.end()
    }

    /// Some lines of what Linux writes for node 1, in kB.
    fn node(free: &str, active: &str, inactive: &str) -> String {
        format!(
            "Node 1 MemTotal:       900 kB\nNode 1 MemFree:        {free} kB\nNode 1 Active:         70 kB\nNode 1 Active(file):   {active} kB\nNode 1 Inactive(file): {inactive} kB\nNode 1 Shmem:          300 kB\n"
        )
    }

    /// **Only the nodes asked for count**, whatever the others have: their free memory and the
    /// files that the kernel only caches there, but no shared memory, which another server may have
    /// pinned. Several nodes count together. If Linux does not report a node, or a number cannot be
    /// read, there is no answer.
    #[test]
    fn the_memory_nodes_of_the_gpus_are_asked_and_no_other() -> Result<(), String> {
        let host = Host::new("nodes");
        host.put(
            "node0/meminfo",
            "Node 0 MemFree: 5000 kB\nNode 0 Active(file): 0 kB\nNode 0 Inactive(file): 0 kB\n",
        )?;
        host.put("node1/meminfo", &node("4", "2", "1"))?;
        let has = |on: &[u32]| nodes_memory(&host.root, on);
        assert_eq!(
            (has(&[1]), has(&[0]), has(&[0, 1])),
            (Some(7 << 10), Some(5000 << 10), Some(5007 << 10))
        );
        assert_eq!((has(&[]), has(&[2]), has(&[1, 2])), (None, None, None));
        for of in [
            node("?", "2", "1"),
            node("4", "?", "1"),
            node("4", "2", "?"),
            node("18446744073709551615", "2", "1"),
        ] {
            host.put("node1/meminfo", &of)?;
            assert_eq!(has(&[1]), None, "{of}");
        }
        host.end()
    }

    /// **A start that pins more than the memory nodes have is refused with every number.** Exactly
    /// as many bytes as they have pass. The slots, the rings and the host cache count. The scales
    /// and the weight on its way are not pinned and do not.
    #[test]
    fn a_start_that_pins_more_than_the_gpus_memory_node_has_is_refused() {
        let takes = LoadTakes {
            made: 1000,
            staged: 50,
            largest_transient_slot_bytes: 9,
            rings: 8,
            kept: 117,
            ..LoadTakes::default()
        };
        let fit = |takes, on: &[u32], bytes| {
            pins_fit(
                takes,
                &NodesMemory {
                    nodes: on.to_vec(),
                    bytes,
                },
            )
        };
        assert_eq!(fit(takes, &[1], 175), Ok(()));
        let why = "the start pins 175 bytes of host memory until its weights are on the GPUs, and the host's memory node 1, where pinned memory goes, has 174, free or in cached files: 58 for what the GPUs are sent; and 117 for the \
                   host cache, for as long as the server runs: start with fewer, or with --host-cache-pages 0 for none";
        assert_eq!(fit(takes, &[1], 174), Err(why.to_string()));
        let none = LoadTakes { kept: 0, ..takes };
        assert_eq!(fit(none, &[0, 1], 58), Ok(()));
        let why = "the start pins 58 bytes of host memory until its weights are on the GPUs, and the host's memory node 0, 1, where pinned memory goes, has 57, free or in cached files: 58 for what the GPUs are sent";
        assert_eq!(fit(none, &[0, 1], 57), Err(why.to_string()));
        assert!(fit(
            LoadTakes {
                staged: u64::MAX,
                ..takes
            },
            &[1],
            u64::MAX
        )
        .is_err());
    }

    /// The message comes only if the files do not fit beside the pinned memory, and names a node
    /// without the GPUs. With one byte more on the node, or without another node, nothing is said.
    #[test]
    fn files_that_do_not_fit_beside_the_pins_are_told_with_another_node() -> Result<(), String> {
        let takes = LoadTakes {
            made: 5,
            staged: 58,
            kept: 117,
            ..LoadTakes::default()
        };
        let said = |bytes, others: &[u32]| {
            files_beside_pins(
                &[600, 40],
                takes,
                &NodesMemory {
                    nodes: vec![1],
                    bytes,
                },
                others,
            )
        };
        assert_eq!((said(820, &[0]), said(819, &[])), (None, None));
        let why = "the checkpoint's files take 645 bytes of memory while it loads, and beside the 175 that are pinned they do not fit in the 819 bytes of memory node [1]: start with `numactl --preferred-many=0` (numactl 2.0.15 or newer), so that they lie on another";
        assert_eq!(said(819, &[0, 2]), Some(why.to_string()));
        let host = Host::new("other-nodes");
        for name in ["node0", "node1", "node10", "node2", "possible", "nodes"] {
            host.put(&format!("{name}/meminfo"), "")?;
        }
        assert_eq!(other_nodes(&host.root, &[1]), [0, 2, 10]);
        assert!(other_nodes(&host.root.join("none"), &[1]).is_empty());
        host.end()
    }

    /// A number that is missing or cannot be read bounds nothing: the group is left out, and not
    /// taken as empty or as full.
    #[test]
    fn what_cannot_be_read_refuses_nothing() -> Result<(), String> {
        let host = Host::new("unread");
        assert_eq!(host.memory(), None, "nothing is told");
        host.put(
            "proc/meminfo",
            "MemTotal:       99 kB\nMemFree:        1 kB\n",
        )?;
        assert_eq!(host.memory(), None, "no MemAvailable");
        host.put("proc/self/cgroup", "0::/a\n")?;
        host.group("groups/a", "9000\n", 5000, [0, 0])?;
        assert_eq!(host.memory(), Some(4000), "a group alone counts");
        host.put("proc/meminfo", TEN_KIB)?;
        for name in ["max", "current", "stat"] {
            host.group("groups/a", "9000\n", 5000, [0, 0])?;
            assert_eq!(host.memory(), Some(4000), "control: {name} is there");
            host.put(&format!("groups/a/memory.{name}"), "?\n")?;
            assert_eq!(host.memory(), Some(10240), "{name} is no number");
            std::fs::remove_file(host.root.join(format!("groups/a/memory.{name}")))
                .map_err(|e| e.to_string())?;
            assert_eq!(host.memory(), Some(10240), "{name} is missing");
        }
        host.end()
    }
}
