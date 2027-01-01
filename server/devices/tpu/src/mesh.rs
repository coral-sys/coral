//! Finds the chips of the mesh in Linux's list of PCI devices, before the driver library is opened.
//! The eight chips are one device of the server: a program runs on all of them, so a host with
//! fewer has none.
use crate::MeshKind;
use coral_server_startup::Listed;
use std::path::Path;

/// Where Linux lists the PCI devices, a directory for each.
const PCI: &str = "/sys/bus/pci/devices";
/// The vendor of the chips. The host has another device of the same vendor, a network card.
const VENDOR: &str = "0x1ae0";
/// How a chip of each kind is written there: the word of a plan's target, its name for the
/// operator, and its number. Read on a machine of each kind; JAX 0.12.2 has the same numbers
/// (`jax/_src/hardware_utils.py`).
const KINDS: [(&str, &str, &str); 2] = [("tpu:v5e", "v5e", "0x0063"), ("tpu:v6e", "v6e", "0x006f")];
/// The chips of the mesh that the programs are compiled for.
pub(crate) const CHIPS: usize = 8;

/// The mesh of this machine, as one device, for programs that were compiled for `chips`.
pub(crate) fn mesh(chips: MeshKind) -> Result<Listed, String> {
    listed(Path::new(PCI), chips.target())
}

/// The mesh among the PCI devices under `devices`. Refused: another number of chips of the kind of
/// `target` than the programs run on. The refusal names the chips of another kind that are there.
fn listed(devices: &Path, target: &str) -> Result<Listed, String> {
    let list = std::fs::read_dir(devices)
        .map_err(|e| format!("no TPU device: {}: {e}", devices.display()))?;
    let says = |dir: &Path, file: &str, word: &str| {
        std::fs::read_to_string(dir.join(file)).is_ok_and(|text| text.trim() == word)
    };
    let vendors: Vec<_> = list
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|dir| says(dir, "vendor", VENDOR))
        .collect();
    let there = KINDS.map(|(of, name, device)| {
        let chips = vendors.iter().filter(|dir| says(dir, "device", device));
        (of, name, chips.count())
    });
    let Some((_, name, chips)) = there.iter().find(|(of, ..)| *of == target) else {
        return Err(format!(
            "no TPU device: nobody has read how a chip of {target} is listed"
        ));
    };
    if *chips == CHIPS {
        return Ok(Listed { own: 1, all: 1 });
    }
    let others: Vec<_> = there
        .iter()
        .filter(|(of, _, chips)| *of != target && *chips > 0)
        .map(|(_, name, chips)| format!("{chips} {name} chips, "))
        .collect();
    Err(format!(
        "no TPU device: the programs run on a mesh of {CHIPS} {name} chips, and {} lists {}{chips} of {name}",
        devices.display(),
        others.concat(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Eight chips of the target's kind are one device.** Read on a v5e machine: its list also
    /// has a network card of the same vendor, which is no chip. Refused: seven chips, nine, another
    /// vendor's device in the place of one, a target of no known kind, and no list.
    ///
    /// **A machine of the other kind is refused by both names**, for either target.
    #[test]
    fn eight_chips_of_the_targets_kind_are_one_device() -> Result<(), std::io::Error> {
        for (own, other) in [(0, 1), (1, 0)] {
            let ((target, name, chip), (its_target, its_name, its_chip)) =
                (KINDS[own], KINDS[other]);
            let root =
                std::env::temp_dir().join(format!("coral-serve-tpu-{name}-{}", std::process::id()));
            let put = |at: &str, vendor: &str, device: &str| {
                std::fs::create_dir_all(root.join(at))?;
                std::fs::write(root.join(at).join("vendor"), format!("{vendor}\n"))?;
                std::fs::write(root.join(at).join("device"), format!("{device}\n"))
            };
            let refused = |target: &str, end: &str| {
                listed(&root, target)
                    .is_err_and(|e| e.starts_with("no TPU device: ") && e.ends_with(end))
            };
            put("0000:00:10.0", VENDOR, "0x0042")?;
            for n in 0..7 {
                put(&format!("0000:80:0{n}.0"), VENDOR, chip)?;
            }
            let seven = format!("lists 7 of {name}");
            assert!(
                refused(target, &seven),
                "seven chips beside the network card"
            );
            put("0000:80:07.0", VENDOR, its_chip)?;
            let one_other = format!("lists 1 {its_name} chips, 7 of {name}");
            assert!(refused(target, &one_other), "a chip of the other kind");
            put("0000:80:07.0", "0x10de", chip)?;
            assert!(refused(target, &seven), "another vendor's device");
            put("0000:80:07.0", VENDOR, chip)?;
            assert_eq!(listed(&root, target), Ok(Listed { own: 1, all: 1 }));
            let all_other = format!(
                "mesh of 8 {its_name} chips, and {} lists 8 {name} chips, 0 of {its_name}",
                root.display()
            );
            assert!(
                refused(its_target, &all_other),
                "a machine of the other kind"
            );
            assert!(refused("tpu:v7", "how a chip of tpu:v7 is listed"));
            put("0000:80:08.0", VENDOR, chip)?;
            assert!(refused(target, &format!("lists 9 of {name}")), "nine chips");
            std::fs::remove_dir_all(&root)?;
            assert!(listed(&root, target).is_err_and(|e| e.starts_with("no TPU device: ")));
        }
        Ok(())
    }

    /// Each kind that an application can choose has a row here, and its root's plans name it by the
    /// same word: so the chips that are looked for are those of the root that opens them.
    #[test]
    fn each_kind_is_known() {
        let all = [MeshKind::V5e, MeshKind::V6e];
        assert_eq!(KINDS.map(|(of, ..)| of), all.map(MeshKind::target));
        assert_eq!(
            all.map(|c| c.constants().backend),
            all.map(|c| c.target().to_string())
        );
    }
}
