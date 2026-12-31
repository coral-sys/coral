//! Finds the H100s of this machine in the NVIDIA driver's own list, which needs no vendor library.
use coral_server_startup::Listed;
use std::path::Path;

/// Where the driver lists its GPUs: a directory for each, named by its bus address, with a file
/// `information`.
const DRIVER_GPUS: &str = "/proc/driver/nvidia/gpus";
/// How the line with a GPU's model starts, and the word that it contains for an H100: `Model:
/// NVIDIA H100 80GB HBM3`.
const MODEL: &str = "Model:";
const H100: &str = "H100";

/// The GPUs of this machine.
pub(crate) fn gpus() -> Result<Listed, String> {
    listed(Path::new(DRIVER_GPUS))
}

/// The driver's GPUs under `list`. Refused: no H100 is there. A GPU whose file cannot be read, or
/// names no model, counts as another kind.
fn listed(list: &Path) -> Result<Listed, String> {
    let dirs =
        std::fs::read_dir(list).map_err(|e| format!("no H100 device: {}: {e}", list.display()))?;
    let is_h100 = |dir: &Path| {
        let text = std::fs::read_to_string(dir.join("information")).unwrap_or_default();
        text.lines()
            .find_map(|l| l.strip_prefix(MODEL))
            .is_some_and(|m| m.split_whitespace().any(|w| w == H100))
    };
    let kinds: Vec<bool> = dirs
        .filter_map(Result::ok)
        .map(|d| is_h100(&d.path()))
        .collect();
    match kinds.iter().filter(|h100| **h100).count() {
        0 => Err(format!(
            "no H100 device: the driver lists none under {}",
            list.display()
        )),
        own => Ok(Listed {
            own,
            all: kinds.len(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// What the driver writes about one GPU, as read on a machine with eight H100s, without the
    /// line that identifies the card.
    const INFORMATION: &str = "Model: \t\t NVIDIA H100 80GB HBM3\nIRQ:   \t\t 11\nVideo BIOS: \t 96.00.db.00.02\nBus Type: \t PCIe\n\
                               DMA Size: \t 52 bits\nBus Location: \t 0000:04:00.0\nDevice Minor: \t 0\nGPU Firmware: \t 580.196.07\nGPU Excluded:\t No\n";

    /// A driver's list with these files, in a directory of its own. `None`: a GPU without the file.
    fn driver(name: &str, gpus: &[Option<&str>]) -> std::io::Result<PathBuf> {
        let list =
            std::env::temp_dir().join(format!("coral-serve-h100-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&list)?;
        for (i, text) in gpus.iter().enumerate() {
            let dir = list.join(format!("0000:{i:02x}:00.0"));
            std::fs::create_dir_all(&dir)?;
            if let Some(text) = text {
                std::fs::write(dir.join("information"), text)?;
            }
        }
        Ok(list)
    }

    /// H100s are counted apart from GPUs of other kinds, which still count for the ordinals. A
    /// machine without an H100 is refused, and so is one without the driver.
    #[test]
    fn only_an_h100_in_the_drivers_list_is_found() -> std::io::Result<()> {
        let other = INFORMATION.replace("H100 80GB HBM3", "H1000 of a later day");
        let mixed = driver(
            "mixed",
            &[Some(&other), Some(INFORMATION), None, Some(INFORMATION)],
        )?;
        assert_eq!(listed(&mixed), Ok(Listed { own: 2, all: 4 }));
        std::fs::remove_dir_all(&mixed)?;
        for (name, gpus) in [
            ("none", vec![]),
            ("others", vec![Some(other.as_str()), None]),
        ] {
            let list = driver(name, &gpus)?;
            assert!(
                listed(&list)
                    .is_err_and(|e| e.starts_with("no H100 device: the driver lists none")),
                "{name}"
            );
            std::fs::remove_dir_all(&list)?;
        }
        assert!(listed(Path::new("/nowhere/gpus"))
            .is_err_and(|e| e.starts_with("no H100 device: /nowhere/gpus: ")));
        Ok(())
    }
}
