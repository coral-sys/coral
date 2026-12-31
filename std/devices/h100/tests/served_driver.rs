//! `std/devices/h100/served-driver.toml` says which build of the NVIDIA driver a server opens. By
//! it `tools/hygiene.py` and `tools/driver_runs.py` ask whether a run was on the driver that
//! serves.
use coral_device_h100::pins;

/// Checks that `text`, that file, names the driver builds of `pins::DRIVERS` and no other.
fn check(text: &str) -> Result<(), String> {
    let line = |l: &'_ str| Some(l.strip_prefix("build = \"")?.strip_suffix('"')?.to_owned());
    let said = text
        .lines()
        .find_map(line)
        .ok_or("no line `build = \"...\"`")?;
    let opened = pins::DRIVERS.map(|d| d.version).join(", ");
    if said == opened {
        Ok(())
    } else {
        Err(format!("it names {said}, and a server opens {opened}"))
    }
}

#[test]
fn the_file_names_the_driver_that_a_server_opens() {
    let text = include_str!("../served-driver.toml");
    assert_eq!(check(text), Ok(()));
    assert_eq!(
        check(&text.replace("580.196.07", "590.48.01")),
        Err("it names 590.48.01, and a server opens 580.196.07".to_owned())
    );
    assert!(check(&text.replace("build =", "of =")).is_err());
}
