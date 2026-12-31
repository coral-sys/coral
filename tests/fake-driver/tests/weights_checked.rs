//! **Startup reads every element of every weight, before a device opens** (compiled only with
//! `--cfg coral_fake_driver`): the small whole model of `coral_fake_driver::small`, with one thing
//! of its checkpoint changed at a time. A changed file is pinned again, so its digest is right and
//! only the check of its elements can refuse it. A device that is asked for fails the test.
#![cfg(coral_fake_driver)]
use coral_fake_driver::stand_in::copy_of;
use coral_backend_gpu_init::Pins;
use coral_fake_driver::startup::open_on_fake;
use coral_fake_driver::small;
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire};
use std::cell::Cell;
use std::sync::LazyLock;

static RIGHT: LazyLock<Result<(OpenConfig, Pins), String>> = LazyLock::new(small::right);

/// Opens the right config changed by `edit`, whose every check of plain data comes before the
/// device: why it was refused. `None`: it was not, and the device was asked for, which this one
/// refuses.
fn refused(edit: impl FnOnce(&mut OpenConfig)) -> Result<Option<OpenRefusedWire>, String> {
    let (right, by) = RIGHT.as_ref().map_err(Clone::clone)?;
    let mut c = right.clone();
    edit(&mut c);
    let asked = Cell::new(false);
    let got = open_on_fake(c, copy_of(by), |_, _, _| {
        asked.set(true);
        Err("this test opens no device".to_string())
    });
    match got.map_err(|n| n.into_parts().0) {
        Err(OpenRefusedWire::Device { .. }) if asked.get() => Ok(None),
        Err(why) if !asked.get() => Ok(Some(why)),
        Err(why) => Err(format!("refused after the device was asked for: {why:?}")),
        Ok(_) => Err("it opened without a device".into()),
    }
}

/// Puts `bytes` over file `at`'s element `element`, and pins the file again.
fn put(c: &mut OpenConfig, at: usize, element: usize, bytes: &[u8]) {
    let file = &mut c.weights[at];
    let from = element * bytes.len();
    file.data[from..from + bytes.len()].copy_from_slice(bytes);
    small::pin(file);
}

/// The control of every test here: with the zeros as they are, and with finite numbers in their
/// place, the device is asked for.
#[test]
fn a_checkpoint_of_finite_numbers_reaches_the_device() -> Result<(), String> {
    assert!(refused(|_| ())?.is_none());
    // The greatest bfloat16 below infinity, and the least above minus infinity.
    for greatest in [0x7f7f_u16, 0xff7f] {
        let why = refused(|c| put(c, 0, 0, &greatest.to_le_bytes()))?;
        assert!(why.is_none(), "{greatest:#x}: {why:?}");
    }
    Ok(())
}

/// A NaN or an infinity in one element of one weight: the first, one inside, and the last of the
/// first and the last file. The refusal names the weight's row in the model, which is its file's
/// place here: a file for each weight, in the model's order.
#[test]
fn a_nan_or_an_infinity_in_a_weight_is_refused_before_a_device_opens() -> Result<(), String> {
    let (right, _) = RIGHT.as_ref().map_err(Clone::clone)?;
    let bf16: Vec<usize> = (0..right.weights.len())
        .filter(|&w| right.model.weights[w].dtype == "BF16")
        .collect();
    let (Some(&first), Some(&last)) = (bf16.first(), bf16.last()) else {
        return Err("no bfloat16 weight".into());
    };
    assert!(first < last, "two weights are asked");
    let count = |w: usize| right.weights[w].data.len() / 2;
    let cases = [
        ("a NaN", 0x7fc0_u16, first, 0),
        (
            "a NaN of the other sign, with the least payload",
            0xff81,
            last,
            count(last) - 1,
        ),
        ("an infinity", 0x7f80, last, count(last) / 2),
        ("minus an infinity", 0xff80, first, count(first) - 1),
    ];
    for (what, bits, file, element) in cases {
        let why = refused(|c| put(c, file, element, &bits.to_le_bytes()))?;
        let named = matches!(&why, Some(OpenRefusedWire::Checkpoint { why, numbers })
            if why.contains("an infinity or a NaN") && *numbers == [file as u64, 0]);
        assert!(
            named,
            "{what} at element {element} of weight {file}: {why:?}"
        );
    }
    Ok(())
}

/// A weight that no file has, and one that two files have.
#[test]
fn a_weight_missing_or_given_twice_is_refused_before_a_device_opens() -> Result<(), String> {
    type Edit = fn(&mut OpenConfig);
    let cases: [(&str, u64, Edit); 2] = [
        ("missing", 1, |c| drop(c.weights.remove(1))),
        ("given twice", 0, |c| c.weights.push(c.weights[0].clone())),
    ];
    for (what, row, edit) in cases {
        let why = refused(edit)?;
        let named = matches!(&why, Some(OpenRefusedWire::Checkpoint { why, numbers })
            if why.contains("no one tensor") && *numbers == [row, 0]);
        assert!(named, "{what}: {why:?}");
    }
    Ok(())
}

/// A row of a request's input is one token here: a row of two does not fill the plans' input leaf.
#[test]
fn a_wrong_row_shape_is_refused_before_a_device_opens() -> Result<(), String> {
    let why = refused(|c| c.input_token_shape = vec![2])?;
    assert!(
        matches!(&why, Some(OpenRefusedWire::Session { why }) if why.contains("client leaf")),
        "{why:?}"
    );
    Ok(())
}
