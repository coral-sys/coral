//! Why a session stopped by itself.
use crate::shared::{Notify, Published};
use coral_runtime_requests::{DeviceFaultWire, FaultKindWire, FaultOriginWire, FaultWire};
use std::sync::Arc;

/// Why a session stopped, once it did. It outlives the session, so a server can watch it and read
/// it at the end. A reader holds up nobody: the session's thread only sends what it has to say.
#[derive(Clone, Debug, Default)]
pub struct StopReason(Arc<Published<RecordedReasons>>);

#[derive(Debug, Default)]
struct RecordedReasons {
    why: Option<String>,
    not_at_rest: bool,
}

/// A reason to add.
#[derive(Debug)]
struct Why {
    why: String,
    not_at_rest: bool,
    /// Add it only if there is no other reason.
    if_none: bool,
}

impl Notify for RecordedReasons {
    type Message = Why;

    /// Adds a reason after those that are there, so the first cause stays first.
    fn notify(&mut self, more: Why) {
        self.not_at_rest |= more.not_at_rest;
        self.why = Some(match self.why.take() {
            Some(first) if more.if_none => first,
            Some(first) => format!("{first}; then {}", more.why),
            None => more.why,
        });
    }
}

impl StopReason {
    /// The reasons, the first cause first. `None`: nothing went wrong so far.
    pub fn get(&self) -> Option<String> {
        self.0.read().why.clone()
    }

    /// The session was closed and its devices did not come to rest. Work may still run on them, so
    /// whatever waits for a device may wait forever, also the code that a vendor's library runs as
    /// the process exits. Ask this once the session is closed.
    pub fn not_at_rest(&self) -> bool {
        self.0.read().not_at_rest
    }

    /// Adds `why` after the reasons that are there.
    pub(crate) fn add(&self, why: &str) {
        self.0.say(Why {
            why: why.to_string(),
            not_at_rest: false,
            if_none: false,
        });
    }

    /// Adds `why` only if there is no reason yet: whoever gave one knew more.
    pub(crate) fn add_if_none(&self, why: &str) {
        self.0.say(Why {
            why: why.to_string(),
            not_at_rest: false,
            if_none: true,
        });
    }

    /// Adds that the close failed with `fault`: the devices did not come to rest.
    pub(crate) fn add_not_at_rest(&self, fault: FaultWire) {
        let why = format!(
            "the devices did not come to rest when the session closed: {}",
            words(fault)
        );
        self.0.say(Why {
            why,
            not_at_rest: true,
            if_none: false,
        });
    }
}

/// Why a session stopped, in words, with the cause of a device's fault if it is known.
pub(crate) fn words(why: FaultWire) -> String {
    match why {
        FaultWire::Panicked => "a call of the session panicked".into(),
        FaultWire::Device { cause: None } => "a device failed".into(),
        FaultWire::Device { cause: Some(cause) } => {
            format!("{}: {}", who_failed(&cause), device_words(&cause))
        }
        FaultWire::Own { reason } => {
            format!("a check of the server's own refused to go on: {reason}")
        }
        FaultWire::GivenUp => "the server gave the session up".into(),
    }
}

/// Who failed or refused, by the origin of the fault. A device is said to have failed only when the
/// driver says so.
fn who_failed(f: &DeviceFaultWire) -> &'static str {
    match (f.origin, f.kind) {
        (FaultOriginWire::Driver, FaultKindWire::NotEnqueued) => "the driver refused a call",
        // The driver may have refused only a later piece of the call, so no device is said to have
        // failed.
        (FaultOriginWire::Driver, FaultKindWire::MaybeEnqueued) => {
            "a call to the driver failed part way"
        }
        (FaultOriginWire::Driver, FaultKindWire::Device) => "a device failed",
        (FaultOriginWire::Contract | FaultOriginWire::Backend, FaultKindWire::NotEnqueued) => {
            "the backend refused a call"
        }
        (
            FaultOriginWire::Contract | FaultOriginWire::Backend,
            FaultKindWire::MaybeEnqueued | FaultKindWire::Device,
        ) => "the backend gave a device up",
    }
}

/// A device's fault in words: every field that is known, and a note if the device is not known.
fn device_words(f: &DeviceFaultWire) -> String {
    let code = f
        .code
        .map_or(String::new(), |code| format!(", code {code}"));
    let index = f.index.map_or(String::new(), |index| {
        format!(", at piece {index} of the call")
    });
    let device = f
        .device
        .map_or(", on which device is not known".into(), |device| {
            format!(", on device {device}")
        });
    let origin = match f.origin {
        FaultOriginWire::Contract => " (a rule for every backend)",
        FaultOriginWire::Backend => " (a check of the backend)",
        FaultOriginWire::Driver => " (the driver)",
    };
    let sent = match f.kind {
        FaultKindWire::NotEnqueued => "; nothing was sent",
        FaultKindWire::MaybeEnqueued => "; some of the call may have been sent",
        FaultKindWire::Device => "",
    };
    format!("{}{code}{index}{device}{origin}{sent}", f.reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The first cause stays first**, and each further one is added after it, from whichever
    /// thread it comes.
    #[test]
    fn reasons_are_told_in_the_order_in_which_they_came() {
        let r = StopReason::default();
        assert_eq!((r.get(), r.not_at_rest()), (None, false));
        r.add_if_none("one");
        r.add_if_none("another");
        assert_eq!(r.get().as_deref(), Some("one"));
        r.add_not_at_rest(FaultWire::GivenUp);
        let two = "one; then the devices did not come to rest when the session closed: the server gave the session up";
        assert_eq!((r.get().as_deref(), r.not_at_rest()), (Some(two), true));
        std::thread::scope(|t| {
            for _ in 0..8 {
                t.spawn(|| r.clone().add("more"));
            }
        });
        assert_eq!(r.get(), Some(format!("{two}{}", "; then more".repeat(8))));
    }

    /// **What an operator reads about a device's fault.**
    #[test]
    fn a_devices_fault_is_told_in_words() {
        let (kind, origin) = (FaultKindWire::Device, FaultOriginWire::Driver);
        let f = DeviceFaultWire {
            device: Some(1),
            kind,
            origin,
            code: Some(999),
            reason: "it is lost",
            index: None,
        };
        assert_eq!(
            device_words(&f),
            "it is lost, code 999, on device 1 (the driver)"
        );
        let (kind, origin) = (FaultKindWire::NotEnqueued, FaultOriginWire::Contract);
        let f = DeviceFaultWire {
            device: None,
            kind,
            origin,
            code: None,
            reason: "it is too long",
            index: Some(4),
        };
        let says = "it is too long, at piece 4 of the call, on which device is not known (a rule for every backend); nothing was sent";
        assert_eq!(device_words(&f), says);
    }

    /// **A device is said to have failed only if the driver says so.** A call that the backend
    /// refused by a rule, and a device that it gave up by a check of its own, read so for each
    /// origin and kind. A check of the server's own names no device at all.
    #[test]
    fn only_the_driver_says_that_a_device_failed() {
        use coral_runtime_requests::{FaultKindWire as Kind, FaultOriginWire as Origin};
        let starts = |origin, kind| {
            let cause = DeviceFaultWire {
                device: Some(0),
                kind,
                origin,
                code: None,
                reason: "why",
                index: None,
            };
            let said = words(FaultWire::Device { cause: Some(cause) });
            said.split(": ").next().unwrap_or_default().to_owned()
        };
        assert_eq!(
            starts(Origin::Driver, Kind::NotEnqueued),
            "the driver refused a call"
        );
        assert_eq!(
            starts(Origin::Driver, Kind::MaybeEnqueued),
            "a call to the driver failed part way"
        );
        assert_eq!(starts(Origin::Driver, Kind::Device), "a device failed");
        for origin in [Origin::Contract, Origin::Backend] {
            assert_eq!(
                starts(origin, Kind::NotEnqueued),
                "the backend refused a call",
                "{origin:?}"
            );
            for kind in [Kind::MaybeEnqueued, Kind::Device] {
                assert_eq!(
                    starts(origin, kind),
                    "the backend gave a device up",
                    "{origin:?} {kind:?}"
                );
            }
        }
        let own = words(FaultWire::Own {
            reason: "no output number is left",
        });
        assert_eq!(
            own,
            "a check of the server's own refused to go on: no output number is left"
        );
    }
}
