//! Refuses, by name and before any file of weights is read, a start that the scheduler cannot
//! serve.
use coral_plan_schema::open::SessionConfig;

fn lacks(what: &str) -> String {
    format!("the serving loop {what}")
}

/// What a model's plans do that limits how many batches may be in flight.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct StepNeeds {
    /// A step can take in a token that only the GPU has so far.
    pub feeds: bool,
    /// The decode rule judges draft tokens, of a draft model or from elsewhere. Only the host knows
    /// how many of them are accepted.
    pub drafts: bool,
    /// Each batch overwrites a state of its requests.
    pub recurrent_states: bool,
    /// The plans run on more than one GPU, and only one of them picks the tokens.
    pub several: bool,
}

/// `session` with `active_requests` request slots. Refused:
/// - no batch in flight
/// - more than one if a step takes its token from the host, on several GPUs, or beside draft
///   tokens, recurrent states or a store behind a window
/// - stores that are all behind a window
///
/// A model that keeps no pages gets request slots for its states alone.
pub(crate) fn with_request_slots(
    session: SessionConfig,
    active_requests: u64,
    of: StepNeeds,
) -> Result<SessionConfig, String> {
    let one = match of {
        _ if session.max_submissions_in_flight == 1 => None,
        _ if session.max_submissions_in_flight == 0 => Some("in any case"),
        StepNeeds { feeds: false, .. } => Some("where the host feeds each token"),
        StepNeeds { several: true, .. } => {
            Some("on several GPUs, where the token is on the first one alone")
        }
        StepNeeds { drafts: true, .. } => Some("with speculative decoding"),
        StepNeeds {
            recurrent_states: true,
            ..
        } => Some("for a model that keeps states"),
        _ if session.stores.iter().any(|s| s.steps_read.is_some()) => {
            Some("beside a store behind a window")
        }
        _ => None,
    };
    if let Some(when) = one {
        return Err(lacks(&format!(
            "has one batch in flight {when}, and this start asks for {}",
            session.max_submissions_in_flight
        )));
    }
    if !session.stores.is_empty() && session.stores.iter().all(|s| s.steps_read.is_some()) {
        return Err(lacks(
            "wants a store that keeps every step, and each of this model's is behind a window",
        ));
    }
    Ok(SessionConfig {
        request_slots: active_requests,
        ..session
    })
}

#[cfg(test)]
mod tests {
    use super::{with_request_slots, StepNeeds};
    use coral_plan_schema::open::{SessionConfig, StoreConfigWire};

    /// A start that the scheduler cannot serve is refused by name, and any other gets its request
    /// slots.
    #[test]
    fn it_refuses_a_session_that_the_turn_cannot_serve() {
        let store = |back| StoreConfigWire {
            units: 9,
            reserved_pages: 0,
            cells_per_unit: 4,
            table: None,
            steps_read: back,
            pass_rows: false,
        };
        let of = |depth, stores| SessionConfig {
            name: vec![],
            stores,
            max_request_tokens: 8,
            store_by_cache: vec![],
            max_live_requests: 1,
            max_unread_outputs: 1,
            max_submissions_in_flight: depth,
            side_by_side_tokens: 0,
            max_pinned_host_bytes: 0,
            max_remembered_aux_inputs: 16,
            salt: 0,
            request_slots: 0,
            host_cache_sizes: Default::default(),
        };
        let good = || of(1, vec![store(None)]);
        let feeds = StepNeeds {
            feeds: true,
            ..StepNeeds::default()
        };
        let none = StepNeeds::default();
        assert_eq!(
            with_request_slots(good(), 3, none),
            Ok(SessionConfig {
                request_slots: 3,
                ..good()
            })
        );
        let no = |s, steps| with_request_slots(s, 3, steps).unwrap_err();
        let two = || of(2, vec![store(None)]);
        assert!(
            no(two(), none).ends_with("where the host feeds each token, and this start asks for 2")
        );
        assert!(no(
            two(),
            StepNeeds {
                drafts: true,
                ..feeds
            }
        )
        .contains("with speculative decoding"));
        assert!(no(
            two(),
            StepNeeds {
                recurrent_states: true,
                ..feeds
            }
        )
        .contains("keeps states"));
        assert!(no(
            two(),
            StepNeeds {
                several: true,
                ..feeds
            }
        )
        .contains("on several GPUs"));
        assert!(no(of(0, vec![]), feeds).ends_with("this start asks for 0"));
        assert_eq!(
            with_request_slots(two(), 3, feeds),
            Ok(SessionConfig {
                request_slots: 3,
                ..two()
            })
        );
        // A store with a sliding window is accepted beside one that keeps every step. It is refused
        // without such a store, and with more than one batch in flight.
        assert!(no(of(1, vec![store(Some(5))]), feeds)
            .contains("each of this model's is behind a window"));
        let near = |depth| of(depth, vec![store(None), store(Some(5))]);
        assert_eq!(
            with_request_slots(near(1), 3, none),
            Ok(SessionConfig {
                request_slots: 3,
                ..near(1)
            })
        );
        assert!(no(near(2), feeds).contains("beside a store behind a window"));
        assert_eq!(
            with_request_slots(of(1, vec![]), 3, none),
            Ok(SessionConfig {
                request_slots: 3,
                ..of(1, vec![])
            })
        );
    }
}
