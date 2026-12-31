//! Tests of the tokens that a client was given.
use super::*;

/// **A later run takes its prompt from the prompt, and what was delivered to its client from what
/// was delivered**, each by its own places. No batched request takes from both, and only the last
/// of all these tokens needs room at the client.
#[test]
fn a_row_takes_of_the_prompt_or_of_the_delivered_tokens_and_never_of_both() {
    // 30 tokens of a prompt, and 10 that the client has.
    let form = StepForm {
        first: true,
        words: true,
        apart: false,
    };
    let mut lines: RequestSlotTable<()> = RequestSlotTable::new(1, 16, 1_000, 64, form);
    let s = lines
        .admit(&mut (0..40).collect(), &mut Some(()), 20, 0)
        .expect("a request slot");
    let flights = UnfinishedInvocations::new(2, 1, 1);
    let mut active_requests = vec![ActiveRequest {
        own_prompt_len: 30,
        room: 1,
        ..ActiveRequest::nobody()
    }];
    let c = StepEdges {
        edges: vec![],
        page: 16,
        form,
    };
    let takes = |lines: &RequestSlotTable<()>, active_requests: &mut Vec<ActiveRequest>, n: u32| {
        if first_no(&[n], lines, active_requests, &flights, false).is_some() {
            return None;
        }
        write_batched_requests(&[n], lines, active_requests, &mut vec![], &c, false);
        Some(match active_requests[0].upcoming.lent().take {
            InputSource::Input { lo, hi, .. } => ("asked", lo, hi),
            InputSource::Delivered { lo, hi, .. } => ("delivered", lo, hi),
            _ => ("else", 0, 0),
        })
    };
    assert_eq!(
        takes(&lines, &mut active_requests, 31),
        None,
        "one word over the prompt's end"
    );
    assert_eq!(
        takes(&lines, &mut active_requests, 30),
        Some(("asked", 0, 30))
    );
    let _ = lines.note_launched_steps(s, 24);
    assert_eq!(
        (
            takes(&lines, &mut active_requests, 7),
            takes(&lines, &mut active_requests, 6)
        ),
        (None, Some(("asked", 24, 30)))
    );
    let _ = lines.note_launched_steps(s, 6);
    assert_eq!(
        takes(&lines, &mut active_requests, 10),
        Some(("delivered", 0, 10))
    );
    let _ = lines.note_launched_steps(s, 4);
    active_requests[0].room = 0;
    assert_eq!(
        takes(&lines, &mut active_requests, 6),
        None,
        "behind the last one comes a word, and nobody has room for it"
    );
    assert_eq!(
        takes(&lines, &mut active_requests, 5),
        Some(("delivered", 4, 9)),
        "in front of it none comes"
    );
}
