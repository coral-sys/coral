//! Clients of the executor through Coral's loop and scheduler, with no frontend between.
use coral_frontend_traits::{EngineClient, OutputStream, WakeOn};
use coral_server_worker::wire::tensor::{of_u32s, words};
use coral_server_worker::wire::{
    EndWire, NamedTensorWire, RequestWire, StreamItemWire, SubmitErrorWire,
};
use external_batch_executor::{serve, Echo, MAX_TOKENS};
use std::sync::Arc;
use std::task::{Wake, Waker};
use std::thread::{self, Thread};

struct Reader(Thread);

impl Wake for Reader {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn request(prompt: &[u32], most: u32) -> RequestWire {
    let named = |name: &str, w: &[u32]| NamedTensorWire {
        name: name.into(),
        data: of_u32s(w),
    };
    RequestWire {
        inputs: vec![named("prompt", prompt)],
        params: vec![named("max_new", &[most])],
        rule: 0,
        label: 0,
    }
}

/// The whole answer: its tokens, and how it ended. This thread sleeps while nothing is there.
fn answer(
    engine: &impl EngineClient<Stream: WakeOn<Waker>>,
    r: RequestWire,
) -> (Vec<i128>, EndWire) {
    let mut stream = engine.submit(r).expect("it is let in");
    let waker = Waker::from(Arc::new(Reader(thread::current())));
    let mut tokens = Vec::new();
    loop {
        let mut item = stream.try_next();
        if item.is_none() {
            // An item that came before the waker was there wakes nobody: so look once more.
            stream.wake_on(waker.clone());
            item = stream.try_next();
        }
        match item {
            Some(StreamItemWire::Chunk(c)) => tokens.extend(words(&c.data).expect("tokens")),
            Some(StreamItemWire::End(end)) => return (tokens, end),
            None => thread::park(),
        }
    }
}

/// **Coral's scheduler puts three requests into one batch, and each client gets its own answer**:
/// prompts shorter and longer than a piece, and answers shorter and longer than their prompts.
#[test]
fn requests_run_in_one_batch_and_each_gets_its_answer() {
    let echo = Echo::new(3);
    let engine = serve(echo.clone()).expect("it is served");
    let prompts: [(Vec<u32>, u32); 3] =
        [(vec![5, 6, 7], 8), ((100..150).collect(), 20), (vec![9], 1)];
    thread::scope(|s| {
        for (prompt, most) in &prompts {
            let engine = &engine;
            s.spawn(move || {
                let right: Vec<i128> = prompt
                    .iter()
                    .cycle()
                    .take(*most as usize)
                    .map(|w| i128::from(*w))
                    .collect();
                assert_eq!(
                    answer(engine, request(prompt, *most)),
                    (right, EndWire::Done)
                );
            });
        }
    });
    assert_eq!(echo.largest_batch(), 3);
}

/// A request that it cannot take is refused with the executor's own reason, and the next one is
/// served.
#[test]
fn a_request_that_does_not_fit_is_refused() {
    let engine = serve(Echo::new(0)).expect("it is served");
    let refused = |r| engine.submit(r).err();
    assert_eq!(refused(request(&[], 1)), Some(SubmitErrorWire::Invalid));
    assert_eq!(
        refused(request(&[1], MAX_TOKENS)),
        Some(SubmitErrorWire::TooLarge {
            asked: u64::from(MAX_TOKENS) + 1,
            limit: MAX_TOKENS.into()
        })
    );
    assert_eq!(
        answer(&engine, request(&[4, 2], 2)),
        (vec![4, 2], EndWire::Done)
    );
}
