//! **The order of a unit's calls**: one at a time on each GPU and waited for, the halves of a
//! collective together, and what stands before a launch.

type R<T> = Result<T, String>;

/// One thing that is done to a GPU, by its number.
#[derive(Debug, PartialEq, Eq)]
pub enum Turned<C> {
    /// The memory that a block's threads share is filled with `byte`, and that is waited for.
    Fill {
        /// The GPU.
        gpu: usize,
        /// What each byte becomes.
        byte: u8,
    },
    /// The call goes to the GPU.
    Call {
        /// The GPU.
        gpu: usize,
        /// The call.
        call: C,
    },
    /// The end of all that went to the GPU.
    Wait {
        /// The GPU.
        gpu: usize,
        /// Of what, for an error's words.
        of: &'static str,
    },
}

/// **The calls `all`, those of each GPU in their order**: each alone and waited for, so that
/// nothing runs beside it; a collective's halves, which `half` tells, together, as neither ends
/// without the other. With `local` a fill stands before every call but a half: a collective is the
/// vendor's, and what it finds in the shared memory is not asked.
///
/// # Errors
/// What `turn` says, and a half without its other.
pub fn one_at_a_time<C>(
    all: Vec<Vec<C>>,
    half: impl Fn(&C) -> bool,
    local: Option<u8>,
    turn: &mut dyn FnMut(Turned<C>) -> R<()>,
) -> R<()> {
    let mut left: Vec<_> = all.into_iter().map(|c| c.into_iter().peekable()).collect();
    loop {
        for (gpu, calls) in left.iter_mut().enumerate() {
            while let Some(call) = calls.next_if(|c| !half(c)) {
                if let Some(byte) = local {
                    turn(Turned::Fill { gpu, byte })?;
                }
                turn(Turned::Call { gpu, call })?;
                turn(Turned::Wait {
                    gpu,
                    of: "a launch",
                })?;
            }
        }
        let waiting = left.iter_mut().filter_map(|c| c.peek().map(|_| ())).count();
        if waiting == 0 {
            return Ok(());
        }
        if waiting != left.len() {
            return Err("a collective without its other half".into());
        }
        for (gpu, calls) in left.iter_mut().enumerate() {
            let call = calls.next().ok_or("no half")?;
            turn(Turned::Call { gpu, call })?;
        }
        (0..left.len()).try_for_each(|gpu| {
            turn(Turned::Wait {
                gpu,
                of: "a collective",
            })
        })?;
    }
}
