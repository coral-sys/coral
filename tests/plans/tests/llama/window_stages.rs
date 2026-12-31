//! The windows of Llama 3.1 8B's graph, as one and as two GPUs run it: each reads nodes that the
//! earlier steps hold.
use crate::plans;
use coral_decode_rules::token::rule::token_links_exec;
use coral_plan_units::window_stages::check_windows_held;

#[test]
fn the_earlier_steps_hold_what_the_windows_read() -> Result<(), String> {
    for gpus in [1, 2] {
        let d = &plans(gpus)?.deployment;
        let links = token_links_exec(&d.policy.decode[0].attributes);
        assert_eq!(check_windows_held(d, &links, &mut 0), Ok(()), "{gpus} GPUs");
    }
    Ok(())
}
