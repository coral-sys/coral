//! **The batcher starts on the step classes of Llama on one and two MI210s and on one H100, and of
//! Gemma 3 on two MI210s**: with each list a prompt can go in beside every running request. The
//! plan check cannot say it, as each plan is right by itself, and a start hears it only after the
//! load. The rule is the batcher's own (`coral_server_scheduling_policy::check_limits`), asked with
//! the sizes, the request slots and the pieces of a prompt that a start gives it. The models are
//! cut to two layers: the classes do not depend on their number.
use coral_server_scheduling_policy::{check_limits, Knobs, WindowPoolSizing, Window};
use coral_gemma3_mi210::kernels;
use coral_test_plans::llama::catalog;
use coral_model_gemma3::graph::Gemma3Window;
use coral_model_llama31::Llama31;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenFamily;
use coral_server_startup::{piece, request_slots};
use coral_test_plans::start::sizes;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::{config, gemma3_27b, h100, llama};
use coral_runtime_requests::PlanLimits;

/// The batcher's answer for the classes `of` of `model` in `text`, on the pool and the slots of
/// `at`.
fn starts(
    of: &[Option<PlanLimits>],
    model: &dyn TokenFamily,
    text: &str,
    at: &Placement,
) -> Result<(), String> {
    let model = model.read(config(text)?).map_err(|e| format!("{e:?}"))?;
    let number = |n: u64| u32::try_from(n).map_err(|e| e.to_string());
    let (chunk, grain) = piece(model.prompt, of, at.rows_per_page);
    let request_slots = number(request_slots(of, at.slots))?;
    // The store that keeps every step, and the one with a sliding window where the model has one.
    let (mut pages, mut window) = (0, None);
    for (store, has) in model
        .stores
        .iter()
        .filter(|s| s.cells.is_none())
        .zip(&at.pages)
    {
        let Some(steps) = store.steps_read else {
            pages = *has;
            continue;
        };
        let most = of.iter().flatten().map(|s| s.max_steps).max().unwrap_or(0);
        let load = WindowPoolSizing {
            request_slots,
            places: number(model.max_context_tokens)?,
            ahead: 1,
            batches: 1,
            steps: number(most)?,
            kept: 0,
        };
        let sized = Window::sized(number(steps)?, number(at.rows_per_page)?, load);
        window = Some(Window {
            pages: number(*has)?,
            ..sized
        });
    }
    let knobs = Knobs {
        chunk: number(chunk)?,
        page: number(at.rows_per_page)?,
        grain: number(grain)?,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: number(pages * at.rows_per_page)?,
        pages: number(pages)?,
        window,
    };
    check_limits(of, request_slots, knobs)
}

#[test]
fn a_prompt_goes_in_beside_every_active_request() -> Result<(), String> {
    let (small, gemma) = (h100::cut(2)?, gemma3_27b::two_layers()?);
    let llama_on = |gpus| -> Result<ReadPlans, String> {
        llama::plans_of_text(&small, &catalog(), &llama::placement(gpus)).map(ReadPlans::from)
    };
    let on_h100 = h100::plans_of(&small, &(coral_llama31_h100::H100.catalog)(), h100::PAGES)?;
    let of_gemma = gemma3_27b::plans_of(&gemma, &kernels::text(), gemma3_27b::PAGES)?;
    let lists: [(&str, ReadPlans, &dyn TokenFamily, &str, Placement); 4] = [
        (
            "Llama on one MI210",
            llama_on(1)?,
            &Llama31,
            &small,
            llama::placement(1),
        ),
        (
            "Llama on two MI210s",
            llama_on(2)?,
            &Llama31,
            &small,
            llama::placement(2),
        ),
        (
            "Llama on one H100",
            on_h100,
            &Llama31,
            &small,
            h100::placement(h100::PAGES),
        ),
        (
            "Gemma 3 on two MI210s",
            of_gemma,
            &Gemma3Window,
            &gemma,
            gemma3_27b::placement(gemma3_27b::PAGES),
        ),
    ];
    for (name, plans, model, text, at) in &lists {
        let of = sizes(&plans.built).expect("the sizes");
        println!(
            "{name}: {} request slots, {:?}",
            request_slots(&of, at.slots),
            of.iter().flatten().collect::<Vec<_>>()
        );
        assert_eq!(starts(&of, *model, text, at), Ok(()), "{name}");
        // Planted: every class with a pick table has room for one request, beside a class of as
        // many requests as before without one. That class takes no record in which a step gives no
        // output, so no piece of a prompt before its last token.
        let most = request_slots(&of, at.slots);
        let mut alone = of.clone();
        alone
            .iter_mut()
            .flatten()
            .filter(|s| s.takes_silent_steps)
            .for_each(|s| s.max_requests = 1);
        alone.push(Some(PlanLimits {
            max_requests: most,
            max_steps: most,
            takes_silent_steps: false,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        }));
        let why = "no class takes 16 input steps in a batch of more than 1 requests";
        assert_eq!(
            starts(&alone, *model, text, at),
            Err(why.to_string()),
            "{name}"
        );
    }
    Ok(())
}
