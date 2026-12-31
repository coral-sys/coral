# coral-qwen36-h100-fp8-session

## Role
One H100 serving a language model with 8-bit weights, as plain Rust may call it, with draft tokens or without: how many steps a record adds to a request is a word of the model's token rule. It is `../../shared/h100` with FP8's additions in front of its lists
(`coral_rewrite_quant::fp8`, `coral_format_tensor::lists`) and with pins of its own (`../h100-fp8-pins`): the same target, checkpoint format and host kernel. The session's
types are those of `../../../runtime/root-session` with this root's picks, `H100Qwen36Fp8`, and `open` ensures what `../../shared/h100`'s does, of its own pins.

Its lists name the kernels that plans with such weights launch, at every size of a step: dense products, mixtures of experts and recurrent layers. The applications on these weights (`engines/<model>/h100-fp8`) serve by it.

What a root is and which checks it asks for: `../../shared/mi210/README.md`.

## Trust
No trusted code.

## Entry points
`open`, `constants`, `SEVERAL_DEPTH` and `SEVERAL_FEED` (what a session may do on more than one GPU), `cuda_runtime`, `operator_descriptions`, `a_step_is_late`, the lists `kernels`, `picks` and `structs`, and the types of a session, `LmSession` to `LmStream`.
