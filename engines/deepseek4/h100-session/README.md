# coral-deepseek4-h100-session

## Role
Four H100s serving DeepSeek-V4, as plain Rust may call it. It is `../../qwen36/h100-fp8-session` with lists of its own
(`coral_rewrite_deepseek4::lists`) and with pins of its own (`H100_DEEPSEEK4` of `../h100-pins`), which also have the
collective library, and but for the prefix cache: while an answer is written, the page of the sliding-window stores that
stands before its prompt's end stays as young as the answer's last page (`AgedByAnswer` of `coral-policy-prefix-cache`). These stores have
few pages for idle chats, and after a long answer the next question would find its prompt's end gone. The target, the
checkpoint format and the host kernel are the same. The session's types are those of `../../../runtime/root-session` with
this root's picks, `H100DeepSeek4`.

`coral serve h100-deepseek4-drafts` runs on it, and so does `h100-deepseek4`, the same model without draft tokens, which
is not served (`engines/deepseek4/h100`). Its lists name the manifests, products and struct tables that V4's contracts
launch (`../h100-pins`).

What a root is and which checks it asks for: `../../shared/mi210/README.md`.

## Trust
No trusted code.

## Entry points
`open`, `constants`, `SEVERAL_DEPTH` and `SEVERAL_FEED` (what a session may do on more than one GPU), `cuda_runtime`, `operator_descriptions`, `a_step_is_late`, the lists `kernels`, `picks` and `structs`, and the types of a session, `LmSession` to `LmStream`.
