# coral-gemma3-mi210-session

## Role
Two MI210s serving Gemma 3 with pictures, as plain Rust may call it: `mi210-gemma3-pictures` of `../mi210` opens it, and `mi210-gemma3`, the text alone, opens the card's common root. It picks what the card's common root does (`../../shared/mi210`), with the same pins, but for the prefix cache: while an answer is written, the
pages of the sliding-window store that stand before its prompt's end stay as young as the answer's last page (`AgedByAnswer` of `coral-policy-prefix-cache`). With pictures few of these pages are left for idle chats, and
after a long answer the next question would find its prompt's end gone.

The session's types are those of `../../../runtime/root-session` with this root's picks, `Mi210Pictures`, and `open` ensures what `../../shared/mi210`'s does. What the card says of itself (its constants, the pin
of its ROCm files, SHA-256) the application takes from the card, `coral-server-device-mi210`.

What a root is and which checks it asks for: `../../shared/mi210/README.md`.

## Trust
No trusted code.

## Entry points
`open`, `a_step_is_late`, `SEVERAL_DEPTH` and `SEVERAL_FEED` (what a session may do on more than one GPU), and the types of a session, `LmSession` to `LmStream`.
