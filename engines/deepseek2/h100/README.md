# coral-deepseek2-h100

## Role
DeepSeek-V2-Lite on one H100, as the one value that the shared startup (`server/startup`) takes: `coral serve h100-deepseek-v2` (`H100_DEEPSEEK`). The card is `server/devices/h100`'s.

It has 24 step sizes: one token each of up to 1, 2, 3, 8, 16, 24 and 32 requests; ten of 2 to 128 rows, in which a request may have its last token and up to seven draft tokens; and 32 requests with 256, 512, 1,024, 2,048, 4,096, 8,192 and 16,384 rows, where a prompt goes in by pieces, beside others with draft tokens or without. The start counts its pages of 16 rows, by what the plans leave of the card: 97,329, over nine requests of the model's whole context. Requests share the pages of an equal beginning.

The draft tokens come from each request's own prompt and answer and from the answers of all requests; with `--draft-tokens-from own` from no other request. The server proposes as many as are worth the longer step, by its own times; `--draft-tokens 0,1` proposes none ([options](../../../server/startup/OPTIONS.md)). With them no step is made ready while one runs, and the longest request is six tokens shorter than its pages allow.

`drafter` is the same target with a published drafter behind its steps, up to two draft tokens a request beside those from the text: `coral serve h100-deepseek-v2-drafter` (`drafter::H100_DEEPSEEK_DRAFTER`).

## Trust
Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given.

## Entry points
`H100_DEEPSEEK`
