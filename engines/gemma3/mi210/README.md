# coral-gemma3-mi210

## Role

Gemma 3 on two MI210s, the text alone and with the pictures of a request. The crate gives each as one value to the shared startup (`server/startup`): the card (`server/devices/mi210`), the model, and what holds for the two together. What the card
fixes for every model on it, its files and its options are on [the card's page](../../../server/devices/mi210/README.md).

| Target | Model | GPUs | Served |
| --- | --- | --- | --- |
| `mi210-gemma3` (`MI210_GEMMA3`, `src/gemma3.rs`) | Gemma 3 27B, text | 2 | yes, with draft tokens from each request's own prompt and answer, never from another request's (`--draft-tokens`, [options](../../../server/startup/OPTIONS.md)). This form, with two stores of pages, passed the accuracy test on a test build without draft tokens (`docs/guarantee/05g-what-is-not-claimed.md`) and has no judged speed yet. The speed of the form before it, with one store, stands in `SPEED.md` |
| `mi210-gemma3-pictures` (`MI210_GEMMA3_PICTURES`, `src/gemma3_pictures.rs`) | Gemma 3 27B, text and pictures | 2 | yes, with draft tokens as `mi210-gemma3`, but none in a step that reads a picture. It passed the accuracy test with pictures on a test build without draft tokens ([its page](../../../docs/guarantee/05k-target-mi210-gemma3-pictures.md) says on how many chats) and has no judged speed yet |

`mi210-gemma3` runs up to 32 requests at once; more wait. A request counts with the pages that it holds, whether it names the length of its answer (`max_tokens`) or not, and one more starts while its prompt fits and 256 tokens more are free for each that runs. **When the pages run out, the request that came last gives its pages back and goes on later**, computed again from its prompt and the tokens that its client has: the client sees a pause. If a row of numbers inside the model grows beyond about 2^64, its answers go on finite and wrong, without a fault, as Llama's do ([section 50](../../../docs/guarantee/50d-non-finite-values.md)). It has two stores of pages of 16 tokens, each page half on one GPU and half on the other: 41,646 pages for the 10 layers that see the whole text, and 3,288 for the 52 that see the last 1,024 tokens. Of these 3,288, 1,024 are beside those that the 32 request slots need. A start that keeps no chats in the host's memory has 1,536 there, and 38,984 pages of the first store: then what the second lets go is read again. **The start counts the first number itself** and says it: the plans may take of each GPU what the kernel driver says that it has, less 2.7 GB for what lies beside them, and what the rest of the plans leaves is pages. One request's limit is 131,068 tokens, four fewer than the model's 131,072. The two stores can be split otherwise: `--window-kept-pages <n>` says how many pages of the second are beside those of the request slots, and fewer there leave room for more of the first; `--pages <n>` takes a number of your own. A split that does not fit the GPUs is refused before the weights are read. **In the sliding-window store a prompt may keep pages for tokens that did not go in that step.** In 37,107 made-up orders of requests nobody was left without an answer; with `--prefix-cache off` or few `--window-kept-pages` there is no spare room beside that, and that it cannot happen is not proved. `mi210-gemma3-pictures` runs 32 requests at once too, and has 24,020 pages of the first store and 3,264 of the second. It takes pictures in chat requests (`Application::pictures`).

A plain start of `mi210-gemma3` keeps chats that rest in the host's memory: 188 GB where the host has them free beside the load, fewer where it has less, and none below 75 GB. It says what it takes, `--host-cache-pages 0` turns it off, and [its page](../../../docs/guarantee/05k-target-mi210-gemma3.md) has the numbers. `mi210-gemma3-pictures` keeps none unless the option says so.

What each of the two decides of a step is in `engines/gemma3/mi210-policy`, with what was measured. Both size a step with prompt tokens by the times of this server's steps. `mi210-gemma3` (`GemmaText`) lets a prompt that needs no more than an equal share of a step go in whole beside longer ones, and while 8 prompts or more wait it reads those with at most 8,192 unread tokens first. `mi210-gemma3-pictures` (`GemmaPictures`) reads by arrival and gives a step with a prompt at most 1,024 tokens while somebody writes. Once five questions wait for their pictures it has three pictures computed in a row and read by one step, until none of those five or more is left.

## Trust

Plain Rust, no proof. The verified startup checks the bytes and the plan it is given.

## Entry points

`MI210_GEMMA3`, `MI210_GEMMA3_PICTURES`; `kernels` (`src/kernels.rs`): the step sizes of both, and which kernel runs at each where several are right, with the measurements that chose them. The kernels' crate says where a kernel is right and holds no size of a model.
