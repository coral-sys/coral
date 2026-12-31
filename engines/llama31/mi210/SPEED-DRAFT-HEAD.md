# Measured speed of Llama 3.1 8B with its draft head on two MI210s (`mi210-drafter`)

Coral with the draft head over Coral without it, 29 December 2026: main at 7535d2f6 serving `mi210-drafter`, over main at f402a5be, 15 minutes older, serving `mi210` on two GPUs. The recorded coding sessions of `SPEED.md`; 1.00 is level, more is better for the head. The claim says nothing of speed.

What speaks against the head:

- **The first token comes later at every load:** 0.93 to 0.98 times as soon in the mean wait. Question by question, which is what a usual question meets, it is 0.89 and 0.87 at 24 and 32 users: the middle one waits 0.48 and 0.52 s for 0.42 and 0.45. Each user asks again when the answer is there, and answers end sooner, so more prompts wait for each other. With the arrival times of the server without the head given to both, on other sessions, it came 0.999 to 1.014 times as soon at 3 to 32 users.
- **More first tokens are late at 24 and 32 users:** nine of ten are there after 7.5 and 10.0 s, without the head after 5.8 and 8.6. Short questions waiting over 3 s: 3.0 and 5.3 a run for 1.9 and 4.4.
- **The gain lies in the long answers.** With every answer counted alike, the time a token is 1.09, 1.00, 1.04, 0.97, 0.99 and 1.01 times as short with 1, 3, 8, 12, 24 and 32 users: from 3 users on a usual, short answer gains next to nothing.
- **The two sides did not run side by side:** each ran alone, on machines of one kind, within an hour of the other. Such an hour can part two equal servers by 1 or 2 %, and the gain in tokens a second is 2 to 4 %.

| Users at once | Tokens a second | Whole request | Time a token | First token, by the mean wait | First token, question by question | Mean first token, s, with and without |
|---|---|---|---|---|---|---|
| 1 | 1.037 (error 0.8 %) | 1.125 (2.1) | 1.204 | 0.977 (0.2) | 0.979 | 0.40, 0.39 |
| 3 | 1.035 (1.1) | 1.085 (2.1) | 1.167 | 0.959 (2.9) | 0.976 | 0.53, 0.51 |
| 8 | 1.042 (0.6) | 1.081 (1.9) | 1.113 | 0.934 (5.3) | 0.930 | 0.59, 0.55 |
| 12 | 1.034 (0.3) | 1.060 (0.9) | 1.089 | 0.958 (0.6) | 0.931 | 1.11, 1.06 |
| 24 | 1.019 (0.7) | 1.020 (0.9) | 1.053 | 0.937 (1.1) | 0.886 | 2.13, 1.99 |
| 32 | 1.039 (0.3) | 1.048 (0.4) | 1.090 | 0.935 (2.5) | 0.874 | 2.72, 2.55 |

Ten sets of questions at 1 and 3 users, one run a side on each; from 8 on four, two runs a side on each: the mean of the logarithms over the sets, and its error. Tokens a second is what `SPEED.md` calls so: pauses of the users fill over half of the time at 1 and 3 users and thin it; whole request and time a token do not hold them. A second reader found the columns again by a program of their own, the time a token within 2 % of these, for it was counted from another first token. The questions were sealed before the first play and nothing was tuned on them; which of the two is compared with which was chosen afterwards.

- **Answers,** 488 with the head held against the exact model: none of 94,860 tokens lies more than 1 under the best one, and all 190 answers that circled or were cut are the exact model's too. 65 % of the tokens stand behind an accepted draft token. No draft pass had a number that is not finite.
- **What ran:** with the head 7535d2f6bd5eabe874a741eb1d34ca0def2dc436, program SHA-256 `b065d68631b6fb41cb805b4dcb75022a759f987cb63df02053d8dd171003b666`; without it f402a5be9cbfe3ae5b1057fe854143a2a7161df9, `0cbd87b69aa43ad6d2b94d0b2eb5e506f9299bbae85bf2aa499b0fe765fb5b6b`. Two later changes are not in it: draft tokens at a page's last place, and no limit of 768 prompt tokens beside 28 answers. With both, on other sessions, whole requests were done 1.00 to 1.04 times as fast as by 7535d2f6.
