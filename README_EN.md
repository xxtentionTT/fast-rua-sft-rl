# One RTX 4090: running the official 27B, then training my own 9B

[中文](README.md) · [Videos and replays](https://xxtentiontt.github.io/fast-rua-sft-rl/) (page in Chinese)

[Fast-RUA](https://github.com/roboterax/Fast-RUA) controls a robot arm with a language model that looks at pictures and writes Python. This project does two things on a single 48 GB RTX 4090:

1. **Get the official 27B running.** FP8 quantization cut the weights from 55.7 GB to 30.1 GB, and speculative decoding cut each turn from 4.9 s to 1.9 s. I then tested its base, SFT and RL stages.
2. **Use it as the teacher for my own 9B.** I collected 560 episodes, trained Qwen3.5-9B on 425 trajectories (SFT), ran ten rounds of single-GPU RL, and compared before and after on one shared exam.

In total: **2,016 simulated episodes**. Main result (successes on the same 40 LIBERO tasks, one attempt each):

| Model | Base | SFT | SFT + RL |
|---|---|---|---|
| 27B (official weights) | 0 | 28 | **36** |
| 9B (trained here) | 3 | 22 | 23 |

- **SFT taught the tasks.** Both models went from almost nothing to more than half.
- **RL helped the official 27B but did not raise my 9B's success rate.** On the 8 tasks the 9B practised: 53/128 before, 51/128 after. On the other 32 it fell from 39/64 to 32/64, which hints at forgetting but is not conclusive. The 27B had about 50 times as much RL practice.
- **RL changed what the 9B does after a mistake.** After a missed grasp, it re-located the object on the next turn 55% of the time, up from 15%. All 8 tasks moved the same way.

![Success at each stage](docs/figures/stages_en.png)

*Same 40 tasks, one attempt each; bars show 95% intervals. The 9B SFT model scored 25/40 in a separate exam. The 27B models are the official weights, run on the same machine.*

## Contents

- [Starting point: the official 27B on one 4090](#starting-point-the-official-27b-on-one-4090)
- [The 9B's three stages: all 40 tasks at once](#the-9bs-three-stages-all-40-tasks-at-once)
- [Seven tasks up close](#seven-tasks-up-close)
- [Which tasks each model solves](#which-tasks-each-model-solves)
- [SFT: with too little data, a lower loss did not help](#sft-with-too-little-data-a-lower-loss-did-not-help)
- [Ten rounds of RL practice](#ten-rounds-of-rl-practice)
- [What RL changed](#what-rl-changed)
- [Why success did not rise](#why-success-did-not-rise)
- [Everything that was run](#everything-that-was-run)
- [How it was done](#how-it-was-done)
- [Limits](#limits)
- [Credits](#credits)

## Starting point: the official 27B on one 4090

The 9B's teacher is the official Fast-RUA-27B-RL, so the first step was to make it fit in 48 GB and run fast enough.

| Problem | What I did | Result |
|---|---|---|
| 55.7 GB of weights do not fit | Online **FP8** quantisation while loading | 30.1 GB of weights |
| 4.9 s per turn | **DFlash2 speculative decoding** | Median 1.9 s per turn; one task went from 45.2 s to 21.9 s |
| SAM3 and the simulator need memory too | Capped vLLM's memory share and context length | Peak 45.4 GiB in trial runs; all 560 teacher episodes then completed |

The original precision does not fit on this card, so FP8 was not compared with it. Over 40 tasks, the draft model's guesses were accepted 55.2% of the time, 4.86 tokens per step on average. The paper reports under 1 s per turn, which I did not reach.

![27B-RL on 40 tasks](assets/wall_27b_rl.gif)

**0/40 → 28/40 → 36/40.** Over 80 episodes, SFT solved 61 and RL 72. RL alone solved 11 episodes; SFT alone solved none (p = 0.001).

- **The base model** gripped something in 17 of 40 episodes, but spent about half its steps on slow moves that it chose itself, and ended 15 episodes early.
- **RL** did not make solved tasks faster. It failed less often.
- **Four tasks** still failed on both layouts: the wrong bowl, a drawer in the way, a bottom drawer that it could not fill, and a microwave door that it could not close.
- **On eight LIBERO-PRO variants**, with changed layouts or instructions, 27B-RL solved 28/32.

The official RL run trained on all 50 initial layouts, so these 40-task scores do not measure generalisation.

## The 9B's three stages: all 40 tasks at once

Each cell is one task: green border = solved, red = not solved. On the [project page](https://xxtentiontt.github.io/fast-rua-sft-rl/) you can click any task to watch the three stages side by side.

**Base 9B: 3/40**

![Base 9B on 40 tasks](assets/wall_base.gif)

**SFT: 22/40**

![SFT on 40 tasks](assets/wall_sft.gif)

**SFT + RL: 23/40**

![SFT + RL on 40 tasks](assets/wall_rl.gif)

## Seven tasks up close

Left: base 9B. Middle: SFT. Right: SFT + RL. All three start from the same object layout. Thinking pauses are removed and playback is 2–3× speed. Labels: 成功 = success, 失败 = failure, 抓空 = missed grasps, 被挡 = blocked moves.

### Learned from SFT

Milk into the basket, bowl onto the stove, ketchup into the basket.

![Milk](assets/9b_object_t7.gif)
![Bowl](assets/9b_goal_t1.gif)
![Ketchup](assets/9b_object_t4.gif)

### Solved after RL, not by SFT

**Both moka pots on the stove.** SFT missed 13 grasps and ran out of steps. After RL, the model gripped each pot at the first try.

![Both moka pots](assets/9b_10_t8.gif)

**Stove on, moka pot on it.** SFT missed 11 grasps at the same spot. After RL, the model knocked the pot over, then found it again and picked it up.

![Moka pot](assets/9b_10_t2.gif)

### Lost after RL

**Turn on the stove.** It measured the knob at y ≈ 0.20 but reached for y ≈ 0.245, about 4.5 cm off, and the gripper jammed against the edge.

![Stove](assets/9b_goal_t7.gif)

**Butter into the basket.** It mistook the chocolate pudding for the butter, and measured the pudding again when it re-checked.

![Butter](assets/9b_object_t6.gif)

These episodes were hand-picked, good and bad, to show behaviour. They do not represent the overall success rate.

## Which tasks each model solves

![40-task map](docs/figures/task_map_en.png)

One attempt per cell, so single cells are noisy: given the same layout twice, the SFT model got the same outcome in only 39 of 64 layouts. Whether RL helped is judged on the larger shared exam below. The teacher failed all 14 attempts at four tasks (Spatial 4, Goal 3, LIBERO-10 3 and 9), and the student did not learn them either.

## SFT: with too little data, a lower loss did not help

![Validation loss](docs/figures/sft_loss_en.png)

With 50 trajectories the validation loss fell from 0.638 to 0.292, yet the model solved 3/40, the same as the base model. With 425 it reached 0.194 and 25/40. The runs differ in both data variety and amount of training, so this does not separate the two.

**Where SFT still failed.** I read the records of the 8 trained tasks that it missed in the first exam. In five it picked or pointed at the wrong thing (such as barbecue sauce for ketchup). In three it moved to the wrong place or kept being blocked. In all of them it could not recover from the first mistake. These became the RL tasks.

## Ten rounds of RL practice

![RL rounds](docs/figures/rl_rounds_en.png)

141/320 successes in the first five rounds and 147/320 in the last five. Layouts changed every round, so this is not a progress curve. The bottom two tasks almost always failed and gave little to learn from.

## What RL changed

**Success rate: no gain detected.** Both models played the same 192 episodes, on layouts neither had trained on.

![Exam difference](docs/figures/exam_diff_en.png)

Both intervals include zero, and a gain of a few points would not show up here. The drop is concentrated in the 24 tasks that SFT had learned: 39/48 → 31/48 (p = 0.058).

**Behaviour: it looks again after a miss.** The teacher almost always succeeded at the first try, so SFT never showed the model how to recover.

![Re-locating after a missed grasp](docs/figures/refind_en.png)

Overall 52/344 → 131/237; the 95% interval of the change is +31 to +50 points. Looking again is not the same as recovering, though: among episodes with a missed grasp, successes went from 2/52 to 6/61.

## Why success did not rise

These are guesses from the data, not tested:

1. **Too little practice.** 640 episodes, about 2% of the official RL run.
2. **Only 8 tasks.** The other tasks were not mixed in, so they may have been partly forgotten.
3. **Coarse credit.** An episode has a dozen or more decisions but one outcome, so good steps in failed episodes are penalised too.

For reference, the official 27B, trained with far more RL, went from 61/80 (SFT) to 72/80 on the same machine.

## Everything that was run

**2,016 simulated episodes** and three training runs:

| Experiment | Model | Episodes | Successes | Question |
|---|---|---|---|---|
| Official model | 27B-RL | 80 | 72 | Does one 4090 reach the published level? |
| Official ladder | 27B-SFT | 80 | 61 | What does each official stage add? |
| Official ladder | 27B base | 56 | 2 | Same (the server stopped after 16 tasks of the second exam) |
| Changed tasks (LIBERO-PRO) | 27B-RL | 32 | 28 | Does it cope with new layouts or instructions? |
| Teacher data | 27B-RL | 560 | 498 | Training data for the 9B |
| Baseline | 9B base | 40 | 3 | What can it do untrained? |
| Small SFT | 9B + 50 trajectories | 40 | 3 | Is a little data enough? |
| Full SFT | 9B + 425 trajectories | 40 | 25 | How far does SFT get? |
| Picking RL tasks | 9B-SFT | 64 | 27 | Which tasks sometimes work and sometimes fail? |
| RL training | 9B, updated each round | 640 | 288 | Let it practise |
| Shared exam | 9B-SFT | 192 | 92 | Level before RL |
| Shared exam | 9B-SFT + RL | 192 | 83 | Level after RL |

Rows differ in tasks and attempts, so their success counts are not directly comparable. Turn-by-turn replays of the 27B models, and a comparison with four other robot-use agents, are in [robot-use-agents-lab](https://github.com/xxtentionTT/robot-use-agents-lab).

## How it was done

| Stage | What | Time |
|---|---|---|
| Data | Fast-RUA-27B-RL as teacher, 560 episodes, 498 successes kept | not recorded |
| SFT | LoRA (r = 32, 0.85% of parameters), 425 trajectories, 3,357 decisions, 2 epochs | about 13 h |
| RL | Single-GPU GRPO: 8 tasks × 8 attempts per round, 10 rounds | about 10 h |
| Exam | Both models on the same 192 episodes | about 2 h 23 min |

Initial states 0–13 were used for SFT, 22–49 for RL, and 14–21 only for the exam.

This is a walk through the pipeline, not a reproduction of the official scores: a 9B student instead of 27B, LoRA instead of full training, a 27B-RL teacher instead of GPT-6 Astra, LIBERO data only, and 64 episodes per RL round instead of 1,024.

The commands are in the [Chinese README](README.md#自己跑). Script comments are mostly in Chinese.

## Limits

- One RL run, with no repeat under another seed.
- Simulation only (LIBERO).
- "Re-locating" means that the next turn's code calls `find` or `measure`. It does not mean that the result was accurate.

## Credits

The training, RL, exam and analysis scripts were written with help from Claude. The harness, data export and models come from [Fast-RUA](https://github.com/roboterax/Fast-RUA) (Apache 2.0); `record_video.patch` modifies it. This repository is also under Apache 2.0.
