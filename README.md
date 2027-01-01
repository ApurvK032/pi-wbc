<h1 align="center">π-WBC</h1>

<p align="center"><b>A simulated Unitree G1 humanoid walks to a table, picks up the object you name and
puts it in the bin you name. A whole-body controller trained with reinforcement learning keeps it
balanced; a fine-tuned GR00T N1.6 tells it what to do from the head camera.</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/robot-Unitree%20G1%2C%2029%20DoF-555" alt="Robot: Unitree G1, 29 DoF">
  <img src="https://img.shields.io/badge/RL-PPO%20%28rsl__rl%29-8250df" alt="RL: PPO (rsl_rl)">
  <img src="https://img.shields.io/badge/VLA-GR00T%20N1.6-76b900" alt="VLA: GR00T N1.6">
  <img src="https://img.shields.io/badge/Isaac%20Lab-3.0-76b900" alt="Isaac Lab 3.0">
  <img src="https://img.shields.io/badge/MuJoCo-3.12-1f6feb" alt="MuJoCo 3.12">
</p>

<p align="center">
  <img src="results/stage4/media/groot_pick_and_place.gif" alt="Left: the G1 walks to a table, picks up the blue bottle and drops it in the purple bin. Right: the head-camera pictures GR00T was given during the same episode" width="800">
</p>
<p align="center"><em>"Drop the blue bottle into the purple bin." Left: the robot. Right: what GR00T sees.
One of three successes in five recorded attempts, 2x speed. On 384 layouts it had never seen, this
model succeeds 69.5% of the time (95% CI 64.8-73.9%). The newest models do better.</em></p>

| **68% → 76%** | **1 fall** | **2.5 m/s** | **3 simulators** |
|:---:|:---:|:---:|:---:|
| of unseen layouts solved by GR00T through this controller, after 1,000 short clips taught it to correct a bad stop (gain 8.0 points, 95% CI 4.2-11.7) | in 66,000 MuJoCo test episodes without kicks, over three training seeds | kicks survived at least 95% of the time by the controller alone, on every training seed | run the same policy without retraining: Isaac Lab, MuJoCo (a close relative of the training physics) and Isaac Sim (PhysX) |

Everything here is simulation. Nothing has run on a real robot.

## The finding: the walk to the table decides the task

I trained GR00T the same way twice: once on demonstrations through my controller, once through
NVIDIA's released G1 controller. Through mine it solves **67-70%** of the validation layouts;
through NVIDIA's, **25-33%**. Repeating both trainings with a new seed gave the same gap.

Most of that gap is made before the robot reaches for anything. When a scripted expert does the
approach and GR00T the rest, it reverses:

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/handover-dark.png">
  <img src="results/figures/handover-light.png" alt="Layouts solved by the models trained through this project's controller and through NVIDIA's. GR00T doing everything: 69% and 29%. The expert walks and GR00T does the rest: 87% and 94%. The expert doing everything: 95% and 97%" width="760">
</picture>
</p>
<p align="center"><em>256 layouts. Each GR00T bar is the mean of four runs (two trained models, two passes
each), shown as dots. Each expert bar is one run.</em></p>

Seen from above, one dot per episode, this is where GR00T stops when it walks by itself:

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/stops-dark.png">
  <img src="results/figures/stops-light.png" alt="Two top-down maps of where the robot stopped in each episode. Models trained through this project's controller cluster around the right spot; those trained through NVIDIA's spread 30 cm to either side, and only the stops near the middle are solved" width="820">
</picture>
</p>
<p align="center"><em>The cross is where the scripted expert stands on average; the grey band is 6 cm to either
side. 991 episodes on the left and 1,014 on the right, of which 32 failed ones lie outside the
picture.</em></p>

- **From the right spot, both work.** Within 6 cm to either side they solve 81% and 72% of episodes; from 10 cm or
  more, 5 of 617. Mine stop within 6 cm in 80% of episodes, NVIDIA's in 27%.
- **Replacing the approach closes the gap.** The models trained through NVIDIA's controller go to
  92-96%, close to the expert's 97%; mine go to 85-88%. The expert's approach fixes the stopping
  place, hand, heading and timing together, so this doesn't single out one of them.
- **It is not simply a worse controller.** On a larger set of 1,088 layouts the expert does slightly
  *better* through NVIDIA's (96.4% against 92.8%).

<p align="center">
  <img src="results/stage4/media/run5_wrong_stance.gif" alt="The robot stops with the blue bottle straight ahead instead of in front of its right hand, and the hand comes down on the yellow can" width="800">
</p>
<p align="center"><em>What the failure looks like: asked for the blue bottle, the robot stops too far to
one side and its hand comes down on the yellow can.</em></p>

**Which layer goes wrong first?** Mostly GR00T, in its walk to the table: 71% of failures through my
controller, 91% through NVIDIA's. No robot fell. These are first warning signs, not proven causes:
when the controller stays in the range it has under the expert, the rule points to GR00T.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/failures-dark.png">
  <img src="results/figures/failures-light.png" alt="Share of episodes that failed, by where they first went wrong. GR00T alone through NVIDIA's controller: 71% failed, nearly all in the walk. Alone through this project's controller: 31%, mostly in the walk. After the expert's walk: 13% through this project's and 6% through NVIDIA's" width="820">
</picture>
</p>
<p align="center"><em>1,024 episodes per bar. The rule was fixed from the expert's runs before any failure was
looked at.</em></p>

Why the models trained through NVIDIA's controller walk up less exactly is still open. Evidence:
[stage 4](results/stage4/README.md), [stage 5](results/stage5/README.md).

## Fixing the walk

If the walk decides the task, a better walk should raise success. So the scripted expert recorded
1,000 short clips that start where GR00T tends to stop wrongly and show only the correction: move
over to the correct spot, then raise the arm. I trained GR00T again with these clips beside the same 1,000
demonstrations, once for each of my two training seeds, and changed nothing else.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/corrections-dark.png">
  <img src="results/figures/corrections-light.png" alt="Two bar charts, without and with the correction clips. Layouts solved: 68% to 73% for the first training seed and 69% to 80% for the second. Stopped in the wrong place: 22% to 9% and 24% to 5%" width="820">
</picture>
</p>
<p align="center"><em>232 layouts nothing had used before. Each bar is the mean of two runs of one trained model,
shown as dots.</em></p>

- **Success rose from 68% to 76%,** a gain of 8.0 points (95% interval 4.2 to 11.7). The two training seeds
  gained 5.2 and 10.8 points. The rule for calling it a gain was fixed before these models were trained.
- **The walk is what changed.** The robot stopped in the wrong place, more than 6 cm to the side for a full second, in
  211 of 928 episodes before and in 66 after.
- **What is left is the arm's work.** Of the 220 failures that remain, 199 come after an arm goes up, and about
  half of those knock over another object.
- **One thing this test can't rule out:** the new models also saw more data. Doubling the ordinary
  demonstrations had shown no gain, but that was a single training run.

Evidence: [the walk fix](results/walk_fix/README.md).

## What domain randomization buys

The final controller, trained with and without randomization, under the same scripted expert:

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/conditions-dark.png">
  <img src="results/figures/conditions-light.png" alt="Layouts solved without and with domain randomization in training, one line per training seed. 50 ms delay: from 0% to 75-82%. Slippery floor: from 43-63% to 92-93%. Normal conditions, kicks and heavier objects: two seeds rise or stay level and seed 3 falls. NVIDIA's controller: 54%, 77%, 97%, 86% and 70%" width="860">
</picture>
</p>
<p align="center"><em>256 layouts per point. The rule for a claim, all three training seeds ahead, was fixed before
any training.</em></p>

- **With a 50 ms delay** in the leg and waist commands, the randomized controllers solve 211, 202 and
  191 of 256 layouts. Without randomization all three solve **none**: the robots fall.
- **On a slippery floor** (foot friction 0.2) they solve 238, 236 and 237, against 109, 160 and 151.
- **Elsewhere the training seeds disagree**, so I claim nothing there.
- **Staying up is not finishing the task.** Kicks of 0.5 m/s never made the robot fall, yet they cut
  the expert from 90 to 18 of 96 development layouts.

What each part of training does for balance: [the ablation](docs/DETAILS.md#what-each-part-of-training-buys).

## How it works

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/system-dark.png">
  <img src="results/figures/system-light.png" alt="The instruction goes to GR00T N1.6, which decides what to do. It sends walking speed, body height and torso lean to the RL controller, and arm and hand targets straight to the robot. The controller runs at 50 Hz and drives the 15 leg and waist joints from the joint encoders and IMU. The head camera and joint angles go back to GR00T" width="860">
</picture>
</p>

1. **Controller.** A teacher learns with PPO across 4,096 simulated robots, using information a
   real robot cannot measure. A student that sees only the IMU and joint encoders then learns to
   copy it. Six kinds of domain randomization make it robust; a curriculum widens the commands as
   it improves.

<p align="center">
  <img src="results/stage1/training.gif" alt="A crowd of 256 G1 robots at three points of training. Before training all of them fall over within three seconds. After 100 iterations most can stand and about 50 fall. After 9,998 iterations they walk, turn, crouch and move their arms, and none falls" width="800">
</p>
<p align="center"><em>Learning to walk: the same 256 robots before training, after 100 iterations and after
9,998, the last with kicks of up to 1.5 m/s. The first two parts are from a short repeat of the start
of training.</em></p>

<p align="center">
  <img src="results/stage1/long_s2_kicks_walk_1.0.gif" alt="Kicked at 2 m/s while walking at 1 m/s" width="270">
  <img src="results/stage1/long_s2_walk_turn.gif" alt="Walking at 0.6 m/s while turning at 0.5 rad/s" width="270">
  <img src="results/stage1/long_s2_arms_walk.gif" alt="Walking while the arms move through their trained range" width="270">
</p>
<p align="center"><em>The controller alone in MuJoCo, where it never trained: kicked at 2 m/s while walking,
walking while turning, and walking while the arms move.</em></p>

2. **Demonstrations.** A scripted expert solves the task through that controller. 2,000 of its
   episodes (17.6 hours) are rendered from the head camera with varied floors, tables and light.

<p align="center">
  <img src="results/stage3/render/head_camera_lift.jpg" alt="Twelve head-camera views of the robot lifting an object, each with different floor, table, wall and light" width="720">
</p>
<p align="center"><em>What the head camera sees in 12 demonstrations, just after the object is lifted.</em></p>

<p align="center">
  <img src="results/stage3/media/herd.gif" alt="64 G1 robots, each at its own table, picking up objects and putting them in bins at the same time" width="720">
</p>
<p align="center"><em>Recording them: 64 robots do the task at once, each at its own table, 2x speed.</em></p>

3. **GR00T.** Fine-tuned on 1,000 of those episodes, it sends the same commands the expert sent.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/progress-dark.png">
  <img src="results/figures/progress-light.png" alt="Layouts solved: first try 0 of 256, absolute arm commands 173 of 256, final test 267 of 384, scripted expert 361 of 384" width="720">
</picture>
</p>

**The bug that taught me the most.** The first GR00T solved 0 of 256 layouts even though its
predictions looked accurate offline. Each arm command was a small change from the measured
position, so tiny errors added up until the arms had drifted by more than 1 rad. Predicting
absolute arm angles instead took it to 173 of 256 (156 at the same training step).

**One GR00T can't simply switch controllers.** Swapped, it solves 0 of 256, in both directions. A model
that reads only the arm and hand joints solves 118 through mine and 37 through NVIDIA's.

More numbers, plots, ablations and mistakes: **[the project in detail](docs/DETAILS.md)**.

## How it was tested

- The 384 test layouts were set aside in advance, and GR00T ran on them once, after the model
  was chosen. The walk fix was tested on 232 others, also unused until then. Rates come with 95% intervals; controller results use three training seeds.
- An audit of the MuJoCo test bench found eight faults. They were fixed and every published
  bench number was rerun, including one that got worse.
- [92 decisions](docs/DECISIONS.md) are logged with their reasons and costs, failed ideas included.

## Limits

- Simulation only, on flat ground, with plain rendered images and five simple objects.
- The 69.5% is one training run; the gap between the controllers and the gain from the correction
  clips rest on two training runs of each kind.
- The harder conditions were run with the scripted expert, not with GR00T.
- Training seeds matter: in normal conditions my three controllers solve 242, 234 and 198 of 256.
- With 2 m/s kicks, 5% of episodes in PhysX end in a fall, against 0.4% where it was trained.
- The controller turns in place too slowly: 0.56-0.72 rad/s when asked for 0.8.

## Check the numbers

Recounts this page's main numbers from the result files. Python 3.9+, nothing to install:

```bash
git clone --depth 1 https://github.com/ApurvK032/pi-wbc.git && cd pi-wbc
python3 scripts/check_headlines.py
```

## Run it

Training needs Linux and an NVIDIA GPU; Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                     # Isaac Lab 3.0 and the tools, about 3.8 GB
scripts/fetch_menagerie.sh  # the MuJoCo G1 model
uv run pytest
```

Commands for every step, with run times: [reproduce](docs/DETAILS.md#reproduce). The trained models
and the dataset are not published yet.

## Status

| Part | Status |
|---|---|
| [Controller](results/stage1/README.md) · [task and demonstrations](results/stage3/README.md) · [GR00T](results/stage4/README.md) · [failure study](results/stage5/README.md) · [walk fix](results/walk_fix/README.md) | done |
| Human motion imitation; π0.5 as a second model | possible later |

## Credits

Built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab), Newton,
[rsl_rl](https://github.com/leggedrobotics/rsl_rl), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
[Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) and NVIDIA's
[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl), the baseline
controller. The robot is Unitree's. Full credits and related work are in
[the details](docs/DETAILS.md#related-work).

## License

Copyright (c) 2026 Apurv Kushwaha. All rights reserved.

This repository is public so the work can be read and cited. It is not open source: no license
is granted to copy, modify or redistribute its code, results or media ([LICENSE](LICENSE)). To
ask for permission, contact me through GitHub. Upstream projects, models and datasets keep their
own licenses.
