# π-WBC in detail

Everything behind the [front page](../README.md): the full numbers, how each part works, what
went wrong, how to reproduce it and what it cannot do. D-numbers are entries in the
[decision log](DECISIONS.md).

<p align="center">
  <img src="../results/stage1/long_s2_walk_turn.gif" alt="The G1 walking at 0.6 m/s while turning at 0.5 rad/s, in plain MuJoCo" width="440">
</p>
<p align="center">
  <img src="../results/stage1/long_s2_turn_0.8.gif" alt="Turning in place at 0.8 rad/s" width="270">
  <img src="../results/stage1/long_s2_kicks_walk_1.0.gif" alt="Kicked at 2 m/s while walking at 1 m/s" width="270">
  <img src="../results/stage1/long_s2_arms_walk.gif" alt="Walking while the arms move through their trained range" width="270">
</p>
<p align="center"><em>The stage 1 controller, trained in Isaac Lab and run unchanged in plain MuJoCo on
MuJoCo Menagerie's G1 model, which it never trained on: walking while turning, turning in place,
kicked at 2 m/s while walking at 1 m/s, and walking while the arms sweep their trained range.
Training seed 2, recording seed 0, the first take, on the fixed bench (D-040).</em></p>

**Stage 1, the controller**

| **1** | **3** | **2.5 m/s** | **3.2 h** |
|:---:|:---:|:---:|:---:|
| fall in 66,000 MuJoCo test episodes without kicks, with low friction, 1 kg in each hand, extra delay and sensor noise included | simulators the same policy runs in without retraining: Isaac Lab (Newton), Isaac Sim (PhysX) and MuJoCo | the largest kick survived at least 95% of the time on every training seed (98.6%-99.4% of kicks) | of training for one seed on one L40S GPU, 4096 robots in parallel (seed 3: teacher 2.5 h, student 0.7 h) |

**Stage 3, the task and the demonstrations**

| **94.8%** | **17.6 h** | **96.4% vs 92.8%** | **5,482** |
|:---:|:---:|:---:|:---:|
| of 384 unused test layouts solved by the scripted expert through our controller (95% CI 92.1-96.6%) | of demonstrations in training set v2: 2,000 episodes, 3.2 million head-camera frames at 50 fps, plus 241 episodes for validation | the expert's success through NVIDIA's controller and ours on the same 1,088 layouts; the gap is objects pushed while our robot withdraws its arm | episodes read back through GR00T N1.6's own data loader, one video frame per row, spot-checked against an independent decode |

**Stage 4, GR00T N1.6 on top**

| **69.5%** | **0 → 156 of 256** | **0** | **173 vs 65 of 256** |
|:---:|:---:|:---:|:---:|
| of the same 384 test layouts solved by a fine-tuned GR00T N1.6 driving our controller from the head camera and the instruction (95% CI 64.8-73.9%; one training run) | validation layouts solved at the same checkpoint after one change: arm targets predicted as absolute angles, not as changes from the measured ones | falls in the 640 validation and test episodes of the chosen checkpoint | validation layouts solved by GR00T through our controller and through NVIDIA's, each model trained the same way on demonstrations through its own controller; with the controllers swapped, each solves 0 |

> **Status: stages 1, 3 and 4 of 5 are done.** Stage 1, the whole-body controller: a student policy
> that sees only what a real G1 measures walks, turns, crouches, leans and keeps its balance
> while its arms move, under randomized physics and kicks. Stage 3, the task and the data: a
> scripted expert walks the robot to a table and puts the named object in the named bin through
> that controller on 94.8% of unused test layouts (the target was 95%), and 2,000 of its
> episodes, rendered from the head camera, load in GR00T's own data loader (and LeRobot's, checked
> on samples). All transfer here is sim-to-sim;
> nothing has run on hardware. Stage 4, the VLA on top: GR00T N1.6, fine-tuned on 1,000 of those
> episodes, drives the controller from the head camera and solves 267 of 384 unused test
> layouts (69.5%, 95% CI 64.8-73.9%; one training run). Training on all 2,000 episodes showed
> no gain, and the same model through NVIDIA's controller solves none of 256 validation
> layouts: it had learned our controller's posture as part of its cue to reach. A second
> GR00T, trained the same way on demonstrations through NVIDIA's controller, solves 65 of 256
> through NVIDIA's and none through ours; on the 32 layouts examined its failures are in the
> walk up to the table, and after the expert's walk-up it solves 30 of them. Stage 5, the
> failure study: a second training run of each model gives the same gap (67-70% against 25-33% of
> the 256 validation layouts), and replacing the approach to the table reverses it. Under the
> scripted expert, domain randomization raises task success on all three training seeds with a 50 ms
> delay and on a slippery floor; elsewhere the seeds disagree. After stage 5, clips that teach GR00T to
> correct a bad stop raised it from 68.3% to 76.3% of 232 new test layouts, over two training seeds
> ([the walk fix](../results/walk_fix/README.md)). π0.5, a second VLA, is optional
> ([roadmap](#roadmap)).

**Contents:** [Highlights](#highlights) · [The project](#the-project) ·
[How it works](#how-it-works) · [Results](#results) ·
[What went wrong](#what-went-wrong-on-the-way-and-the-fixes) · [Reproduce](#reproduce) ·
[Limitations](#limitations) · [Roadmap](#roadmap) · [Related work](#related-work)

## Highlights

- **Whole-body control from proprioception alone.** The exported student sees what a real G1
  measures: the IMU and the joint encoders over the last 0.5 s, with sensor noise, and no base
  velocity. It follows walking, turning, pelvis-height and torso commands while its arms move
  through their trained range (beside and in front of the body) and its hands through their
  full range, with up to 1 kg in each hand.
- **Runs unchanged in two other simulators.** Trained on Isaac Lab's Newton physics, it is
  exported to ONNX and run as-is in plain MuJoCo, on MuJoCo Menagerie's independently built G1
  model as well as its training model, and in Isaac Sim's PhysX engine. Without kicks it fell
  once in 66,000 MuJoCo test episodes and never in Isaac Lab or PhysX; walking errors agree to
  within 0.03 m/s.
- **Robustness that is measured, not assumed.** Six domain-randomization groups and a curriculum.
  An ablation switches each one off in turn, on three training seeds, and measures what it buys:
  without kicks in training, 95% of episodes with 1 m/s kicks end in a fall; without any
  randomization, sensor noise alone floors the robot in 31% of episodes. In the whole task, under
  the scripted expert, the final recipe solves 191-211 of 256 layouts with a 50 ms delay and
  236-238 on a slippery floor; trained without randomization, none and 109-160 (D-078).
- **A pick-and-place task with data a VLA can train on** ([stage 3](../results/stage3/README.md)).
  A scripted expert, sending only the commands a VLA will send, succeeds on 364 of 384 unused
  test layouts (94.8%, 95% CI 92.1-96.6%). 2,000 of its episodes (and 241 for validation) are
  rendered from the head camera with randomized floors, tables, walls, light and camera mount,
  exported for GR00T N1.6 at 25 and 50 frames per second, with LeRobot v3.0 copies of all but
  the 2,000 at 50 fps. GR00T's loader checked every episode, apart from a 12-episode sample of
  the 2,000 at 50 fps; LeRobot's checked 12-episode samples. Under the same commands NVIDIA's
  controller lets the expert succeed
  more often (96.4% against 92.8% on the same 1,088 layouts): nearly all of the gap is objects
  pushed aside while our controller's robot withdraws its arm, a first look at stage 5's question.
- **A VLA drives it, after one diagnosed failure** ([stage 4](../results/stage4/README.md)).
  GR00T N1.6, fine-tuned on 1,000 demonstrations, first solved 1 of 256 validation layouts:
  its built-in G1 setup predicts the arms as changes from their measured angles, and the small
  errors add up from call to call until the robot stands at the table with its arms adrift
  (D-054). Retrained with absolute arm targets and nothing else changed, it solves 173 of 256
  validation layouts and 267 of 384 unused test layouts (69.5%, 95% CI 64.8-73.9%), without a
  fall. This is one training run; the scripted expert, run again under the same judge, solves
  94.0% of the same test layouts.
- **The VLA is fitted to the controller it learned with.** Through NVIDIA's controller, under
  the same commands, the same GR00T solves 0 of 256 validation layouts: it walks to the table
  and never reaches. The cause is not the picture but the readings of joints the controller
  sets, the legs' most, which differ by at most 0.06-0.16 rad (D-059). A GR00T retrained
  without the leg and waist readings solves 13 and 37 of 256 through NVIDIA's controller, and
  only 118-121 through ours, against 173 (D-060, one training run): the readings were a real
  cue, and hiding them is not a fix.
- **Each controller with its own VLA: 173 against 65 of 256.** A second GR00T, trained the
  same way on the expert's demonstrations through NVIDIA's controller, solves none of 256
  through ours and 64-65 through NVIDIA's, where the first solves 173 through ours (124
  layouts against 16, p = 7e-22). The scripted expert does slightly better through NVIDIA's
  controller, so a controller's worth under an expert does not carry over to a learned policy
  (D-061). A second training run of each recipe gives the same gap: 67-70% through ours
  against 25-33% through NVIDIA's, each model run twice over the 256 layouts (D-068).
- **The difference is traced to one phase.** The second GR00T stands at the right distance
  from the table but often 10-20 cm to one side, and then its hand comes down on a
  neighbouring object. With the expert's recorded commands for the walk-up and the model for
  everything after, it solves 30 of 32 layouts (alone: 10 and 15); the first GR00T through
  our controller solves 28 of 32 under the same test, and no difference between the two is
  shown. Reach, grasp, carry and placement work through both controllers; what differs is how
  exactly each VLA walks up (D-062, 32 layouts). On all 256 layouts and both training runs of
  each recipe, the models trained through our controller stand within 6 cm of the expert's
  spot in 80% of their episodes and those trained through NVIDIA's in 27%; from 10 cm or more
  off, 1 of 556 episodes is solved (D-068). The hand-over at full size agrees: after the
  expert's walk-up the models trained through NVIDIA's controller solve 92-96% of the 256
  layouts and those trained through ours 85-88% (D-069). Of the failed episodes 71% through
  ours and 91% through NVIDIA's went wrong first in that walk; no robot fell, and the
  controllers leave the expert's range about as often in solved episodes (D-070).
- **Fixing that phase raises success.** 1,000 short clips of the expert correcting GR00T's typical wrong
  stops, added to the same demonstrations, take GR00T from 68.3% to 76.3% of 232 unused test layouts: 8.0
  points more (95% interval 4.2 to 11.7), with 5.2 and 10.8 points for the two training seeds (D-090).
  Stops in the wrong place fell from 211 to 66 of 928 episodes; 199 of the 220 failures left come after
  an arm is raised (D-091). More data of any kind is not ruled out as part of the cause (D-086).
- **Evaluated like a study, not a demo.** Three training seeds per controller configuration
  (the VLA runs of stage 4 are one seed each), development
  seeds for choices and frozen test seeds reported in full for every candidate recipe (one
  problem first seen there led to D-024), 95% Wilson intervals, and result files stamped with
  their commit, code hash, package versions and GPU. 95 decisions are logged with what each one
  cost.
- **Debugged in the open.** Four problems were found and fixed on the way (slow walking, falls at
  full arm ranges, too short a history, lost turning), each traced to its cause with an
  experiment; one fix that did not work is kept as a negative result. An audit of the MuJoCo test
  bench then found eight faults, among them the feet of one robot model standing on the wrong
  friction and IMU readings one 2.5 ms physics step old; every published bench number was rerun
  after the fixes (D-039, D-040), and turning in place, which one seed had met, now misses on all
  three.
- **Built for a cluster.** The same commit trains on a workstation (RTX 4070) and on a Slurm
  cluster (L40S) through an Apptainer container, with jobs that restart from checkpoints.

## The project

A simulated Unitree G1 walks to a table, picks up the named object and puts it in the named bin,
from a language instruction. Two layers share the work:

- **High level, stages 3-5: a vision-language-action model.** GR00T N1.6, with π0.5 as a second
  model, reads the head camera and the instruction and outputs base velocity, pelvis height,
  torso orientation and arm and hand targets.
- **Low level, stage 1: this whole-body controller.** It turns those commands into leg and waist
  joint targets and keeps the robot balanced.

**Research question.** When the robot fails, which layer is at fault: did the VLA choose wrong,
or did the controller slip, fall or miss the grasp? And does a more robust controller raise
whole-task success? The controller uses the command interface of NVIDIA's Decoupled WBC, the
controller GR00T is paired with on the G1, so NVIDIA's controller can be swapped in under the
same VLA as a baseline. Stage 4 found that this swap alone does not compare the controllers: a
VLA trained on demonstrations through one controller fails through the other, in both
directions (D-059 to D-061), so the comparison pairs each controller with a VLA trained
through it. The first such pair solves 173 of 256 validation layouts on our controller and 65
on NVIDIA's, and a second training run of each gives the same gap (67-70% against 25-33%,
D-068). The difference is in how exactly each VLA walks up to the table: after the expert's
walk-up both do the reach and the carry (92-96% solved through NVIDIA's, 85-88% through ours,
D-069), and by themselves the models trained through NVIDIA's controller stand in the wrong
place three times in four (D-068).

**Stack:** Isaac Lab 3.0 on the Newton physics engine (NVIDIA Warp) · rsl_rl (PPO and
distillation) · PyTorch · ONNX Runtime · MuJoCo 3.12 · Isaac Sim 6.2 (PhysX) · Slurm and
Apptainer · Python 3.12, uv, pytest

## How it works

```mermaid
flowchart LR
    subgraph train["Training: Isaac Lab, 4096 robots on one GPU"]
        C["Curriculum and 6 domain-<br/>randomization groups"] --> T["Teacher (PPO)<br/>privileged state: base velocity,<br/>friction, masses, contacts"]
        T -- "DAgger-style<br/>distillation" --> S["Student<br/>IMU and joint encoders,<br/>last 0.5 s"]
    end
    S -- "ONNX" --> M["MuJoCo<br/>2 robot models,<br/>7 test conditions"]
    S -- "same task" --> P["Isaac Sim<br/>PhysX"]
    subgraph run["At run time (stages 3-5)"]
        V["VLA<br/>GR00T N1.6 / π0.5"] -- "velocity, pelvis height,<br/>torso, arm targets" --> W["Student<br/>50 Hz"]
        W -- "15 leg and waist<br/>joint targets" --> G["Unitree G1"]
        G -- "IMU, joint<br/>encoders" --> W
    end
```

1. **Commands a VLA can send.** Base velocity (forward -0.5 to 1.0 m/s, sideways ±0.5 m/s, yaw
   rate ±1.0 rad/s), pelvis height 0.50-0.78 m and torso roll, pitch and yaw, as in NVIDIA's
   Decoupled WBC. The policy drives the 12 leg and 3 waist joints at 50 Hz; the arms and hands
   follow their own joint targets, and the legs learn to keep balance whatever the arms do
   within their trained range.
2. **A human-like gait.** A gait clock and Unitree's G1 rewards turn the first policy's fast
   shuffle into a walk of about 2.5 steps per second. Each reward term's weight, source and
   reason are in the [design](STAGE1_DESIGN.md#5-gait-how-the-robot-is-told-to-walk-like-a-person).
3. **A curriculum.** Pelvis-height and torso ranges, arm motion and kick size grow as the robot
   copes (the velocity ranges are full from the start); the teacher then trains 7000 more
   iterations at the full ranges (D-028).
4. **Domain randomization in six groups:** friction, link masses and centre of mass, PD gains and
   joint armature, action delay, sensor noise, and kicks. Each can be switched off on its own for
   the ablation.
5. **Teacher and student.** The teacher learns with PPO from privileged state that a real robot
   cannot measure. The student, which sees only proprioception, is distilled from it
   DAgger-style: it acts, and the teacher labels what it should have done.
6. **Checks outside the training simulator.** The exported student runs in a MuJoCo bench under
   seven conditions on two robot models, and in Isaac Sim's PhysX, on seeds frozen in advance.

## Results

Stage 1's numbers are for the three trained students (training seeds 1-3) of the final recipe,
unless marked; full tables, raw data and the path that led here:
[results/stage1](../results/stage1/README.md). Stage 3's, for the task, the expert and the
demonstrations, close this section ([the task and its demonstrations](#the-task-and-its-demonstrations-stage-3)).

### Following commands

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/tracking-dark.png">
  <img src="../results/figures/tracking-light.png" alt="Asked and reached forward speed, sideways speed, turn rate and pelvis height over a 28 s sequence of commands, with the footfall pattern" width="760">
</picture>
</p>

The design's finish line, on the frozen MuJoCo test seeds (1000-1199, 4400 episodes per seed:
11 commands × 200 starts × 2 robot models); each cell is Menagerie / Newton model:

| Measure | Target | Seed 1 | Seed 2 | Seed 3 | Met |
|---|---|---|---|---|---|
| Falls, all commands | upper 95% bound below 5% | 0/4400 | 0/4400 | 0/4400 | yes: 0 of 13,200 (0.00%-0.03%) |
| Speed error, walking 1 m/s | at most 0.15 m/s | 0.10 / 0.10 | 0.09 / 0.09 | 0.05 / 0.04 | yes |
| Speed error, walking 0.5 m/s | at most 0.15 m/s | 0.05 / 0.04 | 0.05 / 0.04 | 0.03 / 0.04 | yes |
| Speed error, sideways 0.3 m/s | at most 0.15 m/s | 0.08 / 0.08 | 0.09 / 0.10 | 0.07 / 0.07 | yes |
| Turn-rate error, 0.8 rad/s in place | at most 0.2 rad/s | 0.21 / 0.19 | 0.29 / 0.26 | 0.24 / 0.22 | no (D-029, D-040) |
| Step rate at 1 m/s | 1.5-3 steps/s | 2.4 / 2.4 | 2.5 / 2.5 | 2.4 / 2.5 | yes |
| Step length at 1 m/s | at least 30 cm | 38 / 38 cm | 37 / 37 cm | 40 / 40 cm | yes |
| Foot lift at 1 m/s (the ankle's rise) | at least 5 cm | 7.1 / 7.1 cm | 7.3 / 7.5 cm | 6.8 / 6.8 cm | yes |
| Slip at the sole, 1 m/s | at most 0.1 m/s | 0.03 / 0.01 | 0.07 / 0.02 | 0.03 / 0.01 | yes |
| Arm joint error, arms moving while walking | report | 0.039 / 0.033 rad | 0.039 / 0.033 rad | 0.039 / 0.033 rad | - |

Every target is met on every seed except turning in place, which every seed misses by
0.01-0.09 rad/s (seed 1 meets it on Newton's model only); it is accepted as a known limit
(D-029). Seed 1 met it on both models before the bench fixes of D-040.

### Robustness

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/falls-dark.png">
  <img src="../results/figures/falls-light.png" alt="Falls under each test condition with 95% intervals, three generations of students" width="720">
</picture>
</p>

Falls on the MuJoCo test seeds, per training seed 1 / 2 / 3 and pooled (13,200 episodes per
condition) with 95% Wilson intervals, against the two earlier recipes:

| Condition | Warm-up students (D-021) | B2 students (D-022) | Stage 1 controller (D-028) |
|---|---|---|---|
| nominal | 0 / 10 / 2 (0.05%-0.16%) | 49 / 4 / 1 (0.31%-0.53%) | **0 / 0 / 0 (0.00%-0.03%)** |
| floor friction 0.4 | 2 / 15 / 5 (0.11%-0.25%) | 30 / 3 / 0 (0.18%-0.35%) | **0 / 0 / 0 (0.00%-0.03%)** |
| 1 kg in each hand | 4 / 11 / 5 (0.10%-0.23%) | 55 / 16 / 8 (0.48%-0.75%) | **0 / 0 / 0 (0.00%-0.03%)** |
| 20 ms extra delay | 0 / 9 / 1 (0.04%-0.14%) | 22 / 3 / 2 (0.14%-0.30%) | **0 / 0 / 0 (0.00%-0.03%)** |
| sensor noise | 0 / 4 / 2 (0.02%-0.10%) | 9 / 1 / 0 (0.04%-0.14%) | **1 / 0 / 0 (0.00%-0.04%)** |
| 1 m/s kicks every 4 s | 90 / 146 / 85 (2.18%-2.71%) | 71 / 96 / 77 (1.63%-2.09%) | **8 / 10 / 3 (0.10%-0.24%)** |
| 2 m/s kicks every 4 s | 254 / 317 / 235 (5.71%-6.53%) | 248 / 331 / 159 (5.21%-6.00%) | **14 / 14 / 10 (0.21%-0.39%)** |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/kicks-dark.png">
  <img src="../results/figures/kicks-light.png" alt="Share of kicks survived against kick speed, B2 students against the stage 1 controller" width="640">
</picture>
</p>

The largest kick survived at least 95% of the time is 2.5 m/s on every seed (98.6%-99.4% of
kicks survived at 2.5 m/s, 87%-95% at 3 m/s); the B2 students' was 2.0 m/s (91%-94% at 2.5).
Episodes with kicks run 23 s, so the last kick, at 19 s, is watched for 4 s like the others.
One weakness: walking at 0.5 m/s on Menagerie's model, seed 1 trips over gentle 0.5 m/s kicks
in 10 of 200 episodes, though never over 1 m/s kicks there. Before the bench fixes it was 30;
the corrected floor friction accounts for about two thirds of that drop, and the cause of the
remaining 10 is not known.

### One policy, three simulators

Four setups: Isaac Lab on Newton (training), Isaac Sim on PhysX, and MuJoCo with two robot
models (Menagerie's G1 and the training model).

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/engines-dark.png">
  <img src="../results/figures/engines-light.png" alt="Speed and turn-rate errors on Isaac Lab Newton, Isaac Sim PhysX and two MuJoCo robot models" width="820">
</picture>
</p>

| Falls, 550 robots per training seed (seeds 1 / 2 / 3, pooled 95% interval) | Isaac Lab, Newton (training) | Isaac Sim, PhysX |
|---|---|---|
| nominal robot | 0 / 0 / 0 | 0 / 0 / 0 |
| 1 m/s kicks | 0 / 0 / 0 (0.0%-0.2%) | 2 / 0 / 3 (0.1%-0.7%) |
| 2 m/s kicks | 1 / 1 / 5 (0.2%-0.9%) | 27 / 39 / 22 (4.3%-6.5%) |

Newton's solver is MuJoCo-Warp, so MuJoCo is the nearer transfer (its harder part is the
independently built Menagerie model); PhysX, with its own contact model and solver, is the
harder one. Walking transfers to PhysX with little loss (speed errors within 0.03 m/s of
Newton's). Hard kicks transfer less well: 5% of episodes with 2 m/s kicks end in a fall on
PhysX against 0.4% on Newton, though that is a third of the previous students' rate on PhysX
(16%). Kick episodes run 23 s on every engine.

### What each part of training buys

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/ablation-dark.png">
  <img src="../results/figures/ablation-light.png" alt="Heatmap of falls under five test conditions with each part of training switched off" width="680">
</picture>
</p>

Each row is the step 4 recipe (before the fixes below) trained without one part, three seeds
each. Seen on every seed:

- **Kicks in training are what keep it up when kicked:** without them 95% of episodes with
  1 m/s kicks end in a fall, against 2.4%.
- **Randomization costs precision.** Without any, sensor noise floors the robot in 31% of
  episodes, but it walks more precisely (speed error at 1 m/s 0.10-0.14 m/s against 0.16-0.22).
- **Without friction randomization, falls to kicks rise 2.6-2.9 times** (pooled). Without the
  curriculum, or without the teacher (PPO alone), the turning error about doubles.
- **Two surprises.** The student trained without a teacher fell least of all to 1 m/s kicks
  (3 / 4 / 8 falls against 90 / 146 / 85 for the full recipe), though not to 2 m/s kicks (164 /
  214 / 493 against 254 / 317 / 235: fewer on two seeds, twice as many on the third). The one
  trained without sensor noise fell less to kicks of both sizes (1 m/s: 31 / 53 / 29; 2 m/s:
  84 / 258 / 116) and more to sensor noise, though still rarely (48 against 6 of 13,200). So
  noise randomization seems to cost some push recovery; neither cause was tested.

### The task and its demonstrations (stage 3)

<p align="center">
  <img src="../results/stage3/media/pick_and_place.gif" alt="Left: the G1 walks to a table, picks up the red can and puts it in the purple bin. Right: the head camera's view of the same episode" width="800">
</p>
<p align="center"><em>"Pick up the red can and drop it in the purple bin": the stage 3 scripted expert
drives the G1 through the stage 1 controller (left), and the head camera records what a VLA will
learn from (right). Validation layout 40,003, 2x speed.</em></p>

<p align="center">
  <img src="../results/stage3/media/herd.gif" alt="64 G1 robots, each at its own table, picking up objects and putting them in bins at the same time" width="720">
</p>
<p align="center"><em>64 robots run the task at once, each on its own layout (training layouts
10,000-10,063, 2x speed), as when the demonstrations are recorded; one camera sees them all.</em></p>

A table, three of five round objects, two bins and a seeded layout; the robot starts 1.5-3 m
away. The scripted expert reads the true state and sends only what a VLA will send: base
velocity, pelvis height, torso lean and arm and hand joint targets, through the stage 1
controller. It solves 364 of 384 unused test layouts (94.8%, 95% CI 92.1-96.6%); 16 of its 20
failures are another object pushed more than 2 cm, none a fall. Its first 1,000 successes in
seed order form the training set (2,000 in v2, 241 more for validation), each replayed through
the physics to check that it belongs to its commands, then rendered from the head camera with
its own randomized look:

<p align="center">
  <img src="../results/stage3/render/head_camera_lift.jpg" alt="Twelve head-camera views, each with a different floor, table, wall, light and camera mount, half a second into the lift" width="760">
</p>
<p align="center"><em>The head camera half a second into the lift, in 12 training episodes: floor,
table and wall colours and patterns, the sun's height and direction, the light and the camera's
mount all vary with the episode's seed; object and bin colours stay fixed, since the
instructions name them.</em></p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/stage3-dark.png">
  <img src="../results/figures/stage3-light.png" alt="Left: failures on the same 1,088 layouts with our controller and NVIDIA's; pushes while the arm withdraws are 4.1% against 0.4%, other failures 3.0% against 3.2%. Right: the expert's commands replayed open loop succeed 71.0% and 96.7% at 50 Hz, 49.8% and 71.8% when each is held for two steps" width="820">
</picture>
</p>

- **Our controller against NVIDIA's.** Under the same commands, the expert succeeds more often
  through NVIDIA's Decoupled WBC (96.4% against 92.8%, paired p = 3.5e-5). Nearly all of the
  gap is other objects pushed while our robot withdraws its arm from the bin (left). Stage 5
  found why: the expert's withdrawal makes the arm flip over, and our robot stands turned so that
  the hand is still over the table when it does
  ([D-076](DECISIONS.md#d-076-why-our-robots-arm-pushes-other-objects-as-it-withdraws-2026-12-24)).
- **The command rate matters.** Replaying the expert's commands open loop, holding each for
  two control steps (a 25 Hz stream) costs 21-25 points with either controller (right), so the
  datasets also come at 50 frames per second, the rate of NVIDIA's own G1 data.
- **Checked from end to end.** GR00T N1.6's own loader reads every episode of each export (v2
  at 50 fps: a 12-episode sample), its frames spot-checked against an independent decode;
  LeRobot's reads samples; every row is recomputed from its recording. A review before the merge reran two benches and corrected several statements
  (D-051). Details: [results/stage3](../results/stage3/README.md).

### GR00T N1.6 on top (stage 4)

GR00T N1.6 fine-tuned on training set v1 (1,000 episodes at 50 fps; 20,000 steps at batch 64 on
one L40S) reads the head camera, the joint state and the instruction, and sends the commands
the expert sent. Closed loop through the stage 1 controller, judged like the expert (D-052):

| Model | Layouts | Success | 95% CI |
|---|---|---:|---|
| run 1: GR00T's built-in G1 setup (relative arm targets) | validation, 256 | 0 | 0.0-1.5% |
| run 2: absolute arm targets, checkpoint 18,000 | validation, 256 | 156 (60.9%) | 54.8-66.7% |
| run 2, checkpoint 20,000 | validation, 256 | 173 (67.6%) | 61.6-73.0% |
| **run 2, checkpoint 20,000** | **test, 384, run once** | **267 (69.5%)** | **64.8-73.9%** |
| the scripted expert, run again under the same judge (D-057) | test, 384 | 361 (94.0%) | 91.2-96.0% |
| run 3: run 2 on 2,000 episodes, checkpoints 18,000 / 20,000 (D-058) | validation, 256 | 175 / 164 (68.4% / 64.1%) | 62.4-73.7% / 58.0-69.7% |
| run 2, checkpoint 20,000, through NVIDIA's controller (D-059) | validation, 256 | 0 | 0.0-1.5% |
| run 4: no leg and waist readings, checkpoints 18,000 / 20,000 (D-060) | validation, 256 | 121 / 118 (47.3% / 46.1%) | 41.2-53.4% / 40.1-52.2% |
| run 4 through NVIDIA's controller | validation, 256 | 13 / 37 (5.1% / 14.5%) | 3.0-8.5% / 10.7-19.3% |
| run 5: run 2's recipe on demonstrations through NVIDIA's controller, tested through NVIDIA's, checkpoints 18,000 / 20,000 (D-061) | validation, 256 | 64 / 65 (25.0% / 25.4%) | 20.1-30.6% / 20.4-31.1% |
| run 5 through our controller | validation, 256 | 0 / 0 | 0.0-1.5% |
| run 5 through NVIDIA's controller, the expert's walk-up then the model (D-062) | validation, the first 32, on the workstation | 30 (93.8%) | 79.9-98.3% |
| run 2 through ours, the same test | validation, the first 32, on the workstation | 28 (87.5%) | 71.9-95.0% |

- **Run 1's failure was drift, not perception.** The robot walked to the table and stood there:
  each arm prediction started from the measured angles, was off by about 0.02 rad the same way,
  and the errors added up to 1-1.8 rad in 30 s. An open-loop test cannot show this (D-054).
- **What is left of the gap to the expert.** Of the 117 test failures, 48 moved another object
  more than 2 cm, 32 ran out of time, 18 pushed the target away before grasping it, 13 missed
  the grasp, 5 dropped the object and 1 chose the wrong bin. None fell. Which of these are the
  VLA's and which the controller's is stage 5's question.
- **Layout by layout against the expert.** The expert solves 110 test layouts that GR00T does
  not, and GR00T 16 that the expert does not. GR00T does not fail where the expert fails: it
  solves 69.5% of the layouts the expert solves and 16 of the 23 it does not (D-057).
- **Twice the demonstrations, no gain shown.** Run 3 trains on all 2,000 episodes for the
  same 20,000 steps. Layout by layout its better checkpoint and run 2's chosen one each solve
  about 40 layouts the other does not (43 against 41, p = 0.91), and its two checkpoints
  differ as much as the two runs do. Run 2 stays the model; run 3 was not run on the test
  layouts (D-058).
- **Under NVIDIA's controller the same model never reaches.** It walks to the table and
  stands there (246 of 256 episodes run out of time). Asked again with mixed inputs, the model
  raises its arm when given NVIDIA's picture with our controller's joint readings (42 of 48
  samples) and never with our picture and NVIDIA's readings (0 of 48). The leg joints, which
  the controller sets, differ by at most 0.06-0.16 rad (D-059).
- **Hiding those readings helps there and hurts here.** Run 4 reads only its arm and hand
  joints. Through NVIDIA's controller it solves 13 and 37 layouts where run 2 solves none;
  through ours it loses 89 layouts that run 2 solves and gains 34 (p = 7e-7), with three to
  four times as many episodes out of time. So the swap under one VLA measures how well the
  VLA fits the controller, not the controller; a fair comparison needs a VLA trained on
  NVIDIA's demonstrations too (D-060).
- **Each controller with its own GR00T.** Run 5 is run 2's recipe on the 1,000 demonstrations
  the expert recorded through NVIDIA's controller. Through ours it solves none of 256 layouts;
  through NVIDIA's, 64 and 65, against 173 for run 2 through ours (124 layouts against 16,
  p = 7e-22). It mostly fails by pushing another object early in the episode (107 and 100
  episodes, against 40 and 31). The expert itself does slightly better through NVIDIA's
  controller (96.4% against 92.8%), so the order under a learned policy is not the order under
  the expert (D-061).
- **Run 5 fails in its walk up to the table.** Recorded step by step on 32 layouts, it stops
  at the right distance but often 10-20 cm to one side: within 6 cm of the expert's spot it
  solves 18 of 20 episodes, farther off 7 of 41 (two runs of the same 32 layouts). With the
  expert's recorded commands for the walk-up and run 5 for the rest it solves 30 of 32
  (alone: 10 and 15), and run 2 through ours 28 of 32 (alone: 22). The evaluation loop is
  ruled out and no batch effect is shown; the hand is not separated from the stance; why
  run 5's walk-up is less exact is not known (D-062, corrected in D-063); a second fine-tune
  of the same recipe walks up as inexactly (D-068). Snapping GR00T's weak velocity commands
  to the expert's all-or-nothing ones changes neither model's stance nor its success (D-064).
- **One training run per setup.** One seed each; run 2's two late checkpoints are not shown
  to differ (p = 0.10), and the choice between them was made on validation before the test
  layouts were run. Details: [results/stage4](../results/stage4/README.md) (D-055 to D-065).

## What went wrong on the way, and the fixes

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/training-dark.png">
  <img src="../results/figures/training-light.png" alt="Curriculum level and turn-rate error over 10000 teacher iterations, three seeds" width="720">
</picture>
</p>

Each fix is a decision in [docs/DECISIONS.md](DECISIONS.md), with what it cost:

| Problem | Cause found | Fix | Result |
|---|---|---|---|
| Students walked at 86% of the commanded speed | the speed reward still paid 92% at 0.14 m/s off | a second, narrower speed reward (D-022) | speed error at 1 m/s 0.19 → 0.10 m/s (test seeds, mean of three) |
| Falls with the arms moving over their full trained range | the curriculum stopped at 70-80% of the ranges | train the teachers on to the full ranges (D-024) | teachers fell in 3 of 9900 Isaac Lab episodes |
| Students of those teachers walked slower | 0.12 s of history was too short | 0.5 s of history (D-026) | seed 1 walks at 1.00 m/s asked 1.0, against 0.71 (Isaac Lab; one seed compared) |
| Turning in place dropped to 0.31-0.47 rad/s for 0.8 | the teachers were undertrained at the full ranges (figure above) | train them 7 times longer there (D-028) | 0.57-0.70 rad/s in Isaac Lab (0.56-0.72 in MuJoCo), and 1 fall in 66,000 MuJoCo test episodes without kicks |
| Tried and dropped: a narrow turning reward | it helped one seed and hurt two | stays off (D-027) | a negative result, kept |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../results/figures/turning-dark.png">
  <img src="../results/figures/turning-light.png" alt="Turn rate reached against turn rate asked in place, before and after the longer teacher training" width="640">
</picture>
</p>

## Reproduce

Linux x86_64, an NVIDIA GPU with driver 580.65.06 or newer (CUDA 13), Python 3.12 and
[uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ApurvK032/pi-wbc.git && cd pi-wbc
uv sync                     # Isaac Lab 3.0 on Newton and the dev tools; about 3.8 GB
scripts/fetch_menagerie.sh  # MuJoCo Menagerie's G1 model, pinned
uv run pytest
```

| Step | Command | Time |
|---|---|---|
| Teacher (3000 iterations) and a first student, one seed | `OVERRIDES="env.rewards.track_lin_vel_xy_fine.weight=0.5" scripts/teacher_student_local.sh 3000 1000 results/mine b2 1` | about 1.5 h on an RTX 4070 |
| That teacher 7000 more iterations at the full ranges, then the final student | `CONTINUE_FROM="logs/rsl_rl/pi_wbc_g1_teacher/pc-b2-teacher-s{seed}-3000it/model_2999.pt" OVERRIDES="env.rewards.track_lin_vel_xy_fine.weight=0.5 env.observations.policy.history_length=25" scripts/teacher_student_local.sh 7000 3000 results/mine final 1` | about 4 h on an RTX 4070 (estimated) |
| The same on a Slurm cluster | `msi/jobs/teacher_student.sbatch` ([docs/MSI.md](MSI.md)) | 3.2 h for seed 3 on an L40S |
| Frozen MuJoCo test seeds | `scripts/test_seeds.sh final-s1 logs/rsl_rl/pi_wbc_g1_student/pc-final-student-ramp-s1-3000it/exported results/mine` | about 1.5 h on 7 CPU threads |
| Isaac Sim PhysX check | `scripts/isaacsim_env.sh`, then `pi-wbc-isaac-eval ... physics=isaacsim_physx` | about 10 min per seed |
| Tables and figures | `uv run python scripts/figures.py` | seconds |

`{seed}` stands for the seed. For lint and unit tests only (no GPU, small download):
`uv sync --no-group sim`.

Stage 3, from recording to the formats a VLA trains on (each step's options in the script's
docstring; times on the RTX 4070):

| Step | Command | Time |
|---|---|---|
| Record the expert (1,088 episodes) | `uv run python scripts/expert_rollout.py --num-envs 64 --first-seed 10000 --episodes 1088 --record logs/dataset/train-v1 --out logs/expert/train-v1.json --viz none` | about 40 min |
| Replay check | `uv run python scripts/replay_check.py --episodes logs/dataset/train-v1 --num-envs 64 --out logs/replay/train-v1.json --viz none` | about 20 min |
| Choose the episodes (D-042) | `uv run python scripts/build_dataset_manifest.py --name v1 --run logs/expert/train-v1.json logs/replay/train-v1.json logs/dataset/train-v1 --count 1000 --out manifest.json` | seconds |
| Render the head camera | `uv run python scripts/render_episodes.py --episodes logs/dataset/train-v1 --seeds manifest.json --out logs/render/train-v1 --viz none` (`--fps 50` for D-048) | about 20 min (about 65 at 50 fps) |
| Export for GR00T | `uv run python scripts/export_dataset.py --recordings logs/dataset/train-v1 --render logs/render/train-v1 --seeds manifest.json --out logs/export/train-v1` | about 1 min |
| Check with GR00T's and LeRobot's loaders | `scripts/check_groot_dataset.py`, `scripts/check_lerobot_dataset.py` (in their own environments) | minutes |
| Front-page clips | `uv run python scripts/expert_rollout.py --seed-list 40003 --num-envs 1 --cam hero --gif hero.gif --record rec --out run.json --viz none`, then `render_episodes.py --episodes rec`; GR00T's clip, with its policy server running: `uv run python scripts/vla_eval.py --policy groot --fps 50 --execute 15 --num-envs 1 --seeds 40001 --hero-gif clips --out run.json --viz none`; the herd: `--first-seed 10000 --episodes 64 --num-envs 64 --herd --gif herd.gif` | a few minutes each |
| Check everything from disk | `uv run python scripts/verify_files.py --recordings ... --render ... --export ...` | seconds |

## Repository layout

| Path | What |
|---|---|
| [`src/pi_wbc/tasks/`](../src/pi_wbc/tasks/) | Isaac Lab tasks: gait, whole body, randomization, teacher and student; ONNX export |
| [`src/pi_wbc/sim2sim/`](../src/pi_wbc/sim2sim/) | the MuJoCo bench: robot models, observation history, test conditions, gait metrics, GIFs |
| [`src/pi_wbc/isaac_eval.py`](../src/pi_wbc/isaac_eval.py) | the same tests in Isaac Lab, on Newton or PhysX |
| [`src/pi_wbc/stage3/`](../src/pi_wbc/stage3/) | the pick-and-place task's layouts, scripted expert, recorder, rendering looks, export, NVIDIA's controller as a low level |
| [`configs/groot/`](../configs/groot/) | GR00T data configs for stage 4 |
| [`scripts/`](../scripts/) | training and test runs, the ablation queue, figures and tables |
| [`msi/`](../msi/) | Apptainer container and Slurm jobs ([docs/MSI.md](MSI.md)) |
| [`results/`](../results/) | every result in the write-ups, stamped with the commit, package versions and GPU |
| [`docs/`](.) | [project plan](PROJECT_PLAN.md), [stage 1 design](STAGE1_DESIGN.md), [stage 3 design](STAGE3_DESIGN.md), [stage 4 design](STAGE4_DESIGN.md), [stage 5 design](STAGE5_DESIGN.md), [decision log](DECISIONS.md) |

## Limitations

- **Simulation only.** Transfer is sim-to-sim (Newton to PhysX and MuJoCo); nothing has run on a
  real G1.
- **Flat ground only.** No stairs, slopes or rough terrain: the stage 3 task is on a flat
  floor, and Newton's rough-terrain support is newer (D-015).
- **Turning in place falls short.** Asked for 0.8 rad/s, the students turn at 0.56-0.72 rad/s
  in MuJoCo (0.57-0.70 in Isaac Lab); every seed misses the design's 0.2 rad/s turn-error
  target, by 0.01-0.09 rad/s (D-029, D-040).
- **Harder conditions were tested with the scripted expert only.** GR00T was not run with delay,
  kicks, a slippery floor or heavier objects, and kicks of 0.5 m/s already leave the expert 18 of 96
  layouts (90 without), without a fall (D-072, D-078).
- **Hard kicks depend on the engine.** At 2 m/s, 5% of episodes on PhysX end in a fall against
  0.4% on Newton: the controller's push recovery is partly tuned to its training physics.
- **The arms are position-controlled.** They follow joint targets; there is no wrist-pose or
  force control yet, and in training the hands only move to random poses.
- **Rendered images are plain.** The demonstrations come from Newton's ray tracer: one sun,
  no reflections, generated patterns (D-043); they are not photorealistic.
- **Three seeds per configuration.** Enough to trust differences seen on every seed, which is
  the only kind claimed; not enough to rank small effects.
- **One training run per VLA setup.** Stage 4's GR00T result is one fine-tune on 1,000
  demonstrations (a second on 2,000 showed no gain); its failure labels come from the judge
  alone and have not been checked against recordings.
- **Each of the two GR00T models only works with the controller that recorded its
  demonstrations.** Through NVIDIA's controller ours solves none of 256 layouts, and one
  trained on NVIDIA's demonstrations solves none through ours (D-059 to D-061). The gap
  between the two matched pairs rests on two training runs of each recipe (D-068), not more;
  why the models trained through NVIDIA's controller walk up less exactly is not known.
- **Closed-loop numbers are not exactly repeatable.** In stage 4 GR00T's sampling noise was
  not seeded and each layout was run once; one layout's outcome changes between runs (only 6
  of 32 layouts were solved in both of two runs of the same model, D-062). A seed does not
  cure it: the simulation itself differs from run to run in the last bits, and the closed
  loop grows that (D-067). Totals over many layouts are what can be compared.

## Roadmap

| Stage | What | Status |
|---|---|---|
| 0 | Setup: Isaac Lab training, MuJoCo sim-to-sim bench, cluster jobs ([results](../results/stage0/README.md)) | done |
| 1 | Whole-body controller: PPO, rewards, curriculum, domain randomization, teacher-student ([results](../results/stage1/README.md)) | done |
| 2 | Human motion imitation from retargeted motion capture | optional |
| 3 | Pick-and-place task, scripted expert, rendered demonstrations ([results](../results/stage3/README.md)) | done |
| 4 | VLA fine-tuning (GR00T N1.6) and closed-loop evaluation ([results](../results/stage4/README.md)) | done |
| 5 | Failure attribution study and controller comparison against NVIDIA's controller ([results](../results/stage5/README.md)) | done |
| after 5 | Teaching GR00T to correct a bad stop at the table ([results](../results/walk_fix/README.md)) | done |
| later | π0.5 as a second VLA, moved from stage 4 (D-065) | optional |

The full plan: [docs/PROJECT_PLAN.md](PROJECT_PLAN.md).

## Related work

π-WBC builds on established methods. Massively parallel PPO for legged robots follows Rudin et
al., *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning* (CoRL
2021), whose rsl_rl library trains it here. The privileged teacher and proprioceptive student
follow Lee et al., *Learning Quadrupedal Locomotion over Challenging Terrain* (Science Robotics
2020) and Kumar et al., *RMA: Rapid Motor Adaptation for Legged Robots* (RSS 2021), with DAgger
(Ross et al., 2011) for the distillation. The split into an RL lower body and directly driven
arms follows humanoid controllers such as NVIDIA's Decoupled WBC, HOMIE and AMO. What this
project adds is the measurement: each randomization group switched off on three seeds with
frozen test seeds, transfer to two other simulators, and a controller compared with NVIDIA's
under a VLA trained through each.

## Acknowledgements

Built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and Newton,
[rsl_rl](https://github.com/leggedrobotics/rsl_rl), [MuJoCo](https://mujoco.org/) and
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)'s Unitree G1 model. The
robot models (the G1 and its Dex3 hands) are Unitree's, and the gait rewards follow Unitree's G1
training setup. NVIDIA's [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl)
gives the joint gains and the baseline controller (code Apache-2.0, weights under the NVIDIA Open
Model License; downloaded at run time, not redistributed here). The demonstrations are exported
for [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) (GR00T N1.6) and
[LeRobot](https://github.com/huggingface/lerobot), whose loaders check them. Each keeps its own
license, and none of their code or weights is included in this repository.

## Citation

```bibtex
@misc{kushwaha2026piwbc,
  title  = {π-WBC: PPO Whole-Body Control for the Unitree G1, Trained in Isaac Lab},
  author = {Kushwaha, Apurv},
  year   = {2026},
  url    = {https://github.com/ApurvK032/pi-wbc}
}
```
