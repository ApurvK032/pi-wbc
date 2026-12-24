# Stage 5 results: the failure study

Stage 5 asks which layer fails when the task fails, and whether the controller matters
(plan: [STAGE5_DESIGN.md](../../docs/STAGE5_DESIGN.md), accepted in D-066). Every result file
in this folder records the commit, package versions and GPU it came from. The stage is in
progress; this page grows as its parts are run.

## Part A: can an evaluation be repeated? (D-067)

GR00T draws its actions from noise. A small wrapper around its policy server
([scripts/groot_server.py](../../scripts/groot_server.py)) adds a `seed` endpoint, and the
evaluation loop seeds it at the start of every batch of robots (`--policy-seed`). Asked the
same observations after the same seed, the server gives the same answers; after another seed,
different ones.

A closed-loop run with the same seed still does not repeat. The same eight validation layouts
(40000-40007), twice, with sampling seed 1, eight robots at a time on the workstation
([script](../../scripts/vla_repeat.py)):

| | Run 5 through NVIDIA's controller | Run 2 through ours |
|---|---:|---:|
| The policy's first answers differ by | 0 | 0 |
| Largest joint difference after the first control step | 3e-8 rad | 3e-8 rad |
| After 10 steps | 4e-4 rad | 1e-3 rad |
| After 50 steps (1 s) | 0.008 rad | 0.04 rad |
| Pelvis more than 1 cm from its place in the other run after (median) | 3.8 s | 3.2 s |
| Episodes with the same label | 4 of 8 | 8 of 8 |
| Episodes with the same label and end time | 0 of 8 | 0 of 8 |
| Solved | 3 and 1 | 7 and 7 |

- **The simulation is what differs.** Both runs start from the same state and get the same
  first answer. The physics, computed on the GPU, is not the same to the last bit from one
  run to the next, and the closed loop grows the difference: by the policy's second call the
  two runs give it states 0.001-0.002 rad apart.
- **So no closed-loop number here is exactly repeatable**, seeded or not. Totals over many
  layouts and passes are compared; one layout's outcome is a draw. Stage 5 runs every layout
  twice, with sampling seeds 1 and 2 (D-066).
- Eight layouts and one pair of runs per controller: this shows that runs do not repeat, not
  how often their labels agree.

Files: [repeat/](repeat/): the four runs (`run5-nvidia-seed1-a.json`, `-b.json`,
`run2-ours-seed1-a.json`, `-b.json`) and the two comparisons (`*-repeat.json`).

## Part B: a second training run of each pair (D-068)

Stage 4 compared one GR00T trained through our controller (run 2) with one trained through
NVIDIA's (run 5). Each recipe is trained again with another training seed (run 6 and run 7),
and all four models are tested through their own controller on the 256 validation layouts,
twice (sampling seeds 1 and 2; cluster, A40s, 32 robots at a time, code 28c3109):

| Model | Trained through | Training seed | Pass 1 | 95% CI | Pass 2 | 95% CI |
|---|---|---:|---:|---|---:|---|
| run 2 | ours | 42 | 177 of 256 (69.1%) | 63.2-74.5% | 180 (70.3%) | 64.4-75.6% |
| run 6 | ours | 43 | 176 (68.8%) | 62.8-74.1% | 172 (67.2%) | 61.2-72.6% |
| run 5 | NVIDIA's | 42 | 79 (30.9%) | 25.5-36.8% | 84 (32.8%) | 27.4-38.8% |
| run 7 | NVIDIA's | 43 | 66 (25.8%) | 20.8-31.5% | 64 (25.0%) | 20.1-30.6% |

- **The gap between the pairs is not one fine-tune's accident.** Either model of one pair
  against either of the other, pass by pass, the pair on our controller solves 34 to 45
  points more (each of the eight comparisons: p below 1e-14, sign test on the same layouts).
- **The training seed moves the pair on NVIDIA's controller more.** Run 6 against run 2: no
  difference shown (38 layouts to 39, and 34 to 42; p = 1.0 and 0.42). Run 7 against run 5: 5
  and 8 points lower (26 to 39, p = 0.14; 20 to 40, p = 0.013).
- **Two passes agree in total and not layout by layout**: within 2 points for every model,
  with 60 to 81 of the 256 layouts solved in only one of the two.
- Run 5's one pass in stage 4 gave 65 of 256; here it gives 79 and 84 (p = 0.12 and 0.03
  against the old pass). Run 2's 173 is matched by 177 and 180. The cause of run 5's
  difference is not known.

**Where the robot stands when its arm comes up**, for all four models, from every control
step's state kept on the cluster (both passes of each; the spot is the expert's own mean
stance for that hand through that controller, and distances from it are sideways, along the
table):

| | Stance within 6 cm of the spot | Solved there | Solved 6 to 10 cm off | Solved 10 cm or more off | Median sideways error |
|---|---:|---:|---:|---:|---:|
| run 2, through ours | 390 of 487 episodes | 319 (82%) | 36 of 72 | 2 of 25 | 2.8 cm |
| run 6, through ours | 404 of 504 | 325 (80%) | 21 of 64 | 2 of 36 | 2.9 and 3.1 cm |
| run 5, through NVIDIA's | 147 of 504 | 111 (76%) | 52 of 96 | 0 of 261 | 10.5 and 10.8 cm |
| run 7, through NVIDIA's | 122 of 510 | 83 (68%) | 46 of 93 | 1 of 295 | 12.4 and 11.3 cm |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/stance-dark.png">
  <img src="../figures/stance-light.png" alt="Left: the share of episodes by sideways stopping distance; models trained through our controller stop within 6 cm in 80% of episodes, those through NVIDIA's in 27%. Right: success by the same distance; it falls from 80-87% within 3 cm to almost zero beyond 10 cm for both" width="820">
</picture>
</p>

- **D-062's finding holds at full size and for both training runs.** The models trained
  through our controller stand within 6 cm of the spot in 80% of their episodes; those
  trained through NVIDIA's in 27%. From a stance 10 cm or more off, 1 of 556 episodes is
  solved through NVIDIA's controller and 4 of 61 through ours.
- **From a good stance the pairs are close**: 81% solved through ours, 72% through NVIDIA's.
- **The hand costs something too.** At a stance within 6 cm, a model that uses another hand
  than the expert's solves less often: 73% against 86% through ours, 52% against 82% through
  NVIDIA's.
- The episodes are two passes over the same layouts, so the counts are not independent
  samples; each pass alone shows the same split.

Files: [pairs/](pairs/): `<model>-p1.json` and `-p2.json` (the passes) and their
`-stance.json` tables, for `run2-ours`, `run6-ours`, `run5-nvidia`, `run7-nvidia`; the smoke
test of the cluster job (`smoke-run5-nvidia-p*.json`). In the stance files the path of the
per-step state is cut to its folder name (the cluster's full path holds an account name).

## Part C, first test: the expert's walk-up, then the policy (D-069)

The stance table above is a correlation. This test changes the walk-up and nothing else: the
expert's recorded commands bring the robot to the table, and GR00T takes over when the arm
starts to rise. Same 256 layouts, same four models, two passes (cluster, 32 robots at a time,
code bc79cb3; comparison: [script](../../scripts/vla_handover.py), written before the results
were seen):

| Model | Trained through | Alone, passes 1 and 2 | After the expert's walk-up | 95% CI |
|---|---|---:|---:|---|
| run 2 | ours | 177 and 180 of 256 | **222** and **222** (86.7%, 86.7%) | 82.0-90.3%, 82.0-90.3% |
| run 6 | ours | 176 and 172 | **225** and **217** (87.9%, 84.8%) | 83.3-91.3%, 79.9-88.7% |
| run 5 | NVIDIA's | 79 and 84 | **241** and **245** (94.1%, 95.7%) | 90.6-96.4%, 92.5-97.6% |
| run 7 | NVIDIA's | 66 and 64 | **236** and **244** (92.2%, 95.3%) | 88.2-94.9%, 92.0-97.3% |
| the expert | - | 245 (ours), 243 (NVIDIA's) | - | 92.5-97.6%, 91.5-97.0% |

- **The gap is made in the walk-up.** Alone, the pair on our controller solves 34 to 45 points
  more. After the expert's walk-up it solves 4 to 11 points less (eight comparisons, p below
  0.05 in six).
- **After a good walk-up, the pair on NVIDIA's controller is not shown to differ from the
  expert** (p = 0.21 to 1.0). The pair on ours stays 20 to 28 layouts below it.
- **What is left** is mostly pushing another object or running out of time. No robot fell.
- **Not answered:** why the models trained through NVIDIA's controller walk up less exactly,
  and why the pair on ours does less well from the table on. That second difference is all on
  layouts where the right hand works (646 against 726 of 736 episodes; left hand: 240 of 288
  for both), a split looked at after the results were in.
- The hand-over fixes the stance, the hand, the heading and the timing together; it does not
  separate them.

Files: [handover/](handover/): `<model>-p1.json`, `-p2.json` and their `-stance.json` tables,
the comparison ([comparison.json](handover/comparison.json)) and the smoke test of the job.

## Part C, the failure table: where it went wrong first, and in which layer (D-070)

All 16 passes above (four models, alone and after the expert's walk-up): 4,096 episodes, 1,246
failed. The limits come only from the expert's solved episodes through the same controller, and
the rule was committed before any failure was looked at
([measuring](../../scripts/failure_measure.py), [table](../../scripts/failure_table.py)):

| | Failed | Walk to the table | Reach and grasp | Carry | Withdrawing the arm |
|---|---:|---:|---:|---:|---:|
| Alone, our controller | 319 of 1,024 | **225** (71%) | 46 | 27 | 21 |
| Alone, NVIDIA's | 731 of 1,024 | **667** (91%) | 56 | 7 | 1 |
| After the expert's walk, ours | 138 of 1,024 | 71 | 18 | 19 | 30 |
| After the expert's walk, NVIDIA's | 58 of 1,024 | 7 | 35 | 15 | 1 |

- **The walk is where most failures start**: no arm raised, or a stance outside the range the
  expert's own stances have.
- **The controller is rarely the cause.** No robot fell. A controller measure (drift while told
  to stand, a missed velocity command, lean, height) is outside the expert's range in 27 of 319
  and 121 of 731 failures, about as often as in solved episodes (in the walk: 4% against 4%, and
  14% against 19%). The one place it is clearly more frequent is after a good walk through
  NVIDIA's controller (39% against 20-25%), at most 45 episodes, cause or consequence.
- **Why the pair on our controller does less well after the expert's walk** (found by looking,
  not predicted): 80 more failures, all on layouts for the right hand. 40 are stances still off
  when the arm comes up; 29 are other objects pushed while the right arm is pulled back, 2.5 s
  after the target was placed (30 against 1).
- **How firm this is:** other limits move the walk's share between 54% and 80% through ours and
  90% and 94% through NVIDIA's. Through ours 47% of the episodes with an off stance are solved
  all the same (NVIDIA's: 11%). "VLA" is the rule's default, not proof of a wrong command.

Files: [failures/](failures/): one file of measures per pass and for the expert through each
controller, and the table with its limits and checks ([table.json](failures/table.json)).

## Part D, step 4: why the withdrawing arm pushes other objects (D-076)

The scripted expert pushes another object while it withdraws the arm in 45 of 1,088 episodes through
our controller and in 4 through NVIDIA's. All of them are on layouts where the hand reaches across
the body to the far bin. There the expert pulls the hand back to a point the arm cannot reach, and
the arm flips over about 1.2 s into the withdrawal. It does so through both controllers, but our
robot stands turned about 0.1 rad away from the working hand and NVIDIA's about 0.1 rad the other
way, so through ours the hand is still over the table when the arm flips.

The withdrawal was computed again on 511 layouts, with parts of the body's motion taken from the
other controller's recording ([script](../../scripts/withdrawal.py)):

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../figures/withdrawal-dark.png">
  <img src="../figures/withdrawal-light.png" alt="Share of 511 replayed withdrawals where the hand touches another object. Ours: 12.9% with its own motion, 14.5% with the other controller's position, 6.1% with its heading, 6.7% with its release point, 4.9% with its tilt and waist, 1.6% with heading and release point. NVIDIA's: 1.0%, 1.4%, 2.5%, 1.8%, 1.2% and 9.0%" width="760">
</picture>
</p>

- **Heading and release point together move the touches both ways**: 66 to 8 for ours, 5 to 46 for
  NVIDIA's. The expert plans the release point from the heading, so the two go together.
- **Tilt and waist matter for ours too** (66 to 25), but add almost nothing to NVIDIA's (5 to 6).
- **How firm this is:** the idea came from the first 110 layouts and holds on the 401 others (50 to
  6, and 5 to 34). The replay has no forces: it touches something in 29 of our 45 pushed episodes and
  in 37 of the 466 clean ones, so it explains the rate, not each episode.
- **Not tested:** a fix, and GR00T's own runs.

Files: [withdrawal/swap.json](withdrawal/swap.json).

## The expert through NVIDIA's controller on the validation layouts

The stance tables and the hand-over test need the expert's own episode on every layout a
policy is tested on. Through our controller those are stage 3's validation recordings (241 of
the 256 layouts solved, D-047). Through NVIDIA's controller they are recorded here: the
scripted expert on validation layouts 40000-40255 solves 243 of 256 (94.9%, 95% CI
91.5-97.0%) under the shared judge; the 13 others are 6 other objects pushed, 4 out of time,
2 targets pushed away and 1 missed grasp. All 256 recordings reach the point where the arm
starts to rise, so every layout can be handed over.

Files: [expert/val-nvidia.json](expert/val-nvidia.json); the recordings' hashes:
[dataset/val-v1-nvidia-sha256.txt](dataset/val-v1-nvidia-sha256.txt) (256 files, 215 MB, not
in the repository).
