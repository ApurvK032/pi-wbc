# Stage 4 results: the VLA on top

Stage 4 fine-tunes a vision-language-action model on stage 3's demonstrations and tests it in
closed loop (draft plan: [STAGE4_DESIGN.md](../../docs/STAGE4_DESIGN.md)). Every result file in
this folder records the commit, package versions and GPU it came from. The stage closed with
GR00T N1.6; π0.5, the plan's second model, was moved to the end of the project (D-065).

## One judge for every high level (D-052)

Before any VLA is scored, the scripted expert, the replay check and the closed-loop evaluation
loop now judge an episode the same way (they did not: D-051). One judge
([src/pi_wbc/stage3/judge.py](../../src/pi_wbc/stage3/judge.py)) decides every episode from
simulator state, at every control step:

- a fall (pelvis below 0.45 m, or tilted more than 60 degrees) or another object moved more
  than 2 cm ends the episode at once (`fell`, `knocked_other`);
- otherwise it ends 4.5 s after the target is first in a bin and out of the hand, or at 60 s,
  and is labelled by its state then: `success` (resting in the named bin), `wrong_bin`,
  `dropped` (lifted, then let go outside the bins or knocked out of one), `knocked` (pushed more
  than 3 cm before a hand reached it), `missed_grasp` (reached but never lifted), `timed_out`
  (never reached, or still in the hand).

"Out of the hand" is the expert's own test: the object's centre more than 12 cm from both palms
(a held can is 7-10 cm from the palm frame). It is needed because the expert carries the object
low over the bin: it passes the "resting in the bin" test up to 3.3 s before the hand opens.
The 4.5 s cover the expert's withdrawal: from letting go to the end of its retract it takes
2.8-4.3 s (median 4.24 s over training set v1's 1,010 successes), so objects pushed while the
arm withdraws count against any policy, as they do against the expert.

**Against the expert's own labels**, judging the recordings again
([scripts/judge_recordings.py](../../scripts/judge_recordings.py); the palms are not recorded
and are computed from the recorded pelvis pose and joint angles on the controller's MuJoCo
model):

| | Training set v1 | Validation set v1 |
|---|---:|---:|
| Recordings | 1,088 | 256 |
| The expert's successes judged successes | 1,010 of 1,010 | 241 of 241 |
| The expert's failures judged successes | 45 | 4 |
| Same label | 1,015 | 244 |

Every expert failure judged a success is one the expert labelled `knocked_other`, and so are
most other differences: of its 66 (validation: 10) such episodes the judge calls 45 (4)
successes, 20 (5) timed out with the object still in the hand and 1 (1) a missed grasp. The
push happened in the control step at which the expert stopped, which the recorder does not
store; the largest push left in those recordings is 2.0 cm. In live runs the judge sees that
step. The remaining differences are names for the same grasp failures (training 7 of 12,
validation 2 of 5), each the expert's "missed grasp" unless said: its palm never came within
12 cm of the object (the judge: timed out, never reached; training 2), the object rose more
than 3 cm and was still against the hand when the episode stopped (timed out, still held; 1 and
1) or slipped out of it (dropped; 1 and 1), it was pushed away before a palm got near (knocked;
1); and twice the expert's "knocked" where the push crossed 3 cm in that unstored last step
(missed grasp). Files:
[judge/train-v1.json](judge/train-v1.json), [judge/val-v1.json](judge/val-v1.json).

## The command-rate test again, under the judge (D-048)

The expert's recorded commands replayed open loop through the evaluation loop
([scripts/vla_eval.py](../../scripts/vla_eval.py)), and through the replay check
([scripts/replay_check.py](../../scripts/replay_check.py)), on the 241 validation episodes:

| Commands sent | Success | 95% CI | Stage 3's rule (D-048) |
|---|---:|---|---:|
| every control step's (50 Hz) | 166 (68.9%) | 63-74% | 171 |
| the 25 fps dataset's, each held for two control steps | 119 (49.4%) | 43-56% | 120 |
| the 25 fps dataset's, the second step the mean of it and the next | 150 (62.2%) | 56-68% | 143 |
| the replay check, every control step's | 168 (69.7%) | 64-75% | 162 |

Paired on the same episodes: 50 Hz beats 25 Hz held (73 episodes against 26, p = 2.5e-6) and
averaging beats holding (59 against 28, p = 0.0012); 50 Hz against averaging is 48 against 32
(p = 0.09), no difference shown. So holding a 25 Hz command stream costs about 20 points, as
D-048 found, and averaging recovers most of that. The evaluation loop and the replay check,
judged alike, agree within noise (33 episodes against 35, p = 0.90): no loss from the loop is
shown (one of a few points is not excluded). Two
runs of the same commands still end differently on many single episodes (68 of 241 between the
loop and the check; Newton on the GPU does not repeat runs), so only paired totals are
compared. The stage 3 column comes from separate runs, not only another rule. NVIDIA's recorded commands
(D-046; 241 of its matched set's episodes) under the judge: 235 (97.5%, 94.7-98.9%) at 50 Hz and
175 (72.6%, 66.7-77.9%) at 25 Hz held, 63 episodes against 3 (p = 1e-15); stage 3's rule gave 233
and 173 ([judge/nv-replay50-train-v1.json](judge/nv-replay50-train-v1.json),
[judge/nv-replay25-train-v1.json](judge/nv-replay25-train-v1.json)).

Files: [judge/replay50-val-v1.json](judge/replay50-val-v1.json),
[judge/replay25-val-v1.json](judge/replay25-val-v1.json),
[judge/replay25mean-val-v1.json](judge/replay25mean-val-v1.json),
[judge/replay-check-val-v1.json](judge/replay-check-val-v1.json) (the three loop runs record one
uncommitted file, docs/STAGE4_DESIGN.md, text only).

## First closed-loop test of GR00T (D-054)

Run 1's checkpoint 18,000 driving our controller from the head camera, judged by the shared
judge, 15 steps of each 30-step chunk executed:

| Test | Layouts | Success | 95% CI | Notes |
|---|---|---:|---|---|
| cluster, old lighting | validation 40000-40255 | 1 of 256 | 0.1-2.2% | 237 never reached the object |
| workstation, fixed lighting | validation 40000-40015 | 0 of 16 | 0-19% | all 16 never reached it |
| the same, arms held unless asked to move (diagnostic) | validation 40000-40015 | 2 of 16 | 3-36% | a palm reached the target in 8 |

The evaluation loop lit the scenes with the sun turned the wrong way, and a whole batch with its
first episode's sun; it now renders each robot's camera under its own sun and matches the
training video to within its compression noise. The main failure is elsewhere: GR00T's built-in
G1 setup predicts the arms relative to where they are, its small errors add up from call to call,
and within 30 s the arms drift 1-1.8 rad from the expert's pose; the robot reaches the table and
then never starts reaching. Holding the arms still unless the model asks for a real move lets it
reach, so run 2 trains with absolute arm targets. Files:
[closed_loop/run1-ck18000-val-oldlight.json](closed_loop/run1-ck18000-val-oldlight.json),
[closed_loop/run1-ck18000-val16-nohold.json](closed_loop/run1-ck18000-val16-nohold.json),
[closed_loop/run1-ck18000-val16-armhold.json](closed_loop/run1-ck18000-val16-armhold.json).

## Run 2: absolute arm targets (D-055, D-056)

Run 2 repeats run 1 (training set v1 at 50 fps: 1,000 episodes; batch 64, 20,000 steps) with
one change: both arms are predicted as absolute joint targets, not as changes from the measured
angles. Everything below ran on the cluster on one L40S from one commit (a47ed53, with the
lighting fix above), 32 robots per batch, 15 steps of each 30-step chunk executed, judged by
the shared judge.

| Model | Layouts | Success | 95% CI |
|---|---|---:|---|
| run 1, checkpoint 18,000 (relative arms), fixed lighting | validation 40000-40255 | 0 of 256 | 0.0-1.5% |
| run 2, checkpoint 4,000 | validation 40000-40031 | 6 of 32 (18.8%) | 8.9-35.3% |
| run 2, checkpoint 18,000 | validation 40000-40255 | 156 of 256 (60.9%) | 54.8-66.7% |
| run 2, checkpoint 20,000 | validation 40000-40255 | 173 of 256 (67.6%) | 61.6-73.0% |
| **run 2, checkpoint 20,000** | **test 60384-60767** | **267 of 384 (69.5%)** | **64.8-73.9%** |

- **The drift was run 1's whole failure.** With the lighting fixed, run 1 still solves none of
  the 256 validation layouts (244 run out of time); the same data and settings with absolute
  arm targets solve 156 at the same checkpoint.
- **Checkpoint 20,000 was chosen on validation, before the test run,** as the end of the
  schedule with the higher count. The two late checkpoints are not shown to differ: 55 layouts
  are solved only by 20,000 and 38 only by 18,000 (p = 0.10, sign test).
- **The test layouts were run once.** Validation and test agree (67.6% and 69.5%). The scripted
  expert solved 94.8% of the same test layouts in stage 3 (D-041, under its own stopping rule)
  and 94.0% when run again under the shared judge ([below](#the-expert-again-on-the-test-layouts-beside-groot-d-057)).

How checkpoint 20,000's episodes ended:

| Label | Validation (256) | Test (384) |
|---|---:|---:|
| `success` | 173 | 267 |
| `knocked_other` | 31 | 48 |
| `timed_out` | 23 | 32 |
| `knocked` | 11 | 18 |
| `missed_grasp` | 11 | 13 |
| `dropped` | 7 | 5 |
| `wrong_bin` | 0 | 1 |
| `fell` | 0 | 0 |

No episode of run 2 ended in a fall (928 episodes over the four runs). Cans and bottles are
solved alike on the test layouts (158 of 226 and 109 of 158). Two limits of these labels, which
stage 5 has to remove: the judge cannot tell a neighbour pushed aside from the wrong object
picked up (both are `knocked_other`), nor a target never reached from one still in the hand at
60 s (both `timed_out`); and none of GR00T's failures has been checked against a recording.

This is one training run: one seed, the smaller training set. Run 2's first job hung when the
cluster's home directory filled up at checkpoint 4,000 and was resumed from there (D-055).

![GR00T picks the blue bottle and drops it in the purple bin, beside the pictures it was given](media/groot_pick_and_place.gif)

(Checkpoint 20,000 on validation layout 40,001, "drop the blue bottle into the purple bin", 2x
speed. Left: a camera across the table. Right: the head-camera pictures the model was given, one
every 0.3 s. Recorded on the workstation with `scripts/vla_eval.py --hero-gif`, one robot at a
time, on layouts 40003, 40001, 40007, 40000 and 40006: three succeeded and two pushed the target
away, and this is the clearest of the three; [run](media/groot_pick_and_place-run.json).)

Files: [closed_loop/run1-ck18000-val-newlight.json](closed_loop/run1-ck18000-val-newlight.json),
[closed_loop/run2-ck4000-val32.json](closed_loop/run2-ck4000-val32.json),
[closed_loop/run2-ck18000-val.json](closed_loop/run2-ck18000-val.json),
[closed_loop/run2-ck20000-val.json](closed_loop/run2-ck20000-val.json),
[closed_loop/run2-ck20000-test.json](closed_loop/run2-ck20000-test.json).

## The expert again on the test layouts, beside GR00T (D-057)

The scripted expert run again on the 384 test layouts with the code GR00T was tested with
(6ecaa2f, on the workstation), so that both are judged by the shared judge on the same layouts:

| High level | Success | 95% CI | Another object pushed (`knocked_other`) |
|---|---:|---|---:|
| the scripted expert, this run | 361 of 384 (94.0%) | 91.2-96.0% | 20 |
| the scripted expert, stage 3's run (D-041, its own rule) | 364 of 384 (94.8%) | 92.1-96.6% | 16 |
| GR00T N1.6, run 2, checkpoint 20,000 | 267 of 384 (69.5%) | 64.8-73.9% | 48 |

The expert's own rule and the shared judge agree on all 361 successes of this run and name 3 of
its 23 failures differently. Its two runs end differently on 21 layouts (9 solved only now, 12
only in stage 3; p = 0.66): the same policy on the same layout does not always end the same
way, so only totals are compared.

Layout by layout:

| | GR00T solves | GR00T fails |
|---|---:|---:|
| the expert solves (361) | 251 | 110 |
| the expert fails (23) | 16 | 7 |

- The expert solves 110 layouts that GR00T does not; GR00T solves 16 that the expert does not
  (p = 2e-18, sign test).
- **GR00T does not fail where the expert fails.** It solves 69.5% of the layouts the expert
  solves and 69.6% of those it does not (p = 1.0, Fisher's exact test). On the 20 layouts where
  the expert pushed another object, GR00T succeeds 13 times and pushes one 3 times. The
  expert's own failures do belong to layouts: of the 20 it failed in stage 3's run it fails
  11 again in this one, where chance gives about 1 (p = 3e-10; corrected in D-063).
- GR00T's 110 failures on layouts the expert solves: 45 `knocked_other`, 31 `timed_out`, 17
  `knocked`, 12 `missed_grasp`, 4 `dropped`, 1 `wrong_bin`.

File: [judge/expert-test-60384-60767.json](judge/expert-test-60384-60767.json).

## Run 3: twice the demonstrations (D-058)

Run 3 is run 2 on training set v2 (2,000 episodes at 50 fps, which contain run 2's 1,000): the
same settings and the same 20,000 steps, so each demonstration is seen half as often. The same
256 validation layouts, code de8fc3c (the evaluation loop is unchanged since run 2's):

| Model | Success | 95% CI | Out of time (`timed_out`) |
|---|---:|---|---:|
| run 2 (1,000 episodes), checkpoint 18,000 | 156 of 256 (60.9%) | 54.8-66.7% | 34 |
| run 2, checkpoint 20,000 | 173 of 256 (67.6%) | 61.6-73.0% | 23 |
| run 3 (2,000 episodes), checkpoint 18,000 | 175 of 256 (68.4%) | 62.4-73.7% | 26 |
| run 3, checkpoint 20,000 | 164 of 256 (64.1%) | 58.0-69.7% | 44 |

- **No gain is shown.** Layout by layout, run 3's better checkpoint against run 2's chosen one:
  43 layouts solved only by run 3, 41 only by run 2 (p = 0.91, sign test). At 20,000 steps: 44
  against 53 (p = 0.42). At 18,000 steps: 64 against 45 (p = 0.08).
- **Checkpoints differ as much as runs.** Run 3's own two checkpoints: 51 against 40
  (p = 0.29). Both checkpoints together solve 339 of 512 episodes in run 3 and 329 in run 2.
  66 layouts are solved by all four models, 15 by none.
- **Run 2's checkpoint 20,000 stays stage 4's GR00T model,** and run 3 is not run on the test
  layouts: validation does not separate the two, and the test layouts are run once per chosen
  model.

Files: [closed_loop/run3-ck18000-val.json](closed_loop/run3-ck18000-val.json),
[closed_loop/run3-ck20000-val.json](closed_loop/run3-ck20000-val.json).

## The same GR00T through NVIDIA's controller (D-059)

Stage 5 plans to put NVIDIA's controller under the same VLA. Tried with run 2's checkpoint
20,000, it fails completely, and not because the controller walks or balances badly: the robot
walks to the table, stands there and never moves its arms.

Eight-layout runs on the workstation (the first pair on validation layouts 40000-40007, the
rest on 8 training layouts the expert solved through both controllers, each made twice):

| Low level | Layouts | Success | An arm moved more than 0.5 rad |
|---|---|---:|---:|
| ours | validation | 6 of 8 | - |
| NVIDIA's | validation | 0 of 8 | - |
| ours | training | 6 and 7 of 8 | 7 and 8 |
| NVIDIA's | training | 0 and 0 | 0 and 0 |
| NVIDIA's, velocity commands rescaled | training | 0 and 0 | 1 and 0 |
| the same, leg readings offset | training | 0 | 3 |
| the same, leg and waist readings offset | training | 0 | 6 |

- **The two controllers answer the same commands differently** (measured over commanded
  velocity in the expert's recordings: 0.84 and 0.75 forward, 0.68 and 0.60 sideways, 0.62 and
  0.87 turning; ours first). Rescaling GR00T's velocity commands by the ratios (`--vel-scale
  1.12,1.13,0.71`) brings the robot within 15 cm of the expert's stance in 5 and 6 of 8
  layouts, against 3 and 1, and it still never reaches.
- **The joint readings stop the reach, not the picture.** The policy server, asked again with
  inputs mixed from a run through each controller (6 layouts, 8 samples each): the picture from
  NVIDIA's run with the readings from ours gives 42 raises of 48 (ours with ours: 45), the
  picture from ours with NVIDIA's readings 0 (NVIDIA's with NVIDIA's: 0). The legs' 12 readings
  alone, which differ by at most 0.06-0.16 rad, take the raises from 30 of 48 to 0; no single
  group of joints explains all of it.
- **Offsetting the readings in closed loop moves the arms again.** With fixed offsets on the
  leg and waist readings the model is given (`--state-shift`: our readings before the raise
  minus NVIDIA's at its stance), an arm moves in 6 of 8 episodes through NVIDIA's controller,
  though at the wrong moments: none succeeds.

GR00T does not command the leg and waist joints; the controller moves them. Their readings are
what changes when the controller is swapped, and the model had learned our controller's
posture as part of its cue to reach. The input swap, the stance comparison and the response
ratios were computed with one-off scripts that are not in the repository.

Files: [controller_swap/](controller_swap/) (`val8-*`: the first pair; `train8-*`: the rest;
`offsets-*`: the offsets, lists of 43 values in the state's joint order, not result files; the
two offset runs were made before `--state-shift` was committed and record that).

## Run 4: GR00T without leg and waist readings (D-060)

Run 4 is run 2 with one change: GR00T reads only its arm and hand joints (28 of 43 values).
Both late checkpoints through both controllers on the 256 validation layouts, with run 2's
checkpoint 20,000 through NVIDIA's controller as the baseline (cluster, A40s, code b038186, the
same judge and settings as before, velocity commands not rescaled):

| Model | Through our controller | 95% CI | Through NVIDIA's controller | 95% CI |
|---|---:|---|---:|---|
| run 2, checkpoint 20,000 (reads all 43 joints) | 173 of 256 (67.6%) | 61.6-73.0% | 0 of 256 | 0.0-1.5% |
| run 4, checkpoint 18,000 (reads arms and hands) | 121 of 256 (47.3%) | 41.2-53.4% | 13 of 256 (5.1%) | 3.0-8.5% |
| run 4, checkpoint 20,000 | 118 of 256 (46.1%) | 40.1-52.2% | 37 of 256 (14.5%) | 10.7-19.3% |

How the episodes ended:

| Label | Run 2, ours | Run 4, ours (18,000 / 20,000) | Run 2, NVIDIA's | Run 4, NVIDIA's (18,000 / 20,000) |
|---|---:|---:|---:|---:|
| `success` | 173 | 121 / 118 | 0 | 13 / 37 |
| `timed_out` | 23 | 80 / 82 | 246 | 181 / 137 |
| `knocked_other` | 31 | 38 / 34 | 10 | 56 / 67 |
| `missed_grasp` | 11 | 9 / 11 | 0 | 1 / 3 |
| `knocked` | 11 | 4 / 6 | 0 | 3 / 8 |
| `dropped` | 7 | 4 / 5 | 0 | 2 / 4 |

- **The diagnosis is supported.** Without the leg and waist readings the same recipe solves
  13 and 37 layouts through NVIDIA's controller where run 2 solves none (p = 2e-4 and
  1.5e-11, sign test), and fewer episodes run out of time (181 and 137, against 246) while
  many more push an object.
  The two checkpoints differ (32 layouts against 8, p = 2e-4).
- **Hiding the readings is not a fix.** Through our own controller run 4 loses 89 layouts that
  run 2 solves and gains 34 (checkpoint 20,000 of each; p = 7e-7). Two to four times as many
  episodes run out of time (80 and 82, against 34 and 23), and other objects are pushed
  earlier (median 17 s into the
  episode, against 22-26 s). The model seems to have used its lower body's posture to tell
  when to reach; this is read from labels and times, since the cluster runs kept no recordings.
- **The mismatch is larger than the readings.** The same run 4 model solves 46-47% through our
  controller and 5-15% through NVIDIA's. A GR00T trained on demonstrations through one
  controller is fitted to that controller, so swapping the controller under it measures the
  mismatch, not the controller. A fair comparison needs a GR00T trained on NVIDIA's
  demonstrations as well (D-046's matched set): run 5, below.
- Run 2's checkpoint 20,000 stays stage 4's GR00T model. Run 4 is a diagnostic: one training
  run, not run on the test layouts.

Files: [closed_loop/run4-ck18000-val-ours.json](closed_loop/run4-ck18000-val-ours.json),
[closed_loop/run4-ck18000-val-nvidia.json](closed_loop/run4-ck18000-val-nvidia.json),
[closed_loop/run4-ck20000-val-ours.json](closed_loop/run4-ck20000-val-ours.json),
[closed_loop/run4-ck20000-val-nvidia.json](closed_loop/run4-ck20000-val-nvidia.json),
[closed_loop/run2-ck20000-val-nvidia.json](closed_loop/run2-ck20000-val-nvidia.json).

The push times above were corrected with D-061: the first version (18-19 s against 29-31 s)
also counted the episodes labelled `knocked`, which the judge ends at the 60 s limit.

## Run 5: a GR00T trained on NVIDIA's controller's demonstrations (D-061)

Run 5 is run 2 with one change: its 1,000 demonstrations are the expert's through NVIDIA's
controller (stage 3's matched set, exported at 50 fps for this run: 1,857,611 frames), not
through ours. Both late checkpoints through both controllers on the 256 validation layouts
(cluster, L40S, code b038186, the same judge and settings as run 4's evaluations):

| GR00T trained on demonstrations through | Tested through our controller | 95% CI | Tested through NVIDIA's controller | 95% CI |
|---|---:|---|---:|---|
| ours: run 2, checkpoint 18,000 | 156 of 256 (60.9%) | 54.8-66.7% | not run | |
| ours: run 2, checkpoint 20,000 | 173 of 256 (67.6%) | 61.6-73.0% | 0 of 256 | 0.0-1.5% |
| NVIDIA's: run 5, checkpoint 18,000 | 0 of 256 | 0.0-1.5% | 64 of 256 (25.0%) | 20.1-30.6% |
| NVIDIA's: run 5, checkpoint 20,000 | 0 of 256 | 0.0-1.5% | 65 of 256 (25.4%) | 20.4-31.1% |

How the episodes ended:

| Label | Run 2, ours (18,000 / 20,000) | Run 5, NVIDIA's (18,000 / 20,000) | Run 5, ours (18,000 / 20,000) | Run 2, NVIDIA's (20,000) |
|---|---:|---:|---:|---:|
| `success` | 156 / 173 | 64 / 65 | 0 / 0 | 0 |
| `knocked_other` | 40 / 31 | 107 / 100 | 5 / 8 | 10 |
| `timed_out` | 34 / 23 | 46 / 52 | 240 / 242 | 246 |
| `missed_grasp` | 6 / 11 | 25 / 25 | 1 / 0 | 0 |
| `knocked` | 13 / 11 | 12 / 12 | 9 / 5 | 0 |
| `dropped` | 7 / 7 | 1 / 1 | 1 / 1 | 0 |
| `wrong_bin` | 0 / 0 | 1 / 1 | 0 / 0 | 0 |

- **Each model works only through its own controller.** Run 5 through our controller solves
  none of 256 layouts at either checkpoint and runs out of time in 240 and 242 episodes, as
  run 2 does through NVIDIA's (246). A controller swap under one VLA measures the mismatch in
  both directions.
- **The pair on our controller solves about 2.5 times as many layouts.** With each model on the
  controller it was trained through, 124 layouts are solved only by run 2 on ours and 16 only
  by run 5 on NVIDIA's (checkpoint 20,000 of each; p = 7e-22, sign test); at 18,000, 116
  against 24 (p = 1e-15). Run 5's two checkpoints have the same rate but share few layouts
  (29 solved by both, 35 and 36 by one only).
- **This is not the expert's order.** The scripted expert does a little better through
  NVIDIA's controller (96.4% against 92.8% on the same 1,088 layouts), and its commands replay
  far more reliably there (97.4% against 69.5%). The training loss ends about where run 2's
  does (0.005).
- **Run 5 mostly fails by pushing another object, early.** 107 and 100 episodes end that way
  (run 2 on ours: 40 and 31), 74 of 107 and 74 of 100 before 25 s (median 20.7 and 20.1 s;
  run 2: 22.5 and 26.3 s). It also misses more grasps (25 and 25, against 6 and 11). In
  NVIDIA's demonstrations the expert takes 12.5 s from raising its arm to lifting the object
  (median; ours: 7.2 s), and the pushes fall in that stretch. Whether that longer approach is
  what GR00T imitates badly was not tested here (tested since, in the next section: run 5
  goes wrong earlier, in its walk to the table).
- One training run and one seed per cell, so the gap is between two whole pipelines
  (controller, the expert's behaviour through it, the model) and does not say which part
  costs the 42 points. Run 2's checkpoint 20,000 stays stage 4's GR00T model; run 5 was not
  run on the test layouts.

Files: [closed_loop/run5-ck18000-val-nvidia.json](closed_loop/run5-ck18000-val-nvidia.json),
[closed_loop/run5-ck18000-val-ours.json](closed_loop/run5-ck18000-val-ours.json),
[closed_loop/run5-ck20000-val-nvidia.json](closed_loop/run5-ck20000-val-nvidia.json),
[closed_loop/run5-ck20000-val-ours.json](closed_loop/run5-ck20000-val-ours.json); the
dataset's loader report:
[../stage3/export/groot-train-v1-nvidia-50fps.json](../stage3/export/groot-train-v1-nvidia-50fps.json).

## Why run 5 fails: its walk up to the table (D-062)

Run 5's checkpoint 20,000 was run again on the workstation, through NVIDIA's controller on
validation layouts 40000-40031, with the pelvis, palm and object positions saved at every
control step; run 2's checkpoint 20,000 through our controller on the same layouts stands
beside it. Eight robots at a time unless said, code b1d5e39 or 3f79da0.

![Run 5 through NVIDIA's controller on layout 40004: the hand comes down on the can beside the target](media/run5_wrong_stance.gif)

*"Pick up the blue bottle and drop it in the black bin", one of six layouts recorded one robot
at a time. The robot stops with the bottle straight ahead of it, not in front of its right
hand, and the hand comes down on the yellow can. Left: a camera across the table; right: the
picture GR00T was given.*

**First, the setup.**

| Check | Result |
|---|---|
| The scripted expert through NVIDIA's controller | 32 of 32 solved |
| Its recorded commands replayed through the evaluation loop (50 fps, 15 steps per call) | 32 of 32 |
| Run 5 alone, eight robots at a time | 10 of 32 (the cluster's run on these layouts: 11) |
| Run 5 alone, one robot at a time | 15 of 32 (against the run above: 9 layouts to 4, p = 0.27) |
| The policy server asked about the same observations alone and in a batch of eight, over the first 9 s of eight episodes | 0.72% of the 84,392 values that vary differ by more than three standard errors; a second set of alone answers in the batch's place gives 0.64% (Student's t: 0.96%) |

The loop is not the cause, and no batch effect is shown (the cluster's 32 robots at a time
were not tested). One layout's outcome changes a lot from run to run: only 6 layouts are
solved in both of run 5's runs.

**Where the robot stands when its arm comes up** ([script](../../scripts/vla_stance.py)). The
expert has the target 0.44-0.47 m ahead of its pelvis and, toward its working hand, 0.135 m
for its right hand and 0.183 m for its left (0.149 and 0.197 m through ours). Sideways distance
from the spot of the hand the policy used:

| Sideways from the spot | Run 5 through NVIDIA's controller (two runs, 61 episodes) | Run 2 through ours (32 episodes) |
|---|---:|---:|
| up to 6 cm | 18 of 20 solved | 19 of 26 solved |
| 6 to 10 cm | 7 of 10 | 2 of 5 |
| 10 to 20 cm | 0 of 20 | 1 of 1 |
| more than 20 cm | 0 of 11 | none |
| Median | 12.1 and 7.7 cm | 3.0 cm |

Both stand at the right distance from the table (about 2 cm off). Run 5 is within 6 cm
sideways in 20 of 61 episodes, run 2 in 26 of 32. Run 5 never raised an arm in 3 more
episodes. The 61 episodes are two runs of the same 32 layouts, not 61 independent ones; each
run alone shows the same split (7 of 8 against 3 of 23, and 11 of 12 against 4 of 18).

**The direct test: the expert walks up, the policy does the rest** (`--approach-recordings`:
the expert's recorded commands until its arm starts to rise, then the policy from its next
call, up to 0.28 s later):

| | Alone | The expert's walk-up, then the policy | 95% CI |
|---|---:|---:|---|
| Run 5 through NVIDIA's controller | 10 and 15 of 32 | 30 of 32 (93.8%) | 79.9-98.3% |
| Run 2 through our controller | 22 of 32 | 28 of 32 (87.5%) | 71.9-95.0% |

- **Run 5's failures are in the walk-up.** With the expert's walk-up it solves 20 layouts it
  did not and loses none (p = 2e-6; against its second run, 16 to 1, p = 3e-4). Reach, grasp,
  carry, the walk to the bin and the placement all work.
- **From the expert's stance no difference between the two pairs is shown** (30 and 28 of
  32; 4 layouts to 2, p = 0.69; anywhere from 9 points for ours to 21 for NVIDIA's). On these
  32 layouts the gap between the pairs is in the first walk to the table; the 256-layout
  numbers (25% against 68%) were not taken apart. For run 2 the walk-up's gain is not a shown
  difference (10 layouts to 4, p = 0.18).
- **The hand is not separated from the stance.** The hand-over fixes both: from the expert's
  stance both policies use the expert's hand on all 32 layouts. Alone, run 5 uses another
  hand in 17 of 61 episodes and then stands more than 6 cm from that hand's spot in 15 of
  them. Run 2 uses another hand on 20 of 32 layouts and stands within 6 cm on 15, where it
  solves 9 (with the expert's hand: 10 of 11), so the hand may cost run 2 something.
- **Not the controller's footwork.** In the demonstrations the expert is within about 1 cm
  sideways of its final stance when its walking command first goes to zero, through either
  controller. Run 5's sideways error is already there when its last firm walking command
  ends, and it then waits about 5 s without correcting it (one-off scripts, not in the
  repository).
- **Not known:** why run 5's walk-up is less exact than run 2's; with one training run per
  setup it may belong to this fine-tune and not to NVIDIA's controller. And this is 32
  layouts, one checkpoint per run, on the workstation; the "spot" is the expert's mean stance
  for a hand, a rough ruler (in the hand-over runs 2 and 2 of 32 stances measure more than
  6 cm from it).

**Snapping the weak velocity commands changes nothing** (D-064). The expert's velocity
commands are zero or at least 0.15 m/s; GR00T also sends weaker ones, which both controllers
take as "stand". With `--snap-velocity` (a component below 0.075 becomes zero, one between
0.075 and 0.15 becomes 0.15) on the same 32 layouts:

| | Solved, alone | Solved, snapped | Stance within 6 cm, alone | Snapped |
|---|---:|---:|---:|---:|
| Run 5 through NVIDIA's controller | 10 and 15 of 32 | 13 of 32 | 8 of 31 and 12 of 30 | 7 of 32 |
| Run 2 through our controller | 22 of 32 | 24 of 32 | 26 of 32 | 24 of 31 |

No change is shown for either (run 5: 9 layouts to 6, p = 0.61, and 3 to 5, p = 0.73; run 2:
6 to 4, p = 0.75), and the median sideways error does not move (9.9 cm against 12.1 and 7.7;
3.3 against 3.0). The weak commands are not why run 5 stands in the wrong place. Files:
`run5-nvidia-snap.json`, `run2-ours-snap.json` and their `stance-*` files in
[walk_up/](walk_up/).

The stance table, the batch check and the lines on the hand and on "no difference shown" were
corrected after an audit (D-063): the first version measured both hands from one spot (17 of
19, 7 of 13, 1 of 20 and 0 of 9 for run 5), gave the batch check as 0.46% of 12,600 values
against 0.3% by chance on three policy calls, and called the hand "not a cause".

Files: [walk_up/](walk_up/): the runs (`run5-nvidia.json`, `run5-nvidia-single.json`,
`run5-nvidia-handover.json`, `run2-ours.json`, `run2-ours-handover.json`), each one's stances
(`stance-*.json`), the expert and its replay (`expert-nvidia.json`, `replay-nvidia.json`; the
recordings' hashes are in `expert-nvidia-recordings-sha256.txt`), the batch check
(`batch-check.json`; its observations come from one more eight-robot run that kept its first
30 calls' pictures, `run5-nvidia-pictures.json`) and the six recorded layouts
(`run5-nvidia-clips.json`).
