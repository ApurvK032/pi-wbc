# Stage 4 results: the VLA on top

Stage 4 fine-tunes a vision-language-action model on stage 3's demonstrations and tests it in
closed loop (draft plan: [STAGE4_DESIGN.md](../../docs/STAGE4_DESIGN.md)). Every result file in
this folder records the commit, package versions and GPU it came from.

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
3.5-4.3 s (median 4.24 s over training set v1's 1,010 successes), so objects pushed while the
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
judged alike, agree within noise (33 episodes against 35, p = 0.90): the loop adds no loss. Two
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
  expert's pushes look like chance in a run more than a property of a layout.
- GR00T's 110 failures on layouts the expert solves: 45 `knocked_other`, 31 `timed_out`, 17
  `knocked`, 12 `missed_grasp`, 4 `dropped`, 1 `wrong_bin`.

File: [judge/expert-test-60384-60767.json](judge/expert-test-60384-60767.json).
