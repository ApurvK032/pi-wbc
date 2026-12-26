# Part D plan: does a more robust controller help the whole task?

**Status: done (2026-12-26, D-078); accepted 2026-12-23 (D-071).** It replaces section 6 of
[STAGE5_DESIGN.md](STAGE5_DESIGN.md). What is run and found is recorded in the decision log.

## 1. The question

In normal conditions no robot fell, and the controller was rarely the likely cause of a failure
(D-070). Part D makes the conditions harder and asks:

1. Under the same scripted expert, does a controller trained with domain randomization solve more
   layouts than one trained without it? How does NVIDIA's compare?
2. Does GR00T on top lose more than the expert does when conditions get harder?

## 2. What changes from the accepted design, and why

- **The comparison needs a different baseline.** The design compares our final controller with
  ours trained without randomization. Those two differ in more than randomization: the final one
  also trained longer, on wider commands, with another speed reward, and sees 25 past steps
  instead of 6 (D-022, D-024, D-026, D-028). The fair partner is the stage 1 student trained by
  the ablation's own recipe with every randomization group on (D-021). It is added.
- **Dropped:** the ideal body; the ablated controllers under GR00T; the no-curriculum
  controllers; the second level of each condition on the validation layouts.
- **GR00T runs in two harder conditions, not four**, chosen by the rule in section 5.

## 3. Controllers

| Controller | Training seeds | Role |
|---|---:|---|
| Ours, all randomization on, ablation recipe | 3 | the fair pair: these two rows |
| Ours, no randomization, ablation recipe | 3 | answer question 1 |
| Ours, final | 3 | what the project ships; seed 1 is the one under GR00T |
| NVIDIA's | 1 released | the outside baseline |

One difference stays inside the fair pair: without randomization the training task is easier, so
those runs reached the full command ranges (level 1.0), the others 0.80 to 0.85.

## 4. Conditions

All at test time; nothing is retrained. The levels are candidates, tried in step 1.

| Condition | How | Candidate levels | Seen in training |
|---|---|---|---|
| Pushes | a kick to the pelvis every 5 s, random direction | 0.5, 1.0, 1.5 m/s | up to 1.5 m/s each way |
| Slippery floor | friction of the feet only | 0.4, 0.2, 0.1 | 0.1 to 1.25 |
| Slow reactions | delay before leg and waist targets apply | 20, 40, 60 ms | up to 20 ms |
| Heavier objects | every object's mass multiplied (0.1-0.5 kg now) | x2, x3, x4 | up to 1 kg per hand |

- **Same kicks for everyone:** times and directions come from the layout's seed.
- **Feet only:** stage 1's friction setting changes the whole robot, hands included. Using it here
  would test the grip, not the walking.
- **Delay over 20 ms is new code.** The present one can hold back only one action.
- **Heavier objects may test the fingers, not the controller.** If most of the added failures in
  step 1 (over half) are missed grasps and drops through both controllers, it is reported from
  step 1 and goes no further.

## 5. Steps

**Step 1: choose the levels.** Development layouts 50000-50095, the expert, our final controller
(seed 1) and NVIDIA's, three levels of four conditions and normal conditions: 26 runs. For each
condition the level whose success, averaged over the two controllers, is closest to 70% is kept.
Averaging keeps the choice from favouring ours. If even the hardest level leaves more than 85%,
harder ones are tried on these layouts. The levels are committed before step 2.

*Second round (D-072).* The first round left two gaps: the mildest kick already cost nearly
everything (14% left) and the heaviest objects nothing (96%). Added on the same layouts, before
anything else runs: kicks of 0.2, 0.3 and 0.4 m/s, friction 0.15, a delay of 50 ms, masses x6 and
x8. The same rule then chooses among all levels, and there is no third round: a condition whose
hardest level still leaves more than 85% keeps that level. The six controllers
of the ablation recipe are also run here in normal conditions, because one of them solved only 3 of
8 layouts. If neither three (all randomization on, or none) averages at least 50%, that recipe
can't do this task, and the fair pair is run in step 2 in normal conditions only.

**Step 2: the expert's grid.** The 256 validation layouts, ten controllers, normal conditions and
the four chosen ones: 50 runs. This answers question 1.

*After step 1 (D-073).* The levels are kicks of 0.2 m/s, friction 0.2, a delay of 50 ms and masses x6.
The ablation recipe's controllers averaged 48% (all randomization on) and 29% (none) in normal
conditions, both under 50%, so those six run in normal conditions only: 26 runs. Question 1 then
needs another pair: the final recipe trained with and without randomization (D-074). It takes the
fair pair's place in section 3 and in the rules of section 6, and adds about 13 h of GPU time.

*After the first main test (D-075).* Our training seed 3 got stuck on the last small turn at the
table. A larger smallest turn command (0.3 rad/s instead of 0.15) is tried on the development
layouts; if it passes D-075's rule, this step is run again with it for every controller.

*Outcome (D-078).* Randomization raises success on all three training seeds with the delay and on the
slippery floor. In normal conditions, with kicks and with heavier objects the seeds disagree.

**Step 3: GR00T.** The two conditions that cost the expert most in step 2 (averaged over our final
seed 1 and NVIDIA's). All four models of D-068, each through its own controller, one pass: 8 runs.
The normal-condition passes exist already.

*Dropped (D-078).* Neither GR00T pair uses the controllers trained without randomization, so this step
could not say what randomization does under GR00T, and the pair on NVIDIA's controller has little left
to lose. Question 2 stays open.

**Step 4: the right arm (no GPU).** Our controller has a known weakness in normal conditions: other
objects are pushed while the arm withdraws. It is in the expert's own recordings (45 of 1,088
episodes through ours, 4 through NVIDIA's; D-046) and in GR00T's hand-over runs (30 against 1;
D-070). Compare the hand's path and the pelvis's sway and heading during the withdrawal: pushed
episodes, clean ones, and the same layouts through NVIDIA's. The outcome is a cause or "not
found". A fix that needs new demonstrations and training is not part of this plan.

*Outcome (D-076): a cause was found. The expert pulls the hand back to a point the arm cannot reach
from the far bin, so the arm flips over; our robot's heading at the bin has the hand still over the
table when it does.*

## 6. How it is judged (fixed before any run)

- **Main number:** success by the shared judge (D-052), with 95% Wilson intervals, on the same 256
  layouts for everyone; differences by the exact paired test.
- **Claim for question 1:** only where all three training seeds with randomization beat their
  partner without it in that condition. Each seed is shown; seeds are not pooled.
- **What 256 layouts can show:** around 70% success, a difference of about 10 points. Smaller ones
  are reported as "no difference shown".
- **Also reported:** falls, and the failure labels per condition.
- **Question 2:** each GR00T model's loss against its own normal passes, beside the expert's loss
  through the same controller. The pair on NVIDIA's controller starts at 25-33%, so it has little
  left to lose: its loss in points is not compared with the other pair's.

Any answer is worth reporting. If randomization changes nothing here, the finding is that this task
does not need it at these levels, although stage 1's kick tests did.

## 7. Work and GPU time

| Step | GPU time | Basis |
|---|---:|---|
| Code, and a check in a running simulation that each condition really applies | under 1 h | one short job |
| 1. Levels, 26 runs of 96 layouts | about 2 h | 256 expert episodes took 9 min (ours) and 13 min (NVIDIA's) on an RTX 4070 |
| 2. Expert's grid, 50 runs of 256 | 8-12 h | the same; the cluster's cards are not timed for this |
| 3. GR00T, 8 runs of 256 | about 8 h | two passes took 1 h 38 min to 2 h 20 min on an A40 (D-068) |
| 4. Right arm | none | existing recordings |
| **Total** | **about 19-23 h** | plus queue time |

Jobs are split into pieces of a few hours, and a piece that is submitted again skips the runs that
are finished.

**If this is too much:** without step 3 it is about 11-15 h, and question 1 is still answered.

## 8. To check before the first job

- The checkpoints of the no-randomization controllers, seeds 2 and 3, are not on the workstation
  (only their exports are). They were trained on the cluster and should be there. If they are gone,
  the exported networks are used.
- The task loads only controllers with 25 past steps and a file named `model_2999.pt`; the
  ablation's have 6 and `model_999.pt`. Both become settings.
- With every condition off, the changed code must give the known results again: 245 of 256 for our
  final seed 1 and 243 for NVIDIA's, within run-to-run noise.

## 9. What comes out

A decision-log entry, one table and one chart (success per condition and controller) on the stage 5
page, two or three sentences and the chart on the front page, and a clip of a robot being pushed
while it does the task.
