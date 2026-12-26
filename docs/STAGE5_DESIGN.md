# Stage 5 design: the failure study and the release

Drafted 2026-12-12 from what stage 4 left (D-065) and accepted the same day with section 9's
choices as listed there (D-066). What is run and found is recorded in the decision log.

## 1. Goal and finish line

The project's question: when the robot fails, which layer is at fault (the VLA or the
controller), and does a more robust controller raise whole-task success? NVIDIA's released
controller is the baseline. Stage 5 is done when:

- every failed episode of the main model on the validation layouts has a cause read from
  recorded simulator state, not only a label, and a table of causes by layer exists;
- the controllers are compared with intervals: ours, ours without randomization, ours without
  the curriculum and NVIDIA's, under the scripted expert in normal and harder conditions, and
  under a VLA wherever a VLA trained through that controller exists;
- the VLA results stand on two training runs of each model, not one;
- the report, the front page and the release (dataset, weights, controller) are out, with a
  licence chosen for what is released.

## 2. What stage 4 left, and what it changed

| | |
|---|---|
| Models | two GR00T N1.6 fine-tunes, each with the controller it was trained through: run 2 with ours (173 of 256 validation layouts, 267 of 384 test layouts), run 5 with NVIDIA's (65 of 256); D-056, D-061 |
| Data | training sets v1 and v2 through our controller, the matched set through NVIDIA's, 241 validation episodes; all rendered and exported at 50 fps |
| Tools | the shared judge (D-052); per-step recordings of a closed-loop run (`vla_eval.py --dump`); the stance measure ([scripts/vla_stance.py](../scripts/vla_stance.py)); the hand-over and snap diagnostics; the batch check |
| Controllers | the stage 1 student on three seeds, its ablations (each randomization group, the curriculum) on three seeds, NVIDIA's Balance and Walk policies under the same commands (D-046) |

Stage 4 changed the plan in four ways:

- **A controller swap under one VLA does not compare controllers.** Each GR00T solves none
  of 256 layouts through the other's controller (D-059 to D-061). A controller can only be
  judged under a VLA that was trained through it. One more such VLA costs about an hour of
  recording, an hour of rendering and export, six hours of an L40S and its evaluations.
- **The same holds for the "ideal body"** of D-032 (a pelvis that follows its commands
  exactly): GR00T reads its leg joints, and an ideal body has none that move. It can sit
  under the expert, not under GR00T.
- **Where the NVIDIA pair fails is known on 32 layouts**: in its walk up to the table. After
  the expert's walk-up it solves 30 of 32 layouts, and the pair on our controller 28 of 32
  (D-062). Snapping weak velocity commands does not help (D-064). Why its walk-up is less
  exact is open.
- **The numbers are noisier than they look.** GR00T's sampling is not seeded, each layout is
  run once, one layout's outcome changes from run to run, and every setup is one training
  run (D-063).

## 3. Part A: repeatable evaluations (first)

Nothing else in stage 5 is run before these are in place. (Done in D-067, which also found
that a seeded run still does not repeat: the simulation differs from run to run. The two
passes below are what deal with that.)

- **A seed for GR00T's sampling**, set when the policy server starts and written into the
  result file.
- **Per-step state from every cluster evaluation**: `--dump` without pictures (under 40 MB
  for 32 episodes before compression), so a failure can be examined without copying a checkpoint home. The
  stance table is made on the cluster and comes home with the result.
- **Each layout twice**, with two sampling seeds: 512 episodes for a 256-layout evaluation.
  It doubles evaluation time (about 35 minutes of an L40S becomes 70) and halves the share of
  a comparison that is sampling noise.
- The batch size is already recorded (D-063).

## 4. Part B: a second training run of each model

Run 2 and run 5 are trained again with another training seed (GR00T's `data.seed`; both used
its default) and nothing else changed: twice six hours of an L40S. Each new model is tested
through its own controller on the 256 validation layouts as in part A.

The comparison of the two pairs then has two runs a side. Each run is reported; layouts are
not pooled across runs as if they were independent.

## 5. Part C: where the main model fails

**Data.** Run 2, both training runs, on the 256 validation layouts with per-step state. The
test layouts stay single-use: D-056's 267 of 384 stands as the test number, and no second
test run is made.

**Phases**, cut from state with the same rules for a policy and for the expert: the walk-up
(until an arm comes up), the reach and grasp (until the target is lifted), the carry (until
the hand opens over a bin), the placement and retract.

**For each failed episode**: the phase it failed in, and what was off when that phase began:
the stance (D-062's measure), the hand's distance from the target at its lowest point, the
stance at the bin.

**The layer rule** (proposed; thresholds are fixed from the expert's recordings before any
GR00T failure is looked at):

- the controller's, if the robot fell, if the base moved while it was commanded to stand by
  more than the expert's runs ever show, or if a firm command was tracked outside the range
  seen under the expert;
- the VLA's otherwise: the controller did what it was told, and the commands put the robot or
  the hand in the wrong place, or named the wrong object or bin.

**Two tests that move a layer instead of labelling it**, on all 256 layouts:

- the expert's walk-up, then the policy (D-062's test at full size, for both pairs; done in
  D-069, for all four models: the gap between the pairs is gone);
- the policy's walk-up, then the expert for the rest: can a perfect manipulator still solve
  the layout from where the policy stopped? This needs the expert to start mid-episode from
  the robot's current place, which it cannot do yet. Optional: built only if the first test
  leaves the walk-up's share unclear.

**Out:** a table of failures by phase and layer with intervals, and a clip of each kind.

## 6. Part D: the controller comparison

**Replaced by [STAGE5_PART_D.md](STAGE5_PART_D.md) (D-071).** The text below is the first plan.

**D1, under the scripted expert.** The expert reads the true state and adapts to whatever is
under it, so there is no mismatch. Low levels: ours (three seeds), ours without randomization
(three seeds), ours without the curriculum (three seeds), NVIDIA's. Layouts: the 256
validation layouts. The ideal body is built last and only for these rows (about a day): it
shows how many of the expert's own failures no controller could avoid.

**D2, harder conditions**, at test time only, nothing retrained:

| Condition | How | Levels |
|---|---|---|
| Heavier objects | the layout's object masses (0.1-0.5 kg) multiplied | two |
| Slippery floor | the floor's friction lowered (1.0 nominal) | two |
| Pushes | stage 1's velocity kicks on the pelvis during the episode | two |
| Sensor delay | stage 1's action latency | two |

The task is stage 1's student task with every randomization switched off, so pushes, delay
and friction come from stage 1's own event terms. The levels are chosen on development
layouts (50000-50095) so that the full controller under the expert still mostly succeeds at
the mild one, and are fixed before the validation layouts are run.

**D3, under a VLA.** The two pairs (run 2 with ours, run 5 with NVIDIA's; both training runs
of each) in normal conditions and at the harder level of each condition. This says whether
the pair on the more robust controller holds up better.

Our ablated controllers have no VLA of their own. Run 2 is tried through them on 32 layouts
first. If it solves about as many as through its own controller, the comparison under the
harder conditions is run; if it does not, the pilot is reported as one more case of D-059 and
the question "does randomization help a learned policy" is answered only under the expert.
No VLA is trained per ablated controller.

**D4, MuJoCo.** Stage 1's bench already carries the controller to MuJoCo (walking, turning,
kicks). The pick-and-place task is not ported: a limit to state, not work for stage 5.

## 7. Part E: report and release

- **Report**: `results/stage5/README.md` with the tables, and a short `docs/REPORT.md` that
  states the question, the method, the answer and the limits in a few pages. The front page
  gets the answer and two or three clips.
- **Release on Hugging Face** (held back until now by an earlier decision): the dataset
  (training set v2, validation, NVIDIA's matched set), the GR00T checkpoints (both training
  runs of each pair) and the controller's export. A licence is chosen first. The repository
  is "all rights reserved"; fine-tuned GR00T weights fall under NVIDIA's Open Model License,
  whose terms for derived weights are checked before anything is uploaded. Uploads are made
  by the owner.

## 8. Compute and order

| Step | Where | Time |
|---|---|---|
| A: seeding, per-step state on the cluster, two passes | workstation, then one test job | half a day |
| B: two training runs and their evaluations | cluster, L40S | 12 h training, about 5 h evaluations, plus queue |
| C: expert recordings through NVIDIA's controller on the validation layouts; hand-over runs for both pairs; the attribution tables | workstation 10 min; cluster about 5 h | two days |
| D1, D2: the conditions in the task; the expert under 10 controllers in normal conditions and at each condition's harder level | one day of work; about 7 h of a cluster GPU (no VLA needed) | two days |
| D3: both pairs, both training runs, five conditions, one pass | cluster, about 12 h of an L40S | waiting |
| E: report, front page, release | workstation | two days |

About a week and a half, most of it queue time. Parts B and D1 can wait in the queue while
part C is worked on.

## 9. The choices, as accepted (D-066)

1. The test layouts stay single-use, and stage 5's tables are on validation (levels chosen on
   development layouts).
2. A second training run of run 2 and run 5 (12 h of an L40S and evaluations).
3. Every layout is evaluated twice (evaluation time doubles).
4. Ablated controllers under a VLA: the 32-layout pilot only, no VLA per controller.
5. The ideal body is built last, for the expert's rows, and dropped if time is short.
6. The four harder conditions at two levels each, as in the plan.
7. No MuJoCo port of the task.
8. What is released and under which licence is decided at the end, before any upload.
9. The expert's controller grid runs on the cluster (about 7 h).

## 10. Risks

- **The two training runs may disagree.** Then the gap between the pairs is not established,
  and that is the result to report.
- **The harder conditions may floor every controller or none.** The development sweep is
  there to find levels that separate them; if none does, that is reported.
- **Queue time** at low priority on the cluster.
- **Licence terms** may limit what can be released.
