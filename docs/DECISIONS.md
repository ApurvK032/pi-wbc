# Decision log

Each entry says what was decided, why, and what it costs. Entries are numbered D-NNN and never
deleted; a later entry that replaces one says so, and the old one is marked superseded.

**Index** (stage 0: D-001 to D-011; stage 1: D-012 to D-029; stage 3: D-030 to D-051, with
D-039 and D-040 correcting stage 1's MuJoCo bench and D-051 stage 3's benches and statements;
stage 4: D-052 onwards; open
items at the [end](#open-items)):

| Decision | What | Date |
|---|---|---|
| [D-001](#d-001-robot-is-the-unitree-g1-29-dof-2026-10-28) | Robot is the Unitree G1, 29 DoF | 2026-10-28 |
| [D-002](#d-002-train-in-isaac-lab-30-newton-backend-check-transfer-in-mujoco-2026-10-28) | Train in Isaac Lab 3.0 (Newton backend), check transfer in MuJoCo | 2026-10-28 |
| [D-003](#d-003-tooling-is-uv-python-312-ruff-pytest-pre-commit-2026-10-28) | Tooling is uv, Python 3.12, ruff, pytest, pre-commit | 2026-10-28 |
| [D-004](#d-004-nvidias-gr00t-whole-body-controller-is-the-baseline-2026-10-28) | NVIDIA's GR00T whole-body controller is the baseline | 2026-10-28 |
| [D-005](#d-005-every-result-file-carries-provenance-2026-10-28) | Every result file carries provenance | 2026-10-28 |
| [D-006](#d-006-isaac-lab-is-installed-as-a-wheel-into-the-project-environment-2026-10-28) | Isaac Lab is installed as a wheel into the project environment | 2026-10-28 |
| [D-007](#d-007-stage-0-bench-policy-uses-the-29-dof-g1-with-dex3-hands-2026-10-28) | Stage 0 bench policy uses the 29-DoF G1 with Dex3 hands | 2026-10-28 |
| [D-008](#d-008-sim-to-sim-protocol-2026-10-28) | Sim-to-sim protocol (amended by D-040) | 2026-10-28 |
| [D-009](#d-009-cluster-runs-use-an-apptainer-container-and-the-workstations-lockfile-2026-10-28) | Cluster runs use an Apptainer container and the workstation's lockfile | 2026-10-28 |
| [D-010](#d-010-gait-measures-in-the-mujoco-evaluation-2026-10-28) | Gait measures in the MuJoCo evaluation | 2026-10-28 |
| [D-011](#d-011-training-changes-are-compared-against-the-run-to-run-spread-2026-10-28) | Training changes are compared against the run-to-run spread | 2026-10-28 |
| [D-012](#d-012-stage-1-controller-interface-follows-nvidias-decoupled-wbc-2026-10-29) | Stage 1 controller interface follows NVIDIA's Decoupled WBC | 2026-10-29 |
| [D-013](#d-013-hands-are-dex3-2026-10-29) | Hands are Dex3 | 2026-10-29 |
| [D-014](#d-014-gr00t-n16-for-stage-4-2026-10-29) | GR00T N1.6 for stage 4 | 2026-10-29 |
| [D-015](#d-015-stage-1-scope-and-compute-2026-10-29) | Stage 1 scope and compute | 2026-10-29 |
| [D-016](#d-016-slip-is-measured-at-the-soles-floor-contacts-2026-10-29) | Slip is measured at the sole's floor contacts | 2026-10-29 |
| [D-017](#d-017-how-step-2-carries-out-the-body-and-arm-commands-2026-10-30) | How step 2 carries out the body and arm commands | 2026-10-30 |
| [D-018](#d-018-how-step-3-randomizes-and-how-its-groups-are-switched-off-2026-10-30) | How step 3 randomizes, and how its groups are switched off | 2026-10-30 |
| [D-019](#d-019-the-student-trains-at-its-teachers-curriculum-level-held-fixed-2026-10-31) | The student trains at its teacher's curriculum level, held fixed (warm-up added by D-021) | 2026-10-31 |
| [D-020](#d-020-the-two-ablation-configurations-that-are-not-randomization-2026-10-31) | The two ablation configurations that are not randomization | 2026-10-31 |
| [D-021](#d-021-the-student-warms-up-to-its-teachers-level-over-300-iterations-2026-10-31) | The student warms up to its teacher's level over 300 iterations | 2026-10-31 |
| [D-022](#d-022-a-narrow-speed-tracking-reward-at-weight-05-fixes-the-speed-miss-2026-11-01) | A narrow speed-tracking reward at weight 0.5 fixes the speed miss | 2026-11-01 |
| [D-023](#d-023-test-the-controller-on-isaac-sims-physx-as-a-second-physics-engine-2026-11-01) | Test the controller on Isaac Sim's PhysX as a second physics engine | 2026-11-01 |
| [D-024](#d-024-take-the-b2-teachers-on-to-the-full-command-ranges-before-distilling-2026-11-01) | Take the B2 teachers on to the full command ranges before distilling (lengthened by D-028) | 2026-11-01 |
| [D-025](#d-025-all-rights-reserved-and-a-map-for-the-old-commit-hashes-2026-11-01) | All rights reserved, and a map for the old commit hashes | 2026-11-01 |
| [D-026](#d-026-the-student-sees-the-last-25-control-steps-05-s-2026-11-02) | The student sees the last 25 control steps (0.5 s) | 2026-11-02 |
| [D-027](#d-027-the-narrow-turning-reward-stays-off-2026-11-02) | The narrow turning reward stays off | 2026-11-02 |
| [D-028](#d-028-train-the-full-range-teachers-7000-iterations-instead-of-1000-2026-11-03) | Train the full-range teachers 7000 iterations instead of 1000 | 2026-11-03 |
| [D-029](#d-029-stage-1-closes-with-the-turning-target-met-on-one-seed-of-three-2026-11-03) | Stage 1 closes with the turning target met on one seed of three (amended by D-040: met on none) | 2026-11-03 |
| [D-030](#d-030-stage-3-before-stage-2-2026-11-03) | Stage 3 before stage 2 | 2026-11-03 |
| [D-031](#d-031-newtons-renderer-for-the-demonstrations-recorded-as-states-and-rendered-afterwards-2026-11-03) | Newton's renderer for the demonstrations, recorded as states and rendered afterwards | 2026-11-03 |
| [D-032](#d-032-the-perfect-layer-grid-for-stage-5-and-demonstrations-recorded-with-our-controller-2026-11-03) | The perfect-layer grid for stage 5, and demonstrations recorded with our controller (amended by D-051) | 2026-11-03 |
| [D-033](#d-033-dex3-confirmed-for-gr00t-n16-hands-move-between-open-and-closed-poses-2026-11-03) | Dex3 confirmed for GR00T N1.6; hands move between open and closed poses | 2026-11-03 |
| [D-034](#d-034-the-grasp-a-side-grasp-from-above-round-objects-4-physics-substeps-2026-11-03) | The grasp: a side grasp from above, round objects, 4 physics substeps (amended by D-051) | 2026-11-03 |
| [D-035](#d-035-the-task-one-table-three-round-objects-two-bins-frozen-seed-ranges-2026-11-03) | The task: one table, three round objects, two bins, frozen seed ranges (amended by D-041 and D-051) | 2026-11-03 |
| [D-036](#d-036-the-scripted-expert-a-state-machine-over-the-true-state-no-retries-2026-11-03) | The scripted expert: a state machine over the true state, no retries (amended by D-051) | 2026-11-03 |
| [D-037](#d-037-the-dataset-1000-episodes-per-controller-head-camera-replay-check-2026-11-03) | The dataset: 1,000 episodes per controller, head camera, replay check (amended by D-042, D-048 and D-051) | 2026-11-03 |
| [D-038](#d-038-the-g1s-heel-contact-spheres-at-unitrees-urdf-position-from-stage-3-on-2026-11-03) | The G1's heel contact spheres at Unitree's URDF position from stage 3 on (amended by D-051) | 2026-11-03 |
| [D-039](#d-039-erratum-on-menageries-model-the-mujoco-benchs-feet-stood-on-friction-06-2026-11-03) | Erratum: on Menagerie's model the MuJoCo bench's feet stood on friction 0.6 (amended by D-040) | 2026-11-03 |
| [D-040](#d-040-seven-more-mujoco-bench-fixes-and-stage-1s-bench-numbers-rerun-on-the-fixed-bench-2026-11-04) | Seven more MuJoCo-bench fixes, and stage 1's bench numbers rerun on the fixed bench | 2026-11-04 |
| [D-041](#d-041-the-experts-hand-choice-retract-and-success-rule-and-its-official-test-range-2026-11-04) | The expert's hand choice, retract and success rule, and its official test range (amended by D-051) | 2026-11-04 |
| [D-042](#d-042-the-replay-check-tests-each-episodes-first-second-and-the-training-sets-seeds-2026-11-04) | The replay check tests each episode's first second, and the training set's seeds (amended by D-051) | 2026-11-04 |
| [D-043](#d-043-how-the-head-camera-video-is-rendered-and-randomized-2026-11-04) | How the head-camera video is rendered and randomized (lens amended by D-044, speed by D-051) | 2026-11-04 |
| [D-044](#d-044-the-head-cameras-lens-is-87-degrees-wide-2026-11-04) | The head camera's lens is 87 degrees wide | 2026-11-04 |
| [D-045](#d-045-the-datasets-export-format-gr00t-flavoured-lerobot-v21-and-lerobot-v30-2026-11-04) | The dataset's export format: GR00T-flavoured LeRobot v2.1, and LeRobot v3.0 | 2026-11-04 |
| [D-046](#d-046-nvidias-controller-as-the-tasks-low-level-2026-11-04) | NVIDIA's controller as the task's low level, and its matched set (amended by D-051) | 2026-11-04 |
| [D-047](#d-047-training-set-v2-and-a-validation-set-2026-11-04) | Training set v2 and a validation set (amended by D-051) | 2026-11-04 |
| [D-048](#d-048-50-frames-per-second-versions-of-the-datasets-2026-11-04) | 50 frames-per-second versions of the datasets (amended by D-051 and D-052) | 2026-11-04 |
| [D-049](#d-049-results-record-the-code-their-run-started-with-2026-11-04) | Results record the code their run started with (amended by D-051) | 2026-11-04 |
| [D-050](#d-050-stage-3-closes-2026-11-04) | Stage 3 closes (amended by D-051) | 2026-11-04 |
| [D-051](#d-051-stage-3-reviewed-before-its-merge-the-bench-scenes-physics-and-corrections-2026-11-04) | Stage 3 reviewed before its merge: the bench scenes' physics, and corrections | 2026-11-04 |
| [D-052](#d-052-one-judge-for-the-expert-the-replay-check-and-the-evaluation-loop-2026-11-04) | One judge for the expert, the replay check and the evaluation loop | 2026-11-04 |
| [D-053](#d-053-gr00t-n16s-first-fine-tune-the-smoke-run-and-the-first-full-runs-settings-2026-11-04) | GR00T N1.6's first fine-tune: the smoke run, and the first full run's settings | 2026-11-04 |
| [D-054](#d-054-gr00ts-first-closed-loop-test-drifting-relative-arm-targets-and-the-evaluation-loops-sun-2026-11-07) | GR00T's first closed-loop test: drifting relative arm targets, and the evaluation loop's sun | 2026-11-07 |
| [D-055](#d-055-run-2-hung-when-the-clusters-home-directory-filled-up-and-was-resumed-from-checkpoint-4000-2026-11-09-written-up-2026-12-11) | Run 2 hung when the cluster's home directory filled up, and was resumed from checkpoint 4,000 | 2026-11-09 |
| [D-056](#d-056-run-2-absolute-arm-targets-end-the-drift-and-checkpoint-20000-solves-695-of-the-test-layouts-2026-11-12-written-up-2026-12-11) | Run 2: absolute arm targets end the drift, and checkpoint 20,000 solves 69.5% of the test layouts | 2026-11-12 |
| [D-057](#d-057-the-expert-again-on-the-test-layouts-under-the-shared-judge-beside-gr00t-layout-by-layout-2026-12-11) | The expert again on the test layouts, under the shared judge, beside GR00T layout by layout | 2026-12-11 |
| [D-058](#d-058-run-3-twice-the-demonstrations-and-no-gain-shown-2026-12-11) | Run 3: twice the demonstrations, and no gain shown | 2026-12-11 |
| [D-059](#d-059-through-nvidias-controller-gr00t-never-reaches-its-joint-readings-not-its-picture-2026-12-11) | Through NVIDIA's controller GR00T never reaches: its joint readings, not its picture | 2026-12-11 |
| [D-060](#d-060-run-4-without-leg-and-waist-readings-gr00t-sometimes-works-through-nvidias-controller-and-worse-through-ours-2026-12-12) | Run 4: without leg and waist readings GR00T sometimes works through NVIDIA's controller, and worse through ours | 2026-12-12 |
| [D-061](#d-061-run-5-gr00t-trained-on-nvidias-controllers-demonstrations-solves-25-through-it-and-none-through-ours-2026-12-12) | Run 5: GR00T trained on NVIDIA's controller's demonstrations solves 25% through it and none through ours | 2026-12-12 |
| [D-062](#d-062-run-5-fails-in-its-walk-up-to-the-table-from-the-experts-stance-it-solves-30-of-32-layouts-2026-12-12) | Run 5 fails in its walk up to the table: from the expert's stance it solves 30 of 32 layouts (amended by D-063) | 2026-12-12 |
| [D-063](#d-063-stage-4-audited-corrections-to-d-057-to-d-062-2026-12-12) | Stage 4 audited: corrections to D-057 to D-062 | 2026-12-12 |
| [D-064](#d-064-snapping-gr00ts-weak-velocity-commands-does-not-tighten-its-walk-up-2026-12-12) | Snapping GR00T's weak velocity commands does not tighten its walk-up | 2026-12-12 |
| [D-065](#d-065-stage-4-closes-with-gr00t-n16-π05-moves-to-the-end-2026-12-12) | Stage 4 closes with GR00T N1.6; π0.5 moves to the end | 2026-12-12 |
| [D-066](#d-066-stage-5s-design-is-accepted-2026-12-12) | Stage 5's design is accepted | 2026-12-12 |
| [D-067](#d-067-evaluations-get-a-sampling-seed-two-passes-and-every-steps-state-the-same-seed-does-not-make-a-run-repeat-2026-12-12) | Evaluations get a sampling seed, two passes and every step's state; the same seed does not make a run repeat | 2026-12-12 |
| [D-068](#d-068-the-gap-between-the-two-pairs-holds-on-a-second-training-run-and-where-the-robot-stands-explains-it-on-all-256-layouts-2026-12-13) | The gap between the two pairs holds on a second training run, and where the robot stands explains it on all 256 layouts | 2026-12-13 |
| [D-069](#d-069-given-the-experts-walk-up-the-gap-between-the-two-pairs-is-gone-and-slightly-reversed-on-all-256-layouts-2026-12-23) | Given the expert's walk-up, the gap between the two pairs is gone, and slightly reversed, on all 256 layouts | 2026-12-23 |
| [D-070](#d-070-most-failures-start-in-gr00ts-walk-to-the-table-no-robot-fell-and-the-controller-mostly-behaves-as-it-does-under-the-expert-2026-12-23) | Most failures start in GR00T's walk to the table; no robot fell, and the controller mostly behaves as it does under the expert | 2026-12-23 |
| [D-071](#d-071-part-ds-plan-is-accepted-with-a-fair-partner-for-the-controller-without-randomization-2026-12-23) | Part D's plan is accepted, with a fair partner for the controller without randomization | 2026-12-23 |
| [D-072](#d-072-a-second-round-of-part-ds-levels-and-a-pilot-of-the-fair-pair-2026-12-23) | A second round of part D's levels, and a pilot of the fair pair | 2026-12-23 |
| [D-073](#d-073-part-ds-levels-and-the-ablation-recipe-drops-out-of-the-harder-conditions-2026-12-23) | Part D's levels, and the ablation recipe drops out of the harder conditions | 2026-12-23 |
| [D-074](#d-074-train-the-final-recipe-without-randomization-as-part-ds-fair-pair-2026-12-23) | Train the final recipe without randomization, as part D's fair pair | 2026-12-23 |
| [D-075](#d-075-the-main-tests-first-results-and-a-test-of-a-larger-smallest-turn-2026-12-24) | The main test's first results, and a test of a larger smallest turn | 2026-12-24 |
| [D-076](#d-076-why-our-robots-arm-pushes-other-objects-as-it-withdraws-2026-12-24) | Why our robot's arm pushes other objects as it withdraws | 2026-12-24 |
| [D-077](#d-077-the-main-test-is-run-again-with-the-larger-smallest-turn-2026-12-24) | The main test is run again with the larger smallest turn | 2026-12-24 |
| [D-078](#d-078-randomization-decides-the-task-under-delay-and-on-a-slippery-floor-not-elsewhere-2026-12-26) | Randomization decides the task under delay and on a slippery floor, not elsewhere | 2026-12-26 |
| [D-079](#d-079-the-next-experiment-teach-gr00t-to-correct-a-bad-stop-if-the-recordings-show-that-it-matters-2026-12-26) | The next experiment: teach GR00T to correct a bad stop, if the recordings show that it matters | 2026-12-26 |
| [D-080](#d-080-the-recordings-pass-their-gate-the-pilot-sends-the-expert-to-gr00ts-own-wrong-stops-2026-12-26) | The recordings pass their gate; the pilot sends the expert to GR00T's own wrong stops | 2026-12-26 |
| [D-081](#d-081-the-first-pilot-says-stop-a-second-one-measures-what-a-wrong-stop-costs-2026-12-26) | The first pilot says stop; a second one measures what a wrong stop costs | 2026-12-26 |
| [D-082](#d-082-the-second-pilot-passes-the-training-data-is-the-correction-alone-2026-12-26) | The second pilot passes; the training data is the correction alone | 2026-12-26 |
| [D-083](#d-083-checks-before-the-training-how-gr00t-stood-how-a-correction-ends-and-what-is-drawn-2026-12-26) | Checks before the training: how GR00T stood, how a correction ends, and what is drawn | 2026-12-26 |
| [D-084](#d-084-gr00t-leans-at-its-wrong-stops-the-corrections-end-almost-like-the-demonstrations-2026-12-26) | GR00T leans at its wrong stops; the corrections end almost like the demonstrations | 2026-12-26 |
| [D-085](#d-085-the-end-of-the-clips-is-judged-joint-by-joint-and-by-size-on-the-clips-themselves-2026-12-26) | The end of the clips is judged joint by joint, and by size, on the clips themselves | 2026-12-26 |
| [D-086](#d-086-the-1000-corrections-are-made-and-two-trainings-use-them-2026-12-26) | The 1,000 corrections are made, and two trainings use them | 2026-12-26 |
| [D-087](#d-087-how-the-new-models-are-compared-with-the-old-ones-fixed-before-they-are-trained-2026-12-26) | How the new models are compared with the old ones, fixed before they are trained | 2026-12-26 |
| [D-088](#d-088-the-trainings-run-in-two-parts-and-the-remaining-jobs-may-use-either-kind-of-gpu-2026-12-28) | The trainings run in two parts, and the remaining jobs may use either kind of GPU | 2026-12-28 |
| [D-089](#d-089-validation-passed-the-corrected-models-solve-6-points-more-so-the-test-is-run-2026-12-29) | Validation passed: the corrected models solve 6 points more, so the test is run | 2026-12-29 |
| [D-090](#d-090-the-test-confirms-it-correction-clips-raise-gr00ts-success-by-8-points-2026-12-30) | The test confirms it: correction clips raise GR00T's success by 8 points | 2026-12-30 |
| [D-091](#d-091-the-gain-came-from-the-walk-wrong-stops-fell-from-23-to-7-so-what-is-left-is-the-arms-work-2026-12-31) | The gain came from the walk: wrong stops fell from 23% to 7%, so what is left is the arm's work | 2026-12-31 |
| [D-092](#d-092-why-gr00t-knocks-other-objects-over-the-check-and-how-it-will-be-read-2026-12-31) | Why GR00T knocks other objects over: the check, and how it will be read | 2026-12-31 |
| [D-093](#d-093-gr00t-does-not-know-which-hand-to-use-and-it-copied-the-experts-bad-withdrawal-2026-12-31) | GR00T does not know which hand to use, and it copied the expert's bad withdrawal | 2026-12-31 |
| [D-094](#d-094-the-camera-test-can-the-picture-show-which-hand-to-use-and-how-it-will-be-read-2027-01-01) | The camera test: can the picture show which hand to use, and how it will be read | 2027-01-01 |
| [D-095](#d-095-the-camera-test-passed-the-picture-shows-which-hand-to-use-and-gr00t-ignores-a-hand-named-in-words-2027-01-01) | The camera test passed: the picture shows which hand to use, and GR00T ignores a hand named in words | 2027-01-01 |
| [D-096](#d-096-the-hand-goes-into-the-instruction-the-data-the-reader-the-steering-test-and-the-rules-2027-01-01) | The hand goes into the instruction: the data, the reader, the steering test and the rules | 2027-01-01 |

## D-001: Robot is the Unitree G1, 29 DoF (2026-10-28)

- **What:** a Unitree G1 with 29 body joints. Hands default to Dex3 (three fingers); the final
  hand choice is made before stage 3 (see open items).
- **Why:** the best-supported humanoid in open tooling: Isaac Lab assets and tasks, MuJoCo
  models, GR00T N1.6 support, NVIDIA's G1 whole-body controller (the baseline) and retargeted
  human motion data.
- **Rejected:** Apptronik Apollo. Almost no public tooling, no GR00T support and no retargeted
  motion data.
- **Cost:** none beyond being one robot among many; results are G1-specific.

## D-002: Train in Isaac Lab 3.0 (Newton backend), check transfer in MuJoCo (2026-10-28)

- **What:** train in Isaac Lab 3.0 on the Newton physics backend (NVIDIA Warp). Check transfer
  by running the exported ONNX policy in plain MuJoCo at the same control rate and conventions.
- **Why:** headless Newton simulation needs neither Isaac Sim nor RTX hardware, so the same code
  runs on a 12 GB RTX 4070 and on cluster GPUs. MuJoCo is the common open evaluation simulator
  for G1 policies.
- **Cost:** Newton support is new in 3.0. Both built-in G1 velocity tasks
  (`Isaac-Velocity-Flat-G1`, `Isaac-Velocity-Rough-G1`) default to Newton, so rough terrain
  doesn't need PhysX (checked in the v3.0.0 source). Newton's default solver is MuJoCo-Warp,
  which shares its contact model with MuJoCo, so a Newton → MuJoCo check is a smaller gap than
  PhysX → MuJoCo. Stage 1 must state which solver trained each policy, and a PhysX-trained run
  is a candidate for a harder transfer test. All transfer claims are sim-to-sim, never
  sim-to-real.

## D-003: Tooling is uv, Python 3.12, ruff, pytest, pre-commit (2026-10-28)

- **What:** one uv-managed project on Python 3.12; ruff for lint and format; pytest; pre-commit
  runs ruff from the project environment so there is one ruff version (from `uv.lock`).
- **Why:** Python 3.12 is what Isaac Lab 3.0 targets; uv gives a lockfile and fast installs on
  both the workstation and the cluster.
- **Cost:** none notable.

## D-004: NVIDIA's GR00T whole-body controller is the baseline (2026-10-28)

- **What:** NVIDIA GR00T-WholeBodyControl ("Decoupled WBC": RL lower body, IK upper body) is the
  controller our own is compared against, under the same VLA and command interface.
- **Why:** it is the controller GR00T N1.5 / N1.6 is used with on the G1, so it is the natural
  reference.
- **Cost:** some of its training scripts are not released, so it is compared as a released
  checkpoint and can't be retrained under our randomizations. Its weights are under the NVIDIA
  Open Model License, which must be checked before anything built on them is redistributed.

## D-005: Every result file carries provenance (2026-10-28)

- **What:** result files are written through `pi_wbc.provenance.save_json`, which adds the git
  commit and dirty flag, Python and package versions, host, and GPU name, driver and memory.
- **Why:** any number in the README must trace back to the code and machine that produced it.
- **Cost:** a few lines per result script.

## D-006: Isaac Lab is installed as a wheel into the project environment (2026-10-28)

- **What:** `isaaclab==3.0.0` from NVIDIA's package index and torch 2.11.0 built for CUDA 13.0
  from PyTorch's index, in the `sim` dependency group of this project's uv environment (on by
  default). No Isaac Lab source clone and no Isaac Sim.
- **Why:** one environment and one lockfile for our code and Isaac Lab, identical on the
  workstation and the cluster. The 3.0.0 wheel bundles the task packages, rsl-rl and the
  `isaaclab train` / `isaaclab play` commands. Both extra indexes are explicit, so each serves
  only the packages pinned to it and everything else comes from PyPI.
- **Cost:** about 3.8 GB to download. Isaac Lab's `scripts/` folder is not in the wheel, so we
  use the `isaaclab` command and our own scripts. Rendering with Isaac Sim 6.2 needs a separate
  install with Isaac Lab's dependency overrides (later, on the cluster).

## D-007: Stage 0 bench policy uses the 29-DoF G1 with Dex3 hands (2026-10-28)

- **What:** task `PiWbc-G1-Flat-Stage0` (`src/pi_wbc/tasks/g1_flat_stage0.py`): Isaac Lab's
  built-in G1 flat velocity task moved onto `G1_29DOF_CFG` (29 body joints + 14 Dex3 hand
  joints). The policy sees and drives the 29 body joints; the hands are held at a fixed pose.
  Every joint uses a simulator-side PD controller with moderate, Unitree-style gains (legs
  100-150, ankles 40, waist 200, arms 40, wrists 20 N·m/rad). Default pose: Menagerie's
  standing pose for arms and hands, knees slightly bent. Rewards, commands and randomization
  stay as in the built-in task.
- **Why:** the built-in G1 tasks use an older 37-joint G1 that no MuJoCo model matches.
  Simulator-side PD is what MuJoCo position actuators reproduce exactly, which keeps the
  sim-to-sim comparison clean. `G1_29DOF_CFG`'s own gains (3000-5000 on arms and waist) are
  meant for an upper body steered by IK, not for walking.
- **Cost:** this is a bench policy, not the project's controller: stage 1 replaces its rewards,
  actuator model and randomization.

## D-008: Sim-to-sim protocol (2026-10-28)

- **What:** `pi-wbc-export` writes, from the live Isaac Lab environment, the ONNX policy,
  `policy_io.json` (joint order, default pose, gains, armature, effort limits, observation
  layout, timing, solver settings) and the MuJoCo model Newton builds for the task. It also
  checks that ONNX and PyTorch give the same actions on a rollout. `pi-wbc-sim2sim` then runs
  the policy in plain MuJoCo on two models:
  - **newton**: Newton's own exported model, i.e. the same robot description as training. Any
    gap here comes from the simulator (MuJoCo's collision detection and CPU solver instead of
    Newton's collision pipeline and MuJoCo-Warp).
  - **menagerie**: MuJoCo Menagerie's `g1_with_hands.xml`, an independently maintained
    description of the same robot. The extra gap here comes from the robot description.

  Both get the training's PD gains, armature, effort limits, 2.5 ms step (Newton runs 2
  substeps per 5 ms physics step), implicit-fast integrator, solver iterations and floor
  friction 1.0 (on Menagerie's model the feet had 0.6 until D-039 corrected it). Evaluation: 6 fixed velocity commands inside the training ranges, seeded
  starts (joint offsets ±0.05 rad, random heading, base velocity ±0.1 m/s), 20 s episodes. A
  fall is the torso touching the floor (Isaac Lab's termination) or the pelvis below 0.35 m.
  Tracking error is measured after 2 s, as the training rewards measure it. Fall rates carry
  95% Wilson intervals.
- **Why:** reading conventions from the live environment avoids hand-copied joint orders and
  gains, the usual source of sim-to-sim bugs. The two targets separate simulator effects from
  model-description effects. Unit tests pin down the frame conventions (centre-of-mass base
  velocity in the pelvis frame, quaternion order, projected gravity, action mapping).
- **Cost:** MuJoCo has no joint velocity limits, so those are not enforced on the MuJoCo side.
  No sensor noise, delay or pushes yet; stage 1 adds them.
- **Amended by D-040 (2026-11-04):** the bench reads the end of each policy step (`mj_forward`
  after the physics steps), every geom has contact priority 0 as in Newton's training model,
  episodes with kicks run 23 s, and the 20 ms delay holds only the joints the policy drives.

## Findings (stage 0)

- **Friction on Newton:** Newton's MuJoCo-Warp solver uses the larger of the two touching
  surfaces' friction (like MuJoCo) and ignores Isaac Lab's `friction_combine_mode`. Isaac Lab's
  ground has friction 1.0, so randomizing the robot's friction below 1.0 has no effect. Stage 1
  sets the ground low and randomizes the robot's friction instead. (Read from Newton's code;
  seen in a running simulation in stage 1, D-018.)
- **Isaac's G1 hands:** in Isaac Lab's 29-DoF G1 model, the left palm weighs 0.161 kg and the
  right 0.373 kg. Menagerie's hands are symmetric. This accounts for the whole 0.21 kg
  total-mass difference between the two models (34.18 vs 34.39 kg).
- **Foot contact:** both models touch the ground with four 5 mm spheres per foot, but
  Menagerie's heel spheres sit 3 cm further back (x = −0.05 vs −0.02 m), giving a longer
  support area.
- Joint limits agree to 1e-5 rad. Joint order differs only within the hands; joints are matched
  by name.
- **Bench policy gait:** with the built-in rewards, PPO learns a fast, low shuffle: about 11
  steps/s of 8 cm, 2-3 cm foot lift, ankles moving at about 0.3 m/s in stance (0.14 m/s of
  slip at the sole, D-016), nearly straight
  knees, no arm swing (measured in MuJoCo at 1 m/s; all 13 runs of the setup do this, see
  `results/stage0/README.md` part 4). Stage 1's rewards
  must shape the gait: a stepping rhythm of about 1.5-2 steps/s, swing-foot clearance, stronger
  slip and energy penalties, arm swing. Its evaluation reports step rate, step length, foot
  lift and slip.
- **Cluster queue:** the interactive GPU partition used so far runs one job per user at a time
  (`AssocMaxJobsLimit`).
- **Training is not bit-reproducible.** Runs with the same seed, even on the same node, export
  different policies. Across 13 runs of the stage 0 setup, some measures spread widely: time
  with both feet down 11-57%, turn-in-place error 0.12-0.80 rad/s.
- **Newton's exported MJCF differs from Menagerie in contact settings:** every geom has a 1 cm
  `gap` (MuJoCo then lists force-free contacts up to 2 cm apart), and contacts are stiffer
  (time constant 1.8 ms requested, raised by MuJoCo to 5 ms, vs Menagerie's default 20 ms).
- **Isaac Lab holds undriven joints at 0.** Joints that no action term drives keep a PD
  target of 0 unless the task sets one, not the default pose. Stage 0's hands and the first
  stage 1 gait policies' arms were held at 0 in training but at the default pose in the
  MuJoCo bench; the bench now uses the targets the export records, and the stage 1 task holds
  arms and hands at the default pose with a reset event. Stage 0's numbers were re-run (small
  changes, same conclusions).
- **Runs must not pick up code edited while they go on.** `train_eval_local.sh` exported and
  evaluated each run with whatever code was on disk when training finished. One export
  (step 2, v4) picked up a half-written task change and was tested with leg offsets its
  policy never trained with (10 of 10 falls when crouching; re-exported from the training
  commit: 0 falls). The script now runs every step from a copy of the starting commit.
- **Cluster jobs must not write tracked files.** The stage 0 benchmark wrote a results file into
  the cluster clone; once that file was committed on the workstation, `git pull` on the cluster
  failed and the next 12 jobs ran old code (the planned reward pilot became 12 default runs).

## D-009: Cluster runs use an Apptainer container and the workstation's lockfile (2026-10-28)

- **What:** jobs on MSI run in an Apptainer image built from `msi/pi-wbc.def` (Ubuntu 24.04,
  Python 3.12, uv). The Python environment is created in the clone by `uv sync --frozen` inside
  the container, from the same `uv.lock` as the workstation. Code arrives by `git pull`; Slurm
  account and partition are given at submission, never stored in the repository; results come
  home by `rsync`. Commands are run by hand from short labelled blocks (docs/MSI.md).
- **Why:** MSI's Rocky Linux 8 has glibc 2.28, too old for several Isaac Lab 3.0 wheels (open3d,
  usd-exchange, omniverseclient need 2.34-2.35). The container fixes the OS; the shared lockfile
  fixes the packages, so the same commit trains the same way on both machines (stage 0 part 3).
  The image builds without admin rights and is small (151 MB) because the environment is not
  baked in.
- **Cost:** about 8 GB of environment per clone; the image must be rebuilt when the recipe
  changes. Jobs have no checkpoint-and-requeue logic yet (stage 0 runs take under 25 min).

## D-010: Gait measures in the MuJoCo evaluation (2026-10-28)

- **What:** `pi-wbc-sim2sim` reports, after the 2 s settling time and for episodes that did not
  fall: step rate, step length, swing time, foot lift, foot speed while in stance (for slip,
  see D-016), time with both feet down and with none, knee range and arm swing
  (`src/pi_wbc/sim2sim/gait.py`). A foot is down when one of its contacts with the floor
  carries force; a step is a touchdown after at least 60 ms in the air; swings cut off by the
  start or end of recording are left out; joint ranges are 5th-95th percentile. Training
  changes are compared on the Menagerie model at a 1 m/s command.
- **Why:** stage 0's policies walk without falling but shuffle, and falls and tracking error
  don't show that. Stage 1's reward design needs a number for "walks like a person". Contact
  is defined by force so that a model's inactive contacts (Newton's `gap`) don't count.
- **Cost:** contact is sampled at the 50 Hz policy rate, so very short swings and contacts are
  approximate. Step length divides speed by step rate, so it is meaningless when standing.

## D-011: Training changes are compared against the run-to-run spread (2026-10-28)

- **What:** every training change is run at least twice, and its results are shown next to the
  lowest and highest run of the unchanged setup. A change counts as having an effect only if it
  moves a measure clearly outside that range. Rankings between changes need more runs.
- **Why:** GPU training is not bit-reproducible, and 13 runs of one setup differ by a factor of
  5 or more in some measures (see Findings). Single-run comparisons would mostly measure noise.
- **Cost:** two to three times the cluster time per change. The 13 default runs give the
  baseline range at no extra cost.

## D-012: Stage 1 controller interface follows NVIDIA's Decoupled WBC (2026-10-29)

- **What:** the controller takes NVIDIA's Decoupled WBC commands: navigate (forward and
  sideways speed, yaw rate), pelvis height, torso roll, pitch and yaw, and 7 + 7 arm and
  7 + 7 hand joint targets. The RL policy drives the 12 leg and 3 waist joints; arm and hand
  targets go straight to their PD controllers. The simulated robot uses NVIDIA's PD gains and
  default leg pose. Details: [STAGE1_DESIGN.md](STAGE1_DESIGN.md), sections 3-4.
- **Why:** this is the interface GR00T N1.6 uses with NVIDIA's controller on the G1, so either
  controller can sit under the same VLA, and swapping them changes only the lower body. HOMIE,
  AMO and NVIDIA's WBC-AGILE split the robot the same way. Arm accuracy does not depend on RL.
- **Cost:** the RL policy never moves the arms, so "whole-body" here means legs and waist
  balancing against whatever the arms do, not learned arm motion (FALCON's approach was
  considered and not chosen). The stage 0 gains are replaced.

## D-013: Hands are Dex3 (2026-10-29)

- **What:** the G1 keeps Unitree's Dex3 three-finger hands (7 joints each) for all stages.
  Settles the open item from D-001.
- **Why:** NVIDIA's Decoupled WBC and IsaacLab-Arena's G1 both use three-finger hands with
  Dex3's joint layout, and the GR00T N1.6 G1 action space has 7 values per hand.
- **Cost:** no five-finger dexterity; grasps stay simple.

## D-014: GR00T N1.6 for stage 4 (2026-10-29)

- **What:** the VLA is GR00T N1.6 (Isaac-GR00T's `n1.6.1-release`), not N1.7. Settles the open
  item on the GR00T version.
- **Why:** N1.7's G1 path drives NVIDIA's SONIC controller with latent motion tokens, which
  has no command interface to swap another controller under. N1.6 sends the D-012 commands.
- **Cost:** not the newest model. Since NVIDIA's pretrained G1 data comes from its own
  controller, fine-tuning uses the `NEW_EMBODIMENT` tag on our own demonstrations.

## D-015: Stage 1 scope and compute (2026-10-29)

- **What:** stage 1 trains on flat ground only. Before the ablation (about 45 GPU-hours), the
  cluster's partition limits are checked with read-only commands to decide between queueing
  on the current partition, a partition with parallel jobs, or longer workstation runs.
- **Why:** the stage 3 task is indoors on a flat floor, and Newton's rough-terrain support is
  newer. The ablation is the largest compute item of the project so far.
- **Cost:** no rough-terrain robustness claims from stage 1.

## D-016: Slip is measured at the sole's floor contacts (2026-10-29)

- **What:** the MuJoCo evaluation's slip measure (`sole_slip_mps`, "sole slip") is the planar
  speed of the foot itself at each of its floor contacts that carry force, averaged over that
  foot's contacts with their normal forces as weights, over the samples where the foot is
  down. The stage 1 slip target (at most 0.1 m/s) applies to it. D-010's measure, the planar
  speed of the ankle-roll link's origin while the foot is down (`stance_foot_speed_mps`,
  "stance foot speed"), is still reported for comparison with earlier results.
- **Why:** the ankle sits 3.5 cm above the sole, so it moves whenever the foot rolls from heel
  to toe or pivots, without any sliding. With the robot pivoting on its toe at 2 rad/s, the
  ankle measure reads 0.07 m/s and the sole measure 0.0002 m/s (a unit test). On the stage 1
  gait at 1 m/s (Menagerie model), the ankle measure gives 0.15-0.21 m/s and the sole measure
  0.04-0.10 m/s: more than half of what had been read as slip was rolling. Re-running all 26
  evaluated policies with the new measure changed no other number.
- **Cost:** the stage 1 target is now easier to meet than it was as first measured, so both
  numbers are reported side by side. The training penalty `feet_contact_velocity` also uses
  the ankle's velocity (including its vertical part), so it discourages rolling as well as
  sliding; whether that shapes the gait badly is open for the later reward work.

## D-017: How step 2 carries out the body and arm commands (2026-10-30)

- **What:** `PiWbc-G1-Body` (`src/pi_wbc/tasks/g1_body.py`) adds to the gait task:
  - a body-pose command of pelvis height (0.50-0.78 m) and the three waist angles (yaw ±0.6,
    roll ±0.2, pitch 0-0.45 rad), moving at most 0.25 m/s and 1 rad/s towards a new goal every
    4-8 s;
  - random arm and hand motion written straight to those joints' PD targets: a new pose every
    2-4 s, reached in a straight line;
  - 0-1 kg added to each palm, drawn once per robot at startup;
  - height rewarded like velocity: exp(-error² / 0.1²), weight 1, on top of the squared
    penalty (weight -10) that step 1 used for its fixed height;
  - a curriculum that widens both from nothing to the full ranges, in steps of 5%, judged
    over 20-iteration windows (raise when under 10% of ended episodes fell, speed tracking is
    over 60% of its reward and turn-rate tracking over 35%; lower when over 25% fell).
- **Why, where it departs from the design:**
  - The torso command is the waist joint angles: the G1's waist turns in the order yaw, roll,
    pitch, so these angles are the torso's orientation relative to the pelvis.
  - Waist pitch stops at 0.45 rad, not 0.6: the joint's limit is 0.52 rad, and the joint-limit
    penalty starts at 90% of it.
  - "Stand still" penalizes leg joint speed instead of the offset from the default pose,
    which would have penalized crouching on command.
  - Arm ranges keep the arms beside and in front of the body. Training has no self-collisions
    (Isaac Lab's G1 asset turns them off, on PhysX and Newton); MuJoCo Menagerie's model has
    them.
  - Payload once per robot: changing masses at every reset made Newton training 2.3 times
    slower (2.7 instead of 1.2 s per iteration on the workstation).
  - Curriculum windows: the first version judged each step's few resetting robots on their
    own, so the level moved in fits and started late (iteration 750 of 1000).
  - Leg actions centre on a crouch pose that follows the commanded height (hip, knee and
    ankle angles from `scripts/crouch_table.py`: feet flat, pelvis level, centre of mass over
    the feet; zero offset at the nominal height). Without it, two runs never held a crouch: a
    0.60 m crouch needs knee actions of about 5 at the action scale of 0.25. With the height
    bonus alone the robot still stood at its nominal height (17 cm short of a 0.60 m command
    in MuJoCo).
  - Arm poses every 2-4 s rather than 1-3 s: the faster motion (shoulders up to 2.5 rad/s,
    with up to 1 kg in the hand) went with turning in place being unlearned as the curriculum
    widened (training yaw-rate error 0.65 to 1.05 rad/s).
  - Turning in the curriculum's criteria: in runs v3-v6 the ranges widened while turning in
    place was being unlearned (turn-rate tracking fell from 0.39 to 0.26 per second, speed
    tracking held).
  - Height bonus: with the squared penalty alone, a 1400-iteration run never crouched (its
    training height error, 10 cm, was what standing still gives), while the waist, rewarded
    with the exp form, was tracked.
- **Cost:** a robot keeps its payload for the whole run (variety comes from 4096 robots, not
  from episodes). The torso command must be converted if a VLA sends torso roll, pitch and yaw
  in another convention (stage 3).

## D-018: How step 3 randomizes, and how its groups are switched off (2026-10-30)

- **What:** `PiWbc-G1-Robust` (`src/pi_wbc/tasks/g1_robust.py`) is the body task plus six
  randomization groups: friction (0.1-1.25, one value per robot for all its shapes, on a 0.05
  ground), mass (torso -1 to
  +3 kg, links ×0.9-1.1, torso centre of mass ±3 cm, the hand payload), actuators (stiffness,
  damping, armature ×0.8-1.2), latency (0-4 physics steps between a new action and its
  targets, drawn per robot at each reset), sensor noise (the base task's, Unitree's values),
  and pushes (every 4-6 s, ±0.5 m/s growing to ±1.5 m/s with the upper-body curriculum's
  level). Masses, centre of mass and gains are drawn once per robot at startup.
  `ABLATION_OVERRIDES` gives, per group, the config overrides that switch it off;
  `make_nominal` switches all of them off, and the export uses it.
- **Why:**
  - Overrides, not switches read in `__post_init__`: Isaac Lab applies config overrides after
    `__post_init__`, so each group is removed by deleting its event terms or setting a value
    the simulation reads at run time.
  - Startup, not reset, for masses and gains: per-reset mass changes made Newton 2.3 times
    slower (D-017); 4096 robots give the variety.
  - Joint friction is not randomized: it is 0 in this model, so scaling it changes nothing.
  - One friction per robot (`randomize_robot_friction`): Isaac Lab's material event draws one
    value per collision shape, and a G1 foot touches the ground through four spheres, so each
    foot mixed four draws: over 16 robots the mean foot friction only spanned 0.43-0.94 of the
    0.1-1.25 range. Per robot, 256 robots span 0.10-1.24.
  - Nominal export: the export builds one robot, and with the groups on it would record that
    robot's randomized gains and masses as the policy's robot.
- **Checked in a running simulation** (`scripts/check_randomization.py`, results in
  `results/stage1/randomization_check/`): masses, centre of mass and gains read back inside
  their ranges; PD targets switch after exactly the drawn delay; pushes set at most the
  configured speed; the centre-of-mass change keeps the state finite. Friction: kicked
  sideways, feet slide 8.7-9.2 cm in 0.1 s at robot friction 0.1 on the 0.05 ground against
  3.7-4.8 cm at 1.0 or 1.25, and a 0.1 robot on a 1.0 ground slides like a 1.0 robot on the
  0.05 ground, as Newton taking the larger of the two values predicts (the stage 0 finding,
  now seen in simulation).
- **Cost:** a robot keeps its masses and gains for the whole run. Latency and noise are not
  yet in the MuJoCo bench (step 5's test conditions).

## D-019: The student trains at its teacher's curriculum level, held fixed (2026-10-31)

- **What:** distillation (`PiWbc-G1-Student`) starts at the teacher's last curriculum level, as
  before, and now keeps it: the upper-body curriculum's thresholds are set out of reach
  (`raise_below=-1`, `lower_above=2`), so the body-pose and arm ranges and the push speed stay
  at the teacher's. `scripts/teacher_student_local.sh` and `msi/jobs/teacher_student.sbatch`
  pass both overrides to the student. The local script also reuses a teacher whose last
  checkpoint is already there.
- **Why:** a distilled student starts as an untrained network, so in its first iterations
  nearly every episode ends in a fall, and the curriculum, built for the teacher, lowered the
  ranges in response. Whether they came back depended on how fast distillation went. The full
  student (0.85 at the start) and the one trained without randomization (1.0) recovered by
  iteration 200. The one trained without pushes (1.0) learned more slowly, its level reached 0
  at iteration 500 and stayed there with 17-24% falls, and it never trained a crouch or a
  moving arm: in Isaac Lab and in both MuJoCo models it fell in every crouch, low-walk and
  arm-motion episode, while its teacher did them (`results/stage1/ablation/isaac/`). An
  ablation needs every configuration's student to learn the same commands, and the usual
  teacher-student setup trains the student on the teacher's command distribution.
- **Cost:** students trained before this (the seed 1 full student, the MSI seeds 2 and 3, the
  first two ablation runs) are redone from their teachers: about 35 min each on the
  workstation, teachers unchanged. Results from the first protocol are kept in
  `results/stage1/ablation/first_protocol/`.

## D-020: The two ablation configurations that are not randomization (2026-10-31)

- **What:** "no curriculum" (`g1_robust.TRAINING_ABLATIONS["curriculum"]`) trains the teacher
  at full body-pose and arm ranges and the full 1.5 m/s push speed from the first step, with
  the curriculum held there (the D-019 mechanism); its student follows as usual. "No teacher"
  (`PiWbc-G1-Student-PPO`) trains the student's network ([512, 256, 128]) on the student's
  inputs with PPO for 4000 iterations, with the curriculum as the teacher has it, and a critic
  that sees the teacher group.
- **Why:** level 1 from the start is what the curriculum would otherwise reach, so the
  comparison isolates the ordering. 4000 iterations is the teacher's 3000 plus the student's
  1000, the same number of training iterations. The privileged critic (an asymmetric
  actor-critic) is the strongest common way to train a policy on limited inputs without a
  teacher, so "teacher-student is worth it" has to beat it, not a plain PPO that also limits
  the critic.
- **Cost:** a distillation iteration is cheaper than a PPO one, so the PPO student uses
  somewhat more compute than teacher plus student; reported with the results.

## D-021: The student warms up to its teacher's level over 300 iterations (2026-10-31)

- **What:** distillation starts at curriculum level 0 and raises it on a fixed schedule to the
  teacher's last level over the first 7200 environment steps (300 of the 1000 iterations),
  then holds it there (`mdp.upper_body_level(..., ramp_steps=7200)`; the push speed follows the
  level). The thresholds stay out of reach as in D-019, so the student's own falls never move
  the level. `scripts/teacher_student_local.sh` (`RAMP_STEPS`, default 7200; 0 gives D-019's
  held level), `msi/jobs/teacher_student.sbatch` and `msi/jobs/ablation.sbatch` pass it. The
  no-curriculum ablation keeps `ramp_steps=0`, since a warm-up is itself a curriculum.
- **Why:** with the level held from the start (D-019), the students of the same teachers walked
  worse than under the first protocol and varied more by seed. Speed error at 1 m/s on the
  development seeds (mean of both MuJoCo models; training seeds 1, 2, 3): first protocol 0.24,
  0.21, 0.18; held 0.27, 0.35, 0.15; warm-up 0.17, 0.23, 0.21. Turning: 0.20, 0.23, 0.18;
  0.18, 0.32, 0.17; 0.20, 0.23, 0.22. The warm-up matches the first protocol on average (0.21
  at 1 m/s; 0.12 against 0.14 at 0.5 m/s; 0.15 sideways for both) without its flaw: the level
  no longer depends on how fast the student learns, which is what left the no-pushes student
  at level 0. Falls are rare under all three (without kicks: first protocol 1, held 0,
  warm-up 3 of 3300 episodes; 2 m/s kicks: 33, 30 and 35 of 660). Three seeds don't separate
  the recipes statistically (held minus warm-up, per seed: +0.10, +0.12, -0.06 at 1 m/s); the
  choice rests on the warm-up matching the first protocol, having no seed as bad as the held
  recipe's seed 2, and being the same for every configuration. None of the three meets the
  1 m/s target (0.15 or less), so the recipe does not fix the speed miss.
- **Test seeds (added the same day; numbers on the fixed bench of D-040):** on test seeds
  1000-1199 (4400 episodes per seed and condition) every recipe's walking repeats its
  development seeds within 0.02 m/s, but the warm-up students fall more to kicks on seed 1, and
  at 1 m/s on seed 2. Falls with 1 m/s kicks, seeds 1 / 2 / 3: first protocol 40 / 113 / 93,
  held 14 / 39 / 116, warm-up 90 / 146 / 85; with 2 m/s kicks: 80 / 342 / 227, 49 / 236 / 263,
  254 / 317 / 235 (pooled: 1.9%, 1.3% and 2.4% of episodes at 1 m/s; 4.9%, 4.2% and 6.1% at
  2 m/s). Seed 3's warm-up student falls least of its three at 1 m/s, so three seeds don't
  settle this either. A likely cause, not checked: the kicks' top speed follows the level, so
  the warm-up student meets its teacher's full kicks (1.30-1.35 m/s) only from iteration 300
  and trains 700 iterations at them instead of 1000. Without kicks the recipes fall 92, 16 and
  70 times in 66000 episodes, nearly all with the arms moving, and most of them on seed 2 under
  the first protocol and the warm-up. The ablation keeps the warm-up, so its configurations
  stay comparable to each other.
- **Kicks at full size from the start (tried the same day, seed 1, not adopted):**
  `upper_body_level(..., ramp_pushes=False)` warms up the command ranges only and sets the kicks
  to the teacher's size from the first step (off by default). Seed 1's student, distilled again
  from the same teacher, on the test seeds (fixed bench): falls with 1 m/s kicks 62 (warm-up 90,
  held 14), with 2 m/s kicks 147 (254, 49), without kicks 12 of 22000 (6, 5). So the kick ramp
  explains part of the warm-up's kick weakness, not all of it. It walked worst of the four
  recipes on seed 1: 0.36 m/s off at 1 m/s (warm-up 0.16, held 0.27), 0.19 at 0.5 m/s,
  0.34 rad/s turning (0.22, 0.19), with the same final level and distillation loss as the
  warm-up student. One seed can't show that it
  walks worse in general (the held recipe's seed 2 was as far off), but it gives no reason to
  redo the students; the warm-up stays. Cost: 21 min of training and 1.5 h of MuJoCo tests on
  the workstation. Results: `results/stage1/student_ramp_kick/`,
  `results/stage1/student_test_ramp_kick/`.
- **Cost:** the ablation students trained with the held level (no pushes and no randomization
  on the workstation; friction, mass, actuators and sensor noise on MSI) are redone from their
  teachers, about 35 min each on the workstation; their held-level results are kept in
  `results/stage1/ablation/fixed_level/`. The three-seed test on seeds 1000-1199 is run again
  for the warm-up students. Results: `results/stage1/student_ramp/` (development seeds),
  `results/stage1/student_fixed/` (held level).

## D-022: A narrow speed-tracking reward at weight 0.5 fixes the speed miss (2026-11-01)

- **What:** the final controller adds a second speed-tracking term, `track_lin_vel_xy_fine`:
  the same function as `track_lin_vel_xy_exp` (exp of minus the squared error over std²) with
  std 0.25 m/s instead of 0.5, at weight 0.5. The term is in the code at weight 0 by default and
  switched on with `env.rewards.track_lin_vel_xy_fine.weight=0.5`, so every earlier run is
  unchanged. Teacher (3000 iterations) and student (1000, warm-up of D-021) are both trained
  with it. Called B2 below.
- **Why:** every student so far walked at about 86% of the commanded speed (0.86 m/s when asked
  for 1.0, 1.1-1.16 when asked for 1.4; MuJoCo, nominal robot), so the 1 m/s target (error 0.15
  or less) was missed on every seed. The robot is not at a limit: the gait-only policy of step 1
  reached about 93%. The wide kernel pays 92% of its reward at 0.14 m/s off, too little against
  the effort and smoothness penalties to close the gap; the narrow one pays 73% there. A
  one-day timebox on training seed 1 tried three candidates, each judged on the development
  seeds against the warm-up student of the same seed (mean of both MuJoCo models):

  | Candidate | 1 m/s | 0.5 m/s | Sideways | Turn | Steps/s at 1 m/s | Falls without kicks | Falls, 1 / 2 m/s kicks |
  |---|---|---|---|---|---|---|---|
  | warm-up student (D-021) | 0.175 | 0.100 | 0.119 | 0.205 | 2.48 | 0 / 1100 | 1 / 14 of 220 |
  | A: wide term at weight 2.0 | 0.185 | 0.074 | 0.047 | 0.295 | 3.02 | 22 / 1100 | 8 / 19 |
  | B: narrow term at weight 1.0 | 0.083 | 0.046 | 0.074 | 0.239 | 2.66 | 2 / 1100 | 6 / 66 |
  | B2: narrow term at weight 0.5 | 0.107 | 0.043 | 0.128 | 0.167 | 2.47 | 2 / 1100 | 1 / 11 |

  A did not reach the speed, turned worse and fell without kicks (its teacher's level reached
  only 0.60). B reached the speed (1.04-1.07 m/s when asked for 1.0) but fell five times as often
  to 2 m/s kicks, which its level (0.70, the same as B2's) does not explain. B2 met every
  finish-line target on seed 1 and was then trained on seeds 2 (workstation) and 3 (MSI, L40S).
- **Three seeds, B2 against the warm-up students** (development seeds 0-9, mean of both models;
  seeds 1 / 2 / 3 (mean)):

  | Student | 1 m/s | 0.5 m/s | Sideways | Turn | Crouch, cm | Falls without kicks | Falls, 2 m/s kicks |
  |---|---|---|---|---|---|---|---|
  | warm-up (D-021) | 0.17 / 0.23 / 0.21 (0.21) | 0.10 / 0.16 / 0.09 (0.12) | 0.12 / 0.19 / 0.15 (0.15) | 0.20 / 0.23 / 0.22 (0.22) | 3.8 / 2.7 / 3.8 (3.4) | 3 / 3300 | 35 / 660 |
  | B2 | 0.11 / 0.08 / 0.13 (0.10) | 0.04 / 0.04 / 0.07 (0.05) | 0.13 / 0.07 / 0.09 (0.10) | 0.17 / 0.24 / 0.23 (0.21) | 2.4 / 1.7 / 2.9 (2.3) | 2 / 3300 | 26 / 660 |

  Lower on all three seeds: speed error at 1 m/s and at 0.5 m/s, and crouch error. Turning moves
  in no consistent direction (better on seed 1, slightly worse on 2 and 3) and still misses its
  target (0.2 or less) on seeds 2 and 3, as before. Kick falls are no higher overall. The
  teachers' last levels were 0.70, 0.80 and 0.75, against 0.85, 0.80 and 0.80 for the warm-up's
  teachers, so the lower crouch error is not a higher level.
- **Caveat, seed 2:** at 1 m/s seed 2's student steps faster than the gait clock (3.17 steps/s
  on the Menagerie model, 2.85 on Newton; the clock gives 2.5 and the target allows 1.5-3) and
  its soles slide 0.18 m/s on Menagerie (target 0.1 or less), in every episode. Seeds 1 and 3
  stay on the clock (2.5 steps/s, 36-37 cm steps, slip 0.06 m/s or less). At 0.5 m/s all three
  are on the clock. Candidate A went faster the same way. The clock's fixed 0.8 s period asks
  for 40 cm steps at 1 m/s; a period that shortens with the commanded speed would remove the
  conflict. It was not tried: one seed in three can't show that it fixes anything (D-011), and
  stage 3's walking is mostly at 0.5 m/s or less. Asked for 1.0 m/s, seeds 1 and 3 walk at
  0.89-0.93 m/s, inside the target, and seed 2 at 1.01-1.04.
- **Test seeds (added the same day; numbers on the fixed bench of D-040):** on seeds 1000-1199
  (4400 episodes per seed and condition) walking repeats the development seeds within 0.01 m/s,
  and all three seeds meet the speed targets at 1 and 0.5 m/s; sideways, seed 1 is just over on
  Menagerie's model (0.152; 0.11 before D-040). Kick falls are lower than the warm-up students'
  at 1 m/s on every seed (244 against 321 pooled) and at 2 m/s on seeds 1 and 3 (738 against 806
  pooled). Falls without kicks are higher on seed 1, nearly all while standing with the arms
  moving: it falls in 38 of 200 nominal episodes of that command on the Newton model (19%;
  warm-up: none); seeds 2 and 3 fall less than their warm-up students. Pooled, nominal falls are
  54 of 13,200 (0.31%-0.53%), within the target, but stage 3 is standing at a table and moving the
  arms, so this was checked (same day): the falls come from arm motions wider than training
  covered. The tests move the arms over the full training ranges (`ARM_RANGES`, curriculum level
  1); B2's
  teachers stopped at levels 0.70, 0.80 and 0.75. With the arm range set to its training level,
  seed 1 falls in 0 of 300 episodes of that command (Isaac Lab, Newton), against 36 of 300 at the
  full range; seeds 2 and 3 fall 1 and 0 of 50 at the full range. The warm-up students (levels
  0.85, 0.80, 0.80) don't fall there at either range. Results: `results/stage1/speed_fix_test/`,
  `results/stage1/arm_level/`.
- **Not redone:** the ablation (step 6) keeps its students, trained without the narrow term;
  its configurations compare with each other, not with B2.

## D-023: Test the controller on Isaac Sim's PhysX as a second physics engine (2026-11-01)

- **What:** the trained students are run, without retraining, on Isaac Sim 6.2's PhysX through
  the same Isaac Lab task (`pi-wbc-isaac-eval ... physics=isaacsim_physx`), next to Newton and
  the MuJoCo bench. Isaac Sim lives in a second environment, `.venv-isaacsim`
  (`scripts/isaacsim_env.sh`: `isaaclab[isaacsim,ov]==3.0.0` with Isaac Lab's tested
  overrides; about 9.5 GB to download, 27 GB on disk), so the training environment and
  `uv.lock` don't change. Its Newton, Warp, MuJoCo, PyTorch and NumPy versions are the
  training environment's. The NVIDIA Omniverse License Agreement was accepted for these runs.
- **Why:** Newton's solver is MuJoCo-Warp, so the Newton → MuJoCo check (D-002) is the easy
  direction of transfer. PhysX has its own contact model and solver; with the Menagerie model
  (another robot description in MuJoCo) the two checks cover both a new engine and a new model.
  Isaac Sim 6.2 lists an RTX 4080 with 16 GB as its minimum; it runs on the workstation's
  12 GB 4070 for this task (driver 595.99, newer than the 595.58 NVIDIA tested).
- **What a fair test needed** (in `pi_wbc.isaac_eval`, only for engines other than Newton):
  - *Joint order.* Isaac Lab lists joints in the engine's order: Newton walks each limb in turn,
    PhysX goes level by level down the tree. Terms that pick joints by name keep that order, so
    unchanged the policy's actions went to the wrong joints and every robot fell (110 of 110).
    The action and the joint observations are now pinned, with `preserve_order`, to the lists
    in the run's `exported/policy_io.json`, which match Newton's order exactly (checked).
  - *Friction.* Training sets the ground to 0.05 and each robot to its draw (1.0 when nominal)
    through Newton, which uses the larger of two touching frictions. PhysX would multiply them.
    The Newton-only event is dropped and the ground gets 1.0 with PhysX's `max` rule: an
    effective 1.0, as in training and in MuJoCo.
  - *The teacher's friction input* reads Newton's model; it becomes a constant. The student
    never reads it.
  - *Saving results.* With Isaac Sim, closing the simulation ends the process, so the script
    now writes its results before closing (before, nothing was saved and the exit code was 0).
- **Kicks:** `--push-speed` adds the bench's kicks (same times, speed and random horizontal
  direction) to the Isaac Lab evaluation, so both engines and the bench are compared alike.
- **Result** (stage 1 README, step 7): speed and crouch errors on PhysX within 0.03 of Newton's
  on every seed; turning slightly worse on every seed (0.26 against 0.22 rad/s); falls without
  kicks 15 against 8 of 1650; with 2 m/s kicks 246 against 76 of 1650. Walking transfers; kick
  recovery is about three times weaker on PhysX.
- **Also checked, for stage 3:** a camera scene (G1 at a table with objects, head and side
  cameras) renders on the workstation with all three Isaac Lab 3.0 renderers: Newton's Warp
  renderer, OVRTX (RTX, with Newton physics) and Isaac Sim RTX (with PhysX)
  (`scripts/render_test.py`). Which one records the demonstrations is decided before stage 3.
- **Cost:** about 3 hours, the 27 GB environment, and no change to training. Results:
  `results/stage1/physx/`.
- **Cost:** five teacher-student runs of 3000 + 1000 iterations (A, B and B2 seeds 1-2 on the
  workstation, about 1 h 45 min each; B2 seed 3 on MSI, 1 h 05 min) and MuJoCo tests. Results:
  `results/stage1/speed_fix/` (development seeds; labels `speed-w2`, `speed-fine`,
  `speed-fine05`).

## D-024: Take the B2 teachers on to the full command ranges before distilling (2026-11-01)

- **What:** each B2 teacher (D-022) is resumed from its last checkpoint for 1000 more PPO
  iterations. Its curriculum level ramps on a fixed schedule from where it stopped to 1 (the
  full body-pose and arm-motion ranges, and the full kick size, 1.5 m/s) over the first 300
  iterations, then stays at 1, whatever the falls and rewards (`upper_body_level(...,
  ramp_from=...)`; `scripts/teacher_student_local.sh` with `CONTINUE_FROM`). A new student is
  then distilled from it with the warm-up of D-021, which now climbs to level 1.
- **Why:** the tests move the arms over the full training ranges (`ARM_RANGES`), but the
  curriculum waits for the turning reward and B2's teachers stopped at levels 0.70, 0.80 and 0.75.
  Seed 1's student falls in 36 of 300 episodes while standing with the arms moving over the full
  range, and in none of 300 within the range it trained on (D-022). Stage 3 stands the robot at a
  table and moves its arms; a controller with an untrained part of the arm range is a hidden risk
  there and in the controller-swap study (stage 5).
- **Cost:** per seed about 25 min of teacher training, 20 min of distillation and the usual
  tests. Seed 1 first, on the workstation; seeds 2 and 3 after its result.
- **Result (three seeds):** the teachers hardly fall with the arms over the full range (3 of
  9900 test episodes) and walk at 0.91-0.98 m/s when asked for 1.0, but turn worse: seed 2's
  teacher went from 0.78 to 0.40 rad/s when asked for 0.8, and seed 1's from 0.45 to 0.26 when
  asked to turn while walking. The first students distilled from them fell more than B2's and
  walked slower; D-026 fixes that. Details in
  [results/stage1/README.md](../results/stage1/README.md), "Full command ranges and a 25-step
  student".

## D-025: All rights reserved, and a map for the old commit hashes (2026-11-01)

- **What:** the repository is public but not open source: [LICENSE](../LICENSE) reserves all
  rights. The git history was rewritten so that every commit carries this license, which gave
  every commit a new hash. Result files written on the old history (up to 2026-11-02) record
  old hashes; [commit_map.tsv](commit_map.tsv) maps each old hash to its new one, whose code is
  otherwise the same.
- **Why:** the project is shared to be read, not yet for reuse.
- **Cost:** a lookup in the map for any commit hash recorded on the old history.

## D-026: The student sees the last 25 control steps (0.5 s) (2026-11-02)

- **What:** the student is distilled from a full-range teacher (D-024) for 3000 iterations
  with 25 steps of observation history instead of 6 (88 numbers per step, 2200 inputs; same
  512-256-128 network), set with `env.observations.policy.history_length=25`. The code's
  default stays 6, so earlier runs are unchanged; the export records the history length and the
  MuJoCo bench reads it from there.
- **Why:** with 6 steps (0.12 s) the full-range students either fell more than B2's (1000
  iterations: 55 of 3300 test episodes) or, trained for 3000 iterations, walked at 0.71 m/s
  when asked for 1.0, with the randomized robot too. With 25 steps, on three seeds: 0.91-1.00
  m/s, 6 falls in 9900 nominal test episodes (B2: 53) and 84 with the randomized robot (B2: 285),
  and 4 falls to 2 m/s kicks in 660 MuJoCo episodes (B2: 26). [STAGE1_DESIGN.md](STAGE1_DESIGN.md)
  section 4 named a longer history as the fallback if the student could not match the teacher.
- **Cost:** about 64 min of distillation per seed on the workstation (20 min before), and a
  four times larger input layer. Turning stays worse than B2's (0.31-0.47 rad/s when asked for
  0.8, B2 0.59-0.67), mostly lost in the full-range teachers; a narrow turning reward did not
  fix it (D-027).

## D-027: The narrow turning reward stays off (2026-11-02)

- **What:** `track_ang_vel_z_fine` (an exponential turn-rate reward with std 0.25 rad/s) keeps
  weight 0 in the controller. It was tried at weight 0.5 in the full-range teacher training
  (D-024) with 25-step students (D-026) on three seeds, and the code keeps it for later tests.
- **Why:** it did not make turning better on average. Asked to turn at 0.8 rad/s in place, the
  students turned at 0.37 / 0.44 / 0.31 rad/s (seeds 1 / 2 / 3) against 0.47 / 0.31 / 0.45
  without it, and the teachers at 0.58 / 0.48 / 0.41 against 0.60 / 0.40 / 0.59: better on seed
  2, worse on seeds 1 and 3. In MuJoCo the students fell 14 times in 660 episodes with 2 m/s
  kicks, against 4 without it. The wide turning reward still pays 85% of its maximum at 0.2
  rad/s off, but a narrow one barely pays at the 0.3-0.5 rad/s shortfall in place, so it
  rewards turning faster only once the robot is already close to the command. The turn rate in place follows the gait instead:
  students that step around while turning reach 0.44-0.49 rad/s, students that twist on their
  feet with fewer steps 0.31-0.37, and which gait a seed learns did not follow the reward.
- **Cost:** about 2 h per seed of training and tests (seeds 1 and 2 on the workstation, seed 3
  on MSI); the full-range recipe of D-024 and D-026 stays the controller. Next for turning: a
  longer teacher training at the full ranges (is the teacher undertrained there?), then more
  robots turning in place during training (10% now).

## D-028: Train the full-range teachers 7000 iterations instead of 1000 (2026-11-03)

- **What:** each B2 teacher is resumed at the full command ranges as in D-024, but for 7000 PPO
  iterations instead of 1000 (to iteration 9998); the 25-step student (D-026) is then distilled
  from its last checkpoint for 3000 iterations. Trained on MSI, one L40S per seed. Seed 1's
  first job stopped at iteration 5432 when the simulation returned NaN observations; it was
  resumed from its iteration-5000 checkpoint for the remaining 4999 iterations, so it ends at
  the same iteration.
- **Why:** the full-range teachers had lost turning (0.60 / 0.40 / 0.59 rad/s when asked for 0.8;
  the B2 teachers they started from, 0.64 and 0.78 on seeds 1 and 2), and neither a longer history
  (D-026) nor a narrow turning reward (D-027) brought it back. The training log's turn-rate error
  was still falling after 1000 iterations: on seed 2 it rose from 0.77 to 0.97 as the ranges grew
  to full, was 0.94 at 1000 iterations and 0.71 at 7000. Asked to turn at 0.8 rad/s in place, the
  students now turn at 0.70 / 0.57 / 0.64 rad/s in Isaac Lab (seeds 1 / 2 / 3; 0.47 / 0.31 / 0.45
  after 1000 iterations, B2 0.64 / 0.59 / 0.67) and 0.72 / 0.56 / 0.65 in MuJoCo (on the fixed
  bench, D-040; 0.73 / 0.59 / 0.65 before), and all three step around instead of twisting on their
  feet. They never fell on the nominal robot in Isaac Lab (6 of 9900 before) or in MuJoCo without
  kicks, and fell less under MuJoCo kicks (3 against 13 of 1320 on the fixed bench); on the
  randomized robot in Isaac Lab a few more (110 against 84 of 9900, intervals overlapping). Seed 1
  walks a little slower (speed error at 1 m/s 0.10 against 0.07 m/s in MuJoCo). These students are
  the stage 1 controller. On the test seeds (1000-1199), on the fixed bench (D-040), they fell in
  1 of 66,000 episodes without kicks and in 38 of 13,200 with 2 m/s kicks (B2: 203 and 738).
- **Cost:** 1 h 43 min of teacher training per seed on an L40S instead of about 17 min. The whole
  recipe took 3.2 h for seed 3 on one L40S (B2 teacher 43 min, this teacher 1 h 44 min, student 42
  min, from the job logs); seeds 1 and 2 trained their first 3000 teacher iterations on the
  workstation. Turning in place swings between checkpoints 1000 iterations apart (seed 3: 0.28 to
  1.00 rad/s, and one of them fell in 51 of the 300 episodes standing with the arms moving), so
  the last checkpoint is used, never a chosen one.

## D-029: Stage 1 closes with the turning target met on one seed of three (2026-11-03)

- **What:** stage 1 is done with the controller of D-028. Of the design's finish line
  ([STAGE1_DESIGN.md](STAGE1_DESIGN.md), section 1), every target is met on every training seed
  on the test seeds except the turn-rate error turning in place at 0.8 rad/s (at most
  0.2 rad/s): 0.19 on seed 1, 0.24-0.25 on seed 2 and 0.22 on seed 3. It is recorded as a known
  limit, and stage 3 starts.
- **Why:** the miss is 0.02-0.05 rad/s, and three changes aimed at turning have been tried: a
  longer history (D-026), a narrow turning reward (D-027, no gain) and longer teacher training
  (D-028, which brought turning in place from 0.31-0.47 to 0.57-0.73 rad/s). Everything else
  holds with margin: no falls in 66,000 test episodes without kicks, kicks of 2.5 m/s survived
  98-99% of the time, and speed errors at most 0.12 m/s against 0.15. The pick-and-place task
  of stage 3 turns the robot under a closed loop (the expert's or the VLA's commands), which
  corrects a turn rate that falls short. The next thing to try, if stage 3 or 5 needs sharper
  turning, is a larger share of training robots asked to turn in place (10% now).
- **Cost:** in place, the controller turns at 70-90% of the commanded rate, so stage 3's
  expert and the VLA see a slower turn than they ask for; the stage 5 comparison with NVIDIA's
  controller reports turning as it is.
- **Amended by D-040 (2026-11-04):** on the fixed bench no seed meets the turning target on both
  robot models: 0.21 / 0.19 rad/s on seed 1 (Menagerie / Newton's model), 0.29 / 0.26 on seed 2
  and 0.24 / 0.22 on seed 3, a miss of 0.01-0.09 rad/s; in place the students turn at 0.72 /
  0.56 / 0.65 rad/s (MuJoCo, 0.8 asked). The other numbers above become 1 fall in 66,000 test
  episodes without kicks, kicks of 2.5 m/s survived 98.6%-99.4% of the time and speed errors at
  most 0.10 m/s. The decision stands: stage 1 closes with turning as a known limit.

## D-030: Stage 3 before stage 2 (2026-11-03)

- **What:** stage 3 (the pick-and-place task, the scripted expert and the demonstrations) comes
  next; stage 2 (human motion imitation) later, running on MSI alongside it.
- **Why:** stage 3 is on the way to the VLA (stage 4) and the study (stage 5), which hold the
  project's research question; stage 2 stands on its own and needs mostly cluster time.
- **Cost:** the motion-imitation results and the many-robot training GIF come later.

## D-031: Newton's renderer for the demonstrations, recorded as states and rendered afterwards (2026-11-03)

- **What:** the dataset's images and the closed-loop tests of stages 4-5 use Newton's own
  renderer (with Newton physics). Demonstrations are recorded as simulator states and rendered
  in a separate pass. OVRTX re-renders a few episodes for the front page.
- **Why:** the VLA must be tested with the renderer it was trained on, over thousands of
  closed-loop episodes. Newton's renderer needs 0.4 GB of GPU memory (leaving room for GR00T on
  the workstation's 12 GB card), runs on any GPU, including MSI's A100 and H100 and its
  current container, and is about ten times faster than OVRTX (1,558 against 162 frames per
  second for 16 robots, 640 x 480). OVRTX and Isaac Sim's RTX renderer need RT cores and are
  not set up on MSI; Isaac Sim's also brings PhysX, where the controller recovers three times
  worse from kicks (D-023). Recording states first keeps the choice reversible: the same
  episodes can be rendered again with OVRTX.
- **Cost:** plainer images, further from those GR00T was pretrained on; one extra pass.
  Design: [STAGE3_DESIGN.md](STAGE3_DESIGN.md), section 8.

## D-032: The perfect-layer grid for stage 5, and demonstrations recorded with our controller (2026-11-03)

- **What:** stage 5 crosses the high level (the VLA, the scripted expert) with the low level
  (an ideal body that does exactly what it is told, our controller, ours without randomization
  and curriculum, NVIDIA's); the stage 3 task environment takes any of them under the same
  commands. Demonstrations are recorded with the stage 1 controller, seed 1. NVIDIA's controller
  records a second set over the same layouts only if its standing drift gets fixed.
- **Why:** the grid gives each layer's share of the failures from success rates, not only from
  failure labels. A VLA trained only on demonstrations through our controller may do worse on
  NVIDIA's for that reason alone; recording through both would let stage 4 measure or remove
  that confound. NVIDIA's controller was therefore tried in Newton first
  ([nvidia_wbc_test.py](../scripts/nvidia_wbc_test.py)): it walks (0.44 m/s for 0.5) and turns
  in place better than ours (0.77-0.79 rad/s for 0.8), but standing still its "Balance" policy
  drifts backwards at 0.25-0.4 m/s and, with some arm poses and height commands, falls (9 of 10
  with stage 1's hanging arms at its nominal height); the task is mostly standing at a table.
- **Cost:** an ideal-body mode to build. If NVIDIA's standing is not fixed, the comparison
  carries the confound, and only the expert's rows of the grid show its size.
- **Update (2026-11-03):** the standing drift came from Isaac Lab's G1 asset, whose heel
  contact spheres sit 3 cm further forward than in Unitree's URDF (x = -0.02 against -0.05 m).
  With the URDF's heel, NVIDIA's controller never fell in the 11 test commands and stands still
  ([results/stage3](../results/stage3/README.md)), so the second demonstration set is planned
  (D-038, with the foot geometry; [STAGE3_DESIGN.md](STAGE3_DESIGN.md), section 6).
- **Amended by D-051 (2026-11-04):** the Newton test above ran on Isaac Lab's default physics,
  not training's. On training's settings NVIDIA's controller walks (0.42-0.43 m/s for 0.5) and turns
  in place at 0.75-0.79 rad/s; standing, it never falls with stage 1's hanging arms (0 of 10 at
  every height command from 0.70 to 0.78 m) but drifts backwards at 0.32-0.35 m/s at its nominal
  height, and with the arms at zero it falls at 0.76 and 0.78 m. The update's conclusion stands.

## D-033: Dex3 confirmed for GR00T N1.6; hands move between open and closed poses (2026-11-03)

- **What:** D-013 holds. The hands move between an open and a closed pose; the dataset stores
  their 7 joint targets each.
- **Why:** GR00T N1.6's G1 setup in IsaacLab-Arena (`gr00t_43dof_joint_space.yaml`) is 29 body
  joints plus 7 per hand with Dex3's joint names; Isaac-GR00T's `unitree_g1` configuration
  says the hand "is controlled by binary signals like a gripper"; NVIDIA's teleoperation also
  switches between fixed open and closed poses.
- **Cost:** no finger-level dexterity.

## D-034: The grasp: a side grasp from above, round objects, 4 physics substeps (2026-11-03)

- **What:** the right hand's palm faces the object from the side, fingers forward, and comes
  straight down beside it; fingers and thumb close together. The grasp point is 8.5 cm along the
  fingers and 6.2 cm out from the palm frame's origin; the torso leans 0.25 rad to reach the
  0.75 m table. The arm's path is solved on Newton's model of the robot, inside the controller's
  trained arm ranges. Stage 3 scenes run Newton at 4 substeps (800 Hz), if step 1's check of
  the controller passes.
- **Why:** in the grasp test ([results/stage3](../results/stage3/README.md)) a can and a bottle
  are held 27 of 27 times with the object up to 1 cm off, at 0.1-0.5 kg. Square objects are
  pinched off-centre (3/27, 1/27); closing the fingers first fails (0/27); at 2 substeps 24/27
  hold and the object slides 4.4 cm in the hand instead of 1.7. Upright, the grasp is out of
  reach.
- **Cost:** round objects only, about 1 cm of tolerance, and physics twice as slow as
  training's, at a substep count the controller was not trained with.
- **Check (2026-11-03, step 1):** at 4 substeps with the URDF's heel the controller is unchanged:
  3 falls against 2 in 4,950 robots over nominal, randomized and kicked conditions and three
  seeds, speed and turning within 0.02 ([results/stage3](../results/stage3/README.md), step 1).
- **Amended by D-051 (2026-11-04):** the grasp test ran on Isaac Lab's default physics (soft
  contacts, MuJoCo's collision detection), not training's. On training's settings, in two runs each:
  the can and the bottle hold 27/27, the square block and the box 27/27 too (not 3 and 1), the can
  at 2 substeps 27/27 with 1.6 cm of slip against 2.4 at 4, and fingers first 16/27 and 17/27. So
  neither "round objects only" nor 4 substeps is needed for the grasp. Both stay for stage 3: every
  recording, check and render is made with them, and the controller is unchanged at 4 substeps (the
  check above was on training's physics). The expert leans 0.28 rad, not 0.25.

## D-035: The task: one table, three round objects, two bins, frozen seed ranges (2026-11-03)

- **What:** the scene of [STAGE3_DESIGN.md](STAGE3_DESIGN.md), section 3: a 0.75 m table, three
  of five round objects told apart by colour and kind, two bins at the table's ends, the robot
  starting 1.5-3 m away within 90 degrees of facing it, about ten instruction templates, right
  hand only in version 1. Layout seeds: train 0-49,999, development 50,000-50,999, test
  60,000-60,999 (used once, for the reported numbers).
- **Why:** it is the project's task (walk to a table, pick the named object, put it in the named
  bin) within the reach and grasp the tests allow.
- **Cost:** no left-hand grasps, no square objects, one table.
- **Amended by D-041 and D-051 (2026-11-04):** the left hand joined in D-041 (when the target's
  right side is crowded), so "right hand only" and "no left-hand grasps" no longer hold. The
  test range was not used once: 60000-60383 was run twice while the success rule was fixed and
  is retired (D-041); 60384-60767 was run once for the reported number.

## D-036: The scripted expert: a state machine over the true state, no retries (2026-11-03)

- **What:** walk to the stance, settle, reach (lean, raise the hand, over the object), grasp
  (correcting the hand on the measured palm-object offset), lift, carry (straighten, side-step
  or turn to the bin), release, retract. Seven failure labels from simulator state: fell,
  knocked, missed grasp, dropped, wrong object, wrong bin, timed out. The ideal body separates
  the expert's own failures from the controller's.
- **Why:** an expert without retries gives an honest success rate through each controller, and
  its labels are stage 5's failure attribution.
- **Cost:** the demonstrations contain no recoveries, so the VLA never sees one.
- **Amended by D-051 (2026-11-04):** the code's labels (`LABELS` in
  `src/pi_wbc/stage3/expert.py`) are fell, knocked (the target), knocked_other (D-041),
  missed_grasp, dropped, wrong_bin, timed_out and no_plan (no stance found for the layout).
  There is no wrong-object label: the expert picks by the true state. The ideal body is not
  built yet (D-050).

## D-037: The dataset: 1,000 episodes per controller, head camera, replay check (2026-11-03)

- **What:** 1,000 training episodes through our controller (seed 1) and a matched set through
  NVIDIA's over the same layouts (D-032); head camera, 640 x 480 at 25 frames per second;
  states recorded every control step and rendered afterwards (D-031). Replay check: written-back
  states render exactly, and re-running the recorded commands must give the same outcome.
  Exported to GR00T N1.6's format (LeRobot v2 with `modality.json`, `NEW_EMBODIMENT`) and
  LeRobot's current format for π0.5, with a manifest.
- **Why:** a size in line with GR00T and π0.5 fine-tuning practice, to be revised in stage 4;
  Newton on the GPU does not repeat runs exactly, so a re-run can only reproduce outcomes.
- **Cost:** two data loaders to install for the load tests (asked first).
- **Amended by D-042, D-048 and D-051 (2026-11-04):** the replay check became a check of each
  episode's first second (D-042); re-running the commands ends the same way for 695 of the
  1,000 chosen episodes, so "must give the same outcome" was dropped. The datasets also come at
  50 frames per second (D-048). The matched set shares 936 of its 1,000 layouts with ours.

## D-038: The G1's heel contact spheres at Unitree's URDF position from stage 3 on (2026-11-03)

- **What:** in every stage 3 scene and later evaluation, the feet's heel contact spheres sit at
  x = -0.05 m on the ankle-roll link, where Unitree's URDF has them, instead of Isaac Lab's
  asset's -0.02 m, for every controller (`pi_wbc.stage3.feet.set_heel_x`).
- **Why:** Unitree's URDF (NVIDIA's copy), NVIDIA's MuJoCo models and MuJoCo Menagerie agree on
  -0.05 m. On the asset's shorter heel NVIDIA's controller drifts backwards at 0.25-0.4 m/s
  standing and falls; on the URDF's it never fell in 220 robots and stands still. Ours is
  unchanged there: no falls in 1,100 robots, none in 550 with 1 m/s kicks.
- **Cost:** our controller runs on a foot it was not trained on: it turns in place a little
  more slowly (0.64 against 0.70 rad/s for 0.8). Stage 1's Newton numbers were taken on the
  asset's heel. Which position matches the real robot's sole was not checked.
- **Amended by D-051 (2026-11-04):** NVIDIA's numbers above came from Isaac Lab's default physics.
  On training's: on the asset's heel it drifts backwards at 0.32-0.35 m/s standing at its nominal
  height and falls in 1 of 110 robots with either arm pose (while its arms move); on the URDF's it
  never fell, in 220 robots at 2 substeps and 220 at 4, and stands still. The decision stands. Ours
  (from `isaac_eval`, on training's physics throughout) is unchanged.

## D-039: Erratum: on Menagerie's model the MuJoCo bench's feet stood on friction 0.6 (2026-11-03)

- **What:** every MuJoCo-bench run on Menagerie's G1 in stages 0 and 1, except under the
  `friction_0.4` condition, had the feet touching the floor with friction 0.6, not the 1.0 that
  D-008 states. Menagerie's foot spheres have `priority="1"` and friction 0.6, and MuJoCo takes
  the higher-priority geom's friction instead of the larger of the two. The bench now gives the
  floor the highest priority of the model's geoms, so the larger friction applies, as in Newton
  (`build_model`, with a test that reads the friction of the actual foot-floor contacts). Runs
  on Newton's exported model were never affected (all its geoms have priority 0 and friction
  1.0), nor was the `friction_0.4` condition (it sets the robot's friction too).
- **What changes** (seed 1's stage 1 controller, Menagerie, development seeds,
  [results/stage1/foot_friction](../results/stage1/foot_friction/)):
  - Nominal and with 1 m/s kicks (110 episodes each): no falls before or after; speed and
    turn-rate errors move by at most 0.03; sole slip a little lower (walking at 1 m/s 0.043
    against 0.045 m/s nominal, 0.069 against 0.082 with kicks).
  - The weakness stage 1 reported on the test seeds (walking at 0.5 m/s, seed 1 fell after a
    0.5 m/s kick in 30 of 200 episodes on Menagerie's model, never on Newton's) came from the
    0.6 floor: on the same 100 development seeds it falls in 16 with the old floor
    (`scripts/sim2sim_old_floor.py`; 95% CI 10-24%) and in none with the corrected one (0-4%).
  - Not explained by it: Menagerie's model still slips more than Newton's (about 0.04 against
    0.005 m/s at 1 m/s), so that gap comes from the models' other contact settings.
  - Stage 1's conclusions stand: every finish-line target was met on the more slippery floor.
- **Cost:** stage 0 and stage 1 Menagerie results are not re-run (the test seeds take several
  hours); their result files record `floor_friction: 1.0` although the feet had 0.6, and later
  Menagerie results are not directly comparable with them.
- **Amended by D-040 (2026-11-04):** the numbers above come from the bench before D-040's
  fixes. Two of its statements do not hold:
  - "Every finish-line target was met" was wrong before this erratum too: turning in place was
    missed by seeds 2 and 3 (D-029). With the corrected floor seed 1 missed it as well on
    Menagerie's model (0.214 rad/s on the development seeds), and on the fixed bench every seed
    misses it.
  - The 0.5 m/s kick trips did not come from the floor alone: on the fixed bench, with the
    corrected floor, seed 1 falls in 5 of 100 of those development episodes (2%-11%) and in 10
    of 200 on the test seeds (30 before); with the old floor on the fixed bench (this entry's
    script, restoring the file's own contact priorities), in 14 of 100 and 23 of 200. The floor
    accounts for about two thirds of the drop from 30, the other fixes for the rest.
  - Stage 1's published bench numbers are now rerun on the fixed bench (D-040); stage 0's are
    not.

## D-040: Seven more MuJoCo-bench fixes, and stage 1's bench numbers rerun on the fixed bench (2026-11-04)

- **What:** an audit of the MuJoCo bench after D-039 found seven more faults. Each is fixed in
  commit `5ea97c6`, with a test that fails on the code before it:
  1. **Stale readings.** After `mj_step`, MuJoCo's body orientations, velocities and contacts
     describe the start of the last 2.5 ms physics step, so the policy's IMU readings were one
     step old. The bench now calls `mj_forward` after each policy step and reads the end of the
     step, as Newton's state does; the physics is unchanged.
  2. **Kick episodes too short.** Episodes ran 20 s with the last kick at 19 s, and a kicked
     robot falls up to about 2.4 s after a kick (90th percentile), so falls from that kick were
     mostly missed. Kick episodes now run 23 s. The Isaac Lab test had the same fault (fixed in
     `a4a9da6`).
  3. **Delay on the wrong joints.** `delay_20ms` held every PD target, arms and hands included;
     training's delay holds only the joints the policy drives. Now only those.
  4. **A kick at the moment of a fall.** The kick count behind "kicks survived" counted a kick
     due at the fall's own time as received; it no longer does (no published number changed).
  5. **Contact priority.** Every geom now has priority 0, as every shape in Newton's training
     model, so MuJoCo combines two touching geoms as Newton does (the larger friction; solref
     and solimp mixed by solmix). For Menagerie's feet on the floor this is D-039's fix; it also
     covers other geoms touching the floor.
  6. **Shared random stream.** The arm-motion targets drew from the same random stream as the
     starts and kicks; they now have their own, so a change to the arm motion cannot change the
     starts or the kicks.
  7. **Provenance.** Result files now record each model's contact and solver settings, the
     Isaac Sim version and a SHA-256 of the source code.
- **Rerun:** every MuJoCo-bench result the stage 1 pages give as a final or comparison number
  was run again from a worktree of `5ea97c6`, both robot models:
  - on MSI's CPUs (309 one-CPU jobs, about 430 CPU-hours; 16 of them also on the workstation,
    with the same falls and fall times): the final controller's test and development seeds and
    kick sweep, the warm-up and B2 students' test seeds and B2's kick sweep, and the three-seed
    ablation;
  - a second batch of 81 jobs: the older test-seed sets of step 4 (first protocol, held level,
    full-size kicks) and the first-protocol and held-level ablation runs (79 on MSI; the 2 that
    stopped there with a bus error ran on the workstation);
  - on the workstation: the turn sweeps (now with provenance, `9416351`), the development seeds
    of D-028's comparison and of step 7's B2 columns, seed 1's corrected-floor checks, the
    tracking traces and the front page's GIFs; and the 24 Isaac Lab and PhysX kick runs at 23 s
    (`a4a9da6`).

  The development-seed tables of the earlier steps are kept as measured, as the record of the
  choices made then, and the stage 1 page says which numbers are which.

  The fixes and reruns were made on the stage 3 branch and reached main first as copies with
  new commit hashes (PR #3): `5ea97c6` is `99294d1` there, `a4a9da6` is `58ad2f0` and `9416351`
  is `ec10a13`. With stage 3 merged both are in main's history; the result files record the
  stage 3 hashes they ran from. The bench code (`src/pi_wbc/sim2sim/`) is the same in both; the
  Isaac Lab test differs only by two stage 3 options that are off by default. The files' source
  hash covers the whole package, stage 3's modules included, so it matches the stage 3 branch.
- **What changes** (final controller, test seeds, Menagerie / Newton's model):
  - **Turning in place now misses on every seed:** turn-rate error at 0.8 rad/s 0.21 / 0.19 rad/s
    on seed 1 (0.19 / 0.19 before), 0.29 / 0.26 on seed 2 (0.25 / 0.24), 0.24 / 0.22 on seed 3
    (0.22 / 0.22). D-029 is amended. In place the students turn at 0.72 / 0.56 / 0.65 rad/s (0.73
    / 0.59 / 0.65).
  - **Falls without kicks: 1 in 66,000** (0 before): seed 1 under sensor noise, walking while
    turning on Menagerie's model.
  - **Kicks:** 21 and 38 falls in 13,200 episodes with 1 and 2 m/s kicks (11 and 74 before;
    21 and 33 in the first 20 s, so the longer watch adds 0-5 and the other fixes move the rest
    both ways). The largest kick survived 95% of the time stays 2.5 m/s on every seed
    (98.6%-99.4% of kicks).
  - **Seed 1's trips over 0.5 m/s kicks** while walking at 0.5 m/s on Menagerie's model: 10 of
    200 test episodes (30 before) and 5 of 100 development episodes on the corrected floor (none
    on the old bench); with the old floor on the fixed bench 23 of 200 and 14 of 100. D-039 is
    amended.
  - Other finish-line measures move by at most about 0.02 m/s and 1 cm; the speed error at
    1 m/s drops a little (seed 1: 0.12 / 0.11 to 0.10 / 0.10).
  - Earlier recipes on the test seeds: falls without kicks 70 for the warm-up students (65) and
    203 for B2 (199); with 1 and 2 m/s kicks 321 and 806 (256 and 793) and 244 and 738 (142 and
    654). B2's seed 1 now just misses the sideways target (0.152) and its seed 2 the step length
    (28 cm on Menagerie's model).
  - Step 4's older recipes on the test seeds (first protocol, held level, and seed 1's full-size
    kicks): falls without kicks 92, 16 and 12 (60, 14 and 3 before); with 1 m/s kicks 246, 169
    and 62 (154, 131 and 42); with 2 m/s kicks 649, 548 and 147 (656, 533 and 147). The
    first-protocol students no longer meet the turning target on any seed (seeds 1 and 3 did),
    and their kick sweep still puts every seed's 95% point between 2.0 and 2.5 m/s. D-021's
    findings hold: the warm-up students fall most to kicks on seed 1, three seeds don't rank
    the recipes, and on seed 1 the full-size kicks cut the warm-up's kick falls without
    reaching the held level's.
  - The first-protocol student trained without randomization (seed 1) still falls to sensor
    noise and kicks: 749 and 1790 of 4400 episodes (789 and 1650 before), and now 42 with a
    20 ms delay (15).
  - Ablation: the claims made on all three seeds hold with new numbers, except two the audit
    had questioned: PPO alone does not turn worst on every seed (it turns about twice as badly
    as the full student, as does the run without a curriculum), and the student trained without
    sensor noise falls more to noise than the full students (48 against 6 of 13,200). New on
    every seed: without actuator randomization, more falls to 2 m/s kicks.
  - Isaac Lab and PhysX, kicks at 23 s: the final controller falls 7 and 88 times in 1650
    episodes with 2 m/s kicks (4 and 85 at 20 s), B2 99 and 265 (76 and 246). The engine gap
    stands.
- **Why:** D-039 and this audit showed the bench was not the one D-008 describes, so every
  published bench number is redone on the bench as described.
- **Also corrected on the pages:** the test seeds 1000-1199 were run for every candidate recipe
  from step 4 on, and one problem first seen there led to D-024; "full range" for the arms means
  the full training ranges (`g1_body.ARM_RANGES`), narrower than the joints' limits; Isaac
  Lab's fall test is the torso link touching the ground.
- **Cost:** about 430 CPU-hours on MSI for the first batch and 110 for the second, about half
  an hour of the workstation's GPU and an hour of its CPUs, and about an hour of one CPU for the
  second batch's two jobs. The
  development record of steps 1-4 stays on the old bench, so its numbers and the final result's
  are not directly comparable.

## D-041: The expert's hand choice, retract and success rule, and its official test range (2026-11-04)

- **What:**
  - **Which hand:** the left hand when the target's right side has under 12 cm of free space
    (to another object's edge or the bin's inner wall) and its left side has more; the grasp,
    stances, approach and release mirror. The right hand alone succeeded on 50-64% of layouts
    with under 10 cm and 95-99% with more (1015 episodes): its hand met the right-hand bin's
    wall or the neighbour. On 32 training layouts next to that bin: right hand 20, left 31.
  - **Retract:** after the release the raised hand is pulled back toward the table's front edge
    (x = -0.15) before the arm is lowered; lowering from over the table swung the hand through
    other objects.
  - **Success is judged when the episode ends,** not when the hand opens: the old retract
    knocked 26 of 176 placed objects back out of the bin on development layouts, so the expert's
    earlier success rates were about 13 points too high.
  - **A new failure label, `knocked_other`:** an episode fails when another object moves more
    than 2 cm. A demonstration must not push the scene around.
  - **Test layouts:** 60000-60383 were run twice (judged at release, then at the end after a
    fix found on training and development layouts) and are retired. The official number comes
    from 60384-60767, run once at f1dd315: 364 of 384 succeed (94.8%, 95% interval
    92.1-96.6%; [results](../results/stage3/expert/test-60384-60767.json)). Fresh training
    layouts 1000-1383: 361 of 384 (94.0%). Tuning now uses training layouts; 960 of the 1000
    development seeds are spent.
- **Why:** the second audit (2026-11-03) found that most failures were the right hand meeting
  the bin wall, not the pelvis tipping back (that came with it), and that pushed neighbours went
  unnoticed.
- **Cost:** the left hand needs the left arm's IK and mirrored commands, no new training. The
  stricter rule lowers success relative to the old counting. The interval's lower end clears the
  design's 90%; the 95% goal is met only to rounding. Of the 20 test failures 16 are pushed
  neighbours: 7 while the hand comes down, 6 in the retract, 3 while carrying.
- **Amended by D-051 (2026-11-04):** "met only to rounding" means missed: 364 of 384 is 94.8%,
  one success short of 95%; the 90% floor is met. The second audit, which found the bin-wall
  failures behind the hand rule, pooled the retired range's two runs with development runs, so
  that range informed the hand rule as well as the success rule. The official run started at
  f1dd315; its file records 53195ba, the commit when it was saved (before D-049), which changes
  no code. Training layouts 1000-1383: 95% interval 91.2-96.0%.

## D-042: The replay check tests each episode's first second, and the training set's seeds (2026-11-04)

- **What:**
  - **Replay check** (`scripts/replay_check.py`): each recorded episode's commands go through
    the controller and the physics again, without the expert. An episode passes when the replay
    stays within 1 cm of its recording (pelvis and target object) over the first second. How
    often replays also end the same way is reported over the whole set and drops nothing. This
    replaces design section 8's "episodes that fail it are dropped".
  - **Every pick-place reset now samples the zero velocity command.** It drew a random one,
    which the expert overwrote before the first step but which sat in the controller's first
    observation and 25-step history, so no two runs of a layout started alike.
  - **The training set:** the first 1,000 successful episodes, in seed order, from training seed
    10,000 on. Every recorded episode, failures included, is kept with its label for stage 5.
- **Why:** Newton on the GPU doesn't repeat a run exactly. The expert corrects small differences
  as it goes; a replay of its commands can't. Of 31 recorded successes, 24-27 succeeded again on
  each of three replays; 11 failed at least once but only 2 every time, and those that failed
  looked no harder (hand, room beside the target, tilt). Dropping on the outcome would remove
  about one good demonstration in five, by chance. The first second separates recordings that
  belong to their commands (at most 2.7 mm of drift, median 0.6) from mismatched ones (17-124 mm).
- **Cost:** the dataset can't claim that every episode reproduces end to end; it reports the
  share that does. The reset change came after D-041's official number; the expert's logic is
  unchanged (31 of 32 training episodes succeeded after it), and the next official number comes
  from fresh test seeds.
- **Amended by D-051 (2026-11-04):** the separation (at most 2.7 mm against 17-124 mm) holds on the
  31-episode trial only. Over all 1,088 v1 recordings the drift's median is 0.8 mm and 97 drift more
  than 2.7 mm, up to 8.4 mm among those that pass; the 2 dropped (21.3 and 11.3 mm) are successes of
  their own commands. In v2's recordings the passing ones reach 9.9 mm and the 7 that fail drift
  10.3-21.3 mm (6 of them successes). The check therefore drops a few genuine recordings to
  run-to-run variation; mismatched recordings would still fail it.

## D-043: How the head-camera video is rendered and randomized (2026-11-04)

- **What:** `scripts/render_episodes.py` renders each recorded episode with Newton's renderer
  (D-031), in a copy of the pick-place scene that runs no physics: every second control step,
  the recorded pelvis pose, joint positions and object poses are written in, giving 25 frames
  per second (frame k shows the state control step 2k's command was applied to). The head
  camera is design section 3's, 640 x 480 (its lens: D-044). Each episode's look comes from its layout seed
  (`pi_wbc/stage3/appearance.py`, render seed 0), so any episode re-renders with the same look:
  - floor, table and walls: muted colours (saturation at most 0.2; the table's brightness
    0.3-0.8, so the white bottle and the black bin stand out on it) and patterns (plain a
    quarter of the time, else checker, tiles, planks, speckle or stripes at two scales each);
    a wall 0.3-1.5 m behind the table and walls 2-3.5 m to each side;
  - the sun: one of six heights (30-80 degrees), from any direction relative to the scene;
    shadows on;
  - the light's brightness (x0.7-1.3) and colour (red and blue up to 10% apart, green 3%);
  - the camera's mount: up to 1 cm and 1 degree off on each axis.

  Object and bin colours never change. Videos are H.264 (libx264, quality 20, a key frame every
  25 frames, yuv420p), one per episode, with a manifest of each episode's look, frame count
  and file hash.
- **Why:** Newton's renderer has one white sun of fixed strength for all environments and a
  fixed ambient term. So the sun's direction relative to a scene comes from turning the whole
  scene (robot, table, objects, bins, floor, walls) about its origin, which changes nothing
  else in the image. Episodes with the same sun height render together. Brightness and colour
  are a gain on the image in linear colour, which is what a brighter or warmer light does to
  diffuse surfaces. H.264 because every video decoder reads it; the export step can re-encode.
- **Amended (2026-11-04, after D-047):** the same look, not the same pixels. Rendering the 1,000
  v1 episodes again inside training set v2 gave byte-identical videos for 16 of them; the frames
  of others differ by 0.02-0.84 grey levels on average, with 0.2-10% of pixels more than 2 levels
  apart, at edges (GPU ray tracing in other batch slots is not bit-repeatable). Each dataset's
  videos are hashed in its own render manifest.
- **Cost:** the lighting is plainer than RTX: one light, no coloured shadows, no reflections.
  Patterns are generated greys, not photographs. The renderer's speed on the RTX 4070 is about
  660 frames per second for 32 episodes at once.
- **Amended by D-051 (2026-11-04):** measured, the v1 render ran at about 620 frames per second
  (790,046 frames in 21 min), not 660.

## D-044: The head camera's lens is 87 degrees wide (2026-11-04)

- **What:** the head camera sees 87 degrees across (11.04 mm focal length on Isaac Lab's
  20.955 mm aperture), 71 degrees up and down at 640 x 480, instead of Isaac Lab's default
  60.4 degrees (18 mm). The 1,000 training videos are rendered again with it; the rest of D-043
  is unchanged.
- **Why:** [scripts/camera_view_check.py](../scripts/camera_view_check.py) projects the target
  object's centre and the working palm into the camera for every frame of the 1,000 training
  episodes, from the recorded states and each episode's mount error. The expert holds the
  object beside the body, so a narrow lens loses it. Share of frames with the object's centre
  at least 2 degrees inside the picture:

  | Lens (across) | Reach and grasp | Carry | Place | Palm, while carrying |
  |---|---:|---:|---:|---:|
  | 60.4 (Isaac Lab's default) | 88.0% | 12.9% | 51.1% | 0.0% |
  | 69.4 (the D435's colour camera) | 97.5% | 57.6% | 84.5% | 0.6% |
  | 80 | 100.0% | 98.0% | 98.5% | 23.3% |
  | 87 (the D435's depth cameras) | 100.0% | 99.9% | 99.8% | 67.5% |
  | 90 | 100.0% | 100.0% | 99.9% | 84.7% |

  From 80 degrees on the object stays in view; wider lenses make it smaller (a can at the
  grasp is about 49 pixels wide at 87 degrees, 46 at 90, 80 at 60.4). 87 is a real width of
  the camera the G1 carries.
- **Cost:** objects look smaller than with the default lens. The colour image is wider than
  the real D435's colour camera (69 degrees); that would matter on the real robot, which this
  project doesn't claim. The first render, at 60.4 degrees, is superseded.

## D-045: The dataset's export format: GR00T-flavoured LeRobot v2.1, and LeRobot v3.0 (2026-11-04)

- **What:** [scripts/export_dataset.py](../scripts/export_dataset.py)
  ([src/pi_wbc/stage3/export.py](../src/pi_wbc/stage3/export.py)) writes each dataset in the
  layout GR00T N1.6 reads (LeRobot v2.1 plus `meta/modality.json`), with the names of GR00T
  N1.6's own `unitree_g1` data config:
  - one row per video frame, 25 per second: frame k shows the state control step 2k's command
    was applied to (D-043);
  - `observation.state`: the 43 joint positions (legs, waist, left arm, left hand, right arm,
    right hand), in the same order as NVIDIA's G1 datasets;
  - `action`, 35 values: left and right arm and hand joint targets (28), waist yaw, roll and
    pitch goals, pelvis height goal, and `navigate_command` (forward and sideways speed, turn
    rate): the expert's commands at that control step, which the VLA will send;
  - the instruction as `task_index` and `annotation.human.task_description`;
  - GR00T's own `gr00t/data/stats.py` (branch `n1d6`, commit 9b37aa1) adds `stats.json` and the
    relative arm statistics of its G1 config.

  LeRobot's own converter (`convert_dataset_v21_to_v30`, LeRobot 0.6.1) makes the LeRobot v3.0
  copy, run offline on a hard-linked copy, with LeRobot's quantile statistics added for π0.5
  ([scripts/check_lerobot_dataset.py](../scripts/check_lerobot_dataset.py): LeRobot's own
  functions on the same rows and sampled frames as its script, each episode decoded in one
  pass; identical to its script's numbers on the episodes compared, which its random-access
  decoding needs about 6 s each for).
- **Checks:** GR00T's `LeRobotEpisodeLoader` with its `unitree_g1` config loads all 1,000
  training episodes ([scripts/check_groot_dataset.py](../scripts/check_groot_dataset.py)):
  every state and action group has its size and equals the table, the instruction is the
  episode's, the decoded frames equal ffmpeg's (difference 0.00) and change between frames,
  and its training-sample builder returns 30-step action chunks. LeRobot's `LeRobotDataset`
  loads the v3.0 copy: on 12 episodes the rows equal the v2.1 tables, π0.5's 50-step chunks
  follow the rows and are marked as padding past the end, and the images equal the source
  frames.
- **Why:** GR00T reads LeRobot v2 with `modality.json`; its G1 names let stage 4 fine-tune
  under either its `UNITREE_G1` head (pretrained on NVIDIA's G1 data, same joint order) or
  `NEW_EMBODIMENT`. LeRobot's current format is v3.0, and its `pi05` policy normalizes state
  and action by quantiles.
- **Cost:** 25 frames per second where NVIDIA's G1 data has 50, so stage 4's action horizon is
  chosen for 25. The commands at odd control steps are not in the data; the VLA's command is
  held for two control steps. LeRobot's `pi05` pads state and action to 32 values, and ours are
  43 and 35; stage 4 must cut them for π0.5. The working hand's 7 targets are exactly open +
  s x (closed - open), s from 0 to 1 (largest error 6e-8 rad over all 1,088 recordings), and
  the idle hand holds its default pose, so 14 arm + 2 hand + 3 waist + 1 height + 3 velocity =
  23 command values lose nothing if the idle hand is held at its default; the state without
  the legs has 31 values.

## D-046: NVIDIA's controller as the task's low level (2026-11-04)

- **What:** `--low-level nvidia` (scripts/expert_rollout.py, scripts/replay_check.py;
  [src/pi_wbc/stage3/nvidia_wbc.py](../src/pi_wbc/stage3/nvidia_wbc.py)) runs NVIDIA's released
  Balance and Walk policies (D-004) under the same commands as ours (design sections 6-7). Its
  observation is built as in the Newton test from the task's commands: velocity as given;
  height = our pelvis-height command minus 0.04 m (the two controllers' nominal heights, 0.78
  and 0.74 m: the command's height is taken relative to each controller's nominal); torso
  roll, pitch and yaw = our waist roll, pitch and yaw goals. Arms and hands are set by the task,
  as for ours. Its leg and waist targets are converted into our action term's units, and
  [scripts/check_nvidia_targets.py](../scripts/check_nvidia_targets.py) checks that the task
  applies exactly them (largest difference 0.0 rad over 2 s of standing, walking and leaning).
- **Result:** the expert through NVIDIA's controller on training layouts 1000-1383, the ones
  ours ran on for D-041: 367 of 384 (95.6%, 95% interval 93.0-97.2%) against 361 (94.0%,
  91.2-96.0%). On the same layouts 352 succeed with both, 15 only with NVIDIA's, 9 only with
  ours, 8 with neither (exact paired test p = 0.31): no difference shown. NVIDIA's episodes are
  slower (median 37.7 s against 31.4 s); its failures are other objects pushed while the hand
  comes down (8) or reaches over the bin (4), where ours pushes them mostly in the retract (10).
  NVIDIA's own results file: logs/expert/nvidia/train-1000-1383.json.
- **Why:** the stage 5 grid needs NVIDIA's controller under the same command interface, and
  the matched demonstration set (design section 6) needs the expert to run through it.
- **Cost:** the height offset and the waist-as-torso mapping are this project's adapter
  choices, not NVIDIA's; its released checkpoints have no training code here to check them
  against.
- **The matched set (added the same day).** The expert through NVIDIA's controller on the
  training set's own layouts, seeds 10,000-11,087: 1,049 of 1,088 succeed (96.4%, 95% interval
  95.1-97.4%), against 1,010 (92.8%, 91.1-94.2%) through ours. On the same layouts 986 succeed
  with both, 63 only with NVIDIA's, 24 only with ours, 15 with neither (p = 3.5e-5). The gap is
  other objects pushed during the retract: 45 episodes with ours, 4 with NVIDIA's (the cause is
  not traced yet; a stage 5 lead). Run again through ours, 8 of those layouts (ones NVIDIA's
  controller passed) gave 6 successes and 2 pushes in the retract: these failures are mostly
  chance, which fits ours repeating runs less well (below). Every recording passes the replay check's first second, and
  974 of the 1,000 chosen episodes also succeed when their commands are replayed open loop
  (97.4%), against 695 of 1,000 with ours (D-042): small differences between runs grow far less
  under NVIDIA's controller. **NVIDIA's training set v1** = the first 1,000 qualifying episodes
  (seeds 10,000-11,036; 936 layouts shared with ours), by D-042's rule:
  results/stage3/dataset/train-v1-nvidia-manifest.json.
- **Amended by D-051 (2026-11-04):** the 367 against 361 comparison mixes code versions: ours
  ran before D-042's zero-velocity start, NVIDIA's after it. "Mostly chance" holds for which
  layouts fail, not for the rate: 2 repeats in 8 is more than chance gives at our 4.1% rate
  (p = 0.04), and the gap of 45 against 4 is not chance. NVIDIA's results file is committed as
  results/stage3/nvidia_wbc/expert-train-1000-1383.json, the 8-layout rerun as
  results/stage3/expert/retract-rerun.json.

## D-047: Training set v2 and a validation set (2026-11-04)

- **What:** the expert recorded training seeds 11,088-12,239 (1,076 of 1,152 succeed, 93.4%,
  95% interval 91.8-94.7%) and validation seeds 40,000-40,255, unused training-range seeds
  kept apart (241 of 256, 94.1%). By D-042's rule
  ([scripts/build_dataset_manifest.py](../scripts/build_dataset_manifest.py), which rebuilds
  v1's manifest exactly): **training set v2** = the first 2,000 qualifying episodes from seed
  10,000 (seeds 10,000-12,155; it contains v1; 6 successes dropped by the replay check; 1,484
  right-hand and 516 left-hand), and **validation set v1** = all 241 qualifying episodes.
  Manifests: results/stage3/dataset/train-v2-manifest.json, val-v1-manifest.json.
- **Why:** stage 4 can then measure what the second 1,000 episodes add, and track a validation
  loss on layouts it never trains on; test layouts stay for closed-loop success only.
- **Cost:** 71 minutes of GPU time for the recording and replay checks (05:17-06:28). The new runs' result files say commit
  eae88f1, but provenance stamps the commit when a file is saved: the runs started at 5d1eecd,
  and the commits between them added only export code they never import (the package's source
  hash is the same, e354b5f5d565). Two replay files say "dirty" for the same reason: two
  scripts they don't use were uncommitted.
- **Amended by D-051 (2026-11-04):** the source hash does not show that the code was unchanged:
  the digest covers every file in src/pi_wbc, eae88f1 adds src/pi_wbc/stage3/export.py, and the
  digests differ (b86574820090 at 5d1eecd, e354b5f5d565 at eae88f1; the one recorded was taken
  at save time). What shows it is `git diff 5d1eecd eae88f1`, which only adds files (the export
  code, its scripts and tests). Three files say "dirty", not two (the validation recording's
  too), and the validation runs started at eae88f1. Validation: 95% interval 90.6-96.4%.

## D-048: 50 frames-per-second versions of the datasets (2026-11-04)

- **What:** besides the 25 fps sets of D-043 and D-045, each dataset is also rendered and
  exported at 50 frames per second: one row and one video frame per control step, with that
  step's commands, as NVIDIA's own G1 datasets are. Stage 4 chooses between them.
- **Why:** the expert's recorded commands, replayed open loop through the closed-loop evaluation
  loop ([scripts/vla_eval.py](../scripts/vla_eval.py), the stage 1 controller, the 241
  validation episodes, success held 1 s within 60 s):

  | Commands sent | Success | 95% interval |
  |---|---:|---|
  | every control step's (50 Hz) | 171 of 241 (71.0%) | 65-76% |
  | the 25 fps dataset's, each held for two control steps | 120 (49.8%) | 44-56% |
  | the 25 fps dataset's, the second step taking the mean of it and the next | 143 (59.3%) | 53-65% |

  Paired on the same episodes, 50 Hz beats 25 Hz held (70 against 19 episodes, p = 5e-8) and
  averaged (51 against 23, p = 0.0015); averaging beats holding (56 against 33, p = 0.019).
  The expert corrects small errors at every control step, and a 25 Hz command stream loses much
  of that; a VLA re-plans every few frames, so its loss is smaller, but it has the same handicap.
  At 50 fps GR00T's own `unitree_g1` config (30-step chunks, 0.6 s) fits as NVIDIA trained it.
  The 50 Hz replay here (71%) agrees with the replay check's 162 of 241 (67%, D-042), so the loop
  itself adds no loss. The loss is not our controller's alone: NVIDIA's recorded commands (D-046), on
  241 of its matched set's episodes, succeed on 233 (96.7%, 93.6-98.3%) at 50 Hz and 173 (71.8%,
  65.8-77.1%) at 25 Hz held (66 against 6 episodes, p = 7e-14).
- **Cost:** twice the frames to render (training set v1: 1,579,583, in 66 min with other jobs
  on the GPU; its 25 fps render took 21 min alone), but only 1.3 times the video storage (3.8 GiB
  against 3.0 GiB: H.264 compresses the extra frames well); twice the policy calls in closed loop
  if a 50 fps model re-plans as often in frames.
- **Amended by D-051 (2026-11-04):** the loop and the replay check judge differently: the loop
  stops 1 s after the object comes to rest and so misses pushes during the retract, and labels
  a timeout "dropped"; the replay check judges at the end of the recording. On these 241
  episodes they disagree on 75 (42 succeed only in the loop, 33 only in the check), so 71%
  against 67% does not show that the loop adds no loss. The comparisons between command rates,
  all under the loop's own rule, stand.
- **Amended by D-052 (2026-11-04):** under the shared judge the same replays give 166, 119 and
  150 of 241; holding still costs about 20 points (p = 2.5e-6), but averaging against 50 Hz is
  no longer a shown difference (48 against 32 episodes, p = 0.09), and the loop and the replay
  check agree within noise (33 against 35, p = 0.90). Details: results/stage4/README.md.

## D-049: Results record the code their run started with (2026-11-04)

- **What:** `pi_wbc.provenance` takes the git state and the package's source digest once, when it
  is first imported (each script imports it at start), and every result the process saves
  records those, marked `"code_recorded_at": "process start"`. Package versions, GPU and time
  are still read at save time.
- **Why:** they used to be read when each result was saved. Overnight runs of several hours
  saved results stamped with commits made after they started (D-047): the code they ran was
  unchanged, which the source digest showed, but the stamp misled, and a merge into the
  checkout during a run would have recorded code the run never used.
- **Cost:** results saved before this change record the state at save time; the runs of
  2026-11-04 that crossed a commit are listed where they are used (D-047).
- **Amended by D-051 (2026-11-04):** the runs that crossed a commit took 13-35 minutes, not
  several hours, and besides D-047's, the expert's run on training layouts 1000-1383 (D-041)
  started at f1dd315 and was saved at 53195ba. The source digest covers src/pi_wbc, not
  scripts/, and showed nothing in D-047 (see its amendment).

## D-050: Stage 3 closes (2026-11-04)

- **What:** stage 3's finish line ([STAGE3_DESIGN.md](STAGE3_DESIGN.md) section 1) is met:
  - **The expert:** 364 of 384 unused test layouts (94.8%, 95% interval 92.1-96.6%), a table of
    failure causes and GIFs (D-041; [results](../results/stage3/README.md)). The interval's lower
    end clears 90%; the 95% target is met only to rounding.
  - **The dataset:** manifests with the layout seeds, split, commits, package versions, GPU and
    checksums (SHA-256 of every recording, and of every video in its render manifest); the
    replay check on every recorded episode (D-042); training set v1 (1,000 episodes), v2 (2,000),
    a validation set (241) and NVIDIA's matched set (1,000), at 25 frames per second, and ours
    also at 50 (D-047, D-048).
  - **The loaders:** GR00T N1.6's `LeRobotEpisodeLoader` loads every episode of training set v1
    (25 and 50 fps), v2, the validation set (25 and 50 fps) and NVIDIA's set, 5,482 episodes;
    LeRobot's `LeRobotDataset` loads the v3.0 copies of v1 and the validation set (25 and 50 fps),
    v2 and NVIDIA's set (12 episodes each, compared row by row) (D-045). v2 at 50 fps, finished
    later, was checked with GR00T's loader on a sample of 12 episodes and from disk in full.
- **Beyond the finish line:** NVIDIA's controller as the task's low level and the matched set
  (D-046), the closed-loop evaluation loop and the command-rate test (D-048), a GR00T fine-tune
  launcher, configs and cluster job for stage 4 (draft: [STAGE4_DESIGN.md](STAGE4_DESIGN.md)).
- **Left open:** the ideal-body low level (design section 7); why our controller pushes objects
  during the retract where NVIDIA's does not (D-046); OVRTX renders for the front page.
- **Why close now:** what stage 4 needs is in place and checked; the open items belong to stage 5.
- **Amended by D-051 (2026-11-04):** the finish line is met except in three points this entry
  glossed: the expert's 94.8% misses the 95% target by one episode (the 90% floor is met); the
  replay check is D-042's first-second check, not the design's "same outcome" (695 of 1,000
  re-run to the same end); and the only third-person GIF of the expert shows an earlier version on a
  development layout. Stage 3 still closes: stage 4 needs nothing from these.


## D-051: Stage 3 reviewed before its merge: the bench scenes' physics, and corrections (2026-11-04)

- **What:** four reviews of stage 3 before it went to main (the front page and results page;
  this log and the designs; the code behind the numbers, with the unit tests; privacy and
  licences) found one fault in the code and a set of statements stronger than their evidence.
  - **The grasp test and NVIDIA's controller bench ran on Isaac Lab's default physics.** Both
    scripts set the launcher's `physics` argument to `newton_mjwarp`, and Isaac Lab then
    replaces the scene's physics config with a fresh default one: 1 substep instead of 2, Euler
    integration, MuJoCo's contacts, a contact stiffness of 2,500 against 160,000. Everything
    else (the task, the expert, the recordings, the replay check, the rendering, the evaluation
    loop, `isaac_eval`) takes its physics from a task config and was not affected (checked field
    by field). Both scripts now name the preset's config, record what the solver runs with and
    refuse a run that differs (`pi_wbc.stage3.bench_physics`, with tests), and every run of
    results/stage3/nvidia_wbc and results/stage3/grasp was redone (the first files stay in git
    history). What changed is in D-032, D-034 and D-038: NVIDIA's controller does not fall
    standing with hanging arms but still drifts on the asset's heel, and stands still on the
    URDF's (D-038 holds); the grasp holds square objects and works at 2 substeps, so D-034's
    reasons for round objects and 4 substeps fall away, while both stay for stage 3's data.
  - **The evaluation loop and the replay check do not judge like the expert.** The loop stops
    1 s after the object comes to rest (so it never sees pushes during the retract, our
    controller's main failure), the replay check has no fall test, and both label a timeout
    "dropped", which stage 5 would count against the controller. Not changed in stage 3's code;
    one judge for all three, with timeouts labelled as such, comes first in stage 4.
  - **Statements corrected** in their entries: D-035, D-036, D-037, D-041, D-042, D-043, D-046,
    D-047, D-048, D-049 and D-050; on the results page and the front page, the replay check's
    drift over the full sets, the grasp's misses, samples described as every episode, the
    target of 95% (missed by one episode), "mostly chance", the render speed, the evaluation
    loop's status, and the stage 4 draft's stale lines.
  - **Added:** the loaders' check reports (results/stage3/export; the checks run in GR00T's
    and LeRobot's own environments and record no commit, versions or GPU), the 8-layout retract
    rerun (results/stage3/expert/retract-rerun.json), credits
    for NVIDIA's GR00T-WholeBodyControl, Isaac-GR00T, LeRobot and Unitree on the front page.
- **Why:** stage 1's bench faults were found after its merge (D-039, D-040); this review came
  before, and its findings were checked against the files before anything was changed.
- **Cost:** 16 minutes of GPU: 16 bench runs, a grasp GIF and two rounds of 7 grasp runs, done once
  before the fix was committed and again from its commit (9b5bd65), whose files are the ones kept.
  Not changed: the expert's 94.8%, the datasets and their checks, the matched set and the
  command-rate test. Stage 4 starts with the judge.

## D-052: One judge for the expert, the replay check and the evaluation loop (2026-11-04)

- **What:** every episode is judged by one module,
  [src/pi_wbc/stage3/judge.py](../src/pi_wbc/stage3/judge.py), from simulator state at every
  control step: in the closed-loop evaluation (`scripts/vla_eval.py`), in the replay check
  (`scripts/replay_check.py`, which now holds a recording's last command until the judge has
  ended the episode) and beside the expert's own labels in `scripts/expert_rollout.py` (both
  reported; the expert, its labels and its recordings are unchanged). A fall (pelvis below
  0.45 m or tilted more than 60 degrees) or another object moved more than 2 cm ends an episode
  at once; otherwise it ends 4.5 s after the target is first in a bin and out of the hand (its
  centre more than 12 cm from both palms, the expert's own test), or at 60 s, labelled by its
  state then: success, wrong_bin, dropped, knocked (pushed more than 3 cm before a hand reached
  it), missed_grasp or timed_out (never reached, or still held). Results:
  [results/stage4](../results/stage4/README.md).
- **Why:** D-051 found that the evaluation loop stopped 1 s after the object came to rest (so
  it never saw objects pushed while the arm withdraws, our controller's main failure), that the
  replay check had no fall test, and that both labelled every timeout "dropped", which stage 5
  would have counted against the controller. A VLA must be judged as the expert is. The 4.5 s:
  the expert takes 3.5-4.3 s from letting go to the end of its retract (median 4.24 s). The
  hand test: the expert carries the object low over the bin, and it passes the resting-in-bin
  test up to 3.3 s before the hand opens.
- **Checked:** judging the 1,088 training and 256 validation recordings again
  (`scripts/judge_recordings.py`, palms from the recorded joint angles on the controller's
  MuJoCo model), every one of the expert's 1,251 successes is a success. The 49 failures judged
  successes are all the expert's `knocked_other`: the push happened in the control step at
  which the expert stopped, which the recorder does not store (the largest push left in those
  recordings is 2.0 cm); live runs see it. The other label differences (9) are other names for
  the same grasp failures. D-048's replays under the judge, on the 241 validation episodes:
  50 Hz 166 (68.9%), 25 Hz held 119 (49.4%), averaged 150 (62.2%), the replay check 168
  (69.7%). Holding costs about 20 points (73 against 26 episodes, p = 2.5e-6) as before;
  averaging against 50 Hz is no longer a shown difference (48 against 32, p = 0.09; it was
  p = 0.0015). The loop and the replay check now agree within noise (33 against 35, p = 0.90).
- **Cost:** 51 minutes of GPU for the four replays; the replay check runs each episode up to
  4.5 s longer, and the evaluation loop reads the scene at every control step instead of every
  frame. The expert's success rates (D-041, D-046) stay as they were measured, under its own
  rule; on every episode the recordings can show, the two rules agree. Three of the replays
  record one uncommitted file (docs/STAGE4_DESIGN.md, text). D-048's NVIDIA replays
  under the judge (run afterwards, 2bfb33a): 235 of 241 at 50 Hz, 175 at 25 Hz held (63 against
  3, p = 1e-15), as before (233, 173).

## D-053: GR00T N1.6's first fine-tune: the smoke run, and the first full run's settings (2026-11-04)

- **What:**
  - **Smoke run** (cluster job 5784737: an A40 with 46 GB, code 484632c, GR00T 9b37aa1): 50
    steps at batch 32 on training set v1 at 50 fps under `UNITREE_G1` trained and saved. The
    loss fell from 1.30 to 1.04; after about 35 s of start-up it ran at 1.03 steps per second.
    A checkpoint is 23 GB (9.8 GB of weights and 13 GB of optimizer state), and the run writes a
    second copy of the final weights. The first attempt (job 5765490) failed in its first batch:
    the cluster image had no FFmpeg, so GR00T's video decoder (torchcodec) could not load and
    GR00T fell back to a backend its frame reader lacks. The image now has FFmpeg 6.1, the
    workstation's version (msi/pi-wbc.def), and the job checks the decoder before training.
  - **First full run:** the same data and tag (design section 4), batch 64, 20,000 steps (1.28
    million samples, about 0.8 passes over v1's 1.58 million frames), learning rate 1e-4,
    colour jitter on (GR00T's default), 8 data workers, a checkpoint every 2,000 steps with the
    last 2 kept, and the peak GPU memory in every log line (`scripts/groot_finetune.py`). If
    batch 64 does not fit in 48 GB, batch 32 with 2 accumulation steps. Before it,
    `scripts/groot_inference_test.py` loads the smoke checkpoint on the cluster
    (`msi/jobs/groot_check.sbatch`), and the run starts only if that passes.
- **Why:** NVIDIA's G1 example trains 10,000 steps at batch 1,024 on 8 GPUs (10 million
  samples). On one GPU, 20,000 steps at batch 64 take about 11 h on an A40 (from the smoke run's
  speed) and an estimated 6-8 h on an L40S: one 24 h job. Keeping 5 checkpoints would take about
  120 GB.
- **Cost:** about an eighth of NVIDIA's samples. Checkpoints are compared on the validation set
  afterwards; if its action error is still falling at the end, a second job resumes from the
  last checkpoint. The smoke run's GPU memory was not recorded; the full run's first log lines
  give it.

## D-054: GR00T's first closed-loop test: drifting relative arm targets, and the evaluation loop's sun (2026-11-07)

- **What:**
  - **First closed-loop result:** run 1's checkpoint 18,000 (D-053) on validation layouts
    40000-40255 (cluster job 6100921: an L40S, code 2bfb33a, 32 robots per batch, 15 steps of
    each 30-step chunk executed, 591 ms per call): 1 success in 256 (0.4%, 95% CI 0.1-2.2%). Of
    the rest, 237 ran out of time, never having a palm within 12 cm of the target, and 18 pushed
    or dropped an object. Its open-loop action error was small (MSE 0.0021).
  - **The evaluation loop lit the scenes wrongly.** The renderer turned each scene by its
    `scene_yaw` under one sun from -x (D-043). The loop instead turned the sun by +`scene_yaw`
    (the opposite way) and lit a whole batch with its first episode's sun. Now each episode's
    camera is rendered under its own sun, turned by -`scene_yaw`: one render per robot, since
    Newton has one sun. The first live frame now differs from the training video's first frame
    by 1.0-1.8 grey levels on average (8 episodes), the video compression's own noise, against
    11-40 before (6 of the 8 were recorded). The 1/256 above was measured with the wrong light.
  - **Diagnosis** (validation layouts 40000-40007 on the workstation, the policy's inputs and
    outputs saved with `scripts/vla_eval.py --dump`):
    - **The loop feeds the model correctly.** At the first call the live joint state equals the
      dataset's, and the first chunk is as close to the expert's with live inputs as with the
      training video's frame and state (arm RMS error 0.015 rad, walking commands 0.04, either
      way).
    - **The robot walks to the table.** 6 of 8 stop within 3-9 cm of where the expert stood
      when it began to raise its arm; 2 stop on the other side of the object.
    - **Then it stands still, because the arms drift.** GR00T's built-in G1 config predicts
      both arms relative to their measured positions at each call. Each prediction is off by
      about 0.02 rad in a consistent direction, and the next call starts from where the arm
      ended up, so the errors add up. The arms are 0.2 rad from the expert's pose (which barely
      changes before the raise) after 3 s and 1-1.8 rad after 29 s, the same way in every
      episode. The open-loop test starts every prediction from the recorded state, so it cannot
      show this. In arm poses never seen in training, the model does not ask for the reach: in
      7 of 8 episodes no call asked for more than 0.2 rad of arm motion in 30 s, and executing
      29 of each 30 steps changed nothing.
    - **The moment to reach is hard to tell, even on training frames.** On the expert's own
      frames 0.1 s before it raised its arm, 7 of 24 samples (3 per episode) predict the raise;
      0.5 s before, while the expert still waited, 6 of 24 do. The expert lines up in steps
      (0.15 rad/s turns, then 1 s still, until within 5 cm and 0.08 rad), so the frames before
      the reach look alike.
  - **Arm-hold test** (`--arm-hold 0.1`, a diagnostic: the arms keep their last targets unless
    a chunk moves an arm target more than 0.1 rad from them), validation layouts 40000-40015,
    the same checkpoint, the fixed lighting, code 39115a3: 2 successes in 16 with the hold
    (3-36%) against 0 without. A palm reached the target in at least 8 episodes with the hold (2
    successes, 6 missed grasps) and in none without: 8 against 0 on the same layouts, p = 0.008
    (sign test). A first run of the hold with uncommitted code gave 4 of 16.
  - **Run 2:** run 1's data and settings (D-053) with absolute arm targets.
    `scripts/groot_g1_absolute_arms.py` changes GR00T's `unitree_g1` config before training
    (both arms absolute; the hands, waist, pelvis height and walking commands already were) and
    keeps the model's G1 slot. GR00T saves the setting in each checkpoint, so its policy server
    decodes the arms the same way. Run 1's checkpoint 18,000 is evaluated again on the same 256
    validation layouts with the fixed lighting, as run 2's baseline. The planned run on training
    set v2 waits for this result.
- **Why:** an absolute target cannot add up: a held pose is one fixed number. The hold test
  shows the drift's effect without retraining, but it is a patch that also blocks arm
  corrections under 0.1 rad, which the fine grasp phases need, so only retrained models are
  reported as results. Run 2 keeps v1's data so that it differs from run 1 only in the arms.
- **Cost:** one more fine-tune (6-8 h on an L40S at run 1's settings, D-053) and a 30-minute
  evaluation. The lining-up pauses stay in the data; if run 2 still stands at the table, the
  next change removes the expert's still frames from the export, which needs no new rendering.
  Files: [results/stage4/closed_loop/](../results/stage4/closed_loop/).

## D-055: Run 2 hung when the cluster's home directory filled up, and was resumed from checkpoint 4,000 (2026-11-09; written up 2026-12-11)

- **What:** run 2's first job (cluster job 6188916: an L40S, code a47ed53) saved checkpoints
  2,000 and 4,000 in about 1 h 10 min, then wrote nothing more and held its GPU until the 24 h
  limit. The cause was storage: checkpoint 4,000 (about 22 GB) filled the cluster's home
  directory, and no later write went through. Four jobs submitted afterwards (6397279, 6397284,
  6397420, 6397421) failed within 4 s with exit code 0:53 and no log file, because their output
  files could not be created. After about 99 GB were deleted, the same command resumed from
  checkpoint 4,000 (job 6397869: an L40S, 8 h limit, 96 GB of memory) and finished: 16,000 steps
  in 4 h 48 min (0.93 steps per second), peak GPU memory 39.15 GiB, final loss about 0.005.
  Deleted on the cluster: the smoke run's output (31 GB), run 1's checkpoint 20,000 (23 GB), the
  optimizer state of run 1's checkpoint 18,000 (13 GB), run 1's second copy of its final weights
  (9.8 GB) and run 2's checkpoint 2,000 (22 GB). The workstation keeps the weights of both of
  run 1's checkpoints and the smoke run's final weights, each checked against the cluster's
  SHA-256 list before anything was deleted; the optimizer states and run 2's checkpoint 2,000
  are gone.
- **Why:** two wrong causes came first. Memory: the hung job had peaked at 58.8 GiB of its
  64 GiB, but run 1 had reached its full 64 GiB and finished. A faulty node: the hang and the
  first two failures were on one node, but the next two failed the same way on another. Then a
  one-line write on a login node answered "Disk quota exceeded". Nothing had pointed at
  storage: the job's log ends at the step-4,000 save with no error, the quota tool reports no
  limit for the home directory, and the group's storage showed 53% of its bytes and 75% of its
  files in use. The home directory held 189 GiB when it was full.
- **Cost:** about 23 h of an L40S held idle, and a day and a half between the hang (2026-11-07,
  15:38) and the resume (2026-11-09, 04:20). Run 1 can no longer be resumed, and its checkpoint
  20,000 exists only on the workstation. The resume asked for 8 h, not 24, so that a second
  hang would have cost less. Not done yet: GR00T's outputs still go to the home directory;
  before the next fine-tune they move to the group's storage, and the job checks at its start
  that it can write there (done in D-058, on the cluster's scratch storage instead). The first job's log was not copied to the workstation; its times
  above are from the cluster's job records, read at the time.

## D-056: Run 2: absolute arm targets end the drift, and checkpoint 20,000 solves 69.5% of the test layouts (2026-11-12; written up 2026-12-11)

- **What:**
  - **Run 2** (planned in D-054): run 1's data (training set v1 at 50 fps, 1,000 episodes) and
    settings (D-053: batch 64, 20,000 steps), with both arms predicted as absolute joint targets
    (`scripts/groot_g1_absolute_arms.py`). The saved processor config lists all seven
    `unitree_g1` action groups as absolute (read in checkpoints 2,000 and 4,000 on the cluster
    and in checkpoint 20,000 on the workstation).
  - **Validation layouts 40000-40255** (256 episodes each; an L40S, code a47ed53 with D-054's
    lighting fix, 32 robots per batch, 15 steps of each 30-step chunk executed, the shared judge
    of D-052):

    | Model | Success | 95% CI | Out of time (`timed_out`) |
    |---|---:|---|---:|
    | run 1, checkpoint 18,000 (relative arms) | 0 of 256 | 0.0-1.5% | 244 |
    | run 2, checkpoint 18,000 | 156 of 256 (60.9%) | 54.8-66.7% | 34 |
    | run 2, checkpoint 20,000 | 173 of 256 (67.6%) | 61.6-73.0% | 23 |

    Run 2's checkpoint 4,000, tested on the first 32 of these layouts before the resume deleted
    it (D-055): 6 of 32 (18.8%, 8.9-35.3%); checkpoints 18,000 and 20,000 solve 24 and 25 of the
    same 32.
  - **Checkpoint 20,000 is stage 4's GR00T model.** It is the end of the training schedule and
    has the higher validation count, but the two checkpoints are not shown to differ: paired on
    the 256 layouts, 55 are solved only by checkpoint 20,000 and 38 only by 18,000 (p = 0.10,
    sign test). The choice was made on validation, before the test run.
  - **Test layouts 60384-60767** (384 episodes, run once: cluster job 7007081, the same
    settings): **267 of 384 (69.5%, 95% CI 64.8-73.9%)**. The 117 failures: 48 `knocked_other`,
    32 `timed_out`, 18 `knocked`, 13 `missed_grasp`, 5 `dropped`, 1 `wrong_bin`. Cans and
    bottles are solved alike (70% and 69%). No episode of run 2 ended in a fall (928 episodes
    over the four runs). The scripted expert solved 94.8% of the same layouts (D-041).
- **Why:** the drift of D-054 was run 1's whole failure. With the lighting fixed, run 1 still
  solves none of the 256 layouts (244 run out of time), and the same data and settings with
  absolute arm targets solve six in ten at the same checkpoint. The validation and test rates
  of checkpoint 20,000 agree (67.6% and 69.5%), so choosing between two checkpoints on
  validation did not inflate the reported number.
- **Cost:**
  - One training run: one seed and one dataset size. The run on training set v2 (2,000
    episodes) has not been made (made since: D-058).
  - The test layouts have now been used once for this model; nothing is tuned against them.
  - The expert's 94.8% predates D-042's start at rest and uses the expert's own stopping rule.
    The layout-by-layout comparison waits for the expert's rerun on these layouts under the
    shared judge (design section 6; done in D-057).
  - The failure labels are the judge's alone, and none of GR00T's failures has been checked
    against a recording. The judge cannot tell a neighbour pushed aside from the wrong object
    picked up (both end the episode as `knocked_other`), nor a target never reached from one
    still in the hand at 60 s (both `timed_out`). Stage 5's attribution needs those splits.
  - The evaluations ran on the cluster without recordings, so there is no GIF of GR00T solving
    the task yet (made since: results/stage4/media/groot_pick_and_place.gif).
  - Compute: 6 h of an L40S for training (besides D-055's idle day) and about 2.5 h for the
    five evaluations.
  Files: [results/stage4/closed_loop/](../results/stage4/closed_loop/).

## D-057: The expert again on the test layouts, under the shared judge, beside GR00T layout by layout (2026-12-11)

- **What:** the scripted expert ran again on test layouts 60384-60767 with the current code
  (6ecaa2f, the workstation, 64 robots at a time), as the design's section 6 asked, so that
  every layout has the expert's outcome under the shared judge (D-052) beside GR00T's (D-056).
  - **The expert:** 361 of 384 (94.0%, 95% CI 91.2-96.0%) under the shared judge, and the same
    361 under its own rule; the two rules name 3 of the 23 failures differently. Its first run
    (D-041) solved 364 (94.8%). The two runs end differently on 21 layouts (9 solved only now,
    12 only then; p = 0.66, sign test): no difference is shown.
  - **Layout by layout** (GR00T: run 2's checkpoint 20,000, D-056):

    | | GR00T solves | GR00T fails |
    |---|---:|---:|
    | the expert solves (361) | 251 | 110 |
    | the expert fails (23) | 16 | 7 |

    The expert solves 110 layouts that GR00T does not, and GR00T 16 that the expert does not
    (p = 2e-18, sign test).
  - **GR00T does not fail where the expert fails.** It solves 69.5% of the layouts the expert
    solves and 16 of the 23 the expert does not (69.6%; p = 1.0, Fisher's exact test). 20 of
    the expert's 23 failures are another object pushed more than 2 cm; on those 20 layouts
    GR00T succeeds 13 times and pushes another object 3 times.
- **Why:** the comparison needs both high levels judged by one rule, on the same layouts, with
  the same code. D-041's number came from an earlier commit (before D-042's start at rest) and
  from the expert's own stopping rule.
- **Cost:** 11 minutes of the workstation's GPU. Stage 3's reported number stays 94.8% (D-041,
  the run made once for that purpose); 94.0% is the expert's number beside GR00T's. Each is one
  run, and one policy's outcome on a single layout changes between runs (21 of 384 for the
  expert), so only totals are compared: the 16 layouts that only GR00T solves do not show that
  GR00T is better anywhere. The expert's own failures do belong to layouts: of the 20 it
  failed in stage 3's run it fails 11 again here, where chance gives about 1 (p = 3e-10;
  corrected in D-063, the first version called its pushes chance). File:
  [results/stage4/judge/expert-test-60384-60767.json](../results/stage4/judge/expert-test-60384-60767.json).

## D-058: Run 3: twice the demonstrations, and no gain shown (2026-12-11)

- **What:**
  - **Run 3** is run 2 (D-056: absolute arm targets, batch 64, 20,000 steps) on training set v2
    at 50 fps: 2,000 episodes, which contain v1's 1,000 (D-047, D-048). Cluster job 9551199: an
    L40S, 6 h 0 min, code de8fc3c.
  - **Validation layouts 40000-40255** (256 episodes each; code de8fc3c, whose evaluation loop
    and source hash are run 2's; 32 robots per batch, the shared judge; checkpoint 18,000 on an
    A40, 20,000 on an L40S):

    | Model | Success | 95% CI | Out of time (`timed_out`) |
    |---|---:|---|---:|
    | run 2 (1,000 episodes), checkpoint 18,000 | 156 of 256 (60.9%) | 54.8-66.7% | 34 |
    | run 2, checkpoint 20,000 | 173 of 256 (67.6%) | 61.6-73.0% | 23 |
    | run 3 (2,000 episodes), checkpoint 18,000 | 175 of 256 (68.4%) | 62.4-73.7% | 26 |
    | run 3, checkpoint 20,000 | 164 of 256 (64.1%) | 58.0-69.7% | 44 |

  - **No gain is shown.** Paired on the 256 layouts (sign test): run 3's better checkpoint
    against run 2's chosen one, 43 layouts are solved only by run 3 and 41 only by run 2
    (p = 0.91); at 20,000 steps, 44 against 53 (p = 0.42); at 18,000 steps, 64 against 45
    (p = 0.08). Both checkpoints together solve 339 of 512 episodes (run 3) and 329 (run 2).
    Run 3's own two checkpoints differ as much as the two runs do (51 against 40, p = 0.29). All
    four models solve 66 of the layouts and none solves 15. Run 3's successes take a little
    longer (median 29.4 and 30.0 s to place the object, against 26.5 and 27.4 s).
  - **Run 2's checkpoint 20,000 stays stage 4's GR00T model.** Run 3 is not run on the test
    layouts.
  - **Where GR00T's outputs go** (D-055's open point): the group's storage has no folder this
    project may write to, so run 3 wrote to the cluster's scratch storage, linked from
    `logs/groot`. Files there are deleted after about 30 days. The fine-tune job now stops at
    its start if it cannot write 256 MB to its output folder (commit 74f15ca).
- **Why:** the test layouts are run once for the model that validation picks. Validation does
  not separate run 3 from run 2, so a test run of run 3 would be a second draw at the same
  number, and run 2's test result already exists.
- **Cost:** 6 h of an L40S and 1.4 h of evaluations. One run per dataset size, at the same
  20,000 steps, so each demonstration was seen half as often in run 3; a longer run on v2 was
  not tried. The result says that more demonstrations did not help at this training length,
  not that more data cannot help. Run 3's weights are on the scratch storage only and have not
  been copied to the workstation. Files:
  [results/stage4/closed_loop/](../results/stage4/closed_loop/) (`run3-*`).

## D-059: Through NVIDIA's controller GR00T never reaches: its joint readings, not its picture (2026-12-11)

- **What:**
  - **First try of the controller swap** (the workstation, run 2's checkpoint 20,000, validation
    layouts 40000-40007, code de8fc3c): 6 of 8 through our controller, 0 of 8 through NVIDIA's
    (D-046's adapter, the same commands). Through NVIDIA's the robot walks to the table, stands
    there and never moves its arms.
  - **Diagnosis** on 8 training layouts the expert solved through both controllers (10000-10003,
    10005, 10007-10009), each run made twice, code d3da842 (`scripts/vla_eval.py` gained
    `--vel-scale`, and the pelvis orientation in its dump):

    | Low level | Success | An arm moved more than 0.5 rad | Within 15 cm of the expert's stance |
    |---|---:|---:|---:|
    | ours | 6 and 7 of 8 | 7 and 8 | - |
    | NVIDIA's | 0 and 0 | 0 and 0 | 3 and 1 |
    | NVIDIA's, velocity commands rescaled | 0 and 0 | 1 and 0 | 5 and 6 |

    - **The controllers answer the same commands differently.** In the expert's recordings on
      120 layouts solved through both, the measured velocity over the commanded one is 0.84
      (ours) and 0.75 (NVIDIA's) forward, 0.68 and 0.60 sideways, 0.62 and 0.87 turning.
      Multiplying GR00T's velocity commands by the ratios (1.12, 1.13, 0.71) brings the robot to
      the expert's stance more often, and it still never succeeds. The stance is a side problem
      here, where no arm moves; "more often" is within 15 cm, a ruler D-062 shows is far too
      loose for a reach.
    - **At the table the model does not ask for the reach.** Through NVIDIA's controller the
      largest arm movement of an episode is 0.06-0.25 rad in all 16 unscaled episodes, against
      1.7-1.9 rad in 15 of the 16 through ours.
    - **The picture is not what stops it; the joint readings are.** The policy server was asked
      again with inputs mixed from two saved runs (6 layouts, 8 samples each; a raise = an arm
      target more than 0.3 rad from the arm within the chunk). From the run through ours: the
      call at which the raise began. From the rescaled run through NVIDIA's: a call at its
      stance.

      | Picture from | Joint readings from | Raises of 48 |
      |---|---|---:|
      | ours | ours | 45 |
      | NVIDIA's | NVIDIA's | 0 |
      | NVIDIA's | ours | 42 |
      | ours | NVIDIA's | 0 |

    - **Which readings.** Starting from our run one call before its raise (arms at rest; the
      model raises in 30 of 48 samples), one group of readings was replaced by NVIDIA's: the 12
      leg joints leave 0 raises, the 3 waist joints 7, the waist pitch alone 20, the 14 arm
      joints 2, the 14 hand joints 14. The other way round, from NVIDIA's run: our legs give 17
      raises of 48, any other single group 0, our legs and waist together 0, all our readings
      18. The leg joints differ by at most 0.06-0.16 rad between the two runs; the waist pitch
      is about 0.29 rad in ours and 0.24 in NVIDIA's. No single group explains it: the model's
      reach depends on small differences in most of its readings, the legs most.
    - **The same in closed loop.** `--state-shift` (commit 6b7755a) adds fixed offsets to the
      readings the model is given: ours one call before the raise minus NVIDIA's at its stance,
      averaged over 6 layouts (legs up to 0.06 rad, waist pitch 0.05). Through NVIDIA's
      controller with rescaled commands, on the same 8 layouts, an arm moved more than 0.5 rad
      in 3 of 8 episodes with the leg offsets and in 6 of 8 with the leg and waist offsets,
      against 1 and 0 without. None succeeded (5-6 ran out of time, 2-3 pushed another object).
  - **Run 4** tests this with a retrained model: run 2's data and settings, with GR00T reading
    only its arm and hand joints (28 of the 43 values;
    [scripts/groot_g1_arm_hand_state.py](../scripts/groot_g1_arm_hand_state.py)). A setup that
    keeps the waist exists as well and was not trained
    ([scripts/groot_g1_no_leg_state.py](../scripts/groot_g1_no_leg_state.py)). Checked before
    training: in GR00T's own data pipeline the remaining readings and all actions equal run
    2's on 9 samples, and a policy server whose saved config lacks the leg readings answers the
    evaluation loop, which still sends all 43. Both late checkpoints are evaluated through both
    controllers on the 256 validation layouts, and run 2's checkpoint 20,000 through NVIDIA's
    as the baseline.
- **Why:** D-032 expected that a VLA trained on demonstrations through one controller might do
  worse on another. The diagnosis says where: every demonstration shows the lower body as our
  controller holds it, and the model learned that posture as part of its cue to reach. GR00T
  does not command the leg and waist joints (it sends waist goals, a pelvis height and a
  velocity, and the controller moves them), so their readings are what a controller swap
  changes; the arms and hands it sets itself.
- **Cost:** the evidence before run 4 is small: 8 layouts, 48 samples per cell, and mixed
  inputs that no robot was ever in. The input swap, the stance comparison and the response
  ratios came from one-off scripts that are not in the repository; only their numbers are
  recorded here. The two shifted runs were made with `--state-shift` not yet committed. A
  model without leg and waist readings also cannot read its own crouch or lean. Run 4 costs 6 h
  of an L40S and five evaluations. Files:
  [results/stage4/controller_swap/](../results/stage4/controller_swap/).

## D-060: Run 4: without leg and waist readings GR00T sometimes works through NVIDIA's controller, and worse through ours (2026-12-12)

- **What:**
  - **Run 4** (D-059): cluster job 9674805, an L40S, 6 h 0 min (0.93 steps per second), peak
    GPU memory 39.15 GiB, code b038186. Its log lists the four arm and hand groups as the
    model's state, and its final loss is run 2's (about 0.005).
  - **Validation layouts 40000-40255** (256 episodes each; A40s, code b038186, the same judge
    and settings as run 2's evaluation, velocity commands not rescaled; the loop differs from
    run 2's only by D-059's two diagnostic options, both off):

    | Model | Through our controller | Through NVIDIA's controller |
    |---|---:|---:|
    | run 2, checkpoint 20,000 (reads all 43 joints) | 173 (67.6%, 61.6-73.0%) | 0 (0.0%, 0.0-1.5%) |
    | run 4, checkpoint 18,000 (reads arms and hands) | 121 (47.3%, 41.2-53.4%) | 13 (5.1%, 3.0-8.5%) |
    | run 4, checkpoint 20,000 | 118 (46.1%, 40.1-52.2%) | 37 (14.5%, 10.7-19.3%) |

    Run 2's number through ours is D-056's, measured a month earlier on an L40S.
  - **Through NVIDIA's controller the reach is no longer blocked.** Run 2 solves none of the
    256 layouts: 246 run out of time and 10 push another object. Run 4 solves 13 and 37
    (against 0: p = 2e-4 and 1.5e-11, sign test), and it now moves its arms: 56 and 67
    episodes end with another object pushed. The two checkpoints differ (32 layouts solved
    only by 20,000, 8 only by 18,000; p = 2e-4).
  - **Through our controller run 4 is worse than run 2.** At checkpoint 20,000 it solves 34
    layouts that run 2 does not and loses 89 that run 2 solves (p = 7e-7); at 18,000, 45
    against 80 (p = 0.002). Its two checkpoints agree (56 against 53, p = 0.85). 80 and 82
    episodes run out of time, against 34 and 23, and other objects are pushed earlier in the
    episode (median 17 s, against 22-26 s; corrected in D-061, the first version gave 18-19 s
    against 29-31 s). Its successes are as quick as run 2's (median 27 and
    24 s).
  - **Run 2's checkpoint 20,000 stays stage 4's GR00T model.** Run 4 is a diagnostic and is not
    run on the test layouts.
- **Why:** run 4 supports D-059 with a retrained model: the readings of joints the controller
  moves were part of what stopped the reach under NVIDIA's controller (run 4 still runs out
  of time there in 181 and 137 of 256 episodes). It also shows they were not
  noise. Through our own controller the model without them stops short of the reach, or
  reaches at the wrong moment, far more often, which fits a model that used its lower body's
  posture to tell that it has arrived and settled. And even without them the same model
  solves 46-47% through ours and 5-15% through NVIDIA's, so the readings were one channel of
  the mismatch between a VLA and a controller it was not trained with, not all of it (the
  controllers' different answers to velocity commands, D-059, were left as they are here).
- **Cost:**
  - Putting NVIDIA's controller under a GR00T trained on our controller's demonstrations does
    not compare the controllers: it measures the mismatch (0 of 256). D-032's grid has to
    handle that. The option that removes the confound is a second GR00T trained on NVIDIA's
    matched set (D-046: 1,000 episodes, exported at 25 fps only so far), with each model tested
    through both controllers. It is not decided here (done since: D-061).
  - One training run per setup. How run 4 fails is read from the judge's labels and times; the
    cluster runs kept no recordings, so no failure was watched.
  - Run 4's weights are on the cluster's scratch storage only (D-058).
  - Compute: 6 h of an L40S and about 5.5 h of A40s for the five evaluations.
  Files: [results/stage4/closed_loop/](../results/stage4/closed_loop/) (`run4-*`,
  `run2-ck20000-val-nvidia.json`).

## D-061: Run 5: GR00T trained on NVIDIA's controller's demonstrations solves 25% through it and none through ours (2026-12-12)

- **What:**
  - **The dataset.** NVIDIA's matched set (D-046: the expert through NVIDIA's controller, the
    1,000 chosen episodes, seeds 10,000-11,036) is rendered and exported at 50 frames per
    second, as D-048 did for ours: 1,857,611 rows and frames (ours: 1,579,583), rendered in
    50 min on the workstation (code b655b29), 4.4 GiB of video. Its layout is training set
    v1's at 50 fps (the same features and modality file). GR00T's loader reads all 1,000
    episodes
    ([groot-train-v1-nvidia-50fps.json](../results/stage3/export/groot-train-v1-nvidia-50fps.json)),
    and the check from disk matches every row and every video. No LeRobot v3.0 copy was made.
  - **Run 5** is run 2 (D-056) on this dataset with nothing else changed: absolute arm
    targets, all 43 joint readings, batch 64, 20,000 steps. Cluster job 9744976, an L40S,
    6 h 0 min (0.93 steps per second), peak GPU memory 39.14 GiB, code b038186. Its log names
    NVIDIA's 50 fps set as its dataset and lists run 2's state and action groups; its final
    loss is about 0.005, as run 2's.
  - **Validation layouts 40000-40255** (256 episodes each; L40S, code b038186, the same judge
    and settings as run 4's evaluations in D-060):

    | GR00T trained on demonstrations through | Tested through our controller | Tested through NVIDIA's controller |
    |---|---:|---:|
    | ours: run 2, checkpoint 18,000 | 156 (60.9%, 54.8-66.7%) | not run |
    | ours: run 2, checkpoint 20,000 | 173 (67.6%, 61.6-73.0%) | 0 (0.0%, 0.0-1.5%) |
    | NVIDIA's: run 5, checkpoint 18,000 | 0 (0.0%, 0.0-1.5%) | 64 (25.0%, 20.1-30.6%) |
    | NVIDIA's: run 5, checkpoint 20,000 | 0 (0.0%, 0.0-1.5%) | 65 (25.4%, 20.4-31.1%) |

  - **Each model works only through the controller that recorded its demonstrations.** Run 5
    through our controller solves none of the 256 layouts at either checkpoint, and 240 and
    242 of its episodes run out of time: the mirror of run 2 through NVIDIA's (246, D-059).
  - **Paired with its own controller, run 5 solves far fewer layouts than run 2.** On the same
    layouts at checkpoint 20,000, 124 are solved only by run 2 through ours and 16 only by
    run 5 through NVIDIA's (p = 7e-22, sign test); at 18,000, 116 against 24 (p = 1e-15).
    Run 5's two checkpoints have the same rate but share few layouts: 29 are solved by both,
    35 and 36 by one only.
  - **How run 5 fails through NVIDIA's controller** (checkpoints 18,000 / 20,000, with run 2
    through ours in brackets): another object pushed 107 / 100 (40 / 31), out of time
    46 / 52 (34 / 23), the grasp missed 25 / 25 (6 / 11), the target pushed away
    12 / 12 (13 / 11), dropped 1 / 1 (7 / 7), the wrong bin 1 / 1 (0 / 0). No fall. The pushes
    come early: 74 of 107 and 74 of 100 before 25 s (median 20.7 and 20.1 s; run 2 through
    ours: 22.5 and 26.3 s).
- **Why:** D-060 left the fair comparison open: a GR00T for each controller, each tested
  through both. Run 5 fills that grid, and the grid says two things.
  - **A swap under one VLA cannot rank controllers.** Both swapped cells are zero, so the
    fitting of a VLA to its controller (D-059) holds in both directions. Stage 5's grid
    (D-032) has to pair each controller with a VLA trained through it.
  - **The pairs differ, and not in the expert's order.** The scripted expert does a little
    better through NVIDIA's controller (96.4% against 92.8% on the same 1,088 layouts, D-046),
    and its recorded commands replay far more reliably there (97.4% against 69.5% of the
    chosen episodes). GR00T, with the same recipe and about the same final loss, solves 25%
    there against 68% through ours. What a controller is worth under an expert that reads the
    true state does not carry over to a policy that learns from that expert's demonstrations
    and a camera.
  - **A lead, not a finding.** In NVIDIA's demonstrations the expert takes 12.5 s from raising
    its arm to lifting the object (median over the 1,000 episodes; ours: 7.2 s), which is
    most of the 6 s by which those episodes are longer. Run 5's pushes fall in that
    stretch (the demonstrations lower the hand at 15 s and lift at 23 s, medians). The longer
    approach the expert makes under NVIDIA's controller may be what GR00T imitates badly.
    Nothing here tests that (tested since: it is not that; run 5 goes wrong earlier, in its
    walk to the table, D-062).
- **Cost:**
  - One training run and one seed per cell. The gap between the pairs (68% against 25%) is
    between two whole pipelines: the controller, the expert's behaviour through it and the
    model fitted to both. It does not say which part costs the 42 points. The same 20,000
    steps also cover NVIDIA's longer set 0.69 times and ours 0.81 times.
  - How run 5 fails is read from the judge's labels and times; the cluster runs kept no
    recordings, so no failure was watched.
  - Run 2's checkpoint 20,000 stays stage 4's GR00T model. Run 5 is not run on the test
    layouts. Its weights are on the cluster's scratch storage only (D-058).
  - **A correction to D-060.** It gave the median time of the pushes of run 4 through our
    controller as 18-19 s, against 29-31 s for run 2. Those medians also counted the episodes
    labelled `knocked`, which the judge ends at the 60 s limit, not at the push. Over
    `knocked_other` alone they are 16.7 and 16.6 s, against 22.5 and 26.3 s. Run 4 still
    pushes objects earlier; D-060 and the results page are corrected.
  - Compute: 50 min of the workstation's GPU for the render, 6 h of an L40S for the training
    and about 2.2 h for the four evaluations.
  Files: [results/stage4/closed_loop/](../results/stage4/closed_loop/) (`run5-*`).

## D-062: Run 5 fails in its walk up to the table: from the expert's stance it solves 30 of 32 layouts (2026-12-12)

- **What:** run 5's checkpoint 20,000 (D-061) was copied to the workstation and run through
  NVIDIA's controller on validation layouts 40000-40031 with every control step's pelvis,
  palm and object positions saved (`vla_eval.py --dump`, extended for this), beside run 2's
  checkpoint 20,000 through ours on the same layouts. All runs: the workstation's RTX 4070,
  eight robots at a time unless said, code b1d5e39 or 3f79da0, nothing uncommitted.
  - **Checks of the setup.** The scripted expert through NVIDIA's controller solves all 32 of
    these layouts, and its recorded commands, replayed through the evaluation loop with
    run 5's settings, solve all 32. Run 5 alone solves 10 (the cluster's run: 11 of the same
    32), and 15 in a second run made one robot at a time; no difference between the two is
    shown (9 layouts against 4, p = 0.27; the one-robot run could be 6 points worse or 37
    better). No batch effect is seen in the policy server either: asked about the same
    observations alone and in a batch of eight over the first 9 s of eight episodes (30
    policy calls, 8 samples a side), 0.72% of the 84,392 values that vary differ by more than
    three standard errors, against 0.64% when a second set of alone answers takes the batch's
    place and 0.96% for Student's t
    ([scripts/groot_batch_check.py](../scripts/groot_batch_check.py)). The cluster runs 32
    robots at a time; that size was not tested. One layout's outcome changes a lot from run to
    run: only 6 layouts are solved in both runs.
  - **Where the robot stands decides the episode**
    ([scripts/vla_stance.py](../scripts/vla_stance.py)). When the arm comes up, the expert has
    the target 0.44-0.47 m ahead of the pelvis and, toward the working hand, 0.135 m for its
    right hand and 0.183 m for its left (through ours 0.149 and 0.197 m; standard deviation
    1-3 cm from layout to layout). Each hand is measured from its own spot. Run 5 stands at
    the right distance (median 2 cm off) but often to one side. Over its two runs:

    | Sideways from the expert's spot | Run 5 through NVIDIA's (61 episodes) | Run 2 through ours (32) |
    |---|---:|---:|
    | up to 6 cm | 18 of 20 solved | 19 of 26 |
    | 6 to 10 cm | 7 of 10 | 2 of 5 |
    | 10 to 20 cm | 0 of 20 | 1 of 1 |
    | more than 20 cm | 0 of 11 | none |

    Run 5 reaches a stance within 6 cm in 20 of 61 episodes, run 2 in 26 of 32 (medians
    12.1 and 7.7 cm in run 5's two runs, 3.0 cm for run 2). The 61 episodes are two runs of
    the same 32 layouts, not 61 independent ones; each run alone shows the same split (7 of 8
    against 3 of 23, and 11 of 12 against 4 of 18). In three of the 64 episodes run 5 never
    raised an arm.
  - **The direct test.** A new diagnostic option (`--approach-recordings`) replays the
    expert's recorded commands until its arm starts to rise and hands the robot to the policy
    at its next call (up to 0.28 s later):

    | | Alone | The expert's walk-up, then the policy |
    |---|---:|---:|
    | Run 5 through NVIDIA's controller | 10 and 15 of 32 | 30 of 32 (93.8%, 79.9-98.3%) |
    | Run 2 through our controller | 22 of 32 | 28 of 32 (87.5%, 71.9-95.0%) |

    For run 5 the walk-up adds 20 layouts and loses none (p = 2e-6; against its second run,
    16 against 1, p = 3e-4). For run 2 the gain is not a shown difference (10 against 4,
    p = 0.18). From the expert's stance no difference between the two pairs is shown (4
    layouts against 2, p = 0.69; anywhere from 9 points for ours to 21 for NVIDIA's), and each
    policy uses the expert's hand on all 32 layouts.
- **Why:** D-061 found that the pair on NVIDIA's controller solves 25% of the validation
  layouts where the pair on ours solves 68%, and could not say which part of the pipeline
  costs the difference. On these 32 layouts it is the first walk to the table. Given the
  expert's walk-up, run 5 raises, reaches, grasps, carries, walks to the bin and places in 30
  of 32 layouts, so D-061's lead (the longer reach in NVIDIA's demonstrations) is not needed
  to explain its failures. Nor is the controller's footwork: the expert, through either
  controller, is within about 1 cm sideways of its final stance when its walking command
  first goes to zero. What differs is the VLA's walk-up. Its sideways error is already there
  when its last firm walking command ends (correlation 0.99 with the error when the arm comes
  up), and it then waits about 5 s without correcting it. The hand is not separated from the
  stance: the hand-over fixes both, and the moment of the first raise. Alone, run 5 uses
  another hand than the expert's in 17 of 61 episodes and then stands more than 6 cm from
  that hand's spot in 15 of them. Run 2 does so in 20 of 32 and stands within 6 cm in 15,
  where it solves 9 (with the expert's hand: 10 of 11), so the hand may cost run 2 something.
- **Cost:**
  - Why run 5's walk-up is less exact than run 2's is not known. One partial lead: before the
    arm comes up GR00T sends a firm sideways command (0.14 m/s or more) for a median 0.34 s
    where the expert sends one for 0.80 s through NVIDIA's controller and 0.50 s through ours,
    and fills the rest with weak commands that both controllers take as "stand" (NVIDIA's
    walks only above 0.05, ours above 0.1). That accounts for a few centimetres, not 10-20.
  - 32 layouts, one checkpoint of each run, on the workstation; the cluster's 256-layout runs
    kept no positions, so the 25% and 68% themselves are not taken apart here. One training
    run per setup: run 5's inexact walk-up may belong to this one fine-tune and not to
    NVIDIA's controller. The "spot" is the expert's mean stance for a hand, a rough ruler: in
    the two hand-over runs, where the robot stands about where the expert did, 2 and 2 of the
    32 stances measure more than 6 cm from it.
  - The timing and correlation figures in "Why" and the lead above come from one-off scripts
    that are not in the repository; the tables come from the two scripts named.
  - Two additions to [scripts/vla_eval.py](../scripts/vla_eval.py), both off by default: the
    per-step arrays in `--dump`, and `--approach-recordings`.
  - Compute: about an hour of the workstation's GPU, and a 9.2 GB copy of the checkpoint
    (five of its files checked against the cluster's hashes).
  Files: [results/stage4/walk_up/](../results/stage4/walk_up/); a clip of one failure:
  [results/stage4/media/run5_wrong_stance.gif](../results/stage4/media/run5_wrong_stance.gif).
- **Amended by D-063 (2026-12-12):** the stance table measured both hands from one spot (it
  read 17 of 19, 7 of 13, 1 of 20 and 0 of 9 for run 5, and 17 of 23, 2 of 4 and 3 of 5 for
  run 2); the batch check was given as 0.46% of 12,600 values against 0.3% by chance, on the
  first three policy calls only; the first version called the hand "not a cause", the two
  pairs "not different" and the setup "sound". The text above is the corrected one.

## D-063: Stage 4 audited: corrections to D-057 to D-062 (2026-12-12)

- **What:** every stage 4 number (D-054 to D-062, the stage 4 results page, the front page)
  was recomputed independently from the result files, the code added for D-062 was read for
  errors, and the weakest claims were tested again. No headline result changed. Corrected:
  - **D-057: the expert's failures belong to layouts.** It said the expert's pushes "look
    like chance in a run more than a property of a layout". Of the 20 test layouts the expert
    failed in stage 3's run it fails 11 again in D-057's rerun, where chance gives 1.2
    (p = 3e-10); for pushes alone, 10 of 16 (0.8 by chance). What stays: GR00T is not worse on
    those layouts (13 of 20 solved).
  - **D-062: a spot for each hand.** The expert stands differently for its two hands (the
    target 0.183 m to the side for its left and 0.135 m for its right through NVIDIA's
    controller, 0.197 and 0.149 m through ours), and
    [scripts/vla_stance.py](../scripts/vla_stance.py) measured both from one mean. Measured
    from each hand's own spot, run 5 solves 18 of 20 episodes within 6 cm, 7 of 10 at
    6-10 cm, 0 of 20 at 10-20 cm and 0 of 11 beyond (it read 17 of 19, 7 of 13, 1 of 20 and
    0 of 9); run 2 solves 19 of 26, 2 of 5 and 1 of 1 (17 of 23, 2 of 4, 3 of 5). In the
    hand-over runs 2 and 2 of 32 stances are more than 6 cm from the spot (8 and 4).
  - **D-062: the hand.** "Not a cause" was not supported. The hand-over fixes the hand, the
    stance and the moment of the first raise together, and at a good stance run 2 solves 9 of
    15 layouts with another hand than the expert's against 10 of 11 with the expert's.
  - **D-062: the batch check.** "0.46% of 12,600 values against 0.3% by chance" was off on
    both sides: about a third of the 35 command values never vary and count for nothing, and
    with 12 samples a side Student's t puts 0.66% of values beyond three standard errors. It
    also covered three policy calls. Counted properly that run gives 0.82% of the 6,120 arm
    and velocity values. Run again over the first 9 s of eight episodes (30 policy calls, 8
    samples a side) with a control: 0.72% of the 84,392 values that vary with the batch,
    0.64% with a second set of alone answers in its place, 0.96% for Student's t
    ([scripts/groot_batch_check.py](../scripts/groot_batch_check.py)).
  - **Wording.** "Do not differ", "level" and "not the cause" from tests on 32 layouts now
    read "no difference shown", with the range the data allow. D-060's "confirms" reads
    "supports" (run 4 still runs out of time through NVIDIA's controller in 181 and 137 of
    256 episodes). The front page's "no measurable gain" for run 3 reads "showed no gain"
    (at 18,000 steps of each, run 3 leads 64 layouts to 45, p = 0.08). D-062's 61 episodes
    are marked as two runs of the same 32 layouts. Statements that rest on one training run
    say so.
  - **Small numbers.** D-061's gap is 42 points, not 43. D-058's median is 26.5 s, not
    26.6. The judge section's retract time is 2.8-4.3 s, not 3.5-4.3. Run 1 first solved 1 of
    256 layouts, not none (front page). The 0.06-0.16 rad range of D-059 is the legs', not
    "leg and waist" (front page). Run 4's "three to four times as many" episodes out of time
    is two to four. The hand-over happens at the policy's next call, up to 0.28 s after the
    arm starts to rise.
  - **Code.** The stance script: a spot per hand, no hand for an episode in which no arm
    rose, one rule for "within 6 cm". The batch check: only values that vary, two references.
    [scripts/vla_eval.py](../scripts/vla_eval.py): result files record the number of robots
    per batch, and a recording that never raises an arm stops a hand-over run.
- **Why:** these pages are what a reader has. The audit found that the numbers reproduce:
  every Wilson interval, sign test, label table and seed range in stage 4, the stance
  geometry and the replayed commands. What it found wrong was mostly the reading: one
  sentence against its own data (D-057), one measure too coarse (the spot), one chance level
  miscounted, and conclusions worded past 32 layouts and one training run.
- **Cost:**
  - Stated, not fixed: no file in the repository holds D-054's diagnosis figures, D-059's
    input swap and its arm-movement figures, or the training logs; "never reached" is read
    from `timed_out`, which also covers an object still held at the end; the walk-up runs made
    before this entry do not record their batch size (their file names tell them apart).
  - Limits that stay: one training run per setup, so the gap between the two pairs (D-061)
    and run 5's inexact walk-up (D-062) may belong to single fine-tunes; GR00T's sampling
    noise is not seeded and each layout is run once; the cluster's batch of 32 was not tested
    against smaller ones.
  - Stages 1 and 3 were not audited again (they were in D-040 and D-051).
  - Compute: about 20 minutes of the workstation's GPU for the batch checks.
  Files: [results/stage4/walk_up/](../results/stage4/walk_up/) (`stance-*.json` and
  `batch-check.json` remade).

## D-064: Snapping GR00T's weak velocity commands does not tighten its walk-up (2026-12-12)

- **What:** a diagnostic option in [scripts/vla_eval.py](../scripts/vla_eval.py),
  `--snap-velocity` (off by default), makes the policy's velocity commands look like the
  expert's, which are zero or at least 0.15 m/s (0.15 rad/s for turning): a component below
  half that minimum becomes zero, and one between half the minimum and the minimum becomes
  the minimum. On validation layouts 40000-40031 (the workstation, eight robots at a time,
  code 27c68e0), beside D-062's runs without it:

  | | Solved, alone | Solved, snapped | Stance within 6 cm, alone | Snapped | Median sideways error, alone | Snapped |
  |---|---:|---:|---:|---:|---:|---:|
  | Run 5 through NVIDIA's controller | 10 and 15 of 32 | 13 of 32 | 8 of 31 and 12 of 30 | 7 of 32 | 12.1 and 7.7 cm | 9.9 cm |
  | Run 2 through our controller | 22 of 32 | 24 of 32 | 26 of 32 | 24 of 31 | 3.0 cm | 3.3 cm |

  Layout by layout no change is shown: for run 5, 9 layouts against 6 (p = 0.61) and 3
  against 5 (p = 0.73) against its two earlier runs; for run 2, 6 against 4 (p = 0.75).
- **Why:** D-062 left one lead for run 5's inexact walk-up: GR00T sends weak commands that
  both controllers take as "stand" where the expert sends a firm one. If that were the cause,
  turning the weak commands into firm ones or into none should tighten the stance. It does
  not, for either model. The sideways error is in where the firm commands themselves end.
- **Cost:** 32 layouts and one run per setting, where one layout's outcome changes a lot from
  run to run (D-062), so a small effect would not show; the stance, measured on every
  episode, does not move either. Why run 5's walk-up is less exact than run 2's stays open.
  13 minutes of the workstation's GPU. Files:
  [results/stage4/walk_up/](../results/stage4/walk_up/) (`run5-nvidia-snap.json`,
  `run2-ours-snap.json`, `stance-*-snap.json`).

## D-065: Stage 4 closes with GR00T N1.6; π0.5 moves to the end (2026-12-12)

- **What:** stage 4's finish line (success rates with Wilson intervals on frozen test layouts,
  failure labels and clips) is met for GR00T N1.6: run 2's checkpoint 20,000 solves 267 of the
  384 test layouts through our controller (69.5%, 64.8-73.9%, D-056), every episode has the
  shared judge's label, and a clip of one of its successes is on the front page (one of
  run 5's failures is on the results page).
  π0.5, the plan's second model, is not started. It moves to the end of the project, after
  stage 5, and is optional there. Stage 5 starts.
- **Why:** stage 5 is what answers the project's question (which layer fails, and does the
  controller matter). The audit (D-063) found that what the stage 4 results lack is a second
  training seed, not a second model. π0.5 is about a week of work on its own: LeRobot's π0.5
  takes at most 32 state and 32 action values (ours: 43 and 35), so it needs a new export,
  then an install on the cluster and a gated tokenizer.
- **Cost:** stage 4 ends with one VLA, and the plan's comparison of two models is not made
  unless the end leaves time for it. What stage 4 hands to stage 5:
  - two pairs of a GR00T and the controller it was trained through: run 2 with ours, run 5
    with NVIDIA's (D-061);
  - the tools: the shared judge, per-step recordings (`--dump`), the stance measure, the
    hand-over and snap diagnostics, the batch check;
  - the open points: one training run per setup, sampling that is not seeded, each layout run
    once, and no cause yet for run 5's inexact walk-up (D-062 to D-064). The weights of runs 3
    and 4 are on the cluster's scratch storage only (D-058).

## D-066: Stage 5's design is accepted (2026-12-12)

- **What:** [STAGE5_DESIGN.md](STAGE5_DESIGN.md) is the plan for stage 5, with its nine
  choices settled:
  1. the test layouts stay single-use (D-056's 267 of 384 is the test number); stage 5's
     tables are on the 256 validation layouts, and the levels of the harder conditions are
     chosen on development layouts first;
  2. run 2 and run 5 are each trained a second time with another training seed;
  3. every layout is evaluated twice, with two sampling seeds;
  4. our ablated controllers go under a VLA only as a 32-layout pilot; no VLA is trained per
     ablated controller;
  5. the ideal body (D-032) is built last, for the expert's rows only, and dropped if time is
     short;
  6. the plan's four harder conditions (heavier objects, a slippery floor, pushes, sensor
     delay) are run at two levels each;
  7. the task is not ported to MuJoCo;
  8. what is released, and under which licence, is decided at the end and before any upload;
  9. the expert's controller grid runs on the cluster.
- **Why:** stage 4 showed that a controller can be judged under a VLA only if the VLA was
  trained through it (D-059 to D-061), and that the stage 4 numbers rest on single training
  runs, sampling that is not seeded and one pass per layout (D-063). The design puts
  repeatable evaluations and second training runs first, reads failure causes from recorded
  state, and compares the ablated controllers where no mismatch can enter: under the expert.
- **Cost:** about a week and a half, most of it queue time: 12 h of an L40S for the two
  training runs and roughly 24 h for the evaluations. D-032's grid loses its "ideal body under
  the VLA" cell and, unless the pilot of choice 4 works, the "ablated controller under the VLA"
  cells. One more VLA per controller (about 8 h each) would restore them and is not planned.

## D-067: Evaluations get a sampling seed, two passes and every step's state; the same seed does not make a run repeat (2026-12-12)

- **What:** part A of [STAGE5_DESIGN.md](STAGE5_DESIGN.md).
  - **A sampling seed.** [scripts/groot_server.py](../scripts/groot_server.py) starts GR00T's
    own policy server unchanged with one more endpoint, `seed`; `vla_eval.py --policy-seed`
    calls it at the start of every batch of robots and writes the number into the result
    file. Asked the same observations after the same seed, the server gives the same answers
    (largest difference 0); after another seed, different ones.
  - **The cluster evaluation**
    ([msi/jobs/groot_closed_loop.sbatch](../msi/jobs/groot_closed_loop.sbatch)) runs one pass
    per sampling seed, keeps every control step's joint, pelvis, palm and object positions
    (no pictures) and writes each pass's stance table. A pass whose result exists is skipped.
  - **A training seed**: `groot_finetune.py --seed` sets GR00T's `data.seed`. Runs 1 to 5 all
    used its default, 42.
  - **The same seed does not make a closed-loop run repeat.** Two runs of the same eight
    validation layouts with sampling seed 1 (the workstation, eight robots at a time, code
    68ccfca; [scripts/vla_repeat.py](../scripts/vla_repeat.py)):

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

- **Why:** D-063 named the sampling noise as a reason closed-loop numbers move between runs.
  It is one reason, not the only one. The runs start from identical states and get identical
  first answers, and still differ in the eighth decimal after one control step: the
  simulation, on the GPU, does not compute the same step twice to the last bit. The closed
  loop grows that to a thousandth of a radian in ten steps, so the policy's second call
  already sees another state. A seed therefore names a run's sampling noise; it cannot make
  the run repeat.
- **Cost:**
  - No closed-loop number in this project can be reproduced exactly, with or without a seed.
    Totals over many layouts and passes are what can be compared; one layout's outcome is a
    draw. D-066's two passes per layout stay, with seeds 1 and 2.
  - Eight layouts and one pair of runs per controller: enough to show that runs do not
    repeat (0 of 16 episodes end at the same time), not to say how often their labels agree.
  - Whether the simulation can be made exactly repeatable was not looked into.
  - About 20 minutes of the workstation's GPU. Files:
    [results/stage5/repeat/](../results/stage5/repeat/).

## D-068: The gap between the two pairs holds on a second training run, and where the robot stands explains it on all 256 layouts (2026-12-13)

- **What:** part B of [STAGE5_DESIGN.md](STAGE5_DESIGN.md), and the stance measure of D-062
  at full size.
  - **Two new training runs**, each a copy of an old one with training seed 43 in place of
    GR00T's default 42: run 6 is run 2 (demonstrations through our controller), run 7 is
    run 5 (through NVIDIA's). Cluster jobs 9816456 and 9816457, an L40S, 5 h 59 min each (0.93
    steps per second), peak GPU memory 39.14 GiB, code 28c3109; final losses 0.0053 and 0.0047
    (runs 2 and 5: 0.0054 and 0.0048).
  - **Validation layouts 40000-40255, each model through its own controller, two passes**
    (sampling seeds 1 and 2, D-067; A40s, 32 robots at a time, code 28c3109, the same judge
    and settings as stage 4; checkpoint 20,000 of each, fixed beforehand):

    | Model | Trained through | Training seed | Pass 1 | Pass 2 |
    |---|---|---:|---:|---:|
    | run 2 | ours | 42 | 177 (69.1%, 63.2-74.5%) | 180 (70.3%, 64.4-75.6%) |
    | run 6 | ours | 43 | 176 (68.8%, 62.8-74.1%) | 172 (67.2%, 61.2-72.6%) |
    | run 5 | NVIDIA's | 42 | 79 (30.9%, 25.5-36.8%) | 84 (32.8%, 27.4-38.8%) |
    | run 7 | NVIDIA's | 43 | 66 (25.8%, 20.8-31.5%) | 64 (25.0%, 20.1-30.6%) |

  - **The gap holds.** Either model of one pair against either of the other, pass by pass,
    the pair on our controller solves 34 to 45 points more (eight comparisons on the same
    layouts, each p below 1e-14, sign test).
  - **The training seed.** Run 6 against run 2 shows no difference (38 layouts against 39,
    p = 1.0; 34 against 42, p = 0.42). Run 7 is below run 5 by 5 and 8 points (26 against 39,
    p = 0.14; 20 against 40, p = 0.013).
  - **The two passes** of a model agree in total within 2 points, and still 60 to 81 of the
    256 layouts are solved in only one of them.
  - **Where the robot stands**, from every control step's state kept on the cluster
    ([scripts/vla_stance.py](../scripts/vla_stance.py); both passes of each model; distances
    from the expert's spot are sideways, along the table):

    | | Stance within 6 cm of the expert's spot | Solved there | Solved 10 cm or more off | Median sideways error |
    |---|---:|---:|---:|---:|
    | run 2, through ours | 390 of 487 episodes | 319 | 2 of 25 | 2.8 cm |
    | run 6, through ours | 404 of 504 | 325 | 2 of 36 | 2.9 and 3.1 cm |
    | run 5, through NVIDIA's | 147 of 504 | 111 | 0 of 261 | 10.5 and 10.8 cm |
    | run 7, through NVIDIA's | 122 of 510 | 83 | 1 of 295 | 12.4 and 11.3 cm |

    The pair on our controller stands within 6 cm in 80% of its episodes, the pair on
    NVIDIA's in 27%. From a stance within 6 cm they solve 81% and 72%; from 10 cm or more
    off, 4 of 61 and 1 of 556.
- **Why:** D-063 named one training run per setup as the stage 4 results' main weakness: the
  gap between the pairs (D-061), and the inexact walk-up of the pair on NVIDIA's controller
  (D-062, on 32 layouts), might have belonged to single fine-tunes. They do not. A second
  fine-tune of each recipe gives the same picture, on all 256 layouts and in both passes: the
  models trained through NVIDIA's controller stop in the wrong place three times in four, and
  from the wrong place almost nothing is solved.
- **Cost:**
  - Two training runs per recipe, not more: enough to say the gap is not one run's accident,
    not to put a number on run-to-run spread. Run 7 against run 5 suggests it is several
    points for the pair on NVIDIA's controller.
  - Runs 6 and 7 were given `--seed 43`, which the launcher writes into GR00T's `data.seed`.
    The job logs do not print it; the configuration saved with each run on the cluster was
    read back on 2026-12-22 and says seed 43 for both.
  - Run 5's single pass in stage 4 gave 65 of 256 (D-061); its two passes here give 79 and
    84 (against the old pass: 43 layouts to 29, p = 0.12, and 45 to 26, p = 0.03). Run 2's 173
    is matched (177 and 180). Whether run 5's difference is chance or something between the
    two evaluations (an L40S then, A40s now; sampling seeded now) is not known.
  - At a stance within 6 cm both pairs solve less often with another hand than the expert's
    (ours 73% against 86%; NVIDIA's 52% against 82%), so the hand costs something of its own;
    D-062 could only suspect it.
  - Why the models trained through NVIDIA's controller walk up less exactly is still open.
  - The stance tables were made on the cluster; the path of the per-step state they name is
    cut to its folder name in the repository's copies (the full path holds an account name),
    and the stance script now records such paths that way itself.
  - Compute: 12 h of an L40S for the trainings, 8 h of A40s for the four evaluations.
  Files: [results/stage5/pairs/](../results/stage5/pairs/).

## D-069: Given the expert's walk-up, the gap between the two pairs is gone, and slightly reversed, on all 256 layouts (2026-12-23)

- **What:** the first test of part C of [STAGE5_DESIGN.md](STAGE5_DESIGN.md): D-062's hand-over
  at full size. The expert's recorded commands walk the robot to the table; at the first
  policy call after its arm starts to rise, GR00T takes over (`vla_eval.py
  --approach-recordings`). Validation layouts 40000-40255, all four models of D-068, each
  through its own controller, two passes (sampling seeds 1 and 2), the settings of D-068
  (cluster, 32 robots at a time, code bc79cb3). The comparison
  ([scripts/vla_handover.py](../scripts/vla_handover.py)) was written before any result was
  seen.

    | Model | Trained through | Alone, passes 1 and 2 (D-068) | After the expert's walk-up | Gained and lost layouts |
    |---|---|---:|---:|---:|
    | run 2 | ours | 177 and 180 | 222 (86.7%, 82.0-90.3%) and 222 (86.7%, 82.0-90.3%) | +66 -21, +64 -22 |
    | run 6 | ours | 176 and 172 | 225 (87.9%, 83.3-91.3%) and 217 (84.8%, 79.9-88.7%) | +66 -17, +70 -25 |
    | run 5 | NVIDIA's | 79 and 84 | 241 (94.1%, 90.6-96.4%) and 245 (95.7%, 92.5-97.6%) | +167 -5, +163 -2 |
    | run 7 | NVIDIA's | 66 and 64 | 236 (92.2%, 88.2-94.9%) and 244 (95.3%, 92.0-97.3%) | +173 -3, +180 -0 |

  - **Every model gains** (each pass: p below 1e-5, sign test on the same layouts): 16 to 19
    points for the pair on our controller, 63 to 70 for the pair on NVIDIA's.
  - **The gap is gone and slightly reversed.** Alone, the pair on our controller solves 34 to
    45 points more. After the walk-up it solves 4 to 11 points *less* in all eight
    comparisons (p below 0.05 in six; 0.059 and 0.12 in the other two).
  - **Against the expert on the same layouts** (shared judge: 245 of 256 through ours, 243
    through NVIDIA's), no difference is shown for the pair on NVIDIA's controller (p = 0.21
    to 1.0); the pair on ours is 20 to 28 layouts below it (p = 0.002 or less).
  - **What still fails**, over four passes: 138 of 1,024 episodes for the pair on our
    controller (64 pushed another object, 34 out of time, 17 dropped, 12 missed the grasp, 11
    pushed the target away), 58 of 1,024 for the pair on NVIDIA's (20, 23, 3, 7, 5). No
    episode ended in a fall.
  - **The reversal is on right-hand layouts.** Where the expert works with its right hand the
    pair on ours solves 646 of 736 episodes and the pair on NVIDIA's 726; with its left hand
    both solve 240 of 288.
- **Why:** D-068 showed that where the robot stands goes with success. That is a correlation:
  a model that stands badly could also reach badly. Here the walk-up is replaced and nothing
  else, and the 34 to 45 points disappear. The gap between the pairs is therefore made in the
  walk-up, and the reach, grasp, carry and placement learned through NVIDIA's controller are
  not worse. This replaces D-062's 32 layouts as the evidence.
- **Cost:**
  - The hand-over fixes the stance, the choice of hand, the heading and the moment the arm
    first rises, all together. It does not say which of them matters.
  - It says where the gap arises, not why a model trained through NVIDIA's controller walks
    up less exactly. That is still open.
  - Why the pair on our controller does less well than the other after the walk-up is not
    known. The split by hand was looked at after the results were in: a lead, not a test.
  - The two passes share layouts, so the pooled counts are not independent samples; each pass
    alone shows the same. Eight comparisons between pairs, not corrected for their number.
  - Validation layouts only. The optional second test (the policy's walk-up, then the expert)
    is not built: the first leaves the walk-up's share clear. The table of failures by phase
    and layer is still to be made.
  Files: [results/stage5/handover/](../results/stage5/handover/).

## D-070: Most failures start in GR00T's walk to the table; no robot fell, and the controller mostly behaves as it does under the expert (2026-12-23)

- **What:** part C's failure table ([STAGE5_DESIGN.md](STAGE5_DESIGN.md), section 5), for all
  four models of D-068, alone and after the expert's walk-up (D-069): 16 passes over the 256
  validation layouts, 4,096 episodes, 1,246 of them failed.
  - **The rule** was written, tested and committed (4a553cd) before any failure was looked at.
    [scripts/failure_measure.py](../scripts/failure_measure.py) measures every episode and the
    expert's recordings with the same code; [scripts/failure_table.py](../scripts/failure_table.py)
    takes the limits from the expert's solved episodes through the same controller (99th
    percentile) and applies them. An episode went wrong first in the walk if no arm came up or
    the stance was over the limit (sideways 4.4-4.5 cm through our controller, 6.6-6.8 cm
    through NVIDIA's); otherwise in the phase it ended in. The controller is named if the robot
    fell, drifted while told to stand, missed a firm velocity command, or held another lean or
    height than commanded, by more than the limit; otherwise the VLA is.
  - **Where failed episodes went wrong first:**

    | | Failed | Walk to the table | Reach and grasp | Carry | Withdrawing the arm |
    |---|---:|---:|---:|---:|---:|
    | Alone, our controller | 319 of 1,024 | 225 (71%) | 46 | 27 | 21 |
    | Alone, NVIDIA's | 731 of 1,024 | 667 (91%) | 56 | 7 | 1 |
    | After the expert's walk, ours | 138 of 1,024 | 71 | 18 | 19 | 30 |
    | After the expert's walk, NVIDIA's | 58 of 1,024 | 7 | 35 | 15 | 1 |

  - **The controller's part.** No robot fell. The rule names the controller in 27 of 319 and
    121 of 731 failures alone, and in 17 of 138 and 22 of 58 after the expert's walk. The same
    test fires on solved episodes too, so these are upper bounds:

    | Controller over a limit | In failures | In solved episodes |
    |---|---:|---:|
    | In the walk, alone, ours | 9 of 225 (4%) | 31 of 705 (4%) |
    | In the walk, alone, NVIDIA's | 96 of 667 (14%) | 55 of 293 (19%) |
    | After a good walk, alone, ours | 18 of 94 (19%) | 92 of 705 (13%) |
    | After a good walk, alone, NVIDIA's | 25 of 64 (39%) | 74 of 293 (25%) |
    | After a good walk, hand-over, ours | 14 of 67 (21%) | 154 of 886 (17%) |
    | After a good walk, hand-over, NVIDIA's | 20 of 51 (39%) | 194 of 966 (20%) |

  - **Checks made after the table was read** (`checks` in the output file):
    - *The limits.* With the 95th percentile or the expert's largest value the walk's share
      moves between 62% and 80% alone through ours and 90% and 94% through NVIDIA's; with one
      6 cm stance limit for both it is 54% and 91%.
    - *Dropped objects.* The rule names the controller for 10 of 13 objects dropped in the
      carry through ours. In all 10 every peak came after the object had left the hand, so the
      lean looks like a consequence. After the expert's walk: 7 of 11.
    - *The reversal of D-069.* It is 80 episodes, all on right-hand layouts (90 failures
      against 10). 40 of the 80 are stances that were still over the limit when the arm came
      up. 29 are other objects pushed while the right arm is pulled back, about 2.5 s after the
      target was placed: 30 such failures through ours, 1 through NVIDIA's.
- **Why:** this is stage 5's question, which layer fails. The controllers do in failed episodes
  about what they do in solved ones; what differs is where GR00T sends the robot. Together with
  D-069, where replacing the walk removes the gap, the walk-up is where work on this system
  pays most.
- **Cost:**
  - "VLA" is the rule's default: it means no low-level measure left the expert's range, not that
    a wrong command was found. A slower or different controller could still make the VLA's job
    harder in ways these four measures miss.
  - Going wrong first in the walk does not always decide the episode. Through ours 167 of 359
    episodes with a stance over the limit are still solved (within it: 538 of 632); through
    NVIDIA's 85 of 742 (208 of 272). Through ours the walk's share is therefore the looser
    figure.
  - After a good walk through NVIDIA's controller the test fires about twice as often in
    failures as in solved episodes. Whether that is cause or consequence (a hand that has hit
    something also tips the robot) is not separated; it is at most 25 of 731 and 20 of 58.
  - Longer episodes have more chances to go over a limit. The two passes share layouts, so the
    pooled counts are not independent. The explanation of the reversal was found by looking,
    not predicted.
  - The clip of each kind of failure that the design asks for is not made.
  Files: [results/stage5/failures/](../results/stage5/failures/).

## D-071: Part D's plan is accepted, with a fair partner for the controller without randomization (2026-12-23)

- **What:** [STAGE5_PART_D.md](STAGE5_PART_D.md) replaces section 6 of the stage 5 design. The
  scripted expert runs through ten controllers in normal conditions and four harder ones (kicks, a
  slippery floor, a delay, heavier objects) on the 256 validation layouts; GR00T's four models run
  in the two conditions that cost the expert most. The rules for choosing the levels, for what may
  be claimed and for what "tests the grip" means are in the plan and in
  [scripts/condition_levels.py](../scripts/condition_levels.py), written before any run.
  - **A fair partner.** The design compared our final controller with the ones trained without
    randomization. They also differ in training length, command ranges, a reward and the history
    they see (D-022, D-024, D-026, D-028). The partner is now the student of the ablation's own
    recipe with all randomization on (D-021), three training seeds against three.
  - **Dropped:** the ideal body, the ablated controllers under GR00T, the controllers trained
    without the curriculum, and a second level of each condition on the validation layouts.
  - **Added while writing the code, before any run:** the development layouts are also run in normal
    conditions, which the grip rule needs; and harder levels are tried if the hardest candidate
    still leaves more than 85%.
- **How the conditions apply** ([conditions.py](../src/pi_wbc/stage3/conditions.py)): kicks come
  from the layout's seed, the same for every controller. Only the feet's friction is lowered, since
  stage 1's setting would also make the hands slippery. The delay of the leg and waist targets can
  now be longer than one control step ([delay.py](../src/pi_wbc/delay.py)); with stand-ins for Isaac
  Lab it gives exactly stage 1's targets at 5 to 20 ms.
  [check_conditions.py](../scripts/check_conditions.py) reads each part back in the running
  simulation, and the job stops if one does not apply.
- **Why:** D-070 found the controller rarely at fault in normal conditions. Whether a more robust
  one matters can only show where conditions are harder.
- **Cost:** about 19-23 h of a GPU. Without randomization the ablation's teachers reached the full
  command ranges, with it 0.80 to 0.85 of them, so that pair still differs in more than one way. A
  controller that is slower gets more kicks per episode.

## D-072: A second round of part D's levels, and a pilot of the fair pair (2026-12-23)

- **What:** before step 2, seven more levels run on development layouts 50000-50095 through our
  final controller (seed 1) and NVIDIA's: kicks of 0.2, 0.3 and 0.4 m/s, friction 0.15, a delay of
  50 ms, object masses x6 and x8. D-071's rule then chooses among all levels, and there is no third
  round: a condition whose hardest level still leaves more than 85% keeps that level. The six controllers of the ablation recipe run on the
  same layouts in normal conditions. If neither three averages at least 50%, the fair pair is run in
  step 2 in normal conditions only.
- **Why:** the first round, success of the expert on 96 layouts (shared judge):

  | Condition | Ours, final (seed 1) | NVIDIA's | Mean |
  |---|---:|---:|---:|
  | normal | 90 | 95 | 96% |
  | kick 0.5 / 1.0 / 1.5 m/s | 18 / 0 / 0 | 9 / 0 / 0 | 14 / 0 / 0% |
  | friction 0.4 / 0.2 / 0.1 | 90 / 92 / 80 | 95 / 80 / 0 | 96 / 90 / 42% |
  | delay 20 / 40 / 60 ms | 90 / 88 / 55 | 94 / 83 / 6 | 96 / 89 / 32% |
  | mass x2 / x3 / x4 | 91 / 93 / 90 | 96 / 95 / 95 | 97 / 98 / 96% |

  No kick level is usable, and D-071 only foresaw levels that are too mild. For friction and delay
  the rule would keep 0.2 and 40 ms, near the top, where controllers can hardly differ; one level
  in between is tried for each. Kicks rarely made a robot fall (at 0.5 m/s none did): the task
  failed by pushed objects, missed grasps and running out of time.
- **Checks passed:** each condition was read back in the running simulation. In normal conditions on
  the 256 validation layouts the changed code gives 243 through ours (245 before) and 249 through
  NVIDIA's (243 before). A controller trained without randomization (seed 2) loads, but solved 3 of
  8 layouts in normal conditions, with 2 falls: too few to judge, hence the pilot.
- **Cost:** 20 runs, about 2 h of a GPU. The friction and delay levels were added after seeing the
  first round, which D-071's rule did not ask for. The choice still uses only our final controller
  and NVIDIA's, never the fair pair, so it can't favour an answer to question 1.

## D-073: Part D's levels, and the ablation recipe drops out of the harder conditions (2026-12-23)

- **What:** the main test runs in kicks of 0.2 m/s, friction 0.2 under the feet, a delay of 50 ms and
  object masses x6. The six controllers of the ablation recipe run in normal conditions only. That
  leaves 26 runs instead of 50: our final controller (three training seeds) and NVIDIA's in five
  conditions, the six others in one.
- **Levels:** success of the expert on the 96 development layouts (shared judge). The rule of D-071
  keeps the level whose mean is closest to 70%:

  | Condition | Ours, final (seed 1) | NVIDIA's | Mean | |
  |---|---:|---:|---:|---|
  | kick 0.2 / 0.3 / 0.4 m/s | 83 / 51 / 30 | 85 / 33 / 29 | 88 / 44 / 31% | 0.2 kept |
  | friction 0.2 / 0.15 / 0.1 | 92 / 91 / 80 | 80 / 1 / 0 | 90 / 48 / 42% | 0.2 kept |
  | delay 40 / 50 / 60 ms | 88 / 80 / 55 | 83 / 57 / 6 | 89 / 71 / 32% | 50 kept |
  | mass x4 / x6 / x8 | 90 / 67 / 40 | 95 / 71 / 42 | 96 / 72 / 43% | x6 kept |

  Heavier objects go on: missed grasps and drops are 70% of the failures added through ours, but 38%
  through NVIDIA's, and the rule for "tests the grip" asks for over half through both.
- **The pilot:** success of the ablation recipe's controllers on the same layouts in normal
  conditions, training seeds 1 / 2 / 3:

  | | Solved, of 96 | Mean |
  |---|---:|---:|
  | all randomization on | 76 / 1 / 61 | 48% |
  | no randomization | 42 / 39 / 3 | 29% |

  Neither reaches the 50% of D-072, so that recipe is judged unable to do this task. It is a near
  miss for the first row, and the rule is kept because it was fixed before the runs. Each row has one
  training seed that solves almost nothing, so a difference between the rows would mostly show which
  seeds failed.
- **Consequence:** question 1 can't be answered with these controllers. The main test still compares
  our final controller with NVIDIA's, but those differ in far more than randomization. A pair that
  could answer it is the final recipe (D-022, D-024, D-026, D-028) trained again without
  randomization; whether to train it is open.
- **Cost:** kicks and friction were kept at 88% and 90%, where there is less room for a difference
  than at 70%. On friction 0.15 and 0.1 the two controllers are far apart (91 against 1, 80 against
  0 of 96); this is one training seed on development layouts, to be reported as such.

## D-074: Train the final recipe without randomization, as part D's fair pair (2026-12-23)

- **What:** the final controller's recipe (D-022, D-024, D-026, D-028) is trained again with all six
  randomization groups off, training seeds 1, 2 and 3
  ([final_recipe_plain.sbatch](../msi/jobs/final_recipe_plain.sbatch)). Each controller is the
  partner of the final controller of the same seed. All three run on the 256 validation layouts in
  normal conditions and the four harder ones of D-073.
- **Rules, fixed before any training:**
  - D-071's rule for a claim stays: only where all three randomized seeds beat their partners in
    that condition, by the shared judge's success.
  - All three seeds run in all five conditions, whatever they do in normal conditions, and no seed
    is replaced. Each uses its last checkpoint.
  - If the randomized three also beat their partners in normal conditions, a lead in a harder
    condition is not called robustness by itself: each controller's loss against its own normal
    result is reported beside it.
- **Why:** question 1 of part D has no other answer. The ablation recipe can't do the task (D-073),
  and NVIDIA's controller differs from ours in far more than randomization. This pair is also
  cleaner than the ablation's: both teachers train 7000 iterations at the full command ranges, where
  the ablation's stopped at 0.80-0.85 with randomization and 1.0 without.
- **How sameness is checked:** just after each stage starts, the job compares the settings Isaac Lab
  saved with the final controller's of the same seed and stops if anything but the randomization
  differs ([compare_params.py](../scripts/compare_params.py)).
- **What still differs:** in the first 3000 iterations the curriculum sets the level, so without
  randomization it is likely to rise sooner. The final seeds 1 and 2 began on the workstation, and
  seed 1's teacher was resumed after a crash. The levels of D-073 were chosen with the final seed 1,
  one of the six controllers compared, on other layouts.
- **Cost:** about 10 h on an L40S for the three seeds (3 h 10 min each), then 15 runs of the expert,
  about 3 h.

## D-075: The main test's first results, and a test of a larger smallest turn (2026-12-24)

- **What:** the scripted expert's smallest turn command, 0.15 rad/s, is tried at 0.3 on the 96
  development layouts, because our controller of training seed 3 mostly fails the task at 0.15. The
  rule below says whether the main test is run again with it.
- **The main test at 0.15 rad/s** (jobs 11065767 and 11065768; solved of the 256 validation layouts,
  shared judge). These results stay on record whatever the test shows.

  | | Normal | Kicks 0.2 m/s | Friction 0.2 | Delay 50 ms | Masses x6 |
  |---|---:|---:|---:|---:|---:|
  | Ours, final, seed 1 | 243 | 204 | 243 | 205 | 188 |
  | Ours, final, seed 2 | 222 | 209 | 235 | 195 | 187 |
  | Ours, final, seed 3 | 56 | 68 | 28 | 193 | 37 |
  | NVIDIA's | 249 | 219 | 205 | 142 | 183 |

  Seeds 1 and 2 beat NVIDIA's on the slippery floor (+15 and +12 points) and with the delay (+25 and
  +21; exact paired tests, all p < 0.001). With kicks and heavier objects no difference is shown. In
  normal conditions seed 2 is 11 points behind (p < 0.001). The ablation recipe's controllers solve
  197 / 2 / 171 with all randomization and 97 / 116 / 5 with none, as in the pilot (D-073).
- **Why seed 3 fails:** it times out on the last small steps at the table, leaning (`align_obj`): 189
  times in normal conditions, 167 with kicks, 228 on the slippery floor, 194 with heavier objects
  and never with the delay. The same steps were repeated in MuJoCo with the exported controllers (a
  one-off script, not in the repository; 48 trials each). Leaning, seed 3 does not turn right when
  asked for 0.15 rad/s, so it stays about 0.11 rad off, outside the expert's 0.05:

  | Reached the stance, leaning | 0.15 rad/s | 0.3 rad/s |
  |---|---:|---:|
  | seed 3 | 22 of 48 | 48 of 48 |
  | seed 3, 50 ms delay | 48 of 48 | 48 of 48 |
  | seeds 1 and 2 | 48 of 48 | 48 of 48 |

  Stage 1's tests had no small turn while leaning, so they could not show this. Isaac Lab's files
  don't hold the heading, so there only the phase is confirmed.
- **Why change the expert:** 0.15 rad/s is inside what the controller was trained on, so the fault is
  seed 3's and is reported as such. But a robot that waits in front of the table says nothing about
  kicks or friction, and with seed 3 stuck D-074's rule (all three seeds) could hardly support a
  claim, whatever randomization does.
- **The test** ([small_turn.sbatch](../msi/jobs/small_turn.sbatch)): normal conditions and the 50 ms
  delay, where a faster turn is most likely to overshoot; our three seeds and NVIDIA's.
- **The rule, fixed before any run** ([small_turn.py](../scripts/small_turn.py)). 0.3 rad/s passes if
  - seed 3 solves at least 72 of 96 (75%) in normal conditions, and
  - no controller loses more than 5 layouts in normal conditions or 10 with the delay, where results
    vary more.
- **If it passes:** the main test is run again at 0.3 rad/s for every controller in every condition,
  and D-074's pair is compared at 0.3 only. The conditions' levels stay. GR00T is untouched: its
  demonstrations and its evaluation used 0.15, so its losses are set beside the expert's at 0.15,
  through seed 1 and NVIDIA's.
- **If it fails:** 0.15 stays everywhere and seed 3 counts as it is. No other value is tried.
- **Cost:** about an hour of GPU time, then about 5 h to repeat the main test. The change was prompted
  by results on the validation layouts, so the second main test is not a first look at them.

## D-076: Why our robot's arm pushes other objects as it withdraws (2026-12-24)

- **What:** part D's step 4 has its cause. The scripted expert's withdrawal has a flaw that shows
  with either controller; the way our robot stands at the bin is what turns it into pushes.
- **Where:** every push is on a layout where the hand reaches across the body to the far bin: 45 of
  the 523 objects placed there through our controller and 4 of 521 through NVIDIA's. At the near bin
  there is none in 534 and 532.
- **The flaw:** the expert pulls the hand back to a point the arm cannot reach from there. The arm
  runs into its joint limits and flips over about 1.2 s into the withdrawal, in all 511 far-bin
  layouts placed through both controllers, and the hand swings over the other objects.
- **The difference:** our robot stands turned 0.09 rad away from the working hand (median), NVIDIA's
  0.12 rad the other way; the expert accepts 0.08 rad on either side when it lines up. The expert
  plans the release point from the heading, so ours lets go 5 cm further across, and its arm flips
  with the hand 4 cm further over the table. Of our 45 pushes, 30 are in the third of the layouts
  where the robot is turned furthest that way, and 4 in the opposite third.
- **The test** ([withdrawal.py](../scripts/withdrawal.py)): the withdrawal is computed again on the
  recorded body motion, with parts of that motion taken from the other controller's recording of the
  same layout. Layouts out of 511 where the hand touches another object:

  | Taken from the other controller | Ours | NVIDIA's |
  |---|---:|---:|
  | nothing | 66 | 5 |
  | pelvis position | 74 | 7 |
  | heading | 31 | 13 |
  | release point | 34 | 9 |
  | pelvis tilt and waist | 25 | 6 |
  | heading and release point | 8 | 46 |
  | all four | 3 | 69 |

  Heading and release point together move the touches in both directions. Tilt and waist alone also
  cut ours by more than half, but add almost nothing to NVIDIA's.
- **How firm this is:**
  - The idea came from looking at the first 110 layouts. On the 401 others it holds: 50 touches
    become 6 for ours, and 5 become 34 for NVIDIA's.
  - The replay has no forces and no reaction of the body. It touches something in 29 of our 45
    pushed episodes, and in 37 of the 466 clean ones: it explains the rate, not each episode.
  - The arm follows its targets with one lag setting, chosen on clean recordings. Two others (16
    rad/s with damping 0.9, 24 with 1.2; 150 layouts) change the counts (28 and 25 touches against
    18) but not the pattern (4 and 2 after the swap, against 2).
  - Why each controller settles on its side of the heading tolerance was not looked into.
- **What it means:** stage 3's gap between the controllers (92.8% against 96.4%, D-046) is mostly
  this meeting of the expert's withdrawal with a small heading offset, not a loss of balance.
  GR00T learned from these demonstrations, and through our controller its pushes after the expert's
  walk come in the same phase (D-070); its runs were not replayed.
- **Not done:** no fix was tried. Bringing the hand back along a path the arm can reach is the
  obvious one, but it needs new demonstrations and training, which part D leaves out.
- **Cost:** no GPU time; 0.85 GB of recordings copied and 2.5 minutes on a laptop.

## D-077: The main test is run again with the larger smallest turn (2026-12-24)

- **What:** 0.3 rad/s passed D-075's rule, so the main test is run again with it, and D-074's pair
  will be compared at 0.3 only.
- **The test** (job 11103454; solved of the 96 development layouts, shared judge):

  | | Normal, 0.15 | Normal, 0.3 | Delay 50 ms, 0.15 | Delay 50 ms, 0.3 |
  |---|---:|---:|---:|---:|
  | Ours, final, seed 1 | 90 | 90 | 80 | 78 |
  | Ours, final, seed 2 | 87 | 86 | 69 | 74 |
  | Ours, final, seed 3 | 18 | **76** | 79 | 75 |
  | NVIDIA's | 95 | 95 | 57 | 62 |

  Seed 3 needed 72 and solves 76; its time-outs on the last small steps go from 76 to 0. The largest
  loss elsewhere is 4 layouts (seed 3 with the delay), where 10 were allowed.
- **What it does not show:** that seed 3 is now as good as the others. It is still 10 and 14 layouts
  behind them in normal conditions, 11 of its 20 failures being other objects pushed. With the delay
  each controller solves 11 to 23 layouts at one setting and not at the other, in both directions,
  so small changes there mean nothing.
- **What runs** ([condition_grid.sbatch](../msi/jobs/condition_grid.sbatch)): our three seeds and
  NVIDIA's in the five conditions, 20 runs of 256. The results go to a new folder; those at 0.15
  stay (D-075).
- **Left out:** the six controllers of the ablation recipe. They left the harder conditions at
  D-073, and D-074's pair has taken over their question. Their normal results stay at 0.15 and are
  not set beside results at 0.3.
- **Cost:** about 5 h of GPU time on an A40, in two jobs.

## D-078: Randomization decides the task under delay and on a slippery floor, not elsewhere (2026-12-26)

- **What:** part D's first question is answered, and part D ends here. With the scripted expert,
  training with domain randomization raised task success on all three training seeds at a 50 ms delay
  of the leg and waist commands and at foot friction 0.2. In normal conditions, with kicks and with
  heavier objects the seeds disagree, so nothing is claimed there.
- **The result** (jobs 11154511, 11154512, 11154532, 11154534 and 11154536, all at commit 292bb14;
  solved of the 256 validation layouts, shared judge, with randomization / without):

  | | Seed 1 | Seed 2 | Seed 3 | All three ahead (D-074) | NVIDIA's |
  |---|---:|---:|---:|---|---:|
  | Normal | 242 / 220 | 234 / 169 | 198 / 240 | no | 249 |
  | Kicks 0.2 m/s | 206 / 191 | 213 / 172 | 188 / 229 | no | 221 |
  | **Foot friction 0.2** | **238 / 109** | **236 / 160** | **237 / 151** | **yes** | 198 |
  | **Delay 50 ms** | **211 / 0** | **202 / 0** | **191 / 0** | **yes** | 138 |
  | Object masses x6 | 176 / 179 | 184 / 110 | 118 / 203 | no | 180 |

  In the two conditions that pass, each seed's exact paired test gives p < 1e-15. Randomization isn't
  ahead on all three seeds in normal conditions, so D-074's reservation doesn't apply.
- **How they fail without it:** they fall. Falls of 256, with / without, seeds 1 to 3: delay 0 / 220,
  1 / 208 and 9 / 196; friction 0 / 78, 0 / 67 and 0 / 88. Our controllers met delays of at most 20 ms
  in training and still cope with 50.
- **Loss from each controller's own normal result** (with / without): delay 31 / 220, 32 / 169 and
  7 / 240 layouts; friction 4 / 111, -2 / 9 and -39 / 89.
- **What to be careful with:**
  - Seed 2's lead on the slippery floor, 76 layouts, is mostly there in normal conditions already
    (65). Its partner's falls do go from 4 to 67, but its time-outs go from 33 to 2, so its total hardly
    moves.
  - Randomization is one package of six groups here. Nothing says which group does it.
  - Training seed 3 is worse with randomization in the other three conditions (by 42, 41 and 85
    layouts), mostly through other objects pushed. Three seeds can't say how common that is.
  - This is the second main test on these layouts. The first, at the expert's old smallest turn, had
    seed 3 stuck, and that prompted the change (D-075, D-077). It took seed 3 from 56 to 198 in normal
    conditions. Of the 15 results of seeds 1 and 2 and NVIDIA's, one moved with p < 0.05 (seed 2,
    normal: 222 to 234, p = 0.017).
- **Against NVIDIA's controller:** all three of our seeds solve more on the slippery floor (+38 to +40
  layouts) and with the delay (+53 to +73), all p < 1e-4. In normal conditions NVIDIA's leads two of
  them (by 15 and 51 layouts), and seed 3 also trails with kicks and heavier objects.
- **Step 3, GR00T in the harder conditions, is dropped.** Neither pair of GR00T models uses the
  controllers trained without randomization, so it could not show what randomization does under GR00T.
  The pair on NVIDIA's controller solves 25-33% in normal conditions, which leaves little to lose. The
  second question of part D stays open: every result here is the scripted expert's.
- **The expert reference beside GR00T is now a live pair.** The hand-over test (D-069) set our models
  beside 245 of 256, a rescoring of stage 3's recordings that misses the push in four of them (241 by
  the expert's own label). Part D ran both controllers live on the same layouts at the turn setting
  GR00T's runs use: 243 through ours, 249 through NVIDIA's. The front page and its chart use these.
  - Our pair after the expert's walk-up stays below the expert, by 18 to 26 layouts (p < 0.01 in all
    four passes).
  - NVIDIA's expert now has two live runs, 243 (D-069) and 249. Of the eight comparisons, its pair's
    four passes against both, one gives p < 0.05 unadjusted (run 7, pass 1, against 249: 236,
    p = 0.011). "Close to the expert" is what can be said, not "the same".
  - The failure table keeps its limits: they come from the recordings themselves (D-070).
- **Files:** every layout's label for the 55 runs, with commit, versions and GPU
  ([labels.json](../results/stage5/conditions/labels.json)), the comparison
  ([main_test.json](../results/stage5/conditions/main_test.json),
  [script](../scripts/main_test.py), written before the results were seen).
- **Cost:** 14 h 50 min of GPU time for the three trainings and 6 h 36 min for the 35 runs, on A40s and
  L40S.

## D-079: The next experiment: teach GR00T to correct a bad stop, if the recordings show that it matters (2026-12-26)

- **What:** GR00T's walk to the table is where most failures start (D-070), and it is the next thing
  to work on, through our own controller. The idea to test: GR00T stops in the wrong place and stays
  there because it was hardly ever shown a robot correcting such a stop. The steps, each with its rule
  set before any result:
  1. **The recordings first, no GPU.** [scripts/stall_check.py](../scripts/stall_check.py) counts
     stalls in D-068's per-step state: a full second, before any arm rises, at the table, more than
     6 cm to the side of both hands' spots and slower than 0.05 m/s. With F failed and S solved among
     the stalled episodes that never realigned (runs 2 and 6, both passes, 1,024 episodes), go on only
     if 0.81 (F + S) - S is at least 52, which is 5 points.
  2. **A pilot.** From 32 stops at least 6 cm off, reached through normal physics on unused training
     layouts, the scripted expert must realign and finish at least 29.
  3. **Training.** About 1,000 correction episodes made by the expert alone, added to run 2's 1,000
     demonstrations; its recipe, 20,000 steps, seeds 42 and 43. Only the part after the wrong stop is
     exported, so that the walk to the wrong place is never taught.
  4. **Validation,** two passes per model against runs 2 and 6: both seeds' gains positive, a mean gain
     of at least 5 points and a 95% interval above zero, with layouts resampled jointly across seeds.
  5. **Test, only if 4 passes:** layouts 60768-60999, not used so far, two passes for the two new
     models and for runs 2 and 6.
- **Why:** after the expert's walk-up our pair solves 87% instead of 69% (D-069), and twice the ordinary
  demonstrations showed no gain (D-058). In 1,093 of the 2,000 demonstrations (536 through our
  controller, 557 through NVIDIA's) the robot is told to stand more than 6 cm to the side of its spot
  for 0.3 s or more in 50, for a full second in 1, and never more than 10 cm to the side.
- **What to be careful with:** this is a hypothesis. 81% is what is solved from stances that were good
  to begin with, not from corrected ones, so the gate shows that a gain is plausible and no more. The
  expert's walk-up also fixes the hand, the heading and the timing, which corrections may not.
- **Left for later:** human motion imitation (stage 2), then tied to this task: a human sidestep, lean and
  reach behind the same command interface. π0.5 stays out.
- **Cost:** none for step 1; about 18 GPU hours for steps 2 to 4 and 7 for step 5, estimated from
  earlier runs.

## D-080: The recordings pass their gate; the pilot sends the expert to GR00T's own wrong stops (2026-12-26)

- **What, step 1 of D-079:** the gate is passed. Episodes of 1,024 that stalled more than 6 cm to the
  side of both hands' spots for a full second before any arm rose, and what they did next (solved /
  failed):

  | | Stalled | Realigned | Still off when an arm rose | No arm raised |
  |---|---:|---:|---:|---:|
  | Our controller (runs 2 and 6) | 217 | 23 / 14 | 44 / 129 | 0 / 7 |
  | NVIDIA's (runs 5 and 7) | 536 | 27 / 26 | 43 / 434 | 0 / 6 |
  | The expert, 256 through each | 0 | - | - | - |

  Through ours F = 136 and S = 44: a possible gain of 101.8 episodes where 52 were needed (run 2 42.3,
  run 6 59.5). The 136 are 43% of our pair's 319 failures. The two other rules for "stopped" give
  F = 133 and 136 through ours.
- **What the stops look like** (seen after the gate): in 97 of the 173 with a raised arm GR00T had lined
  up for the other hand than the expert uses on that layout. Those stops are 23 to 53 cm to the side of
  the expert's hand's spot (5th to 95th percentile, median 43); the other 76 are 7 to 16 (median 9).
- **The pilot, step 2, and its rule, set before it runs:**
  - The robot walks to a wrong stop through normal physics, stands there for 2.5 s, and is given back to
    the expert ([detour.py](../src/pi_wbc/stage3/detour.py)). The stops are GR00T's own 173
    ([wrong_stops.json](../results/walk_fix/wrong_stops.json)), drawn among those with the layout's
    expert hand. In half of them the torso already leans, since the recordings' table doesn't say.
  - 96 unused training layouts (13000-13095) through our controller of seed 1, at the expert's settings
    of run 2's demonstrations.
  - An episode counts if the robot meets step 1's stall rule in the second before the correction. Of
    the first 32 that count, by layout seed, at least 29 must reach the expert's hand's spot (within 6 cm
    to the side when the arm rises) and be judged a success within the usual 60 s.
- **Why the expert's hand and not the nearer one:** the correction has to agree with the 1,000
  demonstrations, where the layout decides the hand.
- **What to be careful with:** 81% is still an assumption. The 37 episodes that realigned by themselves
  were solved 62% of the time; at that rate the possible gain is 68 episodes. A correction may also
  teach a change of hand and not only a better stance, which step 4 has to tell apart.
- **Cost:** no GPU time so far; the pilot is a few minutes on one GPU. Files:
  [results/walk_fix/](../results/walk_fix/).

## D-081: The first pilot says stop; a second one measures what a wrong stop costs (2026-12-26)

- **What, the first pilot (D-080): STOP.** Of the first 32 that counted, 27 recovered and 29 were
  needed. No training follows from it. Of the 96 robots 72 counted; the other 24 also raised an arm,
  but had not met the stall rule in the second before the correction. All 72 were back within 6 cm of
  the expert's spot when the arm rose, and 66 also solved the task. The six failures came after that:
  four pushed another object, one dropped the target, one missed the grasp.
- **What was wrong with its rule:** it asked for the whole task, and the expert as usual solves 94.0% of
  the test layouts (361 of 384, D-057). At that rate a correction that costs nothing gets fewer than 29
  of 32 about one time in eight, and nothing in the pilot could tell a harmful wrong stop from the
  expert's ordinary failures. The expert's rate was known before the run, so this should have been
  seen then.
- **The second pilot, and its rule, set before it runs.** 384 unused training layouts (13096-13479), each
  run twice through our controller of seed 1: the expert as usual, and the expert from one of GR00T's
  wrong stops, made exactly as in D-080. A layout counts if the robot met the stall rule when the
  correction began. GO to training needs both, over all that count (at least 240, or there is no
  verdict):
  1. the 95% interval of the share that realigned lies above 90%;
  2. the 95% interval of the cost lies below 10 points: solved as usual minus realigned and solved after
     the wrong stop, paired by layout (Newcombe's interval), both under the shared judge within 60 s.
- **Why 10 points:** D-079's gate assumed that 81% are solved after a correction. At 71% the possible
  gain is still 84 episodes of 1,024 where 52 are needed.
- **How often the rule is wrong,** simulated for 288 that count and the expert at 94%: it says GO in
  over 99% of pilots if the wrong stop costs nothing, 95% if it costs 2 points, 54% at 5, 2% at 10.
- **What to be careful with:** this is a second attempt after a STOP, and its rule was written knowing the
  first result (66 of 72). It uses none of the first pilot's layouts, and there is no third: a STOP or
  no verdict ends this fix as planned. A GO shows that the corrections are sound demonstrations, not
  that GR00T learns from them.
- **Cost:** the first pilot took 7.5 minutes on an A40; the second should take about 50. Files:
  [wrong_stop_pair.py](../scripts/wrong_stop_pair.py),
  [wrong_stop_pilot2.sbatch](../msi/jobs/wrong_stop_pilot2.sbatch). The first pilot's result
  is in [results/walk_fix/](../results/walk_fix/).

## D-082: The second pilot passes; the training data is the correction alone (2026-12-26)

- **What, the second pilot (D-081): GO.** 327 of the 384 layouts counted. The other 57 robots had stopped
  within 6 cm of a hand's spot (53) or at the wrong distance from the table (4).

  | On the 327 | Episodes | 95% interval | Rule |
  |---|---:|---|---|
  | Realigned after the wrong stop | 321 (98.2%) | 96.1-99.2% | above 90%: pass |
  | Solved by the expert as usual | 304 (93.0%) | | |
  | Realigned and solved after the wrong stop | 299 (91.4%) | | |
  | Cost of the wrong stop | 1.5 points | -2.2 to 5.4 | below 10: pass |

- **The training data, step 3 of D-079:** 1,000 new clips beside run 2's 1,000 demonstrations, which stay
  as they are.
  - Recorded on 1,440 unused training layouts (14000-15439) as in the pilots. Chosen: the first 1,000
    by layout seed that stood at a wrong stop, realigned, and succeeded under the expert's and the
    shared judge's rules. The first 96 recordings must pass D-042's replay check (at least 95%).
  - **Each clip runs from the first command of the correction to the end of the arm's raise,** plus the
    29 steps that GR00T's 30-step chunks look ahead. The walk to the wrong stop is never shown. The
    recordings themselves stay whole.
  - Rendered and exported like the demonstrations (50 frames per second, D-043 to D-048).
- **Why the clips stop at the raise** (the plan only said where they start): from there on the episode is
  an ordinary one, which the demonstrations already teach. Whole episodes would nearly double the
  training set at the same 20,000 steps, so the demonstrations' own walk to the table would be seen
  a little over half as often. With clips the demonstrations should keep about 80% of the samples, and
  what is added is only what is being tested.
- **The training,** two runs named before any result: run 8 is run 2's recipe and run 9 is run 6's
  (seeds 42 and 43, 20,000 steps, batch 64, absolute arms), with both datasets given to GR00T and every
  frame drawn equally often. Checkpoint 20,000 of each goes to D-079's step 4, whose rule is unchanged.
- **What to be careful with:** GR00T sees one picture and the joint positions, not how long the robot has
  stood still, so it can only learn to correct a wrong place, not to notice a wait. In half of the stops
  the torso leans, because the recordings' table doesn't say how GR00T stood.
- **Cost:** the second pilot took 50 minutes on an A40. The data should take about 2 hours of one GPU and
  each training 6 hours on an L40S or 9 on an A40. Files:
  [correction_manifest.py](../scripts/correction_manifest.py),
  [corrections.sbatch](../msi/jobs/corrections.sbatch). Both pilots' result files are in
  [results/walk_fix/](../results/walk_fix/).

## D-083: Checks before the training: how GR00T stood, how a correction ends, and what is drawn (2026-12-26)

- **What:** a second review of D-082 before any training. The clips, their number and the two recipes stay.
  Three checks are added, each with its rule set before its result.
  1. **How GR00T stood at its wrong stops.** The pilots leaned the torso in half of the layouts by a coin
     toss. The closed-loop dumps hold the joints, so
     [stall_posture.py](../scripts/stall_posture.py) measures the waist at each of the 173 stops, and each
     stop then keeps GR00T's own lean (more than 0.14 rad, half of the expert's). If more than 10% are
     neither upright nor leaning (0.07 to 0.21 rad), two postures are not enough and the recording waits.
  2. **How a correction ends.** D-082 leaves out what follows the raise because the robot should by then
     stand as in a demonstration. Until now only its distance to the side was checked. The same script
     compares the second pilot's corrections with the 1,000 demonstrations when the arm begins to rise:
     where the target is, heading, pelvis height, waist and arms. Each must lie within the demonstrations'
     middle 98% in at least 90% of the corrections; if not, whole episodes are considered again.
  3. **What the training draws.** [groot_sampler_trace.py](../scripts/groot_sampler_trace.py) runs GR00T's
     own sampling code for both seeds, without pictures. Every quarter of the training must hold at
     least half of the corrections' overall share, and no 1,000 steps in a row may be without any.
     A trial with the demonstrations' lengths and guessed clip lengths passes: 18.5% of the samples are
     corrections (17 to 20% by quarter), at most 366 steps go by without any, and the first 15 steps of a
     clip, one interval between GR00T's calls, are drawn about 10,000 times. The data job repeats it
     with the real lengths.
- **A correction to D-080:** the 173 stops come from 95 of the 256 validation layouts. The corrections use
  other layouts, and only where the robot stood relative to the target, but the validation layouts have
  thereby shaped the training data. Step 4 of D-079 is therefore a screening: whether to run the test.
  What the fix gains can only be claimed from the 232 unused test layouts. Their paired analysis is written
  before they are run, and both models' gains and the joint interval are reported whatever they are.
- **What to be careful with:** a gain would be the gain of this data as a whole. Telling the correction's
  content apart from simply having 1,000 more clips of the approach would need a third set, of ordinary
  clips of equal length. That is left for later. D-058 (twice the demonstrations, no gain shown) only makes
  the simpler explanation less likely.
- **Cost:** no GPU time; the posture check takes minutes on the cluster.

## D-084: GR00T leans at its wrong stops; the corrections end almost like the demonstrations (2026-12-26)

- **What, D-083's first check (posture): passed, and it changes the data.** GR00T leaned at 170 of its 173
  wrong stops, by 0.28 to 0.30 rad (5th to 95th percentile; the expert's lean is 0.28), and stood upright at
  3. None was in between. The pilots' coin toss was wrong. Every stop now carries GR00T's own lean ([wrong_stops.json](../results/walk_fix/wrong_stops.json)).
- **What this means for the second pilot.** Its GO stands under its rule, but half of its stops were upright,
  which GR00T's almost never are. By posture, seen afterwards:

  | Stops | Layouts | Realigned | Solved as usual | Realigned and solved | Cost, 95% interval |
  |---|---:|---:|---:|---:|---|
  | leaning | 170 | 165 | 162 | 154 | 4.7 points, -0.9 to 10.5 |
  | upright | 157 | 156 | 142 | 145 | -1.9 points, -7.3 to 3.3 |

  Leaning stops alone would not have shown a cost below 10 points. They still give sound examples, since only
  corrections that realign and succeed are used: 154 of the 192 leaning layouts qualified (80%), so 1,440
  should give about 1,150 where 1,000 are needed.
- **What, D-083's second check (how a correction ends): not passed as written.** Share of 299 corrections
  within the demonstrations' middle 98% when the arm begins to rise, where each needed 90%:

  | | Share | Medians, correction / demonstration |
  |---|---:|---|
  | Target ahead | 97.0% | 41.4 / 42.3 cm |
  | Target to the side of the hand's spot | 96.0% | -0.7 / -1.0 cm |
  | Heading | 94.6% | -2.7 / -2.4 degrees |
  | Pelvis height | **90.0%** (269 of 299) | 75.30 / 75.36 cm |
  | Waist yaw | **81.3%** | 0.70 / 0.72 degrees |
  | Waist roll | **79.6%** | -0.13 / -0.06 degrees |
  | Waist pitch | 99.7% | 16.7 / 16.7 degrees |
  | Arm joints, left / right hand, all 14 pooled (corrected in D-085) | 96.1% / 90.1% | |

- **Whole episodes were considered again, as the rule asks, and the clips stay.** The rule counted ranks and
  had no size: in the demonstrations the middle 90% of the waist's yaw and roll spans 0.2 and 0.5
  degrees, so shifts nobody would notice fail it.
  The waist's median shifts are 0.02 and 0.07 degrees, at most 0.5% of the range these joints cover in the
  demonstrations, which is how GR00T scales them. Where the robot stands and faces, which decides the grasp,
  passes. Whole episodes would cost what D-082 says: the walk to the table seen a little over half as
  often. This was judged after seeing the numbers. The recordings stay whole, so it can be undone without
  recording again.
- **What to be careful with:** at 25 of the 173 stops an elbow was already more than 0.1 rad from where it
  usually is there. The corrections start with the arms at rest, so they don't show that state.
- **Cost:** no GPU time. Files: [results/walk_fix/](../results/walk_fix/).

## D-085: The end of the clips is judged joint by joint, and by size, on the clips themselves (2026-12-26)

- **A correction to D-084:** the arm joints did not pass. The script pooled all 14, so good joints hid bad
  ones: 13 joints always inside and one never would have read 92.9%. For the right hand 2,750 of 3,052
  values lay inside, and passing joint by joint takes at least 2,758, so at least one joint misses 90%.
  Which one can't be read from the saved file. The script now names the worst joint.
- **It also looked at the wrong moment.** It compared the raise's first frame. The clips end at its last,
  75 steps later, after the arm has moved a long way.
- **What:** [raise_handoff.py](../scripts/raise_handoff.py) replaces that check, on the 1,000 clips
  themselves, before anything is rendered. It compares them with the 1,000 demonstrations at the raise's
  first and last frames and over the first 15 frames of the reach (one interval between GR00T's calls), for
  each working hand and for each arm and waist joint, the heading, the pelvis height and the target's place
  by itself.
- **The rule, set before any of its numbers are known:** at the raise's last frame and in those 15 frames of
  the reach, take how far outside the demonstrations' middle 98% the 95th percentile of the clips lies. If for
  any quantity that is more than it normally changes in 15 steps, and more than 1 degree (1 cm for
  lengths), the clips are extended to the end of the reach. The data job does this by itself.
- **Why extend by the reach and not to the end of the episode:** the reach lasts 75 frames, so the original
  walk to the table would be seen about 4% less often than with the present clips. Whole episodes would
  cost about 31%.
- **Tried on demonstrations against demonstrations,** split in halves 40 times: no false alarm for the right
  hand (396 episodes), 4 for the left (140; the cluster has 267).
- **What to be careful with:** this can show a mismatch, not that the clips are harmless. Longer clips don't
  help with the bent elbows of D-084, which are at the correction's start.
- **Cost:** no GPU time.

## D-086: The 1,000 corrections are made, and two trainings use them (2026-12-26)

- **What was made:** the expert corrected one of GR00T's wrong stops on 1,440 unused training layouts
  and solved 1,301 (shared judge). 1,098 realigned, raised the arm once and succeeded; the first 1,000
  (layouts 14000-15303) are the dataset. Together 384,536 frames, a clip 8.0 s long (median, 3.3 to
  16.1); 722 for the right hand and 278 for the left; 990 leaning. All 96 replays passed D-042's check.
- **How the clips end (D-085's rule): they stay as they are.** No quantity lay further outside the
  demonstrations than allowed. Closest was the heading with the right hand: 0.70 degrees outside at the
  95th percentile in the first 15 frames of the reach, where 1 was allowed.
- **What that rule lets through:** by share alone, D-083's 90% would fail here too. The right elbow lies
  within the demonstrations' middle 98% in 77.7% of the clips when the raise ends and in 75.2% just after;
  for the waist's roll it is 77.7% when the raise begins. These are frequent but small differences.
- **What the trainings will draw (D-083's rule): passed for both seeds.** Traced with GR00T's own sampler:

  | Seed | Corrections among the samples | By quarter | Longest stretch without any | Allowed |
  |---|---:|---|---:|---:|
  | 42 | 18.7% | 16.9, 18.5, 19.3, 20.3% | 417 steps | under 1,000 |
  | 43 | 18.7% | 18.8, 17.5, 18.6, 19.8% | 255 steps | under 1,000 |

  Every clip is seen in both. GR00T's own loader read 40 of the clips without a fault.
- **The trainings:** run 8 is run 2's recipe (seed 42) and run 9 run 6's (seed 43), with this dataset
  beside the unchanged 1,000 demonstrations and nothing else changed: 20,000 steps, batch 64. Checkpoint 20,000
  is the one judged, as for runs 2 and 6.
- **What to be careful with:** at equal steps, each ordinary frame is seen 18.7% less often than in runs 2 and
  6, which can cost something by itself. A gain could also come from more data of any kind, which this
  comparison can't rule out (D-083).
- **A mistake on the way:** the first job stopped after the export, because it called GR00T's statistics script
  without naming its arguments. The second one kept the finished steps and did the rest.
- **Cost:** about 2 h of an A40 for the first job and 4 minutes for the second.

## D-087: How the new models are compared with the old ones, fixed before they are trained (2026-12-26)

- **What:** [walk_fix_compare.py](../scripts/walk_fix_compare.py) holds the whole analysis of D-079's steps 4
  and 5. It was written while runs 8 and 9 waited in the queue.
- **The gain** is the new model's success rate minus the old one's of the same training seed: run 8 against
  run 2, run 9 against run 6. Same layouts, same two sampling seeds, shared judge, checkpoint 20,000.
  The mean over both seeds gets a 95% interval by resampling whole layouts, all eight episodes of a layout
  together (100,000 times).
- **Validation** (40000-40255) decides only whether the test is run: both gains above zero, a mean of at least 5
  points and an interval above zero, as in D-079. Nothing is claimed from it (D-083).
- **Test** (60768-60999, unused): the corrections helped if the interval is above zero and both gains are.
  The size is the mean gain with its interval, not whether it reaches 5 points. Both gains and the
  interval are reported whatever they are.
- **The old models' validation passes are D-068's.** The evaluation code changed since then only by the harder
  conditions of part D, which are off here. The test runs all four models anew. The new models are
  evaluated on an A40, as the old ones were.
- **What it can see,** simulated with each layout solved as often as runs 2 and 6 solved it: the interval is
  about 3.4 points wide to each side. With no true gain the validation rule almost never passes, and with
  8 points it passes in 96% of the cases. **With a true gain of 5 points it passes in only about half.**
  A STOP therefore doesn't show that corrections are useless.
- **Beside it, deciding nothing:** how often each model stopped in the wrong place, what it did next, and
  whether its failures came before or after an arm rose
  ([walk_fix_stalls.py](../scripts/walk_fix_stalls.py), D-079's rule for a stop).
- **What to be careful with:** the interval is about other layouts, for these four models. Two training seeds
  can't say how much another training would differ.
- **Cost:** none. The four validation passes will take about 4 h of an A40.

## D-088: The trainings run in two parts, and the remaining jobs may use either kind of GPU (2026-12-28)

- **What:** to shorten the wait in the cluster's queue, each training is split into two jobs. The first is
  cut by its time limit and the second continues from the last saved checkpoint. Run 8's parts asked for an
  L40S. Run 9's parts and all four validation passes may now use an L40S or an A40.
- **This changes D-087,** which said the new models are evaluated on an A40 as the old ones were. It was
  decided before any result of runs 8 or 9 was seen.
- **What that can cost:** the validation may compare a new model on one GPU with an old one on the other. Run
  2 solved 173 of 256 on an L40S and 177 and 180 on an A40. Run 5 solved 65 on an L40S and 79 and 84 on an
  A40, and why is not known (D-068). The validation only decides whether the test is run. The test runs
  all four models anew, and each new model must run on the same kind of GPU as the old one it is compared with.
- **What the split does to the data:** when GR00T continues, it draws anew with the seed plus the step. Traced
  with its own sampler for both seeds cut at step 10,000: 17 to 18% corrections in each part, at most 437 steps
  without any. For run 9 also cut at 8,000, 14,000 and 16,000, since a faster card gets further: at worst (16,000)
  its last 4,000 steps hold 12.7%, about 17% over the whole run. D-083's rule still passes.
- **Time limits:** 5 h 15 min for each part of run 9, because an A40 needs about 4 h 40 min for 10,000 steps
  (0.61 steps per second, against 0.93 on an L40S).
- **Cost:** no extra GPU time beyond the steps after the last checkpoint, which are done twice.

## D-089: Validation passed: the corrected models solve 6 points more, so the test is run (2026-12-29)

- **What:** D-087's comparison on the validation layouts, 256 layouts and two passes per model:

  | Training seed | Without corrections | With corrections | Gain |
  |---|---|---|---:|
  | 42 | run 2: 177 and 180 | run 8: 192 and 182 | +3.3 points |
  | 43 | run 6: 176 and 172 | run 9: 194 and 200 | +9.0 points |

  The mean gain is **6.2 points (95% interval 2.5 to 9.9)**. Both gains are above zero, the mean is at least 5
  and the interval is above zero, so the rule says go to the test. Nothing is claimed from these layouts: the
  corrections were modelled on stops seen on them (D-083).
- **Same kind of GPU after all:** all four new passes ran on A40s, like the old ones, so D-088's caution about
  the validation doesn't apply. The test is submitted for A40s only.
- **Did the walk improve?** Looked at after the verdict, with no rule set for it. The arm was raised more than 6 cm
  to the side of the spot in 97 and 100 of 512 episodes before, and in 25 and 22 now: 14.6 points less often
  (11.4 to 18.0).
- **Why the gain is smaller than that:** from within 6 cm to the side the new models solve no more than the old ones (78
  and 80%, against 82 and 80%), and run 8 misses the grasp more often (27 times against 12). The count of
  D-079's stops needs the per-step state on the cluster and is still to be made.
- **The test:** layouts 60768-60999, all four models anew, two passes each, D-087's rule.
- **Cost:** 9 h 50 min of an A40 and 6 h 20 min of L40S for the two trainings, 3 h 26 min of A40 for the four
  passes; the test should take about 6.5 h. Files: [results/walk_fix/](../results/walk_fix/).

## D-090: The test confirms it: correction clips raise GR00T's success by 8 points (2026-12-30)

- **What:** D-087's comparison on the test layouts, 60768-60999, which nothing had used before. 232 layouts, all four
  models run anew, two passes each:

  | Training seed | Without corrections | With corrections | Gain |
  |---|---|---|---:|
  | 42 | run 2: 163 and 151 | run 8: 169 and 169 | +5.2 points |
  | 43 | run 6: 162 and 158 | run 9: 189 and 181 | +10.8 points |

  The mean gain is **8.0 points (95% interval 4.2 to 11.7)**, from 68.3% to 76.3% solved. Both gains and the interval
  are above zero, so by the rule fixed before the models existed **the corrections helped**.
- **What the interval covers:** these four models on other layouts. Two training seeds can't say how much a third
  training would gain, and the two gains here differ by a factor of two.
- **How the failures changed**, looked at after the verdict, with no rule set and no allowance for looking at six kinds
  (episodes of 928 before and after, with the paired difference in points):

  | Failure | Before | After | Difference (95% interval) |
  |---|---:|---:|---|
  | knocked another object | 120 | 102 | -1.9 (-4.5 to 0.6) |
  | ran out of time | 100 | 61 | -4.2 (-7.1 to -1.4) |
  | missed the grasp | 34 | 38 | +0.4 (-1.4 to 2.3) |
  | knocked the target | 28 | 5 | -2.5 (-3.8 to -1.3) |
  | dropped it | 12 | 7 | -0.5 (-1.6 to 0.4) |
  | wrong bin | 0 | 7 | +0.8 (0.2 to 1.4) |

  Knocking over another object is now the largest group, 102 of the 220 failures left. The validation's drop in it
  (5.2 points) did not repeat clearly here.
- **Not measured:** where the robot stood when an arm rose. That table needs the expert's recordings of the same
  layouts, and the job wasn't given any. The count of D-079's stops can still be made from the per-step state on the cluster.
- **Cost:** one job of about 6.5 h; all eight passes ran on the same A40 node, from commit 4b6b29a. Files:
  [results/walk_fix/](../results/walk_fix/).

## D-091: The gain came from the walk: wrong stops fell from 23% to 7%, so what is left is the arm's work (2026-12-31)

- **What:** D-079's count of stops in the wrong place, now made for the new models as well, from the per-step state on the
  cluster. It explains D-090 and decides nothing. On the test layouts, 464 episodes per model:

  | | Run 2 | Run 8 | Run 6 | Run 9 | Before, after (of 928) | Difference in points (95%) |
  |---|---:|---:|---:|---:|---|---|
  | stopped in the wrong place | 100 | 43 | 111 | 23 | 211, 66 | -15.6 (-19.6 to -11.7) |
  | and raised an arm there | 77 | 18 | 85 | 15 | 162, 33 | -13.9 (-17.3 to -10.6) |
  | failed before an arm rose | 12 | 15 | 7 | 6 | 19, 21 | +0.2 (-1.3 to 1.7) |
  | failed after an arm rose | 138 | 111 | 137 | 88 | 275, 199 | -8.2 (-12.0 to -4.5) |

  The first two rows are what the corrections were made for. The validation layouts agree: 217 wrong stops of 1,024
  before, 63 after.
- **Why success rose by 8 points and not by 14:** a good stop doesn't finish the job. With an arm raised within 6 cm
  to the side of the spot, the old models solved 572 of 732 (78%) and the new ones 681 of 856 (80%).
- **What is left:** 199 of the 220 failures come after an arm rose, about half of them another object knocked over. Another walk
  correction could win little; the next step should be about the reach and the grasp.
- **Cost:** seconds on a login node, no GPU. Files: [results/walk_fix/](../results/walk_fix/).

## D-092: Why GR00T knocks other objects over: the check, and how it will be read (2026-12-31)

- **What:** another object knocked over is the largest failure left (D-090). [knock_check.py](../scripts/knock_check.py)
  finds, from the per-step state on the cluster, when each object is first touched, which part of the robot touches
  it, and whether the hand came down where the scripted expert's does. No simulation and no GPU.
- **Known already from the result files,** for the two models with corrections on the validation and test layouts
  (1,952 episodes, 181 knocks):
  - 112 end the episode while an arm is up and the target not yet placed, 68 after it was placed, 1 in the walk.
  - The first kind is a matter of space. With another object within 14 cm of the target it happens in 68 of 388
    episodes, at 14-16 cm in 23 of 320, and beyond that in 21 of 1,244. Objects are never closer than 12 cm.
  - The second kind is a matter of the far bin: 64 of the 68. That is where the expert's own withdrawal pushes
    objects (D-076), and GR00T learned from that expert.
- **How it will be read, fixed before the per-step state is looked at:**
  - **After the placing:** if at least two thirds of the knocks follow a fast flip of the shoulder, GR00T has
    copied the expert's withdrawal, and the expert's movement is what to fix.
  - **In the reach:** if more than half come from a hand aimed at the wrong object or more than the expert's own
    spread too near to the touched one, and knocked episodes drift over that limit at least twice as often as
    solved ones with an object as near, the aim is at fault, and corrections of the hand are what to try. If more than half
    touch a neighbour although the hand came down where the expert's does, or before it came down, the path or
    the choice of hand is at fault, and that is the expert's to change. Otherwise no single cause is named.
- **What it can't do:** it describes; only a training can show that a fix helps. At most 5.7 points can come from the
  first kind and 3.5 from the second.
- **Before any new training:** the test layouts 60000-60999 are all used now. New ones have to be set aside first.

## D-093: GR00T does not know which hand to use, and it copied the expert's bad withdrawal (2026-12-31)

- **What:** D-092's check, read by its rule, for the two models with corrections (1,952 episodes, 181 knocks):
  - **After the placing, 68 knocks.** All follow a fast flip of the shoulder, all at the far bin, nearly always a finger. By
    the rule, the expert's withdrawal is what to fix. The flip alone is not the cause: it happens in 1,532 of the 1,558
    episodes that placed the target, as in the expert's own.
  - **In the reach, 98 knocks.** In 65 the object was touched before the hand came down and in 8 although it came
    down right: 73 of 98. By the rule, the path or the choice of hand is at fault, not the aim.
- **The choice of hand, looked at afterwards.** The expert works with its right hand unless there is under 12 cm of
  room beside the target on that side and more on the other (D-041). GR00T does not follow this. It uses its left hand
  in 26%, 26% and 29% of episodes when 0, 1 and 2 objects stand to the right of the target, where the rule gives 48%,
  18% and 12% (layouts 40000-41999; on the layouts of these very episodes it gives 54%, 19% and 13%). In 786 of 1,889 episodes it uses the other hand than the expert would.

  | Runs 8 and 9 | The expert's hand | The other hand | Difference on layouts that saw both (95% interval) |
  |---|---|---|---|
  | validation, where it was found | 502 of 570 (88%) | 266 of 412 (65%) | +24.7 points (15.9 to 33.3) |
  | test, looked at once after that | 452 of 533 (85%) | 256 of 374 (68%) | +8.6 points (0.1 to 17.2) |

  Runs 2 and 6 show the same: +12.8 (4.3 to 21.4) and +9.5 (-0.1 to 19.0). The test layouts agree, with a smaller
  difference. At the combined 16.5 points, always using the expert's hand would be worth about 7 points, and
  about 4 by the test layouts alone.
- **The hand goes with where the walk stops.** The two hands' spots are 35 cm apart. On validation, runs 8 and 9 worked
  with the hand whose spot was nearer when an arm came up, in all 982 episodes that raised one (the working hand is the
  palm that came closest to the target over the episode). This does not show which was settled first. An
  earlier version of this entry gave D-069's hand-over as the evidence (the expert's hand in 1,018 of 1,018). That was
  wrong: GR00T takes over there only after the expert's arm has begun to rise.
- **Room on the side of the hand it used** (1,889 episodes): with 12 cm or more 86% are solved and 2.8% knock another
  object in the reach; with 8 to 12 cm 72% and 12.0%; with less than 8 cm 35% and 5.4%, and there missed grasps (23%) and
  time-outs (22%) lead.
- **The correction clips did not teach it.** 581 of the 1,000 started nearer to the other hand's spot and moved
  over to the right one, yet the other hand is used as often as before (42% and 42%). Where the new models
  corrected a wrong stop themselves, they ended at the expert's hand's spot in 36 of 62 cases. So more clips
  of the same kind are not an obvious fix.
- **What is not known:** whether the head camera shows early enough which hand the rule wants. The rule turns on a few
  centimetres beside the target. If it can't be seen, no number of demonstrations teaches it, and the expert needs a rule that can.
- **Cost:** a few minutes on a login node. Files: [results/walk_fix/knocks/](../results/walk_fix/knocks/).

## D-094: The camera test: can the picture show which hand to use, and how it will be read (2027-01-01)

- **What:** before GR00T is taught to choose the hand (D-093), one job asks whether the head camera shows it early enough,
  and whether GR00T already follows "with your left hand". Written before any picture was made; planned with Codex.
- **Why not on the demonstrations' pictures:** there the robot already walks toward the spot of the hand it will use. Which side
  of its heading the target is on gives the hand in 93% at 1.25 m (604 demonstrations, balanced), with no look at the other objects.
- **The pictures** ([hand_scenes.py](../src/pi_wbc/stage3/hand_scenes.py)): the robot's place and heading are drawn without regard to the
  hand, over the range the expert's walks cover. They come in pairs: everything is the same but one other object, moved to a legal
  place that reverses the expert's hand. 35,168 pictures to learn from, 757 pairs from each of 0.6, 1.0, 1.25 and 1.5 m, and 1,000 ordinary
  layouts from each. Layouts 16000-39999, 45000-45999 and 46000-46999, all from the training range and not used before.
- **The classifier** ([hand_probe.py](../src/pi_wbc/stage3/hand_probe.py)) reads what run 8's image encoder hands on, and is told the target. One
  network finds the objects, bins and table in the picture; another works out the hand from those places. The same is done with the
  features after the language model, for the report only.
- **The rule:**
  - **Control:** from 0.6 m, on pairs with every object in the picture, at least 80% right. If not: **INCONCLUSIVE**, the classifier may be too weak.
  - **PASS:** on all pairs from 1.25 m at least 80% right, and more than a classifier that knows only the target's position, the
    robot's heading and the distance (95% interval above zero, whole pairs resampled; on pairs it can only reach 50%).
  - Otherwise **FAIL**.
  - Reported beside it, without a say: the other distances, pairs with both right, pairs 2 cm or more from the rule's threshold, ordinary layouts.
- **How hard 80% is:** the expert's rule turns on 12 cm of room, and in 46% of the pairs' pictures the room is within 2 cm of where the
  rule changes its mind. Worked out from the true places with errors of 1, 2 and 4 pixels (and 0, 2 and 3 degrees in
  the heading), 92, 86 and 81% are right at 1.25 m. A FAIL therefore says "not to about 2 cm", not "nothing is visible".
- **The instruction test** ([hand_prompt.py](../scripts/hand_prompt.py)): runs 8 and 9 get 256 ordinary pictures from 1.25 m with the plain instruction,
  with either hand named, and with another object as the target (does this way of asking move it at all?). Same picture, joints and
  sampling noise. The instruction counts as **steering** if, in both models, "right" against "left" turns the robot toward the asked
  stance (interval above zero) by at least a quarter of the difference the expert would make.
- **What follows:** PASS: the hand goes into the existing demonstrations' instructions, from a point in the walk on, and two
  models are trained. FAIL: no hand from the camera; whether "always right" is worth a training is decided then. INCONCLUSIVE: a better
  classifier first. If the instruction already steers, a closed-loop test comes before any training.
- **Settled on the way:** the instruction can change inside an episode. GR00T's loader (9b37aa1) looks up the text at every row
  and takes the one of the sampled step.
- **Tried here:** on the same made-up features, with 5,834 pictures to learn from, a single network that learned everything from
  them reached 69% at 1.25 m and the two networks 79%. With 17,570, half the planned number, the two reached 88%, and 83% at
  0.6 m. Real features may be harder or easier. All steps ran on a laptop with stand-ins
  for the renderer and GR00T; neither was run for real. The job first does 64 pictures of each set and stops if anything is wrong.
- **Cost:** one job on a 48 GB GPU, about an hour by a rough guess (limit 3 hours), and some GB of pictures on scratch storage.

## D-095: The camera test passed: the picture shows which hand to use, and GR00T ignores a hand named in words (2027-01-01)

- **What:** D-094's job, read by its rule: **PASS**. The instruction does **not** already steer the hand.

  | 757 pairs from each distance | 0.6 m | 1.0 m | 1.25 m | 1.5 m |
  |---|---|---|---|---|
  | Right, from the picture (95% interval) | 92.5% (91.1 to 93.7) | 91.9% (90.6 to 93.2) | **90.5%** (89.1 to 91.9) | 87.4% (85.8 to 89.0) |
  | Right, from the features after the language model | 89.5% | 89.3% | 86.9% | 82.1% |
  | Right, from position, heading and distance alone | 50% | 50% | 50% | 50% |
  | Ordinary layouts, from the picture, balanced | 90.3% | 88.9% | 85.2% | 83.8% |

  - **Control:** 92.7% on the 637 pairs from 0.6 m with every object in the picture (80% was asked).
  - **PASS:** 90.5% at 1.25 m (80% was asked), 40.5 points above position alone (39.1 to 41.9).
- **Where it is wrong:** near the rule's threshold. On ordinary layouts at 1.25 m it is right in 45% of the 107 with less than 1 cm to
  spare, 72% of the 112 with 1 to 2 cm, and 99% of the 356 with 8 cm or more.
- **What its mistakes would cost:** with D-093's success by room (86, 72 and 35%), the 1,000 ordinary layouts give 85.0% with the
  expert's rule, 82.9% with the hand read from the picture at 1.25 m and 79.0% with always the right hand. This assumes that room alone
  decides success and that GR00T does as it is told, so it only compares the rules; it does not predict a result.
- **The instruction:** "with your right hand" against "with your left hand" turns run 8 by 0.003 rad/s and run 9 by 0.004, under 1% of the
  expert's 0.478 (a quarter was asked). Naming another object turns them by 0.25 and 0.24 toward it, so this way of asking does
  move them; the words about the hand do not. No demonstration ever named a hand.
- **What it does not show:** that GR00T will use what its picture holds, or follow a hand once it is taught to. The
  classifier got 35,168 pictures with the answer and the target's identity. The pictures are of still robots in postures from the expert's walks.
  The position classifier says nothing on ordinary layouts: it learned from pairs, where position never helps, and answers "right" every time.
- **What follows, as D-094 fixed it:** the hand goes into the existing demonstrations' instructions, from a point in the walk on, and two models
  are trained. New test layouts are set aside before that.
- **Checked:** the verdict was worked out again on a laptop from the copied answers, with the same numbers, and the contact sheet
  ([pictures](../results/walk_fix/hand_gate/sheet-pairs.png)) was looked at: one object moves in each pair and nothing else.
  The scenes, made again on the laptop, are the cluster's up to rounding in the last digit, with the same hands.
- **A failed first try:** the first job stopped after five minutes because its container could not see the models on scratch storage.
  The second one was told where they are, and the job script now does this itself; that change has not run on the cluster yet.
- **Cost:** 70 minutes on one A40, and 5 minutes for the first try. Files: [results/walk_fix/hand_gate/](../results/walk_fix/hand_gate/).

## D-096: The hand goes into the instruction: the data, the reader, the steering test and the rules (2027-01-01)

- **What:** D-095's next step, written before any of it ran on the cluster. Runs 10 and 11 repeat runs 8 and 9 (seeds 42 and 43) with
  "with your left hand" or "with your right hand" in the instruction. At run time a small reader gets the hand from the picture.
- **New test layouts first:** 61000-61999 are set aside (`test2`); 60000-60999 are used up. The comparison takes 61000-61499.
- **The data** ([hand_cue_dataset.py](../scripts/hand_cue_dataset.py)): the same 1,000 demonstrations and 1,000 clips, nothing recorded or rendered
  again. Only the text columns change, so the trainings draw the same frames in the same order as runs 8 and 9 (the job
  checks it) and differ from them only in the words.
  - One episode in ten never names a hand. The others name the expert's from some frame on and keep it; clips from their first.
  - **A change to the plan agreed in round 4,** which named the hand only from a distance around the one used at run time. In 604
    demonstrations the side of the robot's heading on which the target is gives the hand away in 95% at 1.25 m (balanced),
    90% at 1.5 m, 80% at 2.0 m and 54% at 2.6 m. Words that come at 1.25 m repeat what the picture shows, and GR00T
    could go on ignoring them. So half of the demonstrations that name a hand do it **from their first frame**, where only the words tell. The other
    half do it from a distance drawn between 1.0 and 1.5 m.
- **The reader** ([hand_reader.py](../src/pi_wbc/stage3/hand_reader.py)): D-094's two networks, trained again, and a third that works out how far ahead
  the target is. It sees the picture through GR00T's own image encoder, which no training changes, and takes the
  target from the instruction's words. At the first policy call with the target in the picture 1.25 m ahead or nearer, the
  hand is named, once. 12,000 more still pictures from all along the way teach it what "not yet" looks like.
- **Rules, in this order; each one stops what follows:**
  1. **The reader is ready** if on the camera test's pairs at 1.25 m at least 80% are right; and if in 200 demonstrations the hand is named before
     the arm rises in at least 95%, with the target then really 0.9 to 1.6 m ahead in at least 95%, and is the expert's in
     at least 80% (balanced). Otherwise no training.
  2. **The words steer** ([hand_steer.py](../scripts/hand_steer.py)) if, on 128 unused development layouts (50500-50627), each run with both hands named and the same
     sampling seed, the share that followed both minus the share that reversed both has a 95% interval above zero, and is above
     zero in each model. Every layout counts. Also shown for the 60 with 12 cm of room on both sides. Otherwise no
     validation: first a check that the words arrive, then perhaps demonstrations of both hands on the same layouts.
  3. **Validation** (40000-40255, two passes, hand read from the picture, against runs 8 and 9's passes of D-089): both gains above zero and a mean of at
     least 3 points. It only decides whether the test is run.
  4. **Test** (61000-61499, all four models anew, two passes): naming the hand helped if the 95% interval of the mean gain and both gains are
     above zero ([hand_cue_compare.py](../scripts/hand_cue_compare.py)). Both gains and the interval are reported whatever they are.
- **What the rules can see,** simulated with layouts as varied as runs 8 and 9 found them: with no true gain the validation
  passes in 4% and the test in 2%. With 3 points they pass in 48% and 69%, with 4 in 70% and 91%, with 5 in 87% and 98%.
  D-093 put the choice of hand at 4 to 7 points, and the reader's mistakes cost about 2 of them (D-095), so **a real but
  small gain may well be stopped at the validation.**
- **For free from the steering runs:** each layout is run with either hand, so they also say what the reader's, the expert's and always the
  right hand would have solved.
- **Checked on a laptop:** the instruction changes at the right frame and nothing else does; both jobs from end to end with stand-ins for the
  container, the renderer, GR00T and the simulator, but with GR00T's real server code between the evaluation's client and the
  reader. A stand-in model that ignores the words is stopped at step 2. **Not run for real:** the reader's training, the changed
  evaluation loop. The first job runs that loop for 15 seconds with run 8 before it says that the training can start.
- **Cost, roughly:** 1 h for the first job ([hand_cue_prepare.sbatch](../msi/jobs/hand_cue_prepare.sbatch)); 6 h of an L40S or 9 h of an A40 for each training; 5.5 h of an
  A40 for steering and validation ([hand_cue_eval.sbatch](../msi/jobs/hand_cue_eval.sbatch)); about 14 h of an A40 for the test, whose job is written if it is reached.

## Open items

- The stage 1 design ([STAGE1_DESIGN.md](STAGE1_DESIGN.md)) was accepted on 2026-10-29
  (D-012 to D-015).
- The built-in G1 velocity tasks use an older 37-joint G1 (`torso_joint`, two elbow joints,
  seven hand joints per side), not the 29-DoF robot. Stage 0's bench already uses
  `G1_29DOF_CFG` (D-007); stage 1 keeps it.
- Motion data: the LAFAN1 retargeting mirror used by BeyondMimic is CC BY-NC-ND 4.0 (no
  derivatives), which limits what processed clips can be released. Check before stage 2.
