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
