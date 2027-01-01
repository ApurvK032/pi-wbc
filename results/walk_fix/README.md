# Fixing GR00T's walk to the table

The corrections helped: 8.0 points more solved on the test layouts (95% interval 4.2 to 11.7, D-090). The plan and its rules are in [D-079](../../docs/DECISIONS.md), the first result and
the pilot in D-080. The pilot said stop; D-081 has its result and the rule of a second one,
which passed (D-082). D-083 to D-085 check the training data's design before it is made, and D-086 says what
was made. D-087 fixes how the new models are compared with the old ones, before they exist. D-089 has the validation's
result, D-090 the test's and D-091 how the walk changed.

| File | What it holds | Made by |
|---|---|---|
| [stalls.json.gz](stalls.json.gz) | Every episode of D-068's eight passes and the expert's 512: where and when the robot first stopped in the wrong place, and what it did next. The gate's verdict | [stall_check.py](../../scripts/stall_check.py), on the cluster, commit 986fb5d |
| [pilot1.json.gz](pilot1.json.gz), [pilot2.json.gz](pilot2.json.gz) | The two pilots' verdicts and every episode's outcome | [wrong_stop_pilot.py](../../scripts/wrong_stop_pilot.py), [wrong_stop_pair.py](../../scripts/wrong_stop_pair.py), on the cluster, commits 28fa7f0 and f1abecc |
| [posture.json.gz](posture.json.gz) | GR00T's joints at each stop, and how the second pilot's corrections compare with the demonstrations when the arm rises | [stall_posture.py](../../scripts/stall_posture.py), on the cluster, commit 8fac14f |
| [corrections-manifest.json](corrections-manifest.json) | The 1,000 correction clips: layout, hand, posture, distance and the steps kept | [correction_manifest.py](../../scripts/correction_manifest.py), on the cluster, commit 04b4f68 |
| [corrections-handoff.json](corrections-handoff.json) | How the clips end, beside the demonstrations, joint by joint | [raise_handoff.py](../../scripts/raise_handoff.py), on the cluster, commit 04b4f68 |
| [corrections-sampler.json](corrections-sampler.json) | What each training will draw | [groot_sampler_trace.py](../../scripts/groot_sampler_trace.py), on the cluster, commit 4b6b29a |
| [wrong_stops.json](wrong_stops.json) | The 173 stops through our controller that were never corrected and had a raised arm, as places relative to the target, with GR00T's lean | [wrong_stops.py](../../scripts/wrong_stops.py) |
| [validation/](validation/) | Runs 8 and 9 on the validation layouts, two passes each, with where they stood when an arm rose | [groot_closed_loop.sbatch](../../msi/jobs/groot_closed_loop.sbatch), on the cluster, commit 4b6b29a |
| [validation.json](validation.json) | The comparison with runs 2 and 6 and its verdict. | [walk_fix_compare.py](../../scripts/walk_fix_compare.py) |
| [test/](test/) | Runs 2, 8, 6 and 9 on the test layouts, two passes each | [groot_closed_loop.sbatch](../../msi/jobs/groot_closed_loop.sbatch), on the cluster, commit 4b6b29a |
| [test.json](test.json) | The final comparison and its verdict | [walk_fix_compare.py](../../scripts/walk_fix_compare.py) |
| [validation-stalls.json.gz](validation-stalls.json.gz), [test-stalls.json.gz](test-stalls.json.gz) | Where and when each robot of those passes first stopped in the wrong place, as in stalls.json.gz | [walk_fix_stalls.py](../../scripts/walk_fix_stalls.py), on the cluster, commit ba6f02d |
| [knocks/](knocks/) | When, with what and with which hand other objects were knocked over: one row per episode, and the tables (D-093) | [knock_check.py](../../scripts/knock_check.py), measured on the cluster, commit 1896ca3 |
| [hand_gate/postures.npz](hand_gate/postures.npz) | 400 postures from the expert's walks, one per demonstration, for the camera test's pictures (D-094) | [hand_scenes.py](../../src/pi_wbc/stage3/hand_scenes.py) `make_postures`, on recordings of train-v1 |
| [hand_gate/verdict.json](hand_gate/verdict.json) | The camera test's verdict: does the picture show which hand to use, and does naming a hand steer GR00T (D-095) | [hand_gate.py](../../scripts/hand_gate.py), on the cluster, commit 64555ac |
| [hand_gate/probe.json.gz](hand_gate/probe.json.gz), [prompt-run8.json.gz](hand_gate/prompt-run8.json.gz), [prompt-run9.json.gz](hand_gate/prompt-run9.json.gz) | The classifier's answer for every picture, and how each instruction turned runs 8 and 9. `hand_gate.py scenes` makes the scenes again | [hand_probe.py](../../scripts/hand_probe.py), [hand_prompt.py](../../scripts/hand_prompt.py), on the cluster, commit 64555ac |
| [hand_gate/sheet-pairs.png](hand_gate/sheet-pairs.png) | Six pairs of pictures: in each, one object has moved and the expert's hand changes | [render_hand_scenes.py](../../scripts/render_hand_scenes.py), on the cluster, commit 64555ac |
