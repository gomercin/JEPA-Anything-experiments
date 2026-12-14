# What the clarinetist heard after the drummer went home

The clarinetist learned to anticipate **how far the music would move between two later beats**. It first paid for that lesson by getting worse at saying **where the oscillators would be on beat eight**. After further solo position practice, that cost fell inside the five-percent practical margin. The displacement advantage survived. A conventional velocity forecast could teach the same distinction. A simple position-history reader made it even easier for the clarinetist to learn the displacement forecast.

![Solo forecast contrasts and their uncertainty across three independent fresh panels](solo-forecasts.png)

## Two separate childhoods, one rehearsal

These are simulated musicians. The clarinetist A senses noisy positions of three coupled Duffing oscillators. Drummer B senses noisy velocities. Each has separate parameters, a separate optimizer and its own childhood trajectories. Each learns to forecast its own observations eight samples ahead. The experimenter supplied the eight-sample sensor histories, temporal basis, bottlenecks, prediction tasks, synchronized rehearsal, auxiliary loss and readout rules.

Identical copies of A then rehearsed on the same position examples. During rehearsal one copy also predicted the three numbers that trained B encoded from its current velocity history. B stayed fixed. Only the auxiliary training target crossed between them. The other copies received alternative lessons or practiced alone. For every audition, A's native prediction used an unseen position window and its own readout. B, auxiliary heads, previous trajectory state and partner-dependent readouts were absent. All fitting used noisy observations. Only the evaluator scored against clean motion. [Protocol, split keys, budgets and criteria](FIRST-CALL.md) · [Central campaign record](https://github.com/gomercin/learning-lab/issues/154)

The earlier oscillator work established the standard this encounter had to meet. Phase A compared invertible RAW/MIXED coordinates in separate runs with an EMA target. In the fully observed nonlinear system, ordinary cubic identification worked. Two clean position samples already made a useful delay state. With noisy positions the identified mechanical filter beat the tested neural models. We therefore reused the qualified simulator and noisy partial observation, and checked a direct causal delay forecast. The separate mediated-field investigation involved no trained musicians and its stops stand. The cleared-bench intervention from Learning Lab supplied the test of what the recipient could do after removal. [Phase A](../coupled_oscillators/README.md) · [Phase B](../coupled_oscillators/PHASE_B.md) · [Phase C](../coupled_oscillators/PHASE_C_PARTIAL.md) · [Phase D](../coupled_oscillators/PHASE_D_NOISE.md) · [Earlier evidence catalog](../../evidence/completed-2026-09-25/README.md) · [Mediated field](../mediated_patterns/README.md) · [Cy and Dee](https://github.com/gomercin/learning-lab/blob/f4e63883/research/developmental-playground/open-workshop/after-the-plate/README.md)

## The first solo forecast got worse

On twenty fresh pairs, B's held-out velocity MSE fell from .858 at initialization to .0617 after training. Velocity persistence scored 1.010 and an ordinary ridge teacher with the same full history scored .0493. The smallest measured trained B code singular SD was .649. A's minimum across all scored arms was .0877. The causal position delay model beat persistence by a wide margin. The instrument qualified.

| What A practiced | Mean solo position MSE at beat 8 |
|---|---:|
| A before rehearsal | .02243 |
| Solo rehearsal | .02087 |
| Raw current velocity | .02966 |
| Ordinary full-history velocity forecast | .03465 |
| Untrained B's code | .02453 |
| Trained B's code | .03507 |
| Trained B, trajectory correspondence broken | .02266 |
| Extra solo childhood plus solo rehearsal | .01876 |
| Conventional position delay forecast | .01966 |
| Position persistence | .40370 |

Trained B raised A's error by **43.7%** relative to the same B before training (95% paired interval 29.3–58.1%, 19 of 20 losses). The absolute MSE increase was .01054 [.00708, .01400]. All twenty trained-B copies lost to solo and broken correspondence. Seed 809 was the exception against untrained B, improving 2.3%. Each pair contributed one mean across its 48 new audition trajectories. All percentage effects here average the within-seed relative differences. [Frozen call](FIRST-CALL.md) · [All seed and trajectory errors, representation spectra and selected forecasts](evidence/first/paired.json.gz)

In seed 801, trajectory 47 at beat 25 gave the largest forecast disagreement. The second oscillator reached **1.329** eight beats later. The untrained-B copy called **1.337**, the trained-B copy **.555** and the ordinary-forecast copy **.731**. Both trained and untrained copies badly underestimated the magnitude of the first oscillator's negative position. On trajectory 20 at beat 38 the two copies differed by only .0073 in RMS position. Their second-position calls were −.486 and −.481 for an actual −.477. Selection used prediction disagreement, and the complete windows are archived.

## A different forecast exposed what survived

On twenty newly raised pairs, A received a new question. From positions up to the present, predict the displacement between beats four and twelve in the future. Both ends of the training label are available by waiting for A's own position sensor. The drummer had gone. For each new example we took **one origin from one new trajectory**. We fitted an identical affine readout from A's six frozen features. With zero examples every arm predicted exactly zero. The table shows clean displacement MSE on 128 other trajectories per pair.

| Earlier rehearsal or supplied reader | 0 examples | 12 | 24 | 48 | 96 |
|---|---:|---:|---:|---:|---:|
| Solo | .4035 | .8430 | .4762 | .3834 | .3548 |
| Raw current velocity | .4035 | .6158 | .3080 | .2593 | .2421 |
| Trained B | .4035 | .3306 | **.1409** | .1188 | .1072 |
| Untrained B | .4035 | .5338 | .3450 | .2785 | .2602 |
| Ordinary full-history velocity forecast | .4035 | .3672 | .1711 | .1449 | .1305 |
| Broken correspondence | .4035 | .7712 | .3755 | .3071 | .2831 |
| Extra solo practice | .4035 | .9372 | .4777 | .3749 | .3451 |
| Supplied position mean and slope | .4035 | .0661 | **.0251** | .0181 | .0147 |

At the declared 24 examples, trained-B rehearsal reduced error **57.2% [51.3%, 63.0%]** against untrained B, winning in all 20 pairs. At 24 it already beat the untrained reader at 96 on the panel means. Twelve examples sometimes made things worse than predicting zero, including four trained-B pairs and 19 solo pairs. The ordinary velocity teacher produced much of the gain. The trained-versus-ordinary difference was +11.2% [−0.7%, +23.2%]. The strongest reader used just the window mean and linear trend in each of the three positions. [Second call](SECOND-CALL.md) · [Complete curves including all adverse examples](evidence/second/paired.json.gz)

**Would that history help A correct a familiar rule when the physics changed?** We increased the two spring couplings from .2 to .8. Every arm began with exactly the same old delay forecast fitted from A-accessible position records. With 24 new examples its .0596 starting MSE fell to .0246 after trained-B rehearsal, .0247 after untrained-B rehearsal, .0250 after ordinary velocity teaching and .0215 with mean and slope. The relative trained-B advantage was **−1.1% [−9.5%, +7.3%]**. The predefined ±5% question remains unresolved. Crossing the controls sharpened the interpretation. From a blank readout, the displacement benefit also appeared under stronger coupling (+56.7% against untrained B). In familiar physics, adding 24 residual-fitting examples to the already competent old forecast worsened average error in every arm. Access to a relevant distinction and better adaptation of an existing forecast are different experimental outcomes. [All four coupling and starting-rule combinations](evidence/second/summary.json)

## The forecast itself carried the lesson

B's predictive readout mapped three latent values to three future velocities. On twenty further fresh pairs all those readouts were invertible (minimum singular value .0375). Whitening the predicted velocities and rotating them into the rehearsal axes reproduced every element of the hidden teaching target within 2.2×10⁻¹². Replaying A's training with these three forecasts reproduced its native predictions within 3.0×10⁻¹³. This exact replay uses a fixed alignment calibrated against B's rehearsal code. It establishes how much the message contained. The ordinary teacher comparison has no such calibration.

Teaching with the neural and conventional forecasts in the same physical axes favored the conventional ridge teacher. At 24 solo examples the plain neural forecast gave displacement MSE .1930 and ridge .1696. The mean paired neural advantage was −15.9% [−30.2%, −1.7%], favoring ridge in 16 of 20. Both forecasts were learned from the same velocity histories and labels. Thus an ordinary predictive lesson suffices here. B's predictive training mattered relative to its own untrained state. The channel carried its learned forecast. [Replay prediction](LAST-CALL.md) · [All rotations, residuals and scores](evidence/lesson/paired.json.gz)

## The price faded before the useful distinction did

We let the same twenty new pairs do 160 more updates on 32 new tracks of solo position practice. They received no further displacement or velocity supervision during practice. We separately refitted the displacement readout on the same 24 own examples at each checkpoint. The position readout stayed A's own throughout.

| Forecast | Trained-B rehearsal, immediate → later | Untrained-B rehearsal, immediate → later | Later trained-B advantage, paired 95% interval |
|---|---:|---:|---:|
| Native position | .03838 → .01807 | .02404 → .01785 | −1.1% [−2.3%, +0.02%] |
| Displacement after 24 own examples | .18877 → .18358 | .37064 → .35624 | **+48.2% [+38.1%, +58.3%]** |

At this later checkpoint the native difference lay inside the agreed five-percent equivalence band. The displacement advantage survived in 19 of 20 pairs. One further-practice duration was tested. The evidence supports a change in what was accessible from A's own history and the number of examples needed to fit this particular forecast. The learning procedure, channel and sensor roles were supplied. Faster correction of an unfamiliar relationship remains unresolved, and the fixed drummer had no opportunity to learn back. This closes the first one-way encounter. A reciprocal study would have to show what B subsequently learns through a distinction acquired by A. [Later solo scores](evidence/lesson/summary.json) · [Learning Lab campaign](https://github.com/gomercin/learning-lab/issues/154)

## Reproduction and costs

Run from the fork root using its prepared Python environment. Each command that writes experimental output requires a new destination. The initial four development pairs were reused only for design. Each of the three fresh panels used twenty new childhood pairs, with disjoint seed ranges. Forecast calls were recorded on the issue before each fresh execution. Errors, costs, checkpoint tensor hashes and case predictions are in the compressed JSON archives. The runner saves B before and after learning and A before and after rehearsal as local PyTorch state dictionaries. They regenerate from the archived seeds. Runtime and platform can affect exact last bits.

```sh
python -m experiments.developing_perspectives.encounter development work/dp-dev
python -m experiments.developing_perspectives.encounter fresh work/dp-first
python -m experiments.developing_perspectives.summary work/dp-first work/dp-first-summary
python -m experiments.developing_perspectives.second_piece development work/dp-dev work/dp-second-dev
python -m experiments.developing_perspectives.second_piece fresh work/dp-second-parents work/dp-second
python -m experiments.developing_perspectives.forecast_lesson development work/dp-dev work/dp-lesson-dev
python -m experiments.developing_perspectives.forecast_lesson fresh work/dp-lesson-parents work/dp-lesson
python -m experiments.developing_perspectives.verify
python -m pytest -q experiments/developing_perspectives/test_musicians.py
make check PYTHON=python
```

Per pair the neural B had 911 parameters, 32 childhood trajectories and 160 Adam steps × 64 sampled windows. A had 1,019 parameters, 16 childhood tracks and 160 steps. Rehearsal added 80 steps on 16 tracks. All auxiliary heads had 21 parameters. Extra solo cost 32 additional position tracks and 160 updates through the slightly larger A. Ridge used every eligible window and a linear solve, without iterative neural training. Each new readout fitted 21 coefficients from the specified prefix. No count equates all these methods in FLOPs. The three fresh parent encounters took 8.3, 8.5 and 8.3 seconds respectively across twenty pairs each on the local one-thread CPU runner. These timings cover the parent encounters only. [Development scores](evidence/development/summary.json) · [Second-piece development](evidence/second-development/summary.json) · [Final development](evidence/lesson-development/summary.json) · [Runtime environment](evidence/first/environment.json)

Verification independently recomputes the primary paired means and intervals from individual trajectories, checks that the zero-example errors agree across arms on every trajectory, and regenerates all recorded forecasts and checkpoint hashes for seeds 801, 1601 and 2401. Regression checks poison future observations, remove every partner object, and change the coordinate basis of the new readout. The figure reads the published numerical summaries. [Verifier](verify.py) · [Boundary tests](test_musicians.py) · [Figure source](figure.py)
