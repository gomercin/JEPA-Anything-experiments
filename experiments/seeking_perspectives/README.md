# Whom should the drummer listen to?

In family 2401 the same young drummer faced the same mixed concert twice. All four partners were present. In one copy the drummer had practiced beat eight; in the other it had practiced the later phrase. The ordinary position teacher was the best fixed teacher across the fresh performance panel. Its value for this particular concert depended on what the pupil had already done.

| Rehearsal chosen before this concert | After beat practice | After phrase practice |
|---|---:|---:|
| Hold the current forecast | .414 | .499 |
| Consult the returning clarinetist | .179 | .476 |
| Consult the conventional position teacher | **.154** | .458 |
| Consult the trained velocity peer | .377 | .152 |
| Consult the conventional velocity teacher | .367 | **.139** |
| Privately replay the beat recordings | .374 | .151 |
| Privately replay the phrase recordings | .158 | .456 |

Entries are realized solo MSE on 48 new tracks. The seeker chose private phrase replay in the first copy and private beat replay in the second. It recognized that its need had changed. It missed a slightly better teacher both times. On 24 matched opportunities per family, the choice changed in **98.1%** of initially untrained recipients, **66.0%** of recipients after native childhood and **32.9%** of recipients after the original return. Among teachers the reversal in the table held on the independent audit means across all 20 families: position versus velocity ridge gave .1346 versus .3470 after beat practice, then .4674 versus .1198 after phrase practice. [Frozen witness rule and forecasts](FIRST-CALL.md) · [Family outcomes and matched comparisons](evidence/selection/audit.json)

## Choosing a rehearsal from its consequences

The earlier drummer could retain a lesson from a clarinetist it helped develop. Other equally trained drummers could receive the same lesson. We kept both original exchanges, their checkpoints and the conventional methods that did better. Here the original trained clarinetist offers its 24-example position-derived forecast of mean velocity over beats +8 through +16. The conventional position teacher offers its forecast for the same phrase. An independently trained velocity peer and its full-history ridge comparator offer velocity on beat +8. They continue their own specialties when a different question is announced. PR #17 also preserves the ordinary-shaped A, echo and component-swap counterfactuals. From #155 we borrowed a diagnostic: force different choices in copies immediately before the decision, keep their ability to use answers fixed and follow their separate subsequent work. [North Star and campaign](https://github.com/gomercin/learning-lab/issues/154) · [Original return](../returning_perspectives/README.md) · [Learning to seek a receipt](https://github.com/gomercin/learning-lab/issues/155)

A consultation occupies one slot. Sixteen tracks have forecast origins one beat apart. Advice is immediately available; by the deadline only 10 or 16 new beat labels, or 2 or 8 new phrase labels, have matured. B can instead spend the same slot on 16 already heard, fully labeled soundcheck examples, including eight per question if it splits the slot. Holding spends no target vectors. B's two velocity-only forecasts can improve, be overwritten or stay as they are. At the audition the partner and all messages are gone.

The learner receives experience with the ten actions. On each exploration it sees the announced question, deadline, available partners and errors in its own two forecasts from a noisy soundcheck. Afterward it can evaluate its previous and updated forecasts on the same personal velocity recordings. A per-action ridge regression fits the two gains from **chosen outcomes only**. All methods use the same seven-feature level-and-trend update to absorb a lesson. Gains in this comparison are attributable to deciding how to spend a rehearsal. The first selector accumulates choice experience across four-slot visits to different checkpoint copies of B; within a visit the pupil keeps its own updates.

| Policy over 1,920 fresh decisions | Mean solo MSE |
|---|---:|
| Random available rehearsal | .14267 |
| Best fixed teacher, ordinary position | .11403 |
| Recent personal success | .11035 |
| Learn from the question and deadline | .10516 |
| Credit previous outcomes to unrelated actions and circumstances | .13547 |
| Use own soundcheck and learn from chosen outcomes | **.08910** |
| Same fitted values, restrict to private practice | .09066 |
| Same fitted values, require a teacher when available | .09786 |
| Same consultation gate, random available teacher | .09861 |
| Ordinary rule using current error, label availability and past advice accuracy | **.08362** |
| One-step matched-copy auditor, with privileged access | .07334 |

The recipient-conditioned chooser reduced error **14.4% [10.2%, 18.6%]** versus the question-only selector and won in all twenty families. It beat recent success by 18.7%, random selection by 36.3% and the best fixed teacher by 20.9%. Against its learned private-only counterpart the gain was **1.6% [−0.5%, +3.8%]**, inside the frozen ±5% equivalence band. The ordinary rule consistently chose private practice. Its known noise floors, current personal errors and available target counts were enough to do better on average. Requiring a teacher and randomizing the teacher behind the learned gate both increased error; neither interval cleared the full 5% practical threshold (lower bounds 4.974% and 3.943%). All single-source policies kept the benefit of a private fallback when that teacher was away. [All policy means and paired intervals](evidence/selection/summary.json)

**Access, use and benefit differed.** The seeker consulted 810 times. In 275 of those encounters its resulting solo score was worse than if it had held its forecast. A one-step auditor cloned the exact B, rehearsed each available option on the same tracks, ranked them on 96 independent clean tracks and measured realized performance on 48 others. Of 207 opportunities where a teacher beat the best private option by more than .01 audit MSE, B called someone 112 times and missed 95. Of 571 where private practice had that margin, B still called a teacher 151 times. There were 1,128 near ties and 14 occasions with no teacher present. The auditor knows the available messages, latent clean outcomes and possible consequences. B never sees those counterfactuals. In 32.1% of the forced first decisions, the action minimizing realized error on that first audition differed from the one minimizing the sum across all four auditions, with the actual seeker continuing independently in every branch. These are retrospective sums on a particular future; the public program did not reveal the later auditions. [Individual decisions, absences and four-slot continuations](evidence/selection)

## Can a once-poor peer earn another invitation?

In family 2402 a chance encounter on zero-based slot 50 let the returned drummer hear the changed velocity peer. Its advice error was .045; the still-untrained copy's error on the same passages was .826. Three concerts later the recipient deliberately called the improved peer again and scored .037 on beat eight. In the unchanged world it replayed its own beat recordings and scored .047. Those free paths included both new musical learning and new evidence about the peer. This is the first family in seed order with a deliberate post-change return. Such a return was unusual.

![Matched teacher values after different private practice, and the difference between hearing and discovering a peer's improvement.](who-to-hear.png)

At left are the four actual teacher forks from the opening concert. At right each gray line is one independent family and the dots are means. In the matched meeting, the skilled peer and the pupil's update are identical; only the remembered grade is poor or good. On the free path the peer actually stays unchanged or improves, and the learner must find out for itself. The free-path measure is the intended invitation before the exploratory coin. [Figure source](figure.py)

This panel followed each recipient for 96 slots without resetting its weights. Its first 32 concerts concerned the later phrase, then both questions recurred. In matched worlds one peer returned with its actual trained checkpoint and another stayed untrained. The responsive selector had 512 earlier exploratory decisions on separate material. From completed encounters it fitted a relation between its own gain, its current errors, deadline and how accurate the selected answer proved. At a new choice it used the last grade it personally observed. The alternative fit used the prior grade even in completed training encounters. Both had to learn how much a grade mattered for the recipient. The changepoint was hidden. A supplied 15% random exploration rate allowed incidental contact and wasted rehearsals. [Frozen change and memory call](PEER-CALL.md)

**Values changed with both musicians.** On the same fresh passages, a lesson from the returning clarinetist reduced the young B's later-phrase MSE by .392 at the beginning. After 96 choices, another lesson from that identical clarinetist **increased** it by .070. The stronger position teacher's initial gain of .484 also faded (final gain −.008). For the pupil that started from #17's already learned return, another original clarinet lesson was close to redundant at the outset (+.005, interval −.004 to +.015) and interfered at the end (−.062, −.075 to −.050). At the matched middle returned recipient, the old velocity peer worsened beat MSE by .490; the trained peer improved it by .072 on average, with an interval spanning zero for the latter absolute gain. Private beat replay gained .062. The untrained peer even helped the initially young B a little on average. A teacher's own forecast quality was insufficient to determine its marginal value for a particular pupil.

**The memory intervention.** After one real good meeting at the returned B's 32-slot checkpoint, every copy had identical musical weights. The conventional velocity teacher was away for this diagnostic. Remembering the good grade produced reinvitations on **18.3%** of opportunities; replacing it with the poor grade, or forgetting it, gave zero. The paired good-minus-poor difference was **18.3 percentage points [3.8, 32.9]**, with an increase in nine of twenty families. This missed the prespecified ten-point lower bound. The next solo MSE was .0659 instead of .0682, a **3.1%** reduction [−0.4%, +6.5%]. The controlled result establishes a change in whom B sought. The practical performance benefit remains unresolved.

**Finding the change freely.** Across the 1,280 post-switch slots of the twenty returned pupils, the peer was available 885 times in each world. With a trained peer there were 23 contacts, 18 from exploration and five deliberate. Eleven families made any contact. With the still-untrained peer all 18 contacts were exploratory. Intended invitations before the random override rose **0.55 percentage points [−0.44, +1.53]**. The auditor found nine openings where the improved peer beat every present alternative, including reusing a previously heard teacher's recording, by more than .01 MSE. All nine were missed. On most offers a private or conventional substitute was close or better. The two worlds yielded identical personal evidence and choices until the first contact with the changed peer in each path.

After the switch the responsive learner scored .0774, freezing its grade memory scored .0774, the lagged estimator .0772, and the ordinary current-error rule .0758. Substituting a private tape for a deliberate return to a known source scored .0788. The nonexploratory choices of the learned private-only rule were restricted to private practice (.0815); the common 15% random acts could still take that comparator to a teacher. The original, strictly private comparison is in the first panel. [Every choice, tape, available alternative and probe](evidence/peer) · [Paired uncertainty and access counts](evidence/peer/audit.json)

## Was a missed invitation worth investigating?

An auditor can know a peer has improved. A musician with no new evidence has to spend a real rehearsal to find out. At the exact switch checkpoint we gave the returned B an offered peer and a beat-eight concert. We forced a fresh meeting, the identical meeting with its grade withheld, or B's preferred non-peer alternative. Each branch then chose normally through seven more concerts with unknown future questions. We drew 24 matched eight-concert futures per family and crossed the two possible peer checkpoints for every future. The table shows mean realized solo MSE over all eight concerts. [Call frozen before these futures](LAST-CALL.md)

| Peer during the eight concerts | Force a new meeting | Take B's preferred alternative | Paired reduction from checking |
|---|---:|---:|---:|
| Has trained | .0757 | .0774 | +2.2% [−0.1%, +4.5%] |
| Has stayed untrained | .1595 | .0819 | −95.1% [−101.1%, −89.1%] |
| Equally likely, status hidden | .1176 | .0796 | **−47.8% [−51.0%, −44.7%]** |

The frozen equal-mixture harm forecast held. Its cost included later playing: mean error over the seven following concerts was .0853 after checking versus .0808 after the alternative. The prediction of a conditional benefit when the peer had improved remained unresolved in direction; the interval for that comparison lay within ±5%. Withholding only the grade preserved the first audition exactly. Keeping the grade when the peer had improved reduced error on the following seven concerts by roughly 0.4%, much smaller than the original checking cost in the equal mixture.

On the pooled absolute MSEs, the break-even proportion of improved peers was **97.8%** for the returned B. This is a point estimate for these two measured contingencies, this offer and this eight-concert continuation. The small gain in the improved world makes that threshold sensitive to sampling. The 50/50 prior was supplied. No horizon-aware exploration rule was taught. This prices one extra check and leaves other environments, priors and exploration schedules open. [Paired futures, actions and uncertainty](evidence/check)

## What developed, what it cost, and why stop here

Through its own selected outcomes the learner fitted a relation between its current capabilities and a rehearsal's expected contribution. A prior encounter could change a later invitation while the ability to absorb the answer stayed exactly fixed. Teacher rankings reversed with private practice. A once-valuable clarinet lesson came to interfere; independent training made a once-poor velocity peer a plausible source again. Autonomous discovery was rare, most apparent openings had inexpensive substitutes, and a check solely to find out failed the eight-concert test. These results sufficiently answer the bounded campaign question.

We supplied the two forecast clocks, separate teaching specialties, readouts, temporal features, ridge update, loss on solo performance, ability to remember a discrepancy and to measure two personal soundcheck errors. We also supplied the four-slot checkpoint curriculum, random exploratory decisions and access schedules. The committee of potential partners, the times at which developmental states were available, and the 15% random meetings were experimental design. The original musician weights, personal corrections, teacher grades, learned action-value coefficients, selected encounters and their consequences came from experience. There is no claim of discovering the questions, inventing the social channel or learning the exploration rate.

All central comparisons use the same material for fitting. In panel one, 20 families spent 5,120 exploratory rehearsal opportunities, including **1,533 consultations**, to acquire the ledger. The learned selector subsequently spent an average of 15.12 three-vector updates per opportunity and consulted on 810 of 1,920 fresh slots. The ordinary current-error rule used zero consultations from the start. Counting all 352 slots per family, exploration followed by learned selection scored **.12757** versus **.08366** for that ordinary rule from the beginning. Mean paired error increased 52.5% [46.9%, 58.2%]. This counts the forgone work of learning the selector. It does not amortize costs over hypothetical future performances. Each four-slot residency also had a matched 16-label private preparation. Each slot used 16 fully labeled personal soundcheck tracks and 48 separate audition tracks. The 96 extra tracks and counterfactual copies belonged to the auditor. In the hidden-change panel, fitting cost 512 earlier chosen slots per family under hidden stretches of practice; each comparator was offered identical experience. The final check reused those fits. Computation for oracle branches, mental comparisons and regression differs from an actual rehearsal. [Exploration performance and vector counts](evidence/selection/costs.json)

**Preserved routes.** The initial opportunity scan and restricted-private development scores are at `7d556a3`. We reopened the assumption that private rehearsal had to use only newly matured labels; buffered replay sharply reduced the consultation advantage. The first hidden-peer pilot at `9ffa7ea` fitted only the previous grade on historical encounters. The later fit distinguished the grade actually measured on a completed training encounter from the last grade available at a new choice. Both are compared in the fresh hidden-change panel. The fresh panels kept all 20 families. The second and third calls used disjoint new music on the same lineages, so the three counts of twenty cannot be pooled as independent lives. All intervals are two-sided 95% Student intervals over independent families. Score percentages are means of within-family relative reductions. Only the declared primary contrast in each call was confirmatory. [Development, stopped routes and fresh evidence](evidence)

## Reproduction

The parent is PR #17 at `4b2213878868ba5966a8e83bd6ac4c5bb535d045`. All files in the original two experiment directories remain identical. The loaders restore or regenerate exact first-encounter states, confirm the post-solo A scores against their archive and check the returned B digest before making a copy. The clean oscillator physics, observation noise and sampler are inherited. New music keys are defined in [workshop.py](workshop.py). Splits 1–3 score choice learning, 4–6 score changing peers and 7 scores the final futures. No test label enters a selector fit. The audit covers the specified rehearsal menu. Private recording replay used the 16 personal soundcheck tracks; a pupil with a larger replay library or a different update rule could face different choices. The original return tensors may be regenerated in an empty cache. [Runtime and frozen revisions](evidence/environment.json) Execute from the fork root using its prepared Python environment:

```sh
export OPENBLAS_NUM_THREADS=1
python -m experiments.seeking_perspectives.selection fresh /tmp/seek-panel --cache /tmp/seek-parents
python -m experiments.seeking_perspectives.audit /tmp/seek-panel /tmp/seek-panel/audit.json
python -m experiments.seeking_perspectives.costs /tmp/seek-panel --cache /tmp/seek-parents
python -m experiments.seeking_perspectives.peer fresh /tmp/peer-panel --cache /tmp/seek-parents
python -m experiments.seeking_perspectives.peer_audit /tmp/peer-panel /tmp/peer-panel/audit.json
python -m experiments.seeking_perspectives.check_again fresh /tmp/peer-panel /tmp/check-panel --cache /tmp/seek-parents
python -m experiments.seeking_perspectives.verify --replay --cache /tmp/seek-replay
python -m experiments.seeking_perspectives.figure
python -m pytest -q experiments/seeking_perspectives/test_boundaries.py experiments/returning_perspectives/test_reunion.py experiments/developing_perspectives/test_musicians.py
make check PYTHON=python
```

Local checks included eight encounter tests, Ruff, the repository's deterministic suite, independent recounts of the main effects and full seeded replay. The default repository suite deselects its historical long oscillator CLI test, and one historical field-manifest check skipped in the isolated checkout. The new boundary tests poison evaluator data and unselected messages, check delayed-label access, and remove all partners at audition. [Verification source](verify.py) · [Boundary tests](test_boundaries.py)
