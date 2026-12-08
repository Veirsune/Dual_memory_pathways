# Candidate and Stable Memory States in Spiking Neural Networks

Can a spiking layer keep useful evidence while it processes the next input? We started with Dual Memory Pathways (DMP), which gives a layer of spiking neurons one shared slow state. We added a second state. The candidate follows the input continuously. A learned gate decides when the stable state takes a copy. We expected this separation to help the network track new evidence without losing older information.

This repository is the final research record. A slow pathway helped substantially on speech and sequential digits. The incremental value of a second state depended on the task, the readout time and the baseline. A gated single state matched our clean SHD result and retained more correct answers through silence. We ended the architecture investigation and are sharing the full-scale comparisons, including the results that changed our interpretation.

## Recognition on five benchmarks

Each entry comes from a separate 200-epoch training run. Within each task we paired the initialization of the fast pathway, data split, batch order, optimization settings and validation rule. All runs used seed 42. FSNN retains ordinary LIF membrane dynamics. DMP has 40 shared slow coordinates per memory layer. GDSM, our candidate–stable model, has 20 candidate and 20 stable coordinates. Speech and image models use two 256-neuron hidden layers. In the gesture model only the fully connected hidden layer carries an explicit slow state.

| Official test, whole-event accuracy | FSNN | DMP | GDSM | GDSM minus DMP |
|---|---:|---:|---:|---:|
| SHD spoken digits | 57.07% | 80.48% | 85.07% | +4.59 pp |
| SSC spoken commands | 62.47% | 75.11% | 75.39% | +0.28 pp |
| DVS Gesture | 85.61% | 86.74% | 86.74% | 0.00 pp |
| Sequential MNIST | 64.55% | 98.24% | 97.75% | −0.49 pp |
| Permuted sequential MNIST | 46.63% | 94.34% | 92.49% | −1.85 pp |

A useful distinction emerged on SHD. With the same clean training schedule, a scalar-driven gated single state scored **85.11%**, compared with **85.07%** for the vector-driven dual state above and **85.34%** for a scalar-driven dual state. The gain over DMP alone does not identify a benefit specific to the second state. The state-coordinate budget was matched in the main table. Trainable parameters varied, for example 128,418 for DMP and 138,844 for GDSM on SHD. [Training inventory](results/training-inventory.csv)

## What changed our interpretation?

**Adding capacity.** Holding the original 30-dimensional scalar-driven LMU intact and adding 30 stable coordinates raised clean SHD accuracy from 83.79% to 85.38%, with 15.46% more parameters. Constraining the candidate-to-stable write to rank one raised whole-word accuracy to 87.50%, while accuracy after 80 silent frames was 5.21%. A stronger SHD recipe gave a different ordering. With 30 total coordinates per layer, seed 201, data augmentation, dropout, and a fixed 200th-epoch readout, DMP scored **91.96%**, the gated single state **91.43%**, and the 15+15 rank-one dual state **89.44%**. Each comparison has its own training conditions. [Increment and rank-one results](results/shd-contrasts) · [Strong-recipe paired predictions](results/strong)

**Keeping an answer during silence.** After 12 further epochs on a common mix of clean words and words followed by interference, the scalar dual model led the scalar single model on whole-word classification, 87.77% to 78.05%. To ask what each model *kept*, we took the 767 test utterances both recognized in the last 20 frames before silence. After another 80 silent frames, the single model still recognized **515/767 (67.14%)** and the dual model **285/767 (37.16%)**. With vector drives the corresponding counts were 455/713 and 247/713. The training loss explicitly encouraged a correct terminal answer. The write gate received no noise-position labels. [Matched counts](results/retention/paired.csv)

**Remembering a rule while processing new evidence.** Here the stable bank stored signed events directly and modulated the candidate readout. Six architectures were trained on the same five-vote decisions with three seeds each. In a frozen replay, a new rule had to remain available across other decisions. After 16 intervening decisions, the persistent-event model answered all eight matched rule-switch questions correctly on 41.94% of backgrounds. The three training runs scored 0%, 42.50% and 83.33%. An equally sized two-frame write control and DMP both scored 0% on this strict measure. The ordinary GRU scored 100%. When queried immediately, the short-write control led the persistent model, 95.83% to 68.89%. This supports a conditional role for persistence in this event-writing variant. The speech classifier uses a different write operation. [Per-seed answers and curves](results/rules/replay)

**Estimating a changing system through missing observations.** Eight trained models estimated position and velocity in a simulated spring–damper system. On 2,048 fresh trajectories, mean standardized squared error during gaps of 8, 16 and 32 steps was 0.2119 for DMP30, 0.2080 for a 30+30 dual state and **0.2004** for a gated single state of size 60. Lower is better. Retaining an old representation is only part of this task because the physical state keeps moving. [Independent confirmation](results/observation/comparison.csv)

## Model equations

Let $s_t$ denote an $M$-channel layer input, $N$ the number of LIF neurons and $d$ the dimension of one memory bank. All neurons in a layer share each bank. The slow state contributes an $N$-component current through a learned read matrix.

DMP uses a scalar input drive and a discretized Legendre memory update

$$
x_t = \phi(w_u^\top s_t+b_u),\qquad
h_t = \bar A h_{t-1}+\bar b\,x_t,\qquad
I_t=W_f s_t+W_h h_t+b.
$$

Here $\phi$ is the input activation used in our implementation (ReLU). The effective read matrix absorbs any fixed read scale. In the dual model the vector projection can drive different candidate coordinates. The stable state reads the *previous* candidate. With elementwise multiplication denoted by $\odot$, the update is

$$
u_t=\phi(W_u s_t+b_u),\qquad
p_t=\bar A p_{t-1}+\tilde b\odot u_t,
$$

$$
m_t=(1-g_t)\odot m_{t-1}+g_t\odot R p_{t-1},\qquad
I_t=W_f s_t+W_p p_t+W_m m_t+b.
$$

$\tilde b$ is the fixed input scale used with the vector projection. $R$ is the identity for the direct write. In the rank-one control $R=ab^\top$. Each read matrix maps $d$ shared numbers to $N$ neuron currents. The gate combines current input statistics with their causal history. The clipped sigmoid is multiplied by a binary permission from the input stream. A coordinate with $g_{t,j}=0$ keeps its previous value and remains available for reading.

The single-state control can also close its write gate. For a candidate update $\hat h_t=\bar A h_{t-1}+B u_t$, it uses

$$
h_t=h_{t-1}+g_t\odot(\hat h_t-h_{t-1}).
$$

For whole-event sequence classification, the objective is cross-entropy on mean output scores. In the delayed SHD comparison, the two cross-entropies on whole-sequence and final-20-frame mean scores receive equal weight. The gesture head averages its output membrane potentials. [Recognition implementation](unified_clean/model.py) · [Single-state recurrence](unified_clean/single_state.py) · [Event-writing variant](twelve_ax/event_memory.py)

## Reproduce the results

Start with the saved predictions. This command needs Python and NumPy and checks every published model file against its SHA-256 digest.

```bash
python verify_results.py
```

The archive contains **57 checkpoint entries**. These represent 15 five-benchmark fits, 7 additional clean SHD controls, 6 matched SHD fine-tunes, 3 models from the strong SHD comparison (one reused DMP checkpoint), 18 rule-task fits and 8 observation-task fits. A checkpoint after fine-tuning shares its initialization with its corresponding clean fit. Each row identifies the task, seed, epoch budget, parameter count and weights. The data preparation, training and replay commands are in the reproduction guide. [Training inventory](results/training-inventory.csv) · [Reproduction guide](REPRODUCE.md)

The DMP baseline builds on the work of Pengfei Sun, Zhe Su, Jascha Achterberg, Giacomo Indiveri, Dan F. M. Goodman and Danyal Akarca. Our gesture baseline reconstructs the architecture from the paper. The spring experiment includes the authors' MIT-licensed RKN recurrent core. [Original DMP paper](https://doi.org/10.1038/s42256-026-01255-3) · [Upstream DMP code](https://github.com/sunpengfei1122/Dual_memory_pathways) · [RKN source](https://github.com/ALRhub/rkn_share) · [RKN license](continuous_observation/rkn_share/LICENSE)
