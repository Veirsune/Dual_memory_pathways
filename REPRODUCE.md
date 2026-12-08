# Reproducing the formal comparisons

Run commands from the root of the checkout in Bash. The source and checkpoint files use the original experiment identifiers. In the speech and pixel training code, `gdsm` selects the candidate–stable model, and `commit` is its internal cell name. Each dataset has its own trained model. The study inventory distinguishes independent fits from the six fine-tuned descendants.

## Environment and offline checks

Python 3.10, PyTorch 2.0.0, SpikingJelly 0.0.0.0.14 and NumPy 1.23.0 were used for the archived CPU runs. Install compatible PyTorch/CuPy CUDA builds for the GPU training path. For CPU training or inference, CuPy is optional. One CPU thread per worker is suitable for the compact rule replay.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify_results.py
```

## Prepare the five recognition tasks

Unzip the official SHD and SSC HDF5 files into `datasets/shd/` and `datasets/ssc/`. The expected filenames are `shd_train.h5`, `shd_test.h5` and `ssc_{train,valid,test}.h5`. Both pipelines use the official test order. The unified speech pipeline sums consecutive groups of five cochlear channels. The separate strong SHD pipeline takes the maximum across each group. [Heidelberg spiking datasets](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/)

```bash
python -m unified_clean.prepare shd datasets/shd work/data
python -m unified_clean.prepare ssc datasets/ssc work/data
python -m mnist_study.prepare --download --root datasets --output work/data
```

For DVS Gesture use the presegmented Tonic archive from Figshare. The converter verifies its MD5. It keeps 100 equal-duration bins per gesture, pools counts spatially to 32 by 32 and retains the polarity channels. Subjects 1–19, 20–23 and 24–29 form the training, validation and test splits. [Gesture archive](https://api.figshare.com/v2/file/download/38022171)

```bash
mkdir -p datasets
curl -fL https://api.figshare.com/v2/file/download/38022171 -o datasets/gesture.tar.gz
python -m vision_tasks.prepare_gesture --archive datasets/gesture.tar.gz --output work/gesture-frames --steps 100 --subjects {1..29}
python -m unified_clean.prepare gesture work/gesture-frames work/data
```

The two MNIST tasks use the same data file. The archived training split used seed 1701 and the fixed pixel permutation used seed 1702. Historical hashes of the prepared archives are included with the results. [Data hashes](results/recognition/input-sha256.json)

## Fit the recognition and SHD control models

The five-benchmark campaign used seed 42. The protocol also records four reserved seeds. The full campaign used three models per task, each trained from random initialization for 200 epochs. It selected the earliest epoch with the highest clean validation accuracy. On CUDA the runner chooses microbatches based on device memory while preserving the effective batch size. [Protocol](unified_clean/protocol.json) · [Executed campaign](unified_clean/campaign.json)

```bash
for task in shd ssc gesture smnist psmnist; do
  for model in fsnn dmp gdsm; do
    python -m unified_clean.train "$task" "$model" 42 --device cpu --data work/data --out work/runs
  done
done
for model in single_scalar_gate single_vector_gate gdsm_scalar gdsm_wide_scalar dmp30 dmp30_plus30 dmp30_rank1_write; do
  python -m unified_clean.train shd "$model" 42 --device cpu --data work/data --out work/runs
done
```

To reproduce the matched SHD fine-tuning, start from the distributed validation-selected clean weights. Six models see the same mixture of clean utterances, silence and Poisson noise. The recipe fixes the final fine-tuning epoch at 12. The evaluation tests an 80-frame interval after training with 20- and 40-frame intervals.

```bash
for model in dmp gdsm gdsm_scalar gdsm_wide_scalar single_scalar_gate single_vector_gate; do
  python -m shd_retention.train "$model" --clean-runs results/recognition --data work/data --output work/retention
done
python -m unified_clean.retention_pairs results/retention work/paired.csv
```

The strong SHD comparison uses a separate 128-wide backbone, an archived common cold initialization, seed 201 and all 8,156 training examples. Its raw epoch-200 weights make the reported predictions. The fixed cold initialization makes the matching reproducible. The original DMP is a reused reference training. A common training entry point is also provided for this baseline.

```bash
for model in dmp30 single_gate30 dual_rank1_15_15; do
  python -m strong_shd.fit "$model" --raw datasets/shd/shd_train.h5 --output work/strong
done
```

## Rule with five observations

Two independently sampled rules delimit blocks. Each query uses the current rule and the majority of the five local observations. Every model learns from the correct task response, with 4,096 training streams and 512 validation streams. An eight-for-eight score requires all matched query variants for one background to be correct. The long condition tests 16 intervening judgments; training reached four. The three seeds see the same replay backgrounds. [Training protocol](results/rules/protocol.json) · [Per-query and paired scores](results/rules/replay/means.csv)

To replay the 18 supplied checkpoints on newly constructed inputs, or to retrain one of the six families:

```bash
mkdir -p work/rule-replay work/rule-training
for seed in 42 43 44; do
  python -m twelve_ax.rule_update_replay results/rules work/rule-replay --seed "$seed"
done
python -m twelve_ax.rule_update_report work/rule-replay
cp results/rules/protocol.json work/rule-training/
python -m twelve_ax.candidate_train --root work/rule-training --family prototype_hold --seed 42 --device cpu
```

Here stable writes take signed values when a learned detector fires; other coordinates retain their previous value. The retained event modulates the candidate readout. The two-frame control uses exactly the same parameter count and limits access to recent writes. Six independently trained families include DMP and a non-spiking GRU.

## Interrupted continuous observations

The simulated spring–damper study predicts position and velocity during gaps in the sensor stream. Six initial models and two feedback controls were trained for 80 epochs, using seed 42. Evaluation averages normalized mean squared errors equally across gaps of 8, 16 and 32 steps. Frozen-model confirmation uses 2,048 additional trajectories. Raw sensor streams can be regenerated with the supplied seeds. The report also compares classical filters. [Initial protocol](results/observation/initial/protocol.json) · [Feedback protocol](results/observation/feedback/protocol.json)

To regenerate the independent confirmation from all eight supplied weights:

```bash
mkdir -p work/observation
cp -R results/observation/initial results/observation/feedback work/observation/
python -m continuous_observation.confirm --initial work/observation/initial --feedback work/observation/feedback
python -m continuous_observation.confirmation_report --initial work/observation/initial --feedback work/observation/feedback
```

To retrain, create fresh output directories and generate identical training inputs for both groups:

```bash
mkdir -p work/spring-training/{initial,feedback}
for group in initial feedback; do
  cp "results/observation/$group/protocol.json" "work/spring-training/$group/"
done
python -m continuous_observation.data work/spring-training/initial/data
cp -R work/spring-training/initial/data work/spring-training/feedback/
for model in dmp30 single30 dual30 single60 gru64 rkn30; do
  python -m continuous_observation.train --root work/spring-training/initial --family "$model" --seed 42
done
for model in feedback_candidate feedback_stable; do
  python -m continuous_observation.train_feedback --root work/spring-training/feedback --family "$model" --seed 42
done
```
