# ReMA

Code for **Self-Calibrating Cross-Modal Vessel Association in Maritime IoT via Continual Evidence Learning**.

ReMA associates visual vessel tracks with AIS identities for shore cameras and hovering UAVs. Unlabeled motion establishes a provisional spatial mapping. Geometry, historical memory, and revisable identity evidence then adapt while source-trained neural weights remain fixed.

**This repository contains code, pretrained checkpoints, and fixed configurations. Dataset files, images, videos, cached mappings, and saved predictions are not included.** See [data/README.md](data/README.md) for the dataset layout and field definitions.

## Quick start

Python 3.10 or later is required. CPU inference is supported.

```bash
python -m pip install -r requirements.txt
```

Obtain the dataset separately and place its sequence folders inside `data/`, or point to an existing dataset directory:

```bash
python main.py --data-root /path/to/ReMA_Dataset --sequence Shore_03
python main.py --data-root /path/to/ReMA_Dataset
```

When the dataset is in `data/`, run:

```bash
python main.py
```

The default command processes all 16 benchmark sequences. It recomputes adaptive initialization from the sensor CSVs and writes:

```text
results/<sequence>/matches.csv
results/<sequence>/predictions.npz
results/<sequence>/startup.json
```

`matches.csv` contains `Time,VideoID,MMSI,Status`. MMSI is the assigned anonymized AIS identity. Status is `waiting` before initialization, `matched` for an accepted identity, or `unmatched` when no identity is accepted. Input IDs are opaque strings. Startup follows the observation clock; processing time depends on the sequence and hardware.

## Code layout

```text
main.py           Read sensor CSVs, run ReMA, and save associations
src/              Adaptive initialization, geometry, neural scoring, memory, and audits
models/           Eight primary source-trained checkpoints and calibrations
configs/          Fixed primary source/target assignments and settings
reproduction/     Five grouped 12-source/4-target configurations and checkpoints
evaluate.py       Offline evaluation using separately supplied reference labels
data/README.md    Dataset description and input format
```

The neural architecture and adaptation logic are unchanged from the frozen final release. The public entry points add an external data-directory option and clear missing-data messages. A C compiler is optional: the assignment solver uses NumPy when native acceleration is unavailable, including on Windows.

## Offline evaluation

After inference, evaluate saved predictions against the separately supplied `fusion.csv` reference labels:

```bash
python evaluate.py --data-root /path/to/ReMA_Dataset
```

Evaluation covers the full recording, including startup waiting. `Include=0` observations are excluded according to the reviewed annotation mask. Ground-truth correspondences are read only by the offline evaluator; inference reads only sensor observations and does not access `fusion.csv` or archived predictions.

Five frozen grouped source/target splits can also be replayed:

```bash
python main.py --split R01 --data-root /path/to/ReMA_Dataset
python evaluate.py --split R01 --data-root /path/to/ReMA_Dataset
```

Use `R01` through `R05`. These commands run the supplied checkpoints; they do not train models or select parameters. The primary checkpoints retain their frozen source-training provenance, including the original IR03 source version; final evaluation uses the replacement IR03 sequence. The original source CSVs are not distributed here.

This release provides pretrained inference and offline evaluation, rather than a from-scratch training or paper-figure generation pipeline. Small numerical differences may occur across library versions and devices near decision boundaries.

## Citation

Yuxu Lu, Jingming Zhang, Xiaoyu Li, Haifeng Ding, and Dong Yang. **Self-Calibrating Cross-Modal Vessel Association in Maritime IoT via Continual Evidence Learning**. Manuscript.

Machine-readable metadata are provided in [CITATION.cff](CITATION.cff).
