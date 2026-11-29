# Dataset description

Dataset files are **not included** in this repository. A download link and access terms will be added when the dataset is released. No images, videos, CSV observations, annotations, cached spatial mappings, or saved predictions are distributed with this code.

## Benchmark scope

The final benchmark contains 16 sequences: four shore-camera sequences, eight visible-light UAV sequences, and four infrared UAV sequences. The shore sequences are 30 minutes each. UAV recordings retain their available continuous duration without padding or concatenation. Visual tracks and AIS observations are sampled every 5 seconds. The final IR03 sequence is the 18-minute replacement.

Visual IDs, AIS identities, and timestamps in the prepared dataset are anonymized. Relative time intervals and within-sequence identity consistency are retained. An unavailable AIS counterpart means no usable correspondence in the supplied streams; it does not establish whether a vessel carries or operates AIS equipment.

## Directory layout

```text
ReMA_Dataset/
  Shore_01/
    metadata.json
    csv/
      visual.csv
      ais.csv
      fusion.csv       # Reference annotations; offline evaluation only
  ...
  Shore_04/
  UAV_V_01/
  ...
  UAV_V_08/
  UAV_IR_01/
  ...
  UAV_IR_04/
```

Place these folders inside this repository's `data/` directory, or pass their parent directory with `--data-root`. Images and visualization videos are not required for this CSV-based association code.

## Sensor CSVs

Files use UTF-8 (an optional UTF-8 BOM is accepted), a header row, and comma separators. Rows must be unique for each `(Time, VideoID)` or `(Time, MMSI)` pair and lie on the sequence's 5-second sampling grid.

| File | Columns | Meaning |
| --- | --- | --- |
| `visual.csv` | `Time,VideoID,CenterX,CenterY,Width,Height` | Track identity, image-box center and box dimensions in pixels |
| `ais.csv` | `Time,MMSI,East_m,North_m,Speed_mps,Course_deg,Longitude,Latitude` | AIS identity, local metric position, speed in m/s, course in degrees, and geographic position |

`Time` is an ISO-8601 timestamp consistent with `metadata.json`. `VideoID` and `MMSI` are string identifiers. East/north coordinates share one fixed local frame within a sequence. The association reader uses local metric positions; longitude and latitude are retained in the prepared CSV but are not required by the reader. Blank speed or course values mean unavailable measurements, not zero. Visual observations without an AIS counterpart remain in `visual.csv`.

## Sequence metadata

Each `metadata.json` supplies:

| Key | Meaning |
| --- | --- |
| `start` | First sampled timestamp, consistent with both sensor CSVs |
| `frames` | Number of 5-second sampling steps |
| `image_width`, `image_height` | Source image dimensions in pixels, used by offline evaluation |
| `platform` | Platform category for grouped evaluation: `Shore`, `UAV_V`, or `UAV_IR` |

Additional provenance fields may be present. Sensor timestamps must satisfy `start + 5*t` seconds for integer `0 <= t < frames`. The supplied `configs/sequences.json` maps the 16 benchmark sequence names to their frozen source-trained checkpoints.

## Reference correspondences

`fusion.csv` is optional for inference and required for evaluation. Its prepared-data columns are:

```text
Time,VideoID,MMSI,CenterX,CenterY,Width,Height,East_m,North_m,
Speed_mps,Course_deg,Longitude,Latitude,Include,IdentityMMSI,
AISAvailable,IsAnchored,AnnotationStatus
```

The evaluator uses `Time`, `VideoID`, `MMSI`, and `Include`. `Include=1` admits a reviewed observation to evaluation; `Include=0` excludes anchored or unresolved observations according to the benchmark mask. For included observations, a blank MMSI denotes an unavailable usable counterpart. `IdentityMMSI` preserves known track identity independently of momentary AIS availability; it is not an inference input. Additional columns document availability and annotation status.

Do not merge reference identities into the sensor inputs. Any three-row visualization supplied separately depicts reference correspondences, rather than model predictions.

## Protocol

Sequences are processed chronologically, predictions precede updates, and online states reset between sequences. Primary evaluation covers the complete recording and retains startup waiting and initialization failures. Source/target settings are fixed in `configs/folds/` and `reproduction/`; target reference labels are not used to select parameters.
