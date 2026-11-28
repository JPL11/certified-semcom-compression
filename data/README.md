# Input data

The analysis in `src/evsemcom_icnc_r7.py` reads two NumPy files per encoder.
They are not stored in this repository.

| File | Key | Shape / type | Content |
|---|---|---|---|
| `<tag>_pooled.npz` | `X` | `(n, d)` float32 | one pooled embedding per 50 ms event window |
| | `fams` | `(n,)` str | class label: `clean_m3ed`, `clean_tumvie`, `dead`, `hot`, `noise` |
| `<tag>_recs.npz` | `recs` | `(n,)` str | recording (stream) name of each window, used by the disjoint splits |

Tags used in the paper:

| Tag | Encoder | n | d |
|---|---|---|---|
| `evsemcom` | ViT-S/14 event encoder, joint-embedding predictive pretraining (main results) | 34,452 | 384 |
| `evjepaB` | ViT-B event encoder of the same family | 34,452 | 768 |
| `gep` | external GEP ViT-S encoder | 35,020 | 384 |

## How the features were made

The 39 streams are 12 clean base recordings (seven M3ED flight sequences and
five TUM-VIE motion-capture sequences) and 27 corrupted copies of nine of them.
Each corruption acts on the raw events over the whole stream.

| Class | Corruption |
|---|---|
| `dead` | all events dropped inside a random rectangle covering 40% of the sensor |
| `hot` | 150 random pixels, each firing at about 2,000 events/s, 90% of one polarity |
| `noise` | uniform random events at three times the stream's mean event rate |

Each window is rendered to a 140×140 polarity frame and passed through a frozen
encoder. The pooled feature is the mean of the 100 patch tokens.
`src/extract_pooled_generic.py` builds `<tag>_pooled.npz` and `<tag>_recs.npz`
from a directory of per-recording token files (`F[n, 101, d]` with the CLS token
first, plus a `win_valid[n]` mask), keeping the first 1,200 windows of each
recording.

## Getting the files

The pooled feature files (37 MB for `evsemcom`) are available from the author
on request. Place them in this directory as `data/<tag>_pooled.npz` and
`data/<tag>_recs.npz`.

The source event data come from
[M3ED](https://m3ed.io/) and [TUM-VIE](https://cvg.cit.tum.de/data/datasets/visual-inertial-event-dataset);
please cite those datasets if you use the features.
