# Data preparation

No raw data, compact arrays, user records or prediction files are included. Download each dataset from its provider and observe its access and reuse terms. Public availability alone does not make a dataset Apache-licensed.

| Dataset | Provider | Input used by the preparation code |
| --- | --- | --- |
| Sponsored Search | [Criteo](https://ailab.criteo.com/criteo-sponsored-search-conversion-log-dataset/) | `Criteo_Conversion_Search.tar.gz` |
| MerRec | [Mercari](https://huggingface.co/datasets/mercari-us/merrec) | The 120 Parquet shards specified below |
| SNAP Gowalla | [Stanford SNAP](https://snap.stanford.edu/data/loc-gowalla.html) | `loc-gowalla_totalCheckins.txt.gz` |
| Online Retail II | [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | Provider ZIP and its extracted `online_retail_II.xlsx` |
| Steam V2 | [UCSD](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data) | The version-2 `steam_reviews.json.gz` object identified in the source configuration |

The preprocessing configurations retain the source identifiers, hashes, filtering rules and format amendments needed by the five supported datasets. Historical experiment plans and records for other datasets are omitted. Recorded source hashes and data-validation rules are unchanged; do not edit a hash just to accept a different source file.

## Commands

Install the data dependencies with `python -m pip install -e ".[data]"`. Run the following commands from the repository root after downloading the inputs. Use a fresh work directory for each build.

```bash
python scripts/prepare_data.py sponsored_search --source data/raw/Criteo_Conversion_Search.tar.gz --work data/work/sponsored --output data/processed/sponsored_search
python scripts/prepare_data.py merrec --source data/raw/merrec --work data/work/merrec --output data/processed/merrec
python scripts/prepare_data.py snap_gowalla --source data/raw/loc-gowalla_totalCheckins.txt.gz --work data/work/gowalla --output data/processed/snap_gowalla
python scripts/prepare_data.py uci_online_retail_ii --source data/raw/online_retail_ii.zip --xlsx data/raw/online_retail_II.xlsx --work data/work/retail --output data/processed/uci_online_retail_ii
python scripts/prepare_data.py steam_v2 --source data/raw/steam_reviews.json.gz --work data/work/steam --output data/processed/steam_v2
```

The MerRec build expects shards 0 through 19 from each of `20230501`, `20230601`, `20230701`, `20230801`, `20230901` and `20231001`, named `<month>_<12-digit shard index>.parquet`: 20 shards per month, 120 files in total. Keep unrelated Parquet shards in another directory. This is the registered subset, not a claim to have used the complete MerRec collection.

Steam V2 has multiple redistributed objects with similar filenames. Its parser accepts the recorded object, including the nonstandard row syntax handled by the archived parser. A different hash requires a separate provenance check and may not reproduce the paper.

Online Retail II is evaluated on active trading days. The original calendar-day source check is retained, followed by its recorded active-day amendment; this does not fabricate events for days on which the business is closed.

## Compact format

Each successful build produces `metadata.json`, a file manifest, and 30 chronological storage bins. These bins are storage partitions, not necessarily 30 calendar days.

Each `day_XX.npz` contains row-aligned `numeric`, `categorical`, `group_missing` and `y_final` arrays. The matching `day_XX_timing.npz` contains `click_ts` and `pay_ts`, in seconds from the dataset origin; `pay_ts = -1` denotes no qualifying outcome. Category zero is reserved for missing or masked fields. The model consumes all four masks in the order recorded by `metadata.json`.

Preprocessing can require tens of gigabytes of working memory and substantial disk space. The provided scripts retain the original DuckDB memory limits and thread counts; adjust resource settings deliberately if the machine cannot support them, and record any change with the run.
