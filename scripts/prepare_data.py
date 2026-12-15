"""Build the files in data/ from the authors' openICPSR package (E201303V1).

Run once, locally, with the unzipped package path as the argument. CI does not
run this script; it uses the committed files in data/.

    python scripts/prepare_data.py /path/to/3_replication_packageAEJMicro
"""

import sys
from pathlib import Path

import pandas as pd

src = Path(sys.argv[1]) / "data" / "original_dataset"
out = Path(__file__).resolve().parent.parent / "data"

# Ohio school milk: copied as is (0.6 MB).
pd.read_csv(src / "ohio_milk_data.csv", index_col=0).to_csv(out / "ohio_milk_data.csv")

# Japan municipalities: keep only the columns the screen uses.
cols = ["pid", "norm_bid", "delta", "delta2"]
muni = pd.read_csv(src / "muni_sample.csv", encoding="latin-1", usecols=cols)
muni.to_csv(out / "japan_muni_bids.csv", index=False)

# Japan national: the original .dta is 2.5 GB. Keep the FLAG == 0 sample and
# the seven columns used by japan_finaldataset.do.
keep = ["id", "FLAG", "rank1_p", "percent_reserve"]
keep += [f"percent_reserve{k}" for k in (1, 2, 3)]
parts = []
with pd.read_stata(
    src / "national_sample.dta",
    columns=keep,
    chunksize=500_000,
    convert_categoricals=False,
) as reader:
    for chunk in reader:
        parts.append(chunk[chunk["FLAG"] == 0].drop(columns="FLAG"))
national = pd.concat(parts, ignore_index=True)
national.to_parquet(out / "japan_national_bids.parquet", compression="zstd")

# Georgia: national ("NAT") contracts only, as in Georgia_finaldataset.do.
georgia = pd.read_excel(src / "bid_data.xlsx")
georgia = georgia[georgia["official_contract_id"].astype(str).str.contains("NAT")]
georgia[["official_contract_id", "relative_cost"]].to_csv(
    out / "georgia_nat_bids.csv", index=False
)
