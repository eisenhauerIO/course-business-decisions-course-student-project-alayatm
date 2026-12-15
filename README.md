# Screening for Bid-Rigging Cartels: Replicating Clark, Coviello and De Leverano (2025)

![Run Notebook](../../actions/workflows/run-notebook.yml/badge.svg)

ECON 481: Data Science for Economists, Autumn 2026. Final replication project.

## Paper

Clark, R., Coviello, D., and De Leverano, A. (2025). [Complementary Bidding and the Collusive Arrangement: Evidence from an Antitrust Investigation](https://ideas.repec.org/a/aea/aejmic/v17y2025i2p66-93.html). *American Economic Journal: Microeconomics*, 17(2), 66–93.

The paper studies how bid-rigging cartels in procurement auctions designate a winner and have the other members submit higher "cover" bids. It shows that this leaves a measurable gap in the distribution of bids around the winning bid, and turns that pattern into a screen that can be run using only bid data.

## What this project does

The paper's main data (asphalt contracts in Montreal and Quebec City) are confidential. This project reproduces every exhibit that uses public data, rewriting the authors' Stata code in Python:

| Exhibit | Market | Status |
|---|---|---|
| Figure A25 | Ohio school milk cartel | Exact match |
| Figure A26a, Table A15 | Japanese municipal auctions | Exact match |
| Figure A26b, Table A15 | Japanese national auctions | Exact match |
| Figure A27 | Georgian national procurement | Close match (no coefficients published) |

It then checks the results' robustness (numerical precision, clustering by auction, window width) and extends the analysis with a machine-learning cartel detector.

## Repository layout

```
project.ipynb            main notebook: the full analysis, top to bottom
auxiliary/data.py        loads the data and builds the bid gaps
auxiliary/screen.py      the paper's bin regressions and KS test
auxiliary/plots.py       figures
auxiliary/paper_values.py coefficients from the authors' output, for comparison
scripts/prepare_data.py  builds data/ from the openICPSR package (run once, locally)
data/                    public data used by the notebook (about 9 MB)
tests/                   unit tests
```

## Data

All data come from the authors' replication package, [openICPSR E201303V1](https://www.openicpsr.org/openicpsr/project/201303/view), which redistributes public data from Porter and Zona (1999), Wachs and Kertész (2019) and Chassang et al. (2022). The Japanese national file was reduced from 2.5 GB to the columns used here; `scripts/prepare_data.py` documents every step.

## Reproducing

```bash
micromamba env create -f environment.yml
micromamba activate econ481-cartel-screen
pytest tests
pytest --nbmake project.ipynb
```

The GitHub Actions workflow in `.github/workflows/run-notebook.yml` runs `ruff` and then executes the notebook on every push to `main`.
