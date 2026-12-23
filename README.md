# Protein–probe cofolding with Boltz-2: interaction hotspots and cryptic pockets

Code and derived data for *"Protein–probe cofolding reveals ligand interaction
hotspots and cryptic binding pockets"*.

## Contents

| Path | What it is |
|---|---|
| `Set_Replicas/src/silc_boltz/` | Shared Python module (config, structures, probes, interactions, tables) |
| `Set_Replicas/scripts/` | Pipeline: index Boltz-2 outputs, fetch references, measure probes, crystal interactions, hotspots |
| `Set_Replicas/config/` | One YAML per prediction set (`apo`, `holo`, `rnp`, `dinamicas`, ...) |
| `Set_Paper/scripts/` | Scripts that produce every table and figure of the paper |
| `Set_Paper/results_paper/` | The tables (CSV) and figures (PNG) of the paper |
| `Set_Paper/clasification/` | Pocket classification (rigid / flexible / cryptic) of 11,641 systems |
| `Comparadores/` | Scripts for the external comparators (FTMap, PocketMiner) |
| `config/interactions_search.yml` | Settings for the protein–ligand interaction step |
| `Interactions-search/` | Git submodule, pinned at commit `7aa27c6` |

## Installation

```bash
git clone --recurse-submodules https://github.com/Volks24/paper_boltz_silcs.git
cd paper_boltz_silcs
conda env create -f environment.yml
conda activate aism-boltz2
```

Structure prediction used Boltz-2 v2.2.0 in a separate GPU environment
(`pip install boltz==2.2.0`).

## Reproducing the tables and figures

The scripts in `Set_Paper/scripts/` are numbered and named after what they
produce (e.g. `02_table2_pocket.py` → Table 2). The full mapping from every table and
figure of the submitted paper to the script and output file that produces it is in
[TABLES.md](TABLES.md); some file names keep an earlier SI numbering, so use that mapping
rather than the file names. They read the intermediate
results of the pipeline (`Set_Replicas/results_*`), which are too large for
GitHub and will be archived on Zenodo.

```bash
python Set_Paper/scripts/02_table2_pocket.py
```

### Reference crystals

The holo and apo crystal structures are not stored in the repository; they are
downloaded from the RCSB PDB (mmCIF) into `data/references/{holo,apo}/`.
Files already present are skipped.

```bash
for s in apo holo; do
  python Set_Replicas/scripts/02_fetch_references.py --config Set_Replicas/config/$s.yaml        # holo crystals
  python Set_Replicas/scripts/02_fetch_references.py --config Set_Replicas/config/$s.yaml --apo  # apo crystals
done
```

`Set_Paper/scripts/11_conformational.py` needs both.

## Licence

Code: MIT (`LICENSE`). Derived data: CC BY 4.0 (`LICENSE-DATA`).
