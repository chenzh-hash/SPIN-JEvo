# SPIN-JEvo

Code and data resources for **Diversity-Oriented Protein Sequence Discovery with Sparse Functional Feedback: Jump-Initialized Genetic Search Beyond Natural Sequence Neighborhoods**.

SPIN-JEvo combines an ESM-2-based, LoRA-adapted sequence-ranking model with jump-initialized genetic search. This repository provides computational implementations, SI reference records, and configuration records. The model score is used as a task-specific ranking signal, not as a calibrated probability of experimental activity.

## Resources

- **Source code and configuration** — see [src](src/), [scripts](scripts/) and [paper_protocol.json](configs/paper_protocol.json).
- **Study data** — [Download the four GitHub archives](#study-data-archive) or visit [Zhou Laboratory downloads](https://zhouyq-lab.szbl.ac.cn/download/).
- **TadA and CcdA LoRA adapter weights** — [Figshare, DOI: 10.6084/m9.figshare.31101862](https://doi.org/10.6084/m9.figshare.31101862).
- **Tests and analysis scripts** — distributed separately as `SPIN-JEvo_test_scripts.zip`.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── environment.yml
├── configs/
│   └── paper_protocol.json
├── src/
│   ├── train_lora_classifier.py
│   ├── evolve_with_ga.py
│   └── ga_utils.py
├── scripts/
│   ├── train_tada_lora.sh
│   └── evolve_tada_segmasker.sh
├── data/
│   ├── README.md
│   ├── *.zip
│   ├── training/
│   └── reference_seeds/
└── docs/
    └── weights_figshare.json
```

## Installation

Use Python 3.10 or later in a dedicated environment:

```bash
git clone https://github.com/chenzh-hash/SPIN-JEvo.git
cd SPIN-JEvo
python -m pip install -r requirements.txt
```

The base encoder is `facebook/esm2_t33_650M_UR50D` (ESM-2 650M). A compatible local checkpoint can also be supplied. GPU execution requires an appropriate PyTorch/CUDA installation. The search implementation uses NCBI `segmasker` by default; this is a separate dependency.

Dependency files specify software requirements; they are not a complete lockfile of the original computing environment.

## Computational entry points

- `src/train_lora_classifier.py` trains the LoRA-adapted encoder and classification head from a labeled CSV.
- `src/evolve_with_ga.py` performs offline, sequence-ranking-guided genetic search using an adapter directory and an input CSV.
- `src/ga_utils.py` implements the genetic operators.
- `scripts/` contains wrappers for the TadA workflow.

Inspect the available arguments before running:

```bash
python src/train_lora_classifier.py --help
python src/evolve_with_ga.py --help
```

Training CSVs use `Sequence` and `label` columns by default. Synthetic label-0 contrastive sequences are not experimentally confirmed inactive sequences. The positive-only seed files are not complete binary training sets.

The training wrapper requires an external labeled CSV (`TRAIN_CSV`). The search wrapper requires an input CSV (`INPUT_CSV`) and a local adapter directory (`ADAPTER_PATH`). No weights are bundled. See the [model file index](docs/weights_figshare.json) and the Figshare record for model identification.

All sequence and model outputs are intended for offline computational research and evaluation. No experimental procedures are provided.

## Supporting Information

The positive reference records correspond to [TadA, Table S1](data/training/tada_positive_10.csv) and [CcdA, Table S5](data/training/ccda_positive_22.csv). These are reference sets, not complete training inputs for reproducing a particular checkpoint. See [data/README.md](data/README.md) for details.

The original TadA searches used populations of 100 and retained 100 final records per run. Controlled supplementary searches used populations of 10. See [the configuration record](configs/paper_protocol.json) for the distinction.

## Study data archive

The following files are hosted directly in this repository. Each ZIP includes a `SHA256SUMS.txt` file. Archive checksums are in [PACKAGE_MANIFEST.json](PACKAGE_MANIFEST.json).

| Download | Contents |
| --- | --- |
| [Natural references](https://github.com/chenzh-hash/SPIN-JEvo/raw/refs/heads/main/data/natural_references.zip) | Six FASTA files from UniRef100 2021_04 and 2026_03, respectively: TadA (39,214 / 35,964), CcdA C-terminal 36-residue segments (2,655 / 1,985), and full-length CcdA (3,297 / 2,133). |
| [Study sequences](https://github.com/chenzh-hash/SPIN-JEvo/raw/refs/heads/main/data/study_sequences.zip) | Six FASTA files: TadA Round I / II generated populations (997 / 845) and experimentally active variants (23 / 31); CcdA sampled library (3,041) and high-fitness set (65). |
| [Supporting Information tables](https://github.com/chenzh-hash/SPIN-JEvo/raw/refs/heads/main/data/SI_tables.zip) | Tables S1–S8, one CSV per table. |
| [Analysis data](https://github.com/chenzh-hash/SPIN-JEvo/raw/refs/heads/main/data/analysis_ready.zip) | Search trajectories, structural scores, sequence identity, UMAP and t-SNE coordinates, phylogenetic trees and placements (38 files). |

Natural references are derived from [UniProt UniRef](https://www.uniprot.org/uniref/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Full-length CcdA and distinct C-terminal segments are separate reference sets. The analysis archive omits machine-specific file paths and command metadata. It does not include sequencing reads, raw structural models or model weights.

The reconstructed 2021 reference sets are family references from that release, not a verified copy of the exact ESM-2 pretraining corpus. UMAP and t-SNE are descriptive visualizations; sequence-identity statistics provide separate quantitative comparisons.

## Tests and analysis scripts

Extract `SPIN-JEvo_test_scripts.zip` separately. From its `test_scripts/` directory, run the lightweight genetic-operator tests:

```bash
python -m unittest discover -s tests -p test_ga_utils.py -v
```

The archive also contains analysis and plotting implementations. See its README for input and dependency requirements. Some archived scripts retain local filesystem paths and require adaptation to a local installation. Passing software tests does not establish biological predictive accuracy or complete end-to-end reproduction.

## Model weights and citation

**TadA and CcdA LoRA adapter weights:** [Figshare, DOI: 10.6084/m9.figshare.31101862](https://doi.org/10.6084/m9.figshare.31101862).

**Earlier preprint:** Chen, Z.; Tang, J.; Zhang, T.; Zhang, X.; Nie, Q.; Zhan, J.; Zhou, Y. *SPIN-dvEvo: Exploration of vast functional sequence space by directed virtual evolution from a local sequence cluster* (2026). [DOI: 10.65215/LTSpreprints.2026.01.29.000103](https://doi.org/10.65215/LTSpreprints.2026.01.29.000103).

Please cite the relevant study and Figshare record when using these resources. The earlier preprint retains its original title. Base-model weights and third-party components remain subject to their respective licenses and terms.
