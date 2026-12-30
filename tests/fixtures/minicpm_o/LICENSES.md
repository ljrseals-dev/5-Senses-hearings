# Audio fixture licenses and attribution

This corpus metadata is derived from the public `podscripter-project/test-fixtures` Hugging Face dataset, pinned at revision `6e1c1eced6e68bb35b1f1d89c56478229201a2f7`, and reference metadata from `algernon725/podscripter`, pinned at commit `45036fcc6ee2b31e8240b712be92c987b781db0a`.

The upstream aggregate dataset is licensed **CC-BY 4.0** (the most restrictive license among its components). Downstream redistribution requires attribution, a license notice, indication of modifications and no additional legal/technical restrictions. License text: https://creativecommons.org/licenses/by/4.0/legalcode

Each copied `.expected.json` retains its original `source`, `source_url`, `license`, `license_url`, `attribution` and `modifications` fields. These fields are mandatory and are checked by `tests/test_minicpm_o_corpus.py`.

## Upstream sources represented

- **AMI Meeting Corpus** — CC-BY-4.0; J. Carletta et al., “The AMI Meeting Corpus: A pre-announcement”, MLMI 2005. https://groups.inf.ed.ac.uk/ami/corpus/
- **FLEURS** — CC-BY-4.0; A. Conneau et al., “FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech”, 2022. https://huggingface.co/datasets/google/fleurs
- **LibriSpeech** — CC-BY-4.0; V. Panayotov et al., IEEE ICASSP 2015. https://www.openslr.org/12
- **Multilingual LibriSpeech (MLS)** — CC-BY-4.0; V. Pratap et al., Interspeech 2020. https://www.openslr.org/94/

The aggregate upstream notice also lists Common Voice (CC0-1.0), VoxPopuli (CC0-1.0) and VoxConverse (CC-BY-4.0); those sources are not represented by the 26 fixture files copied into this Hearings corpus unless a fixture's own metadata explicitly names them. The per-fixture JSON is authoritative.

## Changes made in this repository

- Copied the 26 machine-readable reference metadata files without altering their reference text or source attribution.
- Moved metadata into `tests/fixtures/minicpm_o/`.
- Added an explicit downloader for the pinned audio dataset and local SHA-256 acquisition records.
- Added deterministic synthetic noise/music/silence stress fixtures. These synthetic files are original generated test signals, not third-party recordings.
- No upstream audio bytes are redistributed in this Git repository.


## Supplemental source not acquired

- **MUSAN** — CC-BY-4.0; S. Snyder, D. Garcia-Romero, D. Povey and S. Khudanpur, “MUSAN: A Music, Speech, and Noise Corpus”, arXiv:1510.08484. https://www.openslr.org/17/
- Status: `NOT_ACQUIRED`. The full archive is approximately 10.3 GiB. No MUSAN audio is included in the current fixture snapshot. It may be added only after selecting individual files, recording their exact source/attribution/modifications and computing SHA-256.
