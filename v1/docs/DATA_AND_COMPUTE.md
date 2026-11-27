# Data and compute — what is actually available (checked 27 Nov 2026)

## This machine (the VM this skeleton was written on)

- Python 3.12.3; numpy 1.26.4 and pandas 2.1.4 present.
- **No torch, no scikit-learn, no scipy, no h5py.**
- 4 vCPUs (1.5 shared), 7.7 GB RAM total, ~1.3 GB free at check time,
  131 GB disk free.
- **No GPU** (`nvidia-smi` absent).
- No Kaggle CLI, no `~/.kaggle` credentials.
- Internet works: PyPI and Hugging Face both reachable.

## What that means, honestly

- The numpy-only parts of v1 can run here: label binarisation, the
  NaN-sanitisation logic, split construction, baselines, bootstrap
  CIs. The tests in `tests/` are written so the numpy-only ones run
  here without torch.
- **The real training run cannot run here as-is.** It needs torch
  (CPU wheel installable from PyPI, ~200 MB, untested here) and,
  on 1.5 shared CPUs with ~1.3 GB free RAM, would be slow: v0's
  Transformer took 79 s for 53 epochs on a Kaggle GPU; on CPU here
  expect roughly 10–30× that per seed, plus the feature-extraction
  step (363 s on Kaggle, I/O-bound, needs h5py). Three seeds plus
  ablation would be hours, and RAM is tight for the full feature
  arrays. Do not start the real run here without first installing
  torch CPU + h5py + scikit-learn in a venv and smoke-testing one
  epoch.
- **Recommended run environment: Kaggle GPU notebook (free) or
  Colab T4.** That is where v0 ran, the model is tiny (~3.4M
  parameters, 2,633 training samples), and the whole corrected
  re-run (3 seeds + ablation + SAMSEMO probe) is minutes of GPU plus
  the extraction step. The skeleton is written to run unchanged
  there: paths come from the config, data is fetched by
  `prepare_data.py`, and every run saves its config + metrics JSON.

## Data: can CMU-MOSEI be obtained?

- **Kaggle id 6294994 (the v0 source): not obtainable from here.**
  No Kaggle credentials exist on this machine and no Kaggle CLI is
  installed. Downloading it needs Angelic's Kaggle account/token,
  via the browser or a Kaggle API token — that step belongs to the
  main agent, not to this skeleton.
- **Practical route (verified reachable, 27 Nov 2026): the public
  Hugging Face mirror `reeha-parkar/cmu-mosei-comp-seq`.**
  It holds exactly the `.csd` files v1 needs, under `data/`:
  `CMU_MOSEI_COVAREP.csd` (audio, 74-d), `CMU_MOSEI_Labels.csd`,
  `CMU_MOSEI_OpenFace2.csd` (visual, 713-d, the NB1 stream),
  `CMU_MOSEI_TimestampedWordVectors.csd` (text, GloVe 300-d),
  `CMU_MOSEI_VisualFacet42.csd` (visual, 35-d, the NB2 stream),
  plus phones/words. Licence CC BY-SA 4.0; the mirror notes the
  original download links are down. File sizes were not returned by
  the HF API, so the total download size is unknown until fetched —
  budget for several GB. Provenance to record in the v1 README:
  unofficial mirror of the official CMU computational sequences,
  original data © CMU / original authors, cite Zadeh et al. 2018.
  v1 must NOT present this mirror as the official source.
- **Official route:** CMU Multimodal SDK
  (`CMU-MultiComp-Lab/CMU-MultimodalSDK`) and
  `immortal.multicomp.cs.cmu.edu/raw_datasets/processed_data/` —
  listed as the official source; the mirror's own note says the
  original links are down, so treat the HF mirror as the working
  route and the SDK as the citation.
- **SAMSEMO (secondary, decided 27 Nov 2026):** Interspeech 2024,
  23,086 scenes, ~1,390 speakers, 5 languages, open CC BY-NC-SA
  4.0 at github.com/samsungnlp/samsemo. English subset only for
  v1, zero-shot (train on MOSEI, evaluate on SAMSEMO, no
  retraining or threshold tuning on SAMSEMO). Blocking audits
  before inclusion in reported results: label support,
  feature alignment, grouped split. If it fails them, v1
  publishes on MOSEI alone.
- **MELD (parked):** `declare-lab/MELD` on Hugging Face, public,
  GPL-3.0, ~5,885 downloads. Fetchable without any gate. Later
  optional out-of-domain check only, not run for v1.
- **MIME:** `hhhpkjh/MIME` — the HF API returned no public metadata,
  consistent with it being gated. Not fetchable here. EULA request
  (academic, non-commercial) to be filed in parallel; v1 is never
  gated on approval.

## What to do next (for the main agent)

1. Decide the run environment: Kaggle GPU notebook is the
   recommended default (v0 ran there; free; the notebook already
   expects `/kaggle/input` paths, which `prepare_data.py` replaces
   with config paths).
2. Obtain the data via the HF mirror (or Angelic's Kaggle token for
   id 6294994) and run `scripts/prepare_data.py` — that answers Q1
   (speaker mapping), Q2 (23,453 vs 3,292) and Q3 (exact NaN
   prevalence) before any training starts.
3. Install the pinned requirements (see `requirements.txt`) in the
   run environment and run the numpy-only tests first, then one
   smoke epoch, then the full 3-seed run.

## What actually happened (27 Nov 2026)

- Run environment: Kaggle GPU notebook, T4 x2, Python 3.13.
  `requirements.txt` was re-pinned to the versions that actually
  ran there (torch 2.11.0, numpy 2.1.3, pandas 2.3.3,
  scikit-learn 1.6.1, scipy 1.16.3, h5py 3.14.0) after the
  original pins failed to install on Python 3.13.
- Data: the four `.csd` files only, from the HF mirror above.
  Byte counts match the mirror exactly.
- Q1 answered: speaker IDs are NOT recoverable from these files
  (no speaker field anywhere); the split is video-grouped, not
  speaker-grouped. Q2 answered: aligned intersection 3,292 videos
  (text 3,837 / audio 3,836 / visual 3,837 / labels 3,293); the
  544 dropped ids are videos with features but no Labels entry.
  Q3 answered: text 107,400 NaNs, audio 3,752 infs, visual clean.
- Training: 3 seeds (42, 7, 123), best checkpoint only. Flagship
  test macro-F1 0.6400 ± 0.0141; ablation run on the same
  checkpoints. See `../results/v1_results.md`,
  `../results/ablation.md` and the README. Run notebook (public):
  https://www.kaggle.com/code/nerdyalgorithm/emotiwave-v1-data-prep
