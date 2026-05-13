# Specformer

A foundation model for astrophysical spectra, built on DESI's Early Data Release.

Specformer is a masked-token prediction transformer trained on one thing only:
the light curves of galaxies, stars, and quasars as measured by the Dark Energy
Spectroscopic Instrument (DESI). The goal is a model that genuinely understands
spectra — one that can reconstruct missing portions of a spectrum it has never
seen, and derive how far away an object is purely from the shape of its light.

---

## What is a DESI spectrum?

When DESI observes a galaxy, it spreads the galaxy's light into a spectrum:
intensity measured across 7,081 wavelength channels spanning roughly 3,600 to
9,800 Angstroms. Embedded in that spectrum are fingerprints — emission and
absorption features at wavelengths determined by atomic physics. Hydrogen always
emits at 6,563 Å. Calcium always absorbs at 3,945 Å. These are fixed by nature.

But in an observed spectrum, those features are shifted. The further away a
galaxy is, the faster it is receding due to cosmic expansion, and the more its
light is stretched toward redder wavelengths. This shift is called redshift (z).
Measuring it tells you how far away the object is — and because light takes time
to travel, how far back in time you are looking.

Redshift is the Rosetta Stone of extragalactic astronomy. If a model truly
understands spectra, it should be able to read z directly from the shape of the
light, the same way a human expert would: find the features, measure the shift,
report the distance.

---

## The problem with AION-1

AION-1 (Polymathic AI, 2024) is the most ambitious astrophysics foundation model
published to date. It ingests 39 different data modalities — DESI spectra, Subaru
imaging, per-band magnitudes, and more — and trains a single transformer across
200 million observations. It is a serious piece of work.

But it has a specific flaw in how it handles redshift.

AION-1 appends redshift as a single token alongside 273 spectral tokens and
applies random masking uniformly across all 274 positions. This means the model
sees the redshift value most of the time and only has to predict it occasionally.
Redshift never becomes an organizing principle of what the encoder learns — it
is a peripheral signal. When the authors evaluate redshift prediction, they do
so with a separate lightweight head bolted onto a frozen encoder. The encoder
itself was never trained to care about z.

The result, which the AION-1 paper does not prominently report, is that the
model's internal representations are not structured around redshift. It learned
to do many things adequately. It did not learn to understand spectra deeply.

---

## Evaluation

A model that has genuinely learned something about spectra should generalize
beyond DESI. Specformer is evaluated on a held-out benchmark that includes
spectra from a different instrument entirely. Performing well on out-of-
distribution data — data from hardware the model has never seen — is the
meaningful test of whether the model has learned physics or instrument artifacts.

Two tasks:
- **Redshift prediction**: given an unseen spectrum, predict z
- **Spectrum reconstruction**: given a partially masked spectrum, fill in
  the missing regions

---

## Setup

```bash
pip install -r requirements.txt
```

**Train:**
```bash
python train.py           # full training run
python train.py --debug   # 1000 examples, 2 epochs, no checkpointing
```

Training resumes automatically from the latest checkpoint if one exists.

---

## Data

Specformer trains on DESI Early Data Release spectra accessed via the
[Multimodal Universe](https://github.com/MultimodalUniverse/MultimodalUniverse)
dataset on HuggingFace (`MultimodalUniverse/desi`). Only spectra with no
redshift-fitting failures (ZWARN == 0) are used.

---

*This project is part of PHYS303/CS486 at the University of San Francisco.*