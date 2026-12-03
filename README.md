# Mapping Sleep Beyond Discrete Stages: reproduction package

Code and derived data for the revised study. This snapshot, dated 3 December 2026, supersedes the October-only workflow for revision analyses. The manuscript uses a continuous spectral coordinate C1, not an independently calibrated physiological unit.

- Repository: [krausspk/MappingSleep-Reproduction](https://github.com/krausspk/MappingSleep-Reproduction)
- Fixed code version: [v1.0.0](https://github.com/krausspk/MappingSleep-Reproduction/tree/v1.0.0)
- Matching data and validation reports: [v1.0.0 release](https://github.com/krausspk/MappingSleep-Reproduction/releases/tag/v1.0.0)
- Authored software: [MIT License](LICENSE); see [licensing and attribution](LICENSE_NOTICE.md) for its scope.

## Download and restore the derived data

The data are a release attachment, separate from the Git history. Clone the fixed version, verify the downloaded archive, then restore its `artifacts/` directory. The following commands are for a POSIX shell; choose a working location with enough storage for the archive, extracted data and replay outputs.

```sh
git clone --branch v1.0.0 --single-branch https://github.com/krausspk/MappingSleep-Reproduction.git
cd MappingSleep-Reproduction
curl --fail --location --output ../MappingSleep_DerivedData_20261203.tar.gz \
  https://github.com/krausspk/MappingSleep-Reproduction/releases/download/v1.0.0/MappingSleep_DerivedData_20261203.tar.gz
printf '%s  %s\n' \
  1c1f83ac943aa24d703f50bc9141d9d51cc4d3a0b762b93e6bdc5ddced61598d \
  ../MappingSleep_DerivedData_20261203.tar.gz | sha256sum --check -
tar -xzf ../MappingSleep_DerivedData_20261203.tar.gz
```

Continue only if the archive checksum passes. On Windows, compare `Get-FileHash -Algorithm SHA256` with the same digest, then extract the archive into the repository directory. The restored layout must include `artifacts/legacy/` and `artifacts/revision_inputs/`.

## Layout

- `legacy_src/`: unchanged source of the original October reproduction package.
- `revision_src/`: exact scientific workers, summary/plot scripts, tests and fixed protocols for revision points 1-9.
- `artifacts/legacy/`: binary/derived inputs and reference outputs of the original package, separated from code.
- `artifacts/revision_inputs/`: derived ICA C1 maps, reference/normalization maps, spectral fits, Hann maps, diagnostics and frozen provenance/confirmation records.
- `artifacts/paper/`: manuscript/figure snapshot and videos 14 and 27. The clean, unhighlighted Supplement is also included as `artifacts/paper/Supplemental/SupMat_clean.pdf` with its matching source.
- `reproduce_revision.py`: isolated, resumable replay. It never writes into the snapshot data or source trees.
- `MANIFEST.json`, `SOURCE_PROVENANCE.json`, and `artifacts/ARRAY_INVENTORY_REVISION.json`: integrity, source-provenance and array-schema inventories.
- `provenance/HANDOFF_MANIFEST_20261203.json`: original handoff manifest, preserved separately from the publication manifest.
- `PUBLICATION_CHANGES.json`: record of publication changes. Scientific source files and the matching derived-data archive retain their original bytes.
- `GITHUB_HANDOFF.md` and `HANDOFF_VALIDATION.json`: historical preparation instructions and validation record; publication links and current licensing are documented here and in `LICENSE_NOTICE.md`.

**No raw EEG/EOG/EMG waveform arrays, recording archives, credentials, private SSH material, reviewer reports or response letters are included.** In particular, `ica.pkl` is excluded because the original internal pickle contains diagnostic voltage excerpts. Derived C1 values, band powers, spectral-fit parameters and spectral feature vectors are included. Subject IDs and stage labels refer to the public ANPHY study.

## Raw data source

Obtain ANPHY-Sleep separately from its original providers: https://doi.org/10.17605/OSF.IO/R26FH (https://osf.io/r26fh/).
Wei et al. (2024), Scientific Data 11, 896, https://doi.org/10.1038/s41597-024-03722-1.
The study used the 28 available archives EPCTL01-29 except EPCTL08. Original archive hashes are retained in the legacy download manifest. Respect the dataset's own access and reuse terms; this package does not redistribute recordings or grant rights to them. Development IDs: 05, 07, 11, 14, 18, 25, 29; confirmation: the other 21.

## Environment

Use an isolated Python 3.9 environment with `requirements.txt`. The original numerical library versions are retained. The Research-PC environment uses Python 3.9.25, the original Windows run Python 3.9.5. The derived-data replay does not require a GPU. Do not update NumPy/SciPy/sklearn/MNE for an exact replay.

```sh
python3.9 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce_revision.py --verify
.venv/bin/python reproduce_revision.py --mode all --output ../MappingSleep_replay_v1.0.0
```

On Windows create the environment with `py -3.9 -m venv .venv` and use `.venv/Scripts/python`. Run one replay at a time; a persistent terminal session is useful for remote work. `--verify` checks the restored package against `MANIFEST.json`; `--mode all` runs both the revision and original derived-data pathways. Use `--mode revision` to run only the revision pathway.

Replay outputs are written outside the package. A successful replay writes `VALIDATION.json` in the output directory, and the original pathway writes `ORIGINAL_NUMERIC_COMPARISON.json`. Consult the reports attached to the versioned release for the checks performed on that release. `HANDOFF_VALIDATION.json` records the earlier handoff test; source presence alone is not evidence that a full raw reprocessing has been repeated.

The revision replay recomputes participant and group summaries, bootstrap intervals, original confirmation statistics, provenance checks, and publication Figures S10-S16 from derived data. Publication Figure S14 uses the final display in `review_point3.py`. Numerical comparisons use tolerances, not PDF byte equality. The original autocorrelation CSV tables are compared numerically at absolute tolerance 1e-12, with exact matching of labels and row structure, rather than requiring identical decimal strings across Windows and Linux.

The raw-free ICA replay omits the private `ica.pkl` hash check and optional component-map QA plots in the summary and finalizer. Numerical summaries, component-score plots, and publication Figures S10/S11 are retained. It retains all C1, quality-mask, checkpoint and diagnostic checks and the public Figures S10/S11. This does not refit ICA or repeat its raw-signal diagnostics. The original source is preserved; the adapter is explicit in the runner. The original protocol readiness check permits Python 3.9 patch releases while checking frozen source hashes and numerical-library versions. Historical absolute Windows source paths are resolved through byte-identical verification copies in `artifacts/frozen_source_checks/`; the sealed protocol files are not changed. The curated portable legacy EDF helper remains separate from those historical verification copies.

For the original raw-free figure workflow, use:

```sh
.venv/bin/python reproduce_revision.py --mode original --output ../MappingSleep_original_replay_v1.0.0
```

`--mode all` performs both derived-data pathways. Figure 1 needs raw voltages and is a reference in raw-free mode. See the legacy README for the original raw pathway and what is and is not regenerated.

## Full raw revision pathway and interruption

```sh
.venv/bin/python reproduce_revision.py --mode raw-revision --raw-dir /separate/ANPHY_archives --output /outside/package/raw_revision
```

This runs the unchanged numerical ICA, reference, baseline and Hann workers sequentially on separately obtained archives, then the summaries. Frozen original C1 maps remain reference inputs for original-method replay and quality masks. To recalculate those maps too, first use the original raw pathway documented in the reconstructed legacy package. Substantial time, disk space and RAM are required. The full 28-night raw pathway has not been rerun for this release. Only modes recorded as passed in the validation report should be described as tested here.

Ctrl+C stops the foreground run; restart the identical command with the same mode/output to reuse finished steps and channel checkpoints. Worker stop-file rules remain in force. If STOP.txt was deliberately created in a workspace worker directory, remove that stop request before resuming. Use a new output directory for a changed package or mode; never run two replays into the same output directory. Generated raw workspaces contain private waveforms and ICA pickles and must never be copied into the GitHub repository or release artifact.

## Versioning and publication snapshot

Use the tagged code version together with its matching release data archive. `artifacts/` is ignored by Git; the data are distributed only as a release attachment. The byte-preserving `.gitattributes` retains scientific-source checksums across operating systems. The October Dropbox package remains a historical original-analysis snapshot; it does not contain these revision controls.

The final paper snapshot cites the existing whole-night videos explicitly: `Video14.mp4` is Supplementary Video 1 (EPCTL14), and `Video27.mp4` is Supplementary Video 2 (EPCTL27). Video descriptions are in Supplementary Section S3. These editorial additions do not change any numerical analysis.
