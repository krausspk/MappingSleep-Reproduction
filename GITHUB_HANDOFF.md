# GitHub handoff for Patrick Krauss

1. Review the source and publication snapshot. Choose the code license with the authors before publishing; no new license grant has been assumed. Keep third-party and ANPHY attribution separate. In particular, dataset terms are not replaced by the future code license.
2. Create the intended GitHub repository and add its URL as the remote. The prepared git repository has no remote and no embedded credentials. Review `git status` and `git ls-files` before committing.
3. Commit source, protocols, README, provenance/manifest and runner. `artifacts/` is intentionally ignored and must not enter the normal code history. The byte-preserving `.gitattributes` is important: source checksums are part of the scientific provenance.
4. Provide the separately checksummed derived-data artifact via a suitable repository/archive or release asset. Match it to a tagged code version. The full local snapshot already contains these data so the documented commands can be tested without downloading EEG recordings.
5. Add the actual repository and artifact links to README and the manuscript Data Availability statement once they exist. A stable archived/tagged version (optionally with DOI) will make the article's version unambiguous. Do not claim that a private server directory is a public repository.
6. Run `python reproduce_revision.py --verify` and the derived-data replay after a fresh clone plus restoration of the matching `artifacts/` directory. Preserve the validation report. Do not promise full raw reprocessing unless it has actually been run.

Never publish raw workspaces, `.edf` files, original participant archives, `ica.pkl`, SSH files, authentication information or confidential reviewer reports/response letters. Raw-data instructions point to the original OSF repository.

The author manuscript and original blue Supplement are preserved as reference artifacts; the ready-to-upload clean Supplement is in the separate submission export. Only files intended for publication should be uploaded to the journal.
