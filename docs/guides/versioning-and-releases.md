# Versioning and releases

The research harness uses `YYYY.MM.DD` with an optional numeric revision for
same-day changes. The planned version is `2026.12.29`. Keep the package,
lockfile, citation, CodeMeta, Zenodo metadata, manuscript configuration and
planned changelog entry aligned. The vendored NTQR library has its own
version, currently 0.9.

After changing manuscript metadata, run
`python scripts/z_generate_manuscript_variables.py` and follow the
[verification guide](../verification.md). Review generated files before
committing. Keep the original release records intact.

## Published study

The [v1.0.0 release notes](../releases/v1.0.0.md) and
[Zenodo record](https://doi.org/10.5281/zenodo.20498700) describe the
published study. Its [concept DOI](https://doi.org/10.5281/zenodo.20498699)
resolves to the latest published version.

The v1.0.0 metadata is preserved in the
[citation](../releases/v1.0.0/CITATION.cff),
[CodeMeta](../releases/v1.0.0/codemeta.json),
[Zenodo metadata](../releases/v1.0.0/zenodo.json),
[manuscript configuration](../releases/v1.0.0/config.yaml),
[generated configuration](../releases/v1.0.0/bridge-config.yaml) and
[render manifest](../releases/v1.0.0/render-manifest.json).

Before release, run all tests and add release notes. Tag only with maintainer
authorization. Preserve published tags and minted DOIs.
