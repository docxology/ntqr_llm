# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
New development versions use calendar dates.

## [Unreleased]

### Fixed

- Grade safety checks evaluate the configured factors, including pair filtering.
- The refresh driver rejects unknown `--only` and `--include` categories before running any scripts.

## [2026.12.29] (planned)

### Changed

- Use calendar versions for the research harness. Preserve the v1.0.0
  [citation](docs/releases/v1.0.0/CITATION.cff), DOI records and renderer metadata.
- Check both the planned version and archived identifiers in the manuscript tests.
  The vendored NTQR library remains at 0.9.

## [1.0.0] - 2026-12-26

### Added

- Docxology public-repository standard surfaces: `docs/`, `docs/manuscript/`,
  `docs/api/`, `docs/guides/`, verification notes, citation metadata, tests/CI
  baseline, and version alignment.
