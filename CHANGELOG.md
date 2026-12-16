# Changelog

All **notable** changes to ARTwarp-py will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [1.0.3] - 2026-12-16

### Changed

- Scrubbed private-corpus names/artefacts from the public tree; kept generic `scripts/` helpers.
- Lab experiment harness moved to private sibling repo `artwarp-py-lab`.

### Added

- CONTRIBUTING.md: branch model (`feature/*` → `dev` → `main`), PR flow, and commit format.
- ORCID for Kai Kerlaff in CITATION.cff.

## [1.0.2] - 2026-10-22

### Added

- Zenodo DOI `10.5281/zenodo.23551892` in README and CITATION.cff for the PyPI release.

### Changed

- Version bumped to 1.0.2 across packaging metadata (`pyproject.toml`, `__init__.py`, CITATION.cff).
- CHANGELOG consolidated prior `1.0.1_*` draft headings into a single `[1.0.1]` entry.

## [1.0.1] - 2026-03

### Added

- Unit tests for DTW, ART, network, and validation.
- Loader tests, MATLAB compatibility tests, and visualization tests.
- GitHub Actions CI: pytest matrix (Python 3.9–3.12), coverage gate (80%), Black, Flake8.
- Documentation: docs → README, INSTALLATION, QUICK_REFERENCE; architecture overview and API reference; docs for environment setup and performance; project summary and test results; simple and visualization examples.
- Visualization guide (plotting documentation).
- README banner and documentation links.
- Humanised inline comments and `@author` in module docstrings.

### Changed

- Linter and formatting polish (Black, isort, Flake8, Mypy).
- README layout and formatting.
- Version set to 1.0.1 across packaging metadata.

## [1.0.0] - 2026-01

### Added

- Initial package layout, pyproject and dependencies for ARTwarp port.
- DTW: similarity matrix and warp with Itakura constraints (Python fallback).
- ART: activate/match/sort/resonance, weight init/update/get_contour.
- ARTwarp network class and fit loop with convergence and sample shuffle.
- Contour/parameter validation and `resample_contours` for temporal-resolution alignment.
- IO: `load_contours`, load .ctr/.csv/.txt, directory auto-detect.
- IO: export results to pkl, reference contours and category assignments to CSV.
- CLI: argparse for train, predict, export, plot with resample options.
- Plotting: training summary, reference contours, convergence and match plots, results report.

---

## Original MATLAB implementation

This is a complete rewrite of ARTwarp, originally developed in MATLAB.
For the original MATLAB implementation history, see:
https://github.com/dolphin-acoustics-vip/artwarp

---

@author: Pedro Gronda Garrigues  
@PedroGGBM (GitHub)
