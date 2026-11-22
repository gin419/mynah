# Backend testing (BE mid-tier)

## Local

```bash
uv sync --frozen --extra diarize --extra dev
uv run --frozen --extra diarize --extra dev pytest -q
```

Apple Silicon required: the dependency set is MLX-only, and the license
inventory test needs the real installed distributions (see the rationale
comments in `.github/workflows/ci.yml`).

## CI (BE-R1-000 / BE-R1-001)

GitHub Actions: `.github/workflows/ci.yml` runs pytest on Sheffield (self-hosted
runner `sheffield-mynah`, label `sheffield`) with the same extras the
shipped `.pkg` installs (`--frozen --extra diarize --extra fire --extra dev`).
It runs on push to `main` (safety net) and on manual dispatch (the pre-merge
gate); branch pushes and PRs do not trigger it.

### When Sheffield is offline (manual fallback)

If a CI run has been queued >30 minutes because Sheffield is offline, re-dispatch
on GitHub-hosted:

```bash
gh workflow run ci.yml --ref <branch> -f runner=github
```

This runs the same job on GitHub's `macos-26` (arm64) image. It spends free
Actions minutes — macOS bills at 10x against the private-repo quota of
2,000 min/month, so one run costs roughly 20–100 of them depending on the
dependency cache — so use it only as a fallback, never by default. The
dispatch shares the branch's concurrency group, so it cancels the stuck queued
Sheffield run. When you report the result, say that the green came from the
hosted runner. Nothing switches over automatically.

## R3 smoke (optional)

```bash
scripts/smoke-r3.sh   # exit 2 = skip; not wired into PR CI
```

## Contract fixtures (X-*)

`tests/test_contract_export.py` pins `version_info` / `models_report` shapes.
App-side copies live in `mynah-app/Tests/MynahKitTests/Fixtures/contract/`.
When bumping `BACKEND_API`, update both sides in the same release window.

## Mid-tier files (BE-R2)

- `tests/test_paths_and_keygen.py`
- `tests/test_launchd_plist.py`
- `tests/test_control_json.py`
- `tests/test_contract_export.py`
- `scripts/smoke-r3.sh`
