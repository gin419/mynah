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

GitHub Actions: `.github/workflows/ci.yml` runs pytest on `macos-15`
(arm64) with the same extras the shipped `.pkg` installs
(`--frozen --extra diarize --extra dev`).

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
