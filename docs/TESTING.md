# Backend testing (BE mid-tier)

> **Branch:** `feature/test-mid-tier`  
> **Phase:** mid-tier done · **awaiting review** (see app  
> `~/Repo/mynah-app/docs/testing/REVIEW-HANDOFF.md`)  
> **Commit:** not yet — working tree may be dirty

## Local

```bash
uv sync --extra dev
uv run ruff check src tests
uv run pytest -q
# implementer: 131 passed (2026-07-28)
```

## CI (BE-R1-000 / BE-R1-001)

GitHub Actions: `.github/workflows/ci.yml` runs ruff + pytest on `ubuntu-latest`.
No Apple Silicon / MLX GPU required for the default suite.

## R3 smoke (optional)

```bash
scripts/smoke-r3.sh   # exit 2 = skip; not wired into PR CI
```

## Contract fixtures (X-*)

`tests/test_contract_export.py` pins `version_info` / `models_report` shapes.
App-side copies live in `mynah-app/Tests/MynahKitTests/Fixtures/contract/`.
When bumping `BACKEND_API`, update both sides in the same release window.

## New files on this branch (review)

- `.github/workflows/ci.yml`
- `tests/test_paths_and_keygen.py`
- `tests/test_launchd_plist.py`
- `tests/test_control_json.py`
- `tests/test_contract_export.py`
- `scripts/smoke-r3.sh`
- `docs/TESTING.md` (this file)
