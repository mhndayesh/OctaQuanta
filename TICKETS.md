# Tickets

Every fix or edit starts here. Open the ticket *before* touching a file.
Lifecycle: OPEN -> FIXING -> CLOSED (resolution + commit ref) or WONT-FIX (reason required).
Never delete a ticket. Only one ticket may be FIXING at a time.

## Open

## Fixing

## Closed

### T-001 — Initial standalone OctaQuanta quantization, GGUF export & rebrand toolkit
- **Status:** CLOSED
- **Opened:** 2026-12-25
- **Area:** `octaquanta/`, `tests/`, `pyproject.toml`, `README.md`
- **Problem:** Extract the ODCE8 quantization, GGUF export, and OctaQuanta metadata rebranding pipeline into a clean, standalone, zero-personal-path Python package paired with `mhndayesh/octaquanta-llama.cpp`.
- **Resolution:** (strictly local commit on `main`; no push) Extracted all 12 core modules into `octaquanta/`, converted cross-module imports to package-relative, removed all hardcoded personal paths (`ram_guard.py`, `convert_qwen4_35b_to_odc_e8.py`, `build_qwen4_35b_all5.py`, `export_odce8_qwen4_gguf.py`, `rebrand_octaquanta_gguf.py`), added proper `argparse` CLIs, `pyproject.toml`, `README.md`, and `tests/test_verify.py`. Verified: `compileall` (`EXIT=0`), `0` personal paths / `0` secrets, and `python -m tests.test_verify` (`EXIT=0`, 13 imports, 4 CLI `--help`, OS 512 MiB RAM cap blocked 1 GiB alloc, `RHT(512)` `max|Q^T Q - I|=5.96e-08`, E8 3-bit `err=0.00e+00 cos=0.98470`, E8 2-bit `err=0.00e+00 cos=0.94381`, GGUF v3 export + rebrand `INT32` tag + exact payload byte parity).
- **Docs to update:** `README.md`, `CHANGES.md`, `TICKETS.md`.
