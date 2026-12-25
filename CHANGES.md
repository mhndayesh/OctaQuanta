# Changes

Every change lands here as it is made — what, and why. Newest first.

---

- **2026-12-25 (`T-001`):** Initial standalone `OctaQuanta` (`octaquanta 0.1.0`) package created from verified ODCE8 quantization, GGUF v3 streaming export, and metadata rebranding modules, refactored to package-relative imports, stripped of all hardcoded personal paths, and verified with `python -m tests.test_verify` (`EXIT=0`: 13 imports, 4 CLI `--help`, Win32 JobObject RAM cap, `RHT(512)` `5.96e-08`, E8 3-bit `err=0.00e+00 cos=0.98470`, E8 2-bit `err=0.00e+00 cos=0.94381`, GGUF v3 export + rebrand byte parity).
