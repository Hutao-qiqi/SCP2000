# SCP2000 Pull Request Review Style Guide

When reviewing pull requests for **SCP2000**, provide:
1. A concise change summary.
2. Actionable findings ranked strictly by severity: **Critical**, **High**, **Medium**, or **Low**.

## Security & Repository Guardrails
- **Never suggest modifications to `.github/workflows/**`.** Flag any unexpected workflow changes or unescaped `${{ github.event.* }}` interpolation as **Critical**.
- Reject any leaked credentials, machine-specific absolute paths (`/home/...`, `/Users/...`, `C:\...`), or tracked model weights/raw patient data.

## Scientific & Numerical Integrity (*Cell* Standards)
- **Strict `float32` parity**: Flag any `torch.autocast(..., dtype=torch.bfloat16)` or TF32 enablement in inference paths as **Critical**.
- **Zero transductive leakage (`B=1 == B=N`)**: Flag any inference path that centers or rescales unseen test samples using test-batch mean/median/SD by default.
- **No hardcoded manuscript statistics**: Flag hardcoded p-values, AUROCs, HRs, correlation coefficients, or sample sizes `n=` inside plotting or evaluation scripts that should be computed dynamically from Source Data tables.
- **Cross-manifest & figure integrity**: Flag broken `PANELS.tsv` IDs, off-by-one `Path(__file__).resolve().parents[N]` references, or unguarded `np.trapz` calls (incompatible with NumPy 2.x).
- **License boundaries**: Keep source code strictly Apache-2.0 compliant (do not add non-commercial restrictions to software files; CC BY-NC 4.0 applies only to pretrained weights and SCP2000 Atlas data).
