# SCP2000 Dual-Layer Cloud Automation Setup (`Hutao-qiqi/SCP2000`)

This repository ships a two-layer cloud automation setup designed for post-publication maintenance with strict least-privilege security boundaries.

## Architecture

### Layer 1 — Public-Facing, Read-Only Automation
1. **PR Automated Review**:
   - `.gemini/config.yaml` & `.gemini/styleguide.md`: Configuration for **Gemini Code Assist** (Enterprise via Google Cloud Developer Connect — note that Google sunset the free Consumer GitHub Marketplace app on July 17, 2026). Excludes `.github/workflows/**` by default.
   - `.github/workflows/gemini-pr-review.yml`: Open-source fallback using `google-github-actions/run-gemini-cli@v0.1.22` (`contents: read`, `pull-requests: write`). Automatically reviews same-repo PRs and responds to maintainer `@gemini-cli /review` comments on fork PRs without exposing secrets to untrusted forks.
2. **Read-Only Issue FAQ & Triage (`.github/workflows/issue-triage.yml`)**:
   - Triggered automatically when any external user opens a new Issue.
   - Split into two isolated jobs:
     - `triage` (`contents: read` only, no write token, shell & file-write tools disabled): reads `README.md`, `requirements.txt`, `data/README.md`, `docs/`, and `STAR_METHODS.md` (if present) to answer common setup/weights/normalization questions.
     - `apply-triage` (`issues: write` only, no `GEMINI_API_KEY`): validates labels strictly against `["question", "bug", "documentation", "enhancement"]` and posts the reply.

### Layer 2 — Maintainer-Only Cloud Fix & Auto-PR
- **`.github/workflows/gemini-cli-fix.yml`**:
  - Strictly restricted to repository **`OWNER` / `MEMBER` / `COLLABORATOR`** commenting `@gemini-cli ...` on an Issue.
  - Installs Python 3.11 + repo dependencies, implements the fix on a fresh branch, deterministically blocks any edits under `.github/workflows/**`, runs `py_compile` + `pytest -q tests`, and opens a PR targeting `dev` (or falls back to `main` if `dev` does not exist yet).

---

## 2-Minute Activation Checklist (Repository Owner)

1. **Add `GEMINI_API_KEY` Secret**:
   - Open **Settings → Secrets and variables → Actions → New repository secret**.
   - Name: `GEMINI_API_KEY` (from Google AI Studio).
   - *(Optional)* Add Repository Variable `GEMINI_MODEL` if you want to override the default (`gemini-2.5-flash` for Layer 1, `gemini-2.5-pro` for Layer 2).
2. **Allow GitHub Actions to Open PRs** (required for Layer 2):
   - Open **Settings → Actions → General → Workflow permissions**.
   - Enable **Read and write permissions** (or keep default read + workflow-scoped `permissions:`) AND check **Allow GitHub Actions to create and approve pull requests**.
3. *(Optional)* **Create a `dev` branch** if you want Layer 2 PRs to target `dev` instead of `main`:
   ```bash
   git checkout -b dev
   git push -u origin dev
   ```
4. **Usage from Mobile or Web**:
   - On any confirmed Bug Issue, comment:
     ```text
     @gemini-cli 请修复这个问题，运行 pytest 通过后向 dev 分支提一个 PR
     ```
   - Wait for the 👀 reaction and the resulting PR link, then review & merge.
