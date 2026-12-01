# FraudShield AI security audit

**Phase 7, Step 2 · 25 November 2026**

This review covers the local Windows Streamlit application. Severity reflects exposure in the reviewed configuration, which listens on loopback. The audit found **0 Critical**, **0 High**, **5 Medium**, and **4 Low** findings.

## Findings

| ID | Severity | Status | Evidence and action |
| --- | --- | --- | --- |
| SEC-01 | Medium | Fixed | Git ignore rules covered `.env` alone. Added dotenv overrides, Streamlit secrets, key files, private data, row-level results, and temporary files. |
| SEC-02 | Medium | Fixed | Raw exceptions could include local paths or processing details. The browser now shows generic unexpected errors and clear messages for expected input failures. |
| SEC-03 | Medium | Fixed | A non-CSV file triggered a framework exception during rerun. The app checks the CSV suffix before parsing, clears previous results, and displays a retry message. |
| DEP-01 | Medium | Fixed | The old requirement range allowed Streamlit releases affected by a Windows credential exposure advisory. The minimum is now 1.54.0. The installed 1.67.0 was already outside the affected range. [Vendor advisory](https://github.com/streamlit/streamlit/security/advisories/GHSA-7p48-42j8-8846) |
| DEP-02 | Medium | Open | Python 3.13.1 predates fixes for issues including CVE-2025-4517 and CVE-2025-4330. The CSV app does not extract tar archives. Validate a separate environment with a security-patched Python and rerun the tests against the saved model. [CPython 3.13.4 security fixes](https://www.python.org/downloads/release/python-3134/) · [Later 3.13 security release](https://www.python.org/downloads/release/python-31318/) |
| SEC-04 | Low | Fixed | Added a configurable row limit and a fixed 256-column cap. Lowering the row limit invalidates incompatible session results. |
| SEC-05 | Low | Fixed | Broadened spreadsheet formula escaping for leading controls and Unicode formatting while retaining ordinary numeric output. |
| SEC-06 | Low | Fixed | Missing optional icon or style files could interrupt startup. The app now renders without those assets. |
| SEC-07 | Low | Residual | Joblib artifacts and their manifest must come from a trusted local source. The checksum is verified before deserialization and detects mismatches between the two files. |

## Credentials and Git

The redacted scan reviewed **102 readable text files**. The only detected dotenv or Streamlit secret configuration path was `.env.example`. Two interactive chart files triggered heuristic matches. A byte comparison attributed both matches to their bundled Plotly JavaScript, with no matches in the project chart data. The scan found **no confirmed exposed credentials**. Virtual environments, caches, binary files, and archives were outside its coverage.

The workspace has no Git metadata, so tracked files and Git history were unavailable for review. A temporary Git repository verified that **21** example paths were ignored and **5** public paths, including `.env.example`, remained eligible.

## Input, file, and privacy controls

- Single and batch forms require finite numeric features. The CSV parser checks the required header, duplicates, row shape, optional labels, file size, row count, and column count before scoring.
- A batch file is parsed as UTF-8 CSV in memory. Its name is checked as metadata and is never used as a local path. The only web-app model deserialization path uses the fixed local model artifact and verifies its checksum.
- The app listens on `127.0.0.1`. Uploaded values stay in session memory by default. The UI requests anonymized features and the application has no outbound upload integration. The batch network regression passed with non-loopback connections blocked.
- Untrusted identifiers are rendered as table data and escaped in CSV exports. Expected failures omit raw values and file paths. Streamlit can still record internal diagnostics for unexpected exceptions in the local server log.

## Dependencies and verification

`python -m pip check` completed successfully. `pip-audit` was absent, so a comprehensive dependency vulnerability scan was unavailable. The dependency findings above are based on the cited vendor advisories.

| Check | Actual result |
| --- | --- |
| Focused security suite | 11 passed |
| Complete `python -m pytest -v` | 178 passed, 0 failed, 0 skipped |
| Warnings | 4 existing EDA plotting deprecation warnings |
| Streamlit startup and local health route | Passed |
| Protected model and Phase 5 checksums | 23 matched |

The selected cutoff remains `0.3386318023100041`. [Machine-readable audit evidence](security_audit.json)
