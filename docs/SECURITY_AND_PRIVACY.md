# Security & Privacy Controls

- **File Validation**: Extension allowlist (`.csv`, `.tsv`, `.xlsx`, `.xls`, `.txt`), 50 MB size ceiling, basename sanitization against path traversal.
- **No `eval()` / Dynamic Code Execution**: Cleaning expressions and transforms use explicit operation dispatch dicts, never `eval()` or `exec()`.
- **SQL Injection Prevention**: All SQLite queries use parameterized `?` placeholders.
- **API Key Isolation**: `GEMINI_API_KEY` is read exclusively server-side (`os.environ`). Zero secrets in frontend bundles.
- **Explicit AI Consent**: External LLM calls raise `PermissionError` unless `user_consented=True`. Raw rows are never forwarded.
- **CORS Allowlist**: Restricted via `DAS_CORS_ORIGINS` (defaults to localhost dev server).
- **Clinical Data Warning**: Do not upload identifiable patient data (names, MRNs, national IDs, exact addresses) without IRB approval and de-identification.
