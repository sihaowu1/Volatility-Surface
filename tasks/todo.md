# Volatility surface lab

- [x] Review the original AAPL notebook and identify failure cases.
- [x] Set up a locked uv project with reproducible offline quotes and optional live ingestion.
- [x] Validate quotes and recover implied volatilities from bid, ask and mid prices.
- [x] Fit and evaluate expiry smiles, compare against interpolation and check the fitted grid.
- [x] Rotate the holdout through all interior strikes and validate the analytic Jacobian.
- [x] Build an offline interactive report, data exports and a walkthrough notebook.
- [x] Check the assumed forward against matched call and put quotes without training on them.
- [x] Verify the CLI, charts and tests, add CI, and document results and limitations.

## Verification

- 21 tests passed with warnings treated as errors. Ruff checks and the source and wheel builds passed.
- Ran the notebook in a fresh kernel and validated the saved notebook format.
- Generated the synthetic report and replayed a fetched AAPL snapshot. Checked both in Chrome at desktop and phone widths.
- Configured the GitHub Actions workflow. Its hosted execution is pending a push.
