# Dataset provenance

Kenneth R. French Data Library, 12 Industry Portfolios daily value-weighted returns. Publisher ZIP: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/12_Industry_Portfolios_daily_CSV.zip. The file identifies its CRSP snapshot in the first header line; the run records SHA-256, complete asset names and data count. We read the first (value-weighted) table, convert percent to decimals, treat -99.99 and -999 as missing, drop incomplete rows, and freeze analysis by date through 2025-12-31. The public archive can be updated, hence check recorded hash. This project does not redistribute the archive, daily source or forecast-level derived series. Aggregate metrics and transformed study charts are included. No implied endorsement from the French Data Library or CRSP.

Synthetic mode generates independent reproducible heavy-tail market factor and industry-specific risk, with elevated volatility in 2008 and 2020. All synthetic results are labelled accordingly; no silent fallback for requested real data.

The MIT licence covers original code, not third-party data. Download directly from the publisher.
