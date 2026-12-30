# IEEE-CIS Fraud Risk Semantic Layer (DuckDB Parquet Views)

## Available Read-Only Views
1. `train_tx` (`data/processed/train.parquet`): First 70% chronological transactions (`TransactionDT` ascending). Used ONLY for training, UID aggregation, OptBinning fit, and graph construction.
2. `val_tx` (`data/processed/val.parquet`): Middle 15% chronological transactions. Used ONLY for early stopping and threshold tuning.
3. `oot_tx` (`data/processed/oot.parquet`): Final 15% out-of-time transactions (88,581 rows). Strict evaluation benchmark.
4. `graph_feat` (`data/processed/graph_features.parquet`): Train-only heterogeneous entity graph features (`TransactionID`, `split`, `graph_card_degree_centrality`, `graph_card_pagerank`, `graph_tx_max_community_fraud_rate`, `graph_tx_max_community_size`).

## Canonical Business Metric Definitions
- **Fraud Rate**: `AVG(CAST(isFraud AS DOUBLE))`
- **Total GMV (USD)**: `SUM(TransactionAmt)`
- **Total Fraud Exposure (USD)**: `SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END)`
- **High-Risk Email Cohort**: `P_emaildomain IN ('protonmail.com', 'mail.com', 'anonymous.com', 'outlook.es')`
- **Cold-Start Entity**: `uid_card_addr_tx_cnt = 0` (entity never seen in historical `train_tx`)
- **High-Risk Graph Community**: `graph_tx_max_community_fraud_rate >= 0.08`

## Strict Governance Rules
- Only read-only `SELECT` / `WITH` queries are allowed.
- Never join future `oot_tx` labels back into `train_tx` statistics.
