# OOT Risk Exposure by Historical Louvain Community Fraud Tier

- Compiled UTC: `2026-12-30T11:16:52.621251+00:00`
- Source Question: Join oot_tx with graph_feat (split='oot') and bucket by graph_tx_max_community_fraud_rate (<0.04, 0.04-0.08, >=0.08) to measure actual OOT fraud rate and USD exposure.
- Business Metric Definition: Graph Community Risk Tier validates whether train-only Louvain fraud rates generalize to future OOT transactions.

## Validated Read-Only SQL

```sql
SELECT
    CASE
        WHEN g.graph_tx_max_community_fraud_rate >= 0.08 THEN 'high_risk_comm (>=8%)'
        WHEN g.graph_tx_max_community_fraud_rate >= 0.04 THEN 'medium_risk_comm (4%-8%)'
        ELSE 'low_risk_comm (<4%)'
    END AS community_risk_tier,
    COUNT(*) AS tx_cnt,
    SUM(CAST(o.isFraud AS BIGINT)) AS fraud_cnt,
    ROUND(AVG(CAST(o.isFraud AS DOUBLE)), 5) AS actual_oot_fraud_rate,
    ROUND(SUM(CASE WHEN o.isFraud = 1 THEN o.TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM oot_tx o
JOIN graph_feat g ON o.TransactionID = g.TransactionID
WHERE g.split = 'oot'
GROUP BY 1
ORDER BY actual_oot_fraud_rate DESC
```

## Observed Result Snapshot

```json
[
  {
    "community_risk_tier": "high_risk_comm (>=8%)",
    "tx_cnt": 16599,
    "fraud_cnt": 1481,
    "actual_oot_fraud_rate": 0.08922,
    "fraud_usd": 107604.62
  },
  {
    "community_risk_tier": "low_risk_comm (<4%)",
    "tx_cnt": 71982,
    "fraud_cnt": 1602,
    "actual_oot_fraud_rate": 0.02226,
    "fraud_usd": 362003.9
  }
]
```
