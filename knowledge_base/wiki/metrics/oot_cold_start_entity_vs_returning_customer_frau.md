# OOT Cold-Start Entity vs Returning Customer Fraud Comparison

- Compiled UTC: `2026-12-30T11:16:51.692012+00:00`
- Source Question: Compare OOT fraud rate and average ticket size between cold-start entities (uid_card_addr_tx_cnt = 0) and returning entities (uid_card_addr_tx_cnt > 0).
- Business Metric Definition: Cold-start entity cohort defined by uid_card_addr_tx_cnt = 0 in train history.

## Validated Read-Only SQL

```sql
SELECT
    CASE
        WHEN uid_card_addr_tx_cnt = 0 THEN 'cold_start (0 train tx)'
        WHEN uid_card_addr_tx_cnt BETWEEN 1 AND 4 THEN 'warm (1-4 train tx)'
        ELSE 'loyal (5+ train tx)'
    END AS entity_tenure,
    COUNT(*) AS tx_cnt,
    SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
    ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
    ROUND(AVG(TransactionAmt), 2) AS avg_amt_usd,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM oot_tx
GROUP BY 1
ORDER BY fraud_rate DESC
```

## Observed Result Snapshot

```json
[
  {
    "entity_tenure": "cold_start (0 train tx)",
    "tx_cnt": 58442,
    "fraud_cnt": 2572,
    "fraud_rate": 0.04401,
    "avg_amt_usd": 149.31,
    "fraud_usd": 405216.13
  },
  {
    "entity_tenure": "loyal (5+ train tx)",
    "tx_cnt": 16294,
    "fraud_cnt": 319,
    "fraud_rate": 0.01958,
    "avg_amt_usd": 104.72,
    "fraud_usd": 33047.89
  },
  {
    "entity_tenure": "warm (1-4 train tx)",
    "tx_cnt": 13845,
    "fraud_cnt": 192,
    "fraud_rate": 0.01387,
    "avg_amt_usd": 123.96,
    "fraud_usd": 31344.5
  }
]
```
