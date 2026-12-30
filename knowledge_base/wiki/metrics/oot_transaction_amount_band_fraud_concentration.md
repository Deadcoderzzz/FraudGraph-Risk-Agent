# OOT Transaction Amount Band Fraud Concentration

- Compiled UTC: `2026-12-30T11:16:53.510264+00:00`
- Source Question: Break down OOT fraud rate and fraud USD exposure across amount bands (<$50, $50-$200, $200-$500, >=$500).
- Business Metric Definition: Ticket-size risk stratification for rule threshold calibration.

## Validated Read-Only SQL

```sql
SELECT
    CASE
        WHEN TransactionAmt < 50 THEN '1_micro (<$50)'
        WHEN TransactionAmt < 200 THEN '2_standard ($50-$200)'
        WHEN TransactionAmt < 500 THEN '3_elevated ($200-$500)'
        ELSE '4_high_ticket (>=$500)'
    END AS amt_band,
    COUNT(*) AS tx_cnt,
    SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
    ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
    ROUND(SUM(TransactionAmt), 2) AS total_gmv_usd,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM oot_tx
GROUP BY 1
ORDER BY 1
```

## Observed Result Snapshot

```json
[
  {
    "amt_band": "1_micro (<$50)",
    "tx_cnt": 28330,
    "fraud_cnt": 1208,
    "fraud_rate": 0.04264,
    "total_gmv_usd": 914715.94,
    "fraud_usd": 32406.24
  },
  {
    "amt_band": "2_standard ($50-$200)",
    "tx_cnt": 45600,
    "fraud_cnt": 1265,
    "fraud_rate": 0.02774,
    "total_gmv_usd": 4291064.18,
    "fraud_usd": 122822.29
  },
  {
    "amt_band": "3_elevated ($200-$500)",
    "tx_cnt": 10901,
    "fraud_cnt": 392,
    "fraud_rate": 0.03596,
    "total_gmv_usd": 3081037.71,
    "fraud_usd": 117528.66
  },
  {
    "amt_band": "4_high_ticket (>=$500)",
    "tx_cnt": 3750,
    "fraud_cnt": 218,
    "fraud_rate": 0.05813,
    "total_gmv_usd": 3861936.33,
    "fraud_usd": 196851.33
  }
]
```
