# OOT Top High-Risk Email Domains by Fraud Rate & USD Exposure

- Compiled UTC: `2026-12-30T11:16:50.795444+00:00`
- Source Question: Find top 8 P_emaildomain cohorts in oot_tx with at least 50 transactions, ranked by fraud_rate and total fraud_usd.
- Business Metric Definition: Email Domain Fraud Rate = AVG(isFraud) and Fraud USD Exposure = SUM(CASE WHEN isFraud=1 THEN TransactionAmt ELSE 0 END) for domains with >=50 OOT tx.

## Validated Read-Only SQL

```sql
SELECT
    COALESCE(P_emaildomain, 'MISSING') AS email_domain,
    COUNT(*) AS tx_cnt,
    SUM(CAST(isFraud AS BIGINT)) AS fraud_cnt,
    ROUND(AVG(CAST(isFraud AS DOUBLE)), 5) AS fraud_rate,
    ROUND(SUM(CASE WHEN isFraud = 1 THEN TransactionAmt ELSE 0 END), 2) AS fraud_usd
FROM oot_tx
GROUP BY 1
HAVING COUNT(*) >= 50
ORDER BY fraud_rate DESC, fraud_usd DESC
LIMIT 8
```

## Observed Result Snapshot

```json
[
  {
    "email_domain": "live.com.mx",
    "tx_cnt": 101,
    "fraud_cnt": 18,
    "fraud_rate": 0.17822,
    "fraud_usd": 1388.03
  },
  {
    "email_domain": "mail.com",
    "tx_cnt": 78,
    "fraud_cnt": 10,
    "fraud_rate": 0.12821,
    "fraud_usd": 7410.0
  },
  {
    "email_domain": "outlook.com",
    "tx_cnt": 790,
    "fraud_cnt": 92,
    "fraud_rate": 0.11646,
    "fraud_usd": 6253.14
  },
  {
    "email_domain": "charter.net",
    "tx_cnt": 99,
    "fraud_cnt": 9,
    "fraud_rate": 0.09091,
    "fraud_usd": 8346.0
  },
  {
    "email_domain": "earthlink.net",
    "tx_cnt": 75,
    "fraud_cnt": 5,
    "fraud_rate": 0.06667,
    "fraud_usd": 4770.0
  }
]
```
