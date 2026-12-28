# Cost

`make tco` computes this page; its defaults are the inputs below.

| Input | Value |
| --- | --- |
| Cloud | $0.30 / $2.50 per 1M input / output tokens: `gemini-3.5-flash-lite` on Vertex AI, December 2026 |
| Machine | MacBook Air M4 24 GB, 5,000 PLN = $1,206 over 4 years (4.1458 PLN per USD, 19 December 2026) |
| Electricity | 0.94 PLN = $0.2275 per kWh, a household tariff with VAT |
| Idle power | 7.98 W, all month |
| Local tokens | $0.0066 per 1M: 23.35 W more under load, 70,575 tokens in 315 s |
| Dialog | 3 turns, an assumption: 8,440 input and 840 output tokens, 64% of them local, from [v1.0's run](../runs/2026-12-28_1218_v1.0/report.md) |
| Volume | 20,000 dialogs a month, an assumption |

| Setup | Fixed, USD/month | Variable, USD/month | Total, USD/month | USD per dialog |
| --- | --- | --- | --- | --- |
| cloud | 0 | 92.64 | 92.64 | 0.0046 |
| local | 26.43 | 1.22 | 27.66 | 0.0014 |
| both | 26.43 | 34.13 | 60.57 | 0.0030 |

- Local costs less than the cloud from 5,783 dialogs a month.
- One Mac is enough: alone it answers a turn in 13 s, so about 90 dialogs an hour.
- The local model saves $65 a month, little next to the work of running it. The reason to run it is that most of the clients' data stays in the bank.

Not counted: people, a spare machine, network, cooling. `--staff-monthly` adds a known sum.
