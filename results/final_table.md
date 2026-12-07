| Problem | Method | Seeds | Median | IQR (25-75%) | Seeds < 0.01 |
|---|---|---|---|---|---|
| branin | Random search | 10 | 0.9738 | 0.1123 - 2.479 | 0/10 |
| branin | Ax | 10 | 0.0007439 | 0.000579 - 0.0008403 | 10/10 |
| branin | lenz autopilot (no LLM) | 10 | 0.001237 | 0.0009245 - 0.006744 | 10/10 |
| branin | Agent, minimal prompt | 10 | 0.001472 | 0.0007096 - 0.004264 | 9/10 |
| hartmann6 | Random search | 10 | 1.156 | 0.7992 - 1.687 | 0/10 |
| hartmann6 | Ax | 10 | 0.005884 | 0.003819 - 0.1043 | 6/10 |
| hartmann6 | lenz autopilot (no LLM) | 10 | 0.0006128 | 0.0004216 - 0.1196 | 6/10 |
| hartmann6 | Agent, minimal prompt | 10 | 0.0005815 | 0.0004774 - 0.08962 | 7/10 |
| hartmann6 | Agent, review prompt | 10 | 0.000263 | 0.0001852 - 0.002155 | 8/10 |
| ackley10 | Random search | 10 | 19.25 | 18.68 - 19.55 | - |
| ackley10 | Ax | 10 | 4.492 | 4.148 - 5.087 | - |
| ackley10 | lenz autopilot (no LLM) | 10 | 2.594 | 2.294 - 2.81 | - |
| ackley10 | Agent, review prompt | 10 | 1.724 | 1.425 - 2.355 | - |
