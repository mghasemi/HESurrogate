| dataset | model | status | bundle | acc sim | acc clear | acc float | PBS | bit width | compile s | keygen s | ct bytes/row | eval s/row | round trip s/row |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| breast_cancer | LogisticRegression | ok | ok | 0.9790 | 0.9790 | 0.9790 | 0 | 10 | 0.0820 | 0.0030 | 984 | 0.0140 | 0.0258 |
| breast_cancer | DecisionTreeClassifier | ok | ok | 0.9161 | 0.9161 | 0.9161 | 43 | 6 | 0.4760 | 0.5120 | 984 | 0.4750 | 0.5515 |
| breast_cancer | XGBClassifier | ok | ok | 0.9580 | 0.9580 | 0.9580 | 220 | 6 | 0.4940 | 0.5250 | 984 | 0.4445 | 0.5219 |
| breast_cancer | BrevitasQATClassifier | ok | failed | 0.9091 | 0.9301 | 0.9301 | 8 | 9 | 0.1530 | — | — | — | — |
| wine | LogisticRegression | ok | ok | 0.9556 | 0.9556 | 0.9778 | 0 | 9 | 0.0730 | 0.0030 | 576 | 0.0223 | 0.0293 |
| wine | DecisionTreeClassifier | ok | ok | 0.8889 | 0.8889 | 0.8889 | 29 | 6 | 0.4810 | 0.5000 | 576 | 0.4387 | 0.5073 |
| wine | XGBClassifier | ok | ok | 0.9778 | 0.9778 | 0.9778 | 660 | 6 | 0.4540 | 0.5410 | 576 | 0.6150 | 0.6852 |
| wine | BrevitasQATClassifier | ok | failed | 0.9333 | 0.9333 | 0.9333 | 8 | 8 | 0.1480 | — | — | — | — |
| iris | LogisticRegression | ok | ok | 0.9737 | 0.9737 | 0.9737 | 0 | 9 | 0.0670 | 0.0030 | 360 | 0.0324 | 0.0361 |
| iris | DecisionTreeClassifier | ok | ok | 0.9737 | 0.9737 | 0.9737 | 29 | 6 | 0.4700 | 0.4870 | 360 | 0.4437 | 0.5115 |
| iris | XGBClassifier | ok | ok | 1.0000 | 1.0000 | 1.0000 | 660 | 6 | 0.4470 | 0.5400 | 360 | 0.6073 | 0.6782 |
| iris | BrevitasQATClassifier | ok | failed | 0.9474 | 0.9474 | 0.9474 | 8 | 8 | 0.1580 | — | — | — | — |
