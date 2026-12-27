# G4.3 encrypted federated aggregation — measured snapshot

OpenFHE threshold CKKS, 3 silos, real encrypted execution (no simulation, no DP).

| Measurement | Value |
| :--- | :---: |
| 3-silo DKG key generation | 0.0177 s |
| 3 local HESurrogate logistic fits | 1.0363 s |
| encrypt one 5-parameter vector | 0.00356 s |
| homomorphic weighted aggregation | 0.00961 s |
| 3 decryption shares | 0.03332 s |
| collective decrypt + reconstruct | 0.03619 s |
| plaintext weighted aggregation (reference) | 0.00014 s |
| public context | 351,693 B |
| aggregate ciphertext envelope | 351,798 B |
| max abs coefficient error vs plaintext | 1.801e-05 |
| accuracy (encrypted / plaintext) | 0.9917 / 0.9917 |
| label agreement | 1.0000 |
| tree 3-silo prediction max abs error | 2.930e-05 |
| tree accuracy (encrypted / plaintext) | 0.9000 / 0.9000 |
| tree label agreement | 0.9833 |
| zero DP accuracy degradation | True |
