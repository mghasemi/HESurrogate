# Multi-client federation — client CLI and `.hepayloads`

This guide documents the **client side** of the federation plan (F0–F6): fetching the
client-only specs, generating keys locally, uploading only the public evaluation key,
encrypting a dataset, and running encrypted inference. The full operator walkthrough
(model cards → aggregation → compile → gates → promote → multi-client serving) is
extended in the federation docs; phase F4 covers the client CLI, the SDK batch helpers
and the `.hepayloads` container.

Boundary in one sentence: **the private key and plaintext features never leave the
client**; only the public evaluation key and serialized ciphertexts cross the wire.

## CLI: `hesurrogate-client`

Installed with the package (`[project.scripts]` in `pyproject.toml`). Every subcommand
wraps `HEModelClient`; nothing encrypts or decrypts in a browser. Authentication uses
`HESURROGATE_API_KEY` in the environment or `--api-key-file FILE`; the key is sent only
as the `X-API-Key` header and is never printed.

```bash
# 1. Download and unpack the client-only archive (client.zip, preprocessor.joblib, manifest.json, README.txt).
hesurrogate-client fetch-specs --api http://localhost:8013 --task toy --ref production \
    --out /tmp/he-client-specs

# 2. Generate the key pair locally (private + evaluation keys). --force regenerates.
hesurrogate-client keygen --specs /tmp/he-client-specs

# 3. Upload ONLY the public evaluation key; record its key_uid binding.
hesurrogate-client upload-key --api http://localhost:8013 --task toy --ref production \
    --specs /tmp/he-client-specs --key-uid-out /tmp/key-uid.json

# 4. Encrypt a CSV dataset into a ciphertext-only .hepayloads archive.
hesurrogate-client encrypt --specs /tmp/he-client-specs --csv rows.csv \
    --out rows.hepayloads

# 5. Encrypt, POST ciphertexts to /predict-fhe, decrypt locally, write a CSV.
hesurrogate-client predict --api http://localhost:8013 --task toy --ref production \
    --specs /tmp/he-client-specs --csv rows.csv --out out.csv \
    --key-uid <uid> --proba

# 6. Local bundle/schema health without touching key material.
hesurrogate-client status --specs /tmp/he-client-specs
```

| Command | What leaves the machine | Output |
| :--- | :--- | :--- |
| `fetch-specs` | a `GET` to `/api/models/{task}/{ref}/client-specs` | unpacked specs directory |
| `keygen` | nothing (local key generation) | key directory + key-set id |
| `upload-key` | `evaluation_keys()` only (`application/octet-stream`) | `key_uid` printed and recorded in `--key-uid-out` |
| `encrypt` | nothing (local) | `.hepayloads` archive |
| `predict` | serialized ciphertexts (+ `key_uid` or inline evaluation keys) | CSV with `prediction` (and `proba_<class>` with `--proba`) |
| `status` | nothing (reads manifest/preprocessor only) | JSON health + schema hash |

`--key-uid` sends a stored key reference; without it the CLI sends inline
`evaluation_keys` as a multipart part. `--chunk-size` controls rows per encrypted
request (default `max_rows`); `--proba` is classifier-only and adds one
`proba_<class>` column per class next to the label. `--force` on `keygen` invalidates
older ciphertexts' decryptability — it is opt-in.

`fetch-specs` refuses unknown archive members (including traversal names such as
`../evil`) and missing `client.zip`/`preprocessor.joblib`/`manifest.json`, and it refuses
to overwrite a non-empty `--out` directory. `upload-key` refuses to run before `keygen`
and never reads or prints the private key. `predict` refuses `--proba` on regressors
before any request is sent. The CLI never prints API keys, private keys or feature
values; it prints only metadata JSON.

## `.hepayloads` container format

A `.hepayloads` file is a ZIP of **ciphertexts plus metadata only**:

| Member | Content |
| :--- | :--- |
| `request.json` | `schema_version` (`"1"`), `schema_sha256`, `key_set_id`, `row_count`, `created_at`, `task_name`, `model_version` |
| `row-000000.bin`, `row-000001.bin`, … | one serialized ciphertext per row, in row order |

There is no plaintext member (no CSV, `.npy`, pickle or preprocessor): the reader
accepts exactly `request.json` + `row-NNNNNN.bin` names and refuses any extra member,
duplicate name, directory entry, encrypted member, empty payload, missing/extra row,
malformed/extra metadata field, or a corrupt/truncated archive (ZIP CRC and
central-directory checks). The declared uncompressed size is capped at 1 GiB.

`schema_sha256` is the SHA-256 of the canonical client schema
(`task`, `classes`, `n_features`, `feature_names`). `HEModelClient.load_hepayloads`
also refuses an archive whose schema hash, task name, model version or key-set id does
not match the loaded client, so payloads cannot be silently decrypted under another
circuit or private key.

## SDK batch helpers

All in `hesurrogate.runtime.client.HEModelClient` (client-side, plaintext in /
ciphertexts out / decrypted locally):

- `encrypt_rows(X) -> list[bytes]` — per-row ciphertexts; inputs larger than `max_rows`
  are processed in chunks of at most `max_rows` rows.
- `predict_batch(X, send, chunk_size=None, proba=False) -> np.ndarray` — encrypt, send
  and decrypt in streamed chunks (default stride `max_rows`; `chunk_size` must not exceed
  it). Returns labels, probabilities (`proba=True`) or regression values.
- `write_hepayloads(X, path, created_at=None) -> dict` — encrypt and write a
  `.hepayloads` archive atomically; returns the recorded metadata plus `path`.
- `load_hepayloads(path) -> list[bytes]` — validate the archive and bind it to this
  client's schema/version/key set.
- `read_hepayloads(path) -> (meta, payloads)` — structural reader with no client
  needed (same allow-list and integrity checks).

## Security and failure notes

- Never upload a secret key: the API accepts only evaluation keys on `/api/keys`.
- Copying a key directory between parties collapses them into one trust domain (any
  holder can decrypt any ciphertext it obtains); independent keys are the default.
- Common refusals: `403` (key owned by another user), `409` (key bound to a different
  model version, or key_uid + inline key both supplied), `413` (request/key too large),
  `415` (JSON body instead of multipart ciphertexts), `422` (impossible request),
  `400` (garbage ciphertext or malformed multipart).
- The server never receives plaintext features; encrypt with the CLI or SDK on the
  client, never in a browser.

See {doc}`../federation-design` §F4 for the implementation decisions and measured test
counts, and {doc}`../api/index` for the module reference
(`hesurrogate.federation.cli`, `hesurrogate.runtime.client`).
