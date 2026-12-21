"""Subprocess payload: prove the TFHE-rs radix import is broken on the pinned stack.

Run by ``tests/compiler/test_tfhers_upstream_block.py``. Kept out of the test process on
purpose: the failure mode is a C++ panic that aborts the interpreter, so a test that called
this code in-process would take the whole pytest session with it.
"""

from __future__ import annotations

import json

import concrete_ml_extensions as fhext
import numpy as np
from concrete import fhe
from concrete.fhe import tfhers


def main() -> int:
    crypto = json.loads(fhext.get_crypto_params_radix())
    spec = tfhers.get_type_from_params_dict(crypto, is_signed=False, precision=8)

    @fhe.module()
    class Mini:
        @fhe.function({"x": "encrypted"})
        def inc(x):
            return tfhers.from_native((tfhers.to_native(x) + 1) % 256, spec)

    inputset = [tfhers.TFHERSInteger(spec, np.array([[i]], dtype=np.uint8)) for i in range(4)]
    module = Mini.compile({"inc": inputset})
    print("compiled", flush=True)

    bridge = tfhers.new_bridge(module)
    sk, _pk, lwe_sk = fhext.keygen_radix()
    bridge.keygen_with_initial_keys(input_idx_to_key_buffer={0: lwe_sk})
    print("keys ok", flush=True)

    ciphertext = fhext.encrypt_radix(np.array([[7]], dtype=np.uint8), sk)
    print(f"importing a {len(ciphertext)}-byte radix ciphertext", flush=True)
    bridge.import_value(ciphertext, 0)
    print("IMPORT SUCCEEDED — the upstream block is gone; re-measure before trusting it")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
