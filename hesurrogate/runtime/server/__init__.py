"""Server FHE Runtime (Phase 6.2).

Stateless wrapper around Concrete ML's ``FHEModelServer``. Must never receive
plaintext features: it sees only serialised quantised ciphertexts and evaluation
keys.
"""
