"""Provider adapters: search, fetch and synthesis.

All adapters are reached over plain HTTP (httpx) — no vendor SDKs. Each adapter is
optional: if its key is absent it reports ``available() == False`` and the pipeline
skips it, degrading to the keyless path (arXiv / GitHub / Papers-with-Code / direct
fetch).
"""
