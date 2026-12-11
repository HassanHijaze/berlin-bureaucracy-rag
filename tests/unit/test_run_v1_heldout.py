"""The v1 answer runner switches config to the v1 setup without touching the file."""

import types

from berlin_rag import config
from data.eval.run_v1_heldout import V1_VECTORS, use_v1_setup


def config_copy():
    # name.isupper() also keeps _SETUP (the underscore is not a letter).
    return types.SimpleNamespace(
        **{name: getattr(config, name) for name in dir(config) if name.isupper()}
    )


def test_use_v1_setup_sets_every_setup_dependent_constant():
    module = config_copy()
    v1 = config.RETRIEVAL_SETUPS["v1"]

    use_v1_setup(module)

    assert module.RETRIEVAL_SETUP == "v1"
    assert module._SETUP is v1
    assert module.EMBED_MODEL == v1["embed_model"] == "text-embedding-3-small"
    assert (module.MAX_CHUNK, module.CHUNK_OVERLAP) == (750, 150)
    assert module.CHUNK_DESCRIPTIONS_FILE == config.CACHE_DIR / v1["descriptions_file"]
    assert module.RERANK_CANDIDATES == 80
    assert module.OFFTOPIC_THRESHOLD == v1["offtopic_threshold"]
    assert module.VECTOR_STORE == "numpy"
    assert module.PROMPT_VERSION == "v1"


def test_use_v1_setup_leaves_the_real_config_alone():
    use_v1_setup(config_copy())

    assert config.RETRIEVAL_SETUP == "v2"
    assert config.RERANK_CANDIDATES == 20


def test_the_v1_vectors_are_cached():
    assert (config.CACHE_DIR / f"vectors_{V1_VECTORS}.npy").exists()
