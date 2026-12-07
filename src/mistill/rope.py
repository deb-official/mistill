"""Static YaRN for a model whose native window is shorter than our sequences.

The teacher (Qwen3-14B, 40,960 native) generated every trace under YaRN x4 and is loaded that
way wherever it is teacher-forced (targets, attribution, the online teacher). The Qwen3-4B
student has the same 40,960 window, and a shortlist prompt (up to 36k tokens) plus the
teacher's trace (up to 16,384, the teacher's cap) reaches 52k, so it runs under YaRN x2
(81,920) in training, generation and every teacher-forced metric -- the same static-YaRN
mechanism as the teacher, one factor for the whole run, stated in the paper. SmolLM3-3B
(65,536 native) needs none. A factor <= 1 means "the released checkpoint, no override".
"""
from transformers import AutoConfig


def rope_theta(cfg):
    return getattr(cfg, "rope_theta", None) or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta")


def yarn_config(path, factor):
    """{"rope_parameters": ..., "max_position_embeddings": ...} for transformers >= 5 and for
    vLLM's hf_overrides; {} when factor <= 1."""
    if factor is None or factor <= 1:
        return {}
    cfg = AutoConfig.from_pretrained(path)
    return {"rope_parameters": {"rope_type": "yarn", "factor": float(factor),
                                "original_max_position_embeddings": cfg.max_position_embeddings,
                                "rope_theta": rope_theta(cfg)},
            "max_position_embeddings": int(cfg.max_position_embeddings * factor)}


def max_len(path, factor):
    cfg = AutoConfig.from_pretrained(path)
    return int(cfg.max_position_embeddings * max(float(factor or 1), 1.0))
