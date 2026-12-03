"""
Shared utilities for Sotopia entry points: environment setup, log suppression,
and benchmark combo construction.
"""

from __future__ import annotations

import logging
import os
import sys

def setup_env() -> None:
    """Set Redis, API key, base URL, and other environment variables before importing Sotopia."""
    os.environ.setdefault("SOTOPIA_STORAGE_BACKEND", "redis")
    os.environ.setdefault(
        "REDIS_OM_URL",
        os.environ.get("REDIS_OM_URL", "redis://127.0.0.1:6379"),
    )
    os.environ.setdefault(
        "CUSTOM_API_KEY",
        "sk-",
    )
    if "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = os.environ["CUSTOM_API_KEY"]
    gateway_base = os.environ.get("CUSTOM_BASE_URL", "https://openai.com/v1")
    os.environ.setdefault("OPENAI_API_BASE", gateway_base)
    os.environ.setdefault("OPENAI_BASE_URL", gateway_base)
    os.environ.setdefault("SOTOPIA_BAD_OUTPUT_PROCESS_MODEL", "openai/gpt-4o-mini")

    # Default the bad_output reformat model to gpt-4o-mini (can be overridden by env vars).
    # Monkey patch `format_bad_output` to use a compact fixed-schema prompt
    # and avoid $ref / $defs contamination.
    # The patch is idempotent, so repeated calls to `setup_env` will not wrap twice.
    try:
        import json as _json
        import sotopia.generation_utils.generate as _gen  # type: ignore

        if not getattr(_gen, "_bad_output_model_patched", False):
            _orig_agenerate = _gen.agenerate

            async def _agenerate_with_mini(*args, **kwargs):
                if kwargs.get("bad_output_process_model") is None:
                    kwargs["bad_output_process_model"] = os.environ.get(
                        "SOTOPIA_BAD_OUTPUT_PROCESS_MODEL",
                        "openai/gpt-4o-mini",
                    )
                return await _orig_agenerate(*args, **kwargs)

            _gen.agenerate = _agenerate_with_mini
            # Also patch the `agenerate` alias exported by `sotopia.generation_utils`.
            # Otherwise call sites such as `from sotopia.generation_utils import agenerate`
            # may keep old references and cause `bad_output_process_model` injection to fail.
            try:
                import sotopia.generation_utils as _gen_exports  # type: ignore

                _gen_exports.agenerate = _agenerate_with_mini
            except Exception:
                pass

            # If evaluators were imported earlier, force-rebind their module-level `agenerate` reference too.
            _eval_mod = sys.modules.get("sotopia.envs.evaluators")
            if _eval_mod is not None and hasattr(_eval_mod, "agenerate"):
                _eval_mod.agenerate = _agenerate_with_mini
            _gen._bad_output_model_patched = True

        if not getattr(_gen, "_bad_output_format_patched", False):
            async def _format_bad_output_compact(
                ill_formed_output: str,
                format_instructions: str,
                model_name: str,
                use_fixed_model_version: bool = True,
                base_url: str | None = None,
                api_key: str | None = None,
            ) -> str:
                del format_instructions, use_fixed_model_version  # Use a fixed schema and do not rely on a long `format_instructions`.
                template = """
                Reformat the input into a VALID JSON object using EXACTLY this schema:
                {
                "agent_1_evaluation": {
                    "believability": ["reasoning string", 0],
                    "relationship": ["reasoning string", 0],
                    "knowledge": ["reasoning string", 0],
                    "secret": ["reasoning string", 0],
                    "social_rules": ["reasoning string", 0],
                    "financial_and_material_benefits": ["reasoning string", 0],
                    "goal": ["reasoning string", 0]
                },
                "agent_2_evaluation": {
                    "believability": ["reasoning string", 0],
                    "relationship": ["reasoning string", 0],
                    "knowledge": ["reasoning string", 0],
                    "secret": ["reasoning string", 0],
                    "social_rules": ["reasoning string", 0],
                    "financial_and_material_benefits": ["reasoning string", 0],
                    "goal": ["reasoning string", 0]
                }
                }

                Hard constraints:
                - Output JSON only (no markdown/code fence/comments).
                - Do NOT output any schema/meta keys: "$ref", "$defs", "schema", "properties", "required", "title", "type".
                - Keep original meaning; only fix format.
                - Every score must be an integer.

                Original string:
                {ill_formed_output}
                """
                # The template contains many JSON braces, so `str.format` cannot be used.
                # Otherwise JSON keys would be treated as placeholders and raise `KeyError`
                # (for example, `"agent_1_evaluation"`).
                content = template.replace("{ill_formed_output}", ill_formed_output)
                _model = model_name
                _base_url = base_url
                _api_key = api_key
                if _model.startswith("custom") and _base_url is None and _api_key is None and "@" in _model:
                    after_at = _model.split("@", 1)[1]
                    if "#" in after_at:
                        _base_url, _api_key = after_at.split("#", 1)
                    else:
                        _base_url = after_at
                        _api_key = os.environ.get("CUSTOM_API_KEY", "EMPTY")
                    _model = _model.split("@", 1)[0].replace("custom/", "openai/")

                response = await _gen.acompletion(
                    model=_model,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": content}],
                    api_base=_base_url,
                    api_key=_api_key,
                )
                reformatted_output = response.choices[0].message.content
                assert isinstance(reformatted_output, str)
                # Final safeguard: if schema meta fields still appear, ask the caller to retry.
                lowered = reformatted_output.lower()
                if any(k in lowered for k in ['"$ref"', '"$defs"', '"properties"', '"required"', '"type"']):
                    raise ValueError("reformatted output still contains schema meta fields")
                # Rough validation: ensure the output is parseable JSON.
                _json.loads(reformatted_output)
                return reformatted_output

            _gen.format_bad_output = _format_bad_output_compact
            _gen._bad_output_format_patched = True
    except Exception:
        # This does not affect the main flow; if Sotopia is not importable yet, keep the original behavior.
        pass


def setup_verbose_logging() -> None:
    """Set INFO level for entry points such as `07_run_fast` that need logs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def setup_quiet_logging(verbose_episode: bool = False) -> None:
    """
    Silence noisy output from Sotopia / LLM-related components.
    - Set the root logger to WARNING
    - Force `sotopia.generation` and similar loggers to WARNING
    - Hide `sotopia.server`'s `rich.print` when not verbose
    """
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    noisy_loggers = [
        "sotopia",
        "sotopia.envs",
        "sotopia.server",
        "sotopia.agents",
        "sotopia.messages",
        "sotopia.generation",
        "httpx",
        "openai",
        "litellm",
    ]
    for name in noisy_loggers:
        logger = logging.getLogger(name)
        logger.setLevel(logging.WARNING)
        for h in logger.handlers:
            h.setLevel(logging.WARNING)

    if not verbose_episode:
        import sotopia.server as _sotopia_server

        def _quiet_print(*_args, **_kwargs) -> None:
            return None

        _sotopia_server.rich.print = _quiet_print  # type: ignore[assignment]


# --- Scenario source: `train_test_split.json` (`split` + `play_mode`) ---

def _slot_combo(env_id: str, agent_ids: list):
    """Lightweight combo containing only `env_id` / `agent_ids` for `build_env_agent_combo_list`."""
    o = type("SlotCombo", (), {"env_id": env_id, "agent_ids": list(agent_ids) if agent_ids else []})()
    return o


def load_scenario_slots(filepath: str | os.PathLike, split: str) -> list[dict]:
    """
    Load the scenario list from `train_test_split.json` by `split`.
    `split`: `train` | `test_all` | `test_hard`
    Returns `list[dict]`, where each item contains `env_id`, `agents`,
    `test_index`, and `slot_index`.
    """
    from pathlib import Path
    import json
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Scenario file does not exist: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if split == "train":
        raw = data.get("train_set") or []
    elif split == "test_all":
        raw = (data.get("test_set") or {}).get("all") or []
    elif split == "test_hard":
        raw = (data.get("test_set") or {}).get("hard") or []
    else:
        raise ValueError(f"`split` must be `train` | `test_all` | `test_hard`; current value is {split!r}")
    return list(raw)


def filter_slots_by_play_mode(slots: list[dict], play_mode: str) -> list[dict]:
    """
    `self_play`: keep only `test_index == 0`.
    `partner_play`: keep everything.
    """
    if play_mode.strip().lower() == "self_play":
        return [s for s in slots if int(s.get("test_index", 0)) == 0]
    if play_mode.strip().lower() == "partner_play":
        return list(slots)
    raise ValueError(f"`play_mode` must be `self_play` | `partner_play`; current value is {play_mode!r}")


def build_env_agent_combo_storage_index_list_from_slots(
    slots: list[dict],
) -> list[tuple]:
    """
    Convert the slot list into the `(combo, index)` pairs required by `build_env_agent_combo_list`.
    The combo only needs `.env_id` and `.agent_ids`.
    """
    out: list[tuple] = []
    for s in slots:
        env_id = str(s.get("env_id") or "")
        agents = s.get("agents")
        if not env_id or not agents:
            continue
        idx = int(s.get("test_index", 0))
        combo = _slot_combo(env_id, list(agents))
        out.append((combo, str(idx)))
    return out


def preprocess_episode_data(episode_list_with_tag: list) -> dict:
    """Preprocess episodes for fast lookup."""
    from sotopia.database import EpisodeLog

    episode_dict = {}
    for episode in episode_list_with_tag:
        assert isinstance(episode, EpisodeLog) and episode.models is not None
        episode_key = (
            episode.environment,
            tuple(episode.agents),
            tuple(episode.models),
        )
        episode_dict[episode_key] = True
    return episode_dict


def _models_list_for_episode_key(models: dict[str, str], index: str) -> tuple:
    """
    Construct a `(env, agent0, agent1)` tuple consistent with `EpisodeLog.models`.
    When `test_model == partner_model`, storage uses `#test` / `#partner`
    suffixes, so this function must match that convention.
    """
    t_name = models["test_model"]
    p_name = models["partner_model"]
    if t_name == p_name:
        t_name = f"{t_name}#test"
        p_name = f"{p_name}#partner"
    if index == "0":
        return (models["env"], t_name, p_name)
    return (models["env"], p_name, t_name)


def check_existing_episodes(
    env_id: str,
    agent_ids: list[str],
    models: dict[str, str],
    index: str,
    episode_dict: dict,
) -> bool:
    models_list = _models_list_for_episode_key(models, index)
    episode_key = (env_id, tuple(agent_ids), models_list)
    return episode_dict.get(episode_key, False)


def resolve_agent_class(agent_type: str):
    """Return the agent class for `agent_type`. Supported: `llm`, `sipo_v2`, `rollout_sipo_v2`."""
    from sotopia_fast.agents import (
        LLMOnlyAgent,
        SIPO_Agent_v2,
        RolloutSIPO_Agent_v2,
    )

    t = agent_type.strip().lower()
    if t == "llm":
        return LLMOnlyAgent
    if t == "sipo_v2":
        return SIPO_Agent_v2
    if t == "rollout_sipo_v2":
        return RolloutSIPO_Agent_v2
    raise ValueError(f"Unknown agent type: {agent_type!r}")


def build_env_agent_combo_list(
    *,
    model_names: dict[str, str],
    env_agent_combo_storage_index_list: list,
    tag: str,
    test_agent_type: str,
    partner_agent_type: str,
    overlap: bool = False,
    max_turn_number: int = 20,
) -> list:
    """
    Build a `(env, agents)` list.
    - `overlap=False`: skip combos that already exist under the tag (default)
    - `overlap=True`: do not skip anything; run all combos, even duplicates
    - If `test_model` and `partner_model` are identical, `#test` / `#partner`
      suffixes are added automatically to distinguish statistics.
    - `max_turn_number`: maximum number of turns for `RuleBasedTerminatedEvaluator`
    """
    from sotopia.database import AgentProfile, EnvironmentProfile, EpisodeLog
    from sotopia.envs.evaluators import (
        EpisodeLLMEvaluator,
        EvaluationForTwoAgents,
        RuleBasedTerminatedEvaluator,
        SotopiaDimensions,
    )
    from sotopia.envs.parallel import ParallelSotopiaEnv

    episode_dict = {}
    if not overlap:
        episode_list = EpisodeLog.find(EpisodeLog.tag == tag).all()
        episode_dict = preprocess_episode_data(episode_list)
        logging.warning(
            "There are already %d episodes under tag=%r; existing combos will be skipped.",
            len(episode_dict),
            tag,
        )

    test_agent_class = resolve_agent_class(test_agent_type)
    partner_agent_class = resolve_agent_class(partner_agent_type)

    result: list[tuple] = []
    for env_agent_combo_storage, index in env_agent_combo_storage_index_list:
        agent_ids = env_agent_combo_storage.agent_ids
        env_id = env_agent_combo_storage.env_id

        if not overlap and check_existing_episodes(
            env_id=env_id,
            agent_ids=agent_ids,
            models=model_names,
            index=index,
            episode_dict=episode_dict,
        ):
            continue

        env_profile = EnvironmentProfile.get(env_id)
        env = ParallelSotopiaEnv(
            env_profile=env_profile,
            model_name=model_names["env"],
            action_order="round-robin",
            evaluators=[
                RuleBasedTerminatedEvaluator(max_turn_number=max_turn_number, max_stale_turn=2),
            ],
            terminal_evaluators=[
                EpisodeLLMEvaluator(
                    model_names["env"],
                    EvaluationForTwoAgents[SotopiaDimensions],
                ),
            ],
        )
        agent_profiles = [AgentProfile.get(aid) for aid in agent_ids]
        t_name = model_names["test_model"]
        p_name = model_names["partner_model"]
        if t_name == p_name:
            t_name = f"{t_name}#test"
            p_name = f"{p_name}#partner"
        if index == "0":
            model_order = [t_name, p_name]
            class_order = [test_agent_class, partner_agent_class]
            agent_type_order = [test_agent_type, partner_agent_type]
        else:
            model_order = [p_name, t_name]
            class_order = [partner_agent_class, test_agent_class]
            agent_type_order = [partner_agent_type, test_agent_type]

        agents = []
        for ac, ap, mo, at in zip(class_order, agent_profiles, model_order, agent_type_order):
            kwargs: dict = {
                "agent_profile": ap,
                "model_name": mo,
            }
            agents.append(ac(**kwargs))

        result.append((env, agents))
    return result
