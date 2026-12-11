"""
llm — public LLM interface for agents (Gemini for all generation, no fallback provider)

Agents import ONLY from this package:

    from research_analyst import llm
    text = llm.generate("Explain AI")
    turn = llm.tool_turn(system, history, tools)          # native function calling

    text = llm.judge_generate(messages)                     # LLM judges only: Gemini or Claude (JUDGE_PROVIDER)

Agents must never import from llm.gemini_client, llm.anthropic_client or llm.client directly.
"""
from research_analyst.llm.client import DailyQuotaExceeded, ModelTier, generate, model_for, tool_turn
from research_analyst.llm.judge import judge_generate, judge_info, judge_target
from research_analyst.llm.tools import ToolCall, ToolSpec, ToolTurn, tool_results_turn, user_turn

__all__ = ["generate", "tool_turn", "ModelTier", "DailyQuotaExceeded", "model_for",
           "judge_generate", "judge_target", "judge_info",
           "ToolSpec", "ToolCall", "ToolTurn", "user_turn", "tool_results_turn"]
