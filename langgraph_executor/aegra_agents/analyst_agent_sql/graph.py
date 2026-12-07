"""Граф без LLM и фоновых задач: загрузка данных → SQL-ответ → END."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from ..analyst_agent.state import AnalystOutput, AnalystState
from .nodes import make_load_data_node, make_sql_answer_node


def need_load(state: AnalystState) -> str:
    """Повторяем загрузку после ошибки, иначе используем данные чекпойнтера."""
    if not state.get("loaded") or state.get("metrics_error"):
        return "load_data"
    return "sql_answer"


def build_graph(checkpointer=None):
    g = StateGraph(AnalystState, output_schema=AnalystOutput)
    g.add_node("load_data", make_load_data_node())
    g.add_node("sql_answer", make_sql_answer_node())
    g.add_conditional_edges(
        START, need_load, {"load_data": "load_data", "sql_answer": "sql_answer"}
    )
    g.add_edge("load_data", "sql_answer")
    g.add_edge("sql_answer", END)
    return g.compile(checkpointer=checkpointer)


graph = build_graph()

__all__ = ["build_graph", "graph"]
