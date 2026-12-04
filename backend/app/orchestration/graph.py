"""LangGraph workflow assembly — bounded plan/execute loop for /query and /chat."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.orchestration.agent_loop import (
    execute_internal_node,
    plan_internal_node,
    route_after_execute,
    route_after_plan,
)
from app.orchestration.nodes import search_documents_node
from app.orchestration.state import GraphState
from app.orchestration.tools import OrchestrationTools


def build_graph(tools: OrchestrationTools) -> Any:
    """Build and compile the bounded multi-step document-analysis LangGraph."""
    graph_builder: StateGraph = StateGraph(GraphState)

    async def _initial_retrieve(state: GraphState) -> GraphState:
        return await search_documents_node(state, tools)

    async def _plan(state: GraphState) -> GraphState:
        return await plan_internal_node(state, tools)

    async def _execute(state: GraphState) -> GraphState:
        return await execute_internal_node(state, tools)

    graph_builder.add_node("initial_retrieve", _initial_retrieve)
    graph_builder.add_node("plan_internal", _plan)
    graph_builder.add_node("execute_internal", _execute)

    graph_builder.add_edge(START, "initial_retrieve")
    graph_builder.add_edge("initial_retrieve", "plan_internal")
    graph_builder.add_conditional_edges(
        "plan_internal",
        route_after_plan,
        {
            END: END,
            "execute_internal": "execute_internal",
        },
    )
    graph_builder.add_conditional_edges(
        "execute_internal",
        route_after_execute,
        {
            END: END,
            "plan_internal": "plan_internal",
        },
    )

    return graph_builder.compile()
