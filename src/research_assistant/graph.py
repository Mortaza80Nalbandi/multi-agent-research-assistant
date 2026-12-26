from typing import TypedDict
from langgraph.graph import StateGraph, START, END

from .agents import (
    planner_agent,
    analyst_agent,
    fact_checker_agent,
    report_writer_agent
)
from .tools import WebResearchTool

class ResearchState(TypedDict, total=False):
    question: str
    research_plan: list[str]
    sources: list[dict]
    findings: list[str]
    comparison: list[str]
    research_gaps: list[str]
    verification: dict
    final_report: str

research_tool = WebResearchTool()

def planner_node(state: ResearchState):
    result = planner_agent(
        state["question"]
    )
    return {
        "research_plan": result.queries
    }

def research_node(state: ResearchState):
    all_sources = []
    seen_urls = set()
    for query in state["research_plan"]:
        results = research_tool.search(
            query=query,
            max_results=5
        )
        for result in results:
            url = result["url"]
            if url and url not in seen_urls:
                seen_urls.add(url)
                source_id = f"S{len(all_sources) + 1}"
                all_sources.append({
                    "id": source_id,
                    **result
                })
    return {
        "sources": all_sources
    }

def analysis_node(state: ResearchState):
    result = analyst_agent(
        question=state["question"],
        sources=state["sources"]
    )
    return {
        "findings": result.key_findings,
        "comparison": result.comparison,
        "research_gaps": result.research_gaps
    }

def fact_checker_node(state: ResearchState):
    result = fact_checker_agent(
        findings=state["findings"],
        sources=state["sources"]
    )
    return {
        "verification": result.model_dump()
    }

def report_writer_node(state: ResearchState):
    report = report_writer_agent(
        question=state["question"],
        findings=state["findings"],
        comparison=state["comparison"],
        concerns=state["verification"]["concerns"],
        sources=state["sources"]
    )
    return {
        "final_report": report
    }

def build_research_graph():
    workflow = StateGraph(ResearchState)
    workflow.add_node(
        "planner",
        planner_node
    )
    workflow.add_node(
        "researcher",
        research_node
    )
    workflow.add_node(
        "analyst",
        analysis_node
    )
    workflow.add_node(
        "fact_checker",
        fact_checker_node
    )
    workflow.add_node(
        "report_writer",
        report_writer_node
    )
    workflow.add_edge(
        START,
        "planner"
    )
    workflow.add_edge(
        "planner",
        "researcher"
    )
    workflow.add_edge(
        "researcher",
        "analyst"
    )
    workflow.add_edge(
        "analyst",
        "fact_checker"
    )
    workflow.add_edge(
        "fact_checker",
        "report_writer"
    )
    workflow.add_edge(
        "report_writer",
        END
    )
    return workflow.compile()

research_graph = build_research_graph()
def run_research(question: str):
    result = research_graph.invoke({
        "question": question
    })
    return result