from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv(
        "OPENAI_MODEL",
        "gpt-4o-mini"
    ),
    api_key=os.getenv(
        "OPENAI_API_KEY",
        "your_openai_api_key"
    ),
    temperature=0,
    base_url="https://api.metisai.ir/api/v1/wrapper/metis" #WE ARE USING METIS API
)
# uncomment below code if using official OPENAI Api
# llm = ChatOpenAI(
#     model=os.getenv(
#         "OPENAI_MODEL",
#         "gpt-4o-mini"
#     ),
#     temperature=0
# )
class ResearchPlan(BaseModel):
    queries: list[str] = Field(
        description="Three to four focused research queries"
    )

class AnalysisResult(BaseModel):
    key_findings: list[str] = Field(
        description="Important findings supported by research sources"
    )
    comparison: list[str] = Field(
        description="Comparisons between different aspects of the topic"
    )
    research_gaps: list[str] = Field(
        description="Information that is missing or uncertain"
    )
class VerificationResult(BaseModel):
    supported: bool = Field(
        description="Whether the findings are adequately supported"
    )
    concerns: list[str] = Field(
        description="Claims that lack sufficient supporting evidence"
    )


planner_llm = llm.with_structured_output(ResearchPlan)
def planner_agent(question: str) -> ResearchPlan:
    prompt = f"""
    You are a professional research planning agent.

    Analyze the user's research question and create
    3-4 focused web search queries.

    The queries should:
    - Cover different aspects of the topic.
    - Seek reliable and relevant information.
    - Avoid unnecessary duplication.
    - Include recent developments when relevant.

    Research question:
    {question}
    """

    return planner_llm.invoke(prompt)

analyst_llm = llm.with_structured_output(AnalysisResult)
def analyst_agent(question: str, sources: list) -> AnalysisResult:

    prompt = f"""
    You are a professional research analyst.

    Analyze the evidence collected by the research agent.

    Research question:
    {question}

    Research sources:
    {sources}

    Instructions:
    1. Identify the most important findings.
    2. Compare different aspects of the subject.
    3. Identify research gaps.
    4. Do not invent facts.
    5. Reference sources using their IDs, such as [S1].

    Return structured results.
    """

    return analyst_llm.invoke(prompt)

fact_checker_llm = llm.with_structured_output(
    VerificationResult
)
def fact_checker_agent(
    findings: list,
    sources: list
) -> VerificationResult:

    prompt = f"""
    You are an independent fact-checking agent.

    Your responsibility is to verify the findings
    against the provided research sources.

    Findings:
    {findings}

    Available sources:
    {sources}

    Instructions:
    - Check whether each finding has supporting evidence.
    - Identify unsupported or contradictory claims.
    - Do not assume a claim is true merely because
      it appears in the analysis.
    - Be conservative.

    Return:
    - supported: true only if all major claims have
      sufficient supporting evidence.
    - concerns: list of unsupported or uncertain claims.
    """
    return fact_checker_llm.invoke(prompt)

def report_writer_agent(
    question: str,
    findings: list,
    comparison: list,
    concerns: list,
    sources: list
) -> str:

    prompt = f"""
    You are a professional technical research writer.

    Create a comprehensive research report.

    Research question:
    {question}

    Key findings:
    {findings}

    Comparison:
    {comparison}

    Fact-checking concerns:
    {concerns}

    Research sources:
    {sources}

    Report structure:

    # Research Report

    ## Executive Summary

    ## Introduction

    ## Key Findings

    ## Comparative Analysis

    ## Limitations and Unverified Claims

    ## Conclusion

    ## References

    Important requirements:
    - Use professional language.
    - Cite sources using [S1], [S2], etc.
    - Do not invent statistics or citations.
    - Clearly distinguish verified information
      from uncertainty.
    - Use Markdown formatting.
    """
    response = llm.invoke(prompt)
    return response.content