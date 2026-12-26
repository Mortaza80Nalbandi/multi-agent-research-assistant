import os

from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()

class WebResearchTool:
    def __init__(self):
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise ValueError("TAVILY_API_KEY is missing")
        self.client = TavilyClient(api_key=api_key)

    def search(self, query: str, max_results: int = 5):
        response = self.client.search(
            query=query,
            search_depth="basic",
            max_results=max_results
        )
        documents = []
        for result in response.get("results", []):
            documents.append({
                "title": result.get("title", ""),
                "url": result.get("url", ""),
                "content": result.get("content", ""),
                "score": result.get("score", 0)
            })
        return documents