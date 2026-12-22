"""Run the full async model/tool loop with offline HTTP responses and a DDGS engine."""

import argparse
import asyncio
import inspect
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from ddgs.ddgs import DDGS
from ddgs.results import TextResult
from langchain.agents import create_agent
from langchain_core.messages import ToolMessage

from deerflow.agents.middlewares.loop_detection_middleware import LoopDetectionMiddleware
from deerflow.community.ddg_search.tools import web_search_tool
from deerflow.config.app_config import AppConfig, pop_current_app_config, push_current_app_config
from deerflow.config.tool_config import ToolConfig
from deerflow.models.openai_response import GuardedChatOpenAI
from deerflow.models.patched_deepseek import PatchedChatDeepSeek


async def run(model_type, scenario, query):
    steps = [None, "day", "week", "month", "year"] if scenario == "range" else ["week"] * (6 if scenario == "grow" else 30)
    exchanges, hits = [], []
    options = {"max_results": 5} if scenario != "grow" else {}
    cfg = ToolConfig(name="web_search", group="web", use="deerflow.community.ddg_search.tools:web_search_tool", **options)
    app = AppConfig(sandbox={"use": "test"}, tools=[cfg])

    def handle(request):
        body = json.loads(request.content)
        assert request.url.host == "offline.invalid" and request.url.path.endswith("chat/completions")
        assert body["tools"][0]["function"]["name"] == "web_search"
        i = len(exchanges)
        exchanges.append(body)
        msg = {"role": "assistant", "content": "Done"}
        if i < len(steps):
            args = {"query": query, "time_range": steps[i], "max_results": i % 6 + 1}
            function = {"name": "web_search", "arguments": json.dumps(args)}
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "type": "function", "function": function}]}
        choice = {"index": 0, "message": msg, "finish_reason": "tool_calls" if i < len(steps) else "stop"}
        return httpx.Response(200, json={"id": f"chat-{i}", "created": 1, "model": "offline", "object": "chat.completion", "choices": [choice]})

    def search(*args, **kwargs):
        hits.append(kwargs.get("timelimit"))
        return [TextResult(title=f"Result {i}", href=f"https://example.com/{i}", body="Weather") for i in range(6)]

    engine = SimpleNamespace(provider="offline", name="offline", search=search)
    endpoint = "api_base" if model_type is PatchedChatDeepSeek else "base_url"
    client = httpx.Client(transport=httpx.MockTransport(handle), trust_env=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), trust_env=False) as async_client:
        model = model_type(model="offline", api_key="offline", max_retries=0, streaming=False, http_client=client, http_async_client=async_client, **{endpoint: "https://offline.invalid/v1"})
        mw = LoopDetectionMiddleware()
        graph = create_agent(model=model, tools=[web_search_tool], middleware=[mw])
        push_current_app_config(app)
        try:
            with patch.object(DDGS, "_get_network_client", return_value=None), patch.object(DDGS, "_get_engines", return_value=[engine]):
                result = await graph.ainvoke(
                    {"messages": [("user", "Check the weather")]},
                    config={"recursion_limit": 95},
                    context={"thread_id": "check", "run_id": "round3"},
                )
        finally:
            pop_current_app_config()
            client.close()
        counts = [json.loads(msg.content)["total_results"] for msg in result["messages"] if isinstance(msg, ToolMessage)]
        reason = mw.consume_stop_reason("round3")
        expected = {
            "fixed": ([5] * 4, ["w"] * 4, "loop_capped"),
            "range": ([5] * 5, [None, "d", "w", "m", "y"], None),
            "grow": (list(range(1, 7)), ["w"] * 6, None),
        }[scenario]
        return {
            "adapter": model_type.__name__,
            "query": query,
            "scenario": scenario,
            "model_requests": len(exchanges),
            "engine_calls": len(hits),
            "result_counts": counts,
            "time_filters": hits,
            "stop_reason": reason,
            "passed": (counts, hits, reason) == expected,
        }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Path(inspect.getfile(LoopDetectionMiddleware)).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source.parent, text=True).strip()
    cases = []
    for model_type in (GuardedChatOpenAI, PatchedChatDeepSeek):
        for query in ("Beijing weather forecast", "北京天气预报"):
            for scenario in ("fixed", "range", "grow"):
                cases.append(await run(model_type, scenario, query))

    report = {"revision": revision, "offline": True, "cases": cases}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    passed = sum(case["passed"] for case in cases)
    print(f"{revision[:9]}: {passed}/{len(cases)} passed")
    if passed != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
