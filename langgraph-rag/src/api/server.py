# Majority of the is from class notes and previous HW Assignment implementations

from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from agent.graph import build_graph 

app = FastAPI(title="LangGraph Stateless API", version="0.1.0")


GRAPH = build_graph()


@app.get("/ok")
def ok() -> Dict[str, str]:
    return {"status": "ok"}


async def _invoke_graph(payload: Dict[str, Any]) -> Dict[str, Any]:
    user_input = payload.get("input", payload)
    if not isinstance(user_input, dict):
        raise HTTPException(status_code=400, detail="input must be an object")
    config = payload.get("config")
    if config is None:
        result = await GRAPH.ainvoke(user_input)
    else:
        result = await GRAPH.ainvoke(user_input, config=config)
    return result


@app.post("/invoke")
async def invoke(payload: Dict[str, Any]) -> JSONResponse:
    try:
        result = await _invoke_graph(payload)
        return JSONResponse(content={"ok": True, "result": result})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/mcp/invoke")
async def mcp_invoke(payload: Dict[str, Any]) -> JSONResponse:
    try:
        result = await _invoke_graph(payload)
        return JSONResponse(
            content={
                "ok": True,
                "result": result,
                "final_output": result.get("final_output", ""),
                "tool_output": result.get("tool_result", ""),
                "relevant_papers": result.get("relevant_papers", []),
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))