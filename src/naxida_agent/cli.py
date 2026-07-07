"""终端 REPL：与 naxida agent 多轮对话。"""

from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory

from . import config
from .graph import build_graph
from .persona import warmup as warmup_persona

EXIT_KEYWORDS = {"exit", "quit", ":q"}


def _ensure_db_dir(db_path: str) -> None:
    parent = Path(db_path).resolve().parent
    parent.mkdir(parents=True, exist_ok=True)


def _has_history(graph, run_config) -> bool:
    snapshot = graph.get_state(run_config)
    msgs = (snapshot.values or {}).get("messages") if snapshot else None
    return bool(msgs)


def run(thread_id: str, db_path: str) -> None:
##确保目录存在   
    _ensure_db_dir(db_path)
    run_config = {"configurable": {"thread_id": thread_id}}
##提示用户
    print(f"[naxida] thread={thread_id} model={config.MODEL_NAME} db={db_path}")
    print("[naxida] 输入 exit / quit / :q 退出。\n")

    session = PromptSession(history=InMemoryHistory())

    # 后台预热 SentenceTransformer 模型；用户敲第一句时基本已就位。
    threading.Thread(
        target=warmup_persona,
        args=(config.PERSONA_DIR, config.EMBEDDING_MODEL),
        daemon=True,
        name="persona-warmup",
    ).start()

    with SqliteSaver.from_conn_string(db_path) as checkpointer:
        graph = build_graph(checkpointer)
        if _has_history(graph, run_config):
            print("[naxida] 已加载历史对话。\n")

        while True:
            try:
                user_input = session.prompt("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input.lower() in EXIT_KEYWORDS:
                break

            result = graph.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                run_config,
            )
            # 找到最后一条带文本内容的 AIMessage（中间可能有 tool_call/tool 节点）
            ai_msg = next(
                (m for m in reversed(result["messages"])
                 if isinstance(m, AIMessage) and m.content),
                result["messages"][-1],
            )
            print(f"ai>  {ai_msg.content}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Naxida agent REPL")
    parser.add_argument(
        "--thread",
        default=os.getenv("NAXIDA_THREAD", "default"),
        help="对话 thread_id（同一个 id 会复用持久化历史）",
    )
    parser.add_argument(
        "--db",
        default=config.DB_PATH,
        help="SQLite checkpointer 文件路径",
    )
    args = parser.parse_args()
    run(args.thread, args.db)


if __name__ == "__main__":
    main()
