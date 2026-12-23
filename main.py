import os
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver

from core.logger import setup_logging
from core.retry import is_transient_error as _is_transient_error, with_retry
from core.security import redact_for_egress
from core.utils import normalize_content

load_dotenv()
setup_logging()


from langchain_core.messages import HumanMessage, AIMessage

def _display(node_name: str, state: dict) -> None:
    messages = state.get("messages") if isinstance(state, dict) else None
    if not messages:
        return
    last = messages[-1] if isinstance(messages, list) else messages
    
    # ข้าม HumanMessage(name="manager") ที่เป็น internal instruction
    if isinstance(last, HumanMessage) and getattr(last, "name", None) == "manager":
        return
        
    content = normalize_content(getattr(last, "content", ""))
    if not content:
        return
        
    if isinstance(last, AIMessage):
        sender = node_name.replace("post_", "").capitalize()
        print(f"\n[{sender}]: {content}")


def _run_turn(graph, inputs: dict, config: dict) -> None:
    for event in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, state in event.items():
            if not isinstance(state, dict) or "messages" not in state:
                continue
            _display(node_name, state)


def main():
    from core.llm_factory import check_llm_preflight
    from core.model_registry import get_model_name

    is_ready, preflight_msg = check_llm_preflight(get_model_name("manager"))
    if not is_ready:
        print(f"ERROR: {preflight_msg}")
        return

    from agents.research_swarm_flow import build_graph
    from api.dependencies import get_single_stock_cap
    from tools.archivist.core import init_vault_structure

    init_vault_structure()

    print("=" * 60)
    print("  Investment Manager AI — Multi-Agent System")
    print("  Pipeline: Research Swarm | Specialists: Archivist, Macro Intel, Equity Intel")
    print("  พิมพ์ 'quit' 'exit' หรือ 'ออก' เพื่อออกจากโปรแกรม")
    print("=" * 60)

    checkpoint_path = os.getenv("CHECKPOINT_DB_PATH", "data/checkpoints.sqlite")
    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)

    with SqliteSaver.from_conn_string(checkpoint_path) as memory:
        graph = build_graph(checkpointer=memory, stock_cap=get_single_stock_cap())
        config = {
            "configurable": {"thread_id": str(uuid.uuid4())},
            "recursion_limit": 40,
            "tags": ["invest-agents", "cli-session"],
            "metadata": {
                "run_type": "chain",
                "session_source": "terminal"
            }
        }

        while True:
            try:
                user_input = input("\nคุณ: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nออกจากโปรแกรม...")
                break

            if not user_input:
                continue

            if user_input.lower() in ("quit", "exit", "q", "ออก"):
                print("ออกจากโปรแกรม...")
                break

            user_input, had_sensitive = redact_for_egress(user_input)
            if had_sensitive:
                print("[Security] ตรวจพบและลบข้อมูล PII/Secrets ก่อนส่งเข้าประมวลผล")

            print("\n[กำลังประมวลผล...]")

            inputs = {"messages": [("user", user_input)]}

            try:
                with_retry(_run_turn, graph, inputs, config)
            except Exception as e:
                if _is_transient_error(e):
                    print(f"\n[System]: ไม่สามารถติดต่อ AI ได้ในขณะนี้ ({type(e).__name__}) โปรดลองพิมพ์คำถามของคุณใหม่อีกครั้ง")
                else:
                    print(f"\nERROR: {e}")


if __name__ == "__main__":
    main()
