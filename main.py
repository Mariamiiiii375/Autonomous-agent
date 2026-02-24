import uuid
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

load_dotenv()

from AutonomousAgent import compiled_graph

store = InMemoryStore()
checkpointer = MemorySaver()

graph = compiled_graph.compile(
    checkpointer=checkpointer,
    store=store,
    interrupt_before=["human_feedback"]
)

def run_agent():
    print("=" * 60)
    print("Autonomous AI Agent")
    print("Type 'quit' to exit")
    print("=" * 60)

    thread_id = str(uuid.uuid4())
    user_id = "default_user"

    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id
        }
    }

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        if not user_input:
            continue

        initial_state = {
            "messages": [HumanMessage(content=user_input)],
            "user_id": user_id
        }

        print("\nAgent is thinking...")

        try:
            for event in graph.stream(initial_state, config=config, stream_mode="values"):
                pass

            current_state = graph.get_state(config)

            # Handle interrupt (waiting for approval)
            if current_state.next:
                approval = input("\nYour decision: ").strip()

                graph.update_state(
                    config,
                    {"messages": [HumanMessage(content=approval)]}
                )

                for event in graph.stream(None, config=config, stream_mode="values"):
                    pass

            # Print final agent response
            final_state = graph.get_state(config)
            messages = final_state.values.get("messages", [])

            if messages:
                last_msg = messages[-1]
                if hasattr(last_msg, "content") and last_msg.content:
                    print(f"\nAgent: {last_msg.content}")

        except Exception as e:
            print(f"\nError: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    run_agent()