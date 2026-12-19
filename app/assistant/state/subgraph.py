from langchain.agents import AgentState

from app.assistant.state.orchestrator import PreparedContext

class SubgraphState(AgentState):
    task_context: PreparedContext
    feedback: str | None



## Define nodes 


## Build Subgraph
