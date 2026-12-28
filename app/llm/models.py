from enum import StrEnum

class ModelRole(StrEnum):
    ORCHESTRATOR = "orchestrator"
    SPECIALIST = "specialist"
    DISTILLER = "distiller"
    REVIEWER = "reviewer"