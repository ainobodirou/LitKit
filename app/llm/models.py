from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelType:
    aliases: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: {
        "distiller": ("litkit_distiller", "litkit_distiller_fb"),
        "orchestrator": ("litkit_orcehstrator", "litkit_orcehstrator_fb"),
        "child": ("litkit_specialist", "litkit_specialsit_fb"),
    })
