"""Public API for Graph EVT Agent."""

__version__ = "0.3.0"

from .config import EVTConfig, GraphConfig, InputConfig
from .evaluation import (
    CaseEvaluation,
    EvaluationCase,
    EvaluationOrchestrator,
    EvaluationReport,
)
from .input import InputInspector, TimeSeriesInput
from .io import load_csv, load_edf, load_timeseries
from .labeling import EpisodeLabeler, EpisodeLabels, LabelingConfig, LabelledEpisode
from .learning import GraphEpisode, GraphLearningConfig, GraphProcessModel
from .models import (
    DFADetection,
    EVTDetection,
    GraphProcessPrediction,
    GraphResult,
    InputProfile,
    OnsetEstimate,
    PipelinePlan,
    PipelineResult,
    RollingDFA,
    SourceRanking,
)
from .onset import (
    DFAOnsetConfig,
    detect_dfa,
    dfa_indicator,
    energy_cusum_onset,
    refine_onset,
    rolling_dfa,
)
from .pipeline import GraphEVTPipeline
from .procedure import ProcedureAgent, ProcedureResult, ProcedureSpec, SpecAdvisor, Step
from .progress import Progress, ProgressEvent
from .temporal import (
    TEMPORAL_FEATURE_NAMES,
    TemporalGraph,
    TemporalGraphConfig,
    build_temporal_graph,
    prune_weighted_graph,
    univariate_graph_episode,
    univariate_temporal_graph,
)
from .tools import Param, Tool, ToolRegistry, default_registry
from .training import (
    ProcessModelTrainer,
    RankingMetrics,
    TrainingReport,
    ranking_metrics,
)

__all__ = [
    "TEMPORAL_FEATURE_NAMES",
    "CaseEvaluation",
    "DFADetection",
    "DFAOnsetConfig",
    "EVTConfig",
    "EVTDetection",
    "EpisodeLabeler",
    "EpisodeLabels",
    "EvaluationCase",
    "EvaluationOrchestrator",
    "EvaluationReport",
    "GraphConfig",
    "GraphEVTPipeline",
    "GraphEpisode",
    "GraphLearningConfig",
    "GraphProcessModel",
    "GraphProcessPrediction",
    "GraphResult",
    "InputConfig",
    "InputInspector",
    "InputProfile",
    "LabelingConfig",
    "LabelledEpisode",
    "OnsetEstimate",
    "Param",
    "PipelinePlan",
    "PipelineResult",
    "ProcedureAgent",
    "ProcedureResult",
    "ProcedureSpec",
    "ProcessModelTrainer",
    "Progress",
    "ProgressEvent",
    "RankingMetrics",
    "RollingDFA",
    "SourceRanking",
    "SpecAdvisor",
    "Step",
    "TemporalGraph",
    "TemporalGraphConfig",
    "TimeSeriesInput",
    "Tool",
    "ToolRegistry",
    "TrainingReport",
    "build_temporal_graph",
    "default_registry",
    "detect_dfa",
    "dfa_indicator",
    "energy_cusum_onset",
    "load_csv",
    "load_edf",
    "load_timeseries",
    "prune_weighted_graph",
    "ranking_metrics",
    "refine_onset",
    "rolling_dfa",
    "univariate_graph_episode",
    "univariate_temporal_graph",
]
