"""Board-Encoder + LLM Multimodal Fusion package."""

from .features import (
    BOARD_FEATURE_CHANNELS,
    CHANNEL_NAMES,
    board_from_dict,
    board_to_dict,
    board_to_spatial_targets,
    board_to_tensor,
)
from .model import (
    HAS_TORCH,
    BoardEncoderConfig,
    format_board_lm_prompt,
)

__all__ = [
    "BOARD_FEATURE_CHANNELS",
    "CHANNEL_NAMES",
    "HAS_TORCH",
    "BoardEncoderConfig",
    "format_board_lm_prompt",
    "board_to_tensor",
    "board_to_spatial_targets",
    "board_to_dict",
    "board_from_dict",
]

if HAS_TORCH:
    from .model import (
        BadukBoardLM,
        BoardToLLMProjector,
        GlobalPoolResBlock,
        GoBoardResNetEncoder,
    )

    __all__.extend(
        [
            "GlobalPoolResBlock",
            "GoBoardResNetEncoder",
            "BoardToLLMProjector",
            "BadukBoardLM",
        ]
    )
