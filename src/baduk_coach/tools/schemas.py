"""OpenAI / Qwen2.5 / Qwen2.5-VL JSON-Schema definitions for all 9 active verification & textbook tools."""

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "analyze_position",
            "description": (
                "Analyze the current Go board position with KataGo + symbolic group analysis. "
                "Returns Black/to-play winrate, score lead, top candidate moves with PVs, "
                "weak/unsettled group list (eyes, liberties, KataGo ownership), tactical alerts (atari, ladders, capturing races), "
                "and 9-region ownership summary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "visits": {"type": "integer", "description": "KataGo search visits (optional, default 100)."},
                    "top_k": {"type": "integer", "description": "Number of candidate moves to return (default 5)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_moves",
            "description": (
                "Counterfactually compare two candidate moves (move_a vs move_b) from the current position. "
                "Verifies move legality, compares score/winrate difference, 9-region territory vs influence trade-offs, "
                "and each move's sharpest opponent continuation PV."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "move_a": {"type": "string", "description": "First move in GTP format (e.g. 'Q5' or 'pass')."},
                    "move_b": {"type": "string", "description": "Second move in GTP format (e.g. 'R4')."},
                    "visits": {"type": "integer", "description": "KataGo search visits per candidate (optional)."},
                },
                "required": ["move_a", "move_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "simulate_sequence",
            "description": (
                "Play out a hypothetical sequence of moves on a cloned board to verify Go rules (captures, ko, superko, suicide), "
                "liberties, atari/ladder creation, and the resulting KataGo winrate/score change."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "moves": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of alternating GTP coordinates starting from current player (e.g. ['Q5', 'R5', 'Q6']).",
                    },
                    "analyze_end": {"type": "boolean", "description": "Whether to evaluate the final position with KataGo (default true)."},
                    "visits": {"type": "integer", "description": "KataGo visits for final position (optional)."},
                },
                "required": ["moves"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_group_vitality",
            "description": (
                "Inspect a specific stone group's eyes, liberties, adjacent enemy liberties, and KataGo ownership. "
                "Runs two counterfactual probes: opponent attacking first vs friendly player defending first, "
                "to determine whether the group is alive, unsettled (make base vs escape), or critical."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "stone": {"type": "string", "description": "GTP coordinate of any stone in the target group (e.g. 'Q16')."},
                    "visits": {"type": "integer", "description": "KataGo visits per counterfactual probe (optional)."},
                },
                "required": ["stone"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "probe_tenuki",
            "description": (
                "Test whether the current position is urgent sente or gote by simulating a pass (tenuki) "
                "and measuring point loss, winrate drop, opponent's sharpest punishment PV, and affected board region."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "visits": {"type": "integer", "description": "KataGo visits (optional)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_local_region",
            "description": (
                "Perform local reading inside a bounded rectangle or sector (e.g. 'K1:T10' or '우하귀') "
                "using KataGo allowMoves for both B and W to prevent empty-corner tenuki."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "bounds": {
                        "type": "string",
                        "description": "GTP rectangle like 'K1:T10' or board region name like '우하귀', 'top_right'.",
                    },
                    "visits": {"type": "integer", "description": "KataGo visits for local search (optional)."},
                    "until_depth": {"type": "integer", "description": "Plies to enforce local allowMoves restriction (default 6)."},
                },
                "required": ["bounds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_board_image",
            "description": (
                "Render the current board (or cropped region) to a PNG image with optional KataGo ownership heatmap, "
                "weak group liberty rings, variation numbers, or A/B markers for visual VLM inspection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "overlay": {
                        "type": "string",
                        "enum": ["none", "ownership", "weak_groups", "variation", "ownership+variation", "all"],
                        "description": "Overlay mode (default 'ownership').",
                    },
                    "region": {
                        "type": "string",
                        "description": "Optional crop region ('K1:T10', '우하귀', 'auto', or omit for full board).",
                    },
                    "variation": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional GTP move list to draw numbered variation stones.",
                    },
                    "markers": {
                        "type": "object",
                        "description": "Optional label->GTP mapping (e.g. {'A': 'Q5', 'B': 'R4'}).",
                    },
                    "crop_padding": {"type": "integer", "description": "Padding lines around crop (default 2)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_textbook_diagrams",
            "description": (
                "Generate a textbook-style multi-diagram comparison set (<1도> 현재 국면 △·A/B → <2도> 실패/대안 변화도 1,2,3 → "
                "<3도> 최선 정답 변화도 1,2,3 → <4도> 상대 다른 응수 변화도) sharing one identical crop window and verified by KataGo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "focus_move": {
                        "type": "string",
                        "description": "Optional suboptimal/candidate move GTP coordinate to contrast in <2도> (e.g. 'N14').",
                    },
                    "compare_move": {
                        "type": "string",
                        "description": "Optional second candidate move GTP coordinate (e.g. 'Q12').",
                    },
                    "region": {
                        "type": "string",
                        "description": "Crop region ('auto', '우상귀', 'K1:T10', etc., default 'auto').",
                    },
                    "max_pv_len": {
                        "type": "integer",
                        "description": "Maximum numbered moves per variation diagram (default 6).",
                    },
                    "visits": {"type": "integer", "description": "Optional KataGo visits per branch."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_textbook_principles",
            "description": (
                "Retrieve relevant Korean Go principles, domain taxonomy, and terminology from the "
                "표준기력체계교과서(상/하) knowledge base tailored to the user question, skill level, and board features."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "User question or Go concept query in Korean."},
                    "domain": {
                        "type": "string",
                        "description": "Optional domain: 전반 지식, 포석, 귀의 접전, 행마, 중반전, 사활, 끝내기.",
                    },
                    "level": {
                        "type": "string",
                        "description": "Optional skill level: 입문, 초급, 중급, 고급, 유단.",
                    },
                    "top_k": {"type": "integer", "description": "Number of principles to return (default 3)."},
                },
                "required": ["query"],
            },
        },
    },
]
