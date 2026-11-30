"""KataGo Analysis Engine subprocess adapter with AppImage FUSE-less auto-extraction."""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import queue
import site
import stat
import subprocess
import threading
from typing import Any

from baduk_coach.core.board import GoBoard
from baduk_coach.engine.base import AnalysisEngine, EngineAnalysis, MoveInfo


def build_katago_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment with Python nvidia/*/lib and system CUDA paths in LD_LIBRARY_PATH."""
    env = dict(os.environ if base_env is None else base_env)
    if os.name == "nt":
        return env

    lib_dirs: list[str] = []
    site_roots: list[Path] = []
    try:
        site_roots.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            site_roots.append(Path(user_site))
    except Exception:
        pass

    for root in site_roots:
        nvidia_dir = root / "nvidia"
        if nvidia_dir.is_dir():
            for sub in sorted(nvidia_dir.glob("*/lib")):
                if sub.is_dir():
                    lib_dirs.append(str(sub))

    for sys_dir in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        if Path(sys_dir).is_dir():
            lib_dirs.append(sys_dir)

    existing = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
    merged: list[str] = []
    for p in lib_dirs + existing:
        if p not in merged:
            merged.append(p)
    if merged:
        env["LD_LIBRARY_PATH"] = ":".join(merged)
    return env


def _is_appimage(path: Path) -> bool:
    if path.suffix.lower() == ".appimage":
        return True
    try:
        with path.open("rb") as f:
            header = f.read(16)
        # ELF + AppImage type 2 magic ("AI\x02" at byte 8)
        return header[:4] == b"\x7fELF" and header[8:11] == b"AI\x02"
    except OSError:
        return False


def ensure_katago_executable(binary_path: str | Path) -> Path:
    """Resolve KataGo executable, extracting AppImage via --appimage-extract if FUSE is unavailable."""
    path = Path(binary_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"KataGo binary not found: {path}")

    if os.name != "nt":
        mode = path.stat().st_mode
        path.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    if _is_appimage(path) and os.name != "nt":
        # Check if FUSE-less environment or AppImage needs extraction
        extract_parent = path.parent / f"{path.stem}_extracted"
        candidates = [
            extract_parent / "squashfs-root" / "usr" / "bin" / "katago",
            extract_parent / "squashfs-root" / "AppRun",
        ]
        for c in candidates:
            if c.exists():
                return c

        needs_extract = True
        try:
            probe = subprocess.run(
                [str(path), "version"],
                capture_output=True,
                text=True,
                timeout=10,
                env=build_katago_env(),
            )
            if probe.returncode == 0 and "KataGo" in (probe.stdout + probe.stderr):
                needs_extract = False
        except (OSError, subprocess.SubprocessError):
            needs_extract = True

        if needs_extract:
            extract_parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                [str(path), "--appimage-extract"],
                cwd=str(extract_parent),
                capture_output=True,
                text=True,
                timeout=60,
                env=build_katago_env(),
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"AppImage extraction failed ({res.returncode}): {res.stderr or res.stdout}"
                )
            for c in candidates:
                if c.exists():
                    c.chmod(c.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                    return c
            raise FileNotFoundError(f"Extracted AppImage under {extract_parent}, but katago binary missing")

    return path


class KataGoAnalysisEngine(AnalysisEngine):
    """Thread-safe KataGo JSON Analysis Engine client with LRU query cache."""

    def __init__(
        self,
        binary_path: str | Path,
        model_path: str | Path,
        config_path: str | Path,
        default_timeout_sec: float = 60.0,
        cache_capacity: int = 256,
    ) -> None:
        self.binary_path = ensure_katago_executable(binary_path)
        self.model_path = Path(model_path).expanduser().resolve()
        self.config_path = Path(config_path).expanduser().resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"KataGo model not found: {self.model_path}")
        if not self.config_path.exists():
            raise FileNotFoundError(f"KataGo config not found: {self.config_path}")

        self.default_timeout_sec = default_timeout_sec
        self.cache_capacity = cache_capacity
        self._cache: OrderedDict[tuple[Any, ...], EngineAnalysis] = OrderedDict()
        self._lock = threading.Lock()
        self._query_counter = 0
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_lines: list[str] = []
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._start_process()

    def _start_process(self) -> None:
        cmd = [
            str(self.binary_path),
            "analysis",
            "-model",
            str(self.model_path),
            "-config",
            str(self.config_path),
        ]
        self._stderr_lines = []
        self._stdout_queue = queue.Queue()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=build_katago_env(),
        )

        def _drain_stderr(pipe: Any) -> None:
            try:
                for line in pipe:
                    line = line.rstrip()
                    if line:
                        self._stderr_lines.append(line)
                        if len(self._stderr_lines) > 80:
                            self._stderr_lines.pop(0)
            except Exception:
                pass

        def _drain_stdout(pipe: Any, q: queue.Queue[str | None]) -> None:
            try:
                for line in pipe:
                    q.put(line)
            finally:
                q.put(None)

        assert self._proc.stderr is not None and self._proc.stdout is not None
        threading.Thread(target=_drain_stderr, args=(self._proc.stderr,), daemon=True).start()
        threading.Thread(target=_drain_stdout, args=(self._proc.stdout, self._stdout_queue), daemon=True).start()

    def _ensure_alive(self) -> None:
        if self._proc is None or self._proc.poll() is not None:
            self._start_process()

    def analyze(
        self,
        board: GoBoard,
        max_visits: int = 100,
        include_ownership: bool = True,
        include_ownership_stdev: bool = True,
        include_policy: bool = True,
        include_moves_ownership: bool = False,
        allow_moves: list[dict[str, Any]] | None = None,
        avoid_moves: list[dict[str, Any]] | None = None,
        override_settings: dict[str, Any] | None = None,
    ) -> EngineAnalysis:
        cache_key = (
            board.position_hash,
            board.size,
            board.to_play,
            board.ko_point,
            board.komi,
            board.rules,
            int(max_visits),
            bool(include_ownership),
            bool(include_ownership_stdev),
            bool(include_policy),
            bool(include_moves_ownership),
            json.dumps(allow_moves, sort_keys=True) if allow_moves else None,
            json.dumps(avoid_moves, sort_keys=True) if avoid_moves else None,
            json.dumps(override_settings, sort_keys=True) if override_settings else None,
        )

        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]

            self._ensure_alive()
            self._query_counter += 1
            qid = f"q_{self._query_counter}"

            payload = board.to_katago_query_base()
            payload["id"] = qid
            payload["maxVisits"] = int(max_visits)
            payload["includeOwnership"] = bool(include_ownership)
            payload["includeOwnershipStdev"] = bool(include_ownership_stdev)
            payload["includePolicy"] = bool(include_policy)
            payload["includeMovesOwnership"] = bool(include_moves_ownership)
            if allow_moves:
                payload["allowMoves"] = allow_moves
            if avoid_moves:
                payload["avoidMoves"] = avoid_moves
            if override_settings:
                payload["overrideSettings"] = override_settings

            raw_resp = self._send_and_wait(qid, payload)
            parsed = self._parse_response(raw_resp, board.to_play)
            self._cache[cache_key] = parsed
            if len(self._cache) > self.cache_capacity:
                self._cache.popitem(last=False)
            return parsed

    def _send_and_wait(self, qid: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        line_str = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            self._proc.stdin.write(line_str)
            self._proc.stdin.flush()
        except BrokenPipeError:
            self._start_process()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(line_str)
            self._proc.stdin.flush()

        while True:
            try:
                raw_line = self._stdout_queue.get(timeout=self.default_timeout_sec)
            except queue.Empty as exc:
                tail = "\n".join(self._stderr_lines[-10:])
                raise TimeoutError(f"KataGo timed out after {self.default_timeout_sec}s. Stderr:\n{tail}") from exc

            if raw_line is None:
                tail = "\n".join(self._stderr_lines[-15:])
                raise RuntimeError(f"KataGo process exited unexpectedly. Stderr:\n{tail}")

            raw_line = raw_line.strip()
            if not raw_line:
                continue
            data = json.loads(raw_line)
            if "error" in data:
                raise RuntimeError(f"KataGo error for query {data.get('id')}: {data['error']}")
            if data.get("id") == qid and not data.get("isDuringSearch", False):
                return data

    def _parse_response(self, resp: dict[str, Any], expected_player: str) -> EngineAnalysis:
        root = resp.get("rootInfo", {})
        cur_player = root.get("currentPlayer", expected_player)
        move_infos: list[MoveInfo] = []
        for m in resp.get("moveInfos", []):
            move_infos.append(
                MoveInfo(
                    move=m.get("move", "pass"),
                    visits=int(m.get("visits", 0)),
                    winrate_black=float(m.get("winrate", 0.5)),
                    score_lead_black=float(m.get("scoreLead", 0.0)),
                    prior=float(m.get("prior", 0.0)),
                    utility=float(m.get("utility", 0.0)),
                    pv=list(m.get("pv", [])),
                    ownership=m.get("ownership"),
                )
            )
        return EngineAnalysis(
            turn_number=int(resp.get("turnNumber", 0)),
            current_player=cur_player,
            visits=int(root.get("visits", 0)),
            winrate_black=float(root.get("winrate", 0.5)),
            score_lead_black=float(root.get("scoreLead", 0.0)),
            move_infos=move_infos,
            ownership=resp.get("ownership"),
            ownership_stdev=resp.get("ownershipStdev"),
            policy=resp.get("policy"),
            raw_response=resp,
        )

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.close()
                except Exception:
                    pass
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                self._proc = None
