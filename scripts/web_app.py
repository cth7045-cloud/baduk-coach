"""Local interactive Korean web UI for live Baduk-Coach QA and RTX 4090 results inspection."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from _engine_loader import load_engine
from baduk_coach.agent.coach import BadukCoachAgent
from baduk_coach.agent.llm_backends import DeterministicToolPlannerBackend, OpenAICompatibleBackend
from baduk_coach.agent.prompts import build_textbook_system_prompt
from baduk_coach.core.sgf import board_at_move, load_sgf, parse_sgf
from baduk_coach.tools.toolkit import BadukToolkit


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>baduk-coach — 뉴로-심볼릭 바둑 이해 AI & 결과 뷰어</title>
  <style>
    :root {
      --bg: #0f1117;
      --panel: #171a23;
      --panel-2: #1f2430;
      --border: #2c3344;
      --text: #e8ecf4;
      --muted: #98a2b3;
      --accent: #4f8cff;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: "Pretendard", "Malgun Gothic", system-ui, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    header {
      display: flex; align-items: center; justify-content: space-between;
      padding: 14px 24px; background: var(--panel); border-bottom: 1px solid var(--border);
      position: sticky; top: 0; z-index: 20;
    }
    .brand { font-weight: 700; font-size: 18px; display: flex; align-items: center; gap: 10px; }
    .pill {
      font-size: 12px; padding: 3px 9px; border-radius: 999px;
      background: rgba(79,140,255,0.16); color: #9ec0ff; border: 1px solid rgba(79,140,255,0.35);
    }
    .tabs { display: flex; gap: 8px; }
    .tab-btn {
      background: var(--panel-2); color: var(--muted); border: 1px solid var(--border);
      padding: 8px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 14px;
    }
    .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
    main { max-width: 1400px; margin: 0 auto; padding: 20px; }
    .hidden { display: none !important; }

    /* Live QA Layout */
    .qa-grid { display: grid; grid-template-columns: 460px 1fr; gap: 20px; align-items: start; }
    @media (max-width: 1020px) { .qa-grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    }
    .card h3 { margin: 0 0 12px; font-size: 15px; color: #f3f6fc; }
    .board-img-wrap {
      background: #101218; border: 1px solid var(--border); border-radius: 10px;
      padding: 8px; text-align: center; min-height: 360px; display: flex; align-items: center; justify-content: center;
    }
    .board-img-wrap img { max-width: 100%; max-height: 460px; border-radius: 6px; }
    .controls-row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-top: 10px; }
    select, input[type="text"], input[type="password"], textarea {
      background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
      border-radius: 8px; padding: 8px 10px; font-size: 13px;
    }
    input[type="range"] { flex: 1; accent-color: var(--accent); }
    button.btn {
      background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
      padding: 8px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
    }
    button.btn:hover { border-color: var(--accent); }
    button.btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    button.btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .meta-box {
      margin-top: 10px; padding: 10px 12px; border-radius: 8px;
      background: var(--panel-2); font-size: 13px; color: var(--muted);
    }
    .meta-box strong { color: var(--text); }

    /* Chat area */
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
    .chip {
      font-size: 12px; padding: 6px 10px; border-radius: 999px; background: var(--panel-2);
      border: 1px solid var(--border); color: #c7d4eb; cursor: pointer; text-align: left;
    }
    .chip:hover { border-color: var(--accent); color: #fff; }
    .chat-log {
      height: 470px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px;
      padding: 12px; background: #11141c; border: 1px solid var(--border); border-radius: 10px;
    }
    .msg { padding: 12px 14px; border-radius: 10px; font-size: 14px; white-space: pre-wrap; }
    .msg.user { background: #22304a; align-self: flex-end; max-width: 85%; }
    .msg.assistant { background: var(--panel-2); border: 1px solid var(--border); align-self: stretch; }
    .msg-badges { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; align-items: center; }
    .badge-pass { background: rgba(34,197,94,0.16); color: #86efac; border: 1px solid rgba(34,197,94,0.4); padding: 2px 8px; border-radius: 6px; font-size: 12px; font-weight: 700; }
    .badge-fail { background: rgba(239,68,68,0.18); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); padding: 2px 8px; border-radius: 6px; font-size: 12px; font-weight: 700; }
    .badge-tool { background: rgba(79,140,255,0.14); color: #a5c4ff; border: 1px solid rgba(79,140,255,0.3); padding: 2px 8px; border-radius: 6px; font-size: 11px; }
    .badge-principle { background: rgba(102,158,204,0.18); color: #bae6fd; border: 1px solid rgba(102,158,204,0.45); padding: 2px 8px; border-radius: 6px; font-size: 11px; font-weight: 600; }
    .dia-pill { display: inline-block; background: #669ecc; color: #fff; font-weight: 700; font-size: 12px; padding: 1px 7px; border-radius: 5px; margin: 0 2px; vertical-align: baseline; }
    .textbook-diagrams {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px;
      margin: 12px 0; padding: 10px; background: #141822; border: 1px solid var(--border); border-radius: 10px;
    }
    .dia-card {
      background: #ffffff; color: #1f2937; border-radius: 8px; padding: 8px;
      display: flex; flex-direction: column; align-items: center; gap: 6px; border: 1px solid #cbd5e1;
    }
    .dia-card img { width: 100%; height: auto; border-radius: 4px; cursor: zoom-in; }
    .dia-card-meta { font-size: 12px; font-weight: 700; color: #1e3a5f; text-align: center; line-height: 1.3; }
    .dia-card-seq { font-size: 11px; color: #475569; text-align: center; word-break: break-word; }
    .principle-cards { display: flex; flex-direction: column; gap: 6px; margin: 8px 0; }
    .principle-card {
      background: rgba(102,158,204,0.1); border-left: 3px solid #669ecc; border-radius: 6px;
      padding: 8px 10px; font-size: 12px; color: #dbeafe;
    }
    details.tool-trace { margin-top: 8px; font-size: 12px; color: var(--muted); }
    details.tool-trace pre {
      background: #0b0d12; padding: 10px; border-radius: 8px; overflow-x: auto; max-height: 240px; color: #cbd5e1;
    }
    .inline-renders { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
    .inline-renders img { max-height: 210px; border-radius: 6px; border: 1px solid var(--border); cursor: zoom-in; }
    .composer { display: flex; gap: 8px; margin-top: 12px; }
    .composer input { flex: 1; padding: 10px 12px; font-size: 14px; }

    /* Results Viewer */
    .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 18px; }
    .stat-card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .stat-label { font-size: 12px; color: var(--muted); }
    .stat-val { font-size: 22px; font-weight: 700; margin-top: 4px; }
    .stat-sub { font-size: 12px; color: #9ec0ff; margin-top: 4px; }
    .eval-item {
      display: grid; grid-template-columns: 1fr 300px; gap: 16px;
      background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-bottom: 14px;
    }
    @media (max-width: 900px) { .eval-item { grid-template-columns: 1fr; } }
    .eval-item img { width: 100%; border-radius: 8px; border: 1px solid var(--border); }
    pre.sample-box {
      background: #0b0d12; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
      overflow-x: auto; max-height: 360px; font-size: 12px; color: #d5dfef; white-space: pre-wrap;
    }
    .modal-backdrop {
      position: fixed; inset: 0; background: rgba(0,0,0,0.65); display: flex; align-items: center; justify-content: center; z-index: 50;
    }
    .modal { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; width: min(640px, 92vw); }
    .modal textarea { width: 100%; height: 180px; margin: 10px 0; font-family: monospace; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span>⚫⚪ baduk-coach</span>
      <span class="pill" id="engine-pill">KataGo 연결 중...</span>
    </div>
    <div class="tabs">
      <button class="tab-btn active" id="tab-live-btn" onclick="switchTab('live')">실제 바둑 코치 사용 (Live QA)</button>
      <button class="tab-btn" id="tab-res-btn" onclick="switchTab('results')">RTX 4090 학습 결과물 뷰어</button>
    </div>
  </header>

  <main>
    <!-- TAB 1: LIVE QA -->
    <section id="tab-live">
      <div class="qa-grid">
        <div class="card">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <h3 style="margin:0;">현재 국면 & KataGo 오버레이</h3>
            <button class="btn" onclick="openSgfModal()">SGF 붙여넣기</button>
          </div>
          <div class="board-img-wrap">
            <img id="board-img" alt="바둑판 렌더링" />
          </div>
          <div class="controls-row">
            <span style="font-size:13px; min-width:72px;">수순: <strong id="move-label">34</strong>/<span id="max-move-label">36</span></span>
            <input type="range" id="move-slider" min="0" max="36" value="34" onchange="onMoveChange(this.value)" />
          </div>
          <div class="controls-row">
            <label style="font-size:12px; color:var(--muted);">오버레이:</label>
            <select id="overlay-select" onchange="refreshBoard()">
              <option value="ownership" selected>Ownership 히트맵</option>
              <option value="weak_groups">미생마 + 활로</option>
              <option value="all">전체(Ownership+미생마)</option>
              <option value="none">원본 판면</option>
            </select>
            <select id="region-select" onchange="refreshBoard()">
              <option value="">전체 바둑판 (19x19)</option>
              <option value="auto">최근 착수 자동 크롭</option>
              <option value="우상귀">우상귀</option>
              <option value="우하귀">우하귀</option>
              <option value="좌상귀">좌상귀</option>
              <option value="좌하귀">좌하귀</option>
            </select>
          </div>
          <div class="meta-box" id="board-meta">국면 로딩 중...</div>
        </div>

        <div class="card">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
            <h3 style="margin:0;">표준기력체계교과서식 질문 & 코칭 (9개 능동 검증 도구)</h3>
            <div style="display:flex; gap:6px; flex-wrap:wrap; align-items:center;">
              <select id="skill-level-select" title="대상 학습자 기력">
                <option value="입문">입문 (30~23급)</option>
                <option value="초급">초급 (22~16급)</option>
                <option value="중급" selected>중급 (15~7급)</option>
                <option value="고급">고급 (6~1급)</option>
                <option value="유단">유단 (1~6단)</option>
              </select>
              <select id="backend-select" onchange="toggleApiInputs()">
                <option value="planner" selected>로컬 KataGo + 교과서 9도구</option>
                <option value="openai">OpenAI / vLLM (Vast.ai Qwen) + 9도구</option>
              </select>
              <button class="btn" onclick="resetChat()">대화 초기화</button>
            </div>
          </div>

          <div id="api-config-box" class="controls-row hidden" style="margin-bottom:10px; padding:8px; background:var(--panel-2); border-radius:8px;">
            <input type="text" id="api-base-url" value="http://localhost:8000/v1" placeholder="http://localhost:8000/v1" style="flex:1;" />
            <input type="text" id="api-model" value="Qwen/Qwen2.5-14B-Instruct" placeholder="Qwen/Qwen2.5-14B-Instruct" style="width:190px;" />
            <input type="password" id="api-key" placeholder="API Key (vLLM이면 비워도 됨)" style="width:170px;" />
          </div>

          <div class="chips">
            <button class="chip" onclick="sendPreset(this.innerText)">여기서 Q12 대신 N14로 두면 실리와 세력 차이가 어떻게 되나요? (&lt;1도&gt;~&lt;4도&gt; 비교)</button>
            <button class="chip" onclick="sendPreset(this.innerText)">우변 R11 백 돌 그룹 지금 미생인가요? 근거 확보와 탈출 중 무엇이 정수인가요?</button>
            <button class="chip" onclick="sendPreset(this.innerText)">만약 흑이 Q12 두고 백이 O13으로 받으면 모양과 단수·활로 변화가 어떻게 되나요?</button>
            <button class="chip" onclick="sendPreset(this.innerText)">여기서 흑이 손 빼고 다른 곳(테누키)에 두면 백이 어디로 응징하고 몇 집 손해인가요?</button>
            <button class="chip" onclick="sendPreset(this.innerText)">우상귀(M12:T19) 국지 수읽기에서 흑의 최선 수순과 나쁜 수를 비교해 주세요.</button>
          </div>

          <div class="chat-log" id="chat-log">
            <div class="msg assistant">국면이 준비되었습니다. 기력을 선택하고 질문을 입력하면 <strong>표준기력체계교과서</strong>처럼 <strong>&lt;1도&gt; 현재 국면 → &lt;2도&gt; 실패·대안 → &lt;3도&gt; 최선 정답(→ &lt;4도&gt; 분기)</strong> 비교 도면과 바둑 원리로 설명해 드립니다.</div>
          </div>

          <div class="composer">
            <input type="text" id="question-input" placeholder="예: Q12 대신 N14 두면 어때? / 이 돌 지금 미생이야?" onkeydown="if(event.key==='Enter') askQuestion()" />
            <button class="btn primary" id="send-btn" onclick="askQuestion()">질문하기</button>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: RTX 4090 RESULTS VIEWER -->
    <section id="tab-results" class="hidden">
      <div class="stats-grid" id="results-stats"></div>
      <div class="card" style="margin-bottom:18px;">
        <h3>RTX 4090 학습 완료 LoRA + KataGo b28 라이브 추론 평가 (`live_lora_eval.json`)</h3>
        <div id="live-eval-list"></div>
      </div>
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
          <h3 style="margin:0;">구축된 학습 데이터셋 샘플 검사 (`outputs/vast_4090_run/data/generated/`)</h3>
          <div style="display:flex; gap:6px;">
            <button class="btn" onclick="showSample('sgf_corpus')">sgf_corpus.jsonl</button>
            <button class="btn" onclick="showSample('sft_trajectories')">sft_trajectories.jsonl</button>
            <button class="btn" onclick="showSample('dpo_pairs')">dpo_pairs.jsonl</button>
            <button class="btn" onclick="showSample('grpo_prompts')">grpo_prompts.jsonl</button>
          </div>
        </div>
        <pre class="sample-box" id="dataset-sample-box">데이터셋 버튼을 선택하세요.</pre>
      </div>
    </section>
  </main>

  <div class="modal-backdrop hidden" id="sgf-modal">
    <div class="modal">
      <h3>SGF 기보 붙여넣기</h3>
      <textarea id="sgf-textarea" placeholder="(;GM[1]FF[4]SZ[19]KM[6.5]..."></textarea>
      <div style="display:flex; justify-content:flex-end; gap:8px;">
        <button class="btn" onclick="closeSgfModal()">취소</button>
        <button class="btn primary" onclick="submitSgf()">불러오기</button>
      </div>
    </div>
  </div>

  <div class="modal-backdrop hidden" id="zoom-modal" onclick="closeZoomModal()">
    <div class="modal" style="width:min(760px, 95vw); text-align:center;" onclick="event.stopPropagation()">
      <h3 id="zoom-title" style="margin-bottom:10px;">도면 크게 보기</h3>
      <img id="zoom-img" style="max-width:100%; max-height:76vh; border-radius:8px; background:#fff;" />
      <div style="margin-top:10px;"><button class="btn" onclick="closeZoomModal()">닫기</button></div>
    </div>
  </div>

  <script>
    let resultsData = null;

    function switchTab(tab) {
      document.getElementById('tab-live').classList.toggle('hidden', tab !== 'live');
      document.getElementById('tab-results').classList.toggle('hidden', tab !== 'results');
      document.getElementById('tab-live-btn').classList.toggle('active', tab === 'live');
      document.getElementById('tab-res-btn').classList.toggle('active', tab === 'results');
      if (tab === 'results' && !resultsData) loadResults();
    }

    function toggleApiInputs() {
      const v = document.getElementById('backend-select').value;
      document.getElementById('api-config-box').classList.toggle('hidden', v !== 'openai');
    }

    async function api(url, method='GET', body=null) {
      const opts = { method, headers: { 'Content-Type': 'application/json' } };
      if (body !== null) opts.body = JSON.stringify(body);
      const res = await fetch(url, opts);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Request failed');
      return data;
    }

    function applyState(st) {
      document.getElementById('engine-pill').innerText = st.engine_label;
      document.getElementById('board-img').src = st.board_image_url + '?t=' + Date.now();
      const slider = document.getElementById('move-slider');
      slider.max = st.max_moves;
      slider.value = st.move_number;
      document.getElementById('move-label').innerText = st.move_number;
      document.getElementById('max-move-label').innerText = st.max_moves;
      const toPlayKo = st.to_play === 'B' ? '흑(Black) 차례' : '백(White) 차례';
      const lastStr = st.last_move ? `${st.last_move[0]} ${st.last_move[1]}` : '초기 국면';
      const cmt = st.comment ? `<br/><strong>기보 해설:</strong> ${escapeHtml(st.comment)}` : '';
      document.getElementById('board-meta').innerHTML =
        `<strong>${toPlayKo}</strong> | 직전 착수: <strong>${lastStr}</strong> | 덤: ${st.komi} | 규칙: ${st.rules}${cmt}`;
    }

    function escapeHtml(s) {
      return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    }

    async function refreshBoard() {
      const overlay = document.getElementById('overlay-select').value;
      const region = document.getElementById('region-select').value || null;
      const move = parseInt(document.getElementById('move-slider').value, 10);
      const st = await api('/api/move', 'POST', { move_number: move, overlay, region });
      applyState(st);
    }

    async function onMoveChange(val) {
      document.getElementById('move-label').innerText = val;
      await refreshBoard();
    }

    function openZoomModal(src, title) {
      document.getElementById('zoom-img').src = src;
      document.getElementById('zoom-title').innerText = title || '도면 크게 보기';
      document.getElementById('zoom-modal').classList.remove('hidden');
    }
    function closeZoomModal() {
      document.getElementById('zoom-modal').classList.add('hidden');
    }

    function formatTextbookAnswer(txt) {
      let safe = escapeHtml(txt);
      safe = safe.replace(/&lt;(\d+도)&gt;/g, '<span class="dia-pill">&lt;$1&gt;</span>');
      return safe;
    }

    function appendMessage(role, content, meta=null) {
      const log = document.getElementById('chat-log');
      const div = document.createElement('div');
      div.className = 'msg ' + role;
      if (role === 'user') {
        div.innerText = content;
      } else {
        let html = '';
        if (meta) {
          const v = meta.verification || {};
          const vBadge = v.passed
            ? `<span class="badge-pass">Verifier PASSED (${Number(v.total_score).toFixed(2)})</span>`
            : `<span class="badge-fail">Verifier FAILED (${Number(v.total_score).toFixed(2)})</span>`;
          const pBadges = (meta.textbook_principles || [])
            .slice(0, 2)
            .map(p => `<span class="badge-principle">📘 ${escapeHtml(p.title)} (${escapeHtml(p.domain)} · ${escapeHtml(p.level)})</span>`)
            .join('');
          const tools = (meta.tool_calls || []).map(t => `<span class="badge-tool">${escapeHtml(t.name)}</span>`).join('');
          html += `<div class="msg-badges">${vBadge}${pBadges}${tools}</div>`;
        }
        if (meta && meta.diagrams && meta.diagrams.length) {
          const ts = Date.now();
          const cards = meta.diagrams.map(d => {
            const seqTxt = (d.sequence && d.sequence.length) ? d.sequence.join(' → ') : (d.title_ko || '');
            const url = `${d.image_url}?t=${ts}`;
            const titleFull = `${d.label} ${d.title_ko || ''}`.trim();
            return `
              <div class="dia-card">
                <img src="${url}" alt="${escapeHtml(titleFull)}" onclick="openZoomModal('${url}', '${escapeHtml(titleFull)}')" />
                <div class="dia-card-meta">${escapeHtml(titleFull)}</div>
                <div class="dia-card-seq">${escapeHtml(seqTxt)}</div>
              </div>
            `;
          }).join('');
          html += `<div class="textbook-diagrams">${cards}</div>`;
        }
        html += `<div>${formatTextbookAnswer(content)}</div>`;
        if (meta && meta.rendered_image_urls && meta.rendered_image_urls.length && !(meta.diagrams && meta.diagrams.length)) {
          const ts2 = Date.now();
          html += `<div class="inline-renders">` +
            meta.rendered_image_urls.map(u => `<img src="${u}?t=${ts2}" title="도구 생성 크롭 이미지" onclick="openZoomModal('${u}?t=${ts2}', '검증 보드 이미지')" />`).join('') +
            `</div>`;
        }
        if (meta && meta.tool_calls && meta.tool_calls.length) {
          html += `<details class="tool-trace"><summary>호출된 도구 상세 결과 (${meta.tool_calls.length}회)</summary><pre>${escapeHtml(JSON.stringify(meta.tool_calls, null, 2))}</pre></details>`;
        }
        div.innerHTML = html;
      }
      log.appendChild(div);
      log.scrollTop = log.scrollHeight;
    }

    function sendPreset(txt) {
      document.getElementById('question-input').value = txt;
      askQuestion();
    }

    async function askQuestion() {
      const input = document.getElementById('question-input');
      const btn = document.getElementById('send-btn');
      const q = input.value.trim();
      if (!q) return;
      input.value = '';
      appendMessage('user', q);
      btn.disabled = true;
      btn.innerText = 'KataGo + 교과서 검증 중...';
      try {
        const res = await api('/api/ask', 'POST', {
          question: q,
          skill_level: document.getElementById('skill-level-select').value,
          backend: document.getElementById('backend-select').value,
          api_base_url: document.getElementById('api-base-url').value,
          api_model: document.getElementById('api-model').value,
          api_key: document.getElementById('api-key').value,
        });
        appendMessage('assistant', res.answer, res);
      } catch (e) {
        appendMessage('assistant', '오류: ' + e.message);
      } finally {
        btn.disabled = false;
        btn.innerText = '질문하기';
      }
    }

    async function resetChat() {
      await api('/api/reset_chat', 'POST', {});
      document.getElementById('chat-log').innerHTML =
        '<div class="msg assistant">대화가 초기화되었습니다. 새 질문이나 꼬리 질문을 입력해 주세요.</div>';
    }

    function openSgfModal() { document.getElementById('sgf-modal').classList.remove('hidden'); }
    function closeSgfModal() { document.getElementById('sgf-modal').classList.add('hidden'); }
    async function submitSgf() {
      const sgfText = document.getElementById('sgf-textarea').value.trim();
      if (!sgfText) return;
      try {
        const st = await api('/api/load_sgf', 'POST', { sgf_text: sgfText });
        applyState(st);
        closeSgfModal();
        await resetChat();
      } catch (e) {
        alert('SGF 파싱 오류: ' + e.message);
      }
    }

    async function loadResults() {
      resultsData = await api('/api/results');
      const s = resultsData.training_summary || {};
      const r = resultsData.rl_summary || {};
      const counts = resultsData.dataset_counts || {};
      document.getElementById('results-stats').innerHTML = `
        <div class="stat-card">
          <div class="stat-label">Stage 2 SFT QLoRA (RTX 4090)</div>
          <div class="stat-val">Loss ${s.train_loss ?? '-'}</div>
          <div class="stat-sub">${escapeHtml(s.model || '-')} · ${s.global_step ?? 0} steps · bf16=${s.bf16}</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">Verifier DPO Alignment</div>
          <div class="stat-val">Loss ${r.train_loss ?? '-'}</div>
          <div class="stat-sub">${r.global_step ?? 0} steps · rows=${r.rows ?? 0} · 4-bit NF4</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">KataGo b28 구축 데이터셋</div>
          <div class="stat-val">${(counts.sgf_corpus||0) + (counts.sft_trajectories||0)} SFT건</div>
          <div class="stat-sub">SGF 해설 ${counts.sgf_corpus||0} | 궤적 ${counts.sft_trajectories||0} | DPO ${counts.dpo_pairs||0} | GRPO ${counts.grpo_prompts||0}</div>
        </div>
        <div class="stat-card">
          <div class="stat-label">저장된 LoRA 체크포인트</div>
          <div class="stat-val">2종 (323 MB)</div>
          <div class="stat-sub">outputs/vast_4090_run/checkpoints/</div>
        </div>
      `;

      const evalHtml = (resultsData.live_lora_eval || []).map((item, idx) => {
        const v = item.verification || {};
        const badge = v.passed
          ? `<span class="badge-pass">Verifier PASSED (${Number(v.total_score).toFixed(2)})</span>`
          : `<span class="badge-fail">Verifier FAILED</span>`;
        const tools = (item.tool_calls || []).map(t => `<span class="badge-tool">${escapeHtml(t)}</span>`).join('');
        const imgTag = item.local_image_url ? `<img src="${item.local_image_url}" alt="eval board ${idx+1}" />` : '';
        return `
          <div class="eval-item">
            <div>
              <div style="font-weight:700; margin-bottom:6px;">Q${idx+1}. ${escapeHtml(item.question)}</div>
              <div class="msg-badges">${badge}${tools}</div>
              <pre class="sample-box" style="max-height:240px;">${escapeHtml(item.answer)}</pre>
            </div>
            <div>${imgTag}</div>
          </div>
        `;
      }).join('');
      document.getElementById('live-eval-list').innerHTML = evalHtml || '<div class="meta-box">평가 결과 없음</div>';
      showSample('sft_trajectories');
    }

    function showSample(key) {
      if (!resultsData || !resultsData.dataset_samples) return;
      const sample = resultsData.dataset_samples[key];
      document.getElementById('dataset-sample-box').innerText =
        sample ? JSON.stringify(sample, null, 2) : '샘플이 없습니다.';
    }

    (async () => {
      const st = await api('/api/state');
      applyState(st);
    })();
  </script>
</body>
</html>
"""


class AppState:
    def __init__(self, sgf_path: Path, move_number: int, engine_mode: str, visits: int) -> None:
        self.lock = threading.Lock()
        self.engine_mode = engine_mode
        self.visits = visits
        self.engine = load_engine(engine_mode)
        self.engine_label = f"KataGo ({engine_mode})" if engine_mode != "mock" else "Heuristic Fallback"
        if hasattr(self.engine, "model_path"):
            self.engine_label = f"KataGo: {self.engine.model_path.name}"

        self.game = load_sgf(sgf_path)
        self.render_dir = ROOT / "renders" / "web_ui"
        self.render_dir.mkdir(parents=True, exist_ok=True)
        self.move_number = min(move_number, max(0, len(self.game.mainline()) - 1))
        self.overlay = "ownership"
        self.region: str | None = None
        self.board, self.meta = board_at_move(self.game, self.move_number)
        self.toolkit = BadukToolkit(
            board=self.board, engine=self.engine, output_dir=self.render_dir, default_visits=self.visits
        )
        self.agent = BadukCoachAgent(
            board=self.board, toolkit=self.toolkit, backend=DeterministicToolPlannerBackend()
        )
        self.current_board_img = self._render_current_board()

    def _render_current_board(self) -> Path:
        meta = self.toolkit.render_board_image(overlay=self.overlay, region=self.region)
        return Path(meta["image_path"])

    def state_dict(self) -> dict[str, Any]:
        rel = self.current_board_img.relative_to(ROOT).as_posix()
        return {
            "engine_label": self.engine_label,
            "move_number": self.meta["move_number"],
            "max_moves": max(0, len(self.game.mainline()) - 1),
            "to_play": self.board.to_play,
            "komi": self.board.komi,
            "rules": self.board.rules,
            "last_move": self.meta.get("last_move"),
            "comment": self.meta.get("comment", ""),
            "board_image_url": f"/files/{rel}",
        }

    def set_position(self, move_number: int, overlay: str | None = None, region: str | None = None) -> dict[str, Any]:
        max_mv = max(0, len(self.game.mainline()) - 1)
        new_mv = max(0, min(int(move_number), max_mv))
        if overlay is not None:
            self.overlay = overlay
        self.region = region or None

        if new_mv != self.move_number:
            self.move_number = new_mv
            self.board, self.meta = board_at_move(self.game, self.move_number)
            self.toolkit = BadukToolkit(
                board=self.board, engine=self.engine, output_dir=self.render_dir, default_visits=self.visits
            )
            self.agent = BadukCoachAgent(
                board=self.board, toolkit=self.toolkit, backend=self.agent.backend
            )
        self.current_board_img = self._render_current_board()
        return self.state_dict()

    def load_sgf_text(self, sgf_text: str) -> dict[str, Any]:
        self.game = parse_sgf(sgf_text)
        max_mv = max(0, len(self.game.mainline()) - 1)
        self.move_number = max_mv
        self.board, self.meta = board_at_move(self.game, self.move_number)
        self.toolkit = BadukToolkit(
            board=self.board, engine=self.engine, output_dir=self.render_dir, default_visits=self.visits
        )
        self.agent = BadukCoachAgent(
            board=self.board, toolkit=self.toolkit, backend=DeterministicToolPlannerBackend()
        )
        self.current_board_img = self._render_current_board()
        return self.state_dict()

    def _to_file_url(self, p_str: str | None) -> str | None:
        if not p_str:
            return None
        p = Path(p_str).resolve()
        try:
            rel = p.relative_to(ROOT).as_posix()
            return f"/files/{rel}"
        except ValueError:
            return None

    def ask(self, payload: dict[str, Any]) -> dict[str, Any]:
        question = str(payload.get("question", "")).strip()
        if not question:
            raise ValueError("질문이 비어 있습니다.")

        skill_level = str(payload.get("skill_level") or self.agent.skill_level or "중급")
        if skill_level != self.agent.skill_level:
            self.agent.skill_level = skill_level
            self.agent.turn_context["skill_level"] = skill_level
            new_sys = build_textbook_system_prompt(skill_level)
            self.agent.system_prompt = new_sys
            if self.agent.messages and self.agent.messages[0].get("role") == "system":
                self.agent.messages[0]["content"] = new_sys

        backend_mode = payload.get("backend", "planner")
        if backend_mode == "openai":
            api_key = str(payload.get("api_key", "")).strip()
            base_url = str(payload.get("api_base_url", "http://localhost:8000/v1")).strip()
            model = str(payload.get("api_model", "Qwen/Qwen2.5-14B-Instruct")).strip()
            self.agent.backend = OpenAICompatibleBackend(
                model=model, api_key=api_key, base_url=base_url
            )
        elif not isinstance(self.agent.backend, DeterministicToolPlannerBackend):
            self.agent.backend = DeterministicToolPlannerBackend()

        turn = self.agent.ask(question)
        img_urls: list[str] = []
        for p_str in turn.rendered_images:
            url = self._to_file_url(p_str)
            if url:
                img_urls.append(url)

        diagram_items: list[dict[str, Any]] = []
        for d in turn.diagrams:
            d_url = self._to_file_url(d.get("image_path"))
            if d_url:
                diagram_items.append(
                    {
                        "diagram_number": d.get("diagram_number"),
                        "label": d.get("label"),
                        "title_ko": d.get("title_ko"),
                        "role": d.get("role"),
                        "image_url": d_url,
                        "sequence": d.get("sequence") or [],
                        "score_vs_best": d.get("score_vs_best"),
                    }
                )

        principles_out = [
            {
                "id": p.get("id"),
                "title": p.get("title"),
                "domain": p.get("domain"),
                "level": p.get("level"),
                "core_principle": p.get("core_principle"),
                "key_terms": p.get("key_terms") or [],
            }
            for p in turn.textbook_principles
        ]

        return {
            "answer": turn.answer,
            "skill_level": skill_level,
            "tool_calls": turn.tool_calls,
            "rendered_image_urls": img_urls,
            "diagrams": diagram_items,
            "textbook_principles": principles_out,
            "verification": turn.verification.to_dict(),
        }

    def reset_chat(self) -> None:
        self.agent = BadukCoachAgent(
            board=self.board, toolkit=self.toolkit, backend=self.agent.backend
        )

    def vast_results(self) -> dict[str, Any]:
        base = ROOT / "outputs" / "vast_4090_run"
        out: dict[str, Any] = {
            "training_summary": None,
            "rl_summary": None,
            "dataset_counts": {},
            "dataset_samples": {},
            "live_lora_eval": [],
        }
        sft_sum = base / "checkpoints" / "baduk-coach-4090" / "training_summary.json"
        if sft_sum.exists():
            out["training_summary"] = json.loads(sft_sum.read_text(encoding="utf-8"))
        rl_sum = base / "checkpoints" / "baduk-coach-dpo" / "rl_summary.json"
        if rl_sum.exists():
            out["rl_summary"] = json.loads(rl_sum.read_text(encoding="utf-8"))

        for key in ("sgf_corpus", "sft_trajectories", "dpo_pairs", "grpo_prompts"):
            jf = base / "data" / "generated" / f"{key}.jsonl"
            if jf.exists():
                lines = [ln for ln in jf.read_text(encoding="utf-8").splitlines() if ln.strip()]
                out["dataset_counts"][key] = len(lines)
                if lines:
                    out["dataset_samples"][key] = json.loads(lines[0])

        eval_p = base / "outputs" / "live_lora_eval.json"
        if eval_p.exists():
            records = json.loads(eval_p.read_text(encoding="utf-8"))
            for item in records:
                imgs = item.get("rendered_images") or []
                if imgs:
                    name = Path(imgs[0]).name
                    local_img = base / "renders" / "live_lora_eval" / name
                    if local_img.exists():
                        item["local_image_url"] = f"/files/{local_img.relative_to(ROOT).as_posix()}"
            out["live_lora_eval"] = records
        return out


def make_handler(state: AppState):
    allowed_roots = [
        (ROOT / "renders").resolve(),
        (ROOT / "outputs" / "vast_4090_run" / "renders").resolve(),
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                with state.lock:
                    self._send_json(HTTPStatus.OK, state.state_dict())
                return

            if parsed.path == "/api/results":
                self._send_json(HTTPStatus.OK, state.vast_results())
                return

            if parsed.path.startswith("/files/"):
                rel = unquote(parsed.path[len("/files/") :]).lstrip("/")
                target = (ROOT / rel).resolve()
                if not any(target.is_relative_to(r) for r in allowed_roots) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                data = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
                with state.lock:
                    if parsed.path == "/api/move":
                        res = state.set_position(
                            move_number=int(body.get("move_number", state.move_number)),
                            overlay=body.get("overlay"),
                            region=body.get("region"),
                        )
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if parsed.path == "/api/load_sgf":
                        res = state.load_sgf_text(str(body.get("sgf_text", "")))
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if parsed.path == "/api/ask":
                        res = state.ask(body)
                        self._send_json(HTTPStatus.OK, res)
                        return
                    if parsed.path == "/api/reset_chat":
                        state.reset_chat()
                        self._send_json(HTTPStatus.OK, {"ok": True})
                        return
                self.send_error(HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="baduk-coach local Korean web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--engine", choices=["auto", "katago", "mock"], default="auto")
    parser.add_argument("--visits", type=int, default=45)
    parser.add_argument("--sgf", default=str(ROOT / "data" / "sample_games" / "pro_commented_sample.sgf"))
    parser.add_argument("--move", type=int, default=34)
    args = parser.parse_args()

    state = AppState(
        sgf_path=Path(args.sgf),
        move_number=args.move,
        engine_mode=args.engine,
        visits=args.visits,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"[baduk-coach web UI] http://{args.host}:{args.port} ({state.engine_label})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.engine.close()


if __name__ == "__main__":
    main()
