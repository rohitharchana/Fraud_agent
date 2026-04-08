import os, sys, json, uuid, io
import pandas as pd
import numpy as np
import networkx as nx
import itertools
from flask import Flask, request, jsonify, render_template_string

sys.path.insert(0, os.path.dirname(__file__))
from core.graph_builder import GraphBuilder
from core.fraud_patterns import FraudPatternDetector
from core.anomaly_detection import AnomalyDetector
from core.risk_scorer import RiskScorer

app = Flask(__name__)
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Pipeline ────────────────────────────────────────────────────────────────────
def run_pipeline(businesses_df, transactions_df):
    linked_data = {"businesses": businesses_df, "transactions": transactions_df}

    builder = GraphBuilder()
    graph   = builder.build_from_data(linked_data)

    detector = FraudPatternDetector(graph)
    cycles   = detector.detect_circular_flows()
    shells   = detector.detect_shell_companies()

    anomaly_det = AnomalyDetector()
    anomalies   = anomaly_det.detect_transaction_anomalies(transactions_df)

    scorer    = RiskScorer()
    all_scores = scorer.calculate_scores(cycles, shells, anomalies)
    high_risk = scorer.get_high_risk_entities(threshold=40)

    return {
        "summary": {
            "nodes":     graph.number_of_nodes(),
            "edges":     graph.number_of_edges(),
            "cycles":    len(cycles),
            "shells":    len(shells),
            "anomalies": len(anomalies),
            "high_risk": len(high_risk),
        },
        "cycles":     cycles,
        "shells":     shells,
        "anomalies":  anomalies,
        "high_risk":  high_risk,
    }

# ── Synthetic Data Generator ────────────────────────────────────────────────────
def make_synthetic(num_businesses=100, num_tx=600, fraud_loops=3, loop_size=4):
    biz_ids = [str(uuid.uuid4())[:8] for _ in range(num_businesses)]
    businesses = pd.DataFrame({
        "business_id":       biz_ids,
        "registration_date": pd.date_range("2020-01-01", periods=num_businesses, freq="W").astype(str),
        "industry_code":     np.random.choice(["TECH","TRADE","IMPORT","REAL","CONSULTING"], num_businesses),
        "declared_revenue":  np.random.uniform(50000, 5000000, num_businesses),
    })

    senders   = list(np.random.choice(biz_ids, num_tx))
    receivers = list(np.random.choice(biz_ids, num_tx))
    amounts   = list(np.random.uniform(100, 50000, num_tx))

    # Inject circular loops
    for _ in range(fraud_loops):
        loop = np.random.choice(biz_ids, loop_size, replace=False).tolist()
        for rep in range(5):
            for i in range(loop_size):
                senders.append(loop[i])
                receivers.append(loop[(i+1) % loop_size])
                amounts.append(np.random.uniform(200_000, 500_000))

    timestamps = pd.date_range("2023-01-01", periods=len(senders), freq="h").astype(str).tolist()
    tx_ids     = [str(uuid.uuid4())[:12] for _ in senders]

    transactions = pd.DataFrame({
        "tx_id":       tx_ids,
        "sender_id":   senders,
        "receiver_id": receivers,
        "amount":      amounts,
        "timestamp":   timestamps,
    })
    transactions = transactions[transactions["sender_id"] != transactions["receiver_id"]]
    return businesses, transactions

# ─────────────────────────────────────────────────────────────────────────────────
TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>FraudSentinel — Dynamic Intelligence Dashboard</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet"/>
  <style>
    :root{
      --bg:#07080f;--surface:#0e1117;--card:#13161f;--border:#1e2235;
      --accent:#6e40f7;--accent2:#00cffd;--danger:#ff3d71;--warn:#ff9f43;
      --ok:#00d68f;--text:#e8ecf5;--muted:#6b7280;--glow:rgba(110,64,247,.35);
    }
    *{box-sizing:border-box;margin:0;padding:0}
    body{background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;min-height:100vh;overflow-x:hidden}
    body::before{content:'';position:fixed;inset:0;z-index:0;
      background:radial-gradient(ellipse 80% 60% at 20% 10%,rgba(110,64,247,.13) 0%,transparent 60%),
                 radial-gradient(ellipse 60% 50% at 80% 80%,rgba(0,207,253,.08) 0%,transparent 60%);
      pointer-events:none}
    .wrap{position:relative;z-index:1;max-width:1360px;margin:0 auto;padding:28px 22px}

    /* ── Header ── */
    header{display:flex;align-items:center;gap:14px;margin-bottom:28px;flex-wrap:wrap}
    .logo{width:46px;height:46px;border-radius:13px;flex-shrink:0;
      background:linear-gradient(135deg,var(--accent),var(--accent2));
      display:flex;align-items:center;justify-content:center;font-size:22px;
      box-shadow:0 0 24px var(--glow)}
    header h1{font-size:24px;font-weight:800;background:linear-gradient(90deg,#fff 30%,var(--accent2));
      -webkit-background-clip:text;-webkit-text-fill-color:transparent}
    header p{font-size:12px;color:var(--muted);margin-top:2px}
    .live-badge{margin-left:auto;background:rgba(0,214,143,.15);border:1px solid rgba(0,214,143,.3);
      color:var(--ok);font-size:11px;font-weight:600;padding:4px 12px;border-radius:999px;
      display:flex;align-items:center;gap:6px;white-space:nowrap}
    .live-badge::before{content:'';width:7px;height:7px;border-radius:50%;background:var(--ok);
      animation:pulse 1.6s infinite}
    @keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}

    /* ── Control Panel ── */
    .ctrl-panel{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:22px 26px;margin-bottom:24px}
    .ctrl-title{font-size:13px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.07em;margin-bottom:16px}
    .ctrl-row{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end}
    .ctrl-group{display:flex;flex-direction:column;gap:6px}
    .ctrl-group label{font-size:11px;color:var(--muted);font-weight:600}
    .ctrl-group input[type=number]{background:#0a0b12;border:1px solid var(--border);color:var(--text);
      border-radius:10px;padding:8px 12px;font-size:13px;width:130px;outline:none}
    .ctrl-group input[type=number]:focus{border-color:var(--accent)}
    .file-label{display:inline-flex;align-items:center;gap:8px;background:#0a0b12;border:1px solid var(--border);
      border-radius:10px;padding:8px 14px;font-size:12px;cursor:pointer;transition:border-color .2s}
    .file-label:hover{border-color:var(--accent2)}
    input[type=file]{display:none}
    .divider{width:1px;height:60px;background:var(--border);align-self:center;margin:0 6px}
    .btn{border:none;border-radius:11px;padding:10px 20px;font-size:13px;font-weight:700;cursor:pointer;
      transition:transform .15s,box-shadow .15s;display:flex;align-items:center;gap:8px}
    .btn:hover{transform:translateY(-2px);box-shadow:0 8px 24px rgba(0,0,0,.4)}
    .btn:active{transform:translateY(0)}
    .btn-primary{background:linear-gradient(135deg,var(--accent),#9b6bff);color:#fff;box-shadow:0 4px 18px rgba(110,64,247,.4)}
    .btn-secondary{background:linear-gradient(135deg,#1a2035,#1e243d);color:var(--text);border:1px solid var(--border)}
    .btn-danger{background:linear-gradient(135deg,#7f1d1d,var(--danger));color:#fff;box-shadow:0 4px 18px rgba(255,61,113,.3)}
    .spinner{width:16px;height:16px;border:2px solid rgba(255,255,255,.3);border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite;display:none}
    @keyframes spin{to{transform:rotate(360deg)}}

    /* ── Status bar ── */
    #status-bar{font-size:12px;margin-top:10px;color:var(--muted);min-height:18px;transition:color .3s}
    #status-bar.ok{color:var(--ok)}
    #status-bar.err{color:var(--danger)}
    #status-bar.loading{color:var(--accent2)}

    /* ── Stats ── */
    .stats-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:14px;margin-bottom:24px}
    .stat-card{background:var(--card);border:1px solid var(--border);border-radius:15px;padding:18px 20px;
      position:relative;overflow:hidden;transition:transform .2s,box-shadow .2s}
    .stat-card:hover{transform:translateY(-3px);box-shadow:0 8px 30px rgba(0,0,0,.4)}
    .stat-card::before{content:'';position:absolute;inset:0;border-radius:15px;
      background:linear-gradient(135deg,rgba(255,255,255,.03) 0%,transparent 60%);pointer-events:none}
    .stat-label{font-size:10px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;font-weight:600}
    .stat-value{font-size:34px;font-weight:800;margin:5px 0 3px;letter-spacing:-1px;transition:all .4s}
    .stat-sub{font-size:10px;color:var(--muted)}
    .c-purple{color:var(--accent)}.c-blue{color:var(--accent2)}.c-red{color:var(--danger)}
    .c-orange{color:var(--warn)}.c-green{color:var(--ok)}

    /* ── Grid layout ── */
    .grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-bottom:18px}
    @media(max-width:900px){.grid2{grid-template-columns:1fr}}
    .card{background:var(--card);border:1px solid var(--border);border-radius:18px;padding:22px}

    /* ── Section header ── */
    .sec-head{display:flex;align-items:center;gap:10px;margin-bottom:16px}
    .sec-head h2{font-size:15px;font-weight:700}
    .pill{font-size:10px;font-weight:700;padding:2px 10px;border-radius:999px;transition:all .3s}
    .pill-red{background:rgba(255,61,113,.15);color:var(--danger);border:1px solid rgba(255,61,113,.3)}
    .pill-orange{background:rgba(255,159,67,.15);color:var(--warn);border:1px solid rgba(255,159,67,.3)}
    .pill-blue{background:rgba(0,207,253,.12);color:var(--accent2);border:1px solid rgba(0,207,253,.25)}
    .pill-green{background:rgba(0,214,143,.12);color:var(--ok);border:1px solid rgba(0,214,143,.25)}

    /* ── Risk table ── */
    .risk-table{width:100%;border-collapse:collapse;font-size:12px}
    .risk-table th{text-align:left;padding:7px 10px;color:var(--muted);font-weight:600;
      font-size:10px;text-transform:uppercase;letter-spacing:.05em;border-bottom:1px solid var(--border)}
    .risk-table td{padding:9px 10px;border-bottom:1px solid rgba(255,255,255,.04);vertical-align:middle}
    .risk-table tr:last-child td{border-bottom:none}
    .risk-table tr:hover td{background:rgba(255,255,255,.025)}
    .eid{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--accent2)}

    /* ── Score bar ── */
    .score-wrap{display:flex;align-items:center;gap:8px}
    .score-bar{flex:1;height:5px;background:var(--border);border-radius:999px;overflow:hidden}
    .score-fill{height:100%;border-radius:999px;transition:width .7s cubic-bezier(.4,0,.2,1)}
    .score-num{font-size:12px;font-weight:700;min-width:26px;text-align:right}
    .tag{display:inline-block;font-size:10px;font-weight:600;padding:2px 7px;border-radius:6px;margin:1px}
    .tag-red{background:rgba(255,61,113,.15);color:var(--danger)}
    .tag-orange{background:rgba(255,159,67,.12);color:var(--warn)}
    .tag-blue{background:rgba(0,207,253,.1);color:var(--accent2)}

    /* ── Cycle items ── */
    .cycle-item{background:rgba(110,64,247,.07);border:1px solid rgba(110,64,247,.2);
      border-radius:11px;padding:12px 14px;margin-bottom:9px}
    .cycle-item:last-child{margin-bottom:0}
    .cycle-flow{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--accent2);
      word-break:break-all;line-height:1.8}
    .cycle-amt{font-size:11px;color:var(--warn);margin-top:5px;font-weight:600}

    /* ── Shell items ── */
    .shell-item{background:rgba(255,61,113,.06);border:1px solid rgba(255,61,113,.18);
      border-radius:11px;padding:12px 14px;margin-bottom:9px;display:flex;gap:14px;flex-wrap:wrap}
    .shell-stat{font-size:10px;color:var(--muted)}
    .shell-stat span{font-size:13px;font-weight:700;color:var(--text);display:block}

    /* ── Anomaly items ── */
    .anom-item{display:flex;align-items:center;gap:10px;padding:9px 0;
      border-bottom:1px solid rgba(255,255,255,.04)}
    .anom-item:last-child{border-bottom:none}
    .anom-icon{width:30px;height:30px;background:rgba(255,159,67,.12);border-radius:8px;
      display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0}
    .anom-id{font-family:'JetBrains Mono',monospace;font-size:11px;color:var(--accent2);font-weight:500}
    .anom-amt{font-size:10px;color:var(--muted);margin-top:2px}

    /* ── Actions ── */
    .action-list{list-style:none}
    .action-list li{display:flex;gap:10px;padding:11px 0;border-bottom:1px solid rgba(255,255,255,.04);align-items:flex-start}
    .action-list li:last-child{border-bottom:none}
    .action-icon{font-size:17px;flex-shrink:0}
    .action-desc{font-size:13px}
    .action-sub{font-size:11px;color:var(--muted);margin-top:2px}

    /* ── Empty state ── */
    .empty{text-align:center;padding:28px;color:var(--muted);font-size:12px}
    .empty .icon{font-size:32px;margin-bottom:8px}

    /* ── Upload indicator ── */
    .upload-name{font-size:11px;color:var(--ok);margin-top:4px}

    /* ── Scrollable panel ── */
    .scroll-box{max-height:420px;overflow-y:auto;padding-right:4px}
    .scroll-box::-webkit-scrollbar{width:4px}
    .scroll-box::-webkit-scrollbar-track{background:transparent}
    .scroll-box::-webkit-scrollbar-thumb{background:var(--border);border-radius:4px}

    footer{text-align:center;padding:20px 0 6px;color:var(--muted);font-size:11px}
    footer span{color:var(--accent)}
  </style>
</head>
<body>
<div class="wrap">

  <!-- Header -->
  <header>
    <div class="logo">&#127737;</div>
    <div>
      <h1>FraudSentinel</h1>
      <p>Cross-Agency Financial Intelligence Platform</p>
    </div>
    <div class="live-badge">LIVE ANALYSIS</div>
  </header>

  <!-- Control Panel -->
  <div class="ctrl-panel">
    <div class="ctrl-title">&#9881; Analysis Controls — Upload your own data or generate synthetic datasets</div>
    <div class="ctrl-row">

      <!-- Synthetic controls -->
      <div class="ctrl-group">
        <label>Businesses</label>
        <input type="number" id="num-biz" value="100" min="10" max="500"/>
      </div>
      <div class="ctrl-group">
        <label>Transactions</label>
        <input type="number" id="num-tx" value="600" min="50" max="5000"/>
      </div>
      <div class="ctrl-group">
        <label>Fraud Loops</label>
        <input type="number" id="num-loops" value="3" min="0" max="20"/>
      </div>
      <div class="ctrl-group">
        <label>Loop Size</label>
        <input type="number" id="loop-size" value="4" min="3" max="10"/>
      </div>

      <button class="btn btn-primary" onclick="runSynthetic()">
        <span id="synth-spin" class="spinner"></span>
        &#9654; Run with Synthetic Data
      </button>

      <div class="divider"></div>

      <!-- CSV Upload -->
      <div class="ctrl-group">
        <label>Businesses CSV</label>
        <label class="file-label" for="biz-file">&#128196; Choose file</label>
        <input type="file" id="biz-file" accept=".csv" onchange="showName('biz-file','biz-name')"/>
        <div id="biz-name" class="upload-name"></div>
      </div>
      <div class="ctrl-group">
        <label>Transactions CSV</label>
        <label class="file-label" for="tx-file">&#128196; Choose file</label>
        <input type="file" id="tx-file" accept=".csv" onchange="showName('tx-file','tx-name')"/>
        <div id="tx-name" class="upload-name"></div>
      </div>

      <button class="btn btn-danger" onclick="runUpload()">
        <span id="upload-spin" class="spinner"></span>
        &#8679; Analyze Uploaded Data
      </button>
    </div>
    <div id="status-bar">Ready — choose a data source above and click Run.</div>
  </div>

  <!-- Stats -->
  <div class="stats-grid" id="stats-grid">
    <div class="stat-card"><div class="stat-label">Entities Analyzed</div><div class="stat-value c-purple" id="s-nodes">—</div><div class="stat-sub">Business nodes in graph</div></div>
    <div class="stat-card"><div class="stat-label">Transaction Links</div><div class="stat-value c-blue" id="s-edges">—</div><div class="stat-sub">Directed financial edges</div></div>
    <div class="stat-card"><div class="stat-label">Circular Flows</div><div class="stat-value c-red" id="s-cycles">—</div><div class="stat-sub">Money loop patterns</div></div>
    <div class="stat-card"><div class="stat-label">Shell Hubs</div><div class="stat-value c-orange" id="s-shells">—</div><div class="stat-sub">Pass-through companies</div></div>
    <div class="stat-card"><div class="stat-label">Anomalies</div><div class="stat-value c-orange" id="s-anomalies">—</div><div class="stat-sub">Statistical outliers</div></div>
    <div class="stat-card"><div class="stat-label">High-Risk Entities</div><div class="stat-value c-red" id="s-highrisk">—</div><div class="stat-sub">Score &ge; 40 threshold</div></div>
  </div>

  <!-- High-Risk + Cycles -->
  <div class="grid2">
    <div class="card">
      <div class="sec-head">
        <h2>&#9888; High-Risk Entities</h2>
        <span class="pill pill-red" id="hr-pill">0 flagged</span>
      </div>
      <div class="scroll-box" id="hr-body">
        <div class="empty"><div class="icon">&#128203;</div>Run an analysis to see results</div>
      </div>
    </div>
    <div class="card">
      <div class="sec-head">
        <h2>&#128260; Circular Money Flows</h2>
        <span class="pill pill-red" id="cy-pill">0 detected</span>
      </div>
      <div class="scroll-box" id="cy-body">
        <div class="empty"><div class="icon">&#128203;</div>Run an analysis to see results</div>
      </div>
    </div>
  </div>

  <!-- Shells + Anomalies -->
  <div class="grid2">
    <div class="card">
      <div class="sec-head">
        <h2>&#127970; Shell Company Hubs</h2>
        <span class="pill pill-orange" id="sh-pill">0 detected</span>
      </div>
      <div class="scroll-box" id="sh-body">
        <div class="empty"><div class="icon">&#128203;</div>Run an analysis to see results</div>
      </div>
    </div>
    <div class="card">
      <div class="sec-head">
        <h2>&#128202; Transaction Anomalies</h2>
        <span class="pill pill-blue" id="an-pill">0 flagged</span>
      </div>
      <div class="scroll-box" id="an-body">
        <div class="empty"><div class="icon">&#128203;</div>Run an analysis to see results</div>
      </div>
    </div>
  </div>

  <!-- Recommended Actions -->
  <div class="card" style="margin-bottom:22px">
    <div class="sec-head"><h2>&#128203; Recommended Actions</h2></div>
    <ul class="action-list">
      <li><div class="action-icon">&#128308;</div><div><div class="action-desc"><strong>Immediate Audit</strong> — All entities with risk score &ge; 85</div><div class="action-sub">Cross-reference tax filings, escalate to financial crimes unit.</div></div></li>
      <li><div class="action-icon">&#128992;</div><div><div class="action-desc"><strong>Enhanced Monitoring</strong> — Entities in circular flow loops</div><div class="action-sub">Enable real-time alerts. Flag inter-loop transfers above $50,000.</div></div></li>
      <li><div class="action-icon">&#128993;</div><div><div class="action-desc"><strong>Document Verification</strong> — Shell company hub entities</div><div class="action-sub">Request registration certificates and beneficial ownership declarations.</div></div></li>
      <li><div class="action-icon">&#128994;</div><div><div class="action-desc"><strong>Cross-Agency Data Share</strong> — Customs &amp; trade correlation</div><div class="action-sub">Validate declared revenues against customs trade values.</div></div></li>
    </ul>
  </div>

  <footer>FraudSentinel Intelligence Platform &nbsp;|&nbsp; Privacy-Preserving Analysis &nbsp;|&nbsp; Built with <span>&#9829;</span> for Government Financial Intelligence</footer>
</div>

<script>
  function setStatus(msg, cls='') {
    const el = document.getElementById('status-bar');
    el.textContent = msg;
    el.className = cls;
  }

  function showName(inputId, nameId) {
    const f = document.getElementById(inputId).files[0];
    document.getElementById(nameId).textContent = f ? '✓ ' + f.name : '';
  }

  function fmtMoney(v) {
    return '$' + Number(v).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2});
  }

  function scoreColor(s) {
    if (s >= 70) return 'var(--danger)';
    if (s >= 50) return 'var(--warn)';
    return 'var(--accent)';
  }

  function renderResults(data) {
    const s = data.summary;
    document.getElementById('s-nodes').textContent     = s.nodes;
    document.getElementById('s-edges').textContent     = s.edges;
    document.getElementById('s-cycles').textContent    = s.cycles;
    document.getElementById('s-shells').textContent    = s.shells;
    document.getElementById('s-anomalies').textContent = s.anomalies;
    document.getElementById('s-highrisk').textContent  = s.high_risk;

    // High Risk Table
    const hr = data.high_risk;
    document.getElementById('hr-pill').textContent = Object.keys(hr).length + ' flagged';
    const hrEntries = Object.entries(hr);
    if (hrEntries.length === 0) {
      document.getElementById('hr-body').innerHTML = '<div class="empty"><div class="icon">&#10003;</div>No high-risk entities detected.</div>';
    } else {
      let rows = `<table class="risk-table"><thead><tr><th>#</th><th>Entity ID</th><th>Score</th><th>Flags</th></tr></thead><tbody>`;
      hrEntries.forEach(([eid, info], i) => {
        const col = scoreColor(info.score);
        const tags = info.reasons.map(r => {
          if (r.toLowerCase().includes('circular')) return '<span class="tag tag-red">Loop</span>';
          if (r.toLowerCase().includes('shell') || r.toLowerCase().includes('hub')) return '<span class="tag tag-orange">Shell</span>';
          return '<span class="tag tag-blue">Anomaly</span>';
        }).join('');
        rows += `<tr>
          <td style="color:var(--muted)">${i+1}</td>
          <td><span class="eid">${eid}</span></td>
          <td><div class="score-wrap">
            <div class="score-bar"><div class="score-fill" style="width:0%;background:${col}" data-w="${info.score}"></div></div>
            <span class="score-num" style="color:${col}">${info.score}</span>
          </div></td>
          <td>${tags}</td>
        </tr>`;
      });
      rows += '</tbody></table>';
      document.getElementById('hr-body').innerHTML = rows;
      // Animate bars
      setTimeout(() => {
        document.querySelectorAll('.score-fill').forEach(el => { el.style.width = el.dataset.w + '%'; });
      }, 80);
    }

    // Cycles
    document.getElementById('cy-pill').textContent = data.cycles.length + ' detected';
    if (data.cycles.length === 0) {
      document.getElementById('cy-body').innerHTML = '<div class="empty"><div class="icon">&#10003;</div>No circular flows found.</div>';
    } else {
      document.getElementById('cy-body').innerHTML = data.cycles.map(c => `
        <div class="cycle-item">
          <div class="cycle-flow">${c.cycle.join(' &rarr; ')} &rarr; ${c.cycle[0]}</div>
          <div class="cycle-amt">Bottleneck: ${fmtMoney(c.bottleneck_amount)}</div>
        </div>`).join('');
    }

    // Shells
    document.getElementById('sh-pill').textContent = data.shells.length + ' detected';
    if (data.shells.length === 0) {
      document.getElementById('sh-body').innerHTML = '<div class="empty"><div class="icon">&#10003;</div>No shell hubs detected.</div>';
    } else {
      document.getElementById('sh-body').innerHTML = data.shells.map(s => `
        <div class="shell-item">
          <div><div class="stat-label">Entity ID</div><div class="eid" style="font-size:12px">${s.node_id}</div></div>
          <div class="shell-stat"><span>${fmtMoney(s.in_volume)}</span>Inflow</div>
          <div class="shell-stat"><span>${fmtMoney(s.out_volume)}</span>Outflow</div>
          <div class="shell-stat"><span>${Math.round(s.pass_through_ratio*100)}%</span>Pass-through</div>
        </div>`).join('');
    }

    // Anomalies
    document.getElementById('an-pill').textContent = data.anomalies.length + ' flagged';
    if (data.anomalies.length === 0) {
      document.getElementById('an-body').innerHTML = '<div class="empty"><div class="icon">&#10003;</div>No anomalies detected.</div>';
    } else {
      document.getElementById('an-body').innerHTML = data.anomalies.map(a => `
        <div class="anom-item">
          <div class="anom-icon">&#9889;</div>
          <div>
            <div class="anom-id">${a.node_id}</div>
            <div class="anom-amt">Total Sent: ${fmtMoney(a.total_sent)}</div>
          </div>
          <div style="margin-left:auto"><span class="tag tag-orange">Outlier</span></div>
        </div>`).join('');
    }
  }

  function setLoading(spinId, loading) {
    document.getElementById(spinId).style.display = loading ? 'block' : 'none';
  }

  async function runSynthetic() {
    setLoading('synth-spin', true);
    setStatus('Generating synthetic data and running analysis...', 'loading');
    try {
      const body = {
        num_businesses: +document.getElementById('num-biz').value,
        num_tx:         +document.getElementById('num-tx').value,
        fraud_loops:    +document.getElementById('num-loops').value,
        loop_size:      +document.getElementById('loop-size').value,
      };
      const res  = await fetch('/api/run-synthetic', {
        method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      renderResults(data);
      setStatus(`Analysis complete — ${data.summary.nodes} entities, ${data.summary.high_risk} high-risk entities found.`, 'ok');
    } catch(e) {
      setStatus('Error: ' + e.message, 'err');
    }
    setLoading('synth-spin', false);
  }

  async function runUpload() {
    const bizFile = document.getElementById('biz-file').files[0];
    const txFile  = document.getElementById('tx-file').files[0];
    if (!bizFile || !txFile) {
      setStatus('Please select both a businesses CSV and a transactions CSV.', 'err'); return;
    }
    setLoading('upload-spin', true);
    setStatus('Uploading files and running analysis...', 'loading');
    try {
      const fd = new FormData();
      fd.append('businesses', bizFile);
      fd.append('transactions', txFile);
      const res  = await fetch('/api/run-upload', { method:'POST', body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      renderResults(data);
      setStatus(`Analysis complete — ${data.summary.nodes} entities, ${data.summary.high_risk} high-risk entities found.`, 'ok');
    } catch(e) {
      setStatus('Error: ' + e.message, 'err');
    }
    setLoading('upload-spin', false);
  }
</script>
</body>
</html>
"""

# ── Routes ──────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(TEMPLATE)

@app.route("/api/run-synthetic", methods=["POST"])
def api_run_synthetic():
    body = request.get_json(force=True)
    try:
        biz_df, tx_df = make_synthetic(
            num_businesses = int(body.get("num_businesses", 100)),
            num_tx         = int(body.get("num_tx", 600)),
            fraud_loops    = int(body.get("fraud_loops", 3)),
            loop_size      = int(body.get("loop_size", 4)),
        )
        result = run_pipeline(biz_df, tx_df)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/run-upload", methods=["POST"])
def api_run_upload():
    try:
        biz_file = request.files.get("businesses")
        tx_file  = request.files.get("transactions")
        if not biz_file or not tx_file:
            return jsonify({"error": "Both 'businesses' and 'transactions' CSV files are required."}), 400

        biz_df = pd.read_csv(io.BytesIO(biz_file.read()))
        tx_df  = pd.read_csv(io.BytesIO(tx_file.read()))

        # Validate required columns
        required_biz = {"business_id"}
        required_tx  = {"sender_id", "receiver_id", "amount"}
        if not required_biz.issubset(biz_df.columns):
            return jsonify({"error": f"businesses.csv must contain: {required_biz}"}), 400
        if not required_tx.issubset(tx_df.columns):
            return jsonify({"error": f"transactions.csv must contain: {required_tx}"}), 400

        result = run_pipeline(biz_df, tx_df)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("\n[*] FraudSentinel DYNAMIC dashboard running at http://127.0.0.1:5000\n")
    app.run(debug=False, port=5000)
