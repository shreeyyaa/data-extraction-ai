"""Visual design of the workspace: dark slate, teal accents, soft grey borders, three aligned panels."""

# Applied to Gradio's own components in both colour modes so the workspace is always dark.
CSS = """
:root, .dark {
  --bg:#0b1220; --panel:#111a2c; --panel-2:#0e1626; --line:#243247; --line-soft:#1b2639; --text:#e6edf7;
  --muted:#8fa0b8; --teal:#14d1c0; --teal-2:#0fb5d6; --ok:#2dd4bf; --bad:#fb7185; --run:#22d3ee; --warn:#f59e0b;
  --body-background-fill:var(--bg); --background-fill-primary:transparent; --background-fill-secondary:#111a2c;
  --body-text-color:var(--text); --body-text-color-subdued:var(--muted);
  --block-background-fill:transparent; --block-border-color:var(--line); --block-label-background-fill:#16213a;
  --block-label-text-color:var(--muted); --block-title-text-color:var(--muted);
  --block-info-text-color:var(--muted); --border-color-primary:var(--line); --border-color-accent:var(--teal);
  --input-background-fill:#0a111e; --input-border-color:var(--line);
  --input-placeholder-color:#566680; --color-accent:var(--teal); --color-accent-soft:rgba(20,209,192,.16);
  --button-secondary-background-fill:#16213a; --button-secondary-background-fill-hover:#1d2b48;
  --button-secondary-text-color:var(--text); --button-secondary-border-color:var(--line);
  --button-primary-background-fill:linear-gradient(135deg,var(--teal),var(--teal-2));
  --button-primary-background-fill-hover:linear-gradient(135deg,#2fe0d0,#2cc4e3);
  --button-primary-text-color:#04222a; --button-primary-border-color:transparent;
  --table-odd-background-fill:transparent; --table-even-background-fill:transparent;
  --code-background-fill:#0a111e; --neutral-800:#111a2c; --neutral-900:#0b1220;
  --checkbox-label-background-fill:#0a111e; --checkbox-label-background-fill-hover:#16213a;
  --checkbox-label-background-fill-selected:rgba(20,209,192,.18); --checkbox-label-text-color-selected:#fff;
  --checkbox-background-color-selected:var(--teal);
}
body, gradio-app {
  background: radial-gradient(1000px 420px at 8% -10%, rgba(20,209,192,.10), transparent 62%), var(--bg) !important;
}
.gradio-container { max-width:1720px !important; font-family: Inter, "Segoe UI Variable", "Segoe UI",
  system-ui, -apple-system, sans-serif !important; padding:12px 16px !important; }
.gradio-container, .gradio-container * { box-sizing:border-box; }
footer { display:none !important; }
.ic { display:inline-flex; width:18px; height:18px; flex:none; } .ic svg { width:100%; height:100%; }
.ic.big { width:40px; height:40px; } .spin svg { animation: spin 1s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }

/* header */
#header-row { align-items:center; gap:10px; border:1px solid var(--line); border-radius:14px; padding:6px 10px 6px 16px;
  background:var(--panel); margin-bottom:2px; }
.topbar { display:flex; align-items:center; gap:20px; flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:10px; }
.brand .name { display:block; white-space:nowrap; font-weight:700; font-size:17px; letter-spacing:-.01em; line-height:1.15; }
.brand .name small { display:block; font-weight:400; font-size:11px; color:var(--muted); letter-spacing:0; margin-top:2px; }
.brand em { font-style:normal; color:var(--teal); }
.logo { display:grid; place-items:center; width:34px; height:34px; border-radius:10px; color:#04222a;
  background:linear-gradient(135deg,var(--teal),var(--teal-2)); }
.ws-title { display:flex; align-items:center; gap:8px; color:var(--text); font-size:14px; font-weight:500;
  border-left:1px solid var(--line); padding:6px 0 6px 20px; }
.ws-title .ic { color:var(--teal); }
.pills { margin-left:auto; display:flex; gap:8px; flex-wrap:wrap; }
.pill { display:flex; align-items:center; gap:7px; font-size:12px; color:var(--muted); border:1px solid var(--line);
  border-radius:999px; padding:5px 12px; background:var(--panel-2); }
.pill b { color:var(--text); font-weight:600; }
.pill .dot { width:7px; height:7px; border-radius:50%; }
.pill.on .dot { background:var(--ok); box-shadow:0 0 8px var(--ok); } .pill.off .dot { background:var(--warn); }
#settings-button { min-width:42px !important; max-width:46px; padding:8px; }

/* three aligned panels of the same height */
#workspace { align-items:stretch !important; gap:14px !important; }
#workspace > .column { align-self:stretch; }
.glass { background:var(--panel) !important; border:1px solid var(--line) !important; border-radius:16px !important;
  padding:16px !important; box-shadow:0 10px 30px rgba(0,0,0,.28); gap:12px !important; }
.panel-head { display:flex; align-items:center; gap:12px; min-height:44px; }
.panel-head .tile { display:grid; place-items:center; width:40px; height:40px; border-radius:11px; flex:none;
  color:var(--teal); background:rgba(20,209,192,.12); border:1px solid rgba(20,209,192,.28); }
.panel-head .t { font-size:16px; font-weight:700; letter-spacing:-.005em; }
.panel-head .s { font-size:12px; color:var(--muted); margin-top:1px; }

/* upload + preview */
#drop-zone { min-height:120px; border:1.5px dashed rgba(20,209,192,.55) !important; border-radius:12px !important;
  background:rgba(20,209,192,.04); }
#drop-zone:hover { border-color:var(--teal) !important; box-shadow:0 0 0 4px rgba(20,209,192,.10); }
#browse-button { background:#1f6feb !important; color:#fff !important; border:0 !important; font-weight:600; }
#browse-button:hover { background:#3b82f6 !important; }
.hint { color:var(--muted); font-size:12px; text-align:center; margin:0; }
#doc-list label { width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.meta { display:flex; gap:10px; align-items:center; } .meta .ic { color:var(--teal); width:22px; height:22px; }
.meta .name { font-weight:600; font-size:13px; max-width:30ch; overflow:hidden; text-overflow:ellipsis;
  white-space:nowrap; } .meta .sub { color:var(--muted); font-size:12px; }
.preview { height:clamp(220px, 32vh, 420px); overflow:auto; border-radius:12px; border:1px solid var(--line);
  background:#0a111e; text-align:center; }
.preview img { max-width:none; display:inline-block; vertical-align:top; }
.preview.empty { display:flex; flex-direction:column; align-items:center; justify-content:center; gap:10px;
  color:var(--muted); font-size:13px; } .preview.empty p { margin:0; }
.preview.empty .ic { color:#4b5d78; }
/* inputs that change the selected document are blocked while a stage is running */
body:has(.stage.processing) #drop-zone, body:has(.stage.processing) #browse-button { pointer-events:none;
  opacity:.45; }
.tools { align-items:center; gap:6px !important; flex-wrap:nowrap !important; }
.tools button { min-width:36px !important; padding:6px 8px !important; }

/* pipeline: compact steps joined by a connector line */
.pipeline { list-style:none; margin:4px 0 0; padding:0; display:flex; flex-direction:column; gap:10px; }
.stage { position:relative; display:flex; gap:12px; align-items:center; margin:0; padding:10px 12px;
  border:1px solid var(--line-soft); border-radius:12px; background:var(--panel-2); transition:all .2s ease; }
.stage:not(:last-child)::after { content:""; position:absolute; left:31px; top:100%; height:11px; width:2px;
  background:var(--line); }
.stage .node { display:grid; place-items:center; width:38px; height:38px; border-radius:10px; flex:none;
  color:var(--muted); background:#16213a; border:1px solid var(--line); }
.stage .body { flex:1; min-width:0; }
.stage .step { font-size:10px; letter-spacing:.12em; text-transform:uppercase; color:#6b7c96; }
.stage .title { font-weight:650; font-size:14px; line-height:1.25; } .stage .sub { color:var(--muted); font-size:12px; }
.stage .note { font-size:11.5px; color:#a9b7cc; margin-top:2px; overflow-wrap:anywhere; }
.stage .note:empty { display:none; }
.badge { display:flex; align-items:center; gap:5px; font-size:11px; font-weight:600; color:var(--muted);
  border:1px solid var(--line); border-radius:999px; padding:3px 9px; white-space:nowrap; align-self:flex-start; }
.badge .ic { width:13px; height:13px; }
.stage.processing { border-color:rgba(34,211,238,.7); box-shadow:0 0 18px rgba(34,211,238,.18);
  background:rgba(34,211,238,.07); }
.stage.processing .node, .stage.processing .badge { color:var(--run); }
.stage.completed { border-color:rgba(45,212,191,.35); } .stage.completed .node,
.stage.completed .badge { color:var(--ok); } .stage.completed:not(:last-child)::after { background:var(--ok); }
.stage.completed .badge { background:rgba(45,212,191,.10); border-color:rgba(45,212,191,.4); }
.stage.failed { border-color:rgba(251,113,133,.55); background:rgba(251,113,133,.07); }
.stage.failed .node, .stage.failed .badge { color:var(--bad); }
#start-button { font-size:15px; font-weight:700; padding:12px; box-shadow:0 8px 22px rgba(20,209,192,.25); }
#start-button:disabled { opacity:.45; box-shadow:none; }
#clear-button { border-color:rgba(34,211,238,.45) !important; background:transparent !important; }
#clear-button:hover { background:rgba(34,211,238,.08) !important; }
.notice { display:flex; gap:10px; border-radius:12px; padding:11px 13px; font-size:12.5px; border:1px solid; }
.notice p { margin:0 0 3px; overflow-wrap:anywhere; }
.notice.error { color:#fecdd3; border-color:rgba(251,113,133,.45); background:rgba(251,113,133,.10); }
.notice.info { color:#cfe8f5; border-color:rgba(34,211,238,.40); background:rgba(34,211,238,.08); }

/* results */
.doctype { border-radius:12px; padding:12px 14px; border:1px solid rgba(20,209,192,.35); background:rgba(20,209,192,.07); }
.doctype .k { font-size:10.5px; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); }
.doctype .v { font-size:20px; font-weight:700; text-transform:capitalize; }
.conf { font-size:12px; color:var(--ok); }
.section { font-size:12px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:#9fb0c8;
  border-bottom:1px solid var(--line); padding-bottom:6px; margin-top:2px; }
.fields { gap:10px !important; align-items:flex-start; }
.field { min-width:0; }
.field span[data-testid="block-info"] { font-size:11px; text-transform:uppercase; letter-spacing:.08em;
  color:var(--muted); font-weight:600; }
.field input, .field textarea { font-size:15px !important; font-weight:650; color:#fff !important; min-height:40px; }
.field div[data-testid="block-info"], .field .info { font-size:11px; min-height:15px; }
.glass .form { background:transparent !important; border:0 !important; box-shadow:none !important; }
.others table, .settings-grid { border-collapse:collapse; }
.others table, .settings-grid, .others table *, .settings-grid * { border-left:0 !important; border-right:0 !important; border-top:0 !important;
  border-color:var(--line) !important; }
.others table { width:100%; font-size:12.5px; } .others th { text-align:left; color:var(--muted); font-weight:600; }
#copy-json, #download-json { min-width:0 !important; }
#raw-ocr textarea, #raw-ocr .cm-content, #json-output .cm-content { font-family:"Cascadia Code", Consolas,
  ui-monospace, monospace; font-size:12.5px; }
.settings-grid { width:100%; font-size:13px; } .settings-grid th { text-align:left; color:var(--muted);
  font-weight:600; padding:4px 18px 4px 0; white-space:nowrap; }

/* compact rhythm: empty helper components take no space; content aligns to the panel padding */
.glass > .block:has(.prose:empty) { display:none !important; }
.glass .html-container { padding:0 !important; }
.glass > .block { padding:0 !important; }
.glass { gap:10px !important; }
.fields { gap:12px !important; margin:0 !important; }
.fields .form { gap:12px !important; min-width:0 !important; }
.field { gap:4px !important; padding:0 !important; }
.field label, .field .container { margin:0 !important; gap:4px !important; }
.field .info, .field .info-text { margin:2px 0 0 !important; line-height:1.2; min-height:14px; font-size:11px; }
.section { margin-top:4px; }

/* smaller screens: tighter spacing at 1366x768, stacked panels below 1100px, no horizontal overflow */
html, body, gradio-app, .gradio-container { overflow-x:hidden; }
@media (max-width: 1440px) { .gradio-container { padding:8px 10px !important; } .glass { padding:12px !important;
  gap:10px !important; } .preview { height:clamp(200px, 28vh, 340px); } #drop-zone { min-height:120px; } }
@media (max-width: 1100px) { #workspace { flex-wrap:wrap !important; } #workspace > .column { min-width:min(100%,340px) !important;
  flex:1 1 340px !important; } }
@media (max-width: 760px) { .ws-title { display:none; } .brand .name small { display:none; }
  #workspace > .column { min-width:100% !important; } .preview { height:300px; } }
@media (prefers-reduced-motion: reduce) { .spin svg { animation:none; } .stage { transition:none; } }
"""

FORCE_DARK_JS = "() => { document.body.classList.add('dark'); }"
