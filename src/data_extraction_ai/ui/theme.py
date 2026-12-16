"""Visual design of the workspace: deep navy, violet/indigo accents, glass panels."""

# Applied to Gradio's own components in both colour modes so the workspace is always dark.
CSS = """
:root, .dark {
  --bg:#0a0c16; --panel:rgba(22,26,45,.66); --line:rgba(148,163,255,.14); --text:#e7e9f6; --muted:#8d93b5;
  --violet:#8b5cf6; --indigo:#6366f1; --ok:#34d399; --bad:#fb7185; --run:#a78bfa;
  --body-background-fill:var(--bg); --background-fill-primary:#11142400; --background-fill-secondary:#141830;
  --body-text-color:var(--text); --body-text-color-subdued:var(--muted);
  --block-background-fill:transparent; --block-border-color:var(--line); --block-label-background-fill:#1a1e38;
  --block-label-text-color:var(--muted); --block-title-text-color:var(--muted);
  --block-info-text-color:var(--muted); --border-color-primary:var(--line); --border-color-accent:var(--violet);
  --input-background-fill:rgba(9,11,22,.72); --input-border-color:var(--line);
  --input-placeholder-color:#545a7d; --color-accent:var(--violet); --color-accent-soft:rgba(139,92,246,.18);
  --button-secondary-background-fill:rgba(99,102,241,.12);
  --button-secondary-background-fill-hover:rgba(99,102,241,.24);
  --button-secondary-text-color:var(--text); --button-secondary-border-color:var(--line);
  --button-primary-background-fill:linear-gradient(135deg,var(--indigo),var(--violet));
  --button-primary-background-fill-hover:linear-gradient(135deg,#7477ff,#9d71ff);
  --button-primary-text-color:#fff; --button-primary-border-color:transparent;
  --table-odd-background-fill:transparent; --table-even-background-fill:transparent;
  --code-background-fill:rgba(9,11,22,.72); --neutral-800:#161a30; --neutral-900:#10132380;
  --checkbox-label-background-fill:rgba(9,11,22,.55); --checkbox-label-background-fill-hover:rgba(99,102,241,.18);
  --checkbox-label-background-fill-selected:rgba(139,92,246,.24); --checkbox-label-text-color-selected:#fff;
  --checkbox-background-color-selected:var(--violet);
}
body, gradio-app {
  background: radial-gradient(1100px 520px at 12% -8%, rgba(99,102,241,.20), transparent 62%),
              radial-gradient(900px 500px at 92% 0%, rgba(139,92,246,.17), transparent 60%),
              var(--bg) !important;
}
.gradio-container { max-width: 1720px !important; font-family: Inter, "Segoe UI Variable", "Segoe UI",
  system-ui, -apple-system, sans-serif !important; padding: 14px 18px !important; }
footer { display:none !important; }
.ic { display:inline-flex; width:18px; height:18px; flex:none; } .ic svg { width:100%; height:100%; }
.ic.big { width:44px; height:44px; } .spin svg { animation: spin 1s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }

#header-row { align-items:center; gap:10px; border:1px solid var(--line); border-radius:16px; padding:6px 10px 6px 16px;
  background:var(--panel); backdrop-filter:blur(16px); }
.topbar { display:flex; align-items:center; gap:22px; flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:10px; font-weight:700; font-size:17px; letter-spacing:-.01em; }
.brand em { font-style:normal; background:linear-gradient(90deg,#818cf8,#c084fc); -webkit-background-clip:text;
  background-clip:text; color:transparent; }
.logo { display:grid; place-items:center; width:34px; height:34px; border-radius:10px; color:#fff;
  background:linear-gradient(135deg,var(--indigo),var(--violet)); box-shadow:0 6px 22px rgba(139,92,246,.45); }
.ws-title { color:var(--muted); border-left:1px solid var(--line); padding-left:20px; font-size:14px; }
.pills { margin-left:auto; display:flex; gap:8px; flex-wrap:wrap; }
.pill { display:flex; align-items:center; gap:7px; font-size:12px; color:var(--muted); border:1px solid var(--line);
  border-radius:999px; padding:5px 11px; background:rgba(9,11,22,.5); }
.pill b { color:var(--text); font-weight:600; }
.pill .dot { width:7px; height:7px; border-radius:50%; }
.pill.on .dot { background:var(--ok); box-shadow:0 0 9px var(--ok); } .pill.off .dot { background:#f59e0b; }
#settings-button { min-width:42px !important; max-width:46px; padding:8px; }

.glass { background:var(--panel) !important; border:1px solid var(--line) !important; border-radius:18px !important;
  padding:16px !important; backdrop-filter:blur(18px); box-shadow:0 18px 50px rgba(0,0,0,.35),
  inset 0 1px 0 rgba(255,255,255,.04); gap:12px !important; }
.panel-head { font-size:12px; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:#b4b9e0; }

#drop-zone { min-height:150px; border:1.5px dashed rgba(139,92,246,.55) !important; border-radius:14px !important;
  background:linear-gradient(180deg, rgba(99,102,241,.10), rgba(139,92,246,.05)); }
#drop-zone:hover { border-color:#a78bfa !important; box-shadow:0 0 0 4px rgba(139,92,246,.14); }
.hint { color:var(--muted); font-size:12px; text-align:center; margin:0; }
#doc-list label { width:100%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.meta { display:flex; gap:10px; align-items:center; } .meta .ic { color:var(--run); width:22px; height:22px; }
.meta .name { font-weight:600; font-size:13px; max-width:30ch; overflow:hidden; text-overflow:ellipsis;
  white-space:nowrap; } .meta .sub { color:var(--muted); font-size:12px; }
.preview { height:460px; overflow:auto; border-radius:12px; border:1px solid var(--line);
  background:rgba(5,6,14,.65); text-align:center; }
.preview img { max-width:none; display:inline-block; vertical-align:top; }
.preview.empty { display:flex; flex-direction:column; align-items:center; justify-content:center; gap:12px;
  color:var(--muted); height:260px; }
/* inputs that change the selected document are blocked while a stage is running */
body:has(.stage.processing) #drop-zone, body:has(.stage.processing) #browse-button { pointer-events:none;
  opacity:.45; }
.tools { align-items:center; gap:6px !important; flex-wrap:nowrap !important; }
.tools button { min-width:40px !important; padding:6px 8px !important; }

.pipeline { list-style:none; margin:12px 0 0; padding:0; display:flex; flex-direction:column; gap:14px; }
.stage { position:relative; display:flex; gap:12px; align-items:flex-start; margin:0; padding:13px;
  border:1px solid var(--line); border-radius:14px; background:rgba(9,11,22,.45); transition:all .25s ease; }
.stage:not(:last-child)::after { content:""; position:absolute; left:32px; top:100%; height:15px; width:2px;
  background:var(--line); }
.stage .node { display:grid; place-items:center; width:40px; height:40px; border-radius:12px; flex:none;
  color:var(--muted); background:rgba(99,102,241,.10); border:1px solid var(--line); }
.stage .body { flex:1; min-width:0; }
.stage .step { font-size:10px; letter-spacing:.12em; text-transform:uppercase; color:#666d94; }
.stage .title { font-weight:650; font-size:14px; } .stage .sub { color:var(--muted); font-size:12px; }
.stage .note { font-size:11.5px; color:#aab0d6; margin-top:3px; overflow-wrap:anywhere; }
.badge { display:flex; align-items:center; gap:5px; font-size:11px; font-weight:600; color:var(--muted);
  border:1px solid var(--line); border-radius:999px; padding:3px 9px; white-space:nowrap; }
.badge .ic { width:13px; height:13px; }
.stage.processing { border-color:rgba(167,139,250,.75); box-shadow:0 0 26px rgba(139,92,246,.30);
  background:rgba(99,102,241,.14); }
.stage.processing .node, .stage.processing .badge { color:var(--run); }
.stage.completed { border-color:rgba(52,211,153,.35); } .stage.completed .node,
.stage.completed .badge { color:var(--ok); } .stage.completed:not(:last-child)::after { background:var(--ok); }
.stage.failed { border-color:rgba(251,113,133,.55); background:rgba(251,113,133,.08); }
.stage.failed .node, .stage.failed .badge { color:var(--bad); }
#start-button { font-size:15px; font-weight:700; padding:13px; box-shadow:0 10px 30px rgba(124,92,246,.40); }
#start-button:disabled { opacity:.45; box-shadow:none; }
.notice { display:flex; gap:10px; border-radius:12px; padding:11px 13px; font-size:12.5px; border:1px solid; }
.notice p { margin:0 0 3px; overflow-wrap:anywhere; }
.notice.error { color:#fecdd3; border-color:rgba(251,113,133,.45); background:rgba(251,113,133,.10); }
.notice.info { color:#d5d8ff; border-color:rgba(129,140,248,.40); background:rgba(99,102,241,.10); }

.doctype { border-radius:14px; padding:13px 15px; border:1px solid rgba(139,92,246,.35);
  background:linear-gradient(135deg, rgba(99,102,241,.18), rgba(139,92,246,.08)); }
.doctype .k { font-size:10.5px; letter-spacing:.12em; text-transform:uppercase; color:var(--muted); }
.doctype .v { font-size:20px; font-weight:700; text-transform:capitalize; }
.doctype.empty { border-style:dashed; background:transparent; } .doctype.empty .v { font-size:14px;
  font-weight:500; color:var(--muted); }
.conf { font-size:12px; color:var(--ok); }
.section { font-size:11px; font-weight:700; letter-spacing:.13em; text-transform:uppercase; color:#8f95c4;
  border-bottom:1px solid var(--line); padding-bottom:6px; }
.field span[data-testid="block-info"] { font-size:11px; text-transform:uppercase; letter-spacing:.08em;
  color:var(--muted); font-weight:600; }
.field input, .field textarea { font-size:15px !important; font-weight:650; color:#fff !important; }
.field div[data-testid="block-info"], .field .info { font-size:11px; }
.fields { gap:8px !important; }
.glass .form { background:transparent !important; border:0 !important; box-shadow:none !important; }
.others table, .settings-grid { border-collapse:collapse; }
.others table, .settings-grid, .others table *, .settings-grid * { border-left:0 !important; border-right:0 !important; border-top:0 !important;
  border-color:var(--line) !important; }
.others table { width:100%; font-size:12.5px; } .others th { text-align:left; color:var(--muted); font-weight:600; }
#raw-ocr textarea, #raw-ocr .cm-content, #json-output .cm-content { font-family:"Cascadia Code", Consolas,
  ui-monospace, monospace; font-size:12.5px; }
.settings-grid { width:100%; font-size:13px; } .settings-grid th { text-align:left; color:var(--muted);
  font-weight:600; padding:4px 18px 4px 0; white-space:nowrap; }

@media (max-width: 1200px) { #workspace { flex-wrap:wrap !important; } #workspace > .column { min-width:340px !important; } }
@media (max-width: 760px) { .ws-title { display:none; } #workspace > .column { min-width:100% !important; }
  .preview { height:380px; } }
@media (prefers-reduced-motion: reduce) { .spin svg { animation:none; } .stage { transition:none; } }
"""

FORCE_DARK_JS = "() => { document.body.classList.add('dark'); }"
