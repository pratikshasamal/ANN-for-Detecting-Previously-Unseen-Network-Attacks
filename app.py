"""app.py - Adaptive IDS. Loads REAL results from results/, models/, processed/.
Run:  .venv\\Scripts\\python -m streamlit run app.py
"""
import copy, json
import joblib, numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix
from fuzzy_artmap import FuzzyARTMAP

st.set_page_config(page_title="Adaptive IDS", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
CLS = ["Benign", "BruteForce", "DoS", "PortScan"]
ALL = CLS + ["Unfamiliar"]
COL = {"Benign": "#3db38e", "BruteForce": "#e3a94b", "DoS": "#e0707a",
       "PortScan": "#8b5cf6", "Unfamiliar": "#6cb4d9"}
try:
    DARK = st.context.theme.type == "dark"   # needs Streamlit 1.46+
except Exception:
    DARK = False
MUTED = "#c4ccd6" if DARK else "#4b5563"     # light grey on dark, dark slate on light
st.markdown("""<style>
.block-container{padding-top:4.5rem;max-width:1500px}
.brand{font-size:1.15rem;padding:6px 0 14px}.brand span{opacity:.6;font-size:.75rem}
.side-status{margin-top:18px;padding:10px 12px;border:1px solid rgba(128,128,128,.22);border-radius:8px;color:#2fa58c;font-size:.78rem;background:rgba(47,165,140,.08)}
.top{display:flex;align-items:center;justify-content:space-between;margin-bottom:14px}
.top h1{font-size:1.7rem;margin:0;padding:0;letter-spacing:-.01em}
.pill{display:inline-block;padding:3px 10px;border-radius:999px;font-size:.72rem;border:1px solid rgba(128,128,128,.4);opacity:.75;margin-left:6px}
.pill.ok{color:#2fa58c;border-color:rgba(47,165,140,.55);background:rgba(47,165,140,.1);opacity:1}
.kpi{background:rgba(128,128,128,.07);border:1px solid rgba(128,128,128,.22);border-top:3px solid var(--c,#2fa58c);border-radius:12px;padding:14px 16px}
.kl{opacity:.65;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em}
.kv{font-size:1.8rem;font-weight:600;line-height:1.35}.ks{opacity:.65;font-size:.76rem}
[data-testid=stPlotlyChart],[data-testid=stDataFrame]{border:1px solid rgba(128,128,128,.22);border-radius:12px;padding:6px}
.card{background:rgba(128,128,128,.07);border:1px solid rgba(128,128,128,.22);border-radius:12px;padding:14px 16px}
table.al{width:100%;border-collapse:collapse;font-size:.84rem;margin-top:8px}
table.al th{opacity:.65;text-align:left;font-weight:500;padding:7px 10px;border-bottom:1px solid rgba(128,128,128,.22)}
table.al td{padding:7px 10px;border-bottom:1px solid rgba(128,128,128,.15)}
.sev{padding:2px 10px;border-radius:6px;font-size:.74rem;font-weight:600}
.sb{margin:14px 0}.sb .r{display:flex;justify-content:space-between;font-size:.82rem;margin-bottom:5px}
.bar{height:8px;background:rgba(128,128,128,.22);border-radius:6px;overflow:hidden}.bar div{height:100%}
.stDeployButton{display:none}
[data-testid=stVerticalBlock]{gap:1.6rem}
.block-container{animation:fadein .4s ease}
@keyframes fadein{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.kpi{box-shadow:0 2px 10px rgba(15,23,42,.06);transition:transform .15s,box-shadow .15s;height:100%}
.kpi:hover{transform:translateY(-3px);box-shadow:0 8px 20px rgba(15,23,42,.12)}
.top{padding:18px 22px;border-radius:14px;border:1px solid rgba(128,128,128,.22);
 background:linear-gradient(120deg,rgba(47,165,140,.14),rgba(88,166,255,.08) 60%,rgba(128,128,128,.03))}
.top h1{font-size:1.65rem!important}
h3{border-left:4px solid #2fa58c;padding-left:12px!important}
[data-testid=stSidebar] [role=radiogroup] label{padding:7px 10px;border-radius:9px;margin-bottom:2px;transition:background .15s}
[data-testid=stSidebar] [role=radiogroup] label:hover{background:rgba(47,165,140,.12)}
[data-testid=stSidebar] [role=radiogroup] label:has(input:checked){background:rgba(47,165,140,.2);font-weight:600}
[data-testid=stAlert]{border-radius:12px}
.stButton>button{border-radius:10px;padding:.5rem 1.2rem;transition:all .15s}
.stButton>button:hover{border-color:#2fa58c;color:#2fa58c}
[data-testid=stFileUploader] [data-testid=stIconMaterial]{display:none}
</style>""", unsafe_allow_html=True)


# ------------------------------ loaders ---------------------------------
@st.cache_data
def results(): return json.load(open("results/art_results.json"))
@st.cache_data
def data():
    d = np.load("processed/data.npz"); return {k: d[k] for k in d.files}
@st.cache_resource
def mlp():
    import torch, torch.nn as nn
    ck = torch.load("models/mlp.pt", map_location="cpu")
    layers, prev = [], ck["n_in"]
    for h in ck["hidden"]:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(ck["dropout"])]; prev = h
    layers.append(nn.Linear(prev, ck["n_out"]))
    net = nn.Sequential(*layers)
    net.load_state_dict({k.replace("net.", "", 1): v for k, v in ck["state_dict"].items()})
    return net.eval()
def proba(X):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 20000):
            out.append(torch.softmax(mlp()(torch.from_numpy(np.ascontiguousarray(X[i:i+20000]))), 1).numpy())
    return np.concatenate(out)
@st.cache_resource
def art(path):
    z = np.load(path); C = len(z["W"])
    a = FuzzyARTMAP(z["W"].shape[1] // 2, rho=float(z["rho"]), capacity=max(512, 2 * C))
    a.W[:C], a.labels[:C], a.counts[:C], a.C = z["W"], z["labels"], z["counts"], C
    return a
@st.cache_data
def mlp_eval():
    d = data(); p = proba(d["X_test"]); y = d["y_test"].astype(int); pp = proba(d["X_ps_test"])
    return {"report": classification_report(y, p.argmax(1), target_names=CLS[:3], output_dict=True, digits=4),
            "cm": confusion_matrix(y, p.argmax(1)), "acc": float((p.argmax(1) == y).mean()),
            "ps_pred": np.bincount(pp.argmax(1), minlength=3) / len(pp),
            "ps_conf": float(pp.max(1).mean()), "known_conf": float(p.max(1).mean())}

def hybrid(a, X, tau):
    p = proba(X); mp = p.argmax(1)
    _, win, has = a.analyse(X, tau); lab = a.label_of(win, has)
    return np.where(lab == -1, -1, np.where(lab >= 3, lab, mp)), p.max(1)
def names(pred): return np.array(ALL)[np.where(pred == -1, 4, pred)]

# ------------------------------ helpers ---------------------------------
def style(fig, h=340):
    fig.update_layout(template="plotly_white", font=dict(color=MUTED), xaxis=dict(gridcolor="rgba(128,128,128,.25)"), yaxis=dict(gridcolor="rgba(128,128,128,.25)"), height=h, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=14, r=14, t=80, b=14), title_font_size=15, title_x=0, title_y=0.97, title_yanchor="top",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text=""))
    return fig
def kpi(col, label, val, sub="", c="#58a6ff"):
    col.markdown(f"<div class='kpi' style='--c:{c}'><div class='kl'>{label}</div><div class='kv'>{val}</div>"
                 f"<div class='ks'>{sub}</div></div>", unsafe_allow_html=True)
def header(title):
    st.markdown(f"<div class='top'><div><h1>{title}</h1></div></div>", unsafe_allow_html=True)
SEV = {"DoS": ("Critical", "#f85149"), "PortScan": ("High", "#d29922"), "BruteForce": ("High", "#d29922"),
       "Unfamiliar": ("Medium", "#58a6ff"), "Benign": ("Low", "#3fb950")}
def alerts_html(rows):
    h = "<table class='al'><tr><th>Record</th><th>Predicted</th><th>True label</th><th>Confidence</th><th>Severity</th><th>Action</th></tr>"
    for i, p, t, cf in rows:
        sv, c = SEV[p]; act = "Review" if p == "Unfamiliar" else ("Logged" if p == "Benign" else "Alert")
        h += (f"<tr><td>#{i}</td><td>{p}</td><td>{t}</td><td>{cf:.2f}</td>"
              f"<td><span class='sev' style='background:{c}22;color:{c}'>{sv}</span></td><td>{act}</td></tr>")
    return h + "</table>"
def sbar(label, v, c):
    return (f"<div class='sb'><div class='r'><span>{label}</span><b>{100 * v:.1f}%</b></div>"
            f"<div class='bar'><div style='width:{100 * v:.1f}%;background:{c}'></div></div></div>")
def heat(cm, rows, cols, title):
    cm = np.array(cm); pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    fig = go.Figure(go.Heatmap(z=pct, x=cols, y=rows, colorscale=[[0, "#f0f7f5"], [1, "#1f6f63"]], showscale=False,
                               text=[[f"{v:,}" for v in r] for r in cm], texttemplate="%{text}"))
    fig.update_yaxes(autorange="reversed"); fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="True")
    return style(fig, 380)
def report_df(rep, classes):
    return pd.DataFrame([{"Class": c, "Precision": rep[c]["precision"], "Recall": rep[c]["recall"],
                          "F1": rep[c]["f1-score"], "Support": int(rep[c]["support"])} for c in classes]
                        ).style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"})
pct = lambda v: f"{100 * v:.1f}%"
try:
    R = results(); D = data(); B, A, CH = R["before"], R["after"], R["chosen"]
except FileNotFoundError as e:
    st.error(f"Missing file: {e.filename}. Run preprocess.py, train_mlp.py and run_art.py first."); st.stop()


# ------------------------------ pages -----------------------------------
@st.cache_data
def sample_run():
    rng = np.random.default_rng(7); i = rng.permutation(len(D["X_test"]))[:1500]
    X = np.vstack([D["X_test"][i], D["X_ps_test"][:300]])
    t = np.r_[D["y_test"][i].astype(int), np.full(300, 3)]
    pred, conf = hybrid(art("models/art_adapted.npz"), X, CH["tau"])
    return t, pred, conf

def dashboard():
    header("Network Intrusion Dashboard")
    m = mlp_eval(); t, pred, conf = sample_run(); nm = names(pred); tn = np.array(CLS)[t]
    c = st.columns(5)
    kpi(c[0], "Records evaluated", f"{R['eval_sizes']['test'] + R['eval_sizes']['portscan']:,}", "known test + PortScan", "#58a6ff")
    kpi(c[1], "Accuracy (known)", pct(m["acc"]), "Benign / BruteForce / DoS", "#3fb950")
    kpi(c[2], "False alarms (known)", pct(B["known_flagged"]), "flagged unfamiliar", "#d29922")
    kpi(c[3], "PortScan detected", f"{pct(B['portscan_flagged'])} → {pct(A['portscan_recall'])}", "before → after labelling", "#a371f7")
    kpi(c[4], "Learned categories", f"{CH['categories_before']:,} → {CH['categories_after']:,}", "before → after", "#f85149")
    st.write("")
    l, r = st.columns([2, 1]); lc = pd.DataFrame(R["learning_curve"])
    f = go.Figure([go.Scatter(x=lc.n_labelled, y=lc.portscan_recall, name="PortScan recall", fill="tozeroy", line_color=COL["PortScan"]),
                   go.Scatter(x=lc.n_labelled, y=lc.friday_benign_to_portscan, name="Benign → PortScan (false)", line_color=COL["DoS"])])
    f.update_layout(title="Detection performance as labels arrive", xaxis_title="Labelled PortScan samples")
    f.update_yaxes(tickformat=".0%"); l.plotly_chart(style(f, 330), use_container_width=True)
    cnt = pd.Series(nm, name="Class").value_counts().reset_index()
    d = px.pie(cnt, names="Class", values="count", hole=.62, color="Class", color_discrete_map=COL, title="Detection breakdown (adapted system)")
    d.add_annotation(text=f"{len(nm):,}<br>records", showarrow=False, font_size=15)
    r.plotly_chart(style(d, 330), use_container_width=True)
    l, r = st.columns([2, 1]); rng = np.random.default_rng(3)
    idx = np.r_[rng.choice(np.where(pred != 0)[0], 6, replace=False), rng.choice(np.where(pred == 0)[0], 2, replace=False)]
    rows = [(int(i), nm[i], tn[i], float(conf[i])) for i in idx]
    l.markdown(f"<div class='card'><b>Recent detections</b> <span style='opacity:.7;font-size:.8rem'>(random sample of {len(nm):,} records)</span>"
               + alerts_html(rows) + "</div>", unsafe_allow_html=True)
    r.markdown("<div class='card'><b>Model status</b>" + sbar("Accuracy (known)", m["acc"], "#3fb950")
               + sbar("Known accuracy after learning", A["known_accuracy_accepted"], "#58a6ff")
               + sbar("PortScan recall after learning", A["portscan_recall"], "#a371f7")
               + sbar("False alarms (known)", B["known_flagged"], "#d29922") + "</div>", unsafe_allow_html=True)

def traffic():
    header("Traffic Analysis")
    sc = joblib.load("processed/scaler.joblib")
    opts = ["Original (before labelling)", "Adapted (knows PortScan)"]
    if "live_art" in st.session_state: opts.append("Live (taught this session)")
    if st.session_state.pop("reset_ver", False): st.session_state.pop("ver", None)
    if st.session_state.pop("force_live", False): st.session_state["ver"] = "Live (taught this session)"
    ver = st.radio("Model version", opts, horizontal=True, key="ver")
    a = (st.session_state["live_art"] if ver.startswith("Live") else
         art("models/art_adapted.npz" if ver.startswith("Adapted") else "models/art_known.npz"))
    up = st.file_uploader("Upload a CIC-IDS2017 style CSV", type="csv")
    if st.button("Or use a built-in sample (1,500 known + 500 PortScan)"):
        rng = np.random.default_rng(1); i = rng.permutation(len(D["X_test"]))[:1500]
        X = np.vstack([D["X_test"][i], D["X_ps_test"][:500]])
        t = np.r_[np.array(CLS)[D["y_test"][i].astype(int)], ["PortScan"] * 500]
        st.session_state["t"] = (X, t, None)
    if up is not None:
        df = pd.read_csv(up, low_memory=False); df.columns = df.columns.str.strip()
        miss = [f for f in sc["features"] if f not in df.columns]
        if miss: st.error(f"CSV is missing {len(miss)} expected columns, e.g. {miss[:3]}"); return
        mix = st.checkbox("Balance the sample: include attack rows (needs a Label column)", value=True)
        if mix and "Label" in df:
            atk = df[df["Label"].astype(str).str.strip().str.upper() != "BENIGN"]
            df = pd.concat([atk.sample(min(len(atk), 2500), random_state=0),
                            df.drop(atk.index).sample(min(len(df) - len(atk), 2500), random_state=0)])
        else:
            df = df.sample(min(len(df), 5000), random_state=0)
        X = df[sc["features"]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        ok = X.notna().all(axis=1); X = X[ok].to_numpy("float64")
        if sc["log"]: X = np.sign(X) * np.log1p(np.abs(X))
        X = np.clip(sc["scaler"].transform(X), 0, 1).astype("float32")
        st.session_state["t"] = (X, df.loc[ok, "Label"].str.strip().to_numpy() if "Label" in df else None, None)
    if "t" not in st.session_state: st.caption("Upload a file or use the sample."); return
    X, truth, _ = st.session_state["t"]
    pred, conf = hybrid(a, X, CH["tau"]); lab = names(pred)
    out = pd.DataFrame({"Prediction": lab, "Confidence": conf.round(3)})
    if truth is not None: out.insert(0, "True label", truth)
    l, r = st.columns([1, 2])
    cnt = out.Prediction.value_counts().reset_index()
    l.plotly_chart(style(px.pie(cnt, names="Prediction", values="count", hole=.55, color="Prediction",
                                color_discrete_map=COL, title=f"{len(out):,} records")), use_container_width=True)
    r.dataframe(out.head(300), height=340, use_container_width=True)
    if truth is not None: st.dataframe(pd.crosstab(out["True label"], out["Prediction"]), use_container_width=True)

    st.subheader("Teach the system")
    unf = np.where(pred == -1)[0]
    st.caption(f"{len(unf):,} records were flagged Unfamiliar. Label them and the system learns them now.")
    if len(unf):
        c = st.columns([1, 2, 1])
        lbl = c[0].selectbox("Label these as", CLS, index=3)
        k = c[1].slider("Flagged records to learn from", 1, min(len(unf), 500), min(len(unf), 50))
        if c[2].button("Learn", type="primary"):
            base = st.session_state.get("live_art") or a
            a2 = copy.deepcopy(base); n0 = a2.C
            a2.partial_fit(X[unf[:k]], np.full(k, CLS.index(lbl)))
            st.session_state["live_art"] = a2; st.session_state["force_live"] = True
            st.session_state["msg"] = f"Learned {k} records as {lbl}: {a2.C - n0} new categories ({a2.C:,} total). The results above now use the Live model."
            st.rerun()
    if "msg" in st.session_state: st.success(st.session_state.pop("msg"))
    if "live_art" in st.session_state and st.button("Reset live learning"):
        del st.session_state["live_art"]; st.session_state["reset_ver"] = True; st.rerun()

def detection():
    header("Attack Detection")
    m = mlp_eval(); c = st.columns([1, 1])
    c[0].plotly_chart(heat(m["cm"], CLS[:3], CLS[:3], "Confusion matrix: known test set"), use_container_width=True)
    c[1].subheader("Per-class metrics"); c[1].dataframe(report_df(m["report"], CLS[:3]), use_container_width=True)
    c[1].caption(f"Accuracy {m['acc']:.4f}. Mean confidence on known traffic {m['known_conf']:.3f}.")
    st.subheader("How PortScan is classified before it is learned")
    df = pd.DataFrame({"Label given to PortScan": CLS[:3], "Share": m["ps_pred"]})
    f = px.bar(df, x="Label given to PortScan", y="Share", color="Label given to PortScan", color_discrete_map=COL)
    f.update_yaxes(tickformat=".0%"); st.plotly_chart(style(f, 300), use_container_width=True)

def unknown():
    header("Unknown Pattern Detection")
    c = st.columns(4)
    kpi(c[0], "Vigilance ρ", CH["rho"], "chosen on known data only"); kpi(c[1], "Match threshold τ", f"{CH['tau']:.3f}", "below = unfamiliar")
    kpi(c[2], "False alarms", pct(B["known_flagged"]), "known test"); kpi(c[3], "PortScan flagged", pct(B["portscan_flagged"]), "no labels used")
    a = art("models/art_known.npz"); rng = np.random.default_rng(0)
    k = D["X_test"][rng.permutation(len(D["X_test"]))[:2000]]; p = D["X_ps_test"][:1500]
    mk, _, _ = a.analyse(k, 0.0); mp, _, _ = a.analyse(p, 0.0)
    f = go.Figure([go.Histogram(x=mk, name="Known traffic", marker_color=COL["Benign"], opacity=.7, nbinsx=50),
                   go.Histogram(x=mp, name="PortScan", marker_color=COL["PortScan"], opacity=.7, nbinsx=50)])
    f.update_layout(barmode="overlay", title="Best match score (1 = inside a learned category)")
    f.add_vline(x=CH["tau"], line_dash="dash", annotation_text="τ")
    l, r = st.columns(2); l.plotly_chart(style(f), use_container_width=True)
    sw = pd.DataFrame(R["sensitivity"])
    g = go.Figure([go.Scatter(x=sw.target_flag_pct, y=sw.portscan_flagged, name="PortScan flagged", line_color=COL["PortScan"]),
                   go.Scatter(x=sw.target_flag_pct, y=sw.known_flagged, name="Known flagged", line_color=COL["Benign"])])
    g.update_layout(title="Sensitivity (reporting only)", xaxis_title="Target false-alarm %"); g.update_yaxes(tickformat=".0%")
    r.plotly_chart(style(g), use_container_width=True)
    st.subheader("Vigilance tuning (known classes only)")
    st.dataframe(pd.DataFrame(R["tuning_grid"]).style.format({"rho": "{:.2f}", "categories": "{:,}", "tau": "{:.3f}", "familiar_accuracy": "{:.4f}", "macro_f1": "{:.4f}"}), use_container_width=True)

def adaptive():
    header("Adaptive Learning")
    n = st.slider("Labelled PortScan records", 0, len(D["X_ps_adapt"]), 50, step=5)
    if st.button("Learn PortScan", type="primary"):
        a = copy.deepcopy(art("models/art_known.npz")); b0 = a.C
        if n: a.partial_fit(D["X_ps_adapt"][:n], np.full(n, 3))
        X, y = D["X_test"][:3000], D["y_test"][:3000].astype(int)
        pk, _ = hybrid(a, X, CH["tau"]); pp, _ = hybrid(a, D["X_ps_test"], CH["tau"])
        ok = pk != -1; c = st.columns(4)
        kpi(c[0], "PortScan recall", pct((pp == 3).mean()), "held-out PortScan"); kpi(c[1], "Known accuracy", f"{(pk[ok] == y[ok]).mean():.4f}", "accepted records")
        kpi(c[2], "Known → PortScan", pct((pk == 3).mean()), "wrongly relabelled"); kpi(c[3], "New categories", f"{a.C - b0}", f"total {a.C:,}")
    l, r = st.columns(2); lc = pd.DataFrame(R["learning_curve"])
    f = px.line(lc, x="n_labelled", y=["portscan_recall", "known_accuracy_accepted"], markers=True, title="Full learning curve",
                color_discrete_sequence=[COL["PortScan"], COL["Benign"]])
    l.plotly_chart(style(f), use_container_width=True)
    r.plotly_chart(heat(B["confusion_matrix"], CLS, ALL, "Before"), use_container_width=True)
    st.plotly_chart(heat(A["confusion_matrix"], CLS, ALL, "After adaptation (500 labels)"), use_container_width=True)

def evaluation():
    header("Model Evaluation")
    kn = B["known_accuracy_accepted"]
    t = pd.DataFrame([
        ("Known accuracy, accepted records (before)", f"{kn:.4f}"),
        ("False-positive rate: known flagged unfamiliar", pct(B["known_flagged"])),
        ("False-positive rate: Friday benign (other day)", pct(B["friday_benign_flagged"])),
        ("Unknown attack detection rate (PortScan, before)", pct(B["portscan_flagged"])),
        ("Novelty AUROC", f"{B['novelty_auroc']:.3f}"),
        ("PortScan recall after learning", pct(A["portscan_recall"])),
        ("Friday benign mislabelled PortScan after", pct(A["friday_benign_to_portscan"])),
        ("Known accuracy after (retention)", f"{A['known_accuracy_accepted']:.4f}  (Δ {A['known_accuracy_accepted'] - kn:+.4f})")],
        columns=["Metric", "Value"])
    st.dataframe(t, hide_index=True, use_container_width=True)
    l, r = st.columns(2)
    l.subheader("Per class, before"); l.dataframe(report_df(B["report"], CLS), use_container_width=True)
    r.subheader("Per class, after"); r.dataframe(report_df(A["report"], CLS), use_container_width=True)

def visual():
    header("Learning Visualisation")
    h = pd.DataFrame(R["category_history"])
    f = px.area(h, x="seen", y="portscan_categories", title="PortScan categories formed as labels arrive")
    f.update_traces(line_color=COL["PortScan"]); l, r = st.columns(2); l.plotly_chart(style(f), use_container_width=True)
    a = art("models/art_adapted.npz"); n = a.n; W = a.W[:a.C]
    ctr = (W[:, :n] + (1 - W[:, n:])) / 2; Z = ctr - ctr.mean(0)
    xy = Z @ np.linalg.svd(Z, full_matrices=False)[2][:2].T
    lab = np.array(CLS)[a.labels[:a.C].astype(int)]
    df = pd.DataFrame({"PC1": xy[:, 0], "PC2": xy[:, 1], "Class": lab, "Samples": a.counts[:a.C]})
    r.plotly_chart(style(px.scatter(df, x="PC1", y="PC2", color="Class", size=np.log1p(df.Samples) + 2,
                                    color_discrete_map=COL, title="Category centres (PCA)")), use_container_width=True)
    cnt = df.Class.value_counts().reset_index()
    st.plotly_chart(style(px.bar(cnt, x="Class", y="count", color="Class", color_discrete_map=COL,
                                 title="Categories per class"), 300), use_container_width=True)

PAGES = {"Dashboard": dashboard, "Traffic Analysis": traffic, "Attack Detection": detection,
         "Unknown Pattern Detection": unknown, "Adaptive Learning": adaptive,
         "Model Evaluation": evaluation, "Learning Visualisation": visual}
ICON = {"Dashboard": "📊", "Traffic Analysis": "🌐", "Attack Detection": "🛡️", "Unknown Pattern Detection": "🔍",
        "Adaptive Learning": "🧠", "Model Evaluation": "📈", "Learning Visualisation": "🔬"}
st.sidebar.markdown("<div class='brand'>🛡️ <b>Adaptive IDS</b></div>", unsafe_allow_html=True)
sel = st.sidebar.radio("Navigate", list(PAGES), format_func=lambda k: f"{ICON[k]}  {k}", label_visibility="collapsed")
PAGES[sel]()
