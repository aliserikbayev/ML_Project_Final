"""Run from ML_Project_Final with python -m streamlit run streamlit_app.py."""
import json
import os
from urllib.parse import urlencode
import re
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="WellMonitor | Operations", page_icon="📈", layout="wide")
st.markdown("""<style>
[data-testid="stAppViewContainer"]{background:#f4f7fa;color:#132b42;color-scheme:light}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:3.5rem;max-width:1510px}
[data-testid="stMetric"]{background:white;border:1px solid #dae4ed;border-radius:14px;padding:14px 18px}
[data-testid="stMetricValue"]{font-size:1.65rem;font-weight:650}
[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:14px}
[data-testid="stBaseButton-primary"]{background:#087d78;border-color:#087d78}
h1,h2,h3{letter-spacing:-.035em}
.brand{font-size:22px;font-weight:750;color:#119d96;letter-spacing:-.6px}
.eyebrow{font-size:11px;letter-spacing:2px;font-weight:700;color:#0a9088;margin-bottom:4px}
@media(prefers-color-scheme:dark){
[data-testid="stAppViewContainer"],[data-testid="stMetric"],[data-testid="stVerticalBlockBorderWrapper"]{background:var(--background-color);color:var(--text-color)}
}
</style>""", unsafe_allow_html=True)
ROOT = Path(__file__).resolve().parent
SENSORS = ("P-PDG", "P-TPT", "P-MON-CKP", "T-TPT", "QGL", "ABER-CKP")
UNITS = ("MPa", "MPa", "MPa", "°C", "m³/s", "%")
TEAL, RED = "#07968a", "#df5946"
state = st.session_state


def get(path, timeout=5):
    with urlopen(base + path, timeout=timeout) as response:
        return json.load(response)


def example():
    t = np.arange(180)
    pulse = np.exp(-((t-120)/15)**2)
    wave = np.sin(t/3) * .05 + np.cos(t/7)*.06
    score = .14 + wave + .76*pulse
    idx = 1700000000 + t*10
    frame = pd.DataFrame(dict(zip(SENSORS, [
        (21+wave-2*pulse)*1e6, (14+wave-1.2*pulse)*1e6,
        (8+.6*wave-.8*pulse)*1e6, 72+wave*6-3*pulse,
        .12+.02*wave+.03*pulse, 58+wave*4-7*pulse])), index=idx)
    pred = [dict(ts=int(ts), score=float(s), status="alert_active" if s>=.65 else "normal",
                 event=4 if s>=.65 else 0) for ts,s in zip(idx,score)]
    first = next(p for p in pred if p["event"])
    first["status"] = "alert_open"
    return dict(frame=frame, pos=len(frame), well="DEMO-01", stream="preview",
                model="Synthetic", predictions=pred, alerts=[dict(**first, threshold=.65,
                event_name="Flow instability", reason="Simulated pressure drop for interface preview.")],
                running=False, threshold=.65)


def show_performance(metrics):
    st.title("Model performance")
    if metrics is None:
        st.warning("Performance is unavailable until the API and the evaluation file match.")
        return
    selected = metrics["selected"]
    test = metrics["models"][selected]["test"]
    n = test["event_records"]
    k = test["eligible_transitions"]
    st.caption(f"Petrobras 3W · {selected} · {test['scored_labeled_windows']:,} labeled test windows "
               f"· Model {metrics['model_sha256'][:12]}")
    cards = [("Events detected", f"{n-test['missed_events']} / {n}"),
             ("Correct event type", f"{test['correctly_typed_events']} / {n}"),
             ("Early warnings", f"{test['early_openings']} / {k}" if k else "N/A"),
             ("False alerts / normal h", f"{test['false_alerts_per_normal_well_hour']:.3f}")]
    for col, (label, value) in zip(st.columns(4), cards):
        col.metric(label, value)
    st.caption("A new alert must open during the event. Early warnings occur during the labeled "
               "transition, before the established phase. The suggested event type can still be wrong.")
    st.subheader("Model comparison")
    table = []
    for name, scores in metrics["models"].items():
        val, held = scores["validation"], scores["test"]
        table.append({"Model": name + (" · served" if name == selected else ""),
                      "Validation macro-F1": val["macro_f1"], "Test macro-F1": held["macro_f1"],
                      "Test anomaly AP": held["anomaly_average_precision"],
                      "Detected": held["event_records"] - held["missed_events"],
                      "Correct type": held["correctly_typed_events"],
                      "False alerts / h": held["false_alerts_per_normal_well_hour"]})
    st.dataframe(pd.DataFrame(table).round(4), hide_index=True, use_container_width=True)
    val = metrics["models"][selected]["validation"]
    st.caption(f"Model selection used validation data. Macro-F1 covers {len(val['supported_labels'])} "
               f"validation labels and {len(test['supported_labels'])} test labels.")
    meter = np.asarray(test["confusion_matrix"])
    positives = int(meter[1:, :].sum())
    detected = int(meter[1:, 1:].sum())
    typed = int(meter[1:, 1:].trace())
    st.subheader("Where the model struggles")
    st.write(f"Of {positives:,} abnormal windows, {detected:,} crossed the threshold. "
             f"The model assigned the correct type to {typed:,} of those. "
             "A single alert can count as a detected event even when many windows were missed.")
    names = [f"{i} · {EVENTS.get(i, 'Class ' + str(i))}" for i in range(len(meter))]
    share = 100 * meter / np.maximum(meter.sum(axis=1, keepdims=True), 1)
    plot = go.Figure(go.Heatmap(z=share, x=[str(i) for i in range(len(meter))], y=names,
                     customdata=meter, zmin=0, zmax=100, colorscale="Blues",
                     hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{customdata:,} windows (%{z:.2f}%)<extra></extra>",
                     colorbar={"title": "Row %"}))
    plot.update_layout(height=435, margin=dict(l=5, r=10, t=10, b=40),
                       xaxis=dict(title="Predicted class", type="category"),
                       yaxis=dict(autorange="reversed", automargin=True))
    st.plotly_chart(plot, use_container_width=True, config={"displaylogo": False})
    st.caption("Each row is an actual class. Column 0 contains windows classified as normal. "
               "This research prototype needs independent validation before operational use.")


def show_effects(parts, title):
    st.markdown(f"**{title}**")
    parts = sorted(parts, key=lambda p: p["contribution"])
    effects = [p["contribution"]*100 for p in parts]
    fig = go.Figure(go.Bar(x=effects, y=[p["sensor"] for p in parts], orientation="h",
                           marker_color=[TEAL if e >= 0 else RED for e in effects],
                           hovertemplate="%{y}  %{x:+.2f} pp<extra></extra>"))
    fig.add_vline(x=0, line_color="#96a6b5", line_width=1)
    fig.update_layout(height=235, margin=dict(l=10,r=20,t=10,b=40),
                      xaxis_title="Contribution relative to the reference (percentage points)")
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo":False})


def show_alerts(rows, key):
    st.subheader("Incident log")
    if not rows:
        st.caption("No incidents opened in this stream so far.")
        return
    table = pd.DataFrame([{"UTC": str(pd.to_datetime(a["ts"], unit="s")),
                           "Suggested event": a.get("event_name") or EVENTS.get(a["event"], str(a["event"])),
                           "Score": a["score"], "Threshold": a["threshold"]} for a in reversed(rows)])
    st.dataframe(table, hide_index=True, use_container_width=True)
    n = st.selectbox("Inspect incident", range(len(rows)),
                     format_func=lambda i: f"{table.iloc[i,0]}  ·  {table.iloc[i,1]}", key=key)
    a = rows[-1-n]
    st.write(a["reason"])
    attr = a.get("attribution") or {}
    detector = attr.get("detection", {}).get("contributions", [])
    if detector:
        show_effects(detector, "Why the detector raised an alert")
    parts = attr.get("contributions", [])
    if parts:
        show_effects(parts, "Why the classifier suggested this event")
        st.caption("Positive values raise the model score. Missing readings can also influence it. "
                   "These values explain the prediction and cannot establish a physical cause.")
        details = pd.DataFrame(parts).rename(columns={"contribution":"Impact (pp)"})
        details["Impact (pp)"] *= 100
        st.dataframe(details, hide_index=True, use_container_width=True)
    st.download_button("Download incidents · JSON", json.dumps(rows, indent=2),
                       "incidents.json", "application/json", key=key+"json")


def plot(data, pred, threshold, channels):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.12,
                        row_heights=[.58,.42])
    for i, sensor in enumerate(channels):
        unit = UNITS[SENSORS.index(sensor)]
        values = data[sensor] / (1e6 if unit=="MPa" else 1)
        fig.add_trace(go.Scatter(x=data.index,y=values,name=sensor,mode="lines",
                      line=dict(width=2,color=[TEAL,"#4676d9","#a273d6"][i]),
                      hovertemplate="%{y:.4g} "+unit),row=1,col=1)
    fig.update_yaxes(title_text=unit,row=1,col=1)
    if not pred.empty:
        fig.add_trace(go.Scatter(x=pred.index,y=pred.score,name="Anomaly score",
                      line=dict(color="#4072cb",width=2),mode="lines",fill="tozeroy",
                      fillcolor="rgba(64,114,203,.10)"),row=2,col=1)
        hot = pred[pred.status=="alert_open"]
        if len(hot):
            fig.add_trace(go.Scatter(x=hot.index,y=hot.score,name="Incident opened",
                          mode="markers",marker=dict(size=10,color=RED)),row=2,col=1)
        if threshold is not None:
            fig.add_hline(y=threshold,line_color=RED,line_dash="dash",row=2,col=1,
                          annotation_text=f"Threshold {threshold:.4f}")
    fig.update_yaxes(title_text="Score",rangemode="tozero",row=2,col=1)
    fig.update_yaxes(gridcolor="rgba(130,150,173,.18)",zeroline=False)
    fig.update_xaxes(showgrid=False, matches="x2", type="date")
    fig.update_xaxes(title_text="Recording time · UTC",row=2,col=1)
    fig.update_layout(height=430,margin=dict(l=10,r=15,t=45,b=10),hovermode="x unified",
                      legend=dict(orientation="h",y=1.16),paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo":False})


matched = None
public = os.getenv("WELLMONITOR_PUBLIC_BASE","").rstrip("/")
grafana = public + "/grafana" if public else "http://127.0.0.1:3000"
EVENTS = {}
records, demo, model, setup = {}, None, None, ""
with st.sidebar:
    st.markdown('<div class="brand">◈ WellMonitor</div>',unsafe_allow_html=True)
    st.caption("PETROBRAS 3W  /  OPERATIONS")
    base = os.getenv("WELLMONITOR_API_URL","http://127.0.0.1:8000").rstrip("/")
    try:
        health = get("/health", 2)
        if health.get("status") != "ready":
            raise ValueError("API not ready")
        model = health["model"]
        st.success("API connected")
        st.caption("Model ID · "+model[:12])
    except (OSError,ValueError,KeyError,AttributeError):
        st.warning("API offline or incompatible")
    st.button("Reconnect", use_container_width=True)
    try:
        from wellmonitor.data import manifest, read_record, EVENTS
        records = {r["path"]:r for r in manifest() if r["split"]=="test"}
    except (ImportError,OSError,ValueError,KeyError) as exc:
        setup = str(exc)
    model_name = (model or "")[:12]
    try:
        report = json.loads((ROOT/"artifacts/metrics.json").read_text())
        if model and report.get("model_sha256")==model:
            model_name = report["selected"]
            events = report["models"][model_name]["test"]["event_timing"]
            matched = report
            matches = [e for e in events if e["first_alert_delay_s"] is not None and e["path"] in records]
            if matches:
                demo = max(matches,key=lambda e:(e["correctly_typed_opening"],
                           (e["lead_to_established_s"] or 0)>0))["path"]
    except (OSError,ValueError,KeyError,TypeError):
        pass
    st.divider()
    if "view_mode" not in state:
        state.view_mode = "Replay" if model and records else "Preview"
    view = st.radio("Workspace",["Replay","Alert history","Model performance","Preview"],
                    key="view_mode")
    if view != "Replay" and "run" in state:
        state.run["running"] = False
    if view=="Replay":
        paths = ([demo] if demo else []) + [p for p in records if p!=demo]
        selected = st.selectbox("Test recording", paths, format_func=lambda p:
                                ("★ " if p==demo else "")+Path(p).stem)
        if selected and selected==demo:
            st.caption("★ Example selected after evaluation for a known alert.")
        speed = st.select_slider("Readings per update", [6,30,100,200,500], value=200)
        if st.button("Start new replay",type="primary",use_container_width=True,
                     disabled=not (model and selected)):
            try:
                rec = records[selected]
                f = read_record(rec).loc[:,list(SENSORS)]
                if f.empty:
                    raise ValueError("Recording is empty.")
                state.run = dict(frame=f, pos=0, well=rec["well"],stream=uuid.uuid4().hex,
                                 model=model_name, model_id=model, api=base, path=selected,
                                 predictions=[], alerts=[], running=True, threshold=None,
                                 speed=speed, pending=None)
            except Exception as exc:
                st.error(f"Cannot load recording. Check data/raw. {exc}")
        if "run" in state:
            run = state.run
            if run["api"]!=base or run["model_id"]!=model:
                run["running"]=False
                st.warning("Reconnect to the original API and model or start a new stream.")
            elif run["pos"]<len(run["frame"]):
                if st.button("Pause" if run["running"] else "Resume",use_container_width=True):
                    run["running"]=not run["running"]
                    st.rerun()
                run["speed"]=speed
    st.divider()
    st.link_button("Grafana ↗", grafana + "/")
    if public:
        st.link_button("Sign out", public + "/logout")
    st.caption("Research demo · Historical readings only")

st.markdown('<div class="eyebrow">PRODUCTION ENGINEERING  /  WELL MONITORING</div>',unsafe_allow_html=True)
if view=="Model performance":
    show_performance(matched)
    st.stop()
if view=="Alert history":
    st.title("Alert history")
    st.caption("Look up incidents saved by FastAPI. Historical sensor curves are available during replay only.")
    with st.form("history"):
        stream = st.text_input("Stream ID", state.get("run",{}).get("stream","local-demo")).strip()
        fetch = st.form_submit_button("Load incidents",type="primary")
    if fetch:
        state.pop("history_data",None)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",stream):
            st.error("Use 1–80 letters, digits, underscores or hyphens.")
        else:
            try:
                rows=[]
                after=-1
                while True:
                    page=get(f"/streams/{stream}/alerts?after={after}",15)
                    rows.extend(page)
                    if len(page)<200:
                        break
                    if page[-1]["ts"]<=after:
                        raise ValueError("Invalid pagination")
                    after=page[-1]["ts"]
                state.history_data=(base,stream,rows)
            except HTTPError as exc:
                st.error("Stream not found." if exc.code==404 else str(exc))
            except (OSError,ValueError,KeyError,TypeError) as exc:
                st.error(str(exc))
    if state.get("history_data",())[:2]==(base,stream):
        show_alerts(state.history_data[2],"history"+stream)
    st.stop()

st.title("Well performance")
if view=="Preview":
    st.info("Preview · Synthetic signals and scores only. Select Replay to run the actual model.")
    run=example()
elif "run" not in state:
    st.info("Select a recording in the sidebar and click Start new replay. Each run writes a new stream to the API.")
    if not model:
        st.warning("Check the API connection or contact the project team.")
    if setup or not records:
        st.warning("Place streamlit_app.py next to compose.yaml in ML_Project_Final. "+setup)
    st.code("docker compose up -d --wait api",language="powershell")
    st.stop()
else:
    run=state.run
    st.caption(Path(run["path"]).name+"  ·  Stream ID  "+run["stream"])


@st.fragment(run_every=1.0 if run["running"] else None)
def dashboard():
    if run["running"]:
        start=run["pos"]
        stop=run["pending"] or min(start+run["speed"],len(run["frame"]))
        run["pending"]=stop
        try:
            # A stable batch ID makes retries idempotent.
            chunk=run["frame"].iloc[start:stop]
            rows = [dict(ts=int(ts), sensors={s: None if pd.isna(row[s]) else float(row[s])
                                              for s in SENSORS}) for ts, row in chunk.iterrows()]
            req=Request(f"{run['api']}/streams/{run['stream']}/batches/{start}",
                        data=json.dumps(dict(well=run["well"],readings=rows),allow_nan=False).encode(),
                        headers={"Content-Type":"application/json"})
            with urlopen(req, timeout=120) as response:
                reply=json.load(response)
            if reply["model"]!=run["model_id"] or reply["received"]!=len(chunk):
                raise ValueError("Unexpected model or batch size. Start a new stream.")
            run["predictions"].extend(reply["predictions"])
            run["alerts"].extend(reply["alerts"])
            if run["alerts"]:
                run["threshold"]=run["alerts"][0]["threshold"]
            run.update(pos=stop,pending=None)
            run.pop("error",None)
            if stop==len(run["frame"]):
                run["running"]=False
                st.rerun()
        except (OSError,ValueError,KeyError,TypeError) as exc:
            run.update(running=False,error=str(exc))
            st.rerun()
    if run.get("error"):
        st.error("Replay paused. Check the API and resume, or start a new stream. "+run["error"])
    pos=run["pos"]
    total=len(run["frame"])
    if not pos:
        return
    data=run["frame"].iloc[:pos].copy()
    data.index=pd.to_datetime(data.index,unit="s")
    pred=pd.DataFrame(run["predictions"])
    if not pred.empty:
        pred.index=pd.to_datetime(pred.pop("ts"),unit="s")
    current=not pred.empty and pred.index[-1]==data.index[-1]
    status=("Normal" if pred.status.iloc[-1]=="normal" else "Alert") if current else "Warming up"
    score=f"{pred.score.iloc[-1]:.4f}" if current else "—"
    phase="Complete" if pos==total else ("Playing" if run["running"] else "Paused")
    st.caption(f"{run['model']}   /   {phase}   /   {pos:,} of {total:,} readings   /   {data.index[-1]} UTC")
    st.progress(pos/total)
    for col,(label,value) in zip(st.columns(4),[("Well",run["well"]),("Latest status",status),
                                               ("Anomaly score",score),("Incidents",len(run["alerts"]))]):
        col.metric(label,value)
    if status=="Alert":
        st.error("Active alert · "+EVENTS.get(int(pred.event.iloc[-1]),"Flow instability" if view=="Preview" else "Unknown"))
    with st.container(border=True):
        left,right=st.columns([2,1])
        left.subheader("Sensor trends")
        choice=right.selectbox("Signal",["Pressure","Temperature","Gas lift","Choke opening"],
                               label_visibility="collapsed")
        group={"Pressure":SENSORS[:3],"Temperature":SENSORS[3:4],
               "Gas lift":SENSORS[4:5],"Choke opening":SENSORS[5:]}[choice]
        if data[list(group)].isna().all().all():
            st.warning("No measurements for this signal in the selected interval.")
        plot(data,pred,run["threshold"],group)
        if run["threshold"] is None:
            st.caption("The API returns the threshold when the first incident opens.")
    with st.expander("Latest readings · all six sensors"):
        for col,s,u in zip(st.columns(3)*2,SENSORS,UNITS):
            v=data[s].iloc[-1]/(1e6 if u=="MPa" else 1)
            col.metric(s,"—" if pd.isna(v) else f"{v:.5g} {u}")
    if view == "Replay":
        params = urlencode({"var-stream":run["stream"], "from":int(run["frame"].index[0])*1000,
                            "to":int(run["frame"].index[pos-1])*1000 + 999})
        st.link_button("Open this replay in Grafana ↗",
                       grafana + "/d/well-replay/oil-well-replay?" + params)
    show_alerts(run["alerts"],run["stream"])
    if not run["running"]:
        export=data.join(pred) if not pred.empty else data
        st.download_button("Download readings · CSV",export.to_csv(index_label="UTC").encode(),
                           run["stream"]+".csv","text/csv")
        st.caption("CSV uses source units, including Pa for pressure. Missing scores indicate insufficient window data.")

dashboard()
