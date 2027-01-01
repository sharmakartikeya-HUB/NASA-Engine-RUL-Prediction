import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Engine Intelligence | NASA RUL",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# DESIGN SYSTEM
# --------------------------------------------------
BG = "#080F1D"
PANEL = "#101C2D"
PANEL_2 = "#142338"
CYAN = "#38D9F5"
BLUE = "#398BFF"
ORANGE = "#FF9F43"
MUTED = "#91A4BA"
WHITE = "#EDF5FF"
GRID = "rgba(139, 164, 190, 0.13)"

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    .stApp {
        background:
            radial-gradient(circle at 78% 5%, rgba(30, 105, 160, .16), transparent 28%),
            radial-gradient(circle at 12% 35%, rgba(21, 65, 110, .12), transparent 30%),
            #080F1D;
        color: #EDF5FF;
        font-family: 'DM Sans', sans-serif;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1A2B 0%, #0A1423 100%);
        border-right: 1px solid rgba(56,217,245,.16);
    }
    [data-testid="stSidebar"] * { color: #DCEBFA; }
    .main-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 34px;
        line-height: 1.05;
        font-weight: 700;
        letter-spacing: 1.8px;
        color: #F4FAFF;
        margin: 0;
    }
    .sub-title {
        color: #91A4BA;
        font-size: 13px;
        letter-spacing: .5px;
        margin-top: 7px;
    }
    .eyebrow {
        color: #38D9F5;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2.2px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .section-heading {
        font-family: 'Space Grotesk', sans-serif;
        color: #EDF5FF;
        font-size: 19px;
        font-weight: 600;
        margin: 2px 0 4px 0;
    }
    .section-sub {
        color: #91A4BA;
        font-size: 12px;
        margin-bottom: 12px;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(22,39,61,.96), rgba(13,27,44,.96));
        border: 1px solid rgba(87,142,180,.22);
        border-radius: 13px;
        padding: 15px 17px;
        box-shadow: 0 8px 26px rgba(0,0,0,.12);
    }
    div[data-testid="stMetricLabel"] {
        color: #91A4BA;
        font-size: 11px;
        letter-spacing: .6px;
    }
    div[data-testid="stMetricValue"] {
        color: #38D9F5;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 27px;
    }
    div[data-testid="stMetricDelta"] { font-size: 11px; }
    .hero-panel {
        background: linear-gradient(120deg, rgba(19,40,62,.95), rgba(12,25,42,.94));
        border: 1px solid rgba(56,217,245,.24);
        border-radius: 17px;
        padding: 20px 22px;
        box-shadow: 0 14px 38px rgba(0,0,0,.18);
        min-height: 112px;
    }
    .hero-kicker {
        color: #38D9F5;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
    }
    .hero-title {
        color: #F4FAFF;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 25px;
        font-weight: 700;
        margin-top: 6px;
    }
    .hero-copy { color: #A5B7CA; font-size: 12px; margin-top: 5px; }
    .status-dot {
        display: inline-block;
        width: 7px; height: 7px;
        border-radius: 50%;
        background: #36D6A5;
        box-shadow: 0 0 10px #36D6A5;
        margin-right: 7px;
    }
    .mini-label {
        color: #91A4BA;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
    }
    .stButton button, .stDownloadButton button {
        border: 1px solid rgba(56,217,245,.38);
        border-radius: 9px;
        background: rgba(27,67,91,.45);
        color: #EAFBFF;
        font-weight: 600;
    }
    .stButton button:hover, .stDownloadButton button:hover {
        border-color: #38D9F5;
        color: white;
        background: rgba(34,104,137,.55);
    }
    div[data-baseweb="select"] > div {
        background-color: #111F32;
        border-color: #29415A;
    }
    .stDataFrame, [data-testid="stTable"] {
        border: 1px solid rgba(87,142,180,.2);
        border-radius: 10px;
        overflow: hidden;
    }
    hr { border-color: rgba(139,164,190,.16); }
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PLOTLY THEME HELPERS
# --------------------------------------------------
def style_fig(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=WHITE, size=11),
        height=height,
        margin=dict(l=12, r=12, t=48, b=12),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=1.08,
            x=0
        ),
        hoverlabel=dict(
            bgcolor="#142338",
            bordercolor=CYAN,
            font_color=WHITE
        )
    )
    fig.update_xaxes(
        gridcolor=GRID,
        zerolinecolor=GRID,
        linecolor=GRID,
        title_font=dict(color=MUTED)
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zerolinecolor=GRID,
        linecolor=GRID,
        title_font=dict(color=MUTED)
    )
    return fig


def add_ring(fig, radius, z, color, width=5, opacity=1.0):
    theta = np.linspace(0, 2 * np.pi, 100)
    fig.add_trace(go.Scatter3d(
        x=radius * np.cos(theta),
        y=radius * np.sin(theta),
        z=np.full_like(theta, z),
        mode="lines",
        line=dict(color=color, width=width),
        opacity=opacity,
        hoverinfo="skip",
        showlegend=False
    ))


def make_engine_figure():
    """A lightweight, interactive conceptual 3D turbofan visual."""
    fig = go.Figure()

    # Engine casing: several circular cross-sections connected by lines.
    theta = np.linspace(0, 2 * np.pi, 80)
    sections = [
        (-2.1, 0.78), (-1.65, 1.02), (-0.85, 1.02),
        (0.45, 0.82), (1.25, 0.66), (1.85, 0.55)
    ]
    for z, radius in sections:
        fig.add_trace(go.Scatter3d(
            x=radius * np.cos(theta),
            y=radius * np.sin(theta),
            z=np.full_like(theta, z),
            mode="lines",
            line=dict(color="#4D789A", width=5),
            hoverinfo="skip",
            showlegend=False
        ))

    # Longitudinal casing rails.
    for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        xs, ys, zs = [], [], []
        for z, radius in sections:
            xs.append(radius * np.cos(angle))
            ys.append(radius * np.sin(angle))
            zs.append(z)
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode="lines",
            line=dict(color="#315574", width=3),
            hoverinfo="skip",
            showlegend=False
        ))

    # Front fan hub and blades.
    add_ring(fig, 0.78, -2.12, CYAN, width=6)
    add_ring(fig, 0.23, -2.17, "#D9F7FF", width=5)
    for angle in np.linspace(0, 2 * np.pi, 14, endpoint=False):
        r = np.linspace(0.20, 0.75, 12)
        blade_angle = angle + 0.12 * (r - 0.2)
        fig.add_trace(go.Scatter3d(
            x=r * np.cos(blade_angle),
            y=r * np.sin(blade_angle),
            z=np.full_like(r, -2.13),
            mode="lines",
            line=dict(color="#8BEAFF", width=5),
            hoverinfo="skip",
            showlegend=False
        ))

    # Compressor/turbine rings along the core.
    for z, radius in [(-1.35, .56), (-.95, .52), (-.55, .48),
                      (-.10, .43), (.35, .38), (.80, .31), (1.25, .25)]:
        add_ring(fig, radius, z, "#4DA8D8", width=4, opacity=.9)

    # Central shaft.
    fig.add_trace(go.Scatter3d(
        x=[0, 0], y=[0, 0], z=[-2.15, 1.75],
        mode="lines",
        line=dict(color="#B7D8E9", width=7),
        hoverinfo="skip",
        showlegend=False
    ))

    # Rear exhaust ring.
    add_ring(fig, .55, 1.82, ORANGE, width=6)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=430,
        margin=dict(l=0, r=0, t=5, b=0),
        showlegend=False,
        scene=dict(
            bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False, range=[-1.3, 1.3]),
            yaxis=dict(visible=False, range=[-1.3, 1.3]),
            zaxis=dict(visible=False, range=[-2.5, 2.2]),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=2.0),
            camera=dict(eye=dict(x=1.65, y=1.55, z=1.1))
        )
    )
    return fig


def make_rul_gauge(value):
    value = float(np.clip(value, 0, 125))
    if value <= 30:
        color = "#FF5D68"
        status = "HIGH ATTENTION"
    elif value <= 70:
        color = ORANGE
        status = "MONITOR"
    else:
        color = CYAN
        status = "ESTIMATED LIFE AVAILABLE"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(
            suffix=" cycles",
            font=dict(size=30, color=WHITE, family="Space Grotesk")
        ),
        title=dict(
            text=f"<span style='font-size:11px;color:{MUTED};letter-spacing:1px'>PREDICTED REMAINING USEFUL LIFE</span>",
            font=dict(size=11)
        ),
        gauge=dict(
            shape="angular",
            axis=dict(
                range=[0, 125],
                tickwidth=1,
                tickcolor="#6E8298",
                tickfont=dict(color=MUTED, size=9)
            ),
            bar=dict(color=color, thickness=.23),
            bgcolor="#142338",
            borderwidth=0,
            steps=[
                dict(range=[0, 30], color="rgba(255,93,104,.18)"),
                dict(range=[30, 70], color="rgba(255,159,67,.13)"),
                dict(range=[70, 125], color="rgba(56,217,245,.10)")
            ],
            threshold=dict(
                line=dict(color=WHITE, width=3),
                thickness=.8,
                value=value
            )
        )
    ))
    fig.update_layout(
        height=265,
        margin=dict(l=22, r=22, t=48, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=WHITE)
    )
    return fig, status, color


# --------------------------------------------------
# DATA AND MODEL LOADING
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("best_random_forest.pkl")


@st.cache_data
def load_training_data():
    columns = (
        ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )
    df = pd.read_csv(
        "data/raw/train_FD001.txt",
        sep=r"\s+",
        header=None
    )
    df.columns = columns
    return df


@st.cache_data
def load_test_data():
    columns = (
        ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"]
        + [f"sensor_{i}" for i in range(1, 22)]
    )
    df = pd.read_csv(
        "data/raw/test_FD001.txt",
        sep=r"\s+",
        header=None
    )
    df.columns = columns
    return df


@st.cache_data
def prepare_test_features(df):
    constant_cols = [
        "setting_3", "sensor_1", "sensor_5", "sensor_10",
        "sensor_16", "sensor_18", "sensor_19"
    ]
    sensor_cols = [
        "sensor_2", "sensor_3", "sensor_4", "sensor_6",
        "sensor_7", "sensor_8", "sensor_9", "sensor_11",
        "sensor_12", "sensor_13", "sensor_14", "sensor_15",
        "sensor_17", "sensor_20", "sensor_21"
    ]

    feature_df = df.drop(columns=constant_cols).copy()
    feature_df = feature_df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    for sensor in sensor_cols:
        feature_df[f"{sensor}_mean_10"] = (
            feature_df.groupby("engine_id")[sensor]
            .transform(
                lambda x: x.rolling(window=10, min_periods=1).mean()
            )
        )
        feature_df[f"{sensor}_std_10"] = (
            feature_df.groupby("engine_id")[sensor]
            .transform(
                lambda x: x.rolling(window=10, min_periods=1).std()
            ).fillna(0)
        )
    return feature_df


try:
    model = load_model()
    train_df = load_training_data()
    test_df = load_test_data()
    test_feature_df = prepare_test_features(test_df)

    test_last = (
        test_feature_df.groupby("engine_id")
        .tail(1)
        .sort_values("engine_id")
    )

    if not hasattr(model, "feature_names_in_"):
        st.error("Model feature names are unavailable. Please check the saved model.")
        st.stop()

    model_features = list(model.feature_names_in_)
    X_test = test_last[model_features]
    test_predictions = model.predict(X_test)

    prediction_df = pd.DataFrame({
        "Engine ID": test_last["engine_id"].values,
        "Predicted RUL": test_predictions
    })
except Exception as exc:
    st.error(f"Could not load the model or NASA dataset: {exc}")
    st.info(
        "Check that app.py, best_random_forest.pkl and the data/raw folder "
        "are in the expected project locations."
    )
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
with st.sidebar:
    st.markdown("## ✈️ ENGINE INTELLIGENCE")
    st.caption("NASA C-MAPSS  /  FD001")
    st.divider()

    st.markdown("#### CONTROL DECK")
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Engine Monitor",
            "Sensor Analytics",
            "Prediction Lab",
            "Dataset Explorer"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown("#### SYSTEM STATUS")
    st.markdown(
        '<span class="status-dot"></span> MODEL ONLINE',
        unsafe_allow_html=True
    )
    st.caption("Random Forest • Experimental")
    st.caption("Dataset: NASA C-MAPSS FD001")
    st.divider()
    st.caption("PREDICTIVE MAINTENANCE RESEARCH")


# --------------------------------------------------
# GLOBAL HEADER
# --------------------------------------------------
header_left, header_right = st.columns([3, 1])
with header_left:
    st.markdown(
        '<p class="main-title">ENGINE INTELLIGENCE</p>'
        '<p class="sub-title">AEROSPACE ANALYTICS  /  PREDICTIVE MAINTENANCE</p>',
        unsafe_allow_html=True
    )
with header_right:
    st.markdown(
        '<div style="text-align:right;padding-top:8px">'
        '<span class="status-dot"></span>'
        '<span style="color:#36D6A5;font-size:11px;letter-spacing:1px;font-weight:700">SYSTEM ONLINE</span>'
        '<div style="color:#91A4BA;font-size:10px;margin-top:5px">NASA C-MAPSS • FD001</div>'
        '</div>',
        unsafe_allow_html=True
    )
st.divider()


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------
if page == "Overview":
    st.markdown('<div class="eyebrow">MISSION CONTROL / 01</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Fleet overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">A high-level view of the dataset and predictive maintenance model.</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("TRAINING ENGINES", train_df["engine_id"].nunique())
    col2.metric("TRAINING RECORDS", f"{len(train_df):,}")
    col3.metric("TEST ENGINES", test_df["engine_id"].nunique())
    col4.metric("SENSOR CHANNELS", 21)

    st.write("")
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown('<div class="eyebrow">ENGINE VISUALIZATION</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">3D turbofan concept</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Drag to rotate • Scroll to zoom • Double-click to reset</div>',
            unsafe_allow_html=True
        )
        st.plotly_chart(
            make_engine_figure(),
            use_container_width=True,
            config={"displayModeBar": True, "scrollZoom": True}
        )
        st.caption("Conceptual 3D visual for interface design; not a physical reconstruction of the NASA engine.")

    with right:
        st.markdown('<div class="eyebrow">FLEET PROFILE</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Operating cycle distribution</div>', unsafe_allow_html=True)
        engine_cycles = (
            train_df.groupby("engine_id")["cycle"]
            .max()
            .reset_index()
        )
        fig = px.histogram(
            engine_cycles,
            x="cycle",
            nbins=18,
            labels={"cycle": "Maximum operating cycles"},
            color_discrete_sequence=[CYAN]
        )
        fig.update_traces(marker_line_width=0, opacity=.88)
        style_fig(fig, 330)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            f"""
            <div class="hero-panel">
                <div class="hero-kicker">MODEL STATUS</div>
                <div class="hero-title"><span class="status-dot"></span>Prediction pipeline ready</div>
                <div class="hero-copy">Random Forest model loaded successfully. Predictions are generated from the final observed record of each NASA test engine.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.info(
        "Research prototype: the dashboard analyses the NASA C-MAPSS dataset. "
        "It is not connected to a live aircraft or real-time engine telemetry."
    )


# --------------------------------------------------
# PAGE 2: ENGINE MONITOR
# --------------------------------------------------
elif page == "Engine Monitor":
    st.markdown('<div class="eyebrow">INSPECTION / 02</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Engine monitor</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Inspect the operating history of an individual test engine.</div>', unsafe_allow_html=True)

    engine_id = st.selectbox(
        "SELECT ENGINE",
        sorted(test_df["engine_id"].unique())
    )
    engine_data = test_df[
        test_df["engine_id"] == engine_id
    ].sort_values("cycle")

    col1, col2, col3 = st.columns(3)
    col1.metric("ENGINE ID", f"#{engine_id}")
    col2.metric("LATEST OBSERVED CYCLE", int(engine_data["cycle"].max()))
    col3.metric("RECORDED CYCLES", len(engine_data))

    st.markdown("### Sensor timeline")
    sensor = st.selectbox(
        "Choose sensor channel",
        [f"sensor_{i}" for i in range(1, 22)]
    )
    fig = px.line(
        engine_data,
        x="cycle",
        y=sensor,
        markers=True,
        labels={"cycle": "Operating cycle", sensor: "Sensor reading"}
    )
    fig.update_traces(
        line=dict(width=2.5, color=CYAN),
        marker=dict(size=4, color=ORANGE)
    )
    style_fig(fig, 390)
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("View engine records"):
        st.dataframe(engine_data, use_container_width=True)


# --------------------------------------------------
# PAGE 3: SENSOR ANALYTICS
# --------------------------------------------------
elif page == "Sensor Analytics":
    st.markdown('<div class="eyebrow">TELEMETRY LAB / 03</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Sensor analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Compare sensor channels and inspect their behaviour over operating cycles.</div>', unsafe_allow_html=True)

    engine_id = st.selectbox(
        "SELECT ENGINE",
        sorted(test_df["engine_id"].unique()),
        key="sensor_engine"
    )
    engine_data = test_df[
        test_df["engine_id"] == engine_id
    ].sort_values("cycle")

    selected_sensors = st.multiselect(
        "COMPARE SENSOR CHANNELS",
        [f"sensor_{i}" for i in range(1, 22)],
        default=["sensor_2", "sensor_4"]
    )

    if selected_sensors:
        fig = go.Figure()
        for sensor in selected_sensors:
            fig.add_trace(go.Scatter(
                x=engine_data["cycle"],
                y=engine_data[sensor],
                mode="lines",
                name=sensor,
                line=dict(width=2.2)
            ))
        fig.update_layout(
            title="Sensor readings across operating cycles",
            xaxis_title="Operating cycle",
            yaxis_title="Sensor reading",
            hovermode="x unified"
        )
        style_fig(fig, 390)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select at least one sensor to display the graph.")

    st.markdown("### Sensor statistics")
    sensor_table = engine_data[
        [f"sensor_{i}" for i in range(1, 22)]
    ].describe().T
    st.dataframe(sensor_table, use_container_width=True)


# --------------------------------------------------
# PAGE 4: PREDICTION LAB
# --------------------------------------------------
elif page == "Prediction Lab":
    st.markdown('<div class="eyebrow">MODEL OUTPUT / 04</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">RUL prediction lab</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-sub">Estimated remaining useful life from the latest observed sensor data.</div>',
        unsafe_allow_html=True
    )

    st.warning(
        "Experimental model: these estimates use NASA FD001 test engines. "
        "They are not real-time aircraft readings or guaranteed failure times."
    )

    engine_id = st.selectbox(
        "SELECT ENGINE",
        prediction_df["Engine ID"].tolist(),
        key="prediction_engine"
    )
    selected_prediction = prediction_df.loc[
        prediction_df["Engine ID"] == engine_id,
        "Predicted RUL"
    ].iloc[0]

    gauge_col, details_col = st.columns([1.05, 1])
    with gauge_col:
        st.markdown('<div class="eyebrow">ENGINE CONDITION ESTIMATE</div>', unsafe_allow_html=True)
        gauge, status, status_color = make_rul_gauge(selected_prediction)
        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})

    with details_col:
        st.markdown('<div class="eyebrow">SELECTED ENGINE</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="hero-panel">
                <div class="hero-kicker">ENGINE IDENTIFICATION</div>
                <div class="hero-title">ENGINE #{int(engine_id)}</div>
                <div style="margin-top:15px;color:{status_color};font-size:12px;font-weight:800;letter-spacing:1.2px">{status}</div>
                <div class="hero-copy" style="margin-top:12px">
                    The model estimates approximately <b style="color:#F4FAFF">{selected_prediction:.1f} cycles</b>
                    of remaining useful life based on the engine's final recorded test observation.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.write("")
        st.metric("PREDICTED REMAINING LIFE", f"{selected_prediction:.1f} cycles")
        st.caption("The gauge is a visual interpretation of the model output, not a certified maintenance threshold.")

    st.markdown("### Fleet prediction overview")
    fig = px.bar(
        prediction_df,
        x="Engine ID",
        y="Predicted RUL",
        color="Predicted RUL",
        color_continuous_scale=["#FF6675", "#FFB45C", "#38D9F5"],
        labels={"Predicted RUL": "Predicted RUL (cycles)"}
    )
    fig.update_layout(coloraxis_showscale=False)
    style_fig(fig, 370)
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download predictions CSV",
        prediction_df.to_csv(index=False),
        file_name="engine_rul_predictions.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# PAGE 5: DATASET EXPLORER
# --------------------------------------------------
elif page == "Dataset Explorer":
    st.markdown('<div class="eyebrow">DATA ARCHIVE / 05</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Dataset explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Explore the original NASA C-MAPSS training records.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    selected_engine = col1.selectbox(
        "FILTER BY ENGINE",
        ["All Engines"] + sorted(train_df["engine_id"].unique().tolist())
    )
    selected_sensor = col2.selectbox(
        "INSPECT SENSOR",
        [f"sensor_{i}" for i in range(1, 22)]
    )

    filtered_df = train_df.copy()
    if selected_engine != "All Engines":
        filtered_df = filtered_df[
            filtered_df["engine_id"] == selected_engine
        ]

    st.markdown("### Dataset records")
    st.dataframe(filtered_df, use_container_width=True, height=350)

    st.markdown("### Sensor distribution")
    fig = px.histogram(
        filtered_df,
        x=selected_sensor,
        nbins=35,
        color_discrete_sequence=[CYAN],
        labels={selected_sensor: "Sensor reading"}
    )
    style_fig(fig, 350)
    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download filtered dataset",
        filtered_df.to_csv(index=False),
        file_name="filtered_nasa_dataset.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption(
    "ENGINE INTELLIGENCE  •  NASA C-MAPSS FD001  •  "
    "Experimental predictive maintenance research project"
)
