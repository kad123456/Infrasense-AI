import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="InfraWatch AI",
    page_icon="🏗️",
    layout="wide"
)

# ---------------- MODERN UI ----------------
st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#020617,#0f172a,#020617);
color:white;
font-family: 'Inter', sans-serif;
}

section[data-testid="stSidebar"]{
background:linear-gradient(180deg,#020617,#0f172a);
border-right:1px solid rgba(255,255,255,0.05);
}

h1{
background: linear-gradient(90deg,#38bdf8,#60a5fa);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
font-weight:700;
}

div[data-testid="metric-container"]{
background: rgba(255,255,255,0.04);
border:1px solid rgba(255,255,255,0.08);
padding:18px;
border-radius:14px;
backdrop-filter: blur(10px);
box-shadow:0 4px 20px rgba(0,0,0,0.3);
}

.stButton>button{
background:linear-gradient(135deg,#2563eb,#06b6d4);
color:white;
border:none;
border-radius:10px;
padding:10px 18px;
font-weight:600;
}

.risk-high{
background:#ef4444;
padding:5px 12px;
border-radius:20px;
color:white;
font-weight:600;
}

.risk-med{
background:#f59e0b;
padding:5px 12px;
border-radius:20px;
color:white;
font-weight:600;
}

.risk-low{
background:#10b981;
padding:5px 12px;
border-radius:20px;
color:white;
font-weight:600;
}

hr{
border:0.5px solid rgba(255,255,255,0.08);
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("""
<h1>🏗️ InfraWatch AI</h1>
<p style='color:#94a3b8'>
AI powered Infrastructure Delay & Budget Overrun Prediction System
</p>
""", unsafe_allow_html=True)

# ---------------- SYNTHETIC DATA ----------------
def generate_data(n=1000):

    np.random.seed(42)

    df = pd.DataFrame({

        "project_name":[f"Project {i}" for i in range(n)],

        "project_type":np.random.choice(

        ["Highway","Metro Rail","Bridge","Tunnel","Airport"],n),

        "state":np.random.choice(

        ["Karnataka","Tamil Nadu","Delhi","Gujarat","Maharashtra"],n),

        "budget_utilised_pct":np.random.randint(30,110,n),

        "land_acquisition_pct":np.random.randint(20,100,n),

        "contractor_rating":np.random.uniform(1,5,n),

        "num_past_delays":np.random.randint(0,5,n),

        "timeline_buffer_mo":np.random.randint(0,12,n),

        "env_clearance_pct":np.random.randint(40,100,n),

        "funding_released_pct":np.random.randint(40,100,n),

        "revision_count":np.random.randint(0,4,n),

        "elapsed_pct":np.random.randint(10,100,n),

        "planned_duration_mo":np.random.randint(12,60,n),

        "sanctioned_budget_cr":np.random.randint(500,20000,n)

    })

    def risk(r):

        score=0

        if r.budget_utilised_pct>90: score+=25
        if r.land_acquisition_pct<60: score+=25
        if r.contractor_rating<2.5: score+=15
        if r.num_past_delays>2: score+=15
        if r.env_clearance_pct<50: score+=10

        if score>50: return "High"
        elif score>25: return "Medium"
        else: return "Low"

    df["risk_label"]=df.apply(risk,axis=1)

    return df


df = generate_data()

# ---------------- MODEL ----------------
features = [

"budget_utilised_pct",
"land_acquisition_pct",
"contractor_rating",
"num_past_delays",
"timeline_buffer_mo",
"env_clearance_pct",
"revision_count",
"funding_released_pct",
"elapsed_pct",
"planned_duration_mo"

]

X = df[features]

le = LabelEncoder()

y = le.fit_transform(df["risk_label"])

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

model = GradientBoostingClassifier()

model.fit(X_train,y_train)

# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown("## Navigate")

    page = st.radio("",[

        "📊 Dashboard",

        "🔌 Data Sources",

        "📋 Project Registry",

        "🔮 What-If Simulator",

        "👷 Contractor Profiles",

        "➕ Add New Project"

    ])

# ---------------- DASHBOARD ----------------
if page=="📊 Dashboard":

    st.subheader("Portfolio Risk Overview")

    high=len(df[df.risk_label=="High"])
    med=len(df[df.risk_label=="Medium"])
    low=len(df[df.risk_label=="Low"])

    c1,c2,c3,c4=st.columns(4)

    c1.metric("Total Projects",len(df))
    c2.metric("High Risk",high)
    c3.metric("Medium Risk",med)
    c4.metric("Low Risk",low)

    st.divider()

    col1,col2=st.columns(2)

    with col1:

        fig=px.pie(

        values=[high,med,low],

        names=["High","Medium","Low"],

        color=["High","Medium","Low"],

        color_discrete_map={

        "High":"#ef4444",

        "Medium":"#f59e0b",

        "Low":"#10b981"

        })

        st.plotly_chart(fig,use_container_width=True)

    with col2:

        fig=px.scatter(

        df,

        x="budget_utilised_pct",

        y="land_acquisition_pct",

        color="risk_label",

        size="sanctioned_budget_cr"

        )

        st.plotly_chart(fig,use_container_width=True)

    st.subheader("AI Feature Importance")

    fi_df=pd.DataFrame({

    "Feature":features,

    "Importance":model.feature_importances_

    })

    fig=px.bar(

    fi_df.sort_values("Importance"),

    x="Importance",

    y="Feature",

    orientation="h",

    color="Importance",

    color_continuous_scale="Blues"

    )

    st.plotly_chart(fig,use_container_width=True)

# ---------------- DATA SOURCE ----------------
elif page=="🔌 Data Sources":

    st.subheader("Upload CSV")

    file=st.file_uploader("Upload project data",type=["csv"])

    if file:

        user_df=pd.read_csv(file)

        st.success("Data loaded")

        st.dataframe(user_df)

# ---------------- REGISTRY ----------------
elif page=="📋 Project Registry":

    st.subheader("Project Registry")

    st.dataframe(df,use_container_width=True)

# ---------------- WHAT IF ----------------
elif page=="🔮 What-If Simulator":

    st.subheader("Simulate Risk")

    sample=df.iloc[0]

    land=st.slider("Land %",0,100,int(sample.land_acquisition_pct))

    budget=st.slider("Budget %",0,120,int(sample.budget_utilised_pct))

    rating=st.slider("Contractor rating",1.0,5.0,float(sample.contractor_rating))

    env=st.slider("Clearance %",0,100,int(sample.env_clearance_pct))

    input_df=pd.DataFrame([{

    "budget_utilised_pct":budget,

    "land_acquisition_pct":land,

    "contractor_rating":rating,

    "num_past_delays":1,

    "timeline_buffer_mo":5,

    "env_clearance_pct":env,

    "revision_count":1,

    "funding_released_pct":80,

    "elapsed_pct":50,

    "planned_duration_mo":36

    }])

    pred=le.inverse_transform(model.predict(input_df))[0]

    if pred=="High":

        st.error("High Risk")

    elif pred=="Medium":

        st.warning("Medium Risk")

    else:

        st.success("Low Risk")

# ---------------- CONTRACTOR ----------------
elif page=="👷 Contractor Profiles":

    contractor=pd.DataFrame({

    "Name":["L&T","NCC","Afcons","Shapoorji"],

    "Rating":[4.6,3.7,2.8,4.1],

    "On Time":[92,76,59,84],

    "Budget":[89,75,63,82]

    })

    fig=px.bar(contractor,x="Name",y="Rating")

    st.plotly_chart(fig,use_container_width=True)

# ---------------- ADD PROJECT ----------------
elif page=="➕ Add New Project":

    name=st.text_input("Project name")

    land=st.slider("Land %",0,100,50)

    rating=st.slider("Contractor rating",1.0,5.0,3.5)

    if st.button("Predict"):

        st.success("Project added")