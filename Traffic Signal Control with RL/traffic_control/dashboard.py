"""Optional Streamlit dashboard: streamlit run -m traffic_control.dashboard"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from traffic_control.env import TrafficEnv, EnvConfig
from traffic_control.controllers import FixedTimeController, ActuatedController

st.set_page_config(page_title="Adaptive Traffic Control", page_icon="🚦", layout="wide")
st.title("Intelligent Traffic Signal Control")
st.caption("Explore the queue simulator and compare classical signal controllers.")
with st.sidebar:
    controller_name=st.selectbox("Controller",["Fixed time","Actuated"])
    horizon=st.slider("Simulation duration (seconds)",120,1800,600,60)
    demand=st.slider("Arrival rate per approach",0.05,0.8,0.2,0.05)
    seed=st.number_input("Random seed",min_value=0,value=7)
    run=st.button("Run simulation",type="primary")

if run:
    env=TrafficEnv(EnvConfig(horizon=horizon,arrival_rates=(demand,)*4),seed=int(seed))
    controller=FixedTimeController() if controller_name=="Fixed time" else ActuatedController()
    obs,_=env.reset(seed=int(seed)); done=False; trace=[]
    while not done:
        obs,_,done,_,info=env.step(controller.act(env))
        trace.append({**info,"phase":env.phase,"north":int(env.queues[0]),"south":int(env.queues[1]),"east":int(env.queues[2]),"west":int(env.queues[3])})
    frame=pd.DataFrame(trace)
    a,b,c,d=st.columns(4)
    a.metric("Completed vehicles",f"{env.completed:,}")
    b.metric("Average wait",f"{env.metrics()['avg_wait']:.1f} s")
    c.metric("Average queue",f"{frame.queue_total.mean():.1f}")
    d.metric("Vehicles still queued",f"{int(env.queues.sum())}")
    st.subheader("Intersection")
    ns,ew=st.columns(2)
    ns.metric("North + South queue",int(env.queues[:2].sum()),"GREEN" if env.phase==0 else "RED")
    ew.metric("East + West queue",int(env.queues[2:].sum()),"GREEN" if env.phase==1 else "RED")
    st.subheader("Traffic over time")
    st.line_chart(frame.set_index("step")[["north","south","east","west"]])
    st.line_chart(frame.set_index("step")[["queue_total"]])
else:
    st.info("Choose a controller and run a seeded simulation. For policy training and evaluation, use the command line interface.")
