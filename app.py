from pathlib import Path
from hashlib import sha256
import base64
from shot_selection import selected_shot
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from sklearn.metrics import roc_curve
from model import train, predict, add_features, explain
from charts import pitch, comparison, bars, style, GREEN
from i18n import translate

# The shots dataset is derived from StatsBomb Open Data, prepared for the AI Prediction Lab.
# Data rights remain with the respective rights holders; this project does not license the dataset.
# Official source and attribution requirements: https://github.com/hudl/open-data
DATA_SOURCE = 'https://github.com/hudl/open-data'
LOGO_URL = 'https://raw.githubusercontent.com/hudl/public-images/HEAD/Login-Hudl-Statsbomb_darkmode.svg'
LOGO_PATH = Path(__file__).parent / 'assets' / 'statsbomb.svg'

st.set_page_config(page_title='Football xG Analytics', page_icon='⚽', layout='wide')
with st.sidebar:
    language=st.radio('Language / اللغة',['English','العربية'],horizontal=True,key='language')
lang='ar' if language=='العربية' else 'en'
t=lambda s:translate(s,lang)

def canonical_choice(value, options, default):
    if value in options:
        return value
    for option in options:
        if value == translate(option, 'ar') or value == translate(option, 'en'):
            return option
    return default

# A browser-native range input in an isolated, explicitly LTR iframe.
# Its value and colored track use the same coordinate system in either language.
_range_control = components.declare_component(
    'xg_ltr_range', path=str(Path(__file__).parent / 'slider_component')
)
def numeric_slider(label, minimum, maximum, initial, step=1, *, key):
    value = _range_control(
        label=label, min_value=minimum, max_value=maximum,
        initial=initial, step=step, lang=lang,
        decimals=2 if isinstance(initial, float) else 0,
        key='ltr_range_' + key, default=initial,
    )
    value = min(maximum, max(minimum, float(value)))
    return float(value) if isinstance(initial, float) else int(value)
rtl='''[data-testid="stMarkdownContainer"], [data-testid="stMetricLabel"], [data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"] {direction:rtl;text-align:right;}''' if lang=='ar' else ''
st.markdown('''<style>
.block-container {padding-top: 4.8rem; padding-bottom:3rem;max-width: 1550px;}
[data-testid="stSidebar"] {min-width: 290px;}
[data-testid="stMetric"] {background:#142130;border:1px solid #263b4d;border-radius:14px;padding:18px;}
[data-testid="stMetricValue"] {color:#38d9a9;}
.hero {border-bottom:1px solid #263b4d;padding:4px 0 16px;margin:0 0 20px;}
.brand {color:#38d9a9;font-weight:700;letter-spacing:.13em;font-size:.8rem;}
.hero h1 {font-size:clamp(1.6rem,3vw,2.6rem);padding:.45rem 0;color:#f1f5f9;line-height:1.2;}
.hero p {color:#b9c9d5;margin:0;}
''' + rtl + '</style>',unsafe_allow_html=True)
@st.cache_data
def load_data():
    return pd.read_csv(Path(__file__).parent/'data'/'shots.csv')
@st.cache_resource
def load_model():
    return train(load_data())
try:
    df=load_data()
except FileNotFoundError:
    st.error('ملف البيانات غير موجود: data/shots.csv' if lang=='ar' else 'Data file not found: data/shots.csv');st.stop()
st.markdown(f'<div class="hero" dir="{"rtl" if lang=="ar" else "ltr"}"><h1>{t("Football xG Analytics")}</h1></div>',unsafe_allow_html=True)
with st.sidebar:
    st.header(t('Filters'))
    tournament_options=['All tournaments']+sorted(df.tournament.unique())
    tournament=canonical_choice(st.selectbox(t('Tournament'),tournament_options,format_func=t,key='tournament_'+lang),tournament_options,'All tournaments')
    subset=df if tournament=='All tournaments' else df[df.tournament==tournament]
    team_options=['All teams']+sorted(subset.team.unique())
    team=canonical_choice(st.selectbox(t('Team'),team_options,format_func=t,key='team_'+lang),team_options,'All teams')
    if team!='All teams': subset=subset[subset.team==team]
    outcome_options=['All shots','Goal','No goal']
    outcome=canonical_choice(st.radio(t('Shot outcome (map only)'),outcome_options,format_func=t,key='outcome_'+lang),outcome_options,'All shots')
    st.divider()
    # Official provider attribution; the logo is not the project's own brand.
    logo_src = LOGO_URL
    if LOGO_PATH.is_file():
        logo_src = 'data:image/svg+xml;base64,' + base64.b64encode(LOGO_PATH.read_bytes()).decode('ascii')
    st.markdown(f'<a href="{DATA_SOURCE}" target="_blank" rel="noopener noreferrer"><img src="{logo_src}" alt="StatsBomb" style="width:155px;max-width:100%;height:auto;"></a>', unsafe_allow_html=True)
    st.markdown(f'[{t("Data source: StatsBomb")}]({DATA_SOURCE})')
# Outcome filter affects the map only: conversion and totals remain meaningful.
shot_subset=subset if outcome=='All shots' else subset[subset.is_goal==int(outcome=='Goal')]
overview,players,prediction,evaluation=st.tabs([t(v) for v in ['Overview','Players & teams','Shot Simulator','Model evaluation']])
def interactive_shot_map(data, key, half=False, density=False):
    fig=pitch(data,lang=lang,half=half,density=density)
    if density:
        st.plotly_chart(fig,use_container_width=True,key=key+'_density')
        return
    # Reset selection when data, language, or pitch view changes.
    fingerprint=sha256(data.index.to_numpy().tobytes()).hexdigest()[:16]
    chart_key=f'{key}_{fingerprint}_{lang}_{half}'
    st.caption(t('Click a shot to view its details.'))
    event=st.plotly_chart(fig,use_container_width=True,key=chart_key,on_select='rerun',selection_mode='points')
    visible=data[data.x>=60] if half else data
    shot=selected_shot(event,visible)
    if shot is None:
        return
    with st.container(border=True):
        st.subheader(t('Shot details'))
        st.markdown('**'+str(shot.player)+'**')
        a,b,c,d=st.columns(4)
        a.metric(t('Team'),t(shot.team))
        b.metric(t('Minute'),f'{int(shot.minute)}′' if pd.notna(shot.minute) else '—')
        c.metric(t('Shot outcome'),('🟢 '+t('Goal')) if shot.is_goal==1 else ('🟠 '+t('No goal')))
        d.metric(t('Shot xG'),f'{shot.statsbomb_xg:.3f}')
        match, distance = st.columns([2,1])
        match_name = str(shot['match']) if pd.notna(shot['match']) else '—'
        if lang == 'ar':
            match_name = ' ضد '.join(t(team_name) for team_name in match_name.split(' vs '))
        match.caption(t('Match'))
        match.write(match_name)
        distance.caption(t('Distance to goal (pitch units)'))
        # Distance to the center of goal, in the original coordinate system.
        distance_value = np.hypot(120 - shot.x, 40 - shot.y)
        distance.write(f'{distance_value:.1f}' if np.isfinite(distance_value) else '—')
        st.caption(t('Shot type')+': '+t(shot.shot_type)+'  ·  '+t('Tournament')+': '+t(shot.tournament))

with overview:
    if subset.empty: st.info(t('No matching shots. Change the filters.'))
    else:
        metrics=[('Shots',f'{len(subset):,}'),('Goals',f'{subset.is_goal.sum():,}'),('StatsBomb xG',f'{subset.statsbomb_xg.sum():,.2f}'),('Conversion',f'{subset.is_goal.mean():.1%}')]
        for c,(label,value) in zip(st.columns(4),metrics): c.metric(t(label),value)
        st.subheader(t('Shot map'))
        a,b=st.columns(2)
        mode=a.radio(t('Map mode'),['Points','Density'],format_func=t,horizontal=True,key='map_mode_'+lang)
        view=b.radio(t('Pitch view'),['Full pitch','Attacking half'],index=1,format_func=t,horizontal=True,key='pitch_view_'+lang)
        mode=canonical_choice(mode,['Points','Density'],'Points')
        view=canonical_choice(view,['Full pitch','Attacking half'],'Attacking half')
        interactive_shot_map(shot_subset,'main_map',half=view=='Attacking half',density=mode=='Density')
        st.caption(t('Color = shot count.' if mode=='Density' else 'Marker size = xG.'))
        st.subheader(t('Goals vs xG by tournament'))
        st.plotly_chart(bars(comparison(subset,'tournament'),'tournament',lang),use_container_width=True,key='tournament_chart')
with players:
    if subset.empty: st.info(t('No matching shots. Change the filters.'))
    else:
        a,b,c=st.columns(3)
        kind=a.radio(t('Compare by'),['player','team'],format_func=lambda v:t(v) if lang=='ar' else v.title(),horizontal=True,key='compare_'+lang)
        kind=canonical_choice(kind,['player','team'],'player')
        with b:
            minimum=numeric_slider(t('Minimum shots'),1,50,10,key='minimum')
        rank=c.selectbox(t('Rank by'),['Goals','xG','Goals minus xG','Conversion %','Shots'],format_func=t,key='rank_'+lang)
        rank=canonical_choice(rank,['Goals','xG','Goals minus xG','Conversion %','Shots'],'Goals')
        d=comparison(subset,kind).query('Shots >= @minimum').sort_values(rank,ascending=False)
        if d.empty: st.info(t('No groups meet the minimum.'))
        else:
            st.plotly_chart(bars(d.head(10),kind,lang),use_container_width=True,key='comparison_chart')
            display=d.copy();display[kind]=display[kind].map(t)
            st.dataframe(display.round(2).rename(columns=t),hide_index=True,use_container_width=True)
        if kind=='player':
            names=sorted(subset.player.dropna().unique())
            name=st.selectbox(t('Player'),names,key='player_'+lang)
            name=canonical_choice(name,names,names[0] if names else None)
            interactive_shot_map(subset[subset.player==name],'player_map',half=True)
with prediction:
    st.subheader(t('Shot settings'))
    st.caption(t('Pitch coordinates: 120 × 80 (not meters).'))
    left,right=st.columns([1,1.4])
    def category(label,col,default):
        values=sorted(df[col].dropna().unique())
        return canonical_choice(st.selectbox(t(label),values,index=values.index(default),format_func=t,key=col+'_'+lang),values,default)
    with left:
        x=numeric_slider(t('X coordinate (towards goal)'),0.,120.,105.,.5,key='x')
        y=numeric_slider(t('Y coordinate'),0.,80.,40.,.5,key='y')
        body=category('Body part','body_part','Right Foot');shot_type=category('Shot type','shot_type','Open Play')
        technique=category('Technique','technique','Normal');pattern=category('Play pattern','play_pattern','Regular Play')
        defenders=numeric_slider(t('Defenders in the way'),0,7,1,key='defenders')
        pressure=st.checkbox(t('Under pressure'),key='pressure');first=st.checkbox(t('First time'),key='first');one=st.checkbox(t('One on one'),key='one')
    if shot_type=='Penalty' and (x!=108 or y!=40): st.warning(t('Standard penalty location: X=108, Y=40. Other locations may be unreliable.'))
    if x<df.x.min(): st.warning(t('Location outside the observed data range.'))
    shot=dict(x=x,y=y,body_part=body,shot_type=shot_type,technique=technique,play_pattern=pattern,defenders_in_way=defenders,under_pressure=int(pressure),first_time=int(first),one_on_one=int(one))
    model,test,scores=load_model(); probability=predict(model,shot);geom=add_features(pd.DataFrame([shot])).iloc[0]
    with right:
        st.metric(t('Scoring probability'),f'{probability:.1%}');st.progress(probability)
        a,b=st.columns(2);a.metric(t('Distance (coordinate units)'),f'{geom.distance:.1f}');b.metric(t('Goal angle'),f'{geom.angle:.1f}°')
        st.plotly_chart(pitch(point=(x,y),lang=lang,half=x>=60),use_container_width=True,key='prediction_map')
        st.caption(t('Estimated probability; unusual inputs may be unreliable.'))
    st.subheader(t('Shot analysis'))
    baseline,contrib=explain(model,shot,df)
    contrib=contrib.loc[contrib.abs().sort_values().index]
    fig=go.Figure(go.Bar(x=contrib.values,y=[t(v) for v in contrib.index],orientation='h',marker_color=[GREEN if v>=0 else '#f87171' for v in contrib],hovertemplate='%{x:+.3f}<extra></extra>'))
    fig.update_xaxes(title=t('Contribution (log-odds)'),zeroline=True,zerolinecolor='#cbd5e1');fig.update_layout(margin=dict(l=100))
    st.plotly_chart(style(fig,430),use_container_width=True,key='explain_chart')
    st.caption(t('Green: positive · Red: negative · Relative to average training features (log-odds).'))
    with st.expander(t('Technical details')):
        a,b=st.columns(2);a.metric(t('Reference score'),f'{baseline:.3f}');b.metric(t('Shot score'),f'{baseline+contrib.sum():.3f}')
        st.caption(t('Contributions are not probability changes or causal effects.'))
with evaluation:
    model,test,scores=load_model();st.subheader(t('Held-out test performance'))
    a,b,c=st.columns(3);a.metric(t('Our ROC AUC'),f'{scores.loc["Our model","ROC AUC"]:.3f}');b.metric(t('StatsBomb ROC AUC'),f'{scores.loc["StatsBomb","ROC AUC"]:.3f}');c.metric(t('Test shots'),f'{len(test):,}')
    st.dataframe(scores.round(4).rename(index=t,columns=t),use_container_width=True)
    fig=go.Figure()
    for name,col,color in [('Our model','our_xg',GREEN),('StatsBomb','statsbomb_xg','#76a9fa')]:
        fpr,tpr,_=roc_curve(test.is_goal,test[col]);fig.add_trace(go.Scatter(x=fpr,y=tpr,name=t(name),line=dict(color=color)))
    fig.add_trace(go.Scatter(x=[0,1],y=[0,1],name=t('Chance'),line=dict(color='#8493a6',dash='dash')))
    fig.update_xaxes(title=t('False positive rate'));fig.update_yaxes(title=t('True positive rate'))
    st.plotly_chart(style(fig),use_container_width=True,key='roc_chart')
    with st.expander(t('Model information')):
        settings=[('Model','Logistic Regression'),('Evaluation split','80 / 20'),('Split method','Stratified by outcome (shot level)'),('Random state','42'),('Regularization (C)','10'),('Class weight','None'),('Simulator training','Full dataset')]
        st.dataframe(pd.DataFrame([(t(k),t(v)) for k,v in settings],columns=[t('Parameter'),t('Value')]),hide_index=True,use_container_width=True)
        st.caption(t('The simulator is fitted on all data after evaluation on a separate test set.'))
        st.caption(t('Shots from the same match may occur in both training and test sets.'))
        st.caption(t('ROC AUC: higher is better. Brier score and log loss: lower is better.'))
