import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from i18n import translate

GREEN='#38d9a9'; GOLD='#f5bc64'; MUTED='#91a2b6'; BG='#111c29'; LINE='#8bb5a7'

def style(fig,height=400):
    fig.update_layout(template='plotly_dark',paper_bgcolor=BG,plot_bgcolor=BG,height=height,margin=dict(l=18,r=18,t=30,b=25),font=dict(color='#dbe5ef'),legend=dict(orientation='h',y=1.08),hoverlabel=dict(bgcolor='#172536'))
    return fig

def pitch(data=None, point=None, lang="en", half=False, density=False):
    t=lambda s:translate(s,lang)
    fig=go.Figure()
    for x in range(0,120,15):
        fig.add_shape(type='rect',x0=x,x1=x+15,y0=0,y1=80,line_width=0,fillcolor='#173d34' if x//15%2==0 else '#1c493d',layer='below')
    def rect(x0,y0,x1,y1):
        fig.add_shape(type='rect',x0=x0,x1=x1,y0=y0,y1=y1,line=dict(color=LINE,width=1.3))
    rect(0,0,120,80); rect(0,18,18,62);rect(102,18,120,62);rect(0,30,6,50);rect(114,30,120,50)
    rect(-2,36,0,44);rect(120,36,122,44)
    fig.add_shape(type='line',x0=60,x1=60,y0=0,y1=80,line=dict(color=LINE,width=1.3))
    fig.add_shape(type='circle',x0=50,x1=70,y0=30,y1=50,line=dict(color=LINE,width=1.3))
    # Penalty arcs: radius 10 in StatsBomb pitch units, outside each penalty area.
    arc_angle = np.arccos(6 / 10)
    theta = np.linspace(-arc_angle, arc_angle, 65)
    for center, direction in [(12, 1), (108, -1)]:
        xs = center + direction * 10 * np.cos(theta)
        ys = 40 + 10 * np.sin(theta)
        path = 'M ' + ' L '.join(f'{x:.6f},{y:.6f}' for x, y in zip(xs, ys))
        fig.add_shape(type='path', path=path, line=dict(color=LINE, width=1.3))
    fig.add_trace(go.Scatter(x=[12,60,108],y=[40]*3,mode='markers',marker=dict(size=4,color=LINE),showlegend=False,hoverinfo='skip'))
    if data is not None and density:
        counts, xe, ye = np.histogram2d(data.x, data.y, bins=[24,16], range=[[0,120],[0,80]])
        fig.add_trace(go.Heatmap(x=(xe[:-1]+xe[1:])/2,y=(ye[:-1]+ye[1:])/2,z=np.where(counts.T>0,counts.T,np.nan),colorscale="YlOrRd",opacity=.76,colorbar=dict(title=t("Shots")),hovertemplate="%{z} "+t("Shots")+"<extra></extra>"))
    if data is not None and not density:
        for outcome,name,color in [(0,'No goal',GOLD),(1,'Goal',GREEN)]:
            d=data[data.is_goal==outcome]
            if half: d=d[d.x>=60]
            # Stable row IDs, independent of filtering and trace ordering.
            sizes=7+11*d.statsbomb_xg.clip(0,1).fillna(0)
            fig.add_trace(go.Scattergl(x=d.x.tolist(),y=d.y.tolist(),mode='markers',name=t(name),marker=dict(size=sizes.tolist(),color=color,opacity=.65 if outcome==0 else .95,line=dict(width=.6,color='#122a25')),customdata=[[str(i)] for i in d.index],hoverinfo='none',selected=dict(marker=dict(opacity=1)),unselected=dict(marker=dict(opacity=.42))))
        fig.update_layout(clickmode='event+select',dragmode=False)
    if point is not None:
        x,y=point
        fig.add_trace(go.Scatter(x=[120,x,120],y=[36,y,44],mode='lines',fill='toself',fillcolor='rgba(56,217,169,.18)',line=dict(color=GREEN,width=1),showlegend=False,hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=[x],y=[y],mode='markers',marker=dict(size=16,color=GREEN,line=dict(color='white',width=2)),name=t('Shot')))
    style(fig,560 if point is None else 400)
    fig.update_xaxes(range=[59,124] if half else [-3,124],visible=False,fixedrange=True,constrain='domain')
    # StatsBomb origin is top-left: increasing y goes down the screen.
    fig.update_yaxes(range=[83,-3],visible=False,scaleanchor='x',scaleratio=1,fixedrange=True,constrain='domain')
    return fig

def comparison(data,group):
    d=(data.groupby(group).agg(Shots=('is_goal','size'),Goals=('is_goal','sum'),xG=('statsbomb_xg','sum')).reset_index())
    d['Goals minus xG']=d.Goals-d.xG
    d['Conversion %']=100*d.Goals/d.Shots
    return d

def bars(d,group,lang='en'):
    t=lambda s:translate(s,lang)
    d=d.copy(); d[group]=d[group].map(t)
    d=d.rename(columns={'Goals':t('Goals'),'xG':t('xG')})
    return style(px.bar(d,x=group,y=[t('Goals'),t('xG')],barmode='group',color_discrete_sequence=[GREEN,'#76a9fa'],labels={'value':t('Goals / xG'),'variable':t('Metric'),group:t(group)}))
