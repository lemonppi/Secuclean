"""Streamlit 공통 UI 도우미 (버전 차이를 흡수하고 차트 스타일을 통일)."""
import altair as alt
import pandas as pd
import streamlit as st


ACCENT = '#2DD4BF'
WARN = '#F59E0B'
BAD = '#F87171'
MUTED = '#94A3B8'
CLASS_COLORS = ['#94A3B8', '#2DD4BF', '#60A5FA', '#A78BFA', '#F472B6', '#F59E0B', '#34D399', '#F87171']


def table(df, height='auto', **kw):
    try:
        st.dataframe(df, hide_index=True, width='stretch', height=height, **kw)
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def chart(c):
    try:
        st.altair_chart(c, width='stretch')
    except TypeError:
        st.altair_chart(c, use_container_width=True)


def metrics(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        label, value = item[0], item[1]
        helptext = item[2] if len(item) > 2 else None
        delta = item[3] if len(item) > 3 else None
        col.metric(label, value, delta=delta, help=helptext, border=True, delta_color='normal')


def pct(x, digits=1):
    return '—' if x is None or pd.isna(x) else f'{x * 100:.{digits}f}%'


def heatmap(df, x, y, value, title='', domain=(0, 1), fmt='.2f', x_sort=None, y_sort=None, height=None):
    base = alt.Chart(df).encode(
        x=alt.X(f'{x}:N', sort=x_sort, title=None, axis=alt.Axis(labelAngle=-30, labelOverlap=False)),
        y=alt.Y(f'{y}:N', sort=y_sort, title=None, axis=alt.Axis(labelOverlap=False)))
    rect = base.mark_rect().encode(
        color=alt.Color(f'{value}:Q', scale=alt.Scale(scheme='tealblues', domain=list(domain)), legend=None),
        tooltip=[x, y, alt.Tooltip(f'{value}:Q', format=fmt)])
    text = base.mark_text(fontSize=11).encode(
        text=alt.Text(f'{value}:Q', format=fmt),
        color=alt.condition(f'datum.{value} > {(domain[0] + domain[1]) / 2}', alt.value('#F8FAFC'), alt.value('#0D1726')))
    h = height or max(200, 36 * df[y].nunique())
    return (rect + text).properties(title=title, height=h)


def bars(df, x, y, color=None, title='', fmt='.3f', horizontal=False, domain=None, sort=None, height=280, palette=None):
    enc_val = alt.Y(f'{y}:Q', title=None, scale=alt.Scale(domain=domain) if domain else alt.Undefined)
    enc_cat = alt.X(f'{x}:N', title=None, sort=sort, axis=alt.Axis(labelAngle=0, labelOverlap=False, labelLimit=140))
    if horizontal:
        enc_val = alt.X(f'{y}:Q', title=None, scale=alt.Scale(domain=domain) if domain else alt.Undefined)
        enc_cat = alt.Y(f'{x}:N', title=None, sort=sort)
    c = alt.Chart(df).mark_bar(cornerRadiusEnd=3).encode(
        enc_cat, enc_val,
        color=(alt.Color(f'{color}:N', title=None,
                         scale=alt.Scale(domain=list(palette), range=list(palette.values())) if palette else alt.Undefined)
               if color else alt.value(ACCENT)),
        tooltip=[x, alt.Tooltip(f'{y}:Q', format=fmt)] + ([color] if color else []))
    if color and not horizontal:
        c = c.encode(xOffset=alt.XOffset(f'{color}:N'))
    if color and horizontal:
        c = c.encode(yOffset=alt.YOffset(f'{color}:N'))
    return c.properties(title=title, height=height)


def confusion(cm, title='혼동행렬 (행: 실제, 열: 예측, 값: 실제 클래스 대비 비율)'):
    order = list(cm.index)
    norm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    long = norm.reset_index(names='actual').melt(id_vars='actual', var_name='predicted', value_name='ratio')
    long['count'] = cm.reset_index(names='actual').melt(id_vars='actual', value_name='count')['count'].to_numpy()
    base = alt.Chart(long).encode(x=alt.X('predicted:N', sort=order, title='예측',
                                          axis=alt.Axis(labelAngle=-30, labelOverlap=False)),
                                  y=alt.Y('actual:N', sort=order, title='실제', axis=alt.Axis(labelOverlap=False)))
    rect = base.mark_rect().encode(color=alt.Color('ratio:Q', scale=alt.Scale(scheme='tealblues', domain=[0, 1]),
                                                   legend=None),
                                   tooltip=['actual', 'predicted', 'count', alt.Tooltip('ratio:Q', format='.1%')])
    text = base.mark_text(fontSize=10).encode(text=alt.Text('ratio:Q', format='.0%'),
                                              color=alt.condition('datum.ratio > 0.5', alt.value('#F8FAFC'),
                                                                  alt.value('#0D1726')))
    return (rect + text).properties(title=title, height=max(300, 40 * len(order)))


def note(kind, text):
    {'error': st.error, 'warning': st.warning, 'info': st.info, 'success': st.success}[kind](text)


def palette(classes):
    base = ['#94A3B8', '#2DD4BF', '#60A5FA', '#A78BFA', '#F472B6', '#F59E0B', '#34D399', '#F87171',
            '#38BDF8', '#FB923C', '#C084FC', '#4ADE80', '#E879F9', '#FACC15', '#22D3EE', '#FDA4AF']
    return {c: base[i % len(base)] for i, c in enumerate(classes)}
