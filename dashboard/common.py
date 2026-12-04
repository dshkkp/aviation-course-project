from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

CITIES = {'EHAM':'Амстердам','LEMD':'Мадрид','LFPG':'Париж','LIRF':'Рим','LSZH':'Цюрих'}
AIRPORT_LABELS = {k: f'{v} · {k}' for k, v in CITIES.items()}
COLORS = {'EHAM':'#1F77B4','LEMD':'#FF7F0E','LFPG':'#9467BD','LIRF':'#2CA02C','LSZH':'#D62728'}
MONTHS = ['Янв','Фев','Мар','Апр','Май','Июн','Июл','Авг','Сен','Окт','Ноя','Дек']
WEEK = ['Пн','Вт','Ср','Чт','Пт','Сб','Вс']
WEATHER = {
    'temperature_2m_mean':'Температура, °C',
    'precipitation_sum':'Осадки, мм',
    'wind_speed_10m_max':'Макс. скорость ветра, км/ч',
    'wind_gusts_10m_max':'Порывы ветра, км/ч'
}
NAV = [
    'Обзор', 'Сезонность', 'Операционная нагрузка', 'Маршруты и операторы',
    'Внешние факторы', 'Прогнозирование', 'Итоги исследования'
]

@st.cache_data(show_spinner=False)
def parquet(name: str) -> pd.DataFrame:
    df = pd.read_parquet(PROJECT_ROOT / 'data' / 'processed' / f'{name}.parquet')
    for c in ('date', 'month'):
        if c in df.columns and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_datetime(df[c])
    return df

@st.cache_data(show_spinner=False)
def csv(name: str) -> pd.DataFrame:
    df = pd.read_csv(PROJECT_ROOT / 'results' / '2_4' / f'{name}.csv')
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    return df


def number(v, n=0):
    if pd.isna(v):
        return '—'
    return f'{v:,.{n}f}'.replace(',', ' ').replace('.', ',')


def chart(fig, height=380, x=None, y=None, legend_top=True):
    fig.update_layout(
        template='plotly_white',
        height=height,
        margin=dict(l=45, r=24, t=26, b=55),
        font=dict(family='Arial', size=13, color='#1C2733'),
        paper_bgcolor='white', plot_bgcolor='white',
        hoverlabel=dict(bgcolor='white', font_color='#1C2733'),
        legend=dict(
            orientation='h' if legend_top else 'v',
            y=-0.20 if legend_top else 1,
            yanchor="top",
            x=0,
            title_text=''
        )
    )
    legend_count = sum(t.showlegend is not False for t in fig.data)
    if legend_count > 1:
        fig.update_layout(margin=dict(l=45, r=24, t=26, b=110), legend=dict(y=-0.26))
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor='#E7EDF3', zeroline=False, automargin=True)
    if x is not None:
        fig.update_xaxes(title=x)
    if y is not None:
        fig.update_yaxes(title=y)
    st.plotly_chart(fig, use_container_width=True, theme=None, config={'displaylogo': False, 'modeBarButtonsToRemove': ['lasso2d', 'select2d']})


def block(title, subtitle=None):
    st.markdown(f'### {title}')
    if subtitle:
        st.markdown(f'<div class="section-note">{subtitle}</div>', unsafe_allow_html=True)


def table(df, name=None):
    st.dataframe(df, hide_index=True, use_container_width=True)
    if name:
        st.download_button('Скачать CSV', df.to_csv(index=False).encode('utf-8-sig'), file_name=name, mime='text/csv', key=name)


def scoped(df, airports, years=None, date_col='date'):
    out = df[df['airport_icao'].isin(airports)].copy()
    if years is not None and date_col in out.columns:
        out = out[out[date_col].dt.year.isin(years)]
    return out


def metric_rows(pred_df):
    rows = []
    for name, pred_col, peak_col in [
        ('Seasonal Naive', 'baseline_pred', 'baseline_peak'),
        ('CatBoost A', 'catboost_pred', 'catboost_peak')
    ]:
        y = pred_df['flight_movements'].to_numpy(float)
        v = pred_df[pred_col].to_numpy(float)
        a = pred_df['actual_peak'].astype(bool).to_numpy()
        b = pred_df[peak_col].astype(bool).to_numpy()
        tp = (a & b).sum(); fn = (a & ~b).sum(); fp = (~a & b).sum()
        rows.append({
            'Модель': name,
            'MAE': np.mean(np.abs(y - v)),
            'RMSE': np.sqrt(np.mean((y - v) ** 2)),
            'sMAPE (%)': 100 * np.mean(np.divide(2 * np.abs(y - v), np.abs(y) + np.abs(v), out=np.zeros_like(y), where=(np.abs(y) + np.abs(v)) != 0)),
            'Recall': tp / (tp + fn) if tp + fn else np.nan,
            'Precision': tp / (tp + fp) if tp + fp else np.nan,
            'F1': 2 * tp / (2 * tp + fn + fp) if 2 * tp + fn + fp else np.nan,
        })
    return pd.DataFrame(rows)


def add_header(page_name):
    st.title(page_name)


