import streamlit as st

st.set_page_config(page_title='Дашборд курсовой работы | ТОБД', layout='wide')
from common import ROOT, CITIES, AIRPORT_LABELS, NAV, parquet, scoped, add_header
import views
from study_summary import render_summary

st.markdown('<style>' + (ROOT / 'assets' / 'style.css').read_text(encoding='utf-8') + '</style>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('### Aviation Analytics')
    st.markdown('Курсовая работа по ТОБД')
    st.divider()
    page = st.radio('Раздел', NAV, label_visibility='collapsed')
    st.divider()
    st.markdown('#### Фильтры')
    airports = st.multiselect('Аэропорты', list(CITIES), default=list(CITIES), format_func=lambda x: AIRPORT_LABELS[x], key='airports')
    years = st.multiselect('Годы', [2023, 2024, 2025], default=[2023, 2024, 2025], key='years')
    def reset_filters():
        st.session_state['airports'] = list(CITIES)
        st.session_state['years'] = [2023, 2024, 2025]
    st.button('Сбросить фильтры', on_click=reset_filters, use_container_width=True)


add_header(page)


if page == 'Итоги исследования':
    render_summary()
else:
    if not airports or not years:
        st.warning('Выберите хотя бы один аэропорт и год в боковой панели.')
        st.stop()
    try:
        day = scoped(parquet('fact_airport_day'), airports, years)
        dim = parquet('dim_airport')
    except (OSError, ImportError, ValueError) as err:
        st.error(f'Не удалось загрузить данные: {err}')
        st.stop()
    pages = {
        'Обзор': views.overview,
        'Сезонность': views.seasonality,
        'Операционная нагрузка': views.operations,
        'Маршруты и операторы': views.routes,
        'Внешние факторы': views.external_factors,
        'Прогнозирование': views.forecasting,
    }
    pages[page](day, dim, airports, years)
