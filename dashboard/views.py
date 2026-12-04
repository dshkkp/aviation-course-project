from html import escape
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import CITIES, AIRPORT_LABELS, COLORS, MONTHS, WEEK, WEATHER, parquet, csv, number, chart, block, table, scoped, metric_rows

def overview(day, dim, airports, years):
    st.markdown('**Тема курсовой:** Исследование глобальных данных авиаперевозок для обнаружения сезонных и операционных паттернов.')
    st.write('Пиксаева Дарья Егоровна, ИД24-1, Финансовый университет')
    st.write('Цель: выявить устойчивые закономерности нагрузки аэропортов и оценить возможности прогнозирования суточной интенсивности движений.')
    total = day['flight_movements'].sum()
    arrivals_share = 100 * day['arrivals'].sum() / max(day['flight_movements'].sum(), 1)
    departures_share = 100 * day['departures'].sum() / max(day['flight_movements'].sum(), 1)
    cols = st.columns(5)
    metrics = [
        ('Аэропорты', number(day['airport_icao'].nunique())),
        ('Всего движений', number(total)),
        ('Движений в день', number(day['flight_movements'].mean(), 1)),
        ('Доля прилётов', number(arrivals_share, 1) + '%'),
        ('Доля вылетов', number(departures_share, 1) + '%'),
    ]
    for col, (label, value) in zip(cols, metrics):
        with col:
            st.markdown(
                f'<div class="overview-metric"><div class="overview-metric-label">{escape(label)}</div>'
                f'<div class="overview-metric-value">{escape(value)}</div></div>',
                unsafe_allow_html=True,
            )
    st.write('Движение — международный прилёт или вылет. Сумма движений по аэропортам не равна числу уникальных рейсов. Среднее число движений в день рассчитано на один аэропорт за наблюдавшийся день.')

    avg_load = day.groupby('airport_icao', as_index=False)['flight_movements'].mean().rename(columns={'flight_movements': 'Нагрузка'})
    dim_map = dim.merge(avg_load, on='airport_icao', how='inner')
    dim_map['Город'] = dim_map['airport_icao'].map(CITIES)
    fig_map = px.scatter_geo(dim_map, lat='latitude_deg', lon='longitude_deg', text='airport_icao', size='Нагрузка',
                             color='airport_icao', color_discrete_map=COLORS, hover_name='Город',
                             hover_data={'Нагрузка': ':.1f', 'latitude_deg': False, 'longitude_deg': False, 'airport_icao': False},
                             size_max=28)
    fig_map.update_traces(textposition='top center')
    fig_map.update_geos(scope='europe', projection_type='natural earth', showland=True, landcolor='#E9EFF4',
                        showocean=True, oceancolor='#F6FBFF', showcountries=True, countrycolor='white',
                        lataxis_range=[35, 57], lonaxis_range=[-14, 24], bgcolor='white')

    fig_bar = px.bar(avg_load.sort_values('Нагрузка', ascending=True), x='Нагрузка', y='airport_icao',
                     orientation='h', color='airport_icao', color_discrete_map=COLORS, text='Нагрузка')
    fig_bar.update_traces(texttemplate='%{text:.1f}', showlegend=False)

    col1, col2 = st.columns([1.15, 1])
    with col1:
        with st.container(border=True):
            block('География исследования', 'Размер маркера соответствует средней суточной нагрузке выбранных аэропортов.')
            chart(fig_map, 430)
    with col2:
        with st.container(border=True):
            block('Сравнение аэропортов', 'Показано среднее количество международных движений за наблюдавшийся день.')
            chart(fig_bar, 430, 'Движений в день', 'Аэропорт')

    month_line = day.assign(period=day['date'].dt.to_period('M').dt.to_timestamp())
    month_line = month_line.groupby(['airport_icao', 'period'], as_index=False)['flight_movements'].mean()
    fig_line = go.Figure()
    for a, g in month_line.groupby('airport_icao'):
        g = g.set_index('period').reindex(pd.date_range(g.period.min(), g.period.max(), freq='MS'))
        fig_line.add_scatter(x=g.index, y=g['flight_movements'], name=a, mode='lines+markers', line=dict(color=COLORS[a]), connectgaps=False)
    with st.container(border=True):
        block('Динамика нагрузки', 'Среднее суточное количество движений по календарным месяцам.')
        chart(fig_line, 380, 'Месяц', 'Движений в день')


def seasonality(day, dim, airports, years):
    airport_focus = st.selectbox('Аэропорт', airports, format_func=lambda x: AIRPORT_LABELS[x], key='season_airport')
    mode = st.radio('Шкала', ['Относительная нагрузка', 'Движений в день'], horizontal=True)
    month_df = day.assign(year=day['date'].dt.year, month_num=day['date'].dt.month)
    month_df = month_df.groupby(['airport_icao', 'year', 'month_num'], as_index=False)['flight_movements'].mean()
    month_df['relative'] = month_df['flight_movements'] / month_df.groupby(['airport_icao', 'year'])['flight_movements'].transform('mean')
    plot_df = month_df[month_df['airport_icao'] == airport_focus].copy()
    plot_df['Год'] = plot_df['year'].astype(str)
    ycol = 'relative' if mode == 'Относительная нагрузка' else 'flight_movements'
    fig_profile = px.line(plot_df, x='month_num', y=ycol, color='Год', markers=True,
                          color_discrete_map={'2023':'#1F77B4','2024':'#FF7F0E','2025':'#2CA02C'})
    fig_profile.update_xaxes(tickmode='array', tickvals=list(range(1, 13)), ticktext=MONTHS)
    if ycol == 'relative':
        fig_profile.add_hline(y=1, line_dash='dot', line_color='#7F8D99')
    with st.container(border=True):
        block('Сезонный профиль выбранного аэропорта', 'Сравнение месяцев в разные годы. В относительной шкале 1 — средняя нагрузка месячного профиля соответствующего года.')
        chart(fig_profile, 400, 'Месяц', mode)

    heat_df = month_df.copy()
    heat_df['month_label'] = heat_df['month_num'].map(dict(zip(range(1, 13), MONTHS)))
    pivot = heat_df.pivot_table(index='airport_icao', columns='month_label', values='flight_movements', aggfunc='mean').reindex(index=airports, columns=MONTHS)
    with st.container(border=True):
        block('Средняя нагрузка по месяцам', 'Тепловая карта показывает среднее число движений за день по месяцам за выбранные годы.')
        fig_heat = px.imshow(pivot, aspect='auto', text_auto='.0f', color_continuous_scale='Blues', labels={'x': 'Месяц', 'y': 'Аэропорт', 'color': 'Движений в день'})
        chart(fig_heat, 320)

    cons = csv('seasonal_consistency').query('airport_icao in @airports').copy()
    cons['airport_icao'] = cons['airport_icao'].map(lambda x: AIRPORT_LABELS.get(x, x))
    stat = csv('statistical_seasonality').query('Аэропорт in @airports').copy()
    stat['Аэропорт'] = stat['Аэропорт'].map(lambda x: AIRPORT_LABELS.get(x, x))
    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            block('Повторяемость сезонности', 'Корреляции месячных профилей за 2023–2025 годы. Годовой фильтр не меняет этот эксперимент.')
            table(cons[['airport_icao', 'corr_2023_2024', 'corr_2023_2025', 'corr_2024_2025']].round(2).rename(columns={'airport_icao':'Аэропорт', 'corr_2023_2024':'2023–2024', 'corr_2023_2025':'2023–2025', 'corr_2024_2025':'2024–2025'}))
    with c2:
        with st.container(border=True):
            block('Статистическая проверка', 'Проверка за 2023–2025 годы, скорректированные p-value (BH), уровень значимости 0,05.')
            table(stat[['Аэропорт','p_календарь_BH','p_месяц_BH','p_день_недели_BH','Решение']].assign(**{k: stat[k].map(lambda v: f'{v:.2e}') for k in ['p_календарь_BH','p_месяц_BH','p_день_недели_BH']}).rename(columns={'p_календарь_BH':'p по календарю', 'p_месяц_BH':'p по месяцу', 'p_день_недели_BH':'p по дню недели'}))


def operations(day, dim, airports, years):
    airport_focus = st.selectbox('Аэропорт', airports, format_func=lambda x: AIRPORT_LABELS[x], key='oper_airport')
    selected_day = day[day['airport_icao'] == airport_focus].copy()
    selected_day['weekday_num'] = selected_day['date'].dt.dayofweek
    weekday_plot = selected_day.groupby('weekday_num', as_index=False)['flight_movements'].mean()
    weekday_plot['weekday'] = weekday_plot['weekday_num'].map(dict(enumerate(WEEK)))
    fig_week = px.bar(weekday_plot, x='weekday', y='flight_movements', category_orders={'weekday': WEEK}, color_discrete_sequence=['#1F77B4'])

    raw = scoped(parquet('fact_airport_hour'), [airport_focus], years)

    hour_plot = raw.groupby('hour')['flight_movements'].sum().reindex(range(24), fill_value=0).div(selected_day['date'].nunique()).rename('mean_movements').reset_index()
    fig_hour = px.line(hour_plot, x='hour', y='mean_movements', markers=True, color_discrete_sequence=['#2CA02C'])
    raw['weekday_num'] = raw['date'].dt.dayofweek
    counts = selected_day.groupby('weekday_num')['date'].nunique()
    heat = raw.groupby(['weekday_num', 'hour'])['flight_movements'].sum().unstack().reindex(index=range(7), columns=range(24)).fillna(0)
    pivot = heat.div(counts, axis=0)
    pivot.index = WEEK

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            block('Нагрузка по дням недели', 'Среднее количество движений в выбранном аэропорту.')
            chart(fig_week, 340, 'День недели', 'Движений в день')
    with col2:
        with st.container(border=True):
            block('Почасовой профиль', 'Среднее за каждый час в расчёте на наблюдавшийся день. Время исходных данных OPDI.')
            chart(fig_hour, 340, 'Час', 'Движений в час')

    with st.container(border=True):
        block('Матрица «день недели × час»', 'Среднее число движений за час для каждого дня недели. Время исходных данных OPDI.')
        fig = px.imshow(pivot, aspect='auto', color_continuous_scale='Blues', text_auto='.1f', labels={'x': 'Час', 'y': 'День недели', 'color': 'Движений в час'})
        chart(fig, 360, 'Час', 'День недели')

    oper = csv('statistical_operational').query('Аэропорт in @airports').copy()
    oper['Аэропорт'] = oper['Аэропорт'].map(lambda x: AIRPORT_LABELS.get(x, x))
    with st.container(border=True):
        block('Статистическая значимость дополнительных операционных признаков', 'Совместная проверка количества операторов и направлений за предыдущий день, 2023–2025 годы; годовой фильтр не применяется.')
        table(oper[['Аэропорт','Прирост_R2','p_BH','Решение']].assign(p_BH=oper['p_BH'].map(lambda v: f'{v:.2e}'), Прирост_R2=oper['Прирост_R2'].round(4)))


def routes(day, dim, airports, years):
    airport_focus = st.selectbox('Аэропорт', airports, format_func=lambda x: AIRPORT_LABELS[x], key='route_airport')
    top_n = st.slider('Количество позиций', 5, 15, 10)
    route_month = scoped(parquet('fact_route_month'), [airport_focus], years, 'month')
    op_month = scoped(parquet('fact_operator_month'), [airport_focus], years, 'month')

    routes = route_month.groupby('counterpart_icao', as_index=False)['flight_movements'].sum().nlargest(top_n, 'flight_movements')
    ops = op_month.groupby('icao_operator', as_index=False)['flight_movements'].sum().nlargest(top_n, 'flight_movements')

    if not routes.empty:
        ref = parquet('airports_reference')
        dim_one = dim[dim['airport_icao'] == airport_focus].iloc[0]
        map_df = routes.merge(ref, left_on='counterpart_icao', right_on='ident', how='left')
        fig = go.Figure()
        for _, row in map_df.dropna(subset=['latitude_deg', 'longitude_deg']).iterrows():
            fig.add_trace(go.Scattergeo(
                lat=[dim_one['latitude_deg'], row['latitude_deg']],
                lon=[dim_one['longitude_deg'], row['longitude_deg']],
                mode='lines', showlegend=False,
                line=dict(width=1 + 4 * row['flight_movements'] / map_df['flight_movements'].max(), color='#77A9C9'),
                hoverinfo='skip'
            ))
        fig.add_trace(go.Scattergeo(lat=map_df['latitude_deg'], lon=map_df['longitude_deg'], text=map_df['counterpart_icao'],
                                    mode='markers+text', textposition='top center', marker=dict(size=7, color='#1F77B4'),
                                    customdata=np.stack([map_df['counterpart_icao'], map_df['flight_movements']], axis=1),
                                    hovertemplate='%{customdata[0]}<br>%{customdata[1]} движений<extra></extra>', showlegend=False))
        fig.add_trace(go.Scattergeo(lat=[dim_one['latitude_deg']], lon=[dim_one['longitude_deg']], text=[airport_focus],
                                    mode='markers+text', textposition='bottom center', marker=dict(size=14, color='#FF7F0E'), showlegend=False))
        fig.update_geos(projection_type='natural earth', showland=True, landcolor='#E9EFF4', showocean=True, oceancolor='#F6FBFF',
                        showcountries=True, countrycolor='white', fitbounds='locations', bgcolor='white')
        with st.container(border=True):
            block('Основные международные направления', 'Ширина линии соответствует количеству движений. Линии показывают связи аэропортов, а не траектории полётов.')
            chart(fig, 470)

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            block('Топ маршрутов', 'Количество движений по основным направлениям.')
            fig_r = px.bar(routes.sort_values('flight_movements'), x='flight_movements', y='counterpart_icao', orientation='h', color_discrete_sequence=['#1F77B4'])
            chart(fig_r, max(320, top_n * 24 + 80), 'Движений', 'ICAO')
    with col2:
        with st.container(border=True):
            block('Топ операторов', 'Наиболее активные авиаперевозчики выбранного аэропорта.')
            fig_o = px.bar(ops.sort_values('flight_movements'), x='flight_movements', y='icao_operator', orientation='h', color_discrete_sequence=['#2CA02C'])
            chart(fig_o, max(320, top_n * 24 + 80), 'Движений', 'ICAO')


def external_factors(day, dim, airports, years):
    tab1, tab2 = st.tabs(['Погодные факторы', 'Процентные ставки'])
    with tab1:
        metric = st.selectbox('Погодный показатель', list(WEATHER), format_func=lambda x: WEATHER[x])
        weather_data = day.copy()
        weather_data['month_period'] = weather_data['date'].dt.to_period('M')
        for col in ['flight_movements', metric]:
            weather_data[col + '_dev'] = weather_data[col] - weather_data.groupby(['airport_icao', 'month_period'])[col].transform('mean')
        matrix = pd.DataFrame([
            {'Аэропорт': AIRPORT_LABELS[a], 'Без учёта сезонности': g['flight_movements'].corr(g[metric]),
             'После учёта сезонности': g['flight_movements_dev'].corr(g[metric + '_dev'])}
            for a, g in weather_data.groupby('airport_icao')
        ]).set_index('Аэропорт').reindex([AIRPORT_LABELS[a] for a in airports])
        with st.container(border=True):
            block('Корреляция с интенсивностью движений', 'Коэффициент корреляции Пирсона: от −1 до +1. Для учёта сезонности из обоих показателей вычитается среднее за соответствующий месяц. Значения около нуля означают слабую линейную связь.')
            fig = px.imshow(matrix, aspect='auto', text_auto='.2f', color_continuous_scale='RdBu', zmin=-1, zmax=1, labels={'color': 'r', 'x': '', 'y': 'Аэропорт'})
            chart(fig, 320)

    with tab2:
        rate = parquet('policy_rates')
        rate = rate[rate['airport_icao'].isin(airports)].drop_duplicates(['central_bank', 'year'])
        with st.container(border=True):
            block('Динамика процентных ставок', 'Ставки ECB и SNB на конец 2023–2025 годов. Фильтр года относится к последующему году активности в следующем графике.')
            fig = px.line(rate.sort_values('year'), x='year', y='policy_rate_year_end_pct', color='central_bank', markers=True,
                          color_discrete_sequence=['#1F77B4', '#FF7F0E'])
            chart(fig, 310, 'Год', 'Ставка, %')

        rates = csv('rate_next_year_analysis')
        rates = rates[rates['airport_icao'].isin(airports) & rates['year'].isin(years)].copy()
        if rates.empty:
            st.info('Для выбранных фильтров нет доступных сопоставлений. Доступны переходы к 2024 и 2025 годам.')
        else:
            long = rates.melt(id_vars=['airport_icao', 'year'], value_vars=['change_q1_pct', 'change_year_pct'], var_name='Период', value_name='Изменение, %')
            long['Период'] = long['Период'].map({'change_q1_pct': 'I квартал', 'change_year_pct': 'Год'})
            long['Группа'] = long['airport_icao'] + ' · ' + long['year'].astype(str)
            with st.container(border=True):
                block('Изменение активности в следующем году', 'Сопоставление годовой ставки с динамикой нагрузки следующего года.')
                fig = px.bar(long, x='Группа', y='Изменение, %', color='Период', barmode='group', color_discrete_sequence=['#1F77B4', '#FF7F0E'])
                fig.add_hline(y=0, line_color='#7F8D99')
                chart(fig, 390, '', 'Изменение, %')
            with st.container(border=True):
                block('Таблица результатов', 'Итоги нового исследования ставок в курсовой работе.')
                table(rates[['airport_icao','rate_year','policy_rate_year_end_pct','year','change_q1_pct','change_year_pct']].round(2).rename(columns={
                    'airport_icao':'Аэропорт','rate_year':'Год ставки','policy_rate_year_end_pct':'Ставка, %','year':'Следующий год','change_q1_pct':'Прирост I квартала, %','change_year_pct':'Прирост за год, %'
                }))


def forecasting(day, dim, airports, years):
    pred = scoped(csv('peak_predictions'), airports, years)
    if pred.empty:
        st.info('Прогнозы доступны на тестовой выборке 2025 года. Выберите 2025 в общих фильтрах.')
    else:
        airport_focus = st.selectbox('Аэропорт', airports, format_func=lambda x: AIRPORT_LABELS[x], key='pred_airport')
        q = pred[pred['airport_icao'] == airport_focus].sort_values('date').copy()
        min_date, max_date = q['date'].min().date(), q['date'].max().date()
        default_end = min(max_date, min_date + pd.Timedelta(days=89))
        period = st.date_input('Период', value=(min_date, default_end), min_value=min_date, max_value=max_date)
        if len(period) != 2:
            st.write('Выберите начало и конец периода.')
            return
        q = q[q['date'].between(pd.Timestamp(period[0]), pd.Timestamp(period[1]))]
        if q.empty:
            st.write('Нет прогнозов за выбранный период.')
            return
        met = metric_rows(q)
        base = met.iloc[0]
        cat = met.iloc[1]
        st.write(f'Метрики CatBoost A: {AIRPORT_LABELS[airport_focus]}, выбранный период.')
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('MAE', number(cat['MAE'], 2))
        c2.metric('RMSE', number(cat['RMSE'], 2))
        c3.metric('sMAPE', number(cat['sMAPE (%)'], 2) + '%')
        c4.metric('Recall пиков', number(cat['Recall'] * 100, 1) + '%' if pd.notna(cat['Recall']) else '—')

        opt1, opt2 = st.columns(2)
        with opt1:
            show_naive = st.checkbox('Показать Seasonal Naive', value=False)
        with opt2:
            show_peaks = st.checkbox('Показать исторический порог и пиковые дни', value=False)
        fig = go.Figure()
        fig.add_scatter(x=q['date'], y=q['flight_movements'], mode='lines', name='Факт', line=dict(color='#1C2733', width=2))
        if show_naive:
            fig.add_scatter(x=q['date'], y=q['baseline_pred'], mode='lines', name='Seasonal Naive', line=dict(color='#B0A89B', width=1.6))
        fig.add_scatter(x=q['date'], y=q['catboost_pred'], mode='lines', name='CatBoost A', line=dict(color='#1F77B4', width=2))
        if show_peaks:
            fig.add_scatter(x=q['date'], y=q['threshold'], mode='lines', name='Исторический порог', line=dict(color='#7F8D99', dash='dot'))
            fig.add_scatter(x=q['date'], y=q['threshold'] * 0.98, mode='lines', name='Порог CatBoost (k=0,98)', line=dict(color='#FF7F0E', dash='dot'))
            actual = q[q['actual_peak']]
            predicted = q[q['catboost_peak']]
            fig.add_scatter(x=actual['date'], y=actual['flight_movements'], mode='markers', name='Фактические пики', marker=dict(size=7, color='#1C2733', symbol='circle-open'))
            fig.add_scatter(x=predicted['date'], y=predicted['catboost_pred'], mode='markers', name='Предсказанные пики', marker=dict(size=7, color='#FF7F0E', symbol='diamond'))
        with st.container(border=True):
            block('Факт и прогноз', 'Суточная интенсивность движений и прогнозы моделей на тестовой выборке 2025 года.')
            chart(fig, 430, 'Дата', 'Движений в день')

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                block('Ошибки моделей', 'Сравнение Seasonal Naive и CatBoost A на выбранном фрагменте тестовой выборки.')
                selected_metric = st.radio('Метрика ошибки', ['MAE','RMSE','sMAPE (%)'], horizontal=True)
                fig = px.bar(met, x='Модель', y=selected_metric, color='Модель', text_auto='.2f', color_discrete_sequence=['#B0A89B', '#1F77B4'])
                fig.update_traces(showlegend=False)
                chart(fig, 320, '', selected_metric)
        with col2:
            with st.container(border=True):
                block('Обнаружение пиков', 'Precision, Recall и F1-score для выбранных наблюдений.')
                peak_long = met.melt(id_vars='Модель', value_vars=['Precision','Recall','F1'], var_name='Метрика', value_name='Значение')
                fig = px.bar(peak_long, x='Метрика', y='Значение', color='Модель', barmode='group', color_discrete_sequence=['#B0A89B', '#1F77B4'])
                fig.update_yaxes(range=[0, 1], tickformat='.0%')
                chart(fig, 320, '', 'Доля')

        with st.container(border=True):
            block('Важность признаков CatBoost A', 'Важность признаков итоговой модели, обученной на 2023–2024 годах. Не зависит от фильтров и не является причинным эффектом.')
            fi = csv('feature_importance').copy()
            fi['Признак'] = fi['Признак'].replace({
                'flight_movements_lag_1':'Движения вчера',
                'flight_movements_lag_7':'Движения неделю назад',
                'flight_movements_lag_14':'Движения две недели назад',
                'airport_icao':'Аэропорт',
                'weekday':'День недели',
                'month':'Месяц'
            })
            fig = px.bar(fi.sort_values('Важность (%)'), x='Важность (%)', y='Признак', orientation='h', color_discrete_sequence=['#1F77B4'])
            chart(fig, 320, 'Важность, %', '')


