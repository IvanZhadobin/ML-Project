from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(page_title="Анализ предсказаний", page_icon="📊", layout="wide")
st.title("Анализ предсказаний модели")
st.write(
    "Загрузите CSV с колонкой `prediction` для базовой и новой выборок. "
    "Приложение сравнит объём данных, статистики и распределения предсказаний."
)


def load_predictions(uploaded_file, sample_name):
    """Read and validate a CSV prediction column for display."""
    if uploaded_file is None:
        return None

    try:
        frame = pd.read_csv(uploaded_file)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        st.error(f"Не удалось прочитать {sample_name}: {error}")
        return None

    if "prediction" not in frame.columns:
        st.error(f"В файле «{sample_name}» не найдена колонка `prediction`.")
        return None

    values = pd.to_numeric(frame["prediction"], errors="coerce")
    valid = values.notna() & np.isfinite(values)
    dropped = int((~valid).sum())
    if dropped:
        st.warning(f"В {sample_name} пропущено или некорректно указано значений: {dropped}.")

    result = pd.DataFrame({"prediction": values[valid].astype(float)})
    if result.empty:
        st.error(f"В файле «{sample_name}» нет числовых предсказаний.")
        return None
    return result


def show_summary(frame, sample_name):
    stats = frame["prediction"].describe(percentiles=[0.25, 0.5, 0.75])
    st.subheader(sample_name)
    count, mean, median = st.columns(3)
    count.metric("Объектов", f"{len(frame):,}")
    mean.metric("Среднее предсказание", f"{stats['mean']:.2f}")
    median.metric("Медиана", f"{stats['50%']:.2f}")
    details = pd.DataFrame(
        {
            "Показатель": ["Стандартное отклонение", "Минимум", "25-й процентиль", "75-й процентиль", "Максимум"],
            "Значение": [stats["std"], stats["min"], stats["25%"], stats["75%"], stats["max"]],
        }
    )
    st.dataframe(details.round(3), hide_index=True, use_container_width=True)


left, right = st.columns(2)
with left:
    baseline_file = st.file_uploader(
        "Базовая выборка (CSV)", type=["csv"], key="baseline_csv"
    )
with right:
    new_file = st.file_uploader(
        "Новая выборка (CSV)", type=["csv"], key="new_csv"
    )

baseline = load_predictions(baseline_file, "базовой выборке")
new = load_predictions(new_file, "новой выборке")

if baseline is not None or new is not None:
    if baseline is not None and new is not None:
        baseline_col, new_col = st.columns(2)
        with baseline_col:
            show_summary(baseline, "Базовая выборка")
        with new_col:
            show_summary(new, "Новая выборка")

        combined = pd.concat(
            [
                baseline.assign(sample="Базовая"),
                new.assign(sample="Новая"),
            ],
            ignore_index=True,
        )
        st.subheader("Сравнение распределений")
        histogram = (
            alt.Chart(combined)
            .mark_bar(opacity=0.55)
            .encode(
                x=alt.X("prediction:Q", bin=alt.Bin(maxbins=30), title="Предсказание"),
                y=alt.Y("count():Q", title="Количество объектов"),
                color=alt.Color(
                    "sample:N",
                    title="Выборка",
                    scale=alt.Scale(
                        domain=["Базовая", "Новая"],
                        range=["#4C78A8", "#F58518"],
                    ),
                ),
                tooltip=[alt.Tooltip("sample:N", title="Выборка"), alt.Tooltip("count():Q", title="Объектов")],
            )
            .interactive()
        )
        st.altair_chart(histogram, use_container_width=True)

        boxplot = (
            alt.Chart(combined)
            .mark_boxplot()
            .encode(
                x=alt.X("sample:N", title="Выборка", sort=["Базовая", "Новая"]),
                y=alt.Y("prediction:Q", title="Предсказание"),
                color=alt.Color(
                    "sample:N",
                    title="Выборка",
                    scale=alt.Scale(
                        domain=["Базовая", "Новая"],
                        range=["#4C78A8", "#F58518"],
                    ),
                    legend=None,
                ),
                tooltip=["sample:N", alt.Tooltip("prediction:Q", title="Предсказание")],
            )
        )
        st.altair_chart(boxplot, use_container_width=True)
    else:
        sample_name = "Базовая выборка" if baseline is not None else "Новая выборка"
        show_summary(baseline if baseline is not None else new, sample_name)
        st.info("Загрузите оба CSV, чтобы сравнить распределения.")
else:
    st.info("Загрузите один или оба CSV-файла, чтобы увидеть статистику.")
